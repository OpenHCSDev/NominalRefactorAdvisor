from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import end_column_offsets, statement_start_line
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelDeclarationIndex
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit, SourceTextGeometry
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.class_overlap import ClassReferenceSites, OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _DATACLASS_GENERATED_DUNDERS,
    _KNOWN_EMPTY_EXTERNAL_SYMBOLS,
    _SEMANTIC_BOUNDARY_MEMBER_DECORATORS,
    _TRIVIAL_BASES,
    _TopLevelBindingsCollector,
    _ancestor_closure_for_symbols,
    _append_import_lines_edit,
    _apply_span_replacements_to_lines,
    _ast_leaf_name,
    _bindings_for_parsed_module,
    _c3_lineage_is_consistent,
    _class_body_stmt_shares_line,
    _class_line_bounds,
    _declared_classmethod_names,
    _slice_exact_stmt_lines,
    _collect_cross_file_imports,
    _dataclass_field_name,
    _declared_member_names,
    _decorator_leaf_name,
    _following_attr_doc,
    _has_annassign_fields,
    _is_dataclass_decorator,
    _is_docstring_or_pass,
    _is_empty_slots_stmt,
    _mark_dataclass_field_kw_only,
    _module_has_future_annotations,
    _non_direct_import_refusal_reason,
    _open_extension_ancestor_refusal_reason,
    _optional_overlap_class,
    _plan_cooperative_super_inlines,
    _reconcile_mixin_decorators,
    _redirect_consumer_from_imports,
    _registered_family_refusal_reason,
    _resolve_symbol_following_aliases,
    _statement_name,
    _string_import_refusal_reason,
    _super_calls_in_stmts,
    reindent_source_lines,
)
from nominal_refactor_advisor.refactors.false_distinctions import ClassRedirectOperationABC
from nominal_refactor_advisor.refactors.module_move_redirects import _SourceModuleObjectReads
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.refactors.twin_classes import IDENTITY_FREE_DECORATORS, NAME_READS, PICKLING_MODULES, PICKLING_PROTOCOL, TwinIdentityUses
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name as _base_simple_name, is_classvar_annotation, is_load_context, iter_ast_nodes, name_id
from nominal_refactor_advisor.stored_records import StoredRecords

_WIRE_OR_REGISTERED_BASE_NAMES = frozenset({'WireRecord', 'DeclaredFamily', 'FamilyMember', 'DeclaredChoice', 'TitledChoice', 'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum', 'NamedTuple', 'TypedDict'})


def _cached_import_edges(snapshot: CodemodSourceSnapshot) -> dict[str, frozenset[str]]:
    return snapshot.module_import_graph.import_edges_by_module


def _mod_reaches(edges: dict[str, frozenset[str]], start: str, target: str) -> bool:
    if start == target:
        return True
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nxt in edges.get(cur, ()):
            if nxt == target:
                return True
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def _is_classvar_or_kwonly_ann(ann: ast.expr) -> bool:
    if _ast_leaf_name(ann) == 'KW_ONLY':
        return True
    return isinstance(ann, ast.Subscript) and _ast_leaf_name(ann.value) == 'ClassVar'


def _is_sole_pass_body(body: Sequence[ast.stmt]) -> bool:
    return len(body) == 1 and bool(as_ast(body[0], ast.Pass))


def _is_dataclass_field_stmt(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and not _is_classvar_or_kwonly_ann(stmt.annotation)


def _has_default_value(stmt: ast.AnnAssign) -> bool:
    if stmt.value is None:
        return False
    if isinstance(stmt.value, ast.Call) and _ast_leaf_name(stmt.value.func) == 'field':
        return any(kw.arg in ('default', 'default_factory') for kw in stmt.value.keywords)
    return True


def _base_is_directly_constructed_or_escaped(snapshot: CodemodSourceSnapshot, base: OverlapClass, child: OverlapClass) -> bool:
    """Return True if `base` is ever directly instantiated (`Base(...)`), invoked via a classmethod (`Base.cm(...)`), or passed as a bare callable/value."""
    base_sym = base.symbol
    base_cm_names: set[str] = set(_declared_classmethod_names(base.node))
    for anc_sym in _ancestor_closure_for_symbols(snapshot, (base_sym,)):
        if (anc_oc := _optional_overlap_class(snapshot, anc_sym)):
            base_cm_names.update(_declared_classmethod_names(anc_oc.node))
    sites = ClassReferenceSites(snapshot, frozenset((base_sym,))).sites
    for site in sites:
        parent = site.parent
        # Type annotations (`x: Base`, `-> Base`, `list[Base]`, `Generic[Base]`) and base lists are NOT construction
        if site.is_base or site.is_annotation:
            continue
        # `isinstance`/`issubclass`/`type() is` and `match Base():` and `except Base:` are NOT construction
        if site.role.value in ('type_test', 'class_pattern'):
            continue
        if isinstance(parent, ast.ExceptHandler) and parent.type is site.node:
            continue
        if isinstance(parent, ast.Tuple):
            gp = site.source.parsed_module.syntax_index.parent_by_node.get(parent)
            if isinstance(gp, ast.ExceptHandler) and gp.type is parent:
                continue
        # Direct call `Base(...)` -> constructed!
        if site.role.value == 'construction' or (isinstance(parent, ast.Call) and parent.func is site.node):
            return True
        # `super(Base, self)` / `cast(Base, x)` / `members_with(Base)` are NOT construction
        if isinstance(parent, ast.Call) and name_id(parent.func) in ('super', 'cast'):
            continue
        # Class attribute access `Base.foo` is NOT construction unless `Base.__new__`/`Base.__call__` or a classmethod on `Base`
        if isinstance(parent, ast.Attribute) and parent.value is site.node:
            if parent.attr in ('__new__', '__call__') or parent.attr in base_cm_names:
                return True
            continue
        # Subscript `Base[T]` in class bases/annotations vs call `Base[T](...)`
        if isinstance(parent, ast.Subscript) and parent.value is site.node:
            gp = site.source.parsed_module.syntax_index.parent_by_node.get(parent)
            if isinstance(gp, ast.Call) and gp.func is parent:
                return True
            continue
        # Any other runtime value escape (e.g. `default_factory=Base`, `cls = Base`, `[Base]`) conservatively counts as possibly constructed
        return True
    watch_attrs = frozenset({'__new__', '__call__', *base_cm_names})
    for parsed in snapshot.parsed_modules:
        if not any(at in parsed.source for at in watch_attrs):
            continue
        resolver = snapshot.class_reference_resolver_for_module(parsed).reference_resolution
        si = parsed.syntax_index
        for access in ast_within((si.depth_first_nodes[pos] for pos in si.node_indices_by_type.get(ast.Attribute, ())), ast.Attribute):
            if access.attr in watch_attrs and resolver.symbol_for_node(access.value) == base_sym:
                return True
    return False


def _has_dynamic_attr_probe_for_names(snapshot: CodemodSourceSnapshot, attr_names: frozenset[str]) -> str:
    if not attr_names:
        return ''
    for parsed in snapshot.parsed_modules:
        src = parsed.source
        if 'hasattr' not in src and 'getattr' not in src:
            continue
        if not any(nm in src for nm in attr_names):
            continue
        for _, node in parsed.syntax_index.indexed_nodes_of_type(ast.Call):
            fn = name_id(node.func)
            if fn in ('hasattr', 'getattr') and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) and node.args[1].value in attr_names:
                return f'{parsed.file_path}:{node.lineno} probes `{fn}(..., {node.args[1].value!r})`; hoisting `{node.args[1].value}` onto the concrete base would change runtime dispatch.'
    return ''


def _child_identity_refusals(snapshot: CodemodSourceSnapshot, base: OverlapClass, child: OverlapClass) -> list[str]:
    refusals: list[str] = []
    index = snapshot.overlap_class_index
    child_sym, base_sym = child.symbol, base.symbol
    # 1. Check decorators on child
    for dec in child.node.decorator_list:
        spelled = ast.unparse(dec).partition('(')[0]
        if spelled not in IDENTITY_FREE_DECORATORS:
            refusals.append(f'{child.file_path}:{dec.lineno} decorator `{spelled}` on `{child.qualname}` may record class identity')
    # 2. Check identity-telling reference sites on child_sym ONLY (isinstance/issubclass/type() is/except/dict key)
    for site in ClassReferenceSites(snapshot, frozenset((child_sym,))).sites:
        if site.role.tells_twins_apart(site.parent):
            refusals.append(f'{site.location} reads `{ast.unparse(site.node)}` as a {site.role.value} telling `{child.qualname}` apart from `{base.qualname}`')
        if isinstance(site.parent, ast.ExceptHandler) and site.parent.type is site.node:
            refusals.append(f'{site.location} catches `except {ast.unparse(site.node)}`: exception identity distinguishes `{child.qualname}`')
        elif isinstance(site.parent, ast.Tuple):
            gp = site.source.parsed_module.syntax_index.parent_by_node.get(site.parent)
            if isinstance(gp, ast.ExceptHandler) and gp.type is site.parent:
                refusals.append(f'{site.location} catches `{ast.unparse(site.node)}` in `except (...)`')
        if site.is_base:
            resolver = snapshot.class_reference_resolver_for_module(site.source.parsed_module).reference_resolution
            for anc_node in site.source.parsed_module.syntax_index.parent_index.ancestors(site.node):
                if isinstance(anc_node, ast.ClassDef):
                    for b in anc_node.bases:
                        bsym = resolver.symbol_for_node(b)
                        if bsym == child_sym:
                            continue
                        if bsym is None or bsym not in index.classes_by_symbol:
                            refusals.append(f'{site.location} `{anc_node.name}` lists dynamic/unresolved base `{ast.unparse(b)}` beside `{child.qualname}`; redirecting to `{base.qualname}` cannot prove C3 MRO')
                        elif bsym == base_sym or base_sym in index.ancestor_symbols(bsym):
                            refusals.append(f'{site.location} `{anc_node.name}` already lists `{ast.unparse(b)}` beside `{child.qualname}`; redirecting would duplicate `{base.qualname}`')
                    break
    # 3. Check __name__/__qualname__/__module__ reads on child
    child_simple = child.facts.simple_name
    for parsed in snapshot.parsed_modules:
        if child_simple not in parsed.source:
            continue
        resolver = snapshot.class_reference_resolver_for_module(parsed).reference_resolution
        si = parsed.syntax_index
        for access in ast_within((si.depth_first_nodes[pos] for pos in si.node_indices_by_type.get(ast.Attribute, ())), ast.Attribute):
            if access.attr in NAME_READS and resolver.symbol_for_node(access.value) == child_sym:
                refusals.append(f'{parsed.file_path}:{access.value.lineno} reads `{ast.unparse(access.value)}.{access.attr}`')
    # 4. Check pickling protocol on child or base ancestors
    for sym in (child_sym, *index.ancestor_symbols(child_sym)):
        if (indexed := index.classes_by_symbol.get(sym)) is not None:
            for pm in sorted(PICKLING_PROTOCOL.intersection(indexed.method_names)):
                refusals.append(f'{indexed.file_path}:{indexed.line} `{indexed.qualname}.{pm}` pickles instances by class')
    return refusals


def _has_registered_or_special_ancestor(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> bool:
    index = snapshot.overlap_class_index
    for asym in (cls_obj.symbol, *index.ancestor_symbols(cls_obj.symbol)):
        leaf = asym.rsplit('.', 1)[-1]
        if leaf in _WIRE_OR_REGISTERED_BASE_NAMES:
            return True
    return False


def _replace_child_name_in_lines(lines: list[str], stmts: Sequence[ast.stmt], start_lineno: int, child_name: str, base_name: str) -> list[str]:
    if not lines or child_name == base_name:
        return lines
    out = list(lines)
    by_ln: dict[int, list[tuple[int, int, str]]] = {}
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name) and cur.id == child_name and is_load_context(cur.ctx):
            if (ec := end_column_offsets(cur)):
                by_ln.setdefault(cur.lineno, []).append((cur.col_offset, ec[0], base_name))
            continue
        stack.extend(ast.iter_child_nodes(cur))
    for ln, reps in by_ln.items():
        idx = ln - start_lineno
        if 0 <= idx < len(out):
            raw_b = out[idx].encode('utf-8')
            for c0, c1, txt in sorted(reps, key=lambda x: x[0], reverse=True):
                raw_b = raw_b[:c0] + txt.encode('utf-8') + raw_b[c1:]
            out[idx] = raw_b.decode('utf-8')
    return out


def _rewrite_module_child_refs_to_base(
    parsed_source: str,
    tree: ast.Module,
    child_name: str,
    base_name: str,
    *,
    excluded_node_ids: frozenset[int] = frozenset(),
    excluded_line_ranges: tuple[tuple[int, int], ...] = (),
) -> tuple[dict[int, str], bool]:
    """Rewrite all bound references to `child_name` -> `base_name` in one module (respecting local shadowing). Returns ({lineno: new_line}, any_replaced)."""
    reps: list[tuple[int, int, int, str]] = []
    used = False

    def _in_excl_lines(ln: int) -> bool:
        return any(s <= ln <= e for s, e in excluded_line_ranges)

    def _walk(node: ast.AST, shadowed: frozenset[str]) -> None:
        nonlocal used
        if id(node) in excluded_node_ids:
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                _walk(d, shadowed)
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if a.annotation is not None:
                    _walk(a.annotation, shadowed)
            if node.args.vararg and node.args.vararg.annotation is not None:
                _walk(node.args.vararg.annotation, shadowed)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                _walk(node.args.kwarg.annotation, shadowed)
            for d in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                _walk(d, shadowed)
            if node.returns is not None:
                _walk(node.returns, shadowed)
            inner_sh = set(shadowed)
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                inner_sh.add(a.arg)
            if node.args.vararg:
                inner_sh.add(node.args.vararg.arg)
            if node.args.kwarg:
                inner_sh.add(node.args.kwarg.arg)
            for st in node.body:
                _walk(st, frozenset(inner_sh))
            return
        if isinstance(node, ast.ClassDef):
            for d in node.decorator_list:
                _walk(d, shadowed)
            for b in node.bases:
                _walk(b, shadowed)
            for kw in node.keywords:
                _walk(kw.value, shadowed)
            for st in node.body:
                _walk(st, shadowed)
            return
        if isinstance(node, ast.Name) and node.id == child_name and child_name not in shadowed:
            if not _in_excl_lines(node.lineno) and (ec := end_column_offsets(node)):
                reps.append((node.lineno, node.col_offset, ec[0], base_name))
                used = True
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and child_name in node.value and not _in_excl_lines(node.lineno):
            # Rewrite stringized forward annotations like `'Child'` or `'Child | None'`
            pass
        for ch in ast.iter_child_nodes(node):
            _walk(ch, shadowed)

    for st in tree.body:
        _walk(st, frozenset())
    if not reps:
        return ({}, False)
    updated = _apply_span_replacements_to_lines(parsed_source.splitlines(keepends=True), reps, child_name)
    return (updated, used)


def _top_level_defined_names(stmt: ast.stmt) -> set[str]:
    out: set[str] = set()
    if fn := (as_ast(stmt, ast.FunctionDef) or as_ast(stmt, ast.AsyncFunctionDef) or as_ast(stmt, ast.ClassDef)):
        out.add(fn.name)
    elif ass := as_ast(stmt, ast.Assign):
        for tgt in ass.targets:
            for sub in iter_ast_nodes(tgt, ast.AST):
                if nm := name_id(sub):
                    out.add(nm)
    elif (ann := as_ast(stmt, ast.AnnAssign)) and (nm := name_id(ann.target)):
        out.add(nm)
    return out


def _collect_eager_load_names(root: ast.AST, *, has_future_annotations: bool) -> set[str]:
    loads: set[str] = set()
    def _walk_expr(expr: ast.AST | None) -> None:
        if not expr:
            return
        if as_ast(expr, ast.Lambda):
            return
        if (nm := as_ast(expr, ast.Name)) and is_load_context(nm.ctx):
            loads.add(nm.id)
        for ch in ast.iter_child_nodes(expr):
            _walk_expr(ch)
    def _walk_stmt(st: ast.AST) -> None:
        if fn := (as_ast(st, ast.FunctionDef) or as_ast(st, ast.AsyncFunctionDef)):
            for dec in fn.decorator_list:
                _walk_expr(dec)
            for dv in (*fn.args.defaults, *(d for d in fn.args.kw_defaults if d)):
                _walk_expr(dv)
            if not has_future_annotations:
                for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, *(a for a in (fn.args.vararg, fn.args.kwarg) if a)):
                    _walk_expr(arg.annotation)
                _walk_expr(fn.returns)
            return
        if cls_n := as_ast(st, ast.ClassDef):
            for dec in cls_n.decorator_list:
                _walk_expr(dec)
            for b in cls_n.bases:
                _walk_expr(b)
            for kw in cls_n.keywords:
                _walk_expr(kw.value)
            for bst in cls_n.body:
                _walk_stmt(bst)
            return
        if ann := as_ast(st, ast.AnnAssign):
            if not has_future_annotations:
                _walk_expr(ann.annotation)
            _walk_expr(ann.value)
            return
        for ch in ast.iter_child_nodes(st):
            if as_ast(ch, ast.stmt):
                _walk_stmt(ch)
            else:
                _walk_expr(ch)
    _walk_stmt(root)
    return loads


def _trimmed_class_delete_bounds(lines: Sequence[str], raw_s: int, raw_e: int) -> tuple[int, int]:
    prev_nb = next((i for i in range(raw_s - 1, 0, -1) if lines[i - 1].strip()), None)
    next_nb = next((i for i in range(raw_e + 1, len(lines) + 1) if lines[i - 1].strip()), None)
    if next_nb is None:
        return ((prev_nb + 1 if prev_nb is not None else 1), len(lines))
    if prev_nb is None:
        return (1, next_nb - 1)
    if (excess := (raw_s - 1 - prev_nb) + (next_nb - 1 - raw_e) - 2) <= 0:
        return (raw_s, raw_e)
    eat_a = min(next_nb - 1 - raw_e, excess)
    return (raw_s - min(raw_s - 1 - prev_nb, excess - eat_a), raw_e + eat_a)


@dataclass(frozen=True, kw_only=True)
class CollapseSoleSubclassOperation(ClassRedirectOperationABC):
    """Fold a redundant sole subclass UP into its base class, delete the subclass, and redirect all references/imports to the base."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        # Touch compact_class_index before overlap_class_index so overlap_class_index reuses it cleanly in O(1)
        _ = snapshot.compact_class_index
        try:
            child = OverlapClass.require(snapshot, self.target)
        except ValueError as exc:
            raise NeedsInput(f'`{self.target.qualname or self.target.target_id}` is not a rewritable `class` statement ({exc}); collapse-sole-subclass requires a `class` statement.', NeededInput.OPERATION) from exc
        NeedsInput.fail_if('.' in child.qualname, f'`{child.qualname}` is a nested class; collapse-sole-subclass requires a top-level class.', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((r := _registered_family_refusal_reason(snapshot, child)), r, NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((r := _open_extension_ancestor_refusal_reason(snapshot, child)), r, NeededInput.PROOF)
        index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
        child_facts = index.classes_by_symbol.get(child.symbol)
        NeedsInput.fail_if(child_facts is None, f'`{child.qualname}` is not present in the class index.', NeededInput.PROOF)
        assert child_facts is not None

        # Check child does not define __init_subclass__ or semantic boundary decorators or metaclass/splat keywords
        child_members = _declared_member_names(child.node)
        NeedsInput.fail_if('__init_subclass__' in child_members, f'`{child.qualname}` defines `__init_subclass__`; cannot fold upward.', NeededInput.PROOF)
        for st in ast_within(child.node.body, FunctionDefinition):
            for dec in st.decorator_list:
                if (leaf := _decorator_leaf_name(dec)) in _SEMANTIC_BOUNDARY_MEMBER_DECORATORS:
                    raise NeedsInput(f'`{child.qualname}.{st.name}` declares `@{leaf}`; cannot fold upward.', NeededInput.PROOF)
        NeedsInput.fail_if(any(kw.arg is None or kw.arg == 'metaclass' for kw in child.node.keywords), f'`{child.qualname}` declares class keywords/metaclass; cannot fold upward automatically.', NeededInput.PROOF)
        NeedsInput.fail_if(bool(child.node.type_params), f'`{child.qualname}` declares PEP 695 type parameters; cannot fold upward automatically.', NeededInput.PROOF)
        NeedsInput.fail_if(any(isinstance(st, ast.ClassDef) for st in child.node.body), f'`{child.qualname}` declares a nested class; cannot fold upward automatically.', NeededInput.PROOF)

        # Find local direct base(s) whose sole direct subclass is `child`; when multiple qualify, prefer same-file then uncalled/first base
        direct_base_syms = tuple(_resolve_symbol_following_aliases(snapshot, s) for s in child_facts.resolved_base_symbols if s and s != 'builtins.object')
        sole_bases: list[OverlapClass] = []
        for bsym in direct_base_syms:
            if bsym not in index.classes_by_symbol:
                continue
            dsubs = [dc for ds in index.descendant_symbols(bsym) if (dc := index.classes_by_symbol.get(ds)) is not None and bsym in dc.resolved_base_symbols]
            if len(dsubs) == 1 and dsubs[0].symbol == child.symbol:
                try:
                    sole_bases.append(OverlapClass.for_symbol(snapshot, bsym))
                except ValueError:
                    pass
        NeedsInput.fail_if(not sole_bases, f'`{child.qualname}` has no local direct base whose sole direct subclass is `{child.qualname}`.', NeededInput.SOURCE_CHANGE)
        if len(sole_bases) > 1:
            # Prefer an uncalled base (so extra bases can be hoisted cleanly!), then same-file, then declared order
            sole_bases.sort(key=lambda b: (1 if _base_is_directly_constructed_or_escaped(snapshot, b, child) else 0, 0 if b.file_path == child.file_path else 1))
        base = sole_bases[0]
        NeedsInput.fail_if('.' in base.qualname, f'base `{base.qualname}` is a nested class; cannot fold upward.', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(bool(base.node.type_params), f'base `{base.qualname}` declares PEP 695 type parameters; cannot fold upward automatically.', NeededInput.PROOF)

        # Resolve parsed modules & basic surface refusals on child
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        child_parsed, base_parsed = parsed_by_path[child.file_path], parsed_by_path[base.file_path]
        child_simple, base_simple = child.facts.simple_name, base.facts.simple_name
        NeedsInput.fail_if((r := _string_import_refusal_reason(snapshot, child_parsed.module_name, child_simple)), r, NeededInput.PROOF)
        NeedsInput.fail_if((r := _non_direct_import_refusal_reason(snapshot, {child_parsed.module_name: frozenset({child_simple})}, {child_simple: child.file_path}, allow_local_direct_imports=True)), r, NeededInput.PROOF)
        short_cmod = child_parsed.module_name.rsplit('.', 1)[-1]
        for p in snapshot.parsed_modules:
            if p.module_name != child_parsed.module_name and short_cmod in p.source and child_simple in p.source:
                try:
                    _SourceModuleObjectReads.of(p, PythonModulePathIdentity.from_retained_name(Path(p.file_path), p.module_name), source_module_name=child_parsed.module_name, moved_names=frozenset({child_simple}), file_path=p.file_path, selector_context=snapshot)
                except ValueError as exc:
                    raise NeedsInput(f'module `{child_parsed.module_name}` escapes as a module object ({exc}); collapsing `{child_simple}` could break runtime lookups.', NeededInput.PROOF) from exc

        # StoredRecords + identity checks on child
        StoredRecords.of(snapshot, child.file_path).require_unstored(frozenset((child.symbol,)), f'`{child_simple}`')
        if (id_refusals := _child_identity_refusals(snapshot, base, child)):
            raise NeedsInput('; '.join(dict.fromkeys(id_refusals)), NeededInput.SOURCE_CHANGE)

        # Check if `base` has dynamic subclasses (e.g. `_bases=(..., Base, ...)` or 3-arg `type(..., (Base,), ...)`)
        for site in ClassReferenceSites(snapshot, frozenset((base.symbol,))).sites:
            p = site.parent
            if isinstance(p, ast.Tuple):
                gp = site.source.parsed_module.syntax_index.parent_by_node.get(p)
                if (isinstance(gp, ast.keyword) and gp.arg in ('_bases', 'bases')) or (isinstance(gp, ast.Call) and name_id(gp.func) == 'type' and len(gp.args) == 3 and gp.args[1] is p):
                    raise NeedsInput(f'{site.location} dynamically subclasses `{base.qualname}`; `{child.qualname}` is not its sole subclass.', NeededInput.SOURCE_CHANGE)
        # Check base construction status
        base_is_constructed = _base_is_directly_constructed_or_escaped(snapshot, base, child)
        base_source, child_source = snapshot.sources_by_file_path[base.file_path], snapshot.sources_by_file_path[child.file_path]
        base_members = _declared_member_names(base.node)
        base_anc_syms = _ancestor_closure_for_symbols(snapshot, (base.symbol,))
        base_anc_members = frozenset(m for asym in base_anc_syms if asym != base.symbol and (af := index.classes_by_symbol.get(asym) or verdicts.ancestor(asym)) is not None for m in af.method_names)

        # Extract meaningful child body statements
        child_body = [st for i, st in enumerate(child.node.body) if not _is_docstring_or_pass(st, i) and not _is_empty_slots_stmt(st)]
        child_field_stmts = [st for st in child_body if _is_dataclass_field_stmt(st)]
        child_method_stmts = [st for st in child_body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))]
        child_other_stmts = [st for st in child_body if st not in child_field_stmts and st not in child_method_stmts]
        child_declared_names = frozenset(nm for st in child_body if (nm := _statement_name(st)))
        child_method_names = frozenset(st.name for st in child_method_stmts)
        overlapping_names = child_declared_names & base_members

        # Extra bases on child (beyond base itself)
        base_b_name = base_simple
        extra_base_nodes = [b for b in child.node.bases if _base_simple_name(b) not in (_TRIVIAL_BASES | {base_b_name})]
        extra_base_syms = [s for s in direct_base_syms if s != base.symbol and s not in base_anc_syms]

        # Reconcile decorators (child -> base)
        base_is_dc = base.facts.dataclass_declaration.generates_construction
        child_is_dc = child.facts.dataclass_declaration.generates_construction
        xfer_dec_lines, xfer_dc, force_field_kw_only = _reconcile_mixin_decorators(child, child_source, base, base_members)
        if base_is_dc and not child_is_dc and child_field_stmts:
            raise NeedsInput(f'`{child.qualname}` is not a dataclass while `{base.qualname}` is a dataclass; folding annotated attributes would turn them into dataclass fields.', NeededInput.PROOF)

        # Path-specific soundness checks
        base_has_slots = '__slots__' in base_members or any(_is_dataclass_decorator(d) and isinstance(d, ast.Call) and any(kw.arg == 'slots' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords) for d in base.node.decorator_list)
        NeedsInput.fail_if(base_has_slots and any(_statement_name(st) == '__slots__' and not _is_empty_slots_stmt(st) for st in child.node.body), f'`{child.qualname}` declares non-empty `__slots__` while `{base.qualname}` already declares slots.', NeededInput.PROOF)

        if base_is_constructed:
            NeedsInput.fail_if(bool({'__init__', '__new__', '__post_init__'} & child_method_names), f'`{base.qualname}` is directly constructed and `{child.qualname}` defines constructor logic; folding upward would alter constructed `{base.qualname}` calls.', NeededInput.PROOF)
            NeedsInput.fail_if(bool(extra_base_nodes), f'`{base.qualname}` is directly constructed and `{child.qualname}` adds extra base(s); cannot alter constructed `{base.qualname}` inheritance.', NeededInput.PROOF)
            NeedsInput.fail_if(bool(xfer_dec_lines) or xfer_dc, f'`{base.qualname}` is directly constructed and `{child.qualname}` adds class decorator(s); cannot alter constructed `{base.qualname}` semantics.', NeededInput.PROOF)
            NeedsInput.fail_if(bool(overlapping_names), f'`{base.qualname}` is directly constructed and `{child.qualname}` overrides {sorted(overlapping_names)}; folding upward would alter constructed `{base.qualname}` behavior.', NeededInput.PROOF)
            NeedsInput.fail_if(bool(child_method_names & base_anc_members), f'`{base.qualname}` is directly constructed and `{child.qualname}` overrides inherited {sorted(child_method_names & base_anc_members)}; folding upward would alter `{base.qualname}`.', NeededInput.PROOF)
            if child_other_stmts:
                child_other_names: set[str] = set()
                for st_o in child_other_stmts:
                    nm_o = _statement_name(st_o)
                    if not nm_o or not isinstance(st_o, (ast.Assign, ast.AnnAssign)) or nm_o.startswith('__') or nm_o in base_members or nm_o in base_anc_members:
                        raise NeedsInput(f'`{base.qualname}` is directly constructed and `{child.qualname}` declares colliding or non-attribute statement `{nm_o or "?"}`; cannot safely alter `{base.qualname}` class attributes.', NeededInput.PROOF)
                    child_other_names.add(nm_o)
                if (probe_err_o := _has_dynamic_attr_probe_for_names(snapshot, frozenset(child_other_names))):
                    raise NeedsInput(probe_err_o, NeededInput.PROOF)
            if child_field_stmts:
                NeedsInput.fail_if(not (base_is_dc and child_is_dc), f'`{base.qualname}` is directly constructed; hoisting fields requires both classes to be `@dataclass`.', NeededInput.PROOF)
                NeedsInput.fail_if(_has_registered_or_special_ancestor(snapshot, base), f'`{base.qualname}` is a constructed `WireRecord`/`DeclaredFamily`/registered dataclass; hoisting fields would alter its wire schema.', NeededInput.PROOF)
                StoredRecords.of(snapshot, base.file_path).require_unstored(frozenset((base.symbol,)), f'`{base_simple}`')
                missing_defs = [ast.unparse(st.target) for st in child_field_stmts if not _has_default_value(st)]
                NeedsInput.fail_if(bool(missing_defs), f'`{base.qualname}` is directly constructed and `{child.qualname}` adds required field(s) {missing_defs} without defaults.', NeededInput.PROOF)
            if (probe_err := _has_dynamic_attr_probe_for_names(snapshot, child_method_names)):
                raise NeedsInput(probe_err, NeededInput.PROOF)
        else:
            # Uncalled base: can promote extra bases (with C3 check excluding `child` itself since `child` is being deleted!)
            if extra_base_nodes:
                base_header = ClassHeaderSpanSourceAuthority(base.node, base_source)
                NeedsInput.fail_if(not base_header.can_rewrite, f'`{base.qualname}` has an unrewritable class header.', NeededInput.OPERATION)
                existing_bnames = frozenset(_base_simple_name(b) for b in base.node.bases)
                prom_nodes = [b for b in extra_base_nodes if _base_simple_name(b) not in existing_bnames]
                if prom_nodes and child.file_path == base.file_path:
                    base_mod_chk = as_ast(base_parsed.module, ast.Module)
                    defined_after = {st.name for st in (base_mod_chk.body if base_mod_chk is not None else ()) if isinstance(st, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and st.lineno > base.node.lineno}
                    for pb in prom_nodes:
                        if (pb_n := _base_simple_name(pb)) in defined_after:
                            raise NeedsInput(f'Promoted base `{pb_n}` is defined after `{base.qualname}` in the same module; hoisting it would create a forward-reference NameError.', NeededInput.PROOF)
                rebuilt_syms = tuple((*base.facts.resolved_base_symbols, *(s for s in extra_base_syms if s not in base.facts.resolved_base_symbols)))
                overrides: dict[str, tuple[str, ...]] = {base.symbol: tuple(s for s in rebuilt_syms if s and s != 'builtins.object')}
                for dsym in index.descendant_symbols(child.symbol):
                    if (dc := index.classes_by_symbol.get(dsym)) is not None:
                        remapped = tuple(base.symbol if s == child.symbol else s for s in dc.resolved_base_symbols)
                        overrides[dsym] = tuple(dict.fromkeys(s for s in remapped if s and s != 'builtins.object'))
                for check_sym in (base.symbol, *sorted(index.descendant_symbols(child.symbol))):
                    try:
                        verdicts.linearized_with(check_sym, overrides)
                    except (ValueError, NeedsInput):
                        if check_sym == base.symbol:
                            c3_ok, c3_broken = _c3_lineage_is_consistent(snapshot, base, rebuilt_syms)
                            if not c3_ok and c3_broken != child.qualname:
                                raise NeedsInput(f'folding `{child.qualname}` extra bases onto `{base.qualname}` breaks C3 MRO for `{c3_broken}`.', NeededInput.PROOF)
            else:
                prom_nodes = []

        # Check cooperative super() calls in child's overriding methods (only possible when not base_is_constructed)
        base_fn_by_name = {st.name: st for st in base.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))}
        coop_inlined_by_name: dict[str, list[str]] = {}
        extra_super_stmts: list[ast.stmt] = []
        child_lines = child_source.splitlines(keepends=True)
        base_lines = base_source.splitlines(keepends=True)
        for cfn in child_method_stmts:
            has_sup, sup_attrs = _super_calls_in_stmts(cfn.body)
            if not has_sup:
                continue
            if cfn.name in base_fn_by_name:
                # Inline base's implementation of cfn.name into child's cfn using collapse_mixin's proven planner!
                coop_spans, inlined_stmts, *_ = _plan_cooperative_super_inlines(base, base_source, child, child_source, type_param_subs={}, self_ref_reps=(), mixin_name=base_simple)
                # Extract updated child method lines with super() replaced
                fn_s, fn_e = statement_start_line(cfn), cfn.end_lineno or cfn.lineno
                patched = list(child_lines[fn_s - 1:fn_e])
                for s_s, s_e, s_rep in sorted(coop_spans, key=lambda x: x[0], reverse=True):
                    if fn_s <= s_s and s_e <= fn_e:
                        patched[s_s - fn_s:s_e - fn_s + 1] = list(s_rep)
                coop_inlined_by_name[cfn.name] = patched
                extra_super_stmts.extend(inlined_stmts)
            elif sup_attrs & base_members:
                raise NeedsInput(f'`{child.qualname}.{cfn.name}` calls `super().{next(iter(sorted(sup_attrs & base_members)))}` targeting `{base.qualname}`; inline that call before collapsing.', NeededInput.PROOF)

        # For uncalled base with overlapping non-method attributes, disallow dataclass field reordering collisions
        overlap_fields = [st for st in child_field_stmts if _statement_name(st) in base_members]
        NeedsInput.fail_if(bool(overlap_fields) and (base_is_dc or xfer_dc), f'`{child.qualname}` redeclares dataclass field(s) {[ _statement_name(st) for st in overlap_fields ]} already on `{base.qualname}`.', NeededInput.PROOF)

        # Cross-file import harvesting & cycle check
        base_mod = as_ast(base_parsed.module, ast.Module)
        child_mod = as_ast(child_parsed.module, ast.Module)
        NeedsInput.fail_if(base_mod is None or child_mod is None, 'Parsed AST unavailable for base or child module.', NeededInput.PROOF)
        assert base_mod is not None and child_mod is not None
        base_imports_to_add: tuple[str, ...] = ()
        if child.file_path != base.file_path:
            cb, bb = _TopLevelBindingsCollector(child_parsed.module_name), _TopLevelBindingsCollector(base_parsed.module_name)
            cb.collect_module(child_mod)
            bb.collect_module(base_mod)
            carried_bases = tuple(extra_base_nodes) if not base_is_constructed else ()
            base_imports_to_add = _collect_cross_file_imports(
                mixin_node=child.node,
                mixin_module_name=child_parsed.module_name,
                mixin_bindings=cb,
                owner_module_name=base_parsed.module_name,
                owner_bindings=bb,
                mixin_name=child_simple,
                owner_name=base_simple,
                include_decorators=bool(xfer_dec_lines),
                carried_keywords=(),
                carried_bases=carried_bases,
                carried_body=(*child_body, *extra_super_stmts),
            )
            if force_field_kw_only is not None and child_field_stmts and 'field' not in bb.all_bound and 'from dataclasses import field' not in base_imports_to_add:
                base_imports_to_add = (*base_imports_to_add, 'from dataclasses import field')
            # Verify adding `base_imports_to_add` into `base_parsed.module_name` creates no import cycle!
            if base_imports_to_add:
                imp_edges = _cached_import_edges(snapshot)
                for imp_line in base_imports_to_add:
                    try:
                        imp_ast = ast.parse(imp_line).body[0]
                    except SyntaxError:
                        continue
                    tgt_mods: list[str] = []
                    if isinstance(imp_ast, ast.ImportFrom) and imp_ast.module:
                        tgt_mods.append(imp_ast.module)
                    elif isinstance(imp_ast, ast.Import):
                        tgt_mods.extend(a.name for a in imp_ast.names)
                    for tm in tgt_mods:
                        if _mod_reaches(imp_edges, tm, base_parsed.module_name):
                            raise NeedsInput(f'hoisting `{child.qualname}` into `{base.qualname}` would introduce an import cycle `{base_parsed.module_name} -> {tm} -> ... -> {base_parsed.module_name}`.', NeededInput.PROOF)
        elif force_field_kw_only is not None and child_field_stmts:
            bb_local = _TopLevelBindingsCollector(base_parsed.module_name)
            bb_local.collect_module(base_mod)
            if 'field' not in bb_local.all_bound:
                base_imports_to_add = ('from dataclasses import field',)

        # Prepare hoisted member lines (reindented to base's body indent, with self-refs `Child` -> `Base`)
        base_body_indent = ' ' * (base.node.col_offset + 4)
        new_field_lines: list[str] = []
        new_other_lines: list[str] = []
        replaced_base_spans: list[tuple[int, int, tuple[str, ...]]] = []
        base_stmt_by_name: dict[str, tuple[int, int]] = {}
        base_classvar_ann_by_name: dict[str, str] = {}
        base_shared_stmt_names: set[str] = set()
        for i, bst in enumerate(base.node.body):
            if (bnm := _statement_name(bst)):
                if _class_body_stmt_shares_line(base.node, base.node.body, i):
                    base_shared_stmt_names.add(bnm)
                if (b_ann := as_ast(bst, ast.AnnAssign)) and is_classvar_annotation(b_ann.annotation):
                    base_classvar_ann_by_name[bnm] = ast.unparse(b_ann.annotation)
                bs, be = statement_start_line(bst), bst.end_lineno or bst.lineno
                if (ad := _following_attr_doc(base.node.body, i)):
                    be = ad.end_lineno or ad.lineno
                base_stmt_by_name[bnm] = (bs, be)

        skip_child_idx: set[int] = set()
        for i, st in enumerate(child.node.body):
            if i in skip_child_idx or _is_docstring_or_pass(st, i) or _is_empty_slots_stmt(st):
                continue
            cs, ce = statement_start_line(st), st.end_lineno or st.lineno
            ad = _following_attr_doc(child.node.body, i)
            if ad is not None:
                ce = ad.end_lineno or ad.lineno
                skip_child_idx.add(i + 1)
            nm = _statement_name(st)
            if nm and nm in coop_inlined_by_name:
                reind = reindent_source_lines(_replace_child_name_in_lines(coop_inlined_by_name[nm], (st, ad) if ad else (st,), cs, child_simple, base_simple), base_body_indent)
            elif _class_body_stmt_shares_line(child.node, child.node.body, i):
                child_reps: list[tuple[int, int, int, str]] = []
                if child_simple != base_simple:
                    for sub_n in ast.walk(st):
                        nm_n = as_ast(sub_n, ast.Name)
                        if nm_n and nm_n.id == child_simple and is_load_context(nm_n.ctx) and (ec_n := end_column_offsets(nm_n)):
                            child_reps.append((nm_n.lineno, nm_n.col_offset, ec_n[0], base_simple))
                reind = _slice_exact_stmt_lines(st, child_lines, base_body_indent, child_reps)
                if ad:
                    reind = [*reind, *_slice_exact_stmt_lines(ad, child_lines, base_body_indent)]
            else:
                raw_block = _replace_child_name_in_lines(list(child_lines[cs - 1:ce]), (st, ad) if ad else (st,), cs, child_simple, base_simple)
                reind = reindent_source_lines(raw_block, base_body_indent)
            if force_field_kw_only is not None and _is_dataclass_field_stmt(st):
                dc_only = reind[:1]
                reind = [*_mark_dataclass_field_kw_only(st, dc_only, force_field_kw_only), *reind[1:]]
            if nm and nm in base_stmt_by_name:
                NeedsInput.fail_if(nm in base_shared_stmt_names, f'`{base.qualname}.{nm}` shares a single/semicolon line on `{base.qualname}`; split lines before replacing overridden member.', NeededInput.PROOF)
                if nm in base_classvar_ann_by_name and as_ast(st, ast.Assign):
                    if reind:
                        first_ln = reind[0]
                        eq_pos = first_ln.find('=')
                        if eq_pos > 0 and first_ln[:eq_pos].strip() == nm:
                            reind = [f'{base_body_indent}{nm}: {base_classvar_ann_by_name[nm]} ={first_ln[eq_pos + 1:]}', *reind[1:]]
                bs, be = base_stmt_by_name[nm]
                replaced_base_spans.append((bs, be, tuple(reind)))
            elif _is_dataclass_field_stmt(st):
                new_field_lines.extend(reind)
            else:
                new_other_lines.extend(reind)

        # Build edits on base class cleanly without overlapping line spans
        rationale = self.rationale or f'Fold sole subclass `{child.qualname}` upward into `{base.qualname}` and redirect references to `{base.qualname}`.'
        edits: list[NominalSourceEdit] = []
        base_s, base_e = _class_line_bounds(base.node)
        base_header = ClassHeaderSpanSourceAuthority(base.node, base_source)
        prom_base_nodes = [b for b in extra_base_nodes if not base_is_constructed and _base_simple_name(b) not in frozenset(_base_simple_name(bb) for bb in base.node.bases)]
        single_line_base = len(base.node.body) == 1 and base.node.body[0].lineno <= base_header.end_line and isinstance(base.node.body[0], (ast.Pass, ast.Expr)) and (isinstance(base.node.body[0], ast.Pass) or (isinstance(base.node.body[0].value, ast.Constant) and base.node.body[0].value.value is Ellipsis))
        needs_base_body_change = bool(new_field_lines or new_other_lines or replaced_base_spans)
        needs_base_hdr_change = bool(prom_base_nodes or xfer_dec_lines)

        if single_line_base and needs_base_body_change:
            rebuilt_bases = (*(base_header.item_source_in(base_header.source, b) for b in base.node.bases), *(ast.unparse(b) for b in prom_base_nodes))
            kws = tuple(base_header.item_source_in(base_header.source, k) for k in base.node.keywords)
            hdr_raw = base_lines[base.node.lineno - 1]
            st0 = base.node.body[0]
            hdr_prefix = hdr_raw.encode('utf-8')[:st0.col_offset].decode('utf-8').rstrip()
            if prom_base_nodes:
                hdr_lines_t = base_header.with_items(rebuilt_bases, kws) if kws else base_header.with_base_items(rebuilt_bases)
                hdr_prefix = ''.join(hdr_lines_t).rstrip()
                if hdr_prefix.endswith('pass') or hdr_prefix.endswith('...'):
                    hdr_prefix = hdr_prefix.rsplit(':', 1)[0] + ':'
            hdr_out = (*xfer_dec_lines, f'{hdr_prefix}\n', *new_field_lines, *new_other_lines)
            merged_base_lines: tuple[str, ...] | None = hdr_out
        elif needs_base_hdr_change or needs_base_body_change:
            # Construct complete replacement block for base_s..base_e in memory -> guaranteed zero internal span conflicts!
            block_lines = list(base_lines[base_s - 1:base_e])
            # 1. Replace overridden/abstract spans bottom-up
            for bs, be, rep_lines in sorted(replaced_base_spans, key=lambda x: x[0], reverse=True):
                block_lines[bs - base_s:be - base_s + 1] = list(rep_lines)
            # Compute index shift from replacements for insertion anchors
            def _shifted_end(orig_ln: int) -> int:
                shift = 0
                for bs, be, rep_lines in replaced_base_spans:
                    if be < orig_ln:
                        shift += len(rep_lines) - (be - bs + 1)
                return orig_ln - base_s + shift
            # 2. Insert new_field_lines after base's last field (or start of body)
            if new_field_lines:
                last_field_idx = -1
                for i, bst in enumerate(base.node.body):
                    if _is_dataclass_field_stmt(bst) or (isinstance(bst, ast.AnnAssign) and _ast_leaf_name(bst.annotation) == 'KW_ONLY'):
                        last_field_idx = i
                if last_field_idx >= 0:
                    anchor = base.node.body[last_field_idx]
                    anc_end = anchor.end_lineno or anchor.lineno
                    next_after_idx = last_field_idx + 1
                    if (ad := _following_attr_doc(base.node.body, last_field_idx)):
                        anc_end = ad.end_lineno or ad.lineno
                        next_after_idx = last_field_idx + 2
                    NeedsInput.fail_if(anc_end <= base.node.lineno or (next_after_idx < len(base.node.body) and statement_start_line(base.node.body[next_after_idx]) <= anc_end), f'`{base.qualname}` shares its last field line with the class header or a following non-field statement; split lines before folding fields.', NeededInput.PROOF)
                    ins_idx = _shifted_end(anc_end) + 1
                    block_lines[ins_idx:ins_idx] = list(new_field_lines)
                else:
                    b_body = base.node.body
                    if len(b_body) == 1 and isinstance(b_body[0], ast.Pass):
                        p_idx = b_body[0].lineno - base_s
                        block_lines[p_idx:p_idx + 1] = [*new_field_lines, *new_other_lines]
                        new_other_lines = []
                    else:
                        ins_after = b_body[0].end_lineno or b_body[0].lineno if (b_body and _is_docstring_or_pass(b_body[0], 0)) else base_header.end_line
                        ins_idx = _shifted_end(ins_after) + 1
                        block_lines[ins_idx:ins_idx] = list(new_field_lines)
            # 3. Append new_other_lines at end (or replace sole `pass`)
            if new_other_lines:
                b_body = base.node.body
                if _is_sole_pass_body(b_body) and not replaced_base_spans:
                    p_idx = b_body[0].lineno - base_s
                    block_lines[p_idx:p_idx + 1] = list(new_other_lines)
                else:
                    if block_lines and not block_lines[-1].endswith('\n'):
                        block_lines[-1] = block_lines[-1] + '\n'
                    block_lines.extend(new_other_lines)
            # 4. Update base header if promoting extra bases
            if prom_base_nodes:
                rebuilt_bases = (*(base_header.item_source_in(base_header.source, b) for b in base.node.bases), *(ast.unparse(b) for b in prom_base_nodes))
                kws = tuple(base_header.item_source_in(base_header.source, k) for k in base.node.keywords)
                hdr_lines_t = base_header.with_items(rebuilt_bases, kws) if kws else base_header.with_base_items(rebuilt_bases)
                block_lines[base_header.start_line - base_s:base_header.end_line - base_s + 1] = list(hdr_lines_t)
            # 5. Prepend transferred decorators
            if xfer_dec_lines:
                block_lines[0:0] = list(xfer_dec_lines)
            merged_base_lines = tuple(block_lines)
        else:
            merged_base_lines = None

        raw_s, raw_e = _class_line_bounds(child.node)
        cs_lines = child_source.splitlines(keepends=True)
        relocate_to_child = False
        if child.file_path == base.file_path and base_s < raw_s:
            if base_mod is not None:
                has_fut = _module_has_future_annotations(base_mod)
                mid_stmts = [ms for ms in base_mod.body if base_e < statement_start_line(ms) < raw_s]
                if mid_stmts:
                    mid_defined = {nm_d for ms in mid_stmts for nm_d in _top_level_defined_names(ms)}
                    eager_child = _collect_eager_load_names(child.node, has_future_annotations=has_fut)
                    for pb in prom_base_nodes:
                        eager_child |= _collect_eager_load_names(ast.Expr(value=pb), has_future_annotations=has_fut)
                    if forward_hits := (eager_child & mid_defined):
                        if any(base_simple in _collect_eager_load_names(ms, has_future_annotations=has_fut) for ms in mid_stmts):
                            raise NeedsInput(f'collapsing `{child.qualname}` into `{base.qualname}` creates an import-time evaluation cycle across intervening declaration(s) {sorted(forward_hits)}.', NeededInput.PROOF)
                        relocate_to_child = True

        if relocate_to_child:
            del_bs, del_be = _trimmed_class_delete_bounds(base_lines, base_s, base_e)
            del_be = min(del_be, raw_s - 1)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=del_bs, end_line=del_be, replacement_lines=(), rationale=rationale))
            final_merged = merged_base_lines if merged_base_lines is not None else tuple(base_lines[base_s - 1:base_e])
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=child.file_path, start_line=raw_s, end_line=raw_e, replacement_lines=final_merged, rationale=rationale))
            base_s, base_e = del_bs, del_be
            del_s, del_e = raw_s, raw_e
        else:
            if merged_base_lines is not None:
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_s, end_line=base_e, replacement_lines=merged_base_lines, rationale=rationale))
            del_s, del_e = _trimmed_class_delete_bounds(cs_lines, raw_s, raw_e)
            if child.file_path == base.file_path and base_e < raw_s:
                del_s = max(del_s, base_e + 1)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=child.file_path, start_line=del_s, end_line=del_e, replacement_lines=(), rationale=rationale))

        # Add harvested imports into base.file_path
        if base_imports_to_add:
            bb_imp = _TopLevelBindingsCollector(base_parsed.module_name)
            bb_imp.collect_module(base_mod)
            edits.append(_append_import_lines_edit(base.file_path, base_source, base_mod, bb_imp.import_nodes, base_imports_to_add, frozenset(), rationale))

        # Rewrite all references & imports of child -> base across the repo (fast unified path: only inspects modules containing `child_simple`!)
        same_file = child.file_path == base.file_path
        imp_edges = _cached_import_edges(snapshot) if not same_file else {}
        child_bindings = _bindings_for_parsed_module(child_parsed, child_parsed.module_name, child.file_path)
        child_bindings.collect_module(child_mod)
        if same_file:
            base_local_in_child = base_simple
            excl_ranges: tuple[tuple[int, int], ...] = ((del_s, del_e), (base_s, base_e))
            # Refuse if base's own lines reference child_simple (would collide with edits on base)
            base_self_upd, base_refs_child = _rewrite_module_child_refs_to_base(
                child_source,
                ast.Module(body=[base.node], type_ignores=[]),
                child_simple,
                base_simple,
            )
            if base_refs_child:
                raise NeedsInput(f'`{base.qualname}` references its sole subclass `{child.qualname}` inside `{base.qualname}` body.', NeededInput.PROOF)
        else:
            base_local_in_child = next((_base_simple_name(b) for b in child.node.bases if _base_simple_name(b) == base_simple), base_simple)
            if base_local_in_child not in child_bindings.all_bound:
                base_local_in_child = base_simple
            excl_ranges = ((del_s, del_e),)
        upd_child, _ = _rewrite_module_child_refs_to_base(
            child_source,
            child_mod,
            child_simple,
            base_local_in_child,
            excluded_node_ids=frozenset((id(child.node),)),
            excluded_line_ranges=excl_ranges,
        )
        for ln, new_ln in sorted(upd_child.items()):
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=child.file_path, start_line=ln, end_line=ln, replacement_lines=(new_ln,), rationale=rationale))

        # Rewrite every other module importing child_simple from child_parsed.module_name
        for parsed in snapshot.parsed_modules:
            if parsed.file_path == child.file_path or child_simple not in parsed.source:
                continue
            ptree = as_ast(parsed.module, ast.Module)
            if ptree is None:
                continue
            pbindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            pbindings.collect_module(ptree)
            if parsed.file_path == base.file_path and any(
                ((res := pbindings._resolve_import_from_module(im)) == child_parsed.module_name or res.endswith(f'.{child_parsed.module_name}'))
                and any(a.name == child_simple for a in im.names)
                for im in iter_ast_nodes(ptree, ast.ImportFrom)
            ):
                raise NeedsInput(f'`{base.file_path}` imports its own subclass `{child_simple}`; resolve that circular import before collapsing.', NeededInput.PROOF)
            upd_p, used_p = _rewrite_module_child_refs_to_base(parsed.source, ptree, child_simple, base_simple)
            imp_edits, added_top_edge = _redirect_consumer_from_imports(
                file_path=parsed.file_path,
                parsed_source=parsed.source,
                tree=ptree,
                bindings=pbindings,
                valid_source_modules=(child_parsed.module_name,),
                primary_source_module=child_parsed.module_name,
                old_name=child_simple,
                target_module=base_parsed.module_name,
                new_name=base_simple,
                uses_new_name=used_p,
                same_defining_file=same_file,
                rationale=rationale,
            )
            if not imp_edits:
                continue
            if added_top_edge and _mod_reaches(imp_edges, base_parsed.module_name, parsed.module_name):
                raise NeedsInput(f'redirecting `{child_simple}` -> `{base_simple}` in `{parsed.file_path}` would create an import cycle with `{base_parsed.module_name}`.', NeededInput.PROOF)
            edits.extend(imp_edits)
            for ln, new_ln in sorted(upd_p.items()):
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=parsed.file_path, start_line=ln, end_line=ln, replacement_lines=(new_ln,), rationale=rationale))

        return tuple(edits)


def collapse_sole_subclass_operation(target_file: str, target_class: str, *, rationale: str = '') -> CollapseSoleSubclassOperation:
    return CollapseSoleSubclassOperation(target=SourceRewriteTarget.for_symbol(str(Path(target_file).resolve()), target_class), rationale=rationale)


__all__ = ('CollapseSoleSubclassOperation', 'collapse_sole_subclass_operation')
