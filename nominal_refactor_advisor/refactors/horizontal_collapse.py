from __future__ import annotations
import ast
import builtins
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import optional_values, statement_start_line
from nominal_refactor_advisor.ast_projection import iter_ast_preorder, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import QueryClassRecord
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _REGISTERING_FAMILY_BASE_NAMES, _TopLevelBindingsCollector, _ancestor_init_subclass_is_non_enumerating, _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _declared_member_names, _module_has_future_annotations, _non_direct_import_refusal_reason, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _snapshot_modules_by_token, _string_import_refusal_reason
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder, _import_from_remaining_line
from nominal_refactor_advisor.semantic_match import as_ast, is_load_context, iter_ast_nodes, name_id
from typing import ClassVar

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_DATACLASS_DEFAULT_KEYS: frozenset[str] = frozenset({'default', 'default_factory'})
_DATACLASS_DECORATOR_NAMES: frozenset[str] = frozenset({'dataclass', 'define', 'frozen', 'mutable', 'attrs', 's'})
_GENERIC_ALIAS_CANONICAL_NAMES: Mapping[str, str] = {'List': 'list', 'Dict': 'dict', 'Tuple': 'tuple', 'Set': 'set', 'FrozenSet': 'frozenset', 'Type': 'type'}
_BOILERPLATE_DUNDER_MEMBERS: frozenset[str] = frozenset({'__init__', '__new__', '__post_init__', '__repr__', '__str__', '__eq__', '__ne__', '__hash__', '__lt__', '__le__', '__gt__', '__ge__', '__init_subclass__', '__subclasshook__', '__class_getitem__', '__replace__', '__copy__', '__deepcopy__', '__getstate__', '__setstate__', '__reduce__', '__reduce_ex__', '__match_args__', '__slots__', '__dataclass_fields__', '__dataclass_params__'})
_STANDARD_INIT_SUBCLASS_PROVIDERS: frozenset[str] = frozenset({'builtins.object', 'typing.Generic', 'typing.Protocol', 'typing_extensions.Protocol'})
_DECLARED_FAMILY_CLASS_KEYWORDS: frozenset[str] = frozenset({'affix', 'declared_name'})
_REGISTRY_CLASS_KEYWORDS: frozenset[str] = frozenset({'registry_key', 'registry_config'}) | _DECLARED_FAMILY_CLASS_KEYWORDS
_NON_DECLARED_FAMILY_REGISTRY_KEYWORDS: frozenset[str] = _REGISTRY_CLASS_KEYWORDS - _DECLARED_FAMILY_CLASS_KEYWORDS
_STANDARD_METACLASS_NAMES: frozenset[str] = frozenset({'ABCMeta', 'type'})
_REGISTRATION_MEMBER_NAMES: frozenset[str] = frozenset({'__registry_config__', '__registry_key__', '__registry_family__', '__registry__'})
_DECLARED_FAMILY_BASE_NAMES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'FamilyMember'})
_ENUM_COMPAT_DECLARED_FAMILY_APIS: frozenset[str] = frozenset({'declared_name', 'declared_names', 'names', 'members', 'member_names', 'member_named', 'recorded_member', 'decode', 'members_with', 'by_name', 'display_label', 'compact_name', 'selection_key', 'member_selected', 'external_names', 'assessment_for'})
_DECLARED_FAMILY_API_ATTRS: frozenset[str] = _ENUM_COMPAT_DECLARED_FAMILY_APIS | frozenset({'decoded', 'encode', 'lookup', 'concrete_families', 'adapters', 'within'})
_NON_ENUM_DECLARED_FAMILY_APIS: frozenset[str] = _DECLARED_FAMILY_API_ATTRS - _ENUM_COMPAT_DECLARED_FAMILY_APIS
_DECLARED_FAMILY_CODEC_OWNERS: frozenset[str] = frozenset({'FieldCodec', 'TypedTable', 'LockedStore'})
_MAX_ABSORBABLE_OPTIONAL_FIELDS = 2


@dataclass(frozen=True, slots=True)
class _TextSpanEdit:
    lineno: int
    col_offset: int
    end_col_offset: int
    replacement: str
    end_lineno: int = 0
    @classmethod
    def for_node(cls, node: ast.expr, replacement: str) -> _TextSpanEdit:
        if (end_col := node.end_col_offset) is None: raise ValueError('Node lacks end_col_offset')
        return cls(node.lineno, node.col_offset, end_col, replacement, end_lineno=node.end_lineno or node.lineno)


@dataclass(frozen=True, slots=True)
class _ParamSpec:
    name: str
    has_default: bool
    kw_only: bool = False
    annotation: str = ''
@dataclass(frozen=True, slots=True)
class _AbsorbedOptionalField:
    name: str
    normalized_type: str
    field_line: str
    source_file_path: str
    expr_nodes: tuple[ast.AST, ...]
@dataclass(frozen=True, slots=True)
class _DuplicateClassSpec:
    cls_obj: OverlapClass
    module_name: str
    simple_name = AliasProperty[str]('cls_obj.facts.simple_name')
    params: tuple[_ParamSpec, ...]
    needs_positional_to_kw: bool
    absorbed_fields: tuple[_AbsorbedOptionalField, ...] = ()
    requires_boundary_containment: bool = False


def _flatten_union_arms(node: ast.expr) -> list[str]:
    match node:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right): return _flatten_union_arms(left) + _flatten_union_arms(right)
        case ast.Subscript(value=base, slice=slice_node):
            if (bn := _normalize_type_expr(base)) == 'Optional': return _flatten_union_arms(slice_node) + ['None']
            if bn == 'Union': return [arm for elem in (list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]) for arm in _flatten_union_arms(elem)]
    return [_normalize_type_expr(node)]


def _normalize_type_expr(node: ast.expr) -> str:
    match node:
        case ast.Constant(value=str() as inner) if inner.strip():
            try: return _normalize_type_expr(ast.parse(inner, mode='eval').body)
            except SyntaxError: return inner.strip()
        case ast.Constant(value=None): return 'None'
        case ast.Name(id=ident): return _GENERIC_ALIAS_CANONICAL_NAMES.get(ident, ident)
        case ast.Attribute(attr=tail): return _GENERIC_ALIAS_CANONICAL_NAMES.get(tail, tail)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right): return ' | '.join(sorted(set(_flatten_union_arms(left) + _flatten_union_arms(right))))
        case ast.Subscript(value=base, slice=slice_node):
            if (bn := _normalize_type_expr(base)) == 'Optional': return ' | '.join(sorted(set(_flatten_union_arms(slice_node) + ['None'])))
            if bn == 'Union': return ' | '.join(sorted(set(arm for elem in (list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]) for arm in _flatten_union_arms(elem))))
            return f"{bn}[{(', '.join(_normalize_type_expr(e) for e in slice_node.elts) if isinstance(slice_node, ast.Tuple) else _normalize_type_expr(slice_node))}]"
        case ast.Tuple(elts=elts): return ', '.join(_normalize_type_expr(e) for e in elts)
    return ast.unparse(node).strip()


def normalize_type_annotation_text(raw: str) -> str:
    if not (text := raw.strip()): return ''
    try: return _normalize_type_expr(ast.parse(text, mode='eval').body)
    except SyntaxError: return text


def _collect_bindings(parsed: ParsedModule, tree: ast.Module) -> _TopLevelBindingsCollector:
    b = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
    b.collect_module(tree)
    return b


def _mro_or_self(verdicts, symbol: str) -> tuple[str, ...]:
    try: return tuple(verdicts.linearized(symbol))
    except (ValueError, NeedsInput): return (symbol,)


_SOURCE_BYTE_LINES_CACHE: dict[tuple[int, int], tuple[bytes, ...]] = {}


def _fast_source_segment(source: str, node: ast.AST) -> str | None:
    lineno = getattr(node, 'lineno', None)
    end_lineno = getattr(node, 'end_lineno', None)
    col_offset = getattr(node, 'col_offset', None)
    end_col_offset = getattr(node, 'end_col_offset', None)
    if lineno is None or end_lineno is None or col_offset is None or end_col_offset is None:
        return None
    ck = (id(source), len(source))
    blines = _SOURCE_BYTE_LINES_CACHE.get(ck)
    if blines is None:
        if len(_SOURCE_BYTE_LINES_CACHE) >= 2048:
            _SOURCE_BYTE_LINES_CACHE.clear()
        blines = tuple(ln.encode('utf-8') for ln in source.splitlines(keepends=True))
        _SOURCE_BYTE_LINES_CACHE[ck] = blines
    if lineno < 1 or end_lineno > len(blines):
        return None
    if lineno == end_lineno:
        return blines[lineno - 1][col_offset:end_col_offset].decode('utf-8')
    parts = [blines[lineno - 1][col_offset:]]
    parts.extend(blines[lineno:end_lineno - 1])
    parts.append(blines[end_lineno - 1][:end_col_offset])
    return b''.join(parts).decode('utf-8')


def _source_segment_single_line(source: str, node: ast.AST) -> str:
    return seg if (seg := _fast_source_segment(source, node)) is not None else ast.unparse(node)


def _source_segment(source: str, node: ast.AST) -> str:
    seg = _fast_source_segment(source, node)
    return seg if seg is not None and '\n' not in seg else ast.unparse(node)


def _node_free_names(node: ast.AST) -> frozenset[str]:
    return frozenset(n.id for n in iter_ast_nodes(node, ast.Name) if is_load_context(n.ctx) and n.id not in _BUILTIN_NAMES)


def _class_init_node(node: ast.ClassDef) -> ast.FunctionDef | None:
    return next((st for st in node.body if isinstance(st, ast.FunctionDef) and st.name == '__init__'), None)


def _has_dataclass_decorator(node: ast.ClassDef) -> bool:
    return any(ast.unparse(dec).split('(', 1)[0].rsplit('.', 1)[-1].strip() in _DATACLASS_DECORATOR_NAMES for dec in node.decorator_list)


def _coalesce_line_span_edits(file_path: str, source: str, span_edits: Sequence[_TextSpanEdit], skip_lines: frozenset[int], rationale: str) -> list[SourceSpanEdit]:
    if not span_edits: return []
    src_bytes = source.encode('utf-8')
    line_starts = [0]
    for ln in src_bytes.splitlines(keepends=True): line_starts.append(line_starts[-1] + len(ln))
    active: list[tuple[int, int, int, int, str]] = []
    for it in span_edits:
        end_ln = it.end_lineno or it.lineno
        if not any(ln in skip_lines for ln in range(it.lineno, end_ln + 1)):
            active.append((it.lineno, end_ln, line_starts[it.lineno - 1] + it.col_offset, line_starts[end_ln - 1] + it.end_col_offset, it.replacement))
    if not active: return []
    active.sort(key=lambda t: (t[0], t[2], t[3]))
    clusters: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    for s_ln, e_ln, s_off, e_off, repl in active:
        if clusters and s_ln <= clusters[-1][1]:
            c_s, c_e, items = clusters[-1]
            items.append((s_off, e_off, repl))
            clusters[-1] = (c_s, max(c_e, e_ln), items)
        else: clusters.append((s_ln, e_ln, [(s_off, e_off, repl)]))
    edits: list[SourceSpanEdit] = []
    for c_s, c_e, items in clusters:
        base_off = line_starts[c_s - 1]
        original_b = updated_b = src_bytes[base_off:line_starts[c_e]]
        prev_start = len(updated_b) + 1
        for s_off, e_off, repl in sorted(items, key=lambda x: (x[0], x[1]), reverse=True):
            rel_s, rel_e = s_off - base_off, e_off - base_off
            NeedsInput.fail_if(rel_e > prev_start, f'overlapping rewrite spans on `{file_path}:{c_s}`; refactor nested call first.', NeededInput.PROOF)
            updated_b = updated_b[:rel_s] + repl.encode('utf-8') + updated_b[rel_e:]
            prev_start = rel_s
        if updated_b != original_b:
            updated = updated_b.decode('utf-8')
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=c_s, end_line=c_e, replacement_lines=tuple(updated.splitlines(keepends=True)), rationale=rationale))
    return edits


def _import_from_matches_module(bindings: _TopLevelBindingsCollector, imp: ast.ImportFrom, target_mod: str) -> bool:
    return (res := bindings._resolve_import_from_module(imp)) == target_mod or res.endswith(f'.{target_mod}')


def _active_targets_in_module[SpecT](*, parsed: ParsedModule, bindings: _TopLevelBindingsCollector, specs_by_name: Mapping[str, SpecT], dropped_by_module: Mapping[str, frozenset[str]]) -> dict[str, SpecT]:
    active = {name: specs_by_name[name] for name in dropped_by_module.get(parsed.module_name, frozenset()) if name in specs_by_name}
    for imp in bindings.import_nodes:
        if (imp_from := as_ast(imp, ast.ImportFrom)) is None: continue
        for src_mod, drop_names in dropped_by_module.items():
            if _import_from_matches_module(bindings, imp_from, src_mod):
                for alias in imp_from.names:
                    if alias.name in drop_names and alias.name in specs_by_name: active[alias.name] = specs_by_name[alias.name]
    return active


def _prune_dropped_imports_and_add_canonical(*, file_path: str, source: str, tree_mod: ast.Module, bindings: _TopLevelBindingsCollector, dropped_by_module: Mapping[str, frozenset[str]], canonical_file_path: str, canonical_module: str, canonical_name: str, needs_canonical_import: bool, extra_import_lines: Sequence[str], rationale: str) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    skip_lines: set[int] = set()
    first_imp: ast.ImportFrom | None = None
    first_src_mod = ''
    for imp in bindings.import_nodes:
        if (imp_from := as_ast(imp, ast.ImportFrom)) is None: continue
        drop_here: set[str] = set()
        matched_mod = ''
        for src_mod, drop_names in dropped_by_module.items():
            if _import_from_matches_module(bindings, imp_from, src_mod):
                for alias in imp_from.names:
                    if alias.name in drop_names:
                        NeedsInput.fail_if(alias.asname, f'`{alias.name}` is imported with alias `{alias.asname}` in `{file_path}`.', NeededInput.PROOF)
                        drop_here.add(alias.name)
                        matched_mod = src_mod
        if not drop_here: continue
        if first_imp is None: first_imp, first_src_mod = imp_from, matched_mod
        s_ln, e_ln = imp_from.lineno, imp_from.end_lineno or imp_from.lineno
        skip_lines.update(range(s_ln, e_ln + 1))
        rem = _import_from_remaining_line(imp_from, frozenset(drop_here))
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=s_ln, end_line=e_ln, replacement_lines=(rem,) if rem else (), rationale=rationale))
    pending: list[str] = []
    if needs_canonical_import and file_path != canonical_file_path and canonical_name not in bindings.all_bound:
        target_mod = canonical_module
        if first_imp is not None and (res := bindings._resolve_import_from_module(first_imp)).endswith(f'.{first_src_mod}') and (pfx := res[:-(len(first_src_mod) + 1)]) and not canonical_module.startswith(f'{pfx}.'):
            target_mod = f'{pfx}.{canonical_module}'
        pending.append(f'from {target_mod} import {canonical_name}')
    for line in extra_import_lines:
        if line not in pending: pending.append(line)
    if pending: edits.append(_append_import_lines_edit(file_path, source, tree_mod, bindings.import_nodes, tuple(pending), frozenset(skip_lines), rationale))
    return edits


def _prune_all_exports_edits(file_path: str, tree_mod: ast.Module, dropped_names: frozenset[str], rationale: str) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    finder = _AllExportFinder()
    for stmt in tree_mod.body: finder.visit(stmt)
    finder.append_prune_edit(edits, file_path, dropped_names, rationale)
    return edits


def _kw_bool_flag(keywords: Sequence[ast.keyword], key: str, fallback: bool) -> bool:
    val = next((kw.value for kw in keywords if kw.arg == key), None)
    return val.value if isinstance(val, ast.Constant) and type(val.value) is bool else fallback


def _init_params_from_def(init_fn: ast.FunctionDef) -> tuple[tuple[_ParamSpec, ...], bool]:
    args = init_fn.args
    pos_all = (*args.posonlyargs, *args.args)[1:]
    first_default = len(pos_all) - len(args.defaults)
    params = [_ParamSpec(name=a.arg, has_default=i >= first_default, kw_only=False, annotation=_normalize_type_expr(a.annotation) if a.annotation is not None else '') for i, a in enumerate(pos_all)]
    params.extend(_ParamSpec(name=a.arg, has_default=d is not None, kw_only=True, annotation=_normalize_type_expr(a.annotation) if a.annotation is not None else '') for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True))
    return (tuple(params), args.kwarg is not None)


def _dataclass_field_is_kw_only(node: ast.ClassDef) -> bool:
    return any(isinstance(d, ast.Call) and _kw_bool_flag(d.keywords, 'kw_only', False) for d in node.decorator_list)


def _annotation_is_classvar_or_initvar(ann: ast.expr) -> bool:
    return (isinstance(ann, ast.Subscript) and ((isinstance(ann.value, ast.Name) and ann.value.id in ('ClassVar', 'InitVar')) or (isinstance(ann.value, ast.Attribute) and ann.value.attr in ('ClassVar', 'InitVar')))) or (isinstance(ann, ast.Name) and ann.id in ('ClassVar', 'InitVar'))


def _dataclass_rhs_flags(val: ast.expr, default_kw_only: bool) -> tuple[bool, bool, bool]:
    if isinstance(val, ast.Call) and ((isinstance(val.func, ast.Name) and val.func.id == 'field') or (isinstance(val.func, ast.Attribute) and val.func.attr == 'field')):
        return (bool({kw.arg for kw in val.keywords if kw.arg} & _DATACLASS_DEFAULT_KEYS), _kw_bool_flag(val.keywords, 'kw_only', default_kw_only), _kw_bool_flag(val.keywords, 'init', True))
    return (True, default_kw_only, True)


def _dataclass_params_for_class(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> tuple[_ParamSpec, ...]:
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    ordered: dict[str, _ParamSpec] = {}
    for sym in reversed(_mro_or_self(verdicts, cls_obj.symbol)):
        if (facts := index.classes_by_symbol.get(sym)) is None or not facts.dataclass_declaration.generates_construction: continue
        anc_node = OverlapClass.for_symbol(snapshot, sym).node
        cls_kw_only = _dataclass_field_is_kw_only(anc_node)
        seen_kw_only = False
        for stmt in anc_node.body:
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=fname), annotation=ann, value=val):
                    if _normalize_type_expr(ann).strip('\'"').rsplit('.', 1)[-1] == 'KW_ONLY':
                        seen_kw_only = True; continue
                    if _annotation_is_classvar_or_initvar(ann): continue
                    dkw = cls_kw_only or seen_kw_only
                    if val is not None:
                        has_def, fkw, is_init = _dataclass_rhs_flags(val, dkw)
                        if not is_init: ordered.pop(fname, None); continue
                    else: has_def, fkw = (False, dkw)
                    ordered[fname] = _ParamSpec(name=fname, has_default=has_def, kw_only=fkw, annotation=_normalize_type_expr(ann))
    return tuple(ordered.values())


def _constructor_signature(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> tuple[tuple[_ParamSpec, ...], bool]:
    if (init_fn := _class_init_node(cls_obj.node)) is not None: return _init_params_from_def(init_fn)
    if cls_obj.facts.dataclass_declaration.generates_construction: return (_dataclass_params_for_class(snapshot, cls_obj), False)
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    for anc_sym in _mro_or_self(verdicts, cls_obj.symbol)[1:]:
        if anc_sym in index.classes_by_symbol and (anc_init := _class_init_node(OverlapClass.for_symbol(snapshot, anc_sym).node)) is not None:
            return _init_params_from_def(anc_init)
    return ((), False)


# ---------------------------------------------------------------------------
# Operation 2: MergeParallelClassesOperation (`merge-parallel-classes`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class ParallelBoundaryReplacement(CodemodPayloadRecord):
    boundary: SourceRewriteTarget
    replacement: SourceRewriteTarget
    def require_file_and_symbol_pair(self) -> tuple[str, str, str, str]:
        NeedsInput.fail_if(not self.boundary.file_path or not self.boundary.qualname, '`--replace-boundary` requires a non-empty BOUNDARY_FILE:func target.', NeededInput.OPERATION)
        NeedsInput.fail_if(not self.replacement.file_path or not self.replacement.qualname, '`--replace-boundary` requires a non-empty REPLACEMENT_FILE:target.', NeededInput.OPERATION)
        return (self.boundary.file_path, self.boundary.qualname, self.replacement.file_path, self.replacement.qualname)


def _has_top_level_symbol(tree: ast.Module, target_name: str) -> bool:
    for st in tree.body:
        match st:
            case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n) if n == target_name: return True
            case ast.Assign(targets=ts) if any(isinstance(t, ast.Name) and t.id == target_name for t in ts): return True
            case ast.AnnAssign(target=ast.Name(id=n)) if n == target_name: return True
            case ast.Import(names=ns) | ast.ImportFrom(names=ns) if any((a.asname or a.name) == target_name for a in ns): return True
    return False


def _resolve_snapshot_module(parsed_by_path: Mapping[str, ParsedModule], file_path: str) -> ParsedModule | None:
    if (direct := parsed_by_path.get(file_path)) is not None: return direct
    norm, resolved_target = file_path.replace('\\', '/').lstrip('./'), str(Path(file_path).resolve())
    matches = [m for k, m in parsed_by_path.items() if k == resolved_target or k.replace('\\', '/') == norm or k.replace('\\', '/').endswith(f'/{norm}')]
    return matches[0] if len(matches) == 1 else None


def _extract_absorbable_optional_fields(*, keep: OverlapClass, dup: OverlapClass, dup_parsed: ParsedModule, dup_params: Sequence[_ParamSpec], extra_on_dup: Sequence[str]) -> tuple[_AbsorbedOptionalField, ...]:
    if len(extra_on_dup) > _MAX_ABSORBABLE_OPTIONAL_FIELDS or not _has_dataclass_decorator(keep.node) or not _has_dataclass_decorator(dup.node): return ()
    dup_by_name = {p.name: p for p in dup_params}
    if any(not dup_by_name[n].has_default for n in extra_on_dup): return ()
    extra_set, src_lines, found = frozenset(extra_on_dup), dup_parsed.source.splitlines(), {}
    for stmt in dup.node.body:
        if (ann := as_ast(stmt, ast.AnnAssign)) is None or (fname := name_id(ann.target)) not in extra_set or not (opt_vals := optional_values(ann)): continue
        if ann.lineno != (ann.end_lineno or ann.lineno): return ()
        found[fname] = _AbsorbedOptionalField(name=fname, normalized_type=_normalize_type_expr(ann.annotation), field_line=src_lines[ann.lineno - 1].strip(), source_file_path=dup.file_path, expr_nodes=(ann.annotation, opt_vals[0]))
    return tuple(found[n] for n in extra_on_dup) if len(found) == len(extra_on_dup) else ()


def _validate_parallel_duplicate(*, snapshot: CodemodSourceSnapshot, keep: OverlapClass, keep_params: tuple[_ParamSpec, ...], keep_has_var_kwargs: bool, keep_members: frozenset[str], dup: OverlapClass, dup_parsed: ParsedModule, allow_missing_required_via_boundary: bool = False) -> _DuplicateClassSpec:
    NeedsInput.fail_if(dup.symbol == keep.symbol, f'`{dup.qualname}` is already the canonical class.', NeededInput.OPERATION)
    NeedsInput.fail_if(snapshot.overlap_class_index.descendant_symbols(dup.symbol), f'`{dup.qualname}` has subclasses; merge or re-parent its subclasses first.', NeededInput.PROOF)
    NeedsInput.fail_if((r := _registered_family_refusal_reason(snapshot, dup)), r, NeededInput.PROOF)
    NeedsInput.fail_if((r := _open_extension_ancestor_refusal_reason(snapshot, dup)), r, NeededInput.PROOF)
    NeedsInput.fail_if((r := _string_import_refusal_reason(snapshot, dup_parsed.module_name, dup.facts.simple_name)), r, NeededInput.PROOF)
    dup_params, dup_has_var_kwargs = _constructor_signature(snapshot, dup)
    NeedsInput.fail_if(dup_has_var_kwargs and not keep_has_var_kwargs, f'`{dup.qualname}.__init__` accepts `**kwargs` while `{keep.qualname}` does not.', NeededInput.PROOF)
    keep_by_name, dup_by_name = {p.name: p for p in keep_params}, {p.name: p for p in dup_params}
    absorbed: tuple[_AbsorbedOptionalField, ...] = ()
    if not keep_has_var_kwargs and (extra := sorted(set(dup_by_name) - set(keep_by_name))) and not (absorbed := _extract_absorbable_optional_fields(keep=keep, dup=dup, dup_parsed=dup_parsed, dup_params=dup_params, extra_on_dup=extra)):
        raise NeedsInput(f"`{dup.qualname}` accepts field/parameter(s) {', '.join(extra)} missing from `{keep.qualname}`.", NeededInput.PROOF)
    missing_req = sorted(p.name for p in keep_params if not p.has_default and ((dp := dup_by_name.get(p.name)) is None or dp.has_default))
    requires_boundary = False
    if missing_req:
        if not allow_missing_required_via_boundary:
            absent = [n for n in missing_req if n not in dup_by_name]
            defaulted = [n for n in missing_req if n in dup_by_name]
            parts = ([f"absent from `{dup.qualname}` ({', '.join(absent)})"] if absent else []) + ([f"defaulted on `{dup.qualname}` ({', '.join(defaulted)})"] if defaulted else [])
            raise NeedsInput(f"`{keep.qualname}` requires field/parameter(s) {', '.join(parts)}; add defaults on `{keep.qualname}` or supply `--replace-boundary` before merging.", NeededInput.PROOF)
        requires_boundary = True
    if (mismatched := [f'{p.name} ({p.annotation} vs {kp.annotation})' for p in dup_params if (kp := keep_by_name.get(p.name)) is not None and p.annotation and kp.annotation and p.annotation != kp.annotation]):
        raise NeedsInput(f"`{dup.qualname}` and `{keep.qualname}` have incompatible field/parameter type(s): {', '.join(mismatched)}.", NeededInput.PROOF)
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    dup_methods = {st.name for st in dup.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name != '__init__'}
    for anc in _mro_or_self(verdicts, dup.symbol):
        if (facts := index.classes_by_symbol.get(anc) or verdicts.ancestor(anc)) is not None: dup_methods.update(facts.method_names)
    if (missing_m := sorted((dup_methods - _BOILERPLATE_DUNDER_MEMBERS) - keep_members)):
        raise NeedsInput(f"`{dup.qualname}` supplies method(s) {', '.join(missing_m)} (directly or via MRO) absent from `{keep.qualname}`.", NeededInput.PROOF)
    dup_pos = tuple(p.name for p in dup_params if not p.kw_only)
    return _DuplicateClassSpec(cls_obj=dup, module_name=dup_parsed.module_name, params=dup_params, needs_positional_to_kw=tuple(p.name for p in keep_params if not p.kw_only)[:len(dup_pos)] != dup_pos, absorbed_fields=absorbed, requires_boundary_containment=requires_boundary)


def _identity_discrimination_probe(tree: ast.AST, keep_name: str, dup_names: frozenset[str]) -> tuple[int, str]:
    seen_stack: list[set[str]] = [set()]
    conflict = (0, '')
    def _note(expr: ast.expr, lineno: int) -> None:
        nonlocal conflict
        for n in iter_ast_nodes(expr, ast.Name):
            if n.id == keep_name or n.id in dup_names:
                seen_stack[-1].add(n.id)
                if keep_name in seen_stack[-1] and (d := next((x for x in dup_names if x in seen_stack[-1]), '')):
                    conflict = (lineno, d); return
    def _visit(node: ast.AST) -> None:
        if conflict[0]: return
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                seen_stack.append(set())
                try: visit_children(node, _visit)
                finally: seen_stack.pop()
            case ast.Call(func=ast.Name(id='isinstance' | 'issubclass'), args=[_, arg2, *_]):
                _note(arg2, node.lineno); visit_children(node, _visit)
            case ast.MatchClass(cls=cls_expr):
                _note(cls_expr, node.lineno); visit_children(node, _visit)
            case _: visit_children(node, _visit)
    _visit(tree)
    return conflict


def _collect_parallel_refs(tree: ast.AST, dups_by_name: Mapping[str, _DuplicateClassSpec], excluded_ids: frozenset[int], source: str, keep_name: str, *, in_keep_file: bool, keep_lineno: int, has_future_annotations: bool, retired_spans: tuple[tuple[int, int], ...]) -> tuple[str, list[_TextSpanEdit], bool]:
    span_edits: list[_TextSpanEdit] = []
    unsafe, rewrote_any = '', False
    def_depth = ann_depth = 0
    def _precedes_keep(ln: int) -> bool: return in_keep_file and def_depth == 0 and not (ann_depth > 0 and has_future_annotations) and ln < keep_lineno
    def _in_retired(ln: int) -> bool: return any(lo <= ln <= hi for lo, hi in retired_spans)
    def _visit_ann(expr: ast.expr | None) -> None:
        nonlocal ann_depth
        if expr is None: return
        ann_depth += 1
        try: _visit(expr)
        finally: ann_depth -= 1
    def _visit(node: ast.AST) -> None:
        nonlocal unsafe, rewrote_any, def_depth
        if id(node) in excluded_ids or unsafe: return
        match node:
            case ast.Import() | ast.ImportFrom(): return
            case ast.Assign(targets=[ast.Name(id='__all__')]): return
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list: _visit(dec)
                for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *(x for x in (node.args.vararg, node.args.kwarg) if x is not None)): _visit_ann(a.annotation)
                _visit_ann(node.returns)
                for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)): _visit(d)
                def_depth += 1
                try:
                    for st in node.body: _visit(st)
                finally: def_depth -= 1
            case ast.AnnAssign():
                _visit(node.target); _visit_ann(node.annotation)
                if node.value is not None: _visit(node.value)
            case ast.Call(func=ast.Name(id=ident)) if ident in dups_by_name:
                if _in_retired(node.lineno): return
                if (spec := dups_by_name[ident]).requires_boundary_containment:
                    unsafe = f'constructor call `{ident}(...)` at line {node.lineno} escapes declared `--replace-boundary`; `{keep_name}` requires additional field(s).'; return
                if _precedes_keep(node.lineno):
                    unsafe = f'import-time call `{ident}(...)` at line {node.lineno} precedes `{keep_name}` (line {keep_lineno}).'; return
                if node.args and spec.needs_positional_to_kw:
                    if node.end_col_offset is None:
                        unsafe = f'positional call `{ident}(...)` at line {node.lineno} lacks end_col_offset.'; return
                    if any(isinstance(a, ast.Starred) for a in node.args):
                        unsafe = f'starred positional call `{ident}(*...)` at line {node.lineno} cannot be reordered to match canonical field order.'; return
                    pos_params = tuple(p.name for p in spec.params if not p.kw_only)
                    if len(node.args) > len(pos_params):
                        unsafe = f'positional call `{ident}(...)` at line {node.lineno} passes {len(node.args)} arg(s) but only {len(pos_params)} positional param(s) known.'; return
                    for a in node.args: _visit(a)
                    for kw in node.keywords: _visit(kw)
                    if unsafe: return
                    is_multi = node.lineno != node.end_lineno
                    reordered = [f'{pn}={(ast.unparse(a) if is_multi else _source_segment(source, a))}' for pn, a in zip(pos_params, node.args)]
                    for kw in node.keywords:
                        vs = ast.unparse(kw.value) if is_multi else _source_segment(source, kw.value)
                        reordered.append(f'{kw.arg}={vs}' if kw.arg else f'**{vs}')
                    span_edits.append(_TextSpanEdit.for_node(node, f"{keep_name}({', '.join(reordered)})"))
                    rewrote_any = True
                    return
                visit_children(node, _visit)
            case ast.Name(id=ident) if ident in dups_by_name:
                if _in_retired(node.lineno): return
                if not is_load_context(node.ctx):
                    unsafe = f'`{ident}` is rebound at line {node.lineno} and cannot be safely merged.'; return
                if _precedes_keep(node.lineno):
                    unsafe = f'import-time reference `{ident}` at line {node.lineno} precedes `{keep_name}` (line {keep_lineno}).'; return
                span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(ident), keep_name))
                rewrote_any = True
            case _: visit_children(node, _visit)
    _visit(tree)
    return (unsafe, span_edits, rewrote_any)


@dataclass(frozen=True, kw_only=True)
class MergeParallelClassesOperation(RepositorySourceReprovedOperation):
    duplicates: tuple[SourceRewriteTarget, ...] = ()
    boundary_replacements: tuple[ParallelBoundaryReplacement, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if(not self.duplicates, '`merge-parallel-classes` requires at least one `--drop` duplicate class.', NeededInput.OPERATION)
        try: keep = OverlapClass.require(snapshot, self.target)
        except ValueError as exc: raise NeedsInput(f'`{self.target.qualname or self.target.target_id}` is not a rewritable `class` statement ({exc}); merge-parallel-classes requires a `class` statement.', NeededInput.OPERATION) from exc
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        keep_parsed = parsed_by_path[keep.file_path]
        keep_params, keep_has_var_kwargs = _constructor_signature(snapshot, keep)
        index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
        keep_m: set[str] = set(_declared_member_names(keep.node))
        for anc in _mro_or_self(verdicts, keep.symbol):
            if (facts := index.classes_by_symbol.get(anc) or verdicts.ancestor(anc)) is not None:
                keep_m.update(facts.method_names); keep_m.update(facts.direct_declared_member_names)
        keep_members = frozenset(keep_m)
        dup_objs: list[OverlapClass] = []
        for dt in self.duplicates:
            try: dup_objs.append(OverlapClass.require(snapshot, dt))
            except ValueError as exc: raise NeedsInput(f'duplicate `{dt.qualname or dt.target_id}` is not a rewritable `class` statement ({exc}); merge-parallel-classes requires a `class` statement.', NeededInput.OPERATION) from exc
        dup_specs = tuple(_validate_parallel_duplicate(snapshot=snapshot, keep=keep, keep_params=keep_params, keep_has_var_kwargs=keep_has_var_kwargs, keep_members=keep_members, dup=dc, dup_parsed=parsed_by_path[dc.file_path], allow_missing_required_via_boundary=bool(self.boundary_replacements)) for dc in dup_objs)
        dups_by_name: dict[str, _DuplicateClassSpec] = {}
        for spec in dup_specs:
            NeedsInput.fail_if(spec.simple_name in dups_by_name, f'duplicate class simple name `{spec.simple_name}` in merge batch.', NeededInput.OPERATION)
            dups_by_name[spec.simple_name] = spec
        rationale = self.rationale_text(f"Merges duplicate class(es) {', '.join(sorted(dups_by_name))} into canonical `{keep.qualname}` and deletes the duplicate declarations (Paper1 Thm 4.8).")
        resolved_boundaries: list[tuple[ParsedModule, str, int, int, ParsedModule, str]] = []
        retired_spans_by_file: dict[str, list[tuple[int, int]]] = {}
        for br in self.boundary_replacements:
            bfp, bsym, rfp, rsym = br.require_file_and_symbol_pair()
            bp = NeedsInput.require_some(_resolve_snapshot_module(parsed_by_path, bfp), f'Boundary file `{bfp}` was not found in repository snapshot.', NeededInput.OPERATION)
            rp = NeedsInput.require_some(_resolve_snapshot_module(parsed_by_path, rfp), f'Replacement file `{rfp}` was not found in repository snapshot.', NeededInput.OPERATION)
            b_tree, r_tree = as_ast(bp.module, ast.Module), as_ast(rp.module, ast.Module)
            NeedsInput.fail_if(b_tree is None or r_tree is None, 'Boundary or replacement module could not be parsed as an AST module.', NeededInput.PROOF)
            bfn = NeedsInput.require_some(next((st for st in b_tree.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == bsym), None), f'Boundary function `{bfp}:{bsym}` not found at top level.', NeededInput.OPERATION)
            bs, be = min((d.lineno for d in bfn.decorator_list), default=bfn.lineno), bfn.end_lineno or bfn.lineno
            NeedsInput.fail_if(not _has_top_level_symbol(r_tree, rsym), f'Replacement target `{rfp}:{rsym}` not found at top level.', NeededInput.OPERATION)
            resolved_boundaries.append((bp, bsym, bs, be, rp, rsym))
            retired_spans_by_file.setdefault(bp.file_path, []).append((bs, be))
        edits: list[NominalSourceEdit] = []
        absorbed_by_name: dict[str, _AbsorbedOptionalField] = {}
        for spec in dup_specs:
            for af in spec.absorbed_fields:
                NeedsInput.fail_if((ex := absorbed_by_name.get(af.name)) is not None and ex.normalized_type != af.normalized_type, f'Conflicting absorbed optional field `{af.name}` types across merged duplicates.', NeededInput.PROOF)
                absorbed_by_name.setdefault(af.name, af)
        absorbed_list = tuple(absorbed_by_name.values())
        keep_absorbed_imports: list[str] = []
        if absorbed_list:
            ins_line = keep.node.lineno
            for st in keep.node.body:
                if isinstance(st, ast.Expr) and ins_line == keep.node.lineno and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str) or isinstance(st, ast.AnnAssign): ins_line = st.end_lineno or st.lineno
            anchor = keep_parsed.source.splitlines(keepends=True)[ins_line - 1]
            body_indent = ' ' * (keep.node.col_offset + 4)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=keep.file_path, start_line=ins_line, end_line=ins_line, replacement_lines=(anchor if anchor.endswith('\n') else f'{anchor}\n', *(f'{body_indent}{f.field_line}\n' for f in absorbed_list)), rationale=rationale))
            if (keep_tree := as_ast(keep_parsed.module, ast.Module)) is not None:
                kb = _collect_bindings(keep_parsed, keep_tree)
                for af in absorbed_list:
                    if af.source_file_path != keep.file_path and (st := as_ast((sp := parsed_by_path[af.source_file_path]).module, ast.Module)) is not None:
                        sb = _collect_bindings(sp, st)
                        for ex_node in af.expr_nodes:
                            for nm in sorted(_node_free_names(ex_node)):
                                if nm not in kb.all_bound and nm in sb.all_bound and (imp := f'from {sp.module_name} import {nm}') not in keep_absorbed_imports:
                                    keep_absorbed_imports.append(imp)
        dropped_by_mod: dict[str, set[str]] = defaultdict(set)
        deleted_lines: dict[str, set[int]] = defaultdict(set)
        for bp, _bsym, bs, be, _rp, _rsym in resolved_boundaries:
            deleted_lines[bp.file_path].update(range(bs, be + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=bp.file_path, start_line=bs, end_line=be, replacement_lines=(), rationale=rationale))
        for spec in dup_specs:
            dropped_by_mod[spec.module_name].add(spec.simple_name)
            s_ln, e_ln = _class_line_bounds(spec.cls_obj.node)
            deleted_lines[spec.cls_obj.file_path].update(range(s_ln, e_ln + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=s_ln, end_line=e_ln, replacement_lines=(), rationale=rationale))
        frozen_dropped = {m: frozenset(ns) for m, ns in dropped_by_mod.items()}
        NeedsInput.fail_if((r := _non_direct_import_refusal_reason(snapshot, frozen_dropped, {s.simple_name: s.cls_obj.file_path for s in dup_specs})), r, NeededInput.PROOF)
        all_watch = frozenset(dups_by_name) | frozenset(rbr[1] for rbr in resolved_boundaries)
        keep_name = keep.facts.simple_name
        combined_dropped_mut: dict[str, set[str]] = defaultdict(set, {m: set(ns) for m, ns in frozen_dropped.items()})
        for bp, bsym, *_ in resolved_boundaries: combined_dropped_mut[bp.module_name].add(bsym)
        combined_dropped = {m: frozenset(ns) for m, ns in combined_dropped_mut.items()}
        visited_keep_file = False
        for parsed in snapshot.parsed_modules:
            if not any(n in parsed.source for n in all_watch) or (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
            if parsed.file_path == keep.file_path: visited_keep_file = True
            bindings = _collect_bindings(parsed, tree_mod)
            active_dups = _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=dups_by_name, dropped_by_module=frozen_dropped)
            active_bounds = [rbr for rbr in resolved_boundaries if rbr[1] in parsed.source and _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name={rbr[1]: rbr}, dropped_by_module={rbr[0].module_name: frozenset({rbr[1]})})]
            if not active_dups and not active_bounds: continue
            span_edits: list[_TextSpanEdit] = []
            rewrote_keep = False
            retired_spans = tuple(retired_spans_by_file.get(parsed.file_path, ()))
            if active_dups:
                if keep_name in parsed.source:
                    cline, cdup = _identity_discrimination_probe(tree_mod, keep_name, frozenset(active_dups))
                    NeedsInput.fail_if(cline, f'`{parsed.file_path}:{cline}` discriminates `{keep_name}` from `{cdup}` at runtime; merging would collapse distinct nominal identities (Paper1 Theorem 4.8).', NeededInput.PROOF)
                unsafe, p_edits, rewrote_keep = _collect_parallel_refs(tree_mod, active_dups, frozenset(id(s.cls_obj.node) for s in active_dups.values() if s.cls_obj.file_path == parsed.file_path), parsed.source, keep_name, in_keep_file=parsed.file_path == keep.file_path, keep_lineno=keep.node.lineno, has_future_annotations=_module_has_future_annotations(tree_mod), retired_spans=retired_spans)
                NeedsInput.fail_if(unsafe, f'`{parsed.file_path}`: {unsafe}', NeededInput.PROOF)
                span_edits.extend(p_edits)
            extra_imports = list(keep_absorbed_imports) if parsed.file_path == keep.file_path else []
            pruned_exports = set(active_dups)
            for bp, bsym, _bs, _be, rp, rsym in active_bounds:
                rewrote_b = False
                for n in iter_ast_nodes(tree_mod, ast.Name):
                    if n.id != bsym or any(lo <= n.lineno <= hi for lo, hi in retired_spans): continue
                    NeedsInput.fail_if(not is_load_context(n.ctx), f'`{parsed.file_path}`: `{n.id}` is rebound at line {n.lineno} and cannot be safely retargeted.', NeededInput.PROOF)
                    span_edits.append(_TextSpanEdit(n.lineno, n.col_offset, n.col_offset + len(n.id), rsym))
                    rewrote_b = True
                if rewrote_b and parsed.file_path != rp.file_path and not _has_top_level_symbol(tree_mod, rsym) and (imp := f'from {rp.module_name} import {rsym}') not in extra_imports:
                    extra_imports.append(imp)
                if parsed.file_path == bp.file_path: pruned_exports.add(bsym)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, span_edits, frozenset(deleted_lines.get(parsed.file_path, ())), rationale))
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=parsed.file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=combined_dropped, canonical_file_path=keep.file_path, canonical_module=keep_parsed.module_name, canonical_name=keep_name, needs_canonical_import=rewrote_keep, extra_import_lines=tuple(extra_imports), rationale=rationale))
            if parsed.file_path in deleted_lines and pruned_exports: edits.extend(_prune_all_exports_edits(parsed.file_path, tree_mod, frozenset(pruned_exports), rationale))
        if keep_absorbed_imports and not visited_keep_file and (kt := as_ast(keep_parsed.module, ast.Module)) is not None:
            kb = _collect_bindings(keep_parsed, kt)
            edits.append(_append_import_lines_edit(keep.file_path, keep_parsed.source, kt, kb.import_nodes, tuple(keep_absorbed_imports), frozenset(deleted_lines.get(keep.file_path, ())), rationale))
        return tuple(edits)


@dataclass(frozen=True, slots=True)
class SchemaSupersetDtoPair:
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
    max_extra_optional_on_dup: int = _MAX_ABSORBABLE_OPTIONAL_FIELDS,
) -> bool:
    if not keep_fields or not dup_fields:
        return False
    shared_names = set(keep_fields) & set(dup_fields)
    if len(shared_names) < min_shared:
        return False
    if any(not has_def and (fn not in dup_fields or dup_fields[fn][0]) for fn, (has_def, _) in keep_fields.items()):
        return False
    extra_on_dup = set(dup_fields) - set(keep_fields)
    if len(extra_on_dup) > max_extra_optional_on_dup or any(not dup_fields[fn][0] for fn in extra_on_dup):
        return False
    return dup_methods.issubset(keep_members) and all(
        not (dup_fields[fn][1] and keep_fields[fn][1] and dup_fields[fn][1] != keep_fields[fn][1])
        for fn in shared_names
    )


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
    pairs: list[SchemaSupersetDtoPair] = []
    used_as_keep: set[str] = set()
    for idx_keep, keep_rec in enumerate(recs):
        if keep_rec.fqn in claimed_drops or not (keep_fields := field_map_fn.get(keep_rec.fqn, {})):
            continue
        keep_members = member_names_fn.get(keep_rec.fqn, frozenset())
        drops = [
            d
            for i, d in enumerate(recs)
            if i != idx_keep
            and d.fqn not in claimed_drops
            and d.fqn not in used_as_keep
            and d.fqn not in sibling_used_fqns
            and d.short_name not in sibling_used_names
            and d.fqn not in non_collapsible_fqns
            and not index.all_subclasses(d.fqn)
            and keep_rec.is_dataclass_class == d.is_dataclass_class
            and is_schema_superset_dto_merge_compatible(
                keep_fields=keep_fields,
                dup_fields=field_map_fn.get(d.fqn, {}),
                keep_members=keep_members,
                dup_methods=method_names_fn.get(d.fqn, frozenset()),
            )
        ]
        if drops:
            used_as_keep.add(keep_rec.fqn)
            claimed_drops.update(d.fqn for d in drops)
            pairs.append(SchemaSupersetDtoPair(keep_rec=keep_rec, drop_recs=tuple(drops), jaccard=jaccard))
    return tuple(pairs)

__all__ = ('MergeParallelClassesOperation', 'ParallelBoundaryReplacement', 'SchemaSupersetDtoPair', 'is_schema_superset_dto_merge_compatible', 'select_schema_superset_dto_pairs')
