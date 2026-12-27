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
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation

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
class _ConstantGetterSpec:
    name: str
    is_property: bool
    return_expr_source: str
    return_expr_node: ast.expr
    return_annotation: str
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


def _extra_imports_for_expr_sources(*, exprs: Sequence[ast.AST], src_bindings: _TopLevelBindingsCollector, src_module: str, dst_bindings: _TopLevelBindingsCollector) -> tuple[str, ...]:
    needed: list[str] = []
    for expr_node in exprs:
        for name in sorted(_node_free_names(expr_node)):
            if name not in dst_bindings.all_bound and name in src_bindings.all_bound:
                line = src_bindings.import_stmt_by_name.get(name) or f'from {src_module} import {name}'
                if line not in needed: needed.append(line)
    return tuple(needed)


def _all_mro_non_init_method_names(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> frozenset[str]:
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    names = {st.name for st in cls_obj.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for anc_sym in _mro_or_self(verdicts, cls_obj.symbol):
        if (facts := (index.classes_by_symbol.get(anc_sym) or verdicts.ancestor(anc_sym))) is not None: names.update(facts.method_names)
    return frozenset(names - _BOILERPLATE_DUNDER_MEMBERS)


# ---------------------------------------------------------------------------
# Operation 1: CollapseHollowSubclassesOperation (`collapse-hollow-subclasses`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _HollowSubclassSpec:
    cls_obj: OverlapClass
    module_name: str
    simple_name = AliasProperty[str]('cls_obj.facts.simple_name')
    attr_bindings: tuple[tuple[str, str, ast.expr], ...]
    getters: tuple[_ConstantGetterSpec, ...]
    def kwarg_pairs(self) -> tuple[tuple[str, str, ast.expr], ...]:
        return (*self.attr_bindings, *((g.name, g.return_expr_source, g.return_expr_node) for g in self.getters))


def _extract_constant_getter(stmt: ast.FunctionDef, source: str, *, allow_class_static: bool = False) -> _ConstantGetterSpec | None:
    if any((stmt.args.posonlyargs, stmt.args.kwonlyargs, stmt.args.vararg, stmt.args.kwarg)): return None
    is_prop = is_cls = is_static = False
    for dec in stmt.decorator_list:
        match dec:
            case ast.Name(id='property'): is_prop = True
            case ast.Name(id='classmethod') if allow_class_static: is_cls = True
            case ast.Name(id='staticmethod') if allow_class_static: is_static = True
            case _: return None
    expected = 0 if is_static else 1
    if len(stmt.args.args) != expected: return None
    self_name = stmt.args.args[0].arg if expected else ''
    body = stmt.body[1:] if stmt.body and isinstance(stmt.body[0], ast.Expr) and isinstance(stmt.body[0].value, ast.Constant) and isinstance(stmt.body[0].value.value, str) else list(stmt.body)
    if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None: return None
    ret_expr = body[0].value
    if self_name and any(n.id == self_name for n in iter_ast_nodes(ret_expr, ast.Name)): return None
    kind = 'classmethod' if is_cls else 'staticmethod' if is_static else 'property' if is_prop else 'method'
    ret_ann = ast.unparse(stmt.returns) if stmt.returns is not None else ''
    return _ConstantGetterSpec(name=stmt.name, is_property=is_prop, return_expr_source=_source_segment(source, ret_expr), return_expr_node=ret_expr, return_annotation=f'{kind}|{ret_ann}' if allow_class_static else ret_ann)


def _extract_hollow_body_members(cls_node: ast.ClassDef, source: str, qualname: str, *, allow_declarative: bool = False, allow_declared_name_kw: bool = False, allow_dataclass: bool = False) -> tuple[list[tuple[str, str, ast.expr]], list[_ConstantGetterSpec]]:
    if not allow_declarative:
        extra_kws = [kw for kw in cls_node.keywords if not (allow_declared_name_kw and kw.arg == 'declared_name')]
        NeedsInput.fail_if(extra_kws, f'`{qualname}` passes class keywords and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
    if cls_node.decorator_list:
        if not (allow_dataclass and all(ast.unparse(d).split('(', 1)[0].rsplit('.', 1)[-1].strip() in _DATACLASS_DECORATOR_NAMES for d in cls_node.decorator_list)):
            raise NeedsInput(f'`{qualname}` carries class decorators and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
    attrs: list[tuple[str, str, ast.expr]] = []
    getters: list[_ConstantGetterSpec] = []
    for idx, stmt in enumerate(cls_node.body):
        match stmt:
            case ast.Pass(): continue
            case ast.Expr(value=ast.Constant(value=str())) if idx == 0: continue
            case ast.Expr(value=ast.Constant(value=x)) if x is Ellipsis: continue
            case ast.Assign(targets=[ast.Name(id='__slots__')], value=ast.Tuple(elts=[])): continue
            case ast.Assign(targets=[ast.Name(id=attr_name)], value=rhs) | ast.AnnAssign(target=ast.Name(id=attr_name), value=rhs) if rhs is not None:
                if isinstance(rhs, ast.Call) and ((isinstance(rhs.func, ast.Name) and rhs.func.id == 'field') or (isinstance(rhs.func, ast.Attribute) and rhs.func.attr == 'field')):
                    def_kw = next((kw.value for kw in rhs.keywords if kw.arg == 'default'), None)
                    if def_kw is None or any(kw.arg not in ('default', 'kw_only') for kw in rhs.keywords):
                        raise NeedsInput(f'`{qualname}.{attr_name}` uses `field(...)` with factory/metadata and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
                    rhs = def_kw
                attrs.append((attr_name, _source_segment(source, rhs), rhs))
            case ast.FunctionDef() as fn_stmt:
                g = NeedsInput.require_some(_extract_constant_getter(fn_stmt, source, allow_class_static=allow_declarative), f'`{qualname}.{fn_stmt.name}` is non-trivial behavior; only config attributes and constant-returning getters can collapse.', NeededInput.PROOF)
                getters.append(g)
            case _: raise NeedsInput(f'`{qualname}` contains unsupported statement at line {stmt.lineno}.', NeededInput.PROOF)
    NeedsInput.fail_if(not attrs and not getters and not (allow_declarative and cls_node.keywords), f'`{qualname}` declares no config attributes or getter; use `merge-parallel-classes` or delete it directly.', NeededInput.PROOF)
    return (attrs, getters)


def is_hollow_subclass_ast_compatible(cls_node: ast.ClassDef, source: str, *, allow_declared_name_kw: bool = False, allow_dataclass: bool = False) -> bool:
    try: _extract_hollow_body_members(cls_node, source, cls_node.name, allow_declared_name_kw=allow_declared_name_kw, allow_dataclass=allow_dataclass); return True
    except NeedsInput: return False


def _inspect_hollow_subclass(snapshot: CodemodSourceSnapshot, base: OverlapClass, sub: OverlapClass, sub_parsed: ParsedModule, *, allow_declared_family: bool = True) -> _HollowSubclassSpec:
    NeedsInput.fail_if(sub.facts.is_abstract, f'`{sub.qualname}` is abstract and cannot be collapsed.', NeededInput.PROOF)
    NeedsInput.fail_if(snapshot.overlap_class_index.descendant_symbols(sub.symbol), f'`{sub.qualname}` has subclasses of its own; collapse leaf subclasses only.', NeededInput.PROOF)
    NeedsInput.fail_if(len(sub.node.bases) != 1 or base.symbol not in sub.facts.resolved_base_symbols, f'`{sub.qualname}` must inherit solely from `{base.qualname}`.', NeededInput.PROOF)
    NeedsInput.fail_if((r := _registered_family_refusal_reason(snapshot, sub, allow_declared_family=allow_declared_family)), r, NeededInput.PROOF)
    NeedsInput.fail_if((r := _open_extension_ancestor_refusal_reason(snapshot, sub)), r, NeededInput.PROOF)
    NeedsInput.fail_if((r := _string_import_refusal_reason(snapshot, sub_parsed.module_name, sub.facts.simple_name)), r, NeededInput.PROOF)
    attrs, getters = _extract_hollow_body_members(sub.node, sub_parsed.source, sub.qualname, allow_declared_name_kw=allow_declared_family, allow_dataclass=True)
    return _HollowSubclassSpec(cls_obj=sub, module_name=sub_parsed.module_name, attr_bindings=tuple(attrs), getters=tuple(getters))


def _collect_hollow_refs(tree: ast.AST, specs_by_name: Mapping[str, _HollowSubclassSpec], excluded_ids: frozenset[int], source: str, base_name: str) -> tuple[str, list[_TextSpanEdit], set[str], set[str]]:
    span_edits: list[_TextSpanEdit] = []
    rewritten_calls: set[str] = set()
    rewritten_anns: set[str] = set()
    unsafe = ''
    ann_depth = 0
    def _visit_ann(node: ast.AST | None) -> None:
        nonlocal ann_depth
        if node is None: return
        ann_depth += 1
        _visit(node)
        ann_depth -= 1
    def _visit(node: ast.AST) -> None:
        nonlocal unsafe
        if id(node) in excluded_ids or unsafe: return
        match node:
            case ast.Import() | ast.ImportFrom(): return
            case ast.Assign(targets=[ast.Name(id='__all__')]): return
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list: _visit(dec)
                for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *(x for x in (node.args.vararg, node.args.kwarg) if x is not None)):
                    _visit_ann(a.annotation)
                _visit_ann(node.returns)
                for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)): _visit(d)
                for st in node.body: _visit(st)
            case ast.AnnAssign():
                _visit(node.target)
                _visit_ann(node.annotation)
                if node.value is not None: _visit(node.value)
            case ast.TypeAlias(): _visit_ann(node.value)
            case ast.Call(func=ast.Name(id=ident)) if ident in specs_by_name and ann_depth == 0:
                spec = specs_by_name[ident]
                if node.end_col_offset is None:
                    unsafe = f'call `{ident}(...)` at line {node.lineno} lacks end_col_offset.'; return
                for a in node.args: _visit(a)
                for kw in node.keywords: _visit(kw)
                if unsafe: return
                if any(kw.arg is None for kw in node.keywords):
                    unsafe = f'call `{ident}(**...)` at line {node.lineno} unpacks kwargs that may collide with collapsed config attributes.'; return
                existing_kws = {kw.arg for kw in node.keywords if kw.arg is not None}
                injected = [f'{k}={v}' for k, v, _e in spec.kwarg_pairs() if k not in existing_kws]
                if node.lineno != node.end_lineno:
                    parts = [ast.unparse(a) for a in node.args] + [f'{kw.arg}={ast.unparse(kw.value)}' for kw in node.keywords if kw.arg is not None] + injected
                else:
                    call_src = ast.get_source_segment(source, node) or ast.unparse(node)
                    parts = [p for p in (call_src[call_src.find('(') + 1:-1].strip(), *injected) if p]
                span_edits.append(_TextSpanEdit.for_node(node, f"{base_name}({', '.join(parts)})"))
                rewritten_calls.add(ident)
            case ast.Name(id=ident) if ident in specs_by_name:
                if ann_depth > 0:
                    span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(ident), base_name))
                    rewritten_anns.add(ident)
                else:
                    unsafe = f'`{ident}` is referenced outside a direct instantiation call at line {node.lineno}; collapsing it would break nominal type/class-value references (Paper1 Theorem 4.8).'
            case _: visit_children(node, _visit)
    _visit(tree)
    return (unsafe, span_edits, rewritten_calls, rewritten_anns)


def _base_attr_annotation_and_default(base_node: ast.ClassDef, attr_name: str) -> tuple[str, str, ast.AnnAssign | None]:
    for stmt in base_node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=ann, value=val) if name == attr_name:
                if isinstance(ann, ast.Subscript) and ((isinstance(ann.value, ast.Name) and ann.value.id == 'ClassVar') or (isinstance(ann.value, ast.Attribute) and ann.value.attr == 'ClassVar')):
                    return (ast.unparse(ann.slice), ast.unparse(val) if val is not None else '', stmt)
                return (ast.unparse(ann), ast.unparse(val) if val is not None else '', None)
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if name == attr_name: return ('', ast.unparse(val), None)
    return ('', '', None)


def _synthesize_base_parameterization_edits(*, snapshot: CodemodSourceSnapshot, base: OverlapClass, base_source: str, specs: Sequence[_HollowSubclassSpec], rationale: str) -> list[SourceSpanEdit]:
    ordered_attrs = list(dict.fromkeys(attr_name for spec in specs for attr_name, _r, _n in spec.attr_bindings))
    all_getters = [g for spec in specs for g in spec.getters]
    NeedsInput.fail_if(len((gnames := {g.name for g in all_getters})) > 1, f'collapsed subclasses override multiple distinct methods {sorted(gnames)}; collapse one method family at a time.', NeededInput.PROOF)
    shared_getter = all_getters[0] if all_getters else None
    all_params = ordered_attrs + ([shared_getter.name] if shared_getter is not None and shared_getter.name not in ordered_attrs else [])
    existing_params, has_var_kwargs = _constructor_signature(snapshot, base)
    missing_params = [n for n in all_params if n not in {p.name for p in existing_params}]
    raw_spans: list[tuple[int, int, tuple[str, ...]]] = []
    indent = ' ' * (base.node.col_offset + 4)
    if shared_getter is not None:
        g_stmt = next((st for st in base.node.body if isinstance(st, ast.FunctionDef) and st.name == shared_getter.name), None)
        NeedsInput.fail_if(g_stmt is None, f'`{base.qualname}` does not declare `{shared_getter.name}`; declare it on `{base.qualname}` before collapsing constant-getter subclasses.', NeededInput.SOURCE_CHANGE)
        glines = ([f'{indent}@property\n'] if shared_getter.is_property else []) + [f"{indent}def {shared_getter.name}(self){(f' -> {shared_getter.return_annotation}' if shared_getter.return_annotation else '')}:\n", f'{indent}    return self._{shared_getter.name}\n']
        raw_spans.append((statement_start_line(g_stmt), g_stmt.end_lineno or g_stmt.lineno, tuple(glines)))
    if not missing_params or has_var_kwargs:
        return [SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s, end_line=e, replacement_lines=ls, rationale=rationale) for s, e, ls in raw_spans]
    NeedsInput.fail_if(_class_init_node(base.node) is not None, f"`{base.qualname}.__init__` already exists and does not accept parameter(s) {', '.join(missing_params)}; add them to `{base.qualname}.__init__` first.", NeededInput.SOURCE_CHANGE)
    if base.facts.dataclass_declaration.generates_construction:
        added_dc_lines: list[str] = []
        for pname in missing_params:
            if shared_getter is not None and pname == shared_getter.name:
                ann = shared_getter.return_annotation or 'object'
                added_dc_lines.append(f'{indent}_{pname}: {ann} | None = None\n')
            else:
                ann, default_expr, cv_stmt = _base_attr_annotation_and_default(base.node, pname)
                ann = ann or 'object'
                line = f'{indent}{pname}: {ann} = {default_expr}\n' if default_expr else f'{indent}{pname}: {ann} | None = None\n'
                if cv_stmt is not None:
                    raw_spans.append((cv_stmt.lineno, cv_stmt.end_lineno or cv_stmt.lineno, (line,)))
                else:
                    added_dc_lines.append(line)
        if added_dc_lines:
            insert_anchor = next((st for st in reversed(base.node.body) if isinstance(st, (ast.AnnAssign, ast.Assign))), None)
            ins_line = (insert_anchor.end_lineno or insert_anchor.lineno) if insert_anchor is not None else (base.node.end_lineno or base.node.lineno)
            if (midx := next((i for i, (s, e, _l) in enumerate(raw_spans) if s <= ins_line <= e), None)) is not None:
                s, e, prior = raw_spans[midx]
                raw_spans[midx] = (s, e, (*prior, *added_dc_lines))
            else:
                tail = base_source.splitlines(keepends=True)[ins_line - 1]
                raw_spans.append((ins_line, ins_line, (tail if tail.endswith('\n') else f'{tail}\n', *added_dc_lines)))
        return [SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s, end_line=e, replacement_lines=ls, rationale=rationale) for s, e, ls in raw_spans]
    collapsed_syms, index = frozenset(s.cls_obj.symbol for s in specs), snapshot.overlap_class_index
    surviving_inheritors = tuple(sub_cls.qualname for sym in sorted(index.descendant_symbols(base.symbol)) if sym not in collapsed_syms and _class_init_node((sub_cls := OverlapClass.for_symbol(snapshot, sym)).node) is None and not _has_dataclass_decorator(sub_cls.node) and not any(anc != base.symbol and anc in index.classes_by_symbol and base.symbol in index.ancestor_symbols(anc) and (_class_init_node((ac := OverlapClass.for_symbol(snapshot, anc)).node) is not None or _has_dataclass_decorator(ac.node)) for anc in index.ancestor_symbols(sym)))
    param_chunks, assign_lines = [], []
    for pname in all_params:
        supplied_by_all = all(pname in {k for k, _r, _n in spec.kwarg_pairs()} for spec in specs)
        if shared_getter is not None and pname == shared_getter.name:
            NeedsInput.fail_if(surviving_inheritors, f"cannot synthesize required `__init__` parameter `{pname}` on `{base.qualname}`: surviving non-collapsed subclass(es) {', '.join(surviving_inheritors)} inherit `{base.qualname}.__init__` and would fail 0-arg construction.", NeededInput.PROOF)
            ann, default_expr, field_target = shared_getter.return_annotation or 'object', '', f'_{pname}'
        else:
            ann, default_expr, cv_stmt = _base_attr_annotation_and_default(base.node, pname)
            ann = ann or 'object'
            if cv_stmt is not None: raw_spans.append((cv_stmt.lineno, cv_stmt.end_lineno or cv_stmt.lineno, (f"{indent}{pname}: {ann}{(f' = {default_expr}' if default_expr else '')}\n",)))
            field_target = pname
        param_chunks.append(f'{pname}: {ann} = {default_expr}' if default_expr else f'{pname}: {ann}' if supplied_by_all and not surviving_inheritors else f'{pname}: {ann} | None = None')
        assign_lines.append(f'{indent}    self.{field_target} = {pname}\n')
    init_lines = ('\n', f"{indent}def __init__(self, *, {', '.join(param_chunks)}) -> None:\n", *assign_lines)
    end_line = base.node.end_lineno or base.node.lineno
    if (midx := next((i for i, (s, e, _l) in enumerate(raw_spans) if s <= end_line <= e), None)) is not None:
        s, e, prior = raw_spans[midx]
        plist = list(prior)
        if plist and not plist[-1].endswith('\n'): plist[-1] = f'{plist[-1]}\n'
        raw_spans[midx] = (s, e, (*plist, *init_lines))
    else:
        tail = base_source.splitlines(keepends=True)[end_line - 1]
        raw_spans.append((end_line, end_line, (tail if tail.endswith('\n') else f'{tail}\n', *init_lines)))
    return [SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s, end_line=e, replacement_lines=ls, rationale=rationale) for s, e, ls in raw_spans]


def _node_accesses_subclasses_dunder(node: ast.AST) -> bool:
    bool_only_attr_ids: set[int] = set()
    for sub in ast.walk(node):
        if isinstance(sub, (ast.If, ast.IfExp)):
            test = sub.test
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test = test.operand
            if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr == '__subclasses__' and not test.args and not test.keywords:
                bool_only_attr_ids.add(id(test.func))
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'bool' and len(sub.args) == 1:
            arg0 = sub.args[0]
            if isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Attribute) and arg0.func.attr == '__subclasses__' and not arg0.args and not arg0.keywords:
                bool_only_attr_ids.add(id(arg0.func))
    return any(a.attr == '__subclasses__' and id(a) not in bool_only_attr_ids for a in iter_ast_nodes(node, ast.Attribute))


def _module_calls_subclasses_on_names(tree: ast.AST, target_names: frozenset[str]) -> int:
    for child in iter_ast_nodes(tree, ast.Attribute):
        if child.attr == '__subclasses__' and ((isinstance(child.value, ast.Name) and child.value.id in target_names) or (isinstance(child.value, ast.Attribute) and child.value.attr in target_names)):
            return child.lineno
    return 0


_DF_USAGE_SOURCE_RE = re.compile(
    r'\.(?:' + '|'.join(sorted(_DECLARED_FAMILY_API_ATTRS)) + r')\b'
    r'|\bissubclass\s*\('
    r'|\b(?:' + '|'.join(sorted(_DECLARED_FAMILY_CODEC_OWNERS)) + r')\b'
)
_DF_USAGE_MODULE_CACHE: dict[tuple[str, str], tuple[dict[str, tuple[str, int, str]], dict[str, tuple[str, int, str]], dict[str, frozenset[str]]]] = {}
_DF_USAGE_MODULE_CACHE_LIMIT = 4096


def _module_df_usage(parsed: ParsedModule) -> tuple[dict[str, tuple[str, int, str]], dict[str, tuple[str, int, str]], dict[str, frozenset[str]]]:
    fp = parsed.file_path
    ck = (fp, parsed.source_signature)
    entry = _DF_USAGE_MODULE_CACHE.get(ck)
    if entry is not None:
        return entry
    if _DF_USAGE_SOURCE_RE.search(parsed.source) is None or (tree_mod := as_ast(parsed.module, ast.Module)) is None:
        entry = ({}, {}, {})
    else:
        m_all: dict[str, tuple[str, int, str]] = {}
        m_non_enum: dict[str, tuple[str, int, str]] = {}
        m_enum_attrs: dict[str, set[str]] = {}
        for node in ast.walk(tree_mod):
            if isinstance(node, ast.Attribute):
                attr = node.attr
                on = name_id(node.value)
                if on is not None:
                    if attr in _ENUM_COMPAT_DECLARED_FAMILY_APIS:
                        m_enum_attrs.setdefault(on, set()).add(attr)
                    if attr in _DECLARED_FAMILY_API_ATTRS:
                        hit = (fp, node.lineno, f'calls/reads `DeclaredFamily` API `{on}.{attr}`')
                        if on not in m_all: m_all[on] = hit
                        if attr in _NON_ENUM_DECLARED_FAMILY_APIS and on not in m_non_enum: m_non_enum[on] = hit
            elif isinstance(node, ast.Call):
                if name_id(node.func) == 'issubclass':
                    for arg in node.args:
                        if (an := name_id(arg)) is not None:
                            hit = (fp, node.lineno, f'calls `issubclass(..., {an})`')
                            if an not in m_all: m_all[an] = hit
                            if an not in m_non_enum: m_non_enum[an] = hit
                elif isinstance(node.func, ast.Attribute) and (name_id(node.func.value) or '') in _DECLARED_FAMILY_CODEC_OWNERS:
                    for arg in node.args:
                        if (an := name_id(arg)) is not None:
                            hit = (fp, node.lineno, f'passes `{an}` to `{ast.unparse(node.func)}(...)`')
                            if an not in m_all: m_all[an] = hit
                            if an not in m_non_enum: m_non_enum[an] = hit
        entry = (m_all, m_non_enum, {k: frozenset(v) for k, v in m_enum_attrs.items()})
    if len(_DF_USAGE_MODULE_CACHE) >= _DF_USAGE_MODULE_CACHE_LIMIT:
        _DF_USAGE_MODULE_CACHE.clear()
    _DF_USAGE_MODULE_CACHE[ck] = entry
    return entry


def _find_declared_family_usage_hit(snapshot: CodemodSourceSnapshot, tracked_names: frozenset[str], *, allow_enum_compat_apis: bool = False) -> tuple[str, int, str] | None:
    by_tok = _snapshot_modules_by_token(snapshot)
    seen_fps: set[str] = set()
    for nm in tracked_names:
        for parsed in by_tok.get(nm, ()):
            if parsed.file_path in seen_fps:
                continue
            seen_fps.add(parsed.file_path)
            m_all, m_non_enum, _ = _module_df_usage(parsed)
            table = m_non_enum if allow_enum_compat_apis else m_all
            for tnm in tracked_names:
                if (hit := table.get(tnm)) is not None:
                    return hit
    return None


def _collect_enum_compat_df_apis(snapshot: CodemodSourceSnapshot, tracked_names: frozenset[str], extra_nodes: Sequence[ast.AST] = ()) -> frozenset[str]:
    used: set[str] = set()
    has_dn = snapshot.retained_operation_derivation(
        ('horizontal_collapse_has_declared_name_attr',),
        lambda: any('.declared_name' in p.source for p in snapshot.parsed_modules),
    )
    if has_dn:
        used.add('declared_name')
    for node in extra_nodes:
        for attr_node in iter_ast_nodes(node, ast.Attribute):
            if attr_node.attr in _ENUM_COMPAT_DECLARED_FAMILY_APIS:
                used.add(attr_node.attr)
    by_tok = _snapshot_modules_by_token(snapshot)
    seen_fps: set[str] = set()
    for nm in tracked_names:
        for parsed in by_tok.get(nm, ()):
            if parsed.file_path in seen_fps:
                continue
            seen_fps.add(parsed.file_path)
            _, _, m_enum_attrs = _module_df_usage(parsed)
            for tnm in tracked_names:
                if (attrs := m_enum_attrs.get(tnm)):
                    used.update(attrs)
    return frozenset(used)


def _hollow_family_discovery_refusal_reason(snapshot: CodemodSourceSnapshot, base: OverlapClass) -> str:
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    lineage: list[str] = list(_mro_or_self(verdicts, base.symbol))
    if len(lineage) == 1 and base.facts.resolved_base_symbols:
        seen, queue = {base.symbol}, list(base.facts.resolved_base_symbols)
        while queue:
            if (cur := queue.pop(0)) in seen: continue
            seen.add(cur); lineage.append(cur)
            if (anc := verdicts.ancestor(cur)) is not None: queue.extend(anc.resolved_base_symbols)
    lineage_names = {base.facts.simple_name}
    uses_df = any(sym.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES or ((af := index.classes_by_symbol.get(sym) or verdicts.ancestor(sym)) is not None and any(rb.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES for rb in af.declared_base_names)) for sym in lineage)
    for sym in lineage:
        if sym in _STANDARD_INIT_SUBCLASS_PROVIDERS or (sym_leaf := sym.rsplit('.', 1)[-1]) in _DECLARED_FAMILY_BASE_NAMES: continue
        if sym_leaf in _REGISTERING_FAMILY_BASE_NAMES: return f'`{base.qualname}` inherits registering family `{sym_leaf}`; collapsing subclasses would break automatic class registration.'
        if (facts := index.classes_by_symbol.get(sym) or verdicts.ancestor(sym)) is not None:
            lineage_names.add(facts.simple_name)
            if facts.declares_autoregister_meta or (facts.is_registration_authority and not uses_df): return f'`{facts.qualname}` is a registering family authority; collapsing subclasses of `{base.qualname}` would break automatic registration.'
            for rb in facts.declared_base_names:
                if (bl := rb.rsplit('.', 1)[-1]) not in _DECLARED_FAMILY_BASE_NAMES and bl in _REGISTERING_FAMILY_BASE_NAMES: return f'`{facts.qualname}` inherits registering family `{bl}`; collapsing subclasses of `{base.qualname}` would break registration.'
            if '__init_subclass__' in facts.method_names and not uses_df and not _ancestor_init_subclass_is_non_enumerating(snapshot, sym): return f'`{facts.qualname}` defines `__init_subclass__`; collapsing subclasses of `{base.qualname}` would break subclass registration.'
        if sym in index.classes_by_symbol:
            anc_obj = OverlapClass.for_symbol(snapshot, sym)
            anc_members = _declared_member_names(anc_obj.node)
            if '__init_subclass__' in anc_members and not _ancestor_init_subclass_is_non_enumerating(snapshot, sym): return f'`{anc_obj.qualname}` defines `__init_subclass__`; collapsing subclasses of `{base.qualname}` would break subclass registration.'
            if (reg_m := sorted(anc_members & _REGISTRATION_MEMBER_NAMES)): return f'`{anc_obj.qualname}` declares `{reg_m[0]}`; collapsing subclasses of `{base.qualname}` would break automatic registration.'
            for kw in anc_obj.node.keywords:
                if kw.arg in (_NON_DECLARED_FAMILY_REGISTRY_KEYWORDS if uses_df else _REGISTRY_CLASS_KEYWORDS): return f'`{anc_obj.qualname}` passes class registration keyword `{kw.arg}=...`; collapsing subclasses of `{base.qualname}` would break registration.'
                if kw.arg == 'metaclass' and (mn := name_id(kw.value) or '') not in _STANDARD_METACLASS_NAMES: return f'`{anc_obj.qualname}` uses custom metaclass `{mn or ast.unparse(kw.value)}`; collapsing subclasses of `{base.qualname}` would bypass metaclass registration.'
            if _node_accesses_subclasses_dunder(anc_obj.node): return f'`{anc_obj.qualname}` discovers subclasses dynamically via `.__subclasses__()`; deleting hollow subclasses of `{base.qualname}` would drop discovered members.'
    frozen_names = frozenset(lineage_names)
    for parsed in snapshot.parsed_modules:
        if '__subclasses__' in parsed.source and any(n in parsed.source for n in frozen_names) and (hit_ln := _module_calls_subclasses_on_names(parsed.module, frozen_names)):
            return f'`{parsed.file_path}:{hit_ln}` enumerates `{base.qualname}` via `.__subclasses__()`; deleting subclasses would break runtime discovery.'
    if uses_df and (df_hit := _find_declared_family_usage_hit(snapshot, frozen_names)) is not None:
        return f'DECLARATIVE:`{df_hit[0]}:{df_hit[1]}` {df_hit[2]}'
    fns = [st for st in base.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))]
    is_cls_only = bool(fns) and all(fn.name != '__init__' and bool({d.id if isinstance(d, ast.Name) else d.attr if isinstance(d, ast.Attribute) else '' for d in fn.decorator_list} & {'classmethod', 'staticmethod'}) for fn in fns)
    return f'DECLARATIVE:`{base.qualname}` is a classmethod/staticmethod-only namespace' if not base.facts.dataclass_declaration.generates_construction and is_cls_only else ''


@dataclass(frozen=True, kw_only=True)
class CollapseHollowSubclassesOperation(DynamicTargetLoweringOperation):
    lower_full_descendant_subtree: ClassVar[bool] = True
    subclasses: tuple[SourceRewriteTarget, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        if (reason := _hollow_family_discovery_refusal_reason(snapshot, base)):
            raise NeedsInput(reason.removeprefix('DECLARATIVE:'), NeededInput.PROOF)
        base_parsed = parsed_by_path[base.file_path]
        if self.subclasses:
            specs = tuple(_inspect_hollow_subclass(snapshot, base, (sc := OverlapClass.require(snapshot, st)), parsed_by_path[sc.file_path]) for st in self.subclasses)
        else:
            found: list[_HollowSubclassSpec] = []
            for csym in sorted(snapshot.overlap_class_index.children_by_symbol.get(base.symbol, ())):
                cc = OverlapClass.for_symbol(snapshot, csym)
                try: found.append(_inspect_hollow_subclass(snapshot, base, cc, parsed_by_path[cc.file_path]))
                except NeedsInput: continue
            specs = tuple(found)
            NeedsInput.fail_if(not specs, f'`{base.qualname}` has no collapsible hollow leaf subclasses.', NeededInput.SOURCE_CHANGE)
        specs_by_name: dict[str, _HollowSubclassSpec] = {}
        for spec in specs:
            NeedsInput.fail_if(spec.simple_name in specs_by_name, f'duplicate subclass simple name `{spec.simple_name}` in collapse batch.', NeededInput.OPERATION)
            specs_by_name[spec.simple_name] = spec
        rationale = self.rationale_text(f'Collapses {len(specs)} hollow subclass(es) into parameterized `{base.qualname}(...)` calls and deletes the hollow wrapper classes (Paper1 Thm 4.6; P158).')
        edits: list[NominalSourceEdit] = _synthesize_base_parameterization_edits(snapshot=snapshot, base=base, base_source=base_parsed.source, specs=specs, rationale=rationale)
        dropped_by_mod: dict[str, set[str]] = defaultdict(set)
        deleted_lines: dict[str, set[int]] = defaultdict(set)
        sub_bindings: dict[str, _TopLevelBindingsCollector] = {}
        for spec in specs:
            dropped_by_mod[spec.module_name].add(spec.simple_name)
            s_ln, e_ln = _class_line_bounds(spec.cls_obj.node)
            deleted_lines[spec.cls_obj.file_path].update(range(s_ln, e_ln + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=s_ln, end_line=e_ln, replacement_lines=(), rationale=rationale))
            if spec.cls_obj.file_path not in sub_bindings:
                sb = _TopLevelBindingsCollector(spec.module_name); sb.collect_module(parsed_by_path[spec.cls_obj.file_path].module)
                sub_bindings[spec.cls_obj.file_path] = sb
        frozen_dropped = {m: frozenset(ns) for m, ns in dropped_by_mod.items()}
        NeedsInput.fail_if((r := _non_direct_import_refusal_reason(snapshot, frozen_dropped, {s.simple_name: s.cls_obj.file_path for s in specs})), r, NeededInput.PROOF)
        all_dropped = frozenset(specs_by_name)
        all_rewritten: set[str] = set()
        modules_by_token = _snapshot_modules_by_token(snapshot)
        candidate_parsed_by_path: dict[str, ParsedModule] = {}
        for dropped_name in all_dropped:
            for cand_mod in modules_by_token.get(dropped_name, ()):
                candidate_parsed_by_path[cand_mod.file_path] = cand_mod
        for parsed in candidate_parsed_by_path.values():
            if (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
            bindings = _collect_bindings(parsed, tree_mod)
            if not (active_specs := _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=specs_by_name, dropped_by_module=frozen_dropped)): continue
            unsafe, span_edits, rewritten, rewritten_anns = _collect_hollow_refs(tree_mod, active_specs, frozenset(id(s.cls_obj.node) for s in active_specs.values() if s.cls_obj.file_path == parsed.file_path), parsed.source, base.facts.simple_name)
            NeedsInput.fail_if(unsafe, f'`{parsed.file_path}`: {unsafe}', NeededInput.PROOF)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, span_edits, frozenset(deleted_lines.get(parsed.file_path, ())), rationale))
            all_rewritten.update(rewritten)
            needed: list[str] = []
            for sp in (active_specs[n] for n in sorted(rewritten)):
                if sp.cls_obj.file_path == parsed.file_path: continue
                sb = sub_bindings[sp.cls_obj.file_path]
                for _k, _rs, rhs_node in sp.kwarg_pairs():
                    for nm in sorted(_node_free_names(rhs_node)):
                        if nm not in bindings.all_bound:
                            NeedsInput.fail_if(nm not in sb.all_bound, f'collapsed attribute expression in `{sp.simple_name}` references `{nm}`, which is not bound in caller `{parsed.file_path}`.', NeededInput.PROOF)
                            if (line := f'from {sp.module_name} import {nm}') not in needed: needed.append(line)
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=parsed.file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=frozen_dropped, canonical_file_path=base.file_path, canonical_module=base_parsed.module_name, canonical_name=base.facts.simple_name, needs_canonical_import=bool(rewritten or rewritten_anns), extra_import_lines=tuple(needed), rationale=rationale))
            if parsed.file_path in deleted_lines: edits.extend(_prune_all_exports_edits(parsed.file_path, tree_mod, frozenset(active_specs), rationale))
        if (uncalled := sorted(all_dropped - all_rewritten)):
            raise NeedsInput(f"hollow subclass(es) {', '.join(uncalled)} have zero direct instantiation calls in the repository; collapsing `{base.qualname}` without call sites could drop dynamically-discovered or class-object members (Paper1 Theorem 4.8).", NeededInput.PROOF)
        return tuple(edits)

    def dynamic_subclass_targets(self) -> tuple[SourceRewriteTarget, ...]:
        return self.subclasses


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


__all__ = ('CollapseHollowSubclassesOperation', 'MergeParallelClassesOperation', 'ParallelBoundaryReplacement')
