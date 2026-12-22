from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children, FunctionDefVisitorMixin, iter_ast_preorder
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from pathlib import Path
import builtins
from collections import defaultdict
from collections.abc import Mapping, Sequence, Iterable
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import statement_start_line, optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _REGISTERING_FAMILY_BASE_NAMES, _TopLevelBindingsCollector, _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _declared_member_names, _module_has_future_annotations, _non_direct_import_refusal_reason, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _string_import_refusal_reason
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder, _import_from_remaining_line
from nominal_refactor_advisor.semantic_match import iter_ast_nodes, as_ast, is_load_context, name_id
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_DATACLASS_DEFAULT_KEYS: frozenset[str] = frozenset({'default', 'default_factory'})
_KW_ONLY_KEY = 'kw_only'
# ---------------------------------------------------------------------------
# Shared AST / span / import coalescing helpers
# ---------------------------------------------------------------------------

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

_ParamSpec = declare_record('_ParamSpec', [('name', 'str'), ('has_default', 'bool'), ('kw_only', 'bool', False), ('annotation', 'str', '')], slots=True)
_GENERIC_ALIAS_CANONICAL_NAMES: Mapping[str, str] = {'List': 'list', 'Dict': 'dict', 'Tuple': 'tuple', 'Set': 'set', 'FrozenSet': 'frozenset', 'Type': 'type'}
_BOILERPLATE_DUNDER_MEMBERS: frozenset[str] = frozenset({'__init__', '__new__', '__post_init__', '__repr__', '__str__', '__eq__', '__ne__', '__hash__', '__lt__', '__le__', '__gt__', '__ge__', '__init_subclass__', '__subclasshook__', '__class_getitem__', '__replace__', '__copy__', '__deepcopy__', '__getstate__', '__setstate__', '__reduce__', '__reduce_ex__', '__match_args__', '__slots__', '__dataclass_fields__', '__dataclass_params__'})

def _normalize_type_expr(node: ast.expr) -> str:
    match node:
        case ast.Constant(value=str() as inner) if inner.strip():
            try: return _normalize_type_expr(ast.parse(inner, mode='eval').body)
            except SyntaxError: return inner.strip()
        case ast.Constant(value=None): return 'None'
        case ast.Name(id=ident): return _GENERIC_ALIAS_CANONICAL_NAMES.get(ident, ident)
        case ast.Attribute(attr=tail): return _GENERIC_ALIAS_CANONICAL_NAMES.get(tail, tail)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            arms = _flatten_union_arms(left) + _flatten_union_arms(right)
            return ' | '.join(sorted(set(arms)))
        case ast.Subscript(value=base, slice=slice_node):
            if (base_name := _normalize_type_expr(base)) == 'Optional':
                arms = _flatten_union_arms(slice_node) + ['None']
                return ' | '.join(sorted(set(arms)))
            if base_name == 'Union':
                arms = [arm for elem in (list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]) for arm in _flatten_union_arms(elem)]
                return ' | '.join(sorted(set(arms)))
            return f"{base_name}[{(', '.join((_normalize_type_expr(e) for e in slice_node.elts)) if isinstance(slice_node, ast.Tuple) else _normalize_type_expr(slice_node))}]"
        case ast.Tuple(elts=elts): return ', '.join((_normalize_type_expr(e) for e in elts))
    return ast.unparse(node).strip()

def _flatten_union_arms(node: ast.expr) -> list[str]:
    match node:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right): return _flatten_union_arms(left) + _flatten_union_arms(right)
        case ast.Subscript(value=base, slice=slice_node):
            if (base_name := _normalize_type_expr(base)) == 'Optional': return _flatten_union_arms(slice_node) + ['None']
            if base_name == 'Union': return [arm for elem in (list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]) for arm in _flatten_union_arms(elem)]
    return [_normalize_type_expr(node)]

def normalize_type_annotation_text(raw: str) -> str:
    if not (text := raw.strip()): return ''
    try: return _normalize_type_expr(ast.parse(text, mode='eval').body)
    except SyntaxError: return text

_CollapsedClassTarget = declare_record('_CollapsedClassTarget', [('cls_obj', 'OverlapClass'), ('module_name', 'str')], slots=True, namespace={'simple_name': AliasProperty[str]('cls_obj.facts.simple_name')})

class _ModuleRefRewriteVisitor(ast.NodeVisitor):
    def __init__(self, excluded_node_ids: frozenset[int], source: str) -> None:
        self._excluded = excluded_node_ids
        self._source = source
        self.span_edits: list[_TextSpanEdit] = []
        self.unsafe_reason = ''
    def visit(self, node: ast.AST) -> None:
        if id(node) in self._excluded or self.unsafe_reason: return
        super().visit(node)
    def visit_Import(self, node: ast.Import) -> None: return
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None: return
    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            match node.targets[0]:
                case ast.Name(id='__all__'): return
        self.generic_visit(node)

def _coalesce_line_span_edits(file_path: str, source: str, span_edits: Sequence[_TextSpanEdit], skip_lines: frozenset[int], rationale: str) -> list[SourceSpanEdit]:
    if not span_edits: return []
    src_lines = source.splitlines(keepends=True)
    line_starts = [0]
    for ln in src_lines: line_starts.append(line_starts[-1] + len(ln))
    active: list[tuple[int, int, int, int, str]] = []
    for item in span_edits:
        end_ln = item.end_lineno or item.lineno
        if any((ln in skip_lines for ln in range(item.lineno, end_ln + 1))): continue
        start_off = line_starts[item.lineno - 1] + item.col_offset
        end_off = line_starts[end_ln - 1] + item.end_col_offset
        active.append((item.lineno, end_ln, start_off, end_off, item.replacement))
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
        chunk_end = line_starts[c_e]
        original = source[base_off:chunk_end]
        updated = original
        prev_start = len(updated) + 1
        for s_off, e_off, repl in sorted(items, key=lambda x: (x[0], x[1]), reverse=True):
            rel_s, rel_e = (s_off - base_off, e_off - base_off)
            NeedsInput.fail_if(rel_e > prev_start, f'overlapping rewrite spans on `{file_path}:{c_s}`; refactor nested call first.', NeededInput.PROOF)
            updated = f'{updated[:rel_s]}{repl}{updated[rel_e:]}'
            prev_start = rel_s
        if updated != original: edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=c_s, end_line=c_e, replacement_lines=tuple(updated.splitlines(keepends=True)), rationale=rationale))
    return edits

def _import_from_matches_module(bindings: _TopLevelBindingsCollector, imp: ast.ImportFrom, target_module: str) -> bool: return (resolved := bindings._resolve_import_from_module(imp)) == target_module or resolved.endswith(f'.{target_module}')

def _resolve_import_module_with_prefix(bindings: _TopLevelBindingsCollector, sample_imp: ast.ImportFrom, source_module: str, canonical_module: str) -> str:
    return f'{prefix}.{canonical_module}' if (resolved := bindings._resolve_import_from_module(sample_imp)).endswith(f'.{source_module}') and (prefix := resolved[:-(len(source_module) + 1)]) and (not canonical_module.startswith(f'{prefix}.')) else canonical_module

def _prune_dropped_imports_and_add_canonical(*, file_path: str, source: str, tree_mod: ast.Module, bindings: _TopLevelBindingsCollector, dropped_by_module: Mapping[str, frozenset[str]], canonical_file_path: str, canonical_module: str, canonical_name: str, needs_canonical_import: bool, extra_import_lines: Sequence[str], rationale: str) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    skip_lines: set[int] = set()
    first_matching_imp: ast.ImportFrom | None = None
    first_matching_src_mod = ''
    pending_inserts: list[str] = []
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
        if first_matching_imp is None:
            first_matching_imp = imp_from
            first_matching_src_mod = matched_mod
        start_ln = imp_from.lineno
        end_ln = imp_from.end_lineno or imp_from.lineno
        skip_lines.update(range(start_ln, end_ln + 1))
        remaining_line = _import_from_remaining_line(imp_from, frozenset(drop_here))
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=start_ln, end_line=end_ln, replacement_lines=(remaining_line,) if remaining_line else (), rationale=rationale))
    if needs_canonical_import and file_path != canonical_file_path and (canonical_name not in bindings.all_bound):
        pending_inserts.append(f'from {(_resolve_import_module_with_prefix(bindings, first_matching_imp, first_matching_src_mod, canonical_module) if first_matching_imp is not None else canonical_module)} import {canonical_name}')
    for line in extra_import_lines:
        if line not in pending_inserts: pending_inserts.append(line)
    if pending_inserts: edits.append(_append_import_lines_edit(file_path, source, tree_mod, bindings.import_nodes, tuple(pending_inserts), frozenset(skip_lines), rationale))
    return edits

def _prune_all_exports_edits(file_path: str, tree_mod: ast.Module, dropped_names: frozenset[str], rationale: str) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    finder = _AllExportFinder()
    for stmt in tree_mod.body: finder.visit(stmt)
    finder.append_prune_edit(edits, file_path, dropped_names, rationale)
    return edits

def _source_segment_single_line(source: str, node: ast.AST) -> str: return segment if (segment := ast.get_source_segment(source, node)) is not None else ast.unparse(node)

def _node_free_names(node: ast.AST) -> frozenset[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        match child:
            case ast.Name(id=ident, ctx=ast.Load()):
                if ident not in _BUILTIN_NAMES: names.add(ident)
    return frozenset(names)

def _class_init_node(node: ast.ClassDef) -> ast.FunctionDef | None:
    for stmt in node.body:
        match stmt:
            case ast.FunctionDef(name='__init__'): return stmt
    return None

def _init_params_from_def(init_fn: ast.FunctionDef) -> tuple[tuple[_ParamSpec, ...], bool]:
    if (pos_all := (*(args := init_fn.args).posonlyargs, *args.args)): pos_all = pos_all[1:]
    first_default = len(pos_all) - len(args.defaults)
    params: list[_ParamSpec] = [_ParamSpec(name=arg.arg, has_default=idx >= first_default, kw_only=False, annotation=_normalize_type_expr(arg.annotation) if arg.annotation is not None else '') for idx, arg in enumerate(pos_all)]
    params.extend((_ParamSpec(name=arg.arg, has_default=default is not None, kw_only=True, annotation=_normalize_type_expr(arg.annotation) if arg.annotation is not None else '') for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)))
    return (tuple(params), args.kwarg is not None)

def _kw_bool_flag(keywords: Sequence[ast.keyword], key: str, fallback: bool) -> bool:
    if (val := {kw.arg: kw.value for kw in keywords if kw.arg is not None}.get(key)) is None: return fallback
    match val:
        case ast.Constant(value=flag) if flag is True or flag is False: return flag
    return fallback

def _dataclass_field_is_kw_only(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        match dec:
            case ast.Call(keywords=kws):
                if _kw_bool_flag(kws, _KW_ONLY_KEY, False): return True
    return False

def _dataclass_params_for_class(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> tuple[_ParamSpec, ...]:
    index = snapshot.overlap_class_index
    try: mro = list(reversed(snapshot.class_overlap_verdicts.linearized(cls_obj.symbol)))
    except (ValueError, NeedsInput): mro = [cls_obj.symbol]
    ordered: dict[str, _ParamSpec] = {}
    for sym in mro:
        if (facts := index.classes_by_symbol.get(sym)) is None or not facts.dataclass_declaration.generates_construction: continue
        anc_cls = OverlapClass.for_symbol(snapshot, sym)
        cls_kw_only = _dataclass_field_is_kw_only(anc_cls.node)
        seen_kw_only_sentinel = False
        for stmt in anc_cls.node.body:
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=field_name), annotation=ann, value=val):
                    if _normalize_type_expr(ann).strip('\'"').rsplit('.', 1)[-1] == 'KW_ONLY':
                        seen_kw_only_sentinel = True
                        continue
                    if _annotation_is_classvar_or_initvar(ann): continue
                    default_kw_only = cls_kw_only or seen_kw_only_sentinel
                    if val is not None:
                        has_default, field_kw_only, is_init = _dataclass_rhs_flags(val, default_kw_only)
                        if not is_init:
                            ordered.pop(field_name, None)
                            continue
                    else: has_default, field_kw_only = (False, default_kw_only)
                    ordered[field_name] = _ParamSpec(name=field_name, has_default=has_default, kw_only=field_kw_only, annotation=_normalize_type_expr(ann))
    return tuple(ordered.values())

def _annotation_is_classvar_or_initvar(ann: ast.expr) -> bool:
    match ann:
        case ast.Subscript(value=ast.Name(id='ClassVar' | 'InitVar')): return True
        case ast.Subscript(value=ast.Attribute(attr='ClassVar' | 'InitVar')): return True
        case ast.Name(id='ClassVar' | 'InitVar'): return True
    return False

def _dataclass_rhs_flags(val: ast.expr, default_kw_only: bool) -> tuple[bool, bool, bool]:
    match val:
        case ast.Call(func=ast.Name(id='field') | ast.Attribute(attr='field'), keywords=kws):
            return (bool(frozenset((kw.arg for kw in kws if kw.arg is not None)) & _DATACLASS_DEFAULT_KEYS), _kw_bool_flag(kws, _KW_ONLY_KEY, default_kw_only), _kw_bool_flag(kws, 'init', True))
    return (True, default_kw_only, True)

def _constructor_signature(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> tuple[tuple[_ParamSpec, ...], bool]:
    if (init_fn := _class_init_node(cls_obj.node)) is not None: return _init_params_from_def(init_fn)
    if cls_obj.facts.dataclass_declaration.generates_construction: return (_dataclass_params_for_class(snapshot, cls_obj), False)
    index = snapshot.overlap_class_index
    try: mro = snapshot.class_overlap_verdicts.linearized(cls_obj.symbol)[1:]
    except (ValueError, NeedsInput): mro = ()
    for anc_sym in mro:
        if anc_sym in index.classes_by_symbol and (anc_init := _class_init_node(OverlapClass.for_symbol(snapshot, anc_sym).node)) is not None: return _init_params_from_def(anc_init)
    return ((), False)

def _unwrap_classvar_annotation_text(ann: ast.expr) -> tuple[str, bool]:
    match ann:
        case ast.Subscript(value=ast.Name(id='ClassVar'), slice=inner): return (ast.unparse(inner), True)
        case ast.Subscript(value=ast.Attribute(attr='ClassVar'), slice=inner): return (ast.unparse(inner), True)
    return (ast.unparse(ann), False)

def _base_attr_annotation_and_default(base_node: ast.ClassDef, attr_name: str) -> tuple[str, str, ast.AnnAssign | None]:
    for stmt in base_node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=ann, value=val) if name == attr_name:
                ann_text, was_classvar = _unwrap_classvar_annotation_text(ann)
                return (ann_text, ast.unparse(val) if val is not None else '', stmt if was_classvar else None)
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if name == attr_name: return ('', ast.unparse(val), None)
    return ('', '', None)

# ---------------------------------------------------------------------------
# Operation 1: CollapseHollowSubclassesOperation (`collapse-hollow-subclasses`)
# ---------------------------------------------------------------------------
_ConstantGetterSpec = declare_record('_ConstantGetterSpec', [('name', 'str'), ('is_property', 'bool'), ('return_expr_source', 'str'), ('return_expr_node', 'ast.expr'), ('return_annotation', 'str')], slots=True)

@dataclass(frozen=True, slots=True)
class _HollowSubclassSpec(_CollapsedClassTarget):
    attr_bindings: tuple[tuple[str, str, ast.expr], ...]
    getters: tuple[_ConstantGetterSpec, ...]
    def kwarg_pairs(self) -> tuple[tuple[str, str, ast.expr], ...]:
        pairs = list(self.attr_bindings)
        pairs.extend(((getter.name, getter.return_expr_source, getter.return_expr_node) for getter in self.getters))
        return tuple(pairs)
    def supplied_param_names(self) -> frozenset[str]: return frozenset((name for name, _rhs, _node in self.kwarg_pairs()))

def _extract_constant_getter(stmt: ast.FunctionDef, source: str, *, allow_class_static: bool=False) -> _ConstantGetterSpec | None:
    if any(((args := stmt.args).posonlyargs, args.kwonlyargs, args.vararg, args.kwarg)): return None
    is_property = False
    is_classmethod = False
    is_staticmethod = False
    for dec in stmt.decorator_list:
        match dec:
            case ast.Name(id='property'): is_property = True
            case ast.Name(id='classmethod') if allow_class_static: is_classmethod = True
            case ast.Name(id='staticmethod') if allow_class_static: is_staticmethod = True
            case _: return None
    expected_args = 0 if is_staticmethod else 1
    if len(args.args) != expected_args: return None
    self_name = args.args[0].arg if expected_args == 1 else ''
    if (effective_body := list(stmt.body)):
        match effective_body[0]:
            case ast.Expr(value=ast.Constant(value=str())): effective_body = effective_body[1:]
    if len(effective_body) != 1: return None
    match effective_body[0]:
        case ast.Return(value=ret_expr) if ret_expr is not None:
            if self_name:
                for child in ast.walk(ret_expr):
                    match child:
                        case ast.Name(id=ident) if ident == self_name: return None
            ret_src = _source_segment_single_line(source, ret_expr)
            if '\n' in ret_src: ret_src = ast.unparse(ret_expr)
            kind = 'classmethod' if is_classmethod else 'staticmethod' if is_staticmethod else 'property' if is_property else 'method'
            return _ConstantGetterSpec(name=stmt.name, is_property=is_property, return_expr_source=ret_src, return_expr_node=ret_expr, return_annotation=f'{kind}|{ast.unparse(stmt.returns) if stmt.returns is not None else ""}' if allow_class_static else (ast.unparse(stmt.returns) if stmt.returns is not None else ''))
    return None

def _extract_hollow_body_members(cls_node: ast.ClassDef, source: str, qualname: str, *, allow_declarative: bool=False) -> tuple[list[tuple[str, str, ast.expr]], list[_ConstantGetterSpec]]:
    if not allow_declarative: NeedsInput.fail_if(cls_node.keywords, f'`{qualname}` passes class keywords and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
    NeedsInput.fail_if(cls_node.decorator_list, f'`{qualname}` carries class decorators and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
    attrs: list[tuple[str, str, ast.expr]] = []
    getters: list[_ConstantGetterSpec] = []
    for idx, stmt in enumerate(cls_node.body):
        match stmt:
            case ast.Pass(): continue
            case ast.Expr(value=ast.Constant(value=str())) if idx == 0: continue
            case ast.Expr(value=ast.Constant(value=x)) if x is Ellipsis: continue
            case ast.Assign(targets=[ast.Name(id='__slots__')], value=ast.Tuple(elts=[])): continue
            case ast.Assign(targets=[ast.Name(id=attr_name)], value=rhs):
                rhs_src = _source_segment_single_line(source, rhs)
                if '\n' in rhs_src: rhs_src = ast.unparse(rhs)
                attrs.append((attr_name, rhs_src, rhs))
            case ast.AnnAssign(target=ast.Name(id=attr_name), value=rhs) if rhs is not None:
                rhs_src = _source_segment_single_line(source, rhs)
                if '\n' in rhs_src: rhs_src = ast.unparse(rhs)
                attrs.append((attr_name, rhs_src, rhs))
            case ast.FunctionDef() as fn_stmt:
                if (parsed_getter := _extract_constant_getter(fn_stmt, source, allow_class_static=allow_declarative)) is None:
                    raise NeedsInput(f'`{qualname}.{fn_stmt.name}` is non-trivial behavior; only config attributes and constant-returning getters can collapse.', NeededInput.PROOF)
                getters.append(parsed_getter)
            case _: raise NeedsInput(f'`{qualname}` contains unsupported statement at line {stmt.lineno}.', NeededInput.PROOF)
    NeedsInput.fail_if(not attrs and (not getters) and (not (allow_declarative and cls_node.keywords)), f'`{qualname}` declares no config attributes or getter; use `merge-parallel-classes` or delete it directly.', NeededInput.PROOF)
    return (attrs, getters)

def is_hollow_subclass_ast_compatible(cls_node: ast.ClassDef, source: str) -> bool:
    try: _extract_hollow_body_members(cls_node, source, cls_node.name)
    except NeedsInput: return False
    return True

def _inspect_hollow_subclass(snapshot: CodemodSourceSnapshot, base: OverlapClass, sub: OverlapClass, sub_parsed: ParsedModule) -> _HollowSubclassSpec:
    NeedsInput.fail_if(sub.facts.is_abstract, f'`{sub.qualname}` is abstract and cannot be collapsed.', NeededInput.PROOF)
    NeedsInput.fail_if(snapshot.overlap_class_index.descendant_symbols(sub.symbol), f'`{sub.qualname}` has subclasses of its own; collapse leaf subclasses only.', NeededInput.PROOF)
    if len(sub.node.bases) != 1 or base.symbol not in sub.facts.resolved_base_symbols: raise NeedsInput(f'`{sub.qualname}` must inherit solely from `{base.qualname}`.', NeededInput.PROOF)
    NeedsInput.fail_if(sub.node.keywords, f'`{sub.qualname}` passes class keywords and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
    NeedsInput.fail_if(sub.node.decorator_list, f'`{sub.qualname}` carries class decorators and cannot be collapsed as a hollow subclass.', NeededInput.PROOF)
    NeedsInput.fail_if((reg_reason := _registered_family_refusal_reason(snapshot, sub)), reg_reason, NeededInput.PROOF)
    NeedsInput.fail_if((open_ext_reason := _open_extension_ancestor_refusal_reason(snapshot, sub)), open_ext_reason, NeededInput.PROOF)
    NeedsInput.fail_if((str_reason := _string_import_refusal_reason(snapshot, sub_parsed.module_name, sub.facts.simple_name)), str_reason, NeededInput.PROOF)
    attrs, getters = _extract_hollow_body_members(sub.node, sub_parsed.source, sub.qualname)
    return _HollowSubclassSpec(cls_obj=sub, module_name=sub_parsed.module_name, attr_bindings=tuple(attrs), getters=tuple(getters))

class _HollowRefCollector(_ModuleRefRewriteVisitor):
    def __init__(self, specs_by_name: Mapping[str, _HollowSubclassSpec], excluded_node_ids: frozenset[int], source: str, base_name: str) -> None:
        super().__init__(excluded_node_ids, source)
        self._specs_by_name = specs_by_name
        self._base_name = base_name
        self.rewritten_subclasses: set[str] = set()
    def visit_Call(self, node: ast.Call) -> None:
        match node.func:
            case ast.Name(id=ident) if ident in self._specs_by_name:
                spec = self._specs_by_name[ident]
                if node.end_col_offset is None:
                    self.unsafe_reason = f'call `{ident}(...)` at line {node.lineno} lacks end_col_offset.'
                    return
                for arg in node.args: self.visit(arg)
                for kw in node.keywords: self.visit(kw)
                if self.unsafe_reason: return
                existing_kws = {kw.arg for kw in node.keywords if kw.arg is not None}
                if any((kw.arg is None for kw in node.keywords)):
                    self.unsafe_reason = f'call `{ident}(**...)` at line {node.lineno} unpacks kwargs that may collide with collapsed config attributes.'
                    return
                injected = [f'{k}={v}' for k, v, _expr in spec.kwarg_pairs() if k not in existing_kws]
                if node.lineno != node.end_lineno:
                    arg_parts = [ast.unparse(a) for a in node.args] + [f'{kw.arg}={ast.unparse(kw.value)}' for kw in node.keywords if kw.arg is not None]
                    parts = [*arg_parts, *injected]
                else:
                    call_src = _source_segment_single_line(self._source, node)
                    parts = [p for p in (call_src[call_src.find('(') + 1:-1].strip(), *injected) if p]
                self.span_edits.append(_TextSpanEdit.for_node(node, f"{self._base_name}({', '.join(parts)})"))
                self.rewritten_subclasses.add(ident)
                return
        self.generic_visit(node)
    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._specs_by_name:
            self.unsafe_reason = f'`{node.id}` is referenced outside a direct instantiation call at line {node.lineno}; collapsing it would break nominal type/class-value references (Paper1 Theorem 4.8).'

_DATACLASS_DECORATOR_NAMES: frozenset[str] = frozenset({'dataclass', 'define', 'frozen', 'mutable', 'attrs', 's'})
def _has_dataclass_decorator(node: ast.ClassDef) -> bool: return any((ast.unparse(dec).split('(', 1)[0].rsplit('.', 1)[-1].strip() in _DATACLASS_DECORATOR_NAMES for dec in node.decorator_list))

def _synthesize_base_parameterization_edits(*, snapshot: CodemodSourceSnapshot, base: OverlapClass, base_source: str, specs: Sequence[_HollowSubclassSpec], rationale: str) -> list[SourceSpanEdit]:
    ordered_attr_names: list[str] = []
    for spec in specs:
        for attr_name, _rhs, _node in spec.attr_bindings:
            if attr_name not in ordered_attr_names: ordered_attr_names.append(attr_name)
    all_getters = [getter for spec in specs for getter in spec.getters]
    if len((getter_names := {getter.name for getter in all_getters})) > 1:
        raise NeedsInput(f'collapsed subclasses override multiple distinct methods {sorted(getter_names)}; collapse one method family at a time.', NeededInput.PROOF)
    shared_getter = all_getters[0] if all_getters else None
    all_param_names = list(ordered_attr_names)
    if shared_getter is not None and shared_getter.name not in all_param_names: all_param_names.append(shared_getter.name)
    existing_params, has_var_kwargs = _constructor_signature(snapshot, base)
    existing_param_names = {p.name for p in existing_params}
    missing_params = [name for name in all_param_names if name not in existing_param_names]
    raw_spans: list[tuple[int, int, tuple[str, ...]]] = []
    if shared_getter is not None: raw_spans.append(_rewrite_base_getter_method_span(base, shared_getter))
    if not missing_params or has_var_kwargs:
        return [SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=start_ln, end_line=end_ln, replacement_lines=lines, rationale=rationale) for start_ln, end_ln, lines in raw_spans]
    if _class_init_node(base.node) is not None:
        raise NeedsInput(f"`{base.qualname}.__init__` already exists and does not accept parameter(s) {', '.join(missing_params)}; add them to `{base.qualname}.__init__` first.", NeededInput.SOURCE_CHANGE)
    if base.facts.dataclass_declaration.generates_construction:
        raise NeedsInput(f"`{base.qualname}` is a dataclass missing field(s) {', '.join(missing_params)}; declare them on the dataclass first.", NeededInput.SOURCE_CHANGE)
    collapsed_symbols = frozenset((spec.cls_obj.symbol for spec in specs))
    index = snapshot.overlap_class_index
    inheritors: list[str] = []
    for sym in sorted(index.descendant_symbols(base.symbol)):
        if sym in collapsed_symbols or _class_init_node((sub_cls := OverlapClass.for_symbol(snapshot, sym)).node) is not None or _has_dataclass_decorator(sub_cls.node): continue
        has_own_ancestor_init = False
        for anc_sym in index.ancestor_symbols(sym):
            if not (anc_sym == base.symbol or anc_sym not in index.classes_by_symbol or base.symbol not in index.ancestor_symbols(anc_sym)) and (_class_init_node((anc_cls := OverlapClass.for_symbol(snapshot, anc_sym)).node) is not None or _has_dataclass_decorator(anc_cls.node)):
                has_own_ancestor_init = True
                break
        if not has_own_ancestor_init: inheritors.append(sub_cls.qualname)
    surviving_inheritors = tuple(inheritors)
    indent = ' ' * (base.node.col_offset + 4)
    body_indent = f'{indent}    '
    param_chunks: list[str] = []
    assign_lines: list[str] = []
    for pname in all_param_names:
        supplied_by_all = all((pname in spec.supplied_param_names() for spec in specs))
        if shared_getter is not None and pname == shared_getter.name:
            if surviving_inheritors:
                raise NeedsInput(f"cannot synthesize required `__init__` parameter `{pname}` on `{base.qualname}`: surviving non-collapsed subclass(es) {', '.join(surviving_inheritors)} inherit `{base.qualname}.__init__` and would fail 0-arg construction.", NeededInput.PROOF)
            ann = shared_getter.return_annotation or 'object'
            default_expr = ''
            field_target = f'_{pname}'
        else:
            ann, default_expr, classvar_stmt = _base_attr_annotation_and_default(base.node, pname)
            if not ann: ann = 'object'
            if classvar_stmt is not None: raw_spans.append((classvar_stmt.lineno, classvar_stmt.end_lineno or classvar_stmt.lineno, (f"{indent}{pname}: {ann}{(f' = {default_expr}' if default_expr else '')}\n",)))
            field_target = pname
        if default_expr: param_chunks.append(f'{pname}: {ann} = {default_expr}')
        elif supplied_by_all and (not surviving_inheritors): param_chunks.append(f'{pname}: {ann}')
        else: param_chunks.append(f'{pname}: {ann} | None = None')
        assign_lines.append(f'{body_indent}self.{field_target} = {pname}\n')
    init_lines = ('\n', f"{indent}def __init__(self, *, {', '.join(param_chunks)}) -> None:\n", *assign_lines)
    base_src_lines = base_source.splitlines(keepends=True)
    end_line = base.node.end_lineno or base.node.lineno
    if (merged_idx := next((idx for idx, (s_ln, e_ln, _lines) in enumerate(raw_spans) if s_ln <= end_line <= e_ln), None)) is not None:
        s_ln, e_ln, prior = raw_spans[merged_idx]
        if (prior_list := list(prior)) and (not prior_list[-1].endswith('\n')): prior_list[-1] = f'{prior_list[-1]}\n'
        raw_spans[merged_idx] = (s_ln, e_ln, (*prior_list, *init_lines))
    else:
        if not (tail := base_src_lines[end_line - 1]).endswith('\n'): tail = f'{tail}\n'
        raw_spans.append((end_line, end_line, (tail, *init_lines)))
    return [SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=start_ln, end_line=end_ln, replacement_lines=lines, rationale=rationale) for start_ln, end_ln, lines in raw_spans]

def _rewrite_base_getter_method_span(base: OverlapClass, getter: _ConstantGetterSpec) -> tuple[int, int, tuple[str, ...]]:
    indent = ' ' * (base.node.col_offset + 4)
    new_lines: list[str] = []
    if getter.is_property: new_lines.append(f'{indent}@property\n')
    new_lines.append(f"{indent}def {getter.name}(self){(f' -> {getter.return_annotation}' if getter.return_annotation else '')}:\n")
    new_lines.append(f"{f'{indent}    '}return self._{getter.name}\n")
    for stmt in base.node.body:
        match stmt:
            case ast.FunctionDef(name=fn_name) if fn_name == getter.name: return (statement_start_line(stmt), stmt.end_lineno or stmt.lineno, tuple(new_lines))
    raise NeedsInput(f'`{base.qualname}` does not declare `{getter.name}`; declare it on `{base.qualname}` before collapsing constant-getter subclasses.', NeededInput.SOURCE_CHANGE)

def _discover_hollow_subclasses(snapshot: CodemodSourceSnapshot, base: OverlapClass, parsed_by_path: Mapping[str, ParsedModule]) -> tuple[_HollowSubclassSpec, ...]:
    specs: list[_HollowSubclassSpec] = []
    for child_sym in sorted(snapshot.overlap_class_index.children_by_symbol.get(base.symbol, ())):
        child_cls = OverlapClass.for_symbol(snapshot, child_sym)
        child_parsed = parsed_by_path[child_cls.file_path]
        try: specs.append(_inspect_hollow_subclass(snapshot, base, child_cls, child_parsed))
        except NeedsInput: continue
    return tuple(specs)

def _extra_imports_for_expr_sources(*, exprs: Sequence[ast.AST], src_bindings: _TopLevelBindingsCollector, src_module: str, dst_bindings: _TopLevelBindingsCollector) -> tuple[str, ...]:
    needed: list[str] = []
    for expr_node in exprs:
        for name in sorted(_node_free_names(expr_node)):
            if name not in dst_bindings.all_bound and name in src_bindings.all_bound and ((line := f'from {src_module} import {name}') not in needed): needed.append(line)
    return tuple(needed)

_STANDARD_INIT_SUBCLASS_PROVIDERS: frozenset[str] = frozenset({'builtins.object', 'typing.Generic', 'typing.Protocol', 'typing_extensions.Protocol'})

def _node_accesses_subclasses_dunder(node: ast.AST) -> bool:
    for child in ast.walk(node):
        match child:
            case ast.Attribute(attr='__subclasses__'): return True
    return False

def _module_calls_subclasses_on_names(tree: ast.AST, target_names: frozenset[str]) -> int:
    for child in ast.walk(tree):
        match child:
            case ast.Attribute(value=ast.Name(id=ident), attr='__subclasses__') if ident in target_names: return child.lineno
            case ast.Attribute(value=ast.Attribute(attr=ident), attr='__subclasses__') if ident in target_names: return child.lineno
    return 0

def _is_classmethod_only_namespace(cls_node: ast.ClassDef) -> bool:
    return False if not (fn_nodes := [stmt for stmt in cls_node.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))]) else all((not (fn.name == '__init__' or not {dec.id if isinstance(dec, ast.Name) else dec.attr if isinstance(dec, ast.Attribute) else '' for dec in fn.decorator_list} & {'classmethod', 'staticmethod'}) for fn in fn_nodes))

_DECLARED_FAMILY_CLASS_KEYWORDS: frozenset[str] = frozenset({'affix', 'declared_name'})
_REGISTRY_CLASS_KEYWORDS: frozenset[str] = frozenset({'registry_key', 'registry_config'}) | _DECLARED_FAMILY_CLASS_KEYWORDS
_NON_DECLARED_FAMILY_REGISTRY_KEYWORDS: frozenset[str] = _REGISTRY_CLASS_KEYWORDS - _DECLARED_FAMILY_CLASS_KEYWORDS
_STANDARD_METACLASS_NAMES: frozenset[str] = frozenset({'ABCMeta', 'type'})
_REGISTRATION_MEMBER_NAMES: frozenset[str] = frozenset({'__registry_config__', '__registry_key__', '__registry_family__', '__registry__'})
_DECLARED_FAMILY_API_ATTRS: frozenset[str] = frozenset({'member_named', 'members', 'members_with', 'member_names', 'declared_name', 'declared_names', 'decode', 'decoded', 'encode', 'lookup', 'by_name', 'concrete_families', 'adapters', 'within'})
_DECLARED_FAMILY_CODEC_OWNERS: frozenset[str] = frozenset({'FieldCodec', 'TypedTable', 'LockedStore'})

def _attr_owner_probe_fn(_target: ast.AST) -> str: return (name_id(node.value) or '') if (node := as_ast(_target, ast.Attribute)) is not None else ''

def _declared_family_usage_probe(_root: ast.AST, tracked_names: frozenset[str]):
    _tracked = tracked_names
    hit_line: int = 0
    hit_reason: str = ''
    def _flag(lineno: int, reason: str) -> None:
        nonlocal hit_line, hit_reason
        if not hit_line:
            hit_line = lineno
            hit_reason = reason
    for _node in iter_ast_preorder(_root):
        match _node:
            case ast.Attribute():
                if _node.attr in _DECLARED_FAMILY_API_ATTRS and (owner_name := name_id(_node.value)) in _tracked: _flag(_node.lineno, f'calls/reads `DeclaredFamily` API `{owner_name}.{_node.attr}`')
            case ast.Call():
                if name_id(_node.func) == 'issubclass':
                    for arg in _node.args:
                        if (arg_name := name_id(arg)) in _tracked: _flag(_node.lineno, f'calls `issubclass(..., {arg_name})`')
                elif _attr_owner_probe_fn(_node.func) in _DECLARED_FAMILY_CODEC_OWNERS:
                    for arg in _node.args:
                        if (arg_name := name_id(arg)) in _tracked: _flag(_node.lineno, f'passes `{arg_name}` to `{ast.unparse(_node.func)}(...)`')
    return (hit_line, hit_reason)

def _find_declared_family_usage_hit(snapshot: CodemodSourceSnapshot, tracked_names: frozenset[str]) -> tuple[str, int, str] | None:
    for parsed in snapshot.parsed_modules:
        if not any((name in parsed.source for name in tracked_names)) or (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
        _usage_probe_hit_line, _usage_probe_hit_reason = _declared_family_usage_probe(tree_mod, tracked_names)
        if _usage_probe_hit_line: return (parsed.file_path, _usage_probe_hit_line, _usage_probe_hit_reason)
    return None

def _hollow_family_discovery_refusal_reason(snapshot: CodemodSourceSnapshot, base: OverlapClass) -> str:
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    lineage: list[str] = [base.symbol]
    try: lineage.extend((sym for sym in verdicts.linearized(base.symbol) if sym != base.symbol))
    except (ValueError, NeedsInput):
        seen: set[str] = {base.symbol}
        queue: list[str] = list(base.facts.resolved_base_symbols)
        while queue:
            if (cur := queue.pop(0)) in seen: continue
            seen.add(cur)
            lineage.append(cur)
            if (anc_cls := verdicts.ancestor(cur)) is not None: queue.extend(anc_cls.resolved_base_symbols)
    lineage_simple_names: set[str] = {base.facts.simple_name}
    uses_declared_family = False
    for sym in lineage:
        if sym.rsplit('.', 1)[-1] == DeclaredFamily.__name__: uses_declared_family = True
        if (anc_facts := (index.classes_by_symbol.get(sym) or verdicts.ancestor(sym))) is not None and any((raw_base.rsplit('.', 1)[-1] == DeclaredFamily.__name__ for raw_base in anc_facts.declared_base_names)):
            uses_declared_family = True
    for sym in lineage:
        if sym in _STANDARD_INIT_SUBCLASS_PROVIDERS or (sym_leaf := sym.rsplit('.', 1)[-1]) == DeclaredFamily.__name__: continue
        if sym_leaf in _REGISTERING_FAMILY_BASE_NAMES: return f'`{base.qualname}` inherits registering family `{sym_leaf}`; collapsing subclasses would break automatic class registration.'
        if (facts := (index.classes_by_symbol.get(sym) or verdicts.ancestor(sym))) is not None:
            lineage_simple_names.add(facts.simple_name)
            if facts.declares_autoregister_meta or (facts.is_registration_authority and (not uses_declared_family)):
                return f'`{facts.qualname}` is a registering family authority; collapsing subclasses of `{base.qualname}` would break automatic registration.'
            for raw_base in facts.declared_base_names:
                if (base_leaf := raw_base.rsplit('.', 1)[-1]) != DeclaredFamily.__name__ and base_leaf in _REGISTERING_FAMILY_BASE_NAMES:
                    return f'`{facts.qualname}` inherits registering family `{base_leaf}`; collapsing subclasses of `{base.qualname}` would break registration.'
            if '__init_subclass__' in facts.method_names: return f'`{facts.qualname}` defines `__init_subclass__`; collapsing subclasses of `{base.qualname}` would break subclass registration.'
        if sym in index.classes_by_symbol:
            if '__init_subclass__' in (anc_members := _declared_member_names((anc_obj := OverlapClass.for_symbol(snapshot, sym)).node)):
                return f'`{anc_obj.qualname}` defines `__init_subclass__`; collapsing subclasses of `{base.qualname}` would break subclass registration.'
            if (reg_members := sorted(anc_members & _REGISTRATION_MEMBER_NAMES)): return f'`{anc_obj.qualname}` declares `{reg_members[0]}`; collapsing subclasses of `{base.qualname}` would break automatic registration.'
            for kw in anc_obj.node.keywords:
                if (kw_arg := kw.arg) in (_NON_DECLARED_FAMILY_REGISTRY_KEYWORDS if uses_declared_family else _REGISTRY_CLASS_KEYWORDS):
                    return f'`{anc_obj.qualname}` passes class registration keyword `{kw_arg}=...`; collapsing subclasses of `{base.qualname}` would break registration.'
                if kw_arg == 'metaclass' and (meta_name := (name_id(kw.value) or '')) not in _STANDARD_METACLASS_NAMES:
                    return f'`{anc_obj.qualname}` uses custom metaclass `{meta_name or ast.unparse(kw.value)}`; collapsing subclasses of `{base.qualname}` would bypass metaclass registration.'
            if _node_accesses_subclasses_dunder(anc_obj.node):
                return f'`{anc_obj.qualname}` discovers subclasses dynamically via `.__subclasses__()`; deleting hollow subclasses of `{base.qualname}` would drop discovered members.'
    frozen_names = frozenset(lineage_simple_names)
    for parsed in snapshot.parsed_modules:
        if not ('__subclasses__' not in parsed.source or not any((name in parsed.source for name in frozen_names))) and (hit_line := _module_calls_subclasses_on_names(parsed.module, frozen_names)):
            return f'`{parsed.file_path}:{hit_line}` enumerates `{base.qualname}` via `.__subclasses__()`; deleting subclasses would break runtime discovery.'
    if uses_declared_family and (usage_hit := _find_declared_family_usage_hit(snapshot, frozen_names)) is not None:
        hit_path, hit_line, hit_reason = usage_hit
        return f'DECLARATIVE:`{hit_path}:{hit_line}` {hit_reason}'
    return f'DECLARATIVE:`{base.qualname}` is a classmethod/staticmethod-only namespace' if not base.facts.dataclass_declaration.generates_construction and _is_classmethod_only_namespace(base.node) else ''

def _render_declarative_hollow_class(spec: _HollowSubclassSpec) -> tuple[str, bool]:
    cls_node = spec.cls_obj.node
    indent = ' ' * cls_node.col_offset
    bases_src = ', '.join((ast.unparse(b) for b in cls_node.bases))
    bases_tuple = f'({bases_src},)' if len(cls_node.bases) == 1 else f'({bases_src})'
    ns_parts: list[str] = ["'__module__': __name__"]
    for attr_name, rhs_src, _node in spec.attr_bindings: ns_parts.append(f'{attr_name!r}: {rhs_src}')
    for getter in spec.getters:
        if (kind := (getter.return_annotation.split('|', 1)[0] if '|' in getter.return_annotation else 'property' if getter.is_property else 'method')) == 'classmethod':
            ns_parts.append(f'{getter.name!r}: classmethod(lambda cls: {getter.return_expr_source})')
        elif kind == 'staticmethod': ns_parts.append(f'{getter.name!r}: staticmethod(lambda: {getter.return_expr_source})')
        elif kind == 'property': ns_parts.append(f'{getter.name!r}: property(lambda self: {getter.return_expr_source})')
        else: ns_parts.append(f'{getter.name!r}: lambda self: {getter.return_expr_source}')
    ns_dict = '{' + ', '.join(ns_parts) + '}'
    if cls_node.keywords:
        kw_parts = [f'{kw.arg!r}: {ast.unparse(kw.value)}' for kw in cls_node.keywords if kw.arg is not None]
        kwds_dict = '{' + ', '.join(kw_parts) + '}'
        return (f'{indent}{spec.simple_name} = types.new_class({spec.simple_name!r}, {bases_tuple}, kwds={kwds_dict}, exec_body=lambda _ns: _ns.update({ns_dict}))\n', True)
    return (f'{indent}{spec.simple_name} = type({spec.simple_name!r}, {bases_tuple}, {ns_dict})\n', False)

@dataclass(frozen=True, kw_only=True)
class CollapseHollowSubclassesOperation(RepositorySourceReprovedOperation):
    subclasses: tuple[SourceRewriteTarget, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        if (family_discovery_reason := _hollow_family_discovery_refusal_reason(snapshot, base)):
            if family_discovery_reason.startswith('DECLARATIVE:'):
                rationale = self.rationale_text(f'Collapses hollow declarative leaf subclasses of `{base.qualname}` into compact `type(...)`/`types.new_class(...)` class declarations preserving registration and module bindings.')
                _specs: list[_HollowSubclassSpec] = []
                cand_objs = [OverlapClass.require(snapshot, st) for st in self.subclasses] if self.subclasses else [OverlapClass.for_symbol(snapshot, sym) for sym in sorted(snapshot.overlap_class_index.descendant_symbols(base.symbol))]
                for sub in cand_objs:
                    if sub.facts.is_abstract or snapshot.overlap_class_index.descendant_symbols(sub.symbol):
                        NeedsInput.fail_if(self.subclasses, f'`{sub.qualname}` is abstract or has subclasses; collapse leaf subclasses only.', NeededInput.PROOF)
                        continue
                    if base.symbol not in sub.facts.resolved_base_symbols:
                        NeedsInput.fail_if(self.subclasses, f'`{sub.qualname}` does not inherit from `{base.qualname}`.', NeededInput.PROOF)
                        continue
                    sub_parsed = parsed_by_path[sub.file_path]
                    try: attrs, getters = _extract_hollow_body_members(sub.node, sub_parsed.source, sub.qualname, allow_declarative=True)
                    except NeedsInput:
                        if self.subclasses: raise
                        continue
                    _specs.append(_HollowSubclassSpec(cls_obj=sub, module_name=sub_parsed.module_name, attr_bindings=tuple(attrs), getters=tuple(getters)))
                NeedsInput.fail_if(not _specs, f'`{base.qualname}` has no collapsible hollow leaf subclasses.', NeededInput.SOURCE_CHANGE)
                _edits: list[NominalSourceEdit] = []
                files_needing_types: set[str] = set()
                replaced_lines_by_file: dict[str, set[int]] = defaultdict(set)
                for _spec_2 in _specs:
                    line_text, needs_types = _render_declarative_hollow_class(_spec_2)
                    s_ln, e_ln = _class_line_bounds(_spec_2.cls_obj.node)
                    replaced_lines_by_file[_spec_2.cls_obj.file_path].update(range(s_ln, e_ln + 1))
                    _edits.append(SourceSpanEdit.from_replacement_lines(file_path=_spec_2.cls_obj.file_path, start_line=s_ln, end_line=e_ln, replacement_lines=(line_text,), rationale=rationale))
                    if needs_types: files_needing_types.add(_spec_2.cls_obj.file_path)
                for fp in sorted(files_needing_types):
                    _parsed = parsed_by_path[fp]
                    if (_tree_mod := as_ast(_parsed.module, ast.Module)) is None: continue
                    _bindings = _bindings_for_parsed_module(_parsed, _parsed.module_name, fp)
                    _bindings.collect_module(_tree_mod)
                    if 'types' not in _bindings.all_bound:
                        _edits.append(_append_import_lines_edit(fp, _parsed.source, _tree_mod, _bindings.import_nodes, ('import types',), frozenset(replaced_lines_by_file.get(fp, ())), rationale))
                return tuple(_edits)
            raise NeedsInput(family_discovery_reason, NeededInput.PROOF)
        base_parsed = parsed_by_path[base.file_path]
        if self.subclasses: specs = tuple((_inspect_hollow_subclass(snapshot, base, (sub_cls := OverlapClass.require(snapshot, sub_target)), parsed_by_path[sub_cls.file_path]) for sub_target in self.subclasses))
        elif not (specs := _discover_hollow_subclasses(snapshot, base, parsed_by_path)): raise NeedsInput(f'`{base.qualname}` has no collapsible hollow leaf subclasses.', NeededInput.SOURCE_CHANGE)
        names_seen: set[str] = set()
        for spec in specs:
            NeedsInput.fail_if(spec.simple_name in names_seen, f'duplicate subclass simple name `{spec.simple_name}` in collapse batch.', NeededInput.OPERATION)
            names_seen.add(spec.simple_name)
        rationale = self.rationale_text(f'Collapses {len(specs)} hollow subclass(es) into parameterized `{base.qualname}(...)` calls and deletes the hollow wrapper classes (Paper1 Thm 4.6; P158).')
        edits: list[NominalSourceEdit] = []
        edits.extend(_synthesize_base_parameterization_edits(snapshot=snapshot, base=base, base_source=base_parsed.source, specs=specs, rationale=rationale))
        specs_by_name = {spec.simple_name: spec for spec in specs}
        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        sub_bindings_by_file: dict[str, _TopLevelBindingsCollector] = {}
        for spec in specs:
            dropped_by_module[spec.module_name].add(spec.simple_name)
            del_start, del_end = _class_line_bounds(spec.cls_obj.node)
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
            if spec.cls_obj.file_path not in sub_bindings_by_file:
                sb = _TopLevelBindingsCollector(spec.module_name)
                sb.collect_module(parsed_by_path[spec.cls_obj.file_path].module)
                sub_bindings_by_file[spec.cls_obj.file_path] = sb
        NeedsInput.fail_if((non_direct_reason := _non_direct_import_refusal_reason(snapshot, (frozen_dropped_by_mod := {mod: frozenset(names) for mod, names in dropped_by_module.items()}), {spec.simple_name: spec.cls_obj.file_path for spec in specs})), non_direct_reason, NeededInput.PROOF)
        all_dropped_names = frozenset(specs_by_name)
        all_rewritten_subclasses: set[str] = set()
        for parsed in snapshot.parsed_modules:
            if not any((name in parsed.source for name in all_dropped_names)) or (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            if not (active_specs := _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=specs_by_name, dropped_by_module=frozen_dropped_by_mod)): continue
            collector = _HollowRefCollector(active_specs, frozenset((id(spec.cls_obj.node) for spec in active_specs.values() if spec.cls_obj.file_path == parsed.file_path)), parsed.source, base.facts.simple_name)
            collector.visit(tree_mod)
            if collector.unsafe_reason: raise NeedsInput(f'`{parsed.file_path}`: {collector.unsafe_reason}', NeededInput.PROOF)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, collector.span_edits, frozenset(deleted_lines_by_file.get(parsed.file_path, ())), rationale))
            rewritten_specs = [active_specs[n] for n in sorted(collector.rewritten_subclasses)]
            all_rewritten_subclasses.update(collector.rewritten_subclasses)
            caller_file_path, caller_bindings = (parsed.file_path, bindings)
            needed: list[str] = []
            for _spec in rewritten_specs:
                if _spec.cls_obj.file_path == caller_file_path: continue
                sub_bindings = sub_bindings_by_file[_spec.cls_obj.file_path]
                for _k, _rhs_src, rhs_node in _spec.kwarg_pairs():
                    for _name in sorted(_node_free_names(rhs_node)):
                        if _name not in caller_bindings.all_bound:
                            if _name in sub_bindings.all_bound:
                                if (line := f'from {_spec.module_name} import {_name}') not in needed: needed.append(line)
                            else: raise NeedsInput(f'collapsed attribute expression in `{_spec.simple_name}` references `{_name}`, which is not bound in caller `{caller_file_path}`.', NeededInput.PROOF)
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=parsed.file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=frozen_dropped_by_mod, canonical_file_path=base.file_path, canonical_module=base_parsed.module_name, canonical_name=base.facts.simple_name, needs_canonical_import=bool(collector.rewritten_subclasses), extra_import_lines=tuple(needed), rationale=rationale))
            if parsed.file_path in deleted_lines_by_file: edits.extend(_prune_all_exports_edits(parsed.file_path, tree_mod, frozenset(active_specs), rationale))
        if (uncalled_subclasses := sorted(all_dropped_names - all_rewritten_subclasses)):
            raise NeedsInput(f"hollow subclass(es) {', '.join(uncalled_subclasses)} have zero direct instantiation calls in the repository; collapsing `{base.qualname}` without call sites could drop dynamically-discovered or class-object members (Paper1 Theorem 4.8).", NeededInput.PROOF)
        return tuple(edits)

def _active_targets_in_module[SpecT](*, parsed: ParsedModule, bindings: _TopLevelBindingsCollector, specs_by_name: Mapping[str, SpecT], dropped_by_module: Mapping[str, frozenset[str]]) -> dict[str, SpecT]:
    active: dict[str, SpecT] = {name: specs_by_name[name] for name in dropped_by_module.get(parsed.module_name, frozenset()) if name in specs_by_name}
    for imp in bindings.import_nodes:
        if (imp_from := as_ast(imp, ast.ImportFrom)) is not None:
            for src_mod, drop_names in dropped_by_module.items():
                if _import_from_matches_module(bindings, imp_from, src_mod):
                    for alias in imp_from.names:
                        if alias.name in drop_names and alias.name in specs_by_name: active[alias.name] = specs_by_name[alias.name]
    return active

# ---------------------------------------------------------------------------
# Operation 2: MergeParallelClassesOperation (`merge-parallel-classes`)
# ---------------------------------------------------------------------------
_MAX_ABSORBABLE_OPTIONAL_FIELDS = 2
_AbsorbedOptionalField = declare_record('_AbsorbedOptionalField', [('name', 'str'), ('normalized_type', 'str'), ('field_line', 'str'), ('source_file_path', 'str'), ('expr_nodes', 'tuple[ast.AST, ...]')], slots=True)

@dataclass(frozen=True, kw_only=True)
class ParallelBoundaryReplacement(CodemodPayloadRecord):
    boundary: SourceRewriteTarget
    replacement: SourceRewriteTarget
    def require_file_and_symbol_pair(self) -> tuple[str, str, str, str]:
        b_file = self.boundary.file_path
        b_sym = self.boundary.qualname
        r_file = self.replacement.file_path
        r_sym = self.replacement.qualname
        NeedsInput.fail_if(not b_file or not b_sym, '`--replace-boundary` requires a non-empty BOUNDARY_FILE:func target.', NeededInput.OPERATION)
        NeedsInput.fail_if(not r_file or not r_sym, '`--replace-boundary` requires a non-empty REPLACEMENT_FILE:target.', NeededInput.OPERATION)
        return (b_file, b_sym, r_file, r_sym)

def _resolve_snapshot_module(parsed_by_path: Mapping[str, ParsedModule], file_path: str) -> ParsedModule | None:
    if (direct := parsed_by_path.get(file_path)) is not None: return direct
    norm = file_path.replace('\\', '/').lstrip('./')
    resolved_target = str(Path(file_path).resolve())
    return matches[0] if len((matches := [mod for key, mod in parsed_by_path.items() if key == resolved_target or key.replace('\\', '/') == norm or key.replace('\\', '/').endswith(f'/{norm}')])) == 1 else None

_ResolvedBoundaryReplacement = declare_record('_ResolvedBoundaryReplacement', [('boundary_parsed', 'ParsedModule'), ('boundary_name', 'str'), ('start_line', 'int'), ('end_line', 'int'), ('replacement_parsed', 'ParsedModule'), ('replacement_name', 'str')], slots=True, namespace={'replacement_import_for': lambda self, *, parsed_file_path, tree_mod, rewrote_any: None if not rewrote_any or parsed_file_path == self.replacement_parsed.file_path else None if _top_level_symbol_presence_finder(tree_mod, self.replacement_name) else f'from {self.replacement_parsed.module_name} import {self.replacement_name}'})

class _TopLevelFunctionSpanFinder(FunctionDefVisitorMixin, ast.NodeVisitor):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self._span: tuple[int, int] | None = None
    def visit_Module(self, node: ast.Module) -> None:
        for stmt in node.body: self.visit(stmt)
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == self._target_name and self._span is None: self._span = (min([d.lineno for d in node.decorator_list], default=node.lineno), node.end_lineno or node.lineno)
    def visit_ClassDef(self, node: ast.ClassDef) -> None: return
    def require_span(self, file_path: str) -> tuple[int, int]:
        NeedsInput.fail_if(self._span is None, f'Boundary function `{file_path}:{self._target_name}` not found at top level.', NeededInput.OPERATION)
        return self._span

def _direct_name_matcher(_roots: Iterable[ast.AST], target_name: str):
    _target_name = target_name
    matched = False
    for _node in _roots:
        match _node:
            case ast.Name():
                if _node.id == _target_name: matched = True
    return matched

def _top_level_symbol_presence_finder(_root, target_name: str):
    _target_name = target_name
    found = False
    def _visit(_node):
        nonlocal found
        match _node:
            case ast.Module() as node:
                for stmt in node.body: _visit(stmt)
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node:
                if node.name == _target_name: found = True
            case ast.ClassDef() as node:
                if node.name == _target_name: found = True
            case ast.Assign() as node:
                if _direct_name_matcher(node.targets, _target_name): found = True
            case ast.AnnAssign() as node:
                if _direct_name_matcher((node.target,), _target_name): found = True
            case ast.ImportFrom() as node:
                for alias in node.names:
                    if (alias.asname or alias.name) == _target_name: found = True
            case ast.Import() as node:
                for alias in node.names:
                    if (alias.asname or alias.name) == _target_name: found = True
            case _: visit_children(_node, _visit)
    _visit(_root)
    return found

def _boundary_ref_retarget_visitor(_root, old_name: str, new_name: str, retired_line_spans: tuple[tuple[int, int], ...], source: str):
    _source = source
    _old_name = old_name
    _new_name = new_name
    _retired_line_spans = retired_line_spans
    (span_edits): list[_TextSpanEdit] = []
    unsafe_reason = ''
    rewrote_any = False
    def _in_retired_span(lineno: int) -> bool: return any((lo <= lineno <= hi for lo, hi in _retired_line_spans))
    def _visit(_node):
        nonlocal rewrote_any, unsafe_reason
        match _node:
            case ast.Name() as node:
                if node.id != _old_name or _in_retired_span(node.lineno): return
                if not is_load_context(node.ctx):
                    unsafe_reason = f'`{node.id}` is rebound at line {node.lineno} and cannot be safely retargeted.'
                    return
                span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(node.id), _new_name))
                rewrote_any = True
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (unsafe_reason, span_edits, rewrote_any)

_DuplicateClassSpec = declare_record('_DuplicateClassSpec', [('params', 'tuple[_ParamSpec, ...]'), ('needs_positional_to_kw', 'bool'), ('absorbed_fields', 'tuple[_AbsorbedOptionalField, ...]', ()), ('requires_boundary_containment', 'bool', False)], _bases=(_CollapsedClassTarget,), slots=True)

def _extract_absorbable_optional_fields(*, keep: OverlapClass, dup: OverlapClass, dup_parsed: ParsedModule, dup_params: Sequence[_ParamSpec], extra_on_dup: Sequence[str]) -> tuple[_AbsorbedOptionalField, ...]:
    if len(extra_on_dup) > _MAX_ABSORBABLE_OPTIONAL_FIELDS or not _has_dataclass_decorator(keep.node) or (not _has_dataclass_decorator(dup.node)): return ()
    dup_by_name = {p.name: p for p in dup_params}
    if any((not dup_by_name[name].has_default for name in extra_on_dup)): return ()
    visitor = _AbsorbedOptionalFieldVisitor(extra_set=frozenset(extra_on_dup), src_lines=dup_parsed.source.splitlines(), source_file_path=dup.file_path)
    for stmt in dup.node.body:
        visitor.visit(stmt)
        if visitor.multiline_abort: return ()
    return () if len(visitor.found) != len(extra_on_dup) else tuple((visitor.found[name] for name in extra_on_dup))

class _AbsorbedOptionalFieldVisitor(ast.NodeVisitor):
    def __init__(self, *, extra_set: frozenset[str], src_lines: Sequence[str], source_file_path: str) -> None:
        self._extra_set = extra_set
        self._src_lines = src_lines
        self._source_file_path = source_file_path
        self.found: dict[str, _AbsorbedOptionalField] = {}
        self.multiline_abort: bool = False
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (fname := name_id(node.target)) is None or fname not in self._extra_set or (not (opt_vals := optional_values(node))): return
        if node.lineno != (node.end_lineno or node.lineno):
            self.multiline_abort = True
            return
        line_text = self._src_lines[node.lineno - 1].strip()
        self.found[fname] = _AbsorbedOptionalField(name=fname, normalized_type=_normalize_type_expr(node.annotation), field_line=line_text, source_file_path=self._source_file_path, expr_nodes=(node.annotation, opt_vals[0]))

def _string_constant_probe(root: ast.AST) -> bool:
    _result: bool = False
    for node in iter_ast_nodes(root, ast.Constant): _result = str(node.value) == node.value
    return _result

def _keep_field_insert_line_visitor(_roots, class_lineno: int):
    _class_lineno = class_lineno
    (insert_after_line): int = class_lineno
    def _visit(_node):
        nonlocal insert_after_line
        match _node:
            case ast.Expr() as node:
                if insert_after_line != _class_lineno: return
                if _string_constant_probe(node.value): insert_after_line = node.end_lineno or node.lineno
            case ast.AnnAssign() as node: insert_after_line = node.end_lineno or node.lineno
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return insert_after_line

def _insert_absorbed_fields_into_keep_edit(*, keep: OverlapClass, keep_source: str, absorbed_fields: Sequence[_AbsorbedOptionalField], rationale: str) -> SourceSpanEdit:
    src_lines = keep_source.splitlines(keepends=True)
    body_indent = ' ' * (keep.node.col_offset + 4)
    if not (anchor_line := src_lines[(insert_after_line := (_insert_visitor_insert_after_line := _keep_field_insert_line_visitor(keep.node.body, keep.node.lineno))) - 1]).endswith('\n'): anchor_line = f'{anchor_line}\n'
    return SourceSpanEdit.from_replacement_lines(file_path=keep.file_path, start_line=insert_after_line, end_line=insert_after_line, replacement_lines=tuple([anchor_line, *(f'{body_indent}{f.field_line}\n' for f in absorbed_fields)]), rationale=rationale)

def _non_init_member_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        match stmt:
            case ast.FunctionDef(name=fn_name) | ast.AsyncFunctionDef(name=fn_name):
                if fn_name != '__init__': names.add(fn_name)
    return frozenset(names)

def _all_mro_non_init_method_names(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> frozenset[str]:
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    names: set[str] = set(_non_init_member_names(cls_obj.node))
    try: mro = verdicts.linearized(cls_obj.symbol)
    except (ValueError, NeedsInput): mro = (cls_obj.symbol,)
    for anc_sym in mro:
        if (facts := (index.classes_by_symbol.get(anc_sym) or verdicts.ancestor(anc_sym))) is not None: names.update(facts.method_names)
    return frozenset(names - _BOILERPLATE_DUNDER_MEMBERS)

def _validate_parallel_duplicate(*, snapshot: CodemodSourceSnapshot, keep: OverlapClass, keep_params: tuple[_ParamSpec, ...], keep_has_var_kwargs: bool, keep_members: frozenset[str], dup: OverlapClass, dup_parsed: ParsedModule, allow_missing_required_via_boundary: bool=False) -> _DuplicateClassSpec:
    NeedsInput.fail_if(dup.symbol == keep.symbol, f'`{dup.qualname}` is already the canonical class.', NeededInput.OPERATION)
    NeedsInput.fail_if(snapshot.overlap_class_index.descendant_symbols(dup.symbol), f'`{dup.qualname}` has subclasses; merge or re-parent its subclasses first.', NeededInput.PROOF)
    NeedsInput.fail_if((reg_reason := _registered_family_refusal_reason(snapshot, dup)), reg_reason, NeededInput.PROOF)
    NeedsInput.fail_if((open_ext_reason := _open_extension_ancestor_refusal_reason(snapshot, dup)), open_ext_reason, NeededInput.PROOF)
    NeedsInput.fail_if((str_reason := _string_import_refusal_reason(snapshot, dup_parsed.module_name, dup.facts.simple_name)), str_reason, NeededInput.PROOF)
    dup_params, dup_has_var_kwargs = _constructor_signature(snapshot, dup)
    NeedsInput.fail_if(dup_has_var_kwargs and (not keep_has_var_kwargs), f'`{dup.qualname}.__init__` accepts `**kwargs` while `{keep.qualname}` does not.', NeededInput.PROOF)
    keep_params_by_name = {p.name: p for p in keep_params}
    keep_param_names = set(keep_params_by_name)
    dup_params_by_name = {p.name: p for p in dup_params}
    dup_param_names = set(dup_params_by_name)
    absorbed_fields: tuple[_AbsorbedOptionalField, ...] = ()
    if not keep_has_var_kwargs and (extra_on_dup := sorted(dup_param_names - keep_param_names)) and (not (absorbed_fields := _extract_absorbable_optional_fields(keep=keep, dup=dup, dup_parsed=dup_parsed, dup_params=dup_params, extra_on_dup=extra_on_dup))):
        raise NeedsInput(f"`{dup.qualname}` accepts field/parameter(s) {', '.join(extra_on_dup)} missing from `{keep.qualname}`.", NeededInput.PROOF)
    missing_required = sorted((p.name for p in keep_params if not p.has_default and ((dup_p := dup_params_by_name.get(p.name)) is None or dup_p.has_default)))
    requires_boundary_containment = False
    if missing_required:
        if not allow_missing_required_via_boundary:
            defaulted_on_dup = [name for name in missing_required if name in dup_params_by_name]
            absent_on_dup = [name for name in missing_required if name not in dup_params_by_name]
            parts: list[str] = []
            if absent_on_dup: parts.append(f"absent from `{dup.qualname}` ({', '.join(absent_on_dup)})")
            if defaulted_on_dup: parts.append(f"defaulted on `{dup.qualname}` ({', '.join(defaulted_on_dup)})")
            raise NeedsInput(f"`{keep.qualname}` requires field/parameter(s) {', '.join(parts)}; add defaults on `{keep.qualname}` or supply `--replace-boundary` before merging.", NeededInput.PROOF)
        requires_boundary_containment = True
    mismatched_types = [f'{p.name} ({p.annotation} vs {keep_p.annotation})' for p in dup_params if (keep_p := keep_params_by_name.get(p.name)) is not None and p.annotation and keep_p.annotation and (p.annotation != keep_p.annotation)]
    if mismatched_types: raise NeedsInput(f"`{dup.qualname}` and `{keep.qualname}` have incompatible field/parameter type(s): {', '.join(mismatched_types)}.", NeededInput.PROOF)
    if (missing_methods := sorted(_all_mro_non_init_method_names(snapshot, dup) - keep_members)):
        raise NeedsInput(f"`{dup.qualname}` supplies method(s) {', '.join(missing_methods)} (directly or via MRO) absent from `{keep.qualname}`.", NeededInput.PROOF)
    dup_pos = tuple((p.name for p in dup_params if not p.kw_only))
    return _DuplicateClassSpec(cls_obj=dup, module_name=dup_parsed.module_name, params=dup_params, needs_positional_to_kw=tuple((p.name for p in keep_params if not p.kw_only))[:len(dup_pos)] != dup_pos, absorbed_fields=absorbed_fields, requires_boundary_containment=requires_boundary_containment)

def _identity_discrimination_probe(_root, keep_name: str, dup_names: frozenset[str]):
    _keep_name = keep_name
    _dup_names = dup_names
    (_seen_stack): list[set[str]] = [set()]
    conflict_line = 0
    conflict_dup = ''
    def _note_type_test(expr: ast.expr, lineno: int) -> None:
        nonlocal conflict_dup, conflict_line
        for child in ast.walk(expr):
            match child:
                case ast.Name(id=ident):
                    if ident == _keep_name or ident in _dup_names:
                        _seen_stack[-1].add(ident)
                        if _keep_name in _seen_stack[-1]:
                            for d in _dup_names:
                                if d in _seen_stack[-1]:
                                    conflict_line = lineno
                                    conflict_dup = d
                                    return
    def _visit(_node):
        match _node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node:
                _seen_stack.append(set())
                try: visit_children(node, _visit)
                finally: _seen_stack.pop()
            case ast.Call() as node:
                match node.func:
                    case ast.Name(id='isinstance' | 'issubclass') if len(node.args) >= 2: _note_type_test(node.args[1], node.lineno)
                visit_children(node, _visit)
            case ast.MatchClass() as node:
                _note_type_test(node.cls, node.lineno)
                visit_children(node, _visit)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (conflict_line, conflict_dup)

class _ParallelClassRefCollector(_ModuleRefRewriteVisitor):
    def __init__(self, dups_by_name: Mapping[str, _DuplicateClassSpec], excluded_node_ids: frozenset[int], source: str, keep_name: str, *, in_keep_file: bool, keep_lineno: int, has_future_annotations: bool, retired_line_spans: tuple[tuple[int, int], ...]=()) -> None:
        super().__init__(excluded_node_ids, source)
        self._dups_by_name = dups_by_name
        self._keep_name = keep_name
        self._in_keep_file = in_keep_file
        self._keep_lineno = keep_lineno
        self._has_future_annotations = has_future_annotations
        self._retired_line_spans = retired_line_spans
        self._def_depth = 0
        self._annotation_depth = 0
        self.rewrote_any = False
    def _visit_annotation(self, expr: ast.expr) -> None:
        self._annotation_depth += 1
        try: self.visit(expr)
        finally: self._annotation_depth -= 1
    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list: self.visit(dec)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.annotation is not None: self._visit_annotation(arg.annotation)
        if node.args.vararg is not None and node.args.vararg.annotation is not None: self._visit_annotation(node.args.vararg.annotation)
        if node.args.kwarg is not None and node.args.kwarg.annotation is not None: self._visit_annotation(node.args.kwarg.annotation)
        if node.returns is not None: self._visit_annotation(node.returns)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): self.visit(default)
        self._def_depth += 1
        try:
            for stmt in node.body: self.visit(stmt)
        finally: self._def_depth -= 1
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None: self._visit_fn(node)
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None: self._visit_fn(node)
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._visit_annotation(node.annotation)
        if node.value is not None: self.visit(node.value)
    def _precedes_keep_at_import_time(self, lineno: int) -> bool: return False if not self._in_keep_file or self._def_depth > 0 or (self._annotation_depth > 0 and self._has_future_annotations) else lineno < self._keep_lineno
    def _in_retired_span(self, lineno: int) -> bool: return any((lo <= lineno <= hi for lo, hi in self._retired_line_spans))
    def visit_Call(self, node: ast.Call) -> None:
        match node.func:
            case ast.Name(id=ident) if ident in self._dups_by_name:
                if self._in_retired_span(node.lineno): return
                if (spec := self._dups_by_name[ident]).requires_boundary_containment:
                    self.unsafe_reason = f'constructor call `{ident}(...)` at line {node.lineno} escapes declared `--replace-boundary`; `{self._keep_name}` requires additional field(s).'
                    return
                if self._precedes_keep_at_import_time(node.lineno):
                    self.unsafe_reason = f'import-time call `{ident}(...)` at line {node.lineno} precedes `{self._keep_name}` (line {self._keep_lineno}).'
                    return
                if node.args and spec.needs_positional_to_kw:
                    if node.end_col_offset is None:
                        self.unsafe_reason = f'positional call `{ident}(...)` at line {node.lineno} lacks end_col_offset.'
                        return
                    for arg in node.args:
                        match arg:
                            case ast.Starred():
                                self.unsafe_reason = f'starred positional call `{ident}(*...)` at line {node.lineno} cannot be reordered to match canonical field order.'
                                return
                    pos_params = tuple((p.name for p in spec.params if not p.kw_only))
                    if len(node.args) > len(pos_params):
                        self.unsafe_reason = f'positional call `{ident}(...)` at line {node.lineno} passes {len(node.args)} arg(s) but only {len(pos_params)} positional param(s) known.'
                        return
                    for arg in node.args: self.visit(arg)
                    for kw in node.keywords: self.visit(kw)
                    if self.unsafe_reason: return
                    is_multi = node.lineno != node.end_lineno
                    reordered: list[str] = [f'{pname}={(ast.unparse(arg) if is_multi else _source_segment_single_line(self._source, arg))}' for pname, arg in zip(pos_params, node.args, strict=False)]
                    for kw in node.keywords:
                        val_src = ast.unparse(kw.value) if is_multi else _source_segment_single_line(self._source, kw.value)
                        reordered.append(f'{kw.arg}={val_src}' if kw.arg else f'**{val_src}')
                    self.span_edits.append(_TextSpanEdit.for_node(node, f"{self._keep_name}({', '.join(reordered)})"))
                    self.rewrote_any = True
                    return
        self.generic_visit(node)
    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self._dups_by_name or self._in_retired_span(node.lineno): return
        if not is_load_context(node.ctx):
            self.unsafe_reason = f'`{node.id}` is rebound at line {node.lineno} and cannot be safely merged.'
            return
        if self._precedes_keep_at_import_time(node.lineno):
            self.unsafe_reason = f'import-time reference `{node.id}` at line {node.lineno} precedes `{self._keep_name}` (line {self._keep_lineno}).'
            return
        self.span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(node.id), self._keep_name))
        self.rewrote_any = True

@dataclass(frozen=True, kw_only=True)
class MergeParallelClassesOperation(RepositorySourceReprovedOperation):
    duplicates: tuple[SourceRewriteTarget, ...] = ()
    boundary_replacements: tuple[ParallelBoundaryReplacement, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if(not self.duplicates, '`merge-parallel-classes` requires at least one `--drop` duplicate class.', NeededInput.OPERATION)
        keep = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        keep_parsed = parsed_by_path[keep.file_path]
        keep_params, keep_has_var_kwargs = _constructor_signature(snapshot, keep)
        cls_obj = keep
        index = snapshot.overlap_class_index
        verdicts = snapshot.class_overlap_verdicts
        _names: set[str] = set(_declared_member_names(cls_obj.node))
        try: mro = verdicts.linearized(cls_obj.symbol)
        except (ValueError, NeedsInput): mro = (cls_obj.symbol,)
        for anc_sym in mro:
            if (facts := (index.classes_by_symbol.get(anc_sym) or verdicts.ancestor(anc_sym))) is None: continue
            _names.update(facts.method_names)
            _names.update(facts.direct_declared_member_names)
        keep_members = frozenset(_names)
        dup_specs = tuple((_validate_parallel_duplicate(snapshot=snapshot, keep=keep, keep_params=keep_params, keep_has_var_kwargs=keep_has_var_kwargs, keep_members=keep_members, dup=(dup_cls := OverlapClass.require(snapshot, dup_target)), dup_parsed=parsed_by_path[dup_cls.file_path], allow_missing_required_via_boundary=bool(self.boundary_replacements)) for dup_target in self.duplicates))
        dups_by_name: dict[str, _DuplicateClassSpec] = {}
        for spec in dup_specs:
            NeedsInput.fail_if(spec.simple_name in dups_by_name, f'duplicate class simple name `{spec.simple_name}` in merge batch.', NeededInput.OPERATION)
            dups_by_name[spec.simple_name] = spec
        rationale = self.rationale_text(f"Merges duplicate class(es) {', '.join(sorted(dups_by_name))} into canonical `{keep.qualname}` and deletes the duplicate declarations (Paper1 Thm 4.8).")
        resolved_boundaries: list[_ResolvedBoundaryReplacement] = []
        retired_spans_by_file: dict[str, list[tuple[int, int]]] = {}
        for br in self.boundary_replacements:
            b_file_path, b_sym, r_file_path, r_sym = br.require_file_and_symbol_pair()
            b_parsed = NeedsInput.require_some(_resolve_snapshot_module(parsed_by_path, b_file_path), f'Boundary file `{b_file_path}` was not found in repository snapshot.', NeededInput.OPERATION)
            r_parsed = NeedsInput.require_some(_resolve_snapshot_module(parsed_by_path, r_file_path), f'Replacement file `{r_file_path}` was not found in repository snapshot.', NeededInput.OPERATION)
            b_tree = as_ast(b_parsed.module, ast.Module)
            r_tree = as_ast(r_parsed.module, ast.Module)
            NeedsInput.fail_if(b_tree is None or r_tree is None, 'Boundary or replacement module could not be parsed as an AST module.', NeededInput.PROOF)
            span_finder = _TopLevelFunctionSpanFinder(b_sym)
            span_finder.visit(b_tree)
            b_start, b_end = span_finder.require_span(b_file_path)
            NeedsInput.fail_if(not _top_level_symbol_presence_finder(r_tree, r_sym), f'Replacement target `{r_file_path}:{r_sym}` not found at top level.', NeededInput.OPERATION)
            resolved_boundaries.append(_ResolvedBoundaryReplacement(boundary_parsed=b_parsed, boundary_name=b_sym, start_line=b_start, end_line=b_end, replacement_parsed=r_parsed, replacement_name=r_sym))
            retired_spans_by_file.setdefault(b_parsed.file_path, []).append((b_start, b_end))
        edits: list[NominalSourceEdit] = []
        absorbed_by_name: dict[str, _AbsorbedOptionalField] = {}
        for spec in dup_specs:
            for afield in spec.absorbed_fields:
                if (existing := absorbed_by_name.get(afield.name)) is not None and existing.normalized_type != afield.normalized_type:
                    raise NeedsInput(f'Conflicting absorbed optional field `{afield.name}` types across merged duplicates.', NeededInput.PROOF)
                absorbed_by_name.setdefault(afield.name, afield)
        absorbed_list = tuple(absorbed_by_name.values())
        keep_absorbed_imports: list[str] = []
        if absorbed_list:
            edits.append(_insert_absorbed_fields_into_keep_edit(keep=keep, keep_source=keep_parsed.source, absorbed_fields=absorbed_list, rationale=rationale))
            if (keep_tree := as_ast(keep_parsed.module, ast.Module)) is not None:
                keep_bindings = _bindings_for_parsed_module(keep_parsed, keep_parsed.module_name, keep.file_path)
                keep_bindings.collect_module(keep_tree)
                for afield in absorbed_list:
                    if afield.source_file_path != keep.file_path and (src_t := as_ast((src_p := parsed_by_path[afield.source_file_path]).module, ast.Module)) is not None:
                        src_b = _bindings_for_parsed_module(src_p, src_p.module_name, src_p.file_path)
                        src_b.collect_module(src_t)
                        for imp in _extra_imports_for_expr_sources(exprs=afield.expr_nodes, src_bindings=src_b, src_module=src_p.module_name, dst_bindings=keep_bindings):
                            if imp not in keep_absorbed_imports: keep_absorbed_imports.append(imp)
        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        for rbr in resolved_boundaries:
            deleted_lines_by_file[rbr.boundary_parsed.file_path].update(range(rbr.start_line, rbr.end_line + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=rbr.boundary_parsed.file_path, start_line=rbr.start_line, end_line=rbr.end_line, replacement_lines=(), rationale=rationale))
        for spec in dup_specs:
            dropped_by_module[spec.module_name].add(spec.simple_name)
            del_start, del_end = _class_line_bounds(spec.cls_obj.node)
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
        NeedsInput.fail_if((non_direct_reason := _non_direct_import_refusal_reason(snapshot, (frozen_dropped_by_mod := {mod: frozenset(names) for mod, names in dropped_by_module.items()}), {spec.simple_name: spec.cls_obj.file_path for spec in dup_specs})), non_direct_reason, NeededInput.PROOF)
        all_watch_names = frozenset(dups_by_name) | frozenset((rbr.boundary_name for rbr in resolved_boundaries))
        keep_name = keep.facts.simple_name
        combined_dropped_mut: dict[str, set[str]] = defaultdict(set)
        for mod, names in frozen_dropped_by_mod.items(): combined_dropped_mut[mod].update(names)
        for rbr in resolved_boundaries: combined_dropped_mut[rbr.boundary_parsed.module_name].add(rbr.boundary_name)
        combined_dropped_by_mod = {mod: frozenset(names) for mod, names in combined_dropped_mut.items()}
        for parsed in snapshot.parsed_modules:
            if not any((name in parsed.source for name in all_watch_names)) or (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            active_dups = _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=dups_by_name, dropped_by_module=frozen_dropped_by_mod)
            active_boundaries: list[_ResolvedBoundaryReplacement] = [rbr for rbr in resolved_boundaries if rbr.boundary_name in parsed.source and _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name={rbr.boundary_name: rbr}, dropped_by_module={rbr.boundary_parsed.module_name: frozenset({rbr.boundary_name})})]
            if not active_dups and (not active_boundaries): continue
            combined_span_edits: list[_TextSpanEdit] = []
            rewrote_keep = False
            retired_spans = tuple(retired_spans_by_file.get(parsed.file_path, ()))
            if active_dups:
                if keep_name in parsed.source:
                    _id_probe_conflict_line, _id_probe_conflict_dup = _identity_discrimination_probe(tree_mod, keep_name, frozenset(active_dups))
                    NeedsInput.fail_if(_id_probe_conflict_line, f'`{parsed.file_path}:{_id_probe_conflict_line}` discriminates `{keep_name}` from `{_id_probe_conflict_dup}` at runtime; merging would collapse distinct nominal identities (Paper1 Theorem 4.8).', NeededInput.PROOF)
                collector = _ParallelClassRefCollector(active_dups, frozenset((id(spec.cls_obj.node) for spec in active_dups.values() if spec.cls_obj.file_path == parsed.file_path)), parsed.source, keep_name, in_keep_file=parsed.file_path == keep.file_path, keep_lineno=keep.node.lineno, has_future_annotations=_module_has_future_annotations(tree_mod), retired_line_spans=retired_spans)
                collector.visit(tree_mod)
                if collector.unsafe_reason: raise NeedsInput(f'`{parsed.file_path}`: {collector.unsafe_reason}', NeededInput.PROOF)
                combined_span_edits.extend(collector.span_edits)
                rewrote_keep = collector.rewrote_any
            extra_imports: list[str] = list(keep_absorbed_imports) if parsed.file_path == keep.file_path else []
            pruned_exports: set[str] = set(active_dups)
            for rbr in active_boundaries:
                _b_visitor_unsafe_reason, _b_visitor_span_edits, _b_visitor_rewrote_any = _boundary_ref_retarget_visitor(tree_mod, old_name=rbr.boundary_name, new_name=rbr.replacement_name, retired_line_spans=retired_spans, source=parsed.source)
                NeedsInput.fail_if(_b_visitor_unsafe_reason, f'`{parsed.file_path}`: {_b_visitor_unsafe_reason}', NeededInput.PROOF)
                combined_span_edits.extend(_b_visitor_span_edits)
                if (imp_line := rbr.replacement_import_for(parsed_file_path=parsed.file_path, tree_mod=tree_mod, rewrote_any=_b_visitor_rewrote_any)) is not None and imp_line not in extra_imports:
                    extra_imports.append(imp_line)
                if parsed.file_path == rbr.boundary_parsed.file_path: pruned_exports.add(rbr.boundary_name)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, combined_span_edits, frozenset(deleted_lines_by_file.get(parsed.file_path, ())), rationale))
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=parsed.file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=combined_dropped_by_mod, canonical_file_path=keep.file_path, canonical_module=keep_parsed.module_name, canonical_name=keep_name, needs_canonical_import=rewrote_keep, extra_import_lines=tuple(extra_imports), rationale=rationale))
            if parsed.file_path in deleted_lines_by_file and pruned_exports: edits.extend(_prune_all_exports_edits(parsed.file_path, tree_mod, frozenset(pruned_exports), rationale))
        if keep_absorbed_imports and keep.file_path not in {p.file_path for p in snapshot.parsed_modules if any((name in p.source for name in all_watch_names))} and ((keep_tree_imp := as_ast(keep_parsed.module, ast.Module)) is not None):
            keep_b_imp = _bindings_for_parsed_module(keep_parsed, keep_parsed.module_name, keep.file_path)
            keep_b_imp.collect_module(keep_tree_imp)
            edits.append(_append_import_lines_edit(keep.file_path, keep_parsed.source, keep_tree_imp, keep_b_imp.import_nodes, tuple(keep_absorbed_imports), frozenset(deleted_lines_by_file.get(keep.file_path, ())), rationale))
        return tuple(edits)

__all__ = ('CollapseHollowSubclassesOperation', 'MergeParallelClassesOperation', 'ParallelBoundaryReplacement')
