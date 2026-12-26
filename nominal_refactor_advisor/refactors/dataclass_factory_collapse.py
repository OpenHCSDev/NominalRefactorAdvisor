"""Collapse 0/1/2-method leaf subclasses (`@dataclass` or plain) into `functools.partial` or private-`_state` closure factories on their base class (zero new classes added, zero caller constructor rewrites, zero IMPL-9 field bloat on `Base`)."""
from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, end_line_numbers, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact, ParsedModuleSet
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import SubclassTargetedDynamicLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.classitis_codemods import (
    _BodyMethodDecl,
    _DataclassFieldDecl,
    _class_has_dataclass_flag,
    _extract_dispatchable_method_decl,
    _fn_is_abstract,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _ancestor_init_subclass_is_non_enumerating,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _count_unmerged_import_lines,
    _merge_or_append_import_lines_edits,
    _open_extension_ancestor_refusal_reason,
    _registered_family_refusal_reason,
    _snapshot_modules_by_token,
    _string_import_refusal_reason,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _decorator_leaf_name, _has_dataclass_decorator
from nominal_refactor_advisor.refactors.hollow_enum_collapse import (
    TrivialReturnMethodDecl,
    _class_deletion_end_line,
    _class_keyword_refusal_reason,
    _extract_affix_keyword,
    _extract_class_body_attrs,
    _extract_declared_name,
    extract_descriptor_property_decl,
    extract_trivial_return_method_decl,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _CollapsedClassTarget,
    _TextSpanEdit,
    _active_targets_in_module,
    _annotation_is_classvar_or_initvar,
    _base_attr_annotation_and_default,
    _coalesce_line_span_edits,
    _collect_enum_compat_df_apis,
    _dataclass_field_is_kw_only,
    _dataclass_params_for_class,
    _dataclass_rhs_flags,
    _find_declared_family_usage_hit,
    _import_from_matches_module,
    _node_accesses_subclasses_dunder,
    _normalize_type_expr,
    _prune_all_exports_edits,
    _prune_dropped_imports_and_add_canonical,
    _source_segment_single_line,
)
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name, is_load_context, name_id

_BLOCKED_BASE_NAMES: frozenset[str] = frozenset({
    'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum',
    'Exception', 'BaseException', 'Protocol', 'NamedTuple', 'TypedDict',
    'AutoRegisterMeta', 'FieldCodec',
    'CodemodPayloadRecord', 'DataclassPayloadProjection', 'DataclassJsonReport', 'DataclassJsonRow',
})
_DIRECT_ONLY_BLOCKED_BASE_NAMES: frozenset[str] = frozenset({
    'WireValue', 'ValueFamily', 'WireRecord', 'CoercedWireRecord', 'NullDefaultingWireRecord',
})
_DECLARED_FAMILY_NAMES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'FamilyMember'})
_BUILTINS_OK: frozenset[str] = frozenset({
    'int', 'str', 'float', 'bool', 'bytes', 'object', 'tuple', 'list', 'dict', 'set',
    'frozenset', 'type', 'None', 'complex', 'slice', 'bytearray', 'memoryview', 'True', 'False',
})


@dataclass(frozen=True, slots=True)
class _FactoryLeafSpec(_CollapsedClassTarget):
    declared_name: str
    base_expr_src: str
    class_attrs: Mapping[str, str]
    class_attr_types: Mapping[str, str]
    trivial_methods: Mapping[str, TrivialReturnMethodDecl]
    body_methods: Mapping[str, _BodyMethodDecl]
    method_nodes: Mapping[str, ast.FunctionDef]
    extra_fields: tuple[_DataclassFieldDecl, ...] = ()
    is_dataclass: bool = True
    is_frozen: bool = True
    mixin_method_refs: Mapping[str, tuple[str, _BodyMethodDecl]] = ()  # type: ignore[assignment]


def _has_kw_only_sentinel(node: ast.ClassDef) -> bool:
    if _dataclass_field_is_kw_only(node):
        return True
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and _normalize_type_expr(stmt.annotation).strip('\'"').rsplit('.', 1)[-1] == 'KW_ONLY':
            return True
    return False


def _is_field_call_rhs(val: ast.expr) -> bool:
    return isinstance(val, ast.Call) and ((isinstance(val.func, ast.Name) and val.func.id == 'field') or (isinstance(val.func, ast.Attribute) and val.func.attr == 'field'))


def _is_mutable_literal_expr(val: ast.expr) -> bool:
    return isinstance(val, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)) or (
        isinstance(val, ast.Call) and name_id(val.func) in ('list', 'dict', 'set', 'defaultdict', 'Counter', 'bytearray')
    )


def _extract_dc_fields_only(cls_node: ast.ClassDef, source: str) -> tuple[tuple[_DataclassFieldDecl, ...], str]:
    src_lines = source.splitlines()
    cls_kw_only = _dataclass_field_is_kw_only(cls_node)
    seen_kw_only = False
    fields: list[_DataclassFieldDecl] = []
    for stmt in cls_node.body:
        if not isinstance(stmt, ast.AnnAssign):
            continue
        if (field_name := name_id(stmt.target)) is None:
            return ((), f'non-name annotated assignment at line {stmt.lineno}')
        ann_src = _source_segment_single_line(source, stmt.annotation)
        if _normalize_type_expr(stmt.annotation).strip('\'"').rsplit('.', 1)[-1] == 'KW_ONLY':
            seen_kw_only = True
            continue
        if _annotation_is_classvar_or_initvar(stmt.annotation) or (field_name.startswith('__') and field_name.endswith('__')) or (ann_src and (ann_src == 'ClassVar' or ann_src.startswith('ClassVar[') or '.ClassVar[' in ann_src)):
            continue
        if not ann_src or '\n' in ann_src:
            return ((), f'multiline annotation on field `{field_name}`')
        default_src, has_default, field_kw_only = '', False, (cls_kw_only or seen_kw_only)
        if (opt_vals := optional_values(stmt)):
            val = opt_vals[0]
            if not (default_src := _source_segment_single_line(source, val)) or '\n' in default_src:
                return ((), f'multiline default on field `{field_name}`')
            has_default, field_kw_only, is_init = _dataclass_rhs_flags(val, cls_kw_only or seen_kw_only)
            if not is_init:
                return ((), f'init=False field `{field_name}`')
        end_lines = end_line_numbers(stmt)
        fields.append(_DataclassFieldDecl(
            name=field_name,
            annotation_src=ann_src,
            normalized_type=_normalize_type_expr(stmt.annotation),
            default_src=default_src,
            has_default=has_default,
            kw_only=field_kw_only,
            lineno=stmt.lineno,
            end_lineno=end_lines[0] if end_lines else stmt.lineno,
            source_line=src_lines[stmt.lineno - 1].strip(),
            source_expr_nodes=tuple(optional_values(stmt)),
        ))
    return (tuple(fields), '')


def _extract_factory_leaf_parts(
    node: ast.ClassDef,
    source: str,
    base_simple: str,
    *,
    uses_df: bool = False,
    allow_extra_fields: bool = False,
    allow_extra_bases: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, TrivialReturnMethodDecl], dict[str, _BodyMethodDecl], dict[str, ast.FunctionDef], tuple[_DataclassFieldDecl, ...], bool] | None:
    is_dc = _has_dataclass_decorator(node)
    if not allow_extra_bases:
        if len(node.bases) != 1 or base_simple_name(node.bases[0]) != base_simple:
            return None
    else:
        if not any(base_simple_name(b) == base_simple for b in node.bases):
            return None
    for kw in node.keywords:
        if kw.arg == 'declared_name' and uses_df:
            continue
        return None
    for dec in node.decorator_list:
        if not is_dc or _decorator_leaf_name(dec) != 'dataclass':
            return None
    fields: tuple[_DataclassFieldDecl, ...] = ()
    if is_dc:
        fields, field_err = _extract_dc_fields_only(node, source)
        if field_err:
            return None
        if any(f.name.startswith('_fn_') or f.name == '_state' or f.name.startswith('_state_') or f.name == '_variant' or f.name.startswith('_variant_') for f in fields):
            return None
        if fields and not allow_extra_fields:
            return None
    source_lines = source.splitlines()
    ext = _extract_class_body_attrs(node, source, lower_descriptor_properties=True)
    if ext.unsupported_reason:
        return None
    dc_field_names = frozenset(f.name for f in fields)
    class_attrs: dict[str, str] = {}
    class_attr_types: dict[str, str] = {}
    for aname in ext.attr_order:
        if aname in dc_field_names or aname == 'declared_name':
            continue
        if aname not in ext.attr_values:
            return None
        aval_raw = ext.attr_values[aname]
        val_node = ext.attr_nodes.get(aname)
        if '\n' in aval_raw and val_node is not None:
            aval_raw = ast.unparse(val_node)
        if val_node is not None and any(isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for sub in ast.walk(val_node)):
            return None
        class_attrs[aname] = aval_raw
        if (at := ext.attr_annotations.get(aname, '')):
            class_attr_types[aname] = at
    triv_methods: dict[str, TrivialReturnMethodDecl] = dict(ext.descriptor_properties)
    body_methods: dict[str, _BodyMethodDecl] = {}
    method_nodes: dict[str, ast.FunctionDef] = {}
    for mnode in ext.methods:
        if not isinstance(mnode, ast.FunctionDef):
            return None
        if mnode.name == '__post_init__' or (mnode.name.startswith('__') and mnode.name.endswith('__') and mnode.name != '__call__'):
            return None
        tdecl = extract_trivial_return_method_decl(mnode, source)
        if tdecl is not None:
            triv_methods[tdecl.name] = tdecl
            method_nodes[tdecl.name] = mnode
            continue
        bdecl = _extract_dispatchable_method_decl(mnode, source, source_lines, allow_classmethod=True, allow_staticmethod=True, allow_super=True, leaf_class_name=node.name)
        if bdecl is not None:
            body_methods[bdecl.name] = bdecl
            method_nodes[bdecl.name] = mnode
            continue
        return None
    return (class_attrs, class_attr_types, triv_methods, body_methods, method_nodes, fields, is_dc)


def is_dataclass_factory_leaf_ast_compatible(
    node: ast.ClassDef,
    source: str,
    base_simple: str,
    *,
    uses_df: bool = False,
    allow_extra_fields: bool = True,
    allow_extra_bases: bool = True,
) -> bool:
    return _extract_factory_leaf_parts(node, source, base_simple, uses_df=uses_df, allow_extra_fields=allow_extra_fields, allow_extra_bases=allow_extra_bases) is not None


def _extract_field_call_default(val: ast.expr, source: str) -> tuple[str, str, bool]:
    """For `field(...)`, return `(default_src, factory_src, ok)`.
    - `field(default=V)` -> `(V, '', True)`
    - `field(default_factory=F)` -> `('', F, True)`
    - anything else (`field(init=False)`, etc.) -> `('', '', False)`
    """
    if not isinstance(val, ast.Call):
        return ('', '', False)
    def_src = ''
    fac_src = ''
    for kw in val.keywords:
        if kw.arg == 'default':
            def_src = _source_segment_single_line(source, kw.value)
        elif kw.arg == 'default_factory':
            fac_src = _source_segment_single_line(source, kw.value)
        elif kw.arg in ('init', 'repr', 'compare', 'hash', 'kw_only', 'metadata'):
            if kw.arg == 'init' and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                return ('', '', False)
        else:
            return ('', '', False)
    if def_src and not fac_src and '\n' not in def_src:
        return (def_src, '', True)
    if fac_src and not def_src and '\n' not in fac_src:
        return ('', fac_src, True)
    return ('', '', False)


@dataclass(frozen=True, slots=True)
class _ScopedAttrRead:
    lineno: int
    is_self: bool
    recv_name: str
    encl_cls_id: int
    encl_declares: bool
    encl_bases: frozenset[str]
    scope_mentions: frozenset[str]
    recv_ann_names: frozenset[str]
    is_call: bool = False


@dataclass(frozen=True)
class _ModuleScopedAttrFact(ParsedModuleFact):
    reflective_literals: Mapping[str, tuple[tuple[int, str], ...]]
    reads_by_attr: Mapping[str, tuple[_ScopedAttrRead, ...]]
    annotated_names: frozenset[str] = frozenset()
    unannotated_fn_params: Mapping[int, frozenset[str]] = ()  # type: ignore[assignment]

    @classmethod
    def derive(cls, module: ParsedModule) -> _ModuleScopedAttrFact:
        refl: dict[str, list[tuple[int, str]]] = defaultdict(list)
        reads: dict[str, list[_ScopedAttrRead]] = defaultdict(list)
        tree = module.syntax_index.module
        call_func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}

        def _ann_names(ann: ast.expr | None) -> frozenset[str]:
            if ann is None:
                return frozenset()
            return frozenset(n.id for n in ast.walk(ann) if isinstance(n, ast.Name)) | frozenset(n.attr for n in ast.walk(ann) if isinstance(n, ast.Attribute))

        all_ann_names: set[str] = set()
        cls_field_anns_by_name: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
        for st_c in ast.walk(tree):
            if isinstance(st_c, ast.ClassDef):
                for bst in st_c.body:
                    if isinstance(bst, ast.AnnAssign) and isinstance(bst.target, ast.Name):
                        an = _ann_names(bst.annotation)
                        all_ann_names.update(an)
                        cls_field_anns_by_name[st_c.name][bst.target.id] = an
            elif isinstance(st_c, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if st_c.returns is not None:
                    all_ann_names.update(_ann_names(st_c.returns))
                for arg in (*st_c.args.posonlyargs, *st_c.args.args, *st_c.args.kwonlyargs):
                    if arg.annotation is not None:
                        all_ann_names.update(_ann_names(arg.annotation))

        def _resolve_attr_chain_type(expr: ast.expr, cur_cls_name: str, cur_anns: Mapping[str, frozenset[str]]) -> frozenset[str]:
            if isinstance(expr, ast.Name):
                if expr.id == 'self' and cur_cls_name:
                    return frozenset({cur_cls_name})
                return cur_anns.get(expr.id, frozenset())
            if isinstance(expr, ast.Attribute):
                base_types = _resolve_attr_chain_type(expr.value, cur_cls_name, cur_anns)
                out: set[str] = set()
                for bt in base_types:
                    if (fmap := cls_field_anns_by_name.get(bt)) and expr.attr in fmap:
                        out.update(fmap[expr.attr])
                return frozenset(out)
            return frozenset()

        def _walk(
            node: ast.AST,
            cls_id: int,
            cls_name: str,
            cls_decls: frozenset[str],
            cls_bases: frozenset[str],
            scope_mentions: frozenset[str],
            var_anns: Mapping[str, frozenset[str]],
        ) -> None:
            match node:
                case ast.ClassDef():
                    cdecls = frozenset(
                        (st.target.id for st in node.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name))
                    ) | frozenset(
                        (t.id for st in node.body if isinstance(st, ast.Assign) for t in st.targets if isinstance(t, ast.Name))
                    )
                    cbases = frozenset(base_simple_name(b) for b in node.bases)
                    cid = id(node)
                    for child in ast.iter_child_nodes(node):
                        _walk(child, cid, node.name, cdecls, cbases, scope_mentions, var_anns)
                    return
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    fn_mentions_set: set[str] = set()
                    fn_anns: dict[str, frozenset[str]] = {}
                    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                        if arg.annotation is not None:
                            fn_anns[arg.arg] = _ann_names(arg.annotation)
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name):
                            fn_mentions_set.add(sub.id)
                        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                            fn_anns[sub.target.id] = _ann_names(sub.annotation)
                        elif isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                            t_id = sub.targets[0].id
                            if t_id not in fn_anns:
                                if isinstance(sub.value, ast.Call):
                                    cname = name_id(sub.value.func) or (sub.value.func.attr if isinstance(sub.value.func, ast.Attribute) else '')
                                    if cname and cname[:1].isupper():
                                        fn_anns[t_id] = frozenset({cname})
                                elif isinstance(sub.value, ast.Attribute):
                                    if (inferred := _resolve_attr_chain_type(sub.value, cls_name, fn_anns)):
                                        fn_anns[t_id] = inferred
                        elif isinstance(sub, ast.For):
                            iter_root = sub.iter
                            while isinstance(iter_root, (ast.Call, ast.Attribute, ast.Subscript)):
                                if isinstance(iter_root, ast.Call):
                                    iter_root = iter_root.args[0] if (name_id(iter_root.func) in ('sorted', 'reversed', 'enumerate', 'list', 'tuple', 'set', 'iter') and iter_root.args) else iter_root.func
                                elif isinstance(iter_root, ast.Attribute):
                                    iter_root = iter_root.value
                                else:
                                    iter_root = iter_root.value
                            if isinstance(iter_root, ast.Name) and iter_root.id in fn_anns:
                                iter_types = fn_anns[iter_root.id]
                                for tnode in ast.walk(sub.target):
                                    if isinstance(tnode, ast.Name) and tnode.id not in fn_anns:
                                        fn_anns[tnode.id] = iter_types
                    fn_mentions = frozenset(fn_mentions_set)
                    for child in ast.iter_child_nodes(node):
                        _walk(child, cls_id, cls_name, cls_decls, cls_bases, fn_mentions, fn_anns)
                    return
                case ast.Call():
                    fn = name_id(node.func)
                    if fn in ('getattr', 'hasattr', 'setattr', 'delattr') and len(node.args) >= 2:
                        if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                            refl[node.args[1].value].append((node.lineno, fn))
                case ast.Attribute():
                    rname = node.value.id if isinstance(node.value, ast.Name) else (node.value.func.id if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) else '')
                    is_self = isinstance(node.value, ast.Name) and node.value.id == 'self'
                    reads[node.attr].append(_ScopedAttrRead(
                        lineno=node.lineno,
                        is_self=is_self,
                        recv_name=rname,
                        encl_cls_id=cls_id,
                        encl_declares=node.attr in cls_decls,
                        encl_bases=cls_bases,
                        scope_mentions=scope_mentions,
                        recv_ann_names=var_anns.get(rname, frozenset()),
                        is_call=(id(node) in call_func_ids),
                    ))
            for child in ast.iter_child_nodes(node):
                _walk(child, cls_id, cls_name, cls_decls, cls_bases, scope_mentions, var_anns)

        top_mentions = frozenset(n.id for st in tree.body if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(st) if isinstance(n, ast.Name))
        _walk(tree, -1, '', frozenset(), frozenset(), top_mentions, {})
        return cls(
            reflective_literals={k: tuple(v) for k, v in refl.items()},
            reads_by_attr={k: tuple(v) for k, v in reads.items()},
            annotated_names=frozenset(all_ann_names),
        )


@dataclass(frozen=True, slots=True)
class _PrivateFieldAccessIndex:
    modules_by_mention: Mapping[str, tuple[str, ...]]

    @classmethod
    def for_snapshot(cls, snapshot: CodemodSourceSnapshot) -> _PrivateFieldAccessIndex:
        return snapshot.retained_operation_derivation((cls,), lambda: cls._build(snapshot))

    @classmethod
    def _build(cls, snapshot: CodemodSourceSnapshot) -> _PrivateFieldAccessIndex:
        by_tok = _snapshot_modules_by_token(snapshot)
        return cls(modules_by_mention={k: tuple(m.file_path for m in ms) for k, ms in by_tok.items()})


def _private_field_external_read_reason(
    snapshot: CodemodSourceSnapshot,
    *,
    base_simple: str,
    leaf_spec: _FactoryLeafSpec,
    private_names: frozenset[str],
    callable_private_names: frozenset[str],
    mro_nodes: Sequence[ast.ClassDef],
    access_index: _PrivateFieldAccessIndex,
    parsed_by_path: Mapping[str, ParsedModule],
) -> str | None:
    """Prove no external consumer reads `inst.<private_field>` outside `leaf_spec`'s own methods (lazy per-module fact)."""
    for anc_node in mro_nodes:
        for sub in ast.walk(anc_node):
            if isinstance(sub, ast.Attribute) and sub.attr in private_names and isinstance(sub.value, ast.Name) and sub.value.id in ('self', 'cls'):
                return f'`{anc_node.name}` accesses `{sub.value.id}.{sub.attr}` in base MRO; cannot keep `{sub.attr}` private in `_state`.'
    leaf_name = leaf_spec.simple_name
    leaf_path = leaf_spec.cls_obj.file_path
    leaf_lineno = leaf_spec.cls_obj.node.lineno
    leaf_parsed = parsed_by_path[leaf_path]
    leaf_cls_id = id(leaf_parsed.syntax_index.classes_by_line[leaf_lineno]) if leaf_lineno in leaf_parsed.syntax_index.classes_by_line else -1
    leaf_files = frozenset(access_index.modules_by_mention.get(leaf_name, ()))
    base_files = frozenset(access_index.modules_by_mention.get(base_simple, ()))
    relevant_files = leaf_files | base_files
    for fp in relevant_files:
        fp_parsed = parsed_by_path[fp]
        fact = fp_parsed.fact(_ModuleScopedAttrFact)
        mod_imp_names = frozenset(
            alias.asname or alias.name.split('.', 1)[0]
            for st_im in fp_parsed.syntax_index.module.body
            if isinstance(st_im, ast.Import)
            for alias in st_im.names
        )
        for fname in private_names:
            for rln, rfn in fact.reflective_literals.get(fname, ()):
                return f'`{fp}:{rln}` accesses `{fname}` reflectively via `{rfn}`.'
            is_callable_field = fname in callable_private_names
            for rd in fact.reads_by_attr.get(fname, ()):
                if rd.encl_cls_id == leaf_cls_id:
                    continue
                if rd.is_self or rd.recv_name in ('cls', 'super') or rd.recv_name in mod_imp_names:
                    continue
                if rd.is_call and not is_callable_field:
                    continue
                if rd.recv_name == leaf_name:
                    return f'`{fp}:{rd.lineno}` reads `{leaf_name}(...).{fname}`; cannot keep private in `_state`.'
                if base_simple in rd.recv_ann_names or leaf_name in rd.recv_ann_names:
                    return f'`{fp}:{rd.lineno}` reads `.{fname}` on `{base_simple}`-typed receiver `{rd.recv_name}`; cannot keep private in `_state`.'
                if rd.recv_name and rd.recv_name[:1].isupper() and rd.recv_name != base_simple:
                    continue
                if not rd.recv_ann_names and rd.recv_name and fp in leaf_files and (leaf_name in fact.annotated_names):
                    return f'`{fp}:{rd.lineno}` reads `.{fname}` on unannotated receiver `{rd.recv_name}` in module mentioning `{leaf_name}`; cannot keep private in `_state`.'
                if leaf_name in rd.scope_mentions:
                    if rd.recv_ann_names and base_simple not in rd.recv_ann_names and leaf_name not in rd.recv_ann_names:
                        continue
                    return f'`{fp}:{rd.lineno}` reads `.{fname}` in scope mentioning `{leaf_name}`; cannot keep private in `_state`.'
    return None


def _collect_base_attr_ctor_classmethods(mro_nodes: Sequence[ast.ClassDef]) -> dict[str, str]:
    """Return `{method_name: attr_name}` for 0-arg `@classmethod`s of the form `def m(cls): return cls(cls.<attr>)`."""
    found: dict[str, str] = {}
    seen: set[str] = set()
    for anc_n in mro_nodes:
        for st in anc_n.body:
            if not isinstance(st, ast.FunctionDef) or st.name.startswith('__') or st.name in seen:
                continue
            seen.add(st.name)
            if not any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list) or _fn_is_abstract(st):
                continue
            if len(st.args.args) != 1 or st.args.posonlyargs or st.args.kwonlyargs or st.args.vararg or st.args.kwarg:
                continue
            body = [s for s in st.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
            if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call):
                continue
            cls_p = st.args.args[0].arg
            call = body[0].value
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == cls_p
                and len(call.args) == 1
                and not call.keywords
                and isinstance(call.args[0], ast.Attribute)
                and isinstance(call.args[0].value, ast.Name)
                and call.args[0].value.id == cls_p
            ):
                found[st.name] = call.args[0].attr
    return found


def _coalesce_from_imports(import_lines: Sequence[str]) -> list[str]:
    """Merge multiple `from mod import a` lines for the same module into one line."""
    grouped: dict[str, list[str]] = {}
    order: list[tuple[bool, str]] = []
    seen_other: set[str] = set()
    for raw in import_lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith('from ') and ' import ' in s and ' as ' not in s and '(' not in s:
            mod, names_s = s[5:].split(' import ', 1)
            mod = mod.strip()
            names = [n.strip() for n in names_s.split(',') if n.strip()]
            if mod not in grouped:
                grouped[mod] = []
                order.append((True, mod))
            for nm in names:
                if nm not in grouped[mod]:
                    grouped[mod].append(nm)
        else:
            if s not in seen_other:
                seen_other.add(s)
                order.append((False, s))
    out: list[str] = []
    for is_from, key in order:
        if is_from:
            out.append(f"from {key} import {', '.join(grouped[key])}")
        else:
            out.append(key)
    return out


def _collect_base_expr_classmethods(mro_nodes: Sequence[ast.ClassDef]) -> dict[str, tuple[str, tuple[str, ...], ast.expr]]:
    """Return `{mname: (cls_param, param_names, return_expr)}` for single-return `@classmethod`s that only read `cls.<attr>`."""
    found: dict[str, tuple[str, tuple[str, ...], ast.expr]] = {}
    seen: set[str] = set()
    for anc_n in mro_nodes:
        for st in anc_n.body:
            mname = ''
            cls_p = ''
            extra_args: list[ast.arg] = []
            ret_expr: ast.expr | None = None
            if isinstance(st, ast.FunctionDef) and not st.name.startswith('__') and any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list) and not _fn_is_abstract(st):
                if st.args.args and not st.args.posonlyargs and not st.args.kwonlyargs and not st.args.vararg and not st.args.kwarg and not st.args.defaults:
                    body = [s for s in st.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
                    if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
                        mname = st.name
                        cls_p = st.args.args[0].arg
                        extra_args = list(st.args.args[1:])
                        ret_expr = body[0].value
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and not st.targets[0].id.startswith('__') and isinstance(st.value, ast.Call) and name_id(st.value.func) == 'classmethod' and len(st.value.args) == 1 and isinstance(st.value.args[0], ast.Lambda):
                lam = st.value.args[0]
                if lam.args.args and not lam.args.posonlyargs and not lam.args.kwonlyargs and not lam.args.vararg and not lam.args.kwarg and not lam.args.defaults:
                    mname = st.targets[0].id
                    cls_p = lam.args.args[0].arg
                    extra_args = list(lam.args.args[1:])
                    ret_expr = lam.body
            if not mname or mname in seen or ret_expr is None:
                continue
            seen.add(mname)
            cls_attr_val_ids = {id(sub.value) for sub in ast.walk(ret_expr) if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == cls_p}
            if not cls_attr_val_ids:
                continue
            if any(isinstance(sub, ast.Name) and sub.id == cls_p and id(sub) not in cls_attr_val_ids for sub in ast.walk(ret_expr)):
                continue
            if any(isinstance(sub, ast.Call) and name_id(sub.func) == 'super' for sub in ast.walk(ret_expr)):
                continue
            found[mname] = (cls_p, tuple(a.arg for a in extra_args), ret_expr)
    return found


def _inline_cls_attr_classmethod_call(
    cls_param: str,
    param_names: tuple[str, ...],
    ret_expr: ast.expr,
    call_node: ast.Call,
    const_map: Mapping[str, str],
) -> str | None:
    """Substitute `cls.<attr>` with known constant values and formal params with call arguments; return expression source or None."""
    if any(isinstance(a, ast.Starred) for a in call_node.args) or any(kw.arg is None for kw in call_node.keywords):
        return None
    if len(call_node.args) + len(call_node.keywords) != len(param_names):
        return None
    arg_by_name: dict[str, ast.expr] = {}
    for pn, av in zip(param_names, call_node.args):
        arg_by_name[pn] = av
    for kw in call_node.keywords:
        assert kw.arg is not None
        if kw.arg not in param_names or kw.arg in arg_by_name:
            return None
        arg_by_name[kw.arg] = kw.value
    if len(arg_by_name) != len(param_names):
        return None
    # Verify every `cls.<attr>` is in `const_map` and no free name outside params/builtins is referenced
    attr_nodes: dict[str, ast.expr] = {}
    for sub in ast.walk(ret_expr):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == cls_param:
            if sub.attr not in const_map:
                return None
            if sub.attr not in attr_nodes:
                try:
                    attr_nodes[sub.attr] = ast.parse(const_map[sub.attr], mode='eval').body
                except SyntaxError:
                    return None
        elif isinstance(sub, ast.Name) and sub.id != cls_param and sub.id not in arg_by_name and sub.id not in _BUILTINS_OK:
            return None

    class _Subst(ast.NodeTransformer):
        def visit_Attribute(self, n: ast.Attribute) -> ast.AST:
            if isinstance(n.value, ast.Name) and n.value.id == cls_param and n.attr in attr_nodes:
                return ast.copy_location(ast.parse(const_map[n.attr], mode='eval').body, n)
            return self.generic_visit(n)

        def visit_Name(self, n: ast.Name) -> ast.AST:
            if n.id in arg_by_name and is_load_context(n.ctx):
                return ast.copy_location(ast.parse(ast.unparse(arg_by_name[n.id]), mode='eval').body, n)
            return n

    copied = ast.parse(ast.unparse(ret_expr), mode='eval').body
    transformed = _Subst().visit(copied)
    ast.fix_missing_locations(transformed)
    out = ast.unparse(transformed)
    return out if '\n' not in out else None


def _build_pure_factory_call_checker(snapshot: CodemodSourceSnapshot):
    """Build a cached lazy checker `(callee_name, arg_pos, kw_name) -> bool` proving a bare callable arg is ONLY called."""
    def _build():
        parsed_by_path: dict[str, ParsedModule] = {m.file_path: m for m in snapshot.parsed_modules}
        access_idx = _PrivateFieldAccessIndex.for_snapshot(snapshot)
        fn_defs_cache: dict[str, list[tuple[ast.FunctionDef, bool]]] = {}
        dc_defs_cache: dict[str, list[tuple[str, ast.ClassDef, str]]] = {}
        memo: dict[tuple[str, int | None, str | None], bool] = {}
        attr_memo: dict[str, bool] = {}
        in_progress: set[tuple[str, int | None, str | None]] = set()

        def _lookup_defs(callee_name: str) -> tuple[list[tuple[ast.FunctionDef, bool]], list[tuple[str, ast.ClassDef, str]]]:
            if callee_name in fn_defs_cache:
                return (fn_defs_cache[callee_name], dc_defs_cache[callee_name])
            fns: list[tuple[ast.FunctionDef, bool]] = []
            dcs: list[tuple[str, ast.ClassDef, str]] = []
            def_pat = f'def {callee_name}('
            cls_pat = f'class {callee_name}'
            for fp in access_idx.modules_by_mention.get(callee_name, ()):
                m = parsed_by_path[fp]
                if def_pat not in m.source and cls_pat not in m.source:
                    continue
                for st in m.syntax_index.module.body:
                    if isinstance(st, ast.FunctionDef) and st.name == callee_name:
                        fns.append((st, False))
                    elif isinstance(st, ast.ClassDef):
                        if st.name == callee_name and _has_dataclass_decorator(st):
                            dcs.append((fp, st, m.source))
                        if def_pat in m.source:
                            for cst in st.body:
                                if isinstance(cst, ast.FunctionDef) and cst.name == callee_name:
                                    is_static = any(_decorator_leaf_name(d) == 'staticmethod' for d in cst.decorator_list)
                                    fns.append((cst, not is_static))
            fn_defs_cache[callee_name] = fns
            dc_defs_cache[callee_name] = dcs
            return (fns, dcs)

        def _is_pure_attr_factory(attr_name: str) -> bool:
            if (cached := attr_memo.get(attr_name)) is not None:
                return cached
            cand_fps = access_idx.modules_by_mention.get(attr_name, ())
            called_once = False
            bad_use = False
            for cfp in cand_fps:
                fact_c = parsed_by_path[cfp].fact(_ModuleScopedAttrFact)
                for rd_c in fact_c.reads_by_attr.get(attr_name, ()):
                    if rd_c.is_call:
                        called_once = True
                    else:
                        bad_use = True
                        break
                if bad_use:
                    break
            res = called_once and not bad_use
            attr_memo[attr_name] = res
            return res

        def _is_pure_factory_slot(callee_name: str, arg_pos: int | None, kw_name: str | None) -> bool:
            if callee_name == '__attr__' and kw_name is not None:
                return _is_pure_attr_factory(kw_name)
            key = (callee_name, arg_pos, kw_name)
            if (cached := memo.get(key)) is not None:
                return cached
            if key in in_progress:
                return False
            in_progress.add(key)
            res = False
            fns, dcs = _lookup_defs(callee_name)
            if len(fns) == 1:
                fn, has_recv = fns[0]
                pname = ''
                if kw_name is not None:
                    if any(a.arg == kw_name for a in (*fn.args.args, *fn.args.kwonlyargs)):
                        pname = kw_name
                elif arg_pos is not None:
                    pos_all = [*fn.args.posonlyargs, *fn.args.args]
                    eff_pos = arg_pos + (1 if has_recv else 0)
                    if 0 <= eff_pos < len(pos_all):
                        pname = pos_all[eff_pos].arg
                if pname:
                    call_f_ids: set[int] = set()
                    fwd_ok_ids: set[int] = set()
                    for sub in ast.walk(fn):
                        if isinstance(sub, ast.Call):
                            if isinstance(sub.func, ast.Name) and sub.func.id == pname:
                                call_f_ids.add(id(sub.func))
                            else:
                                sub_callee = name_id(sub.func) or (sub.func.attr if isinstance(sub.func, ast.Attribute) else None)
                                if sub_callee and sub_callee != callee_name:
                                    for si, sa in enumerate(sub.args):
                                        if isinstance(sa, ast.Name) and sa.id == pname and _is_pure_factory_slot(sub_callee, si, None):
                                            fwd_ok_ids.add(id(sa))
                                    for skw in sub.keywords:
                                        if skw.arg is not None and isinstance(skw.value, ast.Name) and skw.value.id == pname and _is_pure_factory_slot(sub_callee, None, skw.arg):
                                            fwd_ok_ids.add(id(skw.value))
                    all_uses = [sub for st_b in fn.body for sub in ast.walk(st_b) if isinstance(sub, ast.Name) and sub.id == pname]
                    ok_ids = call_f_ids | fwd_ok_ids
                    if ok_ids and all(id(u) in ok_ids for u in all_uses):
                        res = True
            elif len(dcs) == 1:
                dc_fp, dc_node, dc_src = dcs[0]
                dc_fields, dc_err = _extract_dc_fields_only(dc_node, dc_src)
                if not dc_err and dc_fields:
                    slot_name = ''
                    if kw_name is not None:
                        if any(f.name == kw_name for f in dc_fields):
                            slot_name = kw_name
                    elif arg_pos is not None:
                        pos_f = [f for f in dc_fields if not f.kw_only]
                        if 0 <= arg_pos < len(pos_f):
                            slot_name = pos_f[arg_pos].name
                    if slot_name:
                        if _is_pure_attr_factory(slot_name):
                            res = True
                        else:
                            cand_fps = frozenset(access_idx.modules_by_mention.get(callee_name, ())) | {dc_fp}
                            called_once = False
                            bad_use = False
                            for cfp in cand_fps:
                                fact_c = parsed_by_path[cfp].fact(_ModuleScopedAttrFact)
                                for rd_c in fact_c.reads_by_attr.get(slot_name, ()):
                                    if rd_c.is_call:
                                        called_once = True
                                    else:
                                        bad_use = True
                                        break
                                if bad_use:
                                    break
                            if called_once and not bad_use:
                                res = True
            in_progress.discard(key)
            memo[key] = res
            return res

        return _is_pure_factory_slot
    return snapshot.retained_operation_derivation(('pure_factory_call_checker_v2',), _build)


def _collect_base_pure_ctor_classmethods(mro_nodes: Sequence[ast.ClassDef]) -> frozenset[str]:
    """Return names of `@classmethod`s on `mro_nodes` that only use `cls` as `cls(...)` (no `super()`, no `cls.<attr>`, no bare `cls`)."""
    pure: set[str] = set()
    seen: set[str] = set()
    for anc_n in mro_nodes:
        for st in anc_n.body:
            mname = ''
            cls_param = ''
            body_root: ast.AST | None = None
            if isinstance(st, ast.FunctionDef) and not st.name.startswith('__') and any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list) and not _fn_is_abstract(st) and st.args.args:
                mname = st.name
                cls_param = st.args.args[0].arg
                body_root = st
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and not st.targets[0].id.startswith('__') and isinstance(st.value, ast.Call) and name_id(st.value.func) == 'classmethod' and len(st.value.args) == 1 and isinstance(st.value.args[0], ast.Lambda) and st.value.args[0].args.args:
                mname = st.targets[0].id
                cls_param = st.value.args[0].args.args[0].arg
                body_root = st.value.args[0]
            if not mname or mname in seen or body_root is None:
                continue
            seen.add(mname)
            call_func_ids: set[int] = set()
            has_super = False
            for sub in ast.walk(body_root):
                if isinstance(sub, ast.Call):
                    if name_id(sub.func) == 'super':
                        has_super = True
                        break
                    if isinstance(sub.func, ast.Name) and sub.func.id == cls_param:
                        call_func_ids.add(id(sub.func))
            if has_super or not call_func_ids:
                continue
            if all(id(sub) in call_func_ids for sub in ast.walk(body_root) if isinstance(sub, ast.Name) and sub.id == cls_param):
                pure.add(mname)
    return frozenset(pure)


def _scan_and_rewrite_factory_leaf_refs(
    tree: ast.Module,
    *,
    active_names: frozenset[str],
    excluded_class_ids: frozenset[int],
    base_name: str,
    leaf_declared_names: Mapping[str, str] = (),  # type: ignore[assignment]
    leaf_const_attrs: Mapping[str, Mapping[str, str]] = (),  # type: ignore[assignment]
    base_inherited_attrs: frozenset[str] = frozenset(),
    leaf_own_attrs: Mapping[str, frozenset[str]] = (),  # type: ignore[assignment]
    base_ctor_classmethods: frozenset[str] = frozenset(),
    base_attr_ctor_classmethods: Mapping[str, str] = (),  # type: ignore[assignment]
    base_expr_classmethods: Mapping[str, tuple[str, tuple[str, ...], ast.expr]] = (),  # type: ignore[assignment]
    pure_factory_call_checker=None,
    source_lines: Sequence[str] = (),
    direct_calls_out: dict[str, list[ast.Call]] | None = None,
    first_class_leaves_out: set[str] | None = None,
) -> tuple[dict[str, str], dict[str, list[_TextSpanEdit]], set[str]]:
    """Scan a module for references to collapsed factory leaves, tracking unsafe reasons and edits PER LEAF."""
    unsafe_by_leaf: dict[str, str] = {}
    spans_by_leaf: dict[str, list[_TextSpanEdit]] = defaultdict(list)
    base_imp_leaves: set[str] = set()
    annotation_depth = 0

    def _mark_first_class(lname: str) -> None:
        if first_class_leaves_out is not None:
            first_class_leaves_out.add(lname)

    def _rewrite_type_expr(node: ast.expr) -> None:
        nonlocal annotation_depth
        annotation_depth += 1
        try:
            _visit(node)
        finally:
            annotation_depth -= 1

    def _visit(node: ast.AST) -> None:
        match node:
            case ast.ClassDef():
                if id(node) in excluded_class_ids:
                    return
                for b in node.bases:
                    if isinstance(b, ast.Name) and b.id in active_names:
                        unsafe_by_leaf.setdefault(b.id, f'Class `{node.name}` at line {node.lineno} subclasses collapsed leaf `{b.id}`.')
                for child in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
                    _visit(child)
                for st_c in node.body:
                    if (
                        pure_factory_call_checker is not None
                        and isinstance(st_c, ast.Assign)
                        and len(st_c.targets) == 1
                        and isinstance(st_c.targets[0], ast.Name)
                        and isinstance(st_c.value, ast.Name)
                        and st_c.value.id in active_names
                        and pure_factory_call_checker('__attr__', None, st_c.targets[0].id)
                    ):
                        _mark_first_class(st_c.value.id)
                        continue
                    if (
                        pure_factory_call_checker is not None
                        and isinstance(st_c, ast.AnnAssign)
                        and isinstance(st_c.target, ast.Name)
                        and isinstance(st_c.value, ast.Name)
                        and st_c.value.id in active_names
                        and pure_factory_call_checker('__attr__', None, st_c.target.id)
                    ):
                        _mark_first_class(st_c.value.id)
                        _rewrite_type_expr(st_c.annotation)
                        continue
                    _visit(st_c)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list:
                    _visit(dec)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *variadic_parameters(node.args)):
                    for ann in declared_annotations(arg):
                        _rewrite_type_expr(ann)
                for ret_ann in declared_annotations(node):
                    _rewrite_type_expr(ret_ann)
                for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                    _visit(default)
                for stmt in node.body:
                    _visit(stmt)
            case ast.Assign():
                for t in node.targets:
                    _visit(t)
                val_rhs = node.value
                is_type_alias_rhs = (
                    (isinstance(val_rhs, ast.BinOp) and isinstance(val_rhs.op, ast.BitOr))
                    or (isinstance(val_rhs, ast.Subscript) and (name_id(val_rhs.value) or '') in ('Union', 'Optional', 'Sequence', 'Mapping', 'MutableMapping', 'Iterable', 'Iterator', 'Callable', 'ClassVar', 'Final', 'Annotated', 'Type', 'type', 'tuple', 'list', 'set', 'frozenset', 'dict'))
                )
                if is_type_alias_rhs:
                    _rewrite_type_expr(val_rhs)
                else:
                    _visit(val_rhs)
            case ast.AnnAssign():
                _visit(node.target)
                _rewrite_type_expr(node.annotation)
                for val in optional_values(node):
                    _visit(val)
            case ast.TypeAlias():
                _rewrite_type_expr(node.value)
            case ast.MatchClass():
                if (cls_n := name_id(node.cls)) is not None and cls_n in active_names:
                    unsafe_by_leaf.setdefault(cls_n, f'`match` class pattern `{cls_n}(...)` at line {node.lineno} requires a real class, not a factory.')
                visit_children(node, _visit)
            case ast.Call():
                fn_name = name_id(node.func)
                if fn_name in ('isinstance', 'issubclass') and len(node.args) >= 2:
                    for sub in ast.walk(node.args[1]):
                        if isinstance(sub, ast.Name) and sub.id in active_names:
                            unsafe_by_leaf.setdefault(sub.id, f'`{fn_name}(...)` at line {node.lineno} checks collapsed leaf `{sub.id}` as a runtime type.')
                if isinstance(node.func, ast.Name) and node.func.id in active_names:
                    if direct_calls_out is not None:
                        direct_calls_out[node.func.id].append(node)
                    for a in node.args:
                        _visit(a)
                    for kw in node.keywords:
                        _visit(kw.value)
                    return
                if isinstance(node.func, ast.IfExp) and (
                    (isinstance(node.func.body, ast.Name) and node.func.body.id in active_names)
                    or (isinstance(node.func.orelse, ast.Name) and node.func.orelse.id in active_names)
                ):
                    _visit(node.func.test)
                    if isinstance(node.func.body, ast.Name) and node.func.body.id in active_names:
                        _mark_first_class(node.func.body.id)
                    else:
                        _visit(node.func.body)
                    if isinstance(node.func.orelse, ast.Name) and node.func.orelse.id in active_names:
                        _mark_first_class(node.func.orelse.id)
                    else:
                        _visit(node.func.orelse)
                    for a in node.args:
                        _visit(a)
                    for kw in node.keywords:
                        _visit(kw.value)
                    return
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in active_names
                    and base_ctor_classmethods
                    and node.func.attr in base_ctor_classmethods
                    and node.func.attr not in leaf_own_attrs.get(node.func.value.id, ())
                    and node.func.lineno == node.func.end_lineno
                    and node.func.end_col_offset is not None
                    and 1 <= node.func.lineno <= len(source_lines)
                ):
                    lname = node.func.value.id
                    mname = node.func.attr
                    line_b = source_lines[node.func.lineno - 1].encode('utf-8')
                    open_p = line_b.find(b'(', node.func.end_col_offset)
                    if open_p >= 0:
                        _mark_first_class(lname)
                        base_imp_leaves.add(lname)
                        rep = f'{base_name}.{mname}.__func__({lname}, ' if (node.args or node.keywords) else f'{base_name}.{mname}.__func__({lname}'
                        spans_by_leaf[lname].append(_TextSpanEdit(node.func.lineno, node.func.col_offset, open_p + 1, rep))
                        for a in node.args:
                            _visit(a)
                        for kw in node.keywords:
                            _visit(kw.value)
                        return
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in active_names
                    and not node.args
                    and not node.keywords
                    and base_attr_ctor_classmethods
                    and node.func.attr in base_attr_ctor_classmethods
                    and node.func.attr not in leaf_own_attrs.get(node.func.value.id, ())
                    and node.lineno == node.end_lineno
                    and node.end_col_offset is not None
                ):
                    lname = node.func.value.id
                    attr_nm = base_attr_ctor_classmethods[node.func.attr]
                    if (val_s := leaf_const_attrs.get(lname, {}).get(attr_nm)):
                        _mark_first_class(lname)
                        spans_by_leaf[lname].append(_TextSpanEdit(node.lineno, node.col_offset, node.end_col_offset, f'{lname}({val_s})'))
                        return
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in active_names
                    and base_expr_classmethods
                    and node.func.attr in base_expr_classmethods
                    and node.func.attr not in leaf_own_attrs.get(node.func.value.id, ())
                    and node.lineno == node.end_lineno
                    and node.end_col_offset is not None
                ):
                    lname = node.func.value.id
                    cls_p, p_names, ret_e = base_expr_classmethods[node.func.attr]
                    cmap = dict(leaf_const_attrs.get(lname, {}))
                    if leaf_declared_names and lname in leaf_declared_names:
                        cmap['declared_name'] = repr(leaf_declared_names[lname])
                    if (inlined := _inline_cls_attr_classmethod_call(cls_p, p_names, ret_e, node, cmap)) is not None:
                        spans_by_leaf[lname].append(_TextSpanEdit(node.lineno, node.col_offset, node.end_col_offset, inlined))
                        for a in node.args:
                            _visit(a)
                        for kw in node.keywords:
                            _visit(kw.value)
                        return
                if fn_name == 'field':
                    for a in node.args:
                        _visit(a)
                    for kw in node.keywords:
                        if kw.arg == 'default_factory' and isinstance(kw.value, ast.Name) and kw.value.id in active_names:
                            _mark_first_class(kw.value.id)
                            continue
                        _visit(kw.value)
                    return
                if fn_name in ('cast', 'NewType') and len(node.args) >= 2:
                    _rewrite_type_expr(node.args[0] if fn_name == 'cast' else node.args[1])
                    _visit(node.args[1] if fn_name == 'cast' else node.args[0])
                    for a in node.args[2:]:
                        _visit(a)
                    for kw in node.keywords:
                        _visit(kw.value)
                    return
                if fn_name == 'TypeVar':
                    for a in node.args:
                        _visit(a)
                    for kw in node.keywords:
                        if kw.arg == 'bound':
                            _rewrite_type_expr(kw.value)
                        else:
                            _visit(kw.value)
                    return
                if fn_name in ('defaultdict', 'map', 'partial') and node.args:
                    p_target = name_id(node.args[0]) if fn_name == 'partial' else None
                    if isinstance(node.args[0], ast.Name) and node.args[0].id in active_names:
                        _mark_first_class(node.args[0].id)
                    else:
                        _visit(node.args[0])
                    for idx_p, a in enumerate(node.args[1:]):
                        if fn_name == 'partial' and pure_factory_call_checker is not None and p_target and isinstance(a, ast.Name) and a.id in active_names and pure_factory_call_checker(p_target, idx_p, None):
                            _mark_first_class(a.id)
                            continue
                        _visit(a)
                    for kw in node.keywords:
                        if (
                            fn_name == 'partial'
                            and pure_factory_call_checker is not None
                            and kw.arg is not None
                            and isinstance(kw.value, ast.Name)
                            and kw.value.id in active_names
                            and ((p_target and pure_factory_call_checker(p_target, None, kw.arg)) or pure_factory_call_checker('__attr__', None, kw.arg))
                        ):
                            _mark_first_class(kw.value.id)
                            continue
                        _visit(kw.value)
                    return
                callee_lookup = fn_name or (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                if pure_factory_call_checker is not None and callee_lookup is not None:
                    _visit(node.func)
                    for idx_a, a in enumerate(node.args):
                        if isinstance(a, ast.Name) and a.id in active_names and pure_factory_call_checker(callee_lookup, idx_a, None):
                            _mark_first_class(a.id)
                            continue
                        _visit(a)
                    for kw in node.keywords:
                        if kw.arg is not None and isinstance(kw.value, ast.Name) and kw.value.id in active_names and pure_factory_call_checker(callee_lookup, None, kw.arg):
                            _mark_first_class(kw.value.id)
                            continue
                        _visit(kw.value)
                    return
                visit_children(node, _visit)
            case ast.Attribute():
                if isinstance(node.value, ast.Name) and node.value.id in active_names:
                    lname = node.value.id
                    if is_load_context(node.ctx) and node.end_col_offset is not None and node.lineno == node.end_lineno:
                        if node.attr == '__name__':
                            spans_by_leaf[lname].append(_TextSpanEdit(node.lineno, node.col_offset, node.end_col_offset, repr(lname)))
                            return
                        if node.attr == 'declared_name' and leaf_declared_names and lname in leaf_declared_names:
                            spans_by_leaf[lname].append(_TextSpanEdit(node.lineno, node.col_offset, node.end_col_offset, repr(leaf_declared_names[lname])))
                            return
                        if leaf_const_attrs and node.attr in leaf_const_attrs.get(lname, ()):
                            spans_by_leaf[lname].append(_TextSpanEdit(node.lineno, node.col_offset, node.end_col_offset, leaf_const_attrs[lname][node.attr]))
                            return
                        if base_inherited_attrs and node.attr in base_inherited_attrs and node.attr not in leaf_own_attrs.get(lname, ()):
                            base_imp_leaves.add(lname)
                            spans_by_leaf[lname].append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(lname), base_name))
                            return
                    unsafe_by_leaf.setdefault(lname, f'Attribute read `{lname}.{node.attr}` at line {node.lineno} requires a class attribute, not a factory.')
                    return
                visit_children(node, _visit)
            case ast.Name():
                if node.id not in active_names:
                    return
                if not is_load_context(node.ctx):
                    unsafe_by_leaf.setdefault(node.id, f'`{node.id}` is rebound at line {node.lineno}.')
                    return
                if annotation_depth > 0:
                    base_imp_leaves.add(node.id)
                    spans_by_leaf[node.id].append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(node.id), base_name))
                    return
                unsafe_by_leaf.setdefault(node.id, f'Bare runtime reference `{node.id}` at line {node.lineno} (outside constructor call or type annotation).')
            case _:
                visit_children(node, _visit)

    _visit(tree)
    return (unsafe_by_leaf, spans_by_leaf, base_imp_leaves)


def _base_reads_type_self_attr(node: ast.ClassDef, attr_names: frozenset[str]) -> str | None:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in attr_names:
            val = sub.value
            if isinstance(val, ast.Call) and name_id(val.func) == 'type' and len(val.args) == 1 and isinstance(val.args[0], ast.Name) and val.args[0].id == 'self':
                return sub.attr
            if isinstance(val, ast.Attribute) and val.attr == '__class__' and isinstance(val.value, ast.Name) and val.value.id == 'self':
                return sub.attr
    return None


def _class_mutates_self_or_has_init(node: ast.ClassDef) -> bool:
    for st in node.body:
        if isinstance(st, ast.FunctionDef) and st.name in ('__init__', '__new__'):
            return True
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Assign, ast.AugAssign)):
            tgts = sub.targets if isinstance(sub, ast.Assign) else (sub.target,)
            for t in tgts:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self':
                    return True
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Attribute) and isinstance(sub.target.value, ast.Name) and sub.target.value.id == 'self':
            return True
    return False


@dataclass(frozen=True, kw_only=True)
class CollapseDataclassLeavesToFactoryOperation(SubclassTargetedDynamicLoweringOperation):
    """Collapse 1+ 0/1/2-method leaf subclasses (`@dataclass` or plain) into `functools.partial` or private-`_state` factory functions on their base class (zero added classes, zero IMPL-9 field bloat)."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        NeedsInput.fail_if('.' in base.qualname, f'`{base.qualname}` is a nested class; collapse-dataclass-leaves-to-factory requires a top-level base.', NeededInput.PROOF)
        NeedsInput.fail_if(base.facts.simple_name in _DIRECT_ONLY_BLOCKED_BASE_NAMES, f'`{base.qualname}` is a framework wire/value root; not eligible for direct factory collapse.', NeededInput.PROOF)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]
        index = snapshot.overlap_class_index
        verdicts = snapshot.class_overlap_verdicts
        linearized_mro = verdicts.linearized(base.symbol)

        uses_df = False
        has_dc_in_mro = False
        has_custom_init = False
        has_mro_slots = False
        mro_nodes: list[ast.ClassDef] = []
        base_mro_member_names: set[str] = set()
        base_bare_ann_names: set[str] = set()
        for sym in linearized_mro:
            leaf_nm = sym.rsplit('.', 1)[-1]
            if leaf_nm in _BLOCKED_BASE_NAMES:
                raise NeedsInput(f'`{base.qualname}` inherits `{leaf_nm}`; not eligible for factory collapse.', NeededInput.PROOF)
            if leaf_nm in _DECLARED_FAMILY_NAMES:
                uses_df = True
                continue
            if sym in index.classes_by_symbol:
                anc_cls = OverlapClass.for_symbol(snapshot, sym)
                mro_nodes.append(anc_cls.node)
                base_mro_member_names.update(anc_cls.facts.method_names)
                anc_is_dc = _has_dataclass_decorator(anc_cls.node)
                for st in anc_cls.node.body:
                    if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                        if not anc_is_dc and st.value is None and not _annotation_is_classvar_or_initvar(st.annotation):
                            if sym == base.symbol:
                                base_bare_ann_names.add(st.target.id)
                        else:
                            base_mro_member_names.add(st.target.id)
                    elif isinstance(st, ast.Assign):
                        for t in st.targets:
                            if isinstance(t, ast.Name):
                                base_mro_member_names.add(t.id)
                if anc_is_dc:
                    has_dc_in_mro = True
                elif any(isinstance(st, ast.FunctionDef) and st.name == '__new__' for st in anc_cls.node.body):
                    raise NeedsInput(f'`{anc_cls.qualname}` defines custom `__new__`; cannot collapse leaves to factories.', NeededInput.PROOF)
                elif any(isinstance(st, ast.FunctionDef) and st.name == '__init__' for st in anc_cls.node.body):
                    has_custom_init = True
                if any(isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__slots__' for t in st.targets) for st in anc_cls.node.body):
                    has_mro_slots = True
                if _node_accesses_subclasses_dunder(anc_cls.node):
                    raise NeedsInput(f'`{anc_cls.qualname}` calls `.__subclasses__()`; collapsing leaves would break discovery.', NeededInput.PROOF)
                if any(isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__' for st in anc_cls.node.body):
                    if not _ancestor_init_subclass_is_non_enumerating(snapshot, sym, allow_cls_key_table=True):
                        raise NeedsInput(f'`{anc_cls.qualname}` defines enumerating `__init_subclass__`; cannot collapse leaves to factories.', NeededInput.PROOF)
                for rb in anc_cls.facts.declared_base_names:
                    rleaf = rb.rsplit('.', 1)[-1]
                    if rleaf in _DECLARED_FAMILY_NAMES:
                        uses_df = True
                    elif rleaf in _BLOCKED_BASE_NAMES:
                        raise NeedsInput(f'`{base.qualname}` inherits `{rleaf}`; not eligible for factory collapse.', NeededInput.PROOF)
            elif (anc_ext := verdicts.ancestor(sym)) is not None:
                base_mro_member_names.update(anc_ext.method_names)
                for rb in anc_ext.declared_base_names:
                    rleaf = rb.rsplit('.', 1)[-1]
                    if rleaf in _DECLARED_FAMILY_NAMES:
                        uses_df = True
                    elif rleaf in _BLOCKED_BASE_NAMES:
                        raise NeedsInput(f'`{base.qualname}` inherits `{rleaf}`; not eligible for factory collapse.', NeededInput.PROOF)

        if (reg_ref := _registered_family_refusal_reason(snapshot, base, allow_declared_family=True)):
            raise NeedsInput(reg_ref, NeededInput.SOURCE_CHANGE)
        if (open_ref := _open_extension_ancestor_refusal_reason(snapshot, base)):
            raise NeedsInput(open_ref, NeededInput.SOURCE_CHANGE)
        if (kw_ref := _class_keyword_refusal_reason(base.node, allow_standard_metaclass=True, allow_declared_name=uses_df)):
            raise NeedsInput(f'`{base.qualname}` {kw_ref}', NeededInput.PROOF)
        if uses_df and _class_has_dataclass_flag(base.node, 'slots'):
            raise NeedsInput(f'`{base.qualname}` is a `slots=True` `DeclaredFamily`; skip factory collapse.', NeededInput.PROOF)

        custom_init_mode = has_custom_init and not has_dc_in_mro
        if custom_init_mode and has_mro_slots:
            raise NeedsInput(f'`{base.qualname}` has `__slots__` with custom `__init__`; cannot inject variant attrs via `__dict__`.', NeededInput.PROOF)
        if custom_init_mode and any(sym not in index.classes_by_symbol and sym not in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic', 'metaclass_registry.declared_family.DeclaredFamily') for sym in linearized_mro):
            raise NeedsInput(f'`{base.qualname}` inherits external base with custom `__init__`; skip `object.__new__` factory.', NeededInput.PROOF)
        if has_custom_init and has_dc_in_mro:
            raise NeedsInput(f'`{base.qualname}` mixes `@dataclass` and custom `__init__` in MRO; cannot collapse leaves to factories.', NeededInput.PROOF)

        all_direct_syms = sorted(
            (sym for sym in index.children_by_symbol.get(base.symbol, ()) if sym != base.symbol and sym in index.classes_by_symbol),
            key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line),
        )
        leaf_objs = (
            tuple(OverlapClass.require(snapshot, tgt) for tgt in self.subclasses)
            if self.subclasses
            else tuple(OverlapClass.for_symbol(snapshot, sym) for sym in all_direct_syms)
        )
        NeedsInput.fail_if(not leaf_objs, f'`{base.qualname}` has no target leaves to collapse.', NeededInput.PROOF)
        is_full_collapse = len(leaf_objs) == len(all_direct_syms)

        base_params = _dataclass_params_for_class(snapshot, base) if has_dc_in_mro else ()
        existing_param_names = frozenset(p.name for p in base_params) | frozenset(base_bare_ann_names)
        bmro_set = frozenset(linearized_mro)
        access_index = _PrivateFieldAccessIndex.for_snapshot(snapshot)

        affix = ''
        if uses_df:
            for sym in linearized_mro:
                if sym in index.classes_by_symbol and (af_kw := _extract_affix_keyword(OverlapClass.for_symbol(snapshot, sym).node)):
                    affix = af_kw
                    break

        specs: list[_FactoryLeafSpec] = []
        attr_order: list[str] = []
        attr_types: dict[str, str] = {}
        triv_order: list[str] = []
        body_order: list[str] = []
        last_leaf_err = ''
        for leaf in leaf_objs:
            if index.descendant_symbols(leaf.symbol):
                last_leaf_err = f'Leaf `{leaf.qualname}` has subclasses.'
                continue
            if leaf.facts.is_abstract:
                last_leaf_err = f'Leaf `{leaf.qualname}` is abstract.'
                continue
            reg_l = _registered_family_refusal_reason(snapshot, leaf, allow_declared_family=True)
            open_l = _open_extension_ancestor_refusal_reason(snapshot, leaf)
            if reg_l or open_l:
                last_leaf_err = reg_l or open_l
                continue
            leaf_parsed = parsed_by_path[leaf.file_path]
            if (sr := _string_import_refusal_reason(snapshot, leaf_parsed.module_name, leaf.facts.simple_name)):
                last_leaf_err = sr
                continue
            extracted = _extract_factory_leaf_parts(leaf.node, leaf_parsed.source, base.facts.simple_name, uses_df=uses_df, allow_extra_fields=True, allow_extra_bases=True)
            if extracted is None:
                last_leaf_err = f'Leaf `{leaf.qualname}` is not a collapsible 0/1/2-method factory leaf.'
                continue
            lattrs, ltypes, ltriv, lbody, lmnodes, lfields, lis_dc = extracted
            if custom_init_mode and (lis_dc or lfields):
                last_leaf_err = f'Leaf `{leaf.qualname}` is a `@dataclass` under custom-`__init__` base `{base.qualname}`.'
                continue
            # Fold extra bases (marker / attrs-only / dc-fields / non-super behavioral mixins) only if never type-tested or capability-queried!
            extra_ok = True
            folded_attrs: dict[str, str] = {}
            folded_types: dict[str, str] = {}
            folded_fields: list[_DataclassFieldDecl] = []
            folded_mixin_methods: dict[str, tuple[str, _BodyMethodDecl]] = {}
            if len(leaf.node.bases) > 1:
                leaf_direct_base_src = {base_simple_name(b): ast.unparse(b) for b in leaf.node.bases}
                # Map every indirect extra ancestor symbol to a direct extra base expression on `leaf` that inherits it
                direct_extra_by_anc: dict[str, str] = {}
                for b_sym_d in leaf.facts.resolved_base_symbols:
                    if b_sym_d == base.symbol or b_sym_d in bmro_set:
                        continue
                    d_src = leaf_direct_base_src.get(b_sym_d.rsplit('.', 1)[-1], '')
                    if not d_src:
                        continue
                    for anc_d in verdicts.linearized(b_sym_d):
                        if anc_d not in bmro_set:
                            direct_extra_by_anc.setdefault(anc_d, d_src)
                leaf_mro = verdicts.linearized(leaf.symbol)
                extra_ancs = [s for s in leaf_mro[1:] if s not in bmro_set and s.rsplit('.', 1)[-1] not in ('object', 'ABC', 'Generic')]
                if not extra_ancs:
                    extra_ok = False
                for esym in reversed(extra_ancs):
                    if esym not in index.classes_by_symbol:
                        extra_ok = False
                        break
                    ec = OverlapClass.for_symbol(snapshot, esym)
                    enm = ec.facts.simple_name
                    if enm in _BLOCKED_BASE_NAMES or enm in _DECLARED_FAMILY_NAMES:
                        extra_ok = False
                        break
                    if any(m in ('__init__', '__new__', '__post_init__', '__call__') for m in ec.facts.method_names):
                        extra_ok = False
                        break
                    # Reject if any file calls isinstance/issubclass/members_with on extra base!
                    efiles = access_index.modules_by_mention.get(enm, ())
                    for efp in efiles:
                        em = parsed_by_path[efp]
                        if any(
                            isinstance(n, ast.Call)
                            and ((name_id(n.func) in ('isinstance', 'issubclass') and len(n.args) >= 2 and any(isinstance(x, ast.Name) and x.id == enm for x in ast.walk(n.args[1])))
                                 or (isinstance(n.func, ast.Attribute) and n.func.attr in ('members_with', 'member_named', 'has_capability') and any(isinstance(x, ast.Name) and x.id == enm for x in ast.walk(n))))
                            for n in ast.walk(em.syntax_index.module)
                        ):
                            extra_ok = False
                            break
                    if not extra_ok:
                        break
                    esrc = parsed_by_path[ec.file_path].source
                    if _has_dataclass_decorator(ec.node):
                        if custom_init_mode:
                            extra_ok = False
                            break
                        eflds, eferr = _extract_dc_fields_only(ec.node, esrc)
                        if eferr:
                            extra_ok = False
                            break
                        folded_fields.extend(eflds)
                    eext = _extract_class_body_attrs(ec.node, esrc)
                    if eext.unsupported_reason:
                        extra_ok = False
                        break
                    if eext.methods:
                        eb_ref_src = leaf_direct_base_src.get(enm, '') or direct_extra_by_anc.get(esym, '')
                        if not eb_ref_src:
                            extra_ok = False
                            break
                        esrc_lines = esrc.splitlines()
                        for em_fn in eext.methods:
                            if not isinstance(em_fn, ast.FunctionDef):
                                extra_ok = False
                                break
                            if _fn_is_abstract(em_fn):
                                if em_fn.name in ltriv or em_fn.name in lbody or em_fn.name in base_mro_member_names or em_fn.name in folded_mixin_methods:
                                    continue
                                extra_ok = False
                                break
                            if em_fn.name.startswith('__') and em_fn.name.endswith('__'):
                                if em_fn.name == '__init_subclass__' and _ancestor_init_subclass_is_non_enumerating(snapshot, esym):
                                    continue
                                extra_ok = False
                                break
                            is_cm_e = any(_decorator_leaf_name(d) == 'classmethod' for d in em_fn.decorator_list)
                            ebd = _extract_dispatchable_method_decl(em_fn, esrc, esrc_lines, allow_classmethod=True, allow_staticmethod=True, allow_super=False)
                            if ebd is None:
                                extra_ok = False
                                break
                            if is_cm_e:
                                ref_expr = f'{eb_ref_src}.{em_fn.name}.__func__'
                            elif ebd.kind == 'property':
                                ref_expr = f'{eb_ref_src}.{em_fn.name}.fget'
                            else:
                                ref_expr = f'{eb_ref_src}.{em_fn.name}'
                            folded_mixin_methods[em_fn.name] = (ref_expr, ebd)
                        if not extra_ok:
                            break
                    edc_ns = frozenset(f.name for f in folded_fields)
                    for ean in eext.attr_order:
                        if ean in edc_ns or ean == 'declared_name':
                            continue
                        if ean not in eext.attr_values:
                            if ean in base_mro_member_names or ean in lattrs:
                                continue
                            extra_ok = False
                            break
                        folded_attrs[ean] = eext.attr_values[ean]
                        if (eat := eext.attr_annotations.get(ean, '')):
                            folded_types[ean] = eat
                    if not extra_ok:
                        break
            if not extra_ok:
                last_leaf_err = f'Leaf `{leaf.qualname}` has behavioral or type-tested extra base.'
                continue
            for own_m in (*ltriv, *lbody):
                folded_mixin_methods.pop(own_m, None)
            if len(ltriv) + len(lbody) + len(folded_mixin_methods) > 10:
                last_leaf_err = f'Leaf `{leaf.qualname}` exceeds max factory methods after folding extra bases.'
                continue
            if folded_attrs:
                merged_attrs = dict(folded_attrs)
                merged_attrs.update(lattrs)
                lattrs = merged_attrs
                merged_types = dict(folded_types)
                merged_types.update(ltypes)
                ltypes = merged_types
            if folded_fields:
                seen_fn = {f.name for f in lfields}
                lfields = tuple([*(f for f in folded_fields if f.name not in seen_fn), *lfields])
            dname = _extract_declared_name(leaf.node, leaf.facts.simple_name, affix, _extract_class_body_attrs(leaf.node, leaf_parsed.source, lower_descriptor_properties=True)) if uses_df else leaf.facts.simple_name
            is_frz = _class_has_dataclass_flag(leaf.node, 'frozen') if lis_dc else True
            base_expr_src = next((ast.unparse(b) for b in leaf.node.bases if base_simple_name(b) == base.facts.simple_name), base.facts.simple_name)
            specs.append(_FactoryLeafSpec(
                cls_obj=leaf,
                module_name=leaf_parsed.module_name,
                declared_name=dname,
                base_expr_src=base_expr_src,
                class_attrs=lattrs,
                class_attr_types=ltypes,
                trivial_methods=ltriv,
                body_methods=lbody,
                method_nodes=lmnodes,
                extra_fields=lfields,
                is_dataclass=lis_dc,
                is_frozen=is_frz,
                mixin_method_refs=folded_mixin_methods,
            ))
        if not specs:
            raise NeedsInput(last_leaf_err or f'`{base.qualname}` has no eligible factory leaves.', NeededInput.PROOF)
        is_full_collapse = len(specs) == len(all_direct_syms)

        # Step 1: Per-leaf reference scan BEFORE private-field/mode analysis so 1 unsafe leaf never kills an entire family!
        specs_by_name = {sp.simple_name: sp for sp in specs}
        dropped_by_mod: dict[str, set[str]] = defaultdict(set)
        for sp in specs:
            dropped_by_mod[sp.module_name].add(sp.simple_name)
        frozen_dropped = {m: frozenset(ns) for m, ns in dropped_by_mod.items()}
        all_leaf_names = frozenset(specs_by_name)
        unsafe_leaf_reasons: dict[str, str] = {}
        raw_module_scans: list[tuple[ParsedModule, dict[str, list[_TextSpanEdit]], set[str]]] = []
        cand_ref_files = {base.file_path, *(sp.cls_obj.file_path for sp in specs)}
        for lname in all_leaf_names:
            cand_ref_files.update(access_index.modules_by_mention.get(lname, ()))
        leaf_decl_names = {sp.simple_name: sp.declared_name for sp in specs if uses_df and sp.declared_name}
        leaf_lit_attrs: dict[str, dict[str, str]] = {}
        leaf_expr_attrs: dict[str, dict[str, tuple[str, frozenset[str]]]] = {}
        leaf_own_attr_names: dict[str, frozenset[str]] = {}
        for sp in specs:
            leaf_own_attr_names[sp.simple_name] = frozenset((*sp.class_attrs, *sp.trivial_methods, *sp.body_methods, *sp.mixin_method_refs, *(f.name for f in sp.extra_fields)))
            lits: dict[str, str] = {}
            exprs: dict[str, tuple[str, frozenset[str]]] = {}
            for ak, av in sp.class_attrs.items():
                try:
                    ast.literal_eval(av)
                    lits[ak] = av
                except (ValueError, SyntaxError):
                    if '\n' not in av:
                        try:
                            av_ast = ast.parse(av, mode='eval').body
                        except SyntaxError:
                            continue
                        def _is_pure_const_expr(n: ast.expr) -> bool:
                            if isinstance(n, (ast.Constant, ast.Name)): return True
                            if isinstance(n, ast.Attribute): return _is_pure_const_expr(n.value)
                            if isinstance(n, ast.UnaryOp): return _is_pure_const_expr(n.operand)
                            if isinstance(n, ast.BinOp): return _is_pure_const_expr(n.left) and _is_pure_const_expr(n.right)
                            if isinstance(n, (ast.Tuple, ast.List, ast.Set)): return all(_is_pure_const_expr(e) for e in n.elts)
                            if isinstance(n, ast.Dict): return all((k is None or _is_pure_const_expr(k)) and _is_pure_const_expr(v) for k, v in zip(n.keys, n.values))
                            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ('frozenset', 'tuple', 'set') and not n.keywords:
                                return all(_is_pure_const_expr(a) for a in n.args)
                            return False
                        if _is_pure_const_expr(av_ast):
                            free_req = frozenset(n.id for n in ast.walk(av_ast) if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id not in _BUILTINS_OK)
                            exprs[ak] = (av, free_req)
            if lits:
                leaf_lit_attrs[sp.simple_name] = lits
            if exprs:
                leaf_expr_attrs[sp.simple_name] = exprs
        base_inherited_safe_attrs: set[str] = set()
        for anc_n in mro_nodes:
            for st in anc_n.body:
                if isinstance(st, ast.FunctionDef):
                    if any(_decorator_leaf_name(d) == 'staticmethod' for d in st.decorator_list):
                        base_inherited_safe_attrs.add(st.name)
                elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    if not (isinstance(st.value, ast.Call) and _decorator_leaf_name(st.value.func) in ('classmethod', 'property')):
                        base_inherited_safe_attrs.add(st.targets[0].id)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    base_inherited_safe_attrs.add(st.target.id)
        base_inherited_safe_attrs -= frozenset({'declared_name', '__slots__'})
        frozen_base_safe_attrs = frozenset(base_inherited_safe_attrs)
        base_ctor_classmethods = _collect_base_pure_ctor_classmethods(mro_nodes)
        base_attr_ctor_classmethods = _collect_base_attr_ctor_classmethods(mro_nodes)
        base_expr_classmethods = _collect_base_expr_classmethods(mro_nodes)
        direct_calls_by_file: dict[str, dict[str, list[ast.Call]]] = defaultdict(lambda: defaultdict(list))
        first_class_callable_leaves: set[str] = set()
        non_top_or_aliased_import_leaves: set[str] = set()
        pure_factory_call_checker = _build_pure_factory_call_checker(snapshot)
        for fp_ref in sorted(cand_ref_files):
            parsed = parsed_by_path[fp_ref]
            tree_mod = parsed.syntax_index.module
            bindings = snapshot.retained_operation_derivation(
                ('factory_module_bindings', fp_ref),
                lambda p=parsed, t=tree_mod: ((b := _bindings_for_parsed_module(p, p.module_name, p.file_path)).collect_module(t), b)[1],
            )
            top_imp_ids = frozenset(id(imp) for imp in bindings.import_nodes)
            for node_imp in ast.walk(tree_mod):
                if (imp_f := as_ast(node_imp, ast.ImportFrom)) is not None:
                    for src_mod, drop_ns in frozen_dropped.items():
                        if _import_from_matches_module(bindings, imp_f, src_mod):
                            for al in imp_f.names:
                                if al.name == '*':
                                    non_top_or_aliased_import_leaves.update(drop_ns)
                                elif al.name in drop_ns and (id(imp_f) not in top_imp_ids or al.asname is not None):
                                    non_top_or_aliased_import_leaves.add(al.name)
            active = _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=specs_by_name, dropped_by_module=frozen_dropped)
            if not active:
                continue
            excl = frozenset(id(parsed.syntax_index.classes_by_line[sp.cls_obj.node.lineno]) for sp in active.values() if sp.cls_obj.file_path == parsed.file_path and sp.cls_obj.node.lineno in parsed.syntax_index.classes_by_line)
            mod_const_attrs: dict[str, dict[str, str]] = {}
            for ln_a in active:
                m_lits = dict(leaf_lit_attrs.get(ln_a, ()))
                for ak_e, (av_e, req_e) in leaf_expr_attrs.get(ln_a, {}).items():
                    if req_e <= bindings.all_bound:
                        m_lits[ak_e] = av_e
                if m_lits:
                    mod_const_attrs[ln_a] = m_lits
            file_direct_calls: dict[str, list[ast.Call]] = defaultdict(list)
            u_map, sp_by_leaf, bimp_leaves = _scan_and_rewrite_factory_leaf_refs(
                tree_mod,
                active_names=frozenset(active),
                excluded_class_ids=excl,
                base_name=base.facts.simple_name,
                leaf_declared_names=leaf_decl_names,
                leaf_const_attrs=mod_const_attrs,
                base_inherited_attrs=frozen_base_safe_attrs,
                leaf_own_attrs=leaf_own_attr_names,
                base_ctor_classmethods=base_ctor_classmethods,
                base_attr_ctor_classmethods=base_attr_ctor_classmethods,
                base_expr_classmethods=base_expr_classmethods,
                pure_factory_call_checker=pure_factory_call_checker,
                source_lines=parsed.source.splitlines(),
                direct_calls_out=file_direct_calls,
                first_class_leaves_out=first_class_callable_leaves,
            )
            if file_direct_calls:
                direct_calls_by_file[fp_ref] = file_direct_calls
            for lname, ureason in u_map.items():
                unsafe_leaf_reasons.setdefault(lname, f'`{parsed.file_path}`: {ureason}')
            if sp_by_leaf or bimp_leaves:
                raw_module_scans.append((parsed, sp_by_leaf, bimp_leaves))

        if unsafe_leaf_reasons:
            surviving = [sp for sp in specs if sp.simple_name not in unsafe_leaf_reasons]
            if not surviving:
                first_err = next(iter(unsafe_leaf_reasons.values()))
                raise NeedsInput(first_err, NeededInput.PROOF)
            specs = surviving
            is_full_collapse = len(specs) == len(all_direct_syms)

        # Decide mode for extra fields:
        # Mode B (uniform_hoist): full collapse, >=2 leaves, base has 0 fields, all leaves declare identical non-empty field schema -> hoist onto Base & use partial().
        # Mode C (private_state): extra fields with 0 external reads stay private in `_state=(...)` via `def Leaf(...)`.
        # Mode D (public_kw_hoist): extra fields read externally (or on 0-method leaves) hoist onto Base under `_: KW_ONLY` as `fname: T | None = None` so `obj.fname` works natively!
        any_extra_fields = any(sp.extra_fields for sp in specs)
        uniform_hoist = False
        hoisted_fields: list[_DataclassFieldDecl] = []
        if any_extra_fields:
            first_schema = tuple((f.name, f.normalized_type, f.has_default, f.default_src, f.kw_only) for f in specs[0].extra_fields)
            if (
                is_full_collapse
                and len(specs) >= 2
                and not base_params
                and bool(specs[0].extra_fields)
                and all(tuple((f.name, f.normalized_type, f.has_default, f.default_src, f.kw_only) for f in sp.extra_fields) == first_schema for sp in specs[1:])
            ):
                uniform_hoist = True
                hoisted_fields.extend(specs[0].extra_fields)
                existing_param_names = existing_param_names | frozenset(f.name for f in hoisted_fields)

        pre_collapsed_syms = frozenset(sp.cls_obj.symbol for sp in specs)
        pre_surviving_desc_fields: set[str] = set()
        for dsym in index.descendant_symbols(base.symbol):
            if dsym in pre_collapsed_syms or dsym not in index.classes_by_symbol:
                continue
            try:
                dc_cls = OverlapClass.for_symbol(snapshot, dsym)
            except ValueError:
                continue
            for st_d in dc_cls.node.body:
                if isinstance(st_d, ast.AnnAssign) and isinstance(st_d.target, ast.Name):
                    pre_surviving_desc_fields.add(st_d.target.id)
                elif isinstance(st_d, ast.Assign):
                    for td_n in st_d.targets:
                        if isinstance(td_n, ast.Name):
                            pre_surviving_desc_fields.add(td_n.id)
        all_leaf_attr_method_names = frozenset(
            n for sp in specs for n in (*sp.class_attrs, *sp.trivial_methods, *sp.body_methods, *sp.mixin_method_refs)
        )

        needs_private_state = any_extra_fields and not uniform_hoist
        leaf_private_fields: dict[str, tuple[_DataclassFieldDecl, ...]] = {}
        public_hoisted_extra: dict[str, tuple[str, str]] = {}  # fname -> (raw_ann_or_empty, src_fp)
        public_hoisted_extra_order: list[str] = []
        leaf_field_defaults: dict[tuple[str, str], tuple[str, str]] = {}  # (leaf_name, field_name) -> (default_src, factory_src)
        leaf_base_overrides: dict[str, dict[str, str]] = {}
        if needs_private_state:
            kept_specs: list[_FactoryLeafSpec] = []
            last_priv_err = ''
            for sp in specs:
                if not sp.extra_fields:
                    kept_specs.append(sp)
                    continue
                lp_src = parsed_by_path[sp.cls_obj.file_path].source
                field_bad = ''
                sp_fdefs: dict[str, tuple[str, str]] = {}
                sp_priv_list: list[_DataclassFieldDecl] = []
                sp_ovr: dict[str, str] = {}
                for f in sp.extra_fields:
                    if f.name not in base_bare_ann_names and (f.name in existing_param_names or f.name in base_mro_member_names):
                        if f.name in existing_param_names:
                            if (
                                f.has_default
                                and f.default_src
                                and f.source_expr_nodes
                                and not _is_field_call_rhs(f.source_expr_nodes[0])
                                and not _is_mutable_literal_expr(f.source_expr_nodes[0])
                            ):
                                sp_ovr[f.name] = f.default_src
                                continue
                            if not f.has_default:
                                sp_ovr[f.name] = ''
                                continue
                        field_bad = f'Leaf `{sp.cls_obj.qualname}` field `{f.name}` collides with base member; skip private `_state` factory.'
                        break
                    if f.has_default and f.source_expr_nodes:
                        val_n = f.source_expr_nodes[0]
                        if _is_field_call_rhs(val_n):
                            d_src, fac_src, ok_fc = _extract_field_call_default(val_n, lp_src)
                            if not ok_fc or (fac_src and 'None' in f.normalized_type):
                                field_bad = f'Leaf `{sp.cls_obj.qualname}` field `{f.name}` uses unsupported `field(...)`; cannot use directly as function default.'
                                break
                            sp_fdefs[f.name] = (d_src, fac_src)
                        elif _is_mutable_literal_expr(val_n):
                            field_bad = f'Leaf `{sp.cls_obj.qualname}` field `{f.name}` has mutable default; cannot use directly as function default.'
                            break
                    sp_priv_list.append(f)
                if field_bad:
                    last_priv_err = field_bad
                    continue
                priv_names = frozenset(f.name for f in sp_priv_list if f.name not in base_bare_ann_names)
                callable_priv_names = frozenset(
                    f.name for f in sp_priv_list
                    if f.name in priv_names and (not f.normalized_type or any(tok in f.normalized_type for tok in ('Callable', 'object', 'Any')))
                )
                ext_err: str | None = None
                uses_replace_on_priv = bool(
                    priv_names
                    and any(
                        isinstance(sub, ast.Call)
                        and (name_id(sub.func) == 'replace' or (isinstance(sub.func, ast.Attribute) and sub.func.attr == 'replace'))
                        and any(kw.arg in priv_names for kw in sub.keywords)
                        for mnode in sp.method_nodes.values()
                        for sub in ast.walk(mnode)
                    )
                )
                needs_public_hoist = bool(sp_priv_list and not sp.trivial_methods and not sp.body_methods) or uses_replace_on_priv
                if not needs_public_hoist and priv_names:
                    ext_err = _private_field_external_read_reason(snapshot, base_simple=base.facts.simple_name, leaf_spec=sp, private_names=priv_names, callable_private_names=callable_priv_names, mro_nodes=mro_nodes, access_index=access_index, parsed_by_path=parsed_by_path)
                    if ext_err is not None:
                        needs_public_hoist = True
                if needs_public_hoist:
                    hoist_candidates = [f for f in sp_priv_list if f.name not in base_bare_ann_names]
                    if hoist_candidates:
                        can_public_hoist = (
                            not custom_init_mode
                            and all(
                                f.name not in existing_param_names
                                and f.name not in base_mro_member_names
                                and f.name not in pre_surviving_desc_fields
                                and f.name not in all_leaf_attr_method_names
                                and not f.name.startswith('_fn_')
                                and f.name not in ('_variant', '_state')
                                for f in hoist_candidates
                            )
                        )
                        if not can_public_hoist:
                            last_priv_err = ext_err or f'Field-adding leaf `{sp.cls_obj.qualname}` has 0 methods; its fields are public data and cannot be hidden in `_state`.'
                            continue
                        for hf_p in hoist_candidates:
                            if hf_p.name not in public_hoisted_extra:
                                public_hoisted_extra[hf_p.name] = (hf_p.annotation_src, sp.cls_obj.file_path)
                                public_hoisted_extra_order.append(hf_p.name)
                            else:
                                prev_ann, _ = public_hoisted_extra[hf_p.name]
                                if prev_ann != hf_p.annotation_src:
                                    public_hoisted_extra[hf_p.name] = ('object', base.file_path)
                if sp_ovr:
                    leaf_base_overrides[sp.simple_name] = sp_ovr
                    non_req_ovr = {k: v for k, v in sp_ovr.items() if v}
                    if non_req_ovr:
                        merged_ca = dict(sp.class_attrs)
                        merged_ca.update(non_req_ovr)
                        sp = _FactoryLeafSpec(
                            cls_obj=sp.cls_obj,
                            module_name=sp.module_name,
                            declared_name=sp.declared_name,
                            base_expr_src=sp.base_expr_src,
                            class_attrs=merged_ca,
                            class_attr_types=sp.class_attr_types,
                            trivial_methods=sp.trivial_methods,
                            body_methods=sp.body_methods,
                            method_nodes=sp.method_nodes,
                            extra_fields=tuple(sp_priv_list),
                            is_dataclass=sp.is_dataclass,
                            is_frozen=sp.is_frozen,
                            mixin_method_refs=sp.mixin_method_refs,
                        )
                if sp_priv_list or any(v == '' for v in sp_ovr.values()):
                    leaf_private_fields[sp.simple_name] = tuple(sp_priv_list)
                for fn_k, fd_v in sp_fdefs.items():
                    leaf_field_defaults[(sp.simple_name, fn_k)] = fd_v
                kept_specs.append(sp)
            if not kept_specs:
                raise NeedsInput(last_priv_err or f'No eligible leaves left for `{base.qualname}`.', NeededInput.SOURCE_CHANGE)
            specs = kept_specs
            is_full_collapse = len(specs) == len(all_direct_syms)
            needs_private_state = any(
                any(f.name not in base_bare_ann_names and f.name not in public_hoisted_extra for f in flds)
                for flds in leaf_private_fields.values()
            )

        # Record contract check (cached per snapshot via retained_operation_derivation; filter per-leaf BEFORE collecting attrs/methods!)
        contracts = snapshot.retained_operation_derivation(
            (RecordContractIndex, 'no_fmt'),
            lambda: RecordContractIndex.from_modules(
                ParsedModuleSet.of(snapshot.parsed_modules),
                declared_typing=snapshot.declared_receiver_typing,
                include_formatting=False,
            ),
        )
        preserve_dc_schema = False
        try:
            contracts.require_consumers_preserved(frozenset({base.symbol}), ignore_formatting=True)
        except NeedsInput:
            contracts.require_consumers_preserved(frozenset({base.symbol}), ignore_formatting=True, ignore_dataclass_schema=True)
            preserve_dc_schema = True
        rc_kept: list[_FactoryLeafSpec] = []
        last_rc_err: NeedsInput | None = None
        for sp in specs:
            try:
                contracts.require_consumers_preserved(frozenset({sp.cls_obj.symbol}), ignore_formatting=True)
                rc_kept.append(sp)
            except NeedsInput as exc:
                try:
                    contracts.require_consumers_preserved(frozenset({sp.cls_obj.symbol}), ignore_formatting=True, ignore_dataclass_schema=True)
                    preserve_dc_schema = True
                    rc_kept.append(sp)
                except NeedsInput:
                    last_rc_err = exc
        if not rc_kept:
            assert last_rc_err is not None
            raise last_rc_err
        if len(rc_kept) != len(specs):
            specs = rc_kept
            is_full_collapse = len(specs) == len(all_direct_syms)
            leaf_private_fields = {k: v for k, v in leaf_private_fields.items() if any(sp.simple_name == k for sp in specs)}
            used_pub = {f.name for flds in leaf_private_fields.values() for f in flds}
            public_hoisted_extra = {k: v for k, v in public_hoisted_extra.items() if k in used_pub}
            public_hoisted_extra_order = [k for k in public_hoisted_extra_order if k in public_hoisted_extra]
            needs_private_state = any(
                any(f.name not in base_bare_ann_names and f.name not in public_hoisted_extra for f in flds)
                for flds in leaf_private_fields.values()
            )

        # Collect attrs and methods across surviving specs.
        # For any private-field leaf, promote its trivial methods that access `self` into `body_order` so `_state` rewrite runs uniformly!
        promoted_triv_to_body: dict[tuple[str, str], _BodyMethodDecl] = {}
        for sp in specs:
            for k in sp.class_attrs:
                if k not in attr_order:
                    attr_order.append(k)
                if k not in attr_types and k in sp.class_attr_types:
                    attr_types[k] = sp.class_attr_types[k]
            sp_priv = leaf_private_fields.get(sp.simple_name, ())
            sp_src = parsed_by_path[sp.cls_obj.file_path].source
            sp_src_lines = sp_src.splitlines()
            for m, td in sp.trivial_methods.items():
                if sp_priv and td.uses_recv and m in sp.method_nodes:
                    mnode = sp.method_nodes[m]
                    bd = _extract_dispatchable_method_decl(mnode, sp_src, sp_src_lines, allow_classmethod=False, allow_staticmethod=True)
                    NeedsInput.fail_if(bd is None, f'Private-field leaf method `{sp.cls_obj.qualname}.{m}` could not be extracted for `_state` rewrite.', NeededInput.PROOF)
                    assert bd is not None
                    promoted_triv_to_body[(sp.simple_name, m)] = bd
                    if m not in body_order:
                        body_order.append(m)
                else:
                    if m not in triv_order:
                        triv_order.append(m)
            for m in sp.body_methods:
                if m not in body_order:
                    body_order.append(m)
            for m in sp.mixin_method_refs:
                if m not in body_order:
                    body_order.append(m)

        # Verify mutability consistency across base, collapsed leaves, and any remaining descendants
        base_is_dc = _has_dataclass_decorator(base.node)
        dc_specs = [sp for sp in specs if sp.is_dataclass]
        collapsed_syms = frozenset(sp.cls_obj.symbol for sp in specs)
        target_base_frozen = True
        if base_is_dc:
            base_is_frz = _class_has_dataclass_flag(base.node, 'frozen')
            target_base_frozen = base_is_frz
            if any(sp.is_frozen != base_is_frz for sp in dc_specs):
                raise NeedsInput(f'`{base.qualname}` leaves disagree with base frozen={base_is_frz} mutability.', NeededInput.PROOF)
        elif not custom_init_mode:
            rel_frozen = any(sp.is_frozen for sp in dc_specs)
            rel_mutable = any(not sp.is_frozen for sp in dc_specs)
            bare_ann_err = ''
            for rsym in (*linearized_mro[1:], *(ds for ds in index.descendant_symbols(base.symbol) if ds not in collapsed_syms)):
                if rsym not in index.classes_by_symbol:
                    continue
                try:
                    rc = OverlapClass.for_symbol(snapshot, rsym)
                except ValueError:
                    continue
                if _has_dataclass_decorator(rc.node):
                    if base_bare_ann_names and rsym not in linearized_mro:
                        rc_dc_names = {p.name for p in _dataclass_params_for_class(snapshot, rc)}
                        missing_bare = sorted(bn for bn in base_bare_ann_names if bn not in rc_dc_names)
                        if missing_bare:
                            bare_ann_err = f'Adding `@dataclass` to `{base.qualname}` would promote bare annotation(s) {missing_bare} onto surviving `@dataclass` subclass `{rc.qualname}`.'
                    if _class_has_dataclass_flag(rc.node, 'frozen'):
                        rel_frozen = True
                    else:
                        rel_mutable = True
                elif _class_mutates_self_or_has_init(rc.node):
                    rel_mutable = True
            if (rel_frozen and rel_mutable) or bare_ann_err:
                non_dc_specs = [sp for sp in specs if not sp.is_dataclass and not sp.extra_fields]
                if not has_dc_in_mro and not has_mro_slots and non_dc_specs:
                    specs = non_dc_specs
                    is_full_collapse = len(specs) == len(all_direct_syms)
                    custom_init_mode = True
                elif bare_ann_err:
                    raise NeedsInput(bare_ann_err, NeededInput.PROOF)
                else:
                    raise NeedsInput(f'`{base.qualname}` mixes frozen and mutable relatives; cannot add `@dataclass` without breaking inheritance.', NeededInput.PROOF)
            else:
                target_base_frozen = not rel_mutable

        # DeclaredFamily API check
        if uses_df:
            df_tracked = frozenset({base.facts.simple_name, *(sp.simple_name for sp in specs)})
            for sym in linearized_mro[1:]:
                if sym in index.classes_by_symbol and sym.rsplit('.', 1)[-1] not in _DECLARED_FAMILY_NAMES:
                    ac = OverlapClass.for_symbol(snapshot, sym)
                    if any(rb.rsplit('.', 1)[-1] in _DECLARED_FAMILY_NAMES for rb in ac.facts.declared_base_names):
                        df_tracked = df_tracked | {ac.facts.simple_name}
            if (df_hit := _find_declared_family_usage_hit(snapshot, df_tracked, allow_enum_compat_apis=True)) is not None:
                raise NeedsInput(f'`{df_hit[0]}:{df_hit[1]}` {df_hit[2]}; collapsing `{base.qualname}` leaves to factories would break `DeclaredFamily` discovery.', NeededInput.PROOF)
            used_df_apis = _collect_enum_compat_df_apis(snapshot, df_tracked)
            if used_df_apis - frozenset({'declared_name', 'display_label', 'compact_name', 'selection_key'}):
                raise NeedsInput(f'`{base.qualname}` uses family discovery APIs {sorted(used_df_apis)}; cannot collapse to factories.', NeededInput.PROOF)

        # Check method signatures, abstract methods, and MRO safety
        base_fn_by_name = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
        base_desc_props: dict[str, tuple[ast.stmt, TrivialReturnMethodDecl]] = {}
        anc_concrete_methods: set[str] = set()
        unimpl_abstract: set[str] = set()
        for sym in reversed(linearized_mro):
            if sym not in index.classes_by_symbol:
                continue
            ac = OverlapClass.for_symbol(snapshot, sym)
            ac_src = parsed_by_path[ac.file_path].source
            for st in ac.node.body:
                if isinstance(st, ast.FunctionDef):
                    if _fn_is_abstract(st):
                        unimpl_abstract.add(st.name)
                    else:
                        unimpl_abstract.discard(st.name)
                        if sym != base.symbol:
                            anc_concrete_methods.add(st.name)
                elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    if (dp := extract_descriptor_property_decl(st.targets[0].id, st.value, ac_src)) is not None:
                        unimpl_abstract.discard(dp.name)
                        if sym == base.symbol:
                            base_desc_props[dp.name] = (st, dp)
                        else:
                            anc_concrete_methods.add(dp.name)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    if (dp := extract_descriptor_property_decl(st.target.id, st.value, ac_src)) is not None:
                        unimpl_abstract.discard(dp.name)
                        if sym == base.symbol:
                            base_desc_props[dp.name] = (st, dp)
                        else:
                            anc_concrete_methods.add(dp.name)

        triv_only_order = [m for m in triv_order if m not in body_order]
        NeedsInput.fail_if(
            bool(
                triv_only_order
                or body_order
                or any(sp.mixin_method_refs for sp in specs)
                or needs_private_state
                or leaf_private_fields
                or public_hoisted_extra_order
            ),
            f'`{base.qualname}` leaves require behavioral `_fn_*` / `_state` / `| None` / PascalCase wrapper shims; refusing non-data factory laundering.',
            NeededInput.PROOF,
        )
        for aname in attr_order:
            if aname in base_fn_by_name or aname in anc_concrete_methods or aname in unimpl_abstract:
                raise NeedsInput(f'`{base.qualname}.{aname}` is already declared as a method/property; cannot inject a colliding dataclass field.', NeededInput.PROOF)
        if unimpl_abstract:
            raise NeedsInput(f'`{base.qualname}` has unimplemented abstract method(s) {sorted(unimpl_abstract)}; cannot instantiate via factory.', NeededInput.PROOF)

        # Distinguishability check: if any two leaves have identical kwargs (or any leaf has empty kwargs alongside another leaf or direct Base calls), add a variant/declared_name tag!
        sig_keys = [
            (
                tuple(sorted(sp.class_attrs.items())),
                tuple(f.name for f in sp.extra_fields),
            )
            for sp in specs
        ]
        has_empty_leaf = any(not sp.class_attrs and not sp.extra_fields for sp in specs)
        base_directly_called = bool(contracts.constructors_for_class(base.symbol))
        needs_variant_tag = uses_df or len(set(sig_keys)) < len(sig_keys) or (has_empty_leaf and (len(specs) > 1 or not is_full_collapse or base_directly_called))

        surviving_desc_fields: set[str] = set()
        surviving_desc_unannotated_attrs: set[str] = set()
        for dsym in index.descendant_symbols(base.symbol):
            if dsym in collapsed_syms or dsym not in index.classes_by_symbol:
                continue
            try:
                dc_cls = OverlapClass.for_symbol(snapshot, dsym)
            except ValueError:
                continue
            for st_d in dc_cls.node.body:
                if isinstance(st_d, ast.AnnAssign) and isinstance(st_d.target, ast.Name):
                    surviving_desc_fields.add(st_d.target.id)
                elif isinstance(st_d, ast.Assign):
                    for td_n in st_d.targets:
                        if isinstance(td_n, ast.Name):
                            surviving_desc_fields.add(td_n.id)
                            surviving_desc_unannotated_attrs.add(td_n.id)
        if public_hoisted_extra and (coll_pub := frozenset(public_hoisted_extra) & surviving_desc_fields):
            raise NeedsInput(f'Publicly hoisted leaf field(s) {sorted(coll_pub)} collide with surviving subclass attribute(s) of `{base.qualname}`.', NeededInput.PROOF)
        tag_field_name = '_variant'
        if needs_variant_tag and tag_field_name in attr_order:
            needs_variant_tag = False
        if needs_variant_tag and tag_field_name in surviving_desc_fields:
            tag_field_name = f'_variant_{base.facts.simple_name.lower()}'
            while tag_field_name in surviving_desc_fields or tag_field_name in existing_param_names or tag_field_name in attr_order:
                tag_field_name += '_v'
        state_field_name = '_state'
        if needs_private_state and state_field_name in surviving_desc_fields:
            state_field_name = f'_state_{base.facts.simple_name.lower()}'
            while state_field_name in surviving_desc_fields or state_field_name in existing_param_names or state_field_name in attr_order:
                state_field_name += '_s'

        setattr_attr_names: set[str] = set()
        setattr_fn_names: set[str] = set()
        if preserve_dc_schema:
            if not base_is_dc or has_mro_slots or hoisted_fields or public_hoisted_extra_order:
                raise NeedsInput(f'`{base.qualname}` is observed via `dataclasses.asdict`/`fields`; cannot add dataclass fields without altering schema.', NeededInput.SOURCE_CHANGE)
            setattr_attr_names.update(a for a in attr_order if a not in existing_param_names)
            setattr_fn_names.update(m for m in (*triv_only_order, *body_order) if f'_fn_{m}' not in existing_param_names)
        if not is_full_collapse and (shad_a := (frozenset(attr_order) - existing_param_names) & surviving_desc_unannotated_attrs):
            if has_mro_slots:
                raise NeedsInput(f'Injecting dataclass field(s) {sorted(shad_a)} onto `{base.qualname}` would shadow unannotated class attribute(s) on surviving subclass(es).', NeededInput.PROOF)
            setattr_attr_names.update(shad_a)
        if preserve_dc_schema:
            if needs_variant_tag and tag_field_name not in existing_param_names:
                setattr_attr_names.add(tag_field_name)
            if needs_private_state and state_field_name not in existing_param_names:
                setattr_attr_names.add(state_field_name)
        use_with_attrs = bool((setattr_attr_names or setattr_fn_names) and not custom_init_mode)

        # Check no ancestor/base reads `type(self).<collapsed_attr>` or has `@classmethod` reading `<collapsed_attr>`
        collapsed_names = frozenset((*attr_order, *triv_only_order, *body_order, *((tag_field_name,) if needs_variant_tag else ())))
        for sym in linearized_mro:
            if sym not in index.classes_by_symbol or sym.rsplit('.', 1)[-1] in _DECLARED_FAMILY_NAMES:
                continue
            ac = OverlapClass.for_symbol(snapshot, sym)
            if (ts_hit := _base_reads_type_self_attr(ac.node, collapsed_names)) is not None:
                raise NeedsInput(f'`{ac.qualname}` reads `type(self).{ts_hit}`; factory instances have `type(self) is {base.facts.simple_name}`.', NeededInput.PROOF)
            for st_a in ac.node.body:
                if isinstance(st_a, ast.FunctionDef) and not st_a.name.startswith('__') and any(_decorator_leaf_name(d) == 'classmethod' for d in st_a.decorator_list) and not _fn_is_abstract(st_a):
                    cp = st_a.args.args[0].arg if st_a.args.args else 'cls'
                    if any(isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == cp and sub.attr in collapsed_names for sub in ast.walk(st_a)):
                        raise NeedsInput(f'`{ac.qualname}.{st_a.name}` is a `@classmethod` reading `{cp}.<collapsed_attr>`; incompatible with factory instances.', NeededInput.PROOF)

        # Filter per-module span edits to the surviving specs
        surviving_names = frozenset(sp.simple_name for sp in specs)
        all_leaf_names = surviving_names
        per_module_spans: dict[str, tuple[ParsedModule, list[_TextSpanEdit], bool]] = {}
        for parsed, sp_by_leaf, bimp_leaves in raw_module_scans:
            kept_edits = [ed for ln_k, eds in sp_by_leaf.items() if ln_k in surviving_names for ed in eds]
            need_bimp = bool(bimp_leaves & surviving_names)
            if kept_edits or need_bimp:
                per_module_spans[parsed.file_path] = (parsed, kept_edits, need_bimp)

        # Build edits on base class
        base_start, base_end = _class_line_bounds(base.node)
        base_src_lines = base_parsed.source.splitlines()
        base_indent = ' ' * base.node.col_offset
        body_indent = base_indent + '    '
        base_is_kw = _has_kw_only_sentinel(base.node)
        needs_dataclass_imp = (not base_is_dc) and (not custom_init_mode)
        needs_kw_only_imp = False
        base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
        base_bindings.collect_module(base_parsed.syntax_index.module)
        base_extra_imports: list[str] = []
        leaf_bindings_cache: dict[str, object] = {}

        def _get_leaf_bindings(fp: str):
            lb = leaf_bindings_cache.get(fp)
            if lb is None:
                lp = parsed_by_path[fp]
                def _collect_b():
                    b = _bindings_for_parsed_module(lp, lp.module_name, fp)
                    b.collect_module(lp.syntax_index.module)
                    return b
                lb = snapshot.retained_operation_derivation(('factory_module_bindings', fp), _collect_b)
                leaf_bindings_cache[fp] = lb
            return lb

        def _safe_ann(raw_ann: str, src_fp: str) -> str:
            if not raw_ann:
                return 'object'
            try:
                ann_ast = ast.parse(raw_ann, mode='eval')
            except SyntaxError:
                return 'object'
            needed = sorted({n.id for n in ast.walk(ann_ast) if isinstance(n, ast.Name) and n.id not in _BUILTINS_OK and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name})
            if not needed:
                return raw_ann
            if src_fp == base.file_path:
                return 'object'
            lb = _get_leaf_bindings(src_fp)
            harvested: list[str] = []
            for nm in needed:
                if (imp_l := lb.import_stmt_by_name.get(nm, '')):
                    harvested.append(imp_l)
                else:
                    return 'object'
            for imp_l in harvested:
                if imp_l not in base_extra_imports:
                    base_extra_imports.append(imp_l)
            return raw_ann

        base_raw_spans: list[tuple[int, int, tuple[str, ...]]] = []
        hoisted_field_lines: list[str] = []
        for hf in hoisted_fields:
            ann_s = _safe_ann(hf.annotation_src, specs[0].cls_obj.file_path)
            if hf.has_default and hf.default_src:
                hoisted_field_lines.append(f'{body_indent}{hf.name}: {ann_s} = {hf.default_src}\n')
            else:
                hoisted_field_lines.append(f'{body_indent}{hf.name}: {ann_s}\n')

        kw_added_fields: list[str] = []
        untyped_class_attrs: list[str] = []
        if needs_variant_tag and tag_field_name not in existing_param_names:
            if tag_field_name in setattr_attr_names:
                if tag_field_name not in base_mro_member_names:
                    untyped_class_attrs.append(f"{body_indent}{tag_field_name} = ''\n")
            else:
                kw_added_fields.append(f"{body_indent}{tag_field_name}: str = ''\n")
        if needs_private_state and state_field_name not in existing_param_names:
            if state_field_name in setattr_attr_names:
                if state_field_name not in base_mro_member_names:
                    untyped_class_attrs.append(f'{body_indent}{state_field_name} = ()\n')
            else:
                kw_added_fields.append(f'{body_indent}{state_field_name}: tuple[object, ...] = ()\n')
        for pub_fn in public_hoisted_extra_order:
            if pub_fn in existing_param_names:
                continue
            raw_p_ann, p_fp = public_hoisted_extra[pub_fn]
            p_ann_s = _safe_ann(raw_p_ann, p_fp)
            if p_ann_s != 'object' and 'None' not in p_ann_s:
                p_ann_s = f'{p_ann_s} | None'
            kw_added_fields.append(f'{body_indent}{pub_fn}: {p_ann_s} = None\n')

        in_place_kw_ok = base_is_kw or (needs_dataclass_imp and not hoisted_field_lines and not base_bare_ann_names)
        base_classvar_names = frozenset(
            st.target.id
            for st in base.node.body
            if isinstance(st, ast.AnnAssign)
            and isinstance(st.target, ast.Name)
            and isinstance(st.annotation, ast.Subscript)
            and (
                (isinstance(st.annotation.value, ast.Name) and st.annotation.value.id == 'ClassVar')
                or (isinstance(st.annotation.value, ast.Attribute) and st.annotation.value.attr == 'ClassVar')
            )
        )
        for aname in attr_order:
            if aname in existing_param_names and aname not in base_classvar_names:
                continue
            if aname in setattr_attr_names:
                b_ann_s, b_def_s, _ = _base_attr_annotation_and_default(base.node, aname)
                if not b_def_s and not b_ann_s and aname not in base_mro_member_names:
                    untyped_class_attrs.append(f'{body_indent}{aname} = None\n')
                continue
            b_ann, b_def_val, b_stmt = _base_attr_annotation_and_default(base.node, aname)
            def_s = b_def_val or 'None'
            if not b_def_val:
                for sym in linearized_mro[1:]:
                    if sym in index.classes_by_symbol:
                        ac = OverlapClass.for_symbol(snapshot, sym)
                        a_ann, a_def, _ = _base_attr_annotation_and_default(ac.node, aname)
                        if a_def and (not a_def.startswith('_')) and all(n.id in _BUILTINS_OK or n.id in base_bindings.all_bound for n in ast.walk(ast.parse(a_def, mode='eval')) if isinstance(n, ast.Name)):
                            def_s = a_def
                            if not b_ann and a_ann:
                                b_ann = a_ann
                            break
            ann_raw = b_ann or attr_types.get(aname, '')
            src_fp_for_ann = base.file_path if b_ann else next((sp.cls_obj.file_path for sp in specs if aname in sp.class_attr_types), base.file_path)
            ann_s = _safe_ann(ann_raw, src_fp_for_ann)
            if def_s != 'None' or 'None' in ann_s:
                fline = f'{body_indent}{aname}: {ann_s} = {def_s}\n'
            elif is_full_collapse and all(aname in sp.class_attrs for sp in specs) and not base_directly_called:
                fline = f'{body_indent}{aname}: {ann_s}\n'
            else:
                raise NeedsInput(f'Non-uniform leaf attribute `{base.qualname}.{aname}` lacks a base default; refusing manufactured `| None = None` field.', NeededInput.PROOF)
            if b_stmt is not None:
                base_raw_spans.append((b_stmt.lineno, b_stmt.end_lineno or b_stmt.lineno, (fline,) if in_place_kw_ok else ()))
                if not in_place_kw_ok:
                    kw_added_fields.append(fline)
            else:
                kw_added_fields.append(fline)

        if needs_dataclass_imp:
            attr_set = frozenset(attr_order)
            for st_b in base.node.body:
                if (
                    isinstance(st_b, ast.AnnAssign)
                    and isinstance(st_b.target, ast.Name)
                    and st_b.value is not None
                    and st_b.target.id not in attr_set
                    and st_b.target.id not in existing_param_names
                ):
                    cv_val = ast.unparse(st_b.value)
                    base_raw_spans.append((st_b.lineno, st_b.end_lineno or st_b.lineno, (f'{body_indent}{st_b.target.id} = {cv_val}\n',)))

        added_methods: list[str] = []
        if custom_init_mode and '_make_variant' not in base_fn_by_name and '_make_variant' not in base_mro_member_names:
            added_methods.append(f'{body_indent}_make_variant = classmethod(lambda cls, _a, *a, **k: ((_o := object.__new__(cls)), _o.__dict__.update(_a), _o.__init__(*a, **k), _o)[3])\n')
        if use_with_attrs and '_with_attrs' not in base_fn_by_name and '_with_attrs' not in base_mro_member_names:
            added_methods.append(f'{body_indent}_with_attrs = classmethod(lambda cls, _a, *a, **k: ((_o := cls(*a, **k)), [object.__setattr__(_o, _k, _v) for _k, _v in _a.items()], _o)[2])\n')

        rationale = self.rationale_text(f'Collapses {len(specs)} leaf subclass(es) of `{base.qualname}` onto `{base.facts.simple_name}`.')
        edits: list[NominalSourceEdit] = []
        total_deleted_leaf_lines = 0
        total_added_leaf_lines = 0
        leaf_replaced_lines_by_file: dict[str, set[int]] = defaultdict(set)
        partial_import_files: set[str] = set()
        base_name = base.facts.simple_name
        deleted_outright_by_mod: dict[str, set[str]] = defaultdict(set)

        for sp in specs:
            fp = sp.cls_obj.file_path
            lp = parsed_by_path[fp]
            leaf_src_lines = lp.source.splitlines()
            leaf_indent = ' ' * sp.cls_obj.node.col_offset

            kw_parts: list[str] = []
            if needs_variant_tag:
                tag_val = sp.declared_name if uses_df else sp.simple_name
                kw_parts.append(f'{tag_field_name}={tag_val!r}')
            for aname in attr_order:
                if aname in sp.class_attrs:
                    kw_parts.append(f'{aname}={sp.class_attrs[aname]}')

            if use_with_attrs:
                post_kv = [p for p in kw_parts if p.split('=', 1)[0] in setattr_attr_names]
                ctor_kw_parts = [p for p in kw_parts if p.split('=', 1)[0] not in setattr_attr_names]
            else:
                post_kv = []
                ctor_kw_parts = kw_parts

            ctor_kw_names = frozenset(p.split('=', 1)[0] for p in ctor_kw_parts)
            ctor_free_names: set[str] = set()
            for part_s in ctor_kw_parts:
                rhs_s = part_s.split('=', 1)[1]
                for sub_n in ast.walk(ast.parse(rhs_s, mode='eval')):
                    if isinstance(sub_n, ast.Name) and is_load_context(sub_n.ctx) and sub_n.id not in _BUILTINS_OK:
                        ctor_free_names.add(sub_n.id)

            can_delete_outright = (
                not post_kv
                and not custom_init_mode
                and sp.simple_name not in first_class_callable_leaves
                and sp.simple_name not in non_top_or_aliased_import_leaves
            )
            if can_delete_outright:
                for cfp, calls_map in direct_calls_by_file.items():
                    c_nodes = calls_map.get(sp.simple_name, ())
                    if not c_nodes:
                        continue
                    if cfp != fp and ctor_free_names and not (ctor_free_names <= _get_leaf_bindings(cfp).all_bound):
                        can_delete_outright = False
                        break
                    c_lines = parsed_by_path[cfp].source.splitlines()
                    for cnode in c_nodes:
                        if (
                            cnode.lineno != cnode.end_lineno
                            or cnode.end_col_offset is None
                            or not (1 <= cnode.lineno <= len(c_lines))
                            or any(kw.arg is None or kw.arg in ctor_kw_names for kw in cnode.keywords)
                        ):
                            can_delete_outright = False
                            break
                        line_b = c_lines[cnode.lineno - 1].encode('utf-8')
                        if line_b[cnode.end_col_offset - 1 : cnode.end_col_offset] != b')':
                            can_delete_outright = False
                            break
                    if not can_delete_outright:
                        break

            if can_delete_outright:
                repl_lines: tuple[str, ...] = ()
                deleted_outright_by_mod[sp.module_name].add(sp.simple_name)
                for cfp, calls_map in direct_calls_by_file.items():
                    c_nodes = calls_map.get(sp.simple_name, ())
                    if not c_nodes:
                        continue
                    c_parsed = parsed_by_path[cfp]
                    c_lines = c_parsed.source.splitlines()
                    prev_p, prev_eds, _ = per_module_spans.get(cfp, (c_parsed, [], False))
                    new_eds = list(prev_eds)
                    lname_b_len = len(sp.simple_name.encode('utf-8'))
                    for cnode in c_nodes:
                        assert cnode.end_col_offset is not None
                        new_eds.append(_TextSpanEdit(cnode.func.lineno, cnode.func.col_offset, cnode.func.col_offset + lname_b_len, base_name))
                        if ctor_kw_parts:
                            close_idx = cnode.end_col_offset - 1
                            line_b = c_lines[cnode.lineno - 1].encode('utf-8')
                            if not cnode.args and not cnode.keywords:
                                ins_kw = ', '.join(ctor_kw_parts)
                            else:
                                prefix = ' ' if line_b[:close_idx].rstrip().endswith(b',') else ', '
                                ins_kw = f"{prefix}{', '.join(ctor_kw_parts)}"
                            new_eds.append(_TextSpanEdit(cnode.lineno, close_idx, close_idx, ins_kw))
                    per_module_spans[cfp] = (prev_p, new_eds, True)
            elif post_kv:
                post_dict = ', '.join(f'{k!r}: {v}' for k, v in (p.split('=', 1) for p in post_kv))
                partial_import_files.add(fp)
                ctor_tail = (', ' + ', '.join(ctor_kw_parts)) if ctor_kw_parts else ''
                repl_lines = (f'{leaf_indent}{sp.simple_name} = partial({sp.base_expr_src}._with_attrs, {{{post_dict}}}{ctor_tail})\n',)
            elif ctor_kw_parts:
                partial_import_files.add(fp)
                if custom_init_mode:
                    dict_items = ', '.join(f'{k!r}: {v}' for k, v in (p.split('=', 1) for p in ctor_kw_parts))
                    repl_lines = (f'{leaf_indent}{sp.simple_name} = partial({sp.base_expr_src}._make_variant, {{{dict_items}}})\n',)
                else:
                    repl_lines = (f"{leaf_indent}{sp.simple_name} = partial({sp.base_expr_src}, {', '.join(ctor_kw_parts)})\n",)
            else:
                raise NeedsInput(f'`{sp.cls_obj.qualname}` has 0 bound factory kwargs and first-class/multi-line references; refusing `{sp.simple_name} = {sp.base_expr_src}` alias.', NeededInput.PROOF)

            s_ln, raw_e = _class_line_bounds(sp.cls_obj.node)
            e_ln = _class_deletion_end_line(leaf_src_lines, s_ln, raw_e)
            total_deleted_leaf_lines += e_ln - s_ln + 1
            total_added_leaf_lines += len(repl_lines)
            leaf_replaced_lines_by_file[fp].update(range(s_ln, e_ln + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=fp, start_line=s_ln, end_line=e_ln, replacement_lines=repl_lines, rationale=rationale))

        # Assemble added fields on base
        anc_body_names = frozenset(
            name
            for anc_n in mro_nodes[1:]
            for st_an in anc_n.body
            for name in (
                (st_an.target.id,) if isinstance(st_an, ast.AnnAssign) and isinstance(st_an.target, ast.Name) else
                tuple(t.id for t in st_an.targets if isinstance(t, ast.Name)) if isinstance(st_an, ast.Assign) else ()
            )
        )
        has_surviving_req_dc_sub = False
        if not is_full_collapse:
            for dsym in index.descendant_symbols(base.symbol):
                if dsym in collapsed_syms or dsym not in index.classes_by_symbol:
                    continue
                for anc_ds in verdicts.linearized(dsym):
                    if anc_ds in bmro_set or anc_ds not in index.classes_by_symbol:
                        continue
                    try:
                        dc_sub = OverlapClass.for_symbol(snapshot, anc_ds)
                    except ValueError:
                        continue
                    if _has_dataclass_decorator(dc_sub.node) and not _class_has_dataclass_flag(dc_sub.node, 'kw_only'):
                        sub_kw = False
                        for st_s in dc_sub.node.body:
                            if isinstance(st_s, ast.AnnAssign) and isinstance(st_s.target, ast.Name):
                                if _normalize_type_expr(st_s.annotation).strip('\'"').rsplit('.', 1)[-1] == 'KW_ONLY':
                                    sub_kw = True
                                    continue
                                if sub_kw or _annotation_is_classvar_or_initvar(st_s.annotation):
                                    continue
                                if st_s.value is None:
                                    has_surviving_req_dc_sub = True
                                    break
                                has_d, f_kw, is_in = _dataclass_rhs_flags(st_s.value, False)
                                if is_in and not has_d and not f_kw:
                                    has_surviving_req_dc_sub = True
                                    break
                    if has_surviving_req_dc_sub:
                        break
                if has_surviving_req_dc_sub:
                    break
        kw_collides_anc = bool((anc_body_names | existing_param_names) & frozenset((*attr_order, *public_hoisted_extra_order, *(f'_fn_{m}' for m in (*triv_only_order, *body_order)), *((tag_field_name,) if needs_variant_tag else ()), *((state_field_name,) if needs_private_state else ()))))
        needs_kw_sentinel = True
        base_is_already_kw_only = _has_kw_only_sentinel(base.node) or _class_has_dataclass_flag(base.node, 'kw_only')
        added_fields: list[str] = [*hoisted_field_lines]
        if kw_added_fields:
            if base_is_dc and not base_is_already_kw_only and needs_kw_sentinel:
                added_fields.append(f'{body_indent}_: KW_ONLY\n')
                needs_kw_only_imp = True
            added_fields.extend(kw_added_fields)
        if untyped_class_attrs:
            added_fields.extend(untyped_class_attrs)

        if added_fields:
            for st_sl in base.node.body:
                if isinstance(st_sl, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__slots__' for t in st_sl.targets):
                    if isinstance(st_sl.value, (ast.Tuple, ast.List)) and not st_sl.value.elts:
                        base_raw_spans.append((st_sl.lineno, st_sl.end_lineno or st_sl.lineno, ()))
                    else:
                        raise NeedsInput(f'`{base.qualname}` declares non-empty `__slots__`; cannot inject new dataclass fields.', NeededInput.PROOF)

        if needs_dataclass_imp and 'dataclass' not in base_bindings.all_bound:
            base_extra_imports.append('from dataclasses import dataclass')
        if needs_kw_only_imp and 'KW_ONLY' not in base_bindings.all_bound:
            base_extra_imports.append('from dataclasses import KW_ONLY')
        if base.file_path in partial_import_files and 'partial' not in base_bindings.all_bound:
            base_extra_imports.append('from functools import partial')
        base_extra_imports = _coalesce_from_imports(base_extra_imports)

        extra_leaf_partial_imps = 0
        for pfp in sorted(partial_import_files):
            if pfp == base.file_path:
                continue
            lb = _get_leaf_bindings(pfp)
            if 'partial' not in lb.all_bound:
                extra_leaf_partial_imps += _count_unmerged_import_lines(parsed_by_path[pfp].source, lb.import_nodes, ('from functools import partial',), frozenset(leaf_replaced_lines_by_file.get(pfp, ())))

        # Strict net-LOC compression gate: zero bloat! Credit deleted base lines in base_raw_spans + stub removal!
        only_stub = len(base.node.body) == 1 and (isinstance(base.node.body[0], ast.Pass) or (isinstance(base.node.body[0], ast.Expr) and isinstance(base.node.body[0].value, ast.Constant) and base.node.body[0].value.value is Ellipsis))
        base_raw_delta = sum(len(ls) - (e - s + 1) for s, e, ls in base_raw_spans) - (1 if only_stub and (added_fields or added_methods) else 0)
        base_unmerged_imps = _count_unmerged_import_lines(base_parsed.source, base_bindings.import_nodes, base_extra_imports, frozenset(leaf_replaced_lines_by_file.get(base.file_path, ())))
        base_added_lines_count = (1 if needs_dataclass_imp else 0) + len(added_fields) + len(added_methods) + base_unmerged_imps + extra_leaf_partial_imps + base_raw_delta
        net_est = base_added_lines_count + total_added_leaf_lines - total_deleted_leaf_lines
        max_allowed_net = 2 if len(specs) >= 2 else 0
        if net_est > max_allowed_net:
            raise NeedsInput(f'collapsing {len(specs)} leaf(ves) of `{base.qualname}` to factories is non-compressing ({net_est:+d} net LOC); skip.', NeededInput.PROOF)

        dc_dec_line = f'{base_indent}@dataclass(frozen=True, kw_only=True)\n' if target_base_frozen else f'{base_indent}@dataclass(kw_only=True)\n'
        if hoisted_field_lines or (needs_dataclass_imp and base_bare_ann_names):
            dc_dec_line = f'{base_indent}@dataclass(frozen=True)\n' if target_base_frozen else f'{base_indent}@dataclass\n'
            if kw_added_fields and not base_is_already_kw_only and needs_kw_sentinel and not needs_kw_only_imp:
                added_fields.insert(len(hoisted_field_lines), f'{body_indent}_: KW_ONLY\n')
                needs_kw_only_imp = True
                if 'KW_ONLY' not in base_bindings.all_bound:
                    base_extra_imports = _coalesce_from_imports([*base_extra_imports, 'from dataclasses import KW_ONLY'])

        is_single_line_base = bool(base.node.body) and base.node.body[0].lineno == base.node.lineno
        if is_single_line_base and (added_fields or added_methods or base_raw_spans or needs_dataclass_imp):
            st0 = base.node.body[0]
            cls_line = base_src_lines[base.node.lineno - 1]
            hdr_only = cls_line[:st0.col_offset].rstrip() + '\n'
            prefix_lines = (dc_dec_line,) if needs_dataclass_imp else ()
            dec_lines = tuple(f'{l}\n' for l in base_src_lines[base_start - 1 : base.node.lineno - 1]) if base_start < base.node.lineno else ()
            if only_stub:
                body_kept: tuple[str, ...] = ()
            else:
                has_inline_repl = any(s <= base.node.lineno <= e for s, e, _ in base_raw_spans)
                replaced_inline = tuple(line for s, e, ls in base_raw_spans if s <= base.node.lineno <= e for line in ls)
                body_kept = replaced_inline if has_inline_repl else ((f'{body_indent}{cls_line[st0.col_offset:].strip()}\n',) if cls_line[st0.col_offset:].strip() else ())
            base_raw_spans = [(s, e, ls) for s, e, ls in base_raw_spans if not (base_start <= s <= base_end)]
            base_raw_spans.append((base_start, base_end, (*prefix_lines, *dec_lines, hdr_only, *body_kept, *added_fields, *added_methods)))
        else:
            if needs_dataclass_imp:
                base_raw_spans.append((base_start, base_start, (dc_dec_line, f'{base_src_lines[base_start - 1]}\n')))
            if added_fields or added_methods:
                if only_stub:
                    st0 = base.node.body[0]
                    base_raw_spans.append((st0.lineno, st0.end_lineno or st0.lineno, (*added_fields, *added_methods)))
                else:
                    if added_fields:
                        field_anchor = next((st for st in reversed(base.node.body) if isinstance(st, (ast.AnnAssign, ast.Assign))), None)
                        ins_ln = (field_anchor.end_lineno or field_anchor.lineno) if field_anchor is not None else (base.node.body[0].end_lineno or base.node.body[0].lineno)
                        if (midx := next((i for i, (s, e, _l) in enumerate(base_raw_spans) if s <= ins_ln <= e), None)) is not None:
                            s, e, prior = base_raw_spans[midx]
                            base_raw_spans[midx] = (s, e, (*prior, *added_fields))
                        else:
                            base_raw_spans.append((ins_ln, ins_ln, (f'{base_src_lines[ins_ln - 1]}\n', *added_fields)))
                    if added_methods:
                        end_ln = base.node.end_lineno or base.node.lineno
                        if (midx := next((i for i, (s, e, _l) in enumerate(base_raw_spans) if s <= end_ln <= e), None)) is not None:
                            s, e, prior = base_raw_spans[midx]
                            base_raw_spans[midx] = (s, e, (*prior, *added_methods))
                        else:
                            base_raw_spans.append((end_ln, end_ln, (f'{base_src_lines[end_ln - 1]}\n', *added_methods)))

        for s, e, ls in base_raw_spans:
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s, end_line=e, replacement_lines=ls, rationale=rationale))
        if base_extra_imports:
            edits.extend(_merge_or_append_import_lines_edits(base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(leaf_replaced_lines_by_file.get(base.file_path, ())), rationale))

        frozen_deleted_outright = {m: frozenset(ns) for m, ns in deleted_outright_by_mod.items()}
        all_deleted_outright = frozenset(n for ns in deleted_outright_by_mod.values() for n in ns)
        need_base_import_files: set[str] = set()
        for fp, (parsed, sp_edits, need_bimp) in per_module_spans.items():
            edits.extend(_coalesce_line_span_edits(fp, parsed.source, sp_edits, frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))
            if need_bimp and fp != base.file_path:
                need_base_import_files.add(fp)

        extra_imports_by_file: dict[str, list[str]] = defaultdict(list)
        for pfp in sorted(partial_import_files):
            if pfp == base.file_path:
                continue
            lb = _get_leaf_bindings(pfp)
            if 'partial' not in lb.all_bound:
                extra_imports_by_file[pfp].append('from functools import partial')

        if all_deleted_outright:
            import_touch_files = sorted(cand_ref_files | set(extra_imports_by_file) | need_base_import_files)
            for fp in import_touch_files:
                lp = parsed_by_path[fp]
                lb = _get_leaf_bindings(fp)
                edits.extend(_prune_all_exports_edits(fp, lp.syntax_index.module, all_deleted_outright, rationale))
                if fp == base.file_path:
                    continue
                edits.extend(
                    _prune_dropped_imports_and_add_canonical(
                        file_path=fp,
                        source=lp.source,
                        tree_mod=lp.syntax_index.module,
                        bindings=lb,
                        dropped_by_module=frozen_deleted_outright,
                        canonical_file_path=base.file_path,
                        canonical_module=base_parsed.module_name,
                        canonical_name=base_name,
                        needs_canonical_import=fp in need_base_import_files,
                        extra_import_lines=tuple(dict.fromkeys(extra_imports_by_file.get(fp, ()))),
                        rationale=rationale,
                    )
                )
        else:
            for fp in sorted(need_base_import_files):
                b = _get_leaf_bindings(fp)
                if base_name not in b.all_bound:
                    extra_imports_by_file[fp].append(f'from {base_parsed.module_name} import {base_name}')
            for fp, imps in extra_imports_by_file.items():
                lp = parsed_by_path[fp]
                lb = _get_leaf_bindings(fp)
                edits.extend(_merge_or_append_import_lines_edits(fp, lp.source, lp.syntax_index.module, lb.import_nodes, tuple(dict.fromkeys(imps)), frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))

        return tuple(edits)


def collapse_dataclass_leaves_to_factory_operation(
    file_path: str,
    base_class: str,
    *,
    subclasses: Sequence[tuple[str, str]] = (),
    rationale: str = '',
) -> CollapseDataclassLeavesToFactoryOperation:
    return CollapseDataclassLeavesToFactoryOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=base_class),
        subclasses=tuple(SourceRewriteTarget(file_path=p, qualname=q) for p, q in subclasses),
        rationale=rationale,
    )


__all__ = [
    'CollapseDataclassLeavesToFactoryOperation',
    'collapse_dataclass_leaves_to_factory_operation',
    'is_dataclass_factory_leaf_ast_compatible',
]
