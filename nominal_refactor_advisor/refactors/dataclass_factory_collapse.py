"""Collapse 0/1/2-method leaf subclasses (`@dataclass` or plain) into `functools.partial` or private-`_state` closure factories on their base class (zero new classes added, zero caller constructor rewrites, zero IMPL-9 field bloat on `Base`)."""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, end_line_numbers, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact, ParsedModuleSet
from nominal_refactor_advisor.codemod_call_binding import _ModuleImportAndMentionFact
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import SubclassTargetedDynamicLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.classitis_codemods import (
    _BodyMethodDecl,
    _DataclassFieldDecl,
    _class_has_dataclass_flag,
    _extract_dedented_body_lines,
    _extract_dispatchable_method_decl,
    _fn_is_abstract,
    rewrite_method_body_spans,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _ancestor_init_subclass_is_non_enumerating,
    _append_import_lines_edit,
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
    merge_base_method_signature,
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
    _node_accesses_subclasses_dunder,
    _normalize_type_expr,
    _source_segment_single_line,
)
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from nominal_refactor_advisor.semantic_match import base_simple_name, is_load_context, name_id

_MAX_FACTORY_METHODS = 6
_BLOCKED_BASE_NAMES: frozenset[str] = frozenset({
    'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum',
    'Exception', 'BaseException', 'Protocol', 'NamedTuple', 'TypedDict',
    'AutoRegisterMeta', 'FieldCodec',
    'WireRecord', 'CoercedWireRecord', 'NullDefaultingWireRecord',
    'CodemodPayloadRecord', 'DataclassPayloadProjection', 'DataclassJsonReport', 'DataclassJsonRow',
})
_DIRECT_ONLY_BLOCKED_BASE_NAMES: frozenset[str] = frozenset({
    'WireValue', 'ValueFamily',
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
    post_init_node: ast.FunctionDef | None = None
    attached_classmethods: Mapping[str, _BodyMethodDecl] = ()  # type: ignore[assignment]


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
) -> tuple[dict[str, str], dict[str, str], dict[str, TrivialReturnMethodDecl], dict[str, _BodyMethodDecl], dict[str, ast.FunctionDef], tuple[_DataclassFieldDecl, ...], bool, ast.FunctionDef | None] | None:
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
    post_init_node: ast.FunctionDef | None = None
    for mnode in ext.methods:
        if not isinstance(mnode, ast.FunctionDef):
            return None
        if mnode.name == '__post_init__' and is_dc:
            args_pi = mnode.args
            if len(args_pi.args) != 1 or args_pi.posonlyargs or args_pi.kwonlyargs or args_pi.vararg or args_pi.kwarg or mnode.decorator_list:
                return None
            pi_body = mnode.body[1:] if len(mnode.body) >= 2 and isinstance(mnode.body[0], ast.Expr) and isinstance(mnode.body[0].value, ast.Constant) and isinstance(mnode.body[0].value.value, str) else mnode.body
            if not (1 <= len(pi_body) <= 15):
                return None
            if any(
                (isinstance(sub, ast.Call) and name_id(sub.func) == 'super')
                or (isinstance(sub, ast.Attribute) and sub.attr in ('__name__', '__qualname__'))
                or isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.Return))
                for st_pi in pi_body for sub in ast.walk(st_pi)
            ):
                return None
            post_init_node = mnode
            continue
        if mnode.name.startswith('__') and mnode.name.endswith('__') and mnode.name != '__call__':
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
    if len(triv_methods) + len(body_methods) > _MAX_FACTORY_METHODS:
        return None
    return (class_attrs, class_attr_types, triv_methods, body_methods, method_nodes, fields, is_dc, post_init_node)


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


def _base_dc_param_specs(snapshot: CodemodSourceSnapshot, base: OverlapClass, parsed_by_path: Mapping[str, ParsedModule], linearized_mro: Sequence[str]) -> tuple[tuple[str, str, bool, bool, ast.expr | None], ...]:
    """Return `(name, default_src, has_default, kw_only, default_node)` for all dataclass fields on `base`'s MRO."""
    index = snapshot.overlap_class_index
    ordered: dict[str, tuple[str, str, bool, bool, ast.expr | None]] = {}
    for sym in reversed(linearized_mro):
        if (facts := index.classes_by_symbol.get(sym)) is None or not facts.dataclass_declaration.generates_construction:
            continue
        anc_cls = OverlapClass.for_symbol(snapshot, sym)
        anc_src = parsed_by_path[anc_cls.file_path].source
        cls_kw_only = _dataclass_field_is_kw_only(anc_cls.node)
        seen_kw_only = False
        for stmt in anc_cls.node.body:
            if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                continue
            if _normalize_type_expr(stmt.annotation).strip('\'"').rsplit('.', 1)[-1] == 'KW_ONLY':
                seen_kw_only = True
                continue
            if _annotation_is_classvar_or_initvar(stmt.annotation):
                continue
            fname = stmt.target.id
            dkw = cls_kw_only or seen_kw_only
            if stmt.value is not None:
                has_def, fkw, is_init = _dataclass_rhs_flags(stmt.value, dkw)
                if not is_init:
                    ordered.pop(fname, None)
                    continue
                def_s = _source_segment_single_line(anc_src, stmt.value)
                ordered[fname] = (fname, def_s, has_def, fkw, stmt.value)
            else:
                ordered[fname] = (fname, '', False, dkw, None)
    return tuple(ordered.values())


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


def _inspect_existing_fn_dispatch(bfn: ast.FunctionDef | None, mname: str) -> tuple[bool, bool] | None:
    """If `bfn` already dispatches via `self._fn_{mname}`, return `(is_called, passes_recv)`."""
    if bfn is None or not bfn.args.args:
        return None
    recv = bfn.args.args[0].arg
    slot = f'_fn_{mname}'
    found_attr = False
    is_called = False
    passes_recv = False
    for sub in ast.walk(bfn):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == slot and isinstance(sub.func.value, ast.Name) and sub.func.value.id == recv:
            found_attr = True
            is_called = True
            if sub.args and isinstance(sub.args[0], ast.Name) and sub.args[0].id == recv:
                passes_recv = True
        elif isinstance(sub, ast.Attribute) and sub.attr == slot and isinstance(sub.value, ast.Name) and sub.value.id == recv:
            found_attr = True
    return (is_called, passes_recv) if found_attr else None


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
    leaf_attached_cms: Mapping[str, frozenset[str]] = (),  # type: ignore[assignment]
    base_attachable_cms: Mapping[str, frozenset[str]] = (),  # type: ignore[assignment]
    used_base_cms_out: dict[str, set[str]] | None = None,
) -> tuple[dict[str, str], dict[str, list[_TextSpanEdit]], set[str]]:
    """Scan a module for references to collapsed factory leaves, tracking unsafe reasons and edits PER LEAF.
    - `Leaf(...)` constructor calls stay UNCHANGED (`Leaf = partial(Base, ...)` or `def Leaf(...): return Base(...)`).
    - Type annotations (`x: Leaf`, `-> Leaf`, `Sequence[Leaf]`) rewrite `Leaf` -> `Base`.
    - `isinstance`/`issubclass`/`match Leaf(...)`/`Leaf.<attr>`/bare runtime value escapes record unsafe reason for that specific leaf only.
    """
    unsafe_by_leaf: dict[str, str] = {}
    spans_by_leaf: dict[str, list[_TextSpanEdit]] = defaultdict(list)
    base_imp_leaves: set[str] = set()
    annotation_depth = 0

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
                        continue
                    if (
                        pure_factory_call_checker is not None
                        and isinstance(st_c, ast.AnnAssign)
                        and isinstance(st_c.target, ast.Name)
                        and isinstance(st_c.value, ast.Name)
                        and st_c.value.id in active_names
                        and pure_factory_call_checker('__attr__', None, st_c.target.id)
                    ):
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
                    if not (isinstance(node.func.body, ast.Name) and node.func.body.id in active_names):
                        _visit(node.func.body)
                    if not (isinstance(node.func.orelse, ast.Name) and node.func.orelse.id in active_names):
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
                    if not (isinstance(node.args[0], ast.Name) and node.args[0].id in active_names):
                        _visit(node.args[0])
                    for idx_p, a in enumerate(node.args[1:]):
                        if fn_name == 'partial' and pure_factory_call_checker is not None and p_target and isinstance(a, ast.Name) and a.id in active_names and pure_factory_call_checker(p_target, idx_p, None):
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
                            continue
                        _visit(kw.value)
                    return
                callee_lookup = fn_name or (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                if pure_factory_call_checker is not None and callee_lookup is not None:
                    _visit(node.func)
                    for idx_a, a in enumerate(node.args):
                        if isinstance(a, ast.Name) and a.id in active_names and pure_factory_call_checker(callee_lookup, idx_a, None):
                            continue
                        _visit(a)
                    for kw in node.keywords:
                        if kw.arg is not None and isinstance(kw.value, ast.Name) and kw.value.id in active_names and pure_factory_call_checker(callee_lookup, None, kw.arg):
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
                        if leaf_attached_cms and node.attr in leaf_attached_cms.get(lname, ()):
                            return
                        if base_attachable_cms and node.attr in base_attachable_cms and node.attr not in leaf_own_attrs.get(lname, ()):
                            if used_base_cms_out is not None:
                                used_base_cms_out[lname].add(node.attr)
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
                    if not _ancestor_init_subclass_is_non_enumerating(snapshot, sym, allow_cls_key_table=False):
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
        base_param_specs = _base_dc_param_specs(snapshot, base, parsed_by_path, linearized_mro) if has_dc_in_mro else ()
        if not has_dc_in_mro and base_bare_ann_names:
            base_bare_specs = []
            for st in base.node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id in base_bare_ann_names:
                    base_bare_specs.append((st.target.id, '', False, False, None))
            base_param_specs = tuple(base_bare_specs)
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
            lattrs, ltypes, ltriv, lbody, lmnodes, lfields, lis_dc, lpost_init = extracted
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
                        if not eb_ref_src or len(eext.methods) > 8:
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
            # Move leaf-only @classmethod alternate constructors (absent from base MRO, no super()) out of Base dispatch into `setattr(Leaf, cm, partial(...))`
            attached_cms: dict[str, _BodyMethodDecl] = {}
            lsrc_lines_cm = leaf_parsed.source.splitlines()
            for cm_cand in list((*ltriv, *lbody)):
                if cm_cand in base_mro_member_names:
                    continue
                mnd_c = lmnodes.get(cm_cand)
                if mnd_c is None or not any(_decorator_leaf_name(d) == 'classmethod' for d in mnd_c.decorator_list):
                    continue
                if any(
                    (isinstance(sub_c, ast.Call) and name_id(sub_c.func) == 'super')
                    or (isinstance(sub_c, ast.Attribute) and sub_c.attr in ('__subclasses__', '__mro__', '__name__', '__qualname__'))
                    or (isinstance(sub_c, ast.Call) and name_id(sub_c.func) in ('isinstance', 'issubclass', 'fields', 'asdict', 'astuple'))
                    for sub_c in ast.walk(mnd_c)
                ):
                    continue
                bd_cm = lbody.get(cm_cand) or _extract_dispatchable_method_decl(mnd_c, leaf_parsed.source, lsrc_lines_cm, allow_classmethod=True, allow_staticmethod=False, allow_super=False)
                if bd_cm is not None and not bd_cm.super_attrs:
                    attached_cms[cm_cand] = bd_cm
                    ltriv.pop(cm_cand, None)
                    lbody.pop(cm_cand, None)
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
                post_init_node=lpost_init,
                attached_classmethods=attached_cms,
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
        base_attachable_cms: dict[str, frozenset[str]] = {}
        for anc_n in mro_nodes:
            for st_cm in anc_n.body:
                if not isinstance(st_cm, ast.FunctionDef) or st_cm.name.startswith('__') or st_cm.name in base_attachable_cms:
                    continue
                if not any(_decorator_leaf_name(d) == 'classmethod' for d in st_cm.decorator_list) or _fn_is_abstract(st_cm) or not st_cm.args.args:
                    continue
                cp_a = st_cm.args.args[0].arg
                bad_cm = False
                read_attrs_cm: set[str] = set()
                for sub_a in ast.walk(st_cm):
                    if isinstance(sub_a, ast.Call) and name_id(sub_a.func) == 'super':
                        bad_cm = True
                        break
                    if isinstance(sub_a, ast.Attribute) and isinstance(sub_a.value, ast.Name) and sub_a.value.id == cp_a:
                        if sub_a.attr in ('__subclasses__', '__mro__', '__bases__', '__name__', '__qualname__', '__dict__', '__dataclass_fields__'):
                            bad_cm = True
                            break
                        read_attrs_cm.add(sub_a.attr)
                    elif isinstance(sub_a, ast.Call) and name_id(sub_a.func) in ('isinstance', 'issubclass', 'fields', 'asdict', 'astuple', 'vars') and any(isinstance(x, ast.Name) and x.id == cp_a for x in ast.walk(sub_a)):
                        bad_cm = True
                        break
                    elif isinstance(sub_a, ast.Call) and isinstance(sub_a.func, ast.Attribute) and (name_id(sub_a.func.value) or '') in ('FieldCodec', 'Codec', 'dataclasses') and any(isinstance(x, ast.Name) and x.id == cp_a for x in ast.walk(sub_a)):
                        bad_cm = True
                        break
                if not bad_cm:
                    base_attachable_cms[st_cm.name] = frozenset(read_attrs_cm)
        leaf_attached_cms_map = {sp.simple_name: frozenset(sp.attached_classmethods) for sp in specs if sp.attached_classmethods}
        used_base_cms: dict[str, set[str]] = defaultdict(set)
        pure_factory_call_checker = _build_pure_factory_call_checker(snapshot)
        for fp_ref in sorted(cand_ref_files):
            parsed = parsed_by_path[fp_ref]
            tree_mod = parsed.syntax_index.module
            bindings = snapshot.retained_operation_derivation(
                ('factory_module_bindings', fp_ref),
                lambda p=parsed, t=tree_mod: ((b := _bindings_for_parsed_module(p, p.module_name, p.file_path)).collect_module(t), b)[1],
            )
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
            u_map, sp_by_leaf, bimp_leaves = _scan_and_rewrite_factory_leaf_refs(tree_mod, active_names=frozenset(active), excluded_class_ids=excl, base_name=base.facts.simple_name, leaf_declared_names=leaf_decl_names, leaf_const_attrs=mod_const_attrs, base_inherited_attrs=frozen_base_safe_attrs, leaf_own_attrs=leaf_own_attr_names, base_ctor_classmethods=base_ctor_classmethods, base_attr_ctor_classmethods=base_attr_ctor_classmethods, base_expr_classmethods=base_expr_classmethods, pure_factory_call_checker=pure_factory_call_checker, source_lines=parsed.source.splitlines(), leaf_attached_cms=leaf_attached_cms_map, base_attachable_cms=base_attachable_cms, used_base_cms_out=used_base_cms)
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
                            post_init_node=sp.post_init_node,
                            attached_classmethods=sp.attached_classmethods,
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
                declared_typing=DeclaredReceiverTyping.from_projections(snapshot.overlap_class_projections, snapshot.overlap_class_index),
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
        for aname in attr_order:
            if aname in base_fn_by_name or aname in anc_concrete_methods or aname in unimpl_abstract:
                raise NeedsInput(f'`{base.qualname}.{aname}` is already declared as a method/property; cannot inject a colliding dataclass field.', NeededInput.PROOF)
        reused_fn_methods: dict[str, tuple[bool, bool]] = {}
        for mname in (*triv_only_order, *body_order):
            if f'_fn_{mname}' in existing_param_names:
                mro_fn = base_fn_by_name.get(mname) or next(
                    (st_m for anc_n in mro_nodes[1:] for st_m in anc_n.body if isinstance(st_m, ast.FunctionDef) and st_m.name == mname),
                    None,
                )
                existing_disp = _inspect_existing_fn_dispatch(mro_fn, mname)
                if existing_disp is None or (mname in body_order and not existing_disp[0]):
                    raise NeedsInput(f'`{base.qualname}` already declares `_fn_{mname}` from an earlier collapse; skip re-dispatching `{mname}`.', NeededInput.PROOF)
                if mname in body_order and not existing_disp[1]:
                    uses_self_f = False
                    for sp_chk in specs:
                        bd_chk = sp_chk.body_methods.get(mname) or promoted_triv_to_body.get((sp_chk.simple_name, mname))
                        if bd_chk is not None and bd_chk.kind != 'staticmethod' and bd_chk.recv_name:
                            if any(isinstance(sub_r, ast.Name) and sub_r.id == bd_chk.recv_name for bn_r in bd_chk.body_nodes for sub_r in ast.walk(bn_r)):
                                uses_self_f = True
                                break
                        elif mname in sp_chk.mixin_method_refs:
                            uses_self_f = True
                            break
                        elif mname in sp_chk.trivial_methods and sp_chk.trivial_methods[mname].uses_recv:
                            uses_self_f = True
                            break
                    if uses_self_f:
                        raise NeedsInput(f'`{base.qualname}` already declares `_fn_{mname}` from an earlier collapse; skip re-dispatching `{mname}`.', NeededInput.PROOF)
                reused_fn_methods[mname] = existing_disp
        # Refuse demoting an existing base/ancestor @classmethod unless full collapse and no direct Base.<cm> calls
        cm_dispatched = [
            m for m in (*triv_only_order, *body_order)
            if (bfn_c := base_fn_by_name.get(m)) is not None and any(_decorator_leaf_name(d) == 'classmethod' for d in bfn_c.decorator_list)
        ]
        if cm_dispatched:
            if not is_full_collapse:
                raise NeedsInput(f'`{base.qualname}.{cm_dispatched[0]}` is a `@classmethod` with surviving subclasses; cannot convert to instance dispatch.', NeededInput.PROOF)
            cm_set = frozenset(cm_dispatched)
            for fp_cm in access_index.modules_by_mention.get(base.facts.simple_name, ()):
                pm_cm = parsed_by_path[fp_cm]
                for nd_cm in ast.walk(pm_cm.syntax_index.module):
                    if isinstance(nd_cm, ast.Attribute) and isinstance(nd_cm.value, ast.Name) and nd_cm.value.id == base.facts.simple_name and nd_cm.attr in cm_set:
                        raise NeedsInput(f'`{base.qualname}.{nd_cm.attr}` is called directly on `{base.facts.simple_name}`; cannot convert `@classmethod` to instance dispatch.', NeededInput.PROOF)
        triv_meta: dict[str, tuple[TrivialReturnMethodDecl, bool, bool, bool]] = {}
        for mname in triv_only_order:
            bfn_chk = base_fn_by_name.get(mname)
            if bfn_chk is not None and any(_decorator_leaf_name(d) == 'staticmethod' for d in bfn_chk.decorator_list):
                raise NeedsInput(f'`{base.qualname}.{mname}` is a `@staticmethod`; cannot convert to instance `_fn_{mname}` dispatch.', NeededInput.PROOF)
            decls = [sp.trivial_methods[mname] for sp in specs if mname in sp.trivial_methods]
            first_d = decls[0]
            NeedsInput.fail_if(any((d.kind == 'property') != (first_d.kind == 'property') for d in decls), f'Trivial method `{mname}` mixes `@property` and non-property across leaves of `{base.qualname}`.', NeededInput.PROOF)
            def _tkey(d: TrivialReturnMethodDecl) -> tuple[bool, int, tuple[str, ...], bool, bool, bool]:
                return (d.kind == 'property', len(d.param_names), d.kwonly_names, d.has_vararg, d.has_kwarg, d.is_void_expr)
            is_var_t = first_d.kind != 'property' and any(_tkey(d) != _tkey(first_d) for d in decls)
            all_def = len(decls) == len(specs)
            surv_names = frozenset(sp.simple_name for sp in specs)
            refs_sib = any(isinstance(sub, ast.Name) and sub.id in surv_names for d in decls for sub in ast.walk(d.return_expr_node))
            all_const = (False if (is_var_t or refs_sib) else all(d.is_constant_value and not (isinstance(d.return_expr_node, ast.Constant) and d.return_expr_node.value is None) for d in decls))
            bfn = base_fn_by_name.get(mname)
            base_is_concrete = (bfn is not None and not _fn_is_abstract(bfn)) or (mname in base_desc_props)
            if not all_def and not base_is_concrete and mname not in anc_concrete_methods and mname in unimpl_abstract:
                raise NeedsInput(f'Abstract method `{mname}` is missing on some leaves of `{base.qualname}`.', NeededInput.PROOF)
            any_recv = any(d.uses_recv for d in decls) or is_var_t
            if (reused_info := reused_fn_methods.get(mname)) is not None:
                is_called_r, passes_recv_r = reused_info
                if not is_called_r and not all_const:
                    raise NeedsInput(f'`{base.qualname}` already declares constant `_fn_{mname}`; cannot pass callable leaf override.', NeededInput.PROOF)
                all_const = not is_called_r
                any_recv = passes_recv_r
            merged = merge_base_method_signature(bfn, first_d, base_parsed.source, force_uses_recv=any_recv) if (bfn is not None and not is_var_t) else replace(first_d, uses_recv=any_recv)
            triv_meta[mname] = (merged, all_def and not base_is_concrete and mname not in anc_concrete_methods, all_const, is_var_t)

        body_meta: dict[str, tuple[_BodyMethodDecl, bool, ast.FunctionDef | None, bool]] = {}
        for mname in body_order:
            bfn_chk_b = base_fn_by_name.get(mname)
            if bfn_chk_b is not None and any(_decorator_leaf_name(d) == 'staticmethod' for d in bfn_chk_b.decorator_list):
                raise NeedsInput(f'`{base.qualname}.{mname}` is a `@staticmethod`; cannot convert to instance `_fn_{mname}` dispatch.', NeededInput.PROOF)
            b_decls = [
                sp.body_methods[mname] if mname in sp.body_methods else (sp.mixin_method_refs[mname][1] if mname in sp.mixin_method_refs else promoted_triv_to_body[(sp.simple_name, mname)])
                for sp in specs
                if mname in sp.body_methods or mname in sp.mixin_method_refs or (sp.simple_name, mname) in promoted_triv_to_body
            ]
            t_decls = [
                sp.trivial_methods[mname]
                for sp in specs
                if mname in sp.trivial_methods and (sp.simple_name, mname) not in promoted_triv_to_body and mname not in sp.mixin_method_refs
            ]
            first_bd = b_decls[0]
            body_variadic = False
            for other in b_decls[1:]:
                NeedsInput.fail_if((other.kind == 'property') != (first_bd.kind == 'property'), f'Method `{mname}` mixes `@property` and non-property on `{base.qualname}`.', NeededInput.PROOF)
                if len(other.param_names) != len(first_bd.param_names) or other.kwonly_names != first_bd.kwonly_names or other.has_vararg != first_bd.has_vararg or other.has_kwarg != first_bd.has_kwarg:
                    body_variadic = True
            for td in t_decls:
                NeedsInput.fail_if((td.kind == 'property') != (first_bd.kind == 'property'), f'Method `{mname}` mixes `@property` and non-property on `{base.qualname}`.', NeededInput.PROOF)
                if len(td.param_names) != len(first_bd.param_names) or td.kwonly_names != first_bd.kwonly_names or td.has_vararg != first_bd.has_vararg or td.has_kwarg != first_bd.has_kwarg:
                    body_variadic = True
            all_def_b = all(mname in sp.body_methods or mname in sp.trivial_methods or mname in sp.mixin_method_refs for sp in specs)
            bfn_b = base_fn_by_name.get(mname)
            base_is_concrete_b = (bfn_b is not None and not _fn_is_abstract(bfn_b)) or (mname in base_desc_props)
            if not all_def_b and not base_is_concrete_b and mname not in anc_concrete_methods and mname in unimpl_abstract:
                raise NeedsInput(f'Abstract method `{mname}` is missing on some leaves of `{base.qualname}`.', NeededInput.PROOF)
            body_meta[mname] = (first_bd, all_def_b and not base_is_concrete_b and mname not in anc_concrete_methods, bfn_b if base_is_concrete_b else None, body_variadic)

        remaining_abstract = unimpl_abstract - frozenset((*triv_only_order, *body_order))
        if remaining_abstract:
            raise NeedsInput(f'`{base.qualname}` has unimplemented abstract method(s) {sorted(remaining_abstract)}; cannot instantiate via factory.', NeededInput.PROOF)

        # Distinguishability check: if any two leaves have identical kwargs (or any leaf has empty kwargs alongside another leaf or direct Base calls), add a variant/declared_name tag!
        sig_keys = [
            (
                tuple(sorted(sp.class_attrs.items())),
                tuple(sorted((m, sp.trivial_methods[m].return_expr_src) for m in sp.trivial_methods)),
                tuple(sorted((m, sp.body_methods[m].body_lines) for m in sp.body_methods)),
                tuple(sorted((m, sp.mixin_method_refs[m][0]) for m in sp.mixin_method_refs)),
                tuple(f.name for f in sp.extra_fields),
            )
            for sp in specs
        ]
        has_empty_leaf = any(not sp.class_attrs and not sp.trivial_methods and not sp.body_methods and not sp.mixin_method_refs and not sp.extra_fields for sp in specs)
        base_directly_called = bool(contracts.constructors_for_class(base.symbol))
        needs_variant_tag = uses_df or len(set(sig_keys)) < len(sig_keys) or (has_empty_leaf and (len(specs) > 1 or not is_full_collapse or base_directly_called))
        base_concrete_methods = frozenset(mn for mn, fn in base_fn_by_name.items() if not _fn_is_abstract(fn))
        base_dispatched_methods = frozenset((*triv_only_order, *body_order))
        base_super_needed: set[str] = set()
        for sp in specs:
            for bd_s in sp.body_methods.values():
                for sa in bd_s.super_attrs:
                    if sa in base_concrete_methods:
                        if sa in base_dispatched_methods:
                            base_super_needed.add(sa)
                    elif sa not in anc_concrete_methods:
                        raise NeedsInput(f'Leaf `{sp.cls_obj.qualname}.{bd_s.name}` calls `super().{sa}` which is not resolved on `{base.qualname}` MRO.', NeededInput.PROOF)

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
            if def_s == 'None' and ann_s != 'object' and 'None' not in ann_s:
                ann_s = f'{ann_s} | None'
            fline = f'{body_indent}{aname}: {ann_s} = {def_s}\n'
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

        for mname in (*triv_only_order, *body_order):
            if f'_fn_{mname}' not in existing_param_names:
                if mname in setattr_fn_names:
                    if f'_fn_{mname}' not in base_mro_member_names:
                        untyped_class_attrs.append(f'{body_indent}_fn_{mname} = None\n')
                else:
                    kw_added_fields.append(f'{body_indent}_fn_{mname}: object = None\n')

        def _safe_ret_ann(raw_ret: str) -> str:
            if not raw_ret:
                return ''
            try:
                ret_ast = ast.parse(raw_ret, mode='eval')
            except SyntaxError:
                return ''
            if any(isinstance(n, ast.Name) and n.id not in _BUILTINS_OK and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name for n in ast.walk(ret_ast)):
                return ''
            return f' -> {raw_ret}'

        def _safe_sig_params(raw_params: str) -> str:
            if not raw_params or ':' not in raw_params:
                return raw_params
            try:
                fn_ast = ast.parse(f'def _f({raw_params}): pass').body[0]
            except SyntaxError:
                return raw_params
            if not isinstance(fn_ast, ast.FunctionDef):
                return raw_params
            changed_ann = False
            for a in (*fn_ast.args.posonlyargs, *fn_ast.args.args, *fn_ast.args.kwonlyargs, *(x for x in (fn_ast.args.vararg, fn_ast.args.kwarg) if x is not None)):
                if a.annotation is not None and any(isinstance(n, ast.Name) and n.id not in _BUILTINS_OK and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name for n in ast.walk(a.annotation)):
                    a.annotation = None
                    changed_ann = True
            return ast.unparse(fn_ast.args) if changed_ann else raw_params

        added_methods: list[str] = []
        for mname in triv_only_order:
            if mname in reused_fn_methods:
                continue
            meta, all_def, all_const, is_var_t = triv_meta[mname]
            ret_ann = _safe_ret_ann(meta.return_type_src)
            prefix = '' if meta.is_void_expr else 'return '
            bfn = base_fn_by_name.get(mname)
            bfn_concrete = bfn if (bfn is not None and not _fn_is_abstract(bfn)) else None
            super_parts_t = ['*args', '**kwargs'] if is_var_t else [*meta.param_names, *(f'*{meta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if meta.has_vararg), *(f'{k}={k}' for k in meta.kwonly_names), *(f'**{meta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if meta.has_kwarg)]
            super_args_t = ', '.join(super_parts_t)
            if meta.kind == 'property':
                bdesc = base_desc_props.get(mname)
                if bfn is not None:
                    ret_ann = f' -> {ast.unparse(bfn.returns)}' if bfn.returns is not None else ''
                elif bdesc is not None and bdesc[1].return_type_src:
                    ret_ann = _safe_ret_ann(bdesc[1].return_type_src)
                call_expr = f'self._fn_{mname}' if all_const else f'self._fn_{mname}({meta.call_args_src})'
                if mname in base_super_needed and bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    if len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        added_methods.extend((f'{body_indent}@property\n', f'{body_indent}def _base_{mname}(self){ret_ann}: {def_ls[0]}\n'))
                    else:
                        added_methods.extend((f'{body_indent}@property\n', f'{body_indent}def _base_{mname}(self){ret_ann}:\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls)))
                    mlines: tuple[str, ...] = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: {prefix}{call_expr} if self._fn_{mname} is not None else self._base_{mname}\n')
                elif all_def and bfn_concrete is None and ((is_full_collapse and not base_directly_called) or mname in unimpl_abstract):
                    mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: {prefix}{call_expr}\n')
                elif bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    if not meta.is_void_expr and len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: return {call_expr} if self._fn_{mname} is not None else {def_ls[0][7:].strip()}\n')
                    else:
                        mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}:\n', f'{body_indent}    if self._fn_{mname} is not None: {prefix}{call_expr}\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif bdesc is not None:
                    mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: return {call_expr} if self._fn_{mname} is not None else {bdesc[1].return_expr_src}\n')
                elif mname in anc_concrete_methods:
                    mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: return {call_expr} if self._fn_{mname} is not None else super().{mname}\n')
                else:
                    mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}:\n', f'{body_indent}    if self._fn_{mname} is not None: {prefix}{call_expr}\n', f'{body_indent}    raise AttributeError({mname!r})\n')
            else:
                recv_t = bfn.args.args[0].arg if (bfn is not None and bfn.args.args) else 'self'
                if bfn is not None and not bfn.args.args and bfn.args.vararg is not None:
                    v_a = bfn.args.vararg.arg
                    pstr = ast.unparse(bfn.args)
                    ret_ann = f' -> {ast.unparse(bfn.returns)}' if bfn.returns is not None else ''
                    kwarg_s = f', **{bfn.args.kwarg.arg}' if bfn.args.kwarg is not None else ''
                    recv_t = f'{v_a}[0]'
                    super_args_t = f'*{v_a}[1:]{kwarg_s}'
                    call_expr = f'{recv_t}._fn_{mname}' if all_const else f'{recv_t}._fn_{mname}(*{v_a}{kwarg_s})'
                elif bfn is not None and bfn.args.args:
                    pstr = ast.unparse(bfn.args)
                    ret_ann = f' -> {ast.unparse(bfn.returns)}' if bfn.returns is not None else ''
                    pos_ns = [a.arg for a in (*bfn.args.posonlyargs, *bfn.args.args[1:])]
                    var_p = [f'*{bfn.args.vararg.arg}'] if bfn.args.vararg is not None else []
                    kw_p = [f'{a.arg}={a.arg}' for a in bfn.args.kwonlyargs]
                    kwarg_p = [f'**{bfn.args.kwarg.arg}'] if bfn.args.kwarg is not None else []
                    no_recv = ', '.join((*pos_ns, *var_p, *kw_p, *kwarg_p))
                    with_recv = f'{recv_t}, {no_recv}' if no_recv else recv_t
                    super_args_t = no_recv
                    call_expr = f'{recv_t}._fn_{mname}' if all_const else f'{recv_t}._fn_{mname}({with_recv if (meta.uses_recv or is_var_t) else no_recv})'
                else:
                    sp_t = _safe_sig_params(meta.sig_params_src)
                    pstr = f'{recv_t}, *args, **kwargs' if is_var_t else (f'{recv_t}, {sp_t}' if sp_t else recv_t)
                    call_expr = f'{recv_t}._fn_{mname}({recv_t}, *args, **kwargs)' if is_var_t else (f'{recv_t}._fn_{mname}' if all_const else f'{recv_t}._fn_{mname}({meta.call_args_src})')
                if mname in base_super_needed and bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    if len(def_ls) == 1 and not def_ls[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                        added_methods.append(f'{body_indent}def _base_{mname}({pstr}){ret_ann}: {def_ls[0]}\n')
                    else:
                        added_methods.extend((f'{body_indent}def _base_{mname}({pstr}){ret_ann}:\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls)))
                    if meta.is_void_expr:
                        mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {recv_t}._fn_{mname} is not None: {call_expr}\n', f'{body_indent}    else: {recv_t}._base_{mname}({super_args_t})\n')
                    else:
                        mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if {recv_t}._fn_{mname} is not None else {recv_t}._base_{mname}({super_args_t})\n',)
                elif all_def and bfn_concrete is None and ((is_full_collapse and not base_directly_called) or mname in unimpl_abstract):
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: {prefix}{call_expr}\n',)
                elif bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    if not meta.is_void_expr and len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if {recv_t}._fn_{mname} is not None else {def_ls[0][7:].strip()}\n',)
                    else:
                        mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {recv_t}._fn_{mname} is not None: {prefix}{call_expr}\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif mname not in anc_concrete_methods:
                    exc_t = 'NotImplementedError' if mname in unimpl_abstract else f'AttributeError({mname!r})'
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {recv_t}._fn_{mname} is not None: {prefix}{call_expr}\n', f'{body_indent}    raise {exc_t}\n')
                elif meta.is_void_expr:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {recv_t}._fn_{mname} is not None: {call_expr}\n', f'{body_indent}    else: super().{mname}({super_args_t})\n')
                else:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if {recv_t}._fn_{mname} is not None else super().{mname}({super_args_t})\n',)
            if bfn is not None:
                s_l = bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno
                base_raw_spans.append((s_l, bfn.end_lineno or bfn.lineno, mlines))
            elif mname in base_desc_props:
                dst = base_desc_props[mname][0]
                base_raw_spans.append((dst.lineno, dst.end_lineno or dst.lineno, mlines))
            else:
                added_methods.extend(mlines)

        for mname in body_order:
            if mname in reused_fn_methods:
                continue
            bmeta, all_def_b, bfn_default, is_var_b = body_meta[mname]
            bfn_any = base_fn_by_name.get(mname)
            ret_ann = _safe_ret_ann(bmeta.return_type_src)
            if bmeta.kind == 'property':
                recv_b = bfn_any.args.args[0].arg if (bfn_any is not None and bfn_any.args.args) else 'self'
                if bfn_any is not None:
                    ret_ann = f' -> {ast.unparse(bfn_any.returns)}' if bfn_any.returns is not None else ''
                p_hdr = (f'{body_indent}@property\n', f'{body_indent}def {mname}({recv_b}){ret_ann}:')
                if mname in base_super_needed and bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    if len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        added_methods.extend((p_hdr[0], f'{body_indent}def _base_{mname}({recv_b}){ret_ann}: {def_ls[0]}\n'))
                    else:
                        added_methods.extend((p_hdr[0], f'{body_indent}def _base_{mname}({recv_b}){ret_ann}:\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls)))
                    mlines = (p_hdr[0], f'{p_hdr[1]} return {recv_b}._fn_{mname}({recv_b}) if {recv_b}._fn_{mname} is not None else {recv_b}._base_{mname}\n')
                elif all_def_b and bfn_default is None and ((is_full_collapse and not base_directly_called) or mname in unimpl_abstract):
                    mlines = (p_hdr[0], f'{p_hdr[1]} return {recv_b}._fn_{mname}({recv_b})\n')
                elif bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    if len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        mlines = (p_hdr[0], f'{p_hdr[1]} return {recv_b}._fn_{mname}({recv_b}) if {recv_b}._fn_{mname} is not None else {def_ls[0][7:].strip()}\n')
                    else:
                        mlines = (p_hdr[0], f'{p_hdr[1]}\n', f'{body_indent}    if {recv_b}._fn_{mname} is not None: return {recv_b}._fn_{mname}({recv_b})\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif mname in base_desc_props:
                    mlines = (p_hdr[0], f'{p_hdr[1]} return {recv_b}._fn_{mname}({recv_b}) if {recv_b}._fn_{mname} is not None else {base_desc_props[mname][1].return_expr_src}\n')
                elif mname in anc_concrete_methods:
                    mlines = (p_hdr[0], f'{p_hdr[1]} return {recv_b}._fn_{mname}({recv_b}) if {recv_b}._fn_{mname} is not None else super().{mname}\n')
                else:
                    mlines = (p_hdr[0], f'{p_hdr[1]}\n', f'{body_indent}    if {recv_b}._fn_{mname} is not None: return {recv_b}._fn_{mname}({recv_b})\n', f'{body_indent}    raise AttributeError({mname!r})\n')
            else:
                if bfn_any is not None and not bfn_any.args.args and bfn_any.args.vararg is not None:
                    v_a = bfn_any.args.vararg.arg
                    recv_b = f'{v_a}[0]'
                    pstr = ast.unparse(bfn_any.args)
                    ret_ann = f' -> {ast.unparse(bfn_any.returns)}' if bfn_any.returns is not None else ''
                    kwarg_s = f', **{bfn_any.args.kwarg.arg}' if bfn_any.args.kwarg is not None else ''
                    super_args = f'*{v_a}[1:]{kwarg_s}'
                    cargs = f'*{v_a}{kwarg_s}'
                elif bfn_any is not None and bfn_any.args.args:
                    recv_b = bfn_any.args.args[0].arg
                    pstr = ast.unparse(bfn_any.args)
                    ret_ann = f' -> {ast.unparse(bfn_any.returns)}' if bfn_any.returns is not None else ''
                    pos_ns = [a.arg for a in (*bfn_any.args.posonlyargs, *bfn_any.args.args[1:])]
                    var_p = [f'*{bfn_any.args.vararg.arg}'] if bfn_any.args.vararg is not None else []
                    kw_p = [f'{a.arg}={a.arg}' for a in bfn_any.args.kwonlyargs]
                    kwarg_p = [f'**{bfn_any.args.kwarg.arg}'] if bfn_any.args.kwarg is not None else []
                    super_args = ', '.join((*pos_ns, *var_p, *kw_p, *kwarg_p))
                    cargs = f'{recv_b}, {super_args}' if super_args else recv_b
                else:
                    recv_b = 'self'
                    sp_b = _safe_sig_params(bmeta.sig_params_src)
                    pstr = f'{recv_b}, *args, **kwargs' if is_var_b else (f'{recv_b}, {sp_b}' if sp_b else recv_b)
                    cargs = f'{recv_b}, *args, **kwargs' if is_var_b else (f'{recv_b}, {bmeta.call_args_src.split(", ", 1)[1]}' if ', ' in bmeta.call_args_src else recv_b)
                    super_parts = ['*args', '**kwargs'] if is_var_b else [*bmeta.param_names, *(f'*{bmeta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_vararg), *(f'{k}={k}' for k in bmeta.kwonly_names), *(f'**{bmeta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_kwarg)]
                    super_args = ', '.join(super_parts)
                if mname in base_super_needed and bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    if len(def_ls) == 1 and not def_ls[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                        added_methods.append(f'{body_indent}def _base_{mname}({pstr}){ret_ann}: {def_ls[0]}\n')
                    else:
                        added_methods.extend((f'{body_indent}def _base_{mname}({pstr}){ret_ann}:\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls)))
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {recv_b}._fn_{mname} is not None else {recv_b}._base_{mname}({super_args})\n',)
                elif all_def_b and bfn_default is None and ((is_full_collapse and not base_directly_called) or mname in unimpl_abstract):
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs})\n',)
                elif bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    if len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {recv_b}._fn_{mname} is not None else {def_ls[0][7:].strip()}\n',)
                    else:
                        mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {recv_b}._fn_{mname} is not None: return {recv_b}._fn_{mname}({cargs})\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif mname not in anc_concrete_methods:
                    exc_b = 'NotImplementedError' if mname in unimpl_abstract else f'AttributeError({mname!r})'
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {recv_b}._fn_{mname} is not None: return {recv_b}._fn_{mname}({cargs})\n', f'{body_indent}    raise {exc_b}\n')
                else:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {recv_b}._fn_{mname} is not None else super().{mname}({super_args})\n',)
            if bfn_any is not None:
                s_l = bfn_any.decorator_list[0].lineno if bfn_any.decorator_list else bfn_any.lineno
                base_raw_spans.append((s_l, bfn_any.end_lineno or bfn_any.lineno, mlines))
            elif mname in base_desc_props:
                dst = base_desc_props[mname][0]
                base_raw_spans.append((dst.lineno, dst.end_lineno or dst.lineno, mlines))
            else:
                added_methods.extend(mlines)

        if custom_init_mode and '_make_variant' not in base_fn_by_name and '_make_variant' not in base_mro_member_names:
            added_methods.append(f'{body_indent}_make_variant = classmethod(lambda cls, _a, *a, **k: ((_o := object.__new__(cls)), _o.__dict__.update(_a), _o.__init__(*a, **k), _o)[3])\n')
        if use_with_attrs and '_with_attrs' not in base_fn_by_name and '_with_attrs' not in base_mro_member_names:
            added_methods.append(f'{body_indent}_with_attrs = classmethod(lambda cls, _a, *a, **k: ((_o := cls(*a, **k)), [object.__setattr__(_o, _k, _v) for _k, _v in _a.items()], _o)[2])\n')

        # Build leaf replacements IN PLACE (`Leaf = partial(Base, ...)` or `def Leaf(...): return Base(...)`)
        rationale = self.rationale_text(f'Collapses {len(specs)} leaf subclass(es) of `{base.qualname}` into factory/partial bindings on `{base.facts.simple_name}`.')
        edits: list[NominalSourceEdit] = []
        total_deleted_leaf_lines = 0
        total_added_leaf_lines = 0
        leaf_replaced_lines_by_file: dict[str, set[int]] = defaultdict(set)
        used_helper_names_by_file: dict[str, set[str]] = defaultdict(set)
        partial_import_files: set[str] = set()
        base_name = base.facts.simple_name
        needs_picklable_helpers = base_name.startswith('Compact') or bool(frozenset({'ParsedModuleFact', 'ParsedModuleSetFact', 'FastSlottedState', 'pickle'}) & (base_bindings.all_bound | frozenset(m.rsplit('.', 1)[-1] for m in linearized_mro)))

        def _rewrite_desc_priv(expr_s: str, priv_map: Mapping[str, int]) -> str:
            if not priv_map:
                return expr_s
            for pf, idx in priv_map.items():
                if f'self.{pf}' in expr_s:
                    expr_s = expr_s.replace(f'self.{pf}', f'self.{state_field_name}[{idx}]')
            return expr_s

        for sp in specs:
            fp = sp.cls_obj.file_path
            lp = parsed_by_path[fp]
            lb = _get_leaf_bindings(fp)
            leaf_src_lines = lp.source.splitlines()
            leaf_indent = ' ' * sp.cls_obj.node.col_offset
            sp_priv = leaf_private_fields.get(sp.simple_name, ())
            sp_priv_state = tuple(f for f in sp_priv if f.name not in base_bare_ann_names and f.name not in public_hoisted_extra)
            priv_idx = {f.name: i for i, f in enumerate(sp_priv_state)}

            kw_parts: list[str] = []
            helper_lines: list[str] = []
            if needs_variant_tag:
                tag_val = sp.declared_name if uses_df else sp.simple_name
                kw_parts.append(f'{tag_field_name}={tag_val!r}')
            sp_ovr_map = leaf_base_overrides.get(sp.simple_name, {})
            for aname in attr_order:
                if aname in sp.class_attrs and not (sp_priv and aname in sp_ovr_map):
                    kw_parts.append(f'{aname}={sp.class_attrs[aname]}')
            for mname in triv_only_order:
                if mname in sp.trivial_methods:
                    decl = sp.trivial_methods[mname]
                    meta, _, all_const, _ = triv_meta[mname]
                    ret_s = _rewrite_desc_priv(decl.return_expr_src, priv_idx) if mname not in sp.method_nodes else decl.return_expr_src
                    if all_const:
                        kw_parts.append(f'_fn_{mname}={ret_s}')
                    else:
                        lp_str = decl.lambda_params_src
                        if meta.uses_recv and not decl.uses_recv:
                            r = decl.recv_name or 'self'
                            lp_str = f'{r}, {lp_str}' if lp_str else r
                        if needs_picklable_helpers:
                            hname = f'_{sp.simple_name.lower()}_{mname}'
                            while hname in lb.all_bound or hname in used_helper_names_by_file[fp]:
                                hname += '_impl'
                            used_helper_names_by_file[fp].add(hname)
                            ret_kw = '' if decl.is_void_expr else 'return '
                            helper_lines.append(f'{leaf_indent}def {hname}({lp_str}): {ret_kw}{ret_s}\n')
                            kw_parts.append(f'_fn_{mname}={hname}')
                        else:
                            lam = f'lambda {lp_str}: {ret_s}' if lp_str else f'lambda: {ret_s}'
                            kw_parts.append(f'_fn_{mname}={lam}')

            for mname in body_order:
                bd = sp.body_methods.get(mname) or promoted_triv_to_body.get((sp.simple_name, mname))
                if bd is not None:
                    for bnode_st in bd.body_nodes:
                        for sub in ast.walk(bnode_st):
                            if isinstance(sub, ast.Call) and name_id(sub.func) in ('isinstance', 'issubclass') and any(isinstance(n, ast.Name) and n.id in all_leaf_names for n in ast.walk(sub)):
                                raise NeedsInput(f'`{fp}:{sub.lineno}` runs `{name_id(sub.func)}` on collapsed leaf inside `{sp.simple_name}.{mname}`.', NeededInput.PROOF)
                    blines_out: tuple[str, ...] = bd.body_lines
                    if priv_idx or bd.super_attrs:
                        rewritten = rewrite_method_body_spans(
                            sp.method_nodes[mname],
                            leaf_src_lines,
                            private_idx=priv_idx or None,
                            leaf_name=sp.simple_name,
                            base_name=base.facts.simple_name,
                            base_dispatched_methods=base_dispatched_methods,
                            base_concrete_methods=base_concrete_methods,
                            anc_concrete_methods=frozenset(anc_concrete_methods),
                            state_field_name=state_field_name,
                        )
                        NeedsInput.fail_if(rewritten is None, f'`{sp.cls_obj.qualname}.{mname}` has unrewritable span on private field or `super()`; cannot lower to factory.', NeededInput.PROOF)
                        assert rewritten is not None
                        blines_out = rewritten
                    reused_no_recv_b = (mname in reused_fn_methods and not reused_fn_methods[mname][1])
                    pstr = bd.sig_params_src if (bd.kind == 'staticmethod' or reused_no_recv_b) else (f'{bd.recv_name}, {bd.sig_params_src}' if bd.sig_params_src else bd.recv_name)
                    inlined_lam = ''
                    if (
                        not needs_picklable_helpers
                        and len(blines_out) == 1
                        and blines_out[0].startswith('return ')
                        and not any(isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for bns in bd.body_nodes for sub in ast.walk(bns))
                    ):
                        ret_expr_s = blines_out[0][len('return '):].strip()
                        try:
                            lam_fn = ast.parse(f'def _f({pstr}): pass').body[0]
                            if isinstance(lam_fn, ast.FunctionDef) and not lam_fn.args.posonlyargs:
                                lam_args = ast.arguments(
                                    posonlyargs=[],
                                    args=[ast.arg(arg=a.arg) for a in lam_fn.args.args],
                                    vararg=ast.arg(arg=lam_fn.args.vararg.arg) if lam_fn.args.vararg else None,
                                    kwonlyargs=[ast.arg(arg=a.arg) for a in lam_fn.args.kwonlyargs],
                                    kw_defaults=list(lam_fn.args.kw_defaults),
                                    kwarg=ast.arg(arg=lam_fn.args.kwarg.arg) if lam_fn.args.kwarg else None,
                                    defaults=list(lam_fn.args.defaults),
                                )
                                lam_p = ast.unparse(lam_args)
                                inlined_lam = f'lambda {lam_p}: {ret_expr_s}' if lam_p else f'lambda: {ret_expr_s}'
                        except SyntaxError:
                            inlined_lam = ''
                    if inlined_lam:
                        kw_parts.append(f'_fn_{mname}={inlined_lam}')
                    else:
                        hname = f'_{sp.simple_name.lower()}_{mname}'
                        while hname in lb.all_bound or hname in used_helper_names_by_file[fp]:
                            hname += '_impl'
                        used_helper_names_by_file[fp].add(hname)
                        ret_ann = f' -> {bd.return_type_src}' if bd.return_type_src else ''
                        if len(blines_out) == 1 and not blines_out[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                            helper_lines.append(f'{leaf_indent}def {hname}({pstr}){ret_ann}: {blines_out[0]}\n')
                        else:
                            helper_lines.append(f'{leaf_indent}def {hname}({pstr}){ret_ann}:\n')
                            for bl in blines_out:
                                helper_lines.append(f'{leaf_indent}    {bl}\n' if bl else '\n')
                        kw_parts.append(f'_fn_{mname}={hname}')
                elif mname in sp.mixin_method_refs:
                    kw_parts.append(f'_fn_{mname}={sp.mixin_method_refs[mname][0]}')
                elif mname in sp.trivial_methods:
                    decl = sp.trivial_methods[mname]
                    ret_s = _rewrite_desc_priv(decl.return_expr_src, priv_idx) if mname not in sp.method_nodes else decl.return_expr_src
                    lp_str = decl.lambda_params_src
                    reused_no_recv_tb = (mname in reused_fn_methods and not reused_fn_methods[mname][1])
                    if decl.kind != 'staticmethod' and not reused_no_recv_tb:
                        r = decl.recv_name or 'self'
                        if not decl.uses_recv:
                            lp_str = f'{r}, {lp_str}' if lp_str else r
                    if needs_picklable_helpers:
                        hname = f'_{sp.simple_name.lower()}_{mname}'
                        while hname in lb.all_bound or hname in used_helper_names_by_file[fp]:
                            hname += '_impl'
                        used_helper_names_by_file[fp].add(hname)
                        ret_kw = '' if decl.is_void_expr else 'return '
                        helper_lines.append(f'{leaf_indent}def {hname}({lp_str}): {ret_kw}{ret_s}\n')
                        kw_parts.append(f'_fn_{mname}={hname}')
                    else:
                        lam = f'lambda {lp_str}: {ret_s}' if lp_str else f'lambda: {ret_s}'
                        kw_parts.append(f'_fn_{mname}={lam}')

            setattr_keys = setattr_attr_names | {f'_fn_{m}' for m in setattr_fn_names}
            if use_with_attrs:
                post_kv = [p for p in kw_parts if p.split('=', 1)[0] in setattr_keys]
                ctor_kw_parts = [p for p in kw_parts if p.split('=', 1)[0] not in setattr_keys]
            else:
                post_kv = []
                ctor_kw_parts = kw_parts

            if sp_priv or sp.simple_name in leaf_private_fields or sp.post_init_node is not None:
                # Emit `def Leaf(base_pos..., leaf_pos..., *, base_kw..., leaf_kw...) -> Base: return Base(..., _state=(...), ...)`
                pos_params: list[str] = []
                kw_params: list[str] = []
                fwd_base_args: list[str] = []
                sp_priv_names = {lf.name for lf in sp_priv}
                bound_kw_names = {p.split('=', 1)[0] for p in ctor_kw_parts} | {state_field_name} | ({tag_field_name} if needs_variant_tag else set())
                for bp_name, bp_def, bp_has_def, bp_kw, bp_def_node in base_param_specs:
                    if bp_name in sp_priv_names and bp_name in base_bare_ann_names:
                        continue
                    if bp_name in bound_kw_names or bp_name.startswith('_fn_'):
                        continue
                    bp_fwd_expr = bp_name
                    if bp_name in sp_ovr_map:
                        p_decl = f'{bp_name}={sp_ovr_map[bp_name]}' if sp_ovr_map[bp_name] else bp_name
                    elif bp_has_def:
                        eff_def = bp_def
                        if bp_def_node is not None:
                            if _is_field_call_rhs(bp_def_node):
                                d_src_b = ''
                                fac_src_b = ''
                                ok_b = False
                                if isinstance(bp_def_node, ast.Call):
                                    for kw_b in bp_def_node.keywords:
                                        if kw_b.arg == 'default':
                                            d_src_b = ast.unparse(kw_b.value)
                                        elif kw_b.arg == 'default_factory':
                                            fac_src_b = ast.unparse(kw_b.value)
                                    if fac_src_b and '\n' not in fac_src_b:
                                        fac_ast = ast.parse(fac_src_b, mode='eval')
                                        free_ns_f = {n.id for n in ast.walk(fac_ast) if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id not in _BUILTINS_OK}
                                        if fp == base.file_path or all(n in lb.all_bound for n in free_ns_f):
                                            ok_b = True
                                            eff_def = 'None'
                                            bp_fwd_expr = f'({fac_src_b}() if {bp_name} is None else {bp_name})'
                                    elif d_src_b and '\n' not in d_src_b:
                                        val_b = next(kw_b.value for kw_b in bp_def_node.keywords if kw_b.arg == 'default')
                                        if not _is_mutable_literal_expr(val_b):
                                            free_ns_b = {n.id for n in ast.walk(val_b) if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id not in _BUILTINS_OK}
                                            if fp == base.file_path or all(n in lb.all_bound for n in free_ns_b):
                                                ok_b = True
                                                eff_def = d_src_b
                                NeedsInput.fail_if(not ok_b, f'Base `{base.qualname}` field `{bp_name}` uses `field(...)`; cannot synthesize factory wrapper for `{sp.cls_obj.qualname}`.', NeededInput.PROOF)
                            else:
                                NeedsInput.fail_if(_is_mutable_literal_expr(bp_def_node), f'Base `{base.qualname}` field `{bp_name}` has mutable default; skip factory wrapper.', NeededInput.PROOF)
                                free_ns = {n.id for n in ast.walk(bp_def_node) if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id not in _BUILTINS_OK}
                                if fp != base.file_path and any(n not in lb.all_bound for n in free_ns):
                                    raise NeedsInput(f'Base `{base.qualname}` default for `{bp_name}` references names not in `{fp}`.', NeededInput.PROOF)
                        p_decl = f'{bp_name}={eff_def}'
                    else:
                        p_decl = bp_name
                    (kw_params if bp_kw else pos_params).append(p_decl)
                    fwd_base_args.append(f'{bp_name}={bp_fwd_expr}')
                state_items: list[str] = []
                for lf in sp_priv:
                    f_ovr = leaf_field_defaults.get((sp.simple_name, lf.name))
                    if f_ovr is not None:
                        d_src, fac_src = f_ovr
                        if fac_src:
                            p_decl = f'{lf.name}: {lf.annotation_src} | None = None'
                            val_expr = f'({fac_src}() if {lf.name} is None else {lf.name})'
                        else:
                            p_decl = f'{lf.name}: {lf.annotation_src} = {d_src}'
                            val_expr = lf.name
                    else:
                        p_decl = f'{lf.name}: {lf.annotation_src} = {lf.default_src}' if (lf.has_default and lf.default_src) else f'{lf.name}: {lf.annotation_src}'
                        val_expr = lf.name
                    if lf.name in base_bare_ann_names or lf.name in public_hoisted_extra:
                        fwd_base_args.append(f'{lf.name}={val_expr}')
                    else:
                        state_items.append(val_expr)
                    (kw_params if lf.kw_only else pos_params).append(p_decl)
                seen_pos_def = False
                for pp in pos_params:
                    if '=' in pp:
                        seen_pos_def = True
                    elif seen_pos_def:
                        raise NeedsInput(f'Synthesized factory `{sp.simple_name}` would place required positional arg `{pp}` after a defaulted positional arg.', NeededInput.PROOF)
                sig_parts = [*pos_params, *(('*', *kw_params) if kw_params else ())]
                state_part = (f'{state_field_name}=({state_items[0]},)' if len(state_items) == 1 else f"{state_field_name}=({', '.join(state_items)})",) if state_items else ()
                if state_part and state_field_name in setattr_keys:
                    post_kv = [*post_kv, state_part[0]]
                    state_part = ()
                call_args = [*fwd_base_args, *state_part, *ctor_kw_parts]
                if post_kv:
                    post_dict = ', '.join(f'{k!r}: {v}' for k, v in (p.split('=', 1) for p in post_kv))
                    call_s = f"{sp.base_expr_src}._with_attrs({{{post_dict}}}{(', ' + ', '.join(call_args)) if call_args else ''})"
                else:
                    call_s = f"{sp.base_expr_src}({', '.join(call_args)})"
                if sp.post_init_node is not None:
                    pi_recv = sp.post_init_node.args.args[0].arg
                    pi_lines = rewrite_method_body_spans(
                        sp.post_init_node,
                        leaf_src_lines,
                        private_idx=priv_idx or None,
                        leaf_name=sp.simple_name,
                        base_name=base.facts.simple_name,
                        state_field_name=state_field_name,
                    )
                    NeedsInput.fail_if(pi_lines is None, f'`{sp.cls_obj.qualname}.__post_init__` has unrewritable span; cannot lower to factory.', NeededInput.PROOF)
                    assert pi_lines is not None
                    factory_lines_t: tuple[str, ...] = (
                        f"{leaf_indent}def {sp.simple_name}({', '.join(sig_parts)}) -> {sp.base_expr_src}:\n",
                        f'{leaf_indent}    {pi_recv} = {call_s}\n',
                        *(f'{leaf_indent}    {pl}\n' if pl else '\n' for pl in pi_lines),
                        f'{leaf_indent}    return {pi_recv}\n',
                    )
                    repl_lines = (*helper_lines, *factory_lines_t)
                else:
                    factory_line = f"{leaf_indent}def {sp.simple_name}({', '.join(sig_parts)}) -> {sp.base_expr_src}: return {call_s}\n"
                    repl_lines = (*helper_lines, factory_line)
            else:
                if post_kv:
                    post_dict = ', '.join(f'{k!r}: {v}' for k, v in (p.split('=', 1) for p in post_kv))
                    if 'partial' not in lb.all_bound and sum(1 for sp2 in specs if sp2.cls_obj.file_path == fp and not leaf_private_fields.get(sp2.simple_name)) <= 2:
                        ctor_tail = (', ' + ', '.join(ctor_kw_parts)) if ctor_kw_parts else ''
                        if not base_param_specs and not hoisted_fields:
                            repl_lines = (*helper_lines, f"{leaf_indent}def {sp.simple_name}() -> {sp.base_expr_src}: return {sp.base_expr_src}._with_attrs({{{post_dict}}}{ctor_tail})\n")
                        else:
                            repl_lines = (*helper_lines, f"{leaf_indent}def {sp.simple_name}(*args, **kwargs) -> {sp.base_expr_src}: return {sp.base_expr_src}._with_attrs({{{post_dict}}}, *args{ctor_tail}, **kwargs)\n")
                    else:
                        partial_import_files.add(fp)
                        ctor_tail = (', ' + ', '.join(ctor_kw_parts)) if ctor_kw_parts else ''
                        repl_lines = (*helper_lines, f'{leaf_indent}{sp.simple_name} = partial({sp.base_expr_src}._with_attrs, {{{post_dict}}}{ctor_tail})\n')
                elif ctor_kw_parts:
                    if custom_init_mode:
                        partial_import_files.add(fp)
                        dict_items = ', '.join(f'{k!r}: {v}' for k, v in (p.split('=', 1) for p in ctor_kw_parts))
                        repl_lines = (*helper_lines, f'{leaf_indent}{sp.simple_name} = partial({sp.base_expr_src}._make_variant, {{{dict_items}}})\n')
                    elif 'partial' not in lb.all_bound and sum(1 for sp2 in specs if sp2.cls_obj.file_path == fp and not leaf_private_fields.get(sp2.simple_name)) <= 2:
                        if not base_param_specs and not hoisted_fields:
                            repl_lines = (*helper_lines, f"{leaf_indent}def {sp.simple_name}() -> {sp.base_expr_src}: return {sp.base_expr_src}({', '.join(ctor_kw_parts)})\n")
                        else:
                            repl_lines = (*helper_lines, f"{leaf_indent}def {sp.simple_name}(*args, **kwargs) -> {sp.base_expr_src}: return {sp.base_expr_src}(*args, {', '.join(ctor_kw_parts)}, **kwargs)\n")
                    else:
                        partial_import_files.add(fp)
                        repl_lines = (*helper_lines, f"{leaf_indent}{sp.simple_name} = partial({sp.base_expr_src}, {', '.join(ctor_kw_parts)})\n")
                else:
                    repl_lines = (*helper_lines, f'{leaf_indent}{sp.simple_name} = {sp.base_expr_src}\n')

            attach_lines: list[str] = []
            attached_attr_done: set[str] = set()
            def _ensure_leaf_cls_attrs(attr_names_needed: Sequence[str] | set[str] | frozenset[str]) -> None:
                for an_c in sorted(attr_names_needed):
                    if an_c in attached_attr_done:
                        continue
                    if an_c in sp.class_attrs:
                        attach_lines.append(f'{leaf_indent}setattr({sp.simple_name}, {an_c!r}, {sp.class_attrs[an_c]})\n')
                        attached_attr_done.add(an_c)
                    elif an_c == 'declared_name' and uses_df and sp.declared_name:
                        attach_lines.append(f'{leaf_indent}setattr({sp.simple_name}, {an_c!r}, {sp.declared_name!r})\n')
                        attached_attr_done.add(an_c)
            if sp.attached_classmethods:
                partial_import_files.add(fp)
                for cm_nm, cm_bd in sp.attached_classmethods.items():
                    cm_node = sp.method_nodes[cm_nm]
                    cls_p_nm = cm_bd.recv_name or 'cls'
                    read_cls_as = {sub_c.attr for sub_c in ast.walk(cm_node) if isinstance(sub_c, ast.Attribute) and isinstance(sub_c.value, ast.Name) and sub_c.value.id == cls_p_nm}
                    _ensure_leaf_cls_attrs(read_cls_as)
                    hcm_name = f'_{sp.simple_name.lower()}_{cm_nm}'
                    while hcm_name in lb.all_bound or hcm_name in used_helper_names_by_file[fp]:
                        hcm_name += '_impl'
                    used_helper_names_by_file[fp].add(hcm_name)
                    cm_pstr = f'{cls_p_nm}, {cm_bd.sig_params_src}' if cm_bd.sig_params_src else cls_p_nm
                    cm_ret = f' -> {cm_bd.return_type_src}' if cm_bd.return_type_src else ''
                    if len(cm_bd.body_lines) == 1 and not cm_bd.body_lines[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                        attach_lines.append(f'{leaf_indent}def {hcm_name}({cm_pstr}){cm_ret}: {cm_bd.body_lines[0]}\n')
                    else:
                        attach_lines.append(f'{leaf_indent}def {hcm_name}({cm_pstr}){cm_ret}:\n')
                        for cbl in cm_bd.body_lines:
                            attach_lines.append(f'{leaf_indent}    {cbl}\n' if cbl else '\n')
                    attach_lines.append(f'{leaf_indent}setattr({sp.simple_name}, {cm_nm!r}, partial({hcm_name}, {sp.simple_name}))\n')
            if (ub_cms := used_base_cms.get(sp.simple_name)):
                partial_import_files.add(fp)
                for bcm_nm in sorted(ub_cms):
                    _ensure_leaf_cls_attrs(base_attachable_cms.get(bcm_nm, ()))
                    attach_lines.append(f'{leaf_indent}setattr({sp.simple_name}, {bcm_nm!r}, partial({sp.base_expr_src}.{bcm_nm}.__func__, {sp.simple_name}))\n')
            if attach_lines:
                repl_lines = (*repl_lines, *attach_lines)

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
        max_allowed_net = 0 if len(specs) == 1 else (3 if len(specs) == 2 else min(12, 2 * len(specs)))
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

        extra_imports_by_file: dict[str, list[str]] = defaultdict(list)
        for pfp in sorted(partial_import_files):
            if pfp == base.file_path:
                continue
            lb = _get_leaf_bindings(pfp)
            if 'partial' not in lb.all_bound:
                extra_imports_by_file[pfp].append('from functools import partial')

        for fp, (parsed, sp_edits, need_bimp) in per_module_spans.items():
            edits.extend(_coalesce_line_span_edits(fp, parsed.source, sp_edits, frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))
            if need_bimp and fp != base.file_path:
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
