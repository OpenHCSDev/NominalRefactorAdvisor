from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_call_binding import _ModuleImportAndMentionFact
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import SubclassTargetedDynamicLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.classitis_codemods import (
    _MAX_BODY_METHODS_PER_LEAF,
    _BodyMethodDecl,
    _class_has_dataclass_flag,
    _extract_dedented_body_lines,
    _extract_dispatchable_method_decl,
    _fn_is_abstract,
    rewrite_method_body_spans,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _REGISTERING_FAMILY_BASE_NAMES,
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
    _is_zero_field_dataclass_leaf,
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
    _class_init_node,
    _coalesce_line_span_edits,
    _collect_enum_compat_df_apis,
    _dataclass_field_is_kw_only,
    _dataclass_params_for_class,
    _dataclass_rhs_flags,
    _find_declared_family_usage_hit,
    _node_accesses_subclasses_dunder,
    _normalize_type_expr,
    _prune_all_exports_edits,
    _source_segment_single_line,
)
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name, is_load_context, name_id

_BLOCKED_BASE_NAMES: frozenset[str] = frozenset({
    'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum',
    'Exception', 'BaseException', 'Protocol', 'NamedTuple', 'TypedDict', 'AutoRegisterMeta',
})
_DECLARED_FAMILY_NAMES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'FamilyMember'})
_DF_API_NAMES: frozenset[str] = frozenset({
    'members', 'members_with', 'names', 'member_names', 'declared_names',
    'by_name', 'member_named', 'recorded_member', 'decode',
    'display_label', 'compact_name', 'selection_key', 'register_instance',
    'register_kind', 'register', 'has_capability',
    'member_selected', 'external_names', 'assessment_for',
})

@dataclass(frozen=True, slots=True)
class _InstanceLeafSpec(_CollapsedClassTarget):
    declared_name: str
    class_attrs: Mapping[str, str]
    class_attr_types: Mapping[str, str]
    trivial_methods: Mapping[str, TrivialReturnMethodDecl]
    extra_marker_bases: tuple[str, ...]
    body_methods: Mapping[str, _BodyMethodDecl] = ()  # type: ignore[assignment]
    method_nodes: Mapping[str, ast.FunctionDef] = ()  # type: ignore[assignment]
    mixin_method_refs: Mapping[str, tuple[str, _BodyMethodDecl]] = ()  # type: ignore[assignment]


def _is_callable_leaf_body_ok(
    cls_node: ast.ClassDef,
    source: str,
    base_simple_name_str: str,
    *,
    uses_df: bool,
    allow_extra_caps: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, TrivialReturnMethodDecl], dict[str, _BodyMethodDecl], dict[str, ast.FunctionDef], tuple[str, ...]] | None:
    if _class_keyword_refusal_reason(cls_node, allow_standard_metaclass=False, allow_declared_name=uses_df):
        return None
    if cls_node.decorator_list and not _is_zero_field_dataclass_leaf(cls_node, _extract_class_body_attrs(cls_node, source)):
        return None
    found_base = False
    extra_bases: list[str] = []
    for b in cls_node.bases:
        bs = base_simple_name(b)
        if bs == base_simple_name_str and not found_base:
            found_base = True
        elif bs in _REGISTERING_FAMILY_BASE_NAMES or bs in _BLOCKED_BASE_NAMES:
            return None
        else:
            extra_bases.append(ast.unparse(b))
    if not found_base or (extra_bases and not allow_extra_caps):
        return None
    body = _extract_class_body_attrs(cls_node, source, lower_descriptor_properties=True)
    if body.unsupported_reason:
        return None
    attrs: dict[str, str] = {}
    attr_types: dict[str, str] = {}
    for aname in body.attr_order:
        if aname not in body.attr_values:
            return None
        aval = body.attr_values[aname]
        val_node = body.attr_nodes.get(aname)
        if '\n' in aval:
            if val_node is None:
                return None
            aval = ast.unparse(val_node)
        if '\n' in aval or aval.startswith(('property(', 'classmethod(', 'staticmethod(', 'abstractmethod(')):
            return None
        if val_node is not None and any(isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for sub in ast.walk(val_node)):
            return None
        attrs[aname] = aval
        if (at := body.attr_annotations.get(aname, '')):
            attr_types[aname] = at
    triv: dict[str, TrivialReturnMethodDecl] = dict(body.descriptor_properties)
    body_meths: dict[str, _BodyMethodDecl] = {}
    method_nodes: dict[str, ast.FunctionDef] = {}
    source_lines = source.splitlines()
    for mfn in body.methods:
        if not isinstance(mfn, ast.FunctionDef):
            return None
        if (decl := extract_trivial_return_method_decl(mfn, source)) is not None:
            if decl.kind == 'staticmethod' and not decl.has_vararg and not decl.has_kwarg and not decl.kwonly_names and not mfn.args.defaults and not mfn.args.posonlyargs:
                lam_p = ', '.join(decl.param_names)
                attrs[decl.name] = f'lambda {lam_p}: {decl.return_expr_src}' if lam_p else f'lambda: {decl.return_expr_src}'
                continue
            triv[decl.name] = decl
            method_nodes[decl.name] = mfn
            continue
        if len(body_meths) >= _MAX_BODY_METHODS_PER_LEAF:
            return None
        if (bdecl := _extract_dispatchable_method_decl(mfn, source, source_lines, allow_classmethod=True, allow_staticmethod=True, allow_super=True, leaf_class_name=cls_node.name)) is None:
            return None
        body_meths[bdecl.name] = bdecl
        method_nodes[bdecl.name] = mfn
    if not attrs and not triv and not body_meths and not extra_bases and not uses_df:
        return None
    return (attrs, attr_types, triv, body_meths, method_nodes, tuple(extra_bases))


def is_family_instance_leaf_ast_compatible(
    cls_node: ast.ClassDef,
    source: str,
    base_simple_name_str: str,
    *,
    uses_df: bool = False,
    allow_extra_caps: bool = False,
) -> bool:
    return _is_callable_leaf_body_ok(cls_node, source, base_simple_name_str, uses_df=uses_df, allow_extra_caps=allow_extra_caps) is not None


def _base_classmethods_reading_attrs(
    base_node: ast.ClassDef,
    collapsed_names: frozenset[str],
) -> list[tuple[str, ast.FunctionDef | ast.Assign]]:
    hits: list[tuple[str, ast.FunctionDef | ast.Assign]] = []
    for st in base_node.body:
        if isinstance(st, ast.FunctionDef):
            if st.name in _DF_API_NAMES or st.name.startswith('__'):
                continue
            if not any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list) or not st.args.args:
                continue
            cls_param = st.args.args[0].arg
            if any(isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == cls_param and node.attr in collapsed_names for node in ast.walk(st)):
                hits.append((st.name, st))
        elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            aname = st.targets[0].id
            if aname in _DF_API_NAMES or aname.startswith('__'):
                continue
            if isinstance(st.value, ast.Call) and name_id(st.value.func) == 'classmethod' and len(st.value.args) == 1 and isinstance(st.value.args[0], ast.Lambda) and st.value.args[0].args.args:
                lam = st.value.args[0]
                cls_param = lam.args.args[0].arg
                if any(isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == cls_param and node.attr in collapsed_names for node in ast.walk(lam)):
                    hits.append((aname, st))
    return hits


def _base_direct_classmethod_call_hit(
    snapshot: CodemodSourceSnapshot,
    base_name: str,
    base_file_path: str,
    base_node_id: int,
    cm_names: frozenset[str],
) -> tuple[str, int, str] | None:
    if not cm_names:
        return None
    for parsed in _snapshot_modules_by_token(snapshot).get(base_name, ()):
        tree = parsed.syntax_index.module
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == base_name and node.attr in cm_names:
                return (parsed.file_path, node.lineno, node.attr)
    return None


def _fi_modules_by_mention(snapshot: CodemodSourceSnapshot) -> Mapping[str, tuple[str, ...]]:
    return snapshot.retained_operation_derivation(
        ('fi_modules_by_mention',),
        lambda: {k: tuple(m.file_path for m in ms) for k, ms in _snapshot_modules_by_token(snapshot).items()},
    )


def _scan_and_rewrite_instance_leaf_refs(
    tree: ast.AST,
    *,
    active_names: frozenset[str],
    excluded_class_ids: frozenset[int],
    base_name: str,
    has_wire_value: bool,
) -> tuple[dict[str, str], dict[str, list[_TextSpanEdit]], set[str], set[str]]:
    unsafe_by_leaf: dict[str, str] = {}
    spans_by_leaf: dict[str, list[_TextSpanEdit]] = defaultdict(list)
    base_imp_leaves: set[str] = set()
    referenced: set[str] = set()
    ann_depth = 0

    def _visit_ann(node: ast.AST | None) -> None:
        nonlocal ann_depth
        if node is None:
            return
        ann_depth += 1
        _visit(node)
        ann_depth -= 1

    def _visit(node: ast.AST) -> None:
        if id(node) in excluded_class_ids:
            return
        match node:
            case ast.Import() | ast.ImportFrom():
                return
            case ast.Assign(targets=[ast.Name(id='__all__')]):
                return
            case ast.ClassDef():
                for b in node.bases:
                    if (bn := name_id(b)) in active_names:
                        unsafe_by_leaf.setdefault(bn, f'class `{node.name}` at line {node.lineno} subclasses `{bn}`.')
                for dec in node.decorator_list:
                    _visit(dec)
                for kw in node.keywords:
                    _visit(kw.value)
                for st in node.body:
                    _visit(st)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list:
                    _visit(dec)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *variadic_parameters(node.args)):
                    for ann in declared_annotations(arg):
                        _visit_ann(ann)
                for ret in declared_annotations(node):
                    _visit_ann(ret)
                for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)):
                    _visit(d)
                for st in node.body:
                    _visit(st)
            case ast.AnnAssign():
                _visit(node.target)
                _visit_ann(node.annotation)
                for v in optional_values(node):
                    _visit(v)
            case ast.TypeAlias():
                _visit_ann(node.value)
            case ast.Call():
                fn_name = name_id(node.func)
                if fn_name in active_names:
                    if node.args or node.keywords:
                        unsafe_by_leaf.setdefault(fn_name, f'`{fn_name}(...)` at line {node.lineno} is constructed with arguments; use `collapse-hollow-subclasses` or `collapse-stateful-leaves-to-enum`.')
                        return
                    referenced.add(fn_name)
                    return
                if fn_name == 'issubclass':
                    for arg in node.args:
                        for sub in ast.walk(arg):
                            if isinstance(sub, ast.Name) and sub.id in active_names:
                                unsafe_by_leaf.setdefault(sub.id, f'`issubclass(..., {sub.id})` at line {node.lineno} requires `{sub.id}` to remain a class.')
                elif fn_name == 'isinstance' and len(node.args) == 2:
                    if (an := name_id(node.args[1])) in active_names:
                        unsafe_by_leaf.setdefault(an, f'`isinstance(..., {an})` at line {node.lineno} requires `{an}` to remain a class or use `collapse-stateful-leaves-to-enum`.')
                    for sub in ast.walk(node.args[1]):
                        if isinstance(sub, ast.Name) and sub.id in active_names:
                            unsafe_by_leaf.setdefault(sub.id, f'`isinstance(..., {sub.id})` at line {node.lineno} requires `{sub.id}` to remain a class.')
                elif not has_wire_value and isinstance(node.func, ast.Attribute) and (name_id(node.func.value) or '') in ('FieldCodec', 'Codec'):
                    for arg in node.args:
                        if (an := name_id(arg)) in active_names:
                            unsafe_by_leaf.setdefault(an, f'`{ast.unparse(node.func)}({an})` at line {node.lineno} passes `{an}` to codec.')
                visit_children(node, _visit)
            case ast.MatchClass():
                if (cn := name_id(node.cls)) in active_names:
                    unsafe_by_leaf.setdefault(cn, f'`match` class pattern `{cn}` at line {node.lineno} requires a class.')
                visit_children(node, _visit)
            case ast.Name(id=ident) if ident in active_names:
                if not is_load_context(node.ctx):
                    unsafe_by_leaf.setdefault(ident, f'`{ident}` is rebound at line {node.lineno}.')
                    return
                if ann_depth > 0:
                    base_imp_leaves.add(ident)
                    spans_by_leaf[ident].append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(ident), base_name))
                referenced.add(ident)
            case _:
                visit_children(node, _visit)

    _visit(tree)
    return (unsafe_by_leaf, spans_by_leaf, base_imp_leaves, referenced)


@dataclass(frozen=True, kw_only=True)
class CollapseFamilyToInstancesOperation(SubclassTargetedDynamicLoweringOperation):

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]
        index = snapshot.overlap_class_index
        verdicts = snapshot.class_overlap_verdicts
        try:
            linearized_mro = tuple(verdicts.linearized(base.symbol))
        except (ValueError, NeedsInput) as error:
            raise NeedsInput(f'`{base.qualname}` has no proved MRO: {error}', NeededInput.PROOF) from error

        uses_df = False
        has_df_root_anc = False
        df_root_cls: OverlapClass | None = None
        ar_root_cls: OverlapClass | None = None
        ar_registry_key: str = ''
        has_wire_value = False
        has_register_kind = False
        has_register_instance = False
        has_existing_register = False
        has_existing_call = False
        has_dc_in_mro = False
        registered_sources_anc: OverlapClass | None = None
        schema_inspected_anc: str = ''

        subclasses_dunder_ancs: list[str] = []
        for sym in linearized_mro:
            anc_leaf = sym.rsplit('.', 1)[-1]
            if sym in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic'):
                continue
            if anc_leaf in _DECLARED_FAMILY_NAMES:
                uses_df = True
                continue
            if anc_leaf == 'WireValue' or anc_leaf == 'ValueFamily':
                has_wire_value = True
                if anc_leaf == 'ValueFamily':
                    has_existing_register = True
                    has_existing_call = True
            NeedsInput.fail_if(anc_leaf in _BLOCKED_BASE_NAMES and anc_leaf != 'AutoRegisterMeta', f'`{base.qualname}` inherits `{anc_leaf}` and cannot collapse leaves to instances.', NeededInput.PROOF)
            if (anc_facts := index.classes_by_symbol.get(sym)) is not None:
                anc_cls = OverlapClass.for_symbol(snapshot, sym)
                if _has_dataclass_decorator(anc_cls.node):
                    has_dc_in_mro = True
                if '__call__' in anc_facts.method_names:
                    has_existing_call = True
                anc_body_assign_names = {t.id for st_d in anc_cls.node.body if isinstance(st_d, ast.Assign) for t in st_d.targets if isinstance(t, ast.Name)} | {st_d.target.id for st_d in anc_cls.node.body if isinstance(st_d, ast.AnnAssign) and isinstance(st_d.target, ast.Name)}
                if 'register_kind' in anc_facts.method_names or 'register_kind' in anc_body_assign_names:
                    has_register_kind = True
                    has_existing_register = True
                elif 'register_instance' in anc_facts.method_names or 'register_instance' in anc_body_assign_names:
                    has_register_instance = True
                    has_existing_register = True
                elif 'register' in anc_facts.method_names or 'register' in anc_body_assign_names:
                    has_existing_register = True
                if ('registered_sources' in anc_facts.method_names or 'registered_sources' in anc_body_assign_names) and '_declarations' in anc_body_assign_names:
                    registered_sources_anc = anc_cls
                for hook in ('__init__', '__new__'):
                    if hook in anc_facts.method_names:
                        raise NeedsInput(f'`{anc_facts.qualname}.{hook}` defines a custom constructor; cannot convert `{base.qualname}` leaves to dataclass instances.', NeededInput.PROOF)
                if _node_accesses_subclasses_dunder(anc_cls.node):
                    subclasses_dunder_ancs.append(anc_cls.qualname)
                if not schema_inspected_anc and anc_leaf not in ('ValueFamily', 'WireValue'):
                    for _sn in ast.walk(anc_cls.node):
                        if isinstance(_sn, ast.Call):
                            if isinstance(_sn.func, ast.Attribute) and (name_id(_sn.func.value) or '') in ('FieldCodec', 'Codec') and _sn.func.attr in ('encode', 'decode', 'value_schema', 'schema_for'):
                                schema_inspected_anc = anc_cls.qualname
                                break
                            _fn_s = name_id(_sn.func) or ''
                            if _fn_s in ('fields', 'asdict', 'astuple') and _sn.args and (name_id(_sn.args[0]) or '') in ('cls', 'self'):
                                schema_inspected_anc = anc_cls.qualname
                                break
                            if isinstance(_sn.func, ast.Attribute) and (name_id(_sn.func.value) or '') == 'dataclasses' and _sn.func.attr in ('fields', 'asdict', 'astuple') and _sn.args and (name_id(_sn.args[0]) or '') in ('cls', 'self'):
                                schema_inspected_anc = anc_cls.qualname
                                break
                if any(isinstance(s, ast.FunctionDef) and s.name == '__init_subclass__' for s in anc_cls.node.body):
                    if not (anc_leaf in _DECLARED_FAMILY_NAMES or anc_leaf == 'ValueFamily' or _ancestor_init_subclass_is_non_enumerating(snapshot, sym, allow_cls_key_table=False)):
                        raise NeedsInput(f'`{anc_cls.qualname}` defines enumerating `__init_subclass__`; cannot collapse leaves to instances.', NeededInput.PROOF)
                if anc_facts.declares_autoregister_meta:
                    ar_root_cls = anc_cls
                if not ar_registry_key:
                    for st_rk in anc_cls.node.body:
                        if isinstance(st_rk, ast.Assign) and len(st_rk.targets) == 1 and isinstance(st_rk.targets[0], ast.Name) and st_rk.targets[0].id == '__registry_key__' and isinstance(st_rk.value, ast.Constant) and isinstance(st_rk.value.value, str) and st_rk.value.value:
                            ar_registry_key = st_rk.value.value
                            break
                is_df_root_here = False
                for rb in anc_facts.declared_base_names:
                    rleaf = rb.rsplit('.', 1)[-1]
                    if rleaf in _DECLARED_FAMILY_NAMES:
                        uses_df = True
                        if sym != base.symbol:
                            has_df_root_anc = True
                            is_df_root_here = True
                    elif rleaf in ('WireValue', 'ValueFamily'):
                        has_wire_value = True
                        if rleaf == 'ValueFamily':
                            has_existing_register = True
                            has_existing_call = True
                if sym != base.symbol and any(kw.arg == 'affix' for kw in anc_cls.node.keywords):
                    has_df_root_anc = True
                    is_df_root_here = True
                if is_df_root_here:
                    df_root_cls = anc_cls
            else:
                if (anc_ext := verdicts.ancestor(sym)) is not None:
                    for rb in anc_ext.declared_base_names:
                        if rb.rsplit('.', 1)[-1] in _DECLARED_FAMILY_NAMES:
                            uses_df = True

        uses_autoreg = (ar_root_cls is not None and bool(ar_registry_key) and not uses_df and not has_register_kind)
        has_mastery_guarded = any(s.rsplit('.', 1)[-1] == 'MasteryGuarded' for s in linearized_mro)
        uses_reg_sources = (
            registered_sources_anc is not None
            and not has_existing_register
        )
        if subclasses_dunder_ancs and not has_register_kind and not has_existing_register and not uses_reg_sources:
            raise NeedsInput(f'`{subclasses_dunder_ancs[0]}` calls `.__subclasses__()`; collapsing leaves to instances would break discovery.', NeededInput.PROOF)

        if not (uses_df or has_existing_register or uses_autoreg or uses_reg_sources):
            if (reg_ref := _registered_family_refusal_reason(snapshot, base, allow_declared_family=True, allow_value_family=True)):
                raise NeedsInput(reg_ref, NeededInput.SOURCE_CHANGE)
        if (open_ref := _open_extension_ancestor_refusal_reason(snapshot, base)):
            raise NeedsInput(open_ref, NeededInput.SOURCE_CHANGE)
        if (kw_ref := _class_keyword_refusal_reason(base.node, allow_standard_metaclass=True, allow_declared_name=uses_df, allow_autoregister_meta=uses_autoreg)):
            raise NeedsInput(f'`{base.qualname}` {kw_ref}', NeededInput.PROOF)

        all_direct_syms = sorted(
            (sym for sym in index.children_by_symbol.get(base.symbol, ()) if sym != base.symbol and sym in index.classes_by_symbol),
            key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line),
        )
        leaf_objs = (
            tuple(OverlapClass.require(snapshot, tgt) for tgt in self.subclasses)
            if self.subclasses
            else tuple(OverlapClass.for_symbol(snapshot, sym) for sym in all_direct_syms)
        )
        NeedsInput.fail_if(not leaf_objs, f'`{base.qualname}` has no leaf subclasses to collapse to instances.', NeededInput.PROOF)

        base_params = _dataclass_params_for_class(snapshot, base) if has_dc_in_mro else ()
        NeedsInput.fail_if(any(not p.has_default for p in base_params), f'`{base.qualname}` has required dataclass fields without defaults; cannot synthesize singleton instances.', NeededInput.PROOF)
        existing_param_names = frozenset(p.name for p in base_params)

        affix = ''
        if uses_df:
            for sym in linearized_mro:
                if sym in index.classes_by_symbol and (af_kw := _extract_affix_keyword(OverlapClass.for_symbol(snapshot, sym).node)):
                    affix = af_kw
                    break
        specs: list[_InstanceLeafSpec] = []
        attr_order: list[str] = []
        attr_types: dict[str, str] = {}
        triv_order: list[str] = []
        body_order: list[str] = []
        attach_extra_caps = has_register_kind or uses_df or uses_autoreg
        allow_extra_caps = True
        base_mro_set = frozenset(linearized_mro)
        mention_idx_pre = _snapshot_modules_by_token(snapshot)
        last_leaf_err = ''
        for leaf in leaf_objs:
            if index.descendant_symbols(leaf.symbol):
                last_leaf_err = f'Leaf `{leaf.qualname}` has subclasses.'
                continue
            if leaf.facts.is_abstract:
                last_leaf_err = f'Leaf `{leaf.qualname}` is abstract.'
                continue
            reg_l = _registered_family_refusal_reason(snapshot, leaf, allow_declared_family=True, allow_value_family=has_existing_register, allow_autoregister=uses_autoreg)
            open_l = _open_extension_ancestor_refusal_reason(snapshot, leaf)
            if reg_l or open_l:
                last_leaf_err = reg_l or open_l
                continue
            leaf_parsed = parsed_by_path[leaf.file_path]
            if (sr := _string_import_refusal_reason(snapshot, leaf_parsed.module_name, leaf.facts.simple_name)):
                last_leaf_err = sr
                continue
            extracted = _is_callable_leaf_body_ok(leaf.node, leaf_parsed.source, base.facts.simple_name, uses_df=uses_df or has_existing_register or uses_autoreg or uses_reg_sources, allow_extra_caps=allow_extra_caps)
            if extracted is None:
                last_leaf_err = f'Leaf `{leaf.qualname}` is not a pure-data / 1-3 method leaf.'
                continue
            lattrs, ltypes, ltriv, lbody, lmnodes, lextras = extracted
            extra_err = ''
            folded_mixin_methods: dict[str, tuple[str, _BodyMethodDecl]] = {}
            if lextras:
                leaf_base_src_by_simple = {base_simple_name(b): ast.unparse(b) for b in leaf.node.bases}
                for eb_sym in leaf.facts.resolved_base_symbols:
                    if eb_sym == base.symbol:
                        continue
                    eb_direct_facts = index.classes_by_symbol.get(eb_sym)
                    eb_direct_src = leaf_base_src_by_simple.get(eb_direct_facts.simple_name, eb_direct_facts.simple_name) if eb_direct_facts is not None else ''
                    try:
                        eb_mro = tuple(verdicts.linearized(eb_sym))
                    except (ValueError, NeedsInput):
                        eb_mro = (eb_sym,)
                    for anc_eb in reversed(eb_mro):
                        if anc_eb in base_mro_set or anc_eb in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic'):
                            continue
                        eb_facts = index.classes_by_symbol.get(anc_eb)
                        if eb_facts is None:
                            extra_err = f'Leaf `{leaf.qualname}` inherits external base `{anc_eb}`; only local marker/data mixins can pass via `capabilities=`.'
                            break
                        if not attach_extra_caps:
                            enm_fi = eb_facts.simple_name
                            if any(
                                isinstance(n_t, ast.Call)
                                and ((name_id(n_t.func) in ('isinstance', 'issubclass') and len(n_t.args) >= 2 and any(isinstance(x_t, ast.Name) and x_t.id == enm_fi for x_t in ast.walk(n_t.args[1])))
                                     or (isinstance(n_t.func, ast.Attribute) and n_t.func.attr in ('members_with', 'member_named', 'has_capability') and any(isinstance(x_t, ast.Name) and x_t.id == enm_fi for x_t in ast.walk(n_t))))
                                for em_fi in mention_idx_pre.get(enm_fi, ())
                                for n_t in ast.walk(em_fi.syntax_index.module)
                            ):
                                extra_err = f'Leaf `{leaf.qualname}` inherits type-tested extra base `{enm_fi}` on non-registered base `{base.qualname}`.'
                                break
                        eb_cls = OverlapClass.for_symbol(snapshot, anc_eb)
                        eb_parsed = parsed_by_path[eb_cls.file_path]
                        if eb_facts.dataclass_declaration.generates_construction:
                            eb_dc_params = _dataclass_params_for_class(snapshot, eb_cls)
                            if any(not p_eb.has_default for p_eb in eb_dc_params):
                                extra_err = f'Leaf `{leaf.qualname}` inherits dataclass mixin `{eb_facts.simple_name}` with required fields; cannot fold.'
                                break
                        if any(m in ('__init__', '__new__', '__post_init__', '__call__') for m in eb_facts.method_names):
                            extra_err = f'Leaf `{leaf.qualname}` inherits behavioral mixin `{eb_facts.simple_name}`; only marker/data capabilities can pass via `capabilities=`.'
                            break
                        eb_body = _extract_class_body_attrs(eb_cls.node, eb_parsed.source)
                        if eb_body.unsupported_reason:
                            extra_err = f'Leaf `{leaf.qualname}` inherits unsupported mixin `{eb_facts.simple_name}`; cannot fold into `capabilities=`.'
                            break
                        if eb_body.methods:
                            if not eb_direct_src or len(eb_body.methods) > 8:
                                extra_err = f'Leaf `{leaf.qualname}` inherits behavioral mixin `{eb_facts.simple_name}`; only marker/data capabilities can pass via `capabilities=`.'
                                break
                            eb_src_lines = eb_parsed.source.splitlines()
                            for em_fn in eb_body.methods:
                                if not isinstance(em_fn, ast.FunctionDef):
                                    extra_err = f'Leaf `{leaf.qualname}` inherits unsupported mixin method `{eb_facts.simple_name}.{getattr(em_fn, "name", "?")}`.'
                                    break
                                if _fn_is_abstract(em_fn):
                                    if em_fn.name in ltriv or em_fn.name in lbody or em_fn.name in folded_mixin_methods or any((af_m := index.classes_by_symbol.get(ms)) is not None and em_fn.name in af_m.method_names for ms in linearized_mro):
                                        continue
                                    extra_err = f'Leaf `{leaf.qualname}` inherits unsupported mixin method `{eb_facts.simple_name}.{em_fn.name}`.'
                                    break
                                if em_fn.name.startswith('__') and em_fn.name.endswith('__'):
                                    if em_fn.name == '__init_subclass__' and _ancestor_init_subclass_is_non_enumerating(snapshot, anc_eb):
                                        continue
                                    extra_err = f'Leaf `{leaf.qualname}` inherits dunder mixin method `{eb_facts.simple_name}.{em_fn.name}`.'
                                    break
                                is_cm = any(_decorator_leaf_name(d) == 'classmethod' for d in em_fn.decorator_list)
                                ebd = _extract_dispatchable_method_decl(em_fn, eb_parsed.source, eb_src_lines, allow_classmethod=True, allow_staticmethod=True, allow_super=False)
                                if ebd is None:
                                    extra_err = f'Leaf `{leaf.qualname}` inherits behavioral mixin `{eb_facts.simple_name}` with non-dispatchable method `{em_fn.name}`.'
                                    break
                                if is_cm:
                                    ref_expr = f'{eb_direct_src}.{em_fn.name}.__func__'
                                elif ebd.kind == 'property':
                                    ref_expr = f'{eb_direct_src}.{em_fn.name}.fget'
                                else:
                                    ref_expr = f'{eb_direct_src}.{em_fn.name}'
                                folded_mixin_methods[em_fn.name] = (ref_expr, ebd)
                            if extra_err:
                                break
                        for eb_aname in eb_body.attr_order:
                            if eb_aname not in eb_body.attr_values or not eb_body.attr_is_pure.get(eb_aname, False):
                                extra_err = f'Leaf `{leaf.qualname}` inherits non-constant mixin attr `{eb_facts.simple_name}.{eb_aname}`.'
                                break
                            if eb_aname not in lattrs:
                                val_node = eb_body.attr_nodes.get(eb_aname)
                                use_val = eb_body.attr_values[eb_aname]
                                if val_node is not None and eb_cls.file_path != leaf.file_path:
                                    try:
                                        ast.literal_eval(val_node)
                                    except (ValueError, SyntaxError):
                                        if eb_direct_src:
                                            use_val = f'{eb_direct_src}.{eb_aname}'
                                        else:
                                            extra_err = f'Leaf `{leaf.qualname}` inherits cross-file non-literal mixin attr `{eb_facts.simple_name}.{eb_aname}`.'
                                            break
                                lattrs[eb_aname] = use_val
                                if eb_aname not in ltypes and (at := eb_body.attr_annotations.get(eb_aname, '')):
                                    ltypes[eb_aname] = at
                        if extra_err:
                            break
                    if extra_err:
                        break
            if extra_err:
                last_leaf_err = extra_err
                continue
            for own_m in (*ltriv, *lbody):
                folded_mixin_methods.pop(own_m, None)
            dname = _extract_declared_name(leaf.node, leaf.facts.simple_name, affix, _extract_class_body_attrs(leaf.node, leaf_parsed.source, lower_descriptor_properties=True)) if uses_df else leaf.facts.simple_name
            specs.append(_InstanceLeafSpec(cls_obj=leaf, module_name=leaf_parsed.module_name, declared_name=dname, class_attrs=lattrs, class_attr_types=ltypes, trivial_methods=ltriv, extra_marker_bases=lextras if attach_extra_caps else (), body_methods=lbody, method_nodes=lmnodes, mixin_method_refs=folded_mixin_methods))
        if not specs:
            raise NeedsInput(last_leaf_err or f'`{base.qualname}` has no eligible leaf subclasses to collapse to instances.', NeededInput.PROOF)

        # Per-leaf reference scan BEFORE computing attr/method orders so 1 unsafe leaf never kills the whole family!
        specs_by_name = {sp.simple_name: sp for sp in specs}
        dropped_by_mod: dict[str, set[str]] = defaultdict(set)
        for sp in specs:
            dropped_by_mod[sp.module_name].add(sp.simple_name)
        frozen_dropped = {m: frozenset(ns) for m, ns in dropped_by_mod.items()}
        all_leaf_names = frozenset(specs_by_name)
        mention_idx = _fi_modules_by_mention(snapshot)
        cand_ref_files = {base.file_path, *(sp.cls_obj.file_path for sp in specs)}
        for lname in all_leaf_names:
            cand_ref_files.update(mention_idx.get(lname, ()))
        unsafe_leaf_reasons: dict[str, str] = {}
        raw_ref_scans: list[tuple[ParsedModule, dict[str, list[_TextSpanEdit]], set[str], set[str]]] = []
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
            u_map, sp_by_leaf, bimp_leaves, refd_leaves = _scan_and_rewrite_instance_leaf_refs(tree_mod, active_names=frozenset(active), excluded_class_ids=excl, base_name=base.facts.simple_name, has_wire_value=has_wire_value)
            for lname, ureason in u_map.items():
                unsafe_leaf_reasons.setdefault(lname, f'`{parsed.file_path}`: {ureason}')
            if sp_by_leaf or bimp_leaves or refd_leaves:
                raw_ref_scans.append((parsed, sp_by_leaf, bimp_leaves, refd_leaves))
        if unsafe_leaf_reasons:
            surviving = [sp for sp in specs if sp.simple_name not in unsafe_leaf_reasons]
            if not surviving:
                raise NeedsInput(next(iter(unsafe_leaf_reasons.values())), NeededInput.PROOF)
            specs = surviving
        surviving_names = frozenset(sp.simple_name for sp in specs)
        is_full_collapse = len(specs) == len(all_direct_syms)
        per_module_spans: dict[str, tuple[ParsedModule, list[_TextSpanEdit], bool, set[str]]] = {}
        all_referenced_leaves: set[str] = set()
        for parsed, sp_by_leaf, bimp_leaves, refd_leaves in raw_ref_scans:
            kept_refd = refd_leaves & surviving_names
            all_referenced_leaves.update(kept_refd)
            kept_edits = [ed for ln, eds in sp_by_leaf.items() if ln in surviving_names for ed in eds]
            need_bimp = bool(bimp_leaves & surviving_names)
            if kept_edits or need_bimp:
                per_module_spans[parsed.file_path] = (parsed, kept_edits, need_bimp, kept_refd)
        for sp in specs:
            for aname in sp.class_attrs:
                if aname not in attr_order:
                    attr_order.append(aname)
                if aname not in attr_types and aname in sp.class_attr_types:
                    attr_types[aname] = sp.class_attr_types[aname]
            for mname in sp.trivial_methods:
                if mname not in triv_order:
                    triv_order.append(mname)
            for mname in sp.body_methods:
                if mname not in body_order:
                    body_order.append(mname)
            for mname in sp.mixin_method_refs:
                if mname not in body_order:
                    body_order.append(mname)

        base_fn_by_name = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
        base_abs_assign_by_name: dict[str, ast.Assign] = {}
        base_lambda_by_name: dict[str, tuple[ast.Assign, ast.Lambda, str]] = {}
        base_desc_props: dict[str, tuple[ast.stmt, TrivialReturnMethodDecl]] = {}
        for st in base.node.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                tname = st.targets[0].id
                if isinstance(st.value, ast.Call) and _decorator_leaf_name(st.value.func) == 'abstractmethod':
                    base_abs_assign_by_name[tname] = st
                elif isinstance(st.value, ast.Lambda):
                    base_lambda_by_name[tname] = (st, st.value, 'method')
                elif isinstance(st.value, ast.Call) and name_id(st.value.func) == 'classmethod' and len(st.value.args) == 1 and isinstance(st.value.args[0], ast.Lambda):
                    base_lambda_by_name[tname] = (st, st.value.args[0], 'classmethod')
                elif (dp := extract_descriptor_property_decl(tname, st.value, base_parsed.source)) is not None:
                    base_desc_props[tname] = (st, dp)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                if (dp := extract_descriptor_property_decl(st.target.id, st.value, base_parsed.source)) is not None:
                    base_desc_props[st.target.id] = (st, dp)

        anc_concrete_methods: set[str] = set()
        seen_concrete_mro: set[str] = set()
        unimpl_abstract: set[str] = set()
        for sym in linearized_mro:
            if (af := index.classes_by_symbol.get(sym)) is None:
                continue
            ac = OverlapClass.for_symbol(snapshot, sym)
            ac_src = parsed_by_path[ac.file_path].source
            for st in ac.node.body:
                if isinstance(st, ast.FunctionDef):
                    if _fn_is_abstract(st):
                        if st.name not in seen_concrete_mro:
                            unimpl_abstract.add(st.name)
                    else:
                        seen_concrete_mro.add(st.name)
                        if sym != base.symbol:
                            anc_concrete_methods.add(st.name)
                elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and _decorator_leaf_name(st.value.func) == 'abstractmethod':
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in seen_concrete_mro:
                            unimpl_abstract.add(tgt.id)
                elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    tname = st.targets[0].id
                    is_conc_lam = isinstance(st.value, ast.Lambda) or (isinstance(st.value, ast.Call) and name_id(st.value.func) in ('classmethod', 'staticmethod') and len(st.value.args) == 1 and isinstance(st.value.args[0], ast.Lambda))
                    if is_conc_lam or extract_descriptor_property_decl(tname, st.value, ac_src) is not None:
                        seen_concrete_mro.add(tname)
                        if sym != base.symbol:
                            anc_concrete_methods.add(tname)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    if extract_descriptor_property_decl(st.target.id, st.value, ac_src) is not None:
                        seen_concrete_mro.add(st.target.id)
                        if sym != base.symbol:
                            anc_concrete_methods.add(st.target.id)

        # Any method that has BOTH trivial and multi-stmt implementations across leaves stays unified under body_order (called via _fn_mname(self, ...))
        triv_only_order = [m for m in triv_order if m not in body_order]
        NeedsInput.fail_if(
            bool(triv_only_order or body_order or any(sp.mixin_method_refs for sp in specs)),
            f'`{base.qualname}` leaves define behavioral methods; anti-unify in `collapse-family-to-spec-table` or keep nominal instead of emitting `_fn_*` fields.',
            NeededInput.PROOF,
        )
        collapsed_names = frozenset((*attr_order, *triv_only_order, *body_order, *(('declared_name',) if uses_df else ())))
        cm_reading_hits = _base_classmethods_reading_attrs(base.node, collapsed_names)
        cm_triv_names: list[str] = []
        triv_meta: dict[str, tuple[TrivialReturnMethodDecl, bool, bool, bool]] = {}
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

        for aname in attr_order:
            if aname in base_fn_by_name or aname in seen_concrete_mro or aname in unimpl_abstract:
                raise NeedsInput(f'`{base.qualname}.{aname}` is already declared as a method/property; cannot inject a colliding dataclass field.', NeededInput.PROOF)
        reused_fn_methods: dict[str, tuple[bool, bool]] = {}
        for mname in (*triv_only_order, *body_order):
            if f'_fn_{mname}' in existing_param_names:
                bfn_ex = base_fn_by_name.get(mname) or next(
                    (st_m for sym_m in linearized_mro[1:] if sym_m in index.classes_by_symbol for st_m in OverlapClass.for_symbol(snapshot, sym_m).node.body if isinstance(st_m, ast.FunctionDef) and st_m.name == mname),
                    None,
                )
                found_ex = False
                called_ex = False
                recv_ex = False
                if bfn_ex is not None and bfn_ex.args.args:
                    r_ex = bfn_ex.args.args[0].arg
                    sl_ex = f'_fn_{mname}'
                    for sub_ex in ast.walk(bfn_ex):
                        if isinstance(sub_ex, ast.Call) and isinstance(sub_ex.func, ast.Attribute) and sub_ex.func.attr == sl_ex and isinstance(sub_ex.func.value, ast.Name) and sub_ex.func.value.id == r_ex:
                            found_ex = True
                            called_ex = True
                            if sub_ex.args and isinstance(sub_ex.args[0], ast.Name) and sub_ex.args[0].id == r_ex:
                                recv_ex = True
                        elif isinstance(sub_ex, ast.Attribute) and sub_ex.attr == sl_ex and isinstance(sub_ex.value, ast.Name) and sub_ex.value.id == r_ex:
                            found_ex = True
                if not found_ex:
                    raise NeedsInput(f'`{base.qualname}` already declares `_fn_{mname}` from an earlier collapse; skip re-dispatching `{mname}`.', NeededInput.PROOF)
                if mname in body_order and not called_ex:
                    raise NeedsInput(f'`{base.qualname}` already declares `_fn_{mname}` from an earlier collapse; skip re-dispatching `{mname}`.', NeededInput.PROOF)
                if mname in body_order and not recv_ex:
                    uses_self_any = False
                    for sp_chk in specs:
                        bd_chk = sp_chk.body_methods.get(mname)
                        if bd_chk is not None and bd_chk.kind != 'staticmethod' and bd_chk.recv_name:
                            if any(isinstance(sub_r, ast.Name) and sub_r.id == bd_chk.recv_name for bn_r in bd_chk.body_nodes for sub_r in ast.walk(bn_r)):
                                uses_self_any = True
                                break
                        elif mname in sp_chk.mixin_method_refs:
                            uses_self_any = True
                            break
                        elif mname in sp_chk.trivial_methods and sp_chk.trivial_methods[mname].uses_recv:
                            uses_self_any = True
                            break
                    if uses_self_any:
                        raise NeedsInput(f'`{base.qualname}` already declares `_fn_{mname}` from an earlier collapse; skip re-dispatching `{mname}`.', NeededInput.PROOF)
                reused_fn_methods[mname] = (called_ex, recv_ex)
        for mname in triv_only_order:
            defining = [sp.trivial_methods[mname] for sp in specs if mname in sp.trivial_methods]
            first_d = defining[0]
            NeedsInput.fail_if(any((d.kind == 'property') != (first_d.kind == 'property') for d in defining), f'Trivial method `{mname}` mixes `@property` and non-property across leaves of `{base.qualname}`.', NeededInput.PROOF)
            def _triv_arity_key(d: TrivialReturnMethodDecl) -> tuple[bool, int, tuple[str, ...], bool, bool, bool]:
                return (d.kind == 'property', len(d.param_names), d.kwonly_names, d.has_vararg, d.has_kwarg, d.is_void_expr)
            triv_variadic = first_d.kind != 'property' and any(_triv_arity_key(d) != _triv_arity_key(first_d) for d in defining)
            all_def_t = len(defining) == len(specs)
            bfn = base_fn_by_name.get(mname)
            blam = base_lambda_by_name.get(mname)
            if (bfn is not None and any(_decorator_leaf_name(d) == 'staticmethod' for d in bfn.decorator_list)) or (blam is not None and blam[2] == 'staticmethod'):
                raise NeedsInput(f'`{base.qualname}.{mname}` is a `@staticmethod`; cannot convert to instance `_fn_{mname}` dispatch.', NeededInput.PROOF)
            base_is_concrete_t = (bfn is not None and not _fn_is_abstract(bfn)) or blam is not None or mname in base_desc_props
            if not all_def_t:
                if not base_is_concrete_t and mname not in anc_concrete_methods and mname in unimpl_abstract:
                    raise NeedsInput(f'Abstract method `{mname}` is missing on some leaves of `{base.qualname}` and has no concrete base default.', NeededInput.PROOF)
            if (bfn is not None and any(_decorator_leaf_name(d) == 'classmethod' for d in bfn.decorator_list)) or (blam is not None and blam[2] == 'classmethod'):
                cm_triv_names.append(mname)
            any_recv = any(d.uses_recv for d in defining) or triv_variadic
            refs_sibling_leaf = any(isinstance(sub, ast.Name) and sub.id in surviving_names for d in defining for sub in ast.walk(d.return_expr_node))
            all_const_t = False if (triv_variadic or refs_sibling_leaf) else all(d.is_constant_value and not (isinstance(d.return_expr_node, ast.Constant) and d.return_expr_node.value is None) for d in defining)
            if (reused_i := reused_fn_methods.get(mname)) is not None:
                c_r, rv_r = reused_i
                if not c_r and not all_const_t:
                    raise NeedsInput(f'`{base.qualname}` already declares constant `_fn_{mname}`; cannot pass callable leaf override.', NeededInput.PROOF)
                all_const_t = not c_r
                any_recv = rv_r
            rep = merge_base_method_signature(bfn, first_d, base_parsed.source, force_uses_recv=any_recv) if (bfn is not None and not triv_variadic) else replace(first_d, uses_recv=any_recv)
            triv_meta[mname] = (rep, all_def_t and not base_is_concrete_t and mname not in anc_concrete_methods, all_const_t, triv_variadic)

        body_meta: dict[str, tuple[_BodyMethodDecl, bool, ast.FunctionDef | None, bool]] = {}
        for mname in body_order:
            defining_b = [sp.body_methods[mname] if mname in sp.body_methods else sp.mixin_method_refs[mname][1] for sp in specs if mname in sp.body_methods or mname in sp.mixin_method_refs]
            first_bd = defining_b[0]
            NeedsInput.fail_if(any((d.kind == 'property') != (first_bd.kind == 'property') for d in defining_b), f'Method `{mname}` mixes `@property` and non-property across leaves of `{base.qualname}`.', NeededInput.PROOF)
            def _body_arity_key(d: _BodyMethodDecl) -> tuple[bool, int, tuple[str, ...], bool, bool]:
                return (d.kind == 'property', len(d.param_names), d.kwonly_names, d.has_vararg, d.has_kwarg)
            body_variadic = first_bd.kind != 'property' and any(_body_arity_key(d) != _body_arity_key(first_bd) for d in defining_b)
            for sp in specs:
                if mname in sp.trivial_methods and mname not in sp.body_methods and mname not in sp.mixin_method_refs:
                    td = sp.trivial_methods[mname]
                    NeedsInput.fail_if((td.kind == 'property') != (first_bd.kind == 'property'), f'Method `{mname}` mixes `@property` and non-property across leaves of `{base.qualname}`.', NeededInput.PROOF)
                    if len(td.param_names) != len(first_bd.param_names) or td.kwonly_names != first_bd.kwonly_names or td.has_vararg != first_bd.has_vararg or td.has_kwarg != first_bd.has_kwarg:
                        body_variadic = True
            all_def_b = all(mname in sp.body_methods or mname in sp.trivial_methods or mname in sp.mixin_method_refs for sp in specs)
            bfn_b = base_fn_by_name.get(mname)
            blam_b = base_lambda_by_name.get(mname)
            if (bfn_b is not None and any(_decorator_leaf_name(d) == 'staticmethod' for d in bfn_b.decorator_list)) or (blam_b is not None and blam_b[2] == 'staticmethod'):
                raise NeedsInput(f'`{base.qualname}.{mname}` is a `@staticmethod`; cannot convert to instance `_fn_{mname}` dispatch.', NeededInput.PROOF)
            base_is_concrete_b = (bfn_b is not None and not _fn_is_abstract(bfn_b)) or blam_b is not None
            if not all_def_b and not base_is_concrete_b and mname not in anc_concrete_methods and mname in unimpl_abstract:
                raise NeedsInput(f'Abstract method `{mname}` is missing on some leaves of `{base.qualname}` and has no concrete base default.', NeededInput.PROOF)
            if (bfn_b is not None and any(_decorator_leaf_name(d) == 'classmethod' for d in bfn_b.decorator_list)) or (blam_b is not None and blam_b[2] == 'classmethod'):
                cm_triv_names.append(mname)
            body_meta[mname] = (first_bd, all_def_b and not base_is_concrete_b and mname not in anc_concrete_methods, bfn_b if (bfn_b is not None and not _fn_is_abstract(bfn_b)) else None, body_variadic)

        remaining_abstract = unimpl_abstract - frozenset((*triv_only_order, *body_order))
        if remaining_abstract:
            raise NeedsInput(f'`{base.qualname}` has unimplemented abstract method(s) {sorted(remaining_abstract)}; cannot instantiate.', NeededInput.PROOF)

        # Upgrade any unoverridden ancestor @classmethod reading a collapsed attribute/method on `cls`
        # to `@_DualMethod` so calling it on a collapsed instance binds `cls = instance` (and class calls still bind `cls = Sub`).
        base_own_def_names = frozenset(base_fn_by_name) | frozenset(base_lambda_by_name) | frozenset(triv_only_order) | frozenset(body_order)
        collapsed_attr_names = set((*attr_order, *triv_only_order, *body_order, *(('declared_name',) if uses_df else ())))
        anc_cm_to_dual: list[tuple[OverlapClass, str, ast.FunctionDef | ast.Assign]] = []
        anc_seen_keys: set[tuple[str, str]] = set()
        anc_candidates: list[tuple[OverlapClass, str, str, ast.FunctionDef | ast.Assign, ast.AST]] = []
        for anc_sym in linearized_mro[1:]:
            if anc_sym not in index.classes_by_symbol:
                continue
            anc_simple = anc_sym.rsplit('.', 1)[-1]
            if anc_simple in _DECLARED_FAMILY_NAMES or anc_simple in ('ValueFamily', 'WireValue'):
                continue
            anc_cls_chk = OverlapClass.for_symbol(snapshot, anc_sym)
            for st_a in anc_cls_chk.node.body:
                if isinstance(st_a, ast.FunctionDef) and st_a.name not in _DF_API_NAMES and not st_a.name.startswith('__') and any(_decorator_leaf_name(d) == 'classmethod' for d in st_a.decorator_list) and not _fn_is_abstract(st_a):
                    if st_a.name not in base_own_def_names:
                        anc_candidates.append((anc_cls_chk, st_a.name, st_a.args.args[0].arg if st_a.args.args else 'cls', st_a, st_a))
                elif isinstance(st_a, ast.Assign) and len(st_a.targets) == 1 and isinstance(st_a.targets[0], ast.Name):
                    an_a = st_a.targets[0].id
                    if an_a not in _DF_API_NAMES and not an_a.startswith('__') and an_a not in base_own_def_names and isinstance(st_a.value, ast.Call) and name_id(st_a.value.func) == 'classmethod' and len(st_a.value.args) == 1 and isinstance(st_a.value.args[0], ast.Lambda) and st_a.value.args[0].args.args:
                        anc_candidates.append((anc_cls_chk, an_a, st_a.value.args[0].args.args[0].arg, st_a, st_a.value.args[0]))
        anc_changed = True
        while anc_changed:
            anc_changed = False
            for anc_cls_chk, an_a, cp_a, st_a, walk_a in anc_candidates:
                key_a = (anc_cls_chk.symbol, an_a)
                if key_a in anc_seen_keys:
                    continue
                if any(isinstance(sub_a, ast.Attribute) and isinstance(sub_a.value, ast.Name) and sub_a.value.id == cp_a and sub_a.attr in collapsed_attr_names for sub_a in ast.walk(walk_a)) or (uses_reg_sources and an_a in ('row_sources', 'derived_sources', 'source_tags', 'source_tag', 'context_turns_first_try_row_sources', 'source_prerequisites', 'probe_choice_readout')):
                    anc_seen_keys.add(key_a)
                    anc_cm_to_dual.append((anc_cls_chk, an_a, st_a))
                    collapsed_attr_names.add(an_a)
                    anc_changed = True

        cm_to_demote: list[tuple[str, ast.FunctionDef | ast.Assign]] = [h for h in cm_reading_hits if h[0] not in triv_meta and h[0] not in body_meta]
        cm_triv_names_set = frozenset(cm_triv_names)
        demoted_set = set((*(n for n, _ in cm_to_demote), *cm_triv_names))
        if demoted_set:
            changed = True
            while changed:
                changed = False
                for st_cm in base.node.body:
                    if isinstance(st_cm, ast.FunctionDef) and st_cm.name not in demoted_set and st_cm.name not in triv_meta and st_cm.name not in body_meta and st_cm.name not in _DF_API_NAMES and not st_cm.name.startswith('__') and any(_decorator_leaf_name(d) == 'classmethod' for d in st_cm.decorator_list):
                        cls_p = st_cm.args.args[0].arg if st_cm.args.args else 'cls'
                        if any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cls_p and n.attr in demoted_set for n in ast.walk(st_cm)):
                            cm_to_demote.append((st_cm.name, st_cm))
                            demoted_set.add(st_cm.name)
                            changed = True
                    elif isinstance(st_cm, ast.Assign) and len(st_cm.targets) == 1 and isinstance(st_cm.targets[0], ast.Name):
                        an = st_cm.targets[0].id
                        if an not in demoted_set and an not in triv_meta and an not in body_meta and an not in _DF_API_NAMES and not an.startswith('__') and isinstance(st_cm.value, ast.Call) and name_id(st_cm.value.func) == 'classmethod' and len(st_cm.value.args) == 1 and isinstance(st_cm.value.args[0], ast.Lambda) and st_cm.value.args[0].args.args:
                            lam_cm = st_cm.value.args[0]
                            cls_p = lam_cm.args.args[0].arg
                            if any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cls_p and n.attr in demoted_set for n in ast.walk(lam_cm)):
                                cm_to_demote.append((an, st_cm))
                                demoted_set.add(an)
                                changed = True
        all_demoted_cm_names = frozenset(demoted_set)
        needs_dual_method = False
        base_is_concrete_df = uses_df and not base.facts.is_abstract and not any(kw.arg == 'declared_name' and isinstance(kw.value, ast.Constant) and kw.value.value is None for kw in base.node.keywords)
        if all_demoted_cm_names:
            direct_hit = _base_direct_classmethod_call_hit(snapshot, base.facts.simple_name, base.file_path, id(base.node), all_demoted_cm_names)
            if not is_full_collapse or direct_hit is not None or base_is_concrete_df or has_df_root_anc:
                needs_dual_method = True

        reg_owner = df_root_cls if (uses_df and not has_existing_register and has_df_root_anc and df_root_cls is not None) else base
        reg_owner_is_root = reg_owner.symbol != base.symbol
        reg_owner_fn_by_name = {st.name: st for st in reg_owner.node.body if isinstance(st, ast.FunctionDef)}
        reg_owner_mro_idx = linearized_mro.index(reg_owner.symbol) if reg_owner.symbol in linearized_mro else 0
        anc_has_members = any((af := index.classes_by_symbol.get(sym)) is not None and 'members' in af.method_names for sym in linearized_mro[reg_owner_mro_idx + 1:])
        if uses_df and not has_existing_register and has_df_root_anc and df_root_cls is None:
            raise NeedsInput(f'`{base.qualname}` is a non-root `DeclaredFamily` intermediate without a local `DeclaredFamily` root to register into.', NeededInput.PROOF)
        if uses_df and not has_existing_register and ('members_with' in reg_owner_fn_by_name or 'member_named' in reg_owner_fn_by_name):
            raise NeedsInput(f'`{reg_owner.qualname}` defines custom `members_with`/`member_named`; cannot inject `_registered_instances` without overriding its custom registry.', NeededInput.PROOF)
        if uses_df and not has_existing_register and reg_owner_is_root and ('members_with' in base_fn_by_name or 'member_named' in base_fn_by_name):
            raise NeedsInput(f'`{base.qualname}` defines custom `members_with`/`member_named`; cannot inject `_registered_instances` without overriding its custom registry.', NeededInput.PROOF)
        if uses_df and not has_existing_register and (_class_has_dataclass_flag(base.node, 'slots') or _class_has_dataclass_flag(reg_owner.node, 'slots')):
            raise NeedsInput(f'`{base.qualname}` is a `slots=True` `DeclaredFamily`; cannot bind per-instance `declared_name` via `register_instance`.', NeededInput.PROOF)
        if not has_wire_value and schema_inspected_anc and (attr_order or triv_only_order or body_order or any(sp.extra_marker_bases for sp in specs) or not _has_dataclass_decorator(base.node)):
            raise NeedsInput(f'`{schema_inspected_anc}` inspects dataclass fields via `FieldCodec`/`dataclasses.fields`; injecting synthetic fields onto `{base.qualname}` would corrupt wire schema.', NeededInput.PROOF)
        if uses_df and not has_register_kind and not has_wire_value and _has_dataclass_decorator(base.node) and mention_idx.get('FieldCodec'):
            bsimple_fc = base.facts.simple_name
            for fp_fc in mention_idx.get(bsimple_fc, ()):
                pm_fc = parsed_by_path[fp_fc]
                for cls_fc in ast.walk(pm_fc.syntax_index.module):
                    if isinstance(cls_fc, ast.ClassDef) and _has_dataclass_decorator(cls_fc) and cls_fc.name != bsimple_fc:
                        for st_fc in cls_fc.body:
                            if isinstance(st_fc, ast.AnnAssign) and not _annotation_is_classvar_or_initvar(st_fc.annotation) and any(isinstance(n_fc, ast.Name) and n_fc.id == bsimple_fc for n_fc in ast.walk(st_fc.annotation)):
                                raise NeedsInput(f'`{cls_fc.name}` uses dataclass `DeclaredFamily` `{base.qualname}` as a field type; `FieldCodec` requires class members in `members_with`.', NeededInput.SOURCE_CHANGE)
        if uses_df and not has_existing_register and not _has_dataclass_decorator(base.node):
            fc_files = frozenset(mention_idx.get('FieldCodec', ()))
            touches_fc = has_wire_value or bool(fc_files & (frozenset(mention_idx.get(base.facts.simple_name, ())) | frozenset(mention_idx.get(reg_owner.facts.simple_name, ()))))
            if touches_fc:
                for st_a in base.node.body:
                    if isinstance(st_a, ast.AnnAssign) and isinstance(st_a.target, ast.Name) and st_a.target.id in attr_order:
                        ann_s = ast.unparse(st_a.annotation)
                        if 'type[' in ann_s or 'Type[' in ann_s:
                            raise NeedsInput(f'`{base.qualname}.{st_a.target.id}` has `type[...]` annotation; converting a `DeclaredFamily` with `type[...]` fields to `@dataclass` breaks `FieldCodec` wire encoding.', NeededInput.PROOF)

        used_df_apis: frozenset[str] = frozenset()
        if uses_df:
            df_tracked = frozenset({base.facts.simple_name, reg_owner.facts.simple_name, *(sp.simple_name for sp in specs)})
            if not has_wire_value and not has_register_kind and (df_hit := _find_declared_family_usage_hit(snapshot, df_tracked, allow_enum_compat_apis=True)) is not None:
                raise NeedsInput(f'`{df_hit[0]}:{df_hit[1]}` {df_hit[2]}; collapsing `{base.qualname}` leaves to instances would break class-based `DeclaredFamily` consumers.', NeededInput.PROOF)
            self_cls_apis = {n.attr for tgt_n in (base.node, reg_owner.node) for n in ast.walk(tgt_n) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ('cls', 'self')}
            used_df_apis = _collect_enum_compat_df_apis(snapshot, df_tracked) | (self_cls_apis & frozenset({'members', 'members_with', 'names', 'member_names', 'declared_names', 'by_name', 'member_named', 'recorded_member', 'decode', 'member_selected', 'external_names', 'assessment_for', 'selection_key', 'display_label', 'compact_name'}))

        # Build edits on base class
        base_start, base_end = _class_line_bounds(base.node)
        base_src_lines = base_parsed.source.splitlines()
        base_indent = ' ' * base.node.col_offset
        body_indent = base_indent + '    '
        base_is_dc = _has_dataclass_decorator(base.node)
        base_is_kw = _dataclass_field_is_kw_only(base.node)
        needs_dataclass_imp = not base_is_dc
        needs_kw_only_imp = False
        needs_classvar_imp = False
        base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
        base_bindings.collect_module(base_parsed.syntax_index.module)
        base_extra_imports: list[str] = []
        leaf_bindings_cache: dict[str, object] = {}

        def _safe_field_ann(raw_ann: str, aname: str) -> str:
            if not raw_ann:
                return 'object'
            try:
                ann_ast = ast.parse(raw_ann, mode='eval')
            except SyntaxError:
                return 'object'
            builtins_ok = frozenset({'int', 'str', 'float', 'bool', 'bytes', 'object', 'tuple', 'list', 'dict', 'set', 'frozenset', 'type', 'None', 'complex', 'slice', 'bytearray', 'memoryview'})
            needed = sorted({n.id for n in ast.walk(ann_ast) if isinstance(n, ast.Name) and n.id not in builtins_ok and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name})
            if not needed:
                return raw_ann
            harvested: list[str] = []
            for nm in needed:
                imp_line = ''
                for sp in specs:
                    if aname not in sp.class_attr_types:
                        continue
                    fp = sp.cls_obj.file_path
                    lb = leaf_bindings_cache.get(fp)
                    if lb is None:
                        lp = parsed_by_path[fp]
                        lb = _bindings_for_parsed_module(lp, lp.module_name, fp)
                        lb.collect_module(lp.syntax_index.module)
                        leaf_bindings_cache[fp] = lb
                    if nm in lb.import_stmt_by_name:
                        imp_line = lb.import_stmt_by_name[nm]
                        break
                if imp_line:
                    harvested.append(imp_line)
                else:
                    return 'object'
            for imp_line in harvested:
                if imp_line not in base_extra_imports:
                    base_extra_imports.append(imp_line)
            return raw_ann

        base_raw_spans: list[tuple[int, int, tuple[str, ...]]] = []
        added_fields: list[str] = []
        needs_field_imp = False
        builtins_ok = frozenset({'int', 'str', 'float', 'bool', 'bytes', 'object', 'tuple', 'list', 'dict', 'set', 'frozenset', 'type', 'None', 'complex', 'slice', 'bytearray', 'memoryview'})

        def _harvest_expr_names_from_file(expr_node: ast.AST, src_fp: str) -> bool:
            needed = sorted({n.id for n in ast.walk(expr_node) if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id not in builtins_ok and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name})
            if not needed:
                return True
            if src_fp == base.file_path:
                return False
            lb = leaf_bindings_cache.get(src_fp)
            if lb is None:
                lp = parsed_by_path[src_fp]
                lb = _bindings_for_parsed_module(lp, lp.module_name, src_fp)
                lb.collect_module(lp.syntax_index.module)
                leaf_bindings_cache[src_fp] = lb
            lp = parsed_by_path[src_fp]
            harvested: list[str] = []
            for nm in needed:
                imp_line = lb.import_stmt_by_name.get(nm, '')
                if not imp_line and nm in lb.all_bound:
                    imp_line = f'from {lp.module_name} import {nm}'
                if not imp_line:
                    return False
                harvested.append(imp_line)
            for imp_line in harvested:
                if imp_line not in base_extra_imports:
                    base_extra_imports.append(imp_line)
            return True

        def _mro_attr_info(aname: str) -> tuple[str, str, ast.stmt | None, str, ast.expr | None]:
            best_ann = ''
            best_cv_st: ast.stmt | None = None
            for sym in linearized_mro:
                if sym not in index.classes_by_symbol:
                    continue
                ac = OverlapClass.for_symbol(snapshot, sym)
                is_self_base = sym == base.symbol
                for st in ac.node.body:
                    if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == aname:
                        is_cv = isinstance(st.annotation, ast.Subscript) and ((isinstance(st.annotation.value, ast.Name) and st.annotation.value.id == 'ClassVar') or (isinstance(st.annotation.value, ast.Attribute) and st.annotation.value.attr == 'ClassVar'))
                        ann_s = ast.unparse(st.annotation.slice if is_cv else st.annotation)
                        if not best_ann:
                            best_ann = ann_s
                        if is_self_base and best_cv_st is None and (is_cv or st.value is not None or not base_is_dc):
                            best_cv_st = st
                        if st.value is not None:
                            return (best_ann or ann_s, ast.unparse(st.value), best_cv_st, ac.file_path, st.value)
                    elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname:
                        if is_self_base and best_cv_st is None:
                            best_cv_st = st
                        return (best_ann, ast.unparse(st.value), best_cv_st, ac.file_path, st.value)
            return (best_ann, '', best_cv_st, base.file_path, None)

        in_place_kw_ok_fi = (not base_is_dc) or base_is_kw or _class_has_dataclass_flag(base.node, 'kw_only')
        # NEVER inject `declared_name: str = ''` onto a `DeclaredFamily` class body (crashes FamilyMeta.__new__!)
        if has_existing_register and not uses_df and not has_register_kind and 'declared_name' not in existing_param_names:
            _, _, cv_dn = _base_attr_annotation_and_default(base.node, 'declared_name')
            dn_line = f"{body_indent}declared_name: str = ''\n"
            if cv_dn is not None:
                base_raw_spans.append((cv_dn.lineno, cv_dn.end_lineno or cv_dn.lineno, (dn_line,) if in_place_kw_ok_fi else ()))
                if not in_place_kw_ok_fi:
                    added_fields.append(dn_line)
            else:
                added_fields.append(dn_line)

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
            b_ann, b_def, cv_st, def_fp, def_node = _mro_attr_info(aname)
            ann = _safe_field_ann(b_ann or attr_types.get(aname, ''), aname)
            if b_def and def_node is not None:
                if not _harvest_expr_names_from_file(def_node, def_fp):
                    raise NeedsInput(f'Inherited default `{b_def}` for `{base.qualname}.{aname}` references symbols not importable into `{base.file_path}`.', NeededInput.PROOF)
                if isinstance(def_node, ast.Dict):
                    rhs_def = 'field(default_factory=dict)' if not def_node.keys else f'field(default_factory=lambda: {b_def})'
                    needs_field_imp = True
                elif isinstance(def_node, ast.List):
                    rhs_def = 'field(default_factory=list)' if not def_node.elts else f'field(default_factory=lambda: {b_def})'
                    needs_field_imp = True
                elif isinstance(def_node, ast.Set) or (isinstance(def_node, ast.Call) and name_id(def_node.func) in ('set', 'list', 'dict')):
                    if isinstance(def_node, ast.Call) and not def_node.args and not def_node.keywords:
                        rhs_def = f'field(default_factory={name_id(def_node.func)})'
                    else:
                        rhs_def = f'field(default_factory=lambda: {b_def})'
                    needs_field_imp = True
                else:
                    rhs_def = b_def
                f_line = f'{body_indent}{aname}: {ann} = {rhs_def}\n'
            elif is_full_collapse and all(aname in sp.class_attrs for sp in specs) and not base_is_concrete_df:
                f_line = f'{body_indent}{aname}: {ann}\n'
            else:
                raise NeedsInput(
                    f'Non-uniform leaf attribute `{base.qualname}.{aname}` lacks a base default; refusing to manufacture `{ann} | None = None` suitcase field.',
                    NeededInput.PROOF,
                )
            if cv_st is not None:
                base_raw_spans.append((cv_st.lineno, cv_st.end_lineno or cv_st.lineno, (f_line,) if in_place_kw_ok_fi else ()))
                if not in_place_kw_ok_fi:
                    added_fields.append(f_line)
            else:
                added_fields.append(f_line)

        for mname in (*triv_only_order, *body_order):
            if mname not in reused_fn_methods:
                added_fields.append(f'{body_indent}_fn_{mname}: object = None\n')

        added_methods: list[str] = []
        def _lambda_fallback_call(lam_node: ast.Lambda, recv_name: str, arg_exprs: str) -> str:
            lam_src = ast.unparse(lam_node)
            call_args = f'{recv_name}, {arg_exprs}' if arg_exprs else recv_name
            return f'({lam_src})({call_args})'

        def _base_fn_sig_parts(fn_node: ast.FunctionDef) -> tuple[str, str, str, str, str]:
            pos = [*fn_node.args.posonlyargs, *fn_node.args.args]
            recv = pos[0].arg if pos else 'self'
            pstr_fn = ast.unparse(fn_node.args)
            fwd: list[str] = [a.arg for a in pos[1:]]
            if fn_node.args.vararg is not None:
                fwd.append(f'*{fn_node.args.vararg.arg}')
            for ka in fn_node.args.kwonlyargs:
                fwd.append(f'{ka.arg}={ka.arg}')
            if fn_node.args.kwarg is not None:
                fwd.append(f'**{fn_node.args.kwarg.arg}')
            no_recv = ', '.join(fwd)
            with_recv = f'{recv}, {no_recv}' if no_recv else recv
            ret_s = f' -> {ast.unparse(fn_node.returns)}' if fn_node.returns is not None else ''
            return (recv, pstr_fn, with_recv, no_recv, ret_s)

        def _safe_ret_ann(raw_ret: str) -> str:
            if not raw_ret:
                return ''
            try:
                ret_ast = ast.parse(raw_ret, mode='eval')
            except SyntaxError:
                return ''
            if any(isinstance(n, ast.Name) and n.id not in builtins_ok and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name for n in ast.walk(ret_ast)):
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
                if a.annotation is not None and any(isinstance(n, ast.Name) and n.id not in builtins_ok and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name for n in ast.walk(a.annotation)):
                    a.annotation = None
                    changed_ann = True
            return ast.unparse(fn_ast.args) if changed_ann else raw_params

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

        for mname in triv_only_order:
            if mname in reused_fn_methods:
                continue
            meta, all_def, all_const, is_var_t = triv_meta[mname]
            ret_ann = _safe_ret_ann(meta.return_type_src)
            prefix = '' if meta.is_void_expr else 'return '
            bfn = base_fn_by_name.get(mname)
            blam = base_lambda_by_name.get(mname)
            bfn_concrete = bfn if (bfn is not None and not _fn_is_abstract(bfn)) else None
            is_dual_t = needs_dual_method and mname in cm_triv_names_set
            dual_dec_t = (f'{body_indent}@_DualMethod\n',) if is_dual_t else ()
            all_def_eff = all_def and ((is_full_collapse and not base_is_concrete_df) or mname in unimpl_abstract)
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
                elif all_def_eff:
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
                if bfn is not None and bfn.args.args:
                    recv_t, pstr, with_recv_t, no_recv_t, ret_ann = _base_fn_sig_parts(bfn)
                    super_args_t = no_recv_t
                    t_call_args = with_recv_t if (meta.uses_recv or is_var_t) else no_recv_t
                    call_expr = f'{recv_t}._fn_{mname}' if all_const else f'{recv_t}._fn_{mname}({t_call_args})'
                else:
                    recv_t = 'self'
                    sp_t = _safe_sig_params(meta.sig_params_src)
                    pstr = f'{recv_t}, *args, **kwargs' if is_var_t else (f'{recv_t}, {sp_t}' if sp_t else recv_t)
                    call_expr = f'{recv_t}._fn_{mname}({recv_t}, *args, **kwargs)' if is_var_t else (f'{recv_t}._fn_{mname}' if all_const else f'{recv_t}._fn_{mname}({meta.call_args_src})')
                cond_t = f'isinstance({recv_t}, {base.facts.simple_name}) and {recv_t}._fn_{mname} is not None' if is_dual_t else f'{recv_t}._fn_{mname} is not None'
                if mname in base_super_needed and bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    if len(def_ls) == 1 and not def_ls[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                        added_methods.append(f'{body_indent}def _base_{mname}({pstr}){ret_ann}: {def_ls[0]}\n')
                    else:
                        added_methods.extend((f'{body_indent}def _base_{mname}({pstr}){ret_ann}:\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls)))
                    if meta.is_void_expr:
                        mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {cond_t}: {call_expr}\n', f'{body_indent}    else: {recv_t}._base_{mname}({super_args_t})\n')
                    else:
                        mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if {cond_t} else {recv_t}._base_{mname}({super_args_t})\n')
                elif all_def_eff:
                    mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}: {prefix}{call_expr}\n')
                elif bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    if not meta.is_void_expr and len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if {cond_t} else {def_ls[0][7:].strip()}\n')
                    else:
                        mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {cond_t}: {prefix}{call_expr}\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif blam is not None:
                    fb = _lambda_fallback_call(blam[1], recv_t, super_args_t)
                    mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}: {prefix}{call_expr} if {cond_t} else {fb}\n')
                elif mname not in anc_concrete_methods:
                    exc_t = 'NotImplementedError' if mname in unimpl_abstract else f'AttributeError({mname!r})'
                    mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {cond_t}: {prefix}{call_expr}\n', f'{body_indent}    raise {exc_t}\n')
                elif meta.is_void_expr:
                    mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {cond_t}: {call_expr}\n', f'{body_indent}    else: super().{mname}({super_args_t})\n')
                else:
                    mlines = (*dual_dec_t, f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if {cond_t} else super().{mname}({super_args_t})\n')
            if bfn is not None:
                s_l = bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno
                base_raw_spans.append((s_l, bfn.end_lineno or bfn.lineno, mlines))
            elif blam is not None:
                base_raw_spans.append((blam[0].lineno, blam[0].end_lineno or blam[0].lineno, mlines))
            elif (abs_asgn := base_abs_assign_by_name.get(mname)) is not None:
                base_raw_spans.append((abs_asgn.lineno, abs_asgn.end_lineno or abs_asgn.lineno, mlines))
            elif mname in base_desc_props:
                dst = base_desc_props[mname][0]
                base_raw_spans.append((dst.lineno, dst.end_lineno or dst.lineno, mlines))
            else:
                added_methods.extend(mlines)

        for mname in body_order:
            if mname in reused_fn_methods:
                continue
            bmeta, all_def_b, bfn_default, is_var_b = body_meta[mname]
            blam_b = base_lambda_by_name.get(mname)
            ret_ann = _safe_ret_ann(bmeta.return_type_src)
            is_dual_b = needs_dual_method and mname in cm_triv_names_set
            dual_dec_b = (f'{body_indent}@_DualMethod\n',) if is_dual_b else ()
            all_def_b_eff = all_def_b and ((is_full_collapse and not base_is_concrete_df) or mname in unimpl_abstract)
            bfn_any = base_fn_by_name.get(mname)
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
                elif all_def_b_eff:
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
                if bfn_any is not None and bfn_any.args.args:
                    recv_b, pstr, cargs, super_args, ret_ann = _base_fn_sig_parts(bfn_any)
                    if bmeta.kind == 'staticmethod':
                        cargs = super_args
                else:
                    recv_b = 'self'
                    sp_b = _safe_sig_params(bmeta.sig_params_src)
                    pstr = f'{recv_b}, *args, **kwargs' if is_var_b else (f'{recv_b}, {sp_b}' if sp_b else recv_b)
                    super_parts = ['*args', '**kwargs'] if is_var_b else [*bmeta.param_names, *(f'*{bmeta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_vararg), *(f'{k}={k}' for k in bmeta.kwonly_names), *(f'**{bmeta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_kwarg)]
                    super_args = ', '.join(super_parts)
                    if bmeta.kind == 'staticmethod':
                        cargs = '*args, **kwargs' if is_var_b else super_args
                    elif is_var_b:
                        cargs = f'{recv_b}, *args, **kwargs'
                    elif bmeta.call_args_src:
                        cargs = f'{recv_b}, {bmeta.call_args_src.split(", ", 1)[1]}' if ', ' in bmeta.call_args_src else recv_b
                    else:
                        cargs = recv_b
                cond_b = f'isinstance({recv_b}, {base.facts.simple_name}) and {recv_b}._fn_{mname} is not None' if is_dual_b else f'{recv_b}._fn_{mname} is not None'
                if mname in base_super_needed and bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    if len(def_ls) == 1 and not def_ls[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                        added_methods.append(f'{body_indent}def _base_{mname}({pstr}){ret_ann}: {def_ls[0]}\n')
                    else:
                        added_methods.extend((f'{body_indent}def _base_{mname}({pstr}){ret_ann}:\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls)))
                    mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {cond_b} else {recv_b}._base_{mname}({super_args})\n')
                elif all_def_b_eff:
                    mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs})\n')
                elif bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    if len(def_ls) == 1 and def_ls[0].startswith('return ') and ':=' not in def_ls[0]:
                        mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {cond_b} else {def_ls[0][7:].strip()}\n')
                    else:
                        mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {cond_b}: return {recv_b}._fn_{mname}({cargs})\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif blam_b is not None:
                    fb = _lambda_fallback_call(blam_b[1], recv_b, super_args)
                    mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {cond_b} else {fb}\n')
                elif mname not in anc_concrete_methods:
                    exc_b = 'NotImplementedError' if mname in unimpl_abstract else f'AttributeError({mname!r})'
                    mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {cond_b}: return {recv_b}._fn_{mname}({cargs})\n', f'{body_indent}    raise {exc_b}\n')
                else:
                    mlines = (*dual_dec_b, f'{body_indent}def {mname}({pstr}){ret_ann}: return {recv_b}._fn_{mname}({cargs}) if {cond_b} else super().{mname}({super_args})\n')
            if (bfn := base_fn_by_name.get(mname)) is not None:
                s_l = bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno
                base_raw_spans.append((s_l, bfn.end_lineno or bfn.lineno, mlines))
            elif blam_b is not None:
                base_raw_spans.append((blam_b[0].lineno, blam_b[0].end_lineno or blam_b[0].lineno, mlines))
            elif (abs_asgn := base_abs_assign_by_name.get(mname)) is not None:
                base_raw_spans.append((abs_asgn.lineno, abs_asgn.end_lineno or abs_asgn.lineno, mlines))
            elif mname in base_desc_props:
                dst = base_desc_props[mname][0]
                base_raw_spans.append((dst.lineno, dst.end_lineno or dst.lineno, mlines))
            else:
                added_methods.extend(mlines)

        for _cm_name, cm_st in cm_to_demote:
            if isinstance(cm_st, ast.FunctionDef):
                for dec in cm_st.decorator_list:
                    if _decorator_leaf_name(dec) == 'classmethod':
                        repl_dec = (f'{" " * cm_st.col_offset}@_DualMethod\n',) if needs_dual_method else ()
                        base_raw_spans.append((dec.lineno, dec.end_lineno or dec.lineno, repl_dec))
                        break
            elif isinstance(cm_st, ast.Assign) and isinstance(cm_st.value, ast.Call) and cm_st.value.args:
                inner_src = ast.get_source_segment(base_parsed.source, cm_st.value.args[0]) or ast.unparse(cm_st.value.args[0])
                lhs_indent = ' ' * cm_st.col_offset
                rhs_cm = f'_DualMethod({inner_src})' if needs_dual_method else inner_src
                base_raw_spans.append((cm_st.lineno, cm_st.end_lineno or cm_st.lineno, (f'{lhs_indent}{_cm_name} = {rhs_cm}\n',)))

        if not has_existing_call:
            added_methods.append(f'{body_indent}def __call__(self): return self\n')

        has_synth_caps = uses_df and not has_register_kind and any(sp.extra_marker_bases for sp in specs)
        if has_synth_caps and '_spec_capabilities' not in existing_param_names:
            added_fields.append(f'{body_indent}_spec_capabilities: tuple[type, ...] = ()\n')

        reg_method = 'register_instance' if (has_register_instance or (uses_df and not has_existing_register) or (uses_autoreg and not has_existing_register) or uses_reg_sources) else 'register'
        root_added_lines: list[str] = []
        if uses_reg_sources and not uses_df:
            added_fields.append(f'{body_indent}_registered_instances = []\n')
            added_methods.append(f"{body_indent}register_instance = classmethod(lambda cls, m: (cls._declarations.__setitem__(0, cls._declarations[0] + 1), cls.__dict__['_registered_instances'].append(m), m)[2])\n")
            added_methods.append(f"{body_indent}registered_sources = classmethod(lambda cls: tuple(cls.__dict__.get('_registered_instances', ())))\n")
        if uses_autoreg and not has_existing_register and ar_root_cls is not None:
            NeedsInput.fail_if(ar_registry_key not in attr_order and ar_registry_key not in existing_param_names, f'`{base.qualname}` leaves do not define registry key `{ar_registry_key}`.', NeededInput.PROOF)
            ar_is_root = ar_root_cls.symbol != base.symbol
            if ar_is_root:
                reg_owner = ar_root_cls
                reg_owner_is_root = True
            ar_name = ar_root_cls.facts.simple_name
            ar_indent = (' ' * ar_root_cls.node.col_offset + '    ') if ar_is_root else body_indent
            ar_target = root_added_lines if ar_is_root else added_methods
            ar_target.append(f'{ar_indent}register_instance = classmethod(lambda cls, m: ({ar_name}.__registry__.__setitem__(m.{ar_registry_key}, m), m)[1])\n')
        if uses_df and not has_existing_register and not any(
            (isinstance(st_ri, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_registered_instances' for t in st_ri.targets))
            or (isinstance(st_ri, ast.AnnAssign) and isinstance(st_ri.target, ast.Name) and st_ri.target.id == '_registered_instances')
            for st_ri in reg_owner.node.body
        ):
            ro_name = reg_owner.facts.simple_name
            ro_indent = (' ' * reg_owner.node.col_offset + '    ') if reg_owner_is_root else body_indent
            target_fields = root_added_lines if reg_owner_is_root else added_fields
            target_methods = root_added_lines if reg_owner_is_root else added_methods
            target_fields.append(f'{ro_indent}_registered_instances = []\n')
            if reg_owner_is_root and has_synth_caps:
                target_fields.append(f'{ro_indent}_spec_capabilities = ()\n')
            if uses_reg_sources:
                target_methods.append(f"{ro_indent}register_instance = classmethod(lambda cls, name, m: (object.__setattr__(m, 'declared_name', name), cls._declarations.__setitem__(0, cls._declarations[0] + 1), {ro_name}._registered_instances.append(m), m)[3])\n")
                target_methods.append(f"{ro_indent}registered_sources = classmethod(lambda cls: tuple(m for m in {ro_name}._registered_instances if type(m) is cls))\n")
            else:
                target_methods.append(f"{ro_indent}register_instance = classmethod(lambda cls, name, m: (object.__setattr__(m, 'declared_name', name), {ro_name}._registered_instances.append(m), m)[2])\n")
            if 'members_with' not in reg_owner_fn_by_name and (not used_df_apis or (used_df_apis & frozenset({'members_with', 'members', 'names', 'member_names', 'declared_names', 'by_name', 'decode', 'member_selected', 'external_names', 'assessment_for'}))):
                cap_pred = '(isinstance(m, cap) or any(issubclass(c, cap) for c in m._spec_capabilities))' if has_synth_caps else 'isinstance(m, cap)'
                target_methods.append(f'{ro_indent}members_with = classmethod(lambda cls, cap: (*super({ro_name}, cls).members_with(cap), *(m for m in {ro_name}._registered_instances if isinstance(m, cls) and {cap_pred})))\n')
            if 'member_named' not in reg_owner_fn_by_name and (used_df_apis & frozenset({'member_named', 'decode', 'member_selected'})):
                target_methods.append(f'{ro_indent}member_named = classmethod(lambda cls, name: hit if (hit := next((m for m in {ro_name}._registered_instances if isinstance(m, cls) and m.declared_name == name), None)) is not None else super({ro_name}, cls).member_named(name))\n')
            if used_df_apis & frozenset({'members', 'members_with', 'names', 'member_names', 'declared_names', 'by_name', 'member_named', 'recorded_member', 'decode', 'member_selected', 'external_names', 'assessment_for'}):
                if 'members' in used_df_apis and 'members' not in reg_owner_fn_by_name:
                    if anc_has_members:
                        target_methods.append(f'{ro_indent}members = classmethod(lambda cls: (*super({ro_name}, cls).members(), *(m for m in {ro_name}._registered_instances if isinstance(m, cls))))\n')
                    else:
                        target_methods.append(f'{ro_indent}members = classmethod(lambda cls: cls.members_with(cls))\n')
                if 'by_name' in used_df_apis and 'by_name' not in reg_owner_fn_by_name:
                    target_methods.append(f'{ro_indent}by_name = classmethod(lambda cls: {{m.declared_name: m for m in cls.members_with(cls)}})\n')
                if 'recorded_member' in used_df_apis and 'recorded_member' not in reg_owner_fn_by_name:
                    target_methods.append(f'{ro_indent}recorded_member = classmethod(lambda cls, name: hit if (hit := next((m for m in {ro_name}._registered_instances if isinstance(m, cls) and m.declared_name == name), None)) is not None else super({ro_name}, cls).recorded_member(name))\n')
                need_sk = ('selection_key' in used_df_apis or 'member_selected' in used_df_apis) and 'selection_key' not in reg_owner_fn_by_name
                need_cn = 'compact_name' in used_df_apis and 'compact_name' not in reg_owner_fn_by_name
                if need_sk and need_cn:
                    target_methods.append(f'{ro_indent}selection_key = compact_name = lambda self: self.declared_name\n')
                elif need_sk:
                    target_methods.append(f'{ro_indent}def selection_key(self): return self.declared_name\n')
                elif need_cn:
                    target_methods.append(f'{ro_indent}def compact_name(self): return self.declared_name\n')
                if 'display_label' in used_df_apis and 'display_label' not in reg_owner_fn_by_name:
                    target_methods.append(f"{ro_indent}def display_label(self): return self.declared_name.replace('_', ' ').replace('-', ' ').title()\n")

        # Compute leaf replacements IN PLACE (zero import cycles!)
        rationale = self.rationale_text(f'Collapses {len(specs)} leaf subclass(es) of `{base.qualname}` into typed `{base.facts.simple_name}` instances in place.')
        edits: list[NominalSourceEdit] = []
        total_deleted_leaf_lines = 0
        total_added_leaf_lines = 0
        leaf_replaced_lines_by_file: dict[str, set[int]] = defaultdict(set)
        used_helper_names_by_file: dict[str, set[str]] = defaultdict(set)

        base_name = base.facts.simple_name
        needs_picklable_helpers = base_name.startswith('Compact') or bool(frozenset({'ParsedModuleFact', 'ParsedModuleSetFact', 'FastSlottedState', 'pickle'}) & (base_bindings.all_bound | frozenset(m.rsplit('.', 1)[-1] for m in linearized_mro)))
        for sp in specs:
            leaf_indent = ' ' * sp.cls_obj.node.col_offset
            kw_parts: list[str] = []
            helper_lines: list[str] = []
            fp = sp.cls_obj.file_path
            lb_sp = leaf_bindings_cache.get(fp)
            if lb_sp is None:
                lp_sp = parsed_by_path[fp]
                lb_sp = _bindings_for_parsed_module(lp_sp, lp_sp.module_name, fp)
                lb_sp.collect_module(lp_sp.syntax_index.module)
                leaf_bindings_cache[fp] = lb_sp
            if has_existing_register and not uses_df and not has_register_kind:
                kw_parts.append(f'declared_name={sp.declared_name!r}')
            for aname in attr_order:
                if aname in sp.class_attrs:
                    kw_parts.append(f'{aname}={sp.class_attrs[aname]}')
            for mname in triv_only_order:
                if mname in sp.trivial_methods:
                    decl = sp.trivial_methods[mname]
                    meta, _, all_const, _ = triv_meta[mname]
                    if all_const:
                        kw_parts.append(f'_fn_{mname}={decl.return_expr_src}')
                    else:
                        lp = decl.lambda_params_src
                        if meta.uses_recv and not decl.uses_recv:
                            r = decl.recv_name or 'self'
                            lp = f'{r}, {lp}' if lp else r
                        if needs_picklable_helpers:
                            hname = f'_{sp.simple_name.lower()}_{mname}'
                            while hname in lb_sp.all_bound or hname in used_helper_names_by_file[fp]:
                                hname += '_impl'
                            used_helper_names_by_file[fp].add(hname)
                            ret_kw = '' if decl.is_void_expr else 'return '
                            helper_lines.append(f'{leaf_indent}def {hname}({lp}): {ret_kw}{decl.return_expr_src}\n')
                            kw_parts.append(f'_fn_{mname}={hname}')
                        else:
                            lam = f'lambda {lp}: {decl.return_expr_src}' if lp else f'lambda: {decl.return_expr_src}'
                            kw_parts.append(f'_fn_{mname}={lam}')
            for mname in body_order:
                if mname in sp.body_methods:
                    bd = sp.body_methods[mname]
                    for bnode_st in bd.body_nodes:
                        for sub in ast.walk(bnode_st):
                            if isinstance(sub, ast.Call) and name_id(sub.func) in ('isinstance', 'issubclass') and any(isinstance(n, ast.Name) and n.id in all_leaf_names for n in ast.walk(sub)):
                                raise NeedsInput(f'`{sp.cls_obj.file_path}:{sub.lineno}` runs `{name_id(sub.func)}` on collapsed leaf inside `{sp.simple_name}.{mname}`.', NeededInput.PROOF)
                    fp = sp.cls_obj.file_path
                    lb = leaf_bindings_cache.get(fp)
                    if lb is None:
                        lp = parsed_by_path[fp]
                        lb = _bindings_for_parsed_module(lp, lp.module_name, fp)
                        lb.collect_module(lp.syntax_index.module)
                        leaf_bindings_cache[fp] = lb
                    reused_no_recv = (mname in reused_fn_methods and not reused_fn_methods[mname][1])
                    pstr = bd.sig_params_src if (bd.kind == 'staticmethod' or reused_no_recv) else (f'{bd.recv_name}, {bd.sig_params_src}' if bd.sig_params_src else bd.recv_name)
                    ret_ann = f' -> {bd.return_type_src}' if bd.return_type_src else ''
                    blines_out: tuple[str, ...] = bd.body_lines
                    if bd.super_attrs:
                        rewritten = rewrite_method_body_spans(
                            sp.method_nodes[mname],
                            parsed_by_path[fp].source.splitlines(),
                            leaf_name=sp.simple_name,
                            base_name=base.facts.simple_name,
                            base_dispatched_methods=base_dispatched_methods,
                            base_concrete_methods=base_concrete_methods,
                            anc_concrete_methods=frozenset(anc_concrete_methods),
                        )
                        NeedsInput.fail_if(rewritten is None, f'`{sp.cls_obj.qualname}.{mname}` has unrewritable `super()` span; cannot lower to instance.', NeededInput.PROOF)
                        assert rewritten is not None
                        blines_out = rewritten
                    inlined_lam = ''
                    if not needs_picklable_helpers and len(bd.body_nodes) == 1 and isinstance(bd.body_nodes[0], ast.Return) and bd.body_nodes[0].value is not None and len(blines_out) == 1 and blines_out[0].startswith('return ') and not any(isinstance(sub, ast.NamedExpr) for sub in ast.walk(bd.body_nodes[0])):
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
                    lp = decl.lambda_params_src
                    reused_no_recv_t = (mname in reused_fn_methods and not reused_fn_methods[mname][1])
                    if decl.kind != 'staticmethod' and not reused_no_recv_t:
                        r = decl.recv_name or 'self'
                        if not decl.uses_recv:
                            lp = f'{r}, {lp}' if lp else r
                    if needs_picklable_helpers:
                        hname = f'_{sp.simple_name.lower()}_{mname}'
                        while hname in lb_sp.all_bound or hname in used_helper_names_by_file[fp]:
                            hname += '_impl'
                        used_helper_names_by_file[fp].add(hname)
                        ret_kw = '' if decl.is_void_expr else 'return '
                        helper_lines.append(f'{leaf_indent}def {hname}({lp}): {ret_kw}{decl.return_expr_src}\n')
                        kw_parts.append(f'_fn_{mname}={hname}')
                    else:
                        lam = f'lambda {lp}: {decl.return_expr_src}' if lp else f'lambda: {decl.return_expr_src}'
                        kw_parts.append(f'_fn_{mname}={lam}')
            if has_synth_caps and sp.extra_marker_bases:
                caps_src = f'({sp.extra_marker_bases[0]},)' if len(sp.extra_marker_bases) == 1 else f"({', '.join(sp.extra_marker_bases)})"
                kw_parts.append(f'_spec_capabilities={caps_src}')
            ctor_expr = f"{base_name}({', '.join(kw_parts)})"
            if has_register_kind:
                rk_args = [repr(sp.simple_name), ctor_expr, 'module=__name__']
                if sp.declared_name and sp.declared_name != sp.simple_name:
                    rk_args.append(f'declared_name={sp.declared_name!r}')
                if sp.extra_marker_bases:
                    caps_src = f'({sp.extra_marker_bases[0]},)' if len(sp.extra_marker_bases) == 1 else f"({', '.join(sp.extra_marker_bases)})"
                    rk_args.append(f'capabilities={caps_src}')
                rhs = f"{base_name}.register_kind({', '.join(rk_args)})"
            elif (has_register_instance and uses_df) or (uses_df and not has_existing_register):
                rhs = f'{base_name}.register_instance({sp.declared_name!r}, {ctor_expr})'
            elif has_register_instance or uses_autoreg or uses_reg_sources:
                rhs = f'{base_name}.register_instance({ctor_expr})'
            else:
                rhs = f'{base_name}.{reg_method}({ctor_expr})' if has_existing_register else ctor_expr
            repl_lines = (*helper_lines, f'{leaf_indent}{sp.simple_name} = {rhs}\n')
            s_ln, raw_e = _class_line_bounds(sp.cls_obj.node)
            e_ln = _class_deletion_end_line(parsed_by_path[sp.cls_obj.file_path].source.splitlines(), s_ln, raw_e)
            total_deleted_leaf_lines += e_ln - s_ln + 1
            total_added_leaf_lines += len(repl_lines)
            leaf_replaced_lines_by_file[sp.cls_obj.file_path].update(range(s_ln, e_ln + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=sp.cls_obj.file_path, start_line=s_ln, end_line=e_ln, replacement_lines=repl_lines, rationale=rationale))

        # Apply base edits cleanly
        if needs_dataclass_imp and 'dataclass' not in base_bindings.all_bound:
            base_extra_imports.append('from dataclasses import dataclass')
        if needs_field_imp and 'field' not in base_bindings.all_bound:
            base_extra_imports.append('from dataclasses import field')
        collapsed_syms_fi = frozenset(sp.cls_obj.symbol for sp in specs)
        has_surviving_req_dc_sub_fi = False
        if not is_full_collapse:
            for dsym in index.descendant_symbols(base.symbol):
                if dsym in collapsed_syms_fi or dsym not in index.classes_by_symbol:
                    continue
                for anc_ds in verdicts.linearized(dsym):
                    if anc_ds in base_mro_set or anc_ds not in index.classes_by_symbol:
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
                                    has_surviving_req_dc_sub_fi = True
                                    break
                                has_d, f_kw, is_in = _dataclass_rhs_flags(st_s.value, False)
                                if is_in and not has_d and not f_kw:
                                    has_surviving_req_dc_sub_fi = True
                                    break
                    if has_surviving_req_dc_sub_fi:
                        break
                if has_surviving_req_dc_sub_fi:
                    break
        if base_is_dc and not (base_is_kw or _class_has_dataclass_flag(base.node, 'kw_only')) and added_fields:
            added_fields.insert(0, f'{body_indent}_: KW_ONLY\n')
            needs_kw_only_imp = True
        if needs_kw_only_imp and 'KW_ONLY' not in base_bindings.all_bound:
            base_extra_imports.append('from dataclasses import KW_ONLY')
        if needs_classvar_imp and 'ClassVar' not in base_bindings.all_bound:
            base_extra_imports.append('from typing import ClassVar')
        if len(base_extra_imports) > 1:
            dc_names = [s.split(' import ', 1)[1].strip() for s in base_extra_imports if s.startswith('from dataclasses import ') and ' as ' not in s]
            if len(dc_names) > 1:
                non_dc = [s for s in base_extra_imports if not (s.startswith('from dataclasses import ') and ' as ' not in s)]
                base_extra_imports = [f"from dataclasses import {', '.join(dict.fromkeys(n.strip() for part in dc_names for n in part.split(',')))}", *non_dc]

        anc_dual_extra_files: list[str] = []
        for ac, _an, _st in anc_cm_to_dual:
            if ac.file_path != base.file_path and ac.file_path not in anc_dual_extra_files:
                ab = leaf_bindings_cache.get(ac.file_path)
                if ab is None:
                    ap = parsed_by_path[ac.file_path]
                    ab = _bindings_for_parsed_module(ap, ap.module_name, ac.file_path)
                    ab.collect_module(ap.syntax_index.module)
                    leaf_bindings_cache[ac.file_path] = ab
                if '_DualMethod' not in ab.all_bound:
                    anc_dual_extra_files.append(ac.file_path)
        emit_dual_class = (needs_dual_method or any(ac.file_path == base.file_path for ac, _, _ in anc_cm_to_dual)) and '_DualMethod' not in base_bindings.all_bound
        if emit_dual_class and anc_dual_extra_files:
            # Base already imports from its ancestor module; import `_DualMethod` instead of stamping a second class!
            anc_src_mod = parsed_by_path[anc_dual_extra_files[0]].module_name
            base_extra_imports.append(f'from {anc_src_mod} import _DualMethod')
            emit_dual_class = False
        _DUAL_CLASS_LINES: tuple[str, ...] = (
            'class _DualMethod:\n',
            '    def __init__(self, fn): self._fn = fn\n',
            '    def __get__(self, obj, owner=None): return self._fn.__get__(owner if obj is None else obj)\n',
        )
        dual_class_lines: tuple[str, ...] = _DUAL_CLASS_LINES if emit_dual_class else ()
        if added_fields:
            for st_sl in base.node.body:
                if isinstance(st_sl, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__slots__' for t in st_sl.targets):
                    if isinstance(st_sl.value, (ast.Tuple, ast.List)) and not st_sl.value.elts:
                        base_raw_spans.append((st_sl.lineno, st_sl.end_lineno or st_sl.lineno, ()))
                    else:
                        raise NeedsInput(f'`{base.qualname}` declares non-empty `__slots__`; cannot inject new dataclass fields.', NeededInput.PROOF)
        only_stub = len(base.node.body) == 1 and (isinstance(base.node.body[0], ast.Pass) or (isinstance(base.node.body[0], ast.Expr) and isinstance(base.node.body[0].value, ast.Constant) and base.node.body[0].value.value is Ellipsis))
        base_raw_delta = sum(len(ls) - (e - s + 1) for s, e, ls in base_raw_spans) - (1 if only_stub and (added_fields or added_methods) else 0)
        base_unmerged_imps = _count_unmerged_import_lines(base_parsed.source, base_bindings.import_nodes, base_extra_imports, frozenset(leaf_replaced_lines_by_file.get(base.file_path, ())))
        base_added_lines_count = (1 if needs_dataclass_imp else 0) + len(dual_class_lines) + 3 * len(anc_dual_extra_files) + len(added_fields) + len(added_methods) + len(root_added_lines) + base_unmerged_imps + base_raw_delta
        net_est = base_added_lines_count + total_added_leaf_lines - total_deleted_leaf_lines
        max_allowed_net = 2 if len(specs) >= 2 else 0
        if net_est > max_allowed_net:
            raise NeedsInput(f'collapsing {len(specs)} leaf(ves) of `{base.qualname}` to instances is non-compressing ({net_est:+d} net LOC); skip.', NeededInput.PROOF)

        dc_dec_line = f'{base_indent}@dataclass(frozen=True, kw_only=True)\n'
        if needs_dataclass_imp:
            base_bare_anns = [
                st.target.id for st in base.node.body
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is None and not _annotation_is_classvar_or_initvar(st.annotation) and not (isinstance(st.annotation, ast.Name) and st.annotation.id == 'KW_ONLY')
            ]
            collapsed_syms = frozenset(sp.cls_obj.symbol for sp in specs)
            rel_frozen = False
            rel_mutable = False
            for rsym in (*linearized_mro[1:], *(ds for ds in index.descendant_symbols(base.symbol) if ds not in collapsed_syms)):
                if rsym not in index.classes_by_symbol:
                    continue
                try:
                    rc = OverlapClass.for_symbol(snapshot, rsym)
                except ValueError:
                    continue
                if _has_dataclass_decorator(rc.node):
                    if base_bare_anns and rsym not in linearized_mro:
                        raise NeedsInput(f'Adding `@dataclass` to `{base.qualname}` would promote bare annotation(s) {base_bare_anns} onto surviving `@dataclass` subclass `{rc.qualname}`.', NeededInput.PROOF)
                    if _class_has_dataclass_flag(rc.node, 'frozen'):
                        rel_frozen = True
                    else:
                        rel_mutable = True
            if rel_frozen and rel_mutable:
                raise NeedsInput(f'`{base.qualname}` has both frozen and non-frozen `@dataclass` relatives; cannot add `@dataclass` without breaking dataclass inheritance.', NeededInput.PROOF)
            if rel_mutable:
                dc_dec_line = f'{base_indent}@dataclass(kw_only=True)\n'

        is_single_line_base = bool(base.node.body) and base.node.body[0].lineno == base.node.lineno
        if is_single_line_base and (added_fields or added_methods or base_raw_spans or needs_dataclass_imp):
            st0 = base.node.body[0]
            cls_line = base_src_lines[base.node.lineno - 1]
            hdr_only = cls_line[:st0.col_offset].rstrip() + '\n'
            prefix_lines = (dc_dec_line,) if needs_dataclass_imp else ()
            if base_start < base.node.lineno:
                dec_lines = tuple(f'{l}\n' for l in base_src_lines[base_start - 1 : base.node.lineno - 1])
            else:
                dec_lines = ()
            if only_stub:
                body_kept: tuple[str, ...] = ()
            else:
                has_inline_repl = any(s <= base.node.lineno <= e for s, e, _ in base_raw_spans)
                replaced_inline = tuple(line for s, e, ls in base_raw_spans if s <= base.node.lineno <= e for line in ls)
                if has_inline_repl:
                    body_kept = replaced_inline
                else:
                    raw_suite = cls_line[st0.col_offset:].strip()
                    body_kept = (f'{body_indent}{raw_suite}\n',) if raw_suite else ()
            base_raw_spans = [(s, e, ls) for s, e, ls in base_raw_spans if not (base_start <= s <= base_end)]
            base_raw_spans.append((base_start, base_end, (*prefix_lines, *dec_lines, hdr_only, *body_kept, *added_fields, *added_methods)))
        else:
            if needs_dataclass_imp:
                hdr_line = base_src_lines[base_start - 1]
                base_raw_spans.append((base_start, base_start, (dc_dec_line, f'{hdr_line}\n')))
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
                            tline = base_src_lines[ins_ln - 1]
                            base_raw_spans.append((ins_ln, ins_ln, (f'{tline}\n', *added_fields)))
                    if added_methods:
                        end_ln = base.node.end_lineno or base.node.lineno
                        if (midx := next((i for i, (s, e, _l) in enumerate(base_raw_spans) if s <= end_ln <= e), None)) is not None:
                            s, e, prior = base_raw_spans[midx]
                            base_raw_spans[midx] = (s, e, (*prior, *added_methods))
                        else:
                            tline = base_src_lines[end_ln - 1]
                            base_raw_spans.append((end_ln, end_ln, (f'{tline}\n', *added_methods)))

        for s, e, ls in base_raw_spans:
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s, end_line=e, replacement_lines=ls, rationale=rationale))
        anc_raw_spans: dict[str, list[tuple[int, int, tuple[str, ...]]]] = defaultdict(list)
        for anc_cls_chk, an_a, st_a in anc_cm_to_dual:
            anc_parsed_f = parsed_by_path[anc_cls_chk.file_path]
            if isinstance(st_a, ast.FunctionDef):
                for dec in st_a.decorator_list:
                    if _decorator_leaf_name(dec) == 'classmethod':
                        anc_raw_spans[anc_cls_chk.file_path].append((dec.lineno, dec.end_lineno or dec.lineno, (f'{" " * st_a.col_offset}@_DualMethod\n',)))
                        break
            elif isinstance(st_a, ast.Assign) and isinstance(st_a.value, ast.Call) and st_a.value.args:
                inner_src = ast.get_source_segment(anc_parsed_f.source, st_a.value.args[0]) or ast.unparse(st_a.value.args[0])
                if st_a.lineno == anc_cls_chk.node.lineno and (st_a.end_lineno or st_a.lineno) == st_a.lineno and st_a.end_col_offset is not None:
                    orig_line = anc_parsed_f.source.splitlines()[st_a.lineno - 1]
                    patched = f'{orig_line[:st_a.col_offset]}{an_a} = _DualMethod({inner_src}){orig_line[st_a.end_col_offset:]}\n'
                    anc_raw_spans[anc_cls_chk.file_path].append((st_a.lineno, st_a.lineno, (patched,)))
                else:
                    anc_raw_spans[anc_cls_chk.file_path].append((st_a.lineno, st_a.end_lineno or st_a.lineno, (f'{" " * st_a.col_offset}{an_a} = _DualMethod({inner_src})\n',)))
        if uses_reg_sources and has_mastery_guarded and registered_sources_anc is not None:
            rs_parsed = parsed_by_path[registered_sources_anc.file_path]
            cm_fn = next((st for st in registered_sources_anc.node.body if isinstance(st, ast.FunctionDef) and st.name == 'concrete_members'), None)
            if cm_fn is not None:
                cm_src = ast.get_source_segment(rs_parsed.source, cm_fn) or ''
                if 'registered_sources' not in cm_src:
                    cm_ind = ' ' * cm_fn.col_offset
                    cm_ret = f' -> {ast.unparse(cm_fn.returns)}' if cm_fn.returns is not None else ''
                    cm_line = f'{cm_ind}def concrete_members({ast.unparse(cm_fn.args)}){cm_ret}: return tuple(member for sub in cls._subclass_tree() for member in ((sub,) if sub.is_concrete_source_member() else sub.registered_sources()))\n'
                    anc_raw_spans[registered_sources_anc.file_path].append((cm_fn.lineno, cm_fn.end_lineno or cm_fn.lineno, (cm_line,)))
        for anc_fp in anc_dual_extra_files:
            ap = parsed_by_path[anc_fp]
            ab = leaf_bindings_cache[anc_fp]
            anc_imp_edit = _append_import_lines_edit(anc_fp, ap.source, ap.syntax_index.module, ab.import_nodes, (), frozenset(leaf_replaced_lines_by_file.get(anc_fp, ())), rationale)
            edits.append(SourceInsertion(file_path=anc_imp_edit.file_path, insertion_line=anc_imp_edit.insertion_line, inserted_lines=(*anc_imp_edit.inserted_lines, *_DUAL_CLASS_LINES), rationale=rationale))
        if root_added_lines:
            ro_parsed = parsed_by_path[reg_owner.file_path]
            ro_src_lines = ro_parsed.source.splitlines()
            ro_start, ro_end = _class_line_bounds(reg_owner.node)
            ro_indent = ' ' * reg_owner.node.col_offset + '    '
            ro_single = bool(reg_owner.node.body) and reg_owner.node.body[0].lineno == reg_owner.node.lineno
            ro_only_stub = len(reg_owner.node.body) == 1 and (isinstance(reg_owner.node.body[0], ast.Pass) or (isinstance(reg_owner.node.body[0], ast.Expr) and isinstance(reg_owner.node.body[0].value, ast.Constant) and reg_owner.node.body[0].value.value is Ellipsis))
            if ro_single:
                st0 = reg_owner.node.body[0]
                cls_line = ro_src_lines[reg_owner.node.lineno - 1]
                hdr_only = cls_line[:st0.col_offset].rstrip() + '\n'
                dec_lines = tuple(f'{l}\n' for l in ro_src_lines[ro_start - 1 : reg_owner.node.lineno - 1]) if ro_start < reg_owner.node.lineno else ()
                body_kept = () if ro_only_stub else ((f'{ro_indent}{cls_line[st0.col_offset:].strip()}\n',) if cls_line[st0.col_offset:].strip() else ())
                anc_raw_spans[reg_owner.file_path] = [(s, e, ls) for s, e, ls in anc_raw_spans[reg_owner.file_path] if not (ro_start <= s <= ro_end)]
                anc_raw_spans[reg_owner.file_path].append((ro_start, ro_end, (*dec_lines, hdr_only, *body_kept, *root_added_lines)))
            elif ro_only_stub:
                st0 = reg_owner.node.body[0]
                anc_raw_spans[reg_owner.file_path].append((st0.lineno, st0.end_lineno or st0.lineno, tuple(root_added_lines)))
            else:
                ro_end_ln = reg_owner.node.end_lineno or reg_owner.node.lineno
                ro_spans = anc_raw_spans[reg_owner.file_path]
                if (midx := next((i for i, (s, e, _l) in enumerate(ro_spans) if s <= ro_end_ln <= e), None)) is not None:
                    s, e, prior = ro_spans[midx]
                    ro_spans[midx] = (s, e, (*prior, *root_added_lines))
                else:
                    ro_spans.append((ro_end_ln, ro_end_ln, (f'{ro_src_lines[ro_end_ln - 1]}\n', *root_added_lines)))
        for fp_anc, spans_anc in anc_raw_spans.items():
            for s, e, ls in spans_anc:
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=fp_anc, start_line=s, end_line=e, replacement_lines=ls, rationale=rationale))
        if base_extra_imports or dual_class_lines:
            if dual_class_lines:
                imp_edit = _append_import_lines_edit(base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(leaf_replaced_lines_by_file.get(base.file_path, ())), rationale)
                edits.append(SourceInsertion(file_path=imp_edit.file_path, insertion_line=imp_edit.insertion_line, inserted_lines=(*imp_edit.inserted_lines, *dual_class_lines), rationale=rationale))
            else:
                edits.extend(_merge_or_append_import_lines_edits(base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(leaf_replaced_lines_by_file.get(base.file_path, ())), rationale))

        # Apply annotation rewrites across consumers
        for fp, (parsed, sp_edits, need_bimp, _refd) in per_module_spans.items():
            edits.extend(_coalesce_line_span_edits(fp, parsed.source, sp_edits, frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))
            if need_bimp and fp != base.file_path:
                b = _bindings_for_parsed_module(parsed, parsed.module_name, fp)
                b.collect_module(parsed.syntax_index.module)
                if base_name not in b.all_bound:
                    edits.extend(_merge_or_append_import_lines_edits(fp, parsed.source, parsed.syntax_index.module, b.import_nodes, (f'from {base_parsed.module_name} import {base_name}',), frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))

        return tuple(edits)


def collapse_family_to_instances_operation(file_path: str, base_class: str, *, subclasses: Sequence[tuple[str, str]] = (), rationale: str = '') -> CollapseFamilyToInstancesOperation:
    return CollapseFamilyToInstancesOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=base_class),
        subclasses=tuple(SourceRewriteTarget(file_path=p, qualname=q) for p, q in subclasses),
        rationale=rationale,
    )


__all__ = [
    'CollapseFamilyToInstancesOperation',
    'collapse_family_to_instances_operation',
    'is_family_instance_leaf_ast_compatible',
]
