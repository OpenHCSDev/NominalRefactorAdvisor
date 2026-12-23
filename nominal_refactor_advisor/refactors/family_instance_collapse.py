from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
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
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _REGISTERING_FAMILY_BASE_NAMES,
    _ancestor_init_subclass_is_non_enumerating,
    _append_import_lines_edit,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _open_extension_ancestor_refusal_reason,
    _registered_family_refusal_reason,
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
    _find_declared_family_usage_hit,
    _node_accesses_subclasses_dunder,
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


def _is_callable_leaf_body_ok(
    cls_node: ast.ClassDef,
    source: str,
    base_simple_name_str: str,
    *,
    uses_df: bool,
    allow_extra_caps: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, TrivialReturnMethodDecl], dict[str, _BodyMethodDecl], tuple[str, ...]] | None:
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
    body = _extract_class_body_attrs(cls_node, source)
    if body.unsupported_reason:
        return None
    attrs: dict[str, str] = {}
    attr_types: dict[str, str] = {}
    for aname in body.attr_order:
        if aname not in body.attr_values or not body.attr_is_pure.get(aname, False):
            return None
        attrs[aname] = body.attr_values[aname]
        if (at := body.attr_annotations.get(aname, '')):
            attr_types[aname] = at
    triv: dict[str, TrivialReturnMethodDecl] = {}
    body_meths: dict[str, _BodyMethodDecl] = {}
    source_lines = source.splitlines()
    for mfn in body.methods:
        if not isinstance(mfn, ast.FunctionDef):
            return None
        if (decl := extract_trivial_return_method_decl(mfn, source)) is not None:
            if decl.kind == 'staticmethod':
                return None
            triv[decl.name] = decl
            continue
        if len(body_meths) >= _MAX_BODY_METHODS_PER_LEAF:
            return None
        if (bdecl := _extract_dispatchable_method_decl(mfn, source, source_lines)) is None:
            return None
        body_meths[bdecl.name] = bdecl
    if not attrs and not triv and not body_meths and not uses_df:
        return None
    return (attrs, attr_types, triv, body_meths, tuple(extra_bases))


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
    for parsed in snapshot.parsed_modules:
        if parsed.file_path != base_file_path and base_name not in parsed.source:
            continue
        tree = parsed.syntax_index.module
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == base_name and node.attr in cm_names:
                return (parsed.file_path, node.lineno, node.attr)
    return None


def _scan_and_rewrite_instance_leaf_refs(
    tree: ast.AST,
    *,
    active_names: frozenset[str],
    excluded_class_ids: frozenset[int],
    base_name: str,
    has_wire_value: bool,
) -> tuple[str, list[_TextSpanEdit], bool, set[str]]:
    unsafe = ''
    spans: list[_TextSpanEdit] = []
    needs_base_import = False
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
        nonlocal unsafe, needs_base_import
        if unsafe or id(node) in excluded_class_ids:
            return
        match node:
            case ast.Import() | ast.ImportFrom():
                return
            case ast.Assign(targets=[ast.Name(id='__all__')]):
                return
            case ast.ClassDef():
                for b in node.bases:
                    if (bn := name_id(b)) in active_names:
                        unsafe = f'class `{node.name}` at line {node.lineno} subclasses `{bn}`.'
                        return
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
                        unsafe = f'`{fn_name}(...)` at line {node.lineno} is constructed with arguments; use `collapse-hollow-subclasses` or `collapse-stateful-leaves-to-enum`.'
                        return
                    referenced.add(fn_name)
                    return
                if fn_name == 'issubclass':
                    for arg in node.args:
                        for sub in ast.walk(arg):
                            if isinstance(sub, ast.Name) and sub.id in active_names:
                                unsafe = f'`issubclass(..., {sub.id})` at line {node.lineno} requires `{sub.id}` to remain a class.'
                                return
                elif fn_name == 'isinstance' and len(node.args) == 2:
                    if (an := name_id(node.args[1])) in active_names:
                        unsafe = f'`isinstance(..., {an})` at line {node.lineno} requires `{an}` to remain a class or use `collapse-stateful-leaves-to-enum`.'
                        return
                    for sub in ast.walk(node.args[1]):
                        if isinstance(sub, ast.Name) and sub.id in active_names:
                            unsafe = f'`isinstance(..., {sub.id})` at line {node.lineno} requires `{sub.id}` to remain a class.'
                            return
                elif not has_wire_value and isinstance(node.func, ast.Attribute) and (name_id(node.func.value) or '') in ('FieldCodec', 'Codec'):
                    for arg in node.args:
                        if (an := name_id(arg)) in active_names:
                            unsafe = f'`{ast.unparse(node.func)}({an})` at line {node.lineno} passes `{an}` to codec.'
                            return
                visit_children(node, _visit)
            case ast.MatchClass():
                if (cn := name_id(node.cls)) in active_names:
                    unsafe = f'`match` class pattern `{cn}` at line {node.lineno} requires a class.'
                    return
                visit_children(node, _visit)
            case ast.Name(id=ident) if ident in active_names:
                if not is_load_context(node.ctx):
                    unsafe = f'`{ident}` is rebound at line {node.lineno}.'
                    return
                if ann_depth > 0:
                    needs_base_import = True
                    spans.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(ident), base_name))
                referenced.add(ident)
            case _:
                visit_children(node, _visit)

    _visit(tree)
    return (unsafe, spans, needs_base_import, referenced)


@dataclass(frozen=True, kw_only=True)
class CollapseFamilyToInstancesOperation(RepositorySourceReprovedOperation):
    subclasses: tuple[SourceRewriteTarget, ...] = ()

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
        has_wire_value = False
        has_register_kind = False
        has_existing_register = False
        has_existing_call = False
        has_dc_in_mro = False

        subclasses_dunder_ancs: list[str] = []
        for sym in linearized_mro:
            leaf = sym.rsplit('.', 1)[-1]
            if sym in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic'):
                continue
            if leaf in _DECLARED_FAMILY_NAMES:
                uses_df = True
                continue
            if leaf == 'WireValue' or leaf == 'ValueFamily':
                has_wire_value = True
                if leaf == 'ValueFamily':
                    has_existing_register = True
                    has_existing_call = True
            NeedsInput.fail_if(leaf in _BLOCKED_BASE_NAMES, f'`{base.qualname}` inherits `{leaf}` and cannot collapse leaves to instances.', NeededInput.PROOF)
            if (anc_facts := index.classes_by_symbol.get(sym)) is not None:
                anc_cls = OverlapClass.for_symbol(snapshot, sym)
                if _has_dataclass_decorator(anc_cls.node):
                    has_dc_in_mro = True
                if '__call__' in anc_facts.method_names:
                    has_existing_call = True
                if 'register_kind' in anc_facts.method_names:
                    has_register_kind = True
                    has_existing_register = True
                elif 'register' in anc_facts.method_names or 'register_instance' in anc_facts.method_names:
                    has_existing_register = True
                for hook in ('__init__', '__new__'):
                    if hook in anc_facts.method_names:
                        raise NeedsInput(f'`{anc_facts.qualname}.{hook}` defines a custom constructor; cannot convert `{base.qualname}` leaves to dataclass instances.', NeededInput.PROOF)
                if _node_accesses_subclasses_dunder(anc_cls.node):
                    subclasses_dunder_ancs.append(anc_cls.qualname)
                if any(isinstance(s, ast.FunctionDef) and s.name == '__init_subclass__' for s in anc_cls.node.body):
                    if not (leaf in _DECLARED_FAMILY_NAMES or leaf == 'ValueFamily' or _ancestor_init_subclass_is_non_enumerating(snapshot, sym)):
                        raise NeedsInput(f'`{anc_cls.qualname}` defines enumerating `__init_subclass__`; cannot collapse leaves to instances.', NeededInput.PROOF)
                for rb in anc_facts.declared_base_names:
                    rleaf = rb.rsplit('.', 1)[-1]
                    if rleaf in _DECLARED_FAMILY_NAMES:
                        uses_df = True
                        if sym != base.symbol:
                            has_df_root_anc = True
                    elif rleaf in ('WireValue', 'ValueFamily'):
                        has_wire_value = True
                        if rleaf == 'ValueFamily':
                            has_existing_register = True
                            has_existing_call = True
                if sym != base.symbol and any(kw.arg == 'affix' for kw in anc_cls.node.keywords):
                    has_df_root_anc = True
            else:
                if (anc_ext := verdicts.ancestor(sym)) is not None:
                    for rb in anc_ext.declared_base_names:
                        if rb.rsplit('.', 1)[-1] in _DECLARED_FAMILY_NAMES:
                            uses_df = True

        if subclasses_dunder_ancs and not has_register_kind:
            raise NeedsInput(f'`{subclasses_dunder_ancs[0]}` calls `.__subclasses__()`; collapsing leaves to instances would break discovery.', NeededInput.PROOF)

        if not (uses_df or has_existing_register):
            if (reg_ref := _registered_family_refusal_reason(snapshot, base, allow_declared_family=True, allow_value_family=True)):
                raise NeedsInput(reg_ref, NeededInput.SOURCE_CHANGE)
        if (open_ref := _open_extension_ancestor_refusal_reason(snapshot, base)):
            raise NeedsInput(open_ref, NeededInput.SOURCE_CHANGE)
        if (kw_ref := _class_keyword_refusal_reason(base.node, allow_standard_metaclass=True, allow_declared_name=uses_df)):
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
        NeedsInput.fail_if(len(leaf_objs) < 2, f'`{base.qualname}` needs at least 2 leaf subclasses to collapse to instances (found {len(leaf_objs)}).', NeededInput.PROOF)

        base_params = _dataclass_params_for_class(snapshot, base) if has_dc_in_mro else ()
        NeedsInput.fail_if(any(not p.has_default for p in base_params), f'`{base.qualname}` has required dataclass fields without defaults; cannot synthesize singleton instances.', NeededInput.PROOF)
        existing_param_names = frozenset(p.name for p in base_params)

        affix = _extract_affix_keyword(base.node) if uses_df else ''
        specs: list[_InstanceLeafSpec] = []
        attr_order: list[str] = []
        attr_types: dict[str, str] = {}
        triv_order: list[str] = []
        body_order: list[str] = []
        allow_extra_caps = has_register_kind or (uses_df and not has_existing_register)
        is_full_collapse = len(leaf_objs) == len(all_direct_syms)
        base_mro_set = frozenset(linearized_mro)
        for leaf in leaf_objs:
            NeedsInput.fail_if(index.descendant_symbols(leaf.symbol), f'Leaf `{leaf.qualname}` has subclasses.', NeededInput.PROOF)
            NeedsInput.fail_if(leaf.facts.is_abstract, f'Leaf `{leaf.qualname}` is abstract.', NeededInput.PROOF)
            for reason in (
                _registered_family_refusal_reason(snapshot, leaf, allow_declared_family=True, allow_value_family=has_existing_register),
                _open_extension_ancestor_refusal_reason(snapshot, leaf),
            ):
                NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
            leaf_parsed = parsed_by_path[leaf.file_path]
            NeedsInput.fail_if((sr := _string_import_refusal_reason(snapshot, leaf_parsed.module_name, leaf.facts.simple_name)), sr, NeededInput.PROOF)
            extracted = _is_callable_leaf_body_ok(leaf.node, leaf_parsed.source, base.facts.simple_name, uses_df=uses_df or has_existing_register, allow_extra_caps=allow_extra_caps)
            NeedsInput.fail_if(extracted is None, f'Leaf `{leaf.qualname}` is not a pure-data / 1-2 method leaf.', NeededInput.PROOF)
            assert extracted is not None
            lattrs, ltypes, ltriv, lbody, lextras = extracted
            if lextras:
                for eb_sym in leaf.facts.resolved_base_symbols:
                    if eb_sym == base.symbol:
                        continue
                    try:
                        eb_mro = tuple(verdicts.linearized(eb_sym))
                    except (ValueError, NeedsInput):
                        eb_mro = (eb_sym,)
                    for anc_eb in eb_mro:
                        if anc_eb in base_mro_set or anc_eb in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic'):
                            continue
                        eb_facts = index.classes_by_symbol.get(anc_eb)
                        if eb_facts is None:
                            raise NeedsInput(f'Leaf `{leaf.qualname}` inherits external base `{anc_eb}`; only empty local marker capabilities can pass via `capabilities=`.', NeededInput.PROOF)
                        if eb_facts.method_names or eb_facts.dataclass_declaration.generates_construction:
                            raise NeedsInput(f'Leaf `{leaf.qualname}` inherits behavioral mixin `{eb_facts.simple_name}`; only empty marker capabilities can pass via `capabilities=`.', NeededInput.PROOF)
                        eb_cls = OverlapClass.for_symbol(snapshot, anc_eb)
                        for st in eb_cls.node.body:
                            if isinstance(st, ast.Pass):
                                continue
                            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and (isinstance(st.value.value, str) or st.value.value is Ellipsis):
                                continue
                            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == '__slots__':
                                continue
                            raise NeedsInput(f'Leaf `{leaf.qualname}` inherits attribute-bearing mixin `{eb_facts.simple_name}`; only empty marker capabilities can pass via `capabilities=`.', NeededInput.PROOF)
            for aname in lattrs:
                if aname not in attr_order:
                    attr_order.append(aname)
                if aname not in attr_types and aname in ltypes:
                    attr_types[aname] = ltypes[aname]
            for mname in ltriv:
                if mname not in triv_order:
                    triv_order.append(mname)
            for mname in lbody:
                if mname not in body_order:
                    body_order.append(mname)
            dname = _extract_declared_name(leaf.node, leaf.facts.simple_name, affix, _extract_class_body_attrs(leaf.node, leaf_parsed.source)) if uses_df else leaf.facts.simple_name
            specs.append(_InstanceLeafSpec(cls_obj=leaf, module_name=leaf_parsed.module_name, declared_name=dname, class_attrs=lattrs, class_attr_types=ltypes, trivial_methods=ltriv, extra_marker_bases=lextras, body_methods=lbody))

        base_fn_by_name = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
        base_abs_assign_by_name: dict[str, ast.Assign] = {}
        for st in base.node.body:
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and _decorator_leaf_name(st.value.func) == 'abstractmethod':
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        base_abs_assign_by_name[tgt.id] = st

        anc_concrete_methods: set[str] = set()
        seen_concrete_mro: set[str] = set()
        unimpl_abstract: set[str] = set()
        for sym in linearized_mro:
            if (af := index.classes_by_symbol.get(sym)) is None:
                continue
            ac = OverlapClass.for_symbol(snapshot, sym)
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

        # Any method that has BOTH trivial and multi-stmt implementations across leaves stays unified under body_order (called via _fn_mname(self, ...))
        triv_only_order = [m for m in triv_order if m not in body_order]
        collapsed_names = frozenset((*attr_order, *triv_only_order, *body_order))
        cm_reading_hits = _base_classmethods_reading_attrs(base.node, collapsed_names)
        cm_triv_names: list[str] = []
        triv_meta: dict[str, tuple[TrivialReturnMethodDecl, bool, bool]] = {}
        for mname in triv_only_order:
            defining = [sp.trivial_methods[mname] for sp in specs if mname in sp.trivial_methods]
            first_d = defining[0]
            NeedsInput.fail_if(any(d.sig_shape() != first_d.sig_shape() for d in defining), f'Trivial method `{mname}` has inconsistent signatures across leaves of `{base.qualname}`.', NeededInput.PROOF)
            all_def_t = len(defining) == len(specs)
            bfn = base_fn_by_name.get(mname)
            if not all_def_t:
                base_is_concrete_t = bfn is not None and not _fn_is_abstract(bfn)
                if not base_is_concrete_t and mname not in anc_concrete_methods:
                    raise NeedsInput(f'Method `{mname}` is missing on some leaves of `{base.qualname}` and has no concrete base default.', NeededInput.PROOF)
            if bfn is not None and any(_decorator_leaf_name(d) == 'classmethod' for d in bfn.decorator_list):
                cm_triv_names.append(mname)
            any_recv = any(d.uses_recv for d in defining)
            rep = merge_base_method_signature(bfn, first_d, base_parsed.source, force_uses_recv=any_recv) if bfn is not None else replace(first_d, uses_recv=any_recv)
            triv_meta[mname] = (rep, all_def_t, all(d.is_constant_value for d in defining))

        body_meta: dict[str, tuple[_BodyMethodDecl, bool, ast.FunctionDef | None]] = {}
        for mname in body_order:
            defining_b = [sp.body_methods[mname] for sp in specs if mname in sp.body_methods]
            first_bd = defining_b[0]
            NeedsInput.fail_if(any(d.sig_key() != first_bd.sig_key() for d in defining_b), f'Method `{mname}` has inconsistent signatures across leaves of `{base.qualname}`.', NeededInput.PROOF)
            for sp in specs:
                if mname in sp.trivial_methods:
                    td = sp.trivial_methods[mname]
                    if td.kind != first_bd.kind or td.param_names != first_bd.param_names or td.kwonly_names != first_bd.kwonly_names or td.has_vararg != first_bd.has_vararg or td.has_kwarg != first_bd.has_kwarg:
                        raise NeedsInput(f'Method `{mname}` has inconsistent signatures across leaves of `{base.qualname}`.', NeededInput.PROOF)
            all_def_b = all(mname in sp.body_methods or mname in sp.trivial_methods for sp in specs)
            bfn_b = base_fn_by_name.get(mname)
            base_is_concrete_b = bfn_b is not None and not _fn_is_abstract(bfn_b)
            if not all_def_b and not base_is_concrete_b and mname not in anc_concrete_methods:
                raise NeedsInput(f'Method `{mname}` is missing on some leaves of `{base.qualname}` and has no concrete base default.', NeededInput.PROOF)
            body_meta[mname] = (first_bd, all_def_b, bfn_b if base_is_concrete_b else None)

        remaining_abstract = unimpl_abstract - frozenset((*triv_only_order, *body_order))
        if remaining_abstract:
            raise NeedsInput(f'`{base.qualname}` has unimplemented abstract method(s) {sorted(remaining_abstract)}; cannot instantiate.', NeededInput.PROOF)

        cm_to_demote: list[tuple[str, ast.FunctionDef | ast.Assign]] = [h for h in cm_reading_hits if h[0] not in triv_meta and h[0] not in body_meta]
        demoted_set = set((*(n for n, _ in cm_to_demote), *cm_triv_names))
        if demoted_set:
            changed = True
            while changed:
                changed = False
                for st_cm in base.node.body:
                    if isinstance(st_cm, ast.FunctionDef) and st_cm.name not in demoted_set and st_cm.name not in triv_meta and st_cm.name not in body_meta and any(_decorator_leaf_name(d) == 'classmethod' for d in st_cm.decorator_list):
                        cls_p = st_cm.args.args[0].arg if st_cm.args.args else 'cls'
                        if any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cls_p and n.attr in demoted_set for n in ast.walk(st_cm)):
                            cm_to_demote.append((st_cm.name, st_cm))
                            demoted_set.add(st_cm.name)
                            changed = True
        all_demoted_cm_names = frozenset(demoted_set)
        if all_demoted_cm_names:
            if not is_full_collapse:
                first_cm = next(iter(sorted(all_demoted_cm_names)))
                raise NeedsInput(f'`{base.qualname}.{first_cm}` is a `@classmethod` reading collapsed attribute(s) with uncollapsed subclasses remaining; convert it to an instance method first.', NeededInput.PROOF)
            if (direct_hit := _base_direct_classmethod_call_hit(snapshot, base.facts.simple_name, base.file_path, id(base.node), all_demoted_cm_names)) is not None:
                raise NeedsInput(f'`{direct_hit[0]}:{direct_hit[1]}` calls `{base.facts.simple_name}.{direct_hit[2]}` on the base class directly; cannot demote `@classmethod` to instance method.', NeededInput.PROOF)

        anc_has_members = any((af := index.classes_by_symbol.get(sym)) is not None and 'members' in af.method_names for sym in linearized_mro[1:])
        if uses_df and not has_existing_register and has_df_root_anc:
            raise NeedsInput(f'`{base.qualname}` is a non-root `DeclaredFamily` intermediate without a shared `register_kind`/`register` authority on its root; collapsing leaves locally would hide them from root registry queries.', NeededInput.PROOF)
        if uses_df and not has_existing_register and ('members_with' in base_fn_by_name or 'member_named' in base_fn_by_name):
            raise NeedsInput(f'`{base.qualname}` defines custom `members_with`/`member_named`; cannot inject `_registered_instances` without overriding its custom registry.', NeededInput.PROOF)
        if uses_df and not has_existing_register and _class_has_dataclass_flag(base.node, 'slots'):
            raise NeedsInput(f'`{base.qualname}` is a `slots=True` `DeclaredFamily`; cannot bind per-instance `declared_name` via `register_instance`.', NeededInput.PROOF)
        if uses_df and not has_existing_register and not _has_dataclass_decorator(base.node):
            for st_a in base.node.body:
                if isinstance(st_a, ast.AnnAssign) and isinstance(st_a.target, ast.Name) and st_a.target.id in attr_order:
                    ann_s = ast.unparse(st_a.annotation)
                    if 'type[' in ann_s or 'Type[' in ann_s:
                        raise NeedsInput(f'`{base.qualname}.{st_a.target.id}` has `type[...]` annotation; converting a `DeclaredFamily` with `type[...]` fields to `@dataclass` breaks `FieldCodec` wire encoding.', NeededInput.PROOF)

        used_df_apis: frozenset[str] = frozenset()
        if uses_df:
            df_tracked = frozenset({base.facts.simple_name, *(sp.simple_name for sp in specs)})
            if not has_wire_value and not has_register_kind and (df_hit := _find_declared_family_usage_hit(snapshot, df_tracked, allow_enum_compat_apis=True)) is not None:
                raise NeedsInput(f'`{df_hit[0]}:{df_hit[1]}` {df_hit[2]}; collapsing `{base.qualname}` leaves to instances would break class-based `DeclaredFamily` consumers.', NeededInput.PROOF)
            self_cls_apis = {n.attr for n in ast.walk(base.node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ('cls', 'self')}
            used_df_apis = _collect_enum_compat_df_apis(snapshot, df_tracked) | (self_cls_apis & frozenset({'members', 'members_with', 'names', 'member_names', 'declared_names', 'by_name', 'member_named', 'recorded_member', 'decode', 'member_selected', 'external_names', 'assessment_for', 'selection_key', 'display_label', 'compact_name'}))

        specs_by_name = {sp.simple_name: sp for sp in specs}
        dropped_by_mod: dict[str, set[str]] = defaultdict(set)
        for sp in specs:
            dropped_by_mod[sp.module_name].add(sp.simple_name)
        frozen_dropped = {m: frozenset(ns) for m, ns in dropped_by_mod.items()}
        all_leaf_names = frozenset(specs_by_name)

        # Scan all modules for unsafe references (`issubclass`, `isinstance`, construction with args) and type annotations
        per_module_spans: dict[str, tuple[ParsedModule, list[_TextSpanEdit], bool, set[str]]] = {}
        all_referenced_leaves: set[str] = set()
        for parsed in snapshot.parsed_modules:
            if parsed.file_path != base.file_path and not any(n in parsed.source for n in all_leaf_names):
                continue
            tree_mod = parsed.syntax_index.module
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            active = _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=specs_by_name, dropped_by_module=frozen_dropped)
            if not active:
                continue
            excl = frozenset(id(parsed.syntax_index.classes_by_line[sp.cls_obj.node.lineno]) for sp in active.values() if sp.cls_obj.file_path == parsed.file_path and sp.cls_obj.node.lineno in parsed.syntax_index.classes_by_line)
            unsafe, sp_edits, need_bimp, refd = _scan_and_rewrite_instance_leaf_refs(tree_mod, active_names=frozenset(active), excluded_class_ids=excl, base_name=base.facts.simple_name, has_wire_value=has_wire_value)
            NeedsInput.fail_if(unsafe, f'`{parsed.file_path}`: {unsafe}', NeededInput.PROOF)
            all_referenced_leaves.update(refd)
            if sp_edits or need_bimp:
                per_module_spans[parsed.file_path] = (parsed, sp_edits, need_bimp, refd)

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
                        if is_self_base and best_cv_st is None and (is_cv or st.value is not None):
                            best_cv_st = st
                        if st.value is not None:
                            return (best_ann or ann_s, ast.unparse(st.value), best_cv_st, ac.file_path, st.value)
                    elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname:
                        if is_self_base and best_cv_st is None:
                            best_cv_st = st
                        return (best_ann, ast.unparse(st.value), best_cv_st, ac.file_path, st.value)
            return (best_ann, '', best_cv_st, base.file_path, None)

        # NEVER inject `declared_name: str = ''` onto a `DeclaredFamily` class body (crashes FamilyMeta.__new__!)
        if has_existing_register and not uses_df and not has_register_kind and 'declared_name' not in existing_param_names:
            _, _, cv_dn = _base_attr_annotation_and_default(base.node, 'declared_name')
            dn_line = f"{body_indent}declared_name: str = ''\n"
            if cv_dn is not None:
                base_raw_spans.append((cv_dn.lineno, cv_dn.end_lineno or cv_dn.lineno, (dn_line,)))
            else:
                added_fields.append(dn_line)

        for aname in attr_order:
            if aname in existing_param_names:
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
            else:
                f_line = f'{body_indent}{aname}: {ann} | None = None\n'
            if cv_st is not None:
                base_raw_spans.append((cv_st.lineno, cv_st.end_lineno or cv_st.lineno, (f_line,)))
            else:
                added_fields.append(f_line)

        for mname in (*triv_only_order, *body_order):
            added_fields.append(f'{body_indent}_fn_{mname}: object = None\n')

        added_methods: list[str] = []
        for mname in triv_only_order:
            meta, all_def, all_const = triv_meta[mname]
            ret_ann = f' -> {meta.return_type_src}' if meta.return_type_src else ''
            prefix = '' if meta.is_void_expr else 'return '
            bfn = base_fn_by_name.get(mname)
            bfn_concrete = bfn if (bfn is not None and not _fn_is_abstract(bfn)) else None
            super_parts_t = [*meta.param_names, *(f'*{meta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if meta.has_vararg), *(f'{k}={k}' for k in meta.kwonly_names), *(f'**{meta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if meta.has_kwarg)]
            super_args_t = ', '.join(super_parts_t)
            if meta.kind == 'property':
                call_expr = f'self._fn_{mname}' if all_const else f'self._fn_{mname}({meta.call_args_src})'
                if all_def:
                    mlines: tuple[str, ...] = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: {prefix}{call_expr}\n')
                elif bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}:\n', f'{body_indent}    if self._fn_{mname} is not None: {prefix}{call_expr}\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                else:
                    mlines = (f'{body_indent}@property\n', f'{body_indent}def {mname}(self){ret_ann}: return {call_expr} if self._fn_{mname} is not None else super().{mname}\n')
            else:
                pstr = f'self, {meta.sig_params_src}' if meta.sig_params_src else 'self'
                call_expr = f'self._fn_{mname}' if all_const else f'self._fn_{mname}({meta.call_args_src})'
                if all_def:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: {prefix}{call_expr}\n',)
                elif bfn_concrete is not None and (def_ls := _extract_dedented_body_lines(bfn_concrete.body[1:] if len(bfn_concrete.body) >= 2 and isinstance(bfn_concrete.body[0], ast.Expr) and isinstance(bfn_concrete.body[0].value, ast.Constant) and isinstance(bfn_concrete.body[0].value.value, str) else bfn_concrete.body, base_src_lines)):
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if self._fn_{mname} is not None: {prefix}{call_expr}\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                elif meta.is_void_expr:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if self._fn_{mname} is not None: {call_expr}\n', f'{body_indent}    else: super().{mname}({super_args_t})\n')
                else:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {call_expr} if self._fn_{mname} is not None else super().{mname}({super_args_t})\n',)
            if bfn is not None:
                s_l = bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno
                base_raw_spans.append((s_l, bfn.end_lineno or bfn.lineno, mlines))
            elif (abs_asgn := base_abs_assign_by_name.get(mname)) is not None:
                base_raw_spans.append((abs_asgn.lineno, abs_asgn.end_lineno or abs_asgn.lineno, mlines))
            else:
                added_methods.extend(mlines)

        for mname in body_order:
            bmeta, all_def_b, bfn_default = body_meta[mname]
            ret_ann = f' -> {bmeta.return_type_src}' if bmeta.return_type_src else ''
            cargs = bmeta.call_args_src or bmeta.recv_name
            super_parts = [*bmeta.param_names, *(f'*{bmeta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_vararg), *(f'{k}={k}' for k in bmeta.kwonly_names), *(f'**{bmeta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_kwarg)]
            super_args = ', '.join(super_parts)
            if bmeta.kind == 'property':
                p_hdr = (f'{body_indent}@property\n', f'{body_indent}def {mname}({bmeta.recv_name}){ret_ann}:')
                if all_def_b:
                    mlines = (p_hdr[0], f'{p_hdr[1]} return {bmeta.recv_name}._fn_{mname}({bmeta.recv_name})\n')
                elif bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    mlines = (p_hdr[0], f'{p_hdr[1]}\n', f'{body_indent}    if {bmeta.recv_name}._fn_{mname} is not None: return {bmeta.recv_name}._fn_{mname}({bmeta.recv_name})\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                else:
                    mlines = (p_hdr[0], f'{p_hdr[1]} return {bmeta.recv_name}._fn_{mname}({bmeta.recv_name}) if {bmeta.recv_name}._fn_{mname} is not None else super().{mname}\n')
            else:
                pstr = f'{bmeta.recv_name}, {bmeta.sig_params_src}' if bmeta.sig_params_src else bmeta.recv_name
                if all_def_b:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {bmeta.recv_name}._fn_{mname}({cargs})\n',)
                elif bfn_default is not None and (def_ls := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}:\n', f'{body_indent}    if {bmeta.recv_name}._fn_{mname} is not None: return {bmeta.recv_name}._fn_{mname}({cargs})\n', *(f'{body_indent}    {dl}\n' if dl else '\n' for dl in def_ls))
                else:
                    mlines = (f'{body_indent}def {mname}({pstr}){ret_ann}: return {bmeta.recv_name}._fn_{mname}({cargs}) if {bmeta.recv_name}._fn_{mname} is not None else super().{mname}({super_args})\n',)
            if (bfn := base_fn_by_name.get(mname)) is not None:
                s_l = bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno
                base_raw_spans.append((s_l, bfn.end_lineno or bfn.lineno, mlines))
            elif (abs_asgn := base_abs_assign_by_name.get(mname)) is not None:
                base_raw_spans.append((abs_asgn.lineno, abs_asgn.end_lineno or abs_asgn.lineno, mlines))
            else:
                added_methods.extend(mlines)

        for _cm_name, cm_st in cm_to_demote:
            if isinstance(cm_st, ast.FunctionDef):
                for dec in cm_st.decorator_list:
                    if _decorator_leaf_name(dec) == 'classmethod':
                        base_raw_spans.append((dec.lineno, dec.end_lineno or dec.lineno, ()))
                        break
            elif isinstance(cm_st, ast.Assign) and isinstance(cm_st.value, ast.Call) and cm_st.value.args:
                inner_src = ast.get_source_segment(base_parsed.source, cm_st.value.args[0]) or ast.unparse(cm_st.value.args[0])
                lhs_indent = ' ' * cm_st.col_offset
                base_raw_spans.append((cm_st.lineno, cm_st.end_lineno or cm_st.lineno, (f'{lhs_indent}{_cm_name} = {inner_src}\n',)))

        if not has_existing_call:
            added_methods.append(f'{body_indent}def __call__(self): return self\n')

        has_synth_caps = uses_df and not has_existing_register and any(sp.extra_marker_bases for sp in specs)
        if has_synth_caps and '_spec_capabilities' not in existing_param_names:
            added_fields.append(f'{body_indent}_spec_capabilities: tuple[type, ...] = ()\n')

        reg_method = 'register' if has_existing_register else 'register_instance'
        if uses_df and not has_existing_register:
            added_fields.append(f'{body_indent}_registered_instances = []\n')
            added_methods.append(f"{body_indent}register_instance = classmethod(lambda cls, name, m: (object.__setattr__(m, 'declared_name', name), cls._registered_instances.append(m), m)[2])\n")
            if 'members_with' not in base_fn_by_name:
                cap_pred = '(isinstance(m, cap) or any(issubclass(c, cap) for c in m._spec_capabilities))' if has_synth_caps else 'isinstance(m, cap)'
                added_methods.append(f'{body_indent}members_with = classmethod(lambda cls, cap: (*super({base.facts.simple_name}, cls).members_with(cap), *(m for m in cls._registered_instances if isinstance(m, cls) and {cap_pred})))\n')
            if 'member_named' not in base_fn_by_name:
                added_methods.append(f'{body_indent}member_named = classmethod(lambda cls, name: hit if (hit := next((m for m in cls._registered_instances if isinstance(m, cls) and m.declared_name == name), None)) is not None else super({base.facts.simple_name}, cls).member_named(name))\n')
            if used_df_apis & frozenset({'members', 'members_with', 'names', 'member_names', 'declared_names', 'by_name', 'member_named', 'recorded_member', 'decode', 'member_selected', 'external_names', 'assessment_for'}):
                if 'members' in used_df_apis and 'members' not in base_fn_by_name:
                    if anc_has_members:
                        added_methods.append(f'{body_indent}members = classmethod(lambda cls: (*super({base.facts.simple_name}, cls).members(), *(m for m in cls._registered_instances if isinstance(m, cls))))\n')
                    else:
                        added_methods.append(f'{body_indent}members = classmethod(lambda cls: cls.members_with(cls))\n')
                if 'by_name' in used_df_apis and 'by_name' not in base_fn_by_name:
                    added_methods.append(f'{body_indent}by_name = classmethod(lambda cls: {{m.declared_name: m for m in cls.members_with(cls)}})\n')
                if 'recorded_member' in used_df_apis and 'recorded_member' not in base_fn_by_name:
                    added_methods.append(f'{body_indent}recorded_member = classmethod(lambda cls, name: hit if (hit := next((m for m in cls._registered_instances if isinstance(m, cls) and m.declared_name == name), None)) is not None else super({base.facts.simple_name}, cls).recorded_member(name))\n')
                if ('selection_key' in used_df_apis or 'member_selected' in used_df_apis) and 'selection_key' not in base_fn_by_name:
                    added_methods.append(f'{body_indent}def selection_key(self): return self.declared_name\n')
                if 'display_label' in used_df_apis and 'display_label' not in base_fn_by_name:
                    added_methods.append(f"{body_indent}def display_label(self): return self.declared_name.replace('_', ' ').replace('-', ' ').title()\n")
                if 'compact_name' in used_df_apis and 'compact_name' not in base_fn_by_name:
                    added_methods.append(f'{body_indent}def compact_name(self): return self.declared_name\n')

        # Compute leaf replacements IN PLACE (zero import cycles!)
        rationale = self.rationale_text(f'Collapses {len(specs)} leaf subclass(es) of `{base.qualname}` into typed `{base.facts.simple_name}` instances in place.')
        edits: list[NominalSourceEdit] = []
        total_deleted_leaf_lines = 0
        total_added_leaf_lines = 0
        leaf_replaced_lines_by_file: dict[str, set[int]] = defaultdict(set)
        used_helper_names_by_file: dict[str, set[str]] = defaultdict(set)

        base_name = base.facts.simple_name
        for sp in specs:
            leaf_indent = ' ' * sp.cls_obj.node.col_offset
            kw_parts: list[str] = []
            if has_existing_register and not uses_df and not has_register_kind:
                kw_parts.append(f'declared_name={sp.declared_name!r}')
            for aname in attr_order:
                if aname in sp.class_attrs:
                    kw_parts.append(f'{aname}={sp.class_attrs[aname]}')
            for mname in triv_only_order:
                if mname in sp.trivial_methods:
                    decl = sp.trivial_methods[mname]
                    meta, _, all_const = triv_meta[mname]
                    if all_const:
                        kw_parts.append(f'_fn_{mname}={decl.return_expr_src}')
                    else:
                        lp = decl.lambda_params_src
                        if meta.uses_recv and not decl.uses_recv:
                            r = decl.recv_name or 'self'
                            lp = f'{r}, {lp}' if lp else r
                        lam = f'lambda {lp}: {decl.return_expr_src}' if lp else f'lambda: {decl.return_expr_src}'
                        kw_parts.append(f'_fn_{mname}={lam}')
            helper_lines: list[str] = []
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
                    hname = f'_{sp.simple_name.lower()}_{mname}'
                    while hname in lb.all_bound or hname in used_helper_names_by_file[fp]:
                        hname += '_impl'
                    used_helper_names_by_file[fp].add(hname)
                    pstr = f'{bd.recv_name}, {bd.sig_params_src}' if bd.sig_params_src else bd.recv_name
                    ret_ann = f' -> {bd.return_type_src}' if bd.return_type_src else ''
                    if len(bd.body_lines) == 1 and not bd.body_lines[0].startswith(('if ', 'for ', 'while ', 'try:', 'with ', 'match ', 'def ', 'class ')):
                        helper_lines.append(f'{leaf_indent}def {hname}({pstr}){ret_ann}: {bd.body_lines[0]}\n')
                    else:
                        helper_lines.append(f'{leaf_indent}def {hname}({pstr}){ret_ann}:\n')
                        for bl in bd.body_lines:
                            helper_lines.append(f'{leaf_indent}    {bl}\n' if bl else '\n')
                    kw_parts.append(f'_fn_{mname}={hname}')
                elif mname in sp.trivial_methods:
                    decl = sp.trivial_methods[mname]
                    lp = decl.lambda_params_src
                    r = decl.recv_name or 'self'
                    if not decl.uses_recv:
                        lp = f'{r}, {lp}' if lp else r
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
            elif uses_df and not has_existing_register:
                rhs = f'{base_name}.register_instance({sp.declared_name!r}, {ctor_expr})'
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
        if base_is_dc and not base_is_kw and added_fields:
            added_fields.insert(0, f'{body_indent}_: KW_ONLY\n')
            needs_kw_only_imp = True
        if needs_kw_only_imp and 'KW_ONLY' not in base_bindings.all_bound:
            base_extra_imports.append('from dataclasses import KW_ONLY')
        if needs_classvar_imp and 'ClassVar' not in base_bindings.all_bound:
            base_extra_imports.append('from typing import ClassVar')

        base_added_lines_count = (1 if needs_dataclass_imp else 0) + len(added_fields) + len(added_methods) + len(base_extra_imports)
        net_est = base_added_lines_count + total_added_leaf_lines - total_deleted_leaf_lines
        if net_est > 0:
            raise NeedsInput(f'collapsing {len(specs)} leaf(ves) of `{base.qualname}` to instances is non-compressing ({net_est:+d} net LOC); skip.', NeededInput.PROOF)

        dc_dec_line = f'{base_indent}@dataclass(frozen=True, kw_only=True)\n'
        if needs_dataclass_imp:
            collapsed_syms = frozenset(sp.cls_obj.symbol for sp in specs)
            rel_frozen = False
            rel_mutable = False
            for rsym in (*linearized_mro[1:], *(ds for ds in index.descendant_symbols(base.symbol) if ds not in collapsed_syms)):
                if rsym not in index.classes_by_symbol:
                    continue
                rc = OverlapClass.for_symbol(snapshot, rsym)
                if _has_dataclass_decorator(rc.node):
                    if _class_has_dataclass_flag(rc.node, 'frozen'):
                        rel_frozen = True
                    else:
                        rel_mutable = True
            if rel_frozen and rel_mutable:
                raise NeedsInput(f'`{base.qualname}` has both frozen and non-frozen `@dataclass` relatives; cannot add `@dataclass` without breaking dataclass inheritance.', NeededInput.PROOF)
            if rel_mutable:
                dc_dec_line = f'{base_indent}@dataclass(kw_only=True)\n'

        is_single_line_base = bool(base.node.body) and base.node.body[0].lineno == base.node.lineno
        only_stub = len(base.node.body) == 1 and (isinstance(base.node.body[0], ast.Pass) or (isinstance(base.node.body[0], ast.Expr) and isinstance(base.node.body[0].value, ast.Constant) and base.node.body[0].value.value is Ellipsis))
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
                replaced_inline = tuple(line for s, e, ls in base_raw_spans if s <= base.node.lineno <= e for line in ls)
                if replaced_inline:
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
        if base_extra_imports:
            edits.append(_append_import_lines_edit(base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(leaf_replaced_lines_by_file.get(base.file_path, ())), rationale))

        # Apply annotation rewrites across consumers
        for fp, (parsed, sp_edits, need_bimp, _refd) in per_module_spans.items():
            edits.extend(_coalesce_line_span_edits(fp, parsed.source, sp_edits, frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))
            if need_bimp and fp != base.file_path:
                b = _bindings_for_parsed_module(parsed, parsed.module_name, fp)
                b.collect_module(parsed.syntax_index.module)
                if base_name not in b.all_bound:
                    edits.append(_append_import_lines_edit(fp, parsed.source, parsed.syntax_index.module, b.import_nodes, (f'from {base_parsed.module_name} import {base_name}',), frozenset(leaf_replaced_lines_by_file.get(fp, ())), rationale))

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
