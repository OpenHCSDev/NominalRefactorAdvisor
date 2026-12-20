"""Collapse dataclass converter chains while preserving their declared constructors."""

from __future__ import annotations

import ast
from abc import ABC
import dataclasses
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import singledispatch
import os
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import (
    alias_names,
    capture_names,
    declared_annotations,
    end_line_numbers,
    import_modules,
    optional_values,
)
from nominal_refactor_advisor.ast_projection import (
    ComprehensionVisitor,
    ForLoopVisitor,
    LoadContextProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactDataclassFieldDeclaration,
    CompactIndexedClass,
    CompactModuleClassHeader,
    NotStandardDataclass,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    IntegerPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    RequiredIntegerPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.dataclass_projectors import CONSTRUCTOR_DATACLASS_PROJECTOR
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.module_move_registration_wiring import _CallsProbe
from nominal_refactor_advisor.refactors.sibling_override_block import _method_binding_kind
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.source_geometry import SourceByteSpan

_DC_FIELD_FN_NAME: str = dataclasses.field.__name__
_DC_DEFAULT_KW: str = dataclasses.Field.default.__name__  # type: ignore[misc,union-attr]
_DC_FACTORY_KW: str = dataclasses.Field.default_factory.__name__  # type: ignore[misc,union-attr]
_DC_INIT_KW: str = dataclasses.Field.init.__name__  # type: ignore[misc,union-attr,attr-defined]
_BUILTIN_FACTORIES: Mapping[str, str] = {"list": "[]", "dict": "{}", "tuple": "()"}
_UNWRAP_FIRST_ARG_WRAPPERS: frozenset[str] = frozenset({"Annotated", "Optional"})
_UNION_WRAPPERS: frozenset[str] = frozenset({"Union"})
_SINGLE_ARG_ITERABLE_HEADS: frozenset[str] = frozenset(
    {
        "AbstractSet",
        "AsyncIterable",
        "AsyncIterator",
        "Collection",
        "Deque",
        "FrozenSet",
        "Iterable",
        "Iterator",
        "List",
        "MutableSequence",
        "MutableSet",
        "Reversible",
        "Sequence",
        "Set",
        "deque",
        "frozenset",
        "list",
        "set",
    }
)
_TUPLE_HEADS: frozenset[str] = frozenset({"Tuple", "tuple"})
_SAFE_DEFAULT_BUILTINS: frozenset[str] = frozenset(
    {
        "False",
        "None",
        "True",
        "bool",
        "bytes",
        "float",
        "frozenset",
        "int",
        "set",
        "str",
        "tuple",
    }
)


def _node_end_line(node: ast.stmt | ast.expr | ast.keyword) -> int:
    ends = end_line_numbers(node)
    return ends[0] if ends else node.lineno


def _keyword_named_pairs(keywords: Sequence[ast.keyword]) -> tuple[tuple[str, ast.keyword], ...] | None:
    named: list[tuple[str, ast.keyword]] = []
    for kw in keywords:
        name = kw.arg or ""
        if not name:
            return None
        named.append((name, kw))
    return tuple(named)


def _iter_named_keywords(keywords: Sequence[ast.keyword]) -> tuple[tuple[str, ast.keyword], ...]:
    named: list[tuple[str, ast.keyword]] = []
    for kw in keywords:
        name = kw.arg or ""
        if name:
            named.append((name, kw))
    return tuple(named)


def _has_kw_splat(keywords: Sequence[ast.keyword]) -> bool:
    return len(_iter_named_keywords(keywords)) != len(keywords)


@singledispatch
def extract_pure_attr_chain(node: ast.AST) -> tuple[str, ...]:
    del node
    return ()


@extract_pure_attr_chain.register
def _chain_name(node: ast.Name) -> tuple[str, ...]:
    return (node.id,)


@extract_pure_attr_chain.register
def _chain_attr(node: ast.Attribute) -> tuple[str, ...]:
    prefix = extract_pure_attr_chain(node.value)
    return (*prefix, node.attr) if prefix else ()


@singledispatch
def extract_field_projection(node: ast.AST) -> tuple[tuple[str, ...], str, bool] | None:
    """Return `(source_parts, field_name, is_subscript)` for pure `src.f` or `src['f']`."""
    parts = extract_pure_attr_chain(node)
    if len(parts) >= 2:
        return (parts[:-1], parts[-1], False)
    return None


@extract_field_projection.register
def _proj_subscript(node: ast.Subscript) -> tuple[tuple[str, ...], str, bool] | None:
    base = extract_pure_attr_chain(node.value)
    key = _string_constant(node.slice)
    if base and key:
        return (base, key, True)
    return None


@singledispatch
def _tuple_elts(node: ast.AST) -> tuple[ast.expr, ...]:
    del node
    return ()


@_tuple_elts.register
def _tuple_elts_node(node: ast.Tuple) -> tuple[ast.expr, ...]:
    return tuple(node.elts)


@singledispatch
def _is_ellipsis(node: ast.AST) -> bool:
    del node
    return False


@_is_ellipsis.register
def _is_ellipsis_const(node: ast.Constant) -> bool:
    return node.value is Ellipsis


@singledispatch
def _is_none_type_expr(node: ast.AST) -> bool:
    del node
    return False


@_is_none_type_expr.register
def _is_none_const(node: ast.Constant) -> bool:
    return node.value is None


@_is_none_type_expr.register
def _is_none_name(node: ast.Name) -> bool:
    return node.id == "None"


@singledispatch
def _is_bitor_op(op: ast.AST) -> bool:
    del op
    return False


@_is_bitor_op.register
def _is_bitor_true(op: ast.BitOr) -> bool:
    del op
    return True


def _parse_string_type_expr(node: ast.Constant) -> ast.expr | None:
    raw = _string_constant(node)
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError:
        return None


@singledispatch
def extract_annotation_base(node: ast.AST) -> tuple[str, ...]:
    return extract_pure_attr_chain(node)


@extract_annotation_base.register
def _ann_base_const(node: ast.Constant) -> tuple[str, ...]:
    parsed = _parse_string_type_expr(node)
    return () if parsed is None else extract_annotation_base(parsed)


@extract_annotation_base.register
def _ann_base_sub(node: ast.Subscript) -> tuple[str, ...]:
    head = extract_pure_attr_chain(node.value)
    if head and head[-1] == "Annotated":
        elts = _tuple_elts(node.slice)
        if elts:
            return extract_annotation_base(elts[0])
    return head


@singledispatch
def extract_iterable_element_type(node: ast.AST) -> tuple[str, ...]:
    del node
    return ()


@extract_iterable_element_type.register
def _iter_elem_const(node: ast.Constant) -> tuple[str, ...]:
    parsed = _parse_string_type_expr(node)
    return () if parsed is None else extract_iterable_element_type(parsed)


@extract_iterable_element_type.register
def _iter_elem_binop(node: ast.BinOp) -> tuple[str, ...]:
    if not _is_bitor_op(node.op):
        return ()
    non_none = [s for s in (node.left, node.right) if not _is_none_type_expr(s)]
    return extract_iterable_element_type(non_none[0]) if len(non_none) == 1 else ()


@extract_iterable_element_type.register
def _iter_elem_sub(node: ast.Subscript) -> tuple[str, ...]:
    head = extract_pure_attr_chain(node.value)
    if not head:
        return ()
    tail = head[-1]
    if tail in _UNWRAP_FIRST_ARG_WRAPPERS:
        elts = _tuple_elts(node.slice)
        return extract_iterable_element_type(elts[0] if elts else node.slice)
    if tail in _UNION_WRAPPERS:
        non_none = [e for e in _tuple_elts(node.slice) if not _is_none_type_expr(e)]
        return extract_iterable_element_type(non_none[0]) if len(non_none) == 1 else ()
    if tail in _SINGLE_ARG_ITERABLE_HEADS:
        return () if _tuple_elts(node.slice) else extract_annotation_base(node.slice)
    if tail in _TUPLE_HEADS:
        elts = _tuple_elts(node.slice)
        if len(elts) == 2 and _is_ellipsis(elts[1]):
            return extract_annotation_base(elts[0])
    return ()


@singledispatch
def _extract_call_callee(node: ast.AST) -> tuple[str, ...]:
    del node
    return ()


@_extract_call_callee.register
def _extract_call_callee_node(node: ast.Call) -> tuple[str, ...]:
    return extract_pure_attr_chain(node.func)


@singledispatch
def _unwrap_for_iter(node: ast.AST) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(direct_iter_parts, enumerate_iter_parts)`."""
    return (extract_pure_attr_chain(node), ())


@_unwrap_for_iter.register
def _unwrap_for_iter_call(node: ast.Call) -> tuple[tuple[str, ...], tuple[str, ...]]:
    callee = extract_pure_attr_chain(node.func)
    if callee in (("iter",), ("reversed",)):
        has_single_pos = len(node.args) == 1 and not node.keywords
        return (extract_pure_attr_chain(node.args[0]) if has_single_pos else (), ())
    if callee == ("enumerate",) and node.args:
        direct, _enum = _unwrap_for_iter(node.args[0])
        return ((), direct)
    return ((), ())


def _extract_for_loop_binding(
    target: ast.expr, iter_expr: ast.expr
) -> tuple[str, tuple[str, ...]] | None:
    direct_parts, enum_parts = _unwrap_for_iter(iter_expr)
    target_parts = extract_pure_attr_chain(target)
    if len(target_parts) == 1 and direct_parts:
        return (target_parts[0], direct_parts)
    tuple_elts = _tuple_elts(target)
    if len(tuple_elts) == 2 and enum_parts:
        elem_parts = extract_pure_attr_chain(tuple_elts[1])
        if len(elem_parts) == 1:
            return (elem_parts[0], enum_parts)
    return None


def _is_load_ctx(ctx: ast.expr_context) -> bool:
    probe = LoadContextProbe()
    probe.visit(ctx)
    return probe.is_load


@singledispatch
def _record_loaded_name(node: ast.AST, out: set[str]) -> None:
    del node, out


@_record_loaded_name.register
def _record_loaded_name_id(node: ast.Name, out: set[str]) -> None:
    if _is_load_ctx(node.ctx):
        out.add(node.id)


def collect_loaded_names(*nodes: ast.AST) -> frozenset[str]:
    found: set[str] = set()
    for root_node in nodes:
        for child in ast.walk(root_node):
            _record_loaded_name(child, found)
    return frozenset(found)


@singledispatch
def _record_walrus_target(node: ast.AST, out: set[str]) -> None:
    del node, out


@_record_walrus_target.register
def _record_walrus_expr(node: ast.NamedExpr, out: set[str]) -> None:
    parts = extract_pure_attr_chain(node.target)
    if len(parts) == 1:
        out.add(parts[0])


def _collect_walrus_targets(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        _record_walrus_target(child, names)
    return names


@singledispatch
def _record_nonlocal_or_global(node: ast.AST, out: set[str]) -> None:
    del node, out


@_record_nonlocal_or_global.register(ast.Nonlocal)
@_record_nonlocal_or_global.register(ast.Global)
def _record_scope_decl(node: ast.Nonlocal | ast.Global, out: set[str]) -> None:
    out.update(node.names)


@singledispatch
def _collect_rebound_ast(node: ast.AST, out: set[str]) -> None:
    for child in ast.iter_child_nodes(node):
        _collect_rebound_ast(child, out)


@_collect_rebound_ast.register
def _collect_rebound_name(node: ast.Name, out: set[str]) -> None:
    if not _is_load_ctx(node.ctx):
        out.add(node.id)


@_collect_rebound_ast.register(ast.FunctionDef)
@_collect_rebound_ast.register(ast.AsyncFunctionDef)
def _collect_rebound_fn(node: ast.FunctionDef | ast.AsyncFunctionDef, out: set[str]) -> None:
    out.add(node.name)
    for child in ast.walk(node):
        _record_nonlocal_or_global(child, out)


@_collect_rebound_ast.register
def _collect_rebound_cls(node: ast.ClassDef, out: set[str]) -> None:
    out.add(node.name)


@_collect_rebound_ast.register
def _collect_rebound_lambda(node: ast.Lambda, out: set[str]) -> None:
    _collect_rebound_ast(node.body, out)


def _collect_comp_walrus(
    generators: Sequence[ast.comprehension], out: set[str], *exprs: ast.expr
) -> None:
    for gen in generators:
        for item in (gen.iter, *gen.ifs):
            out.update(_collect_walrus_targets(item))
    for item in exprs:
        out.update(_collect_walrus_targets(item))


@_collect_rebound_ast.register(ast.ListComp)
@_collect_rebound_ast.register(ast.SetComp)
@_collect_rebound_ast.register(ast.GeneratorExp)
def _collect_rebound_seq_comp(
    node: ast.ListComp | ast.SetComp | ast.GeneratorExp, out: set[str]
) -> None:
    _collect_comp_walrus(node.generators, out, node.elt)


@_collect_rebound_ast.register
def _collect_rebound_dict_comp(node: ast.DictComp, out: set[str]) -> None:
    _collect_comp_walrus(node.generators, out, node.key, node.value)


@_collect_rebound_ast.register
def _collect_rebound_except(node: ast.ExceptHandler, out: set[str]) -> None:
    out.update(capture_names(node))
    for stmt in node.body:
        _collect_rebound_ast(stmt, out)


@_collect_rebound_ast.register
def _collect_rebound_import(node: ast.Import, out: set[str]) -> None:
    for alias in node.names:
        explicit = alias_names(alias)
        out.add(explicit[0] if explicit else alias.name.split(".", 1)[0])


@_collect_rebound_ast.register
def _collect_rebound_import_from(node: ast.ImportFrom, out: set[str]) -> None:
    for alias in node.names:
        if alias.name != "*":
            explicit = alias_names(alias)
            out.add(explicit[0] if explicit else alias.name)


def collect_scope_rebindings(nodes: Sequence[ast.AST]) -> frozenset[str]:
    out: set[str] = set()
    for node in nodes:
        _collect_rebound_ast(node, out)
    return frozenset(out)


@singledispatch
def _zip_input_arguments(node: ast.AST) -> tuple[ast.expr, ...] | None:
    del node
    return None


@_zip_input_arguments.register
def _zip_call_input_arguments(node: ast.Call) -> tuple[ast.expr, ...] | None:
    if extract_pure_attr_chain(node.func) != ("zip",):
        return None
    if node.keywords:
        return None
    return tuple(node.args)


class _ComprehensionVisitor(ComprehensionVisitor, ast.NodeVisitor, ABC):
    """The standard AST visitor owns dispatch for all comprehension forms."""

class _ComprehensionBodyFacts(_ComprehensionVisitor, _CallsProbe):
    """Calls and binding effects in a comprehension's result and filters."""

    def __init__(self) -> None:
        super().__init__()
        self.scope_preserved = True
        self.shadowed_names: set[str] = set()

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.scope_preserved = False
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.scope_preserved = False
        self.generic_visit(node)

    def _visit_comprehension(
        self, generators: Sequence[ast.comprehension], payloads: Sequence[ast.expr]
    ) -> None:
        self.scope_preserved = False
        for generator in generators:
            self.shadowed_names.update(collect_scope_rebindings([generator.target]))
            self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for payload in payloads:
            self.visit(payload)

    def known_generator(
        self, generators: Sequence[ast.comprehension]
    ) -> ast.comprehension | None:
        if not self.scope_preserved:
            return None
        if len(generators) != 1:
            return None
        generator = generators[0]
        if generator.is_async:
            return None
        return generator


class _LocalBindingCollector(ForLoopVisitor, _ComprehensionVisitor):
    """Collect local variable annotations, constructor bindings, and `for` loop element types."""

    def __init__(
        self,
        *,
        module_context: _CachedModuleDefaultContext,
        shadowed_names: frozenset[str],
        param_iterable_elems: Mapping[str, tuple[str, ...]] = {},
        self_param: str = "",
        self_field_iterable_elems: Mapping[str, tuple[str, ...]] = {},
    ) -> None:
        self._module_context = module_context
        self.shadowed_names = shadowed_names
        self._param_iterable_elems = dict(param_iterable_elems)
        self._self_param = self_param
        self._self_field_iterable_elems = dict(self_field_iterable_elems)
        self.annotated_vars: dict[str, tuple[str, ...]] = {}
        self.annotated_iterable_elems: dict[str, tuple[str, ...]] = {}
        self.assigned_calls: dict[str, tuple[str, ...]] = {}
        self.assigned_names: set[str] = set()
        self.scoped_loop_vars: dict[str, list[tuple[int, int, tuple[str, ...]]]] = defaultdict(list)
        self.comprehension_bindings: dict[ast.Call, dict[str, tuple[str, ...]]] = {}

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.assigned_names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.assigned_names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.assigned_names.add(node.name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        target = extract_pure_attr_chain(node.target)
        if len(target) == 1:
            var_name = target[0]
            self.assigned_names.add(var_name)
            ann = extract_annotation_base(node.annotation)
            if ann:
                self.annotated_vars[var_name] = ann
            elem = extract_iterable_element_type(node.annotation)
            if elem:
                self.annotated_iterable_elems[var_name] = elem

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        for tgt in node.targets:
            self.assigned_names.update(collect_scope_rebindings([tgt]))
        if len(node.targets) != 1:
            return
        target = extract_pure_attr_chain(node.targets[0])
        if len(target) != 1:
            return
        var_name = target[0]
        self.assigned_names.add(var_name)
        callee = _extract_call_callee(node.value)
        if callee:
            self.assigned_calls[var_name] = callee

    def _resolve_iterable_elem_parts(self, iter_parts: tuple[str, ...]) -> tuple[str, ...]:
        if len(iter_parts) == 1:
            name = iter_parts[0]
            found = self._param_iterable_elems.get(name)
            return found if found else self.annotated_iterable_elems.get(name, ())
        if len(iter_parts) != 2:
            return ()
        if not self._self_param or iter_parts[0] != self._self_param:
            return ()
        return self._self_field_iterable_elems.get(iter_parts[1], ())

    def _loop_nodes(self, node: ast.For | ast.AsyncFor) -> Iterable[ast.AST]:
        self.assigned_names.update(collect_scope_rebindings([node.target]))

        extracted = _extract_for_loop_binding(node.target, node.iter)
        if extracted is not None:
            loop_var, iter_parts = extracted
            elem_parts = self._resolve_iterable_elem_parts(iter_parts)
            if elem_parts and loop_var not in collect_scope_rebindings(node.body):
                end_ln = _node_end_line(node.body[-1]) if node.body else _node_end_line(node)
                self.scoped_loop_vars[loop_var].append((node.lineno, end_ln, elem_parts))
        yield from node.body
        yield from node.orelse

    def _visit_comprehension(
        self, generators: Sequence[ast.comprehension], payloads: Sequence[ast.expr]
    ) -> None:
        facts = _ComprehensionBodyFacts()
        names: set[str] = set()
        for generator in generators:
            names.update(collect_scope_rebindings([generator.target]))
            for condition in generator.ifs:
                facts.visit(condition)
        for payload in payloads:
            facts.visit(payload)
        names.update(facts.shadowed_names)
        bindings: dict[str, tuple[str, ...]] = {name: () for name in names}
        known_generator = facts.known_generator(generators)
        if known_generator is not None:
            self._bind_comprehension(known_generator, bindings)
        for call in facts.calls:
            self.comprehension_bindings[call] = bindings

    def _bind_comprehension(
        self, generator: ast.comprehension, bindings: dict[str, tuple[str, ...]]
    ) -> None:
        arguments = _zip_input_arguments(generator.iter)
        if arguments is None:
            extracted = _extract_for_loop_binding(generator.target, generator.iter)
            if extracted is not None:
                name, parts = extracted
                bindings[name] = self._comprehension_element_type(parts)
            return
        if not _is_unshadowed_module_symbol(
            "zip", self._module_context.top_imports, self._module_context.top_defs, self.shadowed_names
        ):
            return
        targets = tuple(extract_pure_attr_chain(target) for target in _tuple_elts(generator.target))
        if len(targets) != len(arguments):
            return
        if any(len(target) != 1 for target in targets):
            return
        for target, argument in zip(targets, arguments):
            bindings[target[0]] = self._comprehension_element_type(extract_pure_attr_chain(argument))

    def _comprehension_element_type(self, parts: tuple[str, ...]) -> tuple[str, ...]:
        if not parts:
            return ()
        if parts[0] in self.assigned_names:
            return ()
        return self._resolve_iterable_elem_parts(parts)

    def loop_var_type_at(self, var_name: str, lineno: int) -> tuple[str, ...]:
        candidates = [
            (end_ln - start_ln, elem_parts)
            for start_ln, end_ln, elem_parts in self.scoped_loop_vars.get(var_name, ())
            if start_ln <= lineno <= end_ln
        ]
        if not candidates:
            return ()
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    @classmethod
    def collect_for_function(
        cls,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        module_context: _CachedModuleDefaultContext,
        self_param: str = "",
        self_field_iterable_elems: Mapping[str, tuple[str, ...]] = {},
    ) -> _LocalBindingCollector:
        all_params = (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
        param_elems: dict[str, tuple[str, ...]] = {}
        for param in all_params:
            for ann_expr in declared_annotations(param):
                elem = extract_iterable_element_type(ann_expr)
                if elem:
                    param_elems[param.arg] = elem
        rebound = collect_scope_rebindings(fn_node.body)
        collector = cls(
            module_context=module_context,
            shadowed_names=frozenset(rebound | {param.arg for param in all_params}),
            param_iterable_elems=param_elems,
            self_param=self_param,
            self_field_iterable_elems=self_field_iterable_elems,
        )
        collector.assigned_names.update(rebound)
        for stmt in fn_node.body:
            collector.visit(stmt)
        return collector


@dataclass(frozen=True)
class ClassBodyFieldFacts:
    field_types: Mapping[str, tuple[str, ...]]
    field_iterable_elems: Mapping[str, tuple[str, ...]]
    field_rhs_values: Mapping[str, ast.expr]


@singledispatch
def _record_simple_ann_assign(stmt: ast.AST, out: list[tuple[str, ast.AnnAssign]]) -> None:
    del stmt, out


@_record_simple_ann_assign.register
def _record_ann_assign_pair(stmt: ast.AnnAssign, out: list[tuple[str, ast.AnnAssign]]) -> None:
    parts = extract_pure_attr_chain(stmt.target)
    if len(parts) == 1:
        out.append((parts[0], stmt))


def iter_simple_ann_assigns(stmts: Sequence[ast.stmt]) -> tuple[tuple[str, ast.AnnAssign], ...]:
    pairs: list[tuple[str, ast.AnnAssign]] = []
    for stmt in stmts:
        _record_simple_ann_assign(stmt, pairs)
    return tuple(pairs)


def collect_class_body_field_facts(class_node: ast.ClassDef) -> ClassBodyFieldFacts:
    field_types: dict[str, tuple[str, ...]] = {}
    field_elems: dict[str, tuple[str, ...]] = {}
    field_rhs: dict[str, ast.expr] = {}
    for name, stmt in iter_simple_ann_assigns(class_node.body):
        for val in optional_values(stmt):
            field_rhs[name] = val
        ann = extract_annotation_base(stmt.annotation)
        if ann:
            field_types[name] = ann
        elem = extract_iterable_element_type(stmt.annotation)
        if elem:
            field_elems[name] = elem
    return ClassBodyFieldFacts(field_types, field_elems, field_rhs)


@dataclass(frozen=True)
class ResolvedFieldDefault:
    """One proved pure default expression for an omitted target dataclass field."""

    field_name: str
    expr_source: str
    needed_imports: tuple[str, ...]


@singledispatch
def _validate_pure_default_expr(node: ast.AST, free_names: list[str]) -> bool:
    del node, free_names
    return False


@_validate_pure_default_expr.register
def _valid_const(node: ast.Constant, free_names: list[str]) -> bool:
    del node, free_names
    return True


@_validate_pure_default_expr.register
def _valid_name(node: ast.Name, free_names: list[str]) -> bool:
    if not _is_load_ctx(node.ctx):
        return False
    free_names.append(node.id)
    return True


@_validate_pure_default_expr.register
def _valid_attr(node: ast.Attribute, free_names: list[str]) -> bool:
    return _is_load_ctx(node.ctx) and _validate_pure_default_expr(node.value, free_names)


@_validate_pure_default_expr.register
def _valid_tuple(node: ast.Tuple, free_names: list[str]) -> bool:
    if not _is_load_ctx(node.ctx):
        return False
    return all(_validate_pure_default_expr(elt, free_names) for elt in node.elts)


@_validate_pure_default_expr.register
def _valid_subscript(node: ast.Subscript, free_names: list[str]) -> bool:
    if not _is_load_ctx(node.ctx):
        return False
    return _validate_pure_default_expr(node.value, free_names) and _validate_pure_default_expr(
        node.slice, free_names
    )


@_validate_pure_default_expr.register(ast.UAdd)
@_validate_pure_default_expr.register(ast.USub)
@_validate_pure_default_expr.register(ast.Not)
@_validate_pure_default_expr.register(ast.Invert)
@_validate_pure_default_expr.register(ast.Add)
@_validate_pure_default_expr.register(ast.Sub)
@_validate_pure_default_expr.register(ast.Mult)
@_validate_pure_default_expr.register(ast.Div)
@_validate_pure_default_expr.register(ast.FloorDiv)
@_validate_pure_default_expr.register(ast.Mod)
@_validate_pure_default_expr.register(ast.BitOr)
@_validate_pure_default_expr.register(ast.BitAnd)
@_validate_pure_default_expr.register(ast.BitXor)
@_validate_pure_default_expr.register(ast.LShift)
@_validate_pure_default_expr.register(ast.RShift)
def _valid_operator(node: ast.AST, free_names: list[str]) -> bool:
    del node, free_names
    return True


@_validate_pure_default_expr.register
def _valid_unary(node: ast.UnaryOp, free_names: list[str]) -> bool:
    return _validate_pure_default_expr(node.op, free_names) and _validate_pure_default_expr(
        node.operand, free_names
    )


@_validate_pure_default_expr.register
def _valid_binop(node: ast.BinOp, free_names: list[str]) -> bool:
    if not _validate_pure_default_expr(node.op, free_names):
        return False
    return _validate_pure_default_expr(node.left, free_names) and _validate_pure_default_expr(
        node.right, free_names
    )


@_validate_pure_default_expr.register
def _valid_call(node: ast.Call, free_names: list[str]) -> bool:
    if _has_kw_splat(node.keywords):
        return False
    if not _validate_pure_default_expr(node.func, free_names):
        return False
    if not all(_validate_pure_default_expr(arg, free_names) for arg in node.args):
        return False
    return all(
        _validate_pure_default_expr(kw.value, free_names)
        for _name, kw in _iter_named_keywords(node.keywords)
    )


def _format_validated_expr(expr: ast.expr) -> tuple[str, tuple[str, ...]] | None:
    names: list[str] = []
    if not _validate_pure_default_expr(expr, names):
        return None
    rendered = ast.unparse(expr)
    if not rendered or len(rendered) > 80:
        return None
    if "\n" in rendered:
        return None
    return (rendered, tuple(dict.fromkeys(names)))


def _is_dataclasses_field_callee(
    callee: tuple[str, ...],
    top_imports: Mapping[str, tuple[str, str]],
) -> bool:
    if not callee or callee[-1] != _DC_FIELD_FN_NAME:
        return False
    if len(callee) == 1:
        imp = top_imports.get(_DC_FIELD_FN_NAME)
        return imp is not None and imp[0] == f"dataclasses.{_DC_FIELD_FN_NAME}"
    if len(callee) == 2:
        imp = top_imports.get(callee[0])
        return imp is not None and imp[0] == "dataclasses"
    return False


def _is_unshadowed_module_symbol(
    ident: str,
    top_imports: Mapping[str, tuple[str, str]],
    top_defs: frozenset[str],
    cls_locals: frozenset[str],
) -> bool:
    if ident in cls_locals:
        return False
    if "*" in top_imports:
        return False
    return ident not in top_imports and ident not in top_defs


def _extract_plain_rhs_default(rhs: ast.expr) -> tuple[tuple[str, tuple[str, ...]] | None, str]:
    callee_tail = _extract_call_callee(rhs)
    if callee_tail and callee_tail[-1].lower() == _DC_FIELD_FN_NAME:
        return None, f"non-standard field helper `{callee_tail[-1]}`"
    formatted = _format_validated_expr(rhs)
    if formatted is None:
        return None, "default is not a pure inlineable expression"
    return formatted, ""


@singledispatch
def _extract_rhs_default_source(
    rhs: ast.AST,
    *,
    top_imports: Mapping[str, tuple[str, str]],
    top_defs: frozenset[str],
    cls_locals: frozenset[str],
) -> tuple[tuple[str, tuple[str, ...]] | None, str]:
    del top_imports, top_defs, cls_locals
    return None, "default is not a pure inlineable expression"


@_extract_rhs_default_source.register
def _extract_expr_rhs_default(
    rhs: ast.expr,
    *,
    top_imports: Mapping[str, tuple[str, str]],
    top_defs: frozenset[str],
    cls_locals: frozenset[str],
) -> tuple[tuple[str, tuple[str, ...]] | None, str]:
    del top_imports, top_defs, cls_locals
    return _extract_plain_rhs_default(rhs)


@_extract_rhs_default_source.register
def _extract_call_rhs_default(
    call_node: ast.Call,
    *,
    top_imports: Mapping[str, tuple[str, str]],
    top_defs: frozenset[str],
    cls_locals: frozenset[str],
) -> tuple[tuple[str, tuple[str, ...]] | None, str]:
    if not _is_dataclasses_field_callee(extract_pure_attr_chain(call_node.func), top_imports):
        return _extract_plain_rhs_default(call_node)
    if call_node.args or _has_kw_splat(call_node.keywords):
        return None, "unsupported `field(...)` arguments"
    kw_map = {k: kw.value for k, kw in _iter_named_keywords(call_node.keywords)}
    if _DC_INIT_KW in kw_map and ast.unparse(kw_map[_DC_INIT_KW]).strip() != "True":
        return None, "non-init field"
    has_def = _DC_DEFAULT_KW in kw_map
    has_fac = _DC_FACTORY_KW in kw_map
    if has_def == has_fac:
        return None, "field declares no single default/default_factory"
    if has_def:
        formatted = _format_validated_expr(kw_map[_DC_DEFAULT_KW])
        if formatted is None:
            return None, "default is not a pure inlineable expression"
        return formatted, ""
    fac_parts = extract_pure_attr_chain(kw_map[_DC_FACTORY_KW])
    if not fac_parts:
        return None, "default_factory is not a named callable"
    head = fac_parts[0]
    if len(fac_parts) == 1 and head in _BUILTIN_FACTORIES:
        if _is_unshadowed_module_symbol(head, top_imports, top_defs, cls_locals):
            return (_BUILTIN_FACTORIES[head], ()), ""
    return (f"{'.'.join(fac_parts)}()", (head,)), ""


@dataclass(frozen=True)
class _CachedModuleDefaultContext:
    module_name: str
    is_package_init: bool
    top_defs: frozenset[str]
    top_imports: Mapping[str, tuple[str, str]]
    classes_by_qualname: Mapping[str, ast.ClassDef]


_MODULE_DEFAULT_CTX_CACHE: dict[tuple[str, str, int, int], _CachedModuleDefaultContext] = {}


def _resolve_relative_import_module(
    current_module: str,
    *,
    is_package_init: bool,
    level: int,
    rel_module: str,
) -> str:
    if level <= 0:
        return rel_module
    pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]
    up = level - 1
    if up > len(pkg_parts):
        return ""
    base_parts = pkg_parts[: len(pkg_parts) - up]
    if rel_module:
        base_parts = [*base_parts, *rel_module.split(".")]
    return ".".join(p for p in base_parts if p)


@singledispatch
def _record_module_top_stmt(
    stmt: ast.AST,
    *,
    module_name: str,
    is_pkg: bool,
    top_defs: set[str],
    top_imports: dict[str, tuple[str, str]],
) -> None:
    del stmt, module_name, is_pkg, top_defs, top_imports


@_record_module_top_stmt.register(ast.FunctionDef)
@_record_module_top_stmt.register(ast.AsyncFunctionDef)
@_record_module_top_stmt.register(ast.ClassDef)
def _record_top_named_decl(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    *,
    module_name: str,
    is_pkg: bool,
    top_defs: set[str],
    top_imports: dict[str, tuple[str, str]],
) -> None:
    del module_name, is_pkg, top_imports
    top_defs.add(stmt.name)


@_record_module_top_stmt.register
def _record_top_assign(
    stmt: ast.Assign,
    *,
    module_name: str,
    is_pkg: bool,
    top_defs: set[str],
    top_imports: dict[str, tuple[str, str]],
) -> None:
    del module_name, is_pkg, top_imports
    for tgt in stmt.targets:
        parts = extract_pure_attr_chain(tgt)
        if len(parts) == 1:
            top_defs.add(parts[0])


@_record_module_top_stmt.register
def _record_top_ann_assign(
    stmt: ast.AnnAssign,
    *,
    module_name: str,
    is_pkg: bool,
    top_defs: set[str],
    top_imports: dict[str, tuple[str, str]],
) -> None:
    del module_name, is_pkg, top_imports
    parts = extract_pure_attr_chain(stmt.target)
    if len(parts) == 1:
        top_defs.add(parts[0])


@_record_module_top_stmt.register
def _record_top_import(
    stmt: ast.Import,
    *,
    module_name: str,
    is_pkg: bool,
    top_defs: set[str],
    top_imports: dict[str, tuple[str, str]],
) -> None:
    del module_name, is_pkg, top_defs
    for alias in stmt.names:
        explicit = alias_names(alias)
        if explicit:
            top_imports[explicit[0]] = (alias.name, f"import {alias.name} as {explicit[0]}")
        else:
            head = alias.name.split(".", 1)[0]
            top_imports[head] = (head, f"import {alias.name}")


@_record_module_top_stmt.register
def _record_top_import_from(
    stmt: ast.ImportFrom,
    *,
    module_name: str,
    is_pkg: bool,
    top_defs: set[str],
    top_imports: dict[str, tuple[str, str]],
) -> None:
    del top_defs
    mods = import_modules(stmt)
    rel_mod = mods[0] if mods else ""
    if rel_mod == "__future__":
        return
    abs_mod = _resolve_relative_import_module(
        module_name,
        is_package_init=is_pkg,
        level=stmt.level,
        rel_module=rel_mod,
    )
    if not abs_mod:
        return
    for alias in stmt.names:
        if alias.name == "*":
            top_imports[alias.name] = (f"{abs_mod}.*", f"from {abs_mod} import *")
            continue
        explicit = alias_names(alias)
        local = explicit[0] if explicit else alias.name
        fqn = f"{abs_mod}.{alias.name}"
        stmt_src = (
            f"from {abs_mod} import {alias.name} as {explicit[0]}"
            if explicit
            else f"from {abs_mod} import {alias.name}"
        )
        top_imports[local] = (fqn, stmt_src)


def _build_module_default_context(
    file_path: str,
    module_name: str,
    tree: ast.Module,
) -> _CachedModuleDefaultContext:
    is_pkg = Path(file_path).name == "__init__.py"
    top_defs: set[str] = set()
    top_imports: dict[str, tuple[str, str]] = {}
    for stmt in tree.body:
        _record_module_top_stmt(
            stmt,
            module_name=module_name,
            is_pkg=is_pkg,
            top_defs=top_defs,
            top_imports=top_imports,
        )
    return _CachedModuleDefaultContext(
        module_name=module_name,
        is_package_init=is_pkg,
        top_defs=frozenset(top_defs),
        top_imports=top_imports,
        classes_by_qualname=_collect_class_defs_by_qualname(tree),
    )


def _load_module_default_context(
    file_path: str,
    module_name: str,
    parsed_tree: ast.Module | None = None,
) -> _CachedModuleDefaultContext | None:
    if parsed_tree is not None:
        return _build_module_default_context(file_path, module_name, parsed_tree)
    try:
        st = os.stat(file_path)
    except OSError:
        return None
    key = (file_path, module_name, st.st_mtime_ns, st.st_size)
    cached = _MODULE_DEFAULT_CTX_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        src = Path(file_path).read_text(encoding="utf-8")
        tree = ast.parse(src)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    ctx = _build_module_default_context(file_path, module_name, tree)
    if len(_MODULE_DEFAULT_CTX_CACHE) >= 2048:
        _MODULE_DEFAULT_CTX_CACHE.clear()
    _MODULE_DEFAULT_CTX_CACHE[key] = ctx
    return ctx


def _is_class_only_local(
    name: str,
    cls_locals: frozenset[str],
    ctx: _CachedModuleDefaultContext,
) -> bool:
    if name not in cls_locals:
        return False
    return name not in ctx.top_imports and name not in ctx.top_defs


def _is_unshadowed_safe_builtin(
    name: str,
    target_runtime_bindings: Mapping[str, str],
    target_top_defs: frozenset[str],
) -> bool:
    if name not in _SAFE_DEFAULT_BUILTINS:
        return False
    return name not in target_runtime_bindings and name not in target_top_defs


def resolve_omitted_dataclass_field_defaults(
    omitted_fields: Sequence[tuple[str, str, str, str]],
    *,
    copied_count: int,
    min_copied_fields: int,
    target_file_path: str,
    target_runtime_bindings: Mapping[str, str],
    target_top_defs: frozenset[str],
    local_shadowed: frozenset[str],
    parsed_trees_by_path: Mapping[str, ast.Module] = {},
) -> tuple[tuple[ResolvedFieldDefault, ...] | None, str]:
    if not omitted_fields:
        return (), ""
    if copied_count < min_copied_fields or (copied_count - len(omitted_fields)) < 2:
        return (
            None,
            f"preserving {len(omitted_fields)} omitted defaulted field(s) leaves insufficient net field reduction",
        )

    resolved: list[ResolvedFieldDefault] = []
    for field_name, decl_path, decl_mod, decl_cls_qn in omitted_fields:
        if not all((decl_path, decl_mod, decl_cls_qn)):
            return None, f"cannot locate declaring class for omitted field `{field_name}`"
        ctx = _load_module_default_context(
            decl_path,
            decl_mod,
            parsed_trees_by_path.get(decl_path),
        )
        if ctx is None:
            return None, f"cannot parse declaring module for omitted field `{field_name}`"
        cls_node = ctx.classes_by_qualname.get(decl_cls_qn)
        if cls_node is None:
            return None, f"cannot find class `{decl_cls_qn}` declaring `{field_name}`"
        facts = collect_class_body_field_facts(cls_node)
        rhs = facts.field_rhs_values.get(field_name)
        if rhs is None:
            return None, f"omitted field `{field_name}` has no declared default on `{decl_cls_qn}`"
        cls_locals = collect_scope_rebindings(cls_node.body)
        extracted, err = _extract_rhs_default_source(
            rhs,
            top_imports=ctx.top_imports,
            top_defs=ctx.top_defs,
            cls_locals=cls_locals,
        )
        if extracted is None:
            return None, f"omitted field `{field_name}` cannot preserve default ({err})"
        expr_src, free_names = extracted

        needed_imports: list[str] = []
        same_file = decl_path == target_file_path
        for name in free_names:
            if name in local_shadowed:
                return None, f"default symbol `{name}` for `{field_name}` is shadowed in target function"
            if _is_class_only_local(name, cls_locals, ctx):
                return None, f"default symbol `{name}` for `{field_name}` is class-scoped on `{decl_cls_qn}`"
            if same_file:
                continue
            if name in ctx.top_imports:
                canonical_fqn, import_stmt = ctx.top_imports[name]
                existing = target_runtime_bindings.get(name)
                if existing == canonical_fqn:
                    continue
                if existing is not None or name in target_top_defs:
                    return None, f"default symbol `{name}` conflicts with an existing binding in target module"
                needed_imports.append(import_stmt)
            elif name in ctx.top_defs:
                canonical_fqn = f"{ctx.module_name}.{name}"
                existing = target_runtime_bindings.get(name)
                if existing == canonical_fqn:
                    continue
                if existing is not None or name in target_top_defs:
                    return None, f"default symbol `{name}` conflicts with an existing binding in target module"
                needed_imports.append(f"from {ctx.module_name} import {name}")
            elif _is_unshadowed_safe_builtin(name, target_runtime_bindings, target_top_defs):
                continue
            else:
                return None, f"cannot resolve default symbol `{name}` for omitted field `{field_name}`"

        resolved.append(
            ResolvedFieldDefault(
                field_name=field_name,
                expr_source=expr_src,
                needed_imports=tuple(dict.fromkeys(needed_imports)),
            )
        )
    return tuple(resolved), ""


class _FunctionTargetLocator(ast.NodeVisitor):
    """Locate function/method node(s) by qualname, enclosing call line (`>0`), or whole file."""

    def __init__(self, target_qualname: str, target_line: int) -> None:
        self._target_qualname = target_qualname
        self._target_line = target_line
        self._class_stack: list[ast.ClassDef] = []
        self._fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.matches: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []

    def _current_qualname(self, name: str) -> str:
        parts = [
            *(c.name for c in self._class_stack),
            *(f.name for f in self._fn_stack),
            name,
        ]
        return ".".join(parts)

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        cls_qn = ".".join(c.name for c in self._class_stack)
        qn = self._current_qualname(node.name)
        if self._target_qualname:
            if qn == self._target_qualname:
                self.matches.append((node, cls_qn))
                return
        elif self._target_line > 0:
            if node.lineno <= self._target_line <= _node_end_line(node):
                self.matches = [(node, cls_qn)]
        else:
            self.matches.append((node, cls_qn))
        self._fn_stack.append(node)
        self.generic_visit(node)
        self._fn_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_fn(node)

    @classmethod
    def find_targets(
        cls,
        module: ast.Module,
        target_qualname: str,
        target_line: int,
    ) -> tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str], ...]:
        locator = cls(target_qualname, target_line)
        locator.visit(module)
        return tuple(locator.matches)


def _collect_class_defs_from_body(
    stmts: list[ast.stmt],
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    for stmt in stmts:
        _collect_class_defs_from_stmt(stmt, stack, by_qualname)


@singledispatch
def _collect_class_defs_from_stmt(
    stmt: ast.stmt,
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    _ = (stmt, stack, by_qualname)


@_collect_class_defs_from_stmt.register(ast.ClassDef)
def _collect_class_defs_from_classdef(
    stmt: ast.ClassDef,
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    stack.append(stmt.name)
    by_qualname[".".join(stack)] = stmt
    _collect_class_defs_from_body(stmt.body, stack, by_qualname)
    stack.pop()


@_collect_class_defs_from_stmt.register(ast.FunctionDef)
@_collect_class_defs_from_stmt.register(ast.AsyncFunctionDef)
@_collect_class_defs_from_stmt.register(ast.With)
@_collect_class_defs_from_stmt.register(ast.AsyncWith)
def _collect_class_defs_from_body_only(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.With | ast.AsyncWith,
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    _collect_class_defs_from_body(stmt.body, stack, by_qualname)


@_collect_class_defs_from_stmt.register(ast.If)
@_collect_class_defs_from_stmt.register(ast.For)
@_collect_class_defs_from_stmt.register(ast.AsyncFor)
@_collect_class_defs_from_stmt.register(ast.While)
def _collect_class_defs_from_body_orelse(
    stmt: ast.If | ast.For | ast.AsyncFor | ast.While,
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    _collect_class_defs_from_body(stmt.body, stack, by_qualname)
    _collect_class_defs_from_body(stmt.orelse, stack, by_qualname)


@_collect_class_defs_from_stmt.register(ast.Try)
@_collect_class_defs_from_stmt.register(ast.TryStar)
def _collect_class_defs_from_try(
    stmt: ast.Try | ast.TryStar,
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    _collect_class_defs_from_body(stmt.body, stack, by_qualname)
    for handler in stmt.handlers:
        _collect_class_defs_from_body(handler.body, stack, by_qualname)
    _collect_class_defs_from_body(stmt.orelse, stack, by_qualname)
    _collect_class_defs_from_body(stmt.finalbody, stack, by_qualname)


@_collect_class_defs_from_stmt.register(ast.Match)
def _collect_class_defs_from_match(
    stmt: ast.Match,
    stack: list[str],
    by_qualname: dict[str, ast.ClassDef],
) -> None:
    for case in stmt.cases:
        _collect_class_defs_from_body(case.body, stack, by_qualname)


def _collect_class_defs_by_qualname(tree: ast.Module) -> dict[str, ast.ClassDef]:
    by_qualname: dict[str, ast.ClassDef] = {}
    _collect_class_defs_from_body(tree.body, [], by_qualname)
    return by_qualname


def _lookup_class_or_installed(
    class_index: CompactClassFamilyIndex,
    symbol: str,
) -> CompactIndexedClass | None:
    return class_index.class_for(symbol) or class_index.installed_class_declaration(symbol)


def _resolve_symbol_from_parts(
    parts: tuple[str, ...],
    parsed: ParsedModule,
    class_index: CompactClassFamilyIndex,
    import_bindings: Mapping[str, str],
) -> CompactIndexedClass | None:
    if not parts:
        return None
    if len(parts) == 1:
        ident = parts[0]
        local_sym = f"{parsed.module_name}.{ident}"
        if (rec := class_index.class_for(local_sym)) is not None:
            return rec
        imported = import_bindings.get(ident)
        if imported is not None:
            return _lookup_class_or_installed(class_index, imported)
        return None
    imported_root = import_bindings.get(parts[0])
    if imported_root is not None:
        candidate = ".".join((imported_root, *parts[1:]))
        if (rec := _lookup_class_or_installed(class_index, candidate)) is not None:
            return rec
    dotted = ".".join(parts)
    if (rec := _lookup_class_or_installed(class_index, dotted)) is not None:
        return rec
    local_nested = f"{parsed.module_name}.{dotted}"
    return class_index.class_for(local_nested)


_NON_DATACLASS_FIELD_WRAPPERS: frozenset[str] = frozenset({"ClassVar", "InitVar"})


@singledispatch
def _is_non_field_annotation_expr(expr: ast.AST) -> bool:
    parts = extract_pure_attr_chain(expr)
    return bool(parts) and parts[-1] in _NON_DATACLASS_FIELD_WRAPPERS


@_is_non_field_annotation_expr.register
def _is_non_field_subscript(expr: ast.Subscript) -> bool:
    parts = extract_pure_attr_chain(expr.value)
    return bool(parts) and parts[-1] in _NON_DATACLASS_FIELD_WRAPPERS


@singledispatch
def _is_explicit_non_init_field_call(
    rhs: ast.AST,
    top_imports: Mapping[str, tuple[str, str]],
) -> bool:
    del rhs, top_imports
    return False


@_is_explicit_non_init_field_call.register
def _check_call_non_init(
    rhs: ast.Call,
    top_imports: Mapping[str, tuple[str, str]],
) -> bool:
    if not _is_dataclasses_field_callee(extract_pure_attr_chain(rhs.func), top_imports):
        return False
    kw_map = {k: kw.value for k, kw in _iter_named_keywords(rhs.keywords)}
    return _DC_INIT_KW in kw_map and ast.unparse(kw_map[_DC_INIT_KW]).strip() != "True"


def _init_and_all_dataclass_fields(
    class_index: CompactClassFamilyIndex,
    cls_rec: CompactIndexedClass,
) -> tuple[
    tuple[
        frozenset[str],
        frozenset[str],
        tuple[tuple[str, str], ...],
    ]
    | None,
    str,
]:
    try:
        cls_rec.dataclass_declaration.require_standard("a mapping schema is a standard dataclass")
    except NotStandardDataclass:
        return None, f"`{cls_rec.qualname}` is not a standard dataclass"
    if "__init__" in cls_rec.method_names:
        return None, f"`{cls_rec.qualname}` defines custom `__init__`"
    fields_seq: tuple[tuple[str, str, CompactDataclassFieldDeclaration], ...] | None = (
        class_index.standard_dataclass_fields(cls_rec.symbol)
    )
    if fields_seq is None:
        unreadable = class_index.unreadable_external_bases(cls_rec.symbol)
        if unreadable:
            return (
                None,
                f"`{cls_rec.qualname}` inherits unreadable external base(s) "
                f"{', '.join(unreadable)}; pass `--with <repo>` so inherited fields can be proved",
            )
        return (
            None,
            f"`{cls_rec.qualname}` has an unresolved MRO or non-standard dataclass base",
        )
    if not fields_seq:
        return None, f"`{cls_rec.qualname}` declares no standard dataclass fields"
    all_names: set[str] = set()
    init_names: set[str] = set()
    ordered_by_name: dict[str, str] = {}
    for name, owner_sym, decl in fields_seq:
        all_names.add(name)
        ordered_by_name[name] = owner_sym
        try:
            takes_init = decl.role.takes_init_parameter(f"`{cls_rec.symbol}`'s field `{name}`")
        except NeedsInput as exc:
            return None, str(exc)
        if takes_init:
            init_names.add(name)

    # Supplement constant-defaulted annotated dataclass fields omitted by `contributes_semantic_field`
    mro_order: list[str] = []
    seen_syms: set[str] = set()

    def _collect_mro(sym: str) -> None:
        if sym in seen_syms:
            return
        seen_syms.add(sym)
        rec = class_index.class_for(sym)
        if rec is None:
            return
        for base_sym in reversed(rec.resolved_base_symbols):
            _collect_mro(base_sym)
        mro_order.append(sym)

    _collect_mro(cls_rec.symbol)
    for anc_sym in mro_order:
        anc_rec = class_index.class_for(anc_sym)
        if anc_rec is None:
            continue
        try:
            anc_rec.dataclass_declaration.require_standard("standard dataclass ancestor")
        except NotStandardDataclass:
            continue
        ctx = _load_module_default_context(anc_rec.file_path, anc_rec.module_name)
        if ctx is None:
            continue
        anc_node = ctx.classes_by_qualname.get(anc_rec.qualname)
        if anc_node is None:
            continue
        for fname, ann_stmt in iter_simple_ann_assigns(anc_node.body):
            if _is_non_field_annotation_expr(ann_stmt.annotation):
                continue
            all_names.add(fname)
            ordered_by_name[fname] = anc_sym
            rhs_vals = optional_values(ann_stmt)
            if rhs_vals and _is_explicit_non_init_field_call(rhs_vals[0], ctx.top_imports):
                init_names.discard(fname)
            else:
                init_names.add(fname)

    return (frozenset(all_names), frozenset(init_names), tuple(ordered_by_name.items())), ""


def _snapshot_has_python_introspect(snapshot: CodemodSourceSnapshot) -> bool:
    for parsed in snapshot.parsed_modules:
        if "python_introspect" in parsed.source:
            return True
    checked: set[Path] = set()
    for root in {Path(m.file_path).parent for m in snapshot.parsed_modules}:
        for parent in (root, *root.parents[:5]):
            pyproject = parent / "pyproject.toml"
            if pyproject in checked:
                continue
            checked.add(pyproject)
            if pyproject.is_file():
                try:
                    text = pyproject.read_text(encoding="utf-8")
                except OSError:
                    continue
                if "python-introspect" in text or "python_introspect" in text:
                    return True
    return False


def _parse_projector_spec(raw: str) -> tuple[str, str]:
    mod_name, sep, fn_name = raw.partition(":")
    mod_name = mod_name.strip()
    fn_name = fn_name.strip()
    if not sep or not mod_name:
        raise NeedsInput(
            f"invalid `--projector` {raw!r}; expected `module.path:function_name`",
            NeededInput.OPERATION,
        )
    if not fn_name or not fn_name.isidentifier():
        raise NeedsInput(
            f"invalid `--projector` {raw!r}; expected `module.path:function_name`",
            NeededInput.OPERATION,
        )
    return mod_name, fn_name


@dataclass(frozen=True)
class _ProvedConverterCall:
    call_node: ast.Call
    target_expr_src: str
    source_expr_src: str
    target_cls: CompactIndexedClass
    source_cls: CompactIndexedClass
    copied_fields: tuple[str, ...]
    override_keywords: tuple[ast.keyword, ...]
    preserved_defaults: tuple[ResolvedFieldDefault, ...]
    projector_module: str
    projector_name: str


def _is_instance_method(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return not _method_binding_kind(fn).decorator_lines()


def _classmethod_param_name(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    binding = _method_binding_kind(fn)
    if not binding.decorator_lines():
        return ""
    pos_args = tuple(arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args))
    return binding.receiver_from_params(pos_args) if pos_args else ""


def _collect_class_mro_iterable_field_elems(
    cls_rec: CompactIndexedClass,
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
) -> dict[str, tuple[str, ...]]:
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    result: dict[str, tuple[str, ...]] = {}
    for anc_sym in reversed((cls_rec.symbol, *class_index.ancestor_symbols(cls_rec.symbol))):
        anc = class_index.class_for(anc_sym)
        if anc is None:
            continue
        anc_parsed = parsed_by_path.get(anc.file_path)
        if anc_parsed is None:
            continue
        cls_node = _collect_class_defs_by_qualname(anc_parsed.module).get(anc.qualname)
        if cls_node is None:
            continue
        result.update(collect_class_body_field_facts(cls_node).field_iterable_elems)
    return result


def _resolve_field_type_on_class(
    cls_rec: CompactIndexedClass,
    attr_name: str,
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
) -> CompactIndexedClass | None:
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    for anc_sym in (cls_rec.symbol, *class_index.ancestor_symbols(cls_rec.symbol)):
        anc = class_index.class_for(anc_sym)
        if anc is None:
            continue
        anc_parsed = parsed_by_path.get(anc.file_path)
        if anc_parsed is None:
            continue
        cls_node = _collect_class_defs_by_qualname(anc_parsed.module).get(anc.qualname)
        if cls_node is None:
            continue
        ann_parts = collect_class_body_field_facts(cls_node).field_types.get(attr_name)
        if ann_parts:
            anc_header = CompactModuleClassHeader.from_module(anc_parsed)
            bindings = dict((*anc_header.type_checking_import_aliases, *anc_header.import_aliases))
            return _resolve_symbol_from_parts(ann_parts, anc_parsed, class_index, bindings)
    return None


def _resolve_source_dataclass(
    src_parts: tuple[str, ...],
    *,
    call_node: ast.Call,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_classes: tuple[CompactIndexedClass, ...],
    local_bindings: _LocalBindingCollector,
    parsed: ParsedModule,
    snapshot: CodemodSourceSnapshot,
    class_index: CompactClassFamilyIndex,
    import_bindings: Mapping[str, str],
) -> CompactIndexedClass | None:
    if not src_parts:
        return None
    root_name = src_parts[0]
    root_cls: CompactIndexedClass | None = None
    all_params = (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
    comprehension = local_bindings.comprehension_bindings.get(call_node, {})
    if root_name in comprehension:
        if not comprehension[root_name]:
            return None
        root_cls = _resolve_symbol_from_parts(comprehension[root_name], parsed, class_index, import_bindings)
        if root_cls is None:
            return None
    elif enclosing_classes and all_params:
        if root_name == all_params[0].arg and _is_instance_method(fn_node):
            root_cls = enclosing_classes[0]
    if root_cls is None:
        loop_elem = local_bindings.loop_var_type_at(root_name, call_node.lineno)
        if loop_elem:
            root_cls = _resolve_symbol_from_parts(loop_elem, parsed, class_index, import_bindings)
    if root_cls is None:
        for param in all_params:
            if param.arg == root_name:
                for ann_expr in declared_annotations(param):
                    ann = extract_annotation_base(ann_expr)
                    root_cls = _resolve_symbol_from_parts(ann, parsed, class_index, import_bindings)
                break
    if root_cls is None and root_name in local_bindings.annotated_vars:
        root_cls = _resolve_symbol_from_parts(
            local_bindings.annotated_vars[root_name], parsed, class_index, import_bindings
        )
    if root_cls is None and root_name in local_bindings.assigned_calls:
        root_cls = _resolve_symbol_from_parts(
            local_bindings.assigned_calls[root_name], parsed, class_index, import_bindings
        )
    if root_cls is None:
        return None
    current = root_cls
    for attr in src_parts[1:]:
        nxt = _resolve_field_type_on_class(current, attr, snapshot, class_index)
        if nxt is None:
            return None
        current = nxt
    return current


def _format_replacement_call(
    source_text: str,
    proved: _ProvedConverterCall,
) -> str:
    call_node = proved.call_node
    override_parts: list[str] = []
    for kw in proved.override_keywords:
        val_src = ast.get_source_segment(source_text, kw.value) or ast.unparse(kw.value)
        override_parts.append(f"{kw.arg}={val_src}")
    for preserved in proved.preserved_defaults:
        override_parts.append(f"{preserved.field_name}={preserved.expr_source}")

    all_args = [proved.target_expr_src, proved.source_expr_src, *override_parts]
    one_line = f"{proved.projector_name}({', '.join(all_args)})"
    orig_multiline = _node_end_line(call_node) > call_node.lineno
    if not orig_multiline or len(one_line) <= 88:
        return one_line
    lines = source_text.splitlines()
    line_text = lines[call_node.lineno - 1] if 1 <= call_node.lineno <= len(lines) else ""
    base_indent = line_text[: len(line_text) - len(line_text.lstrip(" \t"))]
    arg_indent = base_indent + "    "
    joined = "".join(f"{arg_indent}{arg},\n" for arg in all_args)
    return f"{proved.projector_name}(\n{joined}{base_indent})"


def _compute_line_starts(lines: Sequence[str]) -> tuple[int, ...]:
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    return tuple(starts)


@dataclass(frozen=True)
class MultilineAstSpanEdit:
    span: SourceByteSpan
    replacement: str


def coalesce_multiline_span_edits(
    file_path: str,
    source: str,
    span_edits: Sequence[MultilineAstSpanEdit],
    rationale: str,
) -> tuple[SourceSpanEdit, ...]:
    if not span_edits:
        return ()
    lines = tuple(source.splitlines(keepends=True))
    line_starts = _compute_line_starts(lines)
    ordered = sorted(
        span_edits,
        key=lambda e: (
            e.span.start_line_index,
            e.span.start_byte,
            e.span.end_line_index,
            e.span.end_byte,
        ),
    )
    clusters: list[tuple[int, int, list[MultilineAstSpanEdit]]] = []
    for edit in ordered:
        s_idx = edit.span.start_line_index
        e_idx = edit.span.end_line_index
        if clusters and s_idx <= clusters[-1][1]:
            c_start, c_end, items = clusters[-1]
            items.append(edit)
            clusters[-1] = (c_start, max(c_end, e_idx), items)
        else:
            clusters.append((s_idx, e_idx, [edit]))

    result: list[SourceSpanEdit] = []
    for c_start_idx, c_end_idx, items in clusters:
        cluster_base_off = line_starts[c_start_idx]
        cluster_text = "".join(lines[c_start_idx : c_end_idx + 1])
        pieces = sorted(
            (
                (
                    s_off - cluster_base_off,
                    e_off - cluster_base_off,
                    e.replacement,
                )
                for e in items
                for s_off, e_off in (e.span.character_offsets(lines, line_starts),)
            ),
            key=lambda p: (p[0], p[1]),
            reverse=True,
        )
        updated = cluster_text
        for rel_start, rel_end, repl in pieces:
            updated = f"{updated[:rel_start]}{repl}{updated[rel_end:]}"
        result.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=c_start_idx + 1,
                end_line=c_end_idx + 1,
                replacement_lines=tuple(updated.splitlines(keepends=True)),
                rationale=rationale,
            )
        )
    return tuple(result)


def _find_proved_converter_calls(
    snapshot: CodemodSourceSnapshot,
    parsed: ParsedModule,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_classes: tuple[CompactIndexedClass, ...],
    *,
    min_copied_fields: int,
    custom_projectors: tuple[tuple[str, str], ...],
    call_lines: frozenset[int],
) -> tuple[list[_ProvedConverterCall], list[str]]:
    class_index = snapshot.compact_class_index
    header = CompactModuleClassHeader.from_module(parsed)
    runtime_bindings = dict(header.import_aliases)
    annotation_bindings = dict((*header.type_checking_import_aliases, *header.import_aliases))
    parsed_trees_by_path = {m.file_path: m.module for m in snapshot.parsed_modules}
    target_mod_ctx = _build_module_default_context(
        parsed.file_path, parsed.module_name, parsed.module
    )

    all_params = (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
    has_self = bool(enclosing_classes and all_params) and _is_instance_method(fn_node)
    self_param = all_params[0].arg if has_self else ""
    self_field_elems = (
        _collect_class_mro_iterable_field_elems(enclosing_classes[0], snapshot, class_index)
        if enclosing_classes and self_param
        else {}
    )
    local_bindings = _LocalBindingCollector.collect_for_function(
        fn_node,
        module_context=target_mod_ctx,
        self_param=self_param,
        self_field_iterable_elems=self_field_elems,
    )
    local_shadowed = local_bindings.shadowed_names

    collector = _CallsProbe()
    for stmt in fn_node.body:
        collector.visit(stmt)

    has_introspect: bool | None = None
    cls_param_name = _classmethod_param_name(fn_node)

    proved_calls: list[_ProvedConverterCall] = []
    reasons: list[str] = []
    for call in collector.calls:
        if call_lines and call.lineno not in call_lines:
            continue
        if call.args or len(call.keywords) < min_copied_fields:
            continue
        named_kws = _keyword_named_pairs(call.keywords)
        if named_kws is None:
            continue
        callee_parts = extract_pure_attr_chain(call.func)
        if not callee_parts:
            continue
        target_cls: CompactIndexedClass | None = None
        if enclosing_classes and cls_param_name:
            if callee_parts == (cls_param_name,):
                target_cls = enclosing_classes[0]
        if target_cls is None:
            target_cls = _resolve_symbol_from_parts(callee_parts, parsed, class_index, runtime_bindings)
        if target_cls is None:
            continue
        target_schema, target_reason = _init_and_all_dataclass_fields(class_index, target_cls)
        if target_schema is None:
            reasons.append(f"line {call.lineno}: {target_reason}")
            continue
        _target_all_fields, target_init_fields, target_field_owners = target_schema

        by_src: dict[tuple[str, ...], list[tuple[str, ast.keyword]]] = defaultdict(list)
        for kw_name, kw in named_kws:
            val_parts = extract_pure_attr_chain(kw.value)
            if len(val_parts) >= 2 and val_parts[-1] == kw_name:
                by_src[val_parts[:-1]].append((kw_name, kw))
        if not by_src:
            continue
        src_parts, copied_pairs = max(by_src.items(), key=lambda item: len(item[1]))
        if len(copied_pairs) < min_copied_fields:
            continue
        source_cls = _resolve_source_dataclass(
            src_parts,
            call_node=call,
            fn_node=fn_node,
            enclosing_classes=enclosing_classes,
            local_bindings=local_bindings,
            parsed=parsed,
            snapshot=snapshot,
            class_index=class_index,
            import_bindings=annotation_bindings,
        )
        if source_cls is None:
            reasons.append(
                f"line {call.lineno}: source `{'.'.join(src_parts)}` type is not a resolved dataclass"
            )
            continue
        source_schema, source_reason = _init_and_all_dataclass_fields(class_index, source_cls)
        if source_schema is None:
            reasons.append(f"line {call.lineno}: source {source_reason}")
            continue
        source_all_fields, _source_init_fields, _source_field_owners = source_schema

        copied_names = frozenset(name for name, _kw in copied_pairs)
        copied_ids = {id(kw) for _name, kw in copied_pairs}
        override_pairs = tuple((name, kw) for name, kw in named_kws if id(kw) not in copied_ids)
        override_kws = tuple(kw for _name, kw in override_pairs)
        override_names = frozenset(name for name, _kw in override_pairs)
        shared_fields = source_all_fields & target_init_fields

        if not copied_names.issubset(shared_fields):
            bad = sorted(copied_names - shared_fields)
            reasons.append(
                f"line {call.lineno}: copied attribute(s) {', '.join(bad)} are not declared "
                f"dataclass fields on both `{source_cls.qualname}` and `{target_cls.qualname}`"
            )
            continue
        if not override_names.issubset(target_init_fields):
            bad = sorted(override_names - target_init_fields)
            reasons.append(
                f"line {call.lineno}: override keyword(s) {', '.join(bad)} are not init fields on `{target_cls.qualname}`"
            )
            continue

        same_type = source_cls.symbol == target_cls.symbol
        omitted_set = (
            target_init_fields - (copied_names | override_names)
            if same_type
            else shared_fields - (copied_names | override_names)
        )
        preserved_defaults: tuple[ResolvedFieldDefault, ...] = ()
        if omitted_set:
            ordered_omitted_specs: list[tuple[str, str, str, str]] = []
            for fname, owner_sym in target_field_owners:
                if fname not in omitted_set:
                    continue
                owner_rec = class_index.class_for(owner_sym)
                if owner_rec is None:
                    ordered_omitted_specs.append((fname, "", "", ""))
                else:
                    owner_mod = owner_rec.symbol.removesuffix(f".{owner_rec.qualname}")
                    ordered_omitted_specs.append(
                        (fname, owner_rec.file_path, owner_mod, owner_rec.qualname)
                    )
            resolved_defs, def_reason = resolve_omitted_dataclass_field_defaults(
                ordered_omitted_specs,
                copied_count=len(copied_names),
                min_copied_fields=min_copied_fields,
                target_file_path=parsed.file_path,
                target_runtime_bindings=runtime_bindings,
                target_top_defs=target_mod_ctx.top_defs,
                local_shadowed=local_shadowed,
                parsed_trees_by_path=parsed_trees_by_path,
            )
            if resolved_defs is None:
                reasons.append(
                    f"line {call.lineno}: omitted field(s) {', '.join(sorted(omitted_set))} "
                    f"cannot preserve defaults ({def_reason})"
                )
                continue
            preserved_defaults = resolved_defs

        if custom_projectors:
            proj_mod, proj_fn = custom_projectors[0]
        else:
            if has_introspect is None:
                has_introspect = _snapshot_has_python_introspect(snapshot)
            if not has_introspect:
                reasons.append(
                    f"line {call.lineno}: projection `{source_cls.qualname}` -> "
                    f"`{target_cls.qualname}` requires "
                    f"`{'.'.join(CONSTRUCTOR_DATACLASS_PROJECTOR)}` "
                    "(or pass `--projector module:fn`)"
                )
                continue
            proj_mod, proj_fn = CONSTRUCTOR_DATACLASS_PROJECTOR

        if proj_fn in local_shadowed:
            reasons.append(f"line {call.lineno}: `{proj_fn}` is shadowed by a local variable/parameter")
            continue
        existing_binding = runtime_bindings.get(proj_fn)
        expected_fqn = f"{proj_mod}.{proj_fn}"
        if existing_binding is not None and existing_binding != expected_fqn:
            reasons.append(
                f"line {call.lineno}: `{proj_fn}` is already bound to `{existing_binding}` in module scope"
            )
            continue

        target_expr_src = ast.get_source_segment(parsed.source, call.func) or ".".join(callee_parts)
        source_expr_src = ".".join(src_parts)
        proved_calls.append(
            _ProvedConverterCall(
                call_node=call,
                target_expr_src=target_expr_src,
                source_expr_src=source_expr_src,
                target_cls=target_cls,
                source_cls=source_cls,
                copied_fields=tuple(sorted(copied_names)),
                override_keywords=override_kws,
                preserved_defaults=preserved_defaults,
                projector_module=proj_mod,
                projector_name=proj_fn,
            )
        )
    return proved_calls, reasons


@dataclass(frozen=True, kw_only=True)
class CollapseConverterChainOperation(RepositorySourceReprovedOperation):
    """Collapse dataclass field projections without changing their target constructors."""

    min_copied_fields: int = codemod_payload_field(
        RequiredIntegerPayloadValueCodec(),
        default=3,
    )
    projector: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    call_line: int | None = codemod_payload_field(
        IntegerPayloadValueCodec(),
        default=None,
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if not self.target.file_path:
            raise NeedsInput(
                "collapse-converter-chain requires a target file path",
                NeededInput.OPERATION,
            )
        parsed = snapshot.parsed_module_for_source_path(self.target.file_path)
        active_line = self.call_line if self.call_line is not None else 0
        targets = _FunctionTargetLocator.find_targets(
            parsed.module, self.target.qualname or "", active_line
        )
        if not targets:
            raise NeedsInput(
                f"cannot locate function `{self.target.qualname or self.call_line}` in `{self.target.file_path}`",
                NeededInput.OPERATION,
            )
        class_index = snapshot.compact_class_index
        custom_projectors = (_parse_projector_spec(self.projector),) if self.projector else ()
        call_lines = frozenset((active_line,)) if active_line > 0 else frozenset()
        proved_calls: list[_ProvedConverterCall] = []
        reasons: list[str] = []
        for matched_fn, enclosing_cls_qualname in targets:
            enclosing_cls = (
                class_index.class_for(f"{parsed.module_name}.{enclosing_cls_qualname}")
                if enclosing_cls_qualname
                else None
            )
            enclosing_classes = (enclosing_cls,) if enclosing_cls is not None else ()
            fn_proved, fn_reasons = _find_proved_converter_calls(
                snapshot,
                parsed,
                matched_fn,
                enclosing_classes,
                min_copied_fields=max(self.min_copied_fields, 2),
                custom_projectors=custom_projectors,
                call_lines=call_lines,
            )
            proved_calls.extend(fn_proved)
            reasons.extend(fn_reasons)
        if not proved_calls:
            detail = "; ".join(reasons[:3]) if reasons else "no proved >=3-field dataclass copy calls found"
            raise NeedsInput(
                f"no collapsible converter chain in `{self.target.qualname or self.target.file_path}`: {detail}",
                NeededInput.PROOF,
            )

        lines = tuple(parsed.source.splitlines(keepends=True))
        line_starts = _compute_line_starts(lines)
        raw_spans: list[tuple[int, int, SourceByteSpan, _ProvedConverterCall]] = []
        for item in proved_calls:
            span = SourceByteSpan.from_node(item.call_node)
            if span is None:
                continue
            start_off, end_off = span.character_offsets(lines, line_starts)
            raw_spans.append((start_off, end_off, span, item))
        raw_spans.sort(key=lambda entry: (entry[0], -entry[1]))
        selected: list[tuple[int, int, SourceByteSpan, _ProvedConverterCall]] = []
        for start_off, end_off, span, item in raw_spans:
            if selected and start_off < selected[-1][1]:
                continue
            selected.append((start_off, end_off, span, item))

        total_copied = sum(len(item.copied_fields) for _, _, _, item in selected)
        rationale = self.rationale_text(
            f"Collapse {len(selected)} hand-copied dataclass projection call(s) "
            f"({total_copied} copied fields) onto declared dataclass projection."
        )
        span_edits = tuple(
            MultilineAstSpanEdit(
                span=span,
                replacement=_format_replacement_call(parsed.source, item),
            )
            for _, _, span, item in selected
        )
        edits: list[NominalSourceEdit] = list(
            coalesce_multiline_span_edits(
                parsed.file_path,
                parsed.source,
                span_edits,
                rationale,
            )
        )
        import_bindings = dict(CompactModuleClassHeader.from_module(parsed).import_aliases)
        needed_import_sources: dict[str, None] = {}
        for _, _, _, item in selected:
            expected_fqn = f"{item.projector_module}.{item.projector_name}"
            if import_bindings.get(item.projector_name) != expected_fqn:
                needed_import_sources[
                    f"from {item.projector_module} import {item.projector_name}"
                ] = None
            for preserved in item.preserved_defaults:
                for imp_src in preserved.needed_imports:
                    needed_import_sources[imp_src] = None
        for imp_src in needed_import_sources:
            edits.append(
                ModuleImportMutation.from_source(
                    file_path=parsed.file_path,
                    import_source=imp_src,
                    rationale=rationale,
                )
            )
        return tuple(edits)


__all__ = (
    "ClassBodyFieldFacts",
    "CollapseConverterChainOperation",
    "MultilineAstSpanEdit",
    "ResolvedFieldDefault",
    "coalesce_multiline_span_edits",
    "collect_class_body_field_facts",
    "extract_annotation_base",
    "extract_field_projection",
    "extract_iterable_element_type",
    "extract_pure_attr_chain",
    "resolve_omitted_dataclass_field_defaults",
)
