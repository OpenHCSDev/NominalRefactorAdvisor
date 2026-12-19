"""Detect repeated constant-key writes into a dict-backed deferred-callback store."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import singledispatch
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

# (method_name, dict_attr, key_arg_idx, key_param_name, cb_arg_idx, cb_param_name)
_StoreSpec = tuple[str, str, int, str, int, str]
# (dict_attr, SourceLocation)
_DrainSite = tuple[str, SourceLocation]
# (method_name, key_literal, SourceLocation)
_ProducerSite = tuple[str, str, SourceLocation]


@singledispatch
def _str_literal_value(_node: ast.AST) -> str | None:
    return None


@_str_literal_value.register(ast.Constant)
def _str_literal_value_constant(node: ast.Constant) -> str | None:
    return _extract_str_value(node.value)


@singledispatch
def _extract_str_value(_value: object) -> str | None:
    return None


@_extract_str_value.register(str)
def _extract_str_value_str(value: str) -> str | None:
    return value


@singledispatch
def _name_id(_node: ast.AST) -> str | None:
    return None


@_name_id.register(ast.Name)
def _name_id_ident(node: ast.Name) -> str | None:
    return node.id


@singledispatch
def _self_attr_name(_node: ast.AST) -> str | None:
    return None


@_self_attr_name.register(ast.Attribute)
def _self_attr_name_attr(node: ast.Attribute) -> str | None:
    if _name_id(node.value) == "self":
        return node.attr
    return None


@singledispatch
def _attr_name(_node: ast.AST) -> str | None:
    return None


@_attr_name.register(ast.Attribute)
def _attr_name_attr(node: ast.Attribute) -> str | None:
    return node.attr


@singledispatch
def _subscript_parts(_node: ast.AST) -> tuple[str, str] | None:
    return None


@_subscript_parts.register(ast.Subscript)
def _subscript_parts_sub(node: ast.Subscript) -> tuple[str, str] | None:
    dict_attr = _self_attr_name(node.value)
    key_name = _name_id(node.slice)
    if dict_attr is None or key_name is None:
        return None
    return (dict_attr, key_name)


@singledispatch
def _collect_store_assign(
    _node: ast.AST,
    _param_indices: dict[str, int],
    _out: list[tuple[str, str, str]],
) -> None:
    return


@_collect_store_assign.register(ast.Assign)
def _collect_store_assign_stmt(
    node: ast.Assign,
    param_indices: dict[str, int],
    out: list[tuple[str, str, str]],
) -> None:
    cb_name = _name_id(node.value)
    if cb_name is None or cb_name not in param_indices:
        return
    for target in node.targets:
        parts = _subscript_parts(target)
        if parts is None:
            continue
        dict_attr, key_name = parts
        if key_name in param_indices and key_name != cb_name:
            out.append((dict_attr, key_name, cb_name))


@singledispatch
def _nested_self_attr(_node: ast.AST) -> str | None:
    return None


@_nested_self_attr.register(ast.Attribute)
def _nested_self_attr_attr(node: ast.Attribute) -> str | None:
    return _self_attr_name(node.value)


@singledispatch
def _dict_values_attr_and_line(_node: ast.AST) -> tuple[str, int] | None:
    return None


@_dict_values_attr_and_line.register(ast.Call)
def _dict_values_attr_and_line_call(node: ast.Call) -> tuple[str, int] | None:
    method = _attr_name(node.func)
    if method not in ("values", "items"):
        return None
    attr = _nested_self_attr(node.func)
    if attr is None:
        return None
    return (attr, node.lineno)


@singledispatch
def _collect_loop_target_names(_node: ast.AST, _out: set[str]) -> None:
    return


@_collect_loop_target_names.register(ast.Name)
def _collect_loop_target_names_ident(node: ast.Name, out: set[str]) -> None:
    out.add(node.id)


@_collect_loop_target_names.register(ast.Tuple)
def _collect_loop_target_names_tuple(node: ast.Tuple, out: set[str]) -> None:
    for elt in node.elts:
        _collect_loop_target_names(elt, out)


@singledispatch
def _collect_called_ident(_node: ast.AST, _out: set[str]) -> None:
    return


@_collect_called_ident.register(ast.Call)
def _collect_called_ident_call(node: ast.Call, out: set[str]) -> None:
    ident = _name_id(node.func)
    if ident is not None:
        out.add(ident)


@singledispatch
def _for_loop_invokes_target(_node: ast.AST) -> bool:
    return False


@_for_loop_invokes_target.register(ast.For)
def _for_loop_invokes_target_for(node: ast.For) -> bool:
    targets: set[str] = set()
    _collect_loop_target_names(node.target, targets)
    if not targets:
        return False
    called: set[str] = set()
    for stmt in node.body:
        for child in ast.walk(stmt):
            _collect_called_ident(child, called)
    return bool(targets & called)


def _method_drains_dict_attr(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[tuple[str, int]]:
    drained_attrs: dict[str, int] = {}
    has_invoking_loop = False
    for child in ast.walk(func):
        found = _dict_values_attr_and_line(child)
        if found is not None and found[0] not in drained_attrs:
            drained_attrs[found[0]] = found[1]
        if _for_loop_invokes_target(child):
            has_invoking_loop = True
    if not has_invoking_loop:
        return []
    return list(drained_attrs.items())


def _method_param_indices(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, int]:
    all_args = [*func.args.posonlyargs, *func.args.args]
    if not all_args or all_args[0].arg != "self":
        return {}
    return {arg.arg: idx for idx, arg in enumerate(all_args[1:])}


@singledispatch
def _collect_class_method_drains(
    _stmt: ast.AST,
    _class_name: str,
    _file_path: str,
    _drains: list[_DrainSite],
) -> None:
    return


@_collect_class_method_drains.register(ast.FunctionDef)
@_collect_class_method_drains.register(ast.AsyncFunctionDef)
def _collect_class_method_drains_func(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str,
    file_path: str,
    drains: list[_DrainSite],
) -> None:
    for dict_attr, drain_line in _method_drains_dict_attr(stmt):
        drains.append(
            (
                dict_attr,
                SourceLocation(
                    file_path=file_path,
                    line=drain_line,
                    symbol=f"{class_name}.{stmt.name}",
                ),
            )
        )


@singledispatch
def _collect_class_method_stores(
    _stmt: ast.AST,
    _stores: list[_StoreSpec],
) -> None:
    return


@_collect_class_method_stores.register(ast.FunctionDef)
@_collect_class_method_stores.register(ast.AsyncFunctionDef)
def _collect_class_method_stores_func(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
    stores: list[_StoreSpec],
) -> None:
    param_indices = _method_param_indices(stmt)
    if not param_indices:
        return
    found_assigns: list[tuple[str, str, str]] = []
    for child in ast.walk(stmt):
        _collect_store_assign(child, param_indices, found_assigns)
    for dict_attr, key_name, cb_name in found_assigns:
        stores.append(
            (
                stmt.name,
                dict_attr,
                param_indices[key_name],
                key_name,
                param_indices[cb_name],
                cb_name,
            )
        )


@singledispatch
def _collect_class_defs_from_stmt(
    _node: ast.AST,
    _out: list[ast.ClassDef],
) -> None:
    return


@_collect_class_defs_from_stmt.register(ast.ClassDef)
def _collect_class_defs_from_class(
    node: ast.ClassDef,
    out: list[ast.ClassDef],
) -> None:
    out.append(node)
    for stmt in node.body:
        _collect_class_defs_from_stmt(stmt, out)


@_collect_class_defs_from_stmt.register(ast.FunctionDef)
@_collect_class_defs_from_stmt.register(ast.AsyncFunctionDef)
@_collect_class_defs_from_stmt.register(ast.With)
@_collect_class_defs_from_stmt.register(ast.AsyncWith)
def _collect_class_defs_from_body(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.With | ast.AsyncWith,
    out: list[ast.ClassDef],
) -> None:
    for stmt in node.body:
        _collect_class_defs_from_stmt(stmt, out)


@_collect_class_defs_from_stmt.register(ast.If)
@_collect_class_defs_from_stmt.register(ast.For)
@_collect_class_defs_from_stmt.register(ast.AsyncFor)
@_collect_class_defs_from_stmt.register(ast.While)
def _collect_class_defs_from_branched(
    node: ast.If | ast.For | ast.AsyncFor | ast.While,
    out: list[ast.ClassDef],
) -> None:
    for stmt in node.body:
        _collect_class_defs_from_stmt(stmt, out)
    for stmt in node.orelse:
        _collect_class_defs_from_stmt(stmt, out)


@_collect_class_defs_from_stmt.register(ast.Try)
@_collect_class_defs_from_stmt.register(ast.TryStar)
def _collect_class_defs_from_try(
    node: ast.Try | ast.TryStar,
    out: list[ast.ClassDef],
) -> None:
    for stmt in node.body:
        _collect_class_defs_from_stmt(stmt, out)
    for handler in node.handlers:
        for stmt in handler.body:
            _collect_class_defs_from_stmt(stmt, out)
    for stmt in node.orelse:
        _collect_class_defs_from_stmt(stmt, out)
    for stmt in node.finalbody:
        _collect_class_defs_from_stmt(stmt, out)


def _iter_class_defs_in_stmts(stmts: list[ast.stmt]) -> list[ast.ClassDef]:
    classes: list[ast.ClassDef] = []
    for stmt in stmts:
        _collect_class_defs_from_stmt(stmt, classes)
    return classes


def _arg_for_param(call: ast.Call, arg_idx: int, param_name: str) -> ast.expr | None:
    if arg_idx < len(call.args):
        return call.args[arg_idx]
    for kw in call.keywords:
        if kw.arg == param_name:
            return kw.value
    return None


@singledispatch
def _collect_producer_calls(
    _node: ast.AST,
    _enclosing: str,
    _file_path: str,
    _stores_by_method: dict[str, tuple[_StoreSpec, ...]],
    _out: list[_ProducerSite],
) -> None:
    return


@_collect_producer_calls.register(ast.Call)
def _collect_producer_calls_call(
    node: ast.Call,
    enclosing: str,
    file_path: str,
    stores_by_method: dict[str, tuple[_StoreSpec, ...]],
    out: list[_ProducerSite],
) -> None:
    method_name = _attr_name(node.func)
    if method_name is None or method_name not in stores_by_method:
        return
    _, _, key_idx, key_name, cb_idx, cb_name = stores_by_method[method_name][0]
    key_expr = _arg_for_param(node, key_idx, key_name)
    cb_expr = _arg_for_param(node, cb_idx, cb_name)
    if key_expr is None or cb_expr is None:
        return
    key_literal = _str_literal_value(key_expr)
    if key_literal is None:
        return
    out.append(
        (
            method_name,
            key_literal,
            SourceLocation(
                file_path=file_path,
                line=node.lineno,
                symbol=enclosing or method_name,
            ),
        )
    )


def _walk_producers_in_block(
    stmts: Sequence[ast.stmt],
    enclosing: str,
    file_path: str,
    stores_by_method: dict[str, tuple[_StoreSpec, ...]],
    out: list[_ProducerSite],
) -> None:
    for stmt in stmts:
        _visit_producer_stmt(stmt, enclosing, file_path, stores_by_method, out)


@singledispatch
def _visit_producer_stmt(
    stmt: ast.AST,
    enclosing: str,
    file_path: str,
    stores_by_method: dict[str, tuple[_StoreSpec, ...]],
    out: list[_ProducerSite],
) -> None:
    for child in ast.walk(stmt):
        _collect_producer_calls(child, enclosing, file_path, stores_by_method, out)


@_visit_producer_stmt.register(ast.ClassDef)
def _visit_producer_stmt_class(
    stmt: ast.ClassDef,
    enclosing: str,
    file_path: str,
    stores_by_method: dict[str, tuple[_StoreSpec, ...]],
    out: list[_ProducerSite],
) -> None:
    next_scope = f"{enclosing}.{stmt.name}" if enclosing else stmt.name
    _walk_producers_in_block(stmt.body, next_scope, file_path, stores_by_method, out)


@_visit_producer_stmt.register(ast.FunctionDef)
@_visit_producer_stmt.register(ast.AsyncFunctionDef)
def _visit_producer_stmt_func(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing: str,
    file_path: str,
    stores_by_method: dict[str, tuple[_StoreSpec, ...]],
    out: list[_ProducerSite],
) -> None:
    next_scope = f"{enclosing}.{stmt.name}" if enclosing else stmt.name
    for child in ast.walk(stmt):
        _collect_producer_calls(child, next_scope, file_path, stores_by_method, out)


_DRAIN_CALL_RE = re.compile(r"\bself\s*\.\s*[A-Za-z_]\w*\s*\.\s*(?:values|items)\s*\(")
_STORE_SUBSCRIPT_RE = re.compile(r"\bself\s*\.\s*[A-Za-z_]\w*\s*\[")


@dataclass(frozen=True, slots=True)
class DeferredCallbackModuleSummary:
    """Compact per-module drain and candidate store specs for deferred callback dicts."""

    drains: tuple[tuple[str, int, str], ...]
    stores: tuple[_StoreSpec, ...]


class DeferredCallbackKeyCollisionModuleFamily(
    CollectedFamily[DeferredCallbackModuleSummary]
):
    """Per-module cached drain and store sites for ConstantKeyDeferredCallbackOverwriteDetector."""

    item_type = DeferredCallbackModuleSummary

    @classmethod
    def collect(
        cls,
        parsed_module: ParsedModule,
    ) -> list[DeferredCallbackModuleSummary]:
        source = parsed_module.source
        if "class " not in source:
            return []
        has_drain = _DRAIN_CALL_RE.search(source) is not None
        has_store = _STORE_SUBSCRIPT_RE.search(source) is not None
        if not has_drain and not has_store:
            return []
        was_parsed = "module" in parsed_module.__dict__
        file_path = str(parsed_module.path)
        drains: list[_DrainSite] = []
        stores: list[_StoreSpec] = []
        for cls_node in _iter_class_defs_in_stmts(parsed_module.module.body):
            for stmt in cls_node.body:
                if has_drain:
                    _collect_class_method_drains(stmt, cls_node.name, file_path, drains)
                if has_store:
                    _collect_class_method_stores(stmt, stores)
        if not was_parsed:
            parsed_module.release_transient_ast_caches()
        if not drains and not stores:
            return []
        return [
            DeferredCallbackModuleSummary(
                drains=tuple((attr, loc.line, loc.symbol) for attr, loc in drains),
                stores=tuple(stores),
            ),
        ]


def _collect_collisions(
    modules: ParsedModuleSet,
) -> list[tuple[str, str, str, tuple[SourceLocation, ...], tuple[SourceLocation, ...]]]:
    CollectedFamilyCacheContext.preload_family_batches(
        modules, DeferredCallbackKeyCollisionModuleFamily
    )
    drains_by_attr: dict[str, list[SourceLocation]] = defaultdict(list)
    candidate_stores: list[_StoreSpec] = []
    for mod in modules:
        file_path = str(mod.path)
        for summary in collect_family_items(
            mod, DeferredCallbackKeyCollisionModuleFamily
        ):
            for dict_attr, line, symbol in summary.drains:
                drains_by_attr[dict_attr].append(
                    SourceLocation(file_path=file_path, line=line, symbol=symbol)
                )
            candidate_stores.extend(summary.stores)

    if not drains_by_attr:
        return []

    drained_attrs = frozenset(drains_by_attr)
    stores = [store for store in candidate_stores if store[1] in drained_attrs]

    stores_by_method: dict[str, list[_StoreSpec]] = defaultdict(list)
    for store in stores:
        stores_by_method[store[0]].append(store)

    if not stores_by_method:
        return []

    frozen_stores = {
        method: tuple(items) for method, items in stores_by_method.items()
    }
    producer_call_re = re.compile(
        r"\b(?:"
        + "|".join(re.escape(name) for name in sorted(frozen_stores))
        + r")\s*\("
    )
    producers: list[_ProducerSite] = []
    for mod in modules:
        if producer_call_re.search(mod.source) is None:
            continue
        was_parsed = "module" in mod.__dict__
        _walk_producers_in_block(
            mod.module.body, "", str(mod.path), frozen_stores, producers
        )
        if not was_parsed:
            mod.release_transient_ast_caches()

    by_key: dict[tuple[str, str], list[SourceLocation]] = defaultdict(list)
    for method_name, key_literal, loc in producers:
        by_key[(method_name, key_literal)].append(loc)

    results: list[
        tuple[str, str, str, tuple[SourceLocation, ...], tuple[SourceLocation, ...]]
    ] = []
    for (method_name, key_literal), locs in sorted(by_key.items()):
        unique_locs = tuple(
            dict.fromkeys(sorted(locs, key=lambda loc: (loc.file_path, loc.line)))
        )
        if len(unique_locs) < 2:
            continue
        dict_attr = frozen_stores[method_name][0][1]
        results.append(
            (
                method_name,
                key_literal,
                dict_attr,
                unique_locs,
                tuple(drains_by_attr[dict_attr]),
            )
        )
    return results


class ConstantKeyDeferredCallbackOverwriteDetector(IssueDetector):
    """Flag multiple distinct producers writing deferred callbacks under one constant key."""

    finding_spec = finding_spec_template(
        PatternId.CONSTANT_KEY_DEFERRED_CALLBACK_OVERWRITE,
        "Multiple producers register deferred callbacks under the same constant key",
        (
            "Multiple distinct call sites write deferred callbacks under the same constant "
            "string key into a single-slot dict store. If each write represents a separate "
            "occurrence rather than an idempotent latest-state snapshot, a second write "
            "before drain silently overwrites the first."
        ),
        (
            "a unique per-occurrence token (such as a fresh token instance) for occurrence "
            "callbacks, keeping constant string keys only for latest-state snapshots"
        ),
        "cross-module store, drain, and constant-key producer call sites",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _build_collision_finding(
        self,
        method_name: str,
        key_literal: str,
        dict_attr: str,
        producer_locs: tuple[SourceLocation, ...],
        drain_locs: tuple[SourceLocation, ...],
    ) -> RefactorFinding:
        drain = drain_locs[0]
        producer_summary = ", ".join(
            f"{Path(loc.file_path).name}:{loc.line} ({loc.symbol or '<module>'})"
            for loc in producer_locs
        )
        summary = (
            f"{len(producer_locs)} distinct producer sites call "
            f"`{method_name}({key_literal!r}, ...)` into "
            f"single-slot deferred callback dict `self.{dict_attr}` "
            f"(drained at `{Path(drain.file_path).name}:{drain.line}` in "
            f"`{drain.symbol}`). "
            f"Producers: {producer_summary}. Confirm whether {key_literal!r} "
            f"is a latest-state snapshot (last-write-wins) or distinct occurrences that "
            f"need a unique per-call token so queued callbacks are not silently overwritten."
        )
        return self.build_finding(summary, (*producer_locs, *drain_locs))

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return [
            self._build_collision_finding(
                method_name,
                key_literal,
                dict_attr,
                producer_locs,
                drain_locs,
            )
            for method_name, key_literal, dict_attr, producer_locs, drain_locs in _collect_collisions(
                modules
            )
        ]
