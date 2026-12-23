from __future__ import annotations
from nominal_refactor_advisor.ast_tools import collected_family
from dataclasses import dataclass
import ast
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.semantic_match import attribute_name, iter_ast_nodes, name_id
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_StoreSpec = tuple[str, str, int, str, int, str]
_DrainSite = tuple[str, SourceLocation]
_ProducerSite = tuple[str, str, SourceLocation]
_DRAIN_CALL_RE = re.compile('\\bself\\s*\\.\\s*[A-Za-z_]\\w*\\s*\\.\\s*(?:values|items)\\s*\\(')
_STORE_SUBSCRIPT_RE = re.compile('\\bself\\s*\\.\\s*[A-Za-z_]\\w*\\s*\\[')
@dataclass(frozen=True, slots=True)
class DeferredCallbackModuleSummary:
    drains: tuple[tuple[str, int, str], ...]
    stores: tuple[_StoreSpec, ...]

def _self_attr_name(node: ast.AST) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) and name_id(node.value) == 'self' else None

def _method_drains_dict_attr(func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[str, int]]:
    drained_attrs: dict[str, int] = {}
    has_invoking_loop = False
    for child in ast.walk(func):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in ('values', 'items') and (attr := _self_attr_name(child.func.value)) is not None and attr not in drained_attrs:
            drained_attrs[attr] = child.lineno
        elif isinstance(child, ast.For):
            targets = {n.id for n in ast.walk(child.target) if isinstance(n, ast.Name)}
            if targets and any((isinstance(n, ast.Call) and name_id(n.func) in targets for stmt in child.body for n in ast.walk(stmt))):
                has_invoking_loop = True
    return list(drained_attrs.items()) if has_invoking_loop else []

def _collect_class_method_stores(stmt: ast.AST, stores: list[_StoreSpec]) -> None:
    if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): return
    if not (all_args := [*stmt.args.posonlyargs, *stmt.args.args]) or all_args[0].arg != 'self': return
    param_indices = {arg.arg: idx for idx, arg in enumerate(all_args[1:])}
    for child in ast.walk(stmt):
        if not isinstance(child, ast.Assign) or (cb_name := name_id(child.value)) not in param_indices: continue
        for target in child.targets:
            if isinstance(target, ast.Subscript) and (dict_attr := _self_attr_name(target.value)) is not None and (key_name := name_id(target.slice)) in param_indices and key_name != cb_name:
                stores.append((stmt.name, dict_attr, param_indices[key_name], key_name, param_indices[cb_name], cb_name))

def _walk_producers_in_block(stmts: Sequence[ast.stmt], enclosing: str, file_path: str, stores_by_method: dict[str, tuple[_StoreSpec, ...]], out: list[_ProducerSite]) -> None:
    def _scan_calls(root: ast.AST, scope: str) -> None:
        for node in ast.walk(root):
            if not isinstance(node, ast.Call) or (method_name := attribute_name(node.func)) not in stores_by_method: continue
            _, _, key_idx, key_name, cb_idx, cb_name = stores_by_method[method_name][0]
            key_expr = node.args[key_idx] if key_idx < len(node.args) else next((kw.value for kw in node.keywords if kw.arg == key_name), None)
            cb_expr = node.args[cb_idx] if cb_idx < len(node.args) else next((kw.value for kw in node.keywords if kw.arg == cb_name), None)
            if isinstance(key_expr, ast.Constant) and isinstance(key_expr.value, str) and cb_expr is not None:
                out.append((method_name, key_expr.value, SourceLocation(file_path=file_path, line=node.lineno, symbol=scope or method_name)))
    for stmt in stmts:
        match stmt:
            case ast.ClassDef(): _walk_producers_in_block(stmt.body, f'{enclosing}.{stmt.name}' if enclosing else stmt.name, file_path, stores_by_method, out)
            case ast.FunctionDef() | ast.AsyncFunctionDef(): _scan_calls(stmt, f'{enclosing}.{stmt.name}' if enclosing else stmt.name)
            case _: _scan_calls(stmt, enclosing)

def _deferred_callback_key_collision_module_family_collect(parsed_module: ParsedModule) -> list[DeferredCallbackModuleSummary]:
    if 'class ' not in (source := parsed_module.source):
        return []
    has_drain, has_store = (_DRAIN_CALL_RE.search(source) is not None, _STORE_SUBSCRIPT_RE.search(source) is not None)
    if not has_drain and (not has_store):
        return []
    file_path = str(parsed_module.path)
    drains: list[_DrainSite] = []
    stores: list[_StoreSpec] = []
    for cls_node in iter_ast_nodes(parsed_module.module, ast.ClassDef):
        for stmt in cls_node.body:
            if has_drain and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                drains.extend(((dict_attr, SourceLocation(file_path=file_path, line=drain_line, symbol=f'{cls_node.name}.{stmt.name}')) for dict_attr, drain_line in _method_drains_dict_attr(stmt)))
            if has_store:
                _collect_class_method_stores(stmt, stores)
    if 'module' not in parsed_module.__dict__:
        parsed_module.release_transient_ast_caches()
    return [] if not drains and (not stores) else [DeferredCallbackModuleSummary(drains=tuple(((attr, loc.line, loc.symbol) for attr, loc in drains)), stores=tuple(stores))]
DeferredCallbackKeyCollisionModuleFamily = collected_family('DeferredCallbackKeyCollisionModuleFamily', _deferred_callback_key_collision_module_family_collect, item_type=DeferredCallbackModuleSummary)

def _collect_collisions(modules: ParsedModuleSet) -> list[tuple[str, str, str, tuple[SourceLocation, ...], tuple[SourceLocation, ...]]]:
    CollectedFamilyCacheContext.preload_family_batches(modules, DeferredCallbackKeyCollisionModuleFamily)
    drains_by_attr: dict[str, list[SourceLocation]] = defaultdict(list)
    candidate_stores: list[_StoreSpec] = []
    for mod in modules:
        file_path = str(mod.path)
        for summary in collect_family_items(mod, DeferredCallbackKeyCollisionModuleFamily):
            for dict_attr, line, symbol in summary.drains: drains_by_attr[dict_attr].append(SourceLocation(file_path=file_path, line=line, symbol=symbol))
            candidate_stores.extend(summary.stores)
    if not drains_by_attr: return []
    stores_by_method: dict[str, list[_StoreSpec]] = defaultdict(list)
    for store in candidate_stores:
        if store[1] in drains_by_attr: stores_by_method[store[0]].append(store)
    if not stores_by_method: return []
    frozen_stores = {method: tuple(items) for method, items in stores_by_method.items()}
    producer_call_re = re.compile('\\b(?:' + '|'.join((re.escape(name) for name in sorted(frozen_stores))) + ')\\s*\\(')
    producers: list[_ProducerSite] = []
    for mod in modules:
        if producer_call_re.search(mod.source) is None: continue
        _walk_producers_in_block(mod.module.body, '', str(mod.path), frozen_stores, producers)
        if 'module' not in mod.__dict__: mod.release_transient_ast_caches()
    by_key: dict[tuple[str, str], list[SourceLocation]] = defaultdict(list)
    for method_name, key_literal, loc in producers: by_key[method_name, key_literal].append(loc)
    results: list[tuple[str, str, str, tuple[SourceLocation, ...], tuple[SourceLocation, ...]]] = []
    for (method_name, key_literal), locs in sorted(by_key.items()):
        if len((unique_locs := tuple(dict.fromkeys(sorted(locs, key=lambda loc: (loc.file_path, loc.line)))))) < 2: continue
        dict_attr = frozen_stores[method_name][0][1]
        results.append((method_name, key_literal, dict_attr, unique_locs, tuple(drains_by_attr[dict_attr])))
    return results

class ConstantKeyDeferredCallbackOverwriteDetector(IssueDetector):
    finding_spec = finding_spec_template(PatternId.CONSTANT_KEY_DEFERRED_CALLBACK_OVERWRITE, 'Multiple producers register deferred callbacks under the same constant key', 'Multiple distinct call sites write deferred callbacks under the same constant string key into a single-slot dict store. If each write represents a separate occurrence rather than an idempotent latest-state snapshot, a second write before drain silently overwrites the first.', 'a unique per-occurrence token (such as a fresh token instance) for occurrence callbacks, keeping constant string keys only for latest-state snapshots', 'cross-module store, drain, and constant-key producer call sites', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW,))
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(f"""{len(producer_locs)} distinct producer sites call `{method_name}({key_literal!r}, ...)` into single-slot deferred callback dict `self.{dict_attr}` (drained at `{Path(drain_locs[0].file_path).name}:{drain_locs[0].line}` in `{drain_locs[0].symbol}`). Producers: {', '.join((f"{Path(loc.file_path).name}:{loc.line} ({loc.symbol or '<module>'})" for loc in producer_locs))}. Confirm whether {key_literal!r} is a latest-state snapshot (last-write-wins) or distinct occurrences that need a unique per-call token so queued callbacks are not silently overwritten.""", (*producer_locs, *drain_locs)) for method_name, key_literal, dict_attr, producer_locs, drain_locs in _collect_collisions(modules)]
