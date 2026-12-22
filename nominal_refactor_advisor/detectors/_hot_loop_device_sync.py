from __future__ import annotations
import ast
from collections.abc import Iterator, Mapping, Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.detectors._base import FocusedCompactScopeContext
from nominal_refactor_advisor.detectors._relocation_escapes import FileScopedEscapeDetector, is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, ScanSiteFamily
from nominal_refactor_advisor.semantic_match import iter_ast_nodes
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_DIRECT_SYNC_ATTRS = frozenset({'item', 'tolist', 'cpu', 'numpy'})
_DEFERRED_SUFFIXES = ('_tensor', '_tensors', '_deferred')
SyncSiblingFacts = declare_record('SyncSiblingFacts', [('sibling_map', 'tuple[tuple[str, str], ...]')])

def _has_backward_call(stmts: Sequence[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.For, ast.AsyncFor, ast.While)): continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'backward': return True
        stack.extend(ast.iter_child_nodes(node))
    return False

def _scan_hot_loops(root: ast.AST, parsed_module: ParsedModule) -> list[RestatingSite]:
    seen_direct: set[tuple[int, str]] = set()
    seen_discarded: set[tuple[int, str]] = set()
    sites: list[RestatingSite] = []
    def _scan_body(stmts: Sequence[ast.stmt], has_backward: bool) -> None:
        def _walk(node: ast.AST) -> None:
            match node:
                case ast.If() | ast.For() | ast.AsyncFor() | ast.While() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
                case ast.Expr(value=ast.Call(func=ast.Attribute(attr=attr)) as call) if has_backward and not attr.startswith('_'):
                    if (key := (call.lineno, attr)) not in seen_discarded:
                        seen_discarded.add(key)
                        sites.append(HotLoopDeviceSyncSiteFamily.site(parsed_module, call, attr, attr, (ast.unparse(call),)))
                    _walk(call)
                case ast.Call(func=ast.Attribute(value=recv, attr=attr)) as call:
                    tag = 'cuda.synchronize' if attr == 'synchronize' and ExpressionReference.decoded(recv).terminal_name == 'cuda' else attr if has_backward and attr in _DIRECT_SYNC_ATTRS else ''
                    if tag and (key := (call.lineno, tag)) not in seen_direct:
                        seen_direct.add(key)
                        sites.append(HotLoopDeviceSyncSiteFamily.site(parsed_module, call, tag, '', (ast.unparse(call),)))
                    visit_children(call, _walk)
                case _: visit_children(node, _walk)
        for item in stmts: _walk(item)
    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)): _scan_body(node.body, _has_backward_call(node.body))
        visit_children(node, _visit)
    _visit(root)
    return sites

class HotLoopDeviceSyncSiteFamily(ScanSiteFamily[RestatingSite, SyncSiblingFacts]):
    item_type = ScanModule
    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> SyncSiblingFacts:
        if 'class ' not in (source := parsed_module.source) or not any((suffix in source for suffix in _DEFERRED_SUFFIXES)): return SyncSiblingFacts(())
        pairs: set[tuple[str, str]] = set()
        for node in iter_ast_nodes(parsed_module.module, ast.ClassDef):
            methods = {fn.name for fn in FunctionDefinition.within(node.body) if not fn.name.startswith('_')}
            for name in methods: pairs.update(((name, f'{node.name}.{sibling}') for suffix in _DEFERRED_SUFFIXES if (sibling := f'{name}{suffix}') in methods))
        return SyncSiblingFacts(tuple(sorted(pairs)))
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or ('synchronize' not in (source := parsed_module.source) and 'backward' not in source): return
        yield from _scan_hot_loops(parsed_module.module, parsed_module)

class HotLoopDeviceSyncDetector(FileScopedEscapeDetector[RestatingSite, SyncSiblingFacts, dict[str, tuple[str, ...]]]):
    module_projection_family = HotLoopDeviceSyncSiteFamily
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((site for item in scope_context.target_items_by_family.get(HotLoopDeviceSyncSiteFamily, ()) if isinstance(item, ScanModule) for site in item.sites))): return {}
        if not (needed_groups := frozenset((site.group for site in target_sites if site.group))): return {HotLoopDeviceSyncSiteFamily: scope_context.target_module_names}
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and 'class ' in source and any((suffix in source for suffix in _DEFERRED_SUFFIXES)) and any((name in source for name in needed_groups)): req_mods.add(mod_name)
        return {HotLoopDeviceSyncSiteFamily: frozenset(req_mods)}
    def joined(self, modules: Sequence[ScanModule[RestatingSite, SyncSiblingFacts]]) -> dict[str, tuple[str, ...]]:
        siblings: dict[str, set[str]] = {}
        for module in modules:
            for method_name, sibling_label in module.facts.sibling_map: siblings.setdefault(method_name, set()).add(sibling_label)
        return {name: tuple(sorted(labels)) for name, labels in siblings.items()}
    def restates(self, site: RestatingSite, context: dict[str, tuple[str, ...]]) -> bool: return not site.group or site.group in context
    restated = RestatedFact(fact='This training/step loop stalls the accelerator every iteration with an unguarded host-device synchronization (`.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `cuda.synchronize()`, or a discarded sync call whose class already provides a `*_tensor`/`*_deferred` sibling), starving the GPU pipeline (IMPL-13).', owner="Deferred metric accumulation belongs on-device in scalar GPU tensors (or the class's `*_tensor`/`*_deferred` method) with one batched flush on logging cadence or post-step.", factoring='Keep scalar tensors on device inside the hot loop, call the `*_tensor`/`*_deferred` sibling instead of discarding the sync call, and flush once behind the logging cadence. Template: `step_sum = step_sum + loss.detach().float(); grad_norm_t = descent.end_tensor()` inside the loop, then `if step % report_every == 0: vals = torch.stack((step_sum, grad_norm_t)).tolist()`.')
    finding_spec = restated.spec(PatternId.HOT_LOOP_DEVICE_SYNC, 'Unguarded host-device sync inside training or step loop', 'on-device tensor accumulation with cadence-gated host flush', 'training loop calls `.item()`/`.tolist()`/`.cpu()`/`cuda.synchronize()` or discards a sync call with a `*_tensor`/`*_deferred` sibling', (CapabilityTag.PROVENANCE, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: dict[str, tuple[str, ...]]) -> str:
        return f"{len(sites)} unguarded host-device sync(s) inside training/step loop: {_listed((f'`{site.detail[0]}` (use `{"/".join(alts)}`)' if (alts := context.get(site.group, ())[:2]) else f'`{site.detail[0]}`' for site in sites))} — stalls the GPU every step."
__all__ = ['HotLoopDeviceSyncDetector', 'HotLoopDeviceSyncSiteFamily', 'SyncSiblingFacts']
