"""Detect unguarded host-device syncs inside training or step loops (PatternId 102).

Stalling an accelerator every iteration with an unguarded `.item()`, `.tolist()`,
`.cpu()`, `.numpy()`, `cuda.synchronize()`, or a discarded synchronous call when
a `*_tensor`/`*_deferred` sibling exists starves the GPU and pegs CPU (IMPL-13).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    FocusedCompactScopeContext,
    NonNestedScopeVisitor,
)
from nominal_refactor_advisor.detectors._relocation_escapes import (
    FileScopedEscapeDetector,
    is_test_module_path,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_DIRECT_SYNC_ATTRS = frozenset({"item", "tolist", "cpu", "numpy"})
_DEFERRED_SUFFIXES = ("_tensor", "_tensors", "_deferred")


@dataclass(frozen=True)
class SyncSiblingFacts:
    """Method names in one module whose declaring class also provides a `*_tensor`/`*_deferred` sibling."""

    sibling_map: tuple[tuple[str, str], ...]


class _AttrReceiverProbe(ShallowAstNodeProbe):
    """Capture `attr` and receiver terminal name on an `ast.Attribute`."""

    def __init__(self) -> None:
        self.attr = ""
        self.receiver_terminal = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.attr = node.attr
        self.receiver_terminal = ExpressionReference.decoded(node.value).terminal_name or ""


class _AttributeCallProbe(ShallowAstNodeProbe):
    """Collect public attribute calls `recv.attr(...)` at the root of an expression."""

    def __init__(self) -> None:
        self.public_calls: list[tuple[ast.Call, str]] = []

    def visit_Call(self, node: ast.Call) -> None:
        attr_probe = _AttrReceiverProbe()
        attr_probe.visit(node.func)
        if attr_probe.attr and not attr_probe.attr.startswith("_"):
            self.public_calls.append((node, attr_probe.attr))


class _BackwardCallDetector(NonNestedScopeVisitor):
    """True when any call in the current loop's own body (not nested loops) invokes `.backward(...)`."""

    def __init__(self) -> None:
        self.found = False

    def visit_For(self, node: ast.For) -> None:
        del node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        del node

    def visit_While(self, node: ast.While) -> None:
        del node

    def visit_Call(self, node: ast.Call) -> None:
        if self.found:
            return
        probe = _AttrReceiverProbe()
        probe.visit(node.func)
        if probe.attr == "backward":
            self.found = True
            return
        self.generic_visit(node)


class _SyncSiblingCollector(ast.NodeVisitor):
    """Collect `(method, 'Class.method_tensor')` pairs across class definitions."""

    def __init__(self) -> None:
        self.pairs: set[tuple[str, str]] = set()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        methods = {
            fn.name
            for fn in FunctionDefinition.within(node.body)
            if not fn.name.startswith("_")
        }
        for name in methods:
            for suffix in _DEFERRED_SUFFIXES:
                sibling = f"{name}{suffix}"
                if sibling in methods:
                    self.pairs.add((name, f"{node.name}.{sibling}"))
        self.generic_visit(node)


class _UnconditionalCallCollector(NonNestedScopeVisitor):
    """Collect direct sync calls and discarded attribute calls executed every loop iteration."""

    def __init__(self, has_backward: bool) -> None:
        self._has_backward = has_backward
        self.direct_syncs: list[tuple[ast.Call, str]] = []
        self.discarded_calls: list[tuple[ast.Call, str]] = []

    def visit_If(self, node: ast.If) -> None:
        del node

    def visit_For(self, node: ast.For) -> None:
        del node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        del node

    def visit_While(self, node: ast.While) -> None:
        del node

    def visit_Expr(self, node: ast.Expr) -> None:
        if self._has_backward:
            probe = _AttributeCallProbe()
            probe.visit(node.value)
            self.discarded_calls.extend(probe.public_calls)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        probe = _AttrReceiverProbe()
        probe.visit(node.func)
        if probe.attr == "synchronize" and probe.receiver_terminal == "cuda":
            self.direct_syncs.append((node, "cuda.synchronize"))
        elif self._has_backward and probe.attr in _DIRECT_SYNC_ATTRS:
            self.direct_syncs.append((node, probe.attr))
        self.generic_visit(node)


class _LoopVisitor(ast.NodeVisitor):
    """Visit every loop in a module and scan its unconditional body."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._parsed_module = parsed_module
        self._seen_direct: set[tuple[int, str]] = set()
        self._seen_discarded: set[tuple[int, str]] = set()
        self.sites: list[RestatingSite] = []

    def _scan_loop(self, loop: ast.For | ast.AsyncFor | ast.While) -> None:
        backward = _BackwardCallDetector()
        for stmt in loop.body:
            backward.visit(stmt)
            if backward.found:
                break
        collector = _UnconditionalCallCollector(backward.found)
        for stmt in loop.body:
            collector.visit(stmt)
        for call_node, attr in collector.discarded_calls:
            key = (call_node.lineno, attr)
            if key not in self._seen_discarded:
                self._seen_discarded.add(key)
                self.sites.append(
                    HotLoopDeviceSyncSiteFamily.site(
                        self._parsed_module,
                        call_node,
                        attr,
                        attr,
                        (ast.unparse(call_node),),
                    )
                )
        for call_node, attr in collector.direct_syncs:
            key = (call_node.lineno, attr)
            if key not in self._seen_direct:
                self._seen_direct.add(key)
                self.sites.append(
                    HotLoopDeviceSyncSiteFamily.site(
                        self._parsed_module,
                        call_node,
                        attr,
                        "",
                        (ast.unparse(call_node),),
                    )
                )
        self.generic_visit(loop)

    def visit_For(self, node: ast.For) -> None:
        self._scan_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._scan_loop(node)

    def visit_While(self, node: ast.While) -> None:
        self._scan_loop(node)


class HotLoopDeviceSyncSiteFamily(ScanSiteFamily[RestatingSite, SyncSiblingFacts]):
    """Collect unguarded GPU syncs and discarded sync-sibling calls inside loops."""

    item_type = ScanModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> SyncSiblingFacts:
        source = parsed_module.source
        if "class " not in source or not any(
            suffix in source for suffix in _DEFERRED_SUFFIXES
        ):
            return SyncSiblingFacts(())
        collector = _SyncSiblingCollector()
        collector.visit(parsed_module.module)
        return SyncSiblingFacts(tuple(sorted(collector.pairs)))

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        source = parsed_module.source
        if "synchronize" not in source and "backward" not in source:
            return
        visitor = _LoopVisitor(parsed_module)
        visitor.visit(parsed_module.module)
        yield from visitor.sites


class HotLoopDeviceSyncDetector(
    FileScopedEscapeDetector[RestatingSite, SyncSiblingFacts, dict[str, tuple[str, ...]]]
):
    """Training/step loop stalls the accelerator with an unguarded per-step host sync."""

    module_projection_family = HotLoopDeviceSyncSiteFamily
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                HotLoopDeviceSyncSiteFamily, ()
            )
            if isinstance(item, ScanModule)
            for site in item.sites
        )
        if not target_sites:
            return {}
        needed_groups = frozenset(site.group for site in target_sites if site.group)
        if not needed_groups:
            return {HotLoopDeviceSyncSiteFamily: scope_context.target_module_names}
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if (
                mod_name not in req_mods
                and "class " in source
                and any(suffix in source for suffix in _DEFERRED_SUFFIXES)
                and any(name in source for name in needed_groups)
            ):
                req_mods.add(mod_name)
        return {HotLoopDeviceSyncSiteFamily: frozenset(req_mods)}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules.modules if includes_path(m.path))
        if not target_modules:
            return []
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(
                target_modules, HotLoopDeviceSyncSiteFamily
            )
            target_sites = tuple(
                site
                for module in target_modules
                for mod_rec in collect_family_items(module, HotLoopDeviceSyncSiteFamily)
                for site in mod_rec.sites
            )
            if not target_sites:
                return []
            needed_groups = frozenset(site.group for site in target_sites if site.group)
            siblings: dict[str, set[str]] = {}
            if needed_groups:
                sibling_candidates = tuple(
                    module
                    for module in modules.modules
                    if "class " in module.source
                    and any(suffix in module.source for suffix in _DEFERRED_SUFFIXES)
                    and any(name in module.source for name in needed_groups)
                )
                if sibling_candidates:
                    CollectedFamilyCacheContext.preload_family_batches(
                        sibling_candidates, HotLoopDeviceSyncSiteFamily
                    )
                    for module in sibling_candidates:
                        for mod_rec in collect_family_items(
                            module, HotLoopDeviceSyncSiteFamily
                        ):
                            for method_name, sibling_label in mod_rec.facts.sibling_map:
                                if method_name in needed_groups:
                                    siblings.setdefault(method_name, set()).add(
                                        sibling_label
                                    )
        context = {name: tuple(sorted(labels)) for name, labels in siblings.items()}
        findings = self.findings_from_sites(target_sites, context)
        return self._normalize_findings(findings, config)

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, SyncSiblingFacts]]
    ) -> dict[str, tuple[str, ...]]:
        siblings: dict[str, set[str]] = {}
        for module in modules:
            for method_name, sibling_label in module.facts.sibling_map:
                siblings.setdefault(method_name, set()).add(sibling_label)
        return {name: tuple(sorted(labels)) for name, labels in siblings.items()}

    def restates(
        self, site: RestatingSite, context: dict[str, tuple[str, ...]]
    ) -> bool:
        return not site.group or site.group in context

    restated = RestatedFact(
        fact="This training/step loop stalls the accelerator every iteration with an unguarded host-device synchronization (`.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `cuda.synchronize()`, or a discarded sync call whose class already provides a `*_tensor`/`*_deferred` sibling), starving the GPU pipeline (IMPL-13).",
        owner="Deferred metric accumulation belongs on-device in scalar GPU tensors (or the class's `*_tensor`/`*_deferred` method) with one batched flush on logging cadence or post-step.",
        factoring=(
            "Keep scalar tensors on device inside the hot loop, call the `*_tensor`/`*_deferred` sibling instead of discarding the sync call, and flush once behind the logging cadence. "
            "Template: `step_sum = step_sum + loss.detach().float(); grad_norm_t = descent.end_tensor()` inside the loop, then `if step % report_every == 0: vals = torch.stack((step_sum, grad_norm_t)).tolist()`."
        ),
    )
    finding_spec = restated.spec(
        PatternId.HOT_LOOP_DEVICE_SYNC,
        "Unguarded host-device sync inside training or step loop",
        "on-device tensor accumulation with cadence-gated host flush",
        "training loop calls `.item()`/`.tolist()`/`.cpu()`/`cuda.synchronize()` or discards a sync call with a `*_tensor`/`*_deferred` sibling",
        (CapabilityTag.PROVENANCE, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: dict[str, tuple[str, ...]],
    ) -> str:
        labels: list[str] = []
        for site in sites:
            alts = context.get(site.group, ())[:2]
            if alts:
                labels.append(f"`{site.detail[0]}` (use `{'/'.join(alts)}`)")
            else:
                labels.append(f"`{site.detail[0]}`")
        return (
            f"{len(sites)} unguarded host-device sync(s) inside training/step loop: "
            f"{_listed(labels)} — stalls the GPU every step."
        )


__all__ = [
    "HotLoopDeviceSyncDetector",
    "HotLoopDeviceSyncSiteFamily",
    "SyncSiblingFacts",
]
