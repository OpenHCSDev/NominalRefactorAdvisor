"""Detect unreferenced undecorated top-level private functions (PatternId 99).

An undecorated module-level `def _*` / `async def _*` (not a `__dunder__` hook
and not exported in `__all__`) whose name is never loaded, read as an attribute,
imported, or named in a string literal anywhere in the scanned repository is
dead code carried across refactors (TIME-6).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    FocusedCompactScopeContext,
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
from nominal_refactor_advisor.refactors.target_deletion import (
    DeadPrivateFunctionFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class PrivateNameReads:
    """Private identifier reads (`_*`) collected from one scanned module."""

    names: frozenset[str]


class _PrivateNameReferenceProbe(ast.NodeVisitor):
    """Collect every `_*` name referenced as a Load, Attribute, ImportFrom, or str literal."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            match node.ctx:
                case ast.Load():
                    self.names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.names.add(node.attr)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name.startswith("_"):
                self.names.add(alias.name)

    def visit_Constant(self, node: ast.Constant) -> None:
        match node.value:
            case str() as text if text.startswith("_"):
                self.names.add(text)


class DeadPrivateFunctionSiteFamily(
    ScanSiteFamily[RestatingSite, PrivateNameReads]
):
    """Collect undecorated top-level `def _*` declarations and all `_*` reads."""

    item_type = ScanModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> PrivateNameReads:
        probe = _PrivateNameReferenceProbe()
        probe.visit(parsed_module.module)
        return PrivateNameReads(frozenset(probe.names))

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        for node in FunctionDefinition.within(parsed_module.module.body):
            name = node.name
            if (
                not name.startswith("_")
                or (name.startswith("__") and name.endswith("__"))
                or node.decorator_list
            ):
                continue
            yield cls.site(parsed_module, node, name, name, (name,))


class DeadPrivateFunctionDetector(
    FileScopedEscapeDetector[RestatingSite, PrivateNameReads, frozenset[str]],
    DeadPrivateFunctionFindingRecipeSynthesizer,
):
    """Undecorated top-level private function with zero references across the scan."""

    module_projection_family = DeadPrivateFunctionSiteFamily
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_items = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                DeadPrivateFunctionSiteFamily, ()
            )
            if isinstance(item, ScanModule)
        )
        target_reads: set[str] = set()
        declared: set[str] = set()
        for item in target_items:
            for site in item.sites:
                declared.add(site.group)
            if isinstance(item.facts, PrivateNameReads):
                target_reads.update(item.facts.names)
        remaining = declared - target_reads
        if not remaining:
            return {}
        search = re.compile(
            "|".join((*sorted(map(re.escape, remaining)), r"\\x", r"\\u", r"\\N\{"))
        ).search
        matching = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if search(src) is not None
        )
        return {DeadPrivateFunctionSiteFamily: matching}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        target_sites = [
            site
            for module in target_modules
            for site in DeadPrivateFunctionSiteFamily.sites(module)
        ]
        if not target_sites:
            return []
        remaining = {site.group for site in target_sites}
        referenced: set[str] = set()
        target_paths = frozenset(module.path for module in target_modules)
        ordered_modules = (
            *target_modules,
            *(module for module in modules if module.path not in target_paths),
        )
        for module in ordered_modules:
            source = module.source
            if (
                not any(name in source for name in remaining)
                and "\\x" not in source
                and "\\u" not in source
                and "\\N{" not in source
            ):
                continue
            batch = module.in_memory_family_batch(DeadPrivateFunctionSiteFamily)
            if batch is not None and batch.items:
                names = batch.items[0].facts.names
            else:
                names = DeadPrivateFunctionSiteFamily.facts(module).names
            hit = remaining & names
            if hit:
                referenced.update(hit)
                remaining.difference_update(hit)
                if not remaining:
                    return []
        return self.findings_from_sites(target_sites, frozenset(referenced))

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, PrivateNameReads]]
    ) -> frozenset[str]:
        referenced: set[str] = set()
        for module in modules:
            referenced.update(module.facts.names)
        return frozenset(referenced)

    restated = RestatedFact(
        fact="The undecorated top-level private function has zero references (name loads, attribute reads, imports, or string literals) anywhere in the scanned repository: dead code left behind after refactoring.",
        owner="Live helper logic is owned by its callers or by a class in the domain family; unreferenced private helpers belong in git history, not in the module.",
        factoring="Delete the unreferenced private function (and any imports that become unused once it is removed).",
    )
    finding_spec = restated.spec(
        PatternId.DEAD_PRIVATE_FUNCTION,
        "Unreferenced private top-level function",
        "live callers or deletion of dead private helpers",
        "an undecorated non-dunder top-level `def _*` / `async def _*` in a non-test module whose name is never loaded, imported, accessed as an attribute, or named in a string literal anywhere in the scanned modules",
        (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def restates(self, site: RestatingSite, context: frozenset[str]) -> bool:
        return site.group not in context

    def describe(
        self, sites: Sequence[RestatingSite], context: frozenset[str]
    ) -> str:
        del context
        listed = _listed(f"`{site.group}`" for site in sites)
        return (
            f"{len(sites)} undecorated top-level private function(s) have zero "
            f"references across the scan: {listed}."
        )


__all__ = (
    "DeadPrivateFunctionDetector",
    "DeadPrivateFunctionSiteFamily",
    "PrivateNameReads",
)
