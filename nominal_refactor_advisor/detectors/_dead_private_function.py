"""Detect unreferenced undecorated top-level private functions (PatternId 99).

An undecorated module-level `def _*` / `async def _*` (not a `__dunder__` hook
and not exported in `__all__`) whose name is never loaded, read as an attribute,
imported, or named in a string literal anywhere in the scanned repository is
dead code carried across refactors (TIME-6).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import PurePath

from nominal_refactor_advisor.ast_projection import LoadContextProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import (
    FileScopedEscapeDetector,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression


@dataclass(frozen=True)
class PrivateNameReads:
    """Private identifier reads (`_*`) collected from one scanned module."""

    names: frozenset[str]


class _PrivateNameReferenceProbe(ast.NodeVisitor):
    """Collect every `_*` name referenced as a Load, Attribute, ImportFrom, or str literal."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_") and LoadContextProbe.is_load_context(node.ctx):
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
        text = CompactValueExpression.project(node).constant_string
        if text is not None and text.startswith("_"):
            self.names.add(text)


def _is_test_module_path(file_path: str) -> bool:
    pure = PurePath(file_path)
    return pure.name.startswith("test_") or any(
        part in {"tests", "test"} for part in pure.parts
    )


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
        if _is_test_module_path(parsed_module.file_path):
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
    FileScopedEscapeDetector[RestatingSite, PrivateNameReads, frozenset[str]]
):
    """Undecorated top-level private function with zero references across the scan."""

    module_projection_family = DeadPrivateFunctionSiteFamily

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
