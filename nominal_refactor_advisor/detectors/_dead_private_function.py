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
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.target_deletion import DeleteSelectedTargetsOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.codemod_target_selectors import TargetSetExpressionSelector
from nominal_refactor_advisor.refactors.target_deletion import _PrivateHelperReferenceProbe
from nominal_refactor_advisor.refactor_concepts import RefactorConcept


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
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RefactorConcept,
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

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "deleting unreferenced private helpers requires full source context",
                (NeededInput.PROOF,),
            )
        if not finding.evidence:
            return self.rejected_evaluation(
                "dead private function finding carries no target evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        candidates: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for evidence in finding.evidence:
            name = evidence.symbol
            if not name.startswith("_") or (
                name.startswith("__") and name.endswith("__")
            ):
                return self.rejected_evaluation(
                    f"target `{name}` is not a private top-level helper",
                    (NeededInput.PROOF,),
                )
            key = (evidence.file_path, name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            candidates.append((evidence.file_path, name))

        candidate_names = frozenset(name for _, name in candidates)
        probe = _PrivateHelperReferenceProbe(candidate_names)
        for module in snapshot.module_nodes_by_file_path.values():
            probe.visit(module)
        if probe.referenced:
            live = ", ".join(sorted(probe.referenced))
            return self.rejected_evaluation(
                f"private helper(s) still referenced across full snapshot context: {live}",
                (NeededInput.PROOF,),
            )

        names_by_file: dict[str, list[str]] = {}
        for file_path, name in candidates:
            names_by_file.setdefault(file_path, []).append(name)
        selector = TargetSetExpressionSelector(
            include=tuple(
                SourceIndexTargetSelector(
                    node_kinds=(AstTargetNodeKind.FUNCTION,),
                    file_paths=(file_path,),
                    qualnames=tuple(names),
                )
                for file_path, names in names_by_file.items()
            )
        )
        selected = selector.target_ids(context)
        if len(selected) != len(candidates) or any(
            snapshot.source_index.target_by_id[target_id].decorators
            for target_id in selected
        ):
            return self.rejected_evaluation(
                "every target must be one undecorated top-level function: "
                + ", ".join(f"`{name}`" for _, name in candidates),
                (NeededInput.PROOF,),
            )
        recipe = RefactorRecipe(
            recipe_id=f"delete-dead-private-function-{finding.stable_id}",
            reason=f"Delete unreferenced private helper(s) in {finding.evidence[0].file_path}",
            operations=(
                DeleteSelectedTargetsOperation(
                    selector=selector,
                    selection_count=SelectionCountExpectation(exact=len(candidates)),
                    rationale="Delete unreferenced private helper(s): "
                    + ", ".join(f"`{name}`" for _, name in candidates)
                    + ".",
                ),
            ),
        )
        return self.executable_evaluation(recipe)


__all__ = (
    "DeadPrivateFunctionDetector",
    "DeadPrivateFunctionSiteFamily",
    "PrivateNameReads",
)
