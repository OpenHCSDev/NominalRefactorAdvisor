"""Detect non-stdlib module imports used solely to read `.__name__` (PatternId 98).

Importing a project or third-party module at runtime solely to evaluate
`mod.__name__` (for example, to build a `python -m <mod>` subprocess argv)
executes the imported module and pulls its entire transitive dependency graph
into startup just to spell a dotted module path string (Paper 1 §2; BOUND-8).
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.detectors._relocation_escapes import (
    FileScopedEscapeDetector,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression


@dataclass(frozen=True)
class ModuleNameCandidateSite(RestatingSite):
    """One non-stdlib module import whose every runtime read ends in `.__name__`."""

    target_module: str
    is_direct_import: bool


class _ExplicitAllCollector(ast.NodeVisitor):
    """Collect string names exported via top-level `__all__`."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Constant(self, node: ast.Constant) -> None:
        text = CompactValueExpression.project(node).constant_string
        if text is not None:
            self.names.add(text)


class _TopLevelImportAndExportScanner(ShallowAstNodeProbe):
    """Collect top-level non-stdlib imports and `__all__` exports without descending."""

    def __init__(self) -> None:
        self.bindings: dict[str, tuple[ast.stmt, str, bool]] = {}
        self.duplicate_bounds: set[str] = set()
        self.from_imported_modules: set[str] = set()
        self._all_collector = _ExplicitAllCollector()

    @property
    def exported_names(self) -> frozenset[str]:
        return frozenset(self._all_collector.names)

    def _record_binding(
        self, bound: str, stmt: ast.stmt, target: str, is_direct: bool
    ) -> None:
        if bound in self.bindings:
            self.duplicate_bounds.add(bound)
        else:
            self.bindings[bound] = (stmt, target, is_direct)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            if top in sys.stdlib_module_names:
                continue
            self._record_binding(alias.asname or top, node, alias.name, True)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if not node.module or node.level != 0:
            return
        top = node.module.split(".", 1)[0]
        if top in sys.stdlib_module_names:
            return
        self.from_imported_modules.add(node.module)
        for alias in node.names:
            if alias.name == "*":
                continue
            self._record_binding(
                alias.asname or alias.name,
                node,
                f"{node.module}.{alias.name}",
                False,
            )

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if ExpressionReference.decoded(target).identifier == "__all__":
                self._all_collector.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            ExpressionReference.decoded(node.target).identifier == "__all__"
            and node.value
        ):
            self._all_collector.visit(node.value)


_USAGE_LEAF_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset(
    (
        ast.Constant,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.Import,
        ast.ImportFrom,
        ast.alias,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.Global,
        ast.Nonlocal,
    )
)


def _scan_module_name_usage(
    module: ast.Module,
    candidates: frozenset[str],
) -> tuple[dict[str, list[tuple[str, ...]]], set[str]]:
    """Track every runtime read/rebind of candidate imported module bindings top-down."""

    uses: dict[str, list[tuple[str, ...]]] = {name: [] for name in candidates}
    rebound: set[str] = set()
    skip_types = _USAGE_LEAF_SKIP_TYPES
    iter_children = ast.iter_child_nodes
    stack: list[ast.AST] = list(module.body)
    while stack:
        node = stack.pop()
        node_type = type(node)
        if node_type in skip_types:
            continue
        if node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            attrs: list[str] = [node.attr]
            current: ast.expr = node.value
            while type(current) is ast.Attribute:
                attrs.append(current.attr)
                current = current.value
            if type(current) is ast.Name and current.id in candidates:
                if LoadContextProbe.is_load_context(current.ctx):
                    uses[current.id].append(tuple(reversed(attrs)))
                else:
                    rebound.add(current.id)
                continue
            if type(current) not in skip_types:
                stack.append(current)
            continue
        if node_type is ast.Name:
            assert isinstance(node, ast.Name)
            if node.id in candidates:
                if LoadContextProbe.is_load_context(node.ctx):
                    uses[node.id].append(())
                else:
                    rebound.add(node.id)
            continue
        stack.extend(iter_children(node))
    return uses, rebound


def _is_name_only_binding(
    bound: str,
    candidates: dict[str, tuple[ast.stmt, str, bool]],
    read_chains: Sequence[tuple[str, ...]],
) -> bool:
    return (
        bound in candidates
        and bool(read_chains)
        and all(chain and chain[-1] == "__name__" for chain in read_chains)
    )


class ImportOnlyForModuleNameSiteFamily(
    ScanSiteFamily[ModuleNameCandidateSite, str]
):
    """Collect top-level non-stdlib imports read only via `.__name__` plus module names."""

    item_type = ScanModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> str:
        return parsed_module.module_name

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ModuleNameCandidateSite]:
        if "__name__" not in parsed_module.source:
            return
        scanner = _TopLevelImportAndExportScanner()
        for stmt in parsed_module.module.body:
            scanner.visit(stmt)
        exported = scanner.exported_names
        candidates = {
            bound: info
            for bound, info in scanner.bindings.items()
            if bound not in scanner.duplicate_bounds and bound not in exported
        }
        if not candidates:
            return
        uses, rebound = _scan_module_name_usage(
            parsed_module.module, frozenset(candidates)
        )
        eagerly_loaded_modules = set(scanner.from_imported_modules)
        for bound, (_stmt, target_module, is_direct) in scanner.bindings.items():
            if not is_direct:
                continue
            read_chains = uses.get(bound, ())
            if not _is_name_only_binding(bound, candidates, read_chains):
                eagerly_loaded_modules.add(target_module)
        for bound, (stmt, target_module, is_direct_import) in candidates.items():
            if bound in rebound:
                continue
            read_chains = uses[bound]
            if not read_chains:
                continue
            if any(
                loaded == target_module or loaded.startswith(f"{target_module}.")
                for loaded in eagerly_loaded_modules
            ):
                continue
            if all(chain and chain[-1] == "__name__" for chain in read_chains):
                yield ModuleNameCandidateSite(
                    file_path=parsed_module.file_path,
                    lineno=stmt.lineno,
                    symbol=bound,
                    group=target_module,
                    detail=(bound, target_module),
                    target_module=target_module,
                    is_direct_import=is_direct_import,
                )


class ImportOnlyForModuleNameDetector(
    FileScopedEscapeDetector[
        ModuleNameCandidateSite,
        str,
        frozenset[str],
    ]
):
    """Non-stdlib module imported solely to read `.__name__` pulls heavy deps for a string."""

    supports_focused_report_scope = True
    module_projection_family = ImportOnlyForModuleNameSiteFamily

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                ImportOnlyForModuleNameSiteFamily, ()
            )
            if isinstance(item, ScanModule)
            for site in item.sites
            if isinstance(site, ModuleNameCandidateSite)
        )
        if not target_sites:
            return {}
        req_mods = set(scope_context.target_module_names)
        sources_by_mod = scope_context.sources_by_mod
        for site in target_sites:
            if not site.is_direct_import and site.target_module in sources_by_mod:
                req_mods.add(site.target_module)
        return {ImportOnlyForModuleNameSiteFamily: frozenset(req_mods)}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return []
        target_scan_modules = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(
                module, ImportOnlyForModuleNameSiteFamily
            )
        )
        if not any(mod.sites for mod in target_scan_modules):
            return []
        context = frozenset(module.module_name for module in modules)
        findings = self.findings_from_sites(
            (site for mod in target_scan_modules for site in mod.sites),
            context,
        )
        return self._normalize_findings(findings, config)

    def joined(
        self,
        modules: Sequence[ScanModule[ModuleNameCandidateSite, str]],
    ) -> frozenset[str]:
        return frozenset(module.facts for module in modules)

    restated = RestatedFact(
        fact="The module imports a non-stdlib module at runtime solely to read its `.__name__`, executing that module and pulling its transitive dependencies into import time just to obtain a dotted module name string.",
        owner="A module path passed to a subprocess or CLI (`python -m ...`) is owned by a lightweight spec/path helper (`importlib.util.find_spec` or verified package-relative path) rather than eagerly executing the target module.",
        factoring="Delete the eager import and derive the verified module name without importing its runtime dependencies (for example via a verified sibling-path helper or `importlib.util.find_spec`).",
    )
    finding_spec = restated.spec(
        PatternId.IMPORT_ONLY_FOR_MODULE_NAME,
        "Module imported solely to read `.__name__`",
        "verified module-path resolution without eager runtime import",
        "a top-level non-stdlib `import` (or `from pkg import submod` naming a scanned module) whose only runtime reads anywhere in the module end in `.__name__`",
        (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def restates(
        self, site: ModuleNameCandidateSite, context: frozenset[str]
    ) -> bool:
        return site.is_direct_import or site.target_module in context

    def describe(
        self, sites: Sequence[ModuleNameCandidateSite], context: frozenset[str]
    ) -> str:
        del context
        listed = _listed(f"`{site.symbol}` -> `{site.target_module}`" for site in sites)
        return (
            f"{len(sites)} non-stdlib module import(s) are read solely for `.__name__`: "
            f"{listed}."
        )


__all__ = (
    "ImportOnlyForModuleNameDetector",
    "ImportOnlyForModuleNameSiteFamily",
    "ModuleNameCandidateSite",
)
