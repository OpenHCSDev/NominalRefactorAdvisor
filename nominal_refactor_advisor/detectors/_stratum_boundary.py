"""First-class stratum DAG & forbidden-dependency enforcement detector.

Counts EVERY import edge — top-level, `if TYPE_CHECKING:`, and local/lazy imports inside
functions or classes — as a real architectural dependency edge against `[tool.nominal-refactor-advisor.strata]`
(and `[tool.nominal-refactor-advisor] forbidden-imports`).

Closes the escape hatch where an agent hides an upward layer import behind `if TYPE_CHECKING:`
or a local import, and reports the exact bridge symbol(s), `min_legal_stratum` / `max_caller_stratum`
bounds, and `nra boundary` prescription.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import import_modules
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import (
    CapabilityTag,
    ObservationTag,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph, SymbolStratumBounds


@dataclass(frozen=True)
class _StratumImportSite:
    target_module: str
    lineno: int
    import_kind: str  # "top-level" | "TYPE_CHECKING" | "local"
    enclosing_symbol: str


class _TypeCheckingTestProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.matched = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "TYPE_CHECKING":
            self.matched = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "TYPE_CHECKING":
            self.matched = True


class _AllImportSitesCollector(ast.NodeVisitor):
    """Collect every import site (top-level, TYPE_CHECKING, and local) with exact kind."""

    def __init__(self, module: ParsedModule) -> None:
        self._identity = module.module_path_identity
        self.sites: list[_StratumImportSite] = []
        self._in_type_checking = False
        self._enclosing_symbol = ""
        self._depth = 0

    def _current_kind(self) -> str:
        if self._in_type_checking:
            return "TYPE_CHECKING"
        if self._depth > 0:
            return "local"
        return "top-level"

    def visit_If(self, node: ast.If) -> None:
        probe = _TypeCheckingTestProbe()
        probe.visit(node.test)
        if probe.matched:
            prev = self._in_type_checking
            self._in_type_checking = True
            for stmt in node.body:
                self.visit(stmt)
            self._in_type_checking = prev
            for stmt in node.orelse:
                self.visit(stmt)
            return
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev_sym = self._enclosing_symbol
        if not prev_sym:
            self._enclosing_symbol = node.name
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1
        self._enclosing_symbol = prev_sym

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        prev_sym = self._enclosing_symbol
        if not prev_sym:
            self._enclosing_symbol = node.name
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1
        self._enclosing_symbol = prev_sym

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        prev_sym = self._enclosing_symbol
        if not prev_sym:
            self._enclosing_symbol = node.name
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1
        self._enclosing_symbol = prev_sym

    def visit_Import(self, node: ast.Import) -> None:
        kind = self._current_kind()
        for alias in node.names:
            self.sites.append(
                _StratumImportSite(
                    target_module=alias.name,
                    lineno=node.lineno,
                    import_kind=kind,
                    enclosing_symbol=self._enclosing_symbol,
                )
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mods = import_modules(node)
        resolved = self._identity.resolve_import_from_module(
            imported_module=mods[0] if mods else None,
            level=node.level,
        )
        if not resolved:
            return
        self.sites.append(
            _StratumImportSite(
                target_module=resolved,
                lineno=node.lineno,
                import_kind=self._current_kind(),
                enclosing_symbol=self._enclosing_symbol,
            )
        )


def _format_symbol_bounds_note(
    module_name: str,
    site: _StratumImportSite,
    sym_graph: SymbolDependencyGraph,
    bounds_map: dict[str, SymbolStratumBounds],
    stratum_graph: StratumGraph,
) -> str:
    notes: list[str] = []
    if site.enclosing_symbol:
        fqn = f"{module_name}.{site.enclosing_symbol}"
        b = bounds_map.get(fqn)
        if b is not None and b.is_inverted:
            min_s = ",".join(b.min_legal_strata) or "none"
            max_s = ",".join(b.max_caller_strata) or "none"
            notes.append(
                f"Symbol `{fqn}` is proved inverted (min_legal_stratum={min_s} > max_caller_stratum={max_s}): "
                "introduce an ABC/hook seam rather than hiding the import."
            )
        elif b is not None and b.is_misplaced:
            notes.append(
                f"Symbol `{fqn}` has feasible stratum {','.join(b.feasible_strata)}: move it there."
            )
    else:
        src_stratum_name = stratum_graph.stratum_for_module(module_name)
        tgt_stratum_name = stratum_graph.stratum_for_module(site.target_module)
        upper_prefixes: tuple[str, ...] = ()
        forbid_ext: frozenset[str] = frozenset()
        if tgt_stratum_name is not None:
            upper_prefixes = stratum_graph.by_name[tgt_stratum_name].modules
        elif src_stratum_name is not None:
            forbid_ext = stratum_graph.by_name[src_stratum_name].forbid_external

        def _matches_upper(mod: str) -> bool:
            return any(mod == p or mod.startswith(f"{p}.") for p in upper_prefixes)

        bridge = sym_graph.module_bridge_summary(
            module_name,
            is_upper_symbol=lambda sym: _matches_upper(sym.rsplit(".", 1)[0]),
            is_upper_module=_matches_upper,
            forbid_externals=forbid_ext,
        )
        if bridge.bridge_symbols:
            short_bridges = ", ".join(s.rsplit(".", 1)[-1] for s in bridge.bridge_symbols[:5])
            if len(bridge.bridge_symbols) > 5:
                short_bridges += f" (+{len(bridge.bridge_symbols) - 5})"
            if bridge.clean_symbols:
                notes.append(
                    f"Mixed-file bridge: only {len(bridge.bridge_symbols)} of {bridge.total_symbols} "
                    f"symbol(s) [{short_bridges}] require this upper/external edge "
                    f"({len(bridge.clean_symbols)} symbol(s) are lower-clean — split the container)."
                )
            else:
                notes.append(f"Bridge symbol(s): [{short_bridges}].")
    return (" " + " ".join(notes)) if notes else ""


class StratumBoundaryViolationDetector(IssueDetector):
    """Enforce declared stratum DAG & forbidden-external rules across ALL import kinds."""

    detector_id = "stratum_boundary_violation"
    finding_spec = finding_spec_template(
        PatternId.STRATUM_BOUNDARY_VIOLATION,
        "Import crosses declared stratum boundary",
        (
            "Declared architectural strata forbid lower-stratum modules from depending on "
            "upper-stratum modules or banned externals. Counting `if TYPE_CHECKING:` and "
            "local/lazy imports as real stratum edges closes escape hatches so moving symbols "
            "to their true stratum (or cutting an ABC/hook seam) is the cheapest path to green."
        ),
        "move the upper-bound symbol(s) to their legal stratum or introduce a minimal ABC/hook seam",
        "module import violating [tool.nominal-refactor-advisor.strata] or forbidden-imports",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return self._scan_modules(modules, target_modules=frozenset(m.module_name for m in modules.modules))

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = frozenset(
            module.module_name for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return []
        return self._scan_modules(modules, target_modules=target_modules)

    def _scan_modules(
        self,
        modules: ParsedModuleSet,
        *,
        target_modules: frozenset[str],
    ) -> list[RefactorFinding]:
        if not modules.modules:
            return []
        stratum_graph = DeclaredRoot.stratum_graph_for(modules.modules[0].path)
        if not stratum_graph.has_strata and not stratum_graph.forbidden_imports:
            return []

        raw_violations: list[tuple[ParsedModule, _StratumImportSite, str]] = []
        for mod in modules.modules:
            if mod.module_name not in target_modules:
                continue
            if "import" not in mod.source:
                continue
            collector = _AllImportSitesCollector(mod)
            with mod.transient_ast() as tree:
                collector.visit(tree)
            seen_keys: set[tuple[str, int, str]] = set()
            for site in collector.sites:
                reason = stratum_graph.violation_reason(mod.module_name, site.target_module)
                if reason is None:
                    continue
                dedup = (site.target_module, site.lineno, site.import_kind)
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                raw_violations.append((mod, site, reason))

        if not raw_violations:
            return []

        sym_graph = SymbolDependencyGraph.from_parsed_modules(modules.modules)
        bounds_map: dict[str, SymbolStratumBounds] = (
            sym_graph.evaluate_strata(stratum_graph) if stratum_graph.has_strata else {}
        )

        findings: list[RefactorFinding] = []
        for mod, site, reason in raw_violations:
            src_stratum = stratum_graph.stratum_for_module(mod.module_name)
            tgt_stratum = stratum_graph.stratum_for_module(site.target_module)
            kind_label = (
                f"{site.import_kind} import inside `{site.enclosing_symbol}`"
                if site.enclosing_symbol
                else f"{site.import_kind} import"
            )
            escape_note = (
                " (`if TYPE_CHECKING:` and local imports count as real stratum edges — "
                "hiding an upward import does not fix a stratum violation.)"
                if site.import_kind != "top-level"
                else ""
            )
            bounds_note = _format_symbol_bounds_note(
                mod.module_name, site, sym_graph, bounds_map, stratum_graph
            )
            cmd_note = ""
            if src_stratum is not None and tgt_stratum is not None:
                cmd_note = (
                    f" Run `nra boundary --lower {src_stratum} --upper {tgt_stratum}` "
                    "for the global hoist/split/min-cut plan."
                )
            elif src_stratum is not None:
                cmd_note = (
                    f" Run `nra boundary --lower {src_stratum}` "
                    "for the global hoist/split/min-cut plan."
                )
            summary = (
                f"`{mod.module_name}` has a {kind_label} of `{site.target_module}`: "
                f"{reason}.{escape_note}{bounds_note}{cmd_note}"
            )
            findings.append(
                self.build_finding(
                    summary,
                    (
                        SourceLocation(
                            file_path=str(mod.path),
                            line=site.lineno,
                            symbol=site.enclosing_symbol or mod.module_name,
                        ),
                    ),
                )
            )
        return findings


__all__ = ("StratumBoundaryViolationDetector",)
