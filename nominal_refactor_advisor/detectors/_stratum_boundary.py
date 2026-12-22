from __future__ import annotations
import ast
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import import_modules
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import CapabilityTag, ObservationTag, RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph, SymbolStratumBounds

def _collect_import_sites(root: ast.AST, module: ParsedModule) -> list[tuple[str, int, str, str]]:
    identity = module.module_path_identity
    sites: list[tuple[str, int, str, str]] = []
    def _visit(node: ast.AST, in_tc: bool, enclosing: str, depth: int) -> None:
        kind = 'TYPE_CHECKING' if in_tc else 'local' if depth > 0 else 'top-level'
        match node:
            case ast.If(test=ast.Name(id='TYPE_CHECKING') | ast.Attribute(attr='TYPE_CHECKING')):
                for s in node.body: _visit(s, True, enclosing, depth)
                for s in node.orelse: _visit(s, in_tc, enclosing, depth)
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                visit_children(node, lambda ch: _visit(ch, in_tc, enclosing or name, depth + 1))
            case ast.Import(names=aliases): sites.extend(((a.name, node.lineno, kind, enclosing) for a in aliases))
            case ast.ImportFrom():
                mods = import_modules(node)
                if (res := identity.resolve_import_from_module(imported_module=mods[0] if mods else None, level=node.level)): sites.append((res, node.lineno, kind, enclosing))
            case _: visit_children(node, lambda ch: _visit(ch, in_tc, enclosing, depth))
    _visit(root, False, '', 0)
    return sites

def _format_symbol_bounds_note(mod_name: str, tgt_mod: str, enclosing: str, sym_graph: SymbolDependencyGraph, bounds_map: dict[str, SymbolStratumBounds], sg: StratumGraph) -> str:
    if enclosing:
        if (b := bounds_map.get((fqn := f'{mod_name}.{enclosing}'))) is None: return ''
        if b.is_inverted: return f" Symbol `{fqn}` is proved inverted (min_legal_stratum={','.join(b.min_legal_strata) or 'none'} > max_caller_stratum={','.join(b.max_caller_strata) or 'none'}): introduce an ABC/hook seam rather than hiding the import."
        return f" Symbol `{fqn}` has feasible stratum {','.join(b.feasible_strata)}: move it there." if b.is_misplaced else ''
    src_s, tgt_s = (sg.stratum_for_module(mod_name), sg.stratum_for_module(tgt_mod))
    upper_pfx = sg.by_name[tgt_s].modules if tgt_s is not None else ()
    forbid_ext = sg.by_name[src_s].forbid_external if tgt_s is None and src_s is not None else frozenset()
    def _is_upper(m: str) -> bool: return any((m == p or m.startswith(f'{p}.') for p in upper_pfx))
    if not (bridge := sym_graph.module_bridge_summary(mod_name, is_upper_symbol=lambda s: _is_upper(s.rsplit('.', 1)[0]), is_upper_module=_is_upper, forbid_externals=forbid_ext)).bridge_symbols: return ''
    short = ', '.join((s.rsplit('.', 1)[-1] for s in bridge.bridge_symbols[:5])) + (f' (+{len(bridge.bridge_symbols) - 5})' if len(bridge.bridge_symbols) > 5 else '')
    return f' Mixed-file bridge: only {len(bridge.bridge_symbols)} of {bridge.total_symbols} symbol(s) [{short}] require this upper/external edge ({len(bridge.clean_symbols)} symbol(s) are lower-clean — split the container).' if bridge.clean_symbols else f' Bridge symbol(s): [{short}].'

class StratumBoundaryViolationDetector(IssueDetector):
    detector_id = 'stratum_boundary_violation'
    finding_spec = finding_spec_template(PatternId.STRATUM_BOUNDARY_VIOLATION, 'Import crosses declared stratum boundary', 'Declared architectural strata forbid lower-stratum modules from depending on upper-stratum modules or banned externals. Counting `if TYPE_CHECKING:` and local/lazy imports as real stratum edges closes escape hatches so moving symbols to their true stratum (or cutting an ABC/hook seam) is the cheapest path to green.', 'move the upper-bound symbol(s) to their legal stratum or introduce a minimal ABC/hook seam', 'module import violating [tool.nominal-refactor-advisor.strata] or forbidden-imports', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]: return self._scan_modules(modules, target_modules=frozenset((m.module_name for m in modules.modules)))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return [] if not (tmods := frozenset((m.module_name for m in modules if includes_path(m.path)))) else self._scan_modules(modules, target_modules=tmods)
    def _scan_modules(self, modules: ParsedModuleSet, *, target_modules: frozenset[str]) -> list[RefactorFinding]:
        if not modules.modules or (not (sg := DeclaredRoot.stratum_graph_for(modules.modules[0].path)).has_strata and not sg.forbidden_imports): return []
        raw: list[tuple[ParsedModule, str, int, str, str, str]] = []
        for mod in modules.modules:
            if mod.module_name not in target_modules or 'import' not in mod.source: continue
            with mod.transient_ast() as tree: sites = _collect_import_sites(tree, mod)
            seen: set[tuple[str, int, str]] = set()
            for tgt, ln, kind, enc in sites:
                if (reason := sg.violation_reason(mod.module_name, tgt)) is not None and (dkey := (tgt, ln, kind)) not in seen:
                    seen.add(dkey)
                    raw.append((mod, tgt, ln, kind, enc, reason))
        if not raw: return []
        sym_graph = SymbolDependencyGraph.from_parsed_modules(modules.modules)
        bounds_map = sym_graph.evaluate_strata(sg) if sg.has_strata else {}
        findings: list[RefactorFinding] = []
        for mod, tgt, ln, kind, enc, reason in raw:
            src_s, tgt_s = (sg.stratum_for_module(mod.module_name), sg.stratum_for_module(tgt))
            esc = ' (`if TYPE_CHECKING:` and local imports count as real stratum edges — hiding an upward import does not fix a stratum violation.)' if kind != 'top-level' else ''
            bnote = _format_symbol_bounds_note(mod.module_name, tgt, enc, sym_graph, bounds_map, sg)
            cmd = f' Run `nra boundary --lower {src_s} --upper {tgt_s}` for the global hoist/split/min-cut plan.' if src_s is not None and tgt_s is not None else f' Run `nra boundary --lower {src_s}` for the global hoist/split/min-cut plan.' if src_s is not None else ''
            findings.append(self.build_finding(f"`{mod.module_name}` has a {kind} import{(f' inside `{enc}`' if enc else '')} of `{tgt}`: {reason}.{esc}{bnote}{cmd}", (SourceLocation(file_path=str(mod.path), line=ln, symbol=enc or mod.module_name),)))
        return findings

__all__ = ('StratumBoundaryViolationDetector',)
