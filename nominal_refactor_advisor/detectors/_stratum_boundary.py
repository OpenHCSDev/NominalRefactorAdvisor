from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import import_modules
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import CapabilityTag, ObservationTag, RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph, SymbolStratumBounds
from nominal_refactor_advisor.ast_projection import visit_children
_StratumImportSite = declare_record('_StratumImportSite', [('target_module', 'str'), ('lineno', 'int'), ('import_kind', 'str'), ('enclosing_symbol', 'str')])

def _type_checking_test_probe(node: ast.AST):
    match node:
        case ast.Name(): return True if node.id == 'TYPE_CHECKING' else False
        case ast.Attribute(): return True if node.attr == 'TYPE_CHECKING' else False
        case _: return False

def _all_import_sites_collector(_root, module: ParsedModule):
    _s__identity = module.module_path_identity
    _s_sites = []
    _s__in_type_checking = False
    _s__enclosing_symbol = ''
    _s__depth = 0
    def _h__current_kind():
        nonlocal _s__depth, _s__enclosing_symbol, _s__in_type_checking
        return 'TYPE_CHECKING' if _s__in_type_checking else 'local' if _s__depth > 0 else 'top-level'
    def _visit(_node):
        nonlocal _s__depth, _s__enclosing_symbol, _s__in_type_checking
        match _node:
            case ast.If() as node:
                if _type_checking_test_probe(node.test):
                    prev = _s__in_type_checking
                    _s__in_type_checking = True
                    for stmt in node.body: _visit(stmt)
                    _s__in_type_checking = prev
                    for stmt in node.orelse: _visit(stmt)
                    return
                visit_children(node, _visit)
            case ast.ClassDef() as node:
                if not (prev_sym := _s__enclosing_symbol): _s__enclosing_symbol = node.name
                _s__depth += 1
                visit_children(node, _visit)
                _s__depth -= 1
                _s__enclosing_symbol = prev_sym
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node:
                if not (prev_sym := _s__enclosing_symbol): _s__enclosing_symbol = node.name
                _s__depth += 1
                visit_children(node, _visit)
                _s__depth -= 1
                _s__enclosing_symbol = prev_sym
            case ast.Import() as node:
                kind = _h__current_kind()
                _s_sites.extend((_StratumImportSite(target_module=alias.name, lineno=node.lineno, import_kind=kind, enclosing_symbol=_s__enclosing_symbol) for alias in node.names))
            case ast.ImportFrom() as node:
                mods = import_modules(node)
                if not (resolved := _s__identity.resolve_import_from_module(imported_module=mods[0] if mods else None, level=node.level)): return
                _s_sites.append(_StratumImportSite(target_module=resolved, lineno=node.lineno, import_kind=_h__current_kind(), enclosing_symbol=_s__enclosing_symbol))
            case _: visit_children(_node, _visit)
    _visit(_root)
    return _s_sites

def _format_symbol_bounds_note(module_name: str, site: _StratumImportSite, sym_graph: SymbolDependencyGraph, bounds_map: dict[str, SymbolStratumBounds], stratum_graph: StratumGraph) -> str:
    notes: list[str] = []
    if site.enclosing_symbol:
        if (b := bounds_map.get((fqn := f'{module_name}.{site.enclosing_symbol}'))) is not None and b.is_inverted:
            notes.append(f"Symbol `{fqn}` is proved inverted (min_legal_stratum={','.join(b.min_legal_strata) or 'none'} > max_caller_stratum={','.join(b.max_caller_strata) or 'none'}): introduce an ABC/hook seam rather than hiding the import.")
        elif b is not None and b.is_misplaced: notes.append(f"Symbol `{fqn}` has feasible stratum {','.join(b.feasible_strata)}: move it there.")
    else:
        src_stratum_name = stratum_graph.stratum_for_module(module_name)
        tgt_stratum_name = stratum_graph.stratum_for_module(site.target_module)
        upper_prefixes: tuple[str, ...] = ()
        forbid_ext: frozenset[str] = frozenset()
        if tgt_stratum_name is not None: upper_prefixes = stratum_graph.by_name[tgt_stratum_name].modules
        elif src_stratum_name is not None: forbid_ext = stratum_graph.by_name[src_stratum_name].forbid_external
        def _matches_upper(mod: str) -> bool: return any((mod == p or mod.startswith(f'{p}.') for p in upper_prefixes))
        if (bridge := sym_graph.module_bridge_summary(module_name, is_upper_symbol=lambda sym: _matches_upper(sym.rsplit('.', 1)[0]), is_upper_module=_matches_upper, forbid_externals=forbid_ext)).bridge_symbols:
            short_bridges = ', '.join((s.rsplit('.', 1)[-1] for s in bridge.bridge_symbols[:5]))
            if len(bridge.bridge_symbols) > 5: short_bridges += f' (+{len(bridge.bridge_symbols) - 5})'
            if bridge.clean_symbols:
                notes.append(f'Mixed-file bridge: only {len(bridge.bridge_symbols)} of {bridge.total_symbols} symbol(s) [{short_bridges}] require this upper/external edge ({len(bridge.clean_symbols)} symbol(s) are lower-clean — split the container).')
            else: notes.append(f'Bridge symbol(s): [{short_bridges}].')
    return ' ' + ' '.join(notes) if notes else ''

class StratumBoundaryViolationDetector(IssueDetector):
    detector_id = 'stratum_boundary_violation'
    finding_spec = finding_spec_template(PatternId.STRATUM_BOUNDARY_VIOLATION, 'Import crosses declared stratum boundary', 'Declared architectural strata forbid lower-stratum modules from depending on upper-stratum modules or banned externals. Counting `if TYPE_CHECKING:` and local/lazy imports as real stratum edges closes escape hatches so moving symbols to their true stratum (or cutting an ABC/hook seam) is the cheapest path to green.', 'move the upper-bound symbol(s) to their legal stratum or introduce a minimal ABC/hook seam', 'module import violating [tool.nominal-refactor-advisor.strata] or forbidden-imports', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]: return self._scan_modules(modules, target_modules=frozenset((m.module_name for m in modules.modules)))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return [] if not (target_modules := frozenset((module.module_name for module in modules if includes_path(module.path)))) else self._scan_modules(modules, target_modules=target_modules)
    def _scan_modules(self, modules: ParsedModuleSet, *, target_modules: frozenset[str]) -> list[RefactorFinding]:
        if not modules.modules or (not (stratum_graph := DeclaredRoot.stratum_graph_for(modules.modules[0].path)).has_strata and (not stratum_graph.forbidden_imports)): return []
        raw_violations: list[tuple[ParsedModule, _StratumImportSite, str]] = []
        for mod in modules.modules:
            if mod.module_name not in target_modules or 'import' not in mod.source: continue
            with mod.transient_ast() as tree: _collector_sites = _all_import_sites_collector(tree, mod)
            seen_keys: set[tuple[str, int, str]] = set()
            for site in _collector_sites:
                if (reason := stratum_graph.violation_reason(mod.module_name, site.target_module)) is None or (dedup := (site.target_module, site.lineno, site.import_kind)) in seen_keys: continue
                seen_keys.add(dedup)
                raw_violations.append((mod, site, reason))
        if not raw_violations: return []
        sym_graph = SymbolDependencyGraph.from_parsed_modules(modules.modules)
        bounds_map: dict[str, SymbolStratumBounds] = sym_graph.evaluate_strata(stratum_graph) if stratum_graph.has_strata else {}
        findings: list[RefactorFinding] = []
        for mod, site, reason in raw_violations:
            src_stratum = stratum_graph.stratum_for_module(mod.module_name)
            tgt_stratum = stratum_graph.stratum_for_module(site.target_module)
            escape_note = ' (`if TYPE_CHECKING:` and local imports count as real stratum edges — hiding an upward import does not fix a stratum violation.)' if site.import_kind != 'top-level' else ''
            bounds_note = _format_symbol_bounds_note(mod.module_name, site, sym_graph, bounds_map, stratum_graph)
            cmd_note = ''
            if src_stratum is not None and tgt_stratum is not None: cmd_note = f' Run `nra boundary --lower {src_stratum} --upper {tgt_stratum}` for the global hoist/split/min-cut plan.'
            elif src_stratum is not None: cmd_note = f' Run `nra boundary --lower {src_stratum}` for the global hoist/split/min-cut plan.'
            findings.append(self.build_finding(f"`{mod.module_name}` has a {(f'{site.import_kind} import inside `{site.enclosing_symbol}`' if site.enclosing_symbol else f'{site.import_kind} import')} of `{site.target_module}`: {reason}.{escape_note}{bounds_note}{cmd_note}", (SourceLocation(file_path=str(mod.path), line=site.lineno, symbol=site.enclosing_symbol or mod.module_name),)))
        return findings
__all__ = ('StratumBoundaryViolationDetector',)
