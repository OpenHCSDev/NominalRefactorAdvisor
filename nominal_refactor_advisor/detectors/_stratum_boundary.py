from __future__ import annotations
import ast
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import import_modules
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import CapabilityTag, ObservationTag, RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.semantic_match import as_ast
from nominal_refactor_advisor.stratum_contract import StratumDeclaration, StratumGraph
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

def _build_import_alias_targets(root: ast.AST) -> dict[str, str]:
    alias_targets: dict[str, str] = {}
    for node in ast.walk(root):
        if (imp := as_ast(node, ast.Import)):
            for alias in imp.names:
                alias_targets[alias.asname or alias.name] = alias.name
        elif (imp_f := as_ast(node, ast.ImportFrom)):
            if imp_f.module:
                for alias in imp_f.names:
                    if alias.name != '*':
                        alias_targets[alias.asname or alias.name] = f'{imp_f.module}.{alias.name}'
    return alias_targets

def _candidate_call_spellings(call_n: ast.Call, alias_targets: dict[str, str]) -> list[str]:
    parts = ExpressionReference.decoded(call_n.func).attribute_chain or ()
    if not parts:
        return []
    candidates: list[str] = ['.'.join(parts)]
    if len(parts) >= 2:
        candidates.append(f'{parts[-2]}.{parts[-1]}')
    aliased = alias_targets.get(parts[0], '')
    if aliased:
        resolved_full = '.'.join((aliased, *parts[1:]))
        candidates.append(resolved_full)
        res_parts = resolved_full.split('.')
        if len(res_parts) >= 2:
            candidates.append(f'{res_parts[-2]}.{res_parts[-1]}')
    return candidates

def _has_none_identity_compare(cmp_node: ast.Compare) -> bool:
    operands = (cmp_node.left, *cmp_node.comparators)
    for idx, op in enumerate(cmp_node.ops):
        is_id_op = bool(as_ast(op, ast.Is) or as_ast(op, ast.IsNot))
        if is_id_op:
            if ast.unparse(operands[idx]).strip() == 'None' or ast.unparse(operands[idx + 1]).strip() == 'None':
                return True
    return False

def _collect_stratum_ast_seals(
    root: ast.AST,
    decl: StratumDeclaration,
) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    forbid_calls = decl.forbid_calls
    forbid_syntax = decl.forbid_syntax
    alias_targets = _build_import_alias_targets(root) if forbid_calls else {}
    call_hits: list[tuple[str, int, str]] = []
    syntax_hits: list[tuple[str, int, str]] = []
    seen_calls: set[tuple[str, int]] = set()
    seen_syntax: set[tuple[str, int]] = set()
    ban_star = 'star-import' in forbid_syntax
    ban_is_none = 'is-none' in forbid_syntax
    ban_match = 'match' in forbid_syntax

    def _walk(node: ast.AST, enclosing: str) -> None:
        next_enc = enclosing
        if (cls_n := as_ast(node, ast.ClassDef)):
            next_enc = enclosing or cls_n.name
        elif (fn_n := (as_ast(node, ast.FunctionDef) or as_ast(node, ast.AsyncFunctionDef))):
            next_enc = enclosing or fn_n.name
        if forbid_calls and (call_n := as_ast(node, ast.Call)):
            matched = next((c for c in _candidate_call_spellings(call_n, alias_targets) if c in forbid_calls), '')
            if matched and (matched, call_n.lineno) not in seen_calls:
                seen_calls.add((matched, call_n.lineno))
                call_hits.append((matched, call_n.lineno, enclosing))
        if ban_star and (imp_f := as_ast(node, ast.ImportFrom)):
            if any(a.name == '*' for a in imp_f.names) and ('star-import', imp_f.lineno) not in seen_syntax:
                seen_syntax.add(('star-import', imp_f.lineno))
                syntax_hits.append(('star-import', imp_f.lineno, enclosing))
        if ban_is_none and (cmp_n := as_ast(node, ast.Compare)):
            if _has_none_identity_compare(cmp_n) and ('is-none', cmp_n.lineno) not in seen_syntax:
                seen_syntax.add(('is-none', cmp_n.lineno))
                syntax_hits.append(('is-none', cmp_n.lineno, enclosing))
        if ban_match and (m_n := as_ast(node, ast.Match)):
            if ('match', m_n.lineno) not in seen_syntax:
                seen_syntax.add(('match', m_n.lineno))
                syntax_hits.append(('match', m_n.lineno, enclosing))
        visit_children(node, lambda ch: _walk(ch, next_enc))

    _walk(root, '')
    return (call_hits, syntax_hits)

def _violates_zero_byte_init(decl: StratumDeclaration | None, mod: ParsedModule) -> bool:
    if not decl or not decl.zero_byte_init:
        return False
    return mod.path.name == '__init__.py' and bool(mod.source.strip())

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
    finding_spec = finding_spec_template(PatternId.STRATUM_BOUNDARY_VIOLATION, 'Import or seal violates declared stratum boundary', 'Declared architectural strata forbid lower-stratum modules from depending on upper-stratum modules, banned externals, non-empty `__init__.py` barrel sentinels (`zero-byte-init`), forbidden reflection/deserialization calls (`forbid-calls`), or banned dispatch syntax (`forbid-syntax`). Counting `if TYPE_CHECKING:` and local/lazy imports as real stratum edges closes escape hatches so moving symbols to their true stratum (or cutting an ABC/hook seam) is the cheapest path to green.', 'move the upper-bound symbol(s) to their legal stratum, empty package `__init__.py` sentinels, or remove forbidden calls/syntax', 'module violating [tool.nominal-refactor-advisor.strata] or forbidden-imports', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]: return self._scan_modules(modules, target_modules=frozenset((m.module_name for m in modules.modules)))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return [] if not (tmods := frozenset((m.module_name for m in modules if includes_path(m.path)))) else self._scan_modules(modules, target_modules=tmods)
    def _scan_modules(self, modules: ParsedModuleSet, *, target_modules: frozenset[str]) -> list[RefactorFinding]:
        if not modules.modules or (not (sg := DeclaredRoot.stratum_graph_for(modules.modules[0].path)).has_strata and not sg.forbidden_imports): return []
        raw: list[tuple[ParsedModule, str, int, str, str, str]] = []
        seal_findings: list[RefactorFinding] = []
        for mod in modules.modules:
            if mod.module_name not in target_modules: continue
            src_stratum = sg.stratum_for_module(mod.module_name) or ''
            src_decl = sg.by_name.get(src_stratum)
            if _violates_zero_byte_init(src_decl, mod):
                seal_findings.append(self.build_finding(f"`{mod.module_name}` (`__init__.py`) is non-empty, violating stratum `{src_stratum}` `zero-byte-init = true` (package sentinels must remain 0-statement empty files with zero barrel re-exports).", (SourceLocation(file_path=str(mod.path), line=1, symbol=mod.module_name),)))
            needs_ast_seals = bool(src_decl and (src_decl.forbid_calls or src_decl.forbid_syntax))
            has_imports = 'import' in mod.source
            if not has_imports and not needs_ast_seals: continue
            with mod.transient_ast() as tree:
                sites = _collect_import_sites(tree, mod) if has_imports else []
                call_hits, syntax_hits = _collect_stratum_ast_seals(tree, src_decl) if src_decl and needs_ast_seals else ([], [])
            seen: set[tuple[str, int, str]] = set()
            for tgt, ln, kind, enc in sites:
                if (reason := sg.violation_reason(mod.module_name, tgt)) is not None and (dkey := (tgt, ln, kind)) not in seen:
                    seen.add(dkey)
                    raw.append((mod, tgt, ln, kind, enc, reason))
            for banned_call, ln, enc in call_hits:
                seal_findings.append(self.build_finding(f"`{mod.module_name}` calls `{banned_call}(...)`{(f' inside `{enc}`' if enc else '')}: stratum `{src_stratum}` forbids `{banned_call}` via `forbid-calls`.", (SourceLocation(file_path=str(mod.path), line=ln, symbol=enc or mod.module_name),)))
            for banned_syn, ln, enc in syntax_hits:
                seal_findings.append(self.build_finding(f"`{mod.module_name}` uses forbidden construct `{banned_syn}`{(f' inside `{enc}`' if enc else '')}: stratum `{src_stratum}` forbids `{banned_syn}` via `forbid-syntax`.", (SourceLocation(file_path=str(mod.path), line=ln, symbol=enc or mod.module_name),)))
        if not raw: return seal_findings
        sym_graph = SymbolDependencyGraph.from_parsed_modules(modules.modules)
        bounds_map = sym_graph.evaluate_strata(sg) if sg.has_strata else {}
        findings: list[RefactorFinding] = list(seal_findings)
        for mod, tgt, ln, kind, enc, reason in raw:
            src_s, tgt_s = (sg.stratum_for_module(mod.module_name), sg.stratum_for_module(tgt))
            esc = ' (`if TYPE_CHECKING:` and local imports count as real stratum edges — hiding an upward import does not fix a stratum violation.)' if kind != 'top-level' else ''
            bnote = _format_symbol_bounds_note(mod.module_name, tgt, enc, sym_graph, bounds_map, sg)
            cmd = f' Run `nra boundary --lower {src_s} --upper {tgt_s}` for the global hoist/split/min-cut plan.' if src_s is not None and tgt_s is not None else f' Run `nra boundary --lower {src_s}` for the global hoist/split/min-cut plan.' if src_s is not None else ''
            findings.append(self.build_finding(f"`{mod.module_name}` has a {kind} import{(f' inside `{enc}`' if enc else '')} of `{tgt}`: {reason}.{esc}{bnote}{cmd}", (SourceLocation(file_path=str(mod.path), line=ln, symbol=enc or mod.module_name),)))
        return findings

__all__ = ('StratumBoundaryViolationDetector',)
