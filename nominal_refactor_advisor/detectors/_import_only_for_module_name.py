from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import sys
from collections.abc import Iterator, Mapping, Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.detectors._base import FocusedCompactScopeContext
from nominal_refactor_advisor.detectors._relocation_escapes import FileScopedEscapeDetector
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, ScanSiteFamily
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression
ModuleNameCandidateSite = declare_record('ModuleNameCandidateSite', [('target_module', 'str'), ('is_direct_import', 'bool')], _bases=(RestatingSite,))

def _scan_top_level_imports_and_exports(body: Sequence[ast.stmt]) -> tuple[dict[str, tuple[ast.stmt, str, bool]], set[str], frozenset[str], set[str]]:
    bindings: dict[str, tuple[ast.stmt, str, bool]] = {}
    duplicate_bounds: set[str] = set()
    exported: set[str] = set()
    from_imported_modules: set[str] = set()
    def _record(bound: str, stmt: ast.stmt, target: str, is_direct: bool) -> None:
        if bound in bindings: duplicate_bounds.add(bound)
        else: bindings[bound] = (stmt, target, is_direct)
    def _collect_all(val: ast.expr) -> None:
        for n in ast.walk(val):
            if isinstance(n, ast.Constant) and (text := CompactValueExpression.project(n).constant_string) is not None: exported.add(text)
    for stmt in body:
        match stmt:
            case ast.Import(names=aliases):
                for alias in aliases:
                    if (top := alias.name.split('.', 1)[0]) not in sys.stdlib_module_names: _record(alias.asname or top, stmt, alias.name, True)
            case ast.ImportFrom(module=mod, level=0, names=aliases) if mod and mod.split('.', 1)[0] not in sys.stdlib_module_names:
                from_imported_modules.add(mod)
                for alias in aliases:
                    if alias.name != '*': _record(alias.asname or alias.name, stmt, f'{mod}.{alias.name}', False)
            case ast.Assign(targets=targets, value=val) if any((ExpressionReference.decoded(t).identifier == '__all__' for t in targets)):
                _collect_all(val)
            case ast.AnnAssign(target=target, value=val) if val is not None and ExpressionReference.decoded(target).identifier == '__all__':
                _collect_all(val)
    return (bindings, duplicate_bounds, frozenset(exported), from_imported_modules)
_USAGE_LEAF_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset((ast.Constant, ast.Load, ast.Store, ast.Del, ast.Import, ast.ImportFrom, ast.alias, ast.Pass, ast.Break, ast.Continue, ast.Global, ast.Nonlocal))

def _is_name_only_binding(bound: str, candidates: dict[str, tuple[ast.stmt, str, bool]], read_chains: Sequence[tuple[str, ...]]) -> bool: return bound in candidates and bool(read_chains) and all((chain and chain[-1] == '__name__' for chain in read_chains))

class ImportOnlyForModuleNameSiteFamily(ScanSiteFamily[ModuleNameCandidateSite, str]):
    item_type = ScanModule
    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> str: return parsed_module.module_name
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ModuleNameCandidateSite]:
        if '__name__' not in parsed_module.source: return
        bindings, duplicate_bounds, exported, from_imported_modules = _scan_top_level_imports_and_exports(parsed_module.module.body)
        if not (candidates := {bound: info for bound, info in bindings.items() if bound not in duplicate_bounds and bound not in exported}): return
        _candidates = frozenset(candidates)
        _uses: dict[str, list[tuple[str, ...]]] = {name: [] for name in _candidates}
        _rebound: set[str] = set()
        skip_types = _USAGE_LEAF_SKIP_TYPES
        iter_children = ast.iter_child_nodes
        stack: list[ast.AST] = list(parsed_module.module.body)
        while stack:
            if (node_type := type((node := stack.pop()))) in skip_types: continue
            if node_type is ast.Attribute:
                assert isinstance(node, ast.Attribute)
                attrs: list[str] = [node.attr]
                current: ast.expr = node.value
                while type(current) is ast.Attribute:
                    attrs.append(current.attr)
                    current = current.value
                if type(current) is ast.Name and current.id in _candidates:
                    if isinstance(current.ctx, ast.Load): _uses[current.id].append(tuple(reversed(attrs)))
                    else: _rebound.add(current.id)
                    continue
                if type(current) not in skip_types: stack.append(current)
                continue
            if node_type is ast.Name:
                assert isinstance(node, ast.Name)
                if node.id in _candidates:
                    if isinstance(node.ctx, ast.Load): _uses[node.id].append(())
                    else: _rebound.add(node.id)
                continue
            stack.extend(iter_children(node))
        uses, rebound = (_uses, _rebound)
        eagerly_loaded_modules = set(from_imported_modules)
        for bound, (_stmt, target_module, is_direct) in bindings.items():
            if is_direct and (not _is_name_only_binding(bound, candidates, (read_chains := uses.get(bound, ())))): eagerly_loaded_modules.add(target_module)
        for bound, (stmt, target_module, is_direct_import) in candidates.items():
            if not (bound in rebound or not (read_chains := uses[bound]) or any((loaded == target_module or loaded.startswith(f'{target_module}.') for loaded in eagerly_loaded_modules))) and all((chain and chain[-1] == '__name__' for chain in read_chains)):
                yield ModuleNameCandidateSite(file_path=parsed_module.file_path, lineno=stmt.lineno, symbol=bound, group=target_module, detail=(bound, target_module), target_module=target_module, is_direct_import=is_direct_import)

class ImportOnlyForModuleNameDetector(FileScopedEscapeDetector[ModuleNameCandidateSite, str, frozenset[str]]):
    supports_focused_report_scope = True
    module_projection_family = ImportOnlyForModuleNameSiteFamily
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((site for item in scope_context.target_items_by_family.get(ImportOnlyForModuleNameSiteFamily, ()) if isinstance(item, ScanModule) for site in item.sites if isinstance(site, ModuleNameCandidateSite)))):
            return {}
        req_mods = set(scope_context.target_module_names)
        sources_by_mod = scope_context.sources_by_mod
        req_mods.update((site.target_module for site in target_sites if not site.is_direct_import and site.target_module in sources_by_mod))
        return {ImportOnlyForModuleNameSiteFamily: frozenset(req_mods)}
    def joined(self, modules: Sequence[ScanModule[ModuleNameCandidateSite, str]]) -> frozenset[str]: return frozenset((module.facts for module in modules))
    restated = RestatedFact(fact='The module imports a non-stdlib module at runtime solely to read its `.__name__`, executing that module and pulling its transitive dependencies into import time just to obtain a dotted module name string.', owner='A module path passed to a subprocess or CLI (`python -m ...`) is owned by a lightweight spec/path helper (`importlib.util.find_spec` or verified package-relative path) rather than eagerly executing the target module.', factoring='Delete the eager import and derive the verified module name without importing its runtime dependencies (for example via a verified sibling-path helper or `importlib.util.find_spec`).')
    finding_spec = restated.spec(PatternId.IMPORT_ONLY_FOR_MODULE_NAME, 'Module imported solely to read `.__name__`', 'verified module-path resolution without eager runtime import', 'a top-level non-stdlib `import` (or `from pkg import submod` naming a scanned module) whose only runtime reads anywhere in the module end in `.__name__`', (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    def restates(self, site: ModuleNameCandidateSite, context: frozenset[str]) -> bool: return site.is_direct_import or site.target_module in context
    def describe(self, sites: Sequence[ModuleNameCandidateSite], context: frozenset[str]) -> str: return f"{len(sites)} non-stdlib module import(s) are read solely for `.__name__`: {_listed((f'`{site.symbol}` -> `{site.target_module}`' for site in sites))}."
__all__ = ('ImportOnlyForModuleNameDetector', 'ImportOnlyForModuleNameSiteFamily', 'ModuleNameCandidateSite')
