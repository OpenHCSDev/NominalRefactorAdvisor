from __future__ import annotations
from dataclasses import field
import ast
from collections.abc import Callable, Iterator, Mapping
from dataclasses import KW_ONLY, dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelDeclarationIndex
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.foreign_family import ast_within
from nominal_refactor_advisor.module_node_index import ModuleImportFromTargets, ModuleImportStatements
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily
from nominal_refactor_advisor.source_identity import ModuleNameSite
from functools import partial

def _unresolved_import_sentence(item: UnresolvedImport) -> str:
    return f'{item.file_path}:{item.lineno} importing {item.name!r} from {item.module}'

@dataclass(frozen=True)
class UnresolvedImport(ModuleNameSite):
    _: KW_ONLY
    _fn_sentence: Callable[[UnresolvedImport], str] = field(default=_unresolved_import_sentence)

    @property
    def sentence(self) -> str:
        return self._fn_sentence(self)
DeletedModuleImport = partial(UnresolvedImport, _fn_sentence=lambda self: f'{self.file_path}:{self.lineno} importing deleted module {self.module}')

@dataclass(frozen=True)
class ComposedImports:
    unresolved: tuple[UnresolvedImport, ...]

@dataclass(frozen=True)
class EveryNameImportable(ParsedModuleFact):
    names: frozenset[str]

    def binds(self, name):
        return True

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> EveryNameImportable:
        had_ast = 'module' in parsed_module.__dict__
        had_decl_index = parsed_module.existing_fact(SourceTopLevelDeclarationIndex) is not None
        names = frozenset(parsed_module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name)
        has_star = '__getattr__' in names or any((alias.name == '*' for statement in ast_within(parsed_module.module.body, ast.ImportFrom) for alias in statement.names))
        if not had_ast:
            if not had_decl_index:
                parsed_module._facts.pop(SourceTopLevelDeclarationIndex, None)
            parsed_module.release_transient_ast_caches()
        return EveryNameImportable(names) if has_star else cls(names)

def _may_import_any_target(module: ParsedModule, stems: tuple[str, ...], prefixes: tuple[str, ...]) -> bool:
    if module.existing_fact(ModuleImportFromTargets) is not None:
        return True
    source = module.source
    if any((stem in source for stem in stems)):
        return True
    mod_name = module.module_name
    return any((mod_name.startswith(prefix) for prefix in prefixes))

@dataclass(frozen=True)
class ModuleTree:
    modules: tuple[ParsedModule, ...]
    deleted_modules: frozenset[str] = frozenset()

    @cached_property
    def by_name(self) -> Mapping[str, ParsedModule]:
        return {module.module_name: module for module in self.modules}

    @cached_property
    def _surviving_package_prefixes(self) -> frozenset[str]:
        if not self.deleted_modules:
            return frozenset()
        prefixes: set[str] = set()
        for module_name in self.by_name:
            prefix, sep, _ = module_name.rpartition('.')
            while sep:
                if prefix in prefixes:
                    break
                prefixes.add(prefix)
                prefix, sep, _ = prefix.rpartition('.')
        return frozenset(prefixes)

    @cached_property
    def _dead_deleted_modules(self) -> frozenset[str]:
        return frozenset() if not self.deleted_modules else self.deleted_modules - self._surviving_package_prefixes

    def _deleted_module_ancestor(self, module_name: str) -> str | None:
        if not (dead := self._dead_deleted_modules):
            return None
        candidate = module_name
        while candidate:
            if candidate in dead:
                return candidate
            candidate, sep, _ = candidate.rpartition('.')
            if not sep:
                break
        return None

    def binds(self, module_name: str, name: str) -> bool:
        return True if f'{module_name}.{name}' in self.by_name else module_name not in self.deleted_modules if (module := self.by_name.get(module_name)) is None else module.fact(EveryNameImportable).binds(name)

    def unresolved(self, module: ParsedModule) -> Iterator[UnresolvedImport]:
        for node, target in module.fact(ModuleImportFromTargets).entries:
            yield from self._unbound(module, node, target)
        yield from self._unbound_plain_imports(module)

    def _cached_refs_may_have_unbound(self, module: ParsedModule, targets: frozenset[str]) -> bool | None:
        if (batch := module.cached_family_batch(ModuleReferenceFamily)) is None or not batch.items:
            return None
        imported = batch.items[0].imported
        if self.deleted_modules and (not self.deleted_modules.isdisjoint(imported)):
            return True
        if not (hit_prefixes := tuple((f'{target}.' for target in targets if target in imported))):
            return False
        for entry in imported:
            for prefix in hit_prefixes:
                if not (not entry.startswith(prefix) or not (name := entry[len(prefix):]) or '.' in name) and (not self.binds(prefix[:-1], name)):
                    return True
        return False

    def unresolved_reaching(self, module: ParsedModule, targets: frozenset[str], *, stems: tuple[str, ...] | None=None, prefixes: tuple[str, ...] | None=None) -> Iterator[UnresolvedImport]:
        if not targets or (module.existing_fact(ModuleImportFromTargets) is None and ((cached_may_fail := self._cached_refs_may_have_unbound(module, targets)) is False or (cached_may_fail is None and (not _may_import_any_target(module, tuple(dict.fromkeys((target.rsplit('.', 1)[-1] for target in targets))) if stems is None else stems, tuple((f'{target}.' for target in targets)) if prefixes is None else prefixes))))):
            return
        for node, target in module.fact(ModuleImportFromTargets).entries:
            if target in targets:
                yield from self._unbound(module, node, target)
        yield from self._unbound_plain_imports(module)

    def unresolved_for(self, module: ParsedModule, touched_file_paths: frozenset[str], touched_modules: frozenset[str], *, stems: tuple[str, ...] | None=None, prefixes: tuple[str, ...] | None=None) -> Iterator[UnresolvedImport]:
        if module.file_path in touched_file_paths:
            yield from self.unresolved(module)
        else:
            yield from self.unresolved_reaching(module, touched_modules, stems=stems, prefixes=prefixes)

    def _unbound(self, module: ParsedModule, node: ast.ImportFrom, target: str) -> Iterator[UnresolvedImport]:
        if target in self.deleted_modules:
            for alias in node.names:
                if alias.name == '*':
                    yield DeletedModuleImport(target, '*', module.file_path, node.lineno)
                elif not self.binds(target, alias.name):
                    yield UnresolvedImport(target, alias.name, module.file_path, node.lineno)
            return
        for alias in node.names:
            if alias.name != '*' and (not self.binds(target, alias.name)):
                yield UnresolvedImport(target, alias.name, module.file_path, node.lineno)

    def _unbound_plain_imports(self, module: ParsedModule) -> Iterator[UnresolvedImport]:
        if not self._dead_deleted_modules:
            return
        for node in ast_within(module.fact(ModuleImportStatements).imports, ast.Import):
            for alias in node.names:
                if (deleted := self._deleted_module_ancestor(alias.name)) is not None:
                    yield DeletedModuleImport(deleted, '', module.file_path, node.lineno)

def composed_import_report(before: tuple[ParsedModule, ...], after: tuple[ParsedModule, ...], touched_file_paths: frozenset[str], recipe_ids: tuple[str, ...]) -> CodemodOperationPreflightReport | None:
    if (untouched_after := tuple((module for module in after if module.file_path not in touched_file_paths))):
        CollectedFamilyCacheContext.preload_family_batches(untouched_after, ModuleReferenceFamily)
    deleted_modules = frozenset((module.module_name for module in before)).difference((module.module_name for module in after))
    after_tree = ModuleTree(after, deleted_modules=deleted_modules)
    deleted_parents = frozenset((parent for deleted in deleted_modules for parent, sep, _ in (deleted.rpartition('.'),) if sep))
    touched = frozenset((*(module.module_name for module in (*before, *after) if module.file_path in touched_file_paths), *deleted_modules, *deleted_parents))
    stems = tuple(dict.fromkeys((target.rsplit('.', 1)[-1] for target in touched)))
    prefixes = tuple((f'{target}.' for target in touched))
    if not (after_unresolved := tuple((found for module in after for found in after_tree.unresolved_for(module, touched_file_paths, touched, stems=stems, prefixes=prefixes)))):
        return None
    before_tree = ModuleTree(before)
    suspect_paths = frozenset((found.file_path for found in after_unresolved))
    broken_before = {(found.file_path, found.module, found.name) for module in before if module.file_path in suspect_paths for found in before_tree.unresolved_for(module, touched_file_paths, touched, stems=stems, prefixes=prefixes)}
    return None if not (unresolved := tuple((found for found in after_unresolved if (found.file_path, found.module, found.name) not in broken_before))) else CodemodOperationPreflightReport(operation='composed_imports', status=CodemodPreflightStatus.FAILED, message=f"applying {', '.join(recipe_ids)} together leaves " + '; '.join((found.sentence for found in unresolved)) + ': once every edit is applied, that module no longer binds the name. Drop one of the recipes that disagree, or apply them in separate runs', detail=ComposedImports(unresolved), needs=(NeededInput.SOURCE_CHANGE,))
