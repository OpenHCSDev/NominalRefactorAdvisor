"""Whether a batch's edits, applied together, still import what they name.

Each recipe proves its edits against its own tree. Two recipes can each be sound and
their union not: one adds `from pkg.family import UnknownKind` while another deletes
`UnknownKind`. Before a batch is written, every `from M import N` in a file the batch
touched, or reaching a module it touched, must find `N` bound by `M` in the combined
tree. An import that already failed before the batch is the program's, not the batch's.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleFact,
)
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelDeclarationIndex
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.foreign_family import ImportFromStatement, ImportStatement
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.module_node_index import (
    ModuleImportFromTargets,
    ModuleImportStatements,
)
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily
from nominal_refactor_advisor.source_identity import ModuleNameSite


@dataclass(frozen=True)
class UnresolvedImport(ModuleNameSite, DataclassJsonReport):
    """One `from module import name` the combined tree no longer satisfies."""

    @property
    def sentence(self) -> str:
        return f"{self.file_path}:{self.lineno} importing {self.name!r} from {self.module}"


@dataclass(frozen=True)
class DeletedModuleImport(UnresolvedImport):
    """An import reaching a module deleted by this batch."""

    @property
    def sentence(self) -> str:
        return f"{self.file_path}:{self.lineno} importing deleted module {self.module}"


ComposedImports = declare_record('ComposedImports', [('unresolved', 'tuple[UnresolvedImport, ...]')], _bases=(DataclassJsonReport,))


@dataclass(frozen=True)
class ModuleImportableNames(ParsedModuleFact):
    """Which names `from <this module> import name` finds, decided once per parse:
    its top-level bindings."""

    names: frozenset[str]

    def binds(self, name: str) -> bool:
        return name in self.names

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> ModuleImportableNames:
        had_ast = "module" in parsed_module.__dict__
        had_decl_index = (
            parsed_module.existing_fact(SourceTopLevelDeclarationIndex) is not None
        )
        names = frozenset(
            parsed_module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name
        )
        has_star = "__getattr__" in names or any(
            alias.name == "*"
            for statement in ImportFromStatement.within(parsed_module.module.body)
            for alias in statement.names
        )
        if not had_ast:
            if not had_decl_index:
                parsed_module._facts.pop(SourceTopLevelDeclarationIndex, None)
            parsed_module.release_transient_ast_caches()
        if has_star:
            return EveryNameImportable(names)
        return cls(names)


@dataclass(frozen=True)
class EveryNameImportable(ModuleImportableNames):
    """A module with `__getattr__` or a star import: no name is provably missing."""

    def binds(self, name: str) -> bool:
        return True


def _may_import_any_target(
    module: ParsedModule,
    stems: tuple[str, ...],
    prefixes: tuple[str, ...],
) -> bool:
    """True when `module` may contain a `from ... import` targeting any module in `targets`.

    Sound necessary condition:
    - Any absolute (`from a.b.c import ...`) or named relative (`from ..c import ...`)
      import spells the target's leaf stem in `module.source`.
    - Any bare relative (`from . import ...` / `from .. import ...`) import resolves to a
      strict ancestor package prefix of `module.module_name`.
    """
    if module.existing_fact(ModuleImportFromTargets) is not None:
        return True
    source = module.source
    if any(stem in source for stem in stems):
        return True
    mod_name = module.module_name
    return any(mod_name.startswith(prefix) for prefix in prefixes)


@dataclass(frozen=True)
class ModuleTree:
    """One state's modules, by import name."""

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
            prefix, sep, _ = module_name.rpartition(".")
            while sep:
                if prefix in prefixes:
                    break
                prefixes.add(prefix)
                prefix, sep, _ = prefix.rpartition(".")
        return frozenset(prefixes)

    @cached_property
    def _dead_deleted_modules(self) -> frozenset[str]:
        if not self.deleted_modules:
            return frozenset()
        return self.deleted_modules - self._surviving_package_prefixes

    def _deleted_module_ancestor(self, module_name: str) -> str | None:
        dead = self._dead_deleted_modules
        if not dead:
            return None
        candidate = module_name
        while candidate:
            if candidate in dead:
                return candidate
            candidate, sep, _ = candidate.rpartition(".")
            if not sep:
                break
        return None

    def binds(self, module_name: str, name: str) -> bool:
        """Whether importing `name` from `module_name` succeeds in this tree. A module
        outside the tree (and not deleted by this batch) is not this tree's to answer."""

        if f"{module_name}.{name}" in self.by_name:
            return True
        module = self.by_name.get(module_name)
        if module is None:
            return module_name not in self.deleted_modules
        return module.fact(ModuleImportableNames).binds(name)

    def unresolved(self, module: ParsedModule) -> Iterator[UnresolvedImport]:
        """Every import of `module` this tree leaves unbound."""

        for node, target in module.fact(ModuleImportFromTargets).entries:
            yield from self._unbound(module, node, target)
        yield from self._unbound_plain_imports(module)

    def _cached_refs_may_have_unbound(
        self,
        module: ParsedModule,
        targets: frozenset[str],
    ) -> bool | None:
        """Fast AST-free check via cached `ModuleReferenceFamily`; returns None if uncached."""
        batch = module.cached_family_batch(ModuleReferenceFamily)
        if batch is None or not batch.items:
            return None
        imported = batch.items[0].imported
        if self.deleted_modules and not self.deleted_modules.isdisjoint(imported):
            return True
        hit_prefixes = tuple(f"{target}." for target in targets if target in imported)
        if not hit_prefixes:
            return False
        for entry in imported:
            for prefix in hit_prefixes:
                if not entry.startswith(prefix):
                    continue
                name = entry[len(prefix) :]
                if not name or "." in name:
                    continue
                if not self.binds(prefix[:-1], name):
                    return True
        return False

    def unresolved_reaching(
        self,
        module: ParsedModule,
        targets: frozenset[str],
        *,
        stems: tuple[str, ...] | None = None,
        prefixes: tuple[str, ...] | None = None,
    ) -> Iterator[UnresolvedImport]:
        """The imports of `module` naming one of `targets` that this tree leaves unbound."""

        if not targets:
            return
        if module.existing_fact(ModuleImportFromTargets) is None:
            cached_may_fail = self._cached_refs_may_have_unbound(module, targets)
            if cached_may_fail is False:
                return
            if cached_may_fail is None:
                resolved_stems = (
                    tuple(dict.fromkeys(target.rsplit(".", 1)[-1] for target in targets))
                    if stems is None
                    else stems
                )
                resolved_prefixes = (
                    tuple(f"{target}." for target in targets)
                    if prefixes is None
                    else prefixes
                )
                if not _may_import_any_target(module, resolved_stems, resolved_prefixes):
                    return
        for node, target in module.fact(ModuleImportFromTargets).entries:
            if target in targets:
                yield from self._unbound(module, node, target)
        yield from self._unbound_plain_imports(module)

    def unresolved_for(
        self,
        module: ParsedModule,
        touched_file_paths: frozenset[str],
        touched_modules: frozenset[str],
        *,
        stems: tuple[str, ...] | None = None,
        prefixes: tuple[str, ...] | None = None,
    ) -> Iterator[UnresolvedImport]:
        """The imports of `module` that a batch touching `touched_file_paths` /
        `touched_modules` must check."""

        if module.file_path in touched_file_paths:
            yield from self.unresolved(module)
        else:
            yield from self.unresolved_reaching(
                module,
                touched_modules,
                stems=stems,
                prefixes=prefixes,
            )

    def _unbound(
        self, module: ParsedModule, node: ast.ImportFrom, target: str
    ) -> Iterator[UnresolvedImport]:
        if target in self.deleted_modules:
            for alias in node.names:
                if alias.name == "*":
                    yield DeletedModuleImport(target, "*", module.file_path, node.lineno)
                elif not self.binds(target, alias.name):
                    yield UnresolvedImport(target, alias.name, module.file_path, node.lineno)
            return
        for alias in node.names:
            if alias.name != "*" and not self.binds(target, alias.name):
                yield UnresolvedImport(target, alias.name, module.file_path, node.lineno)

    def _unbound_plain_imports(self, module: ParsedModule) -> Iterator[UnresolvedImport]:
        if not self._dead_deleted_modules:
            return
        for node in ImportStatement.within(module.fact(ModuleImportStatements).imports):
            for alias in node.names:
                deleted = self._deleted_module_ancestor(alias.name)
                if deleted is not None:
                    yield DeletedModuleImport(deleted, "", module.file_path, node.lineno)


def composed_import_report(
    before: tuple[ParsedModule, ...],
    after: tuple[ParsedModule, ...],
    touched_file_paths: frozenset[str],
    recipe_ids: tuple[str, ...],
) -> CodemodOperationPreflightReport | None:
    """A failed report naming every import the batch breaks, or None when it breaks none."""

    untouched_after = tuple(
        module for module in after if module.file_path not in touched_file_paths
    )
    if untouched_after:
        CollectedFamilyCacheContext.preload_family_batches(
            untouched_after, ModuleReferenceFamily
        )
    deleted_modules = frozenset(module.module_name for module in before).difference(
        module.module_name for module in after
    )
    after_tree = ModuleTree(after, deleted_modules=deleted_modules)
    deleted_parents = frozenset(
        parent
        for deleted in deleted_modules
        for parent, sep, _ in (deleted.rpartition("."),)
        if sep
    )
    touched = frozenset(
        (
            *(
                module.module_name
                for module in (*before, *after)
                if module.file_path in touched_file_paths
            ),
            *deleted_modules,
            *deleted_parents,
        )
    )
    stems = tuple(dict.fromkeys(target.rsplit(".", 1)[-1] for target in touched))
    prefixes = tuple(f"{target}." for target in touched)
    after_unresolved = tuple(
        found
        for module in after
        for found in after_tree.unresolved_for(
            module,
            touched_file_paths,
            touched,
            stems=stems,
            prefixes=prefixes,
        )
    )
    if not after_unresolved:
        return None
    before_tree = ModuleTree(before)
    suspect_paths = frozenset(found.file_path for found in after_unresolved)
    broken_before = {
        (found.file_path, found.module, found.name)
        for module in before
        if module.file_path in suspect_paths
        for found in before_tree.unresolved_for(
            module,
            touched_file_paths,
            touched,
            stems=stems,
            prefixes=prefixes,
        )
    }
    unresolved = tuple(
        found
        for found in after_unresolved
        if (found.file_path, found.module, found.name) not in broken_before
    )
    if not unresolved:
        return None
    return CodemodOperationPreflightReport(
        operation="composed_imports",
        status=CodemodPreflightStatus.FAILED,
        message=(
            f"applying {', '.join(recipe_ids)} together leaves "
            + "; ".join(found.sentence for found in unresolved)
            + ": once every edit is applied, that module no longer binds the name. "
            "Drop one of the recipes that disagree, or apply them in separate runs"
        ),
        detail=ComposedImports(unresolved),
        needs=(NeededInput.SOURCE_CHANGE,),
    )
