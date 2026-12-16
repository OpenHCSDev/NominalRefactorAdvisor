"""Whether a batch's edits, applied together, still import what they name.

Each recipe proves its edits against its own tree. Two recipes can each be sound and
their union not: one adds `from pkg.family import UnknownKind` while another deletes
`UnknownKind`. Before a batch is written, every `from M import N` in a file the batch
touched, or reaching a module it touched, must find `N` bound by `M` in the combined
tree. An import that already failed before the batch is the program's, not the batch's.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelDeclarationIndex
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.foreign_family import ImportFromStatement
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.module_node_index import ModuleImportFromTargets
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.source_identity import ModuleNameSite


@dataclass(frozen=True)
class UnresolvedImport(ModuleNameSite, DataclassJsonReport):
    """One `from module import name` the combined tree no longer satisfies."""

    @property
    def sentence(self) -> str:
        return f"{self.file_path}:{self.lineno} importing {self.name!r} from {self.module}"


@dataclass(frozen=True)
class ComposedImports(DataclassJsonReport):
    """The imports a batch leaves unresolved."""

    unresolved: tuple[UnresolvedImport, ...]


@dataclass(frozen=True)
class ModuleImportableNames(ParsedModuleFact):
    """Which names `from <this module> import name` finds, decided once per parse:
    its top-level bindings."""

    names: frozenset[str]

    def binds(self, name: str) -> bool:
        return name in self.names

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> ModuleImportableNames:
        names = frozenset(
            parsed_module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name
        )
        if "__getattr__" in names or any(
            alias.name == "*"
            for statement in ImportFromStatement.within(parsed_module.module.body)
            for alias in statement.names
        ):
            return EveryNameImportable(names)
        return cls(names)


@dataclass(frozen=True)
class EveryNameImportable(ModuleImportableNames):
    """A module with `__getattr__` or a star import: no name is provably missing."""

    def binds(self, name: str) -> bool:
        return True


@dataclass(frozen=True)
class ModuleTree:
    """One state's modules, by import name."""

    modules: tuple[ParsedModule, ...]

    @cached_property
    def by_name(self) -> Mapping[str, ParsedModule]:
        return {module.module_name: module for module in self.modules}

    def binds(self, module_name: str, name: str) -> bool:
        """Whether importing `name` from `module_name` succeeds in this tree. A module
        outside the tree is not this tree's to answer."""

        module = self.by_name.get(module_name)
        if module is None or f"{module_name}.{name}" in self.by_name:
            return True
        return module.fact(ModuleImportableNames).binds(name)

    def unresolved(self, module: ParsedModule) -> Iterator[UnresolvedImport]:
        """Every import of `module` this tree leaves unbound."""

        for node, target in module.fact(ModuleImportFromTargets).entries:
            yield from self._unbound(module, node, target)

    def unresolved_reaching(self, module: ParsedModule, targets: frozenset[str]) -> Iterator[UnresolvedImport]:
        """The imports of `module` naming one of `targets` that this tree leaves unbound."""

        for node, target in module.fact(ModuleImportFromTargets).entries:
            if target in targets:
                yield from self._unbound(module, node, target)

    def unresolved_for(
        self,
        module: ParsedModule,
        touched_file_paths: frozenset[str],
        touched_modules: frozenset[str],
    ) -> Iterator[UnresolvedImport]:
        """The imports of `module` that a batch touching `touched_file_paths` /
        `touched_modules` must check."""

        if module.file_path in touched_file_paths:
            yield from self.unresolved(module)
        else:
            yield from self.unresolved_reaching(module, touched_modules)

    def _unbound(
        self, module: ParsedModule, node: ast.ImportFrom, target: str
    ) -> Iterator[UnresolvedImport]:
        for alias in node.names:
            if alias.name != "*" and not self.binds(target, alias.name):
                yield UnresolvedImport(target, alias.name, module.file_path, node.lineno)


def composed_import_report(
    before: tuple[ParsedModule, ...],
    after: tuple[ParsedModule, ...],
    touched_file_paths: frozenset[str],
    recipe_ids: tuple[str, ...],
) -> CodemodOperationPreflightReport | None:
    """A failed report naming every import the batch breaks, or None when it breaks none."""

    before_tree, after_tree = ModuleTree(before), ModuleTree(after)
    touched = frozenset(
        module.module_name
        for module in (*before, *after)
        if module.file_path in touched_file_paths
    )
    broken_before = {
        (found.file_path, found.module, found.name)
        for module in before
        for found in before_tree.unresolved_for(module, touched_file_paths, touched)
    }
    unresolved = tuple(
        found
        for module in after
        for found in after_tree.unresolved_for(module, touched_file_paths, touched)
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
