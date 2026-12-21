"""Cycle-safe source-module import graph for codemod planning."""

from __future__ import annotations

import ast
import heapq
from pathlib import PurePosixPath
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import (
    dataclass,
    field,
    replace,
)
from functools import cached_property

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import (
    AstFreeCollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
)
from nominal_refactor_advisor.codemod_paths import (
    SourcePathCandidateSet,
    SourcePathResolutionAuthority,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.python_module_identity import (
    PythonModulePathIdentity,
    python_module_name_is_importable,
)
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME
from nominal_refactor_advisor.source_index import (
    SourceFileDigest,
    SourceIndex,
)
from functools import singledispatch


def _strict_ancestor_packages(module_name: str) -> frozenset[str]:
    """Return strict ancestor package names for `module_name` (`a.b.c` -> `{'a', 'a.b'}`)."""

    parts = module_name.split(".")
    if len(parts) <= 1:
        return frozenset()
    ancestors: set[str] = set()
    prefix = parts[0]
    ancestors.add(prefix)
    for part in parts[1:-1]:
        prefix = f"{prefix}.{part}"
        ancestors.add(prefix)
    return frozenset(ancestors)


def _shortest_directed_path(
    edges_by_module: Mapping[str, frozenset[str]],
    start: str,
    goal: str,
) -> tuple[str, ...] | None:
    """Return the shortest path from `start` to `goal` in `edges_by_module`, or `None`."""

    parent: dict[str, str | None] = {start: None}
    queue = [start]
    idx = 0
    while idx < len(queue):
        current = queue[idx]
        idx += 1
        if current == goal:
            path: list[str] = []
            cursor: str | None = current
            while cursor is not None:
                path.append(cursor)
                cursor = parent[cursor]
            path.reverse()
            return tuple(path)
        for nxt in sorted(edges_by_module.get(current, ())):
            if nxt not in parent:
                parent[nxt] = current
                queue.append(nxt)
    return None


@dataclass(frozen=True, slots=True)
class _TopLevelRuntimeImportSpec:
    """One per-module top-level runtime import specification cached per file."""

    lineno: int
    resolved_module: str
    submodule_candidate: str


@singledispatch
def _runtime_import_specs_visitor_probe(node: ast.AST, identity: PythonModulePathIdentity, lineno: int) -> list[_TopLevelRuntimeImportSpec]:
    del node, identity, lineno
    return []

@_runtime_import_specs_visitor_probe.register(ast.Import)
def _runtime_import_specs_visitor_probe_import(node: ast.Import, identity: PythonModulePathIdentity, lineno: int) -> list[_TopLevelRuntimeImportSpec]:
    _result: list[_TopLevelRuntimeImportSpec] = []
    for alias in node.names:
        _result.append(_TopLevelRuntimeImportSpec(lineno, alias.name, ''))
    return _result

@_runtime_import_specs_visitor_probe.register(ast.ImportFrom)
def _runtime_import_specs_visitor_probe_importfrom(node: ast.ImportFrom, identity: PythonModulePathIdentity, lineno: int) -> list[_TopLevelRuntimeImportSpec]:
    _result: list[_TopLevelRuntimeImportSpec] = []
    resolved_module = identity.resolve_import_from_module(imported_module=node.module, level=node.level)
    if resolved_module is None:
        return _result
    for alias in node.names:
        submodule_candidate = f'{resolved_module}.{alias.name}' if alias.name != '*' else ''
        _result.append(_TopLevelRuntimeImportSpec(lineno, resolved_module, submodule_candidate))
    return _result


class TopLevelRuntimeImportSpecsFamily(AstFreeCollectedFamily[_TopLevelRuntimeImportSpec]):
    """Disk-cached top-level runtime import specs per module."""

    item_type = _TopLevelRuntimeImportSpec

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[_TopLevelRuntimeImportSpec]:
        identity = parsed_module.module_path_identity
        specs: list[_TopLevelRuntimeImportSpec] = []
        for statement in parsed_module.module.body:
            specs.extend(_runtime_import_specs_visitor_probe(statement, identity, statement.lineno))
        return specs


class _LazyParsedModuleAstMap(Mapping[str, ast.Module]):
    """Read-only lazy AST mapping so `of_modules` avoids waking untouched modules' ASTs."""

    def __init__(self, parsed: tuple[ParsedModule, ...]) -> None:
        self._by_path = {module.file_path: module for module in parsed}

    def __getitem__(self, key: str) -> ast.Module:
        return self._by_path[key].module

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_path)

    def __len__(self) -> int:
        return len(self._by_path)


class _RuntimeStatementEdgesVisitor(ShallowAstNodeProbe):
    """Collect top-level runtime import dependencies for one statement via AST dispatch."""

    def __init__(
        self,
        graph: SourceModuleImportGraph,
        source_file: SourceFileDigest,
    ) -> None:
        self._graph = graph
        self._source_file = source_file
        self._importer = source_file.module_name
        self._ancestors = _strict_ancestor_packages(self._importer)
        self.edges: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.edges.update(
                self._graph._runtime_targets_for_reference(
                    importer_module=self._importer,
                    importer_ancestors=self._ancestors,
                    target_module=alias.name,
                )
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved_module = (
            self._source_file.module_path_identity.resolve_import_from_module(
                imported_module=node.module,
                level=node.level,
            )
        )
        if resolved_module is None:
            return
        known = self._graph.known_module_names
        for alias in node.names:
            submodule_target = (
                f"{resolved_module}.{alias.name}" if alias.name != "*" else ""
            )
            explicit_target = (
                submodule_target
                if submodule_target and submodule_target in known
                else resolved_module
            )
            self.edges.update(
                self._graph._runtime_targets_for_reference(
                    importer_module=self._importer,
                    importer_ancestors=self._ancestors,
                    target_module=explicit_target,
                )
            )


@dataclass(frozen=True)
class IntroducedImportCycle:
    """One newly closed top-level runtime import cycle introduced by a codemod."""

    importer: str
    file_path: str
    lineno: int
    cycle: tuple[str, ...]

    def summary(self) -> str:
        return f"{self.file_path}:{self.lineno}: {' -> '.join(self.cycle)}"


@dataclass(frozen=True)
class SourceModuleImportGraph:
    """Source-index-local import graph for cycle-safe generated imports."""

    source_index: SourceIndex
    module_nodes_by_file_path: Mapping[str, ast.Module] = field(default_factory=dict)
    imported_modules_by_module: Mapping[str, frozenset[str]] | None = None
    runtime_import_specs_by_file_path: Mapping[str, tuple[_TopLevelRuntimeImportSpec, ...]] | None = None
    _known_targets_cache: dict[str, frozenset[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def of_modules(cls, modules: Iterable[ParsedModule]) -> SourceModuleImportGraph:
        """The runtime import graph of these parses: it reads only each file's
        module name and top-level statements, so it needs no target index."""

        parsed = tuple(modules)
        CollectedFamilyCacheContext.preload_family_batches(
            parsed, TopLevelRuntimeImportSpecsFamily
        )
        specs_by_path = {
            module.file_path: module.family_batch(TopLevelRuntimeImportSpecsFamily).items
            for module in parsed
        }
        return cls(
            source_index=SourceIndex(files=tuple(SourceFileDigest.from_module(module) for module in parsed)),
            module_nodes_by_file_path=_LazyParsedModuleAstMap(parsed),
            runtime_import_specs_by_file_path=specs_by_path,
        )

    def with_edges(self, module_name: str, imported: frozenset[str]) -> SourceModuleImportGraph:
        """This graph once `module_name` also imports `imported` at load."""

        edges = self.import_edges_by_module
        return replace(
            self,
            imported_modules_by_module={
                **edges,
                module_name: edges.get(module_name, frozenset()) | imported,
            },
        )

    @cached_property
    def source_file_by_path(self) -> dict[str, SourceFileDigest]:
        return self.source_index.file_by_path

    @cached_property
    def source_path_candidates(self) -> SourcePathCandidateSet:
        return SourcePathCandidateSet.from_paths(tuple(self.source_file_by_path))

    @cached_property
    def known_module_names(self) -> frozenset[str]:
        return frozenset(
            source_file.module_name for source_file in self.source_index.files
        )

    @cached_property
    def source_files_by_module_name(
        self,
    ) -> dict[str, tuple[SourceFileDigest, ...]]:
        """Derive every parsed file claiming each canonical module identity."""

        files_by_module_name: dict[str, list[SourceFileDigest]] = {}
        for source_file in self.source_index.files:
            files_by_module_name.setdefault(source_file.module_name, []).append(
                source_file
            )
        return {
            module_name: tuple(source_files)
            for module_name, source_files in files_by_module_name.items()
        }

    def unique_source_file_for_module_name(
        self,
        module_name: str,
    ) -> SourceFileDigest | None:
        """Return the unique parsed owner of a module identity or fail closed."""

        candidates = self.source_files_by_module_name.get(module_name, ())
        if len(candidates) > 1:
            raise ValueError(
                f"Module identity {module_name!r} has multiple source authorities: "
                f"{tuple(candidate.file_path for candidate in candidates)!r}"
            )
        if not candidates:
            return None
        return candidates[0]

    @cached_property
    def import_edges_by_module(self) -> dict[str, frozenset[str]]:
        if self.imported_modules_by_module is not None:
            return dict(self.imported_modules_by_module)
        return {
            source_file.module_name: self.import_edges_for_source_file(source_file)
            for source_file in self.source_index.files
        }

    def _edges_from_specs(
        self,
        source_file: SourceFileDigest,
        specs: tuple[_TopLevelRuntimeImportSpec, ...],
        line_by_edge: dict[tuple[str, str], int] | None = None,
    ) -> frozenset[str]:
        importer = source_file.module_name
        ancestors = _strict_ancestor_packages(importer)
        known = self.known_module_names
        edges: set[str] = set()
        for spec in specs:
            explicit_target = (
                spec.submodule_candidate
                if spec.submodule_candidate and spec.submodule_candidate in known
                else spec.resolved_module
            )
            targets = self._runtime_targets_for_reference(
                importer_module=importer,
                importer_ancestors=ancestors,
                target_module=explicit_target,
            )
            if line_by_edge is not None:
                for target in targets:
                    line_by_edge.setdefault((importer, target), spec.lineno)
            edges.update(targets)
        return frozenset(edges)

    def import_edges_for_source_file(
        self,
        source_file: SourceFileDigest,
    ) -> frozenset[str]:
        if self.imported_modules_by_module is not None:
            return self.imported_modules_by_module.get(
                source_file.module_name, frozenset()
            )
        if self.runtime_import_specs_by_file_path is not None:
            specs = self.runtime_import_specs_by_file_path.get(source_file.file_path)
            if specs is not None:
                return self._edges_from_specs(source_file, specs)
            return frozenset()
        module_node = self.module_nodes_by_file_path.get(source_file.file_path)
        if module_node is None:
            return frozenset()
        visitor = _RuntimeStatementEdgesVisitor(self, source_file)
        for statement in module_node.body:
            visitor.visit(statement)
        return frozenset(visitor.edges)

    def statement_edges(
        self,
        source_file: SourceFileDigest,
        statement: ast.stmt,
    ) -> frozenset[str]:
        return self.runtime_statement_edges(source_file, statement)

    def known_import_targets(self, module_name: str) -> frozenset[str]:
        """Every known module on the path to `module_name`: importing `a.b.c`
        first executes `a/__init__.py` then `a/b/__init__.py`, so each ancestor
        package is an implicit import target whose cycle must be checked."""

        cached = self._known_targets_cache.get(module_name)
        if cached is not None:
            return cached
        known = self.known_module_names
        targets: set[str] = set()
        parts = module_name.split(".")
        prefix = ""
        for part in parts:
            prefix = part if not prefix else f"{prefix}.{part}"
            if prefix in known:
                targets.add(prefix)
        result = frozenset(targets)
        self._known_targets_cache[module_name] = result
        return result

    def import_would_create_cycle(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
    ) -> bool:
        """Whether adding an import from `importing` to `imported` creates a
        cycle. Importing a module inside a package first executes every ancestor
        package's ``__init__``, so the hypothetical import reaches the imported
        module and every known ancestor package on the way."""

        importing_module = self.module_name_for_file_path(importing_file_path)
        imported_module = self.module_name_for_file_path(imported_file_path)
        if importing_module is None or imported_module is None:
            return True
        return self.reaching_back(importing_module, imported_module) is not None

    def reaching_back(self, importing_module: str, imported_module: str) -> str | None:
        """The module an import of `imported_module` would newly run that already
        imports `importing_module` at load, directly or not; None when the
        import closes no new cycle. Ancestor packages of `importing_module` are
        already executing on Python's import stack, and ancestor packages that
        `importing_module` already imports are pre-existing package-parent edges
        rather than cycles introduced by importing a sibling submodule."""

        if importing_module == imported_module:
            return None
        importer_ancestors = _strict_ancestor_packages(importing_module)
        triggered = self._runtime_targets_for_reference(
            importer_module=importing_module,
            importer_ancestors=importer_ancestors,
            target_module=imported_module,
        )
        existing_edges = self.import_edges_by_module.get(importing_module, frozenset())
        newly_triggered = triggered - (existing_edges - {imported_module})
        return next(
            (
                target
                for target in sorted(newly_triggered)
                if self.module_reaches(target, importing_module)
            ),
            None,
        )

    def cycle_for_import(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
    ) -> tuple[str, ...] | None:
        """Shortest module cycle closed by importing `imported_file_path` into
        `importing_file_path`, or None when acyclic."""

        importing_module = self.module_name_for_file_path(importing_file_path)
        imported_module = self.module_name_for_file_path(imported_file_path)
        if importing_module is None or imported_module is None:
            return None
        back = self.reaching_back(importing_module, imported_module)
        if back is None:
            return None
        path = _shortest_directed_path(
            self.import_edges_by_module, back, importing_module
        )
        if path is None:
            return (importing_module, back, importing_module)
        return (importing_module, *path)

    def module_name_for_file_path(self, file_path: str) -> str | None:
        source_file = self.source_file_for_path(file_path)
        if source_file is None:
            return None
        return source_file.module_name

    def required_module_name_for_file_path(self, file_path: str) -> str:
        """The module name of a file the move needs one for; refuses when the
        snapshot does not know the file."""

        module_name = self.module_name_for_file_path(file_path)
        if module_name is None:
            raise ValueError(f"{file_path!r} has no module identity in the snapshot")
        return module_name

    def source_file_for_path(self, file_path: str) -> SourceFileDigest | None:
        exact_match = self.source_file_by_path.get(file_path)
        if exact_match is not None:
            return exact_match
        resolved_path = SourcePathResolutionAuthority(
            requested_path=file_path,
            candidate_set=self.source_path_candidates,
        ).optional_path()
        if resolved_path is None:
            return None
        return self.source_file_by_path.get(resolved_path)

    def import_source(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
        imported_name: str,
    ) -> str | None:
        """Render an import only from canonical parsed-module identities."""

        module_reference = self.import_module_reference(
            importing_file_path=importing_file_path,
            imported_file_path=imported_file_path,
            imported_name=imported_name,
        )
        if module_reference is None:
            return None
        return f"from {module_reference} import {imported_name}\n"

    def import_module_reference(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
        imported_name: str,
    ) -> str | None:
        """Resolve the canonical module reference for one import binding."""

        if not python_module_name_is_importable(imported_name):
            return None
        importing_file = self.source_file_for_path(importing_file_path)
        imported_file = self.source_file_for_path(imported_file_path)
        if importing_file is None or imported_file is None:
            return None
        if not python_module_name_is_importable(imported_file.module_name):
            return None
        return imported_file.module_name

    def required_import_source(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
        imported_name: str,
        bound_name: str | None = None,
    ) -> str:
        """Return one canonical acyclic import (preserving alias when `bound_name` differs) or fail closed."""

        module_reference = self.required_import_module_reference(
            importing_file_path=importing_file_path,
            imported_file_path=imported_file_path,
            imported_name=imported_name,
        )
        if bound_name is not None and bound_name != imported_name:
            if not python_module_name_is_importable(bound_name):
                raise ValueError(f"Invalid import alias {bound_name!r}")
            return f"from {module_reference} import {imported_name} as {bound_name}\n"
        return f"from {module_reference} import {imported_name}\n"

    def required_module_import_source(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
        bound_name: str,
    ) -> str:
        """Return one canonical acyclic import of the scanned module at `imported_file_path`
        bound to `bound_name` (e.g. `from pkg import mod as alias` or `import pkg as alias`)."""

        if self.import_would_create_cycle(
            importing_file_path=importing_file_path,
            imported_file_path=imported_file_path,
        ):
            cycle = self.cycle_for_import(
                importing_file_path=importing_file_path,
                imported_file_path=imported_file_path,
            )
            cycle_detail = f": {' -> '.join(cycle)}" if cycle is not None else ""
            raise ValueError(
                f"Importing module {imported_file_path!r} as {bound_name!r} into "
                f"{importing_file_path!r} would create a module cycle{cycle_detail}"
            )
        module_name = self.module_name_for_file_path(imported_file_path)
        if (
            module_name is None
            or not python_module_name_is_importable(module_name)
            or not python_module_name_is_importable(bound_name)
        ):
            raise ValueError(
                f"No canonical module import exists for {imported_file_path!r} as "
                f"{bound_name!r} into {importing_file_path!r}"
            )
        if "." in module_name:
            parent_module, leaf_module = module_name.rsplit(".", 1)
            if bound_name == leaf_module:
                return f"from {parent_module} import {leaf_module}\n"
            return f"from {parent_module} import {leaf_module} as {bound_name}\n"
        if bound_name == module_name:
            return f"import {module_name}\n"
        return f"import {module_name} as {bound_name}\n"

    def required_reexport_source(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
        imported_name: str,
    ) -> str:
        """Return one canonical acyclic explicit re-export or fail closed."""

        module_reference = self.required_import_module_reference(
            importing_file_path=importing_file_path,
            imported_file_path=imported_file_path,
            imported_name=imported_name,
        )
        return (
            f"from {module_reference} import {imported_name} as {imported_name}\n"
        )

    def required_import_module_reference(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
        imported_name: str,
    ) -> str:
        """Prove and return the canonical module reference for one import."""

        importing_file = self.source_file_for_path(importing_file_path)
        imported_file = self.source_file_for_path(imported_file_path)
        if (
            importing_file is not None
            and imported_file is not None
            and importing_file.module_name == imported_file.module_name
        ):
            raise NeedsInput(
                f"Importing {imported_name!r} from {imported_file_path!r} into itself "
                f"would create a self-import cycle",
                NeededInput.SOURCE_CHANGE,
            )
        if self.import_would_create_cycle(
            importing_file_path=importing_file_path,
            imported_file_path=imported_file_path,
        ):
            cycle = self.cycle_for_import(
                importing_file_path=importing_file_path,
                imported_file_path=imported_file_path,
            )
            cycle_detail = f": {' -> '.join(cycle)}" if cycle is not None else ""
            raise NeedsInput(
                f"Importing {imported_name!r} from {imported_file_path!r} into "
                f"{importing_file_path!r} would create a module cycle{cycle_detail}",
                NeededInput.SOURCE_CHANGE,
            )
        module_reference = self.import_module_reference(
            importing_file_path=importing_file_path,
            imported_file_path=imported_file_path,
            imported_name=imported_name,
        )
        if module_reference is None:
            raise ValueError(
                f"No canonical import exists for {imported_name!r} from "
                f"{imported_file_path!r} into {importing_file_path!r}"
            )
        return module_reference

    def module_reaches(self, start_module: str, target_module: str) -> bool:
        return target_module in self.reachable_modules(start_module)

    @cached_property
    def _reachable_by_module(self) -> dict[str, frozenset[str]]:
        """Each start's reachable set, kept: the graph is fixed for its source state."""
        return {}

    def reachable_modules(self, start_module: str) -> frozenset[str]:
        """Every module `start_module` imports, directly or through others, at load."""

        if start_module not in self._reachable_by_module:
            self._reachable_by_module[start_module] = self._reached_from(start_module)
        return self._reachable_by_module[start_module]

    def _reached_from(self, start_module: str) -> frozenset[str]:
        visited: set[str] = set()
        reached: set[str] = set()
        stack = [start_module]
        while stack:
            module_name = stack.pop()
            if module_name in visited:
                continue
            visited.add(module_name)
            for imported_module in self.import_edges_by_module.get(module_name, ()):
                reached.add(imported_module)
                stack.append(imported_module)
        return frozenset(reached)

    @cached_property
    def _direct_external_roots_by_module(self) -> dict[str, frozenset[str]]:
        """Top-level third-party package roots directly imported at load by each module."""

        repo_roots = frozenset(
            module_name.split(".", 1)[0] for module_name in self.known_module_names
        )
        stdlib_roots = sys.stdlib_module_names
        result: dict[str, frozenset[str]] = {}
        for source_file in self.source_index.files:
            module_node = self.module_nodes_by_file_path.get(source_file.file_path)
            if module_node is None:
                result[source_file.module_name] = frozenset()
                continue
            roots: set[str] = set()
            for stmt in module_node.body:
                match stmt:
                    case ast.Import(names=aliases):
                        for alias in aliases:
                            root = alias.name.split(".", 1)[0]
                            if root not in stdlib_roots and root not in repo_roots:
                                roots.add(root)
                    case ast.ImportFrom(module=mod_name, level=0) if mod_name:
                        root = mod_name.split(".", 1)[0]
                        if root not in stdlib_roots and root not in repo_roots:
                            roots.add(root)
            result[source_file.module_name] = frozenset(roots)
        return result

    @cached_property
    def _transitive_external_roots_cache(self) -> dict[str, frozenset[str]]:
        return {}

    def transitive_external_roots(self, module_name: str) -> frozenset[str]:
        """All non-stdlib, non-repository top-level package roots loaded by `module_name`."""

        if module_name not in self._transitive_external_roots_cache:
            roots = set(self._direct_external_roots_by_module.get(module_name, ()))
            for dep in self.reachable_modules(module_name):
                roots.update(self._direct_external_roots_by_module.get(dep, ()))
            self._transitive_external_roots_cache[module_name] = frozenset(roots)
        return self._transitive_external_roots_cache[module_name]

    @cached_property
    def repository_external_roots(self) -> frozenset[str]:
        """All third-party package roots imported by any scanned module in this snapshot."""

        roots: set[str] = set()
        for module_name in self.known_module_names:
            roots.update(self._direct_external_roots_by_module.get(module_name, ()))
        return frozenset(roots)

    def introduced_external_roots(
        self,
        *,
        importing_file_path: str,
        imported_file_path: str,
    ) -> tuple[str, ...]:
        """Sorted third-party package roots that importing `imported_file_path` would add to `importing_file_path`."""

        importing_mod = self.module_name_for_file_path(importing_file_path)
        imported_mod = self.module_name_for_file_path(imported_file_path)
        if importing_mod is None or imported_mod is None or importing_mod == imported_mod:
            return ()
        if imported_mod in self.reachable_modules(importing_mod):
            return ()
        extra = self.transitive_external_roots(imported_mod) - self.transitive_external_roots(
            importing_mod
        )
        return tuple(sorted(extra))

    def introduced_external_roots_for_import_source(
        self,
        *,
        importing_file_path: str,
        import_source: str,
    ) -> tuple[str, ...]:
        """Sorted third-party package roots that adding `import_source` to `importing_file_path`
        would introduce (directly for third-party imports or transitively for scanned imports)."""

        importing_file = self.source_file_for_path(importing_file_path)
        if importing_file is None:
            return ()
        try:
            parsed = ast.parse(import_source)
        except SyntaxError:
            return ()
        repo_roots = frozenset(
            module_name.split(".", 1)[0] for module_name in self.known_module_names
        )
        stdlib_roots = sys.stdlib_module_names
        added: set[str] = set()
        for stmt in parsed.body:
            for target_mod in self.statement_edges(importing_file, stmt):
                if target_mod != importing_file.module_name:
                    added.update(self.transitive_external_roots(target_mod))
            match stmt:
                case ast.Import(names=aliases):
                    for alias in aliases:
                        root = alias.name.split(".", 1)[0]
                        if root not in stdlib_roots and root not in repo_roots:
                            added.add(root)
                case ast.ImportFrom(module=mod_name, level=0) if mod_name:
                    root = mod_name.split(".", 1)[0]
                    if root not in stdlib_roots and root not in repo_roots:
                        added.add(root)
        extra = added - self.transitive_external_roots(importing_file.module_name)
        return tuple(sorted(extra))

    def _runtime_targets_for_reference(
        self,
        *,
        importer_module: str,
        importer_ancestors: frozenset[str],
        target_module: str,
    ) -> frozenset[str]:
        """Modules newly executed when `importer_module` explicitly imports `target_module`.

        Ancestor packages of `importer_module` are already executing on Python's
        import stack and are not re-triggered when `importer_module` imports a
        sibling or cross-package submodule. An explicit import of `target_module`
        itself (for example `from pkg import sym` inside `pkg.sub`) still depends
        on `target_module` directly.
        """

        triggered = set(self.known_import_targets(target_module)) - importer_ancestors
        if target_module in self.known_module_names:
            triggered.add(target_module)
        triggered.discard(importer_module)
        return frozenset(triggered)

    def runtime_statement_edges(
        self,
        source_file: SourceFileDigest,
        statement: ast.stmt,
    ) -> frozenset[str]:
        """Top-level runtime import dependencies for one statement without false ancestor loops."""

        visitor = _RuntimeStatementEdgesVisitor(self, source_file)
        visitor.visit(statement)
        return frozenset(visitor.edges)

    @cached_property
    def _cached_runtime_edges_and_lines(
        self,
    ) -> tuple[dict[str, frozenset[str]], dict[tuple[str, str], int]]:
        edges_by_module: dict[str, frozenset[str]] = {}
        line_by_edge: dict[tuple[str, str], int] = {}
        if self.runtime_import_specs_by_file_path is not None:
            for source_file in self.source_index.files:
                specs = self.runtime_import_specs_by_file_path.get(source_file.file_path)
                if specs is None:
                    edges_by_module[source_file.module_name] = frozenset()
                    continue
                edges_by_module[source_file.module_name] = self._edges_from_specs(
                    source_file, specs, line_by_edge
                )
            return edges_by_module, line_by_edge
        if (
            self.imported_modules_by_module is not None
            and not self.module_nodes_by_file_path
        ):
            return dict(self.imported_modules_by_module), line_by_edge
        for source_file in self.source_index.files:
            module_node = self.module_nodes_by_file_path.get(source_file.file_path)
            if module_node is None:
                edges_by_module[source_file.module_name] = frozenset()
                continue
            edges: set[str] = set()
            for statement in module_node.body:
                stmt_edges = self.runtime_statement_edges(source_file, statement)
                if not stmt_edges:
                    continue
                lineno = statement.lineno
                for target in stmt_edges:
                    line_by_edge.setdefault((source_file.module_name, target), lineno)
                edges.update(stmt_edges)
            edges_by_module[source_file.module_name] = frozenset(edges)
        return edges_by_module, line_by_edge

    def _runtime_edges_and_lines(
        self,
    ) -> tuple[dict[str, frozenset[str]], dict[tuple[str, str], int]]:
        return self._cached_runtime_edges_and_lines

    def _introduced_cycles_from_edges(
        self,
        base_edges: Mapping[str, frozenset[str]],
        head_edges: Mapping[str, frozenset[str]],
        head_lines: Mapping[tuple[str, str], int],
        changed_modules: frozenset[str],
    ) -> tuple[IntroducedImportCycle, ...]:
        best_by_site: dict[tuple[str, int], IntroducedImportCycle] = {}
        for importer in sorted(changed_modules):
            source_file = self.unique_source_file_for_module_name(importer)
            if source_file is None:
                continue
            added_targets = sorted(
                head_edges.get(importer, frozenset())
                - base_edges.get(importer, frozenset())
            )
            for target in added_targets:
                path = _shortest_directed_path(head_edges, target, importer)
                if path is None:
                    continue
                if (
                    _shortest_directed_path(base_edges, importer, target) is not None
                    and _shortest_directed_path(base_edges, target, importer) is not None
                ):
                    continue
                lineno = head_lines.get((importer, target), 1)
                cycle = (importer, *path)
                site_key = (importer, lineno)
                previous = best_by_site.get(site_key)
                if previous is None or len(cycle) < len(previous.cycle):
                    best_by_site[site_key] = IntroducedImportCycle(
                        importer=importer,
                        file_path=source_file.file_path,
                        lineno=lineno,
                        cycle=cycle,
                    )
        return tuple(best_by_site[key] for key in sorted(best_by_site))

    @staticmethod
    def _raise_for_cycles(cycles: tuple[IntroducedImportCycle, ...]) -> None:
        if not cycles:
            return
        detail = "; ".join(item.summary() for item in cycles)
        prefix = (
            "codemod closes a top-level import cycle: "
            if len(cycles) == 1
            else f"codemod closes {len(cycles)} top-level import cycles: "
        )
        raise NeedsInput(prefix + detail, NeededInput.SOURCE_CHANGE)

    def newly_introduced_cycles_against(
        self,
        base_graph: SourceModuleImportGraph,
        *,
        changed_modules: frozenset[str],
    ) -> tuple[IntroducedImportCycle, ...]:
        """Return newly closed top-level runtime import cycles in `changed_modules`.

        Inspects every top-level runtime edge added in `changed_modules` relative
        to `base_graph`, emitting at most one shortest cycle per offending import
        statement when the endpoints were not already mutually reachable in
        `base_graph`.
        """

        if not changed_modules:
            return ()
        head_edges, head_lines = self._runtime_edges_and_lines()
        base_edges, _ = base_graph._runtime_edges_and_lines()
        return self._introduced_cycles_from_edges(
            base_edges, head_edges, head_lines, changed_modules
        )

    def newly_introduced_cycles_for_files(
        self,
        base_graph: SourceModuleImportGraph,
        *,
        changed_file_paths: Iterable[str],
    ) -> tuple[IntroducedImportCycle, ...]:
        """Return all new top-level runtime import cycles introduced by `changed_file_paths`."""

        changed_modules = frozenset(
            module_name
            for file_path in changed_file_paths
            if (module_name := self.module_name_for_file_path(file_path)) is not None
        )
        return self.newly_introduced_cycles_against(
            base_graph,
            changed_modules=changed_modules,
        )

    def require_no_newly_introduced_cycles(
        self,
        base_graph: SourceModuleImportGraph,
        *,
        changed_file_paths: Iterable[str],
    ) -> None:
        """Refuse any simulated edit set that closes a new top-level import cycle."""

        self._raise_for_cycles(
            self.newly_introduced_cycles_for_files(
                base_graph,
                changed_file_paths=changed_file_paths,
            )
        )

    def require_no_newly_introduced_cycles_for_sources(
        self,
        rewritten_sources: Mapping[str, str],
    ) -> None:
        """Fast pre-wave cycle check against rewritten file text without rebuilding a snapshot."""

        if not rewritten_sources:
            return
        base_edges, _ = self._runtime_edges_and_lines()
        head_edges = dict(base_edges)
        head_lines: dict[tuple[str, str], int] = {}
        changed_modules: set[str] = set()
        for file_path, source in rewritten_sources.items():
            source_file = self.source_file_for_path(file_path)
            if source_file is None:
                continue
            module_node = ast.parse(source, filename=file_path)
            edges: set[str] = set()
            for statement in module_node.body:
                stmt_edges = self.runtime_statement_edges(source_file, statement)
                if not stmt_edges:
                    continue
                lineno = statement.lineno
                for target in stmt_edges:
                    head_lines.setdefault((source_file.module_name, target), lineno)
                edges.update(stmt_edges)
            head_edges[source_file.module_name] = frozenset(edges)
            changed_modules.add(source_file.module_name)
        if not changed_modules:
            return
        self._raise_for_cycles(
            self._introduced_cycles_from_edges(
                base_edges,
                head_edges,
                head_lines,
                frozenset(changed_modules),
            )
        )

    def runtime_cycle_for_added_edge(
        self,
        importer_module: str,
        target_module: str,
        *,
        added_runtime_import_sources: tuple[tuple[str, tuple[str, ...]], ...] = (),
        retained_runtime_import_sources: tuple[tuple[str, tuple[str, ...]], ...] = (),
    ) -> tuple[str, ...] | None:
        """Return a shortest top-level runtime cycle if `importer_module` importing
        `target_module` (with planned runtime imports added to moved modules) closes
        a cycle through Python's package-init execution order. A module named in
        `retained_runtime_import_sources` imports exactly those sources once the edit
        lands: a move deletes the imports only its moved declarations read."""

        base_runtime_edges, _ = self._runtime_edges_and_lines()
        runtime_edges = base_runtime_edges
        if added_runtime_import_sources or retained_runtime_import_sources:
            runtime_edges = dict(base_runtime_edges)
            for mod_name, import_sources in retained_runtime_import_sources:
                runtime_edges[mod_name] = frozenset(self._edges_of_sources(mod_name, import_sources))
            for mod_name, import_sources in added_runtime_import_sources:
                if not import_sources:
                    continue
                source_file = self.unique_source_file_for_module_name(mod_name)
                if source_file is None:
                    continue
                extra: set[str] = set()
                for import_source in import_sources:
                    try:
                        parsed = ast.parse(import_source)
                    except SyntaxError:
                        continue
                    for stmt in parsed.body:
                        extra.update(self.runtime_statement_edges(source_file, stmt))
                if extra:
                    runtime_edges[mod_name] = (
                        runtime_edges.get(mod_name, frozenset()) | extra
                    )
        importer_ancestors = _strict_ancestor_packages(importer_module)
        triggered = self._runtime_targets_for_reference(
            importer_module=importer_module,
            importer_ancestors=importer_ancestors,
            target_module=target_module,
        )
        existing_edges = base_runtime_edges.get(importer_module, frozenset())
        for start in sorted(triggered):
            if (
                start != target_module
                and start in existing_edges
                and _shortest_directed_path(base_runtime_edges, start, importer_module)
                is not None
            ):
                continue
            path = _shortest_directed_path(runtime_edges, start, importer_module)
            if path is not None:
                return (importer_module, *path)
        return None

    @cached_property
    def _runtime_load_edges(self) -> dict[str, frozenset[str]]:
        """Top-level runtime import edges, kept: the graph is fixed for its source state."""

        return self._runtime_edges_and_lines()[0]

    def runtime_load_chain(self, start_module: str, target_module: str) -> tuple[str, ...] | None:
        """The shortest chain of top-level runtime imports by which loading `start_module`
        loads `target_module`. Importing a module runs each ancestor package's
        `__init__.py` first, so the chain may start at one of them; None when loading
        `start_module` never loads `target_module`."""

        chains = tuple(
            chain
            for start in (start_module, *sorted(_strict_ancestor_packages(start_module)))
            if (chain := _shortest_directed_path(self._runtime_load_edges, start, target_module))
            is not None
        )
        return min(chains, key=len) if chains else None

    def _edges_of_sources(self, module_name: str, import_sources: tuple[str, ...]) -> set[str]:
        """The runtime import edges `module_name` would have with these import statements."""

        source_file = self.unique_source_file_for_module_name(module_name)
        if source_file is None:
            return set()
        edges: set[str] = set()
        for import_source in import_sources:
            for statement in ast.parse(import_source).body:
                edges.update(self.runtime_statement_edges(source_file, statement))
        return edges

    def topological_subtree_order(
        self,
        file_paths: Iterable[str],
    ) -> tuple[str, ...]:
        """Order `file_paths` upstream-first (dependencies before dependents)
        using top-level runtime import edges inside the subtree.

        Non-`__init__.py` modules and deeper subpackages break ties ahead of
        enclosing `__init__.py` modules unless a submodule explicitly imports
        its package `__init__.py`, in which case that runtime edge wins.
        """

        unique_paths = tuple(sorted(dict.fromkeys(file_paths)))
        if len(unique_paths) <= 1:
            return unique_paths

        def _priority(path: str) -> tuple[int, int, str]:
            pure = PurePosixPath(path)
            is_init = 1 if pure.name == PACKAGE_INIT_FILE_NAME else 0
            return (is_init, -len(pure.parts), path)

        path_by_module: dict[str, str] = {}
        unmapped: list[str] = []
        for path in unique_paths:
            module_name = self.module_name_for_file_path(path)
            if module_name is None or module_name in path_by_module:
                unmapped.append(path)
            else:
                path_by_module[module_name] = path

        members = frozenset(path_by_module)
        edges = self.import_edges_by_module
        in_degree: dict[str, int] = {mod: 0 for mod in members}
        dependents: dict[str, list[str]] = {mod: [] for mod in members}
        for mod in members:
            deps = (edges.get(mod, frozenset()) & members) - {mod}
            in_degree[mod] = len(deps)
            for dep in deps:
                dependents[dep].append(mod)

        ready: list[tuple[tuple[int, int, str], str]] = [
            (_priority(path_by_module[mod]), mod)
            for mod, degree in in_degree.items()
            if degree == 0
        ]
        heapq.heapify(ready)

        ordered: list[str] = []
        visited: set[str] = set()
        while ready:
            _key, mod = heapq.heappop(ready)
            visited.add(mod)
            ordered.append(path_by_module[mod])
            for dependent in dependents[mod]:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    heapq.heappush(
                        ready, (_priority(path_by_module[dependent]), dependent)
                    )

        if len(visited) < len(members):
            remaining = sorted(
                (path_by_module[mod] for mod in members if mod not in visited),
                key=_priority,
            )
            ordered.extend(remaining)

        ordered.extend(sorted(unmapped, key=_priority))
        return tuple(ordered)
