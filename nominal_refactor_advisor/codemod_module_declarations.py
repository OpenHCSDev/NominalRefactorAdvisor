"""Source-derived declarations participating in module-move plans."""

from __future__ import annotations

import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import takewhile
from typing import ClassVar, Self, cast

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.assignment_projection import (
    AssignmentStatementNameProjection,
    SingleAssignmentAndValueNameProjection,
)
from nominal_refactor_advisor.ast_field_decoders import (
    exception_types,
    optional_values,
)
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleFact,
    REGISTERED_TYPE_LINEAGE,
    SharedRegistryRootBase,
    is_docstring_statement,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    NamedDeclarationSourceAuthority,
)
from nominal_refactor_advisor.codemod_import_bindings import (
    DirectModuleImportBindingIdentity as DirectModuleImportBindingIdentity,
)
from nominal_refactor_advisor.codemod_import_bindings import (
    FromModuleImportBindingIdentity as FromModuleImportBindingIdentity,
)
from nominal_refactor_advisor.codemod_import_bindings import (
    ModuleImportBinding as ModuleImportBinding,
)
from nominal_refactor_advisor.codemod_import_bindings import (
    ModuleImportBindingIdentity as ModuleImportBindingIdentity,
)
from nominal_refactor_advisor.codemod_import_graph import (
    SourceModuleImportGraph as SourceModuleImportGraph,
)
from nominal_refactor_advisor.codemod_import_scopes import (
    ModuleImportScope as ModuleImportScope,
)
from nominal_refactor_advisor.codemod_import_scopes import (
    TypeCheckingGuardProjection as TypeCheckingGuardProjection,
)
from nominal_refactor_advisor.codemod_imports import (
    ModuleImportInsertionPoint as ModuleImportInsertionPoint,
)
from nominal_refactor_advisor.codemod_imports import (
    RequestedImportStatement as RequestedImportStatement,
)
from nominal_refactor_advisor.codemod_source_edits import (
    ExtendedNodeSpan,
    Include,
    SourceLineSpan,
    SourceNodeSpan,
    SourceSpanDeletion,
    SourceTextGeometry,
    SourceTextSpan,
)
from nominal_refactor_advisor.codemod_spacing import SourceInsertionBoundary
from nominal_refactor_advisor.declaration_dependencies import (
    DeclarationDependencyProjection,
    ModuleLexicalDependencyProjection,
    MovableDeclaration,
)
from nominal_refactor_advisor.lexical_bindings import (
    ImportAlias as ImportAlias,
    ImportBoundNameProjection,
    LEXICAL_SCOPE_BINDING_AUTHORITY,
)
from nominal_refactor_advisor.public_exports import (
    ModulePublicExportSourceAuthority,
    module_public_export_contract,
)
from nominal_refactor_advisor.semantic_match import single_item
from nominal_refactor_advisor.source_index import SourceFileDigest
from typing import Any

_PYTHON_RUNTIME_GLOBAL_NAMES = frozenset(
    (
        "__builtins__",
        "__doc__",
        "__file__",
        "__name__",
        "__package__",
        "__annotations__",
    )
)


_AVAILABLE_WITHOUT_IMPORT = frozenset(dir(builtins)) | _PYTHON_RUNTIME_GLOBAL_NAMES


@dataclass(frozen=True)
class _ModuleImportDependencyResolution:
    """Exact import candidates and unresolved star-export obligations for one name."""

    candidates: tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...] = ()
    unresolved_star_module_names: tuple[str | None, ...] = ()

    @classmethod
    def from_candidates(
        cls,
        candidates: Iterable[
            tuple[ModuleImportBinding, ModuleImportBindingIdentity]
        ] = (),
    ) -> _ModuleImportDependencyResolution:
        return cls(tuple(candidates))

    @classmethod
    def unresolved_star(
        cls,
        module_name: str | None,
    ) -> _ModuleImportDependencyResolution:
        return cls(unresolved_star_module_names=(module_name,))

    @classmethod
    def combine(
        cls,
        resolutions: Iterable[_ModuleImportDependencyResolution],
    ) -> _ModuleImportDependencyResolution:
        resolution_tuple = tuple(resolutions)
        return cls(
            candidates=tuple(
                candidate
                for resolution in resolution_tuple
                for candidate in resolution.candidates
            ),
            unresolved_star_module_names=tuple(
                module_name
                for resolution in resolution_tuple
                for module_name in resolution.unresolved_star_module_names
            ),
        )

    @cached_property
    def unique_candidates(
        self,
    ) -> tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...]:
        bare_package_roots_by_scope: dict[ModuleImportScope, set[str]] = defaultdict(set)
        for binding, identity in self.candidates:
            if identity.binds_root_package(binding.name):
                bare_package_roots_by_scope[binding.request.scope].add(binding.name)
        ordered_keys: list[tuple[ModuleImportBindingIdentity, ModuleImportScope]] = []
        seen_keys: set[tuple[ModuleImportBindingIdentity, ModuleImportScope]] = set()
        explicit_by_key: dict[
            tuple[ModuleImportBindingIdentity, ModuleImportScope],
            tuple[ModuleImportBinding, ModuleImportBindingIdentity],
        ] = {}
        fallback_by_key: dict[
            tuple[ModuleImportBindingIdentity, ModuleImportScope],
            tuple[ModuleImportBinding, ModuleImportBindingIdentity],
        ] = {}
        for binding, identity in self.candidates:
            if (
                binding.name in bare_package_roots_by_scope.get(binding.request.scope, ())
                and identity.is_subpackage_of(binding.name)
            ):
                continue
            key = (identity, binding.request.scope)
            if key not in seen_keys:
                seen_keys.add(key)
                ordered_keys.append(key)
            binding.register_candidate(
                key=key,
                identity=identity,
                explicit_by_key=explicit_by_key,
                fallback_by_key=fallback_by_key,
            )
        return tuple(
            explicit_by_key[key] if key in explicit_by_key else fallback_by_key[key]
            for key in ordered_keys
        )

    @property
    def is_dotted_package_family(self) -> bool:
        """Whether every candidate is an unaliased `import pkg` / `import pkg.sub`
        binding the exact same root package object (`pkg`)."""

        return (
            not self.unresolved_star_module_names
            and len(self.unique_candidates) > 1
            and all(
                identity.is_dotted_package_binding(binding.name)
                for binding, identity in self.unique_candidates
            )
        )

    @property
    def is_ambiguous(self) -> bool:
        return (
            bool(self.unresolved_star_module_names) or len(self.unique_candidates) > 1
        )

    @property
    def binding_and_identity(
        self,
    ) -> tuple[ModuleImportBinding, ModuleImportBindingIdentity] | None:
        return None if self.is_ambiguous else single_item(self.unique_candidates)


@dataclass(frozen=True)
class _ModuleExportBindingAuthority:
    """Resolve one module's exported name back to its canonical declaration."""

    source_file: SourceFileDigest
    module: ast.Module

    @cached_property
    def parsed_module(self) -> ParsedModule:
        return ParsedModule(
            path=self.source_file.module_path_identity.path,
            module_name=self.source_file.module_name,
            module=self.module,
            source="",
        )

    @cached_property
    def symbol_table(self) -> ModuleSymbolTable:
        return ModuleSymbolTable(
            file_path=self.source_file.file_path,
            source="",
            module=self.module,
        )

    def dependency_resolution(
        self,
        name: str,
        binding: _StarProjectedModuleImportBinding,
        import_graph: SourceModuleImportGraph,
    ) -> _ModuleImportDependencyResolution:
        exposure = module_public_export_contract(self.parsed_module).exposure_for(name)
        if exposure.introduces_uncertainty:
            return _ModuleImportDependencyResolution.unresolved_star(
                self.source_file.module_name
            )
        if not exposure.proves_public_exposure:
            return _ModuleImportDependencyResolution()
        imported_identities = tuple(
            dict.fromkeys(
                identity
                for _binding, identity in self.symbol_table.resolved_import_bindings(
                    name,
                    import_graph=import_graph,
                    permits_guarded_import=False,
                )
            )
        )
        if len(imported_identities) == 1:
            return _ModuleImportDependencyResolution.from_candidates(
                ((binding, imported_identities[0]),)
            )
        if imported_identities:
            return _ModuleImportDependencyResolution.unresolved_star(
                self.source_file.module_name
            )
        local_bindings = tuple(
            statement
            for statement in self.symbol_table.binding_statements(name)
            if not isinstance(statement, ast.Import | ast.ImportFrom)
        )
        if len(local_bindings) == 1:
            return _ModuleImportDependencyResolution.from_candidates(
                (
                    (
                        binding,
                        FromModuleImportBindingIdentity(
                            module_name=self.source_file.module_name,
                            member_name=name,
                        ),
                    ),
                )
            )
        if local_bindings or self.symbol_table.star_import_projections:
            return _ModuleImportDependencyResolution.unresolved_star(
                self.source_file.module_name
            )
        return _ModuleImportDependencyResolution()


@dataclass(frozen=True)
class _StarProjectedModuleImportBinding(ModuleImportBinding):
    """Explicit destination import derived from a proven source star binding."""

    def register_candidate(
        self,
        *,
        key: tuple[ModuleImportBindingIdentity, ModuleImportScope],
        identity: ModuleImportBindingIdentity,
        explicit_by_key: dict[
            tuple[ModuleImportBindingIdentity, ModuleImportScope],
            tuple[ModuleImportBinding, ModuleImportBindingIdentity],
        ],
        fallback_by_key: dict[
            tuple[ModuleImportBindingIdentity, ModuleImportScope],
            tuple[ModuleImportBinding, ModuleImportBindingIdentity],
        ],
    ) -> None:
        del explicit_by_key
        fallback_by_key.setdefault(key, (self, identity))

    def requires_source_removal(self, kept_names: Collection[str]) -> bool:
        del kept_names
        return False

    def can_prune_unused_binding(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        file_path: str,
        bound_name: str,
        binding_count: int,
    ) -> bool:
        del import_graph, file_path, bound_name, binding_count
        return False


@dataclass(frozen=True)
class _ModuleStarImportProjection:
    """One star import and the execution scope in which it binds names."""

    statement: ast.ImportFrom
    scope: ModuleImportScope

    @classmethod
    def from_module(
        cls,
        module: ast.Module,
    ) -> tuple[_ModuleStarImportProjection, ...]:
        return tuple(
            cls(statement, scope)
            for scope in ModuleImportScope
            for statement in scope.import_statements(module)
            if isinstance(statement, ast.ImportFrom)
            if any(alias.name == "*" for alias in statement.names)
        )

    def dependency_resolution(
        self,
        name: str,
        *,
        source_file_path: str,
        import_graph: SourceModuleImportGraph,
    ) -> _ModuleImportDependencyResolution:
        source_file = import_graph.source_file_for_path(source_file_path)
        module_name = (
            None
            if source_file is None
            else (
                source_file.module_path_identity.resolve_import_from_module(
                    imported_module=self.statement.module,
                    level=self.statement.level,
                )
            )
        )
        imported_file = (
            None
            if module_name is None
            else import_graph.unique_source_file_for_module_name(module_name)
        )
        imported_node = (
            None
            if imported_file is None
            else import_graph.module_nodes_by_file_path.get(imported_file.file_path)
        )
        binding = _StarProjectedModuleImportBinding(
            name=name,
            request=RequestedImportStatement(
                ast.ImportFrom(
                    module=self.statement.module,
                    names=[ast.alias(name=name)],
                    level=self.statement.level,
                ),
                scope=self.scope,
            ),
        )
        if imported_file is None or imported_node is None:
            return _ModuleImportDependencyResolution.unresolved_star(module_name)
        return _ModuleExportBindingAuthority(
            source_file=imported_file,
            module=imported_node,
        ).dependency_resolution(name, binding, import_graph)




@dataclass(frozen=True)
class ModuleSymbolTable:
    """Top-level and import-bound names visible in one module."""

    file_path: str
    source: str
    module: ast.Module

    @classmethod
    def from_source(cls, file_path: str, source: str) -> Self:
        """Decode a captured source text into its owned module binding table."""
        return cls(file_path, source, ast.parse(source, filename=file_path))

    @classmethod
    def from_parsed_module(cls, parsed: ParsedModule) -> Self:
        """Project a parsed module through this symbol table's constructor."""
        return cls(file_path=parsed.file_path, source=parsed.source, module=parsed.module)

    @classmethod
    def indexed(cls, sources: Any, file_path: str) -> Self:
        """The table of one indexed module, read from the snapshot that parsed it."""

        return cls(
            file_path=file_path,
            source=sources.sources_by_file_path[file_path],
            module=sources.module_nodes_by_file_path[file_path],
        )

    @cached_property
    def top_level_names(self) -> frozenset[str]:
        top_level_functions = _top_level_function_names(self.module)
        return frozenset(
            name
            for statement in self.module.body
            if not _is_owned_singledispatch_handler(statement, top_level_functions)
            for name in self.bound_names_for_statement(statement)
        )

    @cached_property
    def declared_names(self) -> frozenset[str]:
        return self.declared_names_of(self.module)

    @classmethod
    def ordered_declared_names_of(cls, module: ast.Module) -> tuple[str, ...]:
        """The names `module` declares itself, in source order; an import binds a name another owns
        and `@owner.register def _(...)` singledispatch handlers belong to `owner`."""
        top_level_functions = _top_level_function_names(module)
        names: dict[str, None] = {}
        for statement in module.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                continue
            if _is_owned_singledispatch_handler(statement, top_level_functions):
                continue
            for name in cls.bound_names_for_statement(statement):
                names.setdefault(name)
        return tuple(names)

    @classmethod
    def declared_names_of(cls, module: ast.Module) -> frozenset[str]:
        """The names `module` declares itself; an import binds a name another owns."""
        return frozenset(cls.ordered_declared_names_of(module))

    @cached_property
    def binding_statements_by_name(self) -> Mapping[str, tuple[ast.stmt, ...]]:
        """Index each module statement once, preserving its binding order."""
        grouped: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            for name in dict.fromkeys(self.bound_names_for_statement(statement)):
                grouped.setdefault(name, []).append(statement)
        return {name: tuple(statements) for name, statements in grouped.items()}

    def binding_statements(self, name: str) -> tuple[ast.stmt, ...]:
        return self.binding_statements_by_name.get(name, ())

    def eager_reads_before(self, names: frozenset[str], line: int) -> tuple[str, ...]:
        """The top-level statements above `line` that read one of `names` when the
        module runs: a base list, a decorator, a default, a class body, any
        module-level expression. Function and lambda bodies run later, and a
        `TYPE_CHECKING` block never runs, so neither counts."""

        guards = TypeCheckingGuardProjection.from_module(self.module).guards
        found: list[str] = []
        for statement in self.module.body:
            if statement.lineno >= line or statement in guards:
                continue
            pending: list[ast.AST] = [statement]
            while pending:
                node = pending.pop()
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
                    found.append(f"{node.id} at line {node.lineno}")
                    break
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    pending.extend((*node.decorator_list, *node.args.defaults, *(
                        default for default in node.args.kw_defaults if default is not None
                    )))
                    continue
                if isinstance(node, ast.Lambda):
                    pending.extend(node.args.defaults)
                    continue
                pending.extend(ast.iter_child_nodes(node))
        return tuple(found)

    def insertion_line_after_bindings(
        self,
        names: Iterable[str],
        import_scopes: Iterable[ModuleImportScope] = (),
    ) -> int:
        """Return the first line after every selected top-level binding."""

        import_boundary = ModuleImportInsertionPoint(
            self.source,
            self.file_path,
            self.module,
        ).line_number
        binding_end_lines = tuple(
            statement.end_lineno or statement.lineno
            for name in names
            for statement in self.binding_statements(name)
        )
        guarded_import_end_lines = tuple(
            guard.end_lineno or guard.lineno
            for scope in import_scopes
            if scope.is_guarded
            for guard in TypeCheckingGuardProjection.from_module(self.module).guards
        )
        candidate = max(
            (
                import_boundary,
                *(line_number + 1 for line_number in binding_end_lines),
                *(line_number + 1 for line_number in guarded_import_end_lines),
            )
        )
        script_guard_line = self.first_script_guard_start_line()
        if script_guard_line is not None and candidate > script_guard_line:
            return script_guard_line
        return candidate

    def first_script_guard_start_line(self) -> int | None:
        """Return the 1-based start line of the first top-level ``if __name__ == "__main__":`` guard."""

        geometry = SourceTextGeometry(self.source)
        for statement in self.module.body:
            if is_script_guard(statement):
                return geometry.node_start_line(SourceNodeSpan(statement, Include))
        return None

    @staticmethod
    def bound_names_for_statement(statement: ast.stmt) -> tuple[str, ...]:
        if isinstance(statement, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            return (statement.name,)
        if isinstance(statement, ast.TypeAlias):
            return (statement.name.id,)
        if isinstance(statement, ast.If):
            probe = _ConditionalDeclarationProbe()
            probe.visit(statement)
            matched = probe.matched_conditional()
            return () if matched is None else matched[1]
        return AssignmentStatementNameProjection(statement).names

    @cached_property
    def import_bindings(self) -> tuple[ModuleImportBinding, ...]:
        return tuple(
            ModuleImportBinding(
                name=name,
                request=RequestedImportStatement(
                    statement,
                    scope=scope,
                ).with_aliases((ImportAlias.from_alias(alias),)),
            )
            for scope in ModuleImportScope
            for statement in scope.import_statements(self.module)
            for alias in statement.names
            for name in (ImportBoundNameProjection(statement).alias_bound_name(alias),)
            if name
        )

    @cached_property
    def import_bindings_by_name(self) -> dict[str, tuple[ModuleImportBinding, ...]]:
        bindings: dict[str, list[ModuleImportBinding]] = defaultdict(list)
        for binding in self.import_bindings:
            bindings[binding.name].append(binding)
        return {name: tuple(items) for name, items in bindings.items()}

    @cached_property
    def import_sources_by_name(self) -> dict[str, str]:
        return {
            binding.name: binding.request.one_name_source
            for binding in reversed(self.import_bindings)
            if not binding.request.scope.is_guarded
        }

    def import_binding_for_dependency(
        self,
        name: str,
        *,
        import_graph: SourceModuleImportGraph,
        permits_guarded_import: bool,
    ) -> tuple[ModuleImportBinding, ModuleImportBindingIdentity] | None:
        return self.import_dependency_resolution(
            name,
            import_graph=import_graph,
            permits_guarded_import=permits_guarded_import,
        ).binding_and_identity

    def import_dependency_is_ambiguous(
        self,
        name: str,
        *,
        import_graph: SourceModuleImportGraph,
        permits_guarded_import: bool,
    ) -> bool:
        return self.import_dependency_resolution(
            name,
            import_graph=import_graph,
            permits_guarded_import=permits_guarded_import,
        ).is_ambiguous

    def import_dependency_resolution(
        self,
        name: str,
        *,
        import_graph: SourceModuleImportGraph,
        permits_guarded_import: bool = True,
    ) -> _ModuleImportDependencyResolution:
        return _ModuleImportDependencyResolution.combine(
            (
                _ModuleImportDependencyResolution.from_candidates(
                    self.resolved_import_bindings(
                        name,
                        import_graph=import_graph,
                        permits_guarded_import=permits_guarded_import,
                    )
                ),
                *(
                    star_import.dependency_resolution(
                        name,
                        source_file_path=self.file_path,
                        import_graph=import_graph,
                    )
                    for star_import in self.star_import_projections
                    if permits_guarded_import or not star_import.scope.is_guarded
                ),
            )
        )

    @cached_property
    def star_import_projections(self) -> tuple[_ModuleStarImportProjection, ...]:
        return _ModuleStarImportProjection.from_module(self.module)

    def resolved_import_bindings(
        self,
        name: str,
        *,
        import_graph: SourceModuleImportGraph,
        permits_guarded_import: bool = True,
    ) -> tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...]:
        """Resolve every import declaration for one bound name."""

        return tuple(
            (binding, identity)
            for binding in self.import_bindings_by_name.get(name, ())
            if permits_guarded_import or not binding.request.scope.is_guarded
            if (identity := binding.identity(import_graph, self.file_path)) is not None
        )

    def satisfies_import_binding(
        self,
        name: str,
        identity: ModuleImportBindingIdentity,
        required_scope: ModuleImportScope,
        *,
        import_graph: SourceModuleImportGraph,
    ) -> bool:
        """Prove that this module already exposes the required authority."""

        resolution = self.import_dependency_resolution(
            name,
            import_graph=import_graph,
        )
        return (
            name in self.top_level_names
            and identity.is_destination_declaration(
                import_graph,
                destination_path=self.file_path,
                bound_name=name,
            )
        ) or (
            (not resolution.is_ambiguous or resolution.is_dotted_package_family)
            and any(
                available_identity.means_same_object(identity)
                and required_scope.is_satisfied_by(binding.request.scope)
                for binding, available_identity in resolution.unique_candidates
            )
        )

    def conflicts_with_import_binding(
        self,
        name: str,
        identity: ModuleImportBindingIdentity,
        *,
        import_graph: SourceModuleImportGraph,
    ) -> bool:
        """Return whether this module already gives the name another meaning."""

        if name in self.top_level_names:
            return not identity.is_destination_declaration(
                import_graph,
                destination_path=self.file_path,
                bound_name=name,
            )
        resolution = self.import_dependency_resolution(
            name,
            import_graph=import_graph,
        )
        if resolution.is_ambiguous and not resolution.is_dotted_package_family:
            return True
        is_dotted_package_target = identity.is_dotted_package_binding(name)
        return any(
            not available_identity.means_same_object(identity)
            and not (
                is_dotted_package_target
                and available_identity.is_dotted_package_binding(name)
            )
            for _, available_identity in resolution.unique_candidates
        )

    @cached_property
    def available_names(self) -> frozenset[str]:
        return frozenset(
            (
                *self.top_level_names,
                *self.import_sources_by_name,
                *_AVAILABLE_WITHOUT_IMPORT,
            )
        )

    @cached_property
    def optional_import_blocks(self) -> tuple[ModuleOptionalImportBlock, ...]:
        """Top-level `try: import ... except ImportError: ...` optional dependency blocks."""

        return tuple(
            block
            for statement in self.module.body
            if (
                block := ModuleOptionalImportBlock.from_statement(
                    self.source,
                    statement,
                )
            )
            is not None
        )

    @cached_property
    def optional_import_blocks_by_name(
        self,
    ) -> dict[str, tuple[ModuleOptionalImportBlock, ...]]:
        blocks_by_name: dict[str, list[ModuleOptionalImportBlock]] = defaultdict(list)
        for block in self.optional_import_blocks:
            for name in block.bound_names:
                blocks_by_name[name].append(block)
        return {name: tuple(items) for name, items in blocks_by_name.items()}

    def optional_import_block_for_name(
        self, name: str
    ) -> ModuleOptionalImportBlock | None:
        """Return the sole unambiguous optional-import block binding `name`, if any."""

        if name in self.top_level_names or name in self.import_bindings_by_name:
            return None
        blocks = self.optional_import_blocks_by_name.get(name, ())
        return blocks[0] if len(blocks) == 1 else None

    def has_equivalent_optional_import_block(
        self, candidate: ModuleOptionalImportBlock
    ) -> bool:
        """Whether this module already declares the same optional-import block."""

        target_dump = candidate.normalized_ast_dump
        return any(
            existing.normalized_ast_dump == target_dump
            for existing in self.optional_import_blocks
        )

    @cached_property
    def explicit_names(self) -> frozenset[str]:
        """Names whose meaning is declared by this module."""

        return (
            self.top_level_names
            | frozenset(self.import_bindings_by_name)
            | frozenset(self.optional_import_blocks_by_name)
        )

    @cached_property
    def unshadowed_builtin_names(self) -> frozenset[str]:
        """Builtin names retaining their interpreter-provided meaning."""

        return frozenset(dir(builtins)) - self.explicit_names

    @cached_property
    def implicit_module_names(self) -> frozenset[str]:
        """Module-context names whose values change across module boundaries."""

        return _PYTHON_RUNTIME_GLOBAL_NAMES - self.explicit_names

    @cached_property
    def explicit_reexport_bound_names(self) -> frozenset[str]:
        """Return bindings whose same-name alias declares a public re-export."""

        return frozenset(
            alias.name
            for statement in self.module.body
            if isinstance(statement, (ast.Import, ast.ImportFrom))
            for alias in statement.names
            if ImportAlias.from_alias(alias).declares_reexport
        )

    def referenced_names_excluding_statements(
        self,
        excluded_indices: frozenset[int],
        candidate_names: Iterable[str],
    ) -> frozenset[str]:
        """Conservatively retain names referenced outside `excluded_indices`."""

        candidates = frozenset(candidate_names)
        if not candidates:
            return frozenset()
        retained_statements = [
            statement
            for stmt_idx, statement in enumerate(self.module.body)
            if stmt_idx not in excluded_indices
        ]
        lexical_names = ModuleLexicalDependencyProjection.from_module(
            self.module
        ).referenced_names_excluding_statements(
            excluded_indices,
            candidates,
        )
        retained_module = ast.Module(body=retained_statements, type_ignores=[])
        public_export = ModulePublicExportSourceAuthority.from_module(retained_module)
        public_export_names = frozenset(
            name
            for name in candidates
            if public_export is not None
            and public_export.name_references(name)
        )
        return lexical_names | public_export_names

    def referenced_names_excluding(
        self,
        excluded_symbol_names: Iterable[str],
        candidate_names: Iterable[str],
        *,
        extra_excluded_statement_ids: frozenset[int] = frozenset(),
    ) -> frozenset[str]:
        """Conservatively retain import bindings referenced outside moved nodes."""

        excluded_names = frozenset(excluded_symbol_names)
        candidates = frozenset(candidate_names)
        if not candidates:
            return frozenset()
        excluded_indices: list[int] = []
        top_level_functions = _top_level_function_names(self.module)
        all_declared = _top_level_declared_symbol_names(self.module)
        declared_before: set[str] = set()
        for stmt_idx, statement in enumerate(self.module.body):
            register_owner = _singledispatch_register_owner(statement)
            companion_owner = _post_def_companion_owner(
                statement, frozenset(declared_before), all_declared
            )
            if (
                id(statement) in extra_excluded_statement_ids
                or (
                    register_owner is not None
                    and register_owner in top_level_functions
                    and register_owner in excluded_names
                )
                or (
                    companion_owner is not None
                    and companion_owner in excluded_names
                )
                or excluded_names.intersection(
                    self.bound_names_for_statement(statement)
                )
            ):
                excluded_indices.append(stmt_idx)
            declared_before.update(self.bound_names_for_statement(statement))
        return self.referenced_names_excluding_statements(
            frozenset(excluded_indices),
            candidates,
        )


@dataclass(frozen=True)
class SourceTopLevelDeclaration(
    SharedRegistryRootBase,
    ABC,
    metaclass=AutoRegisterMeta,
):
    """Registered syntax leaf for one movable module binding."""

    __registry__: ClassVar[dict[str, type[SourceTopLevelDeclaration]]] = {}
    _registry_root = True

    source_path: str
    node: MovableDeclaration

    @classmethod
    def from_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        return single_item(
            tuple(
                declaration
                for declaration_type in REGISTERED_TYPE_LINEAGE.direct_registered_types(
                    cls,
                    registry_base=SourceTopLevelDeclaration,
                )
                for declaration in (
                    declaration_type.from_supported_statement(
                        source_path,
                        statement,
                    ),
                )
                if declaration is not None
            )
        )

    @classmethod
    @abstractmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    def bound_names(self) -> tuple[str, ...]:
        """Every top-level name bound by this declaration, in source order."""

        return (self.name,)

    @abstractmethod
    def name_span(self, source: str) -> SourceTextSpan:
        """Return the exact source span that declares this binding name."""

        raise NotImplementedError

    @property
    def assigned_binding_names(self) -> frozenset[str]:
        """Return binding names introduced through assignment syntax."""

        return frozenset()

    @property
    def destination_boundary(self) -> SourceInsertionBoundary:
        """Return the canonical boundary before this moved declaration."""

        return SourceInsertionBoundary.ONE_BLANK_LINE

    @cached_property
    def source_span(self) -> SourceNodeSpan:
        return SourceNodeSpan(
            self.node,
            decorator_policy=Include,
        )

    @cached_property
    def source_spans(self) -> tuple[SourceNodeSpan, ...]:
        """Contiguous source spans covering this declaration (one unless split by intervening statements)."""

        return (self.source_span,)

    def documented_by(self, following: ast.stmt) -> SourceTopLevelDeclaration:
        """This declaration, extended over the statement after it when that
        statement documents it; a class or function documents itself."""

        return self

    @property
    def statements(self) -> tuple[ast.stmt, ...]:
        """The module statements this declaration consists of."""

        return (self.node,)


@dataclass(frozen=True)
class BlockBoundarySourceTopLevelDeclarationABC(SourceTopLevelDeclaration):
    """Block-level top-level declaration separated by two blank lines at the destination."""

    @property
    def destination_boundary(self) -> SourceInsertionBoundary:
        return SourceInsertionBoundary.TWO_BLANK_LINES


@dataclass(frozen=True)
class NamedSourceTopLevelDeclaration(BlockBoundarySourceTopLevelDeclarationABC):
    """Movable class or function declaration carrying its native name."""

    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        if not isinstance(
            statement,
            ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        ):
            return None
        return cls(source_path=source_path, node=statement)

    @property
    def name(self) -> str:
        return self.node.name

    def name_span(self, source: str) -> SourceTextSpan:
        return NamedDeclarationSourceAuthority(self.node, source).name_span


@dataclass(frozen=True)
class AssignedBindingSourceTopLevelDeclarationABC(SourceTopLevelDeclaration):
    """Top-level declaration whose bound names are introduced through assignment-like syntax."""

    @property
    def assigned_binding_names(self) -> frozenset[str]:
        return frozenset(self.bound_names)


@dataclass(frozen=True)
class DocumentableAssignmentDeclarationABC(AssignedBindingSourceTopLevelDeclarationABC):
    """Assignment-form declaration that may carry a trailing attribute docstring."""

    def documented_by(self, following: ast.stmt) -> SourceTopLevelDeclaration:
        if not is_docstring_statement(following):
            return self
        return DocumentedAssignedSourceTopLevelDeclaration(
            source_path=self.source_path,
            node=self.node,
            declaration=self,
            docstring=cast(ast.Expr, following),
        )


@dataclass(frozen=True)
class AssignedSourceTopLevelDeclaration(DocumentableAssignmentDeclarationABC):
    """Movable direct-name assignment declaration."""

    node: ast.Assign | ast.AnnAssign

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        if SingleAssignmentAndValueNameProjection(statement).pair is None:
            return None
        return cls(
            source_path=source_path,
            node=cast(ast.Assign | ast.AnnAssign, statement),
        )

    @property
    def name(self) -> str:
        return SingleAssignmentAndValueNameProjection(self.node).required_name

    def name_span(self, source: str) -> SourceTextSpan:
        target = (
            self.node.targets[0]
            if isinstance(self.node, ast.Assign)
            else self.node.target
        )
        if not isinstance(target, ast.Name):
            raise ValueError("Assigned declaration does not have one direct name")
        return SourceTextSpan.from_offsets(
            SourceTextGeometry(source).required_node_offsets(target)
        )


def _unpacked_target_names(target: ast.expr) -> tuple[str, ...] | None:
    """Return flattened leaf binding names for a tuple/list unpacking target."""

    if not isinstance(target, ast.Tuple | ast.List) or not target.elts:
        return None
    names: list[str] = []
    stack: list[ast.expr] = list(reversed(target.elts))
    while stack:
        current = stack.pop()
        if isinstance(current, ast.Name):
            names.append(current.id)
        elif isinstance(current, ast.Tuple | ast.List) and current.elts:
            stack.extend(reversed(current.elts))
        else:
            return None
    if len(set(names)) != len(names):
        return None
    return tuple(names)


@dataclass(frozen=True)
class MultiNameSourceTopLevelDeclarationABC(AssignedBindingSourceTopLevelDeclarationABC):
    """Movable top-level declaration binding one or more module names as an atomic unit."""

    declared_names: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.declared_names[0]

    @property
    def bound_names(self) -> tuple[str, ...]:
        return self.declared_names

    def name_span(self, source: str) -> SourceTextSpan:
        del source
        raise ValueError(
            f"{type(self).__name__} {self.declared_names!r} does not have a single rename target span"
        )


@dataclass(frozen=True)
class UnpackedAssignedSourceTopLevelDeclaration(
    DocumentableAssignmentDeclarationABC,
    MultiNameSourceTopLevelDeclarationABC,
):
    """Movable tuple/list unpacking assignment binding multiple module constants."""

    node: ast.Assign

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return None
        names = _unpacked_target_names(statement.targets[0])
        if names is None:
            return None
        return cls(
            source_path=source_path,
            node=statement,
            declared_names=names,
        )


class _ConditionalBranchStatementProbe(ShallowAstNodeProbe):
    """Whether every statement in a top-level conditional branch is a pure declaration."""

    def __init__(self) -> None:
        self.allowed = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node
        self.allowed = True

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.allowed = True

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.allowed = True

    def visit_Assign(self, node: ast.Assign) -> None:
        del node
        self.allowed = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        del node
        self.allowed = True

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        del node
        self.allowed = True

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self.allowed = True

    def visit_If(self, node: ast.If) -> None:
        self.allowed = _all_conditional_branch_declarations(
            (*node.body, *node.orelse)
        )


def _all_conditional_branch_declarations(statements: Iterable[ast.stmt]) -> bool:
    for stmt in statements:
        probe = _ConditionalBranchStatementProbe()
        probe.visit(stmt)
        if not probe.allowed:
            return False
    return True


class _ConditionalDeclarationProbe(ShallowAstNodeProbe):
    """Match a movable top-level `if ...: ... else: ...` declaration block."""

    def __init__(self) -> None:
        self._matched: tuple[ast.If, tuple[str, ...]] | None = None

    def matched_conditional(self) -> tuple[ast.If, tuple[str, ...]] | None:
        return self._matched

    def visit_If(self, node: ast.If) -> None:
        if (
            ExpressionReference.decoded(node.test).terminal_name == "TYPE_CHECKING"
            or is_script_guard(node)
        ):
            return
        if not _all_conditional_branch_declarations((*node.body, *node.orelse)):
            return
        bound = tuple(dict.fromkeys(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((node,))))
        if not bound or "__all__" in bound:
            return
        self._matched = (node, bound)


@dataclass(frozen=True)
class ConditionalSourceTopLevelDeclaration(
    BlockBoundarySourceTopLevelDeclarationABC,
    MultiNameSourceTopLevelDeclarationABC,
):
    """Movable top-level `if ...: ... else: ...` block binding module declarations
    (such as platform/feature-gated functions or constants)."""

    node: ast.If

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        probe = _ConditionalDeclarationProbe()
        probe.visit(statement)
        matched = probe.matched_conditional()
        if matched is None:
            return None
        if_node, bound_names = matched
        return cls(
            source_path=source_path,
            node=if_node,
            declared_names=bound_names,
        )


@dataclass(frozen=True)
class TypeAliasSourceTopLevelDeclaration(AssignedBindingSourceTopLevelDeclarationABC):
    """Movable ``type Name = ...`` alias (PEP 695)."""

    node: ast.TypeAlias

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        if not isinstance(statement, ast.TypeAlias):
            return None
        return cls(source_path=source_path, node=statement)

    @property
    def name(self) -> str:
        return self.node.name.id

    def name_span(self, source: str) -> SourceTextSpan:
        return SourceTextSpan.from_offsets(
            SourceTextGeometry(source).required_node_offsets(self.node.name)
        )


@dataclass(frozen=True)
class AnnotatedSourceTopLevelDeclaration(AssignedBindingSourceTopLevelDeclarationABC):
    """``name: Type`` with no value. It binds nothing until code assigns the name (a
    ``global`` rebinding in an initializer, say), but it is the module's
    declaration of the name and its type, and moves with the code that assigns it."""

    node: ast.AnnAssign

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        if not (
            isinstance(statement, ast.AnnAssign)
            and not optional_values(statement)
            and isinstance(statement.target, ast.Name)
        ):
            return None
        return cls(source_path=source_path, node=statement)

    @property
    def name(self) -> str:
        return cast(ast.Name, self.node.target).id

    def name_span(self, source: str) -> SourceTextSpan:
        return SourceTextSpan.from_offsets(
            SourceTextGeometry(source).required_node_offsets(self.node.target)
        )


@dataclass(frozen=True)
class WrappedSourceTopLevelDeclaration(SourceTopLevelDeclaration):
    """A top-level declaration extended with companion statements that move with it."""

    declaration: SourceTopLevelDeclaration

    @classmethod
    def from_supported_statement(
        cls,
        source_path: str,
        statement: ast.stmt,
    ) -> SourceTopLevelDeclaration | None:
        """Wrapped declarations span multiple statements; `SourceTopLevelDeclarationIndex` builds them."""

        return None

    @property
    def name(self) -> str:
        return self.declaration.name

    @property
    def bound_names(self) -> tuple[str, ...]:
        return self.declaration.bound_names

    def name_span(self, source: str) -> SourceTextSpan:
        return self.declaration.name_span(source)

    @property
    def assigned_binding_names(self) -> frozenset[str]:
        return self.declaration.assigned_binding_names

    @property
    def destination_boundary(self) -> SourceInsertionBoundary:
        return self.declaration.destination_boundary


@dataclass(frozen=True)
class DocumentedAssignedSourceTopLevelDeclaration(WrappedSourceTopLevelDeclaration):
    """An assignment and the attribute docstring under it, which moves with it."""

    docstring: ast.Expr

    @cached_property
    def source_span(self) -> SourceNodeSpan:
        return ExtendedNodeSpan(
            self.node,
            decorator_policy=Include,
            through=self.docstring,
        )

    @property
    def statements(self) -> tuple[ast.stmt, ...]:
        return (*self.declaration.statements, self.docstring)


@dataclass(frozen=True)
class CompanionStatementsSourceTopLevelDeclaration(WrappedSourceTopLevelDeclaration):
    """A top-level declaration together with non-binding companion statements that move with it."""

    companions: tuple[ast.stmt, ...]
    statement_runs: tuple[tuple[ast.stmt, ...], ...]

    @cached_property
    def source_span(self) -> SourceNodeSpan:
        return ExtendedNodeSpan(
            self.node,
            decorator_policy=Include,
            through=self.companions[-1],
        )

    @cached_property
    def source_spans(self) -> tuple[SourceNodeSpan, ...]:
        return tuple(
            SourceNodeSpan(run[0], decorator_policy=Include)
            if len(run) == 1
            else ExtendedNodeSpan(run[0], decorator_policy=Include, through=run[-1])
            for run in self.statement_runs
        )

    @property
    def statements(self) -> tuple[ast.stmt, ...]:
        return (*self.declaration.statements, *self.companions)


@dataclass(frozen=True)
class SingledispatchSourceTopLevelDeclaration(CompanionStatementsSourceTopLevelDeclaration):
    """A `@singledispatch` function together with its `@name.register(...) def _(...)` overloads."""

    @property
    def handlers(self) -> tuple[ast.stmt, ...]:
        return self.companions


@dataclass(frozen=True)
class CarryingSourceTopLevelDeclaration(WrappedSourceTopLevelDeclaration):
    """A declaration and the statements right after it that bind nothing, which a
    whole module's move carries with it: an `assert` on the constant above it, a
    registration call. They run where the declaration does, after it."""

    carried: tuple[ast.stmt, ...]

    @cached_property
    def source_span(self) -> SourceNodeSpan:
        return ExtendedNodeSpan(self.node, decorator_policy=Include, through=self.carried[-1])

    @cached_property
    def source_spans(self) -> tuple[SourceNodeSpan, ...]:
        base_spans = self.declaration.source_spans
        last_span = base_spans[-1]
        extended_last = ExtendedNodeSpan(
            last_span.node,
            decorator_policy=Include,
            through=self.carried[-1],
        )
        return (*base_spans[:-1], extended_last)

    @property
    def statements(self) -> tuple[ast.stmt, ...]:
        return (*self.declaration.statements, *self.carried)


def _top_level_function_names(module: ast.Module) -> frozenset[str]:
    return frozenset(
        statement.name
        for statement in module.body
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        and statement.name != "_"
    )


def _top_level_declared_symbol_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for statement in module.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        names.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)))
    names.discard("_")
    return frozenset(names)


def _root_callee_identifier(expr: ast.expr) -> str | None:
    current: ast.expr = expr
    while isinstance(current, ast.Call):
        current = current.func
    while isinstance(current, ast.Attribute):
        current = current.value
    return current.id if isinstance(current, ast.Name) else None


def _post_def_companion_owner(
    statement: ast.stmt,
    declared_before: frozenset[str],
    all_declared: frozenset[str],
) -> str | None:
    """Return the owning top-level declaration name for a post-def attachment or
    registration statement that moves with that declaration:
    - `<owner>.<attr> = <expr>` where `<owner>` was declared above, or
    - `<external_reg>(...)(<owner>)` / `<external_reg>(<owner>, ...)` where the
      root callee is not locally declared and every referenced local symbol was
      declared above."""

    match statement:
        case ast.Assign(
            targets=[ast.Attribute(value=ast.Name(id=owner))],
        ) if owner in declared_before:
            return owner
        case ast.Expr(value=ast.Call() as call):
            root_callee = _root_callee_identifier(call.func)
            if root_callee is None or root_callee in all_declared:
                return None
            local_refs = frozenset(
                node.id
                for node in ast.walk(call)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id in all_declared
            )
            if not local_refs or not (local_refs <= declared_before):
                return None
            if (
                isinstance(call.func, ast.Call)
                and len(call.args) == 1
                and not call.keywords
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in declared_before
            ):
                return call.args[0].id
            if len(local_refs) == 1:
                return next(iter(local_refs))
            if (
                call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in declared_before
            ):
                return call.args[0].id
            return None
        case _:
            return None


def _register_decorator_owner(decorator: ast.expr) -> str | None:
    match decorator:
        case (
            ast.Attribute(value=ast.Name(id=owner), attr="register")
            | ast.Call(func=ast.Attribute(value=ast.Name(id=owner), attr="register"))
        ) if owner != "_":
            return owner
        case _:
            return None


def _is_owned_singledispatch_handler(
    statement: ast.stmt,
    top_level_functions: frozenset[str],
) -> bool:
    owner = _singledispatch_register_owner(statement)
    return owner is not None and owner in top_level_functions


def _any_singledispatch_register_owner(statement: ast.stmt) -> str | None:
    """Return `owner` when `statement` is a top-level function decorated with `@owner.register(...)`."""

    if not (
        isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        and statement.decorator_list
    ):
        return None
    owners = {
        owner
        for dec in statement.decorator_list
        if (owner := _register_decorator_owner(dec)) is not None
    }
    if len(owners) != 1:
        return None
    return next(iter(owners))


def _singledispatch_register_owner(statement: ast.stmt) -> str | None:
    """Return `owner` when `statement` is `@owner.register(...) def _(...)`."""

    if not (
        isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        and statement.name == "_"
        and statement.decorator_list
    ):
        return None
    return _any_singledispatch_register_owner(statement)


def _contiguous_statement_runs(
    body: Sequence[ast.stmt],
    selected: Sequence[ast.stmt],
) -> tuple[tuple[ast.stmt, ...], ...]:
    selected_ids = {id(statement) for statement in selected}
    runs: list[tuple[ast.stmt, ...]] = []
    current: list[ast.stmt] = []
    for statement in body:
        if id(statement) in selected_ids:
            current.append(statement)
        elif current:
            runs.append(tuple(current))
            current = []
    if current:
        runs.append(tuple(current))
    return tuple(runs)


def _is_main_guard_operand_pair(left: ast.expr, right: ast.expr) -> bool:
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    )


def is_script_guard(statement: ast.stmt) -> bool:
    """`if __name__ == "__main__":`, what running the module as a script does."""

    test = statement.test if isinstance(statement, ast.If) else None
    if not isinstance(test, ast.Compare):
        return False
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    return _is_main_guard_operand_pair(
        test.left, test.comparators[0]
    ) or _is_main_guard_operand_pair(test.comparators[0], test.left)


def stays_in_shell(statement: ast.stmt, *, first: bool) -> bool:
    """What a module emptied of its declarations may still hold and dissolve: its
    imports (guarded by a bare `if` included), a script guard, its docstring and
    `__all__`. Anything else would stop running once nothing imports the shell."""

    if isinstance(statement, (ast.Import, ast.ImportFrom)) or is_script_guard(statement):
        return True
    if first and isinstance(statement, ast.Expr) and isinstance(
        statement.value, ast.Constant
    ) and isinstance(statement.value.value, str):
        return True
    if isinstance(statement, ast.Assign) and all(
        isinstance(target, ast.Name) and target.id == "__all__"
        for target in statement.targets
    ):
        return True
    if ModuleOptionalImportBlock.is_optional_import_statement(statement):
        return True
    return (
        isinstance(statement, ast.If)
        and not statement.orelse
        and all(isinstance(inner, ast.Import | ast.ImportFrom) for inner in statement.body)
    )


def _carried_statement(statement: ast.stmt) -> bool:
    """What a whole module's move carries with the declaration before it: an `assert`
    or a bare call (`register(Name)`). A script guard, an import or a binding stays."""

    return isinstance(statement, ast.Assert) or (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
    )


@dataclass(frozen=True)
class SourceTopLevelDeclarationIndex(ParsedModuleFact):
    """Movable declarations derived from one module's lexical bindings. Held by the
    parse (`parsed.fact(SourceTopLevelDeclarationIndex)`), so an unchanged module is
    indexed once per plan, not once per question."""

    source_path: str
    module: ast.Module

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> SourceTopLevelDeclarationIndex:
        return cls(parsed_module.file_path, parsed_module.module)

    @cached_property
    def _singledispatch_handlers_by_owner(self) -> dict[str, tuple[ast.stmt, ...]]:
        top_level_functions = _top_level_function_names(self.module)
        grouped: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            owner = _singledispatch_register_owner(statement)
            if owner is not None and owner in top_level_functions:
                grouped.setdefault(owner, []).append(statement)
        return {owner: tuple(stmts) for owner, stmts in grouped.items()}

    @cached_property
    def _post_def_companions_by_owner(self) -> dict[str, tuple[ast.stmt, ...]]:
        all_declared = _top_level_declared_symbol_names(self.module)
        declared_before: set[str] = set()
        grouped: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            owner = _post_def_companion_owner(
                statement, frozenset(declared_before), all_declared
            )
            if owner is not None:
                grouped.setdefault(owner, []).append(statement)
            declared_before.update(
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,))
            )
        return {owner: tuple(stmts) for owner, stmts in grouped.items()}

    @cached_property
    def _claimed_companion_ids(self) -> frozenset[int]:
        return frozenset(
            id(stmt)
            for mapping in (
                self._singledispatch_handlers_by_owner,
                self._post_def_companions_by_owner,
            )
            for stmts in mapping.values()
            for stmt in stmts
        )

    @cached_property
    def declarations(self) -> tuple[SourceTopLevelDeclaration, ...]:
        body = self.module.body
        handlers_by_owner = self._singledispatch_handlers_by_owner
        companions_by_owner = self._post_def_companions_by_owner
        carried_companion_ids = self._claimed_companion_ids
        type_checking_guard_ids = {
            id(guard)
            for guard in TypeCheckingGuardProjection.from_module(self.module).guards
        }
        result: list[SourceTopLevelDeclaration] = []
        for statement, following in zip(body, (*body[1:], ast.Pass())):
            if id(statement) in carried_companion_ids or id(statement) in type_checking_guard_ids:
                continue
            declaration = SourceTopLevelDeclaration.from_statement(
                self.source_path,
                statement,
            )
            if declaration is None:
                continue
            declaration = declaration.documented_by(following)
            handlers = handlers_by_owner.get(declaration.name, ())
            post_def = companions_by_owner.get(declaration.name, ())
            if handlers or post_def:
                all_companions = (*handlers, *post_def)
                runs = _contiguous_statement_runs(
                    body,
                    (*declaration.statements, *all_companions),
                )
                wrapper_cls: type[CompanionStatementsSourceTopLevelDeclaration] = (
                    SingledispatchSourceTopLevelDeclaration
                    if handlers
                    else CompanionStatementsSourceTopLevelDeclaration
                )
                declaration = wrapper_cls(
                    source_path=self.source_path,
                    node=declaration.node,
                    declaration=declaration,
                    companions=all_companions,
                    statement_runs=runs,
                )
            result.append(declaration)
        return tuple(result)

    @cached_property
    def declarations_by_name(
        self,
    ) -> dict[str, tuple[SourceTopLevelDeclaration, ...]]:
        declarations: dict[str, list[SourceTopLevelDeclaration]] = {}
        for declaration in self.declarations:
            for bound_name in declaration.bound_names:
                declarations.setdefault(bound_name, []).append(declaration)
        return {
            name: tuple(named_declarations)
            for name, named_declarations in declarations.items()
        }

    @cached_property
    def binding_statements_by_name(self) -> dict[str, tuple[ast.stmt, ...]]:
        carried_handler_ids = {
            id(stmt)
            for stmts in self._singledispatch_handlers_by_owner.values()
            for stmt in stmts
        }
        statements: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            if id(statement) in carried_handler_ids:
                continue
            for name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)):
                statements.setdefault(name, []).append(statement)
        return {
            name: tuple(binding_statements)
            for name, binding_statements in statements.items()
        }

    def declaration_if_unambiguous(
        self,
        name: str,
    ) -> SourceTopLevelDeclaration | None:
        declarations = self.declarations_by_name.get(name, ())
        if len(declarations) != 1:
            return None
        declaration = declarations[0]
        if not all(
            len(self.declarations_by_name.get(bound_name, ())) == 1
            and self.binding_statements_by_name.get(bound_name, ()) == (declaration.node,)
            for bound_name in declaration.bound_names
        ) or not self._occupies_distinct_source_lines(declaration):
            return None
        return declaration

    @cached_property
    def named_singledispatch_handlers_by_owner(
        self,
    ) -> dict[str, tuple[SourceTopLevelDeclaration, ...]]:
        grouped: dict[str, list[SourceTopLevelDeclaration]] = defaultdict(list)
        for candidate in self.declarations:
            owner = _any_singledispatch_register_owner(candidate.node)
            if owner is not None and owner != candidate.name:
                unambiguous = self.declaration_if_unambiguous(candidate.name)
                if unambiguous is not None:
                    grouped[owner].append(unambiguous)
        return {owner: tuple(handlers) for owner, handlers in grouped.items()}

    def stop_boundary_names(
        self,
        stop_at_source_symbols: Iterable[str],
    ) -> frozenset[str]:
        """Expand stopped source symbols to their cycle-convex closure in the
        intra-module declaration graph.

        Any declaration both reachable from and reaching stopped symbols cannot
        move to the destination without forcing source and destination to import
        each other; for one stopped symbol this is identically its declaration
        SCC.
        """

        initial = frozenset(stop_at_source_symbols)
        if not initial:
            return initial
        decl_by_canonical: dict[str, SourceTopLevelDeclaration] = {}
        bound_to_canonical: dict[str, str] = {}
        for candidate in self.declarations:
            unambiguous = self.declaration_if_unambiguous(candidate.name)
            if unambiguous is None:
                continue
            if ModuleLoggerDeclaration.is_logger_declaration_statements(
                unambiguous.statements
            ):
                continue
            canonical = unambiguous.name
            if canonical in decl_by_canonical:
                continue
            decl_by_canonical[canonical] = unambiguous
            for bound_name in unambiguous.bound_names:
                bound_to_canonical[bound_name] = canonical
        seed_nodes = frozenset(
            bound_to_canonical[name] for name in initial if name in bound_to_canonical
        )
        if not seed_nodes:
            return initial
        fwd_edges: dict[str, set[str]] = {name: set() for name in decl_by_canonical}
        rev_edges: dict[str, set[str]] = {name: set() for name in decl_by_canonical}
        named_handlers = self.named_singledispatch_handlers_by_owner
        for canonical, declaration in decl_by_canonical.items():
            for dep_name in DeclarationDependencyProjection.from_declarations(
                declaration.statements
            ).names:
                target = bound_to_canonical.get(dep_name)
                if target is not None and target != canonical:
                    fwd_edges[canonical].add(target)
                    rev_edges[target].add(canonical)
            for handler in named_handlers.get(canonical, ()):
                target = bound_to_canonical.get(handler.name)
                if target is not None and target != canonical:
                    fwd_edges[canonical].add(target)
                    rev_edges[target].add(canonical)

        def _reachable(
            seeds: frozenset[str],
            adjacency: Mapping[str, set[str]],
        ) -> frozenset[str]:
            visited = set(seeds)
            queue = deque(seeds)
            while queue:
                current = queue.popleft()
                for neighbor in adjacency[current]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            return frozenset(visited)

        closed_nodes = _reachable(seed_nodes, fwd_edges) & _reachable(
            seed_nodes, rev_edges
        )
        expanded = set(initial)
        for node in closed_nodes:
            expanded.update(decl_by_canonical[node].bound_names)
        return frozenset(expanded)

    def _occupies_distinct_source_lines(
        self,
        declaration: SourceTopLevelDeclaration,
    ) -> bool:
        own_ids = {id(own) for own in declaration.statements}
        return all(
            id(statement) in own_ids
            or all(
                (statement.end_lineno or statement.lineno) < span.start_line
                or statement.lineno > span.end_line
                for span in declaration.source_spans
            )
            for statement in self.module.body
        )

    def required_declaration(self, name: str) -> SourceTopLevelDeclaration:
        if "." in name:
            raise ValueError(
                "Top-level declaration lookup requires a module-level name; "
                f"got {name!r}"
            )
        declaration = self.declaration_if_unambiguous(name)
        if declaration is None:
            raise ValueError(
                "Top-level declaration lookup requires one unambiguous movable "
                f"top-level declaration for {name!r}"
            )
        return declaration

    def carrying(self, declaration: SourceTopLevelDeclaration) -> SourceTopLevelDeclaration:
        """`declaration` with the run of carried statements right after it, if any."""

        body = self.module.body
        claimed = self._claimed_companion_ids
        last = declaration.statements[-1]
        after = next(index for index, statement in enumerate(body) if statement is last) + 1
        carried = tuple(
            takewhile(
                lambda stmt: _carried_statement(stmt) and id(stmt) not in claimed,
                body[after:],
            )
        )
        if not carried:
            return declaration
        return CarryingSourceTopLevelDeclaration(
            source_path=self.source_path,
            node=declaration.node,
            declaration=declaration,
            carried=carried,
        )

    def required_declarations(
        self,
        names: Iterable[str],
    ) -> tuple[SourceTopLevelDeclaration, ...]:
        requested_names = tuple(names)
        if len(set(requested_names)) != len(requested_names):
            raise ValueError(
                "Module symbol move requires unique top-level declaration names"
            )
        return tuple(
            dict.fromkeys(self.required_declaration(name) for name in requested_names)
        )


_OPTIONAL_IMPORT_ERROR_NAMES = frozenset(("ImportError", "ModuleNotFoundError"))


class _OptionalImportErrorNameVisitor(ast.NodeVisitor):
    """Accept a single `ImportError` / `ModuleNotFoundError` name expression."""

    def __init__(self) -> None:
        self.valid = False

    def visit_Name(self, node: ast.Name) -> None:
        self.valid = node.id in _OPTIONAL_IMPORT_ERROR_NAMES


class _OptionalImportHandlerTypeVisitor(_OptionalImportErrorNameVisitor):
    """Accept `ImportError`, `ModuleNotFoundError`, or a non-empty tuple of them."""

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        for handler_type in exception_types(node):
            self.visit(handler_type)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not node.elts:
            return
        for element in node.elts:
            check = _OptionalImportErrorNameVisitor()
            check.visit(element)
            if not check.valid:
                return
        self.valid = True


class _OptionalImportBranchStmtVisitor(ast.NodeVisitor):
    """Classify one statement inside an optional `try: import ...` block."""

    def __init__(self) -> None:
        self.permitted = False
        self.is_import = False

    def visit_Import(self, node: ast.Import) -> None:
        self.is_import = True
        self.permitted = all(alias.name != "*" for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.is_import = True
        self.permitted = node.level == 0 and all(
            alias.name != "*" for alias in node.names
        )

    def _permit(self, node: ast.stmt) -> None:
        del node
        self.permitted = True

    visit_Assign = _permit
    visit_AnnAssign = _permit
    visit_FunctionDef = _permit
    visit_AsyncFunctionDef = _permit
    visit_ClassDef = _permit
    visit_Pass = _permit


class _OptionalImportTryVisitor(ast.NodeVisitor):
    """Capture a top-level `ast.Try` statement without descending into children."""

    def __init__(self) -> None:
        self.try_stmt: ast.Try | None = None

    def visit_Try(self, node: ast.Try) -> None:
        self.try_stmt = node


def _catches_import_error_only(handler: ast.ExceptHandler) -> bool:
    """Whether an `except` clause catches only `ImportError` / `ModuleNotFoundError`."""

    visitor = _OptionalImportHandlerTypeVisitor()
    visitor.visit(handler)
    return visitor.valid


def _inspect_optional_import_branch_stmt(statement: ast.stmt) -> tuple[bool, bool]:
    """Return `(permitted, is_import)` for one statement in a `try`/`except`/`else` branch."""

    visitor = _OptionalImportBranchStmtVisitor()
    visitor.visit(statement)
    return visitor.permitted, visitor.is_import


@dataclass(frozen=True)
class ModuleOptionalImportBlock:
    """One self-contained top-level `try: import ... except ImportError: ...` block."""

    statement: ast.Try
    bound_names: tuple[str, ...]
    source_text: str
    start_line: int
    end_line: int

    @cached_property
    def normalized_ast_dump(self) -> str:
        return ast.dump(self.statement, include_attributes=False)

    def deletion_replacement(self, file_path: str, *, rationale: str) -> SourceSpanDeletion:
        return SourceSpanDeletion(
            file_path=file_path,
            span=SourceLineSpan(self.start_line, self.end_line),
            rationale=rationale
            or f"Remove optional import block for {self.bound_names!r}.",
        )

    @classmethod
    def _matching_try_and_names(
        cls,
        statement: ast.stmt,
    ) -> tuple[ast.Try, tuple[str, ...]] | None:
        matcher = _OptionalImportTryVisitor()
        matcher.visit(statement)
        try_stmt = matcher.try_stmt
        if try_stmt is None or not try_stmt.handlers or try_stmt.finalbody:
            return None
        body_checks = tuple(
            _inspect_optional_import_branch_stmt(inner) for inner in try_stmt.body
        )
        if not any(is_import for _, is_import in body_checks) or not all(
            permitted for permitted, _ in body_checks
        ):
            return None
        if not all(
            _catches_import_error_only(handler) for handler in try_stmt.handlers
        ):
            return None
        other_statements = (
            *(inner for handler in try_stmt.handlers for inner in handler.body),
            *try_stmt.orelse,
        )
        if not all(
            _inspect_optional_import_branch_stmt(inner)[0]
            for inner in other_statements
        ):
            return None
        branch_statements = (*try_stmt.body, *other_statements)
        bound_names = tuple(
            dict.fromkeys(
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(branch_statements)
            )
        )
        if not bound_names:
            return None
        dependency_names = DeclarationDependencyProjection.from_declarations(
            (try_stmt,)
        ).names
        unresolved = (
            dependency_names - frozenset(bound_names) - _AVAILABLE_WITHOUT_IMPORT
        )
        if unresolved:
            return None
        return try_stmt, bound_names

    @classmethod
    def is_optional_import_statement(cls, statement: ast.stmt) -> bool:
        return cls._matching_try_and_names(statement) is not None

    @classmethod
    def from_statement(
        cls,
        source: str,
        statement: ast.stmt,
    ) -> ModuleOptionalImportBlock | None:
        matched = cls._matching_try_and_names(statement)
        if matched is None:
            return None
        try_stmt, bound_names = matched
        node_span = SourceNodeSpan(try_stmt)
        if source:
            geometry = SourceTextGeometry(source=source)
            start_offset, end_offset = geometry.node_span_offsets(node_span)
            block_source = source[start_offset:end_offset].strip("\n")
        else:
            block_source = ast.unparse(try_stmt)
        return cls(
            statement=try_stmt,
            bound_names=bound_names,
            source_text=block_source,
            start_line=node_span.start_line,
            end_line=node_span.end_line,
        )


_OPTIONAL_IMPORT_HELPER_NAMES: frozenset[str] = frozenset(
    {
        "optional_import_placeholder",
        "optional_import",
        "import_optional",
        "lazy_import",
    }
)


class _SingleBindingAssignProbe(ShallowAstNodeProbe):
    """Extract `(bound_name, value)` from a single-name `Assign` or `AnnAssign`."""

    def __init__(self) -> None:
        self._matched: tuple[str, ast.expr] | None = None

    def matched_binding(self) -> tuple[str, ast.expr] | None:
        return self._matched

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = ExpressionReference.decoded(node.targets[0]).identifier
        if name is not None:
            self._matched = (name, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if name is None:
            return
        for value in optional_values(node):
            self._matched = (name, value)


class _OptionalImportCallProbe(ShallowAstNodeProbe):
    """Match pure literal calls to an optional-import helper (`optional_import_placeholder('cupy')`, etc.)."""

    def __init__(self) -> None:
        self.helper_name = ""
        self.is_module_attr = False
        self.call_source = ""
        self._seen_constant = False

    def visit_Constant(self, node: ast.Constant) -> None:
        del node
        self._seen_constant = True

    def _is_constant_expr(self, expr: ast.expr) -> bool:
        self._seen_constant = False
        self.visit(expr)
        return self._seen_constant

    def visit_Call(self, node: ast.Call) -> None:
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if chain is None or not node.args:
            return
        if len(chain) == 1 and chain[0] in _OPTIONAL_IMPORT_HELPER_NAMES:
            helper_name = chain[0]
            is_module_attr = False
        elif len(chain) == 2 and chain[1] in _OPTIONAL_IMPORT_HELPER_NAMES:
            helper_name = chain[0]
            is_module_attr = True
        else:
            return
        if not all(self._is_constant_expr(arg) for arg in node.args):
            return
        keywords = CallKeywords.of(node.keywords)
        if keywords.splats:
            return
        if not all(self._is_constant_expr(entry.value) for entry in keywords.named):
            return
        self.helper_name = helper_name
        self.is_module_attr = is_module_attr
        self.call_source = ast.unparse(node)


@dataclass(frozen=True)
class ModuleLoggerDeclaration:
    """One per-module synthesized binding (`logger = logging.getLogger(__name__)`,
    `getLogger(__name__)`, or `cp = optional_import_placeholder('cupy')`) kept local
    to both source and destination modules on extraction."""

    name: str
    helper_name: str
    required_import_source: str
    declaration_source: str
    is_module_attr_call: bool

    def satisfies(self, required: ModuleLoggerDeclaration) -> bool:
        """Whether an existing destination binding satisfies `required`."""

        if self.declaration_source == required.declaration_source:
            return True
        logger_prefixes = ("import logging", "from logging import getLogger")
        return self.required_import_source.startswith(
            logger_prefixes
        ) and required.required_import_source.startswith(logger_prefixes)

    @staticmethod
    def _call_shape(statements: tuple[ast.stmt, ...]) -> tuple[str, str, bool] | None:
        if len(statements) != 1:
            return None
        statement = statements[0]
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                pass
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if (
                value is not None
            ):
                pass
            case _:
                return None
        match value:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=mod_name), attr="getLogger"),
                args=[ast.Name(id="__name__")],
                keywords=[],
            ):
                return (name, mod_name, True)
            case ast.Call(
                func=ast.Name(id=fn_name),
                args=[ast.Name(id="__name__")],
                keywords=[],
            ):
                return (name, fn_name, False)
            case _:
                return None

    @staticmethod
    def _optional_import_shape(
        statements: tuple[ast.stmt, ...],
    ) -> tuple[str, str, bool, str] | None:
        if len(statements) != 1:
            return None
        assign_probe = _SingleBindingAssignProbe()
        assign_probe.visit(statements[0])
        matched = assign_probe.matched_binding()
        if matched is None:
            return None
        bound_name, assigned_value = matched
        call_probe = _OptionalImportCallProbe()
        call_probe.visit(assigned_value)
        if not call_probe.helper_name:
            return None
        return (
            bound_name,
            call_probe.helper_name,
            call_probe.is_module_attr,
            call_probe.call_source,
        )

    @classmethod
    def is_logger_declaration_statements(
        cls, statements: tuple[ast.stmt, ...]
    ) -> bool:
        return (
            cls._call_shape(statements) is not None
            or cls._optional_import_shape(statements) is not None
        )

    @classmethod
    def from_module_table(
        cls,
        table: ModuleSymbolTable,
        name: str,
        import_graph: SourceModuleImportGraph,
    ) -> ModuleLoggerDeclaration | None:
        statements = table.binding_statements(name)
        shape = cls._call_shape(statements)
        if shape is not None:
            bound_name, helper_name, is_module_attr_call = shape
            binding = table.import_binding_for_dependency(
                helper_name,
                import_graph=import_graph,
                permits_guarded_import=False,
            )
            if binding is None:
                return None
            _import_binding, identity = binding
            if is_module_attr_call:
                if identity.module_name != "logging" or identity.imported_name is not None:
                    return None
                required_import_source = (
                    "import logging"
                    if helper_name == "logging"
                    else f"import logging as {helper_name}"
                )
                declaration_source = f"{bound_name} = {helper_name}.getLogger(__name__)"
            else:
                if identity.module_name != "logging" or identity.imported_name != "getLogger":
                    return None
                required_import_source = (
                    "from logging import getLogger"
                    if helper_name == "getLogger"
                    else f"from logging import getLogger as {helper_name}"
                )
                declaration_source = f"{bound_name} = {helper_name}(__name__)"
            return cls(
                name=bound_name,
                helper_name=helper_name,
                required_import_source=required_import_source,
                declaration_source=declaration_source,
                is_module_attr_call=is_module_attr_call,
            )
        opt_shape = cls._optional_import_shape(statements)
        if opt_shape is None:
            return None
        bound_name, helper_name, is_module_attr_call, call_source = opt_shape
        binding = table.import_binding_for_dependency(
            helper_name,
            import_graph=import_graph,
            permits_guarded_import=False,
        )
        if binding is None:
            return None
        _import_binding, identity = binding
        if is_module_attr_call:
            if identity.imported_name is not None:
                return None
            required_import_source = (
                f"import {identity.module_name}"
                if helper_name == identity.module_name
                else f"import {identity.module_name} as {helper_name}"
            )
        else:
            if identity.imported_name is None:
                return None
            required_import_source = (
                f"from {identity.module_name} import {identity.imported_name}"
                if helper_name == identity.imported_name
                else f"from {identity.module_name} import {identity.imported_name} as {helper_name}"
            )
        return cls(
            name=bound_name,
            helper_name=helper_name,
            required_import_source=required_import_source,
            declaration_source=f"{bound_name} = {call_source}",
            is_module_attr_call=is_module_attr_call,
        )


@dataclass(frozen=True)
class SourceTopLevelSymbolMoveSelection:
    """Exact movable declarations selected from one source module."""

    source_path: str
    requested_declarations: tuple[SourceTopLevelDeclaration, ...]
    declarations: tuple[SourceTopLevelDeclaration, ...]
    takes_whole_module: ClassVar[bool] = False
    """Whether every name the source declares leaves it: the one answer to whether
    a move takes the whole module (`WholeModuleSymbolMoveSelection`)."""

    @property
    def requested_symbol_qualnames(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                name
                for declaration in self.requested_declarations
                for name in declaration.bound_names
            )
        )

    @property
    def symbol_qualnames(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                name
                for declaration in self.declarations
                for name in declaration.bound_names
            )
        )

    @classmethod
    def exact(
        cls,
        source_path: str,
        module: ast.Module,
        symbol_qualnames: Iterable[str],
    ) -> SourceTopLevelSymbolMoveSelection:
        declaration_index = SourceTopLevelDeclarationIndex(
            source_path=source_path,
            module=module,
        )
        names = tuple(symbol_qualnames)
        declarations = declaration_index.required_declarations(names)
        selected_names = frozenset(
            bound_name
            for declaration in declarations
            for bound_name in declaration.bound_names
        )
        if ModuleSymbolTable.declared_names_of(module) <= selected_names:
            return WholeModuleSymbolMoveSelection.of(declaration_index, declarations)
        return cls(
            source_path=source_path,
            requested_declarations=declarations,
            declarations=declarations,
        )

    @classmethod
    def dependency_closure(
        cls,
        source_path: str,
        module: ast.Module,
        root_symbol_qualnames: Iterable[str],
        *,
        stop_at_source_symbols: Iterable[str] = (),
    ) -> SourceTopLevelSymbolMoveSelection:
        """Derive movable transitive source dependencies from semantic roots,
        stopping before any source symbol named in `stop_at_source_symbols`."""

        declaration_index = SourceTopLevelDeclarationIndex(
            source_path=source_path,
            module=module,
        )
        root_selection = cls.exact(
            source_path,
            module,
            root_symbol_qualnames,
        )
        initial_stopped = frozenset(stop_at_source_symbols)
        selected_by_name = {
            bound_name: declaration
            for declaration in root_selection.declarations
            for bound_name in declaration.bound_names
        }
        overlapping_stops = tuple(sorted(initial_stopped & frozenset(selected_by_name)))
        if overlapping_stops:
            raise ValueError(
                "stop_at_source_symbols cannot overlap root_symbol_qualnames: "
                f"{overlapping_stops!r}"
            )
        stopped = (
            declaration_index.stop_boundary_names(initial_stopped)
            if initial_stopped
            else initial_stopped
        )
        cycle_overlapping_stops = tuple(
            sorted((stopped - initial_stopped) & frozenset(selected_by_name))
        )
        if cycle_overlapping_stops:
            raise ValueError(
                f"stop_at_source_symbols {tuple(sorted(initial_stopped))!r} cannot be "
                f"kept in source while moving root_symbol_qualnames "
                f"{cycle_overlapping_stops!r}: they share a declaration cycle or "
                "dependency path that would create a source<->destination import cycle"
            )
        named_register_handlers_by_owner = (
            declaration_index.named_singledispatch_handlers_by_owner
        )
        pending_declarations = deque(root_selection.declarations)
        while pending_declarations:
            declaration = pending_declarations.popleft()
            source_dependencies = tuple(
                name
                for name in sorted(
                    DeclarationDependencyProjection.from_declarations(
                        declaration.statements
                    ).names
                )
                if name not in selected_by_name and name not in stopped
            )
            for name in source_dependencies:
                dependency = declaration_index.declaration_if_unambiguous(name)
                if dependency is None:
                    continue
                if stopped & frozenset(dependency.bound_names):
                    continue
                if ModuleLoggerDeclaration.is_logger_declaration_statements(
                    dependency.statements
                ):
                    continue
                for bound_name in dependency.bound_names:
                    selected_by_name[bound_name] = dependency
                pending_declarations.append(dependency)
            for handler in named_register_handlers_by_owner.get(declaration.name, ()):
                if handler.name not in selected_by_name and not (
                    stopped & frozenset(handler.bound_names)
                ):
                    for bound_name in handler.bound_names:
                        selected_by_name[bound_name] = handler
                    pending_declarations.append(handler)
        return cls(
            source_path=source_path,
            requested_declarations=root_selection.declarations,
            declarations=tuple(
                sorted(
                    dict.fromkeys(selected_by_name.values()),
                    key=lambda declaration: declaration.node.lineno,
                )
            ),
        )


@dataclass(frozen=True)
class MovedTopLevelDeclarationSource(SourceTextGeometry):
    """Exact source block for one moved module-level declaration."""

    declaration: SourceTopLevelDeclaration

    @classmethod
    def from_declaration(
        cls,
        declaration: SourceTopLevelDeclaration,
        source_by_path: Mapping[str, str],
    ) -> MovedTopLevelDeclarationSource:
        return cls(
            declaration=declaration,
            source=source_by_path[declaration.source_path],
        )

    def _start_line_for_span(self, span: SourceNodeSpan) -> int:
        """The span's first line, taking comment lines written directly above it."""
        line = self.node_start_line(span)
        while line > 1 and self.lines[line - 2].lstrip().startswith("#"):
            line -= 1
        return line

    @cached_property
    def ordered_source_chunks(self) -> tuple[tuple[int, str], ...]:
        chunks: list[tuple[int, str]] = []
        for span in self.declaration.source_spans:
            _, end = self.node_span_offsets(span)
            start_line = self._start_line_for_span(span)
            chunks.append(
                (start_line, self.source[self.line_anchor_offset(start_line) : end])
            )
        return tuple(chunks)

    @cached_property
    def moved_source(self) -> str:
        return "\n\n".join(chunk for _start_line, chunk in self.ordered_source_chunks)

    @property
    def name(self) -> str:
        return self.declaration.name

    @property
    def source_start_line(self) -> int:
        """The declaration's first line, taking the comment lines written directly
        above it: a comment about a declaration moves and is deleted with it."""
        return self._start_line_for_span(self.declaration.source_spans[0])

    @property
    def source_end_line(self) -> int:
        return self.declaration.source_spans[-1].end_line

    def deletion_replacements(
        self,
        *,
        rationale: str,
    ) -> tuple[SourceSpanDeletion, ...]:
        source_lines = self.lines
        deletions: list[SourceSpanDeletion] = []
        for span in self.declaration.source_spans:
            deletion_start_line = self._start_line_for_span(span)
            deletion_end_line = span.end_line
            while (
                deletion_start_line > 1
                and not source_lines[deletion_start_line - 2].strip()
            ):
                deletion_start_line -= 1
            while (
                deletion_start_line == 1
                and deletion_end_line < len(source_lines)
                and not source_lines[deletion_end_line].strip()
            ):
                deletion_end_line += 1
            deletions.append(
                SourceSpanDeletion(
                    file_path=self.declaration.source_path,
                    span=SourceLineSpan(deletion_start_line, deletion_end_line),
                    rationale=rationale or f"Remove moved declaration {self.name!r}.",
                )
            )
        return tuple(deletions)


@dataclass(frozen=True)
class WholeModuleSymbolMoveSelection(SourceTopLevelSymbolMoveSelection):
    """A selection taking every name its module declares: the module moves whole, so
    the statements between its declarations that bind nothing move too, each after
    the declaration it follows (`SourceTopLevelDeclarationIndex.carrying`)."""

    takes_whole_module: ClassVar[bool] = True

    @classmethod
    def of(
        cls,
        index: SourceTopLevelDeclarationIndex,
        declarations: tuple[SourceTopLevelDeclaration, ...],
    ) -> WholeModuleSymbolMoveSelection:
        carrying = tuple(map(index.carrying, declarations))
        moving = {id(statement) for declaration in carrying for statement in declaration.statements}
        for position, statement in enumerate(index.module.body):
            if id(statement) not in moving and not stays_in_shell(statement, first=position == 0):
                raise ValueError(
                    f"{index.source_path!r} would keep "
                    f"{ast.unparse(statement).splitlines()[0]!r} at line {statement.lineno} "
                    "once every declaration leaves: it neither moves with one nor "
                    "stays as an import, and nothing would import the module to run it"
                )
        return cls(
            source_path=index.source_path,
            requested_declarations=carrying,
            declarations=carrying,
        )
