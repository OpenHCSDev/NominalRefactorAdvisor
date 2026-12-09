from __future__ import annotations

import ast
import builtins
import os
import re
import tomllib
from abc import (
    ABC,
    abstractmethod,
)
from collections import Counter
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
)
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path, PurePosixPath
from typing import ClassVar, cast

from nominal_refactor_advisor.ast_field_decoders import alias_names
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
    StatementValues,
)
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.declared_family import DeclaredFamily, ForeignAdapter
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME
from nominal_refactor_advisor.ast_tools import (
    ModuleAnnotationEvaluationMode,
    ParsedModule,
    ParsedModuleFact,
)
from nominal_refactor_advisor.module_node_index import (
    ModuleImportStatements,
    ModuleNodeIndex,
)
from nominal_refactor_advisor.codemod_import_bindings import (
    DirectModuleImportBindingIdentity,
    FromModuleImportBindingIdentity,
    ModuleImportBinding,
    ModuleImportBindingIdentity,
)
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.hidden_imports import GuardedImport
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.source_index import SourceFileDigest
from nominal_refactor_advisor.codemod_import_scopes import (
    ModuleImportScope,
    TypeCheckingGuardProjection,
)
from nominal_refactor_advisor.codemod_imports import (
    ImportFromSource,
    ImportLayout,
    ModuleImportInsertionPoint,
    ModuleImportMutation,
    RequestedImportStatement,
)
from nominal_refactor_advisor.codemod_module_declarations import (
    is_script_guard,
    ModuleLoggerDeclaration,
    ModuleOptionalImportBlock,
    stays_in_shell,
    ModuleSymbolTable,
    MovedTopLevelDeclarationSource,
    SourceTopLevelSymbolMoveSelection,
)
from nominal_refactor_advisor.codemod_module_move_reports import (
    ModuleMoveDependencyReport,
    ModuleMoveImportDependency,
    ModuleMoveObstacle,
    ModuleMoveObstacleKind,
    ModuleMoveSourceLocalDependency,
    ModuleMoveSourceLocalDependencyResolution,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_paths import (
    SourceCreationPathAuthority,
    SourcePathResolutionAuthority,
)
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    CasePayloadValueCodec,
    CodemodPayloadRecord,
    OptionalStringPayloadValueCodec,
    PayloadRecordArrayValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodOperationPreflightReport,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import (
    SourcePathPayloadValueCodec,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_semantics import (
    CodemodPreflightStatus,
    CodemodSourceDependencyScope,
)
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceFileCreation,
    SourceFileDeletion,
    SourceInsertion,
    SourceSpanEdit,
    SourceTargetEditor,
    SourceTextGeometry,
    SourceTextSpanReplacement,
    TextFileCarryEnd,
    TextFileChange,
    TextFileEdit,
)
from nominal_refactor_advisor.codemod_spacing import DestinationInsertionSpacing
from nominal_refactor_advisor.declaration_dependencies import (
    DeclarationDependencyProjection,
)
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.lexical_bindings import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ImportBoundNameProjection,
    ImportFromModuleName,
)
from nominal_refactor_advisor.package_walks import (
    _TopLevelClassCollector,
    any_walk_root_may_leave,
    family_walk_roots,
)
from nominal_refactor_advisor.registration_facets import FamilyWalkRoot
from nominal_refactor_advisor.public_exports import (
    CompactModulePublicExportContract,
    ModulePublicExportSourceAuthority,
    lazy_export_table_rewrites,
    module_public_export_contract,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.value_expression import LexicalValueReference


@dataclass(frozen=True, kw_only=True)
class PromoteGuardedImportOperation(RefactorRecipeOperation):
    """Move names out of an ``if TYPE_CHECKING:`` guard into a runtime import.

    A guard that hides no cycle restates nothing but a fear of one; this proves
    against the repository's runtime import graph that the import closes no cycle,
    and refuses (naming the module that reaches back) when it would."""

    module_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    import_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )
    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = (
        CodemodSourceDependencyScope.REPOSITORY
    )

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        source_path = self.required_source_path(context, self.operation_key())
        import_graph = context.module_import_graph
        source_file = import_graph.source_file_for_path(source_path)
        guarded = frozenset(
            alias.name
            for statement in ModuleImportScope.TYPE_CHECKING.import_statements(
                context.module_nodes_by_file_path[source_path]
            )
            if isinstance(statement, ast.ImportFrom)
            and ImportFromModuleName.from_node(statement).source == self.module_name
            for alias in statement.names
        )
        missing = tuple(name for name in self.import_names if name not in guarded)
        imported_module = source_file.module_path_identity.resolve_import_from_module(
            imported_module=self.module_name.lstrip("."),
            level=len(self.module_name) - len(self.module_name.lstrip(".")),
        )
        imported_file = (
            None
            if imported_module is None
            else import_graph.unique_source_file_for_module_name(imported_module)
        )
        cycle = imported_file is not None and import_graph.import_would_create_cycle(
            importing_file_path=source_path,
            imported_file_path=imported_file.file_path,
        )
        message = (
            f"{self.import_names!r} are not guarded imports of {self.module_name!r}: "
            f"{missing!r}"
            if missing
            else f"{imported_module!r} already imports {source_file.module_name!r} at "
            "runtime; the guard hides a cycle, so move the declaration instead"
            if cycle
            else "The guarded import closes no runtime import cycle"
        )
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=(
                    CodemodPreflightStatus.FAILED
                    if missing or cycle
                    else CodemodPreflightStatus.PASSED
                ),
                message=message,
                detail=PromotedGuardedImportReport(
                    file_path=source_path,
                    module_name=self.module_name,
                    import_names=self.import_names,
                ),
                needs=(
                    (NeededInput.OPERATION,)
                    if missing
                    else (NeededInput.SOURCE_CHANGE,)
                    if cycle
                    else ()
                ),
            ),
        )

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ModuleImportMutation, ...]:
        source_path = self.required_source_path(context, self.operation_key())
        rationale = self.rationale or (
            f"Import {self.import_names!r} from {self.module_name!r} at runtime."
        )
        return GuardedImport.promotion_edits(
            source_path, self.module_name, self.import_names, rationale
        )


@dataclass(frozen=True)
class PromotedGuardedImportReport(DataclassJsonReport):
    """Which guarded names a promotion moves to runtime."""

    file_path: str
    module_name: str
    import_names: tuple[str, ...]


@dataclass(frozen=True)
class FilesReachingModule:
    """The parsed files that can reach one module, for every pass over its consumers.

    A file that imports, binds, reads or names `pkg.source` (its dotted name, its file
    name, an import written in a string) spells `source` in its text. Inside a package
    whose `__init__.py` is the module, `from . import name` reaches it without spelling
    it, so those files count too. Every other file is skipped unread: on agent-comms with
    its tests, a dissolve otherwise walked about 1,100 modules to find the few dozen that
    name it. Each file comes with its parse, whose `ModuleNodeIndex` fact every pass shares."""

    context: CodemodSelectorContext
    module_name: str

    def __iter__(self) -> Iterator[tuple[SourceFileDigest, ParsedModule]]:
        leaf = self.module_name.rpartition(".")[2]
        owner = self.context.module_import_graph.unique_source_file_for_module_name(
            self.module_name
        )
        package_files = tuple(
            owner.file_path.removesuffix("__init__.py")
            for owner in (owner,)
            if owner is not None and owner.file_path.endswith("/__init__.py")
        )
        for source_file in self.context.source_index.files:
            if source_file.file_path in self.context.module_nodes_by_file_path and (
                leaf in self.context.sources_by_file_path[source_file.file_path]
                or source_file.file_path.startswith(package_files)
            ):
                yield source_file, self.context.parsed_module_for_source_path(
                    source_file.file_path
                )


@dataclass(frozen=True)
class ModuleNameRedirect:
    """Every importer of names leaving one module, redirected to each name's new
    owner, so each importer keeps working:

    - `from source import Name` imports the name from its owner;
    - `from source import *` gains each moved name the source's export contract
      proves public, as `from owner import Name as Name`, so it stays exposed
      through the star;
    - a `<module>.Name` read through a binding of the source module object reads
      `Name`, imported from its owner.

    A reader it cannot rewrite is refused (`_SourceModuleObjectReads`,
    `_StarExportedNames`)."""

    source_path: str
    destinations: Mapping[str, str]

    @property
    def whole_module_home(self) -> str | None:
        """The module the source becomes, whole, when this redirect's move takes all
        of it; a dissolve or a partial move leaves none."""
        return None

    def consumer_edits(
        self,
        context: CodemodSelectorContext,
        *,
        excluded_paths: frozenset[str],
    ) -> tuple[NominalSourceEdit, ...]:
        import_graph = context.module_import_graph
        source_module_name = self.source_module_name(import_graph)
        moved_names = frozenset(self.destinations)
        star_exported = _StarExportedNames.of(
            module_public_export_contract(
                context.parsed_module_for_source_path(self.source_path)
            ),
            tuple(sorted(moved_names)),
        )
        edits: list[NominalSourceEdit] = []
        for source_file, parsed in FilesReachingModule(context, source_module_name):
            consumer_path = source_file.file_path
            if consumer_path in excluded_paths:
                continue
            module = parsed.module
            identity = source_file.module_path_identity
            sorted_block = self._sorted_block_import_ids(
                context.sources_by_file_path[consumer_path], consumer_path, module
            )
            sorted_moved_statements: list[tuple[ModuleImportScope, ast.ImportFrom]] = []
            for scope in ModuleImportScope:
                for statement in scope.import_statements(module):
                    if not isinstance(statement, ast.ImportFrom) or (
                        identity.resolve_import_from_module(
                            imported_module=statement.module,
                            level=statement.level,
                        )
                        != source_module_name
                    ):
                        continue
                    edits.extend(
                        self._owner_imports(
                            import_graph,
                            consumer_path,
                            scope,
                            tuple(
                                ast.alias(name=name, asname=name)
                                for alias in statement.names
                                if alias.name == "*"
                                for name in star_exported.required(consumer_path)
                            ),
                        )
                    )
                    if id(statement) in sorted_block:
                        sorted_moved_statements.append((scope, statement))
            if sorted_moved_statements:
                moved_bound_names = frozenset(
                    alias.asname or alias.name
                    for _scope, statement in sorted_moved_statements
                    for alias in statement.names
                    if alias.name != "*" and alias.name in self.destinations
                )
                prunable_bound_names = self._prunable_unused_consumer_names(
                    context, parsed, consumer_path, moved_bound_names
                )
                for scope, statement in sorted_moved_statements:
                    edits.extend(
                        self._sorted_owner_imports(
                            import_graph,
                            consumer_path,
                            scope,
                            statement,
                            prunable_bound_names=prunable_bound_names,
                        )
                    )
            retargets = _SourceModuleAliasRetargets.of(
                parsed,
                source_module_name=source_module_name,
                owners=_RedirectOwners(self, import_graph),
            )
            if retargets.aliases:
                edits.extend(retargets.rewrite(consumer_path, context.sources_by_file_path[consumer_path]))
            module_reads = _SourceModuleObjectReads.of(
                parsed,
                identity,
                source_module_name=source_module_name,
                moved_names=moved_names,
                file_path=consumer_path,
                retargeted=retargets.bindings,
                source_removed=self.whole_module_home is not None,
                selector_context=context,
            )
            if module_reads.names:
                edits.extend(
                    self._owner_imports(
                        import_graph,
                        consumer_path,
                        ModuleImportScope.RUNTIME,
                        tuple(ast.alias(name=name) for name in module_reads.names),
                    )
                )
            module_objects = self._accessed_module_objects(
                import_graph, consumer_path, module_reads
            )
            edits.extend(
                ModuleImportMutation.from_source(
                    file_path=consumer_path, import_source=import_source
                )
                for import_source in sorted({source for _node, _name, source in module_objects})
            )
            if module_reads.reads or module_objects:
                edits.append(
                    module_reads.rewrite(
                        context.sources_by_file_path[consumer_path],
                        tuple((node, name) for node, name, _source in module_objects),
                    )
                )
            edits.extend(
                ModuleImportMutation.remove_bound_names(
                    file_path=consumer_path, names=(binding,), scope=scope
                )
                for binding, scope in module_reads.unread_bindings
            )
            run_only = _RunOnlyImports.of(parsed, consumer_path, source_module_name)
            if run_only.statements:
                edits.extend(
                    self.run_import_edits(
                        import_graph, run_only, source_module_name, context.sources_by_file_path[consumer_path]
                    )
                )
            local_imports = self._in_place_import_replacements(
                import_graph,
                parsed,
                identity,
                consumer_path,
                source_module_name,
                sorted_block,
            )
            edits.extend(self.import_string_edits(context, consumer_path))
            if local_imports:
                geometry = SourceTextGeometry(context.sources_by_file_path[consumer_path])
                edits.append(
                    geometry.nominal_edit(
                        file_path=consumer_path,
                        replacements=tuple(
                            SourceTextSpanReplacement.from_offsets(
                                start_offset=start,
                                end_offset=end,
                                replacement_source=replacement,
                            )
                            for statement, replacement in local_imports
                            for start, end in (geometry.required_node_offsets(statement),)
                        ),
                    )
                )
        return tuple(edits)

    def run_import_edits(
        self,
        import_graph: SourceModuleImportGraph,
        run_only: _RunOnlyImports,
        source_module_name: str,
        source: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """How an import taken only to run the source follows the names leaving
        it. Into their owners, nothing here: a dissolve replaces such an import
        with what the dissolved module still runs (`DissolveModuleOperation`)."""
        del import_graph, run_only, source_module_name, source
        return ()

    @staticmethod
    def _sorted_block_import_ids(source: str, file_path: str, module: ast.Module) -> frozenset[int]:
        """The imports a sorted block owns: the leading import block's and every
        `TYPE_CHECKING` guard's. An import after code or in a body has none."""

        return frozenset(
            (
                *(
                    id(statement)
                    for statement in ModuleImportInsertionPoint(
                        source, file_path, module_node=module
                    ).leading_import_statements
                ),
                *(
                    id(statement)
                    for scope in ModuleImportScope
                    if scope.is_guarded
                    for statement in scope.import_statements(module)
                ),
            )
        )

    @staticmethod
    def _prunable_unused_consumer_names(
        context: CodemodSelectorContext,
        parsed: ParsedModule,
        consumer_path: str,
        moved_bound_names: frozenset[str],
    ) -> frozenset[str]:
        """Unused top-level consumer bindings of moved symbols safe to prune instead of
        migrating: excludes `__init__.py`, explicit re-exports, `__all__`, `# noqa: F401`,
        externally imported names, re-declared names, multi-bound names, and side-effect
        imports."""

        if (
            not moved_bound_names
            or PurePosixPath(consumer_path).name == PACKAGE_INIT_FILE_NAME
        ):
            return frozenset()
        import_graph = context.module_import_graph
        consumer_module_name = import_graph.module_name_for_file_path(consumer_path)
        if consumer_module_name is None:
            return frozenset()
        consumer_table = ModuleSymbolTable(
            file_path=consumer_path,
            source=parsed.source,
            module=parsed.module,
        )
        external_imported_names = frozenset(
            context.execution_snapshot().names_imported_from_module(
                consumer_path, consumer_module_name
            )
        )
        protected_names = (
            consumer_table.explicit_reexport_bound_names
            | consumer_table.declared_names
            | external_imported_names
            | _noqa_f401_bound_names(consumer_table)
        )
        candidate_names = moved_bound_names - protected_names
        if not candidate_names:
            return frozenset()
        referenced_names = consumer_table.referenced_names_excluding((), candidate_names)
        prunable: set[str] = set()
        for name in candidate_names - referenced_names:
            bindings = consumer_table.import_bindings_by_name.get(name, ())
            if len(bindings) == 1 and bindings[0].can_prune_unused_binding(
                import_graph,
                file_path=consumer_path,
                bound_name=name,
                binding_count=1,
            ):
                prunable.add(name)
        return frozenset(prunable)

    def _sorted_owner_imports(
        self,
        import_graph: SourceModuleImportGraph,
        consumer_path: str,
        scope: ModuleImportScope,
        statement: ast.ImportFrom,
        *,
        prunable_bound_names: frozenset[str] = frozenset(),
    ) -> tuple[ModuleImportMutation, ...]:
        """A module-level or `TYPE_CHECKING` `from source import ...` naming moved
        names: the moved names leave it, and each still-used owner's import is inserted
        where the block's order puts its module, in the statement's own layout.
        Rewriting it where it stood would keep the old module's sort position."""

        moved = tuple(
            alias for alias in statement.names if alias.name != "*" and alias.name in self.destinations
        )
        if not moved:
            return ()
        kept_moved = tuple(
            alias
            for alias in moved
            if (alias.asname or alias.name) not in prunable_bound_names
        )
        return (
            ModuleImportMutation.remove_names(
                file_path=consumer_path,
                module_name=ImportFromModuleName.from_node(statement).source,
                names=(alias.name for alias in moved),
                scope=scope,
            ),
            *(
                self._owner_imports(
                    import_graph,
                    consumer_path,
                    scope,
                    kept_moved,
                    layout=ImportLayout.of(statement, consumer_path),
                )
                if kept_moved
                else ()
            ),
        )

    def _in_place_import_replacements(
        self,
        import_graph: SourceModuleImportGraph,
        parsed: ParsedModule,
        identity: PythonModulePathIdentity,
        consumer_path: str,
        source_module_name: str,
        sorted_block: frozenset[int],
    ) -> tuple[tuple[ast.ImportFrom, str], ...]:
        """Every `from source import ...` naming moved names outside a sorted
        import block (in a function body, or after code), rewritten where it
        stands: one statement per owner, plus one for the names that stay.
        An import in the leading block or a `TYPE_CHECKING` guard is
        `_sorted_owner_imports`', since the block's order decides its place."""

        scope_by_statement = {
            id(statement): scope
            for scope in ModuleImportScope
            for statement in scope.import_statements(parsed.module)
        }
        replacements: list[tuple[ast.ImportFrom, str]] = []
        for statement in parsed.fact(ModuleImportStatements).import_froms:
            if (
                identity.resolve_import_from_module(
                    imported_module=statement.module,
                    level=statement.level,
                )
                != source_module_name
            ):
                continue
            moved = tuple(alias for alias in statement.names if alias.name in self.destinations)
            if not moved:
                continue
            if any(alias.name == "*" for alias in statement.names):
                raise ValueError(f"{consumer_path!r}:{statement.lineno} star-imports locally")
            if id(statement) in sorted_block:
                continue
            kept = tuple(alias for alias in statement.names if alias.name not in self.destinations)
            scope = scope_by_statement.get(id(statement), ModuleImportScope.RUNTIME)
            lines = [
                ImportFromSource(
                    module_name=scope.required_module_reference(
                        import_graph,
                        importing_file_path=consumer_path,
                        imported_file_path=destination_path,
                        imported_name=owned[0].name,
                    ),
                    aliases=owned,
                    layout=ImportLayout.of(statement, consumer_path),
                ).source.strip()
                for destination_path in sorted({self.destinations[alias.name] for alias in moved})
                for owned in (
                    tuple(alias for alias in moved if self.destinations[alias.name] == destination_path),
                )
            ]
            if kept:
                lines.append(
                    ImportFromSource(
                        module_name=ImportFromModuleName.from_node(statement).source,
                        aliases=kept,
                        layout=ImportLayout.of(statement, consumer_path),
                    ).source.strip()
                )
            replacements.append(
                # Each owner's statement can be several lines (a parenthesised
                # list); every line after the first takes the reader's indent.
                (statement, "\n".join(lines).replace("\n", "\n" + " " * statement.col_offset))
            )
        return tuple(replacements)

    def _import_string_replacements(
        self,
        import_graph: SourceModuleImportGraph,
        parsed: ParsedModule,
        source_module_name: str,
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """An import of moved names written as text is a reader: a string that
        is exactly one `from <source> import ...` statement (a plan's
        `import_source`, say) names each owner instead, and so does such a
        statement inside a longer string (a program a test hands a subprocess),
        one `from` per owner joined by `; ` so the text keeps its lines. Names
        that did not move stay on the source. A string that only mentions the
        module is prose, and a dissolve's mention rule owns it."""

        source = parsed.source
        if source_module_name not in source:
            return ()
        import_pattern = re.compile(rf"\bfrom\s+{re.escape(source_module_name)}\s+import\b")
        matches = tuple(import_pattern.finditer(source))
        if not matches:
            return ()
        real_import_starts: set[tuple[int, int]] = {
            (statement.lineno, statement.col_offset)
            for statement in parsed.fact(ModuleImportStatements).import_froms
            if statement.level == 0 and statement.module == source_module_name
        }
        if real_import_starts:
            line_offsets = [0]
            offset = 0
            for line in source.splitlines(keepends=True):
                offset += len(line)
                line_offsets.append(offset)
            real_byte_starts = {
                line_offsets[lineno - 1] + col_offset
                for lineno, col_offset in real_import_starts
                if 1 <= lineno <= len(line_offsets) - 1
            }
            if all(match.start() in real_byte_starts for match in matches):
                return ()
        geometry = SourceTextGeometry(source)
        embedded = _EmbeddedImportFrom(source_module_name)
        replacements: list[SourceTextSpanReplacement] = []
        for node in parsed.fact(ModuleNodeIndex).string_constants:
            statement = _SingleImportFromText.of(node.value)
            if statement is None or statement.level or statement.module != source_module_name:
                replacements.extend(
                    self._embedded_import_replacements(import_graph, geometry, node, embedded)
                )
                continue
            moved = tuple(alias for alias in statement.names if alias.name in self.destinations)
            if not moved:
                continue
            kept = tuple(alias for alias in statement.names if alias.name not in self.destinations)
            lines = [
                ImportFromSource(
                    module_name=import_graph.module_name_for_file_path(destination_path),
                    aliases=tuple(
                        alias for alias in moved if self.destinations[alias.name] == destination_path
                    ),
                    layout=ImportLayout.in_string(),
                ).source.strip()
                for destination_path in sorted({self.destinations[alias.name] for alias in moved})
            ]
            if kept:
                lines.append(
                    ImportFromSource(
                        module_name=source_module_name,
                        aliases=kept,
                        layout=ImportLayout.in_string(),
                    ).source.strip()
                )
            start, end = geometry.required_node_offsets(node)
            quote = source[start]
            text = "\n".join(lines)
            if quote not in "\"'" or quote in text or "\n" in text:
                text_literal = repr(text)
            else:
                text_literal = f"{quote}{text}{quote}"
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=text_literal,
                )
            )
        return tuple(replacements)

    def source_module_name(self, import_graph: SourceModuleImportGraph) -> str:
        """The dotted name every rewrite of the source's readers matches. A move
        plan has resolved it before any reader is read, so a source without one
        is refused, never read as naming nothing."""

        source_module_name = import_graph.module_name_for_file_path(self.source_path)
        if source_module_name is None:
            raise ValueError(f"Source module identity is unavailable for {self.source_path!r}")
        return source_module_name

    def import_string_edits(
        self,
        context: CodemodSelectorContext,
        file_path: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """The edit that points one file's import strings at each moved name's owner."""

        import_graph = context.module_import_graph
        replacements = self._import_string_replacements(
            import_graph,
            context.parsed_module_for_source_path(file_path),
            self.source_module_name(import_graph),
        )
        if not replacements:
            return ()
        return (
            SourceTextGeometry(context.sources_by_file_path[file_path]).nominal_edit(
                file_path=file_path,
                replacements=replacements,
            ),
        )

    def moved_text(self, import_graph: SourceModuleImportGraph, text: str) -> str:
        """Code leaving the source reads the source's names as text too: an import
        string in the moved code follows each moved name to its owner, the way a
        consumer's does, so the moved text never names a module that no longer
        binds them."""

        source_module_name = self.source_module_name(import_graph)
        parsed = ParsedModule(
            path=Path(self.source_path),
            module_name=source_module_name,
            module=ast.parse(text),
            source=text,
        )
        return TextFileEdit.applied(
            text,
            sorted(
                (replacement.start_offset, replacement.end_offset, replacement.replacement_source)
                for replacement in self._import_string_replacements(
                    import_graph, parsed, source_module_name
                )
            ),
        )

    def _embedded_import_replacements(
        self,
        import_graph: SourceModuleImportGraph,
        geometry: SourceTextGeometry,
        node: ast.Constant,
        embedded: _EmbeddedImportFrom,
    ) -> tuple[SourceTextSpanReplacement, ...]:
        offsets = geometry.node_offsets(node)
        if offsets is None:
            return ()
        start, end = offsets
        replacements: list[SourceTextSpanReplacement] = []
        for match in embedded.matches(geometry.source[start:end]):
            names = embedded.names(match)
            if not any(name in self.destinations for name in names):
                continue
            by_owner: dict[str, list[str]] = {}
            for name in names:
                owner = (
                    import_graph.module_name_for_file_path(self.destinations[name])
                    if name in self.destinations
                    else embedded.module_name
                )
                by_owner.setdefault(owner, []).append(name)
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start + match.start(),
                    end_offset=start + match.end(),
                    replacement_source="; ".join(
                        f"from {owner} import {', '.join(owned)}"
                        for owner, owned in by_owner.items()
                    ),
                )
            )
        return tuple(replacements)

    def name_reader_paths(self, name: str) -> frozenset[str]:
        """The modules whose code reads `name` once it leaves the source. These
        owners spread the readers, so no module is known to be one."""

        del name
        return frozenset()

    def binding_reader_paths(self, name: str) -> frozenset[str]:
        """The modules that bind `name` once the move lands besides the name's own
        owner: an import the moved code carries, or a module-context name
        (`__name__`, say) that follows the code. These owners create
        no module, so there is none."""

        del name
        return frozenset()

    def patched_reader_path(self, name: str, file_path: str) -> str:
        """The module a patch of `source.name` must target instead: its one reader."""

        match tuple(self.name_reader_paths(name)):
            case (reader_path,):
                return reader_path
            case _:
                raise ValueError(
                    f"{file_path!r} patches {name!r} on the source module, whose readers "
                    "the move spreads across owners"
                )

    def _accessed_module_objects(
        self,
        import_graph: SourceModuleImportGraph,
        consumer_path: str,
        module_reads: _SourceModuleObjectReads,
    ) -> tuple[tuple[ast.expr, str, str], ...]:
        """Each by-name access's module object, the binding of the module it now
        targets, and the import that binds it."""

        module_objects: list[tuple[ast.expr, str, str]] = []
        for node, access in module_reads.accesses:
            module_name = import_graph.module_name_for_file_path(
                access.target_path(self, consumer_path)
            )
            if module_name is None:
                raise ValueError(
                    f"{consumer_path!r} reaches {access.member_name!r} through "
                    f"{access.accessor!r} in a module outside the index"
                )
            package, _, binding = module_name.rpartition(".")
            if binding in module_reads.bound_names:
                raise ValueError(
                    f"{consumer_path!r} already binds {binding!r}, which its "
                    f"{access.accessor!r} of {access.member_name!r} would be "
                    "redirected to"
                )
            module_objects.append(
                (
                    node,
                    binding,
                    f"from {package} import {binding}\n" if package else f"import {binding}\n",
                )
            )
        return tuple(module_objects)

    def _owner_imports(
        self,
        import_graph: SourceModuleImportGraph,
        consumer_path: str,
        scope: ModuleImportScope,
        aliases: tuple[ast.alias, ...],
        layout: ImportLayout | None = None,
    ) -> Iterator[ModuleImportMutation]:
        """One import per owner, of the aliases that owner now declares, in
        `layout` (a rewritten import's own), or fitted to the file when new."""

        for destination_path in sorted({self.destinations[alias.name] for alias in aliases}):
            owned = tuple(
                alias for alias in aliases if self.destinations[alias.name] == destination_path
            )
            yield ModuleImportMutation.from_source(
                file_path=consumer_path,
                import_source=ImportFromSource(
                    module_name=scope.required_module_reference(
                        import_graph,
                        importing_file_path=consumer_path,
                        imported_file_path=destination_path,
                        imported_name=owned[0].name,
                    ),
                    aliases=owned,
                    layout=layout or ImportLayout.fitted(consumer_path),
                ).source,
                scope=scope,
            )


_WHOLE_MODULE_OBJECT_DUNDERS: frozenset[str] = frozenset(
    (
        "__name__",
        "__doc__",
        "__package__",
        "__spec__",
        "__loader__",
        "__cached__",
        "__file__",
        "__all__",
        "__annotations__",
        "__dict__",
    )
)


@dataclass(frozen=True)
class RelocationNameRedirect(ModuleNameRedirect):
    """The redirect of one relocation: every moved declaration, and so every
    reader of a removed source import, lands in `reader_path`."""

    reader_path: str
    reader_bindings: frozenset[str] = frozenset()
    """The names `reader_path` binds once the move lands besides the moved
    declarations: the imports the moved code carries, and the module-context
    names that follow the code when every name the source declares moves into
    the module this relocation creates."""
    home: str | None = None
    """The module the source becomes, whole, as the operation answers it
    (`ModuleSymbolMoveOperation.whole_module_home`)."""

    @property
    def whole_module_home(self) -> str | None:
        return self.home

    def name_reader_paths(self, name: str) -> frozenset[str]:
        del name
        return frozenset((self.reader_path,))

    def binding_reader_paths(self, name: str) -> frozenset[str]:
        if name in self.reader_bindings or (
            self.home is not None and name in _WHOLE_MODULE_OBJECT_DUNDERS
        ):
            return frozenset((self.reader_path,))
        return frozenset()

    def run_import_edits(
        self,
        import_graph: SourceModuleImportGraph,
        run_only: _RunOnlyImports,
        source_module_name: str,
        source: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """The moved declarations run in `reader_path` now, so an import taken only
        to run the source also runs it, right after the source."""
        reader = import_graph.module_name_for_file_path(self.reader_path)
        if reader is None:
            raise ValueError(f"Destination module identity is unavailable for {self.reader_path!r}")
        runs = self.run_module_names(source_module_name, reader)
        if not run_only.package_head_change_safe(
            source_module_name.partition(".")[0],
            reader.partition(".")[0],
            keeps_source_head=source_module_name in runs,
        ):
            raise ValueError(
                f"{run_only.file_path!r}:{run_only.statements[0].lineno} imports "
                f"{source_module_name!r} to run it, and {reader!r} binds another package head"
            )
        return (run_only.edit(source, source_module_name, runs),)

    def run_module_names(self, source_module: str, reader: str) -> tuple[str, ...]:
        """A partial relocation keeps the old module's initialization too."""
        return source_module, reader


@dataclass(frozen=True)
class WholeModuleNameRedirect(RelocationNameRedirect):
    """The destination replaces the entire provider, including its initialization."""

    def run_module_names(self, source_module: str, reader: str) -> tuple[str, ...]:
        return (reader,)


@ScanCache.cached
def _reads_dotted_path(module: ast.Module, module_name: str) -> bool:
    """Whether `module` reads through the dotted path `module_name` (`pkg.mod.x`).
    One walk per module and name in a scan: every stage of a move asks it of the
    same unchanged modules."""

    parts = tuple(module_name.split("."))
    return any(
        (reference := LexicalValueReference.from_expression(node)) is not None
        and reference.parts == parts
        for node in ast.walk(module)
        if isinstance(node, ast.Attribute)
    )


class _LoadContextProbe(ShallowAstNodeProbe):
    """Whether an `ast.expr_context` node is `ast.Load`."""

    is_load: bool = False

    def visit_Load(self, node: ast.Load) -> None:
        del node
        self.is_load = True

    @classmethod
    def matches(cls, node: ast.expr_context) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_load


class _PackageHeadConflictProbe(ast.NodeVisitor):
    """Detects whether replacing `import old_head...` with `import new_head...`
    would lose a read of `old_head` or shadow/collide with `new_head`."""

    def __init__(
        self,
        old_head: str,
        new_head: str,
        *,
        keeps_source_head: bool,
    ) -> None:
        self.old_head = old_head
        self.new_head = new_head
        self.keeps_source_head = keeps_source_head
        self.has_conflict = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.new_head:
            self.has_conflict = True
            return
        if not self.keeps_source_head and node.id == self.old_head:
            if _LoadContextProbe.matches(node.ctx):
                self.has_conflict = True

    def visit_arg(self, node: ast.arg) -> None:
        if node.arg == self.new_head:
            self.has_conflict = True
        self.generic_visit(node)

    def _visit_named_declaration(
        self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        if node.name == self.new_head:
            self.has_conflict = True
        self.generic_visit(node)

    visit_ClassDef = _visit_named_declaration
    visit_FunctionDef = _visit_named_declaration
    visit_AsyncFunctionDef = _visit_named_declaration

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name == self.new_head:
            self.has_conflict = True
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if any((alias.asname or alias.name) == self.new_head for alias in node.names):
            self.has_conflict = True

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname == self.new_head and alias.name != self.new_head:
                self.has_conflict = True


@dataclass(frozen=True)
class _RunOnlyImports:
    """The bare `import pkg.module` statements of one file taken only to run the
    module: nothing in the file reads through the dotted path, so what the import
    does is run the module, and the import follows whatever runs it now."""

    file_path: str
    statements: tuple[ast.Import, ...]
    module: ast.Module

    @classmethod
    def of(cls, parsed: ParsedModule, file_path: str, module_name: str) -> _RunOnlyImports:
        statements = tuple(
            statement
            for statement in parsed.fact(ModuleImportStatements).imports
            if isinstance(statement, ast.Import)
            and any(not alias_names(alias) and alias.name == module_name for alias in statement.names)
        )
        if not statements or _reads_dotted_path(parsed.module, module_name):
            return cls(file_path, (), parsed.module)
        return cls(file_path, statements, parsed.module)

    def package_head_change_safe(
        self,
        old_head: str,
        new_head: str,
        *,
        keeps_source_head: bool,
    ) -> bool:
        """Whether replacing `import old_head...` with `import new_head...` preserves
        every lexical binding: `old_head` is unused when dropped, and `new_head`
        neither reads nor shadows any non-package binding in the module."""

        if old_head == new_head:
            return True
        probe = _PackageHeadConflictProbe(
            old_head,
            new_head,
            keeps_source_head=keeps_source_head,
        )
        probe.visit(self.module)
        return not probe.has_conflict

    def edit(self, source: str, module_name: str, runs: tuple[str, ...]) -> NominalSourceEdit:
        """Each statement imports `runs`, in order, where it imported `module_name`."""
        geometry = SourceTextGeometry(source)
        replacements: list[SourceTextSpanReplacement] = []
        for statement in self.statements:
            names = tuple(
                dict.fromkeys(
                    name
                    for alias in statement.names
                    for name in (
                        runs
                        if not alias_names(alias) and alias.name == module_name
                        else (ast.unparse(alias),)
                    )
                )
            )
            if not names:
                raise ValueError(
                    f"{self.file_path!r}:{statement.lineno} imports {module_name!r} "
                    "only to run it, and it runs nothing now"
                )
            start, end = geometry.required_node_offsets(statement)
            indent = " " * statement.col_offset
            replacement_source = f"\n{indent}".join(f"import {name}" for name in names)
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=replacement_source,
                )
            )
        return geometry.nominal_edit(file_path=self.file_path, replacements=tuple(replacements))


@dataclass(frozen=True)
class _StarExportedNames:
    """The moved names a star import of the source module carries, from the
    source's export contract; a name the contract cannot decide is refused."""

    names: tuple[str, ...]
    unresolved: tuple[str, ...]

    @classmethod
    def of(
        cls,
        contract: CompactModulePublicExportContract,
        moved_symbol_names: tuple[str, ...],
    ) -> _StarExportedNames:
        exposures = tuple((name, contract.exposure_for(name)) for name in moved_symbol_names)
        return cls(
            names=tuple(name for name, exposure in exposures if exposure.proves_public_exposure),
            unresolved=tuple(
                name for name, exposure in exposures if exposure.introduces_uncertainty
            ),
        )

    def required(self, file_path: str) -> tuple[str, ...]:
        if self.unresolved:
            raise ValueError(
                f"{file_path!r} star-imports the source, whose export contract does "
                f"not decide {self.unresolved!r}"
            )
        return self.names


@dataclass(frozen=True)
class _EmbeddedImportFrom:
    """`from <module> import a, b` written anywhere inside a string's source
    text: the one spelling both the redirect (which rewrites it to each name's
    owner) and a dissolve's mention rule (which leaves it to the redirect) read."""

    module_name: str

    def matches(self, text: str) -> Iterator[re.Match[str]]:
        return re.finditer(
            rf"from[ \t]+{re.escape(self.module_name)}[ \t]+import[ \t]+"
            r"(\w+(?:[ \t]*,[ \t]*\w+)*)",
            text,
        )

    @staticmethod
    def names(match: re.Match[str]) -> list[str]:
        return [name.strip() for name in match.group(1).split(",")]


class _SingleImportFromText:
    """The `from ... import ...` statement a string's whole text is, if it is one."""

    @staticmethod
    def of(text: str) -> ast.ImportFrom | None:
        if "import" not in text:
            return None
        try:
            parsed = ast.parse(text)
        except SyntaxError:
            return None
        if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.ImportFrom):
            return None
        return parsed.body[0]


@dataclass(frozen=True)
class _NamedModuleMemberAccess:
    """`getattr(m, "Name")`-shaped access: the module object is the first argument
    of a by-name accessor and the member is a string literal, so the name it
    reaches is as static as `m.Name`. Each member says which module the access
    targets once the name leaves the source."""

    accessor: str
    member_name: str

    ACCESSORS: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def of(
        cls,
        module_object: ast.expr,
        parents: dict[ast.AST, ast.AST],
    ) -> _NamedModuleMemberAccess | None:
        call = parents.get(module_object)
        if not (
            isinstance(call, ast.Call)
            and len(call.args) >= 2
            and call.args[0] is module_object
            and isinstance(member := call.args[1], ast.Constant)
            and isinstance(member.value, str)
        ):
            return None
        accessor = ast.unparse(call.func)
        for member_type in cls.__subclasses__():
            if accessor in member_type.ACCESSORS:
                return member_type(accessor=accessor, member_name=member.value)
        return None

    def target_path(self, redirect: ModuleNameRedirect, file_path: str) -> str:
        raise NotImplementedError

    def reached_paths(self, redirect: ModuleNameRedirect) -> frozenset[str]:
        """The modules this access may reach once its name leaves the source."""
        raise NotImplementedError


@dataclass(frozen=True)
class _NamedModuleMemberRead(_NamedModuleMemberAccess):
    """`getattr`/`hasattr` reads the name where it is now declared."""

    ACCESSORS: ClassVar[frozenset[str]] = frozenset(
        accessor.__name__ for accessor in (getattr, hasattr)
    )

    def target_path(self, redirect: ModuleNameRedirect, file_path: str) -> str:
        return redirect.destinations[self.member_name]

    def reached_paths(self, redirect: ModuleNameRedirect) -> frozenset[str]:
        return frozenset((redirect.destinations[self.member_name],))


@dataclass(frozen=True)
class _NamedModuleMemberPatch(_NamedModuleMemberAccess):
    """`setattr`/`delattr` (or the `monkeypatch` fixture's) replace the name in the
    module whose code reads it, which is not its declaring module when the name
    is an import: the patch follows the reader."""

    ACCESSORS: ClassVar[frozenset[str]] = frozenset(
        f"{fixture}{accessor.__name__}"
        for fixture, accessor in product(("", "monkeypatch."), (setattr, delattr))
    )

    def target_path(self, redirect: ModuleNameRedirect, file_path: str) -> str:
        return redirect.patched_reader_path(self.member_name, file_path)

    def reached_paths(self, redirect: ModuleNameRedirect) -> frozenset[str]:
        return redirect.name_reader_paths(self.member_name)


class _AliasOwners(ABC):
    """Which modules a use of a source-module alias reaches once the moved names
    leave the source: an attribute read `s.Name`, or a by-name access
    `getattr(s, "Name")`. A use reaching anything but one module keeps the alias."""

    @abstractmethod
    def attribute_owners(self, name: str) -> frozenset[str]:
        raise NotImplementedError

    @abstractmethod
    def access_owners(self, access: _NamedModuleMemberAccess) -> frozenset[str]:
        raise NotImplementedError

    def access_readers(self, access: _NamedModuleMemberAccess) -> frozenset[str]:
        return self.access_owners(access)

    @property
    def whole_module_home(self) -> str | None:
        """The module the source becomes, whole, if any: only a binding of the module
        object (`from package import source`) reaching it there is retargeted."""
        return None

    def whole_module_readers(self) -> frozenset[str]:
        """The single module a bare module-object use reaches when the source moves whole."""
        home = self.whole_module_home
        return frozenset() if home is None else frozenset((home,))

    def attribute_readers(self, name: str) -> frozenset[str]:
        """Every module `s.name` can be read from once the move lands; a use
        whose owners name no one module for the alias can still share one of
        these."""

        return self.attribute_owners(name)


@dataclass(frozen=True)
class _RedirectOwners(_AliasOwners):
    """A consumer's alias, followed through the move's redirect."""

    redirect: ModuleNameRedirect
    import_graph: SourceModuleImportGraph

    def attribute_owners(self, name: str) -> frozenset[str]:
        if name not in self.redirect.destinations:
            return frozenset()
        return self._modules((self.redirect.destinations[name],))

    @property
    def whole_module_home(self) -> str | None:
        return self.redirect.whole_module_home

    def attribute_readers(self, name: str) -> frozenset[str]:
        """Its owner, and the module a whole moved module's code carries it into."""

        return self.attribute_owners(name) | self._modules(self.redirect.binding_reader_paths(name))

    def access_owners(self, access: _NamedModuleMemberAccess) -> frozenset[str]:
        if access.member_name not in self.redirect.destinations:
            return frozenset()
        return self._modules(access.reached_paths(self.redirect))

    def access_readers(self, access: _NamedModuleMemberAccess) -> frozenset[str]:
        owners = self.access_owners(access)
        if owners:
            return owners
        if self.redirect.whole_module_home is not None and access.member_name in _WHOLE_MODULE_OBJECT_DUNDERS:
            return self._modules(self.redirect.binding_reader_paths(access.member_name))
        return frozenset()

    def _modules(self, paths: Iterable[str]) -> frozenset[str]:
        """The modules at `paths`; a path outside the index reaches no module the
        move can name, so the use reaches none and the alias keeps its refusal."""
        modules = frozenset(self.import_graph.module_name_for_file_path(path) for path in paths)
        if None in modules:
            return frozenset()
        return cast(frozenset[str], modules)


@dataclass(frozen=True)
class _DestinationOwners(_AliasOwners):
    """The destination's own alias of the source: its reads of the moved names
    now read the destination itself. A by-name access stays an alias use."""

    module_name: str
    names: frozenset[str]

    def attribute_owners(self, name: str) -> frozenset[str]:
        return frozenset((self.module_name,)) if name in self.names else frozenset()

    def access_owners(self, access: _NamedModuleMemberAccess) -> frozenset[str]:
        del access
        return frozenset()


@dataclass(frozen=True)
class _ModuleObjectBinding(ABC):
    """One import binding the source module object to a name: the name its uses
    read, the node whose scope it binds in, and its rewrite to the module's owner."""

    alias: ast.alias

    @property
    @abstractmethod
    def binding(self) -> str:
        raise NotImplementedError

    def follows(self, owner: str, owners: _AliasOwners) -> bool:
        """Whether this binding names `owner`, the one module all its uses reach."""
        del owner, owners
        return True

    def replacements(
        self, geometry: SourceTextGeometry, owner: str
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """The text rewritten where the binding stands, naming `owner`."""
        del geometry, owner
        return ()

    def mutations(self, file_path: str, owner: str) -> tuple[NominalSourceEdit, ...]:
        """The import edits that rebind it to `owner` when its text cannot be
        rewritten alone."""
        del file_path, owner
        return ()


@dataclass(frozen=True)
class _ImportedModuleAlias(_ModuleObjectBinding):
    """`import source as s`: the alias names the owner, `owner as s`."""

    @property
    def binding(self) -> str:
        return self.alias.asname or ""

    def replacements(
        self, geometry: SourceTextGeometry, owner: str
    ) -> tuple[SourceTextSpanReplacement, ...]:
        start, end = geometry.required_node_offsets(self.alias)
        return (
            SourceTextSpanReplacement.from_offsets(
                start_offset=start, end_offset=end, replacement_source=f"{owner} as {self.binding}"
            ),
        )


@dataclass(frozen=True)
class _FromImportedModule(_ModuleObjectBinding):
    """`from package import source [as s]`, its statement's only name: the statement
    imports the owner from the owner's package, under the same name."""

    statement: ast.ImportFrom

    @property
    def binding(self) -> str:
        return self.alias.asname or self.alias.name

    def follows(self, owner: str, owners: _AliasOwners) -> bool:
        """Only to the module the source becomes whole: a name the move takes from a
        source that stays reads better as that name's import."""
        return owner == owners.whole_module_home

    def replacements(
        self, geometry: SourceTextGeometry, owner: str
    ) -> tuple[SourceTextSpanReplacement, ...]:
        start, end = geometry.required_node_offsets(self.statement)
        return (
            SourceTextSpanReplacement.from_offsets(
                start_offset=start, end_offset=end, replacement_source=_from_import(owner, self.binding)
            ),
        )


@dataclass(frozen=True)
class _FromImportedModuleAmong(_FromImportedModule):
    """`from package import source, other`, at module level or under `TYPE_CHECKING`:
    the source's name leaves the statement, the other names stay, and the module is
    imported from its new package in the same scope. Several moved modules named
    in one statement each leave it this way, in the same file's import edits."""

    scope: ModuleImportScope

    def replacements(
        self, geometry: SourceTextGeometry, owner: str
    ) -> tuple[SourceTextSpanReplacement, ...]:
        del geometry, owner
        return ()

    def mutations(self, file_path: str, owner: str) -> tuple[NominalSourceEdit, ...]:
        return (
            ModuleImportMutation.remove_names(
                file_path=file_path,
                module_name=self.statement.module or "",
                names=(self.alias.name,),
                scope=self.scope,
                rationale="The module it names moved.",
            ),
            ModuleImportMutation.from_source(
                file_path=file_path,
                import_source=_from_import(owner, self.binding) + "\n",
                scope=self.scope,
                rationale="The module moved here whole.",
            ),
        )


def _from_import(owner: str, binding: str) -> str:
    """`from <owner's package> import <owner's leaf>`, bound as `binding`."""

    package, _, leaf = owner.rpartition(".")
    return f"from {package} import {leaf if leaf == binding else f'{leaf} as {binding}'}"


def _module_import_scope(
    index: ModuleNodeIndex, statement: ast.ImportFrom
) -> ModuleImportScope | None:
    """The scope a module-level or `TYPE_CHECKING` import sits in; none inside a body."""

    root: ast.AST = statement
    while (parent := index.parents.get(root)) is not None:
        root = parent
    if not isinstance(root, ast.Module):
        return None
    return next(
        (
            scope
            for scope in ModuleImportScope
            if any(own is statement for own in scope.import_statements(root))
        ),
        None,
    )


@dataclass(frozen=True)
class _SourceModuleAliasRetargets:
    """`import source as s` whose every load of `s` reaches a name in one module
    binds that module where it stands: the same scope, the same alias, the uses
    as written. A load reaches its name's owner by `s.Name`, and the module a
    by-name access targets by `getattr(s, "Name")` or `monkeypatch.setattr(s,
    "Name", ...)` (the reader of the name, for a patch). A function that imports
    the module to keep it off the import path at load time keeps doing so. An
    alias that also reads a name staying behind, reaches several modules, or is
    used any other way stays with `_SourceModuleObjectReads`. The module object
    bound by `from package import source as s` (its statement's only name) is
    retargeted the same way: its `s.Name` reads stay, so two moved classes sharing
    a name never meet in one import."""

    aliases: tuple[tuple[_ModuleObjectBinding, str], ...]

    @property
    def bindings(self) -> frozenset[str]:
        return frozenset(binding.binding for binding, _owner in self.aliases)

    @classmethod
    def of(
        cls,
        parsed: ParsedModule,
        *,
        source_module_name: str,
        owners: _AliasOwners,
    ) -> _SourceModuleAliasRetargets:
        package, _, leaf = source_module_name.rpartition(".")
        module_imports = parsed.fact(ModuleImportStatements).imports
        has_candidate = any(
            (
                isinstance(node, ast.Import)
                and any(
                    bool(alias_names(alias)) and alias.name == source_module_name
                    for alias in node.names
                )
            )
            or (
                isinstance(node, ast.ImportFrom)
                and package
                and not node.level
                and node.module == package
                and any(alias.name == leaf for alias in node.names)
            )
            for node in module_imports
        )
        if not has_candidate:
            return cls(())
        index = parsed.fact(ModuleNodeIndex)
        candidates: tuple[_ModuleObjectBinding, ...] = (
            *(
                _ImportedModuleAlias(alias)
                for node in index.imports
                if isinstance(node, ast.Import)
                for alias in node.names
                if alias_names(alias) and alias.name == source_module_name
            ),
            *(
                _FromImportedModule(node.names[0], node)
                for node in index.imports
                if isinstance(node, ast.ImportFrom)
                and package
                and not node.level
                and node.module == package
                and len(node.names) == 1
                and node.names[0].name == leaf
            ),
            *(
                _FromImportedModuleAmong(alias, node, scope)
                for node in index.imports
                if isinstance(node, ast.ImportFrom)
                and package
                and not node.level
                and node.module == package
                and len(node.names) > 1
                and (scope := _module_import_scope(index, node)) is not None
                for alias in node.names
                if alias.name == leaf
            ),
        )
        if not candidates:
            return cls(())
        return cls(
            tuple(
                (candidate, owner)
                for candidate in candidates
                if index.bindings_in(
                    candidate.binding, scope := index.scope_of(candidate.alias)
                )
                == 1
                for owner in cls._sole_owner(index, candidate.binding, scope, owners)
                if candidate.follows(owner, owners)
            )
        )

    @staticmethod
    def _sole_owner(
        index: ModuleNodeIndex,
        binding: str,
        scope: ast.AST | None,
        owners: _AliasOwners,
    ) -> tuple[str, ...]:
        """The one module every use of the alias's variable in `scope` reaches:
        the one owner all its names share, else the one module all of them can
        be read from once the move lands (a whole moved module, whose imports
        travel with its code), or none."""

        owned: list[frozenset[str]] = []
        readable: list[frozenset[str]] = []
        uses = tuple(index.uses_of(binding, scope))
        if not uses:
            # Bound only to run the module (`import pkg.source as source`, read nowhere):
            # once the module moves whole, its new home is what runs.
            home = owners.whole_module_home
            return () if home is None else (home,)
        for node in uses:
            parent = index.parents.get(node)
            if isinstance(parent, ast.Attribute) and parent.value is node:
                owned.append(owners.attribute_owners(parent.attr))
                readable.append(owners.attribute_readers(parent.attr))
            elif access := _NamedModuleMemberAccess.of(node, index.parents):
                owned.append(owners.access_owners(access))
                readable.append(owners.access_readers(access))
            elif whole := owners.whole_module_readers():
                readable.append(whole)
            else:
                return ()
        for reached in (owned, readable):
            common = frozenset.intersection(*reached) if reached else frozenset()
            if len(common) == 1:
                return tuple(common)
        return ()

    def localized_edits(
        self,
        parsed: ParsedModule,
        *,
        file_path: str,
        source: str,
        reader_module: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """A module-level alias whose sole owner is the reading module itself
        reads names the reader now declares: each `alias.Name` becomes `Name`
        and the alias import goes, instead of the reader importing a module
        that is about to stop existing or importing itself."""

        if not self.aliases:
            return ()
        index = parsed.fact(ModuleNodeIndex)
        local = tuple(
            binding
            for binding, owner in self.aliases
            if owner == reader_module and index.scope_of(binding.alias) is None
        )
        if not local:
            return ()
        geometry = SourceTextGeometry(source)
        return (
            geometry.nominal_edit(
                file_path=file_path,
                replacements=tuple(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start,
                        end_offset=end,
                        replacement_source=parent.attr,
                    )
                    for binding in local
                    for node in index.uses_of(binding.binding, None)
                    if isinstance(parent := index.parents.get(node), ast.Attribute)
                    for start, end in (geometry.required_node_offsets(parent),)
                ),
            ),
            ModuleImportMutation.remove_bound_names(
                file_path=file_path,
                names=tuple(binding.binding for binding in local),
                rationale="The reader declares every name the alias read.",
            ),
        )

    def rewrite(self, file_path: str, source: str) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(source)
        replacements = tuple(
            replacement
            for binding, owner in self.aliases
            for replacement in binding.replacements(geometry, owner)
        )
        return (
            *(
                (geometry.nominal_edit(file_path=file_path, replacements=replacements),)
                if replacements
                else ()
            ),
            *(edit for binding, owner in self.aliases for edit in binding.mutations(file_path, owner)),
        )


@dataclass(frozen=True)
class _SourceModuleObjectReads:
    """A consumer's `module.Name` reads of moved names through its bindings of the
    source module object, and its by-name accesses (`getattr(module, "Name")`,
    `monkeypatch.setattr(module, "Name", ...)`) of them. The move refuses when
    such a binding is used any other way, is rebound in the module's own scope,
    or when a name it would bind is already bound there to anything but that
    same moved declaration. A function, lambda or comprehension with its own
    variable of the binding's name shadows it only for its own uses
    (`ModuleNodeIndex.module_scope_names`). A module-level import that reaches
    the source module and is used only by the reads and accesses rewritten here
    has no reader left, and goes with them (`unread_bindings`)."""

    file_path: str
    reads: tuple[tuple[ast.Attribute, str], ...]
    accesses: tuple[tuple[ast.expr, _NamedModuleMemberAccess], ...]
    bound_names: frozenset[str]
    unread_bindings: tuple[tuple[str, ModuleImportScope], ...]
    imported_names: frozenset[str] = frozenset()

    @property
    def names(self) -> tuple[str, ...]:
        """The read names the consumer must now import: a name its top-level
        `from <source> import Name` already binds is rewritten with that import."""

        return tuple(
            sorted({name for _node, name in self.reads if name not in self.imported_names})
        )

    _MODULE_METADATA_ATTRS = frozenset(
        (
            "__name__",
            "__file__",
            "__package__",
            "__spec__",
            "__loader__",
            "__path__",
            "__doc__",
            "__cached__",
        )
    )

    @classmethod
    def _stored_only_for_module_metadata(
        cls,
        outermost: ast.expr,
        parents: Mapping[ast.AST, ast.AST],
        selector_context: CodemodSelectorContext,
    ) -> bool:
        """Whether `outermost` is stored only in a class attribute whose every read
        across the repository accesses module metadata (`__name__`, `__file__`, ...),
        never a moved symbol."""

        stmt = parents.get(outermost)
        attr_name: str | None = None
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if value is outermost:
                attr_name = name
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if value is outermost:
                attr_name = name
        if attr_name is None or stmt is None or not isinstance(parents.get(stmt), ast.ClassDef):
            return False
        for path, source in selector_context.sources_by_file_path.items():
            if attr_name not in source:
                continue
            if path not in selector_context.module_nodes_by_file_path:
                continue
            scanned = selector_context.parsed_module_for_source_path(path)
            scanned_parents = scanned.syntax_index.parent_index
            for _idx, call in scanned.syntax_index.indexed_nodes_of_type(ast.Call):
                match call:
                    case ast.Call(
                        func=ast.Name(id="getattr"),
                        args=[_, ast.Constant(value=str() as accessed), *_],
                    ) if accessed == attr_name:
                        return False
            for _idx, attr_node in scanned.syntax_index.indexed_nodes_of_type(ast.Attribute):
                if attr_node.attr != attr_name or not isinstance(attr_node.ctx, ast.Load):
                    continue
                match scanned_parents.get(attr_node):
                    case ast.Attribute(value=target, attr=meta_attr, ctx=ast.Load()) if (
                        target is attr_node and meta_attr in cls._MODULE_METADATA_ATTRS
                    ):
                        continue
                    case _:
                        return False
        return True

    @classmethod
    def of(
        cls,
        parsed: ParsedModule,
        identity: PythonModulePathIdentity,
        *,
        source_module_name: str,
        moved_names: frozenset[str],
        file_path: str,
        retargeted: frozenset[str] = frozenset(),
        source_removed: bool = False,
        selector_context: CodemodSelectorContext,
    ) -> _SourceModuleObjectReads:
        source_parts = tuple(source_module_name.split("."))
        if not any(
            True
            for node in parsed.fact(ModuleImportStatements).imports
            for _chain in cls._chains_of(node, identity, source_parts)
        ):
            return cls(file_path, (), (), frozenset(), ())
        index = parsed.fact(ModuleNodeIndex)
        cls._refuse_function_reads(index, identity, source_parts, moved_names, file_path, retargeted)
        imported = frozenset(
            chain
            for chain in cls._bound_chains(index, identity, source_parts)
            if chain[0] not in retargeted
        )
        chains, aliasing = cls._aliased_chains(parsed.module, imported)
        if not chains:
            return cls(file_path, (), (), frozenset(), ())
        bindings = index.bound_name_counts
        parents = index.parents
        reads: list[tuple[ast.Attribute, str]] = []
        accesses: list[tuple[ast.expr, _NamedModuleMemberAccess]] = []
        rewritten_loads: Counter[str] = Counter()
        for chain in chains:
            if index.module_scope_bindings(chain[0]) > 1:
                raise ValueError(
                    f"{file_path!r} rebinds {chain[0]!r}, which binds the source "
                    f"module {source_module_name!r}"
                )
            for node in index.module_scope_names(chain[0]):
                outermost, parts = cls._read_chain(node, parents, len(chain) + 1)
                if parts[: len(chain)] == chain and len(parts) > len(chain):
                    if parts[-1] in moved_names:
                        reads.append((outermost, parts[-1]))
                        rewritten_loads[chain[0]] += 1
                    elif source_removed:
                        raise ValueError(
                            f"{file_path!r} reads {'.'.join(parts)!r} through source module "
                            f"{source_module_name!r}, which moves whole without retargeting {chain[0]!r}"
                        )
                elif chain[: len(parts)] == parts and (
                    named := _NamedModuleMemberAccess.of(outermost, parents)
                ):
                    reached = (*parts, named.member_name)
                    if reached == chain:
                        raise ValueError(
                            f"{file_path!r} names {'.'.join(reached)!r}, which "
                            f"reaches the moved names, through {named.accessor!r}"
                        )
                    if parts == chain and named.member_name in moved_names:
                        accesses.append((outermost, named))
                        rewritten_loads[chain[0]] += 1
                elif parts == chain and outermost in aliasing:
                    continue
                elif parts == chain:
                    if not source_removed and cls._stored_only_for_module_metadata(
                        outermost, parents, selector_context
                    ):
                        continue
                    raise ValueError(
                        f"{file_path!r} uses the source module object "
                        f"{'.'.join(parts)!r} other than by reading an attribute"
                    )
        imported = frozenset(
            name
            for _node, name in reads
            if cls._imports_source_name(parsed, identity, source_module_name, name)
        )
        taken = tuple(
            sorted({name for _node, name in reads if bindings[name] and name not in imported})
        )
        if taken:
            raise ValueError(
                f"{file_path!r} already binds {taken!r}, which its source-module "
                "reads would be redirected to"
            )
        return cls(
            file_path,
            tuple(reads),
            tuple(accesses),
            frozenset(name for name, count in bindings.items() if count),
            cls._unread_bindings(parsed, chains, rewritten_loads),
            imported,
        )

    @staticmethod
    def _imports_source_name(
        parsed: ParsedModule,
        identity: PythonModulePathIdentity,
        source_module_name: str,
        name: str,
    ) -> bool:
        """Whether every binding of `name` is a top-level, runtime
        `from <source> import name`: the move rewrites that import to the name's
        owner, so `module.name` and `name` stay one object."""

        sites = parsed.fact(ModuleNodeIndex).binding_sites.get(name, ())
        return bool(sites) and all(
            isinstance(site, ast.ImportFrom)
            and site in parsed.module.body
            and identity.resolve_import_from_module(
                imported_module=site.module, level=site.level
            )
            == source_module_name
            and any(alias.name == name and alias.asname in (None, name) for alias in site.names)
            for site in sites
        )

    @staticmethod
    def _unread_bindings(
        parsed: ParsedModule,
        chains: frozenset[tuple[str, ...]],
        rewritten_loads: Counter[str],
    ) -> tuple[tuple[str, ModuleImportScope], ...]:
        """The module-level bindings that reach the source module and whose every
        load is a rewritten read or access, each with the import scope that binds
        it. A name several aliases bind (`import pkg.a, pkg.b`) stays: removing
        it would take the other modules' imports with it."""

        index = parsed.fact(ModuleNodeIndex)
        bound_by_alias = tuple(
            (name, scope)
            for scope in ModuleImportScope
            for name in scope.bindings(parsed.module)
        )
        alias_counts = Counter(name for name, _scope in bound_by_alias)
        scope_by_bound_name = {
            name: scope for name, scope in bound_by_alias if alias_counts[name] == 1
        }
        return tuple(
            sorted(
                (binding, scope_by_bound_name[binding])
                for binding in {chain[0] for chain in chains}
                if binding in scope_by_bound_name
                and rewritten_loads[binding]
                and rewritten_loads[binding] == index.module_scope_loads(binding)
            )
        )

    @staticmethod
    def _bound_chains(
        index: ModuleNodeIndex,
        identity: PythonModulePathIdentity,
        source_parts: tuple[str, ...],
    ) -> Iterator[tuple[str, ...]]:
        """The attribute chain that reaches the source module from each binding."""

        for node in index.imports:
            yield from _SourceModuleObjectReads._chains_of(node, identity, source_parts)

    @classmethod
    def _refuse_function_reads(
        cls,
        index: ModuleNodeIndex,
        identity: PythonModulePathIdentity,
        source_parts: tuple[str, ...],
        moved_names: frozenset[str],
        file_path: str,
        retargeted: frozenset[str],
    ) -> None:
        """A function binding the source module by its own import shadows the
        module-level name, so its `module.Name` reads are not this class's to
        rewrite; reading a moved name there would break once it leaves, so the
        move refuses, naming the function. A binding `_SourceModuleAliasRetargets`
        points at the names' one owner is already rewritten."""

        for node in index.imports:
            function = index.parents.get(node)
            while function is not None and not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = index.parents.get(function)
            if function is None:
                continue
            for chain in cls._chains_of(node, identity, source_parts):
                if chain[0] in retargeted:
                    continue
                for name in ast.walk(function):
                    if not (isinstance(name, ast.Name) and name.id == chain[0]):
                        continue
                    _outermost, parts = cls._read_chain(name, index.parents, len(chain) + 1)
                    if parts[: len(chain)] == chain and len(parts) > len(chain) and parts[-1] in moved_names:
                        raise ValueError(
                            f"{file_path!r} imports the source module {'.'.join(source_parts)!r} "
                            f"inside {function.name!r} and reads {parts[-1]!r} off it there, "
                            "which this move does not rewrite"
                        )

    @staticmethod
    def _chains_of(
        node: ast.Import | ast.ImportFrom,
        identity: PythonModulePathIdentity,
        source_parts: tuple[str, ...],
    ) -> Iterator[tuple[str, ...]]:
        """The attribute chain that reaches the source module from one import's bindings."""

        if isinstance(node, ast.Import):
            for alias in node.names:
                alias_parts = tuple(alias.name.split("."))
                if not alias_names(alias) and alias_parts[0] == source_parts[0]:
                    yield source_parts
                else:
                    for import_alias in alias_names(alias):
                        if source_parts[: len(alias_parts)] == alias_parts:
                            yield (import_alias, *source_parts[len(alias_parts) :])
        elif isinstance(node, ast.ImportFrom):
            package = identity.resolve_import_from_module(
                imported_module=node.module,
                level=node.level,
            )
            for alias in node.names:
                alias_parts = (*(package or "").split("."), alias.name)
                if package and source_parts[: len(alias_parts)] == alias_parts:
                    yield (
                        ImportBoundNameProjection(node).alias_bound_name(alias),
                        *source_parts[len(alias_parts) :],
                    )

    @classmethod
    def _aliased_chains(
        cls, module: ast.Module, imported: frozenset[tuple[str, ...]]
    ) -> tuple[frozenset[tuple[str, ...]], frozenset[ast.expr]]:
        """The bindings of the source module object: its imports, and each
        module-level `alias = <binding>` of one, transitively. An alias is one
        more binding whose reads are rewritten like the import's (rebinding it
        refuses as for any binding); the assignment's own spellings, the alias
        and the binding it copies, are not uses of the module object."""

        chains = set(imported)
        aliasing: set[ast.expr] = set()
        grew = True
        while grew:
            grew = False
            for statement in module.body:
                match statement:
                    case ast.Assign(targets=[ast.Name(id=alias) as target], value=value) if (
                        value not in aliasing and _SourceModuleObjectReads._spelled(value) in chains
                    ):
                        chains.add((alias,))
                        aliasing.update((value, target))
                        grew = True
        return frozenset(chains), frozenset(aliasing)

    @staticmethod
    def _spelled(node: ast.expr) -> tuple[str, ...] | None:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        return (node.id, *reversed(parts)) if isinstance(node, ast.Name) else None

    @staticmethod
    def _read_chain(
        node: ast.Name,
        parents: dict[ast.AST, ast.AST],
        depth: int,
    ) -> tuple[ast.expr, tuple[str, ...]]:
        outermost: ast.expr = node
        parts = [node.id]
        while len(parts) < depth:
            parent = parents.get(outermost)
            if not (isinstance(parent, ast.Attribute) and parent.value is outermost):
                break
            outermost = parent
            parts.append(parent.attr)
        return outermost, tuple(parts)

    def rewrite(
        self,
        source: str,
        module_objects: tuple[tuple[ast.expr, str], ...],
    ) -> NominalSourceEdit:
        """Each read becomes its bare name; each by-name access's module object
        becomes the binding of the module it now targets."""

        geometry = SourceTextGeometry(source)
        return geometry.nominal_edit(
            file_path=self.file_path,
            replacements=tuple(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=replacement,
                )
                for node, replacement in (*self.reads, *module_objects)
                for start, end in (geometry.required_node_offsets(node),)
            ),
        )


@dataclass(frozen=True, kw_only=True)
class SourceTopLevelSymbolClosureMoveCarrier:
    """Shared source/destination carrier for closure-checked symbol moves."""

    source_path: str
    destination_path: str
    rationale: str = ""


@dataclass(frozen=True, kw_only=True)
class SourceTopLevelSymbolClosureMoveRequest:
    """Agent-authored request for one dependency-checked symbol move."""

    selection: SourceTopLevelSymbolMoveSelection
    destination_path: str
    maximum_moved_symbol_count: int | None
    rationale: str = ""

    @property
    def source_path(self) -> str:
        return self.selection.source_path


_NOQA_F401_RE = re.compile(
    r"#\s*noqa\b(?:\s*:\s*[^#\n]*\bF401\b|\s*(?:$|\())",
    re.IGNORECASE,
)


def _stranded_noqa_f401_imports(
    source_table: ModuleSymbolTable,
    *,
    removed_import_names: frozenset[str],
    kept_reexports: frozenset[str],
) -> tuple[str, ...]:
    """Top-level `# noqa: F401` (or bare `# noqa`) imports left behind in an emptied
    source module that are neither removed nor re-exported."""

    source_lines = source_table.source.splitlines()
    stranded: list[str] = []
    for statement in source_table.module.body:
        if not isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        start = max(0, statement.lineno - 1)
        end = min(len(source_lines), statement.end_lineno or statement.lineno)
        if not any(_NOQA_F401_RE.search(line) for line in source_lines[start:end]):
            continue
        projection = ImportBoundNameProjection(statement)
        for alias in statement.names:
            bound_name = projection.alias_bound_name(alias)
            if (
                bound_name
                and bound_name not in removed_import_names
                and bound_name not in kept_reexports
                and bound_name not in source_table.explicit_reexport_bound_names
            ):
                stranded.append(f"{alias.name} (line {statement.lineno})")
    return tuple(stranded)


_INERT_MOVE_DECORATORS = frozenset(
    (
        "builtins.staticmethod",
        "builtins.classmethod",
        "builtins.property",
        "abc.abstractmethod",
        "dataclasses.dataclass",
        "functools.cache",
        "functools.cached_property",
        "functools.lru_cache",
        "functools.total_ordering",
        "contextlib.contextmanager",
        "contextlib.asynccontextmanager",
        "typing.final",
        "typing.overload",
        "typing.override",
        "typing.runtime_checkable",
        "typing_extensions.final",
        "typing_extensions.overload",
        "typing_extensions.override",
        "typing_extensions.runtime_checkable",
        "numba.njit",
        "numba.jit",
        "numba.vectorize",
        "numba.guvectorize",
        "numba.stencil",
        "numba.cfunc",
        "numba.core.decorators.njit",
        "numba.core.decorators.jit",
    )
)
_INERT_JIT_DECORATOR_NAMES = frozenset(
    (
        "njit",
        "jit",
        "vectorize",
        "guvectorize",
        "stencil",
        "cfunc",
    )
)
_INERT_MOVE_DECORATOR_SHORT_NAMES = frozenset(
    name.rpartition(".")[2] for name in _INERT_MOVE_DECORATORS
)
_REGISTERING_METACLASS_OR_BASE_NAMES = frozenset(("AutoRegisterMeta", DeclaredFamily.__name__))
_REGISTERING_EXTERNAL_PACKAGE_PREFIXES = ("metaclass_registry.",)
_SELF_OWNED_METACLASS_NAMES = frozenset(("AutoRegisterMeta",))
_INERT_REGISTRATION_BASE_NAMES = frozenset(
    (
        "object",
        "ABC",
        "Generic",
        "Protocol",
        "Enum",
        "IntEnum",
        "StrEnum",
        "IntFlag",
        "Flag",
    )
)


class _EmptyDictOrNoneProbe(ShallowAstNodeProbe):
    """Whether an expression is a fresh empty dict (`{}`, `dict()`) or `None`."""

    is_self_owned: bool = False

    def visit_Dict(self, node: ast.Dict) -> None:
        self.is_self_owned = not node.keys

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_self_owned = node.value is None

    def visit_Call(self, node: ast.Call) -> None:
        self.is_self_owned = (
            ExpressionReference.decoded(node.func).qualified_name == "dict"
            and not node.args
            and not node.keywords
        )

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_self_owned


class _EmptySequenceOrNoneProbe(ShallowAstNodeProbe):
    """Whether an expression is `None` or an empty sequence (`[]`, `()`, `list()`, `tuple()`)."""

    is_empty: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_empty = node.value is None

    def visit_List(self, node: ast.List) -> None:
        self.is_empty = not node.elts

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.is_empty = not node.elts

    def visit_Call(self, node: ast.Call) -> None:
        self.is_empty = (
            ExpressionReference.decoded(node.func).qualified_name in {"list", "tuple"}
            and not node.args
            and not node.keywords
        )

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_empty


class _StarredExprProbe(ShallowAstNodeProbe):
    """Whether an argument expression is starred (`*args`)."""

    is_starred: bool = False

    def visit_Starred(self, node: ast.Starred) -> None:
        self.is_starred = True

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_starred


class _SelfOwnedRegistryConfigProbe(ShallowAstNodeProbe):
    """Whether a `RegistryConfig(...)` expression allocates only a class-owned registry."""

    is_self_owned: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_self_owned = node.value is None

    def visit_Call(self, node: ast.Call) -> None:
        if ExpressionReference.decoded(node.func).terminal_name != "RegistryConfig":
            return
        if any(_StarredExprProbe.matches(arg) for arg in node.args):
            return
        keywords = CallKeywords.of(node.keywords)
        if keywords.splats:
            return
        kw_map = {entry.name: entry.value for entry in keywords.named}
        dict_expr = kw_map.get("registry_dict")
        if dict_expr is None and node.args:
            dict_expr = node.args[0]
        if dict_expr is None or not _EmptyDictOrNoneProbe.matches(dict_expr):
            return
        sec_expr = kw_map.get("secondary_registries")
        if sec_expr is None and len(node.args) >= 5:
            sec_expr = node.args[4]
        if sec_expr is not None and not _EmptySequenceOrNoneProbe.matches(sec_expr):
            return
        self.is_self_owned = True

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_self_owned


class _SelfOwnedRegistryAttrRule(Family, ABC, root=True):
    """Class-attribute validation rule for self-owned per-root registries."""

    @classmethod
    @abstractmethod
    def allows_value(cls, node: ast.expr) -> bool:
        raise NotImplementedError

    @classmethod
    def for_attr(cls, name: str) -> type[_SelfOwnedRegistryAttrRule] | None:
        try:
            return cls.decode(name)
        except LookupError:
            return None

    @classmethod
    def attr_names(cls) -> frozenset[str]:
        return frozenset(member.family_name for member in cls.members())


class _RegistryAttrRule(_SelfOwnedRegistryAttrRule, name="__registry__"):
    @classmethod
    def allows_value(cls, node: ast.expr) -> bool:
        return _EmptyDictOrNoneProbe.matches(node)


class _SecondaryRegistriesAttrRule(
    _SelfOwnedRegistryAttrRule, name="__secondary_registries__"
):
    @classmethod
    def allows_value(cls, node: ast.expr) -> bool:
        return _EmptySequenceOrNoneProbe.matches(node)


class _RegistryConfigAttrRule(_SelfOwnedRegistryAttrRule, name="__registry_config__"):
    @classmethod
    def allows_value(cls, node: ast.expr) -> bool:
        return _SelfOwnedRegistryConfigProbe.matches(node)


class _ExternalRegistryAttrProbe(ShallowAstNodeProbe):
    """Inspect a class-body statement for bindings to external registry targets."""

    handled: bool = False
    declares_external: bool = False

    def _check_attr_value(self, attr_name: str, value: ast.expr) -> None:
        rule = _SelfOwnedRegistryAttrRule.for_attr(attr_name)
        if rule is not None and not rule.allows_value(value):
            self.declares_external = True

    def visit_Assign(self, node: ast.Assign) -> None:
        self.handled = True
        for target in node.targets:
            name = ExpressionReference.decoded(target).identifier
            if name is not None:
                self._check_attr_value(name, node.value)
            elif (
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((node,))
                & _SelfOwnedRegistryAttrRule.attr_names()
            ):
                self.declares_external = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.handled = True
        name = ExpressionReference.decoded(node.target).identifier
        if name is not None:
            for value in StatementValues.of((node,)).values:
                self._check_attr_value(name, value)
        elif (
            LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((node,))
            & _SelfOwnedRegistryAttrRule.attr_names()
        ):
            self.declares_external = True

    @classmethod
    def body_declares_external(cls, body: Iterable[ast.stmt]) -> bool:
        for stmt in body:
            probe = cls()
            probe.visit(stmt)
            if probe.declares_external:
                return True
            if not probe.handled and (
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt,))
                & _SelfOwnedRegistryAttrRule.attr_names()
            ):
                return True
        return False


def _decorator_is_inert_for_move(
    context: CodemodSelectorContext,
    source_module: ParsedModule,
    decorator: ast.expr,
) -> bool:
    callee = decorator.func if isinstance(decorator, ast.Call) else decorator
    witness = context.execution_snapshot().module_binding_proof.reference_or_builtin_witness_at(
        source_module, callee, line=decorator.lineno
    )
    if witness is not None:
        if witness.qualified_name in _INERT_MOVE_DECORATORS:
            return True
        short_name = witness.qualified_name.rpartition(".")[2]
        return short_name == "njit" or (
            short_name in _INERT_JIT_DECORATOR_NAMES
            and "numba" in witness.qualified_name.lower()
        )
    if isinstance(callee, ast.Name):
        return callee.id in _INERT_MOVE_DECORATOR_SHORT_NAMES
    if isinstance(callee, ast.Attribute):
        return callee.attr in _INERT_MOVE_DECORATOR_SHORT_NAMES
    return False


def _metaclass_short_name(class_node: ast.ClassDef) -> str | None:
    for kw in class_node.keywords:
        if kw.arg == "metaclass":
            return ast.unparse(kw.value).rpartition(".")[2]
    return None


def _class_declares_external_registry_target(class_node: ast.ClassDef) -> bool:
    meta_name = _metaclass_short_name(class_node)
    if meta_name is not None and meta_name not in _SELF_OWNED_METACLASS_NAMES:
        return True
    for kw in CallKeywords.of(class_node.keywords).named:
        if kw.name == "registry_config" and not _SelfOwnedRegistryConfigProbe.matches(
            kw.value
        ):
            return True
    return _ExternalRegistryAttrProbe.body_declares_external(class_node.body)


def _qualified_name_is_registering(qualified_name: str) -> bool:
    if qualified_name.rpartition(".")[2] in _REGISTERING_METACLASS_OR_BASE_NAMES:
        return True
    return qualified_name == "metaclass_registry" or any(
        qualified_name.startswith(prefix)
        for prefix in _REGISTERING_EXTERNAL_PACKAGE_PREFIXES
    )


def _unwrap_generic_base(expr: ast.expr) -> ast.expr:
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    return expr


def _class_def_for_indexed(
    context: CodemodSelectorContext,
    anc_file_path: str,
    anc_qualname: str,
) -> tuple[ParsedModule, ast.ClassDef] | None:
    if anc_file_path not in context.sources_by_file_path:
        return None
    try:
        resolved = ResolvedClassTarget.from_rewrite_target(
            context,
            SourceRewriteTarget.for_symbol(anc_file_path, anc_qualname),
        )
    except (ValueError, NeedsInput):
        return None
    return context.parsed_module_for_source_path(anc_file_path), resolved.node


def _linearized_or_direct_bases(
    context: CodemodSelectorContext,
    symbol: str,
) -> tuple[tuple[str, ...], bool]:
    verdicts = context.execution_snapshot().class_overlap_verdicts
    class_index = verdicts.class_index
    indexed = class_index.class_for(symbol)
    if indexed is None:
        return (), False
    try:
        return verdicts.linearized(symbol), True
    except (ValueError, NeedsInput):
        ordered: list[str] = []
        seen: set[str] = set()
        queue: list[str] = [symbol]
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            ordered.append(current)
            current_class = class_index.class_for(current)
            if current_class is not None:
                queue.extend(current_class.resolved_base_symbols)
        return tuple(ordered), False


def _symbol_declares_registration(
    context: CodemodSelectorContext,
    symbol: str,
    *,
    visited: frozenset[str] = frozenset(),
) -> bool:
    if symbol in visited:
        return False
    next_visited = visited | {symbol}
    snapshot = context.execution_snapshot()
    class_index = snapshot.class_overlap_verdicts.class_index
    order, _ = _linearized_or_direct_bases(context, symbol)
    for anc_symbol in order:
        if _qualified_name_is_registering(anc_symbol):
            return True
        anc = class_index.class_for(anc_symbol)
        if anc is None:
            continue
        if (
            anc.declares_autoregister_meta
            or anc.is_registration_authority
            or "__init_subclass__" in anc.method_names
        ):
            return True
        if any(
            _qualified_name_is_registering(meta)
            for meta in anc.metaclass_names
        ) or any(
            _qualified_name_is_registering(base)
            for base in anc.declared_base_names
        ):
            return True
        located = _class_def_for_indexed(
            context, anc.file_path, anc.qualname
        )
        if located is None:
            continue
        anc_module, anc_node = located
        if _metaclass_declares_registration(
            context, anc_module, anc_node, visited=next_visited
        ):
            return True
        for base in anc_node.bases:
            base_expr = _unwrap_generic_base(base)
            witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
                anc_module, base_expr, line=base_expr.lineno
            )
            if witness is not None and _qualified_name_is_registering(
                witness.qualified_name
            ):
                return True
    return False


def _has_unknown_external_base(
    context: CodemodSelectorContext,
    symbol: str,
    order: tuple[str, ...],
) -> bool:
    indexed = context.execution_snapshot().class_overlap_verdicts.class_index.class_for(symbol)
    if indexed is None:
        return True
    resolved_short_names = {entry.rpartition(".")[2] for entry in order}
    allowed_names = (
        resolved_short_names
        | _INERT_REGISTRATION_BASE_NAMES
        | _REGISTERING_METACLASS_OR_BASE_NAMES
    )
    return any(
        base.rpartition(".")[2] not in allowed_names
        for base in indexed.declared_base_names
    )


def _metaclass_declares_registration(
    context: CodemodSelectorContext,
    source_module: ParsedModule,
    class_node: ast.ClassDef,
    *,
    visited: frozenset[str] = frozenset(),
) -> bool:
    binding_proof = context.execution_snapshot().module_binding_proof
    for kw in class_node.keywords:
        if kw.arg != "metaclass":
            continue
        if _qualified_name_is_registering(ast.unparse(kw.value)):
            return True
        witness = binding_proof.reference_or_builtin_witness_at(
            source_module, kw.value, line=kw.value.lineno
        )
        if witness is not None and (
            _qualified_name_is_registering(witness.qualified_name)
            or _symbol_declares_registration(
                context, witness.qualified_name, visited=visited
            )
        ):
            return True
    return False


class _FalsyConstantProbe(ShallowAstNodeProbe):
    """Whether an AST expression is a literal `None` or `False` constant."""

    is_falsy_constant: bool = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_falsy_constant = node.value in (None, False)

    @classmethod
    def matches(cls, node: ast.expr) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_falsy_constant


class _RegistryDictAssignProbe(ast.NodeVisitor):
    """Whether a statement subtree assigns `<cls_param>.__registry__ = {}` (or `None`)."""

    def __init__(self, target_qualified_name: str) -> None:
        self.target_qualified_name = target_qualified_name
        self.allocates_registry = False

    def visit_Assign(self, node: ast.Assign) -> None:
        if _EmptyDictOrNoneProbe.matches(node.value):
            for target in node.targets:
                if (
                    ExpressionReference.decoded(target).qualified_name
                    == self.target_qualified_name
                ):
                    self.allocates_registry = True
                    return
        self.generic_visit(node)


class _InitSubclassRegistryProbe(ShallowAstNodeProbe):
    """Whether a class body defines `__init_subclass__` allocating `cls.__registry__ = {}`
    for any keyword in `root_keywords`."""

    def __init__(self, root_keywords: frozenset[str]) -> None:
        self.root_keywords = root_keywords
        self.allocates = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name != "__init_subclass__":
            return
        param_names = {
            arg.arg
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        }
        if not (param_names & self.root_keywords):
            return
        cls_param = node.args.args[0].arg if node.args.args else "cls"
        assign_probe = _RegistryDictAssignProbe(f"{cls_param}.__registry__")
        assign_probe.visit(node)
        if assign_probe.allocates_registry:
            self.allocates = True


def _init_subclass_allocates_own_registry_for_keywords(
    anc_node: ast.ClassDef,
    root_keywords: frozenset[str],
) -> bool:
    """Whether `anc_node.__init_subclass__` allocates a fresh per-root
    `cls.__registry__ = {}` when called with one of `root_keywords`."""

    if not root_keywords:
        return False
    probe = _InitSubclassRegistryProbe(root_keywords)
    for stmt in anc_node.body:
        probe.visit(stmt)
        if probe.allocates:
            return True
    return False


def _moved_class_establishes_self_owned_registry(
    moved_anc: ast.ClassDef,
    anc_node: ast.ClassDef,
) -> bool:
    """Whether `moved_anc` initializes its own isolated registry on `anc_node`
    (for example `class State(KeyedAutoRegistry, registry_key='name'):`)."""

    root_keywords = frozenset(
        kw.name
        for kw in CallKeywords.of(moved_anc.keywords).named
        if kw.name != "metaclass" and not _FalsyConstantProbe.matches(kw.value)
    )
    if not _init_subclass_allocates_own_registry_for_keywords(anc_node, root_keywords):
        return False
    return not _class_declares_external_registry_target(moved_anc)


def _class_has_import_time_registration(
    context: CodemodSelectorContext,
    source_module: ParsedModule,
    class_node: ast.ClassDef,
    *,
    moved_class_defs_by_symbol: Mapping[str, ast.ClassDef] | None = None,
) -> bool:
    symbol = f"{source_module.module_name}.{class_node.name}"
    has_registration = (
        _metaclass_declares_registration(context, source_module, class_node)
        or _symbol_declares_registration(context, symbol)
    )
    if not has_registration:
        return False
    if moved_class_defs_by_symbol is None:
        return True
    order, linearized_ok = _linearized_or_direct_bases(context, symbol)
    if not order:
        return True
    class_index = context.execution_snapshot().class_overlap_verdicts.class_index
    moved_ancestors: list[ast.ClassDef] = []
    for anc_symbol in order:
        moved_anc = moved_class_defs_by_symbol.get(anc_symbol)
        if moved_anc is not None:
            if _class_declares_external_registry_target(moved_anc):
                return True
            if not linearized_ok and _has_unknown_external_base(
                context, anc_symbol, order
            ):
                return True
            moved_ancestors.append(moved_anc)
            continue
        short_name = anc_symbol.rpartition(".")[2]
        if (
            short_name in _REGISTERING_METACLASS_OR_BASE_NAMES
            or short_name in _INERT_REGISTRATION_BASE_NAMES
        ):
            continue
        anc = class_index.class_for(anc_symbol)
        if anc is None:
            return True
        if _symbol_declares_registration(context, anc_symbol):
            located = _class_def_for_indexed(context, anc.file_path, anc.qualname)
            if located is not None and any(
                _moved_class_establishes_self_owned_registry(moved_root, located[1])
                for moved_root in moved_ancestors
            ):
                continue
            return True
        if not linearized_ok and _has_unknown_external_base(
            context, anc_symbol, order
        ):
            return True
    return False


def _noqa_f401_bound_names(source_table: ModuleSymbolTable) -> frozenset[str]:
    """Bound names on import statements carrying `# noqa: F401` or bare `# noqa`."""

    source_lines = source_table.source.splitlines()
    protected: set[str] = set()
    for scope in ModuleImportScope:
        for statement in scope.import_statements(source_table.module):
            start = max(0, statement.lineno - 1)
            end = min(len(source_lines), statement.end_lineno or statement.lineno)
            if not any(_NOQA_F401_RE.search(line) for line in source_lines[start:end]):
                continue
            projection = ImportBoundNameProjection(statement)
            for alias in statement.names:
                bound_name = projection.alias_bound_name(alias)
                if bound_name:
                    protected.add(bound_name)
    return frozenset(protected)


def _destination_package_init_path(destination_path: str) -> str | None:
    """Return the immediate package `__init__.py` path for a non-init submodule."""

    dest = PurePosixPath(destination_path)
    if dest.name == PACKAGE_INIT_FILE_NAME or dest.parent == dest:
        return None
    return (dest.parent / PACKAGE_INIT_FILE_NAME).as_posix()


def _table_runtime_imports_module(
    table: ModuleSymbolTable,
    target_module_name: str,
    import_graph: SourceModuleImportGraph,
) -> bool:
    """Whether `table` executes a runtime import that loads `target_module_name`."""

    for bindings in table.import_bindings_by_name.values():
        for binding in bindings:
            if binding.request.scope is not ModuleImportScope.RUNTIME:
                continue
            ident = binding.identity(import_graph, table.file_path)
            if ident is not None and ident.imports_module(target_module_name):
                return True
    return False


def _source_runtime_imports_package(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    package_name: str,
) -> bool:
    """Whether importing `source_table` executes `package_name`'s `__init__.py`."""

    import_graph = context.module_import_graph
    source_module_name = import_graph.module_name_for_file_path(source_table.file_path)
    if source_module_name is not None and (
        source_module_name == package_name
        or source_module_name.startswith(f"{package_name}.")
    ):
        return True
    return _table_runtime_imports_module(source_table, package_name, import_graph)


class _DunderPathNameProbe(ShallowAstNodeProbe):
    """Whether an expression is the identifier `__path__`."""

    is_dunder_path: bool = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_dunder_path = node.id == "__path__"


class _CalleeTerminalNameProbe(ShallowAstNodeProbe):
    """Extract the terminal identifier from a bare name or attribute call target."""

    terminal_name: str | None = None

    def visit_Name(self, node: ast.Name) -> None:
        self.terminal_name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.terminal_name = node.attr


class _PackageDynamicSubmoduleDiscoveryProbe(ast.NodeVisitor):
    """Detect whether a package `__init__.py` dynamically discovers and imports
    sibling submodules via `pkgutil.iter_modules(__path__)` or `walk_packages(__path__, ...)`."""

    _ITER_NAMES: ClassVar[frozenset[str]] = frozenset({"iter_modules", "walk_packages"})
    _IMPORT_NAMES: ClassVar[frozenset[str]] = frozenset({"import_module", "__import__"})

    def __init__(self) -> None:
        self.iterates_path = False
        self.imports_modules = False

    def visit_Call(self, node: ast.Call) -> None:
        callee_probe = _CalleeTerminalNameProbe()
        callee_probe.visit(node.func)
        callee = callee_probe.terminal_name
        if callee in self._ITER_NAMES and self._passes_dunder_path(node):
            self.iterates_path = True
        elif callee in self._IMPORT_NAMES:
            self.imports_modules = True
        self.generic_visit(node)

    @staticmethod
    def _passes_dunder_path(call: ast.Call) -> bool:
        if call.args:
            probe = _DunderPathNameProbe()
            probe.visit(call.args[0])
            if probe.is_dunder_path:
                return True
        for keyword in call.keywords:
            if keyword.arg == "path":
                probe = _DunderPathNameProbe()
                probe.visit(keyword.value)
                if probe.is_dunder_path:
                    return True
        return False


def _package_init_dynamically_discovers_submodules(module: ast.Module) -> bool:
    """Whether `module` (`pkg/__init__.py`) discovers and imports sibling modules via `__path__`."""

    probe = _PackageDynamicSubmoduleDiscoveryProbe()
    probe.visit(module)
    return probe.iterates_path and probe.imports_modules


def _package_init_runtime_imports_module(
    context: CodemodSelectorContext,
    destination_path: str,
    dest_module_name: str,
) -> bool:
    """Whether `destination_path`'s package `__init__.py` already runtime-imports it
    (either statically or via `pkgutil.iter_modules(__path__)` / `walk_packages`)."""

    pkg_init_path = _destination_package_init_path(destination_path)
    if pkg_init_path is None or pkg_init_path not in context.sources_by_file_path:
        return False
    pkg_init_table = ModuleSymbolTable(
        file_path=pkg_init_path,
        source=context.sources_by_file_path[pkg_init_path],
        module=context.module_nodes_by_file_path[pkg_init_path],
    )
    if _package_init_dynamically_discovers_submodules(pkg_init_table.module):
        return True
    return _table_runtime_imports_module(
        pkg_init_table,
        dest_module_name,
        context.module_import_graph,
    )


def _registration_import_source(
    dest_module_name: str,
    *,
    target_explicit_names: frozenset[str],
) -> str:
    """Render a lint-clean (`F401`-free) runtime import statement for `dest_module_name`."""

    if "." in dest_module_name:
        pkg_name, _, leaf_name = dest_module_name.rpartition(".")
        if leaf_name not in target_explicit_names:
            return f"from {pkg_name} import {leaf_name} as {leaf_name}\n"
        return f"import {dest_module_name}\n"
    if dest_module_name not in target_explicit_names:
        return f"import {dest_module_name} as {dest_module_name}\n"
    return f"import {dest_module_name}\n"


def _destination_is_existing_runtime_owner(
    context: CodemodSelectorContext,
    *,
    source_table: ModuleSymbolTable,
    destination_table: ModuleSymbolTable,
    dest_module_name: str,
    destination_is_new: bool,
) -> bool:
    """Whether `destination_table` is an existing module already reached at runtime:
    either it already runtime-imports `source_table` (reverse colocation back into
    an owner module), another indexed module runtime-imports it, or its package
    `__init__.py` runtime-imports it."""

    if destination_is_new or not dest_module_name:
        return False
    import_graph = context.module_import_graph
    source_module_name = import_graph.module_name_for_file_path(source_table.file_path)
    if source_module_name and _table_runtime_imports_module(
        destination_table, source_module_name, import_graph
    ):
        return True
    if any(
        importer != dest_module_name and dest_module_name in imported
        for importer, imported in import_graph.import_edges_by_module.items()
    ):
        return True
    if "." in dest_module_name and _package_init_runtime_imports_module(
        context, destination_table.file_path, dest_module_name
    ):
        return True
    return False


class DestinationRegistrationWiring(Case):
    """How a symbol move wires runtime registration imports for its destination."""

    @classmethod
    def from_options(
        cls,
        *,
        wire_package_init: bool = False,
        import_destination_from_source: bool = False,
        existing_destination_owner: bool = False,
    ) -> type[DestinationRegistrationWiring]:
        """Decode CLI/API booleans once at the boundary into the nominal wiring case."""

        if existing_destination_owner:
            if wire_package_init or import_destination_from_source:
                raise ValueError(
                    "existing_destination_owner cannot be combined with "
                    "wire_package_init or import_destination_from_source"
                )
            return ExistingDestinationOwnerWiring
        if wire_package_init and import_destination_from_source:
            return PackageInitAndSourceImportWiring
        if wire_package_init:
            return PackageInitRegistrationWiring
        if import_destination_from_source:
            return SourceImportRegistrationWiring
        return NoDestinationRegistrationWiring

    @classmethod
    def extra_package_inits(
        cls,
        destination_path: str,
        existing_sources: Mapping[str, str],
    ) -> tuple[str, ...]:
        del destination_path, existing_sources
        return ()

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        del context, source_table, destination_table, dest_module_name, destination_is_new
        return False

    @classmethod
    def wires_left_behind_source_subclasses(
        cls,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_module_name: str,
        dest_module_name: str,
    ) -> bool:
        del source_table, destination_table, source_module_name, dest_module_name
        return False

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        del (
            context,
            source_table,
            destination_table,
            source_already_imports_destination,
            source_already_imports_destination_package,
            source_is_emptied,
            destination_imports_source,
            destination_is_new,
            rationale,
            destination_runtime_import_sources,
            source_runtime_import_sources,
            needs_registration_wiring,
            self_owned_complete_registration_move,
            wire_source_for_left_behind_subclasses,
        )
        return ()


class _WiresPackageInit:
    """Capability: wire the moved destination submodule into its package `__init__.py`."""

    @classmethod
    def extra_package_inits(
        cls,
        destination_path: str,
        existing_sources: Mapping[str, str],
    ) -> tuple[str, ...]:
        init_path = _destination_package_init_path(destination_path)
        own = (
            (init_path,)
            if init_path is not None and init_path not in existing_sources
            else ()
        )
        return tuple(
            dict.fromkeys(
                (*own, *super().extra_package_inits(destination_path, existing_sources))
            )
        )

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        return (
            "." in dest_module_name
            and _destination_package_init_path(destination_table.file_path) is not None
        ) or super().satisfies_source_runtime_import(
            context=context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=destination_is_new,
        )

    @classmethod
    def wires_left_behind_source_subclasses(
        cls,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_module_name: str,
        dest_module_name: str,
    ) -> bool:
        del source_table
        if "." not in dest_module_name:
            return False
        dest_pkg = dest_module_name.rpartition(".")[0]
        return (
            source_module_name.rpartition(".")[0] == dest_pkg
            and _destination_package_init_path(destination_table.file_path) is not None
        )

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        import_graph = context.module_import_graph
        dest_module_name = import_graph.module_name_for_file_path(
            destination_table.file_path
        )
        source_module_name = import_graph.module_name_for_file_path(
            source_table.file_path
        )
        added_dest_edges = (
            ((dest_module_name, destination_runtime_import_sources),)
            if dest_module_name is not None and destination_runtime_import_sources
            else ()
        )
        added_source_edges = (
            ((source_module_name, source_runtime_import_sources),)
            if source_module_name is not None and source_runtime_import_sources
            else ()
        )
        added_edges = (*added_dest_edges, *added_source_edges)
        pkg_edits_list: list[ModuleImportMutation] = []
        skip_eager_pkg_init = (
            not needs_registration_wiring
            and not wire_source_for_left_behind_subclasses
            and self_owned_complete_registration_move
        )
        if not skip_eager_pkg_init:
            pkg_init_path = _destination_package_init_path(destination_table.file_path)
            if dest_module_name is None or "." not in dest_module_name or pkg_init_path is None:
                raise ValueError(
                    f"Package __init__.py registration wiring requires a package submodule destination; "
                    f"got {destination_table.file_path!r}"
                )
            if pkg_init_path not in context.sources_by_file_path:
                raise ValueError(
                    f"Package __init__.py {pkg_init_path!r} is missing from the source index"
                )
            pkg_init_table = ModuleSymbolTable(
                file_path=pkg_init_path,
                source=context.sources_by_file_path[pkg_init_path],
                module=context.module_nodes_by_file_path[pkg_init_path],
            )
            pkg_module_name = dest_module_name.rpartition(".")[0]
            if not _package_init_runtime_imports_module(
                context, destination_table.file_path, dest_module_name
            ):
                cycle = import_graph.runtime_cycle_for_added_edge(
                    pkg_module_name,
                    dest_module_name,
                    added_runtime_import_sources=added_edges,
                )
                if cycle is not None:
                    raise NeedsInput(
                        f"wiring `{dest_module_name}` into `{pkg_init_path}` creates a top-level "
                        f"import cycle: {' -> '.join(cycle)} (importing any submodule of "
                        f"`{pkg_module_name}` runs `{pkg_init_path}` first)",
                        NeededInput.SOURCE_CHANGE,
                    )
                pkg_edits_list.append(
                    ModuleImportMutation.from_source(
                        file_path=pkg_init_path,
                        import_source=_registration_import_source(
                            dest_module_name,
                            target_explicit_names=pkg_init_table.explicit_names,
                        ),
                        scope=ModuleImportScope.RUNTIME,
                        rationale=rationale
                        or (
                            f"Register destination submodule {dest_module_name!r} "
                            f"in package init {pkg_init_path!r}."
                        ),
                    )
                )
            if wire_source_for_left_behind_subclasses and source_module_name is not None:
                cls._append_source_pkg_init_wiring(
                    pkg_edits_list,
                    import_graph=import_graph,
                    pkg_init_path=pkg_init_path,
                    pkg_init_table=pkg_init_table,
                    pkg_module_name=pkg_module_name,
                    source_module_name=source_module_name,
                    added_edges=added_edges,
                    rationale=rationale,
                )
        pkg_edits = tuple(pkg_edits_list)
        downstream = super().wiring_edits(
            context,
            source_table=source_table,
            destination_table=destination_table,
            source_already_imports_destination=source_already_imports_destination,
            source_already_imports_destination_package=source_already_imports_destination_package,
            source_is_emptied=source_is_emptied,
            destination_imports_source=destination_imports_source,
            destination_is_new=destination_is_new,
            rationale=rationale,
            destination_runtime_import_sources=destination_runtime_import_sources,
            source_runtime_import_sources=source_runtime_import_sources,
            needs_registration_wiring=needs_registration_wiring,
            self_owned_complete_registration_move=self_owned_complete_registration_move,
            wire_source_for_left_behind_subclasses=wire_source_for_left_behind_subclasses,
        )
        fallback_source_edits: tuple[ModuleImportMutation, ...] = ()
        needs_source_fallback = (
            not skip_eager_pkg_init
            and not source_is_emptied
            and not source_already_imports_destination_package
        )
        if (
            needs_source_fallback
            and dest_module_name is not None
            and not any(
                edit.file_path == source_table.file_path for edit in downstream
            )
        ):
            if destination_imports_source:
                raise ValueError(
                    f"Cannot wire runtime import of {dest_module_name!r} into "
                    f"{source_table.file_path!r} while {destination_table.file_path!r} "
                    "imports source-local declarations: source and destination would import each other"
                )
            if source_module_name is not None:
                src_cycle = import_graph.runtime_cycle_for_added_edge(
                    source_module_name,
                    dest_module_name,
                    added_runtime_import_sources=added_edges,
                )
                if src_cycle is not None:
                    raise NeedsInput(
                        f"wiring runtime import of `{dest_module_name}` into "
                        f"`{source_table.file_path}` creates a top-level import cycle: "
                        f"{' -> '.join(src_cycle)}",
                        NeededInput.SOURCE_CHANGE,
                    )
            fallback_source_edits = (
                ModuleImportMutation.from_source(
                    file_path=source_table.file_path,
                    import_source=_registration_import_source(
                        dest_module_name,
                        target_explicit_names=source_table.explicit_names,
                    ),
                    scope=ModuleImportScope.RUNTIME,
                    rationale=rationale
                    or (
                        f"Ensure importing {source_table.file_path!r} loads "
                        f"registered destination {dest_module_name!r}."
                    ),
                ),
            )
        return (*pkg_edits, *downstream, *fallback_source_edits)

    @classmethod
    def _append_source_pkg_init_wiring(
        cls,
        pkg_edits_list: list[ModuleImportMutation],
        *,
        import_graph: SourceModuleImportGraph,
        pkg_init_path: str,
        pkg_init_table: ModuleSymbolTable,
        pkg_module_name: str,
        source_module_name: str,
        added_edges: tuple[tuple[str, tuple[str, ...]], ...],
        rationale: str,
    ) -> None:
        if source_module_name.rpartition(".")[0] != pkg_module_name:
            return
        if _package_init_dynamically_discovers_submodules(pkg_init_table.module) or (
            _table_runtime_imports_module(
                pkg_init_table, source_module_name, import_graph
            )
        ):
            return
        src_pkg_cycle = import_graph.runtime_cycle_for_added_edge(
            pkg_module_name,
            source_module_name,
            added_runtime_import_sources=added_edges,
        )
        if src_pkg_cycle is not None:
            raise NeedsInput(
                f"wiring `{source_module_name}` (for retained registered subclasses) "
                f"into `{pkg_init_path}` creates a top-level import cycle: "
                f"{' -> '.join(src_pkg_cycle)} (importing any submodule of "
                f"`{pkg_module_name}` runs `{pkg_init_path}` first)",
                NeededInput.SOURCE_CHANGE,
            )
        pkg_edits_list.append(
            ModuleImportMutation.from_source(
                file_path=pkg_init_path,
                import_source=_registration_import_source(
                    source_module_name,
                    target_explicit_names=pkg_init_table.explicit_names,
                ),
                scope=ModuleImportScope.RUNTIME,
                rationale=rationale
                or (
                    f"Keep retained registered subclasses in {source_module_name!r} "
                    f"wired via package init {pkg_init_path!r}."
                ),
            )
        )


class _WiresSourceImport:
    """Capability: wire a runtime import of the moved destination into the source module."""

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        del context, source_table, destination_table, dest_module_name, destination_is_new
        return True

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        import_graph = context.module_import_graph
        dest_module_name = import_graph.module_name_for_file_path(
            destination_table.file_path
        )
        if dest_module_name is None:
            raise ValueError(
                f"Destination module identity is unavailable for {destination_table.file_path!r}"
            )
        source_edits: tuple[ModuleImportMutation, ...] = ()
        if not source_already_imports_destination:
            if destination_imports_source:
                raise ValueError(
                    f"Cannot wire runtime import of {dest_module_name!r} into "
                    f"{source_table.file_path!r} while {destination_table.file_path!r} "
                    "imports source-local declarations: source and destination would import each other"
                )
            source_module_name = import_graph.module_name_for_file_path(
                source_table.file_path
            )
            if source_module_name is not None:
                added_dest_edges = (
                    ((dest_module_name, destination_runtime_import_sources),)
                    if destination_runtime_import_sources
                    else ()
                )
                src_cycle = import_graph.runtime_cycle_for_added_edge(
                    source_module_name,
                    dest_module_name,
                    added_runtime_import_sources=added_dest_edges,
                )
                if src_cycle is not None:
                    raise NeedsInput(
                        f"wiring runtime import of `{dest_module_name}` into "
                        f"`{source_table.file_path}` creates a top-level import cycle: "
                        f"{' -> '.join(src_cycle)}",
                        NeededInput.SOURCE_CHANGE,
                    )
            source_edits = (
                ModuleImportMutation.from_source(
                    file_path=source_table.file_path,
                    import_source=_registration_import_source(
                        dest_module_name,
                        target_explicit_names=source_table.explicit_names,
                    ),
                    scope=ModuleImportScope.RUNTIME,
                    rationale=rationale
                    or (
                        f"Keep destination {dest_module_name!r} runtime-imported "
                        f"from {source_table.file_path!r}."
                    ),
                ),
            )
        return (
            *source_edits,
            *super().wiring_edits(
                context,
                source_table=source_table,
                destination_table=destination_table,
                source_already_imports_destination=source_already_imports_destination,
                source_already_imports_destination_package=source_already_imports_destination_package,
                source_is_emptied=source_is_emptied,
                destination_imports_source=destination_imports_source,
                destination_is_new=destination_is_new,
                rationale=rationale,
                destination_runtime_import_sources=destination_runtime_import_sources,
                source_runtime_import_sources=source_runtime_import_sources,
                needs_registration_wiring=needs_registration_wiring,
                self_owned_complete_registration_move=self_owned_complete_registration_move,
                wire_source_for_left_behind_subclasses=wire_source_for_left_behind_subclasses,
            ),
        )


class NoDestinationRegistrationWiring(DestinationRegistrationWiring):
    """Default: do not add registration wiring imports."""

    value = "none"


class ExistingDestinationOwnerWiring(DestinationRegistrationWiring):
    """Move registered declarations into an existing runtime-imported destination
    module without adding a reverse import in the source."""

    value = "existing_destination_owner"

    @classmethod
    def satisfies_source_runtime_import(
        cls,
        *,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        dest_module_name: str,
        destination_is_new: bool,
    ) -> bool:
        if destination_is_new:
            return (
                bool(dest_module_name)
                and "." in dest_module_name
                and _package_init_runtime_imports_module(
                    context, destination_table.file_path, dest_module_name
                )
            )
        return _destination_is_existing_runtime_owner(
            context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=False,
        )

    @classmethod
    def wiring_edits(
        cls,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        source_already_imports_destination: bool,
        source_already_imports_destination_package: bool,
        source_is_emptied: bool,
        destination_imports_source: bool,
        destination_is_new: bool,
        rationale: str,
        destination_runtime_import_sources: tuple[str, ...] = (),
        source_runtime_import_sources: tuple[str, ...] = (),
        needs_registration_wiring: bool = True,
        self_owned_complete_registration_move: bool = False,
        wire_source_for_left_behind_subclasses: bool = False,
    ) -> tuple[ModuleImportMutation, ...]:
        del (
            source_already_imports_destination,
            source_already_imports_destination_package,
            source_is_emptied,
            destination_imports_source,
            rationale,
            destination_runtime_import_sources,
            source_runtime_import_sources,
            needs_registration_wiring,
            self_owned_complete_registration_move,
            wire_source_for_left_behind_subclasses,
        )
        dest_module_name = context.module_import_graph.module_name_for_file_path(
            destination_table.file_path
        )
        if destination_is_new:
            if (
                dest_module_name
                and "." in dest_module_name
                and _package_init_runtime_imports_module(
                    context, destination_table.file_path, dest_module_name
                )
            ):
                return ()
            raise ValueError(
                "ExistingDestinationOwnerWiring requires an existing destination module; "
                f"{destination_table.file_path!r} is being newly created"
            )
        if not dest_module_name or not _destination_is_existing_runtime_owner(
            context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=False,
        ):
            raise ValueError(
                "ExistingDestinationOwnerWiring requires destination "
                f"{dest_module_name or destination_table.file_path!r} to be "
                "runtime-imported by another module or to runtime-import "
                f"{source_table.file_path!r}"
            )
        return ()


class PackageInitRegistrationWiring(_WiresPackageInit, DestinationRegistrationWiring):
    """Register the destination submodule in its package `__init__.py`."""

    value = "package_init"


class SourceImportRegistrationWiring(_WiresSourceImport, DestinationRegistrationWiring):
    """Runtime-import the destination module from the source module."""

    value = "source_import"


class PackageInitAndSourceImportWiring(
    _WiresPackageInit,
    _WiresSourceImport,
    DestinationRegistrationWiring,
):
    """Wire both package `__init__.py` and a direct source runtime import."""

    value = "package_init_and_source_import"


def _source_runtime_imports_destination(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    destination_table: ModuleSymbolTable,
    selection: SourceTopLevelDeclarationSelection,
    *,
    moved_names: frozenset[str],
    kept_reexports: frozenset[str],
    registration_wiring: type[DestinationRegistrationWiring] = NoDestinationRegistrationWiring,
    destination_is_new: bool = False,
) -> bool:
    if moved_names & kept_reexports:
        return True
    if source_table.referenced_names_excluding(moved_names, moved_names) & moved_names:
        return True
    dest_module_name = context.module_import_graph.module_name_for_file_path(
        destination_table.file_path
    )
    if dest_module_name:
        if registration_wiring.satisfies_source_runtime_import(
            context=context,
            source_table=source_table,
            destination_table=destination_table,
            dest_module_name=dest_module_name,
            destination_is_new=destination_is_new,
        ):
            return True
        if _table_runtime_imports_module(
            source_table,
            dest_module_name,
            context.module_import_graph,
        ):
            return True
        if "." in dest_module_name:
            dest_pkg = dest_module_name.rpartition(".")[0]
            if _package_init_runtime_imports_module(
                context,
                destination_table.file_path,
                dest_module_name,
            ) and _source_runtime_imports_package(context, source_table, dest_pkg):
                return True
    moved_stmt_ids = {
        id(stmt)
        for decl in selection.declarations
        for stmt in decl.statements
    }
    remaining_statements = tuple(
        stmt
        for stmt in source_table.module.body
        if id(stmt) not in moved_stmt_ids
        and not isinstance(stmt, (ast.Import, ast.ImportFrom))
    )
    if not remaining_statements:
        return False
    remaining_deps = DeclarationDependencyProjection.from_declarations(remaining_statements)
    return bool(remaining_deps.names & moved_names)


def _left_behind_registered_source_subclasses(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    source_module: ParsedModule,
    destination_table: ModuleSymbolTable,
    moved_class_defs_by_symbol: Mapping[str, ast.ClassDef],
    *,
    registration_wiring: type[DestinationRegistrationWiring] = NoDestinationRegistrationWiring,
) -> tuple[str, ...]:
    """Unmoved subclasses in `source_table` of a moved registering class whose
    registration would stop running when callers import the moved root from `dest`."""

    dest_module_name = context.module_import_graph.module_name_for_file_path(
        destination_table.file_path
    )
    if _table_runtime_imports_module(
        destination_table,
        source_module.module_name,
        context.module_import_graph,
    ):
        return ()
    if dest_module_name and registration_wiring.wires_left_behind_source_subclasses(
        source_table=source_table,
        destination_table=destination_table,
        source_module_name=source_module.module_name,
        dest_module_name=dest_module_name,
    ):
        return ()
    dest_pkg = dest_module_name.rpartition(".")[0] if dest_module_name else ""
    if (
        dest_pkg
        and source_module.module_name.rpartition(".")[0] == dest_pkg
        and _package_init_runtime_imports_module(
            context,
            source_table.file_path,
            source_module.module_name,
        )
    ):
        return ()
    class_index = context.required_class_family_index
    left_behind: list[str] = []
    for moved_symbol, class_node in moved_class_defs_by_symbol.items():
        if not (
            _metaclass_declares_registration(context, source_module, class_node)
            or _symbol_declares_registration(context, moved_symbol)
        ):
            continue
        for desc_symbol in sorted(class_index.descendant_symbols(moved_symbol)):
            if desc_symbol in moved_class_defs_by_symbol:
                continue
            desc = class_index.class_for(desc_symbol)
            if desc is None or desc.file_path != source_table.file_path:
                continue
            left_behind.append(
                f"{class_node.name} (leaves registered subclass {desc.qualname} in source)"
            )
    return tuple(left_behind)


def _moved_class_statements(
    selection: SourceTopLevelSymbolMoveSelection,
) -> tuple[ast.ClassDef, ...]:
    return tuple(
        stmt
        for declaration in selection.declarations
        for stmt in declaration.statements
        if isinstance(stmt, ast.ClassDef)
    )


def _stranded_import_side_effect_declarations(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    destination_table: ModuleSymbolTable,
    selection: SourceTopLevelSymbolMoveSelection,
    *,
    moved_names: frozenset[str],
    kept_reexports: frozenset[str],
    registration_wiring: type[DestinationRegistrationWiring] = NoDestinationRegistrationWiring,
    destination_is_new: bool = False,
) -> tuple[str, ...]:
    """Moved top-level declarations whose import-time registration side effects
    would stop running when `source_table` is imported after a partial extract."""

    if not (source_table.declared_names - moved_names):
        return ()
    source_module = context.parsed_module_for_source_path(source_table.file_path)
    moved_class_stmts = _moved_class_statements(selection)
    moved_class_defs_by_symbol = {
        f"{source_module.module_name}.{stmt.name}": stmt
        for stmt in moved_class_stmts
    }
    left_behind = _left_behind_registered_source_subclasses(
        context,
        source_table,
        source_module,
        destination_table,
        moved_class_defs_by_symbol,
        registration_wiring=registration_wiring,
    )
    if _source_runtime_imports_destination(
        context,
        source_table,
        destination_table,
        selection,
        moved_names=moved_names,
        kept_reexports=kept_reexports,
        registration_wiring=registration_wiring,
        destination_is_new=destination_is_new,
    ):
        return left_behind
    moved_class_names = frozenset(stmt.name for stmt in moved_class_stmts)
    stranded: list[str] = list(left_behind)
    decorated_class_names: set[str] = set()
    for declaration in selection.declarations:
        for stmt in declaration.statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                non_inert = [
                    dec
                    for dec in stmt.decorator_list
                    if not _decorator_is_inert_for_move(context, source_module, dec)
                ]
                if non_inert:
                    stranded.append(f"{stmt.name} (@{ast.unparse(non_inert[0])})")
                    if stmt.name in moved_class_names:
                        decorated_class_names.add(stmt.name)
    for stmt in moved_class_stmts:
        if stmt.name in decorated_class_names:
            continue
        if _class_has_import_time_registration(
            context,
            source_module,
            stmt,
            moved_class_defs_by_symbol=moved_class_defs_by_symbol,
        ) and not _family_walk_registers_destination(
            context, source_table.file_path, stmt.name, destination_table.file_path
        ):
            stranded.append(f"{stmt.name} (import-time class registration)")
    return tuple(stranded)


def _family_walk_registers_destination(
    context: CodemodSelectorContext,
    source_path: str,
    class_name: str,
    destination_path: str,
) -> bool:
    """A moved member whose family (its own class or an ancestor) walks a package that
    reaches the destination registers there with no import the move would have to add."""

    index = context.required_class_family_index
    symbol = index.symbol_for(file_path=source_path, qualname=class_name)
    if symbol is None:
        return False
    return any(
        declared.registry_facts.walk_root.registers_file_without_import(destination_path)
        for family in (symbol, *index.ancestor_symbols(symbol))
        if (declared := index.class_for(family)) is not None
    )


def _accessed_dotted_prefixes_on(
    statements: Iterable[ast.stmt],
    root_name: str,
) -> frozenset[str]:
    """Dotted attribute prefixes read off `root_name` (such as `'urllib.error'` or
    `'a.b.c'`) inside `statements`."""

    prefixes: set[str] = set()
    for statement in statements:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Attribute):
                continue
            parts: list[str] = []
            cursor: ast.expr = node
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            if isinstance(cursor, ast.Name) and cursor.id == root_name:
                parts.reverse()
                acc = root_name
                for part in parts:
                    acc = f"{acc}.{part}"
                    prefixes.add(acc)
    return frozenset(prefixes)


def _moved_selection_is_self_owned_registration_family(
    context: CodemodSelectorContext,
    source_table: ModuleSymbolTable,
    selection: SourceTopLevelSymbolMoveSelection,
) -> bool:
    """Whether `selection` moves a registering class root together with its subclasses
    and none of the moved classes register into an external registry."""

    source_module = context.parsed_module_for_source_path(source_table.file_path)
    collector = _TopLevelClassCollector()
    for declaration in selection.declarations:
        for stmt in declaration.statements:
            collector.visit(stmt)
    moved_class_stmts = collector.classes
    if not moved_class_stmts:
        return False
    moved_by_symbol = {
        f"{source_module.module_name}.{stmt.name}": stmt for stmt in moved_class_stmts
    }
    saw_registering = False
    for symbol, class_node in moved_by_symbol.items():
        if _metaclass_declares_registration(
            context, source_module, class_node
        ) or _symbol_declares_registration(context, symbol):
            saw_registering = True
            if _class_has_import_time_registration(
                context,
                source_module,
                class_node,
                moved_class_defs_by_symbol=moved_by_symbol,
            ):
                return False
    return saw_registering


class _ExternalSourceExportUsageProbe(ast.NodeVisitor):
    """Detect whether another module star-imports or reads `__all__` of `source_module`."""

    def __init__(
        self,
        source_file: SourceFileDigest,
        source_module_name: str,
    ) -> None:
        self._source_file = source_file
        self._source_module_name = source_module_name
        self.blocker: str = ""

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self.blocker:
            return
        resolved = self._source_file.module_path_identity.resolve_import_from_module(
            imported_module=node.module,
            level=node.level,
        )
        if resolved != self._source_module_name:
            return
        imported_names = {alias.name for alias in node.names}
        if "*" in imported_names:
            self.blocker = (
                f"`{self._source_file.module_name}` uses `from {self._source_module_name} import *`"
            )
            return
        if "__all__" in imported_names:
            self.blocker = (
                f"`{self._source_file.module_name}` imports `{self._source_module_name}.__all__`"
            )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.blocker:
            return
        if node.attr == "__all__":
            self.blocker = (
                f"`{self._source_file.module_name}` reads `.__all__` while importing `{self._source_module_name}`"
            )
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if self.blocker:
            return
        if node.value == "__all__":
            self.blocker = (
                f"`{self._source_file.module_name}` references `'__all__'` while importing `{self._source_module_name}`"
            )
            return


def _source_export_prune_blocker(
    context: CodemodSelectorContext,
    source_path: str,
    source_module_name: str,
) -> str:
    """Return a non-empty reason if any other scanned module star-imports or inspects `__all__`."""

    edges_by_module = context.module_import_graph.import_edges_by_module
    for source_file in context.source_index.files:
        if source_file.file_path == source_path:
            continue
        module_node = context.module_nodes_by_file_path.get(source_file.file_path)
        if module_node is None:
            continue
        if source_module_name not in edges_by_module.get(
            source_file.module_name, frozenset()
        ):
            continue
        probe = _ExternalSourceExportUsageProbe(source_file, source_module_name)
        probe.visit(module_node)
        if probe.blocker:
            return probe.blocker
    return ""


def _lazy_export_table_edits(
    context: CodemodSelectorContext,
    *,
    source_module_name: str,
    destination_module_name: str,
    moved_symbol_names: tuple[str, ...],
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    """Rewrite static `lazy_exports(..., {module: (names...)})` tables for relocated symbols."""

    if not moved_symbol_names or source_module_name == destination_module_name:
        return ()
    moved_set = frozenset(moved_symbol_names)
    edits: list[NominalSourceEdit] = []
    for source_file in context.source_index.files:
        file_path = source_file.file_path
        source = context.sources_by_file_path.get(file_path)
        if (
            source is None
            or "lazy_exports" not in source
            or source_module_name not in source
        ):
            continue
        module_node = context.module_nodes_by_file_path.get(file_path)
        if module_node is None:
            continue
        rewrites = lazy_export_table_rewrites(
            module_node,
            source_module_name=source_module_name,
            destination_module_name=destination_module_name,
            moved_names=moved_set,
        )
        if not rewrites:
            continue
        geometry = SourceTextGeometry(source)
        replacements = tuple(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start_offset,
                end_offset=end_offset,
                replacement_source=replacement_source,
            )
            for rewrite in rewrites
            for start_offset, end_offset, replacement_source in rewrite.span_replacements(
                source,
                destination_module_name=destination_module_name,
                node_offsets=geometry.required_node_offsets,
            )
        )
        if replacements:
            edits.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=replacements,
                    rationale=rationale
                    or (
                        f"Update `lazy_exports` table in `{file_path}` for symbols "
                        f"relocated from `{source_module_name}` to `{destination_module_name}`."
                    ),
                )
            )
    return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class SourceTopLevelSymbolClosureMovePlan(SourceTopLevelSymbolClosureMoveCarrier):
    """Dependency-checked move plan for a set of top-level symbols."""

    source_blocks: tuple[MovedTopLevelDeclarationSource, ...]
    dependency_report: ModuleMoveDependencyReport
    source_binding_import_sources: tuple[str, ...]
    unused_source_import_removals: tuple[tuple[str, ModuleImportScope], ...] = ()
    registration_wiring_edits: tuple[ModuleImportMutation, ...] = ()
    source_export_edits: tuple[NominalSourceEdit, ...] = ()
    name_redirect: RelocationNameRedirect
    consumer_edits: tuple[NominalSourceEdit, ...]
    batch: tuple[BatchModuleMove, ...] = ()

    @classmethod
    def from_request(
        cls,
        request: SourceTopLevelSymbolClosureMoveRequest,
        context: CodemodSelectorContext,
        operation: ModuleSymbolMoveOperation,
    ) -> SourceTopLevelSymbolClosureMovePlan:
        source_table = ModuleSymbolTable(
            file_path=request.source_path,
            source=context.sources_by_file_path[request.source_path],
            module=context.module_nodes_by_file_path[request.source_path],
        )
        destination_table = ModuleSymbolTable(
            file_path=request.destination_path,
            source=context.sources_by_file_path[request.destination_path],
            module=context.module_nodes_by_file_path[request.destination_path],
        )
        declarations = request.selection.declarations
        moved_symbol_names = tuple(
            dict.fromkeys(
                bound_name
                for declaration in declarations
                for bound_name in declaration.bound_names
            )
        )
        self_binding_removals = cls._destination_self_binding_removals(
            context,
            source_path=request.source_path,
            destination_path=request.destination_path,
            moved_symbol_names=moved_symbol_names,
        )
        cls._validate_destination(
            destination_table,
            moved_symbol_names,
            excused_names=frozenset(
                name for removal in self_binding_removals for name in removal[1]
            ),
        )
        source_blocks = tuple(
            MovedTopLevelDeclarationSource.from_declaration(
                declaration,
                context.sources_by_file_path,
            )
            for declaration in declarations
        )
        kept_reexports = cls._kept_reexports(context, source_table)
        report = cls._dependency_report(
            context,
            source_table,
            destination_table,
            request,
            operation,
            kept_reexports=kept_reexports,
        )
        reader_bindings = operation.reader_bindings(
            context, report, source_table, frozenset(moved_symbol_names)
        )
        source_export_edits, pruned_export_names = operation.source_export_prune_edits(
            context,
            source_path=request.source_path,
            moved_symbol_names=moved_symbol_names,
            reader_bindings=reader_bindings,
            rationale=request.rationale,
        )
        source_binding_import_sources = operation.source_binding_import_sources(
            context,
            source_table=source_table,
            source_path=request.source_path,
            destination_path=request.destination_path,
            moved_symbol_names=moved_symbol_names,
            reader_bindings=reader_bindings,
            pruned_export_names=pruned_export_names,
        )
        import_graph = context.module_import_graph
        destination_module_name = import_graph.module_name_for_file_path(
            request.destination_path
        )
        source_module_name = import_graph.module_name_for_file_path(request.source_path)
        source_already_imports_destination = bool(source_binding_import_sources) or (
            destination_module_name is not None
            and _table_runtime_imports_module(
                source_table, destination_module_name, import_graph
            )
        )
        dest_pkg = (
            destination_module_name.rpartition(".")[0]
            if destination_module_name is not None and "." in destination_module_name
            else None
        )
        source_already_imports_destination_package = (
            source_already_imports_destination
            or (
                dest_pkg is not None
                and _source_runtime_imports_package(context, source_table, dest_pkg)
            )
        )
        moved_modules_map = {
            moved_source: moved_dest
            for row in operation.batch
            if (moved_source := row.source_module(import_graph)) is not None
            and (moved_dest := row.destination_module(import_graph)) is not None
        }
        dest_runtime_import_sources = tuple(
            dict.fromkeys(
                (
                    *(
                        dep.destination_source(
                            import_graph,
                            request.destination_path,
                            moved_modules_map,
                        )
                        for dep in report.destination_import_dependencies
                        if dep.scope is ModuleImportScope.RUNTIME
                    ),
                    *(
                        dep.destination_import_source
                        for dep in report.source_local_dependencies
                    ),
                    *report.synthesized_logger_import_sources,
                )
            )
        )
        source_module = context.parsed_module_for_source_path(request.source_path)
        moved_class_defs_by_symbol = {
            f"{source_module.module_name}.{stmt.name}": stmt
            for stmt in _moved_class_statements(request.selection)
        }
        wire_source_for_left_behind_subclasses = bool(
            _left_behind_registered_source_subclasses(
                context,
                source_table,
                source_module,
                destination_table,
                moved_class_defs_by_symbol,
            )
        )
        needs_registration_wiring = bool(
            _stranded_import_side_effect_declarations(
                context,
                source_table,
                destination_table,
                request.selection,
                moved_names=frozenset(moved_symbol_names),
                kept_reexports=kept_reexports,
                registration_wiring=NoDestinationRegistrationWiring,
                destination_is_new=operation.creates_destination_module,
            )
        )
        self_owned_complete = _moved_selection_is_self_owned_registration_family(
            context,
            source_table,
            request.selection,
        )
        registration_wiring_edits = operation.registration_wiring.wiring_edits(
            context,
            source_table=source_table,
            destination_table=destination_table,
            source_already_imports_destination=source_already_imports_destination,
            source_already_imports_destination_package=source_already_imports_destination_package,
            source_is_emptied=not (
                source_table.declared_names - frozenset(moved_symbol_names)
            ),
            destination_imports_source=bool(report.source_local_dependencies),
            destination_is_new=operation.creates_destination_module,
            rationale=request.rationale,
            destination_runtime_import_sources=dest_runtime_import_sources,
            source_runtime_import_sources=source_binding_import_sources,
            needs_registration_wiring=needs_registration_wiring,
            self_owned_complete_registration_move=self_owned_complete,
            wire_source_for_left_behind_subclasses=wire_source_for_left_behind_subclasses,
        )
        added_source_bound_names = cls._added_source_bound_names(
            source_path=request.source_path,
            source_binding_import_sources=source_binding_import_sources,
            registration_wiring_edits=registration_wiring_edits,
        )
        unused_source_import_removals = cls._unused_source_import_removals(
            context,
            source_table=source_table,
            moved_symbol_names=moved_symbol_names,
            report=report,
            kept_reexports=kept_reexports,
            added_source_bound_names=added_source_bound_names,
        )
        destination_localizations = (
            ()
            if destination_module_name is None or source_module_name is None
            else _SourceModuleAliasRetargets.of(
                destination_parsed := context.parsed_module_for_source_path(
                    request.destination_path
                ),
                source_module_name=source_module_name,
                owners=_DestinationOwners(destination_module_name, frozenset(moved_symbol_names)),
            ).localized_edits(
                destination_parsed,
                file_path=request.destination_path,
                source=context.sources_by_file_path[request.destination_path],
                reader_module=destination_module_name,
            )
        )
        name_redirect = RelocationNameRedirect(
            source_path=request.source_path,
            destinations={
                **cls._removed_binding_owners(
                    context, report, request.destination_path, operation.batch
                ),
                **{name: request.destination_path for name in moved_symbol_names},
            },
            reader_path=request.destination_path,
            reader_bindings=reader_bindings,
            home=operation.whole_module_home(context),
        )
        consumer_edits = (
            *destination_localizations,
            *name_redirect.import_string_edits(context, request.destination_path),
            *(
                ModuleImportMutation.remove_names(
                    file_path=request.destination_path,
                    module_name=module_text,
                    names=names,
                    scope=scope,
                    rationale=request.rationale
                    or f"The destination now declares {names!r} itself.",
                )
                for module_text, names, scope in self_binding_removals
            ),
            *cls._destination_local_self_imports(
                context,
                source_path=request.source_path,
                destination_path=request.destination_path,
                moved_symbol_names=moved_symbol_names,
                rationale=request.rationale or "The destination now declares these names itself.",
            ),
            *name_redirect.consumer_edits(
                context,
                excluded_paths=frozenset(
                    (
                        request.source_path,
                        request.destination_path,
                        *(move.source_path for move in operation.batch),
                    )
                ),
            ),
            *(
                ()
                if source_module_name is None or destination_module_name is None
                else operation.lazy_export_table_edits(
                    context,
                    source_module_name=source_module_name,
                    destination_module_name=destination_module_name,
                    moved_symbol_names=moved_symbol_names,
                    rationale=request.rationale,
                )
            ),
        )
        return cls(
            batch=operation.batch,
            source_path=request.source_path,
            destination_path=request.destination_path,
            source_blocks=tuple(
                sorted(source_blocks, key=lambda block: block.source_start_line)
            ),
            dependency_report=report,
            source_binding_import_sources=source_binding_import_sources,
            unused_source_import_removals=unused_source_import_removals,
            registration_wiring_edits=registration_wiring_edits,
            source_export_edits=source_export_edits,
            name_redirect=name_redirect,
            consumer_edits=consumer_edits,
            rationale=request.rationale,
        )

    @staticmethod
    def _added_source_bound_names(
        *,
        source_path: str,
        source_binding_import_sources: tuple[str, ...],
        registration_wiring_edits: tuple[ModuleImportMutation, ...],
    ) -> frozenset[str]:
        names: set[str] = set()
        for import_source in source_binding_import_sources:
            for requested in RequestedImportStatement.from_source(import_source):
                names.update(requested.bound_names)
        for edit in registration_wiring_edits:
            if edit.file_path == source_path:
                for addition in edit.additions:
                    names.update(addition.bound_names)
        return frozenset(names)

    @staticmethod
    def _unused_source_import_removals(
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        moved_symbol_names: tuple[str, ...],
        report: ModuleMoveDependencyReport,
        kept_reexports: frozenset[str],
        added_source_bound_names: frozenset[str],
    ) -> tuple[tuple[str, ModuleImportScope], ...]:
        """Unused top-level imports in `source_table` not already scheduled for removal,
        excluding `__init__.py`, `__future__`, explicit re-exports, `# noqa: F401`,
        externally imported names, and side-effect submodule imports."""

        if PurePosixPath(source_table.file_path).name == PACKAGE_INIT_FILE_NAME:
            return ()
        import_graph = context.module_import_graph
        source_module_name = import_graph.module_name_for_file_path(
            source_table.file_path
        )
        external_imported_names = frozenset(
            context.execution_snapshot().names_imported_from_module(
                source_table.file_path, source_module_name
            )
        )
        already_removed = frozenset(
            dependency.name for dependency in report.source_removal_dependencies
        )
        noqa_names = _noqa_f401_bound_names(source_table)
        protected_names = (
            already_removed
            | kept_reexports
            | source_table.explicit_reexport_bound_names
            | external_imported_names
            | noqa_names
            | added_source_bound_names
        )
        candidate_names = tuple(
            sorted(
                name
                for name in source_table.import_bindings_by_name
                if name not in protected_names
            )
        )
        if not candidate_names:
            return ()
        remaining_references = source_table.referenced_names_excluding(
            moved_symbol_names,
            candidate_names,
        )
        removals: list[tuple[str, ModuleImportScope]] = []
        for name in candidate_names:
            if name in remaining_references:
                continue
            bindings = source_table.import_bindings_by_name[name]
            if not bindings:
                continue
            if not all(
                binding.can_prune_unused_binding(
                    import_graph,
                    file_path=source_table.file_path,
                    bound_name=name,
                    binding_count=len(bindings),
                )
                for binding in bindings
            ):
                continue
            for scope in dict.fromkeys(binding.request.scope for binding in bindings):
                removals.append((name, scope))
        return tuple(removals)

    @classmethod
    def _removed_binding_owners(
        cls,
        context: CodemodSelectorContext,
        report: ModuleMoveDependencyReport,
        destination_path: str,
        batch: tuple[BatchModuleMove, ...],
    ) -> dict[str, str]:
        """Source imports the move removes, each to where a reader that reached the
        name through the source reads it once the stage has run: a declaration a
        peer of the batch moves reads from its new home."""

        return {
            dependency.name: BatchModuleMove.home(
                batch, cls._removed_binding_owner(context, dependency, destination_path)
            )
            for dependency in report.source_removal_dependencies
        }

    @staticmethod
    def _removed_binding_owner(
        context: CodemodSelectorContext,
        dependency: ModuleMoveImportDependency,
        destination_path: str,
    ) -> str:
        """A name imported under its own name from an indexed module reads from the
        module declaring it, past modules that only re-import it. Any other removed
        binding (`import os`, `from os import sep`, an alias) names no indexed
        declaration; the move removes it only because the moved code alone read it,
        so the destination binds it now and the reader reads it there. Leaving
        those alone left `source.os` reading a binding the move took away."""

        identity = dependency.identity
        indexed = context.module_import_graph.unique_source_file_for_module_name(identity.module_name)
        if identity.imported_name != dependency.name or indexed is None:
            return destination_path
        owner, cycled = ImportedNameOwner._trace_declaring_path(
            context, identity.module_name, dependency.name
        )
        if owner is not None:
            return owner
        if cycled:
            raise ValueError(
                f"{dependency.name!r} is imported from indexed module {identity.module_name!r}, "
                "but its re-imports cycle within the index"
            )
        return indexed.file_path

    @staticmethod
    def _destination_self_binding_removals(
        context: CodemodSelectorContext,
        *,
        source_path: str,
        destination_path: str,
        moved_symbol_names: tuple[str, ...],
    ) -> tuple[tuple[str, tuple[str, ...], ModuleImportScope], ...]:
        """The destination's own imports of the moved declarations from the source:
        once the declarations land there, those imports would rebind them, so the
        move removes them instead of refusing the destination."""

        import_graph = context.module_import_graph
        source_module_name = import_graph.module_name_for_file_path(source_path)
        destination_file = import_graph.source_file_for_path(destination_path)
        if source_module_name is None or destination_file is None:
            return ()
        moved = frozenset(moved_symbol_names)
        removals: list[tuple[str, tuple[str, ...], ModuleImportScope]] = []
        for scope in ModuleImportScope:
            for statement in scope.import_statements(
                context.module_nodes_by_file_path[destination_path]
            ):
                if not isinstance(statement, ast.ImportFrom) or (
                    destination_file.module_path_identity.resolve_import_from_module(
                        imported_module=statement.module,
                        level=statement.level,
                    )
                    != source_module_name
                ):
                    continue
                names = tuple(
                    alias.name
                    for alias in statement.names
                    if alias.name in moved and alias.asname in (None, alias.name)
                )
                if names:
                    removals.append(
                        (ImportFromModuleName.from_node(statement).source, names, scope)
                    )
        return tuple(removals)

    @staticmethod
    def _destination_local_self_imports(
        context: CodemodSelectorContext,
        *,
        source_path: str,
        destination_path: str,
        moved_symbol_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """A function of the destination that imports a moved declaration from
        the source, inside its body: once the declaration lands there, the name
        is the module's own, so the function reads it with no import. The other
        names the statement imports stay; a body it empties keeps a `pass`. A
        function binding the name any other way refuses."""

        import_graph = context.module_import_graph
        source_module_name = import_graph.module_name_for_file_path(source_path)
        destination_file = import_graph.source_file_for_path(destination_path)
        if source_module_name is None or destination_file is None:
            return ()
        moved = frozenset(moved_symbol_names)
        parsed = context.parsed_module_for_source_path(destination_path)
        index = parsed.fact(ModuleNodeIndex)
        module_level = {
            id(statement) for scope in ModuleImportScope for statement in scope.import_statements(parsed.module)
        }
        edits: list[NominalSourceEdit] = []
        for statement in index.import_froms():
            if id(statement) in module_level or (
                destination_file.module_path_identity.resolve_import_from_module(
                    imported_module=statement.module, level=statement.level
                )
                != source_module_name
            ):
                continue
            leaving = tuple(
                alias for alias in statement.names if alias.name in moved and alias.asname in (None, alias.name)
            )
            if not leaving:
                continue
            function = index.parents.get(statement)
            while function is not None and not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                function = index.parents.get(function)
            names = {alias.name for alias in leaving}
            rebound = sorted(
                {
                    node.id
                    for node in (ast.walk(function) if function is not None else ())
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in names
                }
            )
            if rebound:
                raise ValueError(
                    f"{destination_path!r} imports {rebound!r} inside a function that also binds them, "
                    "so they cannot become the module's own"
                )
            kept = tuple(alias for alias in statement.names if alias not in leaving)
            parent = index.parents.get(statement)
            block = next(
                (
                    body
                    for field in ("body", "orelse", "finalbody")
                    if isinstance(body := getattr(parent, field, None), list) and statement in body
                ),
                [statement],
            )
            indent = " " * statement.col_offset
            replacement = (
                (
                    indent
                    + ImportFromSource(
                        module_name=ImportFromModuleName.from_node(statement).source,
                        aliases=kept,
                        layout=ImportLayout.of(statement, destination_path),
                    ).source.strip().replace("\n", "\n" + indent)
                    + "\n",
                )
                if kept
                else (indent + "pass\n",)
                if block == [statement]
                else ()
            )
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=destination_path,
                    start_line=statement.lineno,
                    end_line=statement.end_lineno or statement.lineno,
                    replacement_lines=replacement,
                    rationale=rationale,
                )
            )
        return tuple(edits)

    @staticmethod
    def _validate_destination(
        destination_table: ModuleSymbolTable,
        moved_symbol_names: tuple[str, ...],
        *,
        excused_names: frozenset[str] = frozenset(),
    ) -> None:
        destination_names = destination_table.top_level_names | frozenset(
            destination_table.import_bindings_by_name
        )
        duplicate_names = tuple(
            name
            for name in moved_symbol_names
            if name in destination_names and name not in excused_names
        )
        if duplicate_names:
            raise ValueError(
                f"Destination {destination_table.file_path!r} already binds moved "
                "declarations "
                f"{duplicate_names!r}"
            )

    @staticmethod
    def _kept_reexports(
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
    ) -> frozenset[str]:
        """Source imports other files import through the source and that no
        redirect can point them past: the name is declared outside the index, or
        the source binds it under another name. Every other such import is removed
        with the move, and its importers read the name from its declaring module
        (`_removed_binding_owners`)."""

        source_path = source_table.file_path
        import_graph = context.module_import_graph
        source_module_name = import_graph.module_name_for_file_path(source_path)
        kept: set[str] = set()
        for imported_name in context.execution_snapshot().names_imported_from_module(
            source_path, source_module_name
        ):
            binding = source_table.import_binding_for_dependency(
                imported_name,
                import_graph=import_graph,
                permits_guarded_import=True,
            )
            if binding is not None and (
                binding[1].imported_name != imported_name
                or ImportedNameOwner.declaring_path(
                    context, binding[1].module_name, imported_name
                )
                is None
            ):
                kept.add(imported_name)
        return frozenset(kept)

    @classmethod
    def _dependency_report(
        cls,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        destination_table: ModuleSymbolTable,
        request: SourceTopLevelSymbolClosureMoveRequest,
        operation: ModuleSymbolMoveOperation,
        *,
        kept_reexports: frozenset[str] = frozenset(),
    ) -> ModuleMoveDependencyReport:
        selection = request.selection
        declarations = selection.declarations
        moved_names = frozenset(
            bound_name
            for declaration in declarations
            for bound_name in declaration.bound_names
        )
        moved_dependencies = DeclarationDependencyProjection.from_declarations(
            tuple(statement for declaration in declarations for statement in declaration.statements)
        )
        source_annotation_mode = ModuleAnnotationEvaluationMode.from_module(
            source_table.module
        )
        destination_annotation_mode = ModuleAnnotationEvaluationMode.from_module(
            destination_table.module
        )
        import_graph = context.module_import_graph
        source_module_context_names = tuple(
            sorted(
                moved_dependencies.names
                & source_table.implicit_module_names
                - operation.module_context_names_following(context, source_table, moved_names)
            )
        )
        builtin_dependency_names = (
            moved_dependencies.names & source_table.unshadowed_builtin_names
        )
        destination_builtin_conflict_names = tuple(
            sorted(builtin_dependency_names & destination_table.explicit_names)
        )
        external_names = (
            moved_dependencies.names
            - source_table.unshadowed_builtin_names
            - source_table.implicit_module_names
        )
        permits_guarded_import_by_name = {
            name: (
                name not in moved_dependencies.execution_names
                and (
                    not source_annotation_mode.annotations_execute_at_declaration
                    or name not in moved_dependencies.evaluated_annotation_names
                )
            )
            for name in external_names
        }
        moved_statements = tuple(
            statement
            for declaration in selection.declarations
            for statement in declaration.statements
        )
        ambiguous_import_list: list[str] = []
        source_import_bindings_by_name: dict[
            str, tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...]
        ] = {}
        sibling_submodule_import_names: set[str] = set()
        for name in sorted(external_names):
            resolution = source_table.import_dependency_resolution(
                name,
                import_graph=import_graph,
                permits_guarded_import=permits_guarded_import_by_name[name],
            )
            if resolution.is_ambiguous and not resolution.is_dotted_package_family:
                ambiguous_import_list.append(name)
                continue
            if resolution.is_dotted_package_family:
                all_bindings = source_table.resolved_import_bindings(
                    name,
                    import_graph=import_graph,
                    permits_guarded_import=permits_guarded_import_by_name[name],
                )
                submodule_bindings_by_mod: dict[
                    str, tuple[ModuleImportBinding, ModuleImportBindingIdentity]
                ] = {}
                root_binding: tuple[ModuleImportBinding, ModuleImportBindingIdentity] | None = (
                    None
                )
                for sub_binding, sub_id in all_bindings:
                    if not isinstance(sub_id, DirectModuleImportBindingIdentity):
                        continue
                    if sub_id.module_name == name:
                        if root_binding is None:
                            root_binding = (sub_binding, sub_id)
                    elif sub_id.module_name.startswith(f"{name}."):
                        submodule_bindings_by_mod.setdefault(
                            sub_id.module_name, (sub_binding, sub_id)
                        )
                sibling_submodule_import_names.add(name)
                accessed_prefixes = _accessed_dotted_prefixes_on(moved_statements, name)
                matched_mods = sorted(
                    mod_name
                    for mod_name in submodule_bindings_by_mod
                    if mod_name in accessed_prefixes
                )
                if matched_mods:
                    source_import_bindings_by_name[name] = tuple(
                        submodule_bindings_by_mod[mod_name] for mod_name in matched_mods
                    )
                elif root_binding is not None:
                    source_import_bindings_by_name[name] = (root_binding,)
                else:
                    source_import_bindings_by_name[name] = tuple(
                        submodule_bindings_by_mod[mod_name]
                        for mod_name in sorted(submodule_bindings_by_mod)
                    )
                continue
            binding_and_identity = resolution.binding_and_identity
            if binding_and_identity is None:
                continue
            binding, identity = binding_and_identity
            if (
                isinstance(identity, DirectModuleImportBindingIdentity)
                and identity.module_name == name
            ):
                submodule_bindings = {
                    sub_id.module_name: (sub_binding, sub_id)
                    for sub_binding, sub_id in source_table.resolved_import_bindings(
                        name,
                        import_graph=import_graph,
                        permits_guarded_import=permits_guarded_import_by_name[name],
                    )
                    if isinstance(sub_id, DirectModuleImportBindingIdentity)
                    and sub_id.module_name.startswith(f"{name}.")
                }
                if submodule_bindings:
                    sibling_submodule_import_names.add(name)
                    accessed_prefixes = _accessed_dotted_prefixes_on(moved_statements, name)
                    accessed_submods = sorted(
                        mod_name
                        for mod_name in submodule_bindings
                        if mod_name in accessed_prefixes
                    )
                    if accessed_submods:
                        source_import_bindings_by_name[name] = tuple(
                            submodule_bindings[mod_name] for mod_name in accessed_submods
                        )
                        continue
            source_import_bindings_by_name[name] = (binding_and_identity,)
        ambiguous_import_names = tuple(sorted(ambiguous_import_list))
        source_dependency_import_names = tuple(sorted(source_import_bindings_by_name))
        resolved_import_names = frozenset(source_import_bindings_by_name)
        ambiguous_import_name_set = frozenset(ambiguous_import_names)
        candidate_source_locals = (
            external_names
            - moved_names
            - resolved_import_names
            - ambiguous_import_name_set
        ) & source_table.top_level_names
        synthesized_module_loggers_list: list[ModuleLoggerDeclaration] = []
        synthesized_logger_import_sources_list: list[str] = []
        satisfied_logger_names: set[str] = set()
        logger_conflict_names: list[str] = []
        for name in sorted(candidate_source_locals):
            logger_decl = ModuleLoggerDeclaration.from_module_table(
                source_table, name, import_graph
            )
            if logger_decl is None:
                continue
            if name in destination_table.top_level_names:
                dest_logger_decl = ModuleLoggerDeclaration.from_module_table(
                    destination_table, name, import_graph
                )
                if dest_logger_decl is not None and dest_logger_decl.satisfies(
                    logger_decl
                ):
                    satisfied_logger_names.add(name)
                else:
                    logger_conflict_names.append(name)
                continue
            if name in destination_table.import_bindings_by_name:
                logger_conflict_names.append(name)
                continue
            helper_binding = source_table.import_binding_for_dependency(
                logger_decl.helper_name,
                import_graph=import_graph,
                permits_guarded_import=False,
            )
            if helper_binding is not None:
                _, helper_identity = helper_binding
                if destination_table.conflicts_with_import_binding(
                    logger_decl.helper_name,
                    helper_identity,
                    import_graph=import_graph,
                ):
                    logger_conflict_names.append(logger_decl.helper_name)
                    continue
                if not destination_table.satisfies_import_binding(
                    logger_decl.helper_name,
                    helper_identity,
                    ModuleImportScope.RUNTIME,
                    import_graph=import_graph,
                ):
                    if (
                        logger_decl.required_import_source
                        not in synthesized_logger_import_sources_list
                    ):
                        synthesized_logger_import_sources_list.append(
                            logger_decl.required_import_source
                        )
            synthesized_module_loggers_list.append(logger_decl)
            satisfied_logger_names.add(name)
        source_local_names = tuple(
            sorted(
                candidate_source_locals
                - satisfied_logger_names
                - frozenset(logger_conflict_names)
            )
        )
        source_local_resolution = operation.source_local_dependency_resolution(
            import_graph,
            source_path=source_table.file_path,
            destination_table=destination_table,
            names=source_local_names,
        )
        remaining_external_names = (
            external_names
            - moved_names
            - resolved_import_names
            - ambiguous_import_name_set
            - source_table.top_level_names
        )
        carried_optional_blocks_by_id: dict[int, ModuleOptionalImportBlock] = {}
        used_optional_blocks_by_id: dict[int, ModuleOptionalImportBlock] = {}
        satisfied_optional_import_names: set[str] = set()
        optional_import_conflict_names: list[str] = []
        for name in sorted(remaining_external_names):
            optional_block = source_table.optional_import_block_for_name(name)
            if optional_block is None:
                continue
            if destination_table.has_equivalent_optional_import_block(optional_block):
                satisfied_optional_import_names.update(optional_block.bound_names)
                used_optional_blocks_by_id[id(optional_block)] = optional_block
                continue
            conflicting_names = tuple(
                bound_name
                for bound_name in optional_block.bound_names
                if bound_name in destination_table.explicit_names
            )
            if conflicting_names:
                optional_import_conflict_names.extend(conflicting_names)
                continue
            carried_optional_blocks_by_id[id(optional_block)] = optional_block
            used_optional_blocks_by_id[id(optional_block)] = optional_block
            satisfied_optional_import_names.update(optional_block.bound_names)
        carried_optional_import_blocks = tuple(
            sorted(
                carried_optional_blocks_by_id.values(),
                key=lambda block: block.start_line,
            )
        )
        all_used_optional_names = frozenset(
            bound_name
            for block in used_optional_blocks_by_id.values()
            for bound_name in block.bound_names
        )
        remaining_optional_references = source_table.referenced_names_excluding(
            moved_names,
            all_used_optional_names,
            extra_excluded_statement_ids=frozenset(
                id(block.statement) for block in source_table.optional_import_blocks
            ),
        )
        protected_optional_names = (
            remaining_optional_references
            | source_table.explicit_reexport_bound_names
            | kept_reexports
        )
        removed_source_optional_import_blocks = tuple(
            block
            for block in sorted(
                used_optional_blocks_by_id.values(),
                key=lambda item: item.start_line,
            )
            if not (protected_optional_names & frozenset(block.bound_names))
        )
        unbound_deferred_annotation_names = frozenset(
            name
            for name in remaining_external_names
            if permits_guarded_import_by_name[name]
            and source_annotation_mode is destination_annotation_mode
            and name not in source_table.explicit_names
        )
        unresolved_names = tuple(
            sorted(
                remaining_external_names
                - satisfied_optional_import_names
                - frozenset(optional_import_conflict_names)
                - unbound_deferred_annotation_names
            )
        )
        remaining_references = source_table.referenced_names_excluding(
            moved_names,
            source_dependency_import_names,
        )
        retained_source_import_names = (
            sibling_submodule_import_names
            | remaining_references
            | source_table.explicit_reexport_bound_names
            | kept_reexports
        )
        import_dependencies = tuple(
            ModuleMoveImportDependency(
                binding=binding,
                identity=identity,
                destination_import_required=(
                    not destination_table.satisfies_import_binding(
                        name,
                        identity,
                        binding.request.scope,
                        import_graph=import_graph,
                    )
                ),
                source_removal_required=binding.requires_source_removal(
                    retained_source_import_names
                ),
                source_scopes=tuple(
                    dict.fromkeys(
                        (
                            binding.request.scope,
                            *(
                                bound.request.scope
                                for bound in source_table.import_bindings_by_name.get(
                                    name, ()
                                )
                            ),
                        )
                    )
                ),
            )
            for name, bindings in sorted(source_import_bindings_by_name.items())
            for binding, identity in bindings
        )
        destination_dependency_names = tuple(
            dependency.name
            for dependency in import_dependencies
            if dependency.identity.is_destination_declaration(
                import_graph,
                destination_path=destination_table.file_path,
                bound_name=dependency.name,
            )
            and dependency.name in destination_table.top_level_names
        )
        destination_import_conflict_names = tuple(
            dependency.name
            for dependency in import_dependencies
            if destination_table.conflicts_with_import_binding(
                dependency.name,
                dependency.identity,
                import_graph=import_graph,
            )
        )
        insertion_line = destination_table.insertion_line_after_bindings(
            destination_dependency_names,
            (dependency.scope for dependency in import_dependencies),
        )
        source_removal_names = frozenset(
            dependency.name
            for dependency in import_dependencies
            if dependency.source_removal_required
        )
        stranded_side_effect_import_names = (
            _stranded_noqa_f401_imports(
                source_table,
                removed_import_names=source_removal_names,
                kept_reexports=kept_reexports,
            )
            if not (source_table.declared_names - moved_names)
            else ()
        )
        stranded_import_side_effect_declarations = (
            _stranded_import_side_effect_declarations(
                context,
                source_table,
                destination_table,
                selection,
                moved_names=moved_names,
                kept_reexports=kept_reexports,
                registration_wiring=operation.registration_wiring,
                destination_is_new=operation.creates_destination_module,
            )
        )
        return ModuleMoveDependencyReport(
            selection=selection,
            destination_path=destination_table.file_path,
            maximum_moved_symbol_count=request.maximum_moved_symbol_count,
            import_dependencies=import_dependencies,
            source_local_dependencies=source_local_resolution.import_dependencies,
            destination_dependency_names=destination_dependency_names,
            destination_insertion_line=insertion_line,
            source_annotation_evaluation_mode=source_annotation_mode,
            destination_annotation_evaluation_mode=(destination_annotation_mode),
            moved_annotation_count=moved_dependencies.annotation_count,
            synthesized_module_loggers=tuple(synthesized_module_loggers_list),
            synthesized_logger_import_sources=tuple(
                synthesized_logger_import_sources_list
            ),
            carried_optional_import_blocks=carried_optional_import_blocks,
            removed_source_optional_import_blocks=removed_source_optional_import_blocks,
            obstacles=(
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.SOURCE_LOCAL_DEPENDENCY,
                    source_local_resolution.unresolved_names,
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.SOURCE_MODULE_CONTEXT_DEPENDENCY,
                    tuple(
                        operation.module_context_detail(context, name)
                        for name in source_module_context_names
                    ),
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.DESTINATION_BUILTIN_CONFLICT,
                    destination_builtin_conflict_names,
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.UNRESOLVED_DEPENDENCY,
                    unresolved_names,
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.DESTINATION_READ_BEFORE_DEFINITION,
                    destination_table.eager_reads_before(frozenset(moved_names), insertion_line),
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.AMBIGUOUS_IMPORT_DEPENDENCY,
                    ambiguous_import_names,
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.DESTINATION_IMPORT_CONFLICT,
                    tuple(
                        sorted(
                            {
                                *destination_import_conflict_names,
                                *source_local_resolution.destination_conflict_names,
                                *logger_conflict_names,
                                *optional_import_conflict_names,
                            }
                        )
                    ),
                ),
                ModuleMoveObstacle.for_annotation_evaluation(
                    source_mode=source_annotation_mode,
                    destination_mode=destination_annotation_mode,
                    annotation_count=moved_dependencies.annotation_count,
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.STRANDED_SIDE_EFFECT_IMPORT,
                    stranded_side_effect_import_names,
                ),
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.STRANDED_IMPORT_SIDE_EFFECT_DECLARATION,
                    stranded_import_side_effect_declarations,
                ),
            ),
        )

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        self.dependency_report.require_clean()
        emitted_destination_imports = {
            dependency.destination_source(
                context.module_import_graph,
                self.destination_path,
                BatchModuleMove.modules_for(self.batch, context, dependency.identity),
            )
            for dependency in self.dependency_report.destination_import_dependencies
        }
        edits: list[NominalSourceEdit] = [
            *(
                ModuleImportMutation.from_source(
                    file_path=self.destination_path,
                    import_source=dependency.destination_source(
                        context.module_import_graph,
                        self.destination_path,
                        BatchModuleMove.modules_for(self.batch, context, dependency.identity),
                    ),
                    scope=dependency.scope,
                    rationale=self.rationale
                    or (
                        "Ensure dependencies for moved symbols "
                        f"{self.dependency_report.moved_symbol_names!r}."
                    ),
                )
                for dependency in self.dependency_report.destination_import_dependencies
            ),
            *(
                ModuleImportMutation.from_source(
                    file_path=self.destination_path,
                    import_source=import_source,
                    scope=ModuleImportScope.RUNTIME,
                    rationale=self.rationale
                    or (
                        "Ensure logging import for synthesized module logger in "
                        f"{self.destination_path!r}."
                    ),
                )
                for import_source in self.dependency_report.synthesized_logger_import_sources
                if import_source not in emitted_destination_imports
            ),
            *(
                ModuleImportMutation.from_source(
                    file_path=self.destination_path,
                    import_source=dependency.destination_import_source,
                    rationale=self.rationale
                    or (
                        "Ensure source-local dependencies for relocated symbols "
                        f"{self.dependency_report.moved_symbol_names!r}."
                    ),
                )
                for dependency in self.dependency_report.source_local_dependencies
            ),
            self.destination_insertion(context),
            *(
                deletion
                for block in self.source_blocks
                for deletion in block.deletion_replacements(
                    rationale=self.rationale,
                )
            ),
            *(
                block.deletion_replacement(
                    self.source_path,
                    rationale=self.rationale,
                )
                for block in self.dependency_report.removed_source_optional_import_blocks
            ),
        ]
        edits.extend(
            (
                ModuleImportMutation.remove_bound_names(
                    file_path=self.source_path,
                    names=(dependency.name,),
                    scope=scope,
                    rationale=self.rationale
                    or (
                        "Remove imports used only by moved symbols "
                        f"{self.dependency_report.moved_symbol_names!r}."
                    ),
                )
            )
            for dependency in self.dependency_report.source_removal_dependencies
            for scope in dependency.source_scopes
        )
        edits.extend(
            ModuleImportMutation.remove_bound_names(
                file_path=self.source_path,
                names=(name,),
                scope=scope,
                rationale=self.rationale
                or (
                    "Prune unused source imports after moving symbols "
                    f"{self.dependency_report.moved_symbol_names!r}."
                ),
            )
            for name, scope in self.unused_source_import_removals
        )
        edits.extend(
            ModuleImportMutation.from_source(
                file_path=self.source_path,
                import_source=import_source,
                rationale=self.rationale
                or (
                    "Preserve source bindings for moved symbols "
                    f"{self.dependency_report.moved_symbol_names!r}."
                ),
            )
            for import_source in self.source_binding_import_sources
        )
        edits.extend(self.source_export_edits)
        edits.extend(self.registration_wiring_edits)
        edits.extend(self.consumer_edits)
        return tuple(edits)

    def destination_insertion(
        self,
        context: CodemodSelectorContext,
    ) -> SourceInsertion:
        destination_source = context.sources_by_file_path[self.destination_path]
        insertion_line = self.dependency_report.destination_insertion_line
        leading_boundary = self.source_blocks[0].declaration.destination_boundary
        return SourceInsertion(
            file_path=self.destination_path,
            insertion_line=insertion_line,
            inserted_lines=SourceTargetEditor.source_lines(
                self.destination_source(destination_source, insertion_line, context)
            ),
            leading_boundary=leading_boundary,
            rationale=self.rationale
            or (
                f"Move symbols {self.dependency_report.moved_symbol_names!r} "
                f"into {self.destination_path!r}."
            ),
        )

    def destination_source(
        self,
        destination_source: str,
        insertion_line: int,
        context: CodemodSelectorContext,
    ) -> str:
        rebase = _MovedImports.of(
            context,
            self.source_path,
            BatchModuleMove.modules(self.batch, context.module_import_graph),
        )
        local_import_pruner = _RedundantMovedLocalImports.of(
            self,
            destination_source,
            context,
        )
        moved_source = "\n\n\n".join(
            local_import_pruner.pruned(
                self.name_redirect.moved_text(
                    context.module_import_graph,
                    rebase.applied(block.moved_source.strip("\n")),
                )
            )
            for block in self.source_blocks
        )
        if self.dependency_report.synthesized_module_loggers:
            logger_prefix = "\n".join(
                logger_decl.declaration_source
                for logger_decl in self.dependency_report.synthesized_module_loggers
            )
            moved_source = f"{logger_prefix}\n\n\n{moved_source}"
        if self.dependency_report.carried_optional_import_blocks:
            optional_prefix = "\n\n".join(
                block.source_text
                for block in self.dependency_report.carried_optional_import_blocks
            )
            moved_source = f"{optional_prefix}\n\n\n{moved_source}"
        spacing = DestinationInsertionSpacing.from_source(
            destination_source,
            insertion_line,
            inserted_source_is_import_block=False,
            boundary=self.source_blocks[0].declaration.destination_boundary,
        )
        return f"{spacing.leading_separator}{moved_source}{spacing.trailing_separator}"


@dataclass(frozen=True, kw_only=True)
class RetainedCallOperation(RepositorySourceReprovedOperation):
    """A module operation that rewrites strings naming the module, except in the
    claim of a call named in `retained_calls`: its first positional argument
    records the module's old identity on purpose (evidence that the path is gone,
    such as PathsAbsent's paths or PatternAbsent's pattern) inside an otherwise
    live file, and stays as written. The call's other arguments say where to
    look, and follow the move like any other mention: a search scope left on the
    old path would read a file that no longer exists and hold vacuously."""

    retained_calls: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )


def _package_inits(graph: SourceModuleImportGraph, path: str) -> frozenset[str]:
    """The indexed packages above the file at `path`, by their `__init__.py`."""

    return frozenset(
        source_file.module_name
        for directory in PurePosixPath(path).parents
        if (source_file := graph.source_file_by_path.get(f"{directory}/__init__.py")) is not None
    )


@dataclass(frozen=True)
class BatchModuleMove(CodemodPayloadRecord):
    """A module another move of the same stage takes, whole, to a new home."""

    source_path: str = codemod_payload_field(SourcePathPayloadValueCodec())
    destination_path: str = codemod_payload_field(SourcePathPayloadValueCodec())

    def source_module(self, import_graph: SourceModuleImportGraph) -> str:
        module = import_graph.module_name_for_file_path(self.source_path)
        if module is None:
            raise ValueError(f"{self.source_path!r} has no module name")
        return module

    def destination_module(self, import_graph: SourceModuleImportGraph) -> str:
        """The module the destination path names under its enclosing import root
        (either the source's root or any indexed repository root in `import_graph`)."""
        existing = import_graph.module_name_for_file_path(self.destination_path)
        if existing is not None:
            return existing
        destination = PurePosixPath(self.destination_path)
        source = PurePosixPath(self.source_path)
        name = self.source_module(import_graph)
        candidate_roots: set[PurePosixPath] = {
            source.parents[name.count(".") + (source.name == PACKAGE_INIT_FILE_NAME)]
        }
        for indexed in import_graph.source_index.files:
            indexed_path = PurePosixPath(indexed.file_path)
            depth = indexed.module_name.count(".") + (
                indexed_path.name == PACKAGE_INIT_FILE_NAME
            )
            if depth < len(indexed_path.parents):
                candidate_roots.add(indexed_path.parents[depth])
        matching_roots = [
            root for root in candidate_roots if destination.is_relative_to(root)
        ]
        matched_root = (
            max(matching_roots, key=lambda root: len(root.parts))
            if matching_roots
            else source.parents[name.count(".") + (source.name == PACKAGE_INIT_FILE_NAME)]
        )
        parts = destination.relative_to(matched_root).with_suffix("").parts
        return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)

    @staticmethod
    def modules(
        batch: tuple[BatchModuleMove, ...], import_graph: SourceModuleImportGraph
    ) -> dict[str, str]:
        """Each batch module's name, to the name of its new home."""
        return {
            move.source_module(import_graph): move.destination_module(import_graph)
            for move in batch
        }

    @staticmethod
    def modules_for(
        batch: tuple[BatchModuleMove, ...],
        context: CodemodSelectorContext,
        identity: ModuleImportBindingIdentity,
    ) -> Mapping[str, str]:
        """`modules`, as one import binding reads them (`read_homes`), each
        imported name traced to its declaring module by `ImportedNameOwner`."""

        return identity.read_homes(
            BatchModuleMove.modules(batch, context.module_import_graph),
            partial(ImportedNameOwner.declaring_module, context),
        )

    @staticmethod
    def home(batch: tuple[BatchModuleMove, ...], path: str) -> str:
        """Where a declaration in `path` lives once the stage has run."""
        return next((move.destination_path for move in batch if move.source_path == path), path)


@dataclass(frozen=True, kw_only=True)
class DestinationModuleOperationABC(RepositorySourceReprovedOperation):
    """A module operation whose destination has one source path."""

    creates_destination_module: ClassVar[bool] = False
    destination_path: str = codemod_payload_field(SourcePathPayloadValueCodec())

    def extra_package_inits(self, context: CodemodSelectorContext) -> tuple[str, ...]:
        """Additional package `__init__.py` files required by this operation."""

        del context
        return ()


@dataclass(frozen=True, kw_only=True)
class NewModuleCreationOperationABC(DestinationModuleOperationABC):
    """Create a module and its missing package declarations atomically."""

    creates_destination_module: ClassVar[bool] = True

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        return self.required_reproof(
            lambda: (
                SourceFileCreation.from_operation(
                    self,
                    requested_path=self.destination_path,
                    source_index=context.source_index,
                    source=self.initial_destination_source(context),
                ),
                *(
                    SourceFileCreation.from_operation(
                        self,
                        requested_path=init_path,
                        source_index=context.source_index,
                        source="",
                    )
                    for init_path in dict.fromkeys(
                        (
                            *self.undeclared_package_inits(context),
                            *self.extra_package_inits(context),
                        )
                    )
                ),
            )
        )

    def undeclared_package_inits(self, context: CodemodSelectorContext) -> tuple[str, ...]:
        """The `__init__.py` of each directory the destination creates inside a
        declared package: a module written under `pkg/` (which has its
        `__init__.py`) into `pkg/sub/` makes `sub` a package the way its parent
        is. Under no declared package (a top-level or namespace layout), none."""

        sources = context.sources_by_file_path
        missing: list[str] = []
        directory = PurePosixPath(self.destination_path).parent
        while directory != directory.parent:
            init_path = (directory / PACKAGE_INIT_FILE_NAME).as_posix()
            if init_path in sources:
                return tuple(reversed(missing))
            if init_path != self.destination_path:
                missing.append(init_path)
            directory = directory.parent
        return ()

    def initial_destination_source(self, context: CodemodSelectorContext) -> str:
        """The source this particular operation creates."""

        source_path = self.required_source_path(context, self.operation_key())
        return self._initial_destination_source_for(context, source_path)

    @abstractmethod
    def _initial_destination_source_for(
        self, context: CodemodSelectorContext, source_path: str
    ) -> str:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class ModuleSymbolMoveOperation(DestinationModuleOperationABC):
    """Repository-proved destination contract for module-symbol moves."""

    batch: tuple[BatchModuleMove, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(BatchModuleMove), default=()
    )
    """The other moves of the same stage. Every move derives from the stage's
    starting state, so the code this one carries names each batch module at its
    new home, and this move leaves the batch's sources to their own moves."""
    registration_wiring: type[DestinationRegistrationWiring] = codemod_payload_field(
        CasePayloadValueCodec(
            DestinationRegistrationWiring,
            declared_default=NoDestinationRegistrationWiring,
        ),
        default=NoDestinationRegistrationWiring,
    )
    """Runtime registration import wiring for the moved destination module."""

    def extra_package_inits(self, context: CodemodSelectorContext) -> tuple[str, ...]:
        return self.registration_wiring.extra_package_inits(
            self.indexed_destination_path(context),
            context.sources_by_file_path,
        )

    def module_context_names_following(
        self,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        moved_names: frozenset[str],
    ) -> frozenset[str]:
        """Module-context names whose meaning moves with the code. Into a module that
        already exists, none: `__name__` there names another module."""
        del context
        return frozenset()

    def moves_whole_module(self, context: CodemodSelectorContext) -> bool:
        """Whether the destination becomes the source module under a new name. A module
        that already exists stays another module, so a move into one never does."""
        del context
        return False

    def whole_module_home(self, context: CodemodSelectorContext) -> str | None:
        """The module the source becomes under its new name, when it moves whole: a
        binding of the module object names it there."""
        del context
        return None

    def reader_bindings(
        self,
        context: CodemodSelectorContext,
        report: ModuleMoveDependencyReport,
        source_table: ModuleSymbolTable,
        moved_names: frozenset[str],
    ) -> frozenset[str]:
        """What the destination binds for a source alias's readers besides the moved
        declarations. Only a whole module's move makes the destination the module the
        alias meant, with its imports travelling and its following context names read
        there; any other move leaves those on the source that stays."""
        if not self.moves_whole_module(context):
            return frozenset()
        return frozenset(
            (
                *report.imported_dependency_names,
                *self.module_context_names_following(context, source_table, moved_names),
            )
        )

    def module_context_detail(self, context: CodemodSelectorContext, name: str) -> str:
        """How a module-context name the move leaves behind reads in its refusal."""
        del context
        return name

    def dependency_report(
        self,
        context: CodemodSelectorContext,
    ) -> ModuleMoveDependencyReport:
        return self.move_plan(context).dependency_report

    def indexed_destination_path(self, context: CodemodSelectorContext) -> str:
        """The destination as the source index spells paths: the indexed file when it
        exists, else the path a created module will take."""

        existing = context.module_import_graph.source_file_for_path(self.destination_path)
        if existing is not None:
            return existing.file_path
        return SourceCreationPathAuthority.from_source_index(
            self.destination_path, context.source_index
        ).resolved_path()

    def require_no_package_init_cycle(self, context: CodemodSelectorContext) -> None:
        """Importing the new home runs each package `__init__` above it first. Every
        module importing the source when it loads now imports the new home, so a
        package the destination adds whose `__init__` imports one of those modules,
        directly or through others, closes a cycle Python resolves to a half-built
        module: the move refuses, naming it. The package's own modules are exempt:
        Python loads a submodule while its package is mid-init."""

        graph = context.module_import_graph
        source_path = self.required_source_path(context, self.operation_key())
        source = graph.module_name_for_file_path(source_path)
        destination = self.indexed_destination_path(context)
        packages = _package_inits(graph, destination) - _package_inits(graph, source_path)
        importers = sorted(
            module for module, imported in graph.import_edges_by_module.items() if source in imported
        )
        for package in sorted(packages):
            reached = graph.reachable_modules(package)
            for importer in importers:
                if importer == package or importer.startswith(f"{package}."):
                    continue
                if importer in reached:
                    raise NeedsInput(
                        f"{importer} imports {source}, which would then live under {package}: "
                        f"loading it runs {package}'s __init__ first, which imports {importer} "
                        "back, a cycle that leaves one of them half-built",
                        NeededInput.SOURCE_CHANGE,
                    )

    def require_members_stay_walked(self, context: CodemodSelectorContext) -> None:
        """A family that walks a package for its members registers a member only
        where the walk reaches. A move that takes a moved class, or a class it
        inherits a walk from, out of that reach refuses, naming the family and
        its root: nothing else would notice the member had stopped registering."""

        graph = context.module_import_graph
        source_path = self.required_source_path(context, self.operation_key())
        row = BatchModuleMove(
            source_path=source_path, destination_path=self.indexed_destination_path(context)
        )
        source, destination = row.source_module(graph), row.destination_module(graph)
        modules = tuple(
            context.parsed_module_for_source_path(source_file.file_path)
            for source_file in context.source_index.files
        )
        if not any_walk_root_may_leave(modules, source, destination):
            return
        index = context.required_class_family_index
        families_by_bound: list[tuple[str, tuple[str, ...]]] = []
        all_families: set[str] = set()
        for declaration in self.move_selection(context, source_path).declarations:
            for bound_name in declaration.bound_names:
                symbol = index.symbol_for(file_path=source_path, qualname=bound_name)
                if symbol is None:
                    continue
                families = (symbol, *index.ancestor_symbols(symbol))
                families_by_bound.append((bound_name, families))
                all_families.update(families)
        if not families_by_bound:
            return
        walk_roots_by_family: dict[str, list[tuple[str, FamilyWalkRoot]]] = {}
        for receiver, root in family_walk_roots(modules, frozenset(all_families)):
            walk_roots_by_family.setdefault(receiver, []).append(
                (receiver.rpartition(".")[2], root)
            )
        for bound_name, families in families_by_bound:
            roots = (
                *(
                    (declared.qualname, declared.registry_facts.walk_root)
                    for family in families
                    if (declared := index.class_for(family)) is not None
                ),
                *(
                    pair
                    for family in families
                    for pair in walk_roots_by_family.get(family, ())
                ),
            )
            for family_name, root in roots:
                reason = root.leaving_reason(source, destination)
                if reason is not None:
                    raise NeedsInput(
                        f"{bound_name} is a member of the {family_name} family, "
                        f"and moving it to {destination} would stop it registering: {reason}",
                        NeededInput.SOURCE_CHANGE,
                    )

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.required_reproof(lambda: self.require_no_package_init_cycle(context))
            self.required_reproof(lambda: self.require_members_stay_walked(context))
            dependency_report = self.required_reproof(
                lambda: self.dependency_report(context)
            )
        except CodemodOperationPreflightError as error:
            return (error.report,)
        if dependency_report.is_clean:
            status = CodemodPreflightStatus.PASSED
            message = "Module symbol move dependency closure is clean"
        else:
            status = CodemodPreflightStatus.FAILED
            message = dependency_report.error_message
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=status,
                message=message,
                detail=dependency_report,
                needs=dependency_report.needs,
            ),
        )

    @abstractmethod
    def source_local_dependency_resolution(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        source_path: str,
        destination_table: ModuleSymbolTable,
        names: tuple[str, ...],
    ) -> ModuleMoveSourceLocalDependencyResolution:
        """Resolve source-owned dependencies through this move's binding policy."""

        raise NotImplementedError

    def source_export_prune_edits(
        self,
        context: CodemodSelectorContext,
        *,
        source_path: str,
        moved_symbol_names: tuple[str, ...],
        reader_bindings: frozenset[str],
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        """Optional source `__all__` pruning edits when relocating exported symbols."""

        del context, source_path, moved_symbol_names, reader_bindings, rationale
        return (), frozenset()

    def lazy_export_table_edits(
        self,
        context: CodemodSelectorContext,
        *,
        source_module_name: str,
        destination_module_name: str,
        moved_symbol_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """Optional `lazy_exports(...)` dict rewrites when relocating symbols."""

        del context, source_module_name, destination_module_name, moved_symbol_names, rationale
        return ()

    @abstractmethod
    def source_binding_import_sources(
        self,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        source_path: str,
        destination_path: str,
        moved_symbol_names: tuple[str, ...],
        reader_bindings: frozenset[str],
        pruned_export_names: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """Return source bindings required after moving the declarations.
        `reader_bindings` are the names the destination binds besides the moved
        declarations (ModuleSymbolMoveOperation.reader_bindings)."""

        raise NotImplementedError

    def move_plan(
        self,
        context: CodemodSelectorContext,
    ) -> SourceTopLevelSymbolClosureMovePlan:
        """The move's plan for this source state, built once: preflight reads its
        dependency report and the edits read its source edits."""
        return context.retained_operation_derivation(
            (self, ModuleSymbolMoveOperation.move_plan),
            lambda: self._derived_move_plan(context),
        )

    def _derived_move_plan(
        self,
        context: CodemodSelectorContext,
    ) -> SourceTopLevelSymbolClosureMovePlan:
        source_path = self.required_source_path(context, self.operation_key())
        destination_path = SourcePathResolutionAuthority.from_source_index(
            self.destination_path,
            context.source_index,
        ).required_path()
        if source_path == destination_path:
            raise NeedsInput(
                "Module symbol move destination must differ from source",
                NeededInput.OPERATION,
            )
        return SourceTopLevelSymbolClosureMovePlan.from_request(
            SourceTopLevelSymbolClosureMoveRequest(
                selection=self.move_selection(context, source_path),
                destination_path=destination_path,
                maximum_moved_symbol_count=self.moved_symbol_count_limit(),
                rationale=self.rationale,
            ),
            context=context,
            operation=self,
        )

    def move_symbol_qualnames(
        self,
        context: CodemodSelectorContext,
        source_path: str,
    ) -> tuple[str, ...]:
        """Return the declaration names derived from the current selection."""

        return self.move_selection(context, source_path).symbol_qualnames

    @abstractmethod
    def move_selection(
        self,
        context: CodemodSelectorContext,
        source_path: str,
    ) -> SourceTopLevelSymbolMoveSelection:
        """Return exact declarations to move from the current source state."""

        raise NotImplementedError

    @abstractmethod
    def moved_symbol_count_limit(self) -> int | None:
        """Return the explicit closure bound, or no bound for an exact selection."""

        raise NotImplementedError

    def move_source_edits(
        self,
        context: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        return self.move_plan(context).source_edits(context)

    def source_edits_from_snapshot(
        self,
        context: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        return (
            *self.source_file_creations(context),
            *self.move_source_edits(context),
        )


@dataclass(frozen=True, kw_only=True)
class ExplicitModuleSymbolSelectionOperationABC(ModuleSymbolMoveOperation):
    """Operation whose payload explicitly selects every moved declaration."""

    symbol_qualnames: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def moved_symbol_count_limit(self) -> None:
        return None

    def move_selection(
        self,
        context: CodemodSelectorContext,
        source_path: str,
    ) -> SourceTopLevelSymbolMoveSelection:
        return SourceTopLevelSymbolMoveSelection.exact(
            source_path,
            context.module_nodes_by_file_path[source_path],
            self.symbol_qualnames,
        )


@dataclass(frozen=True, kw_only=True)
class DependencyClosureModuleSymbolSelectionOperationABC(ModuleSymbolMoveOperation):
    """Operation deriving a complete movable closure from semantic roots."""

    root_symbol_qualnames: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )
    maximum_moved_symbol_count: int = codemod_payload_field(
        RequiredIntegerPayloadValueCodec()
    )
    stop_at_source_symbols: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )

    def moved_symbol_count_limit(self) -> int:
        return self.maximum_moved_symbol_count

    def move_selection(
        self,
        context: CodemodSelectorContext,
        source_path: str,
    ) -> SourceTopLevelSymbolMoveSelection:
        return SourceTopLevelSymbolMoveSelection.dependency_closure(
            source_path,
            context.module_nodes_by_file_path[source_path],
            self.root_symbol_qualnames,
            stop_at_source_symbols=self.stop_at_source_symbols,
        )


@dataclass(frozen=True, kw_only=True)
class ExistingModuleSymbolMoveOperationABC(ModuleSymbolMoveOperation):
    """Module move whose destination already belongs to the source index."""

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        return self.required_reproof(
            lambda: tuple(
                SourceFileCreation.from_operation(
                    self,
                    requested_path=init_path,
                    source_index=context.source_index,
                    source="",
                )
                for init_path in self.extra_package_inits(context)
            )
        )


@dataclass(frozen=True)
class _ModuleSiblingData(ABC):
    """What a module reads about where it sits: files beside it through `__file__`, its
    top package's directory, and `__package__` as a value. A move that takes the whole
    module keeps a name following the code only while every read of it keeps its value
    there: a file beside the module is carried along, the top package's directory is
    the same from any module inside it, and `__package__` is unchanged only beside the
    source. Every other name stays behind, with why, and the move refuses."""

    _LOCATION_NAMES: ClassVar[tuple[str, ...]] = ("__file__", "__package__")

    stays: Mapping[str, str]
    """Each location name whose reads change at the destination, with why."""

    @property
    def following(self) -> frozenset[str]:
        """The module-context names whose meaning this data lets follow the code."""
        return frozenset(name for name in self._LOCATION_NAMES if name not in self.stays)

    @abstractmethod
    def carry(
        self, context: CodemodSelectorContext, operation: RefactorRecipeOperation
    ) -> tuple[TextFileChange, ...]: ...

    def detail(self, name: str) -> str:
        """How a module-context name that stays behind reads in the refusal."""
        if name in self.stays:
            return f"{name} ({self.stays[name]})"
        return name

    @classmethod
    def of(
        cls, context: CodemodSelectorContext, source_path: str, destination_path: str
    ) -> _ModuleSiblingData:
        """Files are carried only when every `__file__` read is `Path(__file__).with_name(NAME)`,
        `Path(__file__).parent / NAME` for a literal NAME, or the top package's directory
        `Path(__file__).resolve().parents[(__package__ or "").count(".")]`; each NAME exists
        beside the source, no other indexed module beside it spells that NAME, none of the
        files under it is a Python source the scan indexes, and nothing of that name stands
        beside the destination yet."""

        source_dir = Path(source_path).parent
        destination_dir = Path(destination_path).parent
        parsed = context.parsed_module_for_source_path(source_path)
        module = parsed.module
        stays: dict[str, str] = {}
        try:
            reads = _SiblingFileReads.reads(parsed)
        except _UnrecognizedFileRead as read:
            reads = ()
            stays["__file__"] = f"it reads `__file__` as {read}, not as a file beside the module"
        located = frozenset(node for read in reads for node in read.package_reads)
        if located and not _TopPackageRead.keeps_value(
            context.module_import_graph, source_path, destination_path
        ):
            stays["__file__"] = stays["__package__"] = (
                "it reads its top package's directory, and the destination is in another top package"
            )
        if source_dir != destination_dir and any(
            isinstance(node, ast.Name) and node.id == "__package__" and node not in located
            for node in ast.walk(module)
        ):
            stays["__package__"] = "it reads `__package__`, which names another package at the destination"
        names = frozenset(name for read in reads for name in read.sibling_names)
        if not names:
            if not located:
                stays.setdefault("__file__", "it reads `__file__` without naming a file beside the module")
            return _NoSiblingCarry(stays)
        # A neighbour reaches the file only by spelling its name.
        for other_path, other_module in context.module_nodes_by_file_path.items():
            if other_path != source_path and Path(other_path).parent == source_dir:
                if shared := sorted(names & _SiblingFileReads.spelled(other_module)):
                    return _NoSiblingCarry({**stays, "__file__": f"{other_path!r} also names {shared!r}"})
        files: list[tuple[Path, Path]] = []
        for name in sorted(names):
            sibling = source_dir / name
            if not sibling.exists():
                return _NoSiblingCarry({**stays, "__file__": f"{sibling.as_posix()!r} does not exist"})
            if (destination_dir / name).exists():
                return _NoSiblingCarry(
                    {**stays, "__file__": f"{(destination_dir / name).as_posix()!r} already exists"}
                )
            members = (
                sorted(path for path in sibling.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
                if sibling.is_dir()
                else [sibling]
            )
            # A carried file is data beside the module; a Python source the scan indexes is code,
            # and carrying it as text would move a module (a package's own __init__.py) as data.
            if code := next((member for member in members if member.as_posix() in context.sources_by_file_path), None):
                return _NoSiblingCarry(
                    {**stays, "__file__": f"{code.as_posix()!r}, beside it under {name!r}, is Python source"}
                )
            files.extend((member, destination_dir / member.relative_to(source_dir)) for member in members)
        try:
            texts = tuple(
                (source.as_posix(), destination.as_posix(), source.read_text(encoding="utf-8"))
                for source, destination in files
            )
        except UnicodeDecodeError as error:
            return _NoSiblingCarry({**stays, "__file__": f"a file it reads is not UTF-8 text ({error.reason})"})
        return _CarriedSiblingData(stays, texts)


@dataclass(frozen=True)
class _NoSiblingCarry(_ModuleSiblingData):
    """No file beside the module moves with it."""

    def carry(
        self, context: CodemodSelectorContext, operation: RefactorRecipeOperation
    ) -> tuple[TextFileChange, ...]:
        del context, operation
        return ()


@dataclass(frozen=True)
class _CarriedSiblingData(_ModuleSiblingData):
    files: tuple[tuple[str, str, str], ...]

    def carry(
        self, context: CodemodSelectorContext, operation: RefactorRecipeOperation
    ) -> tuple[TextFileChange, ...]:
        """Each file moves, and every data file the indexed code reads that spells
        a moved file's project path follows it."""

        return (
            *(
                change
                for source, destination, text in self.files
                for change in TextFileCarryEnd.carry(
                    operation, source_path=source, destination_path=destination, text=text
                )
            ),
            *_CodeReadDataFiles.path_edits(
                context,
                operation,
                tuple((source, destination) for source, destination, _text in self.files),
            ),
        )


class _LocationRead(ABC):
    """One read of where a module sits through `__file__`."""

    @property
    def sibling_names(self) -> frozenset[str]:
        """The files beside the module this read names."""
        return frozenset()

    @property
    def package_reads(self) -> frozenset[ast.Name]:
        """The `__package__` reads this read accounts for."""
        return frozenset()


@dataclass(frozen=True)
class _SiblingRead(_LocationRead):
    """`Path(__file__).with_name(NAME)` or `Path(__file__).parent / NAME`."""

    name: str

    @property
    def sibling_names(self) -> frozenset[str]:
        return frozenset((self.name,))


@dataclass(frozen=True)
class _TopPackageRead(_LocationRead):
    """`Path(__file__).resolve().parents[(__package__ or "").count(".")]`: the directory of
    the module's top package, the same from every module inside it."""

    package: ast.Name

    @property
    def package_reads(self) -> frozenset[ast.Name]:
        return frozenset((self.package,))

    @staticmethod
    def keeps_value(
        import_graph: SourceModuleImportGraph, source_path: str, destination_path: str
    ) -> bool:
        """Whether the read names the same directory from the destination, whose
        package is where it sits under the import root the source sits under."""
        name = import_graph.module_name_for_file_path(source_path)
        if name is None:
            raise ValueError(f"Source module identity is unavailable for {source_path!r}")
        source = Path(source_path)
        root = source.parents[name.count(".") + (source.name == "__init__.py")]
        destination = Path(destination_path)
        if not destination.is_relative_to(root):
            return False

        def directory(path: Path) -> Path:
            return path.parents[max(len(path.relative_to(root).parent.parts) - 1, 0)]

        return directory(source) == directory(destination)


class _UnrecognizedFileRead(ValueError):
    """A read of `__file__` other than naming a file beside the module."""


class _PathFileReadStep(Family, ABC, root=True, affix="ReadStep"):
    """One recognized `Path(__file__).<attr>` access pattern."""

    @classmethod
    @abstractmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        raise NotImplementedError

    @classmethod
    def decode_step(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        try:
            member = cls.decode(step.attr)
        except LookupError:
            return None
        return member.decode_parent_chain(step, parents)


class _WithNameReadStep(_PathFileReadStep, name="with_name"):
    @classmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        match parents.get(step):
            case ast.Call(
                func=callee,
                args=[ast.Constant(value=str() as sibling_name)],
            ) if callee is step:
                return _SiblingRead(sibling_name)
        return None


class _ParentReadStep(_PathFileReadStep, name="parent"):
    @classmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        match parents.get(step):
            case ast.BinOp(
                left=lhs,
                op=ast.Div(),
                right=ast.Constant(value=str() as sibling_name),
            ) if lhs is step:
                return _SiblingRead(sibling_name)
        return None


class _ResolveReadStep(_PathFileReadStep, name="resolve"):
    @classmethod
    def decode_parent_chain(
        cls, step: ast.Attribute, parents: Mapping[ast.AST, ast.AST]
    ) -> _LocationRead | None:
        resolved = parents.get(step)
        if resolved is None:
            return None
        ancestors = parents.get(resolved)
        if ancestors is None:
            return None
        match resolved, ancestors, parents.get(ancestors):
            case (
                ast.Call(args=[], keywords=[]) as resolution,
                ast.Attribute(attr="parents") as directories,
                ast.Subscript(
                    slice=ast.Call(
                        func=ast.Attribute(
                            value=ast.BoolOp(
                                op=ast.Or(),
                                values=[ast.Name(id="__package__") as package, ast.Constant(value="")],
                            ),
                            attr="count",
                        ),
                        args=[ast.Constant(value=".")],
                        keywords=[],
                    )
                ) as indexed,
            ) if resolution.func is step and indexed.value is directories:
                return _TopPackageRead(package)
        return None


class _SiblingFileReads:
    """How a module reads where it sits through `__file__`."""

    @staticmethod
    def reads(parsed: ParsedModule) -> tuple[_LocationRead, ...]:
        parents = parsed.syntax_index.parent_by_node
        return tuple(
            _SiblingFileReads._read(node, parents)
            for node in ast.walk(parsed.module)
            if isinstance(node, ast.Name) and node.id == "__file__"
        )

    @staticmethod
    def spelled(module: ast.Module) -> frozenset[str]:
        """Every string constant the module spells, any one of which may name a file."""
        return frozenset(
            node.value
            for node in ast.walk(module)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )

    @staticmethod
    def _read(node: ast.Name, parents: Mapping[ast.AST, ast.AST]) -> _LocationRead:
        call = parents.get(node)
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "Path"
            and call.args == [node]
            and not call.keywords
        ):
            raise _UnrecognizedFileRead(ast.unparse(call or node))
        step = parents.get(call)
        if isinstance(step, ast.Attribute):
            decoded = _PathFileReadStep.decode_step(step, parents)
            if decoded is not None:
                return decoded
        raise _UnrecognizedFileRead(ast.unparse(step or call))


@dataclass(frozen=True, kw_only=True)
class NewModuleSymbolMoveOperationABC(
    NewModuleCreationOperationABC,
    ModuleSymbolMoveOperation,
):
    """Module move whose destination source is created atomically."""

    def module_context_names_following(
        self,
        context: CodemodSelectorContext,
        source_table: ModuleSymbolTable,
        moved_names: frozenset[str],
    ) -> frozenset[str]:
        """When every name the source declares moves into the module this move creates,
        the moved code is that module under its new name, so `__name__` (a logger's, say)
        names the destination and `__doc__` (an argparse description) reads the
        docstring the destination opens with. `__file__` and `__package__` follow only
        while every read of them keeps its value at the destination (_ModuleSiblingData)."""
        del moved_names
        if not self.moves_whole_module(context):
            return frozenset()
        following = frozenset(("__name__",)) | self.sibling_data(context).following
        if self.destination_source is None and self.destination_docstring is None:
            return following | {"__doc__"}
        return following

    def moves_whole_module(self, context: CodemodSelectorContext) -> bool:
        source_path = self.required_source_path(context, self.operation_key())
        return self.move_selection(context, source_path).takes_whole_module

    def whole_module_home(self, context: CodemodSelectorContext) -> str | None:
        if not self.moves_whole_module(context):
            return None
        return context.module_import_graph.module_name_for_file_path(self.destination_path)

    def module_context_detail(self, context: CodemodSelectorContext, name: str) -> str:
        if not self.moves_whole_module(context):
            return name
        return self.sibling_data(context).detail(name)

    def sibling_data(self, context: CodemodSelectorContext) -> _ModuleSiblingData:
        source_path = self.required_source_path(context, self.operation_key())
        return _ModuleSiblingData.of(context, source_path, self.destination_path)

    def text_file_changes(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[TextFileChange, ...]:
        """The data beside the source that moves with it, when the whole module moves."""

        if not self.moves_whole_module(context):
            return super().text_file_changes(context)
        return (*super().text_file_changes(context), *self.sibling_data(context).carry(context, self))

    destination_source: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    destination_docstring: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )

    def _initial_destination_source_for(
        self, context: CodemodSelectorContext, source_path: str
    ) -> str:
        """Resolve caller source, or the caller's module docstring followed by the
        source module's derived annotation policy."""

        if self.destination_source is not None:
            return self.destination_source
        source_module = context.module_nodes_by_file_path[source_path]
        prelude = ModuleAnnotationEvaluationMode.from_module(source_module).new_module_prelude()
        if self.destination_docstring is not None:
            return f'"""{self.destination_docstring}"""\n\n{prelude}'
        if (
            self.moves_whole_module(context)
            and ast.get_docstring(source_module) is not None
        ):
            return (
                f"{ast.get_source_segment(context.sources_by_file_path[source_path], source_module.body[0])}"
                f"\n\n{prelude}"
            )
        return prelude


@dataclass(frozen=True, kw_only=True)
class RelocateModuleToNewModuleOperation(NewModuleCreationOperationABC, RetainedCallOperation):
    """Move an entire ordered module body, including executable statements before
    its first declaration or a script with no declarations at all."""

    def _initial_destination_source_for(
        self, context: CodemodSelectorContext, source_path: str
    ) -> str:
        return context.sources_by_file_path[source_path]

    def _populates_existing_empty_package_init(
        self, context: CodemodSelectorContext
    ) -> bool:
        """Whether relocating a package `__init__.py` onto an empty `__init__.py`
        stub (for example one created when moving the package's submodules first)."""

        source_path = self.required_source_path(context, self.operation_key())
        if (
            PurePosixPath(source_path).name != PACKAGE_INIT_FILE_NAME
            or PurePosixPath(self.destination_path).name != PACKAGE_INIT_FILE_NAME
        ):
            return False
        existing = context.sources_by_file_path.get(self.destination_path)
        return existing is not None and not existing.strip()

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        if self._populates_existing_empty_package_init(context):
            return ()
        return super().source_file_creations(context)

    def require_relocation(self, context: CodemodSelectorContext) -> None:
        """Check location answers after native planning indexes the virtual destination."""
        source_path = self.required_source_path(context, self.operation_key())
        module = context.module_nodes_by_file_path[source_path]
        graph = context.module_import_graph
        source_module = graph.module_name_for_file_path(source_path)
        destination_module = graph.module_name_for_file_path(self.destination_path)
        if source_module is None or destination_module is None:
            raise ValueError("Whole-module placement requires both module identities")
        if source_module.rpartition(".")[0] != destination_module.rpartition(".")[0] and any(
            isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(module)
        ):
            raise ValueError("Whole-module placement across packages requires resolved relative imports")
        sibling = _ModuleSiblingData.of(context, source_path, self.destination_path)
        reads = {node.id for node in ast.walk(module) if isinstance(node, ast.Name)}
        blocked = sorted(reads & sibling.stays.keys())
        if blocked:
            raise ValueError(
                "Whole-module placement changes location-dependent reads: "
                + "; ".join(sibling.detail(name) for name in blocked)
            )

    def redirect(self, context: CodemodSelectorContext) -> WholeModuleNameRedirect:
        source_path = self.required_source_path(context, self.operation_key())
        table = ModuleSymbolTable(
            file_path=source_path,
            source=context.sources_by_file_path[source_path],
            module=context.module_nodes_by_file_path[source_path],
        )
        names = table.explicit_names
        return WholeModuleNameRedirect(
            source_path=source_path,
            destinations={name: self.destination_path for name in names},
            reader_path=self.destination_path,
            reader_bindings=names,
            home=context.module_import_graph.module_name_for_file_path(self.destination_path),
        )

    def identity_strings(self, context: CodemodSelectorContext) -> _ModuleIdentityStrings:
        redirect = self.redirect(context)
        return _ModuleIdentityStrings(
            redirect.source_path,
            redirect.source_module_name(context.module_import_graph),
            redirect.destinations,
            self.destination_path,
            frozenset(self.retained_calls),
        )

    def text_file_changes(self, context: CodemodSelectorContext) -> tuple[TextFileChange, ...]:
        strings = self.identity_strings(context)
        sibling = _ModuleSiblingData.of(context, strings.source_path, self.destination_path)
        return (
            *sibling.carry(context, self),
            *strings.manifest_edits(context, self),
            *strings.script_edits(context, self),
        )

    def source_file_deletions(self, context: CodemodSelectorContext) -> tuple[SourceFileDeletion, ...]:
        return (
            SourceFileDeletion(
                operation_type=type(self),
                file_path=self.required_source_path(context, self.operation_key()),
                rationale=self.rationale_text("Delete the relocated module's original path."),
            ),
        )

    def _destination_edits(
        self, context: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        if not self._populates_existing_empty_package_init(context):
            return self.source_file_creations(context)
        source_path = self.required_source_path(context, self.operation_key())
        source_text = context.sources_by_file_path[source_path]
        existing = context.sources_by_file_path[self.destination_path]
        if source_text == existing:
            return ()
        return (
            SourceTextGeometry(existing).nominal_edit(
                file_path=self.destination_path,
                replacements=(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=0,
                        end_offset=len(existing),
                        replacement_source=source_text,
                    ),
                ),
            ),
        )

    @staticmethod
    def _require_no_unowned_from_imports(
        context: CodemodSelectorContext,
        *,
        source_path: str,
        source_module_name: str,
        owned_names: frozenset[str],
    ) -> None:
        """Refuse deleting a relocated module while a consumer imports a name it does not declare."""

        known_modules = context.module_import_graph.known_module_names
        is_package = PurePosixPath(source_path).name == PACKAGE_INIT_FILE_NAME
        for source_file, parsed in FilesReachingModule(context, source_module_name):
            if source_file.file_path == source_path:
                continue
            identity = source_file.module_path_identity
            for node in parsed.fact(ModuleImportStatements).import_froms:
                if (
                    identity.resolve_import_from_module(
                        imported_module=node.module,
                        level=node.level,
                    )
                    != source_module_name
                ):
                    continue
                unowned = tuple(
                    alias.name
                    for alias in node.names
                    if alias.name != "*"
                    and alias.name not in owned_names
                    and not (
                        is_package
                        and f"{source_module_name}.{alias.name}" in known_modules
                    )
                )
                if unowned:
                    raise ValueError(
                        f"{source_file.file_path!r}:{node.lineno} imports {unowned!r} "
                        f"from {source_module_name!r}, which declares none of them"
                    )

    def source_edits_from_snapshot(self, context: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        self.require_relocation(context)
        redirect = self.redirect(context)
        self._require_no_unowned_from_imports(
            context,
            source_path=redirect.source_path,
            source_module_name=redirect.source_module_name(context.module_import_graph),
            owned_names=redirect.reader_bindings,
        )
        return (
            *self._destination_edits(context),
            *redirect.consumer_edits(context, excluded_paths=frozenset({redirect.source_path})),
            *self.identity_strings(context).edits(context),
        )


@dataclass(frozen=True, kw_only=True)
class SourceBindingPreservingModuleSymbolMoveOperationABC(ModuleSymbolMoveOperation):
    """Move declarations while preserving public or locally required bindings."""

    def source_local_dependency_resolution(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        source_path: str,
        destination_table: ModuleSymbolTable,
        names: tuple[str, ...],
    ) -> ModuleMoveSourceLocalDependencyResolution:
        del import_graph, source_path, destination_table
        return ModuleMoveSourceLocalDependencyResolution.blocked(names)

    def source_binding_import_sources(
        self,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        source_path: str,
        destination_path: str,
        moved_symbol_names: tuple[str, ...],
        reader_bindings: frozenset[str],
        pruned_export_names: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        del reader_bindings, pruned_export_names
        import_graph = context.module_import_graph
        export_contract = module_public_export_contract(
            context.parsed_module_for_source_path(source_path)
        )
        retained_reference_names = source_table.referenced_names_excluding(
            moved_symbol_names,
            moved_symbol_names,
        )
        return tuple(
            (
                import_graph.required_reexport_source
                if export_contract.exposure_for(symbol_name).blocks_closed_boundary
                else import_graph.required_import_source
            )(
                importing_file_path=source_path,
                imported_file_path=destination_path,
                imported_name=symbol_name,
            )
            for symbol_name in moved_symbol_names
            if (
                export_contract.exposure_for(symbol_name).blocks_closed_boundary
                or symbol_name in retained_reference_names
            )
        )


@dataclass(frozen=True, kw_only=True)
class SourceBindingRelocatingModuleSymbolMoveOperationABC(ModuleSymbolMoveOperation):
    """Move declarations only when their former bindings can be removed."""

    prune_source_exports: bool = codemod_payload_field(
        BooleanPayloadValueCodec(),
        default=False,
    )

    def text_file_changes(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[TextFileChange, ...]:
        """Keep manifest references alongside the selected graph's Python edits."""

        return (
            *super().text_file_changes(context),
            *self.relocated_strings(context).manifest_edits(context, self),
        )

    def move_source_edits(
        self,
        context: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        """A string naming a moved name on the source (a patch target such as
        `"pkg.mod.Name.attr"`, a docstring's `pkg.mod.Name`) names its new home."""

        return (
            *super().move_source_edits(context),
            *self.relocated_strings(context).edits(context),
        )

    def relocated_strings(self, context: CodemodSelectorContext) -> _RelocatedNameStrings:
        """Every string mention of a name this move takes, on its source module."""

        redirect = self.move_plan(context).name_redirect
        return _RelocatedNameStrings(
            self.required_source_path(context, self.operation_key()),
            redirect.source_module_name(context.module_import_graph),
            redirect.destinations,
            None,
        )

    def source_local_dependency_resolution(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        source_path: str,
        destination_table: ModuleSymbolTable,
        names: tuple[str, ...],
    ) -> ModuleMoveSourceLocalDependencyResolution:
        source_module_name = import_graph.module_name_for_file_path(source_path)
        if source_module_name is None:
            raise ValueError(
                f"Source module identity is unavailable for {source_path!r}"
            )
        identities = {
            name: FromModuleImportBindingIdentity(
                module_name=source_module_name,
                member_name=name,
            )
            for name in names
        }
        conflict_names = tuple(
            name
            for name, identity in identities.items()
            if destination_table.conflicts_with_import_binding(
                name,
                identity,
                import_graph=import_graph,
            )
        )
        conflict_name_set = frozenset(conflict_names)
        import_dependencies = tuple(
            ModuleMoveSourceLocalDependency.from_source_declaration(
                import_graph,
                source_path=source_path,
                destination_path=destination_table.file_path,
                name=name,
            )
            for name, identity in identities.items()
            if name not in conflict_name_set
            if not destination_table.satisfies_import_binding(
                name,
                identity,
                ModuleImportScope.RUNTIME,
                import_graph=import_graph,
            )
        )
        return ModuleMoveSourceLocalDependencyResolution(
            import_dependencies=import_dependencies,
            destination_conflict_names=conflict_names,
        )

    def source_export_prune_edits(
        self,
        context: CodemodSelectorContext,
        *,
        source_path: str,
        moved_symbol_names: tuple[str, ...],
        reader_bindings: frozenset[str],
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        if not self.prune_source_exports or "__all__" in moved_symbol_names:
            return (), frozenset()
        source_parsed = context.parsed_module_for_source_path(source_path)
        export_contract = module_public_export_contract(source_parsed)
        blocked_names = export_contract.blocked_relocations(
            (*moved_symbol_names, *sorted(reader_bindings))
        )
        if not blocked_names:
            return (), frozenset()
        authority = ModulePublicExportSourceAuthority.from_module(source_parsed.module)
        if authority is None:
            return (), frozenset()
        pruned_set = frozenset(blocked_names)
        pruned = authority.pruned_assignment_source(source_parsed.module, pruned_set)
        if pruned is None:
            return (), frozenset()
        source_module_name = context.module_import_graph.module_name_for_file_path(
            source_path
        )
        if source_module_name is not None:
            blocker = _source_export_prune_blocker(
                context, source_path, source_module_name
            )
            if blocker:
                raise NeedsInput(
                    f"cannot prune {blocked_names!r} from `{source_path}` `__all__`: {blocker}",
                    NeededInput.SOURCE_CHANGE,
                )
        new_source, _pruned_name_ids = pruned
        geometry = SourceTextGeometry(context.sources_by_file_path[source_path])
        start_offset, end_offset = geometry.required_node_offsets(authority.statement)
        edit = geometry.nominal_edit(
            file_path=source_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start_offset,
                    end_offset=end_offset,
                    replacement_source=new_source,
                ),
            ),
            rationale=rationale
            or f"Prune relocated exports {blocked_names!r} from `{source_path}` `__all__`.",
        )
        return (edit,), pruned_set

    def lazy_export_table_edits(
        self,
        context: CodemodSelectorContext,
        *,
        source_module_name: str,
        destination_module_name: str,
        moved_symbol_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        return _lazy_export_table_edits(
            context,
            source_module_name=source_module_name,
            destination_module_name=destination_module_name,
            moved_symbol_names=moved_symbol_names,
            rationale=rationale,
        )

    def source_binding_import_sources(
        self,
        context: CodemodSelectorContext,
        *,
        source_table: ModuleSymbolTable,
        source_path: str,
        destination_path: str,
        moved_symbol_names: tuple[str, ...],
        reader_bindings: frozenset[str],
        pruned_export_names: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """The source imports back, without re-exporting, each moved name it still
        reads: every other importer is redirected to the destination. Refused when
        the moved declarations also read names the source keeps defining, since
        the two modules would then import each other."""

        export_contract = module_public_export_contract(
            context.parsed_module_for_source_path(source_path)
        )
        blocked_names = tuple(
            name
            for name in export_contract.blocked_relocations(
                (*moved_symbol_names, *sorted(reader_bindings))
            )
            if name not in pruned_export_names
        )
        if blocked_names:
            raise ValueError(
                "Source export contract does not prove binding relocation for "
                f"{blocked_names!r}"
            )
        excluded_decl_names = (
            (*moved_symbol_names, "__all__")
            if pruned_export_names
            else moved_symbol_names
        )
        retained_names = source_table.referenced_names_excluding(
            excluded_decl_names,
            moved_symbol_names,
        ).intersection(moved_symbol_names)
        if not retained_names:
            return ()
        defined_in_source = source_table.declared_names - frozenset(moved_symbol_names)
        moved_selection = SourceTopLevelSymbolMoveSelection.exact(
            source_path,
            source_table.module,
            moved_symbol_names,
        )
        moved_statements = tuple(
            statement
            for declaration in moved_selection.declarations
            for statement in declaration.statements
        )
        read_back = tuple(
            sorted(
                name
                for name in (
                    DeclarationDependencyProjection.from_declarations(moved_statements).names
                    & defined_in_source
                )
                if ModuleLoggerDeclaration.from_module_table(
                    source_table, name, context.module_import_graph
                )
                is None
            )
        )
        if read_back:
            raise ValueError(
                "Relocated symbols remain referenced by their source module "
                f"{tuple(sorted(retained_names))!r} while reading names it keeps "
                f"{read_back!r}: source and destination would import each other"
            )
        return tuple(
            context.module_import_graph.required_import_source(
                importing_file_path=source_path,
                imported_file_path=destination_path,
                imported_name=name,
            )
            for name in sorted(retained_names)
        )


@dataclass(frozen=True, kw_only=True)
class MoveSymbolsToModuleOperation(
    ExistingModuleSymbolMoveOperationABC,
    ExplicitModuleSymbolSelectionOperationABC,
    SourceBindingPreservingModuleSymbolMoveOperationABC,
):
    """Move an explicitly complete symbol set into an existing module."""


@dataclass(frozen=True, kw_only=True)
class RelocateSymbolsToModuleOperation(
    ExistingModuleSymbolMoveOperationABC,
    ExplicitModuleSymbolSelectionOperationABC,
    SourceBindingRelocatingModuleSymbolMoveOperationABC,
):
    """Move exact symbols and remove their former source-module bindings."""


@dataclass(frozen=True, kw_only=True)
class RelocateSymbolsToNewModuleOperation(
    NewModuleSymbolMoveOperationABC,
    ExplicitModuleSymbolSelectionOperationABC,
    SourceBindingRelocatingModuleSymbolMoveOperationABC,
):
    """Create a module, move exact symbols, and remove their former bindings."""


@dataclass(frozen=True, kw_only=True)
class MoveSymbolClosureToModuleOperation(
    ExistingModuleSymbolMoveOperationABC,
    DependencyClosureModuleSymbolSelectionOperationABC,
    SourceBindingPreservingModuleSymbolMoveOperationABC,
):
    """Move a root-derived dependency closure into an existing module."""


@dataclass(frozen=True, kw_only=True)
class ExtractSymbolsToNewModuleOperation(
    NewModuleSymbolMoveOperationABC,
    ExplicitModuleSymbolSelectionOperationABC,
    SourceBindingPreservingModuleSymbolMoveOperationABC,
):
    """Create a module and move an explicitly complete symbol set into it."""


@dataclass(frozen=True, kw_only=True)
class ExtractSymbolClosureToNewModuleOperation(
    NewModuleSymbolMoveOperationABC,
    DependencyClosureModuleSymbolSelectionOperationABC,
    SourceBindingPreservingModuleSymbolMoveOperationABC,
):
    """Create a module and derive the moved closure from semantic roots."""


@dataclass(frozen=True, kw_only=True)
class RelocateSymbolClosureToModuleOperation(
    ExistingModuleSymbolMoveOperationABC,
    DependencyClosureModuleSymbolSelectionOperationABC,
    SourceBindingRelocatingModuleSymbolMoveOperationABC,
):
    """Move a root-derived dependency closure into an existing module and remove former bindings."""


@dataclass(frozen=True, kw_only=True)
class RelocateSymbolClosureToNewModuleOperation(
    NewModuleSymbolMoveOperationABC,
    DependencyClosureModuleSymbolSelectionOperationABC,
    SourceBindingRelocatingModuleSymbolMoveOperationABC,
):
    """Create a module, move a root-derived dependency closure, and remove former bindings."""


@dataclass(frozen=True)
class ImportedNameOwner:
    """The indexed module that declares an imported name, followed through the
    modules that only re-import it; None when the name comes from outside the index."""

    @staticmethod
    def declaring_module(
        context: CodemodSelectorContext, module_name: str, name: str
    ) -> str | None:
        """The name of the indexed module declaring `name` (`declaring_path`)."""

        path = ImportedNameOwner.declaring_path(context, module_name, name)
        return None if path is None else context.module_import_graph.module_name_for_file_path(path)

    @staticmethod
    def _module_binding_index(
        context: CodemodSelectorContext,
        file_path: str,
    ) -> tuple[frozenset[str], dict[str, tuple[ast.Import | ast.ImportFrom, ast.alias]]]:
        def derive() -> tuple[
            frozenset[str],
            dict[str, tuple[ast.Import | ast.ImportFrom, ast.alias]],
        ]:
            table = ModuleSymbolTable(
                file_path=file_path,
                source=context.sources_by_file_path[file_path],
                module=context.module_nodes_by_file_path[file_path],
            )
            imports_by_bound_name: dict[str, tuple[ast.Import | ast.ImportFrom, ast.alias]] = {}
            for scope in ModuleImportScope:
                for node in scope.import_statements(table.module):
                    projection = ImportBoundNameProjection(node)
                    for alias in node.names:
                        bound_name = projection.alias_bound_name(alias)
                        if bound_name not in imports_by_bound_name:
                            imports_by_bound_name[bound_name] = (node, alias)
            return table.top_level_names, imports_by_bound_name

        return context.retained_operation_derivation(
            (ImportedNameOwner, "module_bindings", file_path),
            derive,
        )

    @staticmethod
    def _trace_declaring_path(
        context: CodemodSelectorContext,
        module_name: str,
        name: str,
    ) -> tuple[str | None, bool]:
        """Trace `(module_name, name)` through re-importing indexed modules.

        Returns `(declaring_file_path, cycled)`: `(path, False)` when an indexed
        module declares it, `(None, False)` when the chain cleanly leaves the
        index to an external/stdlib module, and `(None, True)` when indexed
        re-imports cycle without declaring it.
        """

        cache: dict[tuple[str, str], tuple[str | None, bool]] = (
            context.retained_operation_derivation(
                (ImportedNameOwner, "trace_declaring_path"),
                dict,
            )
        )
        start_key = (module_name, name)
        if start_key in cache:
            return cache[start_key]
        import_graph = context.module_import_graph
        seen: set[tuple[str, str]] = set()
        result: tuple[str | None, bool] = (None, False)
        current_module: str | None = module_name
        while current_module is not None:
            current_key = (current_module, name)
            if current_key in seen:
                result = (None, True)
                break
            if current_key in cache:
                result = cache[current_key]
                break
            seen.add(current_key)
            source_file = import_graph.unique_source_file_for_module_name(current_module)
            if source_file is None:
                result = (None, False)
                break
            top_level_names, imports_by_bound_name = ImportedNameOwner._module_binding_index(
                context, source_file.file_path
            )
            if name in top_level_names:
                result = (source_file.file_path, False)
                break
            binding = imports_by_bound_name.get(name)
            if binding is None:
                submodule = import_graph.unique_source_file_for_module_name(
                    f"{current_module}.{name}"
                )
                result = ((submodule or source_file).file_path, False)
                break
            node, alias = binding
            if isinstance(node, ast.Import):
                bound = alias.name if alias.asname else alias.name.split(".")[0]
                module = import_graph.unique_source_file_for_module_name(bound)
                result = (None if module is None else module.file_path, False)
                break
            current_module = source_file.module_path_identity.resolve_import_from_module(
                imported_module=node.module,
                level=node.level,
            )
            name = alias.name
        cache[start_key] = result
        return result

    @staticmethod
    def declaring_path(
        context: CodemodSelectorContext,
        module_name: str | None,
        name: str,
    ) -> str | None:
        """The indexed module declaring `name`, through modules that only rebind it.

        `from m import Y as name` rebinds `m`'s `Y`. `import m` and `import m as
        name` bind the module object, which is `m` itself (its top package for
        a dotted unaliased import), not a declaration of the module binding it.
        A `from pkg import name` that `pkg` does not bind reads the submodule
        `pkg.name`."""

        if module_name is None:
            return None
        owner, _cycled = ImportedNameOwner._trace_declaring_path(
            context, module_name, name
        )
        return owner


@dataclass(frozen=True)
class _DissolvedModuleBindings:
    """What a module that declares nothing still binds: each imported name and
    the indexed module that declares it, following re-export chains."""

    source_path: str
    owners: Mapping[str, str]
    foreign_names: frozenset[str]

    @classmethod
    def of(
        cls,
        context: CodemodSelectorContext,
        source_path: str,
    ) -> _DissolvedModuleBindings:
        module = context.module_nodes_by_file_path[source_path]
        for index, statement in enumerate(module.body):
            if not stays_in_shell(statement, first=index == 0):
                raise NeedsInput(
                    f"{source_path!r} still declares {ast.unparse(statement).splitlines()[0]!r} "
                    f"at line {statement.lineno}; relocate its declarations first",
                    NeededInput.SOURCE_CHANGE,
                )
        owners: dict[str, str] = {}
        foreign: set[str] = set()
        for name, binding_module in cls._imported_names(context, source_path, module):
            owner = ImportedNameOwner.declaring_path(context, binding_module, name)
            if owner is None:
                foreign.add(name)
            else:
                owners[name] = owner
        return cls(source_path, owners, frozenset(foreign))

    def run_modules(self, context: CodemodSelectorContext) -> tuple[str, ...]:
        """The modules importing the dissolved module runs, in its order: each
        module its top-level imports name, and each submodule a `from` import
        names. A condition other than `TYPE_CHECKING` or a script guard would run
        some of them only sometimes, so it is refused."""

        module = context.module_nodes_by_file_path[self.source_path]
        guards = TypeCheckingGuardProjection.from_module(module).guards
        for statement in module.body:
            if isinstance(statement, ast.If) and statement not in guards and not is_script_guard(statement):
                raise ValueError(
                    f"{self.source_path!r} imports under the condition "
                    f"{ast.unparse(statement.test)!r} at line {statement.lineno}"
                )
        import_graph = context.module_import_graph
        source_file = import_graph.source_file_for_path(self.source_path)
        if source_file is None:
            raise ValueError(f"Source module identity is unavailable for {self.source_path!r}")
        known = import_graph.known_module_names
        run: list[str] = []
        for statement in ModuleImportScope.RUNTIME.import_statements(module):
            if isinstance(statement, ast.Import):
                run.extend(alias.name for alias in statement.names)
                continue
            if statement.module == "__future__":
                continue
            imported_module = source_file.module_path_identity.resolve_import_from_module(
                imported_module=statement.module, level=statement.level
            )
            if imported_module is None:
                raise ValueError(
                    f"{self.source_path!r} imports {ast.unparse(statement)!r}, "
                    "whose module does not resolve"
                )
            run.append(imported_module)
            run.extend(
                f"{imported_module}.{alias.name}"
                for alias in statement.names
                if f"{imported_module}.{alias.name}" in known
            )
        return tuple(dict.fromkeys(run))

    @staticmethod
    def _imported_names(
        context: CodemodSelectorContext,
        source_path: str,
        module: ast.Module,
    ) -> Iterator[tuple[str, str | None]]:
        identity = context.module_import_graph.source_file_for_path(
            source_path
        ).module_path_identity
        for scope in ModuleImportScope:
            for statement in scope.import_statements(module):
                if isinstance(statement, ast.Import):
                    for alias in statement.names:
                        yield ImportBoundNameProjection(statement).alias_bound_name(alias), None
                    continue
                if statement.module == "__future__":
                    continue
                imported_module = identity.resolve_import_from_module(
                    imported_module=statement.module,
                    level=statement.level,
                )
                for alias in statement.names:
                    if alias.name == "*":
                        raise ValueError(
                            f"{source_path!r} star-imports {imported_module!r}; "
                            "its rebound names cannot be listed"
                        )
                    if alias.asname not in (None, alias.name):
                        raise ValueError(
                            f"{source_path!r} rebinds {alias.name!r} as {alias.asname!r}; "
                            "its consumers cannot import that name from an owner"
                        )
                    yield alias.name, imported_module


@dataclass(frozen=True)
class _ScriptEntry:
    """A module's `if __name__ == "__main__":` block: what running the module as
    a script does. Dissolving the module moves it to the end of the successor,
    which every `-m` string naming the module now names; each name it reads must
    be one the successor declares."""

    statement: ast.If

    @classmethod
    def of(cls, module: ast.Module) -> tuple[_ScriptEntry, ...]:
        return tuple(
            cls(cast(ast.If, statement)) for statement in module.body if is_script_guard(statement)
        )

    def successor_edits(
        self,
        context: CodemodSelectorContext,
        source_path: str,
        successor_path: str | None,
    ) -> tuple[NominalSourceEdit, ...]:
        """The block at the end of the successor, and the imports it needs there.
        Each name it runs is the source's import of it, the same proved
        dependency a relocated declaration carries: one the successor declares or
        already imports needs nothing, one it binds to another object refuses,
        and every other one is imported into the successor from where it is
        declared. A name the source does not bind refuses."""

        where = f"{source_path!r}:{self.statement.lineno}"
        if successor_path is None:
            raise ValueError(
                f"{where} runs the module as a script; declare its successor_path as an existing module"
            )
        source_module = context.module_nodes_by_file_path[source_path]
        successor_module = context.module_nodes_by_file_path[successor_path]
        if _ScriptEntry.of(successor_module):
            raise ValueError(f"{successor_path!r} already runs as a script; {where} cannot join it")
        import_graph = context.module_import_graph
        source_table = ModuleSymbolTable(
            file_path=source_path,
            source=context.sources_by_file_path[source_path],
            module=source_module,
        )
        successor_table = ModuleSymbolTable(
            file_path=successor_path,
            source=context.sources_by_file_path[successor_path],
            module=successor_module,
        )
        imports: list[ModuleImportMutation] = []
        unbound: list[str] = []
        for name in sorted(self.runs(source_module)):
            resolved = source_table.import_binding_for_dependency(
                name, import_graph=import_graph, permits_guarded_import=False
            )
            if resolved is None:
                unbound.append(name)
                continue
            binding, identity = resolved
            if identity.is_destination_declaration(
                import_graph, destination_path=successor_path, bound_name=name
            ) or successor_table.satisfies_import_binding(
                name, identity, binding.request.scope, import_graph=import_graph
            ):
                continue
            if successor_table.conflicts_with_import_binding(name, identity, import_graph=import_graph):
                raise ValueError(
                    f"{where} runs {name!r}, which {successor_path!r} binds to another object"
                )
            imports.append(
                ModuleImportMutation.from_source(
                    file_path=successor_path,
                    import_source=identity.source_for(
                        import_graph,
                        importing_file_path=successor_path,
                        scope=binding.request.scope,
                        bound_name=name,
                    ),
                    rationale=f"The script entry moved from {source_path!r} runs {name!r}.",
                )
            )
        if unbound:
            raise ValueError(
                f"{where} runs {unbound!r} as a script, which the source "
                f"{source_path!r} does not bind"
            )
        successor_source = context.sources_by_file_path[successor_path]
        return (
            *imports,
            SourceInsertion(
                file_path=successor_path,
                insertion_line=len(successor_source.splitlines()) + 1,
                inserted_lines=SourceTargetEditor.source_lines(
                    "\n\n"
                    + ast.get_source_segment(context.sources_by_file_path[source_path], self.statement)
                    + "\n"
                ),
                rationale=f"Running {source_path!r} as a script now runs {successor_path!r}.",
            ),
        )

    def runs(self, module: ast.Module) -> frozenset[str]:
        """The names the block reads from the module: its loads, less the names it
        binds itself and the builtins the module does not shadow."""

        loads = {
            node.id
            for node in ast.walk(self.statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.statement.body)
        module_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(module.body)
        builtin = frozenset(dir(builtins)) - module_bound
        return frozenset(loads - bound - builtin - {"__name__"})


class _GluedModuleName:
    """`f"...pkg.{name}"`: a dotted constant prefix with one name formatted onto it."""

    _PREFIX = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\.)$")

    @classmethod
    def sites(cls, index: ModuleNodeIndex) -> Iterator[tuple[ast.JoinedStr, str, str]]:
        for node in index.parents:
            match node:
                case ast.JoinedStr(values=values):
                    pass
                case _:
                    continue
            for before, part, after in zip(values, values[1:], (*values[2:], None)):
                match before, part, after:
                    case (
                        ast.Constant(value=str(text)),
                        ast.FormattedValue(value=ast.Name(id=name), format_spec=None),
                        None | ast.Constant(value=str()),
                    ) if (found := cls._PREFIX.search(text)) and not (
                        after is not None and re.match(r"[\w.]", after.value)
                    ):
                        yield node, found.group(1), name

    @classmethod
    def bound_literals(
        cls, index: ModuleNodeIndex, node: ast.AST, name: str
    ) -> tuple[ast.Constant, ...] | None:
        """The string literals `name` takes where `node` reads it, or None when
        the nearest binding is not a parametrize value or a literal iterable."""

        while (node := index.parents.get(node)) is not None:
            binding = _NameBinding.decoded(node)
            if binding.binds(name):
                return binding.literals(name)
        return None


class _NameBinding(ForeignAdapter):
    """An enclosing node, asked whether it binds a name and to which literals."""

    __registry_key__ = "adapts"

    @classmethod
    def decoded(cls, node: object) -> _NameBinding:
        """Total: `_NoBinding` adapts `object`."""

        return cast(_NameBinding, super().decoded(node))

    def binds(self, name: str) -> bool:
        return False

    def literals(self, name: str) -> tuple[ast.Constant, ...] | None:
        return None


class _NoBinding(_NameBinding):
    adapts = object


class _ForBinding(_NameBinding):
    """`for name in (...)`."""

    adapts = ast.For

    def binds(self, name: str) -> bool:
        return ExpressionReference.decoded(self.node.target).identifier == name

    def literals(self, name: str) -> tuple[ast.Constant, ...] | None:
        return _LiteralSequence.decoded(self.node.iter).literals


class _ComprehensionBinding(_NameBinding):
    """`[... for name in (...)]`: the generator that binds the name."""

    adapts = ast.ListComp

    def _generator(self, name: str) -> ast.comprehension | None:
        return next(
            (
                generator
                for generator in self.node.generators
                if ExpressionReference.decoded(generator.target).identifier == name
            ),
            None,
        )

    def binds(self, name: str) -> bool:
        return self._generator(name) is not None

    def literals(self, name: str) -> tuple[ast.Constant, ...] | None:
        generator = self._generator(name)
        return None if generator is None else _LiteralSequence.decoded(generator.iter).literals


class _SetComprehensionBinding(_ComprehensionBinding):
    adapts = ast.SetComp


class _GeneratorBinding(_ComprehensionBinding):
    adapts = ast.GeneratorExp


class _DictComprehensionBinding(_ComprehensionBinding):
    adapts = ast.DictComp


class _LambdaBinding(_NameBinding):
    """A lambda parameter: bound to whatever a caller passes, never traced."""

    adapts = ast.Lambda

    def binds(self, name: str) -> bool:
        return name in {argument.arg for argument in self.node.args.args}


class _FunctionBinding(_LambdaBinding):
    """A function parameter: traced through a `pytest.mark.parametrize` decorator."""

    adapts = ast.FunctionDef

    def literals(self, name: str) -> tuple[ast.Constant, ...] | None:
        return next(
            (
                literals
                for decorator in self.node.decorator_list
                for literals in (_parametrized(decorator, name),)
                if literals is not None
            ),
            None,
        )


class _AsyncFunctionBinding(_FunctionBinding):
    adapts = ast.AsyncFunctionDef


def _parametrized(decorator: ast.expr, name: str) -> tuple[ast.Constant, ...] | None:
    match decorator:
        case ast.Call(
            func=ast.Attribute(attr="parametrize"),
            args=[ast.Constant(value=str(argnames)), rows_node, *_],
        ):
            names = [part.strip() for part in argnames.split(",")]
        case _:
            return None
    rows = _LiteralSequence.decoded(rows_node).elements
    if name not in names or rows is None:
        return None
    column = names.index(name)
    cells = tuple(_ParametrizeRow.decoded(row).cells(len(names)) for row in rows)
    if any(len(row_cells) <= column for row_cells in cells):
        return None
    return _LiteralSequence(ast.Tuple(elts=[row_cells[column] for row_cells in cells])).literals


class _ParametrizeRow(ForeignAdapter):
    """One row of a parametrize table, read as its cells."""

    __registry_key__ = "adapts"

    @classmethod
    def decoded(cls, node: object) -> _ParametrizeRow:
        """Total: `_ScalarRow` adapts `object`."""

        return cast(_ParametrizeRow, super().decoded(node))

    def cells(self, width: int) -> tuple[ast.expr, ...]:
        return (self.node,)


class _ScalarRow(_ParametrizeRow):
    adapts = object


class _ParamRow(_ParametrizeRow):
    """`pytest.param(a, b, id=...)`."""

    adapts = ast.Call

    def cells(self, width: int) -> tuple[ast.expr, ...]:
        return tuple(self.node.args)


class _TupleRow(_ParametrizeRow):
    """`(a, b)` for two argnames; a single argname takes the tuple itself."""

    adapts = ast.Tuple

    def cells(self, width: int) -> tuple[ast.expr, ...]:
        return tuple(self.node.elts) if width > 1 else (self.node,)


class _ListRow(_TupleRow):
    adapts = ast.List


class _LiteralSequence(ForeignAdapter):
    """An expression read as a literal sequence of strings."""

    __registry_key__ = "adapts"

    @classmethod
    def decoded(cls, node: object) -> _LiteralSequence:
        """Total: `_OpaqueSequence` adapts `object`."""

        return cast(_LiteralSequence, super().decoded(node))

    @property
    def elements(self) -> tuple[ast.expr, ...] | None:
        return tuple(self.node.elts)

    @property
    def literals(self) -> tuple[ast.Constant, ...] | None:
        """Every element when all are string constants, else None."""

        elements = self.elements
        if elements is None:
            return None
        literals: list[ast.Constant] = []
        for node in elements:
            match node:
                case ast.Constant(value=str()):
                    literals.append(node)
                case _:
                    return None
        return tuple(literals)


class _TupleSequence(_LiteralSequence):
    adapts = ast.Tuple


class _ListSequence(_LiteralSequence):
    adapts = ast.List


class _SetSequence(_LiteralSequence):
    adapts = ast.Set


class _OpaqueSequence(_LiteralSequence):
    adapts = object

    @property
    def elements(self) -> tuple[ast.expr, ...] | None:
        return None


class _ProjectManifests:
    """The `pyproject.toml` governing each indexed source: the nearest one in
    the source's directory or above it."""

    file_name: ClassVar[str] = "pyproject.toml"

    @classmethod
    def governing(cls, file_paths: Iterable[str]) -> tuple[Path, ...]:
        manifests: set[Path] = set()
        for directory in {Path(file_path).parent for file_path in file_paths}:
            for candidate in (directory, *directory.parents):
                manifest = candidate / cls.file_name
                if manifest.is_file():
                    manifests.add(manifest)
                    break
        return tuple(sorted(manifests))


@dataclass(frozen=True)
class DataFilePathLiterals(ParsedModuleFact):
    """The string constants of one module that spell a data file's path, such as
    `"stack/native/repository-inputs.json"`. A fact of the parse, read from its
    `ModuleNodeIndex`, so an unchanged module is read once per plan."""

    literal: ClassVar[re.Pattern[str]] = re.compile(
        r"(?:[\w.-]+/)+[\w.-]+\.(?:json|toml|ya?ml|cfg|ini|txt)"
    )
    paths: frozenset[str]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> DataFilePathLiterals:
        if not cls.literal.search(parsed_module.source):
            return cls(frozenset())
        return cls(
            frozenset(
                node.value
                for node in parsed_module.fact(ModuleNodeIndex).string_constants
                if isinstance(node.value, str) and cls.literal.fullmatch(node.value)
            )
        )


class _CodeReadDataFiles:
    """Data files the indexed code reads by a literal path under its project root,
    such as `root / "stack/native/repository-inputs.json"`. The program consumes
    them, so a project path spelled inside one is a declaration that must stay
    true; prose and records no code reads keep what they said. Each file is read
    as the plan's state has it, so a later stage's carry edits an earlier stage's
    rewrite, not the file on disk."""

    @classmethod
    def path_edits(
        cls,
        context: CodemodSelectorContext,
        operation: RefactorRecipeOperation,
        moves: tuple[tuple[str, str], ...],
    ) -> tuple[TextFileEdit, ...]:
        snapshot = context.execution_snapshot()
        literals = frozenset().union(
            *(module.fact(DataFilePathLiterals).paths for module in snapshot.parsed_modules)
        )
        edits: list[TextFileEdit] = []
        for manifest in _ProjectManifests.governing(snapshot.sources_by_file_path):
            root = manifest.parent
            renames = tuple(
                (Path(source).relative_to(root).as_posix(), Path(destination).relative_to(root).as_posix())
                for source, destination in moves
                if Path(source).is_relative_to(root) and Path(destination).is_relative_to(root)
            )
            for data in sorted({root / literal for literal in literals}):
                for file_path, text in snapshot.text_file(data).sources(data.as_posix()).items():
                    replacements = tuple(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=match.start(), end_offset=match.end(), replacement_source=new
                        )
                        for old, new in renames
                        for match in re.finditer(rf"(?<![\w./-]){re.escape(old)}(?![\w./-])", text)
                    )
                    if replacements:
                        edits.append(
                            TextFileEdit(
                                operation_type=type(operation),
                                file_path=file_path,
                                source=text,
                                replacements=replacements,
                                rationale=operation.rationale_text(
                                    f"{file_path!r} names a carried file by its project path."
                                ),
                            )
                        )
        return tuple(edits)


class _ProjectScripts:
    """The executable scripts a governing project ships: files under the
    manifest's directory with a shebang and the execute bit, outside hidden,
    virtual-environment and dependency directories. A script that runs a module
    by path or by `-m` names it in its text."""

    skipped_directories: ClassVar[frozenset[str]] = frozenset(
        ("node_modules", "__pycache__", "venv")
    )

    @classmethod
    def governing(cls, manifests: Iterable[Path]) -> tuple[Path, ...]:
        scripts: set[Path] = set()
        for manifest in manifests:
            for directory, subdirectories, files in os.walk(manifest.parent):
                subdirectories[:] = [
                    name
                    for name in subdirectories
                    if not name.startswith(".") and name not in cls.skipped_directories
                ]
                for name in files:
                    path = Path(directory) / name
                    if path.suffix != ".py" and os.access(path, os.X_OK) and cls._has_shebang(path):
                        scripts.add(path)
        return tuple(sorted(scripts))

    @staticmethod
    def _has_shebang(path: Path) -> bool:
        with path.open("rb") as script:
            return script.read(2) == b"#!"


class _ScriptCode:
    """Offsets of a script's code: everything but its comments. A `#` starts a
    comment at the start of a line or after whitespace, outside quotes; the
    shebang is one."""

    @staticmethod
    def spans(source: str) -> Iterator[tuple[int, int]]:
        start = index = 0
        quote = ""
        previous = "\n"
        while index < len(source):
            character = source[index]
            if quote:
                if character == "\\" and quote == '"':
                    index += 1
                elif character == quote:
                    quote = ""
            elif character in "\"'":
                quote = character
            elif character == "#" and previous.isspace():
                yield start, index
                newline = source.find("\n", index)
                index = start = len(source) if newline < 0 else newline
                previous = "\n"
                continue
            previous = character
            index += 1
        yield start, len(source)


class _TomlStrings:
    """Offsets of every string's text in a TOML document: basic and literal,
    single- and multi-line, skipping comments."""

    @staticmethod
    def content_spans(source: str) -> Iterator[tuple[int, int]]:
        index = 0
        while index < len(source):
            character = source[index]
            if character == "#":
                newline = source.find("\n", index)
                index = len(source) if newline < 0 else newline
            elif source.startswith(('"""', "'''"), index):
                delimiter = source[index : index + 3]
                end = _TomlStrings._closing(source, index + 3, delimiter)
                yield index + 3, end
                index = end + 3
            elif character in "\"'":
                end = _TomlStrings._closing(source, index + 1, character)
                yield index + 1, end
                index = end + 1
            else:
                index += 1

    @classmethod
    def entry_point_group_spans(cls, source: str) -> Iterator[tuple[int, int]]:
        """Quoted PEP 621 group keys in table headers, never values or prose."""
        for start, end in cls.content_spans(source):
            line_start = source.rfind("\n", 0, start) + 1
            line_end = source.find("\n", end)
            line_end = len(source) if line_end < 0 else line_end
            prefix = source[line_start : start - 1].strip()
            suffix = source[end + 1 : line_end].partition("#")[0].strip()
            if re.fullmatch(r"\[\s*project\s*\.\s*entry-points\s*\.\s*", prefix) and suffix == "]":
                yield start, end

    @staticmethod
    def _closing(source: str, start: int, delimiter: str) -> int:
        index = start
        while not source.startswith(delimiter, index):
            if index >= len(source):
                raise ValueError(f"Unterminated TOML string at offset {start}")
            index += 2 if delimiter[0] == '"' and source[index] == "\\" else 1
        return index


@dataclass(frozen=True)
class _ModuleIdentityStrings:
    """Every mention of the dissolved module inside a string (docstrings and
    f-string parts included), in Python sources and in the `pyproject.toml`
    governing them: its dotted name, `<module>.<Name>` (a patch target),
    `<module>:<Name>` (an entry point), or its path. Each mention is rewritten
    in place to the name's owner or to the successor; a mention in the claim
    (first positional argument) of a call named in `retained_calls` (absence
    evidence such as PathsAbsent) stays."""

    source_path: str
    source_module_name: str
    owners: Mapping[str, str]
    successor_path: str | None
    retained_calls: frozenset[str] = frozenset()

    @property
    def module_pattern(self) -> re.Pattern[str]:
        return re.compile(
            rf"(?<![\w.]){re.escape(self.source_module_name)}(?:([.:])(\w+))?(?!\w)"
        )

    @property
    def path_pattern(self) -> re.Pattern[str]:
        file_name = self.source_path.rsplit("/", 1)[-1]
        return re.compile(rf"(?<![\w./-])((?:[\w.-]+/)+{re.escape(file_name)})(?!\w)")

    def string_replacements(
        self,
        context: CodemodSelectorContext,
        where: str,
        segment: str,
        start: int,
        routed: Iterable[tuple[int, int]] = (),
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """Replacements for every mention of the module in one string's text,
        which starts at offset `start` of its file."""

        routed = tuple(routed)
        replacements: list[SourceTextSpanReplacement] = []
        for match in self.module_pattern.finditer(segment):
            if any(low <= match.start() < high for low, high in routed):
                continue
            replacement_source = self._module_replacement(context, where, match)
            if replacement_source == match.group(0):
                continue
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start + match.start(),
                    end_offset=start + match.end(),
                    replacement_source=replacement_source,
                )
            )
        for match in self.path_pattern.finditer(segment):
            for path in self._source_path_suffixes(match.group(1))[:1]:
                replacements.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start + match.end(1) - len(path),
                        end_offset=start + match.end(1),
                        replacement_source=self._path_replacement(where, path),
                    )
                )
        return tuple(replacements)

    def _source_path_suffixes(self, spelled: str) -> tuple[str, ...]:
        """The tails of a spelled path, longest first, that name the dissolved
        module's file: `$root/src/pkg/worker.py` names `src/pkg/worker.py`. A
        tail keeps at least one directory, so a bare file name names nothing."""

        parts = spelled.split("/")
        tails = ("/".join(parts[index:]) for index in range(len(parts) - 1))
        return tuple(
            tail
            for tail in tails
            if self.source_path == tail or self.source_path.endswith(f"/{tail}")
        )

    def project_manifests(self, context: CodemodSelectorContext) -> tuple[Path, ...]:
        return _ProjectManifests.governing(context.execution_snapshot().sources_by_file_path)

    def manifest_string_spans(self, source: str) -> Iterable[tuple[int, int]]:
        return _TomlStrings.content_spans(source)

    def manifest_edits(
        self,
        context: CodemodSelectorContext,
        operation: RefactorRecipeOperation,
    ) -> tuple[TextFileEdit, ...]:
        """Every string in a governing `pyproject.toml` naming the module: a
        `[project.scripts]` or `[project.entry-points]` value, a tool's module
        or path setting."""

        edits: list[TextFileEdit] = []
        for manifest in self.project_manifests(context):
            source = context.execution_snapshot().text_file(manifest).required_text(manifest)
            replacements = tuple(
                replacement
                for start, end in self.manifest_string_spans(source)
                for replacement in self.string_replacements(
                    context,
                    f"{manifest.as_posix()!r}:{source.count(chr(10), 0, start) + 1}",
                    source[start:end],
                    start,
                )
            )
            if not replacements:
                continue
            edit = TextFileEdit(
                operation_type=type(operation),
                file_path=manifest.as_posix(),
                source=source,
                replacements=replacements,
                rationale=f"Entry points and settings naming {self.source_module_name!r} follow it.",
            )
            tomllib.loads(edit.rewritten)
            edits.append(edit)
        return tuple(edits)

    def script_edits(
        self,
        context: CodemodSelectorContext,
        operation: RefactorRecipeOperation,
    ) -> tuple[TextFileEdit, ...]:
        """Every mention of the module in the code of an executable script the
        governing projects ship: `python -m module`, or its path after
        `$repo_root/`. Comments are prose and stay as written."""

        manifests = self.project_manifests(context)
        edits: list[TextFileEdit] = []
        for script in _ProjectScripts.governing(manifests):
            source = context.execution_snapshot().text_file(script).required_text(script)
            replacements = tuple(
                replacement
                for start, end in _ScriptCode.spans(source)
                for replacement in self.string_replacements(
                    context,
                    f"{script.as_posix()!r}:{source.count(chr(10), 0, start) + 1}",
                    source[start:end],
                    start,
                )
            )
            if replacements:
                edits.append(
                    TextFileEdit(
                        operation_type=type(operation),
                        file_path=script.as_posix(),
                        source=source,
                        replacements=replacements,
                        rationale=f"Scripts running {self.source_module_name!r} follow it.",
                    )
                )
        return tuple(edits)

    def _source_filter(self) -> Callable[[str], bool]:
        """Fast prefilter: skip files that cannot mention this module, its file
        path, or a glued f-string prefix of it."""
        module_name = self.source_module_name
        file_suffix = "/" + self.source_path.rsplit("/", 1)[-1]
        head = module_name.partition(".")[0]
        glued_hint = re.compile(
            rf"(?<![\w.]){re.escape(head)}\.(?:[A-Za-z_]\w*\.)*(?:\s*['\"]+[\s\\()]*[fFrRuU]*['\"]+)*\s*\{{"
        )
        return (
            lambda source: module_name in source
            or file_suffix in source
            or glued_hint.search(source) is not None
        )

    def _string_value_filter(self) -> Callable[[str], bool]:
        """Fast check on a parsed string constant's value before tokenizing the file."""
        module_name = self.source_module_name
        file_suffix = "/" + self.source_path.rsplit("/", 1)[-1]
        return lambda value: module_name in value or file_suffix in value

    def edits(self, context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        embedded = _EmbeddedImportFrom(self.source_module_name)
        may_mention = self._source_filter()
        may_mention_value = self._string_value_filter()
        edits: list[NominalSourceEdit] = []
        for source_file, parsed in FilesReachingModule(context, self.source_module_name):
            file_path = source_file.file_path
            if file_path == self.source_path:
                continue
            source = parsed.source
            if not may_mention(source):
                continue
            matching_strings, node_index = self._matching_string_constants(
                parsed, may_mention_value
            )
            geometry: SourceTextGeometry | None = None
            replacements: list[SourceTextSpanReplacement] = []
            if matching_strings:
                geometry = SourceTextGeometry(source)
                retained = (
                    self._retained_nodes(node_index or parsed.fact(ModuleNodeIndex))
                    if self.retained_calls
                    else frozenset()
                )
                for node in matching_strings:
                    if id(node) in retained:
                        continue
                    offsets = geometry.node_offsets(node)
                    if offsets is None:
                        continue
                    start, end = offsets
                    segment = source[start:end]
                    routed: list[tuple[int, int]] = []
                    for match in embedded.matches(segment):
                        if self._routes_embedded_import(
                            f"{file_path!r}:{node.lineno}", embedded.names(match)
                        ):
                            routed.append(match.span())
                    replacements.extend(
                        self.string_replacements(
                            context, f"{file_path!r}:{node.lineno}", segment, start, routed
                        )
                    )
            if node_index is not None:
                glued = self._glued_replacements(
                    context, file_path, node_index, geometry, source
                )
                replacements.extend(glued)
            if replacements:
                if geometry is None:
                    geometry = SourceTextGeometry(source)
                edits.append(geometry.nominal_edit(file_path=file_path, replacements=tuple(replacements)))
        return tuple(edits)

    def _matching_string_constants(
        self,
        parsed: ParsedModule,
        may_mention_value: Callable[[str], bool],
    ) -> tuple[tuple[ast.Constant, ...], ModuleNodeIndex | None]:
        node_index = parsed.fact(ModuleNodeIndex)
        return (
            tuple(
                node for node in node_index.string_constants if may_mention_value(node.value)
            ),
            node_index,
        )

    def _routes_embedded_import(self, where: str, names: list[str]) -> bool:
        """Whether a `from <module> import ...` inside a string is left to the
        embedded-import rewrite: every name it imports must have an owner."""

        unowned = [name for name in names if name not in self.owners]
        if unowned:
            raise ValueError(
                f"{where} imports {unowned!r} from the dissolved module "
                f"{self.source_module_name!r} inside a string; it does not bind them"
            )
        return True

    def _glued_replacements(
        self,
        context: CodemodSelectorContext,
        file_path: str,
        index: ModuleNodeIndex,
        geometry: SourceTextGeometry | None,
        source: str,
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """A module name glued together in an f-string, `f"import pkg.{module}"`,
        names the dissolved module through every literal bound to `module`: a
        `pytest.mark.parametrize` value or a `for` loop's literal iterable. Each
        literal spelling the module's remainder after the constant prefix follows
        the successor. A glue whose name NRA cannot trace, in a file that spells
        that remainder, refuses instead of leaving the string behind."""

        replacements: list[SourceTextSpanReplacement] = []
        for joined, prefix, name in _GluedModuleName.sites(index):
            if not self.source_module_name.startswith(prefix):
                continue
            remainder = self.source_module_name[len(prefix):]
            literals = _GluedModuleName.bound_literals(index, joined, name)
            if literals is None:
                if any(node.value == remainder for node in index.string_constants):
                    raise ValueError(
                        f"{file_path!r}:{joined.lineno} glues {prefix!r} onto {name!r}, "
                        f"which NRA cannot trace, and the file spells {remainder!r}; "
                        "bind the name from a parametrize or a literal for loop"
                    )
                continue
            for literal in literals:
                if literal.value != remainder:
                    continue
                if self.successor_path is None:
                    raise ValueError(
                        f"{file_path!r}:{literal.lineno} glues the dissolved module "
                        f"{self.source_module_name!r} together; declare its successor_path as an existing module"
                    )
                successor = context.module_import_graph.module_name_for_file_path(
                    self.successor_path
                )
                if not successor.startswith(prefix):
                    raise ValueError(
                        f"{file_path!r}:{literal.lineno} glues {prefix!r} onto "
                        f"{remainder!r}; the successor {successor!r} is not under it"
                    )
                if geometry is None:
                    geometry = SourceTextGeometry(source)
                start, end = geometry.required_node_offsets(literal)
                quote = geometry.source[start]
                replacements.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start,
                        end_offset=end,
                        replacement_source=f"{quote}{successor[len(prefix):]}{quote}",
                    )
                )
        return tuple(replacements)

    def _retained_nodes(self, index: ModuleNodeIndex) -> frozenset[int]:
        if not self.retained_calls:
            return frozenset()
        return frozenset(
            id(inner)
            for node in index.calls
            if (
                node.func.id if isinstance(node.func, ast.Name)
                else node.func.attr if isinstance(node.func, ast.Attribute)
                else None
            ) in self.retained_calls
            for argument in node.args[:1]
            for inner in ast.walk(argument)
        )

    def _module_replacement(
        self,
        context: CodemodSelectorContext,
        where: str,
        match: re.Match[str],
    ) -> str:
        import_graph = context.module_import_graph
        separator, name = match.group(1), match.group(2)
        if name is not None and name in self.owners:
            owner = import_graph.module_name_for_file_path(self.owners[name])
            return f"{owner}{separator}{name}"
        if name is not None:
            raise ValueError(
                f"{where} names {match.group(0)!r}, which the "
                "dissolved module does not bind"
            )
        if self.successor_path is None:
            raise ValueError(
                f"{where} names the dissolved module "
                f"{match.group(0)!r}; declare its successor_path as an existing module or retain the call"
            )
        return import_graph.module_name_for_file_path(self.successor_path)

    def _path_replacement(self, where: str, path: str) -> str:
        if self.successor_path is None:
            raise ValueError(
                f"{where} names the dissolved module's path "
                f"{path!r}; declare its successor_path as an existing module or retain the call"
            )
        root = self.source_path[: len(self.source_path) - len(path)]
        if not self.successor_path.startswith(root):
            raise ValueError(
                f"{where} names {path!r} relative to a root "
                f"{self.successor_path!r} does not share"
            )
        return self.successor_path[len(root):]


@dataclass(frozen=True)
class DissolvedModuleReport(DataclassJsonReport):
    """Where a dissolved module's names went."""

    deleted_path: str
    owner_paths_by_name: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _RelocatedNameStrings(_ModuleIdentityStrings):
    """A relocation's mentions of its source, which stays: only
    `<module>.<Name>` and `<module>:<Name>` of a name that left follow it to its
    owner. The module's own name, its path and the names it still declares
    name what is still there."""

    def _module_replacement(
        self,
        context: CodemodSelectorContext,
        where: str,
        match: re.Match[str],
    ) -> str:
        if match.group(2) not in self.owners:
            return match.group(0)
        return super()._module_replacement(context, where, match)

    def _source_path_suffixes(self, spelled: str) -> tuple[str, ...]:
        """The source file stays where it is, so no path to it changes."""

        del spelled
        return ()

    def _routes_embedded_import(self, where: str, names: list[str]) -> bool:
        """An embedded import of a name that left is the consumer rewrite's to
        retarget, so its span is left to it; one of names that stay still reads
        true and stays as written."""

        del where
        return any(name in self.owners for name in names)

    def _source_filter(self) -> Callable[[str], bool]:
        """Relocations leave paths and glued module names untouched, so only
        files spelling the source module name and at least one moved name can match."""

        module_name = self.source_module_name
        moved_names = tuple(self.owners)
        if not moved_names:
            return lambda _source: False
        return lambda source: module_name in source and any(
            name in source for name in moved_names
        )

    def _string_value_filter(self) -> Callable[[str], bool]:
        module_name = self.source_module_name
        moved_names = tuple(self.owners)
        if not moved_names:
            return lambda _value: False
        return lambda value: module_name in value and any(
            name in value for name in moved_names
        )

    def _matching_string_constants(
        self,
        parsed: ParsedModule,
        may_mention_value: Callable[[str], bool],
    ) -> tuple[tuple[ast.Constant, ...], ModuleNodeIndex | None]:
        """Relocations ignore glued f-strings, so scan string constants directly
        without building a full ``ModuleNodeIndex`` + ``ModuleSyntaxIndex``."""
        cached_index = parsed._facts.get(ModuleNodeIndex)
        if isinstance(cached_index, ModuleNodeIndex):
            return (
                tuple(
                    node
                    for node in cached_index.string_constants
                    if may_mention_value(node.value)
                ),
                None,
            )
        if "syntax_index" in parsed.__dict__:
            syntax_index = parsed.syntax_index
            nodes = syntax_index.depth_first_nodes
            return (
                tuple(
                    node
                    for idx in syntax_index.node_indices_by_type.get(ast.Constant, ())
                    if isinstance((node := nodes[idx]), ast.Constant)
                    and isinstance(node.value, str)
                    and may_mention_value(node.value)
                ),
                None,
            )
        matched: list[ast.Constant] = []
        const_type = ast.Constant
        str_type = str
        for node in ast.walk(parsed.module):
            if (
                type(node) is const_type
                and type(node.value) is str_type
                and may_mention_value(node.value)
            ):
                matched.append(node)
        return tuple(matched), None

    def _glued_replacements(
        self,
        context: CodemodSelectorContext,
        file_path: str,
        index: ModuleNodeIndex,
        geometry: SourceTextGeometry | None,
        source: str,
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """A glued module name still names the module, which stays."""

        del context, file_path, index, geometry, source
        return ()


@dataclass(frozen=True, kw_only=True)
class DissolveModuleOperation(RetainedCallOperation):
    """Delete a module that declares nothing: every name it still binds is
    imported by its consumers from the module that declares it (through
    `ModuleNameRedirect`), every binding of the module object that only read
    those names is removed, and every string naming the module follows it.

    `successor_path` names the module a string naming the dissolved module now
    means; without one such a string is refused. A bare import taken only to run
    the module runs the modules it imported instead. A consumer that binds the
    module otherwise for its import side effect, or imports a name the module took
    from outside the index, is refused: it has no owner to follow."""

    successor_path: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    peer_paths: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )
    """The other modules the same stage dissolves. Each is deleted by its own
    dissolve, which sends its consumers to the modules that declare what they
    import, so this one leaves them alone: an edit to a file the stage deletes
    is a conflict, never a rewrite."""

    def text_file_changes(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[TextFileEdit, ...]:
        strings = self._identity_strings(context)
        return (*strings.manifest_edits(context, self), *strings.script_edits(context, self))

    def source_file_deletions(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileDeletion, ...]:
        source_path = self.required_source_path(context, self.operation_key())
        return (
            SourceFileDeletion(
                operation_type=type(self),
                file_path=source_path,
                rationale=self.rationale_text(f"Dissolve {source_path!r}."),
            ),
        )

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.source_edits(context)
            source_path = self.required_source_path(context, self.operation_key())
            bindings = _DissolvedModuleBindings.of(context, source_path)
        except CodemodOperationPreflightError as error:
            return (error.report,)
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=CodemodPreflightStatus.PASSED,
                message="Every consumer of the dissolved module follows its owners",
                detail=DissolvedModuleReport(
                    deleted_path=source_path,
                    owner_paths_by_name=tuple(sorted(bindings.owners.items())),
                ),
            ),
        )

    def _identity_strings(self, context: CodemodSelectorContext) -> _ModuleIdentityStrings:
        source_path = self.required_source_path(context, self.operation_key())
        source_module_name = context.module_import_graph.module_name_for_file_path(source_path)
        if source_module_name is None:
            raise ValueError(f"Source module identity is unavailable for {source_path!r}")
        return _ModuleIdentityStrings(
            source_path,
            source_module_name,
            _DissolvedModuleBindings.of(context, source_path).owners,
            (
                None
                if self.successor_path is None
                else SourcePathResolutionAuthority.from_source_index(
                    self.successor_path,
                    context.source_index,
                ).optional_path()
            ),
            frozenset(self.retained_calls),
        )

    def source_edits_from_snapshot(
        self,
        context: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        strings = self._identity_strings(context)
        bindings = _DissolvedModuleBindings.of(context, strings.source_path)
        excluded = frozenset({strings.source_path, *self.peer_paths})
        self._require_followable_consumers(context, excluded, strings.source_module_name, bindings)
        return (
            *self._module_binding_edits(
                context, excluded, strings.source_module_name, bindings.run_modules(context)
            ),
            *ModuleNameRedirect(strings.source_path, bindings.owners).consumer_edits(
                context,
                excluded_paths=excluded,
            ),
            *strings.edits(context),
            *(
                edit
                for entry in _ScriptEntry.of(context.module_nodes_by_file_path[strings.source_path])
                for edit in entry.successor_edits(context, strings.source_path, strings.successor_path)
            ),
        )

    @staticmethod
    def _require_followable_consumers(
        context: CodemodSelectorContext,
        excluded_paths: frozenset[str],
        source_module_name: str,
        bindings: _DissolvedModuleBindings,
    ) -> None:
        for source_file, parsed in FilesReachingModule(context, source_module_name):
            if source_file.file_path in excluded_paths:
                continue
            identity = source_file.module_path_identity
            for node in parsed.fact(ModuleImportStatements).import_froms:
                if (
                    identity.resolve_import_from_module(
                        imported_module=node.module,
                        level=node.level,
                    )
                    != source_module_name
                ):
                    continue
                unowned = tuple(
                    alias.name
                    for alias in node.names
                    if alias.name == "*" and bindings.foreign_names
                    or alias.name != "*" and alias.name not in bindings.owners
                )
                if unowned:
                    raise ValueError(
                        f"{source_file.file_path!r}:{node.lineno} imports {unowned!r} "
                        f"from {source_module_name!r}, which declares none of them"
                    )

    @staticmethod
    def _module_binding_edits(
        context: CodemodSelectorContext,
        excluded_paths: frozenset[str],
        source_module_name: str,
        run_modules: tuple[str, ...],
    ) -> tuple[NominalSourceEdit, ...]:
        """Each bare `import pkg.source` taken only to run the module imports, in
        its place, the modules the dissolved module still runs (`run_modules`),
        when each binds the same package head; a relocation already added the
        modules its declarations went to. Refuse the bindings of the dissolved
        module that neither this nor its redirect can remove: a bare import whose
        dotted path is read, or whose run modules bind another head; one of a
        submodule; another binding taken only for its import side effect; and one
        inside a function. `ModuleNameRedirect` removes every other binding
        (`from pkg import source`, `import pkg.source as alias`) once its reads are
        redirected."""

        package, _, leaf = source_module_name.rpartition(".")
        head = source_module_name.partition(".")[0]
        other_heads = tuple(module for module in run_modules if module.partition(".")[0] != head)
        edits: list[NominalSourceEdit] = []
        for source_file, parsed in FilesReachingModule(context, source_module_name):
            if source_file.file_path in excluded_paths:
                continue
            identity = source_file.module_path_identity
            scoped = {
                id(statement): scope
                for scope in ModuleImportScope
                for statement in scope.import_statements(parsed.module)
            }
            reads_path = _reads_dotted_path(parsed.module, source_module_name)
            for statement in parsed.fact(ModuleImportStatements).imports:
                if isinstance(statement, ast.Import):
                    for alias in statement.names:
                        if alias.name.startswith(f"{source_module_name}."):
                            raise ValueError(
                                f"{source_file.file_path!r}:{statement.lineno} imports "
                                f"a submodule of {source_module_name!r}"
                            )
                        if alias_names(alias) or alias.name != source_module_name:
                            continue
                        if reads_path:
                            raise ValueError(
                                f"{source_file.file_path!r}:{statement.lineno} imports "
                                f"{source_module_name!r} as a module path and reads through it"
                            )
                        if other_heads:
                            raise ValueError(
                                f"{source_file.file_path!r}:{statement.lineno} imports "
                                f"{source_module_name!r} to run it, which runs "
                                f"{other_heads!r}, outside {head!r}"
                            )
                    bound = tuple(
                        import_alias
                        for alias in statement.names
                        for import_alias in alias_names(alias)
                        if alias.name == source_module_name
                    )
                elif isinstance(statement, ast.ImportFrom) and (
                    identity.resolve_import_from_module(
                        imported_module=statement.module,
                        level=statement.level,
                    )
                    == package
                ):
                    bound = tuple(
                        ImportBoundNameProjection(statement).alias_bound_name(alias)
                        for alias in statement.names
                        if alias.name == leaf
                    )
                else:
                    continue
                for name in bound:
                    if name not in parsed.fact(ModuleNodeIndex).attribute_bases:
                        raise ValueError(
                            f"{source_file.file_path!r}:{statement.lineno} binds "
                            f"{source_module_name!r} for its import side effect"
                        )
                if not bound:
                    continue
                scope = scoped.get(id(statement))
                if scope is None:
                    raise ValueError(
                        f"{source_file.file_path!r}:{statement.lineno} binds "
                        f"{source_module_name!r} inside a function"
                    )
            run_only = _RunOnlyImports.of(parsed, source_file.file_path, source_module_name)
            if run_only.statements:
                edits.append(
                    run_only.edit(
                        context.sources_by_file_path[source_file.file_path],
                        source_module_name,
                        run_modules,
                    )
                )
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class RetargetModuleMentionsOperation(RetainedCallOperation):
    """Point every string mention of a module that no longer exists at its
    successor: the cleanup a dissolve does, for a module removed before the
    dissolve could see the mention (prose, embedded program text)."""

    retired_module_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    retired_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    successor_path: str = codemod_payload_field(SourcePathPayloadValueCodec())

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.required_reproof(lambda: self.source_edits_from_snapshot(context))
        except CodemodOperationPreflightError as error:
            return (error.report,)
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=CodemodPreflightStatus.PASSED,
                message="Every mention of the retired module names its successor",
                detail=DissolvedModuleReport(deleted_path=self.retired_path, owner_paths_by_name=()),
            ),
        )

    def source_edits_from_snapshot(
        self,
        context: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if self.retired_module_name in context.module_import_graph.known_module_names:
            raise ValueError(
                f"{self.retired_module_name!r} still exists; dissolve it instead"
            )
        successor_path = SourcePathResolutionAuthority.from_source_index(
            self.successor_path,
            context.source_index,
        ).required_path()
        return _ModuleIdentityStrings(
            self.retired_path,
            self.retired_module_name,
            {},
            successor_path,
            frozenset(self.retained_calls),
        ).edits(context)


_FROM_MODULE = re.compile(r"from\s+(\.*)([\w.]*)(?=\s+import\b)")


@dataclass(frozen=True)
class _MovedImports:
    """A moved block's from-imports, named absolutely at the destination and
    pointed at the new home of every module the same stage moves.

    Top-level imports the block needs are re-derived by the move's dependency
    report; an import inside the block's body (a function-local
    ``from .x import Y``, or one under ``if TYPE_CHECKING:``) moves with the text.
    A relative one is resolved against the source package, where it was written,
    and written with that module's absolute name: text NRA writes names its
    modules absolutely. One naming a module the batch moves names its new home,
    since every move of the batch derives from the stage's starting state.
    ``import a.b as name`` of a batch module names its new home; a bare
    ``import a.b`` is refused, since its readers spell the old dotted path
    (``DirectModuleImportBindingIdentity.follows_move``)."""

    source_identity: PythonModulePathIdentity
    moved_modules: Mapping[str, str]
    declaring_module: Callable[[str, str], str | None]
    """The module declaring a name another module imports (`ImportedNameOwner`): a
    name a moved peer only re-binds is read from there (`read_homes`)."""

    @classmethod
    def of(
        cls,
        context: CodemodSelectorContext,
        source_path: str,
        moved_modules: Mapping[str, str],
    ) -> _MovedImports:
        source_file = context.module_import_graph.source_file_for_path(source_path)
        if source_file is None:
            raise ValueError("A move resolves relative imports in its source module's package")
        return cls(
            source_file.module_path_identity,
            moved_modules,
            partial(ImportedNameOwner.declaring_module, context),
        )

    def applied(self, block: str) -> str:
        tree = ast.parse(block)
        geometry = SourceTextGeometry(block)
        replacements: list[tuple[int, int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name not in self.moved_modules:
                        continue
                    bound_name = alias.asname or alias.name.partition(".")[0]
                    moved = DirectModuleImportBindingIdentity(module_name=alias.name).moved(
                        self.moved_modules, bound_name
                    )
                    start, end = geometry.required_node_offsets(alias)
                    replacements.append((start, end, f"{moved.module_name} as {bound_name}"))
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            absolute = self.source_identity.resolve_import_from_module(
                imported_module=node.module,
                level=node.level,
            )
            if absolute is None:
                raise ValueError(f"Relative import at block line {node.lineno} leaves the package")
            peers = [
                alias for alias in node.names if f"{absolute}.{alias.name}" in self.moved_modules
            ]
            if peers:
                replacements.append(
                    (*geometry.required_node_offsets(node), self._peer_import(absolute, node))
                )
                continue
            homes = {
                alias.name: FromModuleImportBindingIdentity(
                    module_name=absolute, member_name=alias.name
                )
                .read_homes(self.moved_modules, self.declaring_module)
                .get(absolute, absolute)
                for alias in node.names
            }
            if len(set(homes.values())) > 1:
                replacements.append(
                    (*geometry.required_node_offsets(node), self._split_import(node, homes))
                )
                continue
            named = next(iter(homes.values()), self.moved_modules.get(absolute, absolute))
            if not node.level and named == node.module:
                continue
            start, _end = geometry.required_node_offsets(node)
            spelled = _FROM_MODULE.match(block, start)
            if spelled is None:
                raise ValueError(f"Cannot read the import at block line {node.lineno}")
            replacements.append((start, spelled.end(), f"from {named}"))
        for start, end, text in sorted(replacements, reverse=True):
            block = block[:start] + text + block[end:]
        return block

    @staticmethod
    def _split_import(node: ast.ImportFrom, homes: Mapping[str, str]) -> str:
        """One `from <home> import ...` per module its names now live in, in source
        order, at the statement's indentation."""

        by_home: dict[str, list[str]] = {}
        for alias in node.names:
            by_home.setdefault(homes[alias.name], []).append(
                next(
                    (
                        f"{alias.name} as {import_alias}"
                        for import_alias in alias_names(alias)
                    ),
                    alias.name,
                )
            )
        return f"\n{' ' * node.col_offset}".join(
            f"from {home} import {', '.join(names)}" for home, names in by_home.items()
        )

    def _peer_import(self, package: str, node: ast.ImportFrom) -> str:
        """`from pkg import a, b`, every name a module the stage moves into one new
        package: that package imports them, each still bound under its old name."""

        homes = [self.moved_modules.get(f"{package}.{alias.name}") for alias in node.names]
        parents = {home.rpartition(".")[0] for home in homes if home is not None}
        if None in homes or len(parents) != 1:
            raise ValueError(
                f"The block imports modules its stage moves beside other names, or into "
                f"several packages, at line {node.lineno}; split that import first"
            )
        names = ", ".join(
            leaf if leaf == (alias.asname or alias.name) else f"{leaf} as {alias.asname or alias.name}"
            for alias, home in zip(node.names, homes)
            for leaf in (home.rpartition(".")[2],)
        )
        return f"from {parents.pop()} import {names}"


class _StoreContextProbe(ShallowAstNodeProbe):
    """Detect whether an AST expression context node is ``ast.Store``."""

    def __init__(self) -> None:
        self._is_store = False

    def visit_Store(self, node: ast.Store) -> None:
        del node
        self._is_store = True

    @classmethod
    def matches(cls, ctx: ast.expr_context) -> bool:
        probe = cls()
        probe.visit(ctx)
        return probe._is_store


@dataclass(frozen=True)
class _MovedScopeBindings:
    """Local bindings owned directly by one enclosing function or class scope."""

    non_import_names: frozenset[str]
    local_import_identities: Mapping[str, tuple[ModuleImportBindingIdentity, ...]]

    def allows_module_binding(
        self,
        bound_name: str,
        identity: ModuleImportBindingIdentity,
    ) -> bool:
        if bound_name in self.non_import_names:
            return False
        return all(
            existing.means_same_object(identity)
            for existing in self.local_import_identities.get(bound_name, ())
        )


class _MovedScopeBindingCollector(ast.NodeVisitor):
    """Collect direct non-import bindings and local imports within one scope."""

    def __init__(
        self,
        root: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> None:
        self._root = root
        self._non_import_names: set[str] = set()
        self._local_import_identities: dict[str, list[ModuleImportBindingIdentity]] = {}

    @classmethod
    def collect(
        cls,
        root: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> _MovedScopeBindings:
        collector = cls(root)
        collector.visit(root)
        return _MovedScopeBindings(
            non_import_names=frozenset(collector._non_import_names),
            local_import_identities={
                name: tuple(identities)
                for name, identities in collector._local_import_identities.items()
            },
        )

    def _collect_function_root(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            self._non_import_names.add(arg.arg)
        for extra in (node.args.vararg, node.args.kwarg):
            if extra is not None:
                self._non_import_names.add(extra.arg)
        for statement in node.body:
            self.visit(statement)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node is self._root:
            self._collect_function_root(node)
        else:
            self._non_import_names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node is self._root:
            self._collect_function_root(node)
        else:
            self._non_import_names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node is self._root:
            for statement in node.body:
                self.visit(statement)
        else:
            self._non_import_names.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node

    def visit_Name(self, node: ast.Name) -> None:
        if _StoreContextProbe.matches(node.ctx):
            self._non_import_names.add(node.id)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._non_import_names.add(node.name)
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self._non_import_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._non_import_names.update(node.names)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name:
            self._non_import_names.add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        if node.name:
            self._non_import_names.add(node.name)
        self.generic_visit(node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest:
            self._non_import_names.add(node.rest)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound_name = alias.asname or alias.name.partition(".")[0]
            self._local_import_identities.setdefault(bound_name, []).append(
                DirectModuleImportBindingIdentity(module_name=alias.name)
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module_name = node.module
        if node.level != 0 or not module_name:
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            bound_name = alias.asname or alias.name
            self._local_import_identities.setdefault(bound_name, []).append(
                FromModuleImportBindingIdentity(
                    module_name=module_name,
                    member_name=alias.name,
                )
            )


class _RedundantLocalImportVisitor(ast.NodeVisitor):
    """Find local import statements inside moved declarations already bound at
    the destination module's runtime top level."""

    def __init__(
        self,
        pruner: _RedundantMovedLocalImports,
        lines: list[str],
    ) -> None:
        self._pruner = pruner
        self._lines = lines
        self._scope_stack: list[_MovedScopeBindings] = []
        self._try_depth = 0
        self._suite_sizes: dict[int, int] = {}
        self.edits: list[tuple[int, int, tuple[str, ...]]] = []

    def _visit_suite(self, statements: list[ast.stmt]) -> None:
        suite_size = len(statements)
        for statement in statements:
            self._suite_sizes[id(statement)] = suite_size
        for statement in statements:
            self.visit(statement)

    def _visit_scoped(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> None:
        self._scope_stack.append(_MovedScopeBindingCollector.collect(node))
        try:
            self._visit_suite(node.body)
        finally:
            self._scope_stack.pop()

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_suite(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scoped(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scoped(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scoped(node)

    def visit_If(self, node: ast.If) -> None:
        self._visit_suite(node.body)
        self._visit_suite(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self._visit_suite(node.body)
        self._visit_suite(node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_suite(node.body)
        self._visit_suite(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self._visit_suite(node.body)
        self._visit_suite(node.orelse)

    def visit_With(self, node: ast.With) -> None:
        self._visit_suite(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_suite(node.body)

    def visit_Try(self, node: ast.Try) -> None:
        self._try_depth += 1
        try:
            self._visit_suite(node.body)
            for handler in node.handlers:
                self._visit_suite(handler.body)
            self._visit_suite(node.orelse)
            self._visit_suite(node.finalbody)
        finally:
            self._try_depth -= 1

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._try_depth += 1
        try:
            self._visit_suite(node.body)
            for handler in node.handlers:
                self._visit_suite(handler.body)
            self._visit_suite(node.orelse)
            self._visit_suite(node.finalbody)
        finally:
            self._try_depth -= 1

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            self._visit_suite(case.body)

    def _is_standalone_statement_span(
        self, node: ast.Import | ast.ImportFrom
    ) -> bool:
        start_idx = node.lineno - 1
        end_idx = node.end_lineno or node.lineno
        if start_idx < 0 or end_idx > len(self._lines):
            return False
        if self._lines[start_idx][: node.col_offset].strip():
            return False
        end_col = node.end_col_offset
        if end_col is not None:
            trailing = self._lines[end_idx - 1][end_col:].split("#", 1)[0]
            if trailing.strip():
                return False
        return True

    def _alias_is_redundant(
        self,
        bound_name: str,
        identity: ModuleImportBindingIdentity,
    ) -> bool:
        return self._pruner.is_bound_at_destination_top_level(
            bound_name, identity
        ) and all(
            scope.allows_module_binding(bound_name, identity)
            for scope in self._scope_stack
        )

    @staticmethod
    def _format_alias(alias: ast.alias) -> str:
        return next(
            (
                f"{alias.name} as {import_alias}"
                for import_alias in alias_names(alias)
            ),
            alias.name,
        )

    def _should_drop_following_blank_line(self, start_idx: int, end_idx: int) -> bool:
        if start_idx <= 0 or end_idx >= len(self._lines):
            return False
        if self._lines[end_idx].strip():
            return False
        previous = self._lines[start_idx - 1]
        return previous.rstrip().endswith(":") or not previous.strip()

    def _record_import_prune(
        self,
        node: ast.Import | ast.ImportFrom,
        kept_line: str,
    ) -> None:
        start_idx = node.lineno - 1
        end_idx = node.end_lineno or node.lineno
        indent = " " * node.col_offset
        if kept_line:
            replacement: tuple[str, ...] = (f"{indent}{kept_line}\n",)
        elif self._suite_sizes.get(id(node), 0) == 1:
            replacement = (f"{indent}pass\n",)
        else:
            replacement = ()
            if self._should_drop_following_blank_line(start_idx, end_idx):
                end_idx += 1
        self.edits.append((start_idx, end_idx, replacement))

    def visit_Import(self, node: ast.Import) -> None:
        if not self._scope_stack or self._try_depth > 0:
            return
        if not self._is_standalone_statement_span(node):
            return
        kept: list[ast.alias] = []
        removed = False
        for alias in node.names:
            bound_name = alias.asname or alias.name.partition(".")[0]
            identity = DirectModuleImportBindingIdentity(module_name=alias.name)
            if self._alias_is_redundant(bound_name, identity):
                removed = True
            else:
                kept.append(alias)
        if not removed:
            return
        kept_line = (
            f"import {', '.join(self._format_alias(alias) for alias in kept)}"
            if kept
            else ""
        )
        self._record_import_prune(node, kept_line)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if not self._scope_stack or self._try_depth > 0:
            return
        module_name = node.module
        if node.level != 0 or not module_name or module_name == "__future__":
            return
        if not self._is_standalone_statement_span(node):
            return
        kept: list[ast.alias] = []
        removed = False
        for alias in node.names:
            if alias.name == "*":
                kept.append(alias)
                continue
            bound_name = alias.asname or alias.name
            identity = FromModuleImportBindingIdentity(
                module_name=module_name,
                member_name=alias.name,
            )
            if self._alias_is_redundant(bound_name, identity):
                removed = True
            else:
                kept.append(alias)
        if not removed:
            return
        kept_line = (
            f"from {module_name} import {', '.join(self._format_alias(alias) for alias in kept)}"
            if kept
            else ""
        )
        self._record_import_prune(node, kept_line)


@dataclass(frozen=True)
class _RedundantMovedLocalImports:
    """Prune local imports inside moved declaration bodies that are already
    bound to the exact same object at the destination module's runtime top
    level (or declared at destination top level)."""

    destination_runtime_bindings: Mapping[str, ModuleImportBindingIdentity]
    destination_declared_names: frozenset[str]
    destination_module_name: str | None
    source_module_name: str | None
    moved_symbol_names: frozenset[str]

    @classmethod
    def of(
        cls,
        plan: SourceTopLevelSymbolClosureMovePlan,
        destination_source: str,
        context: CodemodSelectorContext,
    ) -> _RedundantMovedLocalImports:
        import_graph = context.module_import_graph
        destination_table = ModuleSymbolTable(
            file_path=plan.destination_path,
            source=destination_source,
            module=context.module_nodes_by_file_path[plan.destination_path],
        )
        moved_symbol_names = frozenset(plan.dependency_report.moved_symbol_names)
        destination_declared_names = (
            destination_table.declared_names
            | moved_symbol_names
            | frozenset(
                logger.name
                for logger in plan.dependency_report.synthesized_module_loggers
            )
        )
        runtime_bindings: dict[str, ModuleImportBindingIdentity] = {}
        for binding in destination_table.import_bindings:
            if binding.request.scope is not ModuleImportScope.RUNTIME:
                continue
            identity = binding.identity(import_graph, plan.destination_path)
            if identity is not None:
                runtime_bindings[binding.name] = identity
        for dependency in plan.dependency_report.destination_import_dependencies:
            if dependency.scope is not ModuleImportScope.RUNTIME:
                continue
            moved_modules = BatchModuleMove.modules_for(
                plan.batch, context, dependency.identity
            )
            runtime_bindings[dependency.name] = dependency.identity.moved(
                moved_modules, dependency.name
            )
        source_module_name = import_graph.module_name_for_file_path(plan.source_path)
        if source_module_name is not None:
            for local_dep in plan.dependency_report.source_local_dependencies:
                runtime_bindings[local_dep.name] = FromModuleImportBindingIdentity(
                    module_name=source_module_name,
                    member_name=local_dep.name,
                )
        if plan.dependency_report.synthesized_logger_import_sources:
            synth_source = "\n".join(
                plan.dependency_report.synthesized_logger_import_sources
            )
            synth_table = ModuleSymbolTable(
                file_path=plan.destination_path,
                source=synth_source,
                module=ast.parse(synth_source),
            )
            for binding in synth_table.import_bindings:
                if binding.request.scope is not ModuleImportScope.RUNTIME:
                    continue
                identity = binding.identity(import_graph, plan.destination_path)
                if identity is not None:
                    runtime_bindings[binding.name] = identity
        for declared_name in destination_declared_names:
            runtime_bindings.pop(declared_name, None)
        return cls(
            destination_runtime_bindings=runtime_bindings,
            destination_declared_names=destination_declared_names,
            destination_module_name=import_graph.module_name_for_file_path(
                plan.destination_path
            ),
            source_module_name=source_module_name,
            moved_symbol_names=moved_symbol_names,
        )

    def is_bound_at_destination_top_level(
        self,
        bound_name: str,
        identity: ModuleImportBindingIdentity,
    ) -> bool:
        dest_identity = self.destination_runtime_bindings.get(bound_name)
        if dest_identity is not None:
            return dest_identity.means_same_object(identity)
        if (
            identity.imported_name == bound_name
            and bound_name in self.destination_declared_names
        ):
            if (
                self.destination_module_name is not None
                and identity.module_name == self.destination_module_name
            ):
                return True
            if (
                self.source_module_name is not None
                and identity.module_name == self.source_module_name
                and bound_name in self.moved_symbol_names
            ):
                return True
        return False

    def pruned(self, block: str) -> str:
        had_trailing_newline = block.endswith("\n")
        normalized = block if had_trailing_newline else f"{block}\n"
        lines = normalized.splitlines(keepends=True)
        visitor = _RedundantLocalImportVisitor(self, lines)
        visitor.visit(ast.parse(normalized))
        if not visitor.edits:
            return block
        for start_idx, end_idx, replacement in sorted(
            visitor.edits, key=lambda item: item[0], reverse=True
        ):
            lines[start_idx:end_idx] = replacement
        result = "".join(lines)
        return result if had_trailing_newline else result.rstrip("\n")
