"""Module and symbol import redirect planning for module moves."""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path, PurePosixPath
from typing import ClassVar, cast

from nominal_refactor_advisor.ast_field_decoders import alias_names
from nominal_refactor_advisor.ast_projection import ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_creation_store import FunctionNode
from nominal_refactor_advisor.class_index import module_import_aliases, nominal_reference_root
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import (
    ImportFromSource,
    ImportLayout,
    ModuleImportInsertionPoint,
    ModuleImportMutation,
)
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpan,
    SourceTextSpanReplacement,
    TextFileEdit,
)
from nominal_refactor_advisor.foreign_family import AttributeAccess, LiteralSequence, LoopIteration
from nominal_refactor_advisor.lexical_bindings import (
    ImportBoundNameProjection,
    ImportFromModuleName,
)
from nominal_refactor_advisor.module_node_index import (
    ModuleImportStatements,
    ModuleNodeIndex,
    ScopedImportBindings,
)
from nominal_refactor_advisor.public_exports import (
    CompactModulePublicExportContract,
    module_public_export_contract,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.module_consumer_files import ModuleConsumerFiles
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME
from nominal_refactor_advisor.source_index import SourceFileDigest
from nominal_refactor_advisor.value_expression import LexicalValueReference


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
        yield from ModuleConsumerFiles.in_context(self.context).matching_files(self.module_name)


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
    destination_names: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    allowed_source_module_observers: tuple[str, ...] = field(default=(), kw_only=True)

    def _remapped_alias(self, alias: ast.alias) -> ast.alias:
        target_name = self.destination_names.get(alias.name, alias.name)
        if target_name == alias.name:
            return alias
        bound_name = alias.asname or alias.name
        return ast.alias(
            name=target_name,
            asname=None if bound_name == target_name else bound_name,
        )

    @property
    def whole_module_home(self) -> str | None:
        """The module the source becomes, whole, when this redirect's move takes all
        of it; a dissolve or a partial move leaves none."""
        return None

    def _validate_consumer_edits(
        self, context: CodemodSelectorContext, *, excluded_paths: frozenset[str]
    ) -> None:
        if self.whole_module_home is not None and self.allowed_source_module_observers:
            raise ValueError(
                "allow_source_module_observers cannot be used when the source module is removed whole"
            )

    def consumer_edits(
        self,
        context: CodemodSelectorContext,
        *,
        excluded_paths: frozenset[str],
    ) -> tuple[NominalSourceEdit, ...]:
        self._validate_consumer_edits(context, excluded_paths=excluded_paths)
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
                context.sources_by_file_path[consumer_path], consumer_path, parsed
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
                    if self.whole_module_home is not None and any(
                        alias.name == "*" for alias in statement.names
                    ):
                        edits.append(
                            ModuleImportMutation.remove_names(
                                file_path=consumer_path,
                                module_name=ImportFromModuleName.from_node(statement).source,
                                names=("*",),
                                scope=scope,
                            )
                        )
                    if (statement.lineno, statement.col_offset) in sorted_block:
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
                allowed_source_module_observers=self.allowed_source_module_observers,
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
            run_only = _RunOnlyImports.of(
                parsed,
                consumer_path,
                source_module_name,
                retargeted_aliases=retargets.alias_positions,
            )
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

    def _intact_import_destination(self, statement: ast.ImportFrom) -> str | None:
        """The one new owner when only the module reference needs to change."""
        destinations = {self.destinations.get(alias.name) for alias in statement.names}
        if len(destinations) != 1 or any(
            self._remapped_alias(alias) is not alias for alias in statement.names
        ):
            return None
        return next(iter(destinations))

    def _sorted_block_import_ids(
        self, source: str, file_path: str, parsed: ParsedModule
    ) -> frozenset[tuple[int, int]]:
        """Imports needing reconstruction rather than an exact module retarget.

        Keeping an intact statement at its original execution point preserves
        eager readers, bootstrap boundaries and all authored import comments.
        Header line and column survive AST cache eviction; node IDs do not.
        """

        intact_imports = frozenset(
            (statement.lineno, statement.col_offset)
            for statement in parsed.fact(ModuleImportStatements).import_froms
            if self._intact_import_destination(statement) is not None
        )
        return frozenset(
            (statement.lineno, statement.col_offset)
            for statement in (
                *ModuleImportInsertionPoint(
                    source, file_path, module_node=parsed.module
                ).leading_import_statements,
                *(
                    statement
                    for scope in ModuleImportScope
                    if scope.is_guarded
                    for statement in scope.import_statements(parsed.module)
                ),
            )
        ) - intact_imports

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
        sorted_block: frozenset[tuple[int, int]],
    ) -> tuple[tuple[ast.ImportFrom, str], ...]:
        """Keep intact imports at their exact execution point and retain their text.

        Imports needing several owners outside a sorted block are rebuilt in
        place; those inside a sorted block belong to `_sorted_owner_imports`.
        """

        scope_by_statement = {
            id(statement): scope
            for scope in ModuleImportScope
            for statement in scope.import_statements(parsed.module)
        }
        replacements: list[tuple[ast.ImportFrom, str]] = []
        geometry = SourceTextGeometry(parsed.source)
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
            if (statement.lineno, statement.col_offset) in sorted_block:
                continue
            kept = tuple(alias for alias in statement.names if alias.name not in self.destinations)
            scope = scope_by_statement.get(id(statement), ModuleImportScope.RUNTIME)
            intact_destination = self._intact_import_destination(statement)
            if intact_destination is not None:
                module_name = scope.required_module_reference(
                    import_graph,
                    importing_file_path=consumer_path,
                    imported_file_path=intact_destination,
                    imported_name=statement.names[0].name,
                )
                start, end = geometry.required_node_offsets(statement)
                tokens = geometry.tokens_in_span(SourceTextSpan(start, end))
                import_index = next(
                    index for index, token in enumerate(tokens) if token.string == "import"
                )
                replacement = SourceTextSpanReplacement.from_offsets(
                    start_offset=geometry.token_position_offset(tokens[1].start),
                    end_offset=geometry.token_position_offset(tokens[import_index - 1].end),
                    replacement_source=module_name,
                )
                replacements.append((
                    statement,
                    geometry.source_with_replacements_in_span(start, end, (replacement,)),
                ))
                continue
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
                    tuple(
                        self._remapped_alias(alias)
                        for alias in moved
                        if self.destinations[alias.name] == destination_path
                    ),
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
            statement = single_import_from_text_of(str(node.value))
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
                    module_name=import_graph.required_module_name_for_file_path(destination_path),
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
                    import_graph.required_module_name_for_file_path(self.destinations[name])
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
                self._remapped_alias(alias)
                for alias in aliases
                if self.destinations[alias.name] == destination_path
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
class InertRelocationNameRedirect(RelocationNameRedirect):
    """A partial relocation that moves no import-time side effects or registrations."""

    def run_import_edits(
        self,
        import_graph: SourceModuleImportGraph,
        run_only: _RunOnlyImports,
        source_module_name: str,
        source: str,
    ) -> tuple[NominalSourceEdit, ...]:
        del import_graph, run_only, source_module_name, source
        return ()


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


def _noqa_only_suffix(trailing: str) -> str:
    """Keep only a `# noqa...` directive when splitting a run-only import line."""
    stripped = trailing.lstrip()
    if not stripped.startswith("#"):
        return ""
    body = stripped[1:].lstrip()
    if not body.lower().startswith("noqa"):
        return ""
    leading_ws = trailing[: len(trailing) - len(stripped)]
    next_hash = body.find("#")
    directive = body if next_hash == -1 else body[:next_hash].rstrip()
    return f"{leading_ws}# {directive}"


@dataclass(frozen=True)
class _RunOnlyImports:
    """The bare `import pkg.module` statements of one file taken only to run the
    module: nothing in the file reads through the dotted path, so what the import
    does is run the module, and the import follows whatever runs it now."""

    file_path: str
    statements: tuple[ast.Import, ...]
    module: ast.Module

    @classmethod
    def of(
        cls,
        parsed: ParsedModule,
        file_path: str,
        module_name: str,
        *,
        retargeted_aliases: frozenset[tuple[int, int]] = frozenset(),
    ) -> _RunOnlyImports:
        """Run-only imports remaining after any proved alias retargets.

        Original alias positions preserve scope identity across AST cache loads;
        another import using the same bound name is not the same alias.
        """
        statements = tuple(
            statement
            for statement in parsed.fact(ModuleImportStatements).imports
            if isinstance(statement, ast.Import)
            and any(
                not alias_names(alias)
                and alias.name == module_name
                and (alias.lineno, alias.col_offset) not in retargeted_aliases
                for alias in statement.names
            )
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
            original_names = tuple(ast.unparse(alias) for alias in statement.names)
            if names == original_names:
                continue
            start, end = geometry.required_node_offsets(statement)
            indent = " " * statement.col_offset
            line_end = source.find("\n", end)
            end_with_trailing = len(source) if line_end == -1 else line_end
            trailing = source[end:end_with_trailing]
            extra_suffix = _noqa_only_suffix(trailing)
            comment_anchor = module_name if module_name in names else names[-1]
            rendered_lines = tuple(
                f"import {name}{trailing if name == comment_anchor else extra_suffix}"
                for name in names
            )
            replacement_source = f"\n{indent}".join(rendered_lines)
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end_with_trailing,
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


def single_import_from_text_of(text: str) -> ast.ImportFrom | None:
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
        parents: Mapping[ast.AST, ast.AST],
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
    """`import source [as s]`: preserve its module-object bound name."""

    @classmethod
    def for_source(
        cls, alias: ast.alias, source_module_name: str
    ) -> _ImportedModuleAlias | None:
        if alias.name != source_module_name:
            return None
        if not alias_names(alias) and "." in alias.name:
            # An unaliased dotted import binds its package head, not this module.
            return None
        return cls(alias)

    @property
    def binding(self) -> str:
        return self.alias.asname or self.alias.name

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
    """`import source [as s]` whose bound name reaches one module on every load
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

    @property
    def alias_positions(self) -> frozenset[tuple[int, int]]:
        """The original aliases this plan rewrites, independent of bound spelling."""
        return frozenset(
            (binding.alias.lineno, binding.alias.col_offset)
            for binding, _owner in self.aliases
        )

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
                    _ImportedModuleAlias.for_source(alias, source_module_name) is not None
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
                binding
                for node in index.imports
                if isinstance(node, ast.Import)
                for alias in node.names
                if (binding := _ImportedModuleAlias.for_source(alias, source_module_name)) is not None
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
                    candidate.binding, binding_scope := index.scope_of(candidate.alias)
                )
                == 1
                for owner in cls._sole_owner(index, candidate.binding, binding_scope, owners)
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


ATTRIBUTES: frozenset[str] = frozenset(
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


CALLEES: frozenset[str] = frozenset(
    ("inspect.getfile", "inspect.getsourcefile", "inspect.getmodule")
)


def _module_identity_reads_index(parsed: ParsedModule) -> ModuleNodeIndex:
    return parsed.fact(ModuleNodeIndex)


def _module_identity_reads_only_identity(parsed: ParsedModule, value: ast.expr, iterated: frozenset[ast.AST] = frozenset()) -> bool:
    """Whether `value`, which evaluates to the module object, is read only
        for which module it is; `iterated` holds the literals already followed
        into their loop variable."""

    holder = _module_identity_reads_index(parsed).parents.get(value)
    if any(access.attr in ATTRIBUTES for access in AttributeAccess.within((holder,))):
        return True
    call = ExpressionReference.decoded(holder)
    if any(argument is value for argument in call.arguments):
        return _module_identity_reads_resolved_callee(parsed, call.callee.referenced) in CALLEES
    if holder is None or holder in iterated:
        return False
    return LiteralSequence.decoded(holder).holds(value) and _module_identity_reads_iterated_only_for_identity(parsed, 
        holder, iterated | {holder}
    )


def _module_identity_reads_iterated_only_for_identity(parsed: ParsedModule, literal: ast.AST, iterated: frozenset[ast.AST]) -> bool:
    index = _module_identity_reads_index(parsed)
    loop = LoopIteration.decoded(index.parents.get(literal))
    if loop is None or loop.iterable is not literal:
        return False
    name = ExpressionReference.decoded(loop.target).identifier
    if name is None:
        return False
    scope = index.binding_scope(loop.target, name)
    return index.bindings_in(name, scope) == 1 and all(
        use is loop.target or _module_identity_reads_only_identity(parsed, use, iterated)
        for use in index.uses_of(name, scope)
    )


def _module_identity_reads_resolved_callee(parsed: ParsedModule, callee: ast.expr) -> str | None:
    """The dotted name `callee` reaches through the import its root name's
        variable reads (`ModuleImportBindings` for the module's own,
        `ScopedImportBindings` for an inner scope's); none when that variable
        is bound any other way."""

    root = nominal_reference_root(callee)
    chain = ExpressionReference.decoded(callee).attribute_chain
    if root is None or chain is None:
        return None
    scope = _module_identity_reads_index(parsed).binder_of(root, root.id)
    imported = (
        module_import_aliases(parsed)
        if scope is None
        else parsed.fact(ScopedImportBindings).imported_names.get(scope, {})
    ).get(root.id)
    return None if imported is None else ".".join((imported, *chain[1:]))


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
    reads: tuple[tuple[ast.expr, str], ...]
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
                        target is attr_node and meta_attr in ATTRIBUTES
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
        allowed_source_module_observers: tuple[str, ...] = (),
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
        bound_chains = frozenset(
            chain
            for chain in cls._bound_chains(index, identity, source_parts)
            if chain[0] not in retargeted
        )
        chains, aliasing = cls._aliased_chains(parsed.module, bound_chains)
        if not chains:
            return cls(file_path, (), (), frozenset(), ())
        bindings = index.bound_name_counts
        parents = index.parents
        reads: list[tuple[ast.expr, str]] = []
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
                    if not source_removed and (
                        _module_identity_reads_only_identity(parsed, outermost)
                        or cls._stored_only_for_module_metadata(
                            outermost, parents, selector_context
                        )
                        or cls._is_admitted_observer(
                            file_path,
                            outermost.lineno,
                            parsed.module_name,
                            allowed_source_module_observers,
                        )
                    ):
                        continue
                    hint = (
                        ""
                        if source_removed
                        else (
                            "; if this observer intentionally references the surviving "
                            "source module object, admit it explicitly via "
                            f"allow_source_module_observers=({f'{file_path}:{outermost.lineno}'!r},) "
                            "(or --allow-source-module-observer)"
                        )
                    )
                    raise ValueError(
                        f"{file_path}:{outermost.lineno} uses the source module object "
                        f"{'.'.join(parts)!r} other than by reading an attribute{hint}"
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
    def _matches_observer_spec(
        normalized_path: str,
        consumer_module_name: str,
        target_spec: str,
    ) -> bool:
        if target_spec == consumer_module_name:
            return True
        normalized_spec = target_spec.replace("\\", "/")
        if normalized_path == normalized_spec:
            return True
        if normalized_spec.startswith("/"):
            return False
        relative_spec = normalized_spec.lstrip("./")
        if not relative_spec:
            return False
        return normalized_path == relative_spec or normalized_path.endswith(
            f"/{relative_spec}"
        )

    @classmethod
    def _is_admitted_observer(
        cls,
        file_path: str,
        lineno: int,
        consumer_module_name: str,
        allowed_observers: tuple[str, ...],
    ) -> bool:
        """Whether `(file_path, lineno, consumer_module_name)` matches an explicit
        observer admission entry (`path`, `path:line`, `module.name`, or `module.name:line`)."""

        if not allowed_observers:
            return False
        normalized_path = file_path.replace("\\", "/")
        for raw_entry in allowed_observers:
            entry = raw_entry.strip()
            if not entry:
                continue
            target_spec = entry
            target_line: int | None = None
            if ":" in entry:
                spec_part, line_part = entry.rsplit(":", 1)
                if line_part.isdigit():
                    target_spec = spec_part.strip()
                    target_line = int(line_part)
            if target_line is not None and target_line != lineno:
                continue
            if cls._matches_observer_spec(
                normalized_path, consumer_module_name, target_spec
            ):
                return True
        return False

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
            while function is not None and not isinstance(function, FunctionNode):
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
        parents: Mapping[ast.AST, ast.AST],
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


_NOQA_F401_RE = re.compile(
    r"#\s*noqa\b(?:\s*:\s*[^#\n]*\bF401\b|\s*(?:$|\())",
    re.IGNORECASE,
)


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
