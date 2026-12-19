from __future__ import annotations

import ast
import builtins
import os
import re
import tomllib
from abc import abstractmethod
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
)
from dataclasses import dataclass, fields
from doctest import DocTestParser
from functools import partial
from pathlib import Path, PurePosixPath
from typing import ClassVar, cast

from nominal_refactor_advisor.ast_field_decoders import alias_names
from nominal_refactor_advisor.source_operand_provenance import SourceOperandOrigin
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.foreign_family import LiteralSequence
from nominal_refactor_advisor.refactors.module_move_redirects import (
    _NOQA_F401_RE,
    FilesReachingModule,
    ModuleNameRedirect,
    InertRelocationNameRedirect,
    RelocationNameRedirect,
    WholeModuleNameRedirect,
    _DestinationOwners,
    _EmbeddedImportFrom,
    _noqa_f401_bound_names,
    _reads_dotted_path,
    _RunOnlyImports,
    _SourceModuleAliasRetargets,
    _SourceModuleObjectReads,
)
from nominal_refactor_advisor.refactors.module_move_registration_wiring import (
    DestinationRegistrationWiring,
    NoDestinationRegistrationWiring,
    _left_behind_registered_source_subclasses,
    registration_anchor_edits,
    _moved_class_statements,
    _moved_selection_is_self_owned_registration_family,
    _source_runtime_imports_package,
    _stranded_import_side_effect_declarations,
    _table_runtime_imports_module,
)
from nominal_refactor_advisor.refactors.module_move_sibling_data import (
    _ModuleSiblingData,
    project_manifests_governing,
)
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
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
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
    any_walk_root_may_leave,
    family_walk_roots,
)
from nominal_refactor_advisor.registration_facets import FamilyWalkRoot
from nominal_refactor_advisor.public_exports import (
    ModulePublicExportSourceAuthority,
    lazy_export_table_rewrites,
    module_public_export_contract,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity


@dataclass(frozen=True)
class ModuleProseDocstrings(ParsedModuleFact):
    """Original Python docstring nodes with no executable doctest examples."""

    constants: frozenset[ast.Constant]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> ModuleProseDocstrings:
        constants: set[ast.Constant] = set()
        parser = DocTestParser()
        for node in ast.walk(parsed_module.module):
            match node:
                case (
                    ast.Module(body=body)
                    | ast.ClassDef(body=body)
                    | ast.FunctionDef(body=body)
                    | ast.AsyncFunctionDef(body=body)
                ):
                    if body:
                        match body[0]:
                            case ast.Expr(value=ast.Constant(value=str() as text) as constant):
                                if not parser.get_examples(text):
                                    constants.add(constant)
        return cls(frozenset(constants))

    def excluding(self, constants: Iterable[ast.Constant]) -> tuple[ast.Constant, ...]:
        """Keep runtime candidates by original node identity, never equal text."""
        return tuple(node for node in constants if node not in self.constants)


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


class _ExternalSourceExportUsageProbe(ast.NodeVisitor):
    """Detect whether another module star-imports or reads `__all__` of `source_module`."""

    def __init__(
        self,
        source_file: SourceFileDigest,
        source_module_name: str,
        parsed: ParsedModule,
    ) -> None:
        self._source_file = source_file
        self._source_module_name = source_module_name
        self._source_namespace_imported = any(
            True
            for node in parsed.fact(ModuleImportStatements).imports
            for _chain in _SourceModuleObjectReads._chains_of(
                node, source_file.module_path_identity, tuple(source_module_name.split("."))
            )
        )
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
        if self.blocker or not self._source_namespace_imported:
            return
        if node.attr == "__all__":
            self.blocker = (
                f"`{self._source_file.module_name}` reads `.__all__` while importing `{self._source_module_name}`"
            )
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if self.blocker or not self._source_namespace_imported:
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
        probe = _ExternalSourceExportUsageProbe(
            source_file, source_module_name, context.parsed_module_for_source_path(source_file.file_path)
        )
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
        source_table = ModuleSymbolTable.indexed(context, request.source_path)
        destination_table = ModuleSymbolTable.indexed(context, request.destination_path)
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
        left_behind = _left_behind_registered_source_subclasses(
            context,
            source_table,
            source_module,
            destination_table,
            moved_class_defs_by_symbol,
        )
        anchor_edits = (
            registration_anchor_edits(
                context, operation.registration_anchors, source_table, rationale=request.rationale
            )
            if left_behind
            else ()
        )
        wire_source_for_left_behind_subclasses = bool(left_behind) and not anchor_edits
        source_retained_import_sources = cls._retained_source_import_sources(source_table, report)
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
            source_retained_import_sources=source_retained_import_sources,
            needs_registration_wiring=needs_registration_wiring,
            self_owned_complete_registration_move=self_owned_complete,
            wire_source_for_left_behind_subclasses=wire_source_for_left_behind_subclasses,
        ) + anchor_edits + operation.registration_wiring.registration_anchor_import_edits(
            context,
            operation.registration_anchors,
            source_table=source_table,
            destination_table=destination_table,
            moved_class_symbols=tuple(moved_class_defs_by_symbol),
            needs_registration_wiring=needs_registration_wiring,
            destination_runtime_import_sources=dest_runtime_import_sources,
            source_retained_import_sources=source_retained_import_sources,
            rationale=request.rationale,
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
        redirect_cls = (
            RelocationNameRedirect
            if needs_registration_wiring
            else InertRelocationNameRedirect
        )
        name_redirect = redirect_cls(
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
            allowed_source_module_observers=operation.allow_source_module_observers,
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
    def _retained_source_import_sources(
        source_table: ModuleSymbolTable, report: ModuleMoveDependencyReport
    ) -> tuple[str, ...]:
        """The runtime imports the source keeps: every one but those only the moved
        declarations read, which the move deletes."""

        removed = frozenset(dependency.name for dependency in report.source_removal_dependencies)
        return tuple(
            binding.request.one_name_source
            for name, bindings in source_table.import_bindings_by_name.items()
            if name not in removed
            for binding in bindings
            if binding.request.scope is ModuleImportScope.RUNTIME
        )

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
        left_behind_registered_subclasses = (
            _left_behind_registered_source_subclasses(
                context,
                source_table,
                context.parsed_module_for_source_path(source_table.file_path),
                destination_table,
                {
                    f"{context.parsed_module_for_source_path(source_table.file_path).module_name}.{stmt.name}": stmt
                    for stmt in _moved_class_statements(selection)
                },
                registration_wiring=operation.registration_wiring,
                registration_anchors=operation.registration_anchors,
            )
            if (source_table.declared_names - moved_names)
            else ()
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
                ModuleMoveObstacle(
                    ModuleMoveObstacleKind.LEFT_BEHIND_REGISTERED_SUBCLASSES,
                    left_behind_registered_subclasses,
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
        ordered_chunks = sorted(
            (
                (start_line, block_index, chunk_index, chunk)
                for block_index, block in enumerate(self.source_blocks)
                for chunk_index, (start_line, chunk) in enumerate(block.ordered_source_chunks)
            ),
            key=lambda item: (item[0], item[1], item[2]),
        )
        moved_source = "\n\n\n".join(
            local_import_pruner.pruned(
                self.name_redirect.moved_text(
                    context.module_import_graph,
                    rebase.applied(chunk.strip("\n")),
                )
            )
            for _start_line, _block_index, _chunk_index, chunk in ordered_chunks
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
    registration_anchors: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(), default=()
    )
    """Modules every importer of the source's package loads (its `__init__.py`, an
    entry point); each runtime-imports the source so subclasses left there register,
    and, under `RegistrationAnchorImportWiring`, the destination so moved declarations
    still register once every reader of their registry is proved to load one first."""
    allow_source_module_observers: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(), default=()
    )
    """Consumer files, `file:line` sites, or dotted module names explicitly
    admitted to pass or store the surviving source module object itself during
    a partial symbol move or closure extraction."""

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
        while every read of them keeps its value at the destination (_ModuleSiblingData).
        A partial move may preserve the package value without preserving module identity
        or admitting a data-file carry."""
        del moved_names
        if not self.moves_whole_module(context):
            return (
                frozenset(("__package__",))
                if _ModuleSiblingData.package_keeps_value(
                    context.module_import_graph, source_table.file_path, self.destination_path
                )
                else frozenset()
            )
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
class WholeModuleRelocationOperationABC(DestinationModuleOperationABC, RetainedCallOperation):
    """Shared authority for deleting a whole module and retargeting every consumer
    to a destination module (either newly created or already present on disk)."""

    @staticmethod
    def for_destination(
        *,
        target: SourceRewriteTarget,
        destination_path: str,
        allow_existing_destination: bool = False,
        rationale: str = "",
    ) -> WholeModuleRelocationOperationABC:
        """Build a native request with the source provenance supplied by its boundary.

        A CLI request carries decoded paths; an authored Python recipe additionally
        carries its original argument evidence. Neither boundary invents the other's
        provenance, and both use the same destination operation and proof guards.
        """
        operation_type = (
            CutoverModuleToExistingModuleOperation
            if allow_existing_destination
            else RelocateModuleToNewModuleOperation
        )
        return operation_type(
            target=target,
            destination_path=destination_path,
            rationale=rationale,
        )

    def require_relocation(self, context: CodemodSelectorContext) -> None:
        """Resolve the source and both module identities once; each relocation
        adds what its destination needs."""

        source_path = self.required_source_path(context, self.operation_key())
        self._require_destination(context, source_path)
        graph = context.module_import_graph
        source_module = graph.module_name_for_file_path(source_path)
        destination_module = graph.module_name_for_file_path(self.destination_path)
        if source_module is None or destination_module is None:
            raise ValueError("Whole-module relocation requires both module identities")
        self._require_placement(context, source_path, source_module, destination_module)

    def _require_destination(self, context: CodemodSelectorContext, source_path: str) -> None:
        """What the destination path must already be, before module identities."""

        del context, source_path

    @abstractmethod
    def _redirect_names_for(
        self, context: CodemodSelectorContext, source_path: str
    ) -> frozenset[str]:
        """Every name consumers may import from the source, now owned by the destination."""

    @abstractmethod
    def _destination_edits(
        self, context: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        """Edits that give the destination module its body."""

    def _carried_text_files(
        self, context: CodemodSelectorContext, source_path: str
    ) -> tuple[TextFileChange, ...]:
        """Non-Python files that travel with the module; none unless it brings them."""

        del context, source_path
        return ()

    def text_file_changes(self, context: CodemodSelectorContext) -> tuple[TextFileChange, ...]:
        strings = self.identity_strings(context)
        return (
            *self._carried_text_files(context, strings.source_path),
            *strings.manifest_edits(context, self),
            *strings.script_edits(context, self),
        )

    def _require_placement(
        self,
        context: CodemodSelectorContext,
        source_path: str,
        source_module: str,
        destination_module: str,
    ) -> None:
        """What moving the module body to its destination must keep true."""

        del context, source_path, source_module, destination_module

    def _unowned_import_detail(
        self,
        source_module_name: str,
        destination_module_name: str,
    ) -> str:
        del destination_module_name
        return f"from {source_module_name!r}, which declares none of them"

    def _destination_package_submodules_allowed(self) -> bool:
        return False

    def redirect(self, context: CodemodSelectorContext) -> WholeModuleNameRedirect:
        source_path = self.required_source_path(context, self.operation_key())
        names = self._redirect_names_for(context, source_path)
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
            self.target.source_inputs,
        )

    def source_file_deletions(self, context: CodemodSelectorContext) -> tuple[SourceFileDeletion, ...]:
        return (
            SourceFileDeletion(
                operation_type=type(self),
                file_path=self.required_source_path(context, self.operation_key()),
                rationale=self.rationale_text("Delete the relocated module's original path."),
            ),
        )

    def _require_no_unowned_from_imports(
        self,
        context: CodemodSelectorContext,
        *,
        source_path: str,
        source_module_name: str,
        destination_module_name: str,
        owned_names: frozenset[str],
    ) -> None:
        """Refuse deleting a relocated module while a consumer imports a name absent at destination."""

        known_modules = context.module_import_graph.known_module_names
        is_source_package = PurePosixPath(source_path).name == PACKAGE_INIT_FILE_NAME
        is_destination_package = (
            self._destination_package_submodules_allowed()
            and PurePosixPath(self.destination_path).name == PACKAGE_INIT_FILE_NAME
        )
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
                        is_source_package
                        and f"{source_module_name}.{alias.name}" in known_modules
                    )
                    and not (
                        is_destination_package
                        and f"{destination_module_name}.{alias.name}" in known_modules
                    )
                )
                if unowned:
                    detail = self._unowned_import_detail(
                        source_module_name,
                        destination_module_name,
                    )
                    raise ValueError(
                        f"{source_file.file_path!r}:{node.lineno} imports {unowned!r} {detail}"
                    )

    def source_edits_from_snapshot(self, context: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        self.require_relocation(context)
        redirect = self.redirect(context)
        source_module_name = redirect.source_module_name(context.module_import_graph)
        destination_module_name = (
            context.module_import_graph.module_name_for_file_path(self.destination_path)
            or self.destination_path
        )
        self._require_no_unowned_from_imports(
            context,
            source_path=redirect.source_path,
            source_module_name=source_module_name,
            destination_module_name=destination_module_name,
            owned_names=redirect.reader_bindings,
        )
        return (
            *self._destination_edits(context),
            *redirect.consumer_edits(context, excluded_paths=frozenset({redirect.source_path})),
            *self.identity_strings(context).edits(context),
        )


@dataclass(frozen=True, kw_only=True)
class RelocateModuleToNewModuleOperation(
    NewModuleCreationOperationABC,
    WholeModuleRelocationOperationABC,
):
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

    def _require_placement(
        self,
        context: CodemodSelectorContext,
        source_path: str,
        source_module: str,
        destination_module: str,
    ) -> None:
        """Check location answers after native planning indexes the virtual destination."""
        module = context.module_nodes_by_file_path[source_path]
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

    def _redirect_names_for(
        self, context: CodemodSelectorContext, source_path: str
    ) -> frozenset[str]:
        """Every name the module binds: the ones its source declares, and the ones
        consumers import that only exist at runtime (a decorator writing `LazyX`
        into the module's globals). The whole body moves, so its runtime
        namespace arrives intact and those imports resolve as before."""

        return (
            ModuleSymbolTable.indexed(context, source_path).explicit_names
            | self.runtime_only_names(context, source_path)
        )

    def runtime_only_names(self, context: CodemodSelectorContext, source_path: str) -> frozenset[str]:
        """Names consumers import from the module that its source never binds."""

        graph = context.module_import_graph
        source_module = graph.required_module_name_for_file_path(source_path)
        declared = ModuleSymbolTable.indexed(context, source_path).explicit_names
        imported: set[str] = set()
        for source_file, parsed in FilesReachingModule(context, source_module):
            if source_file.file_path == source_path:
                continue
            identity = source_file.module_path_identity
            imported.update(
                alias.name
                for node in parsed.fact(ModuleImportStatements).import_froms
                if identity.resolve_import_from_module(imported_module=node.module, level=node.level)
                == source_module
                for alias in node.names
                if alias.name != "*" and f"{source_module}.{alias.name}" not in graph.known_module_names
            )
        return frozenset(imported - declared)

    def _carried_text_files(
        self, context: CodemodSelectorContext, source_path: str
    ) -> tuple[TextFileChange, ...]:
        return _ModuleSiblingData.of(context, source_path, self.destination_path).carry(
            context, self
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


@dataclass(frozen=True, kw_only=True)
class CutoverModuleToExistingModuleOperation(WholeModuleRelocationOperationABC):
    """Delete a module and retarget every consumer across all roots to an
    already-existing destination module (such as an already-merged external
    library submodule), proving that every imported name is exported there."""

    def _require_destination(self, context: CodemodSelectorContext, source_path: str) -> None:
        if source_path == self.destination_path:
            raise ValueError(
                f"Cutover destination must differ from source: {source_path!r}"
            )
        if self.destination_path not in context.sources_by_file_path:
            raise ValueError(
                f"Cutover destination {self.destination_path!r} does not exist in snapshot "
                "(include its package root via paths / --root, or omit --into-existing to create it)"
            )

    def _redirect_names_for(
        self, context: CodemodSelectorContext, source_path: str
    ) -> frozenset[str]:
        del source_path
        return ModuleSymbolTable.indexed(context, self.destination_path).explicit_names

    def _destination_edits(
        self, context: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        del context
        return ()

    def _destination_package_submodules_allowed(self) -> bool:
        return True

    def _unowned_import_detail(
        self,
        source_module_name: str,
        destination_module_name: str,
    ) -> str:
        return (
            f"from {source_module_name!r}, which existing destination "
            f"{destination_module_name!r} does not declare or export"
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


@dataclass(frozen=True, kw_only=True)
class AutomaticModuleDestinationOperationABC(NewModuleSymbolMoveOperationABC):
    """Resolve an extraction's destination against the stage that executes it."""

    existing_operation_type: ClassVar[type[ModuleSymbolMoveOperation]]
    new_operation_type: ClassVar[type[ModuleSymbolMoveOperation]]

    def resolve_for_context(
        self,
        context: CodemodSelectorContext,
    ) -> ModuleSymbolMoveOperation:
        destination = context.module_import_graph.source_file_for_path(self.destination_path)
        operation_type = (
            self.new_operation_type if destination is None else self.existing_operation_type
        )
        constructor: Callable[..., ModuleSymbolMoveOperation] = operation_type
        return constructor(**{
            field.name: getattr(self, field.name)
            for field in fields(operation_type)
            if field.init
        })


@dataclass(frozen=True, kw_only=True)
class ExtractSymbolClosureOperation(
    AutomaticModuleDestinationOperationABC,
    DependencyClosureModuleSymbolSelectionOperationABC,
    SourceBindingPreservingModuleSymbolMoveOperationABC,
):
    """Extract a closure into the destination present at execution time."""

    existing_operation_type = MoveSymbolClosureToModuleOperation
    new_operation_type = ExtractSymbolClosureToNewModuleOperation


@dataclass(frozen=True, kw_only=True)
class RelocateSymbolClosureOperation(
    AutomaticModuleDestinationOperationABC,
    DependencyClosureModuleSymbolSelectionOperationABC,
    SourceBindingRelocatingModuleSymbolMoveOperationABC,
):
    """Relocate a closure into the destination present at execution time."""

    existing_operation_type = RelocateSymbolClosureToModuleOperation
    new_operation_type = RelocateSymbolClosureToNewModuleOperation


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
            table = ModuleSymbolTable.indexed(context, file_path)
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


_PREFIX = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\.)$")

def sites(index: ModuleNodeIndex) -> Iterator[tuple[ast.JoinedStr, str, str]]:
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
                ) if (found := _PREFIX.search(text)) and not (
                    after is not None and re.match(r"[\w.]", after.value)
                ):
                    yield node, found.group(1), name

def bound_literals(
    index: ModuleNodeIndex, node: ast.AST, name: str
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
        return LiteralSequence.decoded(self.node.iter).literals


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
        return None if generator is None else LiteralSequence.decoded(generator.iter).literals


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
    rows = LiteralSequence.decoded(rows_node).elements
    if name not in names or rows is None:
        return None
    column = names.index(name)
    cells = tuple(_ParametrizeRow.decoded(row).cells(len(names)) for row in rows)
    if any(len(row_cells) <= column for row_cells in cells):
        return None
    return LiteralSequence.decoded(ast.Tuple(elts=[row_cells[column] for row_cells in cells])).literals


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


skipped_directories: frozenset[str] = frozenset(
    ("node_modules", "__pycache__", "venv")
)

def governing(manifests: Iterable[Path]) -> tuple[Path, ...]:
    scripts: set[Path] = set()
    for manifest in manifests:
        for directory, subdirectories, files in os.walk(manifest.parent):
            subdirectories[:] = [
                name
                for name in subdirectories
                if not name.startswith(".") and name not in skipped_directories
            ]
            for name in files:
                path = Path(directory) / name
                if path.suffix != ".py" and os.access(path, os.X_OK) and _has_shebang(path):
                    scripts.add(path)
    return tuple(sorted(scripts))

def _has_shebang(path: Path) -> bool:
    with path.open("rb") as script:
        return script.read(2) == b"#!"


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


def content_spans(source: str) -> Iterator[tuple[int, int]]:
    index = 0
    while index < len(source):
        character = source[index]
        if character == "#":
            newline = source.find("\n", index)
            index = len(source) if newline < 0 else newline
        elif source.startswith(('"""', "'''"), index):
            delimiter = source[index : index + 3]
            end = _closing(source, index + 3, delimiter)
            yield index + 3, end
            index = end + 3
        elif character in "\"'":
            end = _closing(source, index + 1, character)
            yield index + 1, end
            index = end + 1
        else:
            index += 1

def entry_point_group_spans(source: str) -> Iterator[tuple[int, int]]:
    """Quoted PEP 621 group keys in table headers, never values or prose."""
    for start, end in content_spans(source):
        line_start = source.rfind("\n", 0, start) + 1
        line_end = source.find("\n", end)
        line_end = len(source) if line_end < 0 else line_end
        prefix = source[line_start : start - 1].strip()
        suffix = source[end + 1 : line_end].partition("#")[0].strip()
        if re.fullmatch(r"\[\s*project\s*\.\s*entry-points\s*\.\s*", prefix) and suffix == "]":
            yield start, end

def _closing(source: str, start: int, delimiter: str) -> int:
    index = start
    while not source.startswith(delimiter, index):
        if index >= len(source):
            raise ValueError(f"Unterminated TOML string at offset {start}")
        index += 2 if delimiter[0] == '"' and source[index] == "\\" else 1
    return index


@dataclass(frozen=True)
class _ModuleIdentityStrings:
    """Runtime mentions of the dissolved module inside strings and f-string
    parts, in Python sources and in the `pyproject.toml` governing them.
    Prose-only Python docstrings stay as written; docstrings containing doctest
    examples retain the runtime checks. Mentions include its dotted name,
    `<module>.<Name>` (a patch target),
    `<module>:<Name>` (an entry point), or its path. Each mention is rewritten
    in place to the name's owner or to the successor; a mention in the claim
    (first positional argument) of a call named in `retained_calls` (absence
    evidence such as PathsAbsent) stays."""

    source_path: str
    source_module_name: str
    owners: Mapping[str, str]
    successor_path: str | None
    retained_calls: frozenset[str] = frozenset()
    source_inputs: tuple[SourceOperandOrigin, ...] = ()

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
        tail keeps at least one directory, so a bare file name names nothing.
        A longer successor suffix proves the spelling already moved; a shared
        suffix alone still owes the original relative-root check."""

        parts = spelled.split("/")
        tails = tuple("/".join(parts[index:]) for index in range(len(parts) - 1))
        source_suffixes = tuple(
            tail
            for tail in tails
            if self.source_path == tail or self.source_path.endswith(f"/{tail}")
        )
        if source_suffixes and self.successor_path is not None:
            for tail in tails:
                if len(tail) <= len(source_suffixes[0]):
                    break
                if self.successor_path == tail or self.successor_path.endswith(f"/{tail}"):
                    return ()
        return source_suffixes

    def project_manifests(self, context: CodemodSelectorContext) -> tuple[Path, ...]:
        return project_manifests_governing(context.execution_snapshot().sources_by_file_path)

    def manifest_string_spans(self, source: str) -> Iterable[tuple[int, int]]:
        return content_spans(source)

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
        for script in governing(manifests):
            source = context.execution_snapshot().text_file(script).required_text(script)
            replacements = tuple(
                replacement
                for start, end in spans(source)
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
        for origin in self.source_inputs:
            origin.require_literal_provenance(may_mention_value)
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
            if matching_strings:
                matching_strings = parsed.fact(ModuleProseDocstrings).excluding(
                    matching_strings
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
                retained = retained | frozenset(
                    node_id
                    for origin in self.source_inputs
                    for node_id in origin.retained_nodes(file_path, source, matching_strings)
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
        for joined, prefix, name in sites(index):
            if not self.source_module_name.startswith(prefix):
                continue
            remainder = self.source_module_name[len(prefix):]
            literals = bound_literals(index, joined, name)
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
                f"{where} names {path!r} relative to inferred source-path root "
                f"{root!r}; successor {self.successor_path!r} is outside that root"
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
            self.source_edits(context)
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
