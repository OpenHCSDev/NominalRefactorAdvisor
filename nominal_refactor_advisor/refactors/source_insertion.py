from __future__ import annotations

import ast
from abc import abstractmethod
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_declaration_source import (
    NamedDeclarationSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import (
    ImportBoundNameProjection,
    ModuleImportInsertionPoint,
    ModuleImportMutation,
)
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_operations import (
    RefactorRecipeOperation,
    SourcePayloadOperation,
)
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import (
    PhysicalSourceEdit,
    SourceFileCreation,
    SourceInsertion,
    SourceLineSpan,
    SourceTargetEditor,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_spacing import (
    DestinationInsertionSpacing,
    SourceInsertionBoundary,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput


@dataclass(frozen=True, kw_only=True)
class CreateFileOperation(SourcePayloadOperation):
    """Create a Python source file for later operations in the same plan."""

    source: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec())

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        if self.target.file_path is None:
            raise ValueError("create_file requires file_path")
        return (
            SourceFileCreation.from_operation(
                self,
                requested_path=self.target.file_path,
                source_index=context.source_index,
                source=self.source,
            ),
        )

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        return self.source_file_creations(context)


@dataclass(frozen=True, kw_only=True)
class CreateAuthoredModuleOperation(CreateFileOperation):
    """Create a genuine new authored Python module in an admitted package home
    with optional source provenance, without requiring a temporary holder."""

    package_home: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")
    source_provenance: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default="")

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        if self.target.file_path is None:
            raise ValueError("create_authored_module requires file_path")
        file_path = self.target.file_path
        existing_paths = {sf.file_path for sf in context.source_index.files}

        try:
            ast.parse(self.source, filename=file_path)
        except SyntaxError as exc:
            raise NeedsInput(
                f"authored module source for {file_path!r} has syntax error: {exc}",
                NeededInput.SOURCE_CHANGE,
            ) from exc
        parent_dir = file_path.rpartition("/")[0]
        if parent_dir:
            admitted_siblings = [
                path
                for path in existing_paths
                if path.rpartition("/")[0] == parent_dir
            ]
            if not admitted_siblings:
                raise NeedsInput(
                    f"package home directory {parent_dir!r} for {file_path!r} is not an admitted package in the repository",
                    NeededInput.SOURCE_CHANGE,
                )
        if self.package_home:
            expected_suffix = self.package_home.replace(".", "/")
            if not (parent_dir == expected_suffix or parent_dir.endswith("/" + expected_suffix)):
                raise NeedsInput(
                    f"target path {file_path!r} does not match declared package_home {self.package_home!r}",
                    NeededInput.SOURCE_CHANGE,
                )
        return super().source_file_creations(context)


@dataclass(frozen=True, kw_only=True)
class TargetAdjacentInsertionOperationABC(SourceReprovedOperation):
    """Source-proved insertion adjacent to one indexed declaration."""

    source: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _target_identifier, target, node = self.target_node_from_context(snapshot)
        source = snapshot.sources_by_file_path[target.file_path]
        declaration = NamedDeclarationSourceAuthority(node, source)
        insertion_line = self.insertion_line(declaration.declaration_line_span)
        source_lines = declaration.geometry.lines
        boundary = SourceInsertionBoundary.from_declaration_line(
            source_lines[target.line - 1]
        )
        spacing = DestinationInsertionSpacing.from_source(
            source,
            insertion_line,
            inserted_source_is_import_block=False,
            boundary=boundary,
        )
        inserted_source = self.source.strip("\r\n")
        return (
            SourceInsertion(
                file_path=target.file_path,
                insertion_line=insertion_line,
                inserted_lines=SourceTargetEditor.source_lines(
                    f"{spacing.leading_separator}{inserted_source}"
                    f"{spacing.trailing_separator}"
                ),
                leading_boundary=boundary,
                rationale=self.rationale
                or f"Insert source adjacent to {target.qualname!r}.",
            ),
        )

    @abstractmethod
    def insertion_line(self, declaration_span: SourceLineSpan) -> int:
        """Return the leaf operation's insertion geometry."""

        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class InsertBeforeTargetOperation(TargetAdjacentInsertionOperationABC):
    """Insert source immediately before a source-index target."""

    def insertion_line(self, declaration_span: SourceLineSpan) -> int:
        return declaration_span.start_line


@dataclass(frozen=True, kw_only=True)
class InsertAfterTargetOperation(TargetAdjacentInsertionOperationABC):
    """Insert source immediately after a source-index target."""

    def insertion_line(self, declaration_span: SourceLineSpan) -> int:
        return declaration_span.end_line + 1


@dataclass(frozen=True, kw_only=True)
class InsertAfterImportsOperation(SourcePayloadOperation):
    """Insert source after a module docstring and leading import block."""

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[PhysicalSourceEdit, ...]:
        source_path = self.required_source_path(
            context,
            "insert_after_imports",
        )
        source = context.sources_by_file_path[source_path]
        insertion_line = ModuleImportInsertionPoint(
            source,
            source_path,
            context.module_nodes_by_file_path[source_path],
        ).line_number
        return (
            SourceInsertion(
                file_path=source_path,
                insertion_line=insertion_line,
                inserted_lines=SourceTargetEditor.source_lines(self.source),
                rationale=self.rationale
                or f"Insert source imports into {source_path!r}.",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class EnsureImportOperation(RefactorRecipeOperation):
    """Insert import source after leading imports unless it already exists."""

    import_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ModuleImportMutation, ...]:
        return (self.mutation(context),)

    def mutation(self, context: CodemodSelectorContext) -> ModuleImportMutation:
        source_path = self.required_source_path(context, "ensure_import")
        return ModuleImportMutation.from_source(
            file_path=source_path,
            import_source=self.import_source,
            rationale=self.rationale
            or f"Ensure import source exists in {source_path!r}.",
        )


class DeclaredNameImport:
    """Import one declared name into a module, unless the module already imports it
    from the same source; any other binding of the name refuses."""

    @staticmethod
    def scanned_import_source(
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        declaring_file_path: str,
        name: str,
    ) -> str:
        """The clean import of a name declared in a scanned module, refused when there
        is none or when it would close an import cycle."""

        graph = snapshot.module_import_graph
        import_source = graph.import_source(
            importing_file_path=source_path,
            imported_file_path=declaring_file_path,
            imported_name=name,
        )
        if import_source is None:
            raise NeedsInput(
                f"cannot derive a clean import for `{name}` from {declaring_file_path}",
                NeededInput.SOURCE_CHANGE,
            )
        if graph.import_would_create_cycle(
            importing_file_path=source_path,
            imported_file_path=declaring_file_path,
        ):
            raise NeedsInput(
                f"importing `{name}` into {source_path} would create an import cycle",
                NeededInput.SOURCE_CHANGE,
            )
        return import_source

    @staticmethod
    def declared_name_import_edits(
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        name: str,
        import_source: str,
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        for statement in snapshot.module_nodes_by_file_path[source_path].body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                if any(alias.name == "*" for alias in statement.names):
                    raise NeedsInput(
                        f"star import in {source_path} prevents proving `{name}` binding",
                        NeededInput.SOURCE_CHANGE,
                    )
                for bound, source in ImportBoundNameProjection(statement).name_sources():
                    if bound == name:
                        if source == import_source:
                            return ()
                        raise NeedsInput(
                            f"`{name}` already has an incompatible binding in {source_path}",
                            NeededInput.SOURCE_CHANGE,
                        )
            elif name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)):
                raise NeedsInput(
                    f"`{name}` already has a local binding in {source_path}",
                    NeededInput.SOURCE_CHANGE,
                )
        return EnsureImportOperation(
            target=SourceRewriteTarget(file_path=source_path),
            import_source=import_source,
            rationale=rationale,
        ).source_edits(snapshot)


@dataclass(frozen=True, kw_only=True)
class RemoveImportNamesOperation(RefactorRecipeOperation):
    """Remove selected names from a from-import statement."""

    module_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    import_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ModuleImportMutation, ...]:
        source_path = self.required_source_path(
            context,
            "remove_import_names",
        )
        return (
            ModuleImportMutation.remove_names(
                file_path=source_path,
                module_name=self.module_name,
                names=self.import_names,
                rationale=self.rationale
                or f"Remove imports {self.import_names!r} from {self.module_name!r}.",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class RemoveImportBindingsOperation(RefactorRecipeOperation):
    """Remove import bindings by bound name once the module no longer reads them.

    Covers every import shape (``import a.b as c``, ``from a import b``) in every
    scope that binds it, runtime or ``if TYPE_CHECKING:``, so a deletion that
    leaves its imports unread can drop them in the next stage.
    """

    bound_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ModuleImportMutation, ...]:
        source_path = self.required_source_path(context, self.operation_key())
        still_read = ModuleSymbolTable.indexed(context, source_path).referenced_names_excluding((), self.bound_names)
        if still_read:
            raise ValueError(
                f"{source_path!r} still reads import bindings "
                f"{tuple(sorted(still_read))!r}"
            )
        bound = tuple(
            ModuleImportScope.bound_in(
                context.module_nodes_by_file_path[source_path], self.bound_names
            )
        )
        unbound = set(self.bound_names).difference(
            name for _scope, names in bound for name in names
        )
        if unbound:
            raise ValueError(
                f"{source_path!r} has no import binding {tuple(sorted(unbound))!r}"
            )
        return tuple(
            ModuleImportMutation.remove_bound_names(
                file_path=source_path,
                names=names,
                scope=scope,
                rationale=self.rationale
                or f"Remove unread import bindings {names!r}.",
            )
            for scope, names in bound
        )
