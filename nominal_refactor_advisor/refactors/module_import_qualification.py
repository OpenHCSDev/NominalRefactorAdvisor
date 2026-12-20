"""Requalify import references to an explicitly chosen current provider."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.module_node_index import ModuleImportStatements
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.module_history import (
    _HistoryModuleRedirect,
    _MovedProviderBindings,
)
from nominal_refactor_advisor.refactors.module_move_redirects import (
    FilesReachingModule,
    _ImportedModuleAlias,
)


@dataclass(frozen=True, kw_only=True)
class QualifiedImportNamespaceRedirect(_HistoryModuleRedirect):
    """Match the declared reference spelling, not a fabricated old provider."""

    reference_namespace: str

    def _validate_consumer_edits(
        self, context: CodemodSelectorContext, *, excluded_paths: frozenset[str]
    ) -> None:
        super()._validate_consumer_edits(context, excluded_paths=excluded_paths)
        for source_file, parsed in FilesReachingModule(context, self.reference_namespace):
            if source_file.file_path in excluded_paths:
                continue
            for statement in parsed.fact(ModuleImportStatements).imports:
                if not isinstance(statement, ast.Import):
                    continue
                for alias in statement.names:
                    if alias.name != self.reference_namespace:
                        continue
                    if _ImportedModuleAlias.for_source(alias, self.reference_namespace) is None:
                        raise NeedsInput(
                            f"{source_file.file_path}:{statement.lineno}: importing "
                            f"{self.reference_namespace!r} binds its package head, not the "
                            "selected module object; requalification needs a source-level "
                            "package-binding change, not a partial member-read rewrite",
                            NeededInput.SOURCE_CHANGE,
                        )

    def source_module_name(self, import_graph: SourceModuleImportGraph) -> str:
        del import_graph
        return self.reference_namespace


@dataclass(frozen=True, kw_only=True)
class RequalifyModuleImportsOperation(RepositorySourceReprovedOperation):
    """Correct import references through an explicitly chosen provider module.

    The target names the current provider; source_namespace names the imports
    the caller intends to correct. An unindexed old namespace remains unresolved,
    not certified absent or identical to the provider. This declares a binding
    cutover, not arbitrary initialization or runtime identity equivalence.
    """

    source_namespace: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        if not all(part.isidentifier() for part in self.source_namespace.split(".")):
            raise ValueError("source_namespace must be an absolute Python module name")
        provider_path = self.required_source_path(snapshot, self.operation_key())
        provider = snapshot.parsed_module_for_source_path(provider_path)
        graph = snapshot.module_import_graph
        canonical = graph.required_module_name_for_file_path(provider_path)
        # Selecting a file must not hide another owner of its import identity.
        graph.unique_source_file_for_module_name(canonical)
        if self.source_namespace == canonical:
            return ()
        original = graph.unique_source_file_for_module_name(self.source_namespace)
        if original is not None and original.file_path != provider_path:
            raise ValueError(
                f"Import namespace {self.source_namespace!r} already has a different "
                f"indexed provider {original.file_path!r}; its binding needs an explicit cutover"
            )
        names = ModuleSymbolTable.from_parsed_module(provider).explicit_names
        return QualifiedImportNamespaceRedirect(
            source_path=provider_path,
            destinations=_MovedProviderBindings(names, names, provider_path),
            reader_path=provider_path,
            reader_bindings=names,
            home=canonical,
            reference_namespace=self.source_namespace,
        ).consumer_edits(snapshot, excluded_paths=frozenset((provider_path,)))
