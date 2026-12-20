"""Requalify import references to an explicitly chosen current provider."""

from __future__ import annotations

from dataclasses import dataclass

from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.refactors.module_history import (
    _HistoryModuleRedirect,
    _MovedProviderBindings,
)


@dataclass(frozen=True, kw_only=True)
class QualifiedImportNamespaceRedirect(_HistoryModuleRedirect):
    """Match the declared reference spelling, not a fabricated old provider."""

    reference_namespace: str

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
