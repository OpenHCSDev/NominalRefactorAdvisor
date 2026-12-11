"""Whole-module relocations proved together against one source state."""

from __future__ import annotations

from dataclasses import dataclass

from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardRule
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanDocumentSimulation,
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEditConflictError,
    SourceFileCreation,
    SourceFileDeletion,
    TextFileChange,
)
from nominal_refactor_advisor.refactors.module_consumer_files import ModuleConsumerFiles
from nominal_refactor_advisor.refactors.module_move import WholeModuleRelocationOperationABC
from nominal_refactor_advisor.semantic_descent import AuthorityClaim


@dataclass(frozen=True, kw_only=True)
class ModuleRelocationBatchOperation(RepositorySourceReprovedOperation):
    """Prove all relocations with their destination copies present at once.

    Each member still proves its placement, imported names, module-object reads,
    identity strings and import effects. Only physical edits to deleted originals
    disappear: their destination copies are separate consumers in this same state.
    The native compiler checks the combined imports and lexical scopes afterwards.
    """

    relocations: tuple[WholeModuleRelocationOperationABC, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(WholeModuleRelocationOperationABC)
    )

    def source_file_creations(
        self, context: CodemodSelectorContext
    ) -> tuple[SourceFileCreation, ...]:
        destinations = frozenset(move.destination_path for move in self.relocations)
        creations: dict[str, SourceFileCreation] = {}
        for move in self.relocations:
            for creation in move.source_file_creations(context):
                # A moved __init__.py owns its body; another member's empty
                # package scaffold is not a second declaration of that file.
                if creation.file_path in destinations and creation.file_path != move.destination_path:
                    continue
                previous = creations.get(creation.file_path)
                if previous is not None and previous.source != creation.source:
                    raise PhysicalSourceEditConflictError(
                        f"Relocations create different bodies for {creation.file_path!r}"
                    )
                creations[creation.file_path] = creation
        return tuple(creations.values())

    def source_file_deletions(
        self, context: CodemodSelectorContext
    ) -> tuple[SourceFileDeletion, ...]:
        return tuple(
            deletion
            for move in self.relocations
            for deletion in move.source_file_deletions(context)
        )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        ModuleConsumerFiles.in_context(snapshot).prepare(
            snapshot.module_import_graph.required_module_name_for_file_path(
                move.required_source_path(snapshot, move.operation_key())
            )
            for move in self.relocations
        )
        deleted = frozenset(
            deletion.file_path for deletion in self.source_file_deletions(snapshot)
        )
        return tuple(
            edit
            for move in self.relocations
            for edit in move.source_edits(snapshot)
            if edit.file_path not in deleted
        )

    def text_file_changes(
        self, context: CodemodSelectorContext
    ) -> tuple[TextFileChange, ...]:
        return tuple(
            change
            for move in self.relocations
            for change in move.text_file_changes(context)
        )

    def preflight_reports(
        self, context: CodemodSelectorContext
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        return tuple(
            report
            for move in self.relocations
            for report in move.preflight_reports(context)
        )

    def reproved_simulation_reports(
        self, simulation: CodemodPlanDocumentSimulation
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        return tuple(
            report
            for move in self.relocations
            for report in move.simulation_reports(simulation)
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return tuple(
            claim
            for move in self.relocations
            for claim in move.declared_authority_claims(context)
        )

    def current_source_architecture_guard_rules(
        self, context: CodemodSelectorContext
    ) -> tuple[ArchitectureGuardRule, ...]:
        return tuple(
            rule
            for move in self.relocations
            for rule in move.declared_architecture_guard_rules(context)
        )
