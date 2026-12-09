from __future__ import annotations

import ast
from abc import abstractmethod
from dataclasses import dataclass
from collections.abc import Sequence
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import LoadContextProbe
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_architecture_guards import (
    ArchitectureGuardRule,
    ForbiddenAttributeArchitectureGuardConstraint,
    ForbiddenCallArchitectureGuardConstraint,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
    SourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import (
    SelectionCountExpectation,
    SelectionCountPayloadValueCodec,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_semantics import CodemodSourceDependencyScope
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceSpanDeletion,
)
from nominal_refactor_advisor.codemod_statement_source import AssignmentDeletionSource
from nominal_refactor_advisor.codemod_target_selectors import (
    CodemodTargetSelector,
    SourceIndexTargetSelector,
    TargetSetExpressionSelector,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactor_concepts import DeadPrivateFunctionConcept
from nominal_refactor_advisor.refactors.import_pruning import (
    prune_imports_for_removed_statements,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.registry_identity import (
    INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES,
)
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.value_expression import CompactValueExpression


@dataclass(frozen=True, kw_only=True)
class AssignmentDeletionOperationABC(SourceReprovedOperation):
    """Explicit removal of selected assignments, including their evaluations."""

    assignment_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def __post_init__(self) -> None:
        operation_key = self.operation_key()
        if not self.assignment_names:
            raise ValueError(f"{operation_key} requires assignment_names")
        if any(not name or not name.isidentifier() for name in self.assignment_names):
            raise ValueError(f"{operation_key} requires Python identifier names")
        if len(set(self.assignment_names)) != len(self.assignment_names):
            raise ValueError(f"{operation_key} requires unique assignment_names")

    @abstractmethod
    def source_authority(
        self, snapshot: CodemodSourceSnapshot
    ) -> AssignmentDeletionSource:
        raise NotImplementedError

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        authority = self.source_authority(snapshot)
        return authority.physical_edits(
            file_path=authority.file_path,
            replacements=authority.replacements(self.assignment_names),
            rationale=self.rationale
            or f"Remove assignments {self.assignment_names!r} and their evaluations.",
        )


@dataclass(frozen=True, kw_only=True)
class NamedScopeAssignmentDeletionOperationABC(AssignmentDeletionOperationABC):
    """Resolve a named scope using the leaf's existing AST-kind declaration."""

    @property
    @abstractmethod
    def scope_kind(self) -> AstTargetNodeKind:
        raise NotImplementedError

    def source_authority(
        self, snapshot: CodemodSourceSnapshot
    ) -> AssignmentDeletionSource:
        _identifier, target, node = self.target_node_from_context(snapshot)
        if not self.scope_kind.accepts(node):
            raise ValueError(
                f"Target {target.qualname!r} is not a {self.scope_kind.value} definition"
            )
        return AssignmentDeletionSource(
            source=snapshot.sources_by_file_path[target.file_path],
            node=node,
            file_path=target.file_path,
        )


@dataclass(frozen=True, kw_only=True)
class DeleteClassAssignmentsOperation(NamedScopeAssignmentDeletionOperationABC):
    """Explicitly delete complete class-level assignment statements."""

    scope_kind = AstTargetNodeKind.CLASS


@dataclass(frozen=True, kw_only=True)
class DeleteFunctionAssignmentsOperation(NamedScopeAssignmentDeletionOperationABC):
    """Explicitly delete direct function assignments and their evaluations."""

    scope_kind = AstTargetNodeKind.FUNCTION


@dataclass(frozen=True, kw_only=True)
class DeleteInheritedAutoRegisterConfigurationOperation(
    RepositorySourceReprovedOperation
):
    """Delete only configuration currently proved identical to an inherited value."""

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _target_id, target, node = self.target_node_from_context(snapshot)
        if not isinstance(node, ast.ClassDef):
            raise ValueError("Inherited AutoRegister configuration requires a class")
        class_index = CompactClassFamilyIndex.from_modules(snapshot.parsed_modules)
        class_symbol = class_index.symbol_for(
            file_path=target.file_path,
            qualname=target.qualname,
        )
        indexed_class = (
            None if class_symbol is None else class_index.class_for(class_symbol)
        )
        if indexed_class is None or not indexed_class.declares_autoregister_meta:
            raise ValueError(
                "Target no longer declares an AutoRegisterMeta family authority"
            )
        repeated_names = class_index.assignments_repeated_from_ancestors(
            indexed_class.symbol,
            INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES,
        )
        if not repeated_names:
            raise ValueError(
                "Target has no AutoRegister configuration repeated from an ancestor"
            )
        return DeleteClassAssignmentsOperation(
            target=SourceRewriteTarget(target_id=target.target_id),
            assignment_names=repeated_names,
            rationale=self.rationale,
        ).source_edits(snapshot)


@dataclass(frozen=True, kw_only=True)
class DeleteModuleAssignmentsOperation(AssignmentDeletionOperationABC):
    """Delete named module-level assignment statements."""

    def source_authority(
        self, snapshot: CodemodSourceSnapshot
    ) -> AssignmentDeletionSource:
        source_path = self.required_source_path(
            snapshot,
            "delete_module_assignments",
        )
        module = snapshot.module_nodes_by_file_path[source_path]
        return AssignmentDeletionSource(
            source=snapshot.sources_by_file_path[source_path],
            node=module,
            file_path=source_path,
        )


def deleted_targets_with_their_imports(
    context: CodemodSelectorContext,
    target_ids: Sequence[str],
    *,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    """Delete each source-index target and every import only those targets read."""

    deletions: list[NominalSourceEdit] = []
    removed: list[tuple[str, ast.AST]] = []
    for target_id in target_ids:
        digest = context.source_index.target_by_id[target_id]
        deletions.append(
            SourceSpanDeletion.for_statement(
                context,
                digest,
                rationale=rationale or f"Delete target {digest.qualname!r}.",
            )
        )
        removed.append((digest.file_path, context.ast_target_nodes_by_id[target_id]))
    return (
        *deletions,
        *prune_imports_for_removed_statements(
            context.execution_snapshot(),
            removed,
            rationale_for_name=lambda bound_name: (
                f"Remove import {bound_name!r} whose only reader was deleted."
            ),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class TargetDeletionOperationABC(RefactorRecipeOperation):
    """Shared target deletion with leaf-owned residual-use policy."""

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        target_identifier = self.target.required_target_id(context.source_index)
        return deleted_targets_with_their_imports(
            context, (target_identifier,), rationale=self.rationale
        )

    def declared_architecture_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        return self.deletion_guard_rules(context)

    @abstractmethod
    def deletion_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        """Return the residual-use policy owned by the concrete deletion."""

        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class DeleteTargetOperation(TargetDeletionOperationABC):
    """Delete one source-index target without adding a residual-use policy."""

    def deletion_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        del context
        return ()


@dataclass(frozen=True, kw_only=True)
class EraseDeadCompatibilityOperation(TargetDeletionOperationABC):
    """Delete one obsolete target and forbid its residual repository uses."""

    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = (
        CodemodSourceDependencyScope.REPOSITORY
    )
    forbidden_attribute_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )
    forbidden_call_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )

    def deletion_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        _target_identifier, target = self.target_digest(context)
        call_names = self.forbidden_call_names or (
            target.qualname.rsplit(".", maxsplit=1)[-1],
        )
        reason = (
            self.rationale
            or "Erase the dead compatibility path and reject residual uses."
        )
        return (
            ArchitectureGuardRule(
                rule_id=f"{target.qualname}-no-residual-compatibility-uses",
                constraints=tuple(
                    constraint
                    for constraint in (
                        ForbiddenAttributeArchitectureGuardConstraint(
                            self.forbidden_attribute_names
                        ),
                        ForbiddenCallArchitectureGuardConstraint(call_names),
                    )
                    if constraint.names
                ),
                reason=reason,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class SelectedTargetsOperation(RefactorRecipeOperation):
    """Operation base whose target set comes from a registered selector."""

    selector: CodemodTargetSelector = codemod_payload_field(
        PayloadRecordValueCodec(CodemodTargetSelector)
    )
    selection_count: SelectionCountExpectation = codemod_payload_field(
        SelectionCountPayloadValueCodec(),
        default_factory=SelectionCountExpectation,
    )

    def selected_target_ids(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[str, ...]:
        target_ids = self.selector.target_ids(context)
        self.selection_count.require_actual_count(len(target_ids))
        return target_ids


@dataclass(frozen=True, kw_only=True)
class DeleteSelectedTargetsOperation(SelectedTargetsOperation):
    """Delete every source-index target selected by a registered selector."""

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        return deleted_targets_with_their_imports(
            context, self.selected_target_ids(context), rationale=self.rationale
        )


class _PrivateHelperReferenceProbe(ast.NodeVisitor):
    """Verify whether any private helper name is still referenced anywhere in a snapshot."""

    def __init__(self, target_names: frozenset[str]) -> None:
        self._target_names = target_names
        self.referenced: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._target_names and LoadContextProbe.is_load_context(node.ctx):
            self.referenced.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._target_names:
            self.referenced.add(node.attr)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name in self._target_names:
                self.referenced.add(alias.name)

    def visit_Constant(self, node: ast.Constant) -> None:
        text = CompactValueExpression.project(node).constant_string
        if text is not None and text in self._target_names:
            self.referenced.add(text)


class DeadPrivateFunctionFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    DeadPrivateFunctionConcept,
):
    """Synthesize `DeleteTargetOperation` for every unreferenced top-level private
    helper verified dead across the full snapshot (including `--context-root`)."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "deleting unreferenced private helpers requires full source context",
                (NeededInput.PROOF,),
            )
        if not finding.evidence:
            return self.rejected_evaluation(
                "dead private function finding carries no target evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        candidates: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for evidence in finding.evidence:
            name = evidence.symbol
            if not name.startswith("_") or (
                name.startswith("__") and name.endswith("__")
            ):
                return self.rejected_evaluation(
                    f"target `{name}` is not a private top-level helper",
                    (NeededInput.PROOF,),
                )
            key = (evidence.file_path, name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            candidates.append((evidence.file_path, name))

        candidate_names = frozenset(name for _, name in candidates)
        probe = _PrivateHelperReferenceProbe(candidate_names)
        for module in snapshot.module_nodes_by_file_path.values():
            probe.visit(module)
        if probe.referenced:
            live = ", ".join(sorted(probe.referenced))
            return self.rejected_evaluation(
                f"private helper(s) still referenced across full snapshot context: {live}",
                (NeededInput.PROOF,),
            )

        names_by_file: dict[str, list[str]] = {}
        for file_path, name in candidates:
            names_by_file.setdefault(file_path, []).append(name)
        selector = TargetSetExpressionSelector(
            include=tuple(
                SourceIndexTargetSelector(
                    node_kinds=(AstTargetNodeKind.FUNCTION,),
                    file_paths=(file_path,),
                    qualnames=tuple(names),
                )
                for file_path, names in names_by_file.items()
            )
        )
        selected = selector.target_ids(context)
        if len(selected) != len(candidates) or any(
            snapshot.source_index.target_by_id[target_id].decorators
            for target_id in selected
        ):
            return self.rejected_evaluation(
                "every target must be one undecorated top-level function: "
                + ", ".join(f"`{name}`" for _, name in candidates),
                (NeededInput.PROOF,),
            )
        recipe = RefactorRecipe(
            recipe_id=f"delete-dead-private-function-{finding.stable_id}",
            reason=f"Delete unreferenced private helper(s) in {finding.evidence[0].file_path}",
            operations=(
                DeleteSelectedTargetsOperation(
                    selector=selector,
                    selection_count=SelectionCountExpectation(exact=len(candidates)),
                    rationale="Delete unreferenced private helper(s): "
                    + ", ".join(f"`{name}`" for _, name in candidates)
                    + ".",
                ),
            ),
        )
        return self.executable_evaluation(recipe)
