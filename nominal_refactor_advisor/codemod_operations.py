"""Core declarations for composable codemod operations."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import (
    ClassVar,
    TYPE_CHECKING,
)

from metaclass_registry import AutoRegisterMeta, LazyDiscoveryDict, RegistryConfig

from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardRule
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    DiscriminatedPayloadRecord,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewritePlanItem
from nominal_refactor_advisor.codemod_semantics import CodemodSourceDependencyScope
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceEditOrigin,
    SourceFileCreation,
    SourceFileDeletion,
    TextFileChange,
)
from nominal_refactor_advisor.registry_identity import (
    suffix_trimmed_class_name_registry_key,
)
from nominal_refactor_advisor.semantic_descent import AuthorityClaim
from nominal_refactor_advisor.source_index import (
    AstTargetDigest,
    AstTargetNode,
)


if TYPE_CHECKING:
    from nominal_refactor_advisor.codemod_runtime import CodemodPlanDocumentSimulation


@dataclass(frozen=True, kw_only=True)
class RefactorRecipeOperation(
    SourceRewritePlanItem,
    DiscriminatedPayloadRecord,
    metaclass=AutoRegisterMeta,
):
    """Agent-authored codemod operation compiled through source-index geometry.

    The registry imports every module of the refactors package on its first read,
    so an operation's membership never depends on an importer loading its module.
    """

    __registry_config__ = RegistryConfig(
        registry_dict=LazyDiscoveryDict(),
        key_attribute="operation_key_value",
        key_extractor=suffix_trimmed_class_name_registry_key,
        skip_if_no_key=True,
        registry_name="codemod operation",
        discovery_package=f"{__package__}.refactors",
    )
    registry_key_suffix: ClassVar[str] = "Operation"
    operation_key_value: ClassVar[str]
    discriminator_field_name: ClassVar[str] = "operation"
    discriminator_label: ClassVar[str] = "recipe operation"
    omit_none_payload_values: ClassVar[bool] = True
    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = (
        CodemodSourceDependencyScope.EXPLICIT_TARGETS
    )

    def resolve_for_context(
        self,
        context: CodemodSelectorContext,
    ) -> RefactorRecipeOperation:
        """Bind automatic choices to this stage's source state before planning edits."""
        del context
        return self

    def simulation_reports(
        self,
        simulation: CodemodPlanDocumentSimulation,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        """Inspect declared relations against the complete rendered document."""
        return ()

    @classmethod
    def operation_key(cls) -> str:
        return cls.operation_key_value

    @classmethod
    def discriminator_key(cls) -> str:
        return cls.operation_key()

    @abstractmethod
    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        raise NotImplementedError

    def originated_edits(
        self,
        context: CodemodSelectorContext,
        *,
        recipe_id: str,
        plan_item_index: int,
    ) -> tuple[NominalSourceEdit, ...]:
        origin = SourceEditOrigin(
            recipe_id=recipe_id,
            plan_item_declaration=type(self).__name__,
            plan_item_index=plan_item_index,
        )
        try:
            edits = self.source_edits(context)
        except ValueError as error:
            rationale_note = f", rationale={self.rationale!r}" if self.rationale else ""
            raise ValueError(
                f"recipe {recipe_id!r} op[{plan_item_index}] "
                f"({type(self).__name__}{rationale_note}): {error}"
            ) from error
        return tuple(edit.with_origin(origin) for edit in edits)

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        del context
        return ()

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        del context
        return ()

    def source_file_deletions(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileDeletion, ...]:
        del context
        return ()

    def text_file_changes(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[TextFileChange, ...]:
        """Edits of files outside the Python source index this operation keeps true."""

        del context
        return ()

    def created_source_paths(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[str, ...]:
        return tuple(
            creation.file_path for creation in self.source_file_creations(context)
        )

    def declared_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        """Derive authority claims established by this operation."""

        del context
        return ()

    def declared_architecture_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        """Derive post-refactor invariants established by this operation."""

        del context
        return ()

    def required_source_path(
        self,
        context: CodemodSelectorContext,
        operation_name: str,
    ) -> str:
        if self.target.file_path is None:
            raise ValueError(f"{operation_name} requires file_path")
        return self.target.required_file_path(context.source_index)

    def required_import_mutations(
        self,
        source_path: str,
        *,
        import_source: str,
        default_rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        return (
            ModuleImportMutation.from_source(
                file_path=source_path,
                import_source=import_source,
                rationale=self.rationale_text(default_rationale),
            ),
        )

    def target_digest(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[str, AstTargetDigest]:
        target_identifier = self.target.required_target_id(context.source_index)
        return target_identifier, context.source_index.target_by_id[target_identifier]

    def target_node_from_context(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[str, AstTargetDigest, AstTargetNode]:
        return context.target_node_for_rewrite_target(self.target)


    def factoring_follow_ups(
        self,
        *,
        net_loc_delta: int,
        classes_delta: int,
    ) -> tuple[str, ...]:
        """Next-step factoring guidance when an operation prepares structure rather than deleting LOC."""
        _ = (net_loc_delta, classes_delta)
        return ()


@dataclass(frozen=True, kw_only=True)
class SourcePayloadOperation(RefactorRecipeOperation):
    """Recipe operation whose declaration owns required Python source text."""

    source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
