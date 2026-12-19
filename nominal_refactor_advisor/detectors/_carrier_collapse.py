"""Proof-gated findings for collapsing flat fields into nominal carriers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.carrier_collapse import ClosedCarrierCollapseComponent
from nominal_refactor_advisor.carrier_expansion import DeclaredCarrierExpansionBuilder
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
    CompactRepositoryPublicExposureIndex,
)
from nominal_refactor_advisor.collection_algebra import (
    UniqueIdentityIndexAuthority,
)
from nominal_refactor_advisor.refactors.carrier_collapse import CarrierCollapseOperationABC, CollapseClosedParameterConveyorOperation, CollapseDeclaredCarrierExpansionOperation
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.models import (
    ParameterThreadMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.parameter_conveyor import (
    ClosedParameterConveyorComponentBuilder,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.product_flow import (
    CompactProductFlowModuleProjectionFamily,
)
from nominal_refactor_advisor.product_flow_authority import (
    CompactProductFlowRepository,
    ProductFlowRepository,
    SourceProductFlowRepository,
)
from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    high_confidence_certified_spec,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.refactor_concepts import SemanticCarrierConcept
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target


@ScanCache.cached_for_families(CompactProductFlowModuleProjectionFamily)
def _focused_carrier_class_indexes(
    all_modules: ParsedModuleSet,
) -> tuple[
    tuple[CompactModuleClassHeader, ...],
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactRepositoryPublicExposureIndex,
    dict[str, CompactModuleClassHeader],
]:
    headers = CompactModuleClassHeader.from_modules(all_modules.modules)
    class_index = CompactClassFamilyIndex.from_modules(all_modules.modules)
    class_resolver = CompactClassReferenceResolver.from_index(headers, class_index)
    public_exposure_index = CompactRepositoryPublicExposureIndex(headers)
    by_module_name = UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(
        headers,
        lambda projection: projection.module_name,
    )
    return (
        headers,
        class_index,
        class_resolver,
        public_exposure_index,
        by_module_name,
    )


@ScanCache.cached_for_families(CompactProductFlowModuleProjectionFamily)
def _focused_product_flow_repository(
    focused_modules: tuple[ParsedModule, ...],
    all_modules: ParsedModuleSet,
) -> CompactProductFlowRepository:
    with suspend_cyclic_gc():
        CollectedFamilyCacheContext.preload_family_batches(
            focused_modules, CompactProductFlowModuleProjectionFamily
        )
        (
            headers,
            class_index,
            class_resolver,
            public_exposure_index,
            by_module_name,
        ) = _focused_carrier_class_indexes(all_modules)
        repository = CompactProductFlowRepository(
            product_projections=tuple(
                item
                for module in focused_modules
                for item in collect_family_items(
                    module, CompactProductFlowModuleProjectionFamily
                )
            ),
            class_projections=headers,
        )
        repository.__dict__["class_index"] = class_index
        repository.__dict__["class_resolver"] = class_resolver
        repository.__dict__["public_exposure_index"] = public_exposure_index
        repository.__dict__["class_projections_by_module_name"] = by_module_name
        return repository


@ScanCache.cached_for_families(CompactProductFlowModuleProjectionFamily)
def _cached_focused_product_flow_modules(
    modules: ParsedModuleSet,
    target_names: frozenset[str],
    include_return_factories: bool,
) -> tuple[ParsedModule, ...]:
    selected_names = CompactProductFlowRepository.focused_module_names(
        class_index=CompactClassFamilyIndex.from_modules(modules.modules),
        bindings_by_mod=_header_import_bindings_by_module(modules),
        sources_by_mod={module.module_name: module.source for module in modules},
        target_names=target_names,
        include_return_factories=include_return_factories,
        parsed_by_mod={module.module_name: module for module in modules},
    )
    return tuple(module for module in modules if module.module_name in selected_names)


@ScanCache.cached_for_families(CompactProductFlowModuleProjectionFamily)
def _header_import_bindings_by_module(
    modules: ParsedModuleSet,
) -> dict[str, tuple[frozenset[str], dict[str, frozenset[str]]]]:
    headers = CompactModuleClassHeader.from_modules(modules.modules)
    resident = ResidentRepoStore.is_enabled()
    digest: str | None = None
    if resident:
        cache_dir = ParsedModule.first_family_cache_dir(modules.modules)
        digest = CompactModuleClassHeader.headers_content_digest(modules.modules, cache_dir)
        if digest is not None:
            cached: dict[str, tuple[frozenset[str], dict[str, frozenset[str]]]] | None = (
                ResidentRepoStore.get_module_class_headers("import_bindings", digest)
            )
            if cached is not None:
                return cached
    mod_names = frozenset(m.module_name for m in modules)
    bindings = CompactProductFlowRepository.import_bindings_from_headers(headers, mod_names)
    if digest is not None:
        ResidentRepoStore.put_module_class_headers("import_bindings", digest, bindings)
    return bindings


class CarrierCollapseCandidateDetector(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    SemanticCarrierConcept,
    CompactMultiProjectionCandidateDetector[ClosedCarrierCollapseComponent],
):
    """Share product-flow authority and finding assembly across collapse forms."""

    module_projection_families = (
        CompactProductFlowModuleProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    include_return_factories: ClassVar[bool] = False
    compact_shared_group_context_builder = staticmethod(
        CompactProductFlowRepository.from_projection_groups
    )

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        focused_names = (
            CompactProductFlowRepository.focused_module_names_from_class_projections(
                scope_context.class_projections,
                scope_context.class_index,
                scope_context.sources_by_mod,
                scope_context.target_module_names,
                include_return_factories=cls.include_return_factories,
            )
        )
        return {CompactProductFlowModuleProjectionFamily: focused_names}

    @classmethod
    def _focused_product_flow_modules(
        cls,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
        config: DetectorConfig | None = None,
    ) -> tuple[ParsedModule, ...]:
        del config
        target_names = frozenset(
            module.module_name for module in modules if includes_path(module.path)
        )
        if not target_names:
            return ()
        return _cached_focused_product_flow_modules(
            modules,
            target_names,
            cls.include_return_factories,
        )

    @classmethod
    def focused_prewarm_plan(
        cls,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> tuple[ParsedModuleSet, tuple[type[CollectedFamily], ...]] | None:
        focused = cls._focused_product_flow_modules(modules, includes_path)
        if not focused:
            return None
        return (
            ParsedModuleSet.of(focused),
            (CompactProductFlowModuleProjectionFamily,),
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        focused_modules = self._focused_product_flow_modules(
            modules, includes_path, config
        )
        if not focused_modules:
            return []
        repository = _focused_product_flow_repository(focused_modules, modules)
        return [
            finding
            for component in self._proven_components(repository)
            for finding in (self._finding_for_candidate(component),)
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]

    def _candidate_items(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        del config
        return self._proven_components(
            SourceProductFlowRepository.from_modules(tuple(modules))
        )

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        del projections_by_family, config
        return self._proven_components(
            ProductFlowRepository.require(context)
        )

    @abstractmethod
    def _proven_components(
        self,
        repository: ProductFlowRepository,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        raise NotImplementedError

    def _finding_for_candidate(
        self,
        component: ClosedCarrierCollapseComponent,
    ) -> RefactorFinding:
        authority = component.authority
        authority_location = SourceLocation(
            authority.file_path,
            authority.line,
            authority.class_symbol,
        )
        participant_locations = tuple(
            SourceLocation(
                participant.context.file_path,
                participant.declaration.line,
                participant.symbol,
            )
            for participant in component.participants
        )
        call_locations = tuple(
            SourceLocation(
                edge.resolved_call.context.file_path,
                edge.resolved_call.call.line,
                edge.resolved_call.context.owner_symbol,
            )
            for edge in component.edges
        )
        return self.build_finding(
            (
                f"`{authority.class_symbol}` is flattened across "
                f"{len(component.participants)} private participant(s) and "
                f"{len(call_locations)} complete call edge(s)."
            ),
            (authority_location, *participant_locations, *call_locations),
            authority_evidence=authority_location,
            metrics=ParameterThreadMetrics(
                function_count=len(component.participants),
                shared_parameter_count=len(authority.field_names),
                shared_parameter_names=authority.field_names,
            ),
        )

    @classmethod
    @abstractmethod
    def carrier_collapse_operation(
        cls,
        target: SourceRewriteTarget,
    ) -> CarrierCollapseOperationABC:
        raise NotImplementedError

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "carrier collapse requires source context",
                (NeededInput.PROOF,),
            )
        authority_location = finding.authority_evidence
        if authority_location is None:
            return self.rejected_evaluation(
                "carrier-collapse finding lacks authority evidence",
                (NeededInput.PROOF,),
            )
        try:
            authority_target = context.required_class_target_for_authority_evidence(
                authority_location
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        operation = type(self).carrier_collapse_operation(
            SourceRewriteTarget(target_id=authority_target.target_id)
        )
        recipe = (
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    "Replace the complete flat parameter component with its "
                    "existing nominal carrier."
                ),
            )
            .with_authority_claim(
                ast_target_authority_claim_from_target(
                    authority_target,
                    authority_kind=SemanticAuthorityKind.DATACLASS_SCHEMA,
                )
            )
            .with_operation(operation)
        )
        return self.executable_evaluation(recipe)


class ClosedParameterConveyorDetector(CarrierCollapseCandidateDetector):
    """Expose constructor-derived call families proven safe to collapse."""

    finding_spec = high_confidence_certified_spec(
        PatternId.AUTHORITATIVE_CONTEXT,
        "Closed parameter conveyor should use its existing nominal carrier",
        "A complete private call family repeatedly transports every field of one "
        "existing product authority while the product is already constructed at "
        "its roots. The proven component can carry that authority directly without "
        "preserving parallel flat parameters.",
        "one existing nominal carrier across the complete participating call family",
        "every product field is transported injectively through one closed call component",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.DATAFLOW_ROOT,
            ObservationTag.KEYWORD_MAPPING,
        ),
    )

    @classmethod
    def carrier_collapse_operation(
        cls,
        target: SourceRewriteTarget,
    ) -> CarrierCollapseOperationABC:
        return CollapseClosedParameterConveyorOperation(target=target)

    def _proven_components(
        self,
        repository: ProductFlowRepository,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        return ClosedParameterConveyorComponentBuilder(repository).proven_components()


class DeclaredCarrierExpansionDetector(CarrierCollapseCandidateDetector):
    """Expose declaration-typed field expansions proven safe to collapse."""

    include_return_factories = True

    finding_spec = high_confidence_certified_spec(
        PatternId.AUTHORITATIVE_CONTEXT,
        "Declared carrier expansion should preserve its nominal carrier",
        "A complete private call family expands every field of one product authority "
        "from a value whose declared result type already proves that carrier. The "
        "proven component can preserve the carrier through every call instead of "
        "recreating a parallel flat parameter surface.",
        "one declared nominal carrier across the complete participating call family",
        "every carrier field is projected injectively through one closed call component",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.DATAFLOW_ROOT,
            ObservationTag.KEYWORD_MAPPING,
        ),
    )

    @classmethod
    def carrier_collapse_operation(
        cls,
        target: SourceRewriteTarget,
    ) -> CarrierCollapseOperationABC:
        return CollapseDeclaredCarrierExpansionOperation(target=target)

    def _proven_components(
        self,
        repository: ProductFlowRepository,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        return DeclaredCarrierExpansionBuilder(repository).proven_components()
