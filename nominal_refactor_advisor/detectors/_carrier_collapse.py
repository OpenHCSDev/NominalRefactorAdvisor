"""Proof-gated findings for collapsing flat fields into nominal carriers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
    collect_family_items,
)
from nominal_refactor_advisor.carrier_collapse import ClosedCarrierCollapseComponent
from nominal_refactor_advisor.carrier_expansion import DeclaredCarrierExpansionBuilder
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.refactors.carrier_collapse import (
    CarrierCollapseFindingRecipeSynthesizer,
    CarrierCollapseOperationABC,
    CollapseClosedParameterConveyorOperation,
    CollapseDeclaredCarrierExpansionOperation,
)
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
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    high_confidence_certified_spec,
)


@ScanCache.cached
def _focused_product_flow_repository(
    focused_modules: tuple[ParsedModule, ...],
) -> CompactProductFlowRepository:
    return CompactProductFlowRepository.from_projection_groups(
        {
            CompactProductFlowModuleProjectionFamily: tuple(
                item
                for module in focused_modules
                for item in collect_family_items(
                    module, CompactProductFlowModuleProjectionFamily
                )
            ),
            CompactModuleClassProjectionFamily: tuple(
                item
                for module in focused_modules
                for item in collect_family_items(
                    module, CompactModuleClassProjectionFamily
                )
            ),
        }
    )


class CarrierCollapseCandidateDetector(
    CarrierCollapseFindingRecipeSynthesizer,
    CompactMultiProjectionCandidateDetector[ClosedCarrierCollapseComponent],
):
    """Share product-flow authority and finding assembly across collapse forms."""

    module_projection_families = (
        CompactProductFlowModuleProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(
        CompactProductFlowRepository.from_projection_groups
    )

    @staticmethod
    def _focused_product_flow_modules(
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> tuple[ParsedModule, ...]:
        mod_by_name = {module.module_name: module for module in modules}
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return ()
        target_names = frozenset(module.module_name for module in target_modules)
        target_symbols: set[str] = set()
        for module in target_modules:
            for node in ast.walk(module.module):
                if isinstance(node, ast.ClassDef):
                    has_fields = sum(
                        1
                        for stmt in node.body
                        if isinstance(stmt, ast.AnnAssign)
                        and isinstance(stmt.target, ast.Name)
                    ) >= 2 or any(
                        isinstance(stmt, ast.FunctionDef)
                        and stmt.name == "__init__"
                        and len(stmt.args.args) + len(stmt.args.kwonlyargs) >= 3
                        for stmt in node.body
                    )
                    if has_fields:
                        target_symbols.add(node.name)
                elif (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name.startswith("_")
                    and not (node.name.startswith("__") and node.name.endswith("__"))
                ):
                    target_symbols.add(node.name)

        def direct_imports(module: ParsedModule) -> set[str]:
            imported: set[str] = set()
            for statement in module.module.body:
                if isinstance(statement, ast.ImportFrom):
                    resolved = (
                        module.module_path_identity.resolve_import_from_module(
                            imported_module=statement.module,
                            level=statement.level,
                        )
                    )
                    if resolved:
                        imported.add(resolved)
                        for alias in statement.names:
                            candidate = f"{resolved}.{alias.name}"
                            if candidate in mod_by_name:
                                imported.add(candidate)
                elif isinstance(statement, ast.Import):
                    for alias in statement.names:
                        if alias.name in mod_by_name:
                            imported.add(alias.name)
            return imported

        selected_names: set[str] = set(target_names)
        for module in target_modules:
            selected_names.update(direct_imports(module) & mod_by_name.keys())
        if target_symbols:
            for module in modules:
                if module.module_name in selected_names:
                    continue
                if (direct_imports(module) & target_names) and any(
                    symbol in module.source for symbol in target_symbols
                ):
                    selected_names.add(module.module_name)
        return tuple(
            module for module in modules if module.module_name in selected_names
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
        del config
        focused_modules = self._focused_product_flow_modules(modules, includes_path)
        if not focused_modules:
            return []
        repository = _focused_product_flow_repository(focused_modules)
        return [
            self._finding_for_candidate(component)
            for component in self._proven_components(repository)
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
