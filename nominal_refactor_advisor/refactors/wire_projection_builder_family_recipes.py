"""Standalone finding-recipe synthesizers for wire/codec, projections, builders, rosters, mirrors, and safety."""

from __future__ import annotations

from dataclasses import replace

from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import MappingMetrics, RefactorFinding
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.class_base import (
    PartialSiblingCapabilityFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.collection_projection_property import (
    CollectionProjectionPropertyFamilyFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.declaration_reference import (
    DeclarationReferenceFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.erased_decode_record import (
    ErasedDecodeRecordFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    KeyedMirrorFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.inheritance_family_recipes import (
    _registered_detectors,
)
from nominal_refactor_advisor.refactors.repeated_builder import (
    RepeatedBuilderCallFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.repeated_literal_roster import (
    RepeatedLiteralRosterFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.repeated_module_expression import (
    RepeatedModuleExpressionFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.silent_exception_fallback import (
    SilentExceptionFallbackFindingRecipeSynthesizer,
)


class WireBoundaryCodecStandaloneSynthesizer(
    ErasedDecodeRecordFindingRecipeSynthesizer
):
    """Route wire-codec, hand-map, and boundary-decode findings through erased-decode-record synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "inline_wire_hand_map",
            "stringly_typed_wire_read",
            "family_member_flattened_to_builtin",
            "dropped_carrier_field",
            "misplaced_carrier_field",
            "literal_sentinel_coercion",
            "bare_primitive_unit_scope_conflation",
            "format_then_parse",
        )


class ProjectionAndSchemaStandaloneSynthesizer(
    CollectionProjectionPropertyFamilyFindingRecipeSynthesizer
):
    """Route projection, schema-accessor, and derived-query-surface findings through projection-property synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "projection_property_family",
            "projection_builder_authority",
            "structural_observation_projection",
            "schema_accessor_family",
            "derived_query_index_surface",
            "keyed_record_infrastructure",
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return super().evaluate_recipe_for_finding(finding, context)
        mapping_name = finding.metrics.plan_mapping_name
        source_name = finding.metrics.plan_source_name
        if mapping_name is None or source_name is None:
            return super().evaluate_recipe_for_finding(finding, context)
        if "." in mapping_name or "." not in finding.evidence[0].symbol:
            return super().evaluate_recipe_for_finding(finding, context)
        class_name = finding.evidence[0].symbol.rsplit(".", 1)[0]
        candidates = [part.strip() for part in source_name.split(",") if part.strip()]
        last_eval: FindingRecipeEvaluation | None = None
        for coll in candidates:
            adapted_metrics = MappingMetrics(
                mapping_site_count=finding.metrics.mapping_sites,
                field_count=len(finding.metrics.plan_field_names),
                mapping_name=f"{class_name}.{coll}",
                field_names=finding.metrics.plan_field_names,
                source_name=source_name,
                identity_field_names=finding.metrics.plan_identity_field_names,
            )
            ev = super().evaluate_recipe_for_finding(
                replace(finding, metrics=adapted_metrics), context
            )
            if ev.candidate_recipes:
                return ev
            last_eval = ev
        if last_eval is not None:
            return last_eval
        return super().evaluate_recipe_for_finding(finding, context)

class BuilderAndPipelineStandaloneSynthesizer(
    RepeatedBuilderCallFindingRecipeSynthesizer
):
    """Route builder, finding-spec, dict-assembly, and result-pipeline findings through repeated-builder synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "finding_assembly_pipeline",
            "finding_spec_build_boilerplate",
            "finding_spec_construction_boilerplate",
            "repeated_result_assembly_pipeline",
            "repeated_consumer_dict_assembly",
            "typed_candidate_cast_boilerplate",
        )


class RosterAndConstantMirrorStandaloneSynthesizer(
    RepeatedLiteralRosterFindingRecipeSynthesizer
):
    """Route dotted-roster, regex-bundle, CLI-mirror, and constant-mirror findings through literal-roster synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "dotted_class_roster",
            "repeated_local_regex_bundle",
            "regex_group_extractor_family",
            "generated_boundary_semantic_constant_mirror",
            "dataclass_namespace_cli_mirror",
            "environment_boolean_authority_drift",
        )


class StructuralMirrorAndShadowStandaloneSynthesizer(
    KeyedMirrorFindingRecipeSynthesizer
):
    """Route cross-module shadow, foreign-contract, and semantic-mirror findings through keyed-mirror synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "cross_module_axis_shadow_family",
            "parallel_foreign_contract",
            "mirrored_import_fallback",
            "semantic_mirror_without_descent",
            "semantic_witness_family",
            "static_typed_observation_detector",
        )


class RepeatedExpressionAndFoldStandaloneSynthesizer(
    RepeatedModuleExpressionFindingRecipeSynthesizer
):
    """Route fold, structural-record, retry-loop, and tuple-opacity findings through module-expression synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "accumulator_fold_family",
            "lambda_fold",
            "manual_structural_record_mechanics",
            "manual_tensor_nbytes",
            "repeated_oom_retry_loop",
            "tuple_index_semantic_opacity",
        )


class ExceptionAndPolicySafetyStandaloneSynthesizer(
    SilentExceptionFallbackFindingRecipeSynthesizer
):
    """Route silent-except, non-exception handler, policy-bypass, and context-manager findings through exception-fallback synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "silent_except_fallback_swallow",
            "non_exception_except_handler",
            "partial_policy_bypass",
            "borrowed_context_manager_entry",
        )


class NominalIdentityAndImportStandaloneSynthesizer(
    DeclarationReferenceFindingRecipeSynthesizer
):
    """Route module-name import, reflection-escape, explicit-ordering, and suitcase findings through declaration-reference synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "import_only_for_module_name",
            "nominal_reflection_escape",
            "nominal_instance_explicit_ordering",
            "dynamic_self_field_selection",
            "empty_literal_target_call",
            "subclass_import_suitcase",
        )


class FamilyAuthorityResidualStandaloneSynthesizer(
    PartialSiblingCapabilityFindingRecipeSynthesizer
):
    """Route residual fragmented-authority, implicit-contract, and sibling-escape findings through partial-sibling-capability synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "fragmented_family_authority",
            "implicit_self_contract_mixin",
            "catalog_installing_mixin_family",
            "single_site_family",
            "numbered_sibling",
            "structural_confusability",
            "dataclass_field_shadowed_by_descriptor",
            "stratum_boundary_violation",
        )
