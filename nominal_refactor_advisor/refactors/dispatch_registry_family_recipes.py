"""Standalone finding-recipe synthesizers for dispatch, facades, wrappers, type tests, and registries."""

from __future__ import annotations

from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.refactors.constant_subtype_answer import (
    ConstantSubtypeAnswerFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.dispatch_polymorphism import (
    LiteralDispatchFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.inheritance_family_recipes import (
    _registered_detectors,
)
from nominal_refactor_advisor.refactors.owned_single_dispatch import (
    OwnedSingleDispatchFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.restated_fact_recipes import (
    ForwarderInlineFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.subclass_lookup_family import (
    SubclassLookupFamilyFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    OwnTypeTestFindingRecipeSynthesizer,
)


class OwnedDispatchStandaloneSynthesizer(OwnedSingleDispatchFindingRecipeSynthesizer):
    """Route concrete-type / closed-axis / trampoline dispatch findings through owned single-dispatch synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "repeated_concrete_type_case_analysis",
            "residual_closed_axis_branching",
            "residual_closed_axis_indirection",
            "church_encoded_dispatch",
            "dispatch_trampoline_method",
            "predicate_selected_concrete_family",
        )


class TypeTestGuardStandaloneSynthesizer(OwnTypeTestFindingRecipeSynthesizer):
    """Route concrete type-guard and union-contract findings through owned type-test dispatch synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "exact_type_guard_inheritance_retreat",
            "concrete_type_union_contract",
            "concrete_config_field_probe",
            "registered_union_surface",
        )


class LiteralAndTableDispatchStandaloneSynthesizer(
    LiteralDispatchFindingRecipeSynthesizer
):
    """Route handler-table, enum-metadata, and parallel keyed-table findings through literal dispatch synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "kind_keyed_handler_table",
            "enum_metadata_table",
            "parallel_keyed_axis_family",
            "parallel_keyed_table_and_family",
            "repeated_keyed_family",
        )


class RegistryAndLookupStandaloneSynthesizer(
    SubclassLookupFamilyFindingRecipeSynthesizer
):
    """Route type-registry and reflective nominal-lookup findings through subclass-lookup synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "injective_type_registry",
            "non_injective_type_registry",
            "formal_boundary_external_string_registry_mirror",
            "registry_projection_policy_authority",
            "registry_projection_surface",
            "string_backed_reflective_nominal_lookup",
        )


class WrapperAndDelegatorInlineStandaloneSynthesizer(
    ForwarderInlineFindingRecipeSynthesizer
):
    """Route delegator, wrapper, bridge, and trampoline findings through forwarder-inline synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "guarded_delegator_spec",
            "derived_wrapper_spec_shadow",
            "scoped_shape_wrapper",
            "runtime_namespace_bridge",
            "iterated_absence_wrapper",
            "optional_field_trampoline",
        )


class ConstantDiscriminantStandaloneSynthesizer(
    ConstantSubtypeAnswerFindingRecipeSynthesizer
):
    """Route fiber-tag, ClassVar discriminant, capability-patch, and reflective-self findings through constant-subtype synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "manual_fiber_tag",
            "base_classvar_discriminant_or_noop_optout",
            "boolean_capability_patch",
            "reflective_self_attribute_escape",
        )
