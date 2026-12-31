"""Stratum 3 (laws): TOSEM Paper 1 Rung-5 structural laws over ProgramGraph."""

from __future__ import annotations

from nominal_refactor_advisor.laws.structural_laws import (
    BroadExceptionSwallowLaw,
    C3CrossingProductLaw,
    CallableSlotErasureLaw,
    DataclassFieldOrderLaw,
    DeadNominalClassLaw,
    DormantAbstractMethodLaw,
    DuplicateNominalClassLaw,
    DynamicClassFactoryLaw,
    ForeignTypeSwitchLaw,
    HorizontalC3ConflictLaw,
    OwnFamilyTypeTestLaw,
    RoutedForwardingWrapperLaw,
    SemanticMirrorCarrierLaw,
    ShadowDeclaredFamilySideTableLaw,
    SharedMemberDuplicationLaw,
    SingleConsumerHierarchyLaw,
    StaleMemberReadLaw,
    StratumDependencyViolationLaw,
    StructuralLaw,
    evaluate_all_laws,
)

__all__ = [
    "BroadExceptionSwallowLaw",
    "C3CrossingProductLaw",
    "CallableSlotErasureLaw",
    "DataclassFieldOrderLaw",
    "DeadNominalClassLaw",
    "DormantAbstractMethodLaw",
    "DuplicateNominalClassLaw",
    "DynamicClassFactoryLaw",
    "ForeignTypeSwitchLaw",
    "HorizontalC3ConflictLaw",
    "OwnFamilyTypeTestLaw",
    "RoutedForwardingWrapperLaw",
    "SemanticMirrorCarrierLaw",
    "ShadowDeclaredFamilySideTableLaw",
    "SharedMemberDuplicationLaw",
    "SingleConsumerHierarchyLaw",
    "StaleMemberReadLaw",
    "StratumDependencyViolationLaw",
    "StructuralLaw",
    "evaluate_all_laws",
]
