"""Stratum 4 (morphisms): Quotient-oracle-verified Rung-5 algebraic morphisms via pycodify."""

from __future__ import annotations

from nominal_refactor_advisor.morphisms.algebraic_morphisms import (
    AlgebraicMorphism,
    C3ProviderFactorOperation,
    ChainFixpointOperation,
    CollapseHierarchyOperation,
    DeclarationNormalizeOperation,
    MoveModuleOperation,
    MovePackageOperation,
    MoveSymbolOperation,
    PolymorphicDescentOperation,
    QuotientMergeOperation,
    RenameMemberOperation,
    RenameSymbolOperation,
    apply_morphism_plan_to_disk,
    find_operation_by_verb,
    registered_operations,
    verify_morphism_plan,
)

__all__ = [
    "AlgebraicMorphism",
    "C3ProviderFactorOperation",
    "ChainFixpointOperation",
    "CollapseHierarchyOperation",
    "DeclarationNormalizeOperation",
    "MoveModuleOperation",
    "MovePackageOperation",
    "MoveSymbolOperation",
    "PolymorphicDescentOperation",
    "QuotientMergeOperation",
    "RenameMemberOperation",
    "RenameSymbolOperation",
    "apply_morphism_plan_to_disk",
    "find_operation_by_verb",
    "registered_operations",
    "verify_morphism_plan",
]
