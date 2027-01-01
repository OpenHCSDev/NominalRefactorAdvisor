"""NominalRefactorAdvisor: TOSEM Paper 1 Rung-5 static analyzer and C3 quotient refactor engine."""

from __future__ import annotations

from python_introspect.program_graph import ProgramGraph, StratumSpec

from nominal_refactor_advisor.cli import analyze_path
from nominal_refactor_advisor.laws import StructuralLaw, evaluate_all_laws
from nominal_refactor_advisor.model import (
    FileEdit,
    Finding,
    MorphismPlan,
    SourceLocation,
)
from nominal_refactor_advisor.morphisms import (
    AddParamOperation,
    AlgebraicMorphism,
    C3ProviderFactorOperation,
    ChainFixpointOperation,
    CollapseHierarchyOperation,
    DeleteMemberOperation,
    DissolveDataLeafFamilyOperation,
    DissolveSingleOwnerOperation,
    DynamicNormalizeOperation,
    EliminateMetaAffixOperation,
    HoistRestatedPayloadOperation,
    MoveModuleOperation,
    MovePackageOperation,
    MoveSymbolOperation,
    PolymorphicDescentOperation,
    PromoteLocalImportsOperation,
    QuotientMergeOperation,
    RebaseClassOperation,
    RefactorRecipeOperation,
    RenameMemberOperation,
    RenameParamOperation,
    RenameSymbolOperation,
    ReplacePatternOperation,
    StripCargoCultRegistryOperation,
    apply_morphism_plan_to_disk,
    registered_operations,
    verify_morphism_plan,
)
from nominal_refactor_advisor.queries import (
    QueryResult,
    QueryVerb,
    registered_query_verbs,
)

__version__ = "0.2.0"

__all__ = [
    "AddParamOperation",
    "AlgebraicMorphism",
    "C3ProviderFactorOperation",
    "ChainFixpointOperation",
    "CollapseHierarchyOperation",
    "DeleteMemberOperation",
    "DissolveDataLeafFamilyOperation",
    "DissolveSingleOwnerOperation",
    "DynamicNormalizeOperation",
    "EliminateMetaAffixOperation",
    "FileEdit",
    "Finding",
    "HoistRestatedPayloadOperation",
    "MorphismPlan",
    "MoveModuleOperation",
    "MovePackageOperation",
    "MoveSymbolOperation",
    "PolymorphicDescentOperation",
    "ProgramGraph",
    "PromoteLocalImportsOperation",
    "QueryResult",
    "QueryVerb",
    "QuotientMergeOperation",
    "RebaseClassOperation",
    "RefactorRecipeOperation",
    "RenameMemberOperation",
    "RenameParamOperation",
    "RenameSymbolOperation",
    "ReplacePatternOperation",
    "SourceLocation",
    "StratumSpec",
    "StripCargoCultRegistryOperation",
    "StructuralLaw",
    "analyze_path",
    "apply_morphism_plan_to_disk",
    "evaluate_all_laws",
    "registered_operations",
    "registered_query_verbs",
    "verify_morphism_plan",
]
