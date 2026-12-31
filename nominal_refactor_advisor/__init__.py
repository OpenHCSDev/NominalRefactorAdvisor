"""NominalRefactorAdvisor: TOSEM Paper 1 Rung-5 static analyzer and C3 quotient refactor engine."""

from __future__ import annotations

from nominal_refactor_advisor.cli import analyze_path
from nominal_refactor_advisor.graph import ProgramGraph
from nominal_refactor_advisor.laws import StructuralLaw, evaluate_all_laws
from nominal_refactor_advisor.model import (
    AdvisorySeverity,
    BlockingSeverity,
    FileEdit,
    Finding,
    FindingSeverity,
    MorphismPlan,
    RefactorRecipeOperation,
    SourceLocation,
    StrataPolicy,
    StratumSpec,
)
from nominal_refactor_advisor.morphisms import (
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
    "AdvisorySeverity",
    "AlgebraicMorphism",
    "BlockingSeverity",
    "C3ProviderFactorOperation",
    "ChainFixpointOperation",
    "CollapseHierarchyOperation",
    "DeclarationNormalizeOperation",
    "FileEdit",
    "Finding",
    "FindingSeverity",
    "MorphismPlan",
    "MoveModuleOperation",
    "MovePackageOperation",
    "MoveSymbolOperation",
    "PolymorphicDescentOperation",
    "ProgramGraph",
    "QueryResult",
    "QueryVerb",
    "QuotientMergeOperation",
    "RefactorRecipeOperation",
    "RenameMemberOperation",
    "RenameSymbolOperation",
    "SourceLocation",
    "StrataPolicy",
    "StratumSpec",
    "StructuralLaw",
    "analyze_path",
    "apply_morphism_plan_to_disk",
    "evaluate_all_laws",
    "registered_operations",
    "registered_query_verbs",
    "verify_morphism_plan",
]
