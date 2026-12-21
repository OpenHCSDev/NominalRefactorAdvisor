from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
from abc import ABC
from typing import ClassVar
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.registry_identity import class_name_registry_key
from nominal_refactor_advisor.semantic_match import loaded_nominal_descendants
from nominal_refactor_advisor.stage_proof import RescannedStages, StageProof

class RefactorConcept(ABC):
    """Nominal refactor semantics inherited by executable declarations."""
    stage_proof: ClassVar[type[StageProof]] = RescannedStages
    search_nice: ClassVar[int] = 15
    @classmethod
    def concept_key(cls) -> str: return class_name_registry_key(cls.__name__.removesuffix('Concept'), cls)
    @classmethod
    def trajectory_depth(cls, target_count: int, declared: int) -> int:
        """The stage budget a goal run proves within; the declared one by default."""
        return declared
    @classmethod
    def declaration_types(cls) -> tuple[type[RefactorConcept], ...]:
        """Return pure concept declarations without cataloging execution classes."""
        descendants = frozenset(loaded_nominal_descendants(cls))
        declarations: set[type[RefactorConcept]] = {cls}
        while True:
            if not (discovered := {candidate for candidate in descendants if candidate not in declarations and all((base in declarations for base in candidate.__bases__))}): break
            declarations.update(discovered)
        declarations_by_key = UniqueIdentityIndexAuthority.declarations_by_handle(declarations, lambda declaration: declaration.concept_key())
        return tuple((declarations_by_key[key] for key in sorted(declarations_by_key)))
    @classmethod
    def declaration_for_key(cls, key: str) -> type[RefactorConcept]:
        """Resolve one exact declaration from the declaration-derived key view."""
        declarations_by_key = UniqueIdentityIndexAuthority.declarations_by_handle(cls.declaration_types(), lambda declaration: declaration.concept_key())
        try:
            return declarations_by_key[key]
        except KeyError as error:
            raise ValueError(f'Unknown refactor concept {key!r}') from error
    @classmethod
    def leaf_concept_for_declaration(cls, declaration_type: type[RefactorConcept]) -> type[RefactorConcept]:
        concepts = tuple((concept for concept in cls.declaration_types() if issubclass(declaration_type, concept)))
        if len((leaves := tuple((concept for concept in concepts if not any((other is not concept and issubclass(other, concept) for other in concepts)))))) != 1:
            raise TypeError(f'{declaration_type.__name__} must inherit exactly one leaf RefactorConcept')
        return leaves[0]

NominalBoundaryConcept = declare_member('NominalBoundaryConcept', (RefactorConcept,))
SemanticCarrierConcept = declare_member('SemanticCarrierConcept', (NominalBoundaryConcept,))
ConstructorKwargCollapseConcept = declare_member('ConstructorKwargCollapseConcept', (SemanticCarrierConcept,))
ConstructorKwargCarrierProjectionConcept = declare_member('ConstructorKwargCarrierProjectionConcept', (ConstructorKwargCollapseConcept,))
DataclassPayloadProjectionConcept = declare_member('DataclassPayloadProjectionConcept', (SemanticCarrierConcept,))
DerivedProjectionConcept = declare_member('DerivedProjectionConcept', (NominalBoundaryConcept,))
ClassFamilyAuthorityConcept = declare_member('ClassFamilyAuthorityConcept', (NominalBoundaryConcept,))
AutoRegisterConcept = declare_member('AutoRegisterConcept', (ClassFamilyAuthorityConcept,))
AutoRegisterClassRegistryConcept = declare_member('AutoRegisterClassRegistryConcept', (AutoRegisterConcept,))
AutoRegisterMroOrderingConcept = declare_member('AutoRegisterMroOrderingConcept', (AutoRegisterConcept,))
ClassBodyCompositionConcept = declare_member('ClassBodyCompositionConcept', (ClassFamilyAuthorityConcept,), search_nice=0)
TypeTestDispatchConcept = declare_member('TypeTestDispatchConcept', (ClassFamilyAuthorityConcept,))
ForeignFamilyRoutingConcept = declare_member('ForeignFamilyRoutingConcept', (ClassFamilyAuthorityConcept,))
TestContractInheritanceConcept = declare_member('TestContractInheritanceConcept', (NominalBoundaryConcept,))
ForeignAdapterBindChainConcept = declare_member('ForeignAdapterBindChainConcept', (ClassFamilyAuthorityConcept,))
StaticProjectionAdapterConcept = declare_member('StaticProjectionAdapterConcept', (ClassFamilyAuthorityConcept,))
LegacyPathErasureConcept = declare_member('LegacyPathErasureConcept', (NominalBoundaryConcept,))
FalseDistinctionErasureConcept = declare_member('FalseDistinctionErasureConcept', (NominalBoundaryConcept,), search_nice=0)
