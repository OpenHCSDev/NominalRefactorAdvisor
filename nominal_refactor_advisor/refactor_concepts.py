from __future__ import annotations
from abc import ABC
from typing import ClassVar
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.registry_identity import class_name_registry_key
from nominal_refactor_advisor.semantic_match import loaded_nominal_descendants
from nominal_refactor_advisor.stage_proof import StageProof, ImportScopeStages

class RefactorConcept(ABC):
    stage_proof: ClassVar[type[StageProof]] = ImportScopeStages
    search_nice: ClassVar[int] = 15
    @classmethod
    def concept_key(cls) -> str: return class_name_registry_key(cls.__name__.removesuffix('Concept'), cls)
    @classmethod
    def trajectory_depth(cls, target_count: int, declared: int) -> int: return declared
    @classmethod
    def declaration_types(cls) -> tuple[type[RefactorConcept], ...]:
        descendants = frozenset(loaded_nominal_descendants(cls))
        declarations: set[type[RefactorConcept]] = {cls}
        while True:
            if not (discovered := {candidate for candidate in descendants if candidate not in declarations and all((base in declarations for base in candidate.__bases__))}): break
            declarations.update(discovered)
        declarations_by_key = UniqueIdentityIndexAuthority.declarations_by_handle(declarations, lambda declaration: declaration.concept_key())
        return tuple((declarations_by_key[key] for key in sorted(declarations_by_key)))
    @classmethod
    def leaf_concept_for_declaration(cls, declaration_type: type[RefactorConcept]) -> type[RefactorConcept]:
        concepts = tuple((concept for concept in cls.declaration_types() if issubclass(declaration_type, concept)))
        if len((leaves := tuple((concept for concept in concepts if not any((other is not concept and issubclass(other, concept) for other in concepts)))))) != 1:
            raise TypeError(f'{declaration_type.__name__} must inherit exactly one leaf RefactorConcept')
        return leaves[0]

class NominalBoundaryConcept(RefactorConcept): pass
class SemanticCarrierConcept(NominalBoundaryConcept): pass
class ConstructorKwargCollapseConcept(SemanticCarrierConcept): pass
class ConstructorKwargCarrierProjectionConcept(ConstructorKwargCollapseConcept): pass
class DataclassPayloadProjectionConcept(SemanticCarrierConcept): pass
class DerivedProjectionConcept(NominalBoundaryConcept): pass
class ClassFamilyAuthorityConcept(NominalBoundaryConcept): pass
class AutoRegisterConcept(ClassFamilyAuthorityConcept): pass
class AutoRegisterClassRegistryConcept(AutoRegisterConcept): pass
class ClassBodyCompositionConcept(ClassFamilyAuthorityConcept):
    search_nice = 0
class TypeTestDispatchConcept(ClassFamilyAuthorityConcept): pass
class TestContractInheritanceConcept(NominalBoundaryConcept): pass
class FalseDistinctionErasureConcept(NominalBoundaryConcept):
    search_nice = 0
