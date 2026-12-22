from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Generic, Hashable, TypeAlias, TypeVar
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.semantic_algebra import FiniteAxisSystem, ObjectFamilyShape, structural_key
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
AxisName: TypeAlias = str
AxisValue: TypeAlias = Hashable
AxisAssignment: TypeAlias = tuple[AxisName, AxisValue]
AxisSignature: TypeAlias = tuple[AxisAssignment, ...]
ConceptAttribute: TypeAlias = AxisAssignment
AxisPairRows: TypeAlias = tuple[tuple[AxisName, AxisName], ...]
ProjectionPath: TypeAlias = tuple[str, ...]
CoverNodeT = TypeVar('CoverNodeT')

@dataclass(frozen=True)
class FactorizationRow:
    object_name: str
    axis_values: AxisSignature
    source_name: str | None = None
    @classmethod
    def from_mapping(cls, object_name: str, axis_values: Mapping[AxisName, object], *, source_name: str | None=None) -> FactorizationRow:
        return cls(object_name=object_name, axis_values=sorted_tuple(((axis_name, structural_key(axis_value)) for axis_name, axis_value in axis_values.items()), key=lambda item: item[0]), source_name=source_name)
    @property
    def axis_names(self) -> frozenset[AxisName]: return frozenset((axis_name for axis_name, _ in self.axis_values))
    def value_for(self, axis_name: AxisName) -> AxisValue:
        for candidate_name, axis_value in self.axis_values:
            if candidate_name == axis_name: return axis_value
        raise KeyError(axis_name)
    def project(self, axis_names: Iterable[AxisName]) -> AxisSignature: return tuple(((axis_name, self.value_for(axis_name)) for axis_name in axis_names))

class FiniteCoverRelation(ABC, Generic[CoverNodeT]):
    @property
    @abstractmethod
    def cover_elements(self) -> tuple[CoverNodeT, ...]: raise NotImplementedError
    @abstractmethod
    def refines(self, child: CoverNodeT, parent: CoverNodeT) -> bool: raise NotImplementedError
FormalConcept = declare_record('FormalConcept', [('extent', 'frozenset[str]'), ('intent', 'frozenset[ConceptAttribute]')], namespace={'refines': lambda self, other: self.extent <= other.extent and self.intent >= other.intent, 'axis_names': property(lambda self: frozenset((axis_name for axis_name, _ in self.intent)))})

@dataclass(frozen=True)
class FormalConceptLattice(FiniteCoverRelation[FormalConcept]):
    concepts: tuple[FormalConcept, ...]
    cover_elements = AliasProperty[tuple[FormalConcept, ...]]('concepts')
    @classmethod
    def from_rows(cls, rows: Iterable[FactorizationRow]) -> FormalConceptLattice:
        row_tuple = tuple(rows)
        objects = frozenset((row.object_name for row in row_tuple))
        attributes = frozenset((attribute for row in row_tuple for attribute in row.axis_values))
        rows_by_object = {row.object_name: row for row in row_tuple}
        def shared_intent(extent: frozenset[str]) -> frozenset[ConceptAttribute]: return attributes if not extent else frozenset.intersection(*(frozenset(rows_by_object[object_name].axis_values) for object_name in extent))
        def matching_extent(intent: frozenset[ConceptAttribute]) -> frozenset[str]: return frozenset((row.object_name for row in row_tuple if intent <= frozenset(row.axis_values)))
        concepts = {FormalConcept(extent=matching_extent(intent), intent=shared_intent(matching_extent(intent))) for intent in (frozenset(attribute_subset) for size in range(len(attributes) + 1) for attribute_subset in combinations(attributes, size))}
        if not row_tuple: concepts.add(FormalConcept(frozenset(), frozenset()))
        elif objects: concepts.add(FormalConcept(objects, shared_intent(objects)))
        return cls(sorted_tuple(concepts, key=lambda concept: (-len(concept.extent), len(concept.intent), sorted_tuple(concept.extent), repr(sorted_tuple(concept.intent, key=repr)))))
    def refines(self, child: FormalConcept, parent: FormalConcept) -> bool: return child.refines(parent)

ResidueHookNamesCarrier = declare_record('ResidueHookNamesCarrier', [('classvar_names', 'tuple[str, ...]'), ('property_hook_names', 'tuple[str, ...]'), ('behavior_hook_names', 'tuple[str, ...]')])

def factorization_axis_catalog_certificate(rows: Iterable[FactorizationRow], *, shared_objects: tuple[str, ...]=('axis_catalog',), per_axis_objects: tuple[str, ...]=('axis_row',), residual_object_count: int=0) -> CompressionCertificate:
    row_tuple = tuple(rows)
    axis_names = FiniteAxisSystem.from_rows(((row.object_name, dict(row.axis_values)) for row in row_tuple)).axes
    return CompressionCertificate.from_object_family(manual_object_count=len(row_tuple) * len(axis_names), replacement_shape=ObjectFamilyShape(shared_objects=shared_objects, per_axis_objects=per_axis_objects), semantic_axes=axis_names, residual_object_count=residual_object_count, independent_source_count=max(len(frozenset((row.source_name for row in row_tuple if row.source_name))), 1))
