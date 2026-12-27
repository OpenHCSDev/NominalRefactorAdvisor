from __future__ import annotations
from nominal_refactor_advisor.case_root import SemanticRecord
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import ClassVar, Generic, TypeAlias, TypeVar
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.registry_identity import RegistryProtocolMixin
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape, ceil_log2_cardinality, structural_key
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
ObjectT = TypeVar('ObjectT')
KeyT = TypeVar('KeyT', bound=Hashable)

class SemanticDescription(RegistryProtocolMixin, SemanticRecord, ABC, metaclass=AutoRegisterMeta):

    @property
    @abstractmethod
    def description_cost(self) -> SemanticCostVector:
        raise NotImplementedError

@dataclass(frozen=True)
class SemanticCostVector(SemanticRecord):
    grammar_objects: int = 0
    residual_objects: int = 0
    wiring_objects: int = 0
    provenance_objects: int = 0
    ambiguity_bits: int = 0
    independent_rate_debt: int = 0

    def __post_init__(self) -> None:
        for value in self.components:
            if value < 0:
                raise ValueError('semantic description costs must be non-negative')

    @property
    def components(self) -> tuple[int, ...]:
        return (self.grammar_objects, self.residual_objects, self.wiring_objects, self.provenance_objects, self.ambiguity_bits, self.independent_rate_debt)

    @property
    def description_length(self) -> int:
        return sum(self.components)

    def __add__(self, other: SemanticCostVector) -> SemanticCostVector:
        return SemanticCostVector(grammar_objects=self.grammar_objects + other.grammar_objects, residual_objects=self.residual_objects + other.residual_objects, wiring_objects=self.wiring_objects + other.wiring_objects, provenance_objects=self.provenance_objects + other.provenance_objects, ambiguity_bits=self.ambiguity_bits + other.ambiguity_bits, independent_rate_debt=self.independent_rate_debt + other.independent_rate_debt)

@dataclass(frozen=True)
class SemanticOrbit(Generic[ObjectT, KeyT]):
    canonical_key: KeyT
    members: tuple[ObjectT, ...]

    @property
    def size(self):
        return len(self.members)
SemanticOrbits: TypeAlias = tuple[SemanticOrbit[ObjectT, KeyT], ...]

@dataclass(frozen=True)
class CompressionCertificate(SemanticDescription):
    before_cost: SemanticCostVector
    after_cost: SemanticCostVector
    semantic_axes: tuple[Hashable, ...]
    margin_cost: SemanticCostVector = field(default_factory=SemanticCostVector)

    @classmethod
    def from_object_family(cls, *, manual_object_count: int, replacement_shape: ObjectFamilyShape, semantic_axes: Iterable[object]=(), residual_object_count: int=0, wiring_object_count: int=0, provenance_object_count: int=0, independent_source_count: int=1, max_collision_fiber_size: int=1) -> CompressionCertificate:
        axes = sorted_tuple(frozenset((structural_key(axis) for axis in semantic_axes)), key=repr)
        return cls(before_cost=SemanticCostVector(residual_objects=manual_object_count), after_cost=SemanticCostVector(grammar_objects=replacement_shape.replacement_object_count(axis_count=len(axes), independent_source_count=independent_source_count), residual_objects=residual_object_count, wiring_objects=wiring_object_count, provenance_objects=provenance_object_count), semantic_axes=axes, margin_cost=SemanticCostVector(ambiguity_bits=ceil_log2_cardinality(max_collision_fiber_size), independent_rate_debt=max(independent_source_count - 1, 0)))

    @classmethod
    def from_wiring_compression(cls, *, before_wiring_objects: int, after_wiring_objects: int, grammar_objects: int, semantic_axes: Iterable[object]=()) -> CompressionCertificate:
        return cls(before_cost=SemanticCostVector(wiring_objects=before_wiring_objects), after_cost=SemanticCostVector(grammar_objects=grammar_objects, wiring_objects=after_wiring_objects), semantic_axes=sorted_tuple(frozenset((structural_key(axis) for axis in semantic_axes)), key=repr))

    @property
    def description_cost(self) -> SemanticCostVector:
        return self.after_cost + self.margin_cost
    before_description_length = AliasProperty[int]('before_cost.description_length')
    after_description_length = AliasProperty[int]('after_cost.description_length')
    margin_description_length = AliasProperty[int]('margin_cost.description_length')

    @property
    def description_length_savings(self) -> int:
        return self.before_description_length - self.after_description_length

    @property
    def certified_description_length_savings(self) -> int:
        return self.description_length_savings - self.margin_description_length

    @property
    def pays_rent(self) -> bool:
        return self.certified_description_length_savings > 0

@dataclass(frozen=True)
class ClassFamilyCompressionProfile(SemanticDescription):
    class_count: int
    shared_method_count: int
    shared_statement_count: int
    hook_count: int = 0
    classvar_count: int = 0
    provenance_object_count: int = 1

    @classmethod
    def from_repeated_method_family(cls, *, class_count, shared_statement_count, hook_count=0, classvar_count=0):
        return cls(class_count=class_count, shared_method_count=1, shared_statement_count=shared_statement_count, hook_count=hook_count, classvar_count=classvar_count)

    @property
    def manual_object_count(self):
        return self.class_count * self.shared_method_count * self.shared_statement_count

    @property
    def residual_object_count(self):
        return self.class_count * (self.hook_count + self.classvar_count)

    @property
    def semantic_axes(self):
        return tuple((f'hook:{index}' for index in range(self.hook_count))) + tuple((f'classvar:{index}' for index in range(self.classvar_count)))

    @property
    def compression_certificate(self):
        return CompressionCertificate.from_object_family(manual_object_count=self.manual_object_count, replacement_shape=ObjectFamilyShape(shared_objects=('abc_base', 'template_method'), per_axis_objects=('leaf_declaration',)), semantic_axes=self.semantic_axes, residual_object_count=self.residual_object_count, provenance_object_count=self.provenance_object_count)
    description_cost = AliasProperty[SemanticCostVector]('compression_certificate.description_cost')


@dataclass(frozen=True)
class ExactMethodRoleCompressionProfile(SemanticDescription):
    class_count: int
    method_line_count: int
    description_cost = AliasProperty[SemanticCostVector]('compression_certificate.description_cost')
    shared_objects: ClassVar[tuple[str, ...]] = ('nominal_mixin', 'layout_neutral_base')

    @property
    def compression_certificate(self) -> CompressionCertificate:
        return CompressionCertificate.from_object_family(
            manual_object_count=self.class_count * self.method_line_count,
            replacement_shape=ObjectFamilyShape(shared_objects=self.shared_objects),
            residual_object_count=self.method_line_count,
            wiring_object_count=0,
            provenance_object_count=1,
            independent_source_count=self.class_count,
        )

@dataclass(frozen=True)
class ExistingAuthorityMethodPromotionCompressionProfile(SemanticDescription):
    class_count: int
    method_line_count: int
    description_cost = AliasProperty[SemanticCostVector]('compression_certificate.description_cost')
    shared_objects: ClassVar[tuple[str, ...]] = ('existing_authority_method_ownership',)

    @property
    def compression_certificate(self) -> CompressionCertificate:
        return CompressionCertificate.from_object_family(
            manual_object_count=self.class_count * self.method_line_count,
            replacement_shape=ObjectFamilyShape(shared_objects=self.shared_objects),
            residual_object_count=self.method_line_count,
            wiring_object_count=0,
            provenance_object_count=1,
            independent_source_count=self.class_count,
        )
