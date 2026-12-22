from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, TypeAlias
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import CollectionAttributeProjection
from nominal_refactor_advisor.export_tools import PublicExportPolicy, derive_public_exports
from nominal_refactor_advisor.registry_identity import RegistryProtocolMixin
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.json_reports import SemanticRecord
if TYPE_CHECKING:
    from nominal_refactor_advisor.ast_tools import ParsedModule
ObservationKind = StrEnum('ObservationKind', {'BUILDER_CALL': 'builder_call', 'DYNAMIC_METHOD_INJECTION': 'dynamic_method_injection', 'FIELD': 'field', 'LITERAL_DISPATCH': 'literal_dispatch', 'SENTINEL_TYPE': 'sentinel_type'}, module=__name__)
StructuralExecutionLevel = StrEnum('StructuralExecutionLevel', {'CLASS_BODY': 'class_body', 'INIT_BODY': 'init_body', 'FUNCTION_BODY': 'function_body', 'MODULE_BODY': 'module_body'}, module=__name__)
_ObservationAxis: TypeAlias = tuple[ObservationKind, StructuralExecutionLevel]
_FiberGroupKey: TypeAlias = tuple[ObservationKind, StructuralExecutionLevel, str]
_CoherenceCohortCacheKey = declare_record('_CoherenceCohortCacheKey', [('observation_kind', 'ObservationKind'), ('execution_level', 'StructuralExecutionLevel'), ('minimum_witnesses', 'int'), ('minimum_fibers', 'int')])
StructuralObservation = declare_record('StructuralObservation', [('file_path', 'str'), ('owner_symbol', 'str'), ('nominal_witness', 'str'), ('line', 'int'), ('observation_kind', 'ObservationKind'), ('execution_level', 'StructuralExecutionLevel'), ('observed_name', 'str'), ('fiber_key', 'str')], _bases=(SemanticRecord,), namespace={'structural_identity': property(lambda self: (self.file_path, self.line, self.owner_symbol))})

class StructuralObservationCarrier(ABC, metaclass=AutoRegisterMeta):
    __registry_key__ = 'OBSERVATION_KIND'
    __skip_if_no_key__ = True
    @property
    @abstractmethod
    def structural_observation(self) -> StructuralObservation: raise NotImplementedError

@dataclass(frozen=True)
class ObservationGroup(RegistryProtocolMixin, SemanticRecord, metaclass=AutoRegisterMeta):
    observation_kind: ObservationKind
    execution_level: StructuralExecutionLevel
    observations: tuple[StructuralObservation, ...]
ObservationFiber = declare_record('ObservationFiber', [('fiber_key', 'str')], _bases=(ObservationGroup,), namespace={'observed_name': property(lambda self: self.observations[0].observed_name), 'nominal_witnesses': property(lambda self: sorted_tuple({item.nominal_witness for item in self.observations}))})
NominalWitnessGroup = declare_record('NominalWitnessGroup', [('nominal_witness', 'str')], _bases=(ObservationGroup,), namespace={'observed_names': property(lambda self: sorted_tuple({item.observed_name for item in self.observations})), 'fiber_keys': property(lambda self: sorted_tuple({item.fiber_key for item in self.observations}))})
_WitnessGroupsByAxis: TypeAlias = dict[_ObservationAxis, tuple[NominalWitnessGroup, ...]]
ObservationCohort = declare_record('ObservationCohort', [('observation_kind', 'ObservationKind'), ('execution_level', 'StructuralExecutionLevel'), ('nominal_witnesses', 'tuple[str, ...]'), ('fibers', 'tuple[ObservationFiber, ...]')], _bases=(SemanticRecord,), namespace={'observed_names': CollectionAttributeProjection[str]('fibers', 'observed_name'), 'fiber_keys': CollectionAttributeProjection[str]('fibers', 'fiber_key')})

@dataclass(frozen=True)
class ObservationGraph:
    observations: tuple[StructuralObservation, ...]
    _coherence_cohorts_cache: dict[_CoherenceCohortCacheKey, tuple[ObservationCohort, ...]] = field(default_factory=dict, init=False, repr=False, compare=False)
    @cached_property
    def fibers(self) -> tuple[ObservationFiber, ...]:
        grouped: dict[_FiberGroupKey, list[StructuralObservation]] = {}
        for observation in self.observations: grouped.setdefault((observation.observation_kind, observation.execution_level, observation.fiber_key), []).append(observation)
        return sorted_tuple([ObservationFiber(observation_kind=kind, execution_level=execution_level, fiber_key=fiber_key, observations=sorted_tuple(items, key=lambda item: (item.file_path, item.line))) for (kind, execution_level, fiber_key), items in grouped.items()], key=lambda item: (item.observation_kind, item.execution_level, item.fiber_key))
    @cached_property
    def _fibers_by_axis(self) -> dict[_ObservationAxis, tuple[ObservationFiber, ...]]:
        grouped: dict[_ObservationAxis, list[ObservationFiber]] = {}
        for fiber in self.fibers: grouped.setdefault((fiber.observation_kind, fiber.execution_level), []).append(fiber)
        return {axis: tuple(fibers) for axis, fibers in grouped.items()}
    def fibers_for(self, observation_kind: ObservationKind, execution_level: StructuralExecutionLevel) -> tuple[ObservationFiber, ...]: return self._fibers_by_axis.get((observation_kind, execution_level), ())

def collect_structural_observations(parsed_module: ParsedModule) -> tuple[StructuralObservation, ...]: return parsed_module.structural_observations
_PUBLIC_EXPORT_POLICY = PublicExportPolicy(module_name=__name__, types_only=False, allow_callables=True)
__all__ = derive_public_exports(globals(), _PUBLIC_EXPORT_POLICY)
