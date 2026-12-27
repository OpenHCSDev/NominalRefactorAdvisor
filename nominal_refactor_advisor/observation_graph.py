from __future__ import annotations
from nominal_refactor_advisor.case_root import SemanticRecord
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import Any, TypeAlias
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.export_tools import PublicExportPolicy, derive_public_exports
from nominal_refactor_advisor.registry_identity import RegistryProtocolMixin
from metaclass_registry import AutoRegisterMeta
ObservationKind = StrEnum('ObservationKind', {'BUILDER_CALL': 'builder_call', 'DYNAMIC_METHOD_INJECTION': 'dynamic_method_injection', 'FIELD': 'field', 'LITERAL_DISPATCH': 'literal_dispatch', 'SENTINEL_TYPE': 'sentinel_type'}, module=__name__)
StructuralExecutionLevel = StrEnum('StructuralExecutionLevel', {'CLASS_BODY': 'class_body', 'INIT_BODY': 'init_body', 'FUNCTION_BODY': 'function_body', 'MODULE_BODY': 'module_body'}, module=__name__)
_ObservationAxis: TypeAlias = tuple[ObservationKind, StructuralExecutionLevel]
_FiberGroupKey: TypeAlias = tuple[ObservationKind, StructuralExecutionLevel, str]

@dataclass(frozen=True)
class StructuralObservation(SemanticRecord):
    file_path: str
    owner_symbol: str
    nominal_witness: str
    line: int
    observation_kind: ObservationKind
    execution_level: StructuralExecutionLevel
    observed_name: str
    fiber_key: str

class StructuralObservationCarrier(ABC, metaclass=AutoRegisterMeta):
    __registry_key__ = 'OBSERVATION_KIND'
    __skip_if_no_key__ = True

    @property
    @abstractmethod
    def structural_observation(self) -> StructuralObservation:
        raise NotImplementedError

@dataclass(frozen=True)
class ObservationGroup(RegistryProtocolMixin, SemanticRecord, metaclass=AutoRegisterMeta):
    observation_kind: ObservationKind
    execution_level: StructuralExecutionLevel
    observations: tuple[StructuralObservation, ...]

@dataclass(frozen=True)
class ObservationFiber(ObservationGroup):
    fiber_key: str

    @property
    def observed_name(self):
        return self.observations[0].observed_name

@dataclass(frozen=True)
class NominalWitnessGroup(ObservationGroup):
    nominal_witness: str
_WitnessGroupsByAxis: TypeAlias = dict[_ObservationAxis, tuple[NominalWitnessGroup, ...]]

@dataclass(frozen=True)
class ObservationGraph:
    observations: tuple[StructuralObservation, ...]

    @cached_property
    def fibers(self) -> tuple[ObservationFiber, ...]:
        grouped: dict[_FiberGroupKey, list[StructuralObservation]] = {}
        for observation in self.observations:
            grouped.setdefault((observation.observation_kind, observation.execution_level, observation.fiber_key), []).append(observation)
        return sorted_tuple([ObservationFiber(observation_kind=kind, execution_level=execution_level, fiber_key=fiber_key, observations=sorted_tuple(items, key=lambda item: (item.file_path, item.line))) for (kind, execution_level, fiber_key), items in grouped.items()], key=lambda item: (item.observation_kind, item.execution_level, item.fiber_key))

def collect_structural_observations(parsed_module: Any) -> tuple[StructuralObservation, ...]:
    return parsed_module.structural_observations
_PUBLIC_EXPORT_POLICY = PublicExportPolicy(module_name=__name__, types_only=False, allow_callables=True)
__all__ = derive_public_exports(globals(), _PUBLIC_EXPORT_POLICY)
