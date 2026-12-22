from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar, Generic, TypeVar
ScanT = TypeVar('ScanT')
ChangeT = TypeVar('ChangeT')

class TrajectoryScans(ABC, Generic[ScanT]):
    @abstractmethod
    def exact_scan(self, scan: ScanT) -> ScanT: raise NotImplementedError
    @abstractmethod
    def settled(self, scan: ScanT) -> ScanT: raise NotImplementedError

class StageProof(ABC):
    prewarms_full_rescan: ClassVar[bool] = False
    @classmethod
    @abstractmethod
    def carried_detector_ids(cls, per_module: frozenset[str]) -> frozenset[str]: raise NotImplementedError
    @classmethod
    @abstractmethod
    def certified(cls, scans: TrajectoryScans[ScanT], scan: ScanT) -> ScanT: raise NotImplementedError
    @classmethod
    def reprove_complete_branch(cls, scans: TrajectoryScans[ScanT], unproved: Callable[[], ScanT], projected: Callable[[], ScanT]) -> ScanT: return projected()
    @classmethod
    def unjustified(cls, increased: tuple[ChangeT, ...]) -> tuple[ChangeT, ...]: return increased

RescannedStages = declare_member('RescannedStages', (StageProof,), prewarms_full_rescan=True, carried_detector_ids=classmethod(lambda cls, per_module: frozenset()), certified=classmethod(lambda cls, scans, scan: scans.exact_scan(scan)), reprove_complete_branch=classmethod(lambda cls, scans, unproved, projected: scans.exact_scan(unproved())))
OperationCertifiedStages = declare_member('OperationCertifiedStages', (StageProof,), carried_detector_ids=classmethod(lambda cls, per_module: per_module), certified=classmethod(lambda cls, scans, scan: scans.settled(scan)))
ImportScopeStages = declare_member('ImportScopeStages', (RescannedStages,), unjustified=classmethod(lambda cls, increased: ()))
__all__ = ('ImportScopeStages', 'OperationCertifiedStages', 'RescannedStages', 'StageProof', 'TrajectoryScans')
