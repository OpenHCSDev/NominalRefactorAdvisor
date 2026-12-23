from __future__ import annotations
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

class OperationCertifiedStages(StageProof):
    @classmethod
    def carried_detector_ids(cls, per_module): return per_module
    @classmethod
    def certified(cls, scans, scan): return scans.settled(scan)
class ImportScopeStages(StageProof):
    @classmethod
    def unjustified(cls, increased): return ()
    prewarms_full_rescan = True
    @classmethod
    def carried_detector_ids(cls, per_module): return frozenset()
    @classmethod
    def certified(cls, scans, scan): return scans.exact_scan(scan)
    @classmethod
    def reprove_complete_branch(cls, scans, unproved, projected): return scans.exact_scan(unproved())
__all__ = ('ImportScopeStages', 'OperationCertifiedStages', 'ImportScopeStages', 'StageProof', 'TrajectoryScans')
