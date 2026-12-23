from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar, Generic, TypeVar
from enum import Enum
ScanT = TypeVar('ScanT')
ChangeT = TypeVar('ChangeT')

class TrajectoryScans(ABC, Generic[ScanT]):
    @abstractmethod
    def exact_scan(self, scan: ScanT) -> ScanT: raise NotImplementedError
    @abstractmethod
    def settled(self, scan: ScanT) -> ScanT: raise NotImplementedError

def _empty_carried(_per_module: frozenset[str]) -> frozenset[str]: return frozenset()
def _exact_certified(scans: TrajectoryScans[ScanT], scan: ScanT) -> ScanT: return scans.exact_scan(scan)
def _all_unjustified(increased: tuple[ChangeT, ...]) -> tuple[ChangeT, ...]: return increased
def _exact_reprove(scans: TrajectoryScans[ScanT], unproved: Callable[[], ScanT], _projected: Callable[[], ScanT]) -> ScanT: return scans.exact_scan(unproved())

class StageProof(Enum):
    RESCANNED_STAGES = ('rescanned_stages', True, _empty_carried, _exact_certified, _all_unjustified, _exact_reprove)
    OPERATION_CERTIFIED_STAGES = ('operation_certified_stages', False, lambda per_module: per_module, lambda scans, scan: scans.settled(scan), lambda increased: increased, lambda scans, unproved, projected: projected())
    IMPORT_SCOPE_STAGES = ('import_scope_stages', True, lambda per_module: frozenset(), lambda scans, scan: scans.exact_scan(scan), lambda increased: (), lambda scans, unproved, projected: scans.exact_scan(unproved()))
    def __init__(self, _key: str, prewarms_full_rescan: bool, _m_carried_detector_ids, _m_certified, _m_unjustified, _m_reprove_complete_branch) -> None:
        self.prewarms_full_rescan, self._m_carried_detector_ids, self._m_certified, self._m_unjustified, self._m_reprove_complete_branch = prewarms_full_rescan, _m_carried_detector_ids, _m_certified, _m_unjustified, _m_reprove_complete_branch
    def carried_detector_ids(self, per_module: frozenset[str]) -> frozenset[str]: return self._m_carried_detector_ids(per_module)
    def certified(self, scans: TrajectoryScans[ScanT], scan: ScanT) -> ScanT: return self._m_certified(scans, scan)
    def unjustified(self, increased: tuple[ChangeT, ...]) -> tuple[ChangeT, ...]: return self._m_unjustified(increased)
    def reprove_complete_branch(self, scans: TrajectoryScans[ScanT], unproved: Callable[[], ScanT], projected: Callable[[], ScanT]) -> ScanT: return self._m_reprove_complete_branch(scans, unproved, projected)

RescannedStages = StageProof.RESCANNED_STAGES
__all__ = ('RescannedStages', 'StageProof', 'TrajectoryScans')
