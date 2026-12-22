from __future__ import annotations
from dataclasses import dataclass
import os
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.heavy_run_reservations import AdmissionLane, HeavyAuditLane
from nominal_refactor_advisor.worker_plan import WorkerMemoryCost

class HeavyJobMemoryCost(WorkerMemoryCost):
    _RECORD_DIRECTORY = 'heavy-job-peak'
    _DOWNWARD_DECAY_NUMERATOR: ClassVar[int] = 3
    _DOWNWARD_DECAY_DENOMINATOR: ClassVar[int] = 4
    def measured_kib(self) -> int: return max(self._session_peaks.get(self.record, 0), self._remembered_kib())
    def forecast_kib(self, parent_resident_kib: int) -> int: return max(parent_resident_kib * 6 // 5, measured) if (measured := self.measured_kib()) > 0 else max(parent_resident_kib * 6 // 5, HeavyAuditLane.cold_fallback_cap_kib)
    def _store_peak(self, recorded: int) -> None:
        self._session_peaks[self.record] = recorded
        self.record.parent.mkdir(parents=True, exist_ok=True)
        staged = self.record.with_suffix(f'.{os.getpid()}')
        staged.write_text(str(recorded), encoding='ascii')
        staged.replace(self.record)
    def _propagated_costs(self) -> tuple[HeavyJobMemoryCost, ...]: return ()
    def remember_peak(self, peak: int) -> None:
        if peak <= 0: return
        if (current := self.measured_kib()) <= 0 or peak >= current: recorded = peak
        else:
            num = self._DOWNWARD_DECAY_NUMERATOR
            den = self._DOWNWARD_DECAY_DENOMINATOR
            recorded = max(peak, (current * num + peak * (den - num)) // den)
        self._store_peak(recorded)
        for peer in self._propagated_costs(): peer.remember_peak(peak)
    def remember_lower_bound(self, observed: int) -> None:
        if observed > self.measured_kib(): self._store_peak(observed)
        for peer in self._propagated_costs(): peer.remember_lower_bound(observed)

@dataclass(frozen=True)
class WorkloadMemoryCost(HeavyJobMemoryCost):
    _DOWNWARD_DECAY_NUMERATOR: ClassVar[int] = 1
    _DOWNWARD_DECAY_DENOMINATOR: ClassVar[int] = 2
    repository_cost: HeavyJobMemoryCost
    cold_cap_kib: int = HeavyAuditLane.cold_fallback_cap_kib
    shares_repo_peak: bool = True
    @classmethod
    def for_workload(cls, repository: str, identity: str, *, lane: AdmissionLane=HeavyAuditLane(), module_count: int=0) -> WorkloadMemoryCost:
        return cls(HeavyJobMemoryCost.at(f'nra-workload-v1:{repository}:{identity}').record, HeavyJobMemoryCost.at(repository), cold_cap_kib=lane.cold_forecast_kib(module_count), shares_repo_peak=lane.shares_repo_peak_history)
    def forecast_kib(self, parent_resident_kib: int) -> int:
        if (measured := self.measured_kib()) > 0: return max(parent_resident_kib * 6 // 5, measured)
        cold_floor = max(parent_resident_kib * 6 // 5, self.cold_cap_kib)
        return cold_floor if not self.shares_repo_peak else cold_floor if (repo_measured := self.repository_cost.measured_kib()) <= 0 else max(parent_resident_kib * 6 // 5, repo_measured, cold_floor)
    def _propagated_costs(self) -> tuple[HeavyJobMemoryCost, ...]: return (self.repository_cost,) if self.shares_repo_peak else ()

def repository_of(directory: str) -> str:
    for candidate in (Path(directory), *Path(directory).parents):
        if (dot_git := (candidate / '.git')).is_dir(): return str(dot_git.resolve())
        if dot_git.is_file(): return str(git_dir.parent.parent if (git_dir := (candidate / dot_git.read_text().partition('gitdir:')[2].strip()).resolve()).parent.name == 'worktrees' else git_dir)
    return directory
