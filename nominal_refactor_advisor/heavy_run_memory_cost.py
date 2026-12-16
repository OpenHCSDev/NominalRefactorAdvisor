"""Per-repository and per-workload memory peak forecasts for heavy NRA runs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.heavy_run_reservations import AdmissionLane, HeavyAuditLane
from nominal_refactor_advisor.worker_plan import WorkerMemoryCost


class HeavyJobMemoryCost(WorkerMemoryCost):
    """A repository's whole-job high-water mark, shared by its worktrees and kept
    apart from the per-detector-worker peaks a scan records."""

    _RECORD_DIRECTORY = "heavy-job-peak"
    _DOWNWARD_DECAY_NUMERATOR: ClassVar[int] = 3
    _DOWNWARD_DECAY_DENOMINATOR: ClassVar[int] = 4

    def forecast_kib(self, parent_resident_kib: int) -> int:
        """The measured peak, or a fork grown by a fifth before any."""
        return max(parent_resident_kib * 6 // 5, self._remembered_kib())

    def _store_peak(self, recorded: int) -> None:
        self._session_peaks[self.record] = recorded
        self.record.parent.mkdir(parents=True, exist_ok=True)
        staged = self.record.with_suffix(f".{os.getpid()}")
        staged.write_text(str(recorded), encoding="ascii")
        staged.replace(self.record)

    def remember_peak(self, peak: int) -> None:
        """Snap upward immediately on a higher clean peak; decay gently downward
        when clean runs stay well below an older spike so a one-off cold-seed run
        cannot pin the scheduler forecast at multiple GiB forever."""
        if peak <= 0:
            return
        current = max(self._session_peaks.get(self.record, 0), self._remembered_kib())
        if current <= 0 or peak >= current:
            recorded = peak
        else:
            num = self._DOWNWARD_DECAY_NUMERATOR
            den = self._DOWNWARD_DECAY_DENOMINATOR
            recorded = max(peak, (current * num + peak * (den - num)) // den)
        self._store_peak(recorded)


@dataclass(frozen=True)
class WorkloadMemoryCost(HeavyJobMemoryCost):
    """One supported workload cohort, respecting its lane's repository-peak sharing policy."""

    _DOWNWARD_DECAY_NUMERATOR: ClassVar[int] = 1
    _DOWNWARD_DECAY_DENOMINATOR: ClassVar[int] = 2

    repository_cost: HeavyJobMemoryCost
    cold_cap_kib: int = HeavyAuditLane.cold_fallback_cap_kib
    shares_repo_peak: bool = True

    @classmethod
    def for_workload(
        cls,
        repository: str,
        identity: str,
        *,
        lane: AdmissionLane = HeavyAuditLane(),
    ) -> WorkloadMemoryCost:
        repository_cost = HeavyJobMemoryCost.at(repository)
        record = HeavyJobMemoryCost.at(
            f"nra-workload-v1:{repository}:{identity}"
        ).record
        return cls(
            record,
            repository_cost,
            cold_cap_kib=lane.cold_fallback_cap_kib,
            shares_repo_peak=lane.shares_repo_peak_history,
        )

    def forecast_kib(self, parent_resident_kib: int) -> int:
        """Use this workload's remembered peak, or its lane's bounded cold forecast."""
        measured = max(self._session_peaks.get(self.record, 0), self._remembered_kib())
        if measured > 0:
            return max(parent_resident_kib * 6 // 5, measured)
        cold_floor = max(parent_resident_kib * 6 // 5, self.cold_cap_kib)
        if not self.shares_repo_peak:
            return cold_floor
        repo_peak = self.repository_cost.forecast_kib(parent_resident_kib)
        return min(repo_peak, cold_floor)

    def remember_peak(self, peak: int) -> None:
        super().remember_peak(peak)
        if self.shares_repo_peak:
            self.repository_cost.remember_peak(peak)


def repository_of(directory: str) -> str:
    """The repository a directory belongs to, as its git common directory: every worktree of one
    repository answers the same. A directory outside any repository is its own."""

    for candidate in (Path(directory), *Path(directory).parents):
        dot_git = candidate / ".git"
        if dot_git.is_dir():
            return str(dot_git.resolve())
        if dot_git.is_file():
            pointer = dot_git.read_text().partition("gitdir:")[2].strip()
            git_dir = (candidate / pointer).resolve()
            return str(git_dir.parent.parent if git_dir.parent.name == "worktrees" else git_dir)
    return directory
