"""Admission phases carried from the zygote to the existing operation receipt and stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class HeavyRunProgress:
    """No phase has been recorded; this is not evidence of queueing or execution."""

    label: ClassVar[str] = 'UNKNOWN'

    @property
    def description(self) -> str:
        return 'No admission phase has been recorded'

    def summary(self) -> dict[str, str]:
        return {'phase': self.label, 'description': self.description}


@dataclass(frozen=True)
class QueuedProgress(HeavyRunProgress):
    label = 'QUEUED'

    @property
    def description(self) -> str:
        return 'Waiting for repository and host memory capacity'


@dataclass(frozen=True)
class QueuedMemoryProgress(QueuedProgress):
    """The scheduler's capacity snapshot when this job entered its queue."""

    forecast_kib: int
    host_budget_kib: int
    reserved_growth_kib: int

    @property
    def description(self) -> str:
        shortfall_kib = max(
            0, self.forecast_kib + self.reserved_growth_kib - self.host_budget_kib,
        )
        return (
            f'{super().description}; at queue entry: forecast {self.forecast_kib} KiB '
            f'(including initial-fork floor), host budget {self.host_budget_kib} KiB '
            f'(after reserve), remaining reservations {self.reserved_growth_kib} KiB, '
            f'memory shortfall {shortfall_kib} KiB'
        )


@dataclass(frozen=True)
class RunningProgress(HeavyRunProgress):
    label = 'RUNNING'

    @property
    def description(self) -> str:
        return 'The admitted worker is running'


@dataclass(frozen=True)
class WaitingOnSeedProgress(HeavyRunProgress):
    fork_point: str
    label = 'WAITING_ON_SEED'

    @property
    def description(self) -> str:
        return f'Waiting for baseline {self.fork_point[:8]} within admitted job capacity'
