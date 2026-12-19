"""Absolute scan-deadline authority shared by CLI and analysis phases."""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic

from nominal_refactor_advisor.resident_store import ExecutionCancelToken


class ScanDeadlineExceeded(Exception):
    """Raised when a scan crosses its declared absolute wall-clock budget.

    A spent budget is not an operating-system failure: as an OSError it was
    swallowed by the cache stores' ``except OSError`` whenever the wall timer
    fired inside one."""

    def __init__(self, deadline: ScanDeadline) -> None:
        self.budget_seconds = deadline.budget_seconds
        self.elapsed_seconds = deadline.elapsed_seconds
        self.stage = deadline.stage
        super().__init__(
            f"scan deadline exceeded during {self.stage}: "
            f"{self.elapsed_seconds:.3f}s/{self.budget_seconds:.3f}s"
        )


@dataclass
class ScanDeadline:
    """One monotonic execution deadline that excludes pre-admission queue wait."""

    budget_seconds: float
    started_at: float
    stage: str = "startup"
    paused_at: float | None = None
    queued_seconds: float = 0.0
    _alarm_armed: bool = False

    @classmethod
    def start(cls, budget_seconds: float) -> ScanDeadline:
        return cls(budget_seconds=max(0.0, budget_seconds), started_at=monotonic())

    @property
    def elapsed_seconds(self) -> float:
        now = self.paused_at if self.paused_at is not None else monotonic()
        return max(0.0, (now - self.started_at) - self.queued_seconds)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.budget_seconds - self.elapsed_seconds)

    def suspend_for_queue(self) -> None:
        """Pause admitted execution accounting while waiting in an admission queue."""
        if self.paused_at is not None:
            return
        self.paused_at = monotonic()
        self.stage = "queued"
        if self._alarm_armed:
            signal.setitimer(signal.ITIMER_REAL, 0.0)

    def resume_from_queue(self) -> None:
        """Resume admitted execution accounting once a worker or lock slot is granted."""
        if self.paused_at is None:
            return
        self.queued_seconds += max(0.0, monotonic() - self.paused_at)
        self.paused_at = None
        self.stage = "running"
        if self._alarm_armed:
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, self.remaining_seconds))

    def checkpoint(self, stage: str) -> None:
        self.stage = stage
        if self.elapsed_seconds >= self.budget_seconds:
            raise ScanDeadlineExceeded(self)


_ACTIVE_SCAN_DEADLINE: ContextVar[ScanDeadline | None] = ContextVar(
    "active_scan_deadline",
    default=None,
)


def scan_deadline_checkpoint(stage: str) -> None:
    """Check the active deadline and cooperative cancel token, if any."""

    ExecutionCancelToken.check(stage)
    deadline = _ACTIVE_SCAN_DEADLINE.get()
    if deadline is not None:
        deadline.checkpoint(stage)


def suspend_active_scan_deadline_for_queue() -> None:
    """Pause the active execution deadline while waiting for admission."""

    deadline = _ACTIVE_SCAN_DEADLINE.get()
    if deadline is not None:
        deadline.suspend_for_queue()


def resume_active_scan_deadline_from_queue() -> None:
    """Resume the active execution deadline once admitted."""

    deadline = _ACTIVE_SCAN_DEADLINE.get()
    if deadline is not None:
        deadline.resume_from_queue()


@contextmanager
def enforce_scan_deadline(
    deadline: ScanDeadline,
    *,
    hard_timeout: Callable[[ScanDeadlineExceeded], None] | None = None,
) -> Iterator[None]:
    """Activate cooperative checks plus a hard main-thread wall timer."""

    token = _ACTIVE_SCAN_DEADLINE.set(deadline)
    alarm_supported = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
    )
    previous_handler = None
    if alarm_supported:
        previous_handler = signal.getsignal(signal.SIGALRM)

        def deadline_handler(_signum: int, _frame: object) -> None:
            error = ScanDeadlineExceeded(deadline)
            if hard_timeout is not None:
                # Process entrypoints terminate here, before unwinding an
                # active ProcessPoolExecutor and racing its manager thread.
                hard_timeout(error)
            raise error

        signal.signal(signal.SIGALRM, deadline_handler)
        deadline._alarm_armed = True
        signal.setitimer(signal.ITIMER_REAL, deadline.remaining_seconds)
    try:
        yield
    finally:
        if alarm_supported:
            deadline._alarm_armed = False
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
        _ACTIVE_SCAN_DEADLINE.reset(token)
