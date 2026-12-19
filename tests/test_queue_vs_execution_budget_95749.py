"""Regression tests for separating queue wait budget from admitted execution budget (#95749)."""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from nominal_refactor_advisor.deadline import (
    ScanDeadline,
    ScanDeadlineExceeded,
    enforce_scan_deadline,
    resume_active_scan_deadline_from_queue,
    suspend_active_scan_deadline_for_queue,
)
from nominal_refactor_advisor.heavy_run_client import HeavyRunClient
from nominal_refactor_advisor.heavy_run_envelope import HeavyRequest
from nominal_refactor_advisor.heavy_run_progress import QueuedProgress, RunningProgress
from nominal_refactor_advisor.heavy_run_server import _ResidentPool, _ResidentSlot
from zmqruntime.messages import TaskProgress


@dataclass(frozen=True)
class _DummyRequest(HeavyRequest):
    def capture_inputs(self):
        raise NotImplementedError


def test_scan_deadline_excludes_queue_wait_from_execution_budget() -> None:
    """Queue wait longer than budget_seconds does not trigger SIGALRM or exhaust execution time."""
    deadline = ScanDeadline.start(0.15)
    with enforce_scan_deadline(deadline):
        suspend_active_scan_deadline_for_queue()
        time.sleep(0.22)
        # Still queued: execution elapsed time stayed near 0 and SIGALRM did not fire.
        assert deadline.elapsed_seconds < 0.05
        resume_active_scan_deadline_from_queue()
        assert deadline.queued_seconds >= 0.20
        assert deadline.remaining_seconds > 0.08
        deadline.checkpoint("admitted_stage")


def test_scan_deadline_still_enforces_admitted_execution_budget() -> None:
    """After resuming from queue, exceeding budget_seconds raises ScanDeadlineExceeded."""
    deadline = ScanDeadline.start(0.08)
    with pytest.raises(ScanDeadlineExceeded):
        with enforce_scan_deadline(deadline):
            suspend_active_scan_deadline_for_queue()
            time.sleep(0.10)
            resume_active_scan_deadline_from_queue()
            time.sleep(0.20)


def test_heavy_run_client_show_progress_pauses_on_queued_and_resumes_on_running() -> None:
    """HeavyRunClient._show_progress pauses active deadline on QUEUED and resumes on RUNNING."""
    request = _DummyRequest(argv=("scan",))
    client = HeavyRunClient(request=request)
    deadline = ScanDeadline.start(5.0)

    with enforce_scan_deadline(deadline):
        queued_msg = TaskProgress(
            execution_id=request.operation.hex,
            subject_id=request.operation.hex,
            phase=QueuedProgress.label,
            status="Waiting for a resident diff-base worker (2 ahead; 4/4 active)",
            percent=0.0,
            timestamp=0.0,
            completed=0,
            total=1,
        ).to_dict()
        client._show_progress(queued_msg)
        assert deadline.paused_at is not None

        running_msg = TaskProgress(
            execution_id=request.operation.hex,
            subject_id=request.operation.hex,
            phase=RunningProgress.label,
            status="The admitted worker is running",
            percent=0.0,
            timestamp=0.0,
            completed=0,
            total=1,
        ).to_dict()
        client._show_progress(running_msg)
        assert deadline.paused_at is None
        assert deadline.stage == "running"


def test_heavy_request_reads_queue_and_execution_timeouts_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NRA_QUEUE_TIMEOUT_SECONDS and NRA_EXECUTION_TIMEOUT_SECONDS are parsed separately."""
    monkeypatch.setenv("NRA_QUEUE_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("NRA_EXECUTION_TIMEOUT_SECONDS", "300")
    request = _DummyRequest(argv=("scan",))
    assert request.queue_timeout_seconds == 45.0
    assert request.execution_timeout_seconds == 300.0


def test_resident_slot_reaps_only_after_admitted_execution_budget_expires() -> None:
    """_ResidentPool.reap_wedged_and_abandoned interrupts a slot past execution_timeout_seconds."""

    class _FakeBackend:
        pid = 999_999
        dead = False

    class _FakeServer:
        def __init__(self) -> None:
            self.cancel_reasons: list[tuple[str, str]] = []

        def record_cancel_reason(self, execution_id: str, reason: str) -> None:
            self.cancel_reasons.append((execution_id, reason))

    backend = _FakeBackend()
    server = _FakeServer()
    slot = _ResidentSlot(backend=backend)  # type: ignore[arg-type]
    slot.assign(
        "exec-95749",
        "/tmp/repo",
        caller=None,
        execution_timeout_seconds=10.0,
    )
    pool = _ResidentPool(server=server, backends=())  # type: ignore[arg-type]
    pool._slots = [slot]

    # Before budget expires: no interrupt.
    assert not slot.execution_expired(slot.started_at + 5.0)
    assert slot.execution_expired(slot.started_at + 10.5)

    # Simulate elapsed admitted execution past 10.0s.
    slot.started_at = time.monotonic() - 15.0
    killed: list[tuple[int, int]] = []
    with patch("os.kill", side_effect=lambda pid, sig: killed.append((pid, sig))):
        pool.reap_wedged_and_abandoned(interrupt_timeout_seconds=5.0)

    assert slot.interrupted_at > 0.0
    assert killed == [(999_999, signal.SIGUSR1)]
    assert len(server.cancel_reasons) == 1
    assert server.cancel_reasons[0][0] == "exec-95749"
    assert "admitted execution budget exceeded" in server.cancel_reasons[0][1]
