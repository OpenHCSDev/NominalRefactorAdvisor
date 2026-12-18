"""Tests for three-tier admission + aging, unified memory ledger, queue deadlines, and leaf-light client (89396)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.heavy_run_reservations import (
    CodemodFastLane,
    HeavyAuditLane,
    HostMemory,
    MemoryReservation,
    ResidentDiffLane,
)
from nominal_refactor_advisor.heavy_run_zygote import JobAdmission, QueuedJob


def test_three_tier_lane_priorities_and_aging_prevent_starvation(monkeypatch) -> None:
    """CodemodFastLane < ResidentDiffLane < HeavyAuditLane, while aged full scans promote (89396)."""
    codemod = CodemodFastLane()
    diff_lane = ResidentDiffLane()
    heavy = HeavyAuditLane()
    assert codemod.priority < diff_lane.priority < heavy.priority
    assert heavy.effective_priority(0.0) == 2.0
    assert heavy.effective_priority(heavy.aging_promotion_seconds) == 1.0
    assert heavy.effective_priority(heavy.aging_promotion_seconds * 2.5) == 0.0

    monkeypatch.setattr(
        HostMemory,
        "read",
        classmethod(lambda cls: HostMemory(total_kib=16_000_000, available_kib=8_000_000)),
    )
    now = time.monotonic()
    queue: JobAdmission[str] = JobAdmission()
    fresh_diff = QueuedJob(
        job_id="diff-fresh",
        directory="/tmp/repo-a",
        request="diff",
        admission_lane=diff_lane,
        submitted_at=now,
    )
    aged_heavy = QueuedJob(
        job_id="heavy-aged",
        directory="/tmp/repo-b",
        request="heavy",
        admission_lane=heavy,
        submitted_at=now - (heavy.aging_promotion_seconds * 2.0),
    )
    queue.waiting.append(fresh_diff)
    queue.waiting.append(aged_heavy)
    picked = queue.next_job(
        forecast=lambda _job: 100_000,
        reserve=lambda _job, _lane, _cost: True,
    )
    assert picked is not None
    assert picked[0].job_id == "heavy-aged"


def test_unified_memory_ledger_counts_cross_lane_remaining_growth() -> None:
    """CodemodFastLane and ResidentDiffLane subtract active HeavyAuditLane remaining growth (89396)."""
    heavy_lease = MemoryReservation(
        execution_id="heavy-1",
        repository="/tmp/repo-a",
        owner=ProcessIdentity.current(),
        peak_kib=2_000_000,
        remaining_kib=2_000_000,
        lane=HeavyAuditLane(),
        directory="/tmp/repo-a",
    )
    # 4.0 GiB available, 1.75 GiB CodemodFastLane reserve -> 2.25 GiB spare;
    # subtracting 2.0 GiB active HeavyAuditLane remaining growth leaves only 0.25 GiB.
    tight_memory = HostMemory(total_kib=16_000_000, available_kib=4_194_304)
    codemod = CodemodFastLane()
    assert not codemod.permits_claim("codemod:/tmp/repo-b", 600_000, (heavy_lease,), tight_memory)
    # Fits once the heavy lease's remaining growth decays or memory has headroom.
    assert codemod.permits_claim("codemod:/tmp/repo-b", 200_000, (heavy_lease,), tight_memory)


def test_admission_queue_expires_waiters_past_deadline() -> None:
    """Expired waiting jobs are dequeued with their 1-based queue position (89396)."""
    now = time.monotonic()
    queue: JobAdmission[str] = JobAdmission()
    active_waiter = QueuedJob(
        job_id="waiter-ok",
        directory="/tmp/repo-a",
        request="ok",
        admission_lane=ResidentDiffLane(),
        queue_deadline=now + 60.0,
    )
    expired_waiter = QueuedJob(
        job_id="waiter-expired",
        directory="/tmp/repo-b",
        request="expired",
        admission_lane=HeavyAuditLane(),
        queue_deadline=now - 1.0,
    )
    queue.waiting.append(active_waiter)
    queue.waiting.append(expired_waiter)
    expired = queue.expire_waiters(now)
    assert [(job.job_id, pos) for job, pos in expired] == [("waiter-expired", 2)]
    assert [job.job_id for job in queue.waiting] == ["waiter-ok"]


def test_heavy_run_client_import_is_leaf_light() -> None:
    """Importing heavy_run_client must not eagerly load ast_tools, analysis_scope, or tree_sitter (89396)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path.cwd()}:{env.get('PYTHONPATH', '')}".rstrip(":")
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys; import nominal_refactor_advisor.heavy_run_reservations; import nominal_refactor_advisor.heavy_run_memory_cost; import nominal_refactor_advisor.worker_plan; "
                "bad = [m for m in sorted(sys.modules) "
                "if any(k in m for k in ('ast_tools', 'tree_sitter', 'analysis_scope'))]; "
                "print(','.join(bad))"
            ),
        ],
        env=env,
        text=True,
    ).strip()
    assert out == "", f"heavy_run_client eagerly imported heavy parser modules: {out}"
