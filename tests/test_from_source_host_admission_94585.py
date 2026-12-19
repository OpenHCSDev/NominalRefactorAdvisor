from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.heavy_run_client import _LocalAdmissionLease
from nominal_refactor_advisor.heavy_run_reservations import (
    HeavyAuditLane,
    HostMemoryReservations,
)


def test_local_admission_lease_publishes_and_blocks_competing_claim(tmp_path: Path) -> None:
    """While a local `--from` lease is held, the shared host ledger exposes it and blocks same-repo claims."""
    reservations = HostMemoryReservations(tmp_path / "admissions")
    repo = str(tmp_path / "repo")
    lease = _LocalAdmissionLease(
        reservations=reservations,
        execution_id="local-exec-1",
        repository=repo,
        directory=repo,
        lane=HeavyAuditLane(),
        forecast_kib=64 * 1024,
    )

    with lease.held():
        live = reservations.snapshot()
        assert len(live) == 1
        assert live[0].execution_id == "local-exec-1"
        assert live[0].repository == repo
        assert not reservations.claim(
            "server-worker-2",
            repo,
            64 * 1024,
            lane=HeavyAuditLane(),
            directory=repo,
        )

    assert reservations.snapshot() == ()


def test_local_admission_lease_waits_for_existing_admitted_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local `--from` run waits until an active server reservation on the same repo releases."""
    reservations = HostMemoryReservations(tmp_path / "admissions")
    repo = str(tmp_path / "repo")
    monkeypatch.setattr(_LocalAdmissionLease, "poll_seconds", 0.02)

    assert reservations.claim(
        "admitted-worker-1",
        repo,
        64 * 1024,
        lane=HeavyAuditLane(),
        directory=repo,
    )
    entered = threading.Event()

    def _run_local() -> None:
        lease = _LocalAdmissionLease(
            reservations=reservations,
            execution_id="local-from-2",
            repository=repo,
            directory=repo,
            lane=HeavyAuditLane(),
            forecast_kib=64 * 1024,
        )
        with lease.held():
            entered.set()

    worker = threading.Thread(target=_run_local)
    worker.start()
    time.sleep(0.08)
    assert not entered.is_set()

    reservations.release("admitted-worker-1", ProcessIdentity.current())
    worker.join(timeout=3.0)
    assert entered.is_set()
    assert reservations.snapshot() == ()


def test_local_admission_lease_releases_on_exception(tmp_path: Path) -> None:
    """A failing local `--from` run always releases its host reservation."""
    reservations = HostMemoryReservations(tmp_path / "admissions")
    repo = str(tmp_path / "repo")
    lease = _LocalAdmissionLease(
        reservations=reservations,
        execution_id="local-exec-err",
        repository=repo,
        directory=repo,
        lane=HeavyAuditLane(),
        forecast_kib=64 * 1024,
    )

    with pytest.raises(RuntimeError, match="boom"), lease.held():
        assert len(reservations.snapshot()) == 1
        raise RuntimeError("boom")

    assert reservations.snapshot() == ()
