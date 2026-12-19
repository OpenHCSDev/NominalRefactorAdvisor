from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from nominal_refactor_advisor.heavy_run_reservations import ResidentDiffLane
from nominal_refactor_advisor.heavy_run_server import HeavyRunServer, _ResidentPool
from nominal_refactor_advisor.heavy_run_zygote import RunJob


@dataclass
class _StubBackend:
    name: str
    pid: int
    dead: bool = False


class _StubServer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def _send_job_to_backend(self, backend: _StubBackend, _target: object, job: object) -> bool:
        self.sent.append((backend.name, getattr(job, "job_id")))
        return True

    def _register_job_target(self, _job_id: str, _target: object) -> None:
        return None

    def job_progressed(self, _job_id: str, _progress: object) -> None:
        return None


def test_resident_worker_count_matches_lane_max_jobs() -> None:
    assert HeavyRunServer.resident_worker_count == ResidentDiffLane.max_jobs
    assert HeavyRunServer.resident_worker_count >= 4


def test_resident_pool_routes_distinct_worktrees_of_same_repo_to_warm_slot(
    tmp_path: Path, monkeypatch
) -> None:
    server = _StubServer()
    b0 = _StubBackend("ResidentAnalyzer-0", pid=1001)
    b1 = _StubBackend("ResidentAnalyzer-1", pid=1002)
    pool = _ResidentPool(server, (b0, b1))  # type: ignore[arg-type]
    monkeypatch.setattr(pool, "_memory_admission_block", lambda *a, **kw: (None, ()))

    req = SimpleNamespace(caller=None)
    # Warm slot 0 on repo-A (worktree-1), warm slot 1 on repo-B (worktree-1).
    job_a1 = RunJob(
        "job-a1",
        str(tmp_path / "wt-a1"),
        req,
        memory_workload_identity="git-common:/repos/repo-a",
        admission_lane=ResidentDiffLane(),
    )
    job_b1 = RunJob(
        "job-b1",
        str(tmp_path / "wt-b1"),
        req,
        memory_workload_identity="git-common:/repos/repo-b",
        admission_lane=ResidentDiffLane(),
    )
    pool.dispatch(job_a1)
    pool.dispatch(job_b1)
    assert server.sent == [("ResidentAnalyzer-0", "job-a1"), ("ResidentAnalyzer-1", "job-b1")]

    # Both finish and become idle.
    pool._slots[0].release()
    pool._slots[1].release()

    # A new worktree of repo-B must route to slot 1 (warm on repo-B), NOT slot 0!
    job_b2 = RunJob(
        "job-b2",
        str(tmp_path / "wt-b2"),
        req,
        memory_workload_identity="git-common:/repos/repo-b",
        admission_lane=ResidentDiffLane(),
    )
    pool.dispatch(job_b2)
    assert server.sent[-1] == ("ResidentAnalyzer-1", "job-b2")
