from __future__ import annotations

import time
from pathlib import Path

from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._family_member_flattened_to_builtin import (
    FamilyMemberFlattenedToBuiltinDetector,
)
from nominal_refactor_advisor.heavy_run_progress import (
    HeavyRunProgress,
    ReadySeedProgress,
    StructuralProgress,
    WaitingOnSeedProgress,
)
from nominal_refactor_advisor.heavy_run_zygote import (
    Zygote,
    ProgressedJob,
    RunningJob,
    WarmBuildSlot,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.worker_plan import _fork_map_batches


def test_family_member_flattened_detects_mixed_types_and_caches_mro(tmp_path: Path) -> None:
    (tmp_path / "family.py").write_text(
        "class Base:\n"
        "    code = 0\n"
        "class IntMember(Base):\n"
        "    code = 1\n"
        "class StrMember(Base):\n"
        "    code = '1'\n"
        "class PlainChild(IntMember):\n"
        "    pass\n"
        "def flatten_a(item: Base) -> str:\n"
        "    return str(item.code)\n"
        "def flatten_b(item: Base) -> str:\n"
        "    return str(item.code)\n"
    )
    with ScanCache.scope():
        modules = parse_python_module_roots([tmp_path])
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        authority = class_index.declared_mro_authority
        prefix_first = authority.lookup_prefix("family.PlainChild")
        prefix_second = authority.lookup_prefix("family.PlainChild")
        assert prefix_first is prefix_second
        assert tuple(entry.symbol for entry in prefix_first) == (
            "family.PlainChild",
            "family.IntMember",
            "family.Base",
        )
        findings = FamilyMemberFlattenedToBuiltinDetector().detect_focused_report_scope(
            modules, DetectorConfig(), lambda _path: True
        )
        assert len(findings) == 2


def test_attach_baseline_emits_ready_seed_progress_once() -> None:
    sent: list[object] = []

    class _FakeServer:
        def send(self, msg: object) -> None:
            sent.append(msg)

    class _FakeBuild:
        def __init__(self, ready: bool) -> None:
            self._ready = ready

        def progress(self, key: str) -> HeavyRunProgress:
            return ReadySeedProgress(key) if self._ready else WaitingOnSeedProgress(key)

    class _FakeSlot:
        def __init__(self, ready: bool) -> None:
            self.key = "deadbeef"
            self.build = _FakeBuild(ready)
            self.waiting: set[int] = set()
            self._ready = ready

        def deliver(self) -> list[int]:
            if self._ready:
                self.waiting.clear()
            return []

    class _FakeJob:
        def __init__(self, job_id: str) -> None:
            self.job_id = job_id

    class _FakeRunning:
        def __init__(self, pid: int, job_id: str) -> None:
            self.pid = pid
            self.job = _FakeJob(job_id)

        def borrow_baseline(self, slot: _FakeSlot) -> None:
            slot.waiting.add(self.pid)

    class _FakeAdmission:
        def __init__(self, running: _FakeRunning) -> None:
            self.running = {running.pid: running}

    zygote = object.__new__(Zygote)
    zygote.server = _FakeServer()  # type: ignore[assignment]

    # Warm seed: delivered immediately -> exactly 1 ReadySeedProgress
    running_warm = _FakeRunning(101, "job-warm")
    zygote.admission = _FakeAdmission(running_warm)  # type: ignore[assignment]
    warm_slot = _FakeSlot(ready=True)
    zygote._attach_baseline(running_warm, warm_slot)  # type: ignore[arg-type]
    assert len(sent) == 1
    assert isinstance(sent[0], ProgressedJob)
    assert isinstance(sent[0].progress, ReadySeedProgress)

    # Cold seed: stays waiting -> exactly 1 WaitingOnSeedProgress
    sent.clear()
    running_cold = _FakeRunning(102, "job-cold")
    zygote.admission = _FakeAdmission(running_cold)  # type: ignore[assignment]
    cold_slot = _FakeSlot(ready=False)
    zygote._attach_baseline(running_cold, cold_slot)  # type: ignore[arg-type]
    assert len(sent) == 1
    assert isinstance(sent[0], ProgressedJob)
    assert isinstance(sent[0].progress, WaitingOnSeedProgress)


def test_fork_map_batches_runs_with_progress_label() -> None:
    published: list[HeavyRunProgress] = []
    previous = HeavyRunProgress._publisher
    HeavyRunProgress.publish_through(published.append)
    try:
        results = _fork_map_batches(
            ["alpha", "beta", "gamma"],
            2,
            lambda batch: [item.upper() for item in batch],
            progress_label="Running test batch",
            item_label=lambda item: item,
        )
        assert results == ["ALPHA", "BETA", "GAMMA"]
        # Fast batch (<5s) should not spam progress events
        assert published == []
    finally:
        HeavyRunProgress.publish_through(previous)
