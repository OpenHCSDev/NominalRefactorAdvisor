from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.resident_analyzer import ResidentAnalyzer
from nominal_refactor_advisor.worker_plan import NraHostProcesses


class _IdleConn:
    def __init__(self) -> None:
        self.polls = 0
        self.closed = False

    def poll(self, timeout: float) -> bool:
        self.polls += 1
        return False

    def close(self) -> None:
        self.closed = True


def test_current_footprint_kib_includes_vmswap(monkeypatch) -> None:
    sample = "Name:\tpython\nVmRSS:\t820000 kB\nVmSwap:\t246000 kB\n"
    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if str(self) == "/proc/self/status":
            return sample
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    assert NraHostProcesses.current_footprint_kib() == 1_066_000


def test_enforce_rss_ceiling_recycles_when_footprint_exceeds_limit(monkeypatch) -> None:
    analyzer = ResidentAnalyzer(_IdleConn(), lambda x: x, lambda e: e)  # type: ignore[arg-type]
    shed_calls = 0

    def fake_shed(*, recycle_if_fragmented: bool = False) -> None:
        nonlocal shed_calls
        shed_calls += 1

    monkeypatch.setattr(analyzer, "_shed_caches", fake_shed)
    monkeypatch.setattr(NraHostProcesses, "current_footprint_kib", classmethod(lambda cls: 1_200 * 1024))
    analyzer._enforce_rss_ceiling()
    assert shed_calls == 1
    assert analyzer._recycle_requested is True


def test_serve_recycles_idle_bloated_worker(monkeypatch) -> None:
    conn = _IdleConn()
    analyzer = ResidentAnalyzer(conn, lambda x: x, lambda e: e)  # type: ignore[arg-type]
    analyzer._IDLE_POLL_SECONDS = 0.0
    analyzer._IDLE_SHED_SECONDS = 0.0
    monkeypatch.setattr(NraHostProcesses, "current_footprint_kib", classmethod(lambda cls: 600 * 1024))
    analyzer.serve()
    assert analyzer._recycle_requested is True
    assert conn.polls == 1
