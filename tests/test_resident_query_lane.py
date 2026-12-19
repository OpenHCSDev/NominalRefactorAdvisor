"""Tests for routing `nra query` through the resident server lane."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nominal_refactor_advisor.heavy_run_client import HeavyRunClient
from nominal_refactor_advisor.heavy_run_envelope import HeavyRequest
from nominal_refactor_advisor.heavy_run_messages import QueryInvocation, QueryRequest
from nominal_refactor_advisor.heavy_run_reservations import ResidentDiffLane, ResidentQueryLane
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory


def test_resident_query_lane_uses_resident_backend_with_fast_priority() -> None:
    lane = ResidentQueryLane()
    diff_lane = ResidentDiffLane()
    assert lane.lane_name == "resident-query"
    assert lane.priority == 0
    assert lane.priority < diff_lane.priority
    assert lane.cold_max_kib <= 524_288
    backends = SimpleNamespace(resident_backend="RESIDENT_POOL")
    assert lane.select_backend(backends) == "RESIDENT_POOL"


def test_query_request_round_trip_and_contextvar_cwd_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pkg = tmp_path / "sample_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text("class ResidentTarget:\n    value: int = 1\n", encoding="utf-8")

    with ExecutionWorkingDirectory.activated(tmp_path):
        invocation = QueryInvocation(
            query_argv=("symbol", "ResidentTarget", "--root", ".", "--json", "--no-cache"),
            primary_root=tmp_path.resolve(),
            reader_roots=(tmp_path.resolve(),),
        )
        request = invocation.heavy_request
        assert isinstance(request, QueryRequest)
        assert isinstance(request.admission_lane, ResidentQueryLane)
        assert request.cancels_on_caller_exit is True
        assert request.resource_directory == str(tmp_path.resolve())

        rebuilt = HeavyRequest.from_source(request.source())
        assert isinstance(rebuilt, QueryRequest)
        assert rebuilt.invocation.query_argv == request.invocation.query_argv
        assert rebuilt.invocation.primary_root == request.invocation.primary_root

        code = rebuilt.invoke()
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert "ResidentTarget" in json.dumps(payload)


def test_run_query_argv_routes_through_heavy_run_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "mod.py").write_text("class Alpha:\n    pass\n", encoding="utf-8")
    captured: list[HeavyRequest] = []

    class _FakeOutcome:
        def result(self, own: object) -> int:
            assert callable(own)
            return int(own())

    def _fake_outcome(cls: type[HeavyRunClient], request: HeavyRequest) -> _FakeOutcome:
        captured.append(request)
        return _FakeOutcome()

    monkeypatch.setattr(HeavyRunClient, "outcome", classmethod(_fake_outcome))
    code = run_query_argv(
        ["symbol", "Alpha", "--root", str(tmp_path), "--json", "--no-cache"],
        use_heavy_run=True,
    )
    assert code == 0
    assert len(captured) == 1
    assert isinstance(captured[0], QueryRequest)
    assert isinstance(captured[0].admission_lane, ResidentQueryLane)


def test_nra_cli_query_subcommand_enables_heavy_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from nominal_refactor_advisor import nra_cli, query

    seen: list[tuple[tuple[str, ...], bool]] = []

    def fake_run_query_argv(argv, *, use_heavy_run: bool = False) -> int:
        seen.append((tuple(argv), use_heavy_run))
        return 0

    monkeypatch.setattr(query, "run_query_argv", fake_run_query_argv)
    assert nra_cli._QuerySubcommand.run(("symbol", "Foo")) == 0
    assert seen == [(("symbol", "Foo"), True)]
