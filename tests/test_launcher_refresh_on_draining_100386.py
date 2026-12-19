"""Regression tests for pre-submission CoordinatorDraining launcher refresh (100386)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from nominal_refactor_advisor import heavy_run_client, nra_cli
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorDraining, DrainingCoordinator
from nominal_refactor_advisor.runtime_layout import RuntimeRef


def test_draining_coordinator_carries_root_and_published_paths(tmp_path: Path) -> None:
    old_root = tmp_path / "runtimes" / "old_rt"
    new_root = tmp_path / "runtimes" / "new_rt"
    draining = DrainingCoordinator(old_root, new_root)

    with pytest.raises(CoordinatorDraining) as exc_info:
        draining.require_admission()

    assert exc_info.value.root == old_root
    assert exc_info.value.published == new_root
    assert "not submitted" in str(exc_info.value)


def test_process_main_refreshes_published_launcher_on_pre_submission_draining(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old_root = tmp_path / "runtimes" / "27300fcc"
    new_root = tmp_path / "runtimes" / "5d1c5254"
    launcher = new_root / "bin" / "nra"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n")
    fake_cli = old_root / "lib" / "python3.14" / "site-packages" / "nominal_refactor_advisor" / "nra_cli.py"
    fake_cli.parent.mkdir(parents=True)
    fake_cli.write_text("")

    monkeypatch.setattr(nra_cli, "__file__", str(fake_cli))
    monkeypatch.setattr(RuntimeRef, "running", classmethod(lambda cls: RuntimeRef(old_root)))
    monkeypatch.setattr(sys, "argv", ["nra", "query", "symbol", "Foo", "--source"])
    monkeypatch.delenv(nra_cli._LAUNCHER_REFRESH_ENV, raising=False)

    def _raise_draining(running: RuntimeRef, raw_argv: tuple[str, ...]) -> int:
        del running, raw_argv
        DrainingCoordinator(old_root, new_root).require_admission()
        return 0

    monkeypatch.setattr(nra_cli, "_dispatch_process_main", _raise_draining)

    execv_calls: list[tuple[str, list[str]]] = []

    def _fake_execv(path: str, args: list[str]) -> None:
        execv_calls.append((path, list(args)))

    monkeypatch.setattr(os, "execv", _fake_execv)

    assert nra_cli.process_main() == 0
    assert execv_calls == [
        (str(launcher), [str(launcher), "query", "symbol", "Foo", "--source"]),
    ]
    assert os.environ.get(nra_cli._LAUNCHER_REFRESH_ENV) == "1"
    stderr = capsys.readouterr().err
    assert "re-launching through the published nra launcher" in stderr


def test_process_main_stops_refreshing_at_max_refreshes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    old_root = tmp_path / "runtimes" / "27300fcc"
    new_root = tmp_path / "runtimes" / "5d1c5254"
    launcher = new_root / "bin" / "nra"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n")
    fake_cli = old_root / "lib" / "python3.14" / "site-packages" / "nominal_refactor_advisor" / "nra_cli.py"
    fake_cli.parent.mkdir(parents=True)
    fake_cli.write_text("")

    monkeypatch.setattr(nra_cli, "__file__", str(fake_cli))
    monkeypatch.setattr(RuntimeRef, "running", classmethod(lambda cls: RuntimeRef(old_root)))
    monkeypatch.setattr(sys, "argv", ["nra", "query", "symbol", "Foo"])
    monkeypatch.setenv(nra_cli._LAUNCHER_REFRESH_ENV, str(nra_cli._MAX_LAUNCHER_REFRESHES))

    def _raise_draining(running: RuntimeRef, raw_argv: tuple[str, ...]) -> int:
        del running, raw_argv
        DrainingCoordinator(old_root, new_root).require_admission()
        return 0

    monkeypatch.setattr(nra_cli, "_dispatch_process_main", _raise_draining)

    execv_calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(os, "execv", lambda path, args: execv_calls.append((path, list(args))))

    assert nra_cli.process_main() == 1
    assert execv_calls == []
    stderr = capsys.readouterr().err
    assert "NRA runtime changed" in stderr


def test_process_main_does_not_refresh_source_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = tmp_path / "runtimes" / "27300fcc"
    old_root.mkdir(parents=True)
    new_root = tmp_path / "runtimes" / "5d1c5254"
    launcher = new_root / "bin" / "nra"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n")
    checkout_cli = tmp_path / "checkout" / "nominal_refactor_advisor" / "nra_cli.py"
    checkout_cli.parent.mkdir(parents=True)
    checkout_cli.write_text("")

    monkeypatch.setattr(nra_cli, "__file__", str(checkout_cli))
    monkeypatch.setattr(RuntimeRef, "running", classmethod(lambda cls: RuntimeRef(old_root)))
    monkeypatch.setattr(sys, "argv", ["nra", "query", "symbol", "Foo"])
    monkeypatch.delenv(nra_cli._LAUNCHER_REFRESH_ENV, raising=False)

    def _raise_draining(running: RuntimeRef, raw_argv: tuple[str, ...]) -> int:
        del running, raw_argv
        DrainingCoordinator(old_root, new_root).require_admission()
        return 0

    monkeypatch.setattr(nra_cli, "_dispatch_process_main", _raise_draining)

    execv_calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(os, "execv", lambda path, args: execv_calls.append((path, list(args))))

    assert nra_cli.process_main() == 1
    assert execv_calls == []


def test_heavy_run_client_raises_coordinator_draining_when_unaccepted_after_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_root = tmp_path / "runtimes" / "27300fcc"
    new_root = tmp_path / "runtimes" / "5d1c5254"
    pkg_file = old_root / "lib" / "python3.14" / "site-packages" / "nominal_refactor_advisor" / "heavy_run_client.py"
    pkg_file.parent.mkdir(parents=True)
    pkg_file.write_text("")

    class _Manifest:
        revision = "27300fccdc79455eb31017565bc6d637"

    class _FakeRuntime:
        root = old_root
        manifest = _Manifest()

    class _FakeJournal:
        def prepare(self, request: Any) -> None:
            del request

    class _StepLifetime:
        def __init__(self) -> None:
            self.calls = 0

        def refreshed(self) -> Any:
            self.calls += 1
            if self.calls == 1:
                return self
            return DrainingCoordinator(old_root, new_root)

        def require_admission(self) -> None:
            return

    lifetime = _StepLifetime()
    monkeypatch.setattr(heavy_run_client, "__file__", str(pkg_file))
    monkeypatch.setattr(heavy_run_client.CoordinatorLifetime, "running", classmethod(lambda cls: lifetime))
    monkeypatch.setattr(heavy_run_client.OperationJournal, "default", classmethod(lambda cls: _FakeJournal()))
    monkeypatch.setattr(heavy_run_client.RuntimeRef, "running", classmethod(lambda cls: _FakeRuntime()))

    class _FakeClient:
        def __init__(self, request: Any) -> None:
            del request

        def connect(self, timeout: float) -> bool:
            del timeout
            return True

        def submit_execution(self, request: Any) -> dict[str, Any]:
            del request
            return {"status": "error", "error": "draining"}

        def disconnect(self) -> None:
            return

    monkeypatch.setattr(heavy_run_client, "HeavyRunClient", type(
        "_TestClient",
        (heavy_run_client.HeavyRunClient,),
        {
            "__init__": _FakeClient.__init__,
            "connect": _FakeClient.connect,
            "submit_execution": _FakeClient.submit_execution,
            "disconnect": _FakeClient.disconnect,
        },
    ))

    class _FakeOp:
        hex = "deadbeef" * 4

    class _FakeRequest:
        operation = _FakeOp()

    with pytest.raises(CoordinatorDraining) as exc_info:
        heavy_run_client.HeavyRunClient.outcome(_FakeRequest())  # type: ignore[arg-type]

    assert exc_info.value.root == old_root
    assert exc_info.value.published == new_root
