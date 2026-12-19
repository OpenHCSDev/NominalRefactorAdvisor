from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.heavy_run_messages import CapturedSourceRequest
from nominal_refactor_advisor.heavy_run_envelope import (
    HeavyAnswer,
    OperationIdentity,
)
from nominal_refactor_advisor.operation_journal import (
    CancelledBeforeAdmission,
    LocalCancelledRun,
    LocalCompletedRun,
    LocalRunningRun,
    LocalWaitingRun,
    OperationJournal,
    SubmittedInputReceipt,
)
from nominal_refactor_advisor.operation_recovery import main as operation_recovery_main


def _seed_local_operation(
    tmp_path: Path,
    *,
    running: bool,
    owner: ProcessIdentity | None,
) -> tuple[OperationJournal, OperationIdentity]:
    journal = OperationJournal(tmp_path / "operations")
    op = OperationIdentity.parse(uuid.uuid4().hex)
    request = CapturedSourceRequest(
        argv=("--diff-base", "origin/main"),
        cwd=str(tmp_path),
        virtual_env="",
        code="deadbeef",
        operation=op,
        reader_roots=(tmp_path,),
    )
    inputs = SubmittedInputReceipt(
        roots=(tmp_path,),
        module_count=1,
        source_bytes=16,
        workload_digest="abc123",
    )
    directory = journal.directory(op)
    directory.mkdir(parents=True, exist_ok=True)
    # Point runtime/source symlinks at the current interpreter + repo so recovery stays in-process.
    (directory / "runtime").symlink_to(tmp_path / "pruned-runtime", target_is_directory=True)
    pkg_dir = Path(__file__).resolve().parent.parent / "nominal_refactor_advisor"
    (directory / "source").symlink_to(pkg_dir, target_is_directory=True)
    receipt = (
        LocalRunningRun(request, inputs, owner=owner)
        if running
        else LocalWaitingRun(request, inputs, owner=owner)
    )
    journal._write(directory, receipt)
    return journal, op


def test_cancel_local_running_terminates_live_process_and_records_reaped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        owner = ProcessIdentity.for_pid(proc.pid)
        journal, op = _seed_local_operation(tmp_path, running=True, owner=owner)

        exit_code = operation_recovery_main(
            [op.hex, "--receipt-home", str(journal.home), "--cancel", "--wait", "5"]
        )
        assert exit_code == 0
        proc.wait(timeout=5)
        assert proc.poll() is not None

        payload = json.loads(capsys.readouterr().out)
        assert payload["state"] == "LocalCancelledRun"
        assert payload["outcome"] == "CANCELLED"
        assert payload["execution_reaped"] is True
        retained = journal.read(op)
        assert isinstance(retained, LocalCancelledRun)
        retained.require_reaped()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_cancel_local_waiting_terminates_live_process_before_admission(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        owner = ProcessIdentity.for_pid(proc.pid)
        journal, op = _seed_local_operation(tmp_path, running=False, owner=owner)

        exit_code = operation_recovery_main(
            [op.hex, "--receipt-home", str(journal.home), "--cancel", "--wait", "5"]
        )
        assert exit_code == 0
        proc.wait(timeout=5)
        assert proc.poll() is not None

        payload = json.loads(capsys.readouterr().out)
        assert payload["state"] == "CancelledBeforeAdmission"
        assert payload["outcome"] == "CANCELLED_BEFORE_ADMISSION"
        assert isinstance(journal.read(op), CancelledBeforeAdmission)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_cancel_local_running_without_recorded_owner_reports_truthful_error(
    tmp_path: Path,
) -> None:
    journal, op = _seed_local_operation(tmp_path, running=True, owner=None)
    receipt = journal.read(op)
    with pytest.raises(RuntimeError, match="LocalRunningRun.*no recorded local process identity"):
        receipt.cancel(lambda _eid: receipt)


def test_cancel_local_timeout_returns_124_and_keeps_running_state(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    owner = ProcessIdentity.current()
    journal, op = _seed_local_operation(tmp_path, running=True, owner=owner)

    with patch.object(ProcessIdentity, "terminate", return_value=False):
        exit_code = operation_recovery_main(
            [op.hex, "--receipt-home", str(journal.home), "--cancel", "--wait", "0.1"]
        )

    assert exit_code == 124
    captured = capsys.readouterr()
    assert "did not exit within" in captured.err
    payload = json.loads(captured.out)
    assert payload["state"] == "LocalRunningRun"
    assert payload["execution_reaped"] is False
    assert payload["local_pid"] == owner.pid


def test_local_cancelled_preserves_already_completed_receipt(tmp_path: Path) -> None:
    journal, op = _seed_local_operation(tmp_path, running=True, owner=None)
    receipt = journal.read(op)
    completed = receipt.local_completed(HeavyAnswer.message(0, "done\n"))
    assert isinstance(completed, LocalCompletedRun)
    assert completed.local_cancelled() is completed
