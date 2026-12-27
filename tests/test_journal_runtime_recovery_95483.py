"""Regression tests for journal-owned runtime retention and missing-runtime recovery (#95483)."""

from __future__ import annotations
import ast

import json
import os
import pickle
from pathlib import Path

import pytest
from zmqruntime.messages import ExecutionRecord

from nominal_refactor_advisor import operation_recovery
from nominal_refactor_advisor.heavy_run_envelope import SubmittedInputReceipt
from nominal_refactor_advisor.heavy_run_messages import CapturedSourceRequest
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import (
    LiveRecordedRuntime,
    MissingRecordedRuntime,
    OperationJournal,
    ReapedRun,
)
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef


def _make_fake_runtime(layout: RuntimeLayout, name: str, *, mtime: float) -> Path:
    rt = layout.runtimes / name
    pkg = rt / "lib" / "python3.14" / "site-packages" / "nominal_refactor_advisor"
    pkg.mkdir(parents=True, exist_ok=True)
    (rt / "bin").mkdir(parents=True, exist_ok=True)
    (rt / "bin" / "python").write_text("#!/bin/sh\n")
    os.utime(rt, (mtime, mtime))
    return rt


def _make_operation_dir(
    layout: RuntimeLayout,
    op_hex: str,
    runtime_target: Path,
    *,
    mtime: float,
    source_target: Path | None = None,
) -> Path:
    op_dir = layout.operations / op_hex
    op_dir.mkdir(parents=True, exist_ok=True)
    (op_dir / "runtime").symlink_to(runtime_target, target_is_directory=True)
    src_target = (
        source_target
        if source_target is not None
        else runtime_target / "lib" / "python3.14" / "site-packages" / "nominal_refactor_advisor"
    )
    (op_dir / "source").symlink_to(src_target, target_is_directory=True)
    receipt = op_dir / "receipt"
    receipt.write_bytes(b"placeholder")
    os.utime(receipt, (mtime, mtime))
    os.utime(op_dir, (mtime, mtime))
    return op_dir


def test_prune_preserves_recent_journal_owned_runtime_and_prunes_expired(tmp_path: Path) -> None:
    layout = RuntimeLayout(tmp_path / "home", tmp_path / "bin")
    layout.runtimes.mkdir(parents=True)
    layout.operations.mkdir(parents=True)

    now = 2_000_000_000.0
    rt_newest = _make_fake_runtime(layout, "rt_newest", mtime=now)
    rt_journal_live = _make_fake_runtime(layout, "rt_journal_live", mtime=now - 500)
    rt_journal_expired = _make_fake_runtime(layout, "rt_journal_expired", mtime=now - 10_000)
    rt_unreferenced = _make_fake_runtime(layout, "rt_unreferenced", mtime=now - 20_000)
    layout.current.symlink_to(rt_newest, target_is_directory=True)

    _make_operation_dir(layout, "a" * 32, rt_journal_live, mtime=1.0)
    _make_operation_dir(layout, "b" * 32, rt_journal_expired, mtime=1.0)

    live_op_dir = layout.operations / ("a" * 32)
    os.utime(live_op_dir / "receipt", None)
    os.utime(live_op_dir, None)

    with layout.writing() as writer:
        removed = layout.prune_unreferenced_runtimes(
            writer,
            keep_newest=1,
            journal_retention_seconds=3600.0,
        )

    removed_names = {p.name for p in removed}
    assert "rt_newest" not in removed_names
    assert "rt_journal_live" not in removed_names
    assert rt_journal_live.is_dir()
    assert "rt_journal_expired" in removed_names
    assert "rt_unreferenced" in removed_names
    assert not rt_journal_expired.exists()
    assert not rt_unreferenced.exists()


def test_recorded_runtime_returns_missing_for_dangling_and_raises_for_unknown_op(
    tmp_path: Path,
) -> None:
    layout = RuntimeLayout(tmp_path / "home", tmp_path / "bin")
    layout.runtimes.mkdir(parents=True)
    layout.operations.mkdir(parents=True)
    journal = OperationJournal(layout.operations)

    missing_op = OperationIdentity.parse("c" * 32)
    with pytest.raises(FileNotFoundError):
        journal.recorded_runtime(missing_op)

    pruned_rt = layout.runtimes / "5b967cdd3a6b4b239f2b292e22ac8f82"
    op_id = OperationIdentity.parse("9be0c8f7cbac431ea9599cbacbe4058c")
    _make_operation_dir(layout, op_id.hex, pruned_rt, mtime=1.0)

    binding = journal.recorded_runtime(op_id)
    assert isinstance(binding, MissingRecordedRuntime)
    assert not binding.needs_reexec()
    meta = binding.metadata_fields()
    assert meta["runtime"] == str(pruned_rt)
    assert meta["runtime_missing"] is True

    live_rt = _make_fake_runtime(layout, "live_rt_1234", mtime=1.0)
    live_op = OperationIdentity.parse("d" * 32)
    _make_operation_dir(layout, live_op.hex, live_rt, mtime=1.0)
    live_binding = journal.recorded_runtime(live_op)
    assert isinstance(live_binding, LiveRecordedRuntime)
    assert live_binding.owner == RuntimeRef(live_rt)


def test_operation_recovery_reports_retained_state_when_old_runtime_pruned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = RuntimeLayout(tmp_path / "home", tmp_path / "bin")
    layout.operations.mkdir(parents=True)
    journal = OperationJournal(layout.operations)

    op_id = OperationIdentity.parse("9be0c8f7cbac431ea9599cbacbe4058c")
    pruned_rt = layout.runtimes / "5b967cdd3a6b4b239f2b292e22ac8f82"
    op_dir = _make_operation_dir(layout, op_id.hex, pruned_rt, mtime=1.0)

    request = CapturedSourceRequest(
        argv=("--diff-base", "origin/main"),
        cwd=str(tmp_path),
        virtual_env="",
        code="deadbeef",
        operation=op_id,
        reader_roots=(tmp_path,),
    )
    inputs_receipt = SubmittedInputReceipt(
        roots=(tmp_path,),
        module_count=3,
        source_bytes=420,
        workload_digest="abc123",
    )
    record = ExecutionRecord(
        execution_id="exec-1",
        subject_id=op_id.hex,
        status="cancelled",
    )
    receipt = ReapedRun(request=request, inputs=inputs_receipt, record=record)
    with (op_dir / journal.RECEIPT_ARTIFACT).open("wb") as handle:
        pickle.dump(receipt, handle)

    exit_code = operation_recovery.main(
        [op_id.hex, "--receipt-home", str(layout.operations)]
    )
    assert exit_code == 0
    payload = ast.literal_eval(capsys.readouterr().out)
    assert payload["operation"] == op_id.hex
    assert payload["state"] == "ReapedRun"
    assert payload["outcome"] == "cancelled"
    assert payload["runtime"] == str(pruned_rt)
    assert payload["runtime_missing"] is True
    assert payload["recovered_with_runtime"] == str(RuntimeRef.running().root)

    req_exit = operation_recovery.main(
        [op_id.hex, "--receipt-home", str(layout.operations), "--show-request"]
    )
    assert req_exit == 0
    req_out = capsys.readouterr().out
    assert "--diff-base" in req_out
