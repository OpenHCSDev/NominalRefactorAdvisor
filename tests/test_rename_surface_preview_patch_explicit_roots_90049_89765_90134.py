"""Regression tests for #nra 90049, 89765/89827/89921, and 90134."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.declaration_authority_rename import (
    _ModuleDynamicNameSurfaceIndex,
)
from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import RetainedPreviewPatch
from nominal_refactor_advisor.operation_journal import OperationJournal
from nominal_refactor_advisor.operation_recovery import main as operation_recovery_main
from nominal_refactor_advisor.runtime_layout import RuntimeRef


def test_comment_name_surface_error_reports_exact_line_and_excerpt(tmp_path: Path) -> None:
    src_file = tmp_path / "picker.py"
    src_file.write_text(
        "def helper() -> int:\n"
        "    # Legacy RemoteProviderLoginOutput note referencing old host\n"
        "    return 1\n",
        encoding="utf-8",
    )
    parsed = parse_python_modules(src_file, use_parse_cache=False)[0]
    surface = parsed.fact(_ModuleDynamicNameSurfaceIndex)
    message = surface.format_comment_surface_error(
        parsed.file_path,
        "RemoteProviderLoginOutput",
        re.compile(r"\bRemoteProviderLoginOutput\b"),
    )
    assert f"{parsed.file_path}:2:" in message
    assert "L2:" in message
    assert "Legacy RemoteProviderLoginOutput note" in message
    assert "Update or remove the comment mention" in message


def test_retained_preview_patch_show_diff_and_fail_closed_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    src = repo / "wire.py"
    src.write_text(
        "class LoginGeometry:\n"
        "    def area(self) -> int:\n"
        "        return 1\n"
        "\n"
        "def keep() -> int:\n"
        "    return 2\n",
        encoding="utf-8",
    )
    dst = repo / "terminal_wire.py"

    receipt_home = tmp_path / "operations"
    op = OperationIdentity.parse("a" * 32)
    op_dir = receipt_home / op.hex
    op_dir.mkdir(parents=True)
    (op_dir / "runtime").symlink_to(RuntimeRef.running().root, target_is_directory=True)
    (op_dir / "source").symlink_to(
        Path(__file__).resolve().parents[1] / "nominal_refactor_advisor",
        target_is_directory=True,
    )

    monkeypatch.setattr(
        OperationJournal,
        "default",
        classmethod(lambda cls: OperationJournal(receipt_home)),
    )
    with HeavyRun.entered(operation=op):
        exit_code = run_codemod_argv(
            [
                "extract",
                str(src),
                str(dst),
                "--roots",
                "LoginGeometry",
                "--root",
                str(repo),
            ]
        )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert f"nra operation {op.hex} --show-diff" in out
    assert f"nra operation {op.hex} --apply" in out
    assert not dst.exists()

    patch_path = OperationJournal(receipt_home).preview_patch_path(op)
    assert patch_path.is_file()

    # 1. --show-diff prints the exact unified diff without re-proving
    diff_exit = operation_recovery_main(
        [op.hex, "--receipt-home", str(receipt_home), "--show-diff"]
    )
    assert diff_exit == 0
    diff_out = capsys.readouterr().out
    assert "class LoginGeometry" in diff_out

    # 2. Drift detection refuses to write ANY file if source changed
    original_src = src.read_text(encoding="utf-8")
    src.write_text(original_src + "# drifted\n", encoding="utf-8")
    drift_exit = operation_recovery_main(
        [op.hex, "--receipt-home", str(receipt_home), "--apply"]
    )
    assert drift_exit == 1
    drift_err = capsys.readouterr().err
    assert "drifted" in drift_err
    assert not dst.exists()

    # 3. Restore original file -> --apply succeeds cleanly
    src.write_text(original_src, encoding="utf-8")
    apply_exit = operation_recovery_main(
        [op.hex, "--receipt-home", str(receipt_home), "--apply"]
    )
    assert apply_exit == 0
    apply_out = capsys.readouterr().out
    assert "APPLIED retained preview patch" in apply_out
    assert dst.is_file()
    assert "class LoginGeometry" in dst.read_text(encoding="utf-8")


def test_parse_module_roots_skips_foreign_syntax_in_workspace_cache(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = tmp_path / "batch_neighbourhoods.py"
    good.write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    foreign_dir = tmp_path / "xdg" / "cache" / "Fiji" / "plugins"
    foreign_dir.mkdir(parents=True)
    foreign = foreign_dir / "Cover_Maker.py"
    foreign.write_text("print dbpath\n", encoding="utf-8")

    modules = parse_python_modules(tmp_path, use_parse_cache=False)
    parsed_paths = {m.path.resolve() for m in modules}
    assert good.resolve() in parsed_paths
    assert foreign.resolve() not in parsed_paths
    err = capsys.readouterr().err
    assert "skipped 1 non-Python-3 file(s)" in err
    assert "Cover_Maker.py" in err

    # Explicit single broken file still raises SyntaxError
    with pytest.raises(SyntaxError):
        parse_python_modules(foreign, use_parse_cache=False)
