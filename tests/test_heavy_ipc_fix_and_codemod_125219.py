"""Regression tests for #125219: heavy-server Python request serialization for nra fix and nra codemod."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.cli import CliCommand, CodemodFixCliCommand
from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    _build_codemod_parser,
    _registered_codemod_verbs,
)
from nominal_refactor_advisor.heavy_run_envelope import HeavyRequest


def test_nra_fix_bulk_and_frontier_select_codemod_fix_command_and_roundtrip_heavy_request(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text("class Example:\n    pass\n", encoding="utf-8")

    bulk_cmd = CliCommand.from_argv(
        (str(sample), "--codemod-synthesize-plan", "--codemod-apply", "--drop-failing")
    )
    assert bulk_cmd.selected_command_type is CodemodFixCliCommand
    roundtrip = HeavyRequest.from_source(bulk_cmd.heavy_request.source())
    assert roundtrip.execution_options.command is CodemodFixCliCommand

    frontier_cmd = CliCommand.from_argv(
        (str(tmp_path), "--codemod-synthesize-plan")
    )
    assert frontier_cmd.selected_command_type is CodemodFixCliCommand


def test_all_registered_codemod_verbs_roundtrip_heavy_request_source(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "router_entry.py"
    sample.write_text("class Entry:\n    pass\n", encoding="utf-8")

    cm_argv = ("materialize-dynamic-factory", str(sample), "--root", str(tmp_path), "--apply")
    args = _build_codemod_parser().parse_args(list(cm_argv))
    verb_cls = _registered_codemod_verbs()[args.verb]
    inv = CodemodInvocation(
        argv=("codemod", *cm_argv),
        args=args,
        verb_cls=verb_cls,
        submitted_options=None,
    )
    source = inv.heavy_request.source()
    assert "<lambda>" not in source
    restored = HeavyRequest.from_source(source)
    assert restored.execution_options.verb_name == "materialize-dynamic-factory"
    assert restored.execution_options.verb is verb_cls
