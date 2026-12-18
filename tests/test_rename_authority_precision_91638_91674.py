"""Regression tests for #nra 91638 and 91674 rename authority precision."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod import rename_class_member
from nominal_refactor_advisor.declaration_authority_rename import (
    DeclarationAuthorityRenameProof,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_top_level_rename_ignores_unrelated_prose_string_surface_91638(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(repo / "toad" / "__init__.py", "")
    cmd_file = _write(
        repo / "toad" / "terminal_execution.py",
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Command:\n"
        "    shell_command: tuple[str, ...]\n",
    )
    runner_file = _write(
        repo / "toad" / "runner.py",
        "from toad.terminal_execution import Command\n\n"
        "def run(cmd: Command) -> tuple[str, ...]:\n"
        "    return cmd.shell_command\n",
    )
    _write(repo / "cli_bridges" / "__init__.py", "")
    bridge_file = _write(
        repo / "cli_bridges" / "antigravity_cloud.py",
        "from typing import ClassVar\n\n"
        "class CloudBridge:\n"
        "    # Command output marker for bridge logs\n"
        '    COMMAND_OUTPUT_MARKER: ClassVar[str] = "Command output:\\n"\n',
    )

    parsed = tuple(parse_python_modules(repo, use_parse_cache=False))
    proof = DeclarationAuthorityRenameProof.require_binding(
        parsed,
        source_path=str(cmd_file.resolve()),
        binding_name="Command",
        new_name="ShellCommand",
    )
    changed_paths = {
        m.module.file_path
        for m in proof.modules
        if (m.declaration is not None or m.imports or m.direct_references or m.qualified_references or m.annotation_references)
    }
    assert str(cmd_file.resolve()) in changed_paths
    assert str(runner_file.resolve()) in changed_paths
    assert str(bridge_file.resolve()) not in changed_paths


def test_top_level_rename_still_refuses_consumer_or_qualified_dynamic_strings_91638(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _write(repo / "toad" / "__init__.py", "")
    cmd_file = _write(
        repo / "toad" / "terminal_execution.py",
        "class Command:\n"
        "    pass\n",
    )
    _write(
        repo / "toad" / "dynamic_consumer.py",
        "from toad import terminal_execution\n\n"
        "def load() -> object:\n"
        '    return getattr(terminal_execution, "Command")\n',
    )

    parsed = tuple(parse_python_modules(repo, use_parse_cache=False))
    with pytest.raises(ValueError, match="string name surface"):
        DeclarationAuthorityRenameProof.require_binding(
            parsed,
            source_path=str(cmd_file.resolve()),
            binding_name="Command",
            new_name="ShellCommand",
        )


def test_member_rename_allows_typed_rebound_parameter_in_unrelated_module_91674(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _write(repo / "toad" / "__init__.py", "")
    cmd_file = _write(
        repo / "toad" / "terminal_execution.py",
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Command:\n"
        "    shell_command: tuple[str, ...]\n\n"
        "def read_cmd(cmd: Command) -> tuple[str, ...]:\n"
        "    return cmd.shell_command\n",
    )
    _write(repo / "registry" / "__init__.py", "")
    registry_file = _write(
        repo / "registry" / "thread_management.py",
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class NativeArguments:\n"
        "    argv: tuple[str, ...]\n\n"
        "    def with_thinking(self) -> 'NativeArguments':\n"
        "        return self\n\n"
        "def native_launch_arguments(arguments: NativeArguments) -> tuple[str, ...]:\n"
        "    arguments = arguments.with_thinking()\n"
        "    return arguments.argv\n",
    )

    result = rename_class_member(
        cmd_file,
        "Command",
        "shell_command",
        "argv",
        paths=[repo],
        apply=True,
    )
    assert str(cmd_file.resolve()) in result.changed_file_paths
    assert str(registry_file.resolve()) not in result.changed_file_paths
    assert "argv: tuple[str, ...]" in cmd_file.read_text(encoding="utf-8")
    assert "return cmd.argv" in cmd_file.read_text(encoding="utf-8")


def test_member_rename_untyped_rebound_local_asks_for_receiver_proof_not_new_name_91674(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _write(repo / "toad" / "__init__.py", "")
    cmd_file = _write(
        repo / "toad" / "terminal_execution.py",
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Command:\n"
        "    shell_command: tuple[str, ...]\n",
    )
    _write(repo / "registry" / "__init__.py", "")
    _write(
        repo / "registry" / "thread_management.py",
        "def native_launch_arguments(arguments):\n"
        "    arguments = arguments.with_thinking()\n"
        "    return arguments.argv\n",
    )

    with pytest.raises(ValueError) as exc_info:
        rename_class_member(
            cmd_file,
            "Command",
            "shell_command",
            "argv",
            paths=[repo],
            apply=False,
        )
    cause = exc_info.value.__cause__
    assert isinstance(cause, NeedsInput)
    assert cause.needs == (NeededInput.PROOF,)
    assert "needs another name" not in str(exc_info.value)
    assert "receiver type proof" in str(exc_info.value)
