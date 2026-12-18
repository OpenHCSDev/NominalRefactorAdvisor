import ast
import subprocess
import sys
from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    CollapseSingleCallerWrapperOperation,
    screen_single_caller_wrapper_candidate,
)


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name!r} not found")


def _apply_edits_to_disk(edits: tuple, tmp_path: Path) -> None:
    by_file: dict[str, list] = {}
    for edit in edits:
        by_file.setdefault(edit.file_path, []).append(edit)
    for file_path, file_edits in by_file.items():
        p = Path(file_path)
        lines = p.read_text().splitlines(keepends=True)
        for edit in sorted(file_edits, key=lambda e: (e.start_line, e.end_line), reverse=True):
            lines[edit.start_line - 1 : edit.end_line] = list(edit.replacement_lines)
        p.write_text("".join(lines))


def test_stateful_owner_with_mutable_dict_and_default_factory_is_rejected(
    tmp_path: Path,
) -> None:
    """81852: TrackPlayer-like stateful owner must not be screened or collapsed as an ephemeral wrapper."""
    tracks_py = tmp_path / "tracks.py"
    tracks_py.write_text(
        """from dataclasses import dataclass, field


@dataclass
class TrackPlayer:
    device: str
    playing: dict[str, int] = field(default_factory=dict)

    def take(self, channel: str, value: int) -> None:
        self.playing[channel] = value

    def tick(self) -> int:
        return sum(self.playing.values())

    def stop(self) -> None:
        self.playing.clear()
"""
    )
    cli_py = tmp_path / "track_player.py"
    cli_py.write_text(
        """from tracks import TrackPlayer


def main() -> None:
    player = TrackPlayer(device="dev0")
    player.take("a", 1)
    print(player.tick())
    player.stop()


if __name__ == "__main__":
    main()
"""
    )

    wrapper_tree = ast.parse(tracks_py.read_text())
    caller_tree = ast.parse(cli_py.read_text())
    cls_node = _find_class(wrapper_tree, "TrackPlayer")
    assert (
        screen_single_caller_wrapper_candidate(
            wrapper_node=cls_node,
            wrapper_module_tree=wrapper_tree,
            wrapper_simple="TrackPlayer",
            caller_tree=caller_tree,
            caller_lines_of_calls=(5,),
        )
        is None
    )

    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    op = CollapseSingleCallerWrapperOperation(
        target=SourceRewriteTarget(
            file_path=str(tracks_py),
            qualname="TrackPlayer",
        )
    )
    with pytest.raises(NeedsInput):
        op.source_edits_from_snapshot(snapshot)


def test_stateful_owner_mutating_container_without_default_factory_is_rejected(
    tmp_path: Path,
) -> None:
    """81852: In-place container mutation (append / subscript write / nested attr write) rejects ephemeral collapse."""
    owner_py = tmp_path / "buf.py"
    owner_py.write_text(
        """class BufferOwner:
    def __init__(self, items: list[int]) -> None:
        self.items = items

    def push(self, x: int) -> None:
        self.items.append(x)

    def count(self) -> int:
        return len(self.items)
"""
    )
    caller_py = tmp_path / "use_buf.py"
    caller_py.write_text(
        """from buf import BufferOwner


def run() -> int:
    b = BufferOwner([])
    b.push(1)
    return b.count()
"""
    )

    wrapper_tree = ast.parse(owner_py.read_text())
    caller_tree = ast.parse(caller_py.read_text())
    cls_node = _find_class(wrapper_tree, "BufferOwner")
    assert (
        screen_single_caller_wrapper_candidate(
            wrapper_node=cls_node,
            wrapper_module_tree=wrapper_tree,
            wrapper_simple="BufferOwner",
            caller_tree=caller_tree,
            caller_lines_of_calls=(5,),
        )
        is None
    )

    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    op = CollapseSingleCallerWrapperOperation(
        target=SourceRewriteTarget(
            file_path=str(owner_py),
            qualname="BufferOwner",
        )
    )
    with pytest.raises(NeedsInput):
        op.source_edits_from_snapshot(snapshot)


def test_stateless_wrapper_collapse_places_lifted_defs_before_main_guard_and_runs_cleanly(
    tmp_path: Path,
) -> None:
    """81852: Lifted helpers must be inserted BEFORE `if __name__ == '__main__':` so running the CLI never NameErrors."""
    helper_py = tmp_path / "fmt_helper.py"
    helper_py.write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class LabelFormatter:
    prefix: str

    def format_one(self, item: str) -> str:
        return f"{self.prefix}:{item}"

    def format_pair(self, a: str, b: str) -> str:
        return f"{self.format_one(a)}|{self.format_one(b)}"
"""
    )
    cli_py = tmp_path / "run_cli.py"
    cli_py.write_text(
        """from fmt_helper import LabelFormatter


def main() -> None:
    fmt = LabelFormatter(prefix="ok")
    print(fmt.format_pair("x", "y"))


if __name__ == "__main__":
    main()
"""
    )

    wrapper_tree = ast.parse(helper_py.read_text())
    cls_node = _find_class(wrapper_tree, "LabelFormatter")
    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    op = CollapseSingleCallerWrapperOperation(
        target=SourceRewriteTarget(
            file_path=str(helper_py),
            qualname="LabelFormatter",
        )
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits
    _apply_edits_to_disk(edits, tmp_path)

    new_cli = cli_py.read_text()
    parsed_cli = ast.parse(new_cli)
    main_guard_line = next(
        stmt.lineno for stmt in parsed_cli.body if isinstance(stmt, ast.If)
    )
    lifted_defs = [
        stmt
        for stmt in parsed_cli.body
        if isinstance(stmt, ast.FunctionDef) and stmt.name != "main"
    ]
    assert lifted_defs, "Expected lifted helper functions in caller module:\n" + new_cli
    assert all(fn.lineno < main_guard_line for fn in lifted_defs), (
        "All lifted functions must appear BEFORE `if __name__ == '__main__':`:\n" + new_cli
    )

    proc = subprocess.run(
        [sys.executable, str(cli_py)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "ok:x|ok:y"
