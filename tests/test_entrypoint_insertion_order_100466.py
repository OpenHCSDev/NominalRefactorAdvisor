"""Regression tests for #100466: codemod function-insertion owners must place
required definitions before executable `if __name__ == "__main__":` blocks,
never appending them after a main guard."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod import run_codemod
from nominal_refactor_advisor.codemod_imports import ModuleImportScope
from nominal_refactor_advisor.codemod_module_declarations import (
    ModuleSymbolTable,
    is_script_guard,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    CollapseSingleCallerWrapperOperation,
    _lifted_insertion_line_before_top_level_exec,
)
from nominal_refactor_advisor.refactors.module_collapse import (
    _declaration_insertion_index_and_line,
)
from nominal_refactor_advisor.refactors.module_move import (
    RelocateSymbolsToModuleOperation,
)


def _first_script_guard_line(source: str) -> int:
    parsed = ast.parse(source)
    return next(stmt.lineno for stmt in parsed.body if is_script_guard(stmt))


def test_is_script_guard_matches_both_operand_orders() -> None:
    std = ast.parse('if __name__ == "__main__":\n    main()\n').body[0]
    yoda = ast.parse('if "__main__" == __name__:\n    main()\n').body[0]
    other = ast.parse('if __name__ == "other":\n    main()\n').body[0]
    assert is_script_guard(std)
    assert is_script_guard(yoda)
    assert not is_script_guard(other)


def test_lifted_insertion_line_handles_caller_inside_or_after_script_guard() -> None:
    """`_lifted_insertion_line_before_top_level_exec` must return the script guard line
    even when the caller edit is inside or after `if __name__ == "__main__":`."""
    src_inside = """if __name__ == "__main__":
    run()
"""
    mod_inside = ast.parse(src_inside)
    assert _lifted_insertion_line_before_top_level_exec(mod_inside, 2) == 1

    src_after = """def main() -> None:
    helper()


if __name__ == "__main__":
    main()


def helper() -> None:
    pass
"""
    mod_after = ast.parse(src_after)
    assert _lifted_insertion_line_before_top_level_exec(mod_after, 10) == 5


def test_collapse_wrapper_places_lifted_def_before_yoda_main_guard(
    tmp_path: Path,
) -> None:
    """Lifted helpers must be inserted BEFORE `if "__main__" == __name__:` too."""
    runner_py = tmp_path / "mila_runner.py"
    runner_py.write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class MilaBenchmarkRunner:
    suite: str

    def run(self, mode: str) -> str:
        return f"{self.suite}:{mode}"
"""
    )
    cli_py = tmp_path / "mila_benchmark_suite.py"
    cli_py.write_text(
        """from mila_runner import MilaBenchmarkRunner


def main() -> None:
    runner = MilaBenchmarkRunner(suite="mila")
    print(runner.run("dry"))


if "__main__" == __name__:
    main()
"""
    )

    op = CollapseSingleCallerWrapperOperation(
        target=SourceRewriteTarget(
            file_path=str(runner_py),
            qualname="MilaBenchmarkRunner",
        )
    )
    run_codemod(op, tmp_path, apply=True)

    new_cli = cli_py.read_text()
    guard_line = _first_script_guard_line(new_cli)
    lifted = [
        stmt
        for stmt in ast.parse(new_cli).body
        if isinstance(stmt, ast.FunctionDef) and stmt.name != "main"
    ]
    assert lifted, new_cli
    assert all(fn.lineno < guard_line for fn in lifted), new_cli

    proc = subprocess.run(
        [sys.executable, str(cli_py)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "mila:dry"


def test_collapse_wrapper_caller_after_main_guard_still_places_lifted_def_before_guard(
    tmp_path: Path,
) -> None:
    """Even when the caller function sits after `if __name__ == "__main__":`,
    lifted helpers must be placed BEFORE the main guard."""
    runner_py = tmp_path / "runner.py"
    runner_py.write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class Runner:
    tag: str

    def run(self) -> str:
        return f"ran:{self.tag}"
"""
    )
    script_py = tmp_path / "script.py"
    script_py.write_text(
        """from runner import Runner


def main() -> None:
    print("ok")


if __name__ == "__main__":
    main()


def late_helper() -> str:
    return Runner(tag="late").run()
"""
    )

    op = CollapseSingleCallerWrapperOperation(
        target=SourceRewriteTarget(
            file_path=str(runner_py),
            qualname="Runner",
        )
    )
    run_codemod(op, tmp_path, apply=True)

    new_script = script_py.read_text()
    guard_line = _first_script_guard_line(new_script)
    lifted = [
        stmt
        for stmt in ast.parse(new_script).body
        if isinstance(stmt, ast.FunctionDef) and stmt.name not in {"main", "late_helper"}
    ]
    assert lifted, new_script
    assert all(fn.lineno < guard_line for fn in lifted), new_script


def test_insertion_line_after_bindings_never_exceeds_script_guard(tmp_path: Path) -> None:
    """ModuleSymbolTable.insertion_line_after_bindings must cap before `if __name__ == "__main__":`."""
    dest_source = """from typing import TYPE_CHECKING


def main() -> None:
    print("main")


if "__main__" == __name__:
    main()


if TYPE_CHECKING:
    from pathlib import Path
"""
    dest_path = str(tmp_path / "entry.py")
    table = ModuleSymbolTable(
        file_path=dest_path,
        source=dest_source,
        module=ast.parse(dest_source),
    )
    guard_line = _first_script_guard_line(dest_source)
    insertion_line = table.insertion_line_after_bindings(
        (),
        (ModuleImportScope.TYPE_CHECKING,),
    )
    assert insertion_line <= guard_line


def test_relocate_symbols_into_module_with_main_guard_places_def_before_guard(
    tmp_path: Path,
) -> None:
    """Relocating a function into a script module with `if __name__ == "__main__":` must place
    the moved definition before the main guard so executing the script succeeds."""
    src_py = tmp_path / "runner_impl.py"
    src_py.write_text(
        """def mila_benchmark_runner_run(mode: str) -> str:
    return f"ok:{mode}"
"""
    )
    dest_py = tmp_path / "mila_benchmark_suite.py"
    dest_py.write_text(
        """from typing import TYPE_CHECKING
from runner_impl import mila_benchmark_runner_run


def main() -> None:
    print(mila_benchmark_runner_run("dry"))


if __name__ == "__main__":
    main()


if TYPE_CHECKING:
    import os
"""
    )

    op = RelocateSymbolsToModuleOperation(
        target=SourceRewriteTarget(file_path=str(src_py)),
        destination_path=str(dest_py),
        symbol_qualnames=("mila_benchmark_runner_run",),
    )
    run_codemod(op, tmp_path, apply=True)

    new_dest = dest_py.read_text()
    guard_line = _first_script_guard_line(new_dest)
    moved_fn = next(
        stmt
        for stmt in ast.parse(new_dest).body
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "mila_benchmark_runner_run"
    )
    assert moved_fn.lineno < guard_line, new_dest

    proc = subprocess.run(
        [sys.executable, str(dest_py)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "ok:dry"


def test_module_collapse_insertion_point_stays_before_script_guard(tmp_path: Path) -> None:
    """`_declaration_insertion_index_and_line` must not place inlined defs after `if __name__ == "__main__":`."""
    dest_py = tmp_path / "suite.py"
    dest_source = """def main() -> None:
    print(helper())


if __name__ == "__main__":
    main()


from thin_helper import helper
"""
    dest_py.write_text(dest_source)
    parsed = parse_python_modules(tmp_path)[0]
    guard_line = _first_script_guard_line(dest_source)

    idx, line = _declaration_insertion_index_and_line(
        parsed,
        dest_source,
        source_module="thin_helper",
        referenced_by_decls=frozenset(),
        carried_from_modules=frozenset(),
    )
    assert line <= guard_line
    assert idx <= next(
        i for i, stmt in enumerate(parsed.module.body) if is_script_guard(stmt)
    )
