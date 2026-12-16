"""Git change inputs shared by scanners and source queries."""

from __future__ import annotations

import subprocess
from pathlib import Path

from nominal_refactor_advisor.collection_algebra import sorted_tuple


def run_git_authority_run(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


def git_command_output_success_lines(result: subprocess.CompletedProcess[str]) -> tuple[str, ...]:
    if result.returncode != 0:
        return ()
    return tuple(result.stdout.splitlines())


def changed_python_paths(root: Path, compare_ref: str = "HEAD") -> tuple[str, ...]:
    """Return tracked and untracked Python paths changed relative to a ref."""

    diff_result = run_git_authority_run(root, "diff", "--name-only", compare_ref)
    if diff_result.returncode != 0:
        return ()
    untracked_result = run_git_authority_run(root, "ls-files", "--others", "--exclude-standard", "*.py")
    untracked_paths = git_command_output_success_lines(untracked_result)
    return sorted_tuple(
        {
            path
            for path in (*diff_result.stdout.splitlines(), *untracked_paths)
            if path.endswith(".py")
        }
    )
