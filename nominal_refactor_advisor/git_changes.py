"""Git change inputs shared by scanners and source queries."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.collection_algebra import sorted_tuple


@dataclass(frozen=True)
class RunGitAuthority:
    """Run git commands for scan-prediction repository discovery."""

    root: Path

    def run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.root), *arguments],
            check=False,
            capture_output=True,
            text=True,
        )


@dataclass(frozen=True)
class GitCommandOutput:
    """Typed projection of a completed git command."""

    result: subprocess.CompletedProcess[str]

    def success_lines(self) -> tuple[str, ...]:
        if self.result.returncode != 0:
            return ()
        return tuple(self.result.stdout.splitlines())


def changed_python_paths(root: Path, compare_ref: str = "HEAD") -> tuple[str, ...]:
    """Return tracked and untracked Python paths changed relative to a ref."""

    git = RunGitAuthority(root)
    diff_result = git.run("diff", "--name-only", compare_ref)
    if diff_result.returncode != 0:
        return ()
    untracked_result = git.run("ls-files", "--others", "--exclude-standard", "*.py")
    untracked_paths = GitCommandOutput(untracked_result).success_lines()
    return sorted_tuple(
        {
            path
            for path in (*diff_result.stdout.splitlines(), *untracked_paths)
            if path.endswith(".py")
        }
    )
