"""`nra verify`: run one probe on the base revision and on the working tree, and compare.

A structural move is proved by showing the program answers the same before and after: openhcs
dumps its MCP server's 113 tool schemas, the capability registry and key derivations, runs the
dump on a checkout of `origin/main` and on its head, and diffs them. By hand that is a second
worktree, `git submodule update`, copying the compiled `.so` files that git does not track
(without them the base cannot import), two runs and a diff.

This does it in one call. The base tree is a detached worktree of the base commit with its
submodules at the commits that revision pins, kept under the NRA cache by commit sha so a second
proof against the same base reuses it. Untracked build artifacts (`*.so`, `*.pyd` and any
`--copy GLOB`) present in the working tree are copied into the base tree where it lacks them.
The probe is a Python file (`python probe.py`), a pytest node id (`path::test`, run with
`pytest -q`), or any command after `--`. Both runs use this interpreter, with each tree's source
directories (the root, `src/`, and every vendored submodule) first on `PYTHONPATH`.

Exit status: 0 when stdout and the exit status agree, 1 when they differ, with a unified diff.
The base tree's own path in its output is read as the working tree's, so a path a probe prints
is not counted as a difference.
"""

from __future__ import annotations

import argparse
import difflib
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
from nominal_refactor_advisor.declared_root import DeclaredRoot

_BUILD_ARTIFACT_GLOBS = ("*.so", "*.pyd")
"""Compiled extensions a source checkout cannot import without, and git does not track."""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ("git", "-C", str(root), *args), capture_output=True, text=True, check=True
    ).stdout.strip()


@dataclass(frozen=True)
class ProbeRun:
    """One probe's observable result in one tree."""

    tree: Path
    returncode: int
    stdout: str
    stderr: str

    @classmethod
    def of(cls, tree: Path, command: Sequence[str], *, other_tree: Path) -> ProbeRun:
        """Run `command` in `tree` with that tree's sources first on `PYTHONPATH`; inherited
        entries inside `other_tree` are dropped, so the base never imports the head's code."""
        source_dirs = [str(base) for base in DeclaredRoot.source_bases(tree)]
        inherited = [
            entry
            for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if entry and not Path(entry).resolve().is_relative_to(other_tree)
        ]
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join([*source_dirs, *inherited])}
        completed = subprocess.run(
            command, cwd=tree, env=environment, capture_output=True, text=True, check=False
        )
        return cls(tree, completed.returncode, completed.stdout, completed.stderr)

    def observed(self, tree_root: Path, shown_as: Path) -> list[str]:
        """Stdout and exit status, with `tree_root` written as `shown_as`: the base tree's path is
        not a difference the change made."""
        return [
            *self.stdout.replace(str(tree_root), str(shown_as)).splitlines(),
            f"[exit status {self.returncode}]",
        ]


@dataclass(frozen=True)
class BaseTree:
    """A cached detached checkout of one base commit, submodules included."""

    root: Path
    commit: str
    path: Path

    @classmethod
    def for_ref(cls, root: Path, ref: str) -> BaseTree:
        toplevel = Path(_git(root, "rev-parse", "--show-toplevel"))
        commit = _git(toplevel, "rev-parse", f"{ref}^{{commit}}")
        path = default_query_index_cache_dir().parent / "verify-base" / commit
        tree = cls(toplevel, commit, path)
        if not (path / ".git").exists():
            tree.create()
        return tree

    def create(self) -> None:
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _git(self.root, "worktree", "add", "--detach", str(self.path), self.commit)
        _git(self.path, "submodule", "update", "--init", "--recursive")

    def copy_untracked(self, globs: Sequence[str]) -> list[str]:
        """Copy untracked files matching `globs` from the working tree where the base lacks
        them; returns their repository-relative paths."""
        submodules = _git(
            self.root, "submodule", "--quiet", "foreach", "--recursive", "echo $displaypath"
        ).splitlines()
        listed = [
            f"{prefix}{path}"
            for prefix, repository in [("", self.root)]
            + [(f"{sub}/", self.root / sub) for sub in submodules]
            for path in _git(
                repository, "ls-files", "--others", "--ignored", "--exclude-standard"
            ).splitlines()
        ]
        copied = []
        for relative in listed:
            source = self.root / relative
            target = self.path / relative
            if any(source.match(pattern) for pattern in globs) and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied.append(relative)
        return copied


def probe_command(probe: str, command: Sequence[str]) -> list[str]:
    """The command one probe runs: a pytest node, a Python file, or an explicit command."""
    if command:
        return list(command)
    if "::" in probe:
        return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", probe]
    return [sys.executable, probe]


def run_verify_argv(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="nra verify", description=__doc__.splitlines()[0])
    parser.add_argument("--diff-base", required=True, metavar="REF")
    parser.add_argument("--probe", default="", help="probe.py or path::test node id")
    parser.add_argument("--root", default=".", help="Working tree to compare (default: .)")
    parser.add_argument(
        "--copy",
        action="append",
        default=[],
        metavar="GLOB",
        help="Untracked files to copy into the base tree, besides *.so and *.pyd (repeatable)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND to run instead")
    args = parser.parse_args(list(argv))
    command = [part for part in args.command if part != "--"]
    if not args.probe and not command:
        parser.error("give --probe FILE|path::test or -- COMMAND")
    head = Path(args.root).resolve()
    base = BaseTree.for_ref(head, args.diff_base)
    copied = base.copy_untracked((*_BUILD_ARTIFACT_GLOBS, *args.copy))
    relative = head.relative_to(base.root)
    to_run = probe_command(args.probe, command)
    base_run = ProbeRun.of(base.path / relative, to_run, other_tree=base.root)
    head_run = ProbeRun.of(head, to_run, other_tree=base.path)
    print(f"nra verify: {shlex.join(to_run)}")
    print(f"  base {args.diff_base} = {base.commit[:12]} at {base.path}")
    if copied:
        print(f"  copied {len(copied)} untracked build artifact(s) into the base tree")
    base_observed = base_run.observed(base.path, base.root)
    head_observed = head_run.observed(base.root, base.root)
    if base_observed == head_observed:
        print(f"  identical ({len(head_run.stdout.splitlines())} lines, exit {head_run.returncode})")
        return 0
    print("  differs:")
    sys.stdout.writelines(
        f"    {line}\n"
        for line in difflib.unified_diff(
            base_observed, head_observed, "base", "head", lineterm=""
        )
    )
    for label, run in (("base", base_run), ("head", head_run)):
        if run.returncode and run.stderr:
            print(f"  {label} stderr (last 10 lines):")
            sys.stdout.writelines(f"    {line}\n" for line in run.stderr.splitlines()[-10:])
    return 1
