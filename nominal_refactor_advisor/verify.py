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
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import difflib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.declared_root import DeclaredRoot

_BUILD_ARTIFACT_GLOBS = ("*.so", "*.pyd")
"""Compiled extensions a source checkout cannot import without, and git does not track."""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ("git", "-C", str(root), *args), capture_output=True, text=True, check=True
    ).stdout.strip()


_ORIGIN_HOOK_SOURCE = """import atexit, json, os, sys
from pathlib import Path

def _record_origins() -> None:
    out_path = os.environ.get("NRA_VERIFY_ORIGINS_FILE", "")
    tracked_raw = os.environ.get("NRA_VERIFY_TRACKED_MODULES", "")
    if not out_path or not tracked_raw:
        return
    tracked = set(json.loads(tracked_raw))
    origins: dict[str, str] = {}
    for name, module in list(sys.modules.items()):
        if name not in tracked or module is None:
            continue
        mod_file = module.__dict__.get("__file__")
        if mod_file and str(mod_file):
            origins[name] = str(Path(str(mod_file)).resolve())
    Path(out_path).write_text(json.dumps(origins), encoding="utf-8")

atexit.register(_record_origins)
"""


ImportedModuleOrigin = declare_record('ImportedModuleOrigin', [('module_name', 'str'), ('origin', 'Path')])


def _edited_module_names(repo_root: Path, base_commit: str) -> frozenset[str]:
    """Return dotted module names for Python files changed since `base_commit`."""
    diff_out = _git(repo_root, "diff", "--name-only", base_commit, "--", "*.py")
    if not diff_out:
        return frozenset()
    source_bases = tuple(base.resolve() for base in DeclaredRoot.source_bases(repo_root))
    names: set[str] = set()
    for rel in diff_out.splitlines():
        if not rel.strip():
            continue
        full = (repo_root / rel).resolve()
        for source_base in source_bases:
            if full.is_relative_to(source_base):
                rel_mod = full.relative_to(source_base)
                parts = list(rel_mod.with_suffix("").parts)
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                if parts:
                    names.add(".".join(parts))
    return frozenset(names)


@dataclass(frozen=True)
class ProbeRun:
    """One probe's observable result in one tree."""

    tree: Path
    returncode: int
    stdout: str
    stderr: str
    imported_origins: tuple[ImportedModuleOrigin, ...] = ()

    @classmethod
    def of(
        cls,
        tree: Path,
        command: Sequence[str],
        *,
        other_tree: Path,
        tracked_modules: frozenset[str] = frozenset(),
    ) -> ProbeRun:
        """Run `command` in `tree` with that tree's sources first on `PYTHONPATH`; inherited
        entries inside `other_tree` are dropped, so the base never imports the head's code."""
        environment = ChildSearchPath(
            tuple(DeclaredRoot.source_bases(tree)), excluded=(other_tree,)
        ).environment()
        is_python_probe = bool(command) and Path(command[0]).name.startswith("python")
        if tracked_modules and is_python_probe:
            with tempfile.TemporaryDirectory(prefix="nra-verify-origins-") as hook_dir:
                hook_root = Path(hook_dir)
                (hook_root / "sitecustomize.py").write_text(_ORIGIN_HOOK_SOURCE, encoding="utf-8")
                origins_file = hook_root / "origins.json"
                existing_py_path = environment.get("PYTHONPATH", "")
                environment["PYTHONPATH"] = (
                    f"{hook_root}{os.pathsep}{existing_py_path}"
                    if existing_py_path
                    else str(hook_root)
                )
                environment["NRA_VERIFY_ORIGINS_FILE"] = str(origins_file)
                environment["NRA_VERIFY_TRACKED_MODULES"] = json.dumps(sorted(tracked_modules))
                completed = subprocess.run(
                    command, cwd=tree, env=environment, capture_output=True, text=True, check=False
                )
                recorded: tuple[ImportedModuleOrigin, ...] = ()
                if origins_file.is_file():
                    raw_origins: dict[str, str] = json.loads(
                        origins_file.read_text(encoding="utf-8")
                    )
                    recorded = tuple(
                        ImportedModuleOrigin(name, Path(origin_str))
                        for name, origin_str in sorted(raw_origins.items())
                    )
                return cls(tree, completed.returncode, completed.stdout, completed.stderr, recorded)
        completed = subprocess.run(
            command, cwd=tree, env=environment, capture_output=True, text=True, check=False
        )
        return cls(tree, completed.returncode, completed.stdout, completed.stderr)

    def outside_tree_origins(self, expected_root: Path) -> tuple[ImportedModuleOrigin, ...]:
        """Return tracked modules that loaded from outside `expected_root`."""
        resolved_root = expected_root.resolve()
        return tuple(
            item
            for item in self.imported_origins
            if not item.origin.resolve().is_relative_to(resolved_root)
        )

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
    tracked_modules = _edited_module_names(base.root, base.commit)
    base_run = ProbeRun.of(
        base.path / relative, to_run, other_tree=base.root, tracked_modules=tracked_modules
    )
    head_run = ProbeRun.of(
        head, to_run, other_tree=base.path, tracked_modules=tracked_modules
    )
    print(f"nra verify: {shlex.join(to_run)}")
    print(f"  base {args.diff_base} = {base.commit[:12]} at {base.path}")
    if copied:
        print(f"  copied {len(copied)} untracked build artifact(s) into the base tree")
    base_mismatches = base_run.outside_tree_origins(base.path)
    head_mismatches = head_run.outside_tree_origins(base.root)
    if base_mismatches or head_mismatches:
        print("  origin mismatch (probe imported edited module(s) outside expected tree):")
        for item in base_mismatches:
            print(f"    base: {item.module_name} -> {item.origin} (expected under {base.path})")
        for item in head_mismatches:
            print(f"    head: {item.module_name} -> {item.origin} (expected under {base.root})")
        return 1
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
