"""Growth-only mypy gate: no file may gain type errors against the base commit.

The baseline is the base commit's own mypy run, computed here, never a
committed list. Both trees are checked with the same mypy and flags, so a
count can only move because the source moved.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PACKAGE = "nominal_refactor_advisor"
FLAGS = (
    "--strict-equality",
    "--ignore-missing-imports",
    "--python-version",
    "3.12",
    "--no-error-summary",
    "--no-pretty",
)
ERROR = re.compile(r"^(?P<path>[^:]+):\d+(?::\d+)?: error: .*\[(?P<code>[a-z-]+)\]$")


def _parse_mypy_output(stdout: str) -> tuple[Counter[str], Counter[str]]:
    by_file: Counter[str] = Counter()
    by_code: Counter[str] = Counter()
    for line in stdout.splitlines():
        if (match := ERROR.match(line)) is not None:
            by_file[match["path"]] += 1
            by_code[match["code"]] += 1
    return by_file, by_code


@dataclass(frozen=True)
class MypyRun:
    """Error counts of one tree, by file and by error code."""

    by_file: Counter[str]
    by_code: Counter[str]
    crashed: bool = False

    @classmethod
    def of(cls, tree: Path, cache: Path, *, allow_crash: bool = False) -> MypyRun:
        return cls._exec(
            tree,
            [sys.executable, "-m", "mypy", PACKAGE, *FLAGS, "--cache-dir", str(cache)],
            allow_crash=allow_crash,
        )

    @classmethod
    def of_isolated_files(
        cls,
        tree: Path,
        cache: Path,
        rel_paths: tuple[str, ...],
        *,
        allow_crash: bool = False,
    ) -> MypyRun:
        total_by_file: Counter[str] = Counter()
        total_by_code: Counter[str] = Counter()
        any_crashed = False
        for idx, path in enumerate(rel_paths):
            if not (tree / path).is_file():
                continue
            single = cls._exec(
                tree,
                [
                    sys.executable,
                    "-m",
                    "mypy",
                    "--follow-imports=silent",
                    *FLAGS,
                    "--cache-dir",
                    str(cache / f"f{idx}"),
                    path,
                ],
                allow_crash=allow_crash,
            )
            total_by_file.update(single.by_file)
            total_by_code.update(single.by_code)
            any_crashed = any_crashed or single.crashed
        return cls(total_by_file, total_by_code, crashed=any_crashed)

    @classmethod
    def _exec(
        cls, tree: Path, argv: list[str], *, allow_crash: bool
    ) -> MypyRun:
        env = {**os.environ, "MYPYPATH": str(tree)}
        completed = subprocess.run(
            argv, cwd=tree, env=env, capture_output=True, text=True, check=False
        )
        if completed.returncode not in (0, 1):
            if allow_crash and "INTERNAL ERROR" in (completed.stderr + completed.stdout):
                by_file, by_code = _parse_mypy_output(completed.stdout)
                return cls(by_file, by_code, crashed=True)
            raise SystemExit(f"mypy failed on {tree}:\n{completed.stderr}")
        by_file, by_code = _parse_mypy_output(completed.stdout)
        return cls(by_file, by_code)

    @property
    def total(self) -> int:
        return sum(self.by_file.values())


def _changed_package_files(tree: Path, base_ref: str) -> tuple[str, ...]:
    completed = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            f"{base_ref}...HEAD",
            "--",
            PACKAGE,
        ],
        cwd=tree,
        capture_output=True,
        text=True,
        check=True,
    )
    return tuple(path for path in completed.stdout.splitlines() if path.endswith(".py"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref", required=True, help="commit the head may not regress"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="persistent directory holding incremental base/head mypy caches",
    )
    arguments = parser.parse_args()
    if importlib.util.find_spec("mypy") is None:
        raise SystemExit(
            f"mypy is not installed for {sys.executable}; install the [dev] extra"
        )
    head_tree = Path.cwd()
    changed_py = _changed_package_files(head_tree, arguments.base_ref)
    with tempfile.TemporaryDirectory() as scratch:
        base_tree = Path(scratch) / "base"
        if arguments.cache_dir is not None:
            cache_root = arguments.cache_dir.resolve()
            cache_base = cache_root / "base"
            cache_head = cache_root / "head"
            cache_base.mkdir(parents=True, exist_ok=True)
            if not cache_head.exists() and any(cache_base.iterdir()):
                shutil.copytree(cache_base, cache_head)
            else:
                cache_head.mkdir(parents=True, exist_ok=True)
        else:
            cache_base = Path(scratch) / "cache-base"
            cache_head = Path(scratch) / "cache-head"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(base_tree), arguments.base_ref],
            check=True,
            capture_output=True,
        )
        try:
            head = MypyRun.of(head_tree, cache_head, allow_crash=False)
            base = MypyRun.of(base_tree, cache_base, allow_crash=True)
            if base.crashed:
                print(
                    "base commit hit pre-existing mypy INTERNAL ERROR; "
                    "comparing changed package files in isolation"
                )
                base = MypyRun.of_isolated_files(
                    base_tree, Path(scratch) / "iso-base", changed_py, allow_crash=True
                )
                head = MypyRun.of_isolated_files(
                    head_tree, Path(scratch) / "iso-head", changed_py, allow_crash=False
                )
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(base_tree)], check=False
            )
    print(f"mypy errors: base {base.total} -> head {head.total}")
    for code in sorted(
        set(base.by_code) | set(head.by_code), key=lambda c: -base.by_code[c]
    ):
        if base.by_code[code] or head.by_code[code]:
            print(f"  {code:20} {base.by_code[code]:5} -> {head.by_code[code]}")
    grown = sorted(
        (path, base.by_file[path], count)
        for path, count in head.by_file.items()
        if count > base.by_file[path]
    )
    for path, before, after in grown:
        print(f"::error file={path}::mypy errors grew {before} -> {after}")
    return 1 if grown else 0


if __name__ == "__main__":
    raise SystemExit(main())
