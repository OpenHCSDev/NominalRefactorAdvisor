"""``nra verify``: run an empirical probe against ``--diff-base`` and the working tree and diff outputs."""

from __future__ import annotations

import argparse
import ast
import difflib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from python_introspect.program_graph import ProgramGraph

_BUILD_ARTIFACT_GLOBS: tuple[str, ...] = ("*.so", "*.pyd")
_ORIGIN_HOOK_SOURCE = (
    "import ast, atexit, os, sys\n"
    "from pathlib import Path\n\n"
    "def _record_origins() -> None:\n"
    '    out_path = os.environ.get("NRA_VERIFY_ORIGINS_FILE", "")\n'
    '    tracked_raw = os.environ.get("NRA_VERIFY_TRACKED_MODULES", "")\n'
    "    if not out_path or not tracked_raw:\n"
    "        return\n"
    "    tracked = set(ast.literal_eval(tracked_raw))\n"
    "    origins: dict[str, str] = {}\n"
    "    for name, module in list(sys.modules.items()):\n"
    "        if name not in tracked or module is None:\n"
    "            continue\n"
    '        mod_file = module.__dict__.get("__file__")\n'
    "        if mod_file and str(mod_file):\n"
    "            origins[name] = str(Path(str(mod_file)).resolve())\n"
    '    Path(out_path).write_text(repr(origins), encoding="utf-8")\n\n'
    "atexit.register(_record_origins)\n"
)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ("git", "-C", str(root), *args),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _source_bases(tree: Path) -> tuple[Path, ...]:
    bases: list[Path] = []
    if (tree / "src").is_dir():
        bases.append((tree / "src").resolve())
    bases.append(tree.resolve())
    ext = tree / "external"
    if ext.is_dir():
        for sub in sorted(ext.iterdir()):
            if (sub / "src").is_dir():
                bases.append((sub / "src").resolve())
            elif sub.is_dir():
                bases.append(sub.resolve())
    return tuple(bases)


def _isolated_env(tree: Path, *, excluded_tree: Path) -> dict[str, str]:
    env = dict(os.environ)
    excl = excluded_tree.resolve()
    kept_existing = [
        entry
        for entry in env.get("PYTHONPATH", "").split(os.pathsep)
        if entry.strip() and not Path(entry).resolve().is_relative_to(excl)
    ]
    prepended = [str(b) for b in _source_bases(tree)]
    env["PYTHONPATH"] = os.pathsep.join([*prepended, *kept_existing])
    return env


def _edited_module_names(repo_root: Path, base_commit: str) -> frozenset[str]:
    diff_out = _git(repo_root, "diff", "--name-only", base_commit, "--", "*.py")
    if not diff_out:
        return frozenset()
    source_bases = _source_bases(repo_root)
    names: set[str] = set()
    for rel in diff_out.splitlines():
        if not rel.strip():
            continue
        full = (repo_root / rel).resolve()
        for base in source_bases:
            if full.is_relative_to(base):
                parts = list(full.relative_to(base).with_suffix("").parts)
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                if parts and all(p.isidentifier() for p in parts):
                    names.add(".".join(parts))
                break
    return frozenset(names)


def _prepare_base_worktree(root: Path, ref: str) -> tuple[Path, str, Path]:
    toplevel = Path(_git(root, "rev-parse", "--show-toplevel")).resolve()
    commit = _git(toplevel, "rev-parse", f"{ref}^{{commit}}")
    worktree_path = ProgramGraph.default_cache_dir() / "verify-base" / commit
    if not (worktree_path / ".git").exists():
        if worktree_path.exists():
            shutil.rmtree(worktree_path)
        worktree_path.parent.mkdir(parents=True, exist_ok=True)
        _git(toplevel, "worktree", "add", "--detach", str(worktree_path), commit)
        subprocess.run(
            (
                "git",
                "-C",
                str(worktree_path),
                "submodule",
                "update",
                "--init",
                "--recursive",
            ),
            capture_output=True,
            text=True,
            check=False,
        )
    return (toplevel, commit, worktree_path)


def _copy_untracked_artifacts(
    toplevel: Path, base_path: Path, globs: Sequence[str]
) -> list[str]:
    untracked = _git(
        toplevel, "ls-files", "--others", "--ignored", "--exclude-standard"
    ).splitlines()
    copied: list[str] = []
    for rel in untracked:
        if not rel.strip():
            continue
        src = toplevel / rel
        dst = base_path / rel
        if src.is_file() and any(src.match(pat) for pat in globs) and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)
    return copied


def _execute_probe(
    tree: Path,
    command: Sequence[str],
    *,
    other_tree: Path,
    tracked_modules: frozenset[str],
) -> tuple[int, str, str, dict[str, Path]]:
    env = _isolated_env(tree, excluded_tree=other_tree)
    origins: dict[str, Path] = {}
    if tracked_modules and command and Path(command[0]).name.startswith("python"):
        with tempfile.TemporaryDirectory(prefix="nra-verify-origins-") as hook_dir:
            hook_root = Path(hook_dir)
            (hook_root / "sitecustomize.py").write_text(
                _ORIGIN_HOOK_SOURCE, encoding="utf-8"
            )
            origins_file = hook_root / "origins.pyrepr"
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{hook_root}{os.pathsep}{existing_pp}"
                if existing_pp
                else str(hook_root)
            )
            env["NRA_VERIFY_ORIGINS_FILE"] = str(origins_file)
            env["NRA_VERIFY_TRACKED_MODULES"] = repr(sorted(tracked_modules))
            completed = subprocess.run(
                command, cwd=tree, env=env, capture_output=True, text=True, check=False
            )
            if origins_file.is_file():
                raw_map = ast.literal_eval(origins_file.read_text(encoding="utf-8"))
                if isinstance(raw_map, dict):
                    origins = {str(k): Path(str(v)) for k, v in sorted(raw_map.items())}
            return (completed.returncode, completed.stdout, completed.stderr, origins)
    completed = subprocess.run(
        command, cwd=tree, env=env, capture_output=True, text=True, check=False
    )
    return (completed.returncode, completed.stdout, completed.stderr, origins)


def probe_command(probe: str, command: Sequence[str]) -> list[str]:
    if command:
        return list(command)
    if "::" in probe:
        return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", probe]
    return [sys.executable, probe]


def run_verify_argv(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="nra verify",
        description="Run a probe on --diff-base and on the working tree and verify identical stdout and exit status.",
    )
    parser.add_argument(
        "--diff-base",
        required=True,
        metavar="REF",
        help="Base git revision to compare against.",
    )
    parser.add_argument(
        "--probe",
        default="",
        help="Python probe script (probe.py) or pytest node id (path::test).",
    )
    parser.add_argument(
        "--root", default=".", help="Working tree directory to compare (default: .)."
    )
    parser.add_argument(
        "--copy",
        action="append",
        default=[],
        metavar="GLOB",
        help="Additional untracked artifact globs to copy into base worktree besides *.so and *.pyd.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="-- COMMAND to execute instead of --probe.",
    )
    args = parser.parse_args(list(argv))

    has_double_dash = "--" in args.command
    cmd_parts = [part for part in args.command if part != "--"]
    probe_target = str(args.probe)
    if (
        not probe_target
        and not has_double_dash
        and len(cmd_parts) == 1
        and ("::" in cmd_parts[0] or cmd_parts[0].endswith(".py"))
    ):
        probe_target = cmd_parts[0]
        cmd_parts = []
    if not probe_target and not cmd_parts:
        parser.error("pass --probe FILE|path::test or -- COMMAND")

    head = Path(args.root).resolve()
    toplevel, commit, base_path = _prepare_base_worktree(head, args.diff_base)
    copied = _copy_untracked_artifacts(
        toplevel, base_path, (*_BUILD_ARTIFACT_GLOBS, *args.copy)
    )
    rel_subdir = head.relative_to(toplevel)
    to_run = probe_command(probe_target, cmd_parts)
    tracked = _edited_module_names(toplevel, commit)

    b_rc, b_out, b_err, b_origins = _execute_probe(
        base_path / rel_subdir, to_run, other_tree=toplevel, tracked_modules=tracked
    )
    h_rc, h_out, h_err, h_origins = _execute_probe(
        head, to_run, other_tree=base_path, tracked_modules=tracked
    )

    print(f"nra verify: {shlex.join(to_run)}")
    print(f"  base {args.diff_base} = {commit[:12]} at {base_path}")
    if copied:
        print(f"  copied {len(copied)} untracked build artifact(s) into base worktree")

    b_bad = [
        (m, p)
        for m, p in b_origins.items()
        if not p.resolve().is_relative_to(base_path.resolve())
    ]
    h_bad = [
        (m, p)
        for m, p in h_origins.items()
        if not p.resolve().is_relative_to(toplevel.resolve())
    ]
    if b_bad or h_bad:
        print(
            "  origin mismatch (probe imported edited module outside expected worktree):"
        )
        for m, p in b_bad:
            print(f"    base: {m} -> {p} (expected under {base_path})")
        for m, p in h_bad:
            print(f"    head: {m} -> {p} (expected under {toplevel})")
        return 1

    base_obs = [
        *b_out.replace(str(base_path), str(toplevel)).splitlines(),
        f"[exit status {b_rc}]",
    ]
    head_obs = [
        *h_out.replace(str(toplevel), str(toplevel)).splitlines(),
        f"[exit status {h_rc}]",
    ]
    if base_obs == head_obs:
        print(f"  identical ({len(h_out.splitlines())} lines, exit {h_rc})")
        return 0

    print("  differs:")
    for diff_ln in difflib.unified_diff(
        base_obs, head_obs, fromfile="base", tofile="head", lineterm=""
    ):
        print(f"    {diff_ln}")
    for label, rc, err in (("base", b_rc, b_err), ("head", h_rc, h_err)):
        if rc and err:
            print(f"  {label} stderr (last 10 lines):")
            for err_ln in err.splitlines()[-10:]:
                print(f"    {err_ln}")
    return 1
