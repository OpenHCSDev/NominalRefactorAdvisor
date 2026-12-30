from __future__ import annotations

import argparse
import re
import shlex
from collections.abc import Iterable, Sequence
from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_HOIST_ONLY_VERBS = frozenset({"adopt-mixin", "extract-mixin", "compose-bases"})
_MODULE_MUTATION_VERBS = frozenset(
    {"delete-dead-module", "dissolve", "inline-thin-module", "move", "move-package"}
)


def configure(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    def default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument(
        "--include-tests",
        action="store_true",
        default=default(False),
        help="Include tests/ and test_*.py modules in the query index",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=default(False),
        help="Bypass the incremental stat-validated disk cache",
    )
    parser.add_argument(
        "--cache-dir",
        default=default(""),
        help="Override the query index cache directory",
    )
    parser.add_argument(
        "--with",
        dest="with_roots",
        action="append",
        default=default([]),
        metavar="ROOT",
        help="Include this sibling repository for cross-repo uses and parallel-paths / shared-members unification clustering (repeatable)",
    )
    parser.add_argument(
        "--read-only-path",
        dest="read_only_paths",
        action="append",
        default=default([]),
        metavar="PATH",
        help="Protect a file or directory tree inside the primary root from emitted codemod plan mutations while keeping it in static consumer proofs (repeatable)",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        default=default(False),
        help="Print cache hit/miss counts and load timing to stderr",
    )


def resolve_read_only_paths(root: Path, raw_paths: Iterable[str | Path]) -> tuple[Path, ...]:
    resolved_root = root.resolve()
    out: list[Path] = []
    for raw in raw_paths:
        text = str(raw).strip()
        if not text:
            continue
        cand = Path(text)
        if cand.is_absolute():
            out.append(cand.resolve())
            continue
        rooted = (resolved_root / cand).resolve()
        cwd_resolved = ExecutionWorkingDirectory.resolve(cand).resolve()
        if rooted.exists() or not cwd_resolved.exists():
            out.append(rooted)
        else:
            out.append(cwd_resolved)
    return tuple(dict.fromkeys(out))


def is_read_only_target(path: str | Path, root: Path, protected: tuple[Path, ...]) -> bool:
    if not protected:
        return False
    cand = Path(path)
    resolved = cand.resolve() if cand.is_absolute() else (root.resolve() / cand).resolve()
    return any(resolved == ro or resolved.is_relative_to(ro) for ro in protected)


def format_read_only_flags(raw_paths: Iterable[str | Path]) -> str:
    cleaned = tuple(str(p).strip() for p in raw_paths if str(p).strip())
    return "".join(f" --read-only-path {shlex.quote(p)}" for p in dict.fromkeys(cleaned))


def filter_read_only_plan_steps(
    index: RepositoryQueryIndex,
    steps: Sequence[Sequence[str]],
    raw_read_only_paths: Iterable[str | Path],
) -> tuple[tuple[str, ...], ...]:
    protected = resolve_read_only_paths(index.root, raw_read_only_paths)
    if not protected or not steps:
        return tuple(tuple(step) for step in steps)
    resolved_root = index.root.resolve()
    mod_by_path = {
        str(Path(m.source_path).resolve()): m.import_name for m in index.modules
    }
    imported_by_protected: set[str] = set()
    protected_identifiers: set[str] = set()
    for mod in index.modules:
        if not is_read_only_target(mod.source_path, resolved_root, protected):
            continue
        for edge_mod, edge_names, _line, _is_tc in mod.import_edges:
            if edge_mod:
                imported_by_protected.add(edge_mod)
            for name in edge_names:
                if edge_mod:
                    imported_by_protected.add(f"{edge_mod}.{name}")
                protected_identifiers.add(name)
        try:
            source_text = Path(mod.source_path).read_text(encoding="utf-8")
        except OSError:
            source_text = ""
        if source_text:
            protected_identifiers.update(_IDENT_RE.findall(source_text))

    kept: list[tuple[str, ...]] = []
    for raw_step in steps:
        tokens = tuple(raw_step)
        if not tokens:
            continue
        verb = tokens[0]
        step_files: list[Path] = []
        step_symbols: set[str] = set()
        touches_protected = False
        for tok in tokens[1:]:
            if tok.startswith("-"):
                continue
            for part in tok.split(","):
                if not part:
                    continue
                if ".py:" in part:
                    py_idx = part.index(".py:") + 3
                    file_part, qual_part = part[:py_idx], part[py_idx + 1 :]
                else:
                    file_part, qual_part = part, ""
                if qual_part:
                    for seg in qual_part.split("."):
                        if seg.isidentifier():
                            step_symbols.add(seg)
                if file_part.endswith(".py") or "/" in file_part:
                    cand = (
                        Path(file_part).resolve()
                        if Path(file_part).is_absolute()
                        else (resolved_root / file_part).resolve()
                    )
                    if is_read_only_target(cand, resolved_root, protected):
                        touches_protected = True
                        break
                    step_files.append(cand)
                elif file_part.isidentifier():
                    step_symbols.add(file_part)
            if touches_protected:
                break
        if touches_protected:
            continue
        if verb not in _HOIST_ONLY_VERBS:
            step_mods = {
                m_name
                for fp in step_files
                if (m_name := mod_by_path.get(str(fp))) is not None
            }
            if verb in _MODULE_MUTATION_VERBS:
                if step_mods & imported_by_protected:
                    continue
            elif (step_mods & imported_by_protected) and (
                not step_symbols or bool(step_symbols & protected_identifiers)
            ):
                continue
            elif step_symbols and bool(step_symbols & protected_identifiers):
                continue
        kept.append(tokens)
    return tuple(kept)
