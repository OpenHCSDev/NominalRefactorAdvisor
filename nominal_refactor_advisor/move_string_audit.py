"""Post-move audit and opt-in safe rewriting of string-literal and config module references.

After ``nra codemod move`` or ``nra codemod move-package`` rewrites AST imports
(across the primary repo and any ``--with`` sibling repos), this module can:
1. Optionally rewrite exact-boundary moved module paths in non-docstring,
   non-f-string Python string literals (``--rewrite-strings``) and config files
   (``--rewrite-configs``), respecting dry-run vs ``--apply``.
2. Report any remaining Python string-literal (skipping docstrings) or config
   references with ``file:line`` for manual review.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import PresentFileText, TextFileRewrite

_CONFIG_SUFFIXES: frozenset[str] = frozenset(
    {".toml", ".yaml", ".yml", ".json", ".ini", ".cfg"}
)
_IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "build",
        "dist",
    }
)


@dataclass(frozen=True)
class StringModuleReference:
    """One remaining string-literal or config reference to a moved module."""

    file_path: str
    line: int
    kind: str
    old_module: str
    snippet: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StringRewriteOutcome:
    """The complete string/config write plan and its remaining references."""

    rewrites: tuple[TextFileRewrite, ...] = ()
    rewritten_count: int = 0
    remaining_references: tuple[StringModuleReference, ...] = ()

    @property
    def rewritten_files(self) -> tuple[str, ...]:
        return tuple(sorted(rewrite.file_path for rewrite in self.rewrites))

    @property
    def before_sources(self) -> Mapping[str, str]:
        return {path: text for rewrite in self.rewrites
                for path, text in rewrite.before.sources(rewrite.file_path).items()}

    @property
    def rewritten_sources(self) -> Mapping[str, str]:
        return {path: text for rewrite in self.rewrites
                for path, text in rewrite.after.sources(rewrite.file_path).items()}

    def publish(self) -> None:
        """Write this already-collected plan without rescanning the repository."""
        for rewrite in self.rewrites:
            path = Path(rewrite.file_path)
            if path.read_text(encoding="utf-8") != rewrite.before.required_text(path):
                raise ValueError(f"String/config source changed after preview: {path}")
        for rewrite in self.rewrites:
            path = Path(rewrite.file_path)
            path.write_text(rewrite.after.required_text(path), encoding="utf-8")


_CollectedStringLiteral = declare_record('_CollectedStringLiteral', [('lineno', 'int'), ('col_offset', 'int'), ('end_lineno', 'int'), ('end_col_offset', 'int'), ('value', 'str'), ('in_joined_str', 'bool')])


def moved_module_names_for_result(
    snapshot: CodemodSourceSnapshot,
    deleted_file_paths: Sequence[str],
) -> tuple[str, ...]:
    """Resolve moved module names for deleted source paths from the pre-move snapshot."""

    deleted_resolved = {Path(p).resolve().as_posix() for p in deleted_file_paths}
    names: list[str] = []
    seen: set[str] = set()
    for module in snapshot.parsed_modules:
        if Path(module.file_path).resolve().as_posix() not in deleted_resolved:
            continue
        mod_name = module.module_name
        if mod_name and mod_name not in seen:
            seen.add(mod_name)
            names.append(mod_name)
    return tuple(sorted(names))


def infer_module_name_for_path(file_path: Path, roots: Sequence[str]) -> str:
    """Infer a dotted Python module name for a destination path under the scanned roots."""

    resolved = file_path.resolve()
    best_rel: Path | None = None
    for raw_root in roots:
        root_path = Path(raw_root).resolve()
        candidate_root = root_path.parent if root_path.is_file() else root_path
        try:
            rel = resolved.relative_to(candidate_root)
        except ValueError:
            continue
        if best_rel is None or len(rel.parts) < len(best_rel.parts):
            best_rel = rel
    rel_parts = list(best_rel.parts) if best_rel is not None else [resolved.name]
    if len(rel_parts) > 1 and rel_parts[0] == "src":
        rel_parts = rel_parts[1:]
    if rel_parts and rel_parts[-1] == "__init__.py":
        rel_parts = rel_parts[:-1]
    elif rel_parts and rel_parts[-1].endswith(".py"):
        rel_parts[-1] = rel_parts[-1][:-3]
    return ".".join(part for part in rel_parts if part)


def _build_module_pattern(old_modules: Sequence[str]) -> re.Pattern[str]:
    ordered = sorted(set(old_modules), key=len, reverse=True)
    escaped = "|".join(re.escape(mod) for mod in ordered)
    return re.compile(rf"(?<![A-Za-z0-9_])({escaped})(?![A-Za-z0-9_])")


def _string_literal_collector(_root: ast.AST):
    literals: list[_CollectedStringLiteral] = []
    _docstring_stmt: ast.stmt | None = None
    _docstring_expr: ast.expr | None = None
    _in_joined_str: bool = False

    def _visit_scoped(node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        nonlocal _docstring_stmt
        prev = _docstring_stmt
        _docstring_stmt = node.body[0] if node.body else None
        _visit_children(node)
        _docstring_stmt = prev

    def _visit_children(_cur: ast.AST) -> None:
        for _ch in ast.iter_child_nodes(_cur):
            _visit(_ch)

    def _visit(_node: ast.AST) -> None:
        nonlocal _docstring_expr, _docstring_stmt, _in_joined_str
        match _node:
            case ast.Expr():
                if _node is _docstring_stmt:
                    prev = _docstring_expr
                    _docstring_expr = _node.value
                    _visit_children(_node)
                    _docstring_expr = prev
                    return
                _visit_children(_node)
            case ast.JoinedStr():
                prev = _in_joined_str
                _in_joined_str = True
                _visit_children(_node)
                _in_joined_str = prev
            case ast.Constant():
                if _node is _docstring_expr:
                    return
                raw = _node.value
                if raw.__class__ is not str:
                    return
                end_lineno = _node.end_lineno or _node.lineno
                end_col = _node.end_col_offset or _node.col_offset
                literals.append(_CollectedStringLiteral(lineno=_node.lineno, col_offset=_node.col_offset, end_lineno=end_lineno, end_col_offset=end_col, value=str(raw), in_joined_str=_in_joined_str))
            case ast.Module() | ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef():
                _visit_scoped(_node)
            case _:
                _visit_children(_node)
    _visit(_root)
    return literals


def _iter_project_files(
    roots: Sequence[str],
    *,
    suffixes: frozenset[str],
) -> tuple[Path, ...]:
    seen: set[str] = set()
    collected: list[Path] = []
    for raw_root in roots:
        root_path = Path(raw_root).resolve()
        if root_path.is_file():
            key = root_path.as_posix()
            if root_path.suffix in suffixes and key not in seen:
                seen.add(key)
                collected.append(root_path)
            continue
        if not root_path.is_dir():
            continue
        for candidate in root_path.rglob("*"):
            if any(part in _IGNORED_DIR_NAMES for part in candidate.parts):
                continue
            if candidate.suffix not in suffixes or not candidate.is_file():
                continue
            key = candidate.resolve().as_posix()
            if key not in seen:
                seen.add(key)
                collected.append(candidate.resolve())
    return tuple(sorted(collected, key=lambda p: p.as_posix()))


def _append_reference_if_matched(
    refs: list[StringModuleReference],
    *,
    file_path: str,
    line: int,
    kind: str,
    text: str,
    pattern: re.Pattern[str],
) -> None:
    match = pattern.search(text)
    if match is None:
        return
    refs.append(
        StringModuleReference(
            file_path=file_path,
            line=line,
            kind=kind,
            old_module=match.group(1),
            snippet=text.strip()[:140],
        )
    )


def _scan_python_string_literals(
    file_path: str,
    source_text: str,
    pattern: re.Pattern[str],
) -> list[StringModuleReference]:
    try:
        tree = ast.parse(source_text, filename=file_path)
    except SyntaxError:
        return []
    collector = _string_literal_collector(tree)
    refs: list[StringModuleReference] = []
    for item in collector:
        _append_reference_if_matched(
            refs,
            file_path=file_path,
            line=item.lineno,
            kind="python-string",
            text=item.value,
            pattern=pattern,
        )
    return refs


def _scan_config_file(
    file_path: str,
    source_text: str,
    pattern: re.Pattern[str],
) -> list[StringModuleReference]:
    refs: list[StringModuleReference] = []
    for lineno, line in enumerate(source_text.splitlines(), start=1):
        _append_reference_if_matched(
            refs,
            file_path=file_path,
            line=lineno,
            kind="config",
            text=line,
            pattern=pattern,
        )
    return refs


def _line_byte_offsets(source_bytes: bytes) -> list[int]:
    offsets = [0]
    for line in source_bytes.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _rewrite_python_string_literals(
    file_path: str,
    source_text: str,
    module_map: Mapping[str, str],
    pattern: re.Pattern[str],
) -> tuple[str, int]:
    """Safely rewrite plain (non-docstring, non-f-string) Python string literals."""

    try:
        tree = ast.parse(source_text, filename=file_path)
    except SyntaxError:
        return source_text, 0
    collector = _string_literal_collector(tree)
    source_bytes = source_text.encode("utf-8")
    offsets = _line_byte_offsets(source_bytes)
    edits: list[tuple[int, int, bytes, int]] = []
    for item in collector:
        if item.in_joined_str or pattern.search(item.value) is None:
            continue
        if item.lineno - 1 >= len(offsets) or item.end_lineno - 1 >= len(offsets):
            continue
        start_b = offsets[item.lineno - 1] + item.col_offset
        end_b = offsets[item.end_lineno - 1] + item.end_col_offset
        raw_slice = source_bytes[start_b:end_b].decode("utf-8", errors="ignore")
        updated_slice, count = pattern.subn(lambda m: module_map[m.group(1)], raw_slice)
        if count > 0 and updated_slice != raw_slice:
            edits.append((start_b, end_b, updated_slice.encode("utf-8"), count))
    if not edits:
        return source_text, 0
    edits.sort(key=lambda e: e[0], reverse=True)
    mutable = bytearray(source_bytes)
    total_count = 0
    for start_b, end_b, repl, count in edits:
        mutable[start_b:end_b] = repl
        total_count += count
    candidate = mutable.decode("utf-8")
    try:
        ast.parse(candidate, filename=file_path)
    except SyntaxError:
        return source_text, 0
    return candidate, total_count


def audit_remaining_module_string_refs(
    old_modules: Sequence[str],
    *,
    roots: Sequence[str],
    rewritten_text_by_path: Mapping[str, str],
    deleted_paths: frozenset[str],
    max_results: int = 100,
) -> tuple[StringModuleReference, ...]:
    """Find remaining string-literal and config references to moved module names."""

    if not old_modules or not roots:
        return ()
    pattern = _build_module_pattern(old_modules)
    deleted_resolved = frozenset(Path(p).resolve().as_posix() for p in deleted_paths)
    rewritten_resolved = {
        Path(p).resolve().as_posix(): text
        for p, text in rewritten_text_by_path.items()
    }

    findings: list[StringModuleReference] = []

    py_files = _iter_project_files(roots, suffixes=frozenset({".py"}))
    candidate_py_paths = sorted(
        {p.as_posix() for p in py_files}
        | {p for p in rewritten_resolved if p.endswith(".py")}
    )
    for py_path in candidate_py_paths:
        if py_path in deleted_resolved:
            continue
        if py_path in rewritten_resolved:
            text = rewritten_resolved[py_path]
        else:
            try:
                text = Path(py_path).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
        findings.extend(_scan_python_string_literals(py_path, text, pattern))

    for cfg_path in _iter_project_files(roots, suffixes=_CONFIG_SUFFIXES):
        key = cfg_path.as_posix()
        if key in deleted_resolved:
            continue
        if key in rewritten_resolved:
            text = rewritten_resolved[key]
        else:
            try:
                text = cfg_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
        findings.extend(_scan_config_file(key, text, pattern))

    findings.sort(key=lambda ref: (ref.file_path, ref.line, ref.old_module, ref.kind))
    return tuple(findings[:max_results])


def rewrite_and_audit_moved_module_strings(
    module_map: Mapping[str, str],
    *,
    roots: Sequence[str],
    rewritten_text_by_path: Mapping[str, str],
    deleted_paths: frozenset[str],
    rewrite_strings: bool = False,
    rewrite_configs: bool = False,
    apply: bool = False,
    max_results: int = 100,
) -> StringRewriteOutcome:
    """Optionally rewrite moved module string/config references, then audit what remains."""

    effective_map = {old: new for old, new in module_map.items() if old and new and old != new}
    if not effective_map or not roots:
        return StringRewriteOutcome()
    pattern = _build_module_pattern(tuple(effective_map))
    deleted_resolved = frozenset(Path(p).resolve().as_posix() for p in deleted_paths)
    working_texts: dict[str, str] = {
        Path(p).resolve().as_posix(): text
        for p, text in rewritten_text_by_path.items()
    }
    rewrites: list[TextFileRewrite] = []
    rewritten_count = 0

    if rewrite_strings:
        py_files = _iter_project_files(roots, suffixes=frozenset({".py"}))
        candidate_py_paths = sorted(
            {p.as_posix() for p in py_files}
            | {p for p in working_texts if p.endswith(".py")}
        )
        for py_path in candidate_py_paths:
            if py_path in deleted_resolved:
                continue
            if py_path in working_texts:
                text = working_texts[py_path]
            else:
                try:
                    text = Path(py_path).read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
            updated, count = _rewrite_python_string_literals(py_path, text, effective_map, pattern)
            if count > 0 and updated != text:
                working_texts[py_path] = updated
                rewrites.append(TextFileRewrite(
                    file_path=py_path, before=PresentFileText(text), after=PresentFileText(updated),
                ))
                rewritten_count += count

    if rewrite_configs:
        for cfg_path in _iter_project_files(roots, suffixes=_CONFIG_SUFFIXES):
            key = cfg_path.as_posix()
            if key in deleted_resolved:
                continue
            try:
                text = cfg_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            updated, count = pattern.subn(lambda m: effective_map[m.group(1)], text)
            if count > 0 and updated != text:
                working_texts[key] = updated
                rewrites.append(TextFileRewrite(
                    file_path=key, before=PresentFileText(text), after=PresentFileText(updated),
                ))
                rewritten_count += count

    remaining = audit_remaining_module_string_refs(
        tuple(effective_map),
        roots=roots,
        rewritten_text_by_path=working_texts,
        deleted_paths=deleted_resolved,
        max_results=max_results,
    )
    outcome = StringRewriteOutcome(
        rewrites=tuple(rewrites),
        rewritten_count=rewritten_count,
        remaining_references=remaining,
    )
    if apply:
        outcome.publish()
    return outcome


def _display_path(file_path: str, cwd: Path) -> str:
    try:
        return Path(file_path).resolve().relative_to(cwd).as_posix()
    except ValueError:
        return file_path


def format_string_rewrite_lines(
    outcome: StringRewriteOutcome,
    *,
    cwd: Path,
    applied: bool,
) -> tuple[str, ...]:
    """Render concise summary lines for opt-in string/config rewrites."""

    if not outcome.rewritten_files:
        return ()
    prefix = "REWRITTEN" if applied else "DRY-RUN REWRITTEN"
    lines = [
        f"{prefix} STRING/CONFIG REFERENCES "
        f"({outcome.rewritten_count} occurrence(s) in {len(outcome.rewritten_files)} file(s)):"
    ]
    for path in outcome.rewritten_files:
        lines.append(f"  ~ {_display_path(path, cwd)}")
    return tuple(lines)


def format_string_audit_lines(
    refs: Sequence[StringModuleReference],
    *,
    cwd: Path,
) -> tuple[str, ...]:
    """Render concise `file:line` lines for remaining string/config references."""

    if not refs:
        return ()
    lines = [
        f"REMAINING STRING/CONFIG REFERENCES ({len(refs)}) — review/update manually:"
    ]
    for ref in refs:
        rel = _display_path(ref.file_path, cwd)
        lines.append(
            f"  {rel}:{ref.line} [{ref.kind}] `{ref.old_module}`: {ref.snippet}"
        )
    return tuple(lines)
