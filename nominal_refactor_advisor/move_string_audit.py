"""Post-move audit for remaining string-literal and config-file module path references."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import re

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot

_CONFIG_SUFFIXES = frozenset({".toml", ".yaml", ".yml", ".json", ".ini", ".cfg"})
_IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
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
    """One remaining non-AST string or config reference to a moved module path."""

    file_path: str
    line: int
    kind: str
    old_module: str
    snippet: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def moved_module_names_for_result(
    snapshot: CodemodSourceSnapshot,
    deleted_file_paths: Sequence[str],
) -> tuple[str, ...]:
    """Return sorted dotted module names for every deleted source module in `snapshot`."""

    deleted_resolved = frozenset(
        Path(path).resolve().as_posix() for path in deleted_file_paths
    )
    found: set[str] = set()
    for module in snapshot.parsed_modules:
        mod_path = Path(module.file_path).resolve().as_posix()
        if mod_path in deleted_resolved and module.module_name:
            found.add(module.module_name)
    return tuple(sorted(found))


def _build_module_pattern(old_modules: Sequence[str]) -> re.Pattern[str]:
    ordered = sorted(set(old_modules), key=lambda name: (-len(name), name))
    escaped = "|".join(re.escape(name) for name in ordered)
    return re.compile(rf"(?<![A-Za-z0-9_.])({escaped})(?:[.:][A-Za-z0-9_.*:]+)?(?![A-Za-z0-9_])")


class _StringLiteralCollector(ast.NodeVisitor):
    """Collect non-docstring Python string constants via AST visitor dispatch."""

    def __init__(self) -> None:
        self.literals: list[tuple[int, str]] = []
        self._docstring_stmt: ast.stmt | None = None
        self._docstring_expr: ast.expr | None = None

    def _visit_scoped(
        self,
        node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        prev = self._docstring_stmt
        self._docstring_stmt = node.body[0] if node.body else None
        self.generic_visit(node)
        self._docstring_stmt = prev

    visit_Module = _visit_scoped
    visit_ClassDef = _visit_scoped
    visit_FunctionDef = _visit_scoped
    visit_AsyncFunctionDef = _visit_scoped

    def visit_Expr(self, node: ast.Expr) -> None:
        if node is self._docstring_stmt:
            prev = self._docstring_expr
            self._docstring_expr = node.value
            self.generic_visit(node)
            self._docstring_expr = prev
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if node is self._docstring_expr:
            return
        raw = node.value
        if raw.__class__ is not str:
            return
        self.literals.append((node.lineno, str(raw)))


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
    collector = _StringLiteralCollector()
    collector.visit(tree)
    refs: list[StringModuleReference] = []
    for lineno, literal_text in collector.literals:
        _append_reference_if_matched(
            refs,
            file_path=file_path,
            line=lineno,
            kind="python-string",
            text=literal_text,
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
        try:
            text = cfg_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        findings.extend(_scan_config_file(key, text, pattern))

    findings.sort(key=lambda ref: (ref.file_path, ref.line, ref.old_module, ref.kind))
    return tuple(findings[:max_results])


def _display_path(file_path: str, cwd: Path) -> str:
    try:
        return Path(file_path).resolve().relative_to(cwd).as_posix()
    except ValueError:
        return file_path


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
