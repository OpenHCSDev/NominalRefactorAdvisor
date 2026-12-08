"""Compare NRA findings on changed Python files against a git base ref."""

from __future__ import annotations

from abc import ABC
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    DetectorConfig,
    analysis_cache_dir_for,
    analyze_modules_with_cache,
    parse_python_module_roots,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    ParsedModuleSourceProjection,
    PythonSourcePathPolicy,
    ScanCache,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation


def _run_git(repo_root: Path, args: Sequence[str]) -> str:
    completed = subprocess.run(
        ("git", "-C", str(repo_root), *args),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {completed.returncode}): {detail}"
        )
    return completed.stdout


def _relative_posix(path_text: str, root: Path) -> str:
    try:
        return Path(path_text).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path_text


def _normalize_finding_paths(
    finding: RefactorFinding,
    root: Path,
) -> RefactorFinding:
    return finding.with_normalized_paths(
        lambda path_text: _relative_posix(path_text, root)
    )


def _finding_delta_key(finding: RefactorFinding) -> tuple[str, ...]:
    return finding.metrics.diff_delta_key(finding)


def _diff_normalized_findings(
    head_findings: Sequence[RefactorFinding],
    base_findings: Sequence[RefactorFinding],
    *,
    changed_files: frozenset[str] = frozenset(),
) -> tuple[tuple[RefactorFinding, ...], tuple[RefactorFinding, ...], int]:
    base_by_key: dict[tuple[str, ...], deque[tuple[int, RefactorFinding]]] = defaultdict(
        deque
    )
    for index, finding in enumerate(base_findings):
        base_by_key[_finding_delta_key(finding)].append((index, finding))

    new_findings: list[RefactorFinding] = []
    unmatched_head: list[RefactorFinding] = []
    consumed_base_indices: set[int] = set()
    unchanged_count = 0
    for finding in head_findings:
        bucket = base_by_key.get(_finding_delta_key(finding))
        if bucket:
            base_index, base_finding = bucket.popleft()
            consumed_base_indices.add(base_index)
            if finding.metrics.regressed_against(base_finding.metrics):
                new_findings.append(
                    finding.metrics.focus_diff_regression(
                        finding,
                        base_finding,
                        changed_files,
                    )
                )
            else:
                unchanged_count += 1
        else:
            unmatched_head.append(finding)

    remaining_base_by_reloc: dict[
        tuple[str, ...], deque[tuple[int, RefactorFinding]]
    ] = defaultdict(deque)
    for index, base_finding in enumerate(base_findings):
        if index in consumed_base_indices:
            continue
        reloc_key = base_finding.metrics.relocated_diff_delta_key(base_finding)
        if reloc_key is not None:
            remaining_base_by_reloc[reloc_key].append((index, base_finding))

    for finding in unmatched_head:
        reloc_key = finding.metrics.relocated_diff_delta_key(finding)
        reloc_bucket = (
            remaining_base_by_reloc.get(reloc_key) if reloc_key is not None else None
        )
        if reloc_bucket:
            base_index, base_finding = reloc_bucket.popleft()
            consumed_base_indices.add(base_index)
            if finding.metrics.regressed_against(base_finding.metrics):
                new_findings.append(
                    finding.metrics.focus_diff_regression(
                        finding,
                        base_finding,
                        changed_files,
                    )
                )
            else:
                unchanged_count += 1
        else:
            new_findings.append(
                finding.metrics.focus_diff_addition(
                    finding,
                    changed_files,
                )
            )

    gone_findings = tuple(
        finding
        for index, finding in enumerate(base_findings)
        if index not in consumed_base_indices
    )
    return tuple(new_findings), gone_findings, unchanged_count


def _git_untracked_python_paths(repo_root: Path) -> tuple[str, ...]:
    output = _run_git(
        repo_root,
        ("ls-files", "--others", "--exclude-standard", "--", "*.py"),
    )
    return tuple(sorted({line.strip() for line in output.splitlines() if line.strip()}))


class _GitDiffStatus(ABC, metaclass=AutoRegisterMeta):
    """Git `--name-status --no-renames` status decoded once at the git boundary."""

    __registry_key__ = "code"
    code: ClassVar[str]

    @classmethod
    def record(
        cls,
        rel_path: str,
        present: list[str],
        restore: list[str],
        added: list[str],
    ) -> None:
        del added
        present.append(rel_path)
        restore.append(rel_path)

    @classmethod
    def decode(cls, raw_code: str) -> type[_GitDiffStatus]:
        return cls.__registry__.get(raw_code, _GitModifiedStatus)


class _GitAddedStatus(_GitDiffStatus):
    code = "A"

    @classmethod
    def record(
        cls,
        rel_path: str,
        present: list[str],
        restore: list[str],
        added: list[str],
    ) -> None:
        del restore
        present.append(rel_path)
        added.append(rel_path)


class _GitDeletedStatus(_GitDiffStatus):
    code = "D"

    @classmethod
    def record(
        cls,
        rel_path: str,
        present: list[str],
        restore: list[str],
        added: list[str],
    ) -> None:
        del present, added
        restore.append(rel_path)


class _GitModifiedStatus(_GitDiffStatus):
    code = "M"


@dataclass(frozen=True)
class _GitPythonDiffChanges:
    """Git diff against `base_commit` (with `--no-renames`), decoded once at the boundary."""

    present_in_head: tuple[str, ...]
    restore_from_base: tuple[str, ...]
    added_since_base: tuple[str, ...]

    @classmethod
    def from_repo(cls, repo_root: Path, base_commit: str) -> _GitPythonDiffChanges:
        output = _run_git(
            repo_root,
            ("diff", "--no-renames", "--name-status", base_commit, "--", "*.py"),
        )
        present: list[str] = []
        restore: list[str] = []
        added: list[str] = []
        for raw_line in output.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            raw_code, _, rel_path = line.partition("\t")
            if not raw_code or not rel_path:
                continue
            _GitDiffStatus.decode(raw_code).record(rel_path, present, restore, added)
        return cls(
            present_in_head=tuple(sorted(set(present))),
            restore_from_base=tuple(sorted(set(restore))),
            added_since_base=tuple(sorted(set(added))),
        )


@dataclass(frozen=True)
class _DiscoveredDiffScope:
    """Changed Python files split into head and base report boundaries."""

    head_files: tuple[str, ...]
    base_files: tuple[str, ...]

    @property
    def changed_files(self) -> tuple[str, ...]:
        return tuple(sorted({*self.head_files, *self.base_files}))


def _filter_rel_paths_for_request(
    resolved_root: Path,
    candidates: set[str],
    explicit_dirs: Sequence[Path],
    source_policy: PythonSourcePathPolicy,
    *,
    explicit_files: frozenset[str] = frozenset(),
    require_on_disk: bool,
) -> tuple[str, ...]:
    selected: list[str] = []
    for rel_posix in sorted(candidates):
        abs_path = resolved_root / rel_posix
        if require_on_disk and not abs_path.is_file():
            continue
        if (
            explicit_dirs
            and rel_posix not in explicit_files
            and not any(
                abs_path.is_relative_to(directory) for directory in explicit_dirs
            )
        ):
            continue
        if not source_policy.allows_file_path(abs_path):
            continue
        selected.append(rel_posix)
    return tuple(selected)


def _discover_diff_scope(
    repo_root: Path,
    base_commit: str,
    requested_paths: Sequence[Path],
    source_policy: PythonSourcePathPolicy,
    *,
    git_changes: _GitPythonDiffChanges,
    untracked_paths: tuple[str, ...],
) -> _DiscoveredDiffScope:
    resolved_root = repo_root.resolve()
    explicit_files: list[str] = []
    explicit_dirs: list[Path] = []
    for raw_path in requested_paths:
        resolved = raw_path.resolve()
        if resolved.is_file():
            if resolved.suffix == ".py":
                explicit_files.append(resolved.relative_to(resolved_root).as_posix())
        elif resolved.is_dir() and resolved != resolved_root:
            explicit_dirs.append(resolved)

    if explicit_files and not explicit_dirs:
        head_files = tuple(sorted(set(explicit_files)))
        base_files = _existing_at_ref(resolved_root, base_commit, head_files)
        return _DiscoveredDiffScope(head_files=head_files, base_files=base_files)

    explicit_file_set = frozenset(explicit_files)
    head_candidates = {
        *git_changes.present_in_head,
        *untracked_paths,
        *explicit_files,
    }
    base_candidates = {
        *git_changes.restore_from_base,
        *_existing_at_ref(resolved_root, base_commit, explicit_files),
    }
    head_files = _filter_rel_paths_for_request(
        resolved_root,
        head_candidates,
        explicit_dirs,
        source_policy,
        explicit_files=explicit_file_set,
        require_on_disk=True,
    )
    base_files = _filter_rel_paths_for_request(
        resolved_root,
        base_candidates,
        explicit_dirs,
        source_policy,
        explicit_files=explicit_file_set,
        require_on_disk=False,
    )
    return _DiscoveredDiffScope(head_files=head_files, base_files=base_files)


def _existing_at_ref(
    repo_root: Path,
    base_commit: str,
    rel_paths: Sequence[str],
) -> tuple[str, ...]:
    if not rel_paths:
        return ()
    output = _run_git(
        repo_root,
        ("ls-tree", "--name-only", base_commit, "--", *rel_paths),
    )
    return tuple(sorted(line.strip() for line in output.splitlines() if line.strip()))


def _project_base_modules(
    repo_root: Path,
    base_commit: str,
    head_modules: ParsedModuleSet,
    analysis_roots: tuple[Path, ...],
    source_policy: PythonSourcePathPolicy,
    *,
    git_changes: _GitPythonDiffChanges,
    untracked_paths: tuple[str, ...],
) -> ParsedModuleSet:
    """Build the `base_commit` ParsedModuleSet in memory, reusing all unchanged
    `ParsedModule` instances and their already-computed family batches."""

    resolved_root = repo_root.resolve()
    resolved_analysis_roots = tuple(root.resolve() for root in analysis_roots)

    def within_analysis_roots(path: Path) -> bool:
        return any(
            path == root or path.is_relative_to(root)
            for root in resolved_analysis_roots
        )

    added_or_untracked_resolved = {
        str((resolved_root / rel).resolve())
        for rel in (*git_changes.added_since_base, *untracked_paths)
    }

    retained_head = tuple(
        module
        for module in head_modules
        if module.resolved_file_path not in added_or_untracked_resolved
        and within_analysis_roots(Path(module.resolved_file_path))
    )

    overlay: dict[str, str] = {}
    for rel in git_changes.restore_from_base:
        abs_path = (resolved_root / rel).resolve()
        if not within_analysis_roots(abs_path):
            continue
        if not source_policy.allows_file_path(abs_path):
            continue
        overlay[str(abs_path)] = _run_git(resolved_root, ("show", f"{base_commit}:{rel}"))

    if not overlay:
        return ParsedModuleSet.of(retained_head)

    projected = ParsedModuleSourceProjection(
        modules=retained_head,
        source_overlay_by_file_path=overlay,
        analysis_roots=analysis_roots,
    ).projected_modules
    return ParsedModuleSet.of(projected)


@dataclass(frozen=True)
class DiffBaseReport(DataclassJsonReport):
    """Delta of NRA findings between working tree and a git base revision."""

    base_ref: str
    base_commit: str
    repo_root: str
    changed_files: tuple[str, ...]
    head_finding_count: int
    base_finding_count: int
    unchanged_count: int
    new_findings: tuple[RefactorFinding, ...]
    gone_findings: tuple[RefactorFinding, ...]
    head_seconds: float
    base_seconds: float
    total_seconds: float

    def format_markdown(self) -> str:
        lines = [
            f"# Diff against `{self.base_ref}` (`{self.base_commit[:8]}`)",
            "",
            (
                f"Changed Python files: {len(self.changed_files)} | "
                f"NEW: {len(self.new_findings)} | "
                f"GONE: {len(self.gone_findings)} | "
                f"UNCHANGED: {self.unchanged_count} | "
                f"Wall: {self.total_seconds:.2f}s "
                f"(head {self.head_seconds:.2f}s, base {self.base_seconds:.2f}s)"
            ),
        ]
        if not self.changed_files:
            lines.append("")
            lines.append("No changed Python files to analyze.")
            return "\n".join(lines)
        if self.new_findings:
            lines.append("")
            lines.append(f"## NEW ({len(self.new_findings)})")
            for finding in self.new_findings:
                loc = finding.primary_evidence
                where = f"{loc.file_path}:{loc.line}" if loc is not None else ""
                lines.append(
                    f"- [{finding.detector_id}] `{where}` {finding.title} — {finding.summary}"
                )
        if self.gone_findings:
            lines.append("")
            lines.append(f"## GONE ({len(self.gone_findings)})")
            for finding in self.gone_findings:
                loc = finding.primary_evidence
                where = f"{loc.file_path}:{loc.line}" if loc is not None else ""
                lines.append(
                    f"- [{finding.detector_id}] `{where}` {finding.title} — {finding.summary}"
                )
        return "\n".join(lines)


def run_diff_base_analysis(
    requested_paths: Sequence[Path],
    *,
    base_ref: str,
    config: DetectorConfig,
    source_policy: PythonSourcePathPolicy,
    cache_dir: Path | None,
    use_parse_cache: bool,
    analysis_workers: int,
    auto_context_root: bool,
) -> DiffBaseReport:
    """Analyze changed Python files against `base_ref` and classify NEW/GONE/UNCHANGED."""

    t_start = time.perf_counter()
    anchor = (requested_paths[0] if requested_paths else Path.cwd()).resolve()
    anchor_dir = anchor if anchor.is_dir() else anchor.parent
    repo_root = Path(_run_git(anchor_dir, ("rev-parse", "--show-toplevel")).strip()).resolve()
    base_commit = _run_git(
        repo_root, ("rev-parse", "--verify", f"{base_ref}^{{commit}}")
    ).strip()

    git_changes = _GitPythonDiffChanges.from_repo(repo_root, base_commit)
    untracked_paths = _git_untracked_python_paths(repo_root)
    diff_scope = _discover_diff_scope(
        repo_root,
        base_commit,
        requested_paths,
        source_policy,
        git_changes=git_changes,
        untracked_paths=untracked_paths,
    )
    changed_files = diff_scope.changed_files
    if not changed_files:
        return DiffBaseReport(
            base_ref=base_ref,
            base_commit=base_commit,
            repo_root=str(repo_root),
            changed_files=(),
            head_finding_count=0,
            base_finding_count=0,
            unchanged_count=0,
            new_findings=(),
            gone_findings=(),
            head_seconds=0.0,
            base_seconds=0.0,
            total_seconds=round(time.perf_counter() - t_start, 3),
        )

    head_scope = (
        AnalysisPathScope.from_requested_roots(
            tuple((repo_root / rel_path).resolve() for rel_path in diff_scope.head_files),
            auto_context=auto_context_root,
        )
        if diff_scope.head_files
        else None
    )
    base_scope = (
        AnalysisPathScope.from_requested_roots(
            tuple((repo_root / rel_path).resolve() for rel_path in diff_scope.base_files),
            auto_context=auto_context_root,
        )
        if diff_scope.base_files
        else None
    )
    anchor_scope = head_scope if head_scope is not None else base_scope
    assert anchor_scope is not None
    anchor_analysis_root = anchor_scope.analysis_roots[0]

    with ScanCache.isolated_scope():
        with InstalledModule.cached_if_unset(
            None,
            repo_root=DeclaredRoot.enclosing_repo_root(anchor_analysis_root),
        ):
            t_head = time.perf_counter()
            if head_scope is None:
                head_modules = (
                    parse_python_module_roots(
                        base_scope.analysis_roots,
                        cache_dir=cache_dir,
                        use_parse_cache=use_parse_cache,
                        source_policy=source_policy,
                    )
                    if base_scope is not None and base_scope.has_report_filter
                    else ParsedModuleSet.of(())
                )
                head_findings: tuple[RefactorFinding, ...] = ()
            else:
                head_modules = parse_python_module_roots(
                    head_scope.analysis_roots,
                    cache_dir=cache_dir,
                    use_parse_cache=use_parse_cache,
                    source_policy=source_policy,
                )
                head_result = analyze_modules_with_cache(
                    head_scope.analysis_roots,
                    head_modules,
                    config,
                    analysis_cache_dir=analysis_cache_dir_for(cache_dir, use_parse_cache),
                    analysis_workers=analysis_workers,
                    source_policy=source_policy,
                    report_scope=head_scope,
                )
                head_findings = tuple(
                    _normalize_finding_paths(finding, repo_root)
                    for finding in head_result.findings
                )
            head_seconds = round(time.perf_counter() - t_head, 3)

            t_base = time.perf_counter()
            if base_scope is None:
                base_findings: tuple[RefactorFinding, ...] = ()
            else:
                base_modules = _project_base_modules(
                    repo_root,
                    base_commit,
                    head_modules,
                    base_scope.analysis_roots,
                    source_policy,
                    git_changes=git_changes,
                    untracked_paths=untracked_paths,
                )
                base_result = analyze_modules_with_cache(
                    base_scope.analysis_roots,
                    base_modules,
                    config,
                    analysis_cache_dir=analysis_cache_dir_for(
                        cache_dir, use_parse_cache
                    ),
                    analysis_workers=analysis_workers,
                    source_policy=source_policy,
                    report_scope=base_scope,
                )
                base_findings = tuple(
                    _normalize_finding_paths(finding, repo_root)
                    for finding in base_result.findings
                )
            base_seconds = round(time.perf_counter() - t_base, 3)

    new_findings, gone_findings, unchanged_count = _diff_normalized_findings(
        head_findings,
        base_findings,
        changed_files=frozenset(changed_files),
    )
    return DiffBaseReport(
        base_ref=base_ref,
        base_commit=base_commit,
        repo_root=str(repo_root),
        changed_files=changed_files,
        head_finding_count=len(head_findings),
        base_finding_count=len(base_findings),
        unchanged_count=unchanged_count,
        new_findings=new_findings,
        gone_findings=gone_findings,
        head_seconds=head_seconds,
        base_seconds=base_seconds,
        total_seconds=round(time.perf_counter() - t_start, 3),
    )
