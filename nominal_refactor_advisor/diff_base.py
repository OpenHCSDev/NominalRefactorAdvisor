"""Compare NRA findings on changed Python files against a git base ref."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile
import time

from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    DetectorConfig,
    analysis_cache_dir_for,
    analyze_modules_with_cache,
    parse_python_module_roots,
)
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy, ScanCache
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


def _finding_delta_key(finding: RefactorFinding) -> tuple[str, str, str, str, str]:
    primary: SourceLocation | None = finding.primary_evidence
    return (
        finding.detector_id,
        finding.pattern_id.value,
        finding.title,
        "" if primary is None else primary.file_path,
        "" if primary is None else primary.symbol,
    )


def _diff_normalized_findings(
    head_findings: Sequence[RefactorFinding],
    base_findings: Sequence[RefactorFinding],
) -> tuple[tuple[RefactorFinding, ...], tuple[RefactorFinding, ...], int]:
    base_counts = Counter(_finding_delta_key(finding) for finding in base_findings)
    remaining_base = Counter(base_counts)
    new_findings: list[RefactorFinding] = []
    unchanged_count = 0
    for finding in head_findings:
        key = _finding_delta_key(finding)
        if remaining_base[key] > 0:
            remaining_base[key] -= 1
            unchanged_count += 1
        else:
            new_findings.append(finding)

    head_counts = Counter(_finding_delta_key(finding) for finding in head_findings)
    remaining_head = Counter(head_counts)
    gone_findings: list[RefactorFinding] = []
    for finding in base_findings:
        key = _finding_delta_key(finding)
        if remaining_head[key] > 0:
            remaining_head[key] -= 1
        else:
            gone_findings.append(finding)
    return tuple(new_findings), tuple(gone_findings), unchanged_count


def _discover_changed_python_files(
    repo_root: Path,
    base_commit: str,
    requested_paths: Sequence[Path],
    source_policy: PythonSourcePathPolicy,
) -> tuple[str, ...]:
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
        return tuple(sorted(set(explicit_files)))

    diff_output = _run_git(
        resolved_root,
        ("diff", "--name-only", "--diff-filter=ACMR", base_commit, "--", "*.py"),
    )
    untracked_output = _run_git(
        resolved_root,
        ("ls-files", "--others", "--exclude-standard", "--", "*.py"),
    )
    candidates = {
        line.strip()
        for line in (*diff_output.splitlines(), *untracked_output.splitlines())
        if line.strip()
    }
    candidates.update(explicit_files)

    selected: list[str] = []
    for rel_posix in sorted(candidates):
        abs_path = resolved_root / rel_posix
        if not abs_path.is_file():
            continue
        if explicit_dirs and not any(
            abs_path.is_relative_to(directory) for directory in explicit_dirs
        ):
            continue
        if not source_policy.allows_file_path(abs_path):
            continue
        selected.append(rel_posix)
    return tuple(selected)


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


def _scan_focused_files(
    repo_root: Path,
    rel_paths: Sequence[str],
    *,
    config: DetectorConfig,
    source_policy: PythonSourcePathPolicy,
    cache_dir: Path | None,
    use_parse_cache: bool,
    analysis_workers: int,
    auto_context_root: bool,
) -> tuple[RefactorFinding, ...]:
    if not rel_paths:
        return ()
    requested = tuple((repo_root / rel_path).resolve() for rel_path in rel_paths)
    scope = AnalysisPathScope.from_requested_roots(
        requested,
        auto_context=auto_context_root,
    )
    with ScanCache.isolated_scope():
        with InstalledModule.cached_if_unset(
            None,
            repo_root=DeclaredRoot.enclosing_repo_root(scope.analysis_roots[0]),
        ):
            modules = parse_python_module_roots(
                scope.analysis_roots,
                cache_dir=cache_dir,
                use_parse_cache=use_parse_cache,
                source_policy=source_policy,
            )
            result = analyze_modules_with_cache(
                scope.analysis_roots,
                modules,
                config,
                analysis_cache_dir=analysis_cache_dir_for(
                    cache_dir, use_parse_cache
                ),
                analysis_workers=analysis_workers,
                source_policy=source_policy,
                report_scope=scope,
            )
    return tuple(_normalize_finding_paths(finding, repo_root) for finding in result.findings)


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

    changed_files = _discover_changed_python_files(
        repo_root,
        base_commit,
        requested_paths,
        source_policy,
    )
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

    t_head = time.perf_counter()
    head_findings = _scan_focused_files(
        repo_root,
        changed_files,
        config=config,
        source_policy=source_policy,
        cache_dir=cache_dir,
        use_parse_cache=use_parse_cache,
        analysis_workers=analysis_workers,
        auto_context_root=auto_context_root,
    )
    head_seconds = round(time.perf_counter() - t_head, 3)

    base_files = _existing_at_ref(repo_root, base_commit, changed_files)
    t_base = time.perf_counter()
    if not base_files:
        base_findings: tuple[RefactorFinding, ...] = ()
    else:
        scratch_parent = Path.home() / ".cache" / "agent-scratch" / "nra-diff-base"
        scratch_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch_parent, prefix="base-") as temp_dir:
            worktree_dir = Path(temp_dir) / "wt"
            _run_git(
                repo_root,
                ("worktree", "add", "--detach", "--quiet", str(worktree_dir), base_commit),
            )
            try:
                base_findings = _scan_focused_files(
                    worktree_dir,
                    base_files,
                    config=config,
                    source_policy=source_policy,
                    cache_dir=None,
                    use_parse_cache=False,
                    analysis_workers=analysis_workers,
                    auto_context_root=auto_context_root,
                )
            finally:
                subprocess.run(
                    (
                        "git",
                        "-C",
                        str(repo_root),
                        "worktree",
                        "remove",
                        "--force",
                        str(worktree_dir),
                    ),
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    check=False,
                )
    base_seconds = round(time.perf_counter() - t_base, 3)

    new_findings, gone_findings, unchanged_count = _diff_normalized_findings(
        head_findings,
        base_findings,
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
