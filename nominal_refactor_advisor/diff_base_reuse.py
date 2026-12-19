"""Worktree-independent merge-base baseline reuse and pure compact head->base carry-forward."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    default_detector_types_for_analysis,
)
from nominal_refactor_advisor.analysis_cache import PythonVersion
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.cache_checkout import (
    checkout_relative_paths,
    semantic_root_labels,
)
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.diff_report_inputs import AnalysisTargetFields
from nominal_refactor_advisor.fork_point_types import CommitCodeIdentity
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.result_reuse import ReuseKey
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


def relative_module_sources_digest(
    modules: ParsedModuleSet,
    roots: tuple[Path, ...],
) -> str:
    """Checkout-relative digest of parsed module sources so worktrees share merge-base keys."""

    digest = hashlib.blake2s(digest_size=16)
    rel_paths = checkout_relative_paths(
        tuple(module.path for module in modules),
        roots,
    )
    entries = sorted(
        (
            rel_path,
            module.module_name,
            module.source_signature,
        )
        for rel_path, module in zip(rel_paths, modules, strict=True)
    )
    for entry in entries:
        digest.update(("\0".join(entry) + "\n").encode("utf-8"))
    return digest.hexdigest()


def relative_declaration_files_digest(
    modules: ParsedModuleSet,
    repo_root: Path,
    declaration_names: tuple[str, ...],
) -> str:
    """Digest project declaration files with repo-relative labels inside `repo_root`."""

    resolved_root = repo_root.resolve()
    directories = {
        directory
        for module in modules
        for directory in Path(module.resolved_file_path).parents
    }
    entries: list[tuple[str, bytes]] = []
    for directory in directories:
        for name in declaration_names:
            declaration = directory / name
            if not declaration.is_file():
                continue
            try:
                label = f"repo:{declaration.relative_to(resolved_root).as_posix()}"
            except ValueError:
                label = f"abs:{declaration.as_posix()}"
            entries.append(
                (label, hashlib.blake2s(declaration.read_bytes(), digest_size=16).digest())
            )
    digest = hashlib.blake2s(digest_size=16)
    for label, content_digest in sorted(entries):
        digest.update(f"{label}\0".encode())
        digest.update(content_digest)
    return digest.hexdigest()


@dataclass(frozen=True, kw_only=True)
class DiffCommitBaselineKey(
    CommitCodeIdentity,
    AnalysisTargetFields,
):
    """Scope-invariant merge-base snapshot identity shared across all report roots for one commit."""

    base_sources: str
    declarations: str
    source_policy: PythonSourcePathPolicy
    python_version: PythonVersion

    @classmethod
    def from_base_snapshot(
        cls,
        *,
        fork_point: str,
        repo_root: Path,
        base_scope: AnalysisPathScope,
        base_modules: ParsedModuleSet,
        declaration_names: tuple[str, ...],
        config: DetectorConfig,
        source_policy: PythonSourcePathPolicy,
        code: str,
    ) -> DiffCommitBaselineKey:
        roots = base_scope.analysis_roots
        return cls(
            fork_point=fork_point,
            analysis_roots=semantic_root_labels(roots),
            base_sources=relative_module_sources_digest(base_modules, roots),
            declarations=relative_declaration_files_digest(
                base_modules, repo_root, declaration_names
            ),
            config=config,
            source_policy=source_policy,
            python_version=PythonVersion.running(),
            code=code,
        )


@dataclass(frozen=True)
class _DiffFindingsBaselineKey(ReuseKey[tuple[RefactorFinding, ...]]):
    """Shared merge-base findings key with deterministic blake2s token and identity reuse."""

    @cached_property
    def cache_token(self) -> str:
        return hashlib.blake2s(repr(self).encode("utf-8"), digest_size=16).hexdigest()

    def reused(self, value: tuple[RefactorFinding, ...]) -> tuple[RefactorFinding, ...]:
        return value


@dataclass(frozen=True)
class DiffRootBaselineKey(_DiffFindingsBaselineKey):
    """Per-report-root merge-base baseline identity so adding/removing changed files reuses cached roots."""

    commit: DiffCommitBaselineKey
    report_root: str | None

    def ancestor_report_roots(self) -> tuple[str | None, ...]:
        """Return strictly broader covering report-root labels, nearest-first, ending with whole-commit `None`."""
        if self.report_root is None:
            return ()
        normalized = self.report_root.replace("\\", "/").strip("/")
        if not normalized or normalized == ".":
            return (None,)
        parts = [part for part in normalized.split("/") if part and part != "."]
        ancestors: list[str | None] = [
            "/".join(parts[:depth]) for depth in range(len(parts) - 1, 0, -1)
        ]
        ancestors.append(None)
        return tuple(ancestors)

    def covering_keys(self) -> tuple[DiffRootBaselineKey, ...]:
        """Return strictly broader baseline keys on the same commit whose findings cover this root."""
        return tuple(
            DiffRootBaselineKey(commit=self.commit, report_root=ancestor)
            for ancestor in self.ancestor_report_roots()
        )

    def resolve_from_covering_root(
        self,
        load_covering: Callable[[DiffRootBaselineKey], Sequence[RefactorFinding] | None],
    ) -> tuple[RefactorFinding, ...] | None:
        """Slice findings from the nearest cached covering ancestor or whole-commit baseline."""
        if self.report_root is None:
            return None
        for covering_key in self.covering_keys():
            covering_findings = load_covering(covering_key)
            if covering_findings is not None:
                return filter_normalized_findings_for_report_root(
                    covering_findings, self.report_root
                )
        return None

    def resolve_from_whole_commit(
        self,
        load_whole_commit: Callable[[], Sequence[RefactorFinding] | None],
    ) -> tuple[RefactorFinding, ...] | None:
        if self.report_root is None:
            return None
        whole_commit_findings = load_whole_commit()
        if whole_commit_findings is None:
            return None
        return filter_normalized_findings_for_report_root(
            whole_commit_findings, self.report_root
        )


@dataclass(frozen=True)
class DiffDetectorBaselineKey(_DiffFindingsBaselineKey):
    """Per-detector merge-base baseline identity keyed on commit + detector + report root."""

    commit: DiffCommitBaselineKey
    detector_id: str
    report_root: str | None = None


def filter_normalized_findings_for_report_root(
    findings: Sequence[RefactorFinding],
    report_root: str,
) -> tuple[RefactorFinding, ...]:
    """Slice normalized repo-relative findings for a single report-root label."""

    normalized_root = report_root.replace("\\", "/").strip("/")
    if not normalized_root or normalized_root == ".":
        return tuple(findings)
    prefix = f"{normalized_root}/"
    matched: list[RefactorFinding] = []
    for finding in findings:
        for item in finding.evidence:
            candidate = item.file_path.replace("\\", "/").lstrip("./")
            if candidate == normalized_root or candidate.startswith(prefix):
                matched.append(finding)
                break
    return tuple(matched)



def _eligible_carry_forward_detectors(
    config: DetectorConfig,
    *,
    same_report_roots: bool,
) -> tuple[tuple[type[IssueDetector], tuple[type[CollectedFamily], ...]], ...]:
    selected = config.selected_detector_types(default_detector_types_for_analysis())
    eligible: list[tuple[type[IssueDetector], tuple[type[CollectedFamily], ...]]] = []
    for detector_type in selected:
        families = detector_type.carry_forward_projection_families(
            same_report_roots=same_report_roots
        )
        if families:
            eligible.append((detector_type, families))
    return tuple(eligible)


def _family_items_match_across_diff(
    family: type[CollectedFamily],
    differing_pairs: Sequence[tuple[ParsedModule | None, ParsedModule | None]],
) -> bool:
    for head_module, base_module in differing_pairs:
        if head_module is not None and base_module is not None:
            if not head_module.family_batch(family).matches_batch(
                base_module.family_batch(family)
            ):
                return False
            continue
        head_items = () if head_module is None else head_module.family_batch(family).items
        base_items = () if base_module is None else base_module.family_batch(family).items
        if head_items != base_items:
            return False
    return True


def carry_forward_pure_compact_detector_findings(
    *,
    source_modules: ParsedModuleSet,
    target_modules: ParsedModuleSet,
    source_findings_raw: Sequence[RefactorFinding],
    source_scope: AnalysisPathScope,
    target_scope: AnalysisPathScope,
    config: DetectorConfig,
    source_findings_repo_root: Path | None = None,
) -> Mapping[str, tuple[RefactorFinding, ...]]:
    """Carry forward exact findings for pure compact detectors whose input families did not change.

    Works in both directions (`head -> base` when base is cold, and `base -> head` when
    base is already cached in `DiffBaselineStore`). When `source_findings_repo_root` is
    provided, repo-relative stored finding paths are rebased back to `source_findings_repo_root`
    so `target_scope` filtering and downstream path normalization match raw analysis output.
    """

    if source_scope.analysis_roots != target_scope.analysis_roots:
        return {}
    same_report_roots = source_scope.report_roots == target_scope.report_roots
    if not same_report_roots and not all(
        source_scope.includes_report_path(root) for root in target_scope.resolved_report_roots
    ):
        return {}
    eligible = _eligible_carry_forward_detectors(
        config, same_report_roots=same_report_roots
    )
    if not eligible:
        return {}
    source_by_path = {module.resolved_file_path: module for module in source_modules}
    target_by_path = {module.resolved_file_path: module for module in target_modules}
    differing_pairs_list: list[tuple[ParsedModule | None, ParsedModule | None]] = []
    for path in source_by_path.keys() | target_by_path.keys():
        source_module = source_by_path.get(path)
        target_module = target_by_path.get(path)
        if source_module is target_module:
            continue
        if source_module is None or target_module is None:
            differing_pairs_list.append((source_module, target_module))
            continue
        if source_module.has_same_source_identity(target_module):
            continue
        differing_pairs_list.append((source_module, target_module))
    differing_pairs = tuple(differing_pairs_list)
    if len(differing_pairs) > 64:
        return {}
    families = tuple(
        dict.fromkeys(
            family
            for _, detector_families in eligible
            for family in detector_families
        )
    )
    if differing_pairs and families:
        diff_modules = tuple(
            module
            for pair in differing_pairs
            for module in pair
            if module is not None
        )
        if diff_modules:
            CollectedFamilyCacheContext.preload_families_batches(diff_modules, families)
    target_differing_pairs = tuple(
        pair
        for pair in differing_pairs
        if any(
            module is not None
            and target_scope.includes_report_file_path(module.resolved_file_path)
            for module in pair
        )
    )
    clean_families = frozenset(
        family
        for family in families
        if _family_items_match_across_diff(
            family,
            target_differing_pairs
            if family.focused_report_local_only
            else differing_pairs,
        )
    )
    unchanged_ids = frozenset(
        detector_id
        for detector_type, detector_families in eligible
        if (detector_id := detector_type.effective_detector_id()) is not None
        and all(family in clean_families for family in detector_families)
    )
    if not unchanged_ids:
        return {}
    resolved_root = (
        source_findings_repo_root.resolve()
        if source_findings_repo_root is not None
        else None
    )

    def _rebase(path_text: str) -> str:
        assert resolved_root is not None
        if os.path.isabs(path_text):
            return path_text
        return str((resolved_root / path_text).resolve())

    grouped: dict[str, list[RefactorFinding]] = defaultdict(list)
    for finding in source_findings_raw:
        if finding.detector_id not in unchanged_ids:
            continue
        rebased = (
            finding.with_normalized_paths(_rebase)
            if resolved_root is not None
            else finding
        )
        if not same_report_roots and not any(
            target_scope.includes_report_file_path(item.file_path)
            for item in rebased.evidence
        ):
            continue
        grouped[rebased.detector_id].append(rebased)
    return {
        detector_id: tuple(grouped.get(detector_id, ()))
        for detector_id in unchanged_ids
    }
