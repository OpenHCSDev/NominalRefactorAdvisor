"""Worktree-independent merge-base baseline reuse and pure compact head->base carry-forward."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
import hashlib
from pathlib import Path
import pickle

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    SortedFindingsAuthority,
    default_detector_types_for_analysis,
)
from nominal_refactor_advisor.analysis_cache import PythonVersion
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    _replace_atomically,
)
from nominal_refactor_advisor.cache_checkout import (
    checkout_relative_path,
    semantic_root_labels,
)
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.diff_report_inputs import AnalysisTargetFields
from nominal_refactor_advisor.fork_point_types import CommitCodeIdentity
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.result_reuse import ResultReuse, ReuseKey
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


def relative_module_sources_digest(
    modules: ParsedModuleSet,
    roots: tuple[Path, ...],
) -> str:
    """Checkout-relative digest of parsed module sources so worktrees share merge-base keys."""

    digest = hashlib.blake2s(digest_size=16)
    entries = sorted(
        (
            checkout_relative_path(module.path, roots),
            module.module_name,
            module.source_signature,
        )
        for module in modules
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
        digest.update(f"{label}\0".encode("utf-8"))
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
class DiffRootBaselineKey(ReuseKey[tuple[RefactorFinding, ...]]):
    """Per-report-root merge-base baseline identity so adding/removing changed files reuses cached roots."""

    commit: DiffCommitBaselineKey
    report_root: str | None

    @cached_property
    def cache_token(self) -> str:
        return hashlib.blake2s(repr(self).encode("utf-8"), digest_size=16).hexdigest()

    def reused(self, value: tuple[RefactorFinding, ...]) -> tuple[RefactorFinding, ...]:
        return value


@dataclass(frozen=True)
class DiffBaselineStore:
    """256-bucket sharded disk persistence backing `ResultReuse.baselines` per report root."""

    analysis_cache_dir: Path | None

    def _entry_path(self, key: DiffRootBaselineKey) -> Path | None:
        if self.analysis_cache_dir is None:
            return None
        token = key.cache_token
        return self.analysis_cache_dir / "diff-baselines" / token[:2] / f"{token}.pkl"

    def load(self, key: DiffRootBaselineKey) -> tuple[RefactorFinding, ...] | None:
        path = self._entry_path(key)
        if path is None:
            return None
        try:
            saved_key, findings = pickle.loads(path.read_bytes())
            if saved_key != key:
                return None
            return tuple(findings)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, TypeError, ValueError):
            return None

    def store(self, key: DiffRootBaselineKey, findings: tuple[RefactorFinding, ...]) -> None:
        path = self._entry_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        _replace_atomically(
            path, pickle.dumps((key, findings), protocol=pickle.HIGHEST_PROTOCOL)
        )

    def recall_roots(
        self,
        commit_key: DiffCommitBaselineKey,
        report_roots: Sequence[str | None],
        compute_missing: Callable[
            [tuple[str | None, ...]], Mapping[str | None, tuple[RefactorFinding, ...]]
        ],
    ) -> tuple[RefactorFinding, ...]:
        ordered_roots = tuple(dict.fromkeys(report_roots))
        if not ordered_roots:
            return ()
        root_keys = tuple(
            DiffRootBaselineKey(commit=commit_key, report_root=root) for root in ordered_roots
        )
        root_key_by_reuse: dict[ReuseKey[tuple[RefactorFinding, ...]], DiffRootBaselineKey] = {
            key: key for key in root_keys
        }

        def load_or_compute_missing(
            missing_keys: tuple[ReuseKey[tuple[RefactorFinding, ...]], ...],
        ) -> dict[ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]]:
            resolved: dict[ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]] = {}
            still_missing: list[DiffRootBaselineKey] = []
            for reuse_key in missing_keys:
                key = root_key_by_reuse[reuse_key]
                persisted = self.load(key)
                if persisted is not None:
                    resolved[key] = persisted
                else:
                    still_missing.append(key)
            if still_missing:
                computed = compute_missing(tuple(key.report_root for key in still_missing))
                for key in still_missing:
                    findings = tuple(computed.get(key.report_root, ()))
                    self.store(key, findings)
                    resolved[key] = findings
            return resolved

        recalled = ResultReuse.baselines.recall_many(root_keys, load_or_compute_missing)
        if len(root_keys) == 1:
            return recalled[root_keys[0]]
        unique_findings: list[RefactorFinding] = []
        seen: set[RefactorFinding] = set()
        for key in root_keys:
            for finding in recalled[key]:
                unnumbered = (
                    finding if not finding.occurrence else replace(finding, occurrence=0)
                )
                if unnumbered not in seen:
                    seen.add(unnumbered)
                    unique_findings.append(unnumbered)
        return tuple(SortedFindingsAuthority.sort(unique_findings))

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


def unchanged_pure_compact_detector_findings(
    *,
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    head_findings_raw: Sequence[RefactorFinding],
    head_scope: AnalysisPathScope,
    base_scope: AnalysisPathScope,
    config: DetectorConfig,
) -> Mapping[str, tuple[RefactorFinding, ...]]:
    """Carry forward exact `head` findings for pure compact detectors whose input families did not change."""

    if head_scope.analysis_roots != base_scope.analysis_roots:
        return {}
    same_report_roots = head_scope.report_roots == base_scope.report_roots
    if not same_report_roots and not all(
        head_scope.includes_report_path(root) for root in base_scope.resolved_report_roots
    ):
        return {}
    eligible = _eligible_carry_forward_detectors(
        config, same_report_roots=same_report_roots
    )
    if not eligible:
        return {}
    head_by_path = {module.resolved_file_path: module for module in head_modules}
    base_by_path = {module.resolved_file_path: module for module in base_modules}
    differing_pairs_list: list[tuple[ParsedModule | None, ParsedModule | None]] = []
    for path in head_by_path.keys() | base_by_path.keys():
        head_module = head_by_path.get(path)
        base_module = base_by_path.get(path)
        if head_module is base_module:
            continue
        if head_module is None or base_module is None:
            differing_pairs_list.append((head_module, base_module))
            continue
        if head_module.has_same_source_identity(base_module):
            continue
        differing_pairs_list.append((head_module, base_module))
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
    clean_families = frozenset(
        family
        for family in families
        if _family_items_match_across_diff(family, differing_pairs)
    )
    unchanged_ids = frozenset(
        detector_id
        for detector_type, detector_families in eligible
        if (detector_id := detector_type.effective_detector_id()) is not None
        and all(family in clean_families for family in detector_families)
    )
    if not unchanged_ids:
        return {}
    grouped: dict[str, list[RefactorFinding]] = defaultdict(list)
    for finding in head_findings_raw:
        if finding.detector_id not in unchanged_ids:
            continue
        if not same_report_roots and not any(
            base_scope.includes_report_file_path(item.file_path)
            for item in finding.evidence
        ):
            continue
        grouped[finding.detector_id].append(finding)
    return {
        detector_id: tuple(grouped.get(detector_id, ()))
        for detector_id in unchanged_ids
    }
