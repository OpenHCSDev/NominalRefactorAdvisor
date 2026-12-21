"""Persistent detector-output cache keyed by source and detector identity."""

from __future__ import annotations

from functools import lru_cache

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
import fcntl
from functools import cached_property
import hashlib
import os
from pathlib import Path
import pickle
import sys
from time import monotonic, sleep
from types import TracebackType
from typing import BinaryIO, Generic, TypeAlias, TypeVar

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.cache_tokens import ReprCacheTokenMixin
from nominal_refactor_advisor.interpreter import PythonVersion
from nominal_refactor_advisor.ast_tools import (
    FileStat,
    ParsedModule,
    PythonModuleInputs,
    PythonSourcePathPolicy,
    python_source_paths_for_roots,
    semantic_python_source_hash,
)
from nominal_refactor_advisor.cache_checkout import (
    CacheCheckoutPathError,
    CheckoutRelocation,
    checkout_relative_path,
    inferred_checkout_roots,
    lexical_absolute_path,
    presentation_root_texts,
    rebase_checkout_path,
    semantic_root_labels,
)
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
)
from nominal_refactor_advisor.finding_counts import FindingSummary
from nominal_refactor_advisor.implementation_identity import (
    ImplementationSource,
    declaration_implementation_module_names,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.planner import (
    RefactorExecutionPlanReport,
    build_refactor_execution_plan,
)
from nominal_refactor_advisor.quoted_reference import DeclaredInterpreter
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_descent import (
    SemanticDescentModuleFamilySignature,
)
from nominal_refactor_advisor.source_identity import python_source_cache_signature
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


@dataclass(frozen=True)
class AnalysisCacheSchema:
    """Nominal schema identity for persisted detector-output cache entries."""

    version: int = 19


analysis_cache_schema = AnalysisCacheSchema()


@dataclass(frozen=True)
class SourceFileSignatureCacheSchema:
    """Nominal schema identity for persisted source-content signature entries."""

    version: int = 4


source_file_signature_cache_schema = SourceFileSignatureCacheSchema()


AnalysisCacheResolutionT = TypeVar("AnalysisCacheResolutionT")


class AnalysisCacheResolutionABC(ABC, Generic[AnalysisCacheResolutionT]):
    """Operations required to resolve one cache-status member."""

    @property
    @abstractmethod
    def cache_result(self) -> AnalysisCacheResolutionT:
        raise NotImplementedError

    @abstractmethod
    def analyze_without_persistence(self) -> AnalysisCacheResolutionT:
        raise NotImplementedError

    @abstractmethod
    def analyze_and_store_miss(self) -> AnalysisCacheResolutionT:
        raise NotImplementedError


class AnalysisCacheResolutionPolicyABC(ABC):
    """Leaf execution policy carried by an analysis-cache status member."""

    @abstractmethod
    def resolve(
        self,
        authority: AnalysisCacheResolutionABC[AnalysisCacheResolutionT],
    ) -> AnalysisCacheResolutionT:
        raise NotImplementedError


class ReuseCompleteCacheResult(AnalysisCacheResolutionPolicyABC):
    def resolve(
        self,
        authority: AnalysisCacheResolutionABC[AnalysisCacheResolutionT],
    ) -> AnalysisCacheResolutionT:
        return authority.cache_result


class AnalyzeWithoutCachePersistence(AnalysisCacheResolutionPolicyABC):
    def resolve(
        self,
        authority: AnalysisCacheResolutionABC[AnalysisCacheResolutionT],
    ) -> AnalysisCacheResolutionT:
        return authority.analyze_without_persistence()


class AnalyzeAndStoreMissingCacheResult(AnalysisCacheResolutionPolicyABC):
    def resolve(
        self,
        authority: AnalysisCacheResolutionABC[AnalysisCacheResolutionT],
    ) -> AnalysisCacheResolutionT:
        return authority.analyze_and_store_miss()


class AnalysisCacheStatus(Case):
    """Observable result of consulting the persistent finding cache."""

    is_hit: bool
    is_partial: bool
    is_disabled: bool
    _resolution_policy: AnalysisCacheResolutionPolicyABC
    has_reused_findings: bool
    can_reuse_findings: bool

    @classmethod
    def from_reused_item_count(
        cls,
        reused_item_count: int,
    ) -> type[AnalysisCacheStatus]:
        """Classify an analysis that reused zero or more cache shards."""
        return Partial if reused_item_count else Miss

    @classmethod
    def from_reuse_coverage(
        cls,
        reused_item_count: int,
        requested_item_count: int,
    ) -> type[AnalysisCacheStatus]:
        """Classify cache coverage over a bounded request."""
        if reused_item_count == requested_item_count:
            return Hit
        return cls.from_reused_item_count(reused_item_count)

    @classmethod
    def combine(
        cls,
        statuses: Iterable[type[AnalysisCacheStatus]],
    ) -> type[AnalysisCacheStatus]:
        """Combine independently resolved cache results into one status."""
        statuses = tuple(statuses)
        if statuses and all(status.is_hit for status in statuses):
            return Hit
        if any(status.has_reused_findings for status in statuses):
            return Partial
        if statuses and all(status.is_disabled for status in statuses):
            return Disabled
        return Miss

    @classmethod
    def after_analysis(cls, reused_item_count: int) -> type[AnalysisCacheStatus]:
        """Resolve the final status after missing work has been analysed."""
        return cls

    @classmethod
    def resolve(
        cls,
        authority: AnalysisCacheResolutionABC[AnalysisCacheResolutionT],
    ) -> AnalysisCacheResolutionT:
        """Execute this member's declared cache-resolution policy."""
        return cls._resolution_policy.resolve(authority)

    @classmethod
    def require_summary_payload_present(cls) -> None:
        raise ValueError("A summary cache hit requires its validated payload")

    @classmethod
    def require_summary_payload_absent(cls) -> None:
        return None

    @classmethod
    def cached_execution_plan(
        cls,
        plan: RefactorExecutionPlanReport | None,
    ) -> RefactorExecutionPlanReport | None:
        del plan
        return None

    @classmethod
    def cached_findings(
        cls,
        findings: tuple[RefactorFinding, ...],
    ) -> list[RefactorFinding] | None:
        del findings
        return None


class Disabled(AnalysisCacheStatus):
    value = "disabled"
    is_hit = False
    is_partial = False
    is_disabled = True
    _resolution_policy = AnalyzeWithoutCachePersistence()
    has_reused_findings = False
    can_reuse_findings = False


class Hit(AnalysisCacheStatus):
    value = "hit"
    is_hit = True
    is_partial = False
    is_disabled = False
    _resolution_policy = ReuseCompleteCacheResult()
    has_reused_findings = True
    can_reuse_findings = True

    @classmethod
    def require_summary_payload_present(cls) -> None:
        return None

    @classmethod
    def require_summary_payload_absent(cls) -> None:
        raise ValueError("A summary cache hit requires its validated payload")

    @classmethod
    def cached_execution_plan(
        cls,
        plan: RefactorExecutionPlanReport | None,
    ) -> RefactorExecutionPlanReport | None:
        return plan

    @classmethod
    def cached_findings(
        cls,
        findings: tuple[RefactorFinding, ...],
    ) -> list[RefactorFinding] | None:
        return list(findings)


class Partial(AnalysisCacheStatus):
    value = "partial"
    is_hit = False
    is_partial = True
    is_disabled = False
    _resolution_policy = AnalyzeAndStoreMissingCacheResult()
    has_reused_findings = True
    can_reuse_findings = True


class Miss(AnalysisCacheStatus):
    value = "miss"
    is_hit = False
    is_partial = False
    is_disabled = False
    _resolution_policy = AnalyzeAndStoreMissingCacheResult()
    has_reused_findings = False
    can_reuse_findings = True

    @classmethod
    def after_analysis(cls, reused_item_count: int) -> type[AnalysisCacheStatus]:
        return cls.from_reused_item_count(reused_item_count)


class AnalysisLatestPointerPolicy(StrEnum):
    """Persistence policy for the latest raw-source cache pointer."""

    UPDATE = "update"
    PRESERVE = "preserve"


@dataclass(frozen=True)
class AnalysisCacheLookup:
    """Result of consulting the persistent finding cache."""

    status: type[AnalysisCacheStatus]
    findings: tuple[RefactorFinding, ...]


@dataclass(frozen=True)
class PerModuleDetectorBundleLookup:
    """Aligned detector-bundle results loaded from one module cache container."""

    status: type[AnalysisCacheStatus]
    findings_by_bundle: tuple[tuple[RefactorFinding, ...] | None, ...]


def analysis_cache_lookup(
    status: type[AnalysisCacheStatus],
    findings: tuple[RefactorFinding, ...] = (),
) -> AnalysisCacheLookup:
    """Build the canonical cache lookup record for one status."""

    return AnalysisCacheLookup(status, findings)


def _is_source_location(value: object) -> bool:
    return isinstance(value, SourceLocation)

def findings_from_sequence(
    value: Sequence[object],
) -> tuple[RefactorFinding, ...] | None:
    findings: list[RefactorFinding] = []
    for item in value:
        if not isinstance(item, RefactorFinding):
            return None
        if not isinstance(item.evidence, tuple):
            return None
        if not all(_is_source_location(evidence) for evidence in item.evidence):
            return None
        findings.append(item)
    return tuple(findings)

def findings_from_value(
    value: object,
) -> tuple[RefactorFinding, ...] | None:
    if not isinstance(value, list):
        return None
    return findings_from_sequence(value)

def require_findings(
    value: list[RefactorFinding],
    *,
    cache_surface: str,
) -> tuple[RefactorFinding, ...]:
    findings = findings_from_value(value)
    if findings is None:
        raise TypeError(
            f"{cache_surface} received RefactorFinding payloads with "
            "non-SourceLocation evidence."
        )
    return findings


@dataclass(frozen=True)
class AnalysisFindingSummaryLookup:
    """Result of consulting the count-only analysis summary cache."""

    status: type[AnalysisCacheStatus]
    payload: AnalysisFindingSummaryCachePayload | None = None

    @property
    def summary(self) -> FindingSummary | None:
        """Project counts without discarding the validated cache identity."""
        return None if self.payload is None else self.payload.summary

    def __post_init__(self) -> None:
        if self.payload is None:
            self.status.require_summary_payload_absent()
        else:
            self.status.require_summary_payload_present()


@dataclass(frozen=True)
class AnalysisExecutionPlanCacheIdentity(ReprCacheTokenMixin):
    """Invalidation identity for one authoritative execution plan."""

    analysis_cache_token: str
    root: str
    report_filter_roots: tuple[str, ...]
    projection_schema_version: int = 6
    schema: AnalysisCacheSchema = analysis_cache_schema

    @classmethod
    def from_analysis_identity(
        cls,
        identity: AnalysisCacheIdentity,
        root: Path,
        report_roots: tuple[Path, ...] = (),
    ) -> AnalysisExecutionPlanCacheIdentity:
        return cls(
            analysis_cache_token=identity.cache_token,
            root=str(root.resolve()),
            report_filter_roots=tuple(
                str(report_root.resolve()) for report_root in report_roots
            ),
        )


@dataclass(frozen=True)
class AnalysisExecutionPlanLookup:
    """Result of consulting the execution-plan cache."""

    status: type[AnalysisCacheStatus]
    plan: RefactorExecutionPlanReport | None = None

    def cached_or_build_plan(self, root, identity, owner, cache):
        """Return the cached execution plan on hit or build and store a fresh one."""
        cached = self.status.cached_execution_plan(self.plan)
        if cached is not None:
            return cached
        execution_plan = build_refactor_execution_plan(owner.findings, root)
        cache.store_execution_plan(identity, execution_plan)
        return execution_plan


@dataclass(frozen=True)
class AnalysisFindingSummaryCachePayload:
    """Persisted count-only analysis result with its invalidation identity."""

    identity: AnalysisCacheIdentity
    summary: FindingSummary

    def lookup(
        self,
        requested_identity: AnalysisCacheIdentity,
    ) -> AnalysisFindingSummaryLookup:
        if self.identity != requested_identity:
            return AnalysisFindingSummaryLookup(Miss)
        return AnalysisFindingSummaryLookup(Hit, self)


@dataclass(frozen=True)
class AnalysisExecutionPlanCachePayload:
    """Persisted execution plan with its exact invalidation identity."""

    identity: AnalysisExecutionPlanCacheIdentity
    execution_plan: RefactorExecutionPlanReport

    def lookup(
        self,
        requested_identity: AnalysisExecutionPlanCacheIdentity,
    ) -> AnalysisExecutionPlanLookup:
        if self.identity != requested_identity:
            return AnalysisExecutionPlanLookup(Miss)
        return AnalysisExecutionPlanLookup(
            Hit,
            self.execution_plan,
        )


@dataclass(frozen=True)
class AnalysisCacheRebuildLease:
    """Singleflight lease for one exact analysis-cache rebuild identity."""

    lock_path: Path | None
    owns_rebuild: bool
    lock_fd: int | None = None
    cached_lookup: AnalysisCacheLookup | None = None

    def cached_findings(self) -> list[RefactorFinding] | None:
        if self.cached_lookup is None:
            return None
        return list(self.cached_lookup.findings)

    def __enter__(self) -> AnalysisCacheRebuildLease:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc, traceback
        if self.lock_fd is not None:
            try:
                fcntl.flock(self.lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self.lock_fd)
            except OSError:
                pass


@dataclass(frozen=True)
class SourceFileSignature:
    """Filesystem identity used to invalidate one cached analysis result."""

    path: str
    source_hash: str
    declared_python: tuple[int, int] | None = None
    """The lowest Python the file's project declares; detectors read it (whether
    annotations are lazy), so it is part of what the file means."""

    @classmethod
    def from_path(cls, path: Path) -> SourceFileSignature:
        return cls(
            path=str(lexical_absolute_path(path)),
            source_hash=hashlib.blake2s(
                PythonModuleInputs.current().read_bytes(path),
                digest_size=16,
            ).hexdigest(),
        )

    @classmethod
    def from_path_in_roots(
        cls,
        path: Path,
        roots: tuple[Path | str, ...],
    ) -> SourceFileSignature:
        return cls(
            path=checkout_relative_path(path, roots),
            source_hash=hashlib.blake2s(
                PythonModuleInputs.current().read_bytes(path),
                digest_size=16,
            ).hexdigest(),
        )


@dataclass(frozen=True)
class AnalysisEngineSignature:
    """Implementation identity for finding-cache semantics."""

    source_files: tuple[SourceFileSignature, ...]

    @classmethod
    @ScanCache.cached
    def current(cls) -> AnalysisEngineSignature:
        return cls(
            tuple(
                sorted(
                    (
                        _module_source_signature(module_name)
                        for module_name in cls.module_names()
                    ),
                    key=lambda item: item.path,
                )
            )
        )

    @staticmethod
    def module_names() -> tuple[str, ...]:
        """Orchestration and persistence. Each detector's own code is keyed on its
        signature in the detector registry (`detector_implementation_hash`)."""

        return (
            "nominal_refactor_advisor.analysis",
            "nominal_refactor_advisor.analysis_cache",
        )


@dataclass(frozen=True, kw_only=True)
class CachedSourceFileSignature(FileStat):
    """Content hash cached under a stable filesystem stat identity."""

    source_hash: str
    semantic_hash: str | None = None

    @classmethod
    def from_path(
        cls,
        path: Path,
        path_stat: FileStat,
        source_hash: str,
    ) -> CachedSourceFileSignature:
        return cls(
            path=str(lexical_absolute_path(path)),
            mtime_ns=path_stat.mtime_ns,
            size=path_stat.size,
            source_hash=source_hash,
        )

    def with_semantic_hash(
        self, source: str | None = None,
    ) -> CachedSourceFileSignature:
        """Derive lexical identity from the exact source this record identifies."""
        if source is None:
            source = PythonModuleInputs.current().read_text(Path(self.path))
        if python_source_cache_signature(source) != self.source_hash:
            raise ValueError(f"Source changed during semantic preparation: {self.path}")
        return replace(self, semantic_hash=semantic_python_source_hash(source))

    def matches(self, path: Path, path_stat: FileStat) -> bool:
        return (
            self.path == str(lexical_absolute_path(path))
            and self.mtime_ns == path_stat.mtime_ns
            and self.size == path_stat.size
        )

    def source_file_signature(self) -> SourceFileSignature:
        return SourceFileSignature(path=self.path, source_hash=self.source_hash)

    def record_semantic_hash(self, owner):
        """Publish a worker's derived identity only against its original source."""
        if self.semantic_hash is None:
            raise ValueError('Semantic preparation returned no lexical identity')
        path = Path(self.path)
        current = owner.entries_by_path[self.path]
        if not self.matches(path, PythonModuleInputs.current().file_stat(path)) or replace(current, semantic_hash=self.semantic_hash) != self:
            raise ValueError(f'Source changed before semantic publication: {path}')
        owner.entries_by_path[self.path] = self
        return self.semantic_hash

    def resolved_semantic_hash(self, owner, source):
        """Return the cached semantic hash or compute and record it via cache."""
        if self.semantic_hash is not None:
            return self.semantic_hash
        return owner.record_semantic_hash(self.with_semantic_hash(source))

    def append_if_pending_semantic_hash(self, pending):
        """Append this signature when its semantic hash has not been computed yet."""
        if self.semantic_hash is None:
            pending.append(self)


@dataclass(frozen=True)
class SourceFileSignatureCachePayload:
    """Persisted manifest of source-content signatures for cache identity building."""

    schema: SourceFileSignatureCacheSchema
    entries: tuple[CachedSourceFileSignature, ...]

    def current_entries_by_path(self) -> dict[str, CachedSourceFileSignature] | None:
        """Project current-schema entries into their runtime lookup index."""

        if self.schema != source_file_signature_cache_schema:
            return None
        return {entry.path: entry for entry in self.entries}


def detector_implementation_module_names(
    detector_type: type[IssueDetector],
) -> tuple[str, ...]:
    """The modules whose code decides one detector's findings: the detector's
    implementation closure and the projection families it reads."""

    families = (
        detector_type.implementation_projection_families()
    )
    return declaration_implementation_module_names((detector_type, *families))


_PROCESS_DETECTOR_HASH_CACHE: dict[
    tuple[str, str],
    tuple[str, tuple[str, ...], tuple[tuple[str, int, int], ...]],
] = {}


def _module_source_path(module: object) -> str | None:
    """Return a loaded module's ``__file__`` path when it is a string."""
    if module is None:
        return None
    source_path = getattr(module, "__file__", None)
    return source_path if isinstance(source_path, str) else None


@lru_cache(maxsize=None)
def _resolved_module_path(source_path: str) -> str | None:
    try:
        return str(Path(source_path).resolve())
    except OSError:
        return None


@ScanCache.cached
def _scan_path_stat(path_text: str) -> tuple[int, int] | None:
    try:
        stat_result = os.stat(path_text)
    except OSError:
        return None
    return (stat_result.st_mtime_ns, stat_result.st_size)


def _tracked_module_stats(
    module_names: tuple[str, ...],
) -> tuple[tuple[str, int, int], ...] | None:
    stats: dict[str, tuple[int, int]] = {}
    for module_name in module_names:
        module = sys.modules.get(module_name)
        source_path = _module_source_path(module)
        if source_path is None:
            continue
        resolved = _resolved_module_path(source_path)
        if resolved is None:
            return None
        stat_pair = _scan_path_stat(resolved)
        if stat_pair is None:
            return None
        stats[resolved] = stat_pair
    return tuple(
        (path_text, mtime_ns, size)
        for path_text, (mtime_ns, size) in sorted(stats.items())
    )


def _tracked_module_stats_valid(
    tracked_stats: tuple[tuple[str, int, int], ...],
) -> bool:
    for path_text, mtime_ns, size in tracked_stats:
        stat_pair = _scan_path_stat(path_text)
        if stat_pair is None or stat_pair != (mtime_ns, size):
            return False
    return True


@ScanCache.cached
def _verified_detector_hash_store() -> dict[tuple[str, str], str]:
    """Per-scan store seeded from stat-verified on-disk detector implementation hashes."""
    return {}


@dataclass(frozen=True)
class CachedDetectorRegistrySignatures:
    """Persisted detector implementation hashes invalidated per reached module stat change."""

    python_version: PythonVersion
    tracked_module_stats: tuple[tuple[str, int, int], ...]
    hashes_by_detector: dict[tuple[str, str], str]
    reached_paths_by_detector: dict[tuple[str, str], tuple[str, ...]] = field(
        default_factory=dict
    )

    def __setstate__(self, state: dict[str, object]) -> None:
        state.setdefault("reached_paths_by_detector", {})
        self.__dict__.update(state)

    def _valid_tracked_stats(self) -> dict[str, tuple[int, int]]:
        valid_stats: dict[str, tuple[int, int]] = {}
        for path_text, mtime_ns, size in self.tracked_module_stats:
            stat_pair = _scan_path_stat(path_text)
            if stat_pair is not None and stat_pair == (mtime_ns, size):
                valid_stats[path_text] = stat_pair
        return valid_stats

    def _valid_reached_entries(
        self,
        valid_paths: set[str] | dict[str, tuple[int, int]],
    ) -> dict[tuple[str, str], tuple[str, tuple[str, ...]]]:
        valid_entries: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
        for key, reached_paths in self.reached_paths_by_detector.items():
            digest = self.hashes_by_detector.get(key)
            if digest is None or not reached_paths:
                continue
            if all(path_text in valid_paths for path_text in reached_paths):
                valid_entries[key] = (digest, reached_paths)
        return valid_entries

    @classmethod
    def load_verified(
        cls,
        storage: AnalysisCacheStorage,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> Mapping[tuple[str, str], str] | None:
        payload = storage.load_typed_payload(
            storage.detector_registry_signature_path(), cls
        )
        if payload is None or payload.python_version != PythonVersion.running():
            return None
        valid_paths: set[str] = set()
        all_paths_valid = True
        for path_text, mtime_ns, size in payload.tracked_module_stats:
            stat_pair = _scan_path_stat(path_text)
            if stat_pair is None or stat_pair != (mtime_ns, size):
                all_paths_valid = False
            else:
                valid_paths.add(path_text)
        if all_paths_valid:
            all_present = True
            for detector_type in detector_types:
                key = (detector_type.__module__, detector_type.__qualname__)
                if key not in payload.hashes_by_detector:
                    all_present = False
                    break
                module = sys.modules.get(detector_type.__module__)
                source_path = (
                    None if module is None else module.__dict__.get("__file__")
                )
                if not isinstance(source_path, str):
                    all_present = False
                    break
                resolved = _resolved_module_path(source_path)
                if resolved is None or resolved not in valid_paths:
                    all_present = False
                    break
            if all_present:
                return payload.hashes_by_detector
        # Partial hit: seed any detector whose reached paths are all still valid.
        if payload.reached_paths_by_detector:
            verified_store = _verified_detector_hash_store()
            valid_entries = payload._valid_reached_entries(valid_paths)
            for detector_type in detector_types:
                key = (detector_type.__module__, detector_type.__qualname__)
                entry = valid_entries.get(key)
                if entry is not None:
                    verified_store[key] = entry[0]
        return None

    @classmethod
    def store_for_detectors(
        cls,
        storage: AnalysisCacheStorage,
        detector_types: tuple[type[IssueDetector], ...],
        hashes_by_detector: Mapping[tuple[str, str], str],
    ) -> None:
        merged_hashes: dict[tuple[str, str], str] = {}
        merged_reached_paths: dict[tuple[str, str], tuple[str, ...]] = {}
        stats: dict[str, tuple[int, int]] = {}
        existing = storage.load_typed_payload(
            storage.detector_registry_signature_path(), cls
        )
        if existing is not None and existing.python_version == PythonVersion.running():
            valid_existing_stats = existing._valid_tracked_stats()
            for key, (digest, reached_paths) in existing._valid_reached_entries(
                valid_existing_stats
            ).items():
                merged_hashes[key] = digest
                merged_reached_paths[key] = reached_paths
                for path_text in reached_paths:
                    stats[path_text] = valid_existing_stats[path_text]
        for detector_type in detector_types:
            key = (detector_type.__module__, detector_type.__qualname__)
            new_digest = hashes_by_detector.get(key)
            if new_digest is None:
                continue
            cached = _PROCESS_DETECTOR_HASH_CACHE.get(key)
            if cached is not None:
                reached_modules = cached[1]
            else:
                reached_modules = tuple(
                    sorted(detector_implementation_module_names(detector_type))
                )
            detector_paths: list[str] = []
            seen_paths: set[str] = set()
            valid = True
            for module_name in (detector_type.__module__, *reached_modules):
                module = sys.modules.get(module_name)
                source_path = _module_source_path(module)
                if source_path is None:
                    continue
                resolved = _resolved_module_path(source_path)
                if resolved is None:
                    valid = False
                    break
                stat_pair = _scan_path_stat(resolved)
                if stat_pair is None:
                    valid = False
                    break
                stats[resolved] = stat_pair
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    detector_paths.append(resolved)
            if not valid or not detector_paths:
                continue
            merged_hashes[key] = new_digest
            merged_reached_paths[key] = tuple(sorted(detector_paths))
        if not stats or not merged_hashes:
            return
        tracked = tuple(
            (path_text, mtime_ns, size)
            for path_text, (mtime_ns, size) in sorted(stats.items())
        )
        try:
            storage.store_typed_payload_atomic(
                storage.detector_registry_signature_path(),
                cls(
                    python_version=PythonVersion.running(),
                    tracked_module_stats=tracked,
                    hashes_by_detector=merged_hashes,
                    reached_paths_by_detector=merged_reached_paths,
                ),
            )
        except OSError:
            pass

@ScanCache.cached
def detector_implementation_hash(detector_type: type[IssueDetector]) -> str:
    """Hash every module that decides one detector's findings. A finding is keyed
    on this, so an edit re-keys only the detectors whose code it reaches, not
    every family in the engine."""

    key = (detector_type.__module__, detector_type.__qualname__)
    verified = _verified_detector_hash_store().get(key)
    if verified is not None:
        return verified
    cached = _PROCESS_DETECTOR_HASH_CACHE.get(key)
    if cached is not None and _tracked_module_stats_valid(cached[2]):
        _verified_detector_hash_store()[key] = cached[0]
        return cached[0]
    reached = tuple(sorted(detector_implementation_module_names(detector_type)))
    digest = hashlib.blake2s(digest_size=16)
    for module_name in reached:
        source = ImplementationSource.from_module_name(module_name)
        digest.update(f"{source.module_name}\0{source.source_signature}\n".encode())
    result = digest.hexdigest()
    tracked = _tracked_module_stats(reached)
    if tracked is not None:
        _PROCESS_DETECTOR_HASH_CACHE[key] = (result, reached, tracked)
    _verified_detector_hash_store()[key] = result
    return result


def _module_source_signature(module_name: str) -> SourceFileSignature:
    source = ImplementationSource.from_module_name(module_name)
    return SourceFileSignature(source.module_name, source.source_signature)


def semantic_module_hash(module: ParsedModule) -> str:
    return module.resolved_semantic_hash


@dataclass(frozen=True)
class ModuleSourceSignature(SemanticDescentModuleFamilySignature):
    """Parsed-module identity used for per-module detector-output shards."""

    source_hash: str
    declared_python: tuple[int, int] | None
    """The lowest Python the module's project declares, as on SourceFileSignature."""

    @classmethod
    def from_module(
        cls,
        module: ParsedModule,
        roots: tuple[Path | str, ...] | None = None,
    ) -> ModuleSourceSignature:
        effective_roots = (
            inferred_checkout_roots((module.path,)) if roots is None else roots
        )
        return cls(
            checkout_relative_path(module.path, effective_roots),
            module.module_name,
            semantic_module_hash(module),
            DeclaredInterpreter.of(module.path).lowest,
        )


@dataclass(frozen=True)
class GlobalModuleContextSignature(ReprCacheTokenMixin):
    """Semantic source identity for detector shards that need the whole module graph."""

    source_files: tuple[ModuleSourceSignature, ...]

    @classmethod
    def from_modules(
        cls,
        modules: tuple[ParsedModule, ...],
        roots: tuple[Path | str, ...] | None = None,
    ) -> GlobalModuleContextSignature:
        effective_roots = (
            inferred_checkout_roots(tuple(module.path for module in modules))
            if roots is None
            else roots
        )
        return cls(
            tuple(
                ModuleSourceSignature.from_module(module, effective_roots)
                for module in modules
            )
        )


@dataclass(frozen=True)
class DetectorTypeSignature:
    """Stable identity for one registered detector implementation."""

    registered_key: str
    implementation_import_path: str
    qualname: str
    first_lineno: int
    implementation_source_hash: str


_REGISTERED_KEY_BY_TYPE_CACHE: tuple[int, dict[type[IssueDetector], str]] = (-1, {})


def _registered_key_by_detector_type() -> dict[type[IssueDetector], str]:
    global _REGISTERED_KEY_BY_TYPE_CACHE
    registry = IssueDetector.__registry__
    size = len(registry)
    cached_size, cached_map = _REGISTERED_KEY_BY_TYPE_CACHE
    if cached_size == size:
        return cached_map
    mapping = {
        registered_type: str(registered_key)
        for registered_key, registered_type in registry.items()
    }
    _REGISTERED_KEY_BY_TYPE_CACHE = (size, mapping)
    return mapping


@dataclass(frozen=True)
class DetectorRegistrySignature:
    """Stable identity for the detector family participating in one scan."""

    detector_types: tuple[DetectorTypeSignature, ...]

    @classmethod
    def current(
        cls,
        *,
        detector_types: tuple[type[IssueDetector], ...] | None = None,
        storage: AnalysisCacheStorage | None = None,
    ) -> DetectorRegistrySignature:
        """Resolve omitted/full and explicit rosters before caching their signatures."""
        if detector_types is None:
            detector_types = IssueDetector.registered_detector_types()
        if storage is not None:
            verified = CachedDetectorRegistrySignatures.load_verified(
                storage, detector_types
            )
            if verified is not None:
                _verified_detector_hash_store().update(verified)
                return cls.from_detector_types(detector_types)
            signature = cls.from_detector_types(detector_types)
            hashes_by_detector = {
                (item.implementation_import_path, item.qualname): item.implementation_source_hash
                for item in signature.detector_types
            }
            _verified_detector_hash_store().update(hashes_by_detector)
            CachedDetectorRegistrySignatures.store_for_detectors(
                storage, detector_types, hashes_by_detector
            )
            return signature
        return cls.from_detector_types(detector_types)

    @classmethod
    @ScanCache.cached
    def from_detector_types(
        cls,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> DetectorRegistrySignature:
        registered_key_by_type = _registered_key_by_detector_type()
        return cls(
            tuple(
                cls._detector_type_identity(
                    detector_type,
                    cls._registered_key_for_detector_type(
                        detector_type,
                        registered_key_by_type,
                    ),
                )
                for detector_type in detector_types
            )
        )

    @classmethod
    def _registered_key_for_detector_type(
        cls,
        detector_type: type[IssueDetector],
        registered_key_by_type: dict[type[IssueDetector], str],
    ) -> str:
        registered_key = registered_key_by_type.get(detector_type)
        if registered_key is not None:
            return registered_key
        detector_id = detector_type.effective_detector_id()
        if detector_id is not None:
            return detector_id
        return detector_type.__qualname__

    @classmethod
    def _detector_type_identity(
        cls, detector_type: type[IssueDetector], registered_key: str
    ) -> DetectorTypeSignature:
        class_dict = vars(detector_type)
        first_lineno = 0
        if "__firstlineno__" in class_dict:
            first_lineno = int(class_dict["__firstlineno__"])
        return DetectorTypeSignature(
            registered_key=registered_key,
            implementation_import_path=detector_type.__module__,
            qualname=detector_type.__qualname__,
            first_lineno=first_lineno,
            implementation_source_hash=detector_implementation_hash(detector_type),
        )


@dataclass(frozen=True, kw_only=True)
class AnalysisCacheEntryContext:
    """Shared invalidation context for detector-output cache entries."""

    config: DetectorConfig
    detector_registry: DetectorRegistrySignature
    python_version: PythonVersion
    presentation_roots: tuple[str, ...] = field(
        default=(),
        compare=False,
        repr=False,
    )
    schema: AnalysisCacheSchema = analysis_cache_schema

    def store_summary_and_latest_pointer(self, storage, owner, findings, latest_pointer_policy):
        """Store the finding summary and update the latest pointer for full cache identities."""
        pass


@dataclass(frozen=True, kw_only=True)
class AnalysisOrchestrationContext(AnalysisCacheEntryContext):
    """An entry over a whole run, which orchestration and persistence assemble too."""

    engine: AnalysisEngineSignature = field(
        default_factory=AnalysisEngineSignature.current
    )


@dataclass(frozen=True, kw_only=True)
class AnalysisCacheIdentity(AnalysisOrchestrationContext):
    """Complete invalidation identity for one detector-output cache entry."""

    roots: tuple[str, ...]
    source_files: tuple[SourceFileSignature, ...]
    report_filter_roots: tuple[str, ...] = field(default=(), repr=False)

    @classmethod
    def from_roots(
        cls,
        roots: tuple[Path, ...],
        config: DetectorConfig,
        *,
        source_policy: PythonSourcePathPolicy | None = None,
        source_signature_cache: SourceFileSignatureCache | None = None,
        report_roots: tuple[Path, ...] = (),
        detector_types: tuple[type[IssueDetector], ...] | None = None,
    ) -> AnalysisCacheIdentity:
        source_paths = python_source_paths_for_roots(
            roots,
            source_policy=source_policy,
        )
        return cls.from_source_paths(
            roots,
            source_paths,
            config,
            source_signature_cache=source_signature_cache,
            report_roots=report_roots,
            detector_types=detector_types,
        )

    @classmethod
    def from_source_paths(
        cls,
        roots: tuple[Path, ...],
        source_paths: tuple[Path, ...],
        config: DetectorConfig,
        *,
        source_signature_cache: SourceFileSignatureCache | None = None,
        report_roots: tuple[Path, ...] = (),
        detector_types: tuple[type[IssueDetector], ...] | None = None,
    ) -> AnalysisCacheIdentity:
        """Build an exact cache identity from an already discovered source set."""

        absolute_source_files = (
            source_signature_cache.source_file_signatures(source_paths)
            if source_signature_cache is not None
            else tuple(SourceFileSignature.from_path(path) for path in source_paths)
        )
        declared_python_by_dir: dict[Path, tuple[int, int] | None] = {}
        source_file_list: list[SourceFileSignature] = []
        for source_file in absolute_source_files:
            file_path = Path(source_file.path)
            if file_path.is_absolute():
                parent = file_path.parent
                if parent in declared_python_by_dir:
                    declared_python = declared_python_by_dir[parent]
                else:
                    declared_python = DeclaredInterpreter.of(file_path).lowest
                    declared_python_by_dir[parent] = declared_python
            else:
                declared_python = DeclaredInterpreter.of(file_path).lowest
            source_file_list.append(
                SourceFileSignature(
                    path=checkout_relative_path(source_file.path, roots),
                    source_hash=source_file.source_hash,
                    declared_python=declared_python,
                )
            )
        source_files = tuple(source_file_list)
        return cls(
            config=config,
            detector_registry=DetectorRegistrySignature.current(
                detector_types=detector_types,
                storage=(
                    None
                    if source_signature_cache is None
                    else source_signature_cache.entries_by_path.storage
                ),
            ),
            python_version=PythonVersion.running(),
            roots=semantic_root_labels(roots),
            source_files=source_files,
            report_filter_roots=tuple(
                checkout_relative_path(report_root, roots)
                for report_root in report_roots
            ),
            presentation_roots=presentation_root_texts(roots),
        )

    @classmethod
    def from_modules(
        cls,
        roots: tuple[Path, ...],
        modules: tuple[ParsedModule, ...],
        config: DetectorConfig,
        *,
        report_roots: tuple[Path, ...] = (),
        detector_types: tuple[type[IssueDetector], ...] | None = None,
        storage: AnalysisCacheStorage | None = None,
    ) -> AnalysisCacheIdentity:
        return cls(
            config=config,
            detector_registry=DetectorRegistrySignature.current(
                detector_types=detector_types,
                storage=storage,
            ),
            python_version=PythonVersion.running(),
            roots=semantic_root_labels(roots),
            source_files=tuple(
                SourceFileSignature(
                    path=checkout_relative_path(module.path, roots),
                    source_hash=semantic_module_hash(module),
                    declared_python=DeclaredInterpreter.of(module.path).lowest,
                )
                for module in modules
            ),
            report_filter_roots=tuple(
                checkout_relative_path(report_root, roots)
                for report_root in report_roots
            ),
            presentation_roots=presentation_root_texts(roots),
        )

    @cached_property
    def cache_token(self) -> str:
        payload = repr(self).encode("utf-8")
        if self.report_filter_roots:
            payload += repr(self.report_filter_roots).encode("utf-8")
        return hashlib.blake2s(payload, digest_size=16).hexdigest()

    @cached_property
    def source_context_token(self) -> str:
        """Repository source-set identity independent of scan orchestration."""

        payload = repr((self.roots, self.source_files)).encode("utf-8")
        return hashlib.blake2s(payload, digest_size=16).hexdigest()

    def store_summary_and_latest_pointer(self, storage, owner, findings, latest_pointer_policy):
        owner._store_summary(self, FindingSummary.from_findings(findings), storage)
        if latest_pointer_policy is AnalysisLatestPointerPolicy.UPDATE:
            owner._store_latest(self, findings, storage)


@dataclass(frozen=True, kw_only=True)
class AnalysisCacheFamilyIdentity(AnalysisOrchestrationContext):
    """Stable cache family for source-set comparisons across partial misses."""

    roots: tuple[str, ...]
    source_file_paths: tuple[str, ...]
    report_filter_roots: tuple[str, ...] = field(default=(), repr=False)

    @classmethod
    def from_roots(
        cls,
        roots: tuple[Path, ...],
        config: DetectorConfig,
        *,
        source_policy: PythonSourcePathPolicy | None = None,
        report_roots: tuple[Path, ...] = (),
    ) -> AnalysisCacheFamilyIdentity:
        source_paths = python_source_paths_for_roots(
            roots,
            source_policy=source_policy,
        )
        return cls.from_source_paths(
            roots,
            source_paths,
            config,
            report_roots=report_roots,
        )

    @classmethod
    def from_source_paths(
        cls,
        roots: tuple[Path, ...],
        source_paths: tuple[Path, ...],
        config: DetectorConfig,
        *,
        report_roots: tuple[Path, ...] = (),
    ) -> AnalysisCacheFamilyIdentity:
        """Build the stable cache family from known source file paths."""

        return cls(
            config=config,
            detector_registry=DetectorRegistrySignature.current(),
            python_version=PythonVersion.running(),
            roots=semantic_root_labels(roots),
            source_file_paths=tuple(
                checkout_relative_path(path, roots) for path in source_paths
            ),
            report_filter_roots=tuple(
                checkout_relative_path(report_root, roots)
                for report_root in report_roots
            ),
            presentation_roots=presentation_root_texts(roots),
        )

    @classmethod
    def from_analysis_identity(
        cls, identity: AnalysisCacheIdentity
    ) -> AnalysisCacheFamilyIdentity:
        return cls(
            config=identity.config,
            detector_registry=identity.detector_registry,
            python_version=identity.python_version,
            roots=identity.roots,
            source_file_paths=tuple(
                source_file.path for source_file in identity.source_files
            ),
            report_filter_roots=identity.report_filter_roots,
            presentation_roots=identity.presentation_roots,
        )

    @cached_property
    def cache_token(self) -> str:
        payload = repr(self).encode("utf-8")
        if self.report_filter_roots:
            payload += repr(self.report_filter_roots).encode("utf-8")
        return hashlib.blake2s(payload, digest_size=16).hexdigest()


@dataclass(frozen=True, kw_only=True)
class PerModuleAnalysisCacheFamilyIdentity(ReprCacheTokenMixin):
    """Stable container identity for independently valid local detector bundles."""

    config: DetectorConfig
    python_version: PythonVersion
    source_file: ModuleSourceSignature
    presentation_roots: tuple[str, ...] = field(
        default=(),
        compare=False,
        repr=False,
    )
    schema: AnalysisCacheSchema = analysis_cache_schema

    @classmethod
    def from_module(
        cls,
        module: ParsedModule,
        config: DetectorConfig,
        presentation_roots: tuple[Path | str, ...] = (),
    ) -> PerModuleAnalysisCacheFamilyIdentity:
        effective_roots = (
            presentation_roots
            if presentation_roots
            else inferred_checkout_roots((module.path,))
        )
        return cls(
            config=config,
            python_version=PythonVersion.running(),
            source_file=ModuleSourceSignature.from_module(module, effective_roots),
            presentation_roots=presentation_root_texts(effective_roots),
        )

    @classmethod
    def from_source(
        cls,
        *,
        path: Path,
        module_name: str,
        semantic_hash: str,
        config: DetectorConfig,
        presentation_roots: tuple[Path | str, ...] = (),
    ) -> PerModuleAnalysisCacheFamilyIdentity:
        effective_roots = (
            presentation_roots
            if presentation_roots
            else inferred_checkout_roots((path,))
        )
        return cls(
            config=config,
            python_version=PythonVersion.running(),
            source_file=ModuleSourceSignature(
                path=checkout_relative_path(path, effective_roots),
                parsed_import_name=module_name,
                source_hash=semantic_hash,
                declared_python=DeclaredInterpreter.of(path).lowest,
            ),
            presentation_roots=presentation_root_texts(effective_roots),
        )


@dataclass(frozen=True, kw_only=True)
class ContextualModuleAnalysisCacheIdentity(
    ReprCacheTokenMixin,
    AnalysisCacheEntryContext,
):
    """Invalidation identity for one context-dependent module detector shard."""

    source_file: ModuleSourceSignature
    context_signature: str

    @classmethod
    def from_module_context(
        cls,
        module: ParsedModule,
        config: DetectorConfig,
        detector_type: type[IssueDetector],
        context_signature: str,
        presentation_roots: tuple[Path | str, ...] = (),
    ) -> ContextualModuleAnalysisCacheIdentity:
        effective_roots = (
            presentation_roots
            if presentation_roots
            else inferred_checkout_roots((module.path,))
        )
        return cls(
            config=config,
            detector_registry=DetectorRegistrySignature.from_detector_types(
                (detector_type,)
            ),
            python_version=PythonVersion.running(),
            source_file=ModuleSourceSignature.from_module(module, effective_roots),
            context_signature=context_signature,
            presentation_roots=presentation_root_texts(effective_roots),
        )


@dataclass(frozen=True, kw_only=True)
class GlobalDetectorAnalysisCacheIdentity(
    ReprCacheTokenMixin,
    AnalysisCacheEntryContext,
):
    """Invalidation identity for one global detector keyed by semantic context."""

    context_signature: str

    @classmethod
    def from_global_context(
        cls,
        config: DetectorConfig,
        detector_type: type[IssueDetector],
        context_signature: str,
        presentation_roots: tuple[Path | str, ...] = (),
    ) -> GlobalDetectorAnalysisCacheIdentity:
        return cls(
            config=config,
            detector_registry=DetectorRegistrySignature.from_detector_types(
                (detector_type,)
            ),
            python_version=PythonVersion.running(),
            context_signature=context_signature,
            presentation_roots=presentation_root_texts(presentation_roots),
        )


@dataclass(frozen=True, kw_only=True)
class GlobalDetectorFamilyAnalysisCacheIdentity(
    ReprCacheTokenMixin,
    AnalysisCacheEntryContext,
):
    """Report-independent output identity for one exact global detector family."""

    context_signature: str

    @classmethod
    def from_global_context(
        cls,
        config: DetectorConfig,
        detector_types: tuple[type[IssueDetector], ...],
        context_signature: str,
        presentation_roots: tuple[Path | str, ...] = (),
    ) -> GlobalDetectorFamilyAnalysisCacheIdentity:
        return cls(
            config=config,
            detector_registry=DetectorRegistrySignature.from_detector_types(
                detector_types
            ),
            python_version=PythonVersion.running(),
            context_signature=context_signature,
            presentation_roots=presentation_root_texts(presentation_roots),
        )


AnalysisCacheEntryIdentity: TypeAlias = (
    AnalysisCacheIdentity
    | ContextualModuleAnalysisCacheIdentity
    | GlobalDetectorAnalysisCacheIdentity
    | GlobalDetectorFamilyAnalysisCacheIdentity
)
AnalysisCacheLookupLoader: TypeAlias = Callable[
    [AnalysisCacheIdentity], AnalysisCacheLookup
]
AnalysisLatestFindingLookup: TypeAlias = tuple[
    AnalysisCacheIdentity,
    tuple[RefactorFinding, ...],
]


class FindingCachePayloadValidationMixin:
    """Shared validation for persisted finding-cache payload records."""

    findings: tuple[RefactorFinding, ...]

    @property
    def has_valid_findings(self) -> bool:
        return (
            findings_from_sequence(self.findings) is not None
        )


def _rebase_findings(
    findings: tuple[RefactorFinding, ...],
    source_roots: tuple[str, ...],
    target_roots: tuple[str, ...],
) -> tuple[RefactorFinding, ...]:
    """Validate and relocate every concrete evidence path in cached findings."""

    if source_roots == target_roots:
        # Exact-cache reads and writes are overwhelmingly same-checkout.  Keep
        # the safety boundary, but validate each distinct path once instead of
        # resolving the roots and rebuilding every repeated evidence record.
        for file_path in {
            location.file_path
            for finding in findings
            for location in finding.evidence
            if location.file_path
        }:
            checkout_relative_path(file_path, source_roots)
        return findings

    def rebase_path(file_path: str) -> str:
        if not source_roots or not target_roots:
            raise CacheCheckoutPathError(
                "cached finding has source evidence but no admitted roots"
            )
        return rebase_checkout_path(file_path, source_roots, target_roots)

    return tuple(finding.with_checkout_paths(rebase_path) for finding in findings)


@dataclass(frozen=True)
class AnalysisFindingCacheEntryPayload(FindingCachePayloadValidationMixin):
    """Persisted exact detector-finding cache payload."""

    identity: AnalysisCacheEntryIdentity
    findings: tuple[RefactorFinding, ...]

    @classmethod
    def from_findings(
        cls,
        identity: AnalysisCacheEntryIdentity,
        findings: list[RefactorFinding],
    ) -> AnalysisFindingCacheEntryPayload:
        return cls(
            identity=identity,
            findings=require_findings(
                findings,
                cache_surface=cls.__name__,
            ),
        )

    def lookup(
        self,
        requested_identity: AnalysisCacheEntryIdentity,
    ) -> AnalysisCacheLookup:
        return analysis_cache_lookup(
            Hit,
            _rebase_findings(
                self.findings,
                self.identity.presentation_roots,
                requested_identity.presentation_roots,
            ),
        )


@dataclass(frozen=True)
class AnalysisFindingCacheChunkStreamHeader:
    """Framing metadata for bounded-memo exact finding-cache serialization."""

    identity: AnalysisCacheEntryIdentity
    finding_count: int
    chunk_size: int


@dataclass(frozen=True)
class PerModuleDetectorFindingBundle(FindingCachePayloadValidationMixin):
    """Findings owned by one independently invalidated detector-module bundle."""

    detector_registry: DetectorRegistrySignature
    findings: tuple[RefactorFinding, ...]


@dataclass(frozen=True)
class PerModuleDetectorFindingCachePayload:
    """All current detector bundles for one exact source-module identity."""

    identity: PerModuleAnalysisCacheFamilyIdentity
    bundles: tuple[PerModuleDetectorFindingBundle, ...]

    def lookup(
        self,
        requested_identity: PerModuleAnalysisCacheFamilyIdentity,
        requested_registries: tuple[DetectorRegistrySignature, ...],
    ) -> PerModuleDetectorBundleLookup:
        if self.identity != requested_identity:
            return PerModuleDetectorBundleLookup(
                Miss,
                tuple(None for _registry in requested_registries),
            )
        bundles_by_registry = {
            bundle.detector_registry: bundle for bundle in self.bundles
        }
        aligned_findings: list[tuple[RefactorFinding, ...] | None] = []
        hit_count = 0
        for registry in requested_registries:
            bundle = bundles_by_registry.get(registry)
            if bundle is None or not bundle.has_valid_findings:
                aligned_findings.append(None)
                continue
            hit_count += 1
            aligned_findings.append(
                _rebase_findings(
                    bundle.findings,
                    self.identity.presentation_roots,
                    requested_identity.presentation_roots,
                )
            )
        status = AnalysisCacheStatus.from_reuse_coverage(
            hit_count,
            len(requested_registries),
        )
        return PerModuleDetectorBundleLookup(status, tuple(aligned_findings))


@dataclass(frozen=True)
class AnalysisPartialFindingCachePayload(FindingCachePayloadValidationMixin):
    """Persisted evidence-local partial finding-cache payload."""

    identity: AnalysisCacheIdentity
    previous_identity: AnalysisCacheIdentity
    findings: tuple[RefactorFinding, ...]

    @classmethod
    def from_findings(
        cls,
        identity: AnalysisCacheIdentity,
        previous_identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
    ) -> AnalysisPartialFindingCachePayload:
        return cls(
            identity=identity,
            previous_identity=previous_identity,
            findings=require_findings(
                findings,
                cache_surface=cls.__name__,
            ),
        )

    def lookup(
        self,
        requested_identity: AnalysisCacheIdentity,
    ) -> AnalysisCacheLookup:
        return analysis_cache_lookup(
            Partial,
            _rebase_findings(
                self.findings,
                self.identity.presentation_roots,
                requested_identity.presentation_roots,
            ),
        )


@dataclass(frozen=True)
class AnalysisLatestFindingCachePayload(FindingCachePayloadValidationMixin):
    """Persisted latest-finding cache payload."""

    family_identity: AnalysisCacheFamilyIdentity
    identity: AnalysisCacheIdentity
    findings: tuple[RefactorFinding, ...]

    @classmethod
    def from_findings(
        cls,
        identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
    ) -> AnalysisLatestFindingCachePayload:
        finding_tuple = require_findings(
            findings,
            cache_surface=cls.__name__,
        )
        return cls(
            family_identity=AnalysisCacheFamilyIdentity.from_analysis_identity(
                identity
            ),
            identity=identity,
            findings=finding_tuple,
        )

    def lookup(
        self,
        requested_family_identity: AnalysisCacheFamilyIdentity,
    ) -> AnalysisLatestFindingLookup:
        target_identity = replace(
            self.identity,
            presentation_roots=requested_family_identity.presentation_roots,
        )
        return target_identity, _rebase_findings(
            self.findings,
            self.identity.presentation_roots,
            requested_family_identity.presentation_roots,
        )


AnalysisCacheStoragePayloadT = TypeVar("AnalysisCacheStoragePayloadT")


@dataclass(frozen=True)
class AnalysisCacheStorage:
    """Filesystem storage authority for serialized analysis-cache payloads."""

    storage_root: Path
    finding_chunk_size: int = 64

    def ensure_directory(self) -> None:
        self.storage_root.mkdir(parents=True, exist_ok=True)

    def entry_path(self, identity: AnalysisCacheEntryIdentity) -> Path:
        return self.cache_file_path(f"{identity.cache_token}.pickle")

    def per_module_detector_bundle_path(
        self,
        identity: PerModuleAnalysisCacheFamilyIdentity,
    ) -> Path:
        return self.cache_file_path(
            f"{identity.cache_token}.per-module-detectors.pickle"
        )

    def latest_path(self, family_identity: AnalysisCacheFamilyIdentity) -> Path:
        return self.cache_file_path(f"latest-{family_identity.cache_token}.pickle")

    def summary_path(self, identity: AnalysisCacheIdentity) -> Path:
        return self.cache_file_path(f"{identity.cache_token}.summary.pickle")

    def execution_plan_path(self, identity: AnalysisExecutionPlanCacheIdentity) -> Path:
        return self.cache_file_path(f"{identity.cache_token}.execution-plan.pickle")

    def partial_path(self, identity: AnalysisCacheIdentity) -> Path:
        return self.cache_file_path(f"{identity.cache_token}.partial.pickle")

    def source_signature_cache_path(self, shard: str) -> Path:
        """One stat shortcut file per checkout shard: its entries are keyed by path,
        so a cache home shared by many checkouts keeps each checkout's apart."""

        return self.cache_file_path(f"source-file-signatures-{shard}.pickle")

    def detector_registry_signature_path(self) -> Path:
        package_root = str(Path(__file__).resolve().parent)
        root_digest = hashlib.blake2s(package_root.encode(), digest_size=8).hexdigest()
        return (
            advisor_cache_layout.persistent_cache_home()
            / "detector-implementation-hashes"
            / f"{root_digest}.pickle"
        )

    def rebuild_lock_path(self, identity: AnalysisCacheIdentity) -> Path:
        return self.cache_file_path(f"{identity.cache_token}.lock")

    def cache_file_path(self, file_name: str) -> Path:
        return self.storage_root / file_name

    def load_typed_payload(
        self,
        cache_path: Path,
        payload_type: type[AnalysisCacheStoragePayloadT],
    ) -> AnalysisCacheStoragePayloadT | None:
        """Load one cache record only through its requested nominal type."""

        try:
            with cache_path.open("rb") as handle:
                payload = pickle.load(handle)
        except (
            FileNotFoundError,
            OSError,
            pickle.PickleError,
            EOFError,
            TypeError,
            ValueError,
            AttributeError,
            ImportError,
        ):
            return None
        return payload if isinstance(payload, payload_type) else None

    def load_finding_payload(
        self,
        cache_path: Path,
        identity: AnalysisCacheEntryIdentity,
    ) -> AnalysisFindingCacheEntryPayload | None:
        try:
            with cache_path.open("rb") as handle:
                raw_payload: object = pickle.load(handle)
                if isinstance(raw_payload, AnalysisFindingCacheChunkStreamHeader):
                    payload = self._load_chunked_finding_payload(
                        handle,
                        raw_payload,
                        identity,
                    )
                elif isinstance(raw_payload, AnalysisFindingCacheEntryPayload):
                    payload = raw_payload
                else:
                    return None
        except (
            FileNotFoundError,
            OSError,
            pickle.PickleError,
            EOFError,
            TypeError,
            ValueError,
            AttributeError,
            ImportError,
        ):
            return None
        if payload is None or payload.identity != identity:
            return None
        if not payload.has_valid_findings:
            return None
        return payload

    @staticmethod
    def _load_chunked_finding_payload(
        handle: BinaryIO,
        header: AnalysisFindingCacheChunkStreamHeader,
        identity: AnalysisCacheEntryIdentity,
    ) -> AnalysisFindingCacheEntryPayload | None:
        if header.identity != identity:
            return None
        if header.finding_count < 0 or header.chunk_size < 1:
            return None
        findings: list[RefactorFinding] = []
        remaining = header.finding_count
        while remaining:
            chunk = pickle.load(handle)
            validated_chunk = findings_from_sequence(chunk)
            if (
                validated_chunk is None
                or not validated_chunk
                or len(validated_chunk) > header.chunk_size
                or len(validated_chunk) > remaining
            ):
                return None
            findings.extend(validated_chunk)
            remaining -= len(validated_chunk)
        try:
            pickle.load(handle)
        except EOFError:
            pass
        else:
            return None
        return AnalysisFindingCacheEntryPayload(
            identity=header.identity,
            findings=tuple(findings),
        )

    def load_partial_finding_payload(
        self,
        cache_path: Path,
        identity: AnalysisCacheIdentity,
        previous_identity: AnalysisCacheIdentity,
    ) -> AnalysisPartialFindingCachePayload | None:
        payload = self.load_typed_payload(
            cache_path,
            AnalysisPartialFindingCachePayload,
        )
        if payload is None:
            return None
        if payload.identity != identity:
            return None
        if payload.previous_identity != previous_identity:
            return None
        if not payload.has_valid_findings:
            return None
        return payload

    def load_latest_finding_payload(
        self,
        cache_path: Path,
        family_identity: AnalysisCacheFamilyIdentity,
    ) -> AnalysisLatestFindingCachePayload | None:
        payload = self.load_typed_payload(
            cache_path,
            AnalysisLatestFindingCachePayload,
        )
        if payload is None:
            return None
        if payload.family_identity != family_identity:
            return None
        if not payload.has_valid_findings:
            return None
        return payload

    def load_latest_finding_lookup(
        self,
        cache_path: Path,
        family_identity: AnalysisCacheFamilyIdentity,
    ) -> AnalysisLatestFindingLookup | None:
        payload = self.load_latest_finding_payload(cache_path, family_identity)
        if payload is None:
            return None
        try:
            return payload.lookup(family_identity)
        except CacheCheckoutPathError:
            return None

    def store_typed_payload_atomic(
        self,
        cache_path: Path,
        payload: AnalysisCacheStoragePayloadT,
    ) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        started = monotonic()
        temp_path = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.{started:.9f}.tmp"
        )
        with temp_path.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
        os.replace(temp_path, cache_path)

    def store_finding_payload_atomic(
        self,
        cache_path: Path,
        payload: AnalysisFindingCacheEntryPayload,
    ) -> None:
        if self.finding_chunk_size < 1:
            raise ValueError("finding cache chunk size must be positive")
        self.ensure_directory()
        started = monotonic()
        temp_path = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.{started:.9f}.tmp"
        )
        header = AnalysisFindingCacheChunkStreamHeader(
            identity=payload.identity,
            finding_count=len(payload.findings),
            chunk_size=self.finding_chunk_size,
        )
        with temp_path.open("wb") as handle:
            pickle.dump(header, handle, protocol=pickle.HIGHEST_PROTOCOL)
            for offset in range(0, len(payload.findings), self.finding_chunk_size):
                pickle.dump(
                    payload.findings[offset : offset + self.finding_chunk_size],
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            handle.flush()
        os.replace(temp_path, cache_path)

    def store_finding_chunks_atomic(
        self,
        cache_path: Path,
        identity: AnalysisCacheEntryIdentity,
        finding_count: int,
        chunks: Iterable[tuple[RefactorFinding, ...]],
    ) -> None:
        """Persist a counted finding stream with one bounded memo per chunk."""

        if self.finding_chunk_size < 1:
            raise ValueError("finding cache chunk size must be positive")
        if finding_count < 0:
            raise ValueError("finding cache stream count must be non-negative")
        self.ensure_directory()
        started = monotonic()
        temp_path = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.{started:.9f}.tmp"
        )
        stored_count = 0
        try:
            with temp_path.open("wb") as handle:
                pickle.dump(
                    AnalysisFindingCacheChunkStreamHeader(
                        identity=identity,
                        finding_count=finding_count,
                        chunk_size=self.finding_chunk_size,
                    ),
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                for chunk in chunks:
                    if not chunk or len(chunk) > self.finding_chunk_size:
                        raise ValueError(
                            "finding cache stream emitted an invalid chunk"
                        )
                    stored_count += len(chunk)
                    if stored_count > finding_count:
                        raise ValueError("finding cache stream exceeded its count")
                    pickle.dump(chunk, handle, protocol=pickle.HIGHEST_PROTOCOL)
                if stored_count != finding_count:
                    raise ValueError("finding cache stream did not reach its count")
                handle.flush()
            os.replace(temp_path, cache_path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise

    def store_partial_finding_payload_atomic(
        self,
        cache_path: Path,
        payload: AnalysisPartialFindingCachePayload,
    ) -> None:
        self.store_typed_payload_atomic(cache_path, payload)

    def store_latest_finding_payload_atomic(
        self,
        cache_path: Path,
        payload: AnalysisLatestFindingCachePayload,
    ) -> None:
        self.store_typed_payload_atomic(cache_path, payload)


class CheckoutShardedSourceSignatures(MutableMapping[str, CachedSourceFileSignature]):
    """Path-keyed signatures, loaded and stored per checkout on first touch."""

    def __init__(self, storage: AnalysisCacheStorage | None) -> None:
        self._storage = storage
        self._shards: dict[str, dict[str, CachedSourceFileSignature]] = {}
        self._dirty: set[str] = set()

    @staticmethod
    def shard_key(path_text: str | Path) -> str:
        checkout = CheckoutRelocation.containing(path_text)
        if checkout is None:
            return "unrooted"
        return hashlib.blake2s(
            checkout.root_texts[0].encode("utf-8"), digest_size=8
        ).hexdigest()

    storage = AliasProperty[AnalysisCacheStorage | None]('_storage')

    def _shard(self, path_text: str) -> dict[str, CachedSourceFileSignature]:
        return self._loaded(self.shard_key(path_text))

    def _loaded(self, shard_key: str) -> dict[str, CachedSourceFileSignature]:
        shard = self._shards.get(shard_key)
        if shard is None:
            payload = (
                None
                if self._storage is None
                else self._storage.load_typed_payload(
                    self._storage.source_signature_cache_path(shard_key),
                    SourceFileSignatureCachePayload,
                )
            )
            shard = (None if payload is None else payload.current_entries_by_path()) or {}
            self._shards[shard_key] = shard
        return shard

    def __getitem__(self, path_text: str) -> CachedSourceFileSignature:
        return self._shard(path_text)[path_text]

    def __setitem__(self, path_text: str, entry: CachedSourceFileSignature) -> None:
        shard_key = self.shard_key(path_text)
        self._loaded(shard_key)[path_text] = entry
        self._dirty.add(shard_key)

    def __delitem__(self, path_text: str) -> None:
        shard_key = self.shard_key(path_text)
        del self._loaded(shard_key)[path_text]
        self._dirty.add(shard_key)

    def __iter__(self) -> Iterator[str]:
        return (path for shard in tuple(self._shards.values()) for path in shard)

    def __len__(self) -> int:
        return sum(len(shard) for shard in self._shards.values())

    def store_dirty(self) -> None:
        if self._storage is None:
            return
        for shard_key in tuple(self._dirty):
            payload = SourceFileSignatureCachePayload(
                schema=source_file_signature_cache_schema,
                entries=tuple(
                    sorted(self._shards[shard_key].values(), key=lambda entry: entry.path)
                ),
            )
            try:
                self._storage.store_typed_payload_atomic(
                    self._storage.source_signature_cache_path(shard_key), payload
                )
            except OSError:
                continue
            self._dirty.discard(shard_key)


class SourceFileSignatureCache:
    """Persist source-content hashes behind cheap stat invalidation."""

    def __init__(self, storage: AnalysisCacheStorage | None) -> None:
        self.entries_by_path = CheckoutShardedSourceSignatures(storage)

    def source_file_signatures(
        self,
        paths: tuple[Path, ...],
    ) -> tuple[SourceFileSignature, ...]:
        try:
            return tuple(self.source_file_signature(path) for path in paths)
        finally:
            self.store_if_dirty()

    def source_file_signature(self, path: Path) -> SourceFileSignature:
        path_stat = PythonModuleInputs.current().file_stat(path)
        cache_key = str(lexical_absolute_path(path))
        cached_signature = self.entries_by_path.get(cache_key)
        if cached_signature is not None and cached_signature.matches(path, path_stat):
            return cached_signature.source_file_signature()
        source_hash = hashlib.blake2s(PythonModuleInputs.current().read_bytes(path), digest_size=16).hexdigest()
        updated_signature = CachedSourceFileSignature.from_path(
            path,
            path_stat,
            source_hash,
        )
        self.entries_by_path[cache_key] = updated_signature
        return updated_signature.source_file_signature()

    def semantic_source_hash(
        self,
        path: Path,
        *,
        source: str | None = None,
    ) -> str:
        """Return the comment-insensitive hash behind local detector shards."""
        self.source_file_signature(path)
        signature = self.entries_by_path[str(lexical_absolute_path(path))]
        return signature.resolved_semantic_hash(self, source)

    def pending_semantic_hashes(
        self, paths: Iterable[Path],
    ) -> tuple[CachedSourceFileSignature, ...]:
        """Identify missing lexical identities without sending the cache to workers."""
        pending = []
        for path in paths:
            self.source_file_signature(path)
            signature = self.entries_by_path[str(lexical_absolute_path(path))]
            signature.append_if_pending_semantic_hash(pending)
        return tuple(pending)

    def record_semantic_hash(self, signature: CachedSourceFileSignature) -> str:
        """Publish a worker's derived identity only against its original source."""
        return signature.record_semantic_hash(self)

    def store_if_dirty(self) -> None:
        self.entries_by_path.store_dirty()


def analysis_cache_rebuild_lock_authority_lease(storage: AnalysisCacheStorage, identity: AnalysisCacheIdentity, load_cache: AnalysisCacheLookupLoader, *, poll_interval_seconds: float) -> AnalysisCacheRebuildLease:
    storage.ensure_directory()
    lock_path = storage.rebuild_lock_path(identity)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        while True:
            cached_lookup = load_cache(identity)
            if cached_lookup.status.is_hit:
                os.close(descriptor)
                return AnalysisCacheRebuildLease(
                    lock_path=None,
                    owns_rebuild=False,
                    cached_lookup=cached_lookup,
                )
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sleep(poll_interval_seconds)
                continue
            cached_lookup = load_cache(identity)
            if cached_lookup.status.is_hit:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
                return AnalysisCacheRebuildLease(
                    lock_path=None,
                    owns_rebuild=False,
                    cached_lookup=cached_lookup,
                )
            return AnalysisCacheRebuildLease(
                lock_path=lock_path,
                owns_rebuild=True,
                lock_fd=descriptor,
            )
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class AnalysisFindingCache:
    """Load and store detector findings for unchanged source/config identity."""

    storage_root: Path | None

    def load(self, identity: AnalysisCacheEntryIdentity) -> AnalysisCacheLookup:
        storage = self.storage()
        if storage is None:
            return analysis_cache_lookup(Disabled)
        payload = storage.load_finding_payload(storage.entry_path(identity), identity)
        if payload is None:
            return analysis_cache_lookup(Miss)
        try:
            return payload.lookup(identity)
        except CacheCheckoutPathError:
            return analysis_cache_lookup(Miss)

    def load_per_module_detector_bundles(
        self,
        identity: PerModuleAnalysisCacheFamilyIdentity,
        detector_registries: tuple[DetectorRegistrySignature, ...],
    ) -> PerModuleDetectorBundleLookup:
        """Load independently valid detector bundles from one module container."""

        storage = self.storage()
        if storage is None:
            return PerModuleDetectorBundleLookup(
                Disabled,
                tuple(None for _registry in detector_registries),
            )
        payload = storage.load_typed_payload(
            storage.per_module_detector_bundle_path(identity),
            PerModuleDetectorFindingCachePayload,
        )
        if payload is None:
            return PerModuleDetectorBundleLookup(
                Miss,
                tuple(None for _registry in detector_registries),
            )
        try:
            return payload.lookup(identity, detector_registries)
        except CacheCheckoutPathError:
            return PerModuleDetectorBundleLookup(
                Miss,
                tuple(None for _registry in detector_registries),
            )

    def store_per_module_detector_bundles(
        self,
        identity: PerModuleAnalysisCacheFamilyIdentity,
        bundles: tuple[PerModuleDetectorFindingBundle, ...],
    ) -> None:
        """Atomically publish one source module's current detector bundles."""

        storage = self.storage()
        if storage is None:
            return
        try:
            rebased_bundles = tuple(
                PerModuleDetectorFindingBundle(
                    detector_registry=bundle.detector_registry,
                    findings=_rebase_findings(
                        require_findings(
                            list(bundle.findings),
                            cache_surface=PerModuleDetectorFindingCachePayload.__name__,
                        ),
                        identity.presentation_roots,
                        identity.presentation_roots,
                    ),
                )
                for bundle in bundles
            )
            storage.store_typed_payload_atomic(
                storage.per_module_detector_bundle_path(identity),
                PerModuleDetectorFindingCachePayload(identity, rebased_bundles),
            )
        except (OSError, CacheCheckoutPathError):
            return

    def store_chunks(
        self,
        identity: AnalysisCacheEntryIdentity,
        finding_count: int,
        chunks: Iterable[tuple[RefactorFinding, ...]],
    ) -> None:
        """Consume and persist counted finding chunks with bounded retention."""

        storage = self.storage()
        chunk_iterator = iter(chunks)
        if storage is None:
            for _chunk in chunk_iterator:
                pass
            return

        def validated_chunks() -> Iterator[tuple[RefactorFinding, ...]]:
            for chunk in chunk_iterator:
                for offset in range(0, len(chunk), storage.finding_chunk_size):
                    yield self._validated_rebased_chunk(
                        identity,
                        list(chunk[offset : offset + storage.finding_chunk_size]),
                    )

        try:
            storage.store_finding_chunks_atomic(
                storage.entry_path(identity),
                identity,
                finding_count,
                validated_chunks(),
            )
        except (OSError, CacheCheckoutPathError):
            for _chunk in chunk_iterator:
                pass

    @staticmethod
    def _validated_rebased_chunk(
        identity: AnalysisCacheEntryIdentity,
        findings: list[RefactorFinding],
    ) -> tuple[RefactorFinding, ...]:
        validated_findings = require_findings(
            findings,
            cache_surface=AnalysisFindingCacheEntryPayload.__name__,
        )
        return _rebase_findings(
            validated_findings,
            identity.presentation_roots,
            identity.presentation_roots,
        )

    def store(
        self,
        identity: AnalysisCacheEntryIdentity,
        findings: list[RefactorFinding],
        *,
        latest_pointer_policy: AnalysisLatestPointerPolicy = (
            AnalysisLatestPointerPolicy.UPDATE
        ),
    ) -> None:
        storage = self.storage()
        if storage is None:
            return
        try:
            validated_findings = require_findings(
                findings,
                cache_surface=AnalysisFindingCacheEntryPayload.__name__,
            )
            payload = AnalysisFindingCacheEntryPayload(
                identity=identity,
                findings=_rebase_findings(
                    validated_findings,
                    identity.presentation_roots,
                    identity.presentation_roots,
                ),
            )
            storage.store_finding_payload_atomic(storage.entry_path(identity), payload)
            identity.store_summary_and_latest_pointer(storage, self, findings, latest_pointer_policy)
        except (OSError, CacheCheckoutPathError):
            return

    def load_summary(
        self,
        identity: AnalysisCacheIdentity,
    ) -> AnalysisFindingSummaryLookup:
        storage = self.storage()
        if storage is None:
            return AnalysisFindingSummaryLookup(Disabled)
        payload = storage.load_typed_payload(
            storage.summary_path(identity),
            AnalysisFindingSummaryCachePayload,
        )
        if payload is None:
            return AnalysisFindingSummaryLookup(Miss)
        return payload.lookup(identity)

    def load_execution_plan(
        self,
        identity: AnalysisExecutionPlanCacheIdentity,
    ) -> AnalysisExecutionPlanLookup:
        storage = self.storage()
        if storage is None:
            return AnalysisExecutionPlanLookup(Disabled)
        payload = storage.load_typed_payload(
            storage.execution_plan_path(identity),
            AnalysisExecutionPlanCachePayload,
        )
        if payload is None:
            return AnalysisExecutionPlanLookup(Miss)
        return payload.lookup(identity)

    def store_execution_plan(
        self,
        identity: AnalysisExecutionPlanCacheIdentity,
        execution_plan: RefactorExecutionPlanReport,
    ) -> None:
        storage = self.storage()
        if storage is None:
            return
        payload = AnalysisExecutionPlanCachePayload(identity, execution_plan)
        try:
            storage.store_typed_payload_atomic(
                storage.execution_plan_path(identity),
                payload,
            )
        except OSError:
            return

    def load_partial(
        self,
        identity: AnalysisCacheIdentity,
        previous_identity: AnalysisCacheIdentity,
    ) -> AnalysisCacheLookup:
        storage = self.storage()
        if storage is None:
            return analysis_cache_lookup(Disabled)
        payload = storage.load_partial_finding_payload(
            storage.partial_path(identity),
            identity,
            previous_identity,
        )
        if payload is None:
            return analysis_cache_lookup(Miss)
        try:
            return payload.lookup(identity)
        except CacheCheckoutPathError:
            return analysis_cache_lookup(Miss)

    def store_partial(
        self,
        identity: AnalysisCacheIdentity,
        previous_identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
    ) -> None:
        storage = self.storage()
        if storage is None:
            return
        try:
            payload = AnalysisPartialFindingCachePayload.from_findings(
                identity,
                previous_identity,
                list(
                    _rebase_findings(
                        tuple(findings),
                        identity.presentation_roots,
                        identity.presentation_roots,
                    )
                ),
            )
            storage.store_partial_finding_payload_atomic(
                storage.partial_path(identity),
                payload,
            )
        except (OSError, CacheCheckoutPathError):
            return

    def load_latest(
        self,
        family_identity: AnalysisCacheFamilyIdentity,
    ) -> AnalysisLatestFindingLookup | None:
        storage = self.storage()
        if storage is None:
            return None
        return storage.load_latest_finding_lookup(
            storage.latest_path(family_identity),
            family_identity,
        )

    def _store_latest(
        self,
        identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
        storage: AnalysisCacheStorage,
    ) -> None:
        payload = AnalysisLatestFindingCachePayload.from_findings(identity, findings)
        storage.store_latest_finding_payload_atomic(
            storage.latest_path(payload.family_identity),
            payload,
        )

    def _store_summary(
        self,
        identity: AnalysisCacheIdentity,
        summary: FindingSummary,
        storage: AnalysisCacheStorage,
    ) -> None:
        payload = AnalysisFindingSummaryCachePayload(identity, summary)
        storage.store_typed_payload_atomic(storage.summary_path(identity), payload)

    def rebuild_lease(
        self,
        identity: AnalysisCacheIdentity,
        *,
        poll_interval_seconds: float = 0.05,
    ) -> AnalysisCacheRebuildLease:
        storage = self.storage()
        if storage is None:
            return AnalysisCacheRebuildLease(lock_path=None, owns_rebuild=True)
        return analysis_cache_rebuild_lock_authority_lease(storage, 
            identity,
            self.load,
            poll_interval_seconds=poll_interval_seconds,
        )

    def storage(self) -> AnalysisCacheStorage | None:
        if self.storage_root is None:
            return None
        return AnalysisCacheStorage(self.storage_root)

    def source_signature_cache(self) -> SourceFileSignatureCache | None:
        storage = self.storage()
        if storage is None:
            return None
        return SourceFileSignatureCache(storage)
