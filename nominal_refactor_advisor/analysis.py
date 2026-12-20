"""Programmatic analysis entrypoints shared by CLI and proof tooling."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import ProcessPoolExecutor
import dataclasses
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
import gc
import inspect
import hashlib
import os
import time
from pathlib import Path
import pickle
import selectors
import signal
import sys
import traceback
from time import perf_counter
from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar, cast

from nominal_refactor_advisor.analysis_cache import (
    CachedSourceFileSignature,
    AnalysisCacheFamilyIdentity,
    AnalysisCacheIdentity,
    AnalysisCacheResolutionABC,
    AnalysisCacheStatus,
    Disabled,
    Hit,
    Miss,
    Partial,
    AnalysisFindingCache,
    AnalysisFindingSummaryCachePayload,
    AnalysisLatestPointerPolicy,
    ContextualModuleAnalysisCacheIdentity,
    DetectorRegistrySignature,
    GlobalDetectorAnalysisCacheIdentity,
    GlobalModuleContextSignature,
    PerModuleAnalysisCacheFamilyIdentity,
    PerModuleDetectorBundleLookup,
    PerModuleDetectorFindingBundle,
    SourceFileSignatureCache,
)
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.cache_paths import ParseCacheDirectory
from nominal_refactor_advisor.collection_algebra import DeferredBatchSequence
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.type_checker_session import (
    TypeCheckerTiming,
    TypeCheckerTimingLedger,
)
from nominal_refactor_advisor.worker_plan import (
    DetectorAnalysisWorkerPlan,
    _analysis_process_pool_mp_context,
    _fork_map_batches,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    EncodedFamilyBatchEntry,
    CollectedFamilyDemand,
    CollectedFamilyModuleSubsetDemand,
    CollectedFamilyPresenceDemand,
    CollectedFamilySchemaIdentity,
    ParsedModule,
    PythonModuleRootParser,
    PythonModuleInputs,
    PythonSourceSemanticHash,
    PythonSourcePathPolicy,
    SourceModule,
    collected_family_demand_cache_signature,
    collected_family_items_content_signature,
    collect_family_items,
    flush_family_sqlite_stores,
    parse_python_module_roots,
    parse_python_modules,
    frozen_gc_scope,
    release_process_heap_pages,
    retains_python_ast,
    semantic_python_source_hash,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.cache_checkout import (
    absolute_checkout_path,
    checkout_relative_path,
    lexical_absolute_path,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    build_compact_class_family_index,
    repository_settled_projections,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.ast_tools import ParsedModuleSet, flush_family_sqlite_stores
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryContext,
    CompactFindingStream,
    CompactModuleProjectionDetectorMixin,
    CompactMultiModuleProjectionDetectorMixin,
    CompactProjectionContextBuilder,
    CompactProjectionContextCacheKey,
    CompactProjectionGroupContextCacheKey,
    CompactProjectionGroups,
    ContextualGlobalCacheContract,
    ContextualModuleIssueDetector,
    DetectorCacheGranularity,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    SemanticDescentGraphIssueDetector,
    SourceLocalIssueDetectorMixin,
)
from nominal_refactor_advisor.detectors._surface import default_detectors
from nominal_refactor_advisor.declared_receivers import (
    DeclaredReceiverTyping,
    ModuleReceiverTypingSummaryFamily,
)
from nominal_refactor_advisor.resident_store import (
    ExecutionCancelToken,
    ResidentRepoStore,
    ResidentWeightedValue,
)
from nominal_refactor_advisor.deadline import scan_deadline_checkpoint
from nominal_refactor_advisor.dependency_invalidation import (
    FamilyProjectionSignatureCache,
)
from nominal_refactor_advisor.lean_export import findings_from_lean_export_path
from nominal_refactor_advisor.models import RefactorFinding, RefactorPlan
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.planner import build_refactor_plans
from nominal_refactor_advisor.semantic_descent import (
    CompactSemanticModuleProjection,
    CompactSemanticModuleProjectionFamily,
    SemanticDescentGraph,
    SemanticDescentGraphCache,
    SemanticDescentGraphCacheIdentity,
    build_compact_semantic_descent_graph,
    build_semantic_descent_graph,
)
from nominal_refactor_advisor.source_identity import (
    python_source_cache_signature,
    resolved_source_path_text,
    source_path_text,
)


@dataclass(frozen=True)
class DetectorWorkerContext:
    """Immutable parsed source and configuration shared by detector workers."""

    modules: ParsedModuleSet
    config: DetectorConfig


class _PreparedProjectionSequence(DeferredBatchSequence[object]):
    """In-memory compact projection sequence retaining derived SequenceViews."""

    def __init__(self, items: tuple[object, ...]) -> None:
        super().__init__()
        self._items = items

    @property
    def batch_count(self) -> int:
        return 1

    def _load_batch(self, index: int) -> tuple[object, ...]:
        if index != 0:
            raise IndexError(index)
        return self._items


_module_family_prewarm_modules: tuple[ParsedModule, ...] = ()


def _initialize_module_family_prewarm_worker(
    modules: tuple[ParsedModule, ...],
) -> None:
    ScanCache.initialize_worker()
    global _module_family_prewarm_modules
    _module_family_prewarm_modules = modules


def _collect_missing_module_families(
    task: tuple[int, tuple[type[CollectedFamily], ...]],
) -> tuple[
    int,
    dict[type[CollectedFamily], tuple[tuple[object, ...], str | None, int]],
]:
    module_index, families = task
    module = _module_family_prewarm_modules[module_index]
    collected = {
        family: (
            (b := module.family_batch(family, skip_disk_cache_read=True)).items,
            b.content_signature,
            b.payload_bytes,
        )
        for family in families
    }
    module.release_transient_ast_caches()
    return (module_index, collected)


_PREWARM_TRIM_INTERVAL = 128
_PREWARM_FORK_WAVE_SIZE = 128
_WORKER_TRANSIENT_AST_MODULE_LIMIT = 128
_MID_JOB_GEN1_GC_RSS_DELTA_BYTES = 64 * 1024 * 1024
_MID_JOB_FULL_GC_RSS_DELTA_BYTES = 160 * 1024 * 1024
_MID_JOB_GC_RSS_FLOOR_BYTES = 960 * 1024 * 1024


def _current_process_rss_bytes() -> int | None:
    try:
        statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
        if len(statm) >= 2:
            return int(statm[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return None
    return None



_STDLIB_DATACLASS_SETSTATE = getattr(dataclasses, "_dataclass_setstate", None)
_OPTIMIZED_SETSTATE_MODULES: set[str] = set()
_LAST_OPTIMIZED_SYS_MODULES_COUNT: int = -1


def _slot_setters_for_dataclass(
    cls: type,
) -> tuple[Callable[[object, object], None], ...] | None:
    setters: list[Callable[[object, object], None]] = []
    for field_info in dataclasses.fields(cls):
        descriptor: object = None
        for base in cls.__mro__:
            if field_info.name in base.__dict__:
                descriptor = base.__dict__[field_info.name]
                break
        if descriptor is None or "__set__" not in type(descriptor).__dict__:
            return None
        setters.append(descriptor.__set__)  # type: ignore[attr-defined]
    return tuple(setters)


def _make_fast_slotted_setstate(
    owner: type[object],
    setters: tuple[Callable[[object, object], None], ...],
    fallback: Callable[[object, object], None],
) -> Callable[[object, Sequence[object]], None]:
    """Build a bound slot-setter ``__setstate__`` for one exact slotted dataclass."""
    count = len(setters)
    if count == 1:
        (s0,) = setters

        def _set1(self: object, state: Sequence[object]) -> None:
            if type(self) is not owner:
                fallback(self, state)
                return
            s0(self, state[0])

        return _set1
    if count == 2:
        s0, s1 = setters

        def _set2(self: object, state: Sequence[object]) -> None:
            if type(self) is not owner:
                fallback(self, state)
                return
            s0(self, state[0])
            s1(self, state[1])

        return _set2
    if count == 3:
        s0, s1, s2 = setters

        def _set3(self: object, state: Sequence[object]) -> None:
            if type(self) is not owner:
                fallback(self, state)
                return
            s0(self, state[0])
            s1(self, state[1])
            s2(self, state[2])

        return _set3
    if count == 4:
        s0, s1, s2, s3 = setters

        def _set4(self: object, state: Sequence[object]) -> None:
            if type(self) is not owner:
                fallback(self, state)
                return
            s0(self, state[0])
            s1(self, state[1])
            s2(self, state[2])
            s3(self, state[3])

        return _set4
    if count == 5:
        s0, s1, s2, s3, s4 = setters

        def _set5(self: object, state: Sequence[object]) -> None:
            if type(self) is not owner:
                fallback(self, state)
                return
            s0(self, state[0])
            s1(self, state[1])
            s2(self, state[2])
            s3(self, state[3])
            s4(self, state[4])

        return _set5
    if count == 6:
        s0, s1, s2, s3, s4, s5 = setters

        def _set6(self: object, state: Sequence[object]) -> None:
            if type(self) is not owner:
                fallback(self, state)
                return
            s0(self, state[0])
            s1(self, state[1])
            s2(self, state[2])
            s3(self, state[3])
            s4(self, state[4])
            s5(self, state[5])

        return _set6

    def _set_many(self: object, state: Sequence[object]) -> None:
        if type(self) is not owner:
            fallback(self, state)
            return
        for setter, val in zip(setters, state, strict=True):
            setter(self, val)

    return _set_many


def _ensure_fast_slotted_dataclass_setstates() -> None:
    """Replace stdlib _dataclass_setstate on slotted NRA dataclasses with bound slot setters."""
    global _LAST_OPTIMIZED_SYS_MODULES_COUNT
    fallback = _STDLIB_DATACLASS_SETSTATE
    if fallback is None:
        return
    current_count = len(sys.modules)
    if current_count == _LAST_OPTIMIZED_SYS_MODULES_COUNT:
        return
    _LAST_OPTIMIZED_SYS_MODULES_COUNT = current_count
    for mod_name, module in tuple(sys.modules.items()):
        if mod_name in _OPTIMIZED_SETSTATE_MODULES:
            continue
        if not mod_name.startswith("nominal_refactor_advisor"):
            continue
        _OPTIMIZED_SETSTATE_MODULES.add(mod_name)
        if module is None:
            continue
        for value in tuple(module.__dict__.values()):
            if not inspect.isclass(value):
                continue
            if value.__dict__.get("__setstate__") is not _STDLIB_DATACLASS_SETSTATE:
                continue
            if not dataclasses.is_dataclass(value):
                continue
            slot_setters = _slot_setters_for_dataclass(value)
            if not slot_setters:
                continue
            setattr(value, "__setstate__", _make_fast_slotted_setstate(value, slot_setters, fallback))


class _MidJobGcBudget:
    """Throttle mid-loop GC inside detector loops while preserving peak-RSS bounds."""

    def __init__(self) -> None:
        initial_rss = _current_process_rss_bytes()
        self._last_reclaim_rss = initial_rss
        self._last_full_gc_rss = initial_rss

    def reclaim(self, *, force_full: bool = False) -> None:
        if force_full:
            gc.collect()
            release_process_heap_pages()
            post_rss = _current_process_rss_bytes()
            self._last_reclaim_rss = post_rss
            self._last_full_gc_rss = post_rss
            return
        current_rss = _current_process_rss_bytes()
        if current_rss is not None and current_rss < _MID_JOB_GC_RSS_FLOOR_BYTES:
            self._last_reclaim_rss = current_rss
            return
        if current_rss is not None and (
            self._last_full_gc_rss is None
            or current_rss - self._last_full_gc_rss >= _MID_JOB_FULL_GC_RSS_DELTA_BYTES
        ):
            gc.collect()
            release_process_heap_pages()
            post_rss = _current_process_rss_bytes()
            self._last_reclaim_rss = post_rss
            self._last_full_gc_rss = post_rss
            return
        gc.collect(1)
        release_process_heap_pages()
        self._last_reclaim_rss = current_rss

    def _rss_growth_below(self, limit_bytes: int) -> bool:
        current_rss = _current_process_rss_bytes()
        if current_rss is None or self._last_reclaim_rss is None:
            return False
        return current_rss - self._last_reclaim_rss < limit_bytes

    def reclaim_if_rss_grew(
        self,
        *,
        min_delta_bytes: int = _MID_JOB_GEN1_GC_RSS_DELTA_BYTES,
    ) -> None:
        if self._rss_growth_below(min_delta_bytes):
            return
        self.reclaim()


def _trim_worker_transient_ast_caches(
    modules: Sequence[ParsedModule],
    *,
    min_parsed_modules: int = _WORKER_TRANSIENT_AST_MODULE_LIMIT,
) -> bool:
    """Release materialized AST caches once a worker exceeds its bounded parsed-module budget.

    Avoids both unbounded worker RSS growth and per-detector AST thrashing when consecutive
    detectors in one batch inspect overlapping modules.
    """

    parsed_modules = [
        module
        for module in modules
        if "module" in module.__dict__ or "syntax_index" in module.__dict__
    ]
    if len(parsed_modules) < min_parsed_modules:
        return False
    for module in parsed_modules:
        module.release_transient_ast_caches()
    return True


def _order_detectors_by_family_locality[DetectorItemT](
    items: Sequence[DetectorItemT],
    detector_type_of: Callable[[DetectorItemT], type[IssueDetector]],
) -> list[DetectorItemT]:
    """Order detectors so shared non-universal compact projection families run contiguously.

    Grouping detectors by shared family working sets lets serial runs retire single-detector
    and small-cluster families immediately after their wave, and keeps fork worker batches
    aligned on overlapping family/AST working sets.
    """

    indexed = list(enumerate(items))
    family_user_counts: Counter[type[CollectedFamily]] = Counter()
    non_universal_by_idx: dict[int, tuple[type[CollectedFamily], ...]] = {}
    for orig_idx, item in indexed:
        fams = tuple(
            family
            for family in detector_type_of(item).compact_projection_families()
            if family is not CompactModuleClassProjectionFamily
        )
        non_universal_by_idx[orig_idx] = fams
        for family in fams:
            family_user_counts[family] += 1

    def _locality_key(pair: tuple[int, DetectorItemT]) -> tuple[int, int, tuple[str, ...], int]:
        orig_idx, _ = pair
        fams = non_universal_by_idx[orig_idx]
        if not fams:
            return (2, 0, (), orig_idx)
        max_cluster = max(family_user_counts[f] for f in fams)
        fam_names = tuple(sorted(f.__name__ for f in fams))
        if max_cluster == 1:
            return (0, 1, fam_names, orig_idx)
        return (1, -max_cluster, fam_names, orig_idx)

    return [item for _, item in sorted(indexed, key=_locality_key)]


def _family_retirement_schedule[DetectorItemT](
    items: Sequence[DetectorItemT],
    detector_type_of: Callable[[DetectorItemT], type[IssueDetector]],
    pinned_families: frozenset[type[CollectedFamily]],
) -> tuple[list[DetectorItemT], dict[int, list[type[CollectedFamily]]]]:
    """Order `items` by family locality and map each index to families retired after it."""

    ordered = _order_detectors_by_family_locality(items, detector_type_of)
    last_use_by_family: dict[type[CollectedFamily], int] = {}
    for idx, item in enumerate(ordered):
        for family in detector_type_of(item).compact_projection_families():
            if family not in pinned_families:
                last_use_by_family[family] = idx
    retire_by_index: dict[int, list[type[CollectedFamily]]] = defaultdict(list)
    for family, last_idx in last_use_by_family.items():
        retire_by_index[last_idx].append(family)
    return ordered, retire_by_index


def _is_large_serial_prewarm(
    modules: Sequence[ParsedModule],
    analysis_workers: int,
) -> bool:
    return analysis_workers <= 1 and len(modules) >= 128


def _missing_disk_family_tasks(
    modules: Sequence[ParsedModule],
    families_by_module_index: Sequence[tuple[int, Sequence[type[CollectedFamily]]]],
) -> tuple[list[tuple[int, tuple[type[CollectedFamily], ...]]], set[type[CollectedFamily]]]:
    """Identify `(module_index, missing_families)` absent from both RAM and disk cache
    using key-only SQLite existence checks so warm serial runs avoid RAM preloading."""

    probe_entries: list[
        tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
    ] = []
    probe_meta: list[tuple[int, type[CollectedFamily]]] = []
    uncached_by_index: dict[int, list[type[CollectedFamily]]] = {}
    for index, candidate_families in families_by_module_index:
        module = modules[index]
        cache = module.collected_family_cache
        for family in candidate_families:
            if module.has_family_batch(family):
                continue
            probe_entries.append((cache, family, ""))
            probe_meta.append((index, family))
    if probe_entries:
        existing_indices = CollectedFamilyCacheContext.existing_entries_for_contexts(
            probe_entries
        )
        for entry_idx, (mod_index, family) in enumerate(probe_meta):
            if entry_idx not in existing_indices:
                uncached_by_index.setdefault(mod_index, []).append(family)
    tasks: list[tuple[int, tuple[type[CollectedFamily], ...]]] = []
    distinct_missing: set[type[CollectedFamily]] = set()
    for mod_index in sorted(uncached_by_index):
        missing = tuple(uncached_by_index[mod_index])
        distinct_missing.update(missing)
        tasks.append((mod_index, missing))
    return tasks, distinct_missing


def _prewarm_compact_families(
    modules: Sequence[ParsedModule],
    families: tuple[type[CollectedFamily], ...],
    analysis_workers: int,
) -> None:
    """Collect missing default compact family batches once across `modules`."""

    if not families or not modules:
        return
    if len(families) > 1 and _is_large_serial_prewarm(modules, analysis_workers):
        return
    CollectedFamilyCacheContext.preload_families_batches(modules, families)
    tasks = []
    for index, module in enumerate(modules):
        missing = tuple(
            family for family in families if not module.has_family_batch(family)
        )
        if missing:
            tasks.append((index, missing))
    if not tasks:
        return
    family_count_label = "1 family" if len(families) == 1 else f"{len(families)} families"
    _prewarm_module_family_tasks(modules, tasks, family_count_label, analysis_workers)


def _small_batch_fork_shard_plan(
    *,
    requested_worker_count: int,
    module_count: int,
    total_pairs: int,
    total_source_bytes: int,
    min_pairs: int,
) -> DetectorAnalysisWorkerPlan | None:
    """Return a fork-sharded worker plan for 1–5 large edited modules, or None."""

    if requested_worker_count == 1 or not (1 <= module_count < 6):
        return None
    if total_pairs < min_pairs or total_source_bytes < 32_768:
        return None
    if _analysis_process_pool_mp_context() is None:
        return None
    shard_plan = DetectorAnalysisWorkerPlan(
        requested_worker_count=requested_worker_count,
        work_item_count=total_pairs,
        minimum_auto_work_items=8,
    )
    return shard_plan if shard_plan.uses_process_pool else None


def _prewarm_module_family_tasks(
    modules: Sequence[ParsedModule],
    tasks: list[tuple[int, tuple[type[CollectedFamily], ...]]],
    family_count_label: str,
    analysis_workers: int,
    *,
    release_batches_after_collect: bool = False,
) -> None:
    """Collect per-module missing family batches in one pass so each module parses at most once."""

    if not tasks or not modules:
        return
    use_fork_pool = _analysis_process_pool_mp_context() is not None
    sharded_by_family = False
    worker_plan = DetectorAnalysisWorkerPlan(
        requested_worker_count=analysis_workers,
        work_item_count=len(tasks),
        minimum_auto_work_items=6,
    )
    if not (worker_plan.uses_process_pool and len(tasks) >= 6) and use_fork_pool:
        shard_plan = _small_batch_fork_shard_plan(
            requested_worker_count=analysis_workers,
            module_count=len(tasks),
            total_pairs=sum(len(missing) for _, missing in tasks),
            total_source_bytes=sum(len(modules[idx].source) for idx, _ in tasks),
            min_pairs=8,
        )
        if shard_plan is not None:
            sharded_by_family = True
            worker_plan = shard_plan
            # Pre-build parsed AST + syntax_index once in parent so CoW fork workers
            # share them without re-parsing large edited files per worker.
            for module_index, _ in tasks:
                _ = modules[module_index].syntax_index
            chunks_per_mod = max(shard_plan.effective_worker_count * 2, 4)
            sharded_tasks: list[tuple[int, tuple[type[CollectedFamily], ...]]] = []
            for module_index, missing in sorted(
                tasks, key=lambda item: -len(modules[item[0]].source)
            ):
                chunk_size = max(1, (len(missing) + chunks_per_mod - 1) // chunks_per_mod)
                for start in range(0, len(missing), chunk_size):
                    sharded_tasks.append((module_index, missing[start : start + chunk_size]))
            tasks = sharded_tasks
    if (worker_plan.uses_process_pool and len(tasks) >= 6) or sharded_by_family:
        with suspend_cyclic_gc():
            if not sharded_by_family:
                tasks.sort(key=lambda item: -len(modules[item[0]].source))
            module_tuple = tuple(modules)
            progress_prefix = f"Prewarming compact projections ({family_count_label})"

            def _collect_fork_batch(
                batch: Sequence[tuple[int, tuple[type[CollectedFamily], ...]]],
            ) -> list[
                tuple[
                    int,
                    dict[
                        type[CollectedFamily],
                        tuple[tuple[object, ...], str | None, int],
                    ],
                ]
            ]:
                results: list[
                    tuple[
                        int,
                        dict[
                            type[CollectedFamily],
                            tuple[tuple[object, ...], str | None, int],
                        ],
                    ]
                ] = []
                for module_index, missing in batch:
                    mod = module_tuple[module_index]
                    results.append(
                        (
                            module_index,
                            {
                                family: (
                                    (
                                        b := mod.family_batch(
                                            family, skip_disk_cache_read=True
                                        )
                                    ).items,
                                    b.content_signature,
                                    b.payload_bytes,
                                )
                                for family in missing
                            },
                        )
                    )
                    if not sharded_by_family:
                        mod.release_transient_ast_caches()
                    mod.release_family_batches()
                flush_family_sqlite_stores()
                return results

            resident_enabled = ResidentRepoStore.is_enabled()
            total_waves = (
                len(tasks) + _PREWARM_FORK_WAVE_SIZE - 1
            ) // _PREWARM_FORK_WAVE_SIZE
            for wave_idx, wave_start in enumerate(
                range(0, len(tasks), _PREWARM_FORK_WAVE_SIZE), start=1
            ):
                ExecutionCancelToken.check("prewarm_compact_families")
                wave_tasks = tasks[wave_start : wave_start + _PREWARM_FORK_WAVE_SIZE]
                if use_fork_pool:
                    fork_workers = (
                        min(worker_plan.effective_worker_count, len(wave_tasks))
                        if sharded_by_family
                        else min(
                            worker_plan.effective_worker_count,
                            max(1, len(wave_tasks) // 3)
                            if len(wave_tasks) < 32
                            else max(1, len(wave_tasks) // 16),
                        )
                    )
                    wave_label = (
                        f"{progress_prefix} (wave {wave_idx}/{total_waves})"
                        if total_waves > 1
                        else progress_prefix
                    )
                    collected = _fork_map_batches(
                        wave_tasks,
                        fork_workers,
                        _collect_fork_batch,
                        progress_label=wave_label,
                        item_label=lambda task: Path(module_tuple[task[0]].file_path).name,
                    )
                else:
                    collected = worker_plan.map(
                        _collect_missing_module_families,
                        wave_tasks,
                        initializer=_initialize_module_family_prewarm_worker,
                        initargs=(module_tuple,),
                    )
                ram_batches_to_put: list[tuple[tuple[str, str], ResidentWeightedValue]] = []
                ram_sigs_to_put: list[tuple[str, str]] = []
                for module_index, items_by_family in collected:
                    module = modules[module_index]
                    cache = module.collected_family_cache
                    for family, (items, sig, payload_bytes) in items_by_family.items():
                        module.install_family_batch(
                            family,
                            items,
                            sig,
                            payload_bytes=payload_bytes,
                        )
                        if resident_enabled and sig is not None:
                            cache.collect_resident_batch_entry(
                                family,
                                items,
                                sig,
                                ram_batches_to_put,
                                ram_sigs_to_put,
                                payload_bytes=payload_bytes,
                            )
                    items_by_family.clear()
                del collected
                if ram_batches_to_put:
                    ResidentRepoStore.put_family_batches_many(ram_batches_to_put)
                if ram_sigs_to_put:
                    ResidentRepoStore.put_family_signatures_many(ram_sigs_to_put)
                del ram_batches_to_put, ram_sigs_to_put
                flush_family_sqlite_stores()
                if total_waves > 1 or len(tasks) >= 32:
                    gc.collect()
                    release_process_heap_pages()
        return

    progress_prefix = f"Prewarming compact projections ({family_count_label})"
    total_tasks = len(tasks)
    last_progress = time.monotonic()
    with frozen_gc_scope():
        for chunk_start in range(0, total_tasks, _PREWARM_TRIM_INTERVAL):
            ExecutionCancelToken.check("prewarm_compact_families")
            chunk = tasks[chunk_start : chunk_start + _PREWARM_TRIM_INTERVAL]
            with suspend_cyclic_gc():
                for offset, (module_index, missing) in enumerate(chunk, start=1):
                    ExecutionCancelToken.check("prewarm_compact_families")
                    completed = chunk_start + offset
                    module = modules[module_index]
                    for family in missing:
                        module.family_batch(family, skip_disk_cache_read=True)
                    module.release_transient_ast_caches()
                    if release_batches_after_collect:
                        module.release_family_batches()
                    if total_tasks >= 32:
                        module.release_family_batches()
                    now = time.monotonic()
                    if completed == total_tasks or now - last_progress >= 0.5:
                        last_progress = now
                        StructuralProgress(
                            f"{progress_prefix}: {completed}/{total_tasks} ({Path(module.file_path).name})"
                        ).publish()
            if total_tasks >= 32:
                flush_family_sqlite_stores()
                gc.collect()
                release_process_heap_pages()


def prewarm_compact_families_and_analyze_per_module(
    modules: ParsedModuleSet,
    config: DetectorConfig,
    *,
    per_module_types: tuple[type[IssueDetector], ...],
    families: tuple[type[CollectedFamily], ...],
    analysis_workers: int,
) -> list[RefactorFinding]:
    """Collect missing compact families and run per-module detectors over
    ``modules`` in a single fork fan-out when multiple workers are available."""

    if not modules:
        return []
    module_tuple = tuple(modules)
    total_bytes = sum(len(module.source) for module in module_tuple)
    worker_plan = DetectorAnalysisWorkerPlan(
        requested_worker_count=analysis_workers,
        work_item_count=len(module_tuple),
        minimum_auto_work_items=2,
    )
    if (
        len(module_tuple) >= 2
        and total_bytes >= 60_000
        and worker_plan.uses_process_pool
        and _analysis_process_pool_mp_context() is not None
    ):
        if families:
            CollectedFamilyCacheContext.preload_families_batches(module_tuple, families)
        indices = sorted(
            range(len(module_tuple)),
            key=lambda idx: -len(module_tuple[idx].source),
        )
        fork_workers = min(worker_plan.effective_worker_count, 3, len(indices))
        bins: list[list[int]] = [[] for _ in range(fork_workers)]
        loads = [0] * fork_workers
        for idx in indices:
            lightest = min(range(fork_workers), key=loads.__getitem__)
            bins[lightest].append(idx)
            loads[lightest] += len(module_tuple[idx].source)
        packed_bins = tuple(tuple(bucket) for bucket in bins if bucket)

        def _work_bins(
            bin_slice: tuple[tuple[int, ...], ...],
        ) -> list[
            tuple[
                list[
                    tuple[
                        int,
                        dict[type[CollectedFamily], tuple[tuple[object, ...], str]],
                    ]
                ],
                list[RefactorFinding],
            ]
        ]:
            batch_indices = [idx for bucket in bin_slice for idx in bucket]
            collected_list: list[
                tuple[
                    int,
                    dict[type[CollectedFamily], tuple[tuple[object, ...], str]],
                ]
            ] = []
            batch_modules: list[ParsedModule] = []
            for module_index in batch_indices:
                module = module_tuple[module_index]
                batch_modules.append(module)
                collected: dict[
                    type[CollectedFamily], tuple[tuple[object, ...], str]
                ] = {}
                for family in families:
                    if not module.has_family_batch(family):
                        batch_obj = module.family_batch(
                            family, skip_disk_cache_read=True
                        )
                        collected[family] = (
                            batch_obj.items,
                            batch_obj.content_signature,
                        )
                if collected:
                    collected_list.append((module_index, collected))
            local_findings = (
                analyze_detector_types(
                    ParsedModuleSet.of(tuple(batch_modules)),
                    config,
                    detector_types=per_module_types,
                    analysis_workers=1,
                )
                if per_module_types and batch_modules
                else []
            )
            return [(collected_list, local_findings)]

        with suspend_cyclic_gc():
            results = _fork_map_batches(packed_bins, len(packed_bins), _work_bins)
        all_local: list[RefactorFinding] = []
        for collected_list, local_findings in results:
            for module_index, items_by_family in collected_list:
                module = modules[module_index]
                for family, (items, sig) in items_by_family.items():
                    module.install_family_batch(family, items, sig)
            all_local.extend(local_findings)
        return all_local

    _prewarm_compact_families(modules, families, analysis_workers)
    if not per_module_types:
        return []
    return analyze_detector_types(
        modules,
        config,
        detector_types=per_module_types,
        analysis_workers=1,
    )


@dataclass(frozen=True)
class DetectorAnalysisWorkerState(DetectorWorkerContext):
    """Process-local parsed source and config for detector worker tasks."""

    projections_by_family: Mapping[type[CollectedFamily], Sequence[object]] = field(
        default_factory=dict
    )
    shared_contexts: Mapping[Hashable, object] = field(default_factory=dict)
    skipped_detectors: frozenset[type[IssueDetector]] = frozenset()

    @classmethod
    def prepared(
        cls,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        detector_types: tuple[type[IssueDetector], ...],
        *,
        analysis_workers: int,
        report_scope: AnalysisPathScope | None = None,
    ) -> DetectorAnalysisWorkerState:
        """Pre-collect shared compact families and contexts once before detection."""

        compact_detectors = tuple(
            detector_type
            for detector_type in detector_types
            if issubclass(detector_type, CompactModuleProjectionDetectorMixin)
        )
        if not compact_detectors:
            return cls(modules, config)
        local_modules = (
            ParsedModuleSet.of(
                module
                for module in modules
                if report_scope.includes_report_path(module.path)
            )
            if report_scope is not None and report_scope.has_report_filter
            else None
        )
        all_families = tuple(
            dict.fromkeys(
                family
                for detector_type in compact_detectors
                for family in detector_type.compact_projection_families()
            )
        )
        projections_by_family: dict[type[CollectedFamily], Sequence[object]] = {}
        skipped_detectors: frozenset[type[IssueDetector]] = frozenset()
        active_compact_detectors = compact_detectors
        if local_modules is not None:
            target_projections_by_family: CompactProjectionGroups = {
                family: tuple(
                    projection
                    for module in local_modules
                    for projection in collect_family_items(module, family)
                )
                for family in all_families
            }
            skipped_detectors = frozenset(
                detector_type
                for detector_type in compact_detectors
                if not detector_type.compact_report_context_can_promote(
                    target_projections_by_family, config
                )
            )
            active_compact_detectors = tuple(
                detector_type
                for detector_type in compact_detectors
                if detector_type not in skipped_detectors
            )
            local_only_families = tuple(
                family for family in all_families if family.focused_report_local_only
            )
            if local_only_families:
                with suspend_cyclic_gc():
                    for family in local_only_families:
                        projections_by_family[family] = _PreparedProjectionSequence(
                            tuple(target_projections_by_family[family])
                        )
                empty_local_families = frozenset(
                    family
                    for family in local_only_families
                    if not family.has_focused_report_targets(
                        projections_by_family[family]
                    )
                )
                if empty_local_families:
                    skipped_detectors |= frozenset(
                        detector_type
                        for detector_type in active_compact_detectors
                        if any(
                            family in empty_local_families
                            for family in detector_type.compact_projection_families()
                        )
                    )
                    active_compact_detectors = tuple(
                        detector_type
                        for detector_type in active_compact_detectors
                        if detector_type not in skipped_detectors
                    )
        families = tuple(
            dict.fromkeys(
                family
                for detector_type in active_compact_detectors
                for family in detector_type.compact_projection_families()
            )
        )
        class_projection_fact: type[object] | None = None
        if CompactModuleClassProjectionFamily in families:
            class_users = tuple(
                detector_type
                for detector_type in active_compact_detectors
                if CompactModuleClassProjectionFamily
                in detector_type.compact_projection_families()
            )
            requested_facts = {
                detector_type.compact_class_projection_fact
                for detector_type in class_users
            }
            if len(requested_facts) == 1:
                class_projection_fact = next(iter(requested_facts))
        remaining_families = tuple(
            family for family in families if family not in projections_by_family
        )
        fact_by_family = (
            {}
            if class_projection_fact is None
            else {CompactModuleClassProjectionFamily: class_projection_fact}
        )
        prewarm_families = tuple(
            family for family in remaining_families if family not in fact_by_family
        )
        if prewarm_families:
            _prewarm_compact_families(modules, prewarm_families, analysis_workers)
        with suspend_cyclic_gc():
            for family in remaining_families:
                fact_type = fact_by_family.get(family)
                if fact_type is not None:
                    projections_by_family[family] = _PreparedProjectionSequence(
                        tuple(
                            CompactModuleClassProjectionFamily._required_module_projection(
                                module
                            )
                            if module.has_family_batch(CompactModuleClassProjectionFamily)
                            else module.fact(fact_type).projection  # type: ignore[arg-type,attr-defined]
                            for module in modules
                        )
                    )
                else:
                    projections_by_family[family] = _PreparedProjectionSequence(
                        tuple(
                            projection
                            for module in modules
                            for projection in collect_family_items(module, family)
                        )
                    )
            if (
                CompactModuleClassProjectionFamily in projections_by_family
                and not any(
                    detector_type.builds_single_family_shared_context_for(
                        CompactModuleClassProjectionFamily
                    )
                    for detector_type in active_compact_detectors
                )
            ):
                build_compact_class_family_index(
                    cast(
                        Sequence[CompactModuleClassProjection],
                        projections_by_family[CompactModuleClassProjectionFamily],
                    )
                )
            shared_contexts: dict[Hashable, object] = {}
            single_family_detectors = tuple(
                detector_type
                for detector_type in active_compact_detectors
                if not issubclass(detector_type, CompactMultiModuleProjectionDetectorMixin)
            )
            multi_family_detectors = tuple(
                detector_type
                for detector_type in active_compact_detectors
                if issubclass(detector_type, CompactMultiModuleProjectionDetectorMixin)
            )
            for detector_type in (*single_family_detectors, *multi_family_detectors):
                detector_type.prebuild_in_memory_shared_context(
                    projections_by_family,
                    shared_contexts,
                    config,
                )
        return cls(
            modules=modules,
            config=config,
            projections_by_family=projections_by_family,
            shared_contexts=shared_contexts,
            skipped_detectors=skipped_detectors,
        )

    def detect_with(self, detector_type: type[IssueDetector]) -> list[RefactorFinding]:
        if detector_type in self.skipped_detectors:
            return []
        return detector_type().detect_with_prepared_projections(
            self.modules,
            self.projections_by_family,
            self.shared_contexts,
            self.config,
        )


detector_analysis_worker_state: DetectorAnalysisWorkerState | None = None


def initialize_detector_analysis_worker(
    state: DetectorAnalysisWorkerState,
) -> None:
    """Install parsed source once per process-pool worker."""

    ScanCache.initialize_worker()
    global detector_analysis_worker_state
    detector_analysis_worker_state = state


def detect_with_active_worker_state(
    detector_type: type[IssueDetector],
) -> list[RefactorFinding]:
    """Run one detector inside a process-pool worker."""

    state = detector_analysis_worker_state
    if state is None:
        raise RuntimeError("detector analysis worker state has not been initialized")
    return state.detect_with(detector_type)


def detect_batch_with_active_worker_state(
    detector_types: tuple[type[IssueDetector], ...],
) -> list[list[RefactorFinding]]:
    """Run one worker's slice of detectors in a single IPC round-trip."""

    state = detector_analysis_worker_state
    if state is None:
        raise RuntimeError("detector analysis worker state has not been initialized")
    return [state.detect_with(detector_type) for detector_type in detector_types]


@dataclass(frozen=True)
class PerModuleDetectorShardWorkerState(DetectorWorkerContext):
    """Process-local parsed source for per-module detector shard tasks."""

    def detect_task(
        self,
        task: tuple[int, tuple[type[IssueDetector], ...]],
    ) -> list[RefactorFinding]:
        module_index, detector_types = task
        return analyze_detector_types(
            ParsedModuleSet((self.modules[module_index],)),
            self.config,
            detector_types=detector_types,
            analysis_workers=1,
        )


per_module_detector_shard_worker_state: PerModuleDetectorShardWorkerState | None = None


def initialize_per_module_detector_shard_worker(
    state: PerModuleDetectorShardWorkerState,
) -> None:
    """Install parsed source once per per-module shard worker."""

    ScanCache.initialize_worker()
    global per_module_detector_shard_worker_state
    per_module_detector_shard_worker_state = state


def detect_per_module_shard_with_active_state(
    task: tuple[int, tuple[type[IssueDetector], ...]],
) -> list[RefactorFinding]:
    """Run per-module detector classes for one parsed module in a worker."""

    state = per_module_detector_shard_worker_state
    if state is None:
        raise RuntimeError("per-module shard worker state has not been initialized")
    return state.detect_task(task)


@dataclass(frozen=True)
class DetectorTypeShardRunner:
    """Run detector-type shards through one process-pool authority."""

    worker_state: DetectorAnalysisWorkerState
    detector_types: tuple[type[IssueDetector], ...]
    worker_plan: DetectorAnalysisWorkerPlan

    @classmethod
    def from_modules(
        cls,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        detector_types: tuple[type[IssueDetector], ...],
        *,
        analysis_workers: int,
        minimum_auto_work_items: int = 4,
        report_scope: AnalysisPathScope | None = None,
    ) -> DetectorTypeShardRunner:
        return cls(
            worker_state=DetectorAnalysisWorkerState.prepared(
                modules,
                config,
                detector_types,
                analysis_workers=analysis_workers,
                report_scope=report_scope,
            ),
            detector_types=detector_types,
            worker_plan=DetectorAnalysisWorkerPlan(
                requested_worker_count=analysis_workers,
                work_item_count=len(detector_types),
                minimum_auto_work_items=minimum_auto_work_items,
            ),
        )

    def findings_by_detector(self) -> list[list[RefactorFinding]]:
        if not self.detector_types:
            return []
        if self.worker_plan.uses_process_pool:
            in_process_indices = [
                index
                for index, detector_type in enumerate(self.detector_types)
                if detector_type.prefers_in_process_execution()
            ]
            if not in_process_indices:
                return self._pooled_findings(self.detector_types, self.worker_plan)
            in_process_set = set(in_process_indices)
            pooled_indices = [
                index
                for index in range(len(self.detector_types))
                if index not in in_process_set
            ]
            if not pooled_indices:
                return [
                    self.worker_state.detect_with(detector_type)
                    for detector_type in self.detector_types
                ]
            pooled_types = tuple(self.detector_types[index] for index in pooled_indices)
            in_process_types = tuple(
                self.detector_types[index] for index in in_process_indices
            )
            pool_plan = replace(self.worker_plan, work_item_count=len(pooled_types))
            if pool_plan.uses_process_pool:
                pooled_results, in_process_results = self._concurrent_findings(
                    pooled_types, in_process_types, pool_plan
                )
            else:
                pooled_results = [
                    self.worker_state.detect_with(detector_type)
                    for detector_type in pooled_types
                ]
                in_process_results = [
                    self.worker_state.detect_with(detector_type)
                    for detector_type in in_process_types
                ]
            combined: list[list[RefactorFinding]] = [[] for _ in self.detector_types]
            for index, findings in zip(pooled_indices, pooled_results, strict=True):
                combined[index] = findings
            for index, findings in zip(
                in_process_indices, in_process_results, strict=True
            ):
                combined[index] = findings
            return combined
        return [
            self.worker_state.detect_with(detector_type)
            for detector_type in self.detector_types
        ]

    def _pooled_findings(
        self,
        detector_types: tuple[type[IssueDetector], ...],
        worker_plan: DetectorAnalysisWorkerPlan,
    ) -> list[list[RefactorFinding]]:
        if _analysis_process_pool_mp_context() is not None:
            worker_state = self.worker_state
            effective_workers = worker_plan.effective_worker_count
            if ScanCache.active() is not None and len(detector_types) <= 80:
                # In incremental reproofs (~60 cross detectors after prepared()),
                # each detector runs in milliseconds while each 500 MB fork+exit
                # costs ~0.25s; running in-process beats multi-worker forking.
                return [
                    worker_state.detect_with(detector_type)
                    for detector_type in detector_types
                ]
            return _fork_map_batches(
                detector_types,
                effective_workers,
                lambda batch: [
                    worker_state.detect_with(detector_type) for detector_type in batch
                ],
            )
        with worker_plan.pool(
            initialize_detector_analysis_worker, (self.worker_state,)
        ) as executor:
            return list(
                executor.map(
                    detect_with_active_worker_state,
                    detector_types,
                    chunksize=worker_plan.process_map_chunksize,
                )
            )

    def _concurrent_findings(
        self,
        pooled_types: tuple[type[IssueDetector], ...],
        in_process_types: tuple[type[IssueDetector], ...],
        worker_plan: DetectorAnalysisWorkerPlan,
    ) -> tuple[list[list[RefactorFinding]], list[list[RefactorFinding]]]:
        """Run pooled detectors across worker processes while stateful incremental
        detectors run in the parent process, keeping parent caches warm."""

        worker_count = worker_plan.effective_worker_count
        batches = tuple(
            pooled_types[offset::worker_count] for offset in range(worker_count)
        )

        def run_with(executor: ProcessPoolExecutor) -> tuple[list[list[RefactorFinding]], list[list[RefactorFinding]]]:
            futures = [
                executor.submit(detect_batch_with_active_worker_state, batch)
                for batch in batches
                if batch
            ]
            in_process_results = [
                self.worker_state.detect_with(detector_type)
                for detector_type in in_process_types
            ]
            pooled_results: list[list[RefactorFinding]] = [[] for _ in pooled_types]
            for offset, future in enumerate(futures):
                for batch_index, findings in enumerate(future.result()):
                    pooled_results[offset + batch_index * worker_count] = findings
            return pooled_results, in_process_results

        if _analysis_process_pool_mp_context() is not None:
            return self._fork_concurrent_findings(
                pooled_types, in_process_types, worker_count
            )
        with worker_plan.pool(
            initialize_detector_analysis_worker, (self.worker_state,)
        ) as executor:
            return run_with(executor)

    def _fork_concurrent_findings(
        self,
        pooled_types: tuple[type[IssueDetector], ...],
        in_process_types: tuple[type[IssueDetector], ...],
        worker_count: int,
    ) -> tuple[list[list[RefactorFinding]], list[list[RefactorFinding]]]:
        """Run pooled detectors across zero-copy forked children while stateful
        in-process detectors run concurrently in the parent."""

        w = min(max(1, worker_count), len(pooled_types))
        batches = tuple(pooled_types[offset::w] for offset in range(w))
        worker_state = self.worker_state
        froze_here = gc.isenabled() and gc.get_freeze_count() == 0
        if froze_here:
            gc.freeze()
        children: dict[int, tuple[int, int, bytearray]] = {}
        results_by_offset: list[list[list[RefactorFinding]] | None] = [None] * w
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            for offset in range(w):
                reader, writer = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(reader)
                    for open_fd in children:
                        os.close(open_fd)
                    gc.disable()
                    if ScanCache.active() is None:
                        ScanCache.initialize_worker()
                    try:
                        try:
                            payload = pickle.dumps(
                                (
                                    True,
                                    [
                                        worker_state.detect_with(detector_type)
                                        for detector_type in batches[offset]
                                    ],
                                )
                            )
                        except BaseException:  # noqa: BLE001
                            payload = pickle.dumps((False, traceback.format_exc()))
                        with os.fdopen(writer, "wb") as out:
                            out.write(payload)
                        flush_family_sqlite_stores()
                        sys.stdout.flush()
                        sys.stderr.flush()
                    finally:
                        os._exit(0)
                os.close(writer)
                children[reader] = (offset, pid, bytearray())

            in_process_results = [
                worker_state.detect_with(detector_type)
                for detector_type in in_process_types
            ]

            with selectors.DefaultSelector() as selector:
                for fd in children:
                    selector.register(fd, selectors.EVENT_READ)
                while children:
                    for sel_key, _ in selector.select():
                        fd = sel_key.fd
                        offset, pid, buf = children[fd]
                        chunk = os.read(fd, 1 << 20)
                        if chunk:
                            buf += chunk
                            continue
                        selector.unregister(fd)
                        os.close(fd)
                        del children[fd]
                        _, status = os.waitpid(pid, 0)
                        if not buf:
                            raise RuntimeError(
                                f"forked concurrent analysis worker exited without result (wait status {status})"
                            )
                        ok, value = pickle.loads(bytes(buf))
                        if not ok:
                            raise RuntimeError(
                                f"forked concurrent analysis worker failed:\n{value}"
                            )
                        results_by_offset[offset] = value
        except BaseException:
            for fd, (_offset, pid, _buf) in list(children.items()):
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
            raise
        finally:
            if froze_here:
                gc.unfreeze()

        pooled_results: list[list[RefactorFinding]] = [[] for _ in pooled_types]
        for offset, batch_results in enumerate(results_by_offset):
            assert batch_results is not None
            for batch_index, findings in enumerate(batch_results):
                pooled_results[offset + batch_index * w] = findings
        return pooled_results, in_process_results

    def sorted_findings(self) -> list[RefactorFinding]:
        return sort(
            (
                finding
                for detector_findings in self.findings_by_detector()
                for finding in detector_findings
            )
        )


def default_detector_types_for_analysis() -> tuple[type[IssueDetector], ...]:
    """Return registered detector classes in the default analysis order."""

    return tuple(type(detector) for detector in default_detectors())


@dataclass(frozen=True)
class DetectorTypePartition:
    """Declaration tuple with cache-granularity projections owned by the enum."""

    detector_types: tuple[type[IssueDetector], ...]

    def detector_types_for(
        self,
        granularity: DetectorCacheGranularity,
    ) -> tuple[type[IssueDetector], ...]:
        return granularity.select_detector_types(self.detector_types)

    @property
    def context_dependent_detector_types(self) -> tuple[type[IssueDetector], ...]:
        return tuple(
            detector_type
            for detector_type in self.detector_types
            if detector_type.cache_granularity.retains_repository_context
        )

    @property
    def compact_global_detector_types(self) -> tuple[type[IssueDetector], ...]:
        return tuple(
            detector_type
            for detector_type in self.context_dependent_detector_types
            if issubclass(detector_type, CompactModuleProjectionDetectorMixin)
        )

    @property
    def compact_global_complete(self) -> bool:
        """Whether compact projections serve every context-dependent detector."""
        return not self.ast_retaining_context_detector_types

    @property
    def ast_retaining_context_detector_types(self) -> tuple[type[IssueDetector], ...]:
        compact_detector_types = frozenset(self.compact_global_detector_types)
        return tuple(
            detector_type
            for detector_type in self.context_dependent_detector_types
            if detector_type not in compact_detector_types
        )


@dataclass(frozen=True)
class PerModuleDetectorBundle:
    """One implementation-module validity unit for local detector caching."""

    detector_types: tuple[type[IssueDetector], ...]
    detector_registry: DetectorRegistrySignature
    detector_ids: frozenset[str]

    def finding_bundle(
        self,
        findings: Iterable[RefactorFinding],
    ) -> PerModuleDetectorFindingBundle:
        return PerModuleDetectorFindingBundle(
            detector_registry=self.detector_registry,
            findings=tuple(
                finding
                for finding in findings
                if finding.detector_id in self.detector_ids
            ),
        )


@dataclass(frozen=True)
class PerModuleDetectorBundlePlan:
    """Derive local cache lookups, reruns, and merged storage from one roster."""

    bundles: tuple[PerModuleDetectorBundle, ...]

    @classmethod
    def from_detector_types(
        cls,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> PerModuleDetectorBundlePlan:
        grouped: dict[str, list[type[IssueDetector]]] = {}
        for detector_type in detector_types:
            grouped.setdefault(detector_type.__module__, []).append(detector_type)
        return cls(
            tuple(
                PerModuleDetectorBundle(
                    detector_types=tuple(group),
                    detector_registry=DetectorRegistrySignature.from_detector_types(
                        tuple(group)
                    ),
                    detector_ids=frozenset(
                        detector_id
                        for detector_type in group
                        for detector_id in (detector_type.effective_detector_id(),)
                        if detector_id is not None
                    ),
                )
                for group in grouped.values()
            )
        )

    @property
    def detector_registries(self) -> tuple[DetectorRegistrySignature, ...]:
        return tuple(bundle.detector_registry for bundle in self.bundles)

    def missing_detector_types(
        self,
        cached_findings_by_bundle: tuple[
            tuple[RefactorFinding, ...] | None,
            ...,
        ],
    ) -> tuple[type[IssueDetector], ...]:
        return tuple(
            detector_type
            for bundle, cached_findings in zip(
                self.bundles,
                cached_findings_by_bundle,
                strict=True,
            )
            if cached_findings is None
            for detector_type in bundle.detector_types
        )

    def merged_finding_bundles(
        self,
        cached_findings_by_bundle: tuple[
            tuple[RefactorFinding, ...] | None,
            ...,
        ],
        new_findings: Iterable[RefactorFinding],
    ) -> tuple[PerModuleDetectorFindingBundle, ...]:
        materialized_new_findings = tuple(new_findings)
        return tuple(
            (
                bundle.finding_bundle(materialized_new_findings)
                if cached_findings is None
                else PerModuleDetectorFindingBundle(
                    bundle.detector_registry,
                    cached_findings,
                )
            )
            for bundle, cached_findings in zip(
                self.bundles,
                cached_findings_by_bundle,
                strict=True,
            )
        )

    @staticmethod
    def findings(
        bundles: Iterable[PerModuleDetectorFindingBundle],
    ) -> list[RefactorFinding]:
        return [finding for bundle in bundles for finding in bundle.findings]


@dataclass
class CompactGlobalProjectionAccumulator:
    """Collect persisted module facts without retaining their repository ASTs."""

    detector_types: tuple[type[IssueDetector], ...]
    _projections_by_family: dict[type[CollectedFamily], list[object]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @classmethod
    def from_detector_types(
        cls,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> CompactGlobalProjectionAccumulator:
        return cls(
            tuple(
                detector_type
                for detector_type in detector_types
                if issubclass(
                    detector_type,
                    CompactModuleProjectionDetectorMixin,
                )
            )
        )

    def add_module(self, module: ParsedModule) -> None:
        """Project one module, after which its AST may be safely released."""

        for family in self.projection_families:
            projections = tuple(collect_family_items(module, family))
            self.add_family_projections(family, projections)

    @property
    def detector_types_by_family(
        self,
    ) -> dict[type[CollectedFamily], tuple[type[IssueDetector], ...]]:
        grouped: dict[type[CollectedFamily], list[type[IssueDetector]]] = {}
        for detector_type in self.detector_types:
            compact_detector_type = cast(
                type[CompactModuleProjectionDetectorMixin], detector_type
            )
            for family in compact_detector_type.compact_projection_families():
                grouped.setdefault(family, []).append(detector_type)
        return {family: tuple(types) for family, types in grouped.items()}

    @property
    def projection_families(self) -> tuple[type[CollectedFamily], ...]:
        return tuple(self.detector_types_by_family)

    def add_family_projections(
        self,
        family: type[CollectedFamily],
        projections: Sequence[object],
    ) -> None:
        """Retain validated facts loaded either from source or persistent cache."""

        for projection in projections:
            if self._retains_ast(projection):
                detector_names = ", ".join(
                    detector_type.__name__
                    for detector_type in self.detector_types_by_family[family]
                )
                raise TypeError(
                    f"{family.__name__} compact projection for {detector_names} "
                    "retains an AST"
                )
        self._projections_by_family.setdefault(family, []).extend(projections)

    def findings_by_detector(
        self,
        config: DetectorConfig,
    ) -> dict[type[IssueDetector], list[RefactorFinding]]:
        projections_by_family = {
            family: tuple(self._projections_by_family.get(family, ()))
            for family in self.projection_families
        }
        return _compact_findings_by_detector(
            self.detector_types,
            projections_by_family,
            config,
        )

    @property
    def projection_count(self) -> int:
        """Return unique retained facts across shared projection families."""

        return sum(
            len(projections) for projections in self._projections_by_family.values()
        )

    @classmethod
    def _retains_ast(
        cls,
        value: object,
        seen_ids: set[int] | None = None,
    ) -> bool:
        del cls
        return retains_python_ast(value, seen_ids)


def _compact_findings_by_detector(
    detector_types: tuple[type[IssueDetector], ...],
    projections_by_family: CompactProjectionGroups,
    config: DetectorConfig,
    *,
    shared_contexts: dict[Hashable, object] | None = None,
    finding_consumer: (
        Callable[[type[IssueDetector], Iterable[RefactorFinding]], None] | None
    ) = None,
    stream_consumer: (
        Callable[[type[IssueDetector], CompactFindingStream], None] | None
    ) = None,
    retain_findings: bool = True,
) -> dict[type[IssueDetector], list[RefactorFinding]]:
    """Join one live compact-family group with shared-context reuse."""

    findings: dict[type[IssueDetector], list[RefactorFinding]] = {}

    def accept_findings(
        detector_type: type[IssueDetector],
        detector_findings: Iterable[RefactorFinding],
    ) -> None:
        if finding_consumer is not None:
            finding_consumer(detector_type, detector_findings)
        if retain_findings:
            findings[detector_type] = list(detector_findings)

    active_shared_contexts = {} if shared_contexts is None else shared_contexts
    for detector_type in detector_types:
        scan_deadline_checkpoint(detector_type.scan_stage("compact_detector"))
        detector = cast(CompactModuleProjectionDetectorMixin, detector_type())
        compact_detector_type = cast(
            type[CompactModuleProjectionDetectorMixin], detector_type
        )
        families = compact_detector_type.compact_projection_families()
        context_builder = compact_detector_type.compact_shared_context_builder
        if len(families) != 1:
            if context_builder is not None:
                raise TypeError(
                    f"{detector_type.__name__} cannot use a single-family "
                    "shared context builder for a multi-family compact join"
                )
            grouped_projections = {
                family: projections_by_family.get(family, ()) for family in families
            }
            multi_detector = cast(
                CompactMultiModuleProjectionDetectorMixin,
                detector,
            )
            group_context_builder = type(
                multi_detector
            ).compact_shared_group_context_builder
            group_context: object | None = None
            if group_context_builder is not None:
                group_context_key = CompactProjectionGroupContextCacheKey(
                    group_context_builder
                )
                if group_context_key not in active_shared_contexts:
                    active_shared_contexts[group_context_key] = group_context_builder(
                        grouped_projections,
                    )
                group_context = active_shared_contexts[group_context_key]
            if (stream_consumer is not None or finding_consumer is not None) and not retain_findings:
                finding_stream = multi_detector._stream_findings_from_compact_projection_groups_context(
                    grouped_projections,
                    group_context,
                    config,
                )
                if finding_stream is not None:
                    if stream_consumer is not None:
                        stream_consumer(detector_type, finding_stream)
                    else:
                        accept_findings(detector_type, finding_stream)
                    del finding_stream
                    continue
            detector_findings = (
                multi_detector._findings_from_compact_projection_groups_context(
                    grouped_projections,
                    group_context,
                    config,
                )
            )
            accept_findings(detector_type, detector_findings)
            del detector_findings
            continue
        family = families[0]
        projections = projections_by_family.get(family, ())
        context: object | None = None
        if context_builder is not None:
            context_key = CompactProjectionContextCacheKey(
                family,
                context_builder,
            )
            if context_key not in active_shared_contexts:
                active_shared_contexts[context_key] = context_builder(
                    projections,
                    config,
                )
            context = active_shared_contexts[context_key]
            if context_key == CompactClassRepositoryContext.shared_context_key():
                active_shared_contexts.setdefault(
                    CompactProjectionGroupContextCacheKey(
                        CompactClassFamilyIndex.from_projection_groups
                    ),
                    cast(CompactClassRepositoryContext, context).class_index,
                )
        detector_findings = detector._findings_from_compact_context(
            projections,
            context,
            config,
        )
        accept_findings(detector_type, detector_findings)
        del detector_findings
    return findings


def accumulate_compact_global_projections_for_roots(
    roots: tuple[Path, ...],
    detector_types: tuple[type[IssueDetector], ...],
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    source_policy: PythonSourcePathPolicy | None = None,
) -> CompactGlobalProjectionAccumulator:
    """Stream repository modules into compact facts with bounded AST retention."""

    active_source_policy = source_policy or PythonSourcePathPolicy()
    accumulator = CompactGlobalProjectionAccumulator.from_detector_types(detector_types)
    seen_paths: set[Path] = set()
    for root in roots:
        parser = PythonModuleRootParser.for_root(
            root,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            source_policy=active_source_policy,
        )
        for path in parser.inputs.paths(root, active_source_policy):
            normalized_path = parser.inputs.normalized_path(path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            missing_families = list(accumulator.projection_families)
            family_cache_dir = parser.collected_family_cache_dir
            if family_cache_dir is not None:
                source = parser.inputs.read_text(path)
                if source:
                    module_identity = parser.inputs.identity(path, root)
                    family_cache = CollectedFamilyCacheContext.from_source(
                        path=path,
                        module_name=module_identity.import_name,
                        source=source,
                        family_cache_dir=family_cache_dir,
                    )
                    missing_families = []
                    for family in accumulator.projection_families:
                        projections = family_cache.load_items(family)
                        if projections is None:
                            missing_families.append(family)
                            continue
                        accumulator.add_family_projections(
                            family,
                            cast(tuple[object, ...], projections),
                        )
            if not missing_families:
                continue
            for module in parser.parsed_source_paths((path,)):
                for family in missing_families:
                    accumulator.add_family_projections(
                        family,
                        tuple(collect_family_items(module, family)),
                    )
                del module
    gc.collect()
    return accumulator


@dataclass(frozen=True)
class CompactProjectionCacheSource(CollectedFamilyCacheContext):
    """One source identity from which a compact family can be loaded or repaired."""

    source: str
    module_identity: PythonModulePathIdentity
    cache_dir: Path | None
    use_parse_cache: bool
    source_semantic_hash: PythonSourceSemanticHash | None = None

    def parsed_module(self) -> ParsedModule:
        """Parse this exact source while preserving its derived hash authority."""

        source = SourceModule.from_path_identity(
            self.module_identity, self.source, family_cache_dir=self.family_cache_dir,
        )
        module = source.parse_in(
            ParseCacheDirectory(parse_cache_dir=self.cache_dir, use_parse_cache=self.use_parse_cache),
            source_semantic_hash=self.source_semantic_hash,
        )
        if python_source_cache_signature(module.source) != self.source_signature:
            raise ValueError(
                "Source changed after its projection identity was selected"
            )
        return module


@dataclass(frozen=True)
class CompactProjectionBuildRequest:
    """One independently constructible module shard for an exact cold scan."""

    source: CompactProjectionCacheSource
    missing_families: tuple[type[CollectedFamily], ...]
    config: DetectorConfig
    local_detector_types: tuple[type[IssueDetector], ...] = ()
    family_demands: tuple[tuple[type[CollectedFamily], object], ...] = ()
    family_demand_signatures: tuple[tuple[type[CollectedFamily], str], ...] = ()
    bundle_families: tuple[type[CollectedFamily], ...] = ()
    return_items: bool = False


@dataclass(frozen=True, kw_only=True)
class CompactFamilyProjectionReceipt:
    """Publication identity sufficient to consume a persisted family batch."""

    family: type[CollectedFamily]
    content_signature: str | None = None

    def add_to(
        self,
        manifest: BoundedCompactProjectionManifest,
        source: CompactProjectionCacheSource,
    ) -> None:
        if self.content_signature is not None:
            manifest._record_content_signature(source, self.family, self.content_signature)


@dataclass(frozen=True)
class CompactFamilyProjectionBatch(CompactFamilyProjectionReceipt):
    """A publication receipt enriched with AST-free facts retained in memory."""

    items: tuple[object, ...]

    @property
    def receipt(self) -> CompactFamilyProjectionReceipt:
        return CompactFamilyProjectionReceipt(
            family=self.family, content_signature=self.content_signature,
        )

    def add_to(
        self,
        manifest: BoundedCompactProjectionManifest,
        source: CompactProjectionCacheSource,
    ) -> None:
        super().add_to(manifest, source)
        manifest.runtime_projections[self.family, source.resolved_path_text] = self.items

    def __post_init__(self) -> None:
        if any(
            CompactGlobalProjectionAccumulator._retains_ast(item) for item in self.items
        ):
            raise TypeError(f"{self.family.__name__} projection retains an AST")


@dataclass(frozen=True)
class VerifiedAstFreeProjectionBatch(CompactFamilyProjectionBatch):
    """A projection batch whose items were already proved AST-free by the cache
    authority (`StableCacheDigest.retains_syntax is False` or loaded from an
    `ast_free=True` cache entry), avoiding a duplicate full-tree AST walk."""

    def __post_init__(self) -> None:
        return None


@dataclass(frozen=True)
class CompactProjectionBuildResult:
    """AST-free worker result, retaining facts only for incomplete publication.

    A complete bundle is consumed through its source cache. Otherwise the
    collected batches carry every requested fact back to the parent process.
    """

    path: Path
    projection_batches: tuple[CompactFamilyProjectionReceipt, ...]
    cache_bundle_complete: bool
    local_findings: tuple[RefactorFinding, ...]
    local_analysis_seconds: float
    total_seconds: float


@ScanCache.scope()
def build_compact_projection_shard(
    request: CompactProjectionBuildRequest,
) -> CompactProjectionBuildResult:
    """Parse and project one source path without retaining its AST in the parent."""

    started = perf_counter()
    source = request.source
    projection_batches: list[CompactFamilyProjectionBatch] = []

    def add_runtime_projection(
        family: type[CollectedFamily],
        projections: Sequence[object],
        signature: str | None,
    ) -> None:
        batch_type = (
            VerifiedAstFreeProjectionBatch
            if signature is not None
            else CompactFamilyProjectionBatch
        )
        projection_batches.append(
            batch_type(
                family=family,
                items=tuple(projections),
                content_signature=signature,
            )
        )

    local_findings: tuple[RefactorFinding, ...] = ()
    local_analysis_seconds = 0.0
    fallback_local_detector_types = request.local_detector_types
    ast_families = list(request.missing_families)
    demand_by_family = dict(request.family_demands)
    demand_signature_by_family = dict(request.family_demand_signatures)
    for family in tuple(ast_families):
        demand = demand_by_family.get(family)
        if demand is None:
            continue
        projections = source.load_items(
            family,
            demand_signature_by_family[family],
        )
        if projections is None:
            continue
        add_runtime_projection(
            family,
            tuple(projections),
            source.load_content_signature(
                family,
                demand_signature_by_family[family],
            ),
        )
        ast_families.remove(family)
    source_local_detector_types = tuple(
        detector_type
        for detector_type in request.local_detector_types
        if issubclass(detector_type, SourceLocalIssueDetectorMixin)
    )
    # Keep family extraction on its measured authority for mixed shards. A
    # source-local detector may share the native syntax tree, but it must not
    # implicitly switch every projection family onto the rejected hybrid path.
    source_native_family_shard = (
        bool(ast_families)
        and not request.local_detector_types
        and all(
            family.can_collect_source(demand_by_family.get(family))
            for family in ast_families
        )
    )
    source_native_shard = bool(source_local_detector_types) or (
        source_native_family_shard
    )
    if source_native_shard:
        source_text = source.source
        if (
            source_text
            and python_source_cache_signature(source_text) == source.source_signature
        ):
            source_module = SourceModule(
                path=source.path,
                module_name=source.module_name,
                source=source_text,
                family_cache_dir=source.family_cache_dir,
            )
            syntax_index = NativePythonSyntaxIndex.from_source(source_text)
            if syntax_index.is_complete and source_local_detector_types:
                local_started = perf_counter()
                native_findings: list[RefactorFinding] = []
                fallback_types: list[type[IssueDetector]] = [
                    detector_type
                    for detector_type in request.local_detector_types
                    if detector_type not in source_local_detector_types
                ]
                for detector_type in source_local_detector_types:
                    detector = detector_type()
                    if not isinstance(detector, SourceLocalIssueDetectorMixin):
                        raise TypeError(
                            f"{detector_type.__name__} lost its source-local contract"
                        )
                    detector_findings = detector.detect_source(
                        source_module, syntax_index, request.config
                    )
                    if detector_findings is None:
                        fallback_types.append(detector_type)
                    else:
                        native_findings.extend(detector_findings)
                local_findings = tuple(native_findings)
                fallback_local_detector_types = tuple(fallback_types)
                local_analysis_seconds = perf_counter() - local_started
            if source_native_family_shard:
                for family in tuple(ast_families):
                    demand = demand_by_family.get(family)
                    projections_list = (
                        family.collect_demanded_source(
                            source_module,
                            syntax_index,
                            demand,
                        )
                        if family in demand_by_family
                        else family.collect_source(source_module, syntax_index)
                    )
                    if projections_list is None:
                        continue
                    projections = tuple(projections_list)
                    if family not in demand_by_family:
                        projection_signature = source.store_items(family, projections)
                    else:
                        projection_signature = source.store_items(
                            family,
                            projections,
                            demand_signature_by_family[family],
                        )
                    add_runtime_projection(family, projections, projection_signature)
                    ast_families.remove(family)
    if ast_families or fallback_local_detector_types:
        modules = (source.parsed_module(),)
    else:
        modules = ()
    for module in modules:
        if fallback_local_detector_types:
            local_started = perf_counter()
            local_findings = tuple(
                (
                    *local_findings,
                    *analyze_detector_types(
                        ParsedModuleSet((module,)),
                        request.config,
                        detector_types=fallback_local_detector_types,
                        analysis_workers=1,
                    ),
                )
            )
            local_analysis_seconds += perf_counter() - local_started
        for family in ast_families:
            batch = module.family_batch(
                family,
                demand_by_family.get(family),
                skip_disk_cache_read=True,
            )
            add_runtime_projection(family, batch.items, batch.content_signature)
        del module
    if local_findings:
        local_findings = tuple(sort(local_findings))
    cache_bundle_complete = bool(
        request.bundle_families
        and not request.family_demands
        and not request.return_items
        and (
            (
                len(request.missing_families) == len(request.bundle_families)
                and all(batch.content_signature is not None for batch in projection_batches)
            )
            or source.bundle_is_complete(request.bundle_families)
        )
    )
    if request.return_items:
        returned_batches: tuple[CompactFamilyProjectionReceipt, ...] = tuple(
            projection_batches
        )
    elif cache_bundle_complete:
        returned_batches = tuple(batch.receipt for batch in projection_batches)
    elif source.family_cache_dir is not None:
        returned_batches = tuple(
            batch.receipt if batch.content_signature is not None else batch
            for batch in projection_batches
        )
    else:
        returned_batches = tuple(projection_batches)
    return CompactProjectionBuildResult(
        path=source.path,
        projection_batches=returned_batches,
        cache_bundle_complete=cache_bundle_complete,
        local_findings=local_findings,
        local_analysis_seconds=local_analysis_seconds,
        total_seconds=perf_counter() - started,
    )


@dataclass(frozen=True)
class CompactGroupWorkerState:
    """What a forked group worker inherits: the manifest that loads each family
    from the cache, the config, the family groups to join, and any multi-group
    families/contexts preloaded once in the parent for COW sharing across forks."""

    manifest: BoundedCompactProjectionManifest
    config: DetectorConfig
    groups: tuple[
        tuple[tuple[type[CollectedFamily], ...], tuple[type[IssueDetector], ...]], ...
    ]
    preloaded_families: Mapping[type[CollectedFamily], Sequence[object]] = field(
        default_factory=dict
    )
    preloaded_contexts: Mapping[Hashable, object] = field(default_factory=dict)
    active: ClassVar[CompactGroupWorkerState | None] = None

    @classmethod
    def install(cls, state: CompactGroupWorkerState | None) -> None:
        cls.active = state

    @staticmethod
    def analyze_group(
        index: int,
    ) -> tuple[
        tuple[tuple[type[IssueDetector], list[RefactorFinding]], ...],
        dict[tuple[type[CollectedFamily], str], int],
        TypeCheckerTiming,
    ]:
        """One group's findings, materialized to cross the process boundary,
        the projection counts its families loaded, and its type-checker time:
        the worker's ledger is its own, so the parent records what it spent."""

        state = CompactGroupWorkerState.active
        if state is None:
            raise RuntimeError("compact group worker started without its state")
        families, detector_types = state.groups[index]
        manifest = state.manifest
        projections_by_family: dict[type[CollectedFamily], Sequence[object]] = {
            family: (
                state.preloaded_families[family]
                if family in state.preloaded_families
                else manifest.deferred_projections_for_family(
                    family, derive_content_identity=False
                )
            )
            for family in families
        }
        collected: list[tuple[type[IssueDetector], list[RefactorFinding]]] = []
        with TypeCheckerTimingLedger.scope() as ledger:
            _compact_findings_by_detector(
                tuple(detector_types),
                projections_by_family,
                state.config,
                shared_contexts=dict(state.preloaded_contexts),
                finding_consumer=lambda detector_type, detector_findings: (
                    collected.append((detector_type, list(detector_findings)))
                ),
                retain_findings=False,
            )
        return (
            tuple(collected),
            dict(manifest._materialized_source_counts),
            ledger.timing,
        )


@dataclass
class BoundedCompactProjectionManifest:
    """Load compact families only for the repository join currently running."""

    detector_types: tuple[type[IssueDetector], ...]
    required_families: tuple[type[CollectedFamily], ...] = ()
    sources: list[CompactProjectionCacheSource] = field(default_factory=list)
    runtime_projections: dict[tuple[type[CollectedFamily], str], tuple[object, ...]] = (
        field(default_factory=dict)
    )
    family_demands: dict[type[CollectedFamily], CollectedFamilyDemand] = field(
        default_factory=dict
    )
    report_scope: AnalysisPathScope | None = None
    _materialized_source_counts: dict[tuple[type[CollectedFamily], str], int] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _projection_signatures_by_family: dict[type[CollectedFamily], str] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _missing_fast_projection_signatures: set[type[CollectedFamily]] = field(
        default_factory=set,
        init=False,
        repr=False,
    )
    _preloaded_families: dict[
        type[CollectedFamily], DeferredCompactProjectionFamily
    ] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _preloaded_class_index: CompactClassFamilyIndex | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _source_projection_signatures: dict[tuple[type[CollectedFamily], str], str] = field(
        default_factory=dict, init=False, repr=False
    )
    _demand_signatures_by_family: dict[type[CollectedFamily], str] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    _projection_family_selection: tuple[
        tuple[type[IssueDetector], ...], tuple[type[CollectedFamily], ...]
    ] = field(default=((), ()), init=False, repr=False)
    _selected_projection_families: tuple[type[CollectedFamily], ...] = field(
        default=(), init=False, repr=False
    )

    def deferred_projections_for_family(
        self,
        family: type[CollectedFamily],
        *,
        derive_content_identity: bool,
    ) -> DeferredCompactProjectionFamily:
        sequence = DeferredCompactProjectionFamily(
            self, family, derive_content_identity
        )
        if derive_content_identity and self.fast_projection_signature(family) is None:
            # Missing content evidence requires all original batches, just as
            # eager loading did. A partial iterator cannot authenticate a global key.
            for _ in sequence:
                pass
            self._projection_signatures_by_family[family] = (
                self._combined_projection_signature(
                    family,
                    tuple(
                        self._source_projection_signatures[
                            family, source.resolved_path_text
                        ]
                        for source in sequence.sources
                    ),
                )
            )
        return sequence

    def _context_excluded(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
    ) -> bool:
        demand = self.family_demands.get(family)
        return (
            demand is not None
            and self._is_context_demand_source(source)
            and (
                not family.report_demand_includes_context(demand)
                or not demand.includes_context_module(source.module_name)
            )
        )

    def _source_family_items(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
        *,
        derive_content_identity: bool,
    ) -> tuple[object, ...]:
        source_key = family, source.resolved_path_text
        if self._context_excluded(source, family):
            if derive_content_identity:
                empty_sig = collected_family_items_content_signature(())
                if self._source_projection_signatures.get(source_key) != empty_sig:
                    self._projection_signatures_by_family.pop(family, None)
                    self._missing_fast_projection_signatures.discard(family)
                self._source_projection_signatures[source_key] = empty_sig
            self._materialized_source_counts[source_key] = 0
            return ()
        demand = self.family_demands.get(family)
        is_context_demand = demand is not None and self._is_context_demand_source(source)
        uses_base_entries = demand is None or demand.uses_base_cache_entries
        source_projections = self.runtime_projections.get(source_key)
        demanded_cache_hit = False
        if source_projections is None and is_context_demand and not uses_base_entries:
            source_projections = source.load_items(
                family, self._demand_signature(family)
            )
            demanded_cache_hit = source_projections is not None
        if source_projections is None:
            source_projections = source.load_items(family)
        if source_projections is None:
            source_projections = self._repair_source_family(source, family)
        if is_context_demand and not demanded_cache_hit and not uses_base_entries:
            source_projections = family.project_cached_demand(
                tuple(source_projections), demand
            )
        if derive_content_identity:
            source_signature = self._source_projection_signatures.get(source_key)
            if source_signature is None:
                source_signature = self._indexed_content_signature(source, family)
            if source_signature is None:
                source_signature = source.items_content_signature(
                    tuple(source_projections)
                )
            self._record_content_signature(source, family, source_signature)
        items = tuple(source_projections)
        self._materialized_source_counts[source_key] = len(items)
        return items

    def add_source(self, source: CompactProjectionCacheSource) -> None:
        self.sources.append(source)
        self._projection_signatures_by_family.clear()
        self._missing_fast_projection_signatures.clear()
        self._preloaded_families.clear()
        self._preloaded_class_index = None

    def _is_context_demand_source(
        self,
        source: CompactProjectionCacheSource,
    ) -> bool:
        return bool(
            self.report_scope is not None
            and self.report_scope.has_report_filter
            and not self.report_scope.includes_report_file_path(
                source_path_text(source.path)
            )
        )

    def _demand_signature(self, family: type[CollectedFamily]) -> str:
        signature = self._demand_signatures_by_family.get(family)
        if signature is None:
            signature = collected_family_demand_cache_signature(
                self.family_demands[family]
            )
            self._demand_signatures_by_family[family] = signature
        return signature

    @property
    def projection_families(self) -> tuple[type[CollectedFamily], ...]:
        detectors, required = self._projection_family_selection
        if detectors is self.detector_types and required is self.required_families:
            return self._selected_projection_families
        families: list[type[CollectedFamily]] = []
        seen: set[type[CollectedFamily]] = set()
        for family in self.required_families:
            if family in seen:
                continue
            seen.add(family)
            families.append(family)
        for detector_type in self.detector_types:
            compact_type = cast(
                type[CompactModuleProjectionDetectorMixin], detector_type
            )
            for family in compact_type.compact_projection_families():
                if family in seen:
                    continue
                seen.add(family)
                families.append(family)
        self._projection_family_selection = self.detector_types, self.required_families
        self._selected_projection_families = tuple(families)
        return self._selected_projection_families

    def _content_signature_demand(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
    ) -> str | None:
        demand = self.family_demands.get(family)
        if (
            demand is None
            or demand.uses_base_cache_entries
            or not self._is_context_demand_source(source)
        ):
            return None
        return self._demand_signature(family)

    def _indexed_content_signature(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
    ) -> str | None:
        return source.load_content_signature(
            family,
            self._content_signature_demand(source, family) or "",
        )

    def _record_content_signature(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
        signature: str,
        *,
        persist: bool = True,
    ) -> None:
        key = family, source.resolved_path_text
        if self._source_projection_signatures.get(key) != signature:
            self._projection_signatures_by_family.pop(family, None)
            self._missing_fast_projection_signatures.discard(family)
        self._source_projection_signatures[key] = signature
        if persist:
            source.record_content_signature(
                family,
                signature,
                self._content_signature_demand(source, family) or "",
            )

    def store_content_signature_indexes(self) -> None:
        flush_family_sqlite_stores()

    def cache_entry_exists(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
    ) -> bool:
        return source.entry_exists(
            family,
            self._content_signature_demand(source, family) or "",
        )

    def cache_missing_families(
        self,
        source: CompactProjectionCacheSource,
    ) -> tuple[type[CollectedFamily], ...]:
        return source.missing_families_for_bundle(
            self.projection_families,
            tuple(
                (family, demand_signature)
                for family in self.projection_families
                if (demand_signature := self._content_signature_demand(source, family))
                is not None
            ),
        )

    def cache_bundle_is_complete(
        self,
        source: CompactProjectionCacheSource,
    ) -> bool:
        return source.bundle_is_complete(
            self.projection_families,
            tuple(
                (family, demand_signature)
                for family in self.projection_families
                if (demand_signature := self._content_signature_demand(source, family))
                is not None
            ),
        )

    @suspend_cyclic_gc()
    def _projections_for_family(
        self,
        family: type[CollectedFamily],
        *,
        derive_content_identity: bool,
    ) -> tuple[object, ...]:
        return tuple(
            self.deferred_projections_for_family(
                family,
                derive_content_identity=derive_content_identity,
            )
        )

    def projections_for_family(
        self,
        family: type[CollectedFamily],
    ) -> tuple[object, ...]:
        """Materialize one family without deriving an unconsumed cache identity."""

        return self._projections_for_family(
            family,
            derive_content_identity=False,
        )

    def projection_signature(self, family: type[CollectedFamily]) -> str:
        return self._projection_signatures_by_family[family]

    @staticmethod
    def _combined_projection_signature(
        family: type[CollectedFamily],
        source_signatures: tuple[str, ...],
    ) -> str:
        return hashlib.blake2s(
            repr(
                (
                    family.__module__,
                    family.__qualname__,
                    source_signatures,
                )
            ).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    def preload_fast_projection_signatures(
        self,
        families: Sequence[type[CollectedFamily]],
    ) -> None:
        """Batch-resolve pending per-source content signatures across all families in one SQLite pass."""
        empty_signature = collected_family_items_content_signature(())
        query_entries: list[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ] = []
        query_meta: list[
            tuple[type[CollectedFamily], CompactProjectionCacheSource, bool]
        ] = []
        for family in families:
            if (
                family in self._projection_signatures_by_family
                or family in self._missing_fast_projection_signatures
            ):
                continue
            demand = self.family_demands.get(family)
            demand_includes_context = (
                demand is None or family.report_demand_includes_context(demand)
            )
            uses_base = demand is None or demand.uses_base_cache_entries
            demand_sig = (
                self._demand_signature(family)
                if demand is not None and not uses_base
                else ""
            )
            for source in self.sources:
                key = family, source.resolved_path_text
                if key in self._source_projection_signatures:
                    continue
                is_context_demand = demand is not None and self._is_context_demand_source(source)
                if demand is not None and is_context_demand and (
                    not demand_includes_context
                    or not demand.includes_context_module(source.module_name)
                ):
                    self._source_projection_signatures[key] = empty_signature
                    continue
                sig_demand = demand_sig if (is_context_demand and not uses_base) else ""
                query_entries.append(
                    (source, cast(type[CollectedFamily[object]], family), sig_demand)
                )
                query_meta.append((family, source, bool(sig_demand)))
        if not query_entries:
            return
        hits = CollectedFamilyCacheContext.load_signatures_for_contexts(query_entries)
        for idx, (family, source, _is_demand) in enumerate(query_meta):
            hit = hits.get(idx)
            if hit is not None:
                self._record_content_signature(source, family, hit, persist=False)

    def fast_projection_signature(
        self,
        family: type[CollectedFamily],
    ) -> str | None:
        existing = self._projection_signatures_by_family.get(family)
        if existing is not None:
            return existing
        if family in self._missing_fast_projection_signatures:
            return None
        demand = self.family_demands.get(family)
        demand_includes_context = (
            demand is None or family.report_demand_includes_context(demand)
        )
        uses_base = demand is None or demand.uses_base_cache_entries
        demand_sig = (
            self._demand_signature(family)
            if demand is not None and not uses_base
            else ""
        )
        empty_signature = collected_family_items_content_signature(())
        resolved_signatures: list[str | None] = [None] * len(self.sources)
        pending_base: list[
            tuple[int, CompactProjectionCacheSource, bool]
        ] = []
        pending_demand: list[
            tuple[int, CompactProjectionCacheSource]
        ] = []
        for idx, source in enumerate(self.sources):
            key = family, source.resolved_path_text
            signature = self._source_projection_signatures.get(key)
            if signature is None:
                is_context_demand = demand is not None and self._is_context_demand_source(source)
                if demand is not None and is_context_demand and (
                    not demand_includes_context
                    or not demand.includes_context_module(source.module_name)
                ):
                    self._source_projection_signatures[key] = empty_signature
                    resolved_signatures[idx] = empty_signature
                    continue
                if is_context_demand and demand is not None and not uses_base:
                    pending_demand.append((idx, source))
                else:
                    pending_base.append((idx, source, False))
            else:
                resolved_signatures[idx] = signature
        if pending_demand:
            demand_hits = CollectedFamilyCacheContext.load_signatures_for_contexts(
                [
                    (source, family, demand_sig)
                    for _idx, source in pending_demand
                ]
            )
            for req_idx, (src_idx, source) in enumerate(pending_demand):
                hit = demand_hits.get(req_idx)
                if hit is not None:
                    self._record_content_signature(source, family, hit, persist=False)
                    resolved_signatures[src_idx] = hit
                else:
                    pending_base.append((src_idx, source, True))
        if pending_base:
            base_hits = CollectedFamilyCacheContext.load_signatures_for_contexts(
                [
                    (source, family, "")
                    for _idx, source, _is_ctx in pending_base
                ]
            )
            for req_idx, (src_idx, source, is_ctx) in enumerate(pending_base):
                hit = base_hits.get(req_idx)
                if hit is None:
                    self._missing_fast_projection_signatures.add(family)
                    return None
                if is_ctx and demand is not None:
                    resolved: str | None
                    if hit == empty_signature:
                        resolved = empty_signature
                    else:
                        resolved = demand.load_context_signature(
                            source,
                            family,
                            empty_signature,
                            demand_sig,
                        )
                        if resolved is None:
                            self._missing_fast_projection_signatures.add(family)
                            return None
                    self._record_content_signature(source, family, resolved)
                    resolved_signatures[src_idx] = resolved
                else:
                    self._record_content_signature(source, family, hit, persist=False)
                    resolved_signatures[src_idx] = hit
        if any(sig is None for sig in resolved_signatures):
            self._missing_fast_projection_signatures.add(family)
            return None
        combined = self._combined_projection_signature(
            family,
            cast(tuple[str, ...], tuple(resolved_signatures)),
        )
        self._projection_signatures_by_family[family] = combined
        return combined

    def _repair_source_family(
        self,
        source: CompactProjectionCacheSource,
        family: type[CollectedFamily],
    ) -> tuple[object, ...]:
        repaired: tuple[object, ...] = ()
        module = source.parsed_module()
        repaired = tuple(collect_family_items(module, family))
        for projection in repaired:
            if CompactGlobalProjectionAccumulator._retains_ast(projection):
                raise TypeError(f"{family.__name__} repaired projection retains an AST")
        del module
        return repaired

    @suspend_cyclic_gc()
    def findings_by_detector(
        self,
        config: DetectorConfig,
        *,
        finding_consumer: (
            Callable[[type[IssueDetector], Iterable[RefactorFinding]], None] | None
        ) = None,
        stream_consumer: (
            Callable[[type[IssueDetector], CompactFindingStream], None] | None
        ) = None,
        detector_type_filter: (
            Callable[
                [
                    tuple[type[IssueDetector], ...],
                    CompactProjectionGroups,
                ],
                tuple[type[IssueDetector], ...],
            ]
            | None
        ) = None,
        retain_findings: bool = True,
        worker_count: int = 1,
    ) -> dict[type[IssueDetector], list[RefactorFinding]]:
        """Join bounded families, optionally consuming detector shards eagerly.

        With a worker budget, each family group's join runs in a forked
        worker: the groups are independent, and run one after another they
        were a cold scan's whole analysis phase (42.9 s on agent-comms, the
        longest group 17.9 s). The cache filter runs here in the parent, where
        the identities it records are read, and only the detectors it leaves
        are sent to a worker.
        """

        detector_types_by_families: dict[
            tuple[type[CollectedFamily], ...], list[type[IssueDetector]]
        ] = {}
        for detector_type in self.detector_types:
            compact_type = cast(
                type[CompactModuleProjectionDetectorMixin], detector_type
            )
            families = compact_type.compact_projection_families()
            detector_types_by_families.setdefault(families, []).append(detector_type)

        findings: dict[type[IssueDetector], list[RefactorFinding]] = {}

        def accept_detector_findings(
            detector_type: type[IssueDetector],
            detector_findings: Iterable[RefactorFinding],
        ) -> None:
            if finding_consumer is not None:
                finding_consumer(detector_type, detector_findings)
            if retain_findings:
                findings[detector_type] = list(detector_findings)

        def _populate_class_contexts(
            target: dict[Hashable, object],
            class_sequence: Sequence[object],
            *,
            prewarm_typing: bool,
        ) -> None:
            raw_class_projections = cast(
                tuple[CompactModuleClassProjection, ...],
                tuple(class_sequence),
            )
            class_index = (
                self._preloaded_class_index
                if self._preloaded_class_index is not None
                else build_compact_class_family_index(raw_class_projections)
            )
            settled_class_projections = repository_settled_projections(
                raw_class_projections
            )
            focused_class_symbols = (
                frozenset(
                    symbol
                    for symbol, indexed_cls in class_index.classes_by_symbol.items()
                    if self.report_scope.includes_report_file_path(
                        indexed_cls.file_path
                    )
                )
                if self.report_scope is not None
                and self.report_scope.has_report_filter
                else None
            )
            class_context = CompactClassRepositoryContext(
                projections=settled_class_projections,
                config=config,
                class_index=class_index,
                focused_class_symbols=focused_class_symbols,
            )
            if prewarm_typing and ScanCache.active() is not None:
                DeclaredReceiverTyping.from_projections(
                    raw_class_projections,
                    class_index,
                )
                if len(settled_class_projections) != len(raw_class_projections) or any(
                    settled is not raw
                    for settled, raw in zip(
                        settled_class_projections, raw_class_projections
                    )
                ):
                    DeclaredReceiverTyping.from_projections(
                        settled_class_projections,
                        class_index,
                    )
            target[
                CompactProjectionContextCacheKey(
                    CompactModuleClassProjectionFamily,
                    cast(
                        CompactProjectionContextBuilder,
                        CompactClassRepositoryContext.from_projections,
                    ),
                )
            ] = class_context
            target[
                CompactProjectionGroupContextCacheKey(
                    CompactClassFamilyIndex.from_projection_groups
                )
            ] = class_index
            if config == DetectorConfig():
                target[
                    CompactProjectionGroupContextCacheKey(
                        CompactClassRepositoryContext.from_projection_groups
                    )
                ] = class_context

        group_plan = DetectorAnalysisWorkerPlan(
            requested_worker_count=worker_count,
            work_item_count=len(detector_types_by_families),
            minimum_auto_work_items=2,
        )
        if group_plan.uses_process_pool:
            filter_sequences: dict[
                type[CollectedFamily], DeferredCompactProjectionFamily
            ] = dict(self._preloaded_families)

            def _filter_sequence(
                family: type[CollectedFamily],
            ) -> DeferredCompactProjectionFamily:
                existing = filter_sequences.get(family)
                if existing is not None:
                    if self.fast_projection_signature(family) is None:
                        for _ in existing:
                            pass
                        for source in existing.sources:
                            source_key = family, source.resolved_path_text
                            if source_key not in self._source_projection_signatures:
                                self._source_family_items(
                                    source, family, derive_content_identity=True
                                )
                        self._projection_signatures_by_family[family] = (
                            self._combined_projection_signature(
                                family,
                                tuple(
                                    self._source_projection_signatures[
                                        family, source.resolved_path_text
                                    ]
                                    for source in existing.sources
                                ),
                            )
                        )
                        self._missing_fast_projection_signatures.discard(family)
                    return existing
                sequence = self.deferred_projections_for_family(
                    family,
                    derive_content_identity=(
                        self.fast_projection_signature(family) is None
                    ),
                )
                filter_sequences[family] = sequence
                return sequence

            groups = tuple(
                sorted(
                    (
                        (families, selected)
                        for families, detector_types in detector_types_by_families.items()
                        if (
                            selected := (
                                tuple(detector_types)
                                if detector_type_filter is None
                                else detector_type_filter(
                                    tuple(detector_types),
                                    {
                                        family: _filter_sequence(family)
                                        for family in families
                                    },
                                )
                            )
                        )
                    ),
                    key=lambda group: (
                        -max(
                            cast(
                                type[CompactModuleProjectionDetectorMixin],
                                detector_type,
                            ).compact_analysis_priority
                            for detector_type in group[1]
                        ),
                        -len(group[1]),
                        -len(group[0]),
                    ),
                )
            )
            family_group_counts: dict[type[CollectedFamily], int] = {}
            for families, _selected in groups:
                for family in families:
                    family_group_counts[family] = family_group_counts.get(family, 0) + 1
            preloaded_families: dict[
                type[CollectedFamily], DeferredCompactProjectionFamily
            ] = {}
            for family, count in family_group_counts.items():
                if count >= 3 or family in self._preloaded_families:
                    sequence = filter_sequences.get(family)
                    if sequence is None:
                        sequence = self.deferred_projections_for_family(
                            family, derive_content_identity=False
                        )
                    for _ in sequence:
                        pass
                    preloaded_families[family] = sequence
                elif (
                    family in filter_sequences
                    and filter_sequences[family]._batch_preloaded
                ):
                    preloaded_families[family] = filter_sequences[family]
            # Split large pure-preloaded groups (such as the ~27-detector
            # CompactModuleClassProjectionFamily bucket) into balanced chunks so
            # every forked worker stays busy with zero extra SQLite I/O.
            split_groups: list[
                tuple[tuple[type[CollectedFamily], ...], tuple[type[IssueDetector], ...]]
            ] = []
            for families, selected in groups:
                if (
                    len(selected) > 4
                    and all(family in preloaded_families for family in families)
                ):
                    chunk_size = max(3, (len(selected) + 7) // 8)
                    by_fact: dict[object, list[type[IssueDetector]]] = {}
                    for detector_type in selected:
                        fact: object = cast(
                            type[CompactModuleProjectionDetectorMixin],
                            detector_type,
                        ).compact_class_projection_fact
                        by_fact.setdefault(fact, []).append(detector_type)
                    grouped_order: list[type[IssueDetector]] = []
                    for fact, bucket in by_fact.items():
                        if fact is not None and 2 <= len(bucket) <= chunk_size:
                            split_groups.append((families, tuple(bucket)))
                        else:
                            grouped_order.extend(bucket)
                    for offset in range(0, len(grouped_order), chunk_size):
                        split_groups.append(
                            (families, tuple(grouped_order[offset : offset + chunk_size]))
                        )
                else:
                    split_groups.append((families, selected))
            groups = tuple(split_groups)
            preloaded_contexts: dict[Hashable, object] = {}
            if CompactModuleClassProjectionFamily in preloaded_families:
                _populate_class_contexts(
                    preloaded_contexts,
                    preloaded_families[CompactModuleClassProjectionFamily],
                    prewarm_typing=True,
                )
            CompactGroupWorkerState.install(
                CompactGroupWorkerState(
                    self,
                    config,
                    groups,
                    preloaded_families=preloaded_families,
                    preloaded_contexts=preloaded_contexts,
                )
            )
            try:
                group_results = group_plan.map(
                    CompactGroupWorkerState.analyze_group, range(len(groups))
                )
            finally:
                CompactGroupWorkerState.install(None)
            for group_findings, materialized_counts, timing in group_results:
                self._materialized_source_counts.update(materialized_counts)
                TypeCheckerTimingLedger.active().record(timing)
                for detector_type, detector_findings in group_findings:
                    accept_detector_findings(detector_type, detector_findings)
            return findings

        shared_contexts: dict[Hashable, object] = {}
        if CompactModuleClassProjectionFamily in self._preloaded_families:
            _populate_class_contexts(
                shared_contexts,
                self._preloaded_families[CompactModuleClassProjectionFamily],
                prewarm_typing=False,
            )

        def materialize_family(
            family: type[CollectedFamily],
        ) -> Sequence[object]:
            return self.deferred_projections_for_family(
                family,
                derive_content_identity=detector_type_filter is not None,
            )

        def release_class_derived_contexts() -> None:
            class_context = shared_contexts.get(
                CompactClassRepositoryContext.shared_context_key()
            )
            if class_context is not None:
                cast(CompactClassRepositoryContext, class_context).release_derived()

        def analyze_projection_group(
            detector_types: tuple[type[IssueDetector], ...],
            projections_by_family: CompactProjectionGroups,
        ) -> None:
            selected_types = (
                detector_types
                if detector_type_filter is None
                else detector_type_filter(detector_types, projections_by_family)
            )
            if not selected_types:
                return
            _compact_findings_by_detector(
                selected_types,
                projections_by_family,
                config,
                shared_contexts=shared_contexts,
                finding_consumer=accept_detector_findings,
                stream_consumer=stream_consumer,
                retain_findings=False,
            )

        remaining_groups = set(detector_types_by_families)
        multi_family_groups = tuple(
            families for families in detector_types_by_families if len(families) > 1
        )
        anchor_family: type[CollectedFamily] | None = None
        if multi_family_groups:
            use_counts: dict[type[CollectedFamily], int] = {}
            for families in multi_family_groups:
                for family in families:
                    use_counts[family] = use_counts.get(family, 0) + 1
            anchor_family = max(
                use_counts,
                key=lambda family: (
                    use_counts[family],
                    family.__module__,
                    family.__qualname__,
                ),
            )

        if anchor_family is not None:
            anchor_projections = materialize_family(anchor_family)
            anchor_single_group = (anchor_family,)
            if anchor_single_group in remaining_groups:
                analyze_projection_group(
                    tuple(detector_types_by_families[anchor_single_group]),
                    {anchor_family: anchor_projections},
                )
                remaining_groups.remove(anchor_single_group)
                release_class_derived_contexts()
            for families in multi_family_groups:
                if anchor_family not in families or families not in remaining_groups:
                    continue
                projections_by_family = {anchor_family: anchor_projections}
                for family in families:
                    if family is anchor_family:
                        continue
                    projections = materialize_family(family)
                    projections_by_family[family] = projections
                    single_group = (family,)
                    if single_group in remaining_groups:
                        analyze_projection_group(
                            tuple(detector_types_by_families[single_group]),
                            {family: projections},
                        )
                        remaining_groups.remove(single_group)
                analyze_projection_group(
                    tuple(detector_types_by_families[families]),
                    projections_by_family,
                )
                remaining_groups.remove(families)
                del projections_by_family
                del projections
            del anchor_projections
            shared_contexts.clear()

        for families in detector_types_by_families:
            if families not in remaining_groups:
                continue
            projections_by_family = {
                family: materialize_family(family) for family in families
            }
            analyze_projection_group(
                tuple(detector_types_by_families[families]),
                projections_by_family,
            )
            del projections_by_family
        gc.collect()
        return findings

    @property
    def projection_count(self) -> int:
        return sum(self._materialized_source_counts.values())


def _split_target_build_requests(
    source: CompactProjectionCacheSource,
    missing_families: list[type[CollectedFamily]],
    config: DetectorConfig,
    local_detector_types: tuple[type[IssueDetector], ...],
    file_size: int,
) -> list[CompactProjectionBuildRequest]:
    """Shard a large edited target module across parallel workers by family chunk."""

    if file_size < 64_000 or len(missing_families) < 16:
        return [
            CompactProjectionBuildRequest(
                source=source,
                missing_families=tuple(missing_families),
                config=config,
                local_detector_types=local_detector_types,
                return_items=True,
            )
        ]
    shards: list[CompactProjectionBuildRequest] = []
    remaining: list[type[CollectedFamily]] = []
    for family in missing_families:
        if family.isolate_build_shard:
            shards.append(
                CompactProjectionBuildRequest(
                    source=source,
                    missing_families=(family,),
                    config=config,
                    local_detector_types=(),
                    return_items=True,
                )
            )
        else:
            remaining.append(family)
    if local_detector_types:
        shards.append(
            CompactProjectionBuildRequest(
                source=source,
                missing_families=(),
                config=config,
                local_detector_types=local_detector_types,
                return_items=True,
            )
        )
    if remaining:
        chunk_count = min(4, max(2, file_size // 80_000 + 1))
        chunk_size = (len(remaining) + chunk_count - 1) // chunk_count
        for start in range(0, len(remaining), chunk_size):
            shards.append(
                CompactProjectionBuildRequest(
                    source=source,
                    missing_families=tuple(remaining[start : start + chunk_size]),
                    config=config,
                    local_detector_types=(),
                    return_items=True,
                )
            )
    return shards


class _DeferredTargetFamilyMap(Mapping[type[CollectedFamily], tuple[object, ...]]):
    """Lazily decode cached target-scope family batches only when accessed in prep."""

    def __init__(
        self,
        manifest: BoundedCompactProjectionManifest,
        slots_by_family: dict[
            type[CollectedFamily],
            list[
                tuple[
                    CompactProjectionCacheSource,
                    EncodedFamilyBatchEntry | tuple[object, ...],
                ]
            ],
        ],
    ) -> None:
        self._manifest = manifest
        self._slots_by_family = slots_by_family
        self._resolved: dict[type[CollectedFamily], tuple[object, ...]] = {}

    def __getitem__(self, family: type[CollectedFamily]) -> tuple[object, ...]:
        cached = self._resolved.get(family)
        if cached is not None:
            return cached
        slots = self._slots_by_family[family]
        items: list[object] = []
        manifest = self._manifest
        for source, slot in slots:
            if isinstance(slot, EncodedFamilyBatchEntry):
                batch = slot.decode()
                if batch is None:
                    decoded_items = manifest._source_family_items(
                        source, family, derive_content_identity=True
                    )
                else:
                    decoded_items = batch.items
                    manifest.runtime_projections[
                        family, source.resolved_path_text
                    ] = decoded_items
                    if batch.content_signature is not None:
                        manifest._record_content_signature(
                            source,
                            family,
                            batch.content_signature,
                            persist=False,
                        )
                items.extend(decoded_items)
            else:
                items.extend(slot)
        result = tuple(items)
        self._resolved[family] = result
        return result

    def __iter__(self) -> Iterator[type[CollectedFamily]]:
        return iter(self._slots_by_family)

    def __len__(self) -> int:
        return len(self._slots_by_family)


class DeferredCompactProjectionFamily(DeferredBatchSequence[object]):
    """One stable source inventory with validated family batches loaded on demand."""

    def __init__(
        self,
        manifest: BoundedCompactProjectionManifest,
        family: type[CollectedFamily],
        derive_content_identity: bool,
    ) -> None:
        super().__init__()
        self.manifest = manifest
        self.family = family
        self.derive_content_identity = derive_content_identity
        self.sources = tuple(manifest.sources)
        self._batch_preloaded = False
        self._preloaded_encoded: dict[int, tuple[EncodedFamilyBatchEntry, bool]] = {}

    @property
    def batch_count(self) -> int:
        return len(self.sources)

    def _preload_once(self) -> None:
        if self._batch_preloaded:
            return
        self._batch_preloaded = True
        manifest = self.manifest
        family = self.family
        demand = manifest.family_demands.get(family)
        demand_includes_context = (
            demand is None or family.report_demand_includes_context(demand)
        )
        uses_base = demand is None or demand.uses_base_cache_entries
        demand_sig = (
            manifest._demand_signature(family)
            if demand is not None and not uses_base
            else ""
        )
        demand_reqs: list[tuple[int, CompactProjectionCacheSource]] = []
        base_reqs: list[tuple[int, CompactProjectionCacheSource]] = []
        for idx, source in enumerate(self.sources):
            source_key = family, source.resolved_path_text
            if source_key in manifest.runtime_projections:
                continue
            is_context_demand = demand is not None and manifest._is_context_demand_source(source)
            if demand is not None and is_context_demand and (
                not demand_includes_context
                or not demand.includes_context_module(source.module_name)
            ):
                continue
            if is_context_demand and not uses_base:
                demand_reqs.append((idx, source))
            else:
                base_reqs.append((idx, source))
        if demand_reqs:
            hits = CollectedFamilyCacheContext.load_encoded_batches_for_contexts(
                [(source, family, demand_sig) for _idx, source in demand_reqs]
            )
            for req_idx, (src_idx, source) in enumerate(demand_reqs):
                entry = hits.get(req_idx)
                if entry is not None:
                    self._preloaded_encoded[src_idx] = (entry, True)
                else:
                    base_reqs.append((src_idx, source))
        if base_reqs:
            hits = CollectedFamilyCacheContext.load_encoded_batches_for_contexts(
                [(source, family, "") for _idx, source in base_reqs]
            )
            for req_idx, (src_idx, _source) in enumerate(base_reqs):
                entry = hits.get(req_idx)
                if entry is not None:
                    self._preloaded_encoded[src_idx] = (entry, False)

    def _load_batch(self, index: int) -> tuple[object, ...]:
        self._preload_once()
        preloaded = self._preloaded_encoded.pop(index, None)
        if preloaded is not None:
            entry, demanded_cache_hit = preloaded
            batch = entry.decode()
            if batch is not None:
                raw_items = batch.items
                cached_sig = batch.content_signature
                source = self.sources[index]
                manifest = self.manifest
                family = self.family
                demand = manifest.family_demands.get(family)
                is_context_demand = demand is not None and manifest._is_context_demand_source(source)
                uses_base = demand is None or demand.uses_base_cache_entries
                items = (
                    family.project_cached_demand(raw_items, demand)
                    if is_context_demand and not demanded_cache_hit and not uses_base
                    else raw_items
                )
                source_key = family, source.resolved_path_text
                if self.derive_content_identity:
                    source_signature = manifest._source_projection_signatures.get(source_key)
                    if source_signature is None and (
                        not is_context_demand or demanded_cache_hit or uses_base
                    ):
                        source_signature = cached_sig
                    if source_signature is None:
                        source_signature = manifest._indexed_content_signature(source, family)
                    if source_signature is None:
                        source_signature = source.items_content_signature(items)
                    manifest._record_content_signature(source, family, source_signature)
                manifest._materialized_source_counts[source_key] = len(items)
                return items
        return self.manifest._source_family_items(
            self.sources[index],
            self.family,
            derive_content_identity=self.derive_content_identity,
        )


GraphAnswerT = TypeVar("GraphAnswerT")


class SemanticDescentGraphQuestion(ABC, Generic[GraphAnswerT]):
    """A consumer's work on a graph holding, one arm per holding."""

    @abstractmethod
    def held(self, graph: SemanticDescentGraph) -> GraphAnswerT:
        raise NotImplementedError

    @abstractmethod
    def absent(self) -> GraphAnswerT:
        raise NotImplementedError


class SemanticDescentGraphDemand(ABC):
    """Whether serving a reused result first needs the repository graph."""

    @abstractmethod
    def serve(self, result: ReusedCacheResult) -> FastCacheAnswer:
        raise NotImplementedError


class SemanticDescentGraphHolding(SemanticDescentGraphDemand):
    """Whether a scan already holds its repository semantic-descent graph."""

    @staticmethod
    def of(graph: SemanticDescentGraph | None) -> SemanticDescentGraphHolding:
        """The holding for a graph the cache store may not have had."""
        # The graph cache's lookups answer `graph | None` at the pickle store;
        # this is the one place that absence becomes a holding.
        if graph is None:
            return NO_HELD_GRAPH
        return HeldSemanticDescentGraph(graph)

    @abstractmethod
    def answer(
        self, question: SemanticDescentGraphQuestion[GraphAnswerT]
    ) -> GraphAnswerT:
        raise NotImplementedError

    @abstractmethod
    def or_else(
        self, alternative: SemanticDescentGraphHolding
    ) -> SemanticDescentGraphHolding:
        """This holding when it holds a graph, else the alternative."""
        raise NotImplementedError

    @abstractmethod
    def store_into(self, context: SemanticDescentGraphCacheContext) -> None:
        """Publish a held graph as the context's exact graph."""
        raise NotImplementedError

    @abstractmethod
    def analysis_source(
        self,
        base: SemanticDescentGraphAnalysisSource,
        context: SemanticDescentGraphCacheContext,
    ) -> SemanticDescentGraphAnalysisSource:
        """The detector graph source: overlaying a held graph, else `base`."""
        raise NotImplementedError


@dataclass(frozen=True)
class HeldSemanticDescentGraph(SemanticDescentGraphHolding):
    graph: SemanticDescentGraph

    def answer(
        self, question: SemanticDescentGraphQuestion[GraphAnswerT]
    ) -> GraphAnswerT:
        return question.held(self.graph)

    def or_else(
        self, alternative: SemanticDescentGraphHolding
    ) -> SemanticDescentGraphHolding:
        return self

    def serve(self, result: ReusedCacheResult) -> FastCacheAnswer:
        return replace(result, semantic_descent_graph=self)

    def store_into(self, context: SemanticDescentGraphCacheContext) -> None:
        context.store_exact_graph(self.graph)

    def analysis_source(
        self,
        base: SemanticDescentGraphAnalysisSource,
        context: SemanticDescentGraphCacheContext,
    ) -> SemanticDescentGraphAnalysisSource:
        return SemanticDescentGraphAnalysisSource(
            cached_graph=self.graph, cache_context=context
        )


class NoHeldSemanticDescentGraph(SemanticDescentGraphHolding):
    def answer(
        self, question: SemanticDescentGraphQuestion[GraphAnswerT]
    ) -> GraphAnswerT:
        return question.absent()

    def or_else(
        self, alternative: SemanticDescentGraphHolding
    ) -> SemanticDescentGraphHolding:
        return alternative

    def serve(self, result: ReusedCacheResult) -> FastCacheAnswer:
        return FAST_CACHE_MISS

    def store_into(self, context: SemanticDescentGraphCacheContext) -> None:
        return

    def analysis_source(
        self,
        base: SemanticDescentGraphAnalysisSource,
        context: SemanticDescentGraphCacheContext,
    ) -> SemanticDescentGraphAnalysisSource:
        return base


NO_HELD_GRAPH = NoHeldSemanticDescentGraph()


AnalysisResultAnswerT = TypeVar("AnalysisResultAnswerT")


class AnalysisResultQuestion(ABC, Generic[AnalysisResultAnswerT]):
    """A consumer's work on an analysis result, one arm per persistence."""

    @abstractmethod
    def persisted(self, result: PersistedAnalysisResult) -> AnalysisResultAnswerT:
        raise NotImplementedError

    @abstractmethod
    def unpersisted(self, result: UnpersistedAnalysisResult) -> AnalysisResultAnswerT:
        raise NotImplementedError


@dataclass(frozen=True)
class CachedAnalysisResult(ABC):
    """Detector findings plus the persistent cache status used to produce them."""

    findings: list[RefactorFinding]
    cache_status: type[AnalysisCacheStatus]

    @abstractmethod
    def answer(
        self, question: AnalysisResultQuestion[AnalysisResultAnswerT]
    ) -> AnalysisResultAnswerT:
        raise NotImplementedError


@dataclass(frozen=True)
class PersistedAnalysisResult(CachedAnalysisResult):
    """Findings resolved under a validated request identity."""

    cache_identity: AnalysisCacheIdentity

    def answer(
        self, question: AnalysisResultQuestion[AnalysisResultAnswerT]
    ) -> AnalysisResultAnswerT:
        return question.persisted(self)


@dataclass(frozen=True)
class UnpersistedAnalysisResult(CachedAnalysisResult):
    """Findings analysed with persistence disabled: no identity was computed."""

    cache_status: type[AnalysisCacheStatus] = Disabled

    def answer(
        self, question: AnalysisResultQuestion[AnalysisResultAnswerT]
    ) -> AnalysisResultAnswerT:
        return question.unpersisted(self)


@dataclass(frozen=True)
class CompactPathAnalysisResult(PersistedAnalysisResult):
    """Exact streamed findings and split preparation/analysis timings."""

    preparation_seconds: float
    analysis_seconds: float
    projection_count: int
    semantic_descent_graph: SemanticDescentGraphHolding = NO_HELD_GRAPH


@ScanCache.scope()
def analyze_compact_roots_with_cache(
    roots: tuple[Path, ...],
    config: DetectorConfig | None = None,
    *,
    cache_dir: Path | None = None,
    analysis_cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    parse_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
    report_scope: AnalysisPathScope | None = None,
    detector_types: tuple[type[IssueDetector], ...] | None = None,
    include_semantic_descent_graph: bool = False,
) -> CompactPathAnalysisResult:
    """Run the complete detector set while retaining only compact global facts."""

    normalized_roots = tuple(lexical_absolute_path(root) for root in roots)
    with (
        suspend_cyclic_gc(),
        InstalledModule.cached_for_parse_cache(
            parse_cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            scanned=normalized_roots[0] if normalized_roots else None,
        ),
    ):
        return _analyze_compact_roots_with_cache_body(
            normalized_roots,
            config=config,
            cache_dir=cache_dir,
            analysis_cache_dir=analysis_cache_dir,
            use_parse_cache=use_parse_cache,
            parse_workers=parse_workers,
            source_policy=source_policy,
            report_scope=report_scope,
            detector_types=detector_types,
            include_semantic_descent_graph=include_semantic_descent_graph,
        )


def _analyze_compact_roots_with_cache_body(
    roots: tuple[Path, ...],
    config: DetectorConfig | None = None,
    *,
    cache_dir: Path | None = None,
    analysis_cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    parse_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
    report_scope: AnalysisPathScope | None = None,
    detector_types: tuple[type[IssueDetector], ...] | None = None,
    include_semantic_descent_graph: bool = False,
) -> CompactPathAnalysisResult:
    config = config or DetectorConfig()
    if detector_types is None:
        detector_types = default_detector_types_for_analysis()
    detector_types = config.selected_detector_types(detector_types)
    partition = DetectorTypePartition(detector_types)
    if partition.ast_retaining_context_detector_types:
        detector_names = ", ".join(
            detector_type.__name__
            for detector_type in partition.ast_retaining_context_detector_types
        )
        raise ValueError(
            "compact root analysis requires every context-dependent detector to "
            f"declare compact projections; remaining: {detector_names}"
        )

    started = perf_counter()
    active_source_policy = source_policy or PythonSourcePathPolicy()
    source_paths: list[Path] = []
    seen_source_paths: set[Path] = set()
    for root in roots:
        for path in PythonModuleInputs.current().paths(root, active_source_policy):
            normalized_path = PythonModuleInputs.current().normalized_path(path)
            if normalized_path in seen_source_paths:
                continue
            seen_source_paths.add(normalized_path)
            source_paths.append(path)

    analysis_cache = AnalysisFindingCache(analysis_cache_dir)
    source_signature_cache = analysis_cache.source_signature_cache()
    source_signature_by_path = (
        {
            PythonModuleInputs.current().normalized_path(Path(signature.path)): signature.source_hash
            for signature in source_signature_cache.source_file_signatures(
                tuple(source_paths)
            )
        }
        if source_signature_cache is not None
        else {}
    )
    report_roots = () if report_scope is None else report_scope.report_roots
    cache_identity = AnalysisCacheIdentityAuthority(
        roots=roots,
        config=config,
        source_policy=active_source_policy,
        source_signature_cache=source_signature_cache,
        source_paths=tuple(source_paths),
        report_roots=report_roots,
        detector_types=detector_types,
    ).cache_identity()
    aggregate_lookup = analysis_cache.load(cache_identity)
    if (
        aggregate_lookup.status.is_hit
        and not include_semantic_descent_graph
    ):
        return CompactPathAnalysisResult(
            findings=list(aggregate_lookup.findings),
            cache_status=aggregate_lookup.status,
            cache_identity=cache_identity,
            preparation_seconds=perf_counter() - started,
            analysis_seconds=0.0,
            projection_count=0,
        )

    global_context_signature = cache_identity.source_context_token
    detector_context_signature = (
        report_scope.focused_context_signature(global_context_signature)
        if report_scope is not None and report_scope.has_report_filter
        else global_context_signature
    )
    global_findings: list[RefactorFinding] = []
    global_cache_hit_count = 0
    missing_global_detector_types: list[type[IssueDetector]] = []
    global_identity_by_detector: dict[
        type[IssueDetector], GlobalDetectorAnalysisCacheIdentity
    ] = {}

    def finding_is_in_report_scope(finding: RefactorFinding) -> bool:
        return (
            report_scope is None
            or not report_scope.has_report_filter
            or any(
                report_scope.includes_report_file_path(item.file_path)
                for item in finding.evidence
            )
        )

    def extend_report_findings(
        detector_findings: Iterable[RefactorFinding],
    ) -> None:
        global_findings.extend(
            finding
            for finding in detector_findings
            if finding_is_in_report_scope(finding)
        )

    if not aggregate_lookup.status.is_hit:
        has_compact_report_filter = (
            report_scope is not None and report_scope.has_report_filter
        )
        for detector_type in partition.compact_global_detector_types:
            if has_compact_report_filter:
                unfocused_detector_identity = (
                    GlobalDetectorAnalysisCacheIdentity.from_global_context(
                        config,
                        detector_type,
                        global_context_signature,
                        roots,
                    )
                )
                unfocused_detector_lookup = analysis_cache.load(
                    unfocused_detector_identity
                )
                unfocused_detector_findings = (
                    unfocused_detector_lookup.status.cached_findings(
                        unfocused_detector_lookup.findings
                    )
                )
                if unfocused_detector_findings is not None:
                    global_cache_hit_count += 1
                    extend_report_findings(unfocused_detector_findings)
                    continue
            detector_identity = GlobalDetectorAnalysisCacheIdentity.from_global_context(
                config,
                detector_type,
                detector_context_signature,
                roots,
            )
            global_identity_by_detector[detector_type] = detector_identity
            detector_lookup = analysis_cache.load(detector_identity)
            if detector_lookup.status.is_hit:
                global_cache_hit_count += 1
                extend_report_findings(detector_lookup.findings)
            else:
                missing_global_detector_types.append(detector_type)
            del detector_lookup

    projection_manifest = BoundedCompactProjectionManifest(
        tuple(missing_global_detector_types),
        required_families=(
            (
                CompactSemanticModuleProjectionFamily,
                CompactModuleClassProjectionFamily,
            )
            if include_semantic_descent_graph
            else ()
        ),
    )
    local_findings: list[RefactorFinding] = []
    local_analysis_seconds = 0.0
    local_cache_hit_count = 0
    per_module_detector_types = partition.detector_types_for(
        DetectorCacheGranularity.PER_MODULE
    )
    detector_bundle_plan = PerModuleDetectorBundlePlan.from_detector_types(
        per_module_detector_types
    )
    local_identity_by_path: dict[Path, PerModuleAnalysisCacheFamilyIdentity] = {}
    local_cached_findings_by_path: dict[
        Path,
        tuple[tuple[RefactorFinding, ...] | None, ...],
    ] = {}
    local_source_paths = tuple(
        path for path in source_paths
        if not aggregate_lookup.status.is_hit
        and (
            report_scope is None
            or not report_scope.has_report_filter
            or report_scope.includes_report_path(path)
        )
    )
    local_source_path_set = frozenset(
        PythonModuleInputs.current().normalized_path(path) for path in local_source_paths
    )
    if (
        source_signature_cache is not None
        and aggregate_lookup.status.can_reuse_findings
        and per_module_detector_types
    ):
        pending_signatures = source_signature_cache.pending_semantic_hashes(local_source_paths)
        signature_plan = DetectorAnalysisWorkerPlan(
            requested_worker_count=parse_workers,
            work_item_count=len(pending_signatures),
            minimum_auto_work_items=2,
        )
        for pending_sig in signature_plan.map(
            CachedSourceFileSignature.with_semantic_hash, pending_signatures,
        ):
            source_signature_cache.record_semantic_hash(pending_sig)

    def _prepare_source_and_local_lookup(
        parser: PythonModuleRootParser,
        root: Path,
        path: Path,
        normalized_path: Path,
        include_local_findings: bool,
    ) -> tuple[
        CompactProjectionCacheSource,
        tuple[type[IssueDetector], ...],
        PerModuleAnalysisCacheFamilyIdentity | None,
        PerModuleDetectorBundleLookup | None,
    ]:
        nonlocal local_cache_hit_count
        source: str | None = None
        source_signature = source_signature_by_path.get(normalized_path)
        if source_signature is None:
            source = parser.inputs.read_text(path)
            source_signature = python_source_cache_signature(source)
        module_identity = parser.inputs.identity(path, root)
        local_identity = None
        local_cache_lookup = None
        local_semantic_hash = None
        local_analysis_required = bool(
            include_local_findings and per_module_detector_types
        )
        if local_analysis_required and aggregate_lookup.status.can_reuse_findings:
            if source_signature_cache is not None:
                local_semantic_hash = source_signature_cache.semantic_source_hash(
                    path,
                    source=source,
                )
            else:
                if source is None:
                    source = parser.inputs.read_text(path)
                local_semantic_hash = semantic_python_source_hash(source)
            local_identity = PerModuleAnalysisCacheFamilyIdentity.from_source(
                path=path,
                module_name=module_identity.import_name,
                semantic_hash=local_semantic_hash,
                config=config,
                presentation_roots=roots,
            )
            local_cache_lookup = analysis_cache.load_per_module_detector_bundles(
                local_identity,
                detector_bundle_plan.detector_registries,
            )
            for cached_findings in local_cache_lookup.findings_by_bundle:
                if cached_findings is not None:
                    local_cache_hit_count += 1
                    local_findings.extend(cached_findings)
        projection_source = CompactProjectionCacheSource(
            path=path,
            module_name=module_identity.import_name,
            source_signature=source_signature,
            family_cache_dir=parser.collected_family_cache_dir,
            source=source if source is not None else parser.inputs.read_text(path),
            module_identity=module_identity,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            source_semantic_hash=(
                PythonSourceSemanticHash(
                    source_signature,
                    local_semantic_hash,
                )
                if local_semantic_hash is not None
                else None
            ),
        )
        local_detector_types = (
            per_module_detector_types if local_analysis_required else ()
        )
        if local_cache_lookup is not None:
            local_detector_types = detector_bundle_plan.missing_detector_types(
                local_cache_lookup.findings_by_bundle
            )
        return (
            projection_source,
            local_detector_types,
            local_identity,
            local_cache_lookup,
        )

    def _local_wall_share(
        wall_seconds: float, results: Sequence[CompactProjectionBuildResult]
    ) -> float:
        worker_total = sum(result.total_seconds for result in results)
        if not worker_total:
            return 0.0
        worker_local = sum(result.local_analysis_seconds for result in results)
        return wall_seconds * worker_local / worker_total

    source_path_set = {PythonModuleInputs.current().normalized_path(path) for path in source_paths}
    prebuilt_target_sources: dict[Path, CompactProjectionCacheSource] = {}
    report_family_demands: dict[type[CollectedFamily], CollectedFamilyDemand] = {}
    demand_families = projection_manifest.projection_families
    if demand_families and report_scope is not None and report_scope.has_report_filter:
        target_families = projection_manifest.projection_families
        target_slots_by_family: dict[
            type[CollectedFamily],
            list[
                tuple[
                    CompactProjectionCacheSource,
                    EncodedFamilyBatchEntry | tuple[object, ...],
                ]
            ],
        ] = {family: [] for family in target_families}
        target_slot_index: dict[tuple[type[CollectedFamily], Path], int] = {}
        target_entries: list[
            tuple[
                Path,
                CompactProjectionCacheSource,
                tuple[type[IssueDetector], ...],
            ]
        ] = []
        demanded_target_paths: set[Path] = set()
        for root in roots:
            parser = PythonModuleRootParser.for_root(
                root,
                cache_dir=cache_dir,
                use_parse_cache=use_parse_cache,
                source_policy=active_source_policy,
            )
            for path in parser.inputs.paths(root, active_source_policy):
                normalized_path = parser.inputs.normalized_path(path)
                if (
                    normalized_path not in source_path_set
                    or normalized_path in demanded_target_paths
                    or not report_scope.includes_report_path(path)
                ):
                    continue
                demanded_target_paths.add(normalized_path)
                (
                    target_source,
                    target_local_detectors,
                    target_local_identity,
                    target_local_lookup,
                ) = _prepare_source_and_local_lookup(
                    parser,
                    root,
                    path,
                    normalized_path,
                    normalized_path in local_source_path_set,
                )
                prebuilt_target_sources[normalized_path] = target_source
                if target_local_identity is not None and target_local_detectors:
                    if target_local_lookup is None:
                        raise RuntimeError("local cache lookup disappeared")
                    local_identity_by_path[normalized_path] = target_local_identity
                    local_cached_findings_by_path[normalized_path] = (
                        target_local_lookup.findings_by_bundle
                    )
                target_entries.append(
                    (normalized_path, target_source, target_local_detectors)
                )
        StructuralProgress(
            f"Collecting target-scope projections ({len(target_entries)} target modules, {len(target_families)} families)"
        ).publish()
        cache_query_entries: list[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ] = [
            (target_source, cast(type[CollectedFamily[object]], family), "")
            for _norm, target_source, _loc in target_entries
            for family in target_families
        ]
        cached_target_entries = (
            CollectedFamilyCacheContext.load_encoded_batches_for_contexts(
                cache_query_entries
            )
        )
        target_build_requests: list[CompactProjectionBuildRequest] = []
        target_source_by_path: dict[Path, CompactProjectionCacheSource] = {}
        num_target_families = len(target_families)
        for entry_idx, (normalized_path, target_source, target_local_detectors) in enumerate(
            target_entries
        ):
            target_source_by_path[normalized_path] = target_source
            missing_target_families: list[type[CollectedFamily]] = []
            base_offset = entry_idx * num_target_families
            for fam_idx, family in enumerate(target_families):
                cached_entry = cached_target_entries.get(base_offset + fam_idx)
                if cached_entry is not None:
                    target_slots_by_family[family].append(
                        (target_source, cached_entry)
                    )
                else:
                    target_slot_index[family, normalized_path] = len(
                        target_slots_by_family[family]
                    )
                    target_slots_by_family[family].append((target_source, ()))
                    missing_target_families.append(family)
            if missing_target_families or target_local_detectors:
                target_file_size = PythonModuleInputs.current().file_stat(
                    target_source.path
                ).size
                target_build_requests.extend(
                    _split_target_build_requests(
                        source=target_source,
                        missing_families=missing_target_families,
                        config=config,
                        local_detector_types=target_local_detectors,
                        file_size=target_file_size,
                    )
                )
        if target_build_requests:
            target_build_started = perf_counter()
            target_worker_plan = DetectorAnalysisWorkerPlan(
                requested_worker_count=parse_workers,
                work_item_count=len(target_build_requests),
                minimum_auto_work_items=2,
            )
            ordered_target_requests = sorted(
                target_build_requests,
                key=lambda request: (
                    -(
                        PythonModuleInputs.current().file_stat(request.source.path).size
                        * (
                            100
                            if any(
                                family.isolate_build_shard
                                for family in request.missing_families
                            )
                            else max(
                                len(request.missing_families),
                                len(request.local_detector_types),
                                1,
                            )
                        )
                    ),
                    str(request.source.path),
                ),
            )
            target_precomputed_schemas = {
                family: CollectedFamilySchemaIdentity.from_family(family)
                for family in target_families
            }
            with CollectedFamilySchemaIdentity.with_worker_schemas(
                target_precomputed_schemas
            ):
                target_build_results = target_worker_plan.map(
                    build_compact_projection_shard,
                    ordered_target_requests,
                )
            local_analysis_seconds += _local_wall_share(
                perf_counter() - target_build_started,
                target_build_results,
            )
            local_findings_by_path: dict[Path, list[RefactorFinding]] = defaultdict(list)
            for result in target_build_results:
                normalized_path = PythonModuleInputs.current().normalized_path(result.path)
                target_source = target_source_by_path[normalized_path]
                if result.local_findings:
                    local_findings_by_path[normalized_path].extend(result.local_findings)
                    local_findings.extend(result.local_findings)
                for batch in result.projection_batches:
                    batch.add_to(projection_manifest, target_source)
                    if isinstance(batch, CompactFamilyProjectionBatch):
                        slot_pos = target_slot_index.get(
                            (batch.family, normalized_path)
                        )
                        if slot_pos is not None:
                            target_slots_by_family[batch.family][slot_pos] = (
                                target_source,
                                batch.items,
                            )
                        else:
                            target_slots_by_family[batch.family].append(
                                (target_source, batch.items)
                            )
            for normalized_path, local_identity in local_identity_by_path.items():
                cached_findings_by_bundle = local_cached_findings_by_path[
                    normalized_path
                ]
                analysis_cache.store_per_module_detector_bundles(
                    local_identity,
                    detector_bundle_plan.merged_finding_bundles(
                        cached_findings_by_bundle,
                        local_findings_by_path.get(normalized_path, []),
                    ),
                )
        target_projections_by_family: Mapping[
            type[CollectedFamily], tuple[object, ...]
        ] = _DeferredTargetFamilyMap(projection_manifest, target_slots_by_family)
        if missing_global_detector_types:
            context_promotion_by_detector = {
                detector_type: cast(
                    type[CompactModuleProjectionDetectorMixin], detector_type
                ).compact_report_context_can_promote(
                    target_projections_by_family,
                    config,
                )
                for detector_type in missing_global_detector_types
            }
            negative_witness_types = tuple(
                detector_type
                for detector_type in missing_global_detector_types
                if not context_promotion_by_detector[detector_type]
            )
            # A target-only positive must retain the detector because complete
            # context can validate, suppress, or enrich it.  Evaluate only
            # explicit negative witnesses: conservative and positive contracts
            # proceed directly to the existing semantic-cache lookup.
            target_findings_by_detector = (
                _compact_findings_by_detector(
                    negative_witness_types,
                    target_projections_by_family,
                    config,
                )
                if negative_witness_types
                else {}
            )
            missing_global_detector_types = [
                detector_type
                for detector_type in missing_global_detector_types
                if context_promotion_by_detector[detector_type]
                or target_findings_by_detector.get(detector_type)
            ]
            projection_manifest.detector_types = tuple(missing_global_detector_types)
            empty_local_families = frozenset(
                family
                for family in projection_manifest.projection_families
                if (
                    family.focused_report_local_only
                    and not family.has_focused_report_targets(
                        target_projections_by_family[family]
                    )
                )
                or (
                    family.report_presence_predicate is not None
                    and not family.report_presence_predicate(
                        target_projections_by_family[family],
                        config,
                    )
                )
            )
            if empty_local_families:
                missing_global_detector_types = [
                    detector_type
                    for detector_type in missing_global_detector_types
                    if not any(
                        family in empty_local_families
                        for family in cast(
                            type[CompactModuleProjectionDetectorMixin], detector_type
                        ).compact_projection_families()
                    )
                ]
                projection_manifest.detector_types = tuple(
                    missing_global_detector_types
                )
            demand_families = projection_manifest.projection_families
        for family in demand_families:
            overrides_report_demand = any(
                "report_demand" in base.__dict__
                for base in family.__mro__
                if base is not CollectedFamily
            )
            if not overrides_report_demand:
                if family.focused_report_local_only:
                    demand = family.report_demand((), config)
                    if demand is not None:
                        report_family_demands[family] = demand
                    continue
                if family.report_presence_predicate is None:
                    continue
            demand = family.report_demand(
                target_projections_by_family[family],
                config,
            )
            if demand is not None:
                report_family_demands[family] = demand
        if include_semantic_descent_graph:
            # The JSON repository graph is a full-context consumer.  Its exact
            # compact authority needs every semantic presentation and complete
            # class supplement, not the report-focused detector views.
            report_family_demands.pop(CompactSemanticModuleProjectionFamily, None)
            report_family_demands.pop(CompactModuleClassProjectionFamily, None)
        class_consumers = tuple(
            detector_type
            for detector_type in missing_global_detector_types
            if CompactModuleClassProjectionFamily
            in cast(
                type[CompactModuleProjectionDetectorMixin], detector_type
            ).compact_projection_families()
        )
        class_demand = report_family_demands.get(CompactModuleClassProjectionFamily)
        if (
            class_consumers
            and class_demand is not None
            and all(
                detector_type.compact_report_class_header_core_safe
                for detector_type in class_consumers
            )
        ):
            report_family_demands[CompactModuleClassProjectionFamily] = (
                class_demand.with_header_core_only()
            )
    projection_manifest.family_demands = report_family_demands
    projection_manifest.report_scope = report_scope
    context_excluded_families = frozenset(
        family
        for family, demand in report_family_demands.items()
        if not family.report_demand_includes_context(demand)
    )
    active_context_families = tuple(
        family
        for family in projection_manifest.projection_families
        if family not in context_excluded_families
    )
    use_two_phase_focused_scope = bool(
        report_scope is not None
        and report_scope.has_report_filter
        and CompactModuleClassProjectionFamily in active_context_families
        and missing_global_detector_types
    )
    build_requests: list[CompactProjectionBuildRequest] = []
    pending_sources_raw: list[
        tuple[
            CompactProjectionCacheSource,
            tuple[type[IssueDetector], ...],
            bool,
        ]
    ] = []
    streamed_paths: set[Path] = set()
    for root in roots:
        parser = PythonModuleRootParser.for_root(
            root,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            source_policy=active_source_policy,
        )
        for path in parser.inputs.paths(root, active_source_policy):
            normalized_path = parser.inputs.normalized_path(path)
            if (
                normalized_path not in source_path_set
                or normalized_path in streamed_paths
            ):
                continue
            streamed_paths.add(normalized_path)
            prebuilt_source = prebuilt_target_sources.get(normalized_path)
            if prebuilt_source is not None:
                if projection_manifest.projection_families:
                    projection_manifest.add_source(prebuilt_source)
                continue
            include_local_findings = normalized_path in local_source_path_set
            if (
                not projection_manifest.projection_families
                and not include_local_findings
            ):
                continue
            (
                projection_source,
                local_detector_types,
                local_identity,
                local_cache_lookup,
            ) = _prepare_source_and_local_lookup(
                parser,
                root,
                path,
                normalized_path,
                include_local_findings,
            )
            if projection_manifest.projection_families:
                projection_manifest.add_source(projection_source)
            if (
                not include_local_findings
                and not active_context_families
                and not local_detector_types
            ):
                continue
            if local_identity is not None and local_detector_types:
                if local_cache_lookup is None:
                    raise RuntimeError("local cache lookup disappeared")
                local_identity_by_path[normalized_path] = local_identity
                local_cached_findings_by_path[normalized_path] = (
                    local_cache_lookup.findings_by_bundle
                )
            pending_sources_raw.append(
                (
                    projection_source,
                    local_detector_types,
                    include_local_findings,
                )
            )

    already_built_context_families: set[type[CollectedFamily]] = set()
    if use_two_phase_focused_scope and projection_manifest.sources:
        required_family_set = frozenset(projection_manifest.required_families)
        consumers_by_family: dict[type[CollectedFamily], list[type[IssueDetector]]] = {}
        for detector_type in missing_global_detector_types:
            for family in cast(
                type[CompactModuleProjectionDetectorMixin], detector_type
            ).compact_projection_families():
                consumers_by_family.setdefault(family, []).append(detector_type)
        overriding_detectors = frozenset(
            detector_type
            for detector_type in missing_global_detector_types
            if any(
                "focused_context_modules_by_family" in base.__dict__
                for base in detector_type.__mro__
                if base is not IssueDetector
            )
        )
        phase1_families = tuple(
            family
            for family in active_context_families
            if family is CompactModuleClassProjectionFamily
            or family.focused_report_always_full_context
            or family in required_family_set
            or (
                (existing_demand := report_family_demands.get(family)) is not None
                and not isinstance(
                    existing_demand,
                    (CollectedFamilyModuleSubsetDemand, CollectedFamilyPresenceDemand),
                )
            )
            or not consumers_by_family.get(family)
            or any(
                consumer not in overriding_detectors
                for consumer in consumers_by_family[family]
            )
        )
        phase1_context_sources = tuple(
            src
            for src, _ld, inc_local in pending_sources_raw
            if not inc_local
        )
        if phase1_context_sources:
            phase1_pending_sources: list[
                tuple[CompactProjectionCacheSource, tuple[type[CollectedFamily], ...]]
            ] = []
            for src in phase1_context_sources:
                src_phase1_families = tuple(
                    family
                    for family in phase1_families
                    if (
                        (demand := report_family_demands.get(family)) is None
                        or demand.includes_context_module(src.module_name)
                    )
                )
                if src_phase1_families:
                    phase1_pending_sources.append((src, src_phase1_families))
            phase1_entries: list[
                tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
            ] = []
            phase1_entry_indices: list[list[tuple[int, int | None]]] = []
            for src, src_phase1_families in phase1_pending_sources:
                fam_indices: list[tuple[int, int | None]] = []
                for family in src_phase1_families:
                    demand = report_family_demands.get(family)
                    demand_sig = (
                        ""
                        if demand is None or demand.uses_base_cache_entries
                        else projection_manifest._demand_signature(family)
                    )
                    p_idx = len(phase1_entries)
                    phase1_entries.append(
                        (src, cast(type[CollectedFamily[object]], family), demand_sig)
                    )
                    b_idx: int | None = None
                    if demand_sig:
                        b_idx = len(phase1_entries)
                        phase1_entries.append(
                            (src, cast(type[CollectedFamily[object]], family), "")
                        )
                    fam_indices.append((p_idx, b_idx))
                phase1_entry_indices.append(fam_indices)
            phase1_existing = (
                CollectedFamilyCacheContext.existing_entries_for_contexts(
                    phase1_entries
                )
                if phase1_entries
                else set()
            )
            phase1_build_requests: list[CompactProjectionBuildRequest] = []
            for (src, src_phase1_families), fam_indices in zip(
                phase1_pending_sources, phase1_entry_indices, strict=True
            ):
                missing_phase1 = tuple(
                    family
                    for family, (p_idx, b_idx) in zip(
                        src_phase1_families, fam_indices, strict=True
                    )
                    if p_idx not in phase1_existing
                    and (b_idx is None or b_idx not in phase1_existing)
                )
                if not missing_phase1:
                    continue
                phase1_build_requests.append(
                    CompactProjectionBuildRequest(
                        source=src,
                        missing_families=missing_phase1,
                        config=config,
                        local_detector_types=(),
                        family_demands=tuple(
                            (family, report_family_demands[family])
                            for family in missing_phase1
                            if family in report_family_demands
                            and not report_family_demands[family].uses_base_cache_entries
                        ),
                        family_demand_signatures=tuple(
                            (family, projection_manifest._demand_signature(family))
                            for family in missing_phase1
                            if family in report_family_demands
                            and not report_family_demands[family].uses_base_cache_entries
                        ),
                        bundle_families=src_phase1_families,
                    )
                )
            if phase1_build_requests:
                phase1_worker_plan = DetectorAnalysisWorkerPlan(
                    requested_worker_count=parse_workers,
                    work_item_count=len(phase1_build_requests),
                    minimum_auto_work_items=2,
                )
                ordered_phase1_requests = sorted(
                    phase1_build_requests,
                    key=lambda request: (
                        -PythonModuleInputs.current().file_stat(request.source.path).size,
                        str(request.source.path),
                    ),
                )
                StructuralProgress(
                    f"Building base context projections for {len(phase1_build_requests)}/{len(phase1_context_sources)} modules ({len(phase1_families)} families)"
                ).publish()
                phase1_schemas = {
                    cast(type[CollectedFamily[object]], family): (
                        CollectedFamilySchemaIdentity.from_family(family)
                    )
                    for family in phase1_families
                }
                with CollectedFamilySchemaIdentity.with_worker_schemas(phase1_schemas):
                    phase1_results = phase1_worker_plan.map(
                        build_compact_projection_shard,
                        ordered_phase1_requests,
                    )
                phase1_source_by_path = {
                    PythonModuleInputs.current().normalized_path(request.source.path): request.source
                    for request in phase1_build_requests
                }
                for result in phase1_results:
                    normalized_path = PythonModuleInputs.current().normalized_path(
                        result.path
                    )
                    p1_source = phase1_source_by_path[normalized_path]
                    for batch in result.projection_batches:
                        batch.add_to(projection_manifest, p1_source)
        already_built_context_families.update(phase1_families)
        class_sequence = projection_manifest.deferred_projections_for_family(
            CompactModuleClassProjectionFamily,
            derive_content_identity=False,
        )
        class_projections = tuple(
            cast(Sequence[CompactModuleClassProjection], class_sequence)
        )
        class_index = build_compact_class_family_index(class_projections)
        projection_manifest._preloaded_families[
            CompactModuleClassProjectionFamily
        ] = class_sequence
        projection_manifest._preloaded_class_index = class_index

        target_module_names = frozenset(
            source.module_name for source in prebuilt_target_sources.values()
        )
        target_file_paths = frozenset(
            source.resolved_path_text for source in prebuilt_target_sources.values()
        )
        sources_by_mod = {
            source.module_name: source.source
            for source in projection_manifest.sources
        }
        file_path_by_mod = {
            source.module_name: source.resolved_path_text
            for source in projection_manifest.sources
        }
        scope_context = FocusedCompactScopeContext(
            class_index=class_index,
            class_projections=class_projections,
            target_module_names=target_module_names,
            target_file_paths=target_file_paths,
            sources_by_mod=sources_by_mod,
            file_path_by_mod=file_path_by_mod,
            target_items_by_family=target_projections_by_family,
            config=config,
            roots=roots,
        )
        surviving_detectors: list[type[IssueDetector]] = []
        full_context_families: set[type[CollectedFamily]] = set()
        subset_modules_by_family: dict[type[CollectedFamily], set[str]] = {}
        for detector_type in missing_global_detector_types:
            narrowing = detector_type.focused_context_modules_by_family(scope_context)
            if narrowing is not None and len(narrowing) == 0:
                continue
            surviving_detectors.append(detector_type)
            for family in cast(
                type[CompactModuleProjectionDetectorMixin], detector_type
            ).compact_projection_families():
                if family is CompactModuleClassProjectionFamily:
                    continue
                req_mods = None if narrowing is None else narrowing.get(family, None)
                if req_mods is None:
                    full_context_families.add(family)
                else:
                    subset_modules_by_family.setdefault(family, set()).update(req_mods)
        missing_global_detector_types = surviving_detectors
        projection_manifest.detector_types = tuple(missing_global_detector_types)
        active_context_families = tuple(
            family
            for family in projection_manifest.projection_families
            if family not in context_excluded_families
        )
        for family in active_context_families:
            if (
                family is CompactModuleClassProjectionFamily
                or family in required_family_set
                or family in full_context_families
                or family not in subset_modules_by_family
            ):
                continue
            existing_demand = report_family_demands.get(family)
            if existing_demand is not None and not isinstance(
                existing_demand,
                (CollectedFamilyModuleSubsetDemand, CollectedFamilyPresenceDemand),
            ):
                continue
            report_family_demands[family] = CollectedFamilyModuleSubsetDemand(
                included_module_names=(
                    frozenset(subset_modules_by_family[family]) | target_module_names
                )
            )
            projection_manifest._projection_signatures_by_family.pop(family, None)
            projection_manifest._missing_fast_projection_signatures.discard(family)

    remaining_active_context_families = tuple(
        family
        for family in active_context_families
        if family not in already_built_context_families
    )
    pending_existence_sources: list[
        tuple[
            CompactProjectionCacheSource,
            tuple[type[CollectedFamily], ...],
            tuple[type[IssueDetector], ...],
            bool,
        ]
    ] = []
    for projection_source, local_detector_types, include_local_findings in pending_sources_raw:
        if include_local_findings:
            candidate_families = projection_manifest.projection_families
        else:
            candidate_families = tuple(
                family
                for family in remaining_active_context_families
                if (
                    (demand := report_family_demands.get(family)) is None
                    or demand.includes_context_module(projection_source.module_name)
                )
            )
        if not candidate_families and not local_detector_types:
            continue
        pending_existence_sources.append(
            (
                projection_source,
                candidate_families,
                local_detector_types,
                include_local_findings,
            )
        )

    if pending_existence_sources:
        existence_entries: list[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ] = []
        source_family_entry_indices: list[list[tuple[int, int | None]]] = []
        for (
            projection_source,
            candidate_families,
            _local_detectors,
            include_local_findings,
        ) in pending_existence_sources:
            family_indices: list[tuple[int, int | None]] = []
            for family in candidate_families:
                demand = report_family_demands.get(family)
                demand_sig = (
                    ""
                    if include_local_findings
                    or demand is None
                    or demand.uses_base_cache_entries
                    else projection_manifest._demand_signature(family)
                )
                primary_idx = len(existence_entries)
                existence_entries.append(
                    (
                        projection_source,
                        cast(type[CollectedFamily[object]], family),
                        demand_sig,
                    )
                )
                base_idx: int | None = None
                if demand_sig:
                    base_idx = len(existence_entries)
                    existence_entries.append(
                        (
                            projection_source,
                            cast(type[CollectedFamily[object]], family),
                            "",
                        )
                    )
                family_indices.append((primary_idx, base_idx))
            source_family_entry_indices.append(family_indices)
        existing_indices = (
            CollectedFamilyCacheContext.existing_entries_for_contexts(existence_entries)
            if existence_entries
            else set()
        )
        for (
            projection_source,
            candidate_families,
            local_detector_types,
            include_local_findings,
        ), family_indices in zip(
            pending_existence_sources, source_family_entry_indices, strict=True
        ):
            missing_families = tuple(
                family
                for family, (primary_idx, base_idx) in zip(
                    candidate_families, family_indices, strict=True
                )
                if primary_idx not in existing_indices
                and (base_idx is None or base_idx not in existing_indices)
            )
            if not missing_families and not local_detector_types:
                continue
            build_requests.append(
                CompactProjectionBuildRequest(
                    source=projection_source,
                    missing_families=missing_families,
                    config=config,
                    local_detector_types=local_detector_types,
                    family_demands=(
                        ()
                        if include_local_findings
                        else tuple(
                            (family, report_family_demands[family])
                            for family in missing_families
                            if family in report_family_demands
                            and not report_family_demands[family].uses_base_cache_entries
                        )
                    ),
                    family_demand_signatures=(
                        ()
                        if include_local_findings
                        else tuple(
                            (family, projection_manifest._demand_signature(family))
                            for family in missing_families
                            if family in report_family_demands
                            and not report_family_demands[family].uses_base_cache_entries
                        )
                    ),
                    bundle_families=candidate_families,
                )
            )

    if source_signature_cache is not None:
        source_signature_cache.store_if_dirty()

    build_results: list[CompactProjectionBuildResult] = []
    if build_requests:
        build_started = perf_counter()
        worker_plan = DetectorAnalysisWorkerPlan(
            requested_worker_count=parse_workers,
            work_item_count=len(build_requests),
            minimum_auto_work_items=2,
        )
        ordered_build_requests = sorted(
            build_requests,
            key=lambda request: (
                -PythonModuleInputs.current().file_stat(request.source.path).size,
                str(request.source.path),
            ),
        )
        scan_deadline_checkpoint("compact_projection_build")
        StructuralProgress(
            f"Building compact projections for {len(build_requests)}/{len(projection_manifest.sources) or len(build_requests)} modules ({len(remaining_active_context_families)} context families)"
        ).publish()
        precomputed_schemas = {
            family: CollectedFamilySchemaIdentity.from_family(family)
            for family in projection_manifest.projection_families
        }
        with CollectedFamilySchemaIdentity.with_worker_schemas(precomputed_schemas):
            build_results = worker_plan.map(
                build_compact_projection_shard,
                ordered_build_requests,
            )
        local_analysis_seconds += _local_wall_share(
            perf_counter() - build_started,
            build_results,
        )

    source_by_path = {
        PythonModuleInputs.current().normalized_path(request.source.path): request.source for request in build_requests
    }
    for result in build_results:
        normalized_path = PythonModuleInputs.current().normalized_path(result.path)
        projection_source = source_by_path[normalized_path]
        local_identity = local_identity_by_path.get(normalized_path)
        module_findings = list(result.local_findings)
        local_findings.extend(module_findings)
        if local_identity is not None:
            cached_findings_by_bundle = local_cached_findings_by_path[normalized_path]
            analysis_cache.store_per_module_detector_bundles(
                local_identity,
                detector_bundle_plan.merged_finding_bundles(
                    cached_findings_by_bundle,
                    module_findings,
                ),
            )
        for batch in result.projection_batches:
            batch.add_to(projection_manifest, projection_source)
    if len(build_results) >= 64:
        gc.collect()
    preparation_seconds = perf_counter() - started - local_analysis_seconds
    join_started = perf_counter()

    projection_identity_by_detector: dict[
        type[IssueDetector], GlobalDetectorAnalysisCacheIdentity
    ] = {}

    projection_source_paths = tuple(
        checkout_relative_path(source.path, roots)
        for source in projection_manifest.sources
    )

    def projection_cache_identity(
        detector_type: type[IssueDetector],
        family_signatures: tuple[tuple[str, str, str], ...],
    ) -> GlobalDetectorAnalysisCacheIdentity:
        semantic_context_signature = hashlib.blake2s(
            repr(
                (
                    "compact-projection-context-v2",
                    projection_source_paths,
                    family_signatures,
                )
            ).encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        return GlobalDetectorAnalysisCacheIdentity.from_global_context(
            config,
            detector_type,
            semantic_context_signature,
            roots,
        )

    if aggregate_lookup.status.can_reuse_findings:
        projection_manifest.preload_fast_projection_signatures(
            projection_manifest.projection_families
        )
        fast_missing_global_detector_types: list[type[IssueDetector]] = []
        for detector_type in missing_global_detector_types:
            compact_type = cast(
                type[CompactModuleProjectionDetectorMixin],
                detector_type,
            )
            fast_family_signatures: list[tuple[str, str, str]] = []
            for family in compact_type.compact_projection_families():
                signature = projection_manifest.fast_projection_signature(family)
                if signature is None:
                    break
                fast_family_signatures.append(
                    (family.__module__, family.__qualname__, signature)
                )
            else:
                identity = projection_cache_identity(
                    detector_type,
                    tuple(fast_family_signatures),
                )
                projection_identity_by_detector[detector_type] = identity
                lookup = analysis_cache.load(identity)
                if lookup.status.is_hit:
                    global_cache_hit_count += 1
                    extend_report_findings(lookup.findings)
                    continue
            fast_missing_global_detector_types.append(detector_type)
        missing_global_detector_types = fast_missing_global_detector_types
    projection_manifest.detector_types = tuple(missing_global_detector_types)

    if missing_global_detector_types:
        StructuralProgress(
            f"Running {len(missing_global_detector_types)} global detectors across {len(projection_manifest.sources)} modules"
        ).publish()

        def filter_projection_cached_detector_types(
            candidate_types: tuple[type[IssueDetector], ...],
            projections_by_family: CompactProjectionGroups,
        ) -> tuple[type[IssueDetector], ...]:
            del projections_by_family
            nonlocal global_cache_hit_count
            missing_types: list[type[IssueDetector]] = []
            for detector_type in candidate_types:
                if detector_type in projection_identity_by_detector:
                    missing_types.append(detector_type)
                    continue
                compact_type = cast(
                    type[CompactModuleProjectionDetectorMixin],
                    detector_type,
                )
                family_signatures = tuple(
                    (
                        family.__module__,
                        family.__qualname__,
                        projection_manifest.projection_signature(family),
                    )
                    for family in compact_type.compact_projection_families()
                )
                identity = projection_cache_identity(
                    detector_type,
                    family_signatures,
                )
                projection_identity_by_detector[detector_type] = identity
                lookup = analysis_cache.load(identity)
                if lookup.status.is_hit:
                    global_cache_hit_count += 1
                    extend_report_findings(lookup.findings)
                else:
                    missing_types.append(detector_type)
            return tuple(missing_types)

        def consume_global_detector_stream(
            detector_type: type[IssueDetector],
            detector_findings: CompactFindingStream,
        ) -> None:
            detector_identity = projection_identity_by_detector.get(
                detector_type,
                global_identity_by_detector[detector_type],
            )

            def observed_chunks() -> Iterable[tuple[RefactorFinding, ...]]:
                for chunk in detector_findings.chunks:
                    global_findings.extend(
                        finding
                        for finding in chunk
                        if finding_is_in_report_scope(finding)
                    )
                    yield chunk

            analysis_cache.store_chunks(
                detector_identity,
                detector_findings.finding_count,
                observed_chunks(),
            )

        def consume_global_detector_findings(
            detector_type: type[IssueDetector],
            detector_findings: Iterable[RefactorFinding],
        ) -> None:
            detector_identity = projection_identity_by_detector.get(
                detector_type,
                global_identity_by_detector[detector_type],
            )
            retained_findings = list(detector_findings)
            analysis_cache.store(detector_identity, retained_findings)
            extend_report_findings(retained_findings)

        projection_manifest.findings_by_detector(
            config,
            finding_consumer=consume_global_detector_findings,
            stream_consumer=consume_global_detector_stream,
            detector_type_filter=(
                filter_projection_cached_detector_types
                if aggregate_lookup.status.can_reuse_findings
                else None
            ),
            retain_findings=False,
            worker_count=parse_workers,
        )
    findings = (
        list(aggregate_lookup.findings)
        if aggregate_lookup.status.is_hit
        else sort(
            [
                *local_findings,
                *global_findings,
            ]
        )
    )
    if report_scope is not None and report_scope.has_report_filter:
        findings = report_scope.filter_findings(findings)
    semantic_descent_graph: SemanticDescentGraphHolding = NO_HELD_GRAPH
    if include_semantic_descent_graph:
        semantic_descent_graph = HeldSemanticDescentGraph(
            build_compact_semantic_descent_graph(
                cast(
                    Sequence[CompactSemanticModuleProjection],
                    projection_manifest.projections_for_family(
                        CompactSemanticModuleProjectionFamily
                    ),
                ),
                cast(
                    Sequence[CompactModuleClassProjection],
                    projection_manifest.projections_for_family(
                        CompactModuleClassProjectionFamily
                    ),
                ),
            )
        )
    analysis_seconds = local_analysis_seconds + perf_counter() - join_started
    projection_manifest.store_content_signature_indexes()
    analysis_cache.store(cache_identity, findings)
    cache_status = aggregate_lookup.status.after_analysis(
        local_cache_hit_count + global_cache_hit_count
    )
    return CompactPathAnalysisResult(
        findings=findings,
        cache_status=cache_status,
        cache_identity=cache_identity,
        preparation_seconds=preparation_seconds,
        analysis_seconds=analysis_seconds,
        projection_count=projection_manifest.projection_count,
        semantic_descent_graph=semantic_descent_graph,
    )


@dataclass(frozen=True)
class EvidenceLocalPartialDetectorSelection:
    """Detector families valid for changed-module reruns in partial cache mode."""

    rerun_detector_family: tuple[type[IssueDetector], ...]

    @classmethod
    def from_detector_types(
        cls,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> EvidenceLocalPartialDetectorSelection:
        partition = DetectorTypePartition(detector_types)
        graph_detector_types = tuple(
            detector_type
            for detector_type in partition.detector_types_for(
                DetectorCacheGranularity.CONTEXTUAL_GLOBAL
            )
            if issubclass(detector_type, SemanticDescentGraphIssueDetector)
        )
        return cls(
            (
                *partition.detector_types_for(DetectorCacheGranularity.PER_MODULE),
                *graph_detector_types,
            )
        )


def sort(
    findings: Iterable[RefactorFinding],
) -> list[RefactorFinding]:
    return list(
        numbered(
            sorted(findings, key=sort_key)
        )
    )

def numbered(ordered: Iterable[RefactorFinding]) -> Iterator[RefactorFinding]:
    """Give distinct findings that share one identity their source-order occurrence.

    Twins share a detector, summary and evidence symbols, so they always sort
    into the same list; renumbering a numbered list gives the same numbers.
    """

    twins: defaultdict[str, list[RefactorFinding]] = defaultdict(list)
    for finding in ordered:
        unnumbered = finding if not finding.occurrence else replace(finding, occurrence=0)
        siblings = twins[unnumbered.stable_id]
        if unnumbered not in siblings:
            siblings.append(unnumbered)
        occurrence = siblings.index(unnumbered)
        yield (
            finding
            if occurrence == finding.occurrence
            else replace(finding, occurrence=occurrence)
        )

def sort_key(
    finding: RefactorFinding,
) -> tuple[tuple[tuple[str, int, str], ...], str, int, str, str]:
    return (
        tuple(
            (
                location.file_path,
                location.line,
                location.symbol or "",
            )
            for location in finding.evidence
        ),
        finding.detector_id,
        finding.pattern_id.value,
        finding.title,
        finding.summary,
    )


def changed_source_path_authority_paths(
    current_identity: AnalysisCacheIdentity,
    previous_identity: AnalysisCacheIdentity,
) -> frozenset[str]:
    previous_hashes = {
        source_file.path: source_file.source_hash
        for source_file in previous_identity.source_files
    }
    current_hashes = {
        source_file.path: source_file.source_hash
        for source_file in current_identity.source_files
    }
    all_paths = previous_hashes.keys() | current_hashes.keys()
    return frozenset(
        resolved_source_path_text(
            absolute_checkout_path(
                path,
                current_identity.presentation_roots,
            )
        )
        for path in all_paths
        if previous_hashes.get(path) != current_hashes.get(path)
    )


@dataclass(frozen=True)
class EvidenceLocalFindingReuseAuthority:
    """Reuse cached findings whose evidence does not touch changed files."""

    rerun_detector_types: tuple[type[IssueDetector], ...] = ()

    @property
    def rerun_detector_ids(self) -> frozenset[str]:
        return frozenset(
            detector_id
            for detector_type in self.rerun_detector_types
            for detector_id in (detector_type.effective_detector_id(),)
            if detector_id is not None
        )

    @staticmethod
    def finding_touches_any_path(
        finding: RefactorFinding,
        paths: frozenset[str],
    ) -> bool:
        return any(
            resolved_source_path_text(evidence.file_path) in paths
            for evidence in finding.evidence
        )

    @classmethod
    def unchanged_findings(
        cls,
        findings: Iterable[RefactorFinding],
        changed_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            finding
            for finding in findings
            if not cls.finding_touches_any_path(finding, changed_paths)
        ]

    def retained_changed_findings(
        self,
        findings: Iterable[RefactorFinding],
        changed_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        del findings, changed_paths
        return []

    @staticmethod
    def changed_findings(
        findings: Iterable[RefactorFinding],
        changed_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            finding
            for finding in findings
            if EvidenceLocalFindingReuseAuthority.finding_touches_any_path(
                finding,
                changed_paths,
            )
        ]


def analyze_modules(
    modules: ParsedModuleSet,
    config: DetectorConfig | None = None,
    *,
    analysis_workers: int = 1,
    semantic_descent_source: SemanticDescentGraphAnalysisSource | None = None,
) -> list[RefactorFinding]:
    """Run all registered detectors against parsed modules."""

    config = config or DetectorConfig()
    detector_types = default_detector_types_for_analysis()
    return analyze_detector_types(
        modules,
        config,
        detector_types=detector_types,
        analysis_workers=analysis_workers,
        semantic_descent_source=semantic_descent_source,
    )


@ScanCache.scope()
def analyze_detector_types(
    modules: ParsedModuleSet,
    config: DetectorConfig,
    *,
    detector_types: tuple[type[IssueDetector], ...],
    analysis_workers: int = 1,
    semantic_descent_source: SemanticDescentGraphAnalysisSource | None = None,
    detector_type_minimum_auto_work_items: int = 64,
) -> list[RefactorFinding]:
    """Run selected detector classes against parsed modules."""

    detector_types = config.selected_detector_types(detector_types)
    graph_detector_types = tuple(
        detector_type
        for detector_type in detector_types
        if issubclass(detector_type, SemanticDescentGraphIssueDetector)
    )
    non_graph_detector_types = tuple(
        detector_type
        for detector_type in detector_types
        if not issubclass(detector_type, SemanticDescentGraphIssueDetector)
    )
    findings: list[RefactorFinding] = []
    with suspend_cyclic_gc():
        if non_graph_detector_types:
            findings.extend(
                DetectorTypeShardRunner.from_modules(
                    modules=modules,
                    config=config,
                    detector_types=non_graph_detector_types,
                    analysis_workers=analysis_workers,
                    minimum_auto_work_items=detector_type_minimum_auto_work_items,
                ).sorted_findings()
            )
        if graph_detector_types:
            graph_source = semantic_descent_source or SemanticDescentGraphAnalysisSource()
            graph = graph_source.graph_for_modules(modules)
            for detector_type in graph_detector_types:
                detector = detector_type()
                findings.extend(
                    detector._collect_findings_from_graph(graph, modules, config)
                )
    return sort(findings)


@dataclass(frozen=True)
class SemanticDescentGraphCacheContext:
    """Nominal cache context for repository semantic-descent graphs."""

    storage_root: Path | None = None
    analysis_cache_dir: Path | None = None
    roots: tuple[Path, ...] = ()
    source_policy: PythonSourcePathPolicy | None = None
    use_cache: bool = True
    _loaded_graphs_by_token: dict[str, SemanticDescentGraph] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def from_parse_cache(
        cls,
        roots: tuple[Path, ...],
        parse_cache: ParseCacheDirectory,
        source_policy: PythonSourcePathPolicy | None,
    ) -> SemanticDescentGraphCacheContext:
        return cls(
            storage_root=parse_cache.semantic_descent_cache_dir,
            analysis_cache_dir=parse_cache.analysis_cache_dir,
            roots=roots,
            source_policy=source_policy,
            use_cache=parse_cache.use_parse_cache,
        )

    def cached_graph(self) -> SemanticDescentGraph | None:
        cache = self.graph_cache()
        if cache is None or not self.roots:
            return None
        identity = self.root_identity()
        cached_graph = self._loaded_graphs_by_token.get(identity.cache_token)
        if cached_graph is not None:
            return cached_graph
        lookup = cache.load(identity)
        cached_graph = lookup.graph
        if cached_graph is not None:
            self._loaded_graphs_by_token[identity.cache_token] = cached_graph
            return cached_graph
        return None

    def latest_graph(self) -> SemanticDescentGraph | None:
        cache = self.graph_cache()
        if cache is None or not self.roots:
            return None
        current_identity = self.root_identity()
        lookup = cache.load_incremental_predecessor(current_identity)
        return lookup.predecessor_graph(current_identity, self._loaded_graphs_by_token)

    def held_graph(self) -> SemanticDescentGraphHolding:
        """The exact graph this context's cache holds for its roots."""
        return SemanticDescentGraphHolding.of(self.cached_graph())

    def latest_held_graph(self) -> SemanticDescentGraphHolding:
        """The latest overlay-capable predecessor graph the cache holds."""
        return SemanticDescentGraphHolding.of(self.latest_graph())

    def store_exact_graph(self, graph: SemanticDescentGraph) -> None:
        """Publish one exact graph without claiming incremental overlay support."""

        cache = self.graph_cache()
        if cache is None or not self.roots:
            return
        identity = self.root_identity()
        cache.store(identity, graph)
        self._loaded_graphs_by_token[identity.cache_token] = graph

    def graph_for_modules(self, modules: ParsedModuleSet) -> SemanticDescentGraph:
        cached_graph = self.cached_graph()
        if cached_graph is not None:
            return cached_graph
        cache = self.graph_cache()
        if cache is None:
            return build_semantic_descent_graph(modules, use_cache=False)
        identity = SemanticDescentGraphCacheIdentity.from_modules(
            modules,
            roots=self.roots,
        )
        module_cache_graph = cache.load(identity).graph
        if module_cache_graph is not None:
            return module_cache_graph
        latest_lookup = cache.load_incremental_predecessor(identity)
        overlaid_graph = latest_lookup.overlay_for_modules(
            modules,
            self.roots,
            identity,
            cache,
            self._loaded_graphs_by_token,
        )
        if overlaid_graph is not None:
            return overlaid_graph
        graph = build_semantic_descent_graph(modules, use_cache=False)
        cache.store(identity, graph)
        self._loaded_graphs_by_token[identity.cache_token] = graph
        return graph

    def graph_cache(self) -> SemanticDescentGraphCache | None:
        if not self.use_cache or self.storage_root is None:
            return None
        return SemanticDescentGraphCache(self.storage_root)

    def root_identity(self) -> SemanticDescentGraphCacheIdentity:
        source_signature_cache = (
            AnalysisFindingCache(self.analysis_cache_dir).source_signature_cache()
            if self.use_cache and self.analysis_cache_dir is not None
            else None
        )
        if source_signature_cache is None:
            return SemanticDescentGraphCacheIdentity.from_roots(
                self.roots,
                source_policy=self.source_policy,
            )
        try:
            return SemanticDescentGraphCacheIdentity.from_roots(
                self.roots,
                source_policy=self.source_policy,
                source_hash_for_path=lambda path: source_signature_cache.source_file_signature(
                    path
                ).source_hash,
            )
        finally:
            source_signature_cache.store_if_dirty()


@dataclass(frozen=True)
class SemanticDescentGraphAnalysisSource:
    """Authority for semantic-descent graph context during detector execution."""

    cached_graph: SemanticDescentGraph | None = None
    cache_context: SemanticDescentGraphCacheContext = field(
        default_factory=SemanticDescentGraphCacheContext
    )

    def graph_for_modules(self, modules: ParsedModuleSet) -> SemanticDescentGraph:
        if self.cached_graph is not None:
            return self.cached_graph.overlay_modules(
                tuple(modules), tuple(modules)
            )
        return self.cache_context.graph_for_modules(modules)

    def with_latest_cached_graph(self) -> SemanticDescentGraphAnalysisSource:
        if self.cached_graph is not None:
            return self
        cached_graph = self.cache_context.latest_graph()
        if cached_graph is None:
            return self
        return type(self)(
            cached_graph=cached_graph,
            cache_context=self.cache_context,
        )


FastCacheAnswerT = TypeVar("FastCacheAnswerT")


class FastCacheQuestion(ABC, Generic[FastCacheAnswerT]):
    """A consumer's work on what the fast cache path served, one arm per answer."""

    @abstractmethod
    def exact(self, result: ExactCacheHit) -> FastCacheAnswerT:
        raise NotImplementedError

    @abstractmethod
    def partial(self, result: PartialCacheReuse) -> FastCacheAnswerT:
        raise NotImplementedError

    @abstractmethod
    def miss(self) -> FastCacheAnswerT:
        raise NotImplementedError


class FastCacheAnswer(ABC):
    """What the persistent cache serves for a path request before any parsing."""

    @abstractmethod
    def answer(
        self, question: FastCacheQuestion[FastCacheAnswerT]
    ) -> FastCacheAnswerT:
        raise NotImplementedError


@dataclass(frozen=True)
class ReusedCacheResult(FastCacheAnswer):
    """Findings the cache serves for the request whose identity it validated."""

    cache_status: ClassVar[type[AnalysisCacheStatus]]

    findings: list[RefactorFinding]
    cache_identity: AnalysisCacheIdentity
    semantic_descent_graph: SemanticDescentGraphHolding = NO_HELD_GRAPH


@dataclass(frozen=True)
class ExactCacheHit(ReusedCacheResult):
    """The cache holds this exact request's findings."""

    cache_status = Hit

    def answer(
        self, question: FastCacheQuestion[FastCacheAnswerT]
    ) -> FastCacheAnswerT:
        return question.exact(self)


@dataclass(frozen=True)
class PartialCacheReuse(ReusedCacheResult):
    """Previous findings reused where no changed path touched their evidence."""

    cache_status = Partial

    def answer(
        self, question: FastCacheQuestion[FastCacheAnswerT]
    ) -> FastCacheAnswerT:
        return question.partial(self)


class FastCacheMiss(FastCacheAnswer):
    """The cache serves nothing for this request: its consumer analyses it."""

    def answer(
        self, question: FastCacheQuestion[FastCacheAnswerT]
    ) -> FastCacheAnswerT:
        return question.miss()


FAST_CACHE_MISS = FastCacheMiss()


class NoGraphDemand(SemanticDescentGraphDemand):
    """The consumer reads no graph: a reused result is served as it is."""

    def serve(self, result: ReusedCacheResult) -> FastCacheAnswer:
        return result


NO_GRAPH_DEMAND = NoGraphDemand()


@dataclass(frozen=True)
class CachedGraphDemand(SemanticDescentGraphDemand):
    """The consumer reads the graph: serve only with the cached exact graph,
    else with `fallback`; without either the request is a miss."""

    cache_context: SemanticDescentGraphCacheContext
    fallback: SemanticDescentGraphHolding

    def serve(self, result: ReusedCacheResult) -> FastCacheAnswer:
        return self.cache_context.held_graph().or_else(self.fallback).serve(result)


class LoadedAnalysisCache(ABC):
    """What the persistent cache holds for a request, before any reuse policy."""

    @property
    @abstractmethod
    def cached_result(self) -> CachedAnalysisResult:
        """The holding as the cache-resolution authority consumes it."""
        raise NotImplementedError

    def fast_answer(self, authority: FastCachedPathAnalysisAuthority) -> FastCacheAnswer:
        """What the fast path serves from this holding under `authority`'s policy."""
        del authority
        return FAST_CACHE_MISS


class DisabledAnalysisCache(LoadedAnalysisCache):
    """No cache directory: nothing is held and no identity is computed."""

    @property
    def cached_result(self) -> CachedAnalysisResult:
        return UnpersistedAnalysisResult([])


DISABLED_ANALYSIS_CACHE = DisabledAnalysisCache()


@dataclass(frozen=True)
class HeldExactFindings(LoadedAnalysisCache):
    """The cache holds findings stored under this exact request identity."""

    findings: tuple[RefactorFinding, ...]
    cache_identity: AnalysisCacheIdentity

    @property
    def cached_result(self) -> CachedAnalysisResult:
        return PersistedAnalysisResult(
            list(self.findings), Hit, cache_identity=self.cache_identity
        )

    def fast_answer(self, authority: FastCachedPathAnalysisAuthority) -> FastCacheAnswer:
        return authority.serve(ExactCacheHit(list(self.findings), self.cache_identity))


@dataclass(frozen=True)
class HeldNothingForRequest(LoadedAnalysisCache):
    """The cache holds nothing for this request or for any earlier one of its family."""

    cache_status: type[AnalysisCacheStatus]
    cache_identity: AnalysisCacheIdentity

    @property
    def cached_result(self) -> CachedAnalysisResult:
        return PersistedAnalysisResult(
            [], self.cache_status, cache_identity=self.cache_identity
        )


@dataclass(frozen=True)
class HeldPreviousFindings(HeldNothingForRequest):
    """The cache misses this request but holds its family's latest findings."""

    previous_cache_identity: AnalysisCacheIdentity
    previous_findings: tuple[RefactorFinding, ...]

    def fast_answer(self, authority: FastCachedPathAnalysisAuthority) -> FastCacheAnswer:
        return authority.previous_answer(self)


@dataclass(frozen=True)
class AnalysisCacheIdentityAuthority:
    """Build cache identities for one root/config/source-policy request."""

    roots: tuple[Path, ...]
    config: DetectorConfig
    source_policy: PythonSourcePathPolicy | None = None
    source_signature_cache: SourceFileSignatureCache | None = None
    source_paths: tuple[Path, ...] | None = None
    report_roots: tuple[Path, ...] = ()
    detector_types: tuple[type[IssueDetector], ...] | None = None

    def cache_identity(self) -> AnalysisCacheIdentity:
        if self.source_paths is not None:
            return AnalysisCacheIdentity.from_source_paths(
                self.roots,
                self.source_paths,
                self.config,
                source_signature_cache=self.source_signature_cache,
                report_roots=self.report_roots,
                detector_types=self.detector_types,
            )
        return AnalysisCacheIdentity.from_roots(
            self.roots,
            self.config,
            source_policy=self.source_policy,
            source_signature_cache=self.source_signature_cache,
            report_roots=self.report_roots,
            detector_types=self.detector_types,
        )

    def family_identity(
        self,
        cache_identity: AnalysisCacheIdentity,
    ) -> AnalysisCacheFamilyIdentity:
        return AnalysisCacheFamilyIdentity.from_analysis_identity(cache_identity)


class AnalysisModuleCacheIdentityPolicy(ABC):
    """How `analyze_modules_with_cache` derives and stores aggregate cache keys."""

    @classmethod
    @abstractmethod
    def load_unfocused_cache(
        cls,
        *,
        roots: tuple[Path, ...],
        modules: ParsedModuleSet,
        config: DetectorConfig,
        analysis_cache_dir: Path | None,
        source_policy: PythonSourcePathPolicy | None,
        source_paths: tuple[Path, ...],
    ) -> CachedAnalysisResult:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def miss_cache_identity(
        cls,
        *,
        roots: tuple[Path, ...],
        config: DetectorConfig,
        source_policy: PythonSourcePathPolicy | None,
        analysis_cache: AnalysisFindingCache,
        source_paths: tuple[Path, ...] | None,
        report_roots: tuple[Path, ...],
        semantic_cache_identity: AnalysisCacheIdentity,
    ) -> AnalysisCacheIdentity:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def store_aggregate_findings(
        cls,
        analysis_cache: AnalysisFindingCache,
        cache_identity: AnalysisCacheIdentity,
        semantic_cache_identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
    ) -> None:
        raise NotImplementedError


class DiskBackedAnalysisCacheIdentity(AnalysisModuleCacheIdentityPolicy):
    """Working-tree modules backed by files currently on disk at `module.path`."""

    @classmethod
    def load_unfocused_cache(
        cls,
        *,
        roots: tuple[Path, ...],
        modules: ParsedModuleSet,
        config: DetectorConfig,
        analysis_cache_dir: Path | None,
        source_policy: PythonSourcePathPolicy | None,
        source_paths: tuple[Path, ...],
    ) -> CachedAnalysisResult:
        del modules
        return load_analysis_cache_for_roots(
            roots,
            config,
            analysis_cache_dir=analysis_cache_dir,
            source_policy=source_policy,
            source_paths=source_paths,
        ).cached_result

    @classmethod
    def miss_cache_identity(
        cls,
        *,
        roots: tuple[Path, ...],
        config: DetectorConfig,
        source_policy: PythonSourcePathPolicy | None,
        analysis_cache: AnalysisFindingCache,
        source_paths: tuple[Path, ...] | None,
        report_roots: tuple[Path, ...],
        semantic_cache_identity: AnalysisCacheIdentity,
    ) -> AnalysisCacheIdentity:
        del semantic_cache_identity
        return AnalysisCacheIdentityAuthority(
            roots,
            config,
            source_policy,
            analysis_cache.source_signature_cache(),
            source_paths,
            report_roots,
        ).cache_identity()

    @classmethod
    def store_aggregate_findings(
        cls,
        analysis_cache: AnalysisFindingCache,
        cache_identity: AnalysisCacheIdentity,
        semantic_cache_identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
    ) -> None:
        analysis_cache.store(cache_identity, findings)
        if semantic_cache_identity != cache_identity:
            analysis_cache.store(
                semantic_cache_identity,
                findings,
                latest_pointer_policy=AnalysisLatestPointerPolicy.PRESERVE,
            )


class ModuleSnapshotAnalysisCacheIdentity(AnalysisModuleCacheIdentityPolicy):
    """In-memory / git-projected modules whose sources need not exist on disk."""

    @classmethod
    def load_unfocused_cache(
        cls,
        *,
        roots: tuple[Path, ...],
        modules: ParsedModuleSet,
        config: DetectorConfig,
        analysis_cache_dir: Path | None,
        source_policy: PythonSourcePathPolicy | None,
        source_paths: tuple[Path, ...],
    ) -> CachedAnalysisResult:
        del source_policy, source_paths
        analysis_cache = AnalysisFindingCache(analysis_cache_dir)
        snapshot_identity = AnalysisCacheIdentity.from_modules(
            roots,
            tuple(modules),
            config,
            storage=analysis_cache.storage(),
        )
        lookup = analysis_cache.load(snapshot_identity)
        return PersistedAnalysisResult(
            list(lookup.findings),
            lookup.status,
            cache_identity=snapshot_identity,
        )

    @classmethod
    def miss_cache_identity(
        cls,
        *,
        roots: tuple[Path, ...],
        config: DetectorConfig,
        source_policy: PythonSourcePathPolicy | None,
        analysis_cache: AnalysisFindingCache,
        source_paths: tuple[Path, ...] | None,
        report_roots: tuple[Path, ...],
        semantic_cache_identity: AnalysisCacheIdentity,
    ) -> AnalysisCacheIdentity:
        del roots, config, source_policy, analysis_cache, source_paths, report_roots
        return semantic_cache_identity

    @classmethod
    def store_aggregate_findings(
        cls,
        analysis_cache: AnalysisFindingCache,
        cache_identity: AnalysisCacheIdentity,
        semantic_cache_identity: AnalysisCacheIdentity,
        findings: list[RefactorFinding],
    ) -> None:
        del cache_identity
        analysis_cache.store(
            semantic_cache_identity,
            findings,
            latest_pointer_policy=AnalysisLatestPointerPolicy.PRESERVE,
        )


class AnalysisCacheResolutionAuthority(
    AnalysisCacheResolutionABC[CachedAnalysisResult]
):
    """Own cache-status resolution without exposing raw scan state."""

    def __init__(
        self,
        *,
        roots: tuple[Path, ...],
        modules: ParsedModuleSet,
        config: DetectorConfig,
        cache_result: CachedAnalysisResult,
        analysis_cache_dir: Path | None,
        analysis_workers: int,
        source_policy: PythonSourcePathPolicy | None,
        source_paths: tuple[Path, ...] | None,
        semantic_descent_source: SemanticDescentGraphAnalysisSource,
        report_scope: AnalysisPathScope | None,
        cache_identity_policy: type[AnalysisModuleCacheIdentityPolicy] = DiskBackedAnalysisCacheIdentity,
        carry_forward_findings: Callable[[], Mapping[str, tuple[RefactorFinding, ...]]] | None = None,
        prefetched_identity: AnalysisCacheIdentity | None = None,
    ) -> None:
        self._roots = roots
        self._modules = modules
        self._config = config
        self._cache_result = cache_result
        self._analysis_cache_dir = analysis_cache_dir
        self._analysis_workers = analysis_workers
        self._source_policy = source_policy
        self._source_paths = source_paths
        self._semantic_descent_source = semantic_descent_source
        self._report_scope = report_scope
        self._cache_identity_policy = cache_identity_policy
        self._carry_forward_findings = carry_forward_findings
        self._prefetched_identity = prefetched_identity

    @property
    def cache_result(self) -> CachedAnalysisResult:
        if self._report_scope is not None and self._report_scope.has_report_filter:
            return replace(
                self._cache_result,
                findings=self._report_scope.filter_findings(
                    self._cache_result.findings
                ),
            )
        return self._cache_result

    def _incremental_resolver(
        self,
        *,
        cache_identity: AnalysisCacheIdentity,
        analysis_cache: AnalysisFindingCache,
    ) -> IncrementalAnalysisCacheResolver:
        carried = (
            {}
            if self._carry_forward_findings is None
            else self._carry_forward_findings()
        )
        return IncrementalAnalysisCacheResolver(
            cache_identity=cache_identity,
            modules=self._modules,
            config=self._config,
            analysis_cache=analysis_cache,
            analysis_workers=self._analysis_workers,
            semantic_descent_source=self._semantic_descent_source,
            report_scope=self._report_scope,
            carried_detector_findings=carried,
        )

    def analyze_without_persistence(self) -> CachedAnalysisResult:
        if self._report_scope is not None and self._report_scope.has_report_filter:
            result = self._incremental_resolver(
                cache_identity=AnalysisCacheIdentity.from_modules(
                    self._roots,
                    tuple(self._modules),
                    self._config,
                    report_roots=self._report_scope.report_roots,
                ),
                analysis_cache=AnalysisFindingCache(None),
            ).result()
            return UnpersistedAnalysisResult(result.findings)
        return UnpersistedAnalysisResult(
            analyze_modules(
                self._modules,
                self._config,
                analysis_workers=self._analysis_workers,
                semantic_descent_source=self._semantic_descent_source,
            )
        )

    def analyze_and_store_miss(self) -> CachedAnalysisResult:
        analysis_cache = AnalysisFindingCache(self._analysis_cache_dir)
        report_roots = (
            () if self._report_scope is None else self._report_scope.report_roots
        )
        has_report_filter = (
            self._report_scope is not None and self._report_scope.has_report_filter
        )
        existing_identity = self._prefetched_identity
        semantic_cache_identity = (
            existing_identity
            if has_report_filter and existing_identity is not None
            else AnalysisCacheIdentity.from_modules(
                self._roots,
                tuple(self._modules),
                self._config,
                report_roots=report_roots,
                storage=analysis_cache.storage(),
            )
        )
        cache_identity = self._cache_identity_policy.miss_cache_identity(
            roots=self._roots,
            config=self._config,
            source_policy=self._source_policy,
            analysis_cache=analysis_cache,
            source_paths=self._source_paths,
            report_roots=report_roots,
            semantic_cache_identity=semantic_cache_identity,
        )
        if has_report_filter:
            assert self._report_scope is not None
            unscoped_semantic_identity = replace(
                semantic_cache_identity,
                report_filter_roots=(),
            )
            unscoped_cache_lookup = analysis_cache.load(unscoped_semantic_identity)
            if unscoped_cache_lookup.status.is_hit:
                findings = self._report_scope.filter_findings(
                    unscoped_cache_lookup.findings
                )
                self._cache_identity_policy.store_aggregate_findings(
                    analysis_cache,
                    cache_identity,
                    semantic_cache_identity,
                    findings,
                )
                return PersistedAnalysisResult(
                    findings,
                    Hit,
                    cache_identity=cache_identity,
                )
            incremental_result = self._incremental_resolver(
                cache_identity=semantic_cache_identity,
                analysis_cache=analysis_cache,
            ).result()
            findings = incremental_result.findings
            self._cache_identity_policy.store_aggregate_findings(
                analysis_cache,
                cache_identity,
                semantic_cache_identity,
                findings,
            )
            return PersistedAnalysisResult(
                findings,
                incremental_result.cache_status,
                cache_identity=cache_identity,
            )
        with analysis_cache.rebuild_lease(cache_identity) as rebuild_lease:
            leased_findings = rebuild_lease.cached_findings()
            if leased_findings is not None:
                return PersistedAnalysisResult(
                    leased_findings,
                    Hit,
                    cache_identity=cache_identity,
                )
            semantic_cache_lookup = analysis_cache.load(semantic_cache_identity)
            if semantic_cache_lookup.status.is_hit:
                findings = list(semantic_cache_lookup.findings)
                if semantic_cache_identity != cache_identity:
                    analysis_cache.store(cache_identity, findings)
                return PersistedAnalysisResult(
                    findings,
                    Hit,
                    cache_identity=cache_identity,
                )
            incremental_result = IncrementalAnalysisCacheResolver(
                cache_identity=semantic_cache_identity,
                modules=self._modules,
                config=self._config,
                analysis_cache=analysis_cache,
                analysis_workers=self._analysis_workers,
                semantic_descent_source=self._semantic_descent_source,
            ).result()
            findings = incremental_result.findings
            self._cache_identity_policy.store_aggregate_findings(
                analysis_cache,
                cache_identity,
                semantic_cache_identity,
                findings,
            )
            return PersistedAnalysisResult(
                findings,
                incremental_result.cache_status,
                cache_identity=cache_identity,
            )


@dataclass(frozen=True)
class IncrementalAnalysisResult:
    """Exact detector findings plus the shard-cache reuse status."""

    findings: list[RefactorFinding]
    cache_status: type[AnalysisCacheStatus]


@ScanCache.scope()
def analyze_module_detector_types_with_cache(
    module: ParsedModule,
    config: DetectorConfig,
    *,
    detector_types: tuple[type[IssueDetector], ...],
    presentation_roots: tuple[Path, ...],
    analysis_cache_dir: Path | None,
) -> IncrementalAnalysisResult:
    """Analyze one per-module shard through its exact persistent identity."""

    analysis_cache = AnalysisFindingCache(analysis_cache_dir)
    identity = PerModuleAnalysisCacheFamilyIdentity.from_module(
        module,
        config,
        presentation_roots,
    )
    detector_bundle_plan = PerModuleDetectorBundlePlan.from_detector_types(
        detector_types
    )
    cache_lookup = analysis_cache.load_per_module_detector_bundles(
        identity,
        detector_bundle_plan.detector_registries,
    )
    if cache_lookup.status.is_hit:
        return IncrementalAnalysisResult(
            [
                finding
                for bundle_findings in cache_lookup.findings_by_bundle
                if bundle_findings is not None
                for finding in bundle_findings
            ],
            Hit,
        )
    new_findings = analyze_detector_types(
        ParsedModuleSet((module,)),
        config,
        detector_types=detector_bundle_plan.missing_detector_types(
            cache_lookup.findings_by_bundle
        ),
        analysis_workers=1,
    )
    finding_bundles = detector_bundle_plan.merged_finding_bundles(
        cache_lookup.findings_by_bundle,
        new_findings,
    )
    analysis_cache.store_per_module_detector_bundles(
        identity,
        finding_bundles,
    )
    findings = sort(
        detector_bundle_plan.findings(finding_bundles)
    )
    return IncrementalAnalysisResult(findings, cache_lookup.status)


def _include_all_report_paths(_path: Path) -> bool:
    return True


@dataclass(frozen=True)
class _MissingContextualGlobalDetector:
    """One uncached contextual-global detector ready for serial or forked evaluation."""

    detector_type: type[IssueDetector]
    identity: GlobalDetectorAnalysisCacheIdentity
    semantic_detector: bool
    focused_semantic_detector: bool
    focused_scope_detector: bool
    includes_report_path: Callable[[Path], bool] = _include_all_report_paths

    @property
    def prefers_serial_execution(self) -> bool:
        return (
            self.semantic_detector
            or self.detector_type.prefers_in_process_execution()
        )


def _cached_detector_identity_findings(
    analysis_cache: AnalysisFindingCache,
    identity: GlobalDetectorAnalysisCacheIdentity,
    detector_identity: GlobalDetectorAnalysisCacheIdentity,
) -> list[RefactorFinding] | None:
    if detector_identity == identity:
        return None
    detector_cache_lookup = analysis_cache.load(detector_identity)
    return detector_cache_lookup.status.cached_findings(detector_cache_lookup.findings)


def _group_contextual_entries_by_shared_families(
    entries: Sequence[_MissingContextualGlobalDetector],
) -> list[tuple[_MissingContextualGlobalDetector, ...]]:
    """Co-locate sibling contextual detectors that share heavy projection families."""
    ordered = sorted(
        entries,
        key=lambda item: (not item.focused_scope_detector,),
    )
    groups_by_key: dict[
        tuple[type[CollectedFamily], ...], list[_MissingContextualGlobalDetector]
    ] = {}
    groups: list[list[_MissingContextualGlobalDetector]] = []
    for entry in ordered:
        families = tuple(
            sorted(
                entry.detector_type.compact_projection_families(),
                key=lambda fam: (fam.__module__, fam.__qualname__),
            )
        )
        if not families:
            groups.append([entry])
            continue
        bucket = groups_by_key.get(families)
        if bucket is None:
            bucket = [entry]
            groups_by_key[families] = bucket
            groups.append(bucket)
        else:
            bucket.append(entry)
    return [tuple(group) for group in groups]


def _evaluate_contextual_global_entry_readonly(
    entry: _MissingContextualGlobalDetector,
    modules: ParsedModuleSet,
    config: DetectorConfig,
    analysis_cache: AnalysisFindingCache,
    presentation_roots: tuple[str, ...],
) -> tuple[
    GlobalDetectorAnalysisCacheIdentity,
    GlobalDetectorAnalysisCacheIdentity,
    list[RefactorFinding],
    bool,
]:
    """Compute one non-semantic contextual-global detector without writing to disk."""

    detector_type = entry.detector_type
    detector = detector_type()
    if entry.focused_scope_detector:
        scan_deadline_checkpoint(detector_type.scan_stage("contextual_global_detection"))
        detector_findings = detector.detect_focused_report_scope(
            modules,
            config,
            entry.includes_report_path,
        )
        return (entry.identity, entry.identity, detector_findings, False)
    scan_deadline_checkpoint(detector_type.scan_stage("contextual_global_prepare"))
    contract = cast(ContextualGlobalCacheContract, detector)
    prepared_analysis = contract.prepare_analysis(modules, config)
    detector_identity = GlobalDetectorAnalysisCacheIdentity.from_global_context(
        config,
        detector_type,
        prepared_analysis.context_signature,
        presentation_roots,
    )
    cached_findings = _cached_detector_identity_findings(
        analysis_cache,
        entry.identity,
        detector_identity,
    )
    if cached_findings is not None:
        return (entry.identity, detector_identity, cached_findings, True)
    scan_deadline_checkpoint(detector_type.scan_stage("contextual_global_detection"))
    return (entry.identity, detector_identity, prepared_analysis.findings(), False)


class IncrementalAnalysisCacheResolver:
    """Reuse per-module detector shards while rerunning global detectors exactly."""

    def __init__(
        self,
        *,
        cache_identity: AnalysisCacheIdentity,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        analysis_cache: AnalysisFindingCache,
        analysis_workers: int,
        semantic_descent_source: SemanticDescentGraphAnalysisSource,
        report_scope: AnalysisPathScope | None = None,
        carried_detector_findings: Mapping[str, tuple[RefactorFinding, ...]] | None = None,
    ) -> None:
        self._cache_identity = cache_identity
        self._modules = modules
        self._config = config
        self._analysis_cache = analysis_cache
        self._analysis_workers = analysis_workers
        self._semantic_descent_source = semantic_descent_source
        self._report_scope = report_scope
        self._carried_detector_findings = (
            {} if carried_detector_findings is None else carried_detector_findings
        )
        self._detector_types = config.selected_detector_types(
            default_detector_types_for_analysis()
        )
        self._detector_partition = DetectorTypePartition(self._detector_types)
        self._focused_target_items_by_family: dict[
            type[CollectedFamily], tuple[object, ...]
        ] = {}
        self._focused_narrowing_by_detector: dict[
            type[IssueDetector],
            Mapping[type[CollectedFamily], frozenset[str] | None] | None,
        ] = {}
        self._shared_class_projections: tuple[CompactModuleClassProjection, ...] | None = None
        self._shared_class_index: CompactClassFamilyIndex | None = None

    def result(self) -> IncrementalAnalysisResult:
        # Reuse the per-module trim policy for the entire phase sequence. Phase
        # collections still reclaim newly allocated cycles; the pre-existing
        # heap returns to the collector when the owning freeze scope exits.
        with frozen_gc_scope(), suspend_cyclic_gc():
            return self._result_without_cyclic_gc()

    def _release_phase_caches(
        self,
        *,
        keep_families: frozenset[type[CollectedFamily]] | None = None,
    ) -> None:
        """Drop transient ASTs (and optional non-reused family batches) between phases."""
        released_count = 0
        for module in self._modules.modules:
            module_released = (
                "module" in module.__dict__ or "syntax_index" in module.__dict__
            )
            module.release_transient_ast_caches()
            if keep_families is not None and module.release_family_batches(
                keep=keep_families
            ):
                module_released = True
            if module_released:
                released_count += 1
        if len(self._modules.modules) >= 64:
            flush_family_sqlite_stores()
            evicted = ResidentRepoStore.trim_post_job(run_gc=False)
            if released_count >= 16 or evicted > 0:
                current_rss = _current_process_rss_bytes()
                if current_rss is None or current_rss >= _MID_JOB_GC_RSS_FLOOR_BYTES:
                    gc.collect()
                    release_process_heap_pages()

    def _result_without_cyclic_gc(self) -> IncrementalAnalysisResult:
        _ensure_fast_slotted_dataclass_setstates()
        with ScanCache.isolated_scope():
            per_module_findings = self._per_module_findings()
            contextual_module_findings = self._contextual_module_findings()
        self._release_phase_caches()
        with ScanCache.isolated_scope():
            contextual_global_findings = self._contextual_global_findings()
        global_detector_types = self._detector_partition.detector_types_for(
            DetectorCacheGranularity.GLOBAL
        )
        global_keep_families: frozenset[type[CollectedFamily]] = frozenset(
            (
                CompactModuleClassProjectionFamily,
                ModuleReceiverTypingSummaryFamily,
                *(
                    family
                    for detector_type in global_detector_types
                    for family in detector_type.compact_projection_families()
                ),
            )
        )
        self._release_phase_caches(keep_families=global_keep_families)
        with ScanCache.isolated_scope():
            if self._shared_class_index is not None:
                CompactClassFamilyIndex.remember_for_modules(
                    self._modules.modules,
                    self._shared_class_index,
                )
            global_findings = self._global_findings()
        self._shared_class_projections = None
        self._shared_class_index = None
        self._release_phase_caches(
            keep_families=frozenset((CompactModuleClassProjectionFamily,))
        )
        findings = sort(
            [
                *per_module_findings.findings,
                *contextual_module_findings.findings,
                *contextual_global_findings.findings,
                *global_findings.findings,
            ]
        )
        return IncrementalAnalysisResult(
            findings=(
                findings
                if self._report_scope is None
                else self._report_scope.filter_findings(findings)
            ),
            cache_status=self._combined_cache_status(
                per_module_findings.cache_status,
                contextual_module_findings.cache_status,
                contextual_global_findings.cache_status,
                global_findings.cache_status,
            ),
        )

    @staticmethod
    def _combined_cache_status(
        *cache_statuses: type[AnalysisCacheStatus],
    ) -> type[AnalysisCacheStatus]:
        return AnalysisCacheStatus.combine(cache_statuses)

    def _per_module_findings(self) -> IncrementalAnalysisResult:
        detector_types = self._detector_partition.detector_types_for(
            DetectorCacheGranularity.PER_MODULE
        )
        if not detector_types:
            return IncrementalAnalysisResult([], Miss)

        findings: list[RefactorFinding] = []
        hit_count = 0
        missing_modules: list[ParsedModule] = []
        missing_identities: list[PerModuleAnalysisCacheFamilyIdentity] = []
        missing_cached_findings: list[
            tuple[tuple[RefactorFinding, ...] | None, ...]
        ] = []
        detector_bundle_plan = PerModuleDetectorBundlePlan.from_detector_types(
            detector_types
        )
        missing_detector_types_by_module: list[tuple[type[IssueDetector], ...]] = []
        for module in self._local_detector_modules():
            identity = PerModuleAnalysisCacheFamilyIdentity.from_module(
                module,
                self._config,
                self._cache_identity.presentation_roots,
            )
            cache_lookup = self._analysis_cache.load_per_module_detector_bundles(
                identity,
                detector_bundle_plan.detector_registries,
            )
            for cached_findings in cache_lookup.findings_by_bundle:
                if cached_findings is not None:
                    hit_count += 1
                    findings.extend(cached_findings)
            if cache_lookup.status.is_hit:
                continue
            missing_modules.append(module)
            missing_identities.append(identity)
            missing_cached_findings.append(cache_lookup.findings_by_bundle)
            missing_detector_types_by_module.append(
                detector_bundle_plan.missing_detector_types(
                    cache_lookup.findings_by_bundle
                )
            )

        for identity, cached_findings_by_bundle, module_findings in zip(
            missing_identities,
            missing_cached_findings,
            self._missing_per_module_findings(
                missing_modules,
                missing_detector_types_by_module,
            ),
            strict=True,
        ):
            self._analysis_cache.store_per_module_detector_bundles(
                identity,
                detector_bundle_plan.merged_finding_bundles(
                    cached_findings_by_bundle,
                    module_findings,
                ),
            )
            findings.extend(module_findings)

        cache_status = AnalysisCacheStatus.from_reused_item_count(hit_count)
        return IncrementalAnalysisResult(findings, cache_status)

    def _missing_per_module_findings(
        self,
        missing_modules: list[ParsedModule],
        detector_types_by_module: list[tuple[type[IssueDetector], ...]],
    ) -> list[list[RefactorFinding]]:
        if not missing_modules:
            return []
        worker_plan = DetectorAnalysisWorkerPlan(
            requested_worker_count=self._analysis_workers,
            work_item_count=len(missing_modules),
        )
        shard_plan = (
            None
            if worker_plan.uses_process_pool
            else _small_batch_fork_shard_plan(
                requested_worker_count=self._analysis_workers,
                module_count=len(missing_modules),
                total_pairs=sum(len(dts) for dts in detector_types_by_module),
                total_source_bytes=sum(len(m.source) for m in missing_modules),
                min_pairs=16,
            )
        )
        if shard_plan is not None or worker_plan.uses_process_pool:
            state = PerModuleDetectorShardWorkerState(
                modules=ParsedModuleSet.of(missing_modules),
                config=self._config,
            )
            if shard_plan is not None:
                for module in missing_modules:
                    _ = module.syntax_index
                chunks_per_mod = max(shard_plan.effective_worker_count * 2, 4)
                sharded_tasks: list[tuple[int, tuple[type[IssueDetector], ...]]] = []
                for module_index, detector_types in enumerate(detector_types_by_module):
                    chunk_size = max(
                        4, (len(detector_types) + chunks_per_mod - 1) // chunks_per_mod
                    )
                    for start in range(0, len(detector_types), chunk_size):
                        sharded_tasks.append(
                            (module_index, detector_types[start : start + chunk_size])
                        )
                sharded_results = _fork_map_batches(
                    sharded_tasks,
                    min(shard_plan.effective_worker_count, len(sharded_tasks)),
                    lambda batch: [(mi, state.detect_task((mi, dts))) for mi, dts in batch],
                )
                sharded_findings: list[list[RefactorFinding]] = [
                    [] for _ in missing_modules
                ]
                for module_index, chunk_findings in sharded_results:
                    sharded_findings[module_index].extend(chunk_findings)
                return sharded_findings
            tasks = tuple(enumerate(detector_types_by_module))
            if _analysis_process_pool_mp_context() is not None:
                return _fork_map_batches(
                    tasks,
                    worker_plan.effective_worker_count,
                    lambda batch: [state.detect_task(task) for task in batch],
                )
            with worker_plan.pool(
                initialize_per_module_detector_shard_worker, (state,)
            ) as executor:
                return list(
                    executor.map(
                        detect_per_module_shard_with_active_state,
                        tasks,
                        chunksize=worker_plan.process_map_chunksize,
                    )
                )
        findings_by_module: list[list[RefactorFinding]] = []
        with frozen_gc_scope():
            for idx, (module, detector_types) in enumerate(
                zip(
                    missing_modules,
                    detector_types_by_module,
                    strict=True,
                ),
                start=1,
            ):
                findings_by_module.append(
                    analyze_detector_types(
                        ParsedModuleSet((module,)),
                        self._config,
                        detector_types=detector_types,
                        analysis_workers=1,
                        semantic_descent_source=self._semantic_descent_source,
                    )
                )
                module.release_transient_ast_caches()
                if idx % _PREWARM_TRIM_INTERVAL == 0 and len(missing_modules) >= 32:
                    flush_family_sqlite_stores()
                    gc.collect()
                    release_process_heap_pages()
        return findings_by_module

    def _contextual_module_findings(self) -> IncrementalAnalysisResult:
        detector_types = self._detector_partition.detector_types_for(
            DetectorCacheGranularity.CONTEXTUAL_MODULE
        )
        if not detector_types:
            return IncrementalAnalysisResult([], Miss)

        findings: list[RefactorFinding] = []
        hit_count = 0
        module_context = self._modules
        for detector_type in detector_types:
            scan_deadline_checkpoint("contextual_module_signature")
            if not issubclass(detector_type, ContextualModuleIssueDetector):
                raise TypeError(
                    f"{detector_type.__name__} declares contextual-module caching "
                    "without inheriting ContextualModuleIssueDetector"
                )
            detector = detector_type()
            # The repository semantic-source token is a conservative context
            # identity for every contextual-module detector.  Detector and
            # config identity remain separate fields in the shard key.  This
            # lets cache lookup happen before constructing detector-specific
            # whole-repository projections; those projections are now built
            # only on an actual local shard miss.
            context_signature = self.global_detector_context_signature
            for module in self._local_detector_modules():
                scan_deadline_checkpoint("contextual_module_detection")
                identity = ContextualModuleAnalysisCacheIdentity.from_module_context(
                    module,
                    self._config,
                    detector_type,
                    context_signature,
                    self._cache_identity.presentation_roots,
                )
                cache_lookup = self._analysis_cache.load(identity)
                if cache_lookup.status.is_hit:
                    hit_count += 1
                    findings.extend(cache_lookup.findings)
                    continue
                module_findings = detector.findings_for_module_context(
                    module,
                    module_context,
                    self._config,
                )
                self._analysis_cache.store(identity, module_findings)
                findings.extend(module_findings)
        cache_status = AnalysisCacheStatus.from_reused_item_count(hit_count)
        return IncrementalAnalysisResult(findings, cache_status)

    def _local_detector_modules(self) -> ParsedModuleSet:
        scope = self._report_scope
        if scope is None or not scope.has_report_filter:
            return self._modules
        return ParsedModuleSet.of(
            module
            for module in self._modules
            if scope.includes_report_path(module.path)
        )

    def _detector_worker_plan(self, work_item_count: int) -> DetectorAnalysisWorkerPlan:
        return DetectorAnalysisWorkerPlan(
            requested_worker_count=self._analysis_workers,
            work_item_count=work_item_count,
            minimum_auto_work_items=2,
        )

    def _prewarm_scope_promotion_families(
        self,
        local_modules: ParsedModuleSet,
        detector_types: Sequence[type[IssueDetector]],
    ) -> None:
        promotion_modules = ParsedModuleSet.of(
            module
            for module in local_modules
            if module.collected_family_cache.persistence_enabled
        )
        promotion_families = tuple(
            dict.fromkeys(
                family
                for detector_type in detector_types
                if detector_type.effective_detector_id() not in self._carried_detector_findings
                for family in detector_type.compact_projection_families()
            )
        )
        promotion_tasks, missing_promotion_families = _missing_disk_family_tasks(
            promotion_modules,
            tuple((index, promotion_families) for index in range(len(promotion_modules))),
        )
        # Scope promotion consumes every selected module for each family.
        # Batch cold families by module before the per-detector pass, so
        # the bounded AST LRU does not reparse the report for every family.
        _prewarm_module_family_tasks(
            promotion_modules,
            promotion_tasks,
            f"scope promotion: {len(missing_promotion_families)} families",
            self._analysis_workers,
            release_batches_after_collect=self._skip_bulk_serial_prewarm(promotion_modules),
        )

    def _global_findings(self) -> IncrementalAnalysisResult:
        detector_types = self._detector_partition.detector_types_for(
            DetectorCacheGranularity.GLOBAL
        )
        if not detector_types:
            return IncrementalAnalysisResult([], Miss)

        findings: list[RefactorFinding] = []
        hit_count = 0
        missing_detector_types: list[type[IssueDetector]] = []
        missing_identities: list[
            tuple[
                GlobalDetectorAnalysisCacheIdentity,
                GlobalDetectorAnalysisCacheIdentity | None,
                GlobalDetectorAnalysisCacheIdentity | None,
            ]
        ] = []
        focused_missing: list[
            tuple[
                type[IssueDetector],
                GlobalDetectorAnalysisCacheIdentity,
                GlobalDetectorAnalysisCacheIdentity | None,
            ]
        ] = []
        unfocused_context_signature = self.global_detector_context_signature
        has_report_filter = (
            self._report_scope is not None and self._report_scope.has_report_filter
        )
        local_modules = self._local_detector_modules() if has_report_filter else None
        context_signature = unfocused_context_signature
        if has_report_filter:
            assert self._report_scope is not None
            context_signature = self._report_scope.focused_context_signature(
                unfocused_context_signature
            )
        presentation_roots = self._cache_identity.presentation_roots
        exact_misses: list[
            tuple[
                type[IssueDetector],
                GlobalDetectorAnalysisCacheIdentity,
                GlobalDetectorAnalysisCacheIdentity | None,
            ]
        ] = []
        if local_modules is not None:
            self._prewarm_scope_promotion_families(local_modules, detector_types)
        for detector_type in detector_types:
            det_id = detector_type.effective_detector_id()
            if det_id is not None and det_id in self._carried_detector_findings:
                hit_count += 1
                findings.extend(self._carried_detector_findings[det_id])
                continue
            if local_modules is not None and not detector_type.report_scope_can_promote(
                local_modules, self._config
            ):
                # Provably empty in the selected report scope; do not write unfocused shards.
                continue
            unfocused_identity: GlobalDetectorAnalysisCacheIdentity | None = None
            if has_report_filter and detector_type.allows_unfocused_global_shard():
                unfocused_identity = GlobalDetectorAnalysisCacheIdentity.from_global_context(
                    self._config,
                    detector_type,
                    unfocused_context_signature,
                    presentation_roots,
                )
                unfocused_lookup = self._analysis_cache.load(unfocused_identity)
                if unfocused_lookup.status.is_hit:
                    hit_count += 1
                    findings.extend(unfocused_lookup.findings)
                    continue
            identity = GlobalDetectorAnalysisCacheIdentity.from_global_context(
                self._config,
                detector_type,
                context_signature,
                presentation_roots,
            )
            cache_lookup = self._analysis_cache.load(identity)
            if cache_lookup.status.is_hit:
                hit_count += 1
                findings.extend(cache_lookup.findings)
                continue
            exact_misses.append((detector_type, identity, unfocused_identity))

        if exact_misses:
            self._family_projection_signatures.preload_families(
                [
                    family
                    for detector_type, _, _ in exact_misses
                    for family in detector_type.compact_projection_families()
                ]
            )
        for detector_type, identity, unfocused_identity in exact_misses:
            if has_report_filter and detector_type.allows_unfocused_global_shard():
                unfocused_projection_identity = self._projection_cache_identity(
                    detector_type,
                    has_report_filter=False,
                )
                if unfocused_projection_identity is not None:
                    unfocused_projection_lookup = self._analysis_cache.load(
                        unfocused_projection_identity
                    )
                    if unfocused_projection_lookup.status.is_hit:
                        hit_count += 1
                        findings.extend(unfocused_projection_lookup.findings)
                        continue
            if has_report_filter and detector_type.supports_focused_report_scope:
                focused_projection_identity = self._focused_projection_cache_identity(
                    detector_type
                )
                if focused_projection_identity is not None:
                    focused_projection_lookup = self._analysis_cache.load(
                        focused_projection_identity
                    )
                    if focused_projection_lookup.status.is_hit:
                        hit_count += 1
                        findings.extend(focused_projection_lookup.findings)
                        continue
                focused_missing.append(
                    (detector_type, identity, focused_projection_identity)
                )
                continue
            projection_identity = self._projection_cache_identity(
                detector_type,
                has_report_filter=has_report_filter,
            )
            if projection_identity is not None:
                projection_lookup = self._analysis_cache.load(projection_identity)
                if projection_lookup.status.is_hit:
                    hit_count += 1
                    findings.extend(projection_lookup.findings)
                    continue
            missing_detector_types.append(detector_type)
            missing_identities.append(
                (identity, unfocused_identity, projection_identity)
            )

        if missing_detector_types:
            missing_results, skipped_detectors = self._missing_global_detector_findings(
                tuple(missing_detector_types)
            )
            self._family_projection_signatures.clear_misses()
            self._family_projection_signatures.preload_families(
                [
                    family
                    for detector_type, (_id, _unfocused, proj_id) in zip(
                        missing_detector_types, missing_identities, strict=True
                    )
                    if proj_id is None and detector_type not in skipped_detectors
                    for family in detector_type.compact_projection_families()
                ]
            )
            for (
                detector_type,
                (identity, unfocused_identity, projection_identity),
                detector_findings,
            ) in zip(
                missing_detector_types,
                missing_identities,
                missing_results,
                strict=True,
            ):
                if unfocused_identity is not None and detector_type not in skipped_detectors:
                    self._analysis_cache.store(unfocused_identity, detector_findings)
                else:
                    self._analysis_cache.store(identity, detector_findings)
                if detector_type not in skipped_detectors:
                    resolved_projection_identity = (
                        projection_identity
                        if projection_identity is not None
                        else self._projection_cache_identity(
                            detector_type,
                            has_report_filter=has_report_filter,
                        )
                    )
                    if resolved_projection_identity is not None:
                        self._analysis_cache.store(
                            resolved_projection_identity, detector_findings
                        )
                findings.extend(detector_findings)

        if focused_missing:
            assert self._report_scope is not None
            focused_narrowings = self._focused_narrowings_for_detectors(
                tuple(detector_type for detector_type, _, _ in focused_missing)
            )
            if focused_narrowings:
                focused_missing = [
                    item
                    for item in focused_missing
                    if not (
                        (narrowing := focused_narrowings.get(item[0])) is not None
                        and len(narrowing) == 0
                    )
                ]
        if focused_missing:
            assert self._report_scope is not None
            focused_detector_types = tuple(
                detector_type for detector_type, _, _ in focused_missing
            )
            StructuralProgress(
                f"Prewarming focused global detectors ({len(focused_missing)} detectors)"
            ).publish()
            needs_receiver_typing = ScanCache.active() is not None and any(
                not self._is_focused_report_local_family(family)
                for detector_type in focused_detector_types
                for family in detector_type.compact_projection_families()
            )
            self._prewarm_focused_detector_families(
                focused_detector_types,
                extra_full_context_families=(
                    (ModuleReceiverTypingSummaryFamily,)
                    if needs_receiver_typing
                    else ()
                ),
            )
            if ScanCache.active() is not None and any(
                CompactModuleClassProjectionFamily
                in detector_type.compact_projection_families()
                for detector_type in focused_detector_types
            ):
                self._prewarm_compact_class_repository_context()
            parallel_focused = [
                item
                for item in focused_missing
                if not item[0].prefers_in_process_execution()
            ]
            serial_focused = [
                item
                for item in focused_missing
                if item[0].prefers_in_process_execution()
            ]
            focused_worker_plan = self._detector_worker_plan(len(parallel_focused))
            can_fork_focused = (
                len(parallel_focused) >= 2
                and focused_worker_plan.uses_process_pool
                and _analysis_process_pool_mp_context() is not None
            )
            focused_results: list[
                tuple[
                    type[IssueDetector],
                    GlobalDetectorAnalysisCacheIdentity,
                    GlobalDetectorAnalysisCacheIdentity | None,
                    list[RefactorFinding],
                ]
            ] = []
            serial_results: list[
                tuple[
                    type[IssueDetector],
                    GlobalDetectorAnalysisCacheIdentity,
                    GlobalDetectorAnalysisCacheIdentity | None,
                    list[RefactorFinding],
                ]
            ] = []
            includes_report_path = self._report_scope.includes_report_path

            def _run_serial_focused() -> None:
                for detector_type, identity, projection_identity in serial_focused:
                    ExecutionCancelToken.check("focused_serial")
                    serial_results.append(
                        (
                            detector_type,
                            identity,
                            projection_identity,
                            detector_type().detect_focused_report_scope(
                                self._modules,
                                self._config,
                                includes_report_path,
                            ),
                        )
                    )

            if can_fork_focused:
                if ScanCache.active() is not None and any(
                    not self._is_focused_report_local_family(family)
                    for detector_type, _, _ in parallel_focused
                    for family in detector_type.compact_projection_families()
                ):
                    CompactClassFamilyIndex.from_modules(self._modules.modules)
                    _prewarm_compact_families(
                        self._modules,
                        (ModuleReceiverTypingSummaryFamily,),
                        self._analysis_workers,
                    )
                    DeclaredReceiverTyping.from_modules(self._modules)
                focused_worker_plan = self._detector_worker_plan(len(parallel_focused))
                can_fork_focused = focused_worker_plan.uses_process_pool
            if can_fork_focused:
                module_context = self._modules
                config = self._config
                large_repo = len(module_context.modules) >= 128

                def _run_focused_fork_batch(
                    batch: Sequence[
                        tuple[
                            type[IssueDetector],
                            GlobalDetectorAnalysisCacheIdentity,
                            GlobalDetectorAnalysisCacheIdentity | None,
                        ]
                    ],
                ) -> list[
                    tuple[
                        type[IssueDetector],
                        GlobalDetectorAnalysisCacheIdentity,
                        GlobalDetectorAnalysisCacheIdentity | None,
                        list[RefactorFinding],
                    ]
                ]:
                    focused_fork_gc = _MidJobGcBudget()
                    batch_out: list[
                        tuple[
                            type[IssueDetector],
                            GlobalDetectorAnalysisCacheIdentity,
                            GlobalDetectorAnalysisCacheIdentity | None,
                            list[RefactorFinding],
                        ]
                    ] = []
                    for batch_idx, (detector_type, identity, projection_identity) in enumerate(
                        batch, start=1
                    ):
                        batch_out.append(
                            (
                                detector_type,
                                identity,
                                projection_identity,
                                detector_type().detect_focused_report_scope(
                                    module_context,
                                    config,
                                    includes_report_path,
                                ),
                            )
                        )
                        if large_repo and _trim_worker_transient_ast_caches(
                            module_context.modules
                        ):
                            focused_fork_gc.reclaim()
                    if large_repo and _trim_worker_transient_ast_caches(
                        module_context.modules,
                        min_parsed_modules=1,
                    ):
                        focused_fork_gc.reclaim(force_full=True)
                    return batch_out

                StructuralProgress(
                    f"Running focused global detectors ({len(focused_missing)} detectors)"
                ).publish()
                ordered_parallel_focused = _order_detectors_by_family_locality(
                    parallel_focused,
                    lambda item: item[0],
                )
                focused_results.extend(
                    _fork_map_batches(
                        ordered_parallel_focused,
                        focused_worker_plan.effective_worker_count,
                        _run_focused_fork_batch,
                        memory_cost=focused_worker_plan.memory_cost,
                        parent_task=_run_serial_focused if serial_focused else None,
                        progress_label="Running focused global detectors",
                        item_label=lambda item: item[0].detector_id or item[0].__name__,
                    )
                )
                focused_results.extend(serial_results)
            else:
                StructuralProgress(
                    f"Running focused global detectors ({len(focused_missing)} detectors)"
                ).publish()
                pinned_focused_families: frozenset[type[CollectedFamily]] = frozenset(
                    (
                        CompactModuleClassProjectionFamily,
                        ModuleReceiverTypingSummaryFamily,
                        *(
                            family
                            for detector_type, _, _ in serial_focused
                            for family in detector_type.compact_projection_families()
                        ),
                    )
                )
                parallel_focused, retire_by_index = _family_retirement_schedule(
                    parallel_focused,
                    lambda item: item[0],
                    pinned_focused_families,
                )
                serial_focused_gc = _MidJobGcBudget()
                last_progress_at = time.monotonic()
                total_focused = len(parallel_focused)
                large_repo = len(self._modules.modules) >= 128
                with frozen_gc_scope():
                    for idx, (detector_type, identity, projection_identity) in enumerate(
                        parallel_focused
                    ):
                        ExecutionCancelToken.check("focused_serial")
                        now = time.monotonic()
                        if now - last_progress_at >= 5.0:
                            label = detector_type.detector_id or detector_type.__name__
                            StructuralProgress(
                                f"Running focused global detectors ({idx}/{total_focused} done; active: {label})"
                            ).publish()
                            last_progress_at = now
                        focused_results.append(
                            (
                                detector_type,
                                identity,
                                projection_identity,
                                detector_type().detect_focused_report_scope(
                                    self._modules,
                                    self._config,
                                    includes_report_path,
                                ),
                            )
                        )
                        retiring = retire_by_index.get(idx)
                        if retiring:
                            self._family_projection_signatures.clear_misses()
                            self._family_projection_signatures.preload_families(retiring)
                            for module in self._modules.modules:
                                for family in retiring:
                                    module.release_family_batch(family)
                            ScanCache.evict_for_families(retiring)
                        if large_repo:
                            if _trim_worker_transient_ast_caches(self._modules.modules):
                                serial_focused_gc.reclaim()
                            elif retiring:
                                serial_focused_gc.reclaim_if_rss_grew()
                    if large_repo:
                        _trim_worker_transient_ast_caches(
                            self._modules.modules,
                            min_parsed_modules=1,
                        )
                _run_serial_focused()
                focused_results.extend(serial_results)
            self._family_projection_signatures.clear_misses()
            self._family_projection_signatures.preload_families(
                [
                    family
                    for detector_type, _id, proj_id, _f in focused_results
                    if proj_id is None
                    for family in detector_type.compact_projection_families()
                ]
            )
            for (
                detector_type,
                identity,
                projection_identity,
                detector_findings,
            ) in focused_results:
                self._analysis_cache.store(identity, detector_findings)
                resolved_projection_identity = (
                    projection_identity
                    if projection_identity is not None
                    else self._focused_projection_cache_identity(detector_type)
                )
                if resolved_projection_identity is not None:
                    self._analysis_cache.store(
                        resolved_projection_identity, detector_findings
                    )
                findings.extend(detector_findings)

        cache_status = AnalysisCacheStatus.from_reused_item_count(hit_count)
        return IncrementalAnalysisResult(findings, cache_status)

    def _missing_global_detector_findings(
        self,
        missing_detector_types: tuple[type[IssueDetector], ...],
    ) -> tuple[list[list[RefactorFinding]], frozenset[type[IssueDetector]]]:
        runner = DetectorTypeShardRunner.from_modules(
            modules=self._modules,
            config=self._config,
            detector_types=missing_detector_types,
            analysis_workers=self._analysis_workers,
            report_scope=self._report_scope,
        )
        return runner.findings_by_detector(), runner.worker_state.skipped_detectors

    def _prewarm_missing_contextual_global_detectors(
        self,
        missing_entries: Sequence[_MissingContextualGlobalDetector],
    ) -> None:
        if missing_entries:
            StructuralProgress(
                f"Prewarming contextual global detectors ({len(missing_entries)} detectors)"
            ).publish()
        module_context = self._modules
        needs_class_context = any(
            CompactModuleClassProjectionFamily
            in entry.detector_type.compact_projection_families()
            for entry in missing_entries
        )
        full_repo_families_list: list[type[CollectedFamily]] = [
            family
            for entry in missing_entries
            if not entry.focused_scope_detector
            for family in entry.detector_type.compact_projection_families()
            if not self._is_focused_report_local_family(family)
        ]
        if needs_class_context:
            full_repo_families_list.append(CompactModuleClassProjectionFamily)
        full_repo_families = tuple(dict.fromkeys(full_repo_families_list))
        if full_repo_families:
            _prewarm_compact_families(
                module_context,
                full_repo_families,
                self._analysis_workers,
            )
        self._prewarm_focused_detector_families(
            tuple(
                entry.detector_type
                for entry in missing_entries
                if entry.focused_scope_detector
            ),
            skip_families=frozenset(full_repo_families),
        )
        if needs_class_context and ScanCache.active() is not None:
            self._prewarm_compact_class_repository_context()

    @staticmethod
    def _is_focused_report_local_family(family: type[CollectedFamily]) -> bool:
        return bool(family.focused_report_local_only)

    def _skip_bulk_serial_prewarm(
        self,
        module_context: ParsedModuleSet,
    ) -> bool:
        return len(module_context) >= 128

    def _focused_narrowings_for_detectors(
        self,
        detector_types: Sequence[type[IssueDetector]],
    ) -> dict[
        type[IssueDetector],
        Mapping[type[CollectedFamily], frozenset[str] | None] | None,
    ]:
        report_scope = self._report_scope
        if report_scope is None or not report_scope.has_report_filter:
            return {}
        narrowing_detectors = tuple(
            detector_type
            for detector_type in detector_types
            if detector_type.narrows_focused_context
        )
        if not narrowing_detectors:
            return {}
        uncached = tuple(
            detector_type
            for detector_type in narrowing_detectors
            if detector_type not in self._focused_narrowing_by_detector
        )
        if uncached:
            local_modules = self._local_detector_modules()
            if local_modules is None or not local_modules.modules:
                return {}
            if any(
                not module.has_family_batch(CompactModuleClassProjectionFamily)
                for module in self._modules.modules
            ):
                CollectedFamilyCacheContext.preload_families_batches(
                    self._modules,
                    (CompactModuleClassProjectionFamily,),
                )
                _prewarm_compact_families(
                    self._modules,
                    (CompactModuleClassProjectionFamily,),
                    self._analysis_workers,
                )
            if self._shared_class_projections is None:
                self._shared_class_projections = tuple(
                    cast(CompactModuleClassProjection, projection)
                    for module in self._modules.modules
                    for projection in collect_family_items(
                        module, CompactModuleClassProjectionFamily
                    )
                )
            class_projections = self._shared_class_projections
            if self._shared_class_index is None:
                self._shared_class_index = CompactClassFamilyIndex.from_modules(
                    self._modules.modules
                )
            class_index = self._shared_class_index
            missing_target_families = tuple(
                {
                    family
                    for detector_type in uncached
                    for family in detector_type.compact_projection_families()
                    if family not in self._focused_target_items_by_family
                }
            )
            if missing_target_families:
                CollectedFamilyCacheContext.preload_families_batches(
                    local_modules,
                    missing_target_families,
                )
                for family in missing_target_families:
                    self._focused_target_items_by_family[family] = tuple(
                        item
                        for module in local_modules.modules
                        for item in collect_family_items(module, family)
                    )
            scope_context = FocusedCompactScopeContext(
                class_index=class_index,
                class_projections=class_projections,
                target_module_names=frozenset(
                    module.module_name for module in local_modules.modules
                ),
                target_file_paths=frozenset(
                    module.file_path for module in local_modules.modules
                ),
                sources_by_mod={
                    module.module_name: module.source
                    for module in self._modules.modules
                },
                file_path_by_mod={
                    module.module_name: module.file_path
                    for module in self._modules.modules
                },
                target_items_by_family=self._focused_target_items_by_family,
                config=self._config,
                roots=report_scope.analysis_roots,
            )
            for detector_type in uncached:
                self._focused_narrowing_by_detector[detector_type] = (
                    detector_type.focused_context_modules_by_family(scope_context)
                )
        return {
            detector_type: self._focused_narrowing_by_detector[detector_type]
            for detector_type in narrowing_detectors
        }

    def _prewarm_focused_detector_families(
        self,
        detector_types: Sequence[type[IssueDetector]],
        *,
        skip_families: frozenset[type[CollectedFamily]] = frozenset(),
        extra_full_context_families: tuple[type[CollectedFamily], ...] = (),
    ) -> None:
        module_context = self._modules
        skip_ram_preload = self._skip_bulk_serial_prewarm(module_context)
        if not detector_types and not extra_full_context_families:
            return
        report_scope = self._report_scope
        if skip_ram_preload:
            if extra_full_context_families:
                _prewarm_compact_families(
                    module_context,
                    extra_full_context_families,
                    self._analysis_workers,
                )
            if not detector_types:
                return
            candidate_families = tuple(
                dict.fromkeys(
                    family
                    for detector_type in detector_types
                    for family in detector_type.compact_projection_families()
                    if family not in skip_families
                    and family not in extra_full_context_families
                )
            )
            if not candidate_families:
                return
            sentinel_indices: list[int] = []
            seen_sentinel: set[int] = set()
            if report_scope is not None and report_scope.has_report_filter:
                for idx, mod in enumerate(module_context):
                    if report_scope.includes_report_path(mod.path):
                        sentinel_indices.append(idx)
                        seen_sentinel.add(idx)
                        if len(sentinel_indices) >= 12:
                            break
            for boundary_idx in (0, len(module_context) // 2, len(module_context) - 1):
                if 0 <= boundary_idx < len(module_context) and boundary_idx not in seen_sentinel:
                    sentinel_indices.append(boundary_idx)
                    seen_sentinel.add(boundary_idx)
            probe_tasks, _probe_missing = _missing_disk_family_tasks(
                module_context,
                tuple((index, candidate_families) for index in sentinel_indices),
            )
            if not probe_tasks:
                return
        report_modules: tuple[ParsedModule, ...] | None = None
        narrowings = (
            self._focused_narrowings_for_detectors(detector_types)
            if report_scope is not None and report_scope.has_report_filter
            else {}
        )
        full_context_users_by_family: dict[type[CollectedFamily], int] = {}
        narrowed_modules_by_family: dict[type[CollectedFamily], set[str]] = {}
        for detector_type in detector_types:
            detector_narrowing = narrowings.get(detector_type)
            for family in detector_type.compact_projection_families():
                if family in skip_families or self._is_focused_report_local_family(
                    family
                ):
                    continue
                req_mods = (
                    None
                    if detector_narrowing is None
                    else detector_narrowing.get(family)
                )
                if req_mods is not None:
                    narrowed_modules_by_family.setdefault(family, set()).update(
                        req_mods
                    )
                    continue
                full_context_users_by_family[family] = (
                    full_context_users_by_family.get(family, 0) + 1
                )
        full_context_families: list[type[CollectedFamily]] = []
        narrowed_context_families: list[type[CollectedFamily]] = []
        report_local_families: list[type[CollectedFamily]] = []
        seen_full: set[type[CollectedFamily]] = set()
        seen_narrowed: set[type[CollectedFamily]] = set()
        seen_local: set[type[CollectedFamily]] = set()
        for family in extra_full_context_families:
            if family not in skip_families and family not in seen_full:
                seen_full.add(family)
                full_context_families.append(family)
        for detector_type in detector_types:
            for family in detector_type.compact_projection_families():
                if family in skip_families or family in seen_full:
                    continue
                full_users = full_context_users_by_family.get(family, 0)
                is_report_local = self._is_focused_report_local_family(family)
                if full_users == 0 and family in narrowed_modules_by_family:
                    if not is_report_local and family not in seen_narrowed:
                        seen_narrowed.add(family)
                        narrowed_context_families.append(family)
                    continue
                needs_full_context = (
                    not self._is_focused_report_local_family(family)
                    and family.prewarm_full_context_in_focused_scope(full_users)
                )
                if needs_full_context:
                    seen_full.add(family)
                    full_context_families.append(family)
                elif family not in seen_local:
                    seen_local.add(family)
                    report_local_families.append(family)
        narrowed_context_families = [
            f for f in narrowed_context_families if f not in seen_full
        ]
        report_local_families = [
            f
            for f in report_local_families
            if f not in seen_full and f not in seen_narrowed
        ]
        if not skip_ram_preload and full_context_families:
            CollectedFamilyCacheContext.preload_families_batches(
                module_context,
                tuple(full_context_families),
            )
        if report_scope is not None and (
            report_local_families or narrowed_context_families
        ):
            report_modules = tuple(
                module
                for module in module_context
                if report_scope.includes_report_path(module.path)
            )
            if not skip_ram_preload:
                if report_modules and report_local_families:
                    CollectedFamilyCacheContext.preload_families_batches(
                        report_modules,
                        tuple(report_local_families),
                    )
        target_module_names = (
            frozenset(module.module_name for module in report_modules)
            if report_modules is not None
            else frozenset()
        )
        narrowed_module_sets: dict[type[CollectedFamily], frozenset[str]] = {}
        for family in narrowed_context_families:
            allowed_names = (
                frozenset(narrowed_modules_by_family[family]) | target_module_names
            )
            narrowed_module_sets[family] = allowed_names
            if not skip_ram_preload:
                narrowed_mods = tuple(
                    module
                    for module in module_context
                    if module.module_name in allowed_names
                )
                if narrowed_mods:
                    CollectedFamilyCacheContext.preload_families_batches(
                        narrowed_mods,
                        (family,),
                    )
        report_module_ids = (
            {id(module) for module in report_modules}
            if report_modules is not None
            else set()
        )
        candidate_by_index: list[tuple[int, tuple[type[CollectedFamily], ...]]] = []
        for index, module in enumerate(module_context):
            needed: list[type[CollectedFamily]] = [
                family
                for family in full_context_families
                if not module.has_family_batch(family)
            ]
            if narrowed_context_families:
                mod_name = module.module_name
                needed.extend(
                    family
                    for family in narrowed_context_families
                    if mod_name in narrowed_module_sets[family]
                    and not module.has_family_batch(family)
                )
            if id(module) in report_module_ids:
                needed.extend(
                    family
                    for family in report_local_families
                    if not module.has_family_batch(family)
                )
            if needed:
                candidate_by_index.append((index, tuple(needed)))
        if skip_ram_preload:
            tasks, distinct_missing_families = _missing_disk_family_tasks(
                module_context, candidate_by_index
            )
        else:
            tasks = candidate_by_index
            distinct_missing_families = {
                family
                for _index, needed_families in candidate_by_index
                for family in needed_families
            }
        if not tasks:
            return
        ExecutionCancelToken.check("focused_prewarm")
        family_count = len(distinct_missing_families)
        family_count_label = "1 family" if family_count == 1 else f"{family_count} families"
        _prewarm_module_family_tasks(
            module_context,
            tasks,
            family_count_label,
            self._analysis_workers,
            release_batches_after_collect=skip_ram_preload,
        )

    def _prewarm_compact_class_repository_context(self) -> None:
        class_projections = tuple(
            cast(CompactModuleClassProjection, projection)
            for module in self._modules
            for projection in collect_family_items(
                module, CompactModuleClassProjectionFamily
            )
        )
        CompactClassRepositoryContext.from_projections(
            class_projections,
            self._config,
        )

    def _run_serial_contextual_global_entry(
        self,
        entry: _MissingContextualGlobalDetector,
    ) -> tuple[
        GlobalDetectorAnalysisCacheIdentity,
        GlobalDetectorAnalysisCacheIdentity,
        list[RefactorFinding],
        bool,
    ]:
        if not entry.semantic_detector:
            return _evaluate_contextual_global_entry_readonly(
                entry,
                self._modules,
                self._config,
                self._analysis_cache,
                self._cache_identity.presentation_roots,
            )
        detector_type = entry.detector_type
        contract_type = cast(type[ContextualGlobalCacheContract], detector_type)
        detector = cast(SemanticDescentGraphIssueDetector, detector_type())
        scan_deadline_checkpoint(detector_type.scan_stage("contextual_global_prepare"))
        detector_context_signature = contract_type.context_signature(
            self._modules, self._config
        )
        if entry.focused_semantic_detector:
            assert self._report_scope is not None
            detector_context_signature = self._report_scope.focused_context_signature(
                detector_context_signature
            )
        detector_identity = GlobalDetectorAnalysisCacheIdentity.from_global_context(
            self._config,
            detector_type,
            detector_context_signature,
            self._cache_identity.presentation_roots,
        )
        cached_findings = _cached_detector_identity_findings(
            self._analysis_cache,
            entry.identity,
            detector_identity,
        )
        if cached_findings is not None:
            return (entry.identity, detector_identity, cached_findings, True)
        scan_deadline_checkpoint(detector_type.scan_stage("contextual_global_detection"))
        if entry.focused_semantic_detector:
            detector_findings = detector._collect_focused_findings_from_graph(
                self.semantic_descent_context_graph,
                self._modules,
                self._config,
                includes_path=entry.includes_report_path,
            )
        else:
            detector_findings = detector._collect_findings_from_graph(
                self.semantic_descent_context_graph,
                self._modules,
                self._config,
            )
        return (entry.identity, detector_identity, detector_findings, False)

    def _contextual_global_findings(self) -> IncrementalAnalysisResult:
        detector_types = self._detector_partition.detector_types_for(
            DetectorCacheGranularity.CONTEXTUAL_GLOBAL
        )
        if not detector_types:
            return IncrementalAnalysisResult([], Miss)

        findings: list[RefactorFinding] = []
        hit_count = 0
        has_report_filter = (
            self._report_scope is not None and self._report_scope.has_report_filter
        )
        local_modules = self._local_detector_modules() if has_report_filter else None
        if local_modules is not None:
            self._prewarm_scope_promotion_families(local_modules, detector_types)
        missing_entries: list[_MissingContextualGlobalDetector] = []
        exact_misses: list[
            tuple[
                type[IssueDetector],
                GlobalDetectorAnalysisCacheIdentity,
                bool,
                bool,
                bool,
            ]
        ] = []
        for detector_type in detector_types:
            det_id = detector_type.effective_detector_id()
            if det_id is not None and det_id in self._carried_detector_findings:
                hit_count += 1
                findings.extend(self._carried_detector_findings[det_id])
                continue
            scan_deadline_checkpoint(
                detector_type.scan_stage("contextual_global_cache_lookup")
            )
            if not issubclass(detector_type, ContextualGlobalCacheContract):
                raise TypeError(
                    f"{detector_type.__name__} declares contextual-global caching "
                    "without inheriting ContextualGlobalCacheContract"
                )
            if local_modules is not None and not detector_type.report_scope_can_promote(
                local_modules, self._config
            ):
                # This proves only the selected report empty, not the full cache shard.
                continue
            semantic_detector = detector_type().uses_semantic_descent_graph()
            # A repository semantic-source token is an exact, conservative
            # identity for every contextual-global detector.  Resolve the cache
            # with it before constructing a detector-specific whole-repository
            # projection: those projections can take seconds each and are only
            # useful when the detector shard is actually missing.
            context_signature = self.global_detector_context_signature
            focused_semantic_detector = has_report_filter and semantic_detector
            focused_scope_detector = (
                has_report_filter
                and detector_type.supports_focused_report_scope
                and not semantic_detector
            )
            if focused_semantic_detector or focused_scope_detector:
                assert self._report_scope is not None
                unfocused_identity = (
                    GlobalDetectorAnalysisCacheIdentity.from_global_context(
                        self._config,
                        detector_type,
                        context_signature,
                        self._cache_identity.presentation_roots,
                    )
                )
                unfocused_lookup = self._analysis_cache.load(unfocused_identity)
                unfocused_findings = unfocused_lookup.status.cached_findings(
                    unfocused_lookup.findings
                )
                if unfocused_findings is not None:
                    hit_count += 1
                    findings.extend(
                        finding
                        for finding in unfocused_findings
                        if any(
                            self._report_scope.includes_report_file_path(item.file_path)
                            for item in finding.evidence
                        )
                    )
                    continue
                context_signature = self._report_scope.focused_context_signature(
                    context_signature
                )
            identity = GlobalDetectorAnalysisCacheIdentity.from_global_context(
                self._config,
                detector_type,
                context_signature,
                self._cache_identity.presentation_roots,
            )
            cache_lookup = self._analysis_cache.load(identity)
            if cache_lookup.status.is_hit:
                hit_count += 1
                findings.extend(cache_lookup.findings)
                continue
            exact_misses.append(
                (
                    detector_type,
                    identity,
                    semantic_detector,
                    focused_semantic_detector,
                    focused_scope_detector,
                )
            )

        if exact_misses:
            self._family_projection_signatures.preload_families(
                [
                    family
                    for detector_type, _, _, _, _ in exact_misses
                    for family in detector_type.compact_projection_families()
                ]
            )
        for (
            detector_type,
            identity,
            semantic_detector,
            focused_semantic_detector,
            focused_scope_detector,
        ) in exact_misses:
            if focused_semantic_detector or focused_scope_detector:
                assert self._report_scope is not None
                unfocused_projection_identity = self._projection_cache_identity(
                    detector_type,
                    has_report_filter=False,
                )
                if unfocused_projection_identity is not None:
                    unfocused_projection_lookup = self._analysis_cache.load(
                        unfocused_projection_identity
                    )
                    unfocused_projection_findings = (
                        unfocused_projection_lookup.status.cached_findings(
                            unfocused_projection_lookup.findings
                        )
                    )
                    if unfocused_projection_findings is not None:
                        hit_count += 1
                        findings.extend(
                            finding
                            for finding in unfocused_projection_findings
                            if any(
                                self._report_scope.includes_report_file_path(
                                    item.file_path
                                )
                                for item in finding.evidence
                            )
                        )
                        continue
            if focused_scope_detector:
                focused_projection_identity = self._focused_projection_cache_identity(
                    detector_type
                )
                if focused_projection_identity is not None:
                    focused_projection_lookup = self._analysis_cache.load(
                        focused_projection_identity
                    )
                    if focused_projection_lookup.status.is_hit:
                        hit_count += 1
                        findings.extend(focused_projection_lookup.findings)
                        continue
            else:
                projection_identity = self._projection_cache_identity(
                    detector_type,
                    has_report_filter=has_report_filter,
                )
                if projection_identity is not None:
                    projection_lookup = self._analysis_cache.load(projection_identity)
                    if projection_lookup.status.is_hit:
                        hit_count += 1
                        findings.extend(projection_lookup.findings)
                        continue
            missing_entries.append(
                _MissingContextualGlobalDetector(
                    detector_type=detector_type,
                    identity=identity,
                    semantic_detector=semantic_detector,
                    focused_semantic_detector=focused_semantic_detector,
                    focused_scope_detector=focused_scope_detector,
                    includes_report_path=(
                        self._report_scope.includes_report_path
                        if self._report_scope is not None
                        else _include_all_report_paths
                    ),
                )
            )

        if missing_entries and has_report_filter:
            ctx_narrowings = self._focused_narrowings_for_detectors(
                tuple(
                    entry.detector_type
                    for entry in missing_entries
                    if entry.focused_scope_detector
                )
            )
            if ctx_narrowings:
                missing_entries = [
                    entry
                    for entry in missing_entries
                    if not (
                        entry.focused_scope_detector
                        and (narrowing := ctx_narrowings.get(entry.detector_type)) is not None
                        and len(narrowing) == 0
                    )
                ]

        if not missing_entries:
            cache_status = AnalysisCacheStatus.from_reused_item_count(hit_count)
            return IncrementalAnalysisResult(findings, cache_status)

        self._prewarm_missing_contextual_global_detectors(missing_entries)

        parallel_entries = [
            entry for entry in missing_entries if not entry.prefers_serial_execution
        ]
        serial_entries = [
            entry for entry in missing_entries if entry.prefers_serial_execution
        ]
        evaluated: list[
            tuple[
                GlobalDetectorAnalysisCacheIdentity,
                GlobalDetectorAnalysisCacheIdentity,
                list[RefactorFinding],
                bool,
            ]
        ] = []
        worker_plan = self._detector_worker_plan(len(parallel_entries))
        can_fork = (
            len(parallel_entries) >= 2
            and worker_plan.uses_process_pool
            and _analysis_process_pool_mp_context() is not None
        )
        if can_fork:
            if (
                ScanCache.active() is not None
                and any(entry.focused_scope_detector for entry in parallel_entries)
            ):
                CompactClassFamilyIndex.from_modules(self._modules.modules)
            worker_plan = self._detector_worker_plan(len(parallel_entries))
            can_fork = worker_plan.uses_process_pool
        if can_fork:
            grouped_parallel = _group_contextual_entries_by_shared_families(
                parallel_entries
            )
            ordered_parallel = [
                entry for group in grouped_parallel for entry in group
            ]
            module_context = self._modules
            config = self._config
            analysis_cache = self._analysis_cache
            presentation_roots = self._cache_identity.presentation_roots
            large_repo_ctx = len(module_context.modules) >= 128

            def _run_contextual_fork_batch(
                batch: Sequence[tuple[_MissingContextualGlobalDetector, ...]],
            ) -> list[
                list[
                    tuple[
                        GlobalDetectorAnalysisCacheIdentity,
                        GlobalDetectorAnalysisCacheIdentity,
                        list[RefactorFinding],
                        bool,
                    ]
                ]
            ]:
                batch_out: list[
                    list[
                        tuple[
                            GlobalDetectorAnalysisCacheIdentity,
                            GlobalDetectorAnalysisCacheIdentity,
                            list[RefactorFinding],
                            bool,
                        ]
                    ]
                ] = []
                ctx_fork_gc = _MidJobGcBudget()
                for group in batch:
                    group_out: list[
                        tuple[
                            GlobalDetectorAnalysisCacheIdentity,
                            GlobalDetectorAnalysisCacheIdentity,
                            list[RefactorFinding],
                            bool,
                        ]
                    ] = []
                    for entry in group:
                        group_out.append(
                            _evaluate_contextual_global_entry_readonly(
                                entry,
                                module_context,
                                config,
                                analysis_cache,
                                presentation_roots,
                            )
                        )
                        if large_repo_ctx and _trim_worker_transient_ast_caches(
                            module_context.modules
                        ):
                            ctx_fork_gc.reclaim()
                    batch_out.append(group_out)
                if large_repo_ctx and _trim_worker_transient_ast_caches(
                    module_context.modules,
                    min_parsed_modules=1,
                ):
                    ctx_fork_gc.reclaim(force_full=True)
                return batch_out

            StructuralProgress(
                f"Running contextual global detectors ({len(missing_entries)} detectors)"
            ).publish()
            for group_results in _fork_map_batches(
                grouped_parallel,
                worker_plan.effective_worker_count,
                _run_contextual_fork_batch,
                memory_cost=worker_plan.memory_cost,
                progress_label="Running contextual global detectors",
                item_label=lambda group: group[0].detector_type.detector_id or group[0].detector_type.__name__,
            ):
                evaluated.extend(group_results)
        else:
            pinned_ctx_families: frozenset[type[CollectedFamily]] = frozenset(
                (
                    CompactModuleClassProjectionFamily,
                    ModuleReceiverTypingSummaryFamily,
                    *(
                        family
                        for entry in serial_entries
                        for family in entry.detector_type.compact_projection_families()
                    ),
                )
            )
            ordered_parallel, ctx_retire_by_index = _family_retirement_schedule(
                parallel_entries,
                lambda entry: entry.detector_type,
                pinned_ctx_families,
            )
            if ordered_parallel:
                StructuralProgress(
                    f"Running contextual global detectors ({len(ordered_parallel)} detectors)"
                ).publish()
            ctx_serial_gc = _MidJobGcBudget()
            last_progress_at = time.monotonic()
            total_ctx = len(ordered_parallel)
            for idx, entry in enumerate(ordered_parallel):
                ExecutionCancelToken.check("contextual_global_serial")
                now = time.monotonic()
                if now - last_progress_at >= 5.0:
                    label = entry.detector_type.detector_id or entry.detector_type.__name__
                    StructuralProgress(
                        f"Running contextual global detectors ({idx}/{total_ctx} done; active: {label})"
                    ).publish()
                    last_progress_at = now
                evaluated.append(self._run_serial_contextual_global_entry(entry))
                retired = ctx_retire_by_index.get(idx, ())
                if retired:
                    for family in retired:
                        for module in self._modules.modules:
                            module.release_family_batch(family)
                    ScanCache.evict_for_families(retired)
                if len(self._modules.modules) >= 128:
                    trimmed_asts = _trim_worker_transient_ast_caches(self._modules.modules)
                    if trimmed_asts:
                        ctx_serial_gc.reclaim()
                    elif retired:
                        _trim_worker_transient_ast_caches(
                            self._modules.modules,
                            min_parsed_modules=1,
                        )
                        ctx_serial_gc.reclaim_if_rss_grew()
            if len(self._modules.modules) >= 128:
                _trim_worker_transient_ast_caches(
                    self._modules.modules,
                    min_parsed_modules=1,
                )

        for entry in serial_entries:
            ExecutionCancelToken.check("contextual_global_serial")
            evaluated.append(self._run_serial_contextual_global_entry(entry))

        self._family_projection_signatures.clear_misses()
        self._family_projection_signatures.preload_families(
            [
                family
                for entry, (_id, _det_id, _f, was_hit) in zip(
                    (*ordered_parallel, *serial_entries),
                    evaluated,
                    strict=True,
                )
                if not was_hit
                for family in entry.detector_type.compact_projection_families()
            ]
        )
        for entry, (identity, detector_identity, detector_findings, was_hit) in zip(
            (*ordered_parallel, *serial_entries),
            evaluated,
            strict=True,
        ):
            if was_hit:
                hit_count += 1
            self._analysis_cache.store(identity, detector_findings)
            if detector_identity != identity and not was_hit:
                self._analysis_cache.store(detector_identity, detector_findings)
            if not was_hit:
                resolved_projection_identity = (
                    self._focused_projection_cache_identity(entry.detector_type)
                    if entry.focused_scope_detector
                    else self._projection_cache_identity(
                        entry.detector_type,
                        has_report_filter=has_report_filter,
                    )
                )
                if resolved_projection_identity is not None:
                    self._analysis_cache.store(
                        resolved_projection_identity, detector_findings
                    )
            findings.extend(detector_findings)

        cache_status = AnalysisCacheStatus.from_reused_item_count(hit_count)
        return IncrementalAnalysisResult(findings, cache_status)

    @cached_property
    def semantic_descent_context_graph(self) -> SemanticDescentGraph:
        """Materialize the shared repository graph at most once per resolution."""

        scan_deadline_checkpoint("semantic_descent_context_graph")
        return self._semantic_descent_source.graph_for_modules(self._modules)

    @cached_property
    def _family_projection_signatures(self) -> FamilyProjectionSignatureCache:
        """Per-resolver memo of CollectedFamily projection digests across modules."""

        report_modules = (
            ParsedModuleSet(
                tuple(
                    module
                    for module in self._modules
                    if self._report_scope.includes_report_file_path(
                        module.resolved_file_path
                    )
                )
            )
            if self._report_scope is not None
            else None
        )
        return FamilyProjectionSignatureCache(
            self._modules,
            self._cache_identity.presentation_roots,
            report_modules=report_modules,
            is_report_local_family=self._is_focused_report_local_family,
        )

    def _projection_cache_signature(
        self,
        detector_type: type[IssueDetector],
        *,
        focused: bool = False,
    ) -> str | None:
        families = detector_type.carry_forward_projection_families(
            same_report_roots=True
        )
        if not families:
            return None
        if focused:
            return self._family_projection_signatures.focused_context_signature(families)
        return self._family_projection_signatures.context_signature(families)

    def _focused_projection_cache_identity(
        self,
        detector_type: type[IssueDetector],
    ) -> GlobalDetectorAnalysisCacheIdentity | None:
        """Focused projection cache identity that never collides with unfocused shards."""

        signature = self._projection_cache_signature(detector_type, focused=True)
        if signature is None:
            return None
        assert self._report_scope is not None
        return GlobalDetectorAnalysisCacheIdentity.from_global_context(
            self._config,
            detector_type,
            self._report_scope.focused_context_signature(signature),
            self._cache_identity.presentation_roots,
        )

    def _projection_cache_identity(
        self,
        detector_type: type[IssueDetector],
        *,
        has_report_filter: bool,
    ) -> GlobalDetectorAnalysisCacheIdentity | None:
        """Exact cache identity keyed strictly on `detector_type`'s CollectedFamily inputs."""

        use_focused = has_report_filter and not detector_type.allows_unfocused_global_shard()
        signature = self._projection_cache_signature(detector_type, focused=use_focused)
        if signature is None:
            return None
        if use_focused:
            assert self._report_scope is not None
            signature = self._report_scope.focused_context_signature(signature)
        return GlobalDetectorAnalysisCacheIdentity.from_global_context(
            self._config,
            detector_type,
            signature,
            self._cache_identity.presentation_roots,
        )

    @cached_property
    def global_detector_context_signature(self) -> str:
        """Derive the shared global detector cache signature once."""

        return GlobalModuleContextSignature.from_modules(
            tuple(self._modules),
            self._cache_identity.presentation_roots,
        ).cache_token


@ScanCache.scope()
def analyze_modules_with_cache(
    roots: tuple[Path, ...],
    modules: ParsedModuleSet,
    config: DetectorConfig | None = None,
    *,
    analysis_cache_dir: Path | None = None,
    analysis_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
    semantic_descent_source: SemanticDescentGraphAnalysisSource | None = None,
    report_scope: AnalysisPathScope | None = None,
    cache_identity_policy: type[AnalysisModuleCacheIdentityPolicy] = DiskBackedAnalysisCacheIdentity,
    carry_forward_findings: Callable[[], Mapping[str, tuple[RefactorFinding, ...]]] | None = None,
) -> CachedAnalysisResult:
    """Run detector analysis with a persistent finding cache when configured."""

    config = config or DetectorConfig()
    source_paths = tuple(module.path for module in modules)
    prefetched_identity: AnalysisCacheIdentity | None = None
    if report_scope is not None and report_scope.has_report_filter:
        focused_cache = AnalysisFindingCache(analysis_cache_dir)
        prefetched_identity = AnalysisCacheIdentity.from_modules(
            roots,
            tuple(modules),
            config,
            report_roots=report_scope.report_roots,
            storage=focused_cache.storage(),
        )
        focused_cache_lookup = focused_cache.load(prefetched_identity)
        cache_result: CachedAnalysisResult = PersistedAnalysisResult(
            list(focused_cache_lookup.findings),
            focused_cache_lookup.status,
            cache_identity=prefetched_identity,
        )
    else:
        cache_result = cache_identity_policy.load_unfocused_cache(
            roots=roots,
            modules=modules,
            config=config,
            analysis_cache_dir=analysis_cache_dir,
            source_policy=source_policy,
            source_paths=source_paths,
        )
    authority = AnalysisCacheResolutionAuthority(
        roots=roots,
        modules=modules,
        config=config,
        cache_result=cache_result,
        analysis_cache_dir=analysis_cache_dir,
        analysis_workers=analysis_workers,
        source_policy=source_policy,
        source_paths=source_paths,
        semantic_descent_source=(
            semantic_descent_source or SemanticDescentGraphAnalysisSource()
        ),
        report_scope=report_scope,
        cache_identity_policy=cache_identity_policy,
        carry_forward_findings=carry_forward_findings,
        prefetched_identity=prefetched_identity,
    )
    return cache_result.cache_status.resolve(authority)


@ScanCache.scope()
def load_analysis_cache_for_roots(
    roots: tuple[Path, ...],
    config: DetectorConfig | None = None,
    *,
    analysis_cache_dir: Path | None = None,
    source_policy: PythonSourcePathPolicy | None = None,
    source_paths: tuple[Path, ...] | None = None,
    report_roots: tuple[Path, ...] = (),
) -> LoadedAnalysisCache:
    """Load detector findings from persistent cache without parsed modules."""

    config = config or DetectorConfig()
    if analysis_cache_dir is None:
        return DISABLED_ANALYSIS_CACHE
    identity_authority = AnalysisCacheIdentityAuthority(
        roots,
        config,
        source_policy,
        AnalysisFindingCache(analysis_cache_dir).source_signature_cache(),
        source_paths,
        report_roots,
    )
    cache_identity = identity_authority.cache_identity()
    analysis_cache = AnalysisFindingCache(analysis_cache_dir)
    cache_lookup = analysis_cache.load(cache_identity)
    if cache_lookup.status.is_hit:
        return HeldExactFindings(tuple(cache_lookup.findings), cache_identity)
    family_identity = identity_authority.family_identity(cache_identity)
    latest_cache_entry = analysis_cache.load_latest(family_identity)
    if latest_cache_entry is None:
        return HeldNothingForRequest(cache_lookup.status, cache_identity)
    previous_cache_identity, previous_findings = latest_cache_entry
    return HeldPreviousFindings(
        cache_lookup.status,
        cache_identity,
        previous_cache_identity,
        tuple(previous_findings),
    )


@ScanCache.scope()
def load_analysis_summary_for_roots(
    roots: tuple[Path, ...],
    config: DetectorConfig | None = None,
    *,
    analysis_cache_dir: Path | None = None,
    source_policy: PythonSourcePathPolicy | None = None,
    report_roots: tuple[Path, ...] = (),
) -> AnalysisFindingSummaryCachePayload | None:
    """Load count-only findings with their validated request identity."""

    config = config or DetectorConfig()
    if analysis_cache_dir is None:
        return None
    identity_authority = AnalysisCacheIdentityAuthority(
        roots,
        config,
        source_policy,
        AnalysisFindingCache(analysis_cache_dir).source_signature_cache(),
        report_roots=report_roots,
    )
    cache_identity = identity_authority.cache_identity()
    summary_lookup = AnalysisFindingCache(analysis_cache_dir).load_summary(
        cache_identity
    )
    return summary_lookup.payload


def semantic_descent_source_for_parse_cache(
    roots: tuple[Path, ...],
    parse_cache_dir: Path | None,
    use_cache: bool,
    source_policy: PythonSourcePathPolicy | None,
) -> SemanticDescentGraphAnalysisSource:
    """Build the default graph source aligned with the parse-cache authority."""

    return SemanticDescentGraphAnalysisSource(
        cache_context=SemanticDescentGraphCacheContext.from_parse_cache(
            roots,
            ParseCacheDirectory(
                parse_cache_dir=parse_cache_dir,
                use_parse_cache=use_cache,
            ),
            source_policy,
        )
    )


class FastCacheReusePolicy(StrEnum):
    """Correctness contract for fast cache reuse before full parsing."""

    EXACT_ONLY = "exact_only"
    EVIDENCE_LOCAL_PARTIAL = "evidence_local_partial"


@dataclass(frozen=True, kw_only=True)
class CachedPathAnalysisRequest(ParseCacheDirectory):
    """Nominal request for cache-first filesystem path analysis."""

    roots: tuple[Path, ...]
    config: DetectorConfig
    analysis_workers: int
    source_policy: PythonSourcePathPolicy | None
    report_roots: tuple[Path, ...] = ()
    reuse_policy: FastCacheReusePolicy = FastCacheReusePolicy.EXACT_ONLY
    semantic_descent_source: SemanticDescentGraphAnalysisSource = field(
        default_factory=SemanticDescentGraphAnalysisSource
    )
    graph_demand: SemanticDescentGraphDemand = NO_GRAPH_DEMAND


class FastCachedPathAnalysisAuthority:
    """Serve exact hits and evidence-local partial hits before full parsing."""

    def __init__(self, request: CachedPathAnalysisRequest) -> None:
        self._request = request

    def result(self) -> FastCacheAnswer:
        if not self._request.use_parse_cache:
            return FAST_CACHE_MISS
        return self._load_cache_result().fast_answer(self)

    def previous_answer(self, held: HeldPreviousFindings) -> FastCacheAnswer:
        """Reuse the family's latest findings only when the request's policy allows it."""
        if self._request.reuse_policy is not FastCacheReusePolicy.EVIDENCE_LOCAL_PARTIAL:
            return FAST_CACHE_MISS
        return self.serve(self._partial_result(held))

    def serve(self, result: ReusedCacheResult) -> FastCacheAnswer:
        """Serve a reused result once the request's graph demand is met."""
        return self._request.graph_demand.serve(result)

    def summary_result(self) -> AnalysisFindingSummaryCachePayload | None:
        if not self._request.use_parse_cache:
            return None
        return load_analysis_summary_for_roots(
            self._request.roots,
            self._request.config,
            analysis_cache_dir=self._request.analysis_cache_dir,
            source_policy=self._request.source_policy,
            report_roots=self._request.report_roots,
        )

    def _load_cache_result(self) -> LoadedAnalysisCache:
        return load_analysis_cache_for_roots(
            self._request.roots,
            self._request.config,
            analysis_cache_dir=self._request.analysis_cache_dir,
            source_policy=self._request.source_policy,
            report_roots=self._request.report_roots,
        )

    def _partial_result(self, cache_result: HeldPreviousFindings) -> PartialCacheReuse:
        analysis_cache = AnalysisFindingCache(self._request.analysis_cache_dir)
        partial_cache_lookup = analysis_cache.load_partial(
            cache_result.cache_identity,
            cache_result.previous_cache_identity,
        )
        if partial_cache_lookup.status.is_partial:
            return PartialCacheReuse(
                list(partial_cache_lookup.findings), cache_result.cache_identity
            )
        changed_paths = changed_source_path_authority_paths(
            cache_result.cache_identity,
            cache_result.previous_cache_identity,
        )
        partial_detector_selection = (
            EvidenceLocalPartialDetectorSelection.from_detector_types(
                default_detector_types_for_analysis()
            )
        )
        rerun_detector_types = partial_detector_selection.rerun_detector_family
        reuse_authority = EvidenceLocalFindingReuseAuthority(rerun_detector_types)
        changed_findings = self._changed_findings(
            changed_paths,
            detector_types=rerun_detector_types,
        )
        # Evidence-local reuse keeps previous findings whose evidence did not touch
        # changed paths, then recomputes detector families that are valid for
        # changed-module slices. Changed-path findings from non-rerunnable detector
        # families are dropped rather than replayed stale. This is intentionally a
        # fast loop result, not a proof of full-context absence.
        findings = sort(
            [
                *EvidenceLocalFindingReuseAuthority.unchanged_findings(
                    cache_result.previous_findings,
                    changed_paths,
                ),
                *reuse_authority.retained_changed_findings(
                    cache_result.previous_findings,
                    changed_paths,
                ),
                *reuse_authority.changed_findings(
                    changed_findings,
                    changed_paths,
                ),
            ]
        )
        analysis_cache.store_partial(
            cache_result.cache_identity,
            cache_result.previous_cache_identity,
            findings,
        )
        return PartialCacheReuse(findings, cache_result.cache_identity)

    def _changed_findings(
        self,
        changed_paths: frozenset[str],
        *,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> list[RefactorFinding]:
        changed_modules = self._changed_modules(changed_paths)
        if not changed_modules:
            return []
        findings = analyze_detector_types(
            changed_modules,
            self._request.config,
            detector_types=detector_types,
            analysis_workers=self._request.analysis_workers,
            semantic_descent_source=(
                self._request.semantic_descent_source.with_latest_cached_graph()
            ),
            detector_type_minimum_auto_work_items=4,
        )
        if not self._request.report_roots:
            return findings
        return AnalysisPathScope(
            analysis_roots=self._request.roots,
            report_roots=self._request.report_roots,
        ).filter_findings(findings)

    def _changed_modules(self, changed_paths: frozenset[str]) -> ParsedModuleSet:
        modules: list[ParsedModule] = []
        seen_paths: set[Path] = set()
        for root, paths in (
            changed_path_root_assignment_paths_by_root(self._request.roots, changed_paths)
            .items()
        ):
            parser = PythonModuleRootParser.for_root(
                root,
                cache_dir=self._request.parse_cache_dir,
                use_parse_cache=self._request.use_parse_cache,
                source_policy=self._request.source_policy,
            )
            for module in parser.parsed_source_paths(paths):
                normalized_path = PythonModuleInputs.current().normalized_path(module.path)
                if normalized_path in seen_paths:
                    continue
                seen_paths.add(normalized_path)
                modules.append(module)
        return ParsedModuleSet(tuple(modules))


def changed_path_root_assignment_paths_by_root(roots: tuple[Path, ...], changed_paths: frozenset[str]) -> dict[Path, tuple[Path, ...]]:
    buckets: dict[Path, list[Path]] = {PythonModuleInputs.current().normalized_path(root): [] for root in roots}
    for path_text in sorted(changed_paths):
        path = Path(path_text)
        owner = _changed_path_root_assignment_owning_root(roots, path)
        buckets[owner].append(path)
    return {root: tuple(paths) for root, paths in buckets.items() if paths}


def _changed_path_root_assignment_owning_root(roots: tuple[Path, ...], path: Path) -> Path:
    candidate = PythonModuleInputs.current().normalized_path(path)
    for root in roots:
        resolved_root = PythonModuleInputs.current().normalized_path(root)
        if resolved_root.is_file():
            if candidate == resolved_root:
                return resolved_root
        elif candidate == resolved_root or candidate.is_relative_to(resolved_root):
            return resolved_root
    raise ValueError(f"changed source path is outside analysis roots: {path}")


@dataclass(frozen=True)
class PathRequestFindings(FastCacheQuestion[list[RefactorFinding]]):
    """A path request's findings: the cache's when it serves them, else analysed."""

    request: CachedPathAnalysisRequest

    def exact(self, result: ExactCacheHit) -> list[RefactorFinding]:
        return result.findings

    def partial(self, result: PartialCacheReuse) -> list[RefactorFinding]:
        return result.findings

    def miss(self) -> list[RefactorFinding]:
        request = self.request
        return analyze_modules_with_cache(
            request.roots,
            self.modules(),
            request.config,
            analysis_cache_dir=request.analysis_cache_dir,
            analysis_workers=request.analysis_workers,
            source_policy=request.source_policy,
            semantic_descent_source=request.semantic_descent_source,
        ).findings

    @abstractmethod
    def modules(self) -> ParsedModuleSet:
        """The request's parsed modules, parsed when the cache serves nothing."""
        raise NotImplementedError


class SingleRootFindings(PathRequestFindings):
    """Findings for one file or directory root."""

    def modules(self) -> ParsedModuleSet:
        request = self.request
        return parse_python_modules(
            request.roots[0],
            cache_dir=request.parse_cache_dir,
            use_parse_cache=request.use_parse_cache,
            source_policy=request.source_policy,
        )


class MultiRootFindings(PathRequestFindings):
    """Findings for several roots, their modules de-duplicated by path."""

    def modules(self) -> ParsedModuleSet:
        request = self.request
        return parse_python_module_roots(
            request.roots,
            cache_dir=request.parse_cache_dir,
            use_parse_cache=request.use_parse_cache,
            source_policy=request.source_policy,
        )


@ScanCache.scope()
def analyze_path(
    root: Path,
    config: DetectorConfig | None = None,
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    analysis_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
) -> list[RefactorFinding]:
    """Parse a filesystem root and return sorted refactor findings."""
    config = config or DetectorConfig()
    semantic_descent_source = semantic_descent_source_for_parse_cache(
        (root,),
        cache_dir,
        use_parse_cache,
        source_policy,
    )
    request = CachedPathAnalysisRequest(
        roots=(root,),
        config=config,
        parse_cache_dir=cache_dir,
        use_parse_cache=use_parse_cache,
        analysis_workers=analysis_workers,
        source_policy=source_policy,
        semantic_descent_source=semantic_descent_source,
    )
    with InstalledModule.cached_for_parse_cache(
        parse_cache_dir=cache_dir,
        use_parse_cache=use_parse_cache,
        scanned=root,
    ):
        return (
            FastCachedPathAnalysisAuthority(request)
            .result()
            .answer(SingleRootFindings(request))
        )


@ScanCache.scope()
def analyze_paths(
    roots: tuple[Path, ...],
    config: DetectorConfig | None = None,
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    analysis_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
) -> list[RefactorFinding]:
    """Parse multiple filesystem roots and return sorted refactor findings."""
    config = config or DetectorConfig()
    semantic_descent_source = semantic_descent_source_for_parse_cache(
        roots,
        cache_dir,
        use_parse_cache,
        source_policy,
    )
    request = CachedPathAnalysisRequest(
        roots=roots,
        config=config,
        parse_cache_dir=cache_dir,
        use_parse_cache=use_parse_cache,
        analysis_workers=analysis_workers,
        source_policy=source_policy,
        semantic_descent_source=semantic_descent_source,
    )
    with InstalledModule.cached_for_parse_cache(
        parse_cache_dir=cache_dir,
        use_parse_cache=use_parse_cache,
        scanned=roots[0] if roots else None,
    ):
        return (
            FastCachedPathAnalysisAuthority(request)
            .result()
            .answer(MultiRootFindings(request))
        )


def analyze_lean_export(path: Path) -> list[RefactorFinding]:
    """Load a Lean advisor export and return sorted refactor findings."""
    return findings_from_lean_export_path(path)


def plan_path(
    root: Path,
    config: DetectorConfig | None = None,
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
) -> list[RefactorPlan]:
    """Analyze a path and synthesize subsystem-level refactor plans."""
    return build_refactor_plans(
        analyze_path(
            root,
            config,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
        ),
        root,
    )


def plan_paths(
    roots: tuple[Path, ...],
    config: DetectorConfig | None = None,
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
) -> list[RefactorPlan]:
    """Analyze multiple paths and synthesize subsystem-level refactor plans."""
    return build_refactor_plans(
        analyze_paths(
            roots,
            config,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
        ),
        roots[0],
    )
