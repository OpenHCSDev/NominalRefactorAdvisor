"""Thread-safe shared resident caches and per-request ContextVar isolation.

Used by the shared resident analysis daemon (`ResidentAnalyzer`) so concurrent
read-only `--diff-base` requests share immutable, content-addressed `ParsedModule`
projections, `QueryModuleRecord` summaries, and horizontal-unification frontier
results inside ONE process without `os.chdir`, `sys.argv`, or `sys.stdout` races.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import _lru_cache_wrapper, lru_cache
import gc
import io
import os
from pathlib import Path
import sys
import threading
from typing import ClassVar, Self, TextIO, TypeVar


class ExecutionCancelled(Exception):
    """Raised cooperatively inside a worker when a client cancels or exits."""

    _caller_liveness: ClassVar[ContextVar[Callable[[], bool | None] | None]] = ContextVar(
        "nra_active_caller_liveness", default=None
    )

    @classmethod
    @contextmanager
    def guard_caller(cls, is_alive: Callable[[], bool | None]) -> Iterator[None]:
        token = cls._caller_liveness.set(is_alive)
        try:
            yield
        finally:
            cls._caller_liveness.reset(token)

    @classmethod
    def require_live_caller(cls, *, action: str = "writeback") -> None:
        probe = cls._caller_liveness.get()
        if probe is not None and probe() is False:
            raise cls(f"submitting client exited before {action}")


class ExecutionWorkingDirectory:
    """ContextVar-backed working directory replacing process-global `os.chdir`."""

    _current: ClassVar[ContextVar[Path | None]] = ContextVar(
        "nra_execution_cwd", default=None
    )

    @classmethod
    def current(cls) -> Path:
        active = cls._current.get()
        return active if active is not None else Path.cwd()

    @classmethod
    def resolve(cls, path: Path | str) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        return cls.current() / candidate

    @classmethod
    @contextmanager
    def activated(cls, directory: Path | str) -> Iterator[None]:
        token = cls._current.set(Path(directory))
        try:
            yield
        finally:
            cls._current.reset(token)


class ExecutionArgv:
    """ContextVar-backed argument vector replacing process-global `sys.argv` mutation."""

    _current: ClassVar[ContextVar[tuple[str, ...] | None]] = ContextVar(
        "nra_execution_argv", default=None
    )

    @classmethod
    def current(cls) -> tuple[str, ...]:
        active = cls._current.get()
        return active if active is not None else tuple(sys.argv[1:])

    @classmethod
    def subcommand_tail(cls, command: str) -> tuple[str, ...] | None:
        argv = cls.current()
        if argv and argv[0] == command:
            return argv[1:]
        return None

    @classmethod
    @contextmanager
    def activated(cls, argv: tuple[str, ...]) -> Iterator[None]:
        token = cls._current.set(argv)
        try:
            yield
        finally:
            cls._current.reset(token)


class ExecutionCancelToken:
    """Per-request cooperative cancellation signal checked across long phases."""

    _current: ClassVar[ContextVar[threading.Event | None]] = ContextVar(
        "nra_execution_cancel_event", default=None
    )

    @classmethod
    def check(cls, stage: str = "") -> None:
        event = cls._current.get()
        if event is not None and event.is_set():
            detail = f" during {stage}" if stage else ""
            raise ExecutionCancelled(f"execution cancelled{detail}")

    @classmethod
    def is_cancelled(cls) -> bool:
        event = cls._current.get()
        return event is not None and event.is_set()

    @classmethod
    @contextmanager
    def activated(cls, event: threading.Event) -> Iterator[None]:
        token = cls._current.set(event)
        try:
            yield
        finally:
            cls._current.reset(token)


class _ContextTextStream(io.TextIOBase):
    """Thread-safe stdout/stderr proxy routing writes to the active ContextVar buffer."""

    def __init__(self, fallback: TextIO, target: ContextVar[io.StringIO | None]) -> None:
        self._fallback = fallback
        self._target = target

    def _active(self) -> TextIO:
        buf = self._target.get()
        return buf if buf is not None else self._fallback

    def write(self, data: str) -> int:
        return self._active().write(data)

    def writelines(self, lines: object) -> None:
        self._active().writelines(lines)  # type: ignore[arg-type]

    def flush(self) -> None:
        self._active().flush()

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    encoding: str = "utf-8"


class ContextStreamCapture:
    """Install once in a multi-threaded resident process to capture per-thread stdio."""

    _stdout_var: ClassVar[ContextVar[io.StringIO | None]] = ContextVar(
        "nra_context_stdout", default=None
    )
    _stderr_var: ClassVar[ContextVar[io.StringIO | None]] = ContextVar(
        "nra_context_stderr", default=None
    )
    _installed: ClassVar[bool] = False
    _install_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def install(cls) -> None:
        with cls._install_lock:
            if cls._installed:
                return
            sys.stdout = _ContextTextStream(sys.stdout, cls._stdout_var)  # type: ignore[assignment]
            sys.stderr = _ContextTextStream(sys.stderr, cls._stderr_var)  # type: ignore[assignment]
            cls._installed = True

    @classmethod
    def is_installed(cls) -> bool:
        return cls._installed

    @classmethod
    @contextmanager
    def capture(cls) -> Iterator[tuple[io.StringIO, io.StringIO]]:
        cls.install()
        out, err = io.StringIO(), io.StringIO()
        out_token = cls._stdout_var.set(out)
        err_token = cls._stderr_var.set(err)
        try:
            yield out, err
        finally:
            cls._stdout_var.reset(out_token)
            cls._stderr_var.reset(err_token)


class ResidentWeightedValue(ABC):
    """Immutable value cached in `ResidentRepoStore` declaring its serialized byte weight."""

    __slots__ = ()

    @abstractmethod
    def resident_weight_bytes(self) -> int:
        """Estimated serialized byte weight used to bound resident RAM retention."""


class _BoundedLRU[K, V]:
    """Thread-safe bounded LRU cache."""

    _fork_readonly: ClassVar[bool] = False

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._entries: OrderedDict[K, V] = OrderedDict()

    def _is_full_locked(self) -> bool:
        return len(self._entries) >= self._capacity

    def get(self, key: K) -> V | None:
        if self._fork_readonly:
            return self._entries.get(key)
        with self._lock:
            entries = self._entries
            value = entries.get(key)
            if value is not None and self._is_full_locked():
                entries.move_to_end(key)
            return value

    def get_many(self, keys: Sequence[K]) -> dict[K, V]:
        if self._fork_readonly:
            entries = self._entries
            return {
                key: value
                for key in keys
                if (value := entries.get(key)) is not None
            }
        found: dict[K, V] = {}
        with self._lock:
            entries = self._entries
            touch = self._is_full_locked()
            for key in keys:
                value = entries.get(key)
                if value is not None:
                    if touch:
                        entries.move_to_end(key)
                    found[key] = value
        return found

    def values_snapshot(self) -> tuple[V, ...]:
        if self._fork_readonly:
            return tuple(self._entries.values())
        with self._lock:
            return tuple(self._entries.values())

    def put(self, key: K, value: V) -> None:
        if self._fork_readonly:
            return
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def put_many(self, pairs: Sequence[tuple[K, V]]) -> None:
        if self._fork_readonly or not pairs:
            return
        with self._lock:
            entries = self._entries
            cap = self._capacity
            for key, value in pairs:
                entries[key] = value
                entries.move_to_end(key)
            while len(entries) > cap:
                entries.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class _WeightedBoundedLRU[K, WeightedV: ResidentWeightedValue](_BoundedLRU[K, WeightedV]):
    """Thread-safe LRU bounded by both entry count and cumulative serialized byte weight."""

    def __init__(
        self,
        capacity: int,
        *,
        max_weight: int,
        max_entry_weight: int,
    ) -> None:
        super().__init__(capacity)
        self._max_weight = max_weight
        self._max_entry_weight = max_entry_weight
        self._weights: dict[K, int] = {}
        self._total_weight = 0

    def _evict_to_budget_locked(self) -> None:
        entries = self._entries
        weights = self._weights
        cap = self._capacity
        max_weight = self._max_weight
        while len(entries) > cap or self._total_weight > max_weight:
            evicted_key, _ = entries.popitem(last=False)
            self._total_weight -= weights.pop(evicted_key, 0)

    def _insert_weighted_locked(self, key: K, value: WeightedV) -> None:
        weight = value.resident_weight_bytes()
        if weight > self._max_entry_weight:
            old_weight = self._weights.pop(key, None)
            if old_weight is not None:
                self._entries.pop(key, None)
                self._total_weight -= old_weight
            return
        old_weight = self._weights.get(key)
        if old_weight is not None:
            self._total_weight -= old_weight
        self._entries[key] = value
        self._entries.move_to_end(key)
        self._weights[key] = weight
        self._total_weight += weight

    def _is_full_locked(self) -> bool:
        return (
            len(self._entries) >= self._capacity
            or self._total_weight >= self._max_weight
        )

    def put(self, key: K, value: WeightedV) -> None:
        if self._fork_readonly:
            return
        with self._lock:
            self._insert_weighted_locked(key, value)
            self._evict_to_budget_locked()

    def put_many(self, pairs: Sequence[tuple[K, WeightedV]]) -> None:
        if self._fork_readonly or not pairs:
            return
        with self._lock:
            for key, value in pairs:
                self._insert_weighted_locked(key, value)
            self._evict_to_budget_locked()

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._weights.clear()
            self._total_weight = 0
            return count


class ResidentRepoStore:
    """Process-resident immutable content-addressed cache shared across concurrent requests.

    Disabled by default for one-shot CLI processes (`_enabled = False`) so one-shot
    commands pay zero extra retention; enabled once by `ResidentAnalyzer` at startup.
    """

    _DEFAULT_FAMILY_BATCH_CAPACITY: ClassVar[int] = 32_768
    _DEFAULT_FAMILY_BATCH_MAX_BYTES: ClassVar[int] = 48 * 1024 * 1024
    _DEFAULT_FAMILY_BATCH_MAX_ENTRY_BYTES: ClassVar[int] = 512 * 1024

    _enabled: ClassVar[bool] = False
    _writable: ClassVar[bool] = True
    _semantic_hashes: ClassVar[_BoundedLRU[tuple[str, str], str]] = _BoundedLRU(8192)
    _query_records: ClassVar[_BoundedLRU[tuple[str, str, object, str], object]] = _BoundedLRU(8192)
    _unification: ClassVar[_BoundedLRU[tuple[str, str, str, int], object]] = _BoundedLRU(32)
    _external_members: ClassVar[_BoundedLRU[tuple[str, int, int], frozenset[str]]] = _BoundedLRU(512)
    _family_batches: ClassVar[_WeightedBoundedLRU[tuple[str, str], ResidentWeightedValue]] = (
        _WeightedBoundedLRU(
            32_768,
            max_weight=16 * 1024 * 1024,
            max_entry_weight=128 * 1024,
        )
    )
    _family_signatures: ClassVar[_BoundedLRU[str, str]] = _BoundedLRU(200_000)
    _family_tokens: ClassVar[_BoundedLRU[tuple[str, str, str, object, str], str]] = _BoundedLRU(200_000)
    _module_family_sigs: ClassVar[_BoundedLRU[tuple[str, str, str], dict[object, str]]] = _BoundedLRU(8192)
    _class_family_indexes: ClassVar[
        _BoundedLRU[tuple[int, ...], tuple[tuple[object, ...], frozenset[int], object]]
    ] = _BoundedLRU(1)
    _module_class_headers: ClassVar[_BoundedLRU[tuple[str, str], object]] = _BoundedLRU(4)
    _query_shard_digests: ClassVar[_BoundedLRU[tuple[str, str, str], bytes]] = _BoundedLRU(16384)
    _unification_stages: ClassVar[
        _BoundedLRU[tuple[str, str, str, tuple[str, ...], str], object]
    ] = _BoundedLRU(64)
    _type_comparisons: ClassVar[_BoundedLRU[tuple[object, str, str, object], tuple[object, object]]] = _BoundedLRU(32)
    _clearable_caches: ClassVar[list[Callable[[], int]]] = []

    @classmethod
    def register_clearable(cls, clear_fn: Callable[[], int]) -> None:
        """Register a process-global cache clearer invoked on `ResidentRepoStore.shed()`."""
        cls._clearable_caches.append(clear_fn)

    @classmethod
    def enable(
        cls,
        *,
        semantic_hash_capacity: int = 8192,
        query_record_capacity: int = 8192,
        unification_capacity: int = 32,
        family_batch_capacity: int = 32_768,
        family_batch_max_bytes: int = 48 * 1024 * 1024,
        family_batch_max_entry_bytes: int = 512 * 1024,
        family_signature_capacity: int = 200_000,
    ) -> None:
        cls._semantic_hashes = _BoundedLRU(semantic_hash_capacity)
        cls._query_records = _BoundedLRU(query_record_capacity)
        cls._unification = _BoundedLRU(unification_capacity)
        cls._family_batches = _WeightedBoundedLRU(
            family_batch_capacity,
            max_weight=family_batch_max_bytes,
            max_entry_weight=family_batch_max_entry_bytes,
        )
        cls._family_signatures = _BoundedLRU(family_signature_capacity)
        cls._family_tokens = _BoundedLRU(family_signature_capacity)
        cls._module_family_sigs = _BoundedLRU(query_record_capacity)
        cls._class_family_indexes = _BoundedLRU(1)
        cls._module_class_headers = _BoundedLRU(4)
        cls._query_shard_digests = _BoundedLRU(query_record_capacity * 2)
        cls._unification_stages = _BoundedLRU(max(unification_capacity * 2, 64))
        cls._type_comparisons = _BoundedLRU(32)
        cls._enabled = True
        cls._writable = True
        _BoundedLRU._fork_readonly = False

    @classmethod
    def can_write(cls) -> bool:
        return cls._enabled and cls._writable

    @classmethod
    def freeze_for_forked_child(cls) -> None:
        """Keep inherited parent cache entries readable in forked children while
        dropping writes and LRU mutations that would dirty parent COW pages."""
        cls._writable = False
        _BoundedLRU._fork_readonly = True

    @classmethod
    def disable(cls) -> None:
        cls._enabled = False
        cls.shed()

    @classmethod
    def is_enabled(cls) -> bool:
        return cls._enabled

    @classmethod
    def get_semantic_hash(cls, module_name: str, source_signature: str) -> str | None:
        if not cls._enabled:
            return None
        return cls._semantic_hashes.get((module_name, source_signature))

    @classmethod
    def put_semantic_hash(
        cls,
        module_name: str,
        source_signature: str,
        semantic_hash: str,
    ) -> None:
        if not cls._enabled:
            return
        cls._semantic_hashes.put((module_name, source_signature), semantic_hash)

    @classmethod
    def get_query_record[RecordT](
        cls,
        bucket_name: str,
        cache_key: str,
        inputs: object,
        source_digest: str,
    ) -> RecordT | None:
        if not cls._enabled:
            return None
        return cls._query_records.get(  # type: ignore[return-value]
            (bucket_name, cache_key, inputs, source_digest)
        )

    @classmethod
    def put_query_record(
        cls,
        bucket_name: str,
        cache_key: str,
        inputs: object,
        source_digest: str,
        record: object,
    ) -> None:
        if not cls._enabled:
            return
        cls._query_records.put((bucket_name, cache_key, inputs, source_digest), record)

    @classmethod
    def get_unification[ResultT](
        cls, root_text: str, prod_digest: str, code: str, limit: int
    ) -> ResultT | None:
        if not cls._enabled:
            return None
        return cls._unification.get(  # type: ignore[return-value]
            (root_text, prod_digest, code, limit)
        )

    @classmethod
    def put_unification(
        cls, root_text: str, prod_digest: str, code: str, limit: int, value: object
    ) -> None:
        if not cls._enabled:
            return
        cls._unification.put((root_text, prod_digest, code, limit), value)

    @classmethod
    def get_external_members(
        cls, module_name: str, mtime_ns: int, size: int
    ) -> frozenset[str] | None:
        return cls._external_members.get((module_name, mtime_ns, size))

    @classmethod
    def put_external_members(
        cls, module_name: str, mtime_ns: int, size: int, members: frozenset[str]
    ) -> None:
        cls._external_members.put((module_name, mtime_ns, size), members)

    @classmethod
    def get_family_token(
        cls,
        identity_path: str,
        module_name: str,
        source_signature: str,
        family: object,
        demand_signature: str = "",
    ) -> str | None:
        if not cls._enabled:
            return None
        return cls._family_tokens.get(
            (identity_path, module_name, source_signature, family, demand_signature)
        )

    @classmethod
    def get_family_tokens_many(
        cls,
        keys: Sequence[tuple[str, str, str, object, str]],
    ) -> dict[tuple[str, str, str, object, str], str]:
        if not cls._enabled:
            return {}
        return cls._family_tokens.get_many(keys)

    @classmethod
    def put_family_tokens(
        cls,
        pairs: Sequence[tuple[tuple[str, str, str, object, str], str]],
    ) -> None:
        if not cls._enabled:
            return
        cls._family_tokens.put_many(pairs)

    @classmethod
    def get_family_batch(
        cls, token: str, checkout_key: str
    ) -> ResidentWeightedValue | None:
        if not cls._enabled:
            return None
        return cls._family_batches.get((token, checkout_key))

    @classmethod
    def get_family_batches_many(
        cls, keys: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], ResidentWeightedValue]:
        if not cls._enabled:
            return {}
        return cls._family_batches.get_many(keys)

    @classmethod
    def put_family_batch(
        cls, token: str, checkout_key: str, batch: ResidentWeightedValue
    ) -> None:
        if not cls._enabled:
            return
        cls._family_batches.put((token, checkout_key), batch)

    @classmethod
    def put_family_batches_many(
        cls, pairs: Sequence[tuple[tuple[str, str], ResidentWeightedValue]]
    ) -> None:
        if not cls._enabled:
            return
        cls._family_batches.put_many(pairs)

    @classmethod
    def get_family_signature(cls, token: str) -> str | None:
        if not cls._enabled:
            return None
        return cls._family_signatures.get(token)

    @classmethod
    def get_family_signatures_many(cls, tokens: Sequence[str]) -> dict[str, str]:
        if not cls._enabled:
            return {}
        return cls._family_signatures.get_many(tokens)

    @classmethod
    def put_family_signature(cls, token: str, signature: str) -> None:
        if not cls._enabled:
            return
        cls._family_signatures.put(token, signature)

    @classmethod
    def put_family_signatures_many(
        cls, pairs: Sequence[tuple[str, str]]
    ) -> None:
        if not cls._enabled:
            return
        cls._family_signatures.put_many(pairs)

    @classmethod
    def get_module_family_sigs_many(
        cls,
        mod_keys: Sequence[tuple[str, str, str]],
    ) -> list[dict[object, str] | None]:
        if not cls._enabled:
            return [None] * len(mod_keys)
        cache = cls._module_family_sigs
        if not cls._writable:
            entries = cache._entries
            return [entries.get(key) for key in mod_keys]
        with cache._lock:
            entries = cache._entries
            return [entries.get(key) for key in mod_keys]

    @classmethod
    def put_module_family_sigs_many(
        cls,
        updates: Sequence[tuple[tuple[str, str, str], object, str]],
    ) -> None:
        if not cls.can_write() or not updates:
            return
        cache = cls._module_family_sigs
        with cache._lock:
            entries = cache._entries
            cap = cache._capacity
            for mod_key, family, sig in updates:
                bucket = entries.get(mod_key)
                if bucket is None:
                    bucket = {}
                    entries[mod_key] = bucket
                bucket[family] = sig
            while len(entries) > cap:
                entries.popitem(last=False)

    @classmethod
    def get_class_family_index(
        cls,
        key: tuple[int, ...],
    ) -> tuple[tuple[object, ...], frozenset[int], object] | None:
        if not cls._enabled:
            return None
        return cls._class_family_indexes.get(key)

    @classmethod
    def iter_class_family_indexes(
        cls,
    ) -> tuple[tuple[tuple[object, ...], frozenset[int], object], ...]:
        if not cls._enabled:
            return ()
        return cls._class_family_indexes.values_snapshot()

    @classmethod
    def put_class_family_index(
        cls,
        key: tuple[int, ...],
        entry: tuple[tuple[object, ...], frozenset[int], object],
    ) -> None:
        if not cls._enabled:
            return
        cls._class_family_indexes.put(key, entry)

    @classmethod
    def get_module_class_headers[ResultT](
        cls, tag: str, digest: str
    ) -> ResultT | None:
        if not cls._enabled:
            return None
        return cls._module_class_headers.get((tag, digest))  # type: ignore[return-value]

    @classmethod
    def put_module_class_headers(
        cls, tag: str, digest: str, value: object
    ) -> None:
        if not cls._enabled:
            return
        cls._module_class_headers.put((tag, digest), value)

    @classmethod
    def get_query_shard_digest(
        cls, tag: str, path_key: str, source_digest: str
    ) -> bytes | None:
        if not cls._enabled:
            return None
        return cls._query_shard_digests.get((tag, path_key, source_digest))

    @classmethod
    def put_query_shard_digest(
        cls, tag: str, path_key: str, source_digest: str, digest: bytes
    ) -> None:
        if not cls._enabled:
            return
        cls._query_shard_digests.put((tag, path_key, source_digest), digest)

    @classmethod
    def get_unification_stage[ResultT](
        cls,
        stage: str,
        root_text: str,
        code: str,
        subtrees: tuple[str, ...],
        input_digest: str,
    ) -> ResultT | None:
        if not cls._enabled:
            return None
        return cls._unification_stages.get(  # type: ignore[return-value]
            (stage, root_text, code, subtrees, input_digest)
        )

    @classmethod
    def put_unification_stage(
        cls,
        stage: str,
        root_text: str,
        code: str,
        subtrees: tuple[str, ...],
        input_digest: str,
        value: object,
    ) -> None:
        if not cls._enabled:
            return
        cls._unification_stages.put(
            (stage, root_text, code, subtrees, input_digest), value
        )

    @classmethod
    def get_type_comparison[ResultT](
        cls,
        fork_point: object,
        head_digest: str,
        base_digest: str,
        baseline_inputs_key: object,
    ) -> ResultT | None:
        if not cls._enabled:
            return None
        return cls._type_comparisons.get(  # type: ignore[return-value]
            (fork_point, head_digest, base_digest, baseline_inputs_key)
        )

    @classmethod
    def put_type_comparison(
        cls,
        fork_point: object,
        head_digest: str,
        base_digest: str,
        baseline_inputs_key: object,
        result: tuple[object, object],
    ) -> None:
        if not cls._enabled:
            return
        cls._type_comparisons.put(
            (fork_point, head_digest, base_digest, baseline_inputs_key),
            result,
        )

    @classmethod
    def _clear_side_specific_heavy_caches(cls) -> int:
        return (
            cls._query_records.clear()
            + cls._class_family_indexes.clear()
            + cls._module_class_headers.clear()
            + cls._unification_stages.clear()
            + sum(clear_fn() for clear_fn in cls._clearable_caches)
        )

    @classmethod
    def _clear_heavy_caches(cls) -> int:
        return (
            cls._clear_side_specific_heavy_caches()
            + cls._family_batches.clear()
            + cls._family_signatures.clear()
            + cls._family_tokens.clear()
            + cls._module_family_sigs.clear()
        )

    @classmethod
    def trim_between_sides(cls) -> int:
        """Release side-specific heavy caches between head and base analysis while
        preserving content-addressed compact projection caches shared across unchanged
        modules."""
        evicted = cls._clear_side_specific_heavy_caches()
        if evicted > 0:
            gc.collect(1)
        return evicted

    @classmethod
    def trim_post_job(cls, *, run_gc: bool = True) -> int:
        """Release heavy disk-backed and per-run caches between jobs while preserving
        compact cross-job identity, shard-digest, and type-comparison caches."""
        evicted = cls._clear_heavy_caches()
        if run_gc and evicted > 0:
            gc.collect()
        return evicted

    @classmethod
    def shed(cls) -> int:
        """Drop all resident cached entries under host memory pressure."""
        evicted = (
            cls._clear_heavy_caches()
            + cls._semantic_hashes.clear()
            + cls._unification.clear()
            + cls._external_members.clear()
            + cls._query_shard_digests.clear()
            + cls._type_comparisons.clear()
        )
        if evicted > 0:
            gc.collect()
        return evicted


_CachedReturnT = TypeVar("_CachedReturnT")


def sheddable_lru_cache(
    maxsize: int | None = 128,
) -> Callable[[Callable[..., _CachedReturnT]], _lru_cache_wrapper[_CachedReturnT]]:
    """Bounded `lru_cache` registered with `ResidentRepoStore.shed()` so it never pins arenas."""

    def _decorate(
        fn: Callable[..., _CachedReturnT],
    ) -> _lru_cache_wrapper[_CachedReturnT]:
        wrapped = lru_cache(maxsize=maxsize)(fn)

        def _clear() -> int:
            size = wrapped.cache_info().currsize
            if size:
                wrapped.cache_clear()
            return size

        ResidentRepoStore.register_clearable(_clear)
        return wrapped

    return _decorate


def _restore_singleton_value[SingletonT: SingletonValue](
    singleton_type: type[SingletonT],
) -> SingletonT:
    return singleton_type()


class SingletonValue:
    """Zero-field immutable value with one canonical instance per concrete class (pickle-safe)."""

    __slots__ = ()
    _singleton_instance: ClassVar[Self | None] = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._singleton_instance = None

    def __new__(cls) -> Self:
        instance = cls._singleton_instance
        if instance is None:
            instance = super().__new__(cls)
            cls._singleton_instance = instance
        return instance

    def __reduce__(
        self,
    ) -> tuple[Callable[[type[Self]], Self], tuple[type[Self]]]:
        return (_restore_singleton_value, (type(self),))


if sys.platform != "win32":
    os.register_at_fork(after_in_child=ResidentRepoStore.freeze_for_forked_child)
