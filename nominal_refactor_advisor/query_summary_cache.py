from __future__ import annotations

import ast
import hashlib
import os
import pickle
import sqlite3
import tempfile
import threading
import time
import zlib
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    SourceModule,
    is_sqlite_corruption_error,
    unlink_sqlite_db_files,
)
from nominal_refactor_advisor.cli_progress import CliProgress
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_ast import (
    _summarize_module,
    compile_summary_request,
)
from nominal_refactor_advisor.query_compilation import (
    ForeignSyntaxSkip,
    ModuleCompilationOutcome,
    ModuleSummary,
    ModuleSummaryInput,
    ModuleSummaryPreparation,
    ModuleSummaryRequest,
    PendingModuleSummary,
    SourceModuleSummaryRequest,
    SourceSummaryInput,
    SummaryInput,
    query_runtime_identity,
)
from nominal_refactor_advisor.query_external import (
    ExternalModuleClasses,
    ExternalModuleSource,
)
from nominal_refactor_advisor.query_records import (
    QueryModuleRecord,
    query_cache_revision,
)
from nominal_refactor_advisor.query_syntax import (
    QuerySourceSnapshot,
    QuerySourceText,
    QuerySyntaxInput,
    _RootSyntaxStamps,
    _SourceSyntaxStamp,
    decode_pickle_record,
)
from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.worker_plan import ReceivingAnalysisWorkerPlan

_ENSURED_SHARD_DIRS: set[Path] = set()


def _sharded_cache_path(directory: Path, bucket: str, cache_key: str) -> Path:
    return directory / bucket / cache_key[:2] / f"{cache_key}.pkl"


def _write_pickle_atomic(
    path: Path, payload: object, ensured_dirs: set[Path] | None = None
) -> None:
    parent = path.parent
    if ensured_dirs is None or parent not in ensured_dirs:
        parent.mkdir(parents=True, exist_ok=True)
        if ensured_dirs is not None:
            ensured_dirs.add(parent)
    raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    temporary = tempfile.NamedTemporaryFile(
        dir=parent, prefix=path.name, suffix=".tmp", delete=False
    )
    tmp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(raw)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


DB_FILENAME: str = "summaries.sqlite3"

_COMPRESSED_MAGIC: bytes = b"NRAZ"

_CHUNK_SIZE: int = 500

_KEEP_RECENT_DBS: int = 2

_PRUNE_MIN_AGE_SECONDS: float = 120.0

_SCHEMA_SQL: str = (
    "CREATE TABLE IF NOT EXISTS records ("
    "bucket TEXT NOT NULL, "
    "cache_key TEXT NOT NULL, "
    "payload BLOB NOT NULL, "
    "PRIMARY KEY (bucket, cache_key)"
    ") WITHOUT ROWID"
)

_conns: dict[tuple[int, int, Path], sqlite3.Connection] = {}

_initialized_dbs: set[tuple[int, int, Path]] = set()

_pruned_dirs: set[tuple[int, Path]] = set()

def _db_filename() -> str:
    revision = query_cache_revision(_summarize_module.__module__)[:16]
    return f"summaries-{revision}.sqlite3"

def _encode_blob(raw: bytes) -> bytes:
    return _COMPRESSED_MAGIC + zlib.compress(raw, level=1)

def _decode_blob(payload: bytes | memoryview) -> bytes | None:
    raw = bytes(payload)
    if raw.startswith(_COMPRESSED_MAGIC):
        try:
            return zlib.decompress(raw[len(_COMPRESSED_MAGIC) :])
        except zlib.error:
            return None
    return raw

def _prune_stale_dbs(directory: Path, current_name: str) -> None:
    prune_key = (os.getpid(), directory)
    if prune_key in _pruned_dirs:
        return
    _pruned_dirs.add(prune_key)
    now = time.time()
    try:
        candidates: list[tuple[float, Path]] = []
        legacy = directory / DB_FILENAME
        if legacy.is_file() and legacy.name != current_name:
            if now - legacy.stat().st_mtime >= _PRUNE_MIN_AGE_SECONDS:
                for suffix in ("", "-wal", "-shm"):
                    Path(f"{legacy}{suffix}").unlink(missing_ok=True)
        for entry in directory.glob("summaries-*.sqlite3"):
            if entry.name == current_name:
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            candidates.append((mtime, entry))
        candidates.sort(reverse=True)
        for mtime, stale in candidates[_KEEP_RECENT_DBS - 1 :]:
            if now - mtime < _PRUNE_MIN_AGE_SECONDS:
                continue
            for suffix in ("", "-wal", "-shm"):
                Path(f"{stale}{suffix}").unlink(missing_ok=True)
    except OSError:
        pass

def close_all() -> None:
    """Close cached connections in this process before `fork()` so children never inherit WAL FDs."""
    pid = os.getpid()
    for key in tuple(_conns):
        if key[0] != pid:
            continue
        conn = _conns.pop(key)
        _initialized_dbs.discard(key)
        try:
            conn.close()
        except sqlite3.Error:
            pass

def _discard_inherited_state() -> None:
    """Drop parent-PID handles after `os.fork()`."""
    pid = os.getpid()
    for key in [k for k in _conns if k[0] != pid]:
        _conns.pop(key, None)
    for key in [k for k in _initialized_dbs if k[0] != pid]:
        _initialized_dbs.discard(key)

def _quarantine_corrupted_db(directory: Path) -> None:
    pid = os.getpid()
    for key in [k for k in _conns if k[0] == pid and k[2] == directory]:
        conn = _conns.pop(key, None)
        _initialized_dbs.discard(key)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
    unlink_sqlite_db_files(directory / _db_filename())

def _evict_keys(
    directory: Path, bad_keys: Sequence[tuple[str, str]]
) -> None:
    if not bad_keys:
        return
    conn = _connect(directory, create=False)
    if conn is None:
        return
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany(
            "DELETE FROM records WHERE bucket = ? AND cache_key = ?",
            bad_keys,
        )
        conn.execute("COMMIT")
    except sqlite3.Error as exc:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        if is_sqlite_corruption_error(exc):
            _quarantine_corrupted_db(directory)

def _connect(
    directory: Path, *, create: bool, _retry_on_corruption: bool = True
) -> sqlite3.Connection | None:
    key = (os.getpid(), threading.get_ident(), directory)
    conn = _conns.get(key)
    if conn is not None:
        if create and key not in _initialized_dbs:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(_SCHEMA_SQL)
                _initialized_dbs.add(key)
            except sqlite3.Error as exc:
                if _retry_on_corruption and is_sqlite_corruption_error(exc):
                    _quarantine_corrupted_db(directory)
                    return _connect(
                        directory, create=create, _retry_on_corruption=False
                    )
                return None
        return conn
    db_path = directory / _db_filename()
    if not create and not db_path.is_file():
        return None
    try:
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA mmap_size=0")
        conn.execute("PRAGMA cache_size=-65536")
        conn.execute("PRAGMA temp_store=MEMORY")
        if create:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(_SCHEMA_SQL)
            _initialized_dbs.add(key)
        _conns[key] = conn
        return conn
    except sqlite3.Error as exc:
        if is_sqlite_corruption_error(exc):
            _quarantine_corrupted_db(directory)
            if create and _retry_on_corruption:
                return _connect(
                    directory, create=create, _retry_on_corruption=False
                )
        return None
    except OSError:
        return None

def load_many(
    directory: Path, keys: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], bytes]:
    if not keys:
        return {}
    conn = _connect(directory, create=False)
    if conn is None:
        return {}
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for bucket, cache_key in keys:
        by_bucket[bucket].append(cache_key)
    found: dict[tuple[str, str], bytes] = {}
    bad_keys: list[tuple[str, str]] = []
    try:
        for bucket, bucket_keys in by_bucket.items():
            for start in range(0, len(bucket_keys), _CHUNK_SIZE):
                chunk = bucket_keys[start : start + _CHUNK_SIZE]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT cache_key, payload FROM records "
                    f"WHERE bucket = ? AND cache_key IN ({placeholders})",
                    (bucket, *chunk),
                )
                for cache_key, payload in rows:
                    decoded = _decode_blob(payload)
                    if decoded is None:
                        bad_keys.append((bucket, cache_key))
                    else:
                        found[(bucket, cache_key)] = decoded
    except sqlite3.Error as exc:
        if is_sqlite_corruption_error(exc):
            _quarantine_corrupted_db(directory)
            return {}
        return found
    if bad_keys:
        _evict_keys(directory, bad_keys)
    return found

def load_one(directory: Path, bucket: str, cache_key: str) -> bytes | None:
    conn = _connect(directory, create=False)
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT payload FROM records WHERE bucket = ? AND cache_key = ?",
            (bucket, cache_key),
        ).fetchone()
    except sqlite3.Error as exc:
        if is_sqlite_corruption_error(exc):
            _quarantine_corrupted_db(directory)
        return None
    if row is None:
        return None
    decoded = _decode_blob(row[0])
    if decoded is None:
        _evict_keys(directory, ((bucket, cache_key),))
        return None
    return decoded

def store_many(
    directory: Path, rows: Sequence[tuple[str, str, bytes]]
) -> bool:
    if not rows:
        return True
    compressed_rows = [
        (bucket, cache_key, _encode_blob(payload))
        for bucket, cache_key, payload in rows
    ]
    for attempt in range(2):
        conn = _connect(directory, create=True)
        if conn is None:
            return False
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.executemany(
                "INSERT OR REPLACE INTO records (bucket, cache_key, payload) VALUES (?, ?, ?)",
                compressed_rows,
            )
            conn.execute("COMMIT")
            _prune_stale_dbs(directory, _db_filename())
            return True
        except sqlite3.Error as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if attempt == 0:
                if is_sqlite_corruption_error(exc):
                    _quarantine_corrupted_db(directory)
                    continue
                # Reopen connection cleanly on transient WAL/lock failure before retrying once.
                key = (os.getpid(), threading.get_ident(), directory)
                stale = _conns.pop(key, None)
                _initialized_dbs.discard(key)
                if stale is not None:
                    try:
                        stale.close()
                    except sqlite3.Error:
                        pass
                continue
            CliProgress.phase(
                f"Warning: summary SQLite write failed for {len(rows)} record(s): {exc}"
            )
            return False
    return False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=close_all,
        after_in_child=_discard_inherited_state,
    )


class _ModuleSummaries:
    """One compilation authority, also used when persistence is disabled."""

    def __init__(self) -> None:
        self.hit_count = 0
        self.compiled_count = 0
        self.parsed_count = 0
        self._syntax: dict[str, bytes] = {}
        self._trees: OrderedDict[str, ast.Module] = OrderedDict()

    def get(self, inputs: SummaryInput) -> ModuleSummary | None:
        return None

    def external_classes(self, source: ExternalModuleSource) -> ExternalModuleClasses | None:
        return source.compile()

    def external_classes_batch(
        self, sources: Sequence[ExternalModuleSource]
    ) -> dict[str, ExternalModuleClasses]:
        results: dict[str, ExternalModuleClasses] = {}
        for source in sources:
            compiled = self.external_classes(source)
            if compiled is not None:
                results[source.inputs.identity.import_name] = compiled
        return results

    def syntax_for(self, inputs: QuerySyntaxInput) -> bytes:
        """Recover the original positioned syntax only when context changes."""
        return self._syntax[inputs.cache_key]

    _MAX_RETAINED_TREES: ClassVar[int] = 64

    def tree_for(self, snapshot: QuerySourceSnapshot) -> ast.Module:
        """Retain a bounded LRU window of syntax trees requested for rendering or inspection."""
        key = snapshot.syntax_input.cache_key
        tree = self._trees.get(key)
        if tree is not None:
            self._trees.move_to_end(key)
            return tree
        tree = snapshot.recover_snapshot_tree(self.syntax_for)
        self._trees[key] = tree
        if len(self._trees) > self._MAX_RETAINED_TREES:
            self._trees.popitem(last=False)
        return tree

    def clear_transient_trees(self) -> None:
        """Drop cached ASTs so resident summary authorities do not retain bulk parse pools."""
        self._trees.clear()

    def source_inputs_for(
        self, identity: PythonModulePathIdentity, roots: frozenset[str], *, source_digest: str
    ) -> SourceSummaryInput:
        return SourceSummaryInput.from_source(
            identity, roots, source_digest=source_digest,
            producer_revision=query_cache_revision(_summarize_module.__module__),
        )

    def inputs_for(
        self, identity: PythonModulePathIdentity, syntax_digest: str, roots: frozenset[str],
        *, source_digest: str,
    ) -> ModuleSummaryInput:
        return ModuleSummaryInput.from_digest(
            identity, syntax_digest, roots, source_digest=source_digest,
            producer_revision=query_cache_revision(_summarize_module.__module__),
        )

    def prepare_tree(
        self, identity: PythonModulePathIdentity, tree: ast.Module, roots: frozenset[str],
        *, source_text: QuerySourceText,
    ) -> tuple[ModuleSummaryInput, ModuleSummaryPreparation]:
        syntax = ModuleSummaryInput.syntax_bytes(tree)
        inputs = self.inputs_for(
            identity, hashlib.sha256(syntax).hexdigest(), roots, source_digest=source_text.digest
        )
        summary = self.get(inputs)
        return inputs, summary if summary is not None else ModuleSummaryRequest(
            inputs=inputs, syntax=syntax, source_text=source_text
        )

    def iter_prepared(
        self, sources: Sequence[_QuerySource], roots: frozenset[str]
    ) -> Iterator[tuple[_QuerySource, ModuleSummaryPreparation]]:
        for source in sources:
            yield source, source.prepare_summary(self, roots)

    def prepare_all(
        self, sources: Sequence[_QuerySource], roots: frozenset[str]
    ) -> tuple[ModuleSummaryPreparation, ...]:
        return tuple(prep for _, prep in self.iter_prepared(sources, roots))

    def worker_compiler(self) -> Callable[[PendingModuleSummary], ModuleCompilationOutcome]:
        return compile_summary_request

    def publish_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        if syntax:
            self._syntax[summary.inputs.cache_key] = syntax

    def before_parallel_compile(self) -> None:
        """Hook before forking worker processes for independent module compilation."""

    def flush_published(self) -> None:
        """Persist any staged compiled records."""

    def complete(
        self, preparations: Sequence[ModuleSummaryPreparation],
    ) -> tuple[ModuleSummary, ...]:
        """Only misses enter the bounded worker plan; publish in one batched transaction."""
        compiled, _skipped = self.complete_with_skips(preparations)
        return tuple(preparation.finish(compiled) for preparation in preparations)

    def complete_with_skips(
        self, preparations: Sequence[ModuleSummaryPreparation],
    ) -> tuple[dict[SummaryInput, ModuleSummary], tuple[ForeignSyntaxSkip, ...]]:
        """Compile pending misses, recording non-Python-3 foreign syntax files cleanly."""
        requests = {
            request.inputs: request
            for preparation in preparations
            for request in preparation.pending()
        }
        scope_hint = (
            " (for a known file, pass --root <file.py> to compile 1 module)"
            if len(preparations) > 1 and len(requests) >= 50
            else ""
        )
        CliProgress.phase(
            f"Summaries: {len(preparations)} modules; {len(requests)} need compilation{scope_hint}"
        )
        if not requests:
            return {}, ()
        self.before_parallel_compile()
        plan = ReceivingAnalysisWorkerPlan(
            0,
            len(requests),
            minimum_auto_work_items=32,
            max_auto_worker_count=min(6, max(1, len(requests) // 24)),
        )
        results = plan.map(self.worker_compiler(), requests.values())
        compiled: dict[SummaryInput, ModuleSummary] = {}
        skipped: list[ForeignSyntaxSkip] = []

        def _on_compiled(
            request: PendingModuleSummary,
            summary: ModuleSummary,
            syntax: bytes,
        ) -> None:
            request.inputs.verify_compiled(summary, syntax)
            self.publish_compiled(summary, syntax)
            self.compiled_count += 1
            self.parsed_count += request.parsed_source_count
            compiled[request.inputs] = summary

        for request, result in zip(requests.values(), results, strict=True):
            result.record_into(
                request,
                on_compiled=_on_compiled,
                on_skipped=skipped.append,
            )
        self.flush_published()
        return compiled, tuple(skipped)

    def report_reads(self) -> None:
        """Nonpersistent queries perform no cached record reads."""

    def root_stamps(self, root: Path, include_tests: bool) -> _RootSyntaxStamps:
        return _RootSyntaxStamps({})

    def save_root_stamps(self, root: Path, include_tests: bool, stamps: _RootSyntaxStamps) -> None:
        """Nonpersistent queries publish no disk syntax stamps."""




class _CachedModuleSummaries(_ModuleSummaries):
    def __init__(self, directory: Path) -> None:
        super().__init__()
        self.directory = directory
        self.lookups = 0
        self.seconds = 0.0
        self.reported_at = time.perf_counter()
        self._prefetched_blobs: dict[tuple[str, str], bytes] | None = None
        self._prefetched_keys: frozenset[tuple[str, str]] | None = None
        self._backfill_rows: list[tuple[str, str, bytes]] = []
        self._pending_store_rows: list[tuple[str, str, bytes]] = []

    def before_parallel_compile(self) -> None:
        close_all()

    def report_reads(self) -> None:
        self.report()

    def _syntax_path(self, inputs: QuerySyntaxInput) -> Path:
        return _sharded_cache_path(self.directory, "syntax-v2", inputs.cache_key)

    def syntax_for(self, inputs: QuerySyntaxInput) -> bytes:
        blob = load_one(self.directory, "syntax-v2", inputs.cache_key)
        if blob is not None:
            try:
                return self._decode_record(blob, bytes, f"sqlite:syntax-v2:{inputs.cache_key}")
            except (pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError):
                _evict_keys(
                    self.directory, (("syntax-v2", inputs.cache_key),)
                )
        path = self._syntax_path(inputs)
        raw_bytes = path.read_bytes()
        raw = self._decode_record(raw_bytes, bytes, path)
        store_many(
            self.directory, (("syntax-v2", inputs.cache_key, raw_bytes),)
        )
        return raw

    def _decode_record[Record](
        self, raw_bytes: bytes, record_type: type[Record], source_label: object
    ) -> Record:
        return decode_pickle_record(raw_bytes, record_type, source_label)

    def _prefetched_blob(self, key: tuple[str, str]) -> tuple[bool, bytes | None]:
        if self._prefetched_blobs is None or self._prefetched_keys is None:
            return False, None
        if key not in self._prefetched_keys:
            return False, None
        return True, self._prefetched_blobs.get(key)

    def _read_record[Record](
        self, bucket: str, cache_key: str, record_type: type[Record]
    ) -> Record | None:
        started = time.perf_counter()
        key = (bucket, cache_key)
        path = _sharded_cache_path(self.directory, bucket, cache_key)
        try:
            prefetched, blob = self._prefetched_blob(key)
            if not prefetched:
                blob = load_one(self.directory, bucket, cache_key)
            if blob is not None:
                try:
                    return self._decode_record(blob, record_type, f"sqlite:{bucket}:{cache_key}")
                except (pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError):
                    _evict_keys(self.directory, (key,))
            try:
                raw_bytes = path.read_bytes()
            except FileNotFoundError:
                return None
            record = self._decode_record(raw_bytes, record_type, path)
            self._backfill_rows.append((bucket, cache_key, raw_bytes))
            return record
        finally:
            self.observe(path, started)

    def get(self, inputs: SummaryInput) -> ModuleSummary | None:
        if ResidentRepoStore.is_enabled():
            resident: ModuleSummary | None = ResidentRepoStore.get_query_record(
                inputs.cache_bucket_name,
                inputs.cache_key,
                inputs,
                inputs.source_digest,
            )
            if resident is not None:
                return resident
        raw = self._read_record(inputs.cache_bucket_name, inputs.cache_key, ModuleSummary)
        if raw is None:
            return None
        if raw.inputs != inputs:
            raise ValueError(f"Module summary input mismatch for {inputs.cache_key}")
        if raw.source_text.digest != inputs.source_digest:
            raise ValueError(f"Module summary source mismatch for {inputs.cache_key}")
        if ResidentRepoStore.is_enabled():
            ResidentRepoStore.put_query_record(
                inputs.cache_bucket_name,
                inputs.cache_key,
                inputs,
                inputs.source_digest,
                raw,
            )
        return raw

    def iter_prepared(
        self, sources: Sequence[_QuerySource], roots: frozenset[str]
    ) -> Iterator[tuple[_QuerySource, ModuleSummaryPreparation]]:
        prefetch_keys: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        resident_enabled = ResidentRepoStore.is_enabled()
        for source in sources:
            prefetched_input = source.prefetched_inputs(self, roots)
            if prefetched_input is None:
                continue
            key = (prefetched_input.cache_bucket_name, prefetched_input.cache_key)
            if (
                resident_enabled
                and ResidentRepoStore.get_query_record(
                    key[0], key[1], prefetched_input, prefetched_input.source_digest
                )
                is not None
            ):
                continue
            if key not in seen_keys:
                seen_keys.add(key)
                prefetch_keys.append(key)
        self._prefetched_blobs = (
            load_many(self.directory, prefetch_keys)
            if prefetch_keys
            else {}
        )
        self._prefetched_keys = frozenset(seen_keys)
        self._backfill_rows = []
        try:
            yield from super().iter_prepared(sources, roots)
        finally:
            self._prefetched_blobs = None
            self._prefetched_keys = None
            if self._backfill_rows:
                store_many(self.directory, self._backfill_rows)
                self._backfill_rows = []

    def publish_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        if ResidentRepoStore.is_enabled():
            ResidentRepoStore.put_query_record(
                summary.inputs.cache_bucket_name,
                summary.inputs.cache_key,
                summary.inputs,
                summary.source_text.digest,
                summary,
            )
        for bucket, cache_key, payload in summary.inputs.cache_records(summary, syntax):
            self._pending_store_rows.append(
                (bucket, cache_key, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            )

    def flush_published(self) -> None:
        if self._pending_store_rows:
            store_many(self.directory, self._pending_store_rows)
            self._pending_store_rows = []

    def external_classes(self, source: ExternalModuleSource) -> ExternalModuleClasses | None:
        batch = self.external_classes_batch((source,))
        return batch.get(source.inputs.identity.import_name)

    def external_classes_batch(
        self, sources: Sequence[ExternalModuleSource]
    ) -> dict[str, ExternalModuleClasses]:
        if not sources:
            return {}
        unique_sources: dict[str, ExternalModuleSource] = {}
        for source in sources:
            unique_sources.setdefault(source.inputs.cache_token, source)
        keys = tuple(("external-v2", token) for token in unique_sources)
        blobs = load_many(self.directory, keys)
        results: dict[str, ExternalModuleClasses] = {}
        pending_store: list[tuple[str, str, bytes]] = []
        evict_keys: list[tuple[str, str]] = []
        for token, source in unique_sources.items():
            key = ("external-v2", token)
            raw: ExternalModuleClasses | None = None
            blob = blobs.get(key)
            if blob is not None:
                try:
                    raw = self._decode_record(blob, ExternalModuleClasses, f"sqlite:external-v2:{token}")
                except (pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError):
                    evict_keys.append(key)
            if raw is None:
                path = _sharded_cache_path(self.directory, "external-v2", token)
                try:
                    raw_bytes = path.read_bytes()
                except FileNotFoundError:
                    raw_bytes = None
                if raw_bytes is not None:
                    raw = self._decode_record(raw_bytes, ExternalModuleClasses, path)
                    pending_store.append(("external-v2", token, raw_bytes))
            if raw is not None:
                if raw.inputs != source.inputs:
                    raise ValueError(f"External module input mismatch for {token}")
                if raw.source_text.digest != source.inputs.source_digest:
                    raise ValueError(f"External module source mismatch for {token}")
                results[source.inputs.identity.import_name] = raw
                continue
            compiled = super().external_classes(source)
            if compiled is not None:
                pending_store.append(
                    (
                        "external-v2",
                        token,
                        pickle.dumps(compiled, protocol=pickle.HIGHEST_PROTOCOL),
                    )
                )
                results[source.inputs.identity.import_name] = compiled
        if evict_keys:
            _evict_keys(self.directory, evict_keys)
        if pending_store:
            store_many(self.directory, pending_store)
        return results

    def _root_path(self, root: Path, include_tests: bool) -> Path:
        identity = (
            str(root), include_tests,
            query_cache_revision(_SourceSyntaxStamp.__module__), query_runtime_identity(),
        )
        key = hashlib.sha256(pickle.dumps(identity, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
        return _sharded_cache_path(self.directory, "roots-v2", key)

    def root_stamps(self, root: Path, include_tests: bool) -> _RootSyntaxStamps:
        path = self._root_path(root, include_tests)
        try:
            raw: object = pickle.loads(path.read_bytes())
        except FileNotFoundError:
            return _RootSyntaxStamps({})
        if not isinstance(raw, _RootSyntaxStamps):
            raise TypeError(f"Invalid root syntax stamps at {path}")
        return raw

    def save_root_stamps(self, root: Path, include_tests: bool, stamps: _RootSyntaxStamps) -> None:
        CliProgress.phase(f"Publishing root cache: {root}")
        _write_pickle_atomic(
            self._root_path(root, include_tests), stamps, _ENSURED_SHARD_DIRS
        )

    report_interval: ClassVar[float] = 1.0

    def observe(self, path: Path, started: float) -> None:
        now = time.perf_counter()
        elapsed = now - started
        self.lookups += 1
        self.seconds += elapsed
        if elapsed >= self.report_interval:
            CliProgress.phase(f"Slow cache record: {path} ({elapsed:.3f}s)")
        if now - self.reported_at >= self.report_interval:
            self.report()

    def report(self) -> None:
        CliProgress.phase(f"Cache reads: {self.lookups} record lookups in {self.seconds:.3f}s")
        self.reported_at = time.perf_counter()


@dataclass(frozen=True)
class _BoundQuerySummary:
    record: QueryModuleRecord
    summary: ModuleSummary


class _QuerySource(ABC):
    def __init__(self, identity: PythonModulePathIdentity, source_path: str) -> None:
        self.identity = identity
        self.source_path = source_path
        self._prefetched_cache: tuple[frozenset[str], SourceSummaryInput] | None = None

    def prefetched_inputs(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> SummaryInput | None:
        """Return the likely cache key ahead of `prepare_summary` for batched SQLite lookup."""
        del summaries, roots
        return None

    @abstractmethod
    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        """Authenticate this source before independent compilation starts."""

    @property
    def mtime_ns(self) -> int:
        return 0

    @property
    @abstractmethod
    def byte_size(self) -> int: ...

    def _prepare_source_text(
        self,
        summaries: _ModuleSummaries,
        roots: frozenset[str],
        source_text: QuerySourceText,
    ) -> ModuleSummaryPreparation:
        inputs = summaries.source_inputs_for(
            self.identity, roots, source_digest=source_text.digest
        )
        summary = summaries.get(inputs)
        if summary is not None:
            return summary
        return SourceModuleSummaryRequest(
            inputs=inputs, source_text=source_text, source_path=self.source_path,
        )

    def bind(self, summary: ModuleSummary) -> _BoundQuerySummary:
        return _BoundQuerySummary(
            summary.at_source(self.source_path, mtime_ns=self.mtime_ns, byte_size=self.byte_size),
            summary,
        )


class _DiskQuerySource(_QuerySource):
    def __init__(self, identity: PythonModulePathIdentity, stamps: _RootSyntaxStamps) -> None:
        super().__init__(identity, identity.resolved_file_path)
        self.stamps = stamps

    @cached_property
    def source_stat(self) -> os.stat_result:
        """One disk reader's observed stamp, shared by authentication and binding."""
        return self.identity.path.stat()

    @property
    def mtime_ns(self) -> int:
        return self.source_stat.st_mtime_ns

    @property
    def byte_size(self) -> int:
        return self.source_stat.st_size

    @cached_property
    def _disk_source_text(self) -> QuerySourceText:
        return QuerySourceText.read(self.identity.path)

    def prefetched_inputs(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> SummaryInput | None:
        stat = self.source_stat
        stamp = self.stamps.sources.get(self.source_path)
        if stamp is not None and stamp.matches(stat.st_mtime_ns, stat.st_size):
            digest = stamp.source_digest
        else:
            digest = self._disk_source_text.digest
        inputs = summaries.source_inputs_for(
            self.identity, roots, source_digest=digest
        )
        self._prefetched_cache = (roots, inputs)
        return inputs

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        cached = self._prefetched_cache
        if cached is not None and cached[0] == roots:
            inputs = cached[1]
            summary = summaries.get(inputs)
            if summary is not None:
                return summary
            source_text = self._disk_source_text
            if source_text.digest == inputs.source_digest:
                return SourceModuleSummaryRequest(
                    inputs=inputs, source_text=source_text, source_path=self.source_path,
                )
        stat = self.source_stat
        stamp = self.stamps.sources.get(self.source_path)
        if stamp is not None and stamp.matches(stat.st_mtime_ns, stat.st_size):
            inputs = summaries.source_inputs_for(
                self.identity, roots, source_digest=stamp.source_digest
            )
            summary = summaries.get(inputs)
            if summary is not None:
                return summary
        return self._prepare_source_text(summaries, roots, self._disk_source_text)

    def bind(self, summary: ModuleSummary) -> _BoundQuerySummary:
        self.stamps.sources[self.source_path] = _SourceSyntaxStamp(
            self.mtime_ns, self.byte_size, summary.inputs.source_digest,
        )
        return super().bind(summary)


class _CapturedSourceTextBase(_QuerySource):
    """Shared identity and size handling for in-memory captured modules."""

    def __init__(self, module: SourceModule | ParsedModule) -> None:
        if not module.path.is_absolute():
            raise ValueError(f"Captured source identity must be absolute: {module.path}")
        # The capture owner already fixed this logical identity. Resolving it
        # again would read symlinks from a live checkout after admission.
        super().__init__(
            PythonModulePathIdentity(module.path, module.module_name), module.path.as_posix()
        )
        self._source_text = module.source

    @property
    def byte_size(self) -> int:
        return len(self._source_text.encode("utf-8"))


class _CapturedQuerySource(_CapturedSourceTextBase):
    def __init__(self, module: ParsedModule) -> None:
        super().__init__(module)
        self.module = module

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        _inputs, summary = summaries.prepare_tree(
            self.identity, self.module.module, roots, source_text=QuerySourceText(self._source_text)
        )
        return summary


class CapturedSourceQuerySource(_CapturedSourceTextBase):
    """A captured module whose AST is uniquely fixed by its immutable source text.

    `(source_digest, interpreter)` fixes its AST uniquely, so it shares the
    `SourceSummaryInput` (`context-v2`) cache with disk readers without parsing
    or pickling AST syntax certificates on warm lookups.
    """

    @cached_property
    def _query_source_text(self) -> QuerySourceText:
        return QuerySourceText(self._source_text)

    def prefetched_inputs(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> SummaryInput | None:
        inputs = summaries.source_inputs_for(
            self.identity, roots, source_digest=self._query_source_text.digest
        )
        self._prefetched_cache = (roots, inputs)
        return inputs

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        cached = self._prefetched_cache
        if cached is not None and cached[0] == roots:
            inputs = cached[1]
            summary = summaries.get(inputs)
            if summary is not None:
                return summary
            return SourceModuleSummaryRequest(
                inputs=inputs, source_text=self._query_source_text, source_path=self.source_path,
            )
        return self._prepare_source_text(summaries, roots, self._query_source_text)


class _RecordedQuerySource(_QuerySource):
    """An existing reader retains its syntax certificate for context changes."""

    def __init__(self, record: QueryModuleRecord, summary: ModuleSummary) -> None:
        super().__init__(
            PythonModulePathIdentity(Path(record.source_path), record.import_name), record.source_path
        )
        self.record = record
        self.summary = summary

    @property
    def mtime_ns(self) -> int:
        return self.record.mtime_ns

    @property
    def byte_size(self) -> int:
        return self.record.byte_size

    def bind(self, summary: ModuleSummary) -> _BoundQuerySummary:
        if summary is self.summary:
            return _BoundQuerySummary(self.record, summary)
        return super().bind(summary)

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        if self.summary.inputs.repo_roots == roots:
            return self.summary
        inputs = self.summary.inputs.recontext_inputs(self.identity, roots)
        summary = summaries.get(inputs)
        if summary is None:
            return self.summary.inputs.recontext_request(
                inputs, self.summary, summaries.syntax_for, self.source_path
            )
        return summary
