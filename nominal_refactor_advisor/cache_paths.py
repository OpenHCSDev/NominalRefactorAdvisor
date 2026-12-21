"""Shared filesystem locations for advisor caches."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import threading
from time import time
from typing import ClassVar

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.interpreter import PythonVersion
from nominal_refactor_advisor.runtime_layout import RuntimeLayout


def open_wal_sqlite(
    db_path: Path,
    *,
    timeout: float = 30.0,
    busy_timeout_ms: int = 30_000,
    isolation_level: str | None = None,
    synchronous: str = "NORMAL",
    ensure_wal: bool = True,
) -> sqlite3.Connection:
    """Open a SQLite connection with shared WAL and busy-timeout pragmas."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        db_path,
        timeout=timeout,
        isolation_level=isolation_level,
    )
    connection.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
    if ensure_wal:
        mode_row = connection.execute("PRAGMA journal_mode").fetchone()
        if mode_row is None or str(mode_row[0]).lower() != "wal":
            connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(f"PRAGMA synchronous={synchronous}")
    return connection


@dataclass(frozen=True, kw_only=True)
class ParseCachePolicy:
    """Boolean policy controlling parse-cache use."""

    use_parse_cache: bool = True


@dataclass(frozen=True, kw_only=True)
class ParseCacheDirectory(ParseCachePolicy):
    """Filesystem authority for parse-cache backed analysis."""

    _COLLECTED_FAMILY_DIR_NAME: ClassVar[str] = "collected-family-v2"

    parse_cache_dir: Path | None = None

    @classmethod
    def from_collected_family_cache_dir(
        cls,
        family_cache_dir: Path,
    ) -> ParseCacheDirectory:
        """Reconstruct the owning parse-cache directory from a collected-family cache path."""

        parse_cache_dir = (
            family_cache_dir.parent
            if family_cache_dir.name == cls._COLLECTED_FAMILY_DIR_NAME
            else family_cache_dir
        )
        return cls(parse_cache_dir=parse_cache_dir, use_parse_cache=True)

    @property
    def collected_family_cache_dir(self) -> Path | None:
        if not self.use_parse_cache or self.parse_cache_dir is None:
            return None
        return self.parse_cache_dir / self._COLLECTED_FAMILY_DIR_NAME

    @property
    def inheritance_amortization_cache_dir(self) -> Path | None:
        if not self.use_parse_cache or self.parse_cache_dir is None:
            return None
        return self.parse_cache_dir / "inheritance-amortization"

    @property
    def analysis_cache_dir(self) -> Path | None:
        if not self.use_parse_cache:
            return None
        if self.parse_cache_dir is not None:
            return advisor_cache_layout.analysis_sibling(self.parse_cache_dir)
        return advisor_cache_layout.analysis_cache_dir()

    @property
    def semantic_descent_cache_dir(self) -> Path | None:
        if not self.use_parse_cache or self.parse_cache_dir is None:
            return None
        return advisor_cache_layout.semantic_descent_sibling(self.parse_cache_dir)

    def semantic_hash_store(self, *, schema_version: int) -> SemanticHashStore:
        """Return the active semantic-hash store for this parse-cache policy."""
        if not self.use_parse_cache or self.parse_cache_dir is None:
            return DISABLED_SEMANTIC_HASH_STORE
        return SqliteSemanticHashStore(
            cache_dir=self.parse_cache_dir,
            schema_version=schema_version,
        )


class SemanticHashStore(ABC):
    """Persistence contract mapping exact source signatures to structural AST hashes."""

    @abstractmethod
    def load_many(self, source_signatures: Sequence[str]) -> dict[str, str]: ...

    @abstractmethod
    def load_one(self, source_signature: str) -> str | None: ...

    @abstractmethod
    def store_many(self, entries: Sequence[tuple[str, str]]) -> None: ...


@dataclass(frozen=True)
class DisabledSemanticHashStore(SemanticHashStore):
    """No-op store used when parse caching is disabled or unconfigured."""

    def load_many(self, source_signatures: Sequence[str]) -> dict[str, str]:
        del source_signatures
        return {}

    def load_one(self, source_signature: str) -> str | None:
        del source_signature
        return None

    def store_many(self, entries: Sequence[tuple[str, str]]) -> None:
        del entries


DISABLED_SEMANTIC_HASH_STORE: SemanticHashStore = DisabledSemanticHashStore()


@dataclass(frozen=True)
class SqliteSemanticHashStore(SemanticHashStore):
    """WAL-mode SQLite store mapping exact source signatures to structural AST hashes."""

    cache_dir: Path
    schema_version: int
    _DB_NAME: ClassVar[str] = "semantic-hashes.sqlite3"
    _LOOKUP_CHUNK_SIZE: ClassVar[int] = 500
    _CONNECT_TIMEOUT_SECONDS: ClassVar[float] = 30.0
    _conns: ClassVar[dict[tuple[int, int, Path], sqlite3.Connection]] = {}
    _initialized_dbs: ClassVar[set[tuple[int, int, Path]]] = set()

    @property
    def db_path(self) -> Path:
        return self.cache_dir / self._DB_NAME

    def _conn_key(self) -> tuple[int, int, Path]:
        return (os.getpid(), threading.get_ident(), self.db_path)

    def _connect(self, *, create: bool) -> sqlite3.Connection | None:
        db_path = self.db_path
        if not create and not db_path.is_file():
            return None
        key = self._conn_key()
        connection = self._conns.get(key)
        try:
            if connection is None:
                if create:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(
                    db_path,
                    timeout=self._CONNECT_TIMEOUT_SECONDS,
                    isolation_level=None,
                )
                connection.execute("PRAGMA busy_timeout=30000")
                self._conns[key] = connection
            if create and key not in self._initialized_dbs:
                mode_row = connection.execute("PRAGMA journal_mode").fetchone()
                if mode_row is None or str(mode_row[0]).lower() != "wal":
                    connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS semantic_hashes ("
                    "source_signature TEXT NOT NULL, "
                    "python_version TEXT NOT NULL, "
                    "schema_version INTEGER NOT NULL, "
                    "semantic_hash TEXT NOT NULL, "
                    "PRIMARY KEY (source_signature, python_version, schema_version)"
                    ") WITHOUT ROWID"
                )
                self._initialized_dbs.add(key)
        except (sqlite3.Error, OSError):
            self._drop_connection(key)
            return None
        return connection

    @classmethod
    def _drop_connection(cls, key: tuple[int, int, Path]) -> None:
        conn = cls._conns.pop(key, None)
        cls._initialized_dbs.discard(key)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _scope_key(self) -> tuple[str, int]:
        running = PythonVersion.running()
        return (
            f"{running.major}.{running.minor}",
            self.schema_version,
        )

    def load_many(self, source_signatures: Sequence[str]) -> dict[str, str]:
        unique_signatures = tuple(dict.fromkeys(source_signatures))
        if not unique_signatures:
            return {}
        connection = self._connect(create=False)
        if connection is None:
            return {}
        py_ver, schema_ver = self._scope_key()
        found: dict[str, str] = {}
        try:
            for offset in range(0, len(unique_signatures), self._LOOKUP_CHUNK_SIZE):
                chunk = unique_signatures[offset : offset + self._LOOKUP_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    "SELECT source_signature, semantic_hash FROM semantic_hashes "
                    f"WHERE python_version = ? AND schema_version = ? "
                    f"AND source_signature IN ({placeholders})",
                    (py_ver, schema_ver, *chunk),
                )
                for signature, semantic_hash in rows:
                    found[signature] = semantic_hash
        except sqlite3.Error:
            self._drop_connection(self._conn_key())
            return found
        return found

    def load_one(self, source_signature: str) -> str | None:
        return self.load_many((source_signature,)).get(source_signature)

    def store_many(self, entries: Sequence[tuple[str, str]]) -> None:
        if not entries:
            return
        connection = self._connect(create=True)
        if connection is None:
            return
        py_ver, schema_ver = self._scope_key()
        rows = [
            (source_signature, py_ver, schema_ver, semantic_hash)
            for source_signature, semantic_hash in entries
        ]
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                "INSERT OR REPLACE INTO semantic_hashes "
                "(source_signature, python_version, schema_version, semantic_hash) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            connection.execute("COMMIT")
        except sqlite3.Error:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            self._drop_connection(self._conn_key())


def _discard_inherited_semantic_hash_connections() -> None:
    pid = os.getpid()
    for key in [k for k in SqliteSemanticHashStore._conns if k[0] != pid]:
        SqliteSemanticHashStore._conns.pop(key, None)
    for key in [k for k in SqliteSemanticHashStore._initialized_dbs if k[0] != pid]:
        SqliteSemanticHashStore._initialized_dbs.discard(key)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_discard_inherited_semantic_hash_connections)


@dataclass(frozen=True)
class AdvisorCacheLayout:
    """Nominal filesystem layout for persistent advisor cache state."""

    application_cache_dir_name: str = "nominal-refactor-advisor"
    environment_cache_home_name: str = "NRA_CACHE_HOME"
    xdg_cache_home_name: str = "XDG_CACHE_HOME"
    ast_parse_entry_name: str = "ast"
    analysis_entry_name: str = "analysis"
    semantic_descent_entry_name: str = "semantic_descent"
    query_index_entry_name: str = "query-index"
    type_baseline_entry_name: str = "mypy-baselines"
    shared_entry_name: str = "shared"
    """Every checkout's entries live here together: they are keyed by content
    and checkout-relative paths, so a new worktree reads what another paid for."""

    def configured_cache_home(self) -> Path | None:
        """Decode the explicit cache override once for both cache-home policies."""
        value = os.environ.get(self.environment_cache_home_name)
        return Path(value) if value else None

    def host_cache_home(self) -> Path:
        """Host coordination ignores shell HOME/XDG overrides, except the explicit override."""
        explicit = self.configured_cache_home()
        if explicit is not None:
            return explicit
        return RuntimeLayout.actual_user_home() / ".cache" / self.application_cache_dir_name

    def persistent_cache_home(self) -> Path:
        explicit_cache_home = self.configured_cache_home()
        if explicit_cache_home is not None:
            return explicit_cache_home
        xdg_cache_home = os.environ.get(self.xdg_cache_home_name)
        if xdg_cache_home:
            return Path(xdg_cache_home) / self.application_cache_dir_name
        return Path.home() / ".cache" / self.application_cache_dir_name

    def persistent_cache_base(self) -> Path:
        return self.persistent_cache_home() / self.shared_entry_name

    def parse_cache_dir(self) -> Path:
        return self.persistent_cache_base() / self.ast_parse_entry_name

    def analysis_cache_dir(self) -> Path:
        return self.persistent_cache_base() / self.analysis_entry_name

    def semantic_descent_cache_dir(self) -> Path:
        return self.persistent_cache_base() / self.semantic_descent_entry_name

    def query_index_cache_dir(self) -> Path:
        return self.persistent_cache_base() / self.query_index_entry_name

    def type_baseline_cache_dir(self) -> Path:
        return self.persistent_cache_base() / self.type_baseline_entry_name

    def analysis_sibling(self, parse_cache_dir: Path) -> Path:
        if parse_cache_dir.name == self.ast_parse_entry_name:
            return parse_cache_dir.parent / self.analysis_entry_name
        return parse_cache_dir.with_name(
            f"{parse_cache_dir.name}-{self.analysis_entry_name}"
        )

    def semantic_descent_sibling(self, parse_cache_dir: Path) -> Path:
        if parse_cache_dir.name == self.ast_parse_entry_name:
            return parse_cache_dir.parent / self.semantic_descent_entry_name
        return parse_cache_dir.with_name(
            f"{parse_cache_dir.name}-{self.semantic_descent_entry_name}"
        )


advisor_cache_layout = AdvisorCacheLayout()



@dataclass(frozen=True, kw_only=True)
class AdvisorCacheRetentionPolicy:
    """Bound persistent derived state without affecting analysis correctness."""

    max_root_count: int = 128
    max_total_bytes: int = 4 * 1024**3
    max_root_bytes: int = 2 * 1024**3
    max_root_file_count: int = 120_000
    maintenance_interval_seconds: float = 3600.0
    # An over-full root is pruned to this share of its cap, so it is not over again an hour later.
    prune_target_share: float = 0.6
    active_lock_seconds: float = 600.0


@dataclass(frozen=True)
class AdvisorCacheMaintenanceReport:
    """Observable effects from one cache-retention pass."""

    removed_root_count: int = 0
    removed_file_count: int = 0
    removed_bytes: int = 0
    skipped: bool = False


@dataclass(frozen=True)
class AdvisorCacheRetention:
    """Throttled LRU maintenance for the default persistent cache home."""

    cache_home: Path
    policy: AdvisorCacheRetentionPolicy = AdvisorCacheRetentionPolicy()

    _maintenance_stamp_name = ".retention-maintained"
    _maintenance_lock_name = ".retention.lock"

    def maintain(self, active_cache_base: Path) -> None:
        """Mark `active_cache_base` used and, once an interval, start a sweep in a detached
        process: a sweep can unlink a hundred thousand files, and no command waits on it."""

        try:
            self.cache_home.mkdir(parents=True, exist_ok=True)
            active_cache_base.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        try:
            os.utime(active_cache_base)
        except OSError:
            pass
        if not self._maintenance_due():
            return
        try:
            self._maintenance_stamp_path.touch(exist_ok=True)
        except OSError:
            return
        subprocess.Popen(
            ChildSearchPath.this_package().isolated_argv(
                _SWEEP_IN_CHILD, str(self.cache_home), str(active_cache_base),
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=ChildSearchPath.this_package().environment(),
        )

    def sweep(self, active_cache_base: Path) -> AdvisorCacheMaintenanceReport:
        """Enforce the retention bounds, unless another process is already sweeping."""

        lock_descriptor = self._acquire_lock()
        if lock_descriptor is None:
            return AdvisorCacheMaintenanceReport(skipped=True)
        try:
            try:
                report = self._prune(active_cache_base)
            except OSError:
                report = AdvisorCacheMaintenanceReport(skipped=True)
            try:
                self._maintenance_stamp_path.touch(exist_ok=True)
            except OSError:
                pass
            return report
        finally:
            try:
                os.close(lock_descriptor)
            except OSError:
                pass
            try:
                self._maintenance_lock_path.unlink()
            except FileNotFoundError:
                pass

    @property
    def _maintenance_stamp_path(self) -> Path:
        return self.cache_home / self._maintenance_stamp_name

    @property
    def _maintenance_lock_path(self) -> Path:
        return self.cache_home / self._maintenance_lock_name

    def _maintenance_due(self) -> bool:
        try:
            age_seconds = time() - self._maintenance_stamp_path.stat().st_mtime
        except OSError:
            return True
        return age_seconds >= self.policy.maintenance_interval_seconds

    def _acquire_lock(self) -> int | None:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            return os.open(self._maintenance_lock_path, flags, 0o600)
        except FileExistsError:
            try:
                lock_age = time() - self._maintenance_lock_path.stat().st_mtime
                if lock_age < self.policy.active_lock_seconds:
                    return None
                self._maintenance_lock_path.unlink()
                return os.open(self._maintenance_lock_path, flags, 0o600)
            except (FileExistsError, FileNotFoundError, OSError):
                return None
        except OSError:
            return None

    def _prune(self, active_cache_base: Path) -> AdvisorCacheMaintenanceReport:
        active_absolute = Path(os.path.abspath(active_cache_base))
        root_rows = sorted(
            (
                (self._modified_time(path), path)
                for path in self.cache_home.iterdir()
                if path.is_dir() and not path.name.startswith(".")
            ),
            reverse=True,
        )
        protected_rows = [
            row for row in root_rows if Path(os.path.abspath(row[1])) == active_absolute
        ]
        other_rows = [row for row in root_rows if row not in protected_rows]
        retained_rows = [
            *protected_rows,
            *other_rows[: max(0, self.policy.max_root_count - len(protected_rows))],
        ]
        evicted_rows = other_rows[
            max(0, self.policy.max_root_count - len(protected_rows)) :
        ]
        removed_root_count = 0
        removed_file_count = 0
        removed_bytes = 0
        for _, root_path in evicted_rows:
            root_size, root_file_count = self._tree_usage(root_path)
            if self._remove_root(root_path):
                removed_root_count += 1
                removed_file_count += root_file_count
                removed_bytes += root_size

        retained_usage: list[tuple[float, Path, int]] = []
        for modified_time, root_path in retained_rows:
            root_size, root_file_count = self._tree_usage(root_path)
            if (
                root_size > self.policy.max_root_bytes
                or root_file_count > self.policy.max_root_file_count
            ):
                file_count, byte_count = self._prune_root_files(
                    root_path,
                    target_bytes=int(self.policy.max_root_bytes * self.policy.prune_target_share),
                    current_bytes=root_size,
                    target_files=int(self.policy.max_root_file_count * self.policy.prune_target_share),
                    current_files=root_file_count,
                )
                removed_file_count += file_count
                removed_bytes += byte_count
                root_size -= byte_count
            retained_usage.append((modified_time, root_path, root_size))

        total_bytes = sum(row[2] for row in retained_usage)
        for _, root_path, root_size in sorted(retained_usage):
            if total_bytes <= self.policy.max_total_bytes:
                break
            if Path(os.path.abspath(root_path)) == active_absolute:
                continue
            _, root_file_count = self._tree_usage(root_path)
            if self._remove_root(root_path):
                removed_root_count += 1
                removed_file_count += root_file_count
                removed_bytes += root_size
                total_bytes -= root_size
        return AdvisorCacheMaintenanceReport(
            removed_root_count=removed_root_count,
            removed_file_count=removed_file_count,
            removed_bytes=removed_bytes,
        )

    @staticmethod
    def _modified_time(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    @staticmethod
    def _tree_usage(root: Path) -> tuple[int, int]:
        total_bytes = 0
        file_count = 0
        for directory_path, _, file_names in os.walk(root, followlinks=False):
            for file_name in file_names:
                file_path = Path(directory_path) / file_name
                try:
                    total_bytes += file_path.stat(follow_symlinks=False).st_size
                    file_count += 1
                except OSError:
                    continue
        return total_bytes, file_count

    def _prune_root_files(
        self,
        root: Path,
        *,
        target_bytes: int,
        current_bytes: int,
        target_files: int | None = None,
        current_files: int = 0,
    ) -> tuple[int, int]:
        candidates: list[tuple[float, int, Path]] = []
        for directory_path, _, file_names in os.walk(root, followlinks=False):
            for file_name in file_names:
                if file_name.endswith((
                    ".lock", ".tmp",
                    ".sqlite", ".sqlite3", ".sqlite-wal", ".sqlite-shm",
                    ".db", ".db-wal", ".db-shm",
                )):
                    continue
                file_path = Path(directory_path) / file_name
                try:
                    stat = file_path.stat(follow_symlinks=False)
                except OSError:
                    continue
                candidates.append((stat.st_mtime, stat.st_size, file_path))
        removed_file_count = 0
        removed_bytes = 0
        for _, file_size, file_path in sorted(candidates):
            bytes_ok = current_bytes - removed_bytes <= target_bytes
            files_ok = (
                target_files is None
                or current_files - removed_file_count <= target_files
            )
            if bytes_ok and files_ok:
                break
            try:
                file_path.unlink()
            except OSError:
                continue
            removed_file_count += 1
            removed_bytes += file_size
        return removed_file_count, removed_bytes

    @staticmethod
    def _remove_root(root: Path) -> bool:
        try:
            shutil.rmtree(root)
        except OSError:
            return False
        return True


# The detached sweep imports the same package copy as its parent (`ChildSearchPath.this_package`), so it is right
# under `nra --from CHECKOUT` too.
_SWEEP_IN_CHILD = """
import sys
from pathlib import Path
from nominal_refactor_advisor.cache_paths import AdvisorCacheRetention
AdvisorCacheRetention(Path(sys.argv[1])).sweep(Path(sys.argv[2]))
"""


def maintain_default_cache() -> None:
    """Touch the shared default cache; once an interval, sweep it in the background."""

    cache_home = advisor_cache_layout.persistent_cache_home()
    AdvisorCacheRetention(cache_home).maintain(
        advisor_cache_layout.persistent_cache_base()
    )


def default_parse_cache_dir() -> Path:
    """Return the shared persistent AST cache directory."""

    return advisor_cache_layout.parse_cache_dir()


def default_analysis_cache_dir() -> Path:
    """Return the shared persistent finding cache directory."""

    return advisor_cache_layout.analysis_cache_dir()


def default_semantic_descent_cache_dir() -> Path:
    """Return the shared semantic-descent graph cache directory."""

    return advisor_cache_layout.semantic_descent_cache_dir()


def default_query_index_cache_dir() -> Path:
    """Return the shared persistent `nra query` index cache directory."""

    return advisor_cache_layout.query_index_cache_dir()


def analysis_cache_sibling(parse_cache_dir: Path) -> Path:
    """Return the finding cache directory paired with one AST cache directory."""

    return advisor_cache_layout.analysis_sibling(parse_cache_dir)


def semantic_descent_cache_sibling(parse_cache_dir: Path) -> Path:
    """Return the semantic-descent cache directory paired with one AST cache."""

    return advisor_cache_layout.semantic_descent_sibling(parse_cache_dir)
