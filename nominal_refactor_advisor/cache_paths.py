from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import sqlite3
import subprocess
import tempfile
import threading
from time import time
from typing import ClassVar, TypeVar
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.interpreter import PythonVersion
from nominal_refactor_advisor.runtime_layout import RuntimeLayout

_PicklePayloadT = TypeVar('_PicklePayloadT')

def atomic_write_bytes(path: Path, data: bytes, *, fsync: bool=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        if fsync:
            try: dir_fd = os.open(path.parent, os.O_RDONLY)
            except OSError: return
            try: os.fsync(dir_fd)
            except OSError: pass
            finally:
                try: os.close(dir_fd)
                except OSError: pass
    except BaseException:
        try: os.close(fd)
        except OSError: pass
        tmp_path.unlink(missing_ok=True)
        raise

def atomic_dump_pickle(path: Path, payload: object, *, fsync: bool=False) -> None:
    atomic_write_bytes(path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), fsync=fsync)

def load_pickle_or_none(path: Path, payload_type: type[_PicklePayloadT]) -> _PicklePayloadT | None:
    try:
        with path.open('rb') as handle: payload = pickle.load(handle)
    except (FileNotFoundError, OSError, pickle.PickleError, EOFError, AttributeError, ImportError, TypeError, ValueError): return None
    return payload if isinstance(payload, payload_type) else None

def open_wal_sqlite(db_path: Path, *, timeout: float=30.0, busy_timeout_ms: int=30000, isolation_level: str | None=None, synchronous: str='NORMAL', ensure_wal: bool=True) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=timeout, isolation_level=isolation_level)
    connection.execute(f'PRAGMA busy_timeout={busy_timeout_ms}')
    if ensure_wal:
        if (mode_row := connection.execute('PRAGMA journal_mode').fetchone()) is None or str(mode_row[0]).lower() != 'wal': connection.execute('PRAGMA journal_mode=WAL')
        connection.execute(f'PRAGMA synchronous={synchronous}')
    return connection

@dataclass(frozen=True, kw_only=True)
class ParseCacheDirectory:
    use_parse_cache: bool = True
    _COLLECTED_FAMILY_DIR_NAME: ClassVar[str] = 'collected-family-v2'
    parse_cache_dir: Path | None = None
    @classmethod
    def from_collected_family_cache_dir(cls, family_cache_dir): return cls(parse_cache_dir=family_cache_dir.parent if family_cache_dir.name == cls._COLLECTED_FAMILY_DIR_NAME else family_cache_dir, use_parse_cache=True)
    @property
    def collected_family_cache_dir(self): return None if not self.use_parse_cache or self.parse_cache_dir is None else self.parse_cache_dir / self._COLLECTED_FAMILY_DIR_NAME
    @property
    def inheritance_amortization_cache_dir(self): return None if not self.use_parse_cache or self.parse_cache_dir is None else self.parse_cache_dir / 'inheritance-amortization'
    @property
    def analysis_cache_dir(self): return None if not self.use_parse_cache else advisor_cache_layout.analysis_sibling(self.parse_cache_dir) if self.parse_cache_dir is not None else advisor_cache_layout.analysis_cache_dir()
    @property
    def semantic_descent_cache_dir(self): return None if not self.use_parse_cache or self.parse_cache_dir is None else advisor_cache_layout.semantic_descent_sibling(self.parse_cache_dir)
    def semantic_hash_store(self, *, schema_version): return DISABLED_SEMANTIC_HASH_STORE if not self.use_parse_cache or self.parse_cache_dir is None else SqliteSemanticHashStore(cache_dir=self.parse_cache_dir, schema_version=schema_version)

@dataclass(frozen=True, kw_only=True)
class SemanticHashStore(ABC):
    def load_many(self, source_signatures): return self._fn_load_many(source_signatures)
    _fn_load_many: object = None
    _fn_load_one: object = None
    _fn_store_many: object = None
    def load_one(self, source_signature): return self._fn_load_one(source_signature)
    def store_many(self, entries): return self._fn_store_many(self, entries)

def _disabledsemantichashstore_store_many(self, entries: Sequence[tuple[str, str]]) -> None: del entries
def DisabledSemanticHashStore() -> SemanticHashStore: return SemanticHashStore(_fn_load_many=lambda source_signatures: {}, _fn_load_one=lambda source_signature: None, _fn_store_many=_disabledsemantichashstore_store_many)
DISABLED_SEMANTIC_HASH_STORE: SemanticHashStore = DisabledSemanticHashStore()

@dataclass(frozen=True)
class SqliteSemanticHashStore(SemanticHashStore):
    cache_dir: Path
    schema_version: int
    _DB_NAME: ClassVar[str] = 'semantic-hashes.sqlite3'
    _LOOKUP_CHUNK_SIZE: ClassVar[int] = 500
    _CONNECT_TIMEOUT_SECONDS: ClassVar[float] = 30.0
    _conns: ClassVar[dict[tuple[int, int, Path], sqlite3.Connection]] = {}
    _initialized_dbs: ClassVar[set[tuple[int, int, Path]]] = set()
    @property
    def db_path(self) -> Path: return self.cache_dir / self._DB_NAME
    def _conn_key(self) -> tuple[int, int, Path]: return (os.getpid(), threading.get_ident(), self.db_path)
    def _connect(self, *, create: bool) -> sqlite3.Connection | None:
        db_path = self.db_path
        if not create and (not db_path.is_file()): return None
        key = self._conn_key()
        connection = self._conns.get(key)
        try:
            if connection is None:
                connection = open_wal_sqlite(db_path, timeout=self._CONNECT_TIMEOUT_SECONDS, busy_timeout_ms=30000, ensure_wal=create)
                self._conns[key] = connection
            if create and key not in self._initialized_dbs:
                connection.execute('CREATE TABLE IF NOT EXISTS semantic_hashes (source_signature TEXT NOT NULL, python_version TEXT NOT NULL, schema_version INTEGER NOT NULL, semantic_hash TEXT NOT NULL, PRIMARY KEY (source_signature, python_version, schema_version)) WITHOUT ROWID')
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
            try: conn.close()
            except sqlite3.Error: pass
    def _scope_key(self) -> tuple[str, int]:
        running = PythonVersion.running()
        return (f'{running.major}.{running.minor}', self.schema_version)
    def load_many(self, source_signatures: Sequence[str]) -> dict[str, str]:
        if not (unique_signatures := tuple(dict.fromkeys(source_signatures))) or (connection := self._connect(create=False)) is None: return {}
        py_ver, schema_ver = self._scope_key()
        found: dict[str, str] = {}
        try:
            for offset in range(0, len(unique_signatures), self._LOOKUP_CHUNK_SIZE):
                chunk = unique_signatures[offset:offset + self._LOOKUP_CHUNK_SIZE]
                for signature, semantic_hash in connection.execute(f"SELECT source_signature, semantic_hash FROM semantic_hashes WHERE python_version = ? AND schema_version = ? AND source_signature IN ({','.join(('?' for _ in chunk))})", (py_ver, schema_ver, *chunk)):
                    found[signature] = semantic_hash
        except sqlite3.Error:
            self._drop_connection(self._conn_key())
            return found
        return found
    def load_one(self, source_signature: str) -> str | None: return self.load_many((source_signature,)).get(source_signature)
    def store_many(self, entries: Sequence[tuple[str, str]]) -> None:
        if not entries or (connection := self._connect(create=True)) is None: return
        py_ver, schema_ver = self._scope_key()
        try:
            connection.execute('BEGIN IMMEDIATE')
            connection.executemany('INSERT OR REPLACE INTO semantic_hashes (source_signature, python_version, schema_version, semantic_hash) VALUES (?, ?, ?, ?)', [(source_signature, py_ver, schema_ver, semantic_hash) for source_signature, semantic_hash in entries])
            connection.execute('COMMIT')
        except sqlite3.Error:
            try: connection.execute('ROLLBACK')
            except sqlite3.Error: pass
            self._drop_connection(self._conn_key())

def _discard_inherited_semantic_hash_connections() -> None:
    pid = os.getpid()
    for key in [k for k in SqliteSemanticHashStore._conns if k[0] != pid]: SqliteSemanticHashStore._conns.pop(key, None)
    for key in [k for k in SqliteSemanticHashStore._initialized_dbs if k[0] != pid]: SqliteSemanticHashStore._initialized_dbs.discard(key)

if hasattr(os, 'register_at_fork'): os.register_at_fork(after_in_child=_discard_inherited_semantic_hash_connections)

@dataclass(frozen=True)
class AdvisorCacheLayout:
    application_cache_dir_name: str = 'nominal-refactor-advisor'
    environment_cache_home_name: str = 'NRA_CACHE_HOME'
    xdg_cache_home_name: str = 'XDG_CACHE_HOME'
    ast_parse_entry_name: str = 'ast'
    analysis_entry_name: str = 'analysis'
    semantic_descent_entry_name: str = 'semantic_descent'
    query_index_entry_name: str = 'query-index'
    type_baseline_entry_name: str = 'mypy-baselines'
    shared_entry_name: str = 'shared'
    def configured_cache_home(self): return Path(value) if (value := os.environ.get(self.environment_cache_home_name)) else None
    def host_cache_home(self): return explicit if (explicit := self.configured_cache_home()) is not None else RuntimeLayout.actual_user_home() / '.cache' / self.application_cache_dir_name
    def persistent_cache_home(self): return explicit_cache_home if (explicit_cache_home := self.configured_cache_home()) is not None else Path(xdg_cache_home) / self.application_cache_dir_name if (xdg_cache_home := os.environ.get(self.xdg_cache_home_name)) else Path.home() / '.cache' / self.application_cache_dir_name
    def persistent_cache_base(self): return self.persistent_cache_home() / self.shared_entry_name
    def parse_cache_dir(self): return self.persistent_cache_base() / self.ast_parse_entry_name
    def analysis_cache_dir(self): return self.persistent_cache_base() / self.analysis_entry_name
    def semantic_descent_cache_dir(self): return self.persistent_cache_base() / self.semantic_descent_entry_name
    def query_index_cache_dir(self): return self.persistent_cache_base() / self.query_index_entry_name
    def type_baseline_cache_dir(self): return self.persistent_cache_base() / self.type_baseline_entry_name
    def analysis_sibling(self, parse_cache_dir): return parse_cache_dir.parent / self.analysis_entry_name if parse_cache_dir.name == self.ast_parse_entry_name else parse_cache_dir.with_name(f'{parse_cache_dir.name}-{self.analysis_entry_name}')
    def semantic_descent_sibling(self, parse_cache_dir): return parse_cache_dir.parent / self.semantic_descent_entry_name if parse_cache_dir.name == self.ast_parse_entry_name else parse_cache_dir.with_name(f'{parse_cache_dir.name}-{self.semantic_descent_entry_name}')

advisor_cache_layout = AdvisorCacheLayout()
@dataclass(frozen=True, kw_only=True)
class AdvisorCacheRetentionPolicy:
    max_root_count: int = 128
    max_total_bytes: int = 4 * 1024 ** 3
    max_root_bytes: int = 2 * 1024 ** 3
    max_root_file_count: int = 120000
    maintenance_interval_seconds: float = 3600.0
    prune_target_share: float = 0.6
    active_lock_seconds: float = 600.0

_maintenance_stamp_name = '.retention-maintained'


_maintenance_lock_name = '.retention.lock'


def advisor_cache_retention_maintain(cache_home: Path, policy: AdvisorCacheRetentionPolicy, active_cache_base: Path) -> None:
    try:
        cache_home.mkdir(parents=True, exist_ok=True)
        active_cache_base.mkdir(parents=True, exist_ok=True)
    except OSError: return
    try: os.utime(active_cache_base)
    except OSError: pass
    if not _advisor_cache_retention_maintenance_due(cache_home, policy): return
    try: _advisor_cache_retention_maintenance_stamp_path(cache_home).touch(exist_ok=True)
    except OSError: return
    subprocess.Popen(
        ChildSearchPath.this_package().isolated_argv(_SWEEP_IN_CHILD, str(cache_home), str(active_cache_base)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=ChildSearchPath.this_package().environment(),
    )


def _advisor_cache_retention_maintenance_stamp_path(cache_home: Path) -> Path:
    def _maintenance_stamp_path(self) -> Path: return cache_home / _maintenance_stamp_name


def _advisor_cache_retention_maintenance_due(cache_home: Path, policy: AdvisorCacheRetentionPolicy) -> bool:
    try: age_seconds = time() - _advisor_cache_retention_maintenance_stamp_path(cache_home).stat().st_mtime
    except OSError: return True
    return age_seconds >= policy.maintenance_interval_seconds

# The detached sweep imports the same package copy as its parent (`ChildSearchPath.this_package`), so it is right
# under `nra --from CHECKOUT` too.
_SWEEP_IN_CHILD = '\nimport sys\nfrom pathlib import Path\nfrom nominal_refactor_advisor.cache_paths import AdvisorCacheRetention\nAdvisorCacheRetention(Path(sys.argv[1])).sweep(Path(sys.argv[2]))\n'

def maintain_default_cache() -> None: advisor_cache_retention_maintain(
    advisor_cache_layout.persistent_cache_home(),
    AdvisorCacheRetentionPolicy(),
    advisor_cache_layout.persistent_cache_base(),
)

def default_parse_cache_dir() -> Path: return advisor_cache_layout.parse_cache_dir()

def default_semantic_descent_cache_dir() -> Path: return advisor_cache_layout.semantic_descent_cache_dir()

def default_query_index_cache_dir() -> Path: return advisor_cache_layout.query_index_cache_dir()

