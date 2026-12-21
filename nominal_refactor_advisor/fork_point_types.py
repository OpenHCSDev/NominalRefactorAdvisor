"""Memory-admitted keyed baseline diagnostics owned by the heavy-run zygote.

Matching requests share immutable baseline errors, not a mutable compiler graph.
Every distinct head gets a fresh native build. A seed child exits and is reaped
before its errors are published; no baseline AST server stays resident.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import importlib
import inspect
import json
import logging
import os
import pickle
import re
import signal
import sys
import threading
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from time import monotonic, perf_counter, time as wall_time
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import PythonModuleInputs
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.interpreter import PythonVersion
from nominal_refactor_advisor.resident_store import (
    ExecutionWorkingDirectory,
    ResidentRepoStore,
)
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.heavy_run_progress import (
    BuildingSeedProgress,
    FailedSeedProgress,
    HeavyRunProgress,
    ReadySeedProgress,
    WaitingOnSeedProgress,
)
from nominal_refactor_advisor.type_checker_session import (
    AnchorBaselineMeta,
    PendingTypeErrorsChild,
    SourceState,
    TextState,
    TypeErrors,
    _repo_relative_path,
)
from nominal_refactor_advisor.worker_plan import ProcessTreeMemory
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

logger = logging.getLogger(__name__)

_WARM_IDLE_SECONDS = 600.0


def repository_common_root(directory: str) -> str:
    """Shared git common directory across all worktrees of one repository."""
    for candidate in (Path(directory), *Path(directory).parents):
        dot_git = candidate / ".git"
        if dot_git.is_dir():
            return str(dot_git.resolve())
        if dot_git.is_file():
            try:
                pointer = dot_git.read_text(encoding="utf-8").partition("gitdir:")[2].strip()
            except OSError:
                break
            git_dir = (candidate / pointer).resolve()
            return str(git_dir.parent.parent if git_dir.parent.name == "worktrees" else git_dir)
    return str(Path(directory).resolve())


def _remap_rel_errors_to_repo(
    rel_errors: Mapping[str, tuple[str, ...]],
    repo_root: Path,
) -> TypeErrors:
    resolved_root = repo_root.resolve()
    by_file: dict[str, tuple[str, ...]] = {}
    for rel, messages in rel_errors.items():
        mapped = rel if os.path.isabs(rel) else str(resolved_root / rel)
        by_file[mapped] = messages
    return TypeErrors(by_file)


def _errors_to_rel_map(
    errors: TypeErrors,
    repo_root: Path,
) -> dict[str, tuple[str, ...]]:
    resolved_root = repo_root.resolve()
    return {
        _repo_relative_path(path, resolved_root): tuple(messages)
        for path, messages in errors.by_file.items()
    }


@dataclass(frozen=True)
class CommitCodeIdentity:
    """The fork-point commit and NRA code identifying a worktree-independent lineage."""

    fork_point: str
    code: str


@dataclass(frozen=True)
class ForkPointIdentity(CommitCodeIdentity):
    """The checkout, fork-point commit and NRA code identifying a diff lineage."""

    repo_root: str


@dataclass(frozen=True)
class ForkPointKey(ForkPointIdentity):
    """The lineage and exact native compiler inputs, including its import directory."""

    working_directory: Path
    base_sources: str
    mypy_options: str

    @classmethod
    def of(
        cls,
        *,
        repo_root: str,
        fork_point: str,
        base: SourceState,
        code: str,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> ForkPointKey:
        TypeErrors.require_available()
        resolved_root = Path(repo_root).resolve()
        state = base.state
        relative_state = tuple(
            (_repo_relative_path(path, resolved_root), module_name, text)
            for path, module_name, text in state
        )
        overridden = frozenset(path for path, _name, _text in state)
        active_inputs = PythonModuleInputs.current() if baseline_inputs is None else baseline_inputs
        providers = tuple(
            (_repo_relative_path(str(path), resolved_root), content, observed)
            for path, content, observed in active_inputs.compiler_sources()
            if str(path) not in overridden
        )
        sources = hashlib.blake2s(pickle.dumps((relative_state, providers)), digest_size=16)
        options = cls._normalized_mypy_options_snapshot()
        digest = hashlib.blake2s(repr(sorted(options.items())).encode(), digest_size=16)
        return cls(
            repo_root=repo_root,
            fork_point=fork_point,
            code=code,
            working_directory=ExecutionWorkingDirectory.current(),
            base_sources=sources.hexdigest(),
            mypy_options=digest.hexdigest(),
        )

    _SEMANTIC_ENV_KEYS: ClassVar[tuple[str, ...]] = (
        "implementation_name",
        "python_version",
        "sys_platform",
        "platform_machine",
    )

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def _semantic_runtime_environment_digest(
        environment_path: Path,
        package_name: str,
        fallback_sha256: str,
    ) -> str:
        """Hash installed third-party packages and Python ABI without ephemeral runtime paths.

        `environment.json` is `pip inspect` output whose `metadata_location` embeds
        `runtimes/<hash>/lib/...`, so hashing the raw file (`environment_sha256`)
        changes on every `nra install` even when every dependency version is identical.
        """
        try:
            raw = json.loads(environment_path.read_text(encoding="utf-8"))
            env = raw["environment"]
            installed = raw["installed"]
            own_package = re.sub(r"[-_.]+", "-", package_name).lower()
            packages = sorted(
                (
                    re.sub(r"[-_.]+", "-", str(entry["metadata"]["name"])).lower(),
                    str(entry["metadata"]["version"]),
                )
                for entry in installed
                if re.sub(r"[-_.]+", "-", str(entry["metadata"]["name"])).lower() != own_package
            )
            env_values = [env.get(key) for key in ForkPointKey._SEMANTIC_ENV_KEYS]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return fallback_sha256
        payload = {"environment": env_values, "packages": packages}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _normalized_mypy_options_snapshot() -> dict[str, object]:
        """Snapshot `TypeErrors.options()` without ephemeral managed-runtime paths.

        Every managed `nra install` creates a fresh `/runtimes/<hash>/bin/python` path
        and writes `metadata_location` paths inside `environment.json` that embed that
        directory even when third-party dependency versions and mypy are unchanged.
        Replacing `python_executable` with a path-independent digest of the runtime's
        installed third-party packages preserves exact dependency sensitivity while
        stopping NRA code installs from busting every repository's persisted mypy
        baseline cache and seed lineage.
        """
        options = dict(TypeErrors.options().snapshot())
        runtime = RuntimeRef.running()
        if runtime.manifest_path.is_file() and options.get("python_executable") in {
            str(runtime.python),
            sys.executable,
            str(Path(sys.executable).resolve()),
        }:
            manifest = runtime.manifest
            env_digest = ForkPointKey._semantic_runtime_environment_digest(
                runtime.environment_path,
                manifest.package,
                manifest.environment_sha256,
            )
            options["python_executable"] = f"nra-runtime-env:{env_digest}"
        return options

    @staticmethod
    @functools.cache
    def _diagnostic_producer_digest() -> str:
        """Fingerprint the compiler producer without checkout or runtime paths."""
        source = Path(inspect.getfile(TypeErrors)).read_bytes()
        return hashlib.blake2s(source, digest_size=16).hexdigest()

    @property
    def lineage_scope(self) -> str:
        """Repo/compiler-scoped virtual namespace shared across fork-point commits and worktrees."""
        mypy_version = importlib.import_module("mypy.version").__version__
        payload = (
            self._diagnostic_producer_digest(),
            repository_common_root(self.repo_root),
            self.mypy_options,
            PythonVersion.running(),
            mypy_version,
        )
        return hashlib.blake2s(pickle.dumps(payload), digest_size=16).hexdigest()

    @property
    def cache_digest(self) -> str:
        """Content-addressed 32-hex identifier for the persisted baseline diagnostics & DB.

        Independent of the broad NRA `code` identity, checkout path,
        `working_directory` and `fork_point` SHA. The diagnostic producer's own
        source participates separately, so unrelated changes retain shared baselines.
        """
        mypy_version = importlib.import_module("mypy.version").__version__
        payload = (
            self._diagnostic_producer_digest(),
            repository_common_root(self.repo_root),
            self.base_sources,
            self.mypy_options,
            PythonVersion.running(),
            mypy_version,
        )
        return hashlib.blake2s(pickle.dumps(payload), digest_size=16).hexdigest()


@dataclass(frozen=True)
class _PersistedBaselineRecord:
    """Serialized worktree-independent baseline record stored beside a fork-point SQLite DB."""

    digest: str
    rel_errors: dict[str, tuple[str, ...]]
    db_path: str
    anchor_meta: AnchorBaselineMeta | None = None

    def usable_anchor(self) -> AnchorBaselineMeta | None:
        anchor = self.anchor_meta
        if anchor is None:
            return None
        if not anchor.has_existing_db():
            return None
        return anchor


@dataclass(frozen=True)
class StoredForkPointBaseline:
    """An immutable persisted baseline SQLite cache and its exact baseline errors."""

    key: ForkPointKey
    base_errors: TypeErrors
    db_path: Path
    anchor_meta: AnchorBaselineMeta | None = None

    def _usable_anchor(self) -> AnchorBaselineMeta | None:
        anchor = self.anchor_meta
        if anchor is None:
            return None
        return anchor if anchor.has_existing_db() else None

    def incremental_head(self, head: SourceState, base: SourceState) -> TypeErrors:
        """Build `head` incrementally in-process from the shared anchor or baseline DB."""
        anchor = self._usable_anchor()
        if anchor is not None:
            return TypeErrors.incremental_from_anchor(
                head,
                base,
                Path(self.key.repo_root),
                anchor,
                base_errors=self.base_errors,
            )
        return TypeErrors.incremental_from_baseline(
            head,
            base,
            self.db_path,
            namespace_scope=self.key.lineage_scope,
            base_errors=self.base_errors,
        )

    def start_incremental_head(
        self, head: SourceState, base: SourceState
    ) -> PendingTypeErrorsChild | TypeErrors:
        """Start an isolated child build of `head` from the shared anchor or baseline DB."""
        anchor = self._usable_anchor()
        if anchor is not None:
            return TypeErrors.start_child_from_anchor(
                head,
                base,
                Path(self.key.repo_root),
                anchor,
                base_errors=self.base_errors,
            )
        return TypeErrors.start_child_incremental(
            head,
            base,
            self.db_path,
            namespace_scope=self.key.lineage_scope,
            base_errors=self.base_errors,
        )

    def head_errors(
        self,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> TypeErrors:
        """Build `head` incrementally against `db_path` (or shared anchor), rebuilding if evicted."""
        if head.state == base.state:
            return self.base_errors
        db_path = self.db_path
        anchor = self._usable_anchor()
        if not db_path.is_file():
            if baseline_inputs is not None:
                with baseline_inputs.activated():
                    rebuilt = ForkPointBaselineCache.for_key(self.key).ensure_in_child(base)
            else:
                rebuilt = ForkPointBaselineCache.for_key(self.key).ensure_in_child(base)
            db_path = rebuilt.db_path
            anchor = rebuilt._usable_anchor()
        if anchor is not None:
            return TypeErrors.in_child_from_anchor(
                head,
                base,
                Path(self.key.repo_root),
                anchor,
                base_errors=self.base_errors,
            )
        return TypeErrors.in_child_incremental(
            head, base, db_path,
            namespace_scope=self.key.lineage_scope,
            base_errors=self.base_errors,
        )


@dataclass(frozen=True)
class ForkPointBaselineCache:
    """Persistent disk cache of immutable `ForkPointKey` baseline errors and SQLite mypy DB."""

    key: ForkPointKey
    root: Path

    @classmethod
    def for_key(cls, key: ForkPointKey) -> ForkPointBaselineCache:
        return cls(key=key, root=advisor_cache_layout.type_baseline_cache_dir())

    digest = AliasProperty[str]('key.cache_digest')

    @property
    def db_path(self) -> Path:
        return self.root / self.digest[:2] / f"{self.digest}.db"

    @property
    def errors_path(self) -> Path:
        return self.root / self.digest[:2] / f"{self.digest}.v4.errors.pickle"

    @property
    def seed_link_path(self) -> Path:
        return self.root / "seeds" / f"{self.key.lineage_scope}.db"

    @property
    def anchor_meta_path(self) -> Path:
        return self.root / "seeds" / f"{self.key.lineage_scope}.anchor.pickle"

    def _load_anchor(self) -> AnchorBaselineMeta | None:
        return AnchorBaselineMeta.load_for_scope(
            self.anchor_meta_path, expected_scope=self.key.lineage_scope
        )

    _lineage_locks_guard: ClassVar[threading.Lock] = threading.Lock()
    _lineage_locks: ClassVar[dict[str, threading.Lock]] = {}

    @classmethod
    def _in_process_lineage_lock(cls, lineage_scope: str) -> threading.Lock:
        with cls._lineage_locks_guard:
            lock = cls._lineage_locks.get(lineage_scope)
            if lock is None:
                lock = threading.Lock()
                cls._lineage_locks[lineage_scope] = lock
            return lock

    @contextmanager
    def _locked_lineage(self) -> Iterator[None]:
        """Single-flight lock across both resident threads and sibling processes per repo lineage."""
        lock_path = self.root / "seeds" / f"{self.key.lineage_scope}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._in_process_lineage_lock(self.key.lineage_scope):
            with lock_path.open("a+b") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _write_anchor(self, anchor: AnchorBaselineMeta) -> None:
        path = self.anchor_meta_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(pickle.dumps(anchor, protocol=pickle.HIGHEST_PROTOCOL))
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _resolve_seed_db(self) -> Path | None:
        link = self.seed_link_path
        try:
            resolved = link.resolve(strict=True)
        except OSError:
            return None
        return resolved if resolved.is_file() else None

    _KEEP_RECENT_NON_SEED_DBS: ClassVar[int] = 8
    _KEEP_RECENT_SEED_SCOPES: ClassVar[int] = 16
    _PRUNE_MIN_AGE_SECONDS: ClassVar[float] = 120.0
    _SEED_PRUNE_MIN_AGE_SECONDS: ClassVar[float] = 3600.0

    def _update_seed_link(self) -> None:
        link = self.seed_link_path
        link.parent.mkdir(parents=True, exist_ok=True)
        tmp = link.with_name(f".{link.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.unlink(missing_ok=True)
            os.symlink(self.db_path, tmp)
            os.replace(tmp, link)
        except OSError:
            tmp.unlink(missing_ok=True)
        self._prune_stale_baselines()

    def _unlink_unlocked_seed_lock(self, lock_path: Path, now: float) -> None:
        try:
            if now - lock_path.stat().st_mtime < self._SEED_PRUNE_MIN_AGE_SECONDS:
                return
            with lock_path.open("r+b") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    lock_path.unlink(missing_ok=True)
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def _unlink_stale_seed_scope(self, seeds_dir: Path, scope: str, now: float) -> None:
        if scope == self.key.lineage_scope:
            return
        for path in (
            seeds_dir / f"{scope}.db",
            seeds_dir / f"{scope}.anchor.pickle",
        ):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._unlink_unlocked_seed_lock(seeds_dir / f"{scope}.lock", now)

    def _collect_active_seeds(self, seeds_dir: Path, now: float) -> set[Path]:
        active_seeds: set[Path] = {self.db_path.resolve()}
        active_scopes: set[str] = {self.key.lineage_scope}
        if not seeds_dir.is_dir():
            return active_seeds
        other_seeds: list[tuple[float, str, Path]] = []
        for seed_link in seeds_dir.glob("*.db"):
            scope = seed_link.stem
            try:
                resolved = seed_link.resolve(strict=True)
                mtime = resolved.stat().st_mtime
            except OSError:
                try:
                    if now - seed_link.lstat().st_mtime >= self._PRUNE_MIN_AGE_SECONDS:
                        self._unlink_stale_seed_scope(seeds_dir, scope, now)
                except OSError:
                    pass
                continue
            if scope == self.key.lineage_scope:
                active_seeds.add(resolved)
            else:
                other_seeds.append((mtime, scope, resolved))
        other_seeds.sort(reverse=True)
        keep_others = max(0, self._KEEP_RECENT_SEED_SCOPES - 1)
        for _mtime, scope, resolved in other_seeds[:keep_others]:
            active_seeds.add(resolved)
            active_scopes.add(scope)
        for mtime, scope, resolved in other_seeds[keep_others:]:
            if now - mtime < self._SEED_PRUNE_MIN_AGE_SECONDS:
                active_seeds.add(resolved)
                active_scopes.add(scope)
            else:
                self._unlink_stale_seed_scope(seeds_dir, scope, now)
        for anchor_file in seeds_dir.glob("*.anchor.pickle"):
            scope = anchor_file.name.removesuffix(".anchor.pickle")
            if scope in active_scopes:
                continue
            try:
                if now - anchor_file.stat().st_mtime >= self._SEED_PRUNE_MIN_AGE_SECONDS:
                    anchor_file.unlink(missing_ok=True)
            except OSError:
                pass
        for lock_file in seeds_dir.glob("*.lock"):
            if lock_file.stem in active_scopes:
                continue
            self._unlink_unlocked_seed_lock(lock_file, now)
        return active_seeds

    def _prune_stale_baselines(self) -> None:
        """Keep bounded recent lineage seeds plus newest non-seed baselines; remove older stale DBs."""
        now = wall_time()
        try:
            active_seeds = self._collect_active_seeds(self.root / "seeds", now)
            non_seed_candidates: list[tuple[float, Path]] = []
            for db_file in self.root.glob("*/*.db"):
                if db_file.parent.name == "seeds":
                    continue
                try:
                    resolved = db_file.resolve()
                    if resolved in active_seeds:
                        continue
                    mtime = db_file.stat().st_mtime
                except OSError:
                    continue
                non_seed_candidates.append((mtime, db_file))
            non_seed_candidates.sort(reverse=True)
            for mtime, stale_db in non_seed_candidates[self._KEEP_RECENT_NON_SEED_DBS :]:
                if now - mtime < self._PRUNE_MIN_AGE_SECONDS:
                    continue
                for target in (
                    stale_db,
                    Path(f"{stale_db}-wal"),
                    Path(f"{stale_db}-shm"),
                    stale_db.with_suffix(".errors.pickle"),
                ):
                    target.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def load_errors_from(key: ForkPointKey, errors_path: Path) -> TypeErrors:
        record: _PersistedBaselineRecord = pickle.loads(errors_path.read_bytes())
        if record.digest != key.cache_digest:
            raise ValueError(
                f"Baseline errors cache mismatch at {errors_path}: expected {key.cache_digest}"
            )
        return _remap_rel_errors_to_repo(record.rel_errors, Path(key.repo_root))

    def load(self) -> StoredForkPointBaseline | None:
        if not self.errors_path.is_file():
            return None
        try:
            record: _PersistedBaselineRecord = pickle.loads(self.errors_path.read_bytes())
        except (OSError, EOFError, ValueError, AttributeError, pickle.UnpicklingError):
            self.errors_path.unlink(missing_ok=True)
            self.db_path.unlink(missing_ok=True)
            return None
        if record.digest != self.digest:
            return None
        db_path = Path(record.db_path)
        if not db_path.is_file():
            return None
        try:
            os.utime(db_path)
            os.utime(self.errors_path)
        except OSError:
            pass
        remapped = _remap_rel_errors_to_repo(record.rel_errors, Path(self.key.repo_root))
        return StoredForkPointBaseline(
            self.key, remapped, db_path, anchor_meta=record.usable_anchor()
        )

    def ensure_in_process(self, base: SourceState) -> StoredForkPointBaseline:
        """Load, fine-grained-advance from the lineage anchor, or build the baseline DB."""
        cached = self.load()
        if cached is not None:
            return cached
        with self._locked_lineage():
            cached = self.load()
            if cached is not None:
                return cached
            repo_root = Path(self.key.repo_root)
            anchor = self._load_anchor()
            if anchor is not None:
                advanced = TypeErrors.advance_baseline_from_anchor(
                    base,
                    repo_root,
                    anchor,
                    max_changed=48,
                    destination_db=self.db_path,
                )
                if advanced is not None:
                    return self._store_advanced_anchor(
                        base=base,
                        repo_root=repo_root,
                        anchor=anchor,
                        advanced=advanced,
                    )
            base_errors = TypeErrors.build_baseline_cache(
                base,
                self.db_path,
                namespace_scope=self.key.lineage_scope,
                seed_db=self._resolve_seed_db(),
            )
            fresh_anchor = AnchorBaselineMeta.from_build(
                db_path=self.db_path,
                namespace_scope=self.key.lineage_scope,
                repo_root=repo_root,
                base=base,
                errors=base_errors,
            )
            self._write_errors(base_errors, db_path=self.db_path, anchor_meta=fresh_anchor)
            self._write_anchor(fresh_anchor)
            self._update_seed_link()
            return StoredForkPointBaseline(self.key, base_errors, self.db_path, anchor_meta=fresh_anchor)

    def ensure_in_child(self, base: SourceState) -> StoredForkPointBaseline:
        """Load, fine-grained-advance in a child, or build the baseline DB in an isolated child."""
        cached = self.load()
        if cached is not None:
            return cached
        with self._locked_lineage():
            cached = self.load()
            if cached is not None:
                return cached
            repo_root = Path(self.key.repo_root)
            anchor = self._load_anchor()
            if anchor is not None:
                advanced = TypeErrors.in_child_advance_from_anchor(
                    base,
                    repo_root,
                    anchor,
                    max_changed=48,
                    destination_db=self.db_path,
                )
                if advanced is not None:
                    return self._store_advanced_anchor(
                        base=base,
                        repo_root=repo_root,
                        anchor=anchor,
                        advanced=advanced,
                    )
            base_errors = TypeErrors.in_child_baseline(
                base,
                self.db_path,
                namespace_scope=self.key.lineage_scope,
                seed_db=self._resolve_seed_db(),
            )
            fresh_anchor = AnchorBaselineMeta.from_build(
                db_path=self.db_path,
                namespace_scope=self.key.lineage_scope,
                repo_root=repo_root,
                base=base,
                errors=base_errors,
            )
            self._write_errors(base_errors, db_path=self.db_path, anchor_meta=fresh_anchor)
            self._write_anchor(fresh_anchor)
            self._update_seed_link()
            return StoredForkPointBaseline(self.key, base_errors, self.db_path, anchor_meta=fresh_anchor)

    def _store_advanced_anchor(
        self,
        *,
        base: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        advanced: TypeErrors,
    ) -> StoredForkPointBaseline:
        if self.db_path.is_file():
            fresh_anchor = AnchorBaselineMeta.from_build(
                db_path=self.db_path,
                namespace_scope=anchor.namespace_scope,
                repo_root=repo_root,
                base=base,
                errors=advanced,
            )
            self._write_errors(advanced, db_path=self.db_path, anchor_meta=fresh_anchor)
            self._write_anchor(fresh_anchor)
            self._update_seed_link()
            return StoredForkPointBaseline(
                self.key, advanced, self.db_path, anchor_meta=fresh_anchor
            )
        anchor_db = Path(anchor.db_path)
        try:
            os.utime(anchor_db)
        except OSError:
            pass
        self._write_errors(advanced, db_path=anchor_db, anchor_meta=anchor)
        return StoredForkPointBaseline(self.key, advanced, anchor_db, anchor_meta=anchor)

    def _write_errors(
        self,
        base_errors: TypeErrors,
        *,
        db_path: Path | None = None,
        anchor_meta: AnchorBaselineMeta | None = None,
    ) -> None:
        self.errors_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_db = self.db_path if db_path is None else db_path
        rel_errors = _errors_to_rel_map(base_errors, Path(self.key.repo_root))
        payload = _PersistedBaselineRecord(
            digest=self.digest,
            rel_errors=rel_errors,
            db_path=str(resolved_db),
            anchor_meta=anchor_meta,
        )
        tmp = self.errors_path.with_name(
            f".{self.errors_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            os.replace(tmp, self.errors_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


@dataclass(frozen=True)
class ForkPointSeed:
    """An admitted baseline's texts and retained compiler input authority."""

    key: ForkPointKey
    base: TextState
    inputs: PythonModuleInputs


class _SeedOutcome(ABC):
    """The seed child's one reply on its readiness pipe."""

    @abstractmethod
    def apply(self, seeding: SeedingWarmBuild) -> ForkPointBuild:
        """Reap the child and publish its result."""


@dataclass(frozen=True)
class _SeedReady(_SeedOutcome):
    baseline_db: Path
    errors_path: Path
    built_seconds: float
    anchor_meta: AnchorBaselineMeta | None = None

    def apply(self, seeding: SeedingWarmBuild) -> ForkPointBuild:
        seeding.finish_child()
        logger.info(
            "type errors: cached baseline %s ready (%.1f s; child reaped, total %.1f s)",
            seeding.key.fork_point[:8],
            self.built_seconds,
            perf_counter() - seeding.started,
        )
        return ReadyWarmBuild(
            seeding.key,
            None,
            self.baseline_db,
            self.errors_path,
            anchor_meta=self.anchor_meta,
        )


@dataclass(frozen=True)
class _SeedFailed(_SeedOutcome):
    detail: str

    def apply(self, seeding: SeedingWarmBuild) -> ForkPointBuild:
        logger.warning(
            "type errors: baseline %s failed:\n%s",
            seeding.key.fork_point[:8],
            self.detail,
        )
        seeding.terminate_child("baseline seed failed")
        return FailedWarmBuild(self.detail)


def _say(message: str) -> None:
    """Tell the requester and the server's log."""

    print(f"nra: type errors: {message}", file=sys.stderr, flush=True)
    logger.info("type errors: %s", message)


def _serve_warm_child(seed: ForkPointSeed, ready_writer: Connection) -> None:
    """Build or load the baseline SQLite cache once; the caller exits immediately after."""

    signal.signal(signal.SIGTERM, lambda _sig, _frame: os._exit(0))
    try:
        os.chdir(seed.key.working_directory)
        started = perf_counter()
        with seed.inputs.activated(), ScanCache.isolated_scope():
            cache = ForkPointBaselineCache.for_key(seed.key)
            stored = cache.ensure_in_process(seed.base)
        ready_writer.send(
            _SeedReady(
                stored.db_path,
                cache.errors_path,
                perf_counter() - started,
                anchor_meta=stored.anchor_meta,
            )
        )
    except BaseException:  # noqa: BLE001
        ready_writer.send(_SeedFailed(traceback.format_exc()))
    finally:
        ready_writer.close()


class PendingTypeComparison:
    """An in-flight `(head_errors, base_errors)` comparison overlapping with detectors."""

    _terminate_fn: Callable[[], None] | None = None

    def __init__(
        self,
        wait_fn: Callable[[], tuple[TypeErrors, TypeErrors]],
        terminate_fn: Callable[[], None] | None = None,
        *,
        ready_fn: Callable[[], bool],
    ) -> None:
        self._wait_fn = wait_fn
        self._terminate_fn = terminate_fn
        self._ready_fn = ready_fn

    def ready(self) -> bool:
        """Whether this comparison can be collected without waiting or starting work."""
        return self._ready_fn()

    def wait(self) -> tuple[TypeErrors, TypeErrors]:
        """Collect `(head_errors, base_errors)` and release any borrowed baseline slot."""
        return self._wait_fn()

    def terminate(self) -> None:
        """Terminate any running child and release borrowed resources on early abort."""
        if self._terminate_fn is not None:
            self._terminate_fn()


@dataclass(frozen=True)
class ReadyTypeComparison(PendingTypeComparison):
    head_errors: TypeErrors
    base_errors: TypeErrors

    def ready(self) -> bool:
        return True

    def wait(self) -> tuple[TypeErrors, TypeErrors]:
        return self.head_errors, self.base_errors


class PendingIncrementalComparison(PendingTypeComparison):
    """Incremental head build running in an isolated child against a warm baseline DB."""

    def __init__(
        self,
        child: PendingTypeErrorsChild,
        base_errors: TypeErrors,
        *,
        on_finish: Callable[[], None] | None = None,
        say_label: str | None = None,
    ) -> None:
        self._child = child
        self._base_errors = base_errors
        self._on_finish = on_finish
        self._say_label = say_label
        self._started = perf_counter()
        self._released = False

    def _release(self) -> None:
        if not self._released:
            self._released = True
            if self._on_finish is not None:
                self._on_finish()

    def ready(self) -> bool:
        return self._child.ready()

    def wait(self) -> tuple[TypeErrors, TypeErrors]:
        wait_started = perf_counter()
        try:
            head_errors = self._child.wait_errors()
        finally:
            self._release()
        if self._say_label is not None:
            now = perf_counter()
            _say(
                f"{self._say_label} in {now - wait_started:.2f} s "
                f"(wall since launch {now - self._started:.2f} s)"
            )
        return head_errors, self._base_errors

    def terminate(self) -> None:
        try:
            self._child.terminate()
        finally:
            self._release()


def _child_fork_point_compared(
    key: ForkPointKey,
    head_state: tuple[tuple[str, str, str], ...],
    base_state: tuple[tuple[str, str, str], ...],
    baseline_inputs: PythonModuleInputs | None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Build or load the disk baseline and compare head inside one isolated child."""
    base = TextState(base_state)
    head = TextState(head_state)
    if baseline_inputs is not None:
        with baseline_inputs.activated():
            stored = ForkPointBaselineCache.for_key(key).ensure_in_process(base)
    else:
        stored = ForkPointBaselineCache.for_key(key).ensure_in_process(base)
    head_errors = stored.incremental_head(head, base)
    return dict(head_errors.by_file), dict(stored.base_errors.by_file)


_FORK_POINT_COMPARED_CHILD = (
    f"import os, pickle, sys; from {__name__} import {_child_fork_point_compared.__name__}; "
    f"sys.stdout.buffer.write(pickle.dumps({_child_fork_point_compared.__name__}("
    "*pickle.load(sys.stdin.buffer)))); sys.stdout.buffer.flush(); os._exit(0)"
)


class ForkPointBuild(ABC):
    """What this process holds of a baseline's diagnostics."""

    needs_seed: ClassVar[bool] = False

    def progress(self, key: ForkPointKey) -> HeavyRunProgress:
        return WaitingOnSeedProgress(key.fork_point)

    def memory_kib(self) -> int:
        return 0

    def reply_to(self, send: Callable[[object], None]) -> bool:
        """Publish a usable build, or keep the worker's request pending."""
        return False

    @abstractmethod
    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        """Fresh head errors and baseline errors under the exact build key."""

    def start_compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        """Launch comparison asynchronously when supported; default runs synchronously."""
        try:
            head_errors, base_errors, _ = self.compared(
                key, head, base, baseline_inputs=baseline_inputs
            )
            return ReadyTypeComparison(head_errors, base_errors)
        finally:
            if on_finish is not None:
                on_finish()

    def seeded_for(
        self, seed: ForkPointSeed, close_in_child: Sequence[Connection] = ()
    ) -> ForkPointBuild:
        return self

    def start_seeding(
        self, close_in_child: Sequence[Connection] = ()
    ) -> ForkPointBuild:
        return self

    def resolve_brokered(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        request_seed: Callable[[], ForkPointBuild],
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        """Use this build directly; a miss reply overrides to supply the seed once."""
        del request_seed
        return self.compared(key, head, base, baseline_inputs=baseline_inputs)

    def resolve_brokered_start(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        start_seed: Callable[[], Callable[[], ForkPointBuild]],
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        """Start this build directly; a miss reply overrides to launch seeding without blocking."""
        del start_seed
        return self.start_compared(
            key, head, base, baseline_inputs=baseline_inputs, on_finish=on_finish,
        )

    def append_waitable(self, waitables: list[Connection]) -> None:
        """Append the seed's readiness pipe while serving."""

    def advance_ready(self) -> ForkPointBuild:
        return self

    def dropped(self, why: str) -> ForkPointBuild:
        return self


class NeverWarm(ForkPointBuild):
    """Outside the zygote: reuse or populate the disk baseline cache and build head incrementally."""

    def start_compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        stored = ForkPointBaselineCache.for_key(key).load()
        if stored is not None:
            started = stored.start_incremental_head(head, base)
            if isinstance(started, TypeErrors):
                if on_finish is not None:
                    on_finish()
                return ReadyTypeComparison(started, stored.base_errors)
            return PendingIncrementalComparison(
                started, stored.base_errors, on_finish=on_finish,
            )
        TypeErrors.require_available()
        request = pickle.dumps((
            key,
            head.state,
            base.state,
            PythonModuleInputs.current() if baseline_inputs is None else baseline_inputs,
        ))
        child = PendingTypeErrorsChild(
            _FORK_POINT_COMPARED_CHILD, request, "fork-point type-error comparison's",
        )
        if on_finish is not None:
            on_finish()
        def _wait() -> tuple[TypeErrors, TypeErrors]:
            head_map, base_map = pickle.loads(child.wait_bytes())
            return TypeErrors(head_map), TypeErrors(base_map)

        return PendingTypeComparison(_wait, child.terminate, ready_fn=child.ready)

    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        if baseline_inputs is not None:
            with baseline_inputs.activated():
                stored = ForkPointBaselineCache.for_key(key).ensure_in_child(base)
        else:
            stored = ForkPointBaselineCache.for_key(key).ensure_in_child(base)
        head_errors = stored.head_errors(head, base, baseline_inputs=baseline_inputs)
        return head_errors, stored.base_errors, None


class FailedWarmBuild(ForkPointBuild):
    """A failed seed delivers its original failure to every waiting worker."""

    def __init__(self, detail: str) -> None:
        self.detail = detail

    def progress(self, key: ForkPointKey) -> HeavyRunProgress:
        return FailedSeedProgress(key.fork_point, self.detail)

    def reply_to(self, send: Callable[[object], None]) -> bool:
        send(self)
        return True

    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        del baseline_inputs
        raise RuntimeError(f"Fork-point build {key.fork_point} failed: {self.detail}")


class NoWarmBuild(ForkPointBuild):
    """A baseline waiting for its admitted users' seed dependency."""

    needs_seed = True

    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        del baseline_inputs
        raise RuntimeError("An unseeded fork point cannot answer a type comparison")

    def seeded_for(
        self, seed: ForkPointSeed, close_in_child: Sequence[Connection] = ()
    ) -> ForkPointBuild:
        return SeedingWarmBuild.start(seed, close_in_child)


class PendingWarmBuild(NoWarmBuild):
    """Holds the seed payload only until the seed child forks, then releases it."""

    def __init__(self, seed: ForkPointSeed) -> None:
        self.seed = seed

    def start_seeding(
        self, close_in_child: Sequence[Connection] = ()
    ) -> ForkPointBuild:
        return self.seeded_for(self.seed, close_in_child)


class WarmBuildSeedRequired(ForkPointBuild):
    """Zygote reply indicating neither memory nor disk cache holds this fork point yet."""

    needs_seed = True

    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        del baseline_inputs
        raise RuntimeError("A seed-required reply must supply its seed before comparison")

    def resolve_brokered(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        request_seed: Callable[[], ForkPointBuild],
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        return request_seed().compared(key, head, base, baseline_inputs=baseline_inputs)

    def resolve_brokered_start(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        start_seed: Callable[[], Callable[[], ForkPointBuild]],
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        receive_build = start_seed()
        finished = False

        def _release_once() -> None:
            nonlocal finished
            if not finished:
                finished = True
                if on_finish is not None:
                    on_finish()

        def _wait() -> tuple[TypeErrors, TypeErrors]:
            try:
                seeded = receive_build()
                pending = seeded.start_compared(
                    key,
                    head,
                    base,
                    baseline_inputs=baseline_inputs,
                    on_finish=_release_once,
                )
                return pending.wait()
            except BaseException:
                _release_once()
                raise

        return PendingTypeComparison(_wait, _release_once, ready_fn=lambda: False)


class SeedingWarmBuild(ForkPointBuild):
    """An owned seed child, retained only until its result is received and reaped."""

    def __init__(
        self, key: ForkPointKey, pid: int, ready_pipe: Connection, started: float
    ) -> None:
        self.key = key
        self.pid = pid
        self.ready_pipe = ready_pipe
        self.started = started

    def progress(self, key: ForkPointKey) -> HeavyRunProgress:
        return BuildingSeedProgress(self.key.fork_point, self.pid)

    @classmethod
    def start(
        cls, seed: ForkPointSeed, close_in_child: Sequence[Connection] = ()
    ) -> SeedingWarmBuild:
        ready_reader, ready_writer = Pipe(duplex=False)
        started = perf_counter()
        pid = os.fork()
        if pid == 0:
            ready_reader.close()
            for conn in close_in_child:
                conn.close()
            _serve_warm_child(seed, ready_writer)
            os._exit(0)
        ready_writer.close()
        logger.info(
            "type errors: started baseline %s (pid %d)", seed.key.fork_point[:8], pid,
        )
        return cls(seed.key, pid, ready_reader, started)

    def memory_kib(self) -> int:
        return ProcessTreeMemory.read(self.pid).proportional_kib

    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        del baseline_inputs
        raise RuntimeError("A seeding fork point cannot answer before its readiness event")

    def append_waitable(self, waitables: list[Connection]) -> None:
        waitables.append(self.ready_pipe)

    def advance_ready(self) -> ForkPointBuild:
        try:
            outcome: _SeedOutcome = self.ready_pipe.recv()
        except EOFError:
            self.ready_pipe.close()
            self.terminate_child("baseline seed exited before signalling ready")
            return FailedWarmBuild("baseline seed exited before signalling ready")
        self.ready_pipe.close()
        return outcome.apply(self)

    def finish_child(self) -> None:
        _, status = os.waitpid(self.pid, 0)
        if os.waitstatus_to_exitcode(status) != 0:
            raise RuntimeError(f"Baseline seed {self.pid} returned errors but exited with {status}")

    def terminate_child(self, why: str) -> None:
        try:
            os.kill(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(self.pid, 0)
        logger.info("type errors: reaped baseline %s: %s", self.key.fork_point[:8], why)

    def dropped(self, why: str) -> ForkPointBuild:
        self.ready_pipe.close()
        self.terminate_child(why)
        return NoWarmBuild()


class ReadyWarmBuild(ForkPointBuild):
    """Immutable baseline diagnostics and persisted SQLite mypy cache; seed child reaped."""

    def __init__(
        self,
        key: ForkPointKey,
        base_errors: TypeErrors | None,
        baseline_db: Path | None = None,
        errors_path: Path | None = None,
        *,
        anchor_meta: AnchorBaselineMeta | None = None,
    ) -> None:
        self.key = key
        self._base_errors = base_errors
        cache = ForkPointBaselineCache.for_key(key)
        self.baseline_db = cache.db_path if baseline_db is None else baseline_db
        self.errors_path = cache.errors_path if errors_path is None else errors_path
        self.anchor_meta = anchor_meta

    @property
    def base_errors(self) -> TypeErrors:
        if self._base_errors is None:
            self._base_errors = ForkPointBaselineCache.load_errors_from(
                self.key, self.errors_path,
            )
        return self._base_errors

    def __getstate__(
        self,
    ) -> tuple[ForkPointKey, Path, Path, TypeErrors | None, AnchorBaselineMeta | None]:
        inline_errors = None if self.errors_path.is_file() else self._base_errors
        return (self.key, self.baseline_db, self.errors_path, inline_errors, self.anchor_meta)

    def __setstate__(
        self,
        state: tuple[ForkPointKey, Path, Path, TypeErrors | None, AnchorBaselineMeta | None],
    ) -> None:
        self.key, self.baseline_db, self.errors_path, self._base_errors, self.anchor_meta = state

    def progress(self, key: ForkPointKey) -> HeavyRunProgress:
        return ReadySeedProgress(self.key.fork_point)

    def reply_to(self, send: Callable[[object], None]) -> bool:
        send(self)
        return True

    def _has_persisted_baseline(self) -> bool:
        return self.baseline_db.is_file() and (
            self._base_errors is not None or self.errors_path.is_file()
        )

    def start_compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        if key.cache_digest != self.key.cache_digest:
            if on_finish is not None:
                on_finish()
            raise ValueError(f"Baseline key mismatch: requested {key}, held {self.key}")
        if not self._has_persisted_baseline():
            return super().start_compared(
                key, head, base, baseline_inputs=baseline_inputs, on_finish=on_finish,
            )
        base_errors = (
            ForkPointBaselineCache.load_errors_from(key, self.errors_path)
            if key.repo_root != self.key.repo_root and self.errors_path.is_file()
            else self.base_errors
        )
        if self.anchor_meta is not None and Path(self.anchor_meta.db_path).is_file():
            started = TypeErrors.start_child_from_anchor(
                head,
                base,
                Path(key.repo_root),
                self.anchor_meta,
                base_errors=base_errors,
            )
        else:
            started = TypeErrors.start_child_incremental(
                head,
                base,
                self.baseline_db,
                namespace_scope=key.lineage_scope,
                base_errors=base_errors,
            )
        if isinstance(started, TypeErrors):
            if on_finish is not None:
                on_finish()
            return ReadyTypeComparison(started, base_errors)
        return PendingIncrementalComparison(
            started,
            base_errors,
            on_finish=on_finish,
            say_label=f"incremental head against cached baseline of fork point {key.fork_point[:8]}",
        )

    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        if key.cache_digest != self.key.cache_digest:
            raise ValueError(f"Baseline key mismatch: requested {key}, held {self.key}")
        started = perf_counter()
        if not self._has_persisted_baseline():
            cache = ForkPointBaselineCache.for_key(key)
            if baseline_inputs is not None:
                with baseline_inputs.activated():
                    stored = cache.ensure_in_child(base)
            else:
                stored = cache.ensure_in_child(base)
            self.baseline_db = stored.db_path
            self.errors_path = cache.errors_path
            self._base_errors = stored.base_errors
            self.anchor_meta = stored.anchor_meta
        base_errors = (
            ForkPointBaselineCache.load_errors_from(key, self.errors_path)
            if key.repo_root != self.key.repo_root and self.errors_path.is_file()
            else self.base_errors
        )
        baseline = StoredForkPointBaseline(
            key, base_errors, self.baseline_db, anchor_meta=self.anchor_meta
        )
        head_errors = baseline.head_errors(head, base, baseline_inputs=baseline_inputs)
        _say(
            f"incremental head against cached baseline of fork point "
            f"{key.fork_point[:8]} in {perf_counter() - started:.2f} s"
        )
        return head_errors, base_errors, None


@dataclass
class WarmBuildSlot:
    """One keyed baseline and its active borrowers; no eviction while borrowed."""

    key: ForkPointKey
    build: ForkPointBuild = field(default_factory=NoWarmBuild)
    users: dict[int, Callable[[object], None]] = field(default_factory=dict)
    waiting: set[int] = field(default_factory=set)
    last_used: float = field(default_factory=monotonic)

    def request(self, pid: int, send: Callable[[object], None]) -> None:
        self.users[pid] = send
        self.waiting.add(pid)
        self.last_used = monotonic()

    def release(self, pid: int) -> None:
        self.waiting.discard(pid)
        del self.users[pid]
        self.last_used = monotonic()

    def deliver(self) -> tuple[int, ...]:
        """Answer ready borrowers; report disconnected workers to the process owner."""
        disconnected: list[int] = []
        for pid in tuple(self.waiting):
            try:
                sent = self.build.reply_to(self.users[pid])
            except (BrokenPipeError, EOFError, OSError):
                disconnected.append(pid)
                continue
            if sent:
                self.waiting.remove(pid)
        return tuple(disconnected)

    def start(self, close_in_child: Sequence[Connection]) -> None:
        self.build = self.build.start_seeding(close_in_child)

    def advance(self) -> None:
        self.build = self.build.advance_ready()


@dataclass
class WarmBuildPool:
    """The zygote's keyed diagnostics under its users' whole-job reservations."""

    slots: dict[ForkPointKey, WarmBuildSlot] = field(default_factory=dict)

    def lookup(
        self, key: ForkPointKey, pid: int, send: Callable[[object], None]
    ) -> WarmBuildSlot | None:
        """Attach to an existing in-memory slot or persisted disk baseline without sending seed bytes."""
        slot = self.slots.get(key)
        if slot is None:
            cache = ForkPointBaselineCache.for_key(key)
            stored = cache.load()
            if stored is None:
                return None
            slot = WarmBuildSlot(
                key,
                ReadyWarmBuild(
                    key,
                    stored.base_errors,
                    stored.db_path,
                    cache.errors_path,
                    anchor_meta=stored.anchor_meta,
                ),
            )
            self.slots[key] = slot
        slot.request(pid, send)
        return slot

    def request(
        self, seed: ForkPointSeed, pid: int, send: Callable[[object], None]
    ) -> WarmBuildSlot:
        slot = self.slots.get(seed.key)
        if slot is None:
            slot = WarmBuildSlot(seed.key, PendingWarmBuild(seed))
            self.slots[seed.key] = slot
        slot.request(pid, send)
        return slot

    def waitables(self) -> dict[Connection, WarmBuildSlot]:
        ready: dict[Connection, WarmBuildSlot] = {}
        for slot in self.slots.values():
            channels: list[Connection] = []
            slot.build.append_waitable(channels)
            ready.update((channel, slot) for channel in channels)
        return ready

    def evict_idle(
        self, *, expired_only: bool, before_drop: Callable[[WarmBuildSlot], None],
    ) -> bool:
        idle = (slot for slot in self.slots.values() if not slot.users)
        slot = min(idle, key=lambda item: item.last_used, default=None)
        if slot is None:
            return False
        if expired_only and monotonic() - slot.last_used < _WARM_IDLE_SECONDS:
            return False
        before_drop(slot)
        slot.build = slot.build.dropped("idle baseline released for memory admission")
        del self.slots[slot.key]
        return True

    def close(self) -> None:
        for slot in self.slots.values():
            slot.build = slot.build.dropped("the zygote stopped")
        self.slots.clear()


class ForkPointTypes:
    """The comparison provider selected before the worker executes its request."""

    _build: ClassVar[ForkPointBuild] = NeverWarm()
    _scoped_build: ClassVar[ContextVar[ForkPointBuild | None]] = ContextVar(
        "nra_fork_point_build", default=None
    )

    @classmethod
    def use(cls, build: ForkPointBuild) -> None:
        cls._build = build

    @classmethod
    @contextmanager
    def scoped(cls, build: ForkPointBuild) -> Iterator[None]:
        token = cls._scoped_build.set(build)
        try:
            yield
        finally:
            cls._scoped_build.reset(token)

    @classmethod
    def _active(cls) -> ForkPointBuild:
        scoped = cls._scoped_build.get()
        return scoped if scoped is not None else cls._build

    @staticmethod
    def _resident_cache_key(
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        inputs_digest: str,
    ) -> tuple[ForkPointKey, str, str, str]:
        return (key, head.content_digest(), base.content_digest(), inputs_digest)

    @classmethod
    def compared(
        cls,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors]:
        if ResidentRepoStore.is_enabled():
            inputs_digest = (
                ""
                if baseline_inputs is None
                else hashlib.blake2b(pickle.dumps(baseline_inputs), digest_size=16).hexdigest()
            )
            cache_key = cls._resident_cache_key(key, head, base, inputs_digest)
            cached: tuple[TypeErrors, TypeErrors] | None = (
                ResidentRepoStore.get_type_comparison(*cache_key)
            )
            if cached is not None:
                return cached
            head_errors, base_errors, _ = cls._active().compared(
                key, head, base, baseline_inputs=baseline_inputs
            )
            ResidentRepoStore.put_type_comparison(*cache_key, (head_errors, base_errors))
            return head_errors, base_errors
        head_errors, base_errors, _ = cls._active().compared(
            key, head, base, baseline_inputs=baseline_inputs
        )
        return head_errors, base_errors

    @classmethod
    def start_compared(
        cls,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> PendingTypeComparison:
        if not ResidentRepoStore.is_enabled():
            return cls._active().start_compared(
                key, head, base, baseline_inputs=baseline_inputs
            )
        inputs_digest = (
            ""
            if baseline_inputs is None
            else hashlib.blake2b(pickle.dumps(baseline_inputs), digest_size=16).hexdigest()
        )
        cache_key = cls._resident_cache_key(key, head, base, inputs_digest)
        cached: tuple[TypeErrors, TypeErrors] | None = (
            ResidentRepoStore.get_type_comparison(*cache_key)
        )
        if cached is not None:
            return ReadyTypeComparison(cached[0], cached[1])
        pending = cls._active().start_compared(
            key, head, base, baseline_inputs=baseline_inputs
        )

        def _wait_and_cache() -> tuple[TypeErrors, TypeErrors]:
            result = pending.wait()
            ResidentRepoStore.put_type_comparison(*cache_key, result)
            return result

        return PendingTypeComparison(
            _wait_and_cache, pending.terminate, ready_fn=pending.ready,
        )
