"""Shared filesystem locations for advisor caches."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from time import time
from typing import ClassVar


@dataclass(frozen=True, kw_only=True)
class ParseCachePolicy:
    """Boolean policy controlling parse-cache use."""

    use_parse_cache: bool = True


@dataclass(frozen=True, kw_only=True)
class ParseCacheDirectory(ParseCachePolicy):
    """Filesystem authority for parse-cache backed analysis."""

    parse_cache_dir: Path | None = None

    @property
    def collected_family_cache_dir(self) -> Path | None:
        if not self.use_parse_cache or self.parse_cache_dir is None:
            return None
        return self.parse_cache_dir / "collected-family-v2"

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
    shared_entry_name: str = "shared"
    """Every checkout's entries live here together: they are keyed by content
    and checkout-relative paths, so a new worktree reads what another paid for."""

    def persistent_cache_home(self) -> Path:
        explicit_cache_home = os.environ.get(self.environment_cache_home_name)
        if explicit_cache_home:
            return Path(explicit_cache_home)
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


class HeavyRun:
    """At most one heavy NRA run per host: a scan, a diff gate or a codemod plan holds a lock
    under the cache home for its whole run, and a second one waits for it.

    Each heavy run holds 1-3 GB; several agents starting them at once filled a 16 GB host and got
    other sessions' work killed (Tristan, #nra 30879). Asking every agent to serialize did not
    hold, since each one's own lock covered only itself. Queries and the MCP server's reads stay
    outside the lock; they are cheap. A run that already holds the lock re-enters it (a plan
    that scans), and children forked by a run share its lock. A child that execs a new NRA
    process does not: the lock file is opened close-on-exec, so a heavy run that starts another
    heavy `nra` and waits for it would wait forever. No heavy run does today (nra-forge, #nra
    30923, checked every spawn); a heavy child must run in-process or after the lock is released."""

    lock_name: ClassVar[str] = "heavy-run.lock"
    _depth: ClassVar[int] = 0

    @classmethod
    @contextmanager
    def held(cls) -> Iterator[None]:
        if cls._depth:
            cls._depth += 1
            try:
                yield
            finally:
                cls._depth -= 1
            return
        home = advisor_cache_layout.persistent_cache_home()
        home.mkdir(parents=True, exist_ok=True)
        with (home / cls.lock_name).open("a+", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                print(
                    f"nra: waiting for the heavy NRA run held by PID {lock.read().strip() or '?'} "
                    "(one heavy run per host)",
                    file=sys.stderr,
                    flush=True,
                )
                fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            lock.truncate()
            lock.write(str(os.getpid()))
            lock.flush()
            cls._depth = 1
            try:
                yield
            finally:
                cls._depth = 0

    @classmethod
    def serialized[**Params, Result](
        cls, run: Callable[Params, Result]
    ) -> Callable[Params, Result]:
        """`run`, holding the lock while it runs."""

        @wraps(run)
        def holding(*args: Params.args, **kwargs: Params.kwargs) -> Result:
            with cls.held():
                return run(*args, **kwargs)

        return holding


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
            [sys.executable, "-c", _SWEEP_IN_CHILD, str(_PACKAGE_PARENT), str(self.cache_home), str(active_cache_base)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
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
                if file_name.endswith((".lock", ".tmp")):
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


# The detached sweep imports the same package copy as its parent, so it is right under
# `nra --from CHECKOUT` too.
_PACKAGE_PARENT = Path(__file__).resolve().parents[1]
_SWEEP_IN_CHILD = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from nominal_refactor_advisor.cache_paths import AdvisorCacheRetention
AdvisorCacheRetention(Path(sys.argv[2])).sweep(Path(sys.argv[3]))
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
