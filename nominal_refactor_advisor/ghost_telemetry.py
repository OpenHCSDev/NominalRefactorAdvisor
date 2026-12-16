"""Lightweight local ghost-path hit telemetry for `nra`, `agent-comms`, and `toad`.

Records `(path_id, repo, first_hit_ts, last_hit_ts, hit_count)` in a WAL-mode SQLite
database under `RuntimeLayout.default().ghost_telemetry / "hits.sqlite3"` using only
the Python standard library so any CLI entrypoint or fallback branch can call
`record_ghost_hit(path_id, repo=...)` with sub-millisecond overhead.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.runtime_layout import RuntimeLayout

_DEFAULT_DB_FILENAME = "hits.sqlite3"
_BUSY_TIMEOUT_MS = 50
_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ghost_hits (
    path_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    first_hit_ts REAL NOT NULL,
    last_hit_ts REAL NOT NULL,
    hit_count INTEGER NOT NULL,
    PRIMARY KEY (path_id, repo)
) WITHOUT ROWID;
"""
_UPSERT_SQL = """
INSERT INTO ghost_hits (path_id, repo, first_hit_ts, last_hit_ts, hit_count)
VALUES (?, ?, ?, ?, 1)
ON CONFLICT(path_id, repo) DO UPDATE SET
    first_hit_ts = MIN(ghost_hits.first_hit_ts, excluded.first_hit_ts),
    last_hit_ts = MAX(ghost_hits.last_hit_ts, excluded.last_hit_ts),
    hit_count = ghost_hits.hit_count + 1;
"""


@dataclass(frozen=True, slots=True)
class GhostHitRecord:
    """Persisted hit summary for one `(path_id, repo)` entry point or fallback branch."""

    path_id: str
    repo: str
    first_hit_ts: float
    last_hit_ts: float
    hit_count: int


@dataclass(frozen=True, slots=True)
class GhostTelemetryStore:
    """Durable WAL SQLite hit store under NRA's host data directory."""

    db_path: Path
    db_filename: ClassVar[str] = _DEFAULT_DB_FILENAME

    @classmethod
    def default(cls) -> GhostTelemetryStore:
        layout = RuntimeLayout.default()
        return cls(layout.ghost_telemetry / cls.db_filename)

    def _connect(self, *, create: bool) -> sqlite3.Connection | None:
        if create:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        elif not self.db_path.is_file():
            return None
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
        )
        conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        if create:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(_SCHEMA_SQL)
        return conn

    def record(
        self,
        path_id: str,
        *,
        repo: str = "",
        timestamp: float | None = None,
    ) -> None:
        """Record one live hit for `(path_id, repo)` atomically."""
        if not path_id:
            return
        now = time.time() if timestamp is None else float(timestamp)
        conn = self._connect(create=True)
        if conn is None:
            return
        try:
            conn.execute(_UPSERT_SQL, (path_id, repo, now, now))
        finally:
            conn.close()

    def records(self, *, repo: str = "") -> tuple[GhostHitRecord, ...]:
        """Return all persisted hit records, optionally filtered by `repo`."""
        conn = self._connect(create=False)
        if conn is None:
            return ()
        try:
            if repo:
                rows = conn.execute(
                    "SELECT path_id, repo, first_hit_ts, last_hit_ts, hit_count "
                    "FROM ghost_hits WHERE repo = ? ORDER BY last_hit_ts ASC, path_id ASC",
                    (repo,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT path_id, repo, first_hit_ts, last_hit_ts, hit_count "
                    "FROM ghost_hits ORDER BY last_hit_ts ASC, path_id ASC",
                ).fetchall()
        except sqlite3.OperationalError:
            return ()
        finally:
            conn.close()
        return tuple(
            GhostHitRecord(
                path_id=str(row[0]),
                repo=str(row[1]),
                first_hit_ts=float(row[2]),
                last_hit_ts=float(row[3]),
                hit_count=int(row[4]),
            )
            for row in rows
        )


def record_ghost_hit(
    path_id: str,
    *,
    repo: str = "",
    db_path: Path | None = None,
) -> None:
    """One-line telemetry hook for CLI entry points and fallback branches."""
    store = GhostTelemetryStore(db_path) if db_path else GhostTelemetryStore.default()
    try:
        store.record(path_id, repo=repo)
    except (OSError, sqlite3.Error):
        # Never block or fail a live CLI command if a sandbox/read-only home blocks writes.
        return
