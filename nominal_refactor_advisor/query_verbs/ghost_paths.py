"""`nra query ghost-paths`: cross-check static entry points, subcommands, and
instrumented fallback hooks against local hit telemetry to list paths unused
for at least `--unused-days N` days (or never hit).
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ghost_telemetry import GhostHitRecord, GhostTelemetryStore
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb
from nominal_refactor_advisor.query_verbs.superseded_entrypoints import (
    EntryPointCandidate,
    discover_entrypoint_candidates,
)

_SECONDS_PER_DAY = 86400.0
_DEFAULT_UNUSED_DAYS = 14.0


def _default_repo_name(root: Path) -> str:
    """Resolve the canonical repository directory name for `root`, handling worktrees."""
    resolved = root.resolve()
    for candidate in (resolved, *resolved.parents):
        git_entry = candidate / ".git"
        if git_entry.is_dir():
            return candidate.name
        if git_entry.is_file():
            line = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
            if line.startswith("gitdir:"):
                raw_gitdir = line[len("gitdir:") :].strip()
                gitdir = Path(raw_gitdir)
                if not gitdir.is_absolute():
                    gitdir = (candidate / gitdir).resolve()
                # Linked worktree: `<repo>/.git/worktrees/<wt>` -> `<repo>`
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    return gitdir.parent.parent.parent.name
                if gitdir.name == ".git":
                    return gitdir.parent.name
            return candidate.name
    return resolved.name


def _format_utc(ts: float) -> str:
    if ts <= 0.0:
        return "never"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@dataclass(frozen=True, slots=True)
class _GhostPathRow(ABC):
    """One audited entry point or fallback path; its subclass IS its telemetry status."""

    path_id: str
    kind: str
    location: str
    status_label: ClassVar[str]
    sort_rank: ClassVar[int]

    def included(self, *, include_hit: bool) -> bool:
        del include_hit
        return True

    def sort_key(self) -> tuple[int, float, str]:
        return (self.sort_rank, 0.0, self.path_id)

    def render_line(self) -> str:
        return (
            f"  [{self.status_label}] {self.path_id} ({self.kind}) "
            f"@ {self.location} — {self.age_text()}"
        )

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            fld.name: getattr(self, fld.name) for fld in fields(_GhostPathRow)
        }
        payload["status"] = self.status_label
        payload.update(self._telemetry_json())
        return payload

    @abstractmethod
    def age_text(self) -> str: ...

    @abstractmethod
    def _telemetry_json(self) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class _NeverHitGhostRow(_GhostPathRow):
    """Entry point or fallback with zero recorded telemetry hits."""

    status_label: ClassVar[str] = "NEVER_HIT"
    sort_rank: ClassVar[int] = 1

    def age_text(self) -> str:
        return "0 hits"

    def _telemetry_json(self) -> dict[str, object]:
        return {
            "hit_count": 0,
            "last_hit_ts": 0.0,
            "days_since_hit": None,
        }


@dataclass(frozen=True, slots=True)
class _ObservedGhostRow(_GhostPathRow):
    """Entry point or fallback with at least one recorded telemetry hit."""

    hit: GhostHitRecord
    days_since_hit: float

    def sort_key(self) -> tuple[int, float, str]:
        return (self.sort_rank, -self.days_since_hit, self.path_id)

    def age_text(self) -> str:
        return (
            f"{self.days_since_hit:.1f}d ago "
            f"({_format_utc(self.hit.last_hit_ts)}, hits={self.hit.hit_count})"
        )

    def _telemetry_json(self) -> dict[str, object]:
        return {
            "hit_count": self.hit.hit_count,
            "last_hit_ts": self.hit.last_hit_ts,
            "days_since_hit": round(self.days_since_hit, 3),
        }


_StaleGhostRow = declare_record('_StaleGhostRow', [('status_label', 'ClassVar[str]', 'STALE'), ('sort_rank', 'ClassVar[int]', 0)], _bases=(_ObservedGhostRow,), slots=True)


@dataclass(frozen=True, slots=True)
class _ActiveGhostRow(_ObservedGhostRow):
    """Observed path hit within the `--unused-days` window."""

    status_label: ClassVar[str] = "ACTIVE"
    sort_rank: ClassVar[int] = 2

    def included(self, *, include_hit: bool) -> bool:
        return include_hit


def _observed_row(
    *,
    path_id: str,
    kind: str,
    location: str,
    hit: GhostHitRecord,
    now: float,
    unused_days: float,
) -> _ObservedGhostRow:
    days = max(0.0, (now - hit.last_hit_ts) / _SECONDS_PER_DAY)
    row_cls: type[_ObservedGhostRow] = (
        _StaleGhostRow if days >= unused_days else _ActiveGhostRow
    )
    return row_cls(
        path_id=path_id,
        kind=kind,
        location=location,
        hit=hit,
        days_since_hit=days,
    )


class GhostPathsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "ghost-paths"
    help_text = (
        "List entry points, CLI subcommands, and instrumented fallback branches unused "
        "for >= --unused-days N days (or never hit) from local ghost-path telemetry"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument(
            "--unused-days",
            type=float,
            default=_DEFAULT_UNUSED_DAYS,
            help=f"Flag paths not hit in at least this many days (default {_DEFAULT_UNUSED_DAYS:g})",
        )
        parser.add_argument(
            "--repo",
            default="",
            help="Filter telemetry rows to one repo name (default: inferred from audited root)",
        )
        parser.add_argument(
            "--all-repos",
            action="store_true",
            help="Include telemetry rows from all repositories in the local telemetry DB",
        )
        parser.add_argument(
            "--db",
            default="",
            help="Override telemetry SQLite database path",
        )
        parser.add_argument(
            "--include-hit",
            action="store_true",
            help="Also display recently active paths alongside ghost/stale paths",
        )
        ResultLimit.add_argument(parser, default=80, what="Max ghost-path rows")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        unused_days = max(0.0, float(args.unused_days))
        explicit_repo = str(args.repo or "").strip()
        all_repos = bool(args.all_repos)
        repo_filter = "" if all_repos else (explicit_repo or _default_repo_name(index.root))
        repo_label = repo_filter or "all"
        db_override = str(args.db or "").strip()
        include_hit = bool(args.include_hit)
        limit: ResultLimit = args.limit
        now = time.time()

        store = (
            GhostTelemetryStore(Path(db_override))
            if db_override
            else GhostTelemetryStore.default()
        )
        db_records = store.records(repo=repo_filter)
        hits_by_id: dict[str, GhostHitRecord] = {}
        for rec in db_records:
            prev = hits_by_id.get(rec.path_id)
            if prev is None or rec.last_hit_ts >= prev.last_hit_ts:
                hits_by_id[rec.path_id] = rec

        oldest_ts = min((rec.first_hit_ts for rec in db_records), default=0.0)
        window_days = max(0.0, (now - oldest_ts) / _SECONDS_PER_DAY) if oldest_ts > 0.0 else 0.0

        static_candidates: tuple[EntryPointCandidate, ...] = discover_entrypoint_candidates(
            index, include_telemetry_hooks=True
        )
        rows: list[_GhostPathRow] = []
        seen_ids: set[str] = set()

        for cand in static_candidates:
            if subtrees and not matches_subtrees(cand.rel_path, subtrees):
                continue
            seen_ids.add(cand.entry_id)
            hit = hits_by_id.get(cand.entry_id)
            if hit is not None and hit.hit_count > 0:
                rows.append(
                    _observed_row(
                        path_id=cand.entry_id,
                        kind=cand.kind,
                        location=cand.location,
                        hit=hit,
                        now=now,
                        unused_days=unused_days,
                    )
                )
            else:
                rows.append(
                    _NeverHitGhostRow(
                        path_id=cand.entry_id,
                        kind=cand.kind,
                        location=cand.location,
                    )
                )

        if not subtrees:
            for path_id, rec in sorted(hits_by_id.items()):
                if path_id in seen_ids or rec.hit_count <= 0:
                    continue
                rows.append(
                    _observed_row(
                        path_id=path_id,
                        kind="telemetry-only",
                        location=rec.repo or "<telemetry>",
                        hit=rec,
                        now=now,
                        unused_days=unused_days,
                    )
                )

        counts = Counter(type(row) for row in rows)
        stale_count = counts[_StaleGhostRow]
        never_count = counts[_NeverHitGhostRow]
        active_count = counts[_ActiveGhostRow]

        visible = [row for row in rows if row.included(include_hit=include_hit)]
        visible.sort(key=lambda row: row.sort_key())
        shown = limit.take(visible)

        lines = [
            cls.heading(index, args),
            f"  telemetry db: {store.db_path} | repo: {repo_label} | recorded ids: {len(hits_by_id)} | "
            f"observation window: {window_days:.1f}d | threshold: >= {unused_days:g}d",
            f"  summary: stale={stale_count}, never_hit={never_count}, active={active_count} "
            f"(showing {len(shown)}/{len(visible)})",
        ]
        if window_days < unused_days and never_count > 0:
            lines.append(
                f"  note: telemetry window ({window_days:.1f}d) is shorter than --unused-days "
                f"({unused_days:g}d); NEVER_HIT rows need {unused_days - window_days:.1f}d more observation."
            )
        for row in shown:
            lines.append(row.render_line())

        payload: dict[str, object] = {
            "root": str(index.root),
            "repo": repo_label,
            "db_path": str(store.db_path),
            "unused_days": unused_days,
            "observation_window_days": round(window_days, 3),
            "recorded_id_count": len(hits_by_id),
            "stale_count": stale_count,
            "never_hit_count": never_count,
            "active_count": active_count,
            "rows": [row.to_json() for row in shown],
        }
        return QueryResult.from_lines(lines, payload)
