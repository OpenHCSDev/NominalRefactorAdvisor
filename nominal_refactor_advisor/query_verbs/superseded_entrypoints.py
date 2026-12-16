"""`nra query superseded-entrypoints`: detect sibling CLI entry points/subcommands
whose downstream static call subgraphs heavily overlap and whose older sibling's
recent git history consists only of mechanical codemod/rename sweeps.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import (
    IndexRepoMap,
    MergedSiblingsQueryVerbMixin,
    SubtreeScopedQueryVerb,
)
from nominal_refactor_advisor.query_verbs.reachers import _EntryPointKind
from nominal_refactor_advisor.query_verbs.sinks import _InterproceduralCallResolver

_COMMAND_KEY_ATTRS: tuple[str, ...] = (
    "verb_name",
    "command_name",
    "command_id",
    "subcommand",
    "cli_name",
    "tool_name",
    "action_name",
)
_ALLOWED_REGISTRY_KEYS: frozenset[str] = frozenset(
    (*_COMMAND_KEY_ATTRS, "name", "method_name")
)
_COMMAND_HOOK_METHODS: tuple[str, ...] = (
    "execute",
    "execute_one",
    "execute_for_siblings",
    "execute_on_snapshot",
    "build_operation",
    "build_operations",
    "run",
    "handle",
    "dispatch",
    "invoke",
    "apply",
    "called",
    "posted",
)
_COMMAND_SURFACE_METHODS: frozenset[str] = frozenset(
    {
        "add_parser",
        "add_arguments",
        "from_arguments",
        "invocation",
        "context_bindings",
        "descriptor",
        "configure_parser",
    }
)
_SETUP_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "configure_parser",
        "configure_example_parser",
        "add_arguments",
        "add_parser",
        "build_mcp_argv",
        "descriptor",
        "schema",
    }
)
_QUOTED_STR_RE = re.compile(r"""['"]([^'"]+)['"]""")
_ASSIGN_STR_RE = re.compile(r"""=\s*['"]([^'"]+)['"]""")
_MECHANICAL_SWEEP_RE = re.compile(
    r"\b(?:codemod|rename|relocate|move|reformat|ruff|lint|mypy|format|"
    r"hoist|extract|import|cleanup|sweep|chore|sync|pin|auto-?fix)\b",
    re.IGNORECASE,
)
_MECHANICAL_FILE_COUNT_THRESHOLD = 10
_UBIQUITY_RATIO_CAP = 0.25
_DEFAULT_MIN_OVERLAP = 0.50
_DEFAULT_MIN_SHARED = 2
_DEFAULT_MAX_DEPTH = 4
_DEFAULT_GIT_COMMITS = 15


@dataclass(frozen=True, slots=True)
class EntryPointCandidate:
    """One statically discovered process entry point, CLI subcommand, or telemetry hook."""

    entry_id: str
    group_id: str
    label: str
    scopes: tuple[str, ...]
    location: str
    rel_path: str
    kind: str


@dataclass(frozen=True, slots=True)
class _FileGitTouchProfile:
    """Recent git touch classification for one file: real feature work vs mechanical sweeps."""

    rel_path: str
    total_commits: int
    feature_commits: int
    mechanical_commits: int
    last_feature_ts: int
    last_commit_ts: int
    first_commit_ts: int
    last_feature_subject: str

    @property
    def only_mechanical_recently(self) -> bool:
        return self.total_commits > 0 and self.feature_commits == 0

    @property
    def activity_ts(self) -> int:
        return self.last_feature_ts or self.first_commit_ts or self.last_commit_ts


@dataclass(frozen=True, slots=True)
class _SupersededPair:
    """Two sibling entry points converging on the same downstream core call subgraph."""

    group_id: str
    older: EntryPointCandidate
    newer: EntryPointCandidate
    older_git: _FileGitTouchProfile
    newer_git: _FileGitTouchProfile
    overlap_containment: float
    jaccard: float
    shared_callees: tuple[str, ...]
    older_size: int
    newer_size: int
    superseded_signal: bool
    cross_repo: bool = False


def _mro_records(
    index: RepositoryQueryIndex,
    class_fqn: str,
) -> tuple[QueryClassRecord, ...]:
    return tuple(
        rec
        for fqn in index.c3_mro(class_fqn)
        if (rec := index.classes_by_fqn.get(fqn)) is not None
    )


def _extract_attr_literal(cls_rec: QueryClassRecord, attr_names: Sequence[str]) -> str:
    for attr in attr_names:
        member = cls_rec.member_named(attr)
        if member is None:
            continue
        match = _ASSIGN_STR_RE.search(member[3])
        if match:
            return match.group(1)
    return ""


def _extract_mro_attr_literal(
    mro_recs: Sequence[QueryClassRecord],
    attr_names: Sequence[str],
) -> str:
    for rec in mro_recs:
        val = _extract_attr_literal(rec, attr_names)
        if val:
            return val
    return ""


def _extract_mro_command_prefix(mro_recs: Sequence[QueryClassRecord]) -> str:
    for rec in mro_recs:
        member = rec.member_named("command_prefix")
        if member is None:
            continue
        tokens = _QUOTED_STR_RE.findall(member[3])
        if tokens:
            return ":".join(tokens)
    return ""


def _concrete_hook_scopes(cls_rec: QueryClassRecord) -> tuple[str, ...]:
    """Concrete execution methods declared directly on `cls_rec` (excluding parser setup & dunders)."""
    preferred: list[str] = []
    fallback: list[str] = []
    for member in cls_rec.members:
        name, _kind, _line, _sig, is_abstract, has_body = member[:6]
        if is_abstract or not has_body:
            continue
        if name.startswith("__") and name.endswith("__"):
            continue
        if name in _SETUP_METHOD_NAMES:
            continue
        fqn = f"{cls_rec.fqn}.{name}"
        if name in _COMMAND_HOOK_METHODS:
            preferred.append(fqn)
        else:
            fallback.append(fqn)
    return tuple(preferred or fallback)


def _concrete_hook_scopes_for_member(
    index: RepositoryQueryIndex,
    sub_rec: QueryClassRecord,
    root_fqn: str,
) -> tuple[str, ...]:
    """Resolve concrete execution hook scopes on `sub_rec` or its nearest base below `root_fqn`."""
    direct = _concrete_hook_scopes(sub_rec)
    if direct:
        return direct
    for ancestor_fqn in index.c3_mro(sub_rec.fqn)[1:]:
        if ancestor_fqn == root_fqn:
            break
        ancestor = index.classes_by_fqn.get(ancestor_fqn)
        if ancestor is None:
            continue
        inherited = _concrete_hook_scopes(ancestor)
        if inherited:
            return inherited
    return ()


def _command_family_key_attrs(mro_recs: Sequence[QueryClassRecord]) -> tuple[str, ...]:
    """Return explicit command key attribute names declared across `mro_recs`, if any."""
    member_names = {member[0] for rec in mro_recs for member in rec.members}
    if not any(hook in member_names for hook in _COMMAND_HOOK_METHODS):
        return ()
    reg_key = _extract_mro_attr_literal(mro_recs, ("__registry_key__",))
    if reg_key in _ALLOWED_REGISTRY_KEYS and reg_key in member_names:
        return (reg_key, *_COMMAND_KEY_ATTRS)
    matched = tuple(key for key in _COMMAND_KEY_ATTRS if key in member_names)
    return matched


def _is_declared_command_family(
    index: RepositoryQueryIndex,
    base_rec: QueryClassRecord,
    mro_recs: Sequence[QueryClassRecord],
) -> bool:
    """True when a `DeclaredFamily` root exposes both a CLI/tool surface and an execution hook."""
    if not base_rec.is_nominal_family:
        return False
    member_names = {member[0] for rec in mro_recs for member in rec.members}
    if not any(hook in member_names for hook in _COMMAND_HOOK_METHODS):
        return False
    if not any(surface in member_names for surface in _COMMAND_SURFACE_METHODS):
        return False
    return bool(index.family_member_names(base_rec))


def _make_candidate(
    *,
    entry_id: str,
    group_id: str,
    label: str,
    scopes: tuple[str, ...],
    location: str,
    kind: str,
) -> EntryPointCandidate:
    return EntryPointCandidate(
        entry_id=entry_id,
        group_id=group_id,
        label=label,
        scopes=scopes,
        location=location,
        rel_path=location.partition(":")[0],
        kind=kind,
    )


def discover_entrypoint_candidates(
    index: RepositoryQueryIndex,
    *,
    include_telemetry_hooks: bool = False,
) -> tuple[EntryPointCandidate, ...]:
    """Discover process entry points, nominal command-family subcommands, and optional telemetry hooks."""
    candidates: list[EntryPointCandidate] = []
    seen_ids: set[str] = set()

    # 1. Process entry points (`pyproject.toml` scripts, `__main__.py`, `__main__` guards)
    for kind_cls in _EntryPointKind.__registry__.values():
        for ep in kind_cls.found(index):
            entry_id = f"{kind_cls.label}:{ep.scope}"
            if entry_id in seen_ids:
                continue
            seen_ids.add(entry_id)
            candidates.append(
                _make_candidate(
                    entry_id=entry_id,
                    group_id=f"entrypoint:{kind_cls.label}",
                    label=f"{ep.scope} ({ep.how})",
                    scopes=(ep.scope,),
                    location=ep.location,
                    kind=kind_cls.label,
                )
            )

    # 2. Nominal command-family concrete subclasses (QueryVerb, CodemodCliVerb, _FastSubcommand,
    #    _McpToolHandler, DeclaredFamily CliCommand / ToolRequest, etc.), root-most first.
    accepted_family_roots: set[str] = set()
    ordered_classes = sorted(
        index.classes_by_fqn.items(),
        key=lambda item: (len(index.c3_mro(item[0])), item[0]),
    )
    for base_fqn, base_rec in ordered_classes:
        mro_fqns = index.c3_mro(base_fqn)
        if any(ancestor in accepted_family_roots for ancestor in mro_fqns[1:]):
            continue
        mro_recs = _mro_records(index, base_fqn)
        key_attrs = _command_family_key_attrs(mro_recs)
        is_declared = False if key_attrs else _is_declared_command_family(index, base_rec, mro_recs)
        if not key_attrs and not is_declared:
            continue

        prefix = _extract_mro_command_prefix(mro_recs) or base_rec.short_name
        family_members: list[tuple[str, QueryClassRecord]] = []
        if is_declared:
            for wire_name, member_fqn in sorted(index.family_member_names(base_rec).items()):
                sub = index.classes_by_fqn.get(member_fqn)
                if sub is None:
                    continue
                if sub.is_abstract or sub.fqn == base_fqn:
                    continue
                family_members.append((wire_name, sub))
        else:
            for sub in sorted(index.all_subclasses(base_fqn), key=lambda rec: rec.fqn):
                if sub.is_abstract:
                    continue
                key_val = _extract_mro_attr_literal(_mro_records(index, sub.fqn), key_attrs)
                if key_val:
                    family_members.append((key_val, sub))

        if not family_members:
            continue
        accepted_family_roots.add(base_fqn)
        for key_val, sub in family_members:
            scopes = _concrete_hook_scopes_for_member(index, sub, base_fqn)
            if not scopes:
                continue
            src_path = index.module_source_path(sub.owner_module)
            rel_path = index.relpath(src_path) if src_path else sub.owner_module
            entry_id = f"{prefix}:{key_val}"
            if entry_id in seen_ids:
                continue
            seen_ids.add(entry_id)
            candidates.append(
                _make_candidate(
                    entry_id=entry_id,
                    group_id=f"family:{base_rec.short_name}",
                    label=f"{base_rec.short_name}/{key_val} ({sub.short_name})",
                    scopes=scopes,
                    location=f"{rel_path}:{sub.start_line}",
                    kind="command-family",
                )
            )

    # 3. Explicit `record_ghost_hit("...")` telemetry hook sites (for `ghost-paths`)
    if include_telemetry_hooks:
        for src_path, sites in sorted(index.call_sites_by_path.items()):
            rel_path = index.relpath(src_path)
            for callee_leaf, _dotted, lineno, scope, _depth, expr in sites:
                if callee_leaf != "record_ghost_hit":
                    continue
                match = _QUOTED_STR_RE.search(expr)
                if not match:
                    continue
                hook_id = match.group(1)
                if hook_id in seen_ids:
                    continue
                seen_ids.add(hook_id)
                candidates.append(
                    _make_candidate(
                        entry_id=hook_id,
                        group_id="telemetry-hook",
                        label=f"hook:{hook_id} ({scope})",
                        scopes=(scope,),
                        location=f"{rel_path}:{lineno}",
                        kind="telemetry-hook",
                    )
                )

    return tuple(candidates)


def _downstream_callees(
    resolver: _InterproceduralCallResolver,
    start_scopes: Sequence[str],
    *,
    max_depth: int,
) -> frozenset[str]:
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque((scope, 0) for scope in start_scopes)
    seen_starts = set(start_scopes)
    while queue:
        cur_scope, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for src_path, site in resolver.calls_by_scope.get(cur_scope, ()):
            for target in resolver.resolve_callees(cur_scope, src_path, site):
                if target in seen_starts or target in visited:
                    continue
                visited.add(target)
                queue.append((target, depth + 1))
    return frozenset(visited)


def _git_touch_profile(
    repo_map: IndexRepoMap,
    location: str,
    *,
    max_commits: int,
    cache: dict[str, _FileGitTouchProfile],
) -> _FileGitTouchProfile:
    rel_path = location.partition(":")[0]
    cached = cache.get(rel_path)
    if cached is not None:
        return cached

    empty = _FileGitTouchProfile(
        rel_path=rel_path,
        total_commits=0,
        feature_commits=0,
        mechanical_commits=0,
        last_feature_ts=0,
        last_commit_ts=0,
        first_commit_ts=0,
        last_feature_subject="",
    )
    resolved_git = repo_map.git_root_and_relpath(location) if rel_path else None
    if resolved_git is None:
        cache[rel_path] = empty
        return empty
    git_root, git_rel_path = resolved_git

    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(git_root),
                "log",
                "--follow",
                f"-n{max_commits}",
                "--format=__COMMIT__%x1f%H%x1f%ct%x1f%s",
                "--shortstat",
                "--",
                git_rel_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        cache[rel_path] = empty
        return empty

    if proc.returncode != 0 or not proc.stdout.strip():
        cache[rel_path] = empty
        return empty

    commits: list[tuple[int, str, int]] = []
    cur_ts = 0
    cur_subj = ""
    cur_files = 1
    in_commit = False

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("__COMMIT__\x1f"):
            if in_commit:
                commits.append((cur_ts, cur_subj, cur_files))
            parts = line.split("\x1f", 3)
            cur_ts = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
            cur_subj = parts[3] if len(parts) > 3 else ""
            cur_files = 1
            in_commit = True
        elif in_commit:
            if "file" in line and "changed" in line:
                first_tok = line.split(" ", 1)[0]
                if first_tok.isdigit():
                    cur_files = int(first_tok)
    if in_commit:
        commits.append((cur_ts, cur_subj, cur_files))

    feature_count = 0
    mech_count = 0
    last_feature_ts = 0
    last_feature_subj = ""
    for ts, subj, files_changed in commits:
        is_mechanical = files_changed >= _MECHANICAL_FILE_COUNT_THRESHOLD or bool(
            _MECHANICAL_SWEEP_RE.search(subj)
        )
        if is_mechanical:
            mech_count += 1
        else:
            feature_count += 1
            if ts > last_feature_ts:
                last_feature_ts = ts
                last_feature_subj = subj

    last_commit_ts = commits[0][0] if commits else 0
    first_commit_ts = commits[-1][0] if commits else 0
    profile = _FileGitTouchProfile(
        rel_path=rel_path,
        total_commits=len(commits),
        feature_commits=feature_count,
        mechanical_commits=mech_count,
        last_feature_ts=last_feature_ts,
        last_commit_ts=last_commit_ts,
        first_commit_ts=first_commit_ts,
        last_feature_subject=last_feature_subj,
    )
    cache[rel_path] = profile
    return profile


def _format_ts(ts: int) -> str:
    if ts <= 0:
        return "unknown"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


class SupersededEntrypointsQueryVerb(MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb):
    verb_name = "superseded-entrypoints"
    help_text = (
        "Flag sibling CLI subcommands or entry points (single-repo or --with cross-repo) "
        "whose downstream static call subgraphs heavily overlap, ranked by git feature vs "
        "mechanical-sweep history"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument(
            "--min-overlap",
            type=float,
            default=_DEFAULT_MIN_OVERLAP,
            help=f"Minimum downstream callee containment/Jaccard overlap (default {_DEFAULT_MIN_OVERLAP})",
        )
        parser.add_argument(
            "--min-shared",
            type=int,
            default=_DEFAULT_MIN_SHARED,
            help=f"Minimum shared non-ubiquitous downstream callees (default {_DEFAULT_MIN_SHARED})",
        )
        parser.add_argument(
            "--max-depth",
            type=int,
            default=_DEFAULT_MAX_DEPTH,
            help=f"Forward call-graph BFS depth (default {_DEFAULT_MAX_DEPTH})",
        )
        parser.add_argument(
            "--git-commits",
            type=int,
            default=_DEFAULT_GIT_COMMITS,
            help=f"Recent git commits inspected per entry-point file (default {_DEFAULT_GIT_COMMITS})",
        )
        parser.add_argument(
            "--cross-repo-only",
            action="store_true",
            help="When --with sibling repos are provided, report only entry-point pairs spanning different repos",
        )
        ResultLimit.add_argument(parser, default=40, what="Max superseded entry-point pairs")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        min_overlap = float(args.min_overlap)
        min_shared = int(args.min_shared)
        max_depth = int(args.max_depth)
        git_commits = int(args.git_commits)
        cross_repo_only = bool(args.cross_repo_only)
        limit: ResultLimit = args.limit
        repo_map = IndexRepoMap.from_index(index)

        all_candidates = discover_entrypoint_candidates(index)
        by_group: dict[str, list[EntryPointCandidate]] = defaultdict(list)
        for cand in all_candidates:
            by_group[cand.group_id].append(cand)

        resolver = _InterproceduralCallResolver(index)
        git_cache: dict[str, _FileGitTouchProfile] = {}
        pairs: list[_SupersededPair] = []

        for group_id, group_cands in sorted(by_group.items()):
            if len(group_cands) < 2:
                continue
            raw_subgraphs: dict[str, frozenset[str]] = {
                cand.entry_id: _downstream_callees(resolver, cand.scopes, max_depth=max_depth)
                for cand in group_cands
            }
            # Filter out ubiquitous boilerplate callees hit by > 25% of siblings in the group
            callee_freq: dict[str, int] = defaultdict(int)
            for callees in raw_subgraphs.values():
                for callee in callees:
                    callee_freq[callee] += 1
            max_allowed_freq = max(2, int(len(group_cands) * _UBIQUITY_RATIO_CAP))
            filtered: dict[str, frozenset[str]] = {
                eid: frozenset(c for c in callees if callee_freq[c] <= max_allowed_freq)
                for eid, callees in raw_subgraphs.items()
            }

            for i, left in enumerate(group_cands):
                left_set = filtered[left.entry_id]
                if len(left_set) < min_shared:
                    continue
                for right in group_cands[i + 1 :]:
                    if subtrees:
                        in_left = matches_subtrees(left.rel_path, subtrees)
                        in_right = matches_subtrees(right.rel_path, subtrees)
                        if not in_left and not in_right:
                            continue
                    if left.scopes == right.scopes:
                        continue
                    is_cross_repo = repo_map.spans_multiple_repos((left.location, right.location))
                    if cross_repo_only and not is_cross_repo:
                        continue
                    right_set = filtered[right.entry_id]
                    if len(right_set) < min_shared:
                        continue
                    shared = left_set & right_set
                    if len(shared) < min_shared:
                        continue
                    containment = len(shared) / min(len(left_set), len(right_set))
                    jaccard = len(shared) / len(left_set | right_set)
                    if max(containment, jaccard) < min_overlap:
                        continue

                    left_git = _git_touch_profile(
                        repo_map, left.location, max_commits=git_commits, cache=git_cache
                    )
                    right_git = _git_touch_profile(
                        repo_map, right.location, max_commits=git_commits, cache=git_cache
                    )
                    if left_git.activity_ts <= right_git.activity_ts:
                        older, newer = left, right
                        older_git, newer_git = left_git, right_git
                        older_size, newer_size = len(left_set), len(right_set)
                    else:
                        older, newer = right, left
                        older_git, newer_git = right_git, left_git
                        older_size, newer_size = len(right_set), len(left_set)

                    mech_superseded = (
                        older_git.only_mechanical_recently and newer_git.feature_commits > 0
                    )
                    signal = mech_superseded or (
                        newer_git.feature_commits > 0
                        and older_git.activity_ts < newer_git.activity_ts
                    )
                    pairs.append(
                        _SupersededPair(
                            group_id=group_id,
                            older=older,
                            newer=newer,
                            older_git=older_git,
                            newer_git=newer_git,
                            overlap_containment=containment,
                            jaccard=jaccard,
                            shared_callees=tuple(sorted(shared)),
                            older_size=older_size,
                            newer_size=newer_size,
                            superseded_signal=signal,
                            cross_repo=is_cross_repo,
                        )
                    )

        pairs.sort(
            key=lambda p: (
                not p.cross_repo,
                not p.superseded_signal,
                not p.older_git.only_mechanical_recently,
                -p.overlap_containment,
                -len(p.shared_callees),
                p.older.entry_id,
            )
        )
        shown = limit.take(pairs)

        lines = [
            cls.heading(index, args),
            f"  entry points discovered: {len(all_candidates)} across {len(by_group)} group(s) | "
            f"overlapping pairs: {len(pairs)} (showing {len(shown)}; min_overlap={min_overlap:.2f}, min_shared={min_shared})",
        ]
        if not shown:
            lines.append("  No overlapping sibling entry points found at current thresholds.")
        for pair in shown:
            is_mech_superseded = (
                pair.older_git.only_mechanical_recently
                and pair.newer_git.feature_commits > 0
            )
            tag = (
                "SUPERSEDED (mechanical-only touches)"
                if is_mech_superseded
                else "OVERLAP (older feature history)"
                if pair.superseded_signal
                else "OVERLAP"
            )
            cross_prefix = "[CROSS-REPO] " if pair.cross_repo else ""
            shared_preview = ", ".join(
                ".".join(c.rsplit(".", 2)[-2:]) for c in pair.shared_callees[:5]
            )
            lines.append(
                f"  {cross_prefix}[{tag}] {pair.older.entry_id} -> {pair.newer.entry_id} "
                f"(containment={pair.overlap_containment:.0%}, jaccard={pair.jaccard:.0%}, "
                f"shared={len(pair.shared_callees)}/{pair.older_size}v{pair.newer_size})"
            )
            lines.append(
                f"    older: {pair.older.location} | git: {pair.older_git.feature_commits} feature / "
                f"{pair.older_git.mechanical_commits} mechanical (last feature: {_format_ts(pair.older_git.last_feature_ts)})"
            )
            lines.append(
                f"    newer: {pair.newer.location} | git: {pair.newer_git.feature_commits} feature / "
                f"{pair.newer_git.mechanical_commits} mechanical (last feature: {_format_ts(pair.newer_git.last_feature_ts)})"
            )
            lines.append(f"    shared core callees: {shared_preview}")

        payload: dict[str, object] = {
            "root": str(index.root),
            "entrypoints_discovered": len(all_candidates),
            "pair_count": len(pairs),
            "cross_repo_only": cross_repo_only,
            "pairs": [
                {
                    "group": p.group_id,
                    "cross_repo": p.cross_repo,
                    "older_id": p.older.entry_id,
                    "older_location": p.older.location,
                    "newer_id": p.newer.entry_id,
                    "newer_location": p.newer.location,
                    "containment": round(p.overlap_containment, 4),
                    "jaccard": round(p.jaccard, 4),
                    "shared_callee_count": len(p.shared_callees),
                    "shared_callees": list(p.shared_callees),
                    "older_mechanical_only": p.older_git.only_mechanical_recently,
                    "older_feature_commits": p.older_git.feature_commits,
                    "older_mechanical_commits": p.older_git.mechanical_commits,
                    "older_last_feature_ts": p.older_git.last_feature_ts,
                    "newer_feature_commits": p.newer_git.feature_commits,
                    "newer_mechanical_commits": p.newer_git.mechanical_commits,
                    "newer_last_feature_ts": p.newer_git.last_feature_ts,
                    "superseded_signal": p.superseded_signal,
                }
                for p in shown
            ],
        }
        return QueryResult.from_lines(lines, payload)
