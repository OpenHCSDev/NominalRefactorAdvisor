"""CLI argv-builder audit verb (`nra query argv-builders`)."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_verbs.base import _OptionalTargetQueryVerb


_ArgvBuilderHit = declare_record('_ArgvBuilderHit', [('file', 'str'), ('lineno', 'int'), ('enclosing_scope', 'str'), ('builder_kind', 'str'), ('flags', 'tuple[str, ...]'), ('refs', 'tuple[str, ...]'), ('preview', 'str'), ('matched_reasons', 'tuple[str, ...]')], _bases=(QueryReportRow,))


class ArgvBuildersQueryVerb(_OptionalTargetQueryVerb):
    verb_name = "argv-builders"
    help_text = (
        "Find hand-built CLI argv lists/tuples and shell/f-string commands "
        "restating flags, scripts, or action subcommands"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help=(
                "Optional CLI action family/class (e.g. LiveVmAction), script path, "
                "or subcommand substring; omit to list all builders in repo/subtree"
            ),
        )
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict results to relative file/directory prefix (repeatable)")
        parser.add_argument(
            "--flag",
            dest="flags",
            action="append",
            default=[],
            metavar="FLAG",
            help="Only include builders containing this CLI flag (repeatable; e.g. --direction)",
        )
        parser.add_argument(
            "--min-flags",
            type=int,
            default=0,
            help="Minimum distinct --flags required on a builder site (default: 0)",
        )
        ResultLimit.add_argument(parser, default=40, what="Max builder sites")

    @staticmethod
    def _normalize_flag(raw: str) -> str:
        cleaned = raw.strip()
        if not cleaned:
            return ""
        if cleaned.startswith("-"):
            return cleaned
        return f"--{cleaned}"

    @staticmethod
    def _collect_family_contract(
        index: RepositoryQueryIndex,
        family_cls: QueryClassRecord,
    ) -> tuple[str, str, str, dict[str, str], dict[str, str], dict[str, str], set[str]]:
        owner_rel = index.relpath(index.module_source_path(family_cls.owner_module))
        owner_name = Path(owner_rel).name
        owner_module = family_cls.owner_module
        member_names = index.family_member_names(family_cls)
        member_fqn_to_wire: dict[str, str] = {}
        member_short_to_wire: dict[str, str] = {}
        short_counts: Counter[str] = Counter()
        for wire, fqn in member_names.items():
            member_fqn_to_wire[fqn] = wire
            short = fqn.rsplit(".", 1)[-1]
            short_counts[short] += 1
            member_short_to_wire[short] = wire
        unique_short_to_wire = {
            short: wire
            for short, wire in member_short_to_wire.items()
            if short_counts[short] == 1
        }
        family_flags: set[str] = set()
        family_classes = [family_cls, *index.all_subclasses(family_cls.fqn)]
        for cls_rec in family_classes:
            for dc_field in cls_rec.dataclass_fields:
                fname = dc_field[0]
                if not fname or fname.startswith("_"):
                    continue
                family_flags.add(f"--{fname.replace('_', '-')}")
                family_flags.add(f"--{fname}")
        return (
            owner_rel,
            owner_name,
            owner_module,
            member_names,
            member_fqn_to_wire,
            unique_short_to_wire,
            family_flags,
        )

    @staticmethod
    def _preview_allows_python_subcommand(preview: str) -> bool:
        head = preview.split(None, 1)[0] if preview else ""
        if not head or head.startswith("{"):
            return True
        head_base = head.rsplit("/", 1)[-1]
        return head_base in ("python", "python3", "uv", "cd", "sh", "bash", "env")

    @classmethod
    def _match_family_site(
        cls,
        *,
        mod_rel: str,
        flags: tuple[str, ...],
        refs: tuple[str, ...],
        preview: str,
        owner_rel: str,
        owner_name: str,
        owner_module: str,
        member_names: dict[str, str],
        member_fqn_to_wire: dict[str, str],
        member_short_to_wire: dict[str, str],
        family_flags: set[str],
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        matched_scripts: list[str] = []
        matched_members: list[str] = []
        for ref in refs:
            if ref.startswith("@member:"):
                raw_ref = ref[len("@member:") :]
                wire = member_fqn_to_wire.get(raw_ref)
                if wire is None:
                    wire = member_short_to_wire.get(raw_ref.rsplit(".", 1)[-1])
                if wire is not None:
                    matched_members.append(f"{wire} (@member)")
                continue
            if ref == owner_rel or ref.endswith(f"/{owner_name}"):
                matched_scripts.append(ref)
            elif ref == owner_name or ref == f"-m {owner_module}":
                matched_scripts.append(ref)
        allow_word_match = bool(matched_scripts) or cls._preview_allows_python_subcommand(
            preview
        )
        if not matched_members and allow_word_match:
            for wire in sorted(member_names):
                if len(wire) < 3:
                    continue
                if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(wire)}(?![A-Za-z0-9_-])", preview):
                    matched_members.append(wire)
        matched_flags = sorted(set(flags) & family_flags)
        if matched_scripts:
            reasons.append(f"script={','.join(dict.fromkeys(matched_scripts))}")
        if matched_members:
            reasons.append(f"member={','.join(dict.fromkeys(matched_members))}")
        if matched_flags:
            reasons.append(f"flags={','.join(matched_flags)}")
        if matched_scripts or matched_members:
            return tuple(reasons)
        if len(matched_flags) >= 2:
            return tuple(reasons)
        if matched_flags and mod_rel == owner_rel:
            return tuple(reasons)
        return ()

    @staticmethod
    def _matches_substring_target(
        *,
        needle: str,
        mod_rel: str,
        flags: tuple[str, ...],
        refs: tuple[str, ...],
        preview: str,
    ) -> bool:
        if needle in preview.lower() or needle in mod_rel.lower():
            return True
        if any(needle in ref.lower() for ref in refs):
            return True
        return any(needle in flag.lower() for flag in flags)

    @staticmethod
    def _cluster_key(hit: _ArgvBuilderHit) -> str:
        for ref in hit.refs:
            if not ref.startswith("@member:"):
                return ref
        if len(hit.flags) >= 2:
            return " ".join(hit.flags[:4])
        return ""

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        target, _root_path = cls._split_target_and_root(args)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        req_flags = tuple(
            norm
            for raw in args.flags
            if (norm := cls._normalize_flag(str(raw)))
        )
        req_flag_set = frozenset(req_flags)
        min_flags = max(0, int(args.min_flags))

        family_cls: QueryClassRecord | None = None
        if target:
            cls_matches = index.find_classes(target)
            if subtrees and len(cls_matches) > 1:
                scoped_cls = tuple(
                    item
                    for item in cls_matches
                    if matches_subtrees(
                        index.relpath(index.module_source_path(item.owner_module)),
                        subtrees,
                    )
                )
                if scoped_cls:
                    cls_matches = scoped_cls
            if len(cls_matches) > 1:
                return QueryResult.ambiguous_classes(index, target, cls_matches)
            if len(cls_matches) == 1:
                family_cls = cls_matches[0]

        family_contract = (
            cls._collect_family_contract(index, family_cls)
            if family_cls is not None
            else None
        )
        needle = target.lower()

        hits: list[_ArgvBuilderHit] = []
        for mod in index.modules:
            mod_rel = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(mod_rel, subtrees):
                continue
            for lineno, scope, kind, flags, refs, preview in mod.argv_builders:
                if len(flags) < min_flags:
                    continue
                if req_flag_set and not req_flag_set.issubset(flags):
                    continue
                matched_reasons: tuple[str, ...] = ()
                if family_contract is not None:
                    (
                        owner_rel,
                        owner_name,
                        owner_module,
                        member_names,
                        member_fqn_to_wire,
                        member_short_to_wire,
                        family_flags,
                    ) = family_contract
                    matched_reasons = cls._match_family_site(
                        mod_rel=mod_rel,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                        owner_rel=owner_rel,
                        owner_name=owner_name,
                        owner_module=owner_module,
                        member_names=member_names,
                        member_fqn_to_wire=member_fqn_to_wire,
                        member_short_to_wire=member_short_to_wire,
                        family_flags=family_flags,
                    )
                    if not matched_reasons:
                        continue
                elif needle:
                    if not cls._matches_substring_target(
                        needle=needle,
                        mod_rel=mod_rel,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                    ):
                        continue
                    matched_reasons = (f"match={target}",)
                hits.append(
                    _ArgvBuilderHit(
                        location=f"{mod_rel}:{lineno}",
                        file=mod_rel,
                        lineno=lineno,
                        enclosing_scope=scope,
                        builder_kind=kind,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                        matched_reasons=matched_reasons,
                    )
                )

        hits.sort(
            key=lambda item: (
                -len(item.matched_reasons),
                -len(item.flags),
                item.file,
                item.lineno,
            )
        )

        clusters_map: dict[str, list[_ArgvBuilderHit]] = defaultdict(list)
        for hit in hits:
            ckey = cls._cluster_key(hit)
            if ckey:
                clusters_map[ckey].append(hit)
        repeated_clusters = sorted(
            ((ckey, rows) for ckey, rows in clusters_map.items() if len(rows) >= 2),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        flag_note = f" flags={','.join(req_flags)}" if req_flags else ""
        if family_cls is not None and family_contract is not None:
            owner_rel = family_contract[0]
            member_count = len(family_contract[3])
            family_flag_count = len(family_contract[6])
            header = (
                f"ARGV BUILDERS for {family_cls.fqn} ({owner_rel}:{family_cls.start_line}) "
                f"— {len(hits)} sites{scope_note}{flag_note} "
                f"(family: {member_count} members, {family_flag_count // 2} dataclass fields)"
            )
        elif target:
            header = f"ARGV BUILDERS matching {target!r} — {len(hits)} sites{scope_note}{flag_note}"
        else:
            header = f"ARGV BUILDERS in {index.root} — {len(hits)} sites{scope_note}{flag_note}"

        lines = [header]
        limit = args.limit
        shown = limit.take(hits)
        for hit in shown:
            flag_text = ", ".join(hit.flags[:8])
            extra_flags = f" (+{len(hit.flags) - 8})" if len(hit.flags) > 8 else ""
            reason_tag = (
                f"  restates=[{'; '.join(hit.matched_reasons)}]"
                if hit.matched_reasons
                else ""
            )
            flags_part = f"  flags=[{flag_text}{extra_flags}]" if hit.flags else ""
            lines.append(
                f"  {hit.location}  in {hit.enclosing_scope}  "
                f"[{hit.builder_kind}]{reason_tag}{flags_part}"
            )
            lines.append(f"    :: {hit.preview}")
        lines.extend(limit.more(len(hits), "  "))
        if repeated_clusters:
            lines.append(f"  repeated command clusters ({len(repeated_clusters)}):")
            for ckey, rows in repeated_clusters[:12]:
                locs = ", ".join(r.location for r in rows[:4])
                extra_locs = f", +{len(rows) - 4}" if len(rows) > 4 else ""
                lines.append(f"    {ckey} ({len(rows)} sites): {locs}{extra_locs}")

        payload: dict[str, object] = {
            "target": family_cls.fqn if family_cls is not None else target,
            "in_subtrees": list(subtrees),
            "required_flags": list(req_flags),
            "min_flags": min_flags,
            "count": len(hits),
            "sites": [hit.to_payload() for hit in hits],
            "repeated_clusters": [
                {
                    "key": ckey,
                    "count": len(rows),
                    "sites": [r.location for r in rows],
                }
                for ckey, rows in repeated_clusters
            ],
        }
        return QueryResult.from_lines(lines, payload)
