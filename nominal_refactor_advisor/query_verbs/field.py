"""Cross-repo attribute/field access lookup verb (`nra query field`)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence

from nominal_refactor_advisor.query_cross_repo import with_sibling_field_uses
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    AccessMode,
    ReadAccess,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_stale_references import SourceMemberReadCoverage, StaleReferences
from nominal_refactor_advisor.query_verbs.base import _BatchTargetQueryVerb


class FieldQueryVerb(_BatchTargetQueryVerb):
    verb_name = "field"
    help_text = "Every indexed declaration, write, and read of an attribute or field across the repo"
    target_help = "Attribute or field name"
    constructor_keyword_coverage = "unproved"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--receiver",
            default="",
            help="Filter accesses to receivers matching this class or family",
        )
        parser.add_argument(
            "--typed-only",
            action="store_true",
            help="Exclude untyped/name-only accesses (show statically typed receivers only)",
        )
        parser.add_argument(
            "--in-loop",
            action="store_true",
            help="Only show accesses inside for/async for/while/comprehension loops",
        )
        ResultLimit.add_argument(parser, default=30, what="Max sites per category (declare/write/read)")

    @classmethod
    def execute_for_siblings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        return with_sibling_field_uses(
            cls.execute(index, args),
            index,
            siblings,
            cls.target_tokens(args),
            receiver=str(args.receiver or ""),
        )

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        field_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)
        typed_only = bool(args.typed_only)
        receiver_query = str(args.receiver or "")
        receiver_filter = (
            index.receiver_family_set(receiver_query) if receiver_query else None
        )
        by_mode: dict[str, list[tuple[str, int, str, str, int, str]]] = defaultdict(list)
        untyped_sites: list[tuple[str, int, str, str, str, int]] = []
        other_receiver_counts: Counter[str] = Counter()
        all_receiver_counts: Counter[str] = Counter()

        for (
            src_path,
            lineno,
            scope,
            mode,
            owner_hint,
            loop_depth,
            receiver_type,
        ) in index.field_accesses_by_name.get(field_name, ()):
            if subtrees and not matches_subtrees(index.relpath(src_path), subtrees):
                continue
            if in_loop_only and loop_depth <= 0:
                continue
            if typed_only and not receiver_type:
                continue
            recv_short = (
                receiver_type.rsplit(".", 1)[-1] if receiver_type else "<untyped>"
            )
            all_receiver_counts[recv_short] += 1
            if receiver_filter is not None:
                _label, target_fqns, target_shorts = receiver_filter
                bucket = index.classify_receiver(
                    receiver_type, target_fqns, target_shorts
                )
                bucket.record_field_site(
                    src_path=src_path,
                    lineno=lineno,
                    scope=scope,
                    mode=mode,
                    owner_hint=owner_hint,
                    loop_depth=loop_depth,
                    receiver_type=receiver_type,
                    recv_short=recv_short,
                    by_mode=by_mode,
                    untyped_sites=untyped_sites,
                    other_receiver_counts=other_receiver_counts,
                )
                continue
            by_mode[mode].append(
                (src_path, lineno, scope, owner_hint, loop_depth, receiver_type)
            )

        categories = tuple(
            (label, sorted(by_mode.get(label, ()), key=lambda s: (s[0], s[1])))
            for label in AccessMode.__registry__
        )
        untyped_sites.sort(key=lambda s: (s[0], s[1]))
        summary_counts = ", ".join(f"{len(sites)} {label}" for label, sites in categories)
        total = sum(len(sites) for _label, sites in categories)
        other_total = sum(other_receiver_counts.values())
        if receiver_filter is not None:
            receiver_label = receiver_filter[0]
            lines = [
                f"FIELD {field_name!r} receiver={receiver_label} in {index.root} "
                f"({total} typed match [{summary_counts}], "
                f"{len(untyped_sites)} untyped / name-only, "
                f"{other_total} other typed excluded)"
            ]
        else:
            lines = [
                f"FIELD {field_name!r} in {index.root} "
                f"({total} indexed attribute sites: {summary_counts})"
            ]
            typed_breakdown = [
                f"{name} ({cnt})"
                for name, cnt in sorted(
                    all_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[:10]
            ]
            if typed_breakdown:
                extra_types = (
                    f" (+{len(all_receiver_counts) - 10} more)"
                    if len(all_receiver_counts) > 10
                    else ""
                )
                lines.append(f"  receivers: {', '.join(typed_breakdown)}{extra_types}")

        lines.append(
            f"  constructor-keyword caller coverage: {cls.constructor_keyword_coverage} "
            "(attribute sites are not a complete constructor-call search)"
        )
        counts_json: dict[str, int] = {}
        sites_json: dict[str, list[dict[str, object]]] = {}
        limit = args.limit
        for label, sites in categories:
            counts_json[label] = len(sites)
            sites_json[label] = [
                {
                    "file": index.relpath(s[0]),
                    "line": s[1],
                    "scope": s[2],
                    "owner_hint": s[3],
                    "loop_depth": s[4],
                    "receiver_type": s[5],
                }
                for s in sites
            ]
            if not sites:
                continue
            lines.append(f"  [{label}] ({len(sites)}):")
            shown = limit.take(sites)
            for s_path, s_line, s_scope, s_owner, s_loop, s_recv in shown:
                loop_tag = f" [loop={s_loop}]" if s_loop > 0 else ""
                recv_tag = f" : {s_recv.rsplit('.', 1)[-1]}" if s_recv else ""
                lines.append(
                    f"    {index.relpath(s_path)}:{s_line}  in {s_scope}  "
                    f"({s_owner}.{field_name}{recv_tag}){loop_tag}"
                )
            lines.extend(limit.more(len(sites), "    "))

        if receiver_filter is not None and untyped_sites:
            lines.append(f"  [untyped / name-only] ({len(untyped_sites)}):")
            shown_u = limit.take(untyped_sites)
            for u_path, u_line, u_scope, u_mode, u_owner, u_loop in shown_u:
                loop_tag = f" [loop={u_loop}]" if u_loop > 0 else ""
                lines.append(
                    f"    {index.relpath(u_path)}:{u_line}  in {u_scope}  "
                    f"({u_owner}.{field_name}) [{u_mode}]{loop_tag}"
                )
            lines.extend(limit.more(len(untyped_sites), "    "))

        if receiver_filter is not None and other_receiver_counts:
            other_summary = ", ".join(
                f"{name} ({cnt})"
                for name, cnt in sorted(
                    other_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[:10]
            )
            extra = (
                f" (+{len(other_receiver_counts) - 10} types)"
                if len(other_receiver_counts) > 10
                else ""
            )
            lines.append(
                f"  [excluded other typed receivers] ({other_total}): {other_summary}{extra}"
            )

        inspector = StaleReferences(index)
        coverage_reads = [
            inspector.read_coverage(
                field_name, (path, line, scope, ReadAccess.label, owner, loop, receiver),
            )
            for path, line, scope, owner, loop, receiver in by_mode.get(ReadAccess.label, ())
        ]
        coverage_reads.extend(
            inspector.read_coverage(
                field_name, (path, line, scope, mode, owner, loop, ""),
            )
            for path, line, scope, mode, owner, loop in untyped_sites
            if mode == ReadAccess.label
        )
        coverage = SourceMemberReadCoverage(
            location=f"{index.root} field {field_name}", indexed=True,
            reads=tuple(coverage_reads),
        )
        lines.extend(coverage.lines(limit))
        payload: dict[str, object] = {
            "field": field_name,
            "member_read_coverage": coverage.to_payload(),
            "constructor_keyword_coverage": cls.constructor_keyword_coverage,
            "receiver": receiver_filter[0] if receiver_filter is not None else "",
            "in_subtrees": list(subtrees),
            "in_loop_only": in_loop_only,
            "counts": counts_json,
            "sites": sites_json,
            "receiver_counts": dict(
                sorted(all_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        }
        if receiver_filter is not None:
            payload["untyped_sites"] = [
                {
                    "file": index.relpath(u[0]),
                    "line": u[1],
                    "scope": u[2],
                    "mode": u[3],
                    "owner_hint": u[4],
                    "loop_depth": u[5],
                }
                for u in untyped_sites
            ]
            payload["excluded_other_receiver_counts"] = dict(
                sorted(other_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            )
        return QueryResult.from_lines(lines, payload)
