"""Family key/roster collision lookup verb (`nra query family-keys`)."""

from __future__ import annotations

import argparse
from collections import Counter

from nominal_refactor_advisor.codemod_arguments import ReplacePatternArguments
from nominal_refactor_advisor.query_fast_absent import ABSENT_CLASS_PRECHECK
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import _BatchTargetQueryVerb
from nominal_refactor_advisor.query_verbs.family_joins import attach_family_keys_companion_joins


class FamilyKeysQueryVerb(_BatchTargetQueryVerb):
    verb_name = "family-keys"
    fast_absent_precheck = ABSENT_CLASS_PRECHECK
    help_text = (
        "List every dict literal, frozenset/set/tuple roster, and colliding sibling "
        "DeclaredFamily/Enum/Case whose keys intersect a family's member names"
    )
    target_help = "Family root class name or dotted qualname"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--min-overlap",
            type=int,
            default=2,
            help="Minimum intersecting member names required to report a roster or sibling family (default: 2)",
        )
        ResultLimit.add_argument(parser, default=40, what="Max roster/family hits per section")

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        matches = index.find_classes(target_name)
        if subtrees and len(matches) > 1:
            scoped = tuple(
                item
                for item in matches
                if matches_subtrees(
                    index.relpath(index.module_source_path(item.owner_module)),
                    subtrees,
                )
            )
            if scoped:
                matches = scoped
        if not matches:
            return QueryResult.not_found(
                "class",
                target_name,
                index.root,
                suggestions=index.suggest_classes(target_name),
            )
        if len(matches) > 1:
            return QueryResult.ambiguous_classes(index, target_name, matches)

        family_cls = matches[0]
        member_names = index.family_member_names(family_cls)
        rel_file = index.relpath(index.module_source_path(family_cls.owner_module))
        if not member_names:
            text = (
                f"FAMILY KEYS {family_cls.fqn} ({rel_file}:{family_cls.start_line}) — "
                "0 derived member names (no DeclaredFamily/Enum/Case members found)"
            )
            return QueryResult.from_lines(
                [text],
                {
                    "family": family_cls.fqn,
                    "file": rel_file,
                    "line": family_cls.start_line,
                    "members": {},
                    "rosters": [],
                    "colliding_families": [],
                },
            )

        min_overlap = max(1, min(int(args.min_overlap), len(member_names)))
        member_fqn_to_wire: dict[str, str] = {}
        member_short_counts: Counter[str] = Counter()
        member_short_to_wire: dict[str, str] = {}
        for wire_name, member_fqn in member_names.items():
            member_fqn_to_wire[member_fqn] = wire_name
            short = member_fqn.rsplit(".", 1)[-1]
            member_short_counts[short] += 1
            member_short_to_wire[short] = wire_name

        roster_hits: list[
            tuple[str, int, str, str, tuple[str, ...], int, tuple[str, ...], bool]
        ] = []
        for mod in index.modules:
            mod_rel = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(mod_rel, subtrees):
                continue
            for lineno, scope, kind, raw_keys in mod.rosters:
                matched_wires: set[str] = set()
                extra_keys: list[str] = []
                via_member_attr = False
                for tok in raw_keys:
                    if tok.startswith("@member:"):
                        ref = tok[len("@member:") :]
                        wire = member_fqn_to_wire.get(ref)
                        if wire is None:
                            ref_short = ref.rsplit(".", 1)[-1]
                            if member_short_counts.get(ref_short, 0) == 1:
                                wire = member_short_to_wire.get(ref_short)
                        if wire is not None:
                            matched_wires.add(wire)
                            via_member_attr = True
                        else:
                            extra_keys.append(ref.rsplit(".", 1)[-1])
                    elif tok in member_names:
                        matched_wires.add(tok)
                    else:
                        extra_keys.append(tok)
                if len(matched_wires) >= min_overlap:
                    roster_hits.append(
                        (
                            mod_rel,
                            lineno,
                            scope,
                            kind,
                            tuple(sorted(matched_wires)),
                            len(raw_keys),
                            tuple(extra_keys),
                            via_member_attr,
                        )
                    )
        roster_hits.sort(key=lambda item: (-len(item[4]), item[0], item[1]))

        family_lineage = frozenset(index.c3_mro(family_cls.fqn))
        family_descendants = frozenset(
            sub.fqn for sub in index.all_subclasses(family_cls.fqn)
        )
        excluded_fqns = family_lineage | family_descendants
        member_name_set = frozenset(member_names)

        # Find unrelated family roots whose member names collide with this family.
        colliding_families: list[tuple[str, str, int, tuple[str, ...], int]] = []
        for cand_fqn, cand_names in index.family_roots_member_names.items():
            if cand_fqn in excluded_fqns:
                continue
            if family_cls.fqn in index.c3_mro(cand_fqn):
                continue
            overlap = tuple(sorted(member_name_set & set(cand_names)))
            if len(overlap) >= min_overlap:
                cand_cls = index.classes_by_fqn[cand_fqn]
                cand_rel = index.relpath(
                    index.module_source_path(cand_cls.owner_module)
                )
                if subtrees and not matches_subtrees(cand_rel, subtrees):
                    continue
                colliding_families.append(
                    (cand_fqn, cand_rel, cand_cls.start_line, overlap, len(cand_names))
                )
        colliding_families.sort(key=lambda item: (-len(item[3]), item[0]))

        member_preview = ", ".join(
            f"{wire} ({fqn.rsplit('.', 1)[-1]})"
            for wire, fqn in sorted(member_names.items())
        )
        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        lines = [
            f"FAMILY KEYS {family_cls.fqn} ({rel_file}:{family_cls.start_line}) — "
            f"{len(member_names)} member names",
            f"  members: {member_preview}",
            f"  dict / literal rosters intersecting >= {min_overlap} names ({len(roster_hits)}{scope_note}):",
        ]
        limit = args.limit
        shown_rosters = limit.take(roster_hits)
        for (
            r_file,
            r_line,
            r_scope,
            r_kind,
            r_matched,
            r_total,
            r_extra,
            r_via_attr,
        ) in shown_rosters:
            kind_tag = f"{r_kind}:member.declared_name" if r_via_attr else r_kind
            extra_note = (
                f" (+{len(r_extra)} other: {', '.join(r_extra[:4])})"
                if r_extra
                else ""
            )
            lines.append(
                f"    {r_file}:{r_line}  in {r_scope}  [{kind_tag}]  "
                f"{len(r_matched)}/{r_total} matched: {', '.join(r_matched)}{extra_note}"
            )
        lines.extend(limit.more(len(roster_hits), "    "))
        lines.append(
            f"  colliding sibling families ({len(colliding_families)}):"
        )
        shown_fams = (
            limit.take(colliding_families)
        )
        for c_fqn, c_file, c_line, c_overlap, c_total in shown_fams:
            lines.append(
                f"    {c_fqn}  ({c_file}:{c_line})  "
                f"{len(c_overlap)}/{c_total} matched: {', '.join(c_overlap)}"
            )
        lines.extend(limit.more(len(colliding_families), "    "))

        if roster_hits or colliding_families:
            lines.append("")
            pattern_hint = ReplacePatternArguments.example_command(root=str(index.root))
            lines.append(
                f"Next: derive rosters from {family_cls.short_name}.members_with(...) "
                f"or rewrite repeated call sites via `{pattern_hint}`"
            )

        return QueryResult.from_lines(
            lines,
            {
                "family": family_cls.fqn,
                "file": rel_file,
                "line": family_cls.start_line,
                "in_subtrees": list(subtrees),
                "min_overlap": min_overlap,
                "members": dict(sorted(member_names.items())),
                "rosters": [
                    {
                        "file": item[0],
                        "line": item[1],
                        "scope": item[2],
                        "kind": item[3],
                        "via_member_attr": item[7],
                        "matched_names": list(item[4]),
                        "total_keys": item[5],
                        "extra_keys": list(item[6]),
                    }
                    for item in roster_hits
                ],
                "colliding_families": [
                    {
                        "fqn": item[0],
                        "file": item[1],
                        "line": item[2],
                        "matched_names": list(item[3]),
                        "total_members": item[4],
                    }
                    for item in colliding_families
                ],
            },
        )

    @classmethod
    def enrich_result(
        cls,
        index: RepositoryQueryIndex,
        result: QueryResult,
        args: argparse.Namespace,
    ) -> QueryResult:
        return attach_family_keys_companion_joins(
            index,
            result,
            lambda redirected: cls.execute_one(index, redirected, args),
        )
