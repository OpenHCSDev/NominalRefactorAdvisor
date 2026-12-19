"""C3 MRO, overrides, and subclass tree verb (`nra query mro`)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_arguments import (
    AdoptMixinArguments,
    HoistBaseArguments,
)
from nominal_refactor_advisor.query_fast_absent import ABSENT_CLASS_PRECHECK
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    ClassMemberTuple,
    QueryClassRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryReportRow, TextReportRow
from nominal_refactor_advisor.query_verbs.base import _BatchTargetQueryVerb
from nominal_refactor_advisor.query_verbs.family_joins import attach_mro_companion_joins
from nominal_refactor_advisor.query_verbs.structure import ClassQueryEvidence


@dataclass(frozen=True)
class ExternalAncestorMember(TextReportRow):
    """An installed-source declaration, without a native lookup-winner claim."""

    symbol: str
    signature: str

    def lines(self) -> list[str]:
        return [f"    {self.symbol} ({self.location})", f"      {self.signature}"]


_FIELD_MEMBER_KINDS = frozenset({"field", "attr", "slot", "property", "classvar"})


@dataclass(frozen=True)
class FieldCollisionOwner(QueryReportRow):
    """One class in an MRO that declares or writes a colliding field name."""

    owner: str
    origin: str
    method: str
    type_meaning: str
    additional_writes: tuple[str, ...] = ()
    is_external: bool = False

    def render_line(self) -> str:
        meaning = f" -> {self.type_meaning}" if self.type_meaning else ""
        extra = f" (also {', '.join(self.additional_writes)})" if self.additional_writes else ""
        return f"      {self.owner}.{self.method} ({self.location}) [{self.origin}]{meaning}{extra}"


@dataclass(frozen=True)
class MroFieldCollision(TextReportRow):
    """A field/attribute name owned by multiple conflicting classes in a class's MRO."""

    field: str
    kind: str
    owners: tuple[FieldCollisionOwner, ...]

    def lines(self) -> list[str]:
        header = f"    {self.field} [{self.kind}] ({len(self.owners)} owners):"
        return [header, *(owner.render_line() for owner in self.owners)]


def _field_site_priority(method: str, type_meaning: str) -> tuple[int, int]:
    is_init = 0 if (method == "__init__" or method.startswith("init_")) else (1 if method in ("<class>", "@property") else 2)
    has_meaning = 0 if (type_meaning and type_meaning != "None") else 1
    return (is_init, has_meaning)


def _normalize_type_meaning(raw: str) -> str:
    return "".join(raw.split())


def _extract_class_field_owners(
    cls_rec: QueryClassRecord,
    is_external: bool,
    source_file: str,
    method_filter: str,
) -> dict[str, FieldCollisionOwner]:
    sites_by_attr: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for member_name, kind, lineno, sig, _is_abs, _is_fn in cls_rec.members:
        if member_name.startswith("__") and member_name.endswith("__"):
            continue
        if method_filter and member_name != method_filter:
            continue
        if kind in _FIELD_MEMBER_KINDS:
            method_label = "@property" if kind == "property" else "<class>"
            sites_by_attr[member_name].append((method_label, lineno, sig))
    for attr_name, method_name, lineno, type_meaning in cls_rec.instance_fields:
        if attr_name.startswith("__") and attr_name.endswith("__"):
            continue
        if method_filter and attr_name != method_filter:
            continue
        sites_by_attr[attr_name].append((method_name, lineno, type_meaning))

    result: dict[str, FieldCollisionOwner] = {}
    for attr_name, sites in sites_by_attr.items():
        ordered = sorted(sites, key=lambda item: (*_field_site_priority(item[0], item[2]), item[1]))
        primary_method, primary_line, primary_meaning = ordered[0]
        extras: list[str] = []
        seen_extra: set[tuple[str, str]] = {(primary_method, primary_meaning)}
        for m_name, m_line, m_meaning in ordered[1:]:
            key = (m_name, m_meaning)
            if key in seen_extra:
                continue
            seen_extra.add(key)
            suffix = f" -> {m_meaning}" if m_meaning else ""
            extras.append(f"{m_name}:{m_line}{suffix}")
        result[attr_name] = FieldCollisionOwner(
            location=f"{source_file}:{primary_line}",
            owner=cls_rec.fqn,
            origin="external" if is_external else "repo",
            is_external=is_external,
            method=primary_method,
            type_meaning=primary_meaning,
            additional_writes=tuple(extras[:3]),
        )
    return result


def _has_external_field_conflict(
    attr_name: str,
    owners: list[FieldCollisionOwner],
) -> bool:
    repo_owners = [o for o in owners if not o.is_external]
    ext_owners = [o for o in owners if o.is_external]
    if not repo_owners or not ext_owners:
        return False
    if attr_name.startswith("_"):
        return True
    if any(o.method == "@property" for o in ext_owners):
        return True
    repo_meanings = {
        _normalize_type_meaning(o.type_meaning)
        for o in repo_owners
        if o.type_meaning and o.type_meaning != "None"
    }
    ext_meanings = {
        _normalize_type_meaning(o.type_meaning)
        for o in ext_owners
        if o.type_meaning and o.type_meaning != "None"
    }
    return bool(repo_meanings and ext_meanings and repo_meanings.isdisjoint(ext_meanings))


def _collect_mro_field_collisions(
    index: RepositoryQueryIndex,
    target: QueryClassRecord,
    method_filter: str,
) -> list[MroFieldCollision]:
    ancestors_by_fqn: dict[str, set[str]] = {}
    owners_by_field: dict[str, list[FieldCollisionOwner]] = defaultdict(list)
    seen_cls: set[str] = set()

    for anc_fqn in index.c3_mro(target.fqn):
        anc_cls = index.classes_by_fqn.get(anc_fqn)
        if anc_cls is None or anc_fqn in seen_cls:
            continue
        seen_cls.add(anc_fqn)
        anc_set: set[str] = set(index.c3_mro(anc_fqn))
        for base_ref in anc_cls.resolved_bases:
            if base_ref in index.classes_by_fqn:
                continue
            ext_entries = index.find_external_classes(base_ref)
            if not ext_entries:
                ext_entries = index.find_external_classes(base_ref.rsplit(".", 1)[-1])
            for ext_cls, _ext_src in ext_entries:
                for ext_anc, ext_src in index.external_mro(ext_cls.fqn):
                    anc_set.add(ext_anc.fqn)
                    if ext_anc.fqn not in seen_cls:
                        seen_cls.add(ext_anc.fqn)
                        ancestors_by_fqn[ext_anc.fqn] = {
                            parent.fqn for parent, _ in index.external_mro(ext_anc.fqn)
                        }
                        for attr, owner_row in _extract_class_field_owners(
                            ext_anc, True, ext_src, method_filter
                        ).items():
                            owners_by_field[attr].append(owner_row)
        ancestors_by_fqn[anc_fqn] = anc_set
        rel_file = index.relpath(index.module_source_path(anc_cls.owner_module))
        for attr, owner_row in _extract_class_field_owners(
            anc_cls, False, rel_file, method_filter
        ).items():
            owners_by_field[attr].append(owner_row)

    collisions: list[MroFieldCollision] = []
    for attr_name, owners in sorted(owners_by_field.items()):
        if len(owners) < 2:
            continue
        has_incomparable = False
        for i, first in enumerate(owners):
            first_ancs = ancestors_by_fqn.get(first.owner, {first.owner})
            for second in owners[i + 1 :]:
                second_ancs = ancestors_by_fqn.get(second.owner, {second.owner})
                if first.owner not in second_ancs and second.owner not in first_ancs:
                    has_incomparable = True
                    break
            if has_incomparable:
                break

        kind = ""
        if has_incomparable:
            kind = "multiple_inheritance"
        elif _has_external_field_conflict(attr_name, owners):
            kind = "external_ancestor"

        if not kind:
            continue
        collisions.append(
            MroFieldCollision(
                location=owners[0].location,
                field=attr_name,
                kind=kind,
                owners=tuple(owners),
            )
        )

    collisions.sort(key=lambda c: (0 if c.kind == "multiple_inheritance" else 1, c.field))
    return collisions



class MroQueryVerb(_BatchTargetQueryVerb):
    verb_name = "mro"
    fast_absent_precheck = ABSENT_CLASS_PRECHECK
    help_text = "C3 MRO, resolved sync/async method signatures and overrides, MRO dataclass fields, and subclasses"
    target_help = "Class name or dotted qualname"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--method",
            default="",
            help="Filter override table to one method/attribute name",
        )
        ResultLimit.add_argument(parser, default=40, what="Max subclass tree rows")

    @staticmethod
    def _build_subclass_tree_rows(
        index: RepositoryQueryIndex,
        root_fqn: str,
        subclasses: Sequence[QueryClassRecord],
    ) -> list[tuple[QueryClassRecord, int, str, int, tuple[str, ...]]]:
        """Order subclasses as an indented inheritance tree and flag IMPL-13 bypasses."""

        sub_by_fqn = {sub.fqn: sub for sub in subclasses}
        children_by_parent: dict[str, list[QueryClassRecord]] = defaultdict(list)
        for sub in subclasses:
            parent_fqn = root_fqn
            for anc_fqn in index.c3_mro(sub.fqn)[1:]:
                if anc_fqn in sub_by_fqn:
                    parent_fqn = anc_fqn
                    break
            children_by_parent[parent_fqn].append(sub)
        for children in children_by_parent.values():
            children.sort(key=lambda item: item.fqn)

        real_desc_counts: dict[str, int] = {
            sub.fqn: len(index.all_subclasses(sub.fqn))
            for sub in subclasses
        }

        rich_specs = sorted(
            (
                (child.short_name, real_desc_counts[child.fqn])
                for child in children_by_parent.get(root_fqn, ())
                if real_desc_counts[child.fqn] >= 2
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        rich_spec_labels = tuple(f"{name} ({count})" for name, count in rich_specs[:3])

        rows: list[tuple[QueryClassRecord, int, str, int, tuple[str, ...]]] = []

        def _walk(parent_fqn: str, depth: int) -> None:
            for child in children_by_parent.get(parent_fqn, ()):
                child_desc = real_desc_counts[child.fqn]
                bypasses: tuple[str, ...] = ()
                if depth == 0 and child_desc == 0:
                    if not child.is_abstract and rich_spec_labels:
                        bypasses = rich_spec_labels
                rows.append((child, depth, parent_fqn, child_desc, bypasses))
                _walk(child.fqn, depth + 1)

        _walk(root_fqn, 0)
        return rows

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

        target = matches[0]
        evidence = ClassQueryEvidence(index, target)
        mro = evidence.mro
        mro_conflict = index.mro_conflict(target.fqn)
        subclasses = index.all_subclasses(target.fqn)
        if subtrees:
            subclasses = tuple(
                sub
                for sub in subclasses
                if matches_subtrees(
                    index.relpath(index.module_source_path(sub.owner_module)),
                    subtrees,
                )
            )

        method_owners: dict[str, list[tuple[str, ClassMemberTuple, str]]] = defaultdict(
            list
        )
        for anc_fqn in mro:
            anc = index.classes_by_fqn.get(anc_fqn)
            if not anc:
                continue
            anc_file = index.relpath(index.module_source_path(anc.owner_module))
            for member in anc.members:
                method_owners[member[0]].append((anc.fqn, member, anc_file))

        target_file = index.relpath(index.module_source_path(target.owner_module))
        lines = [
            f"CLASS {target.fqn}{evidence.tag_text}",
            f"  loc: {target_file}:{target.start_line}-{target.stop_line}",
        ]
        if target.doc_summary:
            lines.append(f"  doc: {target.doc_summary}")
        if target.decorator_names:
            lines.append(
                f"  decorators: {', '.join('@' + d for d in target.decorator_names)}"
            )
        lines.extend(evidence.lines())
        if mro_conflict is not None:
            lines.append(f"  MRO ERROR: {mro_conflict}")
            lines.append(f"  fallback order (inconsistent C3 MRO, {len(mro)}):")
        else:
            lines.append(f"  mro ({len(mro)}):")
        for idx, anc_fqn in enumerate(mro):
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc:
                anc_loc = f"{index.relpath(index.module_source_path(anc.owner_module))}:{anc.start_line}"
                lines.append(f"    {idx}. {anc_fqn}  ({anc_loc})")
            else:
                lines.append(f"    {idx}. {anc_fqn}  [external]")

        filter_method = args.method
        selected_names = (
            [filter_method]
            if filter_method
            else sorted(
                name
                for name, entries in method_owners.items()
                if entries[0][1][5]
            )
        )
        if selected_names:
            lines.append(f"  methods / overrides ({len(selected_names)}):")
            for name in selected_names:
                entries = method_owners.get(name, [])
                if not entries:
                    lines.append(f"    {name}: <not found in indexed MRO>")
                    continue
                winner_fqn, winner_member, winner_file = entries[0]
                winner_short = winner_fqn.rsplit(".", 1)[-1]
                abs_flag = " [abstract]" if winner_member[4] else ""
                chain = ""
                if len(entries) > 1:
                    overridden = ", ".join(e[0].rsplit(".", 1)[-1] for e in entries[1:])
                    chain = f"  overrides: {overridden}"
                lines.append(
                    f"    {name} -> {winner_short} ({winner_file}:{winner_member[2]}){abs_flag}{chain}"
                )
                lines.append(f"      {winner_member[3]}")
                for owner_fqn, member, owner_file in entries[1:]:
                    owner_short = owner_fqn.rsplit(".", 1)[-1]
                    lines.append(
                        f"      overridden: {member[3]} <- {owner_short} "
                        f"({owner_file}:{member[2]})"
                    )

        external_members: list[ExternalAncestorMember] = []
        for name in selected_names:
            answer = index.resolve_external_mro_member(target, name)
            if answer is None:
                continue
            owner, member, source = answer
            external_members.append(ExternalAncestorMember(
                location=f"{source}:{member[2]}",
                symbol=f"{owner.fqn}.{member[0]}",
                signature=member[3],
            ))
        external_member_scope = (
            "first available installed-source ancestor declaration; "
            "native MRO winner and descriptor dispatch unproved"
        )
        if external_members:
            lines.append(f"  external ancestor members ({len(external_members)}):")
            lines.append(f"  external member scope: {external_member_scope}")
            for member_row in external_members:
                lines.extend(member_row.lines())

        field_collisions = _collect_mro_field_collisions(index, target, args.method or '')
        if field_collisions:
            lines.append(f"  field collisions ({len(field_collisions)}):")
            for collision_row in field_collisions:
                lines.extend(collision_row.lines())

        inherited_methods = {
            f"{owner_entries[0][0]}.{name}": index.classes_by_fqn[owner_entries[0][0]]
            for name in selected_names
            if (owner_entries := method_owners.get(name)) and owner_entries[0][0] != target.fqn
        }
        receiver_calls = evidence.inherited_receiver_calls(inherited_methods)
        receiver_call_scope = (
            "direct indexed class-receiver calls only; descriptor identity, "
            "aliases and selected-descendant constructor binding unproved"
        )
        lines.append(f"  inherited factory observation scope: {receiver_call_scope}")
        if receiver_calls:
            lines.append(f"  inherited receiver construction candidates ({len(receiver_calls)}):")
            lines.extend(call.line_text() for call in receiver_calls)

        subclass_rows = cls._build_subclass_tree_rows(index, target.fqn, subclasses)
        limit = args.limit
        if subclass_rows:
            scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
            lines.append(f"  subclasses ({len(subclass_rows)}{scope_note}):")
            shown_subs = limit.take(subclass_rows)
            for sub, depth, _parent_fqn, desc_count, bypasses in shown_subs:
                sub_loc = f"{index.relpath(index.module_source_path(sub.owner_module))}:{sub.start_line}"
                indent = "    " + ("  " * depth)
                suffix = ""
                if desc_count > 0:
                    suffix = f"  [{desc_count} subclasses]"
                elif bypasses:
                    suffix = f"  [direct base — bypasses {', '.join(bypasses)}]"
                lines.append(f"{indent}{sub.fqn}  ({sub_loc}){suffix}")
            lines.extend(limit.more(len(subclass_rows), "    "))

        for external_base, external_subs in sorted(
            index.external_base_subclasses_by_short_name.get(target.short_name, {}).items()
        ):
            sample = ", ".join(sub.local_qualname for sub in external_subs[:4])
            lines.append(
                f"  also named {target.short_name}: {external_base} (imported, not this class) "
                f"has {len(external_subs)} direct repo subclass(es): {sample}"
            )

        bypasses_found = [
            (sub, bypasses)
            for sub, _depth, _parent_fqn, _desc_count, bypasses in subclass_rows
            if bypasses
        ]
        if bypasses_found:
            sample_leaf, sample_specs = bypasses_found[0]
            top_spec = sample_specs[0].split(" ", 1)[0]
            lines.append("")
            lines.append(
                f"Next: {len(bypasses_found)} leaf subclass(es) bypass richer specialization(s) "
                f"({top_spec}) — check MRO or hoist shared methods with:"
            )
            lines.append("  " + AdoptMixinArguments.example_command(
                base=f"<module>:{top_spec}", targets=(f"{index.module_source_path(sample_leaf.owner_module)}:{sample_leaf.local_qualname}",),
                root=str(index.root),
            ))
            lines.append("  " + HoistBaseArguments.example_command(
                target_file=str(index.module_source_path(sample_leaf.owner_module)), target_class=sample_leaf.local_qualname,
                root=str(index.root),
            ))

        payload: dict[str, object] = {
            "fqn": target.fqn,
            "file": target_file,
            "line": target.start_line,
            "end_line": target.stop_line,
            "in_subtrees": list(subtrees),
            "mro_conflict": mro_conflict,
            **evidence.payload(),
            "methods": {
                name: [
                    {
                        "owner": o,
                        "kind": m[1],
                        "line": m[2],
                        "file": mf,
                        "abstract": m[4],
                        "signature": m[3],
                    }
                    for o, m, mf in method_owners.get(name, [])
                ]
                for name in selected_names
            },
            "external_member_scope": external_member_scope,
            "external_ancestor_members": [row.to_payload() for row in external_members],
            "field_collisions": [row.to_payload() for row in field_collisions],
            "inherited_factory_observation_scope": receiver_call_scope,
            "inherited_receiver_calls": [call.payload() for call in receiver_calls],
            "subclasses": [
                {
                    "fqn": s.fqn,
                    "file": index.relpath(index.module_source_path(s.owner_module)),
                    "line": s.start_line,
                    "depth": depth,
                    "parent": parent_fqn,
                    "descendant_count": desc_count,
                    "bypasses_specializations": list(bypasses),
                }
                for s, depth, parent_fqn, desc_count, bypasses in subclass_rows
            ],
        }
        return QueryResult.from_lines(
            lines, payload, exit_code=2 if mro_conflict is not None else 0
        )

    @classmethod
    def enrich_result(
        cls,
        index: RepositoryQueryIndex,
        result: QueryResult,
        args: argparse.Namespace,
    ) -> QueryResult:
        del args
        return attach_mro_companion_joins(index, result)
