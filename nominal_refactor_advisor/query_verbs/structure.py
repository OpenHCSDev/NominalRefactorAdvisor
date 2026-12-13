"""Structure and symbol lookup verbs for `nra query` (`mro`, `symbol`, `field`, `family-keys`)."""

from __future__ import annotations

import argparse
import dataclasses
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property

from nominal_refactor_advisor.product_flow import CompactDescriptorAccess
from nominal_refactor_advisor.value_expression import LexicalValueReference

from nominal_refactor_advisor.query_syntax import QuerySourceSnapshot


from nominal_refactor_advisor.codemod_arguments import (
    AdoptMixinArguments,
    HoistBaseArguments,
    RenameMemberArguments,
    RenameParamArguments,
    ReplacePatternArguments,
)
from nominal_refactor_advisor.query_ast import member_source_span
from nominal_refactor_advisor.query_cross_repo import with_sibling_field_uses
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_report_rows import TextReportRow
from nominal_refactor_advisor.query_index import (
    QueryResult,
    RepositoryQueryIndex,
    _ReceiverClassification,
    _TypedMatchReceiver,
)
from nominal_refactor_advisor.query_records import (
    AccessMode,
    UseAccess,
    ClassMemberTuple,
    DataclassFieldTuple,
    QueryClassRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import _BatchTargetQueryVerb
from nominal_refactor_advisor.query_verbs.stale_members import SourceMemberReadCoverage, StaleReferences


@dataclass(frozen=True)
class DirectInheritedReceiverCall:
    """An original indexed receiver call, not a specialized descendant invocation."""

    queried_class: str
    method: str
    file: str
    line: int
    receiver: str
    constructor_binding: str = dataclasses.field(init=False, default="unproved")

    def payload(self) -> dict[str, object]:
        return asdict(self)

    def line_text(self) -> str:
        return (
            f"    {self.method} ({self.file}:{self.line}): {self.receiver}(...) "
            f"queried class {self.queried_class}; constructor binding {self.constructor_binding}"
        )


@dataclass(frozen=True)
class ExternalAncestorMember(TextReportRow):
    """An installed-source declaration, without a native lookup-winner claim."""

    symbol: str
    signature: str

    def lines(self) -> list[str]:
        return [f"    {self.symbol} ({self.location})", f"      {self.signature}"]


@dataclass(frozen=True)
class ClassQueryEvidence:
    """The indexed class facts both symbol and MRO views expose.

    Field value summaries are source evidence, not generated constructor
    signatures: `field(kw_only=False)` still has no default.
    """

    index: RepositoryQueryIndex
    target: QueryClassRecord

    @cached_property
    def mro(self) -> tuple[str, ...]:
        return self.index.c3_mro(self.target.fqn)

    @cached_property
    def fields(self) -> tuple[tuple[str, DataclassFieldTuple], ...]:
        fields: dict[str, tuple[str, DataclassFieldTuple]] = {}
        for owner_fqn in self.mro:
            owner = self.index.classes_by_fqn.get(owner_fqn)
            if owner is not None:
                for field in owner.dataclass_fields:
                    fields.setdefault(field[0], (owner_fqn, field))
        return tuple(fields.values())

    def inherited_receiver_calls(
        self, inherited_methods: Mapping[str, QueryClassRecord]
    ) -> tuple[DirectInheritedReceiverCall, ...]:
        """Reuse original compiler calls; never synthesize a call on the queried class.

        Only direct indexed class-receiver spellings are observations here.
        Descriptor identity, rebinding, aliases and constructor specialization
        remain unproved, including generated dataclass initializers.
        """
        observations: list[DirectInheritedReceiverCall] = []
        for symbol, owner in inherited_methods.items():
            contexts = self.index.module_product_flow_contexts(owner.owner_module)
            context = contexts.get(symbol)
            if context is None:
                continue
            declaration = context.declaration
            if declaration is None or (
                declaration.binding_kind.receiver_access
                is not CompactDescriptorAccess.CLASS
            ):
                continue
            receiver = declaration.nominal_receiver_name
            if receiver is None:
                continue
            reference = LexicalValueReference(receiver)
            observations.extend(
                DirectInheritedReceiverCall(
                    queried_class=self.target.fqn,
                    method=context.owner_symbol,
                    file=self.index.relpath(context.file_path),
                    line=call.line,
                    receiver=receiver,
                )
                for call in context.flow.calls
                if call.target_use.lexical_reference == reference
            )
        return tuple(observations)

    @property
    def tags(self) -> list[str]:
        tags: list[str] = []
        if self.target.is_dataclass_class:
            tags.append("dataclass(frozen)" if self.target.is_frozen else "dataclass")
        if self.target.is_nominal_family:
            tags.append("family")
        if self.target.is_abstract:
            tags.append("ABC")
        return tags

    @property
    def tag_text(self) -> str:
        return f" [{' '.join(self.tags)}]" if self.tags else ""

    @property
    def constructor_requiredness(self) -> str:
        return "unproved"

    @property
    def requiredness_reason(self) -> str:
        return "indexed field values are not a constructor signature"

    def lines(self) -> list[str]:
        lines = [
            f"  bases: {', '.join(self.target.raw_bases) or '(none declared)'}",
            f"  indexed record flags: {', '.join(self.tags) or '(none)'}",
            f"  constructor requiredness: {self.constructor_requiredness} "
            f"({self.requiredness_reason})",
        ]
        if self.fields:
            lines.append(f"  mro fields ({len(self.fields)}; source value summaries):")
            for owner_fqn, (name, annotation, value) in self.fields:
                source_value = f"; source value: {value}" if value else "; no written value"
                lines.append(
                    f"    {name}: {annotation}{source_value} "
                    f" <- {owner_fqn.rsplit('.', 1)[-1]}"
                )
        return lines

    def payload(self) -> dict[str, object]:
        return {
            "raw_bases": list(self.target.raw_bases),
            "resolved_bases": list(self.target.resolved_bases),
            "record_flags": self.tags,
            "constructor_requiredness": self.constructor_requiredness,
            "constructor_requiredness_reason": self.requiredness_reason,
            "mro": list(self.mro),
            "fields": [
                {
                    "name": field[0],
                    "type": field[1],
                    "value_summary": field[2],
                    "owner": owner,
                }
                for owner, field in self.fields
            ],
        }


class MroQueryVerb(_BatchTargetQueryVerb):
    verb_name = "mro"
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

        desc_counts: dict[str, int] = {}

        def _count_descendants(fqn: str) -> int:
            cached = desc_counts.get(fqn)
            if cached is not None:
                return cached
            total = 0
            for child in children_by_parent.get(fqn, ()):
                total += 1 + _count_descendants(child.fqn)
            desc_counts[fqn] = total
            return total

        for sub in subclasses:
            _count_descendants(sub.fqn)

        rich_specs = sorted(
            (
                (child.short_name, desc_counts[child.fqn])
                for child in children_by_parent.get(root_fqn, ())
                if desc_counts[child.fqn] >= 2
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        rich_spec_labels = tuple(f"{name} ({count})" for name, count in rich_specs[:3])

        rows: list[tuple[QueryClassRecord, int, str, int, tuple[str, ...]]] = []

        def _walk(parent_fqn: str, depth: int) -> None:
            for child in children_by_parent.get(parent_fqn, ()):
                child_desc = desc_counts[child.fqn]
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

        inherited_methods = {
            f"{entries[0][0]}.{name}": index.classes_by_fqn[entries[0][0]]
            for name in selected_names
            if (entries := method_owners.get(name)) and entries[0][0] != target.fqn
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


class SymbolQueryVerb(_BatchTargetQueryVerb):
    verb_name = "symbol"
    help_text = (
        "Declaration (including nested functions), class bases/record fields (constructor requiredness unproved), "
        "lexical deps, callers, and optional source"
    )
    target_help = "Symbol name, bare method/member name, or qualified lexical path (including nested functions)"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--source",
            action="store_true",
            help="Print exact source and indexed member-read/MRO coverage; unresolved reads stay OPEN",
        )
        parser.add_argument(
            "--all-sources",
            action="store_true",
            help="Print source and member-read coverage for the root owner AND every shown override",
        )
        parser.add_argument(
            "--receiver",
            default="",
            help="Filter/classify attribute references by receiver class or family",
        )
        parser.add_argument(
            "--typed-only",
            action="store_true",
            help="Suppress untyped/name-only and unrelated-receiver matches on member queries",
        )
        ResultLimit.add_argument(parser, default=40, what="Max caller/reference sites")

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        matches = index.find_symbols(target_name)
        if subtrees and len(matches) > 1:
            scoped = tuple(
                sym
                for sym in matches
                if matches_subtrees(
                    index.relpath(index.module_source_path(sym.owner_module)),
                    subtrees,
                )
            )
            if scoped:
                matches = scoped
        if not matches:
            return cls._execute_method_fallback(index, target_name, args)
        if len(matches) > 1:
            return QueryResult.ambiguous_symbols(index, target_name, matches)

        sym = matches[0]
        mod_path = index.module_source_path(sym.owner_module)
        rel_file = index.relpath(mod_path)
        refs = index.references_to(sym.fqn, short_name=sym.local_qualname)
        if subtrees:
            refs = tuple(
                r for r in refs if matches_subtrees(index.relpath(r[0]), subtrees)
            )
        by_role: dict[str, list[tuple[str, int, str, str, str]]] = defaultdict(list)
        for ref in refs:
            by_role[ref[3]].append(ref)

        lines = [
            f"SYMBOL {sym.fqn} [{sym.decl_kind}]",
            f"  loc: {rel_file}:{sym.start_line}-{sym.stop_line} ({sym.stop_line - sym.start_line + 1} lines)",
            f"  sig: {sym.call_sig}",
        ]
        if sym.doc_summary:
            lines.append(f"  doc: {sym.doc_summary}")
        if sym.decorator_names:
            lines.append(
                f"  decorators: {', '.join('@' + d for d in sym.decorator_names)}"
            )
        class_record = index.classes_by_fqn.get(sym.fqn)
        class_evidence = (
            None if class_record is None else ClassQueryEvidence(index, class_record)
        )
        if class_evidence is not None:
            lines.extend(class_evidence.lines())
        if sym.free_names:
            shown_deps = ", ".join(sym.free_names[:24])
            extra = (
                f" (+{len(sym.free_names) - 24} more)"
                if len(sym.free_names) > 24
                else ""
            )
            lines.append(f"  free refs ({len(sym.free_names)}): {shown_deps}{extra}")

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        lines.append(f"  indexed references ({len(refs)} total{scope_note}):")
        shown = 0
        for role in ("call", "base", "type_test", "reference"):
            role_refs = by_role.get(role, [])
            if not role_refs:
                continue
            lines.append(f"    [{role}] ({len(role_refs)}):")
            for r_file, r_line, r_scope, _r_role, r_expr in role_refs:
                if args.limit.full(shown):
                    break
                lines.append(
                    f"      {index.relpath(r_file)}:{r_line}  in {r_scope}  :: {r_expr}"
                )
                shown += 1
            if args.limit.full(shown):
                break
        lines.extend(ResultLimit.hidden_line(len(refs), shown, "    "))

        source_snippet = ""
        if args.source and mod_path:
            numbered = index.module_source_snapshot(sym.owner_module).source_text.numbered_lines(
                sym.start_line, sym.stop_line
            )
            source_snippet = "\n".join(numbered)
            lines.append("  source:")
            lines.extend(f"  {line}" for line in numbered)

        payload: dict[str, object] = {
            "fqn": sym.fqn,
            "kind": sym.decl_kind,
            "file": rel_file,
            "line": sym.start_line,
            "end_line": sym.stop_line,
            "signature": sym.call_sig,
            "in_subtrees": list(subtrees),
            "free_refs": list(sym.free_names),
            "references": [
                {
                    "file": index.relpath(r[0]),
                    "line": r[1],
                    "scope": r[2],
                    "role": r[3],
                    "expr": r[4],
                }
                for r in refs
            ],
        }
        if class_evidence is not None:
            payload.update(class_evidence.payload())
        if args.source:
            payload["source"] = source_snippet
        return cls._source_result(
            StaleReferences(index), args.source, mod_path, sym.start_line, sym.stop_line, lines, payload,
        )

    @staticmethod
    def _source_result(
        inspector: StaleReferences, include_source: bool,
        path: str, first_line: int, last_line: int,
        lines: list[str], payload: dict[str, object],
    ) -> QueryResult:
        if include_source:
            coverage = inspector.source_coverage(path, first_line, last_line)
            lines.extend(coverage.lines())
            payload["member_read_coverage"] = coverage.to_payload()
        return QueryResult.from_lines(lines, payload)

    @staticmethod
    def _format_member_source(
        index: RepositoryQueryIndex,
        source: QuerySourceSnapshot,
        cls_file: str,
        m_line: int,
        include_source: bool,
    ) -> tuple[str, int, str]:
        if include_source:
            start_line, end_line = member_source_span(index.module_source_tree(source), m_line)
            numbered = source.source_text.numbered_lines(start_line, end_line)
            source_snippet = "\n".join(numbered)
            loc_str = (
                f"{cls_file}:{start_line}-{end_line} "
                f"({end_line - start_line + 1} lines)"
            )
            return loc_str, end_line, source_snippet
        return f"{cls_file}:{m_line}", m_line, ""

    @staticmethod
    def _member_signature_lines(owner: QueryClassRecord, name: str) -> list[str]:
        signatures = owner.member_signatures(name)
        if len(signatures) < 2:
            return []
        return [
            f"  declared signatures ({len(signatures)}):",
            *(f"    {signature}" for signature in signatures),
        ]

    @staticmethod
    def _member_signature_payload(owner: QueryClassRecord, name: str) -> dict[str, object]:
        return {"declared_signatures": list(owner.member_signatures(name))}

    @staticmethod
    def _collect_subclass_overrides(
        index: RepositoryQueryIndex,
        owner_cls: QueryClassRecord,
        member_name: str,
    ) -> list[tuple[QueryClassRecord, ClassMemberTuple]]:
        overrides: list[tuple[QueryClassRecord, ClassMemberTuple]] = []
        for sub in index.all_subclasses(owner_cls.fqn):
            entry = sub.member_named(member_name)
            if entry is not None:
                overrides.append((sub, entry))
        overrides.sort(key=lambda item: item[0].fqn)
        return overrides

    @staticmethod
    def _group_member_matches_by_family(
        index: RepositoryQueryIndex,
        direct_matches: Sequence[tuple[QueryClassRecord, ClassMemberTuple, str]],
    ) -> list[
        tuple[
            QueryClassRecord,
            ClassMemberTuple,
            list[tuple[QueryClassRecord, ClassMemberTuple]],
        ]
    ]:
        by_fqn = {
            owner_cls.fqn: (owner_cls, member_row)
            for owner_cls, member_row, _src in direct_matches
        }
        overrides_by_root: dict[
            str, list[tuple[QueryClassRecord, ClassMemberTuple]]
        ] = {}
        for owner_cls, member_row, _src in direct_matches:
            mro = index.c3_mro(owner_cls.fqn)
            root_fqn = owner_cls.fqn
            for anc_fqn in reversed(mro):
                if anc_fqn in by_fqn:
                    root_fqn = anc_fqn
                    break
            overrides_by_root.setdefault(root_fqn, [])
            if owner_cls.fqn != root_fqn:
                overrides_by_root[root_fqn].append((owner_cls, member_row))
        groups: list[
            tuple[
                QueryClassRecord,
                ClassMemberTuple,
                list[tuple[QueryClassRecord, ClassMemberTuple]],
            ]
        ] = []
        for root_fqn in sorted(overrides_by_root):
            root_cls, root_row = by_fqn[root_fqn]
            overrides = sorted(
                overrides_by_root[root_fqn],
                key=lambda item: item[0].fqn,
            )
            groups.append((root_cls, root_row, overrides))
        return groups

    @classmethod
    def _render_member_result(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        requested_cls: QueryClassRecord,
        owner_cls: QueryClassRecord,
        member_row: ClassMemberTuple,
        *,
        source: QuerySourceSnapshot,
        owner_source_path: str = "",
        is_external_owner: bool = False,
        family_overrides: Sequence[tuple[QueryClassRecord, ClassMemberTuple]] = (),
    ) -> QueryResult:
        m_name, m_kind, m_line, m_sig, _m_abs, _m_call = member_row
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        mod_path = owner_source_path or index.module_source_path(owner_cls.owner_module)
        cls_file = mod_path if is_external_owner else index.relpath(mod_path)
        overrides = list(family_overrides)
        if not overrides and not is_external_owner:
            if requested_cls.fqn == owner_cls.fqn:
                overrides = cls._collect_subclass_overrides(index, owner_cls, m_name)
        if subtrees and overrides:
            overrides = [
                (ov_cls, ov_row)
                for ov_cls, ov_row in overrides
                if matches_subtrees(
                    index.relpath(index.module_source_path(ov_cls.owner_module)),
                    subtrees,
                )
            ]

        ref_list = list(
            index.references_to(
                f"{owner_cls.fqn}.{m_name}",
                short_name="",
            )
        )
        seen_refs = set(ref_list)
        extra_ref_fqns: list[str] = []
        if requested_cls.fqn != owner_cls.fqn:
            extra_ref_fqns.append(f"{requested_cls.fqn}.{m_name}")
        for ov_cls, _ov_row in overrides:
            extra_ref_fqns.append(f"{ov_cls.fqn}.{m_name}")
        for target_fqn in extra_ref_fqns:
            for r in index.references_to(target_fqn, short_name=""):
                if r not in seen_refs:
                    seen_refs.add(r)
                    ref_list.append(r)
        if subtrees:
            ref_list = [
                r for r in ref_list if matches_subtrees(index.relpath(r[0]), subtrees)
            ]
        refs = tuple(ref_list)
        direct_keys = {(r[0], r[1]) for r in refs}

        receiver_query = str(args.receiver or "") or requested_cls.fqn
        receiver_label, target_fqns, target_shorts = index.receiver_family_set(
            receiver_query
        )
        receiver_short = receiver_label.rsplit(".", 1)[-1]

        attr_refs: list[tuple[str, int, str, str, str, str, str]] = []
        typed_refs: list[tuple[str, int, str, str, str, str]] = []
        untyped_refs: list[tuple[str, int, str, str, str, str]] = []
        other_typed_refs: list[tuple[str, int, str, str, str, str]] = []
        other_receiver_counts: Counter[str] = Counter()

        for (
            src_path,
            lineno,
            scope,
            mode,
            owner_hint,
            _loop_depth,
            receiver_type,
        ) in index.accesses_by_name(UseAccess).get(m_name, ()):
            if subtrees and not matches_subtrees(index.relpath(src_path), subtrees):
                continue
            if (src_path, lineno) not in direct_keys:
                bucket = index.classify_receiver(
                    receiver_type, target_fqns, target_shorts
                )
                item = (
                    src_path,
                    lineno,
                    scope,
                    mode,
                    owner_hint,
                    receiver_type,
                )
                attr_refs.append((*item, bucket.match_label))
                bucket.record_member_ref(
                    item,
                    typed_refs=typed_refs,
                    untyped_refs=untyped_refs,
                    other_typed_refs=other_typed_refs,
                    other_receiver_counts=other_receiver_counts,
                )
        attr_refs.sort(key=lambda item: (item[0], item[1]))
        typed_refs.sort(key=lambda item: (item[0], item[1]))
        untyped_refs.sort(key=lambda item: (item[0], item[1]))
        other_typed_refs.sort(key=lambda item: (item[0], item[1]))

        prefix = "EXTERNAL MEMBER" if is_external_owner else "MEMBER"
        header = f"{prefix} {owner_cls.fqn}.{m_name} [{m_kind}]"
        if requested_cls.fqn != owner_cls.fqn:
            header = f"{header} (inherited by {requested_cls.fqn})"
        include_source = bool(args.source) or bool(args.all_sources)
        loc_str, end_line, source_snippet = cls._format_member_source(
            index, source, cls_file, m_line, include_source
        )

        limit = args.limit
        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        lines = [
            header,
            f"  loc: {loc_str}",
            f"  sig: {m_sig}",
        ]
        lines.extend(cls._member_signature_lines(owner_cls, m_name))
        if overrides:
            lines.append(f"  overrides in family ({len(overrides)}{scope_note}):")
            shown_ov = limit.take(overrides)
            for ov_cls, ov_row in shown_ov:
                ov_file = index.relpath(index.module_source_path(ov_cls.owner_module))
                lines.append(
                    f"    {ov_cls.fqn}.{ov_row[0]}  [{ov_row[1]}]  "
                    f"({ov_file}:{ov_row[2]})  :: {ov_row[3]}"
                )
            lines.extend(limit.more(len(overrides), "    "))
        lines.append(f"  direct qualified refs ({len(refs)}{scope_note}):")
        shown_direct = limit.take(refs)
        for r in shown_direct:
            lines.append(
                f"    {index.relpath(r[0])}:{r[1]}  in {r[2]}  :: {r[4]}"
            )
        lines.extend(limit.more(len(refs), "    "))
        lines.append(
            f"  attribute refs across repo ({len(attr_refs)} total{scope_note}: "
            f"{len(typed_refs)} typed match [{receiver_short}], "
            f"{len(untyped_refs)} untyped / name-only, "
            f"{len(other_typed_refs)} other typed receivers):"
        )
        typed_only = bool(args.typed_only)
        if typed_refs:
            lines.append(f"    [typed matches: {receiver_short}] ({len(typed_refs)}):")
            shown_typed = limit.take(typed_refs)
            for a_path, a_line, a_scope, a_mode, a_owner, a_recv in shown_typed:
                recv_short = a_recv.rsplit(".", 1)[-1]
                lines.append(
                    f"      {index.relpath(a_path)}:{a_line}  in {a_scope}  "
                    f"({a_owner}.{m_name} : {recv_short}) [{a_mode}]"
                )
            lines.extend(limit.more(len(typed_refs), "      "))
        if untyped_refs and not typed_only:
            lines.append(f"    [untyped / name-only] ({len(untyped_refs)}):")
            shown_untyped = limit.within(10).take(untyped_refs)
            for a_path, a_line, a_scope, a_mode, a_owner, _a_recv in shown_untyped:
                lines.append(
                    f"      {index.relpath(a_path)}:{a_line}  in {a_scope}  "
                    f"({a_owner}.{m_name}) [{a_mode}]"
                )
            lines.extend(ResultLimit.hidden_line(len(untyped_refs), len(shown_untyped), "      "))
        if other_typed_refs and not typed_only:
            top_other = ", ".join(
                f"{name} ({count})"
                for name, count in sorted(
                    other_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[:8]
            )
            extra_other = (
                f" (+{len(other_receiver_counts) - 8} types)"
                if len(other_receiver_counts) > 8
                else ""
            )
            lines.append(
                f"    [other typed receivers] ({len(other_typed_refs)}): {top_other}{extra_other}"
            )
            shown_other = limit.within(10).take(other_typed_refs)
            for a_path, a_line, a_scope, a_mode, a_owner, a_recv in shown_other:
                recv_short = a_recv.rsplit(".", 1)[-1]
                lines.append(
                    f"      {index.relpath(a_path)}:{a_line}  in {a_scope}  "
                    f"({a_owner}.{m_name} : {recv_short}) [{a_mode}]"
                )
            lines.extend(ResultLimit.hidden_line(len(other_typed_refs), len(shown_other), "      "))
        if include_source and source_snippet:
            lines.append("  source:")
            lines.extend(f"  {line}" for line in source_snippet.splitlines())

        if not is_external_owner:
            lines.append("")
            rename_member = RenameMemberArguments.example_command(
                target_file=str(index.module_source_path(owner_cls.owner_module)), target_class=owner_cls.local_qualname,
                member_name=m_name, root=str(index.root),
            )
            rename_parameter = RenameParamArguments.example_command(
                target_file=str(index.module_source_path(owner_cls.owner_module)), target_qualname=f"{owner_cls.local_qualname}.{m_name}",
                root=str(index.root),
            )
            lines.append(f"Next: {rename_member}  |  {rename_parameter}")

        override_payloads: list[dict[str, object]] = []
        shown_override_sources = limit.take(overrides)
        inspector = StaleReferences(index)
        override_source_map: dict[tuple[str, int], tuple[str, SourceMemberReadCoverage]] = {}
        if args.all_sources and shown_override_sources:
            for ov_cls, ov_row in shown_override_sources:
                ov_mod_path = index.module_source_path(ov_cls.owner_module)
                ov_rel = index.relpath(ov_mod_path)
                ov_loc, _ov_end, ov_snippet = cls._format_member_source(
                    index, index.module_source_snapshot(ov_cls.owner_module), ov_rel, ov_row[2], True
                )
                if ov_snippet:
                    coverage = inspector.source_coverage(ov_mod_path, ov_row[2], _ov_end)
                    override_source_map[(ov_cls.fqn, ov_row[2])] = (ov_snippet, coverage)
                    lines.append(
                        f"  override source {ov_cls.fqn}.{ov_row[0]} ({ov_loc}):"
                    )
                    lines.extend(f"  {line}" for line in ov_snippet.splitlines())
                    lines.extend(coverage.lines())

        for ov_cls, ov_row in overrides:
            ov_entry: dict[str, object] = {
                "fqn": f"{ov_cls.fqn}.{ov_row[0]}",
                "kind": ov_row[1],
                "file": index.relpath(index.module_source_path(ov_cls.owner_module)),
                "line": ov_row[2],
                "signature": ov_row[3],
            }
            shown_source = override_source_map.get((ov_cls.fqn, ov_row[2]))
            if shown_source is not None:
                ov_src, coverage = shown_source
                ov_entry["source"] = ov_src
                ov_entry["member_read_coverage"] = coverage.to_payload()
            override_payloads.append(ov_entry)

        def _attr_json(
            rows: Sequence[tuple[str, int, str, str, str, str]],
        ) -> list[dict[str, object]]:
            return [
                {
                    "file": index.relpath(a[0]),
                    "line": a[1],
                    "scope": a[2],
                    "mode": a[3],
                    "owner_hint": a[4],
                    "receiver_type": a[5],
                }
                for a in rows
            ]

        payload: dict[str, object] = {
            "fqn": f"{owner_cls.fqn}.{m_name}",
            "kind": m_kind,
            "external_owner": is_external_owner,
            **cls._member_signature_payload(owner_cls, m_name),
            "file": cls_file,
            "line": m_line,
            "end_line": end_line,
            "signature": m_sig,
            "in_subtrees": list(subtrees),
            "receiver_filter": receiver_label,
            "overrides": override_payloads,
            "references": [
                {
                    "file": index.relpath(r[0]),
                    "line": r[1],
                    "scope": r[2],
                    "role": r[3],
                    "expr": r[4],
                }
                for r in refs
            ],
            "attribute_references": [
                {
                    "file": index.relpath(a[0]),
                    "line": a[1],
                    "scope": a[2],
                    "mode": a[3],
                    "owner_hint": a[4],
                    "receiver_type": a[5],
                    "receiver_match": a[6],
                }
                for a in attr_refs
            ],
            "typed_attribute_references": _attr_json(typed_refs),
            "untyped_attribute_references": _attr_json(untyped_refs),
            "other_typed_attribute_references": _attr_json(other_typed_refs),
            "other_receiver_counts": dict(
                sorted(other_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        }
        if requested_cls.fqn != owner_cls.fqn:
            payload["inherited_by"] = requested_cls.fqn
        if include_source:
            payload["source"] = source_snippet
        return cls._source_result(
            inspector, include_source, mod_path, m_line, end_line, lines, payload,
        )

    @classmethod
    def _render_external_member_result(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        requested_ext_cls: QueryClassRecord,
        owner_ext_cls: QueryClassRecord,
        member_row: ClassMemberTuple,
        owner_source_path: str,
        *,
        family_overrides: Sequence[tuple[QueryClassRecord, ClassMemberTuple]] = (),
    ) -> QueryResult:
        m_name, m_kind, m_line, m_sig, _m_abs, _m_call = member_row
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        repo_subs = index.repo_subclasses_of_external_base(requested_ext_cls)
        overrides = list(family_overrides)
        if subtrees and overrides:
            overrides = [
                (ov_cls, ov_row)
                for ov_cls, ov_row in overrides
                if matches_subtrees(
                    index.relpath(index.module_source_path(ov_cls.owner_module)),
                    subtrees,
                )
            ]
        receiver_query = str(args.receiver or "")
        receiver_filter_data = (
            index.receiver_family_set(receiver_query) if receiver_query else None
        )

        # Build lookup of call expressions by (source_path, lineno) for this member name.
        call_expr_by_site: dict[tuple[str, int], str] = {}
        calls_by_path = index.call_sites_by_path
        for mod in index.modules:
            for callee_leaf, _dotted, lineno, _scope, _depth, expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if callee_leaf == m_name:
                    call_expr_by_site[(mod.source_path, lineno)] = expr

        sites_by_family: dict[str, list[tuple[str, int, str, str, str, str]]] = defaultdict(
            list
        )
        excluded_counter = [0]
        seen_sites: set[tuple[str, int, str]] = set()
        for (
            src_path,
            lineno,
            scope,
            mode,
            owner_hint,
            _loop_depth,
            receiver_type,
        ) in index.accesses_by_name(UseAccess).get(m_name, ()):
            if subtrees and not matches_subtrees(index.relpath(src_path), subtrees):
                continue
            bucket: type[_ReceiverClassification] = _TypedMatchReceiver
            if receiver_filter_data is not None:
                _label, target_fqns, target_shorts = receiver_filter_data
                bucket = index.classify_receiver(
                    receiver_type, target_fqns, target_shorts
                )
            bucket.record_external_site(
                src_path=src_path,
                lineno=lineno,
                scope=scope,
                mode=mode,
                owner_hint=owner_hint,
                receiver_type=receiver_type,
                m_name=m_name,
                ext_base_short=requested_ext_cls.short_name,
                index=index,
                seen_sites=seen_sites,
                call_expr_by_site=call_expr_by_site,
                sites_by_family=sites_by_family,
                excluded_counter=excluded_counter,
            )
        excluded_other = excluded_counter[0]

        ordered_families = sorted(
            sites_by_family.items(),
            key=lambda kv: (kv[0] == "<untyped>", -len(kv[1]), kv[0]),
        )
        total_sites = sum(len(rows) for _fam, rows in ordered_families)
        untyped_sites = len(sites_by_family.get("<untyped>", ()))
        typed_family_count = sum(1 for fam, _rows in ordered_families if fam != "<untyped>")

        header = f"EXTERNAL MEMBER {owner_ext_cls.fqn}.{m_name} [{m_kind}]"
        if requested_ext_cls.fqn != owner_ext_cls.fqn:
            header = f"{header} (inherited by {requested_ext_cls.fqn})"
        loc_str, end_line, source_snippet = cls._format_member_source(
            index, index.external_module_source_snapshot(owner_ext_cls.owner_module),
            owner_source_path, m_line, bool(args.source)
        )

        limit = args.limit
        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        lines = [
            header,
            f"  loc: {loc_str}",
            f"  sig: {m_sig}",
            f"  repo subclasses of {requested_ext_cls.short_name}: {len(repo_subs)}",
        ]
        lines.extend(cls._member_signature_lines(owner_ext_cls, m_name))
        if overrides:
            lines.append(f"  overrides in family ({len(overrides)}{scope_note}):")
            shown_ov = limit.take(overrides)
            for ov_cls, ov_row in shown_ov:
                ov_file = index.relpath(index.module_source_path(ov_cls.owner_module))
                lines.append(
                    f"    {ov_cls.fqn}.{ov_row[0]}  [{ov_row[1]}]  "
                    f"({ov_file}:{ov_row[2]})  :: {ov_row[3]}"
                )
            lines.extend(limit.more(len(overrides), "    "))
        filter_note = (
            f", filtered receiver={receiver_query!r}, excluded_other_typed={excluded_other}"
            if receiver_query
            else ""
        )
        lines.append(
            f"  sites by receiver family ({total_sites} total{scope_note} across "
            f"{typed_family_count} typed families, {untyped_sites} untyped{filter_note}):"
        )
        shown = 0
        for fam_key, fam_rows in ordered_families:
            fam_rows.sort(key=lambda item: (item[0], item[1]))
            fam_label = fam_key if fam_key == "<untyped>" else fam_key.rsplit(".", 1)[-1]
            lines.append(f"    {fam_label} ({len(fam_rows)})  [{fam_key}]:")
            for s_path, s_line, s_scope, s_mode, s_expr, _s_recv in fam_rows:
                if limit.full(shown):
                    break
                lines.append(
                    f"      {index.relpath(s_path)}:{s_line}  in {s_scope}  "
                    f":: {s_expr} [{s_mode}]"
                )
                shown += 1
            if limit.full(shown):
                break
        lines.extend(ResultLimit.hidden_line(total_sites, shown, "    "))
        if args.source and source_snippet:
            lines.append("  source:")
            lines.extend(f"  {line}" for line in source_snippet.splitlines())

        payload: dict[str, object] = {
            "fqn": f"{owner_ext_cls.fqn}.{m_name}",
            "kind": m_kind,
            "external_owner": True,
            **cls._member_signature_payload(owner_ext_cls, m_name),
            "file": owner_source_path,
            "line": m_line,
            "end_line": end_line,
            "signature": m_sig,
            "in_subtrees": list(subtrees),
            "repo_subclass_count": len(repo_subs),
            "overrides": [
                {
                    "fqn": f"{ov_cls.fqn}.{ov_row[0]}",
                    "kind": ov_row[1],
                    "file": index.relpath(index.module_source_path(ov_cls.owner_module)),
                    "line": ov_row[2],
                    "signature": ov_row[3],
                }
                for ov_cls, ov_row in overrides
            ],
            "total_sites": total_sites,
            "untyped_site_count": untyped_sites,
            "sites_by_receiver_family": {
                fam_key: [
                    {
                        "file": index.relpath(r[0]),
                        "line": r[1],
                        "scope": r[2],
                        "mode": r[3],
                        "expr": r[4],
                        "receiver_type": r[5],
                    }
                    for r in fam_rows
                ]
                for fam_key, fam_rows in ordered_families
            },
        }
        if requested_ext_cls.fqn != owner_ext_cls.fqn:
            payload["inherited_by"] = requested_ext_cls.fqn
        if args.source:
            payload["source"] = source_snippet
        return cls._source_result(
            StaleReferences(index), args.source, owner_source_path, m_line, end_line, lines, payload,
        )

    @staticmethod
    def _resolve_mro_member(
        index: RepositoryQueryIndex,
        requested_cls: QueryClassRecord,
        member_name: str,
    ) -> tuple[QueryClassRecord, ClassMemberTuple] | None:
        for mro_fqn in index.c3_mro(requested_cls.fqn):
            mro_cls = index.classes_by_fqn.get(mro_fqn)
            if mro_cls is None:
                continue
            entry = mro_cls.member_named(member_name)
            if entry is not None:
                return mro_cls, entry
        return None

    @classmethod
    def _ambiguous_members_result(
        cls,
        index: RepositoryQueryIndex,
        target: str,
        matches: Sequence[tuple[QueryClassRecord, ClassMemberTuple, str]],
    ) -> QueryResult:
        repo_matches = [item for item in matches if not item[2]]
        ext_matches = [item for item in matches if item[2]]
        lines = [f"Multiple class members match {target!r}; qualify with Class.member:"]
        ambiguous_items: list[dict[str, object]] = []
        for root_cls, root_row, overrides in cls._group_member_matches_by_family(
            index, repo_matches
        ):
            m_name, m_kind, m_line, _m_sig, _m_abs, _m_call = root_row
            rel_file = index.relpath(index.module_source_path(root_cls.owner_module))
            fqn = f"{root_cls.fqn}.{m_name}"
            override_note = ""
            if overrides:
                preview = ", ".join(ov_cls.short_name for ov_cls, _row in overrides[:4])
                extra = f", +{len(overrides) - 4}" if len(overrides) > 4 else ""
                override_note = f"  (+{len(overrides)} overrides: {preview}{extra})"
            lines.append(f"  {fqn}  [{m_kind}]  ({rel_file}:{m_line}){override_note}")
            ambiguous_items.append(
                {
                    "fqn": fqn,
                    "kind": m_kind,
                    "file": rel_file,
                    "line": m_line,
                    "override_count": len(overrides),
                    "overrides": [
                        f"{ov_cls.fqn}.{ov_row[0]}" for ov_cls, ov_row in overrides
                    ],
                }
            )
        for owner_cls, member_row, src_override in ext_matches:
            m_name, m_kind, m_line, _m_sig, _m_abs, _m_call = member_row
            fqn = f"{owner_cls.fqn}.{m_name}"
            lines.append(f"  {fqn}  [{m_kind}]  ({src_override}:{m_line}) [external]")
            ambiguous_items.append(
                {
                    "fqn": fqn,
                    "kind": m_kind,
                    "file": src_override,
                    "line": m_line,
                    "external": True,
                }
            )
        return QueryResult.from_lines(lines, {"ambiguous": ambiguous_items}, exit_code=2)

    @classmethod
    def _execute_method_fallback(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        if "." in target_name:
            cls_query, method_name = target_name.rsplit(".", 1)
            cls_matches = index.find_classes(cls_query)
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
            resolved: list[
                tuple[QueryClassRecord, QueryClassRecord, ClassMemberTuple, str, bool, QuerySourceSnapshot]
            ] = []
            seen_owners: set[tuple[str, str]] = set()
            for requested_cls in cls_matches:
                hit = cls._resolve_mro_member(index, requested_cls, method_name)
                if hit is not None:
                    owner_cls, member_row = hit
                    key = (owner_cls.fqn, member_row[0])
                    if key not in seen_owners:
                        seen_owners.add(key)
                        resolved.append(
                            (requested_cls, owner_cls, member_row, "", False,
                             index.module_source_snapshot(owner_cls.owner_module))
                        )
                    continue
                ext_hit = index.resolve_external_mro_member(requested_cls, method_name)
                if ext_hit is not None:
                    ext_owner, member_row, ext_src = ext_hit
                    key = (ext_owner.fqn, member_row[0])
                    if key not in seen_owners:
                        seen_owners.add(key)
                        resolved.append(
                            (requested_cls, ext_owner, member_row, ext_src, True,
                             index.external_module_source_snapshot(ext_owner.owner_module))
                        )
            if len(resolved) == 1:
                requested_cls, owner_cls, member_row, ext_src, is_ext, source = resolved[0]
                return cls._render_member_result(
                    index,
                    args,
                    requested_cls,
                    owner_cls,
                    member_row,
                    source=source,
                    owner_source_path=ext_src,
                    is_external_owner=is_ext,
                )
            if len(resolved) > 1:
                return cls._ambiguous_members_result(
                    index,
                    target_name,
                    [
                        (owner_cls, member_row, ext_src)
                        for _req, owner_cls, member_row, ext_src, _is_ext, _source in resolved
                    ],
                )

            ext_cls_matches = index.find_external_classes(cls_query)
            ext_resolved: list[
                tuple[QueryClassRecord, QueryClassRecord, ClassMemberTuple, str]
            ] = []
            seen_ext: set[tuple[str, str]] = set()
            for req_ext, _req_src in ext_cls_matches:
                for anc_ext, anc_src in index.external_mro(req_ext.fqn):
                    member_row = anc_ext.member_named(method_name)
                    if member_row is not None:
                        key = (anc_ext.fqn, member_row[0])
                        if key not in seen_ext:
                            seen_ext.add(key)
                            ext_resolved.append(
                                (req_ext, anc_ext, member_row, anc_src)
                            )
                    if ext_resolved and ext_resolved[-1][0].fqn == req_ext.fqn:
                        break
            if len(ext_resolved) == 1:
                req_ext, owner_ext, member_row, ext_src = ext_resolved[0]
                return cls._render_external_member_result(
                    index, args, req_ext, owner_ext, member_row, ext_src
                )
            if len(ext_resolved) > 1:
                return cls._ambiguous_members_result(
                    index,
                    target_name,
                    [
                        (owner_ext, member_row, ext_src)
                        for _req, owner_ext, member_row, ext_src in ext_resolved
                    ],
                )

            return QueryResult.not_found(
                "symbol",
                target_name,
                index.root,
                suggestions=index.suggest_symbols(target_name),
            )

        member_name = target_name
        direct_matches: list[tuple[QueryClassRecord, ClassMemberTuple, str]] = []
        for owner_cls in sorted(
            index.classes_by_fqn.values(), key=lambda c: c.fqn
        ):
            entry = owner_cls.member_named(member_name)
            if entry is not None:
                direct_matches.append((owner_cls, entry, ""))
        if subtrees and len(direct_matches) > 1:
            scoped_direct = [
                item
                for item in direct_matches
                if matches_subtrees(
                    index.relpath(index.module_source_path(item[0].owner_module)),
                    subtrees,
                )
            ]
            if scoped_direct:
                direct_matches = scoped_direct

        ext_matches: list[tuple[QueryClassRecord, ClassMemberTuple, str]] = []
        seen_ext_fqns: set[str] = set()
        for ext_cls, ext_src in sorted(
            index.external_base_classes.values(), key=lambda item: item[0].fqn
        ):
            if ext_cls.fqn in seen_ext_fqns:
                continue
            seen_ext_fqns.add(ext_cls.fqn)
            entry = ext_cls.member_named(member_name)
            if entry is not None:
                ext_matches.append((ext_cls, entry, ext_src))

        if direct_matches and not ext_matches:
            family_groups = cls._group_member_matches_by_family(index, direct_matches)
            if len(family_groups) == 1:
                root_cls, root_row, overrides = family_groups[0]
                return cls._render_member_result(
                    index,
                    args,
                    root_cls,
                    root_cls,
                    root_row,
                    source=index.module_source_snapshot(root_cls.owner_module),
                    family_overrides=overrides,
                )
        if len(ext_matches) == 1:
            ext_cls, member_row, ext_src = ext_matches[0]
            if not direct_matches:
                return cls._render_external_member_result(
                    index, args, ext_cls, ext_cls, member_row, ext_src
                )
            repo_sub_fqns = {
                sub.fqn for sub in index.repo_subclasses_of_external_base(ext_cls)
            }
            if all(
                owner_cls.fqn in repo_sub_fqns
                for owner_cls, _row, _src in direct_matches
            ):
                return cls._render_external_member_result(
                    index,
                    args,
                    ext_cls,
                    ext_cls,
                    member_row,
                    ext_src,
                    family_overrides=[
                        (owner_cls, row) for owner_cls, row, _src in direct_matches
                    ],
                )
        combined = [*direct_matches, *ext_matches]
        if combined:
            return cls._ambiguous_members_result(index, target_name, combined)

        return QueryResult.not_found(
            "symbol",
            target_name,
            index.root,
            suggestions=index.suggest_symbols(target_name),
        )


class FieldQueryVerb(_BatchTargetQueryVerb):
    verb_name = "field"
    help_text = (
        "Indexed attribute declarations, writes, and reads; "
        "constructor-keyword caller coverage unproved"
    )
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

        payload: dict[str, object] = {
            "field": field_name,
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


class FamilyKeysQueryVerb(_BatchTargetQueryVerb):
    verb_name = "family-keys"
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
