"""Structure and symbol lookup verbs for `nra query` (`mro`, `symbol`, `field`, `family-keys`)."""

from __future__ import annotations

import argparse
import dataclasses
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from nominal_refactor_advisor.product_flow import CompactDescriptorAccess
from nominal_refactor_advisor.query_stale_references import (
    SourceMemberReadCoverage,
    StaleReferences,
)
from nominal_refactor_advisor.value_expression import LexicalValueReference

from nominal_refactor_advisor.query_syntax import QuerySourceSnapshot


from nominal_refactor_advisor.codemod_arguments import (
    RenameMemberArguments,
    RenameParamArguments,
)
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_fast_absent import ABSENT_SYMBOL_PRECHECK
from nominal_refactor_advisor.query_index import (
    QueryResult,
    RepositoryQueryIndex,
    _ReceiverClassification,
    _TypedMatchReceiver,
)
from nominal_refactor_advisor.query_records import (
    UseAccess,
    ClassMemberTuple,
    DataclassFieldTuple,
    QueryClassRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import _BatchTargetQueryVerb
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty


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

    constructor_requiredness = ConstantProperty[str]('unproved')

    requiredness_reason = ConstantProperty[str]('indexed field values are not a constructor signature')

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


class SymbolQueryVerb(_BatchTargetQueryVerb):
    verb_name = "symbol"
    fast_absent_precheck = ABSENT_SYMBOL_PRECHECK
    help_text = (
        "Declaration (including nested functions), class bases, record fields, "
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
            if index.is_module_namespace(target_name.rpartition(".")[0]):
                refs = index.references_to(target_name, short_name="")
                if refs:
                    return cls._referenced_symbol_result(index, target_name, args, refs)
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
                sym.source_start_line, sym.stop_line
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
            StaleReferences(index), args.source, mod_path, sym.source_start_line, sym.stop_line, lines, payload,
        )

    @staticmethod
    def _referenced_symbol_result(
        index: RepositoryQueryIndex,
        target: str,
        args: argparse.Namespace,
        refs: Sequence[tuple[str, int, str, str, str]],
    ) -> QueryResult:
        """Expose resolved external uses without inventing a local declaration."""
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        refs = tuple(ref for ref in refs if matches_subtrees(index.relpath(ref[0]), subtrees))
        lines = [
            f"REFERENCED SYMBOL {target} (no declaration in indexed roots)",
            f"  resolved references ({len(refs)}):",
        ]
        shown = args.limit.take(refs)
        source_lines: list[str] = []
        for path, line, scope, role, expr in shown:
            location = f"{index.relpath(path)}:{line}"
            lines.append(f"    {location} in {scope} [{role}] :: {expr}")
            if args.source:
                module = index.modules_by_source_path[Path(path)]
                snapshot = index.module_source_snapshot(module.import_name)
                snippet = snapshot.source_text.numbered_lines(line, line)
                source_lines.append(f"  {location}")
                source_lines.extend(f"    {text}" for text in snippet)
        lines.extend(args.limit.more(len(refs), "    "))
        payload: dict[str, object] = {
            "fqn": target,
            "kind": "referenced_symbol",
            "in_subtrees": list(subtrees),
            "references": [
                {"file": index.relpath(path), "line": line, "scope": scope, "role": role, "expr": expr}
                for path, line, scope, role, expr in refs
            ],
        }
        if args.source:
            lines.append("  source (indexed use sites; declaration is outside these roots):")
            lines.extend(source_lines)
            payload["source"] = "\n".join(source_lines)
        return QueryResult.from_lines(lines, payload)

    @staticmethod
    def _callee_self_mutations(
        index: RepositoryQueryIndex,
        owner_cls_fqn: str,
        method_name: str,
    ) -> tuple[str, ...]:
        found = index.method_owner(owner_cls_fqn, method_name)
        if found is None:
            return ()
        owner_cls, _member = found
        owner_mod = None
        prefix = owner_cls.fqn
        while "." in prefix:
            prefix = prefix.rsplit(".", 1)[0]
            owner_mod = index.modules_by_name.get(prefix)
            if owner_mod is not None:
                break
        if owner_mod is None:
            return ()
        target_scope = f"{owner_cls.fqn}.{method_name}"
        mutated: set[str] = set()
        for name, _line, scope, mode, hint, _loop, _recv, _chain in index.field_accesses_by_path.get(
            owner_mod.source_path, ()
        ):
            if mode != "write" or hint != "self":
                continue
            if scope == target_scope:
                mutated.add(name)
        return tuple(sorted(mutated))

    @classmethod
    def _source_callee_effects(
        cls,
        index: RepositoryQueryIndex,
        path: str,
        first_line: int,
        last_line: int,
    ) -> tuple[list[str], list[dict[str, object]]]:
        rel = index.relpath(path)
        accesses_by_line_name: dict[tuple[int, str], str] = {}
        for site in index.field_accesses_by_path.get(path, ()):
            name, line = site[0], site[1]
            if first_line <= line <= last_line:
                recv = index.resolve_access_receiver(site)
                if recv in index.classes_by_fqn:
                    accesses_by_line_name[(line, name)] = recv
        seen: set[tuple[int, str]] = set()
        entries: list[dict[str, object]] = []
        effect_lines: list[str] = []
        for callee_leaf, dotted, line, _scope, _depth, expr in index.call_sites_by_path.get(path, ()):
            if not (first_line <= line <= last_line):
                continue
            key = (line, expr)
            if key in seen:
                continue
            produces = ""
            mutates: tuple[str, ...] = ()
            direct_classes = index.classes_by_short_name.get(callee_leaf, ())
            if len(direct_classes) == 1 and "." not in dotted:
                produces = direct_classes[0].fqn
            else:
                receiver = accesses_by_line_name.get((line, callee_leaf), "")
                if not receiver and "." in dotted:
                    owner_tail = dotted.rsplit(".", 1)[0].rsplit(".", 1)[-1]
                    owner_matches = index.classes_by_short_name.get(owner_tail, ())
                    if len(owner_matches) == 1:
                        receiver = owner_matches[0].fqn
                if receiver in index.classes_by_fqn:
                    ret_type = index.class_member_types(receiver).get(callee_leaf, ("", ""))[0]
                    if ret_type in index.classes_by_fqn:
                        produces = ret_type
                    mutates = cls._callee_self_mutations(index, receiver, callee_leaf)
            if not produces and not mutates:
                continue
            seen.add(key)
            parts: list[str] = []
            if produces:
                parts.append(f"produces {produces.rsplit('.', 1)[-1]}")
            if mutates:
                parts.append(f"mutates self.{', self.'.join(mutates[:4])}")
            effect_lines.append(f"    {rel}:{line} {expr} -> {'; '.join(parts)}")
            entries.append(
                {
                    "location": f"{rel}:{line}",
                    "expr": expr,
                    "callee": dotted or callee_leaf,
                    "produces": produces,
                    "mutates_self": list(mutates),
                }
            )
            if len(entries) >= 20:
                break
        if not effect_lines:
            return [], []
        header = [f"  callee effects ({len(entries)} repo call(s)):"]
        return header + effect_lines, entries

    @classmethod
    def _source_result(
        cls,
        inspector: StaleReferences, include_source: bool,
        path: str, first_line: int, last_line: int,
        lines: list[str], payload: dict[str, object],
    ) -> QueryResult:
        if include_source:
            payload["source_start_line"] = first_line
            coverage = inspector.source_coverage(path, first_line, last_line)
            lines.extend(coverage.lines())
            payload["member_read_coverage"] = coverage.to_payload()
            effect_lines, effect_entries = cls._source_callee_effects(
                inspector.index, path, first_line, last_line,
            )
            if effect_lines:
                lines.extend(effect_lines)
                payload["callee_effects"] = effect_entries
        return QueryResult.from_lines(lines, payload)

    @staticmethod
    def _format_member_source(
        index: RepositoryQueryIndex,
        source: QuerySourceSnapshot,
        cls_file: str,
        m_line: int,
        include_source: bool,
    ) -> tuple[str, int, int, str]:
        if include_source:
            start_line, end_line = index.member_source_span(source, m_line)
            numbered = source.source_text.numbered_lines(start_line, end_line)
            source_snippet = "\n".join(numbered)
            loc_str = (
                f"{cls_file}:{start_line}-{end_line} "
                f"({end_line - start_line + 1} lines)"
            )
            return loc_str, start_line, end_line, source_snippet
        return f"{cls_file}:{m_line}", m_line, m_line, ""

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
        loc_str, source_start_line, end_line, source_snippet = cls._format_member_source(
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
        override_source_map: dict[tuple[str, int], tuple[str, int, SourceMemberReadCoverage]] = {}
        if args.all_sources and shown_override_sources:
            for ov_cls, ov_row in shown_override_sources:
                ov_mod_path = index.module_source_path(ov_cls.owner_module)
                ov_rel = index.relpath(ov_mod_path)
                ov_loc, ov_start, ov_end, ov_snippet = cls._format_member_source(
                    index, index.module_source_snapshot(ov_cls.owner_module), ov_rel, ov_row[2], True
                )
                if ov_snippet:
                    coverage = inspector.source_coverage(ov_mod_path, ov_start, ov_end)
                    override_source_map[(ov_cls.fqn, ov_row[2])] = (ov_snippet, ov_start, coverage)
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
                ov_src, ov_start, coverage = shown_source
                ov_entry["source"] = ov_src
                ov_entry["source_start_line"] = ov_start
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
            inspector, include_source, mod_path, source_start_line, end_line, lines, payload,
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
        loc_str, source_start_line, end_line, source_snippet = cls._format_member_source(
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
            StaleReferences(index), args.source, owner_source_path, source_start_line, end_line, lines, payload,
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
                    ext_member_row = anc_ext.member_named(method_name)
                    if ext_member_row is not None:
                        key = (anc_ext.fqn, ext_member_row[0])
                        if key not in seen_ext:
                            seen_ext.add(key)
                            ext_resolved.append(
                                (req_ext, anc_ext, ext_member_row, anc_src)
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
