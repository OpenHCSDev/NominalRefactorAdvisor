from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_root import has_root, reject_directory_as_target
from nominal_refactor_advisor.query_records import (
    ReadAccess,
    ResolvedFieldAccessTuple,
    UseAccess,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import SubtreeScoped


@dataclass(frozen=True)
class _QualifiedReferenceTarget:
    """A module-qualified target whose uses require resolved binding evidence."""

    token: str
    head: str
    member: str

    @classmethod
    def parse(cls, index: RepositoryQueryIndex, token: str) -> _QualifiedReferenceTarget:
        head, _, member = token.rpartition(".")
        if index.is_module_namespace(head):
            return cls(token, head, member)
        return _TypedMemberTarget.parse(index, token)

    def matches_spelling(self, full_chain: str) -> bool:
        return False

    def receiver_reads(self, index: RepositoryQueryIndex) -> Sequence[ResolvedFieldAccessTuple]:
        return ()

    def admits_receiver(self, index: RepositoryQueryIndex, receiver_fqn: str) -> bool:
        return False

    def scope_text(self) -> str:
        return ""


@dataclass(frozen=True)
class _TypedMemberTarget(_QualifiedReferenceTarget):
    """A dotted `Class.member` call target, matched through resolved receiver types.

    `x.member(...)` counts when `x`'s resolved type has `Class` in its MRO, so a call made
    through an annotated parameter, an `X | None`, a `type[X]` or a factory-returned local is
    found even though its source text never spells `Class`.
    """

    class_fqn: str
    scope_note: str

    @classmethod
    def parse(cls, index: RepositoryQueryIndex, token: str) -> _TypedMemberTarget:
        head, _, member = token.rpartition(".")
        matches = index.find_classes(head)
        if len(matches) == 1:
            return cls(token, head, member, matches[0].fqn, "")
        if matches:
            names = ", ".join(sorted(match.fqn for match in matches)[:4])
            return cls(
                token,
                head,
                member,
                "",
                f"{head} names {len(matches)} classes here ({names}); only receivers typed "
                "exactly as one of them are matched",
            )
        return cls(
            token,
            head,
            member,
            "",
            f"scope: this repo only. {head} is declared outside {index.root}: receivers typed "
            f"{head} are matched, but subclasses and callers in other repos are not seen",
        )

    def matches_spelling(self, full_chain: str) -> bool:
        return full_chain == self.token or full_chain.endswith(f".{self.token}")

    def receiver_reads(self, index: RepositoryQueryIndex) -> Sequence[ResolvedFieldAccessTuple]:
        return index.accesses_by_name(ReadAccess).get(self.member, ())

    def scope_text(self) -> str:
        return self.scope_note

    def admits_receiver(self, index: RepositoryQueryIndex, receiver_fqn: str) -> bool:
        if self.class_fqn:
            return self.class_fqn in index.c3_mro(receiver_fqn)
        return receiver_fqn == self.head or receiver_fqn.endswith(f".{self.head}")


class CallsQueryVerb(SubtreeScoped):
    verb_name = "calls"
    help_text = (
        "Cross-repo call sites (including external/tensor methods) & dotted attribute "
        "probes with loop-depth ranking"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help=(
                "Comma-separated call/method names or dotted attribute probes "
                "(e.g. item,tolist,nonzero,cpu or config.hidden_size,config.num_hidden_layers)"
            ),
        )
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict results to relative file/directory prefix (repeatable)")
        parser.add_argument(
            "--in-loop",
            action="store_true",
            help="Only show sites inside for/async for/while/comprehension loops",
        )
        ResultLimit.add_argument(parser, default=80, what="Max matching sites")

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        if not has_root(args.root, args.root_override):
            reject_directory_as_target(cls.verb_name, str(args.target))
        return super().resolve_root(args)

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        if not targets:
            raise ValueError("Verb 'calls' requires at least one call target")
        return [cls.verb_name, ",".join(targets), root]

    @classmethod
    def target_tokens(cls, args: argparse.Namespace) -> tuple[str, ...]:
        return tuple(part.strip() for part in args.target.split(",") if part.strip())

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        targets = tuple(
            dict.fromkeys(part.strip() for part in args.target.split(",") if part.strip())
        )
        if not targets:
            return QueryResult.not_found("call target", args.target, index.root)

        bare_targets = frozenset(tok for tok in targets if "." not in tok)
        dotted_targets = tuple(
            _QualifiedReferenceTarget.parse(index, token)
            for token in targets if "." in token
        )
        resolved_calls: dict[tuple[str, int, str, str], str] = {}
        for target in dotted_targets:
            for path, line, scope, role, expr in index.references_to(target.token, short_name=""):
                if role == "call":
                    resolved_calls.setdefault((path, line, scope, expr), target.token)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)

        hits: list[tuple[str, int, str, str, str, int, str]] = []
        called_dotted_keys: set[tuple[str, int, str]] = set()
        calls_by_path = index.call_sites_by_path
        fields_by_path = index.accesses_by_path(UseAccess) if dotted_targets else {}

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if not matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, callee_dotted, lineno, scope, loop_depth, expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if in_loop_only and loop_depth <= 0:
                    continue
                matched_target = ""
                if callee_leaf in bare_targets:
                    matched_target = callee_leaf
                else:
                    matched_target = resolved_calls.get((mod.source_path, lineno, scope, expr), "")
                    if not matched_target:
                        for target in dotted_targets:
                            if target.matches_spelling(callee_dotted):
                                matched_target = target.token
                                break
                    if matched_target:
                        called_dotted_keys.add((rel_path, lineno, callee_dotted))
                if matched_target:
                    hits.append(
                        (rel_path, lineno, scope, matched_target, "call", loop_depth, expr)
                    )

            if dotted_targets:
                for (
                    fname,
                    lineno,
                    scope,
                    mode,
                    owner_hint,
                    loop_depth,
                    _receiver_type,
                    _receiver_chain,
                ) in fields_by_path.get(mod.source_path, ()):
                    if in_loop_only and loop_depth <= 0:
                        continue
                    full_chain = f"{owner_hint}.{fname}"
                    if (rel_path, lineno, full_chain) in called_dotted_keys:
                        continue
                    for target in dotted_targets:
                        if target.matches_spelling(full_chain):
                            hits.append(
                                (
                                    rel_path,
                                    lineno,
                                    scope,
                                    target.token,
                                    f"attr:{mode}",
                                    loop_depth,
                                    full_chain,
                                )
                            )
                            break

        typed_targets = dotted_targets
        hit_sites = {(item[0], item[1], item[3]) for item in hits}
        unresolved_receivers: dict[str, int] = {}
        for typed in typed_targets:
            unresolved = 0
            for (
                src_path,
                lineno,
                scope,
                mode,
                owner_hint,
                loop_depth,
                receiver_fqn,
            ) in typed.receiver_reads(index):
                rel_path = index.relpath(src_path)
                if not matches_subtrees(rel_path, subtrees):
                    continue
                if in_loop_only and loop_depth <= 0:
                    continue
                if not receiver_fqn:
                    unresolved += 1
                    continue
                if (rel_path, lineno, typed.token) in hit_sites:
                    continue
                if typed.admits_receiver(index, receiver_fqn):
                    hit_sites.add((rel_path, lineno, typed.token))
                    hits.append(
                        (
                            rel_path,
                            lineno,
                            scope,
                            typed.token,
                            f"typed:{receiver_fqn.rsplit('.', 1)[-1]} as {typed.token}",
                            loop_depth,
                            f"{owner_hint}.{typed.member}",
                        )
                    )
            unresolved_receivers[typed.token] = unresolved

        hits.sort(key=lambda item: (-item[5], item[0], item[1], item[3], item[6]))
        in_loop_count = sum(1 for item in hits if item[5] > 0)
        counts_by_target: dict[str, int] = {tok: 0 for tok in targets}
        for item in hits:
            counts_by_target[item[3]] = counts_by_target.get(item[3], 0) + 1

        breakdown = ", ".join(f"{tok}={counts_by_target[tok]}" for tok in targets)
        scope_note = f" --in {','.join(subtrees)}" if subtrees else ""
        loop_note = " --in-loop" if in_loop_only else ""
        lines = [
            f"CALLS {','.join(targets)!r} in {index.root}{scope_note}{loop_note} "
            f"({len(hits)} sites, {in_loop_count} in-loop; {breakdown})"
        ]
        for typed in typed_targets:
            if note := typed.scope_text():
                lines.append(f"  {typed.token}: {note}")
            if unresolved_receivers.get(typed.token):
                lines.append(
                    f"  {typed.token}: unresolved receivers: {unresolved_receivers[typed.token]} "
                    f"untyped `x.{typed.member}` reads not attributed to any class"
                )
        limit = args.limit
        shown = limit.take(hits)
        for rel_path, lineno, scope, matched_target, kind, loop_depth, expr in shown:
            loop_tag = f"[loop={loop_depth}]"
            lines.append(
                f"  {loop_tag:<8s} {rel_path}:{lineno}  in {scope}  :: {expr}  [{kind}]"
            )
        lines.extend(limit.more(len(hits), "  "))

        return QueryResult.from_lines(
            lines,
            {
                "targets": list(targets),
                "in_subtrees": list(subtrees),
                "in_loop_only": in_loop_only,
                "total": len(hits),
                "in_loop_count": in_loop_count,
                "counts_by_target": counts_by_target,
                "unresolved_receivers": unresolved_receivers,
                "scope_notes": {
                    typed.token: note
                    for typed in typed_targets
                    if (note := typed.scope_text())
                },
                "sites": [
                    {
                        "file": item[0],
                        "line": item[1],
                        "scope": item[2],
                        "target": item[3],
                        "kind": item[4],
                        "loop_depth": item[5],
                        "expr": item[6],
                    }
                    for item in hits
                ],
            },
        )
