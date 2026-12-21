"""Pre-flight override + typed-caller signature matrix for `nra impact <Class.method>`."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
from dataclasses import asdict, dataclass

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    ClassMemberTuple,
    QueryClassRecord,
    ReadAccess,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.base import SubtreeScoped


@dataclass(frozen=True)
class _ImpactMethodRow:
    role: str
    class_fqn: str
    class_short: str
    file: str
    line: int
    signature: str
    is_abstract: bool

    def format_lines(self) -> tuple[str, str]:
        abs_tag = " [abstract]" if self.is_abstract else ""
        header = f"  [{self.role:<8s}] {self.class_short}  ({self.file}:{self.line}){abs_tag}"
        sig = f"             {self.signature}"
        return (header, sig)



_ImpactCallerRow = declare_record('_ImpactCallerRow', [('file', 'str'), ('line', 'int'), ('scope', 'str'), ('receiver_type', 'str'), ('receiver_short', 'str'), ('expr', 'str')], namespace={'format_line': lambda self: f'  {self.file}:{self.line}  in {self.scope}  [{self.receiver_short}]  :: {self.expr}'})



def _find_declared_member(cls_rec: QueryClassRecord, member_name: str) -> ClassMemberTuple | None:
    for member in cls_rec.members:
        if member[0] == member_name:
            return member
    return None


def _member_row(
    index: RepositoryQueryIndex,
    cls_rec: QueryClassRecord,
    member: ClassMemberTuple,
    role: str,
) -> _ImpactMethodRow:
    rel_file = index.relpath(index.module_source_path(cls_rec.owner_module))
    return _ImpactMethodRow(
        role=role,
        class_fqn=cls_rec.fqn,
        class_short=cls_rec.short_name,
        file=rel_file,
        line=member[2],
        signature=member[3],
        is_abstract=bool(member[4]),
    )


def _call_expr_lookup(
    index: RepositoryQueryIndex,
    member_name: str,
) -> dict[tuple[str, int], str]:
    exprs: dict[tuple[str, int], str] = {}
    for src_path, sites in index.call_sites_by_path.items():
        for callee_leaf, _callee_dotted, lineno, _scope, _loop_depth, expr in sites:
            if callee_leaf == member_name:
                exprs.setdefault((src_path, lineno), expr)
    return exprs


def _collect_typed_callers(
    index: RepositoryQueryIndex,
    target_cls: QueryClassRecord,
    member_name: str,
    subtrees: tuple[str, ...],
) -> tuple[list[_ImpactCallerRow], int]:
    call_exprs = _call_expr_lookup(index, member_name)
    callers: list[_ImpactCallerRow] = []
    seen: set[tuple[str, int, str]] = set()
    unresolved = 0

    for (
        src_path,
        lineno,
        scope,
        _mode,
        owner_hint,
        _loop_depth,
        receiver_fqn,
    ) in index.accesses_by_name(ReadAccess).get(member_name, ()):
        rel_path = index.relpath(src_path)
        if not matches_subtrees(rel_path, subtrees):
            continue
        if not receiver_fqn:
            unresolved += 1
            continue
        if target_cls.fqn not in index.c3_mro(receiver_fqn):
            continue
        key = (rel_path, lineno, scope)
        if key in seen:
            continue
        seen.add(key)
        expr = call_exprs.get((src_path, lineno), f"{owner_hint}.{member_name}")
        callers.append(
            _ImpactCallerRow(
                file=rel_path,
                line=lineno,
                scope=scope,
                receiver_type=receiver_fqn,
                receiver_short=receiver_fqn.rsplit(".", 1)[-1],
                expr=expr,
            )
        )

    callers.sort(key=lambda row: (row.file, row.line, row.scope))
    return callers, unresolved


class ImpactQueryVerb(SubtreeScoped):
    """Pre-flight override and typed-caller signature matrix for `<Class.method>`."""

    verb_name = "impact"
    help_text = (
        "Pre-flight signature matrix: base + every subclass override and typed caller for Class.method"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help="Dotted Class.method (or pkg.Class.method) to inspect",
        )
        cls.add_root_argument(parser)
        cls.add_scope_argument(
            parser, "Only report callers under this repository-relative path (repeatable)"
        )
        ResultLimit.add_argument(parser, default=80, what="Max caller rows shown")

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        raw_target: str = args.target
        head, sep, member_name = raw_target.rpartition(".")
        if not all((sep, head, member_name)):
            return QueryResult.not_found(
                "impact target (expected Class.method)",
                raw_target,
                index.root,
            )

        matches = index.find_classes(head)
        if not matches:
            return QueryResult.not_found(
                "class",
                head,
                index.root,
            )
        if len(matches) > 1:
            return QueryResult.ambiguous_classes(index, head, matches)

        target_cls = matches[0]
        subtrees = normalize_subtree_prefixes(args.in_subtrees)

        ancestor_rows: list[_ImpactMethodRow] = []
        for anc_fqn in index.c3_mro(target_cls.fqn)[1:]:
            anc = index.classes_by_fqn.get(anc_fqn)
            if anc is None:
                continue
            anc_member = _find_declared_member(anc, member_name)
            if anc_member is not None:
                ancestor_rows.append(_member_row(index, anc, anc_member, "ancestor"))

        base_rows: list[_ImpactMethodRow] = []
        base_member = _find_declared_member(target_cls, member_name)
        if base_member is not None:
            base_rows.append(_member_row(index, target_cls, base_member, "base"))

        override_rows: list[_ImpactMethodRow] = []
        inheriting_subclasses = 0
        for sub in index.all_subclasses(target_cls.fqn):
            sub_member = _find_declared_member(sub, member_name)
            if sub_member is None:
                inheriting_subclasses += 1
                continue
            override_rows.append(_member_row(index, sub, sub_member, "override"))
        override_rows.sort(key=lambda row: (row.file, row.line, row.class_fqn))

        method_rows = [*ancestor_rows, *base_rows, *override_rows]
        callers, unresolved = _collect_typed_callers(index, target_cls, member_name, subtrees)

        affected_files = sorted(
            {row.file for row in method_rows} | {row.file for row in callers}
        )
        override_files = sorted({row.file for row in override_rows})
        scope_note = f" in {','.join(subtrees)}" if subtrees else ""

        lines: list[str] = [
            f"IMPACT {target_cls.fqn}.{member_name}{scope_note} "
            f"({len(ancestor_rows)} ancestor, {len(base_rows)} base, "
            f"{len(override_rows)} overrides across {len(override_files)} file(s), "
            f"{len(callers)} typed callers, {inheriting_subclasses} inheriting subclasses)",
        ]

        lines.append(f"DECLARATIONS & OVERRIDES ({len(method_rows)}):")
        if method_rows:
            for row in method_rows:
                lines.extend(row.format_lines())
        else:
            lines.append(f"  <no declaration of {member_name!r} found on {target_cls.short_name} or its subclasses>")

        limit: ResultLimit = args.limit
        shown_callers = limit.take(callers)
        lines.append(f"TYPED CALLERS ({len(callers)}):")
        for caller in shown_callers:
            lines.append(caller.format_line())
        lines.extend(limit.more(len(callers), "  "))
        if unresolved:
            lines.append(
                f"  unresolved untyped receivers: {unresolved} `x.{member_name}` reads not attributed to any class"
            )

        files_preview = ", ".join(affected_files) if affected_files else "(none)"
        lines.append(
            f"EDIT SET ({len(affected_files)} file(s)): {files_preview}"
        )

        return QueryResult.from_lines(
            lines,
            {
                "target": f"{target_cls.fqn}.{member_name}",
                "class_fqn": target_cls.fqn,
                "method": member_name,
                "in_subtrees": list(subtrees),
                "ancestors": [asdict(row) for row in ancestor_rows],
                "base": [asdict(row) for row in base_rows],
                "overrides": [asdict(row) for row in override_rows],
                "inheriting_subclass_count": inheriting_subclasses,
                "callers": [asdict(row) for row in callers],
                "unresolved_receivers": unresolved,
                "affected_files": affected_files,
            },
        )
