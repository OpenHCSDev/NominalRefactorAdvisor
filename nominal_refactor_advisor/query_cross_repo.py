"""Uses of one repository's declarations inside sibling repositories (`nra query --with ROOT`).

A client repository imports its library's classes by their import path, so the client's own
index already records every use under the library's fully qualified name: the classes it
subclasses, the constructors and members it calls, and the parameters it types as them. This
module reads those records for the declarations a query names in the primary repository.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from nominal_refactor_advisor.ast_projection import AstNodeVisitor
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import UseAccess
from nominal_refactor_advisor.query_report_rows import CallSiteRow


class _CallLineCollector(AstNodeVisitor):
    def __init__(self) -> None:
        self.by_line: dict[int, list[ast.Call]] = {}

    def visit_Call(self, node: ast.Call) -> None:
        self.by_line.setdefault(node.lineno, []).append(node)
        self.generic_visit(node)


def _collect_calls_by_line(tree: ast.Module) -> dict[int, list[ast.Call]]:
    collector = _CallLineCollector()
    collector.visit(tree)
    return collector.by_line


@dataclass(frozen=True)
class ForeignTarget:
    """A primary-repo declaration, optionally one member of it, whose sibling uses are wanted."""

    declaration_fqn: str
    member: str
    family_fqns: frozenset[str] = field(default_factory=frozenset)
    _family_pkg_names: frozenset[tuple[str, str]] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        all_fqns = self.family_fqns or frozenset((self.declaration_fqn,))
        object.__setattr__(
            self,
            "_family_pkg_names",
            frozenset(
                (fqn.split(".", 1)[0], fqn.rsplit(".", 1)[-1])
                for fqn in all_fqns
            ),
        )

    @classmethod
    def for_class(
        cls,
        index: RepositoryQueryIndex,
        class_fqn: str,
        member: str = "",
    ) -> ForeignTarget:
        family = frozenset(
            (class_fqn, *(sub.fqn for sub in index.all_subclasses(class_fqn)))
        )
        return cls(class_fqn, member, family_fqns=family)

    @classmethod
    def resolve(cls, index: RepositoryQueryIndex, token: str) -> ForeignTarget | None:
        classes = index.find_classes(token)
        if len(classes) == 1:
            return cls.for_class(index, classes[0].fqn)
        head, sep, member = token.rpartition(".")
        if sep and head:
            owners = index.find_classes(head)
            if len(owners) == 1:
                return cls.for_class(index, owners[0].fqn, member)
        symbols = index.find_symbols(token)
        if len(symbols) == 1:
            sym_fqn = symbols[0].fqn
            owner_fqn, sym_sep, sym_member = sym_fqn.rpartition(".")
            if sym_sep and owner_fqn in index.classes_by_fqn:
                return cls.for_class(index, owner_fqn, sym_member)
            return cls(sym_fqn, "")
        return None

    @property
    def label(self) -> str:
        return f"{self.declaration_fqn}.{self.member}" if self.member else self.declaration_fqn

    def names_declaration(self, foreign_fqn: str) -> bool:
        """Whether a sibling's resolved name is this declaration, by its path or a package re-export."""

        if foreign_fqn == self.declaration_fqn:
            return True
        own_package = self.declaration_fqn.split(".", 1)[0]
        own_name = self.declaration_fqn.rsplit(".", 1)[-1]
        return (
            foreign_fqn.split(".", 1)[0] == own_package
            and foreign_fqn.rsplit(".", 1)[-1] == own_name
        )

    def names_family_member(self, foreign_fqn: str) -> bool:
        """Whether `foreign_fqn` names this class or any primary-repo subclass (exact or re-exported)."""

        if foreign_fqn in self.family_fqns or foreign_fqn == self.declaration_fqn:
            return True
        if "." not in foreign_fqn:
            return False
        return (
            foreign_fqn.split(".", 1)[0],
            foreign_fqn.rsplit(".", 1)[-1],
        ) in self._family_pkg_names

    def names_target(self, foreign_fqn: str) -> bool:
        if not self.member:
            return self.names_declaration(foreign_fqn)
        owner, sep, member = foreign_fqn.rpartition(".")
        return bool(sep) and member == self.member and self.names_family_member(owner)


@dataclass(frozen=True)
class SiblingUse(CallSiteRow):
    """One use of a primary-repo declaration inside a sibling repository."""

    repo: str
    target: str
    kind: str

    def line_text(self) -> str:
        return f"    [{self.kind}] {self.repo}:{self.location}  in {self.scope}  :: {self.expr}"


@dataclass(frozen=True)
class SiblingUses:
    """Every recorded use of the foreign targets inside one sibling index."""

    sibling: RepositoryQueryIndex
    targets: tuple[ForeignTarget, ...]

    @property
    def repo(self) -> str:
        return self.sibling.root.name

    def rows(self) -> tuple[SiblingUse, ...]:
        rows = [
            *self._subclass_rows(),
            *self._reference_rows(),
            *self._typed_receiver_rows(),
            *self._super_call_rows(),
            *self._keyword_rows(),
        ]
        return tuple(sorted(set(rows), key=lambda row: (row.target, row.location, row.kind)))

    def untyped_rows(self) -> tuple[SiblingUse, ...]:
        rows = list(self._untyped_receiver_rows())
        return tuple(sorted(set(rows), key=lambda row: (row.target, row.location, row.kind)))

    def _row(
        self,
        *,
        location: str,
        target: ForeignTarget,
        kind: str,
        scope: str,
        expr: str,
    ) -> SiblingUse:
        return SiblingUse(
            location=location,
            repo=self.repo,
            target=target.label,
            kind=kind,
            scope=scope,
            expr=expr,
        )

    def _subclass_rows(self) -> Iterable[SiblingUse]:
        for target in self.targets:
            if target.member:
                continue
            for cls_rec in self.sibling.classes_by_fqn.values():
                if any(target.names_family_member(base) for base in cls_rec.resolved_bases):
                    path = self.sibling.module_source_path(cls_rec.owner_module)
                    yield self._row(
                        location=f"{self.sibling.relpath(path)}:{cls_rec.start_line}",
                        target=target,
                        kind="subclass",
                        scope=cls_rec.owner_module,
                        expr=cls_rec.local_qualname,
                    )

    def _reference_rows(self) -> Iterable[SiblingUse]:
        for src_path, refs in self.sibling.references_by_path.items():
            rel_path = self.sibling.relpath(src_path)
            for ref_target, line, scope, role, expr in refs:
                if role == "base":
                    continue
                for target in self.targets:
                    if target.names_target(ref_target):
                        yield self._row(
                            location=f"{rel_path}:{line}",
                            target=target,
                            kind=role,
                            scope=scope,
                            expr=expr,
                        )

    def _typed_receiver_rows(self) -> Iterable[SiblingUse]:
        for target in self.targets:
            if not target.member:
                continue
            for src_path, line, scope, mode, owner_hint, _depth, receiver in (
                self.sibling.accesses_by_name(UseAccess).get(target.member, ())
            ):
                if not receiver:
                    continue
                if any(
                    target.names_family_member(fqn)
                    for fqn in (receiver, *self.sibling.c3_mro(receiver))
                ):
                    yield self._row(
                        location=f"{self.sibling.relpath(src_path)}:{line}",
                        target=target,
                        kind=f"typed {mode}",
                        scope=scope,
                        expr=f"{owner_hint}.{target.member}",
                    )

    def _super_call_rows(self) -> Iterable[SiblingUse]:
        member_targets = tuple(target for target in self.targets if target.member)
        if not member_targets:
            return
        targets_by_member: dict[str, list[ForeignTarget]] = {}
        for target in member_targets:
            targets_by_member.setdefault(target.member, []).append(target)
        for mod in self.sibling.modules:
            if not mod.super_calls:
                continue
            rel_path = self.sibling.relpath(mod.source_path)
            for scope, line, enclosing_cls_fqn, member in mod.super_calls:
                matching_targets = targets_by_member.get(member)
                if not matching_targets:
                    continue
                mro = self.sibling.c3_mro(enclosing_cls_fqn)
                for target in matching_targets:
                    if any(target.names_family_member(fqn) for fqn in mro):
                        yield self._row(
                            location=f"{rel_path}:{line}",
                            target=target,
                            kind="super call",
                            scope=scope,
                            expr=f"super().{member}(...)",
                        )

    def _untyped_receiver_rows(self) -> Iterable[SiblingUse]:
        for target in self.targets:
            if not target.member:
                continue
            for src_path, line, scope, mode, owner_hint, _depth, receiver in (
                self.sibling.accesses_by_name(UseAccess).get(target.member, ())
            ):
                if receiver:
                    continue
                yield self._row(
                    location=f"{self.sibling.relpath(src_path)}:{line}",
                    target=target,
                    kind=f"untyped {mode}",
                    scope=scope,
                    expr=f"{owner_hint}.{target.member}",
                )

    def _keyword_rows(self) -> Iterable[SiblingUse]:
        """`Declaration(member=...)` constructions: the call index keeps no keywords, so only
        the sibling lines that construct the declaration are parsed to read them."""

        member_targets = tuple(target for target in self.targets if target.member)
        if not member_targets:
            return
        calls_by_file: dict[str, dict[int, list[ast.Call]]] = {}
        for src_path, refs in self.sibling.references_by_path.items():
            for ref_target, line, scope, role, _expr in refs:
                if role != "call":
                    continue
                for target in member_targets:
                    if not target.names_declaration(ref_target):
                        continue
                    if src_path not in calls_by_file:
                        calls_by_file[src_path] = _collect_calls_by_line(
                            ast.parse(Path(src_path).read_text(encoding="utf-8"))
                        )
                    for call_node in calls_by_file[src_path].get(line, ()):
                        for keyword in call_node.keywords:
                            if keyword.arg == target.member:
                                yield self._row(
                                    location=f"{self.sibling.relpath(src_path)}:{line}",
                                    target=target,
                                    kind="keyword argument",
                                    scope=scope,
                                    expr=f"{ast.unparse(call_node.func)}({keyword.arg}=...)",
                                )


def with_sibling_uses(
    result: QueryResult,
    index: RepositoryQueryIndex,
    siblings: Sequence[RepositoryQueryIndex],
    tokens: Sequence[str],
) -> QueryResult:
    """Append each sibling repository's uses of the declarations `tokens` name in `index`."""

    if not siblings:
        return result
    targets = tuple(
        target
        for token in tokens
        if (target := ForeignTarget.resolve(index, token)) is not None
    )
    lines: list[str] = []
    payload: list[dict[str, object]] = []
    untyped_payload: list[dict[str, object]] = []
    untyped_preview_cap = 15
    for sibling in siblings:
        finder = SiblingUses(sibling, targets)
        uses = finder.rows()
        untyped = finder.untyped_rows()
        lines.append("")
        untyped_note = (
            f"; untyped name-only: {len(untyped)}" if untyped else ""
        )
        lines.append(
            f"SIBLING USES in {sibling.root} ({len(uses)} typed/direct{untyped_note}) of "
            f"{', '.join(target.label for target in targets) or 'no resolved target'}:"
        )
        lines.extend(use.line_text() for use in uses)
        if untyped:
            lines.append(
                f"  untyped / name-only attribute refs ({len(untyped)}; receiver type unresolved):"
            )
            lines.extend(use.line_text() for use in untyped[:untyped_preview_cap])
            if len(untyped) > untyped_preview_cap:
                lines.append(
                    f"    ... (+{len(untyped) - untyped_preview_cap} more untyped name-only refs)"
                )
        payload.extend({**use.to_payload(), "root": str(sibling.root)} for use in uses)
        untyped_payload.extend(
            {**use.to_payload(), "root": str(sibling.root)} for use in untyped
        )
    extra_payload: dict[str, object] = {"sibling_uses": payload}
    if untyped_payload:
        extra_payload["sibling_untyped_uses"] = untyped_payload
    return result.extended(lines, **extra_payload)


def with_sibling_field_uses(
    result: QueryResult,
    index: RepositoryQueryIndex,
    siblings: Sequence[RepositoryQueryIndex],
    field_names: Sequence[str],
    *,
    receiver: str = "",
) -> QueryResult:
    """Append each sibling repository's reads/writes of `field_names` (optionally scoped to `receiver`)."""

    if not siblings:
        return result
    if receiver:
        tokens = tuple(f"{receiver}.{field_name}" for field_name in field_names)
        return with_sibling_uses(result, index, siblings, tokens)
    lines: list[str] = []
    payload: list[dict[str, object]] = []
    untyped_payload: list[dict[str, object]] = []
    preview_cap = 20
    for sibling in siblings:
        typed_uses: list[SiblingUse] = []
        untyped_uses: list[SiblingUse] = []
        for field_name in field_names:
            for src_path, line, scope, mode, owner_hint, _depth, recv in (
                sibling.accesses_by_name(UseAccess).get(field_name, ())
            ):
                use = SiblingUse(
                    location=f"{sibling.relpath(src_path)}:{line}",
                    repo=sibling.root.name,
                    target=field_name,
                    kind=f"{'typed' if recv else 'untyped'} {mode}",
                    scope=scope,
                    expr=f"{owner_hint}.{field_name}" + (f"  [{recv}]" if recv else ""),
                )
                if recv:
                    typed_uses.append(use)
                else:
                    untyped_uses.append(use)
        typed_sorted = tuple(
            sorted(set(typed_uses), key=lambda row: (row.target, row.location, row.kind))
        )
        untyped_sorted = tuple(
            sorted(set(untyped_uses), key=lambda row: (row.target, row.location, row.kind))
        )
        lines.append("")
        untyped_note = (
            f"; untyped name-only: {len(untyped_sorted)}" if untyped_sorted else ""
        )
        lines.append(
            f"SIBLING FIELD USES in {sibling.root} ({len(typed_sorted)} typed{untyped_note}) of "
            f"{', '.join(field_names)}:"
        )
        lines.extend(use.line_text() for use in typed_sorted[:preview_cap])
        if len(typed_sorted) > preview_cap:
            lines.append(f"    ... (+{len(typed_sorted) - preview_cap} more typed field uses)")
        if untyped_sorted:
            lines.append(
                f"  untyped / name-only attribute refs ({len(untyped_sorted)}; receiver type unresolved):"
            )
            lines.extend(use.line_text() for use in untyped_sorted[:preview_cap])
            if len(untyped_sorted) > preview_cap:
                lines.append(
                    f"    ... (+{len(untyped_sorted) - preview_cap} more untyped name-only refs)"
                )
        payload.extend({**use.to_payload(), "root": str(sibling.root)} for use in typed_sorted)
        untyped_payload.extend(
            {**use.to_payload(), "root": str(sibling.root)} for use in untyped_sorted
        )
    extra_payload: dict[str, object] = {"sibling_uses": payload}
    if untyped_payload:
        extra_payload["sibling_untyped_uses"] = untyped_payload
    return result.extended(lines, **extra_payload)


def load_sibling_indexes(
    roots: Sequence[str],
    *,
    include_tests: bool,
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[RepositoryQueryIndex, ...]:
    return tuple(
        RepositoryQueryIndex.load(
            Path(root),
            include_tests=include_tests,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        for root in roots
    )
