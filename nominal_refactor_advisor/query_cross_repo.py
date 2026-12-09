"""Uses of one repository's declarations inside sibling repositories (`nra query --with ROOT`).

A client repository imports its library's classes by their import path, so the client's own
index already records every use under the library's fully qualified name: the classes it
subclasses, the constructors and members it calls, and the parameters it types as them. This
module reads those records for the declarations a query names in the primary repository.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import UseAccess
from nominal_refactor_advisor.query_report_rows import QueryReportRow


@dataclass(frozen=True)
class ForeignTarget:
    """A primary-repo declaration, optionally one member of it, whose sibling uses are wanted."""

    declaration_fqn: str
    member: str

    @classmethod
    def resolve(cls, index: RepositoryQueryIndex, token: str) -> ForeignTarget | None:
        classes = index.find_classes(token)
        if len(classes) == 1:
            return cls(classes[0].fqn, "")
        symbols = index.find_symbols(token)
        if len(symbols) == 1:
            return cls(symbols[0].fqn, "")
        head, _, member = token.rpartition(".")
        if head:
            owners = index.find_classes(head)
            if len(owners) == 1:
                return cls(owners[0].fqn, member)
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

    def names_target(self, foreign_fqn: str) -> bool:
        if not self.member:
            return self.names_declaration(foreign_fqn)
        owner, _, member = foreign_fqn.rpartition(".")
        return member == self.member and self.names_declaration(owner)


@dataclass(frozen=True)
class SiblingUse(QueryReportRow):
    """One use of a primary-repo declaration inside a sibling repository."""

    repo: str
    target: str
    kind: str
    scope: str
    expr: str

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
            *self._keyword_rows(),
        ]
        return tuple(sorted(set(rows), key=lambda row: (row.target, row.location, row.kind)))

    def _subclass_rows(self) -> Iterable[SiblingUse]:
        for target in self.targets:
            if target.member:
                continue
            for cls_rec in self.sibling.classes_by_fqn.values():
                if any(target.names_declaration(base) for base in cls_rec.resolved_bases):
                    path = self.sibling.module_source_path(cls_rec.owner_module)
                    yield SiblingUse(
                        location=f"{self.sibling.relpath(path)}:{cls_rec.start_line}",
                        repo=self.repo,
                        target=target.label,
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
                        yield SiblingUse(
                            location=f"{rel_path}:{line}",
                            repo=self.repo,
                            target=target.label,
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
                    target.names_declaration(fqn)
                    for fqn in (receiver, *self.sibling.c3_mro(receiver))
                ):
                    yield SiblingUse(
                        location=f"{self.sibling.relpath(src_path)}:{line}",
                        repo=self.repo,
                        target=target.label,
                        kind=f"typed {mode}",
                        scope=scope,
                        expr=f"{owner_hint}.{target.member}",
                    )


    def _keyword_rows(self) -> Iterable[SiblingUse]:
        """`Declaration(member=...)` constructions: the call index keeps no keywords, so only
        the sibling lines that construct the declaration are parsed to read them."""

        member_targets = tuple(target for target in self.targets if target.member)
        if not member_targets:
            return
        trees: dict[str, ast.Module] = {}
        for src_path, refs in self.sibling.references_by_path.items():
            for ref_target, line, scope, role, _expr in refs:
                if role != "call":
                    continue
                for target in member_targets:
                    if not target.names_declaration(ref_target):
                        continue
                    if src_path not in trees:
                        trees[src_path] = ast.parse(Path(src_path).read_text(encoding="utf-8"))
                    for node in ast.walk(trees[src_path]):
                        match node:
                            case ast.Call(lineno=call_line, keywords=keywords) if (
                                call_line == line
                            ):
                                for keyword in keywords:
                                    if keyword.arg == target.member:
                                        yield SiblingUse(
                                            location=f"{self.sibling.relpath(src_path)}:{line}",
                                            repo=self.repo,
                                            target=target.label,
                                            kind="keyword argument",
                                            scope=scope,
                                            expr=f"{ast.unparse(node.func)}({keyword.arg}=...)",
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
    for sibling in siblings:
        uses = SiblingUses(sibling, targets).rows()
        lines.append("")
        lines.append(
            f"SIBLING USES in {sibling.root} ({len(uses)}) of "
            f"{', '.join(target.label for target in targets) or 'no resolved target'}:"
        )
        lines.extend(use.line_text() for use in uses)
        payload.extend({**use.to_payload(), "root": str(sibling.root)} for use in uses)
    return result.extended(lines, sibling_uses=payload)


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
