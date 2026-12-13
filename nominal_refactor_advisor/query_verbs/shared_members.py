"""`nra query shared-members`: the same declarations written into several classes.

Each class declares members; when two or more classes declare the same two or more members (same
name, annotation and default for a field; same body for a method; the same base for `--kind
base`), those members are one fact written once per class. The block is a mixin nobody declared:
hoist it, and each class inherits it instead of restating it (paper1 Theorem 4.6: copies are
outside supply). agy-comms, #nra 31255, asked for the step that *finds* it, before
`nra codemod extract-mixin` (members) or `compose-bases` (base lists) moves it.

The grid of classes × declarations is read as a bipartite relation, and each reported block is a
maximal rectangle of it: a set of classes together with every declaration they all share
(a formal concept), keeping those with at least two classes and two declarations. A block is
ranked by the copies its hoist deletes, `(classes - 1) × declarations`.
"""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import ClassVar, cast

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.codemod_arguments import ComposeBasesArguments, ExtractMixinArguments
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import LabelledKind, QueryClassRecord
from nominal_refactor_advisor.query_report_rows import TextReportRow
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb


@dataclass(frozen=True, order=True)
class Declaration:
    """One declaration as classes write it: its name, display text, and full-AST digest."""

    name: str
    text: str
    digest: str = ""


class SharedKind(LabelledKind, metaclass=AutoRegisterMeta):
    """Which declarations of a class `shared-members` compares; `--kind` names one by label."""

    @classmethod
    def next_command(cls, declarations: tuple[Declaration, ...], sources: tuple[str, ...], root: str) -> str:
        return ExtractMixinArguments.example_command(
            members=','.join(item.name for item in declarations), sources=','.join(sources), root=root,
        )

    @classmethod
    @abstractmethod
    def declarations(cls, record: QueryClassRecord) -> Iterator[Declaration]: ...

    @classmethod
    def parse(cls, text: str) -> type[SharedKind]:
        return cast(type[SharedKind], cls.__registry__[text])


class _MemberDeclarations(SharedKind):
    """Kinds that compare a class's own members: each says which members it reads and how two
    copies compare."""

    @classmethod
    @abstractmethod
    def compares(cls, name: str, is_function: bool, abstract: bool) -> bool:
        """Whether a member of this name, shape and abstractness is a declaration this kind reads."""

    @classmethod
    @abstractmethod
    def text(cls, signature: str, body: str) -> str:
        """What two copies of the member must agree on."""

    @classmethod
    def declarations(cls, record: QueryClassRecord) -> Iterator[Declaration]:
        bodies = dict(record.method_digests)
        for name, _kind, _line, signature, abstract, is_function in record.members:
            if cls.compares(name, is_function, abstract):
                digest = bodies.get(name, "")
                yield Declaration(name, cls.text(signature, digest), digest)


class FieldKind(_MemberDeclarations):
    """Class attributes, fields and slots: equal when name, annotation and default are equal.
    Dunder attributes (`__slots__`, registry keys) configure the class itself and are not
    compared."""

    label = "field"
    @classmethod
    def compares(cls, name: str, is_function: bool, abstract: bool) -> bool:
        return not is_function and not name.startswith("__")

    @classmethod
    def text(cls, signature: str, body: str) -> str:
        return signature


class MethodKind(_MemberDeclarations):
    """Concrete methods: equal when name, decorators, parameters and body are equal."""

    label = "method"
    @classmethod
    def compares(cls, name: str, is_function: bool, abstract: bool) -> bool:
        return is_function and not abstract

    @classmethod
    def text(cls, signature: str, body: str) -> str:
        return f"{signature} #{body}"


class MemberKind(SharedKind):
    """Fields and methods together: what one mixin would carry."""

    label = "member"

    @classmethod
    def declarations(cls, record: QueryClassRecord) -> Iterator[Declaration]:
        yield from FieldKind.declarations(record)
        yield from MethodKind.declarations(record)


class BaseKind(SharedKind):
    """Direct bases: equal when they resolve to the same class."""

    label = "base"

    @classmethod
    def next_command(cls, declarations: tuple[Declaration, ...], sources: tuple[str, ...], root: str) -> str:
        return ComposeBasesArguments.example_command(
            bases=','.join(item.text for item in declarations), sources=','.join(sources), root=root,
        )

    @classmethod
    def declarations(cls, record: QueryClassRecord) -> Iterator[Declaration]:
        for base in record.resolved_bases:
            yield Declaration(base.rsplit(".", 1)[-1], base)


@dataclass(frozen=True)
class SharedBlock(TextReportRow):
    """Declarations every class in `classes` writes, and no larger set of classes shares all of."""

    classes: tuple[str, ...]
    declarations: tuple[Declaration, ...]
    already_declared: tuple[str, ...]
    command: str

    @property
    def copies(self) -> int:
        return (len(self.classes) - 1) * len(self.declarations)

    def lines(self) -> list[str]:
        return [
            (
                f"  {len(self.classes)} classes x {len(self.declarations)} declarations: "
                f"{self.copies} copies to delete"
            ),
            *(f"    class  {cls}" for cls in self.classes),
            *(f"    shared {declaration.text}" for declaration in self.declarations),
            *(f"    already on a common base: {owner}" for owner in self.already_declared),
            f"    Next: {self.command}",
        ]


class SharedDeclarations:
    """The maximal blocks of one index's class × declaration grid."""

    max_extents: ClassVar[int] = 200_000
    """Closed class sets computed before the search stops and says so."""

    def __init__(
        self, index: RepositoryQueryIndex, kind: type[SharedKind], classes: list[QueryClassRecord]
    ) -> None:
        self.index = index
        self.kind = kind
        self.declared = {record.fqn: frozenset(kind.declarations(record)) for record in classes}
        holders: dict[Declaration, set[str]] = defaultdict(set)
        for fqn, declarations in self.declared.items():
            for declaration in declarations:
                holders[declaration].add(fqn)
        self.columns: Mapping[Declaration, frozenset[str]] = {
            declaration: frozenset(fqns)
            for declaration, fqns in holders.items()
            if len(fqns) >= 2
        }
        self.truncated = False

    def extents(self) -> set[frozenset[str]]:
        """Every set of two or more classes that is exactly the holders of some declarations:
        the intersections of declaration columns, closed under intersection."""

        closed: set[frozenset[str]] = set()
        for column in set(self.columns.values()):
            new = {column, *(column & extent for extent in closed if len(column & extent) >= 2)}
            closed |= new
            if len(closed) > self.max_extents:
                self.truncated = True
                break
        return closed

    def blocks(self, min_declarations: int) -> list[SharedBlock]:
        blocks = []
        for extent in self.extents():
            shared = frozenset.intersection(*(self.declared[fqn] for fqn in extent))
            if len(shared) >= min_declarations:
                ordered = tuple(sorted(shared))
                blocks.append(
                    SharedBlock(
                        location=self._location(min(extent)),
                        classes=tuple(sorted(extent)),
                        declarations=ordered,
                        already_declared=self._common_owners(extent, ordered),
                        command=self.kind.next_command(
                            ordered,
                            tuple(self._selector(fqn) for fqn in sorted(extent)),
                            str(self.index.root),
                        ),
                    )
                )
        return sorted(blocks, key=lambda block: (-block.copies, block.classes))

    def _selector(self, fqn: str) -> str:
        record = self.index.classes_by_fqn[fqn]
        path = self.index.module_source_path(record.owner_module)
        return f'{path}:{record.local_qualname}'

    def _location(self, fqn: str) -> str:
        return SharedMembersQueryVerb.location(self.index, self.index.classes_by_fqn[fqn])

    def _common_owners(self, extent: frozenset[str], shared: tuple[Declaration, ...]) -> tuple[str, ...]:
        """Ancestors every class in `extent` inherits that already declare a shared name: the
        copies restate an inherited declaration rather than a missing one."""

        common = set.intersection(*(set(self.index.c3_mro(fqn)[1:]) for fqn in extent))
        names = {declaration.name for declaration in shared}
        return tuple(
            sorted(
                f"{ancestor} ({', '.join(sorted(names & declared))})"
                for ancestor in common
                if (record := self.index.classes_by_fqn.get(ancestor)) is not None
                if (declared := {member[0] for member in record.members} & names)
            )
        )


class SharedMembersQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "shared-members"
    help_text = (
        "Declarations several classes each write: maximal class x member blocks, ranked by the "
        "copies hoisting them into one mixin (or one composite base) deletes"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument(
            "--kind",
            type=SharedKind.parse,
            default=MemberKind,
            metavar="|".join(SharedKind.__registry__),
            help="Declarations to compare (default: member, fields and methods together)",
        )
        parser.add_argument(
            "--min-declarations",
            type=int,
            default=2,
            help="Shared declarations a block needs (default: 2)",
        )
        ResultLimit.add_argument(parser, default=20, what="Blocks")

    @staticmethod
    def location(index: RepositoryQueryIndex, record: QueryClassRecord) -> str:
        return f"{index.relpath(index.module_source_path(record.owner_module))}:{record.start_line}"

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        classes = [
            record
            for record in index.classes_by_fqn.values()
            if cls.in_scope(args, cls.location(index, record))
        ]
        grid = SharedDeclarations(index, args.kind, classes)
        blocks = grid.blocks(args.min_declarations)
        lines = [
            cls.heading(index, args),
            (
                f"  summary: kind={args.kind.label} classes={len(classes)} "
                f"shared declarations={len(grid.columns)} blocks={len(blocks)} "
                f"copies={sum(block.copies for block in blocks)}"
            ),
            *(
                [f"  stopped after {grid.max_extents} class sets: blocks below are incomplete"]
                if grid.truncated
                else []
            ),
            *(line for block in args.limit.take(blocks) for line in block.lines()),
            *args.limit.more(len(blocks), "  "),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "kind": args.kind.label,
                "in_subtrees": list(cls.scoped_subtrees(args)),
                "blocks": [block.to_payload() for block in blocks],
            },
        )
