"""Reads of members their receiver's class family no longer declares.

A rename, split or deletion that leaves a caller on the old name passes every check that only
looks at the changed lines: the caller is elsewhere, and it fails only when it runs. This walks
every attribute read whose receiver the index resolves to a class of the repository, and reports
the reads that no class the receiver can be (the class, its ancestors and its subclasses)
declares as a method, field, slot, nested class or `self.<name> =` assignment.

A family that can grow attributes at run time (`__getattr__`, `__getattribute__`,
`__setattr__`) or that inherits from an external class whose source cannot be read claims
nothing, so no read through it is reported.
"""

from __future__ import annotations

import argparse
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

from nominal_refactor_advisor.class_index import CompactRepositoryPublicExposureIndex
from nominal_refactor_advisor.installed_ancestry import (
    InstalledAncestry,
    installed_external_ancestry,
)
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_verbs.structure import QueryVerb
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_DYNAMIC_ATTRIBUTE_HOOKS = frozenset({"__getattr__", "__getattribute__", "__setattr__"})
"""Members that let instances answer or gain attributes no declaration names."""


@dataclass(frozen=True)
class StaleReference(QueryReportRow, DiffGateFinding):
    """One reference, in `scope`, to a name its target no longer declares."""

    scope: str

    pattern_id: ClassVar[PatternId] = PatternId.NEW_READ_OF_UNDECLARED_MEMBER
    detector_id: ClassVar[str] = "new_read_of_undeclared_member"
    capability_tags: ClassVar[tuple[CapabilityTag, ...]] = (
        CapabilityTag.FAIL_LOUD_CONTRACTS,
        CapabilityTag.MRO_ORDERING,
    )
    observation_tags: ClassVar[tuple[ObservationTag, ...]] = (ObservationTag.MRO_HIERARCHY,)

    @property
    def path(self) -> str:
        return self.location.rsplit(":", 1)[0]

    @property
    def line_number(self) -> int:
        return int(self.location.rsplit(":", 1)[1])

    @property
    @abstractmethod
    def symbol(self) -> str:
        """The referenced text the finding points at."""

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (SourceLocation(self.path, self.line_number, self.symbol),)

    def line(self) -> str:
        return f"  {self.location}  {self.summary}"


@dataclass(frozen=True)
class _MemberRead(StaleReference):
    """A read `expression` of `member`."""

    expression: str
    member: str

    @property
    def symbol(self) -> str:
        return self.expression


@dataclass(frozen=True)
class StaleMemberRead(_MemberRead):
    """One read of a member no class of its receiver's family declares."""

    receiver: str

    title = "Diff writes a read of a member no class of its receiver declares"
    why = (
        "No class the receiver can be declares the member, so the read raises "
        "`AttributeError` when it runs, and no test that skips it can tell "
        "(Paper1 Theorem 4.7, Corollary 4.10)."
    )
    capability_gap = "read a member the family declares, or declare it on its owner"

    @property
    def relation(self) -> str:
        return f"`{self.member}` read through a receiver typed `{self.receiver}`"

    @property
    def summary(self) -> str:
        return (
            f"`{self.expression}` in `{self.scope}` reads `{self.member}`, which no class "
            f"`{self.receiver}` can be declares (its MRO and its subclasses)."
        )


@dataclass(frozen=True)
class DeletedMemberRead(_MemberRead):
    """A read of a member the diff deleted from a class its receiver can be."""

    owners: tuple[str, ...]
    receiver_text: str
    no_owner_text: str

    pattern_id = PatternId.DELETED_OWNER_KEPT_READER
    detector_id = "deleted_owner_kept_reader"
    title = "Diff deletes a member a typed reader still reads"
    why = (
        "The diff removes the only declaration of a member while a reader typed as that class "
        "family still reads it; the reader raises `AttributeError` at run time and no test that "
        "skips it can tell (Paper1 Theorem 4.7, Corollary 4.10)."
    )
    capability_gap = "delete or migrate the reader in the same change, or keep the declaration"

    @property
    def _owner_list(self) -> str:
        return ", ".join(f"`{owner}`" for owner in self.owners)

    @property
    def relation(self) -> str:
        return f"`{self.member}` deleted from {self._owner_list}; read through {self.receiver_text}"

    @property
    def summary(self) -> str:
        return (
            f"`{self.expression}` in `{self.scope}` reads `{self.member}` through "
            f"{self.receiver_text}, but this diff deleted `{self.member}` from "
            f"{self._owner_list} and {self.no_owner_text}."
        )


@dataclass(frozen=True)
class StaleKeywordArgument(StaleReference):
    """One call passing a keyword no function it can reach accepts."""

    callee: str
    keyword: str

    title = "Diff leaves a call passing a keyword no callee accepts"
    why = (
        "No function the call can reach takes the keyword or `**kwargs`, so the call raises "
        "`TypeError` when it runs, and no test that skips it can tell "
        "(Paper1 Theorem 4.7, Corollary 4.10)."
    )
    capability_gap = "pass the parameter's new name, or keep the parameter"

    @property
    def symbol(self) -> str:
        return self.callee

    @property
    def relation(self) -> str:
        return f"`{self.keyword}=` passed to `{self.callee}`"

    @property
    def summary(self) -> str:
        return (
            f"`{self.keyword}=` in `{self.scope}` is passed to `{self.callee}`, "
            "which takes no such parameter and no `**kwargs`."
        )


@dataclass(frozen=True)
class _FamilyMembers:
    """What one receiver class's family declares, or that it can answer anything."""

    names: frozenset[str]
    open_ended: bool

    def lacks(self, member: str) -> bool:
        return not self.open_ended and member not in self.names


class StaleReferences:
    """Every read through a repository class that its family does not declare, and every
    keyword a call passes that no function it can reach accepts."""

    def __init__(self, index: RepositoryQueryIndex) -> None:
        self.index = index
        self._unscanned = CompactRepositoryPublicExposureIndex(())
        self._external: dict[str, InstalledAncestry | None] = {}
        self._families: dict[str, _FamilyMembers] = {}

    @cached_property
    def _assigned(self) -> dict[str, frozenset[str]]:
        """Names each class gains by assignment: `self.x =`, `setattr(self, "x", ...)`."""

        assigned: dict[str, set[str]] = defaultdict(set)
        for name, sites in self.index.field_accesses_by_name.items():
            for _path, _line, _scope, mode, _hint, _loop, receiver in sites:
                if mode == "write" and receiver:
                    assigned[receiver].add(name)
        return {cls: frozenset(names) for cls, names in assigned.items()}

    @cached_property
    def _nested(self) -> dict[str, frozenset[str]]:
        nested: dict[str, set[str]] = defaultdict(set)
        for fqn in self.index.classes_by_fqn:
            parent, _, leaf = fqn.rpartition(".")
            if parent in self.index.classes_by_fqn:
                nested[parent].add(leaf)
        return {cls: frozenset(names) for cls, names in nested.items()}

    def _own_names(self, cls: str) -> frozenset[str]:
        record = self.index.classes_by_fqn[cls]
        return frozenset(
            (
                *(member[0] for member in record.members),
                *(field[0] for field in record.dataclass_fields),
                *self._assigned.get(cls, ()),
                *self._nested.get(cls, ()),
            )
        )

    def _external_names(self, cls: str) -> frozenset[str] | None:
        """An external class's declared members, or None when its source cannot be read."""
        ancestry = installed_external_ancestry(cls, self._unscanned, self._external)
        return None if ancestry is None else ancestry.member_names

    def family(self, receiver: str) -> _FamilyMembers:
        if receiver not in self._families:
            self._families[receiver] = self._family(receiver)
        return self._families[receiver]

    def _family(self, receiver: str) -> _FamilyMembers:
        index = self.index
        related = {
            ancestor
            for cls in (receiver, *(record.fqn for record in index.all_subclasses(receiver)))
            for ancestor in index.c3_mro(cls)
        }
        external = {
            base
            for cls in related & index.classes_by_fqn.keys()
            for base in index.classes_by_fqn[cls].resolved_bases
            if base not in index.classes_by_fqn
        } | (related - index.classes_by_fqn.keys())
        names: set[str] = {
            name for cls in related & index.classes_by_fqn.keys() for name in self._own_names(cls)
        }
        for cls in external:
            declared = self._external_names(cls)
            if declared is None:
                return _FamilyMembers(frozenset(), open_ended=True)
            names |= declared
        return _FamilyMembers(frozenset(names), open_ended=bool(names & _DYNAMIC_ATTRIBUTE_HOOKS))

    def reads(self, within: Collection[str] = ()) -> tuple[StaleMemberRead, ...]:
        """Every stale read, or only those in the source files `within` names."""

        index = self.index
        files = frozenset(within)
        found: list[StaleMemberRead] = []
        for name, sites in index.field_accesses_by_name.items():
            if name.startswith("__") and name.endswith("__"):
                continue
            for path, line, scope, mode, hint, _loop, receiver in sites:
                if mode != "read" or receiver not in index.classes_by_fqn:
                    continue
                if files and path not in files:
                    continue
                if self.family(receiver).lacks(name):
                    found.append(
                        StaleMemberRead(
                            location=f"{index.relpath(path)}:{line}",
                            scope=scope,
                            expression=f"{hint}.{name}",
                            member=name,
                            receiver=receiver,
                        )
                    )
        return tuple(sorted(found, key=lambda read: read.location))

    def _accepted_keywords(self, func_fqn: str, receiver: str) -> frozenset[str] | None:
        """The keyword names some function the call can reach accepts, or None when one of
        them takes `**kwargs` or has a signature its decorators may have changed. A method
        call reaches its overrides in the receiver's subclasses as well."""

        index = self.index
        method = func_fqn.rpartition(".")[2]
        reachable = [func_fqn] + [
            f"{record.fqn}.{method}"
            for record in (index.all_subclasses(receiver) if receiver else ())
            if any(member[0] == method for member in record.members)
        ]
        accepted: set[str] = set()
        for function in reachable:
            signature = index.keyword_signatures.get(function)
            if signature is None or signature[1]:
                return None
            accepted |= signature[0]
        return frozenset(accepted)

    def keywords(self, within: Collection[str] = ()) -> tuple[StaleKeywordArgument, ...]:
        """Every stale keyword, or only those in the source files `within` names."""

        index = self.index
        files = frozenset(within)
        found: list[StaleKeywordArgument] = []
        for module in index.modules:
            if files and module.source_path not in files:
                continue
            for owner_key, member, keywords, line, scope in module.call_keywords:
                func_fqn, receiver, _bound = index.callee(owner_key, member)
                accepted = self._accepted_keywords(func_fqn, receiver) if func_fqn else None
                if accepted is None:
                    continue
                found.extend(
                    StaleKeywordArgument(
                        location=f"{index.relpath(module.source_path)}:{line}",
                        scope=scope,
                        callee=func_fqn,
                        keyword=keyword,
                    )
                    for keyword in keywords
                    if keyword not in accepted
                )
        return tuple(sorted(found, key=lambda stale: stale.location))


class StaleMembersQueryVerb(QueryVerb):
    verb_name = "stale-members"
    help_text = (
        "Whole-repo reads of members no class of their receiver's family declares "
        "(callers left on a renamed, split or deleted member)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("root", nargs="?", default=".", help="Repository root (default: .)")
        parser.add_argument(
            "--in",
            dest="subtrees",
            action="append",
            default=[],
            help="Only report reads under this repository-relative path (repeatable)",
        )

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        return [cls.verb_name, root, *(arg for target in targets for arg in ("--in", target))]

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        subtrees = tuple(args.subtrees)
        stale = StaleReferences(index)
        reads = [
            read for read in stale.reads() if not subtrees or read.location.startswith(subtrees)
        ]
        keywords = [
            keyword
            for keyword in stale.keywords()
            if not subtrees or keyword.location.startswith(subtrees)
        ]
        lines = [
            f"STALE-MEMBERS {index.root}" + (f" in {', '.join(subtrees)}" if subtrees else ""),
            f"  summary: stale_reads={len(reads)} | stale_keywords={len(keywords)}",
            "",
            f"[READS OF UNDECLARED MEMBERS] ({len(reads)}):",
            *(read.line() for read in reads),
            "",
            f"[KEYWORDS NO CALLEE ACCEPTS] ({len(keywords)}):",
            *(keyword.line() for keyword in keywords),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "stale_reads": [read.to_payload() for read in reads],
                "stale_keywords": [keyword.to_payload() for keyword in keywords],
            },
        )
