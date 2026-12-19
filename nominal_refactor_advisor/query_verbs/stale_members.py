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
from abc import ABC, ABCMeta, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from functools import cached_property
from typing import ClassVar

from nominal_refactor_advisor.class_index import CompactRepositoryPublicExposureIndex
from nominal_refactor_advisor.installed_ancestry import (
    InstalledAncestry,
    installed_external_ancestry,
)
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import ReadAccess, WriteAccess
from nominal_refactor_advisor.query_report_rows import CallSiteRow, QueryPayload, QueryReportRow
from nominal_refactor_advisor.codemod_composed_imports import (
    ModuleTree,
    UnresolvedImport,
)
from nominal_refactor_advisor.query_verbs.base import (
    MergedSiblingsQueryVerbMixin,
    SubtreeScopedQueryVerb,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_DYNAMIC_ATTRIBUTE_HOOKS = frozenset({"__getattr__", "__getattribute__"})
"""Members that let instances answer attribute reads no declaration names."""

_TYPE_OBJECT_MEMBERS = frozenset(
    name for name in dir(type) if not (name.startswith("__") and name.endswith("__"))
)
"""Non-dunder members every Python class object inherits from `type` (e.g. `mro`)."""

_ABC_META_MEMBERS = frozenset(
    name for name in dir(ABCMeta) if not (name.startswith("__") and name.endswith("__"))
)
"""Non-dunder members `abc.ABCMeta` provides on every `ABC` class object (e.g. `register`)."""

_ABC_BASE_QUALIFIED_NAMES = frozenset(
    f"{base.__module__}.{base.__qualname__}" for base in (ABC, ABCMeta)
)

_DYNAMIC_ATTRIBUTE_BAG_BASES = frozenset(
    {"argparse.Namespace", "types.SimpleNamespace"}
)
"""Stdlib base classes whose contract populates arbitrary instance attributes at run time."""

_DESCRIPTOR_OBJECT_MEMBERS = frozenset(
    name
    for descriptor_obj in (property(), cached_property(lambda _self: None))
    for name in dir(descriptor_obj)
    if not (name.startswith("__") and name.endswith("__"))
)
"""Non-dunder attributes of descriptor objects (`property`, `cached_property`) accessed on a class."""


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
        "No class the receiver can be an instance of declares the member, so the read raises "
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
            f"`{self.expression}` in `{self.scope}` reads `{self.member}`, which neither "
            f"`{self.receiver}` nor any class in its MRO or among its subclasses declares."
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
class _CallArgumentMismatch(StaleReference):
    """Shared callee identity for call-site argument contract mismatches."""

    callee: str

    @property
    def symbol(self) -> str:
        return self.callee


@dataclass(frozen=True)
class StaleKeywordArgument(_CallArgumentMismatch):
    """One call passing a keyword no function it can reach accepts."""

    keyword: str

    title = "Diff leaves a call passing a keyword no callee accepts"
    why = (
        "No function the call can reach takes the keyword or `**kwargs`, so the call raises "
        "`TypeError` when it runs, and no test that skips it can tell "
        "(Paper1 Theorem 4.7, Corollary 4.10)."
    )
    capability_gap = "pass the parameter's new name, or keep the parameter"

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
class MissingRequiredArgument(_CallArgumentMismatch):
    """One dataclass construction call omitting a required parameter of its generated `__init__`."""

    parameter: str

    title = "Diff leaves a dataclass call omitting a required argument"
    why = (
        "The constructed dataclass's generated `__init__` (including inherited dataclass fields) "
        "requires this parameter with no default, so the call raises `TypeError` at runtime."
    )
    capability_gap = "pass the required argument, or give the field a default"

    @property
    def relation(self) -> str:
        return f"missing `{self.parameter}` in call to `{self.callee}`"

    @property
    def summary(self) -> str:
        return (
            f"Call in `{self.scope}` to `{self.callee}` omits required parameter "
            f"`{self.parameter}`."
        )


@dataclass(frozen=True)
class _FamilyMembers:
    """What one receiver class's family declares, or that it can answer anything."""

    names: frozenset[str]
    open_ended: bool

    def lacks(self, member: str) -> bool:
        return not self.open_ended and member not in self.names

    def read_coverage(
        self, member: str, *, assigned: bool = False, dynamic: bool = False,
    ) -> ReadCoverage:
        if member in self.names or assigned:
            return DeclaredFamilyReadCoverage()
        if self.open_ended or dynamic:
            return OpenFamilyReadCoverage()
        return MissingFamilyReadCoverage()


@dataclass(frozen=True)
class _StaticFamily:
    """The scanned family scope and its collected member evidence."""

    scanned: frozenset[str]
    members: _FamilyMembers


@dataclass(frozen=True)
class ReadCoverage(QueryPayload, ABC):
    """The existing detector's answer, including the reason it cannot give one."""

    verdict: str = field(init=False)
    explanation: str = field(init=False)


class UnresolvedReceiverReadCoverage(ReadCoverage):
    verdict = "OPEN"
    explanation = "receiver/MRO unresolved; distinct union arms are not expanded by this index"


class OpenFamilyReadCoverage(ReadCoverage):
    verdict = "OPEN"
    explanation = "dynamic attributes or unread external ancestry leave family coverage unproved"


class MissingFamilyReadCoverage(ReadCoverage):
    verdict = "UNDECLARED"
    explanation = "the existing detector finds no member declaration in this receiver family"


class DeclaredFamilyReadCoverage(ReadCoverage):
    verdict = "FAMILY DECLARES"
    explanation = "some class in the receiver family declares this member; not a runtime lookup proof"


@dataclass(frozen=True)
class MemberReadCoverage(CallSiteRow):
    """A recorded read and the limits of the existing stale-member detector's answer."""

    member: str
    receiver: str
    mro: tuple[str, ...] = field()
    coverage: ReadCoverage

    def line(self) -> str:
        receiver = self.receiver or "receiver unresolved"
        mro = f"; MRO: {', '.join(self.mro)}" if self.mro else ""
        return f"    [{self.coverage.verdict}] {self.location} {self.expr}: {self.coverage.explanation} ({receiver}{mro})"


@dataclass(frozen=True)
class SourceMemberReadCoverage(QueryPayload):
    location: str
    indexed: bool
    reads: tuple[MemberReadCoverage, ...]
    scope_note: str = field(init=False, default=(
        "Ordinary reads in this source span, using indexed receivers and existing family checks; "
        "no runtime lookup or complete union-arm proof. OPEN is not clean."
    ))

    def lines(self) -> list[str]:
        if not self.indexed:
            return ["  member-read coverage: OPEN (source lies outside the indexed modules)"]
        return [
            f"  member-read coverage ({len(self.reads)} ordinary indexed reads):",
            f"    {self.scope_note}",
            *(read.line() for read in self.reads),
        ]


class StaleReferences:
    """Every read through a repository class that its family does not declare, and every
    keyword a call passes that no function it can reach accepts."""

    def __init__(self, index: RepositoryQueryIndex) -> None:
        self.index = index
        self._unscanned = CompactRepositoryPublicExposureIndex(())
        self._external: dict[str, InstalledAncestry | None] = {}
        self._static_families: dict[str, _StaticFamily] = {}
        self._families: dict[str, _FamilyMembers] = {}
        self._assigned_by_name: dict[str, frozenset[str]] = {}

    @cached_property
    def _assigned(self) -> dict[str, frozenset[str]]:
        """Names each class gains by assignment: `self.x =`, `setattr(self, "x", ...)`."""

        assigned: dict[str, set[str]] = defaultdict(set)
        for name, sites in self.index.accesses_by_name(WriteAccess).items():
            for _path, _line, _scope, _mode, _hint, _loop, receiver in sites:
                if receiver:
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

    def _own_static_names(self, cls: str) -> frozenset[str]:
        record = self.index.classes_by_fqn[cls]
        return frozenset(
            (
                *(member[0] for member in record.members),
                *(field[0] for field in record.dataclass_fields),
                *self._nested.get(cls, ()),
            )
        )

    def _static_family(self, receiver: str) -> _StaticFamily:
        cached = self._static_families.get(receiver)
        if cached is not None:
            return cached
        index = self.index
        related = {
            ancestor
            for cls in (receiver, *(record.fqn for record in index.all_subclasses(receiver)))
            for ancestor in index.c3_mro(cls)
        }
        scanned = frozenset(related & index.classes_by_fqn.keys())
        names: set[str] = {
            *_TYPE_OBJECT_MEMBERS,
            *(name for cls in scanned for name in self._own_static_names(cls)),
        }
        if any(index.gains_members_outside_body(cls) for cls in scanned):
            entry = _StaticFamily(scanned, _FamilyMembers(frozenset(names), open_ended=True))
            self._static_families[receiver] = entry
            return entry
        external = {
            base
            for cls in scanned
            for base in index.classes_by_fqn[cls].resolved_bases
            if base not in index.classes_by_fqn
        }
        open_ended = False
        for cls in external:
            ancestry = installed_external_ancestry(cls, self._unscanned, self._external)
            if ancestry is None:
                open_ended = True
                continue
            names |= ancestry.member_names
            open_ended |= not ancestry.proves_member_absence or any(
                ancestor in _DYNAMIC_ATTRIBUTE_BAG_BASES
                for ancestor in ancestry.qualified_names
            )
            if any(
                ancestor in _ABC_BASE_QUALIFIED_NAMES
                for ancestor in ancestry.qualified_names
            ):
                names |= _ABC_META_MEMBERS
        entry = _StaticFamily(
            scanned,
            _FamilyMembers(
                frozenset(names),
                open_ended=open_ended or bool(names & _DYNAMIC_ATTRIBUTE_HOOKS),
            ),
        )
        self._static_families[receiver] = entry
        return entry

    def family(self, receiver: str) -> _FamilyMembers:
        if receiver not in self._families:
            self._families[receiver] = self._family(receiver)
        return self._families[receiver]

    def _family(self, receiver: str) -> _FamilyMembers:
        static = self._static_family(receiver)
        assigned_names = {
            name for cls in static.scanned for name in self._assigned.get(cls, ())
        }
        if not assigned_names:
            return static.members
        merged = static.members.names | assigned_names
        return _FamilyMembers(
            merged,
            open_ended=static.members.open_ended or bool(merged & _DYNAMIC_ATTRIBUTE_HOOKS),
        )

    def _family_read_coverage(self, receiver: str, name: str) -> ReadCoverage:
        """Combine static and per-name write evidence without copying a namespace per read."""
        static = self._static_family(receiver)
        return static.members.read_coverage(
            name,
            assigned=not static.scanned.isdisjoint(self._assigned_receivers_for_name(name)),
            dynamic=self._has_dynamic_assigned_hook(static.scanned),
        )

    def _assigned_receivers_for_name(self, name: str) -> frozenset[str]:
        """Resolve only the `WriteAccess` sites for `name`, avoiding a full-repo write scan."""
        cached = self._assigned_by_name.get(name)
        if cached is not None:
            return cached
        sites = self.index.accesses_for_names(frozenset((name,)), WriteAccess).get(name, ())
        receivers = frozenset(
            receiver
            for _path, _line, _scope, _mode, _hint, _loop, receiver in sites
            if receiver
        )
        self._assigned_by_name[name] = receivers
        return receivers

    @cached_property
    def _dynamic_hook_assigned_receivers(self) -> frozenset[str]:
        """Receivers that dynamically assign any `_DYNAMIC_ATTRIBUTE_HOOKS` member."""
        by_name = self.index.accesses_for_names(_DYNAMIC_ATTRIBUTE_HOOKS, WriteAccess)
        return frozenset(
            receiver
            for sites in by_name.values()
            for _path, _line, _scope, _mode, _hint, _loop, receiver in sites
            if receiver
        )

    def _has_dynamic_assigned_hook(self, scanned: frozenset[str]) -> bool:
        return not scanned.isdisjoint(self._dynamic_hook_assigned_receivers)

    @cached_property
    def _classes_by_simple_name(self) -> dict[str, tuple[str, ...]]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for fqn in self.index.classes_by_fqn:
            grouped[fqn.rsplit(".", 1)[-1]].append(fqn)
        return {name: tuple(fqns) for name, fqns in grouped.items()}

    def _is_class_descriptor_member_read(self, hint: str, name: str) -> bool:
        """Return True when `hint.name` reads a descriptor attribute (e.g. `Cls.prop.attrname`
        or `Cls.prop.fget`) on a class-level `@property` / `@cached_property` descriptor."""
        if name not in _DESCRIPTOR_OBJECT_MEMBERS:
            return False
        owner_part, sep, prop_name = hint.rpartition(".")
        if not sep or not owner_part or not prop_name:
            return False
        index = self.index
        candidate_fqns: tuple[str, ...]
        if owner_part in index.classes_by_fqn:
            candidate_fqns = (owner_part,)
        else:
            simple = owner_part.rsplit(".", 1)[-1]
            candidate_fqns = self._classes_by_simple_name.get(simple, ())
        for cls_fqn in candidate_fqns:
            for ancestor in index.c3_mro(cls_fqn):
                record = index.classes_by_fqn.get(ancestor)
                if record is None:
                    continue
                for member in record.members:
                    if member[0] == prop_name and member[1] == "property":
                        return True
        return False

    def _family_lacks(self, receiver: str, name: str) -> bool:
        """Check static declarations first, then per-name `WriteAccess` sites without
        materializing repo-wide `_assigned` across thousands of unrelated write names."""
        static = self._static_family(receiver)
        if not static.members.lacks(name):
            return False
        if not static.scanned.isdisjoint(self._assigned_receivers_for_name(name)):
            return False
        return not self._has_dynamic_assigned_hook(static.scanned)

    def source_coverage(
        self, path: str, first_line: int, last_line: int,
    ) -> SourceMemberReadCoverage:
        """Inspect only the recorded reads in the displayed source span, without parsing again."""
        index = self.index
        by_path = index.accesses_by_path(ReadAccess)
        reads: list[MemberReadCoverage] = []
        for site in by_path.get(path, ()):
            name, line, scope, _mode, hint, _loop, _receiver, _chain = site
            if not first_line <= line <= last_line:
                continue
            if name.startswith("__") and name.endswith("__"):
                continue
            receiver = index.resolve_access_receiver(site)
            coverage: ReadCoverage = UnresolvedReceiverReadCoverage()
            mro: tuple[str, ...] = ()
            if receiver in index.classes_by_fqn:
                if self._is_class_descriptor_member_read(hint, name):
                    coverage = DeclaredFamilyReadCoverage()
                else:
                    coverage = self._family_read_coverage(receiver, name)
                mro = index.c3_mro(receiver)
            reads.append(MemberReadCoverage(
                location=f"{index.relpath(path)}:{line}", scope=scope,
                expr=f"{hint}.{name}", member=name, receiver=receiver,
                mro=mro, coverage=coverage,
            ))
        return SourceMemberReadCoverage(
            location=f"{index.relpath(path)}:{first_line}-{last_line}",
            indexed=path in index.field_accesses_by_path,
            reads=tuple(reads),
        )

    def _build_read(
        self, path: str, line: int, scope: str, hint: str, name: str, receiver: str
    ) -> StaleMemberRead:
        return StaleMemberRead(
            location=f"{self.index.relpath(path)}:{line}",
            scope=scope,
            expression=f"{hint}.{name}",
            member=name,
            receiver=receiver,
        )

    def reads(
        self,
        within: Collection[str] = (),
        *,
        include_site: Callable[[str, int], bool] | None = None,
    ) -> tuple[StaleMemberRead, ...]:
        """Every stale read, or only those in the source files `within` names."""

        index = self.index
        files = frozenset(within)
        found: list[StaleMemberRead] = []
        if files:
            by_path = index.accesses_by_path(ReadAccess)
            for path in sorted(files):
                rel_path = index.relpath(path)
                for site in by_path.get(path, ()):
                    name, line, scope, _mode, hint, _loop, _receiver, _chain = site
                    if name.startswith("__") and name.endswith("__"):
                        continue
                    if include_site is not None and not include_site(rel_path, line):
                        continue
                    receiver = index.resolve_access_receiver(site)
                    if receiver not in index.classes_by_fqn:
                        continue
                    if self._family_lacks(receiver, name) and not self._is_class_descriptor_member_read(hint, name):
                        found.append(self._build_read(path, line, scope, hint, name, receiver))
            return tuple(sorted(found, key=lambda read: read.location))
        for name, sites in index.accesses_by_name(ReadAccess).items():
            if name.startswith("__") and name.endswith("__"):
                continue
            for path, line, scope, _mode, hint, _loop, receiver in sites:
                if receiver not in index.classes_by_fqn:
                    continue
                if self.family(receiver).lacks(name) and not self._is_class_descriptor_member_read(hint, name):
                    found.append(self._build_read(path, line, scope, hint, name, receiver))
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
            or (method == "__init__" and record.dataclass_flags[0] and record.dataclass_init_enabled)
        ]
        accepted: set[str] = set()
        for function in reachable:
            signature = index.signature_for(function)
            if signature is None or signature[1]:
                return None
            accepted |= signature[0]
        return frozenset(accepted)

    def keywords(self, within: Collection[str] = ()) -> tuple[StaleKeywordArgument, ...]:
        """Every stale keyword in scope, sharing each callee/receiver's signature answer
        within this query. Calls without keywords cannot contribute a finding.
        """

        index = self.index
        files = frozenset(within)
        found: list[StaleKeywordArgument] = []
        accepted_by_target: dict[tuple[str, str], frozenset[str] | None] = {}
        for module in index.modules:
            if files and module.source_path not in files:
                continue
            for owner_key, member, keywords, line, scope, _leading in module.call_shapes:
                if not keywords:
                    continue
                func_fqn, receiver, _bound = index.callee(owner_key, member)
                if not func_fqn:
                    continue
                target = func_fqn, receiver
                if target not in accepted_by_target:
                    accepted_by_target[target] = self._accepted_keywords(func_fqn, receiver)
                accepted = accepted_by_target[target]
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

    def missing_arguments(
        self, within: Collection[str] = ()
    ) -> tuple[MissingRequiredArgument, ...]:
        """Every dataclass construction call omitting a required parameter of its generated
        `__init__` (including inherited dataclass fields)."""

        index = self.index
        files = frozenset(within)
        found: list[MissingRequiredArgument] = []
        for module in index.modules:
            if files and module.source_path not in files:
                continue
            for (
                owner_key,
                keywords,
                positional_count,
                has_unpacking,
                is_class_receiver,
                line,
                scope,
            ) in module.class_calls:
                if has_unpacking or not owner_key.startswith("@F:"):
                    continue
                cls_fqn = index._resolve_class_fqn(owner_key[3:]) or ""
                if not cls_fqn:
                    continue
                dc_sig = index.dataclass_init_signature(cls_fqn)
                if dc_sig is None or not dc_sig.required_params:
                    continue
                required = dc_sig.required_params
                if is_class_receiver:
                    sub_sigs = [
                        index.dataclass_init_signature(sub.fqn)
                        for sub in index.all_subclasses(cls_fqn)
                    ]
                    if any(sub_sig is None for sub_sig in sub_sigs):
                        continue
                    sub_required_names = [
                        frozenset(name for name, _, _ in sub_sig.required_params)
                        for sub_sig in sub_sigs
                        if sub_sig is not None
                    ]
                    required = tuple(
                        item
                        for item in required
                        if all(item[0] in names for names in sub_required_names)
                    )
                callee = f"{dc_sig.owner_fqn}.__init__"
                for param_name in dc_sig.unsatisfied_required(
                    required, frozenset(keywords), positional_count
                ):
                    found.append(
                        MissingRequiredArgument(
                            location=f"{index.relpath(module.source_path)}:{line}",
                            scope=scope,
                            callee=callee,
                            parameter=param_name,
                        )
                    )
        return tuple(sorted(found, key=lambda stale: stale.location))

    def unresolved_imports(self) -> tuple[UnresolvedImport, ...]:
        """Imported names whose target module is indexed (including `--with` siblings)
        but does not bind that name."""

        index = self.index
        parsed_modules = tuple(
            index.module_parsed_source(module_name)
            for module_name in sorted(index.modules_by_name)
        )
        tree = ModuleTree(parsed_modules)
        found: list[UnresolvedImport] = []
        for parsed in parsed_modules:
            found.extend(tree.unresolved(parsed))
        return tuple(
            sorted(found, key=lambda item: (item.file_path, item.lineno, item.module, item.name))
        )


class StaleMembersQueryVerb(MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb):
    verb_name = "stale-members"
    help_text = (
        "Whole-repo reads of members no class of their receiver's family declares "
        "(callers left on a renamed, split or deleted member)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        ResultLimit.add_argument(
            parser, default=0, what="Max stale reads/keywords per section"
        )

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stale = StaleReferences(index)
        reads = [read for read in stale.reads() if cls.in_scope(args, read.location)]
        keywords = [
            keyword for keyword in stale.keywords() if cls.in_scope(args, keyword.location)
        ]
        missing = [
            item for item in stale.missing_arguments() if cls.in_scope(args, item.location)
        ]
        unresolved = [
            item
            for item in stale.unresolved_imports()
            if cls.in_scope(args, f"{index.relpath(item.file_path)}:{item.lineno}")
        ]
        limit: ResultLimit = args.limit
        shown_reads = limit.take(reads)
        shown_keywords = limit.take(keywords)
        shown_missing = limit.take(missing)
        shown_unresolved = limit.take(unresolved)
        lines = [
            cls.heading(index, args),
            (
                f"  summary: stale_reads={len(reads)} | stale_keywords={len(keywords)}"
                f" | missing_arguments={len(missing)}"
                f" | unresolved_imports={len(unresolved)}"
            ),
            "",
            f"[READS OF UNDECLARED MEMBERS] ({len(reads)}):",
            *(read.line() for read in shown_reads),
            *limit.more(len(reads), "  "),
            "",
            f"[KEYWORDS NO CALLEE ACCEPTS] ({len(keywords)}):",
            *(keyword.line() for keyword in shown_keywords),
            *limit.more(len(keywords), "  "),
            *(
                (
                    "",
                    f"[MISSING REQUIRED ARGUMENTS] ({len(missing)}):",
                    *(item.line() for item in shown_missing),
                    *limit.more(len(missing), "  "),
                )
                if missing
                else ()
            ),
            *(
                (
                    "",
                    f"[UNRESOLVED IMPORTED NAMES] ({len(unresolved)}):",
                    *(
                        f"  {index.relpath(item.file_path)}:{item.lineno} "
                        f"from {item.module} import {item.name}"
                        for item in shown_unresolved
                    ),
                    *limit.more(len(unresolved), "  "),
                )
                if unresolved
                else ()
            ),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(args.in_subtrees),
                "stale_reads": [read.to_payload() for read in shown_reads],
                "stale_reads_total": len(reads),
                "stale_keywords": [keyword.to_payload() for keyword in shown_keywords],
                "stale_keywords_total": len(keywords),
                "missing_arguments": [item.to_payload() for item in shown_missing],
                "missing_arguments_total": len(missing),
                "unresolved_imports": [
                    {
                        "location": f"{index.relpath(item.file_path)}:{item.lineno}",
                        "file_path": index.relpath(item.file_path),
                        "lineno": item.lineno,
                        "module": item.module,
                        "name": item.name,
                    }
                    for item in shown_unresolved
                ],
                "unresolved_imports_total": len(unresolved),
            },
        )
