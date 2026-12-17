"""Track C of `nra query parallel-paths`: one state role declared by several owners.

Function motifs (Track B) see what code *does*. A role such as "the accepted best checkpoint"
is often not a function at all: one stage declares `_BestCheckpoint(val_ce, step, state)`,
another keeps `best_state`, `best_step`, `best_val_loss` as loose instance fields, a third
rebinds `best_obj`, `best_step`, `best_state` through `nonlocal` in a closure. Each owner
names its slots with one shared leading word; the words after it (`step`, `state`, `val`,
`loss`) are the role's fields. Owners whose slot groups share a leading word and overlap in
their field words restate one state role; a declared class or a base class among them is the
existing owner the others fold into.
"""

from __future__ import annotations

import ast
from functools import singledispatchmethod
import sqlite3
from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
import pickle
import os
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from itertools import combinations
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    DeclareAccess,
    ReadAccess,
    WriteAccess,
    matches_subtrees,
)
from nominal_refactor_advisor.query_report_rows import QueryReportRow, TextReportRow
from nominal_refactor_advisor.query_verbs.shared_members import (
    SharedDeclarations,
    _pascal_token,
)

_CAMEL_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+")
_MIN_SHARED_WORDS = 2
_MIN_ROLE_WORD = 3
_MAX_VALUE_TYPE_FIELDS = 6
"""Dataclasses up to this many fields count as value types a prefixed slot group can restate."""
_GENERIC_FIELD_NAMES = frozenset(
    {
        "after", "before", "data", "id", "key", "kind", "line", "location", "name", "node", "path",
        "root", "scope", "source", "text", "type", "value",
    }
)
"""Field names too common to identify a value type alone: `(line, name)` or `(name, value)` matches
prefixed pairs by coincidence; a type needs at least one specific field to own a role."""


def _slot_words(name: str) -> tuple[str, ...]:
    return tuple(word for word in name.strip("_").lower().split("_") if word)


def _class_role_word(class_fqn: str) -> str:
    """The leading word of a class name, the role it declares (`_BestCheckpoint` -> `best`);
    empty when that word is too short to name a role."""
    words = _CAMEL_WORD.findall(class_fqn.rsplit(".", 1)[-1])
    role = words[0].lower() if words else ""
    return role if len(role) >= _MIN_ROLE_WORD else ""


def _by_leading_word(names: Iterable[str]) -> dict[str, frozenset[str]]:
    """Names grouped by their first `_` word, keeping groups of two or more under a role-sized word."""
    groups: dict[str, set[str]] = defaultdict(set)
    for name in names:
        words = _slot_words(name)
        if len(words) >= 2:
            groups[words[0]].add(name)
    return {
        token: frozenset(slots)
        for token, slots in groups.items()
        if len(token) >= _MIN_ROLE_WORD and len(slots) >= 2
    }


@dataclass
class _RoleBuckets:
    """Slot groups sorted by what their form does in a cluster."""

    holders: list[StateSlotGroup] = field(default_factory=list)
    declared: list[StateSlotGroup] = field(default_factory=list)
    owners: list[StateSlotGroup] = field(default_factory=list)
    copies: list[StateSlotGroup] = field(default_factory=list)


class _StateOwnerForm(ABC, metaclass=AutoRegisterMeta):
    """How one owner holds a state role's slots."""

    __registry_key__ = "form_name"
    __skip_if_no_key__ = True
    form_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def describe(cls, group: StateSlotGroup) -> str: ...

    @classmethod
    def place_for_clustering(cls, group: StateSlotGroup, buckets: _RoleBuckets) -> None:
        """Groups that hold state join clusters by overlapping each other."""
        buckets.holders.append(group)

    @classmethod
    def place_by_ownership(cls, group: StateSlotGroup, buckets: _RoleBuckets) -> None:
        """A group is a copy of the role unless its form already owns it."""
        buckets.copies.append(group)

    @classmethod
    def spelled_out_fields(cls, group: StateSlotGroup) -> tuple[StateSlotGroup, ...]:
        """The group, when its slots are prefixed fields one value-typed field could replace."""
        return (group,)


class _RoleOwnerForm(_StateOwnerForm):
    """Forms that already own the role: the copies fold into them."""

    @classmethod
    def place_by_ownership(cls, group: StateSlotGroup, buckets: _RoleBuckets) -> None:
        buckets.owners.append(group)


class _DeclaredStateClass(_RoleOwnerForm):
    form_name = "declared class"

    @classmethod
    def spelled_out_fields(cls, group: StateSlotGroup) -> tuple[StateSlotGroup, ...]:
        """A class named for the role holds its slots as its own fields, not prefixed ones."""
        return ()

    @classmethod
    def describe(cls, group: StateSlotGroup) -> str:
        return f"class {group.owner_name} declares {', '.join(group.slots)}"

    @classmethod
    def place_for_clustering(cls, group: StateSlotGroup, buckets: _RoleBuckets) -> None:
        """A class named `RouterTracker` shares a prefix with `router_head`, not necessarily a
        role, so declared classes attach to a cluster only after it forms."""
        buckets.declared.append(group)


class _InheritedFields(_RoleOwnerForm):
    form_name = "base-class fields"

    @classmethod
    def describe(cls, group: StateSlotGroup) -> str:
        return f"base {group.owner_name} already declares {', '.join(group.slots)} for its subclasses"


class _LooseInstanceFields(_StateOwnerForm):
    form_name = "loose fields"

    @classmethod
    def describe(cls, group: StateSlotGroup) -> str:
        return f"{group.owner_name} keeps loose fields {', '.join(group.slots)}"


class _ClosureState(_StateOwnerForm):
    form_name = "closure"

    @classmethod
    def describe(cls, group: StateSlotGroup) -> str:
        return f"{group.owner_name} rebinds nonlocal {', '.join(group.slots)}"


@dataclass(frozen=True)
class StateSlotGroup:
    """One owner's slots sharing a leading word, with where they are written and read."""

    owner: str
    form: type[_StateOwnerForm]
    token: str
    slots: tuple[str, ...]
    location: str
    writers: tuple[str, ...]
    readers: tuple[str, ...]

    @classmethod
    def of(
        cls,
        owner: str,
        form: type[_StateOwnerForm],
        token: str,
        slots: Iterable[str],
        location: str,
        writers: Iterable[str],
        readers: Iterable[str],
    ) -> StateSlotGroup:
        return cls(
            owner, form, token, tuple(sorted(slots)), location,
            tuple(sorted(set(writers))), tuple(sorted(set(readers))),
        )

    @property
    def key(self) -> str:
        return f"{self.owner}:{self.token}:{','.join(self.slots)}"

    @property
    def suffixes(self) -> frozenset[str]:
        """Slot names without their leading word: `owner_file_path` -> `file_path`."""
        return frozenset(
            "_".join(words[1:]) if words[:1] == (self.token,) else "_".join(words)
            for words in map(_slot_words, self.slots)
        )

    @property
    def owner_name(self) -> str:
        return self.owner.rsplit(".", 1)[-1]

    @property
    def field_words(self) -> frozenset[str]:
        words: set[str] = set()
        for slot in self.slots:
            parts = _slot_words(slot)
            words.update(parts[1:] if parts and parts[0] == self.token else parts)
        return frozenset(words)

    def shares_role_with(self, other: StateSlotGroup) -> bool:
        return self.owner != other.owner and (
            len(self.field_words & other.field_words) >= _MIN_SHARED_WORDS
        )

    def covers_role(self, role_words: frozenset[str]) -> bool:
        """Whether this group declares at least half of a role's fields (and two of them)."""
        needed = max(_MIN_SHARED_WORDS, (len(role_words) + 1) // 2)
        return len(self.field_words & role_words) >= needed

    def line_text(self, new_keys: frozenset[str] = frozenset()) -> str:
        lifecycle = ""
        if self.writers:
            lifecycle += f"; written in {', '.join(self.writers[:4])}"
        if self.readers:
            lifecycle += f"; read in {', '.join(self.readers[:4])}"
        mark = "+" if self.key in new_keys else "-"
        return f"    {mark} [{self.form.form_name}] {self.form.describe(self)} ({self.location}){lifecycle}"


@dataclass(frozen=True)
class StateShapeCluster(QueryReportRow):
    """Owners whose slot groups restate one state role."""

    token: str
    shared_words: tuple[str, ...]
    declared_owners: tuple[str, ...]
    owner_count: int
    members: tuple[str, ...]
    codemod_hint: str

    def slot_lines(
        self, groups: Sequence[StateSlotGroup], new_keys: frozenset[str] = frozenset()
    ) -> list[str]:
        owner_note = (
            f"  existing owner: {', '.join(self.declared_owners)}"
            if self.declared_owners
            else "  no declared owner yet"
        )
        header = (
            f"  [{self.token}_*] {self.owner_count} owners restate one state role; shared fields: "
            f"{', '.join(self.shared_words)} |{owner_note}"
        )
        return [
            header,
            *(group.line_text(new_keys) for group in groups),
            f"    Next: {self.codemod_hint}",
        ]


@dataclass
class _SlotLedger:
    """Instance slots per class, with the methods that write and read each one."""

    slots: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    writers: dict[tuple[str, str], set[str]] = field(default_factory=lambda: defaultdict(set))
    readers: dict[tuple[str, str], set[str]] = field(default_factory=lambda: defaultdict(set))
    locations: dict[str, str] = field(default_factory=dict)

    def add_slot(self, owner: str, name: str, location: str) -> None:
        self.slots[owner].add(name)
        self.locations.setdefault(owner, location)

    def methods(self, table: Mapping[tuple[str, str], set[str]], owner: str, slots: Iterable[str]) -> set[str]:
        return {method for slot in slots for method in table.get((owner, slot), ())}


class _SlotAccess(ABC, metaclass=AutoRegisterMeta):
    """What one field-access mode of the query index contributes to the slot ledger."""

    __registry__: ClassVar[dict[str, type[_SlotAccess]]]
    __registry_key__: ClassVar[str] = "mode_name"
    mode_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def record_site(
        cls,
        ledger: _SlotLedger,
        index: RepositoryQueryIndex,
        classes_by_fqn: Mapping[str, object],
        site: tuple[str, int, str, str, str, int, str, str],
        rel_file: str,
    ) -> None: ...


class _DeclaredSlot(_SlotAccess):
    mode_name = DeclareAccess.label

    @classmethod
    def record_site(
        cls,
        ledger: _SlotLedger,
        index: RepositoryQueryIndex,
        classes_by_fqn: Mapping[str, object],
        site: tuple[str, int, str, str, str, int, str, str],
        rel_file: str,
    ) -> None:
        receiver = index.resolve_access_receiver(site)
        if receiver in classes_by_fqn:
            ledger.add_slot(receiver, site[0], f"{rel_file}:{site[1]}")


class _WrittenSlot(_SlotAccess):
    mode_name = WriteAccess.label

    @classmethod
    def record_site(
        cls,
        ledger: _SlotLedger,
        index: RepositoryQueryIndex,
        classes_by_fqn: Mapping[str, object],
        site: tuple[str, int, str, str, str, int, str, str],
        rel_file: str,
    ) -> None:
        if site[4] != "self":
            return
        receiver = index.resolve_access_receiver(site)
        if receiver in classes_by_fqn:
            ledger.add_slot(receiver, site[0], f"{rel_file}:{site[1]}")
            ledger.writers[receiver, site[0]].add(site[2].rsplit(".", 1)[-1])


class _ReadSlot(_SlotAccess):
    mode_name = ReadAccess.label

    @classmethod
    def record_site(
        cls,
        ledger: _SlotLedger,
        index: RepositoryQueryIndex,
        classes_by_fqn: Mapping[str, object],
        site: tuple[str, int, str, str, str, int, str, str],
        rel_file: str,
    ) -> None:
        if site[4] != "self":
            return
        receiver = index.resolve_access_receiver(site)
        if receiver in classes_by_fqn:
            ledger.readers[receiver, site[0]].add(site[2].rsplit(".", 1)[-1])


@dataclass(frozen=True)
class _SlotCollector:
    """Per-owner slot groups from the query index (classes) and the source (closures)."""

    index: RepositoryQueryIndex
    subtrees: tuple[str, ...]

    def _in_scope(self, src_path: str) -> bool:
        return not self.subtrees or matches_subtrees(self.index.relpath(src_path), self.subtrees)

    def _ledger(self) -> _SlotLedger:
        ledger = _SlotLedger()
        index = self.index
        classes_by_fqn = index.classes_by_fqn
        registry = dict(_SlotAccess.__registry__)
        relpath = index.relpath
        subtrees = self.subtrees
        fields_by_path = index.field_accesses_by_path
        for mod in index.modules:
            src_path = mod.source_path
            rel_file = relpath(src_path)
            if subtrees and not matches_subtrees(rel_file, subtrees):
                continue
            for site in fields_by_path.get(src_path, ()):
                access = registry.get(site[3])
                if access is not None:
                    access.record_site(ledger, index, classes_by_fqn, site, rel_file)
        return ledger

    def class_groups(self) -> Iterable[StateSlotGroup]:
        ledger = self._ledger()
        for owner, written_slots in ledger.slots.items():
            inherited = {
                slot
                for ancestor in self.index.c3_mro(owner)[1:]
                for slot in ledger.slots.get(ancestor, ())
            }
            owner_slots = written_slots - inherited
            if len(owner_slots) < 2:
                continue
            by_token = _by_leading_word(owner_slots)
            role_word = _class_role_word(owner)
            groups: dict[str, tuple[type[_StateOwnerForm], frozenset[str]]] = {
                token: (
                    _InheritedFields if self.index.all_subclasses(owner) else _LooseInstanceFields,
                    token_slots,
                )
                for token, token_slots in by_token.items()
            }
            if role_word and role_word not in by_token:
                groups[role_word] = (_DeclaredStateClass, frozenset(owner_slots))
            for token, (form, token_slots) in groups.items():
                yield StateSlotGroup.of(
                    owner, form, token, token_slots, ledger.locations.get(owner, ""),
                    ledger.methods(ledger.writers, owner, token_slots),
                    ledger.methods(ledger.readers, owner, token_slots),
                )

    def closure_groups(self) -> Iterable[StateSlotGroup]:
        scoped = [
            (module.source_path, module.import_name)
            for module in self.index.modules
            if self._in_scope(module.source_path)
        ]
        facts_by_path = _load_file_ast_facts_batch(scoped)
        for src_path, _import_name in scoped:
            nonlocal_facts = facts_by_path[src_path][0]
            if not nonlocal_facts:
                continue
            rel_path = self.index.relpath(src_path)
            for owner, names, writers, line in nonlocal_facts:
                for token, slots in _by_leading_word(names).items():
                    yield StateSlotGroup.of(
                        owner, _ClosureState, token, slots, f"{rel_path}:{line}", writers, ()
                    )


@dataclass
class _NonlocalVisitor:
    """Nonlocal names per enclosing function, named by its full dotted scope, with the nested
    functions that rebind them."""

    scope: list[str]
    found: dict[str, tuple[set[str], set[str], int]]

    def walk_body(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self._walk_stmt(stmt)

    @singledispatchmethod
    def _walk_stmt(self, stmt: ast.stmt) -> None:
        return None

    @_walk_stmt.register
    def _walk_nonlocal(self, stmt: ast.Nonlocal) -> None:
        owner = ".".join(self.scope[:-1])
        names, writers, _line = self.found.setdefault(owner, (set(), set(), stmt.lineno))
        names.update(stmt.names)
        writers.add(self.scope[-1])

    @_walk_stmt.register(ast.FunctionDef)
    @_walk_stmt.register(ast.AsyncFunctionDef)
    @_walk_stmt.register(ast.ClassDef)
    def _walk_scoped(self, stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(stmt.name)
        self.walk_body(stmt.body)
        self.scope.pop()

    @_walk_stmt.register(ast.If)
    @_walk_stmt.register(ast.For)
    @_walk_stmt.register(ast.AsyncFor)
    @_walk_stmt.register(ast.While)
    def _walk_branch(self, stmt: ast.If | ast.For | ast.AsyncFor | ast.While) -> None:
        self.walk_body(stmt.body)
        if stmt.orelse:
            self.walk_body(stmt.orelse)

    @_walk_stmt.register(ast.With)
    @_walk_stmt.register(ast.AsyncWith)
    def _walk_with(self, stmt: ast.With | ast.AsyncWith) -> None:
        self.walk_body(stmt.body)

    @_walk_stmt.register(ast.Try)
    @_walk_stmt.register(ast.TryStar)
    def _walk_try(self, stmt: ast.Try | ast.TryStar) -> None:
        self.walk_body(stmt.body)
        for handler in stmt.handlers:
            self.walk_body(handler.body)
        if stmt.orelse:
            self.walk_body(stmt.orelse)
        if stmt.finalbody:
            self.walk_body(stmt.finalbody)

    @_walk_stmt.register
    def _walk_match(self, stmt: ast.Match) -> None:
        for case in stmt.cases:
            self.walk_body(case.body)


def find_state_shape_clusters(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    target_filter: str,
) -> list[tuple[StateShapeCluster, tuple[StateSlotGroup, ...]]]:
    """Group owners' slot groups by leading word, joined where their field words overlap."""

    collector = _SlotCollector(index, tuple(subtrees))
    by_token: dict[str, list[StateSlotGroup]] = defaultdict(list)
    for group in (*collector.class_groups(), *collector.closure_groups()):
        by_token[group.token].append(group)

    clusters: list[tuple[StateShapeCluster, tuple[StateSlotGroup, ...]]] = []
    for token, groups in sorted(by_token.items()):
        for component in _role_clusters(groups):
            if target_filter and not _names_target(token, component, target_filter):
                continue
            row = _cluster_row(token, component)
            if row is not None:
                clusters.append(row)
    clusters.sort(key=lambda item: (-item[0].owner_count * max(len(item[0].shared_words), 1), item[0].token))
    return clusters


@dataclass(frozen=True)
class ValueTypeRestatement(TextReportRow):
    """Loose prefixed fields that together restate a value type the repository declares."""

    value_type: str
    uses: int
    fields: tuple[str, ...]
    restated_by: tuple[str, ...]

    def lines(self) -> list[str]:
        short = self.value_type.rsplit(".", 1)[-1]
        return [
            f"  {short}({', '.join(self.fields)}) [{self.location}], already used {self.uses}x, "
            f"restated by {len(self.restated_by)} owner(s):",
            *(f"    - {item}" for item in self.restated_by),
            f"    Next: replace each prefixed group with one field typed `{short}`",
        ]


def find_value_type_restatements(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    target_filter: str,
) -> list[ValueTypeRestatement]:
    """Prefixed slot groups (`owner_file_path`, `owner_line`, `owner_symbol`) holding every field
    of a small declared dataclass (`SourceLocation(file_path, line, symbol)`): the value type
    exists, and each owner spells it out field by field instead of holding one.

    A dataclass counts as a value type only when the repository already passes it around (a
    field typed with it, or a subclass of it); two private records that happen to share field
    names are a coincidence, not an owner. Among several with the same fields, the most used
    one is the owner."""

    uses: Counter[str] = Counter()
    for record in index.classes_by_fqn.values():
        for value_type, _elem in index.class_member_types(record.fqn).values():
            uses[value_type] += 1
        for ancestor in index.c3_mro(record.fqn)[1:]:
            uses[ancestor] += 1
    value_types: dict[str, frozenset[str]] = {}
    for record in index.classes_by_fqn.values():
        fields = frozenset(
            field[0]
            for ancestor in index.c3_mro(record.fqn)
            if (anc := index.classes_by_fqn.get(ancestor)) is not None
            for field in anc.dataclass_fields
        )
        if uses[record.fqn] and _identifies_a_role(fields):
            value_types[record.fqn] = fields
    collector = _SlotCollector(index, tuple(subtrees))
    restated: dict[str, list[StateSlotGroup]] = defaultdict(list)
    spelled_out = (
        group
        for slot_group in (*collector.class_groups(), *collector.closure_groups())
        for group in slot_group.form.spelled_out_fields(slot_group)
    )
    for group in spelled_out:
        matches = [
            fqn for fqn, fields in value_types.items()
            if fields <= group.suffixes
            and 2 * len(fields) >= len(group.slots)
            and group.owner not in (fqn, *index.c3_mro(group.owner)[1:])
        ]
        if matches:
            best = max(matches, key=lambda fqn: (len(value_types[fqn]), uses[fqn], fqn))
            restated[best].append(group)
    rows = [
        ValueTypeRestatement(
            location=_class_location(index, fqn),
            value_type=fqn,
            uses=uses[fqn],
            fields=tuple(sorted(value_types[fqn])),
            restated_by=tuple(
                f"{group.token}_* in {group.owner_name} ({group.location}): {', '.join(group.slots)}"
                for group in sorted(groups, key=lambda group: group.owner)
            ),
        )
        for fqn, groups in restated.items()
        if not target_filter or target_filter in fqn or any(target_filter in g.owner for g in groups)
    ]
    rows.sort(key=lambda row: (-len(row.restated_by), row.value_type))
    return rows


def _identifies_a_role(fields: frozenset[str]) -> bool:
    """Small enough to be a value type, with at least one field more specific than `name`."""
    return _MIN_SHARED_WORDS <= len(fields) <= _MAX_VALUE_TYPE_FIELDS and not fields <= _GENERIC_FIELD_NAMES


def _class_location(index: RepositoryQueryIndex, cls_fqn: str) -> str:
    record = index.classes_by_fqn[cls_fqn]
    return f"{index.relpath(index.module_source_path(record.owner_module))}:{record.start_line}"


def _names_target(token: str, component: Sequence[StateSlotGroup], target_filter: str) -> bool:
    return token == target_filter.lower() or any(target_filter in group.owner for group in component)


def _cluster_row(
    token: str, component: Sequence[StateSlotGroup]
) -> tuple[StateShapeCluster, tuple[StateSlotGroup, ...]] | None:
    buckets = _RoleBuckets()
    for group in component:
        group.form.place_by_ownership(group, buckets)
    owner_count = len({group.owner for group in component})
    if owner_count < 2 or not buckets.copies:
        return None
    shared = _shared_words(component)
    owners = sorted(buckets.owners, key=lambda group: (-len(group.field_words & shared), group.owner))
    declared = tuple(f"{group.owner_name} ({group.location})" for group in owners)
    ordered = (*owners, *sorted(buckets.copies, key=lambda group: group.owner))
    distinct_files = len({group.location.split(":", 1)[0] for group in ordered})
    copy_count = len(buckets.copies)
    target_copies = buckets.copies if owners else ordered[1:]
    est_removable_loc = sum(
        max(len(group.slots), len(shared), 1)
        for group in target_copies
    )
    caller_sites = sum(len(group.writers) + len(group.readers) for group in target_copies)
    copy_preview = ", ".join(
        group.owner_name for group in sorted(buckets.copies, key=lambda group: group.owner)[:4]
    )
    if owners:
        target_file = owners[0].location.split(":", 1)[0]
        hint = (
            f"fold {copy_count} owner(s) ({caller_sites} caller/read-write site(s)) across "
            f"{distinct_files} file(s) (~{est_removable_loc} removable LOC) into "
            f"{owners[0].owner_name} ({target_file}): copies=[{copy_preview}]"
        )
    else:
        hint = (
            f"declare one `{token.title()}State` dataclass owning {', '.join(sorted(shared)[:6])} "
            f"and fold {owner_count} owner(s) ({caller_sites} caller/read-write site(s)) across "
            f"{distinct_files} file(s) (~{est_removable_loc} removable LOC)"
        )
    return (
        StateShapeCluster(
            location=ordered[0].location,
            token=token,
            shared_words=tuple(sorted(shared)),
            declared_owners=declared,
            owner_count=owner_count,
            members=tuple(group.form.describe(group) for group in ordered),
            codemod_hint=hint,
        ),
        ordered,
    )


def _shared_words(groups: Iterable[StateSlotGroup]) -> frozenset[str]:
    """Field words two or more of the groups use: the role's fields."""
    counts: dict[str, int] = defaultdict(int)
    for group in groups:
        for word in group.field_words:
            counts[word] += 1
    return frozenset(word for word, count in counts.items() if count >= 2)


def _role_clusters(groups: Sequence[StateSlotGroup]) -> list[list[StateSlotGroup]]:
    """Components over the slot groups that hold state (fields, base-class fields, closures),
    joined only by strong overlap (two shared field words), so one generic word never chains
    unrelated owners together. A declared class joins a formed component when it covers half
    of the component's role fields.
    """

    buckets = _RoleBuckets()
    for group in groups:
        group.form.place_for_clustering(group, buckets)
    holders = buckets.holders
    component_of = list(range(len(holders)))

    def root(position: int) -> int:
        path = [position]
        for _hop in range(len(holders)):
            parent = component_of[path[-1]]
            if parent == path[-1]:
                break
            path.append(parent)
        for item in path:
            component_of[item] = path[-1]
        return path[-1]

    for left in range(len(holders)):
        for right in range(left + 1, len(holders)):
            if holders[left].shares_role_with(holders[right]):
                component_of[root(left)] = root(right)
    by_root: dict[int, list[StateSlotGroup]] = defaultdict(list)
    for position, group in enumerate(holders):
        by_root[root(position)].append(group)
    clusters: list[list[StateSlotGroup]] = []
    for members in by_root.values():
        if len(members) < 2:
            continue
        role_words = _shared_words(members)
        owners = {group.owner for group in members}
        for group in buckets.declared:
            if group.owner not in owners and group.covers_role(role_words):
                members.insert(0, group)
                owners.add(group.owner)
        clusters.append(members)
    return clusters
@dataclass(frozen=True)
class DtoOverlapCluster(QueryReportRow):
    """Two or more unrelated dataclass/TypedDict types sharing most (field, type) pairs."""

    classes: tuple[str, ...]
    shared_fields: tuple[str, ...]
    differing_fields: tuple[str, ...]
    jaccard: float
    estimated_removable_loc: int

    def lines(self) -> list[str]:
        diff_note = f"  diff: {', '.join(self.differing_fields[:6])}" if self.differing_fields else "  diff: none (exact shape match)"
        out = [
            f"  [dto_overlap] jaccard={self.jaccard:.2f}  ~-{self.estimated_removable_loc} prod LOC  classes={len(self.classes)}  ({self.location})",
            f"    types: {', '.join(self.classes)}",
            f"    shared ({len(self.shared_fields)}): {', '.join(self.shared_fields[:8])}",
            f"    {diff_note.strip()}",
        ]
        if not self.differing_fields and len(self.classes) >= 2:
            out.append(
                f"    Next: nra codemod merge-parallel-classes --keep '<file>:{self.classes[0].rsplit('.', 1)[-1]}' "
                f"--drop {' '.join(repr(f'<file>:{c.rsplit('.', 1)[-1]}') for c in self.classes[1:])}"
            )
        return out


@dataclass(frozen=True)
class ConverterChainRow(QueryReportRow):
    """Function or method copying >=3 fields from one object/mapping into a DTO constructor."""

    converter: str
    source_type: str
    target_type: str
    copied_fields: tuple[str, ...]
    estimated_removable_loc: int
    file_path: str = ""
    local_qualname: str = ""

    def chain_step(self) -> tuple[str, ...] | None:
        if not self.file_path or not self.local_qualname:
            return None
        return ("collapse-converter-chain", self.file_path, self.local_qualname)

    def lines(self) -> list[str]:
        out = [
            f"  [converter_chain] {self.converter} ({self.location}): {self.source_type} -> {self.target_type}  "
            f"({len(self.copied_fields)} copied field(s), ~-{self.estimated_removable_loc} prod LOC)",
            f"    fields: {', '.join(self.copied_fields[:8])}",
        ]
        if self.file_path and self.local_qualname:
            out.append(
                f"    Next: nra codemod collapse-converter-chain {self.file_path} {self.local_qualname}"
            )
        return out


def _is_typed_dict_class(raw_bases: Sequence[str], resolved_bases: Sequence[str]) -> bool:
    return any(
        b.endswith("TypedDict") or b == "TypedDict"
        for b in (*raw_bases, *resolved_bases)
    )


_TYPED_DICT_FIELD_KINDS: frozenset[str] = frozenset({"field", "attribute", "class_var"})


def _dto_typed_fields(index: RepositoryQueryIndex, fqn: str) -> frozenset[tuple[str, str]]:
    record = index.classes_by_fqn.get(fqn)
    if record is None:
        return frozenset()
    is_dc = any(record.dataclass_flags) or bool(record.dataclass_fields)
    is_td = _is_typed_dict_class(record.raw_bases, record.resolved_bases)
    if not (is_dc or is_td):
        return frozenset()
    pairs: set[tuple[str, str]] = set()
    member_type_map = {
        name: (tname or "Any")
        for name, (tname, _elem) in index.class_member_types(fqn).items()
    }
    for ancestor in index.c3_mro(fqn):
        anc = index.classes_by_fqn.get(ancestor)
        if anc is None:
            continue
        for dc_field in anc.dataclass_fields:
            fname = dc_field[0]
            ftype = member_type_map.get(fname, str(dc_field[1]) if len(dc_field) > 1 and dc_field[1] else "Any")
            pairs.add((fname, ftype))
    if not pairs and is_td:
        for fname, ftype in member_type_map.items():
            pairs.add((fname, ftype))
        if not pairs:
            for member in record.members:
                if len(member) >= 2 and member[1] in _TYPED_DICT_FIELD_KINDS:
                    pairs.add((member[0], "Any"))
    return frozenset(pairs)


def _ancestor_declared_field_names(
    index: RepositoryQueryIndex,
    fqn: str,
    cache: dict[str, frozenset[str]],
) -> frozenset[str]:
    cached = cache.get(fqn)
    if cached is not None:
        return cached
    rec = index.classes_by_fqn.get(fqn)
    if rec is None:
        result: frozenset[str] = frozenset()
    else:
        names = {dc_field[0] for dc_field in rec.dataclass_fields}
        if _is_typed_dict_class(rec.raw_bases, rec.resolved_bases):
            names.update(index.class_member_types(fqn).keys())
            for member in rec.members:
                if len(member) >= 2 and member[1] in _TYPED_DICT_FIELD_KINDS:
                    names.add(member[0])
        result = frozenset(names)
    cache[fqn] = result
    return result


def _common_ancestor_field_names(
    index: RepositoryQueryIndex,
    ancestors: Iterable[str],
    cache: dict[str, frozenset[str]],
) -> set[str]:
    inherited: set[str] = set()
    for anc in ancestors:
        inherited.update(_ancestor_declared_field_names(index, anc, cache))
    return inherited


def find_dto_overlap_clusters(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str] = (),
    *,
    target_filter: str = "",
    min_shared: int = 3,
    min_jaccard: float = 0.50,
) -> list[DtoOverlapCluster]:
    """Detect unrelated dataclass/TypedDict types with high (field, type) Jaccard overlap."""
    candidates: list[tuple[str, frozenset[tuple[str, str]], int]] = []
    for fqn, record in index.classes_by_fqn.items():
        rel_path = index.relpath(index.module_source_path(record.owner_module))
        if subtrees and not matches_subtrees(rel_path, tuple(subtrees)):
            continue
        typed_fields = _dto_typed_fields(index, fqn)
        if len(typed_fields) < min_shared:
            continue
        span_loc = max(record.line_span[1] - record.line_span[0] + 1, len(typed_fields) + 2)
        candidates.append((fqn, typed_fields, span_loc))

    candidates.sort(key=lambda item: item[0])
    adj: dict[str, set[str]] = defaultdict(set)
    pair_jaccards: dict[tuple[str, str], float] = {}
    fields_by_fqn = {fqn: fields for fqn, fields, _loc in candidates}
    loc_by_fqn = {fqn: span_loc for fqn, _fields, span_loc in candidates}

    name_sets = [frozenset(n for n, _t in fields) for _fqn, fields, _loc in candidates]
    postings: dict[str, list[int]] = defaultdict(list)
    for idx_c, names in enumerate(name_sets):
        for fname in names:
            postings[fname].append(idx_c)
    pair_shared_names: Counter[tuple[int, int]] = Counter()
    for ids in postings.values():
        if len(ids) >= 2:
            pair_shared_names.update(combinations(ids, 2))
    mro_cache: dict[int, frozenset[str]] = {}
    anc_field_cache: dict[str, frozenset[str]] = {}
    for (idx_a, idx_b), shared_name_count in pair_shared_names.items():
        if shared_name_count < min_shared:
            continue
        fqn_a, fields_a, _loc_a = candidates[idx_a]
        fqn_b, fields_b, _loc_b = candidates[idx_b]
        mro_a = mro_cache.get(idx_a)
        if mro_a is None:
            mro_a = frozenset(index.c3_mro(fqn_a))
            mro_cache[idx_a] = mro_a
        if fqn_b in mro_a:
            continue
        mro_b = mro_cache.get(idx_b)
        if mro_b is None:
            mro_b = frozenset(index.c3_mro(fqn_b))
            mro_cache[idx_b] = mro_b
        if fqn_a in mro_b:
            continue
        common_ancestors = (mro_a & mro_b) - {fqn_a, fqn_b}
        inherited_common = (
            _common_ancestor_field_names(index, common_ancestors, anc_field_cache)
            if common_ancestors
            else set()
        )
        if inherited_common:
            pair_fields_a = frozenset((n, t) for n, t in fields_a if n not in inherited_common)
            pair_fields_b = frozenset((n, t) for n, t in fields_b if n not in inherited_common)
            pair_names_a = name_sets[idx_a] - inherited_common
            pair_names_b = name_sets[idx_b] - inherited_common
            pair_shared_name_count = len(pair_names_a & pair_names_b)
            if pair_shared_name_count < min_shared:
                continue
        else:
            pair_fields_a = fields_a
            pair_fields_b = fields_b
            pair_names_a = name_sets[idx_a]
            pair_names_b = name_sets[idx_b]
            pair_shared_name_count = shared_name_count
        shared_typed_count = len(pair_fields_a & pair_fields_b)
        if shared_typed_count >= min_shared:
            union_typed_count = len(pair_fields_a) + len(pair_fields_b) - shared_typed_count
            jaccard = shared_typed_count / union_typed_count if union_typed_count else 0.0
            if jaccard < min_jaccard:
                continue
        else:
            union_name_count = len(pair_names_a) + len(pair_names_b) - pair_shared_name_count
            name_jacc = pair_shared_name_count / union_name_count if union_name_count else 0.0
            if name_jacc < min_jaccard:
                continue
            jaccard = name_jacc
        adj[fqn_a].add(fqn_b)
        adj[fqn_b].add(fqn_a)
        pair_jaccards[(fqn_a, fqn_b)] = jaccard

    visited: set[str] = set()
    rows: list[DtoOverlapCluster] = []
    for fqn, _fields, _loc in candidates:
        if fqn in visited or fqn not in adj:
            continue
        comp: list[str] = []
        stack = [fqn]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        comp_set = set(comp)
        comp = [c for c in comp if not any(anc in comp_set for anc in index.c3_mro(c)[1:])]
        if len(comp) < 2:
            continue
        comp.sort()
        if target_filter and not any(target_filter in c for c in comp):
            continue
        comp_common_ancestors = set.intersection(*(set(index.c3_mro(c)[1:]) for c in comp))
        comp_inherited = (
            _common_ancestor_field_names(index, comp_common_ancestors, anc_field_cache)
            if comp_common_ancestors
            else set()
        )
        field_sets = [
            frozenset((n, t) for n, t in fields_by_fqn[c] if n not in comp_inherited)
            for c in comp
        ]
        shared = set.intersection(*(set(s) for s in field_sets))
        union = set.union(*(set(s) for s in field_sets))
        if len(shared) < min_shared:
            comp_name_sets: list[set[str]] = [{n for n, _t in s} for s in field_sets]
            shared_names_only = sorted(set.intersection(*comp_name_sets))
            diff_names_only = sorted(set.union(*comp_name_sets) - set(shared_names_only))
            shared_labels = tuple(shared_names_only)
            diff_labels = tuple(diff_names_only)
        else:
            shared_labels = tuple(sorted(f"{n}: {t}" for n, t in shared))
            diff_labels = tuple(sorted(f"{n}: {t}" for n, t in (union - shared)))
        jacc_vals = [
            pair_jaccards[(a, b)]
            for i, a in enumerate(comp)
            for b in comp[i + 1 :]
            if (a, b) in pair_jaccards
        ]
        avg_jacc = sum(jacc_vals) / len(jacc_vals) if jacc_vals else 0.0
        spans = sorted(loc_by_fqn[c] for c in comp)
        est_loc = sum(spans[:-1])
        rows.append(
            DtoOverlapCluster(
                location=_class_location(index, comp[0]),
                classes=tuple(comp),
                shared_fields=shared_labels,
                differing_fields=diff_labels,
                jaccard=round(avg_jacc, 2),
                estimated_removable_loc=est_loc,
            )
        )
    rows.sort(key=lambda r: (-r.estimated_removable_loc, -r.jaccard, r.location))
    return rows


def _unquote_string_literal(raw: str) -> str:
    if len(raw) < 2:
        return ""
    quote = raw[0]
    if quote in ("'", '"') and raw[-1] == quote:
        return raw[1:-1]
    return ""


class _ExprInfoVisitor(ast.NodeVisitor):
    """Extract target name or forwarded source var from an AST expr without type switches."""

    def __init__(self) -> None:
        self.leaf_name: str = ""
        self.forwarded_source: str = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.leaf_name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.leaf_name = node.attr
        inner = _ExprInfoVisitor()
        inner.visit(node.value)
        if inner.leaf_name:
            self.forwarded_source = inner.leaf_name

    def visit_Subscript(self, node: ast.Subscript) -> None:
        inner = _ExprInfoVisitor()
        inner.visit(node.value)
        key = _unquote_string_literal(ast.unparse(node.slice).strip())
        if inner.leaf_name and key:
            self.forwarded_source = inner.leaf_name


_NonlocalFact = tuple[str, tuple[str, ...], tuple[str, ...], int]
_ConverterCallFact = tuple[int, str, int, int, str, str, tuple[str, ...]]
_FileAstFacts = tuple[tuple[_NonlocalFact, ...], tuple[_ConverterCallFact, ...]]
_FILE_AST_FACTS_MEMO: dict[tuple[str, str, int, int], _FileAstFacts] = {}


def _extract_file_ast_facts(source_path: str, import_name: str) -> _FileAstFacts:
    """Parse one source file once to extract nonlocal closure facts and candidate converter calls."""
    try:
        source = Path(source_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return (), ()

    nonlocal_facts: tuple[_NonlocalFact, ...] = ()
    if "nonlocal " in source:
        nl_visitor = _NonlocalVisitor([import_name], {})
        nl_visitor.walk_body(tree.body)
        nonlocal_facts = tuple(
            (owner, tuple(sorted(names)), tuple(sorted(writers)), line)
            for owner, (names, writers, line) in nl_visitor.found.items()
        )

    conv_scanner = _RawConverterCallScanner(import_name=import_name)
    conv_scanner.visit(tree)
    return nonlocal_facts, tuple(conv_scanner.facts)


def _load_file_ast_facts_batch(
    modules: Sequence[tuple[str, str]],
) -> dict[str, _FileAstFacts]:
    """Stat-validated SQLite + in-memory cache of per-file AST facts for state_shapes queries."""
    if not modules:
        return {}
    result: dict[str, _FileAstFacts] = {}
    need_db: list[tuple[str, str, int, int]] = []
    for src_path, import_name in modules:
        try:
            st = os.stat(src_path)
        except OSError:
            result[src_path] = ((), ())
            continue
        key = (src_path, import_name, st.st_mtime_ns, st.st_size)
        cached = _FILE_AST_FACTS_MEMO.get(key)
        if cached is not None:
            result[src_path] = cached
        else:
            need_db.append(key)

    if not need_db:
        return result

    cache_dir = default_query_index_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = cache_dir / "state_shapes_ast_v1.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS file_facts ("
            "source_path TEXT PRIMARY KEY, "
            "import_name TEXT NOT NULL, "
            "mtime_ns INTEGER NOT NULL, "
            "size INTEGER NOT NULL, "
            "payload BLOB NOT NULL)"
        )
        paths_only = [item[0] for item in need_db]
        db_rows: dict[str, tuple[str, int, int, bytes]] = {}
        chunk_size = 500
        for offset in range(0, len(paths_only), chunk_size):
            chunk = paths_only[offset : offset + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT source_path, import_name, mtime_ns, size, payload "
                f"FROM file_facts WHERE source_path IN ({placeholders})",
                chunk,
            ):
                db_rows[row[0]] = (row[1], row[2], row[3], row[4])

        to_store: list[tuple[str, str, int, int, bytes]] = []
        for key in need_db:
            src_path, import_name, mtime_ns, size = key
            db_row = db_rows.get(src_path)
            if db_row is not None and db_row[:3] == (import_name, mtime_ns, size):
                facts: _FileAstFacts = pickle.loads(db_row[3])
            else:
                facts = _extract_file_ast_facts(src_path, import_name)
                to_store.append((src_path, import_name, mtime_ns, size, pickle.dumps(facts, protocol=pickle.HIGHEST_PROTOCOL)))
            if len(_FILE_AST_FACTS_MEMO) >= 8192:
                _FILE_AST_FACTS_MEMO.clear()
            _FILE_AST_FACTS_MEMO[key] = facts
            result[src_path] = facts

        if to_store:
            conn.executemany(
                "INSERT OR REPLACE INTO file_facts "
                "(source_path, import_name, mtime_ns, size, payload) VALUES (?, ?, ?, ?, ?)",
                to_store,
            )
            conn.commit()
    return result


class _RawConverterCallScanner(ast.NodeVisitor):
    """Extracts candidate keyword-forwarding calls per function independent of DTO registry."""

    def __init__(self, *, import_name: str, min_fields: int = 2) -> None:
        self._import_name = import_name
        self._min_fields = min_fields
        self._owner_cls: str = ""
        self._active_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        self._active_fn_id: int = 0
        self._next_fn_id: int = 0
        self.facts: list[_ConverterCallFact] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev = self._owner_cls
        self._owner_cls = node.name
        self.generic_visit(node)
        self._owner_cls = prev

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scan_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scan_function(node)

    def _scan_function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        prev_fn, prev_id = self._active_fn, self._active_fn_id
        self._next_fn_id += 1
        self._active_fn = fn
        self._active_fn_id = self._next_fn_id
        self.generic_visit(fn)
        self._active_fn, self._active_fn_id = prev_fn, prev_id

    def visit_Call(self, node: ast.Call) -> None:
        fn = self._active_fn
        if fn is None or len(node.keywords) < self._min_fields:
            return
        func_info = _ExprInfoVisitor()
        func_info.visit(node.func)
        leaf_name = func_info.leaf_name
        if not leaf_name:
            return
        by_src: dict[str, list[str]] = defaultdict(list)
        for kw in node.keywords:
            kw_name = kw.arg or ""
            if not kw_name:
                continue
            val_info = _ExprInfoVisitor()
            val_info.visit(kw.value)
            if val_info.forwarded_source:
                by_src[val_info.forwarded_source].append(kw_name)
        if not by_src:
            return
        src_var, copied = max(by_src.items(), key=lambda kv: len(kv[1]))
        if len(copied) < self._min_fields:
            return
        conv_fqn = (
            f"{self._import_name}.{self._owner_cls}.{fn.name}"
            if self._owner_cls
            else f"{self._import_name}.{fn.name}"
        )
        source_label = self._owner_cls if src_var == "self" and self._owner_cls else src_var
        self.facts.append(
            (
                self._active_fn_id,
                conv_fqn,
                fn.lineno,
                fn.end_lineno or fn.lineno,
                leaf_name,
                source_label,
                tuple(copied),
            )
        )


def find_converter_chains(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str] = (),
    *,
    target_filter: str = "",
    min_copied_fields: int = 3,
) -> list[ConverterChainRow]:
    """Detect functions/methods that construct a DTO by copying >=3 fields from a source object."""
    dto_short_names: dict[str, str] = {}
    for fqn, record in index.classes_by_fqn.items():
        if _dto_typed_fields(index, fqn):
            dto_short_names[record.short_name] = fqn

    if not dto_short_names:
        return []

    subtrees_tuple = tuple(subtrees)
    call_sites_by_path = index.call_sites_by_path
    scoped_modules: list[tuple[str, str, str]] = []
    for mod in index.modules:
        rel_path = index.relpath(mod.source_path)
        if subtrees_tuple and not matches_subtrees(rel_path, subtrees_tuple):
            continue
        sites = call_sites_by_path.get(mod.source_path)
        if sites is not None and not any(site[0] in dto_short_names for site in sites):
            continue
        scoped_modules.append((mod.source_path, mod.import_name, rel_path))

    rows: list[ConverterChainRow] = []
    if min_copied_fields < 2:
        calls_by_path: dict[str, tuple[_ConverterCallFact, ...]] = {}
        for src_path, import_name, _rel in scoped_modules:
            try:
                tree = ast.parse(Path(src_path).read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError):
                calls_by_path[src_path] = ()
                continue
            scanner = _RawConverterCallScanner(import_name=import_name, min_fields=min_copied_fields)
            scanner.visit(tree)
            calls_by_path[src_path] = tuple(scanner.facts)
    else:
        facts_by_path = _load_file_ast_facts_batch(
            [(src_path, import_name) for src_path, import_name, _rel in scoped_modules]
        )
        calls_by_path = {src_path: facts_by_path[src_path][1] for src_path, _imp, _rel in scoped_modules}

    for src_path, import_name, rel_path in scoped_modules:
        matched_fns: set[int] = set()
        for fn_id, conv_fqn, fn_lineno, fn_end_lineno, leaf_name, source_label, copied in calls_by_path[src_path]:
            if fn_id in matched_fns or len(copied) < min_copied_fields:
                continue
            target_fqn = dto_short_names.get(leaf_name)
            if target_fqn is None:
                continue
            if target_filter and not (
                target_filter in conv_fqn
                or target_filter in target_fqn
                or target_filter in source_label
            ):
                continue
            matched_fns.add(fn_id)
            est_loc = max(fn_end_lineno - fn_lineno + 1, len(copied) + 2)
            local_qn = conv_fqn.removeprefix(f"{import_name}.")
            rows.append(
                ConverterChainRow(
                    location=f"{rel_path}:{fn_lineno}",
                    converter=conv_fqn,
                    source_type=source_label,
                    target_type=target_fqn,
                    copied_fields=copied,
                    estimated_removable_loc=est_loc,
                    file_path=src_path,
                    local_qualname=local_qn,
                )
            )

    rows.sort(key=lambda r: (-r.estimated_removable_loc, -len(r.copied_fields), r.location))
    return rows


def index_has_project_dataclass(index: RepositoryQueryIndex) -> bool:
    """True when `python_introspect` is imported in `index` or declared in pyproject.toml."""
    for mod in index.modules:
        if any(
            target == "python_introspect" or target.startswith("python_introspect.")
            for _alias, target in mod.top_import_bindings
        ):
            return True
    checked: set[Path] = set()
    root = index.root
    for parent in (root, *root.parents[:3]):
        pyproject = parent / "pyproject.toml"
        if pyproject in checked:
            continue
        checked.add(pyproject)
        if pyproject.is_file():
            try:
                text = pyproject.read_text(encoding="utf-8")
            except OSError:
                continue
            if "python-introspect" in text or "python_introspect" in text:
                return True
    return False


def converter_chain_step(
    index: RepositoryQueryIndex,
    row: ConverterChainRow,
    *,
    has_project_dataclass: bool,
) -> tuple[str, ...] | None:
    """Emit a `collapse-converter-chain` argv tuple when the converter is viable in `index`."""
    step = row.chain_step()
    if step is None:
        return None
    target_rec = index.classes_by_fqn.get(row.target_type)
    if target_rec is None or not target_rec.is_dataclass_class:
        return None
    if target_rec.member_named("__init__") is not None:
        return None
    owner_fqn = row.converter.rsplit(".", 1)[0]
    owner_rec = index.classes_by_fqn.get(owner_fqn)
    if owner_rec is not None and row.source_type == owner_rec.short_name:
        if not owner_rec.is_dataclass_class:
            return None
    if row.source_type == target_rec.short_name or has_project_dataclass:
        return step
    return None


def dto_overlap_hoist_steps(
    index: RepositoryQueryIndex,
    dto_overlaps: Sequence[DtoOverlapCluster],
    *,
    import_cache: dict[str, frozenset[str]],
    used_names: set[str],
    min_shared: int = 3,
) -> list[tuple[DtoOverlapCluster, str, tuple[str, ...]]]:
    """Emit `(cluster, verb, step_args)` for overlapping dataclass DTOs via `adopt-mixin` or `extract-mixin`."""
    results: list[tuple[DtoOverlapCluster, str, tuple[str, ...]]] = []
    claimed_classes: set[str] = set()
    for dto in dto_overlaps:
        shared_names = tuple(
            label.split(":", 1)[0].strip()
            for label in dto.shared_fields
            if label.split(":", 1)[0].strip()
        )
        if len(shared_names) < min_shared:
            continue
        shared_set = frozenset(shared_names)
        # Keep top-level standard dataclasses in a single frozen-compatibility bucket that directly declare all shared fields.
        by_frozen: dict[bool, list[str]] = defaultdict(list)
        for cls_fqn in dto.classes:
            if cls_fqn in claimed_classes:
                continue
            rec = index.classes_by_fqn.get(cls_fqn)
            if rec is None:
                continue
            if not rec.is_dataclass_class or "." in rec.local_qualname:
                continue
            own_field_names = {df[0] for df in rec.dataclass_fields}
            if not shared_set.issubset(own_field_names):
                continue
            by_frozen[rec.is_frozen].append(cls_fqn)
        group = max(by_frozen.values(), key=len, default=[])
        if len(group) < 2:
            continue
        group_tuple = tuple(sorted(group))
        # Prefer zero-new-class `adopt-mixin` when one member already owns ONLY those exact shared fields.
        pure_owner: str | None = None
        for fqn in group_tuple:
            rec = index.classes_by_fqn[fqn]
            own_non_dunder = frozenset(
                m[0] for m in rec.members if not (m[0].startswith("__") and m[0].endswith("__"))
            )
            if own_non_dunder != shared_set:
                continue
            other_mods = {
                index.classes_by_fqn[other].owner_module for other in group_tuple if other != fqn
            } - {rec.owner_module}
            if other_mods and (
                SharedDeclarations.transitive_internal_imports_for(
                    index, rec.owner_module, import_cache
                )
                & other_mods
            ):
                continue
            if not rec.kw_only_default and any(bool(df[2]) for df in rec.dataclass_fields):
                blocks_positional_order = any(
                    not index.classes_by_fqn[other].kw_only_default
                    and any(
                        df[0] not in shared_set and not df[2]
                        for df in index.classes_by_fqn[other].dataclass_fields
                    )
                    for other in group_tuple
                    if other != fqn
                )
                if blocks_positional_order:
                    continue
            pure_owner = fqn
            break
        if pure_owner is not None:
            owner_rec = index.classes_by_fqn[pure_owner]
            owner_sel = f"{index.module_source_path(owner_rec.owner_module)}:{owner_rec.local_qualname}"
            adopters = tuple(
                f"{index.module_source_path(index.classes_by_fqn[f].owner_module)}:{index.classes_by_fqn[f].local_qualname}"
                for f in group_tuple
                if f != pure_owner
            )
            step: tuple[str, ...] = (
                "adopt-mixin",
                "--base",
                owner_sel,
                "--targets",
                *adopters,
                "--drop-member",
                ",".join(shared_names),
            )
            results.append((dto, "adopt-mixin", step))
            claimed_classes.update(group_tuple)
            continue

        stem = "".join(_pascal_token(n) for n in shared_names[:2]) or "SharedDto"
        base_name = stem if stem.endswith("Fields") else f"{stem}Fields"
        candidate = base_name
        counter = 2
        while candidate in used_names:
            candidate = f"{base_name}{counter}"
            counter += 1
        used_names.add(candidate)
        dest_path, ordered_sources = SharedDeclarations.choose_acyclic_destination(
            index, group_tuple, candidate, import_cache
        )
        step_list = [
            "extract-mixin",
            "--members",
            ",".join(shared_names),
            "--from",
            ",".join(ordered_sources),
            "--to",
            f"{dest_path}:{candidate}",
        ]
        if len(ordered_sources) >= 3:
            step_list.append("--partial")
        results.append((dto, "extract-mixin", tuple(step_list)))
        claimed_classes.update(group_tuple)
    return results
