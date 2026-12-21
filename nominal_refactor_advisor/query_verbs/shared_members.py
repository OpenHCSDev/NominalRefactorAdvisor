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
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import json
import keyword
import os
import re
from abc import abstractmethod
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, cast
from weakref import ReferenceType, finalize, ref

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.codemod_arguments import (
    AdoptMixinArguments,
    ComposeBasesArguments,
    ExtractMixinArguments,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import LabelledKind, QueryClassRecord
from nominal_refactor_advisor.query_report_rows import TextReportRow
from nominal_refactor_advisor.query_verbs.base import (
    MergedSiblingsQueryVerbMixin,
    PlanEmittingQueryMixin,
    SubtreeScopedQueryVerb,
)
from nominal_refactor_advisor.refactors.compose_bases import (
    collect_direct_base_introspection_sites,
)


_ENUM_BASE_NAMES = frozenset({"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag", "ReprEnum"})
_TYPED_DICT_BASE_NAMES = frozenset({"TypedDict"})
_NAMED_TUPLE_BASE_NAMES = frozenset({"NamedTuple"})


class _ClassLayout:
    """Compatibility partition for classes that can legally share one extracted mixin base."""


class _AnyLayout(_ClassLayout):
    """No layout restriction (e.g. `compose-bases`, or plain method mixins on non-special classes)."""


class _TypedDictLayout(_ClassLayout):
    """`TypedDict` subclasses: can only inherit from other `TypedDict` bases."""


class _EnumLayout(_ClassLayout):
    """`Enum` subclasses: can share method mixins, never enum-member bases."""


class _FrozenDataclassLayout(_ClassLayout):
    """`@dataclass(frozen=True)` classes: cannot share a dataclass mixin with mutable dataclasses."""


class _MutableDataclassLayout(_ClassLayout):
    """Mutable `@dataclass` classes: cannot share a dataclass mixin with frozen dataclasses."""


class _PlainClassLayout(_ClassLayout):
    """Ordinary non-dataclass, non-special classes."""


_ANCESTOR_BASE_SHORT_NAMES_CACHE: dict[
    int, tuple[ReferenceType[RepositoryQueryIndex], dict[str, frozenset[str]]]
] = {}


def _ancestor_base_short_names(index: RepositoryQueryIndex, record: QueryClassRecord) -> frozenset[str]:
    key = id(index)
    entry = _ANCESTOR_BASE_SHORT_NAMES_CACHE.get(key)
    if entry is not None and entry[0]() is index:
        per_index = entry[1]
    else:
        per_index = {}
        _ANCESTOR_BASE_SHORT_NAMES_CACHE[key] = (ref(index), per_index)
        finalize(index, _ANCESTOR_BASE_SHORT_NAMES_CACHE.pop, key, None)
    cached = per_index.get(record.fqn)
    if cached is not None:
        return cached
    names: set[str] = set()
    for ancestor in index.c3_mro(record.fqn):
        names.add(ancestor.rsplit(".", 1)[-1])
        anc_record = index.classes_by_fqn.get(ancestor)
        if anc_record is None:
            continue
        for base in (*anc_record.resolved_bases, *anc_record.raw_bases):
            names.add(base.rsplit(".", 1)[-1])
    result = frozenset(names)
    per_index[record.fqn] = result
    return result


def _is_enum_class(index: RepositoryQueryIndex, record: QueryClassRecord) -> bool:
    return bool(record.enum_member_values) or bool(
        _ancestor_base_short_names(index, record) & _ENUM_BASE_NAMES
    )


def _is_typed_dict_class(index: RepositoryQueryIndex, record: QueryClassRecord) -> bool:
    return bool(_ancestor_base_short_names(index, record) & _TYPED_DICT_BASE_NAMES)


def _is_named_tuple_class(index: RepositoryQueryIndex, record: QueryClassRecord) -> bool:
    return bool(_ancestor_base_short_names(index, record) & _NAMED_TUPLE_BASE_NAMES)


Declaration = declare_record('Declaration', [('name', 'str'), ('text', 'str'), ('digest', 'str', ''), ('is_method', 'bool', False), ('loc', 'int', field(default=1, compare=False))], order=True)


def _pascal_token(raw_name: str) -> str:
    cleaned = raw_name.strip("_")
    if not cleaned:
        return ""
    if "_" in cleaned:
        parts = [seg for seg in cleaned.split("_") if seg]
        joined = "".join(seg[0].upper() + seg[1:] for seg in parts)
    else:
        joined = cleaned[0].upper() + cleaned[1:]
    return re.sub(r"[^0-9A-Za-z]", "", joined)


def _to_snake_module(pascal_name: str) -> str:
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", pascal_name).lower()
    return snake or "shared_bases"


class SharedKind(LabelledKind, metaclass=AutoRegisterMeta):
    """Which declarations of a class `shared-members` compares; `--kind` names one by label."""

    target_suffix: ClassVar[str] = "Mixin"
    default_min_classes: ClassVar[int] = 2
    header_overhead_loc: ClassVar[int] = 3

    @classmethod
    def existing_pure_owner(
        cls,
        index: RepositoryQueryIndex,
        block: SharedBlock,
        import_cache: dict[str, frozenset[str]],
    ) -> str | None:
        """Return a top-level class in `block.classes` declaring ONLY `block.declarations`
        with no import cycle against the adopting classes (zero-new-class `adopt-mixin`)."""
        decl_names = frozenset(d.name for d in block.declarations)
        if not decl_names:
            return None
        candidates: list[tuple[int, int, str]] = []
        for fqn in block.classes:
            rec = index.classes_by_fqn.get(fqn)
            if rec is None or "." in rec.local_qualname:
                continue
            own_non_dunder = frozenset(
                m[0] for m in rec.members if not (m[0].startswith("__") and m[0].endswith("__"))
            )
            if own_non_dunder != decl_names:
                continue
            other_mods = {
                index.classes_by_fqn[other].owner_module
                for other in block.classes
                if other != fqn and other in index.classes_by_fqn
            } - {rec.owner_module}
            if other_mods and (
                SharedDeclarations.transitive_internal_imports_for(
                    index, rec.owner_module, import_cache
                )
                & other_mods
            ):
                continue
            if any(fqn in index.c3_mro(other) for other in block.classes if other != fqn):
                continue
            candidates.append((len(rec.resolved_bases), rec.stop_line - rec.start_line, fqn))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][2]

    @classmethod
    def preferred_destination_modules(
        cls,
        index: RepositoryQueryIndex,
        declarations: tuple[Declaration, ...],
    ) -> tuple[str, ...]:
        """Existing owner modules checked before consumer modules for acyclic placement."""
        del index, declarations
        return ()

    @classmethod
    def estimated_net_loc(cls, class_count: int, declarations: tuple[Declaration, ...]) -> int:
        removed_loc = (class_count - 1) * sum(item.loc for item in declarations)
        return cls.header_overhead_loc - removed_loc

    @classmethod
    def skips_covered_non_methods(
        cls,
        declarations: tuple[Declaration, ...],
        covered_names: frozenset[str],
    ) -> bool:
        if any(declaration.is_method for declaration in declarations):
            return False
        return covered_names >= {declaration.name for declaration in declarations}

    @classmethod
    def non_negative_tier(cls, estimated_net_loc: int) -> int:
        return int(estimated_net_loc >= 0)

    @classmethod
    def admits_chain_block(cls, block: SharedBlock) -> bool:
        del block
        return True

    @classmethod
    def format_block_header(
        cls,
        class_count: int,
        decl_count: int,
        copies: int,
        estimated_net_loc: int,
    ) -> str:
        return (
            f"  {class_count} classes x {decl_count} declarations: "
            f"{copies} copies to delete (~{estimated_net_loc:+d} net LOC)"
        )

    @classmethod
    def next_command(cls, declarations: tuple[Declaration, ...], sources: tuple[str, ...], root: str) -> str:
        return ExtractMixinArguments.example_command(
            members=','.join(item.name for item in declarations), sources=','.join(sources), root=root,
        )

    @classmethod
    def name_tokens(cls, declarations: tuple[Declaration, ...]) -> tuple[str, ...]:
        tokens: list[str] = []
        seen: set[str] = set()
        for item in declarations:
            tok = _pascal_token(item.name)
            if tok and tok not in seen:
                seen.add(tok)
                tokens.append(tok)
        return tuple(tokens)

    @classmethod
    def chain_step_args(
        cls,
        declarations: tuple[Declaration, ...],
        sources: tuple[str, ...],
        destination: str,
        *,
        partial: bool = False,
    ) -> list[str]:
        step = [
            ExtractMixinArguments.verb_name,
            "--members",
            ",".join(item.name for item in declarations),
            "--from",
            ",".join(sources),
            "--to",
            destination,
        ]
        if partial:
            step.append("--partial")
        return step

    @classmethod
    def layout_bucket(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> type[_ClassLayout] | None:
        """Compatibility bucket for `record`, or `None` if `record` cannot inherit a mixin for this kind."""
        del index, record
        return _AnyLayout

    @classmethod
    @abstractmethod
    def declarations(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> Iterator[Declaration]: ...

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

    @staticmethod
    def _member_loc_by_line(record: QueryClassRecord) -> dict[tuple[str, int], int]:
        ordered = sorted(record.members, key=lambda member: member[2])
        locs: dict[tuple[str, int], int] = {}
        class_stop = record.stop_line
        for idx, member in enumerate(ordered):
            name, _kind, line, _sig, _abstract, is_function = member
            if not is_function:
                locs[(name, line)] = 1
                continue
            next_line = ordered[idx + 1][2] if idx + 1 < len(ordered) else class_stop + 1
            locs[(name, line)] = max(1, next_line - line)
        return locs

    @classmethod
    def declarations(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> Iterator[Declaration]:
        del index
        bodies = dict(record.method_digests)
        locs = cls._member_loc_by_line(record)
        for name, _kind, line, signature, abstract, is_function in record.members:
            if cls.compares(name, is_function, abstract):
                digest = bodies.get(name, "")
                yield Declaration(
                    name,
                    cls.text(signature, digest),
                    digest,
                    is_method=is_function,
                    loc=locs.get((name, line), 1),
                )


def _field_layout_bucket(
    index: RepositoryQueryIndex, record: QueryClassRecord
) -> type[_ClassLayout] | None:
    if _is_named_tuple_class(index, record):
        return None
    if _is_typed_dict_class(index, record):
        return _TypedDictLayout
    if _is_enum_class(index, record):
        return _EnumLayout
    if record.is_dataclass_class:
        return _FrozenDataclassLayout if record.is_frozen else _MutableDataclassLayout
    return _PlainClassLayout


class FieldKind(_MemberDeclarations):
    """Class attributes, fields and slots: equal when name, annotation and default are equal.
    Dunder attributes (`__slots__`, registry keys) configure the class itself and are not
    compared. Enum members are skipped because Python forbids extending non-empty Enums."""

    label = "field"

    @classmethod
    def layout_bucket(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> type[_ClassLayout] | None:
        bucket = _field_layout_bucket(index, record)
        return None if bucket is _EnumLayout else bucket

    @classmethod
    def compares(cls, name: str, is_function: bool, abstract: bool) -> bool:
        return not is_function and not name.startswith("__")

    @classmethod
    def text(cls, signature: str, body: str) -> str:
        return signature

    @classmethod
    def declarations(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> Iterator[Declaration]:
        if _is_enum_class(index, record):
            return
        yield from super().declarations(index, record)


_UNHOISTABLE_DUNDER_METHODS: frozenset[str] = frozenset(
    {
        "__init__",
        "__new__",
        "__post_init__",
        "__init_subclass__",
        "__class_getitem__",
        "__prepare__",
    }
)


class MethodKind(_MemberDeclarations):
    """Concrete methods: equal when name, decorators, parameters and body are equal."""

    label = "method"

    @classmethod
    def layout_bucket(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> type[_ClassLayout] | None:
        if _is_named_tuple_class(index, record) or _is_typed_dict_class(index, record):
            return None
        return _AnyLayout

    @classmethod
    def compares(cls, name: str, is_function: bool, abstract: bool) -> bool:
        return is_function and not abstract and name not in _UNHOISTABLE_DUNDER_METHODS

    @classmethod
    def text(cls, signature: str, body: str) -> str:
        return f"{signature} #{body}"


class MemberKind(SharedKind):
    """Fields and methods together: what one mixin would carry."""

    label = "member"

    @classmethod
    def layout_bucket(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> type[_ClassLayout] | None:
        return _field_layout_bucket(index, record)

    @classmethod
    def declarations(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> Iterator[Declaration]:
        yield from FieldKind.declarations(index, record)
        yield from MethodKind.declarations(index, record)


_INTROSPECTED_BASES_CACHE: dict[int, frozenset[str]] = {}


def _resolve_target_parts_fqn(
    index: RepositoryQueryIndex,
    module_name: str,
    parts: tuple[str, ...],
    import_bindings: Mapping[str, str],
) -> str | None:
    if len(parts) == 1:
        ident = parts[0]
        local_fqn = f"{module_name}.{ident}"
        if local_fqn in index.classes_by_fqn:
            return local_fqn
        imported = import_bindings.get(ident)
        if imported is not None:
            return index._resolve_class_fqn(imported) or imported
        return index._resolve_class_fqn(ident)
    imported_root = import_bindings.get(parts[0])
    if imported_root is not None:
        candidate = ".".join((imported_root, *parts[1:]))
        return index._resolve_class_fqn(candidate) or candidate
    dotted = ".".join(parts)
    return index._resolve_class_fqn(dotted)


def _direct_base_introspected_fqns(index: RepositoryQueryIndex) -> frozenset[str]:
    """Bases probed via `B in ...__bases__` or non-recursive `B.__subclasses__()` in `index`."""
    index_id = id(index)
    cached = _INTROSPECTED_BASES_CACHE.get(index_id)
    if cached is not None:
        return cached
    probed: set[str] = set()
    cls_probed_roots: set[str] = set()
    for module_name, mod_rec in index.modules_by_name.items():
        snap = index.module_source_snapshot(module_name)
        text = snap.source_text.text
        if "__bases__" not in text and "__subclasses__" not in text:
            continue
        tree = index.module_source_tree(snap)
        bindings = dict(mod_rec.top_import_bindings)

        def _resolve_parts(
            parts: tuple[str, ...],
            _module_name: str = module_name,
            _bindings: Mapping[str, str] = bindings,
        ) -> str | None:
            return _resolve_target_parts_fqn(index, _module_name, parts, _bindings)

        for site in collect_direct_base_introspection_sites(tree, module_name=module_name):
            site.record_query_targets(
                resolve_parts=_resolve_parts,
                probed=probed,
                cls_probed_roots=cls_probed_roots,
            )
    for root in cls_probed_roots:
        probed.add(root)
        for subclass in index.all_subclasses(root):
            probed.add(subclass.fqn)
    result = frozenset(probed)
    _INTROSPECTED_BASES_CACHE[index_id] = result
    finalize(index, _INTROSPECTED_BASES_CACHE.pop, index_id, None)
    return result


class BaseKind(SharedKind):
    """Direct bases: equal when they resolve to the same class."""

    label = "base"
    target_suffix = "Composite"
    default_min_classes = 3
    _UNCOMPOSABLE_BASES: ClassVar[frozenset[str]] = frozenset(
        {"typing.Generic", "typing_extensions.Generic"}
    )

    @classmethod
    def existing_pure_owner(
        cls,
        index: RepositoryQueryIndex,
        block: SharedBlock,
        import_cache: dict[str, frozenset[str]],
    ) -> str | None:
        del index, block, import_cache
        return None

    @classmethod
    def preferred_destination_modules(
        cls,
        index: RepositoryQueryIndex,
        declarations: tuple[Declaration, ...],
    ) -> tuple[str, ...]:
        mods: list[str] = []
        seen: set[str] = set()
        for decl in declarations:
            rec = index.classes_by_fqn.get(decl.text)
            if rec is not None and rec.owner_module not in seen:
                seen.add(rec.owner_module)
                mods.append(rec.owner_module)
        return tuple(mods)

    @classmethod
    def skips_covered_non_methods(
        cls,
        declarations: tuple[Declaration, ...],
        covered_names: frozenset[str],
    ) -> bool:
        del declarations, covered_names
        return False

    @classmethod
    def non_negative_tier(cls, estimated_net_loc: int) -> int:
        del estimated_net_loc
        return 1

    @classmethod
    def admits_chain_block(cls, block: SharedBlock) -> bool:
        return len(block.classes) >= cls.default_min_classes

    @classmethod
    def format_block_header(
        cls,
        class_count: int,
        decl_count: int,
        copies: int,
        estimated_net_loc: int,
    ) -> str:
        return (
            f"  {class_count} classes x {decl_count} bases: "
            f"{copies} header copies "
            f"(+1 class, ~{estimated_net_loc:+d} net LOC — base-bundle dedup only, 0 impl LOC deleted)"
        )

    @classmethod
    def next_command(cls, declarations: tuple[Declaration, ...], sources: tuple[str, ...], root: str) -> str:
        return ComposeBasesArguments.example_command(
            bases=','.join(item.text for item in declarations), sources=','.join(sources), root=root,
        )

    @classmethod
    def chain_step_args(
        cls,
        declarations: tuple[Declaration, ...],
        sources: tuple[str, ...],
        destination: str,
        *,
        partial: bool = False,
    ) -> list[str]:
        step = [
            ComposeBasesArguments.verb_name,
            "--bases",
            ",".join(item.text for item in declarations),
            "--from",
            ",".join(sources),
            "--to",
            destination,
        ]
        if partial:
            step.append("--partial")
        return step

    @classmethod
    def declarations(
        cls, index: RepositoryQueryIndex, record: QueryClassRecord
    ) -> Iterator[Declaration]:
        introspected = _direct_base_introspected_fqns(index)
        for base in record.resolved_bases:
            if base in cls._UNCOMPOSABLE_BASES or base in introspected:
                continue
            yield Declaration(base.rsplit(".", 1)[-1], base, loc=0)


@dataclass(frozen=True)
class SharedBlock(TextReportRow):
    """Declarations every class in `classes` writes, and no larger set of classes shares all of."""

    classes: tuple[str, ...]
    declarations: tuple[Declaration, ...]
    already_declared: tuple[str, ...]
    command: str
    estimated_net_loc: int = 0
    kind: type[SharedKind] = field(default=MemberKind, repr=False)

    @property
    def copies(self) -> int:
        return (len(self.classes) - 1) * len(self.declarations)

    @property
    def method_count(self) -> int:
        return sum(1 for declaration in self.declarations if declaration.is_method)

    @property
    def weighted_copies(self) -> int:
        field_count = len(self.declarations) - self.method_count
        return (len(self.classes) - 1) * (4 * self.method_count + field_count)

    def leverage_sort_key(self) -> tuple[int, int, int, int, tuple[str, ...]]:
        return (
            self.kind.non_negative_tier(self.estimated_net_loc),
            self.estimated_net_loc,
            -self.weighted_copies,
            -self.copies,
            self.classes,
        )

    def to_payload(self) -> dict[str, object]:
        payload = super().to_payload()
        payload["kind"] = self.kind.label
        return payload

    def lines(self) -> list[str]:
        header = self.kind.format_block_header(
            len(self.classes),
            len(self.declarations),
            self.copies,
            self.estimated_net_loc,
        )
        return [
            header,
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
        self.declared: dict[str, frozenset[Declaration]] = {}
        self._buckets: dict[type[_ClassLayout], list[str]] = defaultdict(list)
        for record in classes:
            bucket = kind.layout_bucket(index, record)
            if bucket is None:
                continue
            self._buckets[bucket].append(record.fqn)
            self.declared[record.fqn] = frozenset(kind.declarations(index, record))
        holders: dict[tuple[type[_ClassLayout], Declaration], set[str]] = defaultdict(set)
        for bucket, fqns in self._buckets.items():
            for fqn in fqns:
                for declaration in self.declared[fqn]:
                    holders[(bucket, declaration)].add(fqn)
        self._bucket_columns: dict[type[_ClassLayout], list[frozenset[str]]] = defaultdict(list)
        all_columns: dict[Declaration, set[str]] = defaultdict(set)
        for (bucket, declaration), holder_fqns in holders.items():
            if len(holder_fqns) >= 2:
                frozen = frozenset(holder_fqns)
                self._bucket_columns[bucket].append(frozen)
                all_columns[declaration].update(frozen)
        self.columns: Mapping[Declaration, frozenset[str]] = {
            declaration: frozenset(col_fqns) for declaration, col_fqns in all_columns.items()
        }
        self.truncated = False
        self.suppressed_classitis_blocks = 0

    def extents(self) -> set[frozenset[str]]:
        """Every layout-compatible set of two or more classes that is exactly the holders of some
        declarations: the intersections of declaration columns within each layout bucket."""

        all_closed: set[frozenset[str]] = set()
        for bucket_columns in self._bucket_columns.values():
            closed: set[frozenset[str]] = set()
            for column in set(bucket_columns):
                new = {column}
                for extent in closed:
                    overlap = column & extent
                    if len(overlap) >= 2:
                        new.add(overlap)
                closed |= new
                if len(all_closed) + len(closed) > self.max_extents:
                    self.truncated = True
                    break
            all_closed |= closed
            if self.truncated:
                break
        return all_closed

    def blocks(
        self,
        min_declarations: int,
        *,
        min_classes: int | None = None,
    ) -> list[SharedBlock]:
        required_classes = (
            self.kind.default_min_classes if min_classes is None else max(min_classes, 2)
        )
        self.suppressed_classitis_blocks = 0
        blocks = []
        for extent in self.extents():
            shared = frozenset.intersection(*(self.declared[fqn] for fqn in extent))
            if len(shared) < min_declarations:
                continue
            if len(extent) < required_classes:
                self.suppressed_classitis_blocks += 1
                continue
            ordered = tuple(sorted(shared))
            already_declared, covered_names = self._common_owners(extent, ordered)
            if self.kind.skips_covered_non_methods(ordered, covered_names):
                continue
            blocks.append(
                SharedBlock(
                    location=self._location(min(extent)),
                    classes=tuple(sorted(extent)),
                    declarations=ordered,
                    already_declared=already_declared,
                    command=self.kind.next_command(
                        ordered,
                        tuple(self._selector(fqn) for fqn in sorted(extent)),
                        str(self.index.root),
                    ),
                    estimated_net_loc=self.kind.estimated_net_loc(len(extent), ordered),
                    kind=self.kind,
                )
            )
        return sorted(blocks, key=SharedBlock.leverage_sort_key)

    def _selector(self, fqn: str) -> str:
        record = self.index.classes_by_fqn[fqn]
        path = self.index.module_source_path(record.owner_module)
        return f'{path}:{record.local_qualname}'

    @staticmethod
    def transitive_internal_imports_for(
        index: RepositoryQueryIndex,
        module_name: str,
        cache: dict[str, frozenset[str]],
    ) -> frozenset[str]:
        cached = cache.get(module_name)
        if cached is not None:
            return cached
        seen: set[str] = set()
        queue: deque[str] = deque()
        start_mod = index.modules_by_name.get(module_name)
        if start_mod is not None:
            for dep in start_mod.all_internal_imports:
                if dep != module_name and dep not in seen:
                    seen.add(dep)
                    queue.append(dep)
        while queue:
            cur = queue.popleft()
            mod = index.modules_by_name.get(cur)
            if mod is None:
                continue
            for dep in mod.all_internal_imports:
                if dep != module_name and dep not in seen:
                    seen.add(dep)
                    queue.append(dep)
        result = frozenset(seen)
        cache[module_name] = result
        return result

    def _synthesize_target_name(
        self,
        declarations: tuple[Declaration, ...],
        used_names: set[str],
    ) -> str:
        tokens = self.kind.name_tokens(declarations)
        stem_parts: list[str] = []
        total_len = 0
        for tok in tokens:
            if len(stem_parts) >= 2 and total_len + len(tok) > 40:
                break
            stem_parts.append(tok)
            total_len += len(tok)
        stem = "".join(stem_parts) or "Shared"
        suffix = self.kind.target_suffix
        base_name = stem if stem.endswith(suffix) else f"{stem}{suffix}"
        if not base_name.isidentifier() or keyword.iskeyword(base_name):
            base_name = f"Shared{suffix}"
        candidate = base_name
        counter = 2
        while candidate in used_names:
            candidate = f"{base_name}{counter}"
            counter += 1
        used_names.add(candidate)
        return candidate

    @classmethod
    def choose_acyclic_destination(
        cls,
        index: RepositoryQueryIndex,
        classes: tuple[str, ...],
        target_name: str,
        import_cache: dict[str, frozenset[str]],
        *,
        preferred_modules: tuple[str, ...] = (),
    ) -> tuple[Path, tuple[str, ...]]:
        def _sel(fqn: str) -> str:
            rec = index.classes_by_fqn[fqn]
            return f"{index.module_source_path(rec.owner_module)}:{rec.local_qualname}"

        by_module: dict[str, list[str]] = defaultdict(list)
        for fqn in classes:
            by_module[index.classes_by_fqn[fqn].owner_module].append(fqn)
        src_mods = frozenset(by_module)
        if len(src_mods) == 1:
            only_mod = next(iter(src_mods))
            return (
                Path(index.module_source_path(only_mod)),
                tuple(_sel(fqn) for fqn in classes),
            )
        if preferred_modules:
            pref_cycle_free = [
                mod_name
                for mod_name in preferred_modules
                if mod_name in index.modules_by_name
                and not (
                    cls.transitive_internal_imports_for(index, mod_name, import_cache)
                    & (src_mods - {mod_name})
                )
            ]
            if pref_cycle_free:
                anchor_mod = min(
                    pref_cycle_free,
                    key=lambda m: (
                        0 if m in src_mods else 1,
                        -len(by_module.get(m, ())),
                        index.relpath(index.module_source_path(m)),
                    ),
                )
                anchor_fqns = by_module.get(anchor_mod, [])
                anchor_set = frozenset(anchor_fqns)
                ordered_fqns = (*anchor_fqns, *(fqn for fqn in classes if fqn not in anchor_set))
                return (
                    Path(index.module_source_path(anchor_mod)),
                    tuple(_sel(fqn) for fqn in ordered_fqns),
                )
        cycle_free = [
            mod_name
            for mod_name in src_mods
            if not (
                cls.transitive_internal_imports_for(index, mod_name, import_cache)
                & (src_mods - {mod_name})
            )
        ]
        if cycle_free:
            anchor_mod = min(
                cycle_free,
                key=lambda m: (
                    -len(by_module[m]),
                    index.relpath(index.module_source_path(m)),
                ),
            )
            anchor_fqns = by_module[anchor_mod]
            anchor_set = frozenset(anchor_fqns)
            ordered_fqns = (*anchor_fqns, *(fqn for fqn in classes if fqn not in anchor_set))
            return (
                Path(index.module_source_path(anchor_mod)),
                tuple(_sel(fqn) for fqn in ordered_fqns),
            )
        parent_dirs = [str(Path(index.module_source_path(m)).parent) for m in src_mods]
        common_dir = Path(os.path.commonpath(parent_dirs))
        return (
            common_dir / f"{_to_snake_module(target_name)}.py",
            tuple(_sel(fqn) for fqn in classes),
        )

    def _destination_and_ordered_sources(
        self,
        classes: tuple[str, ...],
        target_name: str,
        import_cache: dict[str, frozenset[str]],
        *,
        preferred_modules: tuple[str, ...] = (),
    ) -> tuple[Path, tuple[str, ...]]:
        return self.choose_acyclic_destination(
            self.index,
            classes,
            target_name,
            import_cache,
            preferred_modules=preferred_modules,
        )

    def chain_step_pairs(
        self,
        blocks: Sequence[SharedBlock],
        *,
        limit: ResultLimit,
    ) -> list[tuple[SharedBlock, list[str]]]:
        """Emit `(block, step_args)` pairs for top non-overlapping blocks."""
        used_names: set[str] = {
            record.local_qualname.rsplit(".", 1)[-1]
            for record in self.index.classes_by_fqn.values()
        }
        for mod in self.index.modules:
            for sym in mod.symbols:
                if "." not in sym.local_qualname:
                    used_names.add(sym.local_qualname)
        import_cache: dict[str, frozenset[str]] = {}
        claimed_cells: set[tuple[str, Declaration]] = set()
        pairs: list[tuple[SharedBlock, list[str]]] = []
        for block in blocks:
            if limit.full(len(pairs)):
                break
            if not self.kind.admits_chain_block(block):
                continue
            cells = {(cls_fqn, decl) for cls_fqn in block.classes for decl in block.declarations}
            if cells & claimed_cells:
                continue
            pure_owner = self.kind.existing_pure_owner(self.index, block, import_cache)
            if pure_owner is not None:
                adopters = tuple(
                    self._selector(fqn) for fqn in block.classes if fqn != pure_owner
                )
                if adopters:
                    step = [
                        AdoptMixinArguments.verb_name,
                        "--base",
                        self._selector(pure_owner),
                        "--targets",
                        *adopters,
                        "--drop-member",
                        ",".join(item.name for item in block.declarations),
                    ]
                    pairs.append((block, step))
                    claimed_cells |= cells
                    continue
            target_name = self._synthesize_target_name(block.declarations, used_names)
            preferred_mods = self.kind.preferred_destination_modules(
                self.index, block.declarations
            )
            dest_path, ordered_sources = self._destination_and_ordered_sources(
                block.classes,
                target_name,
                import_cache,
                preferred_modules=preferred_mods,
            )
            pairs.append(
                (
                    block,
                    self.kind.chain_step_args(
                        block.declarations,
                        ordered_sources,
                        f"{dest_path}:{target_name}",
                        partial=len(block.classes) >= 3,
                    ),
                )
            )
            claimed_cells |= cells
        return pairs

    def chain_steps(
        self,
        blocks: Sequence[SharedBlock],
        *,
        limit: ResultLimit,
    ) -> list[list[str]]:
        """Emit ready-to-run `nra codemod chain` step arrays for top non-overlapping blocks."""
        return [step for _block, step in self.chain_step_pairs(blocks, limit=limit)]

    def _location(self, fqn: str) -> str:
        return SharedMembersQueryVerb.location(self.index, self.index.classes_by_fqn[fqn])

    def _common_owners(
        self, extent: frozenset[str], shared: tuple[Declaration, ...]
    ) -> tuple[tuple[str, ...], frozenset[str]]:
        """Ancestors every class in `extent` inherits that already declare a shared name: the
        copies restate an inherited declaration rather than a missing one."""

        common = set.intersection(*(set(self.index.c3_mro(fqn)[1:]) for fqn in extent))
        names = {declaration.name for declaration in shared}
        owners: list[str] = []
        covered: set[str] = set()
        for ancestor in sorted(common):
            record = self.index.classes_by_fqn.get(ancestor)
            if record is None:
                continue
            declared = {member[0] for member in record.members} & names
            if declared:
                covered |= declared
                owners.append(f"{ancestor} ({', '.join(sorted(declared))})")
        return tuple(owners), frozenset(covered)


class SharedMembersQueryVerb(
    PlanEmittingQueryMixin, MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb
):
    verb_name = "shared-members"
    help_text = (
        "Declarations several classes each write (single-repo or --with cross-repo): "
        "maximal class x member blocks, ranked by the copies hoisting them into one mixin "
        "(or one composite base) deletes"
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
        parser.add_argument(
            "--min-classes",
            type=int,
            default=None,
            help=(
                "Minimum classes sharing a block (default: 2 for member/method/field, "
                "3 for base to suppress 2-leaf classitis wrappers)"
            ),
        )
        parser.add_argument(
            "--emit-chain",
            "--emit-plan",
            dest="emit_plan",
            action="store_true",
            help=(
                "Emit a ready-to-run JSON plan (`{'steps': [...]}`) of top non-overlapping "
                "blocks pipeable straight into `nra codemod chain --skip-unproved --plan -`"
            ),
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
        blocks = grid.blocks(args.min_declarations, min_classes=args.min_classes)
        if args.emit_plan:
            steps = grid.chain_steps(blocks, limit=args.limit)
            plan_payload: dict[str, object] = {
                "root": str(index.root),
                "kind": args.kind.label,
                "in_subtrees": list(cls.scoped_subtrees(args)),
                "suppressed_classitis_blocks": grid.suppressed_classitis_blocks,
                "steps": steps,
                "chain_command": (
                    f"nra codemod chain --root {index.root} --skip-unproved --plan -"
                ),
            }
            return QueryResult.from_lines(
                [json.dumps({"steps": steps}, indent=2)],
                plan_payload,
            )
        suppressed_note = (
            f" suppressed_2_leaf_classitis={grid.suppressed_classitis_blocks}"
            if grid.suppressed_classitis_blocks
            else ""
        )
        lines = [
            cls.heading(index, args),
            (
                f"  summary: kind={args.kind.label} classes={len(classes)} "
                f"shared declarations={len(grid.columns)} blocks={len(blocks)} "
                f"copies={sum(block.copies for block in blocks)}{suppressed_note}"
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
                "suppressed_classitis_blocks": grid.suppressed_classitis_blocks,
                "blocks": [block.to_payload() for block in blocks],
            },
        )
