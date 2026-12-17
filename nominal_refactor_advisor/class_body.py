"""Which scanned classes declare the same class-body declarations.

This is the one place NRA compares class bodies. A declaration's identity is
its `ClassBodyNormalForm` (kind, name, syntax and the declaration each free
name is bound to), projected once per class into the compact class index as a
digest. Names a star import may rebind are settled here, against the
repository's export contracts. The index inverts the identities into holders
and reports, for two classes, the declarations they share, the names both
declare with different answers, and what each keeps alone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations
from typing import NamedTuple

from nominal_refactor_advisor.ast_tools import suspend_cyclic_gc
from nominal_refactor_advisor.class_index import (
    ClassBodyDeclarationDigest,
    ClassBodyDeclarationKind,
    CompactIndexedClass,
    CompactModuleClassHeader,
    CompactRepositoryPublicExposureIndex,
    FieldDeclarationIndex,
    StarSettlements,
)
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.scan_cache import ScanCache


@ScanCache.cached
def _static_class_declarations_cache() -> (
    dict[int, tuple[CompactIndexedClass, dict[str, ClassBodyDeclaration]]]
):
    """Per-class declarations independent of star imports and field wrappers.

    Keyed by object identity and holding the `CompactIndexedClass` alongside its
    built declarations so the identity stays unique for the cache's lifetime
    without hashing nested dataclass tuples on every lookup."""

    return {}


def _static_declaration(declaration: ClassBodyDeclarationDigest) -> ClassBodyDeclaration:
    if declaration.unbound:
        return UnprovedClassBodyDeclaration(declaration)
    identity = ClassBodyDeclarationIdentity(
        declaration.digest,
        tuple(sorted(declaration.bindings)),
    )
    return ProvedClassBodyDeclaration(
        declaration,
        identity,
        field_identity=declaration.field_declaration.static_field_identity(identity),
    )


class ClassBodyDeclarationIdentity(NamedTuple):
    """What makes two class-body declarations the same declaration: the digest of
    its kind, name and syntax, and what each free name resolves to.

    A name resolves to one binding whether the module binds it directly or a
    star import the repository settles does, so the two spellings of
    `file_path: str` are one declaration.
    """

    digest: str
    bindings: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ClassBodyDeclaration(ABC):
    """One declaration of one class; its subtype says whether its identity is proved."""

    declaration: ClassBodyDeclarationDigest

    @property
    @abstractmethod
    def identities(self) -> tuple[ClassBodyDeclarationIdentity, ...]:
        """The proved identity, if any, as the declarations that can share it."""
        raise NotImplementedError

    @abstractmethod
    def has_identity(self, identity: ClassBodyDeclarationIdentity) -> bool:
        raise NotImplementedError

    @abstractmethod
    def same_declaration_as(self, other: ClassBodyDeclaration) -> bool:
        raise NotImplementedError

    @abstractmethod
    def same_field_as(self, other: ClassBodyDeclaration) -> bool:
        """Whether both declare one field, name and annotation, however each
        declares it: bare, or through a call that declares a bare field."""
        raise NotImplementedError

    @abstractmethod
    def has_field_identity(self, identity: ClassBodyDeclarationIdentity) -> bool:
        raise NotImplementedError

    @abstractmethod
    def require_proved(self, spelling: str) -> ProvedClassBodyDeclaration:
        raise NotImplementedError

    name = AliasProperty[str]("declaration.name")
    kind = AliasProperty[ClassBodyDeclarationKind]("declaration.kind")
    line = AliasProperty[int]("declaration.line")


@dataclass(frozen=True, slots=True)
class ProvedClassBodyDeclaration(ClassBodyDeclaration):
    """A declaration every name of which the repository binds."""

    identity: ClassBodyDeclarationIdentity
    field_identity: ClassBodyDeclarationIdentity | None = None
    """The bare field it declares, `name: annotation`; none for a value or a method."""

    @property
    def identities(self) -> tuple[ClassBodyDeclarationIdentity, ...]:
        if self.field_identity is None or self.field_identity == self.identity:
            return (self.identity,)
        return (self.identity, self.field_identity)

    @property
    def field_identities(self) -> tuple[ClassBodyDeclarationIdentity, ...]:
        return () if self.field_identity is None else (self.field_identity,)

    def has_identity(self, identity: ClassBodyDeclarationIdentity) -> bool:
        return self.identity == identity

    def has_field_identity(self, identity: ClassBodyDeclarationIdentity) -> bool:
        return identity in self.field_identities

    def same_declaration_as(self, other: ClassBodyDeclaration) -> bool:
        return other.has_identity(self.identity)

    def same_field_as(self, other: ClassBodyDeclaration) -> bool:
        return any(other.has_field_identity(identity) for identity in self.field_identities)

    def require_proved(self, spelling: str) -> ProvedClassBodyDeclaration:
        return self


@dataclass(frozen=True, slots=True)
class UnprovedClassBodyDeclaration(ClassBodyDeclaration):
    """A declaration reading a name nothing provably binds: never the same as another."""

    @property
    def identities(self) -> tuple[ClassBodyDeclarationIdentity, ...]:
        return ()

    def has_identity(self, identity: ClassBodyDeclarationIdentity) -> bool:
        return False

    def same_declaration_as(self, other: ClassBodyDeclaration) -> bool:
        return False

    def same_field_as(self, other: ClassBodyDeclaration) -> bool:
        return False

    def has_field_identity(self, identity: ClassBodyDeclarationIdentity) -> bool:
        return False

    def require_proved(self, spelling: str) -> ProvedClassBodyDeclaration:
        raise ValueError(f"{spelling} reads names nothing binds")


class SharedClassBodyDeclaration(NamedTuple):
    """One declaration two classes both make, with the class that makes each
    copy and its line: the class itself, or an ancestor it inherits it from.
    `declaration_differs` marks one field both declare in different ways,
    such as bare in one and through a wire declaration in the other: the
    same fact, but no single declaration both could share."""

    kind: ClassBodyDeclarationKind
    name: str
    first_line: int
    second_line: int
    first_owner: CompactIndexedClass
    second_owner: CompactIndexedClass
    declaration_differs: bool = False

    @property
    def receipt_text(self) -> str:
        if self.declaration_differs:
            return f"`{self.name}` is the same field, declared differently"
        return f"`{self.name}` is declared identically"


class ResolvedClassBodyDeclaration(NamedTuple):
    """A declaration a class has through its MRO, and the class that makes it."""

    declaration: ClassBodyDeclaration
    owner: CompactIndexedClass


class DivergentClassBodyDeclaration(NamedTuple):
    """One name two classes both declare, answering differently or unprovably."""

    name: str
    first: ClassBodyDeclaration
    second: ClassBodyDeclaration


@dataclass(frozen=True)
class ClassBodyOverlap:
    """Two classes' bodies side by side, partitioned by declaration name."""

    first: CompactIndexedClass
    second: CompactIndexedClass
    shared: tuple[SharedClassBodyDeclaration, ...]
    divergent: tuple[DivergentClassBodyDeclaration, ...]
    first_only: tuple[ClassBodyDeclaration, ...]
    second_only: tuple[ClassBodyDeclaration, ...]
    withheld: tuple[SharedClassBodyDeclaration, ...] = ()
    """Shared declarations a repair over part of the block leaves in both classes:
    only `shared` moves, and neither body is contained in the other's."""

    @classmethod
    def of(
        cls,
        first: CompactIndexedClass,
        first_declarations: Mapping[str, ClassBodyDeclaration],
        second: CompactIndexedClass,
        second_declarations: Mapping[str, ClassBodyDeclaration],
    ) -> ClassBodyOverlap:
        shared: list[SharedClassBodyDeclaration] = []
        divergent: list[DivergentClassBodyDeclaration] = []
        for name, first_declaration in first_declarations.items():
            second_declaration = second_declarations.get(name)
            if second_declaration is None:
                continue
            if first_declaration.same_declaration_as(second_declaration):
                shared.append(
                    SharedClassBodyDeclaration(
                        first_declaration.kind,
                        name,
                        first_declaration.line,
                        second_declaration.line,
                        first,
                        second,
                    )
                )
            elif first_declaration.same_field_as(second_declaration):
                shared.append(
                    SharedClassBodyDeclaration(
                        ClassBodyDeclarationKind.FIELD,
                        name,
                        first_declaration.line,
                        second_declaration.line,
                        first,
                        second,
                        declaration_differs=True,
                    )
                )
            else:
                divergent.append(
                    DivergentClassBodyDeclaration(
                        name, first_declaration, second_declaration
                    )
                )
        return cls(
            first=first,
            second=second,
            shared=tuple(shared),
            divergent=tuple(divergent),
            first_only=tuple(
                declaration
                for name, declaration in first_declarations.items()
                if name not in second_declarations
            ),
            second_only=tuple(
                declaration
                for name, declaration in second_declarations.items()
                if name not in first_declarations
            ),
        )

    def with_inherited(
        self,
        first_resolved: Mapping[str, ResolvedClassBodyDeclaration],
        second_resolved: Mapping[str, ResolvedClassBodyDeclaration],
        *,
        first_ancestors: Collection[str] = (),
        second_ancestors: Collection[str] = (),
    ) -> ClassBodyOverlap:
        """This overlap with the declarations one class makes and the other
        inherits identically from an ancestor that is not the first's owner.

        Two classes inheriting one declaration from one ancestor share it
        through that ancestor, which restates nothing; two ancestors making it
        are their own overlap. Likewise, when one class inherits a declaration
        from an ancestor that the second class also descends from (and redeclares
        locally), the local copy is a restated override of that shared ancestor
        rather than an unshared overlap between the two classes. So a declaration
        counts only when one of the two classes makes it itself and the other's
        copy has another owner that neither class already descends from.
        """

        shared_names = first_resolved.keys() & second_resolved.keys()
        if self.shared:
            shared_names = shared_names - {shared.name for shared in self.shared}
        if not shared_names:
            return self
        inherited: list[SharedClassBodyDeclaration] = []
        first_symbol = self.first.symbol
        second_symbol = self.second.symbol
        for name in sorted(shared_names):
            first, second = first_resolved[name], second_resolved[name]
            if first.owner.symbol == second.owner.symbol:
                continue
            if (
                first.owner.symbol != first_symbol
                and second.owner.symbol != second_symbol
            ):
                continue
            if (
                first.owner.symbol in second_ancestors
                or second.owner.symbol in first_ancestors
            ):
                continue
            identical = first.declaration.same_declaration_as(second.declaration)
            if not identical and not first.declaration.same_field_as(second.declaration):
                continue
            inherited.append(
                SharedClassBodyDeclaration(
                    first.declaration.kind if identical else ClassBodyDeclarationKind.FIELD,
                    name,
                    first.declaration.line,
                    second.declaration.line,
                    first.owner,
                    second.owner,
                    declaration_differs=not identical,
                )
            )
        if not inherited:
            return self
        names = frozenset(shared.name for shared in inherited)
        return ClassBodyOverlap(
            first=self.first,
            second=self.second,
            shared=(*self.shared, *inherited),
            divergent=self.divergent,
            first_only=tuple(
                declaration for declaration in self.first_only if declaration.name not in names
            ),
            second_only=tuple(
                declaration for declaration in self.second_only if declaration.name not in names
            ),
            withheld=self.withheld,
        )

    @property
    def inherited(self) -> tuple[SharedClassBodyDeclaration, ...]:
        """Shared declarations one of the two classes inherits instead of making."""

        return tuple(
            shared
            for shared in self.shared
            if shared.first_owner.symbol != self.first.symbol
            or shared.second_owner.symbol != self.second.symbol
        )

    @property
    def first_is_contained(self) -> bool:
        """Every declaration of the first class is one the second makes identically."""

        return bool(self.shared) and not self.divergent and not self.first_only and not self.withheld

    @property
    def second_is_contained(self) -> bool:
        return bool(self.shared) and not self.divergent and not self.second_only and not self.withheld

    def restricted(self, names: frozenset[str]) -> ClassBodyOverlap:
        """This overlap over only the shared declarations `names` names; the rest
        stay declared in each class."""

        return replace(
            self,
            shared=tuple(shared for shared in self.shared if shared.name in names),
            withheld=(*self.withheld, *(shared for shared in self.shared if shared.name not in names)),
        )

    @property
    def matching_names(self) -> frozenset[str]:
        """The shared names both classes declare the same way, wherever each
        declares it: one declaration serves both only when they agree."""

        return frozenset(shared.name for shared in self.shared if not shared.declaration_differs)

    @property
    def agreeing_names(self) -> frozenset[str]:
        """The matching names each class declares itself: a move deletes only a
        class's own copies, unless its owner hoists the inherited one."""

        return frozenset(
            shared.name
            for shared in self.shared
            if shared.name in self.matching_names
            and shared.first_owner.symbol == self.first.symbol
            and shared.second_owner.symbol == self.second.symbol
        )


@dataclass(frozen=True)
class ClassBodyIndex:
    """Holders of each class-body declaration across one scan's classes.

    `holder_limit` bounds the join: a declaration more than that many classes
    make (a shared `__slots__ = ()`, say) still counts as shared between two
    classes, but does not by itself pair them. The bound is a declared
    resource limit, reported as `unpaired_declarations`.
    """

    projections: tuple[CompactModuleClassHeader, ...]
    holder_limit: int = 32

    @classmethod
    def from_projections(
        cls,
        projections: Sequence[CompactModuleClassHeader],
        *,
        holder_limit: int = 32,
    ) -> ClassBodyIndex:
        return cls(tuple(projections), holder_limit)

    @cached_property
    def exposure(self) -> CompactRepositoryPublicExposureIndex:
        return CompactRepositoryPublicExposureIndex(self.projections)

    @cached_property
    def field_declarations(self) -> FieldDeclarationIndex:
        return FieldDeclarationIndex.of_projections(self.projections)

    @cached_property
    def classes_by_symbol(self) -> Mapping[str, CompactIndexedClass]:
        return {
            indexed_class.symbol: indexed_class
            for projection in sorted(
                self.projections, key=lambda projection: projection.module_name
            )
            for indexed_class in projection.classes
        }

    def _declarations_for_class(
        self,
        indexed_class: CompactIndexedClass,
        cache: (
            dict[int, tuple[CompactIndexedClass, dict[str, ClassBodyDeclaration]]] | None
        ) = None,
    ) -> dict[str, ClassBodyDeclaration]:
        if cache is not None:
            cached = cache.get(id(indexed_class))
            if cached is not None and cached[0] is indexed_class:
                return cached[1]
        body_declarations = indexed_class.body_declarations
        if not any(
            declaration.deferred or declaration.field_declaration.depends_on_repository
            for declaration in body_declarations
        ):
            built = {
                declaration.name: _static_declaration(declaration)
                for declaration in body_declarations
            }
            if cache is not None:
                cache[id(indexed_class)] = (indexed_class, built)
            return built
        module_name = indexed_class.module_name
        return {
            declaration.name: self._declaration(module_name, declaration)
            for declaration in body_declarations
        }

    @cached_property
    def declarations_by_symbol(
        self,
    ) -> Mapping[str, Mapping[str, ClassBodyDeclaration]]:
        """Each class's effective declarations: a later statement replaces an earlier one."""

        cache = (
            _static_class_declarations_cache()
            if ScanCache.active() is not None
            else None
        )
        lazy = self.__dict__.get("_lazy_declarations_by_symbol")
        result: dict[str, dict[str, ClassBodyDeclaration]] = {}
        for symbol, indexed_class in self.classes_by_symbol.items():
            if lazy is not None and symbol in lazy:
                result[symbol] = lazy[symbol]
                continue
            result[symbol] = self._declarations_for_class(indexed_class, cache)
        return result

    def declarations_of(self, symbol: str) -> Mapping[str, ClassBodyDeclaration]:
        if "declarations_by_symbol" in self.__dict__:
            return self.declarations_by_symbol[symbol]
        lazy: dict[str, dict[str, ClassBodyDeclaration]] = self.__dict__.setdefault(
            "_lazy_declarations_by_symbol", {}
        )
        found = lazy.get(symbol)
        if found is None:
            cache = (
                _static_class_declarations_cache()
                if ScanCache.active() is not None
                else None
            )
            found = self._declarations_for_class(self.classes_by_symbol[symbol], cache)
            lazy[symbol] = found
        return found

    def resolved_declarations_of(
        self, mro_prefix: Sequence[CompactIndexedClass]
    ) -> Mapping[str, ResolvedClassBodyDeclaration]:
        """A class's declarations through the known prefix of its MRO: the
        first class there that makes a name answers it."""

        resolved: dict[str, ResolvedClassBodyDeclaration] = {}
        classes = self.classes_by_symbol
        for owner in mro_prefix:
            if owner.symbol not in classes:
                continue
            for name, declaration in self.declarations_of(owner.symbol).items():
                resolved.setdefault(name, ResolvedClassBodyDeclaration(declaration, owner))
        return resolved

    @cached_property
    def holders(self) -> Mapping[ClassBodyDeclarationIdentity, tuple[str, ...]]:
        with suspend_cyclic_gc():
            holders: dict[ClassBodyDeclarationIdentity, list[str]] = defaultdict(list)
            for symbol, declarations in self.declarations_by_symbol.items():
                for declaration in declarations.values():
                    for identity in declaration.identities:
                        holders[identity].append(symbol)
            return {identity: tuple(symbols) for identity, symbols in holders.items()}

    def holders_for_identities(
        self,
        wanted_names: frozenset[str],
        wanted_identities: frozenset[ClassBodyDeclarationIdentity],
    ) -> Mapping[ClassBodyDeclarationIdentity, tuple[str, ...]]:
        """Exact holder tuples for `wanted_identities` without building full
        `declarations_by_symbol` across every class when `holders` is uncached."""

        if "holders" in self.__dict__:
            return self.holders
        if not wanted_identities or not wanted_names:
            return {}
        with suspend_cyclic_gc():
            cache = (
                _static_class_declarations_cache()
                if ScanCache.active() is not None
                else None
            )
            lazy = self.__dict__.get("_lazy_declarations_by_symbol")
            found: dict[ClassBodyDeclarationIdentity, list[str]] = defaultdict(list)
            for symbol, indexed_class in self.classes_by_symbol.items():
                if lazy is not None and symbol in lazy:
                    for name, declaration in lazy[symbol].items():
                        if name not in wanted_names:
                            continue
                        for identity in declaration.identities:
                            if identity in wanted_identities:
                                found[identity].append(symbol)
                    continue
                if cache is not None:
                    cached = cache.get(id(indexed_class))
                    if cached is not None and cached[0] is indexed_class:
                        for name, declaration in cached[1].items():
                            if name not in wanted_names:
                                continue
                            for identity in declaration.identities:
                                if identity in wanted_identities:
                                    found[identity].append(symbol)
                        continue
                matching: dict[str, ClassBodyDeclarationDigest] = {}
                for raw_decl in indexed_class.body_declarations:
                    if raw_decl.name in wanted_names:
                        matching[raw_decl.name] = raw_decl
                if not matching:
                    continue
                module_name = indexed_class.module_name
                for raw_decl in matching.values():
                    if raw_decl.deferred or raw_decl.field_declaration.depends_on_repository:
                        decl = self._declaration(module_name, raw_decl)
                    else:
                        decl = _static_declaration(raw_decl)
                    for identity in decl.identities:
                        if identity in wanted_identities:
                            found[identity].append(symbol)
            return {identity: tuple(symbols) for identity, symbols in found.items()}

    @cached_property
    def unpaired_declarations(self) -> tuple[ClassBodyDeclarationIdentity, ...]:
        return tuple(
            sorted(
                identity
                for identity, symbols in self.holders.items()
                if len(symbols) > self.holder_limit
            )
        )

    def overlap(self, first: str, second: str) -> ClassBodyOverlap:
        return ClassBodyOverlap.of(
            self.classes_by_symbol[first],
            self.declarations_of(first),
            self.classes_by_symbol[second],
            self.declarations_of(second),
        )

    @cached_property
    def overlaps(self) -> tuple[ClassBodyOverlap, ...]:
        """Every pair of classes sharing at least one pairing declaration."""

        return self._overlaps_of(self.holders.values())

    def overlaps_sharing_with(self, symbols: frozenset[str]) -> tuple[ClassBodyOverlap, ...]:
        """The pairs of `overlaps` sharing a declaration one of `symbols` makes
        itself, in the same order: the pairs among the holders of those
        classes' own declarations, theirs included."""

        classes = self.classes_by_symbol
        target_names: set[str] = set()
        target_identities: list[ClassBodyDeclarationIdentity] = []
        for symbol in symbols:
            if symbol not in classes:
                continue
            for name, declaration in self.declarations_of(symbol).items():
                identities = declaration.identities
                if identities:
                    target_names.add(name)
                    target_identities.extend(identities)
        if not target_identities:
            return ()
        holders = self.holders_for_identities(
            frozenset(target_names), frozenset(target_identities)
        )
        return self._overlaps_of(
            holders.get(identity, ()) for identity in target_identities
        )

    def _overlaps_of(
        self, holder_groups: Iterable[tuple[str, ...]]
    ) -> tuple[ClassBodyOverlap, ...]:
        pairs: set[tuple[str, str]] = set()
        for symbols in holder_groups:
            if len(symbols) > self.holder_limit:
                continue
            pairs.update(combinations(sorted(symbols), 2))
        return tuple(self.overlap(first, second) for first, second in sorted(pairs))

    def overlaps_among(self, symbols: Iterable[str]) -> tuple[ClassBodyOverlap, ...]:
        wanted = frozenset(symbols)
        return tuple(
            overlap
            for overlap in self.overlaps
            if overlap.first.symbol in wanted and overlap.second.symbol in wanted
        )

    def _declaration(
        self, module_name: str, declaration: ClassBodyDeclarationDigest
    ) -> ClassBodyDeclaration:
        """Pick the proved or unproved declaration once, where the evidence is."""

        if declaration.unbound:
            return UnprovedClassBodyDeclaration(declaration)
        if not declaration.deferred:
            identity = ClassBodyDeclarationIdentity(
                declaration.digest,
                tuple(sorted(declaration.bindings)),
            )
            return ProvedClassBodyDeclaration(
                declaration,
                identity,
                field_identity=(
                    declaration.field_declaration.resolved_body_declaration(identity, module_name, declaration, self)
                ),
            )
        settlements = StarSettlements.keyed(
            (
                deferred.name,
                self.exposure.star_settlement(
                    module_name, deferred.name, deferred.unshadowed
                ),
            )
            for deferred in declaration.deferred
        )
        if settlements.unsettled:
            return UnprovedClassBodyDeclaration(declaration)
        identity = ClassBodyDeclarationIdentity(
            declaration.digest,
            tuple(sorted((*declaration.bindings, *settlements.settled))),
        )
        return ProvedClassBodyDeclaration(
            declaration,
            identity,
            field_identity=self._field_identity(module_name, declaration, identity),
        )

    def _field_identity(
        self,
        module_name: str,
        declaration: ClassBodyDeclarationDigest,
        identity: ClassBodyDeclarationIdentity,
    ) -> ClassBodyDeclarationIdentity | None:
        """The bare field a declaration declares: itself when it is one, its
        `name: annotation` when its value is a call declaring a bare field."""

        return declaration.field_declaration.field_identity(
            identity,
            lambda bare: next(iter(self._declaration(module_name, bare).identities), None),
            self.field_declarations,
        )


__all__ = (
    "ClassBodyDeclaration",
    "ClassBodyDeclarationIdentity",
    "ClassBodyIndex",
    "ClassBodyOverlap",
    "ProvedClassBodyDeclaration",
    "ResolvedClassBodyDeclaration",
    "UnprovedClassBodyDeclaration",
    "DivergentClassBodyDeclaration",
    "SharedClassBodyDeclaration",
)
