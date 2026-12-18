"""Classes that restate another class's body (#68, shapes 5 and 6).

`ClassBodyIndex` says which declarations two classes share. This module says
what that means and how sure NRA is: a ranked verdict with the receipts that
produced it, in the #67 form.

**The score.** Every receipt carries a fixed log-odds weight, stated on its
kind below; the confidence score is `1 / (1 + exp(-sum))` over the receipts,
from even odds. Nothing else enters it, so a reader can re-add it from the
receipts. It is not a calibrated probability: the weights are set by hand and
checked, not fitted, against the labeled verdicts in
`tests/fixtures/class_overlap_labels.json`, whose test pins the score and its
calibration error on that set so a weight cannot change unnoticed.

Shared declarations raise it, weighted by how much each says (a method more
than a valued declaration, a valued declaration more than a bare annotation).
A value two siblings share while a third sibling answers differently is a row
of the family's value table, not a shared block, and counts for nothing. Few
shared declarations, different class construction, and any use that tells the
classes apart by type lower it; no consumer using both and no common ancestor
are recorded but, on the labeled set, did not separate concepts from
coincidences, so they weigh nothing. Identity is the guard (#68): a class used
as a type test, a class pattern, a type key, or registered or tagged by its
class creation is a declaration of one fact even when its body is another
class's. NRA never drops such a pair silently; it lowers the score and names
the use.

**Moves.** When one body lies inside the other, the contained class owns the
block: the other composes it (inherits it and drops the restated
declarations), or, when the two bodies, bases and construction are the same,
is deleted and its uses point at the owner. When both keep declarations of
their own, the shared block moves into the base they alone share, or is
extracted into a mixin both compose. Enum members are identities of their
enum and never move.
"""

from __future__ import annotations

import ast
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import ClassVar, NamedTuple, Self
from enum import StrEnum
from functools import cached_property

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.class_body import (
    ClassBodyDeclaration,
    ClassBodyDeclarationIdentity,
    ResolvedClassBodyDeclaration,
    SharedClassBodyDeclaration,
    ClassBodyIndex,
    ClassBodyOverlap,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.field_order_reads import FieldOrderReads
from nominal_refactor_advisor.class_index import (
    ClassBodyDeclarationKind,
    ClassCreationOrderProof,
    CompactClassFamilyIndex,
    CompactDataclassDeclaration,
    CompactClassReferenceResolver,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactRepositoryPublicExposureIndex,
    DataclassFrozenness,
    installed_class_declarations_declaration,
)
from nominal_refactor_advisor.class_symbols import followed_reexports
from nominal_refactor_advisor.class_mro import NativeMroBase, namespace_read_native
from nominal_refactor_advisor.declared_c3 import DeclaredC3
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.class_references import (
    ClassReferenceRole,
    CompactClassReference,
)
from nominal_refactor_advisor.overlap_receipts import OverlapReceiptKind
from nominal_refactor_advisor.receipts import KeywordCuredReceipt, Receipt, ScoredByReceipts
from nominal_refactor_advisor.owner_candidates import (
    COMPATIBLE_BASE_REGIME,
    MINIMUM_SHARED_WEIGHT,
    BaseRegimeCompatibility,
    BlockOwnerQuestion,
    IncompatibleBaseRegime,
    ModuleImportGraph,
    OwnerCandidate,
    PickedOwner,
)
from nominal_refactor_advisor.models import (
    FindingMetrics,
    ImpactDelta,
    RefactorFinding,
)
from nominal_refactor_advisor.source_location import SourceLocation


@dataclass(frozen=True)
class ClassReceiverBound:
    """Sound upper bound on which scanned classes a private helper's receiver can hold."""

    dataclass_only: bool = False
    explicit_classes: frozenset[str] = frozenset()
    families: frozenset[str] = frozenset()

    def union(self, other: ClassReceiverBound) -> ClassReceiverBound:
        return ClassReceiverBound(
            dataclass_only=self.dataclass_only or other.dataclass_only,
            explicit_classes=self.explicit_classes | other.explicit_classes,
            families=self.families | other.families,
        )


class ClassOverlapShape(StrEnum):
    """Which #68 shape one overlap is."""

    DUPLICATE_CLASS = "duplicate_class"
    MISSING_MIXIN = "missing_mixin"


class SubclassAnswers(ABC):
    """Which identity reads of a class a move changes the answer of.

    A read whose answer decides by the class's identity alone (an `isinstance`
    of a value, a class pattern, a type key) changes with every move that
    changes the identity. An `issubclass(C, tested)` whose `C` is a scanned
    class is decided by `C`'s ancestry, so it changes only if the move changes
    whether `C` descends from the tested class (paper1 Prop 3.3, Thm 4.8).
    """

    @abstractmethod
    def changes(self, tested_subclass: str | None) -> bool:
        """Whether a read testing the class `tested_subclass` (none when the
        read tests a value, or no scanned class) answers differently."""

        raise NotImplementedError


class EveryAnswer(SubclassAnswers):
    """The move changes the class's identity itself: every read may answer otherwise."""

    def changes(self, tested_subclass: str | None) -> bool:
        return True


@dataclass(frozen=True)
class AnswersFor(SubclassAnswers):
    """The move gives the tested class new descendants, `classes`: only a read
    asking about one of them, or about a value, answers otherwise."""

    classes: frozenset[str]

    @classmethod
    def gaining(
        cls, tested: str, composers: Iterable[str], class_index: CompactClassFamilyIndex
    ) -> Self:
        """Each composer, and each descendant of one, that does not descend
        from `tested` already becomes one when the composers inherit it."""

        already = {tested, *class_index.descendant_symbols(tested)}
        return cls(
            frozenset(
                symbol
                for composer in composers
                for symbol in (composer, *class_index.descendant_symbols(composer))
                if symbol not in already
            )
        )

    def changes(self, tested_subclass: str | None) -> bool:
        return tested_subclass is None or tested_subclass in self.classes


class ClassOverlapMove(Case):
    """The factoring an overlap calls for, and whose identities it changes.

    `reorders_fields` says whether the move puts moved dataclass fields ahead of
    the class's own, so a call passing fields by position would bind them to
    other parameters.
    """

    reorders_fields: bool
    merges_twins: ClassVar[bool] = False
    """Whether the move deletes one class of an identical pair and keeps the other."""

    @classmethod
    def obligation_classes(
        cls, owner_symbol: str, restating_symbols: Sequence[str]
    ) -> tuple[str, ...]:
        """The classes that name this obligation, in an order the move fixes.

        The owner keeps its place: the move keeps it and redirects or composes
        the others, so each choice of owner is its own obligation.
        """

        return (owner_symbol, *sorted(restating_symbols))

    @classmethod
    @abstractmethod
    def guarded_classes(
        cls,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        class_index: CompactClassFamilyIndex,
    ) -> tuple[CompactIndexedClass, ...]:
        """The classes whose type identity this move changes."""

        raise NotImplementedError

    @classmethod
    def changed_answers(
        cls,
        guarded_class: CompactIndexedClass,
        restating: CompactIndexedClass,
        class_index: CompactClassFamilyIndex,
    ) -> SubclassAnswers:
        """Which identity reads of a guarded class the move answers otherwise."""

        return EveryAnswer()

    @classmethod
    def inherited_checked_symbols(
        cls,
        overlap: ClassBodyOverlap,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        co_restating: CompactIndexedClass | None,
    ) -> frozenset[str]:
        """The classes whose own declarations this move deletes, so an inherited
        copy on any of them cannot be deleted."""

        del owner, restating, co_restating
        return frozenset((overlap.first.symbol, overlap.second.symbol))

    @classmethod
    def receiving_classes(
        cls, restating: Sequence[CompactIndexedClass]
    ) -> tuple[CompactIndexedClass, ...]:
        """The classes that come to have everything the owner has, its ancestry
        included: none, for a move that keeps no class as owner."""

        return ()

    @classmethod
    def _positional_construction_receipts(cls, classes, self):
        """Calls that bind fields by position, for a move that reorders them."""
        receipts = []
        for indexed_class in classes:
            if not indexed_class.dataclass_declaration.has_positional_init_field():
                continue
            positional = self.uses.constructions_of(indexed_class, positional=True)
            if positional:
                receipts.append(KeywordCuredReceipt(OverlapReceiptKind.POSITIONAL_CONSTRUCTION, f'`{indexed_class.qualname}` is constructed by position or unpacking in {len(positional)} place(s); moving its fields ahead of its own would rebind them', tuple((use.location for use in positional[:4])), constructed=(indexed_class.symbol,)))
        return tuple(receipts)

    @classmethod
    def field_order_receipts(
        cls,
        owner: CompactIndexedClass,
        restating: Sequence[CompactIndexedClass],
        verdicts: ClassOverlapVerdicts,
    ) -> tuple[Receipt, ...]:
        """Field-order guards for composing an existing non-keyword-only dataclass owner."""
        del owner, restating, verdicts
        return ()

    @classmethod
    def finish_ladder_candidate(cls, judged, overlap: ClassBodyOverlap, shape, extractable, members, shared_receipts, caller: ClassOverlapVerdicts, first, second, axis_receipts, differing_receipts) -> ClassOverlapCandidate | None:
        """Finish a ladder overlap candidate for this move."""
        if not extractable:
            return judged
        extraction = caller._candidate(overlap, shape, PairRepair(ExtractMixin, first, second, None), extractable, members, shared_receipts, (*axis_receipts, *differing_receipts))
        has_hoist_owner = any(
            owner.tolerates_inherited_declarations and (owner.permitted or owner.keyword_cure)
            for owner in extraction.owner_candidates
        )
        own = frozenset(
            (receipt.kind, receipt.detail)
            for receipt in extraction.refusals
            if not (
                has_hoist_owner
                and receipt.kind is OverlapReceiptKind.INHERITED_DECLARATION
            )
        )
        if not own.isdisjoint(((receipt.kind, receipt.detail) for receipt in judged.refusals)) or not any((owner.permitted or owner.keyword_cure for owner in extraction.owner_candidates)):
            return judged
        return replace(judged, offered=replace(extraction, receipts=(*extraction.receipts, Receipt(OverlapReceiptKind.STRONGER_MOVE_NEEDS, f'`{cls.value}` would need: ' + '; '.join((receipt.detail for receipt in judged.refusals)) + ', so the pair shares a mixin and keeps both identities', tuple((location for receipt in judged.refusals for location in receipt.evidence))))))

    @classmethod
    def checked_construction_classes(
        cls,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        owner: CompactIndexedClass,
    ) -> tuple[CompactIndexedClass, ...]:
        """Classes whose construction compatibility this move checks."""

        del owner
        return tuple(dict.fromkeys((first, second)))

    @classmethod
    def overlap_owner_candidates(cls, first, second, caller: ClassOverlapVerdicts, extractable: tuple[SharedClassBodyDeclaration, ...]):
        """Return candidate owner groups for this overlap move."""
        return ()


class ExistingClassOverlapMoveABC(ClassOverlapMove):
    """Overlap move whose restating classes are rewritten against an existing owner."""

    reorders_fields = False

    @classmethod
    def receiving_classes(
        cls, restating: Sequence[CompactIndexedClass]
    ) -> tuple[CompactIndexedClass, ...]:
        """Every restating class receives the owner's implementation or identity."""

        return tuple(restating)

    @classmethod
    def _positional_construction_receipts(cls, classes, self):
        return ()


class DeleteAndRedirect(ExistingClassOverlapMoveABC):
    """Delete the restating class and point its uses at the owner: its identity is gone."""

    value = "delete_and_redirect"
    merges_twins = True

    @classmethod
    def guarded_classes(
        cls,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        class_index: CompactClassFamilyIndex,
    ) -> tuple[CompactIndexedClass, ...]:
        del class_index
        return (restating, owner)


class ComposeExisting(ExistingClassOverlapMoveABC):
    """The restating class inherits the owner: the owner and any newly gained
    ancestors gain a descendant.

    Only a type test on the owner or a newly gained ancestor can answer
    differently afterwards, since the restating class's instances become
    instances of those classes. The restating class keeps its own type, so
    `isinstance(x, Restating)`, `type(x) is Restating` and a dispatch keyed by
    it answer as before.
    """

    value = "compose_existing"

    @classmethod
    def checked_construction_classes(
        cls,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        owner: CompactIndexedClass,
    ) -> tuple[CompactIndexedClass, ...]:
        return tuple(dict.fromkeys((first, second, owner)))

    @classmethod
    def guarded_classes(
        cls,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        class_index: CompactClassFamilyIndex,
    ) -> tuple[CompactIndexedClass, ...]:
        restating_ancestors = frozenset(class_index.ancestor_symbols(restating.symbol))
        gained = tuple(
            ancestor
            for symbol in class_index.ancestor_symbols(owner.symbol)
            if symbol not in restating_ancestors
            and (ancestor := class_index.class_for(symbol)) is not None
        )
        return (owner, *gained)

    @classmethod
    def changed_answers(
        cls,
        guarded_class: CompactIndexedClass,
        restating: CompactIndexedClass,
        class_index: CompactClassFamilyIndex,
    ) -> SubclassAnswers:
        return AnswersFor.gaining(guarded_class.symbol, (restating.symbol,), class_index)

    @classmethod
    def inherited_checked_symbols(
        cls,
        overlap: ClassBodyOverlap,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        co_restating: CompactIndexedClass | None,
    ) -> frozenset[str]:
        """Composing an existing owner deletes copies only from the restating
        class(es); the owner keeps both its own and its inherited declarations.

        A composer that declares at least one shared declaration itself deletes
        its own copies and inherits the rest identically through the owner; only
        a composer that declares none of the shared names itself has nothing to
        delete and stays blocked on `INHERITED_DECLARATION`.
        """

        del owner
        checked: list[str] = []
        for composer in (restating, co_restating):
            if composer is None:
                continue
            has_own_shared = any(
                (overlap.first.symbol == composer.symbol and shared.first_owner.symbol == composer.symbol)
                or (overlap.second.symbol == composer.symbol and shared.second_owner.symbol == composer.symbol)
                for shared in overlap.shared
            )
            if not has_own_shared:
                checked.append(composer.symbol)
        return frozenset(checked)

    @classmethod
    def field_order_receipts(
        cls,
        owner: CompactIndexedClass,
        restating: Sequence[CompactIndexedClass],
        verdicts: ClassOverlapVerdicts,
    ) -> tuple[Receipt, ...]:
        return verdicts._compose_existing_field_order_receipts(owner, restating)


class NewBaseClassOverlapMoveABC(ClassOverlapMove):
    """Overlap move lifting shared declarations into a shared base or mixin with no identity change."""

    reorders_fields = True

    @classmethod
    def obligation_classes(
        cls, owner_symbol: str, restating_symbols: Sequence[str]
    ) -> tuple[str, ...]:
        """No class is kept as owner: the block moves out of all of them."""

        return tuple(sorted((owner_symbol, *restating_symbols)))

    @classmethod
    def guarded_classes(
        cls,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        class_index: CompactClassFamilyIndex,
    ) -> tuple[CompactIndexedClass, ...]:
        del owner, restating, class_index
        return ()


class PromoteToSharedBase(NewBaseClassOverlapMoveABC):
    """The block moves into the base the two alone share: no identity changes."""

    value = "promote_to_shared_base"


class ExtractMixin(NewBaseClassOverlapMoveABC):
    """Both compose a new mixin nobody tests yet: no identity changes."""

    value = "extract_mixin"

    @classmethod
    def inherited_checked_symbols(
        cls,
        overlap: ClassBodyOverlap,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        co_restating: CompactIndexedClass | None,
    ) -> frozenset[str]:
        del overlap, owner, restating, co_restating
        return frozenset()

    @classmethod
    def finish_ladder_candidate(cls, judged, overlap: ClassBodyOverlap, shape, extractable, members, shared_receipts, caller: ClassOverlapVerdicts, first, second, axis_receipts, differing_receipts) -> ClassOverlapCandidate | None:
        return judged

    @classmethod
    def overlap_owner_candidates(cls, first, second, caller: ClassOverlapVerdicts, extractable: tuple[SharedClassBodyDeclaration, ...]):
        owned = tuple(
            shared
            for shared in extractable
            if shared.first_owner.symbol == first.symbol
            and shared.second_owner.symbol == second.symbol
        )
        if not owned:
            return ()
        return caller.owner_question(
            first,
            second,
            tuple(shared.name for shared in owned),
            {shared.name: shared.kind.shared_receipt.weight for shared in owned},
        ).candidates()


FEW_SHARED_DECLARATIONS = 3
"""Below this many shared declarations the overlap is weak evidence of one concept."""


@dataclass(frozen=True)
class ReportingFloor:
    """Which overlaps become verdicts: enough shared weight, and enough shared
    declarations to read as a missing mixin. A scan reports above the declared
    floor; a move asking about one pair judges it with none."""

    weight: float = MINIMUM_SHARED_WEIGHT
    declarations: int = FEW_SHARED_DECLARATIONS

    def judged_repair(
        self, reported: PairRepair, first: CompactIndexedClass, second: CompactIndexedClass
    ) -> PairRepair:
        """The repair the verdict judges: the one the overlap's shape reports."""

        return reported


class PairRepair(NamedTuple):
    """The move a verdict judges, the class it keeps as owner and the classes
    that restate the owner's block."""

    move: type[ClassOverlapMove]
    owner: CompactIndexedClass
    restating: CompactIndexedClass
    co_restating: CompactIndexedClass | None


@dataclass(frozen=True, kw_only=True)
class MoveRequest(ReportingFloor):
    """A step asks about the pair as the move it makes, whatever repair the
    overlap's shape reports. A duplicate class, or a block a third class already
    declares, can still be extracted, and a pair whose merge is refused can still
    fold its block into the base the two alone share; the step proves the move it
    makes, so the verdict judges that and not the other repair."""

    move: type[ClassOverlapMove] = ExtractMixin
    weight: float = 0.0
    declarations: int = 1

    def judged_repair(
        self, reported: PairRepair, first: CompactIndexedClass, second: CompactIndexedClass
    ) -> PairRepair:
        return PairRepair(self.move, first, second, None)


REPORTED = ReportingFloor()
NO_FLOOR = ReportingFloor(weight=0.0, declarations=1)
PART_DECLARATIONS = 2
"""The fewest names a part of a block shares: across agent-comms censuses 17-19 every
one-name part offered (`close`, `available`, `parts`, `detail`, `updates`, `display`,
`line`) was two classes' coincidence, and the two-name part was a key."""
EXTRACTION = MoveRequest(move=ExtractMixin)



@dataclass(frozen=True)
class ClassUse:
    """One module's reference resolved to a scanned class, with the role it plays there."""

    file_path: str
    reference: CompactClassReference
    role: ClassReferenceRole
    tested_subclass: str | None
    """For an `issubclass` test, the scanned class it asks about."""

    @property
    def consumer(self) -> str:
        return self.reference.consumer

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(
            self.file_path, self.reference.line, self.consumer or "<module>"
        )


@ScanCache.cached
def _base_class_use_index_slot() -> list[
    tuple[
        tuple[CompactModuleClassProjection, ...],
        ClassUseIndex,
        frozenset[str],
    ]
    | None
]:
    """One baseline ``ClassUseIndex`` plus the set of modules whose aliases can
    participate in re-export chains, for O(changed) projection."""

    return [None]


@dataclass(frozen=True)
class ClassUseIndex:
    """Which consumers use each scanned class, and how.

    A reference is resolved only when a class it may name is asked about. Every
    answer the resolver gives ends in the same name as one of the reference's
    parts, or as the last part of an imported prefix's target once it follows
    every re-export rename (`followed_reexports`). Each immutable projection
    indexes its own references by part name once; this index records only the
    few renamed aliases whose resolved tail differs from their local spelling,
    and reads matching references on demand."""

    resolver: CompactClassReferenceResolver
    projections: tuple[CompactModuleClassProjection, ...]
    extra_part_names_by_tail: Mapping[str, tuple[str, ...]]
    _projections_by_part_slot: list[
        Mapping[str, tuple[CompactModuleClassProjection, ...]] | None
    ] = field(default_factory=lambda: [None], repr=False, compare=False)

    @classmethod
    def from_projections(
        cls,
        projections: Sequence[CompactModuleClassProjection],
        class_index: CompactClassFamilyIndex,
    ) -> ClassUseIndex:
        proj_tuple = projections if isinstance(projections, tuple) else tuple(projections)
        if ScanCache.active() is not None:
            slot = _base_class_use_index_slot()
            base_entry = slot[0]
            if base_entry is not None:
                base_projs, base_index, base_reexport_modules = base_entry
                base_by_path = {p.file_path: p for p in base_projs}
                cur_by_path = {p.file_path: p for p in proj_tuple}
                changed = tuple(
                    p for p in proj_tuple if base_by_path.get(p.file_path) is not p
                )
                removed = tuple(
                    p for path, p in base_by_path.items() if path not in cur_by_path
                )
                if len(changed) + len(removed) <= 64:
                    old_changed = tuple(
                        base_by_path[p.file_path]
                        for p in changed
                        if p.file_path in base_by_path
                    )
                    aliases_identical = all(
                        (old_p := base_by_path.get(p.file_path)) is not None
                        and old_p.import_aliases == p.import_aliases
                        and old_p.script_scopes == p.script_scopes
                        for p in changed
                    ) and not removed
                    if aliases_identical:
                        resolver = replace(
                            base_index.resolver,
                            known_symbols=class_index.classes_by_symbol,
                            unique_symbols_by_name=class_index.unique_symbols_by_name,
                            unique_symbols_by_suffix=class_index.unique_symbols_by_suffix,
                        )
                        built_inc = cls(
                            resolver,
                            proj_tuple,
                            base_index.extra_part_names_by_tail,
                        )
                        projected_parts = cls._project_part_index(
                            base_index, proj_tuple, changed, old_changed, removed
                        )
                        if projected_parts is not None:
                            built_inc._projections_by_part_slot[0] = projected_parts
                        return built_inc
                    # Check if any changed/removed module changes a renamed alias or
                    # touches a module referenced as a re-export chain source.
                    def _has_renamed_alias(p: CompactModuleClassProjection) -> bool:
                        for local_name, target in p.import_aliases:
                            if local_name != target.rpartition(".")[2]:
                                return True
                        for script in p.script_scopes:
                            for local_name, target in script.import_aliases:
                                if local_name != target.rpartition(".")[2]:
                                    return True
                        return False

                    touched_modules = {
                        p.module_name for p in (*changed, *old_changed, *removed)
                    }
                    if (
                        touched_modules.isdisjoint(base_reexport_modules)
                        and not any(_has_renamed_alias(p) for p in (*changed, *old_changed, *removed))
                    ):
                        updated_aliases = dict(
                            base_index.resolver.import_aliases_by_module_name
                        )
                        for p in (*old_changed, *removed):
                            updated_aliases.pop(p.module_name, None)
                            for script in p.script_scopes:
                                updated_aliases.pop(script.module_name, None)
                        for p in changed:
                            updated_aliases[p.module_name] = dict(p.import_aliases)
                            for script in p.script_scopes:
                                updated_aliases[script.module_name] = dict(
                                    script.import_aliases
                                )
                        resolver = replace(
                            base_index.resolver,
                            known_symbols=class_index.classes_by_symbol,
                            unique_symbols_by_name=class_index.unique_symbols_by_name,
                            unique_symbols_by_suffix=class_index.unique_symbols_by_suffix,
                            import_aliases_by_module_name=updated_aliases,
                        )
                        built_inc = cls(
                            resolver,
                            proj_tuple,
                            base_index.extra_part_names_by_tail,
                        )
                        projected_parts = cls._project_part_index(
                            base_index, proj_tuple, changed, old_changed, removed
                        )
                        if projected_parts is not None:
                            built_inc._projections_by_part_slot[0] = projected_parts
                        return built_inc

        scoped = CompactClassReferenceResolver.from_index(proj_tuple, class_index)
        script_aliases = {
            script.module_name: dict(script.import_aliases)
            for projection in proj_tuple
            for script in projection.script_scopes
        }
        resolver = (
            replace(
                scoped,
                import_aliases_by_module_name={
                    **scoped.import_aliases_by_module_name,
                    **script_aliases,
                },
            )
            if script_aliases
            else scoped
        )
        import_aliases_by_module = resolver.import_aliases_by_module_name
        reexport_tail: dict[str, str] = {}
        extra_by_tail: dict[str, list[str]] = defaultdict(list)
        reexport_modules: set[str] = set()
        for module_name, aliases in import_aliases_by_module.items():
            for local_name, alias_target in aliases.items():
                tail = reexport_tail.get(alias_target)
                if tail is None:
                    resolved = followed_reexports(
                        alias_target,
                        import_aliases_by_module,
                    )
                    if resolved != alias_target:
                        reexport_modules.add(alias_target.rpartition(".")[0])
                        reexport_modules.add(module_name)
                    tail = resolved.rpartition(".")[2]
                    reexport_tail[alias_target] = tail
                if tail != local_name:
                    extra_by_tail[tail].append(local_name)
                    reexport_modules.add(module_name)
        built = cls(
            resolver,
            proj_tuple,
            {
                tail: tuple(dict.fromkeys(names))
                for tail, names in extra_by_tail.items()
            },
        )
        if ScanCache.active() is not None:
            slot = _base_class_use_index_slot()
            if slot[0] is None:
                slot[0] = (proj_tuple, built, frozenset(reexport_modules))
        return built

    @property
    def _projections_by_part(
        self,
    ) -> Mapping[str, tuple[CompactModuleClassProjection, ...]]:
        cached = self._projections_by_part_slot[0]
        if cached is not None:
            return cached
        by_part: dict[str, list[CompactModuleClassProjection]] = {}
        for projection in self.projections:
            if not projection.class_references and not projection.script_scopes:
                continue
            for part in projection.references_by_part:
                bucket = by_part.get(part)
                if bucket is None:
                    by_part[part] = [projection]
                else:
                    bucket.append(projection)
        built = {part: tuple(projs) for part, projs in by_part.items()}
        self._projections_by_part_slot[0] = built
        return built

    @staticmethod
    def _project_part_index(
        base_index: ClassUseIndex,
        proj_tuple: tuple[CompactModuleClassProjection, ...],
        changed: tuple[CompactModuleClassProjection, ...],
        old_changed: tuple[CompactModuleClassProjection, ...],
        removed: tuple[CompactModuleClassProjection, ...],
    ) -> Mapping[str, tuple[CompactModuleClassProjection, ...]] | None:
        base_by_part = base_index._projections_by_part_slot[0]
        if base_by_part is None:
            return None
        if not changed and not removed:
            return base_by_part
        old_by_path = {p.file_path: p for p in (*old_changed, *removed)}
        new_by_path = {p.file_path: p for p in changed}
        order_by_path = {p.file_path: idx for idx, p in enumerate(proj_tuple)}
        touched_parts: set[str] = set()
        for p in (*old_changed, *removed, *changed):
            touched_parts.update(p.references_by_part)
        if not touched_parts:
            return base_by_part
        updated = dict(base_by_part)
        for part in touched_parts:
            cur_list = [
                p for p in updated.get(part, ()) if p.file_path not in old_by_path
            ]
            for p in changed:
                if part in p.references_by_part:
                    cur_list.append(p)
            if cur_list:
                cur_list.sort(key=lambda p: order_by_path[p.file_path])
                updated[part] = tuple(cur_list)
            else:
                updated.pop(part, None)
        return updated

    def _candidate_references(
        self, terminal_name: str
    ) -> Iterator[tuple[str, str, CompactClassReference]]:
        extra_names = self.extra_part_names_by_tail.get(terminal_name, ())
        by_part_index = self._projections_by_part
        if not extra_names:
            for projection in by_part_index.get(terminal_name, ()):
                entries = projection.references_by_part.get(terminal_name)
                if entries:
                    file_path = projection.file_path
                    for scope_name, reference in entries:
                        yield file_path, scope_name, reference
            return
        wanted_names = (terminal_name, *extra_names)
        candidate_projs: dict[int, CompactModuleClassProjection] = {}
        for name in wanted_names:
            for projection in by_part_index.get(name, ()):
                candidate_projs[id(projection)] = projection
        if not candidate_projs:
            return
        if len(candidate_projs) > 1:
            order_by_id = {id(p): i for i, p in enumerate(self.projections)}
            ordered_projs = sorted(
                candidate_projs.values(), key=lambda p: order_by_id[id(p)]
            )
        else:
            ordered_projs = list(candidate_projs.values())
        for projection in ordered_projs:
            by_part = projection.references_by_part
            matched: list[tuple[str, CompactClassReference]] = []
            for name in wanted_names:
                entries = by_part.get(name)
                if entries:
                    matched.extend(entries)
            if not matched:
                continue
            file_path = projection.file_path
            if len(matched) == 1:
                scope_name, reference = matched[0]
                yield file_path, scope_name, reference
                continue
            seen: set[tuple[str, int]] = set()
            for scope_name, references in (
                (projection.module_name, projection.class_references),
                *(
                    (script.module_name, script.class_references)
                    for script in projection.script_scopes
                ),
            ):
                matched_ids = {
                    id(reference) for scope, reference in matched if scope == scope_name
                }
                if not matched_ids:
                    continue
                for reference in references:
                    reference_id = id(reference)
                    if reference_id in matched_ids and (scope_name, reference_id) not in seen:
                        seen.add((scope_name, reference_id))
                        yield file_path, scope_name, reference

    def resolved(
        self, module_name: str, reference: CompactClassReference
    ) -> tuple[str, ClassReferenceRole] | None:
        """The class the reference's longest resolving prefix names, and its role."""

        for length in range(len(reference.reference_parts), 0, -1):
            symbol = self.resolver.symbol_for(
                module_name=module_name,
                reference_parts=reference.reference_parts[:length],
                allow_unique_unqualified=False,
            )
            if symbol is not None:
                return symbol, (
                    reference.role
                    if length == len(reference.reference_parts)
                    else ClassReferenceRole.OTHER
                )
        return None

    def uses_for(self, symbol: str) -> tuple[ClassUse, ...]:
        """Every reference to the class, in module and reference order."""

        found = self.__dict__.setdefault("_uses", {})
        if symbol not in found:
            found[symbol] = tuple(
                ClassUse(
                    file_path,
                    reference,
                    role,
                    self.resolver.symbol_for(
                        module_name=module_name,
                        reference_parts=reference.tested_subclass,
                        allow_unique_unqualified=False,
                    )
                    if reference.tested_subclass
                    else None,
                )
                for file_path, module_name, reference in self._candidate_references(
                    symbol.rpartition(".")[2]
                )
                for resolved in [self.resolved(module_name, reference)]
                if resolved is not None and resolved[0] == symbol
                for role in [resolved[1]]
            )
        return found[symbol]

    def constructions_of(
        self, indexed_class: CompactIndexedClass, *, positional: bool = False
    ) -> tuple[ClassUse, ...]:
        """Every call that constructs the class, its own methods' included: a
        `cls(...)` in its classmethod binds fields exactly as an outside call
        does, so a change to its fields breaks both. With `positional`, only
        the calls that bind by position or unpacking."""

        return tuple(
            use
            for use in self.uses_for(indexed_class.symbol)
            if use.role is ClassReferenceRole.CONSTRUCTION
            and (
                not positional
                or use.reference.positional_arguments
                or use.reference.unpacked_arguments
            )
        )

    def uses_of(self, indexed_class: CompactIndexedClass) -> tuple[ClassUse, ...]:
        """Uses outside the class's own body."""

        own_prefix = f"{indexed_class.qualname}."
        return tuple(
            use
            for use in self.uses_for(indexed_class.symbol)
            if not (
                use.file_path == indexed_class.file_path
                and (
                    use.consumer == indexed_class.qualname
                    or use.consumer.startswith(own_prefix)
                )
            )
        )

    def consumer_locations(
        self, indexed_class: CompactIndexedClass
    ) -> Mapping[tuple[str, str], SourceLocation]:
        """Each consumer of the class with the first place it uses it."""

        locations: dict[tuple[str, str], SourceLocation] = {}
        for use in self.uses_of(indexed_class):
            if use.consumer:
                locations.setdefault((use.file_path, use.consumer), use.location)
        return locations

    def consumers_of(self, indexed_class: CompactIndexedClass) -> frozenset[tuple[str, str]]:
        """Functions and classes that use the class; the module scope is a declaration site, not a consumer."""

        return frozenset(self.consumer_locations(indexed_class))


def _location(indexed_class: CompactIndexedClass, line: int | None = None, member: str | None = None) -> SourceLocation:
    symbol = indexed_class.qualname if member is None else f"{indexed_class.qualname}.{member}"
    return SourceLocation(indexed_class.file_path, indexed_class.line if line is None else line, symbol)


def _shared_locations(shared: SharedClassBodyDeclaration) -> tuple[SourceLocation, SourceLocation]:
    """Where each class's copy of one shared declaration is made."""

    return (
        _location(shared.first_owner, shared.first_line, shared.name),
        _location(shared.second_owner, shared.second_line, shared.name),
    )


def _construction(indexed_class: CompactIndexedClass) -> tuple[object, ...]:
    return (
        indexed_class.dataclass_declaration.runtime_declaration,
        indexed_class.dataclass_declaration.frozenness,
        indexed_class.metaclass_names,
        indexed_class.class_keyword_names,
        indexed_class.class_decorators_are_promotion_safe,
    )


LITERAL_FORMS = frozenset(("typing.Literal", "typing_extensions.Literal"))
_TYPED_DICT_BASES = frozenset(("typing.TypedDict", "typing_extensions.TypedDict"))
_NAMED_TUPLE_BASES = frozenset(("typing.NamedTuple",))


def _literal_tags(
    indexed_class: CompactIndexedClass, import_aliases: Mapping[str, str]
) -> tuple[tuple[str, int, str], ...]:
    """Fields typed as one literal and defaulting to it: a tag that names the class."""

    tags = []
    for member in indexed_class.direct_member_declarations:
        if member.annotation_expression is None or member.value.constant_string is None:
            continue
        annotation = ast.parse(member.annotation_expression, mode="eval").body
        if not (
            isinstance(annotation, ast.Subscript)
            and isinstance(annotation.slice, ast.Constant)
            and annotation.slice.value == member.value.constant_string
        ):
            continue
        parts = ExpressionReference.decoded(annotation.value).attribute_chain
        if parts is None:
            continue
        qualified = ".".join((import_aliases.get(parts[0], parts[0]), *parts[1:]))
        if qualified in LITERAL_FORMS:
            tags.append((member.name, member.line, member.value.constant_string))
    return tuple(tags)


def top_subpackage(module_name: str) -> str:
    """Return the two-segment subpackage (`pkg.sub`) for nested modules, or the
    root package for top-level modules (`pkg.mod` -> `pkg`)."""

    parts = module_name.split(".")
    if len(parts) >= 3:
        return f"{parts[0]}.{parts[1]}"
    return parts[0]


@dataclass(frozen=True)
class ClassOverlapCandidate(ScoredByReceipts):
    """One verdict: which class owns the block, which restates it, the move, the receipts."""

    shape: ClassOverlapShape
    move: type[ClassOverlapMove]
    owner: CompactIndexedClass
    restating: CompactIndexedClass
    overlap: ClassBodyOverlap
    receipts: tuple[Receipt, ...]
    co_restating: CompactIndexedClass | None = None
    owner_candidates: tuple[OwnerCandidate, ...] = ()
    """For a move that needs an owner decision, where the block could live (#67)."""
    offered: ClassOverlapCandidate | None = None
    """The rung below a move only its own guards refuse: the extraction that
    shares the block on a mixin and keeps both identities (paper1 Thm 4.8). The
    pair's finding is that rung; a move that asks for this one still finds it."""
    has_incompatible_base_regime: bool = False
    """Whether Python forbids mixing the classes' base regimes (e.g. TypedDict/NamedTuple vs regular/dataclass)."""

    @property
    def python_forbids_inheritance(self) -> bool:
        """Whether Python's own class-creation rules forbid every inheritance repair
        on this rung (opposite dataclass frozenness on a field-bearing block, or
        mixing TypedDict/NamedTuple with a regular/dataclass class)."""

        if self.repairs:
            return False
        if not any(
            receipt.kind is OverlapReceiptKind.DIFFERENT_CONSTRUCTION
            for receipt in self.refusals
        ):
            return False
        if self.has_incompatible_base_regime:
            return True
        frozennesses = {
            indexed.dataclass_declaration.frozenness
            for indexed in (self.owner, *self.restating_classes)
        }
        return {DataclassFrozenness.FROZEN, DataclassFrozenness.MUTABLE} <= frozennesses

    @property
    def rungs(self) -> tuple[ClassOverlapCandidate, ...]:
        """This verdict, then the repair it offers below its own move."""

        return (self,) if self.offered is None else (self, *self.offered.rungs)

    @property
    def is_disconnected_package_coincidence(self) -> bool:
        """Whether this overlap pair sits in disconnected subpackages with no
        shared family, no shared consumer, and zero shared concrete methods
        (a coincidental attribute spelling that must not incentivize cross-package
        imports)."""

        if not any(
            receipt.kind is OverlapReceiptKind.UNRELATED_PACKAGES
            for receipt in self.refusals
        ):
            return False
        return not any(
            shared.kind.is_concrete_method
            for shared in self.overlap.shared
        )

    @property
    def is_uncertified_concept_score(self) -> bool:
        """Whether concept receipts give non-positive log-odds (<= 0.50 confidence),
        meaning equal field/value spellings do not certify shared denotation."""

        return self.log_odds <= 0.0

    @property
    def is_inherited_spelling_coincidence(self) -> bool:
        """Whether an overlap across separate families with no shared consumer
        and no shared concrete method rests on at most one directly declared
        name plus inherited base/framework attributes."""

        if len(self.owned_shared_names) > 1:
            return False
        if any(shared.kind.is_concrete_method for shared in self.overlap.shared):
            return False
        return not any(
            receipt.kind
            in (OverlapReceiptKind.SAME_FAMILY, OverlapReceiptKind.SHARED_CONSUMER)
            for receipt in self.receipts
        )

    def append_if_reportable(
        self, out: list[ClassOverlapCandidate]
    ) -> None:
        """Append this candidate when it is a top-level certifiable overlap."""

        if (
            self.offered is None
            and not self.python_forbids_inheritance
            and not self.is_disconnected_package_coincidence
            and not self.is_uncertified_concept_score
            and not self.is_inherited_spelling_coincidence
        ):
            out.append(self)

    @property
    def repairs(self) -> bool:
        """Whether this rung is a repair. No owner moves a block one of whose
        names the classes declare differently or across unrelated packages without
        an explicit owner pick; otherwise a move with owners to choose from repairs
        when one of them is permitted, possibly once built by keyword, and any
        other move when the verdict is."""

        if any(
            receipt.kind
            in (
                OverlapReceiptKind.DECLARATION_DIFFERS,
                OverlapReceiptKind.UNRELATED_PACKAGES,
            )
            for receipt in self.refusals
        ):
            return False
        if self.owner_candidates:
            return any(owner.permitted or owner.keyword_cure for owner in self.owner_candidates)
        return self.permitted

    def ending_with(self, rung: ClassOverlapCandidate) -> ClassOverlapCandidate:
        """This ladder with `rung` below its lowest rung."""

        return replace(self, offered=rung if self.offered is None else self.offered.ending_with(rung))

    @property
    def confidence(self) -> float:
        """The uncalibrated concept score: are these one concept? Guards weigh nothing here."""

        return 1.0 / (1.0 + math.exp(-self.log_odds))

    @property
    def shared_names(self) -> tuple[str, ...]:
        return tuple(shared.name for shared in self.overlap.shared)

    @property
    def inherited_names(self) -> frozenset[str]:
        """Names from the shared block that one class inherits instead of declaring."""
        return frozenset(shared.name for shared in self.overlap.inherited)

    @property
    def owned_shared_names(self) -> tuple[str, ...]:
        """Shared names both classes declare themselves (not inherited)."""
        inherited = self.inherited_names
        return tuple(name for name in self.shared_names if name not in inherited)

    @property
    def restating_classes(self) -> tuple[CompactIndexedClass, ...]:
        return tuple(
            indexed_class
            for indexed_class in (self.restating, self.co_restating)
            if indexed_class is not None
        )

    @property
    def restating_symbols(self) -> frozenset[str]:
        return frozenset(indexed_class.symbol for indexed_class in self.restating_classes)

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        first, second = self.overlap.first, self.overlap.second
        return (
            _location(self.owner),
            _location(self.restating),
            *(() if self.co_restating is None else (_location(self.co_restating),)),
            *(
                location
                for shared in self.overlap.shared
                for location in _shared_locations(shared)
            ),
        )


@dataclass(frozen=True)
class ClassOverlapMetrics(FindingMetrics, ScoredByReceipts):
    """One verdict as finding metrics: the move, the confidence score and every receipt."""

    shape: ClassOverlapShape
    move: type[ClassOverlapMove]
    owner_symbol: str
    restating_symbols: tuple[str, ...]
    shared_declaration_names: tuple[str, ...]
    confidence_score: float
    receipts: tuple[Receipt, ...]
    inherited_declaration_names: tuple[str, ...] = ()
    owner_candidates: tuple[OwnerCandidate, ...] = ()
    owner_pick: PickedOwner | None = None
    """The picker's choice among `owner_candidates`, from a picks file (#67)."""

    @classmethod
    def of(cls, candidate: ClassOverlapCandidate) -> ClassOverlapMetrics:
        inherited = candidate.inherited_names
        return cls(
            shape=candidate.shape,
            move=candidate.move,
            owner_symbol=candidate.owner.symbol,
            restating_symbols=tuple(
                indexed_class.symbol for indexed_class in candidate.restating_classes
            ),
            shared_declaration_names=candidate.shared_names,
            confidence_score=round(candidate.confidence, 4),
            receipts=candidate.receipts,
            inherited_declaration_names=tuple(
                name for name in candidate.shared_names if name in inherited
            ),
            owner_candidates=candidate.owner_candidates,
        )

    @property
    def impact_delta(self) -> ImpactDelta:
        count = len(self.shared_declaration_names)
        return ImpactDelta(
            lower_bound_removable_loc=count,
            upper_bound_removable_loc=count,
            loci_of_change_before=2,
            loci_of_change_after=1,
        )

    @property
    def plan_class_names(self) -> tuple[str, ...]:
        return (self.owner_symbol, *self.restating_symbols)

    def owner_pick_template_defaults(
        self,
        authority_evidence: SourceLocation | None,
    ) -> tuple[str, str, list[dict[str, object]]]:
        del authority_evidence
        permitted = [
            cand
            for cand in self.owner_candidates
            if cand.permitted or cand.keyword_cure
        ]
        ranked_candidates = sorted(
            permitted or list(self.owner_candidates),
            key=lambda cand: cand.confidence,
            reverse=True,
        )
        owner = ""
        because = ""
        if ranked_candidates:
            top = ranked_candidates[0]
            owner = top.candidate_id
            because = top.receipts[0].kind if top.receipts else ""
        candidates: list[dict[str, object]] = [
            {
                "candidate_id": cand.candidate_id,
                "confidence": cand.confidence,
                "permitted": cand.permitted,
                "receipt_kinds": [r.kind for r in cand.receipts],
            }
            for cand in ranked_candidates
        ]
        return (owner, because, candidates)

    def finding_identity(
        self, summary: str, evidence: tuple[SourceLocation, ...]
    ) -> tuple[str, ...]:
        """The obligation: the move, the classes that restate the block, and the
        block.

        Scores, receipts and owner candidates are derived from it and stay out,
        so a pick keyed by this id survives rescoring and line moves.
        """

        return (
            self.move.value,
            ",".join(self.move.obligation_classes(self.owner_symbol, self.restating_symbols)),
            ",".join(sorted(self.shared_declaration_names)),
        )

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        """Stable diff key across shrinking shared blocks and move shifts."""

        pair = (
            tuple(sorted(self.restating_symbols))
            if self.shape is ClassOverlapShape.MISSING_MIXIN and len(self.restating_symbols) >= 2
            else tuple(sorted((self.owner_symbol, *self.restating_symbols)))
        )
        return (finding.detector_id, ",".join(pair))

    def regressed_against(self, base: FindingMetrics) -> bool:
        if not isinstance(base, ClassOverlapMetrics):
            return False
        return not (
            frozenset(self.shared_declaration_names)
            <= frozenset(base.shared_declaration_names)
        )

    plan_field_names = AliasProperty[tuple[str, ...]]("shared_declaration_names")


@ScanCache.cached
def _base_class_overlap_verdicts_slots() -> dict[
    bool,
    tuple[
        ClassOverlapVerdicts,
        tuple[tuple[str, str, bool], ...],
        dict[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]],
    ],
]:
    """Baseline full-scan ``ClassOverlapVerdicts`` and candidate pairs keyed by
    whether field declarations are settled, so settled detector scans and
    unsettled snapshot verdicts each project incrementally without colliding."""

    return {}


@dataclass(frozen=True)
class ClassOverlapVerdicts(DeclaredC3):
    """Every overlap worth a verdict in one scan, with its receipts, over the
    scan's classes and the installed ones they name, in their C3 orders."""

    projections: tuple[CompactModuleClassProjection, ...]
    class_index: CompactClassFamilyIndex

    @cached_property
    def _family_mro_universes(self) -> dict[str, frozenset[str] | None]:
        return {}

    @cached_property
    def _attribute_read_scopes(
        self,
    ) -> dict[
        tuple[str, int, int],
        tuple[str | None, str | None, bool, ClassReceiverBound | None],
    ]:
        return {}

    def mro_universe_for_family(self, family: str) -> frozenset[str] | None:
        """Every scanned class symbol that can appear in `cls.__mro__` for `cls`
        equal to `family` or any scanned descendant of `family`, or `None` when
        `family` is outside the scan or any reachable scanned class has
        incomplete base references."""

        if family in self._family_mro_universes:
            return self._family_mro_universes[family]
        if self.class_index.class_for(family) is None:
            self._family_mro_universes[family] = None
            return None
        scanned: set[str] = set()
        for member in (family, *self.class_index.descendant_symbols(family)):
            for symbol in (member, *self.class_index.ancestor_symbols(member)):
                if symbol in scanned:
                    continue
                indexed = self.class_index.class_for(symbol)
                if indexed is None:
                    continue
                if not indexed.base_references_are_complete:
                    self._family_mro_universes[family] = None
                    return None
                scanned.add(symbol)
        result = frozenset(scanned)
        self._family_mro_universes[family] = result
        return result

    @cached_property
    def _is_settled_projections(self) -> bool:
        return not any(
            p.has_unsettled_field_declarations for p in self.projections
        )

    @cached_property
    def bodies(self) -> ClassBodyIndex:
        index = ClassBodyIndex.from_projections(self.projections)
        if ScanCache.active() is not None:
            base_entry = _base_class_overlap_verdicts_slots().get(
                self._is_settled_projections
            )
            if base_entry is not None:
                base_verdicts = base_entry[0]
                if base_verdicts is not self and "holders" in base_verdicts.bodies.__dict__:
                    self._try_project_holders(index, base_verdicts)
        return index

    def _try_project_holders(
        self,
        index: ClassBodyIndex,
        base_verdicts: ClassOverlapVerdicts,
    ) -> tuple[
        tuple[CompactModuleClassProjection, ...],
        tuple[CompactModuleClassProjection, ...],
        tuple[CompactModuleClassProjection, ...],
        set[ClassBodyDeclarationIdentity],
        bool,
    ] | None:
        """Project ``holders`` incrementally from ``base_verdicts`` when only a
        small set of modules changed without star imports or wrapper edits."""

        cached_delta = self.__dict__.get("_projected_holders_delta")
        if cached_delta is not None:
            return cached_delta
        if any(p.star_import_origins for p in self.projections) or any(
            p.star_import_origins for p in base_verdicts.projections
        ):
            return None
        base_by_path = {p.file_path: p for p in base_verdicts.projections}
        cur_by_path = {p.file_path: p for p in self.projections}
        changed_projs = tuple(
            p for p in self.projections if base_by_path.get(p.file_path) is not p
        )
        removed_projs = tuple(
            p for path, p in base_by_path.items() if path not in cur_by_path
        )
        if len(changed_projs) + len(removed_projs) > 64:
            return None
        old_changed = tuple(
            base_by_path[p.file_path]
            for p in changed_projs
            if p.file_path in base_by_path
        )
        old_wrappers = tuple(
            w for p in (*old_changed, *removed_projs) for w in p.field_declaration_wrappers
        )
        new_wrappers = tuple(
            w for p in changed_projs for w in p.field_declaration_wrappers
        )
        old_constants = tuple(
            c for p in (*old_changed, *removed_projs) for c in p.field_declaration_constants
        )
        new_constants = tuple(
            c for p in changed_projs for c in p.field_declaration_constants
        )
        if old_wrappers != new_wrappers or old_constants != new_constants:
            return None
        if not changed_projs and not removed_projs:
            index.__dict__["holders"] = base_verdicts.bodies.holders
            delta = (changed_projs, old_changed, removed_projs, set(), False)
            self.__dict__["_projected_holders_delta"] = delta
            return delta

        old_symbols = {
            c.symbol for p in (*old_changed, *removed_projs) for c in p.classes
        }
        new_symbols = {c.symbol for p in changed_projs for c in p.classes}
        base_holders = base_verdicts.bodies.holders
        holders_dict: dict[ClassBodyDeclarationIdentity, tuple[str, ...]] = dict(
            base_holders
        )
        touched_idents: dict[ClassBodyDeclarationIdentity, list[str]] = {}
        for sym in old_symbols | new_symbols:
            old_idents: set[ClassBodyDeclarationIdentity] = set()
            if sym in old_symbols and sym in base_verdicts.bodies.classes_by_symbol:
                for decl in base_verdicts.bodies.declarations_of(sym).values():
                    old_idents.update(decl.identities)
            new_idents: set[ClassBodyDeclarationIdentity] = set()
            if sym in new_symbols and sym in index.classes_by_symbol:
                for decl in index.declarations_of(sym).values():
                    new_idents.update(decl.identities)
            if old_idents == new_idents:
                continue
            for ident in old_idents - new_idents:
                bucket = touched_idents.get(ident)
                if bucket is None:
                    bucket = list(holders_dict.get(ident, ()))
                    touched_idents[ident] = bucket
                if sym in bucket:
                    bucket.remove(sym)
            for ident in new_idents - old_idents:
                bucket = touched_idents.get(ident)
                if bucket is None:
                    bucket = list(holders_dict.get(ident, ()))
                    touched_idents[ident] = bucket
                if sym not in bucket:
                    bucket.append(sym)
        limit = index.holder_limit
        any_crossed_limit = False
        for ident, bucket in touched_idents.items():
            old_len = len(base_holders.get(ident, ()))
            new_len = len(bucket)
            if (old_len <= limit) != (new_len <= limit):
                any_crossed_limit = True
            if bucket:
                holders_dict[ident] = tuple(sorted(bucket))
            else:
                holders_dict.pop(ident, None)
        index.__dict__["holders"] = holders_dict
        delta = (
            changed_projs,
            old_changed,
            removed_projs,
            set(touched_idents),
            any_crossed_limit,
        )
        self.__dict__["_projected_holders_delta"] = delta
        return delta

    @cached_property
    def exposure(self) -> CompactRepositoryPublicExposureIndex:
        """What the scanned modules export, for reading a class outside them."""

        return CompactRepositoryPublicExposureIndex(self.projections)

    @property
    def creation(self) -> ClassCreationOrderProof:
        return self.class_index.creation

    def ancestor(self, qualified_name: str) -> CompactIndexedClass | None:
        """The class a base names: the scan's, or else one an installed module
        declares in its `.py` source, read without running it, re-exports followed."""

        return self.class_index.class_for(qualified_name) or installed_class_declarations_declaration(
            qualified_name, self.exposure
        )

    @cached_property
    def uses(self) -> ClassUseIndex:
        return ClassUseIndex.from_projections(self.projections, self.class_index)

    @cached_property
    def field_order_reads(self) -> FieldOrderReads:
        """The scan's ordered field reads: an owner whose composition reorders a
        class they read is refused here and at its apply, by one proof."""

        return FieldOrderReads(self.projections, self.class_index)

    @cached_property
    def import_aliases_by_module(self) -> Mapping[str, Mapping[str, str]]:
        return {
            projection.module_name: dict(projection.import_aliases)
            for projection in self.projections
        }

    @cached_property
    def candidates(self) -> tuple[ClassOverlapCandidate, ...]:
        """A verdict per pair of classes: on their own declarations, or, when
        those are too few, on the declarations they have through their MROs."""

        if ScanCache.active() is not None:
            slots = _base_class_overlap_verdicts_slots()
            settled_key = self._is_settled_projections
            base_entry = slots.get(settled_key)
            if base_entry is None:
                candidates, pairs, by_pair = self._judged_with_pairs(
                    self.bodies.overlaps,
                    self._inheriting_pairs_of(self.bodies.classes_by_symbol),
                )
                slots[settled_key] = (self, pairs, by_pair)
                return candidates
            base_verdicts, base_pairs, base_by_pair = base_entry
            projected = self._projected_candidates(base_verdicts, base_pairs, base_by_pair)
            if projected is not None:
                return projected
        return self.judged(
            self.bodies.overlaps,
            self._inheriting_pairs_of(self.bodies.classes_by_symbol),
        )

    def _judged_with_pairs(
        self,
        overlaps: Iterable[ClassBodyOverlap],
        inheriting_pairs: frozenset[tuple[str, str]],
    ) -> tuple[
        tuple[ClassOverlapCandidate, ...],
        tuple[tuple[str, str, bool], ...],
        dict[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]],
    ]:
        """Run ``judged`` while recording each surviving pair and its verdicts."""

        candidates: list[ClassOverlapCandidate] = []
        judged_direct: set[tuple[str, str]] = set()
        recorded_pairs: list[tuple[str, str, bool]] = []
        by_pair: dict[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]] = {}
        for overlap in overlaps:
            candidate = self.verdict(overlap)
            if candidate is not None:
                rungs = candidate.rungs
                candidates.extend(rungs)
                pair = (overlap.first.symbol, overlap.second.symbol)
                judged_direct.add(pair)
                recorded_pairs.append((pair[0], pair[1], True))
                by_pair[pair] = (True, rungs)
        floor_declarations = REPORTED.declarations
        for first, second in sorted(inheriting_pairs - judged_direct):
            first_resolved = self.resolved_declarations(first)
            second_resolved = self.resolved_declarations(second)
            shared_names = first_resolved.keys() & second_resolved.keys()
            if not shared_names:
                continue
            first_own = self.bodies.declarations_of(first)
            second_own = self.bodies.declarations_of(second)
            if (
                len(shared_names) < floor_declarations
                and not (first_own.keys() <= shared_names)
                and not (second_own.keys() <= shared_names)
            ):
                continue
            first_ancestors = self.class_index.ancestor_symbols(first)
            second_ancestors = self.class_index.ancestor_symbols(second)
            has_candidate_inherited = False
            for name in shared_names:
                first_owner = first_resolved[name].owner.symbol
                second_owner = second_resolved[name].owner.symbol
                if first_owner == second_owner:
                    continue
                if first_owner != first and second_owner != second:
                    continue
                if first_owner == first and second_owner == second:
                    continue
                if first_owner in second_ancestors or second_owner in first_ancestors:
                    continue
                has_candidate_inherited = True
                break
            if not has_candidate_inherited:
                continue
            overlap = self.bodies.overlap(first, second).with_inherited(
                first_resolved,
                second_resolved,
                first_ancestors=first_ancestors,
                second_ancestors=second_ancestors,
            )
            if (
                overlap.inherited
                and (
                    overlap.first_is_contained
                    or overlap.second_is_contained
                    or len(overlap.shared) >= floor_declarations
                )
                and not self._restated_through_an_ancestor(overlap)
                and (candidate := self.verdict(overlap)) is not None
            ):
                rungs = candidate.rungs
                candidates.extend(rungs)
                recorded_pairs.append((first, second, False))
                by_pair[(first, second)] = (False, rungs)
        return tuple(candidates), tuple(recorded_pairs), by_pair

    def _projected_candidates(
        self,
        base_verdicts: ClassOverlapVerdicts,
        base_pairs: tuple[tuple[str, str, bool], ...],
        base_by_pair: Mapping[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]],
    ) -> tuple[ClassOverlapCandidate, ...] | None:
        """Exact incremental projection of ``candidates`` from ``base_verdicts``."""

        bodies = self.bodies
        delta = self._try_project_holders(bodies, base_verdicts)
        if delta is None:
            return None
        changed_projs, old_changed, removed_projs, changed_identities, any_crossed_limit = (
            delta
        )
        if not changed_projs and not removed_projs:
            return base_verdicts.candidates
        if any_crossed_limit:
            return None

        old_symbols = {
            c.symbol for p in (*old_changed, *removed_projs) for c in p.classes
        }
        new_symbols = {c.symbol for p in changed_projs for c in p.classes}
        classes = bodies.classes_by_symbol
        base_bodies = base_verdicts.bodies
        base_index = base_verdicts.class_index
        cur_index = self.class_index

        def _class_semantics_equal(sym: str) -> bool:
            old_cls = base_index.class_for(sym)
            cur_cls = cur_index.class_for(sym)
            if old_cls is None or cur_cls is None:
                return False
            if old_cls == cur_cls:
                return True
            if (
                old_cls.resolved_base_symbols != cur_cls.resolved_base_symbols
                or old_cls.base_references != cur_cls.base_references
                or old_cls.direct_base_count != cur_cls.direct_base_count
                or old_cls.base_references_are_complete != cur_cls.base_references_are_complete
                or old_cls.mro_bases_are_static != cur_cls.mro_bases_are_static
                or old_cls.metaclass_names != cur_cls.metaclass_names
                or old_cls.class_keyword_names != cur_cls.class_keyword_names
                or old_cls.class_header_is_reconstructible != cur_cls.class_header_is_reconstructible
                or old_cls.declares_autoregister_meta != cur_cls.declares_autoregister_meta
                or old_cls.is_final != cur_cls.is_final
                or old_cls.is_abstract != cur_cls.is_abstract
                or old_cls.abstract_method_names != cur_cls.abstract_method_names
                or old_cls.method_names != cur_cls.method_names
                or old_cls.type_parameter_names != cur_cls.type_parameter_names
                or old_cls.enum_declaration != cur_cls.enum_declaration
                or old_cls.base_argument_sources != cur_cls.base_argument_sources
                or old_cls.declared_base_names != cur_cls.declared_base_names
                or old_cls.registry_facts != cur_cls.registry_facts
                or old_cls.star_resolution != cur_cls.star_resolution
                or old_cls.class_decorators_are_promotion_safe
                != cur_cls.class_decorators_are_promotion_safe
            ):
                return False
            if (
                old_cls.dataclass_declaration.semantics_key()
                != cur_cls.dataclass_declaration.semantics_key()
            ):
                return False
            old_in = sym in base_bodies.classes_by_symbol
            cur_in = sym in classes
            if old_in != cur_in:
                return False
            if old_in:
                old_decls = base_bodies.declarations_of(sym)
                cur_decls = bodies.declarations_of(sym)
                if old_decls.keys() != cur_decls.keys():
                    return False
                for name, old_d in old_decls.items():
                    cur_d = cur_decls[name]
                    if (
                        not old_d.same_declaration_as(cur_d)
                        or old_d.identities != cur_d.identities
                        or old_d.kind is not cur_d.kind
                    ):
                        return False
            return True

        direct_changed: set[str] = set()
        line_only_changed: set[str] = set()
        for sym in old_symbols | new_symbols:
            if sym not in old_symbols or sym not in new_symbols:
                direct_changed.add(sym)
            elif not _class_semantics_equal(sym):
                direct_changed.add(sym)
            elif base_index.class_for(sym) != cur_index.class_for(sym):
                line_only_changed.add(sym)

        mro_changed: set[str] = set(direct_changed)
        for sym in direct_changed:
            mro_changed.update(base_index.descendant_symbols(sym))
            mro_changed.update(cur_index.descendant_symbols(sym))

        # Only track exact sibling-dependent effects instead of invalidating all
        # children of hub bases like DeclaredFamily/ABC:
        # 1. sole_shared_base changes only when a base's child count crosses <=2.
        # 2. existing_owner changes when a base gains its first or loses its last child.
        # 3. family_axis_names changes only for sibling pairs sharing a base AND a
        #    member name whose direct declaration on a child of that base changed.
        affected_bases: set[str] = set()
        for sym in mro_changed:
            if (old_cls := base_index.class_for(sym)) is not None:
                affected_bases.update(old_cls.resolved_base_symbols)
            if (cur_cls := cur_index.class_for(sym)) is not None:
                affected_bases.update(cur_cls.resolved_base_symbols)

        sole_base_changed: set[str] = set()
        owner_identities_changed: set[tuple[str, ...]] = set(changed_identities)
        for base_sym in affected_bases:
            old_children = base_index.children_by_symbol.get(base_sym, ())
            cur_children = cur_index.children_by_symbol.get(base_sym, ())
            if old_children != cur_children:
                if len(old_children) <= 2 or len(cur_children) <= 2:
                    sole_base_changed.update(old_children)
                    sole_base_changed.update(cur_children)
                if bool(old_children) != bool(cur_children):
                    for sym in (base_sym, *cur_index.ancestor_symbols(base_sym)):
                        if sym in classes:
                            for decl in bodies.declarations_of(sym).values():
                                owner_identities_changed.update(decl.identities)
                    for sym in (base_sym, *base_index.ancestor_symbols(base_sym)):
                        if sym in base_verdicts.bodies.classes_by_symbol:
                            for decl in base_verdicts.bodies.declarations_of(sym).values():
                                owner_identities_changed.update(decl.identities)

        changed_axis_names_by_base: dict[str, set[str]] = {}
        base_bodies = base_verdicts.bodies
        for sym in direct_changed:
            old_cls = base_index.class_for(sym)
            cur_cls = cur_index.class_for(sym)
            old_bases = set(old_cls.resolved_base_symbols) if old_cls is not None else set()
            cur_bases = set(cur_cls.resolved_base_symbols) if cur_cls is not None else set()
            old_decls = (
                base_bodies.declarations_of(sym)
                if sym in base_bodies.classes_by_symbol
                else {}
            )
            cur_decls = bodies.declarations_of(sym) if sym in classes else {}
            all_names = set(old_decls) | set(cur_decls)
            for base_sym in old_bases ^ cur_bases:
                if all_names:
                    changed_axis_names_by_base.setdefault(base_sym, set()).update(all_names)
            shared_bases = old_bases & cur_bases
            if shared_bases:
                diff_names = {
                    name
                    for name in all_names
                    if (old_d := old_decls.get(name)) is None
                    or (cur_d := cur_decls.get(name)) is None
                    or not old_d.same_declaration_as(cur_d)
                }
                if diff_names:
                    for base_sym in shared_bases:
                        changed_axis_names_by_base.setdefault(base_sym, set()).update(
                            diff_names
                        )

        # Track every class whose ClassUseIndex, FieldOrderReads, or import
        # graph context could have changed across the edited/removed modules.
        old_by_path = {p.file_path: p for p in (*old_changed, *removed_projs)}
        new_by_path = {p.file_path: p for p in changed_projs}
        graph_changed_modules: set[str] = set()
        order_changed = False
        dirty_order_classes: set[str] = set()
        changed_ref_names: set[str] = set()
        base_aliases = base_verdicts.import_aliases_by_module
        cur_aliases = self.import_aliases_by_module
        all_module_names = frozenset(base_aliases) | frozenset(cur_aliases)

        def _scanned_imports_of(aliases: Iterable[tuple[str, str]], own_mod: str) -> frozenset[str]:
            found: set[str] = set()
            for _local, target in aliases:
                parts = target.split(".")
                for length in range(1, len(parts) + 1):
                    cand = ".".join(parts[:length])
                    if cand in all_module_names and cand != own_mod:
                        found.add(cand)
            return frozenset(found)

        def _record_ref_names(refs: Iterable[CompactClassReference]) -> None:
            for ref in refs:
                changed_ref_names.update(ref.reference_parts)
                if ref.tested_subclass:
                    changed_ref_names.update(ref.tested_subclass)

        for path in old_by_path.keys() | new_by_path.keys():
            old_p = old_by_path.get(path)
            new_p = new_by_path.get(path)
            if old_p is None or new_p is None:
                p = new_p if new_p is not None else old_p
                assert p is not None
                graph_changed_modules.add(p.module_name)
                if p.field_order_summaries:
                    order_changed = True
                _record_ref_names(p.class_references)
                for script in p.script_scopes:
                    _record_ref_names(script.class_references)
                for local_name, target in p.import_aliases:
                    changed_ref_names.add(local_name)
                    changed_ref_names.add(target.rpartition(".")[2])
                continue
            if old_p.import_aliases != new_p.import_aliases:
                if _scanned_imports_of(old_p.import_aliases, old_p.module_name) != _scanned_imports_of(
                    new_p.import_aliases, new_p.module_name
                ):
                    graph_changed_modules.add(new_p.module_name)
                old_alias_map = dict(old_p.import_aliases)
                new_alias_map = dict(new_p.import_aliases)
                changed_local_names: set[str] = set()
                for local_name in old_alias_map.keys() | new_alias_map.keys():
                    old_t = old_alias_map.get(local_name)
                    new_t = new_alias_map.get(local_name)
                    if old_t != new_t:
                        changed_local_names.add(local_name)
                        changed_ref_names.add(local_name)
                        if old_t is not None:
                            changed_ref_names.add(old_t.rpartition(".")[2])
                            changed_ref_names.add(
                                followed_reexports(old_t, base_aliases).rpartition(".")[2]
                            )
                        if new_t is not None:
                            changed_ref_names.add(new_t.rpartition(".")[2])
                            changed_ref_names.add(
                                followed_reexports(new_t, cur_aliases).rpartition(".")[2]
                            )
                # Only references whose leading name changed alias, or references
                # added/removed in this module, can change ClassUseIndex resolution.
                if old_p.class_references != new_p.class_references:
                    old_counts = Counter(old_p.class_references)
                    new_counts = Counter(new_p.class_references)
                    _record_ref_names((old_counts - new_counts).elements())
                    _record_ref_names((new_counts - old_counts).elements())
                if changed_local_names:
                    for ref in (*old_p.class_references, *new_p.class_references):
                        if (ref.reference_parts and ref.reference_parts[0] in changed_local_names) or (
                            ref.tested_subclass and ref.tested_subclass[0] in changed_local_names
                        ):
                            changed_ref_names.update(ref.reference_parts)
                            if ref.tested_subclass:
                                changed_ref_names.update(ref.tested_subclass)
            elif old_p.class_references != new_p.class_references:
                old_counts = Counter(old_p.class_references)
                new_counts = Counter(new_p.class_references)
                _record_ref_names((old_counts - new_counts).elements())
                _record_ref_names((new_counts - old_counts).elements())
            if old_p.script_scopes != new_p.script_scopes:
                graph_changed_modules.add(new_p.module_name)
                for script in (*old_p.script_scopes, *new_p.script_scopes):
                    _record_ref_names(script.class_references)
                    for local_name, target in script.import_aliases:
                        changed_ref_names.add(local_name)
                        changed_ref_names.add(target.rpartition(".")[2])
            if old_p.field_order_summaries != new_p.field_order_summaries:
                old_active = {
                    summary.symbol: summary
                    for summary in old_p.field_order_summaries
                    if summary.reads or summary.handed
                }
                new_active = {
                    summary.symbol: summary
                    for summary in new_p.field_order_summaries
                    if summary.reads or summary.handed
                }
                if old_active != new_active:
                    changed_order_syms: list[tuple[str, FunctionOrderSummary | None, FunctionOrderSummary | None]] = []
                    for sym in old_active.keys() | new_active.keys():
                        os_ = old_active.get(sym)
                        ns_ = new_active.get(sym)
                        if os_ != ns_:
                            changed_order_syms.append((sym, os_, ns_))
                    for sym, os_, ns_ in changed_order_syms:
                        if os_ is not None and ns_ is not None and replace(os_, line=0) == replace(ns_, line=0):
                            if ns_.class_symbol is None:
                                # Top-level functions never contribute their line number to
                                # `FieldOrderReads.first_read` (only the class method's line
                                # appears in its message).
                                continue
                            if base_verdicts.field_order_reads.first_read(ns_.class_symbol) is not None:
                                dirty_order_classes.add(ns_.class_symbol)
                            continue
                        cls_sym = (ns_.class_symbol if ns_ is not None else None) or (
                            os_.class_symbol if os_ is not None else None
                        )
                        if cls_sym is None:
                            # A top-level function only affects `FieldOrderReads` when some
                            # function hands a parameter to it by qualified callee name.
                            referenced_externally = any(
                                any(h.callee == sym for h in other_summary.handed)
                                for other_summary in base_verdicts.field_order_reads.by_symbol.values()
                            ) or any(
                                any(h.callee == sym for h in s.handed)
                                for p_ch in changed_projs
                                for s in p_ch.field_order_summaries
                            )
                            if referenced_externally:
                                order_changed = True
                                break
                            continue
                        # If a class method summary changed, it affects only `cls_sym`
                        # and its descendants unless another class hands a parameter to
                        # it by qualified callee name or receiver method name.
                        method_name = ns_.name if ns_ is not None else os_.name  # type: ignore[union-attr]
                        referenced_externally = False
                        for other_summary in base_verdicts.field_order_reads.by_symbol.values():
                            if other_summary.class_symbol == cls_sym:
                                continue
                            if any(
                                h.callee == sym or h.receiver_method == method_name
                                for h in other_summary.handed
                            ):
                                referenced_externally = True
                                break
                        if referenced_externally:
                            order_changed = True
                            break
                        dirty_order_classes.add(cls_sym)

        # Expand renamed-alias parts back to their target tails so renamed
        # references (`from m import Foo as Bar`) invalidate `Foo`.
        if changed_ref_names:
            for tail, extras in base_verdicts.uses.extra_part_names_by_tail.items():
                if not changed_ref_names.isdisjoint(extras):
                    changed_ref_names.add(tail)
            for p in changed_projs:
                for local_name, target in p.import_aliases:
                    tail = target.rpartition(".")[2]
                    if local_name != tail and local_name in changed_ref_names:
                        changed_ref_names.add(tail)

        dirty_symbols: set[str] = (
            set(mro_changed) | sole_base_changed | dirty_order_classes | line_only_changed
        )
        for sym in dirty_order_classes:
            dirty_symbols.update(base_index.descendant_symbols(sym))
            dirty_symbols.update(cur_index.descendant_symbols(sym))
        for name in changed_ref_names:
            dirty_symbols.update(base_index.symbols_by_simple_name.get(name, ()))
            dirty_symbols.update(cur_index.symbols_by_simple_name.get(name, ()))

        graph_affected_cache: dict[str, bool] = {}
        graph_topology_changed = False
        changed_reach_targets: frozenset[str] = frozenset()
        if graph_changed_modules:
            base_mi = base_verdicts.module_imports
            cur_mi = self.module_imports
            if (
                base_mi.package_modules != cur_mi.package_modules
                or base_mi.imports.keys() != cur_mi.imports.keys()
            ):
                graph_topology_changed = True
            else:
                reach_diffs: set[str] = set()
                for mod in graph_changed_modules:
                    diff = base_mi.reachable(mod) ^ cur_mi.reachable(mod)
                    if diff:
                        reach_diffs.update(diff)
                changed_reach_targets = frozenset(reach_diffs)

        def _module_sees_graph_change(module_name: str) -> bool:
            if not graph_changed_modules:
                return False
            if module_name in graph_changed_modules:
                return True
            if graph_topology_changed:
                return True
            if not changed_reach_targets:
                return False
            cached_hit = graph_affected_cache.get(module_name)
            if cached_hit is None:
                base_reach = base_verdicts.module_imports.reachable(module_name)
                cur_reach = self.module_imports.reachable(module_name)
                cached_hit = (
                    module_name in changed_reach_targets
                    or base_reach != cur_reach
                    or not cur_reach.isdisjoint(changed_reach_targets)
                )
                graph_affected_cache[module_name] = cached_hit
            return cached_hit

        live_mro = frozenset(sym for sym in mro_changed if sym in classes)
        live_affected = frozenset(sym for sym in (mro_changed | sole_base_changed) if sym in classes)

        holders = bodies.holders
        limit = bodies.holder_limit
        direct_pairs: set[tuple[str, str]] = set()
        for ident in changed_identities:
            group = holders.get(ident, ())
            if 2 <= len(group) <= limit:
                for sym in group:
                    if sym in new_symbols or sym in live_affected:
                        for other in group:
                            if other != sym:
                                direct_pairs.add(
                                    (sym, other) if sym < other else (other, sym)
                                )
        for sym in live_affected:
            for decl in bodies.declarations_of(sym).values():
                for ident in decl.identities:
                    group = holders.get(ident, ())
                    if 2 <= len(group) <= limit:
                        for other in group:
                            if other != sym:
                                direct_pairs.add(
                                    (sym, other) if sym < other else (other, sym)
                                )
        # Any unchanged sibling pair sharing a base whose axis-name declarations
        # changed may flip from filtered-out to reported (or vice versa).
        axis_dirty_pairs: set[tuple[str, str]] = set()
        for base_sym, changed_names in changed_axis_names_by_base.items():
            children = [
                child
                for child in cur_index.children_by_symbol.get(base_sym, ())
                if child in classes
            ]
            by_name: dict[str, list[str]] = {}
            for child in children:
                child_decls = bodies.declarations_of(child)
                for name in changed_names:
                    if name in child_decls:
                        by_name.setdefault(name, []).append(child)
            for members in by_name.values():
                if len(members) < 2:
                    continue
                for i, first_sym in enumerate(members):
                    for second_sym in members[i + 1 :]:
                        pair = (
                            (first_sym, second_sym)
                            if first_sym < second_sym
                            else (second_sym, first_sym)
                        )
                        axis_dirty_pairs.add(pair)
                        first_decls = bodies.declarations_of(first_sym)
                        second_decls = bodies.declarations_of(second_sym)
                        if any(
                            ident in holders
                            and len(holders[ident]) <= limit
                            and first_sym in holders[ident]
                            and second_sym in holders[ident]
                            for shared_name in first_decls.keys() & second_decls.keys()
                            for ident in first_decls[shared_name].identities
                        ):
                            direct_pairs.add(pair)

        # Any new or changed inheriting pair (holder, inheritor) must touch
        # live_affected on either side: either `inheritor in live_affected`
        # (recomputed via _inheriting_pairs_of), or `holder in live_affected`
        # paired with descendants of co-holders of its own declaration identities.
        inh_pairs: set[tuple[str, str]] = set(self._inheriting_pairs_of(live_affected))
        for holder in live_affected:
            holder_family = {
                holder,
                *cur_index.ancestor_symbols(holder),
                *cur_index.descendant_symbols(holder),
            }
            for decl in bodies.declarations_of(holder).values():
                for ident in decl.identities:
                    group = holders.get(ident, ())
                    if len(group) > limit:
                        continue
                    for owner in group:
                        if owner == holder:
                            continue
                        for desc in cur_index.descendant_symbols(owner):
                            if desc in classes and desc not in holder_family:
                                inh_pairs.add(
                                    (holder, desc) if holder < desc else (desc, holder)
                                )

        for first, second, was_direct in base_pairs:
            if first not in classes or second not in classes:
                continue
            pair = (first, second)
            if was_direct:
                if pair not in direct_pairs:
                    # Confirm they still share at least one pairing identity.
                    first_decls = bodies.declarations_of(first)
                    second_decls = bodies.declarations_of(second)
                    if any(
                        ident in holders
                        and len(holders[ident]) <= limit
                        and first in holders[ident]
                        and second in holders[ident]
                        for name in first_decls.keys() & second_decls.keys()
                        for ident in first_decls[name].identities
                    ):
                        direct_pairs.add(pair)
            else:
                inh_pairs.add(pair)

        def _can_reuse_cached(
            first: str,
            second: str,
            rungs: tuple[ClassOverlapCandidate, ...],
        ) -> bool:
            if (
                first in dirty_symbols
                or second in dirty_symbols
                or (first, second) in axis_dirty_pairs
            ):
                return False
            first_decls = bodies.declarations_of(first)
            second_decls = bodies.declarations_of(second)
            for shared in rungs[0].overlap.shared:
                if (
                    shared.first_owner.symbol in dirty_symbols
                    or shared.second_owner.symbol in dirty_symbols
                ):
                    return False
                if owner_identities_changed:
                    owner1_decls = (
                        first_decls
                        if shared.first_owner.symbol == first
                        else bodies.declarations_of(shared.first_owner.symbol)
                    )
                    owner2_decls = (
                        second_decls
                        if shared.second_owner.symbol == second
                        else bodies.declarations_of(shared.second_owner.symbol)
                    )
                    d1 = owner1_decls.get(shared.name)
                    d2 = owner2_decls.get(shared.name)
                    if (d1 is not None and not owner_identities_changed.isdisjoint(d1.identities)) or (
                        d2 is not None and not owner_identities_changed.isdisjoint(d2.identities)
                    ):
                        return False
            for rung in rungs:
                if (
                    rung.owner.symbol in dirty_symbols
                    or rung.owner.symbol not in classes
                    or rung.restating.symbol in dirty_symbols
                    or rung.restating.symbol not in classes
                ):
                    return False
                if rung.co_restating is not None and (
                    rung.co_restating.symbol in dirty_symbols
                    or rung.co_restating.symbol not in classes
                ):
                    return False
                if rung.move is ExtractMixin or rung.owner_candidates:
                    if order_changed:
                        return False
                    if graph_changed_modules and (
                        _module_sees_graph_change(rung.owner.module_name)
                        or _module_sees_graph_change(rung.restating.module_name)
                        or (
                            rung.co_restating is not None
                            and _module_sees_graph_change(rung.co_restating.module_name)
                        )
                    ):
                        return False
                    for owner_cand in rung.owner_candidates:
                        if not dirty_symbols.isdisjoint(owner_cand.composers):
                            return False
                        if not dirty_symbols.isdisjoint(owner_cand.subject):
                            return False
                        if graph_changed_modules:
                            for sym in (*owner_cand.composers, *owner_cand.subject):
                                indexed = cur_index.class_for(sym)
                                if indexed is not None and _module_sees_graph_change(
                                    indexed.module_name
                                ):
                                    return False
            return True

        base_direct_set = {
            (first, second) for first, second, was_direct in base_pairs if was_direct
        }
        base_inh_set = {
            (first, second) for first, second, was_direct in base_pairs if not was_direct
        }
        candidates: list[ClassOverlapCandidate] = []
        judged: set[tuple[str, str]] = set()
        for first, second in sorted(direct_pairs):
            cached = base_by_pair.get((first, second))
            if cached is None:
                if (
                    (first, second) in base_direct_set
                    and first not in mro_changed
                    and second not in mro_changed
                    and (first, second) not in axis_dirty_pairs
                ):
                    continue
            elif cached[0] and _can_reuse_cached(first, second, cached[1]):
                candidates.extend(cached[1])
                judged.add((first, second))
                continue
            candidate = self.verdict(bodies.overlap(first, second))
            if candidate is not None:
                candidates.extend(candidate.rungs)
                judged.add((first, second))
        floor_declarations = REPORTED.declarations
        for first, second in sorted(inh_pairs - judged):
            cached = base_by_pair.get((first, second))
            if cached is None:
                if (
                    (first, second) in base_inh_set
                    and first not in mro_changed
                    and second not in mro_changed
                    and (first, second) not in axis_dirty_pairs
                ):
                    continue
            elif not cached[0] and _can_reuse_cached(first, second, cached[1]):
                candidates.extend(cached[1])
                continue
            first_resolved = self.resolved_declarations(first)
            second_resolved = self.resolved_declarations(second)
            shared_names = first_resolved.keys() & second_resolved.keys()
            if not shared_names:
                continue
            first_own = bodies.declarations_of(first)
            second_own = bodies.declarations_of(second)
            if (
                len(shared_names) < floor_declarations
                and not (first_own.keys() <= shared_names)
                and not (second_own.keys() <= shared_names)
            ):
                continue
            first_ancestors = self.class_index.ancestor_symbols(first)
            second_ancestors = self.class_index.ancestor_symbols(second)
            has_candidate_inherited = False
            for name in shared_names:
                first_owner = first_resolved[name].owner.symbol
                second_owner = second_resolved[name].owner.symbol
                if first_owner == second_owner:
                    continue
                if first_owner != first and second_owner != second:
                    continue
                if first_owner == first and second_owner == second:
                    continue
                if first_owner in second_ancestors or second_owner in first_ancestors:
                    continue
                has_candidate_inherited = True
                break
            if not has_candidate_inherited:
                continue
            overlap = bodies.overlap(first, second).with_inherited(
                first_resolved,
                second_resolved,
                first_ancestors=first_ancestors,
                second_ancestors=second_ancestors,
            )
            if (
                overlap.inherited
                and (
                    overlap.first_is_contained
                    or overlap.second_is_contained
                    or len(overlap.shared) >= floor_declarations
                )
                and not self._restated_through_an_ancestor(overlap)
                and (candidate := self.verdict(overlap)) is not None
            ):
                candidates.extend(candidate.rungs)
        return tuple(candidates)

    def candidates_touching(self, symbols: frozenset[str]) -> tuple[ClassOverlapCandidate, ...]:
        """The verdicts `candidates` holds whose owner or restating classes include
        one of `symbols`, in the same order, judging only the pairs such a verdict
        can come from. A pair's verdict is owned by one of its classes or by a
        class declaring its shared declarations itself, so each such pair shares
        a declaration one of `symbols` makes, or is an inheriting pair starting
        from a class that inherits one. A verdict reads only its own overlap and
        the scan's indexes, so a pair judged alone is judged as it is among all
        of them; a move proving one composition asks this instead of judging
        every overlap in the scan on each virtual source."""

        if "candidates" in self.__dict__:
            found = self.candidates
        else:
            touching = self.__dict__.setdefault("_candidates_touching", {})
            if symbols not in touching:
                touching[symbols] = self.judged(
                    self.bodies.overlaps_sharing_with(symbols),
                    self._inheriting_pairs_of(self._inheritors_pairing_with(symbols)),
                )
            found = touching[symbols]
        return tuple(
            candidate
            for candidate in found
            if not symbols.isdisjoint((candidate.owner.symbol, *candidate.restating_symbols))
        )

    def requested_verdict(self, first: str, second: str) -> ClassOverlapCandidate | None:
        """The verdict on one pair a move asks about, judged without the reporting
        floor. `REPORTED` decides which overlaps a scan reports; a
        composition a move asks for, such as a new mixin's composer, is judged on
        its own pair with every other receipt and guard."""

        return self.verdict(self.bodies.overlap(first, second), NO_FLOOR)

    def requested_as(
        self, first: str, second: str, move: type[ClassOverlapMove]
    ) -> ClassOverlapCandidate | None:
        """The verdict on one pair judged as `move`, the move a step makes."""

        return self.verdict(self.bodies.overlap(first, second), MoveRequest(move=move))

    def requested_extractions_restating(
        self, anchor: str, names: Iterable[str]
    ) -> Iterator[ClassOverlapCandidate]:
        """The extraction of `names` out of `anchor` into a new mixin, judged on
        `anchor` and each class that declares every one of them itself: the pairs
        a step extracting those names can be asking about."""

        holders = [
            frozenset(
                self.bodies.holders.get(
                    self.declaration(anchor, name).require_proved(f"`{anchor}.{name}`").identity,
                    (),
                )
            )
            for name in names
        ]
        restaters = frozenset.intersection(*holders) - {anchor} if holders else frozenset()
        for other in sorted(restaters):
            if (verdict := self.verdict(self.bodies.overlap(anchor, other), EXTRACTION)) is not None:
                yield from verdict.rungs

    def judged(
        self,
        overlaps: Iterable[ClassBodyOverlap],
        inheriting_pairs: frozenset[tuple[str, str]],
    ) -> tuple[ClassOverlapCandidate, ...]:
        """The verdicts on these overlaps, then on these inheriting pairs that
        share nothing of their own."""

        direct_cache: dict[
            tuple[str, str], tuple[ClassOverlapCandidate, ...] | None
        ] = self.__dict__.setdefault("_judged_direct_pairs", {})
        inh_cache: dict[
            tuple[str, str], tuple[ClassOverlapCandidate, ...]
        ] = self.__dict__.setdefault("_judged_inheriting_pairs", {})
        candidates: list[ClassOverlapCandidate] = []
        judged: set[tuple[str, str]] = set()
        for overlap in overlaps:
            pair_key = (overlap.first.symbol, overlap.second.symbol)
            if pair_key in direct_cache:
                cached_rungs = direct_cache[pair_key]
            else:
                candidate = self.verdict(overlap)
                cached_rungs = candidate.rungs if candidate is not None else None
                direct_cache[pair_key] = cached_rungs
            if cached_rungs is not None:
                candidates.extend(cached_rungs)
                judged.add(pair_key)
        floor_declarations = REPORTED.declarations
        for first, second in sorted(inheriting_pairs - judged):
            pair_key = (first, second)
            cached_inh = inh_cache.get(pair_key)
            if cached_inh is not None:
                if cached_inh:
                    candidates.extend(cached_inh)
                continue
            first_resolved = self.resolved_declarations(first)
            second_resolved = self.resolved_declarations(second)
            shared_names = first_resolved.keys() & second_resolved.keys()
            if not shared_names:
                inh_cache[pair_key] = ()
                continue
            first_own = self.bodies.declarations_of(first)
            second_own = self.bodies.declarations_of(second)
            if (
                len(shared_names) < floor_declarations
                and not (first_own.keys() <= shared_names)
                and not (second_own.keys() <= shared_names)
            ):
                inh_cache[pair_key] = ()
                continue
            first_ancestors = self.class_index.ancestor_symbols(first)
            second_ancestors = self.class_index.ancestor_symbols(second)
            has_candidate_inherited = False
            for name in shared_names:
                first_owner = first_resolved[name].owner.symbol
                second_owner = second_resolved[name].owner.symbol
                if first_owner == second_owner:
                    continue
                if first_owner != first and second_owner != second:
                    continue
                if first_owner == first and second_owner == second:
                    continue
                if first_owner in second_ancestors or second_owner in first_ancestors:
                    continue
                has_candidate_inherited = True
                break
            if not has_candidate_inherited:
                inh_cache[pair_key] = ()
                continue
            overlap = self.bodies.overlap(first, second).with_inherited(
                first_resolved,
                second_resolved,
                first_ancestors=first_ancestors,
                second_ancestors=second_ancestors,
            )
            if (
                overlap.inherited
                and (
                    overlap.first_is_contained
                    or overlap.second_is_contained
                    or len(overlap.shared) >= floor_declarations
                )
                and not self._restated_through_an_ancestor(overlap)
                and (candidate := self.verdict(overlap)) is not None
            ):
                inh_rungs = candidate.rungs
                inh_cache[pair_key] = inh_rungs
                candidates.extend(inh_rungs)
            else:
                inh_cache[pair_key] = ()
        return tuple(candidates)

    def resolved_declarations(
        self, symbol: str
    ) -> Mapping[str, ResolvedClassBodyDeclaration]:
        """A scanned class's declarations through the known prefix of its MRO;
        nothing for a class outside the scan."""

        resolved = self.__dict__.setdefault("_resolved_declarations", {})
        if symbol not in resolved:
            resolved[symbol] = (
                self.bodies.resolved_declarations_of(
                    self.class_index.mro_authority.lookup_prefix(symbol)
                )
                if symbol in self.bodies.classes_by_symbol
                else {}
            )
        return resolved[symbol]

    def declared_through_ancestry(self, symbol: str) -> Mapping[str, ResolvedClassBodyDeclaration]:
        """Every name the class or any scanned ancestor declares, with the first
        class along its ancestry to declare it. Whether a class has a member does
        not depend on which ancestor wins its lookup, so this reads past a base the
        lookup prefix cannot order."""

        found: dict[str, ResolvedClassBodyDeclaration] = {}
        for declaring in (symbol, *self.class_index.ancestor_symbols(symbol)):
            indexed = self.bodies.classes_by_symbol.get(declaring)
            if indexed is None:
                continue
            for name, declaration in self.bodies.declarations_of(declaring).items():
                found.setdefault(name, ResolvedClassBodyDeclaration(declaration, indexed))
        return found

    def _restated_through_an_ancestor(self, overlap: ClassBodyOverlap) -> bool:
        """One class has every shared copy exactly as one of its ancestors has
        it: that ancestor and the other class are the overlap, judged as their
        own pair, and every descendant would only repeat it."""

        for indexed_class, owners in (
            (overlap.first, {shared.name: shared.first_owner.symbol for shared in overlap.shared}),
            (overlap.second, {shared.name: shared.second_owner.symbol for shared in overlap.shared}),
        ):
            for ancestor in self.class_index.ancestor_symbols(indexed_class.symbol):
                resolved = self.resolved_declarations(ancestor)
                if all(
                    name in resolved and resolved[name].owner.symbol == owner
                    for name, owner in owners.items()
                ):
                    return True
        return False

    def declaration(self, symbol: str, name: str) -> ClassBodyDeclaration:
        """The declaration of `name` the class answers with, own or inherited."""

        return self.resolved_declarations(symbol)[name].declaration

    def copyable_block_fields(
        self, symbol: str, block: Iterable[str]
    ) -> frozenset[str]:
        """The names of the block that the class declares as copyable fields, own or
        inherited, across dataclass and non-dataclass classes alike."""

        resolved = self.resolved_declarations(symbol)
        field_names: set[str] = set()
        for name in block:
            found = resolved.get(name)
            if found is None or not found.declaration.kind.is_field:
                continue
            owner_dc = found.owner.dataclass_declaration
            field_decl = next(
                (item for item in owner_dc.fields if item.name == name),
                None,
            )
            if (
                field_decl is not None
                and not field_decl.role.contributes_semantic_field
                and field_decl.role.has_known_field_position
            ):
                continue
            field_names.add(name)
        return frozenset(field_names)

    def block_fields(self, symbol: str, block: Iterable[str]) -> frozenset[str]:
        """The names of the block that the class declares as dataclass fields, own or
        inherited: only a block with one needs a dataclass to hold it."""

        resolved = self.resolved_declarations(symbol)
        return frozenset(
            name
            for name in self.copyable_block_fields(symbol, block)
            if resolved[name].owner.dataclass_declaration.generates_construction
        )

    def _inheriting_pairs_of(self, symbols: Iterable[str]) -> frozenset[tuple[str, str]]:
        """Pairs where one of `symbols` inherits a declaration another class makes itself.

        The other is not the ancestor it inherits from, and neither is an
        ancestor of the other. Declarations more than `holder_limit` classes
        make do not pair, as for own declarations.
        """

        cached_by_symbol: dict[
            str, tuple[tuple[str, str], ...]
        ] = self.__dict__.setdefault("_inheriting_pairs_by_symbol", {})
        pairs: set[tuple[str, str]] = set()
        missing: list[str] = []
        for symbol in symbols:
            hit = cached_by_symbol.get(symbol)
            if hit is not None:
                pairs.update(hit)
            else:
                missing.append(symbol)
        if not missing:
            return frozenset(pairs)
        class_index = self.class_index
        holder_limit = self.bodies.holder_limit
        symbol_items: list[
            tuple[str, set[str], list[tuple[str, tuple[ClassBodyDeclarationIdentity, ...]]]]
        ] = []
        wanted_names: set[str] = set()
        wanted_identities: set[ClassBodyDeclarationIdentity] = set()
        for symbol in missing:
            ancestors = class_index.ancestor_symbols(symbol)
            if not ancestors:
                cached_by_symbol[symbol] = ()
                continue
            family = {symbol, *ancestors, *class_index.descendant_symbols(symbol)}
            inherited_entries: list[tuple[str, tuple[ClassBodyDeclarationIdentity, ...]]] = []
            for name, resolved in self.resolved_declarations(symbol).items():
                if resolved.owner.symbol == symbol:
                    continue
                identities = resolved.declaration.identities
                if identities:
                    inherited_entries.append((name, identities))
                    wanted_names.add(name)
                    wanted_identities.update(identities)
            if inherited_entries:
                symbol_items.append((symbol, family, inherited_entries))
            else:
                cached_by_symbol[symbol] = ()
        if not symbol_items:
            return frozenset(pairs)
        holders_map = self.bodies.holders_for_identities(
            frozenset(wanted_names), frozenset(wanted_identities)
        )
        for symbol, family, inherited_entries in symbol_items:
            sym_pairs: set[tuple[str, str]] = set()
            for _name, identities in inherited_entries:
                for identity in identities:
                    holders = holders_map.get(identity, ())
                    if len(holders) > holder_limit:
                        continue
                    for holder in holders:
                        if holder in family:
                            continue
                        sym_pairs.add(
                            (holder, symbol) if holder < symbol else (symbol, holder)
                        )
            cached_by_symbol[symbol] = tuple(sym_pairs)
            pairs.update(sym_pairs)
        return frozenset(pairs)

    def _inheritors_pairing_with(self, symbols: frozenset[str]) -> tuple[str, ...]:
        """Every class an inheriting pair with one of `symbols` can start from:
        the symbols themselves, and each class inheriting a declaration whose
        identity one of them makes. The owner it inherits from holds that
        identity too, so the class is that owner or one of its descendants."""

        found: dict[str, None] = dict.fromkeys(
            symbol for symbol in symbols if symbol in self.bodies.classes_by_symbol
        )
        wanted_names: set[str] = set()
        wanted_identities: list[ClassBodyDeclarationIdentity] = []
        for symbol in tuple(found):
            for name, declaration in self.bodies.declarations_of(symbol).items():
                identities = declaration.identities
                if identities:
                    wanted_names.add(name)
                    wanted_identities.extend(identities)
        if not wanted_identities:
            return tuple(found)
        holders_map = self.bodies.holders_for_identities(
            frozenset(wanted_names), frozenset(wanted_identities)
        )
        for identity in wanted_identities:
            holders = holders_map.get(identity, ())
            if len(holders) > self.bodies.holder_limit:
                continue
            for owner in holders:
                found.update(
                    dict.fromkeys(
                        descendant
                        for descendant in self.class_index.descendant_symbols(owner)
                        if descendant in self.bodies.classes_by_symbol
                    )
                )
        return tuple(found)

    def resolved(self, indexed_class: CompactIndexedClass) -> CompactIndexedClass:
        """The class as the family index resolved it: its bases are symbols there."""

        return self.class_index.class_for(indexed_class.symbol) or indexed_class

    def verdict(
        self, overlap: ClassBodyOverlap, floor: ReportingFloor = REPORTED
    ) -> ClassOverlapCandidate | None:
        """The ladder over the whole block; when none of its rungs is a repair,
        that ladder ends with the one over the largest part of the block that is:
        first the names both classes declare the same way, where an owner can
        hoist one a class inherits; then those each class declares itself; then
        those of them that are not fields, which a plain mixin takes with no
        dataclass to agree on. The rest stays declared in each class (paper1
        Thm 4.8 on the part)."""

        ladder = self.ladder(overlap, floor)
        if ladder is None or ladder.rungs[-1].repairs:
            return ladder
        agreeing = overlap.agreeing_names
        parts = (
            overlap.matching_names,
            agreeing,
            frozenset(shared.name for shared in overlap.shared if shared.name in agreeing and not shared.kind.is_field),
        )
        tried: set[frozenset[str]] = {frozenset(shared.name for shared in overlap.shared)}
        for part in parts:
            if not part or part in tried:
                continue
            tried.add(part)
            # The whole block already passed the floor as one concept; the part
            # needs no weight of its own, but one name alone is no shared block.
            below = self.ladder(
                self.declaring(overlap, part).restricted(part),
                replace(
                    floor,
                    weight=NO_FLOOR.weight,
                    declarations=min(floor.declarations, PART_DECLARATIONS),
                ),
            )
            if below is None or not below.rungs[-1].repairs:
                continue
            lowest = ladder.rungs[-1]
            refusals = tuple(
                {
                    receipt.detail: receipt
                    for receipt in (
                        *lowest.refusals,
                        *(receipt for owner in lowest.owner_candidates for receipt in owner.refusals),
                    )
                }.values()
            )
            withheld = sorted(frozenset(shared.name for shared in overlap.shared) - part)
            note = Receipt(
                OverlapReceiptKind.STRONGER_MOVE_NEEDS,
                "the whole block would need: "
                + "; ".join(receipt.detail for receipt in refusals)
                + f", so the repair moves {', '.join(f'`{name}`' for name in sorted(part))} "
                + f"and each class keeps {', '.join(f'`{name}`' for name in withheld)}",
                tuple(location for receipt in refusals for location in receipt.evidence),
            )
            return ladder.ending_with(replace(below, receipts=(*below.receipts, note)))
        return ladder

    def declaring(self, overlap: ClassBodyOverlap, names: frozenset[str]) -> ClassBodyOverlap:
        """The overlap of the two classes that declare `names` themselves: this
        one, or, when one class inherits every one of them from one ancestor,
        the other class beside that ancestor, whose repair its heir inherits."""

        owners = frozenset(
            (shared.first_owner.symbol, shared.second_owner.symbol)
            for shared in overlap.shared
            if shared.name in names
        )
        if len(owners) != 1:
            return overlap
        ((first, second),) = owners
        if (first, second) == (overlap.first.symbol, overlap.second.symbol):
            return overlap
        return self.bodies.overlap(first, second)

    def ladder(
        self, overlap: ClassBodyOverlap, floor: ReportingFloor = REPORTED
    ) -> ClassOverlapCandidate | None:
        """The verdict on this block, with the extraction below a move only its
        own guards refuse."""

        if (
            not overlap.first_is_contained
            and not overlap.second_is_contained
            and len(overlap.shared) < floor.declarations
        ):
            return None
        first, second = self.resolved(overlap.first), self.resolved(overlap.second)
        if second.symbol in self.class_index.ancestor_symbols(
            first.symbol
        ) or first.symbol in self.class_index.ancestor_symbols(second.symbol):
            return None
        members = frozenset(
            (*first.direct_enum_member_names, *second.direct_enum_member_names)
        )
        axis = self.family_axis_names(first, second, overlap)
        extractable = tuple(
            shared
            for shared in overlap.shared
            if shared.name not in members and shared.name not in axis
        )
        shared_receipts = tuple(
            Receipt(
                shared.kind.shared_receipt,
                shared.receipt_text,
                _shared_locations(shared),
            )
            for shared in extractable
        )
        differing_receipts = tuple(
            Receipt(
                OverlapReceiptKind.DECLARATION_DIFFERS,
                f"`{shared.name}` is declared differently in each class: one "
                "declaration cannot serve both, so the repair keeps each declaration",
                _shared_locations(shared),
            )
            for shared in extractable
            if shared.declaration_differs
        )
        axis_receipts = tuple(
            Receipt(
                OverlapReceiptKind.FAMILY_AXIS_VALUE,
                f"`{shared.name}` is equal here but `{axis[shared.name]}` answers "
                "it differently: a row of the family's value table, not a shared block",
                _shared_locations(shared),
            )
            for shared in overlap.shared
            if shared.name in axis
        )
        if sum(receipt.weight for receipt in shared_receipts) < floor.weight:
            return None
        if not members and (overlap.first_is_contained or overlap.second_is_contained):
            shape = ClassOverlapShape.DUPLICATE_CLASS
            owner, restating = self._owner_and_restating(overlap)
            move = (
                DeleteAndRedirect
                if overlap.first_is_contained
                and overlap.second_is_contained
                and owner.base_resolution_is_complete
                and restating.base_resolution_is_complete
                and set(restating.resolved_base_symbols)
                <= set(owner.resolved_base_symbols)
                and _construction(owner) == _construction(restating)
                else ComposeExisting
            )
            co_restating = None
        elif len(extractable) >= floor.declarations:
            shape = ClassOverlapShape.MISSING_MIXIN
            existing = self.existing_owner(first, second, extractable)
            if existing is not None:
                owner, restating, co_restating = existing, first, second
                move = ComposeExisting
            else:
                owner, restating = self._ordered_by_dependency(first, second)
                co_restating = None
                move = (
                    PromoteToSharedBase
                    if self.sole_shared_base(
                        first, second, tuple(shared.name for shared in extractable)
                    )
                    is not None
                    else ExtractMixin
                )
        else:
            return None
        judged = self._candidate(
            overlap,
            shape,
            floor.judged_repair(PairRepair(move, owner, restating, co_restating), first, second),
            extractable,
            members,
            shared_receipts,
            (*axis_receipts, *differing_receipts),
        )
        if judged.permitted or judged.keyword_cure:
            return judged
        return judged.move.finish_ladder_candidate(judged, overlap, shape, extractable, members, shared_receipts, self, first, second, axis_receipts, differing_receipts)

    def _candidate(
        self,
        overlap: ClassBodyOverlap,
        shape: ClassOverlapShape,
        repair: PairRepair,
        extractable: tuple[SharedClassBodyDeclaration, ...],
        members: frozenset[str],
        shared_receipts: tuple[Receipt, ...],
        difference_receipts: tuple[Receipt, ...],
    ) -> ClassOverlapCandidate:
        """The verdict on one repair of the pair: its move, owner and receipts."""

        first, second = self.resolved(overlap.first), self.resolved(overlap.second)
        move, owner, restating, co_restating = repair
        checked_classes = move.checked_construction_classes(first, second, owner)
        consumer_receipts = self._consumer_receipts(first, second)
        family_receipts = self._family_receipts(first, second)
        return ClassOverlapCandidate(
            shape=shape,
            move=move,
            owner=owner,
            restating=restating,
            overlap=overlap,
            co_restating=co_restating,
            has_incompatible_base_regime=self._has_incompatible_base_regime(checked_classes),
            owner_candidates=(
                move.overlap_owner_candidates(first, second, self, extractable)
            ),
            receipts=self._with_package_boundary_receipt(
                first,
                second,
                extractable,
                family_receipts,
                consumer_receipts,
                (
                    *shared_receipts,
                    *(
                        ()
                        if co_restating is None
                        else (
                            Receipt(
                                OverlapReceiptKind.EXISTING_OWNER,
                                f"`{owner.qualname}` already declares the block; both "
                                "classes restate it",
                                (_location(owner),),
                            ),
                        )
                    ),
                    *difference_receipts,
                    *self._inherited_receipts(
                        overlap,
                        move.inherited_checked_symbols(
                            overlap, owner, restating, co_restating
                        ),
                    ),
                    *self._size_receipts(extractable, first, second),
                    *self._member_receipts(overlap, members),
                    *self._kept_difference_receipts(overlap),
                    *consumer_receipts,
                    *family_receipts,
                    *self._construction_receipts(
                        first, second, move, owner, tuple(shared.name for shared in extractable)
                    ),
                    *self._identity_receipts(owner, restating, move),
                    *self._supplied_member_receipts(
                        move,
                        owner,
                        tuple(composer for composer in (restating, co_restating) if composer is not None),
                        frozenset(shared.name for shared in overlap.shared),
                    ),
                    *move.field_order_receipts(
                        owner,
                        tuple(composer for composer in (restating, co_restating) if composer is not None),
                        self,
                    ),
                    *(
                        self._positional_construction_receipts(
                            move, (first, second)
                        )
                        if move is not ExtractMixin
                        else ()
                    ),
                ),
            ),
        )

    @cached_property
    def module_imports(self) -> ModuleImportGraph:
        if ScanCache.active() is not None:
            slots = _base_class_overlap_verdicts_slots()
            base_entry = slots.get(self._is_settled_projections) or next(
                iter(slots.values()), None
            )
            if base_entry is not None:
                base_verdicts = base_entry[0]
                if (
                    base_verdicts is not self
                    and "module_imports" in base_verdicts.__dict__
                ):
                    base_mi = base_verdicts.module_imports
                    base_by_mod = {
                        p.module_name: p for p in base_verdicts.projections
                    }
                    if len(self.projections) == len(base_by_mod) and all(
                        p.module_name in base_by_mod for p in self.projections
                    ):
                        changed = [
                            p
                            for p in self.projections
                            if (old_p := base_by_mod[p.module_name]) is not p
                            and old_p.import_aliases is not p.import_aliases
                            and old_p.import_aliases != p.import_aliases
                        ]
                        if not changed:
                            return base_mi
                        modules = frozenset(base_mi.imports)
                        repo_roots = frozenset(module.split(".", 1)[0] for module in modules)
                        stdlib_roots = sys.stdlib_module_names
                        new_imports = dict(base_mi.imports)
                        new_ext_roots = dict(base_mi.direct_external_roots)
                        dirty: set[str] = set()
                        for p in changed:
                            mod = p.module_name
                            targets: set[str] = set()
                            ext_roots: set[str] = set()
                            for target in dict(p.import_aliases).values():
                                parts = target.split(".")
                                for length in range(1, len(parts) + 1):
                                    cand = ".".join(parts[:length])
                                    if cand in modules and cand != mod:
                                        targets.add(cand)
                                if target:
                                    root = parts[0]
                                    if root not in stdlib_roots and root not in repo_roots:
                                        ext_roots.add(root)
                            frozen = frozenset(targets)
                            frozen_ext = frozenset(ext_roots)
                            if (
                                frozen != base_mi.imports[mod]
                                or frozen_ext != base_mi.direct_external_roots.get(mod, frozenset())
                            ):
                                new_imports[mod] = frozen
                                new_ext_roots[mod] = frozen_ext
                                dirty.add(mod)
                        if not dirty:
                            return base_mi
                        graph = ModuleImportGraph(new_imports, direct_external_roots=new_ext_roots)
                        clean_reachable = {
                            k: v
                            for k, v in base_mi._reachable.items()
                            if v.isdisjoint(dirty)
                        }
                        graph._reachable.update(clean_reachable)
                        graph._transitive_external_roots.update(
                            (k, v)
                            for k, v in base_mi._transitive_external_roots.items()
                            if k in clean_reachable
                        )
                        return graph
        return ModuleImportGraph.from_aliases(
            {
                module_name: tuple(aliases.values())
                for module_name, aliases in self.import_aliases_by_module.items()
            }
        )

    def owner_question(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        block: tuple[str, ...],
        weights: Mapping[str, float],
    ) -> BlockOwnerQuestion:
        """Where the block `first` and `second` share could live; `first`'s
        declarations are the block's identities."""

        block_declarations = {
            name: self.declaration(first.symbol, name).require_proved(
                f"`{first.qualname}.{name}`"
            )
            for name in block
        }
        identities = {
            name: declaration.identity for name, declaration in block_declarations.items()
        }

        def own_holders_of(name: str) -> frozenset[str]:
            return frozenset(self.bodies.holders.get(identities[name], ()))

        def holders_of(name: str) -> frozenset[str]:
            holders = self.bodies.holders.get(identities[name], ())
            return frozenset(
                symbol
                for holder in holders
                for symbol in (holder, *self.class_index.descendant_symbols(holder))
            )

        def declares_differently(symbol: str, name: str) -> bool:
            for declaring in (symbol, *self.class_index.ancestor_symbols(symbol)):
                if declaring not in self.bodies.classes_by_symbol:
                    continue
                declaration = self.bodies.declarations_of(declaring).get(name)
                if declaration is not None:
                    return not declaration.same_declaration_as(block_declarations[name])
            return False

        def declared_names(symbol: str) -> frozenset[str]:
            return frozenset(
                name
                for declaring in (symbol, *self.class_index.ancestor_symbols(symbol))
                if declaring in self.bodies.classes_by_symbol
                for name in self.bodies.declarations_of(declaring)
            )

        def constructions_of(symbol: str, positional: bool = False) -> tuple[SourceLocation, ...]:
            indexed_class = self.class_index.class_for(symbol)
            if indexed_class is None:
                return ()
            return tuple(
                use.location
                for use in self.uses.constructions_of(indexed_class, positional=positional)
            )

        def copies_of(symbol: str) -> tuple[tuple[SourceLocation, tuple[str, ...]], ...]:
            indexed_class = self.class_index.class_for(symbol)
            if indexed_class is None:
                return ()
            return tuple(
                (use.location, use.reference.copied_fields)
                for use in self.uses.uses_for(indexed_class.symbol)
                if use.role is ClassReferenceRole.CONSTRUCTION
                and use.reference.copied_fields
            )

        return BlockOwnerQuestion(
            first=first,
            second=second,
            block=block,
            weights=weights,
            copies_of=copies_of,
            holders_of=holders_of,
            own_holders_of=own_holders_of,
            declared_names=declared_names,
            required_fields=frozenset(
                name
                for name in block
                if block_declarations[name].kind is ClassBodyDeclarationKind.FIELD
            ),
            block_fields=(
                self.block_fields(first.symbol, block)
                | self.block_fields(second.symbol, block)
            ),
            copyable_block_fields=(
                self.copyable_block_fields(first.symbol, block)
                | self.copyable_block_fields(second.symbol, block)
            ),
            constructions_of=constructions_of,
            positional_constructions_of=lambda symbol: constructions_of(
                symbol, positional=True
            ),
            same_construction=lambda one, other: self.construction_kept(one, other, block),
            declares_differently=declares_differently,
            class_for=self.class_index.class_for,
            ancestors_of=self.class_index.ancestor_symbols,
            descendants_of=self.class_index.descendant_symbols,
            consumers_of=self.uses.consumers_of,
            use_locations=self.uses.consumer_locations,
            imports=self.module_imports,
            field_order_read=self.field_order_reads.read_of,
            base_regime=self._base_regime_compatibility(first, second),
        )

    def existing_owner(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        extractable: Sequence[SharedClassBodyDeclaration],
    ) -> CompactIndexedClass | None:
        """The smallest existing owner of the block: a scanned class other classes
        already inherit, whose own or inherited declarations include the block.

        A class that only restates the block too is not its owner; one that
        other classes compose for it already is. The owner is never one of the
        two classes, nor an ancestor or descendant of either, nor a class whose
        creation makes it an identity (a registry, class keywords, a
        metaclass): composing it would enroll both classes in what it
        identifies, so the block stays a mixin to extract, with that class one
        more declaration of it. Between owners, the one with the fewest
        effective declarations owns least beyond the block.
        """

        candidates: set[str] | None = None
        for shared in extractable:
            holders = {
                holder
                for identity in self.declaration(first.symbol, shared.name).identities
                for holder in self.bodies.holders.get(identity, ())
            }
            having = holders | {
                descendant
                for holder in holders
                for descendant in self.class_index.descendant_symbols(holder)
            }
            candidates = having if candidates is None else candidates & having
        excluded = {
            first.symbol,
            second.symbol,
            *self.class_index.ancestor_symbols(first.symbol),
            *self.class_index.ancestor_symbols(second.symbol),
            *self.class_index.descendant_symbols(first.symbol),
            *self.class_index.descendant_symbols(second.symbol),
        }
        options = sorted(
            (
                sum(
                    len(self.bodies.declarations_of(symbol))
                    for symbol in (candidate, *self.class_index.ancestor_symbols(candidate))
                    if symbol in self.bodies.classes_by_symbol
                ),
                candidate,
            )
            for candidate in (candidates or set()) - excluded
            if (indexed := self.class_index.class_for(candidate)) is not None
            and self.class_index.children_by_symbol.get(candidate)
            and not indexed.declared_identity_reasons
        )
        return self.class_index.class_for(options[0][1]) if options else None

    def _positional_construction_receipts(
        self,
        move: type[ClassOverlapMove],
        classes: Sequence[CompactIndexedClass],
    ) -> tuple[Receipt, ...]:
        """Calls that bind fields by position, for a move that reorders them."""

        return move._positional_construction_receipts(classes, self)

    def _family_peers(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        excluded: frozenset[str] = frozenset(),
    ) -> set[str]:
        """Direct siblings and cousins sharing a scanned ancestor with both classes,
        excluding the pair themselves and their own ancestors/descendants."""

        first_ancestors = set(self.class_index.ancestor_symbols(first.symbol))
        second_ancestors = set(self.class_index.ancestor_symbols(second.symbol))
        shared_ancestors = (
            (set(first.resolved_base_symbols) & set(second.resolved_base_symbols))
            | (first_ancestors & second_ancestors)
        )
        if not shared_ancestors:
            return set()
        drop = (
            excluded
            | {first.symbol, second.symbol}
            | first_ancestors
            | second_ancestors
            | set(self.class_index.descendant_symbols(first.symbol))
            | set(self.class_index.descendant_symbols(second.symbol))
        )
        peers: set[str] = set()
        for anc in shared_ancestors:
            peers.update(self.class_index.descendant_symbols(anc))
        return peers - drop

    def family_axis_names(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        overlap: ClassBodyOverlap,
    ) -> Mapping[str, str]:
        """Shared names a third sibling or cousin in the same scanned family declares
        differently, with that peer.

        Checks both peers under shared scanned ancestors of ``(first, second)``
        (so inserting an intermediate base between a family root and a pair of
        siblings preserves family-axis detection) and peers of the declaring
        owners of each shared member."""

        axis: dict[str, str] = {}
        family_peers = self._family_peers(first, second)
        first_declarations = self.bodies.declarations_of(first.symbol)
        for sibling in sorted(family_peers):
            if sibling not in self.bodies.classes_by_symbol:
                continue
            for name, declaration in self.bodies.declarations_of(sibling).items():
                if (
                    name not in axis
                    and name in first_declarations
                    and any(shared.name == name for shared in overlap.shared)
                    and not declaration.same_declaration_as(first_declarations[name])
                ):
                    axis[name] = sibling.rsplit(".", 1)[-1]
        for shared in overlap.shared:
            if shared.name in axis:
                continue
            first_owner = self.resolved(shared.first_owner)
            second_owner = self.resolved(shared.second_owner)
            if (first_owner.symbol, second_owner.symbol) == (
                first.symbol,
                second.symbol,
            ):
                continue
            owner_siblings = self._family_peers(
                first_owner,
                second_owner,
                excluded=frozenset((first.symbol, second.symbol)),
            )
            owner_decl = self.bodies.declarations_of(first_owner.symbol).get(shared.name)
            if owner_decl is None:
                continue
            for sibling in sorted(owner_siblings):
                if sibling not in self.bodies.classes_by_symbol:
                    continue
                sib_decl = self.bodies.declarations_of(sibling).get(shared.name)
                if sib_decl is not None and not sib_decl.same_declaration_as(owner_decl):
                    axis[shared.name] = sibling.rsplit(".", 1)[-1]
                    break
        return axis

    def sole_shared_base(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        block: Sequence[str] = (),
    ) -> CompactIndexedClass | None:
        """A scanned direct base of both whose only direct children are these two.

        When both classes share more than one sole direct base (for example a
        plain method mixin alongside a shared `@dataclass` base), prefer a base
        that does not already bind a name in `block` and matches whether `block`
        carries dataclass fields.
        """

        common = set(first.resolved_base_symbols) & set(second.resolved_base_symbols)
        candidates: list[CompactIndexedClass] = []
        for symbol in sorted(common):
            base = self.class_index.class_for(symbol)
            if base is None:
                continue
            children = set(self.class_index.children_by_symbol.get(symbol, ()))
            if children == {first.symbol, second.symbol}:
                candidates.append(base)
        if not candidates:
            return None
        if len(candidates) == 1 or not block:
            return candidates[0]
        block_names = frozenset(block)
        needs_dataclass_fields = not self.takes_no_field(None, block, first, second)
        target_runtime = first.dataclass_declaration.runtime_declaration

        def rank(base: CompactIndexedClass) -> tuple[int, int, int, str]:
            already_binds = int(
                not block_names.isdisjoint(self.bodies.declarations_of(base.symbol))
            )
            if needs_dataclass_fields:
                dataclass_mismatch = int(
                    not base.dataclass_declaration.generates_construction
                    or base.dataclass_declaration.runtime_declaration != target_runtime
                )
                frozen_mismatch = int(
                    not DataclassFrozenness.agree(
                        (
                            base.dataclass_declaration.frozenness,
                            first.dataclass_declaration.frozenness,
                            second.dataclass_declaration.frozenness,
                        )
                    )
                )
            else:
                dataclass_mismatch = int(base.dataclass_declaration.generates_construction)
                frozen_mismatch = 0
            return (already_binds, dataclass_mismatch, frozen_mismatch, base.symbol)

        return min(candidates, key=rank)

    def _owner_and_restating(
        self, overlap: ClassBodyOverlap
    ) -> tuple[CompactIndexedClass, CompactIndexedClass]:
        """The contained body owns the block; between equal bodies, the one with fewer bases."""

        first, second = self.resolved(overlap.first), self.resolved(overlap.second)
        if overlap.first_is_contained and not overlap.second_is_contained:
            return first, second
        if overlap.second_is_contained and not overlap.first_is_contained:
            return second, first
        return tuple(
            sorted(
                (first, second),
                key=lambda item: (
                    len(item.resolved_base_symbols),
                    -len(self.uses.consumers_of(item)),
                    item.symbol,
                ),
            )
        )

    @staticmethod
    def _inherited_receipts(
        overlap: ClassBodyOverlap,
        checked_symbols: frozenset[str],
    ) -> tuple[Receipt, ...]:
        """A move deletes a class's own copies; an inherited copy is its
        ancestor's, which the move does not touch."""

        if not checked_symbols:
            return ()
        return tuple(
            Receipt(
                OverlapReceiptKind.INHERITED_DECLARATION,
                f"`{indexed_class.qualname}` inherits `{shared.name}` from "
                f"`{owner.qualname}`: the move deletes only declarations a class makes itself",
                _shared_locations(shared),
            )
            for shared in overlap.inherited
            for indexed_class, owner in (
                (overlap.first, shared.first_owner),
                (overlap.second, shared.second_owner),
            )
            if indexed_class.symbol in checked_symbols
            and owner.symbol != indexed_class.symbol
        )

    @staticmethod
    def _size_receipts(
        extractable: Sequence[object],
        first: CompactIndexedClass,
        second: CompactIndexedClass,
    ) -> tuple[Receipt, ...]:
        if len(extractable) >= FEW_SHARED_DECLARATIONS:
            return ()
        return (
            Receipt(
                OverlapReceiptKind.FEW_DECLARATIONS,
                f"only {len(extractable)} shared declaration(s)",
                (_location(first), _location(second)),
            ),
        )

    @staticmethod
    def _member_receipts(
        overlap: ClassBodyOverlap, members: frozenset[str]
    ) -> tuple[Receipt, ...]:
        shared_members = tuple(
            shared for shared in overlap.shared if shared.name in members
        )
        if not shared_members:
            return ()
        return (
            Receipt(
                OverlapReceiptKind.IDENTITY_DECLARED,
                f"{len(shared_members)} shared enum member(s) "
                f"({', '.join(shared.name for shared in shared_members[:4])}) are "
                "identities of each enum and stay where they are",
                tuple(
                    _location(shared.first_owner, shared.first_line, shared.name)
                    for shared in shared_members[:4]
                ),
            ),
        )

    @staticmethod
    def _kept_difference_receipts(
        overlap: ClassBodyOverlap,
    ) -> tuple[Receipt, ...]:
        return tuple(
            Receipt(
                OverlapReceiptKind.KEPT_DIFFERENCE,
                f"`{divergent.name}` answers differently and stays in each class",
                (
                    _location(overlap.first, divergent.first.line, divergent.name),
                    _location(overlap.second, divergent.second.line, divergent.name),
                ),
            )
            for divergent in overlap.divergent
        )

    def _consumer_receipts(
        self, first: CompactIndexedClass, second: CompactIndexedClass
    ) -> tuple[Receipt, ...]:
        shared = sorted(self.uses.consumers_of(first) & self.uses.consumers_of(second))
        if not shared:
            return (
                Receipt(
                    OverlapReceiptKind.NO_SHARED_CONSUMER,
                    f"no function or class uses both (`{first.qualname}`: "
                    f"{len(self.uses.consumers_of(first))} consumer(s), "
                    f"`{second.qualname}`: {len(self.uses.consumers_of(second))})",
                    (_location(first), _location(second)),
                ),
            )
        uses = {
            (use.file_path, use.consumer): use
            for use in (*self.uses.uses_of(first), *self.uses.uses_of(second))
        }
        return (
            Receipt(
                OverlapReceiptKind.SHARED_CONSUMER,
                f"{len(shared)} consumer(s) use both: "
                + ", ".join(f"`{consumer}`" for _file_path, consumer in shared[:4]),
                tuple(uses[key].location for key in shared[:4]),
            ),
        )

    def _family_receipts(
        self, first: CompactIndexedClass, second: CompactIndexedClass
    ) -> tuple[Receipt, ...]:
        common = sorted(
            set(self.class_index.ancestor_symbols(first.symbol))
            & set(self.class_index.ancestor_symbols(second.symbol))
        )
        if common:
            ancestor = self.class_index.class_for(common[0])
            return (
                Receipt(
                    OverlapReceiptKind.SAME_FAMILY,
                    f"both descend from scanned `{common[0]}`",
                    () if ancestor is None else (_location(ancestor),),
                ),
            )
        return (
            Receipt(
                OverlapReceiptKind.SEPARATE_FAMILIES,
                "no scanned ancestor in common",
                (_location(first), _location(second)),
            ),
        )

    @cached_property
    def reportable_candidates(self) -> tuple[ClassOverlapCandidate, ...]:
        """Top-level certifiable overlap candidates across the scan."""

        out: list[ClassOverlapCandidate] = []
        for candidate in self.candidates:
            candidate.append_if_reportable(out)
        return tuple(out)

    def reportable_candidates_touching(
        self, target_symbols: frozenset[str]
    ) -> tuple[ClassOverlapCandidate, ...]:
        """Top-level certifiable overlap candidates touching `target_symbols`."""

        out: list[ClassOverlapCandidate] = []
        for candidate in self.candidates_touching(target_symbols):
            candidate.append_if_reportable(out)
        return tuple(out)

    @cached_property
    def subpackage_edges(self) -> frozenset[tuple[str, str]]:
        """Direct import edges between distinct top-level subpackages in the scan."""

        edges: set[tuple[str, str]] = set()
        for source_module, targets in self.module_imports.imports.items():
            source_package = top_subpackage(source_module)
            for target_module in targets:
                target_package = top_subpackage(target_module)
                if source_package != target_package:
                    edges.add((source_package, target_package))
        return frozenset(edges)

    def _ordered_by_dependency(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
    ) -> tuple[CompactIndexedClass, CompactIndexedClass]:
        """Orient `(owner, restating)` upstream-first when two subpackages have a
        one-way dependency edge (`downstream -> upstream`), instead of arbitrary
        alphabetical order."""

        first_pkg = top_subpackage(first.module_name)
        second_pkg = top_subpackage(second.module_name)
        if first_pkg == second_pkg:
            return first, second
        edges = self.subpackage_edges
        if (first_pkg, second_pkg) in edges and (second_pkg, first_pkg) not in edges:
            return second, first
        return first, second

    def _with_package_boundary_receipt(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        extractable: Sequence[SharedClassBodyDeclaration],
        family_receipts: Sequence[Receipt],
        consumer_receipts: Sequence[Receipt],
        receipts: tuple[Receipt, ...],
    ) -> tuple[Receipt, ...]:
        """Append `UNRELATED_PACKAGES` when coupling disconnected subpackages that
        share no ancestor or consumer, or `DOWNSTREAM_PROJECTION` when a downstream
        subpackage mirrors only fields of an upstream domain record."""

        first_package = top_subpackage(first.module_name)
        second_package = top_subpackage(second.module_name)
        if first_package == second_package:
            return receipts
        edges = self.subpackage_edges
        first_imports_second = (first_package, second_package) in edges
        second_imports_first = (second_package, first_package) in edges
        if first_imports_second or second_imports_first:
            if (
                first_imports_second != second_imports_first
                and not any(shared.kind.is_concrete_method for shared in extractable)
            ):
                downstream, upstream = (
                    (first, second) if first_imports_second else (second, first)
                )
                downstream_pkg = top_subpackage(downstream.module_name)
                upstream_pkg = top_subpackage(upstream.module_name)
                return (
                    *receipts,
                    Receipt(
                        OverlapReceiptKind.DOWNSTREAM_PROJECTION,
                        f"`{downstream.qualname}` (`{downstream_pkg}`) sits downstream "
                        f"of `{upstream.qualname}` (`{upstream_pkg}`) across a one-way "
                        f"dependency (`{downstream_pkg}` -> `{upstream_pkg}`) with "
                        f"field-only overlap — prefer holding or deriving "
                        f"`{downstream.qualname}` from `{upstream.qualname}` instead "
                        "of extracting a horizontal field mixin",
                        (_location(downstream), _location(upstream)),
                    ),
                )
            return receipts
        if any(
            receipt.kind is OverlapReceiptKind.SAME_FAMILY
            for receipt in family_receipts
        ):
            return receipts
        if any(
            receipt.kind is OverlapReceiptKind.SHARED_CONSUMER
            for receipt in consumer_receipts
        ):
            return receipts
        return (
            *receipts,
            Receipt(
                OverlapReceiptKind.UNRELATED_PACKAGES,
                f"`{first.qualname}` (`{first_package}`) and `{second.qualname}` "
                f"(`{second_package}`) sit in disconnected subpackages with no import "
                "edge, no shared scanned ancestor, and no shared consumer — confirm "
                "whether this overlap is one concept and pick a lower shared owner "
                f"instead of coupling `{first_package}` and `{second_package}`",
                (_location(first), _location(second)),
            ),
        )

    def _closed_base_regime(self, indexed_class: CompactIndexedClass) -> str | None:
        """Return `'TypedDict'` or `'NamedTuple'` when Python forbids mixing this
        class in one MRO with classes outside that regime, else `None`."""

        for sym in (
            indexed_class.symbol,
            *self.class_index.ancestor_symbols(indexed_class.symbol),
        ):
            current = self.class_index.class_for(sym)
            if current is None:
                continue
            for ref in current.base_references:
                qname = ".".join(ref.resolved_parts)
                if qname in _TYPED_DICT_BASES:
                    return "TypedDict"
                if qname in _NAMED_TUPLE_BASES:
                    return "NamedTuple"
        return None

    def _has_incompatible_base_regime(
        self, checked_classes: Sequence[CompactIndexedClass]
    ) -> bool:
        return len({self._closed_base_regime(indexed) for indexed in checked_classes}) > 1

    def python_forbids_pair(
        self, first: CompactIndexedClass, second: CompactIndexedClass
    ) -> bool:
        """Whether Python forbids combining `first` and `second` through a shared
        base or mixin (TypedDict/NamedTuple mismatch or frozen vs mutable dataclass)."""

        if self._has_incompatible_base_regime((first, second)):
            return True
        return not DataclassFrozenness.agree(
            (
                first.dataclass_declaration.frozenness,
                second.dataclass_declaration.frozenness,
            )
        )

    def _incompatible_base_regime_detail(
        self, checked_classes: Sequence[CompactIndexedClass]
    ) -> str:
        return ", ".join(
            f"`{indexed.qualname}` is {self._closed_base_regime(indexed) or 'regular class'}"
            for indexed in checked_classes
        )

    def _base_regime_compatibility(
        self, first: CompactIndexedClass, second: CompactIndexedClass
    ) -> BaseRegimeCompatibility:
        if not self._has_incompatible_base_regime((first, second)):
            return COMPATIBLE_BASE_REGIME
        return IncompatibleBaseRegime(
            detail=self._incompatible_base_regime_detail((first, second)),
            locations=(_location(first), _location(second)),
        )

    def _construction_receipts(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        move: type[ClassOverlapMove] | None = None,
        owner: CompactIndexedClass | None = None,
        block: Sequence[str] = (),
    ) -> tuple[Receipt, ...]:
        checked_classes = tuple(
            dict.fromkeys(
                (first, second, owner)
                if move is ComposeExisting and owner is not None
                else (first, second)
            )
        )
        incompatible_regime = self._has_incompatible_base_regime(checked_classes)
        plain_base = not incompatible_regime and self._plain_base(
            first, second, move, owner, block
        )
        frozenness_ok = plain_base or DataclassFrozenness.agree(
            indexed.dataclass_declaration.frozenness for indexed in checked_classes
        )
        if (
            not incompatible_regime
            and _construction(first) == _construction(second)
            and frozenness_ok
        ):
            return (
                Receipt(
                    OverlapReceiptKind.SAME_CONSTRUCTION,
                    "same dataclass declaration, metaclass and class keywords",
                    (_location(first), _location(second)),
                ),
            )
        differences: list[str] = []
        if incompatible_regime:
            differences.append(
                f"base-class regime ({self._incompatible_base_regime_detail(checked_classes)})"
            )
        if (
            first.dataclass_declaration.runtime_declaration
            != second.dataclass_declaration.runtime_declaration
        ) and not plain_base:
            differences.append(
                f"dataclass declaration (`{first.qualname}` has "
                f"{first.dataclass_declaration.declared_by}, `{second.qualname}` has "
                f"{second.dataclass_declaration.declared_by})"
            )
        if not frozenness_ok:
            differences.append(
                "dataclass frozenness ("
                + ", ".join(
                    f"`{indexed.qualname}` is {indexed.dataclass_declaration.frozenness}"
                    for indexed in checked_classes
                )
                + ")"
            )
        if first.metaclass_names != second.metaclass_names:
            differences.append(
                f"metaclass ({first.metaclass_names!r} vs {second.metaclass_names!r})"
            )
        if first.class_keyword_names != second.class_keyword_names:
            differences.append(
                f"class keywords ({first.class_keyword_names!r} vs "
                f"{second.class_keyword_names!r})"
            )
        if (
            first.class_decorators_are_promotion_safe
            != second.class_decorators_are_promotion_safe
        ):
            unproved = ", ".join(
                f"`{indexed.qualname}`"
                for indexed in (first, second)
                if not indexed.class_decorators_are_promotion_safe
            )
            differences.append(
                f"decorator safety ({unproved} carries an unproved custom class decorator; "
                "only `@dataclass` and `@final` are statically proved promotion-safe)"
            )
        if not differences and plain_base:
            return (
                Receipt(
                    OverlapReceiptKind.SAME_CONSTRUCTION,
                    "dataclass declarations differ, but the block declares no field and its "
                    "owner generates no construction: each composer keeps its own",
                    (_location(first), _location(second)),
                ),
            )
        if not differences:
            differences.append("class creation")
        if (
            all(d.startswith(("class keywords", "metaclass")) for d in differences)
            and (
                move is ExtractMixin
                or (
                    move is ComposeExisting
                    and (
                        (
                            owner is not None
                            and not owner.metaclass_names
                            and not owner.class_keyword_names
                        )
                        if any(d.startswith("metaclass") for d in differences)
                        else not (first.class_keyword_names and second.class_keyword_names)
                    )
                )
            )
        ):
            return (
                Receipt(
                    OverlapReceiptKind.SAME_CONSTRUCTION,
                    "class creation keywords or metaclass differ, but the gained base "
                    "has none: each composer keeps its own, and what its creation "
                    "reads is proved at the move",
                    (_location(first), _location(second)),
                ),
            )
        detail = ", ".join(differences)
        return (
            Receipt(
                OverlapReceiptKind.DIFFERENT_CONSTRUCTION,
                f"`{first.qualname}` and `{second.qualname}` differ in {detail}",
                (_location(first), _location(second)),
            ),
        )

    def _plain_base(
        self,
        first: CompactIndexedClass,
        second: CompactIndexedClass,
        move: type[ClassOverlapMove] | None,
        owner: CompactIndexedClass | None,
        block: Sequence[str],
    ) -> bool:
        """The base each composer gains is a plain class taking no field from the
        block: a new mixin of a fieldless block, or an existing owner no dataclass
        decorator declares."""

        if move is ExtractMixin:
            return self.takes_no_field(None, block, first, second)
        return move is ComposeExisting and owner is not None and self.takes_no_field(
            owner, block, first, second
        )

    def takes_no_field(
        self, base: CompactIndexedClass | None, block: Sequence[str], *composers: CompactIndexedClass
    ) -> bool:
        """Composing `base` (a new mixin when `None`) over `block` changes no
        composer's construction because of a dataclass declaration: no dataclass
        decorator declares the base, and no class declares a field in the block.
        A dataclass collects fields only from dataclass bases, so each composer
        keeps its own fields, frozenness and generated methods."""

        holders = (*composers, *(() if base is None else (base,)))
        return (
            bool(block)
            and (base is None or not base.dataclass_declaration.generates_construction)
            and not any(self.block_fields(indexed.symbol, block) for indexed in holders)
        )

    def construction_kept(
        self, base: CompactIndexedClass, composer: CompactIndexedClass, block: Sequence[str]
    ) -> bool:
        """Composing `base` builds `composer` as before: both are created alike, or
        a plain base with no metaclass/class keywords leaves the composer's creation
        and (when fieldless) dataclass construction alone."""

        if self._has_incompatible_base_regime((base, composer)):
            return False
        if _construction(base) == _construction(composer):
            return True
        plain_type = not base.metaclass_names and not base.class_keyword_names
        same_decorators = (
            base.class_decorators_are_promotion_safe
            == composer.class_decorators_are_promotion_safe
        )
        same_meta_and_kw = (
            base.metaclass_names == composer.metaclass_names
            and base.class_keyword_names == composer.class_keyword_names
        )
        same_dataclass = (
            base.dataclass_declaration.runtime_declaration
            == composer.dataclass_declaration.runtime_declaration
            and DataclassFrozenness.agree(
                (
                    base.dataclass_declaration.frozenness,
                    composer.dataclass_declaration.frozenness,
                )
            )
        )
        return (
            same_decorators
            and (same_meta_and_kw or plain_type)
            and (same_dataclass or self.takes_no_field(base, block, composer))
        )

    def _has_external_ancestor(self, symbol: str) -> bool:
        """Whether `symbol` or any scanned ancestor inherits a non-native class outside the scan."""

        for sym in (symbol, *self.class_index.ancestor_symbols(symbol)):
            indexed = self.class_index.class_for(sym)
            if indexed is None:
                continue
            for ref in indexed.base_references:
                qname = ".".join(ref.resolved_parts)
                if (
                    qname not in self.bodies.classes_by_symbol
                    and NativeMroBase.for_qualified_name(qname) is None
                    and namespace_read_native(qname) is None
                ):
                    return True
        return False

    def _append_external_supplied_member_receipt(
        self,
        owner: CompactIndexedClass,
        receiver: CompactIndexedClass,
        receipts: list[Receipt],
    ) -> None:
        """Append an `UNWANTED_SUPPLY` receipt when an installed ancestor of
        `owner` outside `receiver`'s MRO would hand members to `receiver`
        (newly gained or shadowing `receiver`'s inherited declaration from a
        different external base)."""

        if not self._has_external_ancestor(owner.symbol):
            return
        try:
            owner_mro = self.linearized(owner.symbol)
            recv_mro = self.linearized(receiver.symbol)
        except NeedsInput:
            return
        recv_mro_set = frozenset(recv_mro)
        gained_external = tuple(
            sym
            for sym in owner_mro[1:]
            if sym not in recv_mro_set
            and sym not in self.bodies.classes_by_symbol
            and NativeMroBase.for_qualified_name(sym) is None
            and namespace_read_native(sym) is None
        )
        if not gained_external:
            return
        recv_own = frozenset(self.bodies.declarations_of(receiver.symbol))
        owner_own = frozenset(self.bodies.declarations_of(owner.symbol))
        supplied: dict[str, str] = {}
        for sym in gained_external:
            ext = self.ancestor(sym)
            if ext is None:
                continue
            for decl in ext.body_declarations:
                if decl.name == "__slots__" or decl.name in supplied:
                    continue
                if decl.name not in recv_own or decl.name in owner_own:
                    supplied[decl.name] = ext.qualname
        if not supplied:
            return
        names = sorted(supplied)
        receipts.append(
            Receipt(
                OverlapReceiptKind.UNWANTED_SUPPLY,
                f"`{receiver.qualname}` would gain "
                + ", ".join(f"`{supplied[name]}.{name}`" for name in names[:6])
                + (f" and {len(names) - 6} more" if len(names) > 6 else "")
                + f" through `{owner.qualname}`, which it neither declares "
                "nor inherits: the block needs a mixin of its own",
                (_location(owner),),
                count=len(names),
            )
        )

    def _supplied_member_receipts(
        self,
        move: type[ClassOverlapMove],
        owner: CompactIndexedClass,
        restating: Sequence[CompactIndexedClass],
        shared_names: frozenset[str] = frozenset(),
    ) -> tuple[Receipt, ...]:
        """Members a class would come to have from the owner and its ancestors
        without declaring or inheriting them now, or that an ancestor of the
        owner outside the receiver's ancestry declares differently: supply
        nobody required, which no later addition cancels (a dataclass field
        among them also changes how the class is built)."""

        receivers = move.receiving_classes(restating)
        if not receivers:
            return ()
        owned = self.declared_through_ancestry(owner.symbol)
        owned_resolved = self.resolved_declarations(owner.symbol)
        super_shared_names = frozenset(
            declaration.name
            for declaration in owner.body_declarations
            if declaration.name in shared_names
            and any(target == "builtins.super" for _, target in declaration.bindings)
        )
        receipts: list[Receipt] = []
        for receiver in receivers:
            had = self.declared_through_ancestry(receiver.symbol)
            gained = sorted(name for name in owned if name not in had)
            if gained:
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.UNWANTED_SUPPLY,
                        f"`{receiver.qualname}` would gain "
                        + ", ".join(
                            f"`{owned[name].owner.qualname}.{name}`" for name in gained[:6]
                        )
                        + (f" and {len(gained) - 6} more" if len(gained) > 6 else "")
                        + f" through `{owner.qualname}`, which it neither declares "
                        "nor inherits: the block needs a mixin of its own",
                        tuple(_location(owned[name].owner, None, name) for name in gained[:4]),
                        count=len(gained),
                    )
                )
            had_resolved = self.resolved_declarations(receiver.symbol)
            receiver_ancestors = frozenset(
                (receiver.symbol, *self.class_index.ancestor_symbols(receiver.symbol))
            )
            conflicting = sorted(
                name
                for name, owner_entry in owned_resolved.items()
                if name in had
                and (owner_entry.owner.symbol != owner.symbol or name not in shared_names)
                and owner_entry.owner.symbol not in receiver_ancestors
                and (recv_entry := had_resolved.get(name) or had.get(name)) is not None
                and not owner_entry.declaration.same_declaration_as(recv_entry.declaration)
            )
            if conflicting:
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.UNWANTED_SUPPLY,
                        f"`{receiver.qualname}` would gain conflicting "
                        + ", ".join(
                            f"`{owned_resolved[name].owner.qualname}.{name}`"
                            for name in conflicting[:6]
                        )
                        + (f" and {len(conflicting) - 6} more" if len(conflicting) > 6 else "")
                        + f" through `{owner.qualname}`: the block needs a mixin of its own",
                        tuple(
                            _location(owned_resolved[name].owner, None, name)
                            for name in conflicting[:4]
                        ),
                        count=len(conflicting),
                    )
                )
            super_ancestors: list[tuple[CompactIndexedClass, str]] = []
            if super_shared_names:
                for anc_sym in self.class_index.ancestor_symbols(owner.symbol):
                    if anc_sym in receiver_ancestors:
                        continue
                    anc_class = self.class_index.class_for(anc_sym)
                    if anc_class is None:
                        continue
                    anc_decls = self.bodies.declarations_of(anc_sym)
                    for name in sorted(super_shared_names):
                        if name in anc_decls:
                            super_ancestors.append((anc_class, name))
            if super_ancestors:
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.UNWANTED_SUPPLY,
                        f"`{receiver.qualname}` would gain cooperative `super()` ancestor "
                        + ", ".join(
                            f"`{anc.qualname}.{name}`" for anc, name in super_ancestors[:6]
                        )
                        + (
                            f" and {len(super_ancestors) - 6} more"
                            if len(super_ancestors) > 6
                            else ""
                        )
                        + f" through `{owner.qualname}`: the block needs a mixin of its own",
                        tuple(
                            _location(anc, None, name) for anc, name in super_ancestors[:4]
                        ),
                        count=len(super_ancestors),
                    )
                )
            if not gained and not conflicting and not super_ancestors:
                self._append_external_supplied_member_receipt(owner, receiver, receipts)
        return tuple(receipts)

    def _compose_existing_field_order_receipts(
        self,
        owner: CompactIndexedClass,
        restating: Sequence[CompactIndexedClass],
    ) -> tuple[Receipt, ...]:
        """Composing a non-keyword-only dataclass owner puts its fields ahead of
        a composer's own: if that reorders a dataclass composer's fields,
        `ComposeExisting` cannot run without changing the owner's API, so it is
        refused here and the repair ladder offers `ExtractMixin` instead."""

        owner_fields_list: list[str] = []
        has_positional = False
        for indexed in reversed(self.class_index.mro_authority.lookup_prefix(owner.symbol)):
            own_names = indexed.own_dataclass_field_names
            if own_names is None:
                return ()
            owner_fields_list.extend(own_names)
            if indexed.dataclass_declaration.has_positional_init_field():
                has_positional = True
        owner_fields = tuple(dict.fromkeys(owner_fields_list))
        if not owner_fields or not has_positional:
            return ()
        receipts: list[Receipt] = []
        for receiver in restating:
            inherited: set[str] = set()
            unknown_ancestor = False
            for anc_sym in self.class_index.ancestor_symbols(receiver.symbol):
                anc = self.class_index.class_for(anc_sym)
                if anc is None:
                    continue
                anc_names = anc.own_dataclass_field_names
                if anc_names is None:
                    unknown_ancestor = True
                    break
                inherited.update(anc_names)
            if unknown_ancestor:
                continue
            reordered = receiver.dataclass_declaration.reordered_own_fields(
                owner_fields,
                frozenset(inherited),
            )
            if reordered is not None:
                before, after = reordered
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.COMPOSED_FIELD_ORDER_CHANGED,
                        f"composing `{owner.qualname}` reorders the fields of "
                        f"`{receiver.qualname}`: {before} becomes {after}, and "
                        f"`{owner.qualname}` is not keyword-only",
                        (_location(owner), _location(receiver)),
                    )
                )
        return tuple(receipts)

    def _identity_receipts(
        self,
        owner: CompactIndexedClass,
        restating: CompactIndexedClass,
        move: type[ClassOverlapMove],
    ) -> tuple[Receipt, ...]:
        """Uses that tell apart, by type, a class whose identity the move changes."""

        guarded = move.guarded_classes(owner, restating, self.class_index)
        receipts: list[Receipt] = []
        for indexed_class in guarded:
            answers = move.changed_answers(indexed_class, restating, self.class_index)
            identity_uses = tuple(
                use
                for use in self.uses.uses_of(indexed_class)
                if use.role.distinguishes_identity and answers.changes(use.tested_subclass)
            )
            if identity_uses:
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.IDENTITY_USED,
                        f"`{indexed_class.qualname}` is told apart by type in "
                        f"{len(identity_uses)} place(s) "
                        f"({', '.join(sorted({use.role.value for use in identity_uses}))})",
                        tuple(use.location for use in identity_uses[:4]),
                    )
                )
            if reasons := indexed_class.declared_identity_reasons:
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.IDENTITY_DECLARED,
                        f"`{indexed_class.qualname}`: {'; '.join(reasons)}",
                        (_location(indexed_class),),
                    )
                )
            for name, line, tag in _literal_tags(
                indexed_class, self.import_aliases_by_module[indexed_class.module_name]
            ):
                receipts.append(
                    Receipt(
                        OverlapReceiptKind.IDENTITY_DECLARED,
                        f"`{indexed_class.qualname}.{name}` is the literal tag "
                        f"{tag!r}, a wire identity of this class",
                        (_location(indexed_class, line, name),),
                    )
                )
        if move is ComposeExisting:
            common_ancestors = (
                set(self.class_index.ancestor_symbols(owner.symbol))
                & set(self.class_index.ancestor_symbols(restating.symbol))
            )
            for ancestor_symbol in sorted(common_ancestors):
                ancestor = self.class_index.class_for(ancestor_symbol)
                if ancestor is None:
                    continue
                family_type_tests = tuple(
                    use
                    for use in self.uses.uses_of(ancestor)
                    if use.role is ClassReferenceRole.TYPE_TEST
                )
                if family_type_tests:
                    receipts.append(
                        Receipt(
                            OverlapReceiptKind.IDENTITY_USED,
                            f"`{owner.qualname}` and `{restating.qualname}` are sibling "
                            f"subclasses of type-tested family `{ancestor.qualname}`; "
                            "composing them merges their nominal roles",
                            tuple(use.location for use in family_type_tests[:4]),
                        )
                    )
                    break
        return tuple(receipts)


def class_overlap_candidates(
    projections: Iterable[CompactModuleClassProjection],
    class_index: CompactClassFamilyIndex,
) -> tuple[ClassOverlapCandidate, ...]:
    return ClassOverlapVerdicts(tuple(projections), class_index).candidates


__all__ = (
    "ClassOverlapCandidate",
    "ClassOverlapMove",
    "ComposeExisting",
    "DeleteAndRedirect",
    "ExtractMixin",
    "PromoteToSharedBase",
    "ClassOverlapShape",
    "ClassOverlapVerdicts",
    "ClassUseIndex",
    "Receipt",
    "OverlapReceiptKind",
    "class_overlap_candidates",
)
