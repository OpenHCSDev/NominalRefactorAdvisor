"""Name a subset of bases several classes list as one composite class.

`class A(X, Y, Z, P)` and `class B(X, Y, Z)` both spell the bundle `X, Y, Z`.
`ComposeBasesOperation` declares `class Composite(X, Y, Z)` once, moves it to the
named module when that is another one, and puts `Composite` in each class's base
list in the bundle's place, as three proved steps on the source each previous
step leaves (`in_order_edits`).

The composite declares nothing, so a class looks every name up exactly as before
when its C3 order without `Composite` is its old order. Each class takes the
first slot in its base list that keeps that order for it and every descendant;
when no slot does, the refusal names, for each slot C3 allows, the member whose
owner would change, or the order that would. Creating the composite runs its
bases' creation code once more, so a bundle whose ancestry declares
`__init_subclass__` or a metaclass other than `ABCMeta` refuses; a class whose
creation code reads its own bases refuses (`ClassCreationProof.dropping`,
`BasesReaders`), as dropping a restated base does.
"""

from __future__ import annotations

import ast
from abc import ABCMeta
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Self

from nominal_refactor_advisor.class_symbols import _referenced_bases
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.adopt_mixin import MemberResolver
from nominal_refactor_advisor.refactors.class_attribute_reads import BasesReaders
from nominal_refactor_advisor.refactors.class_creation import ClassCreationProof
from nominal_refactor_advisor.refactors.module_move import (
    RelocateSymbolsToModuleOperation,
    RelocateSymbolsToNewModuleOperation,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    MixinCreation,
    OverlapClass,
    RelocationStep,
    in_order_edits,
    in_order_states,
    obsolete_import_edits,
    owner_import,
    relocation_to,
    require_declared_before,
    require_static_c3,
)
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind

_ABC_META = f"{ABCMeta.__module__}.{ABCMeta.__name__}"


@dataclass(frozen=True)
class ListedBases:
    """One class's written bases, each with the symbol it resolves to."""

    owner: OverlapClass
    nodes: tuple[ast.expr, ...]
    symbols: tuple[str, ...]
    implicit: tuple[str, ...]
    """Bases creation adds after the written ones."""

    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, owner: OverlapClass) -> Self:
        node = owner.node
        if len(tuple(_referenced_bases(node))) != len(node.bases):
            raise NeedsInput(f"`{owner.qualname}` has a computed base", NeededInput.SOURCE_CHANGE)
        listed = snapshot.class_overlap_verdicts.bases(owner.symbol)
        written = len(node.bases)
        return cls(owner, tuple(node.bases), listed[:written], listed[written:])

    def bundle_order(self, bundle: frozenset[str]) -> tuple[str, ...]:
        missing = sorted(bundle - frozenset(self.symbols))
        if missing:
            raise NeedsInput(
                f"`{self.owner.qualname}` does not list {missing} as direct bases",
                NeededInput.SOURCE_CHANGE,
            )
        return tuple(symbol for symbol in self.symbols if symbol in bundle)

    def kept(self, bundle: frozenset[str]) -> tuple[int, ...]:
        return tuple(index for index, symbol in enumerate(self.symbols) if symbol not in bundle)

    def slots(self, bundle: frozenset[str]) -> tuple[int, ...]:
        """Where the composite can stand among the kept bases: where the bundle's
        first base stood first, then every other slot."""

        kept = self.kept(bundle)
        first = sum(1 for index in kept if index < self.symbols.index(self.bundle_order(bundle)[0]))
        return (first, *(slot for slot in range(len(kept) + 1) if slot != first))


@dataclass(frozen=True)
class BaseBundle:
    """Bases every source class lists, in the one order they all list them."""

    sources: tuple[OverlapClass, ...]
    order: tuple[str, ...]

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        sources: tuple[SourceRewriteTarget, ...],
        bases: tuple[str, ...],
    ) -> Self:
        classes = tuple(OverlapClass.require(snapshot, source) for source in sources)
        if len({each.symbol for each in classes}) < 2 or len(set(bases)) < 2:
            raise NeedsInput(
                "compose-bases needs at least two --from classes and two --bases",
                NeededInput.OPERATION,
            )
        bundle = frozenset(bases)
        orders = tuple(ListedBases.of(snapshot, each).bundle_order(bundle) for each in classes)
        for each, order in zip(classes, orders):
            if order != orders[0]:
                raise NeedsInput(
                    f"`{each.qualname}` lists {list(order)} but `{classes[0].qualname}` lists "
                    f"{list(orders[0])}: no one composite order keeps both classes' MROs",
                    NeededInput.SOURCE_CHANGE,
                )
        return cls(classes, orders[0])

    def require_inert_creation(self, snapshot: CodemodSourceSnapshot) -> None:
        """Creating the composite runs no creation code but `type`'s and `ABCMeta`'s."""

        verdicts = snapshot.class_overlap_verdicts
        lineage = frozenset(symbol for base in self.order for symbol in verdicts.linearized(base))
        resolver = MemberResolver(snapshot)
        hooked = sorted(
            symbol
            for symbol in lineage
            if "__init_subclass__" in resolver.own_members(symbol)
        )
        if hooked:
            raise NeedsInput(
                f"`{hooked[0]}.__init_subclass__` would run for the composite too",
                NeededInput.PROOF,
            )
        anchor = self.sources[0]
        ancestry = tuple(
            indexed
            for indexed in require_static_c3(snapshot, anchor.facts)
            if indexed.symbol in lineage
        )
        metaclasses = sorted(
            frozenset(ClassCreationProof.constructing(snapshot, anchor.facts, ancestry).metaclasses())
            - {_ABC_META}
        )
        if metaclasses:
            raise NeedsInput(
                f"metaclass `{metaclasses[0]}` would create the composite too",
                NeededInput.PROOF,
            )

    @property
    def anchor(self) -> OverlapClass:
        """The earliest source in the first source's module: the composite is
        declared right above it, where every bundle base is bound as it spells it."""

        return min(
            (each for each in self.sources if each.file_path == self.sources[0].file_path),
            key=lambda each: min(
                (decorator.lineno for decorator in each.node.decorator_list),
                default=each.node.lineno,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DeclareCompositeOperation(RepositorySourceReprovedOperation):
    """`class Composite(X, Y, Z)` declared above `target`, spelling each base as
    `target`'s header does; nothing uses it yet, so nothing changes."""

    bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    composite_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        anchor = OverlapClass.require(snapshot, self.target)
        source = snapshot.sources_by_file_path[anchor.file_path]
        bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            snapshot.parsed_module_for_source_path(anchor.file_path).module.body
        )
        MixinCreation.require_pickable(self.composite_name, self.docstring, bound, anchor.file_path)
        listed = ListedBases.of(snapshot, anchor)
        spelled = tuple(
            ClassHeaderSpanSourceAuthority.item_source_in(
                source, listed.nodes[listed.symbols.index(symbol)]
            )
            for symbol in self.bases
        )
        first_line = min(
            (decorator.lineno for decorator in anchor.node.decorator_list),
            default=anchor.node.lineno,
        )
        line = source.splitlines(keepends=True)[first_line - 1]
        indentation = line[: len(line) - len(line.lstrip())]
        return (
            SourceInsertion(
                file_path=anchor.file_path,
                insertion_line=first_line,
                inserted_lines=(
                    f"{indentation}class {self.composite_name}({', '.join(spelled)}):\n",
                    f'{indentation}    """{self.docstring}"""\n',
                    "\n\n",
                ),
                rationale=self.rationale_text(
                    f"Declare `{self.composite_name}` composing {', '.join(spelled)}."
                ),
            ),
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return (
            AstTargetAuthorityClaim.from_target(
                OverlapClass.require(context.execution_snapshot(), self.target),
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True)
class CompositeSlot:
    """Where `composite` stands in one class's bases in the bundle's place, proved
    to leave the class's and each descendant's C3 order as it was."""

    listed: ListedBases
    bundle: frozenset[str]
    composite: str
    items: tuple[str, ...]
    """The class's new written bases, as its header spells them."""

    @classmethod
    def proved(
        cls, snapshot: CodemodSourceSnapshot, owner: OverlapClass, bundle: frozenset[str], composite: OverlapClass
    ) -> Self:
        listed = ListedBases.of(snapshot, owner)
        listed.bundle_order(bundle)
        verdicts = snapshot.class_overlap_verdicts
        family = (owner.symbol, *sorted(snapshot.required_class_family_index.descendant_symbols(owner.symbol)))
        kept = listed.kept(bundle)
        refusals: list[str] = []
        for slot in listed.slots(bundle):
            symbols = tuple(listed.symbols[index] for index in kept)
            rebased = (*symbols[:slot], composite.symbol, *symbols[slot:], *listed.implicit)
            overrides = {owner.symbol: rebased}
            try:
                changed = tuple(
                    (symbol, before, after)
                    for symbol in family
                    for before, after in (
                        (
                            verdicts.linearized(symbol),
                            tuple(
                                each
                                for each in verdicts.linearized_with(symbol, overrides)
                                if each != composite.symbol
                            ),
                        ),
                    )
                    if before != after
                )
            except NeedsInput as refused:
                refusals.append(f"slot {slot}: {refused}")
                continue
            if not changed:
                owner_source = snapshot.sources_by_file_path[owner.file_path]
                spelled = tuple(
                    ClassHeaderSpanSourceAuthority.item_source_in(owner_source, listed.nodes[index])
                    for index in kept
                )
                return cls(listed, bundle, composite.symbol, (*spelled[:slot], composite.name, *spelled[slot:]))
            refusals.append(f"slot {slot}: " + cls.moved_owner(snapshot, changed))
        raise NeedsInput(
            f"No slot for `{composite.name}` in `{owner.qualname}`'s bases keeps its MRO lookups: "
            + "; ".join(refusals),
            NeededInput.PROOF,
        )

    @staticmethod
    def moved_owner(
        snapshot: CodemodSourceSnapshot, changed: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]
    ) -> str:
        """The first member whose owner the new order changes, else the order change."""

        resolver = MemberResolver(snapshot)
        for symbol, before, after in changed:
            own = resolver.own_members(symbol)
            for member in sorted(resolver.offered_members(before)):
                old, new = resolver.answer(member, before, own), resolver.answer(member, after, own)
                if old != new:
                    return f"`{symbol}.{member}` would be answered by `{new}` instead of `{old}`"
        symbol, before, after = changed[0]
        return f"`{symbol}`'s MRO {list(before)} would become {list(after)}"

    def require_creation_unchanged(self, snapshot: CodemodSourceSnapshot) -> None:
        """The class's creation code reads no base the composite now supplies."""

        facts = self.listed.owner.facts
        dropped = tuple(symbol for symbol in self.listed.symbols if symbol in self.bundle)
        creation = ClassCreationProof.dropping(
            snapshot, facts, require_static_c3(snapshot, facts), dropped
        )
        creation.require_unchanged()
        BasesReaders(snapshot).require_unread(facts, dropped, creation.installed_packages())


@dataclass(frozen=True, kw_only=True)
class RebaseOntoCompositeOperation(RepositorySourceReprovedOperation):
    """`target` lists `composite` in place of the bundle `bases`, at its proved slot."""

    composite: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        owner = OverlapClass.require(snapshot, self.target)
        composite = OverlapClass.require(snapshot, self.composite)
        require_declared_before(composite, owner)
        slot = CompositeSlot.proved(snapshot, owner, frozenset(self.bases), composite)
        slot.require_creation_unchanged(snapshot)
        rationale = self.rationale_text(
            f"`{owner.qualname}` composes `{composite.name}` in place of its bases "
            + ", ".join(f"`{base.rpartition('.')[2]}`" for base in self.bases)
            + "."
        )
        replaced = tuple(
            node for node, symbol in zip(slot.listed.nodes, slot.listed.symbols) if symbol in slot.bundle
        )
        header = ClassHeaderSpanSourceAuthority.require_rewritable(
            owner.node, snapshot.sources_by_file_path[owner.file_path], owner.qualname
        )
        header_edits = header.source_edits(
            header.with_base_items(slot.items), file_path=owner.file_path, rationale=rationale
        )
        import_edits = (
            ()
            if composite.file_path == owner.file_path
            else owner_import(snapshot, composite, owner, rationale).edits()
        )
        return (
            *import_edits,
            *header_edits,
            *obsolete_import_edits(snapshot, owner.file_path, replaced, rationale),
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return (
            AstTargetAuthorityClaim.from_target(
                OverlapClass.require(context.execution_snapshot(), self.target),
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


class _CompositePlacement(ABC):
    """Where a newly declared composite class lives before sources rebase onto it."""

    @property
    @abstractmethod
    def destination_path(self) -> str:
        """File path where the composite class resides for rebasing."""

    @property
    @abstractmethod
    def relocation(
        self,
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation | None:
        """The relocation operation when the composite moves to another module."""

    @abstractmethod
    def steps(
        self,
        declaration: DeclareCompositeOperation,
        rebases: tuple[RebaseOntoCompositeOperation, ...],
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        """Ordered codemod steps to declare, optionally relocate, and rebase."""


@dataclass(frozen=True)
class _InPlaceComposite(_CompositePlacement):
    """Composite declared directly in `home_module` without moving."""

    file_path: str

    @property
    def destination_path(self) -> str:
        return self.file_path

    @property
    def relocation(self) -> None:
        return None

    def steps(
        self,
        declaration: DeclareCompositeOperation,
        rebases: tuple[RebaseOntoCompositeOperation, ...],
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        return (declaration, *rebases)


@dataclass(frozen=True)
class _RelocatedComposite(_CompositePlacement):
    """Composite declared beside the anchor and moved into `home_module`."""

    move: RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation

    @property
    def destination_path(self) -> str:
        return self.move.destination_path

    @property
    def relocation(
        self,
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation:
        return self.move

    def steps(
        self,
        declaration: DeclareCompositeOperation,
        rebases: tuple[RebaseOntoCompositeOperation, ...],
    ) -> tuple[RepositorySourceReprovedOperation, ...]:
        return (declaration, self.move, *rebases)


@dataclass(frozen=True, kw_only=True)
class ComposeBasesOperation(RelocationStep, RepositorySourceReprovedOperation):
    """Declare `class Composite(*bases)` and make every class in `sources` list it in
    place of those bases; `target` is the first source class."""

    sources: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    composite_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    home_module: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    """The module the composite is declared in: the first source's own, or
    another one, existing or new, it moves to once declared."""

    def bundle(self, snapshot: CodemodSourceSnapshot) -> BaseBundle:
        return snapshot.retained_operation_derivation(
            (self, ComposeBasesOperation.bundle),
            lambda: BaseBundle.require(snapshot, self.sources, self.bases),
        )

    def declaration(self, snapshot: CodemodSourceSnapshot) -> DeclareCompositeOperation:
        anchor = self.bundle(snapshot).anchor
        return DeclareCompositeOperation(
            target=SourceRewriteTarget.for_symbol(anchor.file_path, anchor.qualname),
            bases=self.bundle(snapshot).order,
            composite_name=self.composite_name,
            docstring=self.docstring,
        )

    def placement(self, snapshot: CodemodSourceSnapshot) -> _CompositePlacement:
        """Where the declared composite lives: beside the anchor or relocated
        to `home_module`."""

        anchor = self.bundle(snapshot).anchor
        if self.home_module == snapshot.parsed_module_for_source_path(anchor.file_path).module_name:
            return _InPlaceComposite(anchor.file_path)
        declared = SourceRewriteTarget.for_symbol(anchor.file_path, self.composite_name)
        return _RelocatedComposite(
            relocation_to(snapshot, declared, self.home_module, (self.composite_name,))
        )

    def relocation(
        self, snapshot: CodemodSourceSnapshot
    ) -> RelocateSymbolsToModuleOperation | RelocateSymbolsToNewModuleOperation | None:
        return self.placement(snapshot).relocation

    def relocation_state(self, snapshot: CodemodSourceSnapshot) -> CodemodSourceSnapshot:
        return in_order_states(snapshot, (self.declaration(snapshot),), f"compose-{self.composite_name}")[-1]

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        bundle = self.bundle(snapshot)
        bundle.require_inert_creation(snapshot)
        placement = self.placement(snapshot)
        composite = SourceRewriteTarget.for_symbol(
            placement.destination_path,
            self.composite_name,
        )
        rebases = tuple(
            RebaseOntoCompositeOperation(
                target=SourceRewriteTarget.for_symbol(source.file_path, source.qualname),
                composite=composite,
                bases=bundle.order,
            )
            for source in bundle.sources
        )
        return in_order_edits(
            snapshot,
            placement.steps(self.declaration(snapshot), rebases),
            f"compose-{self.composite_name}",
            self.rationale_text(
                f"Name the bases {', '.join(base.rpartition('.')[2] for base in bundle.order)} "
                f"once as `{self.composite_name}`."
            ),
        )

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return tuple(
            AstTargetAuthorityClaim.from_target(source, authority_kind=SemanticAuthorityKind.CLASS_FAMILY)
            for source in self.bundle(context.execution_snapshot()).sources
        )
