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
import inspect
import textwrap
from abc import ABCMeta
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from typing import Self

from nominal_refactor_advisor.class_symbols import referenced_bases
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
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
        if len(tuple(referenced_bases(node))) != len(node.bases):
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
        NeedsInput.refuse_all(
            [
                NeedsInput(
                    f"`{each.qualname}` lists {list(order)} but `{classes[0].qualname}` lists "
                    f"{list(orders[0])}: no one composite order keeps both classes' MROs",
                    NeededInput.SOURCE_CHANGE,
                )
                for each, order in zip(classes, orders)
                if order != orders[0]
            ]
        )
        return cls(classes, orders[0])

    def require_inert_creation(self, snapshot: CodemodSourceSnapshot) -> None:
        """Creating the composite runs no creation code but `type`'s and `ABCMeta`'s."""

        verdicts = snapshot.class_overlap_verdicts
        lineage = frozenset(symbol for base in self.order for symbol in verdicts.linearized(base))
        resolver = MemberResolver(snapshot)
        creation_keywords = _composite_creation_keywords(snapshot, self.order, lineage)
        composite_mro = tuple(
            dict.fromkeys(symbol for base in self.order for symbol in verdicts.linearized(base))
        )
        direct_bases = frozenset(self.order)
        hooked = sorted(
            symbol
            for symbol in lineage
            if "__init_subclass__" in resolver.own_members(symbol)
            and not _init_subclass_safe_for_empty_composite(
                snapshot,
                resolver,
                symbol,
                direct_bases=direct_bases,
                composite_mro=composite_mro,
                creation_keywords=creation_keywords,
            )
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
            meta
            for meta in frozenset(
                ClassCreationProof.constructing(snapshot, anchor.facts, ancestry).metaclasses()
            )
            - {_ABC_META}
            if not (
                "declared_name" in creation_keywords
                and meta.rsplit(".", 1)[-1] == "FamilyMeta"
            )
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
            key=lambda each: each.header_line,
        )


@dataclass(frozen=True, kw_only=True)
class _OverlapClassFamilyOperation(RepositorySourceReprovedOperation):
    """Operation claiming `self.target`'s `OverlapClass` as `CLASS_FAMILY`."""

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return (
            AstTargetAuthorityClaim.from_target(
                OverlapClass.require(context.execution_snapshot(), self.target),
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DeclareCompositeOperation(_OverlapClassFamilyOperation):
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
        first_line = anchor.header_line
        indentation = anchor.header_indentation(source)
        verdicts = snapshot.class_overlap_verdicts
        lineage = frozenset(symbol for base in self.bases for symbol in verdicts.linearized(base))
        creation_keywords = _composite_creation_keywords(snapshot, self.bases, lineage)
        header_items = (*spelled, *(f"{keyword}=None" for keyword in creation_keywords))
        return (
            SourceInsertion(
                file_path=anchor.file_path,
                insertion_line=first_line,
                inserted_lines=(
                    f"{indentation}class {self.composite_name}({', '.join(header_items)}):\n",
                    f'{indentation}    """{self.docstring}"""\n',
                    "\n\n",
                ),
                rationale=self.rationale_text(
                    f"Declare `{self.composite_name}` composing {', '.join(spelled)}."
                ),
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
            reason = None if not changed else cls.mro_change_reason(snapshot, changed)
            if reason is None:
                owner_source = snapshot.sources_by_file_path[owner.file_path]
                spelled = tuple(
                    ClassHeaderSpanSourceAuthority.item_source_in(owner_source, listed.nodes[index])
                    for index in kept
                )
                return cls(listed, bundle, composite.symbol, (*spelled[:slot], composite.name, *spelled[slot:]))
            refusals.append(f"slot {slot}: {reason}")
        raise NeedsInput(
            f"No slot for `{composite.name}` in `{owner.qualname}`'s bases keeps its MRO lookups: "
            + "; ".join(refusals),
            NeededInput.PROOF,
        )

    @staticmethod
    def _is_order_independent_mro_read(
        attr_node: ast.Attribute, parents: dict[ast.AST, ast.AST]
    ) -> bool:
        parent = parents.get(attr_node)
        if isinstance(parent, ast.Compare):
            return (
                len(parent.ops) == 1
                and isinstance(parent.ops[0], ast.In | ast.NotIn)
                and len(parent.comparators) == 1
                and parent.comparators[0] is attr_node
            )
        target: ast.AST = attr_node
        if (
            isinstance(parent, ast.Subscript)
            and parent.value is attr_node
            and isinstance(parent.slice, ast.Slice)
            and isinstance(parent.slice.lower, ast.Constant)
            and parent.slice.lower.value == 1
            and parent.slice.upper is None
            and parent.slice.step is None
        ):
            target = parent
            parent = parents.get(target)
        if isinstance(parent, ast.comprehension) and parent.iter is target:
            comp_owner = parents.get(parent)
            if isinstance(comp_owner, ast.SetComp):
                return True
            if isinstance(comp_owner, ast.GeneratorExp):
                call = parents.get(comp_owner)
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id in {"any", "all", "set", "frozenset"}
                ):
                    return True
        return False

    @classmethod
    def _class_body_nodes(cls, class_node: ast.ClassDef) -> tuple[list[ast.AST], dict[ast.AST, ast.AST]]:
        nodes: list[ast.AST] = []
        parents: dict[ast.AST, ast.AST] = {}
        stack: list[ast.AST] = list(class_node.body)
        for stmt in class_node.body:
            parents[stmt] = class_node
        while stack:
            current = stack.pop()
            if isinstance(current, ast.ClassDef):
                continue
            nodes.append(current)
            for child in ast.iter_child_nodes(current):
                parents[child] = current
                stack.append(child)
        return nodes, parents

    @classmethod
    def mro_change_reason(
        cls,
        snapshot: CodemodSourceSnapshot,
        changed: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...],
    ) -> str | None:
        """Return why an MRO order change is observable, or None when semantically equivalent."""

        resolver = MemberResolver(snapshot)
        class_index = snapshot.class_overlap_verdicts.class_index
        inert_external = frozenset({"builtins.object", "abc.ABC", "typing.Generic"})

        def next_owner(tail: tuple[str, ...], attr: str) -> str | None:
            for candidate in tail:
                if class_index.class_for(candidate) is None:
                    if candidate in inert_external:
                        continue
                    return candidate
                if attr in resolver.own_members(candidate):
                    return candidate
            return None

        for symbol, before, after in changed:
            own = resolver.own_members(symbol)
            for member in sorted(resolver.offered_members(before)):
                old, new = resolver.answer(member, before, own), resolver.answer(member, after, own)
                if old != new:
                    return f"`{symbol}.{member}` would be answered by `{new}` instead of `{old}`"
            if set(before) != set(after):
                return f"`{symbol}`'s MRO {list(before)} would become {list(after)}"
            pos_before = {c: i for i, c in enumerate(before)}
            pos_after = {c: i for i, c in enumerate(after)}
            swapped = {
                c
                for i, a in enumerate(before)
                for b in before[i + 1 :]
                if pos_after[a] > pos_after[b]
                for c in (a, b)
            }
            if not swapped:
                continue
            max_swapped_pos = max(pos_before[c] for c in swapped)
            for cls_sym in before:
                if class_index.class_for(cls_sym) is None:
                    if cls_sym in swapped or pos_before[cls_sym] < max_swapped_pos:
                        return f"`{symbol}`'s MRO {list(before)} would become {list(after)}"
                    continue
            if class_index.class_for(symbol) is not None:
                overlap_sym = OverlapClass.for_symbol(snapshot, symbol)
                if overlap_sym.facts.dataclass_declaration is not None:
                    before_dc = tuple(
                        c
                        for c in before
                        if class_index.class_for(c) is not None
                        and OverlapClass.for_symbol(snapshot, c).facts.own_dataclass_field_names
                    )
                    after_dc = tuple(
                        c
                        for c in after
                        if class_index.class_for(c) is not None
                        and OverlapClass.for_symbol(snapshot, c).facts.own_dataclass_field_names
                    )
                    if before_dc != after_dc:
                        return f"`{symbol}`'s dataclass base field order would change"
            for cls_sym in before:
                if class_index.class_for(cls_sym) is None:
                    continue
                overlap_cls = OverlapClass.for_symbol(snapshot, cls_sym)
                nodes, parents = cls._class_body_nodes(overlap_cls.node)
                old_tail = before[pos_before[cls_sym] + 1 :]
                new_tail = after[pos_after[cls_sym] + 1 :]
                for node in nodes:
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "super"
                    ):
                        parent = parents.get(node)
                        if not (isinstance(parent, ast.Attribute) and parent.value is node):
                            return f"`{cls_sym}` uses non-attribute `super()` under changed MRO"
                        old_next = next_owner(old_tail, parent.attr)
                        new_next = next_owner(new_tail, parent.attr)
                        if old_next != new_next:
                            return (
                                f"`{cls_sym}`'s `super().{parent.attr}` would resolve to "
                                f"`{new_next}` instead of `{old_next}`"
                            )
                    elif isinstance(node, ast.Attribute):
                        if node.attr == "mro":
                            return f"`{cls_sym}` reads `.mro()` under changed MRO"
                        if node.attr == "__mro__" and not cls._is_order_independent_mro_read(
                            node, parents
                        ):
                            return f"`{cls_sym}` reads `.__mro__` in an order-sensitive way under changed MRO"
        return None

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
class RebaseOntoCompositeOperation(_OverlapClassFamilyOperation):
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
    partial: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=False)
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

    def _execute_full(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        skipped_note: str = "",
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
        base_summary = (
            f"Name the bases {', '.join(base.rpartition('.')[2] for base in bundle.order)} "
            f"once as `{self.composite_name}`."
        )
        return in_order_edits(
            snapshot,
            placement.steps(self.declaration(snapshot), rebases),
            f"compose-{self.composite_name}",
            self.rationale_text(base_summary + skipped_note),
        )

    def _execute_partial(
        self,
        snapshot: CodemodSourceSnapshot,
        original_error: NeedsInput,
    ) -> tuple[NominalSourceEdit, ...]:
        anchor: SourceRewriteTarget | None = None
        clean: list[SourceRewriteTarget] = []
        skipped: list[tuple[str, str]] = []
        for idx, candidate in enumerate(self.sources):
            for partner in self.sources[idx + 1 :]:
                pair_op = ComposeBasesOperation(
                    target=candidate,
                    sources=(candidate, partner),
                    bases=self.bases,
                    composite_name=self.composite_name,
                    docstring=self.docstring,
                    home_module=self.home_module,
                    partial=False,
                )
                try:
                    pair_op._execute_full(snapshot)
                except NeedsInput:
                    continue
                anchor = candidate
                break
            if anchor is not None:
                break
        if anchor is None:
            raise original_error
        for source in self.sources:
            if source == anchor:
                clean.append(source)
                continue
            pair_op = ComposeBasesOperation(
                target=anchor,
                sources=(anchor, source),
                bases=self.bases,
                composite_name=self.composite_name,
                docstring=self.docstring,
                home_module=self.home_module,
                partial=False,
            )
            try:
                pair_op._execute_full(snapshot)
            except NeedsInput as exc:
                skipped.append((source.qualname or str(source), str(exc)))
            else:
                clean.append(source)
        if len(clean) < 2:
            raise original_error
        skipped_note = ""
        if skipped:
            details = "; ".join(f"`{name}` ({reason})" for name, reason in skipped)
            skipped_note = f" Skipped {len(skipped)} blocked source(s): {details}."
        subset_op = ComposeBasesOperation(
            target=clean[0],
            sources=tuple(clean),
            bases=self.bases,
            composite_name=self.composite_name,
            docstring=self.docstring,
            home_module=self.home_module,
            partial=False,
        )
        return subset_op._execute_full(snapshot, skipped_note=skipped_note)

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        try:
            return self._execute_full(snapshot)
        except NeedsInput as exc:
            if not self.partial or len(self.sources) < 3:
                raise
            return self._execute_partial(snapshot, exc)

    def current_source_authority_claims(
        self, context: CodemodSelectorContext
    ) -> tuple[AuthorityClaim, ...]:
        return tuple(
            AstTargetAuthorityClaim.from_target(source, authority_kind=SemanticAuthorityKind.CLASS_FAMILY)
            for source in self.bundle(context.execution_snapshot()).sources
        )


_SAFE_COMPOSITE_HOOK_CALLS: frozenset[str] = frozenset(
    {
        "getattr",
        "hasattr",
        "iscoroutinefunction",
        "isinstance",
        "issubclass",
        "len",
        "list",
        "set",
        "frozenset",
        "signature",
        "tuple",
        "vars",
        "values",
        "keys",
        "items",
    }
)
_SAFE_CLASS_DUNDERS: frozenset[str] = frozenset(
    {"__name__", "__qualname__", "__module__", "__mro__", "__bases__", "__dict__", "__doc__"}
)


def _composite_creation_keywords(
    snapshot: CodemodSourceSnapshot,
    order: tuple[str, ...],
    lineage: frozenset[str],
) -> tuple[str, ...]:
    """Opt-out creation keywords needed so an empty intermediate composite stays unregistered."""

    if any(base.rsplit(".", 1)[-1] == "DeclaredFamily" for base in order):
        return ()
    index = snapshot.class_overlap_verdicts.class_index
    for symbol in lineage:
        if symbol.rsplit(".", 1)[-1] == "DeclaredFamily":
            return ("declared_name",)
        indexed = index.class_for(symbol)
        if indexed is not None and any(
            base.rsplit(".", 1)[-1] == "DeclaredFamily" for base in indexed.declared_base_names
        ):
            return ("declared_name",)
    return ()


def _init_subclass_function_def(
    snapshot: CodemodSourceSnapshot, symbol: str
) -> ast.FunctionDef | None:
    index = snapshot.class_overlap_verdicts.class_index
    if index.class_for(symbol) is not None:
        owner = OverlapClass.for_symbol(snapshot, symbol)
        for stmt in owner.node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init_subclass__":
                return stmt
        return None
    module_name, _, class_name = symbol.rpartition(".")
    if not module_name or not class_name:
        return None
    try:
        owner_cls = getattr(import_module(module_name), class_name)
        hook_obj = owner_cls.__dict__.get("__init_subclass__")
        if hook_obj is None:
            return None
        func = getattr(hook_obj, "__func__", hook_obj)
        parsed = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (ImportError, AttributeError, OSError, TypeError, SyntaxError, ValueError):
        return None
    if len(parsed.body) == 1 and isinstance(parsed.body[0], ast.FunctionDef):
        return parsed.body[0]
    return None


def _is_super_init_subclass_stmt(statement: ast.stmt) -> bool:
    match statement:
        case ast.Pass():
            return True
        case ast.Expr(value=ast.Constant(value=str())):
            return True
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Call(func=ast.Name(id="super")),
                    attr="__init_subclass__",
                )
            )
        ):
            return True
        case _:
            return False


def _default_falsy_hook_params(hook: ast.FunctionDef) -> tuple[frozenset[str], frozenset[str]]:
    none_defaults: set[str] = set()
    falsy_defaults: set[str] = set()
    pos_args = hook.args.args[1:]
    pos_defaults = hook.args.defaults
    offset = len(pos_args) - len(pos_defaults)
    for arg, default in zip(pos_args[offset:], pos_defaults, strict=True):
        if isinstance(default, ast.Constant):
            if default.value is None:
                none_defaults.add(arg.arg)
                falsy_defaults.add(arg.arg)
            elif not default.value:
                falsy_defaults.add(arg.arg)
    for arg, kw_default in zip(hook.args.kwonlyargs, hook.args.kw_defaults, strict=True):
        if isinstance(kw_default, ast.Constant):
            if kw_default.value is None:
                none_defaults.add(arg.arg)
                falsy_defaults.add(arg.arg)
            elif not kw_default.value:
                falsy_defaults.add(arg.arg)
    return frozenset(none_defaults), frozenset(falsy_defaults)


def _condition_always_false_for_empty_composite(
    test: ast.expr,
    *,
    cls_param: str | None,
    ancestor_name: str,
    is_direct_base: bool,
    none_defaults: frozenset[str],
    falsy_defaults: frozenset[str],
) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(
            _condition_always_false_for_empty_composite(
                part,
                cls_param=cls_param,
                ancestor_name=ancestor_name,
                is_direct_base=is_direct_base,
                none_defaults=none_defaults,
                falsy_defaults=falsy_defaults,
            )
            for part in test.values
        )
    match test:
        case ast.Compare(
            left=ast.Name(id=param),
            ops=[ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ) if param in none_defaults:
            return True
        case ast.Compare(
            left=ast.Constant(value=None),
            ops=[ast.IsNot()],
            comparators=[ast.Name(id=param)],
        ) if param in none_defaults:
            return True
        case ast.Name(id=param) if param in falsy_defaults:
            return True
    if cls_param is None:
        return False
    match test:
        case ast.Compare(
            left=ast.Name(id=tested),
            ops=[ast.In()],
            comparators=[ast.Attribute(value=ast.Name(id=param), attr="__bases__")],
        ) if not is_direct_base and tested == ancestor_name and param == cls_param:
            return True
        case ast.Compare(
            left=ast.Constant(value=str(attr_name)),
            ops=[ast.In()],
            comparators=[
                ast.Call(func=ast.Name(id="vars"), args=[ast.Name(id=param)], keywords=[])
                | ast.Attribute(value=ast.Name(id=param), attr="__dict__")
            ],
        ) if param == cls_param and not (attr_name.startswith("__") and attr_name.endswith("__")):
            return True
    return False


def _expr_is_pure_read(expr: ast.expr) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)):
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _SAFE_COMPOSITE_HOOK_CALLS:
                    return False
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in _SAFE_COMPOSITE_HOOK_CALLS:
                    return False
            else:
                return False
    return True


def _target_is_local_names(target: ast.expr) -> bool:
    if isinstance(target, ast.Name):
        return True
    if isinstance(target, (ast.Tuple, ast.List)):
        return all(_target_is_local_names(elt) for elt in target.elts)
    return False


def _init_subclass_safe_for_empty_composite(
    snapshot: CodemodSourceSnapshot,
    resolver: MemberResolver,
    symbol: str,
    *,
    direct_bases: frozenset[str],
    composite_mro: tuple[str, ...],
    creation_keywords: tuple[str, ...],
) -> bool:
    """Whether `symbol.__init_subclass__` is proved effect-free and non-failing on an empty composite."""

    hook = _init_subclass_function_def(snapshot, symbol)
    if hook is None:
        return False
    cls_param = hook.args.args[0].arg if hook.args.args else None
    ancestor_name = symbol.rsplit(".", 1)[-1]
    is_direct_base = symbol in direct_bases
    none_defaults, falsy_defaults = _default_falsy_hook_params(hook)
    none_defaults = none_defaults | frozenset(creation_keywords)
    falsy_defaults = falsy_defaults | frozenset(creation_keywords)
    verdicts = snapshot.class_overlap_verdicts
    checked_validation = False
    for statement in hook.body:
        if _is_super_init_subclass_stmt(statement):
            continue
        if isinstance(statement, ast.If) and not statement.orelse:
            if _condition_always_false_for_empty_composite(
                statement.test,
                cls_param=cls_param,
                ancestor_name=ancestor_name,
                is_direct_base=is_direct_base,
                none_defaults=none_defaults,
                falsy_defaults=falsy_defaults,
            ):
                continue
            if (
                len(statement.body) == 1
                and isinstance(statement.body[0], ast.Raise)
                and _expr_is_pure_read(statement.test)
            ):
                checked_validation = True
                continue
        if (
            isinstance(statement, ast.Assign)
            and all(_target_is_local_names(target) for target in statement.targets)
            and _expr_is_pure_read(statement.value)
        ):
            checked_validation = True
            continue
        return False
    if checked_validation and cls_param is not None:
        for node in ast.walk(hook):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == cls_param
                and node.attr not in _SAFE_CLASS_DUNDERS
            ):
                owner = resolver.answer(node.attr, composite_mro, frozenset())
                if owner is None or symbol not in verdicts.linearized(owner):
                    return False
    return True
