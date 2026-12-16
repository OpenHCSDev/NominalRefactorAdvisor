"""Lift a member several sibling subclasses override identically onto their shared ancestor.

When two or more sibling classes override an inherited member with the same
declaration and a shared ancestor already exists to hold it — either an
intermediate class only these siblings inherit beneath the declaring ancestor,
or the declaring ancestor itself when its declaration is an abstract hook or
unvalued annotation and no other class overrides it — lifting the declaration
onto that ancestor deletes every sibling copy in one proof-checked step. When no
such ancestor exists, a sibling that lists only the parent and declares only the
member already is the shared base, so the others are rebased onto it; otherwise a
new intermediate base is declared to hold the member.
"""

from __future__ import annotations

import ast
import copy
import io
import keyword as keyword_module
import tokenize
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from nominal_refactor_advisor.ast_field_decoders import (
    alias_names,
    optional_values,
    statement_start_line,
)
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    ParsedModuleSetFact,
    PythonSourcePathPolicy,
)
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.class_body import ClassBodyDeclaration
from nominal_refactor_advisor.class_index import (
    PER_CLASS_NAMES,
    ClassBodyDeclarationKind,
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.class_references import ClassReferenceRole
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassBodySourceAuthority,
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceInsertion,
    SourceNodeSpan,
    SourceTextGeometry,
    SourceTextSpanReplacement,
    SourceTokenDelimiter,
    TokenDelimiterScanState,
)
from nominal_refactor_advisor.codemod_statement_source import (
    StatementDeletionSource,
    StatementSource,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.registration_facets import _direct_class_assignments
from nominal_refactor_advisor.class_creation_store import (
    ABSTRACT_HOOKS_META,
    AUTO_REGISTER_META,
)
from nominal_refactor_advisor.refactors.class_creation import (
    MroWalk,
    declared_names,
    resolve_constant_str_expr,
    resolve_module_call_expr,
)
from nominal_refactor_advisor.refactors.class_member_authority import (
    ClassMemberMoveProofContext,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    ClassReferenceSites,
    DeclaredIntermediateBaseMixin,
    KeptDocumentation,
    OverlapClass,
    RestatedDeclarations,
    is_typing_self_qualified_name,
    movable_members,
    obsolete_import_edits,
    require_static_c3,
    required_name_imports,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
)
from nominal_refactor_advisor.refactors.restated_overrides import (
    HeaderAnnotationSlot,
    HeaderSlotAligner,
    MemberDeletionCreationProof,
    NamespaceReaders,
    RETURN_ANNOTATION_SLOT,
    RestatedOverrideDeletion,
    ReturnAnnotationSlot,
    method_header_annotations,
    next_binder,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept


@dataclass(frozen=True)
class SiblingOverrideCandidate:
    """One inherited member and the classes that override it with one declaration."""

    declaring: CompactIndexedClass
    """The nearest class every one of them inherits from that declares the member."""
    name: str
    answering: tuple[tuple[CompactIndexedClass, int], ...]
    """Each class giving the shared answer, with the line of its copy."""
    answering_otherwise: int
    """How many other classes override the same declaration with another answer."""
    unordered: tuple[str, ...]
    """The answering classes whose lookup order is not proved (a base has no source the
    scan reads): a base outside the scan may declare the member ahead of `declaring`."""
    home: CompactIndexedClass | None
    """The class that already exists to hold the answer: the nearest class beneath
    `declaring` that every answering class inherits and no class answering otherwise
    does, or `declaring` itself when it has no answer and nothing answers otherwise."""
    rebase_parent: CompactIndexedClass
    """The shared direct base beneath or at `declaring` that a newly extracted
    intermediate base would inherit from (falls back to `declaring`)."""

    @property
    def unanswered(self) -> bool:
        """Whether the overridden declaration is an abstract hook: it has no answer of
        its own, so the shared one is the only answer these classes could inherit."""

        return self.name in self.declaring.abstract_method_names

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            SourceLocation(indexed.file_path, line, f"{indexed.qualname}.{self.name}")
            for indexed, line in self.answering
        )

    def require_no_existing_home(self, member_name, snapshot, declaring, verdicts, cls, base_name, docstring):
        """Refuse declaring a new base when an existing class can already hold the member."""
        if self.home is not None:
            try:
                SiblingOverrideLift.proved(
                    snapshot, source_rewrite_target(self.home), member_name
                )
            except ValueError:
                pass
            else:
                raise NeedsInput(f'`{self.home.qualname}` already exists to hold `{member_name}`; lift onto it directly instead of declaring a new base', NeededInput.SOURCE_CHANGE)
        if self.unordered:
            raise NeedsInput(f"lookup order of {', '.join((f'`{name}`' for name in self.unordered))} is not proved (a base has no source the scan reads)", NeededInput.PROOF)
        require_static_c3(snapshot, declaring.facts)
        children = tuple((OverlapClass.for_symbol(snapshot, indexed.symbol) for indexed, _ in self.answering))
        for child in children:
            if '.' in child.qualname:
                raise NeedsInput(f'`{child.qualname}` is nested inside another class; declaring an intermediate base needs top-level sibling classes', NeededInput.SOURCE_CHANGE)
        restated = tuple((RestatedDeclarations.require(snapshot, children[0], child, (member_name,)) for child in children))
        rebase = cls._select_rebase(snapshot, verdicts, declaring, children)
        if '.' in rebase.parent.qualname:
            raise NeedsInput(f'`{rebase.parent.qualname}` is nested inside another class', NeededInput.SOURCE_CHANGE)
        require_static_c3(snapshot, rebase.parent.facts)
        rebase.require_parent_safe(snapshot)
        placement, parent_spelling = cls._select_placement(snapshot, rebase, children, base_name)
        for child in children:
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                child.file_path, placement.anchor.file_path
            ):
                raise NeedsInput(
                    f"test-module subclass `{child.qualname}` in {child.file_path} cannot declare "
                    f"shared base `{base_name}` in production module {placement.anchor.file_path}",
                    NeededInput.SOURCE_CHANGE,
                )
        cls._require_base_name_unbound(snapshot, base_name, placement, children)
        creation_keywords = _creation_keywords_for_intermediate(
            snapshot,
            rebase.parent,
            moved_members=frozenset({member_name}),
        )
        lifted_index, annotation_plan = SiblingOverrideMove.select_lifted_choice(
            snapshot, children, restated, placement.anchor, member_name
        )
        first = restated[lifted_index]
        first.require_no_owner_bound_values(snapshot)
        cls._require_post_rebase_mro_safe(
            snapshot,
            verdicts,
            rebase,
            declaring,
            children,
            member_name,
            base_name,
            lifted_is_property=any((_is_property_statement(statement) for statement in first.statements)),
            lifted_statements=first.statements,
            new_symbol=f"<extracted>.{base_name}",
        )
        RebasedSiblingCopies(rebase, restated).require_deletable(snapshot, verdicts, member_name)
        _require_intermediate_init_subclass_safe(snapshot, rebase.parent, creation_keywords)
        return cls(candidate=self, rebase=rebase, placement=placement, parent_spelling=parent_spelling, base_name=base_name, docstring=docstring.strip(), creation_keywords=creation_keywords, children=children, restated=restated, lifted_index=lifted_index, annotation_plan=annotation_plan)

    def existing_home_note(self):
        """Format the summary clause naming an existing home class when one exists."""
        return '' if self.home is None else f'; `{self.home.qualname}` already exists to hold it: every one of them inherits it' + (' and no class answering otherwise does' if self.answering_otherwise else '')

    def evaluate_override_recipe(self, finding, context, owner):
        """Evaluate the sibling-override recipe for this candidate."""
        if self.home is None:
            return owner._evaluate_intermediate_base_recipe(finding, context, self)
        operation = LiftSiblingOverrideOperation(target=source_rewrite_target(self.home), member_name=self.name)
        try:
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=f'Every sibling overrides `{self.declaring.qualname}.{self.name}` identically; `{self.home.qualname}` already exists to hold it once.').with_proved_operation(operation, context)
        except ValueError as error:
            if bool(finding.metrics.picked_base):
                return owner._evaluate_intermediate_base_recipe(finding, context, self)
            return owner.stopped_evaluation(error)
        return owner.executable_evaluation(recipe)


@dataclass(frozen=True)
class Override:
    """One class's own declaration of a member some scanned ancestor declares."""

    symbol: str
    declaration: ClassBodyDeclaration
    ordered: bool
    """Whether the class's C3 order is proved."""


def _restates_next_binder(
    verdicts: ClassOverlapVerdicts,
    order: tuple[str, ...],
    name: str,
    mine: ClassBodyDeclaration,
) -> bool:
    """Whether lookup without the member reaches the same declaration: that is
    `RestatedOverrideDetector`'s finding, one class's and not siblings'."""

    inherited = next_binder(verdicts, order[1:], name)
    return inherited is not None and mine.same_declaration_as(
        verdicts.bodies.declarations_of(inherited)[name]
    )


def _shared_answers(index, overrides: list[Override]) -> list[list[Override]]:
    """The overrides grouped by declaration, keeping each one two or more classes give
    that do not inherit it from one another."""

    shared: list[list[Override]] = []
    for override in overrides:
        for answer in shared:
            if override.declaration.same_declaration_as(answer[0].declaration):
                answer.append(override)
                break
        else:
            shared.append([override])
    independent = [
        [
            override
            for override in answer
            if not any(
                other.symbol in index.ancestor_symbols(override.symbol)
                for other in answer
            )
        ]
        for answer in shared
    ]
    return [answer for answer in independent if len(answer) > 1]


def _remains_abstract_after_lift(
    verdicts: ClassOverlapVerdicts,
    order: tuple[str, ...],
    lifted_member: str,
) -> bool:
    """Whether a descendant still has another unimplemented abstract method in its
    MRO, so it cannot be instantiated directly (all of its concrete subclasses are
    checked independently by the same descendant walk)."""

    class_index = verdicts.class_index
    if not any(
        symbol in ("abc.ABC", "abc.ABCMeta")
        or (
            (indexed := class_index.class_for(symbol)) is not None
            and any(
                meta in ("abc.ABCMeta", "ABCMeta")
                for meta in indexed.metaclass_names
            )
        )
        for symbol in order
    ):
        return False
    abstract_names: set[str] = set()
    for symbol in order:
        indexed = class_index.class_for(symbol)
        if indexed is not None:
            abstract_names.update(indexed.abstract_method_names)
    abstract_names.discard(lifted_member)
    for abstract_name in abstract_names:
        first = next_binder(verdicts, order, abstract_name)
        if first is None:
            continue
        owner = class_index.class_for(first)
        if owner is not None and abstract_name in owner.abstract_method_names:
            return True
    return False


def _every_non_answering_descendant_is_abstract(
    verdicts: ClassOverlapVerdicts,
    declaring: str,
    answering: frozenset[str],
    name: str,
) -> bool:
    """Whether no concrete descendant outside `answering` inherits `declaring.name`."""

    index = verdicts.class_index
    for desc_symbol in index.descendant_symbols(declaring):
        if desc_symbol in answering:
            continue
        if any(ancestor in answering for ancestor in index.ancestor_symbols(desc_symbol)):
            continue
        try:
            order = verdicts.linearized(desc_symbol)
        except NeedsInput:
            return False
        if not _remains_abstract_after_lift(verdicts, order, name):
            return False
    return True


def _no_intervening_binder_to_home(
    verdicts: ClassOverlapVerdicts,
    answering: frozenset[str],
    home: str,
    name: str,
) -> bool:
    """Whether no class sits between any answering sibling and `home` binding `name`."""

    for symbol in answering:
        try:
            order = verdicts.linearized(symbol)
        except NeedsInput:
            return False
        if home not in order:
            return False
        if next_binder(verdicts, order[1 : order.index(home)], name) is not None:
            return False
    return True


def _shared_direct_parent(
    verdicts: ClassOverlapVerdicts,
    declaring: str,
    answering_symbols: tuple[str, ...],
) -> str | None:
    """Deepest scanned direct base shared by every answering class at or beneath `declaring`."""

    if not answering_symbols:
        return None
    index = verdicts.class_index
    first_bases = index.classes_by_symbol[answering_symbols[0]].resolved_base_symbols
    shared_direct = [
        symbol
        for symbol in first_bases
        if symbol in index.classes_by_symbol
        and (
            symbol == declaring
            or declaring in index.ancestor_symbols(symbol)
        )
        and all(
            symbol in index.classes_by_symbol[child].resolved_base_symbols
            for child in answering_symbols
        )
    ]
    if not shared_direct:
        return None
    return max(
        shared_direct,
        key=lambda sym: (len(index.ancestor_symbols(sym)), sym),
    )


def _home_for(
    verdicts: ClassOverlapVerdicts,
    declaring: str,
    name: str,
    answering: frozenset[str],
    otherwise: frozenset[str],
    unanswered: bool,
) -> str | None:
    """The existing class the shared answer belongs on, if one exists."""

    index, bodies = verdicts.class_index, verdicts.bodies
    shared = frozenset.intersection(
        *(frozenset(index.ancestor_symbols(symbol)) for symbol in answering)
    )
    beneath = [
        symbol
        for symbol in shared
        if symbol in bodies.declarations_by_symbol
        and declaring in index.ancestor_symbols(symbol)
        and name not in bodies.declarations_of(symbol)
        and not any(symbol in index.ancestor_symbols(other) for other in otherwise)
        and _every_non_answering_descendant_is_abstract(verdicts, symbol, answering, name)
        and _no_intervening_binder_to_home(verdicts, answering, symbol, name)
    ]
    if beneath:
        return max(
            beneath, key=lambda symbol: (len(index.ancestor_symbols(symbol)), symbol)
        )
    if (
        not otherwise
        and (
            unanswered
            or _every_non_answering_descendant_is_abstract(
                verdicts, declaring, answering, name
            )
        )
        and _no_intervening_binder_to_home(verdicts, answering, declaring, name)
    ):
        return declaring
    return None


@ScanCache.cached
def _base_sibling_override_slots() -> dict[
    bool,
    tuple[
        tuple[CompactModuleClassProjection, ...],
        CompactClassFamilyIndex,
        dict[str, tuple[tuple[str, str, Override], ...]],
        dict[str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate], ...]],
    ],
]:
    return {}


def _symbol_overrides(
    verdicts: ClassOverlapVerdicts,
    symbol: str,
) -> tuple[tuple[str, str, Override], ...]:
    index, bodies = verdicts.class_index, verdicts.bodies
    own_decls = bodies.declarations_of(symbol)
    if not own_decls:
        return ()
    ancestors = tuple(
        ancestor
        for ancestor in index.ancestor_symbols(symbol)
        if ancestor in bodies.declarations_by_symbol
    )
    if not ancestors:
        return ()
    ancestor_decls = tuple(
        (ancestor, bodies.declarations_of(ancestor)) for ancestor in ancestors
    )
    candidates: list[tuple[str, ClassBodyDeclaration, list[str]]] = []
    for name, mine in own_decls.items():
        if (
            name in PER_CLASS_NAMES
            or mine.declaration.reads_its_class
            or mine.kind.is_field
        ):
            continue
        matched_ancestors = [
            ancestor
            for ancestor, decls in ancestor_decls
            if (theirs := decls.get(name)) is not None
            and not theirs.declaration.reads_its_class
        ]
        if matched_ancestors:
            candidates.append((name, mine, matched_ancestors))
    if not candidates:
        return ()
    try:
        order: tuple[str, ...] | None = verdicts.linearized(symbol)
    except NeedsInput:
        order = None
    emitted: list[tuple[str, str, Override]] = []
    ordered = order is not None
    for name, mine, matched_ancestors in candidates:
        if order is not None and _restates_next_binder(verdicts, order, name, mine):
            continue
        override = Override(symbol, mine, ordered)
        for ancestor in matched_ancestors:
            emitted.append((ancestor, name, override))
    return tuple(emitted)


def _candidates_for_declaring(
    verdicts: ClassOverlapVerdicts,
    declaring: str,
    by_name: dict[str, list[Override]],
) -> tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate], ...]:
    index, bodies = verdicts.class_index, verdicts.bodies
    declaring_class = index.classes_by_symbol[declaring]
    declaring_decls = bodies.declarations_of(declaring)
    emitted: list[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate]] = []
    for name, overrides in by_name.items():
        theirs = declaring_decls[name]
        unanswered = (
            name in declaring_class.abstract_method_names
            or theirs.kind is ClassBodyDeclarationKind.FIELD
        )
        for answer in _shared_answers(index, overrides):
            answering = frozenset(override.symbol for override in answer)
            otherwise = frozenset(override.symbol for override in overrides) - answering
            home = _home_for(
                verdicts, declaring, name, answering, otherwise, unanswered
            )
            if (
                home is None
                and not answer[0].declaration.kind.is_method
            ):
                continue
            answering_tuple = tuple(
                sorted(
                    (
                        (
                            index.classes_by_symbol[override.symbol],
                            override.declaration.declaration.line,
                        )
                        for override in answer
                    ),
                    key=lambda found: (found[0].file_path, found[1]),
                )
            )
            parent_sym = _shared_direct_parent(
                verdicts,
                declaring,
                tuple(indexed.symbol for indexed, _ in answering_tuple),
            )
            emitted.append(
                (
                    (name, answering),
                    SiblingOverrideCandidate(
                        home=None if home is None else index.classes_by_symbol[home],
                        rebase_parent=(
                            declaring_class
                            if parent_sym is None
                            else index.classes_by_symbol[parent_sym]
                        ),
                        declaring=declaring_class,
                        name=name,
                        answering=answering_tuple,
                        answering_otherwise=len(overrides) - len(answer),
                        unordered=tuple(
                            sorted(
                                index.classes_by_symbol[override.symbol].qualname
                                for override in answer
                                if not override.ordered
                            )
                        ),
                    ),
                )
            )
    return tuple(emitted)


def _merge_nearest_sibling_candidates(
    index: CompactClassFamilyIndex,
    candidates_by_declaring: dict[
        str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate], ...]
    ],
) -> tuple[SiblingOverrideCandidate, ...]:
    nearest: dict[tuple[str, frozenset[str]], SiblingOverrideCandidate] = {}
    for declaring, entries in candidates_by_declaring.items():
        declaring_ancestors: tuple[str, ...] | None = None
        for key, candidate in entries:
            held = nearest.get(key)
            if held is None:
                nearest[key] = candidate
            else:
                if declaring_ancestors is None:
                    declaring_ancestors = index.ancestor_symbols(declaring)
                if held.declaring.symbol in declaring_ancestors:
                    nearest[key] = candidate
    return tuple(
        sorted(
            nearest.values(),
            key=lambda candidate: (
                candidate.evidence[0].file_path,
                candidate.evidence[0].line,
                candidate.name,
            ),
        )
    )


def sibling_override_candidates(
    verdicts: ClassOverlapVerdicts,
) -> tuple[SiblingOverrideCandidate, ...]:
    """Every inherited member overridden identically by two or more independent siblings."""

    index, bodies = verdicts.class_index, verdicts.bodies
    settled_key = not any(
        p.has_unsettled_field_declarations for p in verdicts.projections
    )
    if ScanCache.active() is not None:
        slots = _base_sibling_override_slots()
        base_entry = slots.get(settled_key)
        if base_entry is not None:
            (
                base_projs,
                base_index,
                base_overrides_by_symbol,
                base_candidates_by_declaring,
            ) = base_entry
            base_by_path = {p.file_path: p for p in base_projs}
            cur_projs = tuple(verdicts.projections)
            cur_by_path = {p.file_path: p for p in cur_projs}
            changed = tuple(
                p for p in cur_projs if base_by_path.get(p.file_path) is not p
            )
            removed = tuple(
                p for path, p in base_by_path.items() if path not in cur_by_path
            )
            if len(changed) + len(removed) <= 64:
                old_by_sym = {
                    c.symbol: c
                    for p in (
                        *(
                            base_by_path[p.file_path]
                            for p in changed
                            if p.file_path in base_by_path
                        ),
                        *removed,
                    )
                    for c in p.classes
                }
                new_by_sym = {c.symbol: c for p in changed for c in p.classes}

                def _so_sig(c: CompactIndexedClass) -> tuple[object, ...]:
                    return (
                        c.base_references,
                        c.base_references_are_complete,
                        c.resolved_base_symbols,
                        c.declared_base_names,
                        c.mro_bases_are_static,
                        c.star_resolution,
                        c.abstract_method_names,
                        c.metaclass_names,
                        tuple(
                            (
                                d.kind,
                                d.name,
                                d.digest,
                                d.bindings,
                                d.deferred,
                                d.unbound,
                                d.field_declaration,
                                d.reads_its_class,
                            )
                            for d in c.body_declarations
                        ),
                    )

                semantically_changed: set[str] = set()
                line_shifted_syms: dict[str, CompactIndexedClass] = {}
                for sym in old_by_sym.keys() | new_by_sym.keys():
                    old_c = old_by_sym.get(sym)
                    new_c = new_by_sym.get(sym)
                    if old_c is None or new_c is None or _so_sig(old_c) != _so_sig(new_c):
                        semantically_changed.add(sym)
                    elif old_c.line != new_c.line or any(
                        od.line != nd.line
                        for od, nd in zip(old_c.body_declarations, new_c.body_declarations)
                    ):
                        line_shifted_syms[sym] = new_c
                affected_symbols: set[str] = set(semantically_changed)
                for sym in semantically_changed:
                    affected_symbols.update(base_index.descendant_symbols(sym))
                    affected_symbols.update(index.descendant_symbols(sym))
                affected_declarers: set[str] = set(affected_symbols)
                for sym in affected_symbols:
                    affected_declarers.update(base_index.ancestor_symbols(sym))
                    affected_declarers.update(index.ancestor_symbols(sym))
                for sym in line_shifted_syms:
                    if sym in base_overrides_by_symbol:
                        affected_symbols.add(sym)
                        for anc, _name, _ov in base_overrides_by_symbol[sym]:
                            affected_declarers.add(anc)
                candidates_by_declaring: dict[
                    str,
                    tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate], ...],
                ] = {}
                for decl, entries in base_candidates_by_declaring.items():
                    if decl not in bodies.declarations_by_symbol or decl in affected_declarers:
                        continue
                    if decl in line_shifted_syms:
                        new_decl = line_shifted_syms[decl]
                        entries = tuple(
                            (key, replace(cand, declaring=new_decl))
                            for key, cand in entries
                        )
                    elif any(
                        cand.home is not None and cand.home.symbol in line_shifted_syms
                        for _key, cand in entries
                    ):
                        entries = tuple(
                            (
                                key,
                                (
                                    replace(cand, home=line_shifted_syms[cand.home.symbol])
                                    if cand.home is not None
                                    and cand.home.symbol in line_shifted_syms
                                    else cand
                                ),
                            )
                            for key, cand in entries
                        )
                    candidates_by_declaring[decl] = entries
                # Gather overrides for affected_declarers only, reusing cached
                # per-symbol overrides for unchanged descendants.
                relevant_descendants: set[str] = set()
                for decl in affected_declarers:
                    if decl in bodies.declarations_by_symbol:
                        relevant_descendants.update(index.descendant_symbols(decl))
                overriding_by_decl: defaultdict[str, defaultdict[str, list[Override]]] = (
                    defaultdict(lambda: defaultdict(list))
                )
                for sym in relevant_descendants:
                    if sym not in bodies.declarations_by_symbol:
                        continue
                    if sym in affected_symbols:
                        sym_overrides = _symbol_overrides(verdicts, sym)
                    else:
                        sym_overrides = base_overrides_by_symbol.get(sym, ())
                    for ancestor, name, ov in sym_overrides:
                        if ancestor in affected_declarers:
                            overriding_by_decl[ancestor][name].append(ov)
                for decl, by_name in overriding_by_decl.items():
                    entries = _candidates_for_declaring(verdicts, decl, by_name)
                    if entries:
                        candidates_by_declaring[decl] = entries
                return _merge_nearest_sibling_candidates(index, candidates_by_declaring)

    overrides_by_symbol: dict[str, tuple[tuple[str, str, Override], ...]] = {}
    overriding_by_decl: defaultdict[str, defaultdict[str, list[Override]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for symbol in bodies.declarations_by_symbol:
        sym_overrides = _symbol_overrides(verdicts, symbol)
        if sym_overrides:
            overrides_by_symbol[symbol] = sym_overrides
            for ancestor, name, ov in sym_overrides:
                overriding_by_decl[ancestor][name].append(ov)
    candidates_by_declaring: dict[
        str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate], ...]
    ] = {}
    for declaring, by_name in overriding_by_decl.items():
        entries = _candidates_for_declaring(verdicts, declaring, by_name)
        if entries:
            candidates_by_declaring[declaring] = entries
    if ScanCache.active() is not None:
        slots = _base_sibling_override_slots()
        if settled_key not in slots:
            slots[settled_key] = (
                tuple(verdicts.projections),
                index,
                overrides_by_symbol,
                candidates_by_declaring,
            )
    return _merge_nearest_sibling_candidates(index, candidates_by_declaring)


def focused_sibling_override_candidates(
    verdicts: ClassOverlapVerdicts,
    target_symbols: frozenset[str],
) -> tuple[SiblingOverrideCandidate, ...]:
    """Compute `sibling_override_candidates` touching `target_symbols` without scanning unrelated families."""

    index, bodies = verdicts.class_index, verdicts.bodies
    target_declarers = frozenset(
        ancestor
        for sym in target_symbols
        if sym in bodies.declarations_by_symbol
        for ancestor in index.ancestor_symbols(sym)
        if ancestor in bodies.declarations_by_symbol
    )
    if not target_declarers:
        return ()
    relevant_descendants: set[str] = set()
    for decl in target_declarers:
        relevant_descendants.update(index.descendant_symbols(decl))
    overriding_by_decl: defaultdict[str, defaultdict[str, list[Override]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for sym in relevant_descendants:
        if sym not in bodies.declarations_by_symbol:
            continue
        for ancestor, name, ov in _symbol_overrides(verdicts, sym):
            if ancestor in target_declarers:
                overriding_by_decl[ancestor][name].append(ov)
    candidates_by_declaring: dict[
        str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideCandidate], ...]
    ] = {}
    for declaring, by_name in overriding_by_decl.items():
        filtered_by_name = {
            name: overrides
            for name, overrides in by_name.items()
            if len(overrides) >= 2
            and any(ov.symbol in target_symbols for ov in overrides)
        }
        if not filtered_by_name:
            continue
        entries = _candidates_for_declaring(verdicts, declaring, filtered_by_name)
        if entries:
            candidates_by_declaring[declaring] = entries
    if not candidates_by_declaring:
        return ()
    return tuple(
        candidate
        for candidate in _merge_nearest_sibling_candidates(index, candidates_by_declaring)
        if any(indexed.symbol in target_symbols for indexed, _line in candidate.answering)
    )


def _is_property_statement(statement: ast.stmt) -> bool:
    if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for decorator in statement.decorator_list:
        match decorator:
            case ast.Name(id="property" | "cached_property"):
                return True
            case ast.Attribute(attr="property" | "cached_property"):
                return True
    return False


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    match annotation:
        case ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar"):
            return True
        case ast.Subscript(
            value=ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar")
        ):
            return True
    return False


def _self_return_form(spelling: str, class_name: str) -> str | None:
    """Map a sibling's self-typed return annotation to `Self` or `Self | None`."""

    if spelling in (class_name, "Self", "typing.Self"):
        return "Self"
    if spelling in (
        f"{class_name} | None",
        f"None | {class_name}",
        "Self | None",
        "None | Self",
        "typing.Self | None",
        "None | typing.Self",
    ):
        return "Self | None"
    return None


def _canonical_annotation_symbol(
    snapshot: CodemodSourceSnapshot,
    qualified_name: str,
) -> str:
    verdicts = snapshot.class_overlap_verdicts
    ancestor = verdicts.ancestor(qualified_name)
    if ancestor is not None:
        return ancestor.symbol
    return qualified_name


def _aligned_supertype_annotation(
    snapshot: CodemodSourceSnapshot,
    children: tuple[OverlapClass, ...],
    annotations_by_index: list[dict[HeaderAnnotationSlot, str]],
    slot: HeaderAnnotationSlot,
) -> str | None:
    """Return a sibling's annotation that is a supertype of every other sibling's
    annotation on `slot` (either `object`, or a scanned/installed class ancestor of all
    other siblings' types): contravariantly sound for parameters and covariantly sound
    for returns."""

    annotated = [
        (children[index], slot_map[slot])
        for index, slot_map in enumerate(annotations_by_index)
        if slot in slot_map
    ]
    if any(spelling == "object" for _child, spelling in annotated):
        return "object"
    bindings = snapshot.module_binding_proof
    verdicts = snapshot.class_overlap_verdicts
    class_index = verdicts.class_index
    resolved: list[tuple[str, str]] = []
    for child, spelling in annotated:
        try:
            expr = ast.parse(spelling, mode="eval").body
        except SyntaxError:
            return None
        if not isinstance(expr, (ast.Name, ast.Attribute)):
            return None
        parsed = snapshot.parsed_module_for_source_path(child.file_path)
        witness = bindings.reference_or_builtin_witness_at(
            parsed, expr, line=child.node.lineno
        )
        if witness is None:
            return None
        symbol = _canonical_annotation_symbol(snapshot, witness.qualified_name)
        if verdicts.ancestor(symbol) is None:
            return None
        resolved.append((symbol, spelling))

    def _is_ancestor(candidate_sym: str, other_sym: str) -> bool:
        if other_sym == candidate_sym:
            return True
        if other_sym in class_index.classes_by_symbol and candidate_sym in class_index.ancestor_symbols(other_sym):
            return True
        try:
            return candidate_sym in verdicts.linearized(other_sym)
        except NeedsInput:
            return False

    for candidate_sym, candidate_spelling in resolved:
        if all(_is_ancestor(candidate_sym, other_sym) for other_sym, _other_spelling in resolved):
            return candidate_spelling
    return None


class _SiblingHeaderSlotAligner(HeaderSlotAligner):
    """Collect header annotation overrides across sibling overrides without subtype flags."""

    def __init__(
        self,
        snapshot: CodemodSourceSnapshot,
        children: tuple[OverlapClass, ...],
        annotations_by_index: list[dict[HeaderAnnotationSlot, str]],
        destination: OverlapClass,
        member_name: str,
        by_slot: dict[HeaderAnnotationSlot, list[str]],
    ) -> None:
        self._snapshot = snapshot
        self._children = children
        self._annotations_by_index = annotations_by_index
        self._destination = destination
        self._member_name = member_name
        self._by_slot = by_slot
        self.overrides: list[tuple[HeaderAnnotationSlot, str]] = []
        self.imports_typing_self = False

    def _refuse_mismatch(self, slot: HeaderAnnotationSlot) -> None:
        spellings = self._by_slot[slot]
        raise NeedsInput(
            f"siblings annotate `{self._member_name}` differently on {slot} "
            f"(`{spellings[0]}` vs `{spellings[1]}`): align the signature before lifting",
            NeededInput.SOURCE_CHANGE,
        )

    def align_return(self, slot: ReturnAnnotationSlot) -> None:
        spellings = self._by_slot[slot]
        forms = {
            _self_return_form(slot_map[slot], child.node.name)
            for child, slot_map in zip(self._children, self._annotations_by_index)
            if slot in slot_map
        }
        if len(forms) == 1 and (aligned := next(iter(forms))) is not None:
            names_own_class = any(
                _self_return_form(slot_map[slot], "") is None
                for slot_map in self._annotations_by_index
                if slot in slot_map
            )
            if len(spellings) <= 1 and not names_own_class:
                return
            dest_module = self._snapshot.parsed_module_for_source_path(
                self._destination.file_path
            )
            actual = self._snapshot.module_binding_proof.reference_or_builtin_witness_at(
                dest_module,
                ast.Name(id="Self", ctx=ast.Load()),
                line=self._destination.node.lineno,
            )
            if actual is None:
                self.imports_typing_self = True
            elif not is_typing_self_qualified_name(actual.qualified_name):
                raise NeedsInput(
                    f"`Self` is bound to `{actual.qualified_name}` in {self._destination.file_path}, "
                    "not `typing.Self`",
                    NeededInput.SOURCE_CHANGE,
                )
            self.overrides.append((slot, aligned))
            return
        if len(spellings) <= 1:
            return
        aligned_ret = _aligned_supertype_annotation(
            self._snapshot, self._children, self._annotations_by_index, slot
        )
        if aligned_ret is not None:
            self.overrides.append((slot, aligned_ret))
            return
        self._refuse_mismatch(slot)

    def align_named_param(self, slot: HeaderAnnotationSlot) -> None:
        if len(self._by_slot[slot]) <= 1:
            return
        aligned_param = _aligned_supertype_annotation(
            self._snapshot, self._children, self._annotations_by_index, slot
        )
        if aligned_param is not None:
            self.overrides.append((slot, aligned_param))
            return
        self._refuse_mismatch(slot)

    def require_uniform(self, slot: HeaderAnnotationSlot) -> None:
        if len(self._by_slot[slot]) > 1:
            self._refuse_mismatch(slot)


@dataclass(frozen=True)
class HeaderAnnotationPlan:
    """Header annotation rewrites needed when siblings annotate a lifted method differently."""

    overrides: tuple[tuple[HeaderAnnotationSlot, str], ...] = ()
    imports_typing_self: bool = False

    @classmethod
    def for_siblings(
        cls,
        snapshot: CodemodSourceSnapshot,
        children: tuple[OverlapClass, ...],
        annotations_by_index: list[dict[HeaderAnnotationSlot, str]],
        destination: OverlapClass,
        member_name: str,
    ) -> HeaderAnnotationPlan:
        slots_order: list[HeaderAnnotationSlot] = []
        by_slot: dict[HeaderAnnotationSlot, list[str]] = {}
        for slot_map in annotations_by_index:
            for slot, spelling in slot_map.items():
                if slot not in by_slot:
                    slots_order.append(slot)
                    by_slot[slot] = []
                if spelling not in by_slot[slot]:
                    by_slot[slot].append(spelling)

        aligner = _SiblingHeaderSlotAligner(
            snapshot, children, annotations_by_index, destination, member_name, by_slot
        )
        for slot in slots_order:
            slot.align_sibling_slot(aligner)
        return cls(tuple(aligner.overrides), aligner.imports_typing_self)

    def rewritten_statements(
        self,
        statements: tuple[ast.stmt, ...],
        *,
        strip_typing_self: bool = False,
    ) -> tuple[ast.stmt, ...]:
        if not self.overrides or len(statements) != 1:
            return statements
        statement = statements[0]
        if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return statements
        copied = copy.copy(statement)
        copied.args = copy.copy(statement.args)
        for slot, replacement in self.overrides:
            if strip_typing_self and slot.strips_typing_self_for(replacement):
                slot.set_annotation_on(copied, None)
            else:
                slot.set_annotation_on(copied, ast.parse(replacement, mode="eval").body)
        return (copied,)

    def require_renderable(self, statements: tuple[ast.stmt, ...]) -> None:
        if not self.overrides:
            return
        if len(statements) != 1 or not isinstance(
            statements[0], (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            raise NeedsInput(
                "header annotation rewrite requires a single lifted method statement",
                NeededInput.SOURCE_CHANGE,
            )
        stmt = statements[0]
        for slot, _replacement in self.overrides:
            ann_node = slot.annotation_on(stmt)
            if ann_node is None:
                raise NeedsInput(
                    f"lifted sibling omits annotation on `{slot}` needed for signature alignment",
                    NeededInput.SOURCE_CHANGE,
                )
            if ann_node.lineno != (ann_node.end_lineno or ann_node.lineno):
                raise NeedsInput(
                    f"multiline annotation on `{slot}` must be aligned before lifting",
                    NeededInput.SOURCE_CHANGE,
                )

    def member_sources(
        self,
        snapshot: CodemodSourceSnapshot,
        first: RestatedDeclarations,
        indentation: str,
        documentation: KeptDocumentation,
    ) -> tuple[tuple[str, bool], ...]:
        if not self.overrides:
            return first.member_sources(snapshot, indentation, documentation)
        source = snapshot.sources_by_file_path[first.restating.file_path]
        stmt = first.statements[0]
        assert isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        geometry = SourceTextGeometry(source)
        spans: list[tuple[int, int, str]] = []
        for slot, replacement in self.overrides:
            ann_node = slot.annotation_on(stmt)
            assert ann_node is not None
            start, end = geometry.required_node_offsets(ann_node)
            spans.append((start, end, replacement))
        patched = source
        for start, end, replacement in sorted(spans, key=lambda item: item[0], reverse=True):
            patched = patched[:start] + replacement + patched[end:]
        keeps = documentation.kept(min(declared_names(stmt))) is not None
        written = StatementSource(source=patched, node=stmt).member_source(indentation)
        return ((written if keeps else first.undocumented(patched, stmt, written), True),)

    def extra_imports(
        self, destination_file_path: str, rationale: str
    ) -> tuple[ModuleImportMutation, ...]:
        if not self.imports_typing_self:
            return ()
        return (
            ModuleImportMutation.from_source(
                file_path=destination_file_path,
                import_source="from typing import Self",
                rationale=rationale,
            ),
        )


def _insert_return_annotation_before_colon(source: str, return_annotation: str) -> str:
    """Insert ` -> <return_annotation>` before the header `:` of a rendered `def`."""

    lines = source.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    seen_def = False
    scan_state = TokenDelimiterScanState()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if not seen_def:
            if token.type == tokenize.NAME and token.string == "def":
                seen_def = True
            continue
        delimiter = SourceTokenDelimiter.for_op(token)
        if delimiter is not None and delimiter.advance_signature_scan(scan_state):
            line_index, col = token.start
            insert_at = offsets[line_index - 1] + col
            return f"{source[:insert_at]} -> {return_annotation}{source[insert_at:]}"
    return source


class HomePlacement(ABC):
    """How the lifted declaration lands in `home`: inserted anew or replacing a stub."""

    @abstractmethod
    def replacement(
        self,
        snapshot: CodemodSourceSnapshot,
        home: OverlapClass,
        first: RestatedDeclarations,
        documentation: KeptDocumentation,
        annotation_plan: HeaderAnnotationPlan = HeaderAnnotationPlan(),
    ) -> SourceTextSpanReplacement:
        raise NotImplementedError

    def lifted_statements_for_imports(
        self,
        home: OverlapClass,
        first: RestatedDeclarations,
        annotation_plan: HeaderAnnotationPlan,
    ) -> tuple[ast.stmt, ...]:
        del home
        return annotation_plan.rewritten_statements(
            first.statements, strip_typing_self=True
        )

    def effective_extra_imports(
        self,
        home: OverlapClass,
        first: RestatedDeclarations,
        annotation_plan: HeaderAnnotationPlan,
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        del first
        return annotation_plan.extra_imports(home.file_path, rationale)

    @abstractmethod
    def obsolete_home_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        home: OverlapClass,
        lifted_statements: tuple[ast.stmt, ...],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        raise NotImplementedError


@dataclass(frozen=True)
class InsertIntoHome(HomePlacement):
    """Insert the lifted member into an intermediate ancestor that does not bind it yet."""

    def replacement(
        self,
        snapshot: CodemodSourceSnapshot,
        home: OverlapClass,
        first: RestatedDeclarations,
        documentation: KeptDocumentation,
        annotation_plan: HeaderAnnotationPlan = HeaderAnnotationPlan(),
    ) -> SourceTextSpanReplacement:
        home_source = snapshot.sources_by_file_path[home.file_path]
        body = ClassBodySourceAuthority(home.node, home_source)
        return body.declaration_block_replacement(
            annotation_plan.member_sources(snapshot, first, body.indentation, documentation)
        )

    def obsolete_home_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        home: OverlapClass,
        lifted_statements: tuple[ast.stmt, ...],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        del snapshot, home, lifted_statements, rationale
        return ()


@dataclass(frozen=True)
class ReplaceHomeStub(HomePlacement):
    """Replace an abstract hook or unvalued contract annotation on the declaring ancestor."""

    stub: ast.stmt

    def _preserves_ann_assign_stub(self, first: RestatedDeclarations) -> bool:
        return (
            isinstance(self.stub, ast.AnnAssign)
            and self.stub.value is None
            and isinstance(self.stub.target, ast.Name)
            and len(first.statements) == 1
            and isinstance(first.statements[0], ast.Assign)
            and len(first.statements[0].targets) == 1
            and isinstance(first.statements[0].targets[0], ast.Name)
            and first.statements[0].targets[0].id == self.stub.target.id
        )

    def _preserves_method_return_stub(
        self,
        home: OverlapClass,
        first: RestatedDeclarations,
        annotation_plan: HeaderAnnotationPlan,
    ) -> bool:
        if not (
            isinstance(self.stub, (ast.FunctionDef, ast.AsyncFunctionDef))
            and self.stub.returns is not None
            and len(first.statements) == 1
            and isinstance(first.statements[0], (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            return False
        stub_ret = ast.unparse(self.stub.returns)
        override_ret = dict(annotation_plan.overrides).get(RETURN_ANNOTATION_SLOT)
        if override_ret is not None:
            if _self_return_form(stub_ret, home.node.name) == override_ret:
                return False
            return override_ret != stub_ret
        stmt = first.statements[0]
        if stmt.returns is None:
            return True
        return ast.unparse(stmt.returns) != stub_ret

    def lifted_statements_for_imports(
        self,
        home: OverlapClass,
        first: RestatedDeclarations,
        annotation_plan: HeaderAnnotationPlan,
    ) -> tuple[ast.stmt, ...]:
        statements = super().lifted_statements_for_imports(home, first, annotation_plan)
        if not self._preserves_method_return_stub(home, first, annotation_plan):
            return statements
        stmt = statements[0]
        assert isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        copied = copy.copy(stmt)
        copied.returns = None
        return (copied,)

    def effective_extra_imports(
        self,
        home: OverlapClass,
        first: RestatedDeclarations,
        annotation_plan: HeaderAnnotationPlan,
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        if self._preserves_method_return_stub(home, first, annotation_plan):
            return ()
        return annotation_plan.extra_imports(home.file_path, rationale)

    def replacement(
        self,
        snapshot: CodemodSourceSnapshot,
        home: OverlapClass,
        first: RestatedDeclarations,
        documentation: KeptDocumentation,
        annotation_plan: HeaderAnnotationPlan = HeaderAnnotationPlan(),
    ) -> SourceTextSpanReplacement:
        home_source = snapshot.sources_by_file_path[home.file_path]
        body = ClassBodySourceAuthority(home.node, home_source)
        start, end = body.geometry.node_span_offsets(SourceNodeSpan(self.stub, Include))
        if self._preserves_method_return_stub(home, first, annotation_plan):
            assert isinstance(self.stub, (ast.FunctionDef, ast.AsyncFunctionDef))
            assert self.stub.returns is not None
            stmt = first.statements[0]
            assert isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            r_start, r_end = SourceTextGeometry(home_source).required_node_offsets(
                self.stub.returns
            )
            stub_ret_src = home_source[r_start:r_end]
            non_return = tuple(
                (slot, rep)
                for slot, rep in annotation_plan.overrides
                if slot != RETURN_ANNOTATION_SLOT
            )
            if stmt.returns is not None:
                effective_plan = HeaderAnnotationPlan(
                    overrides=(*non_return, (RETURN_ANNOTATION_SLOT, stub_ret_src)),
                    imports_typing_self=False,
                )
                member_sources = effective_plan.member_sources(
                    snapshot, first, body.indentation, documentation
                )
                rendered = "".join(text for text, _is_fn in member_sources)
            else:
                effective_plan = HeaderAnnotationPlan(
                    overrides=non_return,
                    imports_typing_self=False,
                )
                member_sources = effective_plan.member_sources(
                    snapshot, first, body.indentation, documentation
                )
                head, head_is_fn = member_sources[0]
                del head_is_fn
                patched_head = _insert_return_annotation_before_colon(head, stub_ret_src)
                extras = "".join(text for text, _is_fn in member_sources[1:])
                rendered = f"{patched_head}{extras}"
        else:
            member_sources = annotation_plan.member_sources(
                snapshot, first, body.indentation, documentation
            )
            rendered = self._rendered_replacement(
                home_source, body.indentation, first, member_sources
            )
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start,
            end_offset=end,
            replacement_source=rendered,
        )

    def _rendered_replacement(
        self,
        home_source: str,
        indentation: str,
        first: RestatedDeclarations,
        member_sources: tuple[tuple[str, bool], ...],
    ) -> str:
        # Preserve an unvalued contract annotation (e.g. `kind: ClassVar[type]`) when
        # replacing it with a plain assignment (`kind = Export`), so dataclass/type
        # checkers keep the ClassVar or declared type contract.
        if self._preserves_ann_assign_stub(first):
            assert isinstance(self.stub, ast.AnnAssign)
            assert isinstance(self.stub.target, ast.Name)
            assert isinstance(first.statements[0], ast.Assign)
            stub_line = home_source.splitlines(keepends=True)[self.stub.lineno - 1]
            newline = "\r\n" if stub_line.endswith("\r\n") else "\n"
            annotation = ast.unparse(self.stub.annotation)
            value = ast.unparse(first.statements[0].value)
            extras = "".join(text for text, _is_fn in member_sources[1:])
            return f"{indentation}{self.stub.target.id}: {annotation} = {value}{newline}{extras}"
        return "".join(text for text, _is_fn in member_sources)

    def obsolete_home_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        home: OverlapClass,
        lifted_statements: tuple[ast.stmt, ...],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        kept_nodes: list[ast.AST] = list(lifted_statements)
        if isinstance(self.stub, ast.AnnAssign) and self.stub.value is None:
            kept_nodes.append(self.stub.annotation)
        elif (
            isinstance(self.stub, (ast.FunctionDef, ast.AsyncFunctionDef))
            and self.stub.returns is not None
        ):
            kept_nodes.append(self.stub.returns)
        lifted_names = {
            node.id
            for statement in kept_nodes
            for node in ast.walk(statement)
            if isinstance(node, ast.Name)
        }
        dropped_loads = tuple(
            node
            for node in ast.walk(self.stub)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id not in lifted_names
        )
        if dropped_loads:
            return obsolete_import_edits(
                snapshot, home.file_path, dropped_loads, rationale
            )
        return ()


@dataclass(frozen=True)
class SiblingOverrideMove(ABC):
    """Proved state shared by lifting onto an existing home or a new intermediate base."""

    candidate: SiblingOverrideCandidate
    children: tuple[OverlapClass, ...]
    restated: tuple[RestatedDeclarations, ...]
    lifted_index: int
    annotation_plan: HeaderAnnotationPlan

    @property
    def lifted_restatement(self) -> RestatedDeclarations:
        return self.restated[self.lifted_index]

    @staticmethod
    def select_lifted_choice(
        snapshot: CodemodSourceSnapshot,
        children: tuple[OverlapClass, ...],
        restated: tuple[RestatedDeclarations, ...],
        destination: OverlapClass,
        member_name: str,
    ) -> tuple[int, HeaderAnnotationPlan]:
        """Choose which sibling's source statement moves onto the shared ancestor and
        any sound header annotation alignment (`Self` return or contravariant parameter
        supertype). Refuse when siblings declare incompatible annotations on the same slot.
        """

        annotations_by_index = [
            method_header_annotations(restatement.statements[0])
            if len(restatement.statements) == 1
            else {}
            for restatement in restated
        ]
        annotation_plan = HeaderAnnotationPlan.for_siblings(
            snapshot, children, annotations_by_index, destination, member_name
        )
        override_map = dict(annotation_plan.overrides)
        candidate_indices = sorted(
            range(len(children)),
            key=lambda index: (
                -int(all(slot in annotations_by_index[index] for slot in override_map)),
                -sum(
                    1
                    for slot, replacement in override_map.items()
                    if annotations_by_index[index].get(slot) == replacement
                ),
                -len(annotations_by_index[index]),
                index,
            ),
        )
        first_error: NeedsInput | None = None
        for index in candidate_indices:
            try:
                annotation_plan.require_renderable(restated[index].statements)
                checked_statements = annotation_plan.rewritten_statements(
                    restated[index].statements, strip_typing_self=True
                )
                movable_members(
                    ClassMemberMoveProofContext.between(
                        snapshot, children[index], destination
                    ),
                    children[index],
                    checked_statements,
                )
            except NeedsInput as error:
                if first_error is None:
                    first_error = error
                continue
            return index, annotation_plan
        assert first_error is not None
        raise first_error


@dataclass(frozen=True)
class SiblingOverrideLift(SiblingOverrideMove):
    """A sibling override proved safe to lift onto its shared ancestor `home`."""

    home: OverlapClass
    placement: HomePlacement

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        home_target,
        member_name: str,
    ) -> SiblingOverrideLift:
        home = OverlapClass.require(snapshot, home_target)
        if member_name.startswith("__") and member_name.endswith("__"):
            raise NeedsInput(
                f"`{home.qualname}.{member_name}` is a dunder member, which class creation "
                "and decorators treat by name: NRA needs a proof that lifting it leaves "
                "each class unchanged",
                NeededInput.PROOF,
            )
        verdicts = snapshot.class_overlap_verdicts
        matches = [
            candidate
            for candidate in sibling_override_candidates(verdicts)
            if candidate.home is not None
            and candidate.home.symbol == home.symbol
            and candidate.name == member_name
        ]
        if len(matches) != 1:
            raise NeedsInput(
                f"expected one sibling-override group for `{home.qualname}.{member_name}`, "
                f"found {len(matches)}",
                NeededInput.SOURCE_CHANGE,
            )
        (candidate,) = matches
        if candidate.unordered:
            raise NeedsInput(
                f"lookup order of {', '.join(f'`{name}`' for name in candidate.unordered)} "
                "is not proved (a base has no source the scan reads)",
                NeededInput.PROOF,
            )
        home_ancestry = require_static_c3(snapshot, home.facts)
        children = tuple(
            OverlapClass.for_symbol(snapshot, indexed.symbol)
            for indexed, _line in candidate.answering
        )
        for child in children:
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                child.file_path, home.file_path
            ):
                raise NeedsInput(
                    f"test-module subclass `{child.qualname}` in {child.file_path} cannot lift "
                    f"`{member_name}` onto production class `{home.qualname}` in {home.file_path}",
                    NeededInput.SOURCE_CHANGE,
                )
        restated = tuple(
            RestatedDeclarations.require(snapshot, children[0], child, (member_name,))
            for child in children
        )
        lifted_index, annotation_plan = cls.select_lifted_choice(
            snapshot, children, restated, home, member_name
        )
        first = restated[lifted_index]
        first.require_no_owner_bound_values(snapshot)
        placement = cls._require_home_placement(
            snapshot, verdicts, candidate, home, member_name
        )
        cls._require_mro_and_descendants_safe(
            snapshot,
            verdicts,
            candidate,
            home,
            children,
            member_name,
            lifted_is_property=any(
                _is_property_statement(statement) for statement in first.statements
            ),
        )
        names = frozenset((member_name,))
        for child, restatement in zip(children, restated):
            ancestry = require_static_c3(snapshot, child.facts)
            order = verdicts.linearized(child.symbol)
            proof = MemberDeletionCreationProof(
                snapshot,
                child.facts,
                ancestry,
                f"`{child.qualname}.{member_name}`",
                names,
                frozenset(),
                MroWalk(order, order, child.symbol, names),
            )
            for statement in restatement.statements:
                RestatedOverrideDeletion.require_once_per_class(proof, child, statement)
            RestatedOverrideDeletion.require_plain_decorators(proof, child)
            proof.require_unchanged()
            NamespaceReaders(snapshot).require_unread(
                child.facts, names, preserved_on_ancestor=names
            )
        home_order = verdicts.linearized(home.symbol)
        home_proof = MemberDeletionCreationProof(
            snapshot,
            home.facts,
            home_ancestry,
            f"`{home.qualname}.{member_name}`",
            names,
            frozenset(),
            MroWalk(home_order, home_order, home.symbol, names),
        )
        RestatedOverrideDeletion.require_plain_decorators(home_proof, home)
        home_proof.require_unchanged()
        if (
            isinstance(placement, ReplaceHomeStub)
            and member_name in home.facts.abstract_method_names
        ):
            cls._require_home_abstractness_preserved_for_creation(
                verdicts, home, home_order, member_name, home_proof
            )
        NamespaceReaders(snapshot).require_unread(home.facts, names)
        return cls(
            candidate=candidate,
            children=children,
            restated=restated,
            lifted_index=lifted_index,
            annotation_plan=annotation_plan,
            home=home,
            placement=placement,
        )

    @staticmethod
    def _require_home_abstractness_preserved_for_creation(
        verdicts: ClassOverlapVerdicts,
        home: OverlapClass,
        home_order: tuple[str, ...],
        member_name: str,
        home_proof: MemberDeletionCreationProof,
    ) -> None:
        """Replacing an `@abstractmethod` on `home` with a concrete method drops
        `member_name` from `home.__abstractmethods__`. If no other unimplemented
        abstract method remains, `inspect.isabstract(home)` flips from True to False,
        changing `AutoRegisterMeta` registration and any creation hook reading
        `__abstractmethods__` or `isabstract`."""

        remaining_abstract: set[str] = set()
        for symbol in reversed(home_order):
            indexed = verdicts.ancestor(symbol)
            if indexed is None:
                continue
            declared = (
                frozenset(decl.name for decl in indexed.body_declarations)
                | frozenset(decl.name for decl in indexed.direct_member_declarations)
                | frozenset(indexed.method_names)
            )
            abstract_names = frozenset(indexed.abstract_method_names)
            remaining_abstract -= declared - abstract_names
            if symbol == home.symbol:
                remaining_abstract.discard(member_name)
                remaining_abstract |= abstract_names - {member_name}
            else:
                remaining_abstract |= abstract_names
        if remaining_abstract:
            return
        _, models = home_proof._walk_metaclasses(home_proof.metaclasses())
        if AUTO_REGISTER_META in models or ABSTRACT_HOOKS_META in models:
            raise NeedsInput(
                f"replacing `@abstractmethod` `{home.qualname}.{member_name}` makes "
                f"`{home.qualname}` concrete, changing registration under `{AUTO_REGISTER_META}`",
                NeededInput.PROOF,
            )
        for code, _roles in home_proof.creation_code():
            for node in ast.walk(code.node):
                match node:
                    case (
                        ast.Constant(value="__abstractmethods__")
                        | ast.Attribute(attr="__abstractmethods__" | "isabstract")
                        | ast.Name(id="isabstract")
                    ):
                        owner_name = code.owner.qualname if code.owner is not None else "creation"
                        raise NeedsInput(
                            f"replacing `@abstractmethod` `{home.qualname}.{member_name}` makes "
                            f"`{home.qualname}` concrete, which `{owner_name}` reads",
                            NeededInput.PROOF,
                        )

    @classmethod
    def _require_home_placement(
        cls,
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        candidate: SiblingOverrideCandidate,
        home: OverlapClass,
        member_name: str,
    ) -> HomePlacement:
        if home.symbol != candidate.declaring.symbol:
            if member_name in home.bound_names:
                raise NeedsInput(
                    f"`{home.qualname}` already binds `{member_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            if not candidate.unanswered:
                cls._require_home_not_directly_used(snapshot, candidate, home, member_name)
            return InsertIntoHome()
        statements = [
            statement
            for statement in home.node.body
            if member_name in declared_names(statement)
        ]
        if len(statements) != 1:
            raise NeedsInput(
                f"`{home.qualname}` binds `{member_name}` in {len(statements)} statements, not one",
                NeededInput.PROOF,
            )
        (stub,) = statements
        if member_name in home.facts.abstract_method_names and isinstance(
            stub, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            return ReplaceHomeStub(stub)
        if isinstance(stub, ast.AnnAssign) and not optional_values(stub):
            if (
                home.facts.dataclass_declaration.generates_construction
                and not _is_classvar_annotation(stub.annotation)
            ):
                raise NeedsInput(
                    f"`{home.qualname}.{member_name}` is a dataclass field, not an abstract contract",
                    NeededInput.PROOF,
                )
            return ReplaceHomeStub(stub)
        if isinstance(stub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign)):
            if (
                isinstance(stub, ast.AnnAssign)
                and home.facts.dataclass_declaration.generates_construction
                and not _is_classvar_annotation(stub.annotation)
            ):
                raise NeedsInput(
                    f"`{home.qualname}.{member_name}` is a dataclass field, not an abstract contract",
                    NeededInput.PROOF,
                )
            cls._require_home_not_directly_used(
                snapshot, candidate, home, member_name, allow_abstract_home=False
            )
            cls._require_no_super_calls_on_member(snapshot, verdicts, home, member_name)
            return ReplaceHomeStub(stub)
        raise NeedsInput(
            f"`{home.qualname}.{member_name}` is a concrete declaration; NRA needs a proof "
            "that replacing it leaves every consumer unchanged",
            NeededInput.PROOF,
        )

    @staticmethod
    def _require_home_not_directly_used(
        snapshot: CodemodSourceSnapshot,
        candidate: SiblingOverrideCandidate,
        home: OverlapClass,
        member_name: str,
        *,
        allow_abstract_home: bool = True,
    ) -> None:
        """When `declaring.name` is concrete, lifting a different answer onto `home`
        is only safe if `home` itself is never instantiated or read directly for the
        old default."""

        if allow_abstract_home and home.facts.abstract_method_names:
            return
        allowed_roles = frozenset((ClassReferenceRole.TYPE_TEST,))
        for site in ClassReferenceSites(snapshot, frozenset((home.symbol,))).sites:
            if site.is_base or site.is_annotation or site.role in allowed_roles:
                continue
            raise NeedsInput(
                f"{site.source.file_path}:{site.node.lineno} uses `{home.qualname}` directly, "
                f"which currently inherits `{candidate.declaring.qualname}.{member_name}`",
                NeededInput.OWNER_PICK,
            )

    @staticmethod
    def _require_no_super_calls_on_member(
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        home: OverlapClass,
        member_name: str,
    ) -> None:
        """Replacing a concrete declaration on `home` is unsafe if any descendant
        reaches the old default through `super().<member_name>`."""

        for desc_symbol in verdicts.class_index.descendant_symbols(home.symbol):
            desc = OverlapClass.for_symbol(snapshot, desc_symbol)
            for node in ast.walk(desc.node):
                match node:
                    case ast.Attribute(
                        attr=attr,
                        value=ast.Call(func=ast.Name(id="super")),
                    ) if attr == member_name:
                        raise NeedsInput(
                            f"{desc.file_path}:{node.lineno} calls `super().{member_name}` "
                            f"in `{desc.qualname}`, which reads `{home.qualname}.{member_name}`",
                            NeededInput.PROOF,
                        )

    @classmethod
    def _require_mro_and_descendants_safe(
        cls,
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        candidate: SiblingOverrideCandidate,
        home: OverlapClass,
        children: tuple[OverlapClass, ...],
        member_name: str,
        *,
        lifted_is_property: bool,
    ) -> None:
        answering_symbols = frozenset(child.symbol for child in children)
        for child in children:
            order = verdicts.linearized(child.symbol)
            if home.symbol not in order:
                raise NeedsInput(
                    f"`{home.qualname}` is not in `{child.qualname}`'s MRO",
                    NeededInput.PROOF,
                )
            between = order[1 : order.index(home.symbol)]
            intervening = next_binder(verdicts, between, member_name)
            if intervening is not None:
                raise NeedsInput(
                    f"`{intervening}` binds `{member_name}` between `{child.qualname}` "
                    f"and `{home.qualname}`",
                    NeededInput.PROOF,
                )
        class_index = verdicts.class_index
        bodies = verdicts.bodies
        for desc_symbol in class_index.descendant_symbols(home.symbol):
            if desc_symbol in answering_symbols:
                continue
            desc = OverlapClass.for_symbol(snapshot, desc_symbol)
            require_static_c3(snapshot, desc.facts)
            order = verdicts.linearized(desc_symbol)
            if home.symbol not in order:
                continue
            before_home = order[: order.index(home.symbol)]
            if any(symbol in answering_symbols for symbol in before_home):
                continue
            binder = next_binder(verdicts, before_home, member_name)
            if binder is None:
                if _remains_abstract_after_lift(verdicts, order, member_name):
                    continue
                raise NeedsInput(
                    f"`{desc.qualname}` inherits from `{home.qualname}` without overriding "
                    f"`{member_name}`",
                    NeededInput.PROOF,
                )
            binder_decl = bodies.declarations_of(binder).get(member_name)
            if lifted_is_property and binder_decl is not None and binder_decl.kind.is_field:
                raise NeedsInput(
                    f"`{desc.qualname}` binds `{member_name}` as a dataclass field, which "
                    f"a property on `{home.qualname}` would shadow",
                    NeededInput.PROOF,
                )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        home = self.home
        first = self.lifted_restatement
        documentation = KeptDocumentation(self.children, first.deleted_names)
        rationale = documentation.rationale(rationale)
        home_source = snapshot.sources_by_file_path[home.file_path]
        body = ClassBodySourceAuthority(home.node, home_source)
        home_replacement = self.placement.replacement(
            snapshot, home, first, documentation, self.annotation_plan
        )
        home_edits: list[NominalSourceEdit] = [
            *body.geometry.physical_edits(
                file_path=home.file_path,
                replacements=(home_replacement,),
                rationale=rationale,
            ),
            *required_name_imports(
                snapshot,
                self.placement.lifted_statements_for_imports(
                    home, first, self.annotation_plan
                ),
                first.restating,
                home,
                rationale,
            ),
            *self.placement.effective_extra_imports(
                home, first, self.annotation_plan, rationale
            ),
            *self.placement.obsolete_home_edits(
                snapshot,
                home,
                self.annotation_plan.rewritten_statements(first.statements),
                rationale,
            ),
        ]
        for restatement in self.restated:
            child = restatement.restating
            deletion = StatementDeletionSource(
                source=snapshot.sources_by_file_path[child.file_path],
                node=child.node,
                file_path=child.file_path,
            )
            home_edits.extend(
                deletion.physical_edits(
                    file_path=child.file_path,
                    replacements=deletion.replacements_for_statements(
                        restatement.written_statements
                    ),
                    rationale=rationale,
                )
            )
            if child.file_path != home.file_path:
                home_edits.extend(
                    obsolete_import_edits(
                        snapshot, child.file_path, restatement.statements, rationale
                    )
                )
        return tuple(home_edits)

    def rationale(self) -> str:
        siblings = ", ".join(f"`{child.qualname}`" for child in self.children)
        return (
            f"Lifts `{self.candidate.name}` onto `{self.home.qualname}` and deletes "
            f"the identical sibling copies from {siblings}."
        )


@dataclass(frozen=True, kw_only=True)
class LiftSiblingOverrideOperation(RepositorySourceReprovedOperation):
    """Lift one identically overridden member onto the shared ancestor that owns it
    and delete the sibling copies."""

    member_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        if not self.member_name.isidentifier() or keyword_module.iskeyword(
            self.member_name
        ):
            raise ValueError("member_name must be a Python identifier")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        lift = SiblingOverrideLift.proved(snapshot, self.target, self.member_name)
        return lift.edits(snapshot, self.rationale_text(lift.rationale()))


def _c3_merge(sequences: list[list[str]]) -> tuple[str, ...] | None:
    """Python C3 linearization merge; returns None if no consistent MRO exists."""

    pending = [list(seq) for seq in sequences if seq]
    result: list[str] = []
    while pending:
        head = next(
            (
                seq[0]
                for seq in pending
                if all(seq[0] not in other[1:] for other in pending)
            ),
            None,
        )
        if head is None:
            return None
        result.append(head)
        pending = [
            seq[1:] if seq[0] == head else seq
            for seq in pending
            if len(seq) > 1 or seq[0] != head
        ]
    return tuple(result)


def _module_top_level_bound_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for statement in module.body:
        match statement:
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(
                name=name
            ):
                names.add(name)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    bound = next(iter(alias_names(alias)), alias.name)
                    names.add(bound.split(".")[0])
            case ast.Assign(targets=targets):
                for target in targets:
                    for node in ast.walk(target):
                        if isinstance(node, ast.Name):
                            names.add(node.id)
            case ast.AnnAssign(target=ast.Name(id=name)):
                names.add(name)
    return frozenset(names)


def _is_abstract_method_def(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for dec in stmt.decorator_list:
        match dec:
            case ast.Name(id="abstractmethod") | ast.Attribute(attr="abstractmethod"):
                return True
    return False


def _unimplemented_abstract_methods(
    snapshot: CodemodSourceSnapshot,
    parent: OverlapClass,
    order: tuple[str, ...],
    moved_members: frozenset[str],
) -> frozenset[str]:
    """Abstract method names on `parent`'s MRO still abstract on an intermediate
    inheriting `parent` and defining `moved_members`."""

    index = snapshot.class_overlap_verdicts.class_index
    abstract: set[str] = set()
    implemented: set[str] = set(moved_members)
    for symbol in reversed(order):
        if index.class_for(symbol) is None:
            continue
        ancestor = (
            parent
            if symbol == parent.symbol
            else OverlapClass.for_symbol(snapshot, symbol)
        )
        for stmt in ancestor.node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_abstract_method_def(stmt):
                    abstract.add(stmt.name)
                else:
                    abstract.discard(stmt.name)
                    implemented.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        abstract.discard(target.id)
                        implemented.add(target.id)
    return frozenset(abstract - implemented)


class _ConstantNoneOrBoolProbe(ShallowAstNodeProbe):
    """Classify an expression as literal `None`, a literal `bool`, or other."""

    def __init__(self) -> None:
        self.is_none = False
        self._bool_value: bool | None = None

    def visit_Constant(self, node: ast.Constant) -> None:
        val = node.value
        if val is None:
            self.is_none = True
        elif isinstance(val, bool):
            self._bool_value = val

    @classmethod
    def bool_value_of(cls, expr: ast.expr) -> bool | None:
        probe = cls()
        probe.visit(expr)
        return probe._bool_value


def _is_none_literal(expr: ast.AST) -> bool:
    probe = _ConstantNoneOrBoolProbe()
    probe.visit(expr)
    return probe.is_none


def _call_arg_expr(
    call_node: ast.Call,
    keywords: CallKeywords,
    *,
    name: str,
    position: int,
) -> ast.expr | None:
    for entry in keywords.named:
        if entry.name == name:
            return entry.value
    if len(call_node.args) > position:
        return call_node.args[position]
    return None


def _parse_registry_descriptor_call(
    snapshot: CodemodSourceSnapshot,
    ancestor: OverlapClass,
    call: ast.expr,
    *,
    expected_callee: str,
    key_pos: int,
    skip_pos: int,
    default_skip: bool,
    extractor_pos: int = -1,
) -> tuple[bool, str | None, bool] | None:
    """Parse `RegistryConfig(...)` or `RegistryFamily(...)` into `(skip_if_no_key, key_attribute, has_extractor)`."""

    ancestor_mod = snapshot.parsed_module_for_source_path(ancestor.file_path)
    resolved = resolve_module_call_expr(snapshot, ancestor_mod, call)
    if resolved is None:
        return None
    call_node, parsed_mod = resolved
    if ExpressionReference.decoded(call_node.func).terminal_name != expected_callee:
        return None
    keywords = CallKeywords.of(call_node.keywords)
    if keywords.splats:
        return None
    key_expr = _call_arg_expr(
        call_node, keywords, name="key_attribute", position=key_pos
    )
    key_attr = (
        resolve_constant_str_expr(snapshot, parsed_mod, key_expr)
        if key_expr is not None
        else None
    )
    skip_expr = _call_arg_expr(
        call_node, keywords, name="skip_if_no_key", position=skip_pos
    )
    if skip_expr is None:
        skip_flag = default_skip
    else:
        parsed_bool = _ConstantNoneOrBoolProbe.bool_value_of(skip_expr)
        if parsed_bool is None:
            return None
        skip_flag = parsed_bool
    has_extractor = False
    if extractor_pos >= 0:
        extractor_expr = _call_arg_expr(
            call_node, keywords, name="key_extractor", position=extractor_pos
        )
        has_extractor = extractor_expr is not None and not _is_none_literal(
            extractor_expr
        )
    return (skip_flag, key_attr, has_extractor)


def _parse_registry_config_call(
    snapshot: CodemodSourceSnapshot,
    ancestor: OverlapClass,
    call: ast.expr,
) -> tuple[bool, str | None, bool] | None:
    """Parse `RegistryConfig(...)` (inline or single-assigned module global) into
    `(skip_if_no_key, key_attribute, has_extractor)`."""

    return _parse_registry_descriptor_call(
        snapshot,
        ancestor,
        call,
        expected_callee="RegistryConfig",
        key_pos=1,
        skip_pos=3,
        default_skip=False,
        extractor_pos=2,
    )


def _parse_registry_family_call(
    snapshot: CodemodSourceSnapshot,
    ancestor: OverlapClass,
    call: ast.expr,
) -> tuple[bool, str | None] | None:
    """Parse `RegistryFamily(...)` (inline or single-assigned module global) into
    `(skip_if_no_key, key_attribute)`."""

    parsed = _parse_registry_descriptor_call(
        snapshot,
        ancestor,
        call,
        expected_callee="RegistryFamily",
        key_pos=0,
        skip_pos=1,
        default_skip=True,
    )
    return None if parsed is None else (parsed[0], parsed[1])


@dataclass
class _AutoRegisterScanState:
    """Accumulated `AutoRegisterMeta` configuration across an ancestor chain."""

    skip_if_no_key: bool | None = None
    registry_key: str | None = None

    def needs_skip(self) -> bool:
        return self.skip_if_no_key is None

    def needs_key(self) -> bool:
        return self.registry_key is None

    def record_skip(self, skip: bool) -> None:
        if self.skip_if_no_key is None:
            self.skip_if_no_key = skip

    def record_key(self, key: str) -> None:
        if self.registry_key is None:
            self.registry_key = key

    def resolved_registry_key(self) -> str | None:
        return self.registry_key if self.skip_if_no_key is True else None

    def inspect_ancestor(
        self,
        snapshot: CodemodSourceSnapshot,
        ancestor: OverlapClass,
        *,
        keyword_registry_key_params: frozenset[str] = frozenset(),
        flag_registry_key_exprs: Mapping[str, tuple[OverlapClass, ast.expr]] = {},
    ) -> bool:
        """Apply one ancestor's direct `AutoRegisterMeta` settings; False if disqualified."""

        attrs = _AutoRegisterClassAttributes.from_class_node(ancestor.node)
        return attrs.apply_to(
            self,
            snapshot,
            ancestor,
            keyword_registry_key_params=keyword_registry_key_params,
            flag_registry_key_exprs=flag_registry_key_exprs,
        )


@dataclass
class _AutoRegisterClassAttributes:
    """Direct `AutoRegisterMeta` configuration attributes assigned on one class body."""

    key_extractor: ast.expr | None = None
    registry_config: ast.expr | None = None
    registry_family: ast.expr | None = None
    skip_if_no_key: ast.expr | None = None
    registry_key: ast.expr | None = None

    @classmethod
    def from_class_node(cls, class_node: ast.ClassDef) -> _AutoRegisterClassAttributes:
        attrs = cls()
        for name, value in _direct_class_assignments(class_node).items():
            _AutoRegisterAttrSlot.record(attrs, name, value)
        return attrs

    def apply_to(
        self,
        state: _AutoRegisterScanState,
        snapshot: CodemodSourceSnapshot,
        ancestor: OverlapClass,
        *,
        keyword_registry_key_params: frozenset[str] = frozenset(),
        flag_registry_key_exprs: Mapping[str, tuple[OverlapClass, ast.expr]] = {},
    ) -> bool:
        """Apply this ancestor's direct `AutoRegisterMeta` settings to `state`."""

        if self.key_extractor is not None and not _is_none_literal(self.key_extractor):
            return False

        # 1. `registry_config=RegistryConfig(...)` keyword or `__registry_config__ = RegistryConfig(...)`
        config_exprs = [
            kw.value for kw in ancestor.node.keywords if kw.arg == "registry_config"
        ]
        if self.registry_config is not None:
            config_exprs.append(self.registry_config)
        for cfg_expr in config_exprs:
            parsed_cfg = _parse_registry_config_call(snapshot, ancestor, cfg_expr)
            if parsed_cfg is None:
                return False
            cfg_skip, cfg_key, has_extractor = parsed_cfg
            if has_extractor:
                return False
            state.record_skip(cfg_skip)
            if cfg_key is not None:
                state.record_key(cfg_key)

        # 2. `__registry_family__ = RegistryFamily(...)`
        if self.registry_family is not None:
            parsed_fam = _parse_registry_family_call(
                snapshot, ancestor, self.registry_family
            )
            if parsed_fam is None:
                return False
            fam_skip, fam_key = parsed_fam
            state.record_skip(fam_skip)
            if fam_key is not None:
                state.record_key(fam_key)

        # 3. Direct `__skip_if_no_key__` / `__registry_key__` class attributes
        if state.needs_skip() and self.skip_if_no_key is not None:
            match self.skip_if_no_key:
                case ast.Constant(value=bool() as flag):
                    state.record_skip(flag)
                case _:
                    return False
        if state.needs_key() and self.registry_key is not None:
            parsed_mod = snapshot.parsed_module_for_source_path(ancestor.file_path)
            resolved_key = resolve_constant_str_expr(
                snapshot, parsed_mod, self.registry_key
            )
            if resolved_key is None:
                return False
            state.record_key(resolved_key)

        # 4. Class creation keywords that an ancestor's `__init_subclass__` binds to `__registry_key__`
        if state.needs_key() and (keyword_registry_key_params or flag_registry_key_exprs):
            parsed_mod = snapshot.parsed_module_for_source_path(ancestor.file_path)
            for kw in ancestor.node.keywords:
                if kw.arg is None:
                    continue
                if kw.arg in keyword_registry_key_params:
                    resolved_key = resolve_constant_str_expr(snapshot, parsed_mod, kw.value)
                    if resolved_key is not None:
                        state.record_key(resolved_key)
                        break
                elif (
                    kw.arg in flag_registry_key_exprs
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    owner_ancestor, key_expr = flag_registry_key_exprs[kw.arg]
                    owner_mod = snapshot.parsed_module_for_source_path(owner_ancestor.file_path)
                    resolved_key = resolve_constant_str_expr(snapshot, owner_mod, key_expr)
                    if resolved_key is not None:
                        state.record_key(resolved_key)
                        break

        return True


class _AutoRegisterAttrSlot(Family, ABC, root=True, affix="AttrSlot"):
    """One direct `AutoRegisterMeta` class attribute slot."""

    @classmethod
    @abstractmethod
    def assign(cls, target: _AutoRegisterClassAttributes, value: ast.expr) -> None:
        raise NotImplementedError

    @classmethod
    def record(
        cls, target: _AutoRegisterClassAttributes, name: str, value: ast.expr
    ) -> None:
        try:
            slot = cls.decode(name)
        except LookupError:
            return
        slot.assign(target, value)


class _KeyExtractorAttrSlot(_AutoRegisterAttrSlot, name="__key_extractor__"):
    @classmethod
    def assign(cls, target: _AutoRegisterClassAttributes, value: ast.expr) -> None:
        target.key_extractor = value


class _RegistryConfigAttrSlot(_AutoRegisterAttrSlot, name="__registry_config__"):
    @classmethod
    def assign(cls, target: _AutoRegisterClassAttributes, value: ast.expr) -> None:
        target.registry_config = value


class _RegistryFamilyAttrSlot(_AutoRegisterAttrSlot, name="__registry_family__"):
    @classmethod
    def assign(cls, target: _AutoRegisterClassAttributes, value: ast.expr) -> None:
        target.registry_family = value


class _SkipIfNoKeyAttrSlot(_AutoRegisterAttrSlot, name="__skip_if_no_key__"):
    @classmethod
    def assign(cls, target: _AutoRegisterClassAttributes, value: ast.expr) -> None:
        target.skip_if_no_key = value


class _RegistryKeyAttrSlot(_AutoRegisterAttrSlot, name="__registry_key__"):
    @classmethod
    def assign(cls, target: _AutoRegisterClassAttributes, value: ast.expr) -> None:
        target.registry_key = value


def _init_subclass_registry_key_bindings(
    ancestors: Sequence[OverlapClass],
) -> tuple[frozenset[str], dict[str, tuple[OverlapClass, ast.expr]]]:
    """Find class creation keywords that an ancestor's `__init_subclass__` assigns
    to `cls.__registry_key__` (directly, as `cls.__registry_key__ = registry_key`,
    or under a boolean gate, as `if registry_family: cls.__registry_key__ = ...`)."""

    dynamic_params: set[str] = set()
    flag_exprs: dict[str, tuple[OverlapClass, ast.expr]] = {}
    for ancestor in ancestors:
        hook = next(
            (
                stmt
                for stmt in ancestor.node.body
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init_subclass__"
            ),
            None,
        )
        if hook is None or not hook.args.args:
            continue
        cls_param = hook.args.args[0].arg
        kw_params = {arg.arg for arg in (*hook.args.args[1:], *hook.args.kwonlyargs)}

        def _scan_body(
            statements: Sequence[ast.stmt], gate_param: str | None = None
        ) -> None:
            for stmt in statements:
                match stmt:
                    case ast.Assign(
                        targets=[
                            ast.Attribute(
                                value=ast.Name(id=recv), attr="__registry_key__"
                            )
                        ],
                        value=ast.Name(id=rhs_name),
                    ) if recv == cls_param and rhs_name in kw_params:
                        dynamic_params.add(rhs_name)
                    case ast.Assign(
                        targets=[
                            ast.Attribute(
                                value=ast.Name(id=recv), attr="__registry_key__"
                            )
                        ],
                        value=rhs_expr,
                    ) if recv == cls_param and gate_param is not None:
                        flag_exprs.setdefault(gate_param, (ancestor, rhs_expr))
                    case ast.If(
                        test=ast.Compare(
                            left=ast.Name(id=tested),
                            ops=[ast.IsNot()],
                            comparators=[ast.Constant(value=None)],
                        ),
                        body=branch_body,
                    ) if tested in kw_params:
                        _scan_body(branch_body, gate_param)
                    case ast.If(
                        test=ast.Name(id=tested),
                        body=branch_body,
                    ) if tested in kw_params:
                        _scan_body(branch_body, tested)

        _scan_body(hook.body)
    return frozenset(dynamic_params), flag_exprs


def _autoregister_skips_unkeyed_intermediate(
    snapshot: CodemodSourceSnapshot,
    parent: OverlapClass,
    order: tuple[str, ...],
    moved_members: frozenset[str] = frozenset(),
) -> bool:
    """Whether `parent`'s `AutoRegisterMeta` family skips an unnamed intermediate.

    `AutoRegisterMeta.__new__` skips registration before touching the registry
    whenever (1) the created intermediate still has unimplemented
    `__abstractmethods__`, or (2) its `RegistryConfig` / `RegistryFamily` /
    `__skip_if_no_key__` sets `skip_if_no_key=True` with no `key_extractor` and
    its configured `key_attribute` is `None` (or unset / annotation-only) on
    `parent` and not moved.
    """

    if _unimplemented_abstract_methods(snapshot, parent, order, moved_members):
        return True

    index = snapshot.class_overlap_verdicts.class_index
    ancestors = tuple(
        parent if symbol == parent.symbol else OverlapClass.for_symbol(snapshot, symbol)
        for symbol in order
        if index.class_for(symbol) is not None
    )
    keyword_registry_key_params, flag_registry_key_exprs = (
        _init_subclass_registry_key_bindings(ancestors)
    )
    scan_state = _AutoRegisterScanState()
    for ancestor in ancestors:
        if not scan_state.inspect_ancestor(
            snapshot,
            ancestor,
            keyword_registry_key_params=keyword_registry_key_params,
            flag_registry_key_exprs=flag_registry_key_exprs,
        ):
            return False

    registry_key = scan_state.resolved_registry_key()
    if registry_key is None:
        return False
    if registry_key in moved_members:
        return False
    for ancestor in ancestors:
        assignments = _direct_class_assignments(ancestor.node)
        if (value := assignments.get(registry_key)) is not None:
            match value:
                case ast.Constant(value=None):
                    return True
                case _:
                    return False
    return True


def _creation_keywords_for_intermediate(
    snapshot: CodemodSourceSnapshot,
    parent: OverlapClass,
    *,
    moved_members: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Copy `declared_name=None`-style opt-out keywords from a registering parent."""

    keywords: list[str] = []
    for keyword in parent.node.keywords:
        match keyword:
            case ast.keyword(arg=str() as arg, value=ast.Constant(value=None)):
                keywords.append(arg)
    if keywords:
        return tuple(keywords)
    index = snapshot.class_overlap_verdicts.class_index
    verdicts = snapshot.class_overlap_verdicts
    order = verdicts.linearized(parent.symbol)
    for symbol in order:
        if symbol.rsplit(".", 1)[-1] == DeclaredFamily.__name__:
            return ("declared_name",)
        indexed = index.class_for(symbol)
        if indexed is None:
            continue
        if any(
            base.rsplit(".", 1)[-1] == DeclaredFamily.__name__
            for base in indexed.declared_base_names
        ):
            return ("declared_name",)
    for symbol in order:
        indexed = index.class_for(symbol)
        if indexed is None:
            continue
        if any(
            meta.rsplit(".", 1)[-1] == "AutoRegisterMeta"
            for meta in indexed.metaclass_names
        ):
            if _autoregister_skips_unkeyed_intermediate(
                snapshot, parent, order, moved_members=moved_members
            ):
                return ()
            raise NeedsInput(
                f"`{parent.qualname}` uses `AutoRegisterMeta` and declares no `None` "
                "creation keyword that keeps an unnamed intermediate out of the registry",
                NeededInput.PROOF,
            )
    return ()


def _is_super_init_subclass_call(statement: ast.stmt) -> bool:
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


def _init_subclass_default_falsy_params(
    hook: ast.FunctionDef,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(none_default_params, falsy_default_params)` of `__init_subclass__`
    that take `None` or `False` when a subclass passes no creation keywords."""

    none_defaults: set[str] = set()
    falsy_defaults: set[str] = set()
    pos_args = hook.args.args
    if hook.args.defaults:
        for arg, default in zip(
            pos_args[len(pos_args) - len(hook.args.defaults) :], hook.args.defaults
        ):
            if isinstance(default, ast.Constant):
                if default.value is None:
                    none_defaults.add(arg.arg)
                    falsy_defaults.add(arg.arg)
                elif default.value is False:
                    falsy_defaults.add(arg.arg)
    for arg, default in zip(hook.args.kwonlyargs, hook.args.kw_defaults):
        if isinstance(default, ast.Constant):
            if default.value is None:
                none_defaults.add(arg.arg)
                falsy_defaults.add(arg.arg)
            elif default.value is False:
                falsy_defaults.add(arg.arg)
    return frozenset(none_defaults), frozenset(falsy_defaults)


def _init_subclass_skips_indirect_intermediate(
    ancestor_node: ast.ClassDef,
    ancestor_name: str,
    *,
    is_direct_parent: bool,
) -> bool:
    """Whether `ancestor_node.__init_subclass__` is a proved no-op on a new intermediate subclass."""

    hook = next(
        (
            stmt
            for stmt in ancestor_node.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init_subclass__"
        ),
        None,
    )
    if hook is None:
        return True
    cls_param = hook.args.args[0].arg if hook.args.args else None
    none_defaults, falsy_defaults = _init_subclass_default_falsy_params(hook)
    for statement in hook.body:
        if _is_super_init_subclass_call(statement):
            continue
        match statement:
            case ast.If(
                test=ast.Compare(
                    left=ast.Name(id=param),
                    ops=[ast.IsNot()],
                    comparators=[ast.Constant(value=None)],
                ),
                orelse=[],
            ) if param in none_defaults:
                continue
            case ast.If(
                test=ast.Compare(
                    left=ast.Constant(value=None),
                    ops=[ast.IsNot()],
                    comparators=[ast.Name(id=param)],
                ),
                orelse=[],
            ) if param in none_defaults:
                continue
            case ast.If(
                test=ast.Name(id=param),
                orelse=[],
            ) if param in falsy_defaults:
                continue
        if is_direct_parent or cls_param is None:
            return False
        match statement:
            case ast.If(
                test=ast.Compare(
                    left=ast.Name(id=tested),
                    ops=[ast.In()],
                    comparators=[
                        ast.Attribute(value=ast.Name(id=param), attr="__bases__")
                    ],
                ),
                orelse=[],
            ) if tested == ancestor_name and param == cls_param:
                continue
            case _:
                return False
    return True


def _require_intermediate_init_subclass_safe(
    snapshot: CodemodSourceSnapshot,
    parent: OverlapClass,
    creation_keywords: tuple[str, ...],
) -> None:
    """Refuse inserting an unnamed intermediate subclass when an ancestor's custom
    `__init_subclass__` would run on it without an opt-out creation keyword."""

    if creation_keywords:
        return
    index = snapshot.class_overlap_verdicts.class_index
    verdicts = snapshot.class_overlap_verdicts
    order = verdicts.linearized(parent.symbol)
    for symbol in order:
        indexed = index.class_for(symbol)
        if indexed is None or "__init_subclass__" not in indexed.method_names:
            continue
        ancestor = (
            parent
            if symbol == parent.symbol
            else OverlapClass.for_symbol(snapshot, symbol)
        )
        if _init_subclass_skips_indirect_intermediate(
            ancestor.node,
            ancestor.qualname.rsplit(".", 1)[-1],
            is_direct_parent=(symbol == parent.symbol),
        ):
            continue
        raise NeedsInput(
            f"`{indexed.qualname}` declares `__init_subclass__` and `{parent.qualname}` "
            "declares no `None` creation keyword that keeps an unnamed intermediate out of it",
            NeededInput.PROOF,
        )


@dataclass(frozen=True)
class DirectSubclassReadIndex(ParsedModuleSetFact):
    """First `X.__subclasses__` attribute read per simple class name across the module set."""

    first_read_by_name: dict[str, tuple[str, int]]

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> DirectSubclassReadIndex:
        first_read: dict[str, tuple[str, int]] = {}
        for parsed_module in modules:
            if "__subclasses__" not in parsed_module.source:
                continue
            for node in ast.walk(parsed_module.module):
                match node:
                    case ast.Attribute(attr="__subclasses__", value=value):
                        name = ast.unparse(value).rsplit(".", 1)[-1]
                        first_read.setdefault(
                            name, (parsed_module.file_path, node.lineno)
                        )
        return cls(first_read)


def _require_no_direct_subclass_reads(
    snapshot: CodemodSourceSnapshot, parent_simple_name: str
) -> None:
    found = snapshot.module_set.fact(DirectSubclassReadIndex).first_read_by_name.get(
        parent_simple_name
    )
    if found is not None:
        path, lineno = found
        raise NeedsInput(
            f"`{parent_simple_name}.__subclasses__()` is read at "
            f"{path}:{lineno}, and rebasing the siblings moves them out of it",
            NeededInput.SOURCE_CHANGE,
        )


class ChildBaseRebase(ABC):
    """How one answering sibling inherits the newly extracted intermediate base."""

    replaces_parent: bool = False

    @abstractmethod
    def new_base_items(
        self,
        header: ClassHeaderSpanSourceAuthority,
        base_name: str,
    ) -> tuple[str, ...]:
        raise NotImplementedError

    @abstractmethod
    def replaced_base_nodes(self) -> tuple[ast.AST, ...]:
        raise NotImplementedError

    @abstractmethod
    def new_base_symbols(
        self,
        current_bases: tuple[str, ...],
        new_symbol: str,
    ) -> tuple[str, ...]:
        raise NotImplementedError

    def direct_base_spelling(self) -> str | None:
        return None

    def changed_direct_bases(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class ReplaceDirectBase(ChildBaseRebase):
    """This sibling directly lists `parent`: replace `parent` with `base_name`."""

    base_expr: ast.expr
    parent_symbol: str
    replaces_parent: bool = True

    def new_base_items(
        self,
        header: ClassHeaderSpanSourceAuthority,
        base_name: str,
    ) -> tuple[str, ...]:
        return tuple(
            base_name if base is self.base_expr else header.item_source_in(header.source, base)
            for base in header.node.bases
        )

    def replaced_base_nodes(self) -> tuple[ast.AST, ...]:
        return (self.base_expr,)

    def new_base_symbols(
        self,
        current_bases: tuple[str, ...],
        new_symbol: str,
    ) -> tuple[str, ...]:
        return tuple(
            new_symbol if symbol == self.parent_symbol else symbol
            for symbol in current_bases
        )

    def direct_base_spelling(self) -> str | None:
        return ast.unparse(self.base_expr)

    def changed_direct_bases(self) -> frozenset[str]:
        return frozenset((self.parent_symbol,))


@dataclass(frozen=True)
class PrependIntermediateBase(ChildBaseRebase):
    """This sibling inherits `parent` indirectly: prepend `base_name`."""

    def new_base_items(
        self,
        header: ClassHeaderSpanSourceAuthority,
        base_name: str,
    ) -> tuple[str, ...]:
        return (base_name, *(header.item_source_in(header.source, base) for base in header.node.bases))

    def replaced_base_nodes(self) -> tuple[ast.AST, ...]:
        return ()

    def new_base_symbols(
        self,
        current_bases: tuple[str, ...],
        new_symbol: str,
    ) -> tuple[str, ...]:
        return (new_symbol, *current_bases)


@dataclass(frozen=True)
class SiblingBaseRebase:
    """Per-sibling rebase plan onto the newly extracted intermediate base."""

    parent: OverlapClass
    children_rebases: tuple[ChildBaseRebase, ...]

    def new_base_items_for(
        self,
        child_index: int,
        header: ClassHeaderSpanSourceAuthority,
        base_name: str,
    ) -> tuple[str, ...]:
        return self.children_rebases[child_index].new_base_items(header, base_name)

    def replaced_base_nodes(self, child_index: int) -> tuple[ast.AST, ...]:
        return self.children_rebases[child_index].replaced_base_nodes()

    def new_base_symbols_for(
        self,
        child_index: int,
        child: OverlapClass,
        new_symbol: str,
        verdicts: ClassOverlapVerdicts,
    ) -> tuple[str, ...]:
        return self.children_rebases[child_index].new_base_symbols(
            verdicts.bases(child.symbol), new_symbol
        )

    def require_parent_safe(self, snapshot: CodemodSourceSnapshot) -> None:
        if any(child_rebase.replaces_parent for child_rebase in self.children_rebases):
            _require_no_direct_subclass_reads(snapshot, self.parent.facts.simple_name)

    def direct_base_spelling_for(self, child_index: int) -> str | None:
        return self.children_rebases[child_index].direct_base_spelling()

    def changed_direct_bases_for(self, child_index: int) -> frozenset[str]:
        return self.children_rebases[child_index].changed_direct_bases()

    def replaces_parent_for(self, child_index: int) -> bool:
        return self.children_rebases[child_index].replaces_parent


@dataclass(frozen=True)
class RebasedSiblingCopies:
    """Siblings' copies of one member, each deleted from a sibling whose bases take
    one shared base in the parent's place."""

    rebase: SiblingBaseRebase
    restated: tuple[RestatedDeclarations, ...]

    def require_deletable(
        self,
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        member_name: str,
    ) -> None:
        """Each rebased sibling's copy of `member_name` can go: class creation and every
        reader of its namespace see the same class once its bases are rebased."""

        names = frozenset((member_name,))
        for child_index, restatement in enumerate(self.restated):
            child = restatement.restating
            ancestry = require_static_c3(snapshot, child.facts)
            order = verdicts.linearized(child.symbol)
            proof = MemberDeletionCreationProof(
                snapshot,
                child.facts,
                ancestry,
                f"`{child.qualname}.{member_name}`",
                names,
                frozenset(),
                MroWalk(order, order, child.symbol, names),
                bases_modified=True,
                changed_direct_bases=self.rebase.changed_direct_bases_for(child_index),
                bases_only_replaced_in_place=self.rebase.replaces_parent_for(child_index),
            )
            for statement in restatement.statements:
                RestatedOverrideDeletion.require_once_per_class(proof, child, statement)
            RestatedOverrideDeletion.require_plain_decorators(proof, child)
            proof.require_unchanged()
            NamespaceReaders(snapshot).require_unread(
                child.facts, names, preserved_on_ancestor=names
            )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        base_file_path: str,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """Each sibling's header rebased onto `base_name` in the parent's place and its
        copy deleted, with the imports the copies and replaced bases leave unread in
        modules other than the base's own."""

        edits: list[NominalSourceEdit] = []
        deleted_by_file: defaultdict[str, list[ast.AST]] = defaultdict(list)
        for child_index, restatement in enumerate(self.restated):
            child = restatement.restating
            source = snapshot.sources_by_file_path[child.file_path]
            header = ClassHeaderSpanSourceAuthority(child.node, source)
            edits.extend(
                header.source_edits(
                    header.with_base_items(
                        self.rebase.new_base_items_for(child_index, header, base_name)
                    ),
                    file_path=child.file_path,
                    rationale=rationale,
                )
            )
            deletion = StatementDeletionSource(
                source=source,
                node=child.node,
                file_path=child.file_path,
            )
            edits.extend(
                deletion.physical_edits(
                    file_path=child.file_path,
                    replacements=deletion.replacements_for_statements(
                        restatement.written_statements
                    ),
                    rationale=rationale,
                )
            )
            if child.file_path != base_file_path:
                deleted_by_file[child.file_path].extend(restatement.statements)
                deleted_by_file[child.file_path].extend(
                    self.rebase.replaced_base_nodes(child_index)
                )
        for file_path, dropped in deleted_by_file.items():
            edits.extend(
                obsolete_import_edits(snapshot, file_path, tuple(dropped), rationale)
            )
        return tuple(edits)


def _base_imports_into_sibling_modules(
    snapshot: CodemodSourceSnapshot,
    base_file_path: str,
    base_name: str,
    children: tuple[OverlapClass, ...],
    rationale: str,
) -> tuple[ModuleImportMutation, ...]:
    """`base_name`, declared in `base_file_path`, imported into each sibling module
    other than that one."""

    sibling_paths = sorted(
        {child.file_path for child in children if child.file_path != base_file_path}
    )
    return tuple(
        ModuleImportMutation.from_source(
            file_path=sibling_path,
            import_source=snapshot.module_import_graph.required_import_source(
                importing_file_path=sibling_path,
                imported_file_path=base_file_path,
                imported_name=base_name,
            ),
            rationale=rationale,
        )
        for sibling_path in sibling_paths
    )


class NewBasePlacement(ABC):
    """Where the newly extracted intermediate base is declared."""

    @property
    @abstractmethod
    def file_path(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def anchor(self) -> OverlapClass:
        raise NotImplementedError

    @abstractmethod
    def _placement_lines(self) -> tuple[int, int]:
        """Return `(indentation_line, insertion_line)` (1-based) for the new base class."""
        raise NotImplementedError

    @abstractmethod
    def _wrap_class_lines(self, class_lines: tuple[str, ...]) -> tuple[str, ...]:
        """Wrap rendered class lines with separating blank lines for this placement."""
        raise NotImplementedError

    def insertion_edit(
        self,
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        parent_spelling: str,
        creation_keywords: tuple[str, ...],
        docstring: str,
        first: RestatedDeclarations,
        documentation: KeptDocumentation,
        rationale: str,
        annotation_plan: HeaderAnnotationPlan = HeaderAnnotationPlan(),
    ) -> SourceInsertion:
        source = snapshot.sources_by_file_path[self.file_path]
        lines = source.splitlines(keepends=True)
        indent_line, insertion_line = self._placement_lines()
        header = lines[indent_line - 1]
        indentation = header[: len(header) - len(header.lstrip())]
        class_lines = _rendered_class_lines(
            snapshot,
            indentation,
            base_name,
            parent_spelling,
            creation_keywords,
            docstring,
            first,
            documentation,
            annotation_plan,
        )
        return SourceInsertion(
            file_path=self.file_path,
            insertion_line=insertion_line,
            inserted_lines=self._wrap_class_lines(class_lines),
            rationale=rationale,
        )

    @abstractmethod
    def extra_imports(
        self,
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        parent: OverlapClass,
        children: tuple[OverlapClass, ...],
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        raise NotImplementedError


def _rendered_class_lines(
    snapshot: CodemodSourceSnapshot,
    indentation: str,
    base_name: str,
    parent_spelling: str,
    creation_keywords: tuple[str, ...],
    docstring: str,
    first: RestatedDeclarations,
    documentation: KeptDocumentation,
    annotation_plan: HeaderAnnotationPlan = HeaderAnnotationPlan(),
) -> tuple[str, ...]:
    member_indentation = indentation + "    "
    keywords = "".join(f", {keyword}=None" for keyword in creation_keywords)
    members: list[str] = []
    for member_text, is_fn in annotation_plan.member_sources(
        snapshot, first, member_indentation, documentation
    ):
        if is_fn and members:
            members.append("\n")
        members.append(member_text if member_text.endswith("\n") else member_text + "\n")
    return (
        f"{indentation}class {base_name}({parent_spelling}{keywords}):\n",
        f'{member_indentation}"""{docstring}"""\n\n',
        *members,
    )


@dataclass(frozen=True)
class SameModuleBeforeFirstSibling(NewBasePlacement):
    """Declare the new base right above the earliest sibling in their shared module."""

    first_sibling: OverlapClass

    @property
    def file_path(self) -> str:
        return self.first_sibling.file_path

    @property
    def anchor(self) -> OverlapClass:
        return self.first_sibling

    def _placement_lines(self) -> tuple[int, int]:
        first_line = statement_start_line(self.first_sibling.node)
        return first_line, first_line

    def _wrap_class_lines(self, class_lines: tuple[str, ...]) -> tuple[str, ...]:
        return (*class_lines, "\n\n")

    def extra_imports(
        self,
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        parent: OverlapClass,
        children: tuple[OverlapClass, ...],
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        del snapshot, base_name, parent, children, rationale
        return ()


@dataclass(frozen=True)
class SameModuleImportingParent(SameModuleBeforeFirstSibling):
    """Declare the new base above the earliest sibling and import `parent` there."""

    def extra_imports(
        self,
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        parent: OverlapClass,
        children: tuple[OverlapClass, ...],
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        del base_name, children
        return (
            ModuleImportMutation.from_source(
                file_path=self.file_path,
                import_source=snapshot.module_import_graph.required_import_source(
                    importing_file_path=self.file_path,
                    imported_file_path=parent.file_path,
                    imported_name=parent.facts.simple_name,
                ),
                rationale=rationale,
            ),
        )


@dataclass(frozen=True)
class ParentModuleAfterParent(NewBasePlacement):
    """Declare the new base right after `parent` in `parent`'s module and import it into
    each sibling module."""

    parent: OverlapClass

    @property
    def file_path(self) -> str:
        return self.parent.file_path

    @property
    def anchor(self) -> OverlapClass:
        return self.parent

    def _placement_lines(self) -> tuple[int, int]:
        end_line = self.parent.node.end_lineno or self.parent.node.lineno
        return self.parent.node.lineno, end_line + 1

    def _wrap_class_lines(self, class_lines: tuple[str, ...]) -> tuple[str, ...]:
        return ("\n\n", *class_lines)

    def extra_imports(
        self,
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        parent: OverlapClass,
        children: tuple[OverlapClass, ...],
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        del parent
        return _base_imports_into_sibling_modules(
            snapshot, self.file_path, base_name, children, rationale
        )


@dataclass(frozen=True)
class SiblingOverrideBaseExtraction(
    DeclaredIntermediateBaseMixin, SiblingOverrideMove
):
    """A partial-subset sibling override proved safe to lift into a new intermediate base."""

    rebase: SiblingBaseRebase
    placement: NewBasePlacement
    parent_spelling: str

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        declaring_target: SourceRewriteTarget,
        member_name: str,
        sibling_targets: tuple[SourceRewriteTarget, ...],
        base_name: str,
        docstring: str,
    ) -> SiblingOverrideBaseExtraction:
        cls._require_valid_pick(base_name, docstring)
        declaring = OverlapClass.require(snapshot, declaring_target)
        if member_name.startswith("__") and member_name.endswith("__"):
            raise NeedsInput(
                f"`{declaring.qualname}.{member_name}` is a dunder member, which class "
                "creation and decorators treat by name: NRA needs a proof that lifting "
                "it into a new base leaves each class unchanged",
                NeededInput.PROOF,
            )
        target_symbols = frozenset(
            OverlapClass.require(snapshot, target).symbol for target in sibling_targets
        )
        verdicts = snapshot.class_overlap_verdicts
        matches = [
            cand
            for cand in sibling_override_candidates(verdicts)
            if cand.declaring.symbol == declaring.symbol
            and cand.name == member_name
            and frozenset(indexed.symbol for indexed, _ in cand.answering)
            == target_symbols
        ]
        if len(matches) != 1:
            raise NeedsInput(
                f"expected one sibling-override group for `{declaring.qualname}.{member_name}`, "
                f"found {len(matches)}",
                NeededInput.SOURCE_CHANGE,
            )
        (candidate,) = matches
        return candidate.require_no_existing_home(member_name, snapshot, declaring, verdicts, cls, base_name, docstring)

    @staticmethod
    def _require_valid_pick(base_name: str, docstring: str) -> None:
        if not base_name.isidentifier() or keyword_module.iskeyword(base_name):
            raise NeedsInput(
                f"`{base_name}` is not a valid class name",
                NeededInput.OWNER_PICK,
            )
        cleaned = docstring.strip()
        forbidden = ('"""', "\\", "\n")
        if not cleaned or any(token in cleaned for token in forbidden):
            raise NeedsInput(
                f"`{base_name}` needs a one-line docstring without triple quotes or backslashes",
                NeededInput.OWNER_PICK,
            )

    @staticmethod
    def _direct_base_expr_for(
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        child: OverlapClass,
        parent: OverlapClass,
    ) -> ast.expr | None:
        if parent.symbol not in verdicts.bases(child.symbol):
            return None
        parsed = snapshot.parsed_module_for_source_path(child.file_path)
        simple = parent.facts.simple_name
        matches: list[ast.expr] = []
        for base in child.node.bases:
            if isinstance(base, ast.Subscript):
                continue
            witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
                parsed, base, line=child.node.lineno
            )
            if witness is not None:
                if witness.qualified_name == parent.symbol:
                    matches.append(base)
                continue
            declared = ClassSymbolResolutionAuthority.declared_base_name(base)
            if declared is not None and declared.rsplit(".", 1)[-1] == simple:
                matches.append(base)
        return matches[0] if len(matches) == 1 else None

    @classmethod
    def _select_rebase(
        cls,
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        declaring: OverlapClass,
        children: tuple[OverlapClass, ...],
    ) -> SiblingBaseRebase:
        parent_symbol = _shared_direct_parent(
            verdicts, declaring.symbol, tuple(child.symbol for child in children)
        )
        if parent_symbol is not None:
            parent = OverlapClass.for_symbol(snapshot, parent_symbol)
            direct_exprs = [
                cls._direct_base_expr_for(snapshot, verdicts, child, parent)
                for child in children
            ]
            if all(expr is not None for expr in direct_exprs):
                return SiblingBaseRebase(
                    parent,
                    tuple(
                        ReplaceDirectBase(expr, parent.symbol)
                        for expr in direct_exprs
                        if expr is not None
                    ),
                )
        per_child: list[ChildBaseRebase] = []
        for child in children:
            expr = cls._direct_base_expr_for(snapshot, verdicts, child, declaring)
            per_child.append(
                ReplaceDirectBase(expr, declaring.symbol)
                if expr is not None
                else PrependIntermediateBase()
            )
        return SiblingBaseRebase(declaring, tuple(per_child))

    @staticmethod
    def _select_placement(
        snapshot: CodemodSourceSnapshot,
        rebase: SiblingBaseRebase,
        children: tuple[OverlapClass, ...],
        base_name: str,
    ) -> tuple[NewBasePlacement, str]:
        del base_name
        parent = rebase.parent
        sibling_files = {child.file_path for child in children}
        if len(sibling_files) == 1:
            first_index, first_sibling = min(
                enumerate(children), key=lambda pair: pair[1].node.lineno
            )
            direct_spelling = rebase.direct_base_spelling_for(first_index)
            if direct_spelling is not None:
                return SameModuleBeforeFirstSibling(first_sibling), direct_spelling
            parsed = snapshot.parsed_module_for_source_path(first_sibling.file_path)
            witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
                parsed,
                ast.Name(id=parent.facts.simple_name, ctx=ast.Load()),
                line=first_sibling.node.lineno,
            )
            if witness is not None:
                if witness.qualified_name == parent.symbol:
                    return (
                        SameModuleBeforeFirstSibling(first_sibling),
                        parent.facts.simple_name,
                    )
                raise NeedsInput(
                    f"`{parent.facts.simple_name}` in {first_sibling.file_path} refers "
                    f"to `{witness.qualified_name}`, not `{parent.symbol}`",
                    NeededInput.SOURCE_CHANGE,
                )
            return (
                SameModuleImportingParent(first_sibling),
                parent.facts.simple_name,
            )
        return ParentModuleAfterParent(parent), parent.facts.simple_name

    @staticmethod
    def _require_base_name_unbound(
        snapshot: CodemodSourceSnapshot,
        base_name: str,
        placement: NewBasePlacement,
        children: tuple[OverlapClass, ...],
    ) -> None:
        checked_paths = sorted({placement.file_path, *(c.file_path for c in children)})
        for file_path in checked_paths:
            module = snapshot.module_nodes_by_file_path[file_path]
            if base_name in _module_top_level_bound_names(module):
                raise NeedsInput(
                    f"`{base_name}` is already bound in {file_path}",
                    NeededInput.OWNER_PICK,
                )

    @staticmethod
    def _require_post_rebase_mro_safe(
        snapshot: CodemodSourceSnapshot,
        verdicts: ClassOverlapVerdicts,
        rebase: SiblingBaseRebase,
        declaring: OverlapClass,
        children: tuple[OverlapClass, ...],
        member_name: str,
        base_name: str,
        *,
        lifted_is_property: bool,
        lifted_statements: tuple[ast.stmt, ...] = (),
        new_symbol: str,
    ) -> None:
        """Every rebased sibling, and every class beneath one, keeps its lookup order
        with the base `new_symbol` inserted where the parent stood, and reaches
        `member_name` on it: a base still to be declared, or a sibling that already
        lists only the parent and declares only the member."""

        index = verdicts.class_index
        bodies = verdicts.bodies
        parent_mro = verdicts.linearized(rebase.parent.symbol)
        new_mros: dict[str, tuple[str, ...]] = {
            new_symbol: (new_symbol, *parent_mro),
        }
        lifted_uses_super = any(
            isinstance(node, ast.Name) and node.id == "super"
            for stmt in lifted_statements
            for node in ast.walk(stmt)
        )
        answering_by_symbol = {child.symbol: child for child in children}
        for child_index, child in enumerate(children):
            old_order = verdicts.linearized(child.symbol)
            if declaring.symbol not in old_order:
                raise NeedsInput(
                    f"`{declaring.qualname}` is not in `{child.qualname}`'s MRO",
                    NeededInput.PROOF,
                )
            rebased_bases = rebase.new_base_symbols_for(
                child_index, child, new_symbol, verdicts
            )
            base_mros = [
                list(new_mros[b] if b in new_mros else verdicts.linearized(b))
                for b in rebased_bases
            ]
            merged = _c3_merge([*base_mros, list(rebased_bases)])
            if merged is None:
                raise NeedsInput(
                    f"inserting `{base_name}` produces an inconsistent C3 MRO for `{child.qualname}`",
                    NeededInput.PROOF,
                )
            new_order = (child.symbol, *merged)
            if tuple(s for s in new_order if s != new_symbol) != old_order:
                raise NeedsInput(
                    f"inserting `{base_name}` changes `{child.qualname}`'s MRO order beyond `{member_name}`",
                    NeededInput.PROOF,
                )
            between = new_order[1 : new_order.index(new_symbol)]
            intervening = next_binder(verdicts, between, member_name)
            if intervening is not None:
                raise NeedsInput(
                    f"`{intervening}` binds `{member_name}` between `{child.qualname}` "
                    f"and `{base_name}`",
                    NeededInput.PROOF,
                )
            if lifted_uses_super:
                old_between = old_order[1 : old_order.index(declaring.symbol)]
                old_intervening = next_binder(verdicts, old_between, member_name)
                if old_intervening is not None:
                    raise NeedsInput(
                        f"`{old_intervening}` binds `{member_name}` between `{child.qualname}` "
                        f"and `{declaring.qualname}`, and `{member_name}` uses `super`",
                        NeededInput.PROOF,
                    )
            new_mros[child.symbol] = new_order

        # Check all descendants of answering siblings in topological base-before-child order.
        descendants: set[str] = set()
        for child in children:
            descendants.update(index.descendant_symbols(child.symbol))
        ordered_descendants = sorted(
            descendants - frozenset(answering_by_symbol),
            key=lambda sym: (len(index.ancestor_symbols(sym)), sym),
        )
        for desc_symbol in ordered_descendants:
            desc = OverlapClass.for_symbol(snapshot, desc_symbol)
            require_static_c3(snapshot, desc.facts)
            old_order = verdicts.linearized(desc_symbol)
            desc_bases = verdicts.bases(desc_symbol)
            base_mros = [
                list(new_mros[b] if b in new_mros else verdicts.linearized(b))
                for b in desc_bases
            ]
            merged = _c3_merge([*base_mros, list(desc_bases)])
            if merged is None:
                raise NeedsInput(
                    f"inserting `{base_name}` produces an inconsistent C3 MRO for descendant `{desc.qualname}`",
                    NeededInput.PROOF,
                )
            new_order = (desc_symbol, *merged)
            if tuple(s for s in new_order if s != new_symbol) != old_order:
                raise NeedsInput(
                    f"inserting `{base_name}` changes descendant `{desc.qualname}`'s MRO order",
                    NeededInput.PROOF,
                )
            new_mros[desc_symbol] = new_order
            if lifted_is_property:
                before_new = new_order[: new_order.index(new_symbol)]
                binder = next_binder(verdicts, before_new, member_name)
                if binder is not None:
                    binder_decl = bodies.declarations_of(binder).get(member_name)
                    if binder_decl is not None and binder_decl.kind.is_field:
                        raise NeedsInput(
                            f"`{desc.qualname}` binds `{member_name}` as a dataclass field, "
                            f"which a property on `{base_name}` would shadow",
                            NeededInput.PROOF,
                        )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        first = self.lifted_restatement
        documentation = KeptDocumentation(self.children, first.deleted_names)
        rationale = documentation.rationale(rationale)
        return (
            self.placement.insertion_edit(
                snapshot,
                self.base_name,
                self.parent_spelling,
                self.creation_keywords,
                self.docstring,
                first,
                documentation,
                rationale,
                self.annotation_plan,
            ),
            *required_name_imports(
                snapshot,
                self.annotation_plan.rewritten_statements(
                    first.statements, strip_typing_self=True
                ),
                first.restating,
                self.placement.anchor,
                rationale,
            ),
            *self.annotation_plan.extra_imports(self.placement.file_path, rationale),
            *self.placement.extra_imports(
                snapshot, self.base_name, self.rebase.parent, self.children, rationale
            ),
            *RebasedSiblingCopies(self.rebase, self.restated).edits(
                snapshot, self.base_name, self.placement.file_path, rationale
            ),
        )

    def rationale(self) -> str:
        siblings = ", ".join(f"`{child.qualname}`" for child in self.children)
        return (
            f"Declares `{self.base_name}` beneath `{self.rebase.parent.qualname}` "
            f"holding `{self.candidate.name}` once and deletes the identical sibling "
            f"copies from {siblings}."
        )


@dataclass(frozen=True, kw_only=True)
class ExtractSiblingOverrideBaseOperation(RepositorySourceReprovedOperation):
    """Declare a new intermediate base beneath `target` holding one identically
    overridden member and rebase the answering sibling classes onto it."""

    member_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    sibling_targets: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    base_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def __post_init__(self) -> None:
        if not self.member_name.isidentifier() or keyword_module.iskeyword(
            self.member_name
        ):
            raise ValueError("member_name must be a Python identifier")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        extraction = SiblingOverrideBaseExtraction.proved(
            snapshot,
            self.target,
            self.member_name,
            self.sibling_targets,
            self.base_name,
            self.docstring,
        )
        return extraction.edits(snapshot, self.rationale_text(extraction.rationale()))


@dataclass(frozen=True)
class SiblingOverrideRebaseOntoHolder:
    """A sibling override whose shared base already exists as one of the siblings.

    The holder lists only the parent the siblings share and declares nothing but the
    member (and its docstring): it is the class an extraction would declare, under a
    name it already has. The other siblings take it in the parent's place in their
    base lists, keeping every other base, and their copies go.
    """

    holder: OverlapClass
    member_name: str
    copies: RebasedSiblingCopies

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        holder_target: SourceRewriteTarget,
        member_name: str,
        sibling_targets: tuple[SourceRewriteTarget, ...],
    ) -> SiblingOverrideRebaseOntoHolder:
        holder = OverlapClass.require(snapshot, holder_target)
        if member_name.startswith("__") and member_name.endswith("__"):
            raise NeedsInput(
                f"`{holder.qualname}.{member_name}` is a dunder member, which class "
                "creation and decorators treat by name",
                NeededInput.PROOF,
            )
        others = tuple(OverlapClass.require(snapshot, target) for target in sibling_targets)
        answering = frozenset((holder.symbol, *(other.symbol for other in others)))
        verdicts = snapshot.class_overlap_verdicts
        matches = [
            cand
            for cand in sibling_override_candidates(verdicts)
            if cand.name == member_name
            and frozenset(indexed.symbol for indexed, _ in cand.answering) == answering
        ]
        if len(matches) != 1:
            raise NeedsInput(
                f"expected one sibling-override group holding `{holder.qualname}.{member_name}`, "
                f"found {len(matches)}",
                NeededInput.SOURCE_CHANGE,
            )
        (candidate,) = matches
        if candidate.unordered:
            raise NeedsInput(
                f"lookup order of {', '.join(f'`{name}`' for name in candidate.unordered)} "
                "is not proved (a base has no source the scan reads)",
                NeededInput.PROOF,
            )
        declaring = OverlapClass.for_symbol(snapshot, candidate.declaring.symbol)
        require_static_c3(snapshot, declaring.facts)
        siblings = (holder, *others)
        for sibling in siblings:
            if "." in sibling.qualname:
                raise NeedsInput(
                    f"`{sibling.qualname}` is nested inside another class",
                    NeededInput.SOURCE_CHANGE,
                )
        whole = SiblingOverrideBaseExtraction._select_rebase(
            snapshot, verdicts, declaring, siblings
        )
        held = RestatedDeclarations.require(snapshot, holder, holder, (member_name,))
        cls._require_holder_is_parent_and_member(verdicts, holder, whole, held)
        rebase = SiblingBaseRebase(whole.parent, whole.children_rebases[1:])
        require_static_c3(snapshot, rebase.parent.facts)
        rebase.require_parent_safe(snapshot)
        cls._require_holder_only_inherited(snapshot, holder, others)
        if _creation_keywords_for_intermediate(
            snapshot, rebase.parent, moved_members=frozenset((member_name,))
        ):
            raise NeedsInput(
                f"`{rebase.parent.qualname}` registers its subclasses, and rebasing onto "
                f"`{holder.qualname}` would register them beneath it",
                NeededInput.PROOF,
            )
        _require_intermediate_init_subclass_safe(snapshot, rebase.parent, ())
        restated = tuple(
            RestatedDeclarations.require(snapshot, holder, other, (member_name,))
            for other in others
        )
        for restatement in restated:
            if [ast.dump(statement) for statement in restatement.statements] != [
                ast.dump(statement) for statement in held.statements
            ]:
                raise NeedsInput(
                    f"`{restatement.restating.qualname}.{member_name}` is not written as "
                    f"`{holder.qualname}.{member_name}` is, so inheriting it would change "
                    "what its header declares",
                    NeededInput.PROOF,
                )
        SiblingOverrideBaseExtraction._require_post_rebase_mro_safe(
            snapshot,
            verdicts,
            rebase,
            declaring,
            others,
            member_name,
            holder.qualname,
            lifted_is_property=any(
                _is_property_statement(statement) for statement in held.statements
            ),
            lifted_statements=held.statements,
            new_symbol=holder.symbol,
        )
        copies = RebasedSiblingCopies(rebase, restated)
        copies.require_deletable(snapshot, verdicts, member_name)
        return cls(holder=holder, member_name=member_name, copies=copies)

    @staticmethod
    def _require_holder_is_parent_and_member(
        verdicts: ClassOverlapVerdicts,
        holder: OverlapClass,
        rebase: SiblingBaseRebase,
        held: RestatedDeclarations,
    ) -> None:
        """The holder is exactly the parent plus the member: its one base is the parent
        the others replace, it has no decorator or class keyword, and its body is the
        member and a docstring, so a sibling rebased onto it receives nothing else."""

        if tuple(verdicts.bases(holder.symbol)) != (rebase.parent.symbol,) or not (
            rebase.replaces_parent_for(0)
        ):
            raise NeedsInput(
                f"`{holder.qualname}` inherits more than `{rebase.parent.qualname}`, which "
                "a sibling rebased onto it would also inherit",
                NeededInput.PROOF,
            )
        if holder.node.decorator_list or holder.node.keywords:
            raise NeedsInput(
                f"`{holder.qualname}` is decorated or takes class keywords, which a "
                "sibling rebased onto it would also receive",
                NeededInput.PROOF,
            )
        documented = int(ast.get_docstring(holder.node, clean=False) is not None)
        if len(holder.node.body) != documented + len(held.written_statements):
            raise NeedsInput(
                f"`{holder.qualname}` declares more than `{held.names[0]}`, which a "
                "sibling rebased onto it would also inherit",
                NeededInput.PROOF,
            )

    @staticmethod
    def _require_holder_only_inherited(
        snapshot: CodemodSourceSnapshot,
        holder: OverlapClass,
        others: tuple[OverlapClass, ...],
    ) -> None:
        """Every read of the holder is a base list: a type test, construction, key or
        annotation would answer differently once the others are its subclasses."""

        for site in ClassReferenceSites(snapshot, frozenset((holder.symbol,))).sites:
            if not site.is_base:
                raise NeedsInput(
                    f"{site.location} reads `{holder.qualname}`, which would then also "
                    "hold the siblings rebased onto it",
                    NeededInput.PROOF,
                )
        for other in others:
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                holder.file_path, other.file_path
            ):
                raise NeedsInput(
                    f"production class `{other.qualname}` cannot inherit test-module "
                    f"class `{holder.qualname}`",
                    NeededInput.SOURCE_CHANGE,
                )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        others = tuple(restatement.restating for restatement in self.copies.restated)
        name = self.holder.facts.simple_name
        return (
            *_base_imports_into_sibling_modules(
                snapshot, self.holder.file_path, name, others, rationale
            ),
            *self.copies.edits(snapshot, name, self.holder.file_path, rationale),
        )

    def rationale(self) -> str:
        siblings = ", ".join(
            f"`{other.restating.qualname}`" for other in self.copies.restated
        )
        return (
            f"Rebases {siblings} onto `{self.holder.qualname}`, which already holds "
            f"`{self.member_name}` over `{self.copies.rebase.parent.qualname}` and "
            "nothing else, and deletes their identical copies."
        )


@dataclass(frozen=True, kw_only=True)
class RebaseSiblingOverrideOntoHolderOperation(RepositorySourceReprovedOperation):
    """Rebase the other siblings of one identically overridden member onto the sibling
    `target` that is already exactly the parent plus the member, and delete their copies."""

    member_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    sibling_targets: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )

    def __post_init__(self) -> None:
        if not self.member_name.isidentifier() or keyword_module.iskeyword(
            self.member_name
        ):
            raise ValueError("member_name must be a Python identifier")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        rebase = SiblingOverrideRebaseOntoHolder.proved(
            snapshot, self.target, self.member_name, self.sibling_targets
        )
        return rebase.edits(snapshot, self.rationale_text(rebase.rationale()))


class SiblingOverrideFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    ClassFamilyAuthorityConcept,
):
    """Lift a sibling override onto its existing shared ancestor; when no shared
    ancestor holds only these siblings, rebase them onto the sibling that is already
    exactly the parent plus the member, or else into a picked intermediate base."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "lifting a sibling override needs source context and its sibling evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        evidence_keys = frozenset(
            (location.file_path, location.symbol) for location in finding.evidence
        )
        candidate = next(
            (
                cand
                for cand in sibling_override_candidates(snapshot.class_overlap_verdicts)
                if frozenset(
                    (indexed.file_path, f"{indexed.qualname}.{cand.name}")
                    for indexed, _line in cand.answering
                )
                == evidence_keys
            ),
            None,
        )
        if candidate is None:
            return self.rejected_evaluation(
                "the sibling override left the source",
                (NeededInput.PROOF,),
            )
        return candidate.evaluate_override_recipe(finding, context, self)

    def _evaluate_intermediate_base_recipe(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
        candidate: SiblingOverrideCandidate,
    ) -> FindingRecipeEvaluation:
        for holder, _line in candidate.answering:
            holder_operation = RebaseSiblingOverrideOntoHolderOperation(
                target=source_rewrite_target(holder),
                member_name=candidate.name,
                sibling_targets=tuple(
                    source_rewrite_target(indexed)
                    for indexed, _ in candidate.answering
                    if indexed.symbol != holder.symbol
                ),
            )
            try:
                recipe = RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{holder_operation.operation_key()}",
                    reason=(
                        f"`{holder.qualname}` is already `{candidate.declaring.qualname}` plus "
                        f"`{candidate.name}`; the other siblings inherit it there."
                    ),
                ).with_proved_operation(holder_operation, context)
            except ValueError:
                continue
            return self.executable_evaluation(recipe)
        base_pick = finding.metrics.picked_base
        if base_pick is None:
            if candidate.unordered:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"lookup order of {', '.join(f'`{name}`' for name in candidate.unordered)} "
                        "is not proved (a base has no source the scan reads)",
                        NeededInput.PROOF,
                    )
                )
            if candidate.name.startswith("__") and candidate.name.endswith("__"):
                return self.stopped_evaluation(
                    NeedsInput(
                        f"`{candidate.declaring.qualname}.{candidate.name}` is a dunder member",
                        NeededInput.PROOF,
                    )
                )
            return self.stopped_evaluation(
                NeedsInput(
                    f"no existing class beneath `{candidate.declaring.qualname}` holds "
                    f"`{candidate.name}` for only these siblings; supply a new intermediate "
                    "base name and one-line judgement in `--codemod-owner-picks`",
                    NeededInput.OWNER_PICK,
                )
            )
        operation = ExtractSiblingOverrideBaseOperation(
            target=source_rewrite_target(candidate.declaring),
            member_name=candidate.name,
            sibling_targets=tuple(
                source_rewrite_target(indexed) for indexed, _ in candidate.answering
            ),
            base_name=base_pick.name,
            docstring=base_pick.judgement,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Declares `{base_pick.name}` beneath `{candidate.declaring.qualname}` "
                    f"to hold `{candidate.name}` once for these siblings."
                ),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "ChildBaseRebase",
    "ExtractSiblingOverrideBaseOperation",
    "HomePlacement",
    "InsertIntoHome",
    "LiftSiblingOverrideOperation",
    "NewBasePlacement",
    "Override",
    "ParentModuleAfterParent",
    "PrependIntermediateBase",
    "RebaseSiblingOverrideOntoHolderOperation",
    "RebasedSiblingCopies",
    "ReplaceDirectBase",
    "ReplaceHomeStub",
    "SameModuleBeforeFirstSibling",
    "SameModuleImportingParent",
    "SiblingBaseRebase",
    "SiblingOverrideBaseExtraction",
    "SiblingOverrideCandidate",
    "SiblingOverrideFindingRecipeSynthesizer",
    "SiblingOverrideLift",
    "SiblingOverrideMove",
    "SiblingOverrideRebaseOntoHolder",
    "sibling_override_candidates",
)
