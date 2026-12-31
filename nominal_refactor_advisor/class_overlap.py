from __future__ import annotations
import ast
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import ClassVar, NamedTuple, Self, cast
from enum import StrEnum
from functools import cached_property
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection
from nominal_refactor_advisor.class_body import (
    ClassBodyDeclarationIdentity,
    ResolvedClassBodyDeclaration,
    SharedClassBodyDeclaration,
    ClassBodyIndex,
    ClassBodyOverlap,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.field_order_reads import FieldOrderReads
from nominal_refactor_advisor.class_index import ClassBodyDeclarationKind, ClassCreationOrderProof, CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, CompactModuleClassProjection, CompactRepositoryPublicExposureIndex, DataclassFrozenness, installed_class_declarations_declaration
from nominal_refactor_advisor.class_symbols import followed_reexports
from nominal_refactor_advisor.class_mro import DeclarationMroType, NativeMroBase, RuntimeProofBases, namespace_read_native
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.class_references import ClassReferenceRole, CompactClassReference
from nominal_refactor_advisor.overlap_receipts import OverlapReceiptKind
from nominal_refactor_advisor.receipts import KeywordCuredReceipt, Receipt, ScoredByReceipts
from nominal_refactor_advisor.owner_candidates import COMPATIBLE_BASE_REGIME, MINIMUM_SHARED_WEIGHT, BlockOwnerQuestion, IncompatibleBaseRegime, ModuleImportGraph, OwnerCandidate, PickedOwner
from nominal_refactor_advisor.models import FindingMetrics, ImpactDelta, RefactorFinding
from nominal_refactor_advisor.source_location import SourceLocation
from dataclasses import KW_ONLY
from nominal_refactor_advisor.descriptor_algebra import DualMethod as _DualMethod
from nominal_refactor_advisor.class_body import ProvedClassBodyDeclaration, UnprovedClassBodyDeclaration
@dataclass(frozen=True)
class ClassReceiverBound:
    dataclass_only: bool = False
    explicit_classes: frozenset[str] = frozenset()
    families: frozenset[str] = frozenset()
    def union(self, other): return ClassReceiverBound(dataclass_only=self.dataclass_only or other.dataclass_only, explicit_classes=self.explicit_classes | other.explicit_classes, families=self.families | other.families)
ClassOverlapShape = StrEnum('ClassOverlapShape', {'DUPLICATE_CLASS': 'duplicate_class', 'MISSING_MIXIN': 'missing_mixin'}, module=__name__)

@dataclass(frozen=True, kw_only=True)
class SubclassAnswers(ABC):
    def changes(self, tested_subclass: str | None) -> bool: return self._fn_changes(tested_subclass)
    _fn_changes: object = None

def EveryAnswer() -> SubclassAnswers: return SubclassAnswers(_fn_changes=lambda tested_subclass: True)
@dataclass(frozen=True)
class AnswersFor(SubclassAnswers):
    classes: frozenset[str]
    @classmethod
    def gaining(cls, tested: str, composers: Iterable[str], class_index: CompactClassFamilyIndex) -> Self:
        already = {tested, *class_index.descendant_symbols(tested)}
        return cls(frozenset((symbol for composer in composers for symbol in (composer, *class_index.descendant_symbols(composer)) if symbol not in already)))
    def changes(self, tested_subclass: str | None) -> bool: return tested_subclass is None or tested_subclass in self.classes

class ClassOverlapMove(Case):
    reorders_fields: bool
    merges_twins: ClassVar[bool] = False
    'Whether the move deletes one class of an identical pair and keeps the other.'
    creates_new_mixin: bool = False
    'Whether the move extracts a brand-new mixin class.'
    @_DualMethod
    def suppresses_field_only_reporting(cls, restating_count: int, owned_field_count: int) -> bool:
        return cls.creates_new_mixin and restating_count == 1 and owned_field_count <= 2
    @classmethod
    def obligation_classes(cls, owner_symbol: str, restating_symbols: Sequence[str]) -> tuple[str, ...]: return (owner_symbol, *sorted(restating_symbols))
    @classmethod
    @abstractmethod
    def guarded_classes(cls, owner: CompactIndexedClass, restating: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> tuple[CompactIndexedClass, ...]: raise NotImplementedError
    @classmethod
    def changed_answers(cls, guarded_class: CompactIndexedClass, restating: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> SubclassAnswers: return EveryAnswer()
    @classmethod
    def inherited_checked_symbols(cls, overlap: ClassBodyOverlap, owner: CompactIndexedClass, restating: CompactIndexedClass, co_restating: CompactIndexedClass | None) -> frozenset[str]: return frozenset((overlap.first.symbol, overlap.second.symbol))
    @classmethod
    def receiving_classes(cls, restating: Sequence[CompactIndexedClass]) -> tuple[CompactIndexedClass, ...]: return ()
    @classmethod
    def _positional_construction_receipts(cls, classes, self):
        return tuple((KeywordCuredReceipt(OverlapReceiptKind.POSITIONAL_CONSTRUCTION, f'`{indexed_class.qualname}` is constructed by position or unpacking in {len(positional)} place(s); moving its fields ahead of its own would rebind them', tuple((use.location for use in positional[:4])), constructed=(indexed_class.symbol,)) for indexed_class in classes if indexed_class.dataclass_declaration.has_positional_init_field() if (positional := self.uses.constructions_of(indexed_class, positional=True))))
    @classmethod
    def field_order_receipts(cls, owner: CompactIndexedClass, restating: Sequence[CompactIndexedClass], verdicts: ClassOverlapVerdicts) -> tuple[Receipt, ...]: return ()
    @_DualMethod
    def finish_ladder_candidate(cls, judged, overlap: ClassBodyOverlap, shape, extractable, members, shared_receipts, caller: ClassOverlapVerdicts, first, second, axis_receipts, differing_receipts) -> ClassOverlapCandidate | None:
        if not extractable: return judged
        extraction = caller._candidate(overlap, shape, PairRepair(ExtractMixin, first, second, None), extractable, members, shared_receipts, (*axis_receipts, *differing_receipts))
        has_hoist_owner = any((owner.tolerates_inherited_declarations and (owner.permitted or owner.keyword_cure) for owner in extraction.owner_candidates))
        return judged if not frozenset(((receipt.kind, receipt.detail) for receipt in extraction.refusals if not (has_hoist_owner and receipt.kind is OverlapReceiptKind.INHERITED_DECLARATION))).isdisjoint(((receipt.kind, receipt.detail) for receipt in judged.refusals)) or not any((owner.permitted or owner.keyword_cure for owner in extraction.owner_candidates)) else replace(judged, offered=replace(extraction, receipts=(*extraction.receipts, Receipt(OverlapReceiptKind.STRONGER_MOVE_NEEDS, f'`{cls.value}` would need: ' + '; '.join((receipt.detail for receipt in judged.refusals)) + ', so the pair shares a mixin and keeps both identities', tuple((location for receipt in judged.refusals for location in receipt.evidence))))))
    @classmethod
    def checked_construction_classes(cls, first: CompactIndexedClass, second: CompactIndexedClass, owner: CompactIndexedClass) -> tuple[CompactIndexedClass, ...]: return tuple(dict.fromkeys((first, second)))
    @classmethod
    def overlap_owner_candidates(cls, first, second, caller: ClassOverlapVerdicts, extractable: tuple[SharedClassBodyDeclaration, ...]): return ()

@dataclass(frozen=True, kw_only=True)
class ExistingClassOverlapMoveABC(ClassOverlapMove):
    reorders_fields = False
    value: object | None = None
    merges_twins: bool = False
    _fn_checked_construction_classes: object = None
    _fn_changed_answers: object = None
    _fn_inherited_checked_symbols: object = None
    _fn_field_order_receipts: object = None
    _fn_guarded_classes: object = None
    @classmethod
    def receiving_classes(cls, restating): return tuple(restating)
    @classmethod
    def _positional_construction_receipts(cls, classes, self): return ()
    def checked_construction_classes(self, first: CompactIndexedClass, second: CompactIndexedClass, owner: CompactIndexedClass) -> tuple[CompactIndexedClass, ...]: return self._fn_checked_construction_classes(first, second, owner) if self._fn_checked_construction_classes is not None else super().checked_construction_classes(first, second, owner)
    def changed_answers(self, guarded_class: CompactIndexedClass, restating: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> SubclassAnswers: return self._fn_changed_answers(guarded_class, restating, class_index) if self._fn_changed_answers is not None else super().changed_answers(guarded_class, restating, class_index)
    def inherited_checked_symbols(self, overlap: ClassBodyOverlap, owner: CompactIndexedClass, restating: CompactIndexedClass, co_restating: CompactIndexedClass | None) -> frozenset[str]: return self._fn_inherited_checked_symbols(overlap, owner, restating, co_restating) if self._fn_inherited_checked_symbols is not None else super().inherited_checked_symbols(overlap, owner, restating, co_restating)
    def field_order_receipts(self, owner: CompactIndexedClass, restating: Sequence[CompactIndexedClass], verdicts: ClassOverlapVerdicts) -> tuple[Receipt, ...]: return self._fn_field_order_receipts(owner, restating, verdicts) if self._fn_field_order_receipts is not None else super().field_order_receipts(owner, restating, verdicts)
    def guarded_classes(self, owner: CompactIndexedClass, restating: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> tuple[CompactIndexedClass, ...]: return self._fn_guarded_classes(self, owner, restating, class_index)
    def __call__(self): return self
def _delete_and_redirect_guarded_classes(cls, owner, restating, class_index): return (restating, owner)
DeleteAndRedirect = ExistingClassOverlapMoveABC(value='delete_and_redirect', merges_twins=True, _fn_guarded_classes=_delete_and_redirect_guarded_classes)

def _composeexisting_checked_construction_classes(first, second, owner): return tuple(dict.fromkeys((first, second, owner)))
def _composeexisting_changed_answers(guarded_class, restating, class_index): return AnswersFor.gaining(guarded_class.symbol, (restating.symbol,), class_index)
def _composeexisting_inherited_checked_symbols(overlap, owner, restating, co_restating): return frozenset([composer.symbol for composer in (restating, co_restating) if composer is not None if not any((overlap.first.symbol == composer.symbol and shared.first_owner.symbol == composer.symbol or (overlap.second.symbol == composer.symbol and shared.second_owner.symbol == composer.symbol) for shared in overlap.shared))])
def _composeexisting_field_order_receipts(owner, restating, verdicts): return verdicts._compose_existing_field_order_receipts(owner, restating)
def _composeexisting_guarded_classes(cls, owner: CompactIndexedClass, restating: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> tuple[CompactIndexedClass, ...]:
    restating_ancestors = frozenset(class_index.ancestor_symbols(restating.symbol))
    gained = tuple((ancestor for symbol in class_index.ancestor_symbols(owner.symbol) if symbol not in restating_ancestors and (ancestor := class_index.class_for(symbol)) is not None))
    return (owner, *gained)
ComposeExisting = ExistingClassOverlapMoveABC(value='compose_existing', _fn_checked_construction_classes=_composeexisting_checked_construction_classes, _fn_changed_answers=_composeexisting_changed_answers, _fn_inherited_checked_symbols=_composeexisting_inherited_checked_symbols, _fn_field_order_receipts=_composeexisting_field_order_receipts, _fn_guarded_classes=_composeexisting_guarded_classes)
@dataclass(frozen=True, kw_only=True)
class NewBaseClassOverlapMoveABC(ClassOverlapMove):
    reorders_fields = True
    creates_new_mixin: bool = False
    value: object | None = None
    _fn_inherited_checked_symbols: object = None
    _fn_finish_ladder_candidate: object = None
    _fn_overlap_owner_candidates: object = None
    @classmethod
    def obligation_classes(cls, owner_symbol, restating_symbols): return tuple(sorted((owner_symbol, *restating_symbols)))
    @classmethod
    def guarded_classes(cls, owner, restating, class_index): return ()
    def inherited_checked_symbols(self, overlap: ClassBodyOverlap, owner: CompactIndexedClass, restating: CompactIndexedClass, co_restating: CompactIndexedClass | None) -> frozenset[str]: return self._fn_inherited_checked_symbols(overlap, owner, restating, co_restating) if self._fn_inherited_checked_symbols is not None else super().inherited_checked_symbols(overlap, owner, restating, co_restating)
    def finish_ladder_candidate(self, judged, overlap: ClassBodyOverlap, shape, extractable, members, shared_receipts, caller: ClassOverlapVerdicts, first, second, axis_receipts, differing_receipts) -> ClassOverlapCandidate | None: return self._fn_finish_ladder_candidate(judged, overlap, shape, extractable, members, shared_receipts, caller, first, second, axis_receipts, differing_receipts) if self._fn_finish_ladder_candidate is not None else super().finish_ladder_candidate(judged, overlap, shape, extractable, members, shared_receipts, caller, first, second, axis_receipts, differing_receipts)
    def overlap_owner_candidates(self, first, second, caller: ClassOverlapVerdicts, extractable: tuple[SharedClassBodyDeclaration, ...]): return self._fn_overlap_owner_candidates(self, first, second, caller, extractable) if self._fn_overlap_owner_candidates is not None else super().overlap_owner_candidates(first, second, caller, extractable)
    def __call__(self): return self
PromoteToSharedBase = NewBaseClassOverlapMoveABC(value='promote_to_shared_base')

def _extractmixin_inherited_checked_symbols(overlap, owner, restating, co_restating): return frozenset()
def _extractmixin_finish_ladder_candidate(judged, overlap, shape, extractable, members, shared_receipts, caller, first, second, axis_receipts, differing_receipts): return judged
def _extractmixin_overlap_owner_candidates(cls, first, second, caller: ClassOverlapVerdicts, extractable: tuple[SharedClassBodyDeclaration, ...]):
    owned = tuple((shared for shared in extractable if shared.first_owner.symbol == first.symbol and shared.second_owner.symbol == second.symbol))
    return () if not owned else caller.owner_question(first, second, tuple((shared.name for shared in owned)), {shared.name: shared.kind.shared_receipt.weight for shared in owned}).candidates()
ExtractMixin = NewBaseClassOverlapMoveABC(
    value='extract_mixin',
    creates_new_mixin=True,
    _fn_inherited_checked_symbols=_extractmixin_inherited_checked_symbols,
    _fn_finish_ladder_candidate=_extractmixin_finish_ladder_candidate,
    _fn_overlap_owner_candidates=_extractmixin_overlap_owner_candidates,
)
FEW_SHARED_DECLARATIONS = 3
"""Below this many shared declarations the overlap is weak evidence of one concept."""
@dataclass(frozen=True)
class ReportingFloor:
    weight: float = MINIMUM_SHARED_WEIGHT
    declarations: int = FEW_SHARED_DECLARATIONS
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_judged_repair: object = None
    def judged_repair(self, reported, first, second): return self._fn_judged_repair(self, reported, first, second) if self._fn_judged_repair is not None else reported

class PairRepair(NamedTuple):
    move: type[ClassOverlapMove]
    owner: CompactIndexedClass
    restating: CompactIndexedClass
    co_restating: CompactIndexedClass | None

def MoveRequest(weight=0.0, declarations=1, *, move: type[ClassOverlapMove] = ExtractMixin) -> ReportingFloor: return ReportingFloor(weight=weight, declarations=declarations, _state=(move,), _fn_judged_repair=lambda self, reported, first, second: PairRepair(self._state[0], first, second, None))
REPORTED = ReportingFloor()
NO_FLOOR = ReportingFloor(weight=0.0, declarations=1)
PART_DECLARATIONS = 2

"""The fewest names a part of a block shares: across agent-comms censuses 17-19 every
one-name part offered (`close`, `available`, `parts`, `detail`, `updates`, `display`,
`line`) was two classes' coincidence, and the two-name part was a key."""

EXTRACTION = MoveRequest(move=ExtractMixin)
@dataclass(frozen=True)
class ClassUse:
    file_path: str
    reference: CompactClassReference
    role: ClassReferenceRole
    tested_subclass: str | None
    consumer = AliasProperty[str]('reference.consumer')
    @property
    def location(self): return SourceLocation(self.file_path, self.reference.line, self.consumer or '<module>')

@ScanCache.cached
def _base_class_use_index_slot() -> list[tuple[tuple[CompactModuleClassProjection, ...], ClassUseIndex, frozenset[str]] | None]: return [None]

@dataclass(frozen=True)
class ClassUseIndex:
    resolver: CompactClassReferenceResolver
    projections: tuple[CompactModuleClassProjection, ...]
    extra_part_names_by_tail: Mapping[str, tuple[str, ...]]
    _projections_by_part_slot: list[Mapping[str, tuple[CompactModuleClassProjection, ...]] | None] = field(default_factory=lambda: [None], repr=False, compare=False)
    _reexport_modules: frozenset[str] = field(default=frozenset(), repr=False, compare=False)
    @classmethod
    def from_projections(cls, projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex, *, base_index: ClassUseIndex | None=None) -> ClassUseIndex:
        proj_tuple = tuple(projections)
        base_entry = (base_index.projections, base_index, base_index._reexport_modules) if base_index else (_base_class_use_index_slot()[0] if ScanCache.active() else None)
        if base_entry:
            base_projs, base_index, base_reexport_modules = base_entry
            base_by_path = {p.file_path: p for p in base_projs}
            cur_by_path = {p.file_path: p for p in proj_tuple}
            changed = tuple((p for p in proj_tuple if base_by_path.get(p.file_path) is not p))
            removed = tuple((p for path, p in base_by_path.items() if path not in cur_by_path))
            if len(changed) + len(removed) <= 64:
                old_changed = tuple((base_by_path[p.file_path] for p in changed if p.file_path in base_by_path))
                aliases_identical = all(((old_p := base_by_path.get(p.file_path)) is not None and old_p.import_aliases == p.import_aliases and (old_p.script_scopes == p.script_scopes) for p in changed)) and (not removed)
                if aliases_identical:
                    resolver = replace(base_index.resolver, known_symbols=class_index.classes_by_symbol, unique_symbols_by_name=class_index.unique_symbols_by_name, unique_symbols_by_suffix=class_index.unique_symbols_by_suffix)
                    built_inc = cls(resolver, proj_tuple, base_index.extra_part_names_by_tail, _reexport_modules=base_reexport_modules)
                    if (projected_parts := cls._project_part_index(base_index, proj_tuple, changed, old_changed, removed)) is not None: built_inc._projections_by_part_slot[0] = projected_parts
                    return built_inc
                def _has_renamed_alias(p: CompactModuleClassProjection) -> bool:
                    for local_name, target in p.import_aliases:
                        if local_name != target.rpartition('.')[2]: return True
                    for script in p.script_scopes:
                        for local_name, target in script.import_aliases:
                            if local_name != target.rpartition('.')[2]: return True
                    return False
                if {p.module_name for p in (*changed, *old_changed, *removed)}.isdisjoint(base_reexport_modules) and (not any((_has_renamed_alias(p) for p in (*changed, *old_changed, *removed)))):
                    updated_aliases = dict(base_index.resolver.import_aliases_by_module_name)
                    for p in (*old_changed, *removed):
                        updated_aliases.pop(p.module_name, None)
                        for script in p.script_scopes: updated_aliases.pop(script.module_name, None)
                    for p in changed:
                        updated_aliases[p.module_name] = dict(p.import_aliases)
                        for script in p.script_scopes: updated_aliases[script.module_name] = dict(script.import_aliases)
                    resolver = replace(base_index.resolver, known_symbols=class_index.classes_by_symbol, unique_symbols_by_name=class_index.unique_symbols_by_name, unique_symbols_by_suffix=class_index.unique_symbols_by_suffix, import_aliases_by_module_name=updated_aliases)
                    built_inc = cls(resolver, proj_tuple, base_index.extra_part_names_by_tail, _reexport_modules=base_reexport_modules)
                    if (projected_parts := cls._project_part_index(base_index, proj_tuple, changed, old_changed, removed)) is not None: built_inc._projections_by_part_slot[0] = projected_parts
                    return built_inc
        scoped = CompactClassReferenceResolver.from_index(proj_tuple, class_index)
        script_aliases = {script.module_name: dict(script.import_aliases) for projection in proj_tuple for script in projection.script_scopes}
        resolver = replace(scoped, import_aliases_by_module_name={**scoped.import_aliases_by_module_name, **script_aliases}) if script_aliases else scoped
        import_aliases_by_module = resolver.import_aliases_by_module_name
        reexport_tail: dict[str, str] = {}
        extra_by_tail: dict[str, list[str]] = defaultdict(list)
        reexport_modules: set[str] = set()
        for module_name, aliases in import_aliases_by_module.items():
            for local_name, alias_target in aliases.items():
                if (tail := reexport_tail.get(alias_target)) is None:
                    if (resolved := followed_reexports(alias_target, import_aliases_by_module)) != alias_target:
                        reexport_modules.add(alias_target.rpartition('.')[0])
                        reexport_modules.add(module_name)
                    tail = resolved.rpartition('.')[2]
                    reexport_tail[alias_target] = tail
                if tail != local_name:
                    extra_by_tail[tail].append(local_name)
                    reexport_modules.add(module_name)
        built = cls(resolver, proj_tuple, {tail: tuple(dict.fromkeys(names)) for tail, names in extra_by_tail.items()}, _reexport_modules=frozenset(reexport_modules))
        if ScanCache.active() is not None and (slot := _base_class_use_index_slot())[0] is None: slot[0] = (proj_tuple, built, frozenset(reexport_modules))
        return built
    @property
    def _projections_by_part(self) -> Mapping[str, tuple[CompactModuleClassProjection, ...]]:
        if (cached := self._projections_by_part_slot[0]) is not None: return cached
        by_part: dict[str, list[CompactModuleClassProjection]] = {}
        for projection in self.projections:
            if not (not projection.class_references and (not projection.script_scopes)):
                for part in projection.references_by_part:
                    if (bucket := by_part.get(part)) is None: by_part[part] = [projection]
                    else: bucket.append(projection)
        built = {part: tuple(projs) for part, projs in by_part.items()}
        self._projections_by_part_slot[0] = built
        return built
    @staticmethod
    def _project_part_index(base_index: ClassUseIndex, proj_tuple: tuple[CompactModuleClassProjection, ...], changed: tuple[CompactModuleClassProjection, ...], old_changed: tuple[CompactModuleClassProjection, ...], removed: tuple[CompactModuleClassProjection, ...]) -> Mapping[str, tuple[CompactModuleClassProjection, ...]] | None:
        if (base_by_part := base_index._projections_by_part_slot[0]) is None: return None
        if not changed and (not removed): return base_by_part
        old_by_path = {p.file_path: p for p in (*old_changed, *removed)}
        {p.file_path: p for p in changed}
        order_by_path = {p.file_path: idx for idx, p in enumerate(proj_tuple)}
        if not (touched_parts := {_item for p in (*old_changed, *removed, *changed) for _item in p.references_by_part}): return base_by_part
        updated = dict(base_by_part)
        for part in touched_parts:
            cur_list = [p for p in updated.get(part, ()) if p.file_path not in old_by_path]
            cur_list.extend((p for p in changed if part in p.references_by_part))
            if cur_list:
                cur_list.sort(key=lambda p: order_by_path[p.file_path])
                updated[part] = tuple(cur_list)
            else: updated.pop(part, None)
        return updated
    def _candidate_references(self, terminal_name: str) -> Iterator[tuple[str, str, CompactClassReference]]:
        extra_names = self.extra_part_names_by_tail.get(terminal_name, ())
        by_part_index = self._projections_by_part
        if not extra_names:
            for projection in by_part_index.get(terminal_name, ()):
                if (entries := projection.references_by_part.get(terminal_name)):
                    file_path = projection.file_path
                    for scope_name, reference in entries: yield (file_path, scope_name, reference)
            return
        wanted_names = (terminal_name, *extra_names)
        if not (candidate_projs := {id(projection): projection for name in wanted_names for projection in by_part_index.get(name, ())}): return
        if len(candidate_projs) > 1:
            order_by_id = {id(p): i for i, p in enumerate(self.projections)}
            ordered_projs = sorted(candidate_projs.values(), key=lambda p: order_by_id[id(p)])
        else: ordered_projs = list(candidate_projs.values())
        for projection in ordered_projs:
            by_part = projection.references_by_part
            matched: list[tuple[str, CompactClassReference]] = []
            for name in wanted_names:
                if (entries := by_part.get(name)): matched.extend(entries)
            if not matched: continue
            file_path = projection.file_path
            if len(matched) == 1:
                scope_name, reference = matched[0]
                yield (file_path, scope_name, reference)
                continue
            seen: set[tuple[str, int]] = set()
            for scope_name, references in ((projection.module_name, projection.class_references), *((script.module_name, script.class_references) for script in projection.script_scopes)):
                if (matched_ids := {id(reference) for scope, reference in matched if scope == scope_name}):
                    for reference in references:
                        if (reference_id := id(reference)) in matched_ids and (scope_name, reference_id) not in seen:
                            seen.add((scope_name, reference_id))
                            yield (file_path, scope_name, reference)
    def resolved(self, module_name: str, reference: CompactClassReference) -> tuple[str, ClassReferenceRole] | None:
        for length in range(len(reference.reference_parts), 0, -1):
            if (symbol := self.resolver.symbol_for(module_name=module_name, reference_parts=reference.reference_parts[:length], allow_unique_unqualified=False)) is not None:
                return (symbol, reference.role if length == len(reference.reference_parts) else ClassReferenceRole.OTHER)
        return None
    def uses_for(self, symbol: str) -> tuple[ClassUse, ...]:
        if symbol not in (found := self.__dict__.setdefault('_uses', {})):
            found[symbol] = tuple((ClassUse(file_path, reference, role, self.resolver.symbol_for(module_name=module_name, reference_parts=reference.tested_subclass, allow_unique_unqualified=False) if reference.tested_subclass else None) for file_path, module_name, reference in self._candidate_references(symbol.rpartition('.')[2]) for resolved in [self.resolved(module_name, reference)] if resolved is not None and resolved[0] == symbol for role in [resolved[1]]))
        return found[symbol]
    def constructions_of(self, indexed_class: CompactIndexedClass, *, positional: bool=False) -> tuple[ClassUse, ...]: return tuple((use for use in self.uses_for(indexed_class.symbol) if use.role is ClassReferenceRole.CONSTRUCTION and (not positional or use.reference.positional_arguments or use.reference.unpacked_arguments)))
    def uses_of(self, indexed_class: CompactIndexedClass) -> tuple[ClassUse, ...]:
        own_prefix = f'{indexed_class.qualname}.'
        return tuple((use for use in self.uses_for(indexed_class.symbol) if not (use.file_path == indexed_class.file_path and (use.consumer == indexed_class.qualname or use.consumer.startswith(own_prefix)))))
    def consumer_locations(self, indexed_class: CompactIndexedClass) -> Mapping[tuple[str, str], SourceLocation]:
        locations: dict[tuple[str, str], SourceLocation] = {}
        for use in self.uses_of(indexed_class):
            if use.consumer: locations.setdefault((use.file_path, use.consumer), use.location)
        return locations
    def consumers_of(self, indexed_class: CompactIndexedClass) -> frozenset[tuple[str, str]]: return frozenset(self.consumer_locations(indexed_class))

def _location(indexed_class: CompactIndexedClass, line: int | None=None, member: str | None=None) -> SourceLocation: return SourceLocation(indexed_class.file_path, indexed_class.line if line is None else line, indexed_class.qualname if member is None else f'{indexed_class.qualname}.{member}')

def _shared_locations(shared: SharedClassBodyDeclaration) -> tuple[SourceLocation, SourceLocation]: return (_location(shared.first_owner, shared.first_line, shared.name), _location(shared.second_owner, shared.second_line, shared.name))

def _construction(indexed_class: CompactIndexedClass) -> tuple[object, ...]: return (indexed_class.dataclass_declaration.runtime_declaration, indexed_class.dataclass_declaration.frozenness, indexed_class.metaclass_names, indexed_class.class_keyword_names, indexed_class.class_decorators_are_promotion_safe)

LITERAL_FORMS = frozenset(('typing.Literal', 'typing_extensions.Literal'))
_TYPED_DICT_BASES = frozenset(('typing.TypedDict', 'typing_extensions.TypedDict'))
_NAMED_TUPLE_BASES = frozenset(('typing.NamedTuple',))

def _literal_tags(indexed_class: CompactIndexedClass, import_aliases: Mapping[str, str]) -> tuple[tuple[str, int, str], ...]:
    return tuple(((member.name, member.line, member.value.constant_string) for member in indexed_class.direct_member_declarations if member.annotation_expression is not None if member.value.constant_string is not None if isinstance((annotation := ast.parse(member.annotation_expression, mode='eval').body), ast.Subscript) and isinstance(annotation.slice, ast.Constant) and (annotation.slice.value == member.value.constant_string) if (parts := ExpressionReference.decoded(annotation.value).attribute_chain) is not None if '.'.join((import_aliases.get(parts[0], parts[0]), *parts[1:])) in LITERAL_FORMS))

def top_subpackage(module_name: str) -> str: return f'{parts[0]}.{parts[1]}' if len((parts := module_name.split('.'))) >= 3 else parts[0]

@dataclass(frozen=True)
class ClassOverlapCandidate(ScoredByReceipts):
    shape: ClassOverlapShape
    move: type[ClassOverlapMove]
    owner: CompactIndexedClass
    restating: CompactIndexedClass
    overlap: ClassBodyOverlap
    receipts: tuple[Receipt, ...]
    co_restating: CompactIndexedClass | None = None
    owner_candidates: tuple[OwnerCandidate, ...] = ()
    'For a move that needs an owner decision, where the block could live (#67).'
    offered: ClassOverlapCandidate | None = None
    "The rung below a move only its own guards refuse: the extraction that\n    shares the block on a mixin and keeps both identities (paper1 Thm 4.8). The\n    pair's finding is that rung; a move that asks for this one still finds it."
    has_incompatible_base_regime: bool = False
    "Whether Python forbids mixing the classes' base regimes (e.g. TypedDict/NamedTuple vs regular/dataclass)."
    @property
    def python_forbids_inheritance(self) -> bool:
        return False if self.repairs or not any((receipt.kind is OverlapReceiptKind.DIFFERENT_CONSTRUCTION for receipt in self.refusals)) else True if self.has_incompatible_base_regime else {DataclassFrozenness.FROZEN, DataclassFrozenness.MUTABLE} <= {indexed.dataclass_declaration.frozenness for indexed in (self.owner, *self.restating_classes)}
    @property
    def rungs(self) -> tuple[ClassOverlapCandidate, ...]: return (self,) if self.offered is None else (self, *self.offered.rungs)
    @property
    def is_disconnected_package_coincidence(self) -> bool: return False if not any((receipt.kind is OverlapReceiptKind.UNRELATED_PACKAGES for receipt in self.refusals)) else not any((shared.kind.is_concrete_method for shared in self.overlap.shared))
    @property
    def is_uncertified_concept_score(self) -> bool: return self.log_odds <= 0.0
    @property
    def is_inherited_spelling_coincidence(self) -> bool: return False if len(self.owned_shared_names) > 1 or any((shared.kind.is_concrete_method for shared in self.overlap.shared)) else not any((receipt.kind in (OverlapReceiptKind.SAME_FAMILY, OverlapReceiptKind.SHARED_CONSUMER) for receipt in self.receipts))
    def append_if_reportable(self, out: list[ClassOverlapCandidate]) -> None:
        if self.move.suppresses_field_only_reporting(
            len(self.restating_classes), len(self.owned_shared_names)
        ) and not any((shared.kind.is_concrete_method for shared in self.overlap.shared)):
            return
        if (
            self.offered is None
            and not self.python_forbids_inheritance
            and not self.is_disconnected_package_coincidence
            and not self.is_uncertified_concept_score
            and not self.is_inherited_spelling_coincidence
        ):
            out.append(self)
    @property
    def repairs(self) -> bool: return False if any((receipt.kind in (OverlapReceiptKind.DECLARATION_DIFFERS, OverlapReceiptKind.UNRELATED_PACKAGES) for receipt in self.refusals)) else any((owner.permitted or owner.keyword_cure for owner in self.owner_candidates)) if self.owner_candidates else self.permitted
    def ending_with(self, rung: ClassOverlapCandidate) -> ClassOverlapCandidate: return replace(self, offered=rung if self.offered is None else self.offered.ending_with(rung))
    @property
    def confidence(self) -> float: return 1.0 / (1.0 + math.exp(-self.log_odds))
    shared_names = CollectionAttributeProjection('overlap.shared', 'name')
    @property
    def inherited_names(self) -> frozenset[str]: return frozenset((shared.name for shared in self.overlap.inherited))
    @property
    def owned_shared_names(self) -> tuple[str, ...]:
        inherited = self.inherited_names
        return tuple((name for name in self.shared_names if name not in inherited))
    @property
    def restating_classes(self) -> tuple[CompactIndexedClass, ...]: return tuple((indexed_class for indexed_class in (self.restating, self.co_restating) if indexed_class is not None))
    @property
    def restating_symbols(self) -> frozenset[str]: return frozenset((indexed_class.symbol for indexed_class in self.restating_classes))
    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        _first, _second = (self.overlap.first, self.overlap.second)
        return (_location(self.owner), _location(self.restating), *(() if self.co_restating is None else (_location(self.co_restating),)), *(location for shared in self.overlap.shared for location in _shared_locations(shared)))

@dataclass(frozen=True)
class ClassOverlapMetrics(FindingMetrics, ScoredByReceipts):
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
    "The picker's choice among `owner_candidates`, from a picks file (#67)."
    @classmethod
    def of(cls, candidate: ClassOverlapCandidate) -> ClassOverlapMetrics:
        inherited = candidate.inherited_names
        return cls(shape=candidate.shape, move=candidate.move, owner_symbol=candidate.owner.symbol, restating_symbols=tuple((indexed_class.symbol for indexed_class in candidate.restating_classes)), shared_declaration_names=candidate.shared_names, confidence_score=round(candidate.confidence, 4), receipts=candidate.receipts, inherited_declaration_names=tuple((name for name in candidate.shared_names if name in inherited)), owner_candidates=candidate.owner_candidates)
    @property
    def impact_delta(self) -> ImpactDelta: return ImpactDelta(lower_bound_removable_loc=(count := len(self.shared_declaration_names)), upper_bound_removable_loc=count, loci_of_change_before=2, loci_of_change_after=1)
    @property
    def plan_class_names(self) -> tuple[str, ...]: return (self.owner_symbol, *self.restating_symbols)
    def owner_pick_template_defaults(self, authority_evidence: SourceLocation | None) -> tuple[str, str, list[dict[str, object]]]:
        ranked_candidates = sorted([cand for cand in self.owner_candidates if cand.permitted or cand.keyword_cure] or list(self.owner_candidates), key=lambda cand: cand.confidence, reverse=True)
        owner = ''
        because = ''
        if ranked_candidates:
            top = ranked_candidates[0]
            owner = top.candidate_id
            because = top.receipts[0].kind if top.receipts else ''
        return (owner, because, [{'candidate_id': cand.candidate_id, 'confidence': cand.confidence, 'permitted': cand.permitted, 'receipt_kinds': [r.kind for r in cand.receipts]} for cand in ranked_candidates])
    def finding_identity(self, summary: str, evidence: tuple[SourceLocation, ...]) -> tuple[str, ...]: return (self.move.value, ','.join(self.move.obligation_classes(self.owner_symbol, self.restating_symbols)), ','.join(sorted(self.shared_declaration_names)))
    def delta_key_required_untouched_class_symbols(self) -> tuple[str, ...]: return self.restating_symbols if self.shape is ClassOverlapShape.MISSING_MIXIN and len(self.restating_symbols) >= 2 else (self.owner_symbol, *self.restating_symbols)
    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]: return (finding.detector_id, ','.join(sorted(self.delta_key_required_untouched_class_symbols())))
    def regressed_against(self, base: FindingMetrics) -> bool:
        if not isinstance(base, ClassOverlapMetrics): return False
        if (
            self.shape is ClassOverlapShape.DUPLICATE_CLASS
            and base.shape is ClassOverlapShape.DUPLICATE_CLASS
            and frozenset(self.restating_symbols) <= frozenset(base.restating_symbols)
        ):
            return False
        return not frozenset(self.shared_declaration_names) <= frozenset(base.shared_declaration_names)
    plan_field_names = AliasProperty[tuple[str, ...]]('shared_declaration_names')

@ScanCache.cached
def _base_class_overlap_verdicts_slots() -> dict[bool, tuple[ClassOverlapVerdicts, tuple[tuple[str, str, bool], ...], dict[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]]]]: return {}

BASES_READ_AT_CREATION = frozenset(('typing.Protocol', 'typing_extensions.Protocol'))

class InconsistentDeclaredC3(NeedsInput): """Python refused a declared base order, distinct from missing creation proof."""

def c3_merge(sequences: Sequence[Sequence[str]]) -> tuple[str, ...] | None:
    result: list[str] = []
    active = [list(seq) for seq in sequences if seq]
    while active:
        if (candidate := next((seq[0] for seq in active if not any((seq[0] in other[1:] for other in active))), None)) is None: return None
        result.append(candidate)
        active = [seq[1:] if seq[0] == candidate else seq for seq in active if seq[0] != candidate or len(seq) > 1]
    return tuple(result)

@dataclass(frozen=True)
class ClassOverlapVerdicts:
    projections: tuple[CompactModuleClassProjection, ...]
    class_index: CompactClassFamilyIndex
    _parent_verdicts: ClassOverlapVerdicts | None = field(default=None, repr=False, compare=False)
    _inert_ready: list[bool] = field(default_factory=list, init=False, repr=False, compare=False)
    _uses_ready: list[bool] = field(default_factory=list, init=False, repr=False, compare=False)
    def release_parent_verdicts(self) -> None:
        object.__setattr__(self, '_parent_verdicts', None)
    def declared(self, symbol: str) -> CompactIndexedClass:
        NeedsInput.fail_if((indexed := self.ancestor(symbol)) is None, f'`{symbol}` has no declaration the scan or an installed `.py`/`.pyi` source holds (searched repo `.venv`, `VIRTUAL_ENV`, `sys.path`, and user site-packages; install the package or its `.pyi` stubs in the repo `.venv` or set `VIRTUAL_ENV`/`PYTHONPATH`)', NeededInput.PROOF)
        return indexed
    def bases(self, symbol: str) -> tuple[str, ...]:
        declared = self.declared(symbol)
        named_bases = [qualified_name if NativeMroBase.for_qualified_name(qualified_name) or namespace_read_native(qualified_name) else self.declared(qualified_name).symbol for reference in declared.base_references for qualified_name in ('.'.join(reference.resolved_parts),)]
        if (implicit_base := declared.implicit_base_name) is not None: named_bases.append(implicit_base)
        return tuple(named_bases) or (NativeMroBase.OBJECT.value,)
    @cached_property
    def inert_types(self) -> dict[str, type]:
        self._inert_ready.append(True)
        return {}
    def _reusable_parent_inert(self, symbol: str) -> type | None:
        if not (parent := self._parent_verdicts) or not parent._inert_ready: return None
        if not (cand := parent.inert_types.get(symbol)): return None
        mro_cand = cast(DeclarationMroType[CompactIndexedClass], cand)
        try:
            for decl in mro_cand.declarations:
                esym = decl.symbol
                if self.class_index.class_for(esym) != decl or self.bases(esym) != parent.bases(esym):
                    return None
        except NeedsInput:
            return None
        return cand
    def inert(self, symbol: str, visiting: frozenset[str] = frozenset()) -> type:
        if symbol not in self.inert_types:
            if symbol in visiting:
                raise InconsistentDeclaredC3(f"`{symbol.rpartition('.')[2]}` has a cyclic base chain", NeededInput.PROOF)
            if (native := RuntimeProofBases().foreign_base(symbol)) is not None:
                self.inert_types[symbol] = native
            elif (reused := self._reusable_parent_inert(symbol)):
                self.inert_types[symbol] = reused
            else:
                self.inert_types[symbol] = self.composed(symbol, self.bases(symbol), visiting | {symbol})
        return self.inert_types[symbol]
    def composed(self, symbol: str, bases: tuple[str, ...], visiting: frozenset[str] = frozenset()) -> type:
        try: return DeclarationMroType.from_declaration(self.declared(symbol), tuple((self.inert(base, visiting) for base in bases)))
        except TypeError as refused:
            raise InconsistentDeclaredC3(f"`{symbol.rpartition('.')[2]}` has no C3 order with bases " + ', '.join((f"`{base.rpartition('.')[2]}`" for base in bases)), NeededInput.PROOF) from refused
    @staticmethod
    def entry_symbol(entry: type) -> str:
        if isinstance(entry, DeclarationMroType): return entry.declaration.symbol
        return entry.__name__ if (native := NativeMroBase.for_python_type(entry)) is None else native.value
    def _inert_with(self, symbol: str, overrides: Mapping[str, tuple[str, ...]], built: dict[str, type], visiting: frozenset[str] = frozenset()) -> type:
        if symbol in built: return built[symbol]
        if symbol in visiting:
            raise InconsistentDeclaredC3(f"`{symbol.rpartition('.')[2]}` has a cyclic base chain", NeededInput.PROOF)
        if symbol not in overrides and (native := RuntimeProofBases().foreign_base(symbol)) is not None:
            built[symbol] = native
            return native
        bases = overrides[symbol] if symbol in overrides else self.bases(symbol)
        base_types = tuple((self._inert_with(base, overrides, built, visiting | {symbol}) for base in bases))
        if symbol not in overrides and all((base_type is self.inert_types.get(base) for base, base_type in zip(bases, base_types, strict=True))):
            entry = self.inert(symbol)
        else:
            try: entry = DeclarationMroType.from_declaration(self.declared(symbol), base_types)
            except TypeError as refused:
                raise InconsistentDeclaredC3(f"`{symbol.rpartition('.')[2]}` has no C3 order with bases " + ', '.join((f"`{base.rpartition('.')[2]}`" for base in bases)), NeededInput.PROOF) from refused
        built[symbol] = entry
        return entry
    def _require_created_order(self, symbol: str, entry: type) -> tuple[str, ...]:
        mro = entry.__mro__
        declared_ancestors = tuple((ancestor.declaration for ancestor in mro if isinstance(ancestor, DeclarationMroType)))
        try: self.creation.require_order(declared_ancestors)
        except NeedsInput as unproved: raise NeedsInput(f"`{symbol.rpartition('.')[2]}` has no proved created order: {unproved}", *unproved.needs) from unproved
        for_python_type = NativeMroBase.for_python_type
        return tuple((ancestor.declaration.symbol if isinstance(ancestor, DeclarationMroType) else native.value if (native := for_python_type(ancestor)) is not None else ancestor.__name__ for ancestor in mro))
    def linearized(self, symbol: str, bases: tuple[str, ...] | None=None) -> tuple[str, ...]: return self._require_created_order(symbol, self.inert(symbol) if bases is None else self.composed(symbol, bases))
    def linearized_with(self, symbol: str, overrides: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]: return self._require_created_order(symbol, self._inert_with(symbol, overrides, {}))
    def restated_bases(self, symbol: str, plain: Sequence[bool], leading: tuple[str, ...]=()) -> tuple[tuple[int, str], ...]:
        listed = self.bases(symbol)
        kept = tuple((base for base in (*leading, *listed) if base != NativeMroBase.OBJECT.value))
        whole = self.linearized(symbol, kept)
        restated: list[tuple[int, str]] = []
        for index, (base, droppable) in enumerate(zip(listed, plain)):
            if not droppable or base in BASES_READ_AT_CREATION: continue
            without = tuple((other for other in kept if other != base))
            if (supplier := next((other for other in without if base in self.linearized(other)[1:]), None)) is None: continue
            try: order = self.linearized(symbol, without)
            except NeedsInput: continue
            if order == whole:
                kept = without
                restated.append((index, supplier))
        return tuple(restated)
    @cached_property
    def _family_mro_universes(self) -> dict[str, frozenset[str] | None]: return {}
    @cached_property
    def _attribute_read_scopes(self) -> dict[tuple[str, int, int], tuple[str | None, str | None, bool, ClassReceiverBound | None]]: return {}
    def mro_universe_for_family(self, family: str) -> frozenset[str] | None:
        if family in self._family_mro_universes: return self._family_mro_universes[family]
        if self.class_index.class_for(family) is None:
            self._family_mro_universes[family] = None
            return None
        scanned: set[str] = set()
        for member in (family, *self.class_index.descendant_symbols(family)):
            for symbol in (member, *self.class_index.ancestor_symbols(member)):
                if symbol in scanned or (indexed := self.class_index.class_for(symbol)) is None: continue
                if not indexed.base_references_are_complete:
                    self._family_mro_universes[family] = None
                    return None
                scanned.add(symbol)
        result = frozenset(scanned)
        self._family_mro_universes[family] = result
        return result
    @cached_property
    def _is_settled_projections(self) -> bool: return not any((p.has_unsettled_field_declarations for p in self.projections))
    @cached_property
    def bodies(self) -> ClassBodyIndex:
        index = ClassBodyIndex.from_projections(self.projections)
        if ScanCache.active() is not None and (base_entry := _base_class_overlap_verdicts_slots().get(self._is_settled_projections)) is not None and ((base_verdicts := base_entry[0]) is not self) and ('holders' in base_verdicts.bodies.__dict__):
            self._try_project_holders(index, base_verdicts)
        return index
    def _try_project_holders(self, index: ClassBodyIndex, base_verdicts: ClassOverlapVerdicts) -> tuple[tuple[CompactModuleClassProjection, ...], tuple[CompactModuleClassProjection, ...], tuple[CompactModuleClassProjection, ...], set[ClassBodyDeclarationIdentity], bool] | None:
        if (cached_delta := self.__dict__.get('_projected_holders_delta')) is not None: return cached_delta
        if any((p.star_import_origins for p in self.projections)) or any((p.star_import_origins for p in base_verdicts.projections)): return None
        base_by_path = {p.file_path: p for p in base_verdicts.projections}
        cur_by_path = {p.file_path: p for p in self.projections}
        changed_projs = tuple((p for p in self.projections if base_by_path.get(p.file_path) is not p))
        removed_projs = tuple((p for path, p in base_by_path.items() if path not in cur_by_path))
        if len(changed_projs) + len(removed_projs) > 64: return None
        old_changed = tuple((base_by_path[p.file_path] for p in changed_projs if p.file_path in base_by_path))
        if tuple((w for p in (*old_changed, *removed_projs) for w in p.field_declaration_wrappers)) != tuple((w for p in changed_projs for w in p.field_declaration_wrappers)) or tuple((c for p in (*old_changed, *removed_projs) for c in p.field_declaration_constants)) != tuple((c for p in changed_projs for c in p.field_declaration_constants)):
            return None
        if not changed_projs and (not removed_projs):
            index.__dict__['holders'] = base_verdicts.bodies.holders
            delta = (changed_projs, old_changed, removed_projs, set(), False)
            self.__dict__['_projected_holders_delta'] = delta
            return delta
        old_symbols = {c.symbol for p in (*old_changed, *removed_projs) for c in p.classes}
        new_symbols = {c.symbol for p in changed_projs for c in p.classes}
        base_holders = base_verdicts.bodies.holders
        holders_dict: dict[ClassBodyDeclarationIdentity, tuple[str, ...]] = dict(base_holders)
        touched_idents: dict[ClassBodyDeclarationIdentity, list[str]] = {}
        for sym in old_symbols | new_symbols:
            old_idents: set[ClassBodyDeclarationIdentity] = set()
            if sym in old_symbols and sym in base_verdicts.bodies.classes_by_symbol:
                for decl in base_verdicts.bodies.declarations_of(sym).values(): old_idents.update(decl.identities)
            new_idents: set[ClassBodyDeclarationIdentity] = set()
            if sym in new_symbols and sym in index.classes_by_symbol:
                for decl in index.declarations_of(sym).values(): new_idents.update(decl.identities)
            if old_idents == new_idents: continue
            for ident in old_idents - new_idents:
                if (bucket := touched_idents.get(ident)) is None:
                    bucket = list(holders_dict.get(ident, ()))
                    touched_idents[ident] = bucket
                if sym in bucket: bucket.remove(sym)
            for ident in new_idents - old_idents:
                if (bucket := touched_idents.get(ident)) is None:
                    bucket = list(holders_dict.get(ident, ()))
                    touched_idents[ident] = bucket
                if sym not in bucket: bucket.append(sym)
        limit = index.holder_limit
        any_crossed_limit = False
        for ident, bucket in touched_idents.items():
            if (len(base_holders.get(ident, ())) <= limit) != (len(bucket) <= limit): any_crossed_limit = True
            if bucket: holders_dict[ident] = tuple(sorted(bucket))
            else: holders_dict.pop(ident, None)
        index.__dict__['holders'] = holders_dict
        delta = (changed_projs, old_changed, removed_projs, set(touched_idents), any_crossed_limit)
        self.__dict__['_projected_holders_delta'] = delta
        return delta
    @cached_property
    def exposure(self) -> CompactRepositoryPublicExposureIndex: return CompactRepositoryPublicExposureIndex(self.projections)
    creation = AliasProperty[ClassCreationOrderProof]('class_index.creation')
    def ancestor(self, qualified_name: str) -> CompactIndexedClass | None: return self.class_index.class_for(qualified_name) or installed_class_declarations_declaration(qualified_name, self.exposure)
    @cached_property
    def uses(self) -> ClassUseIndex:
        parent = self._parent_verdicts
        parent_uses = parent.uses if parent and parent._uses_ready else None
        built = ClassUseIndex.from_projections(self.projections, self.class_index, base_index=parent_uses)
        self._uses_ready.append(True)
        return built
    @cached_property
    def field_order_reads(self) -> FieldOrderReads: return FieldOrderReads(self.projections, self.class_index)
    @cached_property
    def import_aliases_by_module(self) -> Mapping[str, Mapping[str, str]]: return {projection.module_name: dict(projection.import_aliases) for projection in self.projections}
    @cached_property
    def candidates(self) -> tuple[ClassOverlapCandidate, ...]:
        if ScanCache.active() is not None:
            if (base_entry := (slots := _base_class_overlap_verdicts_slots()).get((settled_key := self._is_settled_projections))) is None:
                overlaps = self.bodies.overlaps
                inheriting_pairs = self._inheriting_pairs_of(self.bodies.classes_by_symbol)
                _candidates: list[ClassOverlapCandidate] = []
                judged_direct: set[tuple[str, str]] = set()
                recorded_pairs: list[tuple[str, str, bool]] = []
                _by_pair: dict[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]] = {}
                for overlap in overlaps:
                    if (candidate := self.verdict(overlap)) is not None:
                        rungs = candidate.rungs
                        _candidates.extend(rungs)
                        pair = (overlap.first.symbol, overlap.second.symbol)
                        judged_direct.add(pair)
                        recorded_pairs.append((pair[0], pair[1], True))
                        _by_pair[pair] = (True, rungs)
                floor_declarations = REPORTED.declarations
                for first, second in sorted(inheriting_pairs - judged_direct):
                    first_resolved = self.resolved_declarations(first)
                    second_resolved = self.resolved_declarations(second)
                    if not (shared_names := (first_resolved.keys() & second_resolved.keys())): continue
                    if len(shared_names) < floor_declarations and (not self.bodies.declarations_of(first).keys() <= shared_names) and (not self.bodies.declarations_of(second).keys() <= shared_names): continue
                    first_ancestors = self.class_index.ancestor_symbols(first)
                    second_ancestors = self.class_index.ancestor_symbols(second)
                    has_candidate_inherited = False
                    for name in shared_names:
                        if (first_owner := first_resolved[name].owner.symbol) == (second_owner := second_resolved[name].owner.symbol) or (first_owner != first and second_owner != second) or (first_owner == first and second_owner == second) or (first_owner in second_ancestors) or (second_owner in first_ancestors):
                            continue
                        has_candidate_inherited = True
                        break
                    if not has_candidate_inherited: continue
                    if (overlap := self.bodies.overlap(first, second).with_inherited(first_resolved, second_resolved, first_ancestors=first_ancestors, second_ancestors=second_ancestors)).inherited and (overlap.first_is_contained or overlap.second_is_contained or len(overlap.shared) >= floor_declarations) and (not self._restated_through_an_ancestor(overlap)) and ((candidate := self.verdict(overlap)) is not None):
                        rungs = candidate.rungs
                        _candidates.extend(rungs)
                        recorded_pairs.append((first, second, False))
                        _by_pair[first, second] = (False, rungs)
                candidates, pairs, by_pair = (tuple(_candidates), tuple(recorded_pairs), _by_pair)
                slots[settled_key] = (self, pairs, by_pair)
                return candidates
            base_verdicts, base_pairs, base_by_pair = base_entry
            if (projected := self._projected_candidates(base_verdicts, base_pairs, base_by_pair)) is not None: return projected
        return self.judged(self.bodies.overlaps, self._inheriting_pairs_of(self.bodies.classes_by_symbol))
    def _projected_candidates(self, base_verdicts: ClassOverlapVerdicts, base_pairs: tuple[tuple[str, str, bool], ...], base_by_pair: Mapping[tuple[str, str], tuple[bool, tuple[ClassOverlapCandidate, ...]]]) -> tuple[ClassOverlapCandidate, ...] | None:
        bodies = self.bodies
        if (delta := self._try_project_holders(bodies, base_verdicts)) is None: return None
        changed_projs, old_changed, removed_projs, changed_identities, any_crossed_limit = delta
        if not changed_projs and not removed_projs: return base_verdicts.candidates
        if any_crossed_limit: return None
        old_symbols = {c.symbol for p in (*old_changed, *removed_projs) for c in p.classes}
        new_symbols = {c.symbol for p in changed_projs for c in p.classes}
        classes, base_bodies, base_index, cur_index = bodies.classes_by_symbol, base_verdicts.bodies, base_verdicts.class_index, self.class_index
        _SEMANTIC_ATTRS = ('resolved_base_symbols', 'base_references', 'direct_base_count', 'base_references_are_complete', 'mro_bases_are_static', 'metaclass_names', 'class_keyword_names', 'class_header_is_reconstructible', 'declares_autoregister_meta', 'is_final', 'is_abstract', 'abstract_method_names', 'method_names', 'type_parameter_names', 'enum_declaration', 'base_argument_sources', 'declared_base_names', 'registry_facts', 'star_resolution', 'class_decorators_are_promotion_safe')
        def _class_semantics_equal(sym: str) -> bool:
            if (old_cls := base_index.class_for(sym)) is None or (cur_cls := cur_index.class_for(sym)) is None: return False
            if old_cls == cur_cls: return True
            if any(getattr(old_cls, a) != getattr(cur_cls, a) for a in _SEMANTIC_ATTRS) or old_cls.dataclass_declaration.semantics_key() != cur_cls.dataclass_declaration.semantics_key(): return False
            if (old_in := sym in base_bodies.classes_by_symbol) != (sym in classes): return False
            if old_in:
                old_decls, cur_decls = base_bodies.declarations_of(sym), bodies.declarations_of(sym)
                if old_decls.keys() != cur_decls.keys() or any(not old_d.same_declaration_as(cur_d) or old_d.identities != cur_d.identities or old_d.kind is not cur_d.kind for name, old_d in old_decls.items() for cur_d in (cur_decls[name],)): return False
            return True
        direct_changed: set[str] = set()
        line_only_changed: set[str] = set()
        for sym in old_symbols | new_symbols:
            if sym not in old_symbols or sym not in new_symbols or not _class_semantics_equal(sym): direct_changed.add(sym)
            elif base_index.class_for(sym) != cur_index.class_for(sym): line_only_changed.add(sym)
        mro_changed: set[str] = set(direct_changed)
        for sym in direct_changed:
            mro_changed.update(base_index.descendant_symbols(sym))
            mro_changed.update(cur_index.descendant_symbols(sym))
        affected_bases: set[str] = set()
        for sym in mro_changed:
            if (old_cls := base_index.class_for(sym)) is not None: affected_bases.update(old_cls.resolved_base_symbols)
            if (cur_cls := cur_index.class_for(sym)) is not None: affected_bases.update(cur_cls.resolved_base_symbols)
        sole_base_changed: set[str] = set()
        owner_identities_changed: set[tuple[str, ...]] = set(changed_identities)
        for base_sym in affected_bases:
            old_children, cur_children = base_index.children_by_symbol.get(base_sym, ()), cur_index.children_by_symbol.get(base_sym, ())
            if old_children != cur_children:
                if len(old_children) <= 2 or len(cur_children) <= 2: sole_base_changed.update(old_children, cur_children)
                if bool(old_children) != bool(cur_children):
                    for idx_ref, b_ref in ((cur_index, bodies), (base_index, base_bodies)):
                        for sym in (base_sym, *idx_ref.ancestor_symbols(base_sym)):
                            if sym in b_ref.classes_by_symbol:
                                for decl in b_ref.declarations_of(sym).values(): owner_identities_changed.update(decl.identities)
        changed_axis_names_by_base: dict[str, set[str]] = {}
        for sym in direct_changed:
            old_cls, cur_cls = base_index.class_for(sym), cur_index.class_for(sym)
            old_bases = set(old_cls.resolved_base_symbols) if old_cls is not None else set()
            cur_bases = set(cur_cls.resolved_base_symbols) if cur_cls is not None else set()
            old_decls = base_bodies.declarations_of(sym) if sym in base_bodies.classes_by_symbol else {}
            cur_decls = bodies.declarations_of(sym) if sym in classes else {}
            all_names = set(old_decls) | set(cur_decls)
            for base_sym in old_bases ^ cur_bases:
                if all_names: changed_axis_names_by_base.setdefault(base_sym, set()).update(all_names)
            if (shared_bases := old_bases & cur_bases) and (diff_names := {name for name in all_names if (old_d := old_decls.get(name)) is None or (cur_d := cur_decls.get(name)) is None or not old_d.same_declaration_as(cur_d)}):
                for base_sym in shared_bases: changed_axis_names_by_base.setdefault(base_sym, set()).update(diff_names)
        old_by_path = {p.file_path: p for p in (*old_changed, *removed_projs)}
        new_by_path = {p.file_path: p for p in changed_projs}
        graph_changed_modules: set[str] = set()
        order_changed = False
        dirty_order_classes: set[str] = set()
        changed_ref_names: set[str] = set()
        base_aliases, cur_aliases = base_verdicts.import_aliases_by_module, self.import_aliases_by_module
        all_module_names = frozenset(base_aliases) | frozenset(cur_aliases)
        def _scanned_imports_of(aliases: Iterable[tuple[str, str]], own_mod: str) -> frozenset[str]:
            return frozenset(cand for _local, target in aliases for parts in (target.split("."),) for length in range(1, len(parts) + 1) if (cand := ".".join(parts[:length])) in all_module_names and cand != own_mod)
        def _record_ref_names(refs: Iterable[CompactClassReference]) -> None:
            for ref in refs:
                changed_ref_names.update(ref.reference_parts)
                if ref.tested_subclass: changed_ref_names.update(ref.tested_subclass)
        for path in old_by_path.keys() | new_by_path.keys():
            old_p, new_p = old_by_path.get(path), new_by_path.get(path)
            if old_p is None or new_p is None:
                p = new_p if new_p is not None else old_p
                assert p is not None
                graph_changed_modules.add(p.module_name)
                if p.field_order_summaries: order_changed = True
                _record_ref_names(p.class_references)
                for script in p.script_scopes: _record_ref_names(script.class_references)
                for local_name, target in p.import_aliases: changed_ref_names.update((local_name, target.rpartition(".")[2]))
                continue
            if old_p.class_references != new_p.class_references:
                old_counts, new_counts = Counter(old_p.class_references), Counter(new_p.class_references)
                _record_ref_names((old_counts - new_counts).elements())
                _record_ref_names((new_counts - old_counts).elements())
            if old_p.import_aliases != new_p.import_aliases:
                if _scanned_imports_of(old_p.import_aliases, old_p.module_name) != _scanned_imports_of(new_p.import_aliases, new_p.module_name): graph_changed_modules.add(new_p.module_name)
                old_alias_map, new_alias_map = dict(old_p.import_aliases), dict(new_p.import_aliases)
                changed_local_names: set[str] = set()
                for local_name in old_alias_map.keys() | new_alias_map.keys():
                    old_t, new_t = old_alias_map.get(local_name), new_alias_map.get(local_name)
                    if old_t != new_t:
                        changed_local_names.add(local_name)
                        changed_ref_names.add(local_name)
                        if old_t is not None: changed_ref_names.update((old_t.rpartition(".")[2], followed_reexports(old_t, base_aliases).rpartition(".")[2]))
                        if new_t is not None: changed_ref_names.update((new_t.rpartition(".")[2], followed_reexports(new_t, cur_aliases).rpartition(".")[2]))
                if changed_local_names:
                    _record_ref_names(ref for ref in (*old_p.class_references, *new_p.class_references) if (ref.reference_parts and ref.reference_parts[0] in changed_local_names) or (ref.tested_subclass and ref.tested_subclass[0] in changed_local_names))
            if old_p.script_scopes != new_p.script_scopes:
                graph_changed_modules.add(new_p.module_name)
                for script in (*old_p.script_scopes, *new_p.script_scopes):
                    _record_ref_names(script.class_references)
                    for local_name, target in script.import_aliases: changed_ref_names.update((local_name, target.rpartition(".")[2]))
            if old_p.field_order_summaries != new_p.field_order_summaries:
                old_active = {s.symbol: s for s in old_p.field_order_summaries if s.reads or s.handed}
                new_active = {s.symbol: s for s in new_p.field_order_summaries if s.reads or s.handed}
                if old_active != new_active:
                    for sym in old_active.keys() | new_active.keys():
                        os_, ns_ = old_active.get(sym), new_active.get(sym)
                        if os_ == ns_: continue
                        if os_ is not None and ns_ is not None and replace(os_, line=0) == replace(ns_, line=0):
                            if ns_.class_symbol is not None and base_verdicts.field_order_reads.first_read(ns_.class_symbol) is not None: dirty_order_classes.add(ns_.class_symbol)
                            continue
                        if (cls_sym := ((ns_.class_symbol if ns_ is not None else None) or (os_.class_symbol if os_ is not None else None))) is None:
                            if any(any(h.callee == sym for h in other_s.handed) for other_s in base_verdicts.field_order_reads.by_symbol.values()) or any(any(h.callee == sym for h in s.handed) for p_ch in changed_projs for s in p_ch.field_order_summaries):
                                order_changed = True
                                break
                            continue
                        method_name = ns_.name if ns_ is not None else os_.name  # type: ignore[union-attr]
                        if any(other_s.class_symbol != cls_sym and any(h.callee == sym or h.receiver_method == method_name for h in other_s.handed) for other_s in base_verdicts.field_order_reads.by_symbol.values()):
                            order_changed = True
                            break
                        dirty_order_classes.add(cls_sym)
        if changed_ref_names:
            for tail, extras in base_verdicts.uses.extra_part_names_by_tail.items():
                if not changed_ref_names.isdisjoint(extras): changed_ref_names.add(tail)
            for p in changed_projs:
                for local_name, target in p.import_aliases:
                    if local_name != (tail := target.rpartition(".")[2]) and local_name in changed_ref_names: changed_ref_names.add(tail)
        dirty_symbols: set[str] = set(mro_changed) | sole_base_changed | dirty_order_classes | line_only_changed
        for sym in dirty_order_classes: dirty_symbols.update(base_index.descendant_symbols(sym), cur_index.descendant_symbols(sym))
        for name in changed_ref_names: dirty_symbols.update(base_index.symbols_by_simple_name.get(name, ()), cur_index.symbols_by_simple_name.get(name, ()))
        graph_affected_cache: dict[str, bool] = {}
        graph_topology_changed = False
        changed_reach_targets: frozenset[str] = frozenset()
        if graph_changed_modules:
            base_mi, cur_mi = base_verdicts.module_imports, self.module_imports
            if base_mi.package_modules != cur_mi.package_modules or base_mi.imports.keys() != cur_mi.imports.keys(): graph_topology_changed = True
            else: changed_reach_targets = frozenset(t for mod in graph_changed_modules for t in (base_mi.reachable(mod) ^ cur_mi.reachable(mod)))
        def _module_sees_graph_change(module_name: str) -> bool:
            if not graph_changed_modules: return False
            if module_name in graph_changed_modules or graph_topology_changed: return True
            if not changed_reach_targets: return False
            if (cached_hit := graph_affected_cache.get(module_name)) is None:
                base_reach, cur_reach = base_verdicts.module_imports.reachable(module_name), self.module_imports.reachable(module_name)
                cached_hit = module_name in changed_reach_targets or base_reach != cur_reach or not cur_reach.isdisjoint(changed_reach_targets)
                graph_affected_cache[module_name] = cached_hit
            return cached_hit
        live_affected = frozenset(sym for sym in (mro_changed | sole_base_changed) if sym in classes)
        holders, limit = bodies.holders, bodies.holder_limit
        def _shares_pairing_identity(first_sym: str, second_sym: str) -> bool:
            first_decls, second_decls = bodies.declarations_of(first_sym), bodies.declarations_of(second_sym)
            return any((grp := holders.get(ident)) is not None and len(grp) <= limit and first_sym in grp and second_sym in grp for shared_name in first_decls.keys() & second_decls.keys() for ident in first_decls[shared_name].identities)
        direct_pairs: set[tuple[str, str]] = set()
        for ident in changed_identities:
            if 2 <= len(group := holders.get(ident, ())) <= limit:
                for sym in group:
                    if sym in new_symbols or sym in live_affected:
                        for other in group:
                            if other != sym: direct_pairs.add((sym, other) if sym < other else (other, sym))
        for sym in live_affected:
            for decl in bodies.declarations_of(sym).values():
                for ident in decl.identities:
                    if 2 <= len(group := holders.get(ident, ())) <= limit:
                        for other in group:
                            if other != sym: direct_pairs.add((sym, other) if sym < other else (other, sym))
        axis_dirty_pairs: set[tuple[str, str]] = set()
        for base_sym, changed_names in changed_axis_names_by_base.items():
            by_name: dict[str, list[str]] = {}
            for child in cur_index.children_by_symbol.get(base_sym, ()):
                if child in classes:
                    child_decls = bodies.declarations_of(child)
                    for name in changed_names:
                        if name in child_decls: by_name.setdefault(name, []).append(child)
            for members in by_name.values():
                for i, first_sym in enumerate(members):
                    for second_sym in members[i + 1:]:
                        pair = (first_sym, second_sym) if first_sym < second_sym else (second_sym, first_sym)
                        axis_dirty_pairs.add(pair)
                        if _shares_pairing_identity(first_sym, second_sym): direct_pairs.add(pair)
        inh_pairs: set[tuple[str, str]] = set(self._inheriting_pairs_of(live_affected))
        for holder in live_affected:
            holder_family = {holder, *cur_index.ancestor_symbols(holder), *cur_index.descendant_symbols(holder)}
            for decl in bodies.declarations_of(holder).values():
                for ident in decl.identities:
                    if len(group := holders.get(ident, ())) <= limit:
                        for owner in group:
                            if owner != holder:
                                for desc in cur_index.descendant_symbols(owner):
                                    if desc in classes and desc not in holder_family: inh_pairs.add((holder, desc) if holder < desc else (desc, holder))
        for first, second, was_direct in base_pairs:
            if first not in classes or second not in classes: continue
            if was_direct:
                if (first, second) not in direct_pairs and _shares_pairing_identity(first, second): direct_pairs.add((first, second))
            else: inh_pairs.add((first, second))
        def _can_reuse_cached(first: str, second: str, rungs: tuple[ClassOverlapCandidate, ...]) -> bool:
            if first in dirty_symbols or second in dirty_symbols or (first, second) in axis_dirty_pairs: return False
            first_decls, second_decls = bodies.declarations_of(first), bodies.declarations_of(second)
            for shared in rungs[0].overlap.shared:
                if shared.first_owner.symbol in dirty_symbols or shared.second_owner.symbol in dirty_symbols: return False
                if owner_identities_changed:
                    d1 = (first_decls if shared.first_owner.symbol == first else bodies.declarations_of(shared.first_owner.symbol)).get(shared.name)
                    d2 = (second_decls if shared.second_owner.symbol == second else bodies.declarations_of(shared.second_owner.symbol)).get(shared.name)
                    if (d1 is not None and not owner_identities_changed.isdisjoint(d1.identities)) or (d2 is not None and not owner_identities_changed.isdisjoint(d2.identities)): return False
            for rung in rungs:
                if rung.owner.symbol in dirty_symbols or rung.owner.symbol not in classes or rung.restating.symbol in dirty_symbols or rung.restating.symbol not in classes: return False
                if rung.co_restating is not None and (rung.co_restating.symbol in dirty_symbols or rung.co_restating.symbol not in classes): return False
                if rung.move is ExtractMixin or rung.owner_candidates:
                    if order_changed: return False
                    if graph_changed_modules and (_module_sees_graph_change(rung.owner.module_name) or _module_sees_graph_change(rung.restating.module_name) or (rung.co_restating is not None and _module_sees_graph_change(rung.co_restating.module_name))): return False
                    for owner_cand in rung.owner_candidates:
                        if not dirty_symbols.isdisjoint(owner_cand.composers) or not dirty_symbols.isdisjoint(owner_cand.subject): return False
                        if graph_changed_modules and any((indexed := cur_index.class_for(sym)) is not None and _module_sees_graph_change(indexed.module_name) for sym in (*owner_cand.composers, *owner_cand.subject)): return False
            return True
        base_direct_set = {(first, second) for first, second, was_direct in base_pairs if was_direct}
        base_inh_set = {(first, second) for first, second, was_direct in base_pairs if not was_direct}
        candidates: list[ClassOverlapCandidate] = []
        judged: set[tuple[str, str]] = set()
        for first, second in sorted(direct_pairs):
            if (cached := base_by_pair.get((first, second))) is None:
                if (first, second) in base_direct_set and first not in mro_changed and second not in mro_changed and (first, second) not in axis_dirty_pairs: continue
            elif cached[0] and _can_reuse_cached(first, second, cached[1]):
                candidates.extend(cached[1])
                judged.add((first, second))
                continue
            if (candidate := self.verdict(bodies.overlap(first, second))) is not None:
                candidates.extend(candidate.rungs)
                judged.add((first, second))
        floor_declarations = REPORTED.declarations
        for first, second in sorted(inh_pairs - judged):
            if (cached := base_by_pair.get((first, second))) is None:
                if (first, second) in base_inh_set and first not in mro_changed and second not in mro_changed and (first, second) not in axis_dirty_pairs: continue
            elif not cached[0] and _can_reuse_cached(first, second, cached[1]):
                candidates.extend(cached[1])
                continue
            first_resolved, second_resolved = self.resolved_declarations(first), self.resolved_declarations(second)
            if not (shared_names := first_resolved.keys() & second_resolved.keys()): continue
            if len(shared_names) < floor_declarations and not (bodies.declarations_of(first).keys() <= shared_names) and not (bodies.declarations_of(second).keys() <= shared_names): continue
            first_ancestors, second_ancestors = self.class_index.ancestor_symbols(first), self.class_index.ancestor_symbols(second)
            if not any((fo := first_resolved[n].owner.symbol) != (so := second_resolved[n].owner.symbol) and (fo == first or so == second) and not (fo == first and so == second) and fo not in second_ancestors and so not in first_ancestors for n in shared_names): continue
            overlap = bodies.overlap(first, second).with_inherited(first_resolved, second_resolved, first_ancestors=first_ancestors, second_ancestors=second_ancestors)
            if overlap.inherited and (overlap.first_is_contained or overlap.second_is_contained or len(overlap.shared) >= floor_declarations) and not self._restated_through_an_ancestor(overlap) and (candidate := self.verdict(overlap)) is not None:
                candidates.extend(candidate.rungs)
        return tuple(candidates)
    def candidates_touching(self, symbols: frozenset[str]) -> tuple[ClassOverlapCandidate, ...]:
        if 'candidates' in self.__dict__: found = self.candidates
        else:
            if symbols not in (touching := self.__dict__.setdefault('_candidates_touching', {})):
                touching[symbols] = self.judged(self.bodies.overlaps_sharing_with(symbols), self._inheriting_pairs_of(self._inheritors_pairing_with(symbols)))
            found = touching[symbols]
        return tuple((candidate for candidate in found if not symbols.isdisjoint((candidate.owner.symbol, *candidate.restating_symbols))))
    def requested_verdict(self, first: str, second: str) -> ClassOverlapCandidate | None: return self.verdict(self.bodies.overlap(first, second), NO_FLOOR)
    def requested_as(self, first: str, second: str, move: type[ClassOverlapMove]) -> ClassOverlapCandidate | None: return self.verdict(self.bodies.overlap(first, second), MoveRequest(move=move))
    def requested_extractions_restating(self, anchor: str, names: Iterable[str]) -> Iterator[ClassOverlapCandidate]:
        holders = [frozenset(self.bodies.holders.get(self.declaration(anchor, name).require_proved(f'`{anchor}.{name}`').identity, ())) for name in names]
        for other in sorted(frozenset.intersection(*holders) - {anchor} if holders else frozenset()):
            if (verdict := self.verdict(self.bodies.overlap(anchor, other), EXTRACTION)) is not None: yield from verdict.rungs
    def judged(self, overlaps: Iterable[ClassBodyOverlap], inheriting_pairs: frozenset[tuple[str, str]]) -> tuple[ClassOverlapCandidate, ...]:
        direct_cache: dict[tuple[str, str], tuple[ClassOverlapCandidate, ...] | None] = self.__dict__.setdefault('_judged_direct_pairs', {})
        inh_cache: dict[tuple[str, str], tuple[ClassOverlapCandidate, ...]] = self.__dict__.setdefault('_judged_inheriting_pairs', {})
        candidates: list[ClassOverlapCandidate] = []
        judged: set[tuple[str, str]] = set()
        for overlap in overlaps:
            if (pair_key := (overlap.first.symbol, overlap.second.symbol)) in direct_cache: cached_rungs = direct_cache[pair_key]
            else:
                candidate = self.verdict(overlap)
                cached_rungs = candidate.rungs if candidate is not None else None
                direct_cache[pair_key] = cached_rungs
            if cached_rungs is not None:
                candidates.extend(cached_rungs)
                judged.add(pair_key)
        floor_declarations = REPORTED.declarations
        for first, second in sorted(inheriting_pairs - judged):
            if (cached_inh := inh_cache.get((pair_key := (first, second)))) is not None:
                if cached_inh: candidates.extend(cached_inh)
                continue
            first_resolved = self.resolved_declarations(first)
            second_resolved = self.resolved_declarations(second)
            if not (shared_names := (first_resolved.keys() & second_resolved.keys())):
                inh_cache[pair_key] = ()
                continue
            if len(shared_names) < floor_declarations and (not self.bodies.declarations_of(first).keys() <= shared_names) and (not self.bodies.declarations_of(second).keys() <= shared_names):
                inh_cache[pair_key] = ()
                continue
            first_ancestors = self.class_index.ancestor_symbols(first)
            second_ancestors = self.class_index.ancestor_symbols(second)
            has_candidate_inherited = False
            for name in shared_names:
                if (first_owner := first_resolved[name].owner.symbol) == (second_owner := second_resolved[name].owner.symbol) or (first_owner != first and second_owner != second) or (first_owner == first and second_owner == second) or (first_owner in second_ancestors) or (second_owner in first_ancestors):
                    continue
                has_candidate_inherited = True
                break
            if not has_candidate_inherited:
                inh_cache[pair_key] = ()
                continue
            if (overlap := self.bodies.overlap(first, second).with_inherited(first_resolved, second_resolved, first_ancestors=first_ancestors, second_ancestors=second_ancestors)).inherited and (overlap.first_is_contained or overlap.second_is_contained or len(overlap.shared) >= floor_declarations) and (not self._restated_through_an_ancestor(overlap)) and ((candidate := self.verdict(overlap)) is not None):
                inh_rungs = candidate.rungs
                inh_cache[pair_key] = inh_rungs
                candidates.extend(inh_rungs)
            else: inh_cache[pair_key] = ()
        return tuple(candidates)
    def resolved_declarations(self, symbol: str) -> Mapping[str, ResolvedClassBodyDeclaration]:
        if symbol not in (resolved := self.__dict__.setdefault('_resolved_declarations', {})):
            resolved[symbol] = self.bodies.resolved_declarations_of(self.class_index.mro_authority.lookup_prefix(symbol)) if symbol in self.bodies.classes_by_symbol else {}
        return resolved[symbol]
    def declared_through_ancestry(self, symbol: str) -> Mapping[str, ResolvedClassBodyDeclaration]:
        found: dict[str, ResolvedClassBodyDeclaration] = {}
        for declaring in (symbol, *self.class_index.ancestor_symbols(symbol)):
            if (indexed := self.bodies.classes_by_symbol.get(declaring)) is None: continue
            for name, declaration in self.bodies.declarations_of(declaring).items(): found.setdefault(name, ResolvedClassBodyDeclaration(declaration, indexed))
        return found
    def _restated_through_an_ancestor(self, overlap: ClassBodyOverlap) -> bool:
        for indexed_class, owners in ((overlap.first, {shared.name: shared.first_owner.symbol for shared in overlap.shared}), (overlap.second, {shared.name: shared.second_owner.symbol for shared in overlap.shared})):
            for ancestor in self.class_index.ancestor_symbols(indexed_class.symbol):
                resolved = self.resolved_declarations(ancestor)
                if all((name in resolved and resolved[name].owner.symbol == owner for name, owner in owners.items())): return True
        return False
    def declaration(self, symbol: str, name: str) -> ProvedClassBodyDeclaration | UnprovedClassBodyDeclaration: return self.resolved_declarations(symbol)[name].declaration
    def copyable_block_fields(self, symbol: str, block: Iterable[str]) -> frozenset[str]:
        resolved = self.resolved_declarations(symbol)
        field_names: set[str] = {name for name in block if not ((found := resolved.get(name)) is None or not found.declaration.kind.is_field) if not ((field_decl := next((item for item in found.owner.dataclass_declaration.fields if item.name == name), None)) is not None and (not field_decl.role.contributes_semantic_field) and field_decl.role.has_known_field_position)}
        return frozenset(field_names)
    def block_fields(self, symbol: str, block: Iterable[str]) -> frozenset[str]:
        resolved = self.resolved_declarations(symbol)
        return frozenset((name for name in self.copyable_block_fields(symbol, block) if resolved[name].owner.dataclass_declaration.generates_construction))
    def _inheriting_pairs_of(self, symbols: Iterable[str]) -> frozenset[tuple[str, str]]:
        cached_by_symbol: dict[str, tuple[tuple[str, str], ...]] = self.__dict__.setdefault('_inheriting_pairs_by_symbol', {})
        pairs: set[tuple[str, str]] = set()
        missing: list[str] = []
        for symbol in symbols:
            if (hit := cached_by_symbol.get(symbol)) is not None: pairs.update(hit)
            else: missing.append(symbol)
        if not missing: return frozenset(pairs)
        class_index = self.class_index
        holder_limit = self.bodies.holder_limit
        symbol_items: list[tuple[str, set[str], list[tuple[str, tuple[ClassBodyDeclarationIdentity, ...]]]]] = []
        wanted_names: set[str] = set()
        wanted_identities: set[ClassBodyDeclarationIdentity] = set()
        for symbol in missing:
            if not (ancestors := class_index.ancestor_symbols(symbol)):
                cached_by_symbol[symbol] = ()
                continue
            family = {symbol, *ancestors, *class_index.descendant_symbols(symbol)}
            inherited_entries: list[tuple[str, tuple[ClassBodyDeclarationIdentity, ...]]] = []
            for name, resolved in self.resolved_declarations(symbol).items():
                if resolved.owner.symbol == symbol: continue
                if (identities := resolved.declaration.identities):
                    inherited_entries.append((name, identities))
                    wanted_names.add(name)
                    wanted_identities.update(identities)
            if inherited_entries: symbol_items.append((symbol, family, inherited_entries))
            else: cached_by_symbol[symbol] = ()
        if not symbol_items: return frozenset(pairs)
        holders_map = self.bodies.holders_for_identities(frozenset(wanted_names), frozenset(wanted_identities))
        for symbol, family, inherited_entries in symbol_items:
            sym_pairs: set[tuple[str, str]] = {(holder, symbol) if holder < symbol else (symbol, holder) for _name, identities in inherited_entries for identity in identities if not len((holders := holders_map.get(identity, ()))) > holder_limit for holder in holders if holder not in family}
            cached_by_symbol[symbol] = tuple(sym_pairs)
            pairs.update(sym_pairs)
        return frozenset(pairs)
    def _inheritors_pairing_with(self, symbols: frozenset[str]) -> tuple[str, ...]:
        found: dict[str, None] = dict.fromkeys((symbol for symbol in symbols if symbol in self.bodies.classes_by_symbol))
        wanted_names: set[str] = set()
        wanted_identities: list[ClassBodyDeclarationIdentity] = []
        for symbol in tuple(found):
            for name, declaration in self.bodies.declarations_of(symbol).items():
                if (identities := declaration.identities):
                    wanted_names.add(name)
                    wanted_identities.extend(identities)
        if not wanted_identities: return tuple(found)
        holders_map = self.bodies.holders_for_identities(frozenset(wanted_names), frozenset(wanted_identities))
        for identity in wanted_identities:
            if len((holders := holders_map.get(identity, ()))) > self.bodies.holder_limit: continue
            for owner in holders: found.update(dict.fromkeys((descendant for descendant in self.class_index.descendant_symbols(owner) if descendant in self.bodies.classes_by_symbol)))
        return tuple(found)
    def resolved(self, indexed_class: CompactIndexedClass) -> CompactIndexedClass: return self.class_index.class_for(indexed_class.symbol) or indexed_class
    def verdict(self, overlap: ClassBodyOverlap, floor: ReportingFloor=REPORTED) -> ClassOverlapCandidate | None:
        if (ladder := self.ladder(overlap, floor)) is None or ladder.rungs[-1].repairs: return ladder
        agreeing = overlap.agreeing_names
        parts = (overlap.matching_names, agreeing, frozenset((shared.name for shared in overlap.shared if shared.name in agreeing and (not shared.kind.is_field))))
        tried: set[frozenset[str]] = {frozenset((shared.name for shared in overlap.shared))}
        for part in parts:
            if not part or part in tried: continue
            tried.add(part)
            if (below := self.ladder(self.declaring(overlap, part).restricted(part), replace(floor, weight=NO_FLOOR.weight, declarations=min(floor.declarations, PART_DECLARATIONS)))) is None or not below.rungs[-1].repairs:
                continue
            lowest = ladder.rungs[-1]
            refusals = tuple({receipt.detail: receipt for receipt in (*lowest.refusals, *(receipt for owner in lowest.owner_candidates for receipt in owner.refusals))}.values())
            withheld = sorted(frozenset((shared.name for shared in overlap.shared)) - part)
            return ladder.ending_with(replace(below, receipts=(*below.receipts, Receipt(OverlapReceiptKind.STRONGER_MOVE_NEEDS, 'the whole block would need: ' + '; '.join((receipt.detail for receipt in refusals)) + f", so the repair moves {', '.join((f'`{name}`' for name in sorted(part)))} " + f"and each class keeps {', '.join((f'`{name}`' for name in withheld))}", tuple((location for receipt in refusals for location in receipt.evidence))))))
        return ladder
    def declaring(self, overlap: ClassBodyOverlap, names: frozenset[str]) -> ClassBodyOverlap:
        if len((owners := frozenset(((shared.first_owner.symbol, shared.second_owner.symbol) for shared in overlap.shared if shared.name in names)))) != 1: return overlap
        (first, second), = owners
        return overlap if (first, second) == (overlap.first.symbol, overlap.second.symbol) else self.bodies.overlap(first, second)
    def ladder(self, overlap: ClassBodyOverlap, floor: ReportingFloor=REPORTED) -> ClassOverlapCandidate | None:
        if not overlap.first_is_contained and (not overlap.second_is_contained) and (len(overlap.shared) < floor.declarations): return None
        first, second = (self.resolved(overlap.first), self.resolved(overlap.second))
        if second.symbol in self.class_index.ancestor_symbols(first.symbol) or first.symbol in self.class_index.ancestor_symbols(second.symbol): return None
        members = frozenset((*first.direct_enum_member_names, *second.direct_enum_member_names))
        axis = self.family_axis_names(first, second, overlap)
        extractable = tuple((shared for shared in overlap.shared if shared.name not in members and shared.name not in axis))
        shared_receipts = tuple((Receipt(shared.kind.shared_receipt, shared.receipt_text, _shared_locations(shared)) for shared in extractable))
        differing_receipts = tuple((Receipt(OverlapReceiptKind.DECLARATION_DIFFERS, f'`{shared.name}` is declared differently in each class: one declaration cannot serve both, so the repair keeps each declaration', _shared_locations(shared)) for shared in extractable if shared.declaration_differs))
        axis_receipts = tuple((Receipt(OverlapReceiptKind.FAMILY_AXIS_VALUE, f"`{shared.name}` is equal here but `{axis[shared.name]}` answers it differently: a row of the family's value table, not a shared block", _shared_locations(shared)) for shared in overlap.shared if shared.name in axis))
        if sum((receipt.weight for receipt in shared_receipts)) < floor.weight: return None
        if not members and (overlap.first_is_contained or overlap.second_is_contained):
            shape = ClassOverlapShape.DUPLICATE_CLASS
            _first, _second = (self.resolved(overlap.first), self.resolved(overlap.second))
            owner, restating = (_first, _second) if overlap.first_is_contained and (not overlap.second_is_contained) else (_second, _first) if overlap.second_is_contained and (not overlap.first_is_contained) else tuple(sorted((_first, _second), key=lambda item: (len(item.resolved_base_symbols), -len(self.uses.consumers_of(item)), item.symbol)))
            move = DeleteAndRedirect if overlap.first_is_contained and overlap.second_is_contained and owner.base_resolution_is_complete and restating.base_resolution_is_complete and (set(restating.resolved_base_symbols) <= set(owner.resolved_base_symbols)) and (_construction(owner) == _construction(restating)) else ComposeExisting
            co_restating = None
        elif len(extractable) >= floor.declarations:
            shape = ClassOverlapShape.MISSING_MIXIN
            if (existing := self.existing_owner(first, second, extractable)) is not None:
                owner, restating, co_restating = (existing, first, second)
                move = ComposeExisting
            else:
                owner, restating = self._ordered_by_dependency(first, second)
                co_restating = None
                move = PromoteToSharedBase if self.sole_shared_base(first, second, tuple((shared.name for shared in extractable))) is not None else ExtractMixin
        else: return None
        judged = self._candidate(overlap, shape, floor.judged_repair(PairRepair(move, owner, restating, co_restating), first, second), extractable, members, shared_receipts, (*axis_receipts, *differing_receipts))
        return judged if judged.permitted or judged.keyword_cure else judged.move.finish_ladder_candidate(judged, overlap, shape, extractable, members, shared_receipts, self, first, second, axis_receipts, differing_receipts)
    def _candidate(self, overlap: ClassBodyOverlap, shape: ClassOverlapShape, repair: PairRepair, extractable: tuple[SharedClassBodyDeclaration, ...], members: frozenset[str], shared_receipts: tuple[Receipt, ...], difference_receipts: tuple[Receipt, ...]) -> ClassOverlapCandidate:
        first, second = (self.resolved(overlap.first), self.resolved(overlap.second))
        move, owner, restating, co_restating = repair
        checked_classes = move.checked_construction_classes(first, second, owner)
        consumer_receipts = self._consumer_receipts(first, second)
        family_receipts = self._family_receipts(first, second)
        return ClassOverlapCandidate(shape=shape, move=move, owner=owner, restating=restating, overlap=overlap, co_restating=co_restating, has_incompatible_base_regime=self._has_incompatible_base_regime(checked_classes), owner_candidates=move.overlap_owner_candidates(first, second, self, extractable), receipts=self._with_package_boundary_receipt(first, second, extractable, family_receipts, consumer_receipts, (*shared_receipts, *(() if co_restating is None else (Receipt(OverlapReceiptKind.EXISTING_OWNER, f'`{owner.qualname}` already declares the block; both classes restate it', (_location(owner),)),)), *difference_receipts, *self._inherited_receipts(overlap, move.inherited_checked_symbols(overlap, owner, restating, co_restating)), *(() if len(extractable) >= FEW_SHARED_DECLARATIONS else (Receipt(OverlapReceiptKind.FEW_DECLARATIONS, f'only {len(extractable)} shared declaration(s)', (_location(first), _location(second))),)), *self._member_receipts(overlap, members), *tuple((Receipt(OverlapReceiptKind.KEPT_DIFFERENCE, f'`{divergent.name}` answers differently and stays in each class', (_location(overlap.first, divergent.first.line, divergent.name), _location(overlap.second, divergent.second.line, divergent.name))) for divergent in overlap.divergent)), *consumer_receipts, *family_receipts, *self._construction_receipts(first, second, move, owner, tuple((shared.name for shared in extractable))), *self._identity_receipts(owner, restating, move), *self._supplied_member_receipts(move, owner, tuple((composer for composer in (restating, co_restating) if composer is not None)), frozenset((shared.name for shared in overlap.shared))), *move.field_order_receipts(owner, tuple((composer for composer in (restating, co_restating) if composer is not None)), self), *(self._positional_construction_receipts(move, (first, second)) if not move.creates_new_mixin else ()))))
    @cached_property
    def module_imports(self) -> ModuleImportGraph:
        if ScanCache.active() is not None:
            slots = _base_class_overlap_verdicts_slots()
            if (base_entry := (slots.get(self._is_settled_projections) or next(iter(slots.values()), None))) is not None and (base_verdicts := base_entry[0]) is not self and ('module_imports' in base_verdicts.__dict__):
                base_mi = base_verdicts.module_imports
                base_by_mod = {p.module_name: p for p in base_verdicts.projections}
                if len(self.projections) == len(base_by_mod) and all((p.module_name in base_by_mod for p in self.projections)):
                    changed = [p for p in self.projections if (old_p := base_by_mod[p.module_name]) is not p and old_p.import_aliases is not p.import_aliases and (old_p.import_aliases != p.import_aliases)]
                    if not changed: return base_mi
                    modules = frozenset(base_mi.imports)
                    repo_roots = frozenset((module.split('.', 1)[0] for module in modules))
                    stdlib_roots = sys.stdlib_module_names
                    new_imports = dict(base_mi.imports)
                    new_ext_roots = dict(base_mi.direct_external_roots)
                    dirty: set[str] = set()
                    for p in changed:
                        mod = p.module_name
                        targets: set[str] = set()
                        ext_roots: set[str] = set()
                        for target in dict(p.import_aliases).values():
                            parts = target.split('.')
                            targets.update((cand for length in range(1, len(parts) + 1) if (cand := '.'.join(parts[:length])) in modules and cand != mod))
                            if target and (root := parts[0]) not in stdlib_roots and (root not in repo_roots): ext_roots.add(root)
                        frozen = frozenset(targets)
                        frozen_ext = frozenset(ext_roots)
                        if frozen != base_mi.imports[mod] or frozen_ext != base_mi.direct_external_roots.get(mod, frozenset()):
                            new_imports[mod] = frozen
                            new_ext_roots[mod] = frozen_ext
                            dirty.add(mod)
                    if not dirty: return base_mi
                    graph = ModuleImportGraph(new_imports, direct_external_roots=new_ext_roots)
                    clean_reachable = {k: v for k, v in base_mi._reachable.items() if v.isdisjoint(dirty)}
                    graph._reachable.update(clean_reachable)
                    graph._transitive_external_roots.update(((k, v) for k, v in base_mi._transitive_external_roots.items() if k in clean_reachable))
                    return graph
        return ModuleImportGraph.from_aliases({module_name: tuple(aliases.values()) for module_name, aliases in self.import_aliases_by_module.items()})
    def owner_question(self, first: CompactIndexedClass, second: CompactIndexedClass, block: tuple[str, ...], weights: Mapping[str, float]) -> BlockOwnerQuestion:
        block_declarations = {name: self.declaration(first.symbol, name).require_proved(f'`{first.qualname}.{name}`') for name in block}
        identities = {name: declaration.identity for name, declaration in block_declarations.items()}
        def own_holders_of(name: str) -> frozenset[str]: return frozenset(self.bodies.holders.get(identities[name], ()))
        def holders_of(name: str) -> frozenset[str]:
            return frozenset((symbol for holder in self.bodies.holders.get(identities[name], ()) for symbol in (holder, *self.class_index.descendant_symbols(holder))))
        def declares_differently(symbol: str, name: str) -> bool:
            for declaring in (symbol, *self.class_index.ancestor_symbols(symbol)):
                if declaring not in self.bodies.classes_by_symbol: continue
                if (declaration := self.bodies.declarations_of(declaring).get(name)) is not None: return not declaration.same_declaration_as(block_declarations[name])
            return False
        def declared_names(symbol: str) -> frozenset[str]: return frozenset((name for declaring in (symbol, *self.class_index.ancestor_symbols(symbol)) if declaring in self.bodies.classes_by_symbol for name in self.bodies.declarations_of(declaring)))
        def constructions_of(symbol: str, positional: bool=False) -> tuple[SourceLocation, ...]: return () if (indexed_class := self.class_index.class_for(symbol)) is None else tuple((use.location for use in self.uses.constructions_of(indexed_class, positional=positional)))
        def copies_of(symbol: str) -> tuple[tuple[SourceLocation, tuple[str, ...]], ...]:
            return () if (indexed_class := self.class_index.class_for(symbol)) is None else tuple(((use.location, use.reference.copied_fields) for use in self.uses.uses_for(indexed_class.symbol) if use.role is ClassReferenceRole.CONSTRUCTION and use.reference.copied_fields))
        return BlockOwnerQuestion(first=first, second=second, block=block, weights=weights, copies_of=copies_of, holders_of=holders_of, own_holders_of=own_holders_of, declared_names=declared_names, required_fields=frozenset((name for name in block if block_declarations[name].kind is ClassBodyDeclarationKind.FIELD)), block_fields=self.block_fields(first.symbol, block) | self.block_fields(second.symbol, block), copyable_block_fields=self.copyable_block_fields(first.symbol, block) | self.copyable_block_fields(second.symbol, block), constructions_of=constructions_of, positional_constructions_of=lambda symbol: constructions_of(symbol, positional=True), same_construction=lambda one, other: self.construction_kept(one, other, block), declares_differently=declares_differently, class_for=self.class_index.class_for, ancestors_of=self.class_index.ancestor_symbols, descendants_of=self.class_index.descendant_symbols, consumers_of=self.uses.consumers_of, use_locations=self.uses.consumer_locations, imports=self.module_imports, field_order_read=self.field_order_reads.read_of, base_regime=COMPATIBLE_BASE_REGIME if not self._has_incompatible_base_regime((first, second)) else IncompatibleBaseRegime(detail=self._incompatible_base_regime_detail((first, second)), locations=(_location(first), _location(second))))
    def existing_owner(self, first: CompactIndexedClass, second: CompactIndexedClass, extractable: Sequence[SharedClassBodyDeclaration]) -> CompactIndexedClass | None:
        candidates: set[str] | None = None
        for shared in extractable:
            holders = {holder for identity in self.declaration(first.symbol, shared.name).identities for holder in self.bodies.holders.get(identity, ())}
            having = holders | {descendant for holder in holders for descendant in self.class_index.descendant_symbols(holder)}
            candidates = having if candidates is None else candidates & having
        excluded = {first.symbol, second.symbol, *self.class_index.ancestor_symbols(first.symbol), *self.class_index.ancestor_symbols(second.symbol), *self.class_index.descendant_symbols(first.symbol), *self.class_index.descendant_symbols(second.symbol)}
        options = sorted(((sum((len(self.bodies.declarations_of(symbol)) for symbol in (candidate, *self.class_index.ancestor_symbols(candidate)) if symbol in self.bodies.classes_by_symbol)), candidate) for candidate in (candidates or set()) - excluded if (indexed := self.class_index.class_for(candidate)) is not None and self.class_index.children_by_symbol.get(candidate) and (not indexed.declared_identity_reasons)))
        return self.class_index.class_for(options[0][1]) if options else None
    def _positional_construction_receipts(self, move: type[ClassOverlapMove], classes: Sequence[CompactIndexedClass]) -> tuple[Receipt, ...]: return move._positional_construction_receipts(classes, self)
    def _family_peers(self, first: CompactIndexedClass, second: CompactIndexedClass, excluded: frozenset[str]=frozenset()) -> set[str]:
        first_ancestors = set(self.class_index.ancestor_symbols(first.symbol))
        second_ancestors = set(self.class_index.ancestor_symbols(second.symbol))
        if not (shared_ancestors := (set(first.resolved_base_symbols) & set(second.resolved_base_symbols) | first_ancestors & second_ancestors)): return set()
        drop = excluded | {first.symbol, second.symbol} | first_ancestors | second_ancestors | set(self.class_index.descendant_symbols(first.symbol)) | set(self.class_index.descendant_symbols(second.symbol))
        return {_item for anc in shared_ancestors for _item in self.class_index.descendant_symbols(anc)} - drop
    def family_axis_names(self, first: CompactIndexedClass, second: CompactIndexedClass, overlap: ClassBodyOverlap) -> Mapping[str, str]:
        axis: dict[str, str] = {}
        family_peers = self._family_peers(first, second)
        first_declarations = self.bodies.declarations_of(first.symbol)
        for sibling in sorted(family_peers):
            if sibling not in self.bodies.classes_by_symbol: continue
            for name, declaration in self.bodies.declarations_of(sibling).items():
                if name not in axis and name in first_declarations and any((shared.name == name for shared in overlap.shared)) and (not declaration.same_declaration_as(first_declarations[name])):
                    axis[name] = sibling.rsplit('.', 1)[-1]
        for shared in overlap.shared:
            if shared.name in axis: continue
            if ((first_owner := self.resolved(shared.first_owner)).symbol, (second_owner := self.resolved(shared.second_owner)).symbol) == (first.symbol, second.symbol): continue
            owner_siblings = self._family_peers(first_owner, second_owner, excluded=frozenset((first.symbol, second.symbol)))
            if (owner_decl := self.bodies.declarations_of(first_owner.symbol).get(shared.name)) is None: continue
            for sibling in sorted(owner_siblings):
                if sibling not in self.bodies.classes_by_symbol: continue
                if (sib_decl := self.bodies.declarations_of(sibling).get(shared.name)) is not None and (not sib_decl.same_declaration_as(owner_decl)):
                    axis[shared.name] = sibling.rsplit('.', 1)[-1]
                    break
        return axis
    def sole_shared_base(self, first: CompactIndexedClass, second: CompactIndexedClass, block: Sequence[str]=()) -> CompactIndexedClass | None:
        candidates: list[CompactIndexedClass] = [base for symbol in sorted(set(first.resolved_base_symbols) & set(second.resolved_base_symbols)) if (base := self.class_index.class_for(symbol)) is not None if set(self.class_index.children_by_symbol.get(symbol, ())) == {first.symbol, second.symbol}]
        if not candidates: return None
        if len(candidates) == 1 or not block: return candidates[0]
        block_names = frozenset(block)
        needs_dataclass_fields = not self.takes_no_field(None, block, first, second)
        target_runtime = first.dataclass_declaration.runtime_declaration
        def rank(base: CompactIndexedClass) -> tuple[int, int, int, str]:
            already_binds = int(not block_names.isdisjoint(self.bodies.declarations_of(base.symbol)))
            if needs_dataclass_fields:
                dataclass_mismatch = int(not base.dataclass_declaration.generates_construction or base.dataclass_declaration.runtime_declaration != target_runtime)
                frozen_mismatch = int(not DataclassFrozenness.agree((base.dataclass_declaration.frozenness, first.dataclass_declaration.frozenness, second.dataclass_declaration.frozenness)))
            else:
                dataclass_mismatch = int(base.dataclass_declaration.generates_construction)
                frozen_mismatch = 0
            return (already_binds, dataclass_mismatch, frozen_mismatch, base.symbol)
        return min(candidates, key=rank)
    @staticmethod
    def _inherited_receipts(overlap: ClassBodyOverlap, checked_symbols: frozenset[str]) -> tuple[Receipt, ...]:
        return () if not checked_symbols else tuple((Receipt(OverlapReceiptKind.INHERITED_DECLARATION, f'`{indexed_class.qualname}` inherits `{shared.name}` from `{owner.qualname}`: the move deletes only declarations a class makes itself', _shared_locations(shared)) for shared in overlap.inherited for indexed_class, owner in ((overlap.first, shared.first_owner), (overlap.second, shared.second_owner)) if indexed_class.symbol in checked_symbols and owner.symbol != indexed_class.symbol))
    @staticmethod
    def _member_receipts(overlap: ClassBodyOverlap, members: frozenset[str]) -> tuple[Receipt, ...]:
        return () if not (shared_members := tuple((shared for shared in overlap.shared if shared.name in members))) else (Receipt(OverlapReceiptKind.IDENTITY_DECLARED, f"{len(shared_members)} shared enum member(s) ({', '.join((shared.name for shared in shared_members[:4]))}) are identities of each enum and stay where they are", tuple((_location(shared.first_owner, shared.first_line, shared.name) for shared in shared_members[:4]))),)
    def _consumer_receipts(self, first: CompactIndexedClass, second: CompactIndexedClass) -> tuple[Receipt, ...]:
        if not (shared := sorted(self.uses.consumers_of(first) & self.uses.consumers_of(second))):
            return (Receipt(OverlapReceiptKind.NO_SHARED_CONSUMER, f'no function or class uses both (`{first.qualname}`: {len(self.uses.consumers_of(first))} consumer(s), `{second.qualname}`: {len(self.uses.consumers_of(second))})', (_location(first), _location(second))),)
        uses = {(use.file_path, use.consumer): use for use in (*self.uses.uses_of(first), *self.uses.uses_of(second))}
        return (Receipt(OverlapReceiptKind.SHARED_CONSUMER, f'{len(shared)} consumer(s) use both: ' + ', '.join((f'`{consumer}`' for _file_path, consumer in shared[:4])), tuple((uses[key].location for key in shared[:4]))),)
    def _family_receipts(self, first: CompactIndexedClass, second: CompactIndexedClass) -> tuple[Receipt, ...]:
        if (common := sorted(set(self.class_index.ancestor_symbols(first.symbol)) & set(self.class_index.ancestor_symbols(second.symbol)))):
            ancestor = self.class_index.class_for(common[0])
            return (Receipt(OverlapReceiptKind.SAME_FAMILY, f'both descend from scanned `{common[0]}`', () if ancestor is None else (_location(ancestor),)),)
        return (Receipt(OverlapReceiptKind.SEPARATE_FAMILIES, 'no scanned ancestor in common', (_location(first), _location(second))),)
    @cached_property
    def reportable_candidates(self) -> tuple[ClassOverlapCandidate, ...]:
        out: list[ClassOverlapCandidate] = []
        for candidate in self.candidates: candidate.append_if_reportable(out)
        return tuple(out)
    def reportable_candidates_touching(self, target_symbols: frozenset[str]) -> tuple[ClassOverlapCandidate, ...]:
        out: list[ClassOverlapCandidate] = []
        for candidate in self.candidates_touching(target_symbols): candidate.append_if_reportable(out)
        return tuple(out)
    @cached_property
    def subpackage_edges(self) -> frozenset[tuple[str, str]]:
        edges: set[tuple[str, str]] = set()
        for source_module, targets in self.module_imports.imports.items():
            source_package = top_subpackage(source_module)
            edges.update(((source_package, target_package) for target_module in targets if source_package != (target_package := top_subpackage(target_module))))
        return frozenset(edges)
    def _ordered_by_dependency(self, first: CompactIndexedClass, second: CompactIndexedClass) -> tuple[CompactIndexedClass, CompactIndexedClass]:
        if (first_pkg := top_subpackage(first.module_name)) == (second_pkg := top_subpackage(second.module_name)): return (first, second)
        return (second, first) if (first_pkg, second_pkg) in (edges := self.subpackage_edges) and (second_pkg, first_pkg) not in edges else (first, second)
    def _with_package_boundary_receipt(self, first: CompactIndexedClass, second: CompactIndexedClass, extractable: Sequence[SharedClassBodyDeclaration], family_receipts: Sequence[Receipt], consumer_receipts: Sequence[Receipt], receipts: tuple[Receipt, ...]) -> tuple[Receipt, ...]:
        if (first_package := top_subpackage(first.module_name)) == (second_package := top_subpackage(second.module_name)): return receipts
        edges = self.subpackage_edges
        first_imports_second = (first_package, second_package) in edges
        second_imports_first = (second_package, first_package) in edges
        if first_imports_second or second_imports_first:
            if first_imports_second != second_imports_first and (not any((shared.kind.is_concrete_method for shared in extractable))):
                downstream, upstream = (first, second) if first_imports_second else (second, first)
                downstream_pkg = top_subpackage(downstream.module_name)
                upstream_pkg = top_subpackage(upstream.module_name)
                return (*receipts, Receipt(OverlapReceiptKind.DOWNSTREAM_PROJECTION, f'`{downstream.qualname}` (`{downstream_pkg}`) sits downstream of `{upstream.qualname}` (`{upstream_pkg}`) across a one-way dependency (`{downstream_pkg}` -> `{upstream_pkg}`) with field-only overlap — prefer holding or deriving `{downstream.qualname}` from `{upstream.qualname}` instead of extracting a horizontal field mixin', (_location(downstream), _location(upstream))))
            return receipts
        return receipts if any((receipt.kind is OverlapReceiptKind.SAME_FAMILY for receipt in family_receipts)) else receipts if any((receipt.kind is OverlapReceiptKind.SHARED_CONSUMER for receipt in consumer_receipts)) else (*receipts, Receipt(OverlapReceiptKind.UNRELATED_PACKAGES, f'`{first.qualname}` (`{first_package}`) and `{second.qualname}` (`{second_package}`) sit in disconnected subpackages with no import edge, no shared scanned ancestor, and no shared consumer — confirm whether this overlap is one concept and pick a lower shared owner instead of coupling `{first_package}` and `{second_package}`', (_location(first), _location(second))))
    def _closed_base_regime(self, indexed_class: CompactIndexedClass) -> str | None:
        for sym in (indexed_class.symbol, *self.class_index.ancestor_symbols(indexed_class.symbol)):
            if (current := self.class_index.class_for(sym)) is None: continue
            for ref in current.base_references:
                if (qname := '.'.join(ref.resolved_parts)) in _TYPED_DICT_BASES: return 'TypedDict'
                if qname in _NAMED_TUPLE_BASES: return 'NamedTuple'
        return None
    def _has_incompatible_base_regime(self, checked_classes: Sequence[CompactIndexedClass]) -> bool: return len({self._closed_base_regime(indexed) for indexed in checked_classes}) > 1
    def python_forbids_pair(self, first: CompactIndexedClass, second: CompactIndexedClass) -> bool: return True if self._has_incompatible_base_regime((first, second)) else not DataclassFrozenness.agree((first.dataclass_declaration.frozenness, second.dataclass_declaration.frozenness))
    def _incompatible_base_regime_detail(self, checked_classes: Sequence[CompactIndexedClass]) -> str: return ', '.join((f"`{indexed.qualname}` is {self._closed_base_regime(indexed) or 'regular class'}" for indexed in checked_classes))
    def _construction_receipts(self, first: CompactIndexedClass, second: CompactIndexedClass, move: type[ClassOverlapMove] | None=None, owner: CompactIndexedClass | None=None, block: Sequence[str]=()) -> tuple[Receipt, ...]:
        checked_classes = tuple(dict.fromkeys((first, second, owner) if move is ComposeExisting and owner is not None else (first, second)))
        incompatible_regime = self._has_incompatible_base_regime(checked_classes)
        plain_base = not incompatible_regime and (self.takes_no_field(None, block, first, second) if move is ExtractMixin else move is ComposeExisting and owner is not None and self.takes_no_field(owner, block, first, second))
        frozenness_ok = plain_base or DataclassFrozenness.agree((indexed.dataclass_declaration.frozenness for indexed in checked_classes))
        if not incompatible_regime and _construction(first) == _construction(second) and frozenness_ok:
            return (Receipt(OverlapReceiptKind.SAME_CONSTRUCTION, 'same dataclass declaration, metaclass and class keywords', (_location(first), _location(second))),)
        differences: list[str] = []
        if incompatible_regime: differences.append(f'base-class regime ({self._incompatible_base_regime_detail(checked_classes)})')
        if first.dataclass_declaration.runtime_declaration != second.dataclass_declaration.runtime_declaration and (not plain_base):
            differences.append(f'dataclass declaration (`{first.qualname}` has {first.dataclass_declaration.declared_by}, `{second.qualname}` has {second.dataclass_declaration.declared_by})')
        if not frozenness_ok: differences.append('dataclass frozenness (' + ', '.join((f'`{indexed.qualname}` is {indexed.dataclass_declaration.frozenness}' for indexed in checked_classes)) + ')')
        if first.metaclass_names != second.metaclass_names: differences.append(f'metaclass ({first.metaclass_names!r} vs {second.metaclass_names!r})')
        if first.class_keyword_names != second.class_keyword_names: differences.append(f'class keywords ({first.class_keyword_names!r} vs {second.class_keyword_names!r})')
        if first.class_decorators_are_promotion_safe != second.class_decorators_are_promotion_safe:
            differences.append(f"decorator safety ({', '.join((f'`{indexed.qualname}`' for indexed in (first, second) if not indexed.class_decorators_are_promotion_safe))} carries an unproved custom class decorator; only `@dataclass` and `@final` are statically proved promotion-safe)")
        if not differences and plain_base:
            return (Receipt(OverlapReceiptKind.SAME_CONSTRUCTION, 'dataclass declarations differ, but the block declares no field and its owner generates no construction: each composer keeps its own', (_location(first), _location(second))),)
        if not differences: differences.append('class creation')
        return (Receipt(OverlapReceiptKind.SAME_CONSTRUCTION, 'class creation keywords or metaclass differ, but the gained base has none: each composer keeps its own, and what its creation reads is proved at the move', (_location(first), _location(second))),) if all((d.startswith(('class keywords', 'metaclass')) for d in differences)) and (move is ExtractMixin or (move is ComposeExisting and (owner is not None and (not owner.metaclass_names) and (not owner.class_keyword_names) if any((d.startswith('metaclass') for d in differences)) else not (first.class_keyword_names and second.class_keyword_names)))) else (Receipt(OverlapReceiptKind.DIFFERENT_CONSTRUCTION, f"`{first.qualname}` and `{second.qualname}` differ in {', '.join(differences)}", (_location(first), _location(second))),)
    def takes_no_field(self, base: CompactIndexedClass | None, block: Sequence[str], *composers: CompactIndexedClass) -> bool:
        holders = (*composers, *(() if base is None else (base,)))
        return bool(block) and (base is None or not base.dataclass_declaration.generates_construction) and (not any((self.block_fields(indexed.symbol, block) for indexed in holders)))
    def construction_kept(self, base: CompactIndexedClass, composer: CompactIndexedClass, block: Sequence[str]) -> bool:
        if self._has_incompatible_base_regime((base, composer)): return False
        if _construction(base) == _construction(composer): return True
        plain_type = not base.metaclass_names and (not base.class_keyword_names)
        same_meta_and_kw = base.metaclass_names == composer.metaclass_names and base.class_keyword_names == composer.class_keyword_names
        same_dataclass = base.dataclass_declaration.runtime_declaration == composer.dataclass_declaration.runtime_declaration and DataclassFrozenness.agree((base.dataclass_declaration.frozenness, composer.dataclass_declaration.frozenness))
        return base.class_decorators_are_promotion_safe == composer.class_decorators_are_promotion_safe and (same_meta_and_kw or plain_type) and (same_dataclass or self.takes_no_field(base, block, composer))
    def _has_external_ancestor(self, symbol: str) -> bool:
        for sym in (symbol, *self.class_index.ancestor_symbols(symbol)):
            if (indexed := self.class_index.class_for(sym)) is None: continue
            for ref in indexed.base_references:
                if (qname := '.'.join(ref.resolved_parts)) not in self.bodies.classes_by_symbol and NativeMroBase.for_qualified_name(qname) is None and (namespace_read_native(qname) is None): return True
        return False
    def _append_external_supplied_member_receipt(self, owner: CompactIndexedClass, receiver: CompactIndexedClass, receipts: list[Receipt]) -> None:
        if not self._has_external_ancestor(owner.symbol): return
        try:
            owner_mro = self.linearized(owner.symbol)
            recv_mro = self.linearized(receiver.symbol)
        except NeedsInput: return
        recv_mro_set = frozenset(recv_mro)
        if not (gained_external := tuple((sym for sym in owner_mro[1:] if sym not in recv_mro_set and sym not in self.bodies.classes_by_symbol and (NativeMroBase.for_qualified_name(sym) is None) and (namespace_read_native(sym) is None)))):
            return
        recv_own = frozenset(self.bodies.declarations_of(receiver.symbol))
        owner_own = frozenset(self.bodies.declarations_of(owner.symbol))
        supplied: dict[str, str] = {}
        for sym in gained_external:
            if (ext := self.ancestor(sym)) is None: continue
            for decl in ext.body_declarations:
                if decl.name == '__slots__' or decl.name in supplied: continue
                if decl.name not in recv_own or decl.name in owner_own: supplied[decl.name] = ext.qualname
        if not supplied: return
        names = sorted(supplied)
        receipts.append(Receipt(OverlapReceiptKind.UNWANTED_SUPPLY, f'`{receiver.qualname}` would gain ' + ', '.join((f'`{supplied[name]}.{name}`' for name in names[:6])) + (f' and {len(names) - 6} more' if len(names) > 6 else '') + f' through `{owner.qualname}`, which it neither declares nor inherits: the block needs a mixin of its own', (_location(owner),), count=len(names)))
    def _supplied_member_receipts(self, move: type[ClassOverlapMove], owner: CompactIndexedClass, restating: Sequence[CompactIndexedClass], shared_names: frozenset[str]=frozenset()) -> tuple[Receipt, ...]:
        if not (receivers := move.receiving_classes(restating)): return ()
        owned = self.declared_through_ancestry(owner.symbol)
        owned_resolved = self.resolved_declarations(owner.symbol)
        super_shared_names = frozenset((declaration.name for declaration in owner.body_declarations if declaration.name in shared_names and any((target == 'builtins.super' for _, target in declaration.bindings))))
        receipts: list[Receipt] = []
        for receiver in receivers:
            had = self.declared_through_ancestry(receiver.symbol)
            if (gained := sorted((name for name in owned if name not in had))):
                receipts.append(Receipt(OverlapReceiptKind.UNWANTED_SUPPLY, f'`{receiver.qualname}` would gain ' + ', '.join((f'`{owned[name].owner.qualname}.{name}`' for name in gained[:6])) + (f' and {len(gained) - 6} more' if len(gained) > 6 else '') + f' through `{owner.qualname}`, which it neither declares nor inherits: the block needs a mixin of its own', tuple((_location(owned[name].owner, None, name) for name in gained[:4])), count=len(gained)))
            had_resolved = self.resolved_declarations(receiver.symbol)
            receiver_ancestors = frozenset((receiver.symbol, *self.class_index.ancestor_symbols(receiver.symbol)))
            conflicting = sorted((name for name, owner_entry in owned_resolved.items() if name in had and (owner_entry.owner.symbol != owner.symbol or name not in shared_names) and (owner_entry.owner.symbol not in receiver_ancestors) and ((recv_entry := (had_resolved.get(name) or had.get(name))) is not None) and (not owner_entry.declaration.same_declaration_as(recv_entry.declaration))))
            if conflicting:
                receipts.append(Receipt(OverlapReceiptKind.UNWANTED_SUPPLY, f'`{receiver.qualname}` would gain conflicting ' + ', '.join((f'`{owned_resolved[name].owner.qualname}.{name}`' for name in conflicting[:6])) + (f' and {len(conflicting) - 6} more' if len(conflicting) > 6 else '') + f' through `{owner.qualname}`: the block needs a mixin of its own', tuple((_location(owned_resolved[name].owner, None, name) for name in conflicting[:4])), count=len(conflicting)))
            super_ancestors: list[tuple[CompactIndexedClass, str]] = []
            if super_shared_names:
                for anc_sym in self.class_index.ancestor_symbols(owner.symbol):
                    if anc_sym in receiver_ancestors or (anc_class := self.class_index.class_for(anc_sym)) is None: continue
                    anc_decls = self.bodies.declarations_of(anc_sym)
                    super_ancestors.extend(((anc_class, name) for name in sorted(super_shared_names) if name in anc_decls))
            if super_ancestors:
                receipts.append(Receipt(OverlapReceiptKind.UNWANTED_SUPPLY, f'`{receiver.qualname}` would gain cooperative `super()` ancestor ' + ', '.join((f'`{anc.qualname}.{name}`' for anc, name in super_ancestors[:6])) + (f' and {len(super_ancestors) - 6} more' if len(super_ancestors) > 6 else '') + f' through `{owner.qualname}`: the block needs a mixin of its own', tuple((_location(anc, None, name) for anc, name in super_ancestors[:4])), count=len(super_ancestors)))
            if not gained and (not conflicting) and (not super_ancestors): self._append_external_supplied_member_receipt(owner, receiver, receipts)
        return tuple(receipts)
    def _compose_existing_field_order_receipts(self, owner: CompactIndexedClass, restating: Sequence[CompactIndexedClass]) -> tuple[Receipt, ...]:
        owner_fields_list: list[str] = []
        has_positional = False
        for indexed in reversed(self.class_index.mro_authority.lookup_prefix(owner.symbol)):
            if (own_names := indexed.own_dataclass_field_names) is None: return ()
            owner_fields_list.extend(own_names)
            if indexed.dataclass_declaration.has_positional_init_field(): has_positional = True
        if not (owner_fields := tuple(dict.fromkeys(owner_fields_list))) or not has_positional: return ()
        receipts: list[Receipt] = []
        for receiver in restating:
            inherited: set[str] = set()
            unknown_ancestor = False
            for anc_sym in self.class_index.ancestor_symbols(receiver.symbol):
                if (anc := self.class_index.class_for(anc_sym)) is None: continue
                if (anc_names := anc.own_dataclass_field_names) is None:
                    unknown_ancestor = True
                    break
                inherited.update(anc_names)
            if unknown_ancestor: continue
            if (reordered := receiver.dataclass_declaration.reordered_own_fields(owner_fields, frozenset(inherited))) is not None:
                before, after = reordered
                receipts.append(Receipt(OverlapReceiptKind.COMPOSED_FIELD_ORDER_CHANGED, f'composing `{owner.qualname}` reorders the fields of `{receiver.qualname}`: {before} becomes {after}, and `{owner.qualname}` is not keyword-only', (_location(owner), _location(receiver))))
        return tuple(receipts)
    def _identity_receipts(self, owner: CompactIndexedClass, restating: CompactIndexedClass, move: type[ClassOverlapMove]) -> tuple[Receipt, ...]:
        guarded = move.guarded_classes(owner, restating, self.class_index)
        receipts: list[Receipt] = []
        for indexed_class in guarded:
            answers = move.changed_answers(indexed_class, restating, self.class_index)
            if (identity_uses := tuple((use for use in self.uses.uses_of(indexed_class) if use.role.distinguishes_identity and answers.changes(use.tested_subclass)))):
                receipts.append(Receipt(OverlapReceiptKind.IDENTITY_USED, f"`{indexed_class.qualname}` is told apart by type in {len(identity_uses)} place(s) ({', '.join(sorted({use.role.value for use in identity_uses}))})", tuple((use.location for use in identity_uses[:4]))))
            if (reasons := indexed_class.declared_identity_reasons): receipts.append(Receipt(OverlapReceiptKind.IDENTITY_DECLARED, f"`{indexed_class.qualname}`: {'; '.join(reasons)}", (_location(indexed_class),)))
            receipts.extend((Receipt(OverlapReceiptKind.IDENTITY_DECLARED, f'`{indexed_class.qualname}.{name}` is the literal tag {tag!r}, a wire identity of this class', (_location(indexed_class, line, name),)) for name, line, tag in _literal_tags(indexed_class, self.import_aliases_by_module[indexed_class.module_name])))
        if move is ComposeExisting:
            for ancestor_symbol in sorted(set(self.class_index.ancestor_symbols(owner.symbol)) & set(self.class_index.ancestor_symbols(restating.symbol))):
                if (ancestor := self.class_index.class_for(ancestor_symbol)) is None: continue
                if (family_type_tests := tuple((use for use in self.uses.uses_of(ancestor) if use.role is ClassReferenceRole.TYPE_TEST))):
                    receipts.append(Receipt(OverlapReceiptKind.IDENTITY_USED, f'`{owner.qualname}` and `{restating.qualname}` are sibling subclasses of type-tested family `{ancestor.qualname}`; composing them merges their nominal roles', tuple((use.location for use in family_type_tests[:4]))))
                    break
        return tuple(receipts)

def class_overlap_candidates(projections: Iterable[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> tuple[ClassOverlapCandidate, ...]: return ClassOverlapVerdicts(tuple(projections), class_index).candidates
__all__ = ('ClassOverlapCandidate', 'ClassOverlapMove', 'ComposeExisting', 'DeleteAndRedirect', 'ExtractMixin', 'PromoteToSharedBase', 'ClassOverlapShape', 'ClassOverlapVerdicts', 'ClassUseIndex', 'Receipt', 'OverlapReceiptKind', 'class_overlap_candidates')
