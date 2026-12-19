"""Duplicate classes and missing mixins (#68, shapes 5 and 6)."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from dataclasses import fields as dataclass_fields
from pathlib import Path
import re
from typing import ClassVar, TypeVar, cast

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_body import ClassBodyIndex, ClassBodyOverlap
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassHeader,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    ModuleClassOverlapProjection,
    build_compact_class_family_index,
)

from nominal_refactor_advisor.refactors.class_overlap import (
    ClassOverlapFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.class_overlap import (
    PART_DECLARATIONS,
    REPORTED,
    ClassOverlapCandidate,
    ClassOverlapMetrics,
    ClassOverlapShape,
    ClassOverlapVerdicts,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    CompactProjectionContextCacheKey,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from collections.abc import Iterator
from nominal_refactor_advisor.refactors.twin_classes import MergeTwinClassesOperation
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation


_HEADER_FIELD_NAMES = tuple(
    declaration.name for declaration in dataclass_fields(CompactModuleClassHeader)
)
_FIELD_ORDER_TOKENS = ("fields(", "astuple", "asdict", "__dataclass_fields__")
_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")


class ModuleClassOverlapProjectionFamily(
    CollectedFamily[CompactModuleClassProjection]
):
    """Disk-cached overlap-only class projection (header + class refs + field order + scripts)."""

    item_type = CompactModuleClassProjection
    cache_payload_max_bytes = CompactModuleClassProjectionFamily.cache_payload_max_bytes

    @classmethod
    def collect(
        cls, parsed_module: ParsedModule
    ) -> list[CompactModuleClassProjection]:
        return [parsed_module.fact(ModuleClassOverlapProjection).projection]


def _header_only_projection(
    header: CompactModuleClassHeader,
) -> CompactModuleClassProjection:
    return CompactModuleClassProjection(
        **{name: getattr(header, name) for name in _HEADER_FIELD_NAMES}
    )


@ScanCache.cached_for_families(ModuleClassOverlapProjectionFamily)
def _focused_header_overlap_state(
    modules: ParsedModuleSet,
) -> tuple[
    tuple[CompactModuleClassProjection, ...],
    CompactClassFamilyIndex,
    ClassBodyIndex,
    dict[str, tuple[str, ...]],
]:
    """Cached header-only projections, class index, and body index shared across
    focused class-overlap detectors without building `_compact_class_references`."""

    with suspend_cyclic_gc():
        module_tuple = modules.modules
        all_warm = all(
            module.has_family_batch(CompactModuleClassProjectionFamily)
            for module in module_tuple
        )
        if all_warm:
            light_projections = CompactModuleClassProjectionFamily.collect_modules(
                modules
            )
            class_index = build_compact_class_family_index(light_projections)
            alias_sources: Sequence[
                CompactModuleClassProjection | CompactModuleClassHeader
            ] = light_projections
        else:
            headers = CompactModuleClassHeader.from_modules(module_tuple)
            light_projections = tuple(
                CompactModuleClassProjectionFamily._required_module_projection(module)
                if module.has_family_batch(CompactModuleClassProjectionFamily)
                else _header_only_projection(header)
                for module, header in zip(module_tuple, headers)
            )
            class_index = CompactClassFamilyIndex.from_modules(module_tuple)
            alias_sources = headers
        bodies = ClassBodyIndex.from_projections(light_projections)
        aliases_by_target: dict[str, set[str]] = {}
        for source in alias_sources:
            for local_name, target in (
                *source.import_aliases,
                *source.type_checking_import_aliases,
            ):
                orig = target.rsplit(".", 1)[-1]
                if local_name != orig:
                    aliases_by_target.setdefault(target, set()).add(local_name)
                    aliases_by_target.setdefault(orig, set()).add(local_name)
        return (
            light_projections,
            class_index,
            bodies,
            {k: tuple(sorted(v)) for k, v in aliases_by_target.items()},
        )


@ScanCache.cached_for_families(ModuleClassOverlapProjectionFamily)
def _warm_full_overlap_verdicts(
    modules: ParsedModuleSet,
) -> ClassOverlapVerdicts:
    light_projections, class_index, bodies, _aliases = _focused_header_overlap_state(
        modules
    )
    verdicts = ClassOverlapVerdicts(light_projections, class_index)
    verdicts.__dict__["bodies"] = bodies
    return verdicts


def _hydrate_overlap_verdicts(
    modules: ParsedModuleSet,
    seed_symbols: frozenset[str],
) -> ClassOverlapVerdicts:
    """Build `ClassOverlapVerdicts` with `ModuleClassOverlapProjection` hydrated
    only on modules that can reference `seed_symbols`, their lineage, or their
    dataclass field-order reads."""

    if all(
        module.has_family_batch(CompactModuleClassProjectionFamily)
        for module in modules
    ):
        return _warm_full_overlap_verdicts(modules)

    light_projections, class_index, bodies, aliases_by_target = (
        _focused_header_overlap_state(modules)
    )
    relevant_symbols: set[str] = set(seed_symbols)
    for sym in tuple(seed_symbols):
        relevant_symbols.update(class_index.ancestor_symbols(sym))
        relevant_symbols.update(class_index.descendant_symbols(sym))

    declaring_modules: set[str] = set()
    needed_names: set[str] = set()
    has_dataclass_candidate = False
    for sym in relevant_symbols:
        cls_info = class_index.class_for(sym)
        if cls_info is None:
            continue
        declaring_modules.add(cls_info.module_name)
        needed_names.add(cls_info.simple_name)
        if "." in cls_info.qualname:
            needed_names.add(cls_info.qualname.split(".", 1)[0])
        if cls_info.dataclass_declaration.declared_by is not None:
            has_dataclass_candidate = True
        for alias in aliases_by_target.get(sym, ()):
            needed_names.add(alias)
        for alias in aliases_by_target.get(cls_info.simple_name, ()):
            needed_names.add(alias)

    # Expand 1-hop transitive aliases (re-exports of re-exports).
    for name in tuple(needed_names):
        for alias in aliases_by_target.get(name, ()):
            needed_names.add(alias)

    needs_refs_flags: list[bool] = []
    modules_needing_refs: list[ParsedModule] = []
    for module in modules:
        if module.has_family_batch(CompactModuleClassProjectionFamily):
            needs_refs_flags.append(False)
            continue
        source = module.source
        needs_refs = (
            module.module_name in declaring_modules
            or (
                bool(needed_names)
                and not needed_names.isdisjoint(_IDENT_RE.findall(source))
            )
            or (
                has_dataclass_candidate
                and any(tok in source for tok in _FIELD_ORDER_TOKENS)
            )
        )
        needs_refs_flags.append(needs_refs)
        if needs_refs:
            modules_needing_refs.append(module)

    with suspend_cyclic_gc():
        if modules_needing_refs:
            CollectedFamilyCacheContext.preload_family_batches(
                modules_needing_refs, ModuleClassOverlapProjectionFamily
            )

        hydrated: list[CompactModuleClassProjection] = []
        for module, light_proj, needs_refs in zip(
            modules, light_projections, needs_refs_flags
        ):
            if needs_refs:
                hydrated.append(
                    module.family_batch(ModuleClassOverlapProjectionFamily).items[0]
                )
            else:
                hydrated.append(light_proj)

        verdicts = ClassOverlapVerdicts(tuple(hydrated), class_index)
        verdicts.__dict__["bodies"] = bodies
        return verdicts


@ScanCache.cached_for_families(ModuleClassOverlapProjectionFamily)
def _focused_reportable_candidates(
    modules: ParsedModuleSet,
    target_symbols: frozenset[str],
) -> tuple[ClassOverlapCandidate, ...]:
    """Compute `reportable_candidates_touching(target_symbols)` while hydrating
    `ModuleClassOverlapProjection` only on modules that can reference the
    overlapping classes, their lineage, or their dataclass field-order reads."""

    light_projections, class_index, bodies, _aliases_by_target = (
        _focused_header_overlap_state(modules)
    )
    overlaps = bodies.overlaps_sharing_with(target_symbols)
    light_verdicts = ClassOverlapVerdicts(light_projections, class_index)
    light_verdicts.__dict__["bodies"] = bodies
    inheritors = light_verdicts._inheritors_pairing_with(target_symbols)
    if not overlaps and not inheritors:
        return ()

    floor_declarations = REPORTED.declarations
    floor_weight = REPORTED.weight

    def _passes_header_ladder_floor(overlap: ClassBodyOverlap) -> bool:
        first_cls = light_verdicts.resolved(overlap.first)
        second_cls = light_verdicts.resolved(overlap.second)
        members = frozenset(
            (*first_cls.direct_enum_member_names, *second_cls.direct_enum_member_names)
        )
        axis = light_verdicts.family_axis_names(first_cls, second_cls, overlap)
        extractable = tuple(
            shared
            for shared in overlap.shared
            if shared.name not in members and shared.name not in axis
        )
        if sum(shared.kind.shared_receipt.weight for shared in extractable) < floor_weight:
            return False
        if (
            not (not members and (overlap.first_is_contained or overlap.second_is_contained))
            and len(extractable) < floor_declarations
        ):
            return False
        return True

    part_floor_declarations = min(floor_declarations, PART_DECLARATIONS)

    def _possible_candidate_symbols(overlap: ClassBodyOverlap) -> set[str]:
        """Exact header-only superset of `(candidate.owner.symbol, *candidate.restating_symbols)`
        producible by `verdict(overlap)` across the full block and all restricted sub-parts."""

        symbols: set[str] = {overlap.first.symbol, overlap.second.symbol}
        for shared in overlap.shared:
            symbols.add(shared.first_owner.symbol)
            symbols.add(shared.second_owner.symbol)

        def _record_existing(sub_ov: ClassBodyOverlap, min_decl: int) -> None:
            sub_first = light_verdicts.resolved(sub_ov.first)
            sub_second = light_verdicts.resolved(sub_ov.second)
            if (
                sub_second.symbol in class_index.ancestor_symbols(sub_first.symbol)
                or sub_first.symbol in class_index.ancestor_symbols(sub_second.symbol)
            ):
                return
            members = frozenset(
                (*sub_first.direct_enum_member_names, *sub_second.direct_enum_member_names)
            )
            axis = light_verdicts.family_axis_names(sub_first, sub_second, sub_ov)
            extractable = tuple(
                shared
                for shared in sub_ov.shared
                if shared.name not in members and shared.name not in axis
            )
            if len(extractable) >= min_decl:
                existing = light_verdicts.existing_owner(sub_first, sub_second, extractable)
                if existing is not None:
                    symbols.add(existing.symbol)

        _record_existing(overlap, floor_declarations)
        agreeing = overlap.agreeing_names
        tried: set[frozenset[str]] = {
            frozenset(shared.name for shared in overlap.shared)
        }
        for part in (
            overlap.matching_names,
            agreeing,
            frozenset(
                shared.name
                for shared in overlap.shared
                if shared.name in agreeing and not shared.kind.is_field
            ),
        ):
            if not part or part in tried:
                continue
            tried.add(part)
            sub_ov = light_verdicts.declaring(overlap, part).restricted(part)
            symbols.add(sub_ov.first.symbol)
            symbols.add(sub_ov.second.symbol)
            _record_existing(sub_ov, part_floor_declarations)
        return symbols

    surviving_overlaps_list: list[ClassBodyOverlap] = []
    seed_symbols: set[str] = set()
    for overlap in overlaps:
        if not (
            (
                overlap.first_is_contained
                or overlap.second_is_contained
                or len(overlap.shared) >= floor_declarations
            )
            and overlap.second.symbol not in class_index.ancestor_symbols(overlap.first.symbol)
            and overlap.first.symbol not in class_index.ancestor_symbols(overlap.second.symbol)
            and _passes_header_ladder_floor(overlap)
        ):
            continue
        possible = _possible_candidate_symbols(overlap)
        if target_symbols.isdisjoint(possible):
            continue
        surviving_overlaps_list.append(overlap)
        seed_symbols.update(possible)
    surviving_overlaps = tuple(surviving_overlaps_list)
    inheriting_pairs = light_verdicts._inheriting_pairs_of(inheritors)
    surviving_inheriting_pairs: list[tuple[str, str]] = []
    surviving_inheriting_overlaps = []
    for first, second in sorted(inheriting_pairs):
        first_resolved = light_verdicts.resolved_declarations(first)
        second_resolved = light_verdicts.resolved_declarations(second)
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
        first_ancestors = class_index.ancestor_symbols(first)
        second_ancestors = class_index.ancestor_symbols(second)
        if second in first_ancestors or first in second_ancestors:
            continue
        has_candidate_inherited = False
        for name in shared_names:
            first_owner = first_resolved[name].owner.symbol
            second_owner = second_resolved[name].owner.symbol
            if (
                first_owner == second_owner
                or (first_owner != first and second_owner != second)
                or (first_owner == first and second_owner == second)
            ):
                continue
            if first_owner in second_ancestors or second_owner in first_ancestors:
                continue
            has_candidate_inherited = True
            break
        if not has_candidate_inherited:
            continue
        inherited_overlap = bodies.overlap(first, second).with_inherited(
            first_resolved,
            second_resolved,
            first_ancestors=first_ancestors,
            second_ancestors=second_ancestors,
        )
        if (
            inherited_overlap.inherited
            and (
                inherited_overlap.first_is_contained
                or inherited_overlap.second_is_contained
                or len(inherited_overlap.shared) >= floor_declarations
            )
            and not light_verdicts._restated_through_an_ancestor(inherited_overlap)
            and _passes_header_ladder_floor(inherited_overlap)
        ):
            possible = _possible_candidate_symbols(inherited_overlap)
            if target_symbols.isdisjoint(possible):
                continue
            surviving_inheriting_pairs.append((first, second))
            surviving_inheriting_overlaps.append(inherited_overlap)
            seed_symbols.update(possible)

    if not surviving_overlaps and not surviving_inheriting_overlaps:
        return ()

    verdicts = _hydrate_overlap_verdicts(modules, frozenset(seed_symbols))
    if "candidates" not in verdicts.__dict__:
        touching = verdicts.__dict__.setdefault("_candidates_touching", {})
        if target_symbols not in touching:
            touching[target_symbols] = verdicts.judged(
                surviving_overlaps, frozenset(surviving_inheriting_pairs)
            )
    return verdicts.reportable_candidates_touching(target_symbols)


_OverlapCandidateT = TypeVar("_OverlapCandidateT")


class FocusedClassOverlapDetectorBase(
    CompactClassRepositoryCandidateDetector[_OverlapCandidateT],
):
    """Shared base for detectors reading one scan's `ClassOverlapVerdicts`."""

    compact_class_projection_fact = ModuleClassOverlapProjection
    supports_focused_report_scope = True

    @classmethod
    def prebuild_in_memory_shared_context(
        cls,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: MutableMapping[Hashable, object],
        config: DetectorConfig,
    ) -> None:
        super().prebuild_in_memory_shared_context(
            projections_by_family, shared_contexts, config
        )
        builder = cls.compact_shared_context_builder
        family = cls.module_projection_family
        if builder is None or family not in projections_by_family:
            return
        context = cast(
            CompactClassRepositoryContext,
            shared_contexts[CompactProjectionContextCacheKey(family, builder)],
        )
        if context.focused_class_symbols is not None:
            return
        verdicts = cls._verdicts_for_compact_context(context)
        _ = verdicts.candidates

    @staticmethod
    def _verdicts_for_compact_context(
        context: CompactClassRepositoryContext,
    ) -> ClassOverlapVerdicts:
        return context.cached(
            ClassOverlapVerdicts,
            lambda: ClassOverlapVerdicts(
                tuple(context.projections), context.class_index
            ),
        )

    @staticmethod
    def _focused_target_symbols(
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> frozenset[str]:
        return frozenset(
            cls_info.symbol
            for module in modules
            if includes_path(module.path)
            for cls_info in (
                CompactModuleClassProjectionFamily._required_module_projection(module)
                if module.has_family_batch(CompactModuleClassProjectionFamily)
                else CompactModuleClassHeader.from_module(module)
            ).classes
        )


class ClassOverlapDetectorABC(
    FocusedClassOverlapDetectorBase[ClassOverlapCandidate],
    ClassOverlapFindingRecipeSynthesizer,
):
    """One #68 shape read off the scan's shared class-overlap verdicts."""

    shape: ClassVar[ClassOverlapShape]

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_symbols = self._focused_target_symbols(modules, includes_path)
        if not target_symbols:
            return []
        candidates = tuple(
            candidate
            for candidate in _focused_reportable_candidates(modules, target_symbols)
            if candidate.shape is type(self).shape
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ClassOverlapCandidate, ...]:
        del config
        verdicts = self._verdicts_for_compact_context(context)
        reportable = (
            verdicts.reportable_candidates_touching(context.focused_class_symbols)
            if context.focused_class_symbols is not None
            else verdicts.reportable_candidates
        )
        return tuple(
            candidate
            for candidate in reportable
            if candidate.shape is type(self).shape
        )

    def _finding_for_candidate(self, candidate: ClassOverlapCandidate) -> RefactorFinding:
        concept = "; ".join(
            f"{receipt.weight:+.1f} {receipt.detail}"
            for receipt in candidate.receipts
            if not receipt.kind.guards
        )
        refusals = "; ".join(receipt.detail for receipt in candidate.refusals)
        restating = ", ".join(
            f"`{indexed_class.qualname}`" for indexed_class in candidate.restating_classes
        )
        inherited = tuple(
            name for name in candidate.shared_names if name in candidate.inherited_names
        )
        if inherited:
            owned = candidate.owned_shared_names
            if owned:
                declarations_summary = (
                    f"{len(owned)} direct declaration(s) of `{candidate.owner.qualname}` "
                    f"({', '.join(owned)}) plus {len(inherited)} inherited ({', '.join(inherited)})"
                )
            else:
                declarations_summary = (
                    f"{len(inherited)} inherited declaration(s) of `{candidate.owner.qualname}` "
                    f"({', '.join(inherited)})"
                )
        else:
            declarations_summary = (
                f"{len(candidate.overlap.shared)} declaration(s) "
                f"of `{candidate.owner.qualname}` ({', '.join(candidate.shared_names)})"
            )
        return self.build_finding(
            (
                f"{restating} restate {declarations_summary}; "
                f"concept score {candidate.confidence:.2f} (uncalibrated) from: "
                f"{concept}. Move {candidate.move.value}: "
                + (f"codemod-only block: {refusals} (not a design veto — trace callers; internal signatures can change or be removed)." if refusals else "permitted.")
                + (
                    " Owner to pick, confidence uncalibrated (see metrics.owner_candidates): "
                    + "; ".join(
                        f"{owner.confidence:.2f} {owner.describe()}"
                        + (
                            ""
                            if owner.permitted
                            else (
                                " (codemod keyword-cure: "
                                if owner.keyword_cure
                                else " (codemod-only block: "
                            )
                            + ", ".join(
                                dict.fromkeys(receipt.kind.value for receipt in owner.refusals)
                            )
                            + ")"
                        )
                        for owner in candidate.owner_candidates
                    )
                    + "."
                    if candidate.owner_candidates
                    else ""
                )
            ),
            candidate.evidence,
            metrics=ClassOverlapMetrics.of(candidate),
        )


class DuplicateClassDetector(ClassOverlapDetectorABC):
    """A class whose every declaration another class already makes; twins merge
    into one when no use tells them apart beyond a subclass test."""

    shape = ClassOverlapShape.DUPLICATE_CLASS
    finding_spec = finding_spec_template(
        PatternId.DUPLICATE_CLASS,
        "A class restates a class that already exists",
        "Every declaration of this class is one another class already makes, with the same syntax and bindings. Either it is that class, or it composes it; keeping both bodies keeps two copies that drift apart.",
        "one declaration of the body, composed or referenced by every class that needs it",
        "a class body contained in another class's body, after normalizing positions and docstrings and resolving every free name",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST),
    )

    @staticmethod
    def preferred_operations(
        metrics: ClassOverlapMetrics, context: CodemodSelectorContext
    ) -> Iterator[RepositorySourceReprovedOperation]:
        snapshot = context.execution_snapshot()
        verdicts = snapshot.class_overlap_verdicts
        pair = frozenset((metrics.owner_symbol, *metrics.restating_symbols))
        merged = any(
            candidate.move.merges_twins
            and frozenset((candidate.owner.symbol, *candidate.restating_symbols)) == pair
            for candidate in verdicts.candidates_touching(pair)
        )
        twins = tuple(
            indexed
            for symbol in sorted(pair)
            if (indexed := verdicts.class_index.class_for(symbol)) is not None
        )
        for first, second in zip(twins[:1], twins[1:]):
            if not merged or first.file_path != second.file_path:
                continue
            try:
                operation = MergeTwinClassesOperation.between(
                    snapshot, first.file_path, first.qualname, second.qualname
                )
                operation.source_edits(context)
            except NeedsInput:
                continue
            yield operation


class MissingMixinDetector(ClassOverlapDetectorABC):
    """Two classes sharing a block of declarations, each keeping its own."""

    shape = ClassOverlapShape.MISSING_MIXIN
    finding_spec = finding_spec_template(
        PatternId.MISSING_MIXIN,
        "Two classes declare the same block",
        "Two classes make the same block of declarations and each keeps declarations of its own. The block is one capability declared twice; it belongs in a mixin, or in the base the two alone share.",
        "one mixin or shared base declaring the block, composed by both classes",
        "three or more identical declarations shared by two classes that each keep differences",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.MRO_ORDERING),
        (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST),
    )


__all__ = (
    "ClassOverlapDetectorABC",
    "DuplicateClassDetector",
    "FocusedClassOverlapDetectorBase",
    "MissingMixinDetector",
)
