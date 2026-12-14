"""Detectors for under-hoisted capability inheritance and subclass import suitcases.

Paper 1 (Theorems 4.6, 4.14; Corollary 6.2) establishes that inheriting a capability at
the wrong hoisting level turns capability compliance into a multi-location memory test
(`edit locations > 1`):
- Pattern 88 (`partial_sibling_capability_inheritance`): a common base has `>= 3` concrete
  leaf subclasses where a strict majority attach the same behavior-bearing capability mixin
  across `>= 2` independent multiple-inheritance declarations while sibling leaves omit it.
- Pattern 134 (`forgotten_capability_mixin`): the precise case of Pattern 88 where at least
  three members inherit the capability and they are at least two thirds of the members that
  have not refused it, so the rest forgot it; Pattern 88 leaves that (base, mixin) to it.
- Pattern 89 (`subclass_import_suitcase`): a discarded `_ = (SubA, SubB, ...)` tuple/list/set
  pins references to subclasses of a shared family root solely to populate `__subclasses__()`
  or `DeclaredFamily` registries (`edit locations >= 2`).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleSet,
    PythonSourcePathPolicy,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclaredBases
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassIndexMultiProjectionDetector,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    CompactProjectionGroups,
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.forgotten_capability import (
    ForgottenCapabilityCandidate,
    forgotten_capability_candidates,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.class_base import HoistSharedBaseOperation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactor_concepts import PartialSiblingCapabilityConcept
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactor_concepts import ForgottenCapabilityConcept
from nominal_refactor_advisor.refactors.forgotten_capability import HoistForgottenCapabilityOperation
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target

_MIN_BASE_LEAVES = 2
_MIN_DIRECT_LEAF_MI_SITES = 2
_MIN_DOMINANCE_NUMERATOR = 1
_MIN_DOMINANCE_DENOMINATOR = 2
_MIN_SUITCASE_CLASSES = 2


@dataclass(frozen=True)
class PartialSiblingCapabilityCandidate:
    """One under-hoisted capability mixin attached across a partial majority of sibling leaves."""

    base: CompactIndexedClass
    mixin: CompactIndexedClass
    with_mixin_leaves: tuple[CompactIndexedClass, ...]
    omitted_leaves: tuple[CompactIndexedClass, ...]
    attachment_sites: tuple[CompactIndexedClass, ...]

    @property
    def compression_certificate(self) -> CompressionCertificate:
        return CompressionCertificate.from_object_family(
            manual_object_count=len(self.attachment_sites),
            replacement_shape=ObjectFamilyShape(
                shared_objects=("hoisted_capability_base",),
            ),
            semantic_axes=(self.mixin.simple_name,),
        )

    def summary(self) -> str:
        total = len(self.with_mixin_leaves) + len(self.omitted_leaves)
        omitted_names = ", ".join(
            f"`{leaf.simple_name}`" for leaf in self.omitted_leaves[:4]
        )
        extra = (
            f" (+{len(self.omitted_leaves) - 4} more)"
            if len(self.omitted_leaves) > 4
            else ""
        )
        autoreg_note = (
            f" (note: `{self.base.simple_name}` uses `AutoRegisterMeta`; if it sets a "
            "concrete registry key, shadow that key with `None` on an abstract intermediate)"
            if self.base.declares_autoregister_meta
            else ""
        )
        return (
            f"`{self.base.qualname}` has {len(self.with_mixin_leaves)}/{total} concrete leaves "
            f"directly repeating `{self.mixin.qualname}` in {len(self.attachment_sites)} "
            f"leaf MI headers (`A_mixin ⊊ A_base`, edit locations > 1), while "
            f"{len(self.omitted_leaves)} sibling(s) omit it ({omitted_names}{extra}); "
            f"if the omitted sibling(s) should have `{self.mixin.simple_name}`, hoist it onto "
            f"`{self.base.simple_name}` via `nra codemod hoist-base`; otherwise make "
            f"`{self.mixin.simple_name}` inherit `{self.base.simple_name}` so the "
            f"{len(self.attachment_sites)} leaves stop repeating both bases{autoreg_note} "
            "(Paper1 Prop 4.2, Thm 4.6, Thm 4.14, Cor 6.2)."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        omitted_locs = tuple(
            SourceLocation(leaf.file_path, leaf.line, leaf.qualname)
            for leaf in self.omitted_leaves[:4]
        )
        return (
            SourceLocation(self.base.file_path, self.base.line, self.base.qualname),
            SourceLocation(self.mixin.file_path, self.mixin.line, self.mixin.qualname),
            *omitted_locs,
        )


def _is_public_top_level_class(decl: CompactIndexedClass) -> bool:
    if "." in decl.qualname or decl.simple_name.startswith("_"):
        return False
    return not PythonSourcePathPolicy.is_test_path(Path(decl.file_path))


def _has_mutually_exclusive_sibling_partition(
    mixin_sym: str,
    without_m: frozenset[str],
    mros: dict[str, tuple[str, ...]],
    mro_sets: dict[str, frozenset[str]],
    classes: dict[str, CompactIndexedClass],
) -> bool:
    """True when `mixin_sym` and an omitted sibling leaf share a domain ancestor `P` via disjoint branches."""

    mixin_parents = tuple(
        anc
        for anc in mros.get(mixin_sym, (mixin_sym,))[1:]
        if anc in classes and classes[anc].simple_name != DeclaredFamily.__name__
    )
    return any(
        parent_sym in mro_sets[leaf]
        for parent_sym in mixin_parents
        for leaf in without_m
    )


def _is_partitioned_by_sub_family(
    base_sym: str,
    mixin_sym: str,
    with_m: frozenset[str],
    without_m: frozenset[str],
    descendants: dict[str, set[str]],
    mro_sets: dict[str, frozenset[str]],
) -> bool:
    """True when a strict descendant sub-family of `base_sym` isolates all `with_m` leaves from `without_m`."""

    return any(
        sub_base != mixin_sym
        and mixin_sym not in mro_sets[sub_base]
        and with_m <= descendants[sub_base]
        and without_m.isdisjoint(descendants[sub_base])
        for sub_base in descendants[base_sym]
    )


def _mro_has_methods(
    symbol: str,
    mros: dict[str, tuple[str, ...]],
    classes: dict[str, CompactIndexedClass],
) -> bool:
    for anc in mros.get(symbol, (symbol,)):
        decl = classes.get(anc)
        if decl and decl.method_names:
            return True
    return False


def _mro_has_behavior(
    symbol: str,
    mros: dict[str, tuple[str, ...]],
    classes: dict[str, CompactIndexedClass],
) -> bool:
    for anc in mros.get(symbol, (symbol,)):
        decl = classes.get(anc)
        if decl and (decl.method_names or decl.direct_member_declarations):
            return True
    return False


def partial_sibling_capability_candidates(
    class_index: CompactClassFamilyIndex,
    *,
    includes_path: Callable[[Path], bool] | None = None,
    focused_symbols: frozenset[str] | None = None,
) -> tuple[PartialSiblingCapabilityCandidate, ...]:
    """Find under-hoisted behavior-bearing capabilities attached via MI on partial majorities."""

    classes = class_index.classes_by_symbol
    unique_paths = {c.file_path for c in classes.values()}
    in_scope_paths: frozenset[str] | None = None
    in_scope_syms: set[str] | None = None
    relevant_bases: set[str] | None = None
    relevant_syms: set[str] | None = None
    if focused_symbols is not None:
        if not focused_symbols:
            return ()
        in_scope_syms = {sym for sym in focused_symbols if sym in classes}
        if not in_scope_syms:
            return ()
        in_scope_paths = frozenset(classes[sym].file_path for sym in in_scope_syms)
    elif includes_path is not None:
        in_scope_paths = frozenset(p for p in unique_paths if includes_path(Path(p)))
        if not in_scope_paths:
            return ()
        in_scope_syms = {
            sym for sym, c in classes.items() if c.file_path in in_scope_paths
        }
        if not in_scope_syms:
            return ()
    if in_scope_syms is not None:
        touching_nodes = set(in_scope_syms)
        for sym in in_scope_syms:
            touching_nodes.update(class_index.descendant_symbols(sym))
        relevant_bases = set(touching_nodes)
        for sym in touching_nodes:
            relevant_bases.update(class_index.ancestor_symbols(sym))
        relevant_syms = set(relevant_bases)
        for base_sym in tuple(relevant_bases):
            for desc_sym in class_index.descendant_symbols(base_sym):
                relevant_syms.add(desc_sym)
                decl = classes.get(desc_sym)
                if decl is not None:
                    for b in decl.resolved_base_symbols:
                        if b in classes and b not in relevant_syms:
                            relevant_syms.add(b)
                            relevant_syms.update(class_index.descendant_symbols(b))
                            relevant_syms.update(class_index.ancestor_symbols(b))

    test_paths = frozenset(
        p for p in unique_paths if PythonSourcePathPolicy.is_test_path(Path(p))
    )
    authority = ClassMroAuthority(classes, DeclaredBases())
    sym_universe = relevant_syms if relevant_syms is not None else classes.keys()
    mros: dict[str, tuple[str, ...]] = {
        sym: tuple(decl.symbol for decl in authority.lookup_prefix(sym)) or (sym,)
        for sym in sym_universe
    }
    mro_sets: dict[str, frozenset[str]] = {
        sym: frozenset(mro) for sym, mro in mros.items()
    }
    descendants: dict[str, set[str]] = {sym: set() for sym in sym_universe}
    for sub, mro in mros.items():
        for anc in mro[1:]:
            if anc in descendants:
                descendants[anc].add(sub)

    concrete_leaves = frozenset(
        sym
        for sym, desc in descendants.items()
        if not desc
        and not classes[sym].is_abstract
        and classes[sym].file_path not in test_paths
    )
    behavior_bearing: dict[str, bool] = {}
    method_bearing: dict[str, bool] = {}

    def _has_behavior(sym: str) -> bool:
        val = behavior_bearing.get(sym)
        if val is None:
            val = _mro_has_behavior(sym, mros, classes)
            behavior_bearing[sym] = val
        return val

    def _has_methods(sym: str) -> bool:
        val = method_bearing.get(sym)
        if val is None:
            val = _mro_has_methods(sym, mros, classes)
            method_bearing[sym] = val
        return val

    raw_hits: list[
        tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]
    ] = []
    base_iter = (
        sorted(relevant_bases)
        if relevant_bases is not None
        else sorted(descendants.keys())
    )
    for base_sym in base_iter:
        desc = descendants[base_sym]
        base_decl = classes[base_sym]
        if not _is_public_top_level_class(base_decl):
            continue
        base_leaves = desc & concrete_leaves
        if len(base_leaves) < _MIN_BASE_LEAVES:
            continue
        if in_scope_syms is not None and not (
            base_sym in in_scope_syms
            or not desc.isdisjoint(in_scope_syms)
            or any(
                b in in_scope_syms
                for leaf in base_leaves
                for b in classes[leaf].resolved_base_symbols
            )
        ):
            continue
        base_mro = mro_sets[base_sym]
        attach_by_mixin: dict[str, set[str]] = defaultdict(set)
        for sub_sym in base_leaves:
            sub_decl = classes[sub_sym]
            direct_bases = sub_decl.resolved_base_symbols
            if len(direct_bases) < 2:
                continue
            for mixin_sym in direct_bases:
                if mixin_sym in base_mro or mixin_sym not in classes:
                    continue
                if not _is_public_top_level_class(classes[mixin_sym]):
                    continue
                if not _has_behavior(mixin_sym):
                    continue
                mixin_mro = mro_sets[mixin_sym]
                if base_sym in mixin_mro:
                    continue
                other_brings_base = any(
                    other != mixin_sym
                    and other in mro_sets
                    and base_sym in mro_sets[other]
                    and mixin_sym not in mro_sets[other]
                    and other not in mixin_mro
                    for other in direct_bases
                )
                if other_brings_base:
                    attach_by_mixin[mixin_sym].add(sub_sym)

        for mixin_sym, attach_sites in sorted(attach_by_mixin.items()):
            if len(attach_sites) < _MIN_DIRECT_LEAF_MI_SITES:
                continue
            direct_both_count = sum(
                1
                for site in attach_sites
                if base_sym in classes[site].resolved_base_symbols
            )
            if direct_both_count < _MIN_DIRECT_LEAF_MI_SITES:
                continue
            mixin_leaves = descendants[mixin_sym] & concrete_leaves
            # Paper 1 Fig. 2 / Prop. 4.2: when M also serves concrete leaves outside Base,
            # A_Base and A_M cross (orthogonal MI composition), never under-hoisted slop.
            if mixin_leaves - base_leaves:
                continue
            with_m = frozenset(
                leaf for leaf in base_leaves if mixin_sym in mro_sets[leaf]
            )
            without_m = frozenset(base_leaves - with_m)
            if not without_m:
                continue
            if (
                len(with_m) * _MIN_DOMINANCE_DENOMINATOR
                < len(base_leaves) * _MIN_DOMINANCE_NUMERATOR
            ):
                continue
            if _has_mutually_exclusive_sibling_partition(
                mixin_sym, without_m, mros, mro_sets, classes
            ):
                continue
            if _is_partitioned_by_sub_family(
                base_sym, mixin_sym, with_m, without_m, descendants, mro_sets
            ):
                continue
            raw_hits.append(
                (base_sym, mixin_sym, with_m, without_m, frozenset(attach_sites))
            )

    # 1. Tightest-Base: drop (B_high, M) when a descendant (B_low, M) covers the exact same with_m.
    by_mixin: dict[
        str, list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]
    ] = defaultdict(list)
    for hit in raw_hits:
        by_mixin[hit[1]].append(hit)
    tight_base: list[
        tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]
    ] = []
    for hits in by_mixin.values():
        for hit in hits:
            base_sym, _, with_m, _, _ = hit
            dominated = any(
                other[0] != base_sym
                and other[0] in descendants[base_sym]
                and other[2] == with_m
                for other in hits
            )
            if not dominated:
                tight_base.append(hit)

    # 2. Per-Mixin Subsumption: drop (B_sub, M) when another surviving (B_sup, M) covers a strict superset of with_m.
    by_mixin_tight: dict[
        str, list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]
    ] = defaultdict(list)
    for hit in tight_base:
        by_mixin_tight[hit[1]].append(hit)
    subsumed_by_mixin: list[
        tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]
    ] = []
    for hits in by_mixin_tight.values():
        for hit in hits:
            base_sym, _, with_m, _, _ = hit
            strictly_covered = any(
                other[0] != base_sym and with_m < other[2] for other in hits
            )
            if not strictly_covered:
                subsumed_by_mixin.append(hit)

    # 3. Tightest-Mixin: drop (B, M_high) when a descendant (B, M_low) covers the exact same with_m.
    by_base: dict[
        str, list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]
    ] = defaultdict(list)
    for hit in subsumed_by_mixin:
        by_base[hit[0]].append(hit)
    tight_both: list[
        tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]
    ] = []
    for hits in by_base.values():
        for hit in hits:
            _, mixin_sym, with_m, _, _ = hit
            dominated = any(
                other[1] != mixin_sym
                and other[1] in descendants[mixin_sym]
                and other[2] == with_m
                for other in hits
            )
            if not dominated:
                tight_both.append(hit)

    # 4. Symmetric-pair deduplication: when both (B, M) and (M, B) survive, keep the wider base.
    pair_map = {(hit[0], hit[1]): hit for hit in tight_both}
    candidates: list[PartialSiblingCapabilityCandidate] = []
    for (base_sym, mixin_sym), hit in sorted(pair_map.items()):
        if (
            ForgottenCapabilityCandidate.for_pair(class_index, base_sym, mixin_sym)
            is not None
        ):
            continue
        reverse = pair_map.get((mixin_sym, base_sym))
        if reverse:
            base_total = len(hit[2]) + len(hit[3])
            reverse_total = len(reverse[2]) + len(reverse[3])
            if (base_total, base_sym) < (reverse_total, mixin_sym):
                continue
        candidates.append(
            PartialSiblingCapabilityCandidate(
                base=classes[base_sym],
                mixin=classes[mixin_sym],
                with_mixin_leaves=tuple(classes[s] for s in sorted(hit[2])),
                omitted_leaves=tuple(classes[s] for s in sorted(hit[3])),
                attachment_sites=tuple(classes[s] for s in sorted(hit[4])),
            )
        )
    return tuple(candidates)


class PartialSiblingCapabilityInheritanceDetector(
    CompactClassRepositoryCandidateDetector[PartialSiblingCapabilityCandidate],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PartialSiblingCapabilityConcept,
):
    """Detect under-hoisted behavior-bearing capability mixins repeated on a partial majority of sibling leaves."""

    finding_spec = finding_spec_template(
        PatternId.PARTIAL_SIBLING_CAPABILITY_INHERITANCE,
        "Dedicated capability mixin repeated directly across >=50% of concrete sibling leaves (IMPL-12)",
        "A behavior-bearing capability mixin used exclusively under one base (`A_mixin ⊊ A_base`, "
        "non-crossing) is manually repeated in `>= 2` direct concrete-leaf MI headers covering "
        "`>= 50%` of the base's leaves while sibling(s) omit it. Either the omitted sibling(s) "
        "forgot the capability (hoist onto `Base` via `nra codemod hoist-base`), or `Mixin` "
        "should inherit `Base` so leaves stop repeating `(Base, Mixin)` (Paper1 Prop 4.2, Thm 4.6, Cor 6.2).",
        "hoist the mixin onto the shared base via `nra codemod hoist-base` if omitted siblings should have it, or make the mixin inherit the base so leaves stay at edit locations = 1",
        "common base with >= 2 concrete leaves where a dedicated non-crossing capability mixin is repeated directly in >= 2 leaf MI headers covering >= 50% of leaves",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY,),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
        compression_certificate=lambda candidate: candidate.compression_certificate,
    )

    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        candidates = tuple(
            candidate
            for candidate in partial_sibling_capability_candidates(
                class_index, includes_path=includes_path
            )
            if any(includes_path(Path(loc.file_path)) for loc in candidate.evidence)
        )
        return self._findings_for_candidates(candidates, config)

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[PartialSiblingCapabilityCandidate, ...]:
        del config
        return partial_sibling_capability_candidates(
            context.class_index,
            focused_symbols=context.focused_class_symbols,
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "hoisting a shared base onto a partial sibling capability mixin requires source context",
                (NeededInput.PROOF,),
            )
        evidence_items = finding.evidence
        if len(evidence_items) < 2:
            return self.rejected_evaluation(
                "partial sibling capability synthesis requires base and mixin evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev = evidence_items[0]
        mixin_ev = evidence_items[1]
        base_sym = index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol)
        mixin_sym = index.symbol_for(
            file_path=mixin_ev.file_path, qualname=mixin_ev.symbol
        )
        if base_sym is None or mixin_sym is None:
            return self.rejected_evaluation(
                f"`{base_ev.symbol}` or `{mixin_ev.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        base_cls = index.classes_by_symbol[base_sym]
        mixin_cls = index.classes_by_symbol[mixin_sym]
        family_index = snapshot.required_class_family_index
        base_descendants = frozenset(family_index.descendant_symbols(base_sym))
        mixin_descendants = frozenset(family_index.descendant_symbols(mixin_sym))
        outside_leaves = tuple(
            sorted(
                desc
                for desc in mixin_descendants
                if desc not in base_descendants
                and desc in index.classes_by_symbol
                and not index.classes_by_symbol[desc].is_abstract
                and not family_index.descendant_symbols(desc)
            )
        )
        if outside_leaves:
            return self.rejected_evaluation(
                f"`{mixin_cls.qualname}` also serves concrete leaves outside `{base_cls.qualname}` "
                f"({', '.join(outside_leaves[:3])}); crossing MI cannot fold into "
                f"`{mixin_cls.qualname}({base_cls.simple_name})`",
                (NeededInput.PROOF,),
            )
        operation = HoistSharedBaseOperation(
            target=SourceRewriteTarget(
                file_path=mixin_cls.file_path,
                qualname=mixin_cls.qualname,
            ),
            hoisted_base=SourceRewriteTarget(
                file_path=base_cls.file_path,
                qualname=base_cls.qualname,
            ),
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Make `{mixin_cls.qualname}` inherit `{base_cls.qualname}` and prune redundant "
                    f"`{base_cls.simple_name}` from leaf headers so edit locations drop to 1 "
                    "without adding the mixin to omitted siblings."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class ForgottenCapabilityMixinDetector(
    CompactClassRepositoryCandidateDetector[ForgottenCapabilityCandidate],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ForgottenCapabilityConcept,
):
    """Report each family member that forgot the capability mixin nearly all its siblings inherit."""

    finding_spec = finding_spec_template(
        PatternId.FORGOTTEN_CAPABILITY_MIXIN,
        "A family member forgot the capability mixin its siblings inherit (IMPL-12)",
        "At least three concrete members of a family inherit a capability mixin only that family "
        "uses, and they are "
        "at least two thirds of the members that have not refused it (declared one of its "
        "members themselves); each remaining member forgot it. Inheriting a capability at every "
        "leaf is a memory test a new member fails silently (Paper1 Thm 4.6, Thm 4.14, Cor 6.2).",
        "the family base inheriting the capability once, so every member, future ones included, carries it",
        "family base whose concrete members inherit a capability mixin only they use, at >= 3 members and >= 2/3 of the members that do not refuse it",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY,),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
        compression_certificate=lambda candidate: candidate.compression_certificate,
    )

    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        candidates = tuple(
            candidate
            for candidate in forgotten_capability_candidates(
                class_index, includes_path=includes_path
            )
            if any(includes_path(Path(loc.file_path)) for loc in candidate.evidence)
        )
        return self._findings_for_candidates(candidates, config)

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ForgottenCapabilityCandidate, ...]:
        del config
        return forgotten_capability_candidates(
            context.class_index,
            focused_symbols=context.focused_class_symbols,
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "hoisting a forgotten capability onto its family base requires source context",
                (NeededInput.PROOF,),
            )
        if len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "a forgotten capability finding names its family base and capability",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev, mixin_ev = finding.evidence[0], finding.evidence[1]
        base_symbol = index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol)
        mixin_symbol = index.symbol_for(
            file_path=mixin_ev.file_path, qualname=mixin_ev.symbol
        )
        candidate = (
            None
            if base_symbol is None or mixin_symbol is None
            else ForgottenCapabilityCandidate.for_pair(index, base_symbol, mixin_symbol)
        )
        if candidate is None:
            return self.rejected_evaluation(
                f"`{base_ev.symbol}` no longer has members that forgot `{mixin_ev.symbol}`",
                (NeededInput.PROOF,),
            )
        operation = HoistForgottenCapabilityOperation(
            target=source_rewrite_target(candidate.base),
            mixin_target=source_rewrite_target(candidate.mixin),
            covered_targets=tuple(
                source_rewrite_target(listing) for listing in candidate.covered
            ),
        )
        forgot = ", ".join(f"`{leaf.qualname}`" for leaf in candidate.forgetters)
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"`{candidate.base.qualname}` inherits `{candidate.mixin.qualname}` once, "
                    f"so {forgot} get it and no future member can forget it."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


@dataclass(frozen=True)
class SubclassImportSuitcaseSite(RestatingSite):
    """One `_ = (ClsA, ClsB, ...)` statement referencing bare class names/attributes."""

    module_name: str
    reference_chains: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class SubclassImportSuitcaseModule(RestatingSiteModule):
    """All discarded reference-collection assignments collected from one module."""

    sites: tuple[SubclassImportSuitcaseSite, ...]


class _CollectionElementsProbe(ast.NodeVisitor):
    """Extract elements only when the value is a tuple, list, or set literal."""

    def __init__(self) -> None:
        self.elements: list[ast.expr] = []
        self.matched: bool = False

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.matched = True
        self.elements = list(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self.matched = True
        self.elements = list(node.elts)

    def visit_Set(self, node: ast.Set) -> None:
        self.matched = True
        self.elements = list(node.elts)


class _SuitcaseModuleCollector(ast.NodeVisitor):
    """Collect `_ = (RefA, RefB, ...)` assignments of bare dotted references per module."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._scope_stack: list[str] = []
        self.sites: list[SubclassImportSuitcaseSite] = []

    def _enclosing_symbol(self) -> str:
        if not self._scope_stack:
            return self._module.module_name
        return f"{self._module.module_name}.{'.'.join(self._scope_stack)}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope_stack.append(node.name)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scope_stack.append(node.name)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scope_stack.append(node.name)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        if ExpressionReference.decoded(node.targets[0]).identifier != "_":
            return
        probe = _CollectionElementsProbe()
        probe.visit(node.value)
        if not probe.matched or len(probe.elements) < _MIN_SUITCASE_CLASSES:
            return
        chains: list[tuple[str, ...]] = []
        names: list[str] = []
        for element in probe.elements:
            ref = ExpressionReference.decoded(element)
            chain = ref.attribute_chain
            if not chain:
                return
            chains.append(chain)
            names.append(".".join(chain))
        scope_symbol = self._enclosing_symbol()
        self.sites.append(
            SubclassImportSuitcaseSite(
                file_path=self._module.file_path,
                lineno=node.lineno,
                symbol=scope_symbol,
                group=scope_symbol,
                detail=tuple(names),
                module_name=self._module.module_name,
                reference_chains=tuple(chains),
            )
        )


class SubclassImportSuitcaseSiteFamily(
    RestatingSiteFamily[SubclassImportSuitcaseModule]
):
    """Per-module compact projection collecting `_ = (ClsA, ClsB, ...)` suitcase statements."""

    item_type = SubclassImportSuitcaseModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[SubclassImportSuitcaseSite]:
        if PythonSourcePathPolicy.is_test_path(parsed_module.path):
            return
        collector = _SuitcaseModuleCollector(parsed_module)
        collector.visit(parsed_module.module)
        yield from collector.sites


def _shared_family_root(
    symbols: tuple[str, ...],
    class_index: CompactClassFamilyIndex,
) -> str:
    """Return a shared ancestor name when >= 2 resolved classes belong to one family, else ''."""

    ancestor_counts: dict[str, int] = defaultdict(int)
    for sym in symbols:
        seen_for_sym: set[str] = set()
        for anc in class_index.ancestor_symbols(sym):
            if anc != sym and anc in class_index.classes_by_symbol:
                seen_for_sym.add(anc)
        decl = class_index.classes_by_symbol[sym]
        family_base_name = DeclaredFamily.__name__
        for raw_base in decl.declared_base_names:
            tail = raw_base.rsplit(".", 1)[-1]
            if tail == family_base_name:
                seen_for_sym.add(family_base_name)
        for anc in seen_for_sym:
            ancestor_counts[anc] += 1

    shared = [
        (count, anc)
        for anc, count in ancestor_counts.items()
        if count >= _MIN_SUITCASE_CLASSES
    ]
    if not shared:
        return ""
    shared.sort(key=lambda item: (-item[0], item[1]))
    top_anc = shared[0][1]
    top_decl = class_index.classes_by_symbol.get(top_anc)
    return top_decl.qualname if top_decl else top_anc


class SubclassImportSuitcaseDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Detect `_ = (SubA, SubB, ...)` dummy tuples pinning family subclasses for registration."""

    module_projection_families = (
        SubclassImportSuitcaseSiteFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        local_modules = tuple(
            item
            for m in modules
            if includes_path(m.path)
            for item in collect_family_items(m, SubclassImportSuitcaseSiteFamily)
            if item.sites
        )
        if not local_modules:
            return []
        class_projections = tuple(
            item
            for m in modules
            for item in collect_family_items(m, CompactModuleClassProjectionFamily)
        )
        class_index = CompactClassFamilyIndex.from_projection_groups(
            {CompactModuleClassProjectionFamily: class_projections}
        )
        return self._findings_from_compact_projection_groups_context(
            {
                SubclassImportSuitcaseSiteFamily: local_modules,
                CompactModuleClassProjectionFamily: class_projections,
            },
            class_index,
            DetectorConfig(),
        )
    finding_spec = finding_spec_template(
        PatternId.SUBCLASS_IMPORT_SUITCASE,
        "Hand-maintained `_ = (SubA, SubB, ...)` suitcase pins family subclasses for registration (MEMB-1)",
        "Assigning a tuple/list/set of subclass references to `_` solely to keep their imports "
        "loaded for `__subclasses__()` or `DeclaredFamily` discovery forces every new subclass "
        "to edit two places (edit locations >= 2) and silently drops any omitted subclass "
        "(Paper1 Theorem 4.6, Corollary 6.2; MEMB-1).",
        "derive subclass discovery from the family owner (package/module discovery or `DeclaredFamily` auto-load) and delete the `_ = (...)` suitcase so adding a subclass stays at edit locations = 1",
        "`_ = (SubA, SubB, ...)` where >= 2 referenced classes resolve to indexed subclasses of a shared family root",
        (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: CompactClassFamilyIndex,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        resolver = CompactClassReferenceResolver.from_index(class_projections, context)
        suitcase_modules = SubclassImportSuitcaseSiteFamily.modules_in(
            projections_by_family
        )

        findings: list[RefactorFinding] = []
        for mod in suitcase_modules:
            for site in mod.sites:
                resolved: list[str] = []
                for chain in site.reference_chains:
                    sym = resolver.symbol_for(
                        module_name=site.module_name,
                        reference_parts=chain,
                        allow_unique_unqualified=False,
                    )
                    if sym and sym in context.classes_by_symbol and sym not in resolved:
                        resolved.append(sym)
                if len(resolved) < _MIN_SUITCASE_CLASSES:
                    continue
                shared_root = _shared_family_root(tuple(resolved), context)
                if not shared_root:
                    continue
                listed = ", ".join(
                    f"`{context.classes_by_symbol[sym].simple_name}`"
                    for sym in resolved[:6]
                )
                extra = (
                    f" (+{len(resolved) - 6} more)" if len(resolved) > 6 else ""
                )
                findings.append(
                    self.build_finding(
                        f"`{site.symbol}` pins {len(resolved)} `{shared_root}` subclasses in "
                        f"`_ = ({listed}{extra})` to keep registration imports alive (MEMB-1, "
                        f"edit locations >= 2); have `{shared_root}` own subclass module discovery "
                        "and delete the `_ = (...)` suitcase.",
                        (SourceLocation(site.file_path, site.lineno, site.symbol),),
                    )
                )
        return findings


__all__ = (
    "ForgottenCapabilityMixinDetector",
    "PartialSiblingCapabilityCandidate",
    "PartialSiblingCapabilityInheritanceDetector",
    "SubclassImportSuitcaseDetector",
    "SubclassImportSuitcaseModule",
    "SubclassImportSuitcaseSite",
    "SubclassImportSuitcaseSiteFamily",
    "partial_sibling_capability_candidates",
)
