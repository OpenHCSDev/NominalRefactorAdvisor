"""A family member that forgot the capability mixin nearly all its siblings inherit.

When at least three concrete members of a family inherit capability mixin `C`, and
they are at least two thirds of the members that have not refused `C`, every other
member forgot it: inheriting `C` is a per-member memory test (Paper 1 Thm 4.6, Cor 6.2).
The fix is the family base inheriting `C` once, so every member, future ones included,
carries it, and the members that listed `C` themselves drop their copy. `C` must be the
family's own capability: every concrete class that inherits it is a member. A capability
that also serves classes outside the family composes across families (Paper 1 Prop 4.2);
co-occurring with the family is no evidence that the rest of it forgot it. And `C` must
be restated: at least two classes of the family list it themselves. When one intermediate
carries it, inheriting `C` costs one edit location and nothing is left to remember. The
base and `C` must not share a scanned ancestor: then they are sibling branches of one
lattice (two flag mixins of one CLI lattice), not a family and an orthogonal capability,
and the hoist proof refuses them (Paper 1 Prop 4.2).

A member refuses `C` when a class of its own lineage, outside the family base's and
`C`'s, declares a member `C` declares: it already answers that part of `C`'s surface
(an override that raises, or the same member from another capability). A name the
member and `C` both reach through a shared ancestor is a protocol they implement, not a
refusal (every flag mixin of one lattice declares `cli_flag`). A member also refuses
`C` when it inherits one of `C`'s own ancestors through another branch: it took an
alternative to `C` (`TernaryWeights` beside `DenseWeights` under `Weights`). A refuser
is neither reported nor counted, but refusals are exceptions to a default: when as
many members refuse `C` as hold it, `C` is one alternative among several, not the
family's default, and nothing is reported. Abstract members (`ABC`, `@abstractmethod`,
`declared_name=None`) and intermediate classes are not members: only concrete leaves are.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
)
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import ForgottenCapabilityConcept
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.repeated_leaf_mixin import (
    HoistRepeatedLeafMixinOperation,
    RepeatedLeafMixinHoistProof,
    _class_member_names,
    _detector_hoist_mro_is_sound,
    _identity_discriminated_names,
    _is_hoistable_mixin,
    _shares_domain_ancestor,
    identity_discriminated_predicate,
)
from nominal_refactor_advisor.restated_fact_observations import is_dunder
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.source_location import SourceLocation

_MIN_HOLDERS = 3
_MIN_RESTATEMENTS = 2
_HOLDER_SHARE_NUMERATOR = 2
_HOLDER_SHARE_DENOMINATOR = 3


def _is_family_base(indexed: CompactIndexedClass) -> bool:
    return (
        "." not in indexed.qualname
        and not indexed.simple_name.startswith("_")
        and not PythonSourcePathPolicy.is_test_path(Path(indexed.file_path))
    )


def _family_members(
    class_index: CompactClassFamilyIndex,
    base_symbol: str,
    members_cache: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """The concrete leaves under `base_symbol`, outside tests."""

    if members_cache is not None:
        cached = members_cache.get(base_symbol)
        if cached is not None:
            return cached
    classes = class_index.classes_by_symbol
    result = tuple(
        sorted(
            symbol
            for symbol in class_index.descendant_symbols(base_symbol)
            if symbol in classes
            and not class_index.descendant_symbols(symbol)
            and not classes[symbol].is_abstract
            and not PythonSourcePathPolicy.is_test_path(Path(classes[symbol].file_path))
        )
    )
    if members_cache is not None:
        members_cache[base_symbol] = result
    return result


def _lineage(class_index: CompactClassFamilyIndex, symbol: str) -> frozenset[str]:
    return frozenset((symbol, *class_index.ancestor_symbols(symbol)))


def _non_dunder_names_for_symbol(
    classes: dict[str, CompactIndexedClass],
    symbol: str,
    non_dunder_cache: dict[str, frozenset[str]] | None = None,
) -> frozenset[str]:
    if non_dunder_cache is not None:
        cached = non_dunder_cache.get(symbol)
        if cached is not None:
            return cached
    indexed = classes.get(symbol)
    result = (
        frozenset()
        if indexed is None
        else frozenset(
            name for name in _class_member_names(indexed) if not is_dunder(name)
        )
    )
    if non_dunder_cache is not None:
        non_dunder_cache[symbol] = result
    return result


def _declared_names(
    class_index: CompactClassFamilyIndex,
    symbols: frozenset[str],
    non_dunder_cache: dict[str, frozenset[str]] | None = None,
) -> frozenset[str]:
    if not symbols:
        return frozenset()
    classes = class_index.classes_by_symbol
    if len(symbols) == 1:
        only_symbol = next(iter(symbols))
        return _non_dunder_names_for_symbol(classes, only_symbol, non_dunder_cache)
    names: set[str] = set()
    for symbol in symbols:
        if symbol in classes:
            names.update(
                _non_dunder_names_for_symbol(classes, symbol, non_dunder_cache)
            )
    return frozenset(names)


@dataclass(frozen=True)
class CapabilityRefusal:
    """A family member that answers the capability's surface itself or takes an
    alternative to it."""

    member: CompactIndexedClass
    reason: str

    @classmethod
    def of(
        cls,
        class_index: CompactClassFamilyIndex,
        member_symbol: str,
        base_lineage: frozenset[str],
        mixin_lineage: frozenset[str],
        *,
        capability_names: frozenset[str] | None = None,
        non_dunder_cache: dict[str, frozenset[str]] | None = None,
    ) -> CapabilityRefusal | None:
        """Why `member_symbol`, which lacks the capability, refuses it, or None when it
        merely forgot it."""

        classes = class_index.classes_by_symbol
        member_lineage = _lineage(class_index, member_symbol)
        shared_lineage = mixin_lineage & member_lineage
        alternatives = sorted(
            classes[symbol].simple_name
            for symbol in shared_lineage - base_lineage
            if symbol in classes
            and classes[symbol].simple_name != DeclaredFamily.__name__
        )
        if alternatives:
            joined = ", ".join(f"`{name}`" for name in alternatives)
            return cls(classes[member_symbol], f"takes another branch of {joined}")
        cap_names = (
            capability_names
            if capability_names is not None
            else _declared_names(
                class_index, mixin_lineage - base_lineage, non_dunder_cache
            )
        )
        member_own = _declared_names(
            class_index, member_lineage - base_lineage - mixin_lineage, non_dunder_cache
        )
        overlap = cap_names & member_own
        if not overlap:
            return None
        shared_names = (
            _declared_names(class_index, shared_lineage, non_dunder_cache)
            if shared_lineage
            else frozenset()
        )
        refused = sorted(overlap - shared_names)
        if refused:
            joined = ", ".join(f"`{name}`" for name in refused)
            return cls(classes[member_symbol], f"declares {joined}")
        return None

    def describe(self) -> str:
        return (
            f"`{self.member.simple_name}` ({Path(self.member.file_path).name}:"
            f"{self.member.line}) {self.reason}"
        )


@dataclass(frozen=True)
class ForgottenCapabilityCandidate:
    """Family `base` whose members nearly all inherit `mixin`; `forgetters` do not."""

    base: CompactIndexedClass
    mixin: CompactIndexedClass
    holders: tuple[CompactIndexedClass, ...]
    forgetters: tuple[CompactIndexedClass, ...]
    refusals: tuple[CapabilityRefusal, ...]
    covered: tuple[CompactIndexedClass, ...]
    """The classes under `base` that list `mixin` themselves; they drop it after the hoist."""

    @property
    def compression_certificate(self) -> CompressionCertificate:
        return CompressionCertificate.from_object_family(
            manual_object_count=len(self.covered) + len(self.forgetters),
            replacement_shape=ObjectFamilyShape(
                shared_objects=("hoisted_capability_base",),
            ),
            semantic_axes=(self.mixin.simple_name,),
        )

    @classmethod
    def for_pair(
        cls,
        class_index: CompactClassFamilyIndex,
        base_symbol: str,
        mixin_symbol: str,
        *,
        members_cache: dict[str, tuple[str, ...]] | None = None,
        non_dunder_cache: dict[str, frozenset[str]] | None = None,
        is_discriminated: Callable[[str], bool] | None = None,
    ) -> ForgottenCapabilityCandidate | None:
        """The forgotten-capability relation between family `base_symbol` and capability
        `mixin_symbol`, or None when it does not hold."""

        classes = class_index.classes_by_symbol
        base = classes.get(base_symbol)
        mixin = classes.get(mixin_symbol)
        if base is None or mixin is None:
            return None
        base_lineage = _lineage(class_index, base_symbol)
        mixin_lineage = _lineage(class_index, mixin_symbol)
        if mixin_symbol in base_lineage or base_symbol in mixin_lineage:
            return None
        if not _is_family_base(base) or not _is_hoistable_mixin(mixin):
            return None
        if _shares_domain_ancestor(class_index, mixin_symbol, base_symbol):
            return None
        if is_discriminated is not None and is_discriminated(mixin.simple_name):
            return None
        capability_names = _declared_names(
            class_index, mixin_lineage - base_lineage, non_dunder_cache
        )
        if not capability_names:
            return None
        members = _family_members(class_index, base_symbol, members_cache)
        if not frozenset(
            _family_members(class_index, mixin_symbol, members_cache)
        ) <= frozenset(members):
            return None
        holders: list[str] = []
        forgetters: list[str] = []
        refusals: list[CapabilityRefusal] = []
        for member in members:
            member_lineage = _lineage(class_index, member)
            if mixin_symbol in member_lineage:
                holders.append(member)
                continue
            refusal = CapabilityRefusal.of(
                class_index,
                member,
                base_lineage,
                mixin_lineage,
                capability_names=capability_names,
                non_dunder_cache=non_dunder_cache,
            )
            if refusal is None:
                forgetters.append(member)
            else:
                refusals.append(refusal)
        if len(holders) < _MIN_HOLDERS:
            return None
        holders_set = frozenset(holders)
        members_set = frozenset(members)
        if any(
            sub_symbol in classes
            and _is_family_base(classes[sub_symbol])
            and holders_set
            <= (
                sub_members := frozenset(
                    _family_members(class_index, sub_symbol, members_cache)
                )
            )
            and sub_members < members_set
            for sub_symbol in class_index.descendant_symbols(base_symbol)
        ):
            return None
        candidate = cls(
            base=base,
            mixin=mixin,
            holders=tuple(classes[symbol] for symbol in holders),
            forgetters=tuple(classes[symbol] for symbol in forgetters),
            refusals=tuple(refusals),
            covered=tuple(
                classes[symbol]
                for symbol in sorted(class_index.descendant_symbols(base_symbol))
                if symbol in classes
                and mixin_symbol in classes[symbol].resolved_base_symbols
            ),
        )
        if not candidate.establishes_forgetting:
            return None
        covered_symbols = frozenset(cls_item.symbol for cls_item in candidate.covered)
        if not (
            _detector_hoist_mro_is_sound(
                class_index,
                base_symbol,
                mixin_symbol,
                covered_symbols,
                prepend=True,
            )
            or _detector_hoist_mro_is_sound(
                class_index,
                base_symbol,
                mixin_symbol,
                covered_symbols,
                prepend=False,
            )
        ):
            return None
        return candidate

    @property
    def holders_are_default(self) -> bool:
        """Enough members hold the capability, and more hold it than refuse it."""

        return len(self.holders) >= _MIN_HOLDERS and len(self.holders) > len(self.refusals)

    @property
    def forgetters_are_exceptions(self) -> bool:
        """Some members lack it, and holders are two thirds of the members not refusing it."""

        considered = len(self.holders) + len(self.forgetters)
        return bool(self.forgetters) and (
            len(self.holders) * _HOLDER_SHARE_DENOMINATOR
            >= considered * _HOLDER_SHARE_NUMERATOR
        )

    @property
    def establishes_forgetting(self) -> bool:
        """The capability is the family default, restated at several classes, and the
        forgetters are exceptions to it: a per-member memory test some member failed."""

        return (
            self.holders_are_default
            and self.forgetters_are_exceptions
            and len(self.covered) >= _MIN_RESTATEMENTS
        )

    @property
    def holder_symbols(self) -> frozenset[str]:
        return frozenset(holder.symbol for holder in self.holders)

    def summary(self) -> str:
        forgot = ", ".join(
            f"`{leaf.simple_name}` ({Path(leaf.file_path).name}:{leaf.line})"
            for leaf in self.forgetters
        )
        holders = ", ".join(f"`{leaf.simple_name}`" for leaf in self.holders[:4])
        extra = f" (+{len(self.holders) - 4} more)" if len(self.holders) > 4 else ""
        considered = len(self.holders) + len(self.forgetters)
        refused = (
            "; not counted, as they refuse it: "
            + "; ".join(refusal.describe() for refusal in self.refusals)
            if self.refusals
            else ""
        )
        return (
            f"{forgot} forgot capability `{self.mixin.qualname}`: {len(self.holders)} of the "
            f"{considered} concrete `{self.base.qualname}` members that have not refused it "
            f"inherit it ({holders}{extra}), so inheriting it is a per-member memory test "
            f"(edit locations = members). Fix it at the base: `{self.base.simple_name}` "
            f"inherits `{self.mixin.simple_name}` once, every member, future ones included, "
            f"carries it, and the {len(self.covered)} class(es) listing it drop their copy "
            f"(`nra PATH --codemod-synthesize-plan`){refused} (Paper1 Thm 4.6, Thm 4.14, Cor 6.2)."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.base.file_path, self.base.line, self.base.qualname),
            SourceLocation(self.mixin.file_path, self.mixin.line, self.mixin.qualname),
            *(
                SourceLocation(leaf.file_path, leaf.line, leaf.qualname)
                for leaf in self.forgetters
            ),
        )


def _pair_candidates(
    class_index: CompactClassFamilyIndex,
    *,
    includes_path: Callable[[Path], bool] | None = None,
    focused_symbols: frozenset[str] | None = None,
    is_discriminated: Callable[[str], bool] | None = None,
) -> Iterator[ForgottenCapabilityCandidate]:
    classes = class_index.classes_by_symbol
    in_scope_paths: frozenset[str] | None = None
    if focused_symbols is not None:
        if not focused_symbols:
            return
        in_scope_paths = frozenset(
            classes[sym].file_path for sym in focused_symbols if sym in classes
        )
        if not in_scope_paths:
            return
    elif includes_path is not None:
        unique_paths = {c.file_path for c in classes.values()}
        in_scope_paths = frozenset(p for p in unique_paths if includes_path(Path(p)))
        if not in_scope_paths:
            return
    members_cache: dict[str, tuple[str, ...]] = {}
    non_dunder_cache: dict[str, frozenset[str]] = {}
    hoistable_cache: dict[str, bool] = {}

    def _mixin_is_hoistable(sym: str) -> bool:
        cached = hoistable_cache.get(sym)
        if cached is not None:
            return cached
        mixin_cls = classes.get(sym)
        val = mixin_cls is not None and _is_hoistable_mixin(mixin_cls)
        hoistable_cache[sym] = val
        return val

    def _candidates_for_base(
        base_symbol: str,
        members: tuple[str, ...],
        candidate_mixins: frozenset[str],
    ) -> list[ForgottenCapabilityCandidate]:
        if not candidate_mixins:
            return []
        holder_counts: dict[str, int] = defaultdict(int)
        for member in members:
            for ancestor in class_index.ancestor_symbols(member):
                holder_counts[ancestor] += 1
        found: list[ForgottenCapabilityCandidate] = []
        for mixin_symbol in sorted(candidate_mixins):
            if (
                _MIN_HOLDERS <= holder_counts[mixin_symbol] < len(members)
                and _mixin_is_hoistable(mixin_symbol)
            ):
                candidate = ForgottenCapabilityCandidate.for_pair(
                    class_index,
                    base_symbol,
                    mixin_symbol,
                    members_cache=members_cache,
                    non_dunder_cache=non_dunder_cache,
                    is_discriminated=is_discriminated,
                )
                if candidate is not None:
                    found.append(candidate)
        return found

    if in_scope_paths is not None:
        in_scope_syms = {
            sym for sym, cls_decl in classes.items() if cls_decl.file_path in in_scope_paths
        }
        if not in_scope_syms:
            return
        touching_bases: set[str] = set(in_scope_syms)
        for sym in in_scope_syms:
            for anc in class_index.ancestor_symbols(sym):
                if anc in classes:
                    touching_bases.add(anc)
        seen_bases: set[str] = set()
        touching_results: list[ForgottenCapabilityCandidate] = []
        supersession_mixins: set[str] = {
            sym for sym in in_scope_syms if _mixin_is_hoistable(sym)
        }
        for base_symbol in sorted(touching_bases):
            seen_bases.add(base_symbol)
            base_cls = classes[base_symbol]
            descendants = class_index.descendant_symbols(base_symbol)
            if len(descendants) <= _MIN_HOLDERS or not _is_family_base(base_cls):
                continue
            members = _family_members(class_index, base_symbol, members_cache)
            if len(members) <= _MIN_HOLDERS:
                continue
            listed = frozenset(
                listed_base
                for symbol in descendants
                if symbol in classes
                for listed_base in classes[symbol].resolved_base_symbols
            )
            found = _candidates_for_base(base_symbol, members, listed)
            if found:
                touching_results.extend(found)
                for cand in found:
                    supersession_mixins.add(cand.mixin.symbol)
        if not supersession_mixins:
            yield from touching_results
            return
        extra_bases: set[str] = set()
        for m_sym in supersession_mixins:
            for desc_sym in class_index.descendant_symbols(m_sym):
                for anc in class_index.ancestor_symbols(desc_sym):
                    if anc not in seen_bases and anc in classes:
                        extra_bases.add(anc)
        extra_results: list[ForgottenCapabilityCandidate] = []
        for base_symbol in sorted(extra_bases):
            base_cls = classes[base_symbol]
            descendants = class_index.descendant_symbols(base_symbol)
            if len(descendants) <= _MIN_HOLDERS or not _is_family_base(base_cls):
                continue
            members = _family_members(class_index, base_symbol, members_cache)
            if len(members) <= _MIN_HOLDERS:
                continue
            listed = frozenset(
                listed_base
                for symbol in descendants
                if symbol in classes
                for listed_base in classes[symbol].resolved_base_symbols
            )
            candidate_mixins = listed & supersession_mixins
            if candidate_mixins:
                extra_results.extend(_candidates_for_base(base_symbol, members, candidate_mixins))
        if not extra_results:
            yield from touching_results
            return
        combined = sorted(
            (*touching_results, *extra_results),
            key=lambda cand: (cand.base.symbol, cand.mixin.symbol),
        )
        yield from combined
        return

    for base_symbol in sorted(classes):
        base_cls = classes[base_symbol]
        descendants = class_index.descendant_symbols(base_symbol)
        if len(descendants) <= _MIN_HOLDERS:
            continue
        if not _is_family_base(base_cls):
            continue
        members = _family_members(class_index, base_symbol, members_cache)
        if len(members) <= _MIN_HOLDERS:
            continue
        listed = frozenset(
            listed_base
            for symbol in descendants
            if symbol in classes
            for listed_base in classes[symbol].resolved_base_symbols
        )
        yield from _candidates_for_base(base_symbol, members, listed)


def forgotten_capability_candidates(
    class_index: CompactClassFamilyIndex,
    *,
    projections: Iterable[CompactModuleClassProjection] | None = None,
    includes_path: Callable[[Path], bool] | None = None,
    focused_symbols: frozenset[str] | None = None,
    is_discriminated: Callable[[str], bool] | None = None,
) -> tuple[ForgottenCapabilityCandidate, ...]:
    """Every family member that forgot a capability its siblings inherit, one per
    (family base, capability). Per capability, a base is dropped when a descendant base
    has the same holders (the tighter family owns them) or another base's holders are a
    strict superset (the wider family owns them)."""

    if is_discriminated is None and projections is not None:
        discriminated_names = _identity_discriminated_names(projections)
        is_discriminated = discriminated_names.__contains__

    by_mixin: dict[str, list[ForgottenCapabilityCandidate]] = defaultdict(list)
    for candidate in _pair_candidates(
        class_index,
        includes_path=includes_path,
        focused_symbols=focused_symbols,
        is_discriminated=is_discriminated,
    ):
        by_mixin[candidate.mixin.symbol].append(candidate)
    kept: list[ForgottenCapabilityCandidate] = []
    for candidates in by_mixin.values():
        for candidate in candidates:
            descendants = frozenset(class_index.descendant_symbols(candidate.base.symbol))
            if any(
                other.base.symbol in descendants
                and other.holder_symbols == candidate.holder_symbols
                for other in candidates
            ):
                continue
            if any(
                candidate.holder_symbols < other.holder_symbols for other in candidates
            ):
                continue
            kept.append(candidate)
    return tuple(
        sorted(
            kept,
            key=lambda item: (item.base.file_path, item.base.line, item.mixin.qualname),
        )
    )


class ForgottenCapabilityHoistProof(RepeatedLeafMixinHoistProof):
    """Hoist proof that lets the members lacking the capability gain it.

    A member that lacked the capability gains its members; a member that refused it
    keeps its own declarations, which still win. Whatever any member resolves today must
    resolve to the same declaration afterwards; the member for which it would not must
    not get the capability, and the C3 check names it with its file and line."""

    @classmethod
    def require_uncovered_members_kept(
        cls,
        index: CompactClassFamilyIndex,
        base: OverlapClass,
        mixin: OverlapClass,
        covered_symbols: frozenset[str],
    ) -> None:
        del index, base, mixin, covered_symbols


class HoistForgottenCapabilityOperation(HoistRepeatedLeafMixinOperation):
    """Hoist a capability onto the family base so the members that forgot it get it,
    and drop it from the classes that listed it themselves."""

    proof_type = ForgottenCapabilityHoistProof


class ForgottenCapabilityFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ForgottenCapabilityConcept,
):
    """Re-establish the forgotten-capability relation on the current source, then hoist
    the capability onto the family base."""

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
            else ForgottenCapabilityCandidate.for_pair(
                index,
                base_symbol,
                mixin_symbol,
                is_discriminated=identity_discriminated_predicate(
                    snapshot.parsed_modules
                ),
            )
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


__all__ = (
    "CapabilityRefusal",
    "ForgottenCapabilityCandidate",
    "ForgottenCapabilityFindingRecipeSynthesizer",
    "ForgottenCapabilityHoistProof",
    "HoistForgottenCapabilityOperation",
    "forgotten_capability_candidates",
)
