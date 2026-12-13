"""Detect capabilities inherited by some family siblings and hand-wired by peers (PatternId 105).

When one or more concrete subclasses of a shared base inherit a capability/policy/mixin
class in their MRO while peer subclasses of the same base construct or reference that
same capability class by hand in their class body or declaring module, the lattice is
split: hand-wired peers restate wiring their siblings inherit natively and drift out
of sync (Paper 1 Thm 4.3, Thm 4.6; MEMB-2).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactIndexedClass,
)
from nominal_refactor_advisor.class_references import ClassReferenceRole
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    high_confidence_spec,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import HierarchyCandidateMetrics
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class UnderHoistedCapabilityCandidate:
    """One capability class inherited by some concrete family siblings and hand-wired by peers."""

    base_symbol: str
    base_name: str
    capability_symbol: str
    capability_name: str
    capability_file_path: str
    capability_line: int
    inheriting_names: tuple[str, ...]
    hand_wired_leaves: tuple[tuple[str, str, int], ...]

    def summary(self) -> str:
        hand_names = ", ".join(name for name, _, _ in self.hand_wired_leaves[:5])
        inh_names = ", ".join(self.inheriting_names[:5])
        first_peer = self.hand_wired_leaves[0][0]
        return (
            f"Under `{self.base_name}`, sibling(s) `{inh_names}` inherit `{self.capability_name}` "
            f"while peer(s) `{hand_names}` wire/reference `{self.capability_name}` by hand instead of inheriting it. "
            f"Template: `class {first_peer}({self.capability_name}, {self.base_name}): ...` "
            f"(or hoist `{self.capability_name}` onto `{self.base_name}`) and delete the manual wiring."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            SourceLocation(file_path, line, f"{name} (hand-wires {self.capability_name})")
            for name, file_path, line in self.hand_wired_leaves[:5]
        ) + (
            SourceLocation(
                self.capability_file_path,
                self.capability_line,
                self.capability_name,
            ),
        )

    def metrics(self) -> HierarchyCandidateMetrics:
        return HierarchyCandidateMetrics(
            duplicate_group_count=1,
            class_count=len(self.inheriting_names) + len(self.hand_wired_leaves),
        )


def _concrete_leaf_symbols_by_base(
    context: CompactClassRepositoryContext,
) -> dict[str, tuple[str, ...]]:
    index = context.class_index
    classes = index.classes_by_symbol
    concrete_descendants: dict[str, list[str]] = defaultdict(list)
    for symbol, indexed in classes.items():
        if indexed.is_abstract or is_test_module_path(indexed.file_path):
            continue
        for ancestor in index.ancestor_symbols(symbol):
            if ancestor in classes:
                concrete_descendants[ancestor].append(symbol)
    leaves_by_base: dict[str, tuple[str, ...]] = {}
    for base_symbol, descendants in concrete_descendants.items():
        leaves = tuple(
            sorted(
                symbol
                for symbol in descendants
                if not concrete_descendants.get(symbol)
            )
        )
        if len(leaves) >= 2:
            leaves_by_base[base_symbol] = leaves
    return leaves_by_base


def _body_referenced_classes_by_owner(
    context: CompactClassRepositoryContext,
) -> dict[str, set[str]]:
    index = context.class_index
    classes = index.classes_by_symbol
    resolver = CompactClassReferenceResolver.from_index(context.projections, index)
    referenced: dict[str, set[str]] = defaultdict(set)
    for projection in context.projections:
        if is_test_module_path(projection.file_path):
            continue
        for ref in projection.class_references:
            if not ref.consumer or ref.role is not ClassReferenceRole.CONSTRUCTION:
                continue
            owner_head = ref.consumer.split(".", 1)[0]
            owner_symbol = f"{projection.module_name}.{owner_head}"
            owner_class = classes.get(owner_symbol)
            if owner_class is None or ref.line <= owner_class.line:
                continue
            target_symbol = resolver.symbol_for(
                module_name=projection.module_name,
                reference_parts=ref.reference_parts,
                allow_unique_unqualified=False,
            )
            if target_symbol and target_symbol != owner_symbol:
                referenced[owner_symbol].add(target_symbol)
    return referenced


def _is_capability_mixin_candidate(indexed: CompactIndexedClass) -> bool:
    if indexed.dataclass_declaration.fields or indexed.direct_enum_member_names:
        return False
    if indexed.simple_name.startswith("_"):
        return False
    return bool(indexed.method_names or indexed.abstract_method_names or indexed.body_declarations)


def _universal_registry_framework_roots(
    context: CompactClassRepositoryContext,
) -> frozenset[str]:
    """Return universal registry framework bases (and their ancestors) that parent many independent families."""

    index = context.class_index
    classes = index.classes_by_symbol
    direct_children: dict[str, list[str]] = defaultdict(list)
    for symbol, indexed in classes.items():
        for base_symbol in indexed.resolved_base_symbols:
            if base_symbol in classes:
                direct_children[base_symbol].append(symbol)
    framework_roots: set[str] = set()
    for symbol, indexed in classes.items():
        if not (indexed.declares_autoregister_meta or indexed.has_class_creation_hook):
            continue
        subfamily_roots = [
            child for child in direct_children.get(symbol, ()) if direct_children.get(child)
        ]
        subfamily_packages = {
            classes[child].module_name.rsplit(".", 1)[0] for child in subfamily_roots
        }
        if len(subfamily_roots) >= 3 and len(subfamily_packages) >= 2:
            framework_roots.add(symbol)
            for ancestor in index.ancestor_symbols(symbol):
                if ancestor in classes:
                    framework_roots.add(ancestor)
    return frozenset(framework_roots)


def _external_nominal_bases(
    index: CompactClassFamilyIndex,
    symbol: str,
) -> frozenset[str]:
    """Return external nominal bases inherited by `symbol` or any indexed ancestor.

    External concrete/framework bases (e.g. GUI widgets, screens, C-extension types)
    are outside the repository index, so inheriting an uninherited external base into a
    peer class cannot be proved layout- or identity-safe statically.
    """

    classes = index.classes_by_symbol
    external: set[str] = set()
    for current in (symbol, *index.ancestor_symbols(symbol)):
        indexed = classes.get(current)
        if indexed is None:
            continue
        resolved = set(indexed.resolved_base_symbols)
        resolved_simple = {
            classes[base_symbol].simple_name
            for base_symbol in resolved
            if base_symbol in classes
        }
        for reference in indexed.base_references:
            qualified = reference.qualified_name or ".".join(reference.source_parts)
            if not ClassSymbolResolutionAuthority.establishes_nominal_family(qualified):
                continue
            if qualified in classes or qualified in resolved:
                continue
            if reference.source_parts[-1] in resolved_simple:
                continue
            external.add(qualified)
    return frozenset(external)


def _competes_on_shared_other_family(
    index: CompactClassFamilyIndex,
    cap_symbol: str,
    leaf_symbol: str,
    base_ancestors: frozenset[str],
) -> bool:
    """Return True when `cap_symbol` and `leaf_symbol` are competing sibling branches of
    another shared indexed family outside `base_ancestors` (Paper 1 Thm 4.17)."""

    classes = index.classes_by_symbol
    cap_ancestors = {
        ancestor for ancestor in index.ancestor_symbols(cap_symbol) if ancestor in classes
    }
    leaf_ancestors = {
        ancestor for ancestor in index.ancestor_symbols(leaf_symbol) if ancestor in classes
    }
    shared_other_families = (cap_ancestors & leaf_ancestors) - base_ancestors
    if not shared_other_families:
        return False
    cap_branch = ({cap_symbol} | cap_ancestors) - shared_other_families
    leaf_branch = ({leaf_symbol} | leaf_ancestors) - shared_other_families
    cap_methods = {
        name
        for sym in cap_branch
        if (indexed := classes.get(sym)) is not None
        for name in indexed.method_names
        if not name.startswith("__")
    }
    leaf_methods = {
        name
        for sym in leaf_branch
        if (indexed := classes.get(sym)) is not None
        for name in indexed.method_names
        if not name.startswith("__")
    }
    return not cap_methods.isdisjoint(leaf_methods)


def _under_hoisted_capability_candidates(
    context: CompactClassRepositoryContext,
) -> tuple[UnderHoistedCapabilityCandidate, ...]:
    index = context.class_index
    classes = index.classes_by_symbol
    leaves_by_base = _concrete_leaf_symbols_by_base(context)
    framework_roots = _universal_registry_framework_roots(context)
    referenced_by_owner = _body_referenced_classes_by_owner(context)
    external_bases_cache: dict[str, frozenset[str]] = {}

    def external_bases_of(symbol: str) -> frozenset[str]:
        cached = external_bases_cache.get(symbol)
        if cached is None:
            cached = _external_nominal_bases(index, symbol)
            external_bases_cache[symbol] = cached
        return cached

    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    candidates: list[UnderHoistedCapabilityCandidate] = []
    for base_symbol, leaves in sorted(leaves_by_base.items()):
        if base_symbol in framework_roots:
            continue
        base_class = classes[base_symbol]
        base_ancestors = frozenset({base_symbol, *index.ancestor_symbols(base_symbol)})
        inheritors_by_cap: dict[str, list[str]] = defaultdict(list)
        for leaf in leaves:
            for ancestor in index.ancestor_symbols(leaf):
                if ancestor in classes and ancestor not in base_ancestors:
                    inheritors_by_cap[ancestor].append(leaf)
        for cap_symbol, inheriting_leaves in sorted(inheritors_by_cap.items()):
            cap_class = classes[cap_symbol]
            if base_symbol in index.ancestor_symbols(cap_symbol):
                continue
            if not _is_capability_mixin_candidate(cap_class):
                continue
            cap_external_bases = external_bases_of(cap_symbol)
            inheriting_set = frozenset(inheriting_leaves)
            hand_wired: list[tuple[str, str, int]] = []
            hand_wired_symbols: list[str] = []
            for leaf in leaves:
                if leaf in inheriting_set:
                    continue
                if cap_symbol not in referenced_by_owner.get(leaf, ()):
                    continue
                if cap_external_bases - external_bases_of(leaf):
                    continue
                if _competes_on_shared_other_family(
                    index, cap_symbol, leaf, base_ancestors,
                ):
                    continue
                leaf_class = classes[leaf]
                hand_wired.append(
                    (leaf_class.simple_name, leaf_class.file_path, leaf_class.line)
                )
                hand_wired_symbols.append(leaf)
            if not hand_wired:
                continue
            dedup_key = (cap_symbol, inheriting_set, frozenset(hand_wired_symbols))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            candidates.append(
                UnderHoistedCapabilityCandidate(
                    base_symbol=base_symbol,
                    base_name=base_class.simple_name,
                    capability_symbol=cap_symbol,
                    capability_name=cap_class.simple_name,
                    capability_file_path=cap_class.file_path,
                    capability_line=cap_class.line,
                    inheriting_names=sorted_tuple(
                        classes[leaf].simple_name for leaf in inheriting_leaves
                    ),
                    hand_wired_leaves=tuple(sorted(hand_wired)),
                )
            )
    return tuple(candidates)


class UnderHoistedCapabilityDetector(
    CompactClassRepositoryCandidateDetector[UnderHoistedCapabilityCandidate],
):
    """Capability class inherited by some family siblings while peers wire it by hand."""

    candidate_type = UnderHoistedCapabilityCandidate
    finding_spec = high_confidence_spec(
        PatternId.UNDER_HOISTED_CAPABILITY,
        "Capability inherited by some family siblings and hand-wired by peers",
        "Concrete siblings of one family inherit a capability class in their MRO while peer siblings of the exact same base construct or reference it by hand in their class bodies. Hand-wiring splits the lattice so peers restate wiring and silently drift (Paper 1 Thm 4.3, Thm 4.6; MEMB-2). Template: add the capability to the peer's base list (`class Peer(Capability, Base): ...`) or hoist it onto `Base` if every leaf needs it, and delete the manual wiring.",
        "every sibling needing the capability inherits it via the MRO instead of hand-wiring it",
        "base family with >= 2 concrete leaves where >= 1 leaf inherits a capability class and >= 1 peer leaf references it in its body without inheriting it",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
        metrics=lambda candidate: candidate.metrics(),
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> Sequence[UnderHoistedCapabilityCandidate]:
        del config
        return _under_hoisted_capability_candidates(context)


__all__ = [
    "UnderHoistedCapabilityCandidate",
    "UnderHoistedCapabilityDetector",
]
