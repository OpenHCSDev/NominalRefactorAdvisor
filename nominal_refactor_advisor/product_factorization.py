"""Graph-optimization factorization of crossing class-capability products.

Treats overlapping class declarations across a connected component as a bipartite
incidence graph `(capability bundles x classes)` and finds crossing capability
lattices (`d_down > 0`, Paper 1 Proposition 4.2, Theorem 4.5, Corollary 4.12)
including manually enumerated `p x q` Cartesian products that collapse to
orthogonal mixins composed via multiple inheritance at the owner.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.class_body import ClassBodyDeclarationIdentity
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.compound_classitis import find_cartesian_seed_clusters
from nominal_refactor_advisor.class_overlap import (
    ClassOverlapCandidate,
    ClassOverlapVerdicts,
    top_subpackage,
)
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.models import (
    DeclaredBasePickMetrics,
    DefaultBasePickSpec,
    FindingMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.overlap_receipts import OverlapReceiptKind
from nominal_refactor_advisor.relation_factorization import (
    ExactSearchLimitExceeded,
    ExactSearchLimits,
    RequiredRelation,
    RequiredRelationPair,
    factor_laminar_relation,
)
from nominal_refactor_advisor.source_location import SourceLocation

_EXACT_GAP_MAX_BUNDLES = 8
_EXACT_GAP_MAX_CLASSES = 10
_EXACT_GAP_LIMITS = ExactSearchLimits()
_MAX_METHOD_HOLDERS = 32
_FRAMEWORK_ROOT_SUBPACKAGE_SPAN = 4


CrossingGapCertificate = declare_record('CrossingGapCertificate', [('crossing_pair_count', 'int'), ('single_parent_gap', 'int'), ('gap_is_exact', 'bool')], kw_only=True)


@dataclass(frozen=True)
class ProductCapabilityBundle(DataclassJsonReport):
    """One cohesive capability bundle: declarations sharing the exact same declaring classes."""

    classes: tuple[str, ...]
    members: tuple[str, ...]
    has_method: bool

    @property
    def restated_pairs(self) -> int:
        return len(self.classes) * len(self.members)


@dataclass(frozen=True)
class ProductFactorizationMetrics(DeclaredBasePickMetrics, CrossingGapCertificate):
    """Structured graph-optimization certificate for a crossing capability component."""

    classes: tuple[str, ...]
    bundles: tuple[ProductCapabilityBundle, ...]
    product_rows: int
    product_cols: int
    restated_declaration_pairs: int
    shared_base_symbols: tuple[str, ...] = ()

    @property
    def has_cartesian_grid(self) -> bool:
        return self.product_rows >= 2 and self.product_cols >= 2

    def base_pick_owner_name(
        self, evidence: tuple[SourceLocation, ...]
    ) -> str | None:
        if self.shared_base_symbols:
            return self.shared_base_symbols[0].rpartition(".")[-1]
        if self.classes:
            return self.classes[0].rpartition(".")[-1]
        return evidence[0].subject_symbol if evidence else None

    def base_pick_owner_label(self) -> str:
        return "crossing product family"

    def default_base_pick_spec(
        self,
        evidence: tuple[SourceLocation, ...],
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del evidence, used_names
        # Naming orthogonal domain mixins is always an explicit picker decision;
        # never auto-synthesize attribute-concatenated or numbered mixin names.
        return None

    def finding_identity(
        self,
        summary: str,
        evidence: tuple[SourceLocation, ...],
    ) -> tuple[str, ...]:
        del summary, evidence
        return (
            "manual_product_enumeration",
            *sorted(self.classes),
        )

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        return (finding.detector_id, *sorted(self.classes))

    def regressed_against(self, base: FindingMetrics) -> bool:
        return base.has_fewer_sites_than(self.restated_declaration_pairs)

    def has_fewer_sites_than(self, head_site_count: int) -> bool:
        return self.restated_declaration_pairs < head_site_count

    def product_factorization_bundles(
        self,
    ) -> tuple[tuple[tuple[str, ...], tuple[str, ...], bool], ...]:
        return tuple(
            (bundle.classes, bundle.members, bundle.has_method)
            for bundle in self.bundles
        )

    def product_factorization_family_base(self) -> str:
        if self.shared_base_symbols:
            return self.shared_base_symbols[0]
        return self.classes[0] if self.classes else ""

    def plan_class_names(self) -> tuple[str, ...]:
        return tuple(sorted({sym.rpartition(".")[-1] for sym in self.classes}))


@dataclass(frozen=True)
class ProductFactorizationCandidate:
    """One connected component whose capability bundles cross (`d_down > 0`)."""

    classes: tuple[CompactIndexedClass, ...]
    factorization: ProductFactorizationMetrics

    @property
    def class_symbols(self) -> frozenset[str]:
        return frozenset(cls.symbol for cls in self.classes)

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            SourceLocation(cls.file_path, cls.line, cls.qualname)
            for cls in self.classes
        )

    def metrics(self) -> ProductFactorizationMetrics:
        return self.factorization

    def summary(self) -> str:
        fact = self.factorization
        class_names = ", ".join(f"`{cls.qualname}`" for cls in self.classes[:6])
        if len(self.classes) > 6:
            class_names = f"{class_names}, +{len(self.classes) - 6} more"
        gap_label = (
            f"exact single-parent ancestry gap d_down={fact.single_parent_gap}"
            if fact.gap_is_exact
            else f"single-parent ancestry gap d_down>={fact.single_parent_gap}"
        )
        grid_note = (
            f" (includes a {fact.product_rows}x{fact.product_cols} manual Cartesian product "
            f"collapsible to {fact.product_rows + fact.product_cols} orthogonal axis mixins)"
            if fact.has_cartesian_grid
            else ""
        )
        owner_note = (
            f" under shared base `{fact.shared_base_symbols[0].rpartition('.')[-1]}`"
            if fact.shared_base_symbols
            else ""
        )
        bundle_preview = "; ".join(
            f"[{', '.join(bundle.members[:4])}"
            + (f", +{len(bundle.members) - 4}" if len(bundle.members) > 4 else "")
            + f"] on {len(bundle.classes)} classes"
            for bundle in fact.bundles[:5]
        )
        if len(fact.bundles) > 5:
            bundle_preview = f"{bundle_preview}; +{len(fact.bundles) - 5} more bundles"
        return (
            f"{len(self.classes)} classes ({class_names}){owner_note} manually restate "
            f"{fact.restated_declaration_pairs} (class, declaration) pairs across "
            f"{len(fact.bundles)} crossing capability bundles ({fact.crossing_pair_count} "
            f"crossing pairs, {gap_label}){grid_note}: {bundle_preview}. "
            "Do not extract pairwise mixins one overlap at a time — declare these "
            f"{len(fact.bundles)} orthogonal capability mixins once and compose them via "
            "multiple inheritance at the owner so the product of behaviors is derived "
            "automatically with zero outside pairs (Paper 1 Prop 4.2, Thm 4.5, Cor 4.12)."
        )


def _packages_connected(
    first: CompactIndexedClass,
    second: CompactIndexedClass,
    subpackage_edges: frozenset[tuple[str, str]],
) -> bool:
    left_pkg = top_subpackage(first.module_name)
    right_pkg = top_subpackage(second.module_name)
    return (
        left_pkg == right_pkg
        or (left_pkg, right_pkg) in subpackage_edges
        or (right_pkg, left_pkg) in subpackage_edges
    )


def _framework_root_ancestors(
    verdicts: ClassOverlapVerdicts,
) -> frozenset[str]:
    """Identify repo-wide framework roots (e.g. `DeclaredFamily`, `DataclassJsonReport`)
    whose descendants span many unrelated top-level subpackages."""

    subpackages_by_ancestor: dict[str, set[str]] = defaultdict(set)
    for symbol, indexed in verdicts.bodies.classes_by_symbol.items():
        pkg = top_subpackage(indexed.module_name)
        for ancestor in verdicts.class_index.ancestor_symbols(symbol):
            subpackages_by_ancestor[ancestor].add(pkg)
    return frozenset(
        ancestor
        for ancestor, pkgs in subpackages_by_ancestor.items()
        if len(pkgs) >= _FRAMEWORK_ROOT_SUBPACKAGE_SPAN
    )


def _connected_components(
    adjacency: dict[str, set[str]],
) -> tuple[tuple[str, ...], ...]:
    seen: set[str] = set()
    components: list[tuple[str, ...]] = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack = [start]
        comp: set[str] = set()
        while stack:
            current = stack.pop()
            if current in comp:
                continue
            comp.add(current)
            seen.add(current)
            stack.extend(sorted(adjacency[current] - comp))
        if len(comp) >= 3:
            components.append(tuple(sorted(comp)))
    return tuple(components)


def _non_dunder_method_identities(
    verdicts: ClassOverlapVerdicts,
) -> frozenset[ClassBodyDeclarationIdentity]:
    method_identities: set[ClassBodyDeclarationIdentity] = set()
    for declarations in verdicts.bodies.declarations_by_symbol.values():
        for declaration in declarations.values():
            if declaration.kind.is_concrete_method and not (
                declaration.name.startswith("__") and declaration.name.endswith("__")
            ):
                method_identities.update(declaration.identities)
    return frozenset(method_identities)


def _extract_bundles(
    verdicts: ClassOverlapVerdicts,
    component: frozenset[str],
    *,
    allow_single_method_bundles: bool,
) -> tuple[ProductCapabilityBundle, ...]:
    names_by_extent: dict[frozenset[str], set[str]] = defaultdict(set)
    method_by_extent: dict[frozenset[str], bool] = defaultdict(bool)
    seen_identities: set[ClassBodyDeclarationIdentity] = set()
    for symbol in sorted(component):
        for declaration in verdicts.bodies.declarations_of(symbol).values():
            if declaration.name.startswith("__") and declaration.name.endswith("__"):
                continue
            for identity in declaration.identities:
                if identity in seen_identities:
                    continue
                seen_identities.add(identity)
                holders = frozenset(verdicts.bodies.holders.get(identity, ())) & component
                if len(holders) < 2 or len(holders) >= len(component):
                    continue
                names_by_extent[holders].add(declaration.name)
                if declaration.kind.is_concrete_method:
                    method_by_extent[holders] = True
    bundles: list[ProductCapabilityBundle] = []
    for extent, names in names_by_extent.items():
        has_method = method_by_extent[extent]
        if len(names) < 2 and not (allow_single_method_bundles and has_method):
            continue
        bundles.append(
            ProductCapabilityBundle(
                classes=tuple(sorted(extent)),
                members=tuple(sorted(names)),
                has_method=has_method,
            )
        )
    bundles.sort(key=lambda b: (-len(b.classes), -len(b.members), b.members, b.classes))
    return tuple(bundles)


def _find_cartesian_grid(
    bundles: Sequence[ProductCapabilityBundle],
) -> tuple[int, int]:
    """Find the largest `(p, q)` (`p >= 2, q >= 2`) manual Cartesian product where `p`
    pairwise-disjoint row bundles and `q` pairwise-disjoint column bundles intersect
    at every `(row, col)` cell."""

    extents = [frozenset(b.classes) for b in bundles]
    n = len(extents)
    if n < 4:
        return (0, 0)
    disjoint_groups: list[tuple[int, ...]] = []
    for i in range(n):
        group = [i]
        union = set(extents[i])
        for j in range(i + 1, n):
            if not (union & extents[j]):
                group.append(j)
                union.update(extents[j])
        if len(group) >= 2:
            disjoint_groups.append(tuple(group))
    best_area = 0
    best_dims = (0, 0)
    for row_group in disjoint_groups:
        row_set = set(row_group)
        row_extents = [extents[idx] for idx in row_group]
        compatible_cols = [
            idx
            for idx in range(n)
            if idx not in row_set
            and all(bool(extents[idx] & row_ext) for row_ext in row_extents)
        ]
        if len(compatible_cols) < 2:
            continue
        col_group: list[int] = []
        col_union: set[str] = set()
        for idx in compatible_cols:
            if not (col_union & extents[idx]):
                col_group.append(idx)
                col_union.update(extents[idx])
        if len(col_group) >= 2:
            area = len(row_group) * len(col_group)
            if area > best_area:
                best_area = area
                best_dims = (
                    min(len(row_group), len(col_group)),
                    max(len(row_group), len(col_group)),
                )
    return best_dims


def _single_parent_gap(
    bundles: Sequence[ProductCapabilityBundle],
    crossing_extents: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[int, bool]:
    classes = sorted({cls for bundle in bundles for cls in bundle.classes})
    if (
        len(bundles) <= _EXACT_GAP_MAX_BUNDLES
        and len(classes) <= _EXACT_GAP_MAX_CLASSES
    ):
        bundle_keys = tuple(f"bundle_{idx}" for idx in range(len(bundles)))
        pairs = tuple(
            RequiredRelationPair(
                implementation_key=bundle_keys[idx],
                consumer=cls,
            )
            for idx, bundle in enumerate(bundles)
            for cls in bundle.classes
        )
        try:
            repair = factor_laminar_relation(
                RequiredRelation.from_pairs(bundle_keys, classes, pairs),
                limits=_EXACT_GAP_LIMITS,
            )
            return len(repair.residual.pairs), True
        except ExactSearchLimitExceeded:
            pass
    lower_bound = max(
        min(len(left - right), len(right - left), len(left & right))
        for left, right in crossing_extents
    )
    return lower_bound, False


def certify_crossing_gap(
    axis_extents: Mapping[str, frozenset[str]],
) -> CrossingGapCertificate:
    """Compute the certified single-parent ancestry gap for orthogonal axes."""

    ordered_keys = tuple(sorted(axis_extents))
    extents = tuple(axis_extents[key] for key in ordered_keys)
    crossing_extents: list[tuple[frozenset[str], frozenset[str]]] = []
    for i, first in enumerate(extents):
        for second in extents[i + 1 :]:
            if (first & second) and not (first <= second) and not (second <= first):
                crossing_extents.append((first, second))
    if not crossing_extents:
        return CrossingGapCertificate(
            crossing_pair_count=0,
            single_parent_gap=0,
            gap_is_exact=True,
        )
    bundles = tuple(
        ProductCapabilityBundle(
            classes=tuple(sorted(axis_extents[key])),
            members=(key,),
            has_method=True,
        )
        for key in ordered_keys
    )
    gap, gap_is_exact = _single_parent_gap(bundles, crossing_extents)
    return CrossingGapCertificate(
        crossing_pair_count=len(crossing_extents),
        single_parent_gap=gap,
        gap_is_exact=gap_is_exact,
    )


def _shared_domain_ancestors(
    verdicts: ClassOverlapVerdicts,
    symbols: Sequence[str],
    framework_roots: frozenset[str],
) -> tuple[str, ...]:
    if not symbols:
        return ()
    common = set(verdicts.class_index.ancestor_symbols(symbols[0])) - framework_roots
    for symbol in symbols[1:]:
        common.intersection_update(verdicts.class_index.ancestor_symbols(symbol))
        if not common:
            return ()
    return tuple(sorted(common))


def _append_candidate_for_component(
    verdicts: ClassOverlapVerdicts,
    component_symbols: Sequence[str],
    *,
    allow_single_method: bool,
    framework_roots: frozenset[str],
    out: list[ProductFactorizationCandidate],
) -> None:
    classes_by_symbol = verdicts.bodies.classes_by_symbol
    bundles = _extract_bundles(
        verdicts,
        frozenset(component_symbols),
        allow_single_method_bundles=allow_single_method,
    )
    if len(bundles) < 2:
        return
    extents = [frozenset(bundle.classes) for bundle in bundles]
    crossing_indices: set[int] = set()
    crossing_extents: list[tuple[frozenset[str], frozenset[str]]] = []
    for i in range(len(bundles)):
        for j in range(i + 1, len(bundles)):
            left_ext, right_ext = extents[i], extents[j]
            if (
                (left_ext & right_ext)
                and not (left_ext <= right_ext)
                and not (right_ext <= left_ext)
            ):
                crossing_indices.add(i)
                crossing_indices.add(j)
                crossing_extents.append((left_ext, right_ext))
    if not crossing_extents:
        return
    active_bundles = tuple(bundles[idx] for idx in sorted(crossing_indices))
    active_symbols = sorted(
        {sym for bundle in active_bundles for sym in bundle.classes}
    )
    if len(active_symbols) < 3:
        return
    indexed_classes = tuple(
        classes_by_symbol[sym]
        for sym in active_symbols
        if sym in classes_by_symbol
    )
    if len(indexed_classes) < 3:
        return
    gap, gap_is_exact = _single_parent_gap(active_bundles, crossing_extents)
    if gap < 1:
        return
    product_rows, product_cols = _find_cartesian_grid(active_bundles)
    restated_pairs = sum(bundle.restated_pairs for bundle in active_bundles)
    shared_bases = _shared_domain_ancestors(
        verdicts, active_symbols, framework_roots
    )
    out.append(
        ProductFactorizationCandidate(
            classes=indexed_classes,
            factorization=ProductFactorizationMetrics(
                classes=tuple(cls.symbol for cls in indexed_classes),
                bundles=active_bundles,
                crossing_pair_count=len(crossing_extents),
                single_parent_gap=gap,
                gap_is_exact=gap_is_exact,
                product_rows=product_rows,
                product_cols=product_cols,
                restated_declaration_pairs=restated_pairs,
                shared_base_symbols=shared_bases,
            ),
        )
    )


def _deduplicate_subsumed(
    candidates: Sequence[ProductFactorizationCandidate],
) -> tuple[ProductFactorizationCandidate, ...]:
    ordered = sorted(
        candidates,
        key=lambda cand: (
            -cand.factorization.single_parent_gap,
            -len(cand.classes),
            -cand.factorization.restated_declaration_pairs,
            cand.factorization.classes,
        ),
    )
    kept: list[ProductFactorizationCandidate] = []
    kept_symbol_sets: list[frozenset[str]] = []
    for candidate in ordered:
        sym_set = candidate.class_symbols
        if any(sym_set <= existing for existing in kept_symbol_sets):
            continue
        kept.append(candidate)
        kept_symbol_sets.append(sym_set)
    return tuple(kept)


def focused_product_factorization_seed_symbols(
    verdicts: ClassOverlapVerdicts,
    target_symbols: frozenset[str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Derive `(pass1_seed, pass2_seed)`: Pass-1 domain-family symbols (which only
    read `bodies` + `class_index`, needing zero reference hydration) and Pass-2
    uninherited/sibling overlap symbols touching `target_symbols`."""

    if not target_symbols:
        return (frozenset(), frozenset())
    classes_by_symbol = verdicts.bodies.classes_by_symbol
    framework_roots = _framework_root_ancestors(verdicts)

    # Pass 1: non-framework domain families with >= 3 descendants touching target_symbols.
    target_domain_ancestors: set[str] = set()
    for sym in target_symbols:
        if sym in classes_by_symbol:
            for anc in verdicts.class_index.ancestor_symbols(sym):
                if anc not in framework_roots:
                    target_domain_ancestors.add(anc)
    pass1_descendants: dict[str, set[str]] = defaultdict(set)
    if target_domain_ancestors:
        for symbol in classes_by_symbol:
            for anc in verdicts.class_index.ancestor_symbols(symbol):
                if anc in target_domain_ancestors:
                    pass1_descendants[anc].add(symbol)
    pass1_seed: set[str] = set()
    for raw_descendants in pass1_descendants.values():
        if len(raw_descendants) >= 3:
            pass1_seed.update(raw_descendants)

    # Also seed bounded compound-name Cartesian clusters intersecting target_symbols.
    for cluster in find_cartesian_seed_clusters(
        verdicts.class_index,
        max_cluster_size=_EXACT_GAP_MAX_CLASSES,
    ):
        if cluster & target_symbols:
            pass1_seed.update(cluster)

    # Pass 2: BFS outward from target_symbols via judged light-overlap candidates
    # (`candidates_touching`) plus exact concrete non-dunder method holders.
    method_adj: dict[str, set[str]] = defaultdict(set)
    method_identities = _non_dunder_method_identities(verdicts)
    for identity, raw_holders in verdicts.bodies.holders.items():
        if (
            identity not in method_identities
            or len(raw_holders) < 2
            or len(raw_holders) > _MAX_METHOD_HOLDERS
        ):
            continue
        unique_holders = tuple(dict.fromkeys(raw_holders))
        for i, left_sym in enumerate(unique_holders):
            left_cls = classes_by_symbol.get(left_sym)
            if left_cls is None:
                continue
            left_ancestors = frozenset(verdicts.class_index.ancestor_symbols(left_sym))
            left_domain_ancestors = left_ancestors - framework_roots
            for right_sym in unique_holders[i + 1 :]:
                right_cls = classes_by_symbol.get(right_sym)
                if right_cls is None:
                    continue
                right_ancestors = frozenset(
                    verdicts.class_index.ancestor_symbols(right_sym)
                )
                if left_sym in right_ancestors or right_sym in left_ancestors:
                    continue
                if (
                    left_cls.module_name != right_cls.module_name
                    and not (left_domain_ancestors & right_ancestors)
                ):
                    continue
                method_adj[left_sym].add(right_sym)
                method_adj[right_sym].add(left_sym)

    reachable: set[str] = set()
    queried: set[str] = set()
    frontier: set[str] = set(target_symbols)
    while frontier:
        batch = frozenset(frontier - queried)
        if not batch:
            break
        queried.update(batch)
        next_frontier: set[str] = set()
        for candidate in verdicts.candidates_touching(batch):
            left = candidate.owner.symbol
            rights = candidate.restating_symbols
            if rights and (left in batch or any(r in batch for r in rights)):
                reachable.add(left)
                reachable.update(rights)
                next_frontier.add(left)
                next_frontier.update(rights)
        for sym in batch:
            neighbors = method_adj.get(sym)
            if neighbors:
                reachable.add(sym)
                reachable.update(neighbors)
                next_frontier.update(neighbors)
        frontier = next_frontier - queried
    pass2_seed = frozenset(reachable) if len(reachable) >= 3 else frozenset()
    return (frozenset(pass1_seed), pass2_seed)


def product_factorization_candidates(
    verdicts: ClassOverlapVerdicts,
    *,
    reportable_candidates: Sequence[ClassOverlapCandidate] | None = None,
    seed_symbols: frozenset[str] | None = None,
    pass2_symbols: frozenset[str] | None = None,
) -> tuple[ProductFactorizationCandidate, ...]:
    """Compute crossing capability-product candidates across one scan's classes."""

    classes_by_symbol = verdicts.bodies.classes_by_symbol
    edges = verdicts.subpackage_edges
    framework_roots = _framework_root_ancestors(verdicts)
    results: list[ProductFactorizationCandidate] = []

    # Pass 1: O(N) per-cohesive-domain-family pass. Scans each domain ancestor's
    # descendants directly without hitting ClassBodyIndex's pairwise holder_limit
    # or letting unrelated overlaps blob distinct families together.
    descendants_by_ancestor: dict[str, set[str]] = defaultdict(set)
    for symbol in classes_by_symbol:
        for ancestor in verdicts.class_index.ancestor_symbols(symbol):
            if ancestor not in framework_roots:
                descendants_by_ancestor[ancestor].add(symbol)
    seen_family_sets: set[frozenset[str]] = set()
    for ancestor, raw_descendants in sorted(
        descendants_by_ancestor.items(),
        key=lambda item: (len(item[1]), item[0]),
    ):
        del ancestor
        if len(raw_descendants) < 3:
            continue
        family_set = frozenset(raw_descendants)
        if seed_symbols is not None and not (family_set & seed_symbols):
            continue
        if family_set in seen_family_sets:
            continue
        seen_family_sets.add(family_set)
        _append_candidate_for_component(
            verdicts,
            tuple(sorted(family_set)),
            allow_single_method=True,
            framework_roots=framework_roots,
            out=results,
        )

    if pass2_symbols is not None and not pass2_symbols:
        return _deduplicate_subsumed(results)

    # Pass 2: uninherited / sibling crossing pass over ClassOverlapVerdicts +
    # proved same-module / same-family concrete methods for classes not already
    # covered by a Pass 1 cohesive domain-family finding (catches uninherited
    # AnyIO-style crossings and 1-method-per-axis manual Cartesian products).
    covered_by_family: frozenset[str] = frozenset(
        sym for cand in results for sym in cand.class_symbols
    )
    adjacency: dict[str, set[str]] = defaultdict(set)
    candidates_for_pass2 = (
        verdicts.reportable_candidates
        if reportable_candidates is None
        else reportable_candidates
    )
    for candidate in candidates_for_pass2:
        left_sym = candidate.overlap.first.symbol
        right_sym = candidate.overlap.second.symbol
        if left_sym in covered_by_family or right_sym in covered_by_family:
            continue
        if pass2_symbols is not None and (
            left_sym not in pass2_symbols or right_sym not in pass2_symbols
        ):
            continue
        has_unrelated = any(
            receipt.kind is OverlapReceiptKind.UNRELATED_PACKAGES
            for receipt in candidate.refusals
        )
        has_method = any(
            shared.kind.is_concrete_method
            for shared in candidate.overlap.shared
        )
        if has_unrelated and not has_method:
            continue
        adjacency[left_sym].add(right_sym)
        adjacency[right_sym].add(left_sym)

    method_identities = _non_dunder_method_identities(verdicts)
    for identity, raw_holders in verdicts.bodies.holders.items():
        if (
            identity not in method_identities
            or len(raw_holders) < 2
            or len(raw_holders) > _MAX_METHOD_HOLDERS
        ):
            continue
        unique_holders = tuple(
            sym
            for sym in dict.fromkeys(raw_holders)
            if sym not in covered_by_family
            and (pass2_symbols is None or sym in pass2_symbols)
        )
        for i, left_sym in enumerate(unique_holders):
            left_cls = classes_by_symbol.get(left_sym)
            if left_cls is None:
                continue
            left_ancestors = frozenset(verdicts.class_index.ancestor_symbols(left_sym))
            left_domain_ancestors = left_ancestors - framework_roots
            for right_sym in unique_holders[i + 1 :]:
                right_cls = classes_by_symbol.get(right_sym)
                if right_cls is None:
                    continue
                right_ancestors = frozenset(
                    verdicts.class_index.ancestor_symbols(right_sym)
                )
                if left_sym in right_ancestors or right_sym in left_ancestors:
                    continue
                if (
                    left_cls.module_name != right_cls.module_name
                    and not (left_domain_ancestors & right_ancestors)
                ):
                    continue
                if not _packages_connected(left_cls, right_cls, edges):
                    continue
                if verdicts.python_forbids_pair(left_cls, right_cls):
                    continue
                adjacency[left_sym].add(right_sym)
                adjacency[right_sym].add(left_sym)

    for component_symbols in _connected_components(adjacency):
        if seed_symbols is not None and not (
            frozenset(component_symbols) & seed_symbols
        ):
            continue
        comp_modules = {
            classes_by_symbol[sym].module_name
            for sym in component_symbols
            if sym in classes_by_symbol
        }
        comp_shared_bases = _shared_domain_ancestors(
            verdicts, component_symbols, framework_roots
        )
        _append_candidate_for_component(
            verdicts,
            component_symbols,
            allow_single_method=len(comp_modules) == 1 or bool(comp_shared_bases),
            framework_roots=framework_roots,
            out=results,
        )

    return _deduplicate_subsumed(results)


__all__ = (
    "CrossingGapCertificate",
    "ProductCapabilityBundle",
    "ProductFactorizationCandidate",
    "ProductFactorizationMetrics",
    "certify_crossing_gap",
    "focused_product_factorization_seed_symbols",
    "product_factorization_candidates",
)
