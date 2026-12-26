from __future__ import annotations
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.class_body import ClassBodyDeclarationIdentity
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.compound_classitis import find_cartesian_family_grids, find_cartesian_seed_clusters
from nominal_refactor_advisor.class_overlap import ClassOverlapCandidate, ClassOverlapVerdicts, top_subpackage
from nominal_refactor_advisor.models import DeclaredBasePickMetrics
from nominal_refactor_advisor.overlap_receipts import OverlapReceiptKind
from nominal_refactor_advisor.relation_factorization import ExactSearchLimitExceeded, ExactSearchLimits, RequiredRelation, RequiredRelationPair, factor_laminar_relation
from nominal_refactor_advisor.source_location import SourceLocation
_EXACT_GAP_MAX_BUNDLES = 8
_EXACT_GAP_MAX_CLASSES = 10
_SEED_CLUSTER_MAX_CLASSES = 64
_EXACT_GAP_LIMITS = ExactSearchLimits()
_MAX_METHOD_HOLDERS = 128
_FRAMEWORK_ROOT_SUBPACKAGE_SPAN = 4

@dataclass(frozen=True, kw_only=True)
class CrossingGapCertificate:
    crossing_pair_count: int
    single_parent_gap: int
    gap_is_exact: bool

@dataclass(frozen=True)
class ProductCapabilityBundle:
    classes: tuple[str, ...]
    members: tuple[str, ...]
    has_method: bool

    @property
    def restated_pairs(self):
        return len(self.classes) * len(self.members)

@dataclass(frozen=True)
class ProductFactorizationMetrics(DeclaredBasePickMetrics, CrossingGapCertificate):
    classes: tuple[str, ...]
    bundles: tuple[ProductCapabilityBundle, ...]
    product_rows: int
    product_cols: int
    restated_declaration_pairs: int
    shared_base_symbols: tuple[str, ...] = ()

    @property
    def has_cartesian_grid(self):
        return self.product_rows >= 2 and self.product_cols >= 2

    def base_pick_owner_name(self, evidence):
        return self.shared_base_symbols[0].rpartition('.')[-1] if self.shared_base_symbols else self.classes[0].rpartition('.')[-1] if self.classes else evidence[0].subject_symbol if evidence else None

    def base_pick_owner_label(self):
        return 'crossing product family'

    def default_base_pick_spec(self, evidence, used_names):
        return None

    def finding_identity(self, summary, evidence):
        return ('manual_product_enumeration', *sorted(self.classes))

    def diff_delta_key(self, finding):
        return (finding.detector_id, *sorted(self.classes))

    def regressed_against(self, base):
        return base.has_fewer_sites_than(self.restated_declaration_pairs)

    def has_fewer_sites_than(self, head_site_count):
        return self.restated_declaration_pairs < head_site_count

    def product_factorization_bundles(self):
        return tuple(((bundle.classes, bundle.members, bundle.has_method) for bundle in self.bundles))

    def product_factorization_family_base(self):
        return self.shared_base_symbols[0] if self.shared_base_symbols else self.classes[0] if self.classes else ''

    def plan_class_names(self):
        return tuple(sorted({sym.rpartition('.')[-1] for sym in self.classes}))

@dataclass(frozen=True)
class ProductFactorizationCandidate:
    classes: tuple[CompactIndexedClass, ...]
    factorization: ProductFactorizationMetrics

    @property
    def class_symbols(self) -> frozenset[str]:
        return frozenset((cls.symbol for cls in self.classes))

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple((SourceLocation(cls.file_path, cls.line, cls.qualname) for cls in self.classes))

    def metrics(self) -> ProductFactorizationMetrics:
        return self.factorization

    def summary(self) -> str:
        fact = self.factorization
        class_names = ', '.join((f'`{cls.qualname}`' for cls in self.classes[:6]))
        if len(self.classes) > 6:
            class_names = f'{class_names}, +{len(self.classes) - 6} more'
        gap_label = f'exact single-parent ancestry gap d_down={fact.single_parent_gap}' if fact.gap_is_exact else f'single-parent ancestry gap d_down>={fact.single_parent_gap}'
        grid_note = f' (includes a {fact.product_rows}x{fact.product_cols} manual Cartesian product collapsible to {fact.product_rows + fact.product_cols} orthogonal axis mixins)' if fact.has_cartesian_grid else ''
        owner_note = f" under shared base `{fact.shared_base_symbols[0].rpartition('.')[-1]}`" if fact.shared_base_symbols else ''
        bundle_preview = '; '.join((f"[{', '.join(bundle.members[:4])}" + (f', +{len(bundle.members) - 4}' if len(bundle.members) > 4 else '') + f'] on {len(bundle.classes)} classes' for bundle in fact.bundles[:5]))
        if len(fact.bundles) > 5:
            bundle_preview = f'{bundle_preview}; +{len(fact.bundles) - 5} more bundles'
        return f'{len(self.classes)} classes ({class_names}){owner_note} manually restate {fact.restated_declaration_pairs} (class, declaration) pairs across {len(fact.bundles)} crossing capability bundles ({fact.crossing_pair_count} crossing pairs, {gap_label}){grid_note}: {bundle_preview}. Do not extract pairwise mixins one overlap at a time — declare these {len(fact.bundles)} orthogonal capability mixins once and compose them via multiple inheritance at the owner so the product of behaviors is derived automatically with zero outside pairs (Paper 1 Prop 4.2, Thm 4.5, Cor 4.12).'

def _packages_connected(first: CompactIndexedClass, second: CompactIndexedClass, subpackage_edges: frozenset[tuple[str, str]]) -> bool:
    return (left_pkg := top_subpackage(first.module_name)) == (right_pkg := top_subpackage(second.module_name)) or (left_pkg, right_pkg) in subpackage_edges or (right_pkg, left_pkg) in subpackage_edges

def _framework_root_ancestors(verdicts: ClassOverlapVerdicts) -> frozenset[str]:
    subpackages_by_ancestor: dict[str, set[str]] = defaultdict(set)
    for symbol, indexed in verdicts.bodies.classes_by_symbol.items():
        pkg = top_subpackage(indexed.module_name)
        for ancestor in verdicts.class_index.ancestor_symbols(symbol):
            subpackages_by_ancestor[ancestor].add(pkg)
    return frozenset((ancestor for ancestor, pkgs in subpackages_by_ancestor.items() if len(pkgs) >= _FRAMEWORK_ROOT_SUBPACKAGE_SPAN))

def _connected_components(adjacency: dict[str, set[str]]) -> tuple[tuple[str, ...], ...]:
    seen: set[str] = set()
    components: list[tuple[str, ...]] = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack = [start]
        comp: set[str] = set()
        while stack:
            if (current := stack.pop()) in comp:
                continue
            comp.add(current)
            seen.add(current)
            stack.extend(sorted(adjacency[current] - comp))
        if len(comp) >= 3:
            components.append(tuple(sorted(comp)))
    return tuple(components)

def _non_dunder_method_identities(verdicts: ClassOverlapVerdicts) -> frozenset[ClassBodyDeclarationIdentity]:
    return frozenset((_item for declarations in verdicts.bodies.declarations_by_symbol.values() for declaration in declarations.values() if declaration.kind.is_concrete_method and (not (declaration.name.startswith('__') and declaration.name.endswith('__'))) for _item in declaration.identities))

def _extract_bundles(verdicts: ClassOverlapVerdicts, component: frozenset[str], *, allow_single_method_bundles: bool) -> tuple[ProductCapabilityBundle, ...]:
    names_by_extent: dict[frozenset[str], set[str]] = defaultdict(set)
    method_by_extent: dict[frozenset[str], bool] = defaultdict(bool)
    seen_identities: set[ClassBodyDeclarationIdentity] = set()
    for symbol in sorted(component):
        for declaration in verdicts.bodies.declarations_of(symbol).values():
            if not (declaration.name.startswith('__') and declaration.name.endswith('__')):
                for identity in declaration.identities:
                    if identity in seen_identities:
                        continue
                    seen_identities.add(identity)
                    if len((holders := (frozenset(verdicts.bodies.holders.get(identity, ())) & component))) < 2 or len(holders) >= len(component):
                        continue
                    names_by_extent[holders].add(declaration.name)
                    if declaration.kind.is_concrete_method:
                        method_by_extent[holders] = True
    bundles: list[ProductCapabilityBundle] = []
    for extent, names in names_by_extent.items():
        has_method = method_by_extent[extent]
        if len(names) < 2 and (not (allow_single_method_bundles and has_method)):
            continue
        bundles.append(ProductCapabilityBundle(classes=tuple(sorted(extent)), members=tuple(sorted(names)), has_method=has_method))
    bundles.sort(key=lambda b: (-len(b.classes), -len(b.members), b.members, b.classes))
    return tuple(bundles)

def _find_cartesian_grid(bundles: Sequence[ProductCapabilityBundle]) -> tuple[int, int]:
    if (n := len((extents := [frozenset(b.classes) for b in bundles]))) < 4:
        return (0, 0)
    disjoint_groups: list[tuple[int, ...]] = []
    for i in range(n):
        group = [i]
        union = set(extents[i])
        for j in range(i + 1, n):
            if not union & extents[j]:
                group.append(j)
                union.update(extents[j])
        if len(group) >= 2:
            disjoint_groups.append(tuple(group))
    best_area = 0
    best_dims = (0, 0)
    for row_group in disjoint_groups:
        row_set = set(row_group)
        row_extents = [extents[idx] for idx in row_group]
        if len((compatible_cols := [idx for idx in range(n) if idx not in row_set and all((bool(extents[idx] & row_ext) for row_ext in row_extents))])) < 2:
            continue
        col_group: list[int] = []
        col_union: set[str] = set()
        for idx in compatible_cols:
            if not col_union & extents[idx]:
                col_group.append(idx)
                col_union.update(extents[idx])
        if len(col_group) >= 2 and (area := (len(row_group) * len(col_group))) > best_area:
            best_area = area
            best_dims = (min(len(row_group), len(col_group)), max(len(row_group), len(col_group)))
    return best_dims

def _single_parent_gap(bundles: Sequence[ProductCapabilityBundle], crossing_extents: Sequence[tuple[frozenset[str], frozenset[str]]]) -> tuple[int, bool]:
    classes = sorted({cls for bundle in bundles for cls in bundle.classes})
    if len(bundles) <= _EXACT_GAP_MAX_BUNDLES and len(classes) <= _EXACT_GAP_MAX_CLASSES:
        bundle_keys = tuple((f'bundle_{idx}' for idx in range(len(bundles))))
        pairs = tuple((RequiredRelationPair(implementation_key=bundle_keys[idx], consumer=cls) for idx, bundle in enumerate(bundles) for cls in bundle.classes))
        try:
            return (len(factor_laminar_relation(RequiredRelation.from_pairs(bundle_keys, classes, pairs), limits=_EXACT_GAP_LIMITS).residual.pairs), True)
        except ExactSearchLimitExceeded:
            pass
    return (max((min(len(left - right), len(right - left), len(left & right)) for left, right in crossing_extents)), False)

def certify_crossing_gap(axis_extents: Mapping[str, frozenset[str]]) -> CrossingGapCertificate:
    ordered_keys = tuple(sorted(axis_extents))
    extents = tuple((axis_extents[key] for key in ordered_keys))
    if not (crossing_extents := [(first, second) for i, first in enumerate(extents) for second in extents[i + 1:] if first & second and (not first <= second) and (not second <= first)]):
        return CrossingGapCertificate(crossing_pair_count=0, single_parent_gap=0, gap_is_exact=True)
    gap, gap_is_exact = _single_parent_gap(tuple((ProductCapabilityBundle(classes=tuple(sorted(axis_extents[key])), members=(key,), has_method=True) for key in ordered_keys)), crossing_extents)
    return CrossingGapCertificate(crossing_pair_count=len(crossing_extents), single_parent_gap=gap, gap_is_exact=gap_is_exact)

def _shared_domain_ancestors(verdicts: ClassOverlapVerdicts, symbols: Sequence[str], framework_roots: frozenset[str]) -> tuple[str, ...]:
    if not symbols:
        return ()
    common = set(verdicts.class_index.ancestor_symbols(symbols[0])) - framework_roots
    for symbol in symbols[1:]:
        common.intersection_update(verdicts.class_index.ancestor_symbols(symbol))
        if not common:
            return ()
    return tuple(sorted(common))

def _append_candidate_for_component(verdicts: ClassOverlapVerdicts, component_symbols: Sequence[str], *, allow_single_method: bool, framework_roots: frozenset[str], out: list[ProductFactorizationCandidate]) -> None:
    classes_by_symbol = verdicts.bodies.classes_by_symbol
    if len((bundles := _extract_bundles(verdicts, frozenset(component_symbols), allow_single_method_bundles=allow_single_method))) < 2:
        return
    extents = [frozenset(bundle.classes) for bundle in bundles]
    crossing_indices: set[int] = set()
    crossing_extents: list[tuple[frozenset[str], frozenset[str]]] = []
    for i in range(len(bundles)):
        for j in range(i + 1, len(bundles)):
            left_ext, right_ext = (extents[i], extents[j])
            if left_ext & right_ext and (not left_ext <= right_ext) and (not right_ext <= left_ext):
                crossing_indices.add(i)
                crossing_indices.add(j)
                crossing_extents.append((left_ext, right_ext))
    if not crossing_extents:
        return
    active_bundles = tuple((bundles[idx] for idx in sorted(crossing_indices)))
    if len((active_symbols := sorted({sym for bundle in active_bundles for sym in bundle.classes}))) < 3 or len((indexed_classes := tuple((classes_by_symbol[sym] for sym in active_symbols if sym in classes_by_symbol)))) < 3:
        return
    gap, gap_is_exact = _single_parent_gap(active_bundles, crossing_extents)
    if gap < 1:
        return
    product_rows, product_cols = _find_cartesian_grid(active_bundles)
    restated_pairs = sum((bundle.restated_pairs for bundle in active_bundles))
    shared_bases = _shared_domain_ancestors(verdicts, active_symbols, framework_roots)
    out.append(ProductFactorizationCandidate(classes=indexed_classes, factorization=ProductFactorizationMetrics(classes=tuple((cls.symbol for cls in indexed_classes)), bundles=active_bundles, crossing_pair_count=len(crossing_extents), single_parent_gap=gap, gap_is_exact=gap_is_exact, product_rows=product_rows, product_cols=product_cols, restated_declaration_pairs=restated_pairs, shared_base_symbols=shared_bases)))

def _deduplicate_subsumed(candidates: Sequence[ProductFactorizationCandidate]) -> tuple[ProductFactorizationCandidate, ...]:
    ordered = sorted(candidates, key=lambda cand: (-cand.factorization.single_parent_gap, -len(cand.classes), -cand.factorization.restated_declaration_pairs, cand.factorization.classes))
    kept: list[ProductFactorizationCandidate] = []
    kept_symbol_sets: list[frozenset[str]] = []
    for candidate in ordered:
        sym_set = candidate.class_symbols
        if any((sym_set <= existing for existing in kept_symbol_sets)):
            continue
        kept.append(candidate)
        kept_symbol_sets.append(sym_set)
    return tuple(kept)

def focused_product_factorization_seed_symbols(verdicts: ClassOverlapVerdicts, target_symbols: frozenset[str]) -> tuple[frozenset[str], frozenset[str]]:
    if not target_symbols:
        return (frozenset(), frozenset())
    classes_by_symbol = verdicts.bodies.classes_by_symbol
    framework_roots = _framework_root_ancestors(verdicts)
    target_domain_ancestors: set[str] = {anc for sym in target_symbols if sym in classes_by_symbol for anc in verdicts.class_index.ancestor_symbols(sym) if anc not in framework_roots}
    target_fw_subpkgs: set[tuple[str, str]] = {(anc, top_subpackage(classes_by_symbol[sym].module_name)) for sym in target_symbols if sym in classes_by_symbol for anc in verdicts.class_index.ancestor_symbols(sym) if anc in framework_roots}
    target_modules: set[str] = {classes_by_symbol[sym].module_name for sym in target_symbols if sym in classes_by_symbol}
    pass1_descendants: dict[str, set[str]] = defaultdict(set)
    fw_subpkg_descendants: dict[tuple[str, str], set[str]] = defaultdict(set)
    mod_descendants: dict[str, set[str]] = defaultdict(set)
    for symbol, indexed in classes_by_symbol.items():
        if indexed.module_name in target_modules:
            mod_descendants[indexed.module_name].add(symbol)
        if target_domain_ancestors or target_fw_subpkgs:
            subpkg = top_subpackage(indexed.module_name)
            for anc in verdicts.class_index.ancestor_symbols(symbol):
                if anc in target_domain_ancestors:
                    pass1_descendants[anc].add(symbol)
                elif (anc, subpkg) in target_fw_subpkgs:
                    fw_subpkg_descendants[anc, subpkg].add(symbol)
    pass1_seed: set[str] = {_item for raw_descendants in pass1_descendants.values() if len(raw_descendants) >= 3 for _item in raw_descendants}
    for raw_descendants in fw_subpkg_descendants.values():
        if len(raw_descendants) >= 3:
            pass1_seed.update(raw_descendants)
    for raw_mod_syms in mod_descendants.values():
        if len(raw_mod_syms) >= 3:
            pass1_seed.update(raw_mod_syms)
    for cluster in find_cartesian_seed_clusters(verdicts.class_index, max_cluster_size=_SEED_CLUSTER_MAX_CLASSES):
        if cluster & target_symbols:
            pass1_seed.update(cluster)
    for grid in find_cartesian_family_grids(verdicts.class_index):
        if (grid_syms := frozenset(grid.leaf_symbols)) & target_symbols:
            pass1_seed.update(grid_syms)
    method_adj: dict[str, set[str]] = defaultdict(set)
    method_identities = _non_dunder_method_identities(verdicts)
    for identity, raw_holders in verdicts.bodies.holders.items():
        if identity not in method_identities or len(raw_holders) < 2 or len(raw_holders) > _MAX_METHOD_HOLDERS:
            continue
        unique_holders = tuple(dict.fromkeys(raw_holders))
        for i, left_sym in enumerate(unique_holders):
            if (left_cls := classes_by_symbol.get(left_sym)) is None:
                continue
            left_ancestors = frozenset(verdicts.class_index.ancestor_symbols(left_sym))
            left_domain_ancestors = left_ancestors - framework_roots
            for right_sym in unique_holders[i + 1:]:
                if (right_cls := classes_by_symbol.get(right_sym)) is None or left_sym in (right_ancestors := frozenset(verdicts.class_index.ancestor_symbols(right_sym))) or right_sym in left_ancestors or (left_cls.module_name != right_cls.module_name and (not left_domain_ancestors & right_ancestors)):
                    continue
                method_adj[left_sym].add(right_sym)
                method_adj[right_sym].add(left_sym)
    reachable: set[str] = set()
    queried: set[str] = set()
    frontier: set[str] = set(target_symbols)
    while frontier:
        if not (batch := frozenset(frontier - queried)):
            break
        queried.update(batch)
        next_frontier: set[str] = set()
        for candidate in verdicts.candidates_touching(batch):
            left = candidate.owner.symbol
            if (rights := candidate.restating_symbols) and (left in batch or any((r in batch for r in rights))):
                reachable.add(left)
                reachable.update(rights)
                next_frontier.add(left)
                next_frontier.update(rights)
        for sym in batch:
            if (neighbors := method_adj.get(sym)):
                reachable.add(sym)
                reachable.update(neighbors)
                next_frontier.update(neighbors)
        frontier = next_frontier - queried
    return (frozenset(pass1_seed), frozenset(reachable) if len(reachable) >= 3 else frozenset())

def product_factorization_candidates(verdicts: ClassOverlapVerdicts, *, reportable_candidates: Sequence[ClassOverlapCandidate] | None=None, seed_symbols: frozenset[str] | None=None, pass2_symbols: frozenset[str] | None=None) -> tuple[ProductFactorizationCandidate, ...]:
    classes_by_symbol = verdicts.bodies.classes_by_symbol
    edges = verdicts.subpackage_edges
    framework_roots = _framework_root_ancestors(verdicts)
    results: list[ProductFactorizationCandidate] = []
    descendants_by_ancestor: dict[str, set[str]] = defaultdict(set)
    framework_by_subpkg: dict[tuple[str, str], set[str]] = defaultdict(set)
    classes_by_module: dict[str, set[str]] = defaultdict(set)
    for symbol, indexed in classes_by_symbol.items():
        classes_by_module[indexed.module_name].add(symbol)
        subpkg = top_subpackage(indexed.module_name)
        for ancestor in verdicts.class_index.ancestor_symbols(symbol):
            if ancestor not in framework_roots:
                descendants_by_ancestor[ancestor].add(symbol)
            else:
                framework_by_subpkg[ancestor, subpkg].add(symbol)
    seen_family_sets: set[frozenset[str]] = set()
    for ancestor, raw_descendants in sorted(descendants_by_ancestor.items(), key=lambda item: (len(item[1]), item[0])):
        del ancestor
        if len(raw_descendants) < 3:
            continue
        family_set = frozenset(raw_descendants)
        if seed_symbols is not None and (not family_set & seed_symbols) or family_set in seen_family_sets:
            continue
        seen_family_sets.add(family_set)
        _append_candidate_for_component(verdicts, tuple(sorted(family_set)), allow_single_method=True, framework_roots=framework_roots, out=results)
    for fw_key, raw_descendants in sorted(framework_by_subpkg.items(), key=lambda item: (len(item[1]), item[0])):
        del fw_key
        if len(raw_descendants) < 3:
            continue
        family_set = frozenset(raw_descendants)
        if seed_symbols is not None and (not family_set & seed_symbols) or family_set in seen_family_sets:
            continue
        seen_family_sets.add(family_set)
        _append_candidate_for_component(verdicts, tuple(sorted(family_set)), allow_single_method=True, framework_roots=framework_roots, out=results)
    for grid in find_cartesian_family_grids(verdicts.class_index):
        grid_set = frozenset((sym for sym in grid.leaf_symbols if sym in classes_by_symbol))
        if len(grid_set) < 3 or grid_set in seen_family_sets or (seed_symbols is not None and (not grid_set & seed_symbols)):
            continue
        seen_family_sets.add(grid_set)
        _append_candidate_for_component(verdicts, tuple(sorted(grid_set)), allow_single_method=True, framework_roots=framework_roots, out=results)
    for mod_name, raw_mod_syms in sorted(classes_by_module.items()):
        del mod_name
        if len(raw_mod_syms) < 3:
            continue
        mod_set = frozenset(raw_mod_syms)
        if seed_symbols is not None and (not mod_set & seed_symbols) or mod_set in seen_family_sets:
            continue
        seen_family_sets.add(mod_set)
        _append_candidate_for_component(verdicts, tuple(sorted(mod_set)), allow_single_method=True, framework_roots=framework_roots, out=results)
    if pass2_symbols is not None and (not pass2_symbols):
        return _deduplicate_subsumed(results)
    covered_by_family: frozenset[str] = frozenset((sym for cand in results for sym in cand.class_symbols))
    adjacency: dict[str, set[str]] = defaultdict(set)
    for candidate in verdicts.reportable_candidates if reportable_candidates is None else reportable_candidates:
        left_sym = candidate.overlap.first.symbol
        right_sym = candidate.overlap.second.symbol
        if left_sym in covered_by_family or right_sym in covered_by_family or (pass2_symbols is not None and (left_sym not in pass2_symbols or right_sym not in pass2_symbols)):
            continue
        if any((receipt.kind is OverlapReceiptKind.UNRELATED_PACKAGES for receipt in candidate.refusals)) and (not any((shared.kind.is_concrete_method for shared in candidate.overlap.shared))):
            continue
        adjacency[left_sym].add(right_sym)
        adjacency[right_sym].add(left_sym)
    method_identities = _non_dunder_method_identities(verdicts)
    for identity, raw_holders in verdicts.bodies.holders.items():
        if identity not in method_identities or len(raw_holders) < 2 or len(raw_holders) > _MAX_METHOD_HOLDERS:
            continue
        unique_holders = tuple((sym for sym in dict.fromkeys(raw_holders) if sym not in covered_by_family and (pass2_symbols is None or sym in pass2_symbols)))
        for i, left_sym in enumerate(unique_holders):
            if (left_cls := classes_by_symbol.get(left_sym)) is None:
                continue
            left_ancestors = frozenset(verdicts.class_index.ancestor_symbols(left_sym))
            left_domain_ancestors = left_ancestors - framework_roots
            for right_sym in unique_holders[i + 1:]:
                if (right_cls := classes_by_symbol.get(right_sym)) is None or left_sym in (right_ancestors := frozenset(verdicts.class_index.ancestor_symbols(right_sym))) or right_sym in left_ancestors or (left_cls.module_name != right_cls.module_name and (not left_domain_ancestors & right_ancestors)) or (not _packages_connected(left_cls, right_cls, edges)) or verdicts.python_forbids_pair(left_cls, right_cls):
                    continue
                adjacency[left_sym].add(right_sym)
                adjacency[right_sym].add(left_sym)
    for component_symbols in _connected_components(adjacency):
        if seed_symbols is not None and (not frozenset(component_symbols) & seed_symbols):
            continue
        comp_modules = {classes_by_symbol[sym].module_name for sym in component_symbols if sym in classes_by_symbol}
        comp_shared_bases = _shared_domain_ancestors(verdicts, component_symbols, framework_roots)
        _append_candidate_for_component(verdicts, component_symbols, allow_single_method=len(comp_modules) == 1 or bool(comp_shared_bases), framework_roots=framework_roots, out=results)
    return _deduplicate_subsumed(results)
__all__ = ('CrossingGapCertificate', 'ProductCapabilityBundle', 'ProductFactorizationCandidate', 'ProductFactorizationMetrics', 'certify_crossing_gap', 'focused_product_factorization_seed_symbols', 'product_factorization_candidates')
