from __future__ import annotations
import ast
from dataclasses import dataclass
from collections import defaultdict
from collections.abc import Mapping, Sequence
import re
from nominal_refactor_advisor.class_index import ClassDeclaration, CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.class_overlap import ClassUseIndex
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts, InconsistentDeclaredC3
_CAMEL_TOKEN_RE = re.compile('[A-Z]+(?=[A-Z][a-z]|\\d|\\b)|[A-Z]?[a-z]+|\\d+')
_MIN_TOWER_LAYERS = 2
_MIN_MODIFIER_CHARS = 3

def split_camel_tokens(name: str) -> tuple[str, ...]: return () if not (stripped := name.lstrip('_')) else tuple((_item for part in stripped.split('_') if part for _item in _CAMEL_TOKEN_RE.findall(part)))

def _norm_tokens(tokens: Sequence[str]) -> tuple[str, ...]: return tuple((tok.lower() for tok in tokens))
@dataclass(frozen=True)
class CompoundNameDecomposition:
    symbol: str
    simple_name: str
    tokens: tuple[str, ...]
    matched_provider_symbols: tuple[str, ...]
    latent_tokens: tuple[str, ...]
@dataclass(frozen=True)
class WrapperTowerCandidate:
    base: CompactIndexedClass
    layers: tuple[CompactIndexedClass, ...]
    matched_providers: tuple[CompactIndexedClass, ...]
    added_token_spans: tuple[tuple[str, ...], ...]
    lexical_prior: float
    structural_score: float
    combined_score: float
    estimated_loc_saved: int
    flat_base_symbols: tuple[str, ...]
    @property
    def leaf(self): return self.layers[-1]
    @property
    def intermediate_wrappers(self): return self.layers[:-1]

class CompoundNameIndex:
    def __init__(self, class_index: CompactClassFamilyIndex, tokens_by_symbol: Mapping[str, tuple[str, ...]], symbols_by_token_tuple: Mapping[tuple[str, ...], tuple[str, ...]]) -> None:
        self._class_index = class_index
        self._tokens_by_symbol = tokens_by_symbol
        self._symbols_by_token_tuple = symbols_by_token_tuple
    @classmethod
    def from_class_index(cls, class_index: CompactClassFamilyIndex) -> CompoundNameIndex:
        tokens_by_symbol: dict[str, tuple[str, ...]] = {}
        by_norm: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for symbol in sorted(class_index.known_symbols):
            if (record := class_index.class_for(symbol)) is None or not (tokens := split_camel_tokens(record.simple_name)): continue
            tokens_by_symbol[symbol] = tokens
            by_norm[_norm_tokens(tokens)].append(symbol)
        return cls(class_index=class_index, tokens_by_symbol=tokens_by_symbol, symbols_by_token_tuple={k: tuple(v) for k, v in by_norm.items()})
    def tokens_for(self, symbol: str) -> tuple[str, ...]: return self._tokens_by_symbol.get(symbol, ())
    def resolve_provider(self, token_span: tuple[str, ...], *, preferred_module: str, excluded_symbols: frozenset[str]) -> CompactIndexedClass | None:
        if not (candidates := [sym for sym in self._symbols_by_token_tuple.get(_norm_tokens(token_span), ()) if sym not in excluded_symbols]): return None
        if len(candidates) == 1: return self._class_index.class_for(candidates[0])
        same_module = [sym for sym in candidates if (rec := self._class_index.class_for(sym)) is not None and rec.module_name == preferred_module]
        return self._class_index.class_for(same_module[0]) if len(same_module) == 1 else None
    def cartesian_modifier_axes(self) -> dict[str, tuple[str, ...]]:
        stems_by_modifier: dict[str, set[str]] = defaultdict(set)
        symbols_by_modifier: dict[str, list[str]] = defaultdict(list)
        for symbol, tokens in self._tokens_by_symbol.items():
            if len(tokens) < 2: continue
            if len((pre := tokens[0])) >= _MIN_MODIFIER_CHARS:
                pre_key = pre.lower()
                stems_by_modifier[pre_key].add(''.join(tokens[1:]).lower())
                symbols_by_modifier[pre_key].append(symbol)
            if len((suf := tokens[-1])) >= _MIN_MODIFIER_CHARS:
                suf_key = f'*{suf.lower()}'
                stems_by_modifier[suf_key].add(''.join(tokens[:-1]).lower())
                symbols_by_modifier[suf_key].append(symbol)
        return {mod: tuple(sorted(symbols_by_modifier[mod])) for mod, stems in stems_by_modifier.items() if len(stems) >= 2}

def _monotonic_added_span(parent_tokens: tuple[str, ...], child_tokens: tuple[str, ...]) -> tuple[str, ...] | None:
    if (p_len := len(parent_tokens)) == 0 or (c_len := len(child_tokens)) <= p_len: return None
    p_norm = _norm_tokens(parent_tokens)
    return child_tokens[:c_len - p_len] if (c_norm := _norm_tokens(child_tokens))[-p_len:] == p_norm else child_tokens[p_len:] if c_norm[:p_len] == p_norm else None

def _non_dunder_methods(record: CompactIndexedClass) -> frozenset[str]: return frozenset((name for name in record.method_names if not (name.startswith('__') and name.endswith('__'))))

def _layer_references_provider(layer: CompactIndexedClass, provider: CompactIndexedClass, added_span: tuple[str, ...], forwarding_targets: frozenset[str]=frozenset()) -> tuple[bool, float]:
    prov_simple = provider.simple_name
    prov_lower = prov_simple.lower()
    span_lower = ''.join(added_span).lower()
    if not (holds_provider := any((ann_type.rsplit('.', 1)[-1].split('[', 1)[0].strip() == prov_simple or attr_name.lstrip('_').lower() in (prov_lower, span_lower) for attr_name, ann_type in layer.init_attribute_annotations))):
        for attr_name, callees in layer.init_attribute_calls:
            if any((c.rsplit('.', 1)[-1] == prov_simple for c in callees)) or attr_name.lstrip('_').lower() in (prov_lower, span_lower):
                holds_provider = True
                break
    if not holds_provider and (prov_simple in forwarding_targets or provider.symbol in forwarding_targets): holds_provider = True
    layer_methods = _non_dunder_methods(layer)
    overlap_methods = layer_methods & _non_dunder_methods(provider)
    has_method_overlap = bool(overlap_methods)
    if not holds_provider and (not has_method_overlap): return (False, 0.0)
    score = 0.0
    if holds_provider: score += 0.65
    if has_method_overlap: score += 0.35 * (len(overlap_methods) / max(len(layer_methods), 1))
    return (True, min(score, 1.0))

def _providers_are_orthogonal(providers: Sequence[CompactIndexedClass]) -> bool:
    seen: set[str] = set()
    for provider in providers:
        if seen & (methods := _non_dunder_methods(provider)): return False
        seen.update(methods)
    return True

def _estimated_class_loc(record: CompactIndexedClass) -> int: return end_line - record.line + 1 if (end_line := (record.end_line or 0)) >= record.line else max(len(record.method_names) * 3 + 2, 3)

def find_wrapper_tower_candidates(class_index: CompactClassFamilyIndex, *, class_uses: ClassUseIndex, declared_c3: ClassOverlapVerdicts, min_layers: int=_MIN_TOWER_LAYERS) -> tuple[WrapperTowerCandidate, ...]:
    name_index = CompoundNameIndex.from_class_index(class_index)
    children_map = class_index.children_by_symbol
    forwarding_map: dict[str, frozenset[str]] = {}
    candidates: list[WrapperTowerCandidate] = []
    seen_leaves: set[str] = set()
    for leaf_sym in sorted(class_index.known_symbols):
        if leaf_sym in seen_leaves or (leaf := class_index.class_for(leaf_sym)) is None or leaf.direct_base_count != 1 or (len(leaf.resolved_base_symbols) != 1) or any(((ch := class_index.class_for(cs)) is not None and ch.direct_base_count == 1 and (_monotonic_added_span(name_index.tokens_for(leaf_sym), name_index.tokens_for(cs)) is not None) for cs in children_map.get(leaf_sym, ()))):
            continue
        chain_rev: list[tuple[CompactIndexedClass, tuple[str, ...]]] = []
        curr = leaf
        visited = {leaf_sym}
        base_class: CompactIndexedClass | None = None
        while curr.direct_base_count == 1 and len(curr.resolved_base_symbols) == 1:
            if (parent_sym := curr.resolved_base_symbols[0]) in visited or (parent := class_index.class_for(parent_sym)) is None or (added := _monotonic_added_span(name_index.tokens_for(parent_sym), name_index.tokens_for(curr.symbol))) is None:
                break
            chain_rev.append((curr, added))
            visited.add(parent_sym)
            base_class = parent
            curr = parent
        if base_class is None or len(chain_rev) < min_layers: continue
        chain_rev.reverse()
        layers = tuple((item[0] for item in chain_rev))
        added_spans = tuple((item[1] for item in chain_rev))
        tower_symbols = frozenset((base_class.symbol, *(layer.symbol for layer in layers)))
        providers: list[CompactIndexedClass] = []
        provider_syms: set[str] = set()
        resolved_all = True
        for layer, span in zip(layers, added_spans):
            if (provider := name_index.resolve_provider(span, preferred_module=layer.module_name, excluded_symbols=tower_symbols | provider_syms)) is None:
                resolved_all = False
                break
            providers.append(provider)
            provider_syms.add(provider.symbol)
        if not resolved_all: continue
        layer_scores: list[float] = []
        evidence_ok = True
        for layer, provider, span in zip(layers, providers, added_spans):
            matched, score = _layer_references_provider(layer, provider, span, forwarding_map.get(layer.symbol, frozenset()))
            if not matched:
                evidence_ok = False
                break
            layer_scores.append(score)
        if not evidence_ok: continue
        intermediate_ok = True
        for idx, inter in enumerate(layers[:-1]):
            next_sym = layers[idx + 1].symbol
            if any((cs != next_sym for cs in children_map.get(inter.symbol, ()))):
                intermediate_ok = False
                break
            if any((use.role.distinguishes_identity or use.role.binds_fields for use in class_uses.uses_of(inter) if not use.consumer in tower_symbols)):
                intermediate_ok = False
                break
        if not intermediate_ok or not _providers_are_orthogonal(providers): continue
        flat_bases = (base_class.symbol, *(p.symbol for p in providers))
        try: declared_c3.linearized_with(leaf.symbol, {leaf.symbol: flat_bases})
        except InconsistentDeclaredC3: continue
        lexical_prior = min(0.5 + 0.15 * len(layers), 1.0)
        structural_score = sum(layer_scores) / len(layer_scores)
        estimated_loc = sum((_estimated_class_loc(inter) for inter in layers[:-1]))
        seen_leaves.add(leaf.symbol)
        candidates.append(WrapperTowerCandidate(base=base_class, layers=layers, matched_providers=tuple(providers), added_token_spans=added_spans, lexical_prior=round(lexical_prior, 4), structural_score=round(structural_score, 4), combined_score=round(0.4 * lexical_prior + 0.6 * structural_score, 4), estimated_loc_saved=estimated_loc, flat_base_symbols=flat_bases))
    candidates.sort(key=lambda c: (-c.combined_score, -c.estimated_loc_saved, c.leaf.symbol))
    return tuple(candidates)

@dataclass(frozen=True)
class CartesianFamilyGridSeed:
    """Discovered orthogonal-axis Cartesian grid under one shared family base."""

    base_symbol: str
    mode: str  # 'mi_axes' | 'lexical_grid'
    leaf_symbols: tuple[str, ...]
    axis_a_labels: tuple[str, ...]
    axis_b_labels: tuple[str, ...]
    fill_ratio: float


def find_cartesian_seed_clusters(class_index: CompactClassFamilyIndex, *, max_cluster_size: int=10) -> tuple[frozenset[str], ...]:
    axes = CompoundNameIndex.from_class_index(class_index).cartesian_modifier_axes()
    clusters: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for _modifier, symbols in sorted(axes.items()):
        if not (len(symbols) < 3 or len(symbols) > max_cluster_size) and (cluster := frozenset(symbols)) not in seen:
            seen.add(cluster)
            clusters.append(cluster)
    return tuple(clusters)





def _discover_grids_from_graph(
    all_symbols: Sequence[str],
    children_map: Mapping[str, Sequence[str]],
    get_info: Mapping[str, tuple[str, str, tuple[str, ...], bool]],
    *,
    min_leaves: int = 3,
    min_fill: float = 0.25,
) -> tuple[CartesianFamilyGridSeed, ...]:
    """Core Cartesian grid finder shared by `CompactClassFamilyIndex`, `ClassFamilyIndex`, and `RepositoryQueryIndex`.

    `get_info[sym] = (qualname, simple_name, resolved_base_symbols, has_no_methods)`.
    """
    seeds: list[CartesianFamilyGridSeed] = []
    seen_bases: set[str] = set()
    for base_sym in sorted(all_symbols):
        if base_sym not in get_info:
            continue
        binfo = get_info[base_sym]
        if '.' in binfo[0]:
            continue
        direct_leaves: list[tuple[str, str]] = []
        leaf_extras_by_sym: dict[str, tuple[str, ...]] = {}
        queue: list[tuple[str, tuple[str, ...]]] = [(base_sym, ())]
        seen_walk: set[str] = {base_sym}
        while queue:
            cur_sym, acc_extras = queue.pop(0)
            for cs in children_map.get(cur_sym, ()):
                if cs in seen_walk:
                    continue
                if cs not in get_info:
                    continue
                cinfo = get_info[cs]
                if '.' in cinfo[0]:
                    continue
                own_extras = tuple(
                    b for b in cinfo[2]
                    if b != cur_sym and b != base_sym and b in get_info
                )
                merged_extras = tuple(dict.fromkeys((*acc_extras, *own_extras)))
                if not children_map.get(cs):
                    seen_walk.add(cs)
                    direct_leaves.append((cs, cinfo[1]))
                    leaf_extras_by_sym[cs] = merged_extras
                elif cinfo[3]:
                    seen_walk.add(cs)
                    queue.append((cs, merged_extras))
        if len(direct_leaves) < min_leaves:
            continue
        mi_leaves: list[str] = []
        extra_sets: dict[str, set[str]] = defaultdict(set)
        for lsym, _lname in direct_leaves:
            extras = leaf_extras_by_sym.get(lsym, ())
            if extras:
                mi_leaves.append(lsym)
                for eb in extras:
                    extra_sets[eb].add(lsym)
        if len(mi_leaves) >= min_leaves and extra_sets:
            axis_labels = tuple(sorted(eb.rsplit('.', 1)[-1] for eb in extra_sets))
            seeds.append(CartesianFamilyGridSeed(
                base_symbol=base_sym,
                mode='mi_axes',
                leaf_symbols=tuple(sorted(mi_leaves)),
                axis_a_labels=axis_labels,
                axis_b_labels=(),
                fill_ratio=round(len(mi_leaves) / max(len(direct_leaves), 1), 4),
            ))
            seen_bases.add(base_sym)
            continue
        if len(direct_leaves) < 4:
            continue
        toks = [(lsym, split_camel_tokens(lname)) for lsym, lname in direct_leaves]
        while all(len(t) > 1 for _, t in toks) and len({t[-1] for _, t in toks}) == 1:
            toks = [(lsym, t[:-1]) for lsym, t in toks]
        while all(len(t) > 1 for _, t in toks) and len({t[0] for _, t in toks}) == 1:
            toks = [(lsym, t[1:]) for lsym, t in toks]
        left_to_rights: dict[str, set[str]] = defaultdict(set)
        right_to_lefts: dict[str, set[str]] = defaultdict(set)
        pair_syms: dict[tuple[str, str], list[str]] = defaultdict(list)
        for lsym, t in toks:
            for split_i in range(1, len(t)):
                left = ''.join(t[:split_i])
                right = ''.join(t[split_i:])
                left_to_rights[left].add(right)
                right_to_lefts[right].add(left)
                pair_syms[(left, right)].append(lsym)
        if all(len(t) >= 3 for _, t in toks) and len({t[-2].lower() for _, t in toks}) == 1:
            for lsym, t in toks:
                left = ''.join(t[:-2])
                right = t[-1]
                left_to_rights[left].add(right)
                right_to_lefts[right].add(left)
                pair_syms[(left, right)].append(lsym)
        lefts = {l for l, rs in left_to_rights.items() if len(rs) >= 2}
        rights = {r for r, ls in right_to_lefts.items() if len(ls & lefts) >= 2}
        lefts = {l for l in lefts if len(left_to_rights[l] & rights) >= 2}
        if len(lefts) >= 2 and len(rights) >= 2:
            matched = sorted({sym for l in lefts for r in rights for sym in pair_syms.get((l, r), ())})
            if len(matched) >= 4:
                fill = len(matched) / (len(lefts) * len(rights))
                if fill >= min_fill:
                    seeds.append(CartesianFamilyGridSeed(
                        base_symbol=base_sym,
                        mode='lexical_grid',
                        leaf_symbols=tuple(matched),
                        axis_a_labels=tuple(sorted(lefts)),
                        axis_b_labels=tuple(sorted(rights)),
                        fill_ratio=round(fill, 4),
                    ))
                    seen_bases.add(base_sym)
    seeds.sort(key=lambda s: (-len(s.leaf_symbols), -s.fill_ratio, s.base_symbol))
    return tuple(seeds)


def find_cartesian_family_grids(
    class_index: CompactClassFamilyIndex,
    *,
    min_leaves: int = 3,
) -> tuple[CartesianFamilyGridSeed, ...]:
    """Discover shared-base families exhibiting either MI orthogonal-axis composition or lexical M x N Cartesian naming."""
    info: dict[str, tuple[str, str, tuple[str, ...], bool]] = {
        sym: (ch.qualname, ch.simple_name, ch.resolved_base_symbols, ch.has_no_methods)
        for sym, ch in class_index.classes_by_symbol.items()
    }
    return _discover_grids_from_graph(tuple(info), class_index.children_by_symbol, info, min_leaves=min_leaves)


def find_cartesian_query_grids(
    get_info: Mapping[str, tuple[str, str, tuple[str, ...], bool]],
    children_map: Mapping[str, Sequence[str]],
    *,
    min_leaves: int = 3,
) -> tuple[CartesianFamilyGridSeed, ...]:
    """Discover Cartesian grids directly over query-index class metadata."""
    return _discover_grids_from_graph(tuple(get_info), children_map, get_info, min_leaves=min_leaves)


def find_lexical_seed_clusters_from_names(
    names_by_symbol: Mapping[str, str],
    *,
    max_cluster_size: int = 64,
) -> tuple[frozenset[str], ...]:
    """Discover lexical prefix/suffix M x N Cartesian clusters directly from `(symbol -> simple_name)` maps."""
    prefix_groups: dict[str, list[str]] = defaultdict(list)
    suffix_groups: dict[str, list[str]] = defaultdict(list)
    for sym, sname in names_by_symbol.items():
        toks = _norm_tokens(split_camel_tokens(sname))
        if len(toks) < 2:
            continue
        if len(toks[0]) >= _MIN_MODIFIER_CHARS:
            prefix_groups[toks[0]].append(sym)
        if len(toks[-1]) >= _MIN_MODIFIER_CHARS:
            suffix_groups[toks[-1]].append(sym)
    out: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for groups in (prefix_groups, suffix_groups):
        for syms in groups.values():
            if 3 <= len(syms) <= max_cluster_size:
                fs = frozenset(syms)
                if fs not in seen:
                    seen.add(fs)
                    out.append(fs)
    out.sort(key=lambda fs: (-len(fs), sorted(fs)[0]))
    return tuple(out)


__all__ = (
    'CartesianFamilyGridSeed',
    'CompoundNameDecomposition',
    'CompoundNameIndex',
    'WrapperTowerCandidate',
    'find_cartesian_family_grids',
    'find_cartesian_query_grids',
    'find_cartesian_seed_clusters',
    'find_lexical_seed_clusters_from_names',
    'find_wrapper_tower_candidates',
    'split_camel_tokens',
)
