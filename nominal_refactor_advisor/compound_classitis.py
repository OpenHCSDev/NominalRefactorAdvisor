"""Compound-name probabilistic funnel and structural proof gate for Figure 10 classitis.

Implements a three-stage funnel that eliminates stacked single-inheritance forwarding
wrapper towers (Paper 1 Figure 10(a) -> Figure 10(b), Theorem 4.6 & Proposition 4.2)
and seeds Cartesian capability clusters for exact `d_down` product factorization:

1. Lexical prior (`CompoundNameIndex`): acronym-safe CamelCase decomposition, maximal
   known-class span matching, monotonic single-inheritance name-stacking detection, and
   bipartite `(modifier_token, base_stem)` incidence tracking.
2. Structural scoring: combines lexical prior with `CompactClassFamilyIndex` held/called
   provider evidence, forwarding overlap, intermediate wrapper thinness, and `-LOC` /
   outside-pair payoff.
3. Exact proof gate (zero-FP): verifies via `ClassUseIndex` that intermediate wrappers
   have no external constructions or identity-distinguishing uses (`isinstance`, `match`,
   type-key) and via `DeclaredC3.linearized_with` that the flattened multiple-inheritance
   base tuple `(Base, Provider_1, ..., Provider_k)` is C3-sound and orthogonal.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re

from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.class_overlap import ClassUse, ClassUseIndex
from nominal_refactor_advisor.declared_c3 import DeclaredC3, InconsistentDeclaredC3

_CAMEL_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")
_MIN_TOWER_LAYERS = 2
_MIN_MODIFIER_CHARS = 3


def split_camel_tokens(name: str) -> tuple[str, ...]:
    """Split a CamelCase / snake_case class name into acronym-safe lexical tokens."""
    stripped = name.lstrip("_")
    if not stripped:
        return ()
    tokens: list[str] = []
    for part in stripped.split("_"):
        if not part:
            continue
        tokens.extend(_CAMEL_TOKEN_RE.findall(part))
    return tuple(tokens)


def _norm_tokens(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(tok.lower() for tok in tokens)


@dataclass(frozen=True)
class CompoundNameDecomposition:
    """Lexical decomposition of one class name into known-class spans and latent tokens."""

    symbol: str
    simple_name: str
    tokens: tuple[str, ...]
    matched_provider_symbols: tuple[str, ...]
    latent_tokens: tuple[str, ...]


@dataclass(frozen=True)
class WrapperTowerCandidate:
    """Verified single-inheritance compound-named wrapper tower collapsible to flat MI."""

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
    def leaf(self) -> CompactIndexedClass:
        return self.layers[-1]

    @property
    def intermediate_wrappers(self) -> tuple[CompactIndexedClass, ...]:
        return self.layers[:-1]


class CompoundNameIndex:
    """Repository-wide CamelCase token index and constituent incidence graph."""

    def __init__(
        self,
        class_index: CompactClassFamilyIndex,
        tokens_by_symbol: Mapping[str, tuple[str, ...]],
        symbols_by_token_tuple: Mapping[tuple[str, ...], tuple[str, ...]],
    ) -> None:
        self._class_index = class_index
        self._tokens_by_symbol = tokens_by_symbol
        self._symbols_by_token_tuple = symbols_by_token_tuple

    @classmethod
    def from_class_index(cls, class_index: CompactClassFamilyIndex) -> CompoundNameIndex:
        tokens_by_symbol: dict[str, tuple[str, ...]] = {}
        by_norm: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for symbol in sorted(class_index.known_symbols):
            record = class_index.class_for(symbol)
            if record is None:
                continue
            tokens = split_camel_tokens(record.simple_name)
            if not tokens:
                continue
            tokens_by_symbol[symbol] = tokens
            by_norm[_norm_tokens(tokens)].append(symbol)
        return cls(
            class_index=class_index,
            tokens_by_symbol=tokens_by_symbol,
            symbols_by_token_tuple={k: tuple(v) for k, v in by_norm.items()},
        )

    def tokens_for(self, symbol: str) -> tuple[str, ...]:
        return self._tokens_by_symbol.get(symbol, ())

    def resolve_provider(
        self,
        token_span: tuple[str, ...],
        *,
        preferred_module: str,
        excluded_symbols: frozenset[str],
    ) -> CompactIndexedClass | None:
        """Resolve a constituent token span to a scanned provider class, preferring local scope."""
        norm = _norm_tokens(token_span)
        candidates = [
            sym
            for sym in self._symbols_by_token_tuple.get(norm, ())
            if sym not in excluded_symbols
        ]
        if not candidates:
            return None
        if len(candidates) == 1:
            return self._class_index.class_for(candidates[0])
        same_module = [
            sym
            for sym in candidates
            if (rec := self._class_index.class_for(sym)) is not None
            and rec.module_name == preferred_module
        ]
        if len(same_module) == 1:
            return self._class_index.class_for(same_module[0])
        return None

    def decompose(self, symbol: str) -> CompoundNameDecomposition | None:
        """Decompose a class name into maximal contiguous known-class spans + latent tokens."""
        record = self._class_index.class_for(symbol)
        tokens = self._tokens_by_symbol.get(symbol)
        if record is None or not tokens:
            return None
        matched: list[str] = []
        latent: list[str] = []
        excluded = frozenset((symbol,))
        idx = 0
        n = len(tokens)
        while idx < n:
            found_span = 0
            found_provider: CompactIndexedClass | None = None
            max_span = min(n - idx, n - 1) if idx == 0 else (n - idx)
            for span_len in range(max_span, 0, -1):
                prov = self.resolve_provider(
                    tokens[idx : idx + span_len],
                    preferred_module=record.module_name,
                    excluded_symbols=excluded,
                )
                if prov is not None:
                    found_span = span_len
                    found_provider = prov
                    break
            if found_provider is not None and found_span > 0:
                matched.append(found_provider.symbol)
                idx += found_span
            else:
                latent.append(tokens[idx])
                idx += 1
        return CompoundNameDecomposition(
            symbol=symbol,
            simple_name=record.simple_name,
            tokens=tokens,
            matched_provider_symbols=tuple(matched),
            latent_tokens=tuple(latent),
        )

    def cartesian_modifier_axes(self) -> dict[str, tuple[str, ...]]:
        """Map recurring prefix modifier tokens to symbols sharing them across >=2 base stems."""
        stems_by_modifier: dict[str, set[str]] = defaultdict(set)
        symbols_by_modifier: dict[str, list[str]] = defaultdict(list)
        for symbol, tokens in self._tokens_by_symbol.items():
            if len(tokens) < 2:
                continue
            modifier = tokens[0]
            if len(modifier) < _MIN_MODIFIER_CHARS:
                continue
            stem = "".join(tokens[1:]).lower()
            stems_by_modifier[modifier.lower()].add(stem)
            symbols_by_modifier[modifier.lower()].append(symbol)
        return {
            mod: tuple(sorted(symbols_by_modifier[mod]))
            for mod, stems in stems_by_modifier.items()
            if len(stems) >= 2
        }


def _monotonic_added_span(
    parent_tokens: tuple[str, ...],
    child_tokens: tuple[str, ...],
) -> tuple[str, ...] | None:
    """Return the token span prepended or appended by child onto parent, or None."""
    p_len = len(parent_tokens)
    c_len = len(child_tokens)
    if p_len == 0 or c_len <= p_len:
        return None
    p_norm = _norm_tokens(parent_tokens)
    c_norm = _norm_tokens(child_tokens)
    if c_norm[-p_len:] == p_norm:
        return child_tokens[: c_len - p_len]
    if c_norm[:p_len] == p_norm:
        return child_tokens[p_len:]
    return None


def _non_dunder_methods(record: CompactIndexedClass) -> frozenset[str]:
    return frozenset(
        name
        for name in record.method_names
        if not (name.startswith("__") and name.endswith("__"))
    )


def _layer_references_provider(
    layer: CompactIndexedClass,
    provider: CompactIndexedClass,
    added_span: tuple[str, ...],
    forwarding_targets: frozenset[str] = frozenset(),
) -> tuple[bool, float]:
    """Check whether `layer` holds/constructs/forwards to `provider` and return a signal in [0, 1]."""
    prov_simple = provider.simple_name
    prov_lower = prov_simple.lower()
    span_lower = "".join(added_span).lower()

    holds_provider = False
    for attr_name, ann_type in layer.init_attribute_annotations:
        ann_tail = ann_type.rsplit(".", 1)[-1].split("[", 1)[0].strip()
        if ann_tail == prov_simple or attr_name.lstrip("_").lower() in (prov_lower, span_lower):
            holds_provider = True
            break
    if not holds_provider:
        for attr_name, callees in layer.init_attribute_calls:
            if any(c.rsplit(".", 1)[-1] == prov_simple for c in callees) or (
                attr_name.lstrip("_").lower() in (prov_lower, span_lower)
            ):
                holds_provider = True
                break
    if not holds_provider and (prov_simple in forwarding_targets or provider.symbol in forwarding_targets):
        holds_provider = True

    layer_methods = _non_dunder_methods(layer)
    prov_methods = _non_dunder_methods(provider)
    overlap_methods = layer_methods & prov_methods
    has_method_overlap = bool(overlap_methods)

    if not holds_provider and not has_method_overlap:
        return False, 0.0

    score = 0.0
    if holds_provider:
        score += 0.65
    if has_method_overlap:
        coverage = len(overlap_methods) / max(len(layer_methods), 1)
        score += 0.35 * coverage
    return True, min(score, 1.0)


def _use_belongs_to_class(use: ClassUse, record: CompactIndexedClass) -> bool:
    if str(use.file_path) != str(record.file_path):
        return False
    return use.consumer == record.qualname or use.consumer.startswith(f"{record.qualname}.")


def _intermediate_has_external_nominal_use(
    layer: CompactIndexedClass,
    tower_records: Sequence[CompactIndexedClass],
    class_uses: ClassUseIndex,
) -> bool:
    """Return True if an intermediate wrapper has external constructions or identity checks."""
    for use in class_uses.uses_of(layer):
        if any(_use_belongs_to_class(use, rec) for rec in tower_records):
            continue
        if use.role.distinguishes_identity or use.role.binds_fields:
            return True
    return False


def _providers_are_orthogonal(providers: Sequence[CompactIndexedClass]) -> bool:
    """Verify orthogonal providers do not collide on non-dunder public method names."""
    seen: set[str] = set()
    for provider in providers:
        methods = _non_dunder_methods(provider)
        if seen & methods:
            return False
        seen.update(methods)
    return True


def _estimated_class_loc(record: CompactIndexedClass) -> int:
    end_line = record.end_line or 0
    if end_line >= record.line:
        return end_line - record.line + 1
    return max(len(record.method_names) * 3 + 2, 3)


def _resolve_tower_parent(
    curr: CompactIndexedClass,
    name_index: CompoundNameIndex,
    class_index: CompactClassFamilyIndex,
    class_uses: ClassUseIndex,
    visited: set[str],
) -> tuple[CompactIndexedClass, tuple[str, ...]] | None:
    """Resolve the next inner tower layer via single inheritance or pure-composition delegation."""
    curr_tokens = name_index.tokens_for(curr.symbol)
    if curr.direct_base_count == 1 and len(curr.resolved_base_symbols) == 1:
        parent_sym = curr.resolved_base_symbols[0]
        if parent_sym in visited:
            return None
        parent = class_index.class_for(parent_sym)
        if parent is None:
            return None
        added = _monotonic_added_span(name_index.tokens_for(parent_sym), curr_tokens)
        if added is None:
            return None
        return parent, added
    if curr.direct_base_count != 0 or len(curr_tokens) < 2:
        return None
    best: tuple[int, CompactIndexedClass, tuple[str, ...]] | None = None
    ambiguous = False
    for cand_sym, cand_tokens in name_index._tokens_by_symbol.items():
        if cand_sym in visited or len(cand_tokens) >= len(curr_tokens):
            continue
        added = _monotonic_added_span(cand_tokens, curr_tokens)
        if added is None:
            continue
        parent = class_index.class_for(cand_sym)
        if parent is None:
            continue
        if not any(_use_belongs_to_class(use, curr) for use in class_uses.uses_of(parent)):
            continue
        if name_index.resolve_provider(
            added,
            preferred_module=curr.module_name,
            excluded_symbols=frozenset(visited | {cand_sym}),
        ) is None:
            continue
        score = len(cand_tokens)
        if best is None or score > best[0]:
            best = (score, parent, added)
            ambiguous = False
        elif score == best[0]:
            ambiguous = True
    if best is None or ambiguous:
        return None
    return best[1], best[2]


def find_wrapper_tower_candidates(
    class_index: CompactClassFamilyIndex,
    *,
    class_uses: ClassUseIndex,
    declared_c3: DeclaredC3,
    min_layers: int = _MIN_TOWER_LAYERS,
) -> tuple[WrapperTowerCandidate, ...]:
    """Discover and structurally prove Figure 10(a) compound-named wrapper towers."""
    name_index = CompoundNameIndex.from_class_index(class_index)
    children_map = class_index.children_by_symbol
    forwarding_map: dict[str, frozenset[str]] = {}

    # Walk single-inheritance leaf-anchored chains C_0 -> C_1 -> ... -> C_k.
    candidates: list[WrapperTowerCandidate] = []
    seen_leaves: set[str] = set()

    for leaf_sym in sorted(class_index.known_symbols):
        if leaf_sym in seen_leaves:
            continue
        leaf = class_index.class_for(leaf_sym)
        if leaf is None:
            continue
        is_single_base = leaf.direct_base_count == 1 and len(leaf.resolved_base_symbols) == 1
        if not is_single_base and leaf.direct_base_count != 0:
            continue
        # Only anchor at leaves of a single-inheritance wrapper chain (no monotonic child).
        leaf_children = children_map.get(leaf_sym, ())
        if any(
            (ch := class_index.class_for(cs)) is not None
            and ch.direct_base_count == 1
            and _monotonic_added_span(name_index.tokens_for(leaf_sym), name_index.tokens_for(cs)) is not None
            for cs in leaf_children
        ):
            continue

        chain_rev: list[tuple[CompactIndexedClass, tuple[str, ...]]] = []
        curr = leaf
        visited = {leaf_sym}
        base_class: CompactIndexedClass | None = None

        while True:
            step = _resolve_tower_parent(curr, name_index, class_index, class_uses, visited)
            if step is None:
                break
            parent, added = step
            chain_rev.append((curr, added))
            visited.add(parent.symbol)
            base_class = parent
            curr = parent

        if base_class is None or len(chain_rev) < min_layers:
            continue

        chain_rev.reverse()
        layers = tuple(item[0] for item in chain_rev)
        added_spans = tuple(item[1] for item in chain_rev)
        tower_symbols = frozenset((base_class.symbol, *(layer.symbol for layer in layers)))

        # Stage 1: resolve every added token span to an existing orthogonal provider class.
        providers: list[CompactIndexedClass] = []
        provider_syms: set[str] = set()
        resolved_all = True
        for layer, span in zip(layers, added_spans):
            provider = name_index.resolve_provider(
                span,
                preferred_module=layer.module_name,
                excluded_symbols=tower_symbols | provider_syms,
            )
            if provider is None:
                resolved_all = False
                break
            providers.append(provider)
            provider_syms.add(provider.symbol)
        if not resolved_all:
            continue

        # Stage 2: score structural evidence (holding/forwarding to matched providers).
        layer_scores: list[float] = []
        evidence_ok = True
        for layer, provider, span in zip(layers, providers, added_spans):
            matched, score = _layer_references_provider(
                layer,
                provider,
                span,
                forwarding_map.get(layer.symbol, frozenset()),
            )
            if not matched:
                evidence_ok = False
                break
            layer_scores.append(score)
        if not evidence_ok:
            continue

        # Stage 3 (Zero-FP gate): intermediate wrappers must have no external branches or nominal uses.
        intermediate_ok = True
        for idx, inter in enumerate(layers[:-1]):
            next_sym = layers[idx + 1].symbol
            inter_children = children_map.get(inter.symbol, ())
            if any(cs != next_sym for cs in inter_children):
                intermediate_ok = False
                break
            if _intermediate_has_external_nominal_use(inter, (base_class, *layers), class_uses):
                intermediate_ok = False
                break
        if not intermediate_ok:
            continue

        # Stage 3 (Zero-FP gate): orthogonality + static C3 linearization soundness.
        if not _providers_are_orthogonal(providers):
            continue
        flat_bases = (base_class.symbol, *(p.symbol for p in providers))
        try:
            declared_c3.linearized_with(leaf.symbol, {leaf.symbol: flat_bases})
        except InconsistentDeclaredC3:
            continue

        lexical_prior = min(0.5 + 0.15 * len(layers), 1.0)
        structural_score = sum(layer_scores) / len(layer_scores)
        combined_score = round(0.4 * lexical_prior + 0.6 * structural_score, 4)
        estimated_loc = sum(_estimated_class_loc(inter) for inter in layers[:-1])

        seen_leaves.add(leaf.symbol)
        candidates.append(
            WrapperTowerCandidate(
                base=base_class,
                layers=layers,
                matched_providers=tuple(providers),
                added_token_spans=added_spans,
                lexical_prior=round(lexical_prior, 4),
                structural_score=round(structural_score, 4),
                combined_score=combined_score,
                estimated_loc_saved=estimated_loc,
                flat_base_symbols=flat_bases,
            )
        )

    candidates.sort(key=lambda c: (-c.combined_score, -c.estimated_loc_saved, c.leaf.symbol))
    return tuple(candidates)


def find_cartesian_seed_clusters(
    class_index: CompactClassFamilyIndex,
    *,
    max_cluster_size: int = 10,
) -> tuple[frozenset[str], ...]:
    """Return compact symbol clusters sharing recurring modifier axes for `product_factorization`."""
    name_index = CompoundNameIndex.from_class_index(class_index)
    axes = name_index.cartesian_modifier_axes()
    clusters: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for _modifier, symbols in sorted(axes.items()):
        if len(symbols) < 3 or len(symbols) > max_cluster_size:
            continue
        cluster = frozenset(symbols)
        if cluster not in seen:
            seen.add(cluster)
            clusters.append(cluster)
    return tuple(clusters)


__all__ = (
    "CompoundNameDecomposition",
    "CompoundNameIndex",
    "WrapperTowerCandidate",
    "find_cartesian_seed_clusters",
    "find_wrapper_tower_candidates",
    "split_camel_tokens",
)
