"""Sibling-family duplication, unrooted parallel helpers, OOM retry loops, and tensor nbytes (Patterns 111-114).

All four detectors are 100% compact-context (`AST_RETAINING = 0`):

- Pattern 111 (`SIBLING_METHOD_DUPLICATION`): `>= 3` concrete subclasses of a shared
  repo-local base each define the same non-dunder method name that neither the base
  nor any ancestor declares (Paper1 Thm 4.6, Thm 4.7; IMPL-12). Emits per subclass
  so adding copy #N is immediately `NEW` in `--diff-base --fail-on-new`.
- Pattern 112 (`PARALLEL_UNROOTED_FAMILY`): two or more concrete MRO-1 classes
  (no repo-local ancestors or descendants) across separate modules share either
  a domain role suffix with `>= 2` overlapping non-dunder methods or a bounded-byte
  host cache state shape (`OrderedDict`/dict table + byte counter + byte cap)
  (Paper1 Thm 4.6; IMPL-12). Emits per unrooted class.
- Pattern 113 (`REPEATED_OOM_RETRY_LOOP`): `>= 2` non-test modules each hand-roll
  an `except` OOM backoff/retry handler (`OutOfMemoryError` / `DeviceAllocationFailure` /
  `is_cuda_oom` + `empty_cache` / halving / recursive split) instead of inheriting
  one shared OOM-backoff capability (IMPL-12 / IMPL-13). Emits per function.
- Pattern 114 (`MANUAL_TENSOR_NBYTES`): `<x>.numel() * <x>.element_size()` (either
  operand order) restating PyTorch's built-in `<x>.nbytes` property (IMPL-12 / BOUND-2).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    PresenceSiteModuleFamilyMixin,
    PythonSourcePathPolicy,
    ScanCache,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactCallableMemberDeclaration,
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
    CompactRepositoryPublicExposureIndex,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassIndexMultiProjectionDetector,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    CompactProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.installed_ancestry import (
    _TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES,
    InstalledAncestry,
    installed_external_ancestry,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.role_suffixes import (
    EXTERNAL_NON_FAMILY_BASES,
    GENERIC_CONSTRUCTOR_METHOD_NAMES,
    VISITOR_BASE_NAMES,
    is_non_dunder_method,
    trailing_role_suffix,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MIN_SIBLING_METHOD_COUNT = 3
_MIN_SHARED_UNROOTED_METHODS = 2
_MIN_OOM_RETRY_MODULES = 2
_OOM_EXCEPTION_TOKENS = (
    "OutOfMemoryError",
    "DeviceAllocationFailure",
    "MemoryError",
)
_OOM_GUARD_ATTRS = frozenset({"is_cuda_oom", "recognizes"})
_OOM_BACKOFF_CALLS = frozenset({"empty_cache"})
_BOUNDED_TABLE_ATTR_TOKENS = ("entries", "cache", "items", "store", "table", "pixels")
_BYTE_CAP_TOKENS = ("max_", "_max_", "limit", "budget")
_HALVING_RHS_BY_OP: dict[str, int | float] = {
    "floordiv": 2,
    "mult": 0.5,
    "rshift": 1,
}


def external_base_qualified_names(
    decl: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> frozenset[str]:
    """Return resolved non-trivial external base qualified names across `decl` and its repo ancestors."""

    names: set[str] = set()
    to_check: list[CompactIndexedClass] = [decl]
    for anc_sym in class_index.ancestor_symbols(decl.symbol):
        anc_cls = class_index.classes_by_symbol.get(anc_sym)
        if anc_cls is not None:
            to_check.append(anc_cls)
    for current in to_check:
        for base_ref in current.base_references:
            qualified = base_ref.qualified_name
            if not qualified or qualified in class_index.classes_by_symbol:
                continue
            simple = qualified.rsplit(".", 1)[-1]
            if simple in _TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES:
                continue
            names.add(qualified)
    return frozenset(names)


def _method_owned_by_external_ancestor(
    sub_symbols: Sequence[str],
    method_name: str,
    class_index: CompactClassFamilyIndex,
    *,
    ext_members_cache: dict[str, InstalledAncestry | None],
    unscanned: CompactRepositoryPublicExposureIndex,
) -> bool:
    """Whether an external ancestor owns `method_name`: it declares it
    (`nn.Module.forward`, `Command.run`) or dispatches to it by name
    (`ast.NodeVisitor` to `visit_Call`, Textual's `MessagePump` to `on_mount`).
    An external base whose source no lookup finds may declare anything, so it
    counts as owning the method: the detector reports only what it can read."""

    for sym in sub_symbols:
        sub_cls = class_index.classes_by_symbol[sym]
        for ext_name in external_base_qualified_names(sub_cls, class_index):
            ancestry = installed_external_ancestry(ext_name, unscanned, ext_members_cache)
            if ancestry is None:
                return True
            if method_name in ancestry.member_names or ancestry.dispatches(method_name):
                return True
    return False


def _is_non_test_concrete_class(decl: CompactIndexedClass) -> bool:
    if decl.is_abstract:
        return False
    return not PythonSourcePathPolicy.is_test_path(Path(decl.file_path))


def _is_visitor_class(
    decl: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    if decl.simple_name in VISITOR_BASE_NAMES or any(
        base.rsplit(".", 1)[-1] in VISITOR_BASE_NAMES
        for base in decl.declared_base_names
    ):
        return True
    for anc in class_index.ancestor_symbols(decl.symbol):
        anc_cls = class_index.classes_by_symbol.get(anc)
        if anc_cls is not None and (
            anc_cls.simple_name in VISITOR_BASE_NAMES
            or any(
                base.rsplit(".", 1)[-1] in VISITOR_BASE_NAMES
                for base in anc_cls.declared_base_names
            )
        ):
            return True
    return False


def _is_unrooted_concrete_class(
    decl: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    if not _is_non_test_concrete_class(decl):
        return False
    if decl.simple_name.startswith("Test") or _is_visitor_class(decl, class_index):
        return False
    if any(
        base.rsplit(".", 1)[-1] in EXTERNAL_NON_FAMILY_BASES
        for base in decl.declared_base_names
    ):
        return False
    has_repo_ancestor = any(
        anc in class_index.classes_by_symbol
        for anc in class_index.ancestor_symbols(decl.symbol)
    )
    if has_repo_ancestor or class_index.descendant_symbols(decl.symbol):
        return False
    return True


def _method_line_for_class(decl: CompactIndexedClass, method_name: str) -> int:
    for member in decl.callable_member_declarations:
        if member.name == method_name:
            return member.line
    return decl.line


@ScanCache.cached
def _repeated_sibling_methods_cache() -> dict[
    tuple[int, str, int],
    tuple[CompactClassFamilyIndex, tuple[tuple[str, int, str], ...]],
]:
    return {}


@ScanCache.cached
def _unrooted_peers_by_suffix_cache() -> dict[
    int,
    tuple[
        CompactClassFamilyIndex,
        dict[
            str,
            tuple[tuple[CompactIndexedClass, dict[str, CompactCallableMemberDeclaration]], ...],
        ],
        dict[str, tuple[str, dict[str, CompactCallableMemberDeclaration]]],
    ],
]:
    return {}


def _unrooted_peers_index(
    class_index: CompactClassFamilyIndex,
) -> tuple[
    dict[
        str,
        tuple[tuple[CompactIndexedClass, dict[str, CompactCallableMemberDeclaration]], ...],
    ],
    dict[str, tuple[str, dict[str, CompactCallableMemberDeclaration]]],
]:
    cache = _unrooted_peers_by_suffix_cache()
    key = id(class_index)
    cached = cache.get(key)
    if cached is not None and cached[0] is class_index:
        return cached[1], cached[2]
    grouped: dict[
        str,
        list[tuple[CompactIndexedClass, dict[str, CompactCallableMemberDeclaration]]],
    ] = defaultdict(list)
    by_sym: dict[str, tuple[str, dict[str, CompactCallableMemberDeclaration]]] = {}
    for sym, decl in sorted(class_index.classes_by_symbol.items()):
        suffix = trailing_role_suffix(decl.simple_name)
        if suffix is None:
            continue
        if not _is_unrooted_concrete_class(decl, class_index):
            continue
        callables = _non_dunder_callable_map(decl)
        if len(callables) < _MIN_SHARED_UNROOTED_METHODS:
            continue
        grouped[suffix].append((decl, callables))
        by_sym[sym] = (suffix, callables)
    by_suffix = {suffix: tuple(entries) for suffix, entries in grouped.items()}
    cache[key] = (class_index, by_suffix, by_sym)
    return by_suffix, by_sym


def repeated_sibling_methods_for_base(
    base_symbol: str,
    class_index: CompactClassFamilyIndex,
    *,
    min_siblings: int = 2,
) -> tuple[tuple[str, int, str], ...]:
    """Return `(method_name, sibling_count, status)` for methods defined across `>= min_siblings` concrete descendants."""

    cache = _repeated_sibling_methods_cache()
    cache_key = (id(class_index), base_symbol, min_siblings)
    cached = cache.get(cache_key)
    if cached is not None and cached[0] is class_index:
        return cached[1]
    base_cls = class_index.classes_by_symbol.get(base_symbol)
    if base_cls is None:
        return ()
    desc_syms = [
        sym
        for sym in class_index.descendant_symbols(base_symbol)
        if sym in class_index.classes_by_symbol
        and _is_non_test_concrete_class(class_index.classes_by_symbol[sym])
    ]
    if len(desc_syms) < min_siblings:
        cache[cache_key] = (class_index, ())
        return ()
    by_method: dict[str, list[str]] = defaultdict(list)
    for sym in desc_syms:
        cls_decl = class_index.classes_by_symbol[sym]
        for method_name in cls_decl.method_names:
            if is_non_dunder_method(method_name):
                by_method[method_name].append(sym)
    ancestor_abstract: set[str] = set(base_cls.abstract_method_names)
    ancestor_declared: set[str] = set(base_cls.method_names)
    for anc_sym in class_index.ancestor_symbols(base_symbol):
        anc_cls = class_index.classes_by_symbol.get(anc_sym)
        if anc_cls is None:
            continue
        ancestor_abstract.update(anc_cls.abstract_method_names)
        ancestor_declared.update(anc_cls.method_names)
    unscanned = CompactRepositoryPublicExposureIndex(())
    ext_members_cache: dict[str, InstalledAncestry | None] = {}
    rows: list[tuple[str, int, str]] = []
    for method_name, subs in by_method.items():
        if len(subs) < min_siblings:
            continue
        if method_name in ancestor_abstract:
            status = "abstract"
        elif method_name in ancestor_declared:
            status = "override"
        elif _method_owned_by_external_ancestor(
            subs,
            method_name,
            class_index,
            ext_members_cache=ext_members_cache,
            unscanned=unscanned,
        ):
            status = "external"
        else:
            status = "unhooked"
        rows.append((method_name, len(subs), status))
    result = tuple(sorted(rows, key=lambda item: (-item[1], item[0])))
    cache[cache_key] = (class_index, result)
    return result


def _non_dunder_callable_map(
    decl: CompactIndexedClass,
) -> dict[str, CompactCallableMemberDeclaration]:
    return {
        member.name: member
        for member in decl.callable_member_declarations
        if is_non_dunder_method(member.name)
    }


def find_parallel_unrooted_peers(
    target: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> tuple[tuple[CompactIndexedClass, tuple[str, ...]], ...]:
    """Find concrete unrooted peers in other modules sharing `target`'s role suffix and `>= 2` signature-compatible methods."""

    by_suffix, by_sym = _unrooted_peers_index(class_index)
    entry = by_sym.get(target.symbol)
    if entry is None:
        return ()
    suffix, target_callables = entry
    bucket = by_suffix.get(suffix, ())
    if len(bucket) < 2:
        return ()
    target_keys = target_callables.keys()
    peers: list[tuple[CompactIndexedClass, tuple[str, ...]]] = []
    for other, other_callables in bucket:
        if other.symbol == target.symbol or other.module_name == target.module_name:
            continue
        overlap = target_keys & other_callables.keys()
        if len(overlap) < _MIN_SHARED_UNROOTED_METHODS:
            continue
        shared = tuple(
            sorted(
                name
                for name in overlap
                if target_callables[name].signature_compatible_with(
                    other_callables[name]
                )
            )
        )
        if len(shared) >= _MIN_SHARED_UNROOTED_METHODS:
            peers.append((other, shared))
    return tuple(peers)


# ---------------------------------------------------------------------------
# Pattern 111: SiblingMethodDuplicationDetector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiblingMethodDuplicationCandidate:
    """One concrete subclass repeating an unhooked method across >= 3 siblings."""

    subclass: CompactIndexedClass
    base: CompactIndexedClass
    method_name: str
    method_line: int
    sibling_count: int
    peer_subclasses: tuple[CompactIndexedClass, ...]

    def summary(self) -> str:
        peers = ", ".join(f"`{peer.simple_name}`" for peer in self.peer_subclasses[:4])
        extra = (
            f" (+{len(self.peer_subclasses) - 4} more)"
            if len(self.peer_subclasses) > 4
            else ""
        )
        return (
            f"`{self.subclass.qualname}.{self.method_name}` is one of {self.sibling_count} "
            f"concrete subclasses of `{self.base.qualname}` independently defining "
            f"`{self.method_name}` (peers: {peers}{extra}) while neither "
            f"`{self.base.simple_name}` nor any ancestor declares it — lift the shared "
            f"template/contract onto `{self.base.simple_name}` instead of restating it on "
            "each leaf (Paper1 Thm 4.6, Thm 4.7; IMPL-12)."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        peer_locs = tuple(
            SourceLocation(
                peer.file_path,
                _method_line_for_class(peer, self.method_name),
                f"{peer.qualname}.{self.method_name}",
            )
            for peer in self.peer_subclasses[:3]
        )
        return (
            SourceLocation(
                self.subclass.file_path,
                self.method_line,
                f"{self.subclass.qualname}.{self.method_name}",
            ),
            SourceLocation(self.base.file_path, self.base.line, self.base.qualname),
            *peer_locs,
        )


def _method_declared_on_any_ancestor(
    sub_symbols: Sequence[str],
    method_name: str,
    class_index: CompactClassFamilyIndex,
) -> bool:
    for sym in sub_symbols:
        for anc in class_index.ancestor_symbols(sym):
            anc_cls = class_index.classes_by_symbol.get(anc)
            if anc_cls is None:
                continue
            if (
                method_name in anc_cls.method_names
                or method_name in anc_cls.abstract_method_names
            ):
                return True
    return False


def _has_more_specific_common_base(
    base_symbol: str,
    sub_symbols: Sequence[str],
    class_index: CompactClassFamilyIndex,
) -> bool:
    for other in class_index.descendant_symbols(base_symbol):
        if other == base_symbol:
            continue
        if all(
            other == sym or other in class_index.ancestor_symbols(sym)
            for sym in sub_symbols
        ):
            return True
    return False


def _collect_sibling_method_duplication_candidates(
    class_index: CompactClassFamilyIndex,
    *,
    focused_symbols: frozenset[str] | None = None,
) -> tuple[SiblingMethodDuplicationCandidate, ...]:
    classes = class_index.classes_by_symbol
    candidate_bases: list[str]
    if focused_symbols is not None:
        if not focused_symbols:
            return ()
        touching_bases: set[str] = set()
        seed_bases = set(focused_symbols)
        for sym in focused_symbols:
            for anc_sym in class_index.ancestor_symbols(sym):
                if anc_sym in classes:
                    seed_bases.add(anc_sym)
        for base_sym in seed_bases:
            if base_sym not in classes:
                continue
            raw_desc = class_index.descendant_symbols(base_sym)
            if len(raw_desc) >= _MIN_SIBLING_METHOD_COUNT:
                touching_bases.add(base_sym)
        if not touching_bases:
            return ()
        relevant_bases = set(touching_bases)
        seen_subs: set[str] = set()
        for base_sym in touching_bases:
            for sub_sym in class_index.descendant_symbols(base_sym):
                if sub_sym in seen_subs:
                    continue
                seen_subs.add(sub_sym)
                for anc_sym in class_index.ancestor_symbols(sub_sym):
                    if (
                        anc_sym not in relevant_bases
                        and anc_sym in classes
                        and len(class_index.descendant_symbols(anc_sym))
                        >= _MIN_SIBLING_METHOD_COUNT
                    ):
                        relevant_bases.add(anc_sym)
        candidate_bases = sorted(relevant_bases)
    else:
        candidate_bases = sorted(classes)

    best_group_by_sub_method: dict[
        tuple[str, str],
        tuple[int, str, CompactIndexedClass, tuple[CompactIndexedClass, ...]],
    ] = {}
    unscanned = CompactRepositoryPublicExposureIndex(())
    ext_members_cache: dict[str, InstalledAncestry | None] = {}
    concrete_cache: dict[str, bool] = {}

    def _is_concrete(sym: str) -> bool:
        cached = concrete_cache.get(sym)
        if cached is not None:
            return cached
        cls_decl = classes.get(sym)
        val = cls_decl is not None and _is_non_test_concrete_class(cls_decl)
        concrete_cache[sym] = val
        return val

    for base_sym in candidate_bases:
        raw_desc = class_index.descendant_symbols(base_sym)
        if len(raw_desc) < _MIN_SIBLING_METHOD_COUNT:
            continue
        base_cls = classes[base_sym]
        if PythonSourcePathPolicy.is_test_path(Path(base_cls.file_path)):
            continue
        if _is_visitor_class(base_cls, class_index):
            continue
        desc_syms = sorted(sym for sym in raw_desc if _is_concrete(sym))
        if len(desc_syms) < _MIN_SIBLING_METHOD_COUNT:
            continue
        by_method: dict[str, list[str]] = defaultdict(list)
        for sym in desc_syms:
            sub_cls = class_index.classes_by_symbol[sym]
            for method_name in sub_cls.method_names:
                if (
                    is_non_dunder_method(method_name)
                    and method_name not in GENERIC_CONSTRUCTOR_METHOD_NAMES
                ):
                    by_method[method_name].append(sym)
        for method_name, sub_syms in sorted(by_method.items()):
            if len(sub_syms) < _MIN_SIBLING_METHOD_COUNT:
                continue
            if (
                method_name in base_cls.method_names
                or method_name in base_cls.abstract_method_names
            ):
                continue
            if _has_more_specific_common_base(base_sym, sub_syms, class_index):
                continue
            if _method_declared_on_any_ancestor(sub_syms, method_name, class_index):
                continue
            if _method_owned_by_external_ancestor(
                sub_syms,
                method_name,
                class_index,
                ext_members_cache=ext_members_cache,
                unscanned=unscanned,
            ):
                continue
            sub_classes = tuple(class_index.classes_by_symbol[sym] for sym in sub_syms)
            specificity = (len(desc_syms), base_sym)
            for sub_cls in sub_classes:
                key = (sub_cls.symbol, method_name)
                existing = best_group_by_sub_method.get(key)
                if existing is None or specificity < (existing[0], existing[1]):
                    best_group_by_sub_method[key] = (
                        specificity[0],
                        specificity[1],
                        base_cls,
                        sub_classes,
                    )

    candidates: list[SiblingMethodDuplicationCandidate] = []
    for (sub_sym, method_name), (_desc_len, _base_sym, base_cls, all_subs) in sorted(
        best_group_by_sub_method.items()
    ):
        sub_cls = class_index.classes_by_symbol[sub_sym]
        peers = tuple(peer for peer in all_subs if peer.symbol != sub_sym)
        candidates.append(
            SiblingMethodDuplicationCandidate(
                subclass=sub_cls,
                base=base_cls,
                method_name=method_name,
                method_line=_method_line_for_class(sub_cls, method_name),
                sibling_count=len(all_subs),
                peer_subclasses=peers,
            )
        )
    return tuple(candidates)


class SiblingMethodDuplicationDetector(
    CompactClassRepositoryCandidateDetector[SiblingMethodDuplicationCandidate],
):
    """Flag concrete subclasses independently repeating an unhooked method across >= 3 siblings."""

    finding_spec = finding_spec_template(
        PatternId.SIBLING_METHOD_DUPLICATION,
        "Sibling subclasses independently repeat an unhooked method",
        (
            "Three or more concrete subclasses of a shared base independently define the "
            "same method name that no ancestor declares, restating a shared template or "
            "contract on every leaf instead of lifting it onto the base (Paper1 Thm 4.6, "
            "Thm 4.7; IMPL-12)."
        ),
        "lift the shared method template or contract onto the common base class",
        "three or more concrete subclasses of a shared base defining the same unhooked method",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.METHOD_ROLE, ObservationTag.MRO_HIERARCHY),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
    )
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not target_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        focused_symbols = frozenset(
            sym
            for sym, cls_decl in class_index.classes_by_symbol.items()
            if cls_decl.file_path in target_paths
        )
        if not focused_symbols:
            return []
        return [
            self._finding_for_candidate(candidate)
            for candidate in _collect_sibling_method_duplication_candidates(
                class_index,
                focused_symbols=focused_symbols,
            )
            if any(loc.file_path in target_paths for loc in candidate.evidence)
        ]

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> Sequence[SiblingMethodDuplicationCandidate]:
        del config
        return _collect_sibling_method_duplication_candidates(
            context.class_index,
            focused_symbols=context.focused_class_symbols,
        )


# ---------------------------------------------------------------------------
# Pattern 112: ParallelUnrootedFamilyDetector
# ---------------------------------------------------------------------------


class _SelfAttrNameProbe(ShallowAstNodeProbe):
    """Extract `<attr>` from `self.<attr>` targets without `isinstance` chains."""

    def __init__(self) -> None:
        self.attr_name = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        ref = ExpressionReference.decoded(node)
        if ref.attribute_chain and ref.attribute_chain[0] == "self":
            self.attr_name = node.attr

    @classmethod
    def extract(cls, node: ast.AST) -> str:
        probe = cls()
        probe.visit(node)
        return probe.attr_name


class _BoundedByteCacheClassScanner(ast.NodeVisitor):
    """Detect whether a class owns a bounded-byte cache state shape (table + bytes counter + cap)."""

    def __init__(self) -> None:
        self.has_table = False
        self.has_byte_counter = False
        self.has_byte_cap = False

    def _classify_attr(self, attr_name: str, value_text: str) -> None:
        lower = attr_name.lower()
        has_table_name = any(token in lower for token in _BOUNDED_TABLE_ATTR_TOKENS)
        has_table_type = any(
            marker in value_text for marker in ("OrderedDict", "{}", "dict")
        )
        if has_table_name and has_table_type:
            self.has_table = True
        if "bytes" in lower:
            if any(token in lower for token in _BYTE_CAP_TOKENS):
                self.has_byte_cap = True
            else:
                self.has_byte_counter = True

    def visit_Assign(self, node: ast.Assign) -> None:
        value_text = ast.unparse(node.value)
        for target in node.targets:
            attr_name = _SelfAttrNameProbe.extract(target)
            if attr_name:
                self._classify_attr(attr_name, value_text)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        attr_name = _SelfAttrNameProbe.extract(node.target)
        if not attr_name:
            ref = ExpressionReference.decoded(node.target)
            attr_name = ref.terminal_name or ""
        if attr_name:
            extra = " ".join(ast.unparse(val) for val in optional_values(node))
            value_text = f"{ast.unparse(node.annotation)} {extra}"
            self._classify_attr(attr_name, value_text)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node

    @property
    def is_bounded_byte_cache(self) -> bool:
        return all((self.has_table, self.has_byte_counter, self.has_byte_cap))


class _BoundedByteCacheModuleCollector(ast.NodeVisitor):
    """Collect classes carrying a bounded-byte host cache state shape."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_prefix: list[str] = []
        self.sites: list[RestatingSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_prefix.append(node.name)
        qualname = ".".join(self._class_prefix)
        symbol = f"{self._module.module_name}.{qualname}"
        scanner = _BoundedByteCacheClassScanner()
        for stmt in node.body:
            scanner.visit(stmt)
        if scanner.is_bounded_byte_cache:
            self.sites.append(
                RestatingSite(
                    file_path=self._module.file_path,
                    lineno=node.lineno,
                    symbol=qualname,
                    group=symbol,
                    detail=("bounded_byte_cache",),
                )
            )
        for child in node.body:
            self.visit(child)
        self._class_prefix.pop()


class BoundedByteCacheStateSiteFamily(RestatingSiteFamily):
    """Collect classes declaring a bounded-byte cache table + counter + cap state shape."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        if "bytes" not in parsed_module.source.lower():
            return
        collector = _BoundedByteCacheModuleCollector(parsed_module)
        for stmt in parsed_module.module.body:
            collector.visit(stmt)
        yield from collector.sites


class ParallelUnrootedFamilyDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Flag concrete MRO-1 classes in separate modules repeating a role suffix or bounded-byte cache shape."""

    module_projection_families = (
        CompactModuleClassProjectionFamily,
        BoundedByteCacheStateSiteFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        target_paths = scope_context.target_file_paths
        target_unrooted = [
            decl
            for decl in class_index.classes_by_symbol.values()
            if decl.file_path in target_paths
            and _is_unrooted_concrete_class(decl, class_index)
        ]
        if not target_unrooted:
            return {}
        has_target_bounded = any(
            item.sites  # type: ignore[attr-defined]
            for item in scope_context.target_items_by_family.get(
                BoundedByteCacheStateSiteFamily, ()
            )
        )
        if not has_target_bounded:
            return {BoundedByteCacheStateSiteFamily: frozenset()}
        bytes_mods = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if "bytes" in src.lower()
        )
        return {BoundedByteCacheStateSiteFamily: bytes_mods}
    finding_spec = finding_spec_template(
        PatternId.PARALLEL_UNROOTED_FAMILY,
        "Parallel unrooted MRO-1 classes repeat a role suffix or bounded-byte cache state",
        (
            "Multiple concrete MRO-1 classes across separate modules independently "
            "implement the same domain role methods or bounded-byte cache state without "
            "inheriting a shared base class, duplicating lifecycle and policy across "
            "standalone owners (Paper1 Thm 4.6; IMPL-12)."
        ),
        "extract one shared base class owning the common lifecycle or cache policy and inherit it",
        "concrete MRO-1 classes across separate modules sharing a role suffix and methods or bounded-byte cache state",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.MRO_HIERARCHY, ObservationTag.METHOD_ROLE),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not target_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_unrooted = [
            decl
            for decl in class_index.classes_by_symbol.values()
            if decl.file_path in target_paths
            and _is_unrooted_concrete_class(decl, class_index)
        ]
        if not target_unrooted:
            return []
        target_suffixes = frozenset(
            suffix
            for decl in target_unrooted
            if (suffix := trailing_role_suffix(decl.simple_name)) is not None
        )
        target_bounded_sites = [
            site
            for module in modules
            if module.file_path in target_paths
            and "bytes" in module.source.lower()
            for item in collect_family_items(module, BoundedByteCacheStateSiteFamily)
            for site in item.sites
        ]
        bounded_peer_map: dict[str, tuple[CompactIndexedClass, ...]] = {}
        if target_bounded_sites:
            bounded_symbols = frozenset(
                site.group
                for module in modules
                if "bytes" in module.source.lower()
                for item in collect_family_items(module, BoundedByteCacheStateSiteFamily)
                for site in item.sites
            )
            unrooted_bounded = [
                class_index.classes_by_symbol[sym]
                for sym in sorted(bounded_symbols)
                if sym in class_index.classes_by_symbol
                and _is_unrooted_concrete_class(
                    class_index.classes_by_symbol[sym], class_index
                )
            ]
            if len({cls.module_name for cls in unrooted_bounded}) >= 2:
                for cls in unrooted_bounded:
                    peers = tuple(
                        other
                        for other in unrooted_bounded
                        if other.symbol != cls.symbol
                        and other.module_name != cls.module_name
                    )
                    if peers:
                        bounded_peer_map[cls.symbol] = peers
        return [
            finding
            for finding in self._findings_from_index_and_bounded(
                class_index,
                bounded_peer_map,
                candidate_symbols=frozenset(
                    sym
                    for sym, decl in class_index.classes_by_symbol.items()
                    if sym in bounded_peer_map
                    or decl.file_path in target_paths
                    or (
                        target_suffixes
                        and trailing_role_suffix(decl.simple_name) in target_suffixes
                    )
                ),
            )
            if any(loc.file_path in target_paths for loc in finding.evidence)
        ]

    def _findings_from_index_and_bounded(
        self,
        class_index: CompactClassFamilyIndex,
        bounded_peer_map: dict[str, tuple[CompactIndexedClass, ...]],
        *,
        candidate_symbols: frozenset[str] | None = None,
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for sym, decl in sorted(class_index.classes_by_symbol.items()):
            if candidate_symbols is not None and sym not in candidate_symbols:
                continue
            bounded_peers = bounded_peer_map.get(sym, ())
            suffix_peers = find_parallel_unrooted_peers(decl, class_index)
            if not bounded_peers and not suffix_peers:
                continue
            if bounded_peers:
                peer_names = ", ".join(f"`{p.qualname}`" for p in bounded_peers[:4])
                summary = (
                    f"`{decl.qualname}` (MRO length 1) implements a standalone bounded-byte "
                    f"cache state shape (table + byte counter + byte cap) alongside unrooted "
                    f"peer(s) {peer_names} — extract one shared bounded-cache base class and "
                    "inherit it (Paper1 Thm 4.6; IMPL-12)."
                )
                evidence = (
                    SourceLocation(decl.file_path, decl.line, decl.qualname),
                    *(
                        SourceLocation(p.file_path, p.line, p.qualname)
                        for p in bounded_peers[:3]
                    ),
                )
            else:
                suffix = trailing_role_suffix(decl.simple_name) or ""
                peer_names = ", ".join(
                    f"`{peer.qualname}` ({', '.join(shared[:3])})"
                    for peer, shared in suffix_peers[:3]
                )
                summary = (
                    f"`{decl.qualname}` (MRO length 1, `*{suffix}`) repeats shared methods "
                    f"beside unrooted peer(s) {peer_names} with no shared base class — "
                    f"factor a shared `{suffix}` base and inherit it (Paper1 Thm 4.6; IMPL-12)."
                )
                evidence = (
                    SourceLocation(decl.file_path, decl.line, decl.qualname),
                    *(
                        SourceLocation(peer.file_path, peer.line, peer.qualname)
                        for peer, _shared in suffix_peers[:3]
                    ),
                )
            findings.append(self.build_finding(summary, evidence))
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projection_groups: CompactProjectionGroups,
        context: object,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        bounded_modules = BoundedByteCacheStateSiteFamily.modules_in(projection_groups)
        bounded_symbols = frozenset(
            site.group
            for module_proj in bounded_modules
            for site in module_proj.sites
        )

        # Group 1: unrooted bounded-byte cache classes across >= 2 modules.
        unrooted_bounded = [
            class_index.classes_by_symbol[sym]
            for sym in sorted(bounded_symbols)
            if sym in class_index.classes_by_symbol
            and _is_unrooted_concrete_class(
                class_index.classes_by_symbol[sym], class_index
            )
        ]
        bounded_module_count = len({cls.module_name for cls in unrooted_bounded})
        bounded_peer_map: dict[str, tuple[CompactIndexedClass, ...]] = {}
        if bounded_module_count >= 2:
            for cls in unrooted_bounded:
                peers = tuple(
                    other
                    for other in unrooted_bounded
                    if other.symbol != cls.symbol
                    and other.module_name != cls.module_name
                )
                if peers:
                    bounded_peer_map[cls.symbol] = peers

        # Group 2: unrooted same-suffix classes with >= 2 shared non-dunder methods.
        return self._findings_from_index_and_bounded(class_index, bounded_peer_map)


# ---------------------------------------------------------------------------
# Pattern 113: RepeatedOomRetryLoopDetector
# ---------------------------------------------------------------------------


class _OomHandlerBodyProbe(ast.NodeVisitor):
    """Detect OOM recognition guards and backoff/halving recovery inside an `except` handler."""

    def __init__(self, enclosing_func_name: str) -> None:
        self._func_name = enclosing_func_name
        self.has_oom_guard = False
        self.has_backoff = False

    def visit_Call(self, node: ast.Call) -> None:
        ref = ExpressionReference.decoded(node.func)
        terminal = ref.terminal_name or ""
        if terminal in _OOM_GUARD_ATTRS:
            self.has_oom_guard = True
        if terminal in _OOM_BACKOFF_CALLS or (
            self._func_name and terminal == self._func_name
        ):
            self.has_backoff = True
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _HalvingOpProbe()
        if op_probe.matches(node):
            self.has_backoff = True
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value == "out of memory":
            self.has_oom_guard = True


class _HalvingOpProbe(ShallowAstNodeProbe):
    """Detect `// 2`, `* 0.5`, or `>> 1` halving arithmetic without `isinstance` switches."""

    def __init__(self) -> None:
        self.matched = False

    def visit_BinOp(self, node: ast.BinOp) -> None:
        rhs = _NumericConstantProbe.value_of(node.right)
        if rhs is None:
            return
        op_kind = _HalvingOperatorKind.kind_of(node.op)
        expected = _HALVING_RHS_BY_OP.get(op_kind)
        if expected is not None and rhs == expected:
            self.matched = True

    def matches(self, node: ast.BinOp) -> bool:
        self.matched = False
        self.visit(node)
        return self.matched


class _NumericConstantProbe(ShallowAstNodeProbe):
    """Extract a halving numeric constant (`2`, `0.5`, `1`) without type tests."""

    _HALVING_VALUES: tuple[int | float, ...] = (2, 0.5, 1)

    def __init__(self) -> None:
        self.number: int | float | None = None

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is True or node.value is False:
            return
        for candidate in self._HALVING_VALUES:
            if node.value == candidate:
                self.number = candidate
                return

    @classmethod
    def value_of(cls, node: ast.AST) -> int | float | None:
        probe = cls()
        probe.visit(node)
        return probe.number


class _HalvingOperatorKind(ShallowAstNodeProbe):
    """Classify `//`, `*`, `>>` operators without `isinstance` chains."""

    def __init__(self) -> None:
        self.kind = ""

    def visit_FloorDiv(self, node: ast.FloorDiv) -> None:
        del node
        self.kind = "floordiv"

    def visit_Mult(self, node: ast.Mult) -> None:
        del node
        self.kind = "mult"

    def visit_RShift(self, node: ast.RShift) -> None:
        del node
        self.kind = "rshift"

    @classmethod
    def kind_of(cls, node: ast.AST) -> str:
        probe = cls()
        probe.visit(node)
        return probe.kind


def _except_type_is_oom(handler: ast.ExceptHandler) -> bool:
    if not handler.type:
        return False
    text = ast.unparse(handler.type)
    return any(token in text for token in _OOM_EXCEPTION_TOKENS)


class _OomRetryHandlerVisitor(ast.NodeVisitor):
    """Find OOM `except` handlers performing backoff/retry inside one function."""

    def __init__(self, func_name: str) -> None:
        self._func_name = func_name
        self.hits: list[tuple[ast.ExceptHandler, str]] = []

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        type_is_oom = _except_type_is_oom(node)
        probe = _OomHandlerBodyProbe(self._func_name)
        for stmt in node.body:
            probe.visit(stmt)
        if (type_is_oom or probe.has_oom_guard) and probe.has_backoff:
            label = ast.unparse(node.type) if node.type else "Exception"
            self.hits.append((node, label))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node


class OomRetryLoopSiteFamily(PresenceSiteModuleFamilyMixin, RestatingSiteFamily):
    """Collect functions hand-rolling OOM `except` backoff/retry handlers."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        source = parsed_module.source
        if not any(
            token in source
            for token in (
                "OutOfMemoryError",
                "DeviceAllocationFailure",
                "is_cuda_oom",
                "empty_cache",
            )
        ):
            return
        for definition in scoped_definitions(parsed_module):
            if definition.node.name.startswith("test_"):
                continue
            visitor = _OomRetryHandlerVisitor(definition.node.name)
            for stmt in definition.node.body:
                visitor.visit(stmt)
            if visitor.hits:
                handler, exc_label = visitor.hits[0]
                yield RestatingSite(
                    file_path=parsed_module.file_path,
                    lineno=handler.lineno,
                    symbol=definition.qualname,
                    group=parsed_module.module_name,
                    detail=(exc_label,),
                )


@dataclass(frozen=True)
class RepeatedOomRetryCandidate:
    """One hand-rolled OOM backoff site paired with peer sites in other modules."""

    site: RestatingSite
    peer_sites: tuple[RestatingSite, ...]
    module_count: int

    def summary(self) -> str:
        exc_label = self.site.detail[0] if self.site.detail else "OOM"
        peers = ", ".join(f"`{peer.symbol}`" for peer in self.peer_sites[:4])
        extra = (
            f" (+{len(self.peer_sites) - 4} more)"
            if len(self.peer_sites) > 4
            else ""
        )
        return (
            f"`{self.site.symbol}` hand-rolls an `except {exc_label}` OOM backoff/retry "
            f"handler duplicated across {self.module_count} modules (peers: {peers}{extra}) — "
            "factor one shared OOM-backoff batcher or stage capability instead of repeating "
            "halving/retry loops per stage (IMPL-12 / IMPL-13)."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.site.file_path, self.site.lineno, self.site.symbol),
            *(
                SourceLocation(peer.file_path, peer.lineno, peer.symbol)
                for peer in self.peer_sites[:3]
            ),
        )


class RepeatedOomRetryLoopDetector(
    CompactProjectionCandidateDetector[RestatingSiteModule, RepeatedOomRetryCandidate],
):
    """Flag hand-rolled OOM backoff/retry loops duplicated across >= 2 modules."""

    module_projection_family = OomRetryLoopSiteFamily
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(
        PatternId.REPEATED_OOM_RETRY_LOOP,
        "Repeated hand-rolled OOM backoff / retry handler",
        (
            "Multiple modules independently write `except` OOM backoff loops "
            "(`empty_cache`, batch halving, or recursive split) instead of reusing "
            "one shared OOM-backoff batcher or stage capability (IMPL-12 / IMPL-13)."
        ),
        "inherit or call one shared OOM-backoff batcher/capability instead of hand-rolling retry loops",
        "two or more modules containing hand-rolled OOM `except` backoff/retry handlers",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.DATAFLOW_ROOT, ObservationTag.PARTIAL_VIEW),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        target_sites = [
            site
            for m in target_modules
            for item in collect_family_items(m, OomRetryLoopSiteFamily)
            for site in item.sites
        ]
        if not target_sites:
            return []
        projections = tuple(
            item
            for m in modules
            for item in collect_family_items(m, OomRetryLoopSiteFamily)
        )
        return [
            self._finding_for_candidate(candidate)
            for candidate in self._candidates_from_compact_projections(
                projections, config
            )
            if any(loc.file_path in target_paths for loc in candidate.evidence)
        ]

    def _candidates_from_compact_projections(
        self,
        projections: Sequence[RestatingSiteModule],
        config: DetectorConfig,
    ) -> Sequence[RepeatedOomRetryCandidate]:
        del config
        all_sites = sorted_tuple(
            (site for module_proj in projections for site in module_proj.sites),
            key=lambda site: (site.file_path, site.lineno, site.symbol),
        )
        module_names = {site.group for site in all_sites}
        if len(module_names) < _MIN_OOM_RETRY_MODULES:
            return ()
        candidates: list[RepeatedOomRetryCandidate] = []
        for site in all_sites:
            peers = tuple(
                other
                for other in all_sites
                if (other.file_path, other.lineno, other.symbol)
                != (site.file_path, site.lineno, site.symbol)
            )
            candidates.append(
                RepeatedOomRetryCandidate(
                    site=site,
                    peer_sites=peers,
                    module_count=len(module_names),
                )
            )
        return tuple(candidates)


# ---------------------------------------------------------------------------
# Pattern 114: ManualTensorNbytesDetector
# ---------------------------------------------------------------------------


class _AttrTargetProbe(ShallowAstNodeProbe):
    """Extract `(receiver_text, attr_name)` from an `ast.Attribute` node."""

    def __init__(self) -> None:
        self.receiver_text = ""
        self.attr_name = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receiver_text = ast.unparse(node.value)
        self.attr_name = node.attr

    @classmethod
    def extract(cls, node: ast.AST) -> tuple[str, str]:
        probe = cls()
        probe.visit(node)
        return probe.receiver_text, probe.attr_name


class _ZeroArgAttrCallProbe(ShallowAstNodeProbe):
    """Match zero-arg `<receiver>.<attr>()` calls and return `(receiver_text, attr)`."""

    def __init__(self) -> None:
        self.receiver_text = ""
        self.attr_name = ""

    def visit_Call(self, node: ast.Call) -> None:
        if node.args or node.keywords:
            return
        self.receiver_text, self.attr_name = _AttrTargetProbe.extract(node.func)

    @classmethod
    def extract(cls, node: ast.AST) -> tuple[str, str]:
        probe = cls()
        probe.visit(node)
        return probe.receiver_text, probe.attr_name


class _ManualNbytesVisitor(ast.NodeVisitor):
    """Find `<x>.numel() * <x>.element_size()` multiplications."""

    def __init__(self) -> None:
        self.hits: list[tuple[ast.BinOp, str]] = []

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if _HalvingOperatorKind.kind_of(node.op) == "mult":
            left_recv, left_attr = _ZeroArgAttrCallProbe.extract(node.left)
            right_recv, right_attr = _ZeroArgAttrCallProbe.extract(node.right)
            if left_recv and left_recv == right_recv:
                if {left_attr, right_attr} == {"numel", "element_size"}:
                    self.hits.append((node, left_recv))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node


class ManualTensorNbytesSiteFamily(RestatingSiteFamily):
    """Collect `<x>.numel() * <x>.element_size()` sites restating `Tensor.nbytes`."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        source = parsed_module.source
        if "numel" not in source or "element_size" not in source:
            return
        for definition in scoped_definitions(parsed_module):
            visitor = _ManualNbytesVisitor()
            for stmt in definition.node.body:
                visitor.visit(stmt)
            for binop_node, receiver_text in visitor.hits:
                yield cls.site(
                    parsed_module,
                    binop_node,
                    definition.qualname,
                    definition.node.name,
                    (receiver_text,),
                )


class ManualTensorNbytesDetector(SingleFamilyRestatedFactDetector):
    """Flag `<x>.numel() * <x>.element_size()` restating `Tensor.nbytes`."""

    module_projection_family = ManualTensorNbytesSiteFamily

    restated = RestatedFact(
        fact="Multiplying `<tensor>.numel() * <tensor>.element_size()` restates PyTorch's built-in `<tensor>.nbytes` property by hand (IMPL-12 / BOUND-2).",
        owner="Tensor byte size belongs to `Tensor.nbytes`.",
        factoring="Replace `<tensor>.numel() * <tensor>.element_size()` with `<tensor>.nbytes`.",
    )
    finding_spec = restated.spec(
        PatternId.MANUAL_TENSOR_NBYTES,
        "Manual `numel() * element_size()` restates `Tensor.nbytes`",
        "use PyTorch's built-in `<tensor>.nbytes` property",
        "multiplication of `.numel()` and `.element_size()` on the same tensor receiver",
        (CapabilityTag.PROVENANCE, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        receiver = sites[0].detail[0] if sites[0].detail else "tensor"
        return (
            f"`{sites[0].symbol}` computes `{receiver}.numel() * {receiver}.element_size()` "
            f"by hand — use `{receiver}.nbytes` directly (IMPL-12 / BOUND-2)."
        )


__all__ = [
    "BoundedByteCacheStateSiteFamily",
    "ManualTensorNbytesDetector",
    "ManualTensorNbytesSiteFamily",
    "OomRetryLoopSiteFamily",
    "ParallelUnrootedFamilyDetector",
    "RepeatedOomRetryLoopDetector",
    "SiblingMethodDuplicationCandidate",
    "SiblingMethodDuplicationDetector",
    "external_base_qualified_names",
    "find_parallel_unrooted_peers",
    "repeated_sibling_methods_for_base",
]
