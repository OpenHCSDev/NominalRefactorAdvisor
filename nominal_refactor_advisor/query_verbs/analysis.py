"""Inter-procedural sink tracing, generic parallel-path clustering, and first-contact leverage verbs."""

from __future__ import annotations

import argparse
import math
import statistics
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.codemod_arguments import AdoptMixinArguments
from nominal_refactor_advisor.query_callers import (
    DirectCallEdge,
    StaticCallers,
    SuperCallEdge,
    TypedReceiverEdge,
)
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    UseAccess,
    CallSiteTuple,
    ClassMemberTuple,
    QueryClassRecord,
    QueryModuleRecord,
    _is_receiver_param_name,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryPayload, QueryReportRow
from nominal_refactor_advisor.query_verbs.audit import AdoptionMatrixQueryVerb
from nominal_refactor_advisor.query_verbs.base import (
    SubtreeScoped,
    _OptionalTargetQueryVerb,
    _RootOnlyQueryVerb,
)
from nominal_refactor_advisor.query_verbs.graph import ModuleDeclarationGraph, SliceQueryVerb
from nominal_refactor_advisor.query_verbs.mro import MroQueryVerb
from nominal_refactor_advisor.query_verbs.sinks import (
    SinkReach,
    _AllSinkCategory,
    _InterproceduralCallResolver,
)
from nominal_refactor_advisor.query_verbs.state_shapes import (
    StateShapeCluster,
    StateSlotGroup,
    find_state_shape_clusters,
    find_value_type_restatements,
)
from nominal_refactor_advisor.query_verbs.structure import SymbolQueryVerb
from nominal_refactor_advisor.role_suffixes import is_non_dunder_method

# Pure Python plumbing/container calls excluded from computational motif fingerprints.
_PLUMBING_CALL_OPS: frozenset[str] = frozenset(
    {
        "AssertionError",
        "AttributeError",
        "IndexError",
        "KeyError",
        "NotImplementedError",
        "OSError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
        "abs",
        "add",
        "all",
        "any",
        "append",
        "bool",
        "bytes",
        "clear",
        "copy",
        "dict",
        "endswith",
        "enumerate",
        "extend",
        "format",
        "frozenset",
        "get",
        "getattr",
        "hasattr",
        "hash",
        "id",
        "insert",
        "int",
        "isinstance",
        "issubclass",
        "items",
        "iter",
        "join",
        "keys",
        "len",
        "list",
        "lower",
        "lstrip",
        "map",
        "max",
        "min",
        "next",
        "object",
        "pop",
        "print",
        "range",
        "remove",
        "replace",
        "repr",
        "reversed",
        "round",
        "rstrip",
        "set",
        "setattr",
        "setdefault",
        "sorted",
        "split",
        "startswith",
        "str",
        "strip",
        "super",
        "tuple",
        "type",
        "update",
        "upper",
        "values",
        "zip",
    }
)
_PARAM_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_CLUSTER_MEMBERS = 12


def _parse_signature_param_names(sig: str) -> tuple[str, ...]:
    """Extract normalized non-receiver parameter names from a compact signature string."""

    open_idx = sig.find("(")
    close_idx = sig.rfind(")")
    if open_idx < 0 or close_idx <= open_idx:
        return ()
    inner = sig[open_idx + 1 : close_idx].strip()
    if not inner:
        return ()
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(depth - 1, 0)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    names: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned or cleaned in {"/", "*"}:
            continue
        cleaned = cleaned.split("=", 1)[0].split(":", 1)[0].strip()
        star_prefix = ""
        if cleaned.startswith("**"):
            star_prefix = "**"
            cleaned = cleaned[2:].strip()
        elif cleaned.startswith("*"):
            star_prefix = "*"
            cleaned = cleaned[1:].strip()
        if not cleaned or _is_receiver_param_name(cleaned):
            continue
        if _PARAM_IDENT_RE.match(cleaned):
            names.append(f"{star_prefix}{cleaned}")
    return tuple(names)


# ---------------------------------------------------------------------------
# Track A + Track B: Generic two-phase parallel-path & capability clusterer
# ---------------------------------------------------------------------------


class _ConvergenceRelation(ABC, metaclass=AutoRegisterMeta):
    """Phase-2 call-graph & hierarchy disambiguation (Paper 1 Thm 4.7 vs Thm 4.8)."""

    __registry__: ClassVar[dict[str, type[_ConvergenceRelation]]]
    __registry_key__: ClassVar[str] = "relation_name"
    relation_name: ClassVar[str]
    label: ClassVar[str]
    rank: ClassVar[int]

    @classmethod
    def included_under(cls, *, convergent_only: bool) -> bool:
        del convergent_only
        return True


class _ConvergentCallersRelation(_ConvergenceRelation):
    relation_name = "convergent_callers"
    label = "CONVERGENT CALLERS"
    rank = 0


class _SameOwnerRelation(_ConvergenceRelation):
    relation_name = "same_owner"
    label = "SAME CLASS/MODULE"
    rank = 1


class _SiblingSubpackagesRelation(_ConvergenceRelation):
    relation_name = "sibling_subpackages"
    label = "SIBLING SUBPACKAGES"
    rank = 2


class _DisjointRelation(_ConvergenceRelation):
    relation_name = "disjoint"
    label = "DISJOINT"
    rank = 3

    @classmethod
    def included_under(cls, *, convergent_only: bool) -> bool:
        return not convergent_only


@dataclass(frozen=True)
class _ClusterRow(QueryReportRow, ABC):
    """A parallel-paths cluster whose members `--diff-base` compares across revisions."""

    @abstractmethod
    def member_keys(self) -> frozenset[str]: ...


@dataclass(frozen=True)
class _ParallelMethodCluster(_ClusterRow):
    """Track A: Unrooted parallel method contract repeated across disjoint MRO families."""

    method: str
    params: tuple[str, ...]
    member_count: int
    module_count: int
    members: tuple[tuple[str, str], ...]
    shared_consumers: tuple[str, ...]
    avg_body_similarity: float
    codemod_hint: str

    def member_keys(self) -> frozenset[str]:
        return frozenset(f"{cls_fqn}.{self.method}" for cls_fqn, _loc in self.members)


@dataclass(frozen=True)
class _ScopeMotifProfile:
    """Phase-1 structural call-op & ordered-bigram fingerprint of one callable scope."""

    scope_fqn: str
    rel_file: str
    line: int
    enclosing_cls: str
    method_name: str
    op_set: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    loop_ops: frozenset[str]
    ordered_ops: tuple[str, ...]

    def runs_kernel_in_parallel_loop(self, other: _ScopeMotifProfile, kernel: str) -> bool:
        """`kernel` sits inside both loops, in different modules, with enough shared loop work around it."""

        shared_loop_ops = self.loop_ops & other.loop_ops
        return (
            self.rel_file != other.rel_file
            and kernel in shared_loop_ops
            and len(shared_loop_ops) >= _MIN_SHARED_LOOP_OPS
        )


@dataclass(frozen=True)
class _MotifClusterRow(_ClusterRow):
    """Track B: Phase-1 motif cluster disambiguated by Phase-2 caller/hierarchy convergence."""

    relation: str
    relation_detail: str
    is_convergent: bool
    score: float
    member_count: int
    shared_ops: tuple[str, ...]
    shared_loop_ops: tuple[str, ...]
    sole_loop_kernels: tuple[str, ...]
    members: tuple[tuple[str, str, tuple[str, ...]], ...]
    codemod_hint: str

    def member_keys(self) -> frozenset[str]:
        return frozenset(scope_fqn for scope_fqn, _loc, _callers in self.members)

    def downstream_note(self, reach: SinkReach) -> str:
        """Phase 2 by effect: what the members' results end up doing, not who calls them.

        Copies of one role reach the same side effects (Thm 4.7); members whose motif matches
        but whose effects differ are separate identities sharing a shape (Thm 4.8)."""

        effects = {
            scope_fqn: reach.categories(scope_fqn) for scope_fqn, _loc, _callers in self.members
        }
        distinct = set(effects.values())
        if len(distinct) == 1:
            reached = next(iter(distinct))
            if not reached:
                return "downstream: no member reaches a side effect (pure computations of one shape)"
            return (
                f"downstream: every member reaches {', '.join(sorted(reached))}: "
                "one role on parallel paths, unify (Thm 4.7)"
            )
        detail = "; ".join(
            f"{'.'.join(scope_fqn.split('.')[-2:])} -> {', '.join(sorted(reached)) or 'none'}"
            for scope_fqn, reached in effects.items()
        )
        return f"downstream differs ({detail}): check whether these are distinct identities (Thm 4.8)"


@dataclass(frozen=True)
class _MotifEdge:
    """One Phase-1 similarity edge between two callable-scope motif profiles."""

    score: float
    shared_count: int
    idx_a: int
    idx_b: int
    crosses_modules: bool
    sole_loop_kernel: str = ""

    def seed_order(self) -> tuple[bool, float, int, int, int]:
        """Sole-in-loop-kernel edges seed first: they are categorical evidence, not a score."""
        return (
            not self.sole_loop_kernel,
            -self.score,
            -self.shared_count,
            self.idx_a,
            self.idx_b,
        )


class _MotifEdgeScope(ABC, metaclass=AutoRegisterMeta):
    """Which Phase-1 edges may seed and grow Track B clusters."""

    __registry__: ClassVar[dict[str, type[_MotifEdgeScope]]]
    __registry_key__: ClassVar[str] = "scope_name"
    scope_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def admits(cls, edge: _MotifEdge) -> bool: ...


class _AnyModuleEdgeScope(_MotifEdgeScope):
    scope_name = "any_module"

    @classmethod
    def admits(cls, edge: _MotifEdge) -> bool:
        return True


class _CrossModuleEdgeScope(_MotifEdgeScope):
    scope_name = "cross_module"

    @classmethod
    def admits(cls, edge: _MotifEdge) -> bool:
        return edge.crosses_modules


_MIN_SHARED_LOOP_OPS = 3
_DOWNSTREAM_DEPTH = 3
"""Call-graph hops Track B follows from each member to the side effects its result reaches."""


def _sole_loop_kernel_pairs(
    index: RepositoryQueryIndex,
    profiles: Sequence[_ScopeMotifProfile],
    callers_by_op: Mapping[str, Sequence[int]],
) -> dict[tuple[int, int], str]:
    """Pairs of scopes in different modules that are a kernel's only callers and both call it in a loop.

    Two chunk loops wrapping the same private kernel are parallel copies even when the code
    around each loop differs enough to sink their whole-body motif score.
    """

    pairs: dict[tuple[int, int], str] = {}
    for op, scope_ids in sorted(callers_by_op.items()):
        if len(scope_ids) != 2:
            continue
        idx_a, idx_b = sorted(scope_ids)
        prof_a, prof_b = profiles[idx_a], profiles[idx_b]
        if prof_a.runs_kernel_in_parallel_loop(
            prof_b, op
        ) and not _are_mro_related_overrides(index, prof_a, prof_b):
            pairs.setdefault((idx_a, idx_b), op)
    return pairs


def _non_trivial_mro_ancestors(
    index: RepositoryQueryIndex,
    cls_fqn: str,
) -> frozenset[str]:
    return frozenset(
        anc for anc in index.c3_mro(cls_fqn)[1:] if anc in index.classes_by_fqn
    )


def _extract_scope_motifs(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    min_ops: int,
) -> list[_ScopeMotifProfile]:
    """Collect normalized call-op + ordered-bigram fingerprints for all scopes in `subtrees`."""

    calls_by_scope: dict[str, list[tuple[str, CallSiteTuple]]] = defaultdict(list)
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel_file, subtrees):
            continue
        for site in index.call_sites_by_path.get(mod.source_path, ()):
            calls_by_scope[site[3]].append((rel_file, site))

    scope_decl_line: dict[str, int] = {}
    for mod in index.modules:
        for sym in mod.symbols:
            scope_decl_line[sym.fqn] = sym.start_line
        for cls_rec in mod.classes:
            for member in cls_rec.members:
                scope_decl_line[f"{cls_rec.fqn}.{member[0]}"] = member[2]

    profiles: list[_ScopeMotifProfile] = []
    for scope_fqn, items in sorted(calls_by_scope.items()):
        if scope_fqn in index.modules_by_name or scope_fqn in index.classes_by_fqn:
            continue
        items.sort(key=lambda entry: entry[1][2])
        rel_file = items[0][0]
        ordered_ops: list[str] = []
        loop_ops: set[str] = set()
        for _rel, site in items:
            op = site[0]
            if not op or op in _PLUMBING_CALL_OPS:
                continue
            if site[4] > 0:
                loop_ops.add(op)
            if not ordered_ops or ordered_ops[-1] != op:
                ordered_ops.append(op)
        op_set = frozenset(ordered_ops)
        if len(op_set) < min_ops:
            continue
        bigrams = frozenset(
            (ordered_ops[idx], ordered_ops[idx + 1])
            for idx in range(len(ordered_ops) - 1)
        )
        enclosing_cls = index.enclosing_class(scope_fqn)
        method_name = scope_fqn.rsplit(".", 1)[-1]
        decl_line = scope_decl_line.get(scope_fqn, items[0][1][2])
        profiles.append(
            _ScopeMotifProfile(
                scope_fqn=scope_fqn,
                rel_file=rel_file,
                line=decl_line,
                enclosing_cls=enclosing_cls,
                method_name=method_name,
                op_set=op_set,
                bigrams=bigrams,
                loop_ops=frozenset(loop_ops),
                ordered_ops=tuple(ordered_ops),
            )
        )
    return profiles


def _find_parallel_method_contracts(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    target_filter: str,
    min_cluster: int,
    siblings: Sequence[RepositoryQueryIndex] = (),
) -> list[_ParallelMethodCluster]:
    """Track A: concrete non-dunder methods with identical signatures across disjoint MRO families."""

    effective_min = 2 if target_filter else max(min_cluster, 3)
    target_leaf = target_filter.rsplit(".", 1)[-1] if target_filter else ""

    groups: dict[tuple[str, tuple[str, ...]], list[tuple[QueryClassRecord, ClassMemberTuple, str]]] = defaultdict(list)
    # Every class declaring each name, abstract declarations included and outside `subtrees`
    # too: an override of `Check.passes`, abstract at `practice/check.py:227`, implements one
    # rooted contract, however different its body is (pm-nra-zero 30373).
    declarers: dict[str, set[str]] = defaultdict(set)
    for mod in index.modules:
        for cls_rec in mod.classes:
            for member in cls_rec.members:
                declarers[member[0]].add(cls_rec.fqn)
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel_file, subtrees):
            continue
        for cls_rec in mod.classes:
            for member in cls_rec.members:
                m_name, _m_kind, _m_line, m_sig, is_abs, is_call = member
                if is_abs or not is_call:
                    continue
                if not is_non_dunder_method(m_name):
                    continue
                if target_leaf and m_name != target_leaf:
                    continue
                params = _parse_signature_param_names(m_sig)
                if not params and not target_leaf:
                    continue
                groups[(m_name, params)].append((cls_rec, member, rel_file))

    scope_ops: dict[str, frozenset[str]] = {}
    for src_path, sites in index.call_sites_by_path.items():
        del src_path
        for site in sites:
            op = site[0]
            if op and op not in _PLUMBING_CALL_OPS:
                cur = scope_ops.get(site[3])
                scope_ops[site[3]] = (cur | {op}) if cur is not None else frozenset((op,))

    clusters: list[_ParallelMethodCluster] = []
    for (m_name, params), entries in groups.items():
        if len(entries) < effective_min:
            continue

        # Collapse overrides that already share an MRO ancestor declaring `m_name`.
        declaring_fqns = declarers[m_name]
        root_entries: list[tuple[QueryClassRecord, ClassMemberTuple, str]] = []
        for cls_rec, member, rel_file in sorted(entries, key=lambda item: item[0].fqn):
            mro = index.c3_mro(cls_rec.fqn)
            has_declaring_ancestor = any(anc in declaring_fqns for anc in mro[1:])
            if not has_declaring_ancestor:
                root_entries.append((cls_rec, member, rel_file))

        if len(root_entries) < effective_min:
            continue

        distinct_modules = {cls_rec.owner_module for cls_rec, _m, _f in root_entries}
        if len(distinct_modules) < 2 and not target_leaf:
            continue

        # Also collapse overrides rooted in an installed/upstream external base class
        # (e.g. vendored `external/*/src`, site-packages, or `--with` sibling repos).
        # Checked after the cheap local threshold so repositories without candidate
        # clusters never load external module sources.
        sibling_declarers: set[str] = set()
        sibling_pkg_declarers: set[tuple[str, str]] = set()
        for sibling in siblings:
            for sib_fqn, sib_cls in sibling.classes_by_fqn.items():
                if sib_cls.member_named(m_name) is not None:
                    sibling_declarers.add(sib_fqn)
                    sibling_pkg_declarers.add(
                        (sib_fqn.split(".", 1)[0], sib_fqn.rsplit(".", 1)[-1])
                    )

        def _has_sibling_declaring_ancestor(cls_rec: QueryClassRecord) -> bool:
            if not sibling_declarers:
                return False
            return any(
                anc in sibling_declarers
                or (
                    "." in anc
                    and (anc.split(".", 1)[0], anc.rsplit(".", 1)[-1]) in sibling_pkg_declarers
                )
                for anc in index.c3_mro(cls_rec.fqn)[1:]
            )

        root_entries = [
            entry
            for entry in root_entries
            if index.resolve_external_mro_member(entry[0], m_name) is None
            and not _has_sibling_declaring_ancestor(entry[0])
        ]
        if len(root_entries) < effective_min:
            continue

        distinct_modules = {cls_rec.owner_module for cls_rec, _m, _f in root_entries}
        if len(distinct_modules) < 2 and not target_leaf:
            continue

        # External consumer callers invoking `.m_name(...)` across the repo.
        root_fqns = {cls_rec.fqn for cls_rec, _m, _f in root_entries}
        consumer_counts: Counter[str] = Counter()
        for (
            src_path,
            _lineno,
            caller_scope,
            mode,
            owner_hint,
            _loop_depth,
            _recv_type,
        ) in index.accesses_by_name(UseAccess).get(m_name, ()):
            if subtrees and not matches_subtrees(index.relpath(src_path), subtrees):
                continue
            caller_cls = index.enclosing_class(caller_scope)
            if caller_cls in root_fqns and owner_hint in {"self", "cls"}:
                continue
            consumer_counts[caller_scope] += 1

        # Average pairwise body-op Jaccard across disjoint roots.
        op_sets = [
            scope_ops.get(f"{cls_rec.fqn}.{m_name}", frozenset())
            for cls_rec, _m, _f in root_entries
        ]
        non_empty = [ops for ops in op_sets if ops]
        avg_sim = 0.0
        if len(non_empty) >= 2:
            sims: list[float] = []
            sample = non_empty[:10]
            for idx_a in range(len(sample)):
                for idx_b in range(idx_a + 1, len(sample)):
                    union_len = len(sample[idx_a] | sample[idx_b])
                    if union_len:
                        sims.append(len(sample[idx_a] & sample[idx_b]) / union_len)
            avg_sim = sum(sims) / len(sims) if sims else 0.0

        # Require real evidence: either shared external consumer callers or high body similarity.
        if not target_leaf and not consumer_counts:
            if avg_sim < 0.35:
                continue

        top_consumers = tuple(
            f"{scope} ({count})"
            for scope, count in consumer_counts.most_common(4)
        )
        member_locs = tuple(
            (cls_rec.fqn, f"{rel_file}:{member[2]}")
            for cls_rec, member, rel_file in root_entries
        )
        sample_targets = tuple(
            f"{index.module_source_path(cls_rec.owner_module)}:{cls_rec.local_qualname}"
            for cls_rec, _m, rel_file in root_entries[:4]
        )
        codemod_hint = AdoptMixinArguments.example_command(
            targets=sample_targets, drop_methods=m_name, root=str(index.root),
        )
        clusters.append(
            _ParallelMethodCluster(
                location=member_locs[0][1],
                method=m_name,
                params=params,
                member_count=len(root_entries),
                module_count=len(distinct_modules),
                members=member_locs,
                shared_consumers=top_consumers,
                avg_body_similarity=round(avg_sim, 2),
                codemod_hint=codemod_hint,
            )
        )

    clusters.sort(
        key=lambda row: (
            -int(bool(row.shared_consumers)),
            -row.module_count,
            -row.member_count,
            -row.avg_body_similarity,
            row.method,
        )
    )
    return clusters


def _disambiguate_cluster_convergence(
    index: RepositoryQueryIndex,
    members: Sequence[_ScopeMotifProfile],
    callers_by_scope: Mapping[str, set[str]],
) -> tuple[type[_ConvergenceRelation], str]:
    """Phase 2: separate convergent parallel paths from Paper 1 Thm 4.8 distinct identities."""

    # 1. Shared caller scope or shared non-trivial caller-class MRO base across distinct members.
    caller_bases_per_member: list[set[str]] = []
    caller_scopes_per_member: list[set[str]] = []
    for member in members:
        m_callers = callers_by_scope.get(member.scope_fqn, set())
        caller_scopes_per_member.append(set(m_callers))
        bases: set[str] = set()
        for c_scope in m_callers:
            c_cls = index.enclosing_class(c_scope)
            if c_cls:
                bases.add(c_cls)
                bases.update(_non_trivial_mro_ancestors(index, c_cls))
        caller_bases_per_member.append(bases)

    shared_caller_scope_counts: Counter[str] = Counter()
    for c_set in caller_scopes_per_member:
        for c_scope in c_set:
            shared_caller_scope_counts[c_scope] += 1
    common_callers = [s for s, n in shared_caller_scope_counts.items() if n >= 2]
    if common_callers:
        sample = ", ".join(s.rsplit(".", 1)[-1] for s in sorted(common_callers)[:3])
        return _ConvergentCallersRelation, f"shared callers: {sample}"

    shared_base_counts: Counter[str] = Counter()
    for b_set in caller_bases_per_member:
        for base_fqn in b_set:
            shared_base_counts[base_fqn] += 1
    common_bases = [b for b, n in shared_base_counts.items() if n >= 2]
    if common_bases:
        sample = ", ".join(b.rsplit(".", 1)[-1] for b in sorted(common_bases)[:3])
        return _ConvergentCallersRelation, f"shared caller MRO base: {sample}"

    # 2. Same enclosing class or same module.
    distinct_files = {member.rel_file for member in members}
    if len(distinct_files) == 1:
        return _SameOwnerRelation, f"same module: {next(iter(distinct_files))}"

    # 3. Sibling subpackages under a common parent directory (e.g. stages/stage0b & stages/looped).
    parent_dirs = [Path(member.rel_file).parent for member in members]
    distinct_parents = {p.as_posix() for p in parent_dirs}
    if len(distinct_parents) == 1:
        return _SiblingSubpackagesRelation, f"package: {next(iter(distinct_parents))}"
    children_by_gp: dict[str, set[str]] = defaultdict(set)
    for p in parent_dirs:
        gp = p.parent.as_posix()
        if gp and gp != ".":
            children_by_gp[gp].add(p.name)
    sibling_gps = sorted(
        ((gp, sorted(kids)) for gp, kids in children_by_gp.items() if len(kids) >= 2),
        key=lambda item: (-len(item[1]), item[0]),
    )
    if sibling_gps:
        gp, kids = sibling_gps[0]
        return _SiblingSubpackagesRelation, f"{gp}/{{{', '.join(kids[:5])}}}"

    return _DisjointRelation, "disjoint caller graphs & packages (verify distinct identity)"


def _are_mro_related_overrides(
    index: RepositoryQueryIndex,
    prof_a: _ScopeMotifProfile,
    prof_b: _ScopeMotifProfile,
) -> bool:
    if not prof_a.enclosing_cls or not prof_b.enclosing_cls:
        return False
    if prof_a.method_name != prof_b.method_name:
        return False
    if prof_a.enclosing_cls == prof_b.enclosing_cls:
        return True
    mro_a = index.c3_mro(prof_a.enclosing_cls)
    if prof_b.enclosing_cls in mro_a:
        return True
    mro_b = index.c3_mro(prof_b.enclosing_cls)
    return prof_a.enclosing_cls in mro_b


def _score_motif_pair(
    prof_a: _ScopeMotifProfile,
    prof_b: _ScopeMotifProfile,
    *,
    idf: Mapping[str, float],
    norm_a: float,
    norm_b: float,
    min_ops: int,
    distinctive_norm_sq: float,
) -> tuple[float, int]:
    """Compute blended IDF-cosine + ordered-bigram + gated-containment motif similarity.

    Containment credits only a contained side whose IDF mass reaches `distinctive_norm_sq`
    (the corpus median): a helper built from generic tensor ops is "contained" in every large
    orchestrator, which turned orchestrators into hubs that split genuine twins apart.
    """

    shared = prof_a.op_set & prof_b.op_set
    shared_count = len(shared)
    if shared_count < min_ops:
        return 0.0, shared_count
    dot = sum(idf[op] * idf[op] for op in shared)
    denom = norm_a * norm_b
    idf_cos = dot / denom if denom > 0.0 else 0.0

    shared_bg = len(prof_a.bigrams & prof_b.bigrams)
    union_bg = len(prof_a.bigrams | prof_b.bigrams)
    bg_dice = (2.0 * shared_bg) / (len(prof_a.bigrams) + len(prof_b.bigrams)) if union_bg else 0.0
    sym_score = 0.72 * idf_cos + 0.28 * bg_dice

    contain_score = 0.0
    min_set_len = min(len(prof_a.op_set), len(prof_b.op_set))
    smaller_norm_sq = min(norm_a * norm_a, norm_b * norm_b)
    if smaller_norm_sq < distinctive_norm_sq:
        return sym_score, shared_count
    if shared_count >= max(min_ops, 4) and shared_bg >= 2:
        if min_set_len > 0:
            idf_contain = dot / smaller_norm_sq if smaller_norm_sq > 0.0 else 0.0
            min_bg_len = min(len(prof_a.bigrams), len(prof_b.bigrams))
            bg_contain = shared_bg / min_bg_len if min_bg_len > 0 else 0.0
            contain_score = 0.85 * (0.72 * idf_contain + 0.28 * bg_contain)

    return max(sym_score, contain_score), shared_count


def _candidate_joins_seed_cluster(
    *,
    seed_neighbours: int,
    strong_edge: float,
    shares_sole_kernel: bool,
    min_similarity: float,
) -> bool:
    """A candidate joins a seed pair when it neighbours both seeds, holds a clearly
    strong edge to either, or is a sole in-loop co-caller of a kernel with either."""

    return (
        seed_neighbours >= 2
        or strong_edge >= min_similarity + 0.08
        or shares_sole_kernel
    )


def _find_parallel_motif_clusters(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    target_filter: str,
    min_ops: int,
    min_similarity: float,
    min_cluster: int,
    convergent_only: bool,
    edge_scope: type[_MotifEdgeScope],
) -> list[_MotifClusterRow]:
    """Track B: Phase-1 inverted-index IDF motif clustering + Phase-2 caller disambiguation."""

    profiles = _extract_scope_motifs(index, subtrees, min_ops=min_ops)
    n_scopes = len(profiles)
    if n_scopes < 2:
        return []

    df: Counter[str] = Counter()
    for prof in profiles:
        for op in prof.op_set:
            df[op] += 1

    idf: dict[str, float] = {
        op: math.log((n_scopes + 1.0) / (count + 1.0)) + 1.0
        for op, count in df.items()
    }
    norms = [
        math.sqrt(sum(idf[op] * idf[op] for op in prof.op_set))
        for prof in profiles
    ]
    distinctive_norm_sq = statistics.median(norm * norm for norm in norms)

    max_df = max(90, n_scopes // 8)
    postings: dict[str, list[int]] = defaultdict(list)
    for idx, prof in enumerate(profiles):
        for op in prof.op_set:
            if df[op] <= max_df or target_filter:
                postings[op].append(idx)

    callers_by_op: dict[str, list[int]] = defaultdict(list)
    for idx, prof in enumerate(profiles):
        for op in prof.op_set:
            callers_by_op[op].append(idx)
    sole_kernel_pairs = _sole_loop_kernel_pairs(index, profiles, callers_by_op)

    target_lower = target_filter.lower()
    target_indices: set[int] = set()
    if target_lower:
        for idx, prof in enumerate(profiles):
            if (
                prof.scope_fqn.lower().endswith(target_lower)
                or prof.method_name.lower() == target_lower
            ):
                target_indices.add(idx)

    # Candidate pairs sharing >= 2 non-ubiquitous ops (O(N) average, sub-quadratic).
    pair_shared_rare: Counter[tuple[int, int]] = Counter()
    for _op, scope_ids in postings.items():
        if len(scope_ids) < 2 or len(scope_ids) > max_df:
            continue
        if target_indices:
            hit_ids = [sid for sid in scope_ids if sid in target_indices]
            if not hit_ids:
                continue
            for sid_a in hit_ids:
                for sid_b in scope_ids:
                    if sid_a == sid_b:
                        continue
                    pair = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
                    pair_shared_rare[pair] += 1
        else:
            for pos_a in range(len(scope_ids)):
                sid_a = scope_ids[pos_a]
                for pos_b in range(pos_a + 1, len(scope_ids)):
                    pair_shared_rare[(sid_a, scope_ids[pos_b])] += 1

    for pair in sole_kernel_pairs:
        if not target_indices or target_indices.intersection(pair):
            pair_shared_rare.setdefault(pair, 0)

    scored_edges: list[_MotifEdge] = []
    adj: dict[int, dict[int, float]] = defaultdict(dict)
    for (idx_a, idx_b), rare_count in pair_shared_rare.items():
        sole_kernel = sole_kernel_pairs.get((idx_a, idx_b), "")
        if rare_count < 2 and not sole_kernel:
            continue
        prof_a = profiles[idx_a]
        prof_b = profiles[idx_b]
        if _are_mro_related_overrides(index, prof_a, prof_b):
            continue
        score, shared_cnt = _score_motif_pair(
            prof_a,
            prof_b,
            idf=idf,
            norm_a=norms[idx_a],
            norm_b=norms[idx_b],
            min_ops=min_ops,
            distinctive_norm_sq=distinctive_norm_sq,
        )
        edge = _MotifEdge(
            score=max(score, min_similarity) if sole_kernel else score,
            shared_count=shared_cnt,
            idx_a=idx_a,
            idx_b=idx_b,
            crosses_modules=prof_a.rel_file != prof_b.rel_file,
            sole_loop_kernel=sole_kernel,
        )
        if edge.score >= min_similarity and edge_scope.admits(edge):
            scored_edges.append(edge)
            adj[idx_a][idx_b] = edge.score
            adj[idx_b][idx_a] = edge.score

    if not scored_edges:
        return []

    scored_edges.sort(key=_MotifEdge.seed_order)
    assigned: set[int] = set()
    raw_clusters: list[tuple[float, list[int]]] = []
    for seed_edge in scored_edges:
        edge_score, seed_a, seed_b = seed_edge.score, seed_edge.idx_a, seed_edge.idx_b
        if seed_a in assigned or seed_b in assigned:
            continue
        members_idx = [seed_a, seed_b]
        assigned.add(seed_a)
        assigned.add(seed_b)
        candidates: Counter[int] = Counter()
        for m_idx in (seed_a, seed_b):
            for nbr, nbr_score in adj[m_idx].items():
                if nbr not in assigned and nbr_score >= min_similarity:
                    candidates[nbr] += 1
        for cand, _deg in sorted(
            candidates.items(),
            key=lambda kv: (
                -kv[1],
                -max(adj[kv[0]].get(seed_a, 0.0), adj[kv[0]].get(seed_b, 0.0)),
            ),
        ):
            if len(members_idx) >= _MAX_CLUSTER_MEMBERS:
                break
            if cand in assigned:
                continue
            strong_edge = max(adj[cand].get(seed_a, 0.0), adj[cand].get(seed_b, 0.0))
            shares_sole_kernel = any(
                (min(cand, seed), max(cand, seed)) in sole_kernel_pairs
                for seed in (seed_a, seed_b)
            )
            if _candidate_joins_seed_cluster(
                seed_neighbours=candidates[cand],
                strong_edge=strong_edge,
                shares_sole_kernel=shares_sole_kernel,
                min_similarity=min_similarity,
            ):
                members_idx.append(cand)
                assigned.add(cand)
        if len(members_idx) >= min_cluster:
            raw_clusters.append((edge_score, members_idx))

    clustered_scopes = frozenset(
        profiles[idx].scope_fqn
        for _score, m_indices in raw_clusters
        for idx in m_indices
    )
    callers_by_scope = StaticCallers.build(
        index, (DirectCallEdge, TypedReceiverEdge, SuperCallEdge)
    ).callers_by_scope(clustered_scopes)
    rows: list[_MotifClusterRow] = []
    for seed_score, member_indices in raw_clusters:
        member_profs = [profiles[idx] for idx in member_indices]
        relation_cls, relation_detail = _disambiguate_cluster_convergence(
            index, member_profs, callers_by_scope
        )
        if not relation_cls.included_under(convergent_only=convergent_only):
            continue
        # Ops present in at least ceil(len/2) members (or intersection for pairs).
        op_counts: Counter[str] = Counter()
        loop_op_counts: Counter[str] = Counter()
        for prof in member_profs:
            for op in prof.op_set:
                op_counts[op] += 1
            for lop in prof.loop_ops:
                loop_op_counts[lop] += 1
        quorum = max(2, (len(member_profs) + 1) // 2)
        shared_ops = tuple(
            op
            for op, cnt in sorted(
                ((o, c) for o, c in op_counts.items() if c >= quorum),
                key=lambda kv: (-kv[1], -idf.get(kv[0], 0.0), kv[0]),
            )[:12]
        )
        shared_loop_ops = tuple(
            sorted(op for op, cnt in loop_op_counts.items() if cnt >= quorum)[:8]
        )
        member_set = frozenset(member_indices)
        sole_loop_kernels = tuple(
            sorted(
                {
                    kernel
                    for pair, kernel in sole_kernel_pairs.items()
                    if member_set.issuperset(pair)
                }
            )
        )
        member_rows: list[tuple[str, str, tuple[str, ...]]] = []
        for prof in sorted(member_profs, key=lambda item: (item.rel_file, item.line)):
            c_list = tuple(
                sorted(
                    ".".join(c.split(".")[-2:])
                    for c in callers_by_scope.get(prof.scope_fqn, ())
                )[:3]
            )
            member_rows.append((prof.scope_fqn, f"{prof.rel_file}:{prof.line}", c_list))
        lead = member_profs[0]
        hint_targets: list[str] = []
        for prof in member_profs[:4]:
            label = (
                f"{prof.enclosing_cls.rsplit('.', 1)[-1]}.{prof.method_name}"
                if prof.enclosing_cls
                else prof.method_name
            )
            if label not in hint_targets:
                hint_targets.append(label)
        codemod_hint = SymbolQueryVerb.example_command(
            targets=tuple(hint_targets[:3]), root_override=str(index.root), source=True,
        )
        rows.append(
            _MotifClusterRow(
                location=f"{lead.rel_file}:{lead.line}",
                relation=relation_cls.label,
                relation_detail=relation_detail,
                is_convergent=relation_cls.included_under(convergent_only=True),
                score=round(seed_score, 2),
                member_count=len(member_profs),
                shared_ops=shared_ops,
                shared_loop_ops=shared_loop_ops,
                sole_loop_kernels=sole_loop_kernels,
                members=tuple(member_rows),
                codemod_hint=codemod_hint,
            )
        )

    rel_rank = {cls.label: cls.rank for cls in _ConvergenceRelation.__registry__.values()}
    rows.sort(
        key=lambda row: (
            rel_rank.get(row.relation, 9),
            -row.member_count,
            -row.score,
            -len(row.shared_ops),
            row.location,
        )
    )
    return rows


class ParallelPathsQueryVerb(_OptionalTargetQueryVerb):
    verb_name = "parallel-paths"
    help_text = (
        "Generic graph clusterer finding (A) unrooted parallel method contracts, "
        "(B) parallel call-op motif implementations disambiguated by caller hierarchy, "
        "and (C) one state role declared by several owners (classes, loose fields, closures)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help="Optional callable/method filter or repository root directory",
        )
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict scan to relative subtree prefix (repeatable)")
        parser.add_argument(
            "--min-ops",
            type=int,
            default=4,
            help="Minimum shared non-plumbing call ops per motif pair (default: 4)",
        )
        parser.add_argument(
            "--min-similarity",
            type=float,
            default=0.38,
            help="Minimum IDF-cosine / containment motif score in [0, 1] (default: 0.38)",
        )
        parser.add_argument(
            "--min-cluster",
            type=int,
            default=2,
            help="Minimum members per cluster (default: 2; Track A uses max(3, min_cluster) unless targeted)",
        )
        parser.add_argument(
            "--convergent-only",
            action="store_true",
            help="Suppress DISJOINT clusters and show only convergent-caller / sibling-stage clusters",
        )
        parser.add_argument(
            "--cross-module",
            dest="edge_scope",
            action="store_const",
            const=_CrossModuleEdgeScope,
            default=_AnyModuleEdgeScope,
            help="Track B: drop same-module motif edges so clusters only join copies living in different modules",
        )
        ResultLimit.add_argument(parser, default=20, what="Max clusters per section")
        parser.add_argument(
            "--diff-base",
            dest="diff_base",
            default="",
            metavar="REF",
            help=(
                "Report only clusters that gained a member since git REF: a new function joining a "
                "motif, or a new owner restating a state role (exit 1 when any appear)"
            ),
        )

    @classmethod
    def _findings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        target_filter: str,
        subtrees: tuple[str, ...],
    ) -> tuple[
        list[_ParallelMethodCluster],
        list[_MotifClusterRow],
        list[tuple[StateShapeCluster, tuple[StateSlotGroup, ...]]],
    ]:
        min_cluster = max(int(args.min_cluster), 2)
        return (
            _find_parallel_method_contracts(
                index, subtrees, target_filter=target_filter, min_cluster=min_cluster
            ),
            _find_parallel_motif_clusters(
                index,
                subtrees,
                target_filter=target_filter,
                min_ops=max(int(args.min_ops), 2),
                min_similarity=float(args.min_similarity),
                min_cluster=min_cluster,
                convergent_only=bool(args.convergent_only),
                edge_scope=args.edge_scope,
            ),
            find_state_shape_clusters(index, subtrees, target_filter=target_filter),
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        target_filter, _root = cls._split_target_and_root(args)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        min_ops = max(int(args.min_ops), 2)
        min_similarity = float(args.min_similarity)
        edge_scope: type[_MotifEdgeScope] = args.edge_scope
        limit = args.limit

        method_clusters, motif_clusters, state_clusters = cls._findings(
            index, args, target_filter, subtrees
        )
        new_keys: frozenset[str] = frozenset()
        if args.diff_base:
            with index.at_revision(args.diff_base) as base_index:
                base_a, base_b, base_c = cls._findings(
                    base_index, args, target_filter, subtrees
                )
            base_keys = frozenset(
                key
                for row in (*base_a, *base_b)
                for key in row.member_keys()
            ) | frozenset(group.key for _row, groups in base_c for group in groups)
            head_keys = frozenset(
                key for row in (*method_clusters, *motif_clusters) for key in row.member_keys()
            ) | frozenset(group.key for _row, groups in state_clusters for group in groups)
            new_keys = head_keys - base_keys
            method_clusters = [row for row in method_clusters if row.member_keys() & new_keys]
            motif_clusters = [row for row in motif_clusters if row.member_keys() & new_keys]
            state_clusters = [
                (row, groups)
                for row, groups in state_clusters
                if any(group.key in new_keys for group in groups)
            ]

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        target_note = f" filter={target_filter!r}" if target_filter else ""
        if args.diff_base:
            target_note += (
                f" since={args.diff_base} (only clusters that gained a member; + marks new members)"
            )
        convergent_count = sum(1 for row in motif_clusters if row.is_convergent)
        lines = [
            f"PARALLEL-PATHS root={index.root}{scope_note}{target_note}",
            (
                f"  summary: unrooted_method_contracts={len(method_clusters)} | "
                f"motif_clusters={len(motif_clusters)} (convergent={convergent_count}) | "
                f"state_shapes={len(state_clusters)} | "
                f"min_ops={min_ops} min_sim={min_similarity:.2f} edges={edge_scope.scope_name}"
            ),
        ]

        lines.append("")
        lines.append(
            f"[TRACK A] UNROOTED PARALLEL METHOD CONTRACTS ({len(method_clusters)}):"
        )
        shown_a = limit.take(method_clusters)
        for row in shown_a:
            sig = f"{row.method}({', '.join(row.params)})"
            consumers_note = (
                f" | consumers: {', '.join(row.shared_consumers)}"
                if row.shared_consumers
                else ""
            )
            lines.append(
                f"  {sig}  [{row.member_count} disjoint classes across {row.module_count} modules, "
                f"body_sim={row.avg_body_similarity:.2f}]{consumers_note}"
            )
            for cls_fqn, loc in row.members[:6]:
                mark = "+" if f"{cls_fqn}.{row.method}" in new_keys else "-"
                lines.append(f"    {mark} {cls_fqn} ({loc})")
            if len(row.members) > 6:
                lines.append(f"    ... +{len(row.members) - 6} more classes")
            lines.append(f"    Next: {row.codemod_hint}")
        lines.extend(limit.more(len(method_clusters), "  "))

        lines.append("")
        lines.append(
            f"[TRACK B] STRUCTURAL MOTIF CLUSTERS + CALL-GRAPH DISAMBIGUATION ({len(motif_clusters)}):"
        )
        shown_b = limit.take(motif_clusters)
        reach = SinkReach(_InterproceduralCallResolver(index), _AllSinkCategory, _DOWNSTREAM_DEPTH)
        downstream = {position: mrow.downstream_note(reach) for position, mrow in enumerate(shown_b)}
        for position, mrow in enumerate(shown_b):
            loop_tag = (
                f" [in-loop: {', '.join(mrow.shared_loop_ops[:5])}]"
                if mrow.shared_loop_ops
                else ""
            )
            lines.append(
                f"  [{mrow.relation}] ({mrow.relation_detail})  "
                f"members={mrow.member_count}  score={mrow.score:.2f}{loop_tag}"
            )
            lines.append(f"    shared ops: {', '.join(mrow.shared_ops)}")
            if mrow.sole_loop_kernels:
                lines.append(
                    f"    sole in-loop callers of: {', '.join(mrow.sole_loop_kernels[:5])}"
                )
            for scope_fqn, loc, callers in mrow.members:
                caller_str = f"  <- {', '.join(callers)}" if callers else ""
                mark = "+" if scope_fqn in new_keys else "-"
                lines.append(f"    {mark} {scope_fqn} ({loc}){caller_str}")
            lines.append(f"    {downstream[position]}")
            lines.append(f"    Next: {mrow.codemod_hint}")
        lines.extend(limit.more(len(motif_clusters), "  "))

        lines.append("")
        lines.append(
            f"[TRACK C] ONE STATE ROLE DECLARED BY SEVERAL OWNERS ({len(state_clusters)}):"
        )
        shown_c = limit.take(state_clusters)
        for state_row, groups in shown_c:
            lines.extend(state_row.slot_lines(groups, new_keys))
        lines.extend(limit.more(len(state_clusters), "  "))

        value_restatements = find_value_type_restatements(
            index, subtrees, target_filter=target_filter
        )
        lines.append("")
        lines.append(
            f"[TRACK C] LOOSE FIELDS RESTATING A DECLARED VALUE TYPE ({len(value_restatements)}):"
        )
        shown_v = limit.take(value_restatements)
        for value_row in shown_v:
            lines.extend(value_row.lines())

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "target_filter": target_filter,
                "diff_base": args.diff_base,
                "new_members": sorted(new_keys),
                "min_ops": min_ops,
                "min_similarity": min_similarity,
                "edge_scope": edge_scope.scope_name,
                "unrooted_method_contracts": [r.to_payload() for r in method_clusters],
                "motif_clusters": [
                    {**row.to_payload(), "downstream": downstream.get(position, "")}
                    for position, row in enumerate(motif_clusters)
                ],
                "state_shape_clusters": [row.to_payload() for row, _groups in state_clusters],
                "value_type_restatements": [row.to_payload() for row in value_restatements],
            },
            exit_code=int(bool(new_keys) and bool(args.diff_base)),
        )


# ---------------------------------------------------------------------------
# 15th verb: First-contact `nra query leverage` meta-command
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BypassLeaf(QueryPayload):
    leaf: str
    location: str
    bypasses: tuple[str, ...]


@dataclass(frozen=True)
class BypassRoot(QueryPayload):
    base: str
    leaves: tuple[BypassLeaf, ...]

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {"leaf_pairs": len(self.leaves)}


def _find_impl13_mro_bypasses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
) -> list[BypassRoot]:
    """Rank distinct roots while retaining every measured root/leaf bypass pair."""
    roots: list[BypassRoot] = []
    for cls_rec in index.classes_by_fqn.values():
        subclasses = index.all_subclasses(cls_rec.fqn)
        if len(subclasses) < 3:
            continue
        rows = MroQueryVerb._build_subclass_tree_rows(index, cls_rec.fqn, subclasses)
        leaves = []
        for sub, _depth, _parent, _desc, bypasses in rows:
            if not bypasses:
                continue
            rel = index.relpath(index.module_source_path(sub.owner_module))
            if subtrees and not matches_subtrees(rel, subtrees):
                continue
            leaves.append(BypassLeaf(sub.fqn, f"{rel}:{sub.start_line}", bypasses))
        if leaves:
            roots.append(BypassRoot(cls_rec.fqn, tuple(leaves)))
    roots.sort(key=lambda root: (-len(root.leaves), root.base))
    return roots


@dataclass(frozen=True)
class LargeModuleRow(QueryPayload):
    """One measured large module; its subtype owns the useful next action."""

    lines: int
    declarations: int
    module: str
    file: str
    scc_count: int
    class_names: tuple[str, ...]
    heading: ClassVar[str]

    def next_command(self, root: Path) -> str:
        return SliceQueryVerb.example_command(target=self.module, root_override=str(root), min_lines=40)

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {
            "class_count": len(self.class_names), "shape": type(self).__name__,
        }

    @staticmethod
    def measured(mod: QueryModuleRecord, rel_file: str, lines: int) -> LargeModuleRow:
        graph = ModuleDeclarationGraph.of(mod)
        values = (lines, sum(1 for sym in mod.symbols if "." not in sym.local_qualname),
                  mod.import_name, rel_file, len(graph.sccs), graph.class_names)
        if len(graph.sccs) > 1:
            return MultiSccModule(*values)
        if not graph.sccs:
            return NoSliceRootsModule(*values)
        if graph.class_names:
            return SingleSccClassModule(*values)
        return SingleSccModule(*values)


class MultiSccModule(LargeModuleRow):
    heading = "MULTI-SCC MODULES: slice candidates"


class SingleSccClassModule(LargeModuleRow):
    heading = "SINGLE-SCC CLASS MODULES: inspect the class family"

    def next_command(self, root: Path) -> str:
        return MroQueryVerb.example_command(targets=(self.class_names[0],), root_override=str(root))


class SingleSccModule(LargeModuleRow):
    heading = "SINGLE-SCC MODULES: no separate local declaration component"


class NoSliceRootsModule(LargeModuleRow):
    heading = "MODULES WITHOUT LOCAL SLICE ROOTS"


def _find_top_monoliths(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    min_lines: int,
) -> list[LargeModuleRow]:
    """Rank large modules and reuse slice's local graph to classify the next action."""
    ranked = []
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel_file, subtrees):
            continue
        max_line = max((sym.stop_line for sym in mod.symbols), default=0)
        if max_line >= min_lines:
            ranked.append(LargeModuleRow.measured(mod, rel_file, max_line))
    ranked.sort(key=lambda row: (-row.lines, -row.declarations, row.file))
    return ranked




class LeverageQueryVerb(SubtreeScoped, _RootOnlyQueryVerb):
    verb_name = "leverage"
    help_text = (
        "First-contact sub-second meta-query ranking highest blast-radius levers: "
        "adoption-matrix suitcases/by-hand wiring, parallel-paths, IMPL-13 bypasses, and monoliths"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict leverage report to relative subtree prefix (repeatable)")
        parser.add_argument(
            "--min-lines",
            type=int,
            default=400,
            help="Minimum line count for monolith candidates (default: 400)",
        )
        ResultLimit.add_argument(parser, default=8, what="Max items per lever section")

    @classmethod
    def execute_for_siblings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        return cls._execute(index, args, siblings=siblings)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        return cls._execute(index, args)

    @classmethod
    def _execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex] = (),
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        min_lines = max(int(args.min_lines), 100)
        limit = args.limit

        adopt_ns = argparse.Namespace(
            root=str(index.root),
            consumer_subtrees=list(subtrees),
            capabilities="*Capability,*Policy,*Mixin,*Controller",
            consumer_bases=[],
            consumer_entries=[],
            hops=2,
            html_path="",
            limit=limit.or_first(40),
        )
        adopt_snap = AdoptionMatrixQueryVerb.analyze(index, adopt_ns, siblings=siblings)
        zero_caller_list = adopt_snap.zero_caller_rows
        hand_wired_list = adopt_snap.hand_wired_rows

        method_clusters = _find_parallel_method_contracts(
            index,
            subtrees,
            target_filter="",
            min_cluster=3,
            siblings=siblings,
        )
        motif_clusters = _find_parallel_motif_clusters(
            index,
            subtrees,
            target_filter="",
            min_ops=4,
            min_similarity=0.40,
            min_cluster=2,
            convergent_only=True,
            edge_scope=_AnyModuleEdgeScope,
        )
        bypasses = _find_impl13_mro_bypasses(index, subtrees)
        monoliths = _find_top_monoliths(index, subtrees, min_lines=min_lines)

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        siblings_note = f" | with_siblings={len(siblings)}" if siblings else ""
        ext_abc_note = (
            f" | external_abc_overrides_excluded={adopt_snap.external_abc_excluded_count}"
            if adopt_snap.external_abc_excluded_count
            else ""
        )
        lines = [
            f"LEVERAGE REPORT root={index.root}{scope_note} ({len(index.modules)} modules){siblings_note}",
            (
                f"  summary: by_hand_capabilities={len(hand_wired_list)} | "
                f"zero_caller_suitcases={len(zero_caller_list)} | "
                f"unrooted_contracts={len(method_clusters)} | "
                f"convergent_motifs={len(motif_clusters)} | "
                f"impl13_roots={len(bypasses)} | impl13_leaf_pairs={sum(len(root.leaves) for root in bypasses)} | "
                f"monoliths(>={min_lines}L)={len(monoliths)}{ext_abc_note}"
            ),
        ]

        shown = limit.or_first(1000)
        lines.append("")
        lines.append(
            f"1. CAPABILITY BY-HAND WIRING & SUITCASES "
            f"(by_hand={len(hand_wired_list)}, zero_callers={len(zero_caller_list)}):"
        )
        for cell_row in shown.take(hand_wired_list):
            lines.append(
                f"  [by-hand] {cell_row.capability} ({cell_row.location})  "
                f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                f"by_hand=[{', '.join(cell_row.hand_wired_units)}]"
            )
            lines.extend(f"      {site.text}" for site in cell_row.hand_sites)
        for zero_row in shown.take(zero_caller_list):
            ext_note = (
                f"  [unresolved external base: {', '.join(zero_row.unresolved_external_bases)} — pass --with to check ABC contract]"
                if zero_row.unresolved_external_bases
                else ""
            )
            lines.append(
                f"  [suitcase] {zero_row.capability}.{zero_row.method} "
                f"({zero_row.location}, subclasses={zero_row.subclass_count}){ext_note}"
            )
        lines.append("  Next: " + AdoptionMatrixQueryVerb.example_command(
            root_override=str(index.root), consumer_subtrees=','.join(subtrees) if subtrees else (),
        ))

        lines.append("")
        lines.append(
            f"2. PARALLEL UNROOTED CONTRACTS & CONVERGENT MOTIFS "
            f"(contracts={len(method_clusters)}, motifs={len(motif_clusters)}):"
        )
        for row in shown.take(method_clusters):
            sig = f"{row.method}({', '.join(row.params)})"
            lines.append(
                f"  [contract] {sig}  ({row.member_count} disjoint classes, {row.module_count} modules) "
                f"-> {row.codemod_hint}"
            )
        for mrow in shown.take(motif_clusters):
            members_preview = ", ".join(m[0].rsplit(".", 1)[-1] for m in mrow.members[:4])
            lines.append(
                f"  [motif {mrow.score:.2f} {mrow.relation}] {members_preview}  "
                f"ops=[{', '.join(mrow.shared_ops[:6])}]"
            )
        lines.append("  Next: " + ParallelPathsQueryVerb.example_command(
            root_override=str(index.root), in_subtrees=tuple(args.in_subtrees),
        ))

        lines.append("")
        leaf_pairs = sum(len(root.leaves) for root in bypasses)
        lines.append(f"3. IMPL-13 MRO SPECIALIZATION BYPASSES ({len(bypasses)} roots, {leaf_pairs} leaf pairs):")
        for root in shown.take(bypasses):
            examples = ", ".join(leaf.leaf for leaf in root.leaves[:3])
            lines.append(f"  {root.base}: {len(root.leaves)} leaf pairs; examples=[{examples}]")
        if bypasses:
            lines.append("  Next: " + MroQueryVerb.example_command(
                targets=(bypasses[0].base,), root_override=str(index.root),
            ))

        module_groups: dict[type[LargeModuleRow], list[LargeModuleRow]] = {}
        for monolith in monoliths:
            module_groups.setdefault(type(monolith), []).append(monolith)
        lines.append("")
        lines.append(f"4. LARGE MODULES >= {min_lines}L ({len(monoliths)}):")
        for shape, members in module_groups.items():
            lines.append(f"  {shape.heading} ({len(members)}):")
            for monolith in shown.take(members):
                lines.append(f"    {monolith.lines:5d}L ({monolith.declarations:3d} decls, {monolith.scc_count} SCCs, {len(monolith.class_names)} classes) {monolith.file}")
            lines.append(f"    Next: {members[0].next_command(index.root)}")
        lines.append("")
        lines.append(
            "5. FULL AUTOMATED ACTION FRONTIER: use the synthesis-plan mode in the main CLI help."
        )

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "with_siblings": [str(sibling.root) for sibling in siblings],
                "external_abc_overrides_excluded": adopt_snap.external_abc_excluded_count,
                "min_lines": min_lines,
                "hand_wired_capabilities": [r.to_payload() for r in shown.take(hand_wired_list)],
                "zero_caller_suitcases": [r.to_payload() for r in shown.take(zero_caller_list)],
                "unrooted_contracts": [r.to_payload() for r in shown.take(method_clusters)],
                "convergent_motifs": [r.to_payload() for r in shown.take(motif_clusters)],
                "impl13_bypasses": {
                    "root_count": len(bypasses),
                    "leaf_pairs": leaf_pairs,
                    "roots": [root.to_payload() for root in shown.take(bypasses)],
                },
                "monoliths": [row.to_payload() for row in shown.take(monoliths)],
                "monolith_shapes": {shape.__name__: len(members) for shape, members in module_groups.items()},
            },
        )
