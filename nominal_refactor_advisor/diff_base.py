"""Compare NRA findings on changed Python files against a git base ref."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import sys
import time
from typing import ClassVar, cast


from nominal_refactor_advisor.query_stale_references import (
    DeletedMemberRead,
    StaleReferences,
)
from nominal_refactor_advisor.query_summary_cache import CapturedSourceQuerySource
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.heavy_run_messages import (
    detector_suite_semantic_identity,
    type_checker_semantic_identity,
)
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.submission_inputs import (
    _GIT_TOPLEVEL_ARGS,
    DiffInvocation,
    DiffInputSelection,
    SubmittedSourceCorpus,
    _GitPythonDiffChanges,
    _git_show_batch,
    _run_git,
)
from nominal_refactor_advisor.planner import build_refactor_plans
from nominal_refactor_advisor.detectors._near_duplicate_sibling_template import (
    TemplateBlockRecord,
)
from nominal_refactor_advisor.detectors._orphaned_noop_hook import _no_op
from nominal_refactor_advisor.refactor_frontier import (
    RefactorPlanFrontier,
    codemod_detector_ids,
)
from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    ModuleSnapshotAnalysisCacheIdentity,
    analyze_detector_types,
    analyze_modules_with_cache,
    default_detector_types_for_analysis,
    parse_python_module_roots,
    sort,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleSet,
    ParsedModuleSourceProjection,
    PythonModuleInputs,
    ScanCache,
    _replace_atomically,
    collect_family_items,
    release_process_heap_pages,
)
from nominal_refactor_advisor.detectors._near_duplicate_sibling_template import (
    NearDuplicateTemplateModuleFamily,
)
from nominal_refactor_advisor.cache_paths import ParseCacheDirectory
from nominal_refactor_advisor.class_overlap import top_subpackage
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.cache_checkout import (
    checkout_relative_path,
    relative_posix_path,
)
from nominal_refactor_advisor.diff_base_reuse import (
    DiffCommitBaselineKey,
    DiffRootBaselineKey,
    carry_forward_pure_compact_detector_findings,
    relative_module_sources_digest,
)
from nominal_refactor_advisor.resident_store import (
    ExecutionWorkingDirectory,
    ResidentRepoStore,
)
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.foreign_family import ClassDefinition, FunctionDefinition
from nominal_refactor_advisor.diff_report_inputs import (
    DiffInputReceipt,
    DiffReportContext,
    DiffSourceInput,
    ReportEnvironment,
)
from nominal_refactor_advisor.result_reuse import ResultReuse, ReuseKey
from nominal_refactor_advisor.finding_fix import FixAnchor
from nominal_refactor_advisor.fork_point_types import ForkPointIdentity, ForkPointKey
from nominal_refactor_advisor.new_type_errors import start_type_errors_written
from nominal_refactor_advisor.type_checker_session import SourceTexts
from nominal_refactor_advisor.remembered_facts import remembered_facts_written
from nominal_refactor_advisor.spelled_locations import spelled_locations_written
from nominal_refactor_advisor.repeated_measurement import repeated_measurements_written
from nominal_refactor_advisor.string_identity import string_identity_written
from nominal_refactor_advisor.unresolved_names import unresolved_names_written
from nominal_refactor_advisor.import_cycle_cuts import (
    TopLevelImportEdge,
    collect_module_lightweight_declarations,
    collect_top_level_import_edges,
    rank_cycle_ring_cut_edges,
)
from nominal_refactor_advisor.installed_ancestry import (
    InstalledAncestry,
    installed_external_ancestry,
)
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph
from nominal_refactor_advisor.type_widening_gate import TypeWideningRecord, collect_type_widening_records
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.subgraph_leverage import (
    CleanSiblingCluster,
    CoRelocationCluster,
    SeamGrowthComparison,
    TransitiveTaintReport,
    compute_co_relocation_clusters,
    compute_proactive_stratum_nudges,
    compute_seam_growth_comparisons,
    partition_partial_class_survivors,
)
from nominal_refactor_advisor.diff_report_grouping import (
    format_compact_new_summary,
    format_grouped_type_errors,
    group_type_and_name_cascades,
    partition_new_findings,
)
from nominal_refactor_advisor.diff_compression_gate import (
    StatementBlockWalker as _StatementBlockWalker,
    CrossRepoProdNetLoc,
    GeneralizationTaxRecord,
    ThinLeafCreationRecord,
    compute_cross_repo_prod_net_loc,
    detect_generalization_tax,
    AutoFixPlanCoverage,
    ChangedCodeSizeDelta,
    CodeSizeDelta,
    CompressionGateVerdict,
    UncompressedHierarchySplitRecord,
    YieldGateVerdict,
    compute_changed_code_size_delta,
    detect_uncompressed_hierarchy_split,
    certify_nominal_composition_compression,
    evaluate_compression_gate,
    evaluate_yield_gate,
    is_low_leverage_micro_finding,
)
from nominal_refactor_advisor.query_ast_probes import (
    _bare_name_id,
    _constant_str_values,
)
from nominal_refactor_advisor.query_index import (
    QueryIndexIdentity,
    QueryRetentionPolicy,
    RepositoryQueryIndex,
)
from nominal_refactor_advisor.query_records import ReadAccess, WriteAccess
from nominal_refactor_advisor.query_verbs.construction_protocols import (
    SkippedSetupCall,
    construction_protocols,
)
from nominal_refactor_advisor.taxonomy import (
    CapabilityTag,
    ObservationTag,
)
from nominal_refactor_advisor.ast_projection import ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.class_index import CompactRepositoryPublicExposureIndex
from nominal_refactor_advisor.detectors._sibling_family_duplication import (
    find_parallel_unrooted_peers,
    repeated_sibling_methods_for_base,
)
from nominal_refactor_advisor.diff_base_reuse import DiffRootBaselineKey
from nominal_refactor_advisor.worker_plan import NraHostProcesses
from typing import cast
import pickle


_DIFF_BASE_FULL_GC_RSS_FLOOR_KIB = 960 * 1024
_DIFF_BASE_FULL_GC_GROWTH_KIB = 64 * 1024
_DIFF_BASE_FULL_GC_EMERGENCY_RSS_KIB = 1400 * 1024
_LAST_DIFF_BASE_FULL_GC_RSS_KIB = 0


def _reclaim_diff_base_memory() -> None:
    """Reclaim transient diff-base objects without redundant back-to-back gen-2 GC sweeps."""

    global _LAST_DIFF_BASE_FULL_GC_RSS_KIB
    rss_kib = NraHostProcesses.current_rss_kib()
    should_full_gc = (
        rss_kib == 0
        or rss_kib >= _DIFF_BASE_FULL_GC_EMERGENCY_RSS_KIB
        or (
            rss_kib >= _DIFF_BASE_FULL_GC_RSS_FLOOR_KIB
            and (
                _LAST_DIFF_BASE_FULL_GC_RSS_KIB == 0
                or rss_kib - _LAST_DIFF_BASE_FULL_GC_RSS_KIB
                >= _DIFF_BASE_FULL_GC_GROWTH_KIB
            )
        )
    )
    if should_full_gc:
        gc.collect()
        post_rss_kib = NraHostProcesses.current_rss_kib()
        _LAST_DIFF_BASE_FULL_GC_RSS_KIB = post_rss_kib or rss_kib
    else:
        gc.collect(1)
    release_process_heap_pages()


def _relative_posix(path_text: str, root: Path) -> str:
    return relative_posix_path(path_text, root)


def _normalize_finding_paths(
    finding: RefactorFinding,
    root: Path,
) -> RefactorFinding:
    return finding.with_normalized_paths(
        lambda path_text: _relative_posix(path_text, root)
    )


def _finding_delta_key(finding: RefactorFinding) -> tuple[str, ...]:
    return finding.metrics.diff_delta_key(finding)


def _classify_matched_finding(
    finding: RefactorFinding,
    base_finding: RefactorFinding,
    changed_files: frozenset[str],
) -> tuple[bool, RefactorFinding]:
    """Promote a matched finding to NEW if its metrics OR its site/file blast radius grew."""

    if finding.metrics.regressed_against(base_finding.metrics):
        return True, finding.metrics.focus_diff_regression(
            finding,
            base_finding,
            changed_files,
        )
    head_sites = len(finding.evidence)
    base_sites = len(base_finding.evidence)
    head_files = len({loc.file_path for loc in finding.evidence})
    base_files = len({loc.file_path for loc in base_finding.evidence})
    if head_sites > base_sites or head_files > base_files:
        delta_tag = (
            f"[blast radius grew in diff: {base_sites}->{head_sites} site(s), "
            f"{base_files}->{head_files} file(s)]"
        )
        return True, replace(finding, summary=f"{delta_tag} {finding.summary}")
    return False, finding




def _import_only_changed_files(
    head_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_lines_by_file: Mapping[str, frozenset[int]],
    whole_files: frozenset[str],
) -> frozenset[str]:
    """Normalized repo-relative paths whose diff lines fall entirely inside import statements."""
    result: set[str] = set()
    for module in head_modules:
        rel_path = relative_posix_path(module.resolved_file_path, repo_root)
        if rel_path in whole_files:
            continue
        changed_lines = changed_lines_by_file.get(rel_path)
        if not changed_lines:
            continue
        import_lines: set[int] = set()
        for node in ast.walk(module.module):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                start = getattr(node, "lineno", 0)
                end = getattr(node, "end_lineno", start) or start
                import_lines.update(range(start, end + 1))
        if changed_lines <= import_lines:
            result.add(rel_path)
    return frozenset(result)


def _ast_node_digest(node: ast.AST) -> str:
    return hashlib.blake2s(
        ast.dump(node, include_attributes=False).encode("utf-8"),
        digest_size=16,
    ).hexdigest()


def _class_header_digest(node: ast.ClassDef) -> str:
    header = ast.ClassDef(
        name=node.name,
        bases=node.bases,
        keywords=node.keywords,
        body=[],
        decorator_list=node.decorator_list,
        type_params=node.type_params,
    )
    return _ast_node_digest(header)


type _MethodAst = ast.FunctionDef | ast.AsyncFunctionDef


class _DirectMethodNodeProbe(ShallowAstNodeProbe):
    """Collect direct method AST nodes of one class body without descending into nested classes."""

    def __init__(self) -> None:
        self.methods: dict[str, _MethodAst] = {}

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.methods[node.name] = node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.methods[node.name] = node


class _TopLevelDeclCollector(ast.NodeVisitor):
    """Collect top-level class and function AST nodes so digests run lazily only on relocation candidates."""

    def __init__(self) -> None:
        self.classes: dict[str, tuple[ast.ClassDef, dict[str, _MethodAst]]] = {}
        self.functions: dict[str, _MethodAst] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        probe = _DirectMethodNodeProbe()
        for stmt in node.body:
            probe.visit(stmt)
        self.classes[node.name] = (node, probe.methods)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions[node.name] = node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.functions[node.name] = node


def _collect_top_level_decls(
    module: ParsedModule,
) -> tuple[dict[str, tuple[ast.ClassDef, dict[str, _MethodAst]]], dict[str, _MethodAst]]:
    collector = _TopLevelDeclCollector()
    for stmt in module.module.body:
        collector.visit(stmt)
    return collector.classes, collector.functions


@dataclass(frozen=True)
class _RelocatedSymbols:
    """Top-level declarations carved or moved across modules in the diff."""

    head_to_base_fqns: Mapping[str, str]
    relocated_classes: frozenset[str]
    verbatim_classes: frozenset[str]
    verbatim_methods: frozenset[tuple[str, str]]
    verbatim_base_header_classes: frozenset[str]
    contributor_rel_paths_by_head_rel: Mapping[str, frozenset[str]]
    contributor_modules_by_head_module: Mapping[str, frozenset[str]]

    @classmethod
    def empty(cls) -> _RelocatedSymbols:
        return cls(
            head_to_base_fqns={},
            relocated_classes=frozenset(),
            verbatim_classes=frozenset(),
            verbatim_methods=frozenset(),
            verbatim_base_header_classes=frozenset(),
            contributor_rel_paths_by_head_rel={},
            contributor_modules_by_head_module={},
        )

    @classmethod
    def from_modules(
        cls,
        head_modules: ParsedModuleSet,
        base_modules: ParsedModuleSet,
        *,
        repo_root: Path,
        changed_files: frozenset[str],
    ) -> _RelocatedSymbols:
        if not changed_files:
            return cls.empty()
        base_classes_by_mod: dict[str, tuple[str, dict[str, tuple[ast.ClassDef, dict[str, _MethodAst]]]]] = {}
        base_funcs_by_mod: dict[str, tuple[str, dict[str, _MethodAst]]] = {}
        for mod in base_modules:
            rel = _relative_posix(mod.resolved_file_path, repo_root)
            if rel in changed_files:
                classes, funcs = _collect_top_level_decls(mod)
                base_classes_by_mod[mod.module_name] = (rel, classes)
                base_funcs_by_mod[mod.module_name] = (rel, funcs)
        head_classes_by_mod: dict[str, tuple[str, dict[str, tuple[ast.ClassDef, dict[str, _MethodAst]]]]] = {}
        head_funcs_by_mod: dict[str, tuple[str, dict[str, _MethodAst]]] = {}
        for mod in head_modules:
            rel = _relative_posix(mod.resolved_file_path, repo_root)
            if rel in changed_files:
                classes, funcs = _collect_top_level_decls(mod)
                head_classes_by_mod[mod.module_name] = (rel, classes)
                head_funcs_by_mod[mod.module_name] = (rel, funcs)

        removed_classes: dict[
            str, list[tuple[str, str, ast.ClassDef, dict[str, _MethodAst]]]
        ] = defaultdict(list)
        for mod_name, (rel, classes) in base_classes_by_mod.items():
            head_cls = head_classes_by_mod.get(mod_name, ("", {}))[1]
            for name, (cls_node, methods) in classes.items():
                if name not in head_cls:
                    removed_classes[name].append((mod_name, rel, cls_node, methods))

        removed_funcs: dict[str, list[tuple[str, str, _MethodAst]]] = defaultdict(list)
        for mod_name, (rel, funcs) in base_funcs_by_mod.items():
            head_fn = head_funcs_by_mod.get(mod_name, ("", {}))[1]
            for name, fn_node in funcs.items():
                if name not in head_fn:
                    removed_funcs[name].append((mod_name, rel, fn_node))

        if not removed_classes and not removed_funcs:
            return cls.empty()

        node_digests: dict[int, str] = {}
        header_digests: dict[int, str] = {}

        def _digest(node: ast.AST) -> str:
            key = id(node)
            cached = node_digests.get(key)
            if cached is None:
                cached = _ast_node_digest(node)
                node_digests[key] = cached
            return cached

        def _header_digest(node: ast.ClassDef) -> str:
            key = id(node)
            cached = header_digests.get(key)
            if cached is None:
                cached = _class_header_digest(node)
                header_digests[key] = cached
            return cached

        head_to_base_fqns: dict[str, str] = {}
        relocated_classes: set[str] = set()
        verbatim_classes: set[str] = set()
        verbatim_methods: set[tuple[str, str]] = set()
        verbatim_base_header_classes: set[str] = set()
        contrib_rel: dict[str, set[str]] = defaultdict(set)
        contrib_mod: dict[str, set[str]] = defaultdict(set)

        removed_method_nodes: dict[str, list[_MethodAst]] = defaultdict(list)
        for items in removed_classes.values():
            for _mod_name, _rel, _cls_node, methods in items:
                for m_name, m_node in methods.items():
                    removed_method_nodes[m_name].append(m_node)
        removed_method_digests: dict[str, set[str]] = {}

        for head_mod, (head_rel, classes) in head_classes_by_mod.items():
            base_cls = base_classes_by_mod.get(head_mod, ("", {}))[1]
            for name, (head_cls_node, head_methods) in classes.items():
                if name in base_cls:
                    base_methods_existing = base_cls[name][1]
                    head_fqn = f"{head_mod}.{name}"
                    for m_name, m_node in head_methods.items():
                        if m_name not in base_methods_existing and m_name in removed_method_nodes:
                            digests = removed_method_digests.get(m_name)
                            if digests is None:
                                digests = {_digest(node) for node in removed_method_nodes[m_name]}
                                removed_method_digests[m_name] = digests
                            if _digest(m_node) in digests:
                                verbatim_methods.add((head_fqn, m_name))
                    continue
                candidates = [
                    item for item in removed_classes.get(name, ()) if item[0] != head_mod
                ]
                if not candidates:
                    continue
                head_digest = _digest(head_cls_node)
                exact = [item for item in candidates if _digest(item[2]) == head_digest]
                if exact:
                    matched = exact[0]
                    is_verbatim = True
                elif len(candidates) == 1:
                    matched = candidates[0]
                    is_verbatim = False
                else:
                    continue
                base_mod, base_rel, base_cls_node, base_methods = matched
                head_fqn = f"{head_mod}.{name}"
                head_to_base_fqns[head_fqn] = f"{base_mod}.{name}"
                contrib_rel[head_rel].add(base_rel)
                contrib_mod[head_mod].add(base_mod)
                relocated_classes.add(head_fqn)
                if is_verbatim:
                    verbatim_classes.add(head_fqn)
                    verbatim_base_header_classes.add(head_fqn)
                else:
                    if _header_digest(head_cls_node) == _header_digest(base_cls_node):
                        verbatim_base_header_classes.add(head_fqn)
                    for m_name, m_node in head_methods.items():
                        base_m = base_methods.get(m_name)
                        if base_m is not None and _digest(base_m) == _digest(m_node):
                            verbatim_methods.add((head_fqn, m_name))

        for head_mod, (head_rel, funcs) in head_funcs_by_mod.items():
            base_fn = base_funcs_by_mod.get(head_mod, ("", {}))[1]
            for name, head_fn_node in funcs.items():
                if name in base_fn:
                    continue
                fn_candidates = [
                    item for item in removed_funcs.get(name, ()) if item[0] != head_mod
                ]
                if not fn_candidates:
                    continue
                head_digest = _digest(head_fn_node)
                fn_exact = [item for item in fn_candidates if _digest(item[2]) == head_digest]
                if fn_exact:
                    base_mod, base_rel, _ = fn_exact[0]
                elif len(fn_candidates) == 1:
                    base_mod, base_rel, _ = fn_candidates[0]
                else:
                    continue
                head_to_base_fqns[f"{head_mod}.{name}"] = f"{base_mod}.{name}"
                contrib_rel[head_rel].add(base_rel)
                contrib_mod[head_mod].add(base_mod)

        return cls(
            head_to_base_fqns=head_to_base_fqns,
            relocated_classes=frozenset(relocated_classes),
            verbatim_classes=frozenset(verbatim_classes),
            verbatim_methods=frozenset(verbatim_methods),
            verbatim_base_header_classes=frozenset(verbatim_base_header_classes),
            contributor_rel_paths_by_head_rel={
                k: frozenset(v) for k, v in contrib_rel.items()
            },
            contributor_modules_by_head_module={
                k: frozenset(v) for k, v in contrib_mod.items()
            },
        )

    def candidate_base_delta_keys(
        self,
        finding: RefactorFinding,
        head_key: tuple[str, ...],
    ) -> tuple[tuple[str, ...], ...]:
        """Rewrite a head finding's delta key back to contributor base symbol/file/module keys."""
        candidates: list[tuple[str, ...]] = []
        if self.head_to_base_fqns:
            rewritten_fqn = tuple(
                self._rewrite_fqns(part) for part in head_key
            )
            if rewritten_fqn != head_key:
                candidates.append(rewritten_fqn)
        primary = finding.primary_evidence
        if primary is not None:
            contrib_rels = self.contributor_rel_paths_by_head_rel.get(primary.file_path)
            if contrib_rels:
                head_mod = self._module_for_key(head_key)
                contrib_mods = (
                    self.contributor_modules_by_head_module.get(head_mod, frozenset())
                    if head_mod
                    else frozenset()
                )
                for base_rel in sorted(contrib_rels):
                    rel_replaced = tuple(
                        base_rel if part == primary.file_path else part
                        for part in head_key
                    )
                    if rel_replaced != head_key:
                        candidates.append(rel_replaced)
                    for base_mod in sorted(contrib_mods):
                        both_replaced = tuple(
                            base_rel
                            if part == primary.file_path
                            else (base_mod if part == head_mod else part)
                            for part in head_key
                        )
                        if both_replaced != head_key:
                            candidates.append(both_replaced)
        return tuple(dict.fromkeys(candidates))

    def _rewrite_fqns(self, text: str) -> str:
        updated = text
        for new_fqn, old_fqn in sorted(
            self.head_to_base_fqns.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if new_fqn in updated:
                updated = updated.replace(new_fqn, old_fqn)
        return updated

    def _module_for_key(self, key: tuple[str, ...]) -> str:
        for part in key:
            if part in self.contributor_modules_by_head_module:
                return part
        return ""

    def candidate_evidence_keys(
        self, file_path: str, symbol: str
    ) -> tuple[tuple[str, str], ...]:
        candidates: list[tuple[str, str]] = [(file_path, symbol)]
        rewritten_sym = self._rewrite_fqns(symbol)
        if rewritten_sym != symbol:
            candidates.append((file_path, rewritten_sym))
        for base_rel in sorted(
            self.contributor_rel_paths_by_head_rel.get(file_path, frozenset())
        ):
            candidates.append((base_rel, symbol))
            if rewritten_sym != symbol:
                candidates.append((base_rel, rewritten_sym))
        return tuple(dict.fromkeys(candidates))


def _identity_evidence_key(
    file_path: str, symbol: str
) -> tuple[tuple[str, str], ...]:
    return ((file_path, symbol),)


def _finding_evidence_counter(finding: RefactorFinding) -> Counter[tuple[str, str]]:
    return Counter(
        (loc.file_path, loc.symbol)
        for loc in finding.evidence
        if loc.file_path or loc.symbol
    )


def _record_matched_base_evidence(
    base_remaining_ev: dict[int, Counter[tuple[str, str]]],
    base_index: int,
    head_finding: RefactorFinding,
    resolve_keys: Callable[[str, str], tuple[tuple[str, str], ...]],
) -> None:
    rem = base_remaining_ev.get(base_index)
    if not rem:
        return
    for (fp, sym), count in _finding_evidence_counter(head_finding).items():
        left = count
        for cand in resolve_keys(fp, sym):
            avail = rem.get(cand, 0)
            if avail <= 0:
                continue
            take = min(avail, left)
            rem[cand] -= take
            if rem[cand] <= 0:
                del rem[cand]
            left -= take
            if left == 0:
                break


def _consume_reparented_hollow_leaves(
    finding: RefactorFinding,
    ordered_candidates: Sequence[int],
    base_remaining_ev: dict[int, Counter[tuple[str, str]]],
    resolve_keys: Callable[[str, str], tuple[tuple[str, str], ...]],
) -> tuple[int, ...] | None:
    """Match every hollow leaf of a newly factored parent 1-to-1 against unconsumed baseline leaves."""
    if finding.pattern_id is not PatternId.HORIZONTAL_SUBCLASS_EXPLOSION:
        return None
    leaf_ev = Counter(
        (ev.file_path, ev.symbol) for ev in finding.evidence[1:] if ev.symbol
    )
    if not leaf_ev:
        return None
    staged: dict[int, Counter[tuple[str, str]]] = {}
    used_indices: list[int] = []
    for (fp, sym), needed in leaf_ev.items():
        left = needed
        candidates = resolve_keys(fp, sym)
        for base_index in ordered_candidates:
            rem = staged.get(base_index)
            if rem is None:
                orig = base_remaining_ev.get(base_index)
                if not orig:
                    continue
                rem = Counter(orig)
                staged[base_index] = rem
            for cand in candidates:
                avail = rem.get(cand, 0)
                if avail <= 0:
                    continue
                take = min(avail, left)
                rem[cand] -= take
                if rem[cand] <= 0:
                    del rem[cand]
                left -= take
                if base_index not in used_indices:
                    used_indices.append(base_index)
                if left == 0:
                    break
            if left == 0:
                break
        if left > 0:
            return None
    for base_index, rem in staged.items():
        base_remaining_ev[base_index] = rem
    return tuple(used_indices)


def _match_evidence_subset(
    head_ev: Counter[tuple[str, str]],
    base_ev: Counter[tuple[str, str]],
    resolve_keys: Callable[[str, str], tuple[tuple[str, str], ...]],
) -> Counter[tuple[str, str]] | None:
    if not head_ev or not base_ev:
        return None
    if not all(sym for _fp, sym in head_ev):
        return None
    remaining = Counter(base_ev)
    consumed: Counter[tuple[str, str]] = Counter()
    for (fp, sym), needed in head_ev.items():
        left = needed
        for cand in resolve_keys(fp, sym):
            avail = remaining.get(cand, 0)
            if avail <= 0:
                continue
            take = min(avail, left)
            remaining[cand] -= take
            consumed[cand] += take
            left -= take
            if left == 0:
                break
        if left > 0:
            return None
    return consumed


def _diff_normalized_findings(
    head_findings: Sequence[RefactorFinding],
    base_findings: Sequence[RefactorFinding],
    *,
    changed_files: frozenset[str] = frozenset(),
    relocated: _RelocatedSymbols | None = None,
) -> tuple[
    tuple[RefactorFinding, ...],
    tuple[RefactorFinding, ...],
    tuple[RefactorFinding, ...],
]:
    resolve_evidence_keys: Callable[[str, str], tuple[tuple[str, str], ...]] = (
        relocated.candidate_evidence_keys
        if relocated is not None
        else _identity_evidence_key
    )
    base_by_key: dict[tuple[str, ...], deque[tuple[int, RefactorFinding]]] = defaultdict(
        deque
    )
    base_remaining_ev: dict[int, Counter[tuple[str, str]]] = {}
    base_indices_by_detector: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, finding in enumerate(base_findings):
        base_by_key[_finding_delta_key(finding)].append((index, finding))
        base_remaining_ev[index] = _finding_evidence_counter(finding)
        base_indices_by_detector[(finding.detector_id, finding.pattern_id.value)].append(
            index
        )

    new_findings: list[RefactorFinding] = []
    unmatched_head: list[RefactorFinding] = []
    consumed_base_indices: set[int] = set()
    unchanged_findings: list[RefactorFinding] = []
    for finding in head_findings:
        bucket = base_by_key.get(_finding_delta_key(finding))
        if bucket:
            base_index, base_finding = bucket.popleft()
            consumed_base_indices.add(base_index)
            _record_matched_base_evidence(
                base_remaining_ev, base_index, finding, resolve_evidence_keys
            )
            regressed, classified = _classify_matched_finding(
                finding, base_finding, changed_files
            )
            if regressed:
                new_findings.append(classified)
            else:
                unchanged_findings.append(classified)
        else:
            unmatched_head.append(finding)

    remaining_base_by_reloc: dict[
        tuple[str, ...], deque[tuple[int, RefactorFinding]]
    ] = defaultdict(deque)
    for index, base_finding in enumerate(base_findings):
        if index in consumed_base_indices:
            continue
        reloc_key = base_finding.metrics.relocated_diff_delta_key(base_finding)
        if reloc_key is not None:
            remaining_base_by_reloc[reloc_key].append((index, base_finding))

    still_unmatched: list[RefactorFinding] = []
    for finding in unmatched_head:
        reloc_key = finding.metrics.relocated_diff_delta_key(finding)
        reloc_bucket = (
            remaining_base_by_reloc.get(reloc_key) if reloc_key is not None else None
        )
        if reloc_bucket:
            base_index, base_finding = reloc_bucket.popleft()
            consumed_base_indices.add(base_index)
            _record_matched_base_evidence(
                base_remaining_ev, base_index, finding, resolve_evidence_keys
            )
            regressed, classified = _classify_matched_finding(
                finding, base_finding, changed_files
            )
            if regressed:
                new_findings.append(classified)
            else:
                unchanged_findings.append(classified)
        else:
            still_unmatched.append(finding)

    remaining_base_by_key: dict[
        tuple[str, ...], deque[tuple[int, RefactorFinding]]
    ] = defaultdict(deque)
    if relocated is not None and still_unmatched:
        for index, base_finding in enumerate(base_findings):
            if index not in consumed_base_indices:
                remaining_base_by_key[_finding_delta_key(base_finding)].append(
                    (index, base_finding)
                )

    unmatched_after_reloc: list[RefactorFinding] = []
    for finding in still_unmatched:
        matched_base: tuple[int, RefactorFinding] | None = None
        if relocated is not None and remaining_base_by_key:
            head_key = _finding_delta_key(finding)
            for candidate_key in relocated.candidate_base_delta_keys(finding, head_key):
                cand_bucket = remaining_base_by_key.get(candidate_key)
                if cand_bucket:
                    matched_base = cand_bucket.popleft()
                    break
        if matched_base is not None:
            base_index, base_finding = matched_base
            consumed_base_indices.add(base_index)
            _record_matched_base_evidence(
                base_remaining_ev, base_index, finding, resolve_evidence_keys
            )
            regressed, classified = _classify_matched_finding(
                finding, base_finding, changed_files
            )
            if regressed:
                new_findings.append(classified)
            else:
                unchanged_findings.append(classified)
        else:
            unmatched_after_reloc.append(finding)

    # Pass 4: shrinking-evidence subset matching. When deleting or fixing the
    # primary-anchored member of a multi-evidence finding shifts primary_evidence
    # onto a surviving untouched member (or splits a bundle into strict subsets),
    # every surviving `(file_path, symbol)` still traces 1-to-1 to unconsumed
    # evidence in a same-detector baseline finding and is UNCHANGED, never NEW.
    for finding in unmatched_after_reloc:
        head_ev = _finding_evidence_counter(finding)
        candidate_indices = base_indices_by_detector.get(
            (finding.detector_id, finding.pattern_id.value), ()
        )
        ordered_candidates = (
            *(idx for idx in candidate_indices if idx not in consumed_base_indices),
            *(idx for idx in candidate_indices if idx in consumed_base_indices),
        )
        subset_matched = False
        for base_index in ordered_candidates:
            rem_ev = base_remaining_ev.get(base_index)
            if not rem_ev:
                continue
            base_finding = base_findings[base_index]
            if finding.metrics.regressed_against(base_finding.metrics):
                continue
            consumed_ev = _match_evidence_subset(head_ev, rem_ev, resolve_evidence_keys)
            if consumed_ev is None:
                continue
            for ev_key, count in consumed_ev.items():
                rem_ev[ev_key] -= count
                if rem_ev[ev_key] <= 0:
                    del rem_ev[ev_key]
            consumed_base_indices.add(base_index)
            unchanged_findings.append(finding)
            subset_matched = True
            break
        if not subset_matched:
            matched_indices = _consume_reparented_hollow_leaves(
                finding,
                ordered_candidates,
                base_remaining_ev,
                resolve_evidence_keys,
            )
            if matched_indices is not None:
                consumed_base_indices.update(matched_indices)
                unchanged_findings.append(finding)
                subset_matched = True
        if not subset_matched:
            new_findings.append(
                finding.metrics.focus_diff_addition(
                    finding,
                    changed_files,
                )
            )

    gone_findings = tuple(
        finding
        for index, finding in enumerate(base_findings)
        if index not in consumed_base_indices
    )
    return tuple(new_findings), gone_findings, tuple(unchanged_findings)


class DiffBaseArgumentError(ValueError):
    """A `--diff-base` argument (a `--class` token, a `--class-complete-allow` entry)
    that does not parse: the user's input, reported as a usage error. Every other
    failure inside the analysis is a defect and surfaces with its traceback."""


def _project_base_modules(
    repo_root: Path,
    head_modules: ParsedModuleSet,
    analysis_roots: tuple[Path, ...],
    source_policy: PythonSourcePathPolicy,
    *,
    git_changes: _GitPythonDiffChanges,
    untracked_paths: tuple[str, ...],
    base_sources: Mapping[str, str],
) -> ParsedModuleSet:
    """Build the captured base ParsedModuleSet in memory, reusing all unchanged
    `ParsedModule` instances and their already-computed family batches."""

    resolved_root = repo_root.resolve()
    resolved_analysis_roots = tuple(root.resolve() for root in analysis_roots)
    root_exacts = frozenset(os.fspath(root) for root in resolved_analysis_roots)
    root_prefixes = tuple(
        text if text.endswith("/") else f"{text}/"
        for text in root_exacts
    )

    def within_analysis_roots_text(resolved_text: str) -> bool:
        if resolved_text in root_exacts:
            return True
        return any(resolved_text.startswith(prefix) for prefix in root_prefixes)

    added_or_untracked_resolved = {
        str((resolved_root / rel).resolve())
        for rel in (*git_changes.added_since_base, *untracked_paths)
    }

    retained_head = tuple(
        module
        for module in head_modules
        if module.resolved_file_path not in added_or_untracked_resolved
        and within_analysis_roots_text(module.resolved_file_path)
    )

    overlay: dict[str, str] = {}
    for rel in git_changes.restore_from_base:
        abs_path = (resolved_root / rel).resolve()
        abs_text = os.fspath(abs_path)
        if not within_analysis_roots_text(abs_text):
            continue
        if not source_policy.allows_file_path(abs_path):
            continue
        overlay[abs_text] = base_sources[rel]

    if not overlay:
        return ParsedModuleSet.of(retained_head)

    projected = ParsedModuleSourceProjection(
        modules=retained_head,
        source_overlay_by_file_path=overlay,
        analysis_roots=analysis_roots,
        persist_cache=True,
    ).projected_modules
    return ParsedModuleSet.of(projected)


class _AstPredicateProbe(ShallowAstNodeProbe):
    """Shallow single-node boolean predicate over an AST node without type switches."""

    def __init__(self) -> None:
        self.matched = False

    def matches(self, node: ast.AST) -> bool:
        self.matched = False
        self.visit(node)
        return self.matched


class _IdentityOpProbe(_AstPredicateProbe):
    """Detect `is` / `is not` comparison operators."""

    def visit_Is(self, node: ast.Is) -> None:
        del node
        self.matched = True

    def visit_IsNot(self, node: ast.IsNot) -> None:
        del node
        self.matched = True


class _NoneLiteralProbe(_AstPredicateProbe):
    """Detect literal `None` AST nodes."""

    def visit_Constant(self, node: ast.Constant) -> None:
        self.matched = node.value is None


class _TypeCheckCalleeProbe(_AstPredicateProbe):
    """Detect direct `isinstance` / `issubclass` / `type` call targets."""

    _NAMES: ClassVar[frozenset[str]] = frozenset({"isinstance", "issubclass", "type"})

    def visit_Name(self, node: ast.Name) -> None:
        self.matched = node.id in self._NAMES


def _cross_subpackage_edge(
    source_module: str,
    target_module: str,
) -> str | None:
    root_package = source_module.partition(".")[0]
    if not target_module or target_module.partition(".")[0] != root_package:
        return None
    source_subpackage = top_subpackage(source_module)
    target_subpackage = top_subpackage(target_module)
    if (
        source_subpackage == root_package
        or target_subpackage == root_package
        or target_subpackage == source_subpackage
    ):
        return None
    return f"{source_subpackage} -> {target_subpackage}"


def _cross_subpackage_edges_in_module(module: ParsedModule) -> frozenset[str]:
    edges: set[str] = set()
    index = module.syntax_index
    for _, import_node in index.indexed_nodes_of_type(ast.Import):
        for alias in import_node.names:
            edge = _cross_subpackage_edge(module.module_name, alias.name)
            if edge is not None:
                edges.add(edge)
    for _, import_from_node in index.indexed_nodes_of_type(ast.ImportFrom):
        if import_from_node.level == 0:
            edge = _cross_subpackage_edge(
                module.module_name, import_from_node.module or ""
            )
            if edge is not None:
                edges.add(edge)
    return frozenset(edges)


def _edges_absent_from_untouched_subpackages(
    candidate_edges: frozenset[str],
    modules: ParsedModuleSet,
    target_paths: frozenset[str],
) -> tuple[str, ...]:
    """Filter candidate `src -> dst` edges to those absent from every untouched module in `src`."""

    if not candidate_edges:
        return ()
    source_subpackages = frozenset(
        edge.partition(" -> ")[0] for edge in candidate_edges
    )
    remaining = set(candidate_edges)
    for module in modules:
        if module.resolved_file_path in target_paths:
            continue
        if top_subpackage(module.module_name) not in source_subpackages:
            continue
        remaining.difference_update(_cross_subpackage_edges_in_module(module))
        if not remaining:
            return ()
    return tuple(sorted(remaining))


class _ChangedModuleStructureVisitor(ast.NodeVisitor):
    """Count real structural-coupling signals on one changed Python module."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self._identity_op = _IdentityOpProbe()
        self._none_literal = _NoneLiteralProbe()
        self._type_callee = _TypeCheckCalleeProbe()
        self.class_defs = 0
        self.none_checks = 0
        self.type_checks = 0
        self.cross_subpackage_edges: set[str] = set()

    def _record_import_target(self, target_module: str) -> None:
        edge = _cross_subpackage_edge(self._module_name, target_module)
        if edge is not None:
            self.cross_subpackage_edges.add(edge)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_defs += 1
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        left: ast.expr = node.left
        for operator, comparator in zip(node.ops, node.comparators, strict=True):
            if self._identity_op.matches(operator) and (
                self._none_literal.matches(left)
                or self._none_literal.matches(comparator)
            ):
                self.none_checks += 1
            left = comparator
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if self._type_callee.matches(node.func):
            self.type_checks += 1
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record_import_target(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0:
            self._record_import_target(node.module or "")


def _measure_changed_modules(
    modules: ParsedModuleSet,
    target_paths: frozenset[str],
) -> tuple[int, int, int, frozenset[str]]:
    class_defs = 0
    none_checks = 0
    type_checks = 0
    edges: set[str] = set()
    for module in modules:
        if module.resolved_file_path not in target_paths:
            continue
        visitor = _ChangedModuleStructureVisitor(module.module_name)
        visitor.visit(module.module)
        class_defs += visitor.class_defs
        none_checks += visitor.none_checks
        type_checks += visitor.type_checks
        edges.update(visitor.cross_subpackage_edges)
    return class_defs, none_checks, type_checks, frozenset(edges)


@dataclass(frozen=True)
class StructuralCouplingDelta(CodeSizeDelta):
    """Honest structural-coupling deltas on changed files alongside NEW/GONE counts."""

    none_check_delta: int = 0
    type_check_delta: int = 0
    new_cross_package_edges: tuple[str, ...] = ()
    removed_cross_package_edges: tuple[str, ...] = ()

    @classmethod
    def from_module_sets(
        cls,
        head_modules: ParsedModuleSet,
        base_modules: ParsedModuleSet,
        *,
        repo_root: Path,
        changed_files: Sequence[str],
        size_delta: ChangedCodeSizeDelta | None = None,
    ) -> StructuralCouplingDelta:
        resolved_root = repo_root.resolve()
        target_paths = frozenset(
            str((resolved_root / rel_path).resolve()) for rel_path in changed_files
        )
        head_classes, head_none, head_type, head_edges = _measure_changed_modules(
            head_modules, target_paths
        )
        base_classes, base_none, base_type, base_edges = _measure_changed_modules(
            base_modules, target_paths
        )
        new_edges = _edges_absent_from_untouched_subpackages(
            head_edges - base_edges,
            base_modules,
            target_paths,
        )
        removed_edges = _edges_absent_from_untouched_subpackages(
            base_edges - head_edges,
            head_modules,
            target_paths,
        )
        effective_size_delta = (
            size_delta
            if size_delta is not None
            else compute_changed_code_size_delta(
                repo_root=repo_root,
                head_modules=head_modules,
                base_modules=base_modules,
                changed_files=changed_files,
            )
        )
        return cls(
            class_delta=head_classes - base_classes,
            loc_delta=effective_size_delta.loc_delta,
            ast_node_delta=effective_size_delta.ast_node_delta,
            none_check_delta=head_none - base_none,
            type_check_delta=head_type - base_type,
            new_cross_package_edges=new_edges,
            removed_cross_package_edges=removed_edges,
        )

    def shows_class_inflation(self, *, gone_count: int) -> bool:
        """Whether findings dropped while class count grew without reducing raw checks."""

        return (
            gone_count > 0
            and self.class_delta >= 3
            and self.none_check_delta >= 0
            and self.type_check_delta >= 0
        )

    def format_lines(self, *, gone_count: int) -> tuple[str, ...]:
        edge_delta = len(self.new_cross_package_edges) - len(
            self.removed_cross_package_edges
        )
        summary = (
            f"Structure: classes {self.class_delta:+d} | "
            f"net-LOC {self.loc_delta:+d} | "
            f"net-AST {self.ast_node_delta:+d} | "
            f"is-None {self.none_check_delta:+d} | "
            f"type-checks {self.type_check_delta:+d} | "
            f"cross-pkg edges {edge_delta:+d}"
        )
        if self.new_cross_package_edges:
            shown = ", ".join(self.new_cross_package_edges[:4])
            extra = (
                f" (+{len(self.new_cross_package_edges) - 4} more)"
                if len(self.new_cross_package_edges) > 4
                else ""
            )
            summary = f"{summary} (added: {shown}{extra})"
        out = [summary]
        relocation_signals: list[str] = []
        if self.shows_class_inflation(gone_count=gone_count):
            relocation_signals.append(
                f"classes grew by {self.class_delta:+d} while is-None ({self.none_check_delta:+d}) "
                f"and type-checks ({self.type_check_delta:+d}) did not drop"
            )
        if self.new_cross_package_edges:
            relocation_signals.append(
                f"introduced {len(self.new_cross_package_edges)} new cross-subpackage import edge(s)"
            )
        if relocation_signals:
            out.append(
                "Proxy check: "
                + "; ".join(relocation_signals)
                + " — verify this couples real shared states at their owning type/mixin "
                "instead of relocating checks into wrappers or coupling unrelated packages."
            )
        return tuple(out)


class _DeclarationSpanCollector(ast.NodeVisitor):
    """Collect `(start_line, end_line)` spans for classes and functions in one module."""

    def __init__(self) -> None:
        self.spans: list[tuple[int, int]] = []

    def _record(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        stop = node.end_lineno if node.end_lineno else node.lineno
        self.spans.append((node.lineno, stop))
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record(node)


def _line_overlaps_changed(
    start: int,
    stop: int,
    changed_lines: frozenset[int],
    whole_file: bool,
) -> bool:
    if whole_file:
        return True
    return any(start <= line <= stop for line in changed_lines)


def _touched_symbol_existing_findings(
    unchanged_findings: Sequence[RefactorFinding],
    head_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_lines_by_file: dict[str, frozenset[int]],
    whole_files: frozenset[str],
) -> tuple[RefactorFinding, ...]:
    """Select UNCHANGED findings sitting inside a class or function touched by the diff."""

    if not unchanged_findings:
        return ()
    needed_whole: set[str] = set()
    needed_span_files: set[str] = set()
    for finding in unchanged_findings:
        loc = finding.primary_evidence
        if loc is None:
            continue
        rel_path = loc.file_path
        if rel_path in whole_files:
            needed_whole.add(rel_path)
            continue
        changed_lines = changed_lines_by_file.get(rel_path)
        if changed_lines and loc.line not in changed_lines:
            needed_span_files.add(rel_path)

    present_whole: set[str] = set()
    touched_spans_by_file: dict[str, tuple[tuple[int, int], ...]] = {}
    if needed_whole or needed_span_files:
        for parsed in head_modules:
            rel_path = _relative_posix(parsed.file_path, repo_root)
            if rel_path in needed_whole:
                present_whole.add(rel_path)
                continue
            if rel_path not in needed_span_files:
                continue
            changed_lines = changed_lines_by_file[rel_path]
            collector = _DeclarationSpanCollector()
            collector.visit(parsed.module)
            touched_spans_by_file[rel_path] = tuple(
                (start, stop)
                for start, stop in collector.spans
                if _line_overlaps_changed(start, stop, changed_lines, False)
            )

    matched: list[RefactorFinding] = []
    for finding in unchanged_findings:
        loc = finding.primary_evidence
        if loc is None:
            continue
        rel_path = loc.file_path
        if rel_path in present_whole:
            matched.append(finding)
            continue
        changed_lines = changed_lines_by_file.get(rel_path)
        if not changed_lines:
            continue
        if loc.line in changed_lines or any(
            start <= loc.line <= stop
            for start, stop in touched_spans_by_file.get(rel_path, ())
        ):
            matched.append(finding)
    return tuple(matched)


@dataclass(frozen=True)
class TouchedClassFamilyContext(DataclassJsonReport):
    """Family-context summary emitted inline by `--diff-base` for each touched class."""

    location: SourceLocation
    mro_length: int
    direct_bases: tuple[str, ...]
    primary_base: str
    sibling_count: int
    repeated_sibling_methods: tuple[str, ...] = ()
    unrooted_peers: tuple[str, ...] = ()

    def format_line(self) -> str:
        bases_text = ", ".join(self.direct_bases) if self.direct_bases else "object"
        parts = [
            f"`{self.location.symbol}` (`{self.location.file_path}:{self.location.line}`): "
            f"mro_len={self.mro_length} | bases=[{bases_text}]"
        ]
        if self.primary_base:
            parts.append(
                f"siblings={self.sibling_count} under `{self.primary_base}`"
            )
        if self.repeated_sibling_methods:
            parts.append(
                "repeated_sibling_methods=["
                + ", ".join(self.repeated_sibling_methods[:6])
                + "]"
            )
        if self.unrooted_peers:
            parts.append("unrooted_peers=[" + ", ".join(self.unrooted_peers[:4]) + "]")
        return "- " + " | ".join(parts)


def _format_callout_preview(items: Sequence[str], *, limit: int = 8) -> str:
    preview = ", ".join(items[:limit])
    if len(items) > limit:
        return f"{preview} (+{len(items) - limit} more)"
    return preview


@dataclass(frozen=True)
class SiblingSweepCallout(DataclassJsonReport, ABC):
    """Concrete untouched-sibling sweep callout emitted by `--diff-base`."""

    @property
    @abstractmethod
    def blocks_fail_on_new(self) -> bool:
        """Whether this partial-sweep callout blocks `--diff-base --fail-on-new` by default."""

    @property
    def severity_prefix(self) -> str:
        return "[BLOCKING] " if self.blocks_fail_on_new else "[advisory] "

    @abstractmethod
    def render_callout_lines(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class PartialFamilySweepCallout(SiblingSweepCallout):
    """Untouched-sibling coverage callout when `--diff-base` edits only a slice of a class family."""

    base_name: str
    base_location: str
    touched_sibling_count: int
    total_sibling_count: int
    touched_methods: tuple[str, ...]
    untouched_defining: tuple[str, ...] = ()
    untouched_missing: tuple[str, ...] = ()
    base_touched: bool = False
    remaining_implementation_copies: tuple[str, ...] = ()

    @property
    def blocks_fail_on_new(self) -> bool:
        return bool(self.remaining_implementation_copies)

    def render_callout_lines(self) -> tuple[str, ...]:
        methods_text = ", ".join(f"`{name}`" for name in self.touched_methods[:6])
        lines = [
            f"- {self.severity_prefix}`{self.base_name}` (`{self.base_location}`): touched "
            f"{self.touched_sibling_count}/{self.total_sibling_count} concrete sibling(s) "
            f"on [{methods_text}]"
        ]
        if self.untouched_defining:
            lines.append(
                "  - untouched siblings still defining same method(s): "
                + _format_callout_preview(self.untouched_defining)
            )
        if self.untouched_missing:
            lines.append(
                "  - untouched siblings missing touched/hoisted method(s): "
                + _format_callout_preview(self.untouched_missing)
            )
        if self.remaining_implementation_copies:
            lines.append(
                "  - unchanged implementations matching the touched family's head or baseline AST: "
                + _format_callout_preview(self.remaining_implementation_copies)
            )
        return tuple(lines)


@dataclass(frozen=True)
class PartialBaseClusterCallout(SiblingSweepCallout):
    """Untouched-peer callout when `--diff-base` edits a slice of a repeated multi-base cluster."""

    shared_bases: tuple[str, ...]
    touched_count: int
    total_count: int
    untouched_peers: tuple[str, ...]
    header_touched: bool = False

    @property
    def blocks_fail_on_new(self) -> bool:
        return self.touched_count >= 2 or self.header_touched

    def render_callout_lines(self) -> tuple[str, ...]:
        bases_text = ", ".join(self.shared_bases)
        return (
            f"- {self.severity_prefix}Base cluster `[{bases_text}]`: touched "
            f"{self.touched_count}/{self.total_count} concrete class(es)",
            f"  - untouched cluster peers: {_format_callout_preview(self.untouched_peers)}",
        )


@dataclass(frozen=True)
class PartialTemplateHelperSweepCallout(SiblingSweepCallout):
    """Untouched-sibling callout when a diff adds a template helper but leaves inline copies in the package."""

    package_name: str
    added_helpers: tuple[str, ...]
    untouched_template_sites: tuple[str, ...]

    @property
    def blocks_fail_on_new(self) -> bool:
        return True

    def render_callout_lines(self) -> tuple[str, ...]:
        helpers_text = ", ".join(f"`{h}`" for h in self.added_helpers[:4])
        return (
            f"- {self.severity_prefix}Package `{self.package_name}` added template helper(s) "
            f"[{helpers_text}] while {len(self.untouched_template_sites)} untouched sibling "
            "site(s) still hold inline templates",
            "  - untouched inline template sites: "
            + _format_callout_preview(self.untouched_template_sites),
        )


def _concrete_non_test_descendants(
    base_symbol: str,
    class_index: CompactClassFamilyIndex,
) -> tuple[CompactIndexedClass, ...]:
    result: list[CompactIndexedClass] = []
    for desc in class_index.descendant_symbols(base_symbol):
        decl = class_index.classes_by_symbol.get(desc)
        if decl is None or class_index.is_effectively_abstract(desc):
            continue
        if PythonSourcePathPolicy.is_test_path(Path(decl.file_path)):
            continue
        result.append(decl)
    result.sort(key=lambda item: (item.file_path, item.line, item.symbol))
    return tuple(result)


def _concrete_descendant_count(
    base_symbol: str,
    class_index: CompactClassFamilyIndex,
) -> int:
    return len(_concrete_non_test_descendants(base_symbol, class_index))


def _primary_repo_base(
    decl: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> CompactIndexedClass | None:
    candidates: list[CompactIndexedClass] = []
    seen: set[str] = set()
    for base_sym in (*decl.resolved_base_symbols, *class_index.ancestor_symbols(decl.symbol)):
        if base_sym in seen:
            continue
        seen.add(base_sym)
        base_cls = class_index.classes_by_symbol.get(base_sym)
        if base_cls is not None:
            candidates.append(base_cls)
    for candidate in candidates:
        if _concrete_descendant_count(candidate.symbol, class_index) >= 2:
            return candidate
    return candidates[0] if candidates else None


def _compact_class_family_index_for_modules(
    modules: ParsedModuleSet,
) -> CompactClassFamilyIndex:
    """Reuse the scan-cached compact class-family index backed by `CompactModuleClassHeaderFamily`."""

    return CompactClassFamilyIndex.from_modules(modules.modules)


class _HeadClassFamilyIndexHolder:
    """Lazily build and share one `CompactClassFamilyIndex` across diff-base stages."""

    def __init__(self, head_modules: ParsedModuleSet) -> None:
        self._head_modules = head_modules
        self._built: tuple[CompactClassFamilyIndex, ...] = ()

    def index(self) -> CompactClassFamilyIndex:
        if not self._built:
            # Family context and adoption checks read names, signatures and
            # ancestry; reuse already-loaded in-memory projections when present
            # to hit ScanCache directly, otherwise collect lightweight headers.
            self._built = (
                _compact_class_family_index_for_modules(self._head_modules),
            )
        return self._built[0]

    def release(self) -> None:
        self._built = ()


def _has_touched_non_test_class(
    head_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_lines_by_file: dict[str, frozenset[int]],
    whole_files: frozenset[str],
) -> bool:
    """Quickly check whether any changed non-test file defines a touched class."""

    for parsed in head_modules:
        rel_path = _relative_posix(parsed.file_path, repo_root)
        is_whole = rel_path in whole_files
        changed_lines = changed_lines_by_file.get(rel_path, frozenset())
        if not is_whole and not changed_lines:
            continue
        if PythonSourcePathPolicy.is_test_path(Path(parsed.file_path)):
            continue
        for _idx, node in parsed.syntax_index.indexed_nodes_of_type(ast.ClassDef):
            stop = node.end_lineno or node.lineno
            if _line_overlaps_changed(node.lineno, stop, changed_lines, is_whole):
                return True
    return False


def _build_touched_family_contexts(
    head_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_lines_by_file: dict[str, frozenset[int]],
    whole_files: frozenset[str],
    class_index_holder: _HeadClassFamilyIndexHolder,
) -> tuple[TouchedClassFamilyContext, ...]:
    """Compute inline family context for every non-test class touched by the diff."""

    if not head_modules or not _has_touched_non_test_class(
        head_modules,
        repo_root=repo_root,
        changed_lines_by_file=changed_lines_by_file,
        whole_files=whole_files,
    ):
        return ()
    class_index = class_index_holder.index()
    changed_abs = {
        str((repo_root / rel_path).resolve()): rel_path
        for rel_path in (*whole_files, *changed_lines_by_file)
    }
    rel_by_file_path: dict[str, str] = {}
    changed_module_by_file_path: dict[str, ParsedModule] = {}
    for module in head_modules:
        if module.resolved_file_path in changed_abs:
            rel_by_file_path[module.file_path] = changed_abs[module.resolved_file_path]
            changed_module_by_file_path[module.file_path] = module
    contexts: list[TouchedClassFamilyContext] = []
    touched_decls = [
        (sym, decl, rel_path)
        for sym, decl in class_index.classes_by_symbol.items()
        if (rel_path := rel_by_file_path.get(decl.file_path)) is not None
    ]
    touched_decls.sort(key=lambda item: (item[1].file_path, item[1].line, item[0]))
    repeated_methods_by_base: dict[str, tuple[str, ...]] = {}
    sibling_count_by_base: dict[str, int] = {}
    for sym, decl, rel_path in touched_decls:
        is_whole = rel_path in whole_files
        changed_lines = changed_lines_by_file.get(rel_path, frozenset())
        if not is_whole and not changed_lines:
            continue
        if PythonSourcePathPolicy.is_test_path(Path(decl.file_path)):
            continue
        stop = decl.end_line if decl.end_line else decl.line
        if not _line_overlaps_changed(decl.line, stop, changed_lines, is_whole):
            continue
        repo_ancs = tuple(
            anc
            for anc in class_index.ancestor_symbols(sym)
            if anc in class_index.classes_by_symbol
        )
        mro_length = 1 + len(repo_ancs)
        primary_base_cls = _primary_repo_base(decl, class_index)
        primary_base_name = ""
        sibling_count = 0
        repeated_methods: tuple[str, ...] = ()
        if primary_base_cls is not None:
            primary_base_sym = primary_base_cls.symbol
            primary_base_name = primary_base_cls.qualname
            cached_count = sibling_count_by_base.get(primary_base_sym)
            if cached_count is None:
                cached_count = _concrete_descendant_count(primary_base_sym, class_index)
                sibling_count_by_base[primary_base_sym] = cached_count
            sibling_count = cached_count
            cached_methods = repeated_methods_by_base.get(primary_base_sym)
            if cached_methods is None:
                cached_methods = tuple(
                    f"{name} ({count}, {status})"
                    for name, count, status in repeated_sibling_methods_for_base(
                        primary_base_sym,
                        class_index,
                        min_siblings=2,
                    )[:8]
                )
                repeated_methods_by_base[primary_base_sym] = cached_methods
            repeated_methods = cached_methods
        unrooted_peers = tuple(
            f"{peer.qualname} ({', '.join(shared[:3])})"
            for peer, shared in find_parallel_unrooted_peers(decl, class_index)[:4]
        )
        contexts.append(
            TouchedClassFamilyContext(
                location=SourceLocation(rel_path, decl.line, decl.qualname),
                mro_length=mro_length,
                direct_bases=decl.declared_base_names,
                primary_base=primary_base_name,
                sibling_count=sibling_count,
                repeated_sibling_methods=repeated_methods,
                unrooted_peers=unrooted_peers,
            )
        )
    return tuple(contexts)


def _class_method_line_spans(
    module: ParsedModule,
) -> dict[tuple[int, str], dict[tuple[str, int], tuple[int, int]]]:
    """Exact `(start_line, end_line)` spans (including decorators) for methods in `module`."""
    spans_by_class: dict[tuple[int, str], dict[tuple[str, int], tuple[int, int]]] = {}
    for node in ClassDefinition.within(ast.walk(module.module)):
        method_spans: dict[tuple[str, int], tuple[int, int]] = {}
        for stmt in FunctionDefinition.within(node.body):
            start = min((stmt.lineno, *(dec.lineno for dec in stmt.decorator_list)))
            stop = stmt.end_lineno or stmt.lineno
            span = (start, stop)
            method_spans[(stmt.name, stmt.lineno)] = span
            method_spans[(stmt.name, start)] = span
        cls_start = min((node.lineno, *(dec.lineno for dec in node.decorator_list)))
        spans_by_class[(node.lineno, node.name)] = method_spans
        spans_by_class[(cls_start, node.name)] = method_spans
    return spans_by_class


def _touched_non_dunder_methods(
    decl: CompactIndexedClass,
    changed_lines: frozenset[int],
    is_whole: bool,
    *,
    method_spans: Mapping[tuple[str, int], tuple[int, int]] | None = None,
) -> tuple[str, ...]:
    """Return non-dunder method names on `decl` whose exact source spans overlap changed lines."""
    members = sorted(decl.callable_member_declarations, key=lambda item: item.line)
    touched: list[str] = []
    for member in members:
        if member.name.startswith("__") and member.name.endswith("__"):
            continue
        span = None if method_spans is None else method_spans.get((member.name, member.line))
        start, stop = span if span is not None else (member.line, member.line)
        if _line_overlaps_changed(start, stop, changed_lines, is_whole):
            touched.append(member.name)
    return tuple(dict.fromkeys(touched))


def _class_overlaps_diff(
    decl: CompactIndexedClass,
    rel_by_file_path: dict[str, str],
    changed_lines_by_file: dict[str, frozenset[int]],
    whole_files: frozenset[str],
) -> tuple[bool, frozenset[int], bool]:
    """Return `(overlaps, changed_lines, is_whole)` for `decl` against the current diff."""
    rel_path = rel_by_file_path.get(decl.file_path)
    if rel_path is None:
        return False, frozenset(), False
    is_whole = rel_path in whole_files
    changed_lines = changed_lines_by_file.get(rel_path, frozenset())
    if not is_whole and not changed_lines:
        return False, frozenset(), False
    stop = decl.end_line if decl.end_line else decl.line
    overlaps = _line_overlaps_changed(decl.line, stop, changed_lines, is_whole)
    return overlaps, changed_lines, is_whole


def _build_partial_base_cluster_callouts(
    class_index: CompactClassFamilyIndex,
    *,
    repo_root: Path,
    rel_by_file_path: dict[str, str],
    changed_lines_by_file: dict[str, frozenset[int]],
    whole_files: frozenset[str],
    relocated: _RelocatedSymbols | None = None,
) -> tuple[PartialBaseClusterCallout, ...]:
    """Surface untouched concrete peers when a diff edits a slice of a repeated multi-base cluster."""
    by_base_key: dict[tuple[str, ...], list[CompactIndexedClass]] = defaultdict(list)
    for decl in class_index.classes_by_symbol.values():
        if len(decl.resolved_base_symbols) < 2:
            continue
        if PythonSourcePathPolicy.is_test_path(Path(decl.file_path)):
            continue
        base_key = tuple(sorted(set(decl.resolved_base_symbols)))
        if len(base_key) >= 2:
            by_base_key[base_key].append(decl)

    verbatim_headers = (
        relocated.verbatim_base_header_classes if relocated is not None else frozenset()
    )
    callouts: list[PartialBaseClusterCallout] = []
    for base_key, raw_cluster in sorted(by_base_key.items()):
        if len(raw_cluster) < 3:
            continue
        if not any(
            _class_overlaps_diff(
                decl, rel_by_file_path, changed_lines_by_file, whole_files
            )[0]
            and decl.symbol not in verbatim_headers
            for decl in raw_cluster
        ):
            continue
        cluster = [
            decl
            for decl in raw_cluster
            if not class_index.is_effectively_abstract(decl.symbol)
        ]
        if len(cluster) < 3:
            continue
        cluster.sort(key=lambda item: (item.file_path, item.line, item.symbol))
        touched_count = 0
        header_touched = False
        untouched: list[str] = []
        for decl in cluster:
            overlaps, changed_lines, is_whole = _class_overlaps_diff(
                decl, rel_by_file_path, changed_lines_by_file, whole_files
            )
            if overlaps and decl.symbol not in verbatim_headers:
                touched_count += 1
                if is_whole or decl.line in changed_lines:
                    header_touched = True
            else:
                rel = _relative_posix(decl.file_path, repo_root)
                untouched.append(f"`{rel}:{decl.line}` `{decl.simple_name}`")
        if touched_count == 0 or not untouched:
            continue
        base_labels = tuple(
            class_index.classes_by_symbol[sym].simple_name
            if sym in class_index.classes_by_symbol
            else sym.rsplit(".", 1)[-1]
            for sym in base_key
        )
        callouts.append(
            PartialBaseClusterCallout(
                shared_bases=base_labels,
                touched_count=touched_count,
                total_count=len(cluster),
                untouched_peers=tuple(untouched),
                header_touched=header_touched,
            )
        )
    return tuple(callouts)


def _template_owner_class_symbol(
    symbol: str,
    class_index: CompactClassFamilyIndex,
) -> str:
    """Return the owning repo class FQN for a template method symbol, or '' for module-level helpers."""
    owner, _, _ = symbol.rpartition(".")
    if owner in class_index.classes_by_symbol:
        return owner
    return ""


def _share_template_family_ancestry(
    added_owner: str,
    untouched_owner: str,
    class_index: CompactClassFamilyIndex,
) -> bool:
    """True when two template sites belong to the same repo-local class family (or either is module-level)."""
    if not added_owner or not untouched_owner:
        return True
    if added_owner == untouched_owner:
        return True
    added_lineage = {added_owner, *class_index.ancestor_symbols(added_owner)}
    untouched_lineage = {untouched_owner, *class_index.ancestor_symbols(untouched_owner)}
    shared_repo_ancestors = (added_lineage & untouched_lineage) & class_index.classes_by_symbol.keys()
    return bool(shared_repo_ancestors)


def _matches_added_template_helper(
    untouched_block: TemplateBlockRecord,
    added_entries: Sequence[tuple[str, TemplateBlockRecord, str]],
    class_index: CompactClassFamilyIndex,
) -> bool:
    """True when `untouched_block` structurally duplicates an added helper within the same template family."""
    untouched_owner = _template_owner_class_symbol(untouched_block.location.symbol, class_index)
    for _, added_block, added_owner in added_entries:
        if not _share_template_family_ancestry(added_owner, untouched_owner, class_index):
            continue
        if added_block.shares_structure_with(untouched_block):
            return True
    return False


def _build_partial_template_helper_callouts(
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_file_set: frozenset[str],
    class_index_holder: _HeadClassFamilyIndexHolder,
    relocated: _RelocatedSymbols | None = None,
) -> tuple[PartialTemplateHelperSweepCallout, ...]:
    """Surface untouched inline-template sibling modules when a diff adds a new template helper."""
    if not changed_file_set or not head_modules:
        return ()
    changed_head = [
        mod
        for mod in head_modules.modules
        if _relative_posix(mod.file_path, repo_root) in changed_file_set
        and not PythonSourcePathPolicy.is_test_path(Path(mod.file_path))
    ]
    if not changed_head:
        return ()
    base_by_rel = {
        _relative_posix(mod.file_path, repo_root): mod for mod in base_modules.modules
    }
    reloc_fqns = relocated.head_to_base_fqns if relocated is not None else {}
    added_blocks_by_pkg: dict[str, list[tuple[str, TemplateBlockRecord]]] = defaultdict(list)
    for mod in changed_head:
        if "." not in mod.module_name:
            continue
        rel = _relative_posix(mod.file_path, repo_root)
        head_projs = collect_family_items(mod, NearDuplicateTemplateModuleFamily)
        if not head_projs:
            continue
        base_mod = base_by_rel.get(rel)
        base_syms: set[str] = set()
        if base_mod is not None:
            for bp in collect_family_items(base_mod, NearDuplicateTemplateModuleFamily):
                base_syms.update(b.location.symbol for b in bp.template_blocks)
        pkg = mod.module_name.rsplit(".", 1)[0]
        for proj in head_projs:
            for block in proj.template_blocks:
                if block.location.symbol not in base_syms:
                    short_sym = block.location.symbol.removeprefix(f"{mod.module_name}.")
                    top_fqn = f"{mod.module_name}.{short_sym.split('.', 1)[0]}"
                    if block.location.symbol in reloc_fqns or top_fqn in reloc_fqns:
                        continue
                    added_blocks_by_pkg[pkg].append((short_sym, block))
    if not added_blocks_by_pkg:
        return ()

    class_index = class_index_holder.index()
    callouts: list[PartialTemplateHelperSweepCallout] = []
    for pkg, helper_blocks in sorted(added_blocks_by_pkg.items()):
        added_entries = tuple(
            (short_sym, block, _template_owner_class_symbol(block.location.symbol, class_index))
            for short_sym, block in helper_blocks
        )
        untouched_sites: list[str] = []
        for mod in sorted(head_modules.modules, key=lambda item: item.file_path):
            if "." not in mod.module_name or mod.module_name.rsplit(".", 1)[0] != pkg:
                continue
            rel = _relative_posix(mod.file_path, repo_root)
            if rel in changed_file_set or PythonSourcePathPolicy.is_test_path(Path(mod.file_path)):
                continue
            for proj in collect_family_items(mod, NearDuplicateTemplateModuleFamily):
                seen_syms: set[str] = set()
                for block in proj.template_blocks:
                    if block.location.symbol in seen_syms:
                        continue
                    if not _matches_added_template_helper(block, added_entries, class_index):
                        continue
                    seen_syms.add(block.location.symbol)
                    short_sym = block.location.symbol.removeprefix(f"{mod.module_name}.")
                    untouched_sites.append(f"`{rel}:{block.location.line}` `{short_sym}`")
        if untouched_sites:
            callouts.append(
                PartialTemplateHelperSweepCallout(
                    package_name=pkg,
                    added_helpers=tuple(dict.fromkeys(short_sym for short_sym, _ in helper_blocks)),
                    untouched_template_sites=tuple(untouched_sites),
                )
            )
    return tuple(callouts)


def _has_stricter_declaring_subfamily(
    sym: str,
    base_sym: str,
    method_name: str,
    class_index: CompactClassFamilyIndex,
    declared_by_sym: Mapping[str, frozenset[str]],
) -> bool:
    """True when `sym` sits under a stricter subfamily base below `base_sym` that declares `method_name`."""
    for sub_sym in (sym, *class_index.ancestor_symbols(sym)):
        if sub_sym == base_sym or sub_sym not in class_index.classes_by_symbol:
            continue
        if base_sym not in class_index.ancestor_symbols(sub_sym):
            continue
        if method_name not in declared_by_sym.get(sub_sym, frozenset()):
            continue
        if sub_sym != sym or _concrete_descendant_count(sub_sym, class_index) >= 1:
            return True
    return False


def _method_owned_by_stricter_ancestor(
    base_sym: str,
    method_name: str,
    touching_syms: frozenset[str],
    class_index: CompactClassFamilyIndex,
    declared_by_sym: Mapping[str, frozenset[str]],
) -> bool:
    """True when every class touching `method_name` sits under a stricter base below `base_sym`."""
    if not touching_syms or base_sym in touching_syms:
        return False
    if all(
        _has_stricter_declaring_subfamily(
            sym, base_sym, method_name, class_index, declared_by_sym
        )
        for sym in touching_syms
    ):
        return True
    it = iter(touching_syms)
    first = next(it)
    common: set[str] = {first, *class_index.ancestor_symbols(first)}
    for sym in it:
        common &= {sym, *class_index.ancestor_symbols(sym)}
        if not common:
            return False
    for sub_sym in common:
        if sub_sym == base_sym or sub_sym not in class_index.classes_by_symbol:
            continue
        if base_sym not in class_index.ancestor_symbols(sub_sym):
            continue
        if method_name in declared_by_sym.get(sub_sym, frozenset()):
            return True
        if _concrete_descendant_count(sub_sym, class_index) >= 2:
            return True
    return False


def _concrete_inherited_methods_under_base(
    sib_sym: str,
    base_sym: str,
    class_index: CompactClassFamilyIndex,
    concrete_declared_by_sym: Mapping[str, frozenset[str]],
) -> frozenset[str]:
    """Concrete (non-abstract) methods `sib_sym` inherits along C3 MRO without being shadowed by `@abstractmethod`.

    Walks `declared_mro_authority.lookup_prefix(sib_sym)` past `base_sym` so both:
    - cooperative mixins placed ahead of `base_sym` (e.g. `InputMessage(_NoVerdict, Message)`), and
    - concrete defaults inherited from ancestors above `base_sym` (e.g. `Task` inheriting
      `RewardProvider.foresight` through `CoherenceDiscipline -> ChargedRewardProvider`)
    resolve as concrete, while any `@abstractmethod` earlier in the MRO still shadows concrete
    implementations behind it (e.g. `BadChild(Message, _NoVerdict)` or a re-abstracted base).
    """
    inherited: set[str] = set()
    abstract_seen: set[str] = set()
    reached_base = False
    for decl in class_index.declared_mro_authority.lookup_prefix(sib_sym):
        anc_sym = decl.symbol
        if anc_sym == sib_sym:
            continue
        if anc_sym == base_sym:
            reached_base = True
        concrete = concrete_declared_by_sym.get(anc_sym, frozenset())
        inherited.update(concrete.difference(abstract_seen))
        abstract_seen.update(frozenset(decl.abstract_method_names).difference(inherited))
    if reached_base:
        return frozenset(inherited)
    classes = class_index.classes_by_symbol
    anc_syms = class_index.ancestor_symbols(sib_sym)
    base_ancestors = frozenset(class_index.ancestor_symbols(base_sym))
    base_abstract = frozenset(classes[base_sym].abstract_method_names) if base_sym in classes else frozenset()
    for anc_sym in anc_syms:
        if anc_sym == base_sym or base_sym in class_index.ancestor_symbols(anc_sym):
            inherited.update(concrete_declared_by_sym.get(anc_sym, frozenset()).difference(abstract_seen))
        elif anc_sym in base_ancestors:
            inherited.update(
                concrete_declared_by_sym.get(anc_sym, frozenset())
                .difference(abstract_seen)
                .difference(base_abstract)
            )
    return frozenset(inherited)

def _untouched_sibling_matching_methods(
    family_methods: Sequence[str],
    sib_names: frozenset[str],
    base_abstract: frozenset[str],
    sibling_touched_methods: frozenset[str],
    binding_fixed_methods: dict[str, str],
    sib_bindings: dict[str, str],
) -> list[str]:
    result: list[str] = []
    for name in family_methods:
        if name not in sib_names:
            continue
        if name in base_abstract and name not in sibling_touched_methods:
            continue
        fixed_kind = binding_fixed_methods.get(name)
        if fixed_kind is not None and sib_bindings.get(name) == fixed_kind:
            continue
        result.append(name)
    return result


class _FamilyImplementationIndex:
    """Compact method evidence; parse each requested module at most once per snapshot."""

    def __init__(self, modules: ParsedModuleSet) -> None:
        self.modules = {module.file_path: module for module in modules}
        self._methods_by_path: dict[str, dict[tuple[str, str], _MethodAst]] = {}
        self._digests_by_path: dict[str, dict[tuple[str, str], str | None]] = {}
        self.bindings_by_path: dict[str, dict[str, dict[str, str]]] = {}

    def bindings(self, declaration: CompactIndexedClass) -> dict[str, str]:
        path = declaration.file_path
        if path not in self.bindings_by_path:
            module = self.modules.get(path)
            declarations: Mapping[str, CompactIndexedClass] = {}
            if module is not None:
                declarations = _HeadClassFamilyIndexHolder(
                    ParsedModuleSet.of((module,))
                ).index().classes_by_symbol
            self.bindings_by_path[path] = {
                symbol: {
                    member.name: member.binding_kind
                    for member in item.callable_member_declarations
                }
                for symbol, item in declarations.items()
            }
        return self.bindings_by_path[path].get(declaration.symbol, {})

    def method(self, declaration: CompactIndexedClass, name: str) -> str | None:
        path = declaration.file_path
        if path not in self._methods_by_path:
            collector = _ClassMethodImplementationCollector()
            module = self.modules.get(path)
            if module is not None:
                collector.visit(module.module)
            self._methods_by_path[path] = collector.methods
            self._digests_by_path[path] = {}
        key = (declaration.qualname, name)
        digests = self._digests_by_path[path]
        if key not in digests:
            method_node = self._methods_by_path[path].get(key)
            digests[key] = (
                None
                if method_node is None or _no_op(method_node)
                else _ast_node_digest(method_node)
            )
        return digests[key]


def _build_partial_family_sweep_callouts(
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_lines_by_file: dict[str, frozenset[int]],
    whole_files: frozenset[str],
    changed_file_set: frozenset[str],
    class_index_holder: _HeadClassFamilyIndexHolder,
    relocated: _RelocatedSymbols | None = None,
) -> tuple[SiblingSweepCallout, ...]:
    """Surface untouched concrete siblings, base clusters, and inline-template peers on partial sweeps."""
    template_callouts = _build_partial_template_helper_callouts(
        head_modules,
        base_modules,
        repo_root=repo_root,
        changed_file_set=changed_file_set,
        class_index_holder=class_index_holder,
        relocated=relocated,
    )
    if not head_modules or not _has_touched_non_test_class(
        head_modules,
        repo_root=repo_root,
        changed_lines_by_file=changed_lines_by_file,
        whole_files=whole_files,
    ):
        return template_callouts
    class_index = class_index_holder.index()
    changed_abs = {
        str((repo_root / rel_path).resolve()): rel_path
        for rel_path in (*whole_files, *changed_lines_by_file)
    }
    rel_by_file_path: dict[str, str] = {}
    changed_module_by_file_path: dict[str, ParsedModule] = {}
    for module in head_modules:
        if module.resolved_file_path in changed_abs:
            rel_by_file_path[module.file_path] = changed_abs[module.resolved_file_path]
            changed_module_by_file_path[module.file_path] = module
    method_spans_by_file: dict[
        str, dict[tuple[int, str], dict[tuple[str, int], tuple[int, int]]]
    ] = {}

    verbatim_classes = relocated.verbatim_classes if relocated is not None else frozenset()
    relocated_classes = relocated.relocated_classes if relocated is not None else frozenset()
    verbatim_methods = relocated.verbatim_methods if relocated is not None else frozenset()

    candidate_bases: dict[str, CompactIndexedClass] = {}
    touched_methods_by_class: dict[str, tuple[str, ...]] = {}
    for sym, decl in class_index.classes_by_symbol.items():
        if decl.file_path not in rel_by_file_path:
            continue
        if PythonSourcePathPolicy.is_test_path(Path(decl.file_path)):
            continue
        if sym in verbatim_classes:
            continue
        overlaps, changed_lines, is_whole = _class_overlaps_diff(
            decl, rel_by_file_path, changed_lines_by_file, whole_files
        )
        if not overlaps:
            continue
        file_spans = method_spans_by_file.get(decl.file_path)
        if file_spans is None:
            changed_mod = changed_module_by_file_path.get(decl.file_path)
            file_spans = (
                _class_method_line_spans(changed_mod)
                if changed_mod is not None
                else {}
            )
            method_spans_by_file[decl.file_path] = file_spans
        touched_methods = _touched_non_dunder_methods(
            decl,
            changed_lines,
            is_whole,
            method_spans=file_spans.get((decl.line, decl.simple_name)),
        )
        if verbatim_methods and touched_methods:
            touched_methods = tuple(
                name for name in touched_methods if (sym, name) not in verbatim_methods
            )
            if sym in relocated_classes and not touched_methods:
                continue
        if touched_methods:
            touched_methods_by_class[sym] = touched_methods
        primary_base = _primary_repo_base(decl, class_index)
        if primary_base is not None:
            candidate_bases[primary_base.symbol] = primary_base
        if _concrete_descendant_count(sym, class_index) >= 3:
            candidate_bases[sym] = decl

    if not candidate_bases:
        return template_callouts

    declared_by_sym: dict[str, frozenset[str]] = {}
    concrete_declared_by_sym: dict[str, frozenset[str]] = {}

    def _ensure_declared_for(syms: Iterable[str]) -> None:
        classes = class_index.classes_by_symbol
        for s in syms:
            if s in declared_by_sym:
                continue
            cls_decl = classes.get(s)
            if cls_decl is None:
                continue
            names = frozenset(m.name for m in cls_decl.callable_member_declarations)
            declared_by_sym[s] = names
            concrete_declared_by_sym[s] = names.difference(cls_decl.abstract_method_names)

    callouts: list[SiblingSweepCallout] = []
    head_implementations = _FamilyImplementationIndex(head_modules)
    base_implementations = _FamilyImplementationIndex(base_modules)
    for base_sym, base_cls in sorted(
        candidate_bases.items(), key=lambda item: (item[1].file_path, item[1].line, item[0])
    ):
        concrete_siblings = _concrete_non_test_descendants(base_sym, class_index)
        if len(concrete_siblings) < 3:
            continue
        _ensure_declared_for((base_sym,))
        _ensure_declared_for(sib.symbol for sib in concrete_siblings)
        _ensure_declared_for(
            anc
            for sib in concrete_siblings
            for anc in class_index.ancestor_symbols(sib.symbol)
        )
        touched_siblings: list[CompactIndexedClass] = []
        untouched_siblings: list[CompactIndexedClass] = []
        for sib in concrete_siblings:
            sib_overlaps, _, _ = _class_overlaps_diff(
                sib, rel_by_file_path, changed_lines_by_file, whole_files
            )
            if sib_overlaps and sib.symbol not in verbatim_classes:
                touched_siblings.append(sib)
            else:
                untouched_siblings.append(sib)
        if not untouched_siblings:
            continue
        base_touched_methods = touched_methods_by_class.get(base_sym, ())
        if not touched_siblings and not base_touched_methods:
            continue

        raw_touched_methods: list[str] = []
        touching_syms_by_method: dict[str, set[str]] = defaultdict(set)
        for name in base_touched_methods:
            raw_touched_methods.append(name)
            touching_syms_by_method[name].add(base_sym)
        for sib in touched_siblings:
            for name in touched_methods_by_class.get(sib.symbol, ()):
                raw_touched_methods.append(name)
                touching_syms_by_method[name].add(sib.symbol)
        if not raw_touched_methods:
            continue

        base_declared = declared_by_sym.get(base_sym, frozenset())
        sib_method_counts: dict[str, int] = defaultdict(int)
        for sib in concrete_siblings:
            for name in declared_by_sym.get(sib.symbol, frozenset()):
                sib_method_counts[name] += 1

        family_methods = tuple(
            dict.fromkeys(
                name
                for name in raw_touched_methods
                if (
                    name in base_declared
                    or (
                        sib_method_counts[name] >= 2
                        and not _method_owned_by_stricter_ancestor(
                            base_sym,
                            name,
                            frozenset(touching_syms_by_method[name]),
                            class_index,
                            declared_by_sym,
                        )
                    )
                )
            )
        )
        if not family_methods:
            continue

        untouched_defining: list[str] = []
        untouched_missing: list[str] = []
        remaining_implementation_copies: list[str] = []
        touched_implementations = {
            name: {
                implementation
                for symbol in touching_syms_by_method[name]
                for index in (head_implementations, base_implementations)
                if (implementation := index.method(class_index.classes_by_symbol[symbol], name)) is not None
            }
            for name in family_methods
        }
        base_abstract = frozenset(base_cls.abstract_method_names)
        sibling_touched_methods: frozenset[str] = frozenset(
            name
            for sib in touched_siblings
            for name in touched_methods_by_class.get(sib.symbol, ())
        )
        binding_fixed_methods: dict[str, str] = {}
        if not touched_siblings and base_touched_methods:
            base_head_bindings = {
                member.name: member.binding_kind
                for member in base_cls.callable_member_declarations
            }
            base_old_bindings = base_implementations.bindings(base_cls)
            for name in base_touched_methods:
                head_kind = base_head_bindings.get(name)
                old_kind = base_old_bindings.get(name)
                if old_kind is None or head_kind is None:
                    continue
                if old_kind != head_kind:
                    binding_fixed_methods[name] = head_kind
        for sib in untouched_siblings:
            sib_rel = _relative_posix(sib.file_path, repo_root)
            sib_names = declared_by_sym.get(sib.symbol, frozenset())
            sib_bindings = (
                {
                    member.name: member.binding_kind
                    for member in sib.callable_member_declarations
                }
                if binding_fixed_methods
                else {}
            )
            matching = _untouched_sibling_matching_methods(
                family_methods,
                sib_names,
                base_abstract,
                sibling_touched_methods,
                binding_fixed_methods,
                sib_bindings,
            )
            if matching:
                untouched_defining.append(
                    f"`{sib_rel}:{sib.line}` `{sib.simple_name}` ({', '.join(matching[:3])})"
                )
                for name in matching:
                    implementation = head_implementations.method(sib, name)
                    if implementation is not None and implementation in touched_implementations[name]:
                        remaining_implementation_copies.append(
                            f"`{sib_rel}:{sib.line}` `{sib.qualname}.{name}`"
                        )
            else:
                inherited = _concrete_inherited_methods_under_base(
                    sib.symbol,
                    base_sym,
                    class_index,
                    concrete_declared_by_sym,
                )
                if any(
                    name not in inherited and name not in sib_names
                    for name in family_methods
                ):
                    untouched_missing.append(f"`{sib_rel}:{sib.line}` `{sib.simple_name}`")

        if not untouched_defining and not untouched_missing:
            continue
        base_rel = _relative_posix(base_cls.file_path, repo_root)
        callouts.append(
            PartialFamilySweepCallout(
                base_name=base_cls.qualname,
                base_location=f"{base_rel}:{base_cls.line}",
                touched_sibling_count=len(touched_siblings),
                total_sibling_count=len(concrete_siblings),
                touched_methods=family_methods,
                untouched_defining=tuple(untouched_defining),
                untouched_missing=tuple(untouched_missing),
                base_touched=bool(base_touched_methods),
                remaining_implementation_copies=tuple(remaining_implementation_copies),
            )
        )
    callouts.extend(
        _build_partial_base_cluster_callouts(
            class_index,
            repo_root=repo_root,
            rel_by_file_path=rel_by_file_path,
            changed_lines_by_file=changed_lines_by_file,
            whole_files=whole_files,
            relocated=relocated,
        )
    )
    callouts.extend(template_callouts)
    return tuple(callouts)


def resolve_detector_ids_for_class_tokens(
    raw_tokens: Sequence[str],
    *,
    config: DetectorConfig | None = None,
) -> tuple[str, ...]:
    """Resolve comma-separated pattern IDs (`P37`, `37`) or detector IDs to detector IDs."""

    tokens = [
        piece.strip()
        for raw in raw_tokens
        for piece in raw.split(",")
        if piece.strip()
    ]
    if not tokens:
        return ()
    all_detectors = default_detector_types_for_analysis()
    if config is not None:
        all_detectors = config.selected_detector_types(all_detectors)
    by_token: dict[str, list[str]] = defaultdict(list)
    for dt in all_detectors:
        det_id = dt.effective_detector_id()
        if det_id is None:
            continue
        pat = dt.finding_spec.pattern_id
        for key in (
            f"P{pat.value}",
            str(pat.value),
            pat.name.upper(),
            det_id.upper(),
        ):
            by_token[key].append(det_id)
    resolved: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for token in tokens:
        matches = by_token.get(token.upper())
        if not matches:
            unknown.append(token)
            continue
        for det_id in matches:
            if det_id not in seen:
                seen.add(det_id)
                resolved.append(det_id)
    if unknown:
        raise DiffBaseArgumentError(
            "unknown pattern/detector class token(s): "
            + ", ".join(repr(item) for item in unknown)
            + " (pass e.g. P37, P24, P14, or a detector_id like family_flattened)"
        )
    return tuple(sorted(resolved))


_EMPTY_FRONTIER = RefactorPlanFrontier.from_plans(())


@dataclass(frozen=True)
class ClassCompleteAuditReport(DataclassJsonReport):
    """Whole-package survivor audit for pattern classes touched by a diff or `--class`."""

    checked_detector_ids: tuple[str, ...]
    survivors: tuple[RefactorFinding, ...]
    audit_seconds: float = 0.0

    def class_tally(self) -> str:
        """Each checked class with its survivor count, complete classes named as such: a class the
        diff finished reads `complete`, not hidden among the classes that still have survivors."""

        counts = Counter(finding.detector_id for finding in self.survivors)
        return ", ".join(
            f"{detector_id}: {counts[detector_id]}" if counts[detector_id] else f"{detector_id}: complete"
            for detector_id in self.checked_detector_ids
        )

    def format_markdown_lines(
        self,
        *,
        frontier: RefactorPlanFrontier = _EMPTY_FRONTIER,
    ) -> list[str]:
        lines: list[str] = []
        if self.survivors:
            lines.append("")
            lines.append(
                f"## CLASS-COMPLETE SURVIVORS ({len(self.survivors)}; {self.class_tally()})"
            )
            batch_banner = _batch_fix_banner(self.survivors)
            if batch_banner is not None:
                lines.append(batch_banner)
            for finding in sorted(self.survivors, key=finding_leverage_sort_key):
                loc = finding.primary_evidence
                where = f"{loc.file_path}:{loc.line}" if loc is not None else ""
                symbol = f"`{loc.symbol}` " if loc is not None and loc.symbol else ""
                lines.append(
                    f"- [P{finding.pattern_id.value} {finding.detector_id}] "
                    f"`{where}` {symbol}— {finding.summary}"
                )
                lines.append(_fix_line(finding, frontier=frontier))
        elif self.checked_detector_ids:
            lines.append("")
            lines.append(
                f"## CLASS-COMPLETE: PASSED (0 survivors across "
                f"{', '.join(self.checked_detector_ids)})"
            )
        return lines

    def format_standalone_markdown(self) -> str:
        status = "FAILED" if self.survivors else "PASSED"
        classes = ", ".join(self.checked_detector_ids) if self.checked_detector_ids else "none"
        lines = [
            f"# Class-complete check ({classes})",
            "",
            (
                f"Status: {status} | Survivors: {len(self.survivors)} | "
                f"Wall: {self.audit_seconds:.2f}s"
            ),
            *self.format_markdown_lines(),
        ]
        return "\n".join(lines)


def _run_class_complete_audit_on_modules(
    head_modules: ParsedModuleSet,
    *,
    detector_ids: Sequence[str],
    config: DetectorConfig,
    repo_root: Path,
    analysis_roots: tuple[Path, ...] = (),
    analysis_cache_dir: Path | None = None,
    analysis_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
) -> ClassCompleteAuditReport:
    t_audit = time.perf_counter()
    target_ids = tuple(dict.fromkeys(detector_ids))
    if not target_ids or not head_modules:
        return ClassCompleteAuditReport(
            checked_detector_ids=target_ids,
            survivors=(),
            audit_seconds=round(time.perf_counter() - t_audit, 3),
        )
    selected_detectors = tuple(
        detector_type
        for detector_type in config.selected_detector_types(
            default_detector_types_for_analysis()
        )
        if detector_type.effective_detector_id() in target_ids
    )
    if analysis_roots and analysis_cache_dir is not None:
        focused_config = replace(config, included_detector_ids=target_ids)
        raw_findings = analyze_modules_with_cache(
            analysis_roots,
            head_modules,
            focused_config,
            analysis_cache_dir=analysis_cache_dir,
            analysis_workers=analysis_workers,
            source_policy=source_policy,
        ).findings
    else:
        raw_findings = analyze_detector_types(
            head_modules,
            config,
            detector_types=selected_detectors,
            analysis_workers=analysis_workers,
        )
    survivors = [
        _normalize_finding_paths(finding, repo_root) for finding in raw_findings
    ]

    def _sort_key(finding: RefactorFinding) -> tuple[str, str, int, str]:
        loc = finding.primary_evidence
        return (
            finding.detector_id,
            loc.file_path if loc is not None else "",
            loc.line if loc is not None else 0,
            finding.summary,
        )

    survivors.sort(key=_sort_key)
    return ClassCompleteAuditReport(
        checked_detector_ids=target_ids,
        survivors=tuple(survivors),
        audit_seconds=round(time.perf_counter() - t_audit, 3),
    )


def run_class_zero_audit(
    requested_paths: Sequence[Path],
    *,
    target_class_tokens: Sequence[str],
    config: DetectorConfig,
    source_policy: PythonSourcePathPolicy,
    cache_dir: Path | None,
    use_parse_cache: bool,
    auto_context_root: bool,
    context_roots: Sequence[Path] = (),
) -> ClassCompleteAuditReport:
    """Run a standalone `--class ... --expect-zero` whole-package audit for selected pattern classes."""

    detector_ids = resolve_detector_ids_for_class_tokens(
        target_class_tokens, config=config
    )
    anchor = (
        ExecutionWorkingDirectory.resolve(requested_paths[0])
        if requested_paths
        else ExecutionWorkingDirectory.current()
    ).resolve()
    anchor_dir = anchor if anchor.is_dir() else anchor.parent
    try:
        repo_root = Path(_run_git(anchor_dir, _GIT_TOPLEVEL_ARGS).strip()).resolve()
    except RuntimeError:
        repo_root = anchor_dir
    scope = AnalysisPathScope.from_requested_roots(
        tuple(requested_paths),
        tuple(context_roots),
        auto_context=auto_context_root,
    )
    with ScanCache.isolated_scope():
        with InstalledModule.cached_for_parse_cache(
            parse_cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            scanned=scope.analysis_roots[0],
        ):
            modules = parse_python_module_roots(
                scope.analysis_roots,
                cache_dir=cache_dir,
                use_parse_cache=use_parse_cache,
                source_policy=source_policy,
            )
            return _run_class_complete_audit_on_modules(
                modules,
                detector_ids=detector_ids,
                config=config,
                repo_root=repo_root,
                    )


@dataclass(frozen=True)
class UnverifiedZeroCallerCandidate(DataclassJsonReport):
    """New capability method with 0 callers in a partial-scope subset."""

    location: str
    symbol: str
    scanned_module_count: int


@dataclass(frozen=True)
class UncoveredContextRootDetail(DataclassJsonReport):
    """Actionable provenance and `--with` flag for an uncovered context root."""

    root: str
    relation: str
    triggered_by: tuple[str, ...]
    suggested_with: str
    reason: str


@dataclass(frozen=True)
class RelatedUneditedBatchCallout(DataclassJsonReport):
    """Largest remaining related batch outside the diff, rendered right beside `NEW: 0`."""

    relation: str
    detector_id: str
    scope_label: str
    finding_count: int
    estimated_loc: int
    file_paths: tuple[str, ...]
    symbols: tuple[str, ...] = ()
    caller_files: tuple[str, ...] = ()
    preview_command: str = ""

    def render_batch_lines(self) -> tuple[str, ...]:
        loc_note = f" (~{self.estimated_loc} LOC)" if self.estimated_loc > 0 else ""
        header = (
            f"NEXT RELATED BATCH OUTSIDE DIFF: `{self.detector_id}` in `{self.scope_label}` "
            f"— {self.finding_count} finding(s) across {len(self.file_paths)} unedited file(s)"
            f"{loc_note} [{self.relation}]"
        )
        lines = [
            header,
            f"  files: {_format_callout_preview(self.file_paths, limit=6)}",
        ]
        if self.caller_files:
            lines.append(
                f"  callers ({len(self.caller_files)}): "
                f"{_format_callout_preview(self.caller_files, limit=6)}"
            )
        if self.preview_command:
            lines.append(f"  preview: `{self.preview_command}`")
        return tuple(lines)


def _rel_posix(file_path: str, repo_root: Path) -> str:
    path = Path(file_path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def _resolve_batch_caller_files(
    batch_files: tuple[str, ...],
    *,
    repo_root: Path,
    head_import_graph: SourceModuleImportGraph,
) -> tuple[str, ...]:
    batch_set = set(batch_files)
    batch_modules: set[str] = set()
    for rel_fp in batch_files:
        for candidate in (rel_fp, str((repo_root / rel_fp).resolve())):
            mod = head_import_graph.module_name_for_file_path(candidate)
            if mod is not None:
                batch_modules.add(mod)
                break
    if not batch_modules:
        return ()
    caller_files: set[str] = set()
    for importer_mod, imported_mods in head_import_graph.import_edges_by_module.items():
        if importer_mod in batch_modules:
            continue
        if not (imported_mods & batch_modules):
            continue
        source_file = head_import_graph.unique_source_file_for_module_name(importer_mod)
        if source_file is None:
            continue
        caller_rel = _rel_posix(source_file.file_path, repo_root)
        if caller_rel not in batch_set:
            caller_files.add(caller_rel)
    return tuple(sorted(caller_files))


def _build_next_related_unedited_batch(
    *,
    unchanged_findings: Sequence[RefactorFinding],
    gone_findings: Sequence[RefactorFinding],
    changed_files: Sequence[str],
    touched_family_contexts: Sequence[TouchedClassFamilyContext],
    head_import_graph: SourceModuleImportGraph,
    repo_root: Path,
) -> RelatedUneditedBatchCallout | None:
    """Find the largest remaining related batch of findings outside `changed_files`."""
    changed_set = {_rel_posix(fp, repo_root) for fp in changed_files}
    if not changed_set or not unchanged_findings:
        return None

    resolved_detectors = {finding.detector_id for finding in gone_findings}
    changed_dirs = {Path(fp).parent.as_posix() for fp in changed_set}
    touched_family_symbols = {
        sym
        for ctx in touched_family_contexts
        for sym in (
            *((ctx.primary_base,) if ctx.primary_base else ()),
            *ctx.unrooted_peers,
        )
    }

    relation_rank = {
        "same detector as resolved finding": 3,
        "same class family": 2,
        "same package": 1,
    }
    grouped: dict[tuple[str, str], list[tuple[RefactorFinding, str, str, str]]] = {}

    for finding in unchanged_findings:
        primary = finding.primary_evidence
        if primary is None:
            continue
        rel_path = _rel_posix(primary.file_path, repo_root)
        if rel_path in changed_set:
            continue
        pkg_dir = Path(rel_path).parent.as_posix()
        symbol = primary.symbol or ""
        if finding.detector_id in resolved_detectors:
            relation = "same detector as resolved finding"
        elif symbol and any(
            sym == symbol or symbol.startswith(f"{sym}.")
            for sym in touched_family_symbols
        ):
            relation = "same class family"
        elif pkg_dir in changed_dirs:
            relation = "same package"
        else:
            continue
        grouped.setdefault((finding.detector_id, pkg_dir), []).append(
            (finding, rel_path, symbol, relation)
        )

    if not grouped:
        return None

    best_key: tuple[int, int, int, int, str, str] | None = None
    best_group: tuple[str, str, list[tuple[RefactorFinding, str, str, str]]] | None = None
    for (detector_id, pkg_dir), items in grouped.items():
        est_loc = sum(_estimated_removable_loc(f) for f, _, _, _ in items)
        file_count = len({fp for _, fp, _, _ in items})
        top_rel_rank = max(relation_rank[rel] for _, _, _, rel in items)
        score = (est_loc, len(items), file_count, top_rel_rank, detector_id, pkg_dir)
        if best_key is None or score > best_key:
            best_key = score
            best_group = (detector_id, pkg_dir, items)

    assert best_group is not None
    detector_id, pkg_dir, items = best_group
    batch_files = tuple(sorted({fp for _, fp, _, _ in items}))
    symbols = tuple(dict.fromkeys(sym for _, _, sym, _ in items if sym))[:6]
    top_relation = max(
        (rel for _, _, _, rel in items),
        key=lambda rel: relation_rank[rel],
    )
    est_loc = sum(_estimated_removable_loc(f) for f, _, _, _ in items)
    caller_files = _resolve_batch_caller_files(
        batch_files,
        repo_root=repo_root,
        head_import_graph=head_import_graph,
    )
    if len(batch_files) <= 4:
        preview_command = f"nra fix {' '.join(batch_files)} --detector {detector_id}"
    elif pkg_dir and pkg_dir != ".":
        preview_command = f"nra fix --frontier --detector {detector_id} {pkg_dir}"
    else:
        preview_command = f"nra fix --frontier --detector {detector_id} ."

    return RelatedUneditedBatchCallout(
        relation=top_relation,
        detector_id=detector_id,
        scope_label=pkg_dir or ".",
        finding_count=len(items),
        estimated_loc=est_loc,
        file_paths=batch_files,
        symbols=symbols,
        caller_files=caller_files,
        preview_command=preview_command,
    )


@dataclass(frozen=True)
class DiffBaseReport(DataclassJsonReport):
    """Delta of NRA findings between working tree and a git base revision."""

    base_ref: str
    base_commit: str
    repo_root: str
    changed_files: tuple[str, ...]
    head_finding_count: int
    base_finding_count: int
    unchanged_count: int
    new_findings: tuple[RefactorFinding, ...]
    gone_findings: tuple[RefactorFinding, ...]
    head_seconds: float
    base_seconds: float
    total_seconds: float
    inputs: DiffInputReceipt
    structural_delta: StructuralCouplingDelta = field(
        default_factory=StructuralCouplingDelta
    )
    touched_symbol_existing: tuple[RefactorFinding, ...] = ()
    touched_family_contexts: tuple[TouchedClassFamilyContext, ...] = ()
    partial_family_callouts: tuple[SiblingSweepCallout, ...] = ()
    omitted_changed_files: tuple[str, ...] = ()
    partial_class_survivors: tuple[RefactorFinding, ...] = ()
    unlocked_cascade_findings: tuple[RefactorFinding, ...] = ()
    refactor_frontier: RefactorPlanFrontier = field(
        default_factory=lambda: RefactorPlanFrontier.from_plans(())
    )
    class_complete: ClassCompleteAuditReport | None = None
    unverified_zero_caller_candidates: tuple[UnverifiedZeroCallerCandidate, ...] = ()
    uncovered_context_roots: tuple[str, ...] = ()
    uncovered_context_root_details: tuple[UncoveredContextRootDetail, ...] = ()
    compression_gate: CompressionGateVerdict | None = None
    cross_repo_net_loc: CrossRepoProdNetLoc | None = None
    autofix_coverage: AutoFixPlanCoverage | None = None
    yield_gate: YieldGateVerdict | None = None
    co_relocation_clusters: tuple[CoRelocationCluster, ...] = ()
    clean_sibling_clusters: tuple[CleanSiblingCluster, ...] = ()
    transitive_taint_reports: tuple[TransitiveTaintReport, ...] = ()
    seam_growth_comparisons: tuple[SeamGrowthComparison, ...] = ()
    unrelated_class_survivor_count: int = 0
    next_related_batch: RelatedUneditedBatchCallout | None = None

    @property
    def blocking_partial_family_callouts(self) -> tuple[SiblingSweepCallout, ...]:
        """Partial-sweep callouts that block `--diff-base --fail-on-new` by default."""

        return tuple(
            callout
            for callout in self.partial_family_callouts
            if callout.blocks_fail_on_new
        )

    def is_clean_pass(self) -> bool:
        """Return whether this diff report has zero new findings, zero class-complete survivors, and passes compression gate."""

        if self.new_findings:
            return False
        if self.compression_gate is not None and not self.compression_gate.passed:
            return False
        if self.yield_gate is not None and not self.yield_gate.passed:
            return False
        return self.class_complete is None or not self.class_complete.survivors

    @classmethod
    def empty(
        cls,
        *,
        base_ref: str,
        base_commit: str,
        repo_root: str,
        total_seconds: float,
        class_complete: ClassCompleteAuditReport | None,
        omitted_changed_files: tuple[str, ...],
        inputs: DiffInputReceipt,
    ) -> DiffBaseReport:
        return cls(
            base_ref=base_ref,
            base_commit=base_commit,
            repo_root=repo_root,
            changed_files=(),
            head_finding_count=0,
            base_finding_count=0,
            unchanged_count=0,
            new_findings=(),
            gone_findings=(),
            head_seconds=0.0,
            base_seconds=0.0,
            total_seconds=total_seconds,
            class_complete=class_complete,
            omitted_changed_files=omitted_changed_files,
            inputs=inputs,
        )

    def format_markdown(self) -> str:
        touched_note = (
            f" | TOUCHED-EXISTING: {len(self.touched_symbol_existing)}"
            if self.touched_symbol_existing
            else ""
        )
        class_complete_note = (
            f" | CLASS-COMPLETE-SURVIVORS: {len(self.class_complete.survivors)}"
            if self.class_complete is not None
            else ""
        )
        lines = [
            f"# Diff against `{self.base_ref}` (fork point `{self.base_commit[:8]}`)",
            "",
            (
                f"Changed Python files: {len(self.changed_files)} | "
                f"NEW: {len(self.new_findings)}"
                f"{f' (~{sum(_estimated_removable_loc(f) for f in self.new_findings)} LOC)' if sum(_estimated_removable_loc(f) for f in self.new_findings) > 0 else ''} | "
                f"GONE: {len(self.gone_findings)}"
                f"{f' (~{sum(_estimated_removable_loc(f) for f in self.gone_findings)} LOC)' if sum(_estimated_removable_loc(f) for f in self.gone_findings) > 0 else ''} | "
                f"{f'CASCADE: {len(self.unlocked_cascade_findings)} | ' if self.unlocked_cascade_findings else ''}"
                f"UNCHANGED: {self.unchanged_count}{touched_note}{class_complete_note} | "
                f"Wall: {self.total_seconds:.2f}s "
                f"(head {self.head_seconds:.2f}s, base {self.base_seconds:.2f}s)"
            ),
        ]
        if len(self.new_findings) == 0 and self.next_related_batch is not None:
            lines.extend(self.next_related_batch.render_batch_lines())
        if self.autofix_coverage is not None and self.autofix_coverage.total_autofix_count > 0:
            lines.append(self.autofix_coverage.coverage_line())
            promoted = self.autofix_coverage.promoted_bulk_plan_line()
            if promoted is not None:
                lines.append(promoted)
        touched_recipes = _touched_file_recipes_callout(
            (*self.new_findings, *self.touched_symbol_existing),
            frontier=self.refactor_frontier,
        )
        if touched_recipes is not None:
            lines.append(touched_recipes)
        if not self.changed_files:
            if self.yield_gate is not None:
                lines.extend(self.yield_gate.format_lines())
            lines.append("")
            lines.append("No changed Python files to analyze.")
            if self.class_complete is not None:
                lines.extend(self.class_complete.format_markdown_lines(frontier=self.refactor_frontier))
            return "\n".join(lines)
        lines.extend(
            self.structural_delta.format_lines(gone_count=len(self.gone_findings))
        )
        if self.cross_repo_net_loc:
            lines.extend(self.cross_repo_net_loc.format_lines())
        if self.compression_gate is not None:
            lines.extend(self.compression_gate.format_lines())
        if self.yield_gate is not None:
            lines.extend(self.yield_gate.format_lines())
        if self.co_relocation_clusters:
            lines.append("")
            lines.append(
                f"## CO-RELOCATION SUBGRAPH HINTS ({len(self.co_relocation_clusters)} closed cluster(s))"
            )
            for cluster in self.co_relocation_clusters[:5]:
                lines.append(f"  - {cluster.headline()}")
                preview = ", ".join(cluster.sibling_paths[:6])
                more = (
                    f" (+{len(cluster.sibling_paths) - 6} more)"
                    if len(cluster.sibling_paths) > 6
                    else ""
                )
                lines.append(f"    siblings: {preview}{more}")
        if self.clean_sibling_clusters:
            lines.append("")
            lines.append(
                f"## PROACTIVE CLEAN-SIBLING SUBGRAPHS ({len(self.clean_sibling_clusters)} cluster(s))"
            )
            for clean_cluster in self.clean_sibling_clusters[:5]:
                lines.append(
                    f"  - {clean_cluster.render_clean_sibling_summary()} "
                    f"(`{clean_cluster.suggested_move_command()}`)"
                )
        if self.transitive_taint_reports:
            lines.append("")
            lines.append(
                f"## TRANSITIVE TAINT HUBS ({len(self.transitive_taint_reports)} layer pair(s))"
            )
            for taint_report in self.transitive_taint_reports[:3]:
                lines.append(f"  - {taint_report.render_taint_summary()}")
                for rank, hub in enumerate(taint_report.hubs[:5], start=1):
                    lines.append(f"    {hub.render_hub_line(rank)}")
        if self.seam_growth_comparisons:
            lines.append("")
            lines.append(
                f"## SEAM GROWTH VS. RELOCATION ({len(self.seam_growth_comparisons)} site(s))"
            )
            for comp in self.seam_growth_comparisons[:5]:
                lines.append(f"  - {comp.headline()}")
        if self.touched_family_contexts:
            lines.append("")
            lines.append(
                f"## FAMILY CONTEXT ({len(self.touched_family_contexts)} touched classes)"
            )
            for ctx in self.touched_family_contexts:
                lines.append(ctx.format_line())
            hint_bases = tuple(
                dict.fromkeys(
                    ctx.primary_base
                    for ctx in self.touched_family_contexts
                    if ctx.primary_base
                    and any(
                        not method.endswith("abstract)")
                        for method in ctx.repeated_sibling_methods
                    )
                )
            )
            if hint_bases:
                sample_bases = " ".join(hint_bases[:3])
                sample_files = " ".join(
                    dict.fromkeys(
                        ctx.location.file_path
                        for ctx in self.touched_family_contexts
                        if ctx.primary_base in hint_bases
                    )
                )
                lines.append(
                    f"  -> Factor across the family in 1 step instead of duplicating siblings: "
                    f"`nra query shared-members .` (`{sample_bases}`) | "
                    f"`nra codemod hoist-base` | "
                    f"`nra --codemod-synthesize-class-plan {sample_files} --plan-out plan.json`"
                )
        if self.partial_family_callouts:
            blocking_count = len(self.blocking_partial_family_callouts)
            lines.append("")
            lines.append(
                f"## SIBLING COVERAGE ({len(self.partial_family_callouts)} partial slice(s); "
                f"{blocking_count} blocking)"
            )
            ordered_callouts = sorted(
                self.partial_family_callouts,
                key=lambda item: (0 if item.blocks_fail_on_new else 1),
            )
            for callout in ordered_callouts[:6]:
                lines.extend(callout.render_callout_lines())
            if blocking_count > 0:
                lines.append(
                    "  -> Blocking `--fail-on-new`: sweep the whole family/cluster/package "
                    "in one overhaul instead of per-sibling PRs (or pass "
                    "`--allow-partial-sweep` when a single slice is justified)."
                )
            else:
                lines.append(
                    "  -> Advisory: consider sweeping remaining siblings in one overhaul "
                    "(pass `--fail-on-partial-sweep` to gate on 1-sibling slices too)."
                )
        if self.omitted_changed_files:
            lines.append("")
            lines.append(
                f"## OMITTED CHANGED FILES ({len(self.omitted_changed_files)})"
            )
            lines.append(
                f"Positional paths excluded {len(self.omitted_changed_files)} changed Python "
                f"file(s) from `--diff-base {self.base_ref}` (`--fail-on-new` fails until "
                "all changed files are audited):"
            )
            for omitted_path in self.omitted_changed_files:
                lines.append(f"- `{omitted_path}`")
            lines.append(
                f"  -> Audit the full diff: `nra . --diff-base {self.base_ref} --fail-on-new`"
            )
        if self.refactor_frontier.has_displayable_content():
            lines.append("")
            if self.refactor_frontier.total_certified_savings:
                lines.append(
                    f"## HIGH-LEVERAGE REFACTOR FRONTIER "
                    f"({len(self.refactor_frontier.frontier_slices)} disjoint slice(s), "
                    f"{self.refactor_frontier.frontier_savings}/"
                    f"{self.refactor_frontier.total_certified_savings} certified MDL savings)"
                )
            else:
                lines.append(
                    f"## HIGH-LEVERAGE REFACTOR FRONTIER "
                    f"({len(self.refactor_frontier.plans)} plan(s))"
                )
            lines.extend(self.refactor_frontier.markdown_summary_lines())
            if not self.refactor_frontier.lookahead and (
                self.refactor_frontier.has_high_leverage_moves()
                or len(self.refactor_frontier.plans) >= 2
            ):
                lines.append(
                    "  -> Rank compounding multi-step refactors via lookahead search: "
                    "`nra --search-refactors .` | apply top frontier in 1 command: "
                    "`nra fix --frontier .` (preview, then add `--apply`)"
                )
        if self.unlocked_cascade_findings:
            lines.append("")
            lines.append(
                f"## UNLOCKED CASCADE FOLLOW-UPS ({len(self.unlocked_cascade_findings)}; "
                "not a regression — exposed by folding a consumer in this diff)"
            )
            for finding in sorted(
                self.unlocked_cascade_findings, key=finding_leverage_sort_key
            ):
                lines.append(_finding_line(finding))
                lines.append(_fix_line(finding, frontier=self.refactor_frontier))
        if self.unverified_zero_caller_candidates:
            scanned_n = self.unverified_zero_caller_candidates[0].scanned_module_count
            roots_label = ", ".join(f"`{root}`" for root in self.uncovered_context_roots)
            with_flags = " ".join(
                detail.suggested_with for detail in self.uncovered_context_root_details
            )
            verify_hint = (
                f"pass `{with_flags}`" if with_flags else "pass `--context-root`"
            )
            lines.append("")
            lines.append(
                f"## UNVERIFIED ZERO-CALLER CHECK (partial scope: {scanned_n} scanned module(s))"
            )
            lines.append(
                f"Skipped `zero_caller_capability_method` gate because caller scope did not cover "
                f"enclosing context root(s) {roots_label}:"
            )
            for detail in self.uncovered_context_root_details:
                lines.append(f"  - `{detail.root}`: {detail.reason}")
            for cand in self.unverified_zero_caller_candidates:
                lines.append(
                    f"- `{cand.symbol}` (`{cand.location}`) — 0 callers in scanned subset; "
                    f"run `nra query symbol {cand.symbol}` or {verify_hint} to verify repo-wide callers."
                )
        if self.class_complete is not None:
            lines.extend(self.class_complete.format_markdown_lines(frontier=self.refactor_frontier))
        if self.partial_class_survivors:
            detector_list = ", ".join(
                sorted({f.detector_id for f in self.partial_class_survivors})
            )
            lines.append("")
            lines.append(
                f"## PARTIAL CLASS FIX — REMAINING SIBLINGS IN TOUCHED FILES "
                f"({len(self.partial_class_survivors)}; {detector_list})"
            )
            batch_banner = _batch_fix_banner(self.partial_class_survivors)
            if batch_banner is not None:
                lines.append(batch_banner)
            for finding in sorted(
                self.partial_class_survivors, key=finding_leverage_sort_key
            ):
                lines.append(_finding_line(finding))
                lines.append(_fix_line(finding, frontier=self.refactor_frontier))
            lines.append(
                f"  -> Blocking `--fail-on-new` (scoped to touched hierarchy/subgraph). "
                f"Verify repo-wide: `nra --class {detector_list} --expect-zero .`"
            )
        if self.unrelated_class_survivor_count > 0:
            lines.append(
                f"  (Skipped {self.unrelated_class_survivor_count} unrelated repo-wide survivor(s) "
                "outside the touched type hierarchy / import neighborhood.)"
            )
        if self.touched_symbol_existing:
            lines.append("")
            lines.append(
                f"## TOUCHED-SYMBOL EXISTING ({len(self.touched_symbol_existing)})"
            )
            batch_banner = _batch_fix_banner(self.touched_symbol_existing)
            if batch_banner is not None:
                lines.append(batch_banner)
            for finding in sorted(
                self.touched_symbol_existing, key=finding_leverage_sort_key
            ):
                lines.append(_finding_line(finding))
                lines.append(_fix_line(finding, frontier=self.refactor_frontier))
        if self.gone_findings:
            lines.append("")
            lines.append(f"## GONE ({len(self.gone_findings)})")
            for finding in self.gone_findings:
                lines.append(_finding_line(finding))
        if self.new_findings:
            lines.append("")
            lines.append(f"## NEW ({len(self.new_findings)})")
            batch_banner = _batch_fix_banner(self.new_findings)
            if batch_banner is not None:
                lines.append(batch_banner)
            structural_new, type_cascade_new = partition_new_findings(self.new_findings)
            structural_sorted = tuple(
                sorted(structural_new, key=finding_leverage_sort_key)
            )
            if structural_sorted and type_cascade_new:
                lines.append(f"### Structural NEW ({len(structural_sorted)})")
            for finding in structural_sorted:
                lines.append(_finding_line(finding))
                lines.append(_fix_line(finding, frontier=self.refactor_frontier))
            type_groups = group_type_and_name_cascades(type_cascade_new)
            if type_cascade_new:
                if len(type_cascade_new) >= 2 and len(type_groups) < len(type_cascade_new):
                    lines.extend(format_grouped_type_errors(type_cascade_new))
                else:
                    if structural_sorted:
                        lines.append(f"### Type/Name Errors ({len(type_cascade_new)})")
                    for finding in sorted(
                        type_cascade_new, key=finding_leverage_sort_key
                    ):
                        lines.append(_finding_line(finding))
                        lines.append(_fix_line(finding, frontier=self.refactor_frontier))
            lines.extend(format_compact_new_summary(structural_sorted, type_groups))
        return "\n".join(lines)


def _estimated_removable_loc(finding: RefactorFinding) -> int:
    """Estimated removable LOC for leverage ranking and summary reporting."""

    return finding.metrics.estimated_removable_loc()


def _class_subclass_counts(modules: Iterable[ParsedModule]) -> dict[str, int]:
    """Count direct subclass declarations by base simple name across parsed modules."""

    counts: dict[str, int] = {}
    defined: set[str] = set()
    for module in modules:
        for node in ast.walk(module.module):
            if not isinstance(node, ast.ClassDef):
                continue
            defined.add(node.name)
            for base in node.bases:
                base_node = base.value if isinstance(base, ast.Subscript) else base
                if isinstance(base_node, ast.Name):
                    counts[base_node.id] = counts.get(base_node.id, 0) + 1
                elif isinstance(base_node, ast.Attribute):
                    counts[base_node.attr] = counts.get(base_node.attr, 0) + 1
    return {name: counts.get(name, 0) for name in defined}


def _split_unlocked_cascade_findings(
    new_findings: tuple[RefactorFinding, ...],
    gone_findings: tuple[RefactorFinding, ...],
    *,
    base_modules: Iterable[ParsedModule],
    head_modules: Iterable[ParsedModule],
) -> tuple[tuple[RefactorFinding, ...], tuple[RefactorFinding, ...]]:
    """Separate newly exposed `single_consumer_mixin` cascade follow-ups from true regressions.

    When folding a consumer in this diff drops a pre-existing base class from >=2 consumers
    down to 1, the newly surfaced `single_consumer_mixin` is an unlocked cascade chain rather
    than an introduced regression.
    """

    if not gone_findings or not any(
        finding.pattern_id is PatternId.SINGLE_CONSUMER_MIXIN for finding in new_findings
    ):
        return new_findings, ()
    base_counts = _class_subclass_counts(base_modules)
    head_counts = _class_subclass_counts(head_modules)
    remaining_new: list[RefactorFinding] = []
    cascades: list[RefactorFinding] = []
    for finding in new_findings:
        if finding.pattern_id is PatternId.SINGLE_CONSUMER_MIXIN:
            primary = finding.primary_evidence
            class_name = primary.symbol.rpartition(".")[2] if primary is not None else ""
            if (
                class_name
                and class_name in base_counts
                and base_counts[class_name] >= 2
                and head_counts.get(class_name, 0) < base_counts[class_name]
            ):
                cascades.append(finding)
                continue
        remaining_new.append(finding)
    return tuple(remaining_new), tuple(cascades)


def _finding_line(finding: RefactorFinding) -> str:
    loc = finding.primary_evidence
    where = f"{loc.file_path}:{loc.line}" if loc is not None else ""
    est_loc = _estimated_removable_loc(finding)
    loc_tag = f" (~{est_loc} LOC)" if est_loc > 0 else ""
    return f"- [{finding.detector_id}]{loc_tag} `{where}` {finding.title} — {finding.summary}"


def finding_leverage_sort_key(
    finding: RefactorFinding,
) -> tuple[int, int, int, int, int, str, str]:
    """Order highest-leverage global refactors first: demote 1-line no-op / 2-sibling
    micro-splits below the frontier, then sort by removable LOC, file/site blast radius,
    and 1-command codemod coverage."""

    micro_tier = 1 if is_low_leverage_micro_finding(finding) else 0
    est_loc = _estimated_removable_loc(finding)
    files = len({loc.file_path for loc in finding.evidence})
    sites = len(finding.evidence)
    has_codemod = (
        finding.detector_id in codemod_detector_ids()
        and FixAnchor.of_finding(finding) is not None
    )
    primary = finding.primary_evidence
    where = f"{primary.file_path}:{primary.line}" if primary is not None else ""
    return (micro_tier, -est_loc, -files, -sites, 0 if has_codemod else 1, finding.detector_id, where)


def _compute_autofix_plan_coverage(
    *,
    gone_findings: Sequence[RefactorFinding],
    remaining_findings: Sequence[RefactorFinding],
) -> AutoFixPlanCoverage | None:
    """Compute auto-fixable plan denominator paired with GONE counts."""

    covered_ids = codemod_detector_ids()
    gone_autofix = [
        finding
        for finding in gone_findings
        if finding.detector_id in covered_ids and FixAnchor.of_finding(finding) is not None
    ]
    seen_remaining: set[str] = set()
    remaining_autofix: list[RefactorFinding] = []
    for finding in remaining_findings:
        if finding.stable_id in seen_remaining:
            continue
        if finding.detector_id in covered_ids and FixAnchor.of_finding(finding) is not None:
            seen_remaining.add(finding.stable_id)
            remaining_autofix.append(finding)
    total = len(gone_autofix) + len(remaining_autofix)
    if total == 0:
        return None
    remaining_files = tuple(
        sorted(
            {
                loc.file_path
                for finding in remaining_autofix
                for loc in finding.evidence
            }
        )
    )
    return AutoFixPlanCoverage(
        gone_autofix_count=len(gone_autofix),
        remaining_autofix_count=len(remaining_autofix),
        total_autofix_count=total,
        remaining_autofix_files=remaining_files,
    )


def _batch_fix_banner(findings: Sequence[RefactorFinding]) -> str | None:
    """One copy-pasteable global refactor command covering all codemod-ready findings."""

    covered_ids = codemod_detector_ids()
    covered = [
        finding
        for finding in findings
        if finding.detector_id in covered_ids and FixAnchor.of_finding(finding) is not None
    ]
    if not covered:
        return None
    total_sites = sum(len(finding.evidence) for finding in covered)
    unique_files = sorted(
        {loc.file_path for finding in covered for loc in finding.evidence}
    )
    if len(covered) <= 1 and total_sites <= 1:
        return None
    targets = " ".join(unique_files) if 0 < len(unique_files) <= 4 else "."
    return (
        f"BULK PLAN (1 command -> -{len(covered)} findings, {total_sites} sites across "
        f"{len(unique_files)} file(s)): "
        f"`nra fix {targets} --apply --drop-failing`"
    )


def _touched_file_recipes_callout(
    findings: Sequence[RefactorFinding],
    *,
    frontier: RefactorPlanFrontier = _EMPTY_FRONTIER,
) -> str | None:
    """Top-of-report 1-line callout when touched files have proved deterministic codemod recipes."""

    covered_ids = codemod_detector_ids()
    covered = [
        finding
        for finding in findings
        if finding.detector_id in covered_ids
        and FixAnchor.of_finding(finding) is not None
        and not frontier.is_assessed_unproved(finding)
    ]
    if not covered:
        return None
    counts: dict[str, int] = {}
    for finding in covered:
        counts[finding.detector_id] = counts.get(finding.detector_id, 0) + 1
    breakdown = ", ".join(
        f"{det} x{cnt}"
        for det, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    )
    unique_files = sorted(
        {loc.file_path for finding in covered for loc in finding.evidence}
    )
    targets = " ".join(unique_files) if 0 < len(unique_files) <= 4 else "."
    return (
        f"TOUCHED-FILE RECIPES: {len(covered)} deterministic auto-fixable finding(s) "
        f"in touched files ({breakdown}) -> `nra fix {targets} --apply --drop-failing`"
    )


def _fix_line(
    finding: RefactorFinding,
    *,
    frontier: RefactorPlanFrontier = _EMPTY_FRONTIER,
) -> str:
    """The command that fixes `finding`, ready to paste, with blast-radius scope
    so doing the global factoring is visibly faster than a local workaround."""

    sites = len(finding.evidence)
    files = len({loc.file_path for loc in finding.evidence})
    scope = (
        f"{sites} sites across {files} file(s)"
        if sites > 1 or files > 1
        else "1 site"
    )
    anchor = FixAnchor.of_finding(finding)
    if finding.detector_id not in codemod_detector_ids() or anchor is None:
        return (
            f"  fix [{scope}]: no 1-command codemod for `{finding.detector_id}` yet; "
            f"factor it at its owning class/module"
        )
    if frontier.is_assessed_unproved(finding):
        reason = frontier.refusal_summary_for(finding)
        detail = f" ({reason})" if reason else ""
        return (
            f"  fix [design lead — {scope}]: manual overhaul required — 1-command codemod skipped, "
            f"not a design veto{detail}; trace callers and factor at the owning class/module "
            f"(internal signatures/call sites can change or be removed)"
        )
    label = (
        f"1-command global refactor — {scope}"
        if sites > 1 or files > 1
        else "1-command refactor"
    )
    return f"  fix [{label}]: `{anchor.command()}` (preview, then add `--apply`)"


def _build_diff_refactor_frontier(
    actionable_findings: tuple[RefactorFinding, ...],
    repo_root: Path,
    *,
    head_modules: ParsedModuleSet,
    query_index: RepositoryQueryIndex | None = None,
    analysis_cache_dir: Path | None = None,
    prove_recipes: bool = True,
) -> RefactorPlanFrontier:
    unique_findings = list(
        {finding.stable_id: finding for finding in actionable_findings}.values()
    )
    if not unique_findings:
        return RefactorPlanFrontier.from_plans(())
    plans = build_refactor_plans(unique_findings, repo_root)
    return RefactorPlanFrontier.from_source_context(
        unique_findings,
        plans,
        repo_root,
        modules=head_modules,
        query_index=query_index,
        analysis_cache_dir=analysis_cache_dir,
        prove_recipes=prove_recipes,
        unification_candidates=(),
    )


def _has_untouched_evidence(
    finding: RefactorFinding,
    changed_files: frozenset[str],
) -> bool:
    return any(loc.file_path not in changed_files for loc in finding.evidence)


def _filter_surviving_cross_file_gone_findings(
    gone_findings: tuple[RefactorFinding, ...],
    head_modules: ParsedModuleSet,
    *,
    config: DetectorConfig,
    repo_root: Path,
    changed_files: frozenset[str],
    analysis_roots: tuple[Path, ...] = (),
    analysis_cache_dir: Path | None = None,
    analysis_workers: int = 1,
    source_policy: PythonSourcePathPolicy | None = None,
) -> tuple[tuple[RefactorFinding, ...], int]:
    """Drop multi-file findings from `GONE` when they still survive on untouched head files."""

    if not gone_findings or not head_modules:
        return gone_findings, 0
    cross_file_detector_ids = frozenset(
        finding.detector_id
        for finding in gone_findings
        if _has_untouched_evidence(finding, changed_files)
    )
    if not cross_file_detector_ids:
        return gone_findings, 0
    selected_detectors = tuple(
        detector_type
        for detector_type in config.selected_detector_types(
            default_detector_types_for_analysis()
        )
        if detector_type.effective_detector_id() in cross_file_detector_ids
    )
    if not selected_detectors:
        return gone_findings, 0
    if analysis_roots:
        head_paths_by_rel = {
            _relative_posix(str(module.path), repo_root): module.path
            for module in head_modules
        }
        untouched_report_roots = tuple(
            sorted(
                {
                    head_paths_by_rel[rel_path]
                    for finding in gone_findings
                    if finding.detector_id in cross_file_detector_ids
                    for loc in finding.evidence
                    for rel_path in (_relative_posix(loc.file_path, repo_root),)
                    if rel_path not in changed_files
                    and rel_path in head_paths_by_rel
                }
            )
        )
        if not untouched_report_roots:
            return gone_findings, 0
        untouched_scope = AnalysisPathScope(
            analysis_roots=analysis_roots,
            report_roots=untouched_report_roots,
        )
        focused_config = replace(
            config,
            included_detector_ids=tuple(sorted(cross_file_detector_ids)),
        )
        candidate_findings = analyze_modules_with_cache(
            analysis_roots,
            head_modules,
            focused_config,
            analysis_cache_dir=analysis_cache_dir,
            analysis_workers=analysis_workers,
            source_policy=source_policy,
            report_scope=untouched_scope,
        ).findings
    else:
        candidate_findings = analyze_detector_types(
            head_modules,
            config,
            detector_types=selected_detectors,
            analysis_workers=analysis_workers,
        )
    surviving_keys = frozenset(
        _finding_delta_key(_normalize_finding_paths(finding, repo_root))
        for finding in candidate_findings
    )
    if not surviving_keys:
        return gone_findings, 0
    retained: list[RefactorFinding] = []
    surviving_unchanged = 0
    for finding in gone_findings:
        if (
            _has_untouched_evidence(finding, changed_files)
            and _finding_delta_key(finding) in surviving_keys
        ):
            surviving_unchanged += 1
        else:
            retained.append(finding)
    return tuple(retained), surviving_unchanged


@dataclass(frozen=True)
class _LocatedGateFinding(DiffGateFinding):
    """A gate finding at one source location."""

    location: SourceLocation

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (self.location,)


@dataclass(frozen=True)
class NewTopLevelImportCycle(_LocatedGateFinding):
    importer: str
    cycle_text: str
    cut_note: str

    pattern_id = PatternId.HIDDEN_IMPORT_CYCLE
    detector_id = "top_level_import_cycle"
    title = "Diff introduces a new top-level circular import"
    why = (
        "Promoting a cycle-closing import to module top-level turns a hidden "
        "cycle into a live load-time ImportError whenever Python executes "
        "an ancestor package or cycle hub before the target finishes initializing."
    )
    capability_gap = "a shared lower module below both cycle endpoints that loads neither"
    relation_context = (
        "top-level runtime import added in a changed module closing a cycle "
        "not mutually reachable at the base revision"
    )
    capability_tags = (CapabilityTag.PROVENANCE,)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    @property
    def summary(self) -> str:
        init_layering = _package_init_cycle_layering_advice(self.cycle_text)
        if init_layering is not None:
            return (
                f"`{self.importer}` adds a top-level import closing a runtime import cycle: "
                f"`{self.cycle_text}`. {init_layering}{self.cut_note}"
            )
        return (
            f"`{self.importer}` adds a top-level import closing a runtime import cycle: "
            f"`{self.cycle_text}`. Cut the cycle by moving shared declarations below "
            f"both modules instead of hoisting a cycle-closing import.{self.cut_note}"
        )


def _package_init_cycle_layering_advice(cycle_text: str) -> str | None:
    """When a cycle passes through a package `__init__.py` into its own submodule and
    through another package back to that package, diagnose the layering inversion."""
    nodes = [part.strip() for part in cycle_text.split("->") if part.strip()]
    if len(nodes) < 3:
        return None
    for pkg, high_mod in zip(nodes, nodes[1:]):
        if not high_mod.startswith(f"{pkg}."):
            continue
        other_nodes = [
            node
            for node in nodes
            if node != pkg and not node.startswith(f"{pkg}.")
        ]
        if not other_nodes:
            continue
        other_pkg = other_nodes[0].rpartition(".")[0] or other_nodes[0]
        if other_pkg == pkg.rpartition(".")[0]:
            other_pkg = other_nodes[0]
        return (
            f"`{high_mod}` sits above `{other_pkg}` which depends on `{pkg}` — "
            f"move `{high_mod}` out of `{pkg}` into a subpackage above "
            f"`{{{pkg}, {other_pkg}}}` rather than exporting it from `{pkg}/__init__.py`."
        )
    return None


@dataclass(frozen=True)
class ZeroCallerCapabilityMethod(_LocatedGateFinding):
    text: str

    pattern_id = PatternId.ZERO_CALLER_CAPABILITY_METHOD
    detector_id = "zero_caller_capability_method"
    title = "Diff introduces a zero-caller suitcase capability method"
    why = (
        "Adding a public method on a capability/policy/mixin class with zero "
        "external callers leaves an unused suitcase alongside existing free "
        "functions or unmigrated consumers (Paper1 Theorem 4.6, Corollary 4.10)."
    )
    capability_gap = (
        "wire at least one live consumer to the capability method and delete any parallel copy"
    )
    relation_context = (
        "new public non-override capability method added in changed file with 0 external callers"
    )
    capability_tags = (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.PROVENANCE)
    observation_tags = (ObservationTag.METHOD_ROLE,)

    @property
    def summary(self) -> str:
        return self.text


@dataclass(frozen=True)
class DuplicateDomainTypeFactory(_LocatedGateFinding):
    domain_location: SourceLocation
    producer: str
    return_name: str
    domain_symbol: str
    factory_list: str

    pattern_id = PatternId.DUPLICATE_DOMAIN_TYPE_FACTORY
    detector_id = "duplicate_domain_type_factory"
    title = "Diff introduces a consumer factory duplicating an owned domain type's factories"
    why = (
        "Constructing an owned dataclass or `DeclaredFamily` directly (or via `.parse`) "
        "inside a new consumer factory when that type already owns parametric "
        "`@classmethod` factories duplicates construction authority and hardcodes "
        "parallel schedules (Paper1 Theorem 4.6, Theorem 4.7; IMPL-12 / TIME-7)."
    )
    capability_gap = "call or hoist onto the domain type's own `@classmethod` factory family"
    relation_context = (
        "new consumer function/method returning an owned domain type via direct construction "
        "or `.parse` despite existing `@classmethod` factories"
    )
    capability_tags = (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY)
    observation_tags = (ObservationTag.METHOD_ROLE,)

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (self.location, self.domain_location)

    @property
    def summary(self) -> str:
        return (
            f"`{self.producer}` introduces a new producer returning `{self.return_name}` via "
            f"direct construction/`.parse`, while `{self.domain_symbol}` already owns structured "
            f"`@classmethod` factories ({self.factory_list}); reuse or hoist onto "
            f"`{self.return_name}` instead of adding a consumer-side copy (IMPL-12 / TIME-7)."
        )


def _newly_introduced_top_level_cycle_findings(
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_files: Sequence[str],
    head_graph: SourceModuleImportGraph | None = None,
    base_graph: SourceModuleImportGraph | None = None,
) -> tuple[RefactorFinding, ...]:
    """Detect newly introduced top-level runtime import cycles on changed modules."""

    if not head_modules or not changed_files:
        return ()
    resolved_root = repo_root.resolve()
    target_paths = frozenset(
        str((resolved_root / rel_path).resolve()) for rel_path in changed_files
    )
    changed_modules = frozenset(
        module.module_name
        for module in head_modules
        if module.resolved_file_path in target_paths
    )
    if not changed_modules:
        return ()
    all_module_names = frozenset(module.module_name for module in head_modules)
    head_by_name = {module.module_name: module for module in head_modules if module.module_name in changed_modules}
    base_by_name = {module.module_name: module for module in base_modules if module.module_name in changed_modules}

    def _internal_top_level_targets(parsed: ParsedModule | None) -> frozenset[str]:
        if parsed is None:
            return frozenset()
        identity = parsed.module_path_identity

        def _resolve_import(imported_module: str | None, level: int) -> str | None:
            return identity.resolve_import_from_module(
                imported_module=imported_module,
                level=level,
            )

        return frozenset(
            edge.target
            for edge in collect_top_level_import_edges(parsed.module, _resolve_import)
            if edge.target in all_module_names and edge.target != parsed.module_name
        )

    if not any(
        _internal_top_level_targets(head_by_name.get(name))
        - _internal_top_level_targets(base_by_name.get(name))
        for name in changed_modules
    ):
        return ()
    resolved_head_graph = (
        head_graph
        if head_graph is not None
        else SourceModuleImportGraph.of_modules(head_modules)
    )
    resolved_base_graph = (
        base_graph
        if base_graph is not None
        else SourceModuleImportGraph.of_modules(base_modules)
    )
    new_cycles = resolved_head_graph.newly_introduced_cycles_against(
        resolved_base_graph,
        changed_modules=changed_modules,
    )
    if not new_cycles:
        return ()
    cycle_module_names = frozenset(
        name for item in new_cycles for name in item.cycle
    )
    edge_imports_mut: dict[tuple[str, str], list[TopLevelImportEdge]] = defaultdict(list)
    type_aliases_by_mod: dict[str, frozenset[str]] = {}
    marker_classes_by_mod: dict[str, frozenset[str]] = {}
    for parsed in head_modules:
        if parsed.module_name not in cycle_module_names:
            continue
        lightweight = collect_module_lightweight_declarations(parsed.module)
        if lightweight.type_aliases:
            type_aliases_by_mod[parsed.module_name] = frozenset(
                lightweight.type_aliases
            )
        if lightweight.marker_classes:
            marker_classes_by_mod[parsed.module_name] = frozenset(
                lightweight.marker_classes
            )
        for edge in collect_top_level_import_edges(
            parsed.module,
            lambda imported_module, level, identity=parsed.module_path_identity: identity.resolve_import_from_module(
                imported_module=imported_module,
                level=level,
            ),
        ):
            if edge.target in cycle_module_names and edge.target != parsed.module_name:
                edge_imports_mut[(parsed.module_name, edge.target)].append(edge)
    edge_imports = {pair: tuple(items) for pair, items in edge_imports_mut.items()}
    sym_graph = SymbolDependencyGraph.from_parsed_modules(head_modules) if new_cycles else None
    findings: list[RefactorFinding] = []
    for item in new_cycles:
        rel_path = _relative_posix(item.file_path, repo_root)
        cycle_text = " -> ".join(item.cycle)
        cut_edges = rank_cycle_ring_cut_edges(
            cycle=item.cycle,
            edge_imports=edge_imports,
            type_aliases_by_module=type_aliases_by_mod,
            marker_classes_by_module=marker_classes_by_mod,
            limit=3,
        )
        sym_note = ""
        if sym_graph is not None:
            classification = sym_graph.classify_file_scc(item.cycle)
            sym_note = f" Symbol graph: {classification.summary_line()}."
        cut_note = (
            sym_note
            + (
                " Cheapest cut edge(s): "
                + "; ".join(edge.format_prescription() for edge in cut_edges)
                + "."
                if cut_edges
                else ""
            )
        )
        findings.append(
            NewTopLevelImportCycle(
                location=SourceLocation(rel_path, item.lineno, item.importer),
                importer=item.importer,
                cycle_text=cycle_text,
                cut_note=cut_note,
            ).finding()
        )
    return tuple(findings)


@dataclass(frozen=True)
class TypeAnnotationWideningEscape(_LocatedGateFinding):
    """Diff widens a concrete type annotation to `object` or `Any` as a local escape hatch."""

    record: TypeWideningRecord

    pattern_id = PatternId.TYPE_ANNOTATION_WIDENING_ESCAPE
    detector_id = "type_annotation_widening_escape"
    title = "Diff widens a concrete type annotation to object/Any"
    why = (
        "Replacing a concrete parameter, return, or field type annotation with `object` or `Any` "
        "hides a stratum or cycle violation by erasing nominal type information instead of moving "
        "the symbol to its legal stratum or introducing a typed Protocol/ABC seam."
    )
    capability_gap = "a concrete nominal type in the legal stratum (or a typed ABC/Protocol seam)"
    relation_context = (
        "function/method parameter, return, or class field annotation widened from a concrete type "
        "to `object` or `Any` in a changed file"
    )
    capability_tags = (CapabilityTag.PROVENANCE,)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    @property
    def summary(self) -> str:
        rec = self.record
        reloc = f" {rec.relocation_hint}" if rec.relocation_hint else ""
        return (
            f"`{rec.symbol_key}` ({rec.slot_label}) widened `{rec.before_type}` -> `{rec.after_type}`. "
            "Do not erase concrete types to `object`/`Any` to dodge an import or stratum error — "
            "relocate the field/method to its owning upper layer or legal stratum first, "
            "and only introduce a typed Protocol/ABC seam if lower layers also consume it."
            f"{reloc}"
        )


@dataclass(frozen=True)
class UncompressedHierarchySplit(_LocatedGateFinding):
    """Diff adds an intermediate class to clear a minor finding while inflating net LOC and AST."""

    record: UncompressedHierarchySplitRecord

    pattern_id = PatternId.UNCOMPRESSED_HIERARCHY_SPLIT
    detector_id = "uncompressed_hierarchy_split"
    title = "Uncompressed additive hierarchy split (negative MDL)"
    why = (
        "Adding a new intermediate base or mixin class solely to clear a 1-2 line no-op opt-out "
        "or tiny override inflates both class count and net LOC/AST without compressing the codebase."
    )
    capability_gap = "positive-MDL family collapse or hook deletion (net negative LOC/AST)"
    relation_context = (
        "new class(es) added in changed files alongside GONE micro-findings while net LOC and AST grew"
    )
    capability_tags = (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    @property
    def summary(self) -> str:
        rec = self.record
        d = rec.size_delta
        added = ", ".join(f"`{name}`" for name in rec.added_class_names[:4])
        cleared = ", ".join(rec.cleared_detectors[:4])
        return (
            f"Added class(es) {added} (classes {d.class_delta:+d}, net LOC {d.loc_delta:+d}, "
            f"net AST {d.ast_node_delta:+d}) while clearing low-MDL finding(s) [{cleared}]. "
            "Do not proliferate intermediate classes to farm GONE ticks — delete the unused hook "
            "or collapse a positive-MDL family from HIGH-LEVERAGE REFACTOR FRONTIER."
            f"{rec.format_collapse_hint()}"
        )





@dataclass(frozen=True)
class GeneralizationTax(_LocatedGateFinding):
    """Finding emitted when a diff adds a single-consumer Protocol/generic base or adapter inflating net LOC."""

    record: GeneralizationTaxRecord

    pattern_id = PatternId.GENERALIZATION_TAX
    detector_id = "generalization_tax"
    title = "Generalization tax: single-consumer abstraction inflates net LOC"
    why = (
        "Introducing a Protocol, ABC/Generic base, or adapter wrapper with <=1 concrete consumer "
        "when net prod LOC grew adds indirection overhead without deleting duplicated code."
    )
    capability_gap = "net-negative unification across >=2 concrete consumers (or direct inline implementation)"
    relation_context = (
        "newly added abstraction/adapter class in changed files with <=1 consumer across primary + --with repos"
    )
    capability_tags = (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    @property
    def summary(self) -> str:
        rec = self.record
        return (
            f"Added `{rec.symbol}` ({rec.abstraction_kind}, {rec.class_loc} LOC) with only "
            f"{rec.consumer_count} concrete consumer(s) while net prod LOC grew ({rec.effective_loc_delta:+d}). "
            "Inline or defer this abstraction until >=2 concrete consumers delete more LOC than the abstraction adds."
        )


@dataclass(frozen=True)
class ThinLeafCreation(_LocatedGateFinding):
    """Finding emitted when a diff mints a new thin leaf subclass/DTO into an already-dense family."""

    record: ThinLeafCreationRecord

    pattern_id = PatternId.THIN_LEAF_CREATION
    detector_id = "thin_leaf_creation"
    title = "Thin-leaf creation: new thin subclass/DTO minted into an already-dense family"
    why = (
        "Minting another thin leaf class (0-2 data fields, no non-trivial methods) into an "
        "already-dense family grows classitis at PR creation time when an Enum variant or "
        "optional field on the existing owner carries the same information (IMPL-13)."
    )
    capability_gap = "Enum variant or optional field on the existing owner instead of a new thin leaf class"
    relation_context = (
        "newly added thin leaf class in changed files whose parent family already has >=4 siblings "
        "(or >=6 thin @dataclass leaves in the same module) while net class count grew"
    )
    capability_tags = (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    @property
    def summary(self) -> str:
        rec = self.record
        return (
            f"Minted thin leaf `{rec.symbol}` ({rec.data_field_count} field(s)) "
            f"into dense family `{rec.family_owner}` ({rec.existing_sibling_count} existing sibling(s), "
            f"{rec.thin_sibling_count} thin; net classes {rec.class_delta:+d}). "
            "Prefer an Enum variant or optional field on the existing owner rather than adding another thin leaf."
        )



def newly_introduced_type_widening_findings(
    *,
    repo_root: Path,
    head_modules: Sequence[ParsedModule],
    base_modules: Sequence[ParsedModule],
    changed_files: Sequence[str],
) -> tuple[RefactorFinding, ...]:
    """Flag concrete type annotations widened to `object` or `Any` in changed files."""
    records = collect_type_widening_records(
        repo_root=repo_root,
        head_modules=head_modules,
        base_modules=base_modules,
        changed_files=changed_files,
    )
    return tuple(
        TypeAnnotationWideningEscape(
            location=SourceLocation(rec.rel_path, rec.line, rec.symbol_key),
            record=rec,
        ).finding()
        for rec in records
    )


_CAPABILITY_CLASS_SUFFIXES = ("Capability", "Policy", "Mixin", "Controller")
_RAW_PARSE_METHOD_NAMES = frozenset(
    {"parse", "from_str", "from_string", "from_text", "decode_str"}
)


def _return_type_short_names(returns: ast.expr | None) -> frozenset[str]:
    if not returns:
        return frozenset()
    text = ast.unparse(returns)
    tokens: set[str] = set()
    cur: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                tokens.add("".join(cur))
                cur.clear()
    if cur:
        tokens.add("".join(cur))
    return frozenset(tokens)


def _is_dataclass_or_family_class(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if ExpressionReference.decoded(dec).called_name == "dataclass":
            return True
    for base in node.bases:
        tail = ast.unparse(base).rsplit(".", 1)[-1]
        if tail == DeclaredFamily.__name__ or tail.endswith("Family"):
            return True
    for kw in node.keywords:
        if kw.arg in {"affix", "declared_name"}:
            return True
    return False


def _is_public_concrete_method(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    dec_names: frozenset[str],
) -> bool:
    return not fn_node.name.startswith("_") and "abstractmethod" not in dec_names


class _ClassMethodImplementationCollector(_StatementBlockWalker):
    """Index direct method AST nodes by nested owner without descending into expressions."""

    def __init__(self) -> None:
        super().__init__()
        self.methods: dict[tuple[str, str], _MethodAst] = {}

    def _enter_class(self, node: ast.ClassDef) -> None:
        owner = ".".join(self._scope_stack)
        for declaration in FunctionDefinition.within(node.body):
            self.methods[(owner, declaration.name)] = cast(_MethodAst, declaration)


class _ModuleDiffGateFacts(_StatementBlockWalker):
    """Collect capability methods and typed-return producers lazily without eager `ast.dump` or call unparsing."""

    def __init__(self, parsed: ParsedModule) -> None:
        super().__init__()
        self._module = parsed
        self.capability_methods: dict[tuple[str, str], tuple[str, int, str, _MethodAst]] = {}
        self.producers: dict[
            tuple[str, str],
            tuple[str, int, str, str, frozenset[str], _MethodAst],
        ] = {}

    def _enter_function(self, node: _MethodAst) -> None:
        if self._class_stack and len(self._scope_stack) == len(self._class_stack) + 1:
            owner = self._class_stack[-1]
            is_cap = (
                owner.name.endswith(_CAPABILITY_CLASS_SUFFIXES)
                and not owner.name.startswith("_")
            )
            if is_cap and not node.name.startswith("_"):
                dec_names = frozenset(
                    ExpressionReference.decoded(dec).called_name for dec in node.decorator_list
                )
                if _is_public_concrete_method(node, dec_names):
                    is_prop = bool(
                        dec_names & {"property", "cached_property", "setter", "deleter"}
                    )
                    if not is_prop:
                        qualname = ".".join(cls_node.name for cls_node in self._class_stack)
                        cls_symbol = f"{self._module.module_name}.{qualname}"
                        self.capability_methods[(cls_symbol, node.name)] = (
                            self._module.file_path,
                            node.lineno,
                            qualname,
                            node,
                        )
        if not node.name.startswith("_"):
            ret_names = _return_type_short_names(node.returns)
            if ret_names:
                enclosing_cls = (
                    f"{self._module.module_name}.{'.'.join(cls_node.name for cls_node in self._class_stack)}"
                    if self._class_stack
                    else ""
                )
                fn_qual = ".".join(self._scope_stack)
                self.producers[(self._module.module_name, fn_qual)] = (
                    self._module.file_path,
                    node.lineno,
                    enclosing_cls,
                    fn_qual,
                    ret_names,
                    node,
                )


class _CallTargetCollector(ast.NodeVisitor):
    """Collect simple callee names and `Owner.method` labels inside one function body."""

    def __init__(self) -> None:
        self.targets: set[str] = set()

    def visit_Call(self, node: ast.Call) -> None:
        text = ast.unparse(node.func)
        tail = text.rsplit(".", 1)[-1]
        self.targets.add(tail)
        if "." in text:
            parts = text.split(".")
            if len(parts) >= 2:
                self.targets.add(f"{parts[-2]}.{parts[-1]}")
        self.generic_visit(node)


class _ModuleDiffGateContextFacts(ast.NodeVisitor):
    """Lightweight context scan collecting only needed attr/name refs and target domain factories,
    without calling `ast.dump` or `_CallTargetCollector` on every function in the repository."""

    def __init__(
        self,
        parsed: ParsedModule,
        *,
        needed_refs: frozenset[str],
        needed_domain_names: frozenset[str],
    ) -> None:
        self._module = parsed
        self._needed_refs = needed_refs
        self._needed_domain_names = needed_domain_names
        self._class_stack: list[tuple[str, bool, list[str]]] = []
        self._scope_stack: list[str] = []
        self.domain_factories: dict[str, tuple[str, str, int, tuple[str, ...]]] = {}
        self.refs_by_name: dict[str, set[str]] = defaultdict(set)

    def _current_scope(self) -> str:
        if not self._scope_stack:
            return self._module.module_name
        return f"{self._module.module_name}.{'.'.join(self._scope_stack)}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        is_target_domain = (
            node.name in self._needed_domain_names
            and not node.name.startswith("_")
            and _is_dataclass_or_family_class(node)
        )
        cls_factories: list[str] = []
        self._class_stack.append((node.name, is_target_domain, cls_factories))
        self._scope_stack.append(node.name)
        qualname = ".".join(name for name, _, _ in self._class_stack)
        cls_symbol = f"{self._module.module_name}.{qualname}"
        for child in node.body:
            if is_target_domain and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                dec_names = frozenset(
                    ExpressionReference.decoded(dec).called_name for dec in child.decorator_list
                )
                if _is_public_concrete_method(child, dec_names) and "classmethod" in dec_names:
                    cls_factories.append(child.name)
            if self._needed_refs or isinstance(child, ast.ClassDef):
                self.visit(child)
        if is_target_domain and len(cls_factories) >= 2:
            self.domain_factories[cls_symbol] = (
                node.name,
                self._module.file_path,
                node.lineno,
                tuple(sorted(cls_factories)),
            )
        self._scope_stack.pop()
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._needed_refs:
            return
        self._scope_stack.append(node.name)
        for child in node.body:
            self.visit(child)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._needed_refs:
            self.refs_by_name[node.attr].add(self._current_scope())
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._needed_refs:
            self.refs_by_name[node.id].add(self._current_scope())
        self.generic_visit(node)


def _newly_introduced_adoption_and_factory_findings(
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    *,
    repo_root: Path,
    changed_files: Sequence[str],
    class_index_holder: _HeadClassFamilyIndexHolder,
    base_relocation_files: Sequence[str] = (),
    uncovered_context_roots: tuple[Path, ...] = (),
) -> tuple[tuple[RefactorFinding, ...], tuple[UnverifiedZeroCallerCandidate, ...]]:
    """Gate new 0-caller capability methods and duplicate domain-type factories in `--diff-base`."""

    if not head_modules or not changed_files:
        return (), ()
    resolved_root = repo_root.resolve()
    changed_paths = frozenset(
        str((resolved_root / rel_path).resolve())
        for rel_path in changed_files
        if not PythonSourcePathPolicy.is_test_path(resolved_root / rel_path)
    )
    if not changed_paths:
        return (), ()
    base_scan_paths = changed_paths | frozenset(
        str((resolved_root / rel_path).resolve())
        for rel_path in base_relocation_files
        if not PythonSourcePathPolicy.is_test_path(resolved_root / rel_path)
    )

    head_cap_methods: dict[tuple[str, str], tuple[str, int, str, _MethodAst]] = {}
    head_producers: dict[
        tuple[str, str],
        tuple[str, int, str, str, frozenset[str], _MethodAst],
    ] = {}
    for parsed in head_modules:
        if parsed.resolved_file_path not in changed_paths:
            continue
        collector = _ModuleDiffGateFacts(parsed)
        collector.visit(parsed.module)
        head_cap_methods.update(collector.capability_methods)
        head_producers.update(collector.producers)

    if not head_cap_methods and not head_producers:
        return (), ()

    base_cap_methods: set[tuple[str, str]] = set()
    base_cap_nodes_by_name: dict[tuple[str, str], list[_MethodAst]] = defaultdict(list)
    base_producers: set[tuple[str, str]] = set()
    base_producer_nodes_by_qual: dict[str, list[_MethodAst]] = defaultdict(list)
    for parsed in base_modules:
        if parsed.resolved_file_path not in base_scan_paths:
            continue
        collector = _ModuleDiffGateFacts(parsed)
        collector.visit(parsed.module)
        base_cap_methods.update(collector.capability_methods)
        for (_cls_sym, method_name), (_fp, _ln, qualname, fn_node) in collector.capability_methods.items():
            base_cap_nodes_by_name[(qualname, method_name)].append(fn_node)
        base_producers.update(collector.producers)
        for (_mod, fn_qual), (_fp, _ln, _enc, _q, _ret, fn_node) in collector.producers.items():
            base_producer_nodes_by_qual[fn_qual].append(fn_node)

    base_cap_relocated_cache: dict[tuple[str, str], set[str]] = {}
    new_cap_methods: dict[tuple[str, str], tuple[str, int, str]] = {}
    for key, (file_path, lineno, qualname, fn_node) in head_cap_methods.items():
        if key in base_cap_methods:
            continue
        reloc_key = (qualname, key[1])
        base_nodes = base_cap_nodes_by_name.get(reloc_key)
        if base_nodes:
            base_dumps = base_cap_relocated_cache.get(reloc_key)
            if base_dumps is None:
                base_dumps = {ast.dump(node, include_attributes=False) for node in base_nodes}
                base_cap_relocated_cache[reloc_key] = base_dumps
            if ast.dump(fn_node, include_attributes=False) in base_dumps:
                continue
        new_cap_methods[key] = (file_path, lineno, qualname)

    base_producer_relocated_cache: dict[str, set[str]] = {}
    new_producers: dict[
        tuple[str, str],
        tuple[str, int, str, str, frozenset[str], _MethodAst],
    ] = {}
    for key, (file_path, lineno, enclosing_cls, fn_qual, ret_names, fn_node) in head_producers.items():
        if key in base_producers:
            continue
        base_nodes = base_producer_nodes_by_qual.get(fn_qual)
        if base_nodes:
            base_dumps = base_producer_relocated_cache.get(fn_qual)
            if base_dumps is None:
                base_dumps = {ast.dump(node, include_attributes=False) for node in base_nodes}
                base_producer_relocated_cache[fn_qual] = base_dumps
            if ast.dump(fn_node, include_attributes=False) in base_dumps:
                continue
        new_producers[key] = (file_path, lineno, enclosing_cls, fn_qual, ret_names, fn_node)
    if not new_cap_methods and not new_producers:
        return (), ()

    class_index = class_index_holder.index()
    # Filter out capability methods that override an ancestor (direct, cooperative MI
    # sibling ancestor on a descendant, or installed/unscanned external base) or are
    # overridden by a descendant before scanning the repository for external callers.
    filtered_cap_methods: dict[tuple[str, str], tuple[str, int, str]] = {}
    for (cls_symbol, method_name), value in new_cap_methods.items():
        if class_index.declaring_ancestors(cls_symbol, method_name):
            continue
        if class_index.unscanned_bases_that_may_declare(cls_symbol, method_name):
            continue
        if any(
            method_name in class_index.classes_by_symbol[desc].method_names
            for desc in class_index.descendant_symbols(cls_symbol)
            if desc in class_index.classes_by_symbol
        ):
            continue
        filtered_cap_methods[(cls_symbol, method_name)] = value
    new_cap_methods = filtered_cap_methods
    if not new_cap_methods and not new_producers:
        return (), ()

    needed_method_names = frozenset(method_name for _cls, method_name in new_cap_methods)
    needed_return_names = frozenset(
        ret_name
        for value in new_producers.values()
        for ret_name in value[4]
    )
    domain_candidate_paths: set[str] = set()
    if needed_return_names:
        for cls_record in class_index.classes_by_symbol.values():
            if cls_record.symbol.rsplit(".", 1)[-1] in needed_return_names:
                domain_candidate_paths.add(str(Path(cls_record.file_path).resolve()))
    head_domain_factories: dict[str, tuple[str, str, int, tuple[str, ...]]] = {}
    refs_by_name: dict[str, set[str]] = defaultdict(set)
    for parsed in head_modules:
        source = parsed.source
        scan_refs = bool(needed_method_names) and any(
            name in source for name in needed_method_names
        )
        scan_domains = parsed.resolved_file_path in domain_candidate_paths
        if not scan_refs and not scan_domains:
            continue
        ctx_collector = _ModuleDiffGateContextFacts(
            parsed,
            needed_refs=needed_method_names if scan_refs else frozenset(),
            needed_domain_names=needed_return_names if scan_domains else frozenset(),
        )
        ctx_collector.visit(parsed.module)
        if scan_refs:
            for ref_name, scopes in ctx_collector.refs_by_name.items():
                refs_by_name[ref_name].update(scopes)
        if scan_domains:
            head_domain_factories.update(ctx_collector.domain_factories)

    findings: list[RefactorFinding] = []
    unverified_zero_callers: list[UnverifiedZeroCallerCandidate] = []

    # 1. Newly introduced 0-caller capability methods (suitcases).
    for (cls_symbol, method_name), (file_path, lineno, qualname) in sorted(
        new_cap_methods.items()
    ):
        own_prefix = f"{cls_symbol}."
        own_method_scope = f"{cls_symbol}.{method_name}"
        all_refs = refs_by_name.get(method_name, ())
        ext_refs = [
            scope
            for scope in all_refs
            if scope != cls_symbol and not scope.startswith(own_prefix)
        ]
        if ext_refs:
            continue
        internal_refs = sorted(
            scope
            for scope in all_refs
            if scope != own_method_scope
            and (scope == cls_symbol or scope.startswith(own_prefix))
        )
        rel_path = _relative_posix(file_path, repo_root)
        if uncovered_context_roots:
            unverified_zero_callers.append(
                UnverifiedZeroCallerCandidate(
                    location=f"{rel_path}:{lineno}",
                    symbol=f"{qualname}.{method_name}",
                    scanned_module_count=len(head_modules),
                )
            )
            continue
        if internal_refs:
            summary = (
                f"`{qualname}.{method_name}` (`{cls_symbol}`) is newly introduced as a "
                f"public capability method with 0 external callers (called only internally from "
                f"`{internal_refs[0]}`); make it private (`_{method_name}`) if it is an internal "
                f"helper, or wire external consumers to call it."
            )
        else:
            summary = (
                f"`{qualname}.{method_name}` (`{cls_symbol}`) is newly introduced on a "
                f"capability class with 0 callers across the repository "
                "(IMPL-12 / TIME-6); wire consumers to call it or delete the unused suitcase."
            )
        findings.append(
            ZeroCallerCapabilityMethod(
                location=SourceLocation(rel_path, lineno, f"{qualname}.{method_name}"),
                text=summary,
            ).finding()
        )

    # 2. Newly introduced duplicate domain-type factories.
    domain_by_short: dict[str, list[tuple[str, str, int, tuple[str, ...]]]] = defaultdict(
        list
    )
    for dom_sym, (short_name, dom_file, dom_line, factories) in head_domain_factories.items():
        domain_by_short[short_name].append((dom_sym, dom_file, dom_line, factories))

    for (_mod_name, _fn_qual), (
        file_path,
        lineno,
        enclosing_cls,
        fn_qual,
        ret_names,
        fn_node,
    ) in sorted(new_producers.items()):
        called_targets: set[str] | None = None
        for ret_name in sorted(ret_names):
            entries = domain_by_short.get(ret_name)
            if not entries or len(entries) != 1:
                continue
            dom_sym, dom_file, dom_line, factories = entries[0]
            if enclosing_cls and (
                enclosing_cls == dom_sym
                or dom_sym in class_index.ancestor_symbols(enclosing_cls)
            ):
                continue
            if called_targets is None:
                body_calls = _CallTargetCollector()
                for stmt in fn_node.body:
                    body_calls.visit(stmt)
                called_targets = body_calls.targets
            direct_ctor_or_parse = ret_name in called_targets or any(
                f"{ret_name}.{pm}" in called_targets for pm in _RAW_PARSE_METHOD_NAMES
            )
            if not direct_ctor_or_parse:
                continue
            non_parse_factories = [
                f for f in factories if f not in _RAW_PARSE_METHOD_NAMES
            ]
            if not non_parse_factories:
                continue
            rel_path = _relative_posix(file_path, repo_root)
            dom_rel = _relative_posix(dom_file, repo_root)
            factory_list = ", ".join(f"`{name}`" for name in non_parse_factories[:5])
            findings.append(
                DuplicateDomainTypeFactory(
                    location=SourceLocation(rel_path, lineno, fn_qual),
                    domain_location=SourceLocation(dom_rel, dom_line, ret_name),
                    producer=fn_qual,
                    return_name=ret_name,
                    domain_symbol=dom_sym,
                    factory_list=factory_list,
                ).finding()
            )
    return tuple(findings), tuple(unverified_zero_callers)


class _KeywordParameters(_StatementBlockWalker):
    """The parameter names each function of one module accepts by keyword, keyed by its
    qualified name, as they were before the diff."""

    def __init__(self, module_name: str) -> None:
        super().__init__()
        self._scope_stack = [module_name]
        self.by_function: dict[str, frozenset[str]] = {}

    def _enter_function(self, node: _MethodAst) -> None:
        self.by_function[".".join(self._scope_stack)] = frozenset(
            arg.arg for arg in (*node.args.args, *node.args.kwonlyargs)
        )


class _DeclaredMemberNames(_StatementBlockWalker):
    """Member names each class in one module declares: its class body
    (methods, fields, class attributes) and `self.<name> = ...` in its methods,
    keyed by the class's import path."""

    def __init__(self, module_name: str) -> None:
        super().__init__()
        self._module_name = module_name
        self.names_by_class: dict[str, set[str]] = {}

    def _current_class_names(self) -> set[str] | None:
        if not self._class_stack or len(self._scope_stack) != len(self._class_stack):
            return None
        fqn = f"{self._module_name}.{'.'.join(cls_node.name for cls_node in self._class_stack)}"
        return self.names_by_class.setdefault(fqn, set())

    def _enter_class(self, node: ast.ClassDef) -> None:
        del node
        self._current_class_names()

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        names = self._current_class_names()
        if names is None:
            return
        attr_name = _bare_name_id(node.target)
        if attr_name:
            names.add(attr_name)

    def visit_Assign(self, node: ast.Assign) -> None:
        names = self._current_class_names()
        if names is None:
            return
        for target in node.targets:
            attr_name = _bare_name_id(target)
            if not attr_name:
                continue
            names.add(attr_name)
            if attr_name == "__slots__":
                for item in ast.walk(node.value):
                    names.update(_constant_str_values(item))

    def _on_function(self, node: _MethodAst) -> None:
        if not self._class_stack:
            self._walk_stmts(node.body)
            return
        fqn = f"{self._module_name}.{'.'.join(cls_node.name for cls_node in self._class_stack)}"
        names = self.names_by_class[fqn]
        names.add(node.name)
        for sub in ast.walk(node):
            match sub:
                case ast.Attribute(value=ast.Name(id="self"), ctx=ast.Store(), attr=attr_name):
                    names.add(attr_name)
                case ast.ClassDef():
                    self._enter_class_scope(sub)


def _declared_member_names(modules: ParsedModuleSet, paths: frozenset[str]) -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for module in modules:
        if module.resolved_file_path not in paths:
            continue
        collector = _DeclaredMemberNames(module.module_name)
        collector.visit(module.module)
        for fqn, member_names in collector.names_by_class.items():
            names.setdefault(fqn, set()).update(member_names)
    return names


def _newly_written_index_findings(
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    *,
    index: RepositoryQueryIndex,
    changed_files: Sequence[str],
    renamed: Mapping[str, str],
    relocated: _RelocatedSymbols | None = None,
) -> tuple[RefactorFinding, ...]:
    """Gate what this diff writes against the whole repository's query index.

    - A read of a member its receiver's class family never declares, or a keyword no callee
      accepts. `deleted_owner_kept_reader` covers a member the diff deletes; this covers the
      read the diff writes: a caller moved onto a name that does not exist
      (`RuntimeSliceProjection.map_slices`, which the class never had, openhcs Pass 21).
    - A construction site that skips the setup call the class's other construction sites make
      (personal-model's `PlateauTracker(...)` never followed by `.observe(start, step=0)`).
    Text the changed file already held at the base, at its old path when git pairs a move, is not
    this diff's to answer."""

    resolved_root = index.root
    changed = frozenset(str((resolved_root / rel_path).resolve()) for rel_path in changed_files)
    if not changed:
        return ()
    base_sources = {
        module.resolved_file_path: module.source
        for module in base_modules
        if module.resolved_file_path in changed
    }
    for old_path, new_path in renamed.items():
        moved = base_sources.get(str((resolved_root / old_path).resolve()))
        if moved is not None:
            base_sources[str((resolved_root / new_path).resolve())] = moved
    if relocated is not None:
        for head_rel, contrib_rels in relocated.contributor_rel_paths_by_head_rel.items():
            head_abs = str((resolved_root / head_rel).resolve())
            parts = [base_sources[head_abs]] if head_abs in base_sources else []
            for base_rel in sorted(contrib_rels):
                contrib_src = base_sources.get(str((resolved_root / base_rel).resolve()))
                if contrib_src is not None:
                    parts.append(contrib_src)
            if parts:
                base_sources[head_abs] = "\n".join(parts)
    head_module_paths = {module.file_path for module in head_modules}
    head_changed_paths = {
        module.file_path
        for module in head_modules
        if module.resolved_file_path in changed
    }
    within = {
        path
        for path in index.field_accesses_by_path
        if path in changed
        or path in head_changed_paths
        or (path not in head_module_paths and str(Path(path).resolve()) in changed)
    }
    base_keywords: dict[str, frozenset[str]] = {}
    for module in base_modules:
        if module.resolved_file_path in changed:
            collector = _KeywordParameters(module.module_name)
            collector.visit(module.module)
            base_keywords.update(collector.by_function)
    head_keywords: dict[str, frozenset[str]] = {}
    for module in head_modules:
        if module.resolved_file_path in changed:
            collector = _KeywordParameters(module.module_name)
            collector.visit(module.module)
            head_keywords.update(collector.by_function)
    stale = StaleReferences(index)

    def absolute(rel_path: str) -> str:
        return str((resolved_root / rel_path).resolve())

    removed_keywords = frozenset(
        keyword
        for fn, names in base_keywords.items()
        for keyword in (names - head_keywords.get(fn, frozenset()))
    )
    # An unchanged source can only develop a newly stale keyword when a changed
    # declaration removed that keyword parameter.
    keyword_paths = tuple(
        module.source_path
        for module in index.modules
        if (names := module.call_keyword_names)
        and (
            module.source_path in changed
            or (removed_keywords and not names.isdisjoint(removed_keywords))
        )
    )
    keywords = tuple(
        stale_keyword
        for stale_keyword in (stale.keywords(keyword_paths) if keyword_paths else ())
        if stale_keyword.keyword in base_keywords.get(stale_keyword.callee, ())
        or absolute(stale_keyword.path) in changed
        and f"{stale_keyword.keyword}=" not in base_sources.get(absolute(stale_keyword.path), "")
    )
    base_lines = {
        path: frozenset(line.strip() for line in source.splitlines())
        for path, source in base_sources.items()
    }

    head_lines = {
        module.resolved_file_path: tuple(line.strip() for line in module.source.splitlines())
        for module in head_modules
        if module.resolved_file_path in changed
    }

    def written_here(path: str, line: int) -> bool:
        """Compare the captured head line, keeping its original one-based position."""
        source_path = absolute(path)
        return head_lines[source_path][line - 1] not in base_lines.get(source_path, frozenset())

    reads = (
        stale.reads(within, include_site=written_here)
        if within
        else ()
    )
    missing_arguments = tuple(
        item
        for item in (stale.missing_arguments(within) if within else ())
        if written_here(item.path, item.line_number)
    )
    skipped = tuple(
        SkippedSetupCall(protocol, site)
        for protocol in construction_protocols(index)
        for site in protocol.skipping
        if absolute(site.path) in changed
        and f"{site.bound} = {protocol.short}(" not in base_sources.get(absolute(site.path), "")
    )
    return tuple(
        finding.finding() for finding in (*keywords, *missing_arguments, *reads, *skipped)
    )




def _diff_query_retention_policy(
    repo_root: Path,
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    changed_files: Sequence[str],
) -> QueryRetentionPolicy:
    resolved_root = repo_root.resolve()
    changed_paths = frozenset(
        str((resolved_root / rel_path).resolve()) for rel_path in changed_files
    )
    base_names = _declared_member_names(base_modules, changed_paths)
    head_names = _declared_member_names(head_modules, changed_paths)
    deleted_names = frozenset(
        name
        for fqn, names in base_names.items()
        if fqn in head_names
        for name in (names - head_names[fqn])
    )
    base_keywords: dict[str, frozenset[str]] = {}
    for module in base_modules:
        if module.resolved_file_path in changed_paths:
            collector = _KeywordParameters(module.module_name)
            collector.visit(module.module)
            base_keywords.update(collector.by_function)
    head_keywords: dict[str, frozenset[str]] = {}
    for module in head_modules:
        if module.resolved_file_path in changed_paths:
            collector = _KeywordParameters(module.module_name)
            collector.visit(module.module)
            head_keywords.update(collector.by_function)
    removed_keywords = frozenset(
        keyword
        for fn, names in base_keywords.items()
        for keyword in (names - head_keywords.get(fn, frozenset()))
    )
    return QueryRetentionPolicy(
        full_paths=changed_paths,
        deleted_member_names=deleted_names,
        removed_keywords=removed_keywords,
    )


def _newly_orphaned_attribute_read_findings(
    head_modules: ParsedModuleSet,
    base_modules: ParsedModuleSet,
    *,
    index: RepositoryQueryIndex,
    changed_files: Sequence[str],
) -> tuple[RefactorFinding, ...]:
    """Gate a member deleted from a class while a typed reader still reads it.

    A name a changed class declared at the base and no longer declares at head
    is deleted. A head read `x.name` whose receiver is typed as a class `R` is
    left without an owner when `R` relates to the deleting class and no class of
    `R`'s concrete members that inherit from the deleting class (`R` and its
    subclasses, the query index's static view) reaches a concrete `name`
    through its own MRO any more: an abstract declaration serves no read, and
    neither does a sibling's. A base outside the repository is asked through its
    installed source; one that cannot be read claims nothing. A read through an untyped receiver is
    left without an owner when the diff deleted the repository's last
    declaration of the name: no class declares it and nothing assigns it
    (agent-comms Overhaul 18 read `channel.listed` off an untyped `view`)."""

    resolved_root = index.root
    changed_paths = frozenset(
        str((resolved_root / rel_path).resolve()) for rel_path in changed_files
    )
    base_names = _declared_member_names(base_modules, changed_paths)
    head_names = _declared_member_names(head_modules, changed_paths)
    deleted_by_class = {
        fqn: names - head_names[fqn]
        for fqn, names in base_names.items()
        if fqn in head_names and names - head_names[fqn]
    }
    if not deleted_by_class:
        return ()
    deleted_names = frozenset(name for names in deleted_by_class.values() for name in names)
    writes_by_name = index.accesses_for_names(deleted_names, WriteAccess)
    instance_writes: dict[str, set[str]] = defaultdict(set)
    written_anywhere = frozenset(name for name in deleted_names if name in writes_by_name)
    for name in written_anywhere:
        for _path, _line, _scope, _mode, _hint, _loop, receiver in writes_by_name[name]:
            if receiver:
                instance_writes[receiver].add(name)
    declared_anywhere = written_anywhere | {
        name
        for record in index.classes_by_fqn.values()
        for name in (
            *(member[0] for member in record.members),
            *(field[0] for field in record.dataclass_fields),
        )
        if name in deleted_names
    } | {name for module in index.modules for name in module.namespace_dests if name in deleted_names}

    unscanned = CompactRepositoryPublicExposureIndex(())
    external_cache: dict[str, InstalledAncestry | None] = {}

    def concretely_declares(cls: str, name: str) -> bool:
        """Whether `cls` itself serves `name`: a concrete body, a field, an
        attribute, or `self.<name> =`; or an external base of it whose installed
        source declares the name or cannot be read (then nothing is claimed)."""

        record = index.classes_by_fqn[cls]
        if (
            any(member[0] == name and not member[4] for member in record.members)
            or any(field[0] == name for field in record.dataclass_fields)
            or name in instance_writes.get(cls, ())
        ):
            return True
        for base in record.resolved_bases:
            if base in index.classes_by_fqn:
                continue
            ancestry = installed_external_ancestry(base, unscanned, external_cache)
            if ancestry is None or ancestry.may_declare(name):
                return True
        return False

    def reaches_concrete(cls: str, name: str) -> bool:
        return any(
            concretely_declares(ancestor, name)
            for ancestor in index.c3_mro(cls)
            if ancestor in index.classes_by_fqn
        )

    effective_abstract_cache: dict[str, bool] = {}

    def is_effectively_abstract(cls: str) -> bool:
        """Whether `cls` cannot be instantiated: either it declares an abstract
        member itself (`record.is_abstract`) or inherits an unimplemented
        `@abstractmethod` from an ancestor in its head C3 MRO (e.g. after
        hoisting an `@abstractmethod` onto a newly added parent class)."""

        cached = effective_abstract_cache.get(cls)
        if cached is not None:
            return cached
        record = index.classes_by_fqn[cls]
        if record.is_abstract:
            effective_abstract_cache[cls] = True
            return True
        implemented: set[str] = set()
        result = False
        for ancestor in index.c3_mro(cls):
            anc_record = index.classes_by_fqn.get(ancestor)
            if anc_record is None:
                continue
            for field_rec in anc_record.dataclass_fields:
                implemented.add(field_rec[0])
            implemented.update(instance_writes.get(ancestor, ()))
            for member in anc_record.members:
                m_name = member[0]
                if m_name in implemented:
                    continue
                if member[4]:
                    result = True
                    break
                implemented.add(m_name)
            if result:
                break
        effective_abstract_cache[cls] = result
        return result

    base_class_index: CompactClassFamilyIndex | None = None

    def base_ancestors(fqn: str) -> tuple[str, ...]:
        nonlocal base_class_index
        if base_class_index is None:
            base_class_index = _compact_class_family_index_for_modules(base_modules)
        return base_class_index.ancestor_symbols(fqn)

    def stranded(receiver: str, name: str) -> tuple[str, ...]:
        """The deleting classes whose concrete members, among what `receiver`
        can be at run time, no longer reach a concrete `name`. Only a class that
        was already `receiver` or one of its subclasses at the base can have lost
        `name` for its readers: a class that joins the family in this diff without
        the member deleted nothing from it."""

        owners: set[str] = set()
        for record in (index.classes_by_fqn[receiver], *index.all_subclasses(receiver)):
            if is_effectively_abstract(record.fqn):
                continue
            mro = index.c3_mro(record.fqn)
            lost = {
                owner
                for owner, names in deleted_by_class.items()
                if name in names and owner in mro
            }
            if not lost or reaches_concrete(record.fqn, name):
                continue
            if (
                record.fqn != receiver
                and receiver not in base_ancestors(record.fqn)
            ):
                continue
            owners |= lost
        return tuple(sorted(owners))

    builtin_attr_owners: tuple[type[object], ...] = (
        object,
        type,
        dict,
        list,
        set,
        frozenset,
        tuple,
        str,
        bytes,
        bytearray,
        int,
        float,
        bool,
        BaseException,
        Exception,
    )
    external_owner_cache: dict[str, bool] = {}
    repo_external_imports: frozenset[str] | None = None
    repo_external_symbol_fqns: frozenset[str] | None = None
    attr_member_types_cache: dict[str, tuple[str, ...]] | None = None
    source_path_cache: dict[str, Path | None] = {}
    unreadable_external_mod_cache: dict[str, bool] = {}

    def member_types_for_attr(attr_name: str) -> tuple[str, ...]:
        nonlocal attr_member_types_cache
        if attr_member_types_cache is None:
            by_attr: dict[str, set[str]] = defaultdict(set)
            for cls_fqn in index.classes_by_fqn:
                for member_name, (member_type, _elem_type) in index.class_member_types(cls_fqn).items():
                    if member_type:
                        by_attr[member_name].add(member_type)
            attr_member_types_cache = {
                k: tuple(sorted(v)) for k, v in by_attr.items()
            }
        return attr_member_types_cache.get(attr_name, ())

    def cached_external_source_path(mod_name: str) -> Path | None:
        if mod_name not in source_path_cache:
            source_path_cache[mod_name] = InstalledModule.source_path(mod_name)
        return source_path_cache[mod_name]

    def ensure_repo_external_catalog() -> tuple[frozenset[str], frozenset[str]]:
        nonlocal repo_external_imports, repo_external_symbol_fqns
        if repo_external_imports is not None and repo_external_symbol_fqns is not None:
            return repo_external_imports, repo_external_symbol_fqns
        scanned_roots = {m.module_name.split(".")[0] for m in head_modules}
        imports: set[str] = set()
        symbol_fqns: set[str] = set()
        for mod in index.modules:
            for target, imported_names, _line, _top_level in mod.import_edges:
                if not target:
                    continue
                top = target.split(".")[0]
                if top not in scanned_roots:
                    imports.add(target)
                    imports.add(top)
                    for imported_name in imported_names:
                        if imported_name and imported_name != "*":
                            symbol_fqns.add(f"{target}.{imported_name}")
        for cls_fqn in index.classes_by_fqn:
            for _member_name, (member_type, _elem_type) in index.class_member_types(cls_fqn).items():
                if member_type and member_type not in index.classes_by_fqn:
                    top = member_type.split(".")[0]
                    if top not in scanned_roots:
                        symbol_fqns.add(member_type)
        repo_external_imports = frozenset(imports)
        repo_external_symbol_fqns = frozenset(symbol_fqns)
        return repo_external_imports, repo_external_symbol_fqns

    def module_class_member_names(ext_mod: str, source_file: Path) -> frozenset[str]:
        try:
            st = source_file.stat()
        except OSError:
            return frozenset()
        cached_members = ResidentRepoStore.get_external_members(
            ext_mod, st.st_mtime_ns, st.st_size
        )
        if cached_members is not None:
            return cached_members
        parsed = InstalledModule.parsed(ext_mod)
        if parsed is None:
            cached_members = frozenset()
        else:
            collector = _DeclaredMemberNames(ext_mod)
            collector.visit(parsed.module)
            cached_members = frozenset(
                member_name
                for class_members in collector.names_by_class.values()
                for member_name in class_members
            )
        ResidentRepoStore.put_external_members(
            ext_mod, st.st_mtime_ns, st.st_size, cached_members
        )
        return cached_members

    reads_by_name = index.accesses_for_names(deleted_names, ReadAccess)

    def declared_by_imported_external(name: str) -> bool:
        """Whether a builtin type, a typed external receiver, or an installed/stdlib
        class or module imported by the repository declares a member named `name`
        (following re-exports, external MROs, dataclass fields, and `self.<name>` writes)."""

        cached = external_owner_cache.get(name)
        if cached is not None:
            return cached
        if any(hasattr(builtin_type, name) for builtin_type in builtin_attr_owners):
            external_owner_cache[name] = True
            return True
        for _p, _l, _s, _m, _h, _lp, r_recv in reads_by_name.get(name, ()):
            if not r_recv or r_recv in index.classes_by_fqn:
                continue
            ancestry = installed_external_ancestry(r_recv, unscanned, external_cache)
            if ancestry is None or ancestry.may_declare(name):
                external_owner_cache[name] = True
                return True
        ext_imports, ext_symbol_fqns = ensure_repo_external_catalog()
        for ext_fqn in ext_symbol_fqns:
            ancestry = installed_external_ancestry(ext_fqn, unscanned, external_cache)
            if ancestry is not None and name in ancestry.member_names:
                external_owner_cache[name] = True
                return True
        found = False
        for ext_mod in ext_imports:
            source_file = cached_external_source_path(ext_mod)
            if source_file is None or not source_file.is_file():
                continue
            if name in module_class_member_names(ext_mod, source_file):
                found = True
                break
        external_owner_cache[name] = found
        return found

    def chained_tail_stranded_owners(hint: str, name: str) -> tuple[str, ...] | None:
        """When an untyped read is a chained attribute access `x.<attr>.<name>` (e.g.
        `stream_kwargs.viewer_transport.host`), consult the declared types of `<attr>` across
        the repository: `()` means served, a non-empty tuple lists stranded owners, and `None`
        means inconclusive."""

        if "." not in hint:
            return None
        tail_attr = hint.rsplit(".", 1)[-1]
        if not tail_attr.isidentifier() or tail_attr in ("self", "cls"):
            return None
        candidate_types = member_types_for_attr(tail_attr)
        if not candidate_types:
            return None
        internal_types = tuple(t for t in candidate_types if t in index.classes_by_fqn)
        external_types = tuple(t for t in candidate_types if t not in index.classes_by_fqn)
        for ext_fqn in external_types:
            ancestry = installed_external_ancestry(ext_fqn, unscanned, external_cache)
            if ancestry is None or ancestry.may_declare(name):
                return ()
        if internal_types and not external_types:
            return tuple(
                sorted({owner for cls in internal_types for owner in stranded(cls, name)})
            )
        return None

    scanned_top_roots = frozenset(m.module_name.split(".")[0] for m in head_modules)
    modules_by_resolved_path = {
        str(Path(mod.source_path).resolve()): mod for mod in index.modules
    }
    importers_by_mod: dict[str, set[str]] = defaultdict(set)
    for mod in index.modules:
        for imported_mod in mod.all_internal_imports:
            importers_by_mod[imported_mod].add(mod.import_name)

    def untouched_disconnected_external_module(
        source_path: Path, owners: tuple[str, ...]
    ) -> bool:
        """Whether `source_path` is untouched by this diff, imports an unreadable external
        dependency (e.g. optional `omero.gateway` not installed in the analyzing venv), and
        has no import or reference coupling to any deleting class's module."""

        resolved_str = str(source_path)
        if resolved_str in changed_paths:
            return False
        read_mod = modules_by_resolved_path.get(resolved_str)
        if read_mod is None:
            return False
        has_unreadable_ext = unreadable_external_mod_cache.get(read_mod.source_path)
        if has_unreadable_ext is None:
            has_unreadable_ext = any(
                cached_external_source_path(target) is None
                for target, _names, _line, _top in read_mod.import_edges
                if target and target.split(".")[0] not in scanned_top_roots
            )
            unreadable_external_mod_cache[read_mod.source_path] = has_unreadable_ext
        if not has_unreadable_ext:
            return False
        deleting_mods = {owner.rsplit(".", 1)[0] for owner in owners}
        if read_mod.import_name in deleting_mods:
            return False
        if not deleting_mods.isdisjoint(read_mod.all_internal_imports):
            return False
        if not deleting_mods.isdisjoint(importers_by_mod.get(read_mod.import_name, ())):
            return False
        if any(
            str(Path(ref_path).resolve()) == resolved_str
            for owner in owners
            for ref_path, *_ in index.references_to(owner, short_name=owner.rsplit(".", 1)[-1])
        ):
            return False
        return True

    findings: list[RefactorFinding] = []
    for name in sorted(deleted_names):
        for path, line, scope, _mode, hint, _loop, receiver in reads_by_name.get(name, ()):
            source_path = Path(path).resolve()
            if not source_path.is_relative_to(resolved_root):
                continue
            if receiver in index.classes_by_fqn:
                owners = stranded(receiver, name)
                if not owners:
                    continue
                receiver_text = f"a receiver typed `{receiver}`"
                no_owner_text = "no class in that family declares it any more"
            elif not receiver:
                chain_owners = chained_tail_stranded_owners(hint, name)
                if chain_owners is not None:
                    if not chain_owners:
                        continue
                    owners = chain_owners
                    receiver_text = f"a chained attribute receiver `{hint}`"
                    no_owner_text = "no class in that family declares it any more"
                elif (
                    name not in declared_anywhere
                    and not declared_by_imported_external(name)
                ):
                    owners = tuple(
                        owner for owner, names in deleted_by_class.items() if name in names
                    )
                    if untouched_disconnected_external_module(source_path, owners):
                        continue
                    receiver_text = "an untyped receiver"
                    no_owner_text = "no class in the repository declares or assigns it any more"
                else:
                    continue
            else:
                continue
            rel_path = source_path.relative_to(resolved_root).as_posix()
            findings.append(
                DeletedMemberRead(
                    location=f"{rel_path}:{line}",
                    scope=scope,
                    expression=f"{hint}.{name}",
                    member=name,
                    owners=owners,
                    receiver_text=receiver_text,
                    no_owner_text=no_owner_text,
                ).finding()
            )
    return tuple(findings)


_DECLARATION_FILE_NAMES = ("pyproject.toml", "setup.cfg", "setup.py", ".gitmodules")
"""The project declarations NRA reads beside the modules it parses (`DeclaredRoot`,
`python_module_identity`, the entry-point and installed-owner detectors): in each module's
directory and every directory above it, up to the filesystem root, as the nearest-`pyproject`
walk goes."""


_MAX_PRIOR_BASELINE_DIFF_FILES = 32


def _project_prior_commit_modules(
    repo_root: Path,
    base_modules: ParsedModuleSet,
    analysis_roots: tuple[Path, ...],
    source_policy: PythonSourcePathPolicy,
    *,
    prior_commit: str,
    target_commit: str,
    expected_base_sources: str,
    max_changed_files: int = _MAX_PRIOR_BASELINE_DIFF_FILES,
) -> ParsedModuleSet | None:
    """Reconstruct a prior baseline commit's ParsedModuleSet in O(changed_files) from `base_modules`."""

    try:
        changes = _GitPythonDiffChanges.from_commit_range(
            repo_root,
            prior_commit,
            target_commit,
        )
    except (OSError, RuntimeError, ValueError):
        return None
    touched_count = len(
        set(changes.restore_from_base) | set(changes.added_since_base)
    )
    if touched_count == 0 or touched_count > max_changed_files:
        return None
    try:
        prior_sources = _git_show_batch(
            repo_root,
            prior_commit,
            changes.restore_from_base,
        )
    except (OSError, RuntimeError, ValueError):
        return None
    prior_modules = _project_base_modules(
        repo_root,
        base_modules,
        analysis_roots,
        source_policy,
        git_changes=changes,
        untracked_paths=(),
        base_sources=prior_sources,
    )
    if relative_module_sources_digest(prior_modules, analysis_roots) != expected_base_sources:
        base_ids = frozenset(id(module) for module in base_modules.modules)
        for module in prior_modules.modules:
            if id(module) not in base_ids:
                module.release_family_batches()
        return None
    return prior_modules


def _module_sources_digest(modules: ParsedModuleSet) -> str:
    """Which modules a scan read and what each said: their paths (resolved, and as a build
    names them), module names, and the source signatures the parse cache computes for them."""

    digest = hashlib.blake2s(digest_size=16)
    for entry in sorted(
        (module.resolved_file_path, module.file_path, module.module_name, module.source_signature)
        for module in modules
    ):
        digest.update(("\0".join(entry) + "\n").encode())
    return digest.hexdigest()


def _declaration_files_digest(modules: ParsedModuleSet) -> str:
    """The content of every project declaration file in a directory holding one of `modules`,
    or above one."""

    directories = {
        directory
        for module in modules
        for directory in Path(module.resolved_file_path).parents
    }
    digest = hashlib.blake2s(digest_size=16)
    for directory in sorted(directories):
        for name in _DECLARATION_FILE_NAMES:
            declaration = directory / name
            if declaration.is_file():
                digest.update(f"{declaration}\0".encode())
                digest.update(hashlib.blake2s(declaration.read_bytes(), digest_size=16).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class DiffReportKey(
    ForkPointIdentity, DiffReportContext,
    ReuseKey[DiffBaseReport],
):
    """What a `--diff-base` report reads, so an identical gate in the heavy-run server is
    answered again instead of run again: the checkout, the ref as written (the report prints
    it) and the fork point it resolves to now, what git says changed since then, the requested
    paths, the content of every module the head side parsed and of every project declaration
    beside them, the complete captured query-reader records and shards, the arguments that
    shape the report, and the NRA code making it. The captured Git identities also
    participate because the report exposes them even when source bytes are unchanged."""

    base_ref: str
    git_changes: tuple[tuple[str, ...], ...]
    module_sources: str
    query_readers: QueryIndexIdentity
    declarations: str
    prove_recipes: bool = False

    def reused(self, value: DiffBaseReport) -> DiffBaseReport:
        print(
            f"nra: answered from an identical --diff-base run in this server (fork point "
            f"{self.fork_point[:8]}); its Wall line shows that run's timings",
            file=sys.stderr,
            flush=True,
        )
        return value

    def matches_diff_sources(
        self, repo_root: str, fork_point: str, module_sources: str
    ) -> bool:
        return (
            self.repo_root == repo_root
            and self.fork_point == fork_point
            and self.module_sources == module_sources
        )


def run_diff_base_analysis(
    requested_paths: Sequence[Path],
    *,
    base_ref: str,
    config: DetectorConfig,
    source_policy: PythonSourcePathPolicy,
    cache_dir: Path | None,
    use_parse_cache: bool,
    analysis_workers: int,
    auto_context_root: bool,
    context_roots: Sequence[Path] = (),
    class_complete: bool = False,
    target_class_tokens: Sequence[str] = (),
    require_compression: bool = False,
    min_net_reduction: int | None = None,
    prove_recipes: bool = False,
    min_gone: int | None = None,
    drain_plan: bool = False,
) -> DiffBaseReport:
    """Analyze changed Python files against `base_ref` and classify NEW/GONE/UNCHANGED."""

    t_start = time.perf_counter()
    invocation = DiffInvocation(
        requested_paths=tuple(str(path) for path in requested_paths),
        working_directory=str(ExecutionWorkingDirectory.current()),
        context_roots=tuple(str(path) for path in context_roots),
        auto_context_root=auto_context_root,
        class_complete=class_complete,
        target_class_tokens=tuple(target_class_tokens),
        use_parse_cache=use_parse_cache,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        analysis_workers=analysis_workers,
    )
    environment = ReportEnvironment.capture()
    explicit_class_detector_ids = resolve_detector_ids_for_class_tokens(
        target_class_tokens, config=config
    )
    submitted = DiffInputSelection.current().resolve(invocation, base_ref, source_policy)
    repo_root = submitted.submitted_ref.repo_root
    base_commit = submitted.submitted_ref.merge_base
    git_changes = submitted.changes
    untracked_paths = submitted.untracked_paths
    diff_scope = submitted.diff_scope
    requested_context_roots = submitted.context_roots
    changed_files = diff_scope.changed_files
    if not changed_files:
        empty_class_complete: ClassCompleteAuditReport | None = None
        if explicit_class_detector_ids:
            empty_class_complete = run_class_zero_audit(
                requested_paths,
                target_class_tokens=target_class_tokens,
                config=config,
                source_policy=source_policy,
                cache_dir=cache_dir,
                use_parse_cache=use_parse_cache,
                auto_context_root=auto_context_root,
                context_roots=requested_context_roots,
            )
        elif class_complete:
            empty_class_complete = ClassCompleteAuditReport(
                checked_detector_ids=(),
                survivors=(),
                audit_seconds=0.0,
            )
        empty_report = DiffBaseReport.empty(
            base_ref=base_ref,
            base_commit=base_commit,
            repo_root=str(repo_root),
            total_seconds=round(time.perf_counter() - t_start, 3),
            class_complete=empty_class_complete,
            omitted_changed_files=diff_scope.omitted_changed_files,
            inputs=DiffInputReceipt(
                invocation=invocation, environment=environment, analysis_roots=(),
                head=None, base=None, project_declarations_identity=None,
                submitted_git_ref=submitted.submitted_ref,
                source_policy=submitted.source_policy, untracked_paths=untracked_paths,
                head_files=diff_scope.head_files, base_files=diff_scope.base_files,
                config=config,
            ),
        )
        if (min_gone is not None and min_gone > 0) or drain_plan:
            return replace(
                empty_report,
                yield_gate=evaluate_yield_gate(
                    actual_gone=0,
                    min_gone=min_gone or 0,
                    drain_plan=drain_plan,
                    autofix_coverage=AutoFixPlanCoverage(),
                ),
            )
        return empty_report

    head_scope = submitted.head_scope
    base_scope = submitted.base_scope
    anchor_scope = head_scope if head_scope is not None else base_scope
    assert anchor_scope is not None
    anchor_analysis_root = anchor_scope.analysis_roots[0]

    with ScanCache.isolated_scope():
        with InstalledModule.cached_for_parse_cache(
            parse_cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            scanned=anchor_analysis_root,
        ):
            t_head = time.perf_counter()
            head_modules = parse_python_module_roots(
                anchor_scope.analysis_roots,
                cache_dir=cache_dir,
                use_parse_cache=use_parse_cache,
                source_policy=source_policy,
            )
            head_input = DiffSourceInput.captured(head_modules, _module_sources_digest(head_modules))
            analysis_root_strings = tuple(str(path) for path in anchor_scope.analysis_roots)
            declarations_digest = _declaration_files_digest(head_modules)

            def _load_head_query_index(
                retention: QueryRetentionPolicy | None = None,
            ) -> RepositoryQueryIndex:
                return RepositoryQueryIndex.from_inputs(
                    repo_root,
                    include_tests=True,
                    parsed_modules=head_modules.modules,
                    parsed_source_type=CapturedSourceQuerySource,
                    complete_parsed_modules=(
                        anchor_scope.analysis_roots == (repo_root,)
                        and not RepositoryQueryIndex.vendored_import_bases(repo_root)
                    ),
                    retention=retention,
                )

            effective_prove_recipes = bool(
                prove_recipes
                or require_compression
                or (min_net_reduction is not None and min_net_reduction > 0)
            )

            def _make_report_key(query_readers: QueryIndexIdentity) -> DiffReportKey:
                return DiffReportKey(
                    submitted_git_ref=submitted.submitted_ref,
                    repo_root=str(repo_root),
                    base_ref=base_ref,
                    fork_point=base_commit,
                    invocation=invocation,
                    environment=environment,
                    analysis_roots=analysis_root_strings,
                    git_changes=(
                        git_changes.present_in_head,
                        git_changes.restore_from_base,
                        git_changes.added_since_base,
                        tuple(f"{old}\0{new}" for old, new in sorted(git_changes.renamed.items())),
                    ),
                    untracked_paths=untracked_paths,
                    head_files=diff_scope.head_files,
                    base_files=diff_scope.base_files,
                    module_sources=head_input.identity,
                    query_readers=query_readers,
                    declarations=declarations_digest,
                    prove_recipes=effective_prove_recipes,
                    config=config,
                    source_policy=source_policy,
                    code=detector_suite_semantic_identity(),
                )

            deferred_query_readers: list[QueryIndexIdentity] = []
            eager_head_query_index: RepositoryQueryIndex | None = (
                _load_head_query_index()
                if ResultReuse.reports.has_matching(
                    lambda key: key.matches_diff_sources(
                        str(repo_root), base_commit, head_input.identity
                    )
                )
                else None
            )

            def report() -> DiffBaseReport:
                """The report over the parsed head: both sides' findings and every
                diff-only gate."""

                head_preparation_seconds = time.perf_counter() - t_head
                t_projection = time.perf_counter()
                base_modules = _project_base_modules(
                    repo_root,
                    head_modules,
                    base_scope.analysis_roots if base_scope is not None else anchor_scope.analysis_roots,
                    source_policy,
                    git_changes=git_changes,
                    untracked_paths=untracked_paths,
                    base_sources=submitted.base_sources,
                )
                base_input = DiffSourceInput.captured(base_modules, _module_sources_digest(base_modules))
                base_preparation_seconds = time.perf_counter() - t_projection
                base_state = SourceTexts(tuple(base_modules))
                current_inputs = PythonModuleInputs.current()
                baseline_inputs: PythonModuleInputs = current_inputs
                if isinstance(current_inputs, SubmittedSourceCorpus):
                    overridden_paths = frozenset(
                        path for path, _name, _text in base_state.state
                    )
                    excluded_paths = frozenset(
                        str((repo_root / rel).resolve())
                        for rel in (*git_changes.added_since_base, *untracked_paths)
                    ) | frozenset(
                        str(repo_root / rel)
                        for rel in (*git_changes.added_since_base, *untracked_paths)
                    )
                    base_bytes_by_path: dict[str, bytes] = {}
                    for rel, text in submitted.base_sources.items():
                        encoded = text.encode("utf-8")
                        base_bytes_by_path[str(repo_root / rel)] = encoded
                        base_bytes_by_path[str((repo_root / rel).resolve())] = encoded
                    baseline_inputs = current_inputs.for_baseline_providers(
                        overridden_paths=overridden_paths,
                        excluded_paths=excluded_paths,
                        base_bytes_by_path=base_bytes_by_path,
                        exclude_tests=not source_policy.include_tests,
                    )
                changed_file_set = frozenset(changed_files)
                relocated_symbols = _RelocatedSymbols.from_modules(
                    head_modules,
                    base_modules,
                    repo_root=repo_root,
                    changed_files=changed_file_set,
                )
                pending_type_errors = start_type_errors_written(
                    head_modules,
                    base_modules,
                    repo_root,
                    git_changes.renamed,
                    ForkPointKey.of(
                        repo_root=str(repo_root),
                        fork_point=base_commit,
                        base=base_state,
                        code=type_checker_semantic_identity(),
                        baseline_inputs=baseline_inputs,
                    ),
                    baseline_inputs=baseline_inputs,
                    relocated_symbols=relocated_symbols.head_to_base_fqns,
                )
                head_class_index_holder = _HeadClassFamilyIndexHolder(head_modules)
                with pending_type_errors.overlapping():
                    t_head_analysis = time.perf_counter()
                    head_analysis_cache_dir = ParseCacheDirectory(
                        parse_cache_dir=cache_dir,
                        use_parse_cache=use_parse_cache,
                    ).analysis_cache_dir

                    base_cache_dir = head_analysis_cache_dir
                    commit_baseline_key: DiffCommitBaselineKey | None = None
                    root_by_label: dict[str | None, Path] = {}
                    requested_labels: tuple[str | None, ...] = ()
                    preloaded_normalized_base: tuple[RefactorFinding, ...] | None = None
                    if base_scope is not None:
                        commit_baseline_key = DiffCommitBaselineKey.from_base_snapshot(
                            fork_point=base_commit,
                            repo_root=repo_root,
                            base_scope=base_scope,
                            base_modules=base_modules,
                            declaration_names=_DECLARATION_FILE_NAMES,
                            config=config,
                            source_policy=source_policy,
                            code=detector_suite_semantic_identity(),
                        )
                        root_by_label = {
                            checkout_relative_path(root, base_scope.analysis_roots): root
                            for root in base_scope.report_roots
                        }
                        requested_labels = (
                            tuple(root_by_label) if root_by_label else (None,)
                        )
                        preloaded_normalized_base = diff_baseline_store_peek_cached_roots(
                            (base_cache_dir,) if base_cache_dir is not None else (),
                            commit_baseline_key,
                            requested_labels,
                        )

                    head_findings_raw: tuple[RefactorFinding, ...] = ()
                    if head_scope is None:
                        head_findings: tuple[RefactorFinding, ...] = ()
                    else:
                        head_carry_forward: (
                            Callable[[], Mapping[str, tuple[RefactorFinding, ...]]] | None
                        ) = None
                        if preloaded_normalized_base is not None and base_scope is not None:
                            _preloaded_base = preloaded_normalized_base
                            _base_scope = base_scope
                            _head_scope = head_scope

                            def _carry_forward_to_head() -> Mapping[
                                str, tuple[RefactorFinding, ...]
                            ]:
                                return carry_forward_pure_compact_detector_findings(
                                    source_modules=base_modules,
                                    target_modules=head_modules,
                                    source_findings_raw=_preloaded_base,
                                    source_scope=_base_scope,
                                    target_scope=_head_scope,
                                    config=config,
                                    source_findings_repo_root=repo_root,
                                )

                            head_carry_forward = _carry_forward_to_head
                        with ScanCache.isolated_scope():
                            StructuralProgress('Analyzing head detectors').publish()
                            head_result = analyze_modules_with_cache(
                                head_scope.analysis_roots,
                                head_modules,
                                config,
                                analysis_cache_dir=head_analysis_cache_dir,
                                analysis_workers=analysis_workers,
                                source_policy=source_policy,
                                report_scope=head_scope,
                                carry_forward_findings=head_carry_forward,
                            )
                            head_findings_raw = tuple(head_result.findings)
                            head_findings = tuple(
                                _normalize_finding_paths(finding, repo_root)
                                for finding in head_findings_raw
                            )
                            if preloaded_normalized_base is not None or base_scope is None:
                                head_class_index_holder.index()
                        needs_fresh_base = (
                            preloaded_normalized_base is None and base_scope is not None
                        )
                        base_shared_ids = (
                            frozenset(id(module) for module in base_modules.modules)
                            if needs_fresh_base
                            else frozenset()
                        )
                        deferred_head_batch_releases: tuple[ParsedModule, ...] = (
                            tuple(
                                module
                                for module in head_modules.modules
                                if id(module) not in base_shared_ids
                            )
                            if needs_fresh_base and head_scope is not None
                            else ()
                        )
                        release_differing_head_batches_now = (
                            needs_fresh_base and head_scope is None
                        )
                        for module in head_modules.modules:
                            module.release_transient_ast_caches()
                            if (
                                release_differing_head_batches_now
                                and id(module) not in base_shared_ids
                            ):
                                module.release_family_batches()
                        if needs_fresh_base:
                            ResidentRepoStore.trim_between_sides()
                            gc.collect(1)
                            release_process_heap_pages()
                    head_seconds = round(
                        head_preparation_seconds + time.perf_counter() - t_head_analysis, 3,
                    )

                    t_base = time.perf_counter()
                    if base_scope is None:
                        base_findings: tuple[RefactorFinding, ...] = ()
                    else:
                        assert commit_baseline_key is not None
                        if preloaded_normalized_base is not None:
                            normalized_base = preloaded_normalized_base
                        else:
                            StructuralProgress('Analyzing baseline detectors').publish()

                            def _compute_missing_base_findings(
                                missing_labels: tuple[str | None, ...],
                            ) -> dict[str | None, tuple[RefactorFinding, ...]]:
                                missing_scope = (
                                    base_scope
                                    if missing_labels == (None,)
                                    else AnalysisPathScope(
                                        analysis_roots=base_scope.analysis_roots,
                                        report_roots=tuple(
                                            root_by_label[label] for label in missing_labels
                                        ),
                                    )
                                )
                                prior_lookup: (
                                    tuple[Path, DiffCommitBaselineKey, tuple[str | None, ...]]
                                    | None
                                ) = (
                                    (base_cache_dir, commit_baseline_key, tuple(missing_labels))
                                    if base_cache_dir is not None
                                    and commit_baseline_key is not None
                                    and missing_labels
                                    else None
                                )
                                base_carry_forward: (
                                    Callable[[], Mapping[str, tuple[RefactorFinding, ...]]]
                                    | None
                                ) = None
                                if head_scope is not None or prior_lookup is not None:
                                    _src_head_scope = head_scope
                                    _prior_lookup = prior_lookup

                                    def _carry_forward_to_base() -> Mapping[
                                        str, tuple[RefactorFinding, ...]
                                    ]:
                                        carried: dict[str, tuple[RefactorFinding, ...]] = {}
                                        try:
                                            if _src_head_scope is not None:
                                                carried.update(
                                                    carry_forward_pure_compact_detector_findings(
                                                        source_modules=head_modules,
                                                        target_modules=base_modules,
                                                        source_findings_raw=head_findings_raw,
                                                        source_scope=_src_head_scope,
                                                        target_scope=missing_scope,
                                                        config=config,
                                                    )
                                                )
                                            if _prior_lookup is not None:
                                                prior_cache_dir, target_commit_key, prior_roots = _prior_lookup
                                                prior_entry = diff_baseline_store_load_shared_prior(
                                                    prior_cache_dir,
                                                    target_commit_key,
                                                    prior_roots,
                                                )
                                                if prior_entry is not None:
                                                    prior_commit_key, prior_findings = prior_entry
                                                    prior_modules = _project_prior_commit_modules(
                                                        repo_root,
                                                        base_modules,
                                                        missing_scope.analysis_roots,
                                                        source_policy,
                                                        prior_commit=prior_commit_key.fork_point,
                                                        target_commit=target_commit_key.fork_point,
                                                        expected_base_sources=prior_commit_key.base_sources,
                                                    )
                                                    if prior_modules is not None:
                                                        try:
                                                            carried.update(
                                                                carry_forward_pure_compact_detector_findings(
                                                                    source_modules=prior_modules,
                                                                    target_modules=base_modules,
                                                                    source_findings_raw=prior_findings,
                                                                    source_scope=missing_scope,
                                                                    target_scope=missing_scope,
                                                                    config=config,
                                                                    source_findings_repo_root=repo_root,
                                                                    exclude_detector_ids=frozenset(carried),
                                                                )
                                                            )
                                                        finally:
                                                            for module in prior_modules.modules:
                                                                if id(module) not in base_shared_ids:
                                                                    module.release_family_batches()
                                            return carried
                                        finally:
                                            for module in deferred_head_batch_releases:
                                                module.release_family_batches()

                                    base_carry_forward = _carry_forward_to_base
                                with ScanCache.isolated_scope():
                                    StructuralProgress('Running baseline detector analysis').publish()
                                    base_result = analyze_modules_with_cache(
                                        missing_scope.analysis_roots,
                                        base_modules,
                                        config,
                                        analysis_cache_dir=base_cache_dir,
                                        analysis_workers=analysis_workers,
                                        source_policy=source_policy,
                                        report_scope=missing_scope,
                                        cache_identity_policy=ModuleSnapshotAnalysisCacheIdentity,
                                        carry_forward_findings=base_carry_forward,
                                    )
                                for module in base_modules.modules:
                                    module.release_transient_ast_caches()
                                    module.release_family_batches(
                                        keep=(CompactModuleClassProjectionFamily,)
                                    )
                                _reclaim_diff_base_memory()
                                if len(missing_labels) == 1:
                                    return {
                                        missing_labels[0]: tuple(
                                            _normalize_finding_paths(finding, repo_root)
                                            for finding in base_result.findings
                                        )
                                    }
                                per_root_scopes = tuple(
                                    (
                                        label,
                                        AnalysisPathScope(
                                            analysis_roots=base_scope.analysis_roots,
                                            report_roots=(root_by_label[label],),
                                        ),
                                    )
                                    for label in missing_labels
                                )
                                return {
                                    label: tuple(
                                        sort(
                                            _normalize_finding_paths(finding, repo_root)
                                            for finding in root_scope.filter_findings(
                                                base_result.findings
                                            )
                                        )
                                    )
                                    for label, root_scope in per_root_scopes
                                }

                            try:
                                normalized_base = diff_baseline_store_recall_roots(base_cache_dir, 
                                    commit_baseline_key,
                                    requested_labels,
                                    _compute_missing_base_findings,
                                )
                            finally:
                                for module in deferred_head_batch_releases:
                                    module.release_family_batches()
                        base_findings = (
                            tuple(
                                finding.with_normalized_paths(git_changes.head_path)
                                for finding in normalized_base
                            )
                            if git_changes.renamed
                            else normalized_base
                        )
                    base_seconds = round(base_preparation_seconds + time.perf_counter() - t_base, 3)


                    StructuralProgress('Comparing findings and checking surviving cross-file references').publish()
                    new_findings, gone_findings, unchanged_findings = _diff_normalized_findings(
                        head_findings,
                        base_findings,
                        changed_files=changed_file_set,
                        relocated=relocated_symbols,
                    )
                    gone_findings, surviving_unchanged = (
                        _filter_surviving_cross_file_gone_findings(
                            gone_findings,
                            head_modules,
                            config=config,
                            repo_root=repo_root,
                            changed_files=changed_file_set,
                            analysis_roots=anchor_scope.analysis_roots,
                            analysis_cache_dir=head_analysis_cache_dir,
                            analysis_workers=analysis_workers,
                            source_policy=source_policy,
                        )
                    )
                    new_findings, unlocked_cascade_findings = _split_unlocked_cascade_findings(
                        new_findings,
                        gone_findings,
                        base_modules=base_modules,
                        head_modules=head_modules,
                    )
                    unchanged_count = len(unchanged_findings) + surviving_unchanged
                    class_complete_report: ClassCompleteAuditReport | None = None
                    if class_complete or explicit_class_detector_ids:
                        StructuralProgress('Checking complete class coverage').publish()
                        audit_detector_ids = tuple(
                            sorted(
                                {
                                    *(
                                        finding.detector_id
                                        for finding in gone_findings
                                        if class_complete
                                    ),
                                    *explicit_class_detector_ids,
                                }
                            )
                        )
                        class_complete_report = _run_class_complete_audit_on_modules(
                            head_modules,
                            detector_ids=audit_detector_ids,
                            config=config,
                            repo_root=repo_root,
                            analysis_roots=anchor_scope.analysis_roots,
                            analysis_cache_dir=head_analysis_cache_dir,
                            analysis_workers=analysis_workers,
                            source_policy=source_policy,
                        )

                    StructuralProgress('Inspecting touched symbols and class families').publish()
                    changed_lines_by_file, whole_files = submitted.changed_lines, submitted.whole_files
                    touched_symbol_existing = _touched_symbol_existing_findings(
                        unchanged_findings,
                        head_modules,
                        repo_root=repo_root,
                        changed_lines_by_file=changed_lines_by_file,
                        whole_files=whole_files,
                    )
                    head_import_graph = SourceModuleImportGraph.of_modules(head_modules)
                    base_import_graph = SourceModuleImportGraph.of_modules(base_modules)
                    partial_class_survivors: tuple[RefactorFinding, ...] = ()
                    unrelated_class_survivor_count = 0
                    if gone_findings and class_complete_report is None:
                        import_only_changed_files = _import_only_changed_files(
                            head_modules,
                            repo_root=repo_root,
                            changed_lines_by_file=changed_lines_by_file,
                            whole_files=whole_files,
                        )
                        partial_class_survivors, unrelated_class_survivor_count = (
                            partition_partial_class_survivors(
                                unchanged_findings=unchanged_findings,
                                gone_findings=gone_findings,
                                changed_file_set=changed_file_set,
                                import_only_changed_files=import_only_changed_files,
                                head_import_graph=head_import_graph,
                                head_class_index=head_class_index_holder.index(),
                                repo_root=repo_root,
                            )
                        )
                    touched_family_contexts = _build_touched_family_contexts(
                        head_modules,
                        repo_root=repo_root,
                        changed_lines_by_file=changed_lines_by_file,
                        whole_files=whole_files,
                        class_index_holder=head_class_index_holder,
                    )
                    partial_family_callouts = _build_partial_family_sweep_callouts(
                        head_modules,
                        base_modules,
                        repo_root=repo_root,
                        changed_lines_by_file=changed_lines_by_file,
                        whole_files=whole_files,
                        changed_file_set=changed_file_set,
                        class_index_holder=head_class_index_holder,
                        relocated=relocated_symbols,
                    )
                    StructuralProgress('Comparing structure and checking dependency cycles').publish()
                    size_delta = compute_changed_code_size_delta(
                        repo_root=repo_root,
                        head_modules=head_modules,
                        base_modules=base_modules,
                        changed_files=changed_files,
                    )
                    structural_delta = StructuralCouplingDelta.from_module_sets(
                        head_modules,
                        base_modules,
                        repo_root=repo_root,
                        changed_files=changed_files,
                        size_delta=size_delta,
                    )
                    cycle_findings = _newly_introduced_top_level_cycle_findings(
                        head_modules,
                        base_modules,
                        repo_root=repo_root,
                        changed_files=changed_files,
                        head_graph=head_import_graph,
                        base_graph=base_import_graph,
                    )
                    StructuralProgress('Checking orphaned attribute readers').publish()
                    head_query_index: RepositoryQueryIndex | None = eager_head_query_index
                    if head_query_index is None and changed_files:
                        for module in head_modules.modules:
                            if _relative_posix(module.resolved_file_path, repo_root) not in changed_file_set:
                                module.release_transient_ast_caches()
                        base_keep_rel = changed_file_set | frozenset(git_changes.restore_from_base)
                        for module in base_modules.modules:
                            if _relative_posix(module.resolved_file_path, repo_root) not in base_keep_rel:
                                module.release_transient_ast_caches()
                        _reclaim_diff_base_memory()
                        head_query_index = _load_head_query_index(
                            retention=_diff_query_retention_policy(
                                repo_root,
                                head_modules,
                                base_modules,
                                changed_files,
                            ),
                        )
                        deferred_query_readers.append(head_query_index.captured_identity())
                    if head_query_index is not None:
                        orphaned_reader_findings = _newly_orphaned_attribute_read_findings(
                            head_modules,
                            base_modules,
                            index=head_query_index,
                            changed_files=changed_files,
                        )
                        StructuralProgress('Checking newly written member references').publish()
                        stale_read_findings = _newly_written_index_findings(
                            head_modules,
                            base_modules,
                            index=head_query_index,
                            changed_files=changed_files,
                            renamed=git_changes.renamed,
                            relocated=relocated_symbols,
                        )
                        if eager_head_query_index is None:
                            head_query_index = None
                            _reclaim_diff_base_memory()
                    else:
                        orphaned_reader_findings = ()
                        stale_read_findings = ()
                    StructuralProgress('Checking newly written expressions and declarations').publish()
                    existed_at_base = frozenset(submitted.base_sources)
                    moved_from = git_changes.base_path_of
                    base_sources_by_path = {
                        path: submitted.base_sources[moved_from.get(path, path)]
                        for path in changed_files
                        if moved_from.get(path, path) in existed_at_base
                    }
                    head_by_path = tuple(
                        (_relative_posix(str(module.path), repo_root), module) for module in head_modules
                    )
                    head_path_set = frozenset(path for path, _ in head_by_path)
                    renamed_sources = frozenset(moved_from.values())
                    deleted_base_paths = tuple(
                        sorted(
                            path
                            for path in submitted.base_sources
                            if path not in head_path_set and path not in renamed_sources
                        )
                    )
                    text_gate_base_sources = dict(base_sources_by_path)
                    for path in changed_files:
                        contrib_rels = (
                            relocated_symbols.contributor_rel_paths_by_head_rel.get(path, frozenset())
                            if relocated_symbols is not None
                            else frozenset()
                        )
                        extra_base_paths = tuple(
                            dict.fromkeys((*sorted(contrib_rels), *deleted_base_paths))
                        )
                        if not extra_base_paths:
                            continue
                        parts = [base_sources_by_path[path]] if path in base_sources_by_path else []
                        for base_rel in extra_base_paths:
                            contrib_src = submitted.base_sources.get(base_rel)
                            if contrib_src is not None:
                                parts.append(contrib_src)
                        if parts:
                            text_gate_base_sources[path] = "\n".join(parts)
                    base_changed_rel_set = changed_file_set | frozenset(git_changes.restore_from_base)
                    base_changed_by_path = tuple(
                        (rel, module)
                        for module in base_modules
                        if (rel := _relative_posix(str(module.path), repo_root)) in base_changed_rel_set
                    )
                    written_text_findings = tuple(
                        _normalize_finding_paths(written.finding(), repo_root)
                        for written in (
                            *unresolved_names_written(repo_root, changed_files, base_sources_by_path),
                            *string_identity_written(
                                head_by_path, frozenset(changed_files), text_gate_base_sources
                            ),
                            *repeated_measurements_written(
                                head_by_path, frozenset(changed_files), text_gate_base_sources
                            ),
                            *remembered_facts_written(
                                head_by_path, frozenset(changed_files), text_gate_base_sources
                            ),
                            *spelled_locations_written(
                                head_by_path,
                                frozenset(changed_files),
                                base_sources_by_path,
                                DeclaredRoot.project_name(repo_root),
                                base_changed_modules=base_changed_by_path,
                            ),
                            *pending_type_errors.finish(),
                        )
                    )
                StructuralProgress('Checking implementation adoption and factories').publish()
                uncovered_root_entries = anchor_scope.uncovered_context_root_details()
                uncovered_roots = tuple(entry.root for entry in uncovered_root_entries)
                adoption_gate_findings, unverified_zero_callers = (
                    _newly_introduced_adoption_and_factory_findings(
                        head_modules,
                        base_modules,
                        repo_root=repo_root,
                        changed_files=changed_files,
                        class_index_holder=head_class_index_holder,
                        base_relocation_files=git_changes.restore_from_base,
                        uncovered_context_roots=uncovered_roots,
                    )
                )

                widening_findings = newly_introduced_type_widening_findings(
                    repo_root=repo_root,
                    head_modules=head_modules,
                    base_modules=base_modules,
                    changed_files=changed_files,
                )
                split_record = detect_uncompressed_hierarchy_split(
                    size_delta,
                    gone_findings,
                    head_findings=head_findings,
                    changed_files=changed_files,
                    provenance=(head_class_index_holder.index(), repo_root),
                )
                cross_repo_delta = compute_cross_repo_prod_net_loc(
                    size_delta.loc_delta,
                    requested_context_roots,
                    primary_repo_root=repo_root,
                )
                split_findings: tuple[RefactorFinding, ...] = (
                    (
                        UncompressedHierarchySplit(
                            location=SourceLocation(
                                split_record.rel_path,
                                split_record.line,
                                split_record.symbol,
                            ),
                            record=split_record,
                        ).finding(),
                    )
                    if split_record is not None
                    else ()
                )
                gen_tax_records = detect_generalization_tax(
                    size_delta,
                    repo_root=repo_root,
                    head_modules=head_modules,
                    changed_files=changed_files,
                    context_roots=requested_context_roots,
                    cross_repo_net_loc=cross_repo_delta,
                )
                gen_tax_findings: tuple[RefactorFinding, ...] = tuple(
                    GeneralizationTax(
                        location=SourceLocation(rec.rel_path, rec.line, rec.symbol),
                        record=rec,
                    ).finding()
                    for rec in gen_tax_records
                )
                thin_leaf_records = size_delta.detect_thin_leaf_creation(
                    repo_root=repo_root,
                    head_modules=head_modules,
                )
                thin_leaf_findings: tuple[RefactorFinding, ...] = tuple(
                    ThinLeafCreation(
                        location=SourceLocation(rec.rel_path, rec.line, rec.symbol),
                        record=rec,
                    ).finding()
                    for rec in thin_leaf_records
                )
                extra_diff_findings = (
                    *cycle_findings,
                    *widening_findings,
                    *split_findings,
                    *gen_tax_findings,
                    *thin_leaf_findings,
                    *adoption_gate_findings,
                    *orphaned_reader_findings,
                    *stale_read_findings,
                    *written_text_findings,
                )
                if extra_diff_findings:
                    new_findings = (*new_findings, *extra_diff_findings)
                proactive_clean_clusters, proactive_taint_reports = (
                    compute_proactive_stratum_nudges(
                        head_import_graph=head_import_graph,
                        repo_root=repo_root,
                        changed_files=changed_files,
                        stratum_graph=DeclaredRoot.stratum_graph_for(repo_root),
                    )
                )
                next_related_batch = _build_next_related_unedited_batch(
                    unchanged_findings=unchanged_findings,
                    gone_findings=gone_findings,
                    changed_files=changed_files,
                    touched_family_contexts=touched_family_contexts,
                    head_import_graph=head_import_graph,
                    repo_root=repo_root,
                )
                co_relocation_clusters = compute_co_relocation_clusters(
                    head_import_graph=head_import_graph,
                    base_import_graph=base_import_graph,
                    repo_root=repo_root,
                    changed_files=changed_files,
                )
                seam_growth_comparisons = compute_seam_growth_comparisons(
                    head_modules=head_modules,
                    base_modules=base_modules,
                    head_import_graph=head_import_graph,
                    base_import_graph=base_import_graph,
                    repo_root=repo_root,
                    changed_files=changed_files,
                )
                compression_required = require_compression or (
                    min_net_reduction is not None and min_net_reduction > 0
                )
                achieved_composition = (
                    certify_nominal_composition_compression(
                        base_modules=base_modules,
                        head_modules=head_modules,
                    )
                    if compression_required
                    else None
                )
                # Shed baseline/detector caches and transient ASTs before recipe proving
                # so `_build_diff_refactor_frontier` does not stack onto the diff heap.
                for module in (*head_modules, *base_modules):
                    module.release_transient_ast_caches()
                head_class_index_holder.release()
                del base_import_graph, head_import_graph
                ScanCache.clear_active()
                ResidentRepoStore.trim_post_job(run_gc=False)
                _reclaim_diff_base_memory()

                diff_frontier = _build_diff_refactor_frontier(
                    (*new_findings, *partial_class_survivors, *touched_symbol_existing),
                    repo_root,
                    head_modules=head_modules,
                    query_index=None,
                    analysis_cache_dir=head_analysis_cache_dir,
                    prove_recipes=effective_prove_recipes,
                )
                for module in head_modules:
                    module.release_transient_ast_caches()
                ScanCache.clear_active()
                ResidentRepoStore.trim_post_job(run_gc=False)
                _reclaim_diff_base_memory()

                return DiffBaseReport(
                    base_ref=base_ref,
                    base_commit=base_commit,
                    repo_root=str(repo_root),
                    changed_files=changed_files,
                    head_finding_count=len(head_findings) + len(extra_diff_findings) + surviving_unchanged,
                    base_finding_count=len(base_findings),
                    unchanged_count=unchanged_count,
                    new_findings=new_findings,
                    gone_findings=gone_findings,
                    head_seconds=head_seconds,
                    base_seconds=base_seconds,
                    total_seconds=round(time.perf_counter() - t_start, 3),
                    structural_delta=structural_delta,
                    touched_symbol_existing=touched_symbol_existing,
                    touched_family_contexts=touched_family_contexts,
                    partial_family_callouts=partial_family_callouts,
                    omitted_changed_files=diff_scope.omitted_changed_files,
                    partial_class_survivors=partial_class_survivors,
                    unrelated_class_survivor_count=unrelated_class_survivor_count,
                    next_related_batch=next_related_batch,
                    co_relocation_clusters=co_relocation_clusters,
                    clean_sibling_clusters=proactive_clean_clusters,
                    transitive_taint_reports=proactive_taint_reports,
                    seam_growth_comparisons=seam_growth_comparisons,
                    unlocked_cascade_findings=unlocked_cascade_findings,
                    refactor_frontier=diff_frontier,
                    autofix_coverage=_compute_autofix_plan_coverage(
                        gone_findings=gone_findings,
                        remaining_findings=(*unchanged_findings, *new_findings),
                    ),
                    yield_gate=None,
                    cross_repo_net_loc=cross_repo_delta,
                    compression_gate=(
                        evaluate_compression_gate(
                            size_delta,
                            min_net_reduction=min_net_reduction or 0,
                            certified_mdl_savings=(
                                float(achieved_composition.certified_description_length_savings)
                                if achieved_composition is not None
                                else 0.0
                            ),
                            gone_finding_count=len(gone_findings),
                            cross_repo_net_loc=cross_repo_delta,
                        )
                        if compression_required
                        else None
                    ),
                    class_complete=class_complete_report,
                    unverified_zero_caller_candidates=unverified_zero_callers,
                    uncovered_context_roots=tuple(
                        _relative_posix(str(root), repo_root) for root in uncovered_roots
                    ),
                    uncovered_context_root_details=tuple(
                        UncoveredContextRootDetail(
                            root=_relative_posix(str(entry.root), repo_root),
                            relation=entry.relation,
                            triggered_by=tuple(
                                _relative_posix(str(src), repo_root)
                                for src in entry.triggered_by
                            ),
                            suggested_with=f"--with {_relative_posix(str(entry.root), repo_root)}",
                            reason=(
                                f"{'enclosing package' if entry.relation == 'enclosing_package' else 'sibling package'} "
                                f"of {', '.join(_relative_posix(str(src), repo_root) for src in entry.triggered_by)}; "
                                f"pass `--with {_relative_posix(str(entry.root), repo_root)}`"
                            ),
                        )
                        for entry in uncovered_root_entries
                    ),
                    inputs=DiffInputReceipt(
                        invocation=invocation, environment=environment,
                        analysis_roots=analysis_root_strings, head=head_input,
                        base=base_input, project_declarations_identity=declarations_digest,
                        submitted_git_ref=submitted.submitted_ref,
                        source_policy=submitted.source_policy, untracked_paths=untracked_paths,
                        head_files=diff_scope.head_files, base_files=diff_scope.base_files,
                        config=config,
                    ),
                )

            if eager_head_query_index is not None:
                report_key = _make_report_key(eager_head_query_index.captured_identity())
                result_report = ResultReuse.reports.recall(report_key, report)
            else:
                built_report = report()
                result_report = (
                    ResultReuse.reports.recall(
                        _make_report_key(deferred_query_readers[0]),
                        lambda: built_report,
                    )
                    if deferred_query_readers
                    else built_report
                )
        if (min_gone is not None and min_gone > 0) or drain_plan:
            return replace(
                result_report,
                yield_gate=evaluate_yield_gate(
                    actual_gone=len(result_report.gone_findings),
                    min_gone=min_gone or 0,
                    drain_plan=drain_plan,
                    autofix_coverage=result_report.autofix_coverage or AutoFixPlanCoverage(),
                ),
            )
        return result_report


def _installed_nra_version() -> str:
    try:
        return package_version("nominal-refactor-advisor")
    except PackageNotFoundError:
        return "unknown"


def _diff_base_receipt_directory() -> Path:
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    state_root = Path(xdg_state) if xdg_state else Path.home() / ".local" / "state"
    return state_root / "nra" / "receipts"


def write_clean_diff_base_receipt(
    report: DiffBaseReport,
    requested_paths: Sequence[Path],
) -> Path | None:
    """Atomically record a merge-gate receipt when a clean HEAD passes `--diff-base --fail-on-new`."""

    if not report.is_clean_pass():
        return None
    repo_root = Path(report.repo_root).resolve()
    try:
        porcelain = _run_git(repo_root, ("status", "--porcelain"))
        if porcelain.strip():
            return None
        head_sha = _run_git(repo_root, ("rev-parse", "HEAD")).strip()
    except RuntimeError:
        return None
    if not head_sha:
        return None
    rel_paths = [
        _relative_posix(str(path.resolve()), repo_root) for path in requested_paths
    ]
    payload = {
        "head": head_sha,
        "base": report.base_commit,
        "new": 0,
        "paths": rel_paths,
        "nra": _installed_nra_version(),
    }
    receipt_dir = _diff_base_receipt_directory()
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_dir / f"{head_sha}.json"
    _replace_atomically(
        receipt_path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return receipt_path


def _diff_baseline_store_entry_path(analysis_cache_dir: Path, key: DiffRootBaselineKey) -> Path:
    token = key.cache_token
    return analysis_cache_dir / "diff-baselines" / token[:2] / f"{token}.pkl"


def diff_baseline_store_load(analysis_cache_dir: Path, key: DiffRootBaselineKey) -> tuple[RefactorFinding, ...] | None:
    path = _diff_baseline_store_entry_path(analysis_cache_dir, key)
    try:
        saved_key, findings = pickle.loads(path.read_bytes())
        if saved_key != key:
            return None
        return tuple(findings)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, TypeError, ValueError):
        return None


def _diff_baseline_store_latest_slot_path(
    analysis_cache_dir: Path,
    key: DiffRootBaselineKey,
) -> Path:
    token = key.latest_slot_token
    return analysis_cache_dir / "diff-baselines" / "latest" / token[:2] / f"{token}.pkl"


def _diff_baseline_store_load_exact_latest_prior(
    analysis_cache_dir: Path,
    target_key: DiffRootBaselineKey,
) -> tuple[DiffRootBaselineKey, tuple[RefactorFinding, ...]] | None:
    """Load the most recently cached baseline from a different commit for an exact report-root slot."""

    path = _diff_baseline_store_latest_slot_path(analysis_cache_dir, target_key)
    try:
        saved_key: DiffRootBaselineKey = pickle.loads(path.read_bytes())
        if (
            saved_key.latest_slot_identity() != target_key.latest_slot_identity()
            or saved_key.commit.fork_point == target_key.commit.fork_point
        ):
            return None
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, TypeError, ValueError):
        return None
    findings = diff_baseline_store_load(analysis_cache_dir, saved_key)
    if findings is None:
        return None
    return (saved_key, findings)


def diff_baseline_store_load_latest_prior(
    analysis_cache_dir: Path,
    target_key: DiffRootBaselineKey,
) -> tuple[DiffRootBaselineKey, tuple[RefactorFinding, ...]] | None:
    """Load the most recently cached prior-commit baseline for target_key or a covering ancestor."""

    exact = _diff_baseline_store_load_exact_latest_prior(analysis_cache_dir, target_key)
    if exact is not None:
        return exact
    return target_key.resolve_latest_prior_from_covering_root(
        lambda covering_key: _diff_baseline_store_load_exact_latest_prior(
            analysis_cache_dir, covering_key
        )
    )


def diff_baseline_store_load_shared_prior(
    analysis_cache_dir: Path,
    commit_key: DiffCommitBaselineKey,
    report_roots: Sequence[str | None],
) -> tuple[DiffCommitBaselineKey, tuple[RefactorFinding, ...]] | None:
    """Load a single prior commit's cached baseline covering all requested report roots."""

    target_root_keys = _diff_baseline_store_root_keys(commit_key, report_roots)
    if not target_root_keys:
        return None
    if len(target_root_keys) == 1:
        single_prior = diff_baseline_store_load_latest_prior(
            analysis_cache_dir, target_root_keys[0]
        )
        if single_prior is None:
            return None
        prior_key, prior_findings = single_prior
        return (prior_key.commit, prior_findings)
    latest_by_root: dict[
        str | None, tuple[DiffRootBaselineKey, tuple[RefactorFinding, ...]]
    ] = {}
    candidate_commits: list[DiffCommitBaselineKey] = []
    seen_commits: set[DiffCommitBaselineKey] = set()
    for target_key in target_root_keys:
        prior_entry = diff_baseline_store_load_latest_prior(
            analysis_cache_dir, target_key
        )
        if prior_entry is None:
            return None
        prior_key, prior_findings = prior_entry
        latest_by_root[target_key.report_root] = (prior_key, prior_findings)
        if prior_key.commit not in seen_commits:
            seen_commits.add(prior_key.commit)
            candidate_commits.append(prior_key.commit)
    ordered_roots = tuple(key.report_root for key in target_root_keys)
    cache_dirs = (analysis_cache_dir,)
    for candidate_commit in candidate_commits:
        candidate_root_keys = _diff_baseline_store_root_keys(
            candidate_commit, ordered_roots
        )
        resolved: dict[
            ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]
        ] = {}
        missing_keys: list[DiffRootBaselineKey] = []
        for candidate_key in candidate_root_keys:
            loaded_prior_key, loaded_prior_findings = latest_by_root[
                candidate_key.report_root
            ]
            if loaded_prior_key == candidate_key:
                resolved[candidate_key] = loaded_prior_findings
            else:
                missing_keys.append(candidate_key)
        if missing_keys:
            load_covering = _diff_baseline_store_covering_loader(
                cache_dirs, missing_keys
            )
            all_covered = True
            for candidate_key in missing_keys:
                persisted = diff_baseline_store_load(analysis_cache_dir, candidate_key)
                if persisted is None:
                    persisted = candidate_key.resolve_from_covering_root(load_covering)
                if persisted is None:
                    all_covered = False
                    break
                resolved[candidate_key] = persisted
            if not all_covered:
                continue
        return (
            candidate_commit,
            _diff_baseline_store_combine_root_findings(candidate_root_keys, resolved),
        )
    return None


def diff_baseline_store_store(analysis_cache_dir: Path, key: DiffRootBaselineKey, findings: tuple[RefactorFinding, ...]) -> None:
    path = _diff_baseline_store_entry_path(analysis_cache_dir, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    _replace_atomically(
        path, pickle.dumps((key, findings), protocol=pickle.HIGHEST_PROTOCOL)
    )
    latest_path = _diff_baseline_store_latest_slot_path(analysis_cache_dir, key)
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    _replace_atomically(
        latest_path, pickle.dumps(key, protocol=pickle.HIGHEST_PROTOCOL)
    )


def _diff_baseline_store_combine_root_findings(root_keys: tuple[DiffRootBaselineKey, ...], resolved: Mapping[ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]]) -> tuple[RefactorFinding, ...]:
    if len(root_keys) == 1:
        return resolved[root_keys[0]]
    unique_findings: list[RefactorFinding] = []
    seen: set[RefactorFinding] = set()
    for key in root_keys:
        for finding in resolved[key]:
            unnumbered = (
                finding if not finding.occurrence else replace(finding, occurrence=0)
            )
            if unnumbered not in seen:
                seen.add(unnumbered)
                unique_findings.append(unnumbered)
    return tuple(sort(unique_findings))


def _diff_baseline_store_root_keys(commit_key: DiffCommitBaselineKey, report_roots: Sequence[str | None]) -> tuple[DiffRootBaselineKey, ...]:
    ordered_roots = tuple(dict.fromkeys(report_roots))
    return tuple(
        DiffRootBaselineKey(commit=commit_key, report_root=root) for root in ordered_roots
    )


def _diff_baseline_store_covering_loader(
    analysis_cache_dirs: Sequence[Path],
    candidate_keys: Sequence[DiffRootBaselineKey],
) -> Callable[[DiffRootBaselineKey], tuple[RefactorFinding, ...] | None]:
    """Return a memoized loader for covering ancestor / whole-commit baselines across RAM and disk."""
    all_covering = tuple(
        dict.fromkeys(
            covering_key
            for key in candidate_keys
            for covering_key in key.covering_keys()
        )
    )
    in_memory = ResultReuse.baselines.peek_many(all_covering) if all_covering else {}
    checked: dict[DiffRootBaselineKey, tuple[RefactorFinding, ...] | None] = {
        covering_key: in_memory[covering_key]
        for covering_key in all_covering
        if covering_key in in_memory
    }

    def load_covering(
        covering_key: DiffRootBaselineKey,
    ) -> tuple[RefactorFinding, ...] | None:
        if covering_key in checked:
            return checked[covering_key]
        loaded: tuple[RefactorFinding, ...] | None = None
        for cache_dir in analysis_cache_dirs:
            loaded = diff_baseline_store_load(cache_dir, covering_key)
            if loaded is not None:
                ResultReuse.baselines.remember(
                    ((cast(ReuseKey[object], covering_key), loaded),)
                )
                break
        checked[covering_key] = loaded
        return loaded

    return load_covering


def diff_baseline_store_peek_cached_roots(analysis_cache_dirs: tuple[Path, ...], commit_key: DiffCommitBaselineKey, report_roots: Sequence[str | None]) -> tuple[RefactorFinding, ...] | None:
    root_keys = _diff_baseline_store_root_keys(commit_key, report_roots)
    if not root_keys:
        return ()
    recalled = ResultReuse.baselines.peek_many(root_keys)
    resolved: dict[ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]] = dict(
        recalled
    )
    missing_keys = tuple(key for key in root_keys if key not in resolved)
    if not missing_keys:
        return _diff_baseline_store_combine_root_findings(root_keys, resolved)
    load_covering = _diff_baseline_store_covering_loader(
        analysis_cache_dirs, missing_keys
    )
    remembered_hits: list[tuple[ReuseKey[object], object]] = []
    for key in missing_keys:
        persisted = next(
            (loaded for cache_dir in analysis_cache_dirs if (loaded := diff_baseline_store_load(cache_dir, key)) is not None),
            None,
        )
        if persisted is None:
            persisted = key.resolve_from_covering_root(load_covering)
        if persisted is None:
            return None
        resolved[key] = persisted
        remembered_hits.append((cast(ReuseKey[object], key), persisted))
    if remembered_hits:
        ResultReuse.baselines.remember(remembered_hits)
    return _diff_baseline_store_combine_root_findings(root_keys, resolved)


def diff_baseline_store_recall_roots(
    analysis_cache_dir: Path | None,
    commit_key: DiffCommitBaselineKey,
    report_roots: Sequence[str | None],
    compute_missing: Callable[
        [tuple[str | None, ...]], Mapping[str | None, tuple[RefactorFinding, ...]]
    ],
) -> tuple[RefactorFinding, ...]:
    root_keys = _diff_baseline_store_root_keys(commit_key, report_roots)
    if not root_keys:
        return ()
    root_key_by_reuse: dict[ReuseKey[tuple[RefactorFinding, ...]], DiffRootBaselineKey] = {
        key: key for key in root_keys
    }

    def load_or_compute_missing(
        missing_reuse_keys: tuple[ReuseKey[tuple[RefactorFinding, ...]], ...],
    ) -> dict[ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]]:
        resolved: dict[ReuseKey[tuple[RefactorFinding, ...]], tuple[RefactorFinding, ...]] = {}
        still_missing: list[DiffRootBaselineKey] = []
        for reuse_key in missing_reuse_keys:
            key = root_key_by_reuse[reuse_key]
            persisted = None if analysis_cache_dir is None else diff_baseline_store_load(analysis_cache_dir, key)
            if persisted is not None:
                resolved[key] = persisted
            else:
                still_missing.append(key)
        if still_missing:
            cache_dirs = () if analysis_cache_dir is None else (analysis_cache_dir,)
            load_covering = _diff_baseline_store_covering_loader(
                cache_dirs, still_missing
            )
            remaining: list[DiffRootBaselineKey] = []
            for key in still_missing:
                sliced = key.resolve_from_covering_root(load_covering)
                if sliced is None:
                    remaining.append(key)
                    continue
                if analysis_cache_dir is not None:
                    diff_baseline_store_store(analysis_cache_dir, key, sliced)
                resolved[key] = sliced
            still_missing = remaining
        if still_missing:
            computed = compute_missing(tuple(key.report_root for key in still_missing))
            for key in still_missing:
                findings = tuple(computed.get(key.report_root, ()))
                if analysis_cache_dir is not None:
                    diff_baseline_store_store(analysis_cache_dir, key, findings)
                resolved[key] = findings
        return resolved

    recalled = ResultReuse.baselines.recall_many(root_keys, load_or_compute_missing)
    return _diff_baseline_store_combine_root_findings(root_keys, recalled)
