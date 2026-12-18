"""Near-duplicate multi-clause template string and sibling method body detector (P164).

Catches:
1. Multi-clause f-string / string template literals (e.g. Qt QSS stylesheets, HTML, SQL,
   formatted blocks) copied across methods/classes with only selector IDs, interpolation
   variable names, or numeric dimensions varied.
2. Near-verbatim sibling method bodies sharing a common repository base class where two
   subclasses duplicate the same method body with minor attribute/constant edits.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import (
    AstFreeCollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_CLAUSE_SPLIT_RE = re.compile(r"[\n;}]+")
_WHITESPACE_RE = re.compile(r"\s+")
_SELECTOR_ID_RE = re.compile(r"#[A-Za-z_][A-Za-z0-9_-]*")
_UNIT_DIM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:px|em|rem|pt|vh|vw|%)\b")
_SELF_ATTR_RE = re.compile(r"\bself\.[A-Za-z_][A-Za-z0-9_]*")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")

_MIN_TEMPLATE_RAW_LEN = 120
_MIN_CLAUSE_LEN = 14
_MIN_TEMPLATE_CLAUSES = 4
_MIN_SHARED_CLAUSES = 4
_STRONG_SHARED_CLAUSES = 5
_MIN_TEMPLATE_CONTAINMENT = 0.50
_MAX_CLAUSE_DOC_FREQ = 24

_MIN_SIBLING_BODY_LINES = 6
_MIN_SIBLING_BODY_JACCARD = 0.72
_MAX_SIBLING_PAIR_SCAN = 200


@dataclass(frozen=True, slots=True)
class TemplateBlockRecord(FastSlottedState):
    """One normalized multi-clause string or f-string template inside a function/method."""

    location: SourceLocation
    clauses: tuple[str, ...]

    def shares_structure_with(self, other: TemplateBlockRecord) -> bool:
        """True when two template blocks share enough normalized clauses to be copies of one template."""
        if not self.clauses or not other.clauses:
            return False
        left_set = frozenset(self.clauses)
        right_set = frozenset(other.clauses)
        shared_count = len(left_set & right_set)
        if shared_count < _MIN_SHARED_CLAUSES:
            return False
        containment = shared_count / min(len(left_set), len(right_set))
        return containment >= _MIN_TEMPLATE_CONTAINMENT or shared_count >= _STRONG_SHARED_CLAUSES


@dataclass(frozen=True, slots=True)
class SiblingMethodBodyRecord(FastSlottedState):
    """Normalized non-trivial statement-line fingerprint for one concrete class method."""

    location: SourceLocation
    normalized_lines: tuple[str, ...]

    @property
    def owner_and_method(self) -> tuple[str, str]:
        owner, _, method = self.location.symbol.rpartition(".")
        return owner, method


@dataclass(frozen=True, slots=True)
class NearDuplicateTemplateModuleProjection(FastSlottedState):
    """Single-pass AST-free per-module summary for P164."""

    file_path: str
    module_name: str
    template_blocks: tuple[TemplateBlockRecord, ...]
    sibling_methods: tuple[SiblingMethodBodyRecord, ...]


def _normalize_template_clauses(raw_template: str) -> tuple[str, ...]:
    """Split a rendered template into structural clauses, normalizing IDs, dimensions, and spacing."""
    if len(raw_template) < _MIN_TEMPLATE_RAW_LEN:
        return ()
    clauses: list[str] = []
    seen: set[str] = set()
    for part in _CLAUSE_SPLIT_RE.split(raw_template):
        cleaned = _WHITESPACE_RE.sub(" ", part).strip()
        if len(cleaned) < _MIN_CLAUSE_LEN:
            continue
        norm = _SELECTOR_ID_RE.sub("#ID", cleaned)
        norm = _UNIT_DIM_RE.sub("N", norm)
        if len(_WORD_TOKEN_RE.findall(norm)) < 2:
            continue
        if norm not in seen:
            seen.add(norm)
            clauses.append(norm)
    return tuple(clauses)


class _UnparseLineBoundCounter(ast.NodeVisitor):
    """Exact upper bound on `ast.unparse(stmt).splitlines()` count, stopping at `_limit`.

    Simple statements never emit literal newlines under `ast.unparse` (string constants use
    `repr()`). Compound statements emit one header line per clause plus their nested bodies,
    and nested `def`/`class` definitions can emit multiline docstrings so they conservatively
    satisfy the threshold.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self.count = 0

    def _visit_stmts(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if self.count >= self._limit:
                return
            self.visit(stmt)

    def generic_visit(self, node: ast.AST) -> None:
        del node
        self.count += 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node
        self.count = self._limit

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.count = self._limit

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.count = self._limit

    def _visit_loop_or_if(
        self, body: Sequence[ast.stmt], orelse: Sequence[ast.stmt]
    ) -> None:
        self.count += 1 + (1 if orelse else 0)
        if self.count < self._limit:
            self._visit_stmts(body)
        if orelse and self.count < self._limit:
            self._visit_stmts(orelse)

    def visit_If(self, node: ast.If) -> None:
        self._visit_loop_or_if(node.body, node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self._visit_loop_or_if(node.body, node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_loop_or_if(node.body, node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop_or_if(node.body, node.orelse)

    def visit_With(self, node: ast.With) -> None:
        self.count += 1
        if self.count < self._limit:
            self._visit_stmts(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.count += 1
        if self.count < self._limit:
            self._visit_stmts(node.body)

    def _visit_try(self, node: ast.Try | ast.TryStar) -> None:
        self.count += (
            1
            + len(node.handlers)
            + (1 if node.orelse else 0)
            + (1 if node.finalbody else 0)
        )
        if self.count < self._limit:
            self._visit_stmts(node.body)
        for handler in node.handlers:
            if self.count >= self._limit:
                return
            self._visit_stmts(handler.body)
        if node.orelse and self.count < self._limit:
            self._visit_stmts(node.orelse)
        if node.finalbody and self.count < self._limit:
            self._visit_stmts(node.finalbody)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_try(node)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._visit_try(node)

    def visit_Match(self, node: ast.Match) -> None:
        self.count += 1 + len(node.cases)
        for case in node.cases:
            if self.count >= self._limit:
                return
            self._visit_stmts(case.body)

    @classmethod
    def can_reach_min_lines(cls, stmts: Sequence[ast.stmt], limit: int) -> bool:
        counter = cls(limit)
        counter._visit_stmts(stmts)
        return counter.count >= limit


def _normalize_body_lines(stmts: Sequence[ast.stmt]) -> tuple[str, ...]:
    """Extract normalized non-docstring statement lines for near-duplicate sibling matching."""
    effective_stmts = (
        stmts[1:] if stmts and _is_docstring_stmt(stmts[0]) else stmts
    )
    if not _UnparseLineBoundCounter.can_reach_min_lines(
        effective_stmts, _MIN_SIBLING_BODY_LINES
    ):
        return ()
    lines: list[str] = []
    for stmt in effective_stmts:
        rendered = ast.unparse(stmt)
        for raw_line in rendered.splitlines():
            cleaned = _WHITESPACE_RE.sub(" ", raw_line).strip()
            if len(cleaned) < 10:
                continue
            norm = _SELF_ATTR_RE.sub("self._ATTR", cleaned)
            norm = _SELECTOR_ID_RE.sub("#ID", norm)
            norm = _UNIT_DIM_RE.sub("N", norm)
            lines.append(norm)
    return tuple(dict.fromkeys(lines))


class _DocstringExprProbe(ShallowAstNodeProbe):
    is_docstring: bool = False

    def visit_Expr(self, node: ast.Expr) -> None:
        if _string_constant(node.value) is not None:
            self.is_docstring = True


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    probe = _DocstringExprProbe()
    probe.visit(stmt)
    return probe.is_docstring


class _TemplateTextRenderer(ShallowAstNodeProbe):
    """Render `ast.JoinedStr` or multi-clause `ast.Constant` into hole-normalized template text."""

    def __init__(self) -> None:
        self._parts: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        text = _string_constant(node)
        if text:
            self._parts.append(text)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        del node
        self._parts.append("<_>")

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        for value in node.values:
            self.visit(value)

    @classmethod
    def render(cls, node: ast.AST) -> str:
        renderer = cls()
        renderer.visit(node)
        return "".join(renderer._parts)


class _TemplateModuleCollector(ast.NodeVisitor):
    """Single-pass visitor extracting structured template literals and class method bodies."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_stack: list[str] = []
        self._func_stack: list[str] = []
        self._docstring_expr_ids: set[int] = set()
        self.template_blocks: list[TemplateBlockRecord] = []
        self.sibling_methods: list[SiblingMethodBodyRecord] = []

    def _current_class_symbol(self) -> str:
        if not self._class_stack:
            return ""
        return f"{self._module.module_name}.{'.'.join(self._class_stack)}"

    def _current_symbol(self) -> str:
        parts = (*self._class_stack, *self._func_stack)
        if not parts:
            return self._module.module_name
        return f"{self._module.module_name}.{'.'.join(parts)}"

    def _mark_docstring(self, body: Sequence[ast.stmt]) -> None:
        if body and _is_docstring_stmt(body[0]):
            self._docstring_expr_ids.add(id(body[0]))

    def _record_template_text(self, node: ast.expr, rendered: str) -> None:
        clauses = _normalize_template_clauses(rendered)
        if len(clauses) < _MIN_TEMPLATE_CLAUSES:
            return
        self.template_blocks.append(
            TemplateBlockRecord(
                location=SourceLocation(
                    self._module.file_path, node.lineno, self._current_symbol()
                ),
                clauses=clauses,
            )
        )

    def _record_template_node(self, node: ast.expr) -> None:
        if not self._func_stack:
            return
        self._record_template_text(node, _TemplateTextRenderer.render(node))

    def visit_Module(self, node: ast.Module) -> None:
        self._mark_docstring(node.body)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._mark_docstring(node.body)
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._mark_docstring(node.body)
        is_direct_method = bool(self._class_stack) and not self._func_stack
        is_dunder = node.name.startswith("__") and node.name.endswith("__")
        if is_direct_method and not is_dunder:
            norm_lines = _normalize_body_lines(node.body)
            if len(norm_lines) >= _MIN_SIBLING_BODY_LINES:
                self.sibling_methods.append(
                    SiblingMethodBodyRecord(
                        location=SourceLocation(
                            self._module.file_path,
                            node.lineno,
                            f"{self._current_class_symbol()}.{node.name}",
                        ),
                        normalized_lines=norm_lines,
                    )
                )
        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        if id(node) in self._docstring_expr_ids:
            return
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._record_template_node(node)
        # Do not descend into child Constant chunks of this JoinedStr

    def visit_Constant(self, node: ast.Constant) -> None:
        if not self._func_stack:
            return
        text = _string_constant(node)
        if text is None or len(text) < _MIN_TEMPLATE_RAW_LEN:
            return
        self._record_template_text(node, text)


class NearDuplicateTemplateModuleFamily(
    AstFreeCollectedFamily[NearDuplicateTemplateModuleProjection]
):
    """Per-module AST-free projection for P164."""

    item_type = NearDuplicateTemplateModuleProjection

    @classmethod
    def collect(
        cls, parsed_module: ParsedModule
    ) -> list[NearDuplicateTemplateModuleProjection]:
        if is_test_module_path(parsed_module.file_path):
            return []
        collector = _TemplateModuleCollector(parsed_module)
        collector.visit(parsed_module.module)
        if not collector.template_blocks and not collector.sibling_methods:
            return []
        return [
            NearDuplicateTemplateModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                template_blocks=tuple(collector.template_blocks),
                sibling_methods=tuple(collector.sibling_methods),
            )
        ]


def _in_scope(file_path: str, in_scope_paths: frozenset[str]) -> bool:
    return not in_scope_paths or file_path in in_scope_paths


def _match_template_duplicates(
    all_blocks: Sequence[TemplateBlockRecord],
    in_scope_paths: frozenset[str],
) -> tuple[list[tuple[str, tuple[SourceLocation, ...]]], set[tuple[str, str]]]:
    """Find in-scope template blocks sharing >= 4 structural clauses with another method/class."""
    clause_to_indices: dict[str, list[int]] = defaultdict(list)
    block_sets: list[frozenset[str]] = [frozenset(b.clauses) for b in all_blocks]
    for idx, cset in enumerate(block_sets):
        for clause in cset:
            clause_to_indices[clause].append(idx)

    matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
    flagged_methods: set[tuple[str, str]] = set()

    for idx, block in enumerate(all_blocks):
        if not _in_scope(block.location.file_path, in_scope_paths):
            continue
        owner_key = (block.location.file_path, block.location.symbol)
        if owner_key in flagged_methods:
            continue

        candidate_hits: dict[int, int] = defaultdict(int)
        for clause in block_sets[idx]:
            posting = clause_to_indices[clause]
            if len(posting) > _MAX_CLAUSE_DOC_FREQ:
                continue
            for other_idx in posting:
                if other_idx != idx:
                    candidate_hits[other_idx] += 1

        best_peers: list[tuple[int, float, int, tuple[str, ...]]] = []
        for other_idx, raw_shared in candidate_hits.items():
            if raw_shared < _MIN_SHARED_CLAUSES:
                continue
            other = all_blocks[other_idx]
            if other.location.symbol == block.location.symbol:
                continue
            shared = block_sets[idx] & block_sets[other_idx]
            shared_count = len(shared)
            if shared_count < _MIN_SHARED_CLAUSES:
                continue
            containment = shared_count / min(len(block_sets[idx]), len(block_sets[other_idx]))
            if containment < _MIN_TEMPLATE_CONTAINMENT and shared_count < _STRONG_SHARED_CLAUSES:
                continue
            best_peers.append((shared_count, containment, other_idx, tuple(sorted(shared))))

        if not best_peers:
            continue
        best_peers.sort(key=lambda item: (-item[0], -item[1], all_blocks[item[2]].location.symbol))
        top_shared, top_containment, top_idx, shared_clauses = best_peers[0]
        top_peer = all_blocks[top_idx]
        peer_names = ", ".join(
            f"`{all_blocks[p_idx].location.symbol}`" for _, _, p_idx, _ in best_peers[:3]
        )
        sample = "; ".join(shared_clauses[:2])
        if len(sample) > 110:
            sample = sample[:107] + "..."
        summary = (
            f"`{block.location.symbol}` duplicates a multi-clause template block with "
            f"{peer_names} ({top_shared} shared structural clause(s), "
            f"{top_containment:.0%} overlap; e.g. `{sample}`): hoist one parameterized "
            "template helper onto the shared owner/renderer and call it everywhere."
        )
        evidence = (block.location, top_peer.location)
        matches.append((summary, evidence))
        flagged_methods.add(owner_key)

    return matches, flagged_methods


def _match_sibling_body_duplicates(
    class_index: CompactClassFamilyIndex,
    all_methods: Sequence[SiblingMethodBodyRecord],
    in_scope_paths: frozenset[str],
    already_flagged: set[tuple[str, str]],
) -> list[tuple[str, tuple[SourceLocation, ...]]]:
    """Find concrete siblings under one repo base duplicating the same method body."""
    by_base_and_name: dict[tuple[str, str], list[SiblingMethodBodyRecord]] = defaultdict(list)
    for rec in all_methods:
        class_symbol, method_name = rec.owner_and_method
        for anc_sym in class_index.ancestor_symbols(class_symbol):
            if anc_sym in class_index.classes_by_symbol:
                by_base_and_name[(anc_sym, method_name)].append(rec)

    matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
    seen_method_keys: set[tuple[str, str]] = set(already_flagged)

    for (base_sym, method_name), recs in sorted(
        by_base_and_name.items(), key=lambda item: (len(item[1]), item[0])
    ):
        if len(recs) < 2 or len(recs) > _MAX_SIBLING_PAIR_SCAN:
            continue
        if in_scope_paths and not any(
            rec.location.file_path in in_scope_paths for rec in recs
        ):
            continue
        base_cls = class_index.classes_by_symbol.get(base_sym)
        base_label = base_cls.simple_name if base_cls else base_sym.rsplit(".", 1)[-1]
        line_sets = [frozenset(r.normalized_lines) for r in recs]
        line_lens = [len(s) for s in line_sets]
        for idx, rec in enumerate(recs):
            if not _in_scope(rec.location.file_path, in_scope_paths):
                continue
            mkey = (rec.location.file_path, rec.location.symbol)
            if mkey in seen_method_keys:
                continue
            rec_owner, _ = rec.owner_and_method
            rec_len = line_lens[idx]
            if rec_len == 0:
                continue
            peer_scores: list[tuple[float, SiblingMethodBodyRecord]] = []
            for other_idx, other in enumerate(recs):
                other_owner, _ = other.owner_and_method
                if other_idx == idx or other_owner == rec_owner:
                    continue
                other_len = line_lens[other_idx]
                if other_len == 0:
                    continue
                min_len = rec_len if rec_len < other_len else other_len
                max_len = other_len if rec_len < other_len else rec_len
                if min_len < _MIN_SIBLING_BODY_JACCARD * max_len:
                    continue
                union_len = len(line_sets[idx] | line_sets[other_idx])
                if union_len == 0:
                    continue
                jaccard = len(line_sets[idx] & line_sets[other_idx]) / union_len
                if jaccard >= _MIN_SIBLING_BODY_JACCARD:
                    peer_scores.append((jaccard, other))
            if not peer_scores:
                continue
            peer_scores.sort(key=lambda item: (-item[0], item[1].location.symbol))
            best_jaccard, best_peer = peer_scores[0]
            summary = (
                f"`{rec.location.symbol}` duplicates sibling method `{best_peer.location.symbol}` "
                f"under `{base_label}` ({best_jaccard:.0%} normalized body overlap across "
                f"{len(rec.normalized_lines)} line(s)): hoist `{method_name}` onto `{base_label}` "
                "and parameterize only the per-subclass difference."
            )
            matches.append((summary, (rec.location, best_peer.location)))
            seen_method_keys.add(mkey)

    return matches


class NearDuplicateTemplateBlockDetector(CompactClassIndexMultiProjectionDetector):
    """P164: Flag newly added or existing near-duplicate multi-clause templates & sibling method bodies."""

    detector_id = "near_duplicate_template_block"
    module_projection_families = (
        NearDuplicateTemplateModuleFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.NEAR_DUPLICATE_TEMPLATE_BLOCK,
        "Near-duplicate multi-clause template string or sibling method body",
        (
            "A method repeats a multi-clause template string (such as QSS/CSS/HTML/SQL f-strings "
            "varying only selector IDs, interpolation names, or dimensions) or a near-verbatim "
            "sibling method body already written in another class (IMPL-12). Factor one "
            "parameterized helper/hook on the shared owner or base class."
        ),
        "extract one parameterized template helper or hoisted base hook and call it from every copy",
        (
            "two methods sharing >= 4 normalized structural template clauses (>= 50% containment) "
            "or two concrete sibling methods under a shared base with >= 72% normalized body overlap"
        ),
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[NearDuplicateTemplateModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        sorted_projs = sorted(projections, key=lambda item: item.file_path)
        all_blocks = tuple(
            block for proj in sorted_projs for block in proj.template_blocks
        )
        all_methods = tuple(
            method for proj in sorted_projs for method in proj.sibling_methods
        )
        template_matches, flagged = _match_template_duplicates(all_blocks, in_scope_paths)
        sibling_matches = _match_sibling_body_duplicates(
            class_index, all_methods, in_scope_paths, flagged
        )
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in (*template_matches, *sibling_matches)
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = NearDuplicateTemplateModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    @classmethod
    def focused_prewarm_plan(
        cls,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> tuple[ParsedModuleSet, tuple[type[NearDuplicateTemplateModuleFamily], ...]] | None:
        in_scope = tuple(
            module
            for module in modules.modules
            if includes_path(module.path) and not is_test_module_path(module.file_path)
        )
        if not in_scope:
            return None
        return (ParsedModuleSet.of(in_scope), (NearDuplicateTemplateModuleFamily,))

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_modules = tuple(
            module
            for module in modules.modules
            if includes_path(module.path) and not is_test_module_path(module.file_path)
        )
        if not in_scope_modules:
            return []
        in_scope_paths = frozenset(module.file_path for module in in_scope_modules)
        CollectedFamilyCacheContext.preload_family_batches(
            in_scope_modules,
            NearDuplicateTemplateModuleFamily,
        )
        in_scope_projections = tuple(
            projection
            for module in in_scope_modules
            for projection in collect_family_items(
                module, NearDuplicateTemplateModuleFamily
            )
        )
        has_in_scope_blocks = any(
            projection.template_blocks for projection in in_scope_projections
        )
        in_scope_methods = tuple(
            method
            for projection in in_scope_projections
            for method in projection.sibling_methods
        )
        if not has_in_scope_blocks and not in_scope_methods:
            return []

        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        needed_peer_paths: set[str] = set()
        if has_in_scope_blocks:
            for module in modules.modules:
                if (
                    module.file_path in in_scope_paths
                    or is_test_module_path(module.file_path)
                ):
                    continue
                src = module.source
                if len(src) >= _MIN_TEMPLATE_RAW_LEN and ('"' in src or "'" in src):
                    needed_peer_paths.add(module.file_path)

        if in_scope_methods:
            wanted_methods_by_anc: dict[str, set[str]] = defaultdict(set)
            for rec in in_scope_methods:
                owner_sym, method_name = rec.owner_and_method
                for anc_sym in class_index.ancestor_symbols(owner_sym):
                    if anc_sym in class_index.classes_by_symbol:
                        wanted_methods_by_anc[anc_sym].add(method_name)
            classes_by_symbol = class_index.classes_by_symbol
            visited_peer_paths: set[str] = set(in_scope_paths) | needed_peer_paths
            for anc_sym, wanted_methods in wanted_methods_by_anc.items():
                for desc_sym in class_index.descendant_symbols(anc_sym):
                    desc_cls = classes_by_symbol.get(desc_sym)
                    if desc_cls is None:
                        continue
                    peer_path = desc_cls.file_path
                    if peer_path in visited_peer_paths or is_test_module_path(peer_path):
                        continue
                    if not wanted_methods.isdisjoint(desc_cls.method_names):
                        needed_peer_paths.add(peer_path)
                        visited_peer_paths.add(peer_path)

        peer_modules = tuple(
            module
            for module in modules.modules
            if module.file_path in needed_peer_paths
        )
        if peer_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                peer_modules,
                NearDuplicateTemplateModuleFamily,
            )
            peer_projections = tuple(
                projection
                for module in peer_modules
                for projection in collect_family_items(
                    module, NearDuplicateTemplateModuleFamily
                )
            )
            all_projections = (*in_scope_projections, *peer_projections)
        else:
            all_projections = in_scope_projections
        return self._build_all(class_index, all_projections, in_scope_paths)
