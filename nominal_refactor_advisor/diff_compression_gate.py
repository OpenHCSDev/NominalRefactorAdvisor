"""Anti-gaming MDL / code-size compression gates and leverage ranking for NRA."""

from __future__ import annotations

from nominal_refactor_advisor.report_text import LineReport

import ast
from collections import Counter
import subprocess
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.cache_checkout import relative_posix_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId

from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.semantic_description_length import (
    CompressionCertificate,
    SemanticCostVector,
)

_ADDITIVE_SPLIT_GAMING_PATTERNS: frozenset[PatternId] = frozenset({
    PatternId.BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT,
    PatternId.SIBLING_OVERRIDE_STEP,
    PatternId.SINGLE_CONSUMER_MIXIN,
    PatternId.OWN_STATE_BRANCH_ANSWER,
    PatternId.CONSTANT_SUBTYPE_ANSWER,
})


def _logical_loc(source: str) -> int:
    """Count non-blank, non-comment Python lines."""
    count = 0
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            count += 1
    return count


class _ModuleSizeVisitor(ast.NodeVisitor):
    """Counts AST nodes and collects declared class names with line numbers."""

    def __init__(self) -> None:
        self.node_count: int = 0
        self.classes: dict[str, int] = {}

    def generic_visit(self, node: ast.AST) -> None:
        self.node_count += 1
        super().generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.node_count += 1
        self.classes.setdefault(node.name, node.lineno)
        super().generic_visit(node)


@dataclass(frozen=True)
class CodeSizeDelta(DataclassJsonReport):
    """Shared net class-count, logical-LOC, and AST-node delta across changed modules."""

    class_delta: int = 0
    loc_delta: int = 0
    ast_node_delta: int = 0


@dataclass(frozen=True)
class ChangedCodeSizeDelta(CodeSizeDelta):
    """Exact net code-size and class-count delta across changed Python files."""

    added_classes: tuple[tuple[str, str, int], ...] = ()

    def detect_thin_leaf_creation(
        self,
        *,
        repo_root: Path,
        head_modules: Sequence[ParsedModule],
    ) -> tuple[ThinLeafCreationRecord, ...]:
        """Flag newly minted thin leaf subclasses/DTOs added to an already-dense family."""
        if self.class_delta <= 0 or not self.added_classes:
            return ()

        added_keys: frozenset[tuple[str, str]] = frozenset(
            (rel, name) for rel, name, _ in self.added_classes
        )
        added_rels: frozenset[str] = frozenset(rel for rel, _ in added_keys)
        non_test_modules: list[tuple[int, str, ParsedModule]] = []
        for idx, mod in enumerate(head_modules):
            rel = relative_posix_path(mod.resolved_file_path, repo_root)
            if not _is_test_relpath(rel):
                non_test_modules.append((idx, rel, mod))

        shapes_by_idx: dict[int, list[_ClassShape]] = {}
        subclassed_names: set[str] = set()
        added_shapes: list[_ClassShape] = []

        for idx, rel, mod in non_test_modules:
            if rel not in added_rels:
                continue
            collector = _ClassShapeCollector(rel)
            collector.visit(mod.module)
            shapes_by_idx[idx] = collector.shapes
            for shape in collector.shapes:
                subclassed_names.update(shape.bases)
                loc = shape.location
                if (loc.file_path, loc.symbol) in added_keys:
                    added_shapes.append(shape)

        thin_added = [
            shape
            for shape in added_shapes
            if shape.is_thin_candidate and shape.location.symbol not in subclassed_names
        ]
        if not thin_added:
            return ()

        needed_bases: frozenset[str] = frozenset(
            base for shape in thin_added for base in shape.non_excluded_bases
        )
        pass2_tokens: frozenset[str] = needed_bases | frozenset(
            shape.location.symbol for shape in thin_added
        )
        for idx, rel, mod in non_test_modules:
            if idx in shapes_by_idx:
                continue
            source = mod.source
            if not any(token in source for token in pass2_tokens):
                continue
            collector = _ClassShapeCollector(rel)
            collector.visit(mod.module)
            shapes_by_idx[idx] = collector.shapes
            for shape in collector.shapes:
                subclassed_names.update(shape.bases)

        if needed_bases:
            candidate_sibling_names: set[str] = set()
            for shapes in shapes_by_idx.values():
                for shape in shapes:
                    if shape.is_unsubclassed_candidate_sibling(
                        added_keys=added_keys,
                        subclassed_names=subclassed_names,
                        needed_bases=needed_bases,
                    ):
                        candidate_sibling_names.add(shape.location.symbol)
            if candidate_sibling_names:
                for idx, rel, mod in non_test_modules:
                    if idx in shapes_by_idx:
                        continue
                    source = mod.source
                    if not any(name in source for name in candidate_sibling_names):
                        continue
                    collector = _ClassShapeCollector(rel, bases_only=True)
                    collector.visit(mod.module)
                    subclassed_names.update(collector.bases_seen)

        existing_by_base: dict[str, list[_ClassShape]] = {}
        existing_thin_dc_by_rel: dict[str, list[_ClassShape]] = {}
        shapes_by_symbol: dict[str, _ClassShape] = {}

        for idx in sorted(shapes_by_idx):
            for shape in shapes_by_idx[idx]:
                loc = shape.location
                sym = loc.symbol
                shapes_by_symbol.setdefault(sym, shape)
                if (loc.file_path, sym) in added_keys:
                    continue
                if sym in subclassed_names:
                    continue
                for base in shape.non_excluded_bases:
                    existing_by_base.setdefault(base, []).append(shape)
                if shape.is_standalone_thin_dataclass:
                    existing_thin_dc_by_rel.setdefault(loc.file_path, []).append(shape)

        records: list[ThinLeafCreationRecord] = []
        for shape in added_shapes:
            if shape.location.symbol in subclassed_names or not shape.is_thin_candidate:
                continue
            match = _match_dense_family(
                shape,
                existing_by_base,
                existing_thin_dc_by_rel,
                shapes_by_symbol,
            )
            if match is None:
                continue
            family_owner, family_kind, sib_count, thin_count = match
            records.append(
                ThinLeafCreationRecord(
                    rel_path=shape.location.file_path,
                    line=shape.location.line,
                    symbol=shape.location.symbol,
                    family_owner=family_owner,
                    family_kind=family_kind,
                    existing_sibling_count=sib_count,
                    thin_sibling_count=thin_count,
                    data_field_count=shape.data_field_count,
                    class_delta=self.class_delta,
                )
            )
        return tuple(records)


def compute_changed_code_size_delta(
    *,
    repo_root: Path,
    head_modules: Iterable[ParsedModule],
    base_modules: Iterable[ParsedModule],
    changed_files: Sequence[str],
) -> ChangedCodeSizeDelta:
    """Compute net LOC, AST node count, class count, and newly added classes."""

    resolved_root = repo_root.resolve()
    target_paths = frozenset(
        str((resolved_root / rel_path).resolve()) for rel_path in changed_files
    )
    if not target_paths:
        return ChangedCodeSizeDelta()

    head_loc = 0
    head_ast = 0
    head_classes: dict[tuple[str, str], int] = {}
    for mod in head_modules:
        if mod.resolved_file_path not in target_paths:
            continue
        head_loc += _logical_loc(mod.source)
        visitor = _ModuleSizeVisitor()
        visitor.visit(mod.module)
        head_ast += visitor.node_count
        rel = relative_posix_path(mod.resolved_file_path, repo_root)
        for cls_name, lineno in visitor.classes.items():
            head_classes[(rel, cls_name)] = lineno

    base_loc = 0
    base_ast = 0
    base_class_names: set[str] = set()
    base_class_count = 0
    for mod in base_modules:
        if mod.resolved_file_path not in target_paths:
            continue
        base_loc += _logical_loc(mod.source)
        visitor = _ModuleSizeVisitor()
        visitor.visit(mod.module)
        base_ast += visitor.node_count
        base_class_count += len(visitor.classes)
        base_class_names.update(visitor.classes.keys())

    added_classes = tuple(
        sorted(
            (rel, cls_name, lineno)
            for (rel, cls_name), lineno in head_classes.items()
            if cls_name not in base_class_names
        )
    )
    return ChangedCodeSizeDelta(
        loc_delta=head_loc - base_loc,
        ast_node_delta=head_ast - base_ast,
        class_delta=len(head_classes) - base_class_count,
        added_classes=added_classes,
    )


_MIXIN_COLLAPSE_DETECTORS: frozenset[str] = frozenset(
    {
        "single_consumer_mixin",
        "unnecessary_mixin",
    }
)
_TOUCHED_COLLAPSE_DETECTORS: frozenset[str] = _MIXIN_COLLAPSE_DETECTORS | frozenset(
    {
        "single_subclass_hierarchy",
        "trivial_subclass",
        "dead_subclass",
        "empty_subclass",
        "redundant_wrapper_class",
        "single_impl_base_class",
    }
)


def _normalize_rel_posix(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def touched_file_collapse_commands(
    head_findings: Sequence[RefactorFinding],
    changed_files: Sequence[str],
    *,
    limit: int = 3,
) -> tuple[str, ...]:
    """Return concrete touched-file collapse/fix commands for net-negative moves."""
    if not head_findings or not changed_files:
        return ()
    changed_norm = {_normalize_rel_posix(p) for p in changed_files if p}
    commands: list[str] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for finding in head_findings:
        primary = finding.primary_evidence
        if primary is None:
            continue
        rel = _normalize_rel_posix(primary.file_path)
        if rel not in changed_norm:
            continue
        is_collapse_detector = finding.detector_id in _TOUCHED_COLLAPSE_DETECTORS
        if not is_collapse_detector:
            continue
        symbol = primary.symbol or ""
        line = primary.line
        dedup_key = (rel, finding.detector_id, symbol)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        target_label = f"{symbol} ({rel}:{line})" if symbol else f"{rel}:{line}"
        if finding.detector_id in _MIXIN_COLLAPSE_DETECTORS and symbol:
            cmd = (
                f"`nra codemod collapse-mixin {rel} --class {symbol} --apply` "
                f"(or `nra fix {rel} --detector {finding.detector_id} --apply --drop-failing`) "
                f"for `{target_label}`"
            )
        else:
            cmd = (
                f"`nra fix {rel} --detector {finding.detector_id} --apply --drop-failing` "
                f"for `{target_label}`"
            )
        commands.append(cmd)
        if len(commands) >= limit:
            break
    return tuple(commands)


@dataclass(frozen=True, slots=True)
class _LocatedGateRecord(DataclassJsonReport):
    """Shared source location fields for compression-gate finding records."""

    rel_path: str
    line: int
    symbol: str


@dataclass(frozen=True, slots=True)
class UncompressedHierarchySplitRecord(_LocatedGateRecord):
    """Evidence for a negative-MDL additive class split that inflated LOC/AST."""

    added_class_names: tuple[str, ...]
    cleared_detectors: tuple[str, ...]
    size_delta: ChangedCodeSizeDelta
    suggested_collapse_commands: tuple[str, ...] = ()

    def format_collapse_hint(self) -> str:
        """Render touched-file net-negative collapse command(s) for inline finding output."""
        if not self.suggested_collapse_commands:
            return ""
        joined = "; ".join(self.suggested_collapse_commands)
        return f" Touched-file collapse move(s): {joined}."


def _symbol_class_tokens(symbol: str) -> tuple[str, ...]:
    if not symbol:
        return ()
    tokens = [symbol]
    parts = symbol.split(".")
    if len(parts) >= 2:
        tokens.append(parts[-1])
        tokens.append(parts[-2])
    return tuple(tokens)


def _rel_posix(path: str | Path, repo_root: Path) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(repo_root.resolve())
        except ValueError:
            return candidate.as_posix()
    return candidate.as_posix()


def _filter_related_cleared_findings(
    added_classes: Sequence[tuple[str, str, int]],
    low_mdl_cleared: Sequence[RefactorFinding],
    class_index: CompactClassFamilyIndex,
    repo_root: Path,
) -> list[RefactorFinding]:
    added_pairs = {(_rel_posix(rel, repo_root), cls_name) for rel, cls_name, _ln in added_classes}
    # A shared file or short name alone does not establish shared class ownership.
    related_owners = set(added_pairs)

    matched_syms = [
        sym
        for sym, decl in class_index.classes_by_symbol.items()
        if (_rel_posix(decl.file_path, repo_root), decl.simple_name) in added_pairs
    ]
    for sym in matched_syms:
        family_syms = (
            sym,
            *class_index.ancestor_symbols(sym),
            *class_index.descendant_symbols(sym),
        )
        for fam_sym in family_syms:
            fam_decl = class_index.classes_by_symbol.get(fam_sym)
            if fam_decl is not None:
                path = _rel_posix(fam_decl.file_path, repo_root)
                related_owners.add((path, fam_sym))
                related_owners.add((path, fam_decl.simple_name))

    return [
        finding
        for finding in low_mdl_cleared
        if any(
            (_rel_posix(loc.file_path, repo_root), token) in related_owners
            for loc in finding.evidence
            for token in _symbol_class_tokens(loc.symbol)
        )
    ]



def detect_uncompressed_hierarchy_split(
    size_delta: ChangedCodeSizeDelta,
    gone_findings: Sequence[RefactorFinding],
    *,
    head_findings: Sequence[RefactorFinding] = (),
    changed_files: Sequence[str] = (),
    provenance: tuple[CompactClassFamilyIndex, Path] | None = None,
) -> UncompressedHierarchySplitRecord | None:
    """Detect when a diff clears a minor/no-op finding by adding a class that inflates LOC & AST."""

    if not gone_findings:
        return None
    inflated = (
        size_delta.class_delta > 0
        and size_delta.loc_delta > 0
        and size_delta.ast_node_delta > 0
        and bool(size_delta.added_classes)
    )
    if not inflated:
        return None

    low_mdl_cleared = [
        finding
        for finding in gone_findings
        if finding.pattern_id in _ADDITIVE_SPLIT_GAMING_PATTERNS
        or finding.metrics.estimated_removable_loc() <= 4
    ]
    if not low_mdl_cleared:
        return None

    related_cleared = (
        _filter_related_cleared_findings(size_delta.added_classes, low_mdl_cleared, provenance[0], provenance[1])
        if provenance is not None
        else low_mdl_cleared
    )
    if not related_cleared:
        return None

    rel_path, first_cls, first_line = size_delta.added_classes[0]
    added_names = tuple(dict.fromkeys(cls_name for _rel, cls_name, _ln in size_delta.added_classes))
    cleared_ids = tuple(dict.fromkeys(finding.detector_id for finding in related_cleared))
    collapse_cmds = touched_file_collapse_commands(head_findings, changed_files)
    return UncompressedHierarchySplitRecord(
        rel_path=rel_path,
        line=first_line,
        symbol=first_cls,
        added_class_names=added_names,
        cleared_detectors=cleared_ids,
        size_delta=size_delta,
        suggested_collapse_commands=collapse_cmds,
    )



@dataclass(frozen=True)
class RepoProdLocDelta(DataclassJsonReport):
    """Production Python line delta for one repository root."""

    repo_name: str
    added_lines: int
    deleted_lines: int

    @property
    def net_loc(self) -> int:
        return self.added_lines - self.deleted_lines


@dataclass(frozen=True)
class CrossRepoProdNetLoc(DataclassJsonReport, LineReport):
    """Combined production Python net LOC across primary repo and `--with` sibling repos."""

    primary_loc_delta: int
    sibling_deltas: tuple[RepoProdLocDelta, ...]

    @property
    def combined_net_loc(self) -> int:
        return self.primary_loc_delta + sum(item.net_loc for item in self.sibling_deltas)

    def format_lines(self) -> tuple[str, ...]:
        total_repos = 1 + len(self.sibling_deltas)
        lines = [
            "",
            (
                f"## CROSS-REPO PROD NET LOC ({self.combined_net_loc:+d} net prod LOC "
                f"across {total_repos} repo(s))"
            ),
            f"- Primary repo: {self.primary_loc_delta:+d} prod LOC",
        ]
        for item in self.sibling_deltas:
            lines.append(
                f"- Sibling `{item.repo_name}`: {item.net_loc:+d} prod LOC "
                f"(+{item.added_lines}/-{item.deleted_lines})"
            )
        return tuple(lines)


def _is_test_relpath(relpath: str) -> bool:
    parts = relpath.replace("\\", "/").split("/")
    filename = parts[-1]
    if "tests" in parts or "test" in parts:
        return True
    return filename.startswith("test_") or filename.endswith("_test.py")


def _parse_git_numstat_prod_py(stdout: str) -> tuple[int, int]:
    added_total = 0
    deleted_total = 0
    for line in stdout.splitlines():
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        add_s, del_s, rel = cols[0], cols[1], cols[2]
        if not rel.endswith(".py") or _is_test_relpath(rel):
            continue
        if add_s.isdigit():
            added_total += int(add_s)
        if del_s.isdigit():
            deleted_total += int(del_s)
    return added_total, deleted_total


def _git_numstat(root: Path, args: tuple[str, ...]) -> tuple[int, int] | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "--numstat", *args, "--", "*.py"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return _parse_git_numstat_prod_py(proc.stdout)


def _git_toplevel(path: Path) -> Path | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return Path(out).resolve() if out else None


def _git_repo_prod_loc_delta(root: Path) -> RepoProdLocDelta:
    added, deleted = 0, 0
    working = _git_numstat(root, ("HEAD",))
    if working is not None and (working[0] > 0 or working[1] > 0):
        added, deleted = working
    else:
        branch = _git_numstat(root, ("origin/main...HEAD",))
        if branch is not None:
            added, deleted = branch
    return RepoProdLocDelta(repo_name=root.name, added_lines=added, deleted_lines=deleted)


def compute_cross_repo_prod_net_loc(
    primary_loc_delta: int,
    context_roots: Sequence[Path],
    *,
    primary_repo_root: Path | None = None,
) -> CrossRepoProdNetLoc | None:
    """Compute combined production Python net LOC across primary repo and distinct `--with` sibling repos.

    Deduplicates candidate roots by canonical git toplevel so subdirectories inside the
    primary checkout (e.g. sibling package roots in a monorepo) or repeated subpaths inside
    the same external checkout are never double-counted.
    """

    if not context_roots:
        return None
    seen_roots: set[Path] = set()
    if primary_repo_root is not None:
        primary_top = _git_toplevel(primary_repo_root)
        seen_roots.add(primary_top if primary_top is not None else primary_repo_root.resolve())

    distinct_siblings: list[Path] = []
    for root in context_roots:
        top = _git_toplevel(root)
        canonical = top if top is not None else root.resolve()
        if canonical in seen_roots:
            continue
        seen_roots.add(canonical)
        distinct_siblings.append(canonical)

    if not distinct_siblings:
        return None
    sibling_deltas = tuple(_git_repo_prod_loc_delta(root) for root in distinct_siblings)
    return CrossRepoProdNetLoc(
        primary_loc_delta=primary_loc_delta,
        sibling_deltas=sibling_deltas,
    )


@dataclass(frozen=True, slots=True)
class CompressionGateVerdict(DataclassJsonReport, LineReport):
    """Result of evaluating ``--require-compression`` / ``--min-net-reduction``."""

    passed: bool
    required_min_loc_reduction: int
    size_delta: ChangedCodeSizeDelta
    certified_mdl_savings: float
    reason: str
    gone_finding_count: int = 0
    eliminated_class_count: int = 0
    cross_repo_net_loc: CrossRepoProdNetLoc | None = None

    def format_lines(self) -> tuple[str, ...]:
        status = "PASSED" if self.passed else "FAILED"
        d = self.size_delta
        lines = [
            "",
            f"## COMPRESSION GATE {status}",
            (
                f"- Net delta: LOC {d.loc_delta:+d} | AST nodes {d.ast_node_delta:+d} | "
                f"classes {d.class_delta:+d} | GONE {self.gone_finding_count} | "
                f"certified MDL savings {self.certified_mdl_savings:.1f} bits"
            ),
        ]
        cross = self.cross_repo_net_loc
        if cross:
            lines.append(
                f"- Cross-repo combined prod net LOC: {cross.combined_net_loc:+d} "
                f"({1 + len(cross.sibling_deltas)} repo(s))"
            )
        lines.append(f"- Verdict: {self.reason}")
        return tuple(lines)


def certify_nominal_composition_compression(
    *,
    base_modules: Sequence[ParsedModule],
    head_modules: Sequence[ParsedModule],
) -> CompressionCertificate | None:
    """Certify achieved direct-base factoring, not a future recipe's potential.

    The measured projection is nominal ancestry wiring. Generic arguments and
    behavior still need their independent preservation checks. Only empty,
    unnested added composition nodes with complete bindings qualify; expanding
    them must reconstruct every changed original header's nominal base sequence.
    """
    base = CompactClassFamilyIndex.from_modules(tuple(base_modules))
    head = CompactClassFamilyIndex.from_modules(tuple(head_modules))
    if base.duplicate_file_paths_by_qualname or head.duplicate_file_paths_by_qualname:
        return None
    original = base.classes_by_symbol
    current = head.classes_by_symbol
    if original.keys() - current.keys():
        return None
    added = current.keys() - original.keys()
    if not added:
        return None
    expansions: dict[str, tuple[str, ...]] = {}
    for symbol in added:
        declaration = current[symbol]
        if declaration.direct_member_declarations or declaration.body_declarations:
            return None
        if not declaration.base_references_are_complete:
            return None
        if not declaration.class_decorators_are_promotion_safe:
            return None
        bases = declaration.resolved_base_symbols
        if len(bases) < 2 or added.intersection(bases):
            return None
        expansions[symbol] = bases
    consumers: Counter[str] = Counter()
    changed: list[str] = []
    before_edges = 0
    after_edges = sum(len(bases) for bases in expansions.values())
    for symbol, previous in original.items():
        following = current[symbol]
        if previous.resolved_base_symbols == following.resolved_base_symbols:
            continue
        if not previous.base_references_are_complete or not following.base_references_are_complete:
            return None
        expanded = tuple(
            parent
            for reference in following.resolved_base_symbols
            for parent in expansions.get(reference, (reference,))
        )
        if expanded != previous.resolved_base_symbols:
            return None
        consumers.update(reference for reference in following.resolved_base_symbols if reference in added)
        changed.append(symbol)
        before_edges += len(previous.resolved_base_symbols)
        after_edges += len(following.resolved_base_symbols)
    if any(consumers[symbol] < 2 for symbol in added):
        return None
    certificate = CompressionCertificate(
        before_cost=SemanticCostVector(wiring_objects=before_edges),
        after_cost=SemanticCostVector(grammar_objects=len(added), wiring_objects=after_edges),
        semantic_axes=tuple(sorted(changed)),
    )
    return certificate if certificate.pays_rent else None


def evaluate_compression_gate(
    size_delta: ChangedCodeSizeDelta,
    *,
    min_net_reduction: int = 0,
    certified_mdl_savings: float = 0.0,
    gone_finding_count: int = 0,
    cross_repo_net_loc: CrossRepoProdNetLoc | None = None,
) -> CompressionGateVerdict:
    """Check whether a diff meets the required compression threshold.

    Requires structural compression (eliminating at least one finding, class/owner, or
    certified MDL duplicate) so local helper LOC trims with GONE: 0 and classes +0 cannot
    salami-slice past the gate.
    """

    effective_loc_delta = (
        cross_repo_net_loc.combined_net_loc if cross_repo_net_loc else size_delta.loc_delta
    )
    eliminated_classes = max(0, -size_delta.class_delta)
    has_structural_progress = (
        gone_finding_count > 0
        or size_delta.class_delta < 0
        or certified_mdl_savings > 0.0
    )
    if min_net_reduction > 0:
        loc_ok = (-effective_loc_delta) >= min_net_reduction
        passed = loc_ok and has_structural_progress
        if passed:
            reason = (
                f"Removed {-size_delta.loc_delta} net LOC (>= required {min_net_reduction}) "
                f"with structural compression (GONE: {gone_finding_count}, "
                f"classes {size_delta.class_delta:+d}, certified MDL savings {certified_mdl_savings:.1f})."
            )
        elif loc_ok:
            reason = (
                f"Removed {-size_delta.loc_delta} net LOC (>= {min_net_reduction}) but achieved "
                f"zero structural compression (GONE: {gone_finding_count}, classes {size_delta.class_delta:+d}, "
                f"certified MDL savings {certified_mdl_savings:.1f}). Eliminate at least one finding, "
                "class/owner, or certified MDL duplicate instead of extracting local helpers."
            )
        else:
            reason = (
                f"Required at least {min_net_reduction} net LOC removed, "
                f"but net LOC delta is {size_delta.loc_delta:+d} "
                f"(net AST {size_delta.ast_node_delta:+d}, classes {size_delta.class_delta:+d}, "
                f"GONE: {gone_finding_count})."
            )
    else:
        size_compressed = (
            size_delta.loc_delta < 0
            or size_delta.ast_node_delta < 0
            or certified_mdl_savings > 0.0
        )
        passed = size_compressed and has_structural_progress
        if passed:
            reason = (
                f"Diff achieved structural compression (GONE: {gone_finding_count}, "
                f"classes {size_delta.class_delta:+d}, net LOC {size_delta.loc_delta:+d}, "
                f"certified MDL savings {certified_mdl_savings:.1f})."
            )
        elif size_compressed:
            reason = (
                f"Local code-size trim (net LOC {size_delta.loc_delta:+d}, net AST {size_delta.ast_node_delta:+d}) "
                f"achieved zero structural compression (GONE: {gone_finding_count}, classes {size_delta.class_delta:+d}, "
                f"certified MDL savings {certified_mdl_savings:.1f}). Eliminate at least one finding, "
                "class/owner, or certified MDL duplicate instead of extracting local helpers."
            )
        else:
            reason = (
                f"Cleanup PR did not compress code size or MDL "
                f"(net LOC {size_delta.loc_delta:+d}, net AST {size_delta.ast_node_delta:+d}, "
                f"classes {size_delta.class_delta:+d}, GONE: {gone_finding_count}, "
                f"certified MDL savings {certified_mdl_savings:.1f}). "
                "Pull a positive-MDL target from HIGH-LEVERAGE REFACTOR FRONTIER instead of farming micro-edits."
            )
    return CompressionGateVerdict(
        passed=passed,
        required_min_loc_reduction=min_net_reduction,
        size_delta=size_delta,
        certified_mdl_savings=certified_mdl_savings,
        reason=reason,
        gone_finding_count=gone_finding_count,
        eliminated_class_count=eliminated_classes,
        cross_repo_net_loc=cross_repo_net_loc,
    )


def is_low_leverage_micro_finding(finding: RefactorFinding) -> bool:
    """Return True for 1-line no-op opt-outs or tiny 2-sibling 1-line steps demoted below the frontier."""

    return finding.pattern_id.is_micro_split or finding.metrics.is_micro_split_candidate()


@dataclass(frozen=True)
class RepoCompressionDefaults:
    """Repo-level or resolved --diff-base gate policy from [tool.nominal-refactor-advisor]."""

    require_compression: bool = False
    min_net_reduction: int = 0
    min_gone: int = 0
    drain_plan: bool = False
    fail_on_new: bool = False
    fail_on_partial_sweep: bool = False
    allow_partial_sweep: bool = False

    @property
    def optional_min_net_reduction(self) -> int | None:
        return self.min_net_reduction if self.min_net_reduction > 0 else None

    @property
    def optional_min_gone(self) -> int | None:
        return self.min_gone if self.min_gone > 0 else None


def _parse_nonneg_int_setting(raw: object) -> int:
    if raw in (True, False) or raw is None:
        return 0
    return max(int(str(raw)), 0)


def load_repo_compression_defaults(start_path: Path) -> RepoCompressionDefaults:
    """Walk up from start_path to the nearest pyproject.toml and read gate defaults."""

    current = start_path.resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        pyproject = directory / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            nra_cfg = data["tool"]["nominal-refactor-advisor"]
            require_compression = nra_cfg.get("require-compression", False) is True
            min_net_reduction = _parse_nonneg_int_setting(
                nra_cfg.get("min-net-reduction", 0)
            )
            min_gone = _parse_nonneg_int_setting(nra_cfg.get("min-gone", 0))
            drain_plan = nra_cfg.get("drain-plan", False) is True
            fail_on_new = nra_cfg.get("fail-on-new", False) is True
            fail_on_partial_sweep = nra_cfg.get("fail-on-partial-sweep", False) is True
        except (OSError, tomllib.TOMLDecodeError, AttributeError, KeyError, TypeError, ValueError):
            return RepoCompressionDefaults()
        return RepoCompressionDefaults(
            require_compression=require_compression,
            min_net_reduction=min_net_reduction,
            min_gone=min_gone,
            drain_plan=drain_plan,
            fail_on_new=fail_on_new,
            fail_on_partial_sweep=fail_on_partial_sweep,
        )
    return RepoCompressionDefaults()


def resolve_diff_base_policy(
    *,
    start_path: Path,
    require_compression: bool,
    min_net_reduction: int = 0,
    allow_zero_compression: bool = False,
    min_gone: int = 0,
    drain_plan: bool = False,
    fail_on_new: bool = False,
    fail_on_partial_sweep: bool = False,
    allow_partial_sweep: bool = False,
) -> RepoCompressionDefaults:
    """Combine CLI flags with pyproject.toml [tool.nominal-refactor-advisor] defaults."""

    defaults = load_repo_compression_defaults(start_path)
    if allow_zero_compression:
        effective_require = False
        effective_min_net = 0
    else:
        effective_require = require_compression or defaults.require_compression
        effective_min_net = max(min_net_reduction, 0) or defaults.min_net_reduction
    effective_min_gone = max(min_gone, 0) or defaults.min_gone
    effective_partial_sweep = (
        False
        if allow_partial_sweep
        else (fail_on_partial_sweep or defaults.fail_on_partial_sweep)
    )
    return replace(
        defaults,
        require_compression=effective_require,
        min_net_reduction=effective_min_net,
        min_gone=effective_min_gone,
        drain_plan=drain_plan or defaults.drain_plan,
        fail_on_new=fail_on_new or defaults.fail_on_new,
        fail_on_partial_sweep=effective_partial_sweep,
        allow_partial_sweep=allow_partial_sweep,
    )


def resolve_compression_gate_args(
    *,
    start_path: Path,
    require_compression: bool,
    min_net_reduction: int | None,
    allow_zero_compression: bool,
) -> tuple[bool, int | None]:
    """Combine CLI flags with pyproject.toml [tool.nominal-refactor-advisor] defaults."""

    policy = resolve_diff_base_policy(
        start_path=start_path,
        require_compression=require_compression,
        min_net_reduction=min_net_reduction or 0,
        allow_zero_compression=allow_zero_compression,
    )
    return policy.require_compression, policy.optional_min_net_reduction


@dataclass(frozen=True)
class AutoFixPlanCoverage(DataclassJsonReport):
    """Auto-fixable plan denominator paired with GONE counts in --diff-base."""

    gone_autofix_count: int = 0
    remaining_autofix_count: int = 0
    total_autofix_count: int = 0
    remaining_autofix_files: tuple[str, ...] = ()

    def coverage_percent(self) -> float:
        if self.total_autofix_count <= 0:
            return 100.0
        return round((100.0 * self.gone_autofix_count) / self.total_autofix_count, 1)

    def bulk_plan_command(self) -> str:
        targets = (
            " ".join(self.remaining_autofix_files)
            if 0 < len(self.remaining_autofix_files) <= 4
            else "."
        )
        return f"nra fix {targets} --apply --drop-failing"

    def coverage_line(self) -> str:
        return (
            f"Auto-fixable plan coverage: {self.gone_autofix_count} / "
            f"{self.total_autofix_count} ({self.coverage_percent():.1f}%) — "
            f"{self.remaining_autofix_count} 1-command ops remaining"
        )

    def promoted_bulk_plan_line(self) -> str | None:
        if self.remaining_autofix_count <= 0:
            return None
        file_count = len(self.remaining_autofix_files)
        scope = f" across {file_count} file(s)" if file_count > 0 else ""
        return (
            f"BULK PLAN (1 command -> -{self.remaining_autofix_count} findings{scope}): "
            f"`{self.bulk_plan_command()}`"
        )


@dataclass(frozen=True)
class YieldGateVerdict(DataclassJsonReport, LineReport):
    """Hard gate enforcing --min-gone or --drain-plan batch yield floors."""

    passed: bool
    min_gone: int
    actual_gone: int
    drain_plan: bool
    remaining_autofix_count: int
    reasons: tuple[str, ...] = ()
    recommended_command: str | None = None

    def format_lines(self) -> list[str]:
        if self.passed:
            parts = [f"GONE {self.actual_gone}"]
            if self.min_gone > 0:
                parts.append(f"min_gone {self.min_gone}")
            if self.drain_plan:
                parts.append(f"remaining auto-fixable ops: {self.remaining_autofix_count}")
            return [f"YIELD GATE: PASS ({', '.join(parts)})"]
        lines = ["YIELD GATE: FAIL — batch yield below requested floor"]
        for reason in self.reasons:
            lines.append(f"  - {reason}")
        if self.recommended_command:
            lines.append(f"  -> Run bulk plan: `{self.recommended_command}`")
        return lines


def evaluate_yield_gate(
    *,
    actual_gone: int,
    min_gone: int,
    drain_plan: bool,
    autofix_coverage: AutoFixPlanCoverage,
) -> YieldGateVerdict:
    """Evaluate --min-gone and --drain-plan yield gates for --diff-base."""

    remaining = autofix_coverage.remaining_autofix_count
    reasons: list[str] = []
    if min_gone > 0 and actual_gone < min_gone:
        reasons.append(
            f"GONE findings ({actual_gone}) below required --min-gone floor ({min_gone})."
        )
    if drain_plan and remaining > 0:
        reasons.append(
            f"--drain-plan requires 0 remaining auto-fixable ops, but {remaining} remain unapplied."
        )
    recommended = autofix_coverage.bulk_plan_command() if remaining > 0 else None
    return YieldGateVerdict(
        passed=not reasons,
        min_gone=min_gone,
        actual_gone=actual_gone,
        drain_plan=drain_plan,
        remaining_autofix_count=remaining,
        reasons=tuple(reasons),
        recommended_command=recommended,
    )


_ABSTRACTION_BASE_NAMES = frozenset({"Protocol", "ABC", "Generic"})
_ADAPTER_NAME_SUFFIXES = ("Adapter", "Wrapper", "Bridge", "Shim")


@dataclass(frozen=True)
class GeneralizationTaxRecord(_LocatedGateRecord):
    """Newly added Protocol/generic base or adapter with <=1 consumer that inflated net LOC."""

    abstraction_kind: str
    class_loc: int
    consumer_count: int
    effective_loc_delta: int


def _expr_tail_name(node: ast.expr) -> str:
    class _TailNameVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.name = ""

        def visit_Name(self, n: ast.Name) -> None:
            self.name = n.id

        def visit_Attribute(self, n: ast.Attribute) -> None:
            self.name = n.attr

        def visit_Subscript(self, n: ast.Subscript) -> None:
            self.visit(n.value)

    visitor = _TailNameVisitor()
    visitor.visit(node)
    return visitor.name


def _classify_added_abstraction(cls_node: ast.ClassDef) -> str:
    base_names = {_expr_tail_name(base) for base in cls_node.bases}
    if base_names & _ABSTRACTION_BASE_NAMES:
        return "protocol_or_generic_base"
    for suffix in _ADAPTER_NAME_SUFFIXES:
        if cls_node.name.endswith(suffix):
            return "adapter_wrapper"
    return ""


class _AddedAbstractionCollector(ast.NodeVisitor):
    """Collect newly added Protocol/ABC/Generic bases or adapter wrappers in a module."""

    def __init__(self, target_names: frozenset[str]) -> None:
        self._targets = target_names
        self.found: list[tuple[str, int, str, int]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name in self._targets:
            kind = _classify_added_abstraction(node)
            if kind:
                end_line = node.end_lineno or node.lineno
                cls_loc = max(1, end_line - node.lineno + 1)
                self.found.append((node.name, node.lineno, kind, cls_loc))
        self.generic_visit(node)


class _ConsumerCounterVisitor(ast.NodeVisitor):
    """Count distinct concrete consumers (subclasses or external references) per class name."""

    def __init__(self, tracked_names: frozenset[str], module_key: str) -> None:
        self._tracked = tracked_names
        self._module_key = module_key
        self._current_class = ""
        self.consumers: dict[str, set[str]] = {name: set() for name in tracked_names}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev = self._current_class
        self._current_class = node.name
        for base in node.bases:
            bname = _expr_tail_name(base)
            if bname in self._tracked and node.name != bname:
                self.consumers[bname].add(f"{self._module_key}:{node.name}")
        for stmt in node.body:
            self.visit(stmt)
        self._current_class = prev

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._tracked and self._current_class != node.id:
            owner = self._current_class or self._module_key
            self.consumers[node.id].add(f"{self._module_key}:{owner}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._tracked and self._current_class != node.attr:
            owner = self._current_class or self._module_key
            self.consumers[node.attr].add(f"{self._module_key}:{owner}")
        self.generic_visit(node)


def _iter_sibling_py_trees(context_roots: Sequence[Path]) -> list[tuple[str, ast.Module]]:
    trees: list[tuple[str, ast.Module]] = []
    for root in context_roots:
        if not root.exists():
            continue
        for py_path in root.rglob("*.py"):
            rel = str(py_path.relative_to(root))
            if _is_test_relpath(rel):
                continue
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            trees.append((f"{root.name}/{rel}", tree))
    return trees


def detect_generalization_tax(
    size_delta: ChangedCodeSizeDelta,
    *,
    repo_root: Path,
    head_modules: Iterable[ParsedModule],
    changed_files: Sequence[str],
    context_roots: Sequence[Path] = (),
    cross_repo_net_loc: CrossRepoProdNetLoc | None = None,
) -> tuple[GeneralizationTaxRecord, ...]:
    """Flag newly added Protocol/generic bases or adapter wrappers with <=1 consumer when net LOC grew."""

    effective_loc_delta = (
        cross_repo_net_loc.combined_net_loc if cross_repo_net_loc else size_delta.loc_delta
    )
    if effective_loc_delta <= 0 or not size_delta.added_classes:
        return ()

    changed_set = set(changed_files)
    added_by_rel: dict[str, set[str]] = {}
    for rel_path, cls_name, _line in size_delta.added_classes:
        added_by_rel.setdefault(rel_path, set()).add(cls_name)

    modules_list = list(head_modules)
    candidates: list[tuple[str, str, int, str, int]] = []
    for mod in modules_list:
        rel = relative_posix_path(mod.resolved_file_path, repo_root)
        if rel not in changed_set or rel not in added_by_rel:
            continue
        collector = _AddedAbstractionCollector(frozenset(added_by_rel[rel]))
        collector.visit(mod.module)
        for cls_name, lineno, kind, cls_loc in collector.found:
            candidates.append((rel, cls_name, lineno, kind, cls_loc))

    if not candidates:
        return ()

    tracked = frozenset(item[1] for item in candidates)
    consumers_by_name: dict[str, set[str]] = {name: set() for name in tracked}

    for mod in modules_list:
        rel = relative_posix_path(mod.resolved_file_path, repo_root)
        if _is_test_relpath(rel):
            continue
        counter = _ConsumerCounterVisitor(tracked, rel)
        counter.visit(mod.module)
        for name, sites in counter.consumers.items():
            consumers_by_name[name].update(sites)

    for sib_key, sib_tree in _iter_sibling_py_trees(context_roots):
        counter = _ConsumerCounterVisitor(tracked, sib_key)
        counter.visit(sib_tree)
        for name, sites in counter.consumers.items():
            consumers_by_name[name].update(sites)

    records: list[GeneralizationTaxRecord] = []
    for rel, cls_name, lineno, kind, cls_loc in candidates:
        consumer_count = len(consumers_by_name[cls_name])
        if consumer_count <= 1:
            records.append(
                GeneralizationTaxRecord(
                    rel_path=rel,
                    line=lineno,
                    symbol=cls_name,
                    abstraction_kind=kind,
                    class_loc=cls_loc,
                    consumer_count=consumer_count,
                    effective_loc_delta=effective_loc_delta,
                )
            )
    return tuple(records)


_THIN_LEAF_DENSE_FAMILY_MIN_SIBLINGS = 4
_THIN_LEAF_MIN_THIN_SIBLINGS = 2
_THIN_LEAF_DENSE_MODULE_DATACLASS_MIN = 6
_THIN_LEAF_MAX_DATA_FIELDS = 2
_THIN_LEAF_MAX_COLLAPSIBLE_UNION_FIELDS = 4
_NON_DATA_ANNOTATION_NAMES: frozenset[str] = frozenset({"ClassVar", "Literal"})
_THIN_LEAF_EXCLUDED_BASES: frozenset[str] = frozenset(
    {
        "object",
        "ABC",
        "Generic",
        "Protocol",
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "Exception",
        "BaseException",
        "TypedDict",
        "NamedTuple",
    }
)


@dataclass(frozen=True)
class ThinLeafCreationRecord(_LocatedGateRecord):
    """Evidence that a diff minted a new thin subclass/DTO into an already-dense family."""

    family_owner: str
    family_kind: str
    existing_sibling_count: int
    thin_sibling_count: int
    data_field_count: int
    class_delta: int


@dataclass(frozen=True)
class _ClassShape:
    location: SourceLocation
    bases: tuple[str, ...]
    non_excluded_bases: tuple[str, ...]
    is_thin: bool
    is_thin_candidate: bool
    is_standalone_thin_dataclass: bool
    data_field_count: int
    field_names: frozenset[str] = frozenset()
    non_trivial_method_count: int = 0
    is_abc: bool = False

    def is_unsubclassed_candidate_sibling(
        self,
        *,
        added_keys: frozenset[tuple[str, str]],
        subclassed_names: set[str],
        needed_bases: frozenset[str],
    ) -> bool:
        loc = self.location
        sym = loc.symbol
        if (loc.file_path, sym) in added_keys or sym in subclassed_names:
            return False
        return any(base in needed_bases for base in self.non_excluded_bases)

    @property
    def is_behavioral(self) -> bool:
        return self.is_abc or self.non_trivial_method_count > 0


class _TrivialReturnExprVisitor(ast.NodeVisitor):
    """Check whether a return expression is a simple literal/name/attribute/constant tuple."""

    def __init__(self) -> None:
        self.trivial = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.trivial = True

    def visit_Name(self, node: ast.Name) -> None:
        self.trivial = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.trivial = True

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not node.elts:
            self.trivial = True
            return
        for elt in node.elts:
            sub = _TrivialReturnExprVisitor()
            sub.visit(elt)
            if not sub.trivial:
                self.trivial = False
            return
        self.trivial = True


class _TrivialStmtVisitor(ast.NodeVisitor):
    """Classify a single method-body statement as trivial or behavioral."""

    def __init__(self) -> None:
        self.trivial = False
        self.is_docstring = False

    def visit_Pass(self, node: ast.Pass) -> None:
        self.trivial = True

    def visit_Expr(self, node: ast.Expr) -> None:
        probe = _TrivialReturnExprVisitor()
        probe.visit(node.value)
        if probe.trivial:
            self.trivial = True
            self.is_docstring = True

    def visit_Return(self, node: ast.Return) -> None:
        children = list(ast.iter_child_nodes(node))
        if not children:
            self.trivial = True
            return
        probe = _TrivialReturnExprVisitor()
        probe.visit(children[0])
        self.trivial = probe.trivial


def _is_trivial_method_body(body: Sequence[ast.stmt]) -> bool:
    meaningful: list[ast.stmt] = []
    for idx, stmt in enumerate(body):
        v = _TrivialStmtVisitor()
        v.visit(stmt)
        if idx == 0 and v.is_docstring:
            continue
        meaningful.append(stmt)
    if not meaningful:
        return True
    if len(meaningful) > 1:
        return False
    only = _TrivialStmtVisitor()
    only.visit(meaningful[0])
    return only.trivial


class _ClassBodyShapeVisitor(ast.NodeVisitor):
    """Inspect direct body statements of one class without descending into nested classes."""

    def __init__(self) -> None:
        self.data_field_count = 0
        self.non_trivial_method_count = 0
        self.field_names: list[str] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _expr_tail_name(node.annotation) in _NON_DATA_ANNOTATION_NAMES:
            return
        self.data_field_count += 1
        field_name = _expr_tail_name(node.target)
        if field_name:
            self.field_names.append(field_name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if not _is_trivial_method_body(node.body):
            self.non_trivial_method_count += 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if not _is_trivial_method_body(node.body):
            self.non_trivial_method_count += 1

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return


class StatementBlockWalker(ShallowAstNodeProbe):
    """Walk statement blocks of a module while tracking nested class/function scopes."""

    def __init__(self) -> None:
        self._scope_stack: list[str] = []
        self._class_stack: list[ast.ClassDef] = []

    def visit_Module(self, node: ast.Module) -> None:
        self._walk_stmts(node.body)

    def _walk_stmts(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enter_class_scope(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._on_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._on_function(node)

    def _walk_body_and_orelse(
        self,
        node: ast.If | ast.For | ast.AsyncFor | ast.While,
    ) -> None:
        self._walk_stmts(node.body)
        self._walk_stmts(node.orelse)

    visit_If = _walk_body_and_orelse
    visit_For = _walk_body_and_orelse
    visit_AsyncFor = _walk_body_and_orelse
    visit_While = _walk_body_and_orelse

    def _walk_body(self, node: ast.With | ast.AsyncWith) -> None:
        self._walk_stmts(node.body)

    visit_With = _walk_body
    visit_AsyncWith = _walk_body

    def _walk_try(self, node: ast.Try | ast.TryStar) -> None:
        self._walk_stmts(node.body)
        for handler in node.handlers:
            self._walk_stmts(handler.body)
        self._walk_stmts(node.orelse)
        self._walk_stmts(node.finalbody)

    visit_Try = _walk_try
    visit_TryStar = _walk_try

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            self._walk_stmts(case.body)

    def _enter_class_scope(self, node: ast.ClassDef) -> None:
        self._scope_stack.append(node.name)
        self._class_stack.append(node)
        self._enter_class(node)
        self._walk_stmts(node.body)
        self._class_stack.pop()
        self._scope_stack.pop()

    def _enter_class(self, node: ast.ClassDef) -> None:
        del node

    def _enter_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        del node

    def _on_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._scope_stack.append(node.name)
        self._enter_function(node)
        self._walk_stmts(node.body)
        self._scope_stack.pop()



class _ClassShapeCollector(StatementBlockWalker):
    """Collect structural shapes for all classes declared in one module."""

    def __init__(self, rel_path: str, *, bases_only: bool = False) -> None:
        super().__init__()
        self._rel_path = rel_path
        self._bases_only = bases_only
        self.shapes: list[_ClassShape] = []
        self.bases_seen: set[str] = set()

    def _enter_class(self, node: ast.ClassDef) -> None:
        bases = tuple(name for b in node.bases if (name := _expr_tail_name(b)))
        if self._bases_only:
            self.bases_seen.update(bases)
            return
        non_excluded = tuple(b for b in bases if b not in _THIN_LEAF_EXCLUDED_BASES)
        has_excluded_base = any(b in _THIN_LEAF_EXCLUDED_BASES for b in bases)
        is_dc = any(_expr_tail_name(dec) == "dataclass" for dec in node.decorator_list)
        body_visitor = _ClassBodyShapeVisitor()
        for stmt in node.body:
            body_visitor.visit(stmt)
        is_thin = (
            body_visitor.non_trivial_method_count == 0
            and body_visitor.data_field_count <= _THIN_LEAF_MAX_DATA_FIELDS
        )
        self.shapes.append(
            _ClassShape(
                location=SourceLocation(self._rel_path, node.lineno, node.name),
                bases=bases,
                non_excluded_bases=non_excluded,
                is_thin=is_thin,
                is_thin_candidate=is_thin and not has_excluded_base,
                is_standalone_thin_dataclass=is_thin and is_dc and not non_excluded,
                data_field_count=body_visitor.data_field_count,
                field_names=frozenset(body_visitor.field_names),
                non_trivial_method_count=body_visitor.non_trivial_method_count,
                is_abc="ABC" in bases or "ABCMeta" in bases,
            )
        )


def _is_heterogeneous_sum_family(
    shape: _ClassShape,
    base_is_behavioral: bool,
    siblings: Sequence[_ClassShape],
) -> bool:
    """Return True when `shape` is a distinct-payload or unit variant of a
    heterogeneous/behavioral sum family (Paper 1 Thm 4.6 / Cor 4.12) that would
    require sparse optional fields and hand-kept case/required-field rules if
    flattened into an Enum-tagged owner."""
    matching_thin = sum(
        1 for sib in siblings if sib.is_thin and sib.field_names == shape.field_names
    )
    if shape.field_names and matching_thin >= _THIN_LEAF_MIN_THIN_SIBLINGS:
        return False
    family_is_behavioral = base_is_behavioral or any(
        sib.non_trivial_method_count > 0 for sib in siblings
    )
    has_rich_payload_sibling = any(
        sib.data_field_count > _THIN_LEAF_MAX_DATA_FIELDS for sib in siblings
    )
    union_fields: set[str] = set(shape.field_names)
    for sib in siblings:
        union_fields.update(sib.field_names)
    return (
        family_is_behavioral
        or has_rich_payload_sibling
        or len(union_fields) > _THIN_LEAF_MAX_COLLAPSIBLE_UNION_FIELDS
    )


def _match_dense_family(
    shape: _ClassShape,
    existing_by_base: Mapping[str, Sequence[_ClassShape]],
    existing_thin_dc_by_rel: Mapping[str, Sequence[_ClassShape]],
    shapes_by_symbol: Mapping[str, _ClassShape],
) -> tuple[str, str, int, int] | None:
    if shape.non_excluded_bases:
        best: tuple[str, str, int, int] | None = None
        for base in shape.non_excluded_bases:
            siblings = existing_by_base.get(base, ())
            if len(siblings) < _THIN_LEAF_DENSE_FAMILY_MIN_SIBLINGS:
                continue
            thin_count = sum(1 for sib in siblings if sib.is_thin)
            if thin_count < _THIN_LEAF_MIN_THIN_SIBLINGS:
                continue
            base_is_behavioral = base in shapes_by_symbol and shapes_by_symbol[base].is_behavioral
            if _is_heterogeneous_sum_family(shape, base_is_behavioral, siblings):
                continue
            if best is None or len(siblings) > best[2]:
                best = (base, "dense_subclass_family", len(siblings), thin_count)
        return best
    if shape.is_standalone_thin_dataclass:
        existing_dc = existing_thin_dc_by_rel.get(shape.location.file_path, ())
        if len(existing_dc) >= _THIN_LEAF_DENSE_MODULE_DATACLASS_MIN:
            return (
                shape.location.file_path,
                "dense_module_dataclass_family",
                len(existing_dc),
                len(existing_dc),
            )
    return None
