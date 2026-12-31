from __future__ import annotations
import ast
from collections import Counter
import subprocess
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from nominal_refactor_advisor.descriptor_algebra import MappingOptionProperty, decode_toml_bool, normalize_toml_options
from pathlib import Path
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.cache_checkout import relative_posix_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.semantic_match import iter_ast_nodes
from nominal_refactor_advisor.source_identity import PythonSourcePathDiscovery, PythonSourcePathPolicy
from abc import ABC
_ADDITIVE_SPLIT_GAMING_PATTERNS: frozenset[PatternId] = frozenset({PatternId.BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT, PatternId.SIBLING_OVERRIDE_STEP, PatternId.SINGLE_CONSUMER_MIXIN, PatternId.OWN_STATE_BRANCH_ANSWER, PatternId.CONSTANT_SUBTYPE_ANSWER})

def _logical_loc(source: str) -> int:
    count = 0
    for line in source.splitlines():
        if (stripped := line.strip()) and (not stripped.startswith('#')):
            count += 1
    return count

def _module_size_stats(tree: ast.AST) -> tuple[int, dict[str, int]]:
    from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
    node_count = 0
    classes: dict[str, int] = {}
    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, ast.ClassDef):
            classes.setdefault(node.name, node.lineno)
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            for syn in _synthetic_dynamic_class_defs(stmt):
                classes.setdefault(syn.name, getattr(syn, 'lineno', stmt.lineno))
    return (node_count, classes)


@dataclass(frozen=True)
class ChangedCodeSizeDelta:
    class_delta: int = 0
    loc_delta: int = 0
    ast_node_delta: int = 0
    added_classes: tuple[tuple[str, str, int], ...] = ()

    def detect_thin_leaf_creation(self, *, repo_root: Path, head_modules: Sequence[ParsedModule]) -> tuple[ThinLeafCreationRecord, ...]:
        if self.class_delta <= 0 or not self.added_classes:
            return ()
        added_keys: frozenset[tuple[str, str]] = frozenset(((rel, name) for rel, name, _ in self.added_classes))
        added_rels: frozenset[str] = frozenset((rel for rel, _ in added_keys))
        non_test_modules: list[tuple[int, str, ParsedModule]] = []
        for idx, mod in enumerate(head_modules):
            if not _is_test_relpath((rel := relative_posix_path(mod.resolved_file_path, repo_root))):
                non_test_modules.append((idx, rel, mod))
        shapes_by_idx: dict[int, list[_ClassShape]] = {}
        subclassed_names: set[str] = set()
        added_shapes: list[_ClassShape] = []
        for idx, rel, mod in non_test_modules:
            if rel not in added_rels:
                continue
            shapes = _collect_class_shapes(mod.module, rel)
            shapes_by_idx[idx] = shapes
            for shape in shapes:
                subclassed_names.update(shape.bases)
                if ((loc := shape.location).file_path, loc.symbol) in added_keys:
                    added_shapes.append(shape)
        if not (thin_added := [shape for shape in added_shapes if shape.is_thin_candidate and shape.location.symbol not in subclassed_names]):
            return ()
        needed_bases: frozenset[str] = frozenset((base for shape in thin_added for base in shape.non_excluded_bases))
        pass2_tokens: frozenset[str] = needed_bases | frozenset((shape.location.symbol for shape in thin_added))
        for idx, rel, mod in non_test_modules:
            if idx in shapes_by_idx:
                continue
            source = mod.source
            if not any((token in source for token in pass2_tokens)):
                continue
            shapes = _collect_class_shapes(mod.module, rel)
            shapes_by_idx[idx] = shapes
            for shape in shapes:
                subclassed_names.update(shape.bases)
        if needed_bases and (candidate_sibling_names := {shape.location.symbol for shapes in shapes_by_idx.values() for shape in shapes if shape.is_unsubclassed_candidate_sibling(added_keys=added_keys, subclassed_names=subclassed_names, needed_bases=needed_bases)}):
            for idx, rel, mod in non_test_modules:
                if idx in shapes_by_idx:
                    continue
                source = mod.source
                if not any((name in source for name in candidate_sibling_names)):
                    continue
                subclassed_names.update(_collect_class_bases(mod.module))
        existing_by_base: dict[str, list[_ClassShape]] = {}
        existing_thin_dc_by_rel: dict[str, list[_ClassShape]] = {}
        shapes_by_symbol: dict[str, _ClassShape] = {}
        for idx in sorted(shapes_by_idx):
            for shape in shapes_by_idx[idx]:
                loc = shape.location
                sym = loc.symbol
                shapes_by_symbol.setdefault(sym, shape)
                if (loc.file_path, sym) in added_keys or sym in subclassed_names:
                    continue
                for base in shape.non_excluded_bases:
                    existing_by_base.setdefault(base, []).append(shape)
                if shape.is_standalone_thin_dataclass:
                    existing_thin_dc_by_rel.setdefault(loc.file_path, []).append(shape)
        records: list[ThinLeafCreationRecord] = []
        for shape in added_shapes:
            if shape.location.symbol in subclassed_names or not shape.is_thin_candidate or (match := _match_dense_family(shape, existing_by_base, existing_thin_dc_by_rel, shapes_by_symbol)) is None:
                continue
            family_owner, family_kind, sib_count, thin_count = match
            records.append(ThinLeafCreationRecord(rel_path=shape.location.file_path, line=shape.location.line, symbol=shape.location.symbol, family_owner=family_owner, family_kind=family_kind, existing_sibling_count=sib_count, thin_sibling_count=thin_count, data_field_count=shape.data_field_count, class_delta=self.class_delta))
        return tuple(records)

    def _provenance_hierarchy_split_record(
        self,
        low_mdl_cleared: Sequence[RefactorFinding],
        class_index: CompactClassFamilyIndex,
        repo_root: Path,
        *,
        head_findings: Sequence[RefactorFinding],
        changed_files: Sequence[str],
    ) -> UncompressedHierarchySplitRecord | None:
        syms_by_pair: dict[tuple[str, str], list[str]] = {}
        direct_child_counts: Counter[str] = Counter()
        for sym, decl in class_index.classes_by_symbol.items():
            syms_by_pair.setdefault((_rel_posix(decl.file_path, repo_root), decl.simple_name), []).append(sym)
            for base_sym in decl.resolved_base_symbols:
                direct_child_counts[base_sym] += 1
        matched_added: list[tuple[str, str, int]] = []
        matched_indices: set[int] = set()
        for entry in self.added_classes:
            rel, cls_name, _lineno = entry
            pair = (_rel_posix(rel, repo_root), cls_name)
            related_owners: set[tuple[str, str]] = {pair}
            matched_syms = syms_by_pair[pair] if pair in syms_by_pair else []
            can_branch = not matched_syms
            for sym in matched_syms:
                decl = class_index.classes_by_symbol[sym]
                if decl.direct_base_count > 0 or direct_child_counts[sym] >= 2:
                    can_branch = True
                for fam_sym in (sym, *class_index.ancestor_symbols(sym), *class_index.descendant_symbols(sym)):
                    if fam_sym in class_index.classes_by_symbol:
                        fam_decl = class_index.classes_by_symbol[fam_sym]
                        fam_path = _rel_posix(fam_decl.file_path, repo_root)
                        related_owners.add((fam_path, fam_sym))
                        related_owners.add((fam_path, fam_decl.simple_name))
            entry_matched = False
            for idx, finding in enumerate(low_mdl_cleared):
                if finding.pattern_id not in _ADDITIVE_SPLIT_GAMING_PATTERNS and not can_branch:
                    continue
                if any(
                    (_rel_posix(loc.file_path, repo_root), token) in related_owners
                    for loc in finding.evidence
                    for token in _symbol_class_tokens(loc.symbol)
                ):
                    matched_indices.add(idx)
                    entry_matched = True
            if entry_matched:
                matched_added.append(entry)
        if not matched_added or not matched_indices:
            return None
        rel_path, first_cls, first_line = matched_added[0]
        related_cleared = [low_mdl_cleared[idx] for idx in sorted(matched_indices)]
        return UncompressedHierarchySplitRecord(
            rel_path=rel_path,
            line=first_line,
            symbol=first_cls,
            added_class_names=tuple(dict.fromkeys((cls_name for _rel, cls_name, _ln in matched_added))),
            cleared_detectors=tuple(dict.fromkeys((finding.detector_id for finding in related_cleared))),
            size_delta=self,
            suggested_collapse_commands=touched_file_collapse_commands(head_findings, changed_files),
        )


def compute_changed_code_size_delta(*, repo_root: Path, head_modules: Iterable[ParsedModule], base_modules: Iterable[ParsedModule], changed_files: Sequence[str]) -> ChangedCodeSizeDelta:
    resolved_root = repo_root.resolve()
    if not (target_paths := frozenset((str((resolved_root / rel_path).resolve()) for rel_path in changed_files))):
        return ChangedCodeSizeDelta()
    head_loc = 0
    head_ast = 0
    head_classes: dict[tuple[str, str], int] = {}
    for mod in head_modules:
        if mod.resolved_file_path not in target_paths:
            continue
        head_loc += _logical_loc(mod.source)
        n_nodes, cls_map = _module_size_stats(mod.module)
        head_ast += n_nodes
        rel = relative_posix_path(mod.resolved_file_path, repo_root)
        for cls_name, lineno in cls_map.items():
            head_classes[rel, cls_name] = lineno
    base_loc = 0
    base_ast = 0
    base_class_names: set[str] = set()
    base_class_count = 0
    for mod in base_modules:
        if mod.resolved_file_path not in target_paths:
            continue
        base_loc += _logical_loc(mod.source)
        n_nodes, cls_map = _module_size_stats(mod.module)
        base_ast += n_nodes
        base_class_count += len(cls_map)
        base_class_names.update(cls_map.keys())
    return ChangedCodeSizeDelta(loc_delta=head_loc - base_loc, ast_node_delta=head_ast - base_ast, class_delta=len(head_classes) - base_class_count, added_classes=tuple(sorted(((rel, cls_name, lineno) for (rel, cls_name), lineno in head_classes.items() if cls_name not in base_class_names))))
_MIXIN_COLLAPSE_DETECTORS: frozenset[str] = frozenset({'single_consumer_mixin', 'unnecessary_mixin'})
_TOUCHED_COLLAPSE_DETECTORS: frozenset[str] = _MIXIN_COLLAPSE_DETECTORS | frozenset({'single_subclass_hierarchy', 'trivial_subclass', 'dead_subclass', 'empty_subclass', 'redundant_wrapper_class', 'single_impl_base_class'})

def _normalize_rel_posix(path: str) -> str:
    return path.replace('\\', '/').lstrip('./')

def touched_file_collapse_commands(head_findings: Sequence[RefactorFinding], changed_files: Sequence[str], *, limit: int=3) -> tuple[str, ...]:
    if not head_findings or not changed_files:
        return ()
    changed_norm = {_normalize_rel_posix(p) for p in changed_files if p}
    commands: list[str] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for finding in head_findings:
        if (primary := finding.primary_evidence) is None or (rel := _normalize_rel_posix(primary.file_path)) not in changed_norm or (not finding.detector_id in _TOUCHED_COLLAPSE_DETECTORS):
            continue
        symbol = primary.symbol or ''
        line = primary.line
        if (dedup_key := (rel, finding.detector_id, symbol)) in seen_keys:
            continue
        seen_keys.add(dedup_key)
        target_label = f'{symbol} ({rel}:{line})' if symbol else f'{rel}:{line}'
        commands.append(f'`nra codemod collapse-mixin {rel} --class {symbol} --apply` (or `nra fix {rel} --detector {finding.detector_id} --apply`) for `{target_label}`' if finding.detector_id in _MIXIN_COLLAPSE_DETECTORS and symbol else f'`nra fix {rel} --detector {finding.detector_id} --apply` for `{target_label}`')
        if len(commands) >= limit:
            break
    return tuple(commands)

@dataclass(frozen=True, slots=True)
class _LocatedGateRecord:
    rel_path: str
    line: int
    symbol: str

@dataclass(frozen=True, slots=True)
class UncompressedHierarchySplitRecord(_LocatedGateRecord):
    added_class_names: tuple[str, ...]
    cleared_detectors: tuple[str, ...]
    size_delta: ChangedCodeSizeDelta
    suggested_collapse_commands: tuple[str, ...] = ()

    def format_collapse_hint(self):
        return '' if not self.suggested_collapse_commands else f" Touched-file collapse move(s): {'; '.join(self.suggested_collapse_commands)}."

def _symbol_class_tokens(symbol: str) -> tuple[str, ...]:
    if not symbol:
        return ()
    tokens = [symbol]
    if len((parts := symbol.split('.'))) >= 2:
        tokens.append(parts[-1])
        tokens.append(parts[-2])
    return tuple(tokens)

def _rel_posix(path: str | Path, repo_root: Path) -> str:
    if (candidate := Path(path)).is_absolute():
        try:
            candidate = candidate.resolve().relative_to(repo_root.resolve())
        except ValueError:
            return candidate.as_posix()
    return candidate.as_posix()

def detect_uncompressed_hierarchy_split(
    size_delta: ChangedCodeSizeDelta,
    gone_findings: Sequence[RefactorFinding],
    *,
    head_findings: Sequence[RefactorFinding] = (),
    changed_files: Sequence[str] = (),
    provenance: tuple[CompactClassFamilyIndex, Path] | None = None,
    cross_repo_net_loc: CrossRepoProdNetLoc | None = None,
) -> UncompressedHierarchySplitRecord | None:
    effective_loc_delta = (
        cross_repo_net_loc.combined_net_loc if cross_repo_net_loc else size_delta.loc_delta
    )
    if (
        not gone_findings
        or not (
            size_delta.class_delta > 0
            and effective_loc_delta > 0
            and size_delta.ast_node_delta > 0
            and bool(size_delta.added_classes)
        )
        or not (
            low_mdl_cleared := [
                finding
                for finding in gone_findings
                if finding.detector_id != 'dynamic_class_factory'
                and (
                    finding.pattern_id in _ADDITIVE_SPLIT_GAMING_PATTERNS
                    or finding.metrics.estimated_removable_loc() <= 4
                )
            ]
        )
    ):
        return None
    if provenance:
        return size_delta._provenance_hierarchy_split_record(
            low_mdl_cleared,
            provenance[0],
            provenance[1],
            head_findings=head_findings,
            changed_files=changed_files,
        )
    rel_path, first_cls, first_line = size_delta.added_classes[0]
    return UncompressedHierarchySplitRecord(
        rel_path=rel_path,
        line=first_line,
        symbol=first_cls,
        added_class_names=tuple(dict.fromkeys((cls_name for _rel, cls_name, _ln in size_delta.added_classes))),
        cleared_detectors=tuple(dict.fromkeys((finding.detector_id for finding in low_mdl_cleared))),
        size_delta=size_delta,
        suggested_collapse_commands=touched_file_collapse_commands(head_findings, changed_files),
    )

@dataclass(frozen=True)
class RepoProdLocDelta:
    repo_name: str
    added_lines: int
    deleted_lines: int

    @property
    def net_loc(self):
        return self.added_lines - self.deleted_lines

@dataclass(frozen=True)
class CrossRepoProdNetLoc(ABC):
    primary_loc_delta: int
    sibling_deltas: tuple[RepoProdLocDelta, ...]

    @property
    def combined_net_loc(self) -> int:
        return self.primary_loc_delta + sum((item.net_loc for item in self.sibling_deltas))

    def format_lines(self) -> tuple[str, ...]:
        lines = ['', f'## CROSS-REPO PROD NET LOC ({self.combined_net_loc:+d} net prod LOC across {1 + len(self.sibling_deltas)} repo(s))', f'- Primary repo: {self.primary_loc_delta:+d} prod LOC']
        for item in self.sibling_deltas:
            lines.append(f'- Sibling `{item.repo_name}`: {item.net_loc:+d} prod LOC (+{item.added_lines}/-{item.deleted_lines})')
        return tuple(lines)

def _is_test_relpath(relpath: str) -> bool:
    parts = relpath.replace('\\', '/').split('/')
    filename = parts[-1]
    return True if 'tests' in parts or 'test' in parts else filename.startswith('test_') or filename.endswith('_test.py')

def _parse_git_numstat_prod_py(stdout: str) -> tuple[int, int]:
    added_total = 0
    deleted_total = 0
    for line in stdout.splitlines():
        if len((cols := line.split('\t'))) < 3:
            continue
        add_s, del_s, rel = (cols[0], cols[1], cols[2])
        if not rel.endswith('.py') or _is_test_relpath(rel):
            continue
        if add_s.isdigit():
            added_total += int(add_s)
        if del_s.isdigit():
            deleted_total += int(del_s)
    return (added_total, deleted_total)

def _git_numstat(root: Path, args: tuple[str, ...]) -> tuple[int, int] | None:
    try:
        proc = subprocess.run(['git', '-C', str(root), 'diff', '--numstat', *args, '--', '*.py'], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return None if proc.returncode != 0 else _parse_git_numstat_prod_py(proc.stdout)

def _git_toplevel(path: Path) -> Path | None:
    try:
        proc = subprocess.run(['git', '-C', str(path), 'rev-parse', '--show-toplevel'], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return None if proc.returncode != 0 else Path(out).resolve() if (out := proc.stdout.strip()) else None

def _git_repo_prod_loc_delta(root: Path) -> RepoProdLocDelta:
    added, deleted = (0, 0)
    if (working := _git_numstat(root, ('HEAD',))) is not None and (working[0] > 0 or working[1] > 0):
        added, deleted = working
    elif (branch := _git_numstat(root, ('origin/main...HEAD',))) is not None:
        added, deleted = branch
    return RepoProdLocDelta(repo_name=root.name, added_lines=added, deleted_lines=deleted)

def compute_cross_repo_prod_net_loc(primary_loc_delta: int, context_roots: Sequence[Path], *, primary_repo_root: Path | None=None) -> CrossRepoProdNetLoc | None:
    if not context_roots:
        return None
    seen_roots: set[Path] = set()
    if primary_repo_root is not None:
        primary_top = _git_toplevel(primary_repo_root)
        seen_roots.add(primary_top if primary_top is not None else primary_repo_root.resolve())
    distinct_siblings: list[Path] = []
    for root in context_roots:
        if (canonical := (top if (top := _git_toplevel(root)) is not None else root.resolve())) in seen_roots:
            continue
        seen_roots.add(canonical)
        distinct_siblings.append(canonical)
    return None if not distinct_siblings else CrossRepoProdNetLoc(primary_loc_delta=primary_loc_delta, sibling_deltas=tuple((_git_repo_prod_loc_delta(root) for root in distinct_siblings)))

@dataclass(frozen=True, slots=True)
class CompressionGateVerdict(ABC):
    passed: bool
    required_min_loc_reduction: int
    size_delta: ChangedCodeSizeDelta
    certified_mdl_savings: float
    reason: str
    gone_finding_count: int = 0
    eliminated_class_count: int = 0
    cross_repo_net_loc: CrossRepoProdNetLoc | None = None

    def format_lines(self) -> tuple[str, ...]:
        d = self.size_delta
        lines = ['', f"## COMPRESSION GATE {('PASSED' if self.passed else 'FAILED')}", f'- Net delta: LOC {d.loc_delta:+d} | AST nodes {d.ast_node_delta:+d} | classes {d.class_delta:+d} | GONE {self.gone_finding_count} | certified MDL savings {self.certified_mdl_savings:.1f} bits']
        if (cross := self.cross_repo_net_loc):
            lines.append(f'- Cross-repo combined prod net LOC: {cross.combined_net_loc:+d} ({1 + len(cross.sibling_deltas)} repo(s))')
        lines.append(f'- Verdict: {self.reason}')
        return tuple(lines)

def certify_nominal_composition_compression(*, base_modules: Sequence[ParsedModule], head_modules: Sequence[ParsedModule]) -> CompressionCertificate | None:
    base = CompactClassFamilyIndex.from_modules(tuple(base_modules))
    head = CompactClassFamilyIndex.from_modules(tuple(head_modules))
    if base.duplicate_file_paths_by_qualname or head.duplicate_file_paths_by_qualname or (original := base.classes_by_symbol).keys() - (current := head.classes_by_symbol).keys() or (not (added := (current.keys() - original.keys()))):
        return None
    expansions: dict[str, tuple[str, ...]] = {}
    for symbol in added:
        if (declaration := current[symbol]).direct_member_declarations or declaration.body_declarations or (not declaration.base_references_are_complete) or (not declaration.class_decorators_are_promotion_safe) or (len((bases := declaration.resolved_base_symbols)) < 2) or added.intersection(bases):
            return None
        expansions[symbol] = bases
    consumers: Counter[str] = Counter()
    changed: list[str] = []
    before_edges = 0
    after_edges = sum((len(bases) for bases in expansions.values()))
    for symbol, previous in original.items():
        if previous.resolved_base_symbols == (following := current[symbol]).resolved_base_symbols:
            continue
        if not previous.base_references_are_complete or not following.base_references_are_complete or tuple((parent for reference in following.resolved_base_symbols for parent in expansions.get(reference, (reference,)))) != previous.resolved_base_symbols:
            return None
        consumers.update((reference for reference in following.resolved_base_symbols if reference in added))
        changed.append(symbol)
        before_edges += len(previous.resolved_base_symbols)
        after_edges += len(following.resolved_base_symbols)
    return None if any((consumers[symbol] < 2 for symbol in added)) else certificate if (certificate := CompressionCertificate.from_wiring_compression(before_wiring_objects=before_edges, after_wiring_objects=after_edges, grammar_objects=len(added), semantic_axes=changed)).pays_rent else None

def evaluate_compression_gate(size_delta: ChangedCodeSizeDelta, *, min_net_reduction: int=0, certified_mdl_savings: float=0.0, gone_finding_count: int=0, cross_repo_net_loc: CrossRepoProdNetLoc | None=None) -> CompressionGateVerdict:
    effective_loc_delta = cross_repo_net_loc.combined_net_loc if cross_repo_net_loc else size_delta.loc_delta
    has_structural_progress = gone_finding_count > 0 or size_delta.class_delta < 0 or certified_mdl_savings > 0.0
    if min_net_reduction > 0:
        loc_ok = -effective_loc_delta >= min_net_reduction
        passed = loc_ok and has_structural_progress
        reason = f'Removed {-size_delta.loc_delta} net LOC (>= required {min_net_reduction}) with structural compression (GONE: {gone_finding_count}, classes {size_delta.class_delta:+d}, certified MDL savings {certified_mdl_savings:.1f}).' if passed else f'Removed {-size_delta.loc_delta} net LOC (>= {min_net_reduction}) but achieved zero structural compression (GONE: {gone_finding_count}, classes {size_delta.class_delta:+d}, certified MDL savings {certified_mdl_savings:.1f}). Eliminate at least one finding, class/owner, or certified MDL duplicate instead of extracting local helpers.' if loc_ok else f'Required at least {min_net_reduction} net LOC removed, but net LOC delta is {size_delta.loc_delta:+d} (net AST {size_delta.ast_node_delta:+d}, classes {size_delta.class_delta:+d}, GONE: {gone_finding_count}).'
    else:
        size_compressed = size_delta.loc_delta < 0 or size_delta.ast_node_delta < 0 or certified_mdl_savings > 0.0
        passed = size_compressed and has_structural_progress
        reason = f'Diff achieved structural compression (GONE: {gone_finding_count}, classes {size_delta.class_delta:+d}, net LOC {size_delta.loc_delta:+d}, certified MDL savings {certified_mdl_savings:.1f}).' if passed else f'Local code-size trim (net LOC {size_delta.loc_delta:+d}, net AST {size_delta.ast_node_delta:+d}) achieved zero structural compression (GONE: {gone_finding_count}, classes {size_delta.class_delta:+d}, certified MDL savings {certified_mdl_savings:.1f}). Eliminate at least one finding, class/owner, or certified MDL duplicate instead of extracting local helpers.' if size_compressed else f'Cleanup PR did not compress code size or MDL (net LOC {size_delta.loc_delta:+d}, net AST {size_delta.ast_node_delta:+d}, classes {size_delta.class_delta:+d}, GONE: {gone_finding_count}, certified MDL savings {certified_mdl_savings:.1f}). Pull a positive-MDL target from HIGH-LEVERAGE REFACTOR FRONTIER instead of farming micro-edits.'
    return CompressionGateVerdict(passed=passed, required_min_loc_reduction=min_net_reduction, size_delta=size_delta, certified_mdl_savings=certified_mdl_savings, reason=reason, gone_finding_count=gone_finding_count, eliminated_class_count=max(0, -size_delta.class_delta), cross_repo_net_loc=cross_repo_net_loc)

def is_low_leverage_micro_finding(finding: RefactorFinding) -> bool:
    return finding.pattern_id.is_micro_split or finding.metrics.is_micro_split_candidate()

def _parse_nonneg_int_setting(raw: object) -> int:
    return 0 if raw in (True, False) or not raw else max(int(str(raw)), 0)


@dataclass(frozen=True)
class RepoCompressionDefaults:
    raw_options: Mapping[str, object] = field(default_factory=dict, repr=False)
    require_compression = MappingOptionProperty[bool](decode_toml_bool, False)
    min_net_reduction = MappingOptionProperty[int](_parse_nonneg_int_setting, 0)
    min_gone = MappingOptionProperty[int](_parse_nonneg_int_setting, 0)
    drain_plan = MappingOptionProperty[bool](decode_toml_bool, False)
    fail_on_new = MappingOptionProperty[bool](decode_toml_bool, False)
    fail_on_partial_sweep = MappingOptionProperty[bool](decode_toml_bool, False)
    allow_partial_sweep = MappingOptionProperty[bool](decode_toml_bool, False)

    @classmethod
    def from_toml_table(cls, raw_body: Mapping[str, object]) -> RepoCompressionDefaults:
        return cls(raw_options=normalize_toml_options(raw_body))

    def with_overrides(self, **overrides: object) -> RepoCompressionDefaults:
        return RepoCompressionDefaults(raw_options={**self.raw_options, **overrides})

    @property
    def optional_min_net_reduction(self) -> int | None:
        return self.min_net_reduction if self.min_net_reduction > 0 else None

    @property
    def optional_min_gone(self) -> int | None:
        return self.min_gone if self.min_gone > 0 else None


def load_repo_compression_defaults(start_path: Path) -> RepoCompressionDefaults:
    if (current := start_path.resolve()).is_file():
        current = current.parent
    for directory in (current, *current.parents):
        if not (pyproject := (directory / 'pyproject.toml')).is_file():
            continue
        try:
            nra_cfg = tomllib.loads(pyproject.read_text(encoding='utf-8'))['tool']['nominal-refactor-advisor']
            return RepoCompressionDefaults.from_toml_table(nra_cfg)
        except (OSError, tomllib.TOMLDecodeError, AttributeError, KeyError, TypeError, ValueError):
            return RepoCompressionDefaults()
    return RepoCompressionDefaults()


def resolve_diff_base_policy(*, start_path: Path, require_compression: bool, min_net_reduction: int=0, allow_zero_compression: bool=False, min_gone: int=0, drain_plan: bool=False, fail_on_new: bool=False, fail_on_partial_sweep: bool=False, allow_partial_sweep: bool=False) -> RepoCompressionDefaults:
    defaults = load_repo_compression_defaults(start_path)
    effective_require = False if allow_zero_compression else (require_compression or defaults.require_compression)
    effective_min_net = 0 if allow_zero_compression else (max(min_net_reduction, 0) or defaults.min_net_reduction)
    return defaults.with_overrides(
        require_compression=effective_require,
        min_net_reduction=effective_min_net,
        min_gone=max(min_gone, 0) or defaults.min_gone,
        drain_plan=drain_plan or defaults.drain_plan,
        fail_on_new=fail_on_new or defaults.fail_on_new,
        fail_on_partial_sweep=False if allow_partial_sweep else (fail_on_partial_sweep or defaults.fail_on_partial_sweep),
        allow_partial_sweep=allow_partial_sweep,
    )

@dataclass(frozen=True)
class AutoFixPlanCoverage:
    gone_autofix_count: int = 0
    remaining_autofix_count: int = 0
    total_autofix_count: int = 0
    remaining_autofix_files: tuple[str, ...] = ()

    def coverage_percent(self) -> float:
        return 100.0 if self.total_autofix_count <= 0 else round(100.0 * self.gone_autofix_count / self.total_autofix_count, 1)

    def bulk_plan_command(self) -> str:
        return f"nra fix {(' '.join(self.remaining_autofix_files) if 0 < len(self.remaining_autofix_files) <= 4 else '.')} --apply"

    def coverage_line(self) -> str:
        return f'Auto-fixable plan coverage: {self.gone_autofix_count} / {self.total_autofix_count} ({self.coverage_percent():.1f}%) — {self.remaining_autofix_count} 1-command ops remaining'

    def promoted_bulk_plan_line(self) -> str | None:
        if self.remaining_autofix_count <= 0:
            return None
        file_count = len(self.remaining_autofix_files)
        return f"BULK PLAN (1 command -> -{self.remaining_autofix_count} findings{(f' across {file_count} file(s)' if file_count > 0 else '')}): `{self.bulk_plan_command()}`"

@dataclass(frozen=True)
class YieldGateVerdict(ABC):
    passed: bool
    min_gone: int
    actual_gone: int
    drain_plan: bool
    remaining_autofix_count: int
    reasons: tuple[str, ...] = ()
    recommended_command: str | None = None

    def format_lines(self) -> list[str]:
        if self.passed:
            parts = [f'GONE {self.actual_gone}']
            if self.min_gone > 0:
                parts.append(f'min_gone {self.min_gone}')
            if self.drain_plan:
                parts.append(f'remaining auto-fixable ops: {self.remaining_autofix_count}')
            return [f"YIELD GATE: PASS ({', '.join(parts)})"]
        lines = ['YIELD GATE: FAIL — batch yield below requested floor']
        lines.extend((f'  - {reason}' for reason in self.reasons))
        if self.recommended_command:
            lines.append(f'  -> Run bulk plan: `{self.recommended_command}`')
        return lines

def evaluate_yield_gate(*, actual_gone: int, min_gone: int, drain_plan: bool, autofix_coverage: AutoFixPlanCoverage) -> YieldGateVerdict:
    remaining = autofix_coverage.remaining_autofix_count
    reasons: list[str] = []
    if min_gone > 0 and actual_gone < min_gone:
        reasons.append(f'GONE findings ({actual_gone}) below required --min-gone floor ({min_gone}).')
    if drain_plan and remaining > 0:
        reasons.append(f'--drain-plan requires 0 remaining auto-fixable ops, but {remaining} remain unapplied.')
    return YieldGateVerdict(passed=not reasons, min_gone=min_gone, actual_gone=actual_gone, drain_plan=drain_plan, remaining_autofix_count=remaining, reasons=tuple(reasons), recommended_command=autofix_coverage.bulk_plan_command() if remaining > 0 else None)
_ABSTRACTION_BASE_NAMES = frozenset({'Protocol', 'ABC', 'Generic'})
_ADAPTER_NAME_SUFFIXES = ('Adapter', 'Wrapper', 'Bridge', 'Shim')

@dataclass(frozen=True)
class GeneralizationTaxRecord(_LocatedGateRecord):
    abstraction_kind: str
    class_loc: int
    consumer_count: int
    effective_loc_delta: int

def _expr_tail_name(node: ast.expr) -> str:
    cur: ast.expr = node
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else cur.attr if isinstance(cur, ast.Attribute) else ''

def _added_abstraction_collector(root: ast.AST, target_names: frozenset[str]) -> list[tuple[str, int, str, int]]:
    return [(node.name, node.lineno, kind, max(1, (node.end_lineno or node.lineno) - node.lineno + 1)) for node in iter_ast_nodes(root, ast.ClassDef) if node.name in target_names and (kind := ('protocol_or_generic_base' if {_expr_tail_name(base) for base in node.bases} & _ABSTRACTION_BASE_NAMES else next(('adapter_wrapper' for suffix in _ADAPTER_NAME_SUFFIXES if node.name.endswith(suffix)), '')))]

def _count_consumers(root: ast.AST, tracked_names: frozenset[str], module_key: str) -> dict[str, set[str]]:
    consumers: dict[str, set[str]] = {name: set() for name in tracked_names}

    def scan(node: ast.AST, cur_cls: str) -> None:
        match node:
            case ast.ClassDef():
                for base in node.bases:
                    if (bname := _expr_tail_name(base)) in tracked_names and node.name != bname:
                        consumers[bname].add(f'{module_key}:{node.name}')
                for stmt in node.body:
                    scan(stmt, node.name)
                return
            case ast.Name() if node.id in tracked_names and cur_cls != node.id:
                consumers[node.id].add(f'{module_key}:{cur_cls or module_key}')
            case ast.Attribute() if node.attr in tracked_names and cur_cls != node.attr:
                consumers[node.attr].add(f'{module_key}:{cur_cls or module_key}')
        for child in ast.iter_child_nodes(node):
            scan(child, cur_cls)
    scan(root, '')
    return consumers

def _iter_sibling_py_trees(context_roots: Sequence[Path], *, tracked: frozenset[str], already_scanned: frozenset[str]) -> Iterator[tuple[str, ast.Module]]:
    policy = PythonSourcePathPolicy(include_tests=False)
    for root in context_roots:
        if not root.exists():
            continue
        resolved_root = root.resolve()
        for py_path in PythonSourcePathDiscovery(resolved_root, policy).paths():
            if str(py_path.resolve()) in already_scanned:
                continue
            rel = str(py_path.relative_to(resolved_root))
            if _is_test_relpath(rel):
                continue
            source = py_path.read_text(encoding='utf-8', errors='ignore')
            if not any((name in source for name in tracked)):
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            yield (f'{root.name}/{rel}', tree)

def detect_generalization_tax(size_delta: ChangedCodeSizeDelta, *, repo_root: Path, head_modules: Iterable[ParsedModule], changed_files: Sequence[str], context_roots: Sequence[Path]=(), cross_repo_net_loc: CrossRepoProdNetLoc | None=None) -> tuple[GeneralizationTaxRecord, ...]:
    if (effective_loc_delta := (cross_repo_net_loc.combined_net_loc if cross_repo_net_loc else size_delta.loc_delta)) <= 0 or not size_delta.added_classes:
        return ()
    changed_set = set(changed_files)
    added_by_rel: dict[str, set[str]] = {}
    for rel_path, cls_name, _line in size_delta.added_classes:
        added_by_rel.setdefault(rel_path, set()).add(cls_name)
    modules_list = list(head_modules)
    candidates: list[tuple[str, str, int, str, int]] = []
    for mod in modules_list:
        if not ((rel := relative_posix_path(mod.resolved_file_path, repo_root)) not in changed_set or rel not in added_by_rel):
            candidates.extend(((rel, cls_name, lineno, kind, cls_loc) for cls_name, lineno, kind, cls_loc in _added_abstraction_collector(mod.module, frozenset(added_by_rel[rel]))))
    if not candidates:
        return ()
    tracked = frozenset((item[1] for item in candidates))
    consumers_by_name: dict[str, set[str]] = {name: set() for name in tracked}
    scanned_paths: set[str] = set()
    for mod in modules_list:
        scanned_paths.add(mod.resolved_file_path)
        if _is_test_relpath((rel := relative_posix_path(mod.resolved_file_path, repo_root))):
            continue
        if not any((name in mod.source for name in tracked)):
            continue
        for name, sites in _count_consumers(mod.module, tracked, rel).items():
            consumers_by_name[name].update(sites)
    for sib_key, sib_tree in _iter_sibling_py_trees(context_roots, tracked=tracked, already_scanned=frozenset(scanned_paths)):
        for name, sites in _count_consumers(sib_tree, tracked, sib_key).items():
            consumers_by_name[name].update(sites)
    return tuple((GeneralizationTaxRecord(rel_path=rel, line=lineno, symbol=cls_name, abstraction_kind=kind, class_loc=cls_loc, consumer_count=consumer_count, effective_loc_delta=effective_loc_delta) for rel, cls_name, lineno, kind, cls_loc in candidates if (consumer_count := len(consumers_by_name[cls_name])) <= 1))
_THIN_LEAF_DENSE_FAMILY_MIN_SIBLINGS = 4
_THIN_LEAF_MIN_THIN_SIBLINGS = 2
_THIN_LEAF_DENSE_MODULE_DATACLASS_MIN = 6
_THIN_LEAF_MAX_DATA_FIELDS = 2
_THIN_LEAF_MAX_COLLAPSIBLE_UNION_FIELDS = 4
_NON_DATA_ANNOTATION_NAMES: frozenset[str] = frozenset({'ClassVar', 'Literal'})
_THIN_LEAF_EXCLUDED_BASES: frozenset[str] = frozenset({'object', 'ABC', 'Generic', 'Protocol', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'Exception', 'BaseException', 'TypedDict', 'NamedTuple'})

@dataclass(frozen=True)
class ThinLeafCreationRecord(_LocatedGateRecord):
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

    def is_unsubclassed_candidate_sibling(self, *, added_keys: frozenset[tuple[str, str]], subclassed_names: set[str], needed_bases: frozenset[str]) -> bool:
        return False if ((loc := self.location).file_path, (sym := loc.symbol)) in added_keys or sym in subclassed_names else any((base in needed_bases for base in self.non_excluded_bases))

    @property
    def is_behavioral(self) -> bool:
        return self.is_abc or self.non_trivial_method_count > 0

def _is_trivial_return_expr(node: ast.AST) -> bool:
    match node:
        case ast.Constant() | ast.Name() | ast.Attribute():
            return True
        case ast.Tuple(elts=elts):
            return all((_is_trivial_return_expr(elt) for elt in elts))
    return False

def _is_trivial_method_body(body: Sequence[ast.stmt]) -> bool:
    if not (rest := body[1 if body and isinstance(body[0], ast.Expr) and _is_trivial_return_expr(body[0].value) else 0:]):
        return True
    if len(rest) > 1:
        return False
    if isinstance((stmt := rest[0]), ast.Pass):
        return True
    return _is_trivial_return_expr(stmt.value) if isinstance(stmt, ast.Expr) else stmt.value is None or _is_trivial_return_expr(stmt.value) if isinstance(stmt, ast.Return) else False

def _scan_class_body_shape(body: Sequence[ast.stmt]) -> tuple[int, int, list[str]]:
    data_fields = non_trivial = 0
    field_names: list[str] = []

    def scan(node: ast.AST) -> None:
        nonlocal data_fields, non_trivial
        match node:
            case ast.AnnAssign():
                if _expr_tail_name(node.annotation) not in _NON_DATA_ANNOTATION_NAMES:
                    data_fields += 1
                    if (fname := _expr_tail_name(node.target)):
                        field_names.append(fname)
                return
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if not _is_trivial_method_body(node.body):
                    non_trivial += 1
                return
            case ast.ClassDef():
                return
        for child in ast.iter_child_nodes(node):
            scan(child)
    for stmt in body:
        scan(stmt)
    return (non_trivial, data_fields, field_names)

def _collect_class_bases(tree: ast.Module) -> set[str]:
    return {name for node in ast.walk(tree) if isinstance(node, ast.ClassDef) for b in node.bases if (name := _expr_tail_name(b))}

def _collect_class_shapes(tree: ast.Module, rel_path: str) -> list[_ClassShape]:
    shapes: list[_ClassShape] = []
    for node in iter_ast_nodes(tree, ast.ClassDef):
        bases = tuple((name for b in node.bases if (name := _expr_tail_name(b))))
        non_excluded = tuple((b for b in bases if b not in _THIN_LEAF_EXCLUDED_BASES))
        has_excluded = any((b in _THIN_LEAF_EXCLUDED_BASES for b in bases))
        is_dc = any((_expr_tail_name(dec) == 'dataclass' for dec in node.decorator_list))
        non_trivial, data_fields, field_names = _scan_class_body_shape(node.body)
        is_thin = non_trivial == 0 and data_fields <= _THIN_LEAF_MAX_DATA_FIELDS
        shapes.append(_ClassShape(location=SourceLocation(rel_path, node.lineno, node.name), bases=bases, non_excluded_bases=non_excluded, is_thin=is_thin, is_thin_candidate=is_thin and (not has_excluded), is_standalone_thin_dataclass=is_thin and is_dc and (not non_excluded), data_field_count=data_fields, field_names=frozenset(field_names), non_trivial_method_count=non_trivial, is_abc='ABC' in bases or 'ABCMeta' in bases))
    return shapes

def _is_heterogeneous_sum_family(shape: _ClassShape, base_is_behavioral: bool, siblings: Sequence[_ClassShape]) -> bool:
    if shape.field_names and sum((1 for sib in siblings if sib.is_thin and sib.field_names == shape.field_names)) >= _THIN_LEAF_MIN_THIN_SIBLINGS:
        return False
    family_is_behavioral = base_is_behavioral or any((sib.non_trivial_method_count > 0 for sib in siblings))
    has_rich_payload_sibling = any((sib.data_field_count > _THIN_LEAF_MAX_DATA_FIELDS for sib in siblings))
    union_fields: set[str] = set(shape.field_names)
    for sib in siblings:
        union_fields.update(sib.field_names)
    return family_is_behavioral or has_rich_payload_sibling or len(union_fields) > _THIN_LEAF_MAX_COLLAPSIBLE_UNION_FIELDS

def _match_dense_family(shape: _ClassShape, existing_by_base: Mapping[str, Sequence[_ClassShape]], existing_thin_dc_by_rel: Mapping[str, Sequence[_ClassShape]], shapes_by_symbol: Mapping[str, _ClassShape]) -> tuple[str, str, int, int] | None:
    if shape.non_excluded_bases:
        best: tuple[str, str, int, int] | None = None
        for base in shape.non_excluded_bases:
            if not (len((siblings := existing_by_base.get(base, ()))) < _THIN_LEAF_DENSE_FAMILY_MIN_SIBLINGS or (thin_count := sum((1 for sib in siblings if sib.is_thin))) < _THIN_LEAF_MIN_THIN_SIBLINGS or _is_heterogeneous_sum_family(shape, base in shapes_by_symbol and shapes_by_symbol[base].is_behavioral, siblings)) and (best is None or len(siblings) > best[2]):
                best = (base, 'dense_subclass_family', len(siblings), thin_count)
        return best
    return (shape.location.file_path, 'dense_module_dataclass_family', len(existing_dc), len(existing_dc)) if shape.is_standalone_thin_dataclass and len((existing_dc := existing_thin_dc_by_rel.get(shape.location.file_path, ()))) >= _THIN_LEAF_DENSE_MODULE_DATACLASS_MIN else None
