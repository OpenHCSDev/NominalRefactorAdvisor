"""Worktree-independent merge-base baseline reuse and pure compact head->base carry-forward."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import tokenize
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, singledispatch
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    default_detector_types_for_analysis,
)
from nominal_refactor_advisor.analysis_cache import PythonVersion
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.cache_checkout import (
    checkout_relative_paths,
    semantic_root_labels,
)
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.diff_report_inputs import AnalysisTargetFields
from nominal_refactor_advisor.fork_point_types import CommitCodeIdentity
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.result_reuse import ReuseKey
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


def relative_module_sources_digest(
    modules: ParsedModuleSet,
    roots: tuple[Path, ...],
) -> str:
    """Checkout-relative digest of parsed module sources so worktrees share merge-base keys."""

    digest = hashlib.blake2s(digest_size=16)
    rel_paths = checkout_relative_paths(
        tuple(module.path for module in modules),
        roots,
    )
    entries = sorted(
        (
            rel_path,
            module.module_name,
            module.source_signature,
        )
        for rel_path, module in zip(rel_paths, modules, strict=True)
    )
    for entry in entries:
        digest.update(("\0".join(entry) + "\n").encode("utf-8"))
    return digest.hexdigest()


def relative_declaration_files_digest(
    modules: ParsedModuleSet,
    repo_root: Path,
    declaration_names: tuple[str, ...],
) -> str:
    """Digest project declaration files with repo-relative labels inside `repo_root`."""

    resolved_root = repo_root.resolve()
    directories = {
        directory
        for module in modules
        for directory in Path(module.resolved_file_path).parents
    }
    entries: list[tuple[str, bytes]] = []
    for directory in directories:
        for name in declaration_names:
            declaration = directory / name
            if not declaration.is_file():
                continue
            try:
                label = f"repo:{declaration.relative_to(resolved_root).as_posix()}"
            except ValueError:
                label = f"abs:{declaration.as_posix()}"
            entries.append(
                (label, hashlib.blake2s(declaration.read_bytes(), digest_size=16).digest())
            )
    digest = hashlib.blake2s(digest_size=16)
    for label, content_digest in sorted(entries):
        digest.update(f"{label}\0".encode())
        digest.update(content_digest)
    return digest.hexdigest()


@dataclass(frozen=True, kw_only=True)
class DiffCommitBaselineKey(
    CommitCodeIdentity,
    AnalysisTargetFields,
):
    """Scope-invariant merge-base snapshot identity shared across all report roots for one commit."""

    base_sources: str
    declarations: str
    source_policy: PythonSourcePathPolicy
    python_version: PythonVersion

    @classmethod
    def from_base_snapshot(
        cls,
        *,
        fork_point: str,
        repo_root: Path,
        base_scope: AnalysisPathScope,
        base_modules: ParsedModuleSet,
        declaration_names: tuple[str, ...],
        config: DetectorConfig,
        source_policy: PythonSourcePathPolicy,
        code: str,
    ) -> DiffCommitBaselineKey:
        roots = base_scope.analysis_roots
        return cls(
            fork_point=fork_point,
            analysis_roots=semantic_root_labels(roots),
            base_sources=relative_module_sources_digest(base_modules, roots),
            declarations=relative_declaration_files_digest(
                base_modules, repo_root, declaration_names
            ),
            config=config,
            source_policy=source_policy,
            python_version=PythonVersion.running(),
            code=code,
        )


@dataclass(frozen=True)
class _DiffFindingsBaselineKey(ReuseKey[tuple[RefactorFinding, ...]]):
    """Shared merge-base findings key with deterministic blake2s token and identity reuse."""

    @cached_property
    def cache_token(self) -> str:
        return hashlib.blake2s(repr(self).encode("utf-8"), digest_size=16).hexdigest()

    def reused(self, value: tuple[RefactorFinding, ...]) -> tuple[RefactorFinding, ...]:
        return value


@dataclass(frozen=True)
class DiffRootBaselineKey(_DiffFindingsBaselineKey):
    """Per-report-root merge-base baseline identity so adding/removing changed files reuses cached roots."""

    commit: DiffCommitBaselineKey
    report_root: str | None

    def latest_slot_identity(self) -> tuple[object, ...]:
        """Commit-agnostic identity shared across `origin/main` moves for the same report root."""
        return (
            self.commit.analysis_roots,
            self.commit.declarations,
            self.commit.config,
            self.commit.source_policy,
            self.commit.python_version,
            self.commit.code,
            self.report_root,
        )

    @cached_property
    def latest_slot_token(self) -> str:
        return hashlib.blake2s(
            repr(self.latest_slot_identity()).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    def ancestor_report_roots(self) -> tuple[str | None, ...]:
        """Return strictly broader covering report-root labels, nearest-first, ending with whole-commit `None`."""
        if self.report_root is None:
            return ()
        normalized = self.report_root.replace("\\", "/").strip("/")
        if not normalized or normalized == ".":
            return (None,)
        parts = [part for part in normalized.split("/") if part and part != "."]
        ancestors: list[str | None] = [
            "/".join(parts[:depth]) for depth in range(len(parts) - 1, 0, -1)
        ]
        ancestors.append(None)
        return tuple(ancestors)

    def covering_keys(self) -> tuple[DiffRootBaselineKey, ...]:
        """Return strictly broader baseline keys on the same commit whose findings cover this root."""
        return tuple(
            DiffRootBaselineKey(commit=self.commit, report_root=ancestor)
            for ancestor in self.ancestor_report_roots()
        )

    def resolve_from_covering_root(
        self,
        load_covering: Callable[[DiffRootBaselineKey], Sequence[RefactorFinding] | None],
    ) -> tuple[RefactorFinding, ...] | None:
        """Slice findings from the nearest cached covering ancestor or whole-commit baseline."""
        if self.report_root is None:
            return None
        for covering_key in self.covering_keys():
            covering_findings = load_covering(covering_key)
            if covering_findings is not None:
                return filter_normalized_findings_for_report_root(
                    covering_findings, self.report_root
                )
        return None

    def resolve_latest_prior_from_covering_root(
        self,
        load_covering_prior: Callable[
            [DiffRootBaselineKey],
            tuple[DiffRootBaselineKey, Sequence[RefactorFinding]] | None,
        ],
    ) -> tuple[DiffRootBaselineKey, tuple[RefactorFinding, ...]] | None:
        """Slice findings from the nearest covering ancestor or whole-commit prior baseline."""
        if self.report_root is None:
            return None
        for covering_key in self.covering_keys():
            covering_prior = load_covering_prior(covering_key)
            if covering_prior is not None:
                saved_covering_key, covering_findings = covering_prior
                return (
                    DiffRootBaselineKey(
                        commit=saved_covering_key.commit,
                        report_root=self.report_root,
                    ),
                    filter_normalized_findings_for_report_root(
                        covering_findings, self.report_root
                    ),
                )
        return None

    def resolve_from_whole_commit(
        self,
        load_whole_commit: Callable[[], Sequence[RefactorFinding] | None],
    ) -> tuple[RefactorFinding, ...] | None:
        if self.report_root is None:
            return None
        whole_commit_findings = load_whole_commit()
        if whole_commit_findings is None:
            return None
        return filter_normalized_findings_for_report_root(
            whole_commit_findings, self.report_root
        )


@dataclass(frozen=True)
class DiffDetectorBaselineKey(_DiffFindingsBaselineKey):
    """Per-detector merge-base baseline identity keyed on commit + detector + report root."""

    commit: DiffCommitBaselineKey
    detector_id: str
    report_root: str | None = None


def filter_normalized_findings_for_report_root(
    findings: Sequence[RefactorFinding],
    report_root: str,
) -> tuple[RefactorFinding, ...]:
    """Slice normalized repo-relative findings for a single report-root label."""

    normalized_root = report_root.replace("\\", "/").strip("/")
    if not normalized_root or normalized_root == ".":
        return tuple(findings)
    prefix = f"{normalized_root}/"
    matched: list[RefactorFinding] = []
    for finding in findings:
        for item in finding.evidence:
            candidate = item.file_path.replace("\\", "/").lstrip("./")
            if candidate == normalized_root or candidate.startswith(prefix):
                matched.append(finding)
                break
    return tuple(matched)



def _eligible_carry_forward_detectors(
    config: DetectorConfig,
    *,
    same_report_roots: bool,
) -> tuple[tuple[type[IssueDetector], tuple[type[CollectedFamily], ...]], ...]:
    selected = config.selected_detector_types(default_detector_types_for_analysis())
    eligible: list[tuple[type[IssueDetector], tuple[type[CollectedFamily], ...]]] = []
    for detector_type in selected:
        families = detector_type.carry_forward_projection_families(
            same_report_roots=same_report_roots
        )
        if families:
            eligible.append((detector_type, families))
    return tuple(eligible)


_FORMATTING_HASH_CACHE_LIMIT = 2048
_FORMATTING_HASH_BY_SIGNATURE: dict[str, str] = {}


def carry_forward_formatting_hash(source: str) -> str:
    """Hash lexical structure while tolerating top-level comment and blank-line shifts.

    Preserves exact column offsets, multi-line token spans, and relative line
    deltas inside indented blocks so function/class line-span heuristics remain
    exact while top-of-file or between-definition comments and blank lines hash
    identically.
    """

    digest = hashlib.blake2s(digest_size=16)
    ignored_types = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
    indent_depth = 0
    prev_end_line: int | None = None
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in ignored_types:
            continue
        if token.type == tokenize.INDENT:
            indent_depth += 1
            payload = f"{token.type}:{len(token.string)}:{token.string}".encode()
        elif token.type == tokenize.DEDENT:
            indent_depth = max(0, indent_depth - 1)
            payload = f"{token.type}:".encode()
        else:
            line_delta = (
                token.start[0] - prev_end_line
                if indent_depth > 0 and prev_end_line is not None
                else 0
            )
            line_span = token.end[0] - token.start[0]
            payload = (
                f"{token.type}:{line_delta}:{token.start[1]}:"
                f"{line_span}:{token.end[1]}:{len(token.string)}:"
                f"{token.string}"
            ).encode()
            prev_end_line = token.end[0]
        digest.update(len(payload).to_bytes(8, byteorder="big"))
        digest.update(payload)
    return digest.hexdigest()


def _non_comment_code_lines_might_match(source_a: str, source_b: str) -> bool:
    """Sound fast-reject before full tokenization for formatting-only equality.

    Every non-ignored token hashes its exact column span and text verbatim, so two
    sources without backslash line-continuations can only share a formatting hash if
    their non-empty lines stripped of `#` comments and trailing spaces are identical.
    """

    lines_a: list[str] = []
    for raw_line in source_a.splitlines():
        if raw_line.endswith("\\"):
            return True
        stripped = raw_line.split("#", 1)[0].rstrip()
        if stripped:
            lines_a.append(stripped)
    lines_b: list[str] = []
    for raw_line in source_b.splitlines():
        if raw_line.endswith("\\"):
            return True
        stripped = raw_line.split("#", 1)[0].rstrip()
        if stripped:
            lines_b.append(stripped)
    return lines_a == lines_b


def _carry_forward_formatting_hash_for_module(module: ParsedModule) -> str:
    cached = _FORMATTING_HASH_BY_SIGNATURE.get(module.source_signature)
    if cached is not None:
        return cached
    computed = carry_forward_formatting_hash(module.source)
    if len(_FORMATTING_HASH_BY_SIGNATURE) >= _FORMATTING_HASH_CACHE_LIMIT:
        _FORMATTING_HASH_BY_SIGNATURE.clear()
    _FORMATTING_HASH_BY_SIGNATURE[module.source_signature] = computed
    return computed


def _have_same_carry_forward_formatting(
    source_module: ParsedModule, target_module: ParsedModule
) -> bool:
    if not _non_comment_code_lines_might_match(
        source_module.source, target_module.source
    ):
        return False
    return _carry_forward_formatting_hash_for_module(
        source_module
    ) == _carry_forward_formatting_hash_for_module(target_module)


def _pair_check_priority(
    family: type[CollectedFamily],
    pair: tuple[ParsedModule | None, ParsedModule | None],
) -> tuple[int, int]:
    head_module, base_module = pair
    if head_module is None or base_module is None:
        present = head_module if head_module is not None else base_module
        if present is None:
            return (0, 0)
        in_mem = 0 if present.in_memory_family_batch(family) is not None else 1
        return (in_mem, len(present.source))
    both_in_mem = (
        0
        if head_module.in_memory_family_batch(family) is not None
        and base_module.in_memory_family_batch(family) is not None
        else 1
    )
    return (both_in_mem, len(head_module.source) + len(base_module.source))


@dataclass(frozen=True, slots=True)
class _FamilyDiffMatchResult:
    is_clean: bool
    is_exact: bool


_FAMILY_MATCH_EXACT = _FamilyDiffMatchResult(is_clean=True, is_exact=True)
_FAMILY_MATCH_MODULO_LINES = _FamilyDiffMatchResult(is_clean=True, is_exact=False)
_FAMILY_MATCH_DIFFER = _FamilyDiffMatchResult(is_clean=False, is_exact=False)


_ABSOLUTE_LINE_FIELD_NAMES = frozenset(
    {
        "line",
        "end_line",
        "lineno",
        "end_lineno",
        "col",
        "col_offset",
        "end_col_offset",
        "start_line_index",
        "end_line_index",
    }
)
_LINE_SPAN_FIELD_PAIRS = (
    ("line", "end_line"),
    ("lineno", "end_lineno"),
    ("start_line_index", "end_line_index"),
)


def _is_absolute_line_field(field_name: str) -> bool:
    return field_name in _ABSOLUTE_LINE_FIELD_NAMES or field_name.endswith(
        ("_line", "_lineno")
    )


@singledispatch
def _exact_int_or_none(value: object) -> int | None:
    return None


@_exact_int_or_none.register(int)
def _exact_int_from_int(value: int) -> int | None:
    return value


@_exact_int_or_none.register(bool)
def _exact_int_from_bool(value: bool) -> int | None:
    return None


def _line_span_entries(fmap: dict[str, object]) -> list[tuple[str, int]]:
    spans: list[tuple[str, int]] = []
    for start_name, end_name in _LINE_SPAN_FIELD_PAIRS:
        start_val = _exact_int_or_none(fmap.get(start_name))
        end_val = _exact_int_or_none(fmap.get(end_name))
        if start_val is not None and end_val is not None:
            spans.append((f"{start_name}_span", end_val - start_val))
    return spans


@singledispatch
def _normalize_top_level_definition_entry(entry: object) -> object:
    return _normalize_value_for_line_shift(entry)


@_normalize_top_level_definition_entry.register(tuple)
def _normalize_top_level_definition_tuple(entry: tuple[object, ...]) -> object:
    if len(entry) == 2 and _exact_int_or_none(entry[1]) is not None:
        return entry[0]
    return _normalize_value_for_line_shift(entry)


@singledispatch
def _normalize_top_level_definitions(entries: object) -> object:
    return _normalize_value_for_line_shift(entries)


@_normalize_top_level_definitions.register(tuple)
def _normalize_top_level_definitions_tuple(
    entries: tuple[object, ...],
) -> tuple[object, ...]:
    return tuple(_normalize_top_level_definition_entry(entry) for entry in entries)


def _normalize_record_fields(
    record_type: type[object],
    field_names: tuple[str, ...],
    fmap: dict[str, object],
) -> tuple[object, ...]:
    out: list[object] = [record_type, *_line_span_entries(fmap)]
    for name in field_names:
        val = fmap[name]
        if _is_absolute_line_field(name) and (
            val is None or _exact_int_or_none(val) is not None
        ):
            continue
        if name == "top_level_definitions":
            out.append((name, _normalize_top_level_definitions(val)))
            continue
        out.append((name, _normalize_value_for_line_shift(val)))
    return tuple(out)


@singledispatch
def _normalize_value_for_line_shift(obj: object) -> object:
    """Strip absolute source line/col positions while preserving entity spans."""
    if dataclasses.is_dataclass(obj):
        flds = tuple(f.name for f in dataclasses.fields(obj))
        fmap = {name: getattr(obj, name) for name in flds}
        return _normalize_record_fields(type(obj), flds, fmap)
    return obj


@_normalize_value_for_line_shift.register(type)
def _normalize_type_for_line_shift(obj: type) -> type:
    return obj


@_normalize_value_for_line_shift.register(tuple)
def _normalize_tuple_for_line_shift(obj: tuple[object, ...]) -> tuple[object, ...]:
    try:
        nt_fields: tuple[str, ...] = obj._fields  # type: ignore[attr-defined]
    except AttributeError:
        return tuple(_normalize_value_for_line_shift(item) for item in obj)
    return _normalize_record_fields(type(obj), nt_fields, dict(zip(nt_fields, obj)))


@_normalize_value_for_line_shift.register(list)
def _normalize_list_for_line_shift(obj: list[object]) -> tuple[object, ...]:
    return tuple(_normalize_value_for_line_shift(item) for item in obj)


@_normalize_value_for_line_shift.register(frozenset)
def _normalize_frozenset_for_line_shift(
    obj: frozenset[object],
) -> frozenset[object]:
    return frozenset(_normalize_value_for_line_shift(item) for item in obj)


@_normalize_value_for_line_shift.register(dict)
def _normalize_dict_for_line_shift(
    obj: dict[object, object],
) -> tuple[tuple[object, object], ...]:
    return tuple(
        (key, _normalize_value_for_line_shift(val)) for key, val in obj.items()
    )


def _family_items_match_status_across_diff(
    family: type[CollectedFamily],
    differing_pairs: Sequence[tuple[ParsedModule | None, ParsedModule | None]],
    *,
    skip_disk_cache_read: bool = False,
) -> _FamilyDiffMatchResult:
    ordered_pairs = (
        differing_pairs
        if len(differing_pairs) <= 1
        else sorted(
            differing_pairs,
            key=lambda pair: _pair_check_priority(family, pair),
        )
    )
    status = _FAMILY_MATCH_EXACT
    for head_module, base_module in ordered_pairs:
        if head_module is not None and base_module is not None:
            head_batch = head_module.family_batch(
                family, skip_disk_cache_read=skip_disk_cache_read
            )
            base_batch = base_module.family_batch(
                family, skip_disk_cache_read=skip_disk_cache_read
            )
            if head_batch.matches_batch(base_batch):
                continue
            if _normalize_value_for_line_shift(
                head_batch.items
            ) == _normalize_value_for_line_shift(base_batch.items):
                status = _FAMILY_MATCH_MODULO_LINES
                continue
            return _FAMILY_MATCH_DIFFER
        head_items = (
            ()
            if head_module is None
            else head_module.family_batch(
                family, skip_disk_cache_read=skip_disk_cache_read
            ).items
        )
        base_items = (
            ()
            if base_module is None
            else base_module.family_batch(
                family, skip_disk_cache_read=skip_disk_cache_read
            ).items
        )
        if head_items != base_items:
            return _FAMILY_MATCH_DIFFER
    return status


def _family_items_match_across_diff(
    family: type[CollectedFamily],
    differing_pairs: Sequence[tuple[ParsedModule | None, ParsedModule | None]],
    *,
    skip_disk_cache_read: bool = False,
) -> bool:
    return (
        _family_items_match_status_across_diff(
            family, differing_pairs, skip_disk_cache_read=skip_disk_cache_read
        )
        .is_exact
    )


def carry_forward_pure_compact_detector_findings(
    *,
    source_modules: ParsedModuleSet,
    target_modules: ParsedModuleSet,
    source_findings_raw: Sequence[RefactorFinding],
    source_scope: AnalysisPathScope,
    target_scope: AnalysisPathScope,
    config: DetectorConfig,
    source_findings_repo_root: Path | None = None,
    exclude_detector_ids: frozenset[str] = frozenset(),
) -> Mapping[str, tuple[RefactorFinding, ...]]:
    """Carry forward exact findings for pure compact detectors whose input families did not change.

    Works in both directions (`head -> base` when base is cold, and `base -> head` when
    base is already cached in `DiffBaselineStore`). When `source_findings_repo_root` is
    provided, repo-relative stored finding paths are rebased back to `source_findings_repo_root`
    so `target_scope` filtering and downstream path normalization match raw analysis output.
    """

    if source_scope.analysis_roots != target_scope.analysis_roots:
        return {}
    same_report_roots = source_scope.report_roots == target_scope.report_roots
    if not same_report_roots and not all(
        source_scope.includes_report_path(root) for root in target_scope.resolved_report_roots
    ):
        return {}
    eligible = _eligible_carry_forward_detectors(
        config, same_report_roots=same_report_roots
    )
    if exclude_detector_ids:
        eligible = tuple(
            (detector_type, detector_families)
            for detector_type, detector_families in eligible
            if (detector_id := detector_type.effective_detector_id()) is not None
            and detector_id not in exclude_detector_ids
        )
    if not eligible:
        return {}
    source_by_path = {module.resolved_file_path: module for module in source_modules}
    target_by_path = {module.resolved_file_path: module for module in target_modules}
    semantic_differing_list: list[tuple[ParsedModule | None, ParsedModule | None]] = []
    formatting_only_list: list[tuple[ParsedModule, ParsedModule]] = []
    for path in source_by_path.keys() | target_by_path.keys():
        source_module = source_by_path.get(path)
        target_module = target_by_path.get(path)
        if source_module is target_module:
            continue
        if source_module is None or target_module is None:
            semantic_differing_list.append((source_module, target_module))
            continue
        if source_module.has_same_source_identity(target_module):
            continue
        if (
            source_module.has_same_known_semantic_hash(target_module)
            or _have_same_carry_forward_formatting(source_module, target_module)
        ):
            formatting_only_list.append((source_module, target_module))
            continue
        semantic_differing_list.append((source_module, target_module))
    semantic_differing_pairs = tuple(semantic_differing_list)
    formatting_only_pairs = tuple(formatting_only_list)
    if len(semantic_differing_pairs) + len(formatting_only_pairs) > 64:
        return {}
    families = tuple(
        dict.fromkeys(
            family
            for _, detector_families in eligible
            for family in detector_families
        )
    )
    target_semantic_pairs = tuple(
        pair
        for pair in semantic_differing_pairs
        if any(
            module is not None
            and target_scope.includes_report_file_path(module.resolved_file_path)
            for module in pair
        )
    )
    report_local_families = frozenset(
        family for family in families if family.focused_report_local_only
    )
    if not semantic_differing_pairs:
        semantic_clean_families: set[type[CollectedFamily]] = set(families)
        semantic_exact_families: set[type[CollectedFamily]] = set(families)
        surviving_eligible = eligible
    else:
        semantic_clean_families = set()
        semantic_exact_families = set()
        if report_local_families:
            if not target_semantic_pairs:
                semantic_clean_families.update(report_local_families)
                semantic_exact_families.update(report_local_families)
            else:
                target_diff_modules = tuple(
                    module
                    for pair in target_semantic_pairs
                    for module in pair
                    if module is not None
                )
                if target_diff_modules:
                    CollectedFamilyCacheContext.preload_families_batches(
                        target_diff_modules, tuple(report_local_families)
                    )
                for family in report_local_families:
                    match_status = _family_items_match_status_across_diff(
                        family,
                        target_semantic_pairs,
                        skip_disk_cache_read=bool(target_diff_modules),
                    )
                    if match_status.is_clean:
                        semantic_clean_families.add(family)
                        if match_status .is_exact:
                            semantic_exact_families.add(family)
        surviving_eligible = tuple(
            (detector_type, detector_families)
            for detector_type, detector_families in eligible
            if all(
                family in semantic_clean_families
                for family in detector_families
                if family in report_local_families
            )
        )
        diff_modules = tuple(
            module
            for pair in semantic_differing_pairs
            for module in pair
            if module is not None
        )
        # Gate on high-fan-out repo-wide families first (descending fan-out),
        # pruning eliminated detectors immediately on every mismatch so dead
        # exclusive families are never preloaded or collected.
        checked_repo_wide: set[type[CollectedFamily]] = set()
        repo_wide_fanout: Counter[type[CollectedFamily]] = Counter(
            family
            for _, detector_families in surviving_eligible
            for family in detector_families
            if family not in report_local_families
        )
        if repo_wide_fanout and diff_modules:
            gate_family, gate_count = repo_wide_fanout.most_common(1)[0]
            if gate_count >= 8:
                CollectedFamilyCacheContext.preload_families_batches(
                    diff_modules, (gate_family,)
                )
                checked_repo_wide.add(gate_family)
                match_status = _family_items_match_status_across_diff(
                    gate_family,
                    semantic_differing_pairs,
                    skip_disk_cache_read=True,
                )
                if match_status.is_clean:
                    semantic_clean_families.add(gate_family)
                    if match_status .is_exact:
                        semantic_exact_families.add(gate_family)
                else:
                    surviving_eligible = tuple(
                        (detector_type, detector_families)
                        for detector_type, detector_families in surviving_eligible
                        if gate_family not in detector_families
                    )
        shared_fanout: Counter[type[CollectedFamily]] = Counter(
            family
            for _, detector_families in surviving_eligible
            for family in detector_families
            if family not in report_local_families
            and family not in checked_repo_wide
        )
        shared_repo_wide = tuple(
            family
            for family, count in shared_fanout.most_common()
            if count >= 2
        )
        if shared_repo_wide:
            if diff_modules:
                CollectedFamilyCacheContext.preload_families_batches(
                    diff_modules, shared_repo_wide
                )
            for family in shared_repo_wide:
                if not any(
                    family in detector_families
                    for _, detector_families in surviving_eligible
                ):
                    continue
                checked_repo_wide.add(family)
                match_status = _family_items_match_status_across_diff(
                    family,
                    semantic_differing_pairs,
                    skip_disk_cache_read=bool(diff_modules),
                )
                if match_status.is_clean:
                    semantic_clean_families.add(family)
                    if match_status .is_exact:
                        semantic_exact_families.add(family)
                else:
                    surviving_eligible = tuple(
                        (detector_type, detector_families)
                        for detector_type, detector_families in surviving_eligible
                        if family not in detector_families
                    )
        remaining_repo_wide = tuple(
            dict.fromkeys(
                family
                for _, detector_families in surviving_eligible
                for family in detector_families
                if family not in report_local_families
                and family not in checked_repo_wide
            )
        )
        if remaining_repo_wide:
            if diff_modules:
                CollectedFamilyCacheContext.preload_families_batches(
                    diff_modules, remaining_repo_wide
                )
            for family in remaining_repo_wide:
                if not any(
                    family in detector_families
                    for _, detector_families in surviving_eligible
                ):
                    continue
                match_status = _family_items_match_status_across_diff(
                    family,
                    semantic_differing_pairs,
                    skip_disk_cache_read=bool(diff_modules),
                )
                if match_status.is_clean:
                    semantic_clean_families.add(family)
                    if match_status .is_exact:
                        semantic_exact_families.add(family)
                else:
                    surviving_eligible = tuple(
                        (detector_type, detector_families)
                        for detector_type, detector_families in surviving_eligible
                        if family not in detector_families
                    )
    semantic_unchanged_by_id: dict[str, tuple[type[CollectedFamily], ...]] = {
        detector_id: detector_families
        for detector_type, detector_families in surviving_eligible
        if (detector_id := detector_type.effective_detector_id()) is not None
        and all(family in semantic_clean_families for family in detector_families)
    }
    if not semantic_unchanged_by_id:
        return {}
    resolved_root = (
        source_findings_repo_root.resolve()
        if source_findings_repo_root is not None
        else None
    )

    def _rebase(path_text: str) -> str:
        assert resolved_root is not None
        if os.path.isabs(path_text):
            return path_text
        return str((resolved_root / path_text).resolve())

    grouped: dict[str, list[RefactorFinding]] = defaultdict(list)
    formatting_only_paths = frozenset(
        str(pair[0].resolved_file_path) for pair in formatting_only_pairs
    )
    semantic_differing_paths = frozenset(
        str(module.resolved_file_path)
        for pair in semantic_differing_pairs
        for module in pair
        if module is not None
    )
    detectors_touching_formatting_only: set[str] = set()
    detectors_touching_semantic_diff: set[str] = set()
    for finding in source_findings_raw:
        if finding.detector_id not in semantic_unchanged_by_id:
            continue
        rebased = (
            finding.with_normalized_paths(_rebase)
            if resolved_root is not None
            else finding
        )
        if semantic_differing_paths and any(
            str(Path(item.file_path).resolve()) in semantic_differing_paths
            for item in rebased.evidence
        ):
            detectors_touching_semantic_diff.add(rebased.detector_id)
        if not same_report_roots and not any(
            target_scope.includes_report_file_path(item.file_path)
            for item in rebased.evidence
        ):
            continue
        if formatting_only_paths and any(
            str(Path(item.file_path).resolve()) in formatting_only_paths
            for item in rebased.evidence
        ):
            detectors_touching_formatting_only.add(rebased.detector_id)
        grouped[rebased.detector_id].append(rebased)

    unchanged_ids = set(semantic_unchanged_by_id)
    for detector_id in detectors_touching_semantic_diff:
        if not all(
            family in semantic_exact_families
            for family in semantic_unchanged_by_id[detector_id]
        ):
            unchanged_ids.discard(detector_id)
    if detectors_touching_formatting_only:
        formatting_pairs_wide: tuple[tuple[ParsedModule | None, ParsedModule | None], ...] = (
            formatting_only_pairs
        )
        target_formatting_pairs = tuple(
            pair
            for pair in formatting_pairs_wide
            if any(
                module is not None
                and target_scope.includes_report_file_path(module.resolved_file_path)
                for module in pair
            )
        )
        families_to_verify = tuple(
            dict.fromkeys(
                family
                for detector_id in detectors_touching_formatting_only
                for family in semantic_unchanged_by_id[detector_id]
            )
        )
        if families_to_verify:
            fmt_modules = tuple(
                module for pair in formatting_only_pairs for module in pair
            )
            CollectedFamilyCacheContext.preload_families_batches(
                fmt_modules, families_to_verify
            )
        formatting_clean_families = frozenset(
            family
            for family in families_to_verify
            if _family_items_match_across_diff(
                family,
                target_formatting_pairs
                if family.focused_report_local_only
                else formatting_pairs_wide,
            )
        )
        for detector_id in detectors_touching_formatting_only:
            if not all(
                family in formatting_clean_families
                for family in semantic_unchanged_by_id[detector_id]
            ):
                unchanged_ids.discard(detector_id)

    return {
        detector_id: tuple(grouped.get(detector_id, ()))
        for detector_id in unchanged_ids
    }
