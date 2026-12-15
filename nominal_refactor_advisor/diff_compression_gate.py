"""Anti-gaming MDL / code-size compression gates and leverage ranking for NRA."""

from __future__ import annotations

import ast
import subprocess
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId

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


def _relative_posix(file_path: Path, repo_root: Path) -> str:
    resolved_root = repo_root.resolve()
    resolved_path = file_path.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return file_path.as_posix()


@dataclass(frozen=True)
class CodeSizeDelta:
    """Shared net class-count, logical-LOC, and AST-node delta across changed modules."""

    class_delta: int = 0
    loc_delta: int = 0
    ast_node_delta: int = 0


@dataclass(frozen=True)
class ChangedCodeSizeDelta(CodeSizeDelta):
    """Exact net code-size and class-count delta across changed Python files."""

    added_classes: tuple[tuple[str, str, int], ...] = ()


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
        rel = _relative_posix(mod.path, repo_root)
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
class UncompressedHierarchySplitRecord:
    """Evidence for a negative-MDL additive class split that inflated LOC/AST."""

    rel_path: str
    line: int
    symbol: str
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


def detect_uncompressed_hierarchy_split(
    size_delta: ChangedCodeSizeDelta,
    gone_findings: Sequence[RefactorFinding],
    *,
    head_findings: Sequence[RefactorFinding] = (),
    changed_files: Sequence[str] = (),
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

    rel_path, first_cls, first_line = size_delta.added_classes[0]
    added_names = tuple(dict.fromkeys(cls_name for _rel, cls_name, _ln in size_delta.added_classes))
    cleared_ids = tuple(dict.fromkeys(finding.detector_id for finding in low_mdl_cleared))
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
class RepoProdLocDelta:
    """Production Python line delta for one repository root."""

    repo_name: str
    added_lines: int
    deleted_lines: int

    @property
    def net_loc(self) -> int:
        return self.added_lines - self.deleted_lines


@dataclass(frozen=True)
class CrossRepoProdNetLoc:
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
) -> CrossRepoProdNetLoc | None:
    """Compute combined production Python net LOC across primary repo and `--with` sibling repos."""

    if not context_roots:
        return None
    sibling_deltas = tuple(_git_repo_prod_loc_delta(root) for root in context_roots)
    return CrossRepoProdNetLoc(
        primary_loc_delta=primary_loc_delta,
        sibling_deltas=sibling_deltas,
    )


@dataclass(frozen=True, slots=True)
class CompressionGateVerdict:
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
        except (OSError, tomllib.TOMLDecodeError, AttributeError, KeyError, TypeError, ValueError):
            return RepoCompressionDefaults()
        return RepoCompressionDefaults(
            require_compression=require_compression,
            min_net_reduction=min_net_reduction,
            min_gone=min_gone,
            drain_plan=drain_plan,
            fail_on_new=fail_on_new,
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
    return replace(
        defaults,
        require_compression=effective_require,
        min_net_reduction=effective_min_net,
        min_gone=effective_min_gone,
        drain_plan=drain_plan or defaults.drain_plan,
        fail_on_new=fail_on_new or defaults.fail_on_new,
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
class YieldGateVerdict(DataclassJsonReport):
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
