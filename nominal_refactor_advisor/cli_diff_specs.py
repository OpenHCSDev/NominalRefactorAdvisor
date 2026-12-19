"""Single declaration of scan-scope / `--diff-base` CLI flags and thin heavy-server submission.

`cli.py` splices `DIFF_BASE_CLI_SPECS` into its full option table so the flags exist in one
place, while `nra_cli.py` can submit ordinary `--diff-base` runs directly through
`HeavyRunClient` without importing `cli.py`'s detector, codemod, or frontier modules on the
client side.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TypeAlias

from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, SubmittedAnalysisPathScope
from nominal_refactor_advisor.cache_paths import default_parse_cache_dir
from nominal_refactor_advisor.heavy_run_client import HeavyRun, HeavyRunClient
from nominal_refactor_advisor.heavy_run_messages import (
    DiffAnalysisRequest,
    ExecutionOptions,
    ParsedAnalysisInvocation,
    ThinCliExecutionOptions,
)
from nominal_refactor_advisor.json_reports import JsonValue
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.submission_inputs import DiffInvocation, SubmittedDiffInputs


_VALUELESS_ARGUMENT_ACTIONS = frozenset(
    {
        "store_true",
        "store_false",
        "store_const",
        "append_const",
        "count",
        "help",
        "version",
    }
)
CliArgumentDefault: TypeAlias = JsonValue | Path
CliArgumentValueType: TypeAlias = (
    type[str] | type[int] | type[float] | type[Path] | Callable[[str], str]
)


@dataclass(frozen=True)
class CliArgumentSpec:
    flags: tuple[str, ...]
    help: str
    action: str | None = None
    default: CliArgumentDefault | None = None
    default_supplied: bool = False
    dest: str | None = None
    nargs: str | int | None = None
    value_type: CliArgumentValueType | None = None

    def add_to_parser(self, parser: argparse.ArgumentParser) -> None:
        kwargs: dict[str, object] = {"help": self.help}
        if self.action is not None:
            kwargs["action"] = self.action
        if self.default is not None or self.default_supplied:
            kwargs["default"] = self.default
        if self.dest is not None:
            kwargs["dest"] = self.dest
        if self.action not in _VALUELESS_ARGUMENT_ACTIONS:
            if self.nargs is not None:
                kwargs["nargs"] = self.nargs
            if self.value_type is not None:
                kwargs["type"] = self.value_type
        parser.add_argument(*self.flags, **kwargs)  # type: ignore[arg-type]


DIFF_BASE_CLI_SPECS: tuple[CliArgumentSpec, ...] = (
    CliArgumentSpec(
        flags=("paths",),
        nargs="*",
        default=[],
        help=(
            "File or directory paths to analyze "
            "(defaults to current working directory, or nominal_refactor_advisor "
            "inside the NRA repository)."
        ),
    ),
    CliArgumentSpec(
        flags=("--json",),
        action="store_true",
        help="Emit JSON instead of Markdown.",
    ),
    CliArgumentSpec(
        flags=("--json-payload",),
        default="agent",
        value_type=str,
        help=(
            "JSON payload profile: agent, full, summary, or loop. The agent "
            "profile is the default and skips source index and observation "
            "graph payloads; loop emits compact findings for fast edit cycles."
        ),
    ),
    CliArgumentSpec(
        flags=("--raw-findings",),
        action="store_true",
        help=(
            "Show full raw finding details even when semantic refactor gate "
            "is active. Raw findings are supporting evidence, not the default "
            "evidence surface."
        ),
    ),
    CliArgumentSpec(
        flags=("--parse-workers",),
        value_type=int,
        default=0,
        help=(
            "Number of concurrent parser workers for Python source loading. "
            "Use 0 to choose automatically."
        ),
    ),
    CliArgumentSpec(
        flags=("--analysis-workers",),
        value_type=int,
        default=0,
        help=(
            "Number of detector-analysis worker processes. Use 0 to choose "
            "automatically for package scans, or 1 for sequential analysis."
        ),
    ),
    CliArgumentSpec(
        flags=("--include-tests",),
        action="store_true",
        default=False,
        help=(
            "Include test files and test directories in source discovery. "
            "By default repo scans analyze production source only."
        ),
    ),
    CliArgumentSpec(
        flags=("--cache-dir",),
        value_type=Path,
        help=(
            "AST parse cache directory. Defaults to an NRA cache-home entry "
            "keyed by the analysis root."
        ),
    ),
    CliArgumentSpec(
        flags=("--context-root", "--with"),
        action="append",
        dest="context_roots",
        value_type=Path,
        default=[],
        help=(
            "Parse and analyze this sibling/consumer repository for cross-repo "
            "context, combined prod net-LOC accounting, and cross-repo consumer "
            "counting (including generalization_tax) while limiting reported "
            "findings and synthesized edits to the positional paths."
        ),
    ),
    CliArgumentSpec(
        flags=("--no-cache",),
        action="store_false",
        dest="use_parse_cache",
        default=True,
        help="Disable the AST parse cache for this run.",
    ),
    CliArgumentSpec(
        flags=("--diff-base",),
        dest="diff_base",
        value_type=str,
        default=None,
        help=(
            "Compare findings on changed Python files against this git ref "
            "(e.g. origin/main or HEAD~1), rank Compression (-LOC) vs. Hygiene "
            "(~0 LOC) frontier targets, enforce generalization_tax on "
            "single-consumer abstractions inflating net LOC, and report NEW, "
            "GONE, and UNCHANGED."
        ),
    ),
    CliArgumentSpec(
        flags=("--fail-on-new",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, exit 1 when any NEW finding, omitted changed file, "
            "partial-class survivor, or blocking ## SIBLING COVERAGE partial sweep is "
            "introduced relative to the base ref."
        ),
    ),
    CliArgumentSpec(
        flags=("--fail-on-partial-sweep",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, exit 1 on ANY ## SIBLING COVERAGE partial-sweep callout "
            "(including 1-sibling advisory slices). Can be enabled repo-wide via "
            "[tool.nominal-refactor-advisor] fail-on-partial-sweep = true."
        ),
    ),
    CliArgumentSpec(
        flags=("--allow-partial-sweep",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base --fail-on-new (or --fail-on-partial-sweep), bypass "
            "## SIBLING COVERAGE and pre-existing ## PARTIAL CLASS FIX partial-sweep "
            "gating when a single-slice change is justified."
        ),
    ),
    CliArgumentSpec(
        flags=("--prove-recipes",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, eagerly synthesize and verify codemod recipes for "
            "actionable findings (automatically enabled by --require-compression "
            "and --min-net-reduction)."
        ),
    ),
    CliArgumentSpec(
        flags=("--require-compression",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, exit 1 unless the diff achieves structural compression "
            "(GONE > 0, class_delta < 0, or positive certified MDL savings) plus net code-size reduction. "
            "Can be enabled repo-wide via [tool.nominal-refactor-advisor] require-compression = true."
        ),
    ),
    CliArgumentSpec(
        flags=("--allow-zero-compression",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, bypass [tool.nominal-refactor-advisor] require-compression / "
            "min-net-reduction defaults for pure feature or bugfix PRs."
        ),
    ),
    CliArgumentSpec(
        flags=("--min-net-reduction",),
        value_type=int,
        default=None,
        help=(
            "With --diff-base, exit 1 unless at least this many net logical LOC "
            "are removed across changed Python files."
        ),
    ),
    CliArgumentSpec(
        flags=("--min-gone",),
        value_type=int,
        default=None,
        help=(
            "With --diff-base, exit 1 unless at least N GONE findings are "
            "eliminated. Can be set repo-wide via "
            "[tool.nominal-refactor-advisor] min-gone = N."
        ),
    ),
    CliArgumentSpec(
        flags=("--drain-plan",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, exit 1 while auto-fixable codemod plan "
            "operations remain unapplied in the analyzed scope. Can be "
            "enabled repo-wide via [tool.nominal-refactor-advisor] drain-plan = true."
        ),
    ),
    CliArgumentSpec(
        flags=("--class-complete",),
        action="store_true",
        default=False,
        help=(
            "With --diff-base, rescan the whole package for every pattern class "
            "that had >= 1 GONE finding in the diff and fail if any unallowed "
            "survivor remains."
        ),
    ),
    CliArgumentSpec(
        flags=("--class",),
        action="append",
        dest="target_classes",
        value_type=str,
        default=[],
        help=(
            "Comma-separated pattern IDs or detector IDs (e.g. P37,P24,P14 or "
            "family_flattened) to audit for zero remaining instances across the "
            "scanned root (with --expect-zero or --diff-base)."
        ),
    ),
    CliArgumentSpec(
        flags=("--expect-zero",),
        action="store_true",
        default=False,
        help=(
            "With --class (or --diff-base --class), exit 1 if any unallowed "
            "finding of the requested pattern class(es) remains in the scanned root."
        ),
    ),
    CliArgumentSpec(
        flags=("--include-plans",),
        action="store_true",
        dest="include_plans",
        default=True,
        default_supplied=True,
        help="Emit subsystem structural hypotheses (always enabled by default).",
    ),
    CliArgumentSpec(
        flags=("--include-execution-plan",),
        action="store_true",
        help=(
            "Also emit graph-grounded classes derived from shared structural "
            "evidence."
        ),
    ),
    CliArgumentSpec(
        flags=("--plans-only",),
        action="store_true",
        help="Emit only subsystem-level structural hypotheses.",
    ),
    CliArgumentSpec(
        flags=("--include-economics",),
        action="store_true",
        dest="include_economics",
        default=True,
        default_supplied=True,
        help="Emit portfolio-level payoff economics (default: on; disable with --no-economics).",
    ),
    CliArgumentSpec(
        flags=("--no-economics",),
        action="store_false",
        dest="include_economics",
        default=True,
        default_supplied=True,
        help="Skip portfolio-level payoff economics.",
    ),
)


class DiffRequestInvocation(ParsedAnalysisInvocation):
    """Shared `--diff-base` invocation and request construction for both thin and full CLIs."""

    @cached_property
    def requested_paths(self) -> tuple[Path, ...]:
        return (
            tuple(ExecutionWorkingDirectory.resolve(path) for path in self.args.paths)
            if self.args.paths
            else (ExecutionWorkingDirectory.current(),)
        )

    @property
    def configured_parse_cache_dir(self) -> Path | None:
        if not self.args.use_parse_cache:
            return None
        return (
            self.args.cache_dir
            if self.args.cache_dir is not None
            else default_parse_cache_dir()
        )

    @cached_property
    def source_policy(self) -> PythonSourcePathPolicy:
        return PythonSourcePathPolicy.for_roots(
            (*self.requested_paths, *self.args.context_roots),
            include_tests=self.args.include_tests,
        )

    @cached_property
    def path_scope(self) -> AnalysisPathScope:
        return AnalysisPathScope.from_requested_roots(
            self.requested_paths,
            tuple(ExecutionWorkingDirectory.resolve(path) for path in self.args.context_roots),
            auto_context=True,
        )

    @property
    def execution_options(self) -> ExecutionOptions:
        return ThinCliExecutionOptions()

    @property
    def diff_invocation(self) -> DiffInvocation:
        cache_dir = self.configured_parse_cache_dir
        return DiffInvocation(
            requested_paths=tuple(str(path) for path in self.requested_paths),
            working_directory=str(ExecutionWorkingDirectory.current()),
            context_roots=tuple(str(path) for path in self.args.context_roots),
            auto_context_root=True,
            class_complete=self.args.class_complete,
            target_class_tokens=tuple(self.args.target_classes or ()),
            use_parse_cache=self.args.use_parse_cache,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            analysis_workers=self.args.analysis_workers,
        )

    def create_request(self) -> DiffAnalysisRequest:
        diff_inputs = SubmittedDiffInputs.capture(
            self.diff_invocation,
            self.args.diff_base,
            self.source_policy,
        )
        return DiffAnalysisRequest(
            argv=self.argv,
            scope=SubmittedAnalysisPathScope.capture(self.path_scope),
            reader_roots=tuple(dict.fromkeys((*self.reader_roots, *diff_inputs.reader_roots))),
            execution_options=self.execution_options,
            diff_inputs=diff_inputs,
        )


def _build_thin_diff_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    for spec in DIFF_BASE_CLI_SPECS:
        spec.add_to_parser(parser)
    return parser


def try_submit_thin_diff_base(
    argv: tuple[str, ...],
    *,
    fallback: Callable[[], int],
) -> int | None:
    """Submit a standard `--diff-base` CLI invocation via `HeavyRunClient` without importing `cli.py`.

    Returns `None` when any unrecognized option, missing path, or in-process heavy-run lock
    requires delegating to the full CLI module.
    """
    if HeavyRun.holding():
        return None
    parser = _build_thin_diff_parser()
    try:
        args, unknown = parser.parse_known_args(argv)
    except (argparse.ArgumentError, SystemExit):
        return None
    if unknown or args.diff_base is None:
        return None
    if args.json_payload not in {"agent", "full", "summary", "loop"}:
        return None
    invocation = DiffRequestInvocation(args=args, argv=argv)
    if any(not path.exists() for path in invocation.requested_paths):
        return None
    return HeavyRunClient.outcome(invocation.heavy_request).result(fallback)
