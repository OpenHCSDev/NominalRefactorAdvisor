"""Native Python codemod execution surface and direct `nra codemod <verb>` CLI.

Provides typed Python helpers (`run_codemod`, `extract_symbol_closure`,
`relocate_module`, `dissolve_module`) and direct CLI subcommands so callers
compose, preflight, and apply multi-stage codemods in native Python without
serializing intermediate JSON plan files.
"""

from __future__ import annotations

import argparse
import ast
import unicodedata
import difflib
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator, Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import singledispatch, cached_property
import gc
import signal
import json
import shlex
from pathlib import Path
import sys
import tempfile
from time import monotonic
from abc import ABC, abstractmethod
from typing import Annotated, Any, ClassVar, cast, TypeVar

from nominal_refactor_advisor.source_operand_provenance import SnapshotSourceOperand, source_operand_origins

from nominal_refactor_advisor.agent_tasks import CHANGE, render_sections
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, InvocationScope
from nominal_refactor_advisor.move_string_audit import (
    StringRewriteOutcome,
    format_string_audit_lines,
    format_string_rewrite_lines,
    infer_module_name_for_path,
    moved_module_names_for_result,
    rewrite_and_audit_moved_module_strings,
)
from nominal_refactor_advisor.codemod_arguments import AdoptMixinArguments, BindLeadingArgArguments, CodemodArguments, ComposeBasesArguments, DEFAULT_CLOSURE_MAX_SYMBOLS, ExtractArguments, ExtractMixinArguments, HoistBaseArguments, MoveArguments, MovePackageArguments, RenameMemberArguments, RenameParamArguments, ReplacePatternArguments, add_shared_codemod_flags
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import AllRows, FirstRows, ResultLimit
from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    PythonModuleInputs,
    PythonSourcePathPolicy,
    parse_python_module_roots,
    release_process_heap_pages,
)
from nominal_refactor_advisor.heavy_run_messages import NativeExecutionOptions, ParsedAnalysisInvocation
from nominal_refactor_advisor.heavy_run_reservations import AdmissionLane, CodemodFastLane
from nominal_refactor_advisor.heavy_run_client import heavy_run
from nominal_refactor_advisor.codemod_module_declarations import (
    ModuleSymbolTable,
)
from nominal_refactor_advisor.refactors.hidden_imports import (
    NormalizeRelativeImportsOperation,
    PromoteLocalImportsOperation,
)
from nominal_refactor_advisor.codemod_operations import (
    RefactorRecipeOperation,
)
from nominal_refactor_advisor.codemod_scope_validation import (
    CodemodLexicalScopeError,
)
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import (
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodPlanPreflightError,
)
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.operation_receipts import ReceiptJournal, RetainedPreviewPatch
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanRoot,
    CodemodPlanDocument,
    CodemodPlanDocumentPreflight,
    CodemodPlanSequence,
    CodemodPlanSequenceSimulation,
    CodemodPlanSequenceStageReport,
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.refactors.adopt_mixin import AdoptMixinOperation
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.class_overlap import (
    ConstructionKeywording,
    KeywordizeConstructionOperation,
    OverlapClass,
)
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation
from nominal_refactor_advisor.refactors.compose_bases import ComposeBasesOperation
from nominal_refactor_advisor.refactors.rebase_class import (
    RebaseClassOperation,
    ReorderShadowedBasesOperation,
)
from nominal_refactor_advisor.refactors.bind_leading_arg import BindLeadingArgOperation
from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation
from nominal_refactor_advisor.refactors.collapse_namespace_class import (
    CollapseNamespaceClassOperation,
)
from nominal_refactor_advisor.refactors.converter_chain import (
    CollapseConverterChainOperation,
)
from nominal_refactor_advisor.refactors.collapse_protocol import CollapseProtocolOperation
from nominal_refactor_advisor.refactors.collapse_shadow_enum import (
    CollapseShadowEnumStrategyOperation,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    PushInferredTypeTestDispatchOperation,
)
from nominal_refactor_advisor.refactors.enum_switch_push import (
    PushEnumSwitchToOwnerOperation,
)
from nominal_refactor_advisor.refactors.hollow_enum_collapse import (
    CollapseHollowHierarchyToEnumOperation,
)
from nominal_refactor_advisor.refactors.classitis_codemods import (
    CollapseStatefulLeavesToEnumOperation,
)
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    CollapseSingleCallerWrapperOperation,
    CollapseWrapperTowerOperation,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    CollapseHollowSubclassesOperation,
    MergeParallelClassesOperation,
    ParallelBoundaryReplacement,
)
from nominal_refactor_advisor.refactors.function_operations import InlineForwarderOperation
from nominal_refactor_advisor.refactors.merge_fact_pair import MergeFactPairOperation
from nominal_refactor_advisor.refactors.twin_classes import MergeTwinClassesOperation
from nominal_refactor_advisor.refactors.closure_owner import ClosureToOwnerOperation
from nominal_refactor_advisor.refactors.method_to_classvar import MethodToClassVarOperation
from nominal_refactor_advisor.refactors.fold_keywords import FoldKeywordBundleOperation
from nominal_refactor_advisor.refactors.require_param import RequireParameterOperation
from nominal_refactor_advisor.refactors.binding_rename import (
    RenameTopLevelBindingAuthorityOperation,
    RenameTopLevelDeclarationAuthorityOperation,
)
from nominal_refactor_advisor.refactors.target_deletion import DeleteUnusedDeclarationOperation
from nominal_refactor_advisor.refactors.class_base import (
    DeleteUnusedBaseOperation,
    HoistSharedBaseOperation,
)
from nominal_refactor_advisor.refactors.restated_bases import (
    DropRestatedBasesOperation,
)
from nominal_refactor_advisor.refactors.expression_pattern import (
    _imported_binding_names,
    ReplaceExpressionPatternOperation,
)
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.member_rename import (
    RenameClassMemberOperation,
)
from nominal_refactor_advisor.refactors.extract_method import (
    ExtractMethodOperation,
)
from nominal_refactor_advisor.refactors.extract_predicate import (
    ExtractPredicateOperation,
    ExtractPredicateToOwnerOperation,
)
from nominal_refactor_advisor.refactors.module_collapse import (
    DeleteDeadModuleOperation,
    InlineThinModuleOperation,
    PruneUnusedImportsOperation,
    reexport_blocked_unused_imports,
    RetargetReexportsOperation,
    is_package_entry_path,
    module_is_declaration_empty,
    newly_unused_import_names,
)
from nominal_refactor_advisor.refactors.module_import_qualification import (
    RequalifyModuleImportsOperation,
)
from nominal_refactor_advisor.refactors.module_move import (
    CutoverModuleToExistingModuleOperation,
    DependencyClosureModuleSymbolSelectionOperationABC,
    DissolveModuleOperation,
    PromoteGuardedImportOperation,
    ExtractSymbolClosureOperation,
    RelocateSymbolClosureOperation,
    WholeModuleRelocationOperationABC,
)
from nominal_refactor_advisor.refactors.module_move_registration_wiring import DestinationRegistrationWiring
from nominal_refactor_advisor.refactors.module_relocation_batch import ModuleRelocationBatchOperation
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.lexical_bindings import ImportFromModuleName
from nominal_refactor_advisor.foreign_family import AssignmentStatement, ImportFromStatement
from nominal_refactor_advisor.refactors.parameter_object import (
    IntroduceParameterObjectOperation,
)
from nominal_refactor_advisor.refactors.return_record import (
    IntroduceReturnRecordOperation,
)
from nominal_refactor_advisor.refactors.parameter_addition import AddParameterOperation
from nominal_refactor_advisor.refactors.parameter_rename import (
    RenameFunctionParameterOperation,
)




class _SkippedCodemodClassification:
    """Shared refusal classification for skipped chain steps and skip groups."""

    verb_name: str
    needed_inputs: tuple[NeededInput, ...]

    @property
    def primary_need(self) -> NeededInput:
        return self.needed_inputs[0] if self.needed_inputs else NeededInput.UNTYPED

    @property
    def bucket(self) -> str:
        return self.primary_need.bucket

    @property
    def supplied_by(self) -> str:
        return self.primary_need.supplied_by

    @property
    def unlock_action(self) -> str:
        return self.primary_need.action

    @property
    def needed_input_values(self) -> tuple[str, ...]:
        return tuple(need.value for need in self.needed_inputs) or (NeededInput.UNTYPED.value,)

    def _classification_dict(self) -> dict[str, object]:
        return {
            "verb_name": self.verb_name,
            "bucket": self.bucket,
            "needed_inputs": list(self.needed_input_values),
            "supplied_by": self.supplied_by,
        }


@dataclass(frozen=True)
class SkippedCodemodStep(_SkippedCodemodClassification):
    """One chain step skipped under ``--skip-unproved`` after preflight refusal."""

    step_index: int
    verb_name: str
    error_type: str
    error: str
    needed_inputs: tuple[NeededInput, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "step_index": self.step_index,
            "error_type": self.error_type,
            "error": self.error,
            **self._classification_dict(),
        }


@dataclass(frozen=True)
class SkippedCodemodGroup(_SkippedCodemodClassification):
    """Batch-level grouping of skipped chain steps by refusal bucket and needed input."""

    verb_name: str
    needed_inputs: tuple[NeededInput, ...]
    step_indices: tuple[int, ...]

    @property
    def step_count(self) -> int:
        return len(self.step_indices)

    def to_dict(self) -> dict[str, object]:
        return {
            **self._classification_dict(),
            "step_count": self.step_count,
            "step_indices": list(self.step_indices),
            "unlock_action": self.unlock_action,
        }

    @classmethod
    def group_steps(
        cls,
        steps: Sequence[SkippedCodemodStep],
    ) -> tuple[SkippedCodemodGroup, ...]:
        grouped: dict[tuple[str, tuple[NeededInput, ...], str], list[SkippedCodemodStep]] = {}
        for step in steps:
            needs = step.needed_inputs or (NeededInput.UNTYPED,)
            key = (step.bucket, needs, step.verb_name)
            grouped.setdefault(key, []).append(step)
        groups = [
            cls(
                verb_name=verb_name,
                needed_inputs=needs,
                step_indices=tuple(step.step_index for step in members),
            )
            for (_bucket, needs, verb_name), members in grouped.items()
        ]
        groups.sort(
            key=lambda g: (-g.step_count, g.bucket, g.verb_name, g.needed_input_values)
        )
        return tuple(groups)


def _release_superseded_snapshot_caches(
    previous: CodemodSourceSnapshot,
    current: CodemodSourceSnapshot,
    *,
    anchor_snapshot: CodemodSourceSnapshot | None = None,
    reclaim_heap: bool = False,
) -> None:
    """Detach predecessor snapshot chains and drop superseded transient AST caches."""
    had_heavy_flow = (
        previous.has_heavy_product_flow() or current.has_heavy_product_flow()
    )
    current.release_predecessor_links()
    current.release_product_flow_repository()
    live_ids = {id(mod) for mod in current.parsed_modules}
    for mod in previous.parsed_modules:
        if id(mod) not in live_ids:
            mod.release_transient_ast_caches()
    previous.release_transient_caches(
        release_derived_indexes=True,
        keep_signatures=(previous is anchor_snapshot),
    )
    if had_heavy_flow or reclaim_heap:
        current.release_transient_caches(release_module_caches=True)
        gc.collect()
        release_process_heap_pages()


@dataclass(frozen=True)
class CodemodExecutionResult:
    """Result of simulating or applying a native Python codemod plan."""

    snapshot: CodemodSourceSnapshot = field(repr=False)
    sequence: CodemodPlanSequence = field(repr=False)
    simulation: CodemodPlanSequenceSimulation = field(repr=False)
    applied: bool
    written_paths: tuple[str, ...]
    skipped_steps: tuple[SkippedCodemodStep, ...] = ()
    internal_errors: tuple[SkippedCodemodStep, ...] = ()
    waves_executed: int = 0
    rounds_executed: int = 0
    budget_exhausted: bool = False
    remaining_step_count: int = 0

    def __repr__(self) -> str:
        created = self.created_file_paths
        modified = self.modified_file_paths
        deleted = self.deleted_file_paths
        mode = "APPLIED" if self.applied else "DRY-RUN"
        skipped = f", skipped={len(self.skipped_steps)}" if self.skipped_steps else ""
        internal = (
            f", internal_errors={len(self.internal_errors)}"
            if self.internal_errors
            else ""
        )
        waves = f", waves={self.waves_executed}" if self.waves_executed else ""
        rounds = f", rounds={self.rounds_executed}" if self.rounds_executed else ""
        budget_part = (
            f", budget_exhausted=True, remaining={self.remaining_step_count}"
            if self.budget_exhausted
            else ""
        )
        return (
            f"CodemodExecutionResult({mode}, is_clean={self.is_clean}, "
            f"stages={len(self.sequence.documents)}{waves}{rounds}, "
            f"created={len(created)}, modified={len(modified)}, deleted={len(deleted)}, "
            f"written={len(self.written_paths)}{skipped}{internal}{budget_part}, "
            f"classes_delta={self.classes_delta:+d}, net_loc_delta={self.net_loc_delta:+d})"
        )

    @property
    def is_clean(self) -> bool:
        return self.simulation.is_clean and not self.internal_errors

    @property
    def changed_file_paths(self) -> tuple[str, ...]:
        return self.simulation.simulation.changed_file_paths

    @property
    def deleted_file_paths(self) -> tuple[str, ...]:
        return self.simulation.simulation.deleted_file_paths

    @property
    def created_file_paths(self) -> tuple[str, ...]:
        existing = self.snapshot.sources_by_file_path
        return tuple(
            path for path in self.changed_file_paths if path not in existing
        )

    @property
    def modified_file_paths(self) -> tuple[str, ...]:
        excluded = frozenset((*self.created_file_paths, *self.deleted_file_paths))
        return tuple(
            path for path in self.changed_file_paths if path not in excluded
        )

    @property
    def write_paths(self) -> tuple[str, ...]:
        """Complete source write set proved by this simulation, even during a preview."""
        return tuple(sorted({*self.changed_file_paths, *self.deleted_file_paths}))

    def publish(self) -> CodemodExecutionResult:
        """Apply this already-proved simulation once, retaining its evidence and counters."""
        if self.applied:
            return self
        return replace(self, applied=True, written_paths=self.simulation.apply())

    def unified_diff(self) -> str:
        return self.simulation.unified_diff(self.snapshot.sources_by_file_path)

    @cached_property
    def net_loc_delta(self) -> int:
        return _diff_net_loc_delta(self.unified_diff())

    @cached_property
    def classes_delta(self) -> int:
        touched = frozenset((*self.changed_file_paths, *self.deleted_file_paths))
        before_count = sum(
            1
            for target in self.snapshot.source_index.ast_targets
            if target.file_path in touched
            and target.node_kind is AstTargetNodeKind.CLASS
        )
        after_count = sum(
            1
            for target in self.simulation.final_snapshot.source_index.ast_targets
            if target.file_path in touched
            and target.node_kind is AstTargetNodeKind.CLASS
        )
        return after_count - before_count


_ACTIVE_CODEMOD_ROOTS: ContextVar[tuple[Path, ...]] = ContextVar(
    "_ACTIVE_CODEMOD_ROOTS",
    default=(),
)


@contextmanager
def _codemod_path_roots(roots: Sequence[Path]) -> Iterator[None]:
    resolved_roots = tuple(root.resolve() for root in roots)
    token = _ACTIVE_CODEMOD_ROOTS.set(resolved_roots)
    try:
        yield
    finally:
        _ACTIVE_CODEMOD_ROOTS.reset(token)


def _resolved_posix(path: str | Path) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.resolve().as_posix()
    active_roots = _ACTIVE_CODEMOD_ROOTS.get()
    for root in active_roots:
        rooted = root / candidate
        if rooted.exists():
            return rooted.resolve().as_posix()
    if len(active_roots) == 1:
        only_root = active_roots[0]
        if only_root.is_dir() and not candidate.exists():
            return (only_root / candidate).resolve().as_posix()
    return candidate.resolve().as_posix()


def _normalize_roots(paths: str | Path | Iterable[str | Path]) -> tuple[Path, ...]:
    if isinstance(paths, (str, Path)):
        return (Path(paths),)
    root_paths = tuple(Path(path) for path in paths)
    if not root_paths:
        raise ValueError("paths must contain at least one file or directory")
    return root_paths


def _path_excluded(file_path: Path, excluded_roots: tuple[Path, ...]) -> bool:
    resolved = PythonModuleInputs.current().normalized_path(file_path)
    return any(
        resolved == excluded or resolved.is_relative_to(excluded)
        for excluded in excluded_roots
    )


def _respect_explicit_split_subtrees(
    requested_roots: tuple[Path, ...],
    analysis_roots: tuple[Path, ...],
) -> tuple[Path, ...]:
    """When a caller passes multiple explicit roots including directory trees AND
    selects specific children of a sibling package (e.g. `benchmark/*` excluding
    `benchmark/results/`), keep those explicit child roots instead of re-expanding
    the unrequested parent directory and crawling excluded subdirectories."""

    if len(requested_roots) <= 1:
        return analysis_roots
    inputs = PythonModuleInputs.current()
    resolved_requested = tuple(inputs.normalized_path(root) for root in requested_roots)
    if not any(inputs.is_dir(root) for root in requested_roots):
        return analysis_roots
    requested_set = frozenset(resolved_requested)
    requested_by_parent: dict[Path, list[Path]] = {}
    for requested in resolved_requested:
        for parent in requested.parents:
            requested_by_parent.setdefault(parent, []).append(requested)
    refined: list[Path] = []
    seen: set[Path] = set()
    for root in analysis_roots:
        resolved = inputs.normalized_path(root)
        if resolved not in requested_set and inputs.is_dir(root):
            children = requested_by_parent.get(resolved, ())
            if children:
                for child in children:
                    if child not in seen:
                        seen.add(child)
                        refined.append(child)
                continue
        if resolved not in seen:
            seen.add(resolved)
            refined.append(root)
    return tuple(refined)


@ScanCache.scope()
def snapshot_from_paths(
    paths: str | Path | Iterable[str | Path] = ".",
    *,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    mutate_siblings: bool = False,
    read_only_paths: Iterable[str | Path] = (),
) -> CodemodSourceSnapshot:
    """Parse one or more repo paths into a `CodemodSourceSnapshot` using the disk cache."""

    requested_roots = _normalize_roots(paths)
    inputs = PythonModuleInputs.current()
    missing = [str(root) for root in requested_roots if not inputs.exists(root)]
    if missing:
        raise FileNotFoundError(f"codemod root path(s) do not exist: {', '.join(missing)}")
    explicit_context = tuple(Path(root) for root in context_roots)
    scope = AnalysisPathScope.from_requested_roots(
        requested_roots,
        explicit_context,
        auto_context=auto_context,
        include_tests=include_tests,
    )
    analysis_roots = (
        scope.analysis_roots
        if explicit_context or not auto_context
        else _respect_explicit_split_subtrees(requested_roots, scope.analysis_roots)
    )
    # Keep declared child readers that parent git rosters omit. Enclosing
    # admission readers must not widen the selected read paths.
    context_readers = inputs.context_roots(
        lambda: tuple(dict.fromkeys(
            path
            for root in analysis_roots
            for path in (root, *RepositoryQueryIndex.vendored_import_bases(root))
        ))
    )
    selected_roots = frozenset(analysis_roots)
    reader_roots = tuple(dict.fromkeys((
        *analysis_roots,
        *(path for path in context_readers
          if not selected_roots.isdisjoint((path, *path.parents))),
    )))
    modules = parse_python_module_roots(
        reader_roots,
        source_policy=PythonSourcePathPolicy(include_tests=include_tests),
    )
    excluded_roots = tuple(inputs.normalized_path(Path(path)) for path in exclude_paths)
    if excluded_roots:
        modules = ParsedModuleSet(
            tuple(
                module
                for module in modules.modules
                if not _path_excluded(Path(module.file_path), excluded_roots)
            )
        )
    writable_roots = AnalysisPathScope.writable_roots_for(
        requested_roots,
        explicit_context,
        auto_context=auto_context,
        mutate_siblings=mutate_siblings,
    )
    return CodemodSourceSnapshot.from_modules(
        modules,
        writable_roots=writable_roots,
        read_only_paths=tuple(dict.fromkeys(
            inputs.normalized_path(Path(path)) for path in read_only_paths
        )),
    )


def _as_sequence(
    plan_or_operations: (
        CodemodPlanRoot | RefactorRecipeOperation | Iterable[RefactorRecipeOperation]
    ),
) -> CodemodPlanSequence:
    if isinstance(plan_or_operations, CodemodPlanRoot):
        return plan_or_operations.as_sequence()
    if isinstance(plan_or_operations, RefactorRecipeOperation):
        return CodemodPlanSequence.from_operations((plan_or_operations,))
    operations = tuple(plan_or_operations)
    if not operations:
        raise ValueError("run_codemod requires at least one operation")
    return CodemodPlanSequence.from_operations(operations)


def _undefined_name_import_hints(
    snapshot: CodemodSourceSnapshot,
    undefined_names: tuple[str, ...],
) -> str:
    if not undefined_names:
        return ""
    wanted = frozenset(undefined_names)
    declaring_modules: dict[str, list[str]] = {name: [] for name in undefined_names}
    import_graph = snapshot.module_import_graph
    for parsed in snapshot.parsed_modules:
        module_name = import_graph.module_name_for_file_path(parsed.file_path)
        if not module_name:
            continue
        table = ModuleSymbolTable(
            file_path=parsed.file_path,
            source=snapshot.sources_by_file_path[parsed.file_path],
            module=parsed.module,
        )
        for name in wanted & table.explicit_names:
            if module_name not in declaring_modules[name]:
                declaring_modules[name].append(module_name)
    hints: list[str] = []
    for name in undefined_names:
        modules = sorted(declaring_modules[name])
        if modules:
            suggestions = " or ".join(
                f'--add-import "from {mod} import {name}"' for mod in modules[:3]
            )
            hints.append(f"Hint for `{name}`: pass {suggestions}")
        else:
            hints.append(
                f'Hint for `{name}`: pass --add-import "from <module> import {name}"'
            )
    return "\n".join(hints)


_WAVE_SKIPPABLE_ERRORS = (
    CodemodOperationPreflightError,
    CodemodPlanPreflightError,
    CodemodLexicalScopeError,
    FileNotFoundError,
    ValueError,
    SyntaxError,
)


_StepDocBuilder = Callable[[CodemodSourceSnapshot], tuple[CodemodPlanDocument, ...]]
_WaveStepSpec = tuple[int, str, _StepDocBuilder]


def _static_step_builder(document: CodemodPlanDocument) -> _StepDocBuilder:
    def _build(_snapshot: CodemodSourceSnapshot) -> tuple[CodemodPlanDocument, ...]:
        return (document,)

    return _build


def _verb_step_builder(
    step_verb: type[CodemodCliVerb],
    step_args: argparse.Namespace,
) -> _StepDocBuilder:
    def _build(snapshot: CodemodSourceSnapshot) -> tuple[CodemodPlanDocument, ...]:
        if _ACTIVE_CODEMOD_ROOTS.get():
            return _as_sequence(step_verb.build_operations(step_args, snapshot)).documents
        with _codemod_path_roots(snapshot.writable_roots):
            return _as_sequence(step_verb.build_operations(step_args, snapshot)).documents

    return _build


@dataclass(frozen=True)
class _ChainTimeBudget:
    """Wall-time budget governing when a wave/fixpoint chain stops starting new work."""

    def is_exhausted(self) -> bool:
        return False

    def mark_interrupted(self, signum: int) -> None:
        """Record an external interruption signal (no-op on non-interruptible budgets)."""
        del signum

    def summary(self) -> str:
        return "unbounded"


@dataclass(frozen=True)
class _BoundedChainTimeBudget(_ChainTimeBudget):
    started: float
    max_seconds: float

    @classmethod
    def of(cls, max_seconds: float) -> _BoundedChainTimeBudget:
        if max_seconds <= 0:
            raise ValueError("--max-seconds must be > 0")
        return cls(started=monotonic(), max_seconds=float(max_seconds))

    def is_exhausted(self) -> bool:
        return monotonic() - self.started >= self.max_seconds

    def summary(self) -> str:
        return f"{monotonic() - self.started:.1f}s >= {self.max_seconds:.1f}s"


class _InterruptibleChainBudget(_ChainTimeBudget):
    """Wrap any chain budget so SIGINT/SIGTERM stops new work and keeps proved steps."""

    def __init__(self, inner: _ChainTimeBudget) -> None:
        self._inner = inner
        self._interrupted_signal: int | None = None

    def mark_interrupted(self, signum: int | None = None) -> None:
        self._interrupted_signal = signum if signum is not None else signal.SIGINT

    @property
    def interrupted(self) -> bool:
        return self._interrupted_signal is not None

    def is_exhausted(self) -> bool:
        return self._interrupted_signal is not None or self._inner.is_exhausted()

    def summary(self) -> str:
        if self._interrupted_signal is not None:
            try:
                sig_name = signal.Signals(self._interrupted_signal).name
            except ValueError:
                sig_name = f"signal {self._interrupted_signal}"
            return f"interrupted by {sig_name}"
        return self._inner.summary()

    @contextmanager
    def catching_interrupts(self) -> Iterator[None]:
        """Convert the first SIGINT/SIGTERM into a clean budget exhaustion."""

        previous: dict[int, Any] = {}

        def _handle(signum: int, _frame: object) -> None:
            if self._interrupted_signal is not None:
                prev = previous.get(signum)
                signal.signal(signum, signal.SIG_DFL if prev is None else prev)
                raise KeyboardInterrupt
            self.mark_interrupted(signum)
            CodemodProgress.phase(
                f"received {self.summary()}; keeping already-proved step(s) and stopping after current check"
            )

        for sig_num in (int(signal.SIGINT), int(signal.SIGTERM)):
            try:
                previous[sig_num] = signal.getsignal(sig_num)
                signal.signal(sig_num, _handle)
            except (ValueError, OSError):
                pass
        try:
            yield
        finally:
            for sig_num, prev in previous.items():
                try:
                    signal.signal(sig_num, signal.SIG_DFL if prev is None else prev)
                except (ValueError, OSError):
                    pass


@dataclass(frozen=True)
class _WaveBatchOutcome:
    """Cumulative result of running one round of simultaneous disjoint waves."""

    active_snapshot: CodemodSourceSnapshot
    proved_documents: tuple[CodemodPlanDocument, ...]
    proved_operations: tuple[RefactorRecipeOperation, ...]
    stage_reports: tuple[CodemodPlanSequenceStageReport, ...]
    waves_executed: int
    changed_file_paths: frozenset[str]
    deleted_file_paths: frozenset[str]
    budget_exhausted: bool = False
    remaining_step_count: int = 0


_WaveStepValueT = TypeVar("_WaveStepValueT")


def _execute_disjoint_waves(
    items: Sequence[_WaveStepSpec],
    snapshot: CodemodSourceSnapshot,
    *,
    anchor_snapshot: CodemodSourceSnapshot | None = None,
    round_index: int = 1,
    skipped_steps: list[SkippedCodemodStep],
    internal_errors: list[SkippedCodemodStep] | None = None,
    budget: _ChainTimeBudget = _ChainTimeBudget(),
    preflight_heartbeat_seconds: float = 5.0,
) -> _WaveBatchOutcome:
    """Pack clean disjoint-file steps into simultaneous waves over one shared snapshot.

    Each wave preflights every pending step against the current snapshot without
    rebuilding intermediate `after_snapshot`s, greedily admits strictly disjoint
    touched-file sets into one combined `CodemodPlanDocumentPreflight`, materializes
    the entire wave in one snapshot rebuild, and releases superseded AST caches +
    heap pages between waves. Falls back to binary-split bisection only if a combined
    wave hits a cross-file interaction.
    """
    active_snapshot = snapshot
    retained_anchor = snapshot if anchor_snapshot is None else anchor_snapshot
    proved_documents: list[CodemodPlanDocument] = []
    proved_operations: list[RefactorRecipeOperation] = []
    stage_reports: list[CodemodPlanSequenceStageReport] = []
    changed_files: set[str] = set()
    deleted_files: set[str] = set()
    waves_executed = 0
    pending: list[_WaveStepSpec] = list(items)
    wave_num = 0
    budget_exhausted = False
    remaining_step_count = 0

    def _record_skip(item: _WaveStepSpec, exc: Exception) -> None:
        step_index, verb_name, _builder = item
        skipped_steps.append(
            SkippedCodemodStep(
                step_index=step_index,
                verb_name=verb_name,
                error_type=type(exc).__name__,
                error=str(exc),
                needed_inputs=NeedsInput.needs_of(exc),
            )
        )

    def _record_internal_error(item: _WaveStepSpec, exc: Exception) -> None:
        if internal_errors is None:
            raise exc
        step_index, verb_name, _builder = item
        CodemodProgress.phase(
            f"round {round_index}: INTERNAL ERROR in step {step_index} ({verb_name}) "
            f"[{type(exc).__name__}]: {exc}"
        )
        internal_errors.append(
            SkippedCodemodStep(
                step_index=step_index,
                verb_name=verb_name,
                error_type=type(exc).__name__,
                error=str(exc),
            )
        )

    def _call_step_guarded(
        item: _WaveStepSpec,
        action: Callable[[], _WaveStepValueT],
    ) -> tuple[bool, _WaveStepValueT | None]:
        try:
            return True, action()
        except _WAVE_SKIPPABLE_ERRORS as exc:
            _record_skip(item, exc)
            return False, None
        except Exception as exc:
            _record_internal_error(item, exc)
            return False, None

    def _commit_single_stage(
        preflight: CodemodPlanDocumentPreflight,
        before: CodemodSourceSnapshot,
    ) -> tuple[CodemodSourceSnapshot, CodemodPlanSequenceStageReport]:
        stage = preflight.simulate()
        stage.preflight_report.require_clean()
        if not stage.is_clean:
            violations = stage.architecture_guard_report.violations
            raise ValueError(
                str(violations[0]) if violations else "architecture guard failed"
            )
        after = stage.required_after_snapshot
        after.module_import_graph.require_no_newly_introduced_cycles(
            before.module_import_graph,
            changed_file_paths=stage.simulation.rewritten_sources,
        )
        return after, CodemodPlanSequence._stage_report(stage, before, after)

    while pending:
        if wave_num > 0 and budget.is_exhausted():
            budget_exhausted = True
            remaining_step_count = len(pending)
            CodemodProgress.phase(
                f"round {round_index}: wall-time budget reached ({budget.summary()}); "
                f"committing {len(proved_operations)} proved step(s) across "
                f"{waves_executed} wave(s), {remaining_step_count} pending"
            )
            break

        wave_started = monotonic()
        last_heartbeat = wave_started
        wave_skips_before = len(skipped_steps)
        wave_proved_before = len(proved_operations)
        wave_entries: list[tuple[_WaveStepSpec, CodemodPlanDocumentPreflight]] = []
        wave_touched: set[str] = set()
        deferred: list[_WaveStepSpec] = []
        handled_multi_doc = False

        for idx, item in enumerate(pending, start=1):
            if budget.is_exhausted():
                budget_exhausted = True
                deferred.extend(pending[idx - 1 :])
                break
            now = monotonic()
            if now - last_heartbeat >= preflight_heartbeat_seconds:
                CodemodProgress.phase(
                    f"round {round_index} wave {wave_num + 1} preflight: "
                    f"{idx - 1}/{len(pending)} checked "
                    f"({len(wave_entries)} ready, "
                    f"{len(skipped_steps) - wave_skips_before} skipped, "
                    f"{len(deferred)} deferred)"
                )
                last_heartbeat = now

            _step_index, verb_name, build_documents = item
            built_ok, docs = _call_step_guarded(
                item, lambda: build_documents(active_snapshot)
            )
            if not built_ok or not docs:
                continue
            if len(docs) > 1:
                if wave_entries:
                    deferred.append(item)
                    continue
                wave_num += 1
                CodemodProgress.phase(
                    f"round {round_index} wave {wave_num}: multi-stage `{verb_name}` ({len(docs)} sub-stages)"
                )
                multi_ok, multi_sim = _call_step_guarded(
                    item, lambda: CodemodPlanSequence(documents=docs).simulate(active_snapshot)
                )
                if not multi_ok or multi_sim is None:
                    continue
                candidate = multi_sim.final_snapshot
                proved_documents.extend(docs)
                proved_operations.extend(
                    op
                    for doc in docs
                    for recipe in doc.recipes
                    for op in recipe.operations
                )
                stage_reports.extend(
                    report.without_retained_snapshot(anchor_snapshot=retained_anchor)
                    for report in multi_sim.stage_reports
                )
                changed_files.update(multi_sim.simulation.rewritten_sources)
                deleted_files.update(multi_sim.simulation.deleted_file_paths)
                waves_executed += 1
                _release_superseded_snapshot_caches(
                    active_snapshot,
                    candidate,
                    anchor_snapshot=retained_anchor,
                )
                active_snapshot = candidate
                handled_multi_doc = True
                continue

            doc = docs[0]
            if wave_entries:
                declared_paths = doc.declared_target_file_paths(active_snapshot)
                if declared_paths and not declared_paths.isdisjoint(wave_touched):
                    deferred.append(item)
                    continue
            derivation_checkpoint = active_snapshot.operation_derivation_checkpoint()
            try:
                preflight = doc.preflight(active_snapshot)
                preflight.report.require_clean()
                preflight.validate_rewrites()
                touched = preflight.touched_file_paths
            except KeyboardInterrupt:
                active_snapshot.evict_operation_derivations_since(derivation_checkpoint)
                budget.mark_interrupted(int(signal.SIGINT))
                budget_exhausted = True
                deferred.extend(pending[idx:])
                CodemodProgress.phase(
                    f"round {round_index} wave {wave_num + 1}: interrupted during step "
                    f"{idx + 1}/{len(pending)}; keeping {len(wave_entries)} ready step(s)"
                )
                break
            except _WAVE_SKIPPABLE_ERRORS as exc:
                active_snapshot.evict_operation_derivations_since(derivation_checkpoint)
                _record_skip(item, exc)
                continue
            except Exception as exc:
                active_snapshot.evict_operation_derivations_since(derivation_checkpoint)
                _record_internal_error(item, exc)
                continue

            if not wave_entries or touched.isdisjoint(wave_touched):
                wave_entries.append((item, preflight))
                wave_touched.update(touched)
            else:
                active_snapshot.evict_operation_derivations_since(derivation_checkpoint)
                deferred.append(item)

        if not wave_entries:
            if budget_exhausted:
                remaining_step_count = len(deferred)
                CodemodProgress.phase(
                    f"round {round_index}: wall-time budget reached ({budget.summary()}); "
                    f"committing {len(proved_operations)} proved step(s) across "
                    f"{waves_executed} wave(s), {remaining_step_count} pending"
                )
                break
            if handled_multi_doc and deferred:
                pending = deferred
                continue
            break

        def _commit_wave_group(
            entries: Sequence[tuple[_WaveStepSpec, CodemodPlanDocumentPreflight]],
            group_base: CodemodSourceSnapshot,
        ) -> None:
            nonlocal active_snapshot, waves_executed, wave_num
            if not entries:
                return
            if active_snapshot is group_base:
                live_entries = list(entries)
            else:
                live_entries = []
                rebuilt_touched: set[str] = set()
                def _rebuild_entry(
                    entry_item: _WaveStepSpec,
                ) -> CodemodPlanDocumentPreflight | None:
                    rebuilt_docs = entry_item[2](active_snapshot)
                    if not rebuilt_docs:
                        return None
                    if len(rebuilt_docs) > 1:
                        deferred.append(entry_item)
                        return None
                    rebuilt_pf = rebuilt_docs[0].preflight(active_snapshot)
                    rebuilt_pf.report.require_clean()
                    rebuilt_pf.validate_rewrites()
                    return rebuilt_pf

                for entry_item, _old_preflight in entries:
                    rebuilt_ok, rebuilt_pf = _call_step_guarded(
                        entry_item, lambda: _rebuild_entry(entry_item)
                    )
                    if not rebuilt_ok or rebuilt_pf is None:
                        continue
                    rebuilt_files = rebuilt_pf.touched_file_paths
                    if live_entries and not rebuilt_files.isdisjoint(rebuilt_touched):
                        deferred.append(entry_item)
                        continue
                    live_entries.append((entry_item, rebuilt_pf))
                    rebuilt_touched.update(rebuilt_files)
                if not live_entries:
                    return
                group_base = active_snapshot

            wave_num += 1
            group_files = frozenset(
                path for _it, pf in live_entries for path in pf.touched_file_paths
            )
            CodemodProgress.phase(
                f"round {round_index} wave {wave_num}: materializing {len(live_entries)} "
                f"disjoint step(s) across {len(group_files)} file(s)"
            )
            try:
                combined_preflight = CodemodPlanDocumentPreflight.compose_disjoint(
                    [pf for _it, pf in live_entries]
                )
                candidate, stage_report = _commit_single_stage(
                    combined_preflight, active_snapshot
                )
            except _WAVE_SKIPPABLE_ERRORS as wave_exc:
                if len(live_entries) == 1:
                    _record_skip(live_entries[0][0], wave_exc)
                    return
                mid = len(live_entries) // 2
                CodemodProgress.phase(
                    f"round {round_index} wave {wave_num}: combined wave conflict "
                    f"({type(wave_exc).__name__}); bisecting {len(live_entries)} -> {mid}+{len(live_entries) - mid}"
                )
                _commit_wave_group(live_entries[:mid], group_base)
                _commit_wave_group(live_entries[mid:], group_base)
                return
            except Exception as wave_exc:
                if internal_errors is None:
                    raise
                if len(live_entries) == 1:
                    _record_internal_error(live_entries[0][0], wave_exc)
                    return
                mid = len(live_entries) // 2
                CodemodProgress.phase(
                    f"round {round_index} wave {wave_num}: combined wave internal error "
                    f"({type(wave_exc).__name__}); bisecting {len(live_entries)} -> {mid}+{len(live_entries) - mid}"
                )
                _commit_wave_group(live_entries[:mid], group_base)
                _commit_wave_group(live_entries[mid:], group_base)
                return

            proved_documents.extend(pf.document for _it, pf in live_entries)
            proved_operations.extend(
                op
                for _it, pf in live_entries
                for recipe in pf.document.recipes
                for op in recipe.operations
            )
            stage_reports.append(
                stage_report.without_retained_snapshot(anchor_snapshot=retained_anchor)
            )
            changed_files.update(
                stage_report.document_simulation.simulation.rewritten_sources
            )
            deleted_files.update(
                stage_report.document_simulation.simulation.deleted_file_paths
            )
            waves_executed += 1
            _release_superseded_snapshot_caches(
                active_snapshot,
                candidate,
                anchor_snapshot=retained_anchor,
                reclaim_heap=(waves_executed == 1 or waves_executed % 8 == 0),
            )
            active_snapshot = candidate

        _commit_wave_group(wave_entries, active_snapshot)
        wave_applied = len(proved_operations) - wave_proved_before
        wave_elapsed = monotonic() - wave_started
        CodemodProgress.phase(
            f"round {round_index} wave {wave_num}: +{wave_applied} applied "
            f"(total {len(proved_operations)}), {len(skipped_steps)} skipped, "
            f"{len(deferred)} deferred ({wave_elapsed:.1f}s)"
        )
        if budget_exhausted or budget.is_exhausted():
            budget_exhausted = True
            remaining_step_count = len(deferred)
            CodemodProgress.phase(
                f"round {round_index}: wall-time budget reached ({budget.summary()}); "
                f"committing {len(proved_operations)} proved step(s) across "
                f"{waves_executed} wave(s), {remaining_step_count} pending"
            )
            break
        pending = deferred

    return _WaveBatchOutcome(
        active_snapshot=active_snapshot,
        proved_documents=tuple(proved_documents),
        proved_operations=tuple(proved_operations),
        stage_reports=tuple(stage_reports),
        waves_executed=waves_executed,
        changed_file_paths=frozenset(changed_files),
        deleted_file_paths=frozenset(deleted_files),
        budget_exhausted=budget_exhausted,
        remaining_step_count=remaining_step_count,
    )


@ScanCache.scope()
def run_codemod(
    plan_or_operations: (
        CodemodPlanRoot | RefactorRecipeOperation | Iterable[RefactorRecipeOperation]
    ),
    paths: str | Path | Iterable[str | Path] = ".",
    *,
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
    skip_unproved: bool = False,
    max_seconds: float | None = None,
    mutate_siblings: bool = False,
    read_only_paths: Iterable[str | Path] = (),
) -> CodemodExecutionResult:
    """Simulate (or apply) typed codemod operations directly in Python with zero JSON.

    When `skip_unproved=True`, pending stages are packed into conflict-free disjoint-file
    waves over one shared snapshot inside a single `ScanCache` scope; stages that fail
    preflight or lexical proof are recorded on `result.skipped_steps` while all remaining
    proved stages materialize into one transaction with inter-wave AST cache eviction.
    When `max_seconds` is set alongside `skip_unproved=True`, wave execution stops once
    wall-clock time reaches the budget and commits every already-proved wave cleanly.
    """

    budget: _ChainTimeBudget = (
        _ChainTimeBudget()
        if max_seconds is None
        else _BoundedChainTimeBudget.of(max_seconds)
    )
    sequence = _as_sequence(plan_or_operations)
    resolved_snapshot = (
        snapshot
        if snapshot is not None
        else snapshot_from_paths(
            paths,
            include_tests=include_tests,
            auto_context=auto_context,
            context_roots=context_roots,
            exclude_paths=exclude_paths,
            mutate_siblings=mutate_siblings,
        )
    )
    inputs = PythonModuleInputs.current()
    protected = tuple(dict.fromkeys((
        *resolved_snapshot.read_only_paths,
        *(inputs.normalized_path(Path(path)) for path in read_only_paths),
    )))
    resolved_snapshot = resolved_snapshot.with_writable_roots(
        resolved_snapshot.writable_roots,
        read_only_paths=protected,
    )
    # The proof reads bases installed outside the scan through the repository's venv, as a
    # scan does; without its root an editable dependency's classes are never found.
    first = next(iter(resolved_snapshot.parsed_modules), None)
    skipped_steps: list[SkippedCodemodStep] = []
    waves_executed = 0
    rounds_executed = 1
    budget_exhausted = False
    remaining_step_count = 0
    try:
        repo_ctx = (
            nullcontext()
            if first is None
            else InstalledModule.in_repo(first.path.resolve())
        )
        with repo_ctx:
            if not skip_unproved:
                simulation = sequence.simulate(resolved_snapshot)
            else:
                wave_items = tuple(
                    (
                        idx,
                        (
                            document.recipes[0].recipe_id
                            if document.recipes
                            else f"stage-{idx}"
                        ),
                        _static_step_builder(document),
                    )
                    for idx, document in enumerate(sequence.documents, start=1)
                )
                outcome = _execute_disjoint_waves(
                    wave_items,
                    resolved_snapshot,
                    round_index=1,
                    skipped_steps=skipped_steps,
                    budget=budget,
                )
                budget_exhausted = outcome.budget_exhausted
                remaining_step_count = outcome.remaining_step_count
                if not outcome.proved_documents:
                    if budget_exhausted:
                        raise ValueError(
                            f"run_codemod(skip_unproved=True) stopped at wall-time budget "
                            f"({budget.summary()}) with 0 proved stages "
                            f"({len(skipped_steps)} skipped, {remaining_step_count} pending)"
                        )
                    details = "; ".join(
                        f"stage {step.step_index} ({step.verb_name}): {step.error}"
                        for step in skipped_steps
                    )
                    raise ValueError(
                        f"run_codemod(skip_unproved=True) proved 0 of "
                        f"{len(sequence.documents)} stage(s): {details}"
                    )
                waves_executed = outcome.waves_executed
                sequence = CodemodPlanSequence(documents=outcome.proved_documents)
                simulation = sequence.materialize_proved_stages(
                    stage_reports=outcome.stage_reports,
                    base_snapshot=resolved_snapshot,
                    final_snapshot=outcome.active_snapshot,
                    check_cycles=True,
                )
    except CodemodLexicalScopeError as error:
        hint = _undefined_name_import_hints(resolved_snapshot, error.undefined_names)
        if hint:
            raise CodemodLexicalScopeError(
                f"{error}\n{hint}",
                issues=error.issues,
            ) from error
        raise
    return _execution_result(
        resolved_snapshot,
        sequence,
        simulation,
        apply=apply,
        skipped_steps=tuple(skipped_steps),
        waves_executed=waves_executed,
        rounds_executed=rounds_executed,
        budget_exhausted=budget_exhausted,
        remaining_step_count=remaining_step_count,
    )


def extract_symbol_closure_operation(
    source_path: str | Path,
    destination_path: str | Path,
    roots: Sequence[str] | Iterable[str],
    *,
    stop_at: Iterable[str] = (),
    max_symbols: int = DEFAULT_CLOSURE_MAX_SYMBOLS,
    preserve_exports: bool = False,
    prune_source_exports: bool = True,
    destination_docstring: str | None = None,
    wire_package_init: bool = False,
    import_destination_from_source: bool = False,
    existing_destination_owner: bool = False,
    extract_base_below_subclasses: bool = False,
    registration_wiring: type[DestinationRegistrationWiring] | None = None,
    registration_anchors: Iterable[str | Path] = (),
    allow_source_module_observers: Iterable[str | Path] = (),
    rationale: str = "",
) -> DependencyClosureModuleSymbolSelectionOperationABC:
    """Build the canonical closure-move operation for carving symbols out of a module.

    Defaults to relocating bindings with zero compatibility re-exports (`TIME-3`).
    Pass `preserve_exports=True` only when external callers require source re-exports.
    Pass `wire_package_init=True`, `import_destination_from_source=True`,
    `existing_destination_owner=True`, or `extract_base_below_subclasses=True`
    (or a `DestinationRegistrationWiring` case) to declare runtime registration
    import wiring atomically. `registration_anchors` with none of these selects
    `RegistrationAnchorImportWiring`: each anchor runtime-imports the destination
    when the move would otherwise strand an import-time registration.
    """

    root_names = tuple(dict.fromkeys(roots))
    if not root_names:
        raise ValueError("roots must contain at least one top-level symbol name")
    stop_names = tuple(dict.fromkeys(stop_at))
    resolved_anchors = tuple(_resolved_posix(anchor) for anchor in registration_anchors)
    normalized_observers = tuple(
        dict.fromkeys(
            str(observer).strip()
            for observer in allow_source_module_observers
            if str(observer).strip()
        )
    )
    resolved_wiring = (
        registration_wiring
        if registration_wiring is not None
        else DestinationRegistrationWiring.from_options(
            wire_package_init=wire_package_init,
            import_destination_from_source=import_destination_from_source,
            existing_destination_owner=existing_destination_owner,
            extract_base_below_subclasses=extract_base_below_subclasses,
            declares_registration_anchors=bool(resolved_anchors),
        )
    )
    resolved_source = _resolved_posix(source_path)
    resolved_destination = _resolved_posix(destination_path)
    target = SourceRewriteTarget(file_path=resolved_source)
    if preserve_exports:
        return ExtractSymbolClosureOperation(
            target=target,
            destination_path=resolved_destination,
            root_symbol_qualnames=root_names,
            maximum_moved_symbol_count=max_symbols,
            stop_at_source_symbols=stop_names,
            destination_docstring=destination_docstring,
            registration_wiring=resolved_wiring,
            registration_anchors=resolved_anchors,
            allow_source_module_observers=normalized_observers,
            rationale=rationale,
        )
    return RelocateSymbolClosureOperation(
        target=target,
        destination_path=resolved_destination,
        root_symbol_qualnames=root_names,
        maximum_moved_symbol_count=max_symbols,
        stop_at_source_symbols=stop_names,
        destination_docstring=destination_docstring,
        registration_wiring=resolved_wiring,
        registration_anchors=resolved_anchors,
        allow_source_module_observers=normalized_observers,
        prune_source_exports=prune_source_exports,
        rationale=rationale,
    )


def extract_symbol_closure(
    source_path: str | Path,
    destination_path: str | Path,
    roots: Sequence[str] | Iterable[str],
    *,
    stop_at: Iterable[str] = (),
    max_symbols: int = DEFAULT_CLOSURE_MAX_SYMBOLS,
    preserve_exports: bool = False,
    prune_source_exports: bool = True,
    destination_docstring: str | None = None,
    wire_package_init: bool = False,
    import_destination_from_source: bool = False,
    existing_destination_owner: bool = False,
    extract_base_below_subclasses: bool = False,
    registration_anchors: Iterable[str | Path] = (),
    registration_wiring: type[DestinationRegistrationWiring] | None = None,
    allow_source_module_observers: Iterable[str | Path] = (),
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Extract a symbol closure to a new or existing module and rewrite repo callers."""

    operation = extract_symbol_closure_operation(
        source_path,
        destination_path,
        roots,
        stop_at=stop_at,
        max_symbols=max_symbols,
        preserve_exports=preserve_exports,
        prune_source_exports=prune_source_exports,
        destination_docstring=destination_docstring,
        wire_package_init=wire_package_init,
        import_destination_from_source=import_destination_from_source,
        existing_destination_owner=existing_destination_owner,
        extract_base_below_subclasses=extract_base_below_subclasses,
        registration_anchors=registration_anchors,
        registration_wiring=registration_wiring,
        allow_source_module_observers=allow_source_module_observers,
    )
    return run_codemod(
        operation,
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def cutover_module_operation(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    rationale: str = "",
) -> CutoverModuleToExistingModuleOperation:
    """Build a module cutover operation targeting an already-existing destination module."""

    return CutoverModuleToExistingModuleOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        destination_path=_resolved_posix(destination_path),
        rationale=rationale,
    )


def cutover_module(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Delete a Python module and cut all importers over to an existing destination module."""

    return run_codemod(
        cutover_module_operation(source_path, destination_path),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def relocate_module_operation(
    source_path: Annotated[str | Path, SnapshotSourceOperand()],
    destination_path: str | Path,
    *,
    allow_existing_destination: bool = False,
    rationale: str = "",
) -> WholeModuleRelocationOperationABC:
    """Build a whole-module relocation operation that rewrites every importer.

    Set `allow_existing_destination=True` when `destination_path` already exists
    (for example an already-merged external submodule): NRA proves every imported
    symbol is declared/exported at `destination_path`, deletes `source_path`, and
    retargets all consumers without overwriting `destination_path`.
    """

    operation = WholeModuleRelocationOperationABC.for_destination(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        destination_path=_resolved_posix(destination_path),
        allow_existing_destination=allow_existing_destination,
        rationale=rationale,
    )
    return replace(operation, target=replace(
        operation.target,
        source_inputs=(*operation.target.source_inputs, *source_operand_origins(relocate_module_operation)),
    ))


def relocate_module(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    allow_existing_destination: bool = False,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Relocate a whole Python module into a new or existing location and rewrite all callers."""

    return run_codemod(
        relocate_module_operation(
            source_path,
            destination_path,
            allow_existing_destination=allow_existing_destination,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def relocate_package_operations(
    source_dir: str | Path,
    destination_dir: str | Path,
    snapshot: CodemodSourceSnapshot,
    *,
    allow_existing_destination: bool = False,
    rationale: str = "",
) -> tuple[ModuleRelocationBatchOperation, ...]:
    """Build one source-proved relocation batch for an entire package directory.

    The dependency-ordered members retain their individual relocation proofs;
    destinations and consumer rewrites are planned together in one source state.
    Missing destination `__init__.py` files are created automatically, with each
    moved initializer supplying its own body rather than an empty scaffold.
    Pass `allow_existing_destination=True` to cut over every module in `source_dir`
    to already-merged counterparts under `destination_dir` without touching
    `destination_dir`.
    """

    source_root = Path(source_dir).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(
            f"source_dir must be an existing package directory: {source_root.as_posix()!r}"
        )
    destination_root = Path(destination_dir).resolve()
    if destination_root == source_root:
        raise ValueError(
            f"destination_dir must differ from source_dir: {source_root.as_posix()!r}"
        )
    subtree_paths = tuple(
        file_path
        for file_path in snapshot.sources_by_file_path
        if Path(file_path).resolve().is_relative_to(source_root)
    )
    if not subtree_paths:
        raise ValueError(
            f"No indexed Python modules found under source_dir {source_root.as_posix()!r}"
        )
    ordered_paths = snapshot.module_import_graph.topological_subtree_order(
        subtree_paths
    )
    relocations = tuple(
        relocate_module_operation(
            file_path,
            destination_root / Path(file_path).resolve().relative_to(source_root),
            allow_existing_destination=allow_existing_destination,
            rationale=rationale,
        )
        for file_path in ordered_paths
    )
    return (
        ModuleRelocationBatchOperation(
            target=relocations[0].target,
            relocations=relocations,
            rationale=rationale,
        ),
    )


def relocate_package(
    source_dir: str | Path,
    destination_dir: str | Path,
    *,
    allow_existing_destination: bool = False,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
    rationale: str = "",
) -> CodemodExecutionResult:
    """Relocate a whole Python package subtree topologically and rewrite every importer."""

    resolved_snapshot = snapshot or snapshot_from_paths(
        paths,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
    )
    operations = relocate_package_operations(
        source_dir,
        destination_dir,
        resolved_snapshot,
        allow_existing_destination=allow_existing_destination,
        rationale=rationale,
    )
    return run_codemod(
        operations,
        apply=apply,
        snapshot=resolved_snapshot,
    )


def dissolve_module_operation(
    source_path: str | Path,
    *,
    successor_path: str | Path | None = None,
    peer_paths: Iterable[str | Path] = (),
    rationale: str = "",
) -> DissolveModuleOperation:
    """Build a module-dissolution operation."""

    return DissolveModuleOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        successor_path=(
            _resolved_posix(successor_path) if successor_path is not None else None
        ),
        peer_paths=tuple(_resolved_posix(path) for path in peer_paths),
        rationale=rationale,
    )


def delete_dead_module_operation(
    source_path: str | Path,
    *,
    rationale: str = "",
) -> DeleteDeadModuleOperation:
    """Build a dead-module deletion operation."""

    return DeleteDeadModuleOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        rationale=rationale,
    )


def inline_thin_module_operation(
    source_path: str | Path,
    *,
    destination_path: str | Path | None = None,
    allow_internal: bool = False,
    rationale: str = "",
) -> InlineThinModuleOperation:
    """Build an atomic thin-module inline operation."""

    return InlineThinModuleOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        destination_path=(
            None if destination_path is None else _resolved_posix(destination_path)
        ),
        allow_internal=allow_internal,
        rationale=rationale,
    )


def prune_unused_imports_operation(
    source_path: str | Path,
    *,
    candidate_names: Iterable[str] = (),
    rationale: str = "",
) -> PruneUnusedImportsOperation:
    """Build an unused top-level import pruning operation."""

    return PruneUnusedImportsOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        candidate_names=tuple(dict.fromkeys(candidate_names)),
        rationale=rationale,
    )


def extract_predicate_operation(
    source_path: str | Path,
    class_qualname: str,
    predicate_expr: str,
    helper_name: str,
    *,
    method_names: Sequence[str] = (),
) -> ExtractPredicateOperation:
    return ExtractPredicateOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        class_qualname=class_qualname,
        predicate_expr=predicate_expr,
        helper_name=helper_name,
        method_names=tuple(method_names),
    )


def extract_predicate_to_owner_operation(
    source_path: str | Path,
    owner_qualname: str,
    predicate_expr: str,
    helper_name: str,
    *,
    receiver_name: str | None = None,
    consumer_symbols: Sequence[str] = (),
    owner_file_path: str | Path | None = None,
) -> ExtractPredicateToOwnerOperation:
    return ExtractPredicateToOwnerOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        owner_qualname=owner_qualname,
        predicate_expr=predicate_expr,
        helper_name=helper_name,
        receiver_name=receiver_name,
        consumer_symbols=tuple(consumer_symbols),
        owner_file_path=None if owner_file_path is None else _resolved_posix(owner_file_path),
    )


def extract_method_operation(
    source_path: str | Path,
    owner_qualname: str,
    method_name: str,
    start_line: int,
    end_line: int,
    helper_name: str,
    *,
    rationale: str = "",
) -> ExtractMethodOperation:
    return ExtractMethodOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        owner_qualname=owner_qualname,
        method_name=method_name,
        start_line=start_line,
        end_line=end_line,
        helper_name=helper_name,
        rationale=rationale,
    )


def requalify_module_imports_operation(
    source_path: str | Path,
    *,
    source_namespace: str,
    rationale: str = "",
) -> RequalifyModuleImportsOperation:
    """Choose the provider for an import namespace without moving its file."""

    return RequalifyModuleImportsOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        source_namespace=source_namespace,
        rationale=rationale,
    )


def retarget_reexports_operation(
    source_path: str | Path,
    *,
    candidate_names: Iterable[str] = (),
    prune_source: bool = True,
    destination_owner: str | Path | None = None,
    rationale: str = "",
) -> RetargetReexportsOperation:
    """Build a partial re-export (or explicit broken-import) retargeting operation."""

    return RetargetReexportsOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        candidate_names=tuple(dict.fromkeys(candidate_names)),
        prune_source=prune_source,
        destination_owner=None if destination_owner is None else str(destination_owner),
        rationale=rationale,
    )


def dissolve_module(
    source_path: str | Path,
    *,
    successor_path: str | Path | None = None,
    peer_paths: Iterable[str | Path] = (),
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Dissolve a module and retarget callers directly to its successor/peers."""

    return run_codemod(
        dissolve_module_operation(
            source_path,
            successor_path=successor_path,
            peer_paths=peer_paths,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def _qualified_rewrite_target(
    target_path: str | Path,
    qualname: str,
) -> SourceRewriteTarget:
    return SourceRewriteTarget.for_symbol(_resolved_posix(target_path), qualname)


def _resolve_class_spec(
    spec: str,
    snapshot: CodemodSourceSnapshot | None = None,
) -> SourceRewriteTarget:
    """Resolve `pkg.mod:ClassName` by the snapshot's module names, else
    `path/to/file.py:ClassName` as a path."""

    location_text, _, qualname = (part.strip() for part in spec.partition(":"))
    if not location_text or not qualname:
        raise ValueError(
            f"Expected `path/to/file.py:ClassName` or `pkg.module:ClassName`; got {spec!r}"
        )
    module_files = (
        ()
        if snapshot is None
        else tuple(
            file_path
            for file_path in snapshot.sources_by_file_path
            if snapshot.module_import_graph.module_name_for_file_path(file_path)
            == location_text
        )
    )
    if module_files:
        return SourceRewriteTarget.for_symbol(module_files[0], qualname)
    return _qualified_rewrite_target(location_text, qualname)


def _qualified_class_name(spec: str, snapshot: CodemodSourceSnapshot) -> str:
    """`pkg.mod:Class`, `pkg.mod.Class`, or `path/to/file.py:Class` as one qualified name."""

    location_text, separator, qualname = (part.strip() for part in spec.partition(":"))
    if not separator:
        return location_text
    resolved = ResolvedClassTarget.from_rewrite_target(snapshot, _resolve_class_spec(spec, snapshot))
    module_name = snapshot.module_import_graph.required_module_name_for_file_path(resolved.file_path)
    return f"{module_name}.{qualname}"


def rebase_class_operation(
    target_spec: str,
    old_base: str,
    new_base: str,
    *,
    snapshot: CodemodSourceSnapshot,
    rationale: str = "",
) -> RebaseClassOperation:
    """Build an atomic operation replacing one base of a class with another."""

    return RebaseClassOperation(
        target=_resolve_class_spec(target_spec, snapshot),
        old_base=_qualified_class_name(old_base, snapshot),
        new_base=_qualified_class_name(new_base, snapshot),
        rationale=rationale,
    )


def rebase_class(
    target_spec: str,
    old_base: str,
    new_base: str,
    *,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
    mutate_siblings: bool = False,
) -> CodemodExecutionResult:
    """Replace one base of a class with another class, import it, prune the old import."""

    resolved_snapshot = (
        snapshot
        if snapshot is not None
        else snapshot_from_paths(
            paths,
            include_tests=include_tests,
            auto_context=auto_context,
            context_roots=context_roots,
            exclude_paths=exclude_paths,
            mutate_siblings=mutate_siblings,
        )
    )
    return run_codemod(
        rebase_class_operation(target_spec, old_base, new_base, snapshot=resolved_snapshot),
        apply=apply,
        snapshot=resolved_snapshot,
    )


def adopt_mixin_operation(
    base_spec: str,
    target_specs: Iterable[str],
    *,
    drop_methods: Iterable[str] = (),
    replace_methods: Iterable[str] = (),
    allow_dispatch_change_members: Iterable[str] = (),
    snapshot: CodemodSourceSnapshot | None = None,
    rationale: str = "",
) -> AdoptMixinOperation:
    """Build an atomic operation adding a shared mixin base across target classes,
    wiring imports, dropping redundant overrides, replacing renamed methods onto
    base-provided members, and pruning dead imports."""

    resolved_targets = tuple(
        _resolve_class_spec(spec, snapshot) for spec in target_specs
    )
    if not resolved_targets:
        raise ValueError("adopt_mixin_operation requires at least one adopter target")
    return AdoptMixinOperation(
        target=_resolve_class_spec(base_spec, snapshot),
        adopters=resolved_targets,
        drop_members=tuple(dict.fromkeys(drop_methods)),
        replace_members=tuple(dict.fromkeys(replace_methods)),
        allow_dispatch_change_members=tuple(dict.fromkeys(allow_dispatch_change_members)),
        rationale=rationale,
    )


def adopt_mixin(
    base_spec: str,
    target_specs: Iterable[str],
    *,
    drop_methods: Iterable[str] = (),
    replace_methods: Iterable[str] = (),
    allow_dispatch_change_members: Iterable[str] = (),
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
    mutate_siblings: bool = False,
) -> CodemodExecutionResult:
    """Adopt a shared mixin across target classes, drop or replace redundant overrides, and prune dead imports."""

    resolved_snapshot = (
        snapshot
        if snapshot is not None
        else snapshot_from_paths(
            paths,
            include_tests=include_tests,
            auto_context=auto_context,
            context_roots=context_roots,
            exclude_paths=exclude_paths,
            mutate_siblings=mutate_siblings,
        )
    )
    return run_codemod(
        adopt_mixin_operation(
            base_spec,
            target_specs,
            drop_methods=drop_methods,
            replace_methods=replace_methods,
            allow_dispatch_change_members=allow_dispatch_change_members,
            snapshot=resolved_snapshot,
        ),
        apply=apply,
        snapshot=resolved_snapshot,
    )


def hoist_shared_base_operation(
    target_path: str | Path,
    target_class: str,
    hoisted_base_path: str | Path,
    hoisted_base_class: str,
    *,
    prepend: bool = False,
    rationale: str = "",
) -> HoistSharedBaseOperation:
    """Build an atomic capability-hoisting operation onto a common ancestor class."""

    return HoistSharedBaseOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        hoisted_base=_qualified_rewrite_target(hoisted_base_path, hoisted_base_class),
        prepend=prepend,
        rationale=rationale,
    )


def hoist_shared_base(
    target_path: str | Path,
    target_class: str,
    hoisted_base_path: str | Path,
    hoisted_base_class: str,
    *,
    prepend: bool = False,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Hoist a capability base onto a common ancestor and prune redundant descendant bases."""

    return run_codemod(
        hoist_shared_base_operation(
            target_path,
            target_class,
            hoisted_base_path,
            hoisted_base_class,
            prepend=prepend,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def drop_restated_bases_operation(
    target_path: str | Path,
    target_class: str,
    *,
    rationale: str = "",
) -> DropRestatedBasesOperation:
    """Build an atomic operation dropping redundant bases already supplied by another base
    while preserving the class, its decorators, and its class keywords."""

    return DropRestatedBasesOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        rationale=rationale,
    )


def drop_restated_bases(
    target_path: str | Path,
    target_class: str,
    *,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Drop redundant bases already supplied by another base while keeping class keywords,
    then prune obsolete imports."""

    return run_codemod(
        drop_restated_bases_operation(target_path, target_class),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def delete_unused_declaration_operation(
    target_path: str | Path,
    target_symbol: str,
    *,
    rationale: str = "",
) -> DeleteUnusedDeclarationOperation:
    """Build a guarded operation deleting an unreferenced top-level declaration (including decorated dataclasses)."""

    return DeleteUnusedDeclarationOperation(
        target=_qualified_rewrite_target(target_path, target_symbol),
        rationale=rationale,
    )


def delete_unused_declaration(
    target_path: str | Path,
    target_symbol: str,
    *,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Delete an unreferenced top-level declaration (including decorated leaves) after verifying zero indexed refs and no registration effects."""

    return run_codemod(
        delete_unused_declaration_operation(target_path, target_symbol),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def delete_unused_base_operation(
    target_path: str | Path,
    target_class: str,
    *,
    rationale: str = "",
) -> DeleteUnusedBaseOperation:
    """Build an atomic operation deleting an empty unread capability marker class."""

    return DeleteUnusedBaseOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        rationale=rationale,
    )


def delete_unused_base(
    target_path: str | Path,
    target_class: str,
    *,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Delete an empty unread capability marker class, drop it from subclasses, and prune dead imports."""

    return run_codemod(
        delete_unused_base_operation(target_path, target_class),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def rename_top_level_operation(
    target_path: str | Path,
    name: str,
    new_name: str,
    *,
    snapshot: CodemodSourceSnapshot,
    rationale: str = "",
) -> RenameTopLevelDeclarationAuthorityOperation | RenameTopLevelBindingAuthorityOperation:
    """Rename a module-level class, function or assignment and every import and use
    of it across the snapshot's roots."""

    resolved = _resolved_posix(target_path)
    declared = ModuleSymbolTable.indexed(snapshot, resolved).declared_names
    if name not in declared:
        raise NeedsInput(f"{resolved} declares no top-level {name!r}", NeededInput.SOURCE_CHANGE)
    assignment = any(
        AssignmentStatement.decoded(statement) is not None
        and name in ModuleSymbolTable.bound_names_for_statement(statement)
        for statement in snapshot.module_nodes_by_file_path[resolved].body
    )
    if assignment:
        return RenameTopLevelBindingAuthorityOperation(
            target=SourceRewriteTarget(file_path=resolved),
            binding_name=name,
            new_name=new_name,
            rationale=rationale,
        )
    return RenameTopLevelDeclarationAuthorityOperation(
        target=_qualified_rewrite_target(resolved, name),
        new_name=new_name,
        rationale=rationale,
    )


class _FunctionLocalImportPresenceVisitor(ast.NodeVisitor):
    """Detect whether a module contains any import statement inside a function body."""

    def __init__(self) -> None:
        self._function_depth = 0
        self.found = False

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self.found:
            return
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Import(self, node: ast.Import) -> None:
        if self._function_depth > 0:
            self.found = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._function_depth > 0:
            self.found = True


def _module_has_function_local_import(module_node: ast.Module) -> bool:
    visitor = _FunctionLocalImportPresenceVisitor()
    visitor.visit(module_node)
    return visitor.found


def promote_guarded_import_operations(
    source_path: str | Path,
    snapshot: CodemodSourceSnapshot | Path | str | None = None,
) -> tuple[PromoteGuardedImportOperation, ...]:
    """One promotion per module the file's `if TYPE_CHECKING:` guards import from."""

    resolved = _resolved_posix(source_path)
    if snapshot is None:
        resolved_snapshot = snapshot_from_paths(source_path)
    elif isinstance(snapshot, (str, Path)):
        resolved_snapshot = snapshot_from_paths(snapshot)
    else:
        resolved_snapshot = snapshot
    module_node = resolved_snapshot.module_nodes_by_file_path.get(resolved)
    if module_node is None:
        raise NeedsInput(
            f"{resolved} is not in the loaded source snapshot",
            NeededInput.SOURCE_CHANGE,
        )
    names_by_module: dict[str, list[str]] = {}
    for statement in ImportFromStatement.within(
        ModuleImportScope.TYPE_CHECKING.import_statements(module_node)
    ):
        module = ImportFromModuleName.from_node(cast(ast.ImportFrom, statement)).source
        names_by_module.setdefault(module, []).extend(alias.name for alias in statement.names)
    if not names_by_module:
        if _module_has_function_local_import(module_node):
            raise NeedsInput(
                f"{resolved} has no `if TYPE_CHECKING:` guarded `from ... import` to promote, "
                "but has function-local imports; use `promote_local_import_operations(...)` / "
                "`PromoteLocalImportsOperation` (`nra codemod promote-local-imports`) for "
                "cycle-checked local-import promotion",
                NeededInput.SOURCE_CHANGE,
            )
        raise NeedsInput(f"{resolved} has no guarded `from ... import` to promote", NeededInput.SOURCE_CHANGE)
    return tuple(
        PromoteGuardedImportOperation(
            target=SourceRewriteTarget(file_path=resolved),
            module_name=module,
            import_names=tuple(names),
        )
        for module, names in names_by_module.items()
    )


def promote_local_import_operations(
    source_path: str | Path,
    snapshot: CodemodSourceSnapshot | Path | str | None = None,
    *,
    only: Iterable[str] = (),
) -> tuple[PromoteLocalImportsOperation, ...]:
    """Cycle-checked promotion of unconditional function-local imports to module top."""

    del snapshot
    resolved = _resolved_posix(source_path)
    return (
        PromoteLocalImportsOperation(
            target=SourceRewriteTarget(file_path=resolved),
            only=tuple(only),
        ),
    )


def require_param_operation(
    target_path: str | Path,
    function_qualname: str,
    parameter_name: str,
    *,
    rationale: str = "",
) -> RequireParameterOperation:
    """Build an atomic operation making an optional parameter required and deleting its None guards."""

    return RequireParameterOperation(
        target=_qualified_rewrite_target(target_path, function_qualname),
        parameter_name=parameter_name,
        rationale=rationale,
    )


def fold_keywords_operation(
    target_path: str | Path,
    target_class: str,
    source_name: str,
    *,
    factory_name: str = "",
    source_type: str = "",
    rationale: str = "",
) -> FoldKeywordBundleOperation:
    """Build an atomic operation folding a keyword bundle copied from one source into a factory."""

    return FoldKeywordBundleOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        source_name=source_name,
        factory_name=factory_name,
        source_type=source_type,
        rationale=rationale,
    )


def bind_leading_arg_operation(
    target_path: str | Path,
    target_class: str,
    parameter: str,
    *,
    rationale: str = "",
) -> BindLeadingArgOperation:
    """Build an atomic operation binding a parameter every family method takes first into the receiver."""

    return BindLeadingArgOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        parameter=parameter,
        rationale=rationale,
    )


def merge_fact_pair_operation(
    target_path: str | Path,
    target_class: str,
    strict: str,
    lenient: str,
    new_name: str,
    *,
    rationale: str = "",
) -> MergeFactPairOperation:
    """Build an atomic operation stating a strict getter and its lenient view as one known/unknown fact."""

    return MergeFactPairOperation(
        target=_qualified_rewrite_target(target_path, f"{target_class}.{lenient}"),
        strict=strict,
        new_name=new_name,
        rationale=rationale,
    )


def collapse_phantom_abc_operation(
    target_path: str | Path,
    target_class: str,
    *,
    replacement_path: str | Path | None = None,
    replacement_class: str | None = None,
    fallback_type: str | None = None,
    rationale: str = "",
) -> CollapseProtocolOperation:
    """Build an atomic operation collapsing a dead, single-owner, or 0-subclass phantom ABC/Protocol."""

    replacement = (
        _qualified_rewrite_target(replacement_path, replacement_class)
        if replacement_path is not None and replacement_class is not None
        else None
    )
    return CollapseProtocolOperation.phantom(
        _qualified_rewrite_target(target_path, target_class),
        replacement=replacement,
        fallback_type=fallback_type,
        rationale=rationale,
    )


def inline_forwarder_operation(
    target_path: str | Path,
    target_class: str,
    method_name: str | None = None,
    *,
    rationale: str = "",
) -> InlineForwarderOperation:
    """Build an atomic operation inlining a forwarding method or top-level function at every call site and deleting it."""

    qualname = f"{target_class}.{method_name}" if method_name is not None else target_class
    return InlineForwarderOperation(
        target=_qualified_rewrite_target(target_path, qualname),
        rationale=rationale,
    )


def method_to_classvar_operation(
    target_path: str | Path,
    target_class: str,
    method_name: str,
    *,
    rationale: str = "",
) -> MethodToClassVarOperation:
    """Build an atomic operation stating a constant method once as a class attribute."""

    return MethodToClassVarOperation(
        target=_qualified_rewrite_target(target_path, f"{target_class}.{method_name}"),
        rationale=rationale,
    )


def rename_class_member_operation(
    target_path: str | Path,
    target_class: str,
    member_name: str,
    new_name: str,
    *,
    shadow_only: bool = False,
    new_annotation: str | None = None,
    add_import: str | None = None,
    rationale: str = "",
) -> RenameClassMemberOperation:
    """Build an atomic operation renaming a class member across its family, reads, and dataclass kwargs."""

    return RenameClassMemberOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        member_name=member_name,
        new_name=new_name,
        shadow_only=shadow_only,
        new_annotation=new_annotation,
        add_import=add_import,
        rationale=rationale,
    )


def delete_class_member_operation(
    target_path: str | Path,
    target_class: str,
    member_name: str,
    *,
    rationale: str = "",
) -> DeleteClassMemberOperation:
    """Build an atomic operation deleting a class member across its family and its dataclass kwargs."""

    return DeleteClassMemberOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        member_name=member_name,
        rationale=rationale,
    )


def delete_class_member(
    target_path: str | Path,
    target_class: str,
    member_name: str,
    *,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Delete a class member across its family and dataclass kwargs after proving zero remaining readers."""

    return run_codemod(
        delete_class_member_operation(
            target_path,
            target_class,
            member_name,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def rename_class_member(
    target_path: str | Path,
    target_class: str,
    member_name: str,
    new_name: str,
    *,
    shadow_only: bool = False,
    new_annotation: str | None = None,
    add_import: str | None = None,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Rename a class member across its family, typed reads, and dataclass constructions."""

    return run_codemod(
        rename_class_member_operation(
            target_path,
            target_class,
            member_name,
            new_name,
            shadow_only=shadow_only,
            new_annotation=new_annotation,
            add_import=add_import,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def rename_function_parameter_operation(
    target_path: str | Path,
    target_qualname: str,
    parameter_name: str,
    new_name: str,
    *,
    new_annotation: str | None = None,
    add_import: str | None = None,
    rationale: str = "",
) -> RenameFunctionParameterOperation:
    """Build an atomic operation renaming a function or method parameter and every proved keyword call site."""

    return RenameFunctionParameterOperation(
        target=_qualified_rewrite_target(target_path, target_qualname),
        parameter_name=parameter_name,
        new_name=new_name,
        new_annotation=new_annotation,
        add_import=add_import,
        rationale=rationale,
    )


def rename_function_parameter(
    target_path: str | Path,
    target_qualname: str,
    parameter_name: str,
    new_name: str,
    *,
    new_annotation: str | None = None,
    add_import: str | None = None,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Rename a function or method parameter across its declaration, body, overrides, and keyword calls."""

    return run_codemod(
        rename_function_parameter_operation(
            target_path,
            target_qualname,
            parameter_name,
            new_name,
            new_annotation=new_annotation,
            add_import=add_import,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def add_parameter_operation(
    target_path: str | Path,
    target_qualname: str,
    parameter_name: str,
    caller_source: str,
    *,
    annotation: str | None = None,
    default_source: str | None = None,
    add_import: str | None = None,
    rationale: str = "",
) -> AddParameterOperation:
    """Build an atomic operation adding a keyword-only parameter to a function or a method's
    family and passing `parameter_name=caller_source` at every proved call."""

    return AddParameterOperation(
        target=_qualified_rewrite_target(target_path, target_qualname),
        parameter_name=parameter_name,
        caller_source=caller_source,
        default_source=default_source,
        new_annotation=annotation,
        add_import=add_import,
        rationale=rationale,
    )


def replace_expression_pattern_operation(
    pattern_source: str,
    replacement_source: str,
    *,
    bound_from_source: str | None = None,
    add_import: str | None = None,
    prune_unused_imports: bool = True,
    file_paths: Iterable[str | Path] = (),
    drop_dead_del: bool = False,
    rationale: str = "",
) -> ReplaceExpressionPatternOperation:
    """Build an AST-template expression rewrite operation with optional producer scoping and import management."""

    return ReplaceExpressionPatternOperation(
        target=SourceRewriteTarget(),
        pattern_source=pattern_source,
        replacement_source=replacement_source,
        bound_from_source=bound_from_source,
        add_import=add_import,
        prune_unused_imports=prune_unused_imports,
        file_paths=tuple(_resolved_posix(item) for item in file_paths),
        drop_dead_del=drop_dead_del,
        rationale=rationale,
    )


def replace_expression_pattern(
    pattern_source: str,
    replacement_source: str,
    *,
    bound_from_source: str | None = None,
    add_import: str | None = None,
    prune_unused_imports: bool = True,
    file_paths: Iterable[str | Path] = (),
    drop_dead_del: bool = False,
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Structurally match and rewrite a Python expression pattern across selected modules."""

    return run_codemod(
        replace_expression_pattern_operation(
            pattern_source,
            replacement_source,
            bound_from_source=bound_from_source,
            add_import=add_import,
            prune_unused_imports=prune_unused_imports,
            file_paths=file_paths,
            drop_dead_del=drop_dead_del,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def introduce_parameter_object_operation(
    target_path: str | Path,
    function_name: str,
    class_name: str,
    *,
    method_name: str = "build",
    base_class: str | None = None,
    consumer_expression: str | None = None,
    add_import: str | None = None,
    consumer_import: str | None = None,
    frozen: bool = True,
    parameters: Iterable[str] = (),
    rationale: str = "",
) -> IntroduceParameterObjectOperation:
    """Build an operation converting a free function into a dataclass parameter object + method."""

    return IntroduceParameterObjectOperation(
        target=_qualified_rewrite_target(target_path, function_name),
        class_name=class_name,
        method_name=method_name,
        base_class=base_class,
        consumer_expression=consumer_expression,
        add_import=add_import,
        consumer_import=consumer_import,
        frozen=frozen,
        parameters=tuple(dict.fromkeys(parameters)),
        rationale=rationale,
    )


def introduce_parameter_object(
    target_path: str | Path,
    function_name: str,
    class_name: str,
    *,
    method_name: str = "build",
    base_class: str | None = None,
    consumer_expression: str | None = None,
    add_import: str | None = None,
    consumer_import: str | None = None,
    frozen: bool = True,
    parameters: Iterable[str] = (),
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Convert a free function into a dataclass parameter object, delete it with zero shims,
    and rewrite every proved caller and import across the repository."""

    return run_codemod(
        introduce_parameter_object_operation(
            target_path,
            function_name,
            class_name,
            method_name=method_name,
            base_class=base_class,
            consumer_expression=consumer_expression,
            add_import=add_import,
            consumer_import=consumer_import,
            frozen=frozen,
            parameters=parameters,
        ),
        paths=paths,
        apply=apply,
        include_tests=include_tests,
        auto_context=auto_context,
        context_roots=context_roots,
        exclude_paths=exclude_paths,
        snapshot=snapshot,
    )


def _split_symbol_list(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values:
        return ()
    names: list[str] = []
    for raw in values:
        for item in raw.split(","):
            stripped = item.strip()
            if stripped:
                names.append(stripped)
    return tuple(dict.fromkeys(names))


def _execution_result(
    snapshot: CodemodSourceSnapshot,
    sequence: CodemodPlanSequence,
    simulation: CodemodPlanSequenceSimulation,
    *,
    apply: bool,
    skipped_steps: tuple[SkippedCodemodStep, ...] = (),
    internal_errors: tuple[SkippedCodemodStep, ...] = (),
    waves_executed: int = 0,
    rounds_executed: int = 0,
    budget_exhausted: bool = False,
    remaining_step_count: int = 0,
) -> CodemodExecutionResult:
    result = CodemodExecutionResult(
        snapshot=snapshot,
        sequence=sequence,
        simulation=simulation,
        applied=False,
        written_paths=(),
        skipped_steps=skipped_steps,
        internal_errors=internal_errors,
        waves_executed=waves_executed,
        rounds_executed=rounds_executed,
        budget_exhausted=budget_exhausted,
        remaining_step_count=remaining_step_count,
    )
    return result.publish() if apply else result


@dataclass(frozen=True)
class _CodemodCliExecution:
    operations: tuple[RefactorRecipeOperation, ...]
    result: CodemodExecutionResult
    skipped_steps: tuple[SkippedCodemodStep, ...] = ()
    internal_errors: tuple[SkippedCodemodStep, ...] = ()
    string_outcome: StringRewriteOutcome = field(default_factory=StringRewriteOutcome)

    @cached_property
    def write_paths(self) -> tuple[str, ...]:
        return tuple(sorted({*self.result.write_paths, *self.string_outcome.rewritten_files}))

    @cached_property
    def modified_file_paths(self) -> tuple[str, ...]:
        excluded = frozenset((*self.result.created_file_paths, *self.result.deleted_file_paths))
        return tuple(path for path in self.write_paths if path not in excluded)

    @property
    def written_paths(self) -> tuple[str, ...]:
        return self.write_paths if self.result.applied else ()

    @cached_property
    def before_sources(self) -> Mapping[str, str]:
        native = self.result.snapshot.sources_by_file_path
        strings = self.string_outcome.before_sources
        created = frozenset(self.result.created_file_paths)
        return {path: native[path] if path in native else strings[path]
                for path in self.write_paths if path not in created}

    @cached_property
    def after_sources(self) -> Mapping[str, str]:
        native = self.result.simulation.simulation.rewritten_sources
        strings = self.string_outcome.rewritten_sources
        deleted = frozenset(self.result.deleted_file_paths)
        return {path: strings[path] if path in strings else native[path]
                for path in self.write_paths if path not in deleted}

    @cached_property
    def unified_diff(self) -> str:
        before = self.before_sources
        after = self.after_sources
        return "".join(
            line for path in self.write_paths
            for line in difflib.unified_diff(
                before[path].splitlines(keepends=True) if path in before else (),
                after[path].splitlines(keepends=True) if path in after else (),
                fromfile=path, tofile=path,
            )
        )

    @cached_property
    def net_loc_delta(self) -> int:
        return _diff_net_loc_delta(self.unified_diff)

    def publish(self) -> _CodemodCliExecution:
        result = self.result.publish()
        self.string_outcome.publish()
        return replace(self, result=result)


@singledispatch
def _base_root_name(base: ast.expr) -> str | None:
    """Return the root identifier of a class base expression, or None if complex."""
    del base
    return None


@_base_root_name.register
def _(base: ast.Name) -> str | None:
    return base.id


@_base_root_name.register
def _(base: ast.Attribute) -> str | None:
    return _base_root_name(base.value)


@_base_root_name.register
def _(base: ast.Subscript) -> str | None:
    return _base_root_name(base.value)


class _ClassBaseTouchVisitor(ast.NodeVisitor):
    def __init__(self, added_names: frozenset[str]) -> None:
        self._added_names = added_names
        self.touched = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.touched:
            return
        for base in node.bases:
            root_name = _base_root_name(base)
            if root_name is None or root_name in self._added_names:
                self.touched = True
                return
        self.generic_visit(node)


def _add_import_touches_class_base(
    target_files: tuple[Path, ...],
    add_import: str,
) -> bool:
    """Fail-closed check: True if `add_import` could alter any class base in `target_files`."""
    try:
        added_names, is_star = _imported_binding_names(add_import)
    except SyntaxError:
        return True
    if is_star:
        return True
    if not added_names:
        return False
    inputs = PythonModuleInputs.current()
    for path in target_files:
        try:
            tree = ast.parse(inputs.read_text(path), filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError):
            return True
        visitor = _ClassBaseTouchVisitor(added_names)
        visitor.visit(tree)
        if visitor.touched:
            return True
    return False


def _target_file_has_no_repo_importers(
    target_file: Path,
    primary_roots: tuple[str, ...],
    sibling_roots: tuple[str, ...],
) -> bool:
    """Fail-closed raw-byte check proving no other Python file in scope mentions `target_file`'s stem."""
    inputs = PythonModuleInputs.current()
    normalized_target = inputs.normalized_path(target_file)
    if not inputs.is_file(normalized_target) or normalized_target.suffix != ".py":
        return False
    if normalized_target.name == "__init__.py":
        return False
    stem = normalized_target.stem
    if not (stem.isascii() and stem.isidentifier()):
        return False
    needle = stem.encode("ascii")
    scope = AnalysisPathScope.from_requested_roots(
        tuple(Path(root) for root in primary_roots),
        tuple(Path(root) for root in sibling_roots),
        auto_context=True,
        include_tests=True,
    )
    policy = PythonSourcePathPolicy(include_tests=True)
    seen: set[Path] = set()
    for root in scope.analysis_roots:
        for candidate in inputs.paths(root, policy):
            normalized = inputs.normalized_path(candidate)
            if normalized == normalized_target or normalized in seen:
                continue
            seen.add(normalized)
            try:
                raw = inputs.read_bytes(normalized)
            except OSError:
                return False
            if needle in raw:
                return False
            if not raw.isascii():
                try:
                    if stem in unicodedata.normalize("NFKC", raw.decode("utf-8")):
                        return False
                except UnicodeDecodeError:
                    return False
    return True


class CodemodCliVerb(CodemodArguments, ABC):
    @classmethod
    def post_execution_string_outcome(
        cls,
        *,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        result: CodemodExecutionResult,
        roots: Sequence[str],
    ) -> StringRewriteOutcome:
        del args, snapshot, result, roots
        return StringRewriteOutcome()

    """One direct `nra codemod <verb>` subcommand."""

    verb_name: ClassVar[str]
    help_text: ClassVar[str]

    @classmethod
    def concrete_members(cls) -> list[type[CodemodCliVerb]]:
        verbs: list[type[CodemodCliVerb]] = []
        for sub in cls.__subclasses__():
            if not sub.__abstractmethods__:
                verbs.append(sub)
            verbs.extend(sub.concrete_members())
        return verbs

    @classmethod
    def narrow_execution_scope(
        cls,
        args: argparse.Namespace,
        primary_roots: tuple[str, ...],
        sibling_roots: tuple[str, ...],
    ) -> tuple[tuple[str, ...], bool]:
        """Return `(effective_roots, auto_context)` for admission and snapshot building."""
        del args, sibling_roots
        return primary_roots, True

    @classmethod
    def enforce_net_negative(cls, args: argparse.Namespace) -> bool:
        del args
        return False

    @classmethod
    def execute_on_snapshot(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        *,
        apply: bool,
    ) -> _CodemodCliExecution:
        path_roots = (
            tuple(Path(root) for root in args.root)
            if args.root
            else snapshot.writable_roots
        )
        with _codemod_path_roots(path_roots):
            operations = cls.build_operations(args, snapshot)
        if cls.enforce_net_negative(args):
            preview = run_codemod(operations, apply=False, snapshot=snapshot)
            net_delta = _diff_net_loc_delta(preview.unified_diff())
            if net_delta >= 0:
                raise ValueError(
                    f"transaction net LOC delta is {net_delta:+d} "
                    "(requires < 0 under --verify-net-negative)"
                )
            result = (
                _execution_result(
                    preview.snapshot,
                    preview.sequence,
                    preview.simulation,
                    apply=True,
                )
                if apply
                else preview
            )
        else:
            result = run_codemod(operations, apply=apply, snapshot=snapshot)
        return _CodemodCliExecution(operations=operations, result=result)

    @classmethod
    def emit_post_run_hints(
        cls,
        args: argparse.Namespace,
        result: CodemodExecutionResult,
        cwd: Path,
        *,
        emit: Callable[[str], object] = print,
    ) -> None:
        del args, result, cwd, emit

    @classmethod
    def materialize_stdin_argv(
        cls, argv: Sequence[str], args: argparse.Namespace
    ) -> tuple[tuple[str, ...], Path] | None:
        del argv, args
        return None

    @classmethod
    @abstractmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        raise NotImplementedError


class SingleOperationCodemodVerb(CodemodCliVerb):
    """Direct `nra codemod <verb>` subcommand backed by one recipe operation."""

    @classmethod
    @abstractmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        raise NotImplementedError

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        del snapshot
        return (cls.build_operation(args),)


class ExtractCodemodVerb(ExtractArguments, SingleOperationCodemodVerb):
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument(
            "--allow-source-module-observer",
            dest="allow_source_module_observers",
            action="append",
            default=[],
            help="Consumer file, file:line site, or dotted module name explicitly admitted to pass or store the surviving source module object itself during a partial symbol move or closure extraction. Repeatable",
        )


    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return extract_symbol_closure_operation(
            args.source,
            args.destination,
            _split_symbol_list(args.roots),
            stop_at=_split_symbol_list(args.stop),
            max_symbols=args.max_symbols,
            preserve_exports=bool(args.preserve_exports),
            prune_source_exports=not bool(args.no_prune_source_exports),
            destination_docstring=args.docstring,
            wire_package_init=bool(args.wire_package_init),
            import_destination_from_source=bool(args.import_destination_from_source),
            existing_destination_owner=bool(args.existing_destination_owner),
            extract_base_below_subclasses=bool(args.extract_base_below_subclasses),
            registration_anchors=tuple(args.registration_anchors),
            allow_source_module_observers=tuple(args.allow_source_module_observers),
        )


class _MovedModuleStringAuditMixin:
    @classmethod
    def moved_module_mapping(
        cls,
        *,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        result: CodemodExecutionResult,
        roots: Sequence[str],
    ) -> dict[str, str]:
        del args, snapshot, result, roots
        return {}

    @classmethod
    def post_execution_string_outcome(
        cls,
        *,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        result: CodemodExecutionResult,
        roots: Sequence[str],
    ) -> StringRewriteOutcome:
        deleted = result.deleted_file_paths
        if not deleted:
            return StringRewriteOutcome()
        module_map = cls.moved_module_mapping(
            args=args,
            snapshot=snapshot,
            result=result,
            roots=roots,
        )
        return rewrite_and_audit_moved_module_strings(
            module_map,
            roots=roots,
            rewritten_text_by_path=result.simulation.simulation.rewritten_sources,
            deleted_paths=frozenset(deleted),
            rewrite_strings=bool(args.rewrite_strings),
            rewrite_configs=bool(args.rewrite_configs),
            apply=result.applied,
        )


class MoveCodemodVerb(_MovedModuleStringAuditMixin, MoveArguments, SingleOperationCodemodVerb):

    @classmethod
    def moved_module_mapping(
        cls,
        *,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        result: CodemodExecutionResult,
        roots: Sequence[str],
    ) -> dict[str, str]:
        old_names = moved_module_names_for_result(snapshot, result.deleted_file_paths)
        new_name = result.simulation.final_snapshot.module_import_graph.module_name_for_file_path(
            _resolved_posix(args.destination)
        )
        return {old_name: new_name for old_name in old_names if new_name}

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return WholeModuleRelocationOperationABC.for_destination(
            target=SourceRewriteTarget(file_path=_resolved_posix(args.source)),
            destination_path=_resolved_posix(args.destination),
            allow_existing_destination=bool(args.into_existing),
        )


class MovePackageCodemodVerb(_MovedModuleStringAuditMixin, MovePackageArguments, CodemodCliVerb):

    @classmethod
    def moved_module_mapping(
        cls,
        *,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        result: CodemodExecutionResult,
        roots: Sequence[str],
    ) -> dict[str, str]:
        src_dir = Path(_resolved_posix(args.source_dir))
        dst_dir = Path(_resolved_posix(args.destination_dir))
        mapping: dict[str, str] = {}
        old_pkg = infer_module_name_for_path(src_dir, roots)
        new_pkg = infer_module_name_for_path(dst_dir, roots)
        if old_pkg and new_pkg:
            mapping[old_pkg] = new_pkg
        by_path = {
            Path(mod.file_path).resolve().as_posix(): mod.module_name
            for mod in snapshot.parsed_modules
        }
        for deleted in result.deleted_file_paths:
            deleted_path = Path(deleted).resolve()
            old_mod = by_path.get(deleted_path.as_posix())
            if not old_mod:
                continue
            try:
                rel = deleted_path.relative_to(src_dir)
            except ValueError:
                continue
            new_mod = infer_module_name_for_path(dst_dir / rel, roots)
            if new_mod:
                mapping[old_mod] = new_mod
        return mapping

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        return relocate_package_operations(
            args.source_dir,
            args.destination_dir,
            snapshot,
            allow_existing_destination=bool(args.into_existing),
        )


class DissolveCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "dissolve"
    help_text = "Dissolve a module and retarget importers to its successor/peer module(s)"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module file path to dissolve")
        parser.add_argument(
            "--successor",
            default=None,
            help="Optional successor module path (required with --into-existing)",
        )
        parser.add_argument(
            "--peer",
            action="append",
            default=[],
            help="Repeatable peer module path receiving dissolved symbols",
        )
        parser.add_argument(
            "--into-existing",
            action="store_true",
            help=(
                "Cut over a non-empty module to an already-existing --successor module "
                "(e.g. merged external submodule), verifying symbol coverage and deleting source"
            ),
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        if args.into_existing:
            if not args.successor:
                raise ValueError("--into-existing requires --successor DEST")
            if args.peer:
                raise ValueError("--into-existing cannot be combined with --peer")
            return cutover_module_operation(args.source, args.successor)
        return dissolve_module_operation(
            args.source,
            successor_path=args.successor,
            peer_paths=tuple(args.peer),
        )


class DeleteUnusedDeclarationCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "delete-unused-declaration"
    help_text = (
        "Delete an unreferenced top-level declaration (including decorated dataclasses) "
        "after verifying zero indexed references and no registration side effects"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file containing the unused declaration")
        parser.add_argument("target_symbol", help="Top-level class, function, or symbol name to delete")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return delete_unused_declaration_operation(args.target_file, args.target_symbol)


class DeleteDeadModuleCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "delete-dead-module"
    help_text = (
        "Delete an unreached dead module (with or without dead declarations), "
        "refusing entry points, scripts, tests, package walks, and cross-repo consumers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Dead Python module file path to delete")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return delete_dead_module_operation(args.source)


class InlineThinModuleCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "inline-thin-module"
    help_text = (
        "Atomically inline a thin module into its sole importer (or --into DEST), "
        "carry needed imports, redirect any other consumers, and delete the source file"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Thin Python module file path to inline and delete")
        parser.add_argument(
            "--into",
            default=None,
            help="Optional destination module path (defaults to the sole scanned importer)",
        )
        parser.add_argument(
            "--allow-internal",
            action="store_true",
            help=(
                "Allow inlining modules under [tool.nominal-refactor-advisor] public-modules "
                "prefixes when cross-repo callers are verified via --with (console/gui/manifest "
                "entry points remain protected)"
            ),
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return inline_thin_module_operation(
            args.source,
            destination_path=args.into,
            allow_internal=bool(args.allow_internal),
        )


class PruneUnusedImportsCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "prune-unused-imports"
    help_text = (
        "Remove provably unused top-level imports in a module while preserving "
        "__all__, explicit X as X re-exports, # noqa lines, and cross-module imports"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Python module file path to prune")
        parser.add_argument(
            "--names",
            action="append",
            default=[],
            help="Optional comma-separated or repeatable bound names to consider pruning",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return prune_unused_imports_operation(
            args.source,
            candidate_names=_split_symbol_list(args.names),
        )

    @classmethod
    def emit_post_run_hints(
        cls,
        args: argparse.Namespace,
        result: CodemodExecutionResult,
        cwd: Path,
        *,
        emit: Callable[[str], object] = print,
    ) -> None:
        resolved = result.snapshot.resolve_source_paths((args.source,))
        if not resolved:
            return
        source_path = next(iter(resolved))
        blocked = reexport_blocked_unused_imports(
            result.snapshot,
            source_path,
            candidate_names=_split_symbol_list(args.names),
        )
        if not blocked:
            return
        names_arg = ",".join(blocked)
        rel_source = _relative_display(source_path, cwd)
        emit(
            f"HINT: kept re-exported unused import(s) {', '.join(blocked)} "
            f"(imported by downstream consumers); retarget with: "
            f"nra codemod retarget-reexports {rel_source} --names {names_arg}"
        )


class ExtractPredicateCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "extract-predicate"
    help_text = (
        "Extract a repeated boolean predicate across sibling methods on one class "
        "into one named class-local helper preserving argument bindings and short-circuit order"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Python module file path containing the class")
        parser.add_argument("class_name", help="Class name or dotted qualname")
        parser.add_argument("predicate", help="Python boolean predicate expression to extract")
        parser.add_argument("helper_name", help="Name of the new class-local predicate helper")
        parser.add_argument(
            "--methods",
            action="append",
            default=[],
            help="Optional comma-separated or repeatable sibling method names to rewrite",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return extract_predicate_operation(
            args.source,
            args.class_name,
            args.predicate,
            args.helper_name,
            method_names=_split_symbol_list(args.methods),
        )


class ExtractPredicateToOwnerCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "extract-predicate-to-owner"
    help_text = (
        "Move a foreign-receiver boolean predicate onto its proved declared owner class, "
        "preserving short-circuit order and rewriting the consumer atomically"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Python module file path containing the consumer expression")
        parser.add_argument(
            "owner",
            help="Declared owner class (module-qualified e.g. pkg.mod.Cls or unique bare class name)",
        )
        parser.add_argument("predicate", help="Python boolean predicate expression to move onto the owner")
        parser.add_argument("method_name", help="Name of the new boolean method to declare on the owner class")
        parser.add_argument(
            "--receiver",
            default=None,
            help="Optional receiver variable name in the predicate (inferred from proved owner binding if omitted)",
        )
        parser.add_argument(
            "--symbol",
            action="append",
            default=[],
            help="Optional comma-separated or repeatable consumer function or Class.method qualnames to rewrite",
        )
        parser.add_argument(
            "--owner-file",
            default=None,
            help="Optional explicit file path declaring the owner class",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return extract_predicate_to_owner_operation(
            args.source,
            args.owner,
            args.predicate,
            args.method_name,
            receiver_name=args.receiver,
            consumer_symbols=_split_symbol_list(args.symbol),
            owner_file_path=args.owner_file,
        )


def _parse_line_span_arg(raw: str) -> tuple[int, int]:
    text = raw.strip()
    if "-" in text:
        start_s, end_s = text.split("-", 1)
    elif ":" in text:
        start_s, end_s = text.split(":", 1)
    else:
        start_s = end_s = text
    try:
        start_line = int(start_s.strip())
        end_line = int(end_s.strip())
    except ValueError as exc:
        raise ValueError(f"invalid --lines span {raw!r}; expected START-END") from exc
    return start_line, end_line


class ExtractMethodCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "extract-method"
    help_text = (
        "Extract a bounded contiguous statement span from a method or function into a "
        "named helper with automatic free-variable binding and live-out return handling"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Python module file path containing the method/function")
        parser.add_argument(
            "symbol",
            help="Target symbol (`Class.method`, `Outer.Inner.method`, or module-level `func`)",
        )
        parser.add_argument("helper_name", help="Name of the extracted helper method or function")
        parser.add_argument(
            "--lines",
            required=True,
            help="Inclusive 1-based line span of statements to extract (e.g. 650-657)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        symbol = str(args.symbol).strip()
        if "." in symbol:
            owner_qualname, method_name = symbol.rsplit(".", 1)
        else:
            owner_qualname, method_name = "", symbol
        start_line, end_line = _parse_line_span_arg(str(args.lines))
        return extract_method_operation(
            args.source,
            owner_qualname,
            method_name,
            start_line,
            end_line,
            args.helper_name,
        )


class RequalifyModuleImportsCodemodVerb(SingleOperationCodemodVerb):
    verb_name = RequalifyModuleImportsOperation.operation_key().replace("_", "-")
    help_text = "Requalify an import namespace to its explicitly chosen current provider, keeping aliases and import timing"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Canonical provider Python module file")
        parser.add_argument(
            "--from",
            dest="source_namespace",
            required=True,
            help="Absolute import namespace to correct; this declares the intended provider cutover",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return requalify_module_imports_operation(
            args.source,
            source_namespace=args.source_namespace,
        )


class RetargetReexportsCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "retarget-reexports"
    help_text = (
        "Retarget consumers importing re-exported names from a live module directly "
        "to their actual declaring owner (splitting mixed imports) and prune unused "
        "re-exports in the source module"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "source",
            help="Live Python module file path whose re-exported names should be retargeted",
        )
        parser.add_argument(
            "--names",
            action="append",
            default=[],
            help="Optional comma-separated or repeatable re-exported names to retarget (default: all in-repo re-exports)",
        )
        parser.add_argument(
            "--to",
            dest="destination_owner",
            default=None,
            help=(
                "Optional declaring owner for already-broken imports "
                "(`pkg.mod`, `pkg.mod:Symbol`, `pkg.mod.Symbol`, or `file.py[:Symbol]`)"
            ),
        )
        parser.add_argument(
            "--keep-source-imports",
            action="store_true",
            default=False,
            help="Keep now-unused re-exported imports in the source module instead of pruning them",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return retarget_reexports_operation(
            args.source,
            candidate_names=_split_symbol_list(args.names),
            prune_source=not bool(args.keep_source_imports),
            destination_owner=args.destination_owner,
        )


class HoistBaseCodemodVerb(HoistBaseArguments, SingleOperationCodemodVerb):

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return hoist_shared_base_operation(
            args.target_file,
            args.target_class,
            args.base_file,
            args.base_class,
            prepend=bool(args.prepend),
        )


class RebaseClassCodemodVerb(CodemodCliVerb):

    verb_name = "rebase-class"
    help_text = "Replace one base of a class with another class (scanned or installed), proving C3 and member owners, wiring the import and pruning the old one"
    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        return (
            rebase_class_operation(args.target, args.old_base, args.new_base, snapshot=snapshot),
        )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Class to rebase: `file.py:Class` or `pkg.mod:Class`")
        parser.add_argument("--from", dest="old_base", required=True, help="The base to replace: `pkg.mod:Base`, `pkg.mod.Base` or `file.py:Base`")
        parser.add_argument("--to", dest="new_base", required=True, help="The base to put in its place: `pkg.mod:Base`, `pkg.mod.Base` or `file.py:Base`")


class ReorderShadowedBasesCodemodVerb(CodemodCliVerb):

    verb_name = "reorder-shadowed-bases"
    help_text = "Move a shadowed sibling mixin ahead of a shadowing no-op base in a class header, proving C3 and non-stub member preservation"

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        return (
            ReorderShadowedBasesOperation(
                target=_resolve_class_spec(args.target, snapshot),
                shadowing_base=_qualified_class_name(args.shadowing_base, snapshot),
                shadowed_mixin=_qualified_class_name(args.shadowed_mixin, snapshot),
                method_name=args.method,
            ),
        )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Class whose bases to reorder: `file.py:Class` or `pkg.mod:Class`")
        parser.add_argument("--base", dest="shadowing_base", required=True, help="Shadowing no-op base class")
        parser.add_argument("--mixin", dest="shadowed_mixin", required=True, help="Shadowed sibling mixin to move ahead")
        parser.add_argument("--method", required=True, help="Shadowed method name")


class AdoptMixinCodemodVerb(AdoptMixinArguments, CodemodCliVerb):

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        raw_targets: list[str] = []
        for item in args.targets:
            for part in item.split(","):
                stripped = part.strip()
                if stripped:
                    raw_targets.append(stripped)
        return (
            adopt_mixin_operation(
                args.base,
                raw_targets,
                drop_methods=_split_symbol_list(args.drop_methods),
                replace_methods=_split_symbol_list(args.replace_methods),
                snapshot=snapshot,
            ),
        )


def _resolve_class_reference(spec: str, snapshot: CodemodSourceSnapshot) -> SourceRewriteTarget:
    """`file.py:Class`, `pkg.mod:Class`, `pkg.mod.Class`, or a bare class name
    only one scanned class bears; an ambiguous name refuses naming each class."""

    if ":" in spec:
        return _resolve_class_spec(spec, snapshot)
    class_index = snapshot.class_overlap_verdicts.class_index
    symbols = (
        (spec,)
        if spec in class_index.classes_by_symbol
        else class_index.symbols_by_simple_name.get(spec, ())
    )
    if len(symbols) != 1:
        raise ValueError(
            f"{spec!r} names {len(symbols)} scanned classes"
            + (f" ({', '.join(symbols)})" if symbols else "")
            + ": pass it as `path/to/file.py:Class` or `pkg.mod:Class`"
        )
    return source_rewrite_target(class_index.classes_by_symbol[symbols[0]])


@dataclass(frozen=True)
class NewClassDestination:
    """`--to FILE:Class`: the module a new class is declared in, an existing
    scanned module or a new one beside its package's `__init__.py`."""

    file_path: str
    class_name: str

    @classmethod
    def parsed(cls, spec: str) -> NewClassDestination:
        location, _, class_name = (part.strip() for part in spec.rpartition(":"))
        if not location or not class_name.isidentifier():
            raise ValueError(f"Expected --to path/to/file.py:ClassName; got {spec!r}")
        return cls(_resolved_posix(location), class_name)

    def module_name(self, snapshot: CodemodSourceSnapshot) -> str:
        graph = snapshot.module_import_graph
        if self.file_path in snapshot.sources_by_file_path:
            return graph.required_module_name_for_file_path(self.file_path)
        package_init = (Path(self.file_path).parent / "__init__.py").as_posix()
        if package_init not in snapshot.sources_by_file_path:
            raise ValueError(
                f"{self.file_path} would be a new module, but {Path(package_init).parent} "
                "is no scanned package with an `__init__.py` to create it in"
            )
        return f"{graph.required_module_name_for_file_path(package_init)}.{Path(self.file_path).stem}"


class ExtractMixinCodemodVerb(ExtractMixinArguments, CodemodCliVerb):

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        sources = tuple(
            _resolve_class_reference(spec, snapshot) for spec in _split_symbol_list(args.sources)
        )
        if not sources:
            raise ValueError("extract-mixin needs at least one --from class")
        destination = NewClassDestination.parsed(args.destination)
        home_module = destination.module_name(snapshot)
        anchor_module = snapshot.module_import_graph.required_module_name_for_file_path(
            ResolvedClassTarget.from_rewrite_target(snapshot, sources[0]).file_path
        )
        members = _split_symbol_list(args.members)
        return (
            ExtractMixinOperation.from_sources(
                sources=sources,
                member_names=members,
                mixin_name=destination.class_name,
                docstring=args.doc or f"Own the {', '.join(members)} declarations.",
                home_module=None if home_module == anchor_module else home_module,
                kwargify_callers=bool(args.kwargify_callers),
                partial=bool(args.partial),
            ),
        )


class KwargifyCallersCodemodVerb(CodemodCliVerb):
    verb_name = "kwargify-callers"
    help_text = "Rewrite positional constructions of one or more classes to explicit keyword arguments using resolved parameter order, refusing *args, extra positional args, or bare generators"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "targets",
            nargs="+",
            help="One or more classes whose positional constructions should be rewritten to keyword arguments (`Class`, `file.py:Class`, `pkg.mod:Class`, or `pkg.mod.Class`)",
        )

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        resolved = tuple(
            dict.fromkeys(
                _resolve_class_reference(spec, snapshot)
                for spec in _split_symbol_list(args.targets)
            )
        )
        if not resolved:
            raise ValueError("kwargify-callers needs at least one target class")
        if len(resolved) == 1:
            return (KeywordizeConstructionOperation(target=resolved[0]),)
        operations = tuple(
            KeywordizeConstructionOperation(target=target)
            for target in resolved
            if ConstructionKeywording(
                snapshot, OverlapClass.require(snapshot, target)
            ).constructions
        )
        if not operations:
            names = ", ".join(target.qualname or str(target.file_path) for target in resolved)
            raise ValueError(f"None of `{names}` are built by position")
        return operations


def _class_symbol(spec: str, snapshot: CodemodSourceSnapshot) -> str:
    """A base's qualified name: `pkg.mod.Class` as written (an installed class
    included), else resolved as `_resolve_class_reference` resolves it."""

    if "." in spec and ":" not in spec:
        return spec
    return ResolvedClassTarget.from_rewrite_target(
        snapshot, _resolve_class_reference(spec, snapshot)
    ).required_symbol(snapshot)


class ComposeBasesCodemodVerb(ComposeBasesArguments, CodemodCliVerb):

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        sources = tuple(
            _resolve_class_reference(spec, snapshot) for spec in _split_symbol_list(args.sources)
        )
        destination = NewClassDestination.parsed(args.destination)
        bases = tuple(_class_symbol(spec, snapshot) for spec in _split_symbol_list(args.bases))
        return (
            ComposeBasesOperation(
                target=sources[0],
                sources=sources,
                bases=bases,
                composite_name=destination.class_name,
                docstring=args.doc
                or "Composes " + ", ".join(base.rpartition(".")[2] for base in bases) + ".",
                home_module=destination.module_name(snapshot),
                partial=bool(args.partial),
            ),
        )


class RenameCodemodVerb(CodemodCliVerb):
    verb_name = "rename"
    help_text = (
        "Rename a module-level class, function or assignment, rewriting every import "
        "and use across all --root trees (submodules included)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the name")
        parser.add_argument("name", help="The top-level name to rename")
        parser.add_argument("new_name", help="Its new name")

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        return (rename_top_level_operation(args.target_file, args.name, args.new_name, snapshot=snapshot),)


class DropRestatedBasesCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "drop-restated-bases"
    help_text = (
        "Drop bases already supplied by another base of the class (preserving decorators "
        "and class keywords like registry_key=...) and prune obsolete imports"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class")
        parser.add_argument("target_class", help="Class name whose redundant bases to drop")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return drop_restated_bases_operation(args.target_file, args.target_class)


class CollapseMixinCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-mixin"
    help_text = (
        "Fold a single-consumer mixin back into its sole concrete owner class and delete "
        "the mixin (refuses if >1 concrete subclasses; never creates a pass-through facade)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the single-consumer mixin")
        parser.add_argument("target_class", help="Qualname of the single-consumer mixin to collapse")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return CollapseSingleConsumerMixinOperation(target=_qualified_rewrite_target(args.target_file, args.target_class))


class CollapseNamespaceClassCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-namespace-class"
    help_text = (
        "Collapse a stateless namespace-bag class (only @staticmethod/@classmethod/stateless "
        "methods and constants, zero instance state) into module-level functions and rewrite callers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the stateless namespace class")
        parser.add_argument("target_class", help="Top-level class name to un-nest into module functions")
        parser.add_argument(
            "--prefix",
            default=None,
            help="Optional explicit snake_case prefix for un-nested top-level names",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return CollapseNamespaceClassOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class),
            prefix=args.prefix,
        )


class CollapseConverterChainCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-converter-chain"
    help_text = (
        "Collapse hand-copied dataclass converter chains (`Target(a=src.a, b=src.b, c=src.c, ...)`) "
        "into projection that preserves the declared target constructor"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file containing the converter function/method")
        parser.add_argument(
            "target_symbol",
            nargs="?",
            default="",
            help="Qualname of the converter function or `Class.method` (optional if `--line` is given)",
        )
        parser.add_argument(
            "--min-fields",
            type=int,
            default=3,
            help="Minimum verbatim copied fields required to collapse a call (default: 3)",
        )
        parser.add_argument(
            "--projector",
            default=None,
            help="Optional constructor projector (target, source, **overrides) as `module.path:function_name`",
        )
        parser.add_argument(
            "--line",
            type=int,
            default=None,
            help="Optional specific call line number inside `target_file`",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        raw_file = str(args.target_file)
        call_line = args.line
        if call_line is None and not Path(raw_file).exists():
            stem, _sep, line_part = raw_file.rpartition(":")
            if stem and line_part.isdigit():
                raw_file = stem
                call_line = int(line_part)
        target = (
            _qualified_rewrite_target(raw_file, args.target_symbol)
            if args.target_symbol
            else SourceRewriteTarget(file_path=str(Path(raw_file).resolve()))
        )
        return CollapseConverterChainOperation(
            target=target,
            min_copied_fields=max(int(args.min_fields), 2),
            projector=args.projector,
            call_line=call_line,
        )


class CollapsePhantomAbcCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-phantom-abc"
    help_text = (
        "Collapse a dead, single-implementer, or 0-subclass typing-only ABC/Protocol husk: "
        "rewrite annotations to the sole implementer (or Any/object), unwrap cast(Husk, x) -> x, "
        "and delete the husk and any emptied module"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the phantom ABC or Protocol")
        parser.add_argument("target_class", help="Qualname of the phantom ABC or Protocol to collapse")
        parser.add_argument(
            "--into",
            default=None,
            help="Optional explicit replacement owner as FILE:Class",
        )
        parser.add_argument(
            "--fallback",
            choices=("none", "object", "Any"),
            default="none",
            help="Replacement type for 0-subclass typing-only handles (default: none — dead or concrete owner only; never silently emit Any)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        replacement_path: str | None = None
        replacement_class: str | None = None
        if args.into:
            replacement_path, replacement_class = args.into.rsplit(":", 1)
        fallback = None if args.fallback == "none" else args.fallback
        return collapse_phantom_abc_operation(
            args.target_file,
            args.target_class,
            replacement_path=replacement_path,
            replacement_class=replacement_class,
            fallback_type=fallback,
        )


class CollapseSingleCallerWrapperCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-single-caller-wrapper"
    help_text = (
        "Collapse a single-caller delegate/stage/helper wrapper class onto its sole owning "
        "class or into top-level module functions and delete the wrapper class (Paper 1 Thm 4.6)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the single-caller wrapper class")
        parser.add_argument("target_class", help="Qualname of the single-caller wrapper class to collapse")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return CollapseSingleCallerWrapperOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class)
        )


class CollapseWrapperTowerCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-wrapper-tower"
    help_text = (
        "Collapse a compound-named single-inheritance forwarding wrapper tower into one flat "
        "multiple-inheritance class and delete intermediate wrappers (Paper 1 Fig. 10, Thm 4.6)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the leaf class of the wrapper tower")
        parser.add_argument("target_class", help="Qualname of the leaf class to flatten onto its orthogonal providers")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return CollapseWrapperTowerOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class)
        )


class CollapseShadowEnumStrategyCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-shadow-enum-strategy"
    help_text = (
        "Fold a stateless shadow-enum strategy hierarchy directly onto its mirrored Enum, "
        "rewrite lookup callers, and delete the shadow classes (IMPL-2 / P166)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the shadow-enum strategy base class")
        parser.add_argument("target_class", help="Qualname of the shadow-enum strategy base class to collapse")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return CollapseShadowEnumStrategyOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class)
        )


class CollapseHollowToEnumCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-hollow-to-enum"
    help_text = (
        "Collapse a stateless hollow subclass hierarchy into a single Enum owner, "
        "rewriting all references and deleting the hollow leaf classes (P158)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the hollow hierarchy base class")
        parser.add_argument("target_class", help="Qualname of the base class to collapse into an Enum")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return CollapseHollowHierarchyToEnumOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class)
        )


class CollapseStatefulLeavesToEnumCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-stateful-leaves-to-enum"
    help_text = (
        "Collapse stateful thin-leaf dataclasses into one parameterized owner + Enum tag, "
        "rewriting Union annotations, constructors, isinstance, and match sites"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the base class")
        parser.add_argument("target_class", help="Qualname of the base class to parameterize")
        parser.add_argument(
            "--targets",
            nargs="*",
            default=[],
            help="Optional explicit subset of `file:Class` thin leaf targets to collapse",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        subclasses = tuple(
            _qualified_rewrite_target(spec.rsplit(":", 1)[0], spec.rsplit(":", 1)[1])
            for spec in (args.targets or ())
        )
        return CollapseStatefulLeavesToEnumOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class),
            subclasses=subclasses,
        )


class PushEnumSwitchCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "push-enum-switch"
    help_text = (
        "Push an external enum switch (if/elif/match/dict facade) onto a @property or "
        "method directly on its owning Enum class (IMPL-2)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("enum_file", help="Python file declaring the owning Enum class")
        parser.add_argument("enum_class", help="Qualname of the owning Enum class")
        parser.add_argument("consumer_file", help="Python file containing the external switch or dict facade")
        parser.add_argument("switch_line", type=int, help="1-based start line of the switch statement or dict declaration")
        parser.add_argument(
            "--method",
            default="",
            help="Optional property/method name to create on the Enum owner (auto-derived if omitted)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return PushEnumSwitchToOwnerOperation(
            target=_qualified_rewrite_target(args.enum_file, args.enum_class),
            consumer_file_path=_resolved_posix(args.consumer_file),
            switch_line=args.switch_line,
            method_name=args.method,
        )



class PushTypeTestDispatchCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "push-type-switch"
    help_text = (
        "Push an external isinstance/type-test switch (IMPL-3) onto polymorphic methods "
        "on its tested class family"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("consumer_file", help="Python file containing the type-test switch")
        parser.add_argument("scope_qualname", help="Qualname of the enclosing function or method")
        parser.add_argument("switch_line", type=int, help="1-based start line of the isinstance/type-test switch")
        parser.add_argument(
            "--base",
            default="",
            help="Optional FILE:Class owning base class (auto-inferred from shared ancestor if omitted)",
        )
        parser.add_argument(
            "--method",
            default="",
            help="Optional method name to create or reuse on the class family (auto-derived if omitted)",
        )
        parser.add_argument(
            "--docstring",
            default="",
            help="Optional one-line docstring for the newly created family method",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        base_file_path = ""
        base_qualname = ""
        if args.base:
            if ":" not in args.base:
                raise ValueError(f"--base must be FILE:Class, got {args.base!r}")
            raw_file, raw_cls = args.base.rsplit(":", 1)
            base_file_path = str(Path(raw_file).resolve())
            base_qualname = raw_cls
        return PushInferredTypeTestDispatchOperation(
            target=_qualified_rewrite_target(args.consumer_file, args.scope_qualname),
            test_line=args.switch_line,
            base_file_path=base_file_path,
            base_qualname=base_qualname,
            method_name=args.method,
            docstring=args.docstring,
        )

class CollapseHollowSubclassesCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "collapse-hollow-subclasses"
    help_text = (
        "Collapse hollow config-only (or single constant-getter) leaf subclasses into "
        "parameterized Base(...) calls and delete the hollow subclasses (P158)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the base class")
        parser.add_argument("target_class", help="Qualname of the base class")
        parser.add_argument(
            "--targets",
            nargs="+",
            default=(),
            help="Optional FILE:Class pairs to collapse (omit to auto-discover all hollow leaf subclasses)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        sub_targets = tuple(
            _qualified_rewrite_target(spec.rsplit(":", 1)[0], spec.rsplit(":", 1)[1])
            for spec in args.targets
        )
        return CollapseHollowSubclassesOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_class),
            subclasses=sub_targets,
        )


class MergeParallelClassesCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "merge-parallel-classes"
    help_text = (
        "Merge one or more structurally parallel/duplicate sibling classes (same or cross-file) "
        "onto one canonical owner class, rewriting all call sites, annotations, and imports"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--keep",
            required=True,
            help="Canonical class to keep, as FILE:Class",
        )
        parser.add_argument(
            "--drop",
            nargs="+",
            required=True,
            help="One or more duplicate classes to drop and merge into --keep, as FILE:Class",
        )
        parser.add_argument(
            "--replace-boundary",
            action="append",
            default=[],
            help=(
                "Retire a producer/decoder boundary function and retarget callers to a "
                "canonical replacement, as BOUNDARY_FILE:func=REPLACEMENT_FILE:target"
            ),
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        keep_file, keep_cls = args.keep.rsplit(":", 1)
        dup_targets = tuple(
            _qualified_rewrite_target(spec.rsplit(":", 1)[0], spec.rsplit(":", 1)[1])
            for spec in args.drop
        )
        boundary_replacements: list[ParallelBoundaryReplacement] = []
        for raw_spec in args.replace_boundary:
            if "=" not in raw_spec:
                raise NeedsInput(
                    f"Invalid `--replace-boundary` value `{raw_spec}`; expected "
                    "BOUNDARY_FILE:func=REPLACEMENT_FILE:target.",
                    NeededInput.OPERATION,
                )
            lhs, rhs = raw_spec.split("=", 1)
            b_file, b_sym = lhs.rsplit(":", 1)
            r_file, r_sym = rhs.rsplit(":", 1)
            boundary_replacements.append(
                ParallelBoundaryReplacement(
                    boundary=_qualified_rewrite_target(b_file, b_sym),
                    replacement=_qualified_rewrite_target(r_file, r_sym),
                )
            )
        return MergeParallelClassesOperation(
            target=_qualified_rewrite_target(keep_file, keep_cls),
            duplicates=dup_targets,
            boundary_replacements=tuple(boundary_replacements),
        )


class PromoteGuardedImportCodemodVerb(CodemodCliVerb):
    verb_name = "promote-guarded-import"
    help_text = (
        "Turn a module's `if TYPE_CHECKING:` imports into runtime imports when no import "
        "cycle forms; otherwise name each cycle"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file whose guarded imports to promote")

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        return promote_guarded_import_operations(args.target_file, snapshot)

    @classmethod
    def narrow_execution_scope(
        cls,
        args: argparse.Namespace,
        primary_roots: tuple[str, ...],
        sibling_roots: tuple[str, ...],
    ) -> tuple[tuple[str, ...], bool]:
        target = Path(_resolved_posix(args.target_file))
        if _target_file_has_no_repo_importers(target, primary_roots, sibling_roots):
            return (str(target),), False
        return primary_roots, True


class PromoteLocalImportsCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "promote-local-imports"
    help_text = (
        "Promote unconditional function-local imports (in-repo cycle-checked or external) "
        "to module top"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file whose unconditional local imports to promote")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return PromoteLocalImportsOperation(
            target=SourceRewriteTarget(file_path=args.target_file),
        )


class NormalizeRelativeImportsCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "normalize-relative-imports"
    help_text = "Rewrite all relative `from .foo import ...` statements in one file to absolute imports"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file whose relative imports to normalize")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return NormalizeRelativeImportsOperation(
            target=SourceRewriteTarget(file_path=args.target_file),
        )


class RequireParamCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "require-param"
    help_text = (
        "Make a `= None` parameter required: drop the default and `| None`, keep only the "
        "present branch of its None guards, and prove every caller passes a value"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the function")
        parser.add_argument("function", help="Qualname of the function or method (`Class.method`)")
        parser.add_argument("parameter_name", help="The parameter to require")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return require_param_operation(args.target_file, args.function, args.parameter_name)


class FoldKeywordsCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "fold-kwargs"
    help_text = (
        "Fold the `field=source.field` keywords every construction copies into one "
        "`Class.from_<source>(source)` factory; other keywords go through `replace`"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class")
        parser.add_argument("target_class", help="Qualname of the class being constructed")
        parser.add_argument("--from", dest="source_name", required=True, help="The variable the bundle reads (e.g. reading)")
        parser.add_argument("--factory", dest="factory_name", default="", help="Factory name (default from_<source>)")
        parser.add_argument(
            "--source-type",
            dest="source_type",
            default="",
            help="Qualified class of the source to fold when it differs between constructions (e.g. pkg.mod.Reading)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return fold_keywords_operation(
            args.target_file,
            args.target_class,
            args.source_name,
            factory_name=args.factory_name,
            source_type=args.source_type,
        )


class BindLeadingArgCodemodVerb(BindLeadingArgArguments, SingleOperationCodemodVerb):

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return bind_leading_arg_operation(args.target_file, args.target_class, args.parameter)


class ClosureToOwnerCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "closure-to-owner"
    help_text = (
        "Declare the class a function's nested closures share (IMPL-8): the locals they read and "
        "rebind become its attributes, the closures its methods, built once and called through"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the enclosing function")
        parser.add_argument("target_qualname", help="Class.method or function holding the closures")
        parser.add_argument("--closures", required=True, help="Comma-separated closure names to carve")
        parser.add_argument("--owner", required=True, help="Name of the class to declare")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return ClosureToOwnerOperation(
            target=_qualified_rewrite_target(args.target_file, args.target_qualname),
            closures=tuple(name.strip() for name in args.closures.split(",") if name.strip()),
            owner=args.owner,
        )


class MergeFactPairCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "merge-fact-pair"
    help_text = (
        "State a strict getter and its lenient view (the value, or a sentinel when unknown) as one "
        "fact: a Known/Unknown state family, one method returning it, `h.lenient(x)` -> `h.new(x).view()`"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the family base")
        parser.add_argument("target_class", help="Qualname of the family base")
        parser.add_argument("strict", help="The getter that returns the fact or raises")
        parser.add_argument("lenient", help="The view returning the fact's value or a sentinel")
        parser.add_argument("new_name", help="The fact's method name; its state family is its PascalCase")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return merge_fact_pair_operation(
            args.target_file, args.target_class, args.strict, args.lenient, args.new_name
        )


class MergeTwinsCodemodVerb(CodemodCliVerb):
    verb_name = "merge-twins"
    help_text = (
        "Merge two classes of one module with the same bases, decorators, keywords and "
        "members into one: delete one, rebase its subclasses and point every read, import "
        "and export at the other; refuses, naming the site, when a use tells them apart "
        "beyond isinstance"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring both classes")
        parser.add_argument("first", help="One twin")
        parser.add_argument("second", help="The other twin")
        parser.add_argument(
            "--keep",
            default="",
            help="The twin to keep; by default the one more reads name, the earlier on a tie",
        )
        parser.add_argument("--rename", default="", help="Then rename the kept class to this name")

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        resolved = _resolved_posix(args.target_file)
        merge = MergeTwinClassesOperation.between(
            snapshot, resolved, args.first, args.second, keep=args.keep
        )
        if not args.rename:
            return (merge,)
        return (
            merge,
            rename_top_level_operation(resolved, merge.kept, args.rename, snapshot=snapshot),
        )


class InlineForwarderCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "inline-forwarder"
    help_text = (
        "Inline a method or top-level function whose body only forwards one call at every call site, then delete it"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class or top-level function")
        parser.add_argument(
            "target_class",
            help="Qualname of the declaring class, or top-level function name (or Class.method)",
        )
        parser.add_argument(
            "method_name",
            nargs="?",
            default=None,
            help="The forwarding method to inline (omit for a top-level function)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return inline_forwarder_operation(args.target_file, args.target_class, args.method_name)


class MethodToClassVarCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "method-to-classvar"
    help_text = (
        "State a method every family member overrides only to return a constant once: "
        "`name: ClassVar[T]` on the base, `name = value` in each member, `x.name()` becomes `x.name`"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the family base")
        parser.add_argument("target_class", help="Qualname of the family base")
        parser.add_argument("method_name", help="The constant method")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return method_to_classvar_operation(args.target_file, args.target_class, args.method_name)


class RenameMemberCodemodVerb(RenameMemberArguments, SingleOperationCodemodVerb):

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return rename_class_member_operation(
            args.target_file,
            args.target_class,
            args.member_name,
            args.new_name,
            shadow_only=bool(args.shadow_only),
            new_annotation=args.annotation,
            add_import=args.add_import,
        )


class DeleteMemberCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "delete-member"
    help_text = (
        "Delete a class member across its family, with the comment block above each declaration "
        "and, for a dataclass field, its keyword at every proved construction; refuses, naming "
        "every site, while anything still reads it"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class")
        parser.add_argument("target_class", help="Qualname of the declaring class (or a subclass)")
        parser.add_argument("member_name", help="The member to delete")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return delete_class_member_operation(args.target_file, args.target_class, args.member_name)


class RenameParamCodemodVerb(RenameParamArguments, SingleOperationCodemodVerb):

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return rename_function_parameter_operation(
            args.target_file,
            args.target_qualname,
            args.parameter_name,
            args.new_name,
            new_annotation=args.annotation,
            add_import=args.add_import,
        )


class ReplacePatternCodemodVerb(ReplacePatternArguments, SingleOperationCodemodVerb):

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return replace_expression_pattern_operation(
            args.pattern,
            args.replacement,
            bound_from_source=args.bound_from,
            add_import=args.add_import,
            prune_unused_imports=not bool(args.no_prune_unused_imports),
            file_paths=tuple(args.file),
            drop_dead_del=bool(args.drop_dead_del),
        )

    @classmethod
    def narrow_execution_scope(
        cls,
        args: argparse.Namespace,
        primary_roots: tuple[str, ...],
        sibling_roots: tuple[str, ...],
    ) -> tuple[tuple[str, ...], bool]:
        del sibling_roots
        inputs = PythonModuleInputs.current()
        candidates = (
            tuple(inputs.normalized_path(Path(_resolved_posix(path))) for path in args.file)
            if args.file
            else tuple(inputs.normalized_path(Path(root)) for root in primary_roots)
        )
        if not candidates or not all(
            inputs.is_file(path) and path.suffix == ".py" for path in candidates
        ):
            return primary_roots, True
        if args.add_import is not None and _add_import_touches_class_base(candidates, args.add_import):
            return primary_roots, True
        return tuple(dict.fromkeys(str(path) for path in candidates)), False


class AddParamCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "add-param"
    help_text = (
        "Add a keyword-only parameter to a function, or a method and every override in its "
        "family, and pass NAME=EXPR (read in each caller's scope) at every proved call"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the function or method")
        parser.add_argument("target_qualname", help="Function name or Class.method qualname")
        parser.add_argument("parameter_name", help="The new parameter")
        parser.add_argument(
            "--at-callers",
            dest="caller_source",
            required=True,
            help="Expression each proved call passes, evaluated in the caller's scope (e.g. self.cache_dir)",
        )
        parser.add_argument(
            "--default",
            dest="default_source",
            default=None,
            help="Default for the parameter; it covers calls no proof resolves (getattr, dynamic dispatch), left as they are",
        )
        parser.add_argument("--annotation", default=None, help="Optional type annotation of the parameter")
        parser.add_argument(
            "--add-import",
            default=None,
            help="Optional import statement added to the files declaring the function",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return add_parameter_operation(
            args.target_file,
            args.target_qualname,
            args.parameter_name,
            args.caller_source,
            annotation=args.annotation,
            default_source=args.default_source,
            add_import=args.add_import,
        )


class IntroduceParamObjectCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "introduce-param-object"
    help_text = (
        "Convert a free function or Class.method family into a frozen dataclass parameter object "
        "(supporting overrides, super() calls, and preserved non-promoted --param arguments) "
        "and rewrite all proved callers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_path", help="Python file declaring the free function or Class.method")
        parser.add_argument("function_name", help="Top-level function name or Class.method qualname")
        parser.add_argument("class_name", help="Name of the new dataclass parameter object")
        parser.add_argument(
            "--method",
            default="build",
            help="Method name on the parameter object holding the old body (default: build)",
        )
        parser.add_argument(
            "--base",
            default=None,
            help="Optional base class expression (e.g. 'CacheInputs[DistillCorpus]')",
        )
        parser.add_argument(
            "--consumer",
            default=None,
            help="Optional caller wrapper: '.method' for ClassName(...).method() or 'fn' for fn(ClassName(...))",
        )
        parser.add_argument(
            "--add-import",
            default=None,
            help="Optional import added to the declaring module (e.g. for --base)",
        )
        parser.add_argument(
            "--consumer-import",
            default=None,
            help="Optional import added to caller modules when --consumer is set",
        )
        parser.add_argument(
            "--mutable",
            action="store_true",
            help="Emit `@dataclass` instead of `@dataclass(frozen=True)`",
        )
        parser.add_argument(
            "--param",
            action="append",
            default=[],
            help="Promote only selected parameter(s) (repeatable or comma-separated; default: all)",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return introduce_parameter_object_operation(
            args.target_path,
            args.function_name,
            args.class_name,
            method_name=args.method,
            base_class=args.base,
            consumer_expression=args.consumer,
            add_import=args.add_import,
            consumer_import=args.consumer_import,
            frozen=not bool(args.mutable),
            parameters=_split_symbol_list(args.param),
        )


class ReturnRecordCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "return-record"
    help_text = (
        "Replace a tuple-returning function with a frozen dataclass return record "
        "and migrate unpack callers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module containing the function")
        parser.add_argument("function_name", help="Target function or method qualname")
        parser.add_argument("record_name", help="New frozen dataclass return record name")
        parser.add_argument(
            "--fields",
            required=True,
            help="Comma-separated field names matching the returned tuple arity",
        )
        parser.add_argument(
            "--binding-name",
            default="",
            help="Preferred local variable name for callers receiving the return record",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        fields = tuple(part.strip() for part in str(args.fields).split(",") if part.strip())
        return IntroduceReturnRecordOperation(
            target=_qualified_rewrite_target(args.source, args.function_name),
            record_name=str(args.record_name),
            field_names=fields,
            binding_name=str(args.binding_name),
        )


def _registered_codemod_verbs() -> dict[str, type[CodemodCliVerb]]:
    return {
        verb.verb_name: verb
        for verb in sorted(
            CodemodCliVerb.concrete_members(), key=lambda item: item.verb_name
        )
    }


def _build_codemod_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=" ".join(CodemodCliVerb.command_prefix),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Change every site of a structure at once. Each verb proves the whole change\n"
            "first (binding, MRO, typed receivers, reflective lookups) and refuses with\n"
            "file:line and what it needs when it can't; it writes nothing without --apply,\n"
            "and leaves no compatibility shims.\n\n"
            + render_sections((CHANGE,))
            + "\n\nRun multiple steps atomically over one parse (parallel disjoint waves):\n"
            "  nra codemod chain --plan plan.json --apply --skip-unproved\n"
            "  nra codemod chain --step 'extract-mixin ...' --step 'delete-dead-module ...' --apply\n"
            "  nra codemod chain --fixpoint --apply --skip-unproved"
        ),
    )
    add_shared_codemod_flags(parser, suppress_defaults=False)
    subparsers = parser.add_subparsers(dest="verb", metavar="VERB")
    for verb_name, verb_cls in _registered_codemod_verbs().items():
        sub = subparsers.add_parser(
            verb_name,
            help=verb_cls.help_text,
            description=verb_cls.help_text,
        )
        add_shared_codemod_flags(sub, suppress_defaults=True)
        verb_cls.configure_parser(sub)
    return parser


def _relative_display(path_text: str, cwd: Path) -> str:
    path = Path(path_text)
    try:
        return path.relative_to(cwd).as_posix()
    except ValueError:
        return path_text


def run_codemod_argv(
    argv: Sequence[str], *,
    execution_options: SubmittedCodemodExecutionOptions | None = None,
) -> int:
    """Execute `nra codemod <verb> ...` directly in Python without JSON round-trips."""

    parser = _build_codemod_parser()
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(list(argv))
    verbs = _registered_codemod_verbs()
    verb_cls = verbs.get(args.verb or "")
    if verb_cls is None:
        parser.print_help()
        return 2

    effective_argv: tuple[str, ...] = tuple(argv)
    temp_stdin_path: Path | None = None
    if execution_options is None:
        materialized = verb_cls.materialize_stdin_argv(effective_argv, args)
        if materialized is not None:
            effective_argv, temp_stdin_path = materialized
    try:
        return _execute_codemod_argv(CodemodInvocation(
            argv=("codemod", *effective_argv), args=args, verb_cls=verb_cls, submitted_options=execution_options,
        ))
    finally:
        if temp_stdin_path is not None:
            temp_stdin_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class SubmittedCodemodExecutionOptions(NativeExecutionOptions):
    """The native codemod entry's normalized reader and publication choices."""

    roots: tuple[str, ...]
    source_policy: PythonSourcePathPolicy
    verb: type[CodemodCliVerb]
    auto_context: bool
    exclude_paths: tuple[str, ...]
    apply: bool
    json: bool
    diff: bool
    context_roots: tuple[str, ...] = ()
    mutate_siblings: bool = False
    read_only_paths: tuple[str, ...] = ()

    @property
    def admission_lane(self) -> AdmissionLane:
        return CodemodFastLane()

    @property
    def mutates_workspace(self) -> bool:
        return self.apply

    def invoke(self) -> int:
        return run_codemod_argv(tuple(sys.argv[2:]), execution_options=self)


@dataclass(frozen=True)
class CodemodInvocation(ParsedAnalysisInvocation):
    verb_cls: type[CodemodCliVerb]
    submitted_options: SubmittedCodemodExecutionOptions | None = field(default=None, kw_only=True)

    @cached_property
    def execution_options(self) -> SubmittedCodemodExecutionOptions:
        if self.submitted_options is not None:
            return self.submitted_options
        inputs = PythonModuleInputs.current()
        base_roots = self.args.root if self.args.root else (".",)
        extra_roots = self.args.with_roots
        primary_roots = tuple(
            dict.fromkeys(
                str(inputs.normalized_path(Path(root)))
                for root in base_roots
            )
        )
        sibling_roots = tuple(
            dict.fromkeys(
                str(inputs.normalized_path(Path(root)))
                for root in extra_roots
            )
        )
        with _codemod_path_roots(tuple(Path(root) for root in primary_roots)):
            protected_paths = tuple(_resolved_posix(path) for path in self.args.read_only_paths)
            scoped_roots, auto_context = self.verb_cls.narrow_execution_scope(
                self.args,
                primary_roots,
                sibling_roots,
            )
        return SubmittedCodemodExecutionOptions(
            roots=scoped_roots,
            source_policy=PythonSourcePathPolicy(include_tests=True),
            verb=self.verb_cls,
            auto_context=auto_context,
            exclude_paths=(),
            apply=bool(self.args.apply),
            json=bool(self.args.json),
            diff=bool(self.args.diff),
            context_roots=sibling_roots,
            mutate_siblings=bool(self.args.mutate_siblings),
            read_only_paths=protected_paths,
        )

    @property
    def roots(self) -> tuple[str, ...]:
        return self.execution_options.roots

    @property
    def path_scope(self) -> AnalysisPathScope:
        return InvocationScope.current().resolve(self._live_path_scope)

    def _live_path_scope(self) -> AnalysisPathScope:
        return AnalysisPathScope.from_requested_roots(
            tuple(Path(root) for root in self.roots),
            tuple(Path(root) for root in self.execution_options.context_roots),
            auto_context=self.execution_options.auto_context,
            include_tests=self.execution_options.source_policy.include_tests,
        )




def _diff_net_loc_delta(diff_text: str) -> int:
    """Return net added-minus-removed non-header lines in a unified diff."""
    delta = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            delta += 1
        elif line.startswith("-"):
            delta -= 1
    return delta


def _normalize_plan_entry(entry: object, index: int) -> list[str]:
    try:
        tokens = shlex.split(cast(str, entry))
    except (AttributeError, TypeError, ValueError):
        try:
            tokens = [cast(str, tok) + "" for tok in cast(Iterable[object], entry)]
        except TypeError as exc:
            raise ValueError(
                f"chain plan step {index} must be a command string or list of strings"
            ) from exc
    if not tokens:
        raise ValueError(f"chain plan step {index} is empty")
    return tokens


def _extract_raw_plan_steps(loaded: object) -> Iterable[object]:
    try:
        candidate: object = cast(dict[str, object], loaded)["steps"]
    except TypeError:
        candidate = loaded
    except KeyError as exc:
        raise ValueError('chain --plan JSON object must contain a "steps" list') from exc
    try:
        return list(cast(Iterable[object], candidate))
    except TypeError as exc:
        raise ValueError('chain --plan JSON must be a list of steps or {"steps": [...]}') from exc


def _load_chain_step_tokens(args: argparse.Namespace) -> list[list[str]]:
    step_tokens: list[list[str]] = []
    if args.plan is not None:
        raw_json = (
            sys.stdin.read()
            if args.plan == "-"
            else Path(args.plan).read_text(encoding="utf-8")
        )
        raw_steps = _extract_raw_plan_steps(json.loads(raw_json))
        for idx, entry in enumerate(raw_steps, start=1):
            step_tokens.append(_normalize_plan_entry(entry, idx))
    for idx, raw_step in enumerate(args.step, start=len(step_tokens) + 1):
        step_tokens.append(_normalize_plan_entry(raw_step, idx))
    if not step_tokens:
        raise ValueError("chain requires at least one --step or --plan entry")
    return step_tokens


def _parse_chain_step_args(
    step_verb: type[CodemodCliVerb],
    verb_args: Sequence[str],
    step_index: int,
) -> argparse.Namespace:
    step_parser = argparse.ArgumentParser(
        prog=f"nra codemod {step_verb.verb_name}",
        add_help=False,
        exit_on_error=False,
    )
    step_verb.configure_parser(step_parser)
    try:
        return step_parser.parse_args(list(verb_args))
    except (argparse.ArgumentError, SystemExit) as exc:
        raise ValueError(
            f"chain step {step_index} (`{step_verb.verb_name}`) invalid arguments: {exc}"
        ) from exc


def _parse_chain_step_items(
    step_tokens: Sequence[Sequence[str]],
    verbs_by_name: Mapping[str, type[CodemodCliVerb]],
    *,
    start_index: int = 1,
) -> list[_WaveStepSpec]:
    items: list[_WaveStepSpec] = []
    for offset, tokens in enumerate(step_tokens):
        step_index = start_index + offset
        if not tokens:
            raise ValueError(f"chain step {step_index} is empty")
        verb_name, *verb_args = tokens
        step_verb = verbs_by_name.get(verb_name)
        if step_verb is None:
            raise ValueError(
                f"chain step {step_index} references unknown or non-chainable verb `{verb_name}`"
            )
        step_args = _parse_chain_step_args(step_verb, verb_args, step_index)
        items.append(
            (step_index, step_verb.verb_name, _verb_step_builder(step_verb, step_args))
        )
    return items


def _run_chain_cleanup_passes(
    *,
    base_snapshot: CodemodSourceSnapshot,
    active_snapshot: CodemodSourceSnapshot,
    changed_paths: set[str],
    deleted_paths: set[str],
    proved_operations: list[RefactorRecipeOperation],
    stage_reports: list[CodemodPlanSequenceStageReport],
    round_index: int,
    budget: _ChainTimeBudget,
) -> tuple[CodemodSourceSnapshot, int]:
    """Prune newly-unused F401 imports and remove emptied non-entry modules after a chain."""

    cleanup_waves = 0
    surviving_changed = tuple(
        path
        for path in sorted(changed_paths - deleted_paths)
        if path in active_snapshot.sources_by_file_path
    )
    if not surviving_changed or budget.is_exhausted():
        return active_snapshot, cleanup_waves

    prune_items: list[_WaveStepSpec] = []
    for idx, file_path in enumerate(surviving_changed, start=1):
        if file_path not in base_snapshot.sources_by_file_path:
            continue
        unused = newly_unused_import_names(
            before_mod=base_snapshot.parsed_module_for_source_path(file_path),
            after_mod=active_snapshot.parsed_module_for_source_path(file_path),
            snapshot=active_snapshot,
        )
        if not unused:
            continue
        prune_op = PruneUnusedImportsOperation(
            target=SourceRewriteTarget(file_path=file_path),
            candidate_names=unused,
            rationale="Prune newly-unused F401 imports after codemod chain.",
        )
        prune_items.append(
            (idx, "prune-unused-imports", _static_step_builder(_as_sequence(prune_op).documents[0]))
        )

    if prune_items:
        cleanup_skips: list[SkippedCodemodStep] = []
        prune_outcome = _execute_disjoint_waves(
            prune_items,
            active_snapshot,
            anchor_snapshot=base_snapshot,
            round_index=round_index,
            skipped_steps=cleanup_skips,
            budget=budget,
        )
        if prune_outcome.proved_operations:
            proved_operations.extend(prune_outcome.proved_operations)
            stage_reports.extend(prune_outcome.stage_reports)
            cleanup_waves += prune_outcome.waves_executed
            active_snapshot = prune_outcome.active_snapshot
            CodemodProgress.phase(
                f"cleanup: pruned newly-unused imports in {len(prune_outcome.proved_operations)} file(s)"
            )

    if budget.is_exhausted():
        return active_snapshot, cleanup_waves

    emptied_removed = 0
    for file_path in surviving_changed:
        if file_path not in active_snapshot.sources_by_file_path:
            continue
        if is_package_entry_path(file_path):
            continue
        if not module_is_declaration_empty(
            active_snapshot.parsed_module_for_source_path(file_path).module
        ):
            continue
        candidates: tuple[tuple[str, RefactorRecipeOperation], ...] = (
            (
                DissolveCodemodVerb.verb_name,
                dissolve_module_operation(
                    file_path,
                    rationale="Dissolve module emptied by codemod chain.",
                ),
            ),
            (
                DeleteDeadModuleCodemodVerb.verb_name,
                delete_dead_module_operation(
                    file_path,
                    rationale="Delete dead module emptied by codemod chain.",
                ),
            ),
        )
        for verb_name, candidate_op in candidates:
            empty_skips: list[SkippedCodemodStep] = []
            empty_outcome = _execute_disjoint_waves(
                ((1, verb_name, _static_step_builder(_as_sequence(candidate_op).documents[0])),),
                active_snapshot,
                anchor_snapshot=base_snapshot,
                round_index=round_index,
                skipped_steps=empty_skips,
                budget=budget,
            )
            if empty_outcome.proved_operations:
                proved_operations.extend(empty_outcome.proved_operations)
                stage_reports.extend(empty_outcome.stage_reports)
                cleanup_waves += empty_outcome.waves_executed
                active_snapshot = empty_outcome.active_snapshot
                deleted_paths.update(empty_outcome.deleted_file_paths)
                emptied_removed += len(empty_outcome.deleted_file_paths)
                break
    if emptied_removed:
        CodemodProgress.phase(f"cleanup: removed {emptied_removed} emptied module(s)")
    return active_snapshot, cleanup_waves


class ChainCodemodVerb(CodemodCliVerb):
    """Execute multiple codemod verbs in simultaneous disjoint waves and optional fixpoint rounds."""

    verb_name = "chain"
    help_text = (
        "Run multiple codemod steps atomically over one parse in simultaneous disjoint waves "
        "(`--step '<verb> <args...>'`, `--plan file.json`, or `--fixpoint` auto-discovery), "
        "optionally enforcing net-negative LOC"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--step",
            action="append",
            default=[],
            help="Codemod step to execute in order, e.g. --step 'collapse-mixin pkg/a.py Mixin'",
        )
        parser.add_argument(
            "--plan",
            default=None,
            help="Path to JSON file (or '-' for stdin) containing a list of step strings/arg arrays",
        )
        parser.add_argument(
            "--verify-net-negative",
            action="store_true",
            help="Refuse to apply unless the combined transaction diff is strictly net-negative LOC",
        )
        parser.add_argument(
            "--skip-unproved",
            action="store_true",
            help=(
                "Skip chain steps that fail preflight or lexical scope on the current state "
                "and apply all remaining proved steps in simultaneous disjoint waves"
            ),
        )
        parser.add_argument(
            "--rounds",
            type=int,
            default=None,
            help=(
                "Maximum sequential collapse rounds with in-memory leverage re-discovery "
                "between rounds (default: 1, or 5 with --fixpoint)"
            ),
        )
        parser.add_argument(
            "--fixpoint",
            action="store_true",
            help=(
                "Re-discover cascading net-negative collapse targets in-memory after each round "
                "(up to 5 rounds unless --rounds N is given) before writing once to disk"
            ),
        )
        parser.add_argument(
            "--min-net-loc",
            type=int,
            default=0,
            help="Minimum estimated LOC reduction for auto-discovered fixpoint rounds (default: 0)",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=60,
            help="Maximum steps auto-discovered per fixpoint round (default: 60; 0 = all)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            help="Restrict auto-discovered fixpoint rounds to relative subtree prefix (repeatable)",
        )
        parser.add_argument(
            "--max-seconds",
            type=float,
            default=None,
            help=(
                "Stop starting new waves or fixpoint rounds after this wall-clock budget "
                "(seconds) and commit all already-proved waves cleanly"
            ),
        )
        parser.add_argument(
            "--no-prune-imports",
            action="store_true",
            help=(
                "Skip automatic end-of-chain F401 newly-unused import pruning "
                "and emptied-module cleanup on modified files"
            ),
        )

    @classmethod
    def enforce_net_negative(cls, args: argparse.Namespace) -> bool:
        return bool(args.verify_net_negative)

    @classmethod
    def materialize_stdin_argv(
        cls, argv: Sequence[str], args: argparse.Namespace
    ) -> tuple[tuple[str, ...], Path] | None:
        if args.plan != "-":
            return None
        payload = sys.stdin.read()
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="nra-chain-plan-",
            suffix=".json",
            delete=False,
            encoding="utf-8",
        ) as handle:
            handle.write(payload)
            temp_path = Path(handle.name)
        rewritten: list[str] = []
        tokens = list(argv)
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if tokens[idx : idx + 2] == ["--plan", "-"]:
                rewritten.extend(["--plan", str(temp_path)])
                idx += 2
                continue
            if tok == "--plan=-":
                rewritten.append(f"--plan={temp_path}")
                idx += 1
                continue
            rewritten.append(tok)
            idx += 1
        args.plan = str(temp_path)
        return tuple(rewritten), temp_path

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        step_tokens = _load_chain_step_tokens(args)
        verbs_by_name = {
            verb.verb_name: verb
            for verb in CodemodCliVerb.concrete_members()
            if verb.verb_name != cls.verb_name
        }
        chained: list[RefactorRecipeOperation] = []
        for idx, tokens in enumerate(step_tokens, start=1):
            if not tokens:
                raise ValueError(f"chain step {idx} is empty")
            verb_name, *verb_args = tokens
            step_verb = verbs_by_name.get(verb_name)
            if step_verb is None:
                raise ValueError(
                    f"chain step {idx} references unknown or non-chainable verb `{verb_name}`"
                )
            step_args = _parse_chain_step_args(step_verb, verb_args, idx)
            chained.extend(step_verb.build_operations(step_args, snapshot))
        return tuple(chained)

    @classmethod
    def execute_on_snapshot(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
        *,
        apply: bool,
    ) -> _CodemodCliExecution:
        max_rounds = (
            int(args.rounds)
            if args.rounds is not None
            else (5 if args.fixpoint else 1)
        )
        if max_rounds < 1:
            raise ValueError("--rounds must be >= 1")
        base_budget: _ChainTimeBudget = (
            _ChainTimeBudget()
            if args.max_seconds is None
            else _BoundedChainTimeBudget.of(args.max_seconds)
        )
        budget = _InterruptibleChainBudget(base_budget)
        fixpoint_mode = bool(args.fixpoint) or max_rounds > 1
        if not any((args.skip_unproved, fixpoint_mode, args.max_seconds is not None)):
            return super().execute_on_snapshot(args, snapshot, apply=apply)

        verbs_by_name = {
            verb.verb_name: verb
            for verb in CodemodCliVerb.concrete_members()
            if verb.verb_name != cls.verb_name
        }
        primary_root = (
            Path(args.root[0]).resolve()
            if args.root
            else Path.cwd().resolve()
        )
        round_limit: ResultLimit = (
            FirstRows(int(args.limit)) if int(args.limit) > 0 else AllRows()
        )
        subtrees = tuple(args.in_subtrees)
        min_net_loc = max(int(args.min_net_loc), 0)
        prod_policy = PythonSourcePathPolicy(include_tests=False)

        active_snapshot = snapshot
        proved_operations: list[RefactorRecipeOperation] = []
        stage_reports: list[CodemodPlanSequenceStageReport] = []
        skipped_steps: list[SkippedCodemodStep] = []
        internal_errors: list[SkippedCodemodStep] = []
        attempted_step_keys: set[tuple[str, ...]] = set()
        waves_executed = 0
        rounds_executed = 0
        next_step_index = 1
        budget_exhausted = False
        remaining_step_count = 0
        cumulative_changed_paths: set[str] = set()
        cumulative_deleted_paths: set[str] = set()

        def _load_current_query_index() -> RepositoryQueryIndex:
            index = RepositoryQueryIndex.load(primary_root, include_tests=False)
            if not cumulative_changed_paths and not cumulative_deleted_paths:
                return index
            changed_mods = tuple(
                mod
                for mod in active_snapshot.parsed_modules
                if mod.file_path in cumulative_changed_paths
                and Path(mod.file_path).is_relative_to(primary_root)
                and prod_policy.allows_file_path(Path(mod.file_path))
            )
            scoped_deleted = frozenset(
                path
                for path in cumulative_deleted_paths
                if Path(path).is_relative_to(primary_root)
            )
            if not changed_mods and not scoped_deleted:
                return index
            return index.with_parsed_modules(changed_mods, deleted_paths=scoped_deleted)

        first = next(iter(snapshot.parsed_modules), None)
        repo_ctx = (
            nullcontext()
            if first is None
            else InstalledModule.in_repo(first.path.resolve())
        )
        chain_path_roots = (
            tuple(Path(root) for root in args.root)
            if args.root
            else snapshot.writable_roots
        )
        with (
            ScanCache.scope(),
            repo_ctx,
            _codemod_path_roots(chain_path_roots),
        ):
            has_explicit_steps = args.plan is not None or bool(args.step)
            if has_explicit_steps:
                initial_tokens: list[list[str]] = _load_chain_step_tokens(args)
            elif fixpoint_mode:
                CodemodProgress.phase(
                    f"fixpoint round 1/{max_rounds}: discovering net-negative targets"
                )
                plan = LeverageQueryVerb.collect_chain_plan(
                    _load_current_query_index(),
                    subtrees=subtrees,
                    min_net_loc=min_net_loc,
                    limit=round_limit,
                )
                initial_tokens = [list(step) for step in plan.steps]
                del plan
                release_process_heap_pages()
                if not initial_tokens:
                    raise ValueError(
                        f"chain --fixpoint discovered 0 net-negative steps under {primary_root}"
                    )
            else:
                raise ValueError(
                    "chain requires at least one --step or --plan entry (or pass --fixpoint)"
                )

            round_tokens: Sequence[Sequence[str]] = initial_tokens
        with budget.catching_interrupts():
                for round_idx in range(1, max_rounds + 1):
                    if round_idx > 1:
                        if budget.is_exhausted():
                            budget_exhausted = True
                            CodemodProgress.phase(
                                f"fixpoint stopped before round {round_idx}/{max_rounds}: "
                                f"wall-time budget reached ({budget.summary()}); "
                                f"committing {len(proved_operations)} proved step(s)"
                            )
                            break
                        CodemodProgress.phase(
                            f"fixpoint round {round_idx}/{max_rounds}: re-discovering cascading targets"
                        )
                        plan = LeverageQueryVerb.collect_chain_plan(
                            _load_current_query_index(),
                            subtrees=subtrees,
                            min_net_loc=min_net_loc,
                            limit=round_limit,
                            exclude_step_keys=frozenset(attempted_step_keys),
                        )
                        discovered_steps = plan.steps
                        del plan
                        release_process_heap_pages()
                        if not discovered_steps:
                            CodemodProgress.phase(
                                f"fixpoint reached after round {rounds_executed}: 0 new targets"
                            )
                            break
                        round_tokens = discovered_steps

                    attempted_step_keys.update(tuple(tokens) for tokens in round_tokens)
                    items = _parse_chain_step_items(
                        round_tokens, verbs_by_name, start_index=next_step_index
                    )
                    next_step_index += len(items)
                    round_started = monotonic()
                    CodemodProgress.phase(
                        f"round {round_idx}/{max_rounds}: evaluating {len(items)} step(s)"
                    )
                    outcome = _execute_disjoint_waves(
                        items,
                        active_snapshot,
                        anchor_snapshot=snapshot,
                        round_index=round_idx,
                        skipped_steps=skipped_steps,
                        internal_errors=internal_errors,
                        budget=budget,
                    )
                    if not outcome.proved_operations:
                        if round_idx == 1:
                            if outcome.budget_exhausted:
                                raise ValueError(
                                    f"chain stopped at wall-time budget ({budget.summary()}) "
                                    f"with 0 proved steps ({len(skipped_steps)} skipped, "
                                    f"{outcome.remaining_step_count} pending)"
                                )
                            details_parts = [
                                f"step {s.step_index} ({s.verb_name}) [INTERNAL {s.error_type}]: {s.error}"
                                for s in internal_errors
                            ] + [
                                f"step {s.step_index} ({s.verb_name}): {s.error}"
                                for s in skipped_steps
                            ]
                            details = "; ".join(details_parts)
                            raise ValueError(
                                f"chain --skip-unproved proved 0 of {len(items)} step(s): {details}"
                            )
                        if outcome.budget_exhausted:
                            budget_exhausted = True
                            remaining_step_count = outcome.remaining_step_count
                            break
                        CodemodProgress.phase(
                            f"fixpoint reached after round {rounds_executed}: "
                            f"0 of {len(items)} newly discovered step(s) proved"
                        )
                        break

                    proved_operations.extend(outcome.proved_operations)
                    stage_reports.extend(outcome.stage_reports)
                    waves_executed += outcome.waves_executed
                    rounds_executed += 1
                    active_snapshot = outcome.active_snapshot
                    cumulative_changed_paths.update(outcome.changed_file_paths)
                    cumulative_deleted_paths.update(outcome.deleted_file_paths)
                    cumulative_changed_paths.difference_update(outcome.deleted_file_paths)
                    CodemodProgress.phase(
                        f"round {round_idx}/{max_rounds} done: "
                        f"+{len(outcome.proved_operations)} proved (total {len(proved_operations)}), "
                        f"{outcome.waves_executed} wave(s), {len(skipped_steps)} skipped "
                        f"({monotonic() - round_started:.1f}s)"
                    )
                    if outcome.budget_exhausted or budget.is_exhausted():
                        budget_exhausted = True
                        remaining_step_count = outcome.remaining_step_count
                        break

                    if round_idx < max_rounds:
                        active_snapshot.release_transient_caches(release_module_caches=True)
                        gc.collect()
                        release_process_heap_pages()

                if not budget_exhausted and not args.no_prune_imports:
                    active_snapshot, cleanup_waves = _run_chain_cleanup_passes(
                        base_snapshot=snapshot,
                        active_snapshot=active_snapshot,
                        changed_paths=cumulative_changed_paths,
                        deleted_paths=cumulative_deleted_paths,
                        proved_operations=proved_operations,
                        stage_reports=stage_reports,
                        round_index=rounds_executed,
                        budget=budget,
                    )
                    waves_executed += cleanup_waves

                combined_sequence = _as_sequence(proved_operations)
                combined_sim = combined_sequence.materialize_proved_stages(
                    stage_reports=tuple(stage_reports),
                    base_snapshot=snapshot,
                    final_snapshot=active_snapshot,
                    check_cycles=True,
                )
                if cls.enforce_net_negative(args):
                    net_delta = _diff_net_loc_delta(
                        combined_sim.unified_diff(snapshot.sources_by_file_path)
                    )
                    if net_delta >= 0:
                        raise ValueError(
                            f"transaction net LOC delta is {net_delta:+d} "
                            "(requires < 0 under --verify-net-negative)"
                        )
        return _CodemodCliExecution(
            operations=tuple(proved_operations),
            result=_execution_result(
                snapshot,
                combined_sequence,
                combined_sim,
                apply=apply,
                skipped_steps=tuple(skipped_steps),
                internal_errors=tuple(internal_errors),
                waves_executed=waves_executed,
                rounds_executed=rounds_executed,
                budget_exhausted=budget_exhausted,
                remaining_step_count=remaining_step_count,
            ),
            skipped_steps=tuple(skipped_steps),
            internal_errors=tuple(internal_errors),
        )


@heavy_run
def _execute_codemod_argv(invocation: CodemodInvocation) -> int:
    """Only a parsed executable command enters heavy admission."""
    args = invocation.args
    options = invocation.execution_options
    verb_cls = options.verb
    roots = options.roots
    try:
        with (
            CodemodProgress.run(),
            _codemod_path_roots(_normalize_roots(roots)),
        ):
            CodemodProgress.phase(f"parsing {', '.join(map(str, roots))}")
            snapshot = snapshot_from_paths(
                roots,
                include_tests=options.source_policy.include_tests,
                auto_context=options.auto_context,
                context_roots=options.context_roots,
                exclude_paths=options.exclude_paths,
                mutate_siblings=options.mutate_siblings,
                read_only_paths=options.read_only_paths,
            )
            CodemodProgress.phase(f"parsed {len(snapshot.parsed_modules)} modules; proving `{args.verb}`")
            execution = verb_cls.execute_on_snapshot(
                args,
                snapshot,
                apply=False,
            )
            operations = execution.operations
            result = execution.result
            skipped_steps = execution.skipped_steps
            internal_errors = execution.internal_errors
            string_outcome = verb_cls.post_execution_string_outcome(
                args=args, snapshot=snapshot, result=result, roots=roots,
            )
            execution = replace(execution, string_outcome=string_outcome)
            write_report = snapshot.read_only_write_report(
                execution.write_paths,
                (verb_cls.verb_name,),
            )
            if write_report is not None:
                raise CodemodOperationPreflightError(write_report)
            if options.apply:
                execution = execution.publish()
                result = execution.result
    except (
        CodemodOperationPreflightError,
        CodemodPlanPreflightError,
        CodemodLexicalScopeError,
        FileNotFoundError,
        ValueError,
    ) as error:
        if options.json:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                    indent=2,
                )
            )
        else:
            print(f"ERROR ({type(error).__name__}): {error}", file=sys.stderr)
        return 1

    cwd = Path.cwd().resolve()
    created = result.created_file_paths
    modified = execution.modified_file_paths
    deleted = result.deleted_file_paths
    string_refs = string_outcome.remaining_references
    active_operation = HeavyRun.active_operation()
    preview_patch_path: Path | None = None
    dry_run_clean = not result.applied and result.is_clean
    has_edits = bool(created or modified or deleted)
    if dry_run_clean and has_edits:
        preview_label = (
            operations[0].operation_key()
            if len(operations) == 1
            else verb_cls.verb_name
        )
        preview_patch = RetainedPreviewPatch.from_sources(
            operation_label=preview_label,
            unified_diff=execution.unified_diff,
            before_sources=execution.before_sources,
            after_sources=execution.after_sources,
            created_paths=created,
            modified_paths=modified,
            deleted_paths=deleted,
        )
        if active_operation is not None:
            target_patch_path = ReceiptJournal.default().preview_patch_path(active_operation)
        else:
            target_patch_path = (
                advisor_cache_layout.persistent_cache_home()
                / "preview-patches"
                / f"{preview_patch.content_digest()[:16]}.json"
            )
        preview_patch_path = preview_patch.save(target_patch_path)

    if options.json:
        payload: dict[str, object] = {
            "ok": result.is_clean,
            "applied": result.applied,
            "operation": (
                json_report_object(operations[0])
                if len(operations) == 1
                else [json_report_object(operation) for operation in operations]
            ),
            "proved_step_count": len(operations),
            "classes_delta": result.classes_delta,
            "net_loc_delta": execution.net_loc_delta,
            "created_files": list(created),
            "modified_files": list(modified),
            "deleted_files": list(deleted),
            "written_files": list(execution.written_paths),
            "write_paths": list(execution.write_paths),
        }
        follow_ups = tuple(
            dict.fromkeys(
                note
                for operation in operations
                for note in operation.factoring_follow_ups(
                    net_loc_delta=result.net_loc_delta,
                    classes_delta=result.classes_delta,
                )
            )
        )
        if follow_ups:
            payload["factoring_follow_ups"] = list(follow_ups)
        if result.waves_executed:
            payload["waves_executed"] = result.waves_executed
        if result.rounds_executed:
            payload["rounds_executed"] = result.rounds_executed
        if result.budget_exhausted:
            payload["budget_exhausted"] = True
            payload["remaining_step_count"] = result.remaining_step_count
        if string_outcome.rewritten_files:
            payload["rewritten_string_files"] = list(string_outcome.rewritten_files)
            payload["rewritten_string_count"] = string_outcome.rewritten_count
        if string_refs:
            payload["remaining_string_references"] = [ref.to_dict() for ref in string_refs]
        if skipped_steps:
            skip_groups = SkippedCodemodGroup.group_steps(skipped_steps)
            payload["skipped_step_count"] = len(skipped_steps)
            payload["skip_groups"] = [group.to_dict() for group in skip_groups]
            payload["skipped_steps"] = [step.to_dict() for step in skipped_steps]
        if internal_errors:
            payload["internal_error_count"] = len(internal_errors)
            payload["internal_errors"] = [step.to_dict() for step in internal_errors]
        if preview_patch_path is not None:
            payload["preview_patch_path"] = str(preview_patch_path)
        if active_operation is not None:
            payload["operation"] = active_operation.hex
        if options.diff:
            payload["unified_diff"] = execution.unified_diff
        print(json.dumps(payload, indent=2))
        return 0 if result.is_clean else 1

    mode_label = "APPLIED" if result.applied else "DRY-RUN"
    if len(operations) == 1:
        operation_label = operations[0].operation_key()
    else:
        wave_parts = [f"{len(operations)} stages"]
        if result.waves_executed:
            wave_parts.append(f"{result.waves_executed} waves")
        if result.rounds_executed:
            wave_parts.append(f"{result.rounds_executed} rounds")
        operation_label = f"{verb_cls.verb_name} ({', '.join(wave_parts)})"
    print(
        f"{mode_label} {operation_label}: "
        f"{len(created)} created, {len(modified)} modified, {len(deleted)} deleted | "
        f"classes {result.classes_delta:+d} | net LOC {execution.net_loc_delta:+d}"
    )
    for path in created:
        print(f"  + {_relative_display(path, cwd)}")
    for path in modified:
        print(f"  ~ {_relative_display(path, cwd)}")
    for path in deleted:
        print(f"  - {_relative_display(path, cwd)}")
    for rewrite_line in format_string_rewrite_lines(
        string_outcome, cwd=cwd, applied=result.applied
    ):
        print(rewrite_line)
    for audit_line in format_string_audit_lines(string_refs, cwd=cwd):
        print(audit_line)
    verb_cls.emit_post_run_hints(args, result, cwd)
    if result.budget_exhausted:
        print(
            f"BUDGET REACHED: committed {len(operations)} proved stage(s); "
            f"{result.remaining_step_count} pending step(s) left unstarted (re-run to continue)."
        )
    if skipped_steps:
        skip_groups = SkippedCodemodGroup.group_steps(skipped_steps)
        print(f"SKIPPED {len(skipped_steps)} unproved step(s) in {len(skip_groups)} group(s):")
        for group in skip_groups:
            needs_label = ",".join(group.needed_input_values)
            print(
                f"  * [{group.bucket} | {needs_label}] {group.verb_name}: "
                f"{group.step_count} step(s) {list(group.step_indices)} — {group.unlock_action}"
            )
        for step in skipped_steps:
            print(
                f"  ! step {step.step_index} ({step.verb_name}) [{step.error_type}]: {step.error}"
            )
    if internal_errors:
        print(f"INTERNAL ERRORS ({len(internal_errors)} step(s)):", file=sys.stderr)
        for step in internal_errors:
            print(
                f"  ! step {step.step_index} ({step.verb_name}) [{step.error_type}]: {step.error}",
                file=sys.stderr,
            )
    if not result.applied:
        if preview_patch_path is not None:
            print(f"Saved validated preview patch: {preview_patch_path}")
        if active_operation is not None and preview_patch_path is not None:
            print(
                f"Inspect diff: nra operation {active_operation.hex} --show-diff | "
                f"Apply without re-proving: nra operation {active_operation.hex} --apply"
            )
        else:
            print("Re-run with --apply to write these edits.")
    if options.diff:
        diff_text = execution.unified_diff
        if diff_text:
            print(diff_text, end="" if diff_text.endswith("\n") else "\n")
    return 0 if result.is_clean else 1
