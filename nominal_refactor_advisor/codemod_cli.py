"""Native Python codemod execution surface and direct `nra codemod <verb>` CLI.

Provides typed Python helpers (`run_codemod`, `extract_symbol_closure`,
`relocate_module`, `dissolve_module`) and direct CLI subcommands so callers
compose, preflight, and apply multi-stage codemods in native Python without
serializing intermediate JSON plan files.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
import json
from pathlib import Path
import sys
from abc import ABC, abstractmethod
from typing import ClassVar, cast

from nominal_refactor_advisor.agent_tasks import CHANGE, render_sections
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, InvocationScope
from nominal_refactor_advisor.command_example import CommandExamples
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    PythonModuleInputs,
    PythonSourcePathPolicy,
    parse_python_module_roots,
)
from nominal_refactor_advisor.heavy_run_messages import AnalysisInvocation, ExecutionOptions
from nominal_refactor_advisor.heavy_run_server import heavy_run
from nominal_refactor_advisor.codemod_module_declarations import (
    ModuleSymbolTable,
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
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanRoot,
    CodemodPlanSequence,
    CodemodPlanSequenceSimulation,
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.refactors.adopt_mixin import AdoptMixinOperation
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation
from nominal_refactor_advisor.refactors.compose_bases import ComposeBasesOperation
from nominal_refactor_advisor.refactors.rebase_class import RebaseClassOperation
from nominal_refactor_advisor.refactors.bind_leading_arg import BindLeadingArgOperation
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
from nominal_refactor_advisor.refactors.class_base import (
    DeleteUnusedBaseOperation,
    HoistSharedBaseOperation,
)
from nominal_refactor_advisor.refactors.expression_pattern import (
    ReplaceExpressionPatternOperation,
)
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.member_rename import (
    RenameClassMemberOperation,
)
from nominal_refactor_advisor.refactors.module_move import (
    CutoverModuleToExistingModuleOperation,
    DependencyClosureModuleSymbolSelectionOperationABC,
    DissolveModuleOperation,
    PromoteGuardedImportOperation,
    ExtractSymbolClosureToNewModuleOperation,
    MoveSymbolClosureToModuleOperation,
    RelocateModuleToNewModuleOperation,
    RelocateSymbolClosureToModuleOperation,
    RelocateSymbolClosureToNewModuleOperation,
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
from nominal_refactor_advisor.refactors.parameter_addition import AddParameterOperation
from nominal_refactor_advisor.refactors.parameter_rename import (
    RenameFunctionParameterOperation,
)

DEFAULT_CLOSURE_MAX_SYMBOLS = 200


@dataclass(frozen=True)
class CodemodExecutionResult:
    """Result of simulating or applying a native Python codemod plan."""

    snapshot: CodemodSourceSnapshot = field(repr=False)
    sequence: CodemodPlanSequence = field(repr=False)
    simulation: CodemodPlanSequenceSimulation = field(repr=False)
    applied: bool
    written_paths: tuple[str, ...]

    def __repr__(self) -> str:
        created = self.created_file_paths
        deleted = self.deleted_file_paths
        created_set = frozenset(created)
        modified_count = sum(
            1 for path in self.changed_file_paths if path not in created_set
        )
        mode = "APPLIED" if self.applied else "DRY-RUN"
        return (
            f"CodemodExecutionResult({mode}, is_clean={self.is_clean}, "
            f"stages={len(self.sequence.documents)}, "
            f"created={len(created)}, modified={modified_count}, deleted={len(deleted)}, "
            f"written={len(self.written_paths)})"
        )

    @property
    def is_clean(self) -> bool:
        return self.simulation.is_clean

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

    def unified_diff(self) -> str:
        return self.simulation.unified_diff(self.snapshot.sources_by_file_path)


def _resolved_posix(path: str | Path) -> str:
    return Path(path).resolve().as_posix()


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
    )
    analysis_roots = (
        scope.analysis_roots
        if explicit_context or not auto_context
        else _respect_explicit_split_subtrees(requested_roots, scope.analysis_roots)
    )
    modules = parse_python_module_roots(
        analysis_roots,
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
    return CodemodSourceSnapshot.from_modules(modules)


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
) -> CodemodExecutionResult:
    """Simulate (or apply) typed codemod operations directly in Python with zero JSON."""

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
        )
    )
    # The proof reads bases installed outside the scan through the repository's venv, as a
    # scan does; without its root an editable dependency's classes are never found.
    first = next(iter(resolved_snapshot.parsed_modules), None)
    try:
        with InstalledModule.cached_if_unset(
            None, scanned=None if first is None else first.path.resolve()
        ):
            simulation = sequence.simulate(resolved_snapshot)
    except CodemodLexicalScopeError as error:
        hint = _undefined_name_import_hints(resolved_snapshot, error.undefined_names)
        if hint:
            raise CodemodLexicalScopeError(
                f"{error}\n{hint}",
                issues=error.issues,
            ) from error
        raise
    written_paths: tuple[str, ...] = ()
    applied = False
    if apply:
        written_paths = simulation.apply()
        applied = True
    return CodemodExecutionResult(
        snapshot=resolved_snapshot,
        sequence=sequence,
        simulation=simulation,
        applied=applied,
        written_paths=written_paths,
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
    destination_exists = Path(resolved_destination).exists()
    target = SourceRewriteTarget(file_path=resolved_source)
    if destination_exists:
        if preserve_exports:
            return MoveSymbolClosureToModuleOperation(
                target=target,
                destination_path=resolved_destination,
                root_symbol_qualnames=root_names,
                maximum_moved_symbol_count=max_symbols,
                stop_at_source_symbols=stop_names,
                registration_wiring=resolved_wiring,
                registration_anchors=resolved_anchors,
                rationale=rationale,
            )
        return RelocateSymbolClosureToModuleOperation(
            target=target,
            destination_path=resolved_destination,
            root_symbol_qualnames=root_names,
            maximum_moved_symbol_count=max_symbols,
            stop_at_source_symbols=stop_names,
            registration_wiring=resolved_wiring,
            registration_anchors=resolved_anchors,
            prune_source_exports=prune_source_exports,
            rationale=rationale,
        )
    if preserve_exports:
        return ExtractSymbolClosureToNewModuleOperation(
            target=target,
            destination_path=resolved_destination,
            root_symbol_qualnames=root_names,
            maximum_moved_symbol_count=max_symbols,
            stop_at_source_symbols=stop_names,
            destination_docstring=destination_docstring,
            registration_wiring=resolved_wiring,
            registration_anchors=resolved_anchors,
            rationale=rationale,
        )
    return RelocateSymbolClosureToNewModuleOperation(
        target=target,
        destination_path=resolved_destination,
        root_symbol_qualnames=root_names,
        maximum_moved_symbol_count=max_symbols,
        stop_at_source_symbols=stop_names,
        destination_docstring=destination_docstring,
        registration_wiring=resolved_wiring,
        registration_anchors=resolved_anchors,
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
    source_path: str | Path,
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

    if allow_existing_destination:
        return cutover_module_operation(
            source_path,
            destination_path,
            rationale=rationale,
        )
    return RelocateModuleToNewModuleOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        destination_path=_resolved_posix(destination_path),
        rationale=rationale,
    )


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
    snapshot: CodemodSourceSnapshot | None = None,
    rationale: str = "",
) -> AdoptMixinOperation:
    """Build an atomic operation adding a shared mixin base across target classes,
    wiring imports, dropping redundant overrides, and pruning dead imports."""

    resolved_targets = tuple(
        _resolve_class_spec(spec, snapshot) for spec in target_specs
    )
    if not resolved_targets:
        raise ValueError("adopt_mixin_operation requires at least one adopter target")
    return AdoptMixinOperation(
        target=_resolve_class_spec(base_spec, snapshot),
        adopters=resolved_targets,
        drop_members=tuple(dict.fromkeys(drop_methods)),
        rationale=rationale,
    )


def adopt_mixin(
    base_spec: str,
    target_specs: Iterable[str],
    *,
    drop_methods: Iterable[str] = (),
    paths: str | Path | Iterable[str | Path] = ".",
    apply: bool = False,
    include_tests: bool = True,
    auto_context: bool = True,
    context_roots: Iterable[str | Path] = (),
    exclude_paths: Iterable[str | Path] = (),
    snapshot: CodemodSourceSnapshot | None = None,
) -> CodemodExecutionResult:
    """Adopt a shared mixin across target classes, drop redundant overrides, and prune dead imports."""

    resolved_snapshot = (
        snapshot
        if snapshot is not None
        else snapshot_from_paths(
            paths,
            include_tests=include_tests,
            auto_context=auto_context,
            context_roots=context_roots,
            exclude_paths=exclude_paths,
        )
    )
    return run_codemod(
        adopt_mixin_operation(
            base_spec,
            target_specs,
            drop_methods=drop_methods,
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


def promote_guarded_import_operations(
    source_path: str | Path,
    snapshot: CodemodSourceSnapshot,
) -> tuple[PromoteGuardedImportOperation, ...]:
    """One promotion per module the file's `if TYPE_CHECKING:` guards import from."""

    resolved = _resolved_posix(source_path)
    names_by_module: dict[str, list[str]] = {}
    for statement in ImportFromStatement.within(
        ModuleImportScope.TYPE_CHECKING.import_statements(snapshot.module_nodes_by_file_path[resolved])
    ):
        module = ImportFromModuleName.from_node(cast(ast.ImportFrom, statement)).source
        names_by_module.setdefault(module, []).extend(alias.name for alias in statement.names)
    if not names_by_module:
        raise NeedsInput(f"{resolved} has no guarded `from ... import` to promote", NeededInput.SOURCE_CHANGE)
    return tuple(
        PromoteGuardedImportOperation(
            target=SourceRewriteTarget(file_path=resolved),
            module_name=module,
            import_names=tuple(names),
        )
        for module, names in names_by_module.items()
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


def inline_forwarder_operation(
    target_path: str | Path,
    target_class: str,
    method_name: str,
    *,
    rationale: str = "",
) -> InlineForwarderOperation:
    """Build an atomic operation inlining a forwarding method at every call site and deleting it."""

    return InlineForwarderOperation(
        target=_qualified_rewrite_target(target_path, f"{target_class}.{method_name}"),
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
    new_annotation: str | None = None,
    add_import: str | None = None,
    rationale: str = "",
) -> RenameClassMemberOperation:
    """Build an atomic operation renaming a class member across its family, reads, and dataclass kwargs."""

    return RenameClassMemberOperation(
        target=_qualified_rewrite_target(target_path, target_class),
        member_name=member_name,
        new_name=new_name,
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


def rename_class_member(
    target_path: str | Path,
    target_class: str,
    member_name: str,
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
    """Rename a class member across its family, typed reads, and dataclass constructions."""

    return run_codemod(
        rename_class_member_operation(
            target_path,
            target_class,
            member_name,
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


class CodemodCliVerb(CommandExamples, ABC):
    """One direct `nra codemod <verb>` subcommand."""

    verb_name: ClassVar[str]
    help_text: ClassVar[str]

    command_prefix = ("nra", "codemod")

    @classmethod
    def configure_example_parser(cls, parser: argparse.ArgumentParser) -> None:
        _add_shared_codemod_flags(parser)
        cls.configure_parser(parser)

    @classmethod
    def concrete_members(cls) -> list[type[CodemodCliVerb]]:
        verbs: list[type[CodemodCliVerb]] = []
        for sub in cls.__subclasses__():
            if not sub.__abstractmethods__:
                verbs.append(sub)
            verbs.extend(sub.concrete_members())
        return verbs

    @classmethod
    @abstractmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        raise NotImplementedError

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


class ExtractCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "extract"
    help_text = (
        "Extract a symbol dependency closure into a new or existing module "
        "(relocates callers cleanly with zero TIME-3 re-export shims by default)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module file path")
        parser.add_argument("destination", help="Destination Python module file path")
        parser.add_argument(
            "--roots",
            action="append",
            required=True,
            help="Comma-separated (or repeatable) top-level symbol name(s) to extract",
        )
        parser.add_argument(
            "--stop",
            action="append",
            default=[],
            help=(
                "Comma-separated (or repeatable) source symbol name(s) where upward "
                "closure stops (destination imports them from source)"
            ),
        )
        parser.add_argument(
            "--max-symbols",
            type=int,
            default=DEFAULT_CLOSURE_MAX_SYMBOLS,
            help=f"Maximum symbols allowed in the closure (default: {DEFAULT_CLOSURE_MAX_SYMBOLS})",
        )
        parser.add_argument(
            "--preserve-exports",
            action="store_true",
            help="Keep source re-exports (TIME-3 compat mode; default omits shims and rewrites callers)",
        )
        parser.add_argument(
            "--no-prune-source-exports",
            action="store_true",
            help=(
                "Disable automatic pruning of moved names from the source module's static __all__ "
                "when --preserve-exports is not set"
            ),
        )
        parser.add_argument(
            "--docstring",
            default=None,
            help="Optional module docstring for a newly created destination module",
        )
        parser.add_argument(
            "--wire-package-init",
            action="store_true",
            help=(
                "Register the destination submodule in its package __init__.py "
                "(creating the __init__.py atomically if absent) so import-time "
                "registrations fire on package import"
            ),
        )
        parser.add_argument(
            "--import-destination-from-source",
            action="store_true",
            help=(
                "Emit a runtime import of the destination module in the source module "
                "so importing the source continues executing destination import-time registrations"
            ),
        )
        parser.add_argument(
            "--existing-destination-owner",
            action="store_true",
            help=(
                "Allow moving registered declarations into an existing runtime-imported "
                "destination owner (or a destination that already runtime-imports the source) "
                "without adding a reverse import in the source"
            ),
        )
        parser.add_argument(
            "--extract-base-below-subclasses",
            action="store_true",
            help=(
                "Extract a registering base class below concrete subclasses that remain in "
                "source (source runtime-imports destination; source subclasses stay loaded "
                "via source's own callers/package without upward destination->source imports)"
            ),
        )
        parser.add_argument(
            "--registration-anchor",
            dest="registration_anchors",
            action="append",
            default=[],
            help=(
                "Module every importer of the source's package loads (e.g. pkg/__init__.py); "
                "it runtime-imports the source so subclasses left there still register. With no "
                "other wiring flag it also runtime-imports the destination when moved declarations "
                "register at import, once every registry reader is proved to load it first. Repeatable"
            ),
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
        )


class MoveCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "move"
    help_text = (
        "Relocate a whole Python module to a new or existing (--into-existing) path "
        "and rewrite all repo importers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module file path")
        parser.add_argument("destination", help="Destination Python module file path")
        parser.add_argument(
            "--into-existing",
            action="store_true",
            help=(
                "Cut over to an already-existing destination module (e.g. merged external "
                "submodule): prove every imported symbol exists there, delete source, and "
                "retarget all consumers without overwriting destination"
            ),
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return relocate_module_operation(
            args.source,
            args.destination,
            allow_existing_destination=bool(args.into_existing),
        )


class MovePackageCodemodVerb(CodemodCliVerb):
    verb_name = "move-package"
    help_text = (
        "Relocate an entire Python package directory topologically (upstream-first) "
        "to a new or existing (--into-existing) package and rewrite all repo importers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source_dir", help="Source Python package directory path")
        parser.add_argument(
            "destination_dir", help="Destination Python package directory path"
        )
        parser.add_argument(
            "--into-existing",
            action="store_true",
            help=(
                "Cut over every module in source_dir to already-merged counterparts under "
                "destination_dir (e.g. external submodule): prove symbol coverage, delete "
                "source_dir modules, and retarget all consumers without touching destination_dir"
            ),
        )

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


class HoistBaseCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "hoist-base"
    help_text = (
        "Hoist a capability base onto a common ancestor and prune redundant direct "
        "descendant bases and unused imports"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the common base class")
        parser.add_argument("target_class", help="Qualname of the common base class")
        parser.add_argument("base_file", help="Python file declaring the hoisted capability base")
        parser.add_argument("base_class", help="Qualname of the hoisted capability base")
        parser.add_argument(
            "--prepend",
            action="store_true",
            help="Prepend the hoisted base before existing bases on the common ancestor",
        )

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
    help_text = (
        "Replace one base of a class with another class (scanned or installed), "
        "proving C3 and member owners, wiring the import and pruning the old one"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Class to rebase: `file.py:Class` or `pkg.mod:Class`")
        parser.add_argument(
            "--from", dest="old_base", required=True,
            help="The base to replace: `pkg.mod:Base`, `pkg.mod.Base` or `file.py:Base`",
        )
        parser.add_argument(
            "--to", dest="new_base", required=True,
            help="The base to put in its place: `pkg.mod:Base`, `pkg.mod.Base` or `file.py:Base`",
        )

    @classmethod
    def build_operations(
        cls,
        args: argparse.Namespace,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[RefactorRecipeOperation, ...]:
        return (
            rebase_class_operation(args.target, args.old_base, args.new_base, snapshot=snapshot),
        )


class AdoptMixinCodemodVerb(CodemodCliVerb):
    verb_name = "adopt-mixin"
    help_text = (
        "Add a shared mixin base to target classes, wire imports, drop redundant "
        "overrides, and prune newly-unused imports atomically"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--base",
            required=True,
            help="Mixin base class as `path/to/file.py:Mixin` or `pkg.mod:Mixin`",
        )
        parser.add_argument(
            "--targets",
            nargs="+",
            action="extend",
            required=True,
            help="Target class(es) adopting the mixin (`file.py:ClassA` or `pkg.mod:ClassA`)",
        )
        parser.add_argument(
            "--drop-method",
            "--drop-member",
            dest="drop_methods",
            action="append",
            default=[],
            help="Repeatable/comma-separated redundant method or attribute name(s) to delete from adopters",
        )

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


class ExtractMixinCodemodVerb(CodemodCliVerb):
    verb_name = "extract-mixin"
    help_text = (
        "Extract members from one class or identical declarations from several classes into a new mixin "
        "(in a new or existing module) and make each class compose it, proving C3, "
        "every member's owner, dataclass field order (kw_only) and imports"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--members", required=True, action="append",
            help="Comma-separated members to move; additional --from classes must declare them identically",
        )
        parser.add_argument(
            "--from", dest="sources", required=True, action="append",
            help="Comma-separated classes (`Class` when unique, `pkg.mod.Class`, `pkg.mod:Class` "
            "or `file.py:Class`); the first one's copy becomes the mixin's",
        )
        parser.add_argument(
            "--to", dest="destination", required=True,
            help="`path/to/module.py:Mixin`; the module is created when it does not exist",
        )
        parser.add_argument(
            "--doc", default="",
            help="The mixin's one-line docstring: what it owns (default names the selected members)",
        )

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
            ),
        )


def _class_symbol(spec: str, snapshot: CodemodSourceSnapshot) -> str:
    """A base's qualified name: `pkg.mod.Class` as written (an installed class
    included), else resolved as `_resolve_class_reference` resolves it."""

    if "." in spec and ":" not in spec:
        return spec
    return ResolvedClassTarget.from_rewrite_target(
        snapshot, _resolve_class_reference(spec, snapshot)
    ).required_symbol(snapshot)


class ComposeBasesCodemodVerb(CodemodCliVerb):
    verb_name = "compose-bases"
    help_text = (
        "Declare one class composing a base subset several classes list and put it in "
        "each class's bases in the subset's place, proving every MRO lookup unchanged"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--bases", required=True, action="append",
            help="Comma-separated bases every --from class lists (`Class`, `file.py:Class`, "
            "`pkg.mod:Class` or `pkg.mod.Class`)",
        )
        parser.add_argument(
            "--from", dest="sources", required=True, action="append",
            help="Comma-separated classes listing every --bases class",
        )
        parser.add_argument(
            "--to", dest="destination", required=True,
            help="`path/to/module.py:Composite`; the module is created when it does not exist",
        )
        parser.add_argument(
            "--doc", default="",
            help="The composite's one-line docstring: what it is (default names the bases)",
        )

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
            ),
        )


def _add_annotation_import_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--annotation",
        default=None,
        help="Optional replacement type annotation expression",
    )
    parser.add_argument(
        "--add-import",
        default=None,
        help="Optional import statement added to files whose annotation is updated",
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


class BindLeadingArgCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "bind-leading-arg"
    help_text = (
        "Bind a parameter every family method takes right after its receiver into a copy of "
        "the receiver: `h.m(root)` becomes `h.at(root).m()`, and method bodies read `self.root`"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the family base")
        parser.add_argument("target_class", help="Qualname of the family base")
        parser.add_argument("parameter", help="The parameter to bind")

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
        "Inline a method whose body only forwards one call at every call site, then delete it"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class")
        parser.add_argument("target_class", help="Qualname of the declaring class")
        parser.add_argument("method_name", help="The forwarding method to inline")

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


class RenameMemberCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "rename-member"
    help_text = (
        "Rename a class member across its family, typed reads, and dataclass constructor kwargs "
        "(optionally updating its annotation)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class")
        parser.add_argument("target_class", help="Qualname of the declaring class")
        parser.add_argument("member_name", help="Existing member name")
        parser.add_argument("new_name", help="Replacement member name")
        _add_annotation_import_flags(parser)

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return rename_class_member_operation(
            args.target_file,
            args.target_class,
            args.member_name,
            args.new_name,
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


class RenameParamCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "rename-param"
    help_text = (
        "Rename a function or method parameter across its declaration, body, family overrides, "
        "and proved keyword call sites (optionally updating its annotation)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the function or method")
        parser.add_argument(
            "target_qualname",
            help="Function name or Class.method qualname",
        )
        parser.add_argument("parameter_name", help="Existing parameter name")
        parser.add_argument("new_name", help="Replacement parameter name")
        _add_annotation_import_flags(parser)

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


class ReplacePatternCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "replace-pattern"
    help_text = (
        "Structurally match and rewrite an AST expression pattern ($X metavariables) across modules "
        "with automatic import insertion and dead-import pruning"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "pattern",
            help="Python expression template with $VAR metavariables",
        )
        parser.add_argument(
            "replacement",
            help="Replacement expression template referencing matched $VAR metavariables",
        )
        parser.add_argument(
            "--bound-from",
            default=None,
            help="Optional producer expression that the primary $VAR local must be assigned from",
        )
        parser.add_argument(
            "--add-import",
            default=None,
            help="Optional import statement added to every modified module",
        )
        parser.add_argument(
            "--no-prune-unused-imports",
            action="store_true",
            help="Disable automatic removal of imports whose last module reference was replaced",
        )
        parser.add_argument(
            "--file",
            action="append",
            default=[],
            help="Restrict rewrites to specific Python file(s) (default: all modules under --root)",
        )
        parser.add_argument(
            "--drop-dead-del",
            action="store_true",
            help=(
                "Remove a `del x` the replacement reads x after, in the same scope, when no "
                "original code reads x after it; any other `del` stays (and still refuses)"
            ),
        )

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
        "Convert a free function into a frozen dataclass parameter object + method, "
        "delete the old free function with zero shims, and rewrite all proved callers"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_path", help="Python file declaring the free function")
        parser.add_argument("function_name", help="Top-level function name to replace")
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


def _registered_codemod_verbs() -> dict[str, type[CodemodCliVerb]]:
    return {
        verb.verb_name: verb
        for verb in sorted(
            CodemodCliVerb.concrete_members(), key=lambda item: item.verb_name
        )
    }


def _add_shared_codemod_flags(
    parser: argparse.ArgumentParser,
    *,
    suppress_defaults: bool = False,
) -> None:
    def _default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument(
        "--root",
        action="append",
        default=_default([]),
        help="Repository root(s) to rewrite imports across (default: .)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        default=_default(False),
        help="Write the proved edits to disk (default: dry-run simulation)",
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        default=_default(False),
        help="Print unified diff for all created/modified/deleted files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=_default(False),
        help="Emit structured JSON execution report",
    )
    parser.add_argument(
        "--exclude-tests",
        action="store_true",
        default=_default(False),
        help="Skip test files when rewriting imports (default: include tests)",
    )
    parser.add_argument(
        "--exclude-path",
        action="append",
        default=_default([]),
        help="Path(s) or directory subtrees to exclude from the codemod snapshot",
    )
    parser.add_argument(
        "--no-auto-context",
        action="store_true",
        default=_default(False),
        help="Keep exact --root paths without widening to enclosing package roots",
    )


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
            + "\n\nSeveral steps over one parse, in Python:\n"
            "  from nominal_refactor_advisor.codemod import run_codemod, extract_symbol_closure_operation, relocate_module_operation\n"
            "  run_codemod([extract_symbol_closure_operation('pkg/a.py', 'pkg/b.py', ('Sym',)),\n"
            "               relocate_module_operation('pkg/b.py', 'pkg/sub/b.py')], paths='.', apply=True)"
        ),
    )
    _add_shared_codemod_flags(parser, suppress_defaults=False)
    subparsers = parser.add_subparsers(dest="verb", metavar="VERB")
    for verb_name, verb_cls in _registered_codemod_verbs().items():
        sub = subparsers.add_parser(
            verb_name,
            help=verb_cls.help_text,
            description=verb_cls.help_text,
        )
        _add_shared_codemod_flags(sub, suppress_defaults=True)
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

    return _execute_codemod_argv(CodemodInvocation(
        ("codemod", *argv), args, verb_cls, submitted_options=execution_options,
    ))


@dataclass(frozen=True)
class SubmittedCodemodExecutionOptions(ExecutionOptions):
    """The native codemod entry's normalized reader and publication choices."""

    roots: tuple[str, ...]
    source_policy: PythonSourcePathPolicy
    verb: type[CodemodCliVerb]
    auto_context: bool
    exclude_paths: tuple[str, ...]
    apply: bool
    json: bool
    diff: bool

    def invoke(self) -> int:
        return run_codemod_argv(tuple(sys.argv[2:]), execution_options=self)


@dataclass(frozen=True)
class CodemodInvocation(AnalysisInvocation):
    argv: tuple[str, ...]
    args: argparse.Namespace
    verb_cls: type[CodemodCliVerb]
    submitted_options: SubmittedCodemodExecutionOptions | None = field(default=None, kw_only=True)

    @cached_property
    def execution_options(self) -> SubmittedCodemodExecutionOptions:
        if self.submitted_options is not None:
            return self.submitted_options
        inputs = PythonModuleInputs.current()
        return SubmittedCodemodExecutionOptions(
            roots=tuple(
                str(inputs.normalized_path(Path(root)))
                for root in (self.args.root if self.args.root else (".",))
            ),
            source_policy=PythonSourcePathPolicy(include_tests=not bool(self.args.exclude_tests)),
            verb=self.verb_cls,
            auto_context=not bool(self.args.no_auto_context),
            exclude_paths=tuple(
                str(inputs.normalized_path(Path(path)))
                for path in (self.args.exclude_path if self.args.exclude_path else ())
            ),
            apply=bool(self.args.apply), json=bool(self.args.json), diff=bool(self.args.diff),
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
            auto_context=self.execution_options.auto_context,
        )

    @property
    def analysis_roots(self) -> tuple[Path, ...]:
        return self.path_scope.analysis_roots

    @property
    def cache_root(self) -> Path:
        return self.path_scope.primary_analysis_root


@heavy_run
def _execute_codemod_argv(invocation: CodemodInvocation) -> int:
    """Only a parsed executable command enters heavy admission."""
    args = invocation.args
    options = invocation.execution_options
    verb_cls = options.verb
    roots = options.roots
    try:
        with CodemodProgress.run():
            CodemodProgress.phase(f"parsing {', '.join(map(str, roots))}")
            snapshot = snapshot_from_paths(
                roots,
                include_tests=options.source_policy.include_tests,
                auto_context=options.auto_context,
                exclude_paths=options.exclude_paths,
            )
            CodemodProgress.phase(f"parsed {len(snapshot.parsed_modules)} modules; proving `{args.verb}`")
            operations = verb_cls.build_operations(args, snapshot)
            result = run_codemod(
                operations,
                apply=options.apply,
                snapshot=snapshot,
            )
    except (
        CodemodOperationPreflightError,
        CodemodPlanPreflightError,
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
    deleted = result.deleted_file_paths
    modified = tuple(
        path for path in result.changed_file_paths if path not in set(created)
    )
    if options.json:
        payload: dict[str, object] = {
            "ok": result.is_clean,
            "applied": result.applied,
            "operation": (
                json_report_object(operations[0])
                if len(operations) == 1
                else [json_report_object(operation) for operation in operations]
            ),
            "created_files": list(created),
            "modified_files": list(modified),
            "deleted_files": list(deleted),
            "written_files": list(result.written_paths),
        }
        if options.diff:
            payload["unified_diff"] = result.unified_diff()
        print(json.dumps(payload, indent=2))
        return 0 if result.is_clean else 1

    mode_label = "APPLIED" if result.applied else "DRY-RUN"
    operation_label = (
        operations[0].operation_key()
        if len(operations) == 1
        else f"{verb_cls.verb_name} ({len(operations)} stages)"
    )
    print(
        f"{mode_label} {operation_label}: "
        f"{len(created)} created, {len(modified)} modified, {len(deleted)} deleted"
    )
    for path in created:
        print(f"  + {_relative_display(path, cwd)}")
    for path in modified:
        print(f"  ~ {_relative_display(path, cwd)}")
    for path in deleted:
        print(f"  - {_relative_display(path, cwd)}")
    if not result.applied:
        print("Re-run with --apply to write these edits.")
    if options.diff:
        diff_text = result.unified_diff()
        if diff_text:
            print(diff_text, end="" if diff_text.endswith("\n") else "\n")
    return 0 if result.is_clean else 1
