"""Native Python codemod execution surface and direct `nra codemod <verb>` CLI.

Provides typed Python helpers (`run_codemod`, `extract_symbol_closure`,
`relocate_module`, `dissolve_module`) and direct CLI subcommands so callers
compose, preflight, and apply multi-stage codemods in native Python without
serializing intermediate JSON plan files.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from abc import ABC, abstractmethod
from typing import ClassVar

from nominal_refactor_advisor.analysis import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    PythonSourcePathPolicy,
    parse_python_module_roots,
)
from nominal_refactor_advisor.codemod_module_declarations import (
    ModuleSymbolTable,
)
from nominal_refactor_advisor.codemod_operations import (
    RefactorRecipeOperation,
)
from nominal_refactor_advisor.codemod_scope_validation import (
    CodemodLexicalScopeError,
)
from nominal_refactor_advisor.codemod_selector_models import (
    SourceRewriteTarget,
)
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
from nominal_refactor_advisor.refactors.class_base import (
    DeleteUnusedBaseOperation,
    HoistSharedBaseOperation,
)
from nominal_refactor_advisor.refactors.expression_pattern import (
    ReplaceExpressionPatternOperation,
)
from nominal_refactor_advisor.refactors.member_rename import (
    RenameClassMemberOperation,
)
from nominal_refactor_advisor.refactors.module_move import (
    DependencyClosureModuleSymbolSelectionOperationABC,
    DestinationRegistrationWiring,
    DissolveModuleOperation,
    ExtractSymbolClosureToNewModuleOperation,
    MoveSymbolClosureToModuleOperation,
    RelocateModuleToNewModuleOperation,
    RelocateSymbolClosureToModuleOperation,
    RelocateSymbolClosureToNewModuleOperation,
)
from nominal_refactor_advisor.refactors.parameter_object import (
    IntroduceParameterObjectOperation,
)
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
    resolved = file_path.resolve()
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
    resolved_requested = tuple(root.resolve() for root in requested_roots)
    if not any(root.is_dir() for root in resolved_requested):
        return analysis_roots
    requested_set = frozenset(resolved_requested)
    refined: list[Path] = []
    seen: set[Path] = set()
    for root in analysis_roots:
        resolved = root.resolve()
        if resolved not in requested_set and resolved.is_dir():
            children = tuple(
                req
                for req in resolved_requested
                if req != resolved and req.is_relative_to(resolved)
            )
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
    missing = [str(root) for root in requested_roots if not root.exists()]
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
    excluded_roots = tuple(Path(path).resolve() for path in exclude_paths)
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
    try:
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
    registration_wiring: type[DestinationRegistrationWiring] | None = None,
    rationale: str = "",
) -> DependencyClosureModuleSymbolSelectionOperationABC:
    """Build the canonical closure-move operation for carving symbols out of a module.

    Defaults to relocating bindings with zero compatibility re-exports (`TIME-3`).
    Pass `preserve_exports=True` only when external callers require source re-exports.
    Pass `wire_package_init=True`, `import_destination_from_source=True`, or
    `existing_destination_owner=True` (or a `DestinationRegistrationWiring` case)
    to declare runtime registration import wiring atomically.
    """

    root_names = tuple(dict.fromkeys(roots))
    if not root_names:
        raise ValueError("roots must contain at least one top-level symbol name")
    stop_names = tuple(dict.fromkeys(stop_at))
    resolved_wiring = (
        registration_wiring
        if registration_wiring is not None
        else DestinationRegistrationWiring.from_options(
            wire_package_init=wire_package_init,
            import_destination_from_source=import_destination_from_source,
            existing_destination_owner=existing_destination_owner,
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
                rationale=rationale,
            )
        return RelocateSymbolClosureToModuleOperation(
            target=target,
            destination_path=resolved_destination,
            root_symbol_qualnames=root_names,
            maximum_moved_symbol_count=max_symbols,
            stop_at_source_symbols=stop_names,
            registration_wiring=resolved_wiring,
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


def relocate_module_operation(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    rationale: str = "",
) -> RelocateModuleToNewModuleOperation:
    """Build a whole-module relocation operation that rewrites every importer."""

    return RelocateModuleToNewModuleOperation(
        target=SourceRewriteTarget(file_path=_resolved_posix(source_path)),
        destination_path=_resolved_posix(destination_path),
        rationale=rationale,
    )


def relocate_module(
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
    """Relocate a whole Python module into a new location and rewrite all callers."""

    return run_codemod(
        relocate_module_operation(source_path, destination_path),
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
    rationale: str = "",
) -> tuple[RelocateModuleToNewModuleOperation, ...]:
    """Emit dependency-ordered whole-module relocations for an entire package directory.

    Modules inside `source_dir` are topologically sorted upstream-first via
    `SourceModuleImportGraph` so intra-subtree imports never trigger cross-repo
    import cycles, and missing destination `__init__.py` files are created
    automatically (then populated when `source_dir`'s own `__init__.py` moves).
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
    return tuple(
        relocate_module_operation(
            file_path,
            destination_root / Path(file_path).resolve().relative_to(source_root),
            rationale=rationale,
        )
        for file_path in ordered_paths
    )


def relocate_package(
    source_dir: str | Path,
    destination_dir: str | Path,
    *,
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


def replace_expression_pattern_operation(
    pattern_source: str,
    replacement_source: str,
    *,
    bound_from_source: str | None = None,
    add_import: str | None = None,
    prune_unused_imports: bool = True,
    file_paths: Iterable[str | Path] = (),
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


class CodemodCliVerb(ABC):
    """One direct `nra codemod <verb>` subcommand."""

    verb_name: ClassVar[str]
    help_text: ClassVar[str]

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
        )


class MoveCodemodVerb(SingleOperationCodemodVerb):
    verb_name = "move"
    help_text = "Relocate a whole Python module to a new path and rewrite all repo importers"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module file path")
        parser.add_argument("destination", help="New Python module file path")

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return relocate_module_operation(args.source, args.destination)


class MovePackageCodemodVerb(CodemodCliVerb):
    verb_name = "move-package"
    help_text = (
        "Relocate an entire Python package directory topologically (upstream-first) "
        "and rewrite all repo importers across roots"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source_dir", help="Source Python package directory path")
        parser.add_argument(
            "destination_dir", help="Destination Python package directory path"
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
            help="Optional successor module path",
        )
        parser.add_argument(
            "--peer",
            action="append",
            default=[],
            help="Repeatable peer module path receiving dissolved symbols",
        )

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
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

    @classmethod
    def build_operation(cls, args: argparse.Namespace) -> RefactorRecipeOperation:
        return replace_expression_pattern_operation(
            args.pattern,
            args.replacement,
            bound_from_source=args.bound_from,
            add_import=args.add_import,
            prune_unused_imports=not bool(args.no_prune_unused_imports),
            file_paths=tuple(args.file),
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


def _concrete_codemod_verbs(
    base: type[CodemodCliVerb],
) -> list[type[CodemodCliVerb]]:
    verbs: list[type[CodemodCliVerb]] = []
    for sub in base.__subclasses__():
        if not sub.__abstractmethods__:
            verbs.append(sub)
        verbs.extend(_concrete_codemod_verbs(sub))
    return verbs


def _registered_codemod_verbs() -> dict[str, type[CodemodCliVerb]]:
    return {
        verb.verb_name: verb
        for verb in sorted(
            _concrete_codemod_verbs(CodemodCliVerb), key=lambda item: item.verb_name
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
        prog="nra codemod",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Direct proof-checked repo-wide codemods (dry-run by default; add --apply to write).\n\n"
            "1. Carve & Move (zero TIME-3 re-export shims by default):\n"
            "  nra codemod extract pkg/monolith.py pkg/wire.py --roots WireCodec,parse_wire --apply\n"
            "  nra codemod extract pkg/teachers.py pkg/cache.py --roots FeatureCache --stop FeatureTeacher --apply\n"
            "  nra codemod move pkg/flat_helper.py pkg/subpkg/helper.py --apply\n"
            "  nra codemod move-package pkg/old_subpkg pkg/new_subpkg --apply\n"
            "  nra codemod dissolve pkg/old_facade.py --successor pkg/new_owner.py --apply\n\n"
            "2. Rename & Rewrite (typed AST & family-aware):\n"
            "  nra codemod rename-member pkg/models.py BaseRecord old_field new_field --apply\n"
            "  nra codemod rename-param pkg/runner.py run_stage old_arg new_arg --apply\n"
            "  nra codemod replace-pattern 'json.dumps($X)' 'compact_json($X)' --add-import 'from pkg.wire import compact_json' --apply\n\n"
            "3. Hoist & Collapse:\n"
            "  nra codemod hoist-base pkg/base.py SharedBase pkg/mixin.py CapabilityMixin --apply\n"
            "  nra codemod introduce-param-object pkg/build.py build_corpus CorpusSpec --base CacheInputs --apply\n\n"
            "Native Python (atomic multi-stage batches, zero JSON files, one shared parse snapshot):\n"
            "  from nominal_refactor_advisor.codemod import (\n"
            "      run_codemod, extract_symbol_closure_operation, relocate_module_operation, relocate_package_operations,\n"
            "  )\n"
            "  run_codemod([\n"
            "      extract_symbol_closure_operation('pkg/a.py', 'pkg/b.py', ('SymA',), stop_at=('Base',)),\n"
            "      relocate_module_operation('pkg/b.py', 'pkg/sub/b.py'),\n"
            "  ], paths='.', apply=True)"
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


def run_codemod_argv(argv: Sequence[str]) -> int:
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

    roots = tuple(args.root) if args.root else (".",)
    excluded = tuple(args.exclude_path) if args.exclude_path else ()
    try:
        snapshot = snapshot_from_paths(
            roots,
            include_tests=not bool(args.exclude_tests),
            auto_context=not bool(args.no_auto_context),
            exclude_paths=excluded,
        )
        operations = verb_cls.build_operations(args, snapshot)
        result = run_codemod(
            operations,
            apply=bool(args.apply),
            snapshot=snapshot,
        )
    except (
        CodemodOperationPreflightError,
        CodemodPlanPreflightError,
        FileNotFoundError,
        ValueError,
    ) as error:
        if args.json:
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
    if args.json:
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
        if args.diff:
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
    if args.diff:
        diff_text = result.unified_diff()
        if diff_text:
            print(diff_text, end="" if diff_text.endswith("\n") else "\n")
    return 0 if result.is_clean else 1
