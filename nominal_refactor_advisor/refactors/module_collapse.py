"""Whole dead-module deletion, atomic thin-module inlining, and newly-unused import pruning."""

from __future__ import annotations

import ast
import collections.abc
import os
import re
import typing
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    LoadContextProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
    collect_family_items,
)
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_paths import (
    SourcePathCandidateSet,
    SourcePathResolutionAuthority,
)
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodOperationPreflightReport,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceFileDeletion,
    SourceInsertion,
    SourceInsertionBoundary,
    SourceNodeSpan,
    SourceTextGeometry,
)
from nominal_refactor_advisor.codemod_module_declarations import is_script_guard
from nominal_refactor_advisor.codemod_spacing import SourceInsertionLayer
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.module_node_index import ModuleImportStatements
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.module_move import (
    DissolvedModuleReport,
    DissolveModuleOperation,
)
from nominal_refactor_advisor.refactors.module_move_redirects import (
    FilesReachingModule,
    ModuleNameRedirect,
)
from nominal_refactor_advisor.relocation_observations import _name_id_or_none
from nominal_refactor_advisor.restated_fact_observations import (
    ModuleReferenceFacts,
    ModuleReferenceFamily,
    ProjectEntryPoints,
    TestCollection,
    UnreachedModules,
)


_PACKAGE_ENTRY_FILENAMES: frozenset[str] = frozenset({"__init__.py", "__main__.py"})
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_TYPING_COLLECTIONS_ABC_REEXPORTS: frozenset[str] = frozenset(
    collections.abc.__all__
) & frozenset(typing.__all__)
MODULE_IDENTITY_BOUND_BASES: frozenset[str] = frozenset({"ModuleMembers", "Sealed"})
CLASS_MODULE_IDENTITY_HOOKS: frozenset[str] = frozenset(
    {"__init_subclass__", "validate_module_name"}
)
_METACLASS_MODULE_IDENTITY_HOOKS: frozenset[str] = frozenset({"__new__", "__init__"})
_MODULE_IDENTITY_ATTRS: frozenset[str] = frozenset({"__module__"})
_METACLASS_ROOT_BASES: frozenset[str] = frozenset({"type", "ABCMeta"})


class _ModuleIdentityDependencyProbe(ast.NodeVisitor):
    """Inspect class-creation hooks for `.__module__` reads and declarations for module globals."""

    def __init__(
        self,
        *,
        hook_names: frozenset[str] = frozenset(),
        sensitive_globals: frozenset[str] = frozenset(),
    ) -> None:
        self._hook_names = hook_names
        self._sensitive_globals = sensitive_globals
        self._active_hook = ""
        self.matched = ""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_hook_or_body(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_hook_or_body(node)

    def _visit_hook_or_body(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        if self.matched:
            return
        if self._hook_names:
            if not self._active_hook and node.name in self._hook_names:
                self._active_hook = node.name
                self.generic_visit(node)
                self._active_hook = ""
            return
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.matched or self._hook_names:
            return
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.matched:
            return
        if self._active_hook and node.attr in _MODULE_IDENTITY_ATTRS:
            self.matched = self._active_hook
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if self.matched or node.id not in self._sensitive_globals:
            return
        if LoadContextProbe.is_load_context(node.ctx):
            self.matched = node.id


def class_def_module_identity_hook(
    cls_node: ast.ClassDef,
    *,
    include_metaclass_hooks: bool = False,
) -> str | None:
    """Return hook method name if `cls_node` inspects `.__module__` at class-creation time."""

    hook_names = (
        CLASS_MODULE_IDENTITY_HOOKS | _METACLASS_MODULE_IDENTITY_HOOKS
        if include_metaclass_hooks
        else CLASS_MODULE_IDENTITY_HOOKS
    )
    probe = _ModuleIdentityDependencyProbe(hook_names=hook_names)
    for item in cls_node.body:
        probe.visit(item)
        if probe.matched:
            return probe.matched
    return None


def declarations_module_global_dependency(
    declarations: Sequence[ast.stmt],
    *,
    same_package: bool,
) -> str | None:
    """Return the first module-identity global (`__file__`, `__name__`, or cross-package `__package__`) read."""

    sensitive = frozenset({"__file__", "__name__"}) if same_package else frozenset(
        {"__file__", "__name__", "__package__"}
    )
    probe = _ModuleIdentityDependencyProbe(sensitive_globals=sensitive)
    for stmt in declarations:
        probe.visit(stmt)
        if probe.matched:
            return probe.matched
    return None


def _class_def_metaclass_name(cls_node: ast.ClassDef) -> str | None:
    for kw in cls_node.keywords:
        if kw.arg == "metaclass":
            return ExpressionReference.decoded(kw.value).terminal_name
    return None


def _top_level_class_defs(statements: Sequence[ast.stmt]) -> tuple[ast.ClassDef, ...]:
    classifier = _TopLevelStatementClassifier(allow_docstring=True)
    for idx, stmt in enumerate(statements):
        classifier.classify(stmt, is_first=(idx == 0))
    return tuple(classifier.class_defs)


def _snapshot_module_identity_classes(
    snapshot: CodemodSourceSnapshot,
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """Map scanned class symbols/names with module-identity hooks once per snapshot."""

    def _build() -> tuple[dict[str, str], dict[str, str]]:
        class_hooks: dict[str, str] = {}
        meta_hooks: dict[str, str] = {}
        for parsed in snapshot.parsed_modules:
            mod_name = parsed.module_name
            for cls_node in _top_level_class_defs(parsed.module.body):
                symbol = f"{mod_name}.{cls_node.name}"
                hook = class_def_module_identity_hook(cls_node)
                if hook:
                    class_hooks[symbol] = hook
                meta_hook = class_def_module_identity_hook(
                    cls_node, include_metaclass_hooks=True
                )
                if meta_hook and any(
                    ExpressionReference.decoded(base).terminal_name in _METACLASS_ROOT_BASES
                    for base in cls_node.bases
                ):
                    meta_hooks[symbol] = meta_hook
                    meta_hooks.setdefault(cls_node.name, meta_hook)
        return class_hooks, meta_hooks

    return snapshot.retained_operation_derivation(("module_identity_bound_classes",), _build)


def _require_no_module_identity_bound_declarations(
    snapshot: CodemodSourceSnapshot,
    source_parsed: ParsedModule,
    dest_parsed: ParsedModule,
    declarations: Sequence[ast.stmt],
    moved_classes: Sequence[ast.ClassDef],
) -> None:
    """Refuse moving classes or declarations whose runtime identity depends on defining module/stem."""

    source_module = source_parsed.module_name
    dest_module = dest_parsed.module_name
    same_package = source_module.rpartition(".")[0] == dest_module.rpartition(".")[0]
    global_dep = declarations_module_global_dependency(
        declarations, same_package=same_package
    )
    if global_dep:
        raise ValueError(
            f"cannot inline {source_module!r} into {dest_module!r}: "
            f"declaration reads module-bound global `{global_dep}`"
        )

    if not moved_classes:
        return

    verdicts = snapshot.class_overlap_verdicts
    class_hooks, meta_hooks = _snapshot_module_identity_classes(snapshot)
    for cls_node in moved_classes:
        cls_symbol = f"{source_module}.{cls_node.name}"
        ancestor_symbols: list[str] = []
        try:
            ancestor_symbols.extend(verdicts.linearized(cls_symbol))
        except (ValueError, NeedsInput):
            seen: set[str] = set()
            queue: list[str] = [cls_symbol]
            while queue:
                cur = queue.pop(0)
                if cur in seen:
                    continue
                seen.add(cur)
                ancestor_symbols.append(cur)
                anc_cls = verdicts.ancestor(cur)
                if anc_cls is not None:
                    queue.extend(anc_cls.resolved_base_symbols)

        candidate_base_names: list[str] = list(ancestor_symbols)
        for base_expr in cls_node.bases:
            leaf = ExpressionReference.decoded(base_expr).terminal_name
            if leaf:
                candidate_base_names.append(leaf)
        metaclass_names: list[str] = []
        own_meta = _class_def_metaclass_name(cls_node)
        if own_meta:
            metaclass_names.append(own_meta)

        for anc_sym in ancestor_symbols:
            hook = class_hooks.get(anc_sym)
            if hook:
                anc_name = anc_sym.rsplit(".", 1)[-1]
                raise ValueError(
                    f"cannot inline {source_module!r} into {dest_module!r}: "
                    f"`{cls_node.name}` inherits `{anc_name}` whose `{hook}` depends on `.__module__`"
                )
            anc_cls = verdicts.ancestor(anc_sym)
            if anc_cls is not None:
                candidate_base_names.extend(anc_cls.declared_base_names)
                if anc_cls.metaclass_names:
                    metaclass_names.extend(anc_cls.metaclass_names)

        for name in candidate_base_names:
            leaf = name.split("[", 1)[0].rsplit(".", 1)[-1]
            if leaf in MODULE_IDENTITY_BOUND_BASES:
                raise ValueError(
                    f"cannot inline {source_module!r} into {dest_module!r}: "
                    f"`{cls_node.name}` inherits module-identity base `{leaf}`"
                )
        for meta_name in metaclass_names:
            meta_leaf = meta_name.rsplit(".", 1)[-1]
            meta_hook = meta_hooks.get(meta_name) or meta_hooks.get(meta_leaf)
            if meta_hook:
                raise ValueError(
                    f"cannot inline {source_module!r} into {dest_module!r}: "
                    f"`{cls_node.name}` uses metaclass `{meta_leaf}` whose `{meta_hook}` depends on `.__module__`"
                )


def is_package_entry_path(file_path: str | Path) -> bool:
    """Whether `file_path` is a package entry module (`__init__.py` or `__main__.py`)."""

    return Path(file_path).name in _PACKAGE_ENTRY_FILENAMES


def _snapshot_module_reference_facts(
    snapshot: CodemodSourceSnapshot,
) -> tuple[ModuleReferenceFacts, ...]:
    """Collect `ModuleReferenceFamily` once per snapshot (using the disk family cache)."""

    def _build() -> tuple[ModuleReferenceFacts, ...]:
        modules = snapshot.parsed_modules
        CollectedFamilyCacheContext.preload_family_batches(modules, ModuleReferenceFamily)
        return tuple(
            fact
            for module in modules
            for fact in collect_family_items(module, ModuleReferenceFamily)
        )

    return snapshot.retained_operation_derivation(("module_reference_facts",), _build)


def _snapshot_unreached_modules(snapshot: CodemodSourceSnapshot) -> UnreachedModules:
    """Compute `UnreachedModules` once per snapshot for dead-module proofs."""

    return snapshot.retained_operation_derivation(
        ("unreached_modules",),
        lambda: UnreachedModules.from_facts(_snapshot_module_reference_facts(snapshot)),
    )


class _TypeCheckingTestVisitor(ast.NodeVisitor):
    """Identify `TYPE_CHECKING` / `typing.TYPE_CHECKING` test expressions."""

    def __init__(self) -> None:
        self.matched = False

    def visit_Name(self, node: ast.Name) -> None:
        self.matched = node.id == "TYPE_CHECKING"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.matched = node.attr == "TYPE_CHECKING"


def _is_type_checking_guard(stmt: ast.If) -> bool:
    if stmt.orelse:
        return False
    visitor = _TypeCheckingTestVisitor()
    visitor.visit(stmt.test)
    return visitor.matched


class _AllExportVisitor(ast.NodeVisitor):
    """Collect explicit `__all__` assignments and literal exported names."""

    def __init__(self) -> None:
        self.is_all = False
        self.names: set[str] = set()

    def _collect_value(self, value: ast.expr) -> None:
        try:
            evaluated = ast.literal_eval(value)
        except (ValueError, TypeError):
            return
        try:
            items = tuple(evaluated)
        except TypeError:
            return
        for item in items:
            try:
                self.names.add(item + "")
            except TypeError:
                continue

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        if _name_id_or_none(node.targets[0]) == "__all__":
            self.is_all = True
            self._collect_value(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _name_id_or_none(node.target) == "__all__":
            self.is_all = True
            if node.value:
                self._collect_value(node.value)


def _is_all_assignment(stmt: ast.stmt) -> bool:
    visitor = _AllExportVisitor()
    visitor.visit(stmt)
    return visitor.is_all


def _explicit_all_names(module: ast.Module) -> frozenset[str]:
    visitor = _AllExportVisitor()
    for stmt in module.body:
        visitor.visit(stmt)
    return frozenset(visitor.names)


class _ImportBodyCollector(ast.NodeVisitor):
    """Collect and partition import statements without `isinstance` switches."""

    def __init__(self) -> None:
        self.imports: list[ast.Import | ast.ImportFrom] = []
        self.plain_imports: list[ast.Import] = []
        self.from_imports: list[ast.ImportFrom] = []
        self.non_imports: list[ast.stmt] = []

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append(node)
        self.plain_imports.append(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports.append(node)
        self.from_imports.append(node)

    def generic_visit(self, node: ast.AST) -> None:
        self.non_imports.append(node)  # type: ignore[arg-type]


def _partition_import_statements(
    statements: Iterable[ast.Import | ast.ImportFrom],
) -> tuple[tuple[ast.Import, ...], tuple[ast.ImportFrom, ...]]:
    collector = _ImportBodyCollector()
    for stmt in statements:
        collector.visit(stmt)
    return tuple(collector.plain_imports), tuple(collector.from_imports)


class _FutureImportDetector(ast.NodeVisitor):
    """Detect `from __future__ import ...` statements without `isinstance` switches."""

    def __init__(self) -> None:
        self.is_future = False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.is_future = node.level == 0 and node.module == "__future__"


def _is_future_import_stmt(stmt: ast.Import | ast.ImportFrom) -> bool:
    detector = _FutureImportDetector()
    detector.visit(stmt)
    return detector.is_future


class _ModuleDocstringDetector(ast.NodeVisitor):
    """Detect whether a statement is a plain string-literal docstring expression."""

    def __init__(self) -> None:
        self.is_docstring = False

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            _ = node.value + ""  # type: ignore[operator]
            self.is_docstring = True
        except TypeError:
            self.is_docstring = False


def _is_module_docstring(stmt: ast.stmt) -> bool:
    detector = _ModuleDocstringDetector()
    detector.visit(stmt)
    return detector.is_docstring


class _TopLevelStatementClassifier(ast.NodeVisitor):
    """Classify one top-level module statement into imports, declarations, or side effects."""

    def __init__(self, *, allow_docstring: bool) -> None:
        self.allow_docstring = allow_docstring
        self.future_names: set[str] = set()
        self.runtime_imports: list[ast.Import | ast.ImportFrom] = []
        self.type_checking_imports: list[ast.Import | ast.ImportFrom] = []
        self.declarations: list[ast.stmt] = []
        self.class_defs: list[ast.ClassDef] = []
        self.declared_names: list[str] = []
        self.side_effect_lines: list[int] = []
        self._current_lineno = 1

    def classify(self, stmt: ast.stmt, *, is_first: bool) -> None:
        self._current_lineno = stmt.lineno
        if is_first and self.allow_docstring:
            if _is_module_docstring(stmt):
                return
        if _is_all_assignment(stmt):
            return
        self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        self.runtime_imports.append(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module == "__future__":
            for alias in node.names:
                self.future_names.add(alias.name)
            return
        self.runtime_imports.append(node)

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_guard(node):
            collector = _ImportBodyCollector()
            for child in node.body:
                collector.visit(child)
            if not collector.non_imports:
                self.type_checking_imports.extend(collector.imports)
                return
        self.side_effect_lines.append(node.lineno)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.declarations.append(node)
        self.class_defs.append(node)
        self.declared_names.append(node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.declarations.append(node)
        self.declared_names.append(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.declarations.append(node)
        self.declared_names.append(node.name)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self.declarations.append(node)
        self.declared_names.append(node.name.id)

    def visit_Assign(self, node: ast.Assign) -> None:
        target_names: list[str] = []
        for target in node.targets:
            target_id = _name_id_or_none(target)
            if target_id is None:
                self.side_effect_lines.append(node.lineno)
                return
            target_names.append(target_id)
        self.declarations.append(node)
        self.declared_names.extend(target_names)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_id = _name_id_or_none(node.target)
        if target_id is None:
            self.side_effect_lines.append(node.lineno)
            return
        self.declarations.append(node)
        self.declared_names.append(target_id)

    def visit_Pass(self, node: ast.Pass) -> None:
        del node

    def generic_visit(self, node: ast.AST) -> None:
        del node
        self.side_effect_lines.append(self._current_lineno)


def module_is_declaration_empty(module: ast.Module) -> bool:
    """Whether `module` declares no classes, functions, type aliases, or assignments."""

    classifier = _TopLevelStatementClassifier(allow_docstring=True)
    for idx, stmt in enumerate(module.body):
        classifier.classify(stmt, is_first=(idx == 0))
    return not classifier.declarations and not classifier.side_effect_lines


class _ReferencedIdentifierCollector(ast.NodeVisitor):
    """Collect every identifier name read by AST `Name` nodes or string annotations."""

    def __init__(
        self,
        *,
        defer_function_bodies: bool = False,
        defer_annotations: bool = False,
    ) -> None:
        self.names: set[str] = set()
        self._defer_function_bodies = defer_function_bodies
        self._defer_annotations = defer_annotations

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._defer_function_bodies:
            self.generic_visit(node)
            return
        skip_ids = {id(stmt) for stmt in node.body}
        if self._defer_annotations:
            skip_ids.add(id(node.returns))
        for child in ast.iter_child_nodes(node):
            if id(child) not in skip_ids:
                self.visit(child)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_arg(self, node: ast.arg) -> None:
        if not self._defer_annotations:
            self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if not self._defer_function_bodies:
            self.generic_visit(node)
            return
        self.visit(node.args)

    def visit_Name(self, node: ast.Name) -> None:
        self.names.add(node.id)

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            self.names.update(_IDENT_RE.findall(node.value))  # type: ignore[arg-type]
        except TypeError:
            pass


def _referenced_names_in_nodes(
    nodes: Iterable[ast.AST],
    *,
    defer_function_bodies: bool = False,
    defer_annotations: bool = False,
) -> frozenset[str]:
    """All identifier names read by AST `Name` nodes or string forward annotations."""

    collector = _ReferencedIdentifierCollector(
        defer_function_bodies=defer_function_bodies,
        defer_annotations=defer_annotations,
    )
    for root in nodes:
        collector.visit(root)
    return frozenset(collector.names)


class _NonImportTopLevelCollector(ast.NodeVisitor):
    """Collect every top-level statement outside import blocks."""

    def __init__(self) -> None:
        self.nodes: list[ast.AST] = []

    def visit_Import(self, node: ast.Import) -> None:
        del node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        del node

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_guard(node):
            body_collector = _ImportBodyCollector()
            for child in node.body:
                body_collector.visit(child)
            self.nodes.extend(body_collector.non_imports)
            return
        self.nodes.append(node)

    def generic_visit(self, node: ast.AST) -> None:
        self.nodes.append(node)


def _referenced_names_outside_imports(module: ast.Module) -> frozenset[str]:
    """Every identifier read outside top-level import statements (incl. string annotations)."""

    collector = _NonImportTopLevelCollector()
    for stmt in module.body:
        collector.visit(stmt)
    return _referenced_names_in_nodes(collector.nodes)


def _statement_has_suppression_comment(source_lines: tuple[str, ...], stmt: ast.stmt) -> bool:
    start = max(stmt.lineno - 1, 0)
    end = min(stmt.end_lineno or stmt.lineno, len(source_lines))
    for line in source_lines[start:end]:
        lower = line.lower()
        if "# noqa" in lower or "# type: ignore" in lower:
            return True
    return False


def _prunable_top_level_import_bindings(
    parsed: ParsedModule,
    snapshot: CodemodSourceSnapshot,
) -> dict[ModuleImportScope, tuple[str, ...]]:
    """Top-level imported bound names eligible for unused-import pruning."""

    module = parsed.module
    source_lines = tuple(parsed.source.splitlines())
    protected = _explicit_all_names(module) | snapshot.names_imported_from_module(
        parsed.file_path,
        parsed.module_name,
    )
    by_scope: dict[ModuleImportScope, list[str]] = {}
    for scope in ModuleImportScope:
        eligible: list[str] = []
        for stmt in scope.import_statements(module):
            if _is_future_import_stmt(stmt):
                continue
            if _statement_has_suppression_comment(source_lines, stmt):
                continue
            projection = ImportBoundNameProjection(stmt)
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                # Explicit PEP-484 re-export (`from m import X as X` / `import m as m`).
                if bool(alias.asname) and alias.asname == alias.name:
                    continue
                bound = projection.alias_bound_name(alias)
                if bound in protected:
                    continue
                eligible.append(bound)
        if eligible:
            by_scope[scope] = eligible
    return {scope: tuple(dict.fromkeys(names)) for scope, names in by_scope.items()}


def reexport_blocked_unused_imports(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    candidate_names: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return unused top-level imported bound names in `source_path` that
    `PruneUnusedImportsOperation` keeps alive solely because downstream modules
    import them from `source_path`."""

    parsed = snapshot.parsed_module_for_source_path(source_path)
    downstream = snapshot.names_imported_from_module(source_path, parsed.module_name)
    if not downstream:
        return ()
    protected = _referenced_names_outside_imports(parsed.module) | _explicit_all_names(
        parsed.module
    )
    allowed = frozenset(candidate_names) if candidate_names else None
    source_lines = tuple(parsed.source.splitlines())
    blocked: list[str] = []
    for scope in ModuleImportScope:
        for stmt in scope.import_statements(parsed.module):
            if _is_future_import_stmt(stmt) or _statement_has_suppression_comment(
                source_lines, stmt
            ):
                continue
            projection = ImportBoundNameProjection(stmt)
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                if bool(alias.asname) and alias.asname == alias.name:
                    continue
                bound = projection.alias_bound_name(alias)
                if bound not in downstream or bound in protected:
                    continue
                if allowed is not None and bound not in allowed:
                    continue
                blocked.append(bound)
    return tuple(dict.fromkeys(blocked))


def newly_unused_import_names(
    *,
    before_mod: ParsedModule,
    after_mod: ParsedModule,
    snapshot: CodemodSourceSnapshot,
) -> tuple[str, ...]:
    """Import bound names that were read before a chain and became unused after it."""

    used_before = _referenced_names_outside_imports(before_mod.module)
    used_after = _referenced_names_outside_imports(after_mod.module)
    candidates_by_scope = _prunable_top_level_import_bindings(after_mod, snapshot)
    prunable: list[str] = []
    for names in candidates_by_scope.values():
        for name in names:
            if name in used_before and name not in used_after:
                prunable.append(name)
    return tuple(dict.fromkeys(prunable))


class _ImportSignatureFormatter(ast.NodeVisitor):
    """Canonical signature and absolute rendering for one top-level import alias."""

    def __init__(self, parsed: ParsedModule, alias: ast.alias) -> None:
        self.parsed = parsed
        self.alias = alias
        self.signature: tuple[str, str, str] = ("", "", "")
        self.rendered: str = ""
        self.targets: tuple[str, ...] = ()

    def visit_Import(self, node: ast.Import) -> None:
        del node
        as_suffix = f" as {self.alias.asname}" if self.alias.asname else ""
        self.signature = ("import", self.alias.name, "")
        self.rendered = f"import {self.alias.name}{as_suffix}"
        self.targets = (self.alias.name,)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved = self.parsed.module_path_identity.resolve_import_from_module(
            imported_module=node.module,
            level=node.level,
        )
        as_suffix = f" as {self.alias.asname}" if self.alias.asname else ""
        self.signature = ("from", resolved or (node.module or ""), self.alias.name)
        if resolved is None:
            raise ValueError(
                f"{self.parsed.file_path!r}:{node.lineno} has an unresolvable relative import"
            )
        self.rendered = f"from {resolved} import {self.alias.name}{as_suffix}"
        self.targets = (resolved, f"{resolved}.{self.alias.name}")


def _canonical_import_binding_signature(
    parsed: ParsedModule,
    stmt: ast.Import | ast.ImportFrom,
    alias: ast.alias,
) -> tuple[str, str, str]:
    """Normalized `(kind, resolved_module, imported_name)` for binding-equality checks."""

    formatter = _ImportSignatureFormatter(parsed, alias)
    formatter.visit(stmt)
    return formatter.signature


def _render_absolute_import_for_alias(
    parsed: ParsedModule,
    stmt: ast.Import | ast.ImportFrom,
    alias: ast.alias,
) -> tuple[str, tuple[str, ...]]:
    """Render one absolute import statement for `alias` plus its referenced module targets."""

    formatter = _ImportSignatureFormatter(parsed, alias)
    formatter.visit(stmt)
    return formatter.rendered, formatter.targets


def _top_level_import_signatures(
    parsed: ParsedModule,
) -> dict[str, tuple[tuple[str, str, str], ModuleImportScope]]:
    """Map every top-level bound import name to its canonical target signature and widest scope."""

    signatures: dict[str, tuple[tuple[str, str, str], ModuleImportScope]] = {}
    for scope in (ModuleImportScope.TYPE_CHECKING, ModuleImportScope.RUNTIME):
        for stmt in scope.import_statements(parsed.module):
            if _is_future_import_stmt(stmt):
                continue
            projection = ImportBoundNameProjection(stmt)
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound = projection.alias_bound_name(alias)
                signatures[bound] = (
                    _canonical_import_binding_signature(parsed, stmt, alias),
                    scope,
                )
    return signatures


def _module_binding_surface(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
) -> tuple[Mapping[str, tuple[tuple[str, str, str], ModuleImportScope]], frozenset[str]]:
    """Cached `(top_level_imports, local_declared_names)` for re-export chain resolution."""

    def _build() -> tuple[
        dict[str, tuple[tuple[str, str, str], ModuleImportScope]],
        frozenset[str],
    ]:
        parsed = snapshot.parsed_module_for_source_path(file_path)
        classifier = _TopLevelStatementClassifier(allow_docstring=True)
        for idx, stmt in enumerate(parsed.module.body):
            classifier.classify(stmt, is_first=(idx == 0))
        return _top_level_import_signatures(parsed), frozenset(classifier.declared_names)

    return snapshot.retained_operation_derivation(("module_binding_surface", file_path), _build)


def _resolve_canonical_import_signature(
    snapshot: CodemodSourceSnapshot,
    sig: tuple[str, str, str],
) -> tuple[str, str, str]:
    """Resolve stdlib `typing`/`collections.abc` aliases and scanned in-repo re-export chains."""

    current = sig
    seen: set[tuple[str, str, str]] = set()
    graph = snapshot.module_import_graph
    while current not in seen:
        seen.add(current)
        _kind, mod_name, symbol_name = current
        if not symbol_name:
            return current
        if mod_name == "typing" and symbol_name in _TYPING_COLLECTIONS_ABC_REEXPORTS:
            return (_kind, "collections.abc", symbol_name)
        source_file = graph.unique_source_file_for_module_name(mod_name)
        if source_file is None:
            return current
        imports_by_bound, declared_names = _module_binding_surface(
            snapshot, source_file.file_path
        )
        if symbol_name in declared_names:
            return current
        reexported = imports_by_bound.get(symbol_name)
        if reexported is None:
            return current
        current = reexported[0]
    return current


def _would_introduce_import_cycle_without_source(
    graph: SourceModuleImportGraph,
    *,
    dest_module: str,
    deleted_source_module: str,
    added_targets: Iterable[str],
) -> tuple[str, ...] | None:
    """Check whether adding `added_targets` to `dest_module` cycles after deleting `deleted_source_module`."""

    edges_by_mod = graph.import_edges_by_module
    known = graph.known_module_names
    new_targets = {
        target
        for raw in added_targets
        for target in graph.known_import_targets(raw)
        if target in known and target != dest_module and target != deleted_source_module
    }
    if not new_targets:
        return None
    for target in sorted(new_targets):
        visited: set[str] = {target}
        stack: list[tuple[str, tuple[str, ...]]] = [(target, (dest_module, target))]
        while stack:
            current, path = stack.pop()
            for nxt in edges_by_mod.get(current, ()):
                if nxt == deleted_source_module:
                    continue
                if nxt == dest_module:
                    return (*path, dest_module)
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, (*path, nxt)))
    return None


def _is_pure_top_level_import_stmt(stmt: ast.stmt) -> bool:
    collector = _NonImportTopLevelCollector()
    collector.visit(stmt)
    return not collector.nodes


def _top_level_import_stmt_matches(
    dest_parsed: ParsedModule,
    stmt: ast.stmt,
    *,
    source_module: str,
    referenced_by_decls: frozenset[str],
    carried_from_modules: frozenset[str],
) -> bool:
    """Whether top-level import statement/guard `stmt` must precede inlined declarations."""

    classifier = _TopLevelStatementClassifier(allow_docstring=False)
    classifier.classify(stmt, is_first=False)
    if classifier.declarations or classifier.side_effect_lines:
        return False
    plain_imports, from_imports = _partition_import_statements(
        (*classifier.runtime_imports, *classifier.type_checking_imports)
    )
    for plain_stmt in plain_imports:
        projection = ImportBoundNameProjection(plain_stmt)
        if any(projection.alias_bound_name(alias) in referenced_by_decls for alias in plain_stmt.names):
            return True
    identity = dest_parsed.module_path_identity
    for from_stmt in from_imports:
        resolved = (
            identity.resolve_import_from_module(
                imported_module=from_stmt.module,
                level=from_stmt.level,
            )
            or (from_stmt.module or "")
        )
        if resolved == source_module or resolved in carried_from_modules:
            return True
        projection = ImportBoundNameProjection(from_stmt)
        if any(projection.alias_bound_name(alias) in referenced_by_decls for alias in from_stmt.names):
            return True
    return False


def _eager_referenced_names(
    stmt: ast.stmt,
    *,
    future_annotations: bool,
) -> frozenset[str]:
    """Identifier names evaluated eagerly when `stmt` executes at module import time."""

    return _referenced_names_in_nodes(
        (stmt,),
        defer_function_bodies=True,
        defer_annotations=future_annotations,
    )


def _declaration_insertion_index_and_line(
    dest_parsed: ParsedModule,
    dest_source: str,
    *,
    source_module: str,
    referenced_by_decls: frozenset[str],
    carried_from_modules: frozenset[str],
) -> tuple[int, int]:
    """Return `(body_index, line)` after `dest_module`'s header and any later required imports."""

    geometry = SourceTextGeometry(dest_source)
    body = dest_parsed.module.body
    first_script_guard_idx = next(
        (idx for idx, stmt in enumerate(body) if is_script_guard(stmt)),
        None,
    )
    import_scan_end = first_script_guard_idx if first_script_guard_idx is not None else len(body)
    last_required_import_idx = -1
    for idx, stmt in enumerate(body[:import_scan_end]):
        if idx == 0 and _is_module_docstring(stmt):
            continue
        if _is_pure_top_level_import_stmt(stmt) and _top_level_import_stmt_matches(
            dest_parsed,
            stmt,
            source_module=source_module,
            referenced_by_decls=referenced_by_decls,
            carried_from_modules=carried_from_modules,
        ):
            last_required_import_idx = idx
    search_start = last_required_import_idx + 1 if last_required_import_idx >= 0 else 0
    for idx in range(search_start, import_scan_end):
        stmt = body[idx]
        if idx == 0 and _is_module_docstring(stmt):
            continue
        if not _is_pure_top_level_import_stmt(stmt):
            return idx, geometry.node_start_line(SourceNodeSpan(stmt, Include))
    if first_script_guard_idx is not None:
        guard_stmt = body[first_script_guard_idx]
        return first_script_guard_idx, geometry.node_start_line(SourceNodeSpan(guard_stmt, Include))
    return len(body), len(dest_source.splitlines()) + 1


def _extract_statement_block_source(
    source: str,
    declarations: tuple[ast.stmt, ...],
) -> tuple[str, ...]:
    """Slice original declaration source lines verbatim (preserving decorators and comments)."""

    geometry = SourceTextGeometry(source)
    lines = source.splitlines(keepends=True)
    blocks: list[str] = []
    for stmt in declarations:
        line_span = geometry.node_line_span(SourceNodeSpan(stmt, Include))
        block = "".join(lines[line_span.start_line - 1 : line_span.end_line])
        if block and not block.endswith("\n"):
            block += "\n"
        blocks.append(block)
    joined = "\n\n".join(blocks)
    return tuple(joined.splitlines(keepends=True))


def _actual_importer_paths(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    source_module: str,
) -> tuple[str, ...]:
    """Paths of other scanned modules that actually import `source_module` via AST."""

    return tuple(
        sorted(
            fact.file_path
            for fact in _snapshot_module_reference_facts(snapshot)
            if fact.file_path != source_path and source_module in fact.imported
        )
    )


def _enclosing_repo_root(path: Path) -> Path | None:
    """Nearest enclosing repository root (`pyproject.toml` or `.git`) for `path`, if any."""

    for parent in path.parents:
        if (parent / "pyproject.toml").is_file() or (parent / ".git").exists():
            return parent
    return None


def is_file_path_reached(
    file_path: str,
    reached_paths: set[str] | frozenset[str],
    *,
    stop_at: Path | None = None,
) -> bool:
    """True when `file_path` or an intra-repo enclosing directory appears in `reached_paths`."""
    if not reached_paths:
        return False
    path = Path(os.path.normpath(file_path))
    if str(path) in reached_paths:
        return True
    boundary = (
        Path(os.path.normpath(str(stop_at)))
        if stop_at is not None
        else _enclosing_repo_root(path)
    )
    for parent in path.parents:
        if boundary is not None and (parent == boundary or not parent.is_relative_to(boundary)):
            break
        if boundary is None and parent == parent.parent:
            break
        if str(parent) in reached_paths:
            return True
    return False


def _require_not_public_or_dynamic_entry(
    snapshot: CodemodSourceSnapshot,
    source_parsed: ParsedModule,
    *,
    verb_label: str,
    dest_parsed: ParsedModule | None = None,
    allow_public_prefixes: bool = False,
) -> None:
    """Refuse entry points, scripts, package-walked modules, tests, and string-named modules."""

    source_path = source_parsed.file_path
    source_module = source_parsed.module_name
    if Path(source_path).name in _PACKAGE_ENTRY_FILENAMES:
        raise ValueError(
            f"cannot {verb_label} package entry file {source_path!r} ({source_module!r})"
        )
    all_facts = _snapshot_module_reference_facts(snapshot)
    own_fact = next(
        (fact for fact in all_facts if fact.file_path == source_path),
        None,
    )
    if own_fact is not None and own_fact.runs_as_script:
        raise ValueError(
            f"cannot {verb_label} {source_module!r}: module has an `if __name__ == '__main__':` guard"
        )
    entry_points = ProjectEntryPoints.declared_for(Path(fact.file_path) for fact in all_facts)
    protected = (
        entry_points.protects_entry_point(source_module)
        if allow_public_prefixes
        else entry_points.protects(source_module)
    )
    if protected:
        reason = (
            "declared as a pyproject entry point"
            if allow_public_prefixes
            else "declared as a pyproject entry point or public-module (pass --allow-internal with --with to relax public-modules)"
        )
        raise ValueError(f"cannot {verb_label} {source_module!r}: {reason}")
    if TestCollection.declared_for(Path(source_path)).collects(source_path):
        raise ValueError(
            f"cannot {verb_label} {source_module!r}: collected as a test module"
        )
    for fact in all_facts:
        if fact.file_path == source_path:
            continue
        if source_module in fact.named:
            raise ValueError(
                f"cannot {verb_label} {source_module!r}: referenced by string in {fact.file_path!r}"
            )
        if fact.paths and is_file_path_reached(source_path, frozenset(fact.reached_files())):
            raise ValueError(
                f"cannot {verb_label} {source_module!r}: file path referenced in {fact.file_path!r}"
            )
        if fact.enumerated and not TestCollection.declared_for(Path(fact.file_path)).collects(
            fact.file_path
        ):
            for walk in fact.enumerated:
                if not (walk.walks(source_module) or walk.walks_file_path(source_path)):
                    continue
                if dest_parsed is not None and (
                    walk.walks(dest_parsed.module_name)
                    or walk.walks_file_path(dest_parsed.file_path)
                ):
                    continue
                raise ValueError(
                    f"cannot {verb_label} {source_module!r}: enumerated by a package walk in {fact.file_path!r}"
                )


@dataclass(frozen=True, kw_only=True)
class _ModuleDeletionOperation(RepositorySourceReprovedOperation):
    """Shared single-file deletion contract for dead-module and thin-module collapse operations."""

    deletion_action_label: ClassVar[str]

    def source_file_deletions(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileDeletion, ...]:
        source_path = self.required_source_path(context, self.operation_key())
        return (
            SourceFileDeletion(
                operation_type=type(self),
                file_path=source_path,
                rationale=self.rationale_text(f"{self.deletion_action_label} {source_path!r}."),
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DeleteDeadModuleOperation(_ModuleDeletionOperation):
    """Delete a dead non-entry module proved unreached across the repo and sibling consumers."""

    deletion_action_label: ClassVar[str] = "Delete dead module"

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.source_edits(context)
            source_path = self.required_source_path(context, self.operation_key())
        except CodemodOperationPreflightError as error:
            return (error.report,)
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=CodemodPreflightStatus.PASSED,
                message=f"Proved dead module {source_path!r} has zero importers, entry points, or dynamic loaders",
                detail=DissolvedModuleReport(
                    deleted_path=source_path,
                    owner_paths_by_name=(),
                ),
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        parsed = snapshot.parsed_module_for_source_path(source_path)
        source_module = parsed.module_name
        _require_not_public_or_dynamic_entry(
            snapshot, parsed, verb_label="delete dead module"
        )
        importers = _actual_importer_paths(snapshot, source_path, source_module)
        if importers:
            sample = ", ".join(importers[:4])
            raise ValueError(
                f"cannot delete {source_module!r}: imported by {len(importers)} module(s) ({sample})"
            )
        unreached = _snapshot_unreached_modules(snapshot)
        if source_module not in unreached.module_names:
            raise ValueError(
                f"cannot delete {source_module!r}: module is reached by an enclosing repo consumer, "
                "path reference, or generic module loader"
            )
        return ()


@dataclass(frozen=True, kw_only=True)
class InlineThinModuleOperation(_ModuleDeletionOperation):
    """Atomically fold a thin single-consumer (or --into target) module into its owner and delete it."""

    deletion_action_label: ClassVar[str] = "Inline thin module"

    destination_path: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    allow_internal: bool = codemod_payload_field(
        BooleanPayloadValueCodec(),
        default=False,
    )

    def _resolve_destination_path(
        self,
        snapshot: CodemodSourceSnapshot,
        source_parsed: ParsedModule,
    ) -> str:
        source_path = source_parsed.file_path
        source_module = source_parsed.module_name
        if self.destination_path is not None:
            resolved = SourcePathResolutionAuthority(
                requested_path=self.destination_path,
                candidate_set=SourcePathCandidateSet.from_paths(snapshot.source_file_paths),
            ).required_path()
            if resolved == source_path:
                raise ValueError(
                    f"inline_thin_module destination must differ from source: {source_path!r}"
                )
            return resolved
        importers = _actual_importer_paths(snapshot, source_path, source_module)
        if not importers:
            raise ValueError(
                f"{source_module!r} has 0 importers; use `delete-dead-module` instead"
            )
        if len(importers) > 1:
            sample = ", ".join(importers[:4])
            raise ValueError(
                f"{source_module!r} has {len(importers)} importers ({sample}); pass --into DEST to inline"
            )
        return importers[0]

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.source_edits(context)
            source_path = self.required_source_path(context, self.operation_key())
            snapshot = context.execution_snapshot()
            source_parsed = snapshot.parsed_module_for_source_path(source_path)
            dest_path = self._resolve_destination_path(snapshot, source_parsed)
        except CodemodOperationPreflightError as error:
            return (error.report,)
        classifier = _TopLevelStatementClassifier(allow_docstring=True)
        for idx, stmt in enumerate(source_parsed.module.body):
            classifier.classify(stmt, is_first=(idx == 0))
        moved = tuple((name, dest_path) for name in dict.fromkeys(classifier.declared_names))
        return (
            CodemodOperationPreflightReport(
                operation=self.operation_key(),
                status=CodemodPreflightStatus.PASSED,
                message=f"Inlined thin module {source_path!r} into {dest_path!r}",
                detail=DissolvedModuleReport(
                    deleted_path=source_path,
                    owner_paths_by_name=moved,
                ),
            ),
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        source_parsed = snapshot.parsed_module_for_source_path(source_path)
        source_module = source_parsed.module_name
        dest_path = self._resolve_destination_path(snapshot, source_parsed)
        dest_parsed = snapshot.parsed_module_for_source_path(dest_path)
        _require_not_public_or_dynamic_entry(
            snapshot,
            source_parsed,
            verb_label="inline thin module",
            dest_parsed=dest_parsed,
            allow_public_prefixes=self.allow_internal,
        )
        dest_module = dest_parsed.module_name

        source_classifier = _TopLevelStatementClassifier(allow_docstring=True)
        for idx, stmt in enumerate(source_parsed.module.body):
            source_classifier.classify(stmt, is_first=(idx == 0))
        if source_classifier.side_effect_lines:
            lines_text = ", ".join(str(line) for line in source_classifier.side_effect_lines[:4])
            raise ValueError(
                f"cannot inline {source_module!r}: top-level side-effect statement(s) at line(s) {lines_text}"
            )

        # Case A: pure re-export stub with zero local declarations -> delegate to DissolveModuleOperation.
        if not source_classifier.declarations:
            return DissolveModuleOperation(
                target=self.target,
                successor_path=dest_path,
                rationale=self.rationale,
            ).source_edits_from_snapshot(snapshot)

        _require_no_module_identity_bound_declarations(
            snapshot,
            source_parsed,
            dest_parsed,
            source_classifier.declarations,
            source_classifier.class_defs,
        )

        # Case B: atomic single-stage inline of declarations + imports into dest.
        dest_classifier = _TopLevelStatementClassifier(allow_docstring=True)
        for idx, stmt in enumerate(dest_parsed.module.body):
            dest_classifier.classify(stmt, is_first=(idx == 0))
        if (
            "annotations" in source_classifier.future_names
            and "annotations" not in dest_classifier.future_names
        ):
            raise ValueError(
                f"cannot inline {source_module!r} into {dest_module!r}: "
                f"{source_module!r} uses `from __future__ import annotations` while {dest_module!r} does not"
            )

        moved_names = tuple(dict.fromkeys(source_classifier.declared_names))
        moved_name_set = frozenset(moved_names)
        dest_declared_set = frozenset(dest_classifier.declared_names)
        decl_collisions = sorted(moved_name_set & dest_declared_set)
        if decl_collisions:
            raise ValueError(
                f"cannot inline {source_module!r} into {dest_module!r}: "
                f"top-level name collision on {', '.join(decl_collisions)}"
            )

        dest_import_sigs = _top_level_import_signatures(dest_parsed)
        dest_source_import_removals, dest_imported_from_source = (
            self._validate_and_remove_dest_source_imports(
                dest_parsed=dest_parsed,
                source_module=source_module,
                moved_name_set=moved_name_set,
            )
        )
        non_source_dest_import_names = frozenset(dest_import_sigs) - dest_imported_from_source
        import_collisions = sorted(moved_name_set & non_source_dest_import_names)
        if import_collisions:
            raise ValueError(
                f"cannot inline {source_module!r} into {dest_module!r}: "
                f"moved declaration(s) collide with existing import(s) {', '.join(import_collisions)}"
            )

        referenced_by_decls = _referenced_names_in_nodes(source_classifier.declarations)
        carried_import_edits, carried_runtime_targets, carried_from_modules = (
            self._build_carried_import_edits(
                snapshot=snapshot,
                source_parsed=source_parsed,
                dest_parsed=dest_parsed,
                source_classifier=source_classifier,
                referenced_by_decls=referenced_by_decls,
                dest_declared_set=dest_declared_set,
                dest_import_sigs=dest_import_sigs,
                dest_imported_from_source=dest_imported_from_source,
            )
        )

        cycle = _would_introduce_import_cycle_without_source(
            snapshot.module_import_graph,
            dest_module=dest_module,
            deleted_source_module=source_module,
            added_targets=carried_runtime_targets,
        )
        if cycle is not None:
            raise ValueError(
                f"cannot inline {source_module!r} into {dest_module!r}: "
                f"merging imports would create cycle {' -> '.join(cycle)}"
            )

        other_consumer_edits = self._redirect_other_consumers(
            snapshot=snapshot,
            source_path=source_path,
            source_module=source_module,
            dest_path=dest_path,
            moved_names=moved_names,
        )

        dest_source = snapshot.sources_by_file_path[dest_path]
        insertion_idx, insertion_line = _declaration_insertion_index_and_line(
            dest_parsed,
            dest_source,
            source_module=source_module,
            referenced_by_decls=referenced_by_decls,
            carried_from_modules=carried_from_modules,
        )
        dest_has_future_annotations = "annotations" in dest_classifier.future_names
        for idx, stmt in enumerate(dest_parsed.module.body[:insertion_idx]):
            if idx == 0 and _is_module_docstring(stmt):
                continue
            if _is_pure_top_level_import_stmt(stmt):
                continue
            eager_refs = _eager_referenced_names(
                stmt, future_annotations=dest_has_future_annotations
            )
            early_moved = sorted(eager_refs & moved_name_set)
            if early_moved:
                raise ValueError(
                    f"cannot inline {source_module!r} into {dest_module!r}: "
                    f"statement at line {stmt.lineno} evaluates {', '.join(early_moved)} "
                    "before required carried imports"
                )
        inserted_lines = _extract_statement_block_source(
            snapshot.sources_by_file_path[source_path],
            tuple(source_classifier.declarations),
        )
        body_insertion = SourceInsertion(
            file_path=dest_path,
            insertion_line=insertion_line,
            inserted_lines=(*inserted_lines, "\n", "\n"),
            leading_boundary=SourceInsertionBoundary.PRESERVE,
            layer=SourceInsertionLayer.BODY,
            declared_member_names=moved_names,
            rationale=self.rationale_text(
                f"Inline declarations from thin module {source_module!r}."
            ),
        )
        return (
            *dest_source_import_removals,
            *carried_import_edits,
            body_insertion,
            *other_consumer_edits,
        )

    def _validate_and_remove_dest_source_imports(
        self,
        *,
        dest_parsed: ParsedModule,
        source_module: str,
        moved_name_set: frozenset[str],
    ) -> tuple[tuple[ModuleImportMutation, ...], frozenset[str]]:
        dest_path = dest_parsed.file_path
        identity = dest_parsed.module_path_identity
        scoped_ids = {
            id(stmt): scope
            for scope in ModuleImportScope
            for stmt in scope.import_statements(dest_parsed.module)
        }
        removals: list[ModuleImportMutation] = []
        imported_bound_names: set[str] = set()
        plain_imports, from_imports = _partition_import_statements(
            dest_parsed.fact(ModuleImportStatements).imports
        )
        for plain_stmt in plain_imports:
            for alias in plain_stmt.names:
                if alias.name == source_module or alias.name.startswith(f"{source_module}."):
                    raise ValueError(
                        f"cannot inline {source_module!r}: {dest_path!r}:{plain_stmt.lineno} imports module object `{alias.name}`"
                    )
        package, _, leaf = source_module.rpartition(".")
        for stmt in from_imports:
            resolved = identity.resolve_import_from_module(
                imported_module=stmt.module,
                level=stmt.level,
            )
            if resolved != source_module:
                if resolved == package and any(alias.name == leaf for alias in stmt.names):
                    raise ValueError(
                        f"cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} imports module object `{leaf}`"
                    )
                continue
            scope = scoped_ids.get(id(stmt))
            if scope is None:
                raise ValueError(
                    f"cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} imports it inside a function/block"
                )
            names_to_remove: list[str] = []
            for alias in stmt.names:
                if alias.name == "*":
                    raise ValueError(
                        f"cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} uses a star import"
                    )
                if bool(alias.asname) and alias.asname != alias.name:
                    raise ValueError(
                        f"cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} aliases `{alias.name} as {alias.asname}`"
                    )
                if alias.name not in moved_name_set:
                    raise ValueError(
                        f"cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} imports re-exported `{alias.name}`"
                    )
                names_to_remove.append(alias.name)
                imported_bound_names.add(alias.name)
            if names_to_remove:
                removals.append(
                    ModuleImportMutation.remove_bound_names(
                        file_path=dest_path,
                        names=names_to_remove,
                        scope=scope,
                        rationale=self.rationale_text(
                            f"Remove import of inlined thin module {source_module!r}."
                        ),
                    )
                )
        return tuple(removals), frozenset(imported_bound_names)

    def _build_carried_import_edits(
        self,
        *,
        snapshot: CodemodSourceSnapshot,
        source_parsed: ParsedModule,
        dest_parsed: ParsedModule,
        source_classifier: _TopLevelStatementClassifier,
        referenced_by_decls: frozenset[str],
        dest_declared_set: frozenset[str],
        dest_import_sigs: Mapping[str, tuple[tuple[str, str, str], ModuleImportScope]],
        dest_imported_from_source: frozenset[str],
    ) -> tuple[tuple[ModuleImportMutation, ...], tuple[str, ...], frozenset[str]]:
        source_module = source_parsed.module_name
        dest_module = dest_parsed.module_name
        dest_path = dest_parsed.file_path
        edits: list[ModuleImportMutation] = []
        runtime_targets: list[str] = []
        carried_from_modules: set[str] = set()
        scoped_lists = (
            (ModuleImportScope.RUNTIME, source_classifier.runtime_imports),
            (ModuleImportScope.TYPE_CHECKING, source_classifier.type_checking_imports),
        )
        for scope, statements in scoped_lists:
            for stmt in statements:
                projection = ImportBoundNameProjection(stmt)
                for alias in stmt.names:
                    if alias.name == "*":
                        raise ValueError(
                            f"cannot inline {source_module!r}: line {stmt.lineno} uses a star import"
                        )
                    bound = projection.alias_bound_name(alias)
                    if bound not in referenced_by_decls:
                        continue
                    sig = _canonical_import_binding_signature(source_parsed, stmt, alias)
                    if sig[1] == dest_module:
                        if scope is ModuleImportScope.RUNTIME:
                            raise ValueError(
                                f"cannot inline {source_module!r} into {dest_module!r}: "
                                f"{source_module!r} runtime-imports {dest_module!r}"
                            )
                        if bool(alias.asname) and alias.asname != alias.name:
                            raise ValueError(
                                f"cannot inline {source_module!r} into {dest_module!r}: "
                                f"aliased self-import `{alias.name} as {alias.asname}`"
                            )
                        continue
                    if bound in dest_declared_set:
                        raise ValueError(
                            f"cannot inline {source_module!r} into {dest_module!r}: "
                            f"carried import `{bound}` collides with declaration in {dest_module!r}"
                        )
                    existing_entry = dest_import_sigs.get(bound)
                    if existing_entry is not None and bound not in dest_imported_from_source:
                        existing_sig, existing_scope = existing_entry
                        canonical_existing = _resolve_canonical_import_signature(
                            snapshot, existing_sig
                        )
                        canonical_carried = _resolve_canonical_import_signature(snapshot, sig)
                        if canonical_existing != canonical_carried:
                            raise ValueError(
                                f"cannot inline {source_module!r} into {dest_module!r}: "
                                f"carried import `{bound}` conflicts with existing import in {dest_module!r}"
                            )
                        if (
                            scope is ModuleImportScope.TYPE_CHECKING
                            or existing_scope is ModuleImportScope.RUNTIME
                        ):
                            continue
                        edits.append(
                            ModuleImportMutation.remove_bound_names(
                                file_path=dest_path,
                                names=(bound,),
                                scope=ModuleImportScope.TYPE_CHECKING,
                                rationale=self.rationale_text(
                                    f"Promote `TYPE_CHECKING` import `{bound}` to runtime for inlined module {source_module!r}."
                                ),
                            )
                        )
                    rendered, targets = _render_absolute_import_for_alias(
                        source_parsed, stmt, alias
                    )
                    if scope is ModuleImportScope.RUNTIME:
                        runtime_targets.extend(targets)
                    if sig[2]:
                        carried_from_modules.add(sig[1])
                    edits.append(
                        ModuleImportMutation.from_source(
                            file_path=dest_path,
                            import_source=rendered,
                            scope=scope,
                            rationale=self.rationale_text(
                                f"Carry import `{bound}` from inlined module {source_module!r}."
                            ),
                        )
                    )
        return (
            tuple(edits),
            tuple(dict.fromkeys(runtime_targets)),
            frozenset(carried_from_modules),
        )

    def _redirect_other_consumers(
        self,
        *,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        source_module: str,
        dest_path: str,
        moved_names: tuple[str, ...],
    ) -> tuple[NominalSourceEdit, ...]:
        other_importers = tuple(
            (sf, parsed)
            for sf, parsed in FilesReachingModule(snapshot, source_module)
            if sf.file_path not in (source_path, dest_path)
        )
        if not other_importers:
            return ()
        moved_name_set = frozenset(moved_names)
        package, _, leaf = source_module.rpartition(".")
        for sf, parsed in other_importers:
            identity = sf.module_path_identity
            plain_imports, from_imports = _partition_import_statements(
                parsed.fact(ModuleImportStatements).imports
            )
            for plain_stmt in plain_imports:
                if any(
                    a.name == source_module or a.name.startswith(f"{source_module}.")
                    for a in plain_stmt.names
                ):
                    raise ValueError(
                        f"cannot inline {source_module!r}: {sf.file_path!r}:{plain_stmt.lineno} imports module object"
                    )
            for stmt in from_imports:
                resolved = identity.resolve_import_from_module(
                    imported_module=stmt.module,
                    level=stmt.level,
                )
                if resolved == package and any(a.name == leaf for a in stmt.names):
                    raise ValueError(
                        f"cannot inline {source_module!r}: {sf.file_path!r}:{stmt.lineno} imports module object `{leaf}`"
                    )
                if resolved != source_module:
                    continue
                unowned = tuple(
                    a.name for a in stmt.names if a.name == "*" or a.name not in moved_name_set
                )
                if unowned:
                    raise ValueError(
                        f"cannot inline {source_module!r}: {sf.file_path!r}:{stmt.lineno} "
                        f"imports {unowned!r} not declared in {source_module!r}"
                    )
        owners = {name: dest_path for name in moved_names}
        return ModuleNameRedirect(source_path, owners).consumer_edits(
            snapshot,
            excluded_paths=frozenset({source_path, dest_path}),
        )


@dataclass(frozen=True, kw_only=True)
class PruneUnusedImportsOperation(RepositorySourceReprovedOperation):
    """Remove provably unused top-level import bindings left behind after a refactor."""

    candidate_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        parsed = snapshot.parsed_module_for_source_path(source_path)
        used = _referenced_names_outside_imports(parsed.module)
        eligible_by_scope = _prunable_top_level_import_bindings(parsed, snapshot)
        allowed_filter = frozenset(self.candidate_names) if self.candidate_names else None
        edits: list[NominalSourceEdit] = []
        for scope, names in eligible_by_scope.items():
            to_remove = tuple(
                name
                for name in names
                if name not in used and (allowed_filter is None or name in allowed_filter)
            )
            if to_remove:
                edits.append(
                    ModuleImportMutation.remove_bound_names(
                        file_path=source_path,
                        names=to_remove,
                        scope=scope,
                        rationale=self.rationale_text(
                            f"Prune unused import(s) {', '.join(to_remove)}."
                        ),
                    )
                )
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class RetargetReexportsOperation(RepositorySourceReprovedOperation):
    """Retarget consumers importing re-exported names from a live module directly to
    their actual declaring owner (splitting mixed imports) and optionally prune
    now-unused re-exported imports from the source module."""

    candidate_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )
    prune_source: bool = codemod_payload_field(
        BooleanPayloadValueCodec(),
        default=True,
    )
    destination_owner: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )

    @staticmethod
    def _resolve_module_or_file(
        snapshot: CodemodSourceSnapshot,
        spec: str,
    ) -> str | None:
        by_module = snapshot.module_import_graph.unique_source_file_for_module_name(spec)
        if by_module is not None:
            return by_module.file_path
        matches = SourcePathResolutionAuthority(
            requested_path=spec,
            candidate_set=SourcePathCandidateSet.from_paths(snapshot.source_file_paths),
        ).matching_paths()
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"destination_owner {spec!r} resolved to multiple indexed source files: {matches!r}"
            )
        return None

    @classmethod
    def _resolve_explicit_owner_spec(
        cls,
        snapshot: CodemodSourceSnapshot,
        raw_spec: str,
    ) -> tuple[str, str | None]:
        spec = raw_spec.strip()
        if not spec:
            raise ValueError("destination_owner cannot be empty")
        if ":" in spec:
            owner_spec, explicit_symbol = spec.rsplit(":", 1)
            if not explicit_symbol.isidentifier():
                raise ValueError(
                    f"destination_owner {raw_spec!r} has invalid symbol name {explicit_symbol!r}"
                )
            resolved = cls._resolve_module_or_file(snapshot, owner_spec.strip())
            if resolved is None:
                raise ValueError(
                    f"destination_owner {raw_spec!r} did not resolve to a unique scanned module or file"
                )
            return resolved, explicit_symbol
        direct = cls._resolve_module_or_file(snapshot, spec)
        if direct is not None:
            return direct, None
        if "." in spec:
            module_part, symbol_part = spec.rsplit(".", 1)
            if symbol_part.isidentifier():
                resolved = cls._resolve_module_or_file(snapshot, module_part)
                if resolved is not None:
                    return resolved, symbol_part
        raise ValueError(
            f"destination_owner {raw_spec!r} did not resolve to a unique scanned module or file"
        )

    @staticmethod
    def _resolve_explicit_destination_target(
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        name: str,
        dest_path: str,
        target_symbol: str,
    ) -> tuple[str, str]:
        if dest_path == source_path:
            raise ValueError(
                f"cannot retarget {name!r} from {source_path!r} to itself"
            )
        dest_imports, dest_declared = _module_binding_surface(snapshot, dest_path)
        if target_symbol in dest_declared:
            return dest_path, target_symbol
        dest_binding = dest_imports.get(target_symbol)
        if dest_binding is not None:
            _kind, owner_module, owner_symbol = _resolve_canonical_import_signature(
                snapshot, dest_binding[0]
            )
            if owner_symbol:
                owner_file = snapshot.module_import_graph.unique_source_file_for_module_name(
                    owner_module
                )
                if owner_file is not None and owner_file.file_path != source_path:
                    return owner_file.file_path, owner_symbol
        raise ValueError(
            f"cannot retarget {name!r} to {dest_path!r}: {target_symbol!r} is not declared there"
        )

    def _resolve_explicit_owner_targets(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        explicit_names: tuple[str, ...],
        imports_by_bound: Mapping[str, tuple[tuple[str, str, str], ModuleImportScope]],
        declared_names: frozenset[str],
    ) -> tuple[dict[str, str], dict[str, str], dict[str, ModuleImportScope]]:
        assert self.destination_owner is not None
        dest_path, dest_symbol = self._resolve_explicit_owner_spec(
            snapshot, self.destination_owner
        )
        if explicit_names:
            if dest_symbol is not None and len(explicit_names) != 1:
                raise ValueError(
                    f"destination_owner {self.destination_owner!r} specifies symbol {dest_symbol!r}, "
                    f"which cannot map multiple candidate_names {explicit_names!r}"
                )
            target_names = explicit_names
        elif dest_symbol is not None:
            target_names = (dest_symbol,)
        else:
            raise ValueError(
                f"destination_owner {self.destination_owner!r} requires explicit candidate_names "
                "or a symbol suffix (`module:Symbol` or `module.Symbol`)"
            )
        owners: dict[str, str] = {}
        destination_names: dict[str, str] = {}
        scopes: dict[str, ModuleImportScope] = {}
        for name in target_names:
            if name in declared_names:
                raise ValueError(
                    f"cannot retarget {name!r} from {source_path!r}: declared locally, not a re-export"
                )
            owner_path, owner_symbol = self._resolve_explicit_destination_target(
                snapshot,
                source_path,
                name,
                dest_path,
                dest_symbol or name,
            )
            owners[name] = owner_path
            if owner_symbol != name:
                destination_names[name] = owner_symbol
            binding = imports_by_bound.get(name)
            if binding is not None:
                scopes[name] = binding[1]
        return owners, destination_names, scopes

    def _resolve_reexport_owners(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, ModuleImportScope]]:
        imports_by_bound, declared_names = _module_binding_surface(snapshot, source_path)
        explicit_names = tuple(dict.fromkeys(self.candidate_names))
        if self.destination_owner is not None:
            return self._resolve_explicit_owner_targets(
                snapshot,
                source_path,
                explicit_names,
                imports_by_bound,
                declared_names,
            )
        target_names = explicit_names if explicit_names else tuple(imports_by_bound)
        graph = snapshot.module_import_graph
        owners: dict[str, str] = {}
        destination_names: dict[str, str] = {}
        scopes: dict[str, ModuleImportScope] = {}
        for name in target_names:
            if name in declared_names:
                if explicit_names:
                    raise ValueError(
                        f"cannot retarget {name!r} from {source_path!r}: declared locally, not a re-export"
                    )
                continue
            binding = imports_by_bound.get(name)
            if binding is None:
                if explicit_names:
                    raise ValueError(
                        f"cannot retarget {name!r} from {source_path!r}: not a top-level import "
                        "(pass --to <module-or-file> to retarget an already-broken import)"
                    )
                continue
            sig, scope = binding
            _kind, owner_module, owner_symbol = _resolve_canonical_import_signature(snapshot, sig)
            if not owner_symbol:
                if explicit_names:
                    raise ValueError(
                        f"cannot retarget {name!r} from {source_path!r}: imports module object, not a symbol"
                    )
                continue
            owner_file = graph.unique_source_file_for_module_name(owner_module)
            if owner_file is None or owner_file.file_path == source_path:
                if explicit_names:
                    raise ValueError(
                        f"cannot retarget {name!r} from {source_path!r}: "
                        f"owner module {owner_module!r} is outside scanned repositories"
                    )
                continue
            owners[name] = owner_file.file_path
            if owner_symbol != name:
                destination_names[name] = owner_symbol
            scopes[name] = scope
        return owners, destination_names, scopes

    def _source_prune_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        retargeted_scopes: dict[str, ModuleImportScope],
    ) -> list[NominalSourceEdit]:
        if not self.prune_source or not retargeted_scopes:
            return []
        if is_package_entry_path(source_path) and not self.candidate_names:
            return []
        parsed = snapshot.parsed_module_for_source_path(source_path)
        used = _referenced_names_outside_imports(parsed.module)
        protected = _explicit_all_names(parsed.module)
        source_lines = tuple(parsed.source.splitlines())
        suppressed: set[str] = set()
        for scope in ModuleImportScope:
            for stmt in scope.import_statements(parsed.module):
                if not _statement_has_suppression_comment(source_lines, stmt):
                    continue
                projection = ImportBoundNameProjection(stmt)
                for alias in stmt.names:
                    suppressed.add(projection.alias_bound_name(alias))
        preserved = used | protected | suppressed
        by_scope: dict[ModuleImportScope, list[str]] = {}
        for name, scope in retargeted_scopes.items():
            if name in preserved:
                continue
            by_scope.setdefault(scope, []).append(name)
        return [
            ModuleImportMutation.remove_bound_names(
                file_path=source_path,
                names=tuple(names),
                scope=scope,
                rationale=self.rationale_text(
                    f"Prune retargeted unused re-export(s) {', '.join(names)}."
                ),
            )
            for scope, names in by_scope.items()
        ]

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        owners, destination_names, scopes = self._resolve_reexport_owners(
            snapshot, source_path
        )
        if not owners:
            return ()
        edits: list[NominalSourceEdit] = list(
            ModuleNameRedirect(
                source_path,
                owners,
                destination_names=destination_names,
            ).consumer_edits(
                snapshot,
                excluded_paths=frozenset({source_path}),
            )
        )
        edits.extend(self._source_prune_edits(snapshot, source_path, scopes))
        return tuple(edits)
