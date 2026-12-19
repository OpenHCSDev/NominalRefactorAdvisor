from __future__ import annotations

import ast
import re
from pathlib import Path
from abc import abstractmethod
from dataclasses import dataclass
from collections.abc import Sequence
from typing import cast, ClassVar

from nominal_refactor_advisor.ast_projection import LoadContextProbe
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_architecture_guards import (
    ArchitectureGuardRule,
    ForbiddenAttributeArchitectureGuardConstraint,
    ForbiddenCallArchitectureGuardConstraint,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
    SourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import (
    SelectionCountExpectation,
    SelectionCountPayloadValueCodec,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_semantics import CodemodSourceDependencyScope
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceSpanDeletion,
)
from nominal_refactor_advisor.codemod_statement_source import AssignmentDeletionSource
from nominal_refactor_advisor.codemod_target_selectors import CodemodTargetSelector
from nominal_refactor_advisor.refactors.import_pruning import (
    prune_imports_for_removed_statements,
)
from nominal_refactor_advisor.registry_identity import (
    INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES,
)
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.value_expression import CompactValueExpression


@dataclass(frozen=True, kw_only=True)
class AssignmentDeletionOperationABC(SourceReprovedOperation):
    """Explicit removal of selected assignments, including their evaluations."""

    assignment_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def __post_init__(self) -> None:
        operation_key = self.operation_key()
        if not self.assignment_names:
            raise ValueError(f"{operation_key} requires assignment_names")
        if any(not name or not name.isidentifier() for name in self.assignment_names):
            raise ValueError(f"{operation_key} requires Python identifier names")
        if len(set(self.assignment_names)) != len(self.assignment_names):
            raise ValueError(f"{operation_key} requires unique assignment_names")

    @abstractmethod
    def source_authority(
        self, snapshot: CodemodSourceSnapshot
    ) -> AssignmentDeletionSource:
        raise NotImplementedError

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        authority = self.source_authority(snapshot)
        return authority.physical_edits(
            file_path=authority.file_path,
            replacements=authority.replacements(self.assignment_names),
            rationale=self.rationale
            or f"Remove assignments {self.assignment_names!r} and their evaluations.",
        )


@dataclass(frozen=True, kw_only=True)
class NamedScopeAssignmentDeletionOperationABC(AssignmentDeletionOperationABC):
    """Resolve a named scope using the leaf's existing AST-kind declaration."""

    @property
    @abstractmethod
    def scope_kind(self) -> AstTargetNodeKind:
        raise NotImplementedError

    def source_authority(
        self, snapshot: CodemodSourceSnapshot
    ) -> AssignmentDeletionSource:
        _identifier, target, node = self.target_node_from_context(snapshot)
        if not self.scope_kind.accepts(node):
            raise ValueError(
                f"Target {target.qualname!r} is not a {self.scope_kind.value} definition"
            )
        return AssignmentDeletionSource(
            source=snapshot.sources_by_file_path[target.file_path],
            node=node,
            file_path=target.file_path,
        )


@dataclass(frozen=True, kw_only=True)
class DeleteClassAssignmentsOperation(NamedScopeAssignmentDeletionOperationABC):
    """Explicitly delete complete class-level assignment statements."""

    scope_kind = AstTargetNodeKind.CLASS


@dataclass(frozen=True, kw_only=True)
class DeleteFunctionAssignmentsOperation(NamedScopeAssignmentDeletionOperationABC):
    """Explicitly delete direct function assignments and their evaluations."""

    scope_kind = AstTargetNodeKind.FUNCTION


@dataclass(frozen=True, kw_only=True)
class DeleteInheritedAutoRegisterConfigurationOperation(
    RepositorySourceReprovedOperation
):
    """Delete only configuration currently proved identical to an inherited value."""

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _target_id, target, node = self.target_node_from_context(snapshot)
        if not isinstance(node, ast.ClassDef):
            raise ValueError("Inherited AutoRegister configuration requires a class")
        class_index = CompactClassFamilyIndex.from_modules(snapshot.parsed_modules)
        class_symbol = class_index.symbol_for(
            file_path=target.file_path,
            qualname=target.qualname,
        )
        indexed_class = (
            None if class_symbol is None else class_index.class_for(class_symbol)
        )
        if indexed_class is None or not indexed_class.declares_autoregister_meta:
            raise ValueError(
                "Target no longer declares an AutoRegisterMeta family authority"
            )
        repeated_names = class_index.assignments_repeated_from_ancestors(
            indexed_class.symbol,
            INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES,
        )
        if not repeated_names:
            raise ValueError(
                "Target has no AutoRegister configuration repeated from an ancestor"
            )
        return DeleteClassAssignmentsOperation(
            target=SourceRewriteTarget(target_id=target.target_id),
            assignment_names=repeated_names,
            rationale=self.rationale,
        ).source_edits(snapshot)


@dataclass(frozen=True, kw_only=True)
class DeleteModuleAssignmentsOperation(AssignmentDeletionOperationABC):
    """Delete named module-level assignment statements."""

    def source_authority(
        self, snapshot: CodemodSourceSnapshot
    ) -> AssignmentDeletionSource:
        source_path = self.required_source_path(
            snapshot,
            "delete_module_assignments",
        )
        module = snapshot.module_nodes_by_file_path[source_path]
        return AssignmentDeletionSource(
            source=snapshot.sources_by_file_path[source_path],
            node=module,
            file_path=source_path,
        )


def deleted_targets_with_their_imports(
    context: CodemodSelectorContext,
    target_ids: Sequence[str],
    *,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    """Delete each source-index target and every import only those targets read."""

    deletions: list[NominalSourceEdit] = []
    removed: list[tuple[str, ast.AST]] = []
    for target_id in target_ids:
        digest = context.source_index.target_by_id[target_id]
        deletions.append(
            SourceSpanDeletion.for_statement(
                context,
                digest,
                rationale=rationale or f"Delete target {digest.qualname!r}.",
            )
        )
        removed.append((digest.file_path, context.ast_target_nodes_by_id[target_id]))
    return (
        *deletions,
        *prune_imports_for_removed_statements(
            context.execution_snapshot(),
            removed,
            rationale_for_name=lambda bound_name: (
                f"Remove import {bound_name!r} whose only reader was deleted."
            ),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class TargetDeletionOperationABC(RefactorRecipeOperation):
    """Shared target deletion with leaf-owned residual-use policy."""

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        target_identifier = self.target.required_target_id(context.source_index)
        return deleted_targets_with_their_imports(
            context, (target_identifier,), rationale=self.rationale
        )

    def declared_architecture_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        return self.deletion_guard_rules(context)

    @abstractmethod
    def deletion_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        """Return the residual-use policy owned by the concrete deletion."""

        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class DeleteTargetOperation(TargetDeletionOperationABC):
    """Delete one source-index target without adding a residual-use policy."""

    def deletion_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        del context
        return ()

_SAFE_DECLARATION_DECORATORS = frozenset(
    {
        "dataclass",
        "final",
        "runtime_checkable",
        "total_ordering",
        "unique",
        "verify",
        "lru_cache",
        "cache",
        "overload",
        "deprecated",
        "override",
    }
)
_SAFE_CLASS_METACLASSES = frozenset({"ABCMeta", "type"})
_UNSAFE_REGISTRATION_METACLASSES = frozenset({"AutoRegisterMeta"})


class _SimpleExprTailVisitor(ast.NodeVisitor):
    """Extract the trailing identifier from a Name, Attribute, Call, or Subscript expression."""

    def __init__(self) -> None:
        self.tail: str = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.tail = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.tail = node.attr

    def visit_Call(self, node: ast.Call) -> None:
        self.visit(node.func)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)


def _expr_tail_name(expr: ast.expr) -> str:
    visitor = _SimpleExprTailVisitor()
    visitor.visit(expr)
    return visitor.tail


class _SameModuleSymbolRefVisitor(ast.NodeVisitor):
    """Find references to `symbol_name` in a module outside `excluded_node`."""

    def __init__(self, symbol_name: str, excluded_node: ast.AST) -> None:
        self._symbol_name = symbol_name
        self._excluded_node = excluded_node
        self.lines: list[int] = []

    def visit(self, node: ast.AST) -> None:
        if node is self._excluded_node:
            return
        super().visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._symbol_name:
            self.lines.append(node.lineno)

    def visit_Assign(self, node: ast.Assign) -> None:
        is_dunder_all = any(
            _expr_tail_name(target) == "__all__" for target in node.targets
        )
        if is_dunder_all:
            collector = _DunderAllExportCollector(self._symbol_name)
            collector.visit(node.value)
            if collector.matched:
                self.lines.append(node.lineno)
        self.generic_visit(node)


class _DunderAllExportCollector(ast.NodeVisitor):
    """Check whether an `__all__` value expression exports `symbol_name`."""

    def __init__(self, symbol_name: str) -> None:
        self._symbol_name = symbol_name
        self.matched = False

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value == self._symbol_name:
            self.matched = True


class _CrossModuleSymbolRefVisitor(ast.NodeVisitor):
    """Find imports or attribute accesses of `target_module.symbol_name` in another module."""

    def __init__(self, target_module: str, symbol_name: str) -> None:
        self._target_module = target_module
        self._target_tail = target_module.rsplit(".", maxsplit=1)[-1]
        self._symbol_name = symbol_name
        self._module_aliases: set[str] = set()
        self.lines: list[int] = []

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        matches_module = (
            mod == self._target_module
            or mod.endswith(f".{self._target_tail}")
            or (node.level > 0 and (not mod or mod == self._target_tail))
        )
        if matches_module:
            for alias in node.names:
                if alias.name == self._symbol_name or alias.name == "*":
                    self.lines.append(node.lineno)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == self._target_module:
                bound = alias.asname or alias.name.split(".", maxsplit=1)[0]
                self._module_aliases.add(bound)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._symbol_name and _expr_tail_name(node.value) in (
            self._module_aliases | {self._target_tail}
        ):
            self.lines.append(node.lineno)
        self.generic_visit(node)


class _DeclarationHeaderInspector(ast.NodeVisitor):
    """Collect decorators and custom metaclasses on one declaration node without descending."""

    def __init__(self) -> None:
        self.unsafe_decorators: list[str] = []
        self.unsafe_metaclasses: list[str] = []

    def _record_decorators(self, decorators: Sequence[ast.expr]) -> None:
        for dec in decorators:
            dec_name = _expr_tail_name(dec)
            if dec_name not in _SAFE_DECLARATION_DECORATORS:
                self.unsafe_decorators.append(dec_name or ast.unparse(dec))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_decorators(node.decorator_list)
        for kw in node.keywords:
            if kw.arg == "metaclass":
                meta_name = _expr_tail_name(kw.value)
                if meta_name not in _SAFE_CLASS_METACLASSES:
                    self.unsafe_metaclasses.append(meta_name or ast.unparse(kw.value))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_decorators(node.decorator_list)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_decorators(node.decorator_list)


def _check_declaration_registration_effects(
    target_node: ast.AST,
    target_qualname: str,
    target_symbol: str,
    snapshot: CodemodSourceSnapshot,
) -> None:
    """Refuse deletion when decorators, metaclasses, or `__init_subclass__` may register the symbol."""

    inspector = _DeclarationHeaderInspector()
    inspector.visit(target_node)
    unsafe_decorators = inspector.unsafe_decorators
    unsafe_metaclasses = inspector.unsafe_metaclasses

    if unsafe_decorators:
        dec_list = ", ".join(f"@{name}" for name in dict.fromkeys(unsafe_decorators))
        raise NeedsInput(
            f"`{target_qualname}` has decorator(s) {dec_list} that may have registration or "
            "runtime side effects; verify no registry depends on it or use `DeleteTargetOperation` explicitly",
            NeededInput.PROOF,
        )
    if unsafe_metaclasses:
        meta_list = ", ".join(dict.fromkeys(unsafe_metaclasses))
        raise NeedsInput(
            f"`{target_qualname}` declares custom metaclass `{meta_list}` which may have "
            "registration side effects",
            NeededInput.PROOF,
        )

    overlap_index = snapshot.overlap_class_index
    target_indexed = overlap_index.classes_by_symbol.get(target_symbol)
    if target_indexed is None:
        return

    visited: set[str] = set()
    frontier = list(target_indexed.resolved_base_symbols)
    while frontier:
        base_sym = frontier.pop()
        if base_sym in visited:
            continue
        visited.add(base_sym)
        base_tail = base_sym.rsplit(".", maxsplit=1)[-1]
        if base_tail in _UNSAFE_REGISTRATION_METACLASSES:
            raise NeedsInput(
                f"`{target_qualname}` inherits registration base `{base_sym}` which may "
                "register subclasses at class-creation time",
                NeededInput.PROOF,
            )
        base_cls = overlap_index.classes_by_symbol.get(base_sym)
        if base_cls is None:
            continue
        if base_cls.declares_autoregister_meta or base_cls.is_registration_authority:
            raise NeedsInput(
                f"`{target_qualname}` inherits registration authority `{base_sym}` "
                "(potential class-creation registration side effect)",
                NeededInput.PROOF,
            )
        if "__init_subclass__" in base_cls.method_names:
            raise NeedsInput(
                f"`{target_qualname}` inherits `{base_sym}` which defines `__init_subclass__` "
                "(potential class-creation registration side effect)",
                NeededInput.PROOF,
            )
        frontier.extend(base_cls.resolved_base_symbols)


def _find_declaration_references(
    target_node: ast.AST,
    target_file: str,
    target_module: str,
    target_qualname: str,
    target_symbol: str,
    snapshot: CodemodSourceSnapshot,
) -> tuple[str, ...]:
    """Collect `file:line` references to `target_symbol` across the repository snapshot."""

    refs: list[str] = []
    parsed_by_path = {mod.file_path: mod for mod in snapshot.parsed_modules}
    target_parsed = parsed_by_path.get(target_file)
    if target_parsed is not None:
        same_visitor = _SameModuleSymbolRefVisitor(target_qualname, target_node)
        same_visitor.visit(target_parsed.module)
        for line in sorted(set(same_visitor.lines)):
            refs.append(f"{target_file}:{line}")

    overlap_index = snapshot.overlap_class_index
    for candidate_symbol, candidate_cls in overlap_index.classes_by_symbol.items():
        if candidate_symbol == target_symbol:
            continue
        if target_symbol in candidate_cls.resolved_base_symbols:
            refs.append(f"{candidate_cls.file_path}:{candidate_cls.line} (subclass {candidate_cls.qualname})")

    for file_path in sorted(parsed_by_path):
        if file_path == target_file:
            continue
        other_mod = parsed_by_path[file_path]
        if target_qualname not in other_mod.source:
            continue
        cross_visitor = _CrossModuleSymbolRefVisitor(target_module, target_qualname)
        cross_visitor.visit(other_mod.module)
        for line in sorted(set(cross_visitor.lines)):
            refs.append(f"{file_path}:{line}")

    return tuple(dict.fromkeys(refs))


_SAFE_PURE_BINDING_CALLS = frozenset(
    {
        "frozenset",
        "tuple",
        "set",
        "list",
        "dict",
        "slice",
        "complex",
        "bytes",
        "range",
        "TypeVar",
        "ParamSpec",
        "TypeVarTuple",
        "NewType",
        "re.compile",
    }
)


def _call_dotted_name(func: ast.expr) -> str:
    dotted = ast.unparse(func)
    if dotted and all(part.isidentifier() for part in dotted.split(".")):
        return dotted
    return ""


class _ModuleBindingPurityVisitor(ast.NodeVisitor):
    """Reject import-time side effects inside a candidate module-level binding."""

    def __init__(self, qualname: str) -> None:
        self._qualname = qualname

    def _reject_effect(self, node: ast.AST) -> None:
        raise NeedsInput(
            f"`{self._qualname}` initializer contains `{type(node).__name__}` with potential side effects",
            NeededInput.PROOF,
        )

    def visit_Await(self, node: ast.Await) -> None:
        self._reject_effect(node)

    def visit_Yield(self, node: ast.Yield) -> None:
        self._reject_effect(node)

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self._reject_effect(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._reject_effect(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _call_dotted_name(node.func)
        if callee not in _SAFE_PURE_BINDING_CALLS:
            label = callee or ast.unparse(node.func)
            raise NeedsInput(
                f"`{self._qualname}` initializer calls `{label}(...)` which may have import-time side effects",
                NeededInput.PROOF,
            )
        self.generic_visit(node)


def _check_module_binding_purity(value_expr: ast.expr, qualname: str) -> None:
    _ModuleBindingPurityVisitor(qualname).visit(value_expr)


class _TopLevelBindingCollector(ast.NodeVisitor):
    """Match top-level Assign, AnnAssign, or TypeAlias statements binding qualname."""

    def __init__(self, target_file: str, qualname: str) -> None:
        self._target_file = target_file
        self._qualname = qualname
        self.matches: list[tuple[ast.stmt, ast.expr | None]] = []

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        if not any(
            self._qualname in re.findall(r"\b[A-Za-z_]\w*\b", ast.unparse(target))
            for target in node.targets
        ):
            return
        if len(node.targets) != 1 or ast.unparse(node.targets[0]) != self._qualname:
            raise NeedsInput(
                f"`{self._qualname}` is bound in a multi-target assignment at {self._target_file}:{node.lineno}; split or edit it directly",
                NeededInput.PROOF,
            )
        self.matches.append((node, node.value))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if ast.unparse(node.target) == self._qualname:
            self.matches.append((node, node.value))

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        if node.name.id == self._qualname:
            self.matches.append((node, node.value))


def _find_module_binding_statement(
    module_body: Sequence[ast.stmt],
    target_file: str,
    qualname: str,
) -> tuple[ast.stmt, ast.expr | None] | None:
    collector = _TopLevelBindingCollector(target_file, qualname)
    for stmt in module_body:
        collector.visit(stmt)
    if not collector.matches:
        return None
    if len(collector.matches) > 1:
        raise NeedsInput(
            f"`{qualname}` has {len(collector.matches)} top-level bindings in {target_file}; delete_unused_declaration requires a single unambiguous binding",
            NeededInput.PROOF,
        )
    return collector.matches[0]


@dataclass(frozen=True, kw_only=True)
class DeleteUnusedDeclarationOperation(DeleteTargetOperation):
    """Delete an unreferenced top-level declaration (class, function, constant, or type alias) after checking indexed refs and side effects."""

    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = (
        CodemodSourceDependencyScope.REPOSITORY
    )

    def _delete_module_level_binding(
        self,
        context: CodemodSelectorContext,
        target_file: str,
        qualname: str,
    ) -> tuple[NominalSourceEdit, ...]:
        if "." in qualname:
            raise NeedsInput(
                f"delete_unused_declaration requires a module-level declaration; got {qualname!r} "
                "(use `delete-member` for class members)",
                NeededInput.PROOF,
            )
        snapshot = context.execution_snapshot()
        parsed_by_path = {mod.file_path: mod for mod in snapshot.parsed_modules}
        resolved_path = str(Path(target_file).resolve())
        target_parsed = parsed_by_path.get(target_file) or parsed_by_path.get(resolved_path)
        if target_parsed is None:
            raise ValueError(
                f"Source rewrite target {qualname!r} in {target_file!r} did not resolve to a parsed module in snapshot"
            )
        binding = _find_module_binding_statement(
            target_parsed.module.body,
            target_parsed.file_path,
            qualname,
        )
        if binding is None:
            raise ValueError(
                f"Source rewrite target {qualname!r} in {target_parsed.file_path!r} "
                "did not resolve to a top-level class, function, constant, or type alias"
            )
        stmt, value_expr = binding
        if value_expr is not None:
            _check_module_binding_purity(value_expr, qualname)
        target_symbol = f"{target_parsed.module_name}.{qualname}"
        references = _find_declaration_references(
            stmt,
            target_parsed.file_path,
            target_parsed.module_name,
            qualname,
            target_symbol,
            snapshot,
        )
        if references:
            sample = ", ".join(references[:5])
            suffix = f" (+{len(references) - 5} more)" if len(references) > 5 else ""
            raise NeedsInput(
                f"`{qualname}` still has {len(references)} indexed reference(s): {sample}{suffix}",
                NeededInput.PROOF,
            )
        deletion = SourceSpanDeletion.for_statement_node(
            file_path=target_parsed.file_path,
            source=context.sources_by_file_path[target_parsed.file_path],
            statement=stmt,
            rationale=self.rationale or f"Delete unused module-level declaration {qualname!r}.",
        )
        return (
            deletion,
            *prune_imports_for_removed_statements(
                snapshot,
                ((target_parsed.file_path, stmt),),
                rationale_for_name=lambda bound_name: (
                    f"Remove import {bound_name!r} whose only reader was deleted."
                ),
            ),
        )

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        target_identifier = self.target.optional_target_id(context.source_index)
        if target_identifier is None:
            target_file = self.target.file_path
            qualname = self.target.qualname
            if target_file is not None and qualname is not None:
                return self._delete_module_level_binding(context, target_file, qualname)
        target_identifier, digest = self.target_digest(context)
        if "." in digest.qualname:
            raise NeedsInput(
                f"delete_unused_declaration requires a module-level declaration; got {digest.qualname!r} "
                "(use `delete-member` for class members)",
                NeededInput.PROOF,
            )
        target_node = context.ast_target_nodes_by_id[target_identifier]
        snapshot = context.execution_snapshot()
        parsed_by_path = {mod.file_path: mod for mod in snapshot.parsed_modules}
        target_parsed = parsed_by_path.get(digest.file_path)
        target_module = target_parsed.module_name if target_parsed is not None else digest.file_path
        target_symbol = f"{target_module}.{digest.qualname}"

        _check_declaration_registration_effects(
            target_node,
            digest.qualname,
            target_symbol,
            snapshot,
        )
        references = _find_declaration_references(
            target_node,
            digest.file_path,
            target_module,
            digest.qualname,
            target_symbol,
            snapshot,
        )
        if references:
            sample = ", ".join(references[:5])
            suffix = f" (+{len(references) - 5} more)" if len(references) > 5 else ""
            raise NeedsInput(
                f"`{digest.qualname}` still has {len(references)} indexed reference(s): {sample}{suffix}",
                NeededInput.PROOF,
            )
        return super().source_edits(context)



@dataclass(frozen=True, kw_only=True)
class EraseDeadCompatibilityOperation(TargetDeletionOperationABC):
    """Delete one obsolete target and forbid its residual repository uses."""

    source_dependency_scope: ClassVar[CodemodSourceDependencyScope] = (
        CodemodSourceDependencyScope.REPOSITORY
    )
    forbidden_attribute_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )
    forbidden_call_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec(),
        default=(),
    )

    def deletion_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        _target_identifier, target = self.target_digest(context)
        call_names = self.forbidden_call_names or (
            target.qualname.rsplit(".", maxsplit=1)[-1],
        )
        reason = (
            self.rationale
            or "Erase the dead compatibility path and reject residual uses."
        )
        return (
            ArchitectureGuardRule(
                rule_id=f"{target.qualname}-no-residual-compatibility-uses",
                constraints=tuple(
                    constraint
                    for constraint in (
                        ForbiddenAttributeArchitectureGuardConstraint(
                            self.forbidden_attribute_names
                        ),
                        ForbiddenCallArchitectureGuardConstraint(call_names),
                    )
                    if constraint.names
                ),
                reason=reason,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class SelectedTargetsOperation(RefactorRecipeOperation):
    """Operation base whose target set comes from a registered selector."""

    selector: CodemodTargetSelector = codemod_payload_field(
        PayloadRecordValueCodec(CodemodTargetSelector)
    )
    selection_count: SelectionCountExpectation = codemod_payload_field(
        SelectionCountPayloadValueCodec(),
        default_factory=SelectionCountExpectation,
    )

    def selected_target_ids(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[str, ...]:
        target_ids = self.selector.target_ids(context)
        self.selection_count.require_actual_count(len(target_ids))
        return target_ids


@dataclass(frozen=True, kw_only=True)
class DeleteSelectedTargetsOperation(SelectedTargetsOperation):
    """Delete every source-index target selected by a registered selector."""

    def source_edits(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[NominalSourceEdit, ...]:
        return deleted_targets_with_their_imports(
            context, self.selected_target_ids(context), rationale=self.rationale
        )


class _PrivateHelperReferenceProbe(ast.NodeVisitor):
    """Verify whether any private helper name is still referenced anywhere in a snapshot."""

    def __init__(self, target_names: frozenset[str]) -> None:
        self._target_names = target_names
        self.referenced: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._target_names and LoadContextProbe.is_load_context(node.ctx):
            self.referenced.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self._target_names:
            self.referenced.add(node.attr)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name in self._target_names:
                self.referenced.add(alias.name)

    def visit_Constant(self, node: ast.Constant) -> None:
        text = CompactValueExpression.project(node).constant_string
        if text is not None and text in self._target_names:
            self.referenced.add(text)


