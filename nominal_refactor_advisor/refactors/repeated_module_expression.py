"""Reuse an existing declared module constant in place of repeated composite module expressions.

When `RepeatedModuleExpressionLeadDetector` finds a composite pure expression over
imported modules and constants (such as `(torch.float32, torch.bfloat16)`) written
out at three or more sites across the scanned modules:
1. If a unique top-level immutable constant assignment in one of the scanned modules
   already owns that exact expression (e.g. `CPU_KERNEL_DTYPES = (torch.float32, torch.bfloat16)`),
   import it at every other site (checking for import cycles and shadowing) and
   replace the repeated expression with the constant name.
2. If multiple top-level constants declare the same expression, report
   `NeedsInput(..., NeededInput.OWNER_PICK)` naming them.
3. If no top-level constant owns the expression yet, report
   `NeedsInput(..., NeededInput.SOURCE_CHANGE)` so zero
   `repeated_module_expression_lead` findings stall in `needs_operation`.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_families import _reads_only_modules
from nominal_refactor_advisor.refactor_concepts import RepeatedModuleExpressionConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.repeated_literal_roster import (
    _enclosing_scope_bound_names,
    _enclosing_top_level_stmt,
    _parent_map,
    _top_level_binding_count,
    _top_level_binding_counts,
)


def _top_level_imported_module_names(module_node: ast.Module) -> frozenset[str]:
    """Return local names bound by top-level `import ...` statements and never rebound."""

    bound: set[str] = set()
    for stmt in module_node.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local_name = alias.asname or alias.name.split(".")[0]
                bound.add(local_name)
    if not bound:
        return frozenset()
    binding_counts = _top_level_binding_counts(module_node)
    return frozenset(name for name in bound if binding_counts.get(name, 0) == 1)


def _expression_root_names(node: ast.AST) -> frozenset[str]:
    return frozenset(
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    )


_COMPOSITE_MODULE_EXPR_NODES = (ast.Tuple, ast.Subscript, ast.Compare)


def _matching_composite_expressions_in_module(
    module_node: ast.Module,
    expression_key: str,
    required_root_names: frozenset[str] = frozenset(),
) -> list[ast.expr]:
    """Find every maximal composite module-attribute expression matching `expression_key`."""

    module_names = _top_level_imported_module_names(module_node)
    if not module_names or not required_root_names.issubset(module_names):
        return []
    raw_matches: list[ast.expr] = []
    for node in ast.walk(module_node):
        if not isinstance(node, _COMPOSITE_MODULE_EXPR_NODES):
            continue
        if not _reads_only_modules(node, module_names):
            continue
        if ast.dump(node, include_attributes=False) != expression_key:
            continue
        raw_matches.append(node)
    if not raw_matches:
        return []
    parents = _parent_map(module_node)
    matches: list[ast.expr] = []
    for node in raw_matches:
        parent = parents.get(id(node))
        match parent:
            case ast.Call(func=callee) if callee is node:
                continue
            case ast.Subscript(slice=argument) if argument is node:
                continue
        if parent is not None and _reads_only_modules(parent, module_names):
            continue
        root_names = _expression_root_names(node)
        if root_names.intersection(_enclosing_scope_bound_names(node, parents)):
            continue
        matches.append(node)
    matches.sort(key=lambda item: (item.lineno, item.col_offset))
    return matches


def _top_level_constant_declarations_for_expression(
    module_node: ast.Module,
    file_path: str,
    expression_key: str,
) -> list[tuple[str, str, ast.stmt, ast.expr]]:
    """Return `(file_path, constant_name, stmt, value_node)` for immutable top-level constants owning `expression_key`."""

    module_names = _top_level_imported_module_names(module_node)
    if not module_names:
        return []
    found: list[tuple[str, str, ast.stmt, ast.expr]] = []
    for stmt in module_node.body:
        name: str | None = None
        value: ast.expr | None = None
        match stmt:
            case ast.Assign(targets=[ast.Name(id=target_name)], value=expr):
                name, value = target_name, expr
            case ast.AnnAssign(target=ast.Name(id=target_name), value=expr) if expr is not None:
                name, value = target_name, expr
        if name is None or value is None:
            continue
        if not isinstance(value, _COMPOSITE_MODULE_EXPR_NODES):
            continue
        if ast.dump(value, include_attributes=False) != expression_key:
            continue
        if not _reads_only_modules(value, module_names):
            continue
        if _top_level_binding_count(module_node, name) != 1:
            continue
        found.append((file_path, name, stmt, value))
    return found


def _module_already_imports_symbol(
    module_node: ast.Module,
    owner_module_name: str,
    symbol_name: str,
) -> bool:
    for stmt in module_node.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == owner_module_name:
            for alias in stmt.names:
                if alias.name == symbol_name and alias.asname is None:
                    return True
    return False


def _resolve_expression_key_from_finding(
    finding: RefactorFinding,
    snapshot: CodemodSourceSnapshot,
) -> tuple[str, str] | None:
    """Return `(expression_key, expression_text)` from the finding's first evidence site."""

    if not finding.evidence:
        return None
    first = finding.evidence[0]
    module_node = snapshot.module_nodes_by_file_path.get(first.file_path)
    if module_node is None:
        return None
    module_names = _top_level_imported_module_names(module_node)
    if not module_names:
        return None
    parents = _parent_map(module_node)
    candidates: list[tuple[str, str]] = []
    for node in ast.walk(module_node):
        if not isinstance(node, _COMPOSITE_MODULE_EXPR_NODES):
            continue
        if node.lineno != first.line:
            continue
        if sum(isinstance(item, ast.Attribute) for item in ast.walk(node)) < 1:
            continue
        if not _reads_only_modules(node, module_names):
            continue
        parent = parents.get(id(node))
        match parent:
            case ast.Call(func=callee) if callee is node:
                continue
            case ast.Subscript(slice=argument) if argument is node:
                continue
        if parent is not None and _reads_only_modules(parent, module_names):
            continue
        expr_text = ast.unparse(node)
        expr_key = ast.dump(node, include_attributes=False)
        if f"`{expr_text}`" in finding.summary:
            candidates.append((expr_key, expr_text))
    unique = tuple(dict.fromkeys(candidates))
    if len(unique) != 1:
        return None
    return unique[0]


@dataclass(frozen=True)
class ReuseModuleExpressionConstantProof:
    """Source-reproved replacement of repeated composite module expressions with their owning constant."""

    owner_file_path: str
    owner_module_name: str
    constant_name: str
    expression_text: str
    consumer_nodes_by_file: tuple[tuple[str, tuple[ast.expr, ...]], ...]
    import_edits: tuple[NominalSourceEdit, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        owner_file_path: str,
        constant_name: str,
        expression_key: str,
    ) -> ReuseModuleExpressionConstantProof:
        owner_module = snapshot.module_nodes_by_file_path.get(owner_file_path)
        if owner_module is None or owner_file_path not in snapshot.sources_by_file_path:
            raise NeedsInput(
                f"owner module {owner_file_path} is unavailable",
                NeededInput.PROOF,
            )
        owner_decls = [
            decl
            for decl in _top_level_constant_declarations_for_expression(
                owner_module, owner_file_path, expression_key
            )
            if decl[1] == constant_name
        ]
        if len(owner_decls) != 1:
            raise NeedsInput(
                f"`{constant_name}` in {owner_file_path} is not a unique immutable top-level "
                "constant for this module expression",
                NeededInput.PROOF,
            )
        _fp, _name, owner_stmt, owner_value_node = owner_decls[0]
        owner_stmt_index = owner_module.body.index(owner_stmt)
        expression_text = ast.unparse(owner_value_node)
        owner_module_name = snapshot.module_import_graph.module_name_for_file_path(
            owner_file_path
        )
        if owner_module_name is None:
            raise NeedsInput(
                f"module name for `{owner_file_path}` could not be resolved",
                NeededInput.PROOF,
            )

        owner_root_names = _expression_root_names(owner_value_node)
        nodes_by_file: dict[str, list[ast.expr]] = defaultdict(list)
        import_edits: list[NominalSourceEdit] = []

        for file_path in sorted(snapshot.module_nodes_by_file_path):
            module_node = snapshot.module_nodes_by_file_path[file_path]
            occurrences = _matching_composite_expressions_in_module(
                module_node, expression_key, owner_root_names
            )
            if not occurrences:
                continue
            parents = _parent_map(module_node)
            consumer_nodes: list[ast.expr] = []
            for occ in occurrences:
                if file_path == owner_file_path and occ is owner_value_node:
                    continue
                if constant_name in _enclosing_scope_bound_names(occ, parents):
                    raise NeedsInput(
                        f"name `{constant_name}` is shadowed locally at {file_path}:{occ.lineno}",
                        NeededInput.SOURCE_CHANGE,
                    )
                if file_path == owner_file_path:
                    enclosing = _enclosing_top_level_stmt(occ, parents, module_node)
                    if enclosing is None:
                        continue
                    inside_deferred_scope = False
                    cur = parents.get(id(occ))
                    while cur is not None and cur is not module_node:
                        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            inside_deferred_scope = True
                            break
                        cur = parents.get(id(cur))
                    if (
                        not inside_deferred_scope
                        and module_node.body.index(enclosing) <= owner_stmt_index
                    ):
                        raise NeedsInput(
                            f"same-module site {file_path}:{occ.lineno} evaluates before `{constant_name}`",
                            NeededInput.SOURCE_CHANGE,
                        )
                consumer_nodes.append(occ)

            if not consumer_nodes:
                continue

            if file_path != owner_file_path:
                if constant_name.startswith("_"):
                    raise NeedsInput(
                        f"constant `{constant_name}` in {owner_file_path} is private; "
                        "export a public name to reuse across modules",
                        NeededInput.SOURCE_CHANGE,
                    )
                if snapshot.module_import_graph.import_would_create_cycle(
                    importing_file_path=file_path,
                    imported_file_path=owner_file_path,
                ):
                    raise NeedsInput(
                        f"importing `{constant_name}` from `{owner_module_name}` into "
                        f"`{file_path}` would create a module cycle",
                        NeededInput.SOURCE_CHANGE,
                    )
                already_imported = _module_already_imports_symbol(
                    module_node, owner_module_name, constant_name
                )
                if not already_imported:
                    if _top_level_binding_count(module_node, constant_name) > 0:
                        raise NeedsInput(
                            f"module `{file_path}` already binds `{constant_name}` to another target",
                            NeededInput.SOURCE_CHANGE,
                        )
                    import_source = snapshot.module_import_graph.required_import_source(
                        importing_file_path=file_path,
                        imported_file_path=owner_file_path,
                        imported_name=constant_name,
                        bound_name=constant_name,
                    )
                    import_edits.append(
                        ModuleImportMutation.from_source(
                            file_path=file_path,
                            import_source=import_source,
                            rationale=(
                                f"Import `{constant_name}` from `{owner_module_name}` "
                                f"to replace repeated `{expression_text}`."
                            ),
                        )
                    )
            nodes_by_file[file_path].extend(consumer_nodes)

        if not nodes_by_file:
            raise NeedsInput(
                f"no consumer sites of `{expression_text}` remain outside `{owner_module_name}.{constant_name}`",
                NeededInput.PROOF,
            )

        return cls(
            owner_file_path=owner_file_path,
            owner_module_name=owner_module_name,
            constant_name=constant_name,
            expression_text=expression_text,
            consumer_nodes_by_file=tuple(
                (fp, tuple(nodes)) for fp, nodes in sorted(nodes_by_file.items())
            ),
            import_edits=tuple(import_edits),
        )

    def rationale(self) -> str:
        return (
            f"Reuse `{self.owner_module_name}.{self.constant_name}` in place of "
            f"repeated module expression `{self.expression_text}`."
        )

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        edits: list[NominalSourceEdit] = []
        for file_path, nodes in self.consumer_nodes_by_file:
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            replacements = tuple(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=self.constant_name,
                )
                for start, end in (
                    geometry.required_node_offsets(node) for node in nodes
                )
            )
            edits.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=replacements,
                    rationale=rationale,
                )
            )
        edits.extend(self.import_edits)
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class ReuseModuleExpressionConstantOperation(RepositorySourceReprovedOperation):
    """Replace repeated composite module expressions with their existing owning module constant."""

    operation_key_value: ClassVar[str] = "reuse_module_expression_constant"
    owner_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    constant_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    expression_key: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = ReuseModuleExpressionConstantProof.proved(
            snapshot,
            self.owner_file_path,
            self.constant_name,
            self.expression_key,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class RepeatedModuleExpressionFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RepeatedModuleExpressionConcept,
):
    """Synthesize `reuse_module_expression_constant` when a unique top-level constant owns a repeated module expression."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "resolving a repeated module expression needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        resolved = _resolve_expression_key_from_finding(finding, snapshot)
        if resolved is None:
            return self.rejected_evaluation(
                "repeated module expression could not be matched uniquely in source AST",
                (NeededInput.SOURCE_CHANGE,),
            )
        expression_key, expression_text = resolved
        evidence_files = tuple(
            dict.fromkeys(loc.file_path for loc in finding.evidence)
        )
        declarations: list[tuple[str, str]] = []
        for file_path in sorted(snapshot.module_nodes_by_file_path):
            module_node = snapshot.module_nodes_by_file_path[file_path]
            for decl_fp, decl_name, _stmt, _val in _top_level_constant_declarations_for_expression(
                module_node, file_path, expression_key
            ):
                if len(evidence_files) == 1 or not decl_name.startswith("_"):
                    declarations.append((decl_fp, decl_name))
        if len(declarations) > 1:
            names = ", ".join(f"`{name}` ({fp})" for fp, name in declarations[:4])
            return self.rejected_evaluation(
                f"multiple top-level constants declare `{expression_text}` ({names}); "
                "pick the owning declaration",
                (NeededInput.OWNER_PICK,),
            )
        if not declarations:
            return self.rejected_evaluation(
                f"no top-level module constant owns `{expression_text}` yet; "
                "declare one constant owner for this expression",
                (NeededInput.SOURCE_CHANGE,),
            )
        owner_file_path, constant_name = declarations[0]
        try:
            proof = ReuseModuleExpressionConstantProof.proved(
                snapshot,
                owner_file_path,
                constant_name,
                expression_key,
            )
            operation = ReuseModuleExpressionConstantOperation(
                owner_file_path=owner_file_path,
                constant_name=constant_name,
                expression_key=expression_key,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "RepeatedModuleExpressionFindingRecipeSynthesizer",
    "ReuseModuleExpressionConstantOperation",
    "ReuseModuleExpressionConstantProof",
)
