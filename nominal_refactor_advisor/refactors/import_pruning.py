from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Mapping

from nominal_refactor_advisor.ast_projection import LoadContextProbe
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.public_exports import ModulePublicExportSourceAuthority

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class _RemainingNameReferenceCollector(ast.NodeVisitor):
    """Collect references to `target_names` outside import statements and removed base nodes."""

    def __init__(
        self,
        *,
        target_names: frozenset[str],
        excluded_node_ids: frozenset[int],
        target_attribute: str = "",
    ) -> None:
        self._target_names = target_names
        self._excluded_node_ids = excluded_node_ids
        self._target_attribute = target_attribute
        self.remaining: set[str] = set()
        self.remaining_attribute_refs = False

    def visit(self, node: ast.AST) -> None:
        if id(node) in self._excluded_node_ids:
            return
        super().visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        return

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._target_names:
            self.remaining.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self._target_attribute and node.attr == self._target_attribute:
            self.remaining_attribute_refs = True
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            tokens = _IDENT_RE.findall(node.value)  # type: ignore[arg-type]
        except TypeError:
            return
        self.remaining.update(self._target_names.intersection(tokens))


def prune_unused_imports_for_removed_nodes(
    snapshot: CodemodSourceSnapshot,
    *,
    removed_root_names_by_file: Mapping[str, set[str]],
    removed_node_ids_by_file: Mapping[str, set[int]],
    rationale_for_name: Callable[[str], str],
    skip_files: frozenset[str] = frozenset(),
) -> tuple[NominalSourceEdit, ...]:
    """Emit `ModuleImportMutation.remove_bound_names` for imported names whose only
    remaining references lived inside the removed AST subtrees."""

    cleanup_edits: list[NominalSourceEdit] = []
    for file_path in sorted(removed_root_names_by_file):
        if file_path in skip_files:
            continue
        module = snapshot.module_nodes_by_file_path[file_path]
        table = ModuleSymbolTable(
            file_path=file_path,
            source=snapshot.sources_by_file_path[file_path],
            module=module,
        )
        candidate_names = frozenset(removed_root_names_by_file[file_path])
        if not candidate_names:
            continue
        collector = _RemainingNameReferenceCollector(
            target_names=candidate_names,
            excluded_node_ids=frozenset(removed_node_ids_by_file.get(file_path, ())),
        )
        collector.visit(module)
        public_export = ModulePublicExportSourceAuthority.from_module(module)
        for bound_name in sorted(candidate_names):
            if (
                bound_name in collector.remaining
                or bound_name in table.explicit_reexport_bound_names
            ):
                continue
            if public_export is not None and bool(
                public_export.name_references(bound_name)
            ):
                continue
            bindings = table.import_bindings_by_name.get(bound_name, ())
            if not bindings:
                continue
            for scope in dict.fromkeys(binding.request.scope for binding in bindings):
                cleanup_edits.append(
                    ModuleImportMutation.remove_bound_names(
                        file_path=file_path,
                        names=(bound_name,),
                        scope=scope,
                        rationale=rationale_for_name(bound_name),
                    )
                )
    return tuple(cleanup_edits)


class _LoadedNameCollector(ast.NodeVisitor):
    """Every name a removed subtree reads: the imports it may have been the last
    reader of."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if LoadContextProbe.is_load_context(node.ctx):
            self.names.add(node.id)

    def visit_Constant(self, node: ast.Constant) -> None:
        try:
            tokens = _IDENT_RE.findall(node.value)  # type: ignore[arg-type]
        except TypeError:
            return
        self.names.update(tokens)


def prune_imports_for_removed_statements(
    snapshot: CodemodSourceSnapshot,
    removed: Iterable[tuple[str, ast.AST]],
    *,
    rationale_for_name: Callable[[str], str],
    skip_files: frozenset[str] = frozenset(),
) -> tuple[NominalSourceEdit, ...]:
    """Remove each import whose last reader is among the `removed` statements,
    given as (file path, AST node) of the snapshot's own parse."""

    names_by_file: dict[str, set[str]] = {}
    node_ids_by_file: dict[str, set[int]] = {}
    for file_path, node in removed:
        collector = _LoadedNameCollector()
        collector.visit(node)
        names_by_file.setdefault(file_path, set()).update(collector.names)
        node_ids_by_file.setdefault(file_path, set()).add(id(node))
    return prune_unused_imports_for_removed_nodes(
        snapshot,
        removed_root_names_by_file=names_by_file,
        removed_node_ids_by_file=node_ids_by_file,
        rationale_for_name=rationale_for_name,
        skip_files=skip_files,
    )
