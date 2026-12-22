from __future__ import annotations
import ast
import re
from collections.abc import Callable, Iterable, Mapping
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.public_exports import ModulePublicExportSourceAuthority
_IDENT_RE = re.compile('[A-Za-z_][A-Za-z0-9_]*')

def _collect_remaining_name_refs(tree: ast.AST, *, target_names: frozenset[str], excluded_node_ids: frozenset[int], target_attribute: str = '') -> tuple[set[str], bool]:
    remaining: set[str] = set()
    remaining_attribute_refs = False
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if id(node) in excluded_node_ids or isinstance(node, (ast.Import, ast.ImportFrom)): continue
        if isinstance(node, ast.Name):
            if node.id in target_names: remaining.add(node.id)
        elif isinstance(node, ast.Attribute):
            if target_attribute and node.attr == target_attribute: remaining_attribute_refs = True
            stack.extend(ast.iter_child_nodes(node))
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str): remaining.update(target_names.intersection(_IDENT_RE.findall(node.value)))
        else: stack.extend(ast.iter_child_nodes(node))
    return (remaining, remaining_attribute_refs)

def prune_unused_imports_for_removed_nodes(snapshot: CodemodSourceSnapshot, *, removed_root_names_by_file: Mapping[str, set[str]], removed_node_ids_by_file: Mapping[str, set[int]], rationale_for_name: Callable[[str], str], skip_files: frozenset[str]=frozenset()) -> tuple[NominalSourceEdit, ...]:
    cleanup_edits: list[NominalSourceEdit] = []
    for file_path in sorted(removed_root_names_by_file):
        if file_path in skip_files: continue
        module = snapshot.module_nodes_by_file_path[file_path]
        table = ModuleSymbolTable(file_path=file_path, source=snapshot.sources_by_file_path[file_path], module=module)
        if not (candidate_names := frozenset(removed_root_names_by_file[file_path])): continue
        remaining, _ = _collect_remaining_name_refs(module, target_names=candidate_names, excluded_node_ids=frozenset(removed_node_ids_by_file.get(file_path, ())))
        public_export = ModulePublicExportSourceAuthority.from_module(module)
        for bound_name in sorted(candidate_names):
            if not (bound_name in remaining or bound_name in table.explicit_reexport_bound_names or (public_export is not None and bool(public_export.name_references(bound_name))) or (not (bindings := table.import_bindings_by_name.get(bound_name, ())))):
                cleanup_edits.extend((ModuleImportMutation.remove_bound_names(file_path=file_path, names=(bound_name,), scope=scope, rationale=rationale_for_name(bound_name)) for scope in dict.fromkeys((binding.request.scope for binding in bindings))))
    return tuple(cleanup_edits)

def _loaded_name_collector_fn(_target: ast.AST) -> set[str]:
    names: set[str] = set()
    match _target:
        case ast.Name() as node:
            if isinstance(node.ctx, ast.Load): names.add(node.id)
        case ast.Constant() as node:
            try: tokens = _IDENT_RE.findall(node.value)
            except TypeError: return names
            names.update(tokens)
    return names

def prune_imports_for_removed_statements(snapshot: CodemodSourceSnapshot, removed: Iterable[tuple[str, ast.AST]], *, rationale_for_name: Callable[[str], str], skip_files: frozenset[str]=frozenset()) -> tuple[NominalSourceEdit, ...]:
    names_by_file: dict[str, set[str]] = {}
    node_ids_by_file: dict[str, set[int]] = {}
    for file_path, node in removed:
        _collector_names = _loaded_name_collector_fn(node)
        names_by_file.setdefault(file_path, set()).update(_collector_names)
        node_ids_by_file.setdefault(file_path, set()).add(id(node))
    return prune_unused_imports_for_removed_nodes(snapshot, removed_root_names_by_file=names_by_file, removed_node_ids_by_file=node_ids_by_file, rationale_for_name=rationale_for_name, skip_files=skip_files)
