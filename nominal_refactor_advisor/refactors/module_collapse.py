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
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule, collect_family_items
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_module_declarations import is_script_guard
from nominal_refactor_advisor.codemod_paths import SourcePathCandidateSet, SourcePathResolutionAuthority
from nominal_refactor_advisor.codemod_payload import BooleanPayloadValueCodec, StringArrayPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.codemod_source_edits import Include, NominalSourceEdit, SourceFileDeletion, SourceInsertion, SourceInsertionBoundary, SourceNodeSpan, SourceTextGeometry
from nominal_refactor_advisor.codemod_spacing import SourceInsertionLayer
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.module_node_index import ModuleImportStatements
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.module_move import DissolvedModuleReport, DissolveModuleOperation
from nominal_refactor_advisor.refactors.module_move_redirects import FilesReachingModule, ModuleNameRedirect
from nominal_refactor_advisor.relocation_observations import _name_id_or_none
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFacts, ModuleReferenceFamily, ProjectEntryPoints, TestCollection, UnreachedModules

_PACKAGE_ENTRY_FILENAMES: frozenset[str] = frozenset({'__init__.py', '__main__.py'})
_IDENT_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')
_TYPING_COLLECTIONS_ABC_REEXPORTS: frozenset[str] = frozenset(collections.abc.__all__) & frozenset(typing.__all__)
MODULE_IDENTITY_BOUND_BASES: frozenset[str] = frozenset({'ModuleMembers', 'Sealed'})
CLASS_MODULE_IDENTITY_HOOKS: frozenset[str] = frozenset({'__init_subclass__', 'validate_module_name'})
_METACLASS_MODULE_IDENTITY_HOOKS: frozenset[str] = frozenset({'__new__', '__init__'})
_METACLASS_ROOT_BASES: frozenset[str] = frozenset({'type', 'ABCMeta'})
_CLASS_FACTORY_NAMES: frozenset[str] = frozenset({'declare_record', 'declare_member', 'declare_dataclass_member', 'make_dataclass', 'namedtuple', 'new_class'})


def class_def_module_identity_hook(cls_node: ast.ClassDef, *, include_metaclass_hooks: bool = False) -> str | None:
    hooks = CLASS_MODULE_IDENTITY_HOOKS | _METACLASS_MODULE_IDENTITY_HOOKS if include_metaclass_hooks else CLASS_MODULE_IDENTITY_HOOKS
    for item in cls_node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in hooks:
            stack: list[ast.AST] = list(ast.iter_child_nodes(item))
            while stack:
                cur = stack.pop()
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
                if isinstance(cur, ast.Attribute) and cur.attr == '__module__': return item.name
                stack.extend(ast.iter_child_nodes(cur))
    return None


def declarations_module_global_dependency(declarations: Sequence[ast.stmt], *, same_package: bool) -> str | None:
    sensitive = frozenset({'__file__', '__name__'}) if same_package else frozenset({'__file__', '__name__', '__package__'})
    stack: list[ast.AST] = list(reversed(declarations))
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name) and cur.id in sensitive and isinstance(cur.ctx, ast.Load): return cur.id
        if isinstance(cur, ast.Call):
            callee = cur.func.id if isinstance(cur.func, ast.Name) else cur.func.attr if isinstance(cur.func, ast.Attribute) else None
            if callee in _CLASS_FACTORY_NAMES and '__name__' in sensitive:
                children = [cur.func, *(a for a in cur.args if not (isinstance(a, ast.Name) and a.id == '__name__')), *(kw.value for kw in cur.keywords if not (isinstance(kw.value, ast.Name) and kw.value.id == '__name__'))]
                stack.extend(reversed(children))
                continue
        stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return None


def _is_type_checking_guard(stmt: ast.If) -> bool:
    if stmt.orelse: return False
    t = stmt.test
    return (isinstance(t, ast.Name) and t.id == 'TYPE_CHECKING') or (isinstance(t, ast.Attribute) and t.attr == 'TYPE_CHECKING')


def _is_docstring(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _is_future_import(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module == '__future__'


def _all_export_value(stmt: ast.stmt) -> tuple[bool, ast.expr | None]:
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and _name_id_or_none(stmt.targets[0]) == '__all__': return (True, stmt.value)
    if isinstance(stmt, ast.AnnAssign) and _name_id_or_none(stmt.target) == '__all__': return (True, stmt.value)
    return (False, None)


def _explicit_all_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(module):
        is_all, val = _all_export_value(node) if isinstance(node, (ast.Assign, ast.AnnAssign)) else (False, None)
        if not is_all or val is None: continue
        try: items = tuple(ast.literal_eval(val))
        except (ValueError, TypeError): continue
        names.update(item for item in items if isinstance(item, str))
    return frozenset(names)


class _TopLevelStatementClassifier:
    def __init__(self, *, allow_docstring: bool) -> None:
        self.allow_docstring = allow_docstring
        self.future_names: set[str] = set()
        self.runtime_imports: list[ast.Import | ast.ImportFrom] = []
        self.type_checking_imports: list[ast.Import | ast.ImportFrom] = []
        self.declarations: list[ast.stmt] = []
        self.class_defs: list[ast.ClassDef] = []
        self.declared_names: list[str] = []
        self.side_effect_lines: list[int] = []

    def classify(self, stmt: ast.stmt, *, is_first: bool) -> None:
        if (is_first and self.allow_docstring and _is_docstring(stmt)) or _all_export_value(stmt)[0]: return
        match stmt:
            case ast.Import():
                self.runtime_imports.append(stmt)
            case ast.ImportFrom():
                if _is_future_import(stmt): self.future_names.update(a.name for a in stmt.names)
                else: self.runtime_imports.append(stmt)
            case ast.If():
                if _is_type_checking_guard(stmt) and all(isinstance(c, (ast.Import, ast.ImportFrom)) for c in stmt.body):
                    self.type_checking_imports.extend(c for c in stmt.body if isinstance(c, (ast.Import, ast.ImportFrom)))
                else:
                    self.side_effect_lines.append(stmt.lineno)
            case ast.ClassDef():
                self.declarations.append(stmt)
                self.class_defs.append(stmt)
                self.declared_names.append(stmt.name)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                self.declarations.append(stmt)
                self.declared_names.append(stmt.name)
            case ast.TypeAlias():
                self.declarations.append(stmt)
                self.declared_names.append(stmt.name.id)
            case ast.Assign():
                target_names: list[str] = []
                for target in stmt.targets:
                    if (tid := _name_id_or_none(target)) is None:
                        self.side_effect_lines.append(stmt.lineno)
                        return
                    target_names.append(tid)
                self.declarations.append(stmt)
                self.declared_names.extend(target_names)
            case ast.AnnAssign():
                if (tid := _name_id_or_none(stmt.target)) is None:
                    self.side_effect_lines.append(stmt.lineno)
                    return
                self.declarations.append(stmt)
                self.declared_names.append(tid)
            case ast.Pass():
                return
            case _:
                self.side_effect_lines.append(stmt.lineno)


def _classify_statements(statements: Sequence[ast.stmt], *, allow_docstring: bool = True) -> _TopLevelStatementClassifier:
    classifier = _TopLevelStatementClassifier(allow_docstring=allow_docstring)
    for idx, stmt in enumerate(statements): classifier.classify(stmt, is_first=idx == 0)
    return classifier


def module_is_declaration_empty(module: ast.Module) -> bool:
    c = _classify_statements(module.body)
    return not c.declarations and not c.side_effect_lines


def _snapshot_module_identity_classes(snapshot: CodemodSourceSnapshot) -> tuple[Mapping[str, str], Mapping[str, str]]:
    def _build() -> tuple[dict[str, str], dict[str, str]]:
        class_hooks: dict[str, str] = {}
        meta_hooks: dict[str, str] = {}
        for parsed in snapshot.parsed_modules:
            mod_name = parsed.module_name
            for cls_node in _classify_statements(parsed.module.body).class_defs:
                symbol = f'{mod_name}.{cls_node.name}'
                if (hook := class_def_module_identity_hook(cls_node)): class_hooks[symbol] = hook
                if (meta_hook := class_def_module_identity_hook(cls_node, include_metaclass_hooks=True)) and any(ExpressionReference.decoded(b).terminal_name in _METACLASS_ROOT_BASES for b in cls_node.bases):
                    meta_hooks[symbol] = meta_hook
                    meta_hooks.setdefault(cls_node.name, meta_hook)
        return (class_hooks, meta_hooks)
    return snapshot.retained_operation_derivation(('module_identity_bound_classes',), _build)


def _require_no_module_identity_bound_declarations(snapshot: CodemodSourceSnapshot, source_parsed: ParsedModule, dest_parsed: ParsedModule, declarations: Sequence[ast.stmt], moved_classes: Sequence[ast.ClassDef]) -> None:
    source_module, dest_module = source_parsed.module_name, dest_parsed.module_name
    if (global_dep := declarations_module_global_dependency(declarations, same_package=source_module.rpartition('.')[0] == dest_module.rpartition('.')[0])):
        raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: declaration reads module-bound global `{global_dep}`')
    if not moved_classes: return
    verdicts = snapshot.class_overlap_verdicts
    class_hooks, meta_hooks = _snapshot_module_identity_classes(snapshot)
    for cls_node in moved_classes:
        cls_symbol = f'{source_module}.{cls_node.name}'
        try: ancestor_symbols = list(verdicts.linearized(cls_symbol))
        except (ValueError, NeedsInput):
            seen: set[str] = set()
            ancestor_symbols = []
            queue = [cls_symbol]
            while queue:
                if (cur := queue.pop(0)) in seen: continue
                seen.add(cur)
                ancestor_symbols.append(cur)
                if (anc_cls := verdicts.ancestor(cur)) is not None: queue.extend(anc_cls.resolved_base_symbols)
        candidate_base_names = [*ancestor_symbols, *(leaf for b in cls_node.bases if (leaf := ExpressionReference.decoded(b).terminal_name))]
        metaclass_names = [m for kw in cls_node.keywords if kw.arg == 'metaclass' and (m := ExpressionReference.decoded(kw.value).terminal_name)]
        for anc_sym in ancestor_symbols:
            if (hook := class_hooks.get(anc_sym)):
                raise ValueError(f"cannot inline {source_module!r} into {dest_module!r}: `{cls_node.name}` inherits `{anc_sym.rsplit('.', 1)[-1]}` whose `{hook}` depends on `.__module__`")
            if (anc_cls := verdicts.ancestor(anc_sym)) is not None:
                candidate_base_names.extend(anc_cls.declared_base_names)
                metaclass_names.extend(anc_cls.metaclass_names)
        for name in candidate_base_names:
            if (leaf := name.split('[', 1)[0].rsplit('.', 1)[-1]) in MODULE_IDENTITY_BOUND_BASES:
                raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: `{cls_node.name}` inherits module-identity base `{leaf}`')
        for meta_name in metaclass_names:
            meta_leaf = meta_name.rsplit('.', 1)[-1]
            if (meta_hook := (meta_hooks.get(meta_name) or meta_hooks.get(meta_leaf))):
                raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: `{cls_node.name}` uses metaclass `{meta_leaf}` whose `{meta_hook}` depends on `.__module__`')


def is_package_entry_path(file_path: str | Path) -> bool: return Path(file_path).name in _PACKAGE_ENTRY_FILENAMES


def _snapshot_module_reference_facts(snapshot: CodemodSourceSnapshot) -> tuple[ModuleReferenceFacts, ...]:
    def _build() -> tuple[ModuleReferenceFacts, ...]:
        modules = snapshot.parsed_modules
        CollectedFamilyCacheContext.preload_family_batches(modules, ModuleReferenceFamily)
        return tuple(fact for module in modules for fact in collect_family_items(module, ModuleReferenceFamily))
    return snapshot.retained_operation_derivation(('module_reference_facts',), _build)


def _referenced_names_in_nodes(nodes: Iterable[ast.AST], *, defer_function_bodies: bool = False, defer_annotations: bool = False) -> frozenset[str]:
    names: set[str] = set()
    stack: list[ast.AST] = list(nodes)
    while stack:
        cur = stack.pop()
        match cur:
            case ast.FunctionDef() | ast.AsyncFunctionDef() if defer_function_bodies:
                skip_ids = {id(s) for s in cur.body}
                if defer_annotations: skip_ids.add(id(cur.returns))
                stack.extend(c for c in ast.iter_child_nodes(cur) if id(c) not in skip_ids)
            case ast.arg() if defer_annotations:
                continue
            case ast.Lambda() if defer_function_bodies:
                stack.append(cur.args)
            case ast.Name():
                names.add(cur.id)
            case ast.Constant() if isinstance(cur.value, str):
                names.update(_IDENT_RE.findall(cur.value))
            case _:
                stack.extend(ast.iter_child_nodes(cur))
    return frozenset(names)


def _non_import_stmts(stmts: Iterable[ast.stmt]) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for s in stmts:
        if isinstance(s, (ast.Import, ast.ImportFrom)): continue
        if isinstance(s, ast.If) and _is_type_checking_guard(s):
            out.extend(c for c in s.body if not isinstance(c, (ast.Import, ast.ImportFrom)))
        else:
            out.append(s)
    return out


def _referenced_names_outside_imports(module: ast.Module) -> frozenset[str]:
    return _referenced_names_in_nodes(_non_import_stmts(module.body))


def _has_suppression_comment(source_lines: tuple[str, ...], stmt: ast.stmt) -> bool:
    return any('# noqa' in (low := line.lower()) or '# type: ignore' in low for line in source_lines[max(stmt.lineno - 1, 0):min(stmt.end_lineno or stmt.lineno, len(source_lines))])


def _prunable_top_level_import_bindings(parsed: ParsedModule, snapshot: CodemodSourceSnapshot) -> dict[ModuleImportScope, tuple[str, ...]]:
    source_lines = tuple(parsed.source.splitlines())
    protected = _explicit_all_names(parsed.module) | snapshot.names_imported_from_module(parsed.file_path, parsed.module_name)
    by_scope: dict[ModuleImportScope, tuple[str, ...]] = {}
    for scope in ModuleImportScope:
        eligible = [
            bound
            for stmt in scope.import_statements(parsed.module)
            if not _is_future_import(stmt) and not _has_suppression_comment(source_lines, stmt)
            for proj in (ImportBoundNameProjection(stmt),)
            for alias in stmt.names
            if alias.name != '*' and not (alias.asname and alias.asname == alias.name) and (bound := proj.alias_bound_name(alias)) not in protected
        ]
        if eligible: by_scope[scope] = tuple(dict.fromkeys(eligible))
    return by_scope


def reexport_blocked_unused_imports(snapshot: CodemodSourceSnapshot, source_path: str, candidate_names: tuple[str, ...] = ()) -> tuple[str, ...]:
    parsed = snapshot.parsed_module_for_source_path(source_path)
    if not (downstream := snapshot.names_imported_from_module(source_path, parsed.module_name)): return ()
    protected = _referenced_names_outside_imports(parsed.module) | _explicit_all_names(parsed.module)
    allowed = frozenset(candidate_names) if candidate_names else None
    source_lines = tuple(parsed.source.splitlines())
    blocked = [
        bound
        for scope in ModuleImportScope
        for stmt in scope.import_statements(parsed.module)
        if not _is_future_import(stmt) and not _has_suppression_comment(source_lines, stmt)
        for proj in (ImportBoundNameProjection(stmt),)
        for alias in stmt.names
        if alias.name != '*' and not (alias.asname and alias.asname == alias.name)
        and (bound := proj.alias_bound_name(alias)) in downstream and bound not in protected and (allowed is None or bound in allowed)
    ]
    return tuple(dict.fromkeys(blocked))


def newly_unused_import_names(*, before_mod: ParsedModule, after_mod: ParsedModule, snapshot: CodemodSourceSnapshot) -> tuple[str, ...]:
    used_before = _referenced_names_outside_imports(before_mod.module)
    used_after = _referenced_names_outside_imports(after_mod.module)
    return tuple(dict.fromkeys(name for names in _prunable_top_level_import_bindings(after_mod, snapshot).values() for name in names if name in used_before and name not in used_after))


def _import_binding_info(parsed: ParsedModule, stmt: ast.Import | ast.ImportFrom, alias: ast.alias) -> tuple[tuple[str, str, str], str, tuple[str, ...]]:
    as_suffix = f' as {alias.asname}' if alias.asname else ''
    if isinstance(stmt, ast.Import): return (('import', alias.name, ''), f'import {alias.name}{as_suffix}', (alias.name,))
    resolved = parsed.module_path_identity.resolve_import_from_module(imported_module=stmt.module, level=stmt.level)
    if resolved is None: raise ValueError(f'{parsed.file_path!r}:{stmt.lineno} has an unresolvable relative import')
    return (('from', resolved, alias.name), f'from {resolved} import {alias.name}{as_suffix}', (resolved, f'{resolved}.{alias.name}'))


def _top_level_import_signatures(parsed: ParsedModule) -> dict[str, tuple[tuple[str, str, str], ModuleImportScope]]:
    signatures: dict[str, tuple[tuple[str, str, str], ModuleImportScope]] = {}
    for scope in (ModuleImportScope.TYPE_CHECKING, ModuleImportScope.RUNTIME):
        for stmt in scope.import_statements(parsed.module):
            if _is_future_import(stmt): continue
            proj = ImportBoundNameProjection(stmt)
            for alias in stmt.names:
                if alias.name != '*': signatures[proj.alias_bound_name(alias)] = (_import_binding_info(parsed, stmt, alias)[0], scope)
    return signatures


def _module_binding_surface(snapshot: CodemodSourceSnapshot, file_path: str) -> tuple[Mapping[str, tuple[tuple[str, str, str], ModuleImportScope]], frozenset[str]]:
    def _build() -> tuple[dict[str, tuple[tuple[str, str, str], ModuleImportScope]], frozenset[str]]:
        parsed = snapshot.parsed_module_for_source_path(file_path)
        return (_top_level_import_signatures(parsed), frozenset(_classify_statements(parsed.module.body).declared_names))
    return snapshot.retained_operation_derivation(('module_binding_surface', file_path), _build)


def _resolve_canonical_import_signature(snapshot: CodemodSourceSnapshot, sig: tuple[str, str, str]) -> tuple[str, str, str]:
    current = sig
    seen: set[tuple[str, str, str]] = set()
    graph = snapshot.module_import_graph
    while current not in seen:
        seen.add(current)
        kind, mod_name, symbol_name = current
        if not symbol_name: return current
        if mod_name == 'typing' and symbol_name in _TYPING_COLLECTIONS_ABC_REEXPORTS: return (kind, 'collections.abc', symbol_name)
        if (source_file := graph.unique_source_file_for_module_name(mod_name)) is None: return current
        imports_by_bound, declared_names = _module_binding_surface(snapshot, source_file.file_path)
        if symbol_name in declared_names or (reexported := imports_by_bound.get(symbol_name)) is None: return current
        current = reexported[0]
    return current


def _would_introduce_import_cycle_without_source(graph: SourceModuleImportGraph, *, dest_module: str, deleted_source_module: str, added_targets: Iterable[str]) -> tuple[str, ...] | None:
    edges_by_mod, known = graph.import_edges_by_module, graph.known_module_names
    new_targets = {t for raw in added_targets for t in graph.known_import_targets(raw) if t in known and t != dest_module and t != deleted_source_module}
    for target in sorted(new_targets):
        visited = {target}
        stack: list[tuple[str, tuple[str, ...]]] = [(target, (dest_module, target))]
        while stack:
            current, path = stack.pop()
            for nxt in edges_by_mod.get(current, ()):
                if nxt == deleted_source_module: continue
                if nxt == dest_module: return (*path, dest_module)
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, (*path, nxt)))
    return None


def _top_level_import_stmt_matches(dest_parsed: ParsedModule, stmt: ast.stmt, *, source_module: str, referenced_by_decls: frozenset[str], carried_from_modules: frozenset[str]) -> bool:
    c = _classify_statements((stmt,), allow_docstring=False)
    if c.declarations or c.side_effect_lines: return False
    identity = dest_parsed.module_path_identity
    for imp in (*c.runtime_imports, *c.type_checking_imports):
        if isinstance(imp, ast.ImportFrom):
            resolved = identity.resolve_import_from_module(imported_module=imp.module, level=imp.level) or (imp.module or '')
            if resolved == source_module or resolved in carried_from_modules: return True
        proj = ImportBoundNameProjection(imp)
        if any(proj.alias_bound_name(a) in referenced_by_decls for a in imp.names): return True
    return False


def _declaration_insertion_index_and_line(dest_parsed: ParsedModule, dest_source: str, *, source_module: str, referenced_by_decls: frozenset[str], carried_from_modules: frozenset[str]) -> tuple[int, int]:
    geometry = SourceTextGeometry(dest_source)
    body = dest_parsed.module.body
    first_script_guard_idx = next((idx for idx, s in enumerate(body) if is_script_guard(s)), None)
    scan_end = first_script_guard_idx if first_script_guard_idx is not None else len(body)
    last_req = -1
    for idx, stmt in enumerate(body[:scan_end]):
        if not (idx == 0 and _is_docstring(stmt)) and not _non_import_stmts((stmt,)) and _top_level_import_stmt_matches(dest_parsed, stmt, source_module=source_module, referenced_by_decls=referenced_by_decls, carried_from_modules=carried_from_modules):
            last_req = idx
    for idx in range(last_req + 1 if last_req >= 0 else 0, scan_end):
        stmt = body[idx]
        if idx == 0 and _is_docstring(stmt): continue
        if _non_import_stmts((stmt,)): return (idx, geometry.node_start_line(SourceNodeSpan(stmt, Include)))
    return (first_script_guard_idx, geometry.node_start_line(SourceNodeSpan(body[first_script_guard_idx], Include))) if first_script_guard_idx is not None else (len(body), len(dest_source.splitlines()) + 1)


def _extract_statement_block_source(source: str, declarations: tuple[ast.stmt, ...]) -> tuple[str, ...]:
    geometry, lines = SourceTextGeometry(source), source.splitlines(keepends=True)
    blocks: list[str] = []
    for stmt in declarations:
        span = geometry.node_line_span(SourceNodeSpan(stmt, Include))
        block = ''.join(lines[span.start_line - 1:span.end_line])
        blocks.append(block if not block or block.endswith('\n') else f'{block}\n')
    return tuple('\n\n'.join(blocks).splitlines(keepends=True))


def _actual_importer_paths(snapshot: CodemodSourceSnapshot, source_path: str, source_module: str) -> tuple[str, ...]:
    return tuple(sorted(f.file_path for f in _snapshot_module_reference_facts(snapshot) if f.file_path != source_path and source_module in f.imported))


def is_file_path_reached(file_path: str, reached_paths: set[str] | frozenset[str], *, stop_at: Path | None = None) -> bool:
    if not reached_paths: return False
    path = Path(os.path.normpath(file_path))
    if str(path) in reached_paths: return True
    boundary = Path(os.path.normpath(str(stop_at))) if stop_at is not None else next((p for p in path.parents if (p / 'pyproject.toml').is_file() or (p / '.git').exists()), None)
    for parent in path.parents:
        if (boundary is not None and (parent == boundary or not parent.is_relative_to(boundary))) or (boundary is None and parent == parent.parent): break
        if str(parent) in reached_paths: return True
    return False


def _require_not_public_or_dynamic_entry(snapshot: CodemodSourceSnapshot, source_parsed: ParsedModule, *, verb_label: str, dest_parsed: ParsedModule | None = None, allow_public_prefixes: bool = False) -> None:
    source_path, source_module = source_parsed.file_path, source_parsed.module_name
    if Path(source_path).name in _PACKAGE_ENTRY_FILENAMES: raise ValueError(f'cannot {verb_label} package entry file {source_path!r} ({source_module!r})')
    all_facts = _snapshot_module_reference_facts(snapshot)
    if (own := next((f for f in all_facts if f.file_path == source_path), None)) is not None and own.runs_as_script:
        raise ValueError(f"cannot {verb_label} {source_module!r}: module has an `if __name__ == '__main__':` guard")
    entry_points = ProjectEntryPoints.declared_for(Path(f.file_path) for f in all_facts)
    if entry_points.protects_entry_point(source_module) if allow_public_prefixes else entry_points.protects(source_module):
        raise ValueError(f"cannot {verb_label} {source_module!r}: {('declared as a pyproject entry point' if allow_public_prefixes else 'declared as a pyproject entry point or public-module (pass --allow-internal with --with to relax public-modules)')}")
    if TestCollection.declared_for(Path(source_path)).collects(source_path): raise ValueError(f'cannot {verb_label} {source_module!r}: collected as a test module')
    for fact in all_facts:
        if fact.file_path == source_path: continue
        if source_module in fact.named: raise ValueError(f'cannot {verb_label} {source_module!r}: referenced by string in {fact.file_path!r}')
        if fact.paths and is_file_path_reached(source_path, frozenset(fact.reached_files())): raise ValueError(f'cannot {verb_label} {source_module!r}: file path referenced in {fact.file_path!r}')
        if fact.enumerated and not TestCollection.declared_for(Path(fact.file_path)).collects(fact.file_path):
            for walk in fact.enumerated:
                if (walk.walks(source_module) or walk.walks_file_path(source_path)) and not (dest_parsed is not None and (walk.walks(dest_parsed.module_name) or walk.walks_file_path(dest_parsed.file_path))):
                    raise ValueError(f'cannot {verb_label} {source_module!r}: enumerated by a package walk in {fact.file_path!r}')


def _check_module_object_imports(parsed: ParsedModule, file_path: str, source_module: str) -> list[ast.ImportFrom]:
    package, _, leaf = source_module.rpartition('.')
    identity = parsed.module_path_identity
    from_imports: list[ast.ImportFrom] = []
    for stmt in parsed.fact(ModuleImportStatements).imports:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                if a.name == source_module or a.name.startswith(f'{source_module}.'):
                    raise ValueError(f'cannot inline {source_module!r}: {file_path!r}:{stmt.lineno} imports module object `{a.name}`')
        else:
            resolved = identity.resolve_import_from_module(imported_module=stmt.module, level=stmt.level)
            if resolved == package and any(a.name == leaf for a in stmt.names):
                raise ValueError(f'cannot inline {source_module!r}: {file_path!r}:{stmt.lineno} imports module object `{leaf}`')
            if resolved == source_module: from_imports.append(stmt)
    return from_imports


@dataclass(frozen=True, kw_only=True)
class _ModuleDeletionOperation(RepositorySourceReprovedOperation):
    deletion_action_label: ClassVar[str]

    def source_file_deletions(self, context: CodemodSelectorContext) -> tuple[SourceFileDeletion, ...]:
        source_path = self.required_source_path(context, self.operation_key())
        return (SourceFileDeletion(operation_type=type(self), file_path=source_path, rationale=self.rationale_text(f'{self.deletion_action_label} {source_path!r}.')),)


@dataclass(frozen=True, kw_only=True)
class DeleteDeadModuleOperation(_ModuleDeletionOperation):
    deletion_action_label: ClassVar[str] = 'Delete dead module'

    def preflight_reports(self, context: CodemodSelectorContext) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.source_edits(context)
            source_path = self.required_source_path(context, self.operation_key())
        except CodemodOperationPreflightError as error: return (error.report,)
        return (CodemodOperationPreflightReport(operation=self.operation_key(), status=CodemodPreflightStatus.PASSED, message=f'Proved dead module {source_path!r} has zero importers, entry points, or dynamic loaders', detail=DissolvedModuleReport(deleted_path=source_path, owner_paths_by_name=())),)

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        parsed = snapshot.parsed_module_for_source_path(source_path)
        source_module = parsed.module_name
        _require_not_public_or_dynamic_entry(snapshot, parsed, verb_label='delete dead module')
        if (importers := _actual_importer_paths(snapshot, source_path, source_module)):
            raise ValueError(f"cannot delete {source_module!r}: imported by {len(importers)} module(s) ({', '.join(importers[:4])})")
        if source_module not in snapshot.retained_operation_derivation(('unreached_modules',), lambda: UnreachedModules.from_facts(_snapshot_module_reference_facts(snapshot))).module_names:
            raise ValueError(f'cannot delete {source_module!r}: module is reached by an enclosing repo consumer, path reference, or generic module loader')
        return ()


@dataclass(frozen=True, kw_only=True)
class InlineThinModuleOperation(_ModuleDeletionOperation):
    deletion_action_label: ClassVar[str] = 'Inline thin module'
    destination_path: str | None = None
    allow_internal: bool = False

    def _resolve_destination_path(self, snapshot: CodemodSourceSnapshot, source_parsed: ParsedModule) -> str:
        source_path, source_module = source_parsed.file_path, source_parsed.module_name
        if self.destination_path is not None:
            resolved = SourcePathResolutionAuthority(requested_path=self.destination_path, candidate_set=SourcePathCandidateSet.from_paths(snapshot.source_file_paths)).required_path()
            if resolved == source_path: raise ValueError(f'inline_thin_module destination must differ from source: {source_path!r}')
            return resolved
        if not (importers := _actual_importer_paths(snapshot, source_path, source_module)): raise ValueError(f'{source_module!r} has 0 importers; use `delete-dead-module` instead')
        if len(importers) > 1: raise ValueError(f"{source_module!r} has {len(importers)} importers ({', '.join(importers[:4])}); pass --into DEST to inline")
        return importers[0]

    def preflight_reports(self, context: CodemodSelectorContext) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            self.source_edits(context)
            source_path = self.required_source_path(context, self.operation_key())
            snapshot = context.execution_snapshot()
            source_parsed = snapshot.parsed_module_for_source_path(source_path)
            dest_path = self._resolve_destination_path(snapshot, source_parsed)
        except CodemodOperationPreflightError as error: return (error.report,)
        c = _classify_statements(source_parsed.module.body)
        return (CodemodOperationPreflightReport(operation=self.operation_key(), status=CodemodPreflightStatus.PASSED, message=f'Inlined thin module {source_path!r} into {dest_path!r}', detail=DissolvedModuleReport(deleted_path=source_path, owner_paths_by_name=tuple((name, dest_path) for name in dict.fromkeys(c.declared_names)))),)

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        source_parsed = snapshot.parsed_module_for_source_path(source_path)
        source_module = source_parsed.module_name
        dest_path = self._resolve_destination_path(snapshot, source_parsed)
        dest_parsed = snapshot.parsed_module_for_source_path(dest_path)
        _require_not_public_or_dynamic_entry(snapshot, source_parsed, verb_label='inline thin module', dest_parsed=dest_parsed, allow_public_prefixes=self.allow_internal)
        dest_module = dest_parsed.module_name
        src_cls = _classify_statements(source_parsed.module.body)
        if src_cls.side_effect_lines:
            raise ValueError(f"cannot inline {source_module!r}: top-level side-effect statement(s) at line(s) {', '.join(str(ln) for ln in src_cls.side_effect_lines[:4])}")
        if not src_cls.declarations: return DissolveModuleOperation(target=self.target, successor_path=dest_path, rationale=self.rationale).source_edits_from_snapshot(snapshot)
        _require_no_module_identity_bound_declarations(snapshot, source_parsed, dest_parsed, src_cls.declarations, src_cls.class_defs)
        dest_cls = _classify_statements(dest_parsed.module.body)
        if 'annotations' in src_cls.future_names and 'annotations' not in dest_cls.future_names:
            raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: {source_module!r} uses `from __future__ import annotations` while {dest_module!r} does not')
        moved_names = tuple(dict.fromkeys(src_cls.declared_names))
        moved_name_set, dest_declared_set = frozenset(moved_names), frozenset(dest_cls.declared_names)
        if (decl_collisions := sorted(moved_name_set & dest_declared_set)):
            raise ValueError(f"cannot inline {source_module!r} into {dest_module!r}: top-level name collision on {', '.join(decl_collisions)}")
        dest_import_sigs = _top_level_import_signatures(dest_parsed)
        scoped_ids = {id(s): sc for sc in ModuleImportScope for s in sc.import_statements(dest_parsed.module)}
        removals: list[ModuleImportMutation] = []
        imported_from_source: set[str] = set()
        for stmt in _check_module_object_imports(dest_parsed, dest_path, source_module):
            if (scope := scoped_ids.get(id(stmt))) is None: raise ValueError(f'cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} imports it inside a function/block')
            names_to_remove: list[str] = []
            for a in stmt.names:
                if a.name == '*': raise ValueError(f'cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} uses a star import')
                if a.asname and a.asname != a.name: raise ValueError(f'cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} aliases `{a.name} as {a.asname}`')
                if a.name not in moved_name_set: raise ValueError(f'cannot inline {source_module!r}: {dest_path!r}:{stmt.lineno} imports re-exported `{a.name}`')
                names_to_remove.append(a.name)
                imported_from_source.add(a.name)
            if names_to_remove:
                removals.append(ModuleImportMutation.remove_bound_names(file_path=dest_path, names=names_to_remove, scope=scope, rationale=self.rationale_text(f'Remove import of inlined thin module {source_module!r}.')))
        if (import_collisions := sorted(moved_name_set & frozenset(dest_import_sigs) - imported_from_source)):
            raise ValueError(f"cannot inline {source_module!r} into {dest_module!r}: moved declaration(s) collide with existing import(s) {', '.join(import_collisions)}")
        referenced_by_decls = _referenced_names_in_nodes(src_cls.declarations)
        carried_edits: list[ModuleImportMutation] = []
        runtime_targets: list[str] = []
        carried_from_modules: set[str] = set()
        for scope, statements in ((ModuleImportScope.RUNTIME, src_cls.runtime_imports), (ModuleImportScope.TYPE_CHECKING, src_cls.type_checking_imports)):
            for stmt in statements:
                proj = ImportBoundNameProjection(stmt)
                for alias in stmt.names:
                    if alias.name == '*': raise ValueError(f'cannot inline {source_module!r}: line {stmt.lineno} uses a star import')
                    if (bound := proj.alias_bound_name(alias)) not in referenced_by_decls: continue
                    sig, rendered, targets = _import_binding_info(source_parsed, stmt, alias)
                    if sig[1] == dest_module:
                        if scope is ModuleImportScope.RUNTIME: raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: {source_module!r} runtime-imports {dest_module!r}')
                        if alias.asname and alias.asname != alias.name: raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: aliased self-import `{alias.name} as {alias.asname}`')
                        continue
                    if bound in dest_declared_set: raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: carried import `{bound}` collides with declaration in {dest_module!r}')
                    if (existing := dest_import_sigs.get(bound)) is not None and bound not in imported_from_source:
                        existing_sig, existing_scope = existing
                        if _resolve_canonical_import_signature(snapshot, existing_sig) != _resolve_canonical_import_signature(snapshot, sig):
                            raise ValueError(f'cannot inline {source_module!r} into {dest_module!r}: carried import `{bound}` conflicts with existing import in {dest_module!r}')
                        if scope is ModuleImportScope.TYPE_CHECKING or existing_scope is ModuleImportScope.RUNTIME: continue
                        carried_edits.append(ModuleImportMutation.remove_bound_names(file_path=dest_path, names=(bound,), scope=ModuleImportScope.TYPE_CHECKING, rationale=self.rationale_text(f'Promote `TYPE_CHECKING` import `{bound}` to runtime for inlined module {source_module!r}.')))
                    if scope is ModuleImportScope.RUNTIME: runtime_targets.extend(targets)
                    if sig[2]: carried_from_modules.add(sig[1])
                    carried_edits.append(ModuleImportMutation.from_source(file_path=dest_path, import_source=rendered, scope=scope, rationale=self.rationale_text(f'Carry import `{bound}` from inlined module {source_module!r}.')))
        if (cycle := _would_introduce_import_cycle_without_source(snapshot.module_import_graph, dest_module=dest_module, deleted_source_module=source_module, added_targets=tuple(dict.fromkeys(runtime_targets)))) is not None:
            raise ValueError(f"cannot inline {source_module!r} into {dest_module!r}: merging imports would create cycle {' -> '.join(cycle)}")
        other_edits = self._redirect_other_consumers(snapshot=snapshot, source_path=source_path, source_module=source_module, dest_path=dest_path, moved_names=moved_names)
        insertion_idx, insertion_line = _declaration_insertion_index_and_line(dest_parsed, snapshot.sources_by_file_path[dest_path], source_module=source_module, referenced_by_decls=referenced_by_decls, carried_from_modules=frozenset(carried_from_modules))
        dest_future_ann = 'annotations' in dest_cls.future_names
        for idx, stmt in enumerate(dest_parsed.module.body[:insertion_idx]):
            if not (idx == 0 and _is_docstring(stmt)) and _non_import_stmts((stmt,)) and (early := sorted(_referenced_names_in_nodes((stmt,), defer_function_bodies=True, defer_annotations=dest_future_ann) & moved_name_set)):
                raise ValueError(f"cannot inline {source_module!r} into {dest_module!r}: statement at line {stmt.lineno} evaluates {', '.join(early)} before required carried imports")
        return (*removals, *carried_edits, SourceInsertion(file_path=dest_path, insertion_line=insertion_line, inserted_lines=(*_extract_statement_block_source(snapshot.sources_by_file_path[source_path], tuple(src_cls.declarations)), '\n', '\n'), leading_boundary=SourceInsertionBoundary.PRESERVE, layer=SourceInsertionLayer.BODY, declared_member_names=moved_names, rationale=self.rationale_text(f'Inline declarations from thin module {source_module!r}.')), *other_edits)

    def _redirect_other_consumers(self, *, snapshot: CodemodSourceSnapshot, source_path: str, source_module: str, dest_path: str, moved_names: tuple[str, ...]) -> tuple[NominalSourceEdit, ...]:
        other_importers = tuple((sf, parsed) for sf, parsed in FilesReachingModule(snapshot, source_module) if sf.file_path not in (source_path, dest_path))
        if not other_importers: return ()
        moved_name_set = frozenset(moved_names)
        for sf, parsed in other_importers:
            for stmt in _check_module_object_imports(parsed, sf.file_path, source_module):
                if (unowned := tuple(a.name for a in stmt.names if a.name == '*' or a.name not in moved_name_set)):
                    raise ValueError(f'cannot inline {source_module!r}: {sf.file_path!r}:{stmt.lineno} imports {unowned!r} not declared in {source_module!r}')
        return ModuleNameRedirect(source_path, {name: dest_path for name in moved_names}).consumer_edits(snapshot, excluded_paths=frozenset({source_path, dest_path}))


@dataclass(frozen=True, kw_only=True)
class PruneUnusedImportsOperation(RepositorySourceReprovedOperation):
    candidate_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        parsed = snapshot.parsed_module_for_source_path(source_path)
        used = _referenced_names_outside_imports(parsed.module)
        allowed = frozenset(self.candidate_names) if self.candidate_names else None
        return tuple(
            ModuleImportMutation.remove_bound_names(file_path=source_path, names=to_remove, scope=scope, rationale=self.rationale_text(f"Prune unused import(s) {', '.join(to_remove)}."))
            for scope, names in _prunable_top_level_import_bindings(parsed, snapshot).items()
            if (to_remove := tuple(n for n in names if n not in used and (allowed is None or n in allowed)))
        )


@dataclass(frozen=True, kw_only=True)
class RetargetReexportsOperation(RepositorySourceReprovedOperation):
    candidate_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    prune_source: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=True)
    destination_owner: str | None = None

    @staticmethod
    def _resolve_module_or_file(snapshot: CodemodSourceSnapshot, spec: str) -> str | None:
        if (by_mod := snapshot.module_import_graph.unique_source_file_for_module_name(spec)) is not None: return by_mod.file_path
        matches = SourcePathResolutionAuthority(requested_path=spec, candidate_set=SourcePathCandidateSet.from_paths(snapshot.source_file_paths)).matching_paths()
        if len(matches) == 1: return matches[0]
        if len(matches) > 1: raise ValueError(f'destination_owner {spec!r} resolved to multiple indexed source files: {matches!r}')
        return None

    @classmethod
    def _resolve_explicit_owner_spec(cls, snapshot: CodemodSourceSnapshot, raw_spec: str) -> tuple[str, str | None]:
        if not (spec := raw_spec.strip()): raise ValueError('destination_owner cannot be empty')
        if ':' in spec:
            owner_spec, sym = spec.rsplit(':', 1)
            if not sym.isidentifier(): raise ValueError(f'destination_owner {raw_spec!r} has invalid symbol name {sym!r}')
            if (resolved := cls._resolve_module_or_file(snapshot, owner_spec.strip())) is None: raise ValueError(f'destination_owner {raw_spec!r} did not resolve to a unique scanned module or file')
            return (resolved, sym)
        if (direct := cls._resolve_module_or_file(snapshot, spec)) is not None: return (direct, None)
        if '.' in spec:
            mod_part, sym_part = spec.rsplit('.', 1)
            if sym_part.isidentifier() and (resolved := cls._resolve_module_or_file(snapshot, mod_part)) is not None: return (resolved, sym_part)
        raise ValueError(f'destination_owner {raw_spec!r} did not resolve to a unique scanned module or file')

    def _resolve_reexport_owners(self, snapshot: CodemodSourceSnapshot, source_path: str) -> tuple[dict[str, str], dict[str, str], dict[str, ModuleImportScope]]:
        imports_by_bound, declared_names = _module_binding_surface(snapshot, source_path)
        explicit_names = tuple(dict.fromkeys(self.candidate_names))
        owners: dict[str, str] = {}
        destination_names: dict[str, str] = {}
        scopes: dict[str, ModuleImportScope] = {}
        graph = snapshot.module_import_graph
        if self.destination_owner is not None:
            dest_path, dest_symbol = self._resolve_explicit_owner_spec(snapshot, self.destination_owner)
            if explicit_names:
                if dest_symbol is not None and len(explicit_names) != 1:
                    raise ValueError(f'destination_owner {self.destination_owner!r} specifies symbol {dest_symbol!r}, which cannot map multiple candidate_names {explicit_names!r}')
                target_names = explicit_names
            elif dest_symbol is not None: target_names = (dest_symbol,)
            else: raise ValueError(f'destination_owner {self.destination_owner!r} requires explicit candidate_names or a symbol suffix (`module:Symbol` or `module.Symbol`)')
            for name in target_names:
                if name in declared_names: raise ValueError(f'cannot retarget {name!r} from {source_path!r}: declared locally, not a re-export')
                if dest_path == source_path: raise ValueError(f'cannot retarget {name!r} from {source_path!r} to itself')
                target_sym = dest_symbol or name
                dest_imports, dest_declared = _module_binding_surface(snapshot, dest_path)
                if target_sym in dest_declared: owner_path, owner_sym = dest_path, target_sym
                elif (b := dest_imports.get(target_sym)) is not None and (canon := _resolve_canonical_import_signature(snapshot, b[0]))[2] and (of := graph.unique_source_file_for_module_name(canon[1])) is not None and of.file_path != source_path:
                    owner_path, owner_sym = of.file_path, canon[2]
                else: raise ValueError(f'cannot retarget {name!r} to {dest_path!r}: {target_sym!r} is not declared there')
                owners[name] = owner_path
                if owner_sym != name: destination_names[name] = owner_sym
                if (binding := imports_by_bound.get(name)) is not None: scopes[name] = binding[1]
            return (owners, destination_names, scopes)
        for name in explicit_names or tuple(imports_by_bound):
            if name in declared_names:
                if explicit_names: raise ValueError(f'cannot retarget {name!r} from {source_path!r}: declared locally, not a re-export')
                continue
            if (binding := imports_by_bound.get(name)) is None:
                if explicit_names: raise ValueError(f'cannot retarget {name!r} from {source_path!r}: not a top-level import (pass --to <module-or-file> to retarget an already-broken import)')
                continue
            sig, scope = binding
            _kind, owner_mod, owner_sym = _resolve_canonical_import_signature(snapshot, sig)
            if not owner_sym:
                if explicit_names: raise ValueError(f'cannot retarget {name!r} from {source_path!r}: imports module object, not a symbol')
                continue
            if (of := graph.unique_source_file_for_module_name(owner_mod)) is None or of.file_path == source_path:
                if explicit_names: raise ValueError(f'cannot retarget {name!r} from {source_path!r}: owner module {owner_mod!r} is outside scanned repositories')
                continue
            owners[name] = of.file_path
            if owner_sym != name: destination_names[name] = owner_sym
            scopes[name] = scope
        return (owners, destination_names, scopes)

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        owners, destination_names, scopes = self._resolve_reexport_owners(snapshot, source_path)
        if not owners: return ()
        edits: list[NominalSourceEdit] = list(ModuleNameRedirect(source_path, owners, destination_names=destination_names).consumer_edits(snapshot, excluded_paths=frozenset({source_path})))
        if self.prune_source and scopes and not (is_package_entry_path(source_path) and not self.candidate_names):
            parsed = snapshot.parsed_module_for_source_path(source_path)
            source_lines = tuple(parsed.source.splitlines())
            suppressed = {ImportBoundNameProjection(stmt).alias_bound_name(a) for sc in ModuleImportScope for stmt in sc.import_statements(parsed.module) if _has_suppression_comment(source_lines, stmt) for a in stmt.names}
            preserved = _referenced_names_outside_imports(parsed.module) | _explicit_all_names(parsed.module) | suppressed
            by_scope: dict[ModuleImportScope, list[str]] = {}
            for name, scope in scopes.items():
                if name not in preserved: by_scope.setdefault(scope, []).append(name)
            edits.extend(ModuleImportMutation.remove_bound_names(file_path=source_path, names=tuple(names), scope=scope, rationale=self.rationale_text(f"Prune retargeted unused re-export(s) {', '.join(names)}.")) for scope, names in by_scope.items())
        return tuple(edits)
