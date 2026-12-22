"""Source-derived declarations participating in module-move plans."""
from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children, CallKeywords, ExpressionReference
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import takewhile
from typing import ClassVar, Self, cast, Any
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.assignment_projection import AssignmentStatementNameProjection, SingleAssignmentAndValueNameProjection
from nominal_refactor_advisor.ast_field_decoders import exception_types, optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact, REGISTERED_TYPE_LINEAGE, SharedRegistryRootBase, is_docstring_statement
from nominal_refactor_advisor.codemod_declaration_source import NamedDeclarationSourceAuthority
from nominal_refactor_advisor.codemod_import_bindings import DirectModuleImportBindingIdentity as DirectModuleImportBindingIdentity, FromModuleImportBindingIdentity as FromModuleImportBindingIdentity, ModuleImportBinding as ModuleImportBinding, ModuleImportBindingIdentity as ModuleImportBindingIdentity
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph as SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope as ModuleImportScope, TypeCheckingGuardProjection as TypeCheckingGuardProjection
from nominal_refactor_advisor.codemod_imports import ModuleImportInsertionPoint as ModuleImportInsertionPoint, RequestedImportStatement as RequestedImportStatement
from nominal_refactor_advisor.codemod_source_edits import ExtendedNodeSpan, Include, SourceLineSpan, SourceNodeSpan, SourceSpanDeletion, SourceTextGeometry, SourceTextSpan
from nominal_refactor_advisor.codemod_spacing import SourceInsertionBoundary
from nominal_refactor_advisor.declaration_dependencies import DeclarationDependencyProjection, ModuleLexicalDependencyProjection, MovableDeclaration
from nominal_refactor_advisor.lexical_bindings import ImportAlias as ImportAlias, ImportBoundNameProjection, LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.public_exports import ModulePublicExportSourceAuthority, module_public_export_contract
from nominal_refactor_advisor.semantic_match import single_item, as_ast
from nominal_refactor_advisor.source_index import SourceFileDigest
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
_PYTHON_RUNTIME_GLOBAL_NAMES = frozenset(('__builtins__', '__doc__', '__file__', '__name__', '__package__', '__annotations__'))
_AVAILABLE_WITHOUT_IMPORT = frozenset(dir(builtins)) | _PYTHON_RUNTIME_GLOBAL_NAMES

@dataclass(frozen=True)
class _ModuleImportDependencyResolution:
    candidates: tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...] = ()
    unresolved_star_module_names: tuple[str | None, ...] = ()
    @classmethod
    def from_candidates(cls, candidates: Iterable[tuple[ModuleImportBinding, ModuleImportBindingIdentity]]=()) -> _ModuleImportDependencyResolution: return cls(tuple(candidates))
    @classmethod
    def unresolved_star(cls, module_name: str | None) -> _ModuleImportDependencyResolution: return cls(unresolved_star_module_names=(module_name,))
    @classmethod
    def combine(cls, resolutions: Iterable[_ModuleImportDependencyResolution]) -> _ModuleImportDependencyResolution:
        resolution_tuple = tuple(resolutions)
        return cls(candidates=tuple((candidate for resolution in resolution_tuple for candidate in resolution.candidates)), unresolved_star_module_names=tuple((module_name for resolution in resolution_tuple for module_name in resolution.unresolved_star_module_names)))
    @cached_property
    def unique_candidates(self) -> tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...]:
        bare_package_roots_by_scope: dict[ModuleImportScope, set[str]] = defaultdict(set)
        for binding, identity in self.candidates:
            if identity.binds_root_package(binding.name): bare_package_roots_by_scope[binding.request.scope].add(binding.name)
        ordered_keys: list[tuple[ModuleImportBindingIdentity, ModuleImportScope]] = []
        seen_keys: set[tuple[ModuleImportBindingIdentity, ModuleImportScope]] = set()
        explicit_by_key: dict[tuple[ModuleImportBindingIdentity, ModuleImportScope], tuple[ModuleImportBinding, ModuleImportBindingIdentity]] = {}
        fallback_by_key: dict[tuple[ModuleImportBindingIdentity, ModuleImportScope], tuple[ModuleImportBinding, ModuleImportBindingIdentity]] = {}
        for binding, identity in self.candidates:
            if binding.name in bare_package_roots_by_scope.get(binding.request.scope, ()) and identity.is_subpackage_of(binding.name): continue
            if (key := (identity, binding.request.scope)) not in seen_keys:
                seen_keys.add(key)
                ordered_keys.append(key)
            binding.register_candidate(key=key, identity=identity, explicit_by_key=explicit_by_key, fallback_by_key=fallback_by_key)
        return tuple((explicit_by_key[key] if key in explicit_by_key else fallback_by_key[key] for key in ordered_keys))
    @property
    def is_dotted_package_family(self) -> bool: return not self.unresolved_star_module_names and len(self.unique_candidates) > 1 and all((identity.is_dotted_package_binding(binding.name) for binding, identity in self.unique_candidates))
    @property
    def is_ambiguous(self) -> bool: return bool(self.unresolved_star_module_names) or len(self.unique_candidates) > 1
    @property
    def binding_and_identity(self) -> tuple[ModuleImportBinding, ModuleImportBindingIdentity] | None: return None if self.is_ambiguous else single_item(self.unique_candidates)

@dataclass(frozen=True)
class _ModuleExportBindingAuthority:
    source_file: SourceFileDigest
    module: ast.Module
    @cached_property
    def parsed_module(self) -> ParsedModule: return ParsedModule(path=self.source_file.module_path_identity.path, module_name=self.source_file.module_name, module=self.module, source='')
    @cached_property
    def symbol_table(self) -> ModuleSymbolTable: return ModuleSymbolTable(file_path=self.source_file.file_path, source='', module=self.module)
    def dependency_resolution(self, name: str, binding: _StarProjectedModuleImportBinding, import_graph: SourceModuleImportGraph) -> _ModuleImportDependencyResolution:
        if (exposure := module_public_export_contract(self.parsed_module).exposure_for(name)).introduces_uncertainty: return _ModuleImportDependencyResolution.unresolved_star(self.source_file.module_name)
        if not exposure.proves_public_exposure: return _ModuleImportDependencyResolution()
        if len((imported_identities := tuple(dict.fromkeys((identity for _binding, identity in self.symbol_table.resolved_import_bindings(name, import_graph=import_graph, permits_guarded_import=False)))))) == 1:
            return _ModuleImportDependencyResolution.from_candidates(((binding, imported_identities[0]),))
        if imported_identities: return _ModuleImportDependencyResolution.unresolved_star(self.source_file.module_name)
        local_bindings = tuple((statement for statement in self.symbol_table.binding_statements(name) if not isinstance(statement, ast.Import | ast.ImportFrom)))
        return _ModuleImportDependencyResolution.from_candidates(((binding, FromModuleImportBindingIdentity(module_name=self.source_file.module_name, member_name=name)),)) if len(local_bindings) == 1 else _ModuleImportDependencyResolution.unresolved_star(self.source_file.module_name) if local_bindings or self.symbol_table.star_import_projections else _ModuleImportDependencyResolution()
_StarProjectedModuleImportBinding = declare_record('_StarProjectedModuleImportBinding', _bases=(ModuleImportBinding,), namespace={'register_candidate': lambda self, *, key, identity, explicit_by_key, fallback_by_key: (fallback_by_key.setdefault(key, (self, identity)), None)[1], 'requires_source_removal': lambda self, kept_names: False, 'can_prune_unused_binding': lambda self, import_graph, *, file_path, bound_name, binding_count: False})

@dataclass(frozen=True)
class _ModuleStarImportProjection:
    statement: ast.ImportFrom
    scope: ModuleImportScope
    @classmethod
    def from_module(cls, module: ast.Module) -> tuple[_ModuleStarImportProjection, ...]: return tuple((cls(statement, scope) for scope in ModuleImportScope for statement in scope.import_statements(module) if isinstance(statement, ast.ImportFrom) if any((alias.name == '*' for alias in statement.names))))
    def dependency_resolution(self, name: str, *, source_file_path: str, import_graph: SourceModuleImportGraph) -> _ModuleImportDependencyResolution:
        source_file = import_graph.source_file_for_path(source_file_path)
        module_name = None if source_file is None else source_file.module_path_identity.resolve_import_from_module(imported_module=self.statement.module, level=self.statement.level)
        imported_file = None if module_name is None else import_graph.unique_source_file_for_module_name(module_name)
        imported_node = None if imported_file is None else import_graph.module_nodes_by_file_path.get(imported_file.file_path)
        binding = _StarProjectedModuleImportBinding(name=name, request=RequestedImportStatement(ast.ImportFrom(module=self.statement.module, names=[ast.alias(name=name)], level=self.statement.level), scope=self.scope))
        return _ModuleImportDependencyResolution.unresolved_star(module_name) if imported_file is None or imported_node is None else _ModuleExportBindingAuthority(source_file=imported_file, module=imported_node).dependency_resolution(name, binding, import_graph)

@dataclass(frozen=True)
class ModuleSymbolTable:
    file_path: str
    source: str
    module: ast.Module
    @classmethod
    def from_source(cls, file_path: str, source: str) -> Self: return cls(file_path, source, ast.parse(source, filename=file_path))
    @classmethod
    def from_parsed_module(cls, parsed: ParsedModule) -> Self: return cls(file_path=parsed.file_path, source=parsed.source, module=parsed.module)
    @classmethod
    def indexed(cls, sources: Any, file_path: str) -> Self: return cls(file_path=file_path, source=sources.sources_by_file_path[file_path], module=sources.module_nodes_by_file_path[file_path])
    @cached_property
    def top_level_names(self) -> frozenset[str]:
        top_level_functions = _top_level_function_names(self.module)
        return frozenset((name for statement in self.module.body if not _is_owned_singledispatch_handler(statement, top_level_functions) for name in self.bound_names_for_statement(statement)))
    @cached_property
    def declared_names(self) -> frozenset[str]: return self.declared_names_of(self.module)
    @classmethod
    def ordered_declared_names_of(cls, module: ast.Module) -> tuple[str, ...]:
        top_level_functions = _top_level_function_names(module)
        names: dict[str, None] = {}
        for statement in module.body:
            if not (isinstance(statement, (ast.Import, ast.ImportFrom)) or _is_owned_singledispatch_handler(statement, top_level_functions)):
                for name in cls.bound_names_for_statement(statement): names.setdefault(name)
        return tuple(names)
    @classmethod
    def declared_names_of(cls, module: ast.Module) -> frozenset[str]: return frozenset(cls.ordered_declared_names_of(module))
    @cached_property
    def binding_statements_by_name(self) -> Mapping[str, tuple[ast.stmt, ...]]:
        grouped: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            for name in dict.fromkeys(self.bound_names_for_statement(statement)): grouped.setdefault(name, []).append(statement)
        return {name: tuple(statements) for name, statements in grouped.items()}
    def binding_statements(self, name: str) -> tuple[ast.stmt, ...]: return self.binding_statements_by_name.get(name, ())
    def eager_reads_before(self, names: frozenset[str], line: int) -> tuple[str, ...]:
        guards = TypeCheckingGuardProjection.from_module(self.module).guards
        found: list[str] = []
        for statement in self.module.body:
            if statement.lineno >= line or statement in guards: continue
            pending: list[ast.AST] = [statement]
            while pending:
                if isinstance((node := pending.pop()), ast.Name) and isinstance(node.ctx, ast.Load) and (node.id in names):
                    found.append(f'{node.id} at line {node.lineno}')
                    break
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    pending.extend((*node.decorator_list, *node.args.defaults, *(default for default in node.args.kw_defaults if default is not None)))
                    continue
                if isinstance(node, ast.Lambda):
                    pending.extend(node.args.defaults)
                    continue
                pending.extend(ast.iter_child_nodes(node))
        return tuple(found)
    def insertion_line_after_bindings(self, names: Iterable[str], import_scopes: Iterable[ModuleImportScope]=()) -> int:
        import_boundary = ModuleImportInsertionPoint(self.source, self.file_path, self.module).line_number
        binding_end_lines = tuple((statement.end_lineno or statement.lineno for name in names for statement in self.binding_statements(name)))
        guarded_import_end_lines = tuple((guard.end_lineno or guard.lineno for scope in import_scopes if scope.is_guarded for guard in TypeCheckingGuardProjection.from_module(self.module).guards))
        candidate = max((import_boundary, *(line_number + 1 for line_number in binding_end_lines), *(line_number + 1 for line_number in guarded_import_end_lines)))
        return script_guard_line if (script_guard_line := self.first_script_guard_start_line()) is not None and candidate > script_guard_line else candidate
    def first_script_guard_start_line(self) -> int | None:
        geometry = SourceTextGeometry(self.source)
        return next((geometry.node_start_line(SourceNodeSpan(statement, Include)) for statement in self.module.body if is_script_guard(statement)), None)
    @staticmethod
    def bound_names_for_statement(statement: ast.stmt) -> tuple[str, ...]:
        return (statement.name,) if isinstance(statement, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) else (statement.name.id,) if isinstance(statement, ast.TypeAlias) else (() if (matched := _conditional_declaration_probe(statement)) is None else matched[1]) if isinstance(statement, ast.If) else AssignmentStatementNameProjection(statement).names
    @cached_property
    def import_bindings(self) -> tuple[ModuleImportBinding, ...]:
        return tuple((ModuleImportBinding(name=name, request=RequestedImportStatement(statement, scope=scope).with_aliases((ImportAlias.from_alias(alias),))) for scope in ModuleImportScope for statement in scope.import_statements(self.module) for alias in statement.names for name in (ImportBoundNameProjection(statement).alias_bound_name(alias),) if name))
    @cached_property
    def import_bindings_by_name(self) -> dict[str, tuple[ModuleImportBinding, ...]]:
        bindings: dict[str, list[ModuleImportBinding]] = defaultdict(list)
        for binding in self.import_bindings: bindings[binding.name].append(binding)
        return {name: tuple(items) for name, items in bindings.items()}
    @cached_property
    def import_sources_by_name(self) -> dict[str, str]: return {binding.name: binding.request.one_name_source for binding in reversed(self.import_bindings) if not binding.request.scope.is_guarded}
    def import_binding_for_dependency(self, name: str, *, import_graph: SourceModuleImportGraph, permits_guarded_import: bool) -> tuple[ModuleImportBinding, ModuleImportBindingIdentity] | None: return self.import_dependency_resolution(name, import_graph=import_graph, permits_guarded_import=permits_guarded_import).binding_and_identity
    def import_dependency_is_ambiguous(self, name: str, *, import_graph: SourceModuleImportGraph, permits_guarded_import: bool) -> bool: return self.import_dependency_resolution(name, import_graph=import_graph, permits_guarded_import=permits_guarded_import).is_ambiguous
    def import_dependency_resolution(self, name: str, *, import_graph: SourceModuleImportGraph, permits_guarded_import: bool=True) -> _ModuleImportDependencyResolution:
        return _ModuleImportDependencyResolution.combine((_ModuleImportDependencyResolution.from_candidates(self.resolved_import_bindings(name, import_graph=import_graph, permits_guarded_import=permits_guarded_import)), *(star_import.dependency_resolution(name, source_file_path=self.file_path, import_graph=import_graph) for star_import in self.star_import_projections if permits_guarded_import or not star_import.scope.is_guarded)))
    @cached_property
    def star_import_projections(self) -> tuple[_ModuleStarImportProjection, ...]: return _ModuleStarImportProjection.from_module(self.module)
    def resolved_import_bindings(self, name: str, *, import_graph: SourceModuleImportGraph, permits_guarded_import: bool=True) -> tuple[tuple[ModuleImportBinding, ModuleImportBindingIdentity], ...]:
        return tuple(((binding, identity) for binding in self.import_bindings_by_name.get(name, ()) if permits_guarded_import or not binding.request.scope.is_guarded if (identity := binding.identity(import_graph, self.file_path)) is not None))
    def satisfies_import_binding(self, name: str, identity: ModuleImportBindingIdentity, required_scope: ModuleImportScope, *, import_graph: SourceModuleImportGraph) -> bool:
        resolution = self.import_dependency_resolution(name, import_graph=import_graph)
        return name in self.top_level_names and identity.is_destination_declaration(import_graph, destination_path=self.file_path, bound_name=name) or ((not resolution.is_ambiguous or resolution.is_dotted_package_family) and any((available_identity.means_same_object(identity) and required_scope.is_satisfied_by(binding.request.scope) for binding, available_identity in resolution.unique_candidates)))
    def conflicts_with_import_binding(self, name: str, identity: ModuleImportBindingIdentity, *, import_graph: SourceModuleImportGraph) -> bool:
        if name in self.top_level_names: return not identity.is_destination_declaration(import_graph, destination_path=self.file_path, bound_name=name)
        if (resolution := self.import_dependency_resolution(name, import_graph=import_graph)).is_ambiguous and (not resolution.is_dotted_package_family): return True
        is_dotted_package_target = identity.is_dotted_package_binding(name)
        return any((not available_identity.means_same_object(identity) and (not (is_dotted_package_target and available_identity.is_dotted_package_binding(name))) for _, available_identity in resolution.unique_candidates))
    @cached_property
    def available_names(self) -> frozenset[str]: return frozenset((*self.top_level_names, *self.import_sources_by_name, *_AVAILABLE_WITHOUT_IMPORT))
    @cached_property
    def optional_import_blocks(self) -> tuple[ModuleOptionalImportBlock, ...]: return tuple((block for statement in self.module.body if (block := ModuleOptionalImportBlock.from_statement(self.source, statement)) is not None))
    @cached_property
    def optional_import_blocks_by_name(self) -> dict[str, tuple[ModuleOptionalImportBlock, ...]]:
        blocks_by_name: dict[str, list[ModuleOptionalImportBlock]] = defaultdict(list)
        for block in self.optional_import_blocks:
            for name in block.bound_names: blocks_by_name[name].append(block)
        return {name: tuple(items) for name, items in blocks_by_name.items()}
    def optional_import_block_for_name(self, name: str) -> ModuleOptionalImportBlock | None: return None if name in self.top_level_names or name in self.import_bindings_by_name else blocks[0] if len((blocks := self.optional_import_blocks_by_name.get(name, ()))) == 1 else None
    def has_equivalent_optional_import_block(self, candidate: ModuleOptionalImportBlock) -> bool:
        target_dump = candidate.normalized_ast_dump
        return any((existing.normalized_ast_dump == target_dump for existing in self.optional_import_blocks))
    @cached_property
    def explicit_names(self) -> frozenset[str]: return self.top_level_names | frozenset(self.import_bindings_by_name) | frozenset(self.optional_import_blocks_by_name)
    @cached_property
    def unshadowed_builtin_names(self) -> frozenset[str]: return frozenset(dir(builtins)) - self.explicit_names
    @cached_property
    def implicit_module_names(self) -> frozenset[str]: return _PYTHON_RUNTIME_GLOBAL_NAMES - self.explicit_names
    @cached_property
    def explicit_reexport_bound_names(self) -> frozenset[str]: return frozenset((alias.name for statement in self.module.body if isinstance(statement, (ast.Import, ast.ImportFrom)) for alias in statement.names if ImportAlias.from_alias(alias).declares_reexport))
    def referenced_names_excluding_statements(self, excluded_indices: frozenset[int], candidate_names: Iterable[str]) -> frozenset[str]:
        if not (candidates := frozenset(candidate_names)): return frozenset()
        retained_statements = [statement for stmt_idx, statement in enumerate(self.module.body) if stmt_idx not in excluded_indices]
        lexical_names = ModuleLexicalDependencyProjection.from_module(self.module).referenced_names_excluding_statements(excluded_indices, candidates)
        public_export = ModulePublicExportSourceAuthority.from_module(ast.Module(body=retained_statements, type_ignores=[]))
        return lexical_names | frozenset((name for name in candidates if public_export is not None and public_export.name_references(name)))
    def referenced_names_excluding(self, excluded_symbol_names: Iterable[str], candidate_names: Iterable[str], *, extra_excluded_statement_ids: frozenset[int]=frozenset()) -> frozenset[str]:
        excluded_names = frozenset(excluded_symbol_names)
        if not (candidates := frozenset(candidate_names)): return frozenset()
        excluded_indices: list[int] = []
        top_level_functions = _top_level_function_names(self.module)
        all_declared = _top_level_declared_symbol_names(self.module)
        declared_before: set[str] = set()
        for stmt_idx, statement in enumerate(self.module.body):
            register_owner = _singledispatch_register_owner(statement)
            companion_owner = _post_def_companion_owner(statement, frozenset(declared_before), all_declared)
            if id(statement) in extra_excluded_statement_ids or (register_owner is not None and register_owner in top_level_functions and (register_owner in excluded_names)) or (companion_owner is not None and companion_owner in excluded_names) or excluded_names.intersection(self.bound_names_for_statement(statement)):
                excluded_indices.append(stmt_idx)
            declared_before.update(self.bound_names_for_statement(statement))
        return self.referenced_names_excluding_statements(frozenset(excluded_indices), candidates)

@dataclass(frozen=True)
class SourceTopLevelDeclaration(SharedRegistryRootBase, ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[SourceTopLevelDeclaration]]] = {}
    _registry_root = True
    source_path: str
    node: MovableDeclaration
    @classmethod
    def from_statement(cls, source_path: str, statement: ast.stmt) -> SourceTopLevelDeclaration | None:
        return single_item(tuple((declaration for declaration_type in REGISTERED_TYPE_LINEAGE.direct_registered_types(cls, registry_base=SourceTopLevelDeclaration) for declaration in (declaration_type.from_supported_statement(source_path, statement),) if declaration is not None)))
    @classmethod
    @abstractmethod
    def from_supported_statement(cls, source_path: str, statement: ast.stmt) -> SourceTopLevelDeclaration | None: raise NotImplementedError
    @property
    @abstractmethod
    def name(self) -> str: raise NotImplementedError
    @property
    def bound_names(self) -> tuple[str, ...]: return (self.name,)
    @abstractmethod
    def name_span(self, source: str) -> SourceTextSpan: raise NotImplementedError
    @property
    def assigned_binding_names(self) -> frozenset[str]: return frozenset()
    @property
    def destination_boundary(self) -> SourceInsertionBoundary: return SourceInsertionBoundary.ONE_BLANK_LINE
    @cached_property
    def source_span(self) -> SourceNodeSpan: return SourceNodeSpan(self.node, decorator_policy=Include)
    @cached_property
    def source_spans(self) -> tuple[SourceNodeSpan, ...]: return (self.source_span,)
    def documented_by(self, following: ast.stmt) -> SourceTopLevelDeclaration: return self
    @property
    def statements(self) -> tuple[ast.stmt, ...]: return (self.node,)
BlockBoundarySourceTopLevelDeclarationABC = declare_record('BlockBoundarySourceTopLevelDeclarationABC', _bases=(SourceTopLevelDeclaration,), namespace={'destination_boundary': property(lambda self: SourceInsertionBoundary.TWO_BLANK_LINES)})
NamedSourceTopLevelDeclaration = declare_record('NamedSourceTopLevelDeclaration', [('node', 'ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef')], _bases=(BlockBoundarySourceTopLevelDeclarationABC,), namespace={'from_supported_statement': classmethod(lambda cls, source_path, statement: None if not isinstance(statement, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) else cls(source_path=source_path, node=statement)), 'name': AliasProperty[str]('node.name'), 'name_span': lambda self, source: NamedDeclarationSourceAuthority(self.node, source).name_span})
AssignedBindingSourceTopLevelDeclarationABC = declare_record('AssignedBindingSourceTopLevelDeclarationABC', _bases=(SourceTopLevelDeclaration,), namespace={'assigned_binding_names': property(lambda self: frozenset(self.bound_names))})
DocumentableAssignmentDeclarationABC = declare_record('DocumentableAssignmentDeclarationABC', _bases=(AssignedBindingSourceTopLevelDeclarationABC,), namespace={'documented_by': lambda self, following: self if not is_docstring_statement(following) else DocumentedAssignedSourceTopLevelDeclaration(source_path=self.source_path, node=self.node, declaration=self, docstring=cast(ast.Expr, following))})

@dataclass(frozen=True)
class AssignedSourceTopLevelDeclaration(DocumentableAssignmentDeclarationABC):
    node: ast.Assign | ast.AnnAssign
    @classmethod
    def from_supported_statement(cls, source_path: str, statement: ast.stmt) -> SourceTopLevelDeclaration | None: return None if SingleAssignmentAndValueNameProjection(statement).pair is None else cls(source_path=source_path, node=cast(ast.Assign | ast.AnnAssign, statement))
    @property
    def name(self) -> str: return SingleAssignmentAndValueNameProjection(self.node).required_name
    def name_span(self, source: str) -> SourceTextSpan:
        if not isinstance((target := (self.node.targets[0] if isinstance(self.node, ast.Assign) else self.node.target)), ast.Name): raise ValueError('Assigned declaration does not have one direct name')
        return SourceTextSpan.from_offsets(SourceTextGeometry(source).required_node_offsets(target))

def _unpacked_target_names(target: ast.expr) -> tuple[str, ...] | None:
    if not isinstance(target, ast.Tuple | ast.List) or not target.elts: return None
    names: list[str] = []
    stack: list[ast.expr] = list(reversed(target.elts))
    while stack:
        if isinstance((current := stack.pop()), ast.Name): names.append(current.id)
        elif isinstance(current, ast.Tuple | ast.List) and current.elts: stack.extend(reversed(current.elts))
        else: return None
    return None if len(set(names)) != len(names) else tuple(names)

@dataclass(frozen=True)
class MultiNameSourceTopLevelDeclarationABC(AssignedBindingSourceTopLevelDeclarationABC):
    declared_names: tuple[str, ...]
    @property
    def name(self) -> str: return self.declared_names[0]
    bound_names = AliasProperty[tuple[str, ...]]('declared_names')
    def name_span(self, source: str) -> SourceTextSpan: raise ValueError(f'{type(self).__name__} {self.declared_names!r} does not have a single rename target span')

UnpackedAssignedSourceTopLevelDeclaration = declare_record('UnpackedAssignedSourceTopLevelDeclaration', [('node', 'ast.Assign')], _bases=(DocumentableAssignmentDeclarationABC, MultiNameSourceTopLevelDeclarationABC), namespace={'from_supported_statement': classmethod(lambda cls, source_path, statement: None if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 else None if (names := _unpacked_target_names(statement.targets[0])) is None else cls(source_path=source_path, node=statement, declared_names=names))})

def _conditional_branch_statement_probe(node: ast.AST):
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Assign() | ast.AnnAssign() | ast.TypeAlias() | ast.Pass(): return True
        case ast.If(): return _all_conditional_branch_declarations((*node.body, *node.orelse))
        case _: return False

def _all_conditional_branch_declarations(statements: Iterable[ast.stmt]) -> bool: return all((not not _conditional_branch_statement_probe(stmt) for stmt in statements))

def _conditional_declaration_probe(node: ast.AST) -> tuple[ast.If, tuple[str, ...]] | None:
    if (node := as_ast(node, ast.If)) is None: return None
    _result: tuple[ast.If, tuple[str, ...]] | None = None
    return _result if (ExpressionReference.decoded(node.test).terminal_name == 'TYPE_CHECKING' or is_script_guard(node)) or not _all_conditional_branch_declarations((*node.body, *node.orelse)) else _result if not (bound := tuple(dict.fromkeys(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((node,))))) or '__all__' in bound else (node, bound)

@dataclass(frozen=True)
class ConditionalSourceTopLevelDeclaration(BlockBoundarySourceTopLevelDeclarationABC, MultiNameSourceTopLevelDeclarationABC):
    node: ast.If
    @classmethod
    def from_supported_statement(cls, source_path: str, statement: ast.stmt) -> SourceTopLevelDeclaration | None:
        if (matched := _conditional_declaration_probe(statement)) is None: return None
        if_node, bound_names = matched
        return cls(source_path=source_path, node=if_node, declared_names=bound_names)
TypeAliasSourceTopLevelDeclaration = declare_record('TypeAliasSourceTopLevelDeclaration', [('node', 'ast.TypeAlias')], _bases=(AssignedBindingSourceTopLevelDeclarationABC,), namespace={'from_supported_statement': classmethod(lambda cls, source_path, statement: None if not isinstance(statement, ast.TypeAlias) else cls(source_path=source_path, node=statement)), 'name': AliasProperty[str]('node.name.id'), 'name_span': lambda self, source: SourceTextSpan.from_offsets(SourceTextGeometry(source).required_node_offsets(self.node.name))})
AnnotatedSourceTopLevelDeclaration = declare_record('AnnotatedSourceTopLevelDeclaration', [('node', 'ast.AnnAssign')], _bases=(AssignedBindingSourceTopLevelDeclarationABC,), namespace={'from_supported_statement': classmethod(lambda cls, source_path, statement: None if not (isinstance(statement, ast.AnnAssign) and (not optional_values(statement)) and isinstance(statement.target, ast.Name)) else cls(source_path=source_path, node=statement)), 'name': property(lambda self: cast(ast.Name, self.node.target).id), 'name_span': lambda self, source: SourceTextSpan.from_offsets(SourceTextGeometry(source).required_node_offsets(self.node.target))})
WrappedSourceTopLevelDeclaration = declare_record('WrappedSourceTopLevelDeclaration', [('declaration', 'SourceTopLevelDeclaration')], _bases=(SourceTopLevelDeclaration,), namespace={'from_supported_statement': classmethod(lambda cls, source_path, statement: None), 'name': AliasProperty[str]('declaration.name'), 'bound_names': AliasProperty[tuple[str, ...]]('declaration.bound_names'), 'name_span': lambda self, source: self.declaration.name_span(source), 'assigned_binding_names': AliasProperty[frozenset[str]]('declaration.assigned_binding_names'), 'destination_boundary': AliasProperty[SourceInsertionBoundary]('declaration.destination_boundary')})
DocumentedAssignedSourceTopLevelDeclaration = declare_record('DocumentedAssignedSourceTopLevelDeclaration', [('docstring', 'ast.Expr')], _bases=(WrappedSourceTopLevelDeclaration,), namespace={'source_span': cached_property(lambda self: ExtendedNodeSpan(self.node, decorator_policy=Include, through=self.docstring)), 'statements': property(lambda self: (*self.declaration.statements, self.docstring))})
CompanionStatementsSourceTopLevelDeclaration = declare_record('CompanionStatementsSourceTopLevelDeclaration', [('companions', 'tuple[ast.stmt, ...]'), ('statement_runs', 'tuple[tuple[ast.stmt, ...], ...]')], _bases=(WrappedSourceTopLevelDeclaration,), namespace={'source_span': cached_property(lambda self: ExtendedNodeSpan(self.node, decorator_policy=Include, through=self.companions[-1])), 'source_spans': cached_property(lambda self: tuple((SourceNodeSpan(run[0], decorator_policy=Include) if len(run) == 1 else ExtendedNodeSpan(run[0], decorator_policy=Include, through=run[-1]) for run in self.statement_runs))), 'statements': property(lambda self: (*self.declaration.statements, *self.companions))})
SingledispatchSourceTopLevelDeclaration = declare_record('SingledispatchSourceTopLevelDeclaration', _bases=(CompanionStatementsSourceTopLevelDeclaration,), namespace={'handlers': AliasProperty[tuple[ast.stmt, ...]]('companions')})
CarryingSourceTopLevelDeclaration = declare_record('CarryingSourceTopLevelDeclaration', [('carried', 'tuple[ast.stmt, ...]')], _bases=(WrappedSourceTopLevelDeclaration,), namespace={'source_span': cached_property(lambda self: ExtendedNodeSpan(self.node, decorator_policy=Include, through=self.carried[-1])), 'source_spans': cached_property(lambda self: (*(base_spans := self.declaration.source_spans)[:-1], ExtendedNodeSpan(base_spans[-1].node, decorator_policy=Include, through=self.carried[-1]))), 'statements': property(lambda self: (*self.declaration.statements, *self.carried))})

def _top_level_function_names(module: ast.Module) -> frozenset[str]: return frozenset((statement.name for statement in module.body if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name != '_'))

def _top_level_declared_symbol_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = {_item for statement in module.body if not isinstance(statement, (ast.Import, ast.ImportFrom)) for _item in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,))}
    names.discard('_')
    return frozenset(names)

def _root_callee_identifier(expr: ast.expr) -> str | None:
    current: ast.expr = expr
    while isinstance(current, ast.Call):
        current = current.func
    while isinstance(current, ast.Attribute):
        current = current.value
    return current.id if isinstance(current, ast.Name) else None

def _post_def_companion_owner(statement: ast.stmt, declared_before: frozenset[str], all_declared: frozenset[str]) -> str | None:
    match statement:
        case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=owner))]) if owner in declared_before: return owner
        case ast.Expr(value=ast.Call() as call):
            if (root_callee := _root_callee_identifier(call.func)) is None or root_callee in all_declared: return None
            local_refs = frozenset((node.id for node in ast.walk(call) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and (node.id in all_declared)))
            return None if not local_refs or not local_refs <= declared_before else call.args[0].id if isinstance(call.func, ast.Call) and len(call.args) == 1 and (not call.keywords) and isinstance(call.args[0], ast.Name) and (call.args[0].id in declared_before) else next(iter(local_refs)) if len(local_refs) == 1 else call.args[0].id if call.args and isinstance(call.args[0], ast.Name) and (call.args[0].id in declared_before) else None
        case _: return None

def _register_decorator_owner(decorator: ast.expr) -> str | None:
    match decorator:
        case ast.Attribute(value=ast.Name(id=owner), attr='register') | ast.Call(func=ast.Attribute(value=ast.Name(id=owner), attr='register')) if owner != '_': return owner
        case _: return None

def _is_owned_singledispatch_handler(statement: ast.stmt, top_level_functions: frozenset[str]) -> bool: return (owner := _singledispatch_register_owner(statement)) is not None and owner in top_level_functions

def _any_singledispatch_register_owner(statement: ast.stmt) -> str | None:
    if not (isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.decorator_list): return None
    owners = {owner for dec in statement.decorator_list if (owner := _register_decorator_owner(dec)) is not None}
    return None if len(owners) != 1 else next(iter(owners))

def _singledispatch_register_owner(statement: ast.stmt) -> str | None: return None if not (isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name == '_' and statement.decorator_list) else _any_singledispatch_register_owner(statement)

def _contiguous_statement_runs(body: Sequence[ast.stmt], selected: Sequence[ast.stmt]) -> tuple[tuple[ast.stmt, ...], ...]:
    selected_ids = {id(statement) for statement in selected}
    runs: list[tuple[ast.stmt, ...]] = []
    current: list[ast.stmt] = []
    for statement in body:
        if id(statement) in selected_ids: current.append(statement)
        elif current:
            runs.append(tuple(current))
            current = []
    if current: runs.append(tuple(current))
    return tuple(runs)

def _is_main_guard_operand_pair(left: ast.expr, right: ast.expr) -> bool: return isinstance(left, ast.Name) and left.id == '__name__' and isinstance(right, ast.Constant) and (right.value == '__main__')

def is_script_guard(statement: ast.stmt) -> bool:
    test = statement.test if isinstance(statement, ast.If) else None
    return False if not isinstance(test, ast.Compare) or len(test.ops) != 1 or (not isinstance(test.ops[0], ast.Eq)) else _is_main_guard_operand_pair(test.left, test.comparators[0]) or _is_main_guard_operand_pair(test.comparators[0], test.left)

def stays_in_shell(statement: ast.stmt, *, first: bool) -> bool:
    return True if isinstance(statement, (ast.Import, ast.ImportFrom)) or is_script_guard(statement) or (first and isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)) or (isinstance(statement, ast.Assign) and all((isinstance(target, ast.Name) and target.id == '__all__' for target in statement.targets))) or ModuleOptionalImportBlock.is_optional_import_statement(statement) else isinstance(statement, ast.If) and (not statement.orelse) and all((isinstance(inner, ast.Import | ast.ImportFrom) for inner in statement.body))

@dataclass(frozen=True)
class SourceTopLevelDeclarationIndex(ParsedModuleFact):
    source_path: str
    module: ast.Module
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> SourceTopLevelDeclarationIndex: return cls(parsed_module.file_path, parsed_module.module)
    @cached_property
    def _singledispatch_handlers_by_owner(self) -> dict[str, tuple[ast.stmt, ...]]:
        top_level_functions = _top_level_function_names(self.module)
        grouped: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            if (owner := _singledispatch_register_owner(statement)) is not None and owner in top_level_functions: grouped.setdefault(owner, []).append(statement)
        return {owner: tuple(stmts) for owner, stmts in grouped.items()}
    @cached_property
    def _post_def_companions_by_owner(self) -> dict[str, tuple[ast.stmt, ...]]:
        all_declared = _top_level_declared_symbol_names(self.module)
        declared_before: set[str] = set()
        grouped: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            if (owner := _post_def_companion_owner(statement, frozenset(declared_before), all_declared)) is not None: grouped.setdefault(owner, []).append(statement)
            declared_before.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)))
        return {owner: tuple(stmts) for owner, stmts in grouped.items()}
    @cached_property
    def _claimed_companion_ids(self) -> frozenset[int]: return frozenset((id(stmt) for mapping in (self._singledispatch_handlers_by_owner, self._post_def_companions_by_owner) for stmts in mapping.values() for stmt in stmts))
    @cached_property
    def declarations(self) -> tuple[SourceTopLevelDeclaration, ...]:
        body = self.module.body
        handlers_by_owner = self._singledispatch_handlers_by_owner
        companions_by_owner = self._post_def_companions_by_owner
        carried_companion_ids = self._claimed_companion_ids
        type_checking_guard_ids = {id(guard) for guard in TypeCheckingGuardProjection.from_module(self.module).guards}
        result: list[SourceTopLevelDeclaration] = []
        for statement, following in zip(body, (*body[1:], ast.Pass())):
            if id(statement) in carried_companion_ids or id(statement) in type_checking_guard_ids or (declaration := SourceTopLevelDeclaration.from_statement(self.source_path, statement)) is None: continue
            declaration = declaration.documented_by(following)
            handlers = handlers_by_owner.get(declaration.name, ())
            post_def = companions_by_owner.get(declaration.name, ())
            if handlers or post_def:
                all_companions = (*handlers, *post_def)
                runs = _contiguous_statement_runs(body, (*declaration.statements, *all_companions))
                declaration = (SingledispatchSourceTopLevelDeclaration if handlers else CompanionStatementsSourceTopLevelDeclaration)(source_path=self.source_path, node=declaration.node, declaration=declaration, companions=all_companions, statement_runs=runs)
            result.append(declaration)
        return tuple(result)
    @cached_property
    def declarations_by_name(self) -> dict[str, tuple[SourceTopLevelDeclaration, ...]]:
        declarations: dict[str, list[SourceTopLevelDeclaration]] = {}
        for declaration in self.declarations:
            for bound_name in declaration.bound_names: declarations.setdefault(bound_name, []).append(declaration)
        return {name: tuple(named_declarations) for name, named_declarations in declarations.items()}
    @cached_property
    def binding_statements_by_name(self) -> dict[str, tuple[ast.stmt, ...]]:
        carried_handler_ids = {id(stmt) for stmts in self._singledispatch_handlers_by_owner.values() for stmt in stmts}
        statements: dict[str, list[ast.stmt]] = {}
        for statement in self.module.body:
            if id(statement) not in carried_handler_ids:
                for name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,)): statements.setdefault(name, []).append(statement)
        return {name: tuple(binding_statements) for name, binding_statements in statements.items()}
    def declaration_if_unambiguous(self, name: str) -> SourceTopLevelDeclaration | None:
        if len((declarations := self.declarations_by_name.get(name, ()))) != 1: return None
        declaration = declarations[0]
        return None if not all((len(self.declarations_by_name.get(bound_name, ())) == 1 and self.binding_statements_by_name.get(bound_name, ()) == (declaration.node,) for bound_name in declaration.bound_names)) or not self._occupies_distinct_source_lines(declaration) else declaration
    @cached_property
    def named_singledispatch_handlers_by_owner(self) -> dict[str, tuple[SourceTopLevelDeclaration, ...]]:
        grouped: dict[str, list[SourceTopLevelDeclaration]] = defaultdict(list)
        for candidate in self.declarations:
            if (owner := _any_singledispatch_register_owner(candidate.node)) is not None and owner != candidate.name and ((unambiguous := self.declaration_if_unambiguous(candidate.name)) is not None):
                grouped[owner].append(unambiguous)
        return {owner: tuple(handlers) for owner, handlers in grouped.items()}
    def stop_boundary_names(self, stop_at_source_symbols: Iterable[str]) -> frozenset[str]:
        if not (initial := frozenset(stop_at_source_symbols)): return initial
        decl_by_canonical: dict[str, SourceTopLevelDeclaration] = {}
        bound_to_canonical: dict[str, str] = {}
        for candidate in self.declarations:
            if (unambiguous := self.declaration_if_unambiguous(candidate.name)) is None or ModuleLoggerDeclaration.is_logger_declaration_statements(unambiguous.statements) or (canonical := unambiguous.name) in decl_by_canonical:
                continue
            decl_by_canonical[canonical] = unambiguous
            for bound_name in unambiguous.bound_names: bound_to_canonical[bound_name] = canonical
        if not (seed_nodes := frozenset((bound_to_canonical[name] for name in initial if name in bound_to_canonical))): return initial
        fwd_edges: dict[str, set[str]] = {name: set() for name in decl_by_canonical}
        rev_edges: dict[str, set[str]] = {name: set() for name in decl_by_canonical}
        named_handlers = self.named_singledispatch_handlers_by_owner
        for canonical, declaration in decl_by_canonical.items():
            for dep_name in DeclarationDependencyProjection.from_declarations(declaration.statements).names:
                if (target := bound_to_canonical.get(dep_name)) is not None and target != canonical:
                    fwd_edges[canonical].add(target)
                    rev_edges[target].add(canonical)
            for handler in named_handlers.get(canonical, ()):
                if (target := bound_to_canonical.get(handler.name)) is not None and target != canonical:
                    fwd_edges[canonical].add(target)
                    rev_edges[target].add(canonical)
        def _reachable(seeds: frozenset[str], adjacency: Mapping[str, set[str]]) -> frozenset[str]:
            visited = set(seeds)
            queue = deque(seeds)
            while queue:
                for neighbor in adjacency[queue.popleft()]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
            return frozenset(visited)
        closed_nodes = _reachable(seed_nodes, fwd_edges) & _reachable(seed_nodes, rev_edges)
        expanded = set(initial)
        for node in closed_nodes: expanded.update(decl_by_canonical[node].bound_names)
        return frozenset(expanded)
    def _occupies_distinct_source_lines(self, declaration: SourceTopLevelDeclaration) -> bool:
        own_ids = {id(own) for own in declaration.statements}
        return all((id(statement) in own_ids or all(((statement.end_lineno or statement.lineno) < span.start_line or statement.lineno > span.end_line for span in declaration.source_spans)) for statement in self.module.body))
    def required_declaration(self, name: str) -> SourceTopLevelDeclaration:
        if '.' in name: raise ValueError(f'Top-level declaration lookup requires a module-level name; got {name!r}')
        if (declaration := self.declaration_if_unambiguous(name)) is None: raise ValueError(f'Top-level declaration lookup requires one unambiguous movable top-level declaration for {name!r}')
        return declaration
    def carrying(self, declaration: SourceTopLevelDeclaration) -> SourceTopLevelDeclaration:
        body = self.module.body
        claimed = self._claimed_companion_ids
        last = declaration.statements[-1]
        after = next((index for index, statement in enumerate(body) if statement is last)) + 1
        carried = tuple(takewhile(lambda stmt: (isinstance(stmt, ast.Assert) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call))) and id(stmt) not in claimed, body[after:]))
        return declaration if not carried else CarryingSourceTopLevelDeclaration(source_path=self.source_path, node=declaration.node, declaration=declaration, carried=carried)
    def required_declarations(self, names: Iterable[str]) -> tuple[SourceTopLevelDeclaration, ...]:
        if len(set((requested_names := tuple(names)))) != len(requested_names): raise ValueError('Module symbol move requires unique top-level declaration names')
        return tuple(dict.fromkeys((self.required_declaration(name) for name in requested_names)))
_OPTIONAL_IMPORT_ERROR_NAMES = frozenset(('ImportError', 'ModuleNotFoundError'))

class _OptionalImportErrorNameVisitor(ast.NodeVisitor):
    def __init__(self) -> None: self.valid = False
    def visit_Name(self, node: ast.Name) -> None: self.valid = node.id in _OPTIONAL_IMPORT_ERROR_NAMES

class _OptionalImportHandlerTypeVisitor(_OptionalImportErrorNameVisitor):
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        for handler_type in exception_types(node): self.visit(handler_type)
    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not node.elts: return
        for element in node.elts:
            check = _OptionalImportErrorNameVisitor()
            check.visit(element)
            if not check.valid: return
        self.valid = True

def _optional_import_branch_stmt_visitor(_root):
    permitted = False
    is_import = False
    def _permit(node: ast.stmt) -> None:
        nonlocal permitted
        permitted = True
    def _visit(_node):
        nonlocal is_import, permitted
        match _node:
            case ast.Import() as node:
                is_import = True
                permitted = all((alias.name != '*' for alias in node.names))
            case ast.ImportFrom() as node:
                is_import = True
                permitted = node.level == 0 and all((alias.name != '*' for alias in node.names))
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (permitted, is_import)

def _optional_import_try_visitor_fn(_target: ast.AST) -> ast.Try | None:
    try_stmt: ast.Try | None = None
    match _target:
        case ast.Try() as node: try_stmt = node
    return try_stmt

def _catches_import_error_only(handler: ast.ExceptHandler) -> bool:
    visitor = _OptionalImportHandlerTypeVisitor()
    visitor.visit(handler)
    return visitor.valid

def _inspect_optional_import_branch_stmt(statement: ast.stmt) -> tuple[bool, bool]:
    _visitor_permitted, _visitor_is_import = _optional_import_branch_stmt_visitor(statement)
    return (_visitor_permitted, _visitor_is_import)

@dataclass(frozen=True)
class ModuleOptionalImportBlock:
    statement: ast.Try
    bound_names: tuple[str, ...]
    source_text: str
    start_line: int
    end_line: int
    @cached_property
    def normalized_ast_dump(self) -> str: return ast.dump(self.statement, include_attributes=False)
    def deletion_replacement(self, file_path: str, *, rationale: str) -> SourceSpanDeletion: return SourceSpanDeletion(file_path=file_path, span=SourceLineSpan(self.start_line, self.end_line), rationale=rationale or f'Remove optional import block for {self.bound_names!r}.')
    @classmethod
    def _matching_try_and_names(cls, statement: ast.stmt) -> tuple[ast.Try, tuple[str, ...]] | None:
        if (try_stmt := _optional_import_try_visitor_fn(statement)) is None or not try_stmt.handlers or try_stmt.finalbody: return None
        body_checks = tuple((_inspect_optional_import_branch_stmt(inner) for inner in try_stmt.body))
        if not any((is_import for _, is_import in body_checks)) or not all((permitted for permitted, _ in body_checks)) or (not all((_catches_import_error_only(handler) for handler in try_stmt.handlers))): return None
        other_statements = (*(inner for handler in try_stmt.handlers for inner in handler.body), *try_stmt.orelse)
        if not all((_inspect_optional_import_branch_stmt(inner)[0] for inner in other_statements)): return None
        bound_names = tuple(dict.fromkeys(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((*try_stmt.body, *other_statements))))
        return None if not bound_names else None if DeclarationDependencyProjection.from_declarations((try_stmt,)).names - frozenset(bound_names) - _AVAILABLE_WITHOUT_IMPORT else (try_stmt, bound_names)
    @classmethod
    def is_optional_import_statement(cls, statement: ast.stmt) -> bool: return cls._matching_try_and_names(statement) is not None
    @classmethod
    def from_statement(cls, source: str, statement: ast.stmt) -> ModuleOptionalImportBlock | None:
        if (matched := cls._matching_try_and_names(statement)) is None: return None
        try_stmt, bound_names = matched
        node_span = SourceNodeSpan(try_stmt)
        if source:
            start_offset, end_offset = SourceTextGeometry(source=source).node_span_offsets(node_span)
            block_source = source[start_offset:end_offset].strip('\n')
        else: block_source = ast.unparse(try_stmt)
        return cls(statement=try_stmt, bound_names=bound_names, source_text=block_source, start_line=node_span.start_line, end_line=node_span.end_line)
_OPTIONAL_IMPORT_HELPER_NAMES: frozenset[str] = frozenset({'optional_import_placeholder', 'optional_import', 'import_optional', 'lazy_import'})

def _single_binding_assign_probe(node: ast.AST) -> tuple[str, ast.expr] | None:
    match node:
        case ast.Assign():
            _result: tuple[str, ast.expr] | None = None
            if len(node.targets) != 1: return _result
            if (name := ExpressionReference.decoded(node.targets[0]).identifier) is not None: _result = (name, node.value)
            return _result
        case ast.AnnAssign():
            _result: tuple[str, ast.expr] | None = None
            if (name := ExpressionReference.decoded(node.target).identifier) is None: return _result
            for value in optional_values(node): _result = (name, value)
            return _result
        case _: return None

def _optional_import_call_probe(_root):
    _s_helper_name = ''
    _s_is_module_attr = False
    call_source = ''
    _seen_constant = False
    def _is_constant_expr(expr: ast.expr) -> bool:
        nonlocal _seen_constant
        _seen_constant = False
        _visit(expr)
        return _seen_constant
    def _visit(_node):
        nonlocal _s_helper_name, _s_is_module_attr, _seen_constant, call_source
        match _node:
            case ast.Constant(): _seen_constant = True
            case ast.Call() as node:
                if (chain := ExpressionReference.decoded(node.func).attribute_chain) is None or not node.args: return
                if len(chain) == 1 and chain[0] in _OPTIONAL_IMPORT_HELPER_NAMES:
                    helper_name = chain[0]
                    is_module_attr = False
                elif len(chain) == 2 and chain[1] in _OPTIONAL_IMPORT_HELPER_NAMES:
                    helper_name = chain[0]
                    is_module_attr = True
                else: return
                if not all((_is_constant_expr(arg) for arg in node.args)) or (keywords := CallKeywords.of(node.keywords)).splats or (not all((_is_constant_expr(entry.value) for entry in keywords.named))): return
                _s_helper_name = helper_name
                _s_is_module_attr = is_module_attr
                call_source = ast.unparse(node)
    _visit(_root)
    return (_s_helper_name, _s_is_module_attr, call_source)

@dataclass(frozen=True)
class ModuleLoggerDeclaration:
    name: str
    helper_name: str
    required_import_source: str
    declaration_source: str
    is_module_attr_call: bool
    def satisfies(self, required: ModuleLoggerDeclaration) -> bool: return True if self.declaration_source == required.declaration_source else self.required_import_source.startswith((logger_prefixes := ('import logging', 'from logging import getLogger'))) and required.required_import_source.startswith(logger_prefixes)
    @staticmethod
    def _call_shape(statements: tuple[ast.stmt, ...]) -> tuple[str, str, bool] | None:
        if len(statements) != 1: return None
        match (statement := statements[0]):
            case ast.Assign(targets=[ast.Name(id=name)], value=value): pass
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if value is not None: pass
            case _: return None
        match value:
            case ast.Call(func=ast.Attribute(value=ast.Name(id=mod_name), attr='getLogger'), args=[ast.Name(id='__name__')], keywords=[]): return (name, mod_name, True)
            case ast.Call(func=ast.Name(id=fn_name), args=[ast.Name(id='__name__')], keywords=[]): return (name, fn_name, False)
            case _: return None
    @staticmethod
    def _optional_import_shape(statements: tuple[ast.stmt, ...]) -> tuple[str, str, bool, str] | None:
        if len(statements) != 1 or (matched := _single_binding_assign_probe(statements[0])) is None: return None
        bound_name, assigned_value = matched
        _call_probe_helper_name, _call_probe_is_module_attr, _call_probe_call_source = _optional_import_call_probe(assigned_value)
        return None if not _call_probe_helper_name else (bound_name, _call_probe_helper_name, _call_probe_is_module_attr, _call_probe_call_source)
    @classmethod
    def is_logger_declaration_statements(cls, statements: tuple[ast.stmt, ...]) -> bool: return cls._call_shape(statements) is not None or cls._optional_import_shape(statements) is not None
    @classmethod
    def from_module_table(cls, table: ModuleSymbolTable, name: str, import_graph: SourceModuleImportGraph) -> ModuleLoggerDeclaration | None:
        if (shape := cls._call_shape((statements := table.binding_statements(name)))) is not None:
            bound_name, helper_name, is_module_attr_call = shape
            if (binding := table.import_binding_for_dependency(helper_name, import_graph=import_graph, permits_guarded_import=False)) is None: return None
            _import_binding, identity = binding
            if is_module_attr_call:
                if identity.module_name != 'logging' or identity.imported_name is not None: return None
                required_import_source = 'import logging' if helper_name == 'logging' else f'import logging as {helper_name}'
                declaration_source = f'{bound_name} = {helper_name}.getLogger(__name__)'
            else:
                if identity.module_name != 'logging' or identity.imported_name != 'getLogger': return None
                required_import_source = 'from logging import getLogger' if helper_name == 'getLogger' else f'from logging import getLogger as {helper_name}'
                declaration_source = f'{bound_name} = {helper_name}(__name__)'
            return cls(name=bound_name, helper_name=helper_name, required_import_source=required_import_source, declaration_source=declaration_source, is_module_attr_call=is_module_attr_call)
        if (opt_shape := cls._optional_import_shape(statements)) is None: return None
        bound_name, helper_name, is_module_attr_call, call_source = opt_shape
        if (binding := table.import_binding_for_dependency(helper_name, import_graph=import_graph, permits_guarded_import=False)) is None: return None
        _import_binding, identity = binding
        if is_module_attr_call:
            if identity.imported_name is not None: return None
            required_import_source = f'import {identity.module_name}' if helper_name == identity.module_name else f'import {identity.module_name} as {helper_name}'
        else:
            if identity.imported_name is None: return None
            required_import_source = f'from {identity.module_name} import {identity.imported_name}' if helper_name == identity.imported_name else f'from {identity.module_name} import {identity.imported_name} as {helper_name}'
        return cls(name=bound_name, helper_name=helper_name, required_import_source=required_import_source, declaration_source=f'{bound_name} = {call_source}', is_module_attr_call=is_module_attr_call)

@dataclass(frozen=True)
class SourceTopLevelSymbolMoveSelection:
    source_path: str
    requested_declarations: tuple[SourceTopLevelDeclaration, ...]
    declarations: tuple[SourceTopLevelDeclaration, ...]
    takes_whole_module: ClassVar[bool] = False
    @property
    def requested_symbol_qualnames(self) -> tuple[str, ...]: return tuple(dict.fromkeys((name for declaration in self.requested_declarations for name in declaration.bound_names)))
    @property
    def symbol_qualnames(self) -> tuple[str, ...]: return tuple(dict.fromkeys((name for declaration in self.declarations for name in declaration.bound_names)))
    @classmethod
    def exact(cls, source_path: str, module: ast.Module, symbol_qualnames: Iterable[str]) -> SourceTopLevelSymbolMoveSelection:
        declaration_index = SourceTopLevelDeclarationIndex(source_path=source_path, module=module)
        declarations = declaration_index.required_declarations(tuple(symbol_qualnames))
        return WholeModuleSymbolMoveSelection.of(declaration_index, declarations) if ModuleSymbolTable.declared_names_of(module) <= frozenset((bound_name for declaration in declarations for bound_name in declaration.bound_names)) else cls(source_path=source_path, requested_declarations=declarations, declarations=declarations)
    @classmethod
    def dependency_closure(cls, source_path: str, module: ast.Module, root_symbol_qualnames: Iterable[str], *, stop_at_source_symbols: Iterable[str]=()) -> SourceTopLevelSymbolMoveSelection:
        declaration_index = SourceTopLevelDeclarationIndex(source_path=source_path, module=module)
        root_selection = cls.exact(source_path, module, root_symbol_qualnames)
        if (overlapping_stops := tuple(sorted((initial_stopped := frozenset(stop_at_source_symbols)) & frozenset((selected_by_name := {bound_name: declaration for declaration in root_selection.declarations for bound_name in declaration.bound_names}))))):
            raise ValueError(f'stop_at_source_symbols cannot overlap root_symbol_qualnames: {overlapping_stops!r}')
        if (cycle_overlapping_stops := tuple(sorted((stopped := (declaration_index.stop_boundary_names(initial_stopped) if initial_stopped else initial_stopped)) - initial_stopped & frozenset(selected_by_name)))):
            raise ValueError(f'stop_at_source_symbols {tuple(sorted(initial_stopped))!r} cannot be kept in source while moving root_symbol_qualnames {cycle_overlapping_stops!r}: they share a declaration cycle or dependency path that would create a source<->destination import cycle')
        named_register_handlers_by_owner = declaration_index.named_singledispatch_handlers_by_owner
        pending_declarations = deque(root_selection.declarations)
        while pending_declarations:
            declaration = pending_declarations.popleft()
            for name in tuple((name for name in sorted(DeclarationDependencyProjection.from_declarations(declaration.statements).names) if name not in selected_by_name and name not in stopped)):
                if (dependency := declaration_index.declaration_if_unambiguous(name)) is None or stopped & frozenset(dependency.bound_names) or ModuleLoggerDeclaration.is_logger_declaration_statements(dependency.statements):
                    continue
                for bound_name in dependency.bound_names: selected_by_name[bound_name] = dependency
                pending_declarations.append(dependency)
            for handler in named_register_handlers_by_owner.get(declaration.name, ()):
                if handler.name not in selected_by_name and (not stopped & frozenset(handler.bound_names)):
                    for bound_name in handler.bound_names: selected_by_name[bound_name] = handler
                    pending_declarations.append(handler)
        return cls(source_path=source_path, requested_declarations=root_selection.declarations, declarations=tuple(sorted(dict.fromkeys(selected_by_name.values()), key=lambda declaration: declaration.node.lineno)))

@dataclass(frozen=True)
class MovedTopLevelDeclarationSource(SourceTextGeometry):
    declaration: SourceTopLevelDeclaration
    @classmethod
    def from_declaration(cls, declaration: SourceTopLevelDeclaration, source_by_path: Mapping[str, str]) -> MovedTopLevelDeclarationSource: return cls(declaration=declaration, source=source_by_path[declaration.source_path])
    def _start_line_for_span(self, span: SourceNodeSpan) -> int:
        line = self.node_start_line(span)
        while line > 1 and self.lines[line - 2].lstrip().startswith('#'):
            line -= 1
        return line
    @cached_property
    def ordered_source_chunks(self) -> tuple[tuple[int, str], ...]:
        chunks: list[tuple[int, str]] = []
        for span in self.declaration.source_spans:
            _, end = self.node_span_offsets(span)
            start_line = self._start_line_for_span(span)
            chunks.append((start_line, self.source[self.line_anchor_offset(start_line):end]))
        return tuple(chunks)
    @cached_property
    def moved_source(self) -> str: return '\n\n'.join((chunk for _start_line, chunk in self.ordered_source_chunks))
    name = AliasProperty[str]('declaration.name')
    @property
    def source_start_line(self) -> int: return self._start_line_for_span(self.declaration.source_spans[0])
    @property
    def source_end_line(self) -> int: return self.declaration.source_spans[-1].end_line
    def deletion_replacements(self, *, rationale: str) -> tuple[SourceSpanDeletion, ...]:
        source_lines = self.lines
        deletions: list[SourceSpanDeletion] = []
        for span in self.declaration.source_spans:
            deletion_start_line = self._start_line_for_span(span)
            deletion_end_line = span.end_line
            while deletion_start_line > 1 and (not source_lines[deletion_start_line - 2].strip()):
                deletion_start_line -= 1
            while deletion_start_line == 1 and deletion_end_line < len(source_lines) and (not source_lines[deletion_end_line].strip()):
                deletion_end_line += 1
            deletions.append(SourceSpanDeletion(file_path=self.declaration.source_path, span=SourceLineSpan(deletion_start_line, deletion_end_line), rationale=rationale or f'Remove moved declaration {self.name!r}.'))
        return tuple(deletions)

@dataclass(frozen=True)
class WholeModuleSymbolMoveSelection(SourceTopLevelSymbolMoveSelection):
    takes_whole_module: ClassVar[bool] = True
    @classmethod
    def of(cls, index: SourceTopLevelDeclarationIndex, declarations: tuple[SourceTopLevelDeclaration, ...]) -> WholeModuleSymbolMoveSelection:
        carrying = tuple(map(index.carrying, declarations))
        moving = {id(statement) for declaration in carrying for statement in declaration.statements}
        for position, statement in enumerate(index.module.body):
            if id(statement) not in moving and (not stays_in_shell(statement, first=position == 0)):
                raise ValueError(f'{index.source_path!r} would keep {ast.unparse(statement).splitlines()[0]!r} at line {statement.lineno} once every declaration leaves: it neither moves with one nor stays as an import, and nothing would import the module to run it')
        return cls(source_path=index.source_path, requested_declarations=carrying, declarations=carrying)
