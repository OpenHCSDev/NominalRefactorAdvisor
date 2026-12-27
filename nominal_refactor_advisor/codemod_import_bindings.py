from __future__ import annotations
import ast
import typing
from abc import abstractmethod
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import import_from_source_source, ImportLayout, RequestedImportStatement
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty

def _explicit_register_candidate(binding: ModuleImportBinding, *, key: tuple[ModuleImportBindingIdentity, ModuleImportScope], identity: ModuleImportBindingIdentity, explicit_by_key: dict[tuple[ModuleImportBindingIdentity, ModuleImportScope], tuple[ModuleImportBinding, ModuleImportBindingIdentity]], fallback_by_key: dict[tuple[ModuleImportBindingIdentity, ModuleImportScope], tuple[ModuleImportBinding, ModuleImportBindingIdentity]]) -> None:
    explicit_by_key.setdefault(key, (binding, identity))

def _explicit_requires_source_removal(binding: ModuleImportBinding, kept_names: Collection[str]) -> bool:
    return binding.name not in kept_names

def _explicit_can_prune_unused_binding(binding: ModuleImportBinding, import_graph: SourceModuleImportGraph, *, file_path: str, bound_name: str, binding_count: int) -> bool:
    return (identity := binding.identity(import_graph, file_path)) is not None and identity.module_name != '__future__' and (not identity.may_have_import_side_effects(import_graph, bound_name=bound_name, binding_count=binding_count))

@dataclass(frozen=True)
class ModuleImportBinding:
    name: str
    request: RequestedImportStatement
    _fn_register_candidate: Callable[..., None] = _explicit_register_candidate
    _fn_requires_source_removal: Callable[[ModuleImportBinding, Collection[str]], bool] = _explicit_requires_source_removal
    _fn_can_prune_unused_binding: Callable[..., bool] = _explicit_can_prune_unused_binding

    def register_candidate(self, *, key: tuple[ModuleImportBindingIdentity, ModuleImportScope], identity: ModuleImportBindingIdentity, explicit_by_key: dict[tuple[ModuleImportBindingIdentity, ModuleImportScope], tuple[ModuleImportBinding, ModuleImportBindingIdentity]], fallback_by_key: dict[tuple[ModuleImportBindingIdentity, ModuleImportScope], tuple[ModuleImportBinding, ModuleImportBindingIdentity]]) -> None:
        return self._fn_register_candidate(self, key=key, identity=identity, explicit_by_key=explicit_by_key, fallback_by_key=fallback_by_key)

    def requires_source_removal(self, kept_names: Collection[str]) -> bool:
        return self._fn_requires_source_removal(self, kept_names)

    def can_prune_unused_binding(self, import_graph: SourceModuleImportGraph, *, file_path: str, bound_name: str, binding_count: int) -> bool:
        return self._fn_can_prune_unused_binding(self, import_graph, file_path=file_path, bound_name=bound_name, binding_count=binding_count)

    def identity(self, import_graph: SourceModuleImportGraph, importing_file_path: str) -> ModuleImportBindingIdentity | None:
        statement = self.request.statement
        alias = statement.names[0]
        return DirectModuleImportBindingIdentity(module_name=alias.name) if isinstance(statement, ast.Import) else None if (importing_file := import_graph.source_file_for_path(importing_file_path)) is None else None if (module_name := importing_file.module_path_identity.resolve_import_from_module(imported_module=statement.module, level=statement.level)) is None else FromModuleImportBindingIdentity(module_name=module_name, member_name=alias.name)

@dataclass(frozen=True)
class ModuleImportBindingIdentity:
    module_name: str

    @property
    @abstractmethod
    def imported_name(self) -> str | None:
        raise NotImplementedError

    @property
    def runtime_origin(self) -> tuple[str, str] | None:
        if self.module_name != 'typing' or self.imported_name is None:
            return None
        origin = getattr(typing, self.imported_name, None)
        return None if not isinstance((origin := getattr(origin, '__origin__', None)), type) else (origin.__module__, origin.__qualname__)

    def means_same_object(self, other: ModuleImportBindingIdentity) -> bool:
        if self == other:
            return True
        return (self_origin := (self.runtime_origin or self.own_origin)) is not None and self_origin == (other.runtime_origin or other.own_origin)

    @property
    def own_origin(self) -> tuple[str, str] | None:
        return None if self.imported_name is None else (self.module_name, self.imported_name)

    def is_destination_declaration(self, import_graph: SourceModuleImportGraph, *, destination_path: str, bound_name: str) -> bool:
        return False

    @staticmethod
    def alias_for_bound_name(source_name: str, default_bound_name: str, bound_name: str) -> ast.alias:
        return ast.alias(name=source_name, asname=None if bound_name == default_bound_name else bound_name)

    def source_for(self, import_graph: SourceModuleImportGraph, *, importing_file_path: str, scope: ModuleImportScope, bound_name: str) -> str:
        source_name, default_bound_name = self._alias_source_names()
        return self._render_source_for_alias(import_graph, importing_file_path=importing_file_path, scope=scope, alias=self.alias_for_bound_name(source_name, default_bound_name, bound_name))

    @abstractmethod
    def _alias_source_names(self) -> tuple[str, str]:
        raise NotImplementedError

    @abstractmethod
    def _render_source_for_alias(self, import_graph: SourceModuleImportGraph, *, importing_file_path: str, scope: ModuleImportScope, alias: ast.alias) -> str:
        raise NotImplementedError

    @abstractmethod
    def moved(self, moved_modules: Mapping[str, str], bound_name: str) -> ModuleImportBindingIdentity:
        raise NotImplementedError

    def imports_module(self, target_module_name: str) -> bool:
        return self.module_name == target_module_name or self.module_name.startswith(f'{target_module_name}.')

    def attribute_reference_for_symbol(self, target_module_name: str, symbol_name: str) -> str:
        return ''

    def may_have_import_side_effects(self, import_graph: SourceModuleImportGraph, *, bound_name: str, binding_count: int) -> bool:
        return False

    def binds_root_package(self, bound_name: str) -> bool:
        return False

    def is_subpackage_of(self, bound_name: str) -> bool:
        return False

    def is_dotted_package_binding(self, bound_name: str) -> bool:
        return self.binds_root_package(bound_name) or self.is_subpackage_of(bound_name)

    def read_homes(self, moved_modules: Mapping[str, str], declaring_module: Callable[[str, str], str | None]) -> Mapping[str, str]:
        return moved_modules

@dataclass(frozen=True)
class DirectModuleImportBindingIdentity(ModuleImportBindingIdentity):
    imported_name = ConstantProperty[None](None)

    def binds_root_package(self, bound_name: str) -> bool:
        return self.module_name == bound_name

    def is_subpackage_of(self, bound_name: str) -> bool:
        return self.module_name.startswith(f'{bound_name}.')

    def attribute_reference_for_symbol(self, target_module_name: str, symbol_name: str) -> str:
        return symbol_name if self.module_name == target_module_name else ''

    def moved(self, moved_modules: Mapping[str, str], bound_name: str) -> DirectModuleImportBindingIdentity:
        if self.module_name not in moved_modules:
            return self
        if not self.follows_move(bound_name):
            raise ValueError(f'Moved code imports {self.module_name!r}, which its stage moves, as a module; its readers spell the old dotted path')
        return replace(self, module_name=moved_modules[self.module_name])

    def follows_move(self, bound_name: str) -> bool:
        return bound_name != self.module_name.partition('.')[0]

    def may_have_import_side_effects(self, import_graph: SourceModuleImportGraph, *, bound_name: str, binding_count: int) -> bool:
        return binding_count > 1 or ('.' in self.module_name and (not self.follows_move(bound_name))) or import_graph.unique_source_file_for_module_name(self.module_name) is not None

    def _alias_source_names(self) -> tuple[str, str]:
        return (self.module_name, self.module_name.partition('.')[0])

    def _render_source_for_alias(self, import_graph: SourceModuleImportGraph, *, importing_file_path: str, scope: ModuleImportScope, alias: ast.alias) -> str:
        return RequestedImportStatement(ast.Import(names=[alias]), scope=scope).one_name_source

@dataclass(frozen=True)
class FromModuleImportBindingIdentity(ModuleImportBindingIdentity):
    member_name: str
    imported_name = AliasProperty[str]('member_name')

    def imports_module(self, target_module_name: str) -> bool:
        return super().imports_module(target_module_name) or f'{self.module_name}.{self.member_name}' == target_module_name

    def may_have_import_side_effects(self, import_graph: SourceModuleImportGraph, *, bound_name: str, binding_count: int) -> bool:
        return import_graph.unique_source_file_for_module_name(f'{self.module_name}.{self.member_name}') is not None

    def read_homes(self, moved_modules: Mapping[str, str], declaring_module: Callable[[str, str], str | None]) -> Mapping[str, str]:
        return moved_modules if self.module_name not in moved_modules else moved_modules if (owner := declaring_module(self.module_name, self.member_name)) is None or owner == self.module_name else {**moved_modules, self.module_name: moved_modules.get(owner, owner)}

    def moved(self, moved_modules: Mapping[str, str], bound_name: str) -> FromModuleImportBindingIdentity:
        if (peer := moved_modules.get(f'{self.module_name}.{self.member_name}')) is not None:
            parent, _, leaf = peer.rpartition('.')
            return replace(self, module_name=parent, member_name=leaf)
        return replace(self, module_name=moved_modules.get(self.module_name, self.module_name))

    def is_destination_declaration(self, import_graph: SourceModuleImportGraph, *, destination_path: str, bound_name: str) -> bool:
        return self.imported_name == bound_name and self.module_name == import_graph.module_name_for_file_path(destination_path)

    def _alias_source_names(self) -> tuple[str, str]:
        return (self.imported_name, self.imported_name)

    def _render_source_for_alias(self, import_graph: SourceModuleImportGraph, *, importing_file_path: str, scope: ModuleImportScope, alias: ast.alias) -> str:
        return import_from_source_source(_f_module_name=scope.required_module_reference(import_graph, importing_file_path=importing_file_path, imported_file_path=imported_file.file_path, imported_name=self.imported_name) if (imported_file := import_graph.unique_source_file_for_module_name(self.module_name)) is not None else self.module_name, _f_aliases=(alias,), _f_layout=ImportLayout.fitted(importing_file_path))
