"""Canonical binding identities for Python import refactors."""

from __future__ import annotations

import ast
import typing
from abc import abstractmethod
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace

from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import (
    ImportFromSource,
    ImportLayout,
    RequestedImportStatement,
)
from nominal_refactor_advisor.json_reports import (
    DataclassJsonReport,
    json_report_property,
)


@dataclass(frozen=True)
class ModuleImportBinding:
    """One single-alias import declaration and its bound name."""

    name: str
    request: RequestedImportStatement

    @property
    def source(self) -> str:
        return self.request.one_name_source

    @property
    def scope(self) -> ModuleImportScope:
        return self.request.scope

    def register_candidate(
        self,
        *,
        key: tuple[ModuleImportBindingIdentity, ModuleImportScope],
        identity: ModuleImportBindingIdentity,
        explicit_by_key: dict[
            tuple[ModuleImportBindingIdentity, ModuleImportScope],
            tuple[ModuleImportBinding, ModuleImportBindingIdentity],
        ],
        fallback_by_key: dict[
            tuple[ModuleImportBindingIdentity, ModuleImportScope],
            tuple[ModuleImportBinding, ModuleImportBindingIdentity],
        ],
    ) -> None:
        """Register an explicit binding, taking precedence over star-projected fallbacks."""

        del fallback_by_key
        explicit_by_key.setdefault(key, (self, identity))

    def requires_source_removal(self, kept_names: Collection[str]) -> bool:
        """Whether this binding should be removed from its source module when
        `self.name` is not retained in `kept_names`."""

        return self.name not in kept_names

    def can_prune_unused_binding(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        file_path: str,
        bound_name: str,
        binding_count: int,
    ) -> bool:
        """Whether this binding may be removed when `bound_name` has no remaining reads."""

        identity = self.identity(import_graph, file_path)
        return (
            identity is not None
            and identity.module_name != "__future__"
            and not identity.may_have_import_side_effects(
                import_graph,
                bound_name=bound_name,
                binding_count=binding_count,
            )
        )

    def identity(
        self,
        import_graph: SourceModuleImportGraph,
        importing_file_path: str,
    ) -> ModuleImportBindingIdentity | None:
        statement = self.request.statement
        alias = statement.names[0]
        if isinstance(statement, ast.Import):
            return DirectModuleImportBindingIdentity(
                module_name=alias.name,
            )
        importing_file = import_graph.source_file_for_path(importing_file_path)
        if importing_file is None:
            return None
        module_name = (
            importing_file.module_path_identity.resolve_import_from_module(
                imported_module=statement.module,
                level=statement.level,
            )
        )
        if module_name is None:
            return None
        return FromModuleImportBindingIdentity(
            module_name=module_name,
            member_name=alias.name,
        )


@dataclass(frozen=True)
class ModuleImportBindingIdentity(DataclassJsonReport):
    """Canonical import identity independent of source spelling."""

    module_name: str

    @json_report_property()
    @abstractmethod
    def imported_name(self) -> str | None:
        """Return the from-import member, when this identity has one."""

        raise NotImplementedError

    @property
    def runtime_origin(self) -> tuple[str, str] | None:
        """The class a stdlib `typing` alias stands for (`typing.Iterable` is
        `collections.abc.Iterable`), as (module, qualname); None for anything else."""

        if self.module_name != "typing" or self.imported_name is None:
            return None
        origin = getattr(typing, self.imported_name, None)
        origin = getattr(origin, "__origin__", None)
        if not isinstance(origin, type):
            return None
        return (origin.__module__, origin.__qualname__)

    def means_same_object(self, other: ModuleImportBindingIdentity) -> bool:
        """Whether two imports bind the same runtime object: the same import, or a
        `typing` alias and the class it stands for."""

        if self == other:
            return True
        self_origin = self.runtime_origin or self.own_origin
        other_origin = other.runtime_origin or other.own_origin
        return self_origin is not None and self_origin == other_origin

    @property
    def own_origin(self) -> tuple[str, str] | None:
        return None if self.imported_name is None else (self.module_name, self.imported_name)

    def is_destination_declaration(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        destination_path: str,
        bound_name: str,
    ) -> bool:
        """Return whether this import names a declaration owned by destination."""

        return False

    @staticmethod
    def alias_for_bound_name(
        source_name: str,
        default_bound_name: str,
        bound_name: str,
    ) -> ast.alias:
        """Derive alias syntax from imported identity and required binding."""

        return ast.alias(
            name=source_name,
            asname=None if bound_name == default_bound_name else bound_name,
        )

    def source_for(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        importing_file_path: str,
        scope: ModuleImportScope,
        bound_name: str,
    ) -> str:
        """Render this binding relative to its new importing module."""

        source_name, default_bound_name = self._alias_source_names()
        alias = self.alias_for_bound_name(source_name, default_bound_name, bound_name)
        return self._render_source_for_alias(
            import_graph,
            importing_file_path=importing_file_path,
            scope=scope,
            alias=alias,
        )

    @abstractmethod
    def _alias_source_names(self) -> tuple[str, str]:
        raise NotImplementedError

    @abstractmethod
    def _render_source_for_alias(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        importing_file_path: str,
        scope: ModuleImportScope,
        alias: ast.alias,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def moved(
        self, moved_modules: Mapping[str, str], bound_name: str
    ) -> ModuleImportBindingIdentity:
        """This binding, bound as `bound_name`, once `moved_modules` (old module →
        new module) are moved."""

        raise NotImplementedError

    def imports_module(self, target_module_name: str) -> bool:
        """Whether executing this runtime import loads `target_module_name`."""

        return self.module_name == target_module_name or self.module_name.startswith(
            f"{target_module_name}."
        )

    def attribute_reference_for_symbol(
        self, target_module_name: str, symbol_name: str
    ) -> str:
        """Return `symbol_name` when this binding imports `target_module_name`
        directly as a module namespace, or ``""`` otherwise."""

        del target_module_name, symbol_name
        return ""

    def may_have_import_side_effects(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        bound_name: str,
        binding_count: int,
    ) -> bool:
        """Whether pruning an unreferenced import of this binding could drop a side effect."""

        del import_graph, bound_name, binding_count
        return False

    def binds_root_package(self, bound_name: str) -> bool:
        """Whether this binding directly imports `bound_name` as its own root module."""

        del bound_name
        return False

    def is_subpackage_of(self, bound_name: str) -> bool:
        """Whether this binding directly imports a submodule under `bound_name.`."""

        del bound_name
        return False

    def is_dotted_package_binding(self, bound_name: str) -> bool:
        """Whether this binding is an unaliased `import pkg` or `import pkg.sub` for `bound_name`."""

        return self.binds_root_package(bound_name) or self.is_subpackage_of(bound_name)

    def read_homes(
        self,
        moved_modules: Mapping[str, str],
        declaring_module: Callable[[str, str], str | None],
    ) -> Mapping[str, str]:
        """`moved_modules` as this binding reads them. A module import reads the
        module itself, wherever it moves."""

        del declaring_module
        return moved_modules


@dataclass(frozen=True)
class DirectModuleImportBindingIdentity(ModuleImportBindingIdentity):
    """Canonical identity and rendering for ``import module`` bindings."""

    @property
    def imported_name(self) -> None:
        return None

    def binds_root_package(self, bound_name: str) -> bool:
        return self.module_name == bound_name

    def is_subpackage_of(self, bound_name: str) -> bool:
        return self.module_name.startswith(f"{bound_name}.")

    def attribute_reference_for_symbol(
        self, target_module_name: str, symbol_name: str
    ) -> str:
        return symbol_name if self.module_name == target_module_name else ""

    def moved(
        self, moved_modules: Mapping[str, str], bound_name: str
    ) -> DirectModuleImportBindingIdentity:
        if self.module_name not in moved_modules:
            return self
        if not self.follows_move(bound_name):
            raise ValueError(
                f"Moved code imports {self.module_name!r}, which its stage moves, as a "
                "module; its readers spell the old dotted path"
            )
        return replace(self, module_name=moved_modules[self.module_name])

    def follows_move(self, bound_name: str) -> bool:
        """Readers of `import a.b as name` spell only `name`, so renaming the module
        keeps them reading it. Readers of a bare `import a.b` spell the dotted path,
        which a move does not rewrite in the importing code."""

        return bound_name != self.module_name.partition(".")[0]

    def may_have_import_side_effects(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        bound_name: str,
        binding_count: int,
    ) -> bool:
        return (
            binding_count > 1
            or ("." in self.module_name and not self.follows_move(bound_name))
            or import_graph.unique_source_file_for_module_name(self.module_name)
            is not None
        )

    def _alias_source_names(self) -> tuple[str, str]:
        return (self.module_name, self.module_name.partition(".")[0])

    def _render_source_for_alias(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        importing_file_path: str,
        scope: ModuleImportScope,
        alias: ast.alias,
    ) -> str:
        del import_graph, importing_file_path
        return RequestedImportStatement(
            ast.Import(names=[alias]),
            scope=scope,
        ).one_name_source


@dataclass(frozen=True)
class FromModuleImportBindingIdentity(ModuleImportBindingIdentity):
    """Canonical identity and destination rendering for from-import bindings."""

    member_name: str

    @property
    def imported_name(self) -> str:
        return self.member_name

    def imports_module(self, target_module_name: str) -> bool:
        return (
            super().imports_module(target_module_name)
            or f"{self.module_name}.{self.member_name}" == target_module_name
        )

    def may_have_import_side_effects(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        bound_name: str,
        binding_count: int,
    ) -> bool:
        del bound_name, binding_count
        return (
            import_graph.unique_source_file_for_module_name(
                f"{self.module_name}.{self.member_name}"
            )
            is not None
        )

    def read_homes(
        self,
        moved_modules: Mapping[str, str],
        declaring_module: Callable[[str, str], str | None],
    ) -> Mapping[str, str]:
        """A name a moved module only re-binds is read from the module declaring it
        (`declaring_module(module, name)`), at that module's new home if it moves too:
        the move leaves an unread re-binding behind, so the new home lacks it."""

        if self.module_name not in moved_modules:
            return moved_modules
        owner = declaring_module(self.module_name, self.member_name)
        if owner is None or owner == self.module_name:
            return moved_modules
        return {**moved_modules, self.module_name: moved_modules.get(owner, owner)}

    def moved(
        self, moved_modules: Mapping[str, str], bound_name: str
    ) -> FromModuleImportBindingIdentity:
        """`from pkg.a import Name` follows `pkg.a` to its new home; `from pkg import a`,
        where `a` is itself a moved module, imports `a`'s new home from its new parent
        package (bound as before, `source_for` aliases a renamed leaf)."""
        del bound_name
        peer = moved_modules.get(f"{self.module_name}.{self.member_name}")
        if peer is not None:
            parent, _, leaf = peer.rpartition(".")
            return replace(self, module_name=parent, member_name=leaf)
        return replace(
            self, module_name=moved_modules.get(self.module_name, self.module_name)
        )

    def is_destination_declaration(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        destination_path: str,
        bound_name: str,
    ) -> bool:
        return (
            self.imported_name == bound_name
            and self.module_name
            == import_graph.module_name_for_file_path(destination_path)
        )

    def _alias_source_names(self) -> tuple[str, str]:
        return (self.imported_name, self.imported_name)

    def _render_source_for_alias(
        self,
        import_graph: SourceModuleImportGraph,
        *,
        importing_file_path: str,
        scope: ModuleImportScope,
        alias: ast.alias,
    ) -> str:
        imported_file = import_graph.unique_source_file_for_module_name(
            self.module_name
        )
        module_reference = self.module_name
        if imported_file is not None:
            module_reference = scope.required_module_reference(
                import_graph,
                importing_file_path=importing_file_path,
                imported_file_path=imported_file.file_path,
                imported_name=self.imported_name,
            )
        return ImportFromSource(
            module_name=module_reference,
            aliases=(alias,),
            layout=ImportLayout.fitted(importing_file_path),
        ).source
