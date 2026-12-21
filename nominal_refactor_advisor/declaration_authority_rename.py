"""Repository proof for renaming one top-level declaration authority."""

from __future__ import annotations

import ast
import io
import re
import tokenize
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from functools import cached_property
from typing import ClassVar, Self

from nominal_refactor_advisor.binding_proofs import RepositoryModuleBindingProof
from nominal_refactor_advisor.lexical_bindings import (
    ImportAlias,
    ImportBoundNameProjection,
    ImportSeparatingScopeBindingCollector,
)
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.annotation_semantics import StringizedAnnotationSurface
from nominal_refactor_advisor.ast_tools import (
    ModuleAnnotationEvaluationMode,
    ParsedModule,
    ParsedModuleFact,
)
from nominal_refactor_advisor.class_index import (
    ModuleNominalBindingAuthority,
    module_star_import_origins,
    nominal_reference_root,
)
from nominal_refactor_advisor.codemod_module_declarations import (
    SourceTopLevelDeclaration,
    SourceTopLevelDeclarationIndex,
)
from nominal_refactor_advisor.codemod_source_edits import (
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declaration_dependencies import (
    ModuleLexicalDependencyProjection,
    ModuleNameReferenceSurface,
)
from nominal_refactor_advisor.public_exports import (
    ModulePublicExportSourceAuthority,
    PublicExportNameReference,
    module_public_export_contract,
)
from nominal_refactor_advisor.source_index import AstTargetDigest
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


_QUALIFIED_ENTRY_POINT_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


def _module_imports_module(parsed_module: ParsedModule, target_module_name: str) -> bool:
    """Whether `parsed_module` statically imports `target_module_name` (including
    `from pkg import mod` or relative `from . import mod`)."""

    if not target_module_name:
        return False
    syntax_index = parsed_module.syntax_index
    import_stmts: list[ast.Import | ast.ImportFrom] = [
        stmt for _, stmt in syntax_index.indexed_nodes_of_type(ast.Import)
    ]
    import_stmts.extend(
        stmt for _, stmt in syntax_index.indexed_nodes_of_type(ast.ImportFrom)
    )
    for stmt in import_stmts:
        for _, qualified in ImportBoundNameProjection(stmt).qualified_origins(
            parsed_module.module_path_identity
        ):
            if qualified == target_module_name:
                return True
    return False


def _is_symbol_string_surface(
    value: str,
    target_name: str,
    name_pattern: re.Pattern[str],
) -> bool:
    """Whether a string literal is a plausible Python symbol, qualname, or type
    expression naming `target_name` rather than unrelated prose."""

    stripped = value.strip()
    if not stripped or not name_pattern.search(stripped):
        return False
    if stripped == target_name:
        return True
    if ":" in stripped and _QUALIFIED_ENTRY_POINT_RE.fullmatch(stripped):
        return True
    try:
        ast.parse(stripped, mode="eval")
    except SyntaxError:
        return False
    return True


def _trimmed_surface_excerpt(text: str, *, limit: int = 120) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


@dataclass(frozen=True)
class _ModuleDynamicNameSurfaceIndex(ParsedModuleFact):
    """Lightweight per-module text, string-literal, lexical-scope, star-import,
    and lazy comment summary so rename/redirect proofs avoid building a full
    ``ModuleNodeIndex`` on non-reaching modules or re-walking/re-tokenizing per
    target."""

    source: str
    identifier_text: str
    has_star_import: bool
    str_constants: tuple[ast.Constant, ...]
    non_source_strings: tuple[ast.Constant, ...]
    non_source_strings_joined: str
    global_nonlocal_names: frozenset[str]

    @cached_property
    def comment_text(self) -> str:
        if "#" not in self.source:
            return ""
        return "\n".join(
            token.string
            for token in tokenize.generate_tokens(io.StringIO(self.source).readline)
            if token.type == tokenize.COMMENT
        )

    def format_comment_surface_error(
        self,
        file_path: str,
        target_name: str,
        name_pattern: re.Pattern[str],
        *,
        limit: int = 3,
    ) -> str:
        first_line: int | None = None
        excerpts: list[str] = []
        total_matches = 0
        for token in tokenize.generate_tokens(io.StringIO(self.source).readline):
            if token.type != tokenize.COMMENT:
                continue
            if target_name not in token.string or not name_pattern.search(token.string):
                continue
            start_line, _ = token.start
            if first_line is None:
                first_line = start_line
            total_matches += 1
            if len(excerpts) < limit:
                excerpts.append(f"L{start_line}: {_trimmed_surface_excerpt(token.string)!r}")
        location = f"{file_path}:{first_line}" if first_line is not None else file_path
        extra = f" (+{total_matches - len(excerpts)} more)" if total_matches > len(excerpts) else ""
        detail = f" ({', '.join(excerpts)}{extra})" if excerpts else ""
        return (
            f"{location}: declaration authority {target_name!r} has a comment name surface"
            f"{detail}. Update or remove the comment mention and re-run."
        )

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> _ModuleDynamicNameSurfaceIndex:
        source = parsed_module.source
        identifier_text = (
            source if source.isascii() else unicodedata.normalize("NFKC", source)
        )
        syntax_index = parsed_module.syntax_index
        has_star_import = any(
            alias.name == "*"
            for _, node in syntax_index.indexed_nodes_of_type(ast.ImportFrom)
            for alias in node.names
        )
        str_constants: list[ast.Constant] = []
        non_source: list[ast.Constant] = []
        for _, node in syntax_index.indexed_nodes_of_type(ast.Constant):
            value = node.value
            if isinstance(value, str):
                str_constants.append(node)
                if value not in identifier_text:
                    non_source.append(node)
        global_nonlocal_names: set[str] = set()
        for _, node in syntax_index.indexed_nodes_of_type(ast.Global):
            global_nonlocal_names.update(node.names)
        for _, node in syntax_index.indexed_nodes_of_type(ast.Nonlocal):
            global_nonlocal_names.update(node.names)
        return cls(
            source=source,
            identifier_text=identifier_text,
            has_star_import=has_star_import,
            str_constants=tuple(str_constants),
            non_source_strings=tuple(non_source),
            non_source_strings_joined="\0".join(
                str(node.value) for node in non_source
            ),
            global_nonlocal_names=frozenset(global_nonlocal_names),
        )


@dataclass(frozen=True)
class TopLevelBindingRenameTarget:
    """One exact top-level binding selected for repository-wide renaming."""

    source_module: ParsedModule
    declaration: SourceTopLevelDeclaration

    @classmethod
    def require(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        target: AstTargetDigest,
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        new_name: str,
    ) -> TopLevelBindingRenameTarget:
        if target.qualname != target.name:
            raise ValueError("Declaration rename requires a top-level target")
        rename_target = cls.require_binding(
            parsed_modules,
            source_path=target.file_path,
            binding_name=target.name,
            new_name=new_name,
        )
        if rename_target.declaration.node is not node:
            raise ValueError("Declaration rename target is not one exact binding")
        return rename_target

    @classmethod
    def require_binding(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        *,
        source_path: str,
        binding_name: str,
        new_name: str,
    ) -> TopLevelBindingRenameTarget:
        source_module, declaration_index = cls._located(parsed_modules, source_path)
        if binding_name == new_name:
            raise ValueError("Declaration rename requires a distinct name")
        if new_name in declaration_index.binding_statements_by_name:
            raise ValueError(f"Replacement name {new_name!r} is already bound")
        return cls._exported(source_module, declaration_index, binding_name)

    @classmethod
    def require_redirect(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        target: AstTargetDigest,
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        bound_name: str,
    ) -> TopLevelBindingRenameTarget:
        """The declaration a redirect deletes: its consumers read `bound_name`,
        which its module already binds or which resolves, unshadowed, to a builtin."""

        if target.qualname != target.name:
            raise ValueError("Declaration redirect requires a top-level target")
        source_module, declaration_index = cls._located(parsed_modules, target.file_path)
        if bound_name == target.name:
            raise ValueError("Declaration redirect requires a distinct name")
        if bound_name not in declaration_index.binding_statements_by_name and not (
            ModuleNominalBindingAuthority(source_module)
            .snapshot_before()
            .resolves_unshadowed_builtin(bound_name)
        ):
            raise ValueError(
                f"Redirect name {bound_name!r} needs a binding: the module binds no "
                "such name at the top level and it is no unshadowed builtin"
            )
        redirected = cls._exported(source_module, declaration_index, target.name)
        if redirected.declaration.node is not node:
            raise ValueError("Declaration redirect target is not one exact binding")
        return redirected

    @staticmethod
    def _located(
        parsed_modules: tuple[ParsedModule, ...], source_path: str
    ) -> tuple[ParsedModule, SourceTopLevelDeclarationIndex]:
        modules_by_path = {module.file_path: module for module in parsed_modules}
        if len(modules_by_path) != len(parsed_modules):
            raise ValueError("Declaration rename requires unique source modules")
        source_module = modules_by_path.get(source_path)
        if source_module is None:
            raise ValueError(f"Source module {source_path!r} is unavailable")
        return source_module, source_module.fact(SourceTopLevelDeclarationIndex)

    @classmethod
    def _exported(
        cls,
        source_module: ParsedModule,
        declaration_index: SourceTopLevelDeclarationIndex,
        binding_name: str,
    ) -> TopLevelBindingRenameTarget:
        declaration = declaration_index.required_declaration(binding_name)
        if (
            module_public_export_contract(source_module)
            .exposure_for(binding_name)
            .introduces_uncertainty
        ):
            raise NeedsInput(
                "Declaration export policy is unresolved",
                NeededInput.PROOF,
            )
        return cls(source_module, declaration)

    @property
    def self_binding_owner(self) -> ast.ClassDef | None:
        node = self.declaration.node
        return node if isinstance(node, ast.ClassDef) else None


@dataclass(frozen=True)
class DeclarationAuthorityImportReference:
    """One direct import of the renamed authority."""

    importing_module: ParsedModule
    imported_module_name: str
    statement: ast.ImportFrom
    alias: ast.alias

    @classmethod
    def for_name(
        cls,
        module: ParsedModule,
        imported_name: str,
    ) -> tuple[DeclarationAuthorityImportReference, ...]:
        if (
            imported_name.isascii()
            and module.source.isascii()
            and imported_name not in module.source
        ):
            return ()
        return tuple(
            cls(module, imported_module_name, statement, alias)
            for statement in module.module.body
            if isinstance(statement, ast.ImportFrom)
            if (
                imported_module_name := module.module_path_identity.resolve_import_from_module(
                    imported_module=statement.module,
                    level=statement.level,
                )
            )
            is not None
            for alias in statement.names
            if alias.name == imported_name
        )

    @property
    def local_name(self) -> str:
        return ImportBoundNameProjection(self.statement).alias_bound_name(self.alias)

    @property
    def changes_local_binding(self) -> bool:
        return self.local_name == self.alias.name

    def renamed_source(self, new_name: str) -> str:
        return ImportAlias.from_alias(self.alias).renamed(new_name).source


@dataclass(frozen=True)
class DeclarationAuthorityRenameBindingClosure(RepositoryModuleBindingProof):
    """Repository bindings and the import closure changed by one declaration rename."""

    target: TopLevelBindingRenameTarget

    @cached_property
    def _imports_by_module(
        self,
    ) -> dict[str, tuple[DeclarationAuthorityImportReference, ...]]:
        return {
            module.file_path: DeclarationAuthorityImportReference.for_name(
                module, self.target.declaration.name
            )
            for module in self.modules
        }

    @cached_property
    def renamed_module_names(self) -> frozenset[str]:
        consumers_by_origin: dict[str, list[DeclarationAuthorityImportReference]] = (
            defaultdict(list)
        )
        for references in self._imports_by_module.values():
            for reference in references:
                consumers_by_origin[reference.imported_module_name].append(reference)

        renamed_module_names = {self.target.source_module.module_name}
        pending_module_names = deque((self.target.source_module.module_name,))
        while pending_module_names:
            origin_module_name = pending_module_names.popleft()
            if not self.contains_module(origin_module_name):
                raise NeedsInput(
                    f"Declaration rename reaches ambiguous module identity {origin_module_name!r}",
                    NeededInput.PROOF,
                )
            for reference in consumers_by_origin[origin_module_name]:
                importing_module_name = reference.importing_module.module_name
                if (
                    not reference.changes_local_binding
                    or importing_module_name in renamed_module_names
                ):
                    continue
                renamed_module_names.add(importing_module_name)
                pending_module_names.append(importing_module_name)
        return frozenset(renamed_module_names)

    @cached_property
    def renamed_symbols(self) -> frozenset[str]:
        return frozenset(
            f"{module_name}.{self.target.declaration.name}"
            for module_name in self.renamed_module_names
        )

    def imports_for(
        self,
        module: ParsedModule,
    ) -> tuple[DeclarationAuthorityImportReference, ...]:
        renamed_module_names = self.renamed_module_names
        # Resolving the repository closure can evict this module's AST. Bind the
        # consumer proof to its current tree, not aliases cached before eviction.
        return tuple(
            reference
            for reference in DeclarationAuthorityImportReference.for_name(
                module, self.target.declaration.name
            )
            if reference.imported_module_name in renamed_module_names
        )


@dataclass(frozen=True)
class DeclarationAuthorityModuleReferenceProof:
    """Binding-derived reference proof for one repository module."""

    target: TopLevelBindingRenameTarget
    binding_closure: DeclarationAuthorityRenameBindingClosure
    binding_authority: ModuleNominalBindingAuthority
    lexical_dependencies: ModuleLexicalDependencyProjection
    annotation_mode: type[ModuleAnnotationEvaluationMode]

    @cached_property
    def final_binding_is_renamed(self) -> bool:
        binding = self.binding_authority.snapshot_before().binding_for(
            self.target.declaration.name
        )
        return (
            binding is not None
            and binding.qualified_name in self.binding_closure.renamed_symbols
        )

    def proves_direct_surface_binding(
        self,
        surface: ModuleNameReferenceSurface,
    ) -> bool:
        return (
            self.binding_authority.qualified_name_at(
                surface.reference,
                line=surface.binding_snapshot_line,
            )
            in self.binding_closure.renamed_symbols
        )

    def proves_direct_reference(self, surface: ModuleNameReferenceSurface) -> bool:
        proved = self.proves_direct_surface_binding(surface) or (
            surface.use.is_direct_annotation
            and not self.annotation_mode.annotations_execute_at_declaration
            and self.final_binding_is_renamed
            and surface.resolves_module_name(
                self.target.declaration.name,
                self.target.self_binding_owner,
            )
        )
        if proved:
            surface.resolution.require_known(surface.reference.id)
        return proved

    def proves_qualified_reference(
        self,
        reference: ast.Attribute,
        root_surface: ModuleNameReferenceSurface,
    ) -> bool:
        proved = (
            self.binding_authority.qualified_name_at(
                reference,
                line=root_surface.use.binding_phase(
                    root_surface.binding_phase,
                    eager_annotations=self.annotation_mode.annotations_execute_at_declaration,
                ).snapshot_line_for(root_surface.reference),
            )
            in self.binding_closure.renamed_symbols
        )
        if proved:
            root_surface.resolution.require_known(root_surface.reference.id)
        return proved

    def proves_stringized_annotation(
        self,
        surface: StringizedAnnotationSurface,
    ) -> bool:
        return (
            self.final_binding_is_renamed
            and surface.reference_count(self.target.declaration.name) > 0
            and surface.resolves_module_name(
                self.target.declaration.name,
                self.target.self_binding_owner,
            )
        )

    def require_complete_eager_annotations(self) -> None:
        return self.annotation_mode.require_complete_eager_annotations(self)

    def require_resolved_eager_annotation_references(self) -> None:
        for surface in self.lexical_dependencies.direct_annotation_name_surfaces:
            reference = surface.reference
            if (
                reference.id != self.target.declaration.name
                or not self.final_binding_is_renamed
                or self.proves_direct_surface_binding(surface)
                or not surface.resolves_module_name(
                    self.target.declaration.name,
                    self.target.self_binding_owner,
                )
                or self.binding_authority.snapshot_before(
                    surface.binding_snapshot_line
                ).resolves_unshadowed_builtin(reference.id)
            ):
                continue
            raise ValueError(
                f"Declaration authority {self.target.declaration.name!r} has an unresolved "
                "eager annotation reference"
            )


def function_imported_read_qualified_names(module: ParsedModule, reference: ast.Attribute) -> tuple[tuple[str, ...], bool]:
    """Every qualified name the read can be, and whether the function binds the
        root only by that one import, so the name is certain."""

    root = nominal_reference_root(reference)
    chain = ExpressionReference.decoded(reference).attribute_chain
    if root is None or chain is None:
        return (), False
    parents = module.fact(ModuleNodeIndex).parents
    ancestors: list[ast.AST] = [reference]
    while (parent := parents.get(ancestors[-1])) is not None:
        ancestors.append(parent)
    for function in FunctionDefinition.within(ancestors):
        collector = ImportSeparatingScopeBindingCollector()
        collector.visit(function.args)
        for statement in function.body:
            collector.visit(statement)
        imports = [
            statement
            for statement in collector.imports
            if root.id in ImportBoundNameProjection(statement).names()
        ]
        if not imports and root.id not in collector.bound_names:
            continue
        names = tuple(
            ".".join((qualified, *chain[1:]))
            for statement in imports
            for bound, qualified in ImportBoundNameProjection(statement).qualified_origins(
                module.module_path_identity
            )
            if bound == root.id
        )
        return names, len(imports) == 1 and root.id not in collector.bound_names
    return (), False


@dataclass(frozen=True)
class DeclarationAuthorityModuleRenameProof:
    """Exact rename surfaces proved inside one repository module."""

    module: ParsedModule
    declaration: SourceTopLevelDeclaration | None
    imports: tuple[DeclarationAuthorityImportReference, ...]
    public_exports: tuple[PublicExportNameReference, ...]
    stable_public_exports: tuple[PublicExportNameReference, ...]
    direct_references: tuple[ast.Name, ...]
    qualified_references: tuple[ast.Attribute, ...]
    annotation_references: tuple[StringizedAnnotationSurface, ...]

    def record_consumer_path(self, consumer_paths: set[str]) -> None:
        surfaces = (
            self.declaration,
            self.imports,
            self.public_exports,
            self.stable_public_exports,
            self.direct_references,
            self.qualified_references,
            self.annotation_references,
        )
        if any(surfaces):
            consumer_paths.add(self.module.file_path)

    @classmethod
    def require(
        cls,
        module: ParsedModule,
        new_name: str,
        binding_closure: DeclarationAuthorityRenameBindingClosure,
    ) -> Self:
        target = binding_closure.target
        imports = binding_closure.imports_for(module)
        cls._require_supported_import_surfaces(
            module,
            target,
            imports,
            binding_closure,
        )
        cls._require_import_binding_collisions_absent(
            module,
            target,
            new_name,
            imports,
        )
        lexical_dependencies = ModuleLexicalDependencyProjection.from_module(
            module.module
        )
        public_export_source = ModulePublicExportSourceAuthority.from_module(
            module.module
        )
        target_name = target.declaration.name
        target_file_path = target.source_module.file_path
        named_public_exports = (
            ()
            if public_export_source is None
            else public_export_source.name_references(target_name)
        )
        renames_local_binding = module.file_path == target_file_path or any(
            reference.changes_local_binding for reference in imports
        )
        public_exports = named_public_exports if renames_local_binding else ()
        stable_public_exports = (
            ()
            if renames_local_binding
            or target_name
            not in module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name
            else named_public_exports
        )
        binding_authority = ModuleNominalBindingAuthority(
            module,
            declared_assignment_authority_names=(
                target.declaration.assigned_binding_names
                if module.file_path == target_file_path
                else frozenset()
            ),
        )
        reference_proof = DeclarationAuthorityModuleReferenceProof(
            target=target,
            binding_closure=binding_closure,
            binding_authority=binding_authority,
            lexical_dependencies=lexical_dependencies,
            annotation_mode=ModuleAnnotationEvaluationMode.from_module(module.module),
        )
        reference_proof.require_complete_eager_annotations()
        direct_references = tuple(
            surface.reference
            for surface in lexical_dependencies.external_surfaces_named(target_name)
            if reference_proof.proves_direct_reference(surface)
        )
        external_surfaces_by_reference_id = {
            id(surface.reference): surface
            for surface in lexical_dependencies.direct_name_surfaces
        }
        qualified_candidates = tuple(
            (node, root_surface)
            for node in ast.walk(module.module)
            if isinstance(node, ast.Attribute)
            if node.attr == target_name
            if (root_reference := nominal_reference_root(node)) is not None
            if (
                root_surface := external_surfaces_by_reference_id.get(
                    id(root_reference)
                )
            )
            is not None
        )
        annotation_references = tuple(
            surface
            for surface in lexical_dependencies.stringized_annotations
            if reference_proof.proves_stringized_annotation(surface)
        )
        function_imported_references = cls._function_imported_references(
            module, target_name, binding_closure, frozenset(id(node) for node, _ in qualified_candidates)
        )
        cls._require_no_affected_star_imports(
            module,
            target,
            new_name,
            binding_closure,
        )
        return cls(
            module=module,
            declaration=(
                target.declaration if module.file_path == target_file_path else None
            ),
            imports=imports,
            public_exports=public_exports,
            stable_public_exports=stable_public_exports,
            direct_references=direct_references,
            qualified_references=tuple(
                node
                for node, root_surface in qualified_candidates
                if reference_proof.proves_qualified_reference(node, root_surface)
            )
            + function_imported_references,
            annotation_references=annotation_references,
        )

    @staticmethod
    def _function_imported_references(
        module: ParsedModule,
        target_name: str,
        binding_closure: DeclarationAuthorityRenameBindingClosure,
        module_level_ids: frozenset[int],
    ) -> tuple[ast.Attribute, ...]:
        """The `m.Name` reads whose root a function binds by importing a renamed module;
        one whose function also rebinds the root needs input."""

        found: list[ast.Attribute] = []
        for node in module.fact(ModuleNodeIndex).attributes_by_attr.get(target_name, ()):
            if id(node) in module_level_ids:
                continue
            names, certain = function_imported_read_qualified_names(module, node)
            if not any(name in binding_closure.renamed_symbols for name in names):
                continue
            if not certain:
                raise ValueError(
                    f"{module.file_path}:{node.lineno} reads {target_name!r} through a name its "
                    "function binds by an import and rebinds; renaming it needs that name bound once"
                )
            found.append(node)
        return tuple(found)

    @staticmethod
    def _require_supported_import_surfaces(
        module: ParsedModule,
        target: TopLevelBindingRenameTarget,
        imports: tuple[DeclarationAuthorityImportReference, ...],
        binding_closure: DeclarationAuthorityRenameBindingClosure,
    ) -> None:
        supported_alias_ids = frozenset(id(reference.alias) for reference in imports)
        unsupported_imports = sorted(
            (
                alias
                for statement in ast.walk(module.module)
                if isinstance(statement, ast.ImportFrom)
                if module.module_path_identity.resolve_import_from_module(
                    imported_module=statement.module,
                    level=statement.level,
                )
                in binding_closure.renamed_module_names
                for alias in statement.names
                if alias.name == target.declaration.name
                if id(alias) not in supported_alias_ids
            ),
            key=lambda alias: (alias.lineno, alias.col_offset),
        )
        if unsupported_imports:
            sites = ", ".join(
                f"{module.file_path}:{alias.lineno}" for alias in unsupported_imports
            )
            raise ValueError(
                f"Declaration authority {target.declaration.name!r} has a nested import consumer at {sites}"
            )

    @staticmethod
    def _require_no_affected_star_imports(
        module: ParsedModule,
        target: TopLevelBindingRenameTarget,
        new_name: str,
        binding_closure: DeclarationAuthorityRenameBindingClosure,
    ) -> None:
        target_name = target.declaration.name
        for origin in module_star_import_origins(module):
            if not origin.within(binding_closure.renamed_module_names):
                continue
            exposures = tuple(
                origin.exposure_in(binding_closure, name)
                for name in (target_name, new_name)
            )
            if any(exposure.introduces_uncertainty for exposure in exposures):
                raise ValueError(
                    f"Declaration authority {target_name!r} has an unresolved "
                    "star-import boundary"
                )
            if any(exposure.proves_public_exposure for exposure in exposures):
                raise ValueError(
                    f"Declaration authority {target_name!r} has an affected "
                    "star-import boundary"
                )

    @staticmethod
    def _require_import_binding_collisions_absent(
        module: ParsedModule,
        target: TopLevelBindingRenameTarget,
        new_name: str,
        imports: tuple[DeclarationAuthorityImportReference, ...],
    ) -> None:
        changing_imports = tuple(
            reference for reference in imports if reference.changes_local_binding
        )
        if not changing_imports:
            return
        target_name = target.declaration.name
        declaration_index = module.fact(SourceTopLevelDeclarationIndex)
        old_name_bindings = declaration_index.binding_statements_by_name.get(
            target_name,
            (),
        )
        import_statements = tuple(
            dict.fromkeys(reference.statement for reference in changing_imports)
        )
        if old_name_bindings != import_statements:
            raise ValueError(f"Imported declaration binding {target_name!r} is rebound")
        if new_name in declaration_index.binding_statements_by_name:
            raise ValueError(
                f"Replacement name {new_name!r} collides in {module.file_path!r}"
            )
        if (
            module_public_export_contract(module)
            .exposure_for(target_name)
            .introduces_uncertainty
        ):
            raise ValueError(
                f"Imported declaration binding {target_name!r} has unresolved "
                "export policy"
            )

    def source_replacements(
        self,
        *,
        old_name: str,
        new_name: str,
    ) -> tuple[SourceTextSpanReplacement, ...]:
        geometry = SourceTextGeometry(self.module.source)
        declaration_replacements = (
            ()
            if self.declaration is None
            else (
                self._declaration_replacement(
                    self.declaration,
                    new_name,
                ),
            )
        )
        import_replacements = tuple(
            self._import_replacement(geometry, reference, new_name)
            for reference in self.imports
        )
        public_export_replacements = tuple(
            self._public_export_replacement(geometry, reference, new_name)
            for reference in self.public_exports
        )
        direct_replacements = tuple(
            self._name_replacement(
                geometry.required_node_offsets(reference),
                new_name,
            )
            for reference in self.direct_references
        )
        qualified_replacements = tuple(
            self._name_replacement(
                self._qualified_name_offsets(geometry, reference),
                new_name,
            )
            for reference in self.qualified_references
        )
        annotation_replacements = tuple(
            self._annotation_replacement(
                geometry,
                reference,
                old_name=old_name,
                new_name=new_name,
            )
            for reference in self.annotation_references
        )
        return (
            *declaration_replacements,
            *import_replacements,
            *public_export_replacements,
            *direct_replacements,
            *qualified_replacements,
            *annotation_replacements,
        )

    def _declaration_replacement(
        self,
        declaration: SourceTopLevelDeclaration,
        new_name: str,
    ) -> SourceTextSpanReplacement:
        span = declaration.name_span(self.module.source)
        return self._name_replacement(
            (span.start_offset, span.end_offset),
            new_name,
        )

    @staticmethod
    def _import_replacement(
        geometry: SourceTextGeometry,
        reference: DeclarationAuthorityImportReference,
        new_name: str,
    ) -> SourceTextSpanReplacement:
        start_offset, end_offset = geometry.required_node_offsets(reference.alias)
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start_offset,
            end_offset=end_offset,
            replacement_source=reference.renamed_source(new_name),
        )

    @staticmethod
    def _public_export_replacement(
        geometry: SourceTextGeometry,
        reference: PublicExportNameReference,
        new_name: str,
    ) -> SourceTextSpanReplacement:
        start_offset, end_offset = geometry.required_node_offsets(reference.literal)
        literal_source = geometry.source[start_offset:end_offset]
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start_offset,
            end_offset=end_offset,
            replacement_source=reference.renamed_source(literal_source, new_name),
        )

    @staticmethod
    def _name_replacement(
        offsets: tuple[int, int],
        new_name: str,
    ) -> SourceTextSpanReplacement:
        start_offset, end_offset = offsets
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start_offset,
            end_offset=end_offset,
            replacement_source=new_name,
        )

    @staticmethod
    def _annotation_replacement(
        geometry: SourceTextGeometry,
        reference: StringizedAnnotationSurface,
        *,
        old_name: str,
        new_name: str,
    ) -> SourceTextSpanReplacement:
        start_offset, end_offset = geometry.required_node_offsets(reference.literal)
        literal_source = geometry.source[start_offset:end_offset]
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start_offset,
            end_offset=end_offset,
            replacement_source=reference.renamed_source(
                literal_source,
                old_name=old_name,
                new_name=new_name,
            ),
        )

    def qualified_reference_offsets(
        self, geometry: SourceTextGeometry, reference: ast.Attribute
    ) -> tuple[int, int]:
        """The span a redirect writes the new name over: the declaration's name token."""

        return self._qualified_name_offsets(geometry, reference)

    @staticmethod
    def _qualified_name_offsets(
        geometry: SourceTextGeometry,
        reference: ast.Attribute,
    ) -> tuple[int, int]:
        _start_offset, end_offset = geometry.required_node_offsets(reference)
        start_offset = end_offset - len(reference.attr)
        if geometry.source[start_offset:end_offset] != reference.attr:
            raise ValueError(
                f"Cannot resolve qualified declaration name token {reference.attr!r}"
            )
        return start_offset, end_offset


@dataclass(frozen=True)
class DeclarationAuthorityModuleRedirectProof(DeclarationAuthorityModuleRenameProof):
    """Rename surfaces of one module for a declaration deleted in favour of a
    name its own module already binds.

    A consumer that already binds that name to the same object drops its
    import of the deleted declaration instead of renaming it; a consumer that
    binds the name to anything else is a collision.
    """

    redirected_imports_are_removed: bool = False
    """Whether this consumer already binds the redirect name, so its imports of
    the deleted declaration are removed rather than renamed."""

    @classmethod
    def require(
        cls,
        module: ParsedModule,
        new_name: str,
        binding_closure: DeclarationAuthorityRenameBindingClosure,
    ) -> Self:
        proof = super().require(module, new_name, binding_closure)
        return replace(
            proof,
            redirected_imports_are_removed=module.file_path
            != binding_closure.target.source_module.file_path
            and new_name
            in module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name,
        )

    @staticmethod
    def _require_import_binding_collisions_absent(
        module: ParsedModule,
        target: TopLevelBindingRenameTarget,
        new_name: str,
        imports: tuple[DeclarationAuthorityImportReference, ...],
    ) -> None:
        bound = module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name
        if new_name not in bound:
            DeclarationAuthorityModuleRenameProof._require_import_binding_collisions_absent(
                module, target, new_name, imports
            )
            return
        if not imports:
            return
        expected = (
            ModuleNominalBindingAuthority(target.source_module)
            .snapshot_before()
            .binding_for(new_name)
        )
        found = ModuleNominalBindingAuthority(module).snapshot_before().binding_for(new_name)
        if expected is None or found is None or found.qualified_name != expected.qualified_name:
            raise ValueError(
                f"Redirect name {new_name!r} binds another object in {module.file_path!r}"
            )


@dataclass(frozen=True)
class DeclarationAuthorityModuleBuiltinRedirectProof(DeclarationAuthorityModuleRedirectProof):
    """Rename surfaces of one module for a declaration deleted in favour of a builtin.

    The builtin needs no import: a consumer drops its imports of the deleted
    declaration, and a qualified read `module.Deleted` becomes the bare builtin
    name. Every read must then resolve to the builtin: the module binds no such
    name, and no enclosing scope at the read binds it either.
    """

    @classmethod
    def require(
        cls,
        module: ParsedModule,
        new_name: str,
        binding_closure: DeclarationAuthorityRenameBindingClosure,
    ) -> Self:
        proof = super().require(module, new_name, binding_closure)
        if not (
            ModuleNominalBindingAuthority(module)
            .snapshot_before()
            .resolves_unshadowed_builtin(new_name)
        ):
            raise ValueError(
                f"{module.file_path} binds {new_name!r} itself; the redirect needs "
                "its reads there to resolve to the builtin"
            )
        index = module.fact(ModuleNodeIndex)
        for reference in (*proof.direct_references, *proof.qualified_references):
            if index.binding_scope(reference, new_name) is not None:
                raise ValueError(
                    f"{module.file_path}:{reference.lineno} sits in a scope that binds "
                    f"{new_name!r}; the redirect needs the builtin there"
                )
        return replace(
            proof,
            redirected_imports_are_removed=module.file_path
            != binding_closure.target.source_module.file_path,
        )

    def qualified_reference_offsets(
        self, geometry: SourceTextGeometry, reference: ast.Attribute
    ) -> tuple[int, int]:
        """`module.Deleted` becomes the bare builtin name: the whole read."""

        return geometry.required_node_offsets(reference)


@dataclass(frozen=True)
class DeclarationAuthorityRenameProof:
    """Closed repository proof for one top-level declaration-authority rename."""

    module_proof_type: ClassVar[type[DeclarationAuthorityModuleRenameProof]] = (
        DeclarationAuthorityModuleRenameProof
    )
    binding_closure: DeclarationAuthorityRenameBindingClosure
    modules: tuple[DeclarationAuthorityModuleRenameProof, ...]

    target = AliasProperty[TopLevelBindingRenameTarget]('binding_closure.target')

    @classmethod
    def require(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        target: AstTargetDigest,
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        new_name: str,
    ) -> DeclarationAuthorityRenameProof:
        rename_target = TopLevelBindingRenameTarget.require(
            parsed_modules,
            target,
            node,
            new_name=new_name,
        )
        return cls._from_target(parsed_modules, rename_target, new_name=new_name)

    @classmethod
    def require_binding(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        *,
        source_path: str,
        binding_name: str,
        new_name: str,
    ) -> DeclarationAuthorityRenameProof:
        rename_target = TopLevelBindingRenameTarget.require_binding(
            parsed_modules,
            source_path=source_path,
            binding_name=binding_name,
            new_name=new_name,
        )
        return cls._from_target(parsed_modules, rename_target, new_name=new_name)

    @classmethod
    def _from_target(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        rename_target: TopLevelBindingRenameTarget,
        *,
        new_name: str,
    ) -> DeclarationAuthorityRenameProof:
        binding_closure = DeclarationAuthorityRenameBindingClosure(
            parsed_modules,
            rename_target,
        )
        modules = tuple(
            cls.module_proof_type.require(
                module,
                new_name,
                binding_closure,
            )
            for module in parsed_modules
            if cls._reaches(module, rename_target, binding_closure)
        )
        cls._require_no_dynamic_name_surfaces(
            parsed_modules,
            rename_target,
            modules,
        )
        return cls(binding_closure=binding_closure, modules=modules)

    @staticmethod
    def _reaches(
        module: ParsedModule,
        target: TopLevelBindingRenameTarget,
        binding_closure: DeclarationAuthorityRenameBindingClosure,
    ) -> bool:
        """Whether a module's rename proof can hold anything. Every surface it
        reads (a reference, a qualified read, an annotation, an export, an
        import the proof refuses) names the target in the module's text; a
        module the closure gives an import of the target, or that star-imports,
        binds it without naming it. Any other module's proof is empty and
        refuses nothing, so it is not built."""

        surface = module.fact(_ModuleDynamicNameSurfaceIndex)
        return (
            target.declaration.name in surface.identifier_text
            or surface.has_star_import
            or bool(binding_closure.imports_for(module))
        )

    @staticmethod
    def _require_no_dynamic_name_surfaces(
        parsed_modules: tuple[ParsedModule, ...],
        target: TopLevelBindingRenameTarget,
        modules: tuple[DeclarationAuthorityModuleRenameProof, ...],
    ) -> None:
        target_name = target.declaration.name
        name_pattern = re.compile(rf"(?<![\w]){re.escape(target_name)}(?![\w])")
        annotation_literal_ids = frozenset(
            id(reference.literal)
            for module in modules
            for reference in module.annotation_references
        )
        public_export_literal_ids = frozenset(
            id(reference.literal)
            for module in modules
            for reference in (*module.public_exports, *module.stable_public_exports)
        )
        consumer_module_paths: set[str] = {target.source_module.file_path}
        for module in modules:
            module.record_consumer_path(consumer_module_paths)
        target_module_name = target.source_module.module_name
        for parsed_module in parsed_modules:
            surface = parsed_module.fact(_ModuleDynamicNameSurfaceIndex)
            is_bound_module = (
                parsed_module.file_path in consumer_module_paths
                or (bool(target_module_name) and target_module_name in surface.identifier_text)
                or _module_imports_module(parsed_module, target_module_name)
            )
            spelled = target_name in surface.identifier_text
            if not spelled:
                if target_name not in surface.non_source_strings_joined:
                    continue
                for node in surface.non_source_strings:
                    if (
                        isinstance(node.value, str)
                        and (
                            is_bound_module
                            or (bool(target_module_name) and target_module_name in node.value)
                        )
                        and _is_symbol_string_surface(node.value, target_name, name_pattern)
                        and id(node) not in annotation_literal_ids
                        and id(node) not in public_export_literal_ids
                    ):
                        raise ValueError(
                            f"{parsed_module.file_path}:{node.lineno}: declaration "
                            f"authority {target_name!r} has a string name surface"
                        )
                continue
            if not is_bound_module:
                continue
            for node in surface.str_constants:
                if (
                    isinstance(node.value, str)
                    and target_name in node.value
                    and _is_symbol_string_surface(node.value, target_name, name_pattern)
                    and id(node) not in annotation_literal_ids
                    and id(node) not in public_export_literal_ids
                ):
                    excerpt = _trimmed_surface_excerpt(node.value)
                    raise ValueError(
                        f"{parsed_module.file_path}:{node.lineno}: declaration "
                        f"authority {target_name!r} has a string name surface "
                        f"({excerpt!r}). Update or remove the string mention and re-run."
                    )
            if target_name in surface.global_nonlocal_names:
                raise ValueError(
                    f"{parsed_module.file_path}: declaration authority "
                    f"{target_name!r} has an explicit lexical scope declaration"
                )
            comments = surface.comment_text
            if comments and target_name in comments and name_pattern.search(comments):
                raise ValueError(
                    surface.format_comment_surface_error(
                        parsed_module.file_path,
                        target_name,
                        name_pattern,
                    )
                )


@dataclass(frozen=True)
class DeclarationRedirectProof(DeclarationAuthorityRenameProof):
    """Closed repository proof that one declaration can be deleted and every
    consumer read a name its module already binds."""

    module_proof_type: ClassVar[type[DeclarationAuthorityModuleRenameProof]] = (
        DeclarationAuthorityModuleRedirectProof
    )

    @classmethod
    def require_redirect(
        cls,
        parsed_modules: tuple[ParsedModule, ...],
        target: AstTargetDigest,
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        bound_name: str,
    ) -> DeclarationAuthorityRenameProof:
        redirected = TopLevelBindingRenameTarget.require_redirect(
            parsed_modules, target, node, bound_name=bound_name
        )
        proof_type = (
            cls
            if bound_name
            in redirected.source_module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name
            else DeclarationBuiltinRedirectProof
        )
        return proof_type._from_target(parsed_modules, redirected, new_name=bound_name)


@dataclass(frozen=True)
class DeclarationBuiltinRedirectProof(DeclarationRedirectProof):
    """Closed repository proof that one declaration can be deleted and every
    consumer read, unshadowed, the builtin it differs from only by name."""

    module_proof_type: ClassVar[type[DeclarationAuthorityModuleRenameProof]] = (
        DeclarationAuthorityModuleBuiltinRedirectProof
    )
