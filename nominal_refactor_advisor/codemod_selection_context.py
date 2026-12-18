"""Source-backed context for codemod selection and authority resolution."""

from __future__ import annotations

import ast
from pathlib import Path
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
)
from dataclasses import (
    dataclass,
    field,
)
from functools import cached_property
from typing import TYPE_CHECKING, Self

from nominal_refactor_advisor.assignment_projection import (
    AssignmentStatementNameProjection,
    NamedAssignmentSelection,
)
from nominal_refactor_advisor.ast_projection import CallKeyword
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    SourceModule,
)
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.class_families.parsed_index import (
    ClassFamilyIndex,
    ModuleClassReferenceResolver,
)
from nominal_refactor_advisor.class_identity_observations import (
    DeclaredIdentities,
    DeclaredIdentityFamily,
)
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.codemod_paths import (
    SourcePathCandidateSet,
    SourcePathResolutionAuthority,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declaration_dependencies import (
    ModuleLexicalDependencyProjection,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.source_geometry import SourceLineSegmentAuthority
from nominal_refactor_advisor.source_index import (
    AstTargetDigest,
    AstTargetNode,
    AstTargetNodeIndex,
    AstTargetNodeKind,
    IndexedSourceAuthority,
    SourceFileDigest,
)
from nominal_refactor_advisor.source_location import SourceLocation

if TYPE_CHECKING:
    from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot


class _LazyModuleNodeMapping(Mapping[str, ast.Module]):
    """Parse modules from ``sources`` on demand while reusing pre-parsed entries."""

    def __init__(
        self,
        sources: Mapping[str, str],
        preparsed: Mapping[str, ast.Module] | None = None,
    ) -> None:
        self._sources = sources
        self._parsed: dict[str, ast.Module] = (
            dict(preparsed) if preparsed is not None else {}
        )

    def __getitem__(self, file_path: str) -> ast.Module:
        module = self._parsed.get(file_path)
        if module is not None:
            return module
        source = self._sources[file_path]
        module = ast.parse(source, filename=file_path)
        self._parsed[file_path] = module
        return module

    def __iter__(self) -> Iterator[str]:
        return iter(self._sources)

    def __len__(self) -> int:
        return len(self._sources)

    def __contains__(self, file_path: object) -> bool:
        return file_path in self._sources


class _LazyAstTargetNodeMapping(Mapping[str, AstTargetNode]):
    """Index AST target nodes per file on demand while reusing pre-indexed entries."""

    def __init__(
        self,
        context: CodemodSelectorContext,
        preindexed: Mapping[str, AstTargetNode],
    ) -> None:
        self._context = context
        self._source_index = context.source_index
        self._declaration_ids: dict[str, AstTargetDigest] = {
            target_id: digest
            for target_id, digest in self._source_index.target_by_id.items()
            if digest.node_kind is not AstTargetNodeKind.MODULE
        }
        self._nodes: dict[str, AstTargetNode] = dict(preindexed)
        self._indexed_files: set[str] = {
            digest.file_path
            for target_id in preindexed
            if (digest := self._declaration_ids.get(target_id)) is not None
        }

    def __getitem__(self, target_id: str) -> AstTargetNode:
        node = self._nodes.get(target_id)
        if node is not None:
            return node
        digest = self._declaration_ids[target_id]
        if digest.file_path not in self._indexed_files:
            self._indexed_files.add(digest.file_path)
            parsed = self._context.parsed_module_for_source_path(digest.file_path)
            self._nodes.update(
                AstTargetNodeIndex.from_modules(
                    self._source_index,
                    (parsed,),
                ).nodes_by_target_id
            )
        return self._nodes[target_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._declaration_ids)

    def __len__(self) -> int:
        return len(self._declaration_ids)

    def __contains__(self, target_id: object) -> bool:
        return target_id in self._declaration_ids


@dataclass(frozen=True)
class CodemodSelectorContext(IndexedSourceAuthority, ABC):
    """Shared semantic selection context for recipe synthesis."""

    class_family_index: ClassFamilyIndex | None = None
    module_node_cache: Mapping[str, ast.Module] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    ast_target_node_cache: Mapping[str, AstTargetNode] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    module_import_graph_cache: SourceModuleImportGraph | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    collected_family_cache_dir: Path | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    ast_target_node_cache_is_partial: bool = field(
        default=False,
        repr=False,
        compare=False,
    )
    _direct_class_declaration_indexes_by_file_path: dict[
        str, ClassDirectDeclarationIndex
    ] = field(default_factory=dict, init=False, repr=False, compare=False)
    _class_reference_resolvers_by_parse: dict[tuple[str, str], ModuleClassReferenceResolver] = (
        field(default_factory=dict, init=False, repr=False, compare=False)
    )
    _parsed_modules_by_file_path: dict[str, ParsedModule] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    _module_lexical_dependency_projections_by_file_path: dict[
        str, ModuleLexicalDependencyProjection
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    _operation_derivations: dict[Hashable, object] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    """The operations derived from this source state. One object holds each
    state (a projection is retained by its parent), so each is derived once."""

    def retained_operation_derivation[DerivedT](
        self,
        key: Hashable,
        derive: Callable[[], DerivedT],
    ) -> DerivedT:
        """One derivation of an operation from this source state, however many
        of its phases (preflight, edits) read it. A derivation that raises is
        not retained, so each phase reports the refusal itself."""
        if key not in self._operation_derivations:
            self._operation_derivations[key] = derive()
        return self._operation_derivations[key]  # type: ignore[return-value]

    def module_lexical_dependency_projection_for_source_path(
        self,
        source_path: str,
    ) -> ModuleLexicalDependencyProjection:
        """Retain actual reference nodes once for this source-state module."""
        module = self.parsed_module_for_source_path(source_path)
        cache = self._module_lexical_dependency_projections_by_file_path
        if module.file_path not in cache:
            cache[module.file_path] = ModuleLexicalDependencyProjection.from_module(
                module.module
            )
        return cache[module.file_path]

    @cached_property
    def source_file_paths(self) -> tuple[str, ...]:
        return self.source_index.target_file_paths

    def resolve_source_paths(self, file_paths: Iterable[str]) -> frozenset[str]:
        return frozenset(
            SourcePathResolutionAuthority(
                requested_path=file_path,
                candidate_set=SourcePathCandidateSet.from_paths(self.source_file_paths),
            ).required_path()
            for file_path in file_paths
        )

    @abstractmethod
    def execution_snapshot(self) -> CodemodSourceSnapshot:
        """Return the concrete source authority used to execute rewrites."""

        raise NotImplementedError

    @property
    def required_class_family_index(self) -> ClassFamilyIndex:
        if self.class_family_index is None:
            raise ValueError("Class-family selector requires ClassFamilyIndex")
        return self.class_family_index

    def _active_class_index(self) -> ClassFamilyIndex | CompactClassFamilyIndex:
        return (
            self.class_family_index
            if self.class_family_index is not None
            else self.execution_snapshot().overlap_class_index
        )

    def class_symbol_for(self, *, file_path: str, qualname: str) -> str | None:
        return self._active_class_index().symbol_for(
            file_path=file_path,
            qualname=qualname,
        )

    def competing_class_files_for(self, *, file_path: str, qualname: str) -> tuple[str, ...]:
        return self._active_class_index().competing_file_paths_for(
            file_path=file_path,
            qualname=qualname,
        )

    @cached_property
    def ast_target_nodes_by_id(
        self,
    ) -> Mapping[str, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef]:
        if self.ast_target_node_cache is not None:
            if self.ast_target_node_cache_is_partial:
                return _LazyAstTargetNodeMapping(self, self.ast_target_node_cache)
            if (
                self.ast_target_node_cache
                and (
                    self.module_node_cache is None
                    or len(self.module_node_cache) == len(self.sources_by_file_path)
                )
            ):
                return self.ast_target_node_cache
            return _LazyAstTargetNodeMapping(self, self.ast_target_node_cache)
        return AstTargetNodeIndex.from_source_mapping(
            self.source_index,
            self.sources_by_file_path,
        ).nodes_by_target_id

    @cached_property
    def module_nodes_by_file_path(self) -> Mapping[str, ast.Module]:
        if self.module_node_cache is not None:
            if len(self.module_node_cache) == len(self.sources_by_file_path):
                return self.module_node_cache
            return _LazyModuleNodeMapping(
                self.sources_by_file_path,
                self.module_node_cache,
            )
        return {
            file_path: ast.parse(source, filename=file_path)
            for file_path, source in self.sources_by_file_path.items()
        }

    @cached_property
    def module_import_graph(self) -> SourceModuleImportGraph:
        if self.module_import_graph_cache is not None:
            return self.module_import_graph_cache
        return SourceModuleImportGraph(
            source_index=self.source_index,
            module_nodes_by_file_path=self.module_nodes_by_file_path,
        )

    @cached_property
    def declared_identities(self) -> DeclaredIdentities:
        """The identities this source state declares, as the restated-identity join reads them."""

        return DeclaredIdentities.from_modules(
            declared
            for file_path in self.source_file_paths
            for declared in self.parsed_module_for_source_path(file_path)
            .family_batch(DeclaredIdentityFamily)
            .items
        )

    def direct_class_declaration_index_for_file(
        self,
        file_path: str,
    ) -> ClassDirectDeclarationIndex:
        cache = self._direct_class_declaration_indexes_by_file_path
        if file_path not in cache:
            cache[file_path] = ClassDirectDeclarationIndex.from_context_file(
                self,
                file_path,
            )
        return cache[file_path]

    def module_node_for_source_path(self, source_path: str) -> ast.Module | None:
        resolved_path = SourcePathResolutionAuthority.from_source_index(
            source_path,
            self.source_index,
        ).optional_path()
        if resolved_path is None:
            return None
        return self.module_nodes_by_file_path.get(resolved_path)

    @cached_property
    def _source_path_candidates(self) -> SourcePathCandidateSet:
        return SourcePathCandidateSet.from_paths(tuple(self.source_index.file_by_path))

    def source_file_for_path(self, source_path: str) -> SourceFileDigest | None:
        """Resolve a source path to its indexed file without building the import graph."""

        exact_match = self.source_index.file_by_path.get(source_path)
        if exact_match is not None:
            return exact_match
        resolved_path = SourcePathResolutionAuthority(
            requested_path=source_path,
            candidate_set=self._source_path_candidates,
        ).optional_path()
        if resolved_path is None:
            return None
        return self.source_index.file_by_path.get(resolved_path)

    def parsed_module_for_source_path(self, source_path: str) -> ParsedModule:
        """Resolve one current module with its canonical source identity."""

        source_file = self.source_file_for_path(source_path)
        if source_file is None:
            raise ValueError(f"Source module {source_path!r} is unavailable")
        cache = self._parsed_modules_by_file_path
        if source_file.file_path in cache:
            return cache[source_file.file_path]
        source = self.sources_by_file_path.get(source_file.file_path)
        if source is None:
            raise ValueError(f"Source module {source_path!r} is unavailable")
        source_module = SourceModule.from_path_identity(
            source_file.module_path_identity,
            source,
            family_cache_dir=self.collected_family_cache_dir,
        )
        cached_node = (
            None
            if self.module_node_cache is None
            else self.module_node_cache.get(source_file.file_path)
        )
        cache[source_file.file_path] = (
            source_module.parse()
            if cached_node is None
            else source_module.parsed_module(cached_node)
        )
        return cache[source_file.file_path]

    def class_reference_resolver_for_source_path(
        self,
        source_path: str,
    ) -> ModuleClassReferenceResolver:
        """Resolve class expressions against the current nominal class index."""

        return self.class_reference_resolver_for_module(self.parsed_module_for_source_path(source_path))

    def class_reference_resolver_for_module(
        self,
        parsed_module: ParsedModule,
    ) -> ModuleClassReferenceResolver:
        """Resolve class expressions in one parse: a module, or a script one of
        its string literals holds, which has a module name of its own."""

        cache = self._class_reference_resolvers_by_parse
        key = (parsed_module.file_path, parsed_module.module_name)
        if key not in cache:
            cache[key] = ModuleClassReferenceResolver(
                parsed_module,
                self.required_class_family_index,
            )
        return cache[key]

    def module_assignment_statement(
        self,
        source_path: str,
        assignment_name: str,
    ) -> ast.Assign | ast.AnnAssign | None:
        module = self.module_node_for_source_path(source_path)
        if module is None:
            return None
        matching_statements = tuple(
            statement
            for statement in module.body
            if assignment_name in AssignmentStatementNameProjection(statement).names
        )
        if len(matching_statements) != 1:
            return None
        statement = matching_statements[0]
        if isinstance(statement, ast.Assign | ast.AnnAssign):
            return statement
        return None

    def target_node_for_rewrite_target(
        self,
        target: SourceRewriteTarget,
    ) -> tuple[str, AstTargetDigest, AstTargetNode]:
        target_identifier = target.required_target_id(self.source_index)
        node = self.ast_target_nodes_by_id.get(target_identifier)
        if node is None:
            raise NeedsInput(
                f"Exact source target {target_identifier!r} is absent from current "
                "source",
                NeededInput.PROOF,
            )
        return (
            target_identifier,
            self.source_index.target_by_id[target_identifier],
            node,
        )

    def required_class_target_for_authority_evidence(
        self,
        evidence: SourceLocation,
    ) -> AstTargetDigest:
        """Resolve a class authority by declaration identity, not stale geometry."""

        return self.required_target_for_evidence(
            evidence,
            node_kind=AstTargetNodeKind.CLASS,
        )

    def required_target_for_evidence(
        self,
        evidence: SourceLocation,
        *,
        node_kind: AstTargetNodeKind,
    ) -> AstTargetDigest:
        """Resolve one exact source target from repository-symbol evidence."""

        source_paths = self.resolve_source_paths((evidence.file_path,))
        targets = tuple(
            target
            for target in self.source_index.targets_matching_repository_symbol(
                evidence.symbol
            )
            if target.node_kind is node_kind and target.file_path in source_paths
        )
        if len(targets) != 1:
            raise ValueError(
                f"{node_kind.value} evidence {evidence.symbol!r} resolves to "
                f"{len(targets)} source targets"
            )
        return targets[0]

    def context_for_recipe(self, recipe):
        """Return the selector context to evaluate a recipe against."""
        return self


@dataclass(frozen=True, kw_only=True)
class ResolvedClassTarget(AstTargetDigest):
    """Resolved source-index target paired with its class AST node."""

    node: ast.ClassDef

    @cached_property
    def bound_names(self) -> frozenset[str]:
        """Derive lexical bindings from this class declaration."""
        return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.node.body)

    @classmethod
    def from_digest(
        cls,
        target: AstTargetDigest,
        node: ast.ClassDef,
    ) -> Self:
        return cls(
            target_id=target.target_id,
            file_id=target.file_id,
            file_path=target.file_path,
            node_kind=target.node_kind,
            name=target.name,
            qualname=target.qualname,
            line=target.line,
            end_line=target.end_line,
            parameters=target.parameters,
            decorators=target.decorators,
            base_names=target.base_names,
            node=node,
        )

    @classmethod
    def from_rewrite_target(
        cls,
        context: CodemodSelectorContext,
        target_reference: SourceRewriteTarget,
    ) -> Self:
        """Resolve a canonical class declaration in this source state.

        Matching selectors across states do not prove retained source,
        runtime identity, or behavior preservation.
        """

        _target_id, target, node = context.target_node_for_rewrite_target(
            target_reference
        )
        if not target.node_kind.is_class or not isinstance(node, ast.ClassDef):
            raise ValueError("Source rewrite target must identify one class")
        return cls.from_digest(target, node)

    def symbol_in(self, context: CodemodSelectorContext) -> str | None:
        """Project this resolved source class into the repository class graph."""

        return context.class_symbol_for(
            file_path=self.file_path,
            qualname=self.qualname,
        )

    def required_symbol(self, context: CodemodSelectorContext) -> str:
        symbol = self.symbol_in(context)
        if symbol is not None:
            return symbol
        competing = context.competing_class_files_for(
            file_path=self.file_path,
            qualname=self.qualname,
        )
        if competing:
            providers = ", ".join(competing)
            raise ValueError(
                f"Class {self.qualname!r} at {self.file_path!r} was shadowed in the family index "
                f"by competing physical provider root(s): {providers} "
                "(pass exclude_paths=(...) to drop duplicate mirrors/vendored copies while keeping caller roots)"
            )
        raise ValueError(f"Class {self.qualname!r} is absent from the family index")

    @property
    def dataclass_argument_sources(self) -> tuple[str, ...] | None:
        for decorator in self.node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(target, ast.Name):
                target_name = target.id
            elif isinstance(target, ast.Attribute):
                target_name = target.attr
            else:
                continue
            if target_name != "dataclass":
                continue
            if not isinstance(decorator, ast.Call):
                return ()
            return (
                *(ast.unparse(argument) for argument in decorator.args),
                *(
                    CallKeyword.decoded(keyword).source()
                    for keyword in decorator.keywords
                ),
            )
        return None


@dataclass(frozen=True)
class DirectClassDeclarationAuthority:
    """Project direct annotated class fields to exact source declarations."""

    source_segments: SourceLineSegmentAuthority
    node: ast.ClassDef

    def annotated_field(self, name: str) -> ast.AnnAssign:
        """Select one original direct field, rejecting missing or rebound declarations."""
        (statement,) = NamedAssignmentSelection((name,)).statements(self.node.body)
        if not isinstance(statement, ast.AnnAssign) or not isinstance(
            statement.target, ast.Name
        ):
            raise ValueError(f"Class member {name!r} is not one direct annotated field")
        return statement

    def declarations_by_name(self) -> dict[str, str]:
        declaration_by_name: dict[str, str] = {}
        for statement in self.node.body:
            if not isinstance(statement, ast.AnnAssign):
                continue
            if not isinstance(statement.target, ast.Name):
                continue
            source_segment = self.source_segments.segment_for_node(statement)
            if source_segment is None:
                return {}
            declaration_by_name[statement.target.id] = source_segment.strip()
        return declaration_by_name


@dataclass(frozen=True)
class ClassDirectDeclarationIndex:
    """Direct class field declarations keyed by source-index target id."""

    declarations_by_target_id: Mapping[str, Mapping[str, str]]

    @classmethod
    def from_context_file(
        cls,
        context: CodemodSelectorContext,
        file_path: str,
    ) -> ClassDirectDeclarationIndex:
        targets_by_file = context.source_index.targets_by_file
        if not targets_by_file.contains_file(file_path):
            return cls(declarations_by_target_id={})
        source = context.sources_by_file_path.get(file_path)
        if source is None:
            return cls(declarations_by_target_id={})
        source_segments = SourceLineSegmentAuthority(source)
        declarations_by_target_id: dict[str, Mapping[str, str]] = {}
        nodes_by_target_id = context.ast_target_nodes_by_id
        for target in targets_by_file[file_path]:
            if not target.node_kind.is_class:
                continue
            node = nodes_by_target_id.get(target.target_id)
            if not isinstance(node, ast.ClassDef):
                continue
            declarations_by_target_id[target.target_id] = (
                DirectClassDeclarationAuthority(
                    source_segments=source_segments,
                    node=node,
                ).declarations_by_name()
            )
        return cls(declarations_by_target_id=declarations_by_target_id)
