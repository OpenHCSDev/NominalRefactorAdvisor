"""Source-state, planning, and execution runtime for codemods."""

from __future__ import annotations

import ast
import difflib
import gc
import hashlib
import multiprocessing
import os
import pickle
import select
import selectors
import signal
import stat
import re
import sys
import time
import tempfile
import traceback
import weakref
from abc import (
    ABC,
    abstractmethod,
)
from collections import (
    Counter,
    defaultdict,
)
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    field,
    replace,
)
from enum import StrEnum
from functools import cached_property
from itertools import combinations, product
from pathlib import Path
from types import MethodType
from typing import (
    ClassVar,
    Self,
    cast,
)

from nominal_refactor_advisor.codemod_call_binding import ChangedCallBindingProof
from nominal_refactor_advisor.codemod_composed_imports import composed_import_report
from nominal_refactor_advisor.codemod_cross_repo_safety import (
    cross_repo_consumer_report,
    path_within_writable_roots,
    require_no_uncovered_cross_repo_consumers,
)
from nominal_refactor_advisor.worker_plan import (
    NraHostProcesses,
    RecipeSynthesisWorkerPlan,
    _child_private_kib,
)
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.resident_store import ExecutionCancelled
from nominal_refactor_advisor.type_checker_session import DeferredTypeChecker, SourceTexts, TypeErrors
from nominal_refactor_advisor.implementation_identity import AnswerFreeDeclaration
from nominal_refactor_advisor.module_node_index import (
    ModuleImportFromTargets,
    ModuleImportStatements,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSourceProjection,
    PythonModulePathAuthority,
    PythonSourcePathPolicy,
    collect_family_items,
)
from nominal_refactor_advisor.restated_fact_observations import (
    ModuleReferenceFamily,
    ReferenceIndex,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.binding_proofs import RepositoryModuleBindingProof
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    repository_settled_projections,
    build_compact_class_family_index,
)
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.codemod_architecture_guards import (
    ArchitectureGuardReport,
    ArchitectureGuardRule,
    ArchitectureGuardSuite,
    ArchitectureGuardSuitePayloadValueCodec,
)
from nominal_refactor_advisor.codemod_authority_claims import (
    AuthorityClaimContextPreflightDetail,
    AuthorityClaimDeclarationPreflightDetail,
    AuthorityClaimPayload,
    AuthorityClaimResolutionPreflightDetail,
    AuthorityClaimSourceIndexResolver,
    SourceCreationConflictPreflightDetail,
    unresolved_resolution,
)
from nominal_refactor_advisor.codemod_import_graph import (
    SourceModuleImportGraph,
    TopLevelRuntimeImportSpecsFamily,
    _LazyParsedModuleAstMap,
    _TopLevelRuntimeImportSpec,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    EmptyDefaultStringPayloadValueCodec,
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodOperationPreflightReport,
    CodemodPlanPreflightReport,
)
from nominal_refactor_advisor.codemod_scope_validation import (
    CodemodLexicalScopeError,
    validate_rewritten_lexical_scopes_batch,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteReferences
from nominal_refactor_advisor.codemod_semantics import (
    CodemodBackend,
    CodemodPreflightStatus,
    CodemodSourceDependencyScope,
    FindingRecipePlanningHorizon,
    FindingRecipeSynthesisStatus,
)
from nominal_refactor_advisor.codemod_source_edits import (
    CodemodSourceRevision,
    NominalSourceEdit,
    PhysicalSourceEdit,
    PhysicalSourceEditConflictError,
    PlannedRewriteConflictError,
    PlannedRewriteSelectionAuthority,
    PlannedSourceRewrite,
    ResolvedSourceRewrite,
    SimulatedSourceRewrite,
    SourceEditWindowABC,
    SourceFileCreation,
    SourceFileDeletion,
    SourceInsertion,
    AbsentFileText,
    FileText,
    PresentFileText,
    TextFileChange,
    TextFileRewrite,
    SourceRewriteContributor,
    SourceTargetEditor,
    _joined_rationales,
)
from nominal_refactor_advisor.codemod_target_selectors import (
    CodemodSelectorResolutionReport,
    CodemodTargetSelector,
    CodemodTargetSourceReport,
    FindingEvidenceTargetSelector,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import (
    AliasProperty,
    ConstantProperty,
)
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.exact_field_authority import (
    ExactDataclassFieldAuthorityComponentBuilder,
)
from nominal_refactor_advisor.exact_method_authority import (
    ExactLeafMethodAncestorPromotionComponentBuilder,
    ExactMethodRoleComponentBuilder,
    ParallelMirroredLeafFamilyComponentBuilder,
)
from nominal_refactor_advisor.finding_fix import FindingNeedPrompt
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.json_reports import (
    DataclassJsonReport,
    JsonObject,
    JsonReport,
    JsonValue,
    json_report_field,
    json_report_field_metadata,
    json_report_object,
    json_report_property,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import RefactorConcept
from nominal_refactor_advisor.semantic_algebra import (
    ConfusabilityGraph,
    VertexIndexEdge,
)
from nominal_refactor_advisor.semantic_descent import AuthorityClaim
from nominal_refactor_advisor.source_identity import canonical_source_mapping
from nominal_refactor_advisor.source_index import (
    AstTargetDigest,
    AstTargetNode,
    AstTargetNodeIndex,
    CodemodSourceIndexReport,
    IndexedSourceAuthority,
    SourceIndex,
    SourceIndexBuildArtifacts,
    build_lazy_source_index_artifacts,
)

from nominal_refactor_advisor.product_flow_authority import (
    SourceProductFlowRepository,
)

ARCHITECTURE_GUARDS_PAYLOAD_FIELD = "architecture_guards"


def _parsed_modules_from_source_mapping(
    source_by_path: Mapping[str, str],
    *,
    analysis_roots: Iterable[Path] = (),
) -> tuple[ParsedModule, ...]:
    module_path_authority = PythonModulePathAuthority.from_parsed_modules(
        (),
        analysis_roots=analysis_roots,
    )
    return tuple(
        module_path_authority.source_module(Path(file_path), source).parse()
        for file_path, source in sorted(source_by_path.items())
    )


def _invalidates_unchanged_field_settlement(
    parent_by_path: Mapping[str, CompactModuleClassProjection],
    updated_by_path: Mapping[str, CompactModuleClassProjection],
    parsed_modules: tuple[ParsedModule, ...],
) -> bool:
    """True when changed/removed modules altered cross-module field wrappers, constants, or star imports."""
    current_paths = {mod.file_path for mod in parsed_modules}
    removed = tuple(proj for path, proj in parent_by_path.items() if path not in current_paths)
    old_changed = tuple(parent_by_path[path] for path in updated_by_path if path in parent_by_path)
    new_changed = tuple(updated_by_path.values())
    if any(p.star_import_origins for p in (*new_changed, *old_changed, *removed)):
        return True
    old_wrappers = tuple(w for p in (*old_changed, *removed) for w in p.field_declaration_wrappers)
    new_wrappers = tuple(w for p in new_changed for w in p.field_declaration_wrappers)
    if old_wrappers != new_wrappers:
        return True
    old_constants = tuple(c for p in (*old_changed, *removed) for c in p.field_declaration_constants)
    new_constants = tuple(c for p in new_changed for c in p.field_declaration_constants)
    return old_constants != new_constants


@dataclass(frozen=True)
class CodemodSourceSnapshot(CodemodSelectorContext):
    """Source-index, source text, and semantic indexes for codemod execution."""

    text_files: Mapping[str, FileText] = field(default_factory=dict, repr=False)
    """Files outside the Python index that earlier stages of the plan rewrote, as
    this state has them; every other one is as it is on disk."""

    writable_roots: tuple[Path, ...] = field(default=(), repr=False, compare=False)
    """When non-empty, only files under these roots may be edited, created, or deleted.
    Set automatically when `--with` sibling context roots are read-only."""

    read_only_paths: tuple[Path, ...] = field(default=(), repr=False, compare=False)
    """Files or directory trees that remain readable but cannot be changed by any stage."""

    def read_only_violation_paths(self, file_paths: Iterable[str]) -> tuple[str, ...]:
        """Writes outside the allowed roots or inside an explicitly protected path."""
        if not self.writable_roots and not self.read_only_paths:
            return ()
        return tuple(
            sorted(
                {
                    file_path
                    for file_path in file_paths
                    if not path_within_writable_roots(file_path, self.writable_roots)
                    or (
                        self.read_only_paths
                        and path_within_writable_roots(file_path, self.read_only_paths)
                    )
                }
            )
        )

    def read_only_write_report(
        self,
        file_paths: Iterable[str],
        recipe_ids: tuple[str, ...] = (),
    ) -> CodemodOperationPreflightReport | None:
        """Fail the whole operation when any planned write crosses its declared boundaries."""
        violations = self.read_only_violation_paths(file_paths)
        if not violations:
            return None
        recipe_label = ", ".join(recipe_ids) if recipe_ids else "codemod"
        shown = ", ".join(violations[:5])
        extra = len(violations) - 5
        if extra > 0:
            shown = f"{shown} (+{extra} more)"
        message = (
            f"applying {recipe_label} would modify read-only source path(s): "
            f"{shown}. Choose an operation whose complete write set stays writable."
        )
        return CodemodOperationPreflightReport(
            operation="read_only_write_guard",
            status=CodemodPreflightStatus.FAILED,
            message=message,
            detail=RecipeEditConflictPreflightDetail(
                recipe_id=recipe_label,
                conflict_reason=message,
            ),
            needs=(NeededInput.WRITE_SCOPE,),
        )

    def with_writable_roots(
        self,
        writable_roots: tuple[Path, ...],
        *,
        read_only_paths: tuple[Path, ...] | None = None,
    ) -> CodemodSourceSnapshot:
        """This state with allowed roots and protected paths bounding every source change."""
        protected = self.read_only_paths if read_only_paths is None else read_only_paths
        if writable_roots == self.writable_roots and protected == self.read_only_paths:
            return self
        cls = type(self)
        product_flow_attr = cast(
            cached_property[object], cls.product_flow_repository
        ).attrname
        existing_product_flow = (
            self.__dict__.get(product_flow_attr)
            if product_flow_attr is not None
            else None
        ) or self._retained_product_flow_repository
        snapshot = cls._from_modules_with_indexes(
            self.parsed_modules,
            self._existing_class_family_index(),
            self._source_index_build_artifacts,
            retained_product_flow_repository=existing_product_flow,
            text_files=self.text_files,
            previous_compact_class_state=self._compact_class_predecessor(),
            parent_snapshot=self._parent_snapshot,
            changed_from_parent=self._changed_from_parent,
            writable_roots=writable_roots,
            read_only_paths=protected,
        )
        for cached_prop in (
            cast(cached_property[object], cls.compact_class_projections),
            cast(cached_property[object], cls.compact_class_index),
            cast(cached_property[object], cls._import_from_names_by_target_module),
        ):
            attr_name = cached_prop.attrname
            if attr_name is not None and attr_name in self.__dict__:
                snapshot.__dict__[attr_name] = self.__dict__[attr_name]
        return snapshot

    @cached_property
    def type_checker(self) -> DeferredTypeChecker:
        """One type-checker build of this state's sources, started by the first
        receiver an operation proved against this state asks about."""

        return DeferredTypeChecker(SourceTexts(self.parsed_modules))

    @cached_property
    def type_errors(self) -> TypeErrors:
        """This state's whole-tree type errors: a change is type-safe when its
        result's build reports none this one does not."""

        return TypeErrors.of(SourceTexts(self.parsed_modules))

    _projected_states: weakref.WeakValueDictionary[
        tuple[tuple[str, str], ...], CodemodSourceSnapshot
    ] = field(default_factory=weakref.WeakValueDictionary, init=False, repr=False, compare=False)
    """The states this one becomes under each source overlay. A projection is a
    function of this state and its overlay, so every phase that projects the
    same overlay (plan evaluation, preflight, edits) reads one state and
    everything derived from it, while any phase still holds it. The parent does
    not keep a state alive: a goal search's base lives for the whole search,
    and holding every branch it ever projected grew memory per explored state
    until the host ran out (exit 137 on agent-comms)."""

    _derived: dict[Hashable, object] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    """Values a later layer derives from this state, held by the state, so they
    live exactly as long as it does."""

    def derived[Value](self, key: Hashable, build: Callable[[], Value]) -> Value:
        """This state's value under `key`, built once. A layer this module cannot
        name keeps its per-state facts here, not in a module-level cache, which
        would keep the last state it read alive after the search released it."""

        if key not in self._derived:
            self._derived[key] = build()
        return cast(Value, self._derived[key])

    def text_file(self, path: Path) -> FileText:
        """A file outside the Python index as this state has it."""

        carried = self.text_files.get(path.as_posix())
        if carried is not None:
            return carried
        if path.is_file():
            return PresentFileText(path.read_text(encoding="utf-8"))
        return AbsentFileText()

    def with_text_file_rewrites(
        self,
        rewrites: Iterable[TextFileRewrite],
    ) -> CodemodSourceSnapshot:
        """This state after `rewrites`, its Python sources and indexes unchanged."""

        return self.with_text_files(TextFileRewrite.carried(self.text_files, rewrites))

    def with_findings(self, findings: Iterable[RefactorFinding]) -> CodemodSourceSnapshot:
        """This state with `findings` as the findings its index names; its
        parses, class index, product flow and text files are this one's."""

        cls = type(self)
        product_flow_attr = cast(
            cached_property[object], cls.product_flow_repository
        ).attrname
        existing_product_flow = (
            self.__dict__.get(product_flow_attr)
            if product_flow_attr is not None
            else None
        ) or self._retained_product_flow_repository
        snapshot = cls._from_modules_with_indexes(
            self.parsed_modules,
            self._existing_class_family_index(),
            SourceIndexBuildArtifacts(
                source_index=self.source_index.with_findings(findings),
                node_index=self._source_index_build_artifacts.node_index,
            ),
            retained_product_flow_repository=existing_product_flow,
            text_files=self.text_files,
            previous_compact_class_state=self._compact_class_predecessor(),
            parent_snapshot=self._parent_snapshot,
            changed_from_parent=self._changed_from_parent,
            writable_roots=self.writable_roots,
            read_only_paths=self.read_only_paths,
        )
        for cached_prop in (
            cast(cached_property[object], cls.compact_class_projections),
            cast(cached_property[object], cls.compact_class_index),
            cast(cached_property[object], cls._import_from_names_by_target_module),
        ):
            attr_name = cached_prop.attrname
            if attr_name is not None and attr_name in self.__dict__:
                snapshot.__dict__[attr_name] = self.__dict__[attr_name]
        return snapshot

    def with_text_files(self, text_files: Mapping[str, FileText]) -> CodemodSourceSnapshot:
        """This state with `text_files` as the plan's rewritten files outside the index."""

        if text_files == self.text_files:
            return self
        return type(self)._from_modules_with_indexes(
            self.parsed_modules,
            self._existing_class_family_index(),
            self._source_index_build_artifacts,
            retained_product_flow_repository=self._retained_product_flow_repository,
            text_files=text_files,
            previous_compact_class_state=self._compact_class_predecessor(),
            writable_roots=self.writable_roots,
            read_only_paths=self.read_only_paths,
        )

    _retained_product_flow_repository: SourceProductFlowRepository | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _previous_compact_class_state: (
        tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex] | None
    ) = field(
        default=None,
        repr=False,
        compare=False,
    )
    _parent_snapshot: CodemodSourceSnapshot | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _changed_from_parent: frozenset[str] = field(
        default=frozenset(),
        repr=False,
        compare=False,
    )

    def _compact_class_predecessor(
        self,
    ) -> tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex] | None:
        if "compact_class_index" in self.__dict__:
            return (self.compact_class_projections, self.compact_class_index)
        if "overlap_class_index" in self.__dict__:
            return (self.overlap_class_projections, self.overlap_class_index)
        return self._previous_compact_class_state

    def release_predecessor_links(self) -> None:
        """Materialize incremental indexes from parent state, then detach predecessor links."""
        parent = self._parent_snapshot
        parent_had_compact = (
            parent is not None and "compact_class_index" in parent.__dict__
        )
        if parent is not None:
            _ = self.module_import_graph
        if self._previous_compact_class_state is not None:
            if parent_had_compact or "compact_class_index" in self.__dict__:
                _ = self.compact_class_index
            else:
                _ = self.overlap_class_index
            object.__setattr__(self, "_previous_compact_class_state", None)
        if parent is not None:
            object.__setattr__(self, "_parent_snapshot", None)
            object.__setattr__(self, "_changed_from_parent", frozenset())

    def has_heavy_product_flow(self) -> bool:
        """True when this snapshot holds a materialized product-flow repository."""
        return (
            "product_flow_repository" in self.__dict__
            or self._retained_product_flow_repository is not None
        )

    def release_product_flow_repository(self) -> None:
        """Drop any retained product-flow repository on this snapshot."""
        self.__dict__.pop("product_flow_repository", None)
        object.__setattr__(self, "_retained_product_flow_repository", None)

    def operation_derivation_checkpoint(self) -> frozenset[Hashable]:
        """Snapshot the currently cached operation-derivation keys for rollback."""
        return frozenset(self._operation_derivations.keys())

    def evict_operation_derivations_since(
        self,
        checkpoint: frozenset[Hashable],
    ) -> None:
        """Drop operation derivations cached after `checkpoint` (e.g. a skipped or deferred preflight)."""
        for key in tuple(self._operation_derivations):
            if key not in checkpoint:
                self._operation_derivations.pop(key, None)

    def release_transient_caches(
        self,
        *,
        release_module_caches: bool = False,
        release_derived_indexes: bool = False,
        keep_signatures: bool = False,
    ) -> None:
        """Clear per-snapshot operation/derivation caches to bound multi-wave RSS."""
        self._operation_derivations.clear()
        self._derived.clear()
        self._direct_class_declaration_indexes_by_file_path.clear()
        self._class_reference_resolvers_by_parse.clear()
        self._module_lexical_dependency_projections_by_file_path.clear()
        self._projected_states.clear()
        self.__dict__.pop("ast_target_nodes_by_id", None)
        self.__dict__.pop("product_flow_repository", None)
        object.__setattr__(self, "_retained_product_flow_repository", None)
        if release_derived_indexes:
            self._parsed_modules_by_file_path.clear()
            object.__setattr__(self, "module_node_cache", None)
            object.__setattr__(self, "ast_target_node_cache", None)
            object.__setattr__(self, "class_family_index", None)
            for cached_attr in (
                "overlap_class_index",
                "overlap_class_projections",
                "compact_class_index",
                "compact_class_projections",
                "module_import_graph",
                "reference_index",
                "module_set",
                "_import_from_names_by_target_module",
                "_source_index_build_artifacts",
                "_derived_class_family_index",
                "declared_receiver_typing",
                "class_overlap_verdicts",
                "module_nodes_by_file_path",
            ):
                self.__dict__.pop(cached_attr, None)
            if not keep_signatures:
                self.__dict__.pop("source_signatures_by_file_path", None)
        if release_module_caches:
            object.__setattr__(self, "module_node_cache", {})
            object.__setattr__(self, "ast_target_node_cache", {})
            object.__setattr__(self, "ast_target_node_cache_is_partial", True)
            self.__dict__.pop("module_nodes_by_file_path", None)
            self.__dict__.pop("ast_target_nodes_by_id", None)
            self.__dict__.pop("_source_index_build_artifacts", None)
            for mod in self.parsed_modules:
                mod.release_transient_ast_caches()

    @cached_property
    def module_nodes_by_file_path(self) -> Mapping[str, ast.Module]:
        """Single-owner lazy AST mapping backed directly by `self.parsed_modules`."""
        return _LazyParsedModuleAstMap(self.parsed_modules)

    module_binding_proof = AliasProperty[RepositoryModuleBindingProof]("product_flow_repository")

    @cached_property
    def product_flow_repository(self) -> SourceProductFlowRepository:
        repository = self._retained_product_flow_repository
        if repository is None:
            return SourceProductFlowRepository.from_modules(self.parsed_modules)
        repository.require_module_owners(self.parsed_modules)
        return repository

    @cached_property
    def exact_dataclass_field_authority_component_builder(
        self,
    ) -> ExactDataclassFieldAuthorityComponentBuilder:
        """Derive repeated dataclass state from this source state's class graph."""

        return ExactDataclassFieldAuthorityComponentBuilder.from_modules(
            self.parsed_modules,
            class_index=self.required_class_family_index,
        )

    def _incremental_class_projections(
        self,
        *,
        parent_cache_keys: tuple[str, ...],
        collect: Callable[[tuple[ParsedModule, ...]], Iterable[CompactModuleClassProjection]],
    ) -> tuple[CompactModuleClassProjection, ...] | None:
        """Overlay changed modules onto a cached parent projection tuple when available."""
        parent = self._parent_snapshot
        if parent is None:
            return None
        parent_projs: tuple[CompactModuleClassProjection, ...] | None = None
        for key in parent_cache_keys:
            cached = parent.__dict__.get(key)
            if cached is not None:
                parent_projs = cached
                break
        if parent_projs is None:
            return None
        changed = self._changed_from_parent
        parent_by_path = {proj.file_path: proj for proj in parent_projs}
        changed_modules = tuple(
            mod for mod in self.parsed_modules if mod.file_path in changed
        )
        updated_by_path = {
            proj.file_path: proj for proj in collect(changed_modules)
        }
        if not all(
            mod.file_path in updated_by_path or mod.file_path in parent_by_path
            for mod in self.parsed_modules
        ):
            return None
        if _invalidates_unchanged_field_settlement(
            parent_by_path, updated_by_path, self.parsed_modules
        ):
            return None
        merged = tuple(
            updated_by_path.get(mod.file_path) or parent_by_path[mod.file_path]
            for mod in self.parsed_modules
        )
        return repository_settled_projections(merged)

    @cached_property
    def compact_class_projections(self) -> tuple[CompactModuleClassProjection, ...]:
        """This source state's compact class declarations, one per module."""

        reused = self._incremental_class_projections(
            parent_cache_keys=("compact_class_projections",),
            collect=CompactModuleClassProjectionFamily.collect_raw_modules,
        )
        if reused is not None:
            return reused
        return tuple(CompactModuleClassProjectionFamily.collect_modules(self.parsed_modules))

    @cached_property
    def compact_class_index(self) -> CompactClassFamilyIndex:
        previous = self._previous_compact_class_state
        if previous is not None:
            previous_projections, previous_index = previous
            return previous_index.projected(
                previous_projections, self.compact_class_projections
            )
        return build_compact_class_family_index(self.compact_class_projections)

    @cached_property
    def _import_from_names_by_target_module(
        self,
    ) -> Mapping[str, tuple[tuple[str, tuple[str, ...]], ...]]:
        """Names imported via `from <module> import ...` across this snapshot, indexed once."""

        grouped: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
        for other in self.parsed_modules:
            for statement, resolved in other.fact(ModuleImportFromTargets).entries:
                grouped[resolved].append(
                    (other.file_path, tuple(alias.name for alias in statement.names))
                )
        return {module_name: tuple(entries) for module_name, entries in grouped.items()}

    def names_imported_from_module(
        self, source_file_path: str, source_module_name: str
    ) -> frozenset[str]:
        """Every name another module imports from `source_module_name` via `from ... import`."""

        if "_import_from_names_by_target_module" in self.__dict__:
            return frozenset(
                name
                for importer_file_path, names in self._import_from_names_by_target_module.get(
                    source_module_name, ()
                )
                if importer_file_path != source_file_path
                for name in names
            )
        cache_key = ("names_imported_from_module", source_module_name)
        entries = cast(
            tuple[tuple[str, tuple[str, ...]], ...] | None,
            self._derived.get(cache_key),
        )
        if entries is None:
            if "_preloaded_module_reference_family" not in self._derived:
                CollectedFamilyCacheContext.preload_family_batches(
                    self.parsed_modules, ModuleReferenceFamily
                )
                self._derived["_preloaded_module_reference_family"] = True
            stem = source_module_name.rsplit(".", 1)[-1]
            pkg_prefix = f"{source_module_name}."
            found: list[tuple[str, tuple[str, ...]]] = []
            for other in self.parsed_modules:
                if other.existing_fact(ModuleImportFromTargets) is None:
                    ref_batch = other.cached_family_batch(ModuleReferenceFamily)
                    if ref_batch is not None and ref_batch.items:
                        if source_module_name not in ref_batch.items[0].imported:
                            continue
                    elif (
                        stem not in other.source
                        and not other.module_name.startswith(pkg_prefix)
                    ):
                        continue
                for statement, resolved in other.fact(ModuleImportFromTargets).entries:
                    if resolved == source_module_name:
                        found.append(
                            (other.file_path, tuple(alias.name for alias in statement.names))
                        )
            entries = tuple(found)
            self._derived[cache_key] = entries
        return frozenset(
            name
            for importer_file_path, names in entries
            if importer_file_path != source_file_path
            for name in names
        )

    @cached_property
    def module_import_graph(self) -> SourceModuleImportGraph:
        if self.module_import_graph_cache is not None:
            return self.module_import_graph_cache
        parent = self._parent_snapshot
        parsed = self.__dict__.get("parsed_modules")
        specs_by_path: dict[str, tuple[_TopLevelRuntimeImportSpec, ...]] | None = None
        parent_graph = (
            parent.module_import_graph
            if parent is not None and "module_import_graph" in parent.__dict__
            else (
                parent.module_import_graph
                if parent is not None and self._changed_from_parent
                else None
            )
        )
        if parsed is not None:
            parent_specs = (
                None
                if parent_graph is None
                else parent_graph.runtime_import_specs_by_file_path
            )
            if parent_specs is not None:
                changed = self._changed_from_parent
                specs_by_path = {}
                for module in parsed:
                    if module.file_path not in changed and module.file_path in parent_specs:
                        specs_by_path[module.file_path] = parent_specs[module.file_path]
                    else:
                        specs_by_path[module.file_path] = module.family_batch(
                            TopLevelRuntimeImportSpecsFamily
                        ).items
            else:
                CollectedFamilyCacheContext.preload_family_batches(
                    parsed, TopLevelRuntimeImportSpecsFamily
                )
                specs_by_path = {
                    module.file_path: module.family_batch(
                        TopLevelRuntimeImportSpecsFamily
                    ).items
                    for module in parsed
                }
        graph = SourceModuleImportGraph(
            source_index=self.source_index,
            module_nodes_by_file_path=(
                _LazyParsedModuleAstMap(parsed)
                if parsed is not None
                else self.module_nodes_by_file_path
            ),
            runtime_import_specs_by_file_path=specs_by_path,
        )
        if parent_graph is not None and self._changed_from_parent:
            if (
                len(parent_graph.source_index.files) == len(self.source_index.files)
                and parent_graph.known_module_names == graph.known_module_names
            ):
                parent_edges = parent_graph.import_edges_by_module
                edges = dict(parent_edges)
                sf_by_path = graph.source_file_by_path
                edges_changed = False
                for changed_path in self._changed_from_parent:
                    sf = sf_by_path.get(changed_path)
                    if sf is not None:
                        updated = graph.import_edges_for_source_file(sf)
                        if updated != parent_edges.get(sf.module_name):
                            edges[sf.module_name] = updated
                            edges_changed = True
                graph.__dict__["import_edges_by_module"] = edges
                if not edges_changed and "_reachable_by_module" in parent_graph.__dict__:
                    graph.__dict__["_reachable_by_module"] = dict(
                        parent_graph._reachable_by_module
                    )
                if (
                    "_cached_runtime_edges_and_lines" in parent_graph.__dict__
                    and specs_by_path is not None
                ):
                    parent_rt_edges, parent_rt_lines = (
                        parent_graph._cached_runtime_edges_and_lines
                    )
                    rt_edges = dict(parent_rt_edges)
                    rt_lines = {
                        edge: line
                        for edge, line in parent_rt_lines.items()
                        if edge[0] not in {
                            sf_by_path[p].module_name
                            for p in self._changed_from_parent
                            if p in sf_by_path
                        }
                    }
                    for changed_path in self._changed_from_parent:
                        sf = sf_by_path.get(changed_path)
                        if sf is None:
                            continue
                        changed_specs = specs_by_path.get(changed_path)
                        if changed_specs is None:
                            rt_edges[sf.module_name] = frozenset()
                        else:
                            rt_edges[sf.module_name] = graph._edges_from_specs(
                                sf, changed_specs, rt_lines
                            )
                    graph.__dict__["_cached_runtime_edges_and_lines"] = (
                        rt_edges,
                        rt_lines,
                    )
        return graph

    @cached_property
    def reference_index(self) -> ReferenceIndex:
        """Every scanned module's identifier references, indexed once per snapshot."""

        return ReferenceIndex.from_facts(
            tuple(
                fact
                for module in self.parsed_modules
                for fact in collect_family_items(module, ModuleReferenceFamily)
            )
        )

    @cached_property
    def overlap_class_projections(self) -> tuple[CompactModuleClassProjection, ...]:
        """Overlap-sufficient compact class projections (skips unrelated syntax/method
        facets on virtual modules that have not already collected the full family)."""

        if "compact_class_projections" in self.__dict__:
            return self.compact_class_projections
        reused = self._incremental_class_projections(
            parent_cache_keys=("compact_class_projections", "overlap_class_projections"),
            collect=CompactModuleClassProjectionFamily.collect_raw_overlap_modules,
        )
        if reused is not None:
            return reused
        return tuple(
            CompactModuleClassProjectionFamily.collect_overlap_modules(self.parsed_modules)
        )

    @cached_property
    def overlap_class_index(self) -> CompactClassFamilyIndex:
        if "compact_class_index" in self.__dict__:
            return self.compact_class_index
        previous = self._previous_compact_class_state
        if previous is not None:
            previous_projections, previous_index = previous
            return previous_index.projected(
                previous_projections, self.overlap_class_projections
            )
        return build_compact_class_family_index(self.overlap_class_projections)

    @cached_property
    def class_overlap_verdicts(self) -> ClassOverlapVerdicts:
        """The scan's class-overlap verdicts, re-derived from this source state."""

        return ClassOverlapVerdicts(self.overlap_class_projections, self.overlap_class_index)

    @cached_property
    def declared_receiver_typing(self) -> DeclaredReceiverTyping:
        """Receiver paths typed by this source state's declarations and declared returns."""

        return DeclaredReceiverTyping.from_projections(
            self.compact_class_projections, self.compact_class_index
        )

    @cached_property
    def exact_leaf_method_component_builder(
        self,
    ) -> ExactLeafMethodAncestorPromotionComponentBuilder:
        """Own exact-method proof construction for this source state."""

        return ExactLeafMethodAncestorPromotionComponentBuilder.from_modules(
            self.parsed_modules
        )

    @cached_property
    def exact_method_role_component_builder(self) -> ExactMethodRoleComponentBuilder:
        """Derive ownerless exact roles from this source state's method proof."""

        return ExactMethodRoleComponentBuilder(self.exact_leaf_method_component_builder)

    @cached_property
    def parallel_mirrored_leaf_family_component_builder(
        self,
    ) -> ParallelMirroredLeafFamilyComponentBuilder:
        """Derive role products from this source state's exact-method proof."""

        return ParallelMirroredLeafFamilyComponentBuilder(
            self.exact_leaf_method_component_builder
        )

    @cached_property
    def source_state_id(self) -> str:
        """Return the exact identity of this complete source state: its Python
        sources and the files outside the index the plan has rewritten, which a
        later stage reads as much as it reads the sources."""

        source_files_by_path = {
            source_file.file_path: source_file
            for source_file in self.source_index.files
        }
        return hashlib.blake2s(
            "\0".join(
                (
                    *(
                        f"{file_path}\0{source_files_by_path[file_path].module_name}\0"
                        f"{int(source_files_by_path[file_path].is_package_init)}\0"
                        f"{self.sources_by_file_path[file_path]}"
                        for file_path in sorted(self.sources_by_file_path)
                    ),
                    *(
                        f"text\0{file_path}\0{self.text_files[file_path].identity}"
                        for file_path in sorted(self.text_files)
                    ),
                )
            ).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    @cached_property
    def _derived_class_family_index(self) -> ClassFamilyIndex:
        return self.module_set.fact(ClassFamilyIndex)

    def _existing_class_family_index(self) -> ClassFamilyIndex | None:
        if self.class_family_index is not None:
            return self.class_family_index
        return self.__dict__.get("_derived_class_family_index")

    @property
    def required_class_family_index(self) -> ClassFamilyIndex:
        if self.class_family_index is not None:
            return self.class_family_index
        return self._derived_class_family_index

    def execution_snapshot(self) -> CodemodSourceSnapshot:
        return self

    @classmethod
    def from_source_mapping(
        cls,
        source_by_path: Mapping[str, str],
        *,
        analysis_roots: Iterable[Path] = (),
    ) -> CodemodSourceSnapshot:
        canonical_sources = canonical_source_mapping(source_by_path)
        modules = _parsed_modules_from_source_mapping(
            canonical_sources,
            analysis_roots=analysis_roots,
        )
        return cls.from_modules(ParsedModuleSet(tuple(modules)))

    @classmethod
    def from_indexed_sources(
        cls,
        source_index: SourceIndex,
        source_by_path: Mapping[str, str],
        *,
        class_family_index: ClassFamilyIndex | None = None,
        ast_target_node_cache: Mapping[str, AstTargetNode] | None = None,
    ) -> CodemodSourceSnapshot:
        """Join an existing index to one actual parse of the supplied sources."""
        canonical_sources = canonical_source_mapping(source_by_path)
        modules = tuple(
            source_index.module_path_authority.source_module(
                Path(file_path),
                source,
            ).parse()
            for file_path, source in sorted(canonical_sources.items())
        )
        return cls._from_modules_with_indexes(
            modules,
            class_family_index,
            SourceIndexBuildArtifacts(
                source_index,
                (
                    AstTargetNodeIndex.from_modules(source_index, modules)
                    if ast_target_node_cache is None
                    else AstTargetNodeIndex(ast_target_node_cache)
                ),
            ),
        )

    @classmethod
    @ScanCache.scope()
    def from_modules(
        cls,
        modules: ParsedModuleSet,
        findings: Iterable[RefactorFinding] = (),
        *,
        writable_roots: tuple[Path, ...] = (),
        read_only_paths: tuple[Path, ...] = (),
    ) -> CodemodSourceSnapshot:
        """A snapshot of one module set; `ClassFamilyIndex` is reused if already derived or built lazily on demand."""

        return cls._from_modules_with_indexes(
            modules.modules,
            modules.existing_fact(ClassFamilyIndex),
            build_lazy_source_index_artifacts(modules.modules, tuple(findings)),
            writable_roots=writable_roots,
            read_only_paths=read_only_paths,
        )

    @classmethod
    def _from_modules_with_indexes(
        cls,
        modules: tuple[ParsedModule, ...],
        class_family_index: ClassFamilyIndex | None,
        source_index_artifacts: SourceIndexBuildArtifacts,
        retained_product_flow_repository: SourceProductFlowRepository | None = None,
        text_files: Mapping[str, FileText] | None = None,
        previous_compact_class_state: (
            tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex] | None
        ) = None,
        parent_snapshot: CodemodSourceSnapshot | None = None,
        changed_from_parent: frozenset[str] = frozenset(),
        writable_roots: tuple[Path, ...] = (),
        read_only_paths: tuple[Path, ...] = (),
    ) -> CodemodSourceSnapshot:
        """Build from source and semantic indexes proved for that exact source."""

        nodes_by_id = source_index_artifacts.node_index.nodes_by_target_id
        snapshot = cls(
            source_index=source_index_artifacts.source_index,
            sources_by_file_path={
                module.file_path: module.source for module in modules
            },
            class_family_index=class_family_index,
            module_node_cache={},
            ast_target_node_cache=nodes_by_id,
            ast_target_node_cache_is_partial=(
                len(nodes_by_id) < len(source_index_artifacts.source_index.ast_targets)
            ),
            module_import_graph_cache=None,
            _retained_product_flow_repository=retained_product_flow_repository,
            _previous_compact_class_state=previous_compact_class_state,
            _parent_snapshot=parent_snapshot,
            _changed_from_parent=changed_from_parent,
            text_files={} if text_files is None else text_files,
            writable_roots=writable_roots,
            read_only_paths=read_only_paths,
        )
        snapshot._parsed_modules_by_file_path.update(
            (module.file_path, module) for module in modules
        )
        by_path = snapshot._parsed_modules_by_file_path
        index_files = source_index_artifacts.source_index.files
        if len(by_path) == len(index_files) and all(
            sf.file_path in by_path for sf in index_files
        ):
            snapshot.__dict__["parsed_modules"] = tuple(
                by_path[sf.file_path] for sf in index_files
            )
        return snapshot

    def with_virtual_sources(
        self,
        source_overlay: Mapping[str, str],
    ) -> CodemodSourceSnapshot:
        if not source_overlay:
            return self
        overlay = tuple(sorted(source_overlay.items()))
        projected = self._projected_states.get(overlay)
        if projected is None:
            projected = self._projected_state(source_overlay)
            self._projected_states[overlay] = projected
        return projected

    def _projected_state(
        self,
        source_overlay: Mapping[str, str],
    ) -> CodemodSourceSnapshot:
        projection = self.source_projection(source_overlay)
        if not projection.changed_modules:
            return self
        existing_product_flow = (
            self.__dict__.get("product_flow_repository")
            or self._retained_product_flow_repository
        )
        existing_class_index = self._existing_class_family_index()
        return type(self)._from_modules_with_indexes(
            projection.projected_modules,
            (
                None
                if existing_class_index is None
                else existing_class_index.projected(
                    self.parsed_modules, projection.projected_modules
                )
            ),
            self._source_index_build_artifacts.projected_with_module_overlay(
                projection.projected_modules,
                projection.changed_modules,
            ),
            retained_product_flow_repository=(
                None
                if existing_product_flow is None
                else existing_product_flow.projected_with_source_projection(projection)
            ),
            text_files=self.text_files,
            previous_compact_class_state=self._compact_class_predecessor(),
            parent_snapshot=self,
            changed_from_parent=frozenset(
                module.file_path for module in projection.changed_modules
            ),
            writable_roots=self.writable_roots,
            read_only_paths=self.read_only_paths,
        )

    @cached_property
    def _source_index_build_artifacts(self) -> SourceIndexBuildArtifacts:
        """Recover the exact source-index artifacts already held by this snapshot."""

        cached = self.ast_target_node_cache
        nodes = (
            dict(cached)
            if cached is not None
            else dict(self.ast_target_nodes_by_id)
        )
        return SourceIndexBuildArtifacts(
            source_index=self.source_index,
            node_index=AstTargetNodeIndex(nodes),
        )

    def with_source_file_creations(
        self,
        creations: Iterable[SourceFileCreation],
    ) -> CodemodSourceSnapshot:
        creation_tuple = SourceFileCreation.distinct(creations)
        path_tuple = tuple(creation.file_path for creation in creation_tuple)
        duplicate_paths = SourceFileCreation.conflicting_paths(creation_tuple)
        existing_paths = tuple(
            sorted(set(path_tuple).intersection(self.sources_by_file_path))
        )
        if duplicate_paths or existing_paths:
            conflicting_path = (existing_paths or duplicate_paths)[0]
            conflicting_creation = next(
                creation
                for creation in reversed(creation_tuple)
                if creation.file_path == conflicting_path
            )
            raise CodemodOperationPreflightError(
                CodemodOperationPreflightReport(
                    operation=conflicting_creation.operation_key,
                    status=CodemodPreflightStatus.FAILED,
                    message="Source creation requires one authority per new path",
                    detail=SourceCreationConflictPreflightDetail(
                        duplicate_source_paths=duplicate_paths,
                        existing_source_paths=existing_paths,
                    ),
                    needs=(NeededInput.OPERATION,),
                )
            )
        return self.with_virtual_sources(
            {creation.file_path: creation.source for creation in creation_tuple}
        )

    def without_source_paths(
        self,
        file_paths: Iterable[str],
    ) -> CodemodSourceSnapshot:
        """This source state with the given files removed from it."""

        removed = frozenset(file_paths)
        if not removed:
            return self
        missing = removed.difference(self.sources_by_file_path)
        if missing:
            raise ValueError(
                f"Cannot delete unindexed sources: {tuple(sorted(missing))!r}"
            )
        remaining = tuple(
            module for module in self.parsed_modules if module.file_path not in removed
        )
        existing_class_index = self._existing_class_family_index()
        parent_snapshot = (
            self
            if (
                "compact_class_projections" in self.__dict__
                or "overlap_class_projections" in self.__dict__
                or self._parent_snapshot is None
            )
            else self._parent_snapshot
        )
        changed_from_parent = (
            frozenset() if parent_snapshot is self else self._changed_from_parent
        )
        return type(self)._from_modules_with_indexes(
            remaining,
            (
                None
                if existing_class_index is None
                else existing_class_index.projected(self.parsed_modules, remaining)
            ),
            self._source_index_build_artifacts.projected_with_module_overlay(
                remaining, ()
            ),
            text_files=self.text_files,
            previous_compact_class_state=self._compact_class_predecessor(),
            parent_snapshot=parent_snapshot,
            changed_from_parent=changed_from_parent,
            writable_roots=self.writable_roots,
            read_only_paths=self.read_only_paths,
        )

    def modules_with_source_overlay(
        self,
        source_overlay: Mapping[str, str],
    ) -> tuple[ParsedModule, ...]:
        return self.source_projection(source_overlay).projected_modules

    def source_projection(
        self,
        source_overlay: Mapping[str, str],
    ) -> ParsedModuleSourceProjection:
        return ParsedModuleSourceProjection(
            modules=self.parsed_modules,
            source_overlay_by_file_path=source_overlay,
        )

    @cached_property
    def parsed_modules(self) -> tuple[ParsedModule, ...]:
        return tuple(
            self.parsed_module_for_source_path(source_file.file_path)
            for source_file in self.source_index.files
        )

    @cached_property
    def module_set(self) -> ParsedModuleSet:
        """This state's parses as one set, so its set facts are derived once
        for every operation and proof over this state. Its class-family index is
        the one this snapshot was proved with, so a state projected from its
        parent hands its projected index on rather than deriving it again."""
        modules = ParsedModuleSet(self.parsed_modules)
        existing_class_index = self._existing_class_family_index()
        if existing_class_index is not None:
            modules.with_fact(existing_class_index)
        return modules

    @cached_property
    def source_signatures_by_file_path(self) -> Mapping[str, str]:
        """Exact source signatures for this snapshot, reusing parsed modules."""

        cached = self._parsed_modules_by_file_path
        return {
            file_path: (
                parsed.source_signature
                if (parsed := cached.get(file_path)) is not None
                else CodemodSourceRevision.hash_source(source)
            )
            for file_path, source in self.sources_by_file_path.items()
        }

    def simulate_rewrites(
        self,
        rewrites: Iterable[PlannedSourceRewrite],
        *,
        backend: CodemodBackend | None = None,
    ) -> CodemodSimulationReport:
        return simulate_planned_rewrites(
            self.source_index,
            rewrites,
            self.sources_by_file_path,
            backend=backend,
            known_hashes=self.source_signatures_by_file_path,
        )

    def validate_rewrites(
        self,
        rewrites: Iterable[PlannedSourceRewrite],
        *,
        backend: CodemodBackend | None = None,
    ) -> dict[str, str]:
        return validate_planned_rewrites(
            self.source_index,
            rewrites,
            self.sources_by_file_path,
            backend=backend,
        )

    def preflight_document(
        self,
        document: CodemodPlanDocument,
    ) -> CodemodPlanPreflightReport:
        return document.preflight_snapshot(self)

    def evaluate_guard_suite(
        self,
        guard_suite: ArchitectureGuardSuite,
    ) -> ArchitectureGuardReport:
        return guard_suite.evaluate(
            self.source_index,
            self.sources_by_file_path,
            module_nodes_by_file_path=self.module_nodes_by_file_path,
        )

    def plan_from_findings(
        self,
        findings: Iterable[RefactorFinding],
        *,
        detector_ids: Iterable[str] = (),
        frontier_budget: FindingRecipeFrontierBudget | None = None,
    ) -> FindingRecipePlan:
        return codemod_plan_from_findings(
            findings,
            detector_ids=detector_ids,
            frontier_budget=frontier_budget,
            selector_context=self,
        )

    def source_index_report(self) -> CodemodSourceIndexReport:
        return CodemodSourceIndexReport(self.source_index)

    def resolve_selector(
        self,
        selector: CodemodTargetSelector,
    ) -> CodemodSelectorResolutionReport:
        return CodemodSelectorResolutionReport.from_selector_context(selector, self)

    def target_source_report(
        self,
        selector: CodemodTargetSelector,
    ) -> CodemodTargetSourceReport:
        return CodemodTargetSourceReport.from_selector_context(selector, self)

    def with_simulation(
        self,
        simulation: CodemodSimulationReport,
    ) -> CodemodSourceSnapshot:
        return self.with_virtual_sources(simulation.rewritten_sources)

    def unified_diff(
        self,
        simulation: CodemodSimulationReport,
        *,
        fromfile_prefix: str = "a/",
        tofile_prefix: str = "b/",
    ) -> str:
        return format_codemod_unified_diff(
            simulation,
            self.sources_by_file_path,
            fromfile_prefix=fromfile_prefix,
            tofile_prefix=tofile_prefix,
        )


    @staticmethod
    def _referenced_import_modules_for_parsed(parsed: ParsedModule) -> frozenset[str]:
        referenced: set[str] = set()
        identity = parsed.module_path_identity
        for statement in parsed.fact(ModuleImportStatements).imports:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    parts = alias.name.split(".")
                    for length in range(1, len(parts) + 1):
                        referenced.add(".".join(parts[:length]))
            elif isinstance(statement, ast.ImportFrom):
                resolved = identity.resolve_import_from_module(
                    imported_module=statement.module,
                    level=statement.level,
                )
                if resolved is None:
                    continue
                referenced.add(resolved)
                for alias in statement.names:
                    if alias.name != "*":
                        referenced.add(f"{resolved}.{alias.name}")
        return frozenset(referenced)

    @cached_property
    def _referenced_import_modules_by_path(self) -> dict[str, frozenset[str]]:
        parent = self._parent_snapshot
        if parent is not None:
            parent_map = parent._referenced_import_modules_by_path
            updated = dict(parent_map)
            current_paths = self._parsed_modules_by_file_path
            for removed in parent_map.keys() - current_paths.keys():
                updated.pop(removed, None)
            for path in self._changed_from_parent:
                parsed = current_paths.get(path)
                if parsed is None:
                    updated.pop(path, None)
                else:
                    updated[path] = self._referenced_import_modules_for_parsed(parsed)
            return updated
        return {
            parsed.file_path: self._referenced_import_modules_for_parsed(parsed)
            for parsed in self.parsed_modules
        }

    @cached_property
    def _all_referenced_import_modules(self) -> frozenset[str]:
        """Every module name (including prefixes and submodule targets) named by any
        import statement anywhere in this snapshot (top-level, guarded, or local)."""
        referenced: set[str] = set()
        for names in self._referenced_import_modules_by_path.values():
            referenced.update(names)
        return frozenset(referenced)

    @cached_property
    def _isolated_prelude_creation_paths(self) -> frozenset[str]:
        """Paths newly created over `_parent_snapshot` when every change from the
        parent is an unimported shell-prelude file (empty, docstring, and/or
        `from __future__ import ...` only).

        Any recipe that neither creates nor references another recipe's isolated
        prelude file cannot observe its presence, so its cached derivations on its
        own `rewrite_context(parent)` are provably identical to re-deriving them on
        this combined rewrite snapshot."""
        parent = self._parent_snapshot
        changed = self._changed_from_parent
        if parent is None or not changed:
            return frozenset()
        parent_sources = parent.sources_by_file_path
        parent_referenced = parent._all_referenced_import_modules
        graph = self.module_import_graph
        for file_path in changed:
            if file_path in parent_sources:
                return frozenset()
            module_node = self.module_nodes_by_file_path.get(file_path)
            if module_node is None:
                return frozenset()
            for index, statement in enumerate(module_node.body):
                if (
                    index == 0
                    and isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)
                ):
                    continue
                if (
                    isinstance(statement, ast.ImportFrom)
                    and statement.level == 0
                    and statement.module == "__future__"
                ):
                    continue
                return frozenset()
            module_name = graph.module_name_for_file_path(file_path)
            if module_name is None or module_name in parent_referenced:
                return frozenset()
        return changed

    def recipe_derivation_context(
        self,
        recipe: RefactorRecipe,
    ) -> CodemodSourceSnapshot:
        """The exact source context on which `recipe` derives its preflight, guards,
        edits, deletions, and text changes.

        When this snapshot differs from its parent solely by isolated prelude files
        created by multiple recipes in a batch, reuse `recipe.rewrite_context(parent)`
        (already cached from individual recipe synthesis/simulation) whenever the
        extra files are disjoint from `recipe`'s creations and referenced targets and
        `recipe` preflights cleanly on its own context."""
        isolated = self._isolated_prelude_creation_paths
        parent = self._parent_snapshot
        if not isolated or parent is None:
            return self
        own_paths = frozenset(
            creation.file_path for creation in recipe.source_file_creations(parent)
        )
        other_paths = isolated - own_paths
        if not other_paths:
            return self
        referenced_paths = tuple(
            target.file_path
            for target in recipe.referenced_source_targets()
            if target.file_path is not None
        )
        if any(
            ref in other_paths
            or any(other.endswith(f"/{ref}") for other in other_paths)
            for ref in referenced_paths
        ):
            return self
        candidate = recipe.rewrite_context(parent).execution_snapshot()
        if all(report.status.is_passed for report in recipe.preflight_reports(candidate)):
            return candidate
        return self

    def edit_batch_for_recipes(
        self, recipes: Iterable[RefactorRecipe]
    ) -> NominalEditBatch:
        """Derive original edit records once under this compiler's source context.

        Each recipe's edits derive from this one context, so a recipe that refuses
        stops no other: every refusal is collected and raised together."""
        edits: list[NominalSourceEdit] = []
        refused: list[CodemodOperationPreflightReport] = []
        for recipe in recipes:
            recipe_context = self.recipe_derivation_context(recipe)
            try:
                edits.extend(
                    edit
                    for index, operation in enumerate(recipe.operations)
                    for edit in operation.originated_edits(
                        recipe_context,
                        recipe_id=recipe.recipe_id,
                        plan_item_index=index,
                    )
                )
            except CodemodOperationPreflightError as error:
                refused.extend(error.reports)
        CodemodPlanPreflightReport(tuple(refused)).require_clean()
        return NominalEditBatch(self, tuple(edits))

    def planned_rewrites_for_recipes(
        self,
        recipes: Iterable[RefactorRecipe],
    ) -> tuple[PlannedSourceRewrite, ...]:
        return self.edit_batch_for_recipes(recipes).planned_rewrites

    def _planned_rewrites_from_physical_edits(
        self,
        replacements: tuple[PhysicalSourceEdit, ...],
    ) -> tuple[PlannedSourceRewrite, ...]:
        groups = self._merged_replacement_groups(replacements)
        return tuple(self._planned_rewrite(group) for group in groups)

    def physical_edits_for_recipes(
        self,
        recipes: Iterable[RefactorRecipe],
    ) -> tuple[PhysicalSourceEdit, ...]:
        return self.edit_batch_for_recipes(recipes).physical_edits

    def _materialized_contributors(
        self,
        edit: PhysicalSourceEdit,
    ) -> PhysicalSourceEdit:
        return replace(
            edit,
            contributors=SourceRewriteContributor.merge(
                edit.contributors,
                (
                    origin.contributor_for(edit, self.sources_by_file_path)
                    for origin in edit.origins
                ),
            ),
            origins=(),
        )

    def _merged_replacement_groups(
        self,
        replacements: tuple[PhysicalSourceEdit, ...],
    ) -> tuple[_RecipeReplacementGroup, ...]:
        groups = [
            _RecipeReplacementGroup(
                target=self._smallest_enclosing_target((replacement,)),
                replacements=(replacement,),
            )
            for replacement in replacements
        ]
        changed = True
        while changed:
            changed = False
            merged_groups: list[_RecipeReplacementGroup] = []
            for group in sorted(groups, key=self._group_sort_key):
                if not merged_groups:
                    merged_groups.append(group)
                    continue
                previous = merged_groups[-1]
                if not PlannedRewriteSelectionAuthority.overlaps(
                    previous.target,
                    group.target,
                ):
                    merged_groups.append(group)
                    continue
                merged_groups[-1] = self._merge_groups(previous, group)
                changed = True
            groups = merged_groups
        return sorted_tuple(groups, key=self._group_sort_key)

    def _planned_rewrite(
        self,
        group: _RecipeReplacementGroup,
    ) -> PlannedSourceRewrite:
        target = group.target
        replacement_source = SourceTargetEditor(
            self.sources_by_file_path,
            target,
        ).replacement_source(group.replacements)
        return PlannedSourceRewrite(
            target_id=target.target_id,
            replacement_source=replacement_source,
            rationale=_joined_rationales(
                replacement.rationale for replacement in group.replacements
            ),
            contributors=SourceRewriteContributor.merge(
                *(replacement.contributors for replacement in group.replacements)
            ),
        )

    def _merge_groups(
        self,
        first: _RecipeReplacementGroup,
        second: _RecipeReplacementGroup,
    ) -> _RecipeReplacementGroup:
        replacements = (*first.replacements, *second.replacements)
        return _RecipeReplacementGroup(
            target=self._smallest_enclosing_target(replacements),
            replacements=replacements,
        )

    def _smallest_enclosing_target(
        self,
        replacements: tuple[PhysicalSourceEdit, ...],
    ) -> AstTargetDigest:
        file_paths = {replacement.file_path for replacement in replacements}
        if len(file_paths) != 1:
            raise ValueError("Recipe operation groups must not cross source files")
        file_path = next(iter(file_paths))
        start_line = min(replacement.start_line for replacement in replacements)
        end_line = max(replacement.end_line for replacement in replacements)
        target = self.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            start_line,
            end_line,
        )
        if target is None:
            raise ValueError(
                f"No source-index target encloses {file_path!r} "
                f"lines {start_line}:{end_line}"
            )
        return target

    def _group_sort_key(
        self,
        group: _RecipeReplacementGroup,
    ) -> tuple[str, int, int, str]:
        target = group.target
        return (target.file_path, target.line, target.end_line, target.qualname)

    def context_for_recipe(self, recipe):
        return self.recipe_derivation_context(recipe)



@dataclass(frozen=True)
class _RecipeReplacementGroup:
    target: AstTargetDigest
    replacements: tuple[PhysicalSourceEdit, ...]


@dataclass(frozen=True)
class NominalEditBatch:
    """Original edit records and the source authority which derived them.

    Lowering may merge exact spans into whole-line replacements. Retaining the
    original records preserves their finer provenance for separate proof work.
    This compiler product does not replace document preflight or guards.
    """

    compiler: CodemodSourceSnapshot
    edits: tuple[NominalSourceEdit, ...]

    @cached_property
    def windows(self) -> tuple[SourceEditWindowABC, ...]:
        """Retain both actual coalescence phases under this batch's source authority."""
        nominal_windows = tuple(
            window
            for group in NominalSourceEdit.declaration_groups(
                self.edits, lambda edit: edit
            )
            for window in group[0].resolved_peer_windows(group, self.compiler)
        )
        return tuple(
            window
            for group in NominalSourceEdit.declaration_groups(
                nominal_windows, lambda window: window.physical_edit
            )
            for window in group[0].physical_edit.coalesced_window_peers(
                group, self.compiler
            )
        )

    @cached_property
    def physical_edits(self) -> tuple[PhysicalSourceEdit, ...]:
        return PhysicalSourceEdit.require_compatible(
            tuple(
                self.compiler._materialized_contributors(window.physical_edit)
                for window in self.windows
            )
        )

    @cached_property
    def planned_rewrites(self) -> tuple[PlannedSourceRewrite, ...]:
        return self.compiler._planned_rewrites_from_physical_edits(self.physical_edits)

    def released(
        self,
        *,
        anchor_snapshot: CodemodSourceSnapshot,
    ) -> NominalEditBatch:
        """Drop retained intermediate snapshot references while preserving lowered edits."""
        detached = NominalEditBatch(compiler=anchor_snapshot, edits=self.edits)
        for cached_attr in ("windows", "physical_edits", "planned_rewrites"):
            if cached_attr in self.__dict__:
                detached.__dict__[cached_attr] = self.__dict__[cached_attr]
        return detached


@dataclass(frozen=True)
class SourceRewriteBatchContainer(SourceRewriteReferences):
    """Payload container that resolves its rewrite batch against one source snapshot."""

    @abstractmethod
    def source_rewrite_batch(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PlannedSourceRewrite, ...]:
        raise NotImplementedError


@dataclass(frozen=True)
class RefactorRecipe(SourceRewriteBatchContainer):
    """Executable batch of source rewrites and post-refactor invariants."""

    recipe_id: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    operations: tuple[RefactorRecipeOperation, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(RefactorRecipeOperation),
        default=(),
    )
    guard_suite: ArchitectureGuardSuite = codemod_payload_field(
        ArchitectureGuardSuitePayloadValueCodec(),
        field_name=ARCHITECTURE_GUARDS_PAYLOAD_FIELD,
        default_factory=ArchitectureGuardSuite,
    )
    reason: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(),
        default="",
    )
    authority_claims: tuple[AuthorityClaim, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(AuthorityClaim),
        default=(),
    )

    def has_effective_rewrites(
        self,
        selector_context: CodemodSelectorContext | None,
    ) -> bool:
        if selector_context is None:
            return bool(self.operations)
        if (
            self.created_source_paths(selector_context)
            or self.source_file_deletions(selector_context)
            or self.text_file_changes(selector_context)
        ):
            return True
        return bool(self.source_rewrite_batch(selector_context.execution_snapshot()))

    def with_architecture_guard(
        self,
        rule: ArchitectureGuardRule,
    ) -> RefactorRecipe:
        return replace(self, guard_suite=self.guard_suite.with_rule(rule))

    def with_authority_claim(self, claim: AuthorityClaim) -> RefactorRecipe:
        return replace(self, authority_claims=(*self.authority_claims, claim))

    def active_guard_suite(
        self,
        guard_suite: ArchitectureGuardSuite | None = None,
    ) -> ArchitectureGuardSuite:
        if guard_suite is None:
            return self.guard_suite
        return guard_suite.merge(self.guard_suite)

    def with_operation(
        self,
        operation: RefactorRecipeOperation,
    ) -> RefactorRecipe:
        """Append one exact operation under the recipe rationale policy."""

        resolved_operation = replace(
            operation,
            rationale=operation.rationale or self.reason,
        )
        return replace(
            self,
            operations=(*self.operations, resolved_operation),
        )

    def with_proved_operation(
        self,
        operation: RefactorRecipeOperation,
        context: CodemodSelectorContext,
    ) -> RefactorRecipe:
        """Append one exact operation under the recipe rationale policy and
        prove its source edits once under that resolved rationale."""

        recipe = self.with_operation(operation)
        recipe.operations[-1].resolve_for_context(context).source_edits(context)
        return recipe

    def source_rewrite_batch(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PlannedSourceRewrite, ...]:
        return CodemodPlanDocument(recipes=(self,)).source_rewrite_batch(
            snapshot,
        )

    def created_source_paths(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[str, ...]:
        return tuple(
            creation.file_path for creation in self.source_file_creations(context)
        )

    def source_file_creations(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileCreation, ...]:
        return tuple(
            creation
            for operation in self.operations
            for creation in operation.source_file_creations(context)
        )

    def source_file_deletions(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[SourceFileDeletion, ...]:
        return tuple(
            deletion
            for operation in self.operations
            for deletion in operation.source_file_deletions(context)
        )

    def text_file_changes(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[TextFileChange, ...]:
        return tuple(
            edit
            for operation in self.operations
            for edit in operation.text_file_changes(context)
        )

    def rewrite_context(
        self,
        context: CodemodSelectorContext,
    ) -> CodemodSelectorContext:
        """Current source plus the files this recipe creates, as its edits see it."""

        creations = self.source_file_creations(context)
        if not creations:
            return context
        return context.execution_snapshot().with_source_file_creations(creations)

    def preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        """This recipe's preflight over one state. Synthesis and the document's
        preflight both ask it of the same projected state, so the state keeps
        the answer."""
        return context.retained_operation_derivation(
            (self, RefactorRecipe.preflight_reports),
            lambda: (
                *self.authority_claim_preflight_reports(context),
                *(
                    report
                    for operation in self.operations
                    for report in operation.preflight_reports(context)
                ),
            ),
        )

    def authority_claim_preflight_reports(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        report = self.authority_claim_preflight_report(context)
        return (report,) if report is not None else ()

    def authority_claim_preflight_report(
        self,
        context: CodemodSelectorContext | None,
    ) -> CodemodOperationPreflightReport | None:
        try:
            declared_claims = (
                self.declared_authority_claims(context) if context is not None else ()
            )
        except CodemodOperationPreflightError as error:
            return CodemodOperationPreflightReport(
                operation=AuthorityClaimPayload.field_name,
                status=CodemodPreflightStatus.FAILED,
                message=error.report.message,
                detail=AuthorityClaimDeclarationPreflightDetail(
                    recipe_id=self.recipe_id,
                    declaration_preflight=error.report,
                ),
                needs=error.needs,
            )
        claims = tuple(dict.fromkeys((*self.authority_claims, *declared_claims)))
        if not claims:
            return None
        if context is None:
            return CodemodOperationPreflightReport(
                operation=AuthorityClaimPayload.field_name,
                status=CodemodPreflightStatus.FAILED,
                message=(
                    "generated recipe authority claims require source-index "
                    "preflight context"
                ),
                detail=AuthorityClaimContextPreflightDetail(self.recipe_id),
                needs=(NeededInput.OPERATION,),
            )
        resolver = AuthorityClaimSourceIndexResolver(
            context.source_index,
            declared_claims=declared_claims,
        )
        resolutions = tuple(resolver.resolve(claim) for claim in claims)
        failed_resolutions = tuple(
            resolution for resolution in resolutions if not resolution.is_actionable
        )
        return CodemodOperationPreflightReport(
            operation=AuthorityClaimPayload.field_name,
            status=(
                CodemodPreflightStatus.FAILED
                if failed_resolutions
                else CodemodPreflightStatus.PASSED
            ),
            message=(
                "authority claims unresolved or ambiguous"
                if failed_resolutions
                else "authority claims resolved"
            ),
            detail=AuthorityClaimResolutionPreflightDetail(
                recipe_id=self.recipe_id,
                resolutions=resolutions,
                findings=tuple(
                    unresolved_resolution(
                        self.recipe_id,
                        resolution,
                    )
                    for resolution in failed_resolutions
                ),
            ),
            needs=(NeededInput.OPERATION,) if failed_resolutions else (),
        )

    def declared_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        return tuple(
            claim
            for operation in self.operations
            for claim in operation.declared_authority_claims(context)
        )

    def declared_architecture_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        return tuple(
            rule
            for operation in self.operations
            for rule in operation.declared_architecture_guard_rules(context)
        )

    def with_declared_architecture_guards(
        self,
        context: CodemodSelectorContext,
    ) -> RefactorRecipe:
        return replace(
            self,
            guard_suite=self.guard_suite.merge(
                ArchitectureGuardSuite(self.declared_architecture_guard_rules(context))
            ),
        )

    def effective_authority_claims(
        self,
        context: CodemodSelectorContext | None,
    ) -> tuple[AuthorityClaim, ...]:
        declared_claims = (
            self.declared_authority_claims(context) if context is not None else ()
        )
        return tuple(dict.fromkeys((*self.authority_claims, *declared_claims)))

    def simulate(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        backend: CodemodBackend | None = None,
        guard_suite: ArchitectureGuardSuite | None = None,
    ) -> RefactorRecipeSimulation:
        document_simulation = CodemodPlanDocument(
            recipes=(self,),
            guard_suite=self.active_guard_suite(guard_suite),
        ).simulate(
            snapshot,
            backend=backend,
        )
        return RefactorRecipeSimulation(
            recipe=document_simulation.document.recipes[0],
            preflight_report=document_simulation.preflight_report,
            simulation=document_simulation.simulation,
            architecture_guard_report=document_simulation.architecture_guard_report,
        )


class CodemodPlanRoot(JsonReport):
    """Declared sum boundary for one plan document or staged plan sequence."""

    @classmethod
    def from_json_value(cls, value: JsonValue) -> CodemodPlanRoot:
        if isinstance(value, Mapping):
            if CodemodPlanSequence.payload_bindings().has_field_in(value):
                return CodemodPlanSequence.from_json_value(value)
            synthesized = _synthesized_plan_document_from_envelope(value)
            if synthesized is not None:
                return synthesized
        return CodemodPlanDocument.from_json_value(value)

    @abstractmethod
    def as_sequence(self) -> CodemodPlanSequence:
        """Return the execution-sequence projection of this exact root variant."""

        raise NotImplementedError

    @abstractmethod
    def simulate(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        backend: CodemodBackend | None = None,
    ) -> CodemodPlanDocumentSimulation | CodemodPlanSequenceSimulation:
        """Simulate this plan against one complete source-state authority."""

        raise NotImplementedError



@dataclass(frozen=True)
class CodemodPlanDocument(SourceRewriteBatchContainer, CodemodPlanRoot):
    """Caller-supplied codemod plan plus post-refactor guard invariants."""

    recipes: tuple[RefactorRecipe, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(RefactorRecipe),
        default=(),
    )
    guard_suite: ArchitectureGuardSuite = codemod_payload_field(
        ArchitectureGuardSuitePayloadValueCodec(),
        field_name=ARCHITECTURE_GUARDS_PAYLOAD_FIELD,
        default_factory=ArchitectureGuardSuite,
    )

    @classmethod
    def compose(
        cls,
        documents: Iterable[CodemodPlanDocument],
    ) -> CodemodPlanDocument:
        """Compose normalized plan documents in caller-provided order."""

        document_tuple = tuple(documents)
        return cls(
            recipes=tuple(
                recipe for document in document_tuple for recipe in document.recipes
            ),
            guard_suite=ArchitectureGuardSuite().merge(
                *(document.guard_suite for document in document_tuple)
            ),
        )

    @property
    def has_recipes(self) -> bool:
        return bool(self.recipes)

    def declared_target_file_paths(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> frozenset[str]:
        """File paths statically declared on this document's recipe operations."""
        known = snapshot.sources_by_file_path
        resolved: set[str] = set()
        for recipe in self.recipes:
            for operation in recipe.operations:
                raw = operation.target.file_path
                if not raw:
                    continue
                if raw in known:
                    resolved.add(raw)
                    continue
                candidate = str(Path(raw).resolve())
                if candidate in known:
                    resolved.add(candidate)
        return frozenset(resolved)

    @property
    def has_architecture_guards(self) -> bool:
        return not self.combined_guard_suite.is_empty

    def as_sequence(self) -> CodemodPlanSequence:
        return CodemodPlanSequence.from_document(self)

    @property
    def combined_guard_suite(self) -> ArchitectureGuardSuite:
        return self.guard_suite.merge(*(recipe.guard_suite for recipe in self.recipes))

    def with_declared_architecture_guards(
        self,
        context: CodemodSelectorContext,
    ) -> CodemodPlanDocument:
        return replace(
            self,
            recipes=tuple(
                recipe.with_declared_architecture_guards(
                    context.context_for_recipe(recipe)
                )
                for recipe in self.recipes
            ),
        )

    def source_rewrite_batch(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PlannedSourceRewrite, ...]:
        preflight = self.preflight(snapshot)
        preflight.report.require_clean()
        return preflight.rewrites

    def preflight_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanPreflightReport:
        return self.as_sequence().preflight_snapshot(snapshot)

    def preflight(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanDocumentPreflight:
        return CodemodPlanDocumentPreflight.from_snapshot(self, snapshot)

    def preflight_rewrite_snapshot(
        self,
        rewrite_snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanPreflightReport:
        return CodemodPlanPreflightReport(
            tuple(
                report
                for recipe in self.recipes
                for report in recipe.preflight_reports(
                    rewrite_snapshot.recipe_derivation_context(recipe)
                )
            )
        )

    def rewrite_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> CodemodSourceSnapshot:
        return snapshot.with_source_file_creations(self.source_file_creations(snapshot))

    def source_file_creations(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[SourceFileCreation, ...]:
        return tuple(
            creation
            for recipe in self.recipes
            for creation in recipe.source_file_creations(snapshot)
        )

    def source_file_deletions(
        self,
        snapshot: CodemodSelectorContext,
    ) -> tuple[SourceFileDeletion, ...]:
        return tuple(
            deletion
            for recipe in self.recipes
            for deletion in recipe.source_file_deletions(
                snapshot.context_for_recipe(recipe)
            )
        )

    def text_file_changes(
        self,
        snapshot: CodemodSelectorContext,
    ) -> tuple[TextFileChange, ...]:
        return tuple(
            edit
            for recipe in self.recipes
            for edit in recipe.text_file_changes(
                snapshot.context_for_recipe(recipe)
            )
        )

    @ScanCache.scope()
    def simulate(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        backend: CodemodBackend | None = None,
    ) -> CodemodPlanDocumentSimulation:
        return self.preflight(snapshot).simulate(backend=backend)


@dataclass(frozen=True)
class CodemodPlanDocumentPreflight:
    """One document, its rewrite snapshot, and the proof required to simulate it."""

    document: CodemodPlanDocument
    base_snapshot: CodemodSourceSnapshot
    rewrite_snapshot: CodemodSourceSnapshot
    report: CodemodPlanPreflightReport

    edit_batch: NominalEditBatch | None

    @property
    def rewrites(self) -> tuple[PlannedSourceRewrite, ...]:
        return self.required_edit_batch.planned_rewrites

    @property
    def required_edit_batch(self) -> NominalEditBatch:
        """Require the successful compilation, never an empty failure fallback."""
        self.report.require_clean()
        if self.edit_batch is None:
            raise ValueError("Clean document preflight requires a compiled edit batch")
        return self.edit_batch

    @property
    def touched_file_paths(self) -> frozenset[str]:
        """Every file path this clean preflight rewrites, creates, deletes, or edits as text."""
        return frozenset(
            (
                *(edit.file_path for edit in self.required_edit_batch.physical_edits),
                *(
                    creation.file_path
                    for creation in self.document.source_file_creations(self.base_snapshot)
                ),
                *(
                    deletion.file_path
                    for deletion in self.document.source_file_deletions(self.rewrite_snapshot)
                ),
                *(
                    change.file_path
                    for change in self.document.text_file_changes(self.rewrite_snapshot)
                ),
            )
        )

    def validate_rewrites(
        self,
        *,
        backend: CodemodBackend | None = None,
    ) -> None:
        """Validate rewritten syntax, lexical scopes, and import cycles without building `after_snapshot`."""
        edit_batch = self.required_edit_batch
        rewritten_sources = edit_batch.compiler.validate_rewrites(
            edit_batch.planned_rewrites,
            backend=backend,
        )
        self.base_snapshot.module_import_graph.require_no_newly_introduced_cycles_for_sources(
            rewritten_sources
        )
        require_no_uncovered_cross_repo_consumers(
            tuple(self.rewrite_snapshot.parsed_modules),
            rewritten_sources,
            frozenset(
                deletion.file_path
                for deletion in self.document.source_file_deletions(self.rewrite_snapshot)
            ),
            tuple(recipe.recipe_id for recipe in self.document.recipes),
            writable_roots=self.base_snapshot.writable_roots,
        )

    @classmethod
    def compose_disjoint(
        cls,
        preflights: Iterable[CodemodPlanDocumentPreflight],
    ) -> CodemodPlanDocumentPreflight:
        """Combine clean, disjoint-file preflights over one shared snapshot into one wave."""
        preflight_tuple = tuple(preflights)
        if not preflight_tuple:
            raise ValueError("compose_disjoint requires at least one preflight")
        if len(preflight_tuple) == 1:
            return preflight_tuple[0]
        base_snapshot = preflight_tuple[0].base_snapshot
        if any(preflight.base_snapshot is not base_snapshot for preflight in preflight_tuple[1:]):
            raise ValueError("compose_disjoint requires preflights over the same base_snapshot")
        seen_touched: set[str] = set()
        overlapping: set[str] = set()
        for preflight in preflight_tuple:
            touched = preflight.touched_file_paths
            overlapping.update(seen_touched.intersection(touched))
            seen_touched.update(touched)
        if overlapping:
            raise ValueError(
                "compose_disjoint requires disjoint touched files; overlapping path(s): "
                + ", ".join(sorted(overlapping))
            )
        combined_document = CodemodPlanDocument.compose(
            preflight.document for preflight in preflight_tuple
        )
        combined_creations = tuple(
            creation
            for preflight in preflight_tuple
            for creation in preflight.document.source_file_creations(base_snapshot)
        )
        combined_rewrite_snapshot = (
            base_snapshot.with_source_file_creations(combined_creations)
            if combined_creations
            else base_snapshot
        )
        combined_edits = tuple(
            edit
            for preflight in preflight_tuple
            for edit in preflight.required_edit_batch.edits
        )
        combined_report = CodemodPlanPreflightReport(
            tuple(
                report
                for preflight in preflight_tuple
                for report in preflight.report.reports
            )
        )
        return cls(
            document=combined_document,
            base_snapshot=base_snapshot,
            rewrite_snapshot=combined_rewrite_snapshot,
            report=combined_report,
            edit_batch=NominalEditBatch(combined_rewrite_snapshot, combined_edits),
        )

    @classmethod
    @ScanCache.scope()
    def from_snapshot(
        cls,
        document: CodemodPlanDocument,
        snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanDocumentPreflight:
        document = replace(
            document,
            recipes=tuple(
                replace(
                    recipe,
                    operations=tuple(
                        operation.resolve_for_context(snapshot)
                        for operation in recipe.operations
                    ),
                )
                for recipe in document.recipes
            ),
        )
        recipe_ids = tuple(recipe.recipe_id for recipe in document.recipes)
        creations = document.source_file_creations(snapshot)
        creation_write_report = snapshot.read_only_write_report(
            (creation.file_path for creation in creations),
            recipe_ids,
        )
        if creation_write_report is not None:
            return cls(
                document=document,
                base_snapshot=snapshot,
                rewrite_snapshot=snapshot,
                report=CodemodPlanPreflightReport((creation_write_report,)),
                edit_batch=None,
            )
        rewrite_snapshot = document.rewrite_snapshot(snapshot)
        report = document.preflight_rewrite_snapshot(rewrite_snapshot)
        edit_batch = None
        if report.is_clean:
            try:
                document = document.with_declared_architecture_guards(rewrite_snapshot)
                candidate = rewrite_snapshot.edit_batch_for_recipes(document.recipes)
                # Lower now: compilation failures still belong to preflight.
                candidate.planned_rewrites
                touched_paths = (
                    *(edit.file_path for edit in candidate.physical_edits),
                    *(creation.file_path for creation in creations),
                    *(
                        deletion.file_path
                        for deletion in document.source_file_deletions(rewrite_snapshot)
                    ),
                    *(
                        change.file_path
                        for change in document.text_file_changes(rewrite_snapshot)
                    ),
                )
                read_only_report = snapshot.read_only_write_report(
                    touched_paths,
                    recipe_ids,
                )
                if read_only_report is not None:
                    report = CodemodPlanPreflightReport((*report.reports, read_only_report))
                else:
                    edit_batch = candidate
            except CodemodOperationPreflightError as error:
                report = CodemodPlanPreflightReport((*report.reports, *error.reports))
        return cls(
            document=document,
            base_snapshot=snapshot,
            rewrite_snapshot=rewrite_snapshot,
            report=report,
            edit_batch=edit_batch,
        )

    @ScanCache.scope()
    def simulate(
        self,
        *,
        backend: CodemodBackend | None = None,
    ) -> CodemodPlanDocumentSimulation:
        edit_batch = self.required_edit_batch
        simulation = (
            edit_batch.compiler.simulate_rewrites(
                edit_batch.planned_rewrites,
                backend=backend,
            )
            .with_creations(self.document.source_file_creations(self.base_snapshot))
            .with_deletions(self.document.source_file_deletions(self.rewrite_snapshot))
            .with_text_file_rewrites(
                TextFileChange.rewrites(self.document.text_file_changes(self.rewrite_snapshot))
            )
            .with_base_snapshot(self.base_snapshot)
        )
        after_snapshot_projection = CodemodAfterSnapshotProjection(
            base_snapshot=self.rewrite_snapshot,
            source_overlay_by_file_path=simulation.rewritten_sources,
            deleted_file_paths=simulation.deleted_file_paths,
            text_file_rewrites=simulation.text_file_rewrites,
        )
        active_guard_suite = self.document.combined_guard_suite
        architecture_guard_report = (
            active_guard_suite.clean_report()
            if active_guard_suite.is_empty
            else after_snapshot_projection.snapshot.evaluate_guard_suite(
                active_guard_suite
            )
        )
        candidate = CodemodPlanDocumentSimulation(
            document=self.document,
            edit_batch=edit_batch,
            preflight_report=self.report,
            simulation=simulation,
            architecture_guard_report=architecture_guard_report,
            after_snapshot_projection=after_snapshot_projection,
        )
        reports: list[CodemodOperationPreflightReport] = []
        for recipe in self.document.recipes:
            for operation in recipe.operations:
                try:
                    reports.extend(operation.simulation_reports(candidate))
                except CodemodOperationPreflightError as error:
                    reports.append(error.report)
        before_parsed_modules = tuple(self.rewrite_snapshot.parsed_modules)
        after_parsed_modules = tuple(after_snapshot_projection.snapshot.parsed_modules)
        recipe_ids = tuple(recipe.recipe_id for recipe in self.document.recipes)
        composed = composed_import_report(
            before_parsed_modules,
            after_parsed_modules,
            frozenset((*simulation.rewritten_sources, *simulation.deleted_file_paths)),
            recipe_ids,
        )
        if composed is not None:
            reports.append(composed)
        cross_repo = cross_repo_consumer_report(
            before_parsed_modules,
            simulation.rewritten_sources,
            frozenset(simulation.deleted_file_paths),
            recipe_ids,
            writable_roots=self.base_snapshot.writable_roots,
        )
        if cross_repo is not None:
            reports.append(cross_repo)
        if ChangedCallBindingProof.has_candidate_signature_changes(
            before_parsed_modules,
            after_parsed_modules,
        ):
            binding = ChangedCallBindingProof(
                self.rewrite_snapshot.product_flow_repository,
                after_snapshot_projection.snapshot.product_flow_repository,
                after_parsed_modules,
                before_parsed_modules,
            ).report()
            if binding is not None:
                reports.append(binding)
        if not reports:
            return candidate
        return replace(
            candidate,
            preflight_report=CodemodPlanPreflightReport((*self.report.reports, *reports)),
        )


@dataclass(frozen=True)
class _ProjectedCodemodPayloadRecord(CodemodPayloadRecord):
    """Payload record that decodes declared fields while ignoring sibling report metadata."""

    @classmethod
    def from_json_value(cls, value: JsonValue) -> Self:
        return cls.from_payload_fields(cls.payload_fields(value))


@dataclass(frozen=True)
class _SynthesizedPlanDocumentWrapper(_ProjectedCodemodPayloadRecord):
    """Typed envelope wrapping one ready-to-apply CodemodPlanDocument."""

    document: CodemodPlanDocument = codemod_payload_field(
        PayloadRecordValueCodec(CodemodPlanDocument)
    )


@dataclass(frozen=True)
class _SynthesizedClassPlanEnvelope(_ProjectedCodemodPayloadRecord):
    """Typed envelope emitted by `--codemod-synthesize-class-plan --json`."""

    finding_recipe_plan: _SynthesizedPlanDocumentWrapper | None = codemod_payload_field(
        PayloadRecordValueCodec(_SynthesizedPlanDocumentWrapper),
        default=None,
    )
    document: CodemodPlanDocument | None = codemod_payload_field(
        PayloadRecordValueCodec(CodemodPlanDocument),
        default=None,
    )
    classes: tuple[_SynthesizedPlanDocumentWrapper, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(_SynthesizedPlanDocumentWrapper),
        default=(),
    )

    def resolved_document(self) -> CodemodPlanDocument | None:
        if self.finding_recipe_plan is not None:
            return self.finding_recipe_plan.document
        if self.document is not None:
            return self.document
        if self.classes:
            return CodemodPlanDocument.compose(
                entry.document for entry in self.classes
            )
        return None


def _synthesized_plan_document_from_envelope(
    value: Mapping[str, JsonValue],
) -> CodemodPlanDocument | None:
    """Extract a ready-to-apply CodemodPlanDocument from a synthesized CLI JSON envelope."""

    if CodemodPlanDocument.payload_bindings().has_field_in(value):
        return None
    if not _SynthesizedClassPlanEnvelope.payload_bindings().has_field_in(value):
        return None
    return _SynthesizedClassPlanEnvelope.from_json_value(
        cast(JsonObject, value)
    ).resolved_document()


@dataclass(frozen=True)
class CodemodPlanSequence(SourceRewriteBatchContainer, CodemodPlanRoot):
    """Ordered codemod documents resolved against each prior simulated stage."""

    documents: tuple[CodemodPlanDocument, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(CodemodPlanDocument),
        field_name="stages",
        default=(),
    )

    @classmethod
    def from_operations(
        cls, operations: Iterable[RefactorRecipeOperation],
    ) -> CodemodPlanSequence:
        """Re-prove each operation against the preceding operation's output."""

        return cls(documents=tuple(
            CodemodPlanDocument(recipes=(RefactorRecipe(
                recipe_id=f"stage-{index}-{operation.operation_key()}",
                operations=(operation,),
            ),))
            for index, operation in enumerate(operations, start=1)
        ))

    @classmethod
    def compose(
        cls,
        sequences: Iterable[CodemodPlanRoot],
    ) -> CodemodPlanSequence:
        """Compose plan documents or existing sequences as ordered replay stages."""

        sequence_tuple = tuple(sequences)
        return cls(
            documents=tuple(
                document
                for sequence in sequence_tuple
                for document in sequence.as_sequence().documents
            )
        )

    @classmethod
    def from_document(cls, document: CodemodPlanDocument) -> CodemodPlanSequence:
        return cls(documents=(document,))

    def as_sequence(self) -> CodemodPlanSequence:
        return self

    @property
    def guard_suite(self) -> ArchitectureGuardSuite:
        return ArchitectureGuardSuite().merge(
            *(document.combined_guard_suite for document in self.documents)
        )

    @property
    def has_recipes(self) -> bool:
        return any(document.has_recipes for document in self.documents)

    @property
    def has_architecture_guards(self) -> bool:
        return not self.guard_suite.is_empty

    @property
    def requires_source_snapshot(self) -> bool:
        return self.has_recipes or self.has_architecture_guards

    @property
    def has_multiple_stages(self) -> bool:
        return len(self.documents) > 1

    def referenced_authority_claims(self) -> tuple[AuthorityClaim, ...]:
        return tuple(
            dict.fromkeys(
                claim
                for document in self.documents
                for recipe in document.recipes
                for claim in recipe.authority_claims
            )
        )

    def explicit_source_paths(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    *(
                        target.file_path
                        for target in self.referenced_source_targets()
                        if target.file_path is not None
                    ),
                    *(
                        claim.file_path
                        for claim in self.referenced_authority_claims()
                        if claim.file_path
                    ),
                )
            )
        )

    @property
    def source_dependency_scope(self) -> CodemodSourceDependencyScope:
        """Derive aggregate proof coverage from operation declarations."""

        return CodemodSourceDependencyScope.compose(
            operation.source_dependency_scope
            for document in self.documents
            for recipe in document.recipes
            for operation in recipe.operations
        )

    @property
    def requires_complete_source_snapshot(self) -> bool:
        return (
            self.has_architecture_guards
            or not self.source_dependency_scope.permits_fast_snapshot
            or any(
                target.file_path is None for target in self.referenced_source_targets()
            )
            or any(not claim.file_path for claim in self.referenced_authority_claims())
        )

    def source_rewrite_batch(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PlannedSourceRewrite, ...]:
        if self.has_multiple_stages:
            raise ValueError(
                "multi-stage codemod plans must be simulated as a sequence"
            )
        if not self.documents:
            return ()
        return self.documents[0].source_rewrite_batch(snapshot)

    def preflight_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanPreflightReport:
        active_snapshot = snapshot
        reports: list[CodemodOperationPreflightReport] = []
        for document in self.documents:
            preflight = document.preflight(active_snapshot)
            if preflight.report.preflight_failed:
                reports.extend(preflight.report.reports)
                break
            stage = preflight.simulate()
            reports.extend(stage.preflight_report.reports)
            if stage.preflight_report.preflight_failed:
                break
            active_snapshot = stage.required_after_snapshot
        return CodemodPlanPreflightReport(tuple(reports))

    @ScanCache.scope()
    def simulate(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        backend: CodemodBackend | None = None,
    ) -> CodemodPlanSequenceSimulation:
        active_snapshot = snapshot
        stage_reports: list[CodemodPlanSequenceStageReport] = []
        total_stages = len(self.documents)
        for stage_index, document in enumerate(self.documents, start=1):
            if total_stages > 1:
                stage_label = (
                    document.recipes[0].recipe_id
                    if document.recipes
                    else f"stage-{stage_index}"
                )
                CodemodProgress.phase(f"stage {stage_index}/{total_stages}: {stage_label}")
            before_snapshot = active_snapshot
            stage = document.simulate(
                before_snapshot,
                backend=backend,
            )
            stage.preflight_report.require_clean()
            active_snapshot = stage.required_after_snapshot
            stage_reports.append(
                self._stage_report(stage, before_snapshot, active_snapshot)
            )
        return self._materialize_sequence_simulation(
            stage_reports=tuple(stage_reports),
            base_snapshot=snapshot,
            final_snapshot=active_snapshot,
            check_cycles=True,
            transactional_summary=None,
        )

    @staticmethod
    def _stage_report(
        stage: CodemodPlanDocumentSimulation,
        before_snapshot: CodemodSourceSnapshot,
        after_snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanSequenceStageReport:
        return CodemodPlanSequenceStageReport(
            document_simulation=stage,
            before_source_index=before_snapshot.source_index,
            after_source_index=after_snapshot.source_index,
        )

    def materialize_proved_stages(
        self,
        *,
        stage_reports: tuple[CodemodPlanSequenceStageReport, ...],
        base_snapshot: CodemodSourceSnapshot,
        final_snapshot: CodemodSourceSnapshot,
        check_cycles: bool = True,
    ) -> CodemodPlanSequenceSimulation:
        """Combine already-proved sequential stage reports into one sequence simulation."""
        return self._materialize_sequence_simulation(
            stage_reports=stage_reports,
            base_snapshot=base_snapshot,
            final_snapshot=final_snapshot,
            check_cycles=check_cycles,
            transactional_summary=None,
        )

    def _materialize_sequence_simulation(
        self,
        *,
        stage_reports: tuple[CodemodPlanSequenceStageReport, ...],
        base_snapshot: CodemodSourceSnapshot,
        final_snapshot: CodemodSourceSnapshot,
        check_cycles: bool,
        transactional_summary: TransactionalApplySummary | None,
    ) -> CodemodPlanSequenceSimulation:
        materialized_sequence = replace(
            self,
            documents=tuple(
                stage.document_simulation.document for stage in stage_reports
            ),
        )
        simulation = CodemodSimulationReport.from_sequential_reports(
            tuple(stage.document_simulation.simulation for stage in stage_reports),
        )
        if check_cycles:
            final_snapshot.module_import_graph.require_no_newly_introduced_cycles(
                base_snapshot.module_import_graph,
                changed_file_paths=simulation.rewritten_sources,
            )
            if len(stage_reports) > 1:
                composed = composed_import_report(
                    tuple(base_snapshot.parsed_modules),
                    tuple(final_snapshot.parsed_modules),
                    frozenset(
                        (*simulation.rewritten_sources, *simulation.deleted_file_paths)
                    ),
                    tuple(
                        recipe.recipe_id
                        for document in materialized_sequence.documents
                        for recipe in document.recipes
                    ),
                )
                if composed is not None:
                    CodemodPlanPreflightReport((composed,)).require_clean()
        return CodemodPlanSequenceSimulation(
            sequence=materialized_sequence,
            preflight_report=CodemodPlanPreflightReport(
                tuple(
                    report
                    for stage in stage_reports
                    for report in stage.document_simulation.preflight_report.reports
                )
            ),
            stage_reports=stage_reports,
            final_snapshot=final_snapshot,
            simulation=simulation,
            architecture_guard_report=materialized_sequence.guard_suite.evaluate(
                final_snapshot.source_index,
                final_snapshot.sources_by_file_path,
            ),
            transactional_summary=transactional_summary,
        )

    @ScanCache.scope()
    def simulate_transactional(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        backend: CodemodBackend | None = None,
    ) -> CodemodPlanSequenceSimulation:
        """Apply every passing recipe greedily in memory, dropping only failing recipes."""

        all_recipes = tuple(
            (document, recipe)
            for document in self.documents
            for recipe in document.recipes
        )
        total_recipes = len(all_recipes)
        total_ops = sum(len(recipe.operations) for _, recipe in all_recipes)
        try:
            full = self.simulate(snapshot, backend=backend)
            if full.is_clean:
                return replace(
                    full,
                    transactional_summary=TransactionalApplySummary.from_outcome(
                        kept_ops=total_ops,
                        total_ops=total_ops,
                        kept_recipes=total_recipes,
                        total_recipes=total_recipes,
                        dropped=(),
                    ),
                )
        except (CodemodOperationPreflightError, ValueError, SyntaxError) as error:
            CodemodProgress.phase(
                f"transactional full-plan rejected ({type(error).__name__}); isolating recipes"
            )

        active_snapshot = snapshot
        kept_stages: list[CodemodPlanSequenceStageReport] = []
        dropped: list[DroppedCodemodRecipe] = []
        kept_ops = 0
        kept_recipes = 0

        for recipe_index, (document, recipe) in enumerate(all_recipes, start=1):
            if total_recipes > 1:
                CodemodProgress.phase(
                    f"transactional {recipe_index}/{total_recipes}: {recipe.recipe_id}"
                )
            single_doc = replace(document, recipes=(recipe,))
            before_snapshot = active_snapshot
            try:
                stage = single_doc.simulate(before_snapshot, backend=backend)
                stage.preflight_report.require_clean()
                if not stage.is_clean:
                    violations = stage.architecture_guard_report.violations
                    first_violation = (
                        str(violations[0]) if violations else "architecture guard failed"
                    )
                    raise ValueError(first_violation)
                candidate_snapshot = stage.required_after_snapshot
                candidate_snapshot.module_import_graph.require_no_newly_introduced_cycles(
                    before_snapshot.module_import_graph,
                    changed_file_paths=stage.simulation.rewritten_sources,
                )
                active_snapshot = candidate_snapshot
                kept_stages.append(
                    self._stage_report(stage, before_snapshot, active_snapshot)
                )
                kept_ops += len(recipe.operations)
                kept_recipes += 1
            except (CodemodOperationPreflightError, ValueError, SyntaxError) as error:
                reason = " ".join(str(error).split())
                if len(reason) > 220:
                    reason = reason[:217] + "..."
                dropped.append(
                    DroppedCodemodRecipe(
                        recipe_id=recipe.recipe_id,
                        operation_count=len(recipe.operations),
                        reason=reason or "failed verification",
                    )
                )

        summary = TransactionalApplySummary.from_outcome(
            kept_ops=kept_ops,
            total_ops=total_ops,
            kept_recipes=kept_recipes,
            total_recipes=total_recipes,
            dropped=tuple(dropped),
        )
        return self._materialize_sequence_simulation(
            stage_reports=tuple(kept_stages),
            base_snapshot=snapshot,
            final_snapshot=active_snapshot,
            check_cycles=False,
            transactional_summary=summary,
        )


@dataclass(frozen=True)
class CodemodParseValidationReport(DataclassJsonReport):
    """Parse validation metadata for a simulated rewrite batch."""

    backend: CodemodBackend
    validated_file_paths: tuple[str, ...]
    parse_valid: bool


@dataclass(frozen=True)
class CodemodSimulationReport(DataclassJsonReport):
    """Result of simulating planned rewrites without writing files."""

    rewrites: tuple[SimulatedSourceRewrite, ...]
    rewritten_sources: dict[str, str] = field(
        metadata=json_report_field_metadata(included=False)
    )
    parse_validation: CodemodParseValidationReport
    base_revisions: tuple[CodemodSourceRevision, ...]
    deleted_file_paths: tuple[str, ...] = ()
    text_file_rewrites: tuple[TextFileRewrite, ...] = json_report_field(
        included=False, default=()
    )

    def __post_init__(self) -> None:
        rewritten_deletions = frozenset(self.deleted_file_paths).intersection(
            self.rewritten_sources
        )
        if rewritten_deletions:
            raise PhysicalSourceEditConflictError(
                "A deleted source cannot also be rewritten: "
                f"{tuple(sorted(rewritten_deletions))!r}"
            )
        indexed_text_paths = frozenset(self.text_file_rewrite_by_path).intersection(
            {*self.rewritten_sources, *self.deleted_file_paths}
        )
        if indexed_text_paths:
            raise ValueError(
                "A Python source cannot also be a text file edit: "
                f"{tuple(sorted(indexed_text_paths))!r}"
            )
        revision_paths = tuple(revision.file_path for revision in self.base_revisions)
        if len(revision_paths) != len(frozenset(revision_paths)):
            raise ValueError("Codemod source revisions require unique file paths")
        if not frozenset(self.changed_file_paths).issubset(revision_paths):
            raise ValueError(
                "Codemod source revisions must cover every changed file"
            )

    @classmethod
    def from_sequential_reports(
        cls,
        reports: Iterable[CodemodSimulationReport],
    ) -> CodemodSimulationReport:
        """Compose reports only when every source revision proves the sequence."""

        report_tuple = tuple(reports)
        if not report_tuple:
            return cls(
                rewrites=(),
                rewritten_sources={},
                parse_validation=CodemodParseValidationReport(
                    backend=CodemodBackend.AST_SPAN,
                    validated_file_paths=(),
                    parse_valid=True,
                ),
                base_revisions=(),
            )
        backends = frozenset(report.parse_validation.backend for report in report_tuple)
        if len(backends) != 1:
            raise ValueError("Sequential codemod reports require one backend")
        initial_revisions: dict[str, CodemodSourceRevision] = {}
        active_source_hashes: dict[str, str | None] = {}
        rewritten_sources: dict[str, str] = {}
        deleted_file_paths: set[str] = set()
        text_file_rewrites: dict[str, TextFileRewrite] = {}
        validated_file_paths: set[str] = set()
        for report in report_tuple:
            for revision in report.base_revisions:
                active_hash = active_source_hashes.setdefault(
                    revision.file_path,
                    revision.source_hash,
                )
                if active_hash != revision.source_hash:
                    raise ValueError(
                        "Codemod report sequence has a stale source transition for "
                        f"{revision.file_path!r}"
                    )
                initial_revisions.setdefault(revision.file_path, revision)
            for file_path, source in report.rewritten_sources.items():
                active_source_hashes[file_path] = CodemodSourceRevision.hash_source(
                    source
                )
                rewritten_sources[file_path] = source
                deleted_file_paths.discard(file_path)
            for file_path in report.deleted_file_paths:
                active_source_hashes[file_path] = None
                rewritten_sources.pop(file_path, None)
                deleted_file_paths.add(file_path)
            for rewrite in report.text_file_rewrites:
                active_source_hashes[rewrite.file_path] = CodemodSourceRevision.from_sources(
                    rewrite.file_path, rewrite.after.sources(rewrite.file_path)
                ).source_hash
                first = text_file_rewrites.get(rewrite.file_path, rewrite)
                text_file_rewrites[rewrite.file_path] = replace(first, after=rewrite.after)
            validated_file_paths.update(report.parse_validation.validated_file_paths)
        # A file the sequence created and later deleted was never on disk: absent
        # at the base and absent at the end is no deletion.
        deleted_file_paths.difference_update(
            file_path
            for file_path, revision in initial_revisions.items()
            if revision.source_hash is None
        )
        backend = report_tuple[0].parse_validation.backend
        return cls(
            rewrites=tuple(
                rewrite for report in report_tuple for rewrite in report.rewrites
            ),
            rewritten_sources=rewritten_sources,
            parse_validation=CodemodParseValidationReport(
                backend=backend,
                validated_file_paths=tuple(sorted(validated_file_paths)),
                parse_valid=all(
                    report.parse_validation.parse_valid for report in report_tuple
                ),
            ),
            base_revisions=tuple(
                initial_revisions[file_path] for file_path in sorted(initial_revisions)
            ),
            deleted_file_paths=tuple(sorted(deleted_file_paths)),
            text_file_rewrites=tuple(
                text_file_rewrites[file_path] for file_path in sorted(text_file_rewrites)
            ),
        )

    def with_creations(
        self,
        creations: Iterable[SourceFileCreation],
    ) -> CodemodSimulationReport:
        """The same rewrites, plus each created source file no rewrite fills, as its
        creation declares it: an empty `__init__.py` is written although no edit
        touches it."""

        unfilled = {
            creation.file_path: creation.source
            for creation in creations
            if creation.file_path not in self.rewritten_sources
        }
        if not unfilled:
            return self
        return replace(self, rewritten_sources={**self.rewritten_sources, **unfilled})

    def with_deletions(
        self,
        deletions: Iterable[SourceFileDeletion],
    ) -> CodemodSimulationReport:
        """The same rewrites, plus the source files the document deletes."""

        deleted = tuple(sorted({deletion.file_path for deletion in deletions}))
        if not deleted:
            return self
        return replace(
            self,
            deleted_file_paths=tuple(sorted({*self.deleted_file_paths, *deleted})),
        )

    def with_text_file_rewrites(
        self,
        rewrites: Iterable[TextFileRewrite],
    ) -> CodemodSimulationReport:
        """The same rewrites, plus the files outside the source index it edits."""

        rewrite_tuple = tuple(rewrites)
        if not rewrite_tuple:
            return self
        return replace(
            self,
            text_file_rewrites=(*self.text_file_rewrites, *rewrite_tuple),
            base_revisions=(
                *self.base_revisions,
                *CodemodSourceRevision.capture(
                    {
                        file_path: text
                        for rewrite in rewrite_tuple
                        for file_path, text in rewrite.before.sources(rewrite.file_path).items()
                    },
                    required_paths=(rewrite.file_path for rewrite in rewrite_tuple),
                ),
            ),
        )

    def with_base_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> CodemodSimulationReport:
        return replace(
            self,
            base_revisions=CodemodSourceRevision.capture(
                {**snapshot.sources_by_file_path, **self.text_file_sources_before},
                required_paths=self.changed_file_paths,
                known_hashes=(
                    snapshot.source_signatures_by_file_path
                    if not self.text_file_sources_before
                    else {
                        path: sig
                        for path, sig in snapshot.source_signatures_by_file_path.items()
                        if path not in self.text_file_sources_before
                    }
                ),
            ),
        )

    @cached_property
    def text_file_rewrite_by_path(self) -> Mapping[str, TextFileRewrite]:
        return {rewrite.file_path: rewrite for rewrite in self.text_file_rewrites}

    @property
    def text_file_sources_before(self) -> Mapping[str, str]:
        return {
            file_path: text
            for rewrite in self.text_file_rewrites
            for file_path, text in rewrite.before.sources(rewrite.file_path).items()
        }

    @property
    def removed_file_paths(self) -> frozenset[str]:
        """Every file the writer deletes: dissolved Python sources and carried data
        leaving its source."""

        return frozenset(self.deleted_file_paths).union(
            rewrite.file_path
            for rewrite in self.text_file_rewrites
            if not rewrite.after.sources(rewrite.file_path)
        )

    @property
    def written_sources(self) -> Mapping[str, str]:
        """Every file the writer installs: Python sources and text file edits."""

        return {
            **self.rewritten_sources,
            **{
                file_path: text
                for rewrite in self.text_file_rewrites
                for file_path, text in rewrite.after.sources(rewrite.file_path).items()
            },
        }

    @cached_property
    def base_revision_by_file_path(self) -> Mapping[str, CodemodSourceRevision]:
        return {revision.file_path: revision for revision in self.base_revisions}

    def require_current_sources(self, *, encoding: str = "utf-8") -> None:
        for revision in self.base_revisions:
            revision.require_path_state(encoding=encoding)

    @json_report_property()
    def applied_rewrite_count(self) -> int:
        return len(self.rewrites)

    @json_report_property()
    def changed_file_paths(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    *self.rewritten_sources,
                    *self.deleted_file_paths,
                    *self.text_file_rewrite_by_path,
                }
            )
        )

    def rewritten_source(self, file_path: str) -> str | None:
        """The file's source after the rewrite; None when the rewrite deletes it."""

        if file_path in self.removed_file_paths:
            return None
        return self.written_sources[file_path]

    @cached_property
    def rewritten_source_digest(self) -> str:
        return hashlib.blake2s(
            "\0".join(
                f"{file_path}\0{self.rewritten_source(file_path)}"
                for file_path in self.changed_file_paths
            ).encode("utf-8"),
            digest_size=16,
        ).hexdigest()


@dataclass(frozen=True)
class CodemodAfterSnapshotProjection:
    """Lazy source snapshot produced by one simulated codemod document."""

    base_snapshot: CodemodSourceSnapshot
    source_overlay_by_file_path: Mapping[str, str]
    deleted_file_paths: tuple[str, ...] = ()
    text_file_rewrites: tuple[TextFileRewrite, ...] = ()

    def released(
        self,
        *,
        anchor_snapshot: CodemodSourceSnapshot,
    ) -> CodemodAfterSnapshotProjection:
        """Drop retained intermediate snapshot references in favor of the long-lived anchor snapshot."""
        detached = CodemodAfterSnapshotProjection(
            base_snapshot=anchor_snapshot,
            source_overlay_by_file_path={},
            deleted_file_paths=self.deleted_file_paths,
            text_file_rewrites=self.text_file_rewrites,
        )
        if "source_state_id" in self.__dict__:
            detached.__dict__["source_state_id"] = self.__dict__["source_state_id"]
        return detached

    @cached_property
    def source_state_id(self) -> str:
        if (
            not self.deleted_file_paths
            and not self.text_file_rewrites
            and all(
                path in self.base_snapshot.sources_by_file_path
                for path in self.source_overlay_by_file_path
            )
        ):
            source_files_by_path = {
                source_file.file_path: source_file
                for source_file in self.base_snapshot.source_index.files
            }
            sources = self.base_snapshot.sources_by_file_path
            overlay = self.source_overlay_by_file_path
            text_files = self.base_snapshot.text_files
            return hashlib.blake2s(
                "\0".join(
                    (
                        *(
                            f"{file_path}\0{source_files_by_path[file_path].module_name}\0"
                            f"{int(source_files_by_path[file_path].is_package_init)}\0"
                            f"{overlay.get(file_path, sources[file_path])}"
                            for file_path in sorted(sources)
                        ),
                        *(
                            f"text\0{file_path}\0{text_files[file_path].identity}"
                            for file_path in sorted(text_files)
                        ),
                    )
                ).encode("utf-8"),
                digest_size=16,
            ).hexdigest()
        return self.snapshot.source_state_id

    @cached_property
    def snapshot(self) -> CodemodSourceSnapshot:
        result = (
            self.base_snapshot.with_virtual_sources(self.source_overlay_by_file_path)
            .without_source_paths(self.deleted_file_paths)
            .with_text_file_rewrites(self.text_file_rewrites)
        )
        if "source_state_id" in self.__dict__:
            result.__dict__["source_state_id"] = self.__dict__["source_state_id"]
        return result


@dataclass(frozen=True)
class SourceRewriteSimulationResult(DataclassJsonReport):
    """Shared result envelope for executable source rewrite simulations."""

    simulation: CodemodSimulationReport
    architecture_guard_report: ArchitectureGuardReport

    preflight_report: CodemodPlanPreflightReport

    @property
    def guard_subject(self) -> str:
        return "Codemod simulation"

    @json_report_property()
    def is_clean(self) -> bool:
        return self.preflight_report.is_clean and self.architecture_guard_report.is_clean

    def unified_diff(
        self,
        source_by_path: Mapping[str, str],
        *,
        fromfile_prefix: str = "a/",
        tofile_prefix: str = "b/",
    ) -> str:
        return format_codemod_unified_diff(
            self.simulation,
            source_by_path,
            fromfile_prefix=fromfile_prefix,
            tofile_prefix=tofile_prefix,
        )

    def apply(self, *, require_clean: bool = True) -> tuple[str, ...]:
        self.preflight_report.require_clean()
        if require_clean and not self.is_clean:
            raise ValueError(
                f"{self.guard_subject} still violates "
                f"{self.architecture_guard_report.violation_count} "
                "architecture guard(s)"
            )
        return apply_codemod_simulation(self.simulation)

    def simulation_payload(self) -> JsonObject:
        return SourceRewriteSimulationResult.report_bindings().payload(self)


@dataclass(frozen=True)
class RefactorRecipeSimulation(SourceRewriteSimulationResult):
    """Simulation result for one refactor recipe."""

    recipe: RefactorRecipe

    @property
    def guard_subject(self) -> str:
        return f"Recipe {self.recipe.recipe_id!r}"


@dataclass(frozen=True)
class CodemodPlanDocumentSimulation(SourceRewriteSimulationResult):
    """Simulation result for an entire codemod plan document."""

    document: CodemodPlanDocument
    after_snapshot_projection: CodemodAfterSnapshotProjection = json_report_field(
        included=False
    )

    edit_batch: NominalEditBatch = json_report_field(included=False)

    def __post_init__(self) -> None:
        if self.architecture_guard_report.rules != (
            self.document.combined_guard_suite.rules
        ):
            raise ValueError("document simulation guard evidence has different rules")

    @property
    def required_after_snapshot(self) -> CodemodSourceSnapshot:
        return self.after_snapshot_projection.snapshot

    def without_retained_snapshot(
        self,
        *,
        anchor_snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanDocumentSimulation:
        """Return a copy that drops the retained intermediate before/after snapshot references."""
        return replace(
            self,
            edit_batch=self.edit_batch.released(anchor_snapshot=anchor_snapshot),
            after_snapshot_projection=self.after_snapshot_projection.released(
                anchor_snapshot=anchor_snapshot
            ),
        )

    def with_additional_clean_guard_report(
        self,
        additional_report: ArchitectureGuardReport,
    ) -> CodemodPlanDocumentSimulation:
        """Compose already-proved clean guards without replaying source edits."""

        if not self.is_clean or not additional_report.is_clean:
            raise ValueError("guard report composition requires clean evidence")
        guarded_document = replace(
            self.document,
            guard_suite=self.document.guard_suite.merge(
                ArchitectureGuardSuite(additional_report.rules)
            ),
        )
        return replace(
            self,
            document=guarded_document,
            architecture_guard_report=(
                guarded_document.combined_guard_suite.clean_report()
            ),
        )


@dataclass(frozen=True)
class CodemodDocumentSimulationCarrier:
    """Record surface for results backed by one codemod document simulation."""

    document_simulation: CodemodPlanDocumentSimulation


@dataclass(frozen=True)
class CodemodPlanSequenceStageReport(
    CodemodDocumentSimulationCarrier,
    DataclassJsonReport,
):
    """One staged codemod document plus source indexes before and after it."""

    document_simulation: CodemodPlanDocumentSimulation = field(
        metadata=json_report_field_metadata(flattened=True)
    )
    before_source_index: SourceIndex
    after_source_index: SourceIndex

    def without_retained_snapshot(
        self,
        *,
        anchor_snapshot: CodemodSourceSnapshot,
    ) -> CodemodPlanSequenceStageReport:
        """Drop retained intermediate snapshot references from this committed stage report."""
        return replace(
            self,
            document_simulation=self.document_simulation.without_retained_snapshot(
                anchor_snapshot=anchor_snapshot
            ),
        )


@dataclass(frozen=True)
class DroppedCodemodRecipe(DataclassJsonReport):
    """One recipe dropped during transactional --drop-failing bulk apply."""

    recipe_id: str
    operation_count: int
    reason: str


@dataclass(frozen=True)
class TransactionalApplySummary(DataclassJsonReport):
    """Outcome summary for transactional --drop-failing bulk apply."""

    kept_ops: int
    total_ops: int
    kept_recipes: int
    total_recipes: int
    dropped: tuple[DroppedCodemodRecipe, ...] = ()

    @classmethod
    def from_outcome(
        cls,
        *,
        kept_ops: int,
        total_ops: int,
        kept_recipes: int,
        total_recipes: int,
        dropped: tuple[DroppedCodemodRecipe, ...],
    ) -> TransactionalApplySummary:
        return cls(
            kept_ops=kept_ops,
            total_ops=total_ops,
            kept_recipes=kept_recipes,
            total_recipes=total_recipes,
            dropped=dropped,
        )

    def summary_line(self) -> str:
        dropped_ops = self.total_ops - self.kept_ops
        return (
            f"Transactional apply: Kept {self.kept_ops}/{self.total_ops} ops "
            f"({self.kept_recipes}/{self.total_recipes} recipes), dropped {dropped_ops}"
        )

    def format_detail_lines(self, *, max_items: int = 10) -> list[str]:
        lines = [self.summary_line()]
        for item in self.dropped[:max_items]:
            lines.append(
                f"  - dropped `{item.recipe_id}` ({item.operation_count} op(s)): {item.reason}"
            )
        if len(self.dropped) > max_items:
            lines.append(
                f"  - ... and {len(self.dropped) - max_items} more dropped recipe(s)"
            )
        return lines


@dataclass(frozen=True)
class CodemodPlanSequenceSimulation(SourceRewriteSimulationResult):
    """Simulation result for an ordered codemod plan sequence."""

    sequence: CodemodPlanSequence
    final_snapshot: CodemodSourceSnapshot = json_report_field(included=False)
    stage_reports: tuple[CodemodPlanSequenceStageReport, ...] = json_report_field(
        field_name="stages",
        default=(),
    )
    transactional_summary: TransactionalApplySummary | None = None

    def __post_init__(self) -> None:
        if self.architecture_guard_report.rules != self.sequence.guard_suite.rules:
            raise ValueError("sequence simulation guard evidence has different rules")

    @property
    def stages(self) -> tuple[CodemodPlanDocumentSimulation, ...]:
        return tuple(stage.document_simulation for stage in self.stage_reports)

    @json_report_property()
    def stage_count(self) -> int:
        return len(self.stage_reports)

    @json_report_property()
    def final_source_index(self) -> SourceIndex:
        return self.final_snapshot.source_index

    def continuation_report_from_findings(
        self,
        findings: Iterable[RefactorFinding],
        *,
        detector_ids: Iterable[str] = (),
    ) -> CodemodPlanSequenceContinuationReport:
        finding_tuple = tuple(findings)
        detector_id_tuple = tuple(detector_ids)
        return CodemodPlanSequenceContinuationReport(
            sequence=self.sequence,
            source_index=self.final_snapshot.source_index,
            findings=finding_tuple,
            plan=self.final_snapshot.plan_from_findings(
                finding_tuple,
                detector_ids=detector_id_tuple,
            ),
        )

    def execution_payload(self) -> JsonObject:
        """Project execution evidence without serializing internal source indexes."""

        return {
            "sequence": json_report_object(self.sequence),
            "stage_count": len(self.stage_reports),
            "stages": tuple(
                json_report_object(stage.document_simulation) for stage in self.stage_reports
            ),
            **self.simulation_payload(),
        }

    def transactional_detail_lines(self) -> tuple[str, ...]:
        if self.transactional_summary is None:
            return ()
        return tuple(self.transactional_summary.format_detail_lines())

    def is_empty_transactional_drop(self) -> bool:
        return (
            self.transactional_summary is not None
            and self.transactional_summary.total_ops > 0
            and self.transactional_summary.kept_ops == 0
        )

    def project_finding_plan_document(
        self,
        plan: FindingRecipePlan,
    ) -> tuple[FindingRecipePlan, CodemodPlanDocumentSimulation]:
        """Project one executed sequence back onto the finding plan and document simulation."""

        planned_specs = tuple(
            (recipe.recipe_id, recipe.operations)
            for recipe in plan.document.recipes
        )
        if self.transactional_summary is None:
            if len(self.stage_reports) != 1:
                raise ValueError(
                    "finding plan execution requires exactly one sequence stage"
                )
            simulated_document = self.stage_reports[0].document_simulation.document
            if (
                tuple(
                    (recipe.recipe_id, recipe.operations)
                    for recipe in simulated_document.recipes
                )
                != planned_specs
            ):
                raise ValueError("sequence simulation does not execute the finding plan")
            return plan, self.stage_reports[0].document_simulation

        planned_set = frozenset(planned_specs)
        simulated_docs = tuple(
            stage.document_simulation.document
            for stage in self.stage_reports
        )
        for doc in simulated_docs:
            for recipe in doc.recipes:
                if (recipe.recipe_id, recipe.operations) not in planned_set:
                    raise ValueError(
                        "sequence simulation does not execute the finding plan"
                    )
        kept_document = (
            CodemodPlanDocument.compose(simulated_docs)
            if simulated_docs
            else CodemodPlanDocument()
        )
        kept_plan = replace(plan, document=kept_document)
        if len(self.stage_reports) == 1:
            return kept_plan, self.stage_reports[0].document_simulation
        return kept_plan, CodemodPlanDocumentSimulation(
            document=kept_document,
            edit_batch=NominalEditBatch(self.final_snapshot, ()),
            preflight_report=self.preflight_report,
            simulation=self.simulation,
            architecture_guard_report=self.architecture_guard_report,
            after_snapshot_projection=CodemodAfterSnapshotProjection(
                base_snapshot=self.final_snapshot,
                source_overlay_by_file_path={},
            ),
        )


@dataclass(frozen=True)
class CodemodPlanSequenceContinuationReport(DataclassJsonReport):
    """Executable continuation plan synthesized from a staged final source state."""

    sequence: CodemodPlanSequence
    source_index: SourceIndex = field(
        metadata=json_report_field_metadata(included=False)
    )
    findings: tuple[RefactorFinding, ...]
    plan: FindingRecipePlan = json_report_field(
        field_name="finding_recipe_plan"
    )

    @json_report_property()
    def finding_count(self) -> int:
        return len(self.findings)

    @json_report_property()
    def continuation_stage_count(self) -> int:
        if self.plan.document.has_recipes:
            return 1
        return 0

    @json_report_property()
    def has_continuation_stage(self) -> bool:
        return bool(self.continuation_stage_count)

    @json_report_property()
    def continuation_sequence(self) -> CodemodPlanSequence:
        if not self.has_continuation_stage:
            return CodemodPlanSequence()
        return CodemodPlanSequence.from_document(self.plan.document)

    @json_report_property()
    def extended_sequence(self) -> CodemodPlanSequence:
        if not self.has_continuation_stage:
            return self.sequence
        return replace(
            self.sequence,
            documents=(*self.sequence.documents, self.plan.document),
        )


class FindingRecipeCandidatePairDisposition(StrEnum):
    """Physical and semantic compatibility of two executable recipes."""

    COMPATIBLE = "compatible"
    CONFLICTING = "conflicting"
    UNPROVED = "unproved"

    @property
    def compatible(self) -> bool:
        return self is type(self).COMPATIBLE

    @property
    def unproved(self) -> bool:
        return self is type(self).UNPROVED


@dataclass(frozen=True)
class FindingRecipeCandidatePairAssessment(DataclassJsonReport):
    """One pairwise compatibility proof used by batch evaluation."""

    left_index: int = field(
        metadata=json_report_field_metadata(field_name="left_candidate_index")
    )
    right_index: int = field(
        metadata=json_report_field_metadata(field_name="right_candidate_index")
    )
    disposition: FindingRecipeCandidatePairDisposition
    reason: str

    @property
    def edge(self) -> tuple[int, int]:
        return (self.left_index, self.right_index)


class FindingRecipeSetDisposition(StrEnum):
    """Physical proof state of one recipe set simulation."""

    EMPTY_BATCH = "empty_batch"
    CLEAN = "clean"
    CONFLICTING = "conflicting"
    UNPROVED = "unproved"

    @property
    def proved(self) -> bool:
        return self in {type(self).EMPTY_BATCH, type(self).CLEAN}

    @property
    def conflicting(self) -> bool:
        return self is type(self).CONFLICTING

    @property
    def clean(self) -> bool:
        return self is type(self).CLEAN

    @property
    def unproved(self) -> bool:
        return self is type(self).UNPROVED


@dataclass(frozen=True)
class FindingRecipeSetAssessment(DataclassJsonReport):
    """Architecture-guarded simulation evidence for one recipe set."""

    candidate_indices: tuple[int, ...]
    disposition: FindingRecipeSetDisposition
    reason: str
    rewritten_file_paths: tuple[str, ...] = ()
    rewritten_source_digest: str = ""

    @classmethod
    def from_clean_document_simulation(
        cls,
        candidate_indices: tuple[int, ...],
        document_simulation: CodemodPlanDocumentSimulation,
    ) -> FindingRecipeSetAssessment:
        """Project public proof evidence from one clean document simulation."""

        if not document_simulation.is_clean:
            raise ValueError("clean recipe-set evidence requires a clean simulation")
        simulation = document_simulation.simulation
        return cls(
            candidate_indices=candidate_indices,
            disposition=FindingRecipeSetDisposition.CLEAN,
            reason="the recipe set simulates with clean architecture guards",
            rewritten_file_paths=simulation.changed_file_paths,
            rewritten_source_digest=simulation.rewritten_source_digest,
        )

    def require_matches_document_simulation(
        self,
        document_simulation: CodemodPlanDocumentSimulation,
    ) -> None:
        expected_assessment = type(self).from_clean_document_simulation(
            self.candidate_indices,
            document_simulation,
        )
        if self != expected_assessment:
            raise ValueError("recipe-set assessment does not describe its simulation")

    @property
    def proved(self) -> bool:
        return self.disposition.proved


@dataclass(frozen=True)
class FindingRecipeSetSimulation:
    """Internal source result paired with its public proof assessment."""

    assessment: FindingRecipeSetAssessment
    document_simulation: CodemodPlanDocumentSimulation | None = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if self.document_simulation is None:
            if self.assessment.disposition.clean:
                raise ValueError("clean recipe-set evidence lost its simulation")
            return
        self.assessment.require_matches_document_simulation(self.document_simulation)

    @property
    def required_document_simulation(self) -> CodemodPlanDocumentSimulation:
        if self.document_simulation is None:
            raise RuntimeError("recipe-set result has no proved document simulation")
        return self.document_simulation


def _finding_estimated_loc(finding: RefactorFinding) -> int:
    """Estimated removable LOC for leverage ordering and refusal accounting."""

    delta = finding.metrics.impact_delta
    if delta is None:
        return 0
    return max(
        0,
        int(delta.upper_bound_removable_loc or delta.lower_bound_removable_loc or 0),
    )


_REFUSAL_BACKTICK_RE = re.compile(r"`[^`]+`")
_REFUSAL_SINGLE_QUOTE_RE = re.compile(r"'[^']+'")
_REFUSAL_PATH_LINE_RE = re.compile(r"\b[\w./-]+\.py:\d+\b")
_REFUSAL_LINE_REF_RE = re.compile(r":\d+\b")


def _normalize_refusal_reason(reason: str) -> str:
    """Collapse symbol/file/line-specific refusal strings into a stable histogram pattern."""

    collapsed = " ".join(reason.split())
    collapsed = _REFUSAL_BACKTICK_RE.sub("`<symbol>`", collapsed)
    collapsed = _REFUSAL_SINGLE_QUOTE_RE.sub("'<symbol>'", collapsed)
    collapsed = _REFUSAL_PATH_LINE_RE.sub("<file>:<line>", collapsed)
    collapsed = _REFUSAL_LINE_REF_RE.sub(":<line>", collapsed)
    return collapsed[:160]


@dataclass(frozen=True)
class RefusalReasonBucket(DataclassJsonReport):
    """One aggregated refusal pattern ranked by lost removable LOC."""

    reason_pattern: str
    count: int
    lost_loc: int
    detectors: tuple[str, ...]
    sample_reason: str


@dataclass(frozen=True)
class FindingRecipeFrontierBudget(DataclassJsonReport):
    """Explicit finite budget for exact current-state branch enumeration and simulation."""

    max_candidate_batches: int = 256
    max_synthesis_seconds: float | None = 45.0
    max_simulation_seconds: float | None = 45.0

    def __post_init__(self) -> None:
        if self.max_candidate_batches < 1:
            raise ValueError("trajectory branch budget must be at least 1")
        if self.max_synthesis_seconds is not None and self.max_synthesis_seconds <= 0:
            raise ValueError("synthesis wall-clock budget must be positive")
        if self.max_simulation_seconds is not None and self.max_simulation_seconds <= 0:
            raise ValueError("simulation wall-clock budget must be positive")


class FindingRecipeTrajectoryObstacleKind(StrEnum):
    """Typed reason an exact current-state trajectory frontier is unavailable."""

    CANDIDATE_SIMULATION = "candidate_simulation"
    PAIR_COMPOSITION = "pair_composition"
    BATCH_SIMULATION = "batch_simulation"
    ENUMERATION_BUDGET = "enumeration_budget"


@dataclass(frozen=True)
class FindingRecipeTrajectoryObstacle(DataclassJsonReport):
    """One proof obligation preventing an exact trajectory frontier."""

    kind: FindingRecipeTrajectoryObstacleKind
    finding_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class FindingRecipeProofObstacle(DataclassJsonReport):
    """One nominal declaration's failed proof for a finding-backed recipe."""

    executable_declaration_type: type[object] = field(
        metadata=json_report_field_metadata(included=False)
    )
    reason: str
    needs: tuple[NeededInput, ...] = json_report_field(default=(), included=False)
    """The input that would close this proof, when one can."""

    @json_report_property(field_name="executable_declaration")
    def executable_declaration_name(self) -> str:
        return self.executable_declaration_type.__name__


@dataclass(frozen=True)
class FindingRecipeSynthesisRecord(DataclassJsonReport):
    """Recipe-synthesis outcome for one finding."""

    finding: RefactorFinding = json_report_field(included=False)
    evaluation: FindingRecipeEvaluation = json_report_field(included=False)
    action_keys: tuple[FindingRecipeActionKey, ...] = ()

    @json_report_property()
    def proposal_preflight(self) -> CodemodPlanPreflightReport | None:
        return self.evaluation.proposal_preflight

    @json_report_property()
    def proposal(self) -> RefactorRecipe | None:
        """A retained blocked proposal; executable selection uses recipe instead."""
        return self.evaluation.proposal

    @json_report_property()
    def status(self) -> FindingRecipeSynthesisStatus:
        return self.evaluation.status

    @json_report_property()
    def needs(self) -> tuple[NeededInput, ...]:
        """The kinds of input this finding's fix needs before NRA can apply it."""

        return self.evaluation.needs

    @json_report_property()
    def finding_id(self) -> str:
        return self.finding.stable_id

    @json_report_property()
    def detector_id(self) -> str:
        return self.finding.detector_id

    @json_report_property()
    def title(self) -> str:
        return self.finding.title

    @json_report_property()
    def summary(self) -> str:
        return self.finding.summary

    @json_report_property()
    def capability_gap(self) -> str:
        return self.finding.capability_gap

    @json_report_property()
    def reason(self) -> str:
        return self.evaluation.rejection_reason or self.status.default_reason

    @property
    def need_prompt(self) -> FindingNeedPrompt | None:
        """What this finding's fix still needs, as the reader's next move; None
        once a candidate carries or covers it."""

        if self.status.candidate or self.status.covered:
            return None
        return FindingNeedPrompt.of(self.finding, self.needs, self.reason)

    @json_report_property()
    def next_step(self) -> str:
        """The command or source location that moves this finding next: never a
        bare status word."""

        prompt = self.need_prompt
        return "" if prompt is None else prompt.next_step

    @property
    def evidence_selector(self) -> FindingEvidenceTargetSelector:
        return FindingEvidenceTargetSelector(finding_ids=(self.finding_id,))

    @json_report_property()
    def recipe_id(self) -> str:
        return self.evaluation.recipe_id

    @json_report_property(field_name="recipe")
    def recipe(self) -> RefactorRecipe | None:
        return self.evaluation.recipe

    @property
    def candidate_recipes(self) -> tuple[RefactorRecipe, ...]:
        return self.evaluation.candidate_recipes

    @json_report_property()
    def proof_obstacles(self) -> tuple[FindingRecipeProofObstacle, ...]:
        return self.evaluation.proof_obstacles

    @json_report_property(field_name="evaluation_declaration")
    def evaluation_declaration_name(self) -> str:
        return self.evaluation.evaluation_declaration_name

    @json_report_property()
    def conflict_evidence(self) -> CurrentSnapshotRecipeConflictEvidence | None:
        return self.evaluation.conflict_evidence

    @json_report_property()
    def planning_horizon(self) -> FindingRecipePlanningHorizon:
        return self.evaluation.planning_horizon

    @json_report_property()
    def refactor_concept(self) -> str:
        concept_type = self.evaluation.refactor_concept_type
        if concept_type is None:
            return ""
        return concept_type.concept_key()


@dataclass(frozen=True)
class FindingRecipePlanCandidate:
    """One executable recipe observed in the current source snapshot."""

    record: FindingRecipeSynthesisRecord

    @property
    def finding_id(self) -> str:
        return self.record.finding_id

    @property
    def stable_identity_key(
        self,
    ) -> tuple[tuple[tuple[str, str], ...], str, str]:
        """Canonicalize traversal without assigning semantic precedence."""

        return (
            tuple(
                sorted(
                    (action_key.file_path, action_key.subject_name)
                    for action_key in self.record.action_keys
                )
            ),
            self.finding_id,
            self.record.recipe_id,
        )


@dataclass(frozen=True)
class FindingRecipeTrajectoryBranch(
    CodemodDocumentSimulationCarrier,
    DataclassJsonReport,
):
    """One clean current-state transition without recommendation semantics."""

    document_simulation: CodemodPlanDocumentSimulation = field(
        metadata=json_report_field_metadata(included=False)
    )
    finding_ids: tuple[str, ...]
    assessment: FindingRecipeSetAssessment

    def __post_init__(self) -> None:
        self.assessment.require_matches_document_simulation(self.document_simulation)

    @json_report_property()
    def candidate_indices(self) -> tuple[int, ...]:
        return self.assessment.candidate_indices

    @json_report_property()
    def document(self) -> CodemodPlanDocument:
        return self.document_simulation.document


@dataclass(frozen=True)
class FindingRecipeTrajectoryFrontier(DataclassJsonReport):
    """All proved current-state transitions or explicit incompleteness evidence."""

    budget: FindingRecipeFrontierBudget
    branches: tuple[FindingRecipeTrajectoryBranch, ...] = ()
    obstacles: tuple[FindingRecipeTrajectoryObstacle, ...] = ()

    @json_report_property()
    def complete(self) -> bool:
        return not self.obstacles

    @json_report_property()
    def branch_count(self) -> int:
        return len(self.branches)


@dataclass(frozen=True)
class FindingRecipeCandidateBatchEnumeration:
    """Bounded enumeration result that never presents truncation as completeness."""

    candidate_index_batches: tuple[tuple[int, ...], ...]
    truncated: bool

    @classmethod
    def from_batches(
        cls,
        batches: Iterable[tuple[int, ...]],
        *,
        truncated: bool,
    ) -> FindingRecipeCandidateBatchEnumeration:
        return cls(candidate_index_batches=tuple(batches), truncated=truncated)


@dataclass(frozen=True)
class CurrentSnapshotRecipeConflictEvidence(DataclassJsonReport):
    """Non-selecting evidence for one connected recipe conflict."""

    component_candidate_indices: tuple[int, ...]
    component_finding_ids: tuple[str, ...]
    candidate_assessments: tuple[FindingRecipeSetAssessment, ...]
    pair_assessments: tuple[FindingRecipeCandidatePairAssessment, ...]


@dataclass(frozen=True)
class ActionFrontierBucket(DataclassJsonReport):
    """One typed input bucket on the synthesis frontier with its owner and next action."""

    kind: NeededInput
    count: int
    sample_finding_ids: tuple[str, ...] = ()

    @json_report_property()
    def bucket(self) -> str:
        return self.kind.bucket

    @json_report_property()
    def supplied_by(self) -> str:
        return self.kind.supplied_by

    @json_report_property()
    def action(self) -> str:
        return self.kind.action


@dataclass(frozen=True)
class ActionFrontierCluster(DataclassJsonReport):
    """One impact-ranked cluster of findings (direct plus covered blast radius)."""

    bucket: str
    detector_id: str
    direct_count: int
    covered_count: int
    total_count: int
    share_of_total_pct: float
    sample_finding_ids: tuple[str, ...] = ()
    sample_reason: str = ""


@dataclass(frozen=True)
class SynthesisActionFrontier(DataclassJsonReport):
    """Impact-ranked execution frontier so agents attack the biggest clusters instead of salami-slicing."""

    ready_to_apply_count: int
    owner_picks_count: int
    nra_backlog_count: int
    source_overhaul_count: int
    total_findings: int = 0
    covered_by_candidate_count: int = 0
    ready_share_pct: float = 0.0
    top_clusters: tuple[ActionFrontierCluster, ...] = ()
    buckets: tuple[ActionFrontierBucket, ...] = ()
    next_steps: tuple[str, ...] = ()

    @staticmethod
    def _is_tiny_wave(
        ready_total: int,
        total_findings: int,
        ready_share_pct: float,
        largest_non_ready_count: int,
    ) -> bool:
        """Whether ready_to_apply is a tiny sliver beside a much larger unblocked cluster."""

        if ready_total <= 0 or total_findings < 20 or ready_share_pct >= 5.0:
            return False
        return largest_non_ready_count >= max(10, 3 * ready_total)

    @classmethod
    def from_report(
        cls,
        report: FindingRecipeSynthesisReport,
    ) -> SynthesisActionFrontier:
        total_findings = len(report.records)
        finding_ids_by_need: dict[NeededInput, list[str]] = {
            need: [] for need in NeededInput
        }
        record_by_id = {record.finding_id: record for record in report.records}
        direct_ids: dict[tuple[str, str], list[str]] = {}
        sample_reason: dict[tuple[str, str], str] = {}
        covered_counts: Counter[tuple[str, str]] = Counter()
        covered_total = 0
        ready_covered = 0

        def _record_bucket(record: FindingRecipeSynthesisRecord) -> str:
            if record.status.candidate:
                return "ready_to_apply"
            if record.needs:
                return record.needs[0].bucket
            return "other"

        for record in report.records:
            for need in record.needs:
                finding_ids_by_need[need].append(record.finding_id)
            if record.status.covered:
                covered_total += 1
                carrier: FindingRecipeSynthesisRecord | None = (
                    record_by_id.get(record.evaluation.covering_finding_id)
                    if record.evaluation.covering_finding_id
                    else None
                )
                if carrier is None:
                    for token in record.reason.replace("(", " ").replace(")", " ").split():
                        if token in record_by_id:
                            carrier = record_by_id[token]
                            break
                if carrier is not None:
                    key = (_record_bucket(carrier), carrier.detector_id)
                    if carrier.status.candidate:
                        ready_covered += 1
                else:
                    key = ("ready_to_apply", record.detector_id)
                    ready_covered += 1
                covered_counts[key] += 1
                continue
            key = (_record_bucket(record), record.detector_id)
            direct_ids.setdefault(key, []).append(record.finding_id)
            if key not in sample_reason and record.reason:
                sample_reason[key] = record.reason[:180]

        all_keys = set(direct_ids) | set(covered_counts)
        clusters = sorted(
            (
                ActionFrontierCluster(
                    bucket=bucket,
                    detector_id=detector_id,
                    direct_count=len(direct_ids.get((bucket, detector_id), ())),
                    covered_count=covered_counts.get((bucket, detector_id), 0),
                    total_count=(
                        len(direct_ids.get((bucket, detector_id), ()))
                        + covered_counts.get((bucket, detector_id), 0)
                    ),
                    share_of_total_pct=(
                        round(
                            100.0
                            * (
                                len(direct_ids.get((bucket, detector_id), ()))
                                + covered_counts.get((bucket, detector_id), 0)
                            )
                            / total_findings,
                            1,
                        )
                        if total_findings
                        else 0.0
                    ),
                    sample_finding_ids=tuple(
                        direct_ids.get((bucket, detector_id), ())[:5]
                    ),
                    sample_reason=sample_reason.get((bucket, detector_id), ""),
                )
                for bucket, detector_id in all_keys
            ),
            key=lambda cluster: (
                -cluster.total_count,
                -cluster.direct_count,
                cluster.detector_id,
                cluster.bucket,
            ),
        )
        top_clusters = tuple(clusters[:12])

        buckets = tuple(
            ActionFrontierBucket(
                kind=need,
                count=len(ids),
                sample_finding_ids=tuple(ids[:10]),
            )
            for need in NeededInput
            if (ids := finding_ids_by_need[need])
        )
        owner_picks_count = sum(
            bucket.count
            for bucket in buckets
            if bucket.bucket == NeededInput.OWNER_PICK.bucket
        )
        nra_backlog_count = sum(
            bucket.count
            for bucket in buckets
            if bucket.bucket == NeededInput.PROOF.bucket
        )
        source_overhaul_count = sum(
            bucket.count
            for bucket in buckets
            if bucket.bucket == NeededInput.SOURCE_CHANGE.bucket
        )

        ready_total = report.candidate_count + ready_covered
        ready_share_pct = (
            round(100.0 * ready_total / total_findings, 1) if total_findings else 0.0
        )
        largest_non_ready = next(
            (cluster for cluster in top_clusters if cluster.bucket != "ready_to_apply"),
            None,
        )

        steps: list[str] = []
        step_num = 1
        if largest_non_ready is not None and cls._is_tiny_wave(
            ready_total,
            total_findings,
            ready_share_pct,
            largest_non_ready.total_count,
        ):
            steps.append(
                f"{step_num}. DO NOT SHIP A TINY WAVE: ready_to_apply removes only "
                f"{ready_total}/{total_findings} ({ready_share_pct}%) findings, while "
                f"`{largest_non_ready.detector_id}` ({largest_non_ready.bucket}) holds "
                f"{largest_non_ready.total_count}/{total_findings} "
                f"({largest_non_ready.share_of_total_pct}%: "
                f"{largest_non_ready.direct_count} direct + "
                f"{largest_non_ready.covered_count} covered). Unblock the top clusters "
                "first so one wave moves the objective count meaningfully."
            )
            step_num += 1
        elif ready_total > 0:
            covered_note = f" + {ready_covered} covered" if ready_covered else ""
            steps.append(
                f"{step_num}. APPLY NOW ({ready_total}/{total_findings}, "
                f"{ready_share_pct}% — {report.candidate_count} carrier recipe(s)"
                f"{covered_note}): re-run with --codemod-apply to land the clean batch "
                "in one transaction; do not hand-edit these sites."
            )
            step_num += 1
        if top_clusters:
            summary = "; ".join(
                f"{cluster.detector_id} [{cluster.bucket}]: "
                f"{cluster.total_count}/{total_findings} ({cluster.share_of_total_pct}%"
                + (
                    f", {cluster.direct_count} direct + {cluster.covered_count} covered"
                    if cluster.covered_count
                    else ""
                )
                + ")"
                for cluster in top_clusters[:6]
            )
            steps.append(f"{step_num}. TOP CLUSTERS BY TOTAL IMPACT: {summary}.")
            step_num += 1
        ordered_buckets = sorted(
            buckets,
            key=lambda b: (-b.count, b.kind.value),
        )
        for bucket in ordered_buckets:
            pct = (
                round(100.0 * bucket.count / total_findings, 1)
                if total_findings
                else 0.0
            )
            steps.append(
                f"{step_num}. {bucket.kind.value.upper()} ({bucket.count}/{total_findings}, "
                f"{pct}%, owner: {bucket.supplied_by}): {bucket.action}"
            )
            step_num += 1
        return cls(
            ready_to_apply_count=report.candidate_count,
            owner_picks_count=owner_picks_count,
            nra_backlog_count=nra_backlog_count,
            source_overhaul_count=source_overhaul_count,
            total_findings=total_findings,
            covered_by_candidate_count=covered_total,
            ready_share_pct=ready_share_pct,
            top_clusters=top_clusters,
            buckets=buckets,
            next_steps=tuple(steps),
        )


@dataclass(frozen=True)
class FindingRecipeSynthesisReport(DataclassJsonReport):
    """Coverage report for finding-backed DSL recipe synthesis."""

    payload_key: ClassVar[str] = "synthesis_report"
    records: tuple[FindingRecipeSynthesisRecord, ...] = ()

    @json_report_property()
    def candidate_count(self) -> int:
        return sum(1 for record in self.records if record.status.candidate)

    @json_report_property(field_name="needs_input_count")
    def rejected_count(self) -> int:
        return sum(1 for record in self.records if record.status.rejected)

    @json_report_property(field_name="needs_nra_count")
    def unsupported_count(self) -> int:
        return sum(1 for record in self.records if record.status.unsupported)

    @json_report_property()
    def needs_counts(self) -> dict[NeededInput, int]:
        """How many records need each kind of input: what one pass per kind supplies."""

        needs = Counter(need for record in self.records for need in record.needs)
        return {need: needs[need] for need in NeededInput if needs[need]}

    @json_report_property()
    def action_frontier(self) -> SynthesisActionFrontier:
        """Group remaining work by owner (apply now, owner picks, NRA backlog, source overhaul)."""

        return SynthesisActionFrontier.from_report(self)

    @json_report_property()
    def refusal_histogram(self) -> tuple[RefusalReasonBucket, ...]:
        """Aggregate non-ready refusal reasons ranked by lost estimated LOC."""

        grouped_counts: Counter[str] = Counter()
        grouped_loc: Counter[str] = Counter()
        grouped_detectors: dict[str, set[str]] = {}
        grouped_sample: dict[str, tuple[int, str]] = {}
        for record in self.records:
            if record.status.candidate or record.status.covered:
                continue
            reason = record.reason
            pattern = _normalize_refusal_reason(reason)
            loc = _finding_estimated_loc(record.finding)
            grouped_counts[pattern] += 1
            grouped_loc[pattern] += loc
            grouped_detectors.setdefault(pattern, set()).add(record.detector_id)
            prev = grouped_sample.get(pattern)
            if prev is None or loc > prev[0]:
                grouped_sample[pattern] = (loc, reason)
        buckets = [
            RefusalReasonBucket(
                reason_pattern=pattern,
                count=grouped_counts[pattern],
                lost_loc=grouped_loc[pattern],
                detectors=tuple(sorted(grouped_detectors[pattern])),
                sample_reason=grouped_sample[pattern][1],
            )
            for pattern in grouped_counts
        ]
        buckets.sort(key=lambda b: (-b.lost_loc, -b.count, b.reason_pattern))
        return tuple(buckets)

    @property
    def requires_trajectory_proof(self) -> bool:
        return self.planning_horizon.requires_trajectory_proof

    @json_report_property()
    def application_blocked(self) -> bool:
        """Whether current evidence is insufficient to apply the candidate batch."""

        return self.requires_trajectory_proof

    @json_report_property()
    def application_block_reason(self) -> str:
        """Return the declaration-owned reason application remains unavailable."""

        return self.planning_horizon.application_block_reason

    @json_report_property()
    def planning_horizon(self) -> FindingRecipePlanningHorizon:
        return FindingRecipePlanningHorizon.join(
            record.planning_horizon for record in self.records
        )

    @json_report_property()
    def status_counts(self) -> dict[FindingRecipeSynthesisStatus, int]:
        statuses = Counter(record.status for record in self.records)
        return {
            status: statuses[status]
            for status in FindingRecipeSynthesisStatus
            if statuses[status]
        }


@dataclass(frozen=True, kw_only=True)
class FindingRecipeSynthesisBoundary(DataclassJsonReport):
    """Single payload boundary for finding-backed synthesis projections."""

    report: FindingRecipeSynthesisReport = json_report_field(
        field_name=FindingRecipeSynthesisReport.payload_key,
        default_factory=FindingRecipeSynthesisReport,
    )


@dataclass(frozen=True, kw_only=True)
class FindingRecipeEvaluation(ABC):
    """Closed nominal outcome of one finding-backed recipe safety pass."""

    status: ClassVar[FindingRecipeSynthesisStatus]
    rejection_reason = ConstantProperty[str]("")
    recipe_id = ConstantProperty[str]("")
    recipe = ConstantProperty[RefactorRecipe | None](None)
    proposal = ConstantProperty[RefactorRecipe | None](None)
    proposal_preflight = ConstantProperty[CodemodPlanPreflightReport | None](None)
    candidate_recipes = ConstantProperty[tuple[RefactorRecipe, ...]](())
    proof_obstacles = ConstantProperty[tuple[FindingRecipeProofObstacle, ...]](())
    refactor_concept_type = ConstantProperty[type[RefactorConcept] | None](None)
    evaluation_declaration_name = ConstantProperty[str]("")
    conflict_evidence = ConstantProperty[CurrentSnapshotRecipeConflictEvidence | None](
        None
    )
    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](
        FindingRecipePlanningHorizon.NONE
    )
    covering_finding_id = ConstantProperty[str]("")

    def reconciled_against_plan(
        self,
        records_by_id: Mapping[str, FindingRecipeSynthesisRecord],
    ) -> FindingRecipeEvaluation:
        """Reconcile a covering outcome against the actual status of its carrier finding."""
        del records_by_id
        return self

    @cached_property
    def needs(self) -> tuple[NeededInput, ...]:
        """The kinds of input this outcome needs before NRA can apply a fix."""

        return self.status.default_needs

    @property
    def required_recipe(self) -> RefactorRecipe:
        raise TypeError("Finding recipe evaluation has no executable recipe")

    def with_recipe(self, recipe: RefactorRecipe) -> Self:
        raise TypeError(f"{type(self).__name__} cannot own an executable recipe")

    def gated_by_action_keys(
        self,
        action_keys: tuple[FindingRecipeActionKey, ...],
    ) -> FindingRecipeEvaluation:
        del action_keys
        return self

    def gated_by_authority_claim(
        self,
        context: CodemodSelectorContext | None,
        finding: RefactorFinding,
    ) -> FindingRecipeEvaluation:
        del context, finding
        return self

    def gated_by_effective_claims(
        self, context: CodemodSelectorContext | None
    ) -> FindingRecipeEvaluation:
        """Only an executable semantic-descent outcome still owes its claims."""

        del context
        return self

    def terminal_evaluation(
        self,
        context: CodemodSelectorContext | None,
    ) -> FindingRecipeEvaluation:
        del context
        return self

    @property
    def required_evaluation_declaration_type(self) -> type[object]:
        raise TypeError("Finding recipe evaluation has no declaration owner")

    @property
    def required_executable_declaration_type(self) -> type[object]:
        raise TypeError("Finding recipe evaluation has no executable declaration")


@dataclass(frozen=True, kw_only=True)
class MissingRecipeEvaluatorEvaluation(FindingRecipeEvaluation):
    """Finding with no declaration capable of evaluating recipe evidence."""

    status = FindingRecipeSynthesisStatus.NO_EVALUATOR

    @property
    def rejection_reason(self) -> str:
        return self.status.default_reason


@dataclass(frozen=True, kw_only=True)
class DeclaredRecipeEvaluation(FindingRecipeEvaluation):
    """Evaluation outcome owned by one nominal evaluation declaration."""

    evaluation_declaration_type: type[object]

    @property
    def evaluation_declaration_name(self) -> str:
        return self.evaluation_declaration_type.__name__

    @property
    def required_evaluation_declaration_type(self) -> type[object]:
        return self.evaluation_declaration_type

    @property
    def refactor_concept_type(self) -> type[RefactorConcept] | None:
        if not issubclass(self.evaluation_declaration_type, RefactorConcept):
            return None
        return RefactorConcept.leaf_concept_for_declaration(
            self.evaluation_declaration_type
        )


@dataclass(frozen=True, kw_only=True)
class ReasonedRecipeRejectionMixin:
    """Shared rejection reason carried by non-executable or unproved recipe evaluations."""

    reason: str
    rejection_reason = AliasProperty[str]("reason")


@dataclass(frozen=True, kw_only=True)
class RejectedRecipeEvaluation(ReasonedRecipeRejectionMixin, DeclaredRecipeEvaluation):
    """Declaration-owned safety outcome without an executable recipe."""

    status = FindingRecipeSynthesisStatus.REJECTED_BY_SAFETY_CHECK
    needs: tuple[NeededInput, ...] = field()
    obstacles: tuple[FindingRecipeProofObstacle, ...] = ()

    @property
    def proof_obstacles(self) -> tuple[FindingRecipeProofObstacle, ...]:
        return self.obstacles


@dataclass(frozen=True, kw_only=True)
class CoveredRecipeEvaluation(DeclaredRecipeEvaluation):
    """A finding another finding's executable recipe removes: neither a candidate nor rejected.

    `rejection_reason` names that recipe's rewrite and where its carrying
    finding stands.
    """

    status = FindingRecipeSynthesisStatus.COVERED_BY_CANDIDATE
    rejection_reason: str
    covering_finding_id: str = ""

    def reconciled_against_plan(
        self,
        records_by_id: Mapping[str, FindingRecipeSynthesisRecord],
    ) -> FindingRecipeEvaluation:
        if not self.covering_finding_id:
            return self
        carrier = records_by_id.get(self.covering_finding_id)
        if (
            carrier is None
            or carrier.status.candidate
            or any(need.covers_sibling_pick for need in carrier.needs)
        ):
            return self
        return RejectedRecipeEvaluation(
            reason=f"blocked with owner pick on {self.covering_finding_id}: {carrier.reason}",
            evaluation_declaration_type=self.evaluation_declaration_type,
            needs=carrier.needs,
        )


@dataclass(frozen=True, kw_only=True)
class RejectedRecipeProposalEvaluation(DeclaredRecipeEvaluation):
    """An inspectable proposal with failed proof, never an executable candidate."""

    status = FindingRecipeSynthesisStatus.REJECTED_BY_SAFETY_CHECK
    proposed_recipe: RefactorRecipe
    preflight: CodemodPlanPreflightReport

    def __post_init__(self) -> None:
        if self.preflight.is_clean:
            raise ValueError("A rejected proposal requires failed preflight evidence")

    @property
    def proposal(self) -> RefactorRecipe:
        return self.proposed_recipe

    @property
    def proposal_preflight(self) -> CodemodPlanPreflightReport:
        return self.preflight

    @property
    def rejection_reason(self) -> str:
        return next(
            report.message
            for report in self.preflight.reports
            if report.status.is_failed
        )

    @property
    def needs(self) -> tuple[NeededInput, ...]:
        return NeededInput.distinct(
            need
            for report in self.preflight.reports
            if report.status.is_failed
            for need in report.needs
        )


@dataclass(frozen=True)
class RecipeEditConflictPreflightDetail(DataclassJsonReport):
    """Failed preflight detail when one recipe's own source edits overlap."""

    recipe_id: str
    conflict_reason: str


@dataclass(frozen=True, kw_only=True)
class ExecutableRecipeEvaluation(DeclaredRecipeEvaluation):
    """Declaration-owned safety outcome with exactly one executable recipe."""

    status = FindingRecipeSynthesisStatus.EXECUTABLE_CANDIDATE
    executable_recipe: RefactorRecipe

    def rejected_by_preflight(
        self, preflight: CodemodPlanPreflightReport
    ) -> RejectedRecipeProposalEvaluation:
        """Retain this proposal and its actual evidence without planning it."""
        return RejectedRecipeProposalEvaluation(
            evaluation_declaration_type=self.evaluation_declaration_type,
            proposed_recipe=self.executable_recipe,
            preflight=preflight,
        )

    @property
    def required_recipe(self) -> RefactorRecipe:
        return self.executable_recipe

    @property
    def required_executable_declaration_type(self) -> type[object]:
        return self.evaluation_declaration_type

    @property
    def recipe_id(self) -> str:
        return self.executable_recipe.recipe_id

    @property
    def recipe(self) -> RefactorRecipe:
        return self.executable_recipe

    @property
    def candidate_recipes(self) -> tuple[RefactorRecipe, ...]:
        return (self.executable_recipe,)

    def with_recipe(self, recipe: RefactorRecipe) -> Self:
        return replace(self, executable_recipe=recipe)

    def gated_by_action_keys(
        self,
        action_keys: tuple[FindingRecipeActionKey, ...],
    ) -> FindingRecipeEvaluation:
        if not action_keys:
            return MissingActionKeysRecipeEvaluation(
                executable_recipe=self.executable_recipe,
                evaluation_declaration_type=self.evaluation_declaration_type,
            )
        return self

    def gated_by_authority_claim(
        self,
        context: CodemodSelectorContext | None,
        finding: RefactorFinding,
    ) -> FindingRecipeEvaluation:
        del finding
        return self.gated_by_recipe_preflight(context)

    def _rejected_by_edit_conflict(
        self,
        error: PhysicalSourceEditConflictError | PlannedRewriteConflictError,
    ) -> RejectedRecipeProposalEvaluation:
        operation = (
            self.executable_recipe.operations[0].operation_key()
            if self.executable_recipe.operations
            else self.executable_recipe.recipe_id
        )
        return self.rejected_by_preflight(
            CodemodPlanPreflightReport(
                (
                    CodemodOperationPreflightReport(
                        operation=operation,
                        status=CodemodPreflightStatus.FAILED,
                        message=f"Recipe emits conflicting source edits: {error}",
                        detail=RecipeEditConflictPreflightDetail(
                            recipe_id=self.executable_recipe.recipe_id,
                            conflict_reason=str(error),
                        ),
                        needs=(NeededInput.OPERATION,),
                    ),
                )
            )
        )

    def gated_by_recipe_preflight(
        self,
        context: CodemodSelectorContext | None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            authority_report = (
                authority_report_for_recipe(
                    self.executable_recipe,
                    context,
                )
            )
            reports = () if authority_report is None else (authority_report,)
        else:
            try:
                rewrite_context = self.executable_recipe.rewrite_context(context)
            except CodemodOperationPreflightError as error:
                return self.rejected_by_preflight(
                    CodemodPlanPreflightReport((error.report,))
                )
            except (
                PhysicalSourceEditConflictError,
                PlannedRewriteConflictError,
            ) as error:
                return self._rejected_by_edit_conflict(error)
            reports = self.executable_recipe.preflight_reports(rewrite_context)
        preflight = CodemodPlanPreflightReport(reports)
        if preflight.is_clean:
            return self
        return self.rejected_by_preflight(preflight)

    def _rejected_by_lexical_scope_error(
        self,
        error: CodemodLexicalScopeError | SyntaxError,
    ) -> RejectedRecipeProposalEvaluation:
        operation = (
            self.executable_recipe.operations[0].operation_key()
            if self.executable_recipe.operations
            else self.executable_recipe.recipe_id
        )
        return self.rejected_by_preflight(
            CodemodPlanPreflightReport(
                (
                    CodemodOperationPreflightReport(
                        operation=operation,
                        status=CodemodPreflightStatus.FAILED,
                        message=f"Recipe failed post-edit lexical-scope proof: {error}",
                        detail=RecipeEditConflictPreflightDetail(
                            recipe_id=self.executable_recipe.recipe_id,
                            conflict_reason=str(error),
                        ),
                        needs=(NeededInput.OPERATION,),
                    ),
                )
            )
        )

    def terminal_evaluation(
        self,
        context: CodemodSelectorContext | None,
    ) -> FindingRecipeEvaluation:
        try:
            if context is None:
                has_effective_rewrites = bool(self.executable_recipe.operations)
            else:
                rewrite_context = self.executable_recipe.rewrite_context(context)
                rewrite_snapshot = rewrite_context.execution_snapshot()
                edit_batch = rewrite_snapshot.edit_batch_for_recipes(
                    (self.executable_recipe,)
                )
                planned_rewrites = edit_batch.planned_rewrites
                has_effective_rewrites = bool(
                    planned_rewrites
                    or self.executable_recipe.created_source_paths(context)
                    or self.executable_recipe.source_file_deletions(context)
                    or self.executable_recipe.text_file_changes(context)
                )
                if planned_rewrites:
                    edit_batch.compiler.validate_rewrites(planned_rewrites)
        except CodemodOperationPreflightError as error:
            return self.rejected_by_preflight(
                CodemodPlanPreflightReport((error.report,))
            )
        except (
            PhysicalSourceEditConflictError,
            PlannedRewriteConflictError,
        ) as error:
            return self._rejected_by_edit_conflict(error)
        except (CodemodLexicalScopeError, SyntaxError) as error:
            return self._rejected_by_lexical_scope_error(error)
        if has_effective_rewrites:
            return self
        return IneffectiveRecipeEvaluation(
            executable_recipe=self.executable_recipe,
            evaluation_declaration_type=self.evaluation_declaration_type,
        )


@dataclass(frozen=True, kw_only=True)
class CurrentSnapshotBatchCandidateEvaluation(ExecutableRecipeEvaluation):
    """Compatible recipe candidate simulated only for this source snapshot."""

    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](
        FindingRecipePlanningHorizon.CURRENT_SNAPSHOT
    )


@dataclass(frozen=True, kw_only=True)
class NonPlanningExecutableRecipeEvaluation(ExecutableRecipeEvaluation):
    """Evaluated executable recipe excluded from the emitted plan."""

    @property
    @abstractmethod
    def status(self) -> FindingRecipeSynthesisStatus:
        raise NotImplementedError

    @property
    def candidate_recipes(self) -> tuple[RefactorRecipe, ...]:
        return ()

    def gated_by_action_keys(
        self,
        action_keys: tuple[FindingRecipeActionKey, ...],
    ) -> FindingRecipeEvaluation:
        del action_keys
        return self

    def gated_by_authority_claim(
        self,
        context: CodemodSelectorContext | None,
        finding: RefactorFinding,
    ) -> FindingRecipeEvaluation:
        del context, finding
        return self

    def terminal_evaluation(
        self,
        context: CodemodSelectorContext | None,
    ) -> FindingRecipeEvaluation:
        del context
        return self


@dataclass(frozen=True, kw_only=True)
class MissingActionKeysRecipeEvaluation(NonPlanningExecutableRecipeEvaluation):
    """Executable recipe lacking stable source identity."""

    status = FindingRecipeSynthesisStatus.NO_ACTION_KEYS


@dataclass(frozen=True, kw_only=True)
class ConflictingTrajectoryBranchEvaluation(NonPlanningExecutableRecipeEvaluation):
    """Recipe belongs to a conflict that requires trajectory exploration."""

    evidence: CurrentSnapshotRecipeConflictEvidence
    status = FindingRecipeSynthesisStatus.CONFLICTING_TRAJECTORY_BRANCHES
    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](
        FindingRecipePlanningHorizon.UNPROVED
    )

    @property
    def conflict_evidence(self) -> CurrentSnapshotRecipeConflictEvidence:
        return self.evidence


@dataclass(frozen=True, kw_only=True)
class UnprovedRecipePlanEvaluation(
    ReasonedRecipeRejectionMixin, NonPlanningExecutableRecipeEvaluation
):
    """Executable recipe whose plan-level comparison is not proved."""

    status = FindingRecipeSynthesisStatus.UNPROVED_RECIPE_PLAN
    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](
        FindingRecipePlanningHorizon.UNPROVED
    )


@dataclass(frozen=True, kw_only=True)
class IneffectiveRecipeEvaluation(NonPlanningExecutableRecipeEvaluation):
    """Executable declaration whose recipe changes no source semantics."""

    status = FindingRecipeSynthesisStatus.NO_EFFECTIVE_REWRITES


def authority_report_for_recipe(
    recipe: RefactorRecipe,
    context: CodemodSelectorContext | None,
) -> CodemodOperationPreflightReport | None:
    return recipe.authority_claim_preflight_report(context)

def finding_recipe_authority_claim_gate_rejection_reason(report: CodemodOperationPreflightReport) -> str:
    return f"generated recipe failed Authority Claim Gate: {report.message}"


@dataclass(frozen=True)
class FindingRecipeSynthesisAttempt:
    """Evaluate one finding against its declaration-owned DSL bridge."""

    finding: RefactorFinding
    selector_context: CodemodSelectorContext | None

    def evaluate(self) -> FindingRecipeSynthesisRecord:
        evaluator: FindingRecipeEvaluator | None = None
        try:
            evaluator = FindingRecipeEvaluator.for_finding(self.finding)
            if evaluator is None:
                evaluation: FindingRecipeEvaluation = MissingRecipeEvaluatorEvaluation()
                action_keys: tuple[FindingRecipeActionKey, ...] = ()
            else:
                evaluation = evaluator.evaluate_recipe_for_finding(
                    self.finding,
                    self.selector_context,
                )
                action_keys = evaluator.action_keys_for_evaluation(
                    self.finding,
                    evaluation,
                )
            evaluation = (
                evaluation.gated_by_action_keys(action_keys)
                .gated_by_authority_claim(
                    self.selector_context,
                    self.finding,
                )
                .terminal_evaluation(self.selector_context)
            )
        except Exception as error:
            first_loc = self.finding.evidence[0] if self.finding.evidence else None
            location = (
                f"{first_loc.file_path}:{first_loc.line}"
                if first_loc is not None
                else self.finding.title
            )
            print(
                f"[NRA synthesis error] {self.finding.detector_id} at {location} "
                f"({type(error).__name__}: {error})",
                file=sys.stderr,
            )
            action_keys = ()
            evaluation = RejectedRecipeEvaluation(
                evaluation_declaration_type=(
                    type(evaluator) if evaluator is not None else type(self)
                ),
                reason=(
                    f"INTERNAL SYNTHESIS ERROR ({type(error).__name__} at {location}): "
                    f"{error}"
                ),
                needs=(NeededInput.OPERATION,),
            )
        return FindingRecipeSynthesisRecord(
            finding=self.finding,
            action_keys=action_keys,
            evaluation=evaluation,
        )


@dataclass(frozen=True)
class FindingRecipePlan(FindingRecipeSynthesisBoundary):
    """Current-snapshot candidate batch synthesized from advisor findings."""

    document: CodemodPlanDocument
    trajectory_frontier: FindingRecipeTrajectoryFrontier

    @json_report_property()
    def expected_removed_finding_ids(self) -> tuple[str, ...]:
        planned_ids = frozenset(recipe.recipe_id for recipe in self.document.recipes)
        return tuple(
            record.finding_id
            for record in self.report.records
            if any(recipe.recipe_id in planned_ids for recipe in record.candidate_recipes)
        )

    @json_report_property()
    def expected_removed_finding_count(self) -> int:
        return len(self.expected_removed_finding_ids)

    @json_report_property()
    def application_blocked(self) -> bool:
        if self.document.has_recipes:
            return False
        return self.report.application_blocked

    @json_report_property()
    def application_block_reason(self) -> str:
        if not self.application_blocked:
            return ""
        return self.report.application_block_reason

    @property
    def exportable_plan_document(self) -> CodemodPlanDocument | None:
        """The unique clean plan document safe to emit for `--codemod-plan-out`.

        Returns the full document when unblocked; otherwise the single clean
        trajectory frontier branch or the proved conflict-free candidate batch
        when non-empty, leaving `needs_input`, `needs_operation`, and
        conflicting sibling findings reported beside it.
        """

        if not self.application_blocked:
            return self.document
        if (
            len(self.trajectory_frontier.branches) == 1
            and self.trajectory_frontier.branches[0].document.has_recipes
        ):
            return self.trajectory_frontier.branches[0].document
        if self.document.has_recipes:
            return self.document
        return None

    def simulate(
        self,
        snapshot: CodemodSourceSnapshot,
        *,
        backend: CodemodBackend | None = None,
    ) -> FindingRecipePlanSimulation:
        return FindingRecipePlanSimulation.from_document_simulation(
            plan=self,
            document_simulation=self.document.simulate(
                snapshot,
                backend=backend,
            ),
        )

    def preflight_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> FindingRecipePlanPreflight:
        return FindingRecipePlanPreflight(
            plan=self,
            preflight_report=self.document.preflight_snapshot(snapshot),
        )

    def resilient_json_payload(self) -> JsonObject:
        """Serialize this plan to JSON, preserving valid operations if one step fails."""
        try:
            return json_report_object(self)
        except (ValueError, TypeError):
            pass

        errors: list[CodemodPlanSerializationError] = []
        seen_errors: set[tuple[str, int | None, str]] = set()

        def _record_error(err: CodemodPlanSerializationError) -> None:
            key = (err.recipe_id, err.step_index, err.error)
            if key not in seen_errors:
                seen_errors.add(key)
                errors.append(err)

        def _filter_document(doc: CodemodPlanDocument) -> CodemodPlanDocument:
            valid: list[RefactorRecipe] = []
            for recipe in doc.recipes:
                recipe_errors = _diagnose_recipe_serialization_errors(recipe)
                if not recipe_errors:
                    valid.append(recipe)
                else:
                    for err in recipe_errors:
                        _record_error(err)
            return CodemodPlanDocument(
                recipes=tuple(valid),
                guard_suite=doc.guard_suite,
            )

        sanitized_document = _filter_document(self.document)

        sanitized_records: list[FindingRecipeSynthesisRecord] = []
        for record in self.report.records:
            try:
                json_report_object(record)
                sanitized_records.append(record)
            except (ValueError, TypeError) as exc:
                record_errors: list[CodemodPlanSerializationError] = []
                for recipe in record.candidate_recipes:
                    for err in _diagnose_recipe_serialization_errors(recipe):
                        _record_error(err)
                        record_errors.append(err)
                reason = (
                    "; ".join(err.format_summary() for err in record_errors)
                    if record_errors
                    else str(exc)
                )
                sanitized_records.append(
                    FindingRecipeSynthesisRecord(
                        finding=record.finding,
                        action_keys=record.action_keys,
                        evaluation=RejectedRecipeEvaluation(
                            evaluation_declaration_type=type(record.evaluation),
                            reason=f"SERIALIZATION ERROR: {reason}",
                            needs=(NeededInput.OPERATION,),
                        ),
                    )
                )

        sanitized_report = FindingRecipeSynthesisReport(
            records=tuple(sanitized_records),
        )

        # Project trajectory frontier branches resiliently without breaking simulation invariants.
        frontier_payload: JsonObject | None = None
        try:
            frontier_payload = json_report_object(self.trajectory_frontier)
        except (ValueError, TypeError):
            serialized_branches: list[JsonValue] = []
            for branch in self.trajectory_frontier.branches:
                try:
                    serialized_branches.append(json_report_object(branch))
                except (ValueError, TypeError):
                    branch_doc = _filter_document(branch.document)
                    serialized_branches.append(
                        JsonObject(
                            {
                                "finding_ids": list(branch.finding_ids),
                                "assessment": json_report_object(branch.assessment),
                                "candidate_indices": list(branch.candidate_indices),
                                "document": json_report_object(branch_doc),
                            }
                        )
                    )
            frontier_payload = JsonObject(
                {
                    "budget": json_report_object(self.trajectory_frontier.budget),
                    "branches": serialized_branches,
                    "obstacles": [
                        json_report_object(obs)
                        for obs in self.trajectory_frontier.obstacles
                    ],
                    "complete": self.trajectory_frontier.complete,
                    "branch_count": len(serialized_branches),
                }
            )

        sanitized_plan = FindingRecipePlan(
            report=sanitized_report,
            document=sanitized_document,
            trajectory_frontier=FindingRecipeTrajectoryFrontier(
                budget=self.trajectory_frontier.budget,
                branches=(),
                obstacles=self.trajectory_frontier.obstacles,
            ),
        )
        payload = json_report_object(sanitized_plan)
        payload["trajectory_frontier"] = frontier_payload
        payload["serialization_errors"] = [
            json_report_object(err) for err in errors
        ]
        return payload


@dataclass(frozen=True)
class CodemodPlanSerializationError(DataclassJsonReport):
    """One recipe or operation step that failed JSON payload serialization."""

    recipe_id: str
    step_index: int | None
    operation_type: str
    error: str

    def format_summary(self) -> str:
        if self.step_index is not None:
            return f"{self.operation_type}[{self.step_index}]: {self.error}"
        return f"{self.operation_type}: {self.error}"


def _diagnose_recipe_serialization_errors(
    recipe: RefactorRecipe,
) -> tuple[CodemodPlanSerializationError, ...]:
    """Return serialization errors for a recipe, or an empty tuple if valid."""
    try:
        json_report_object(recipe)
        return ()
    except (ValueError, TypeError) as recipe_exc:
        raw_failures: list[tuple[int | None, str, str]] = []
        for step_index, operation in enumerate(recipe.operations):
            try:
                json_report_object(operation)
            except (ValueError, TypeError) as op_exc:
                raw_failures.append((step_index, type(operation).__name__, str(op_exc)))
        if not raw_failures:
            raw_failures.append((None, type(recipe).__name__, str(recipe_exc)))
        return tuple(
            CodemodPlanSerializationError(
                recipe_id=recipe.recipe_id,
                step_index=step_idx,
                operation_type=op_type,
                error=err_text,
            )
            for step_idx, op_type, err_text in raw_failures
        )


@dataclass(frozen=True)
class FindingRecipePlanPreflight(DataclassJsonReport):
    """Preflight result for a synthesized finding-backed codemod plan."""

    plan: FindingRecipePlan = json_report_field(flattened=True)
    preflight_report: CodemodPlanPreflightReport = json_report_field(flattened=True)

    @json_report_property(field_name="preflight_report")
    def nested_preflight_report(self) -> CodemodPlanPreflightReport:
        return self.preflight_report

    @json_report_property()
    def applied(self) -> bool:
        return False


@dataclass(frozen=True)
class FindingRecipePlanSimulation(
    CodemodDocumentSimulationCarrier,
    SourceRewriteSimulationResult,
):
    """Simulation result plus expected finding removals from a finding bridge."""

    document_simulation: CodemodPlanDocumentSimulation = json_report_field(
        included=False
    )
    plan: FindingRecipePlan = json_report_field(flattened=True)

    @classmethod
    def from_document_simulation(
        cls,
        plan: FindingRecipePlan,
        document_simulation: CodemodPlanDocumentSimulation,
    ) -> FindingRecipePlanSimulation:
        return cls(
            simulation=document_simulation.simulation,
            architecture_guard_report=document_simulation.architecture_guard_report,
            preflight_report=document_simulation.preflight_report,
            document_simulation=document_simulation,
            plan=plan,
        )

    @classmethod
    def from_sequence_simulation(
        cls,
        plan: FindingRecipePlan,
        sequence_simulation: CodemodPlanSequenceSimulation,
    ) -> FindingRecipePlanSimulation:
        """Recover one finding plan result from its single-stage or transactional sequence."""

        projected_plan, document_simulation = (
            sequence_simulation.project_finding_plan_document(plan)
        )
        return cls.from_document_simulation(
            plan=projected_plan,
            document_simulation=document_simulation,
        )


class FindingRecipeEvaluator(AnswerFreeDeclaration, ABC):
    """Declaration-owned proof evaluation for one detector finding.

    It runs on findings after they are cached, so it is answer-free: editing a
    recipe never re-keys a detector's cached findings."""

    prefers_parallel_synthesis: ClassVar[bool] = False

    @classmethod
    def register_parallel_synthesis(
        cls,
        det_id: str,
        idx: int,
        *,
        parallel_indices: list[int],
        serial_indices: list[int],
        parallel_detectors: dict[str, type[FindingRecipeEvaluator]],
    ) -> None:
        """Route a finding index to either the fork-parallel pool or parent-only serial pass."""
        parallel_indices.append(idx)
        parallel_detectors[det_id] = cls

    @classmethod
    def parallel_synthesis_priority(
        cls,
        finding: RefactorFinding,
        snapshot: CodemodSourceSnapshot | None = None,
    ) -> int:
        """Heavier findings get higher priority so round-robin bucketing spreads
        expensive evaluations across different workers."""

        del finding, snapshot
        return 0

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        """Populate shared snapshot derivations before forking synthesis workers."""

        del snapshot, findings

    @classmethod
    def detector_declaration_type(cls) -> type[IssueDetector]:
        """Return the unique detector declaration inheriting this behavior."""

        detector_types = tuple(
            detector_type
            for detector_type in IssueDetector.registered_detector_types()
            if issubclass(detector_type, cls)
        )
        if len(detector_types) != 1:
            raise TypeError(
                f"{cls.__name__} must belong to exactly one detector declaration; "
                f"found {tuple(item.__name__ for item in detector_types)!r}"
            )
        return detector_types[0]

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        """Detector classes handled by a standalone recipe evaluator."""
        return ()

    @classmethod
    def _standalone_evaluator_type(
        cls,
        detector_type: type[IssueDetector],
    ) -> type[Self] | None:
        stack: list[type[FindingRecipeEvaluator]] = list(cls.__subclasses__())
        while stack:
            sub = stack.pop()
            if detector_type in sub.target_detector_types():
                return cast(type[Self], sub)
            stack.extend(sub.__subclasses__())
        return None

    @classmethod
    def for_finding(
        cls,
        finding: RefactorFinding,
    ) -> Self | None:
        detector_type = IssueDetector.registered_detector_type_for_id(
            finding.detector_id
        )
        if detector_type is None:
            return None
        if issubclass(detector_type, cls):
            return cast(Self, detector_type())
        standalone = cls._standalone_evaluator_type(detector_type)
        if standalone is not None:
            return standalone()
        return None

    @abstractmethod
    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        raise NotImplementedError

    def evaluation_declaration_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> type[object]:
        """The declaration that owns this finding's evaluation: the evaluator
        itself. One that hands a finding to one of several derivations
        inherits DelegatedRecipeDeclaration and answers by evaluating."""

        del finding, context
        return type(self)

    def rejected_evaluation(
        self,
        reason: str,
        needs: tuple[NeededInput, ...],
    ) -> RejectedRecipeEvaluation:
        """The outcome of a check that stops this fix, with the input it needs."""

        return RejectedRecipeEvaluation(
            reason=reason,
            evaluation_declaration_type=type(self),
            needs=NeededInput.distinct(needs),
        )

    def stopped_evaluation(self, error: BaseException) -> RejectedRecipeEvaluation:
        """The outcome of a check that raised: its message, and the kinds every
        `NeedsInput` along its cause chain names."""

        return self.rejected_evaluation(str(error), NeedsInput.needs_of(error))


    def covered_evaluation(
        self,
        covering: str,
        *,
        covering_finding_id: str = "",
    ) -> CoveredRecipeEvaluation:
        return CoveredRecipeEvaluation(
            rejection_reason=f"covered by {covering}",
            evaluation_declaration_type=type(self),
            covering_finding_id=covering_finding_id,
        )

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        return ()

    def action_keys_for_evaluation(
        self,
        finding: RefactorFinding,
        evaluation: FindingRecipeEvaluation,
    ) -> tuple[FindingRecipeActionKey, ...]:
        del evaluation
        return self.action_keys_for_finding(finding)

    def matches_concept(self, finding, concept_type, selector_context):
        """Return whether this evaluator's declaration matches concept_type."""
        return issubclass(self.evaluation_declaration_for_finding(finding, selector_context), concept_type)


class DelegatedRecipeDeclaration(FindingRecipeEvaluator):
    """An evaluator whose findings each go to one of several derivations; only
    evaluating a finding says which declaration owns it."""

    def evaluation_declaration_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> type[object]:
        return self.evaluate_recipe_for_finding(
            finding, context
        ).required_evaluation_declaration_type

    @classmethod
    def possible_declaration_types(
        cls,
        finding: RefactorFinding,
    ) -> tuple[type[object], ...] | None:
        """Finite superset of evaluation declaration types this evaluator can return."""

        del finding
        return None

    def matches_concept(self, finding, concept_type, selector_context):
        possible = self.possible_declaration_types(finding)
        if possible is not None:
            if not any((issubclass(cand, concept_type) for cand in possible)):
                return False
            if all((issubclass(cand, concept_type) for cand in possible)):
                return True
        return super().matches_concept(finding, concept_type, selector_context)


@dataclass(frozen=True)
class FindingRecipePlanBuilder:
    """Build current-state synthesis evidence and its exact transition frontier."""

    findings: tuple[RefactorFinding, ...]
    detector_ids: frozenset[str] = frozenset()
    frontier_budget: FindingRecipeFrontierBudget = field(
        default_factory=FindingRecipeFrontierBudget
    )
    edit_batch_cache: dict[
        RefactorRecipe,
        NominalEditBatch,
    ] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    physical_edit_cache: dict[
        RefactorRecipe,
        tuple[PhysicalSourceEdit, ...],
    ] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def _evaluate_scoped_findings(
        self,
        scoped: tuple[RefactorFinding, ...],
        selector_context: CodemodSelectorContext | None,
    ) -> tuple[FindingRecipeSynthesisRecord, ...]:
        if (
            not sys.platform.startswith("linux")
            or selector_context is None
            or len(scoped) < 4
        ):
            return tuple(
                FindingRecipeSynthesisAttempt(
                    finding=finding,
                    selector_context=selector_context,
                ).evaluate()
                for finding in scoped
            )
        detector_ids = {finding.detector_id for finding in scoped}
        detector_by_id: dict[str, type[FindingRecipeEvaluator]] = {
            det_id: registered_det
            for det_id in detector_ids
            if (registered_det := IssueDetector.registered_detector_type_for_id(det_id)) is not None
            and issubclass(registered_det, FindingRecipeEvaluator)
        }
        serial_indices: list[int] = []
        parallel_indices: list[int] = []
        parallel_detectors: dict[str, type[FindingRecipeEvaluator]] = {}
        for idx, finding in enumerate(scoped):
            evaluator = detector_by_id.get(finding.detector_id)
            if evaluator is not None:
                evaluator.register_parallel_synthesis(
                    finding.detector_id,
                    idx,
                    parallel_indices=parallel_indices,
                    serial_indices=serial_indices,
                    parallel_detectors=parallel_detectors,
                )
            else:
                parallel_indices.append(idx)
        wants_parallel = len(parallel_indices) >= 4 and any(
            evaluator.prefers_parallel_synthesis for evaluator in parallel_detectors.values()
        )
        if not wants_parallel:
            return tuple(
                FindingRecipeSynthesisAttempt(
                    finding=finding,
                    selector_context=selector_context,
                ).evaluate()
                for finding in scoped
            )
        snapshot = selector_context.execution_snapshot()
        if snapshot._parent_snapshot is not None:
            return tuple(
                FindingRecipeSynthesisAttempt(
                    finding=finding,
                    selector_context=selector_context,
                ).evaluate()
                for finding in scoped
            )
        pre_plan = RecipeSynthesisWorkerPlan.for_synthesis_batch(len(parallel_indices))
        if pre_plan.effective_worker_count <= 1:
            return tuple(
                FindingRecipeSynthesisAttempt(
                    finding=finding,
                    selector_context=snapshot,
                ).evaluate()
                for finding in scoped
            )
        parallel_scoped = tuple(scoped[idx] for idx in parallel_indices)
        StructuralProgress(
            f"Prewarming codemod synthesis ({len(parallel_scoped)} findings)"
        ).publish()
        seen_prewarms: set[object] = set()
        for evaluator in parallel_detectors.values():
            prewarm = evaluator.prewarm_parallel_synthesis
            if not isinstance(prewarm, MethodType):
                raise TypeError("parallel synthesis prewarm must be a classmethod")
            prewarm_fn = prewarm.__func__
            if prewarm_fn in seen_prewarms:
                continue
            seen_prewarms.add(prewarm_fn)
            evaluator.prewarm_parallel_synthesis(snapshot, parallel_scoped)
        # Re-read host headroom and parent RSS after prewarming caches so forked workers
        # account for the real prewarmed footprint instead of pre-prewarm RSS.
        synthesis_plan = RecipeSynthesisWorkerPlan.for_synthesis_batch(len(parallel_indices))
        num_workers = synthesis_plan.effective_worker_count
        if num_workers <= 1:
            return tuple(
                FindingRecipeSynthesisAttempt(
                    finding=finding,
                    selector_context=snapshot,
                ).evaluate()
                for finding in scoped
            )
        initial_keys = frozenset(snapshot._operation_derivations.keys())
        def _finding_priority_key(idx: int) -> tuple[int, int, int]:
            finding = scoped[idx]
            evaluator = parallel_detectors.get(finding.detector_id)
            priority = (
                evaluator.parallel_synthesis_priority(finding, snapshot)
                if evaluator is not None
                else 0
            )
            return (-priority, -_finding_estimated_loc(finding), idx)

        prioritized_indices = sorted(
            parallel_indices,
            key=_finding_priority_key,
        )
        buckets = [
            tuple(prioritized_indices[worker_idx::num_workers])
            for worker_idx in range(num_workers)
        ]
        gc_was_enabled = gc.isenabled()
        froze_here = gc_was_enabled and gc.get_freeze_count() == 0
        if froze_here:
            gc.freeze()
        if gc_was_enabled:
            gc.disable()
        synth_budget = self.frontier_budget.max_synthesis_seconds
        synth_deadline = None if synth_budget is None else time.monotonic() + synth_budget

        def _evaluate_or_skip(idx: int) -> FindingRecipeSynthesisRecord:
            if synth_deadline is not None and time.monotonic() >= synth_deadline:
                label = f"{synth_budget:.1f}s" if synth_budget is not None else "0s"
                return FindingRecipeSynthesisRecord(
                    finding=scoped[idx],
                    evaluation=RejectedRecipeEvaluation(
                        evaluation_declaration_type=FindingRecipeFrontierBudget,
                        reason=f"synthesis wall-clock budget ({label}) exhausted before evaluating finding",
                        needs=(),
                    ),
                )
            return FindingRecipeSynthesisAttempt(
                finding=scoped[idx],
                selector_context=snapshot,
            ).evaluate()

        StructuralProgress(
            f"Synthesizing codemod recipes ({len(parallel_scoped)} findings, {num_workers} workers)"
        ).publish()
        parent_rss_kib = NraHostProcesses.current_rss_kib()
        max_child_kib = 0
        children: dict[int, tuple[int, bytearray]] = {}
        ordered_records: list[FindingRecipeSynthesisRecord | None] = [None] * len(scoped)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            for bucket in buckets[1:]:
                reader, writer = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(reader)
                    for fd in list(children):
                        os.close(fd)
                    gc.disable()
                    try:
                        try:
                            child_records = tuple(
                                (idx, _evaluate_or_skip(idx))
                                for idx in bucket
                            )
                            child_derivs: dict[Hashable, object] = {}
                            for key, value in snapshot._operation_derivations.items():
                                if key in initial_keys:
                                    continue
                                if (
                                    isinstance(value, tuple)
                                    and all(
                                        isinstance(item, (NominalSourceEdit, TextFileChange))
                                        for item in value
                                    )
                                ) or (
                                    isinstance(value, tuple)
                                    and len(value) == 4
                                    and isinstance(value[0], bool)
                                    and isinstance(value[2], frozenset)
                                ):
                                    child_derivs[key] = value
                            child_peak_kib = _child_private_kib(parent_rss_kib)
                            payload = pickle.dumps(
                                (True, (child_records, child_derivs, child_peak_kib))
                            )
                        except BaseException:  # noqa: BLE001
                            payload = pickle.dumps((False, traceback.format_exc()))
                        with os.fdopen(writer, "wb") as out:
                            out.write(payload)
                        sys.stdout.flush()
                        sys.stderr.flush()
                    finally:
                        os._exit(0)
                os.close(writer)
                children[reader] = (pid, bytearray())

            for idx in buckets[0]:
                ordered_records[idx] = _evaluate_or_skip(idx)

            with selectors.DefaultSelector() as selector:
                for fd in children:
                    selector.register(fd, selectors.EVENT_READ)
                while children:
                    for key, _ in selector.select():
                        fd = key.fd
                        pid, buf = children[fd]
                        chunk = os.read(fd, 1 << 20)
                        if chunk:
                            buf += chunk
                            continue
                        selector.unregister(fd)
                        os.close(fd)
                        del children[fd]
                        os.waitpid(pid, 0)
                        if not buf:
                            raise RuntimeError(
                                "parallel recipe synthesis worker exited without result"
                            )
                        ok, payload_val = pickle.loads(bytes(buf))
                        if not ok:
                            raise RuntimeError(
                                f"parallel recipe synthesis worker failed:\n{payload_val}"
                            )
                        child_records, child_derivs, child_peak_kib = payload_val
                        if child_peak_kib > max_child_kib:
                            max_child_kib = child_peak_kib
                        for idx, record in child_records:
                            ordered_records[idx] = record
                        for deriv_key, deriv_val in child_derivs.items():
                            snapshot._operation_derivations.setdefault(deriv_key, deriv_val)
        finally:
            for fd, (pid, _buf) in children.items():
                os.close(fd)
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
            if gc_was_enabled:
                gc.enable()
            if froze_here:
                gc.unfreeze()
        if max_child_kib > 0:
            synthesis_plan.memory_cost.remember_peak(max_child_kib)
        for idx in serial_indices:
            ordered_records[idx] = _evaluate_or_skip(idx)
        return tuple(cast(FindingRecipeSynthesisRecord, rec) for rec in ordered_records)

    def plan(
        self,
        *,
        selector_context: CodemodSelectorContext | None = None,
    ) -> FindingRecipePlan:
        with ScanCache.scope():
            evaluated_records = self._evaluate_scoped_findings(
                self.scoped_findings(),
                selector_context,
            )
            candidates = tuple(
                FindingRecipePlanCandidate(record)
                for record in evaluated_records
                if record.candidate_recipes
            )
            batch_result = CurrentSnapshotRecipeBatchEvaluation(
                candidates=candidates,
                source_snapshot=(
                    selector_context.execution_snapshot()
                    if selector_context is not None
                    else None
                ),
                batch_projection=self,
                frontier_budget=self.frontier_budget,
            ).solve()
            batch_records = iter(batch_result.records)
            synthesis_records = tuple(
                next(batch_records) if record.candidate_recipes else record
                for record in evaluated_records
            )
            if next(batch_records, None) is not None:
                raise RuntimeError("recipe batch record projection lost position")
            records_by_id = {record.finding_id: record for record in synthesis_records}
            synthesis_records = tuple(
                replace(record, evaluation=reconciled)
                if (reconciled := record.evaluation.reconciled_against_plan(records_by_id))
                is not record.evaluation
                else record
                for record in synthesis_records
            )
            return FindingRecipePlan(
                document=CodemodPlanDocument(
                    recipes=batch_result.candidate_recipes,
                ),
                trajectory_frontier=batch_result.trajectory_frontier,
                report=FindingRecipeSynthesisReport(synthesis_records),
            )

    def edit_batch_for_recipe(
        self,
        recipe: RefactorRecipe,
        selector_context: CodemodSelectorContext | None,
    ) -> NominalEditBatch | None:
        if selector_context is None:
            return None
        cached_batch = self.edit_batch_cache.get(recipe)
        if cached_batch is not None:
            return cached_batch
        batch = (
            recipe.rewrite_context(selector_context)
            .execution_snapshot()
            .edit_batch_for_recipes((recipe,))
        )
        self.edit_batch_cache[recipe] = batch
        return batch

    def nominal_edits_for_recipe(
        self,
        recipe: RefactorRecipe,
        selector_context: CodemodSelectorContext | None,
    ) -> tuple[NominalSourceEdit, ...]:
        batch = self.edit_batch_for_recipe(recipe, selector_context)
        return () if batch is None else batch.edits

    def physical_edits_for_recipe(
        self,
        recipe: RefactorRecipe,
        selector_context: CodemodSelectorContext | None,
    ) -> tuple[PhysicalSourceEdit, ...]:
        if selector_context is None:
            return ()
        cached_edits = self.physical_edit_cache.get(recipe)
        if cached_edits is not None:
            return cached_edits
        batch = self.edit_batch_for_recipe(recipe, selector_context)
        physical_edits = () if batch is None else batch.physical_edits
        self.physical_edit_cache[recipe] = physical_edits
        return physical_edits

    def scoped_findings(self) -> tuple[RefactorFinding, ...]:
        return tuple(
            finding for finding in self.findings if self.includes_finding(finding)
        )

    def includes_finding(self, finding: RefactorFinding) -> bool:
        return not self.detector_ids or finding.detector_id in self.detector_ids


@dataclass(frozen=True)
class CurrentSnapshotRecipeBatchResult:
    """Order-preserving evaluations after current-snapshot batch analysis."""

    candidates: tuple[FindingRecipePlanCandidate, ...]
    evaluations: tuple[FindingRecipeEvaluation, ...]
    trajectory_frontier: FindingRecipeTrajectoryFrontier

    def __post_init__(self) -> None:
        if len(self.candidates) != len(self.evaluations):
            raise ValueError("recipe batch requires one evaluation per candidate")

    @property
    def records(self) -> tuple[FindingRecipeSynthesisRecord, ...]:
        return tuple(
            replace(candidate.record, evaluation=evaluation)
            for candidate, evaluation in zip(
                self.candidates,
                self.evaluations,
                strict=True,
            )
        )

    @property
    def candidate_recipes(self) -> tuple[RefactorRecipe, ...]:
        return tuple(
            evaluation.required_recipe
            for candidate, evaluation in sorted(
                zip(self.candidates, self.evaluations, strict=True),
                key=lambda row: row[0].stable_identity_key,
            )
            if evaluation.candidate_recipes
        )


@dataclass(frozen=True)
class CurrentSnapshotRecipeBatchEvaluation:
    """Batch compatible recipes without selecting among conflicting branches."""

    candidates: tuple[FindingRecipePlanCandidate, ...]
    source_snapshot: CodemodSourceSnapshot | None
    batch_projection: FindingRecipePlanBuilder = field(compare=False, repr=False)
    frontier_budget: FindingRecipeFrontierBudget = field(
        default_factory=FindingRecipeFrontierBudget
    )
    recipe_set_simulation_cache: dict[
        tuple[int, ...],
        FindingRecipeSetSimulation,
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _budget_exhausted_simulation(self, index: int) -> FindingRecipeSetSimulation:
        budget_s = self.frontier_budget.max_simulation_seconds
        label = f"{budget_s:.1f}s" if budget_s is not None else "0s"
        return FindingRecipeSetSimulation(
            FindingRecipeSetAssessment(
                candidate_indices=(index,),
                disposition=FindingRecipeSetDisposition.UNPROVED,
                reason=f"simulation wall-clock budget ({label}) exhausted before simulating candidate",
            )
        )

    def _prioritized_candidate_indices(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                range(len(self.candidates)),
                key=lambda idx: (-_finding_estimated_loc(self.candidates[idx].record.finding), idx),
            )
        )

    def _simulate_candidates_serial(self) -> tuple[FindingRecipeSetSimulation, ...]:
        count = len(self.candidates)
        ordered: list[FindingRecipeSetSimulation | None] = [None] * count
        budget_s = self.frontier_budget.max_simulation_seconds
        deadline = None if budget_s is None else time.monotonic() + budget_s
        for idx in self._prioritized_candidate_indices():
            if deadline is not None and time.monotonic() >= deadline:
                ordered[idx] = self._budget_exhausted_simulation(idx)
            else:
                ordered[idx] = self.simulate_recipe_set((idx,))
        return tuple(sim for sim in ordered if sim is not None)

    @cached_property
    def candidate_simulations(self) -> tuple[FindingRecipeSetSimulation, ...]:
        count = len(self.candidates)
        if count < 4 or self.source_snapshot is None:
            return self._simulate_candidates_serial()
        if not hasattr(os, "fork") or multiprocessing.current_process().daemon:
            return self._simulate_candidates_serial()
        worker_count = min(4, count, os.cpu_count() or 1)
        if worker_count <= 1:
            return self._simulate_candidates_serial()
        return self._simulate_candidates_parallel(worker_count)

    def _simulate_candidates_parallel(
        self,
        worker_count: int,
    ) -> tuple[FindingRecipeSetSimulation, ...]:
        count = len(self.candidates)
        snapshot = self.source_snapshot
        if snapshot is None:
            return self._simulate_candidates_serial()
        prioritized = self._prioritized_candidate_indices()
        buckets: list[list[int]] = [[] for _ in range(worker_count)]
        for rank, idx in enumerate(prioritized):
            buckets[rank % worker_count].append(idx)
        active_buckets = [bucket for bucket in buckets if bucket]
        budget_s = self.frontier_budget.max_simulation_seconds
        deadline = None if budget_s is None else time.monotonic() + budget_s

        children: dict[int, tuple[int, bytearray]] = {}
        ordered: list[FindingRecipeSetSimulation | None] = [None] * count
        froze_here = not gc.get_freeze_count()
        gc_was_enabled = gc.isenabled()
        if froze_here:
            gc.collect()
            gc.freeze()
            gc.disable()
        try:
            for bucket in active_buckets:
                read_fd, write_fd = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(read_fd)
                    for prev_fd in children:
                        os.close(prev_fd)
                    try:
                        payload_items: list[
                            tuple[
                                int,
                                FindingRecipeSetAssessment,
                                tuple[
                                    CodemodPlanDocument,
                                    CodemodPlanPreflightReport,
                                    CodemodSimulationReport,
                                    ArchitectureGuardReport,
                                    tuple[NominalSourceEdit, ...],
                                    dict[str, str],
                                ]
                                | None,
                            ]
                        ] = []
                        for idx in bucket:
                            if deadline is not None and time.monotonic() >= deadline:
                                sim = self._budget_exhausted_simulation(idx)
                            else:
                                sim = self._simulate_recipe_set((idx,))
                            doc_sim = sim.document_simulation
                            if doc_sim is None:
                                payload_items.append((idx, sim.assessment, None))
                            else:
                                payload_items.append(
                                    (
                                        idx,
                                        sim.assessment,
                                        (
                                            doc_sim.document,
                                            doc_sim.preflight_report,
                                            doc_sim.simulation,
                                            doc_sim.architecture_guard_report,
                                            doc_sim.edit_batch.edits,
                                            dict(
                                                doc_sim.after_snapshot_projection.source_overlay_by_file_path
                                            ),
                                        ),
                                    )
                                )
                        data = pickle.dumps(
                            ("ok", payload_items),
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    except BaseException as exc:
                        data = pickle.dumps(
                            ("err", f"{type(exc).__name__}: {exc}"),
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    with os.fdopen(write_fd, "wb") as stream:
                        stream.write(data)
                    os._exit(0)
                os.close(write_fd)
                children[read_fd] = (pid, bytearray())

            while children:
                ready_fds, _, _ = select.select(list(children.keys()), [], [])
                for fd in ready_fds:
                    chunk = os.read(fd, 1 << 20)
                    if chunk:
                        children[fd][1].extend(chunk)
                    else:
                        pid, buf = children.pop(fd)
                        os.close(fd)
                        _, status = os.waitpid(pid, 0)
                        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                            raise RuntimeError(
                                f"candidate simulation worker {pid} exited abnormally ({status})"
                            )
                        tag, payload_val = pickle.loads(bytes(buf))
                        if tag != "ok":
                            raise RuntimeError(
                                f"candidate simulation worker failed: {payload_val}"
                            )
                        for idx, assessment, doc_tuple in payload_val:
                            if doc_tuple is None:
                                sim = FindingRecipeSetSimulation(assessment)
                            else:
                                (
                                    doc,
                                    preflight,
                                    rewrite_sim,
                                    guard_report,
                                    edits,
                                    overlay,
                                ) = doc_tuple
                                doc_sim = CodemodPlanDocumentSimulation(
                                    document=doc,
                                    preflight_report=preflight,
                                    simulation=rewrite_sim,
                                    architecture_guard_report=guard_report,
                                    after_snapshot_projection=CodemodAfterSnapshotProjection(
                                        base_snapshot=snapshot,
                                        source_overlay_by_file_path=overlay,
                                    ),
                                    edit_batch=NominalEditBatch(
                                        compiler=snapshot,
                                        edits=edits,
                                    ),
                                )
                                sim = FindingRecipeSetSimulation(
                                    assessment=assessment,
                                    document_simulation=doc_sim,
                                )
                            ordered[idx] = sim
                            self.recipe_set_simulation_cache[(idx,)] = sim
        finally:
            for fd, (pid, _buf) in children.items():
                os.close(fd)
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
            if gc_was_enabled:
                gc.enable()
            if froze_here:
                gc.unfreeze()
        return tuple(cast(FindingRecipeSetSimulation, item) for item in ordered)

    @cached_property
    def pair_assessments(self) -> tuple[FindingRecipeCandidatePairAssessment, ...]:
        return tuple(
            self.assess_pair(left_index, right_index)
            for left_index, right_index in self.interacting_candidate_pairs
        )

    @cached_property
    def preliminary_evaluations(self) -> tuple[FindingRecipeEvaluation, ...]:
        evaluations: list[FindingRecipeEvaluation] = []
        for index, candidate in enumerate(self.candidates):
            simulation_assessment = self.candidate_simulations[index].assessment
            if not simulation_assessment.proved:
                evaluation = self.unproved_evaluation(
                    index,
                    simulation_assessment.reason,
                )
            else:
                evaluation = candidate.record.evaluation
            evaluations.append(evaluation)
        return tuple(evaluations)

    @cached_property
    def eligible_candidate_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, evaluation in enumerate(self.preliminary_evaluations)
            if evaluation.candidate_recipes
        )

    @cached_property
    def participating_candidate_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, simulation in enumerate(self.candidate_simulations)
            if simulation.assessment.proved
        )

    @cached_property
    def stable_participating_candidate_indices(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                self.participating_candidate_indices,
                key=lambda index: self.candidates[index].stable_identity_key,
            )
        )

    @cached_property
    def nominal_edits_by_candidate_index(
        self,
    ) -> dict[int, tuple[NominalSourceEdit, ...]]:
        if self.source_snapshot is None:
            return {}
        return {
            index: self.batch_projection.nominal_edits_for_recipe(
                self.candidates[index].record.evaluation.required_recipe,
                self.source_snapshot,
            )
            for index in self.participating_candidate_indices
        }

    @cached_property
    def physical_edits_by_candidate_index(
        self,
    ) -> dict[int, tuple[PhysicalSourceEdit, ...]]:
        if self.source_snapshot is None:
            return {}
        return {
            index: self.batch_projection.physical_edits_for_recipe(
                self.candidates[index].record.evaluation.required_recipe,
                self.source_snapshot,
            )
            for index in self.participating_candidate_indices
        }

    @cached_property
    def interacting_candidate_pairs(self) -> tuple[tuple[int, int], ...]:
        candidate_indices_by_file_path: dict[str, set[int]] = defaultdict(set)
        for index in self.participating_candidate_indices:
            for action_key in self.candidates[index].record.action_keys:
                candidate_indices_by_file_path[action_key.file_path].add(index)
            for nominal_edit in self.nominal_edits_by_candidate_index[index]:
                for file_path in nominal_edit.affected_file_paths:
                    candidate_indices_by_file_path[file_path].add(index)
            for source_edit in self.physical_edits_by_candidate_index[index]:
                candidate_indices_by_file_path[source_edit.file_path].add(index)
        same_file_pairs = {
            pair
            for candidate_indices in candidate_indices_by_file_path.values()
            for pair in combinations(sorted(candidate_indices), 2)
        }
        return tuple(
            sorted(
                pair
                for pair in same_file_pairs
                if self.candidates_have_nominal_conflict(*pair)
                or self.candidates_have_physical_interaction(*pair)
                or self.candidates_have_coalescence_conflict(*pair)
            )
        )

    def candidates_have_coalescence_conflict(
        self,
        left_index: int,
        right_index: int,
    ) -> bool:
        return any(
            type(left_edit) is type(right_edit)
            and type(left_edit).peer_coalescence_conflicts(left_edit, right_edit)
            for left_edit in self.nominal_edits_by_candidate_index[left_index]
            for right_edit in self.nominal_edits_by_candidate_index[right_index]
        )

    def candidates_have_nominal_conflict(
        self,
        left_index: int,
        right_index: int,
    ) -> bool:
        return any(
            left_key.conflicts_with(right_key)
            for left_key in self.candidates[left_index].record.action_keys
            for right_key in self.candidates[right_index].record.action_keys
        )

    def candidates_have_physical_interaction(
        self,
        left_index: int,
        right_index: int,
    ) -> bool:
        return any(
            self.physical_edits_interact(left_edit, right_edit)
            for left_edit in self.physical_edits_by_candidate_index[left_index]
            for right_edit in self.physical_edits_by_candidate_index[right_index]
        )

    @staticmethod
    def physical_edits_interact(
        left: PhysicalSourceEdit,
        right: PhysicalSourceEdit,
    ) -> bool:
        if left.file_path != right.file_path:
            return False
        if left.conflicts_with(right) or right.conflicts_with(left):
            return True
        return (
            isinstance(left, SourceInsertion)
            and right.inserts_at_same_line(left)
        )

    def assess_pair(
        self,
        left_index: int,
        right_index: int,
    ) -> FindingRecipeCandidatePairAssessment:
        unproved_candidates = tuple(
            simulation.assessment
            for simulation in (
                self.candidate_simulations[left_index],
                self.candidate_simulations[right_index],
            )
            if not simulation.assessment.proved
        )
        if unproved_candidates:
            return FindingRecipeCandidatePairAssessment(
                left_index,
                right_index,
                FindingRecipeCandidatePairDisposition.UNPROVED,
                "individual recipe simulation is unproved: "
                + "; ".join(assessment.reason for assessment in unproved_candidates),
            )
        if self.candidates_have_nominal_conflict(left_index, right_index):
            return FindingRecipeCandidatePairAssessment(
                left_index,
                right_index,
                FindingRecipeCandidatePairDisposition.CONFLICTING,
                "nominal source action identities conflict",
            )
        simulations = (
            self.simulate_recipe_set((left_index, right_index)),
            self.simulate_recipe_set((right_index, left_index)),
        )
        conflicting_compositions = tuple(
            simulation.assessment
            for simulation in simulations
            if simulation.assessment.disposition.conflicting
        )
        if len(conflicting_compositions) == len(simulations):
            return FindingRecipeCandidatePairAssessment(
                left_index,
                right_index,
                FindingRecipeCandidatePairDisposition.CONFLICTING,
                "recipe source edits conflict in both composition orders",
            )
        unproved_compositions = tuple(
            simulation.assessment
            for simulation in simulations
            if not simulation.assessment.proved
        )
        if unproved_compositions:
            return FindingRecipeCandidatePairAssessment(
                left_index,
                right_index,
                FindingRecipeCandidatePairDisposition.UNPROVED,
                "composed recipe simulation is unproved: "
                + "; ".join(assessment.reason for assessment in unproved_compositions),
            )
        if (
            simulations[0].required_document_simulation.simulation.rewritten_sources
            != simulations[1].required_document_simulation.simulation.rewritten_sources
        ):
            # Both composition orders simulate cleanly and pass every guard; they
            # differ only in the textual order of independent insertions (e.g.
            # two sibling mixins anchored above the same base class). Canonical
            # `stable_identity_key` ordering determines one clean batch, which
            # `solve()` still proves jointly via `simulate_recipe_set`.
            return FindingRecipeCandidatePairAssessment(
                left_index,
                right_index,
                FindingRecipeCandidatePairDisposition.COMPATIBLE,
                "the nominal codemod document composes cleanly in canonical order",
            )
        return FindingRecipeCandidatePairAssessment(
            left_index,
            right_index,
            FindingRecipeCandidatePairDisposition.COMPATIBLE,
            "the nominal codemod document composes and simulates cleanly",
        )

    def components_for(
        self,
        candidate_indices: tuple[int, ...],
    ) -> tuple[tuple[int, ...], ...]:
        ordered_indices = tuple(
            sorted(
                candidate_indices,
                key=lambda index: self.candidates[index].stable_identity_key,
            )
        )
        vertex_position_by_candidate_index = {
            candidate_index: vertex_position
            for vertex_position, candidate_index in enumerate(ordered_indices)
        }
        return ConfusabilityGraph(
            vertices=ordered_indices,
            edges=tuple(
                VertexIndexEdge.from_indices(
                    vertex_position_by_candidate_index[assessment.left_index],
                    vertex_position_by_candidate_index[assessment.right_index],
                )
                for assessment in self.pair_assessments
                if not assessment.disposition.compatible
                and assessment.left_index in vertex_position_by_candidate_index
                and assessment.right_index in vertex_position_by_candidate_index
            ),
        ).connected_components

    @cached_property
    def trajectory_batch_enumeration(self) -> FindingRecipeCandidateBatchEnumeration:
        """Enumerate every pairwise-compatible batch up to the explicit budget."""

        ordered_indices = self.stable_participating_candidate_indices
        pair_dispositions = {
            assessment.edge: assessment.disposition
            for assessment in self.pair_assessments
        }
        batches: list[tuple[int, ...]] = []
        pending_batches = [
            ((candidate_index,), ordered_indices[position + 1 :])
            for position, candidate_index in reversed(tuple(enumerate(ordered_indices)))
        ]
        while pending_batches:
            candidate_batch, remaining_indices = pending_batches.pop()
            if len(batches) == self.frontier_budget.max_candidate_batches:
                return FindingRecipeCandidateBatchEnumeration.from_batches(
                    batches, truncated=True
                )
            batches.append(candidate_batch)
            compatible_extensions = tuple(
                (position, candidate_index)
                for position, candidate_index in enumerate(remaining_indices)
                if all(
                    pair_dispositions[
                        tuple(sorted((selected, candidate_index)))
                    ].compatible
                    for selected in candidate_batch
                    if tuple(sorted((selected, candidate_index))) in pair_dispositions
                )
            )
            pending_batches.extend(
                (
                    (*candidate_batch, candidate_index),
                    remaining_indices[position + 1 :],
                )
                for position, candidate_index in reversed(compatible_extensions)
            )
        return FindingRecipeCandidateBatchEnumeration.from_batches(
            batches, truncated=False
        )

    @cached_property
    def maximal_batch_enumeration(self) -> FindingRecipeCandidateBatchEnumeration:
        """Batches that take a maximal compatible choice from every conflict component.

        Candidates in different components of the incompatibility graph are
        pairwise compatible, so applying them together commutes with applying
        any subset first and the rest later: a subset batch reaches no terminal
        that a maximal batch's trajectory does not. Enumerating every subset of
        independent candidates is therefore exponential work for one result
        (2^n states for n independent rewrites, each holding a projected scan).
        The frontier uses these batches when every one of them simulates
        cleanly, and falls back to the full enumeration when one does not.
        """

        choices = tuple(
            self.maximal_compatible_sets(component)
            for component in self.components_for(
                self.stable_participating_candidate_indices
            )
        )
        batches: list[tuple[int, ...]] = []
        for combination in product(*choices):
            if len(batches) == self.frontier_budget.max_candidate_batches:
                return FindingRecipeCandidateBatchEnumeration.from_batches(
                    batches, truncated=True
                )
            batches.append(
                tuple(
                    sorted(
                        (index for chosen in combination for index in chosen),
                        key=lambda index: self.candidates[index].stable_identity_key,
                    )
                )
            )
        return FindingRecipeCandidateBatchEnumeration.from_batches(
            (batch for batch in batches if batch),
            truncated=False,
        )

    def maximal_compatible_sets(
        self, component: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        """The maximal pairwise-compatible subsets of one conflict component.

        Enumerates maximal cliques of the component's compatibility graph directly
        with Tomita-pivoted Bron–Kerbosch, capped at one past
        `frontier_budget.max_candidate_batches` so downstream batch enumeration
        detects truncation without materializing an exponential power set.
        """

        if not component:
            return ()
        comp_set = set(component)
        pos = {vertex: rank for rank, vertex in enumerate(component)}
        compat: dict[int, set[int]] = {
            vertex: comp_set - {vertex} for vertex in component
        }
        for assessment in self.pair_assessments:
            if assessment.disposition.compatible:
                continue
            left, right = assessment.edge
            if left in comp_set and right in comp_set:
                compat[left].discard(right)
                compat[right].discard(left)

        limit = self.frontier_budget.max_candidate_batches + 1
        maximal: list[tuple[int, ...]] = []

        def _bron_kerbosch(
            chosen: list[int],
            candidates: set[int],
            excluded: set[int],
        ) -> None:
            if len(maximal) >= limit:
                return
            if not candidates and not excluded:
                if chosen:
                    maximal.append(tuple(sorted(chosen, key=pos.__getitem__)))
                return
            union = candidates | excluded
            pivot = max(
                union,
                key=lambda vertex: (len(candidates & compat[vertex]), -pos[vertex]),
            )
            for vertex in sorted(candidates - compat[pivot], key=pos.__getitem__):
                if len(maximal) >= limit:
                    return
                neighbors = compat[vertex]
                chosen.append(vertex)
                _bron_kerbosch(
                    chosen,
                    candidates & neighbors,
                    excluded & neighbors,
                )
                chosen.pop()
                candidates.remove(vertex)
                excluded.add(vertex)

        _bron_kerbosch([], set(component), set())
        return tuple(maximal)

    @cached_property
    def trajectory_frontier(self) -> FindingRecipeTrajectoryFrontier:
        obstacles = [
            FindingRecipeTrajectoryObstacle(
                kind=FindingRecipeTrajectoryObstacleKind.CANDIDATE_SIMULATION,
                finding_ids=(self.candidates[index].finding_id,),
                reason=simulation.assessment.reason,
            )
            for index, simulation in enumerate(self.candidate_simulations)
            if not simulation.assessment.proved
        ]
        obstacles.extend(
            FindingRecipeTrajectoryObstacle(
                kind=FindingRecipeTrajectoryObstacleKind.PAIR_COMPOSITION,
                finding_ids=tuple(
                    sorted(
                        self.candidates[index].finding_id for index in assessment.edge
                    )
                ),
                reason=assessment.reason,
            )
            for assessment in self.pair_assessments
            if assessment.disposition.unproved
        )
        maximal = self.maximal_batch_enumeration
        branches: list[FindingRecipeTrajectoryBranch] = []
        branch_keys: set[tuple[str, ...]] = set()

        def record_clean_batch(
            candidate_indices: tuple[int, ...],
            simulation: FindingRecipeSetSimulation | None = None,
        ) -> FindingRecipeSetSimulation:
            sim = (
                simulation
                if simulation is not None
                else self.simulate_recipe_set(candidate_indices)
            )
            if sim.assessment.disposition.clean:
                finding_ids = tuple(
                    self.candidates[index].finding_id for index in candidate_indices
                )
                if finding_ids not in branch_keys:
                    branch_keys.add(finding_ids)
                    branches.append(
                        FindingRecipeTrajectoryBranch(
                            document_simulation=sim.required_document_simulation,
                            finding_ids=finding_ids,
                            assessment=sim.assessment,
                        )
                    )
            return sim

        if maximal.truncated:
            enumeration = maximal
            admitted = self._admitted_batch_indices
            if admitted:
                record_clean_batch(admitted)
            singleton_batch = tuple(
                sorted(
                    (
                        component[0]
                        for component in self.components_for(
                            self.stable_participating_candidate_indices
                        )
                        if len(component) == 1
                    ),
                    key=lambda index: self.candidates[index].stable_identity_key,
                )
            )
            if singleton_batch and singleton_batch != admitted:
                record_clean_batch(singleton_batch)
        else:
            maximal_simulations = tuple(
                (candidate_indices, self.simulate_recipe_set(candidate_indices))
                for candidate_indices in maximal.candidate_index_batches
            )
            if all(
                simulation.assessment.disposition.clean
                for _indices, simulation in maximal_simulations
            ):
                enumeration = maximal
                for candidate_indices, simulation in maximal_simulations:
                    record_clean_batch(candidate_indices, simulation)
            else:
                enumeration = self.trajectory_batch_enumeration
                if not enumeration.truncated:
                    for candidate_indices in enumeration.candidate_index_batches:
                        simulation = record_clean_batch(candidate_indices)
                        if not simulation.assessment.disposition.clean:
                            obstacles.append(
                                FindingRecipeTrajectoryObstacle(
                                    kind=FindingRecipeTrajectoryObstacleKind.BATCH_SIMULATION,
                                    finding_ids=tuple(
                                        self.candidates[index].finding_id
                                        for index in candidate_indices
                                    ),
                                    reason=simulation.assessment.reason,
                                )
                            )
                else:
                    for candidate_indices, simulation in maximal_simulations:
                        record_clean_batch(candidate_indices, simulation)
                    admitted = self._admitted_batch_indices
                    if admitted:
                        record_clean_batch(admitted)
        if enumeration.truncated:
            obstacles.append(
                FindingRecipeTrajectoryObstacle(
                    kind=FindingRecipeTrajectoryObstacleKind.ENUMERATION_BUDGET,
                    finding_ids=tuple(
                        self.candidates[index].finding_id
                        for index in self.stable_participating_candidate_indices
                    ),
                    reason=(
                        "compatible candidate batches exceed the declared "
                        f"limit of {self.frontier_budget.max_candidate_batches}"
                    ),
                )
            )
        return FindingRecipeTrajectoryFrontier(
            budget=self.frontier_budget,
            branches=tuple(branches),
            obstacles=tuple(obstacles),
        )

    def _ordered_component_subsets(
        self,
        component: tuple[int, ...],
    ) -> tuple[tuple[int, ...], ...]:
        """Compatible subsets of one proved conflict component in deterministic
        preference order: largest first, tie-broken by `stable_identity_key`."""

        ordered = tuple(
            sorted(
                component,
                key=lambda index: self.candidates[index].stable_identity_key,
            )
        )
        rank = {index: pos for pos, index in enumerate(ordered)}
        maximal = self.maximal_compatible_sets(ordered)
        if not maximal:
            return ()
        return tuple(
            sorted(
                maximal,
                key=lambda subset: (
                    -len(subset),
                    tuple(rank[index] for index in subset),
                ),
            )
        )

    def _batch_assessment(
        self,
        candidate_indices: tuple[int, ...],
    ) -> FindingRecipeSetAssessment:
        return (
            self.candidate_simulations[candidate_indices[0]].assessment
            if len(candidate_indices) == 1
            else self.simulate_recipe_set(candidate_indices).assessment
        )

    def _admit_conflict_free_prefix(
        self,
        base: tuple[int, ...],
        base_assessment: FindingRecipeSetAssessment | None,
        additions: tuple[int, ...],
        key_of: Callable[[int], tuple[str, ...]],
    ) -> tuple[tuple[int, ...], FindingRecipeSetAssessment | None]:
        """Admit the largest conflict-free subset of `additions` onto `base` via binary split.

        Fast path: 1 simulation when all `additions` compose cleanly. When `k` recipes
        close a multi-op conflict (such as a combined top-level import cycle), isolates
        and drops only those `k` recipes in O(k log n) simulations instead of rejecting
        the entire batch.
        """

        if not additions:
            return base, base_assessment
        trial = tuple(sorted((*base, *additions), key=key_of))
        assessment = self._batch_assessment(trial)
        if assessment.proved:
            return trial, assessment
        if len(additions) == 1:
            return base, base_assessment
        mid = len(additions) // 2
        left_batch, left_assessment = self._admit_conflict_free_prefix(
            base, base_assessment, additions[:mid], key_of
        )
        return self._admit_conflict_free_prefix(
            left_batch, left_assessment, additions[mid:], key_of
        )

    def _admit_components(
        self,
        singleton_indices: set[int],
        proved_components: tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[int, ...], FindingRecipeSetAssessment | None]:
        """Admit conflict-free singletons plus the largest jointly-proved
        compatible subset from each proved conflict component."""

        key_of = lambda index: self.candidates[index].stable_identity_key
        preferred_by_component = tuple(
            subsets[0]
            for component in proved_components
            for subsets in (self._ordered_component_subsets(component),)
            if subsets
        )
        combined_indices = tuple(
            sorted(
                singleton_indices.union(*preferred_by_component),
                key=key_of,
            )
        )
        if not combined_indices:
            return (), None
        combined_assessment = self._batch_assessment(combined_indices)
        if combined_assessment.proved:
            return combined_indices, combined_assessment

        ordered_singletons = tuple(sorted(singleton_indices, key=key_of))
        accepted, accepted_assessment = self._admit_conflict_free_prefix(
            (), None, ordered_singletons, key_of
        )

        for component in proved_components:
            subsets = self._ordered_component_subsets(component)
            best_addition: tuple[int, ...] = ()
            best_batch: tuple[int, ...] = accepted
            best_assessment: FindingRecipeSetAssessment | None = (
                accepted_assessment
            )
            for subset in subsets:
                if len(subset) <= len(best_addition):
                    break
                trial = tuple(sorted((*accepted, *subset), key=key_of))
                trial_assessment = self._batch_assessment(trial)
                if trial_assessment.proved:
                    best_addition = subset
                    best_batch = trial
                    best_assessment = trial_assessment
                    break
                if len(subset) <= 1:
                    continue
                grown: list[int] = []
                grown_batch = accepted
                grown_assessment = accepted_assessment
                for index in subset:
                    step_batch = tuple(
                        sorted((*accepted, *grown, index), key=key_of)
                    )
                    step_assessment = self._batch_assessment(step_batch)
                    if step_assessment.proved:
                        grown.append(index)
                        grown_batch = step_batch
                        grown_assessment = step_assessment
                if len(grown) > len(best_addition):
                    best_addition = tuple(grown)
                    best_batch = grown_batch
                    best_assessment = grown_assessment
            if best_addition:
                accepted = best_batch
                accepted_assessment = best_assessment

        if not accepted:
            return combined_indices, combined_assessment
        return accepted, accepted_assessment

    @cached_property
    def _admitted_batch_indices(self) -> tuple[int, ...]:
        singleton_indices: set[int] = set()
        proved_components: list[tuple[int, ...]] = []
        for component in self.components_for(self.eligible_candidate_indices):
            if len(component) == 1:
                singleton_indices.update(component)
                continue
            # Every candidate in `component` was already proved clean on its own, and
            # `maximal_compatible_sets` excludes both conflicting and unproved pairs, so
            # pass the component through for greedy subset admission instead of discarding
            # all healthy recipes in the component when one pair is unproved.
            proved_components.append(component)
        proved_components.sort(
            key=lambda component: min(
                self.candidates[index].stable_identity_key for index in component
            )
        )
        batched_indices, assessment = self._admit_components(
            singleton_indices, tuple(proved_components)
        )
        if assessment is None or not assessment.proved:
            return ()
        return batched_indices

    def solve(self) -> CurrentSnapshotRecipeBatchResult:
        evaluations = list(self.preliminary_evaluations)
        eligible_indices = self.eligible_candidate_indices
        singleton_indices: set[int] = set()
        proved_components: list[tuple[int, ...]] = []
        for component in self.components_for(eligible_indices):
            if len(component) == 1:
                singleton_indices.update(component)
                continue
            component_assessments = tuple(
                assessment
                for assessment in self.pair_assessments
                if assessment.left_index in component
                and assessment.right_index in component
            )
            unproved_assessments = tuple(
                assessment
                for assessment in component_assessments
                if assessment.disposition.unproved
            )
            if unproved_assessments:
                reason = self.unproved_reason(unproved_assessments)
                for index in component:
                    evaluations[index] = self.unproved_evaluation(index, reason)
                proved_components.append(component)
                continue
            evidence = self.conflict_evidence(component, component_assessments)
            for index in component:
                evaluations[index] = self.conflicting_branch_evaluation(
                    index,
                    evidence,
                )
            proved_components.append(component)

        proved_components.sort(
            key=lambda component: min(
                self.candidates[index].stable_identity_key for index in component
            )
        )
        batched_indices, batch_assessment = self._admit_components(
            singleton_indices, tuple(proved_components)
        )
        if not batched_indices or batch_assessment is None:
            return CurrentSnapshotRecipeBatchResult(
                candidates=self.candidates,
                evaluations=tuple(evaluations),
                trajectory_frontier=self.trajectory_frontier,
            )
        if not batch_assessment.proved:
            reason = batch_assessment.reason
            for index in batched_indices:
                evaluations[index] = self.unproved_evaluation(index, reason)
            return CurrentSnapshotRecipeBatchResult(
                candidates=self.candidates,
                evaluations=tuple(evaluations),
                trajectory_frontier=self.trajectory_frontier,
            )

        admitted_by_operations: dict[
            tuple[RefactorRecipeOperation, ...],
            RefactorRecipe,
        ] = {}
        for index in batched_indices:
            evaluations[index] = self.current_snapshot_batch_candidate_evaluation(index)
            admitted_recipe = evaluations[index].required_recipe
            admitted_by_operations.setdefault(
                admitted_recipe.operations,
                admitted_recipe,
            )
        admitted_index_set = frozenset(batched_indices)
        for index, evaluation in enumerate(evaluations):
            if index in admitted_index_set or not isinstance(
                evaluation, ConflictingTrajectoryBranchEvaluation
            ):
                continue
            covering_recipe = admitted_by_operations.get(
                evaluation.required_recipe.operations
            )
            if covering_recipe is not None:
                evaluations[index] = CoveredRecipeEvaluation(
                    rejection_reason=(
                        f"covered by identical recipe {covering_recipe.recipe_id}"
                    ),
                    evaluation_declaration_type=(
                        evaluation.required_executable_declaration_type
                    ),
                )
        return CurrentSnapshotRecipeBatchResult(
            candidates=self.candidates,
            evaluations=tuple(evaluations),
            trajectory_frontier=self.trajectory_frontier,
        )

    def unproved_reason(
        self,
        assessments: tuple[FindingRecipeCandidatePairAssessment, ...],
    ) -> str:
        return "unproved pair compatibility: " + "; ".join(
            assessment.reason for assessment in assessments
        )

    def simulate_recipe_set(
        self,
        candidate_indices: tuple[int, ...],
    ) -> FindingRecipeSetSimulation:
        cached_simulation = self.recipe_set_simulation_cache.get(candidate_indices)
        if cached_simulation is not None:
            return cached_simulation
        simulation = self._simulate_recipe_set(candidate_indices)
        self.recipe_set_simulation_cache[candidate_indices] = simulation
        return simulation

    def _simulate_recipe_set(
        self,
        candidate_indices: tuple[int, ...],
    ) -> FindingRecipeSetSimulation:
        if not candidate_indices:
            return FindingRecipeSetSimulation(
                FindingRecipeSetAssessment(
                    candidate_indices=(),
                    disposition=FindingRecipeSetDisposition.EMPTY_BATCH,
                    reason="the candidate batch is empty",
                )
            )
        if self.source_snapshot is None:
            return FindingRecipeSetSimulation(
                FindingRecipeSetAssessment(
                    candidate_indices=candidate_indices,
                    disposition=FindingRecipeSetDisposition.UNPROVED,
                    reason="recipe-set simulation requires a source snapshot",
                )
            )
        recipes = tuple(
            self.candidates[index].record.evaluation.required_recipe
            for index in candidate_indices
        )
        try:
            document = CodemodPlanDocument(recipes=recipes)
            simulation = document.simulate(self.source_snapshot)
            simulation.preflight_report.require_clean()
        except (
            PhysicalSourceEditConflictError,
            PlannedRewriteConflictError,
        ) as error:
            disposition = (
                FindingRecipeSetDisposition.CONFLICTING
                if len(candidate_indices) > 1
                else FindingRecipeSetDisposition.UNPROVED
            )
            return FindingRecipeSetSimulation(
                FindingRecipeSetAssessment(
                    candidate_indices=candidate_indices,
                    disposition=disposition,
                    reason=f"recipe set has conflicting source edits: {error}",
                )
            )
        except Exception as error:  # noqa: BLE001
            return FindingRecipeSetSimulation(
                FindingRecipeSetAssessment(
                    candidate_indices=candidate_indices,
                    disposition=FindingRecipeSetDisposition.UNPROVED,
                    reason=f"recipe set cannot be simulated ({type(error).__name__}): {error}",
                )
            )
        if not simulation.is_clean:
            return FindingRecipeSetSimulation(
                FindingRecipeSetAssessment(
                    candidate_indices=candidate_indices,
                    disposition=FindingRecipeSetDisposition.UNPROVED,
                    reason=(
                        "recipe set violates "
                        f"{simulation.architecture_guard_report.violation_count} "
                        "architecture guard(s)"
                    ),
                )
            )
        new_cycles = simulation.required_after_snapshot.module_import_graph.newly_introduced_cycles_for_files(
            self.source_snapshot.module_import_graph,
            changed_file_paths=simulation.simulation.rewritten_sources,
        )
        if new_cycles:
            disposition = (
                FindingRecipeSetDisposition.CONFLICTING
                if len(candidate_indices) > 1
                else FindingRecipeSetDisposition.UNPROVED
            )
            return FindingRecipeSetSimulation(
                FindingRecipeSetAssessment(
                    candidate_indices=candidate_indices,
                    disposition=disposition,
                    reason=(
                        "recipe set closes a top-level import cycle: "
                        + " -> ".join(new_cycles[0].cycle)
                    ),
                )
            )
        if len(candidate_indices) == 1:
            finding = self.candidates[candidate_indices[0]].record.finding
            evidence_paths = tuple(
                Path(item.file_path) for item in finding.evidence if item.file_path
            )
            if evidence_paths and all(
                PythonSourcePathPolicy.is_test_path(path) for path in evidence_paths
            ):
                mutated_prod = tuple(
                    file_path
                    for file_path in simulation.simulation.changed_file_paths
                    if not PythonSourcePathPolicy.is_test_path(Path(file_path))
                )
                if mutated_prod:
                    return FindingRecipeSetSimulation(
                        FindingRecipeSetAssessment(
                            candidate_indices=candidate_indices,
                            disposition=FindingRecipeSetDisposition.UNPROVED,
                            reason=(
                                "test-module finding refuses to modify production "
                                f"module(s): {', '.join(mutated_prod)}"
                            ),
                        )
                    )
        return FindingRecipeSetSimulation(
            assessment=FindingRecipeSetAssessment.from_clean_document_simulation(
                candidate_indices,
                simulation,
            ),
            document_simulation=simulation,
        )

    def unproved_evaluation(
        self,
        index: int,
        reason: str,
    ) -> UnprovedRecipePlanEvaluation:
        evaluation = self.candidates[index].record.evaluation
        return UnprovedRecipePlanEvaluation(
            executable_recipe=evaluation.required_recipe,
            evaluation_declaration_type=(
                evaluation.required_executable_declaration_type
            ),
            reason=reason,
        )

    def conflicting_branch_evaluation(
        self,
        index: int,
        evidence: CurrentSnapshotRecipeConflictEvidence,
    ) -> ConflictingTrajectoryBranchEvaluation:
        evaluation = self.candidates[index].record.evaluation
        return ConflictingTrajectoryBranchEvaluation(
            executable_recipe=evaluation.required_recipe,
            evaluation_declaration_type=(
                evaluation.required_executable_declaration_type
            ),
            evidence=evidence,
        )

    def current_snapshot_batch_candidate_evaluation(
        self,
        index: int,
    ) -> CurrentSnapshotBatchCandidateEvaluation:
        evaluation = self.candidates[index].record.evaluation
        return CurrentSnapshotBatchCandidateEvaluation(
            executable_recipe=evaluation.required_recipe,
            evaluation_declaration_type=(
                evaluation.required_executable_declaration_type
            ),
        )

    def conflict_evidence(
        self,
        component: tuple[int, ...],
        assessments: tuple[FindingRecipeCandidatePairAssessment, ...],
    ) -> CurrentSnapshotRecipeConflictEvidence:
        return CurrentSnapshotRecipeConflictEvidence(
            component_candidate_indices=component,
            component_finding_ids=tuple(
                self.candidates[index].finding_id for index in component
            ),
            candidate_assessments=tuple(
                self.candidate_simulations[index].assessment for index in component
            ),
            pair_assessments=assessments,
        )


@ScanCache.scope()
def codemod_plan_from_findings(
    findings: Iterable[RefactorFinding],
    *,
    detector_ids: Iterable[str] = (),
    frontier_budget: FindingRecipeFrontierBudget | None = None,
    selector_context: CodemodSelectorContext | None = None,
) -> FindingRecipePlan:
    """Build executable recipes for supported high-confidence findings."""

    return FindingRecipePlanBuilder(
        findings=tuple(findings),
        detector_ids=frozenset(detector_ids),
        frontier_budget=(
            frontier_budget
            if frontier_budget is not None
            else FindingRecipeFrontierBudget()
        ),
    ).plan(selector_context=selector_context)


def format_codemod_unified_diff(
    simulation: CodemodSimulationReport,
    source_by_path: Mapping[str, str],
    *,
    fromfile_prefix: str = "a/",
    tofile_prefix: str = "b/",
) -> str:
    """Render a unified diff for a simulated codemod report."""

    diff_lines: list[str] = []
    original_by_path = {**source_by_path, **simulation.text_file_sources_before}
    for file_path in simulation.changed_file_paths:
        original_source = original_by_path.get(file_path, "")
        rewritten_source = simulation.rewritten_source(file_path)
        diff_lines.extend(
            difflib.unified_diff(
                original_source.splitlines(keepends=True),
                (rewritten_source or "").splitlines(keepends=True),
                fromfile=DiffPathPrefixAuthority(fromfile_prefix).path(file_path),
                tofile=(
                    "/dev/null"
                    if rewritten_source is None
                    else DiffPathPrefixAuthority(tofile_prefix).path(file_path)
                ),
            )
        )
    return "".join(diff_lines)


def apply_codemod_simulation(
    simulation: CodemodSimulationReport,
    *,
    encoding: str = "utf-8",
) -> tuple[str, ...]:
    """Commit a revision-checked codemod transaction."""

    return CodemodSimulationWriter(simulation, encoding=encoding).apply()


@dataclass(frozen=True)
class CommittedCodemodSource:
    """One installed source plus enough state to roll it back."""

    target_path: Path
    backup_path: Path | None

    def rollback(self) -> None:
        if self.backup_path is None:
            self.target_path.unlink(missing_ok=True)
            return
        os.replace(self.backup_path, self.target_path)

    def unlink_backup(self):
        """Remove this committed source's backup file when one was created."""
        if self.backup_path is not None:
            self.backup_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class CodemodSimulationWriter:
    """Validate, stage, commit, and roll back one simulated write set."""

    simulation: CodemodSimulationReport
    encoding: str = "utf-8"

    def apply(self) -> tuple[str, ...]:
        ExecutionCancelled.require_live_caller(action="codemod writeback")
        self.simulation.require_current_sources(encoding=self.encoding)
        staged_paths = self.stage_sources()
        committed_sources: list[CommittedCodemodSource] = []
        try:
            ExecutionCancelled.require_live_caller(action="codemod writeback")
            self.simulation.require_current_sources(encoding=self.encoding)
            for file_path in self.simulation.changed_file_paths:
                revision = self.simulation.base_revision_by_file_path[file_path]
                committed_sources.append(
                    self.commit_deletion(revision)
                    if file_path in self.simulation.removed_file_paths
                    else self.commit_source(revision, staged_paths[file_path])
                )
        except BaseException:
            for committed_source in reversed(committed_sources):
                committed_source.rollback()
            raise
        finally:
            for staged_path in staged_paths.values():
                staged_path.unlink(missing_ok=True)
        for committed_source in committed_sources:
            committed_source.unlink_backup()
        return self.simulation.changed_file_paths

    def stage_sources(self) -> Mapping[str, Path]:
        staged_paths: dict[str, Path] = {}
        try:
            for file_path, source in self.simulation.written_sources.items():
                target_path = Path(file_path)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                file_descriptor, staged_path_value = tempfile.mkstemp(
                    prefix=f".{target_path.name}.nra-stage-",
                    dir=target_path.parent,
                    text=True,
                )
                staged_path = Path(staged_path_value)
                try:
                    with os.fdopen(
                        file_descriptor,
                        "w",
                        encoding=self.encoding,
                        newline="",
                    ) as staged_file:
                        staged_file.write(source)
                        staged_file.flush()
                        os.fsync(staged_file.fileno())
                    staged_path.chmod(
                        stat.S_IMODE(target_path.stat().st_mode)
                        if target_path.exists()
                        else 0o644
                    )
                except BaseException:
                    staged_path.unlink(missing_ok=True)
                    raise
                staged_paths[file_path] = staged_path
        except BaseException:
            for staged_path in staged_paths.values():
                staged_path.unlink(missing_ok=True)
            raise
        return staged_paths

    def commit_source(
        self,
        revision: CodemodSourceRevision,
        staged_path: Path,
    ) -> CommittedCodemodSource:
        target_path = Path(revision.file_path)
        if revision.source_hash is None:
            os.link(staged_path, target_path)
            staged_path.unlink()
            return CommittedCodemodSource(target_path, None)
        backup_path = self.reserve_backup_path(target_path)
        os.replace(target_path, backup_path)
        try:
            revision.require_path_state(backup_path, encoding=self.encoding)
            os.replace(staged_path, target_path)
        except BaseException:
            os.replace(backup_path, target_path)
            raise
        return CommittedCodemodSource(target_path, backup_path)

    def commit_deletion(
        self,
        revision: CodemodSourceRevision,
    ) -> CommittedCodemodSource:
        """Move the file aside; rollback moves it back, success removes it."""

        target_path = Path(revision.file_path)
        backup_path = self.reserve_backup_path(target_path)
        os.replace(target_path, backup_path)
        try:
            revision.require_path_state(backup_path, encoding=self.encoding)
        except BaseException:
            os.replace(backup_path, target_path)
            raise
        return CommittedCodemodSource(target_path, backup_path)

    @staticmethod
    def reserve_backup_path(target_path: Path) -> Path:
        file_descriptor, backup_path_value = tempfile.mkstemp(
            prefix=f".{target_path.name}.nra-backup-",
            dir=target_path.parent,
        )
        os.close(file_descriptor)
        backup_path = Path(backup_path_value)
        backup_path.unlink()
        return backup_path


@dataclass(frozen=True)
class DiffPathPrefixAuthority:
    """Render diff paths with an optional prefix."""

    prefix: str

    def path(self, file_path: str) -> str:
        if not self.prefix:
            return file_path
        return f"{self.prefix}{file_path.removeprefix('/')}"


def _resolved_rewrite_span(
    lines: list[str],
    resolved_rewrite: ResolvedSourceRewrite,
) -> tuple[int, int]:
    target = resolved_rewrite.target
    start_index = target.line - 1
    end_index = target.end_line
    is_empty_module_span = (
        target.node_kind.is_module and target.line == 1 and target.end_line == 1
    )
    if not lines and is_empty_module_span:
        start_index = 0
        end_index = 0
    if start_index < 0 or end_index > len(lines):
        raise ValueError(f"Target {target.target_id!r} span is outside source")
    return start_index, end_index


@dataclass(frozen=True)
class SourceRewriteSimulationAuthority(IndexedSourceAuthority):
    """Validate and simulate source-index anchored rewrite batches."""

    backend: CodemodBackend
    known_hashes: Mapping[str, str] | None = None

    def _resolve_and_group_rewrites(
        self,
        rewrites: Iterable[PlannedSourceRewrite],
    ) -> dict[str, list[ResolvedSourceRewrite]]:
        resolved = PlannedRewriteSelectionAuthority(
            self.source_index
        ).resolved_rewrites(rewrites)
        grouped: dict[str, list[ResolvedSourceRewrite]] = {}
        for item in resolved:
            file_path = item.target.file_path
            if file_path not in self.sources_by_file_path:
                raise KeyError(f"Missing source text for {file_path!r}")
            for contributor in item.rewrite.contributors:
                contributor.require_source(self.sources_by_file_path)
            grouped.setdefault(file_path, []).append(item)
        return grouped

    def _validate_rewritten_sources(
        self,
        rewritten_paths: tuple[str, ...],
        changed_sources: Mapping[str, str],
    ) -> None:
        for file_path in rewritten_paths:
            self.backend.validate_source(changed_sources[file_path], file_path)
        validate_rewritten_lexical_scopes_batch(
            tuple(
                (
                    file_path,
                    self.sources_by_file_path[file_path],
                    changed_sources[file_path],
                )
                for file_path in rewritten_paths
            )
        )

    def validate_rewrites(
        self,
        rewrites: Iterable[PlannedSourceRewrite],
    ) -> dict[str, str]:
        """Apply and validate only touched files without capturing untouched base revisions."""

        grouped = self._resolve_and_group_rewrites(rewrites)
        rewritten_paths = tuple(sorted(grouped))
        changed_sources: dict[str, str] = {}
        for file_path in rewritten_paths:
            lines = self.sources_by_file_path[file_path].splitlines(keepends=True)
            for resolved_rewrite in sorted(
                grouped[file_path],
                key=lambda item: (item.target.line, item.target.end_line),
                reverse=True,
            ):
                start_index, end_index = _resolved_rewrite_span(
                    lines,
                    resolved_rewrite,
                )
                lines[start_index:end_index] = (
                    resolved_rewrite.rewrite.replacement_source.splitlines(
                        keepends=True
                    )
                )
            changed_sources[file_path] = "".join(lines)
        self._validate_rewritten_sources(rewritten_paths, changed_sources)
        return changed_sources

    @ScanCache.scope()
    def simulate(
        self,
        rewrites: Iterable[PlannedSourceRewrite],
    ) -> CodemodSimulationReport:
        grouped = self._resolve_and_group_rewrites(rewrites)
        simulated: list[SimulatedSourceRewrite] = []
        rewritten_paths = tuple(sorted(grouped))
        changed_sources: dict[str, str] = {}
        for file_path in rewritten_paths:
            lines = self.sources_by_file_path[file_path].splitlines(keepends=True)
            for resolved_rewrite in sorted(
                grouped[file_path],
                key=lambda item: (item.target.line, item.target.end_line),
                reverse=True,
            ):
                simulated.append(self.apply_resolved_rewrite(lines, resolved_rewrite))
            changed_sources[file_path] = "".join(lines)
        self._validate_rewritten_sources(rewritten_paths, changed_sources)
        return CodemodSimulationReport(
            rewrites=sorted_tuple(
                simulated,
                key=lambda item: (
                    item.file_path,
                    item.line,
                    item.end_line,
                    item.qualname,
                ),
            ),
            rewritten_sources=changed_sources,
            parse_validation=CodemodParseValidationReport(
                backend=self.backend,
                validated_file_paths=rewritten_paths,
                parse_valid=True,
            ),
            base_revisions=CodemodSourceRevision.capture(
                self.sources_by_file_path,
                known_hashes=self.known_hashes,
            ),
        )

    def apply_resolved_rewrite(
        self,
        lines: list[str],
        resolved_rewrite: ResolvedSourceRewrite,
    ) -> SimulatedSourceRewrite:
        rewrite = resolved_rewrite.rewrite
        target = resolved_rewrite.target
        start_index, end_index = _resolved_rewrite_span(lines, resolved_rewrite)
        original_source = "".join(lines[start_index:end_index])
        replacement_lines = rewrite.replacement_source.splitlines(keepends=True)
        lines[start_index:end_index] = replacement_lines
        return SimulatedSourceRewrite(
            target_id=target.target_id,
            file_path=target.file_path,
            qualname=target.qualname,
            line=target.line,
            end_line=target.end_line,
            original_source=original_source,
            replacement_source="".join(replacement_lines),
            rationale=rewrite.rationale,
            contributors=rewrite.contributors,
        )

def simulate_planned_rewrites(
    source_index: SourceIndex,
    rewrites: Iterable[PlannedSourceRewrite],
    source_by_path: Mapping[str, str],
    *,
    backend: CodemodBackend | None = None,
    known_hashes: Mapping[str, str] | None = None,
) -> CodemodSimulationReport:
    """Simulate source-index target replacements over in-memory source text."""

    return SourceRewriteSimulationAuthority(
        source_index=source_index,
        sources_by_file_path=source_by_path,
        backend=backend or CodemodBackend.AST_SPAN,
        known_hashes=known_hashes,
    ).simulate(rewrites)


def validate_planned_rewrites(
    source_index: SourceIndex,
    rewrites: Iterable[PlannedSourceRewrite],
    source_by_path: Mapping[str, str],
    *,
    backend: CodemodBackend | None = None,
) -> dict[str, str]:
    """Validate source-index target replacements and return rewritten file sources."""

    return SourceRewriteSimulationAuthority(
        source_index=source_index,
        sources_by_file_path=source_by_path,
        backend=backend or CodemodBackend.AST_SPAN,
    ).validate_rewrites(rewrites)
