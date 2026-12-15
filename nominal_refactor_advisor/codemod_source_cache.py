"""Persistent cache for codemod source-context graph objects."""

from __future__ import annotations

from collections.abc import (
    Sequence,
    Iterable,
    Mapping,
)
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.analysis_cache import (
    AnalysisCacheIdentity,
    AnalysisCacheStatus,
    AnalysisCacheStorage,
    Disabled,
    Hit,
    Miss,
)
from nominal_refactor_advisor.ast_tools import (
    SourceModule,
    ParsedModule,
    SourceModuleBatchParser,
)
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.source_index import (
    AstTargetNodeIndex,
    IndexedSourceAuthority,
    build_lazy_source_index_artifacts,
)


@dataclass(frozen=True)
class CodemodSourceContext(IndexedSourceAuthority):
    """Cached global semantic source context for focused codemod planning."""

    class_family_index: ClassFamilyIndex
    imported_modules_by_module: Mapping[str, frozenset[str]]

    @classmethod
    def from_modules(
        cls,
        modules: ParsedModuleSet,
        findings: Iterable[RefactorFinding] = (),
    ) -> CodemodSourceContext:
        module_tuple = modules.modules
        source_index_artifacts = build_lazy_source_index_artifacts(
            module_tuple,
            tuple(findings),
        )
        import_graph = SourceModuleImportGraph.of_modules(module_tuple)
        return cls(
            source_index=source_index_artifacts.source_index,
            sources_by_file_path={
                module.file_path: module.source for module in module_tuple
            },
            class_family_index=modules.fact(ClassFamilyIndex),
            imported_modules_by_module=import_graph.import_edges_by_module,
        )

    @property
    def module_import_graph(self) -> SourceModuleImportGraph:
        return SourceModuleImportGraph(
            source_index=self.source_index,
            imported_modules_by_module=self.imported_modules_by_module,
        )

    def snapshot_for_findings(
        self,
        findings: Iterable[RefactorFinding],
        *,
        preloaded_modules: Sequence[ParsedModule] = (),
        collected_family_cache_dir: Path | None = None,
    ) -> CodemodSourceSnapshot:
        preloaded_by_path = {
            module.file_path: module
            for module in preloaded_modules
            if module.file_path in self.sources_by_file_path
        }
        effective_cache_dir = collected_family_cache_dir
        finding_paths = self.source_paths_for_findings(findings)
        missing_paths = tuple(
            file_path
            for file_path in finding_paths
            if file_path not in preloaded_by_path
        )
        if missing_paths:
            parsed_missing = {
                module.file_path: module
                for module in self._parsed_modules_for_paths(
                    missing_paths,
                    collected_family_cache_dir=effective_cache_dir,
                )
            }
        else:
            parsed_missing = {}
        module_tuple = tuple(
            preloaded_by_path[file_path]
            if file_path in preloaded_by_path
            else parsed_missing[file_path]
            for file_path in finding_paths
        )
        node_cache = {
            file_path: module.module
            for file_path, module in preloaded_by_path.items()
        }
        for module in module_tuple:
            node_cache.setdefault(module.file_path, module.module)
        snapshot = CodemodSourceSnapshot(
            source_index=self.source_index,
            sources_by_file_path=dict(self.sources_by_file_path),
            class_family_index=self.class_family_index,
            module_node_cache=node_cache,
            ast_target_node_cache=(
                AstTargetNodeIndex.from_modules(
                    self.source_index,
                    module_tuple,
                ).nodes_by_target_id
            ),
            module_import_graph_cache=self.module_import_graph,
            collected_family_cache_dir=effective_cache_dir,
            ast_target_node_cache_is_partial=(
                len(module_tuple) < len(self.sources_by_file_path)
            ),
        )
        if preloaded_by_path:
            snapshot._parsed_modules_by_file_path.update(preloaded_by_path)
        for module in module_tuple:
            snapshot._parsed_modules_by_file_path.setdefault(module.file_path, module)
        return snapshot

    def parsed_modules_for_findings(
        self,
        findings: tuple[RefactorFinding, ...],
        *,
        collected_family_cache_dir: Path | None = None,
    ) -> tuple[ParsedModule, ...]:
        return self._parsed_modules_for_paths(
            self.source_paths_for_findings(findings),
            collected_family_cache_dir=collected_family_cache_dir,
        )

    def _parsed_modules_for_paths(
        self,
        file_paths: Sequence[str],
        *,
        collected_family_cache_dir: Path | None = None,
    ) -> tuple[ParsedModule, ...]:
        return SourceModuleBatchParser(
            source_modules=tuple(
                SourceModule.from_path_identity(
                    self.source_index.module_path_authority.identity_for_path(
                        Path(file_path)
                    ),
                    self.sources_by_file_path[file_path],
                    family_cache_dir=collected_family_cache_dir,
                )
                for file_path in file_paths
            ),
        ).parsed_modules()

    def source_paths_for_findings(
        self,
        findings: Iterable[RefactorFinding],
    ) -> tuple[str, ...]:
        source_paths: set[str] = set()
        finding_ids: list[str] = []
        for finding in findings:
            finding_ids.append(finding.stable_id)
            source_paths.update(
                evidence.file_path
                for evidence in finding.evidence
                if evidence.file_path in self.sources_by_file_path
            )
        source_paths.update(
            self.source_index.target_by_id[target_id].file_path
            for target_id in self.source_index.target_ids_for_finding_ids(finding_ids)
            if target_id in self.source_index.target_by_id
        )
        return tuple(sorted(source_paths))


    def covers_identity(
        self,
        identity: AnalysisCacheIdentity,
    ) -> bool:
        """Whether this source context retains sources when ``identity`` names source files."""
        return not identity.source_files or bool(self.sources_by_file_path)


@dataclass(frozen=True)
class CodemodSourceContextCacheSchema:
    """Nominal schema identity for persisted codemod source context."""

    version: int = 2


codemod_source_context_cache_schema = CodemodSourceContextCacheSchema()


@dataclass(frozen=True)
class CodemodSourceContextCacheEntry:
    """One complete persisted source-context cache entry."""

    identity: AnalysisCacheIdentity
    schema: CodemodSourceContextCacheSchema
    context: CodemodSourceContext

    @classmethod
    def current(
        cls,
        identity: AnalysisCacheIdentity,
        context: CodemodSourceContext,
    ) -> CodemodSourceContextCacheEntry:
        return cls(identity, codemod_source_context_cache_schema, context)

    def context_for(
        self,
        identity: AnalysisCacheIdentity,
    ) -> CodemodSourceContext | None:
        if (
            self.identity == identity
            and self.schema == codemod_source_context_cache_schema
            and self.context.covers_identity(identity)
        ):
            return self.context
        return None


@dataclass(frozen=True)
class CodemodSourceContextCacheLookup:
    """Result of consulting the codemod source-context cache."""

    status: type[AnalysisCacheStatus]
    context: CodemodSourceContext | None = None


@dataclass(frozen=True)
class CodemodSourceContextCache:
    """Filesystem-backed cache for global codemod source context."""

    storage_root: Path | None

    def load(
        self,
        identity: AnalysisCacheIdentity | None,
    ) -> CodemodSourceContextCacheLookup:
        if identity is None:
            return CodemodSourceContextCacheLookup(Disabled)
        storage = self.storage()
        if storage is None:
            return CodemodSourceContextCacheLookup(Disabled)
        entry = storage.load_typed_payload(
            self.context_path(storage, identity),
            CodemodSourceContextCacheEntry,
        )
        if entry is None:
            return CodemodSourceContextCacheLookup(Miss)
        context = entry.context_for(identity)
        if context is None:
            return CodemodSourceContextCacheLookup(Miss)
        return CodemodSourceContextCacheLookup(Hit, context)

    def store(
        self,
        identity: AnalysisCacheIdentity | None,
        context: CodemodSourceContext,
    ) -> None:
        if identity is None:
            return
        if not context.covers_identity(identity):
            raise ValueError(
                "Refusing to cache an empty codemod source context for a non-empty scan identity"
            )
        storage = self.storage()
        if storage is None:
            return
        try:
            storage.store_typed_payload_atomic(
                self.context_path(storage, identity),
                CodemodSourceContextCacheEntry.current(identity, context),
            )
        except OSError:
            return

    def storage(self) -> AnalysisCacheStorage | None:
        if self.storage_root is None:
            return None
        return AnalysisCacheStorage(self.storage_root)

    @staticmethod
    def context_path(
        storage: AnalysisCacheStorage,
        identity: AnalysisCacheIdentity,
    ) -> Path:
        return storage.cache_file_path(f"{identity.cache_token}.codemod-source.pickle")
