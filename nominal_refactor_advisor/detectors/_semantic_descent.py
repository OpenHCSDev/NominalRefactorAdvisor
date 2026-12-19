"""Detectors backed by the semantic-descent graph."""

from __future__ import annotations

from collections import defaultdict
import keyword
from pathlib import Path
from typing import Callable, ClassVar, Iterator

from nominal_refactor_advisor.refactors.finding_recipes import (
    SemanticMirrorFindingRecipeEvaluator,
)
from nominal_refactor_advisor.refactors.registration_collection_mirror import (
    FamilyCollectionMirrorRecipeBuilder,
)
from nominal_refactor_advisor.refactors.mapping_read_decode import MappingReadDecodeRecipeBuilder
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactFindingStream,
    CompactProjectionGroups,
    ContextualGlobalCacheContract,
    DetectorConfig,
    SemanticMirrorIssueDetector,
    IssueDetector,
    high_confidence_spec,
    high_confidence_certified_spec,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.models import (
    RefactorFinding,
    MappingMetrics,
    SemanticMirrorMetricRelation,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.semantic_descent import (
    CompactSemanticAuthorityModuleProjectionFamily,
    CompactSemanticDescentRepository,
    CompactSemanticModuleProjectionFamily,
    MirrorEdge,
    PresentationProjection,
    PresentationProjectionKind,
    SemanticAuthorityKind,
    ResolvedDescentCertificate,
    SemanticDescentGraph,
    SemanticDescentGraphCacheIdentity,
    SemanticFact,
    normalized_name_variants,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.mapping_read_decode import ExtractUnmodeledRecordOperation
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.mapping_read_decode import MappingReadSiteSpec
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.mapping_read_decode import _pick_declaring_file
from nominal_refactor_advisor.refactors.mapping_read_decode import _pick_record_name
from nominal_refactor_advisor.refactors.mapping_read_decode import _prove_mapping_read_site
from nominal_refactor_advisor.refactors.mapping_read_decode import _unify_multi_site_schema
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept


class AliasOverlapClassKeySourceResolver:
    """Use fact aliases when no structured projection key owns the key source."""

    def key_source_for(
        self,
        fact: SemanticFact,
        projection: PresentationProjection,
        matched_token_set: frozenset[str],
    ) -> str | None:
        if projection.has_structured_key_source:
            return None
        non_class_aliases = tuple(alias for alias in fact.aliases if alias != fact.name)
        for alias in non_class_aliases:
            if matched_token_set & frozenset(normalized_name_variants(alias)):
                return repr(alias)
        for alias in fact.aliases:
            if matched_token_set & frozenset(normalized_name_variants(alias)):
                return repr(alias)
        return None

    def key_pairs_for(
        self,
        facts: tuple[SemanticFact, ...],
        projection: PresentationProjection,
        matched_tokens: tuple[str, ...],
    ) -> tuple[str, ...]:
        matched_token_set = frozenset(matched_tokens)
        return tuple(
            f"{fact.name}={key_source}"
            for fact in facts
            if (
                key_source := self.key_source_for(
                    fact,
                    projection,
                    matched_token_set,
                )
            )
            is not None
        )


class SemanticMirrorClassKeySourceResolver(AliasOverlapClassKeySourceResolver):
    """Prefer a unique structured mapping key, then use alias overlap."""

    def key_source_for(
        self,
        fact: SemanticFact,
        projection: PresentationProjection,
        matched_token_set: frozenset[str],
    ) -> str | None:
        fact_aliases = frozenset(fact.normalized_aliases)
        matches = tuple(
            pair.key_source
            for pair in projection.key_value_pairs
            if fact_aliases & frozenset(pair.value_tokens)
        )
        if len(matches) == 1:
            return matches[0]
        return super().key_source_for(fact, projection, matched_token_set)


@ScanCache.cached_for_families(
    CompactSemanticModuleProjectionFamily,
    CompactSemanticAuthorityModuleProjectionFamily,
)
def _focused_semantic_descent_bundle(
    modules: ParsedModuleSet,
    target_paths: frozenset[str],
) -> tuple[CompactProjectionGroups, CompactSemanticDescentRepository]:
    target_mods = tuple(m for m in modules if m.file_path in target_paths)
    non_target_mods = tuple(
        m
        for m in modules
        if m.file_path not in target_paths
        and not m.has_family_batch(CompactSemanticModuleProjectionFamily)
    )
    if target_mods:
        CollectedFamilyCacheContext.preload_family_batches(
            target_mods, CompactSemanticModuleProjectionFamily
        )
    if non_target_mods:
        CollectedFamilyCacheContext.preload_family_batches(
            non_target_mods, CompactSemanticAuthorityModuleProjectionFamily
        )
    semantic_projections = tuple(
        item
        for module in modules
        for item in (
            collect_family_items(module, CompactSemanticModuleProjectionFamily)
            if module.file_path in target_paths
            or module.has_family_batch(CompactSemanticModuleProjectionFamily)
            else collect_family_items(
                module, CompactSemanticAuthorityModuleProjectionFamily
            )
        )
    )
    class_headers = CompactModuleClassHeader.from_modules(modules.modules)
    class_index = CompactClassFamilyIndex.from_modules(modules.modules)
    projections_by_family: CompactProjectionGroups = {
        CompactSemanticModuleProjectionFamily: semantic_projections,
    }
    repository = CompactSemanticDescentRepository.from_projections(
        semantic_projections,
        class_headers,  # type: ignore[arg-type]
        class_index=class_index,
    )
    return projections_by_family, repository


class SemanticProjectionDetector(
    CompactClassIndexMultiProjectionDetector,
    ContextualGlobalCacheContract,
    IssueDetector,
):
    """Shared compact syntax/schema join for semantic projection consumers."""

    module_projection_families = (
        CompactSemanticModuleProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(
        CompactSemanticDescentRepository.from_projection_groups_with_index
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return []
        target_semantic = tuple(
            item
            for module in target_modules
            for item in collect_family_items(
                module, CompactSemanticModuleProjectionFamily
            )
        )
        if not any(item.projections for item in target_semantic):
            return []
        target_paths = frozenset(module.file_path for module in target_modules)
        projections_by_family, repository = _focused_semantic_descent_bundle(
            modules, target_paths
        )
        return self._findings_from_compact_projection_groups_context(
            projections_by_family,
            repository,
            config,
        )

    @staticmethod
    def _semantic_repository(
        projections_by_family: CompactProjectionGroups,
        context: object | None,
    ) -> CompactSemanticDescentRepository:
        if isinstance(context, CompactSemanticDescentRepository):
            return context
        return CompactSemanticDescentRepository.from_projection_groups(
            projections_by_family,
            class_index=CompactClassFamilyIndex.require(context),
        )

    @classmethod
    def context_signature(
        cls,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> str:
        del cls, config
        return SemanticDescentGraphCacheIdentity.from_modules(modules).cache_token


class SemanticMirrorWithoutDescentDetector(
    SemanticProjectionDetector,
    SemanticMirrorIssueDetector,
    SemanticMirrorFindingRecipeEvaluator,
):
    """Report presentation projections that mirror a nominal semantic authority."""

    compact_finding_chunk_size = 64
    class_key_source_resolver: ClassVar[SemanticMirrorClassKeySourceResolver] = (
        SemanticMirrorClassKeySourceResolver()
    )
    finding_spec = high_confidence_certified_spec(
        PatternId.NOMINAL_BOUNDARY,
        "Semantic mirror should descend to its nominal authority",
        "A raw syntax surface enumerates facts that already have a nominal owner. "
        "The surface is a presentation-level mirror unless it is derived from the "
        "authority's registry, class family, enum, or schema declaration.",
        "one descent path from the nominal authority to every presentation view",
        "presentation-level syntax mirrors a semantic authority without derivation",
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
            CapabilityTag.ENUMERATION,
            CapabilityTag.AUTHORITATIVE_MAPPING,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.MANUAL_SYNCHRONIZATION,
            ObservationTag.PROJECTION_DICT,
        ),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return list(
            self._stream_findings_from_compact_projection_groups_context(
                projections_by_family,
                context,
                config,
            )
        )

    def _stream_findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> CompactFindingStream:
        del config
        return self._finding_stream_from_repository(
            self._semantic_repository(projections_by_family, context)
        )

    def _finding_stream_from_repository(
        self,
        repository: CompactSemanticDescentRepository,
    ) -> CompactFindingStream:
        compact_resolution = repository.resolve()
        graph_space = compact_resolution.graph_space
        edge_queue: list[MirrorEdge | None] = [
            edge
            for relation in compact_resolution.relation_resolution.relations
            for edge in relation.missing_descent_relations()
        ]
        del compact_resolution

        def finding_chunks() -> Iterator[tuple[RefactorFinding, ...]]:
            chunk: list[RefactorFinding] = []
            for index in range(len(edge_queue)):
                edge = edge_queue[index]
                if edge is None:
                    raise TypeError("semantic mirror edge queue contains a non-edge")
                chunk.append(
                    self._finding_for_resolved_certificate(
                        ResolvedDescentCertificate.from_graph(
                            graph_space,
                            edge.certificate(graph_space),
                        )
                    )
                )
                edge_queue[index] = None
                if len(chunk) == self.compact_finding_chunk_size:
                    yield tuple(chunk)
                    chunk = []
            if chunk:
                yield tuple(chunk)

        return CompactFindingStream(len(edge_queue), finding_chunks())

    def _collect_findings_from_graph(
        self,
        graph: SemanticDescentGraph,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del modules, config
        return [
            self._finding_for_resolved_certificate(
                ResolvedDescentCertificate.from_graph(graph, certificate)
            )
            for certificate in graph.missing_descent_certificates
        ]

    def _collect_focused_findings_from_graph(
        self,
        graph: SemanticDescentGraph,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        *,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del modules, config
        findings: list[RefactorFinding] = []
        for certificate in graph.missing_descent_certificates:
            resolved = ResolvedDescentCertificate.from_graph(
                graph,
                certificate,
            )
            if not any(
                includes_path(Path(evidence.file_path))
                for evidence in resolved.evidence
            ):
                continue
            findings.append(self._finding_for_resolved_certificate(resolved))
        return findings

    def _finding_for_resolved_certificate(
        self,
        resolved: ResolvedDescentCertificate,
    ) -> RefactorFinding:
        certificate = resolved.certificate
        edge = certificate.edge
        authority = resolved.authority
        projection = resolved.projection
        matched_names = resolved.matched_names
        summary = (
            f"`{projection.label}` mirrors {len(resolved.matched_facts)} member(s) of "
            f"`{authority.name}` without a descent path"
        )
        return self.build_finding(
            summary,
            resolved.evidence,
            projection_evidence=projection.location,
            authority_evidence=authority.location,
            title=f"`{projection.label}` mirrors `{authority.name}`",
            why=(
                f"The {projection.kind.value.replace('_', ' ')} at "
                f"{projection.location.file_path}:{projection.location.line} repeats "
                f"{', '.join(matched_names[:6])} from the `{authority.name}` "
                "semantic authority. A later class, enum member, or schema field can "
                "diverge from this hand-maintained view."
            ),
            capability_gap=authority.kind.reporting_capability_gap,
            relation_context=(
                f"{projection.kind.value} has semantic overlap "
                f"{edge.match.tokens} with {authority.kind.value} "
                f"`{authority.name}`; {certificate.missing_derivation_path}"
            ),
            metrics=authority.kind.semantic_mirror_metrics(
                SemanticMirrorMetricRelation(
                    fact_names=matched_names,
                    projection_name=projection.label,
                    authority_name=authority.name,
                    identity_field_names=edge.match.tokens,
                    class_key_pairs=self.class_key_source_resolver.key_pairs_for(
                        resolved.matched_facts,
                        projection,
                        edge.match.tokens,
                    ),
                )
            ),
        )


class UnmodeledRecordShapeDetector(
    SemanticProjectionDetector,
    FindingRecipeSynthesizer,
    NominalBoundaryConcept,
):
    """Aggregate raw key sets which have no declared schema owner."""

    finding_spec = high_confidence_spec(
        PatternId.NOMINAL_BOUNDARY,
        "Raw record shape has no declared schema owner",
        "Three or more literal keys are read from one subject, with no matching "
        "schema in the complete source context. Domain meaning remains OPEN.",
        "a declared record owner for the observed key set",
        "unmodeled raw read shape; investigate domain intent before introducing a type",
        (CapabilityTag.NOMINAL_IDENTITY,),
        (ObservationTag.PROJECTION_DICT,),
    )

    @staticmethod
    def _is_boundary_decoded_by_owner_construction(
        projection: PresentationProjection,
        module_name: str,
        keys: tuple[str, ...],
        resolver: CompactClassReferenceResolver,
        class_index: CompactClassFamilyIndex,
    ) -> bool:
        """Return whether the enclosing function directly constructs a declared nominal
        record covering the read mapping keys (single-step boundary decoder)."""

        if not projection.owner_constructions:
            return False
        key_set = set(keys)
        for construction in projection.owner_constructions:
            if not construction.call_target_parts or not construction.field_tokens:
                continue
            symbol = resolver.symbol_for(
                module_name=module_name,
                reference_parts=construction.call_target_parts,
                allow_unique_unqualified=False,
            )
            if symbol is None or class_index.class_for(symbol) is None:
                continue
            target_fields = set(construction.field_tokens)
            inherited = class_index.standard_dataclass_field_names(symbol)
            if inherited:
                target_fields.update(inherited)
            for name in tuple(target_fields):
                if name.endswith("_") and keyword.iskeyword(name[:-1]):
                    target_fields.add(name[:-1])
            overlap = len(key_set & target_fields)
            if overlap >= 2 and (overlap / len(key_set)) >= 0.6:
                return True
        return False

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        repository = self._semantic_repository(projections_by_family, context)
        fields_by_owner: dict[str, set[str]] = defaultdict(set)
        for fact in repository.authority_catalog.facts:
            owner_fields = fields_by_owner[fact.authority_id]
            owner_fields.add(fact.name)
            if fact.name.endswith("_") and keyword.iskeyword(fact.name[:-1]):
                owner_fields.add(fact.name[:-1])
        schemas_list: list[set[str]] = [
            fields_by_owner[authority.authority_id]
            for authority in repository.authority_catalog.authorities
            if authority.kind is SemanticAuthorityKind.DATACLASS_SCHEMA
        ]
        class_index = repository.class_index
        unscanned_base_dataclass_schemas: dict[
            str, list[tuple[int, int, set[str]]]
        ] = defaultdict(list)
        for symbol, indexed_cls in class_index.classes_by_symbol.items():
            inherited_names = class_index.standard_dataclass_field_names(symbol)
            if not inherited_names or len(inherited_names) < 2:
                continue
            inherited_schema: set[str] = set()
            for name in inherited_names:
                inherited_schema.add(name)
                if name.endswith("_") and keyword.iskeyword(name[:-1]):
                    inherited_schema.add(name[:-1])
            schemas_list.append(inherited_schema)
            if len(indexed_cls.resolved_base_symbols) < len(indexed_cls.base_references):
                unscanned_base_dataclass_schemas[indexed_cls.file_path].append(
                    (indexed_cls.line, indexed_cls.end_line, inherited_schema)
                )
        schemas = tuple(schemas_list)
        schemas_by_field: dict[str, list[set[str]]] = defaultdict(list)
        for schema_fields in schemas:
            for field_name in schema_fields:
                schemas_by_field[field_name].append(schema_fields)
        groups = defaultdict(list)
        key_modeled_cache: dict[tuple[str, ...], bool] = {}
        resolver = repository.class_reference_resolver
        for module in repository.semantic_projections:
            for projection in module.projections:
                if not projection.kind.is_mapping_read:
                    continue
                if projection.class_symbols:
                    continue
                keys = projection.normalized_tokens
                if len(keys) < 3 or not all(key.isidentifier() for key in keys):
                    continue
                modeled = key_modeled_cache.get(keys)
                if modeled is None:
                    rarest = min(keys, key=lambda k: len(schemas_by_field.get(k, ())))
                    candidates = schemas_by_field.get(rarest)
                    if not candidates:
                        modeled = False
                    else:
                        key_set = set(keys)
                        modeled = any(key_set <= fields for fields in candidates)
                    key_modeled_cache[keys] = modeled
                if not modeled and unscanned_base_dataclass_schemas:
                    loc = projection.location
                    key_set = set(keys)
                    for start_line, end_line, partial_fields in (
                        unscanned_base_dataclass_schemas.get(loc.file_path, ())
                    ):
                        if start_line <= loc.line <= end_line and partial_fields <= key_set:
                            modeled = True
                            break
                if not modeled and self._is_boundary_decoded_by_owner_construction(
                    projection,
                    module.module_name,
                    keys,
                    resolver,
                    class_index,
                ):
                    modeled = True
                if not modeled:
                    groups[keys].append(projection.location)
        return [
            self.build_finding(
                f"Unmodeled key set {', '.join(keys)} read at {len(sites)} function/subject sites; "
                "no matching declared record schema in this scan context.",
                tuple(sites),
                metrics=MappingMetrics.from_field_names(
                    mapping_site_count=len(sites),
                    field_names=keys,
                ),
            )
            for keys, sites in sorted(groups.items())
        ]

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            sorted(
                {
                    (evidence.file_path, f"{evidence.symbol}@{evidence.line}")
                    for evidence in finding.evidence
                }
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "extracting an unmodeled record needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        specs: list[MappingReadSiteSpec] = []
        for loc in finding.evidence:
            try:
                resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError:
                return self.rejected_evaluation(
                    f"source path `{loc.file_path}` could not be resolved",
                    (NeededInput.PROOF,),
                )
            if len(resolved) != 1:
                return self.rejected_evaluation(
                    f"source path `{loc.file_path}` did not resolve uniquely",
                    (NeededInput.PROOF,),
                )
            spec = MappingReadSiteSpec.from_source_location(loc, next(iter(resolved)))
            if spec is None:
                return self.rejected_evaluation(
                    f"evidence symbol `{loc.symbol}` is not a function:subject mapping read",
                    (NeededInput.PROOF,),
                )
            specs.append(spec)

        unique_specs = tuple(dict.fromkeys(specs))
        try:
            site_proofs = tuple(
                _prove_mapping_read_site(snapshot, spec, allow_conditional_required=True)
                for spec in unique_specs
            )
            _unify_multi_site_schema(site_proofs)
            if sum(len(proof.scopes) for proof in site_proofs) == 1:
                raise NeedsInput(
                    "the record would be built at one site only, with every field typed "
                    "`object`: it would restate that site's keys one-for-one "
                    f"({PatternId.ERASED_DECODE_RECORD.display_name}); decode the mapping "
                    "through the family that owns its shape, or declare the shape's types",
                    NeededInput.SOURCE_CHANGE,
                )
            declaring_file = _pick_declaring_file(snapshot, unique_specs)
            record_name = _pick_record_name(snapshot, declaring_file, site_proofs)
            operation = ExtractUnmodeledRecordOperation(
                target=SourceRewriteTarget(file_path=declaring_file),
                record_name=record_name,
                sites=unique_specs,
            )
            keys_label = ", ".join(ks.key for ks in site_proofs[0].key_specs)
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Declare frozen dataclass `{record_name}` for unmodeled keys "
                    f"({keys_label}) and decode raw mapping reads at the boundary."
                ),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
