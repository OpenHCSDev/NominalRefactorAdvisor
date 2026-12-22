from __future__ import annotations
from collections import defaultdict
import keyword
from pathlib import Path
from typing import Callable, Iterator
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModuleSet, ScanCache, collect_family_items
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactModuleClassHeader, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactFindingStream, CompactProjectionGroups, ContextualGlobalCacheContract, DetectorConfig, IssueDetector, SemanticMirrorIssueDetector, high_confidence_certified_spec, high_confidence_spec
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.models import MappingMetrics, RefactorFinding, SemanticMirrorMetricRelation
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, SemanticMirrorFindingRecipeEvaluator
from nominal_refactor_advisor.refactors.mapping_read_decode import ExtractUnmodeledRecordOperation, MappingReadSiteSpec, _pick_declaring_file, _pick_record_name, _prove_mapping_read_site, _unify_multi_site_schema
from nominal_refactor_advisor.semantic_descent import CompactSemanticAuthorityModuleProjectionFamily, CompactSemanticDescentRepository, CompactSemanticModuleProjectionFamily, MirrorEdge, PresentationProjection, ResolvedDescentCertificate, SemanticAuthorityKind, SemanticDescentGraph, SemanticDescentGraphCacheIdentity, SemanticFact, normalized_name_variants
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

def _mirror_key_pairs(facts: tuple[SemanticFact, ...], projection: PresentationProjection, matched_tokens: tuple[str, ...]) -> tuple[str, ...]:
    token_set = frozenset(matched_tokens)
    pairs: list[str] = []
    for fact in facts:
        fact_aliases = frozenset(fact.normalized_aliases)
        matches = tuple((p.key_source for p in projection.key_value_pairs if fact_aliases & frozenset(p.value_tokens)))
        if len(matches) == 1: ks: str | None = matches[0]
        elif projection.has_structured_key_source: ks = None
        else:
            ks = next((repr(a) for a in fact.aliases if a != fact.name and token_set & frozenset(normalized_name_variants(a))), None) or next((repr(a) for a in fact.aliases if token_set & frozenset(normalized_name_variants(a))), None)
        if ks is not None: pairs.append(f'{fact.name}={ks}')
    return tuple(pairs)

@ScanCache.cached_for_families(CompactSemanticModuleProjectionFamily, CompactSemanticAuthorityModuleProjectionFamily)
def _focused_semantic_descent_bundle(modules: ParsedModuleSet, target_paths: frozenset[str]) -> tuple[CompactProjectionGroups, CompactSemanticDescentRepository]:
    target_mods = tuple((m for m in modules if m.file_path in target_paths))
    non_target_mods = tuple((m for m in modules if m.file_path not in target_paths and not m.has_family_batch(CompactSemanticModuleProjectionFamily)))
    if target_mods: CollectedFamilyCacheContext.preload_family_batches(target_mods, CompactSemanticModuleProjectionFamily)
    if non_target_mods: CollectedFamilyCacheContext.preload_family_batches(non_target_mods, CompactSemanticAuthorityModuleProjectionFamily)
    sem_projs = tuple((item for m in modules for item in collect_family_items(m, CompactSemanticModuleProjectionFamily if m.file_path in target_paths or m.has_family_batch(CompactSemanticModuleProjectionFamily) else CompactSemanticAuthorityModuleProjectionFamily)))
    projs_by_family: CompactProjectionGroups = {CompactSemanticModuleProjectionFamily: sem_projs}
    repo = CompactSemanticDescentRepository.from_projections(sem_projs, CompactModuleClassHeader.from_modules(modules.modules), class_index=CompactClassFamilyIndex.from_modules(modules.modules))  # type: ignore[arg-type]
    return (projs_by_family, repo)

class SemanticProjectionDetector(CompactClassIndexMultiProjectionDetector, ContextualGlobalCacheContract, IssueDetector):
    module_projection_families = (CompactSemanticModuleProjectionFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(CompactSemanticDescentRepository.from_projection_groups_with_index)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))) or not any((i.projections for m in tmods for i in collect_family_items(m, CompactSemanticModuleProjectionFamily))): return []
        projs, repo = _focused_semantic_descent_bundle(modules, frozenset((m.file_path for m in tmods)))
        return self._findings_from_compact_projection_groups_context(projs, repo, config)
    @staticmethod
    def _semantic_repository(projections_by_family: CompactProjectionGroups, context: object | None) -> CompactSemanticDescentRepository:
        return context if isinstance(context, CompactSemanticDescentRepository) else CompactSemanticDescentRepository.from_projection_groups(projections_by_family, class_index=CompactClassFamilyIndex.require(context))
    @classmethod
    def context_signature(cls, modules: ParsedModuleSet, config: DetectorConfig) -> str: return SemanticDescentGraphCacheIdentity.from_modules(modules).cache_token

class SemanticMirrorWithoutDescentDetector(SemanticProjectionDetector, SemanticMirrorIssueDetector, SemanticMirrorFindingRecipeEvaluator):
    compact_finding_chunk_size = 64
    finding_spec = high_confidence_certified_spec(PatternId.NOMINAL_BOUNDARY, 'Semantic mirror should descend to its nominal authority', "A raw syntax surface enumerates facts that already have a nominal owner. The surface is a presentation-level mirror unless it is derived from the authority's registry, class family, enum, or schema declaration.", 'one descent path from the nominal authority to every presentation view', 'presentation-level syntax mirrors a semantic authority without derivation', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE, CapabilityTag.ENUMERATION, CapabilityTag.AUTHORITATIVE_MAPPING), (ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_SYNCHRONIZATION, ObservationTag.PROJECTION_DICT))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]: return list(self._finding_stream_from_repository(self._semantic_repository(projections_by_family, context)))
    def _finding_stream_from_repository(self, repository: CompactSemanticDescentRepository) -> CompactFindingStream:
        res = repository.resolve()
        gs = res.graph_space
        queue: list[MirrorEdge | None] = [e for r in res.relation_resolution.relations for e in r.missing_descent_relations()]
        del res
        def _chunks() -> Iterator[tuple[RefactorFinding, ...]]:
            chunk: list[RefactorFinding] = []
            for i in range(len(queue)):
                if (edge := queue[i]) is None: raise TypeError('semantic mirror edge queue contains a non-edge')
                chunk.append(self._finding_for_resolved_certificate(ResolvedDescentCertificate.from_graph(gs, edge.certificate(gs))))
                queue[i] = None
                if len(chunk) == self.compact_finding_chunk_size:
                    yield tuple(chunk)
                    chunk = []
            if chunk: yield tuple(chunk)
        return CompactFindingStream(len(queue), _chunks())
    def _collect_findings_from_graph(self, graph: SemanticDescentGraph, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]: return [self._finding_for_resolved_certificate(ResolvedDescentCertificate.from_graph(graph, c)) for c in graph.missing_descent_certificates]
    def _collect_focused_findings_from_graph(self, graph: SemanticDescentGraph, modules: ParsedModuleSet, config: DetectorConfig, *, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        resolved = [ResolvedDescentCertificate.from_graph(graph, c) for c in graph.missing_descent_certificates]
        return [self._finding_for_resolved_certificate(r) for r in resolved if any((includes_path(Path(e.file_path)) for e in r.evidence))]
    def _finding_for_resolved_certificate(self, resolved: ResolvedDescentCertificate) -> RefactorFinding:
        cert, auth, proj, names = (resolved.certificate, resolved.authority, resolved.projection, resolved.matched_names)
        edge = cert.edge
        return self.build_finding(f'`{proj.label}` mirrors {len(resolved.matched_facts)} member(s) of `{auth.name}` without a descent path', resolved.evidence, projection_evidence=proj.location, authority_evidence=auth.location, title=f'`{proj.label}` mirrors `{auth.name}`', why=f"The {proj.kind.value.replace('_', ' ')} at {proj.location.file_path}:{proj.location.line} repeats {', '.join(names[:6])} from the `{auth.name}` semantic authority. A later class, enum member, or schema field can diverge from this hand-maintained view.", capability_gap=auth.kind.reporting_capability_gap, relation_context=f'{proj.kind.value} has semantic overlap {edge.match.tokens} with {auth.kind.value} `{auth.name}`; {cert.missing_derivation_path}', metrics=auth.kind.semantic_mirror_metrics(SemanticMirrorMetricRelation(fact_names=names, projection_name=proj.label, authority_name=auth.name, identity_field_names=edge.match.tokens, class_key_pairs=_mirror_key_pairs(resolved.matched_facts, proj, edge.match.tokens))))

class UnmodeledRecordShapeDetector(SemanticProjectionDetector, FindingRecipeSynthesizer, NominalBoundaryConcept):
    finding_spec = high_confidence_spec(PatternId.NOMINAL_BOUNDARY, 'Raw record shape has no declared schema owner', 'Three or more literal keys are read from one subject, with no matching schema in the complete source context. Domain meaning remains OPEN.', 'a declared record owner for the observed key set', 'unmodeled raw read shape; investigate domain intent before introducing a type', (CapabilityTag.NOMINAL_IDENTITY,), (ObservationTag.PROJECTION_DICT,))
    @staticmethod
    def _is_boundary_decoded(proj: PresentationProjection, mod_name: str, keys: tuple[str, ...], resolver: CompactClassReferenceResolver, ci: CompactClassFamilyIndex) -> bool:
        if not proj.owner_constructions: return False
        key_set = set(keys)
        for cons in proj.owner_constructions:
            if not cons.call_target_parts or not cons.field_tokens or (sym := resolver.symbol_for(module_name=mod_name, reference_parts=cons.call_target_parts, allow_unique_unqualified=False)) is None or ci.class_for(sym) is None: continue
            tfields = set(cons.field_tokens) | set(ci.standard_dataclass_field_names(sym) or ())
            tfields.update((n[:-1] for n in tuple(tfields) if n.endswith('_') and keyword.iskeyword(n[:-1])))
            if (ov := len(key_set & tfields)) >= 2 and ov / len(key_set) >= 0.6: return True
        return False
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        repo = self._semantic_repository(projections_by_family, context)
        fields_by_owner: dict[str, set[str]] = defaultdict(set)
        for fact in repo.authority_catalog.facts:
            of = fields_by_owner[fact.authority_id]
            of.add(fact.name)
            if fact.name.endswith('_') and keyword.iskeyword(fact.name[:-1]): of.add(fact.name[:-1])
        schemas: list[set[str]] = [fields_by_owner[a.authority_id] for a in repo.authority_catalog.authorities if a.kind is SemanticAuthorityKind.DATACLASS_SCHEMA]
        ci = repo.class_index
        unscanned: dict[str, list[tuple[int, int, set[str]]]] = defaultdict(list)
        for sym, icls in ci.classes_by_symbol.items():
            if not (inh := ci.standard_dataclass_field_names(sym)) or len(inh) < 2: continue
            ischema = set(inh) | {n[:-1] for n in inh if n.endswith('_') and keyword.iskeyword(n[:-1])}
            schemas.append(ischema)
            if len(icls.resolved_base_symbols) < len(icls.base_references): unscanned[icls.file_path].append((icls.line, icls.end_line, ischema))
        schemas_by_field: dict[str, list[set[str]]] = defaultdict(list)
        for sf in schemas:
            for fn in sf: schemas_by_field[fn].append(sf)
        groups = defaultdict(list)
        cache: dict[tuple[str, ...], bool] = {}
        resolver = repo.class_reference_resolver
        for mod in repo.semantic_projections:
            for proj in mod.projections:
                if not proj.kind.is_mapping_read or proj.class_symbols or len((keys := proj.normalized_tokens)) < 3 or not all((k.isidentifier() for k in keys)): continue
                if (modeled := cache.get(keys)) is None:
                    cands = schemas_by_field.get(min(keys, key=lambda k: len(schemas_by_field.get(k, ()))))
                    modeled = cache[keys] = bool(cands and any((set(keys) <= fs for fs in cands)))
                if not modeled and unscanned:
                    ks = set(keys)
                    modeled = any((s <= proj.location.line <= e and pf <= ks for s, e, pf in unscanned.get(proj.location.file_path, ())))
                if not modeled and not self._is_boundary_decoded(proj, mod.module_name, keys, resolver, ci): groups[keys].append(proj.location)
        return [self.build_finding(f"Unmodeled key set {', '.join(keys)} read at {len(sites)} function/subject sites; no matching declared record schema in this scan context.", tuple(sites), metrics=MappingMetrics.from_field_names(mapping_site_count=len(sites), field_names=keys)) for keys, sites in sorted(groups.items())]
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return FindingRecipeActionKey.from_finding_file_subjects(finding, sorted({(e.file_path, f'{e.symbol}@{e.line}') for e in finding.evidence}))
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence: return self.rejected_evaluation('extracting an unmodeled record needs source context and evidence locations', (NeededInput.PROOF,))
        snapshot = context.execution_snapshot()
        specs: list[MappingReadSiteSpec] = []
        for loc in finding.evidence:
            try: resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError: return self.rejected_evaluation(f'source path `{loc.file_path}` could not be resolved', (NeededInput.PROOF,))
            if len(resolved) != 1: return self.rejected_evaluation(f'source path `{loc.file_path}` did not resolve uniquely', (NeededInput.PROOF,))
            if (spec := MappingReadSiteSpec.from_source_location(loc, next(iter(resolved)))) is None: return self.rejected_evaluation(f'evidence symbol `{loc.symbol}` is not a function:subject mapping read', (NeededInput.PROOF,))
            specs.append(spec)
        unique_specs = tuple(dict.fromkeys(specs))
        try:
            proofs = tuple((_prove_mapping_read_site(snapshot, s, allow_conditional_required=True) for s in unique_specs))
            _unify_multi_site_schema(proofs)
            NeedsInput.fail_if(sum((len(p.scopes) for p in proofs)) == 1, f"the record would be built at one site only, with every field typed `object`: it would restate that site's keys one-for-one ({PatternId.ERASED_DECODE_RECORD.display_name}); decode the mapping through the family that owns its shape, or declare the shape's types", NeededInput.SOURCE_CHANGE)
            decl_file = _pick_declaring_file(snapshot, unique_specs)
            rec_name = _pick_record_name(snapshot, decl_file, proofs)
            op = ExtractUnmodeledRecordOperation(target=SourceRewriteTarget(file_path=decl_file), record_name=rec_name, sites=unique_specs)
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=f"Declare frozen dataclass `{rec_name}` for unmodeled keys ({', '.join((ks.key for ks in proofs[0].key_specs))}) and decode raw mapping reads at the boundary.").with_proved_operation(op, snapshot)
        except ValueError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
