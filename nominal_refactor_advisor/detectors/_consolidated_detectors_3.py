from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, StatementValues, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, PythonSourcePathPolicy, ScanCache, SourceModule, collect_family_items, is_docstring_statement, walk_function_body_nodes
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, CompactModuleClassHeader, CompactModuleClassProjection, CompactModuleClassProjectionFamily, ModuleClassTypingProjection
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclaredBases
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, FindingRecipeEvaluator, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.composition_layering import CompositionLayeringModuleFacts, CompositionLayeringModuleFamily, CompositionRootLayering
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactModuleProjectionDetectorMixin, CompactMultiProjectionCandidateDetector, CompactProjectionCandidateDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, ImpureFocusedCompactProjectionMixin, IssueDetector, SemanticMirrorIssueDetector, finding_spec_template, high_confidence_spec
from nominal_refactor_advisor.detectors._restated_facts import JoinedRestatedFactDetector, RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.false_distinction_observations import EmptySubclassIndex, EmptySubclassSiteFamily, EnumMemberIndex, EnumUseSiteFamily, IdenticalArmsSiteFamily, UndistinguishedTypeArmsSiteFamily
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.models import EnvironmentBooleanDriftMetrics, EnvironmentReadKind, FixedKeyEnvironmentAuthorityWrapperMetrics, LocalEnvironmentBooleanParserMetrics, PackageDestinationMetrics, RefactorFinding
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept, NominalBoundaryConcept, RefactorConcept
from nominal_refactor_advisor.refactors.class_base import PartialSiblingCapabilityFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.class_overlap import MovedClosure, source_rewrite_target
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer, CollapseIdenticalArmsOperation, EnumFoldProof, FoldEnumMembersOperation, MergeTypeTestArmsOperation, RedirectEmptySubclassOperation, ScopeBranchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeActionKey, PrewarmTypeCheckerMixin, PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.forgotten_capability import ForgottenCapabilityCandidate, HoistForgottenCapabilityOperation, forgotten_capability_candidates
from nominal_refactor_advisor.refactors.hidden_import_cuts import HiddenImportCuts, HubCut
from nominal_refactor_advisor.refactors.package_move import ClusterLayers, DestinationTable
from nominal_refactor_advisor.refactors.repeated_leaf_mixin import identity_discriminated_predicate
from nominal_refactor_advisor.refactors.roster_to_capability_mixin import extract_dotted_class_rosters, minimal_sound_ancestor_cover, module_compares_roster_against_dotted_names, most_specific_common_ancestor
from nominal_refactor_advisor.refactors.severed_cooperative_super import RestoreCooperativeSuperOperation, SeveredCooperativeSuperSite, SeveredCooperativeSuperSpec, _is_abstract_method, _receiver_name
from nominal_refactor_advisor.refactors.type_erased_parameter import TightenTypeErasedParameterOperation, TightenTypeErasedParameterProof, _function_erased_parameters, _is_dunder_name, _leading_narrowing_asserts
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.semantic_match import single_item
from nominal_refactor_advisor.source_identity import ModuleNameSite
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.stage_proof import OperationCertifiedStages
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression
from pathlib import Path
from typing import ClassVar

LayeringViolationCandidate = declare_record('LayeringViolationCandidate', [('reads', 'tuple[LayerRead, ...]'), ('home', 'str | None')], _bases=(ModuleNameSite,), namespace={'home_layer_sentence': lambda self: f'; its home is the `{self.home}` layer.' if self.home is not None else '; no layer below every reader loads every one of them.'})
@ScanCache.cached
def _layering_projections(modules: ParsedModuleSet) -> tuple[CompositionLayeringModuleFacts, ...]:
    CollectedFamilyCacheContext.preload_family_batches(modules.modules, CompositionLayeringModuleFamily)
    return tuple((fact for module in modules for fact in module.family_batch(CompositionLayeringModuleFamily).items))
class LayeringViolationDetector(PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, CompactProjectionCandidateDetector[CompositionLayeringModuleFacts, LayeringViolationCandidate]):
    module_projection_family = CompositionLayeringModuleFamily
    candidate_type = LayeringViolationCandidate
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None] | None: return {} if not scope_context.roots or not DeclaredRoot.composition_roots_for(scope_context.roots[0]) else None
    finding_spec = finding_spec_template(PatternId.LAYERING_VIOLATION, 'A declaration sits above the composition-root layer that reads it', "The composition root builds this service from the services it hands it, and code a service it is built on loads reads this declaration: through a hidden import, or because the declaration shares the higher service's module.", 'the declaration in a module of the lowest layer that loads every module reading it', "a declared composition root's constructor arguments and each service's load closure", (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))
    def detect(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]: return [] if not modules or not DeclaredRoot.composition_roots_for(modules[0].path) else self._normalize_findings(self._findings_from_compact_projections(_layering_projections(modules), config), config)
    def _candidates_from_compact_projections(self, projections: Sequence[CompositionLayeringModuleFacts], config: DetectorConfig) -> tuple[LayeringViolationCandidate, ...]:
        if not (layering := CompositionRootLayering.from_module_facts(projections)).reads: return ()
        paths = {projection.module_name: projection.file_path for projection in projections}
        named = {(read.location, read.declaration[0]) for read in layering.reads if read.declaration[1] is not None}
        candidates: list[LayeringViolationCandidate] = []
        for (module, name), reads in sorted(layering.by_declaration.items(), key=lambda item: (item[0][0], item[0][1] or '')):
            if name is None and all(((read.location, module) in named for read in reads)) or (file_path := paths.get(module)) is None: continue
            home = layering.home((module, name))
            candidates.append(LayeringViolationCandidate(module, name or module, file_path, 1 if name is None or (line := layering.bindings.lineno((module, name))) is None else line, reads, None if home is None else home[1]))
        return tuple(candidates)
    def _finding_for_candidate(self, candidate: LayeringViolationCandidate) -> RefactorFinding:
        return self.build_finding(f"`{(candidate.module if candidate.name == candidate.module else f'{candidate.module}.{candidate.name}')}` is read from {', '.join(sorted({f'`{read.lower}` (below `{read.higher}`)' for read in candidate.reads}))} at " + ', '.join((f'{read.location} {read.symbol}'.rstrip() for read in candidate.reads)) + candidate.home_layer_sentence(), (SourceLocation(candidate.file_path, candidate.lineno, candidate.name), *(SourceLocation(read.file_path, read.lineno, read.symbol or read.reader) for read in candidate.reads)))
    missing_context_reason: ClassVar[str] = 'moving a misplaced declaration needs source context and its declaration'
    missing_context_inputs = (NeededInput.OPERATION,)
    min_evidence_count = 1
    missing_evidence_reason = 'moving a misplaced declaration needs source context and its declaration'
    missing_evidence_inputs = (NeededInput.OPERATION,)
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        evidence = finding.evidence[0]
        snapshot = context.execution_snapshot()
        layering = snapshot.module_set.fact(CompositionRootLayering)
        if evidence.symbol == (module := snapshot.parsed_module_for_source_path(evidence.file_path).module_name):
            return self.rejected_evaluation(f'code below its layer imports the module `{module}` itself; a move takes named declarations', (NeededInput.OPERATION,))
        if not (reads := layering.by_declaration.get((module, evidence.symbol))): return self.rejected_evaluation(f'`{module}.{evidence.symbol}` is read from no layer below it', (NeededInput.SOURCE_CHANGE,))
        if not layering.layer_of(module, (evidence.symbol,)):
            return self.rejected_evaluation(f"no service at or below {', '.join(sorted({f'`{read.lower}`' for read in reads}))} loads every module reading `{evidence.symbol}`", (NeededInput.SOURCE_CHANGE,))
        cuts = HiddenImportCuts.of(snapshot)
        closure = MovedClosure.of_roots(snapshot, evidence.file_path, (evidence.symbol,))
        users = (module, *cuts.importers(module, frozenset(closure.qualnames)))
        destination = cuts.destination(module, users, tuple(sorted({read.reader for read in reads})), closure)
        operation = HubCut(module, (), (), evidence.file_path, closure.qualnames, destination).operation()
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=f'Moving {len(closure.qualnames)} declaration(s) to `{destination}` puts `{evidence.symbol}` in the layer of the {len(reads)} read(s) of it.').with_proved_operation(operation, context)
        return self.executable_evaluation(recipe)
DottedClassRosterSite = declare_record('DottedClassRosterSite', [('roster_name', 'str'), ('entries', 'tuple[str, ...]'), ('compared_with_dotted_name', 'bool')], _bases=(RestatingSite,))
DottedClassRosterModule = declare_record('DottedClassRosterModule', [('sites', 'tuple[DottedClassRosterSite, ...]')], _bases=(RestatingSiteModule,))
class DottedClassRosterProjectionFamily(RestatingSiteFamily[DottedClassRosterModule]):
    item_type = DottedClassRosterModule
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[DottedClassRosterSite]:
        if not (rosters := extract_dotted_class_rosters(parsed_module)): return
        for roster in rosters:
            compared = module_compares_roster_against_dotted_names(parsed_module.module, roster.name)
            yield DottedClassRosterSite(file_path=roster.file_path, lineno=roster.line, symbol=roster.qualname, group=roster.qualname, detail=roster.entries, roster_name=roster.name, entries=roster.entries, compared_with_dotted_name=compared)
DottedClassRosterCandidate = declare_record('DottedClassRosterCandidate', [('file_path', 'str'), ('line', 'int'), ('name', 'str'), ('qualname', 'str'), ('total_entries', 'int'), ('resolved_symbols', 'tuple[str, ...]'), ('unresolved_entries', 'tuple[str, ...]'), ('common_family_symbol', 'str | None'), ('minimal_cover_symbols', 'tuple[str, ...]'), ('compared_with_dotted_name', 'bool')])
class DottedClassRosterDetector(CompactMultiProjectionCandidateDetector[DottedClassRosterCandidate]):
    supports_focused_report_scope = True
    module_projection_families = (DottedClassRosterProjectionFamily, CompactModuleClassProjectionFamily)
    compact_shared_group_context_builder = staticmethod(CompactClassFamilyIndex.from_projection_groups)
    finding_spec = finding_spec_template(PatternId.DOTTED_CLASS_ROSTER, 'Dotted class-name string roster restates capability membership (MEMB-2)', "A hand-typed collection of `'pkg.mod.ClassName'` strings compared against `f'{cls.__module__}.{cls.__name__}'` duplicates class membership outside the declarations and drifts whenever subclasses are added or renamed.", 'a capability mixin inherited by the minimal ancestor cover and queried via `issubclass` / `Family.members_with(Mixin)` (`roster_to_capability_mixin`)', 'literal collection of `>= 2` dotted class-path strings resolving to classes in the repository class index', (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.CLASS_LEVEL_REGISTRATION), (ObservationTag.CAPABILITY_MARKER, ObservationTag.CLASS_FAMILY))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((module for module in modules if includes_path(module.path)))): return []
        roster_modules = tuple((DottedClassRosterModule(module_name=mod.module_name, sites=tuple(DottedClassRosterProjectionFamily.sites(mod))) for mod in target_modules))
        return [] if not any((mod.sites for mod in roster_modules)) else [self._finding_for_candidate(candidate) for candidate in self._candidates_from_rosters(roster_modules, CompactClassFamilyIndex.from_modules(modules))]
    def _candidates_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> Sequence[DottedClassRosterCandidate]:
        return self._candidates_from_rosters(DottedClassRosterProjectionFamily.modules_in(projections_by_family), CompactClassFamilyIndex.require(context))
    @staticmethod
    def _candidates_from_rosters(roster_modules: Sequence[DottedClassRosterModule], index: CompactClassFamilyIndex) -> tuple[DottedClassRosterCandidate, ...]:
        candidates: list[DottedClassRosterCandidate] = []
        for mod in roster_modules:
            for site in mod.sites:
                resolved = tuple(dict.fromkeys((entry for entry in site.entries if entry in index.classes_by_symbol)))
                unresolved = tuple((entry for entry in site.entries if entry not in index.classes_by_symbol))
                if len(resolved) < 2 or len(resolved) * 2 < len(site.entries) or (not (common_family := most_specific_common_ancestor(index, resolved)) and (not site.compared_with_dotted_name)): continue
                cover = minimal_sound_ancestor_cover(index, frozenset(resolved), family_root=common_family)
                candidates.append(DottedClassRosterCandidate(file_path=site.file_path, line=site.lineno, name=site.roster_name, qualname=site.symbol, total_entries=len(site.entries), resolved_symbols=resolved, unresolved_entries=unresolved, common_family_symbol=common_family, minimal_cover_symbols=cover, compared_with_dotted_name=site.compared_with_dotted_name))
        return tuple(sorted(candidates, key=lambda item: (item.file_path, item.line, item.qualname)))
    def _finding_for_candidate(self, candidate: DottedClassRosterCandidate) -> RefactorFinding:
        return self.build_finding(f"`{candidate.qualname}` hand-lists {len(candidate.resolved_symbols)}/{candidate.total_entries} dotted class paths{(f' under `{candidate.common_family_symbol}`' if candidate.common_family_symbol else '')}{(f' ({len(candidate.unresolved_entries)} stale/unresolved)' if candidate.unresolved_entries else '')} (MEMB-2); a capability mixin covers all {len(candidate.resolved_symbols)} classes with {len(candidate.minimal_cover_symbols)} base declaration(s) via `roster_to_capability_mixin`.", (SourceLocation(candidate.file_path, candidate.line, candidate.qualname),))
_BOOLEAN_TOKEN_VOCABULARY = frozenset(('', '0', '1', 'disable', 'disabled', 'enable', 'enabled', 'f', 'false', 'n', 'no', 'none', 'off', 'on', 't', 'true', 'y', 'yes'))
_ENVIRONMENT_KEY_PARAMETER_TOKENS = frozenset(('env', 'environment', 'flag', 'key', 'name', 'variable'))
_DECLARED_AUTHORITY_TOKENS = frozenset(('authority', 'contract', 'declared', 'decision', 'policy', 'resolver'))
_DECLARED_AUTHORITY_CALL_TOKENS = frozenset(('declared', 'decision'))
_ENVIRONMENT_BOOLEAN_TOKENS = frozenset(('boolean', 'decision', 'enabled', 'flag'))
_INSTANCE_PARAMETER_NAMES = frozenset(('cls', 'self'))
_VALUE_NORMALIZERS: dict[str, Callable[[str], str]] = {'casefold': str.casefold, 'lower': str.lower, 'strip': str.strip, 'upper': str.upper}
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_ImportAliases = tuple[frozenset[str], dict[str, frozenset[str]]]
def _import_aliases_from_module(module: ast.Module) -> _ImportAliases:
    os_modules: set[str] = set()
    imported_members: dict[str, set[str]] = {}
    for statement in module.body:
        if isinstance(statement, ast.Import): os_modules.update((ImportBoundNameProjection(statement).alias_bound_name(alias) for alias in statement.names if alias.name == 'os'))
        elif isinstance(statement, ast.ImportFrom) and statement.module == 'os':
            for alias in statement.names: imported_members.setdefault(alias.name, set()).add(ImportBoundNameProjection(statement).alias_bound_name(alias))
    return (frozenset(os_modules), {k: frozenset(v) for k, v in imported_members.items()})
def _assignment_nodes(nodes: Iterable[ast.AST]) -> tuple[ast.Assign | ast.AnnAssign, ...]:
    return tuple((node for node, _supplied in StatementValues.keyed(((node, node) for node in nodes if isinstance(node, (ast.Assign, ast.AnnAssign)))).supplied))
def _assignment_target_names(node: ast.Assign | ast.AnnAssign) -> tuple[str, ...]:
    return tuple((t.id for t in ((node.target,) if isinstance(node, ast.AnnAssign) else tuple(node.targets)) if isinstance(t, ast.Name)))
@dataclass(frozen=True)
class _FunctionScope:
    module: ParsedModule
    node: FunctionNode
    class_node: ast.ClassDef | None = None
    class_method_count: int = 0
    @property
    def symbol(self) -> str: return f'{self.class_node.name}.{self.node.name}' if self.class_node is not None else self.node.name
    @property
    def authority_selectors(self) -> tuple[str, ...]: return (self.node.name, f'{self.class_node.name}.{self.node.name}') if self.class_node is not None else (self.node.name,)
    @property
    def returns_bool(self) -> bool: return any((ExpressionReference.decoded(annotation).terminal_name == 'bool' for annotation in declared_annotations(self.node)))
    def scope_assignment_nodes(self) -> tuple[ast.Assign | ast.AnnAssign, ...]:
        return (*_assignment_nodes(self.module.module.body), *(_assignment_nodes(self.class_node.body) if self.class_node is not None else ()), *_assignment_nodes(self.nodes))
    @property
    def parameter_names(self) -> frozenset[str]:
        a = self.node.args
        return frozenset((arg.arg for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs)))
    @cached_property
    def nodes(self) -> tuple[ast.AST, ...]: return walk_function_body_nodes(self.node.body)
def _function_scopes(module: ParsedModule) -> tuple[_FunctionScope, ...]:
    class_stack: list[ast.ClassDef] = []
    scopes: list[_FunctionScope] = []
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.ClassDef():
                class_stack.append(node)
                for stmt in node.body: _visit(stmt)
                class_stack.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if class_stack:
                    cls_node = class_stack[-1]
                    scopes.append(_FunctionScope(module, node, cls_node, sum((isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) for s in cls_node.body))))
                else: scopes.append(_FunctionScope(module, node))
            case _: visit_children(node, _visit)
    _visit(module.module)
    return tuple(scopes)
@dataclass(frozen=True)
class _LiteralResolver:
    values_by_name: dict[str, ast.AST]
    @classmethod
    def for_scope(cls, scope: _FunctionScope) -> _LiteralResolver:
        return cls({name: value for assignment in scope.scope_assignment_nodes() if (value := assignment.value) is not None for name in _assignment_target_names(assignment)})
    def string(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str): return node.value
        name = ExpressionReference.decoded(node).terminal_name
        return None if name is None or name in seen or name not in self.values_by_name else self.string(self.values_by_name[name], seen | {name})
    def boolean_tokens(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> tuple[str, ...] | None:
        elements: Sequence[ast.AST] | None = node.elts if isinstance(node, (ast.List, ast.Set, ast.Tuple)) else None
        if isinstance(node, ast.Call) and ExpressionReference.decoded(node.func).terminal_name in BuiltinCallName.collection_factory_names() and len(node.args) == 1 and not node.keywords:
            return self.boolean_tokens(node.args[0], seen)
        if elements is not None:
            values = tuple((self.string(element, seen) for element in elements))
            if any((v is None for v in values)): return None
            raw_values = tuple(dict.fromkeys((str(v) for v in values)))
            return raw_values if len((normalized := tuple((v.strip().lower() for v in raw_values)))) >= 2 and all((v in _BOOLEAN_TOKEN_VOCABULARY for v in normalized)) else None
        name = ExpressionReference.decoded(node).terminal_name
        return None if name is None or name in seen or name not in self.values_by_name else self.boolean_tokens(self.values_by_name[name], seen | {name})
_EnvironmentRead = declare_record('_EnvironmentRead', [('line', 'int'), ('column', 'int'), ('kind', 'EnvironmentReadKind'), ('key', 'str'), ('missing_mode', 'str'), ('missing_literal', 'str | None', None)])
def _recognize_environment_read(node: ast.AST, aliases: _ImportAliases, resolver: _LiteralResolver) -> _EnvironmentRead | None:
    os_modules, imported_members = aliases
    kind: EnvironmentReadKind | None = None
    key_node: ast.AST | None = None
    default_node: ast.AST | None = None
    missing_mode = 'implicit None'
    if isinstance(node, ast.Call):
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if (chain is not None and len(chain) == 2 and chain[0] in os_modules and chain[1] == EnvironmentReadKind.GETENV.os_member_name) or (isinstance(node.func, ast.Name) and node.func.id in imported_members.get(EnvironmentReadKind.GETENV.os_member_name, frozenset())):
            kind = EnvironmentReadKind.GETENV
        elif chain is not None and chain[-1] == EnvironmentReadKind.ENVIRON_GET.method_name:
            owner = chain[:-1]
            if (len(owner) == 2 and owner[0] in os_modules and owner[1] == EnvironmentReadKind.ENVIRON_GET.os_member_name) or (len(owner) == 1 and owner[0] in imported_members.get(EnvironmentReadKind.ENVIRON_GET.os_member_name, frozenset())):
                kind = EnvironmentReadKind.ENVIRON_GET
        if kind is None: return None
        kw = dict(CallKeywords.of(node.keywords).by_name)
        if (key_node := (node.args[0] if node.args else kw.get('key'))) is None: return None
        default_node = node.args[1] if len(node.args) >= 2 else kw.get('default')
        missing_mode = 'unresolved' if default_node is not None else 'implicit None'
    elif isinstance(node, ast.Subscript):
        chain = ExpressionReference.decoded(node.value).attribute_chain
        if chain is None or not ((len(chain) == 2 and chain[0] in os_modules and chain[1] == EnvironmentReadKind.ENVIRON_SUBSCRIPT.os_member_name) or (len(chain) == 1 and chain[0] in imported_members.get(EnvironmentReadKind.ENVIRON_SUBSCRIPT.os_member_name, frozenset()))):
            return None
        kind, key_node, missing_mode = (EnvironmentReadKind.ENVIRON_SUBSCRIPT, node.slice, 'raises')
    else: return None
    key_literal = resolver.string(key_node)
    key = key_literal if key_literal is not None else ast.unparse(key_node)
    missing_literal = None if default_node is None else resolver.string(default_node)
    if missing_literal is not None: missing_mode = 'literal'
    return _EnvironmentRead(node.lineno, node.col_offset, kind, key, missing_mode, missing_literal)
def _reads_in_expression(aliases: _ImportAliases, resolver: _LiteralResolver, node: ast.AST) -> tuple[_EnvironmentRead, ...]:
    return tuple({(r.line, r.column, r.kind): r for d in ast.walk(node) if (r := _recognize_environment_read(d, aliases, resolver)) is not None}.values())
def _with_expression_fallback(aliases: _ImportAliases, resolver: _LiteralResolver, read: _EnvironmentRead, node: ast.AST, lineage: dict[str, _EnvironmentRead]) -> _EnvironmentRead:
    if read.missing_mode not in {'implicit None', 'literal'} or (read.missing_mode == 'literal' and read.missing_literal not in {None, ''}): return read
    read_id = (read.line, read.column, read.kind)
    for d in ast.walk(node):
        if not isinstance(d, ast.BoolOp) or not isinstance(d.op, ast.Or): continue
        src_val, *fallbacks = d.values
        if not any(((s.line, s.column, s.kind) == read_id for s in (*_reads_in_expression(aliases, resolver, src_val), *(lineage[n.id] for n in ast.walk(src_val) if isinstance(n, ast.Name) and n.id in lineage)))):
            continue
        for fb in fallbacks:
            if (literal := resolver.string(fb)) is not None: return _EnvironmentRead(read.line, read.column, read.kind, read.key, 'literal', literal)
    return read
def _unique_read(reads: Iterable[_EnvironmentRead]) -> _EnvironmentRead | None:
    by_id = {(r.line, r.column, r.kind): r for r in reads}
    return next(iter(by_id.values())) if len(by_id) == 1 else None
def _method_chain(node: ast.AST, source_names: frozenset[str], read: _EnvironmentRead) -> tuple[Callable[[str], str], ...] | None:
    if (isinstance(node, ast.Name) and node.id in source_names) or (isinstance(node, (ast.Call, ast.Subscript)) and node.lineno == read.line and node.col_offset == read.column): return ()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not node.args and not node.keywords and (norm := _VALUE_NORMALIZERS.get(node.func.attr)) is not None and (parent := _method_chain(node.func.value, source_names, read)) is not None:
        return (*parent, norm)
    return next((chain for value in node.values if (chain := _method_chain(value, source_names, read)) is not None), None) if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) else None
def _decision_for_literal(literal: str, chain: tuple[Callable[[str], str], ...], token_values: tuple[str, ...], matched_decision: bool) -> bool:
    val = literal
    for norm in chain: val = norm(val)
    return matched_decision if val in token_values else not matched_decision
def _resolve_absent_semantics(read: _EnvironmentRead, source_names: tuple[str, ...], value_expr: ast.AST, overrides: dict[str, tuple[str | None, bool | None]], token_values: tuple[str, ...], matched_decision: bool) -> tuple[bool | None, str | None]:
    chain = _method_chain(value_expr, frozenset(source_names), read)
    for src_name in source_names:
        if (ov := overrides.get(src_name)) is None: continue
        ov_lit, ov_dec = ov
        if ov_dec is not None: return (ov_dec, f'explicit `{src_name} is None` return')
        if chain is not None and ov_lit is not None: return (_decision_for_literal(ov_lit, chain, token_values, matched_decision), f'`{src_name} is None` fallback {ov_lit!r}')
    if read.missing_mode == 'literal' and read.missing_literal is not None and chain is not None:
        return (_decision_for_literal(read.missing_literal, chain, token_values, matched_decision), f'environment-read default {read.missing_literal!r}')
    if read.missing_mode == 'implicit None' and chain == ():
        return (not matched_decision, 'implicit missing `None` value')
    return (None, None)
_EnvironmentBooleanParserSite = declare_record('_EnvironmentBooleanParserSite', [('read_kind', 'EnvironmentReadKind'), ('environment_key', 'str'), ('token_values', 'tuple[str, ...]'), ('matched_decision', 'bool'), ('absent_decision', 'bool | None'), ('absent_source', 'str | None')], _bases=(SourceLocation,))
_DeclaredEnvironmentFlagAuthority = declare_record('_DeclaredEnvironmentFlagAuthority', [('selectors', 'tuple[str, ...]')], _bases=(SourceLocation,))
_FixedKeyAuthorityWrapperFact = declare_record('_FixedKeyAuthorityWrapperFact', [('environment_key', 'str'), ('selector_chain', 'tuple[str, ...]')], _bases=(SourceLocation,))
def _semantic_name_tokens(value: str) -> frozenset[str]:
    return frozenset(('environment' if tok == 'env' else tok for tok in CLASS_NAME_ALGEBRA.token_set(value)))
def _environment_boolean_parser_sites(scope: _FunctionScope, aliases: _ImportAliases) -> tuple[_EnvironmentBooleanParserSite, ...]:
    resolver = _LiteralResolver.for_scope(scope)
    lineage: dict[str, _EnvironmentRead] = {}
    for assignment in sorted(_assignment_nodes(scope.nodes), key=lambda n: (n.lineno, n.col_offset)):
        if (val := assignment.value) is None: continue
        if (src_read := _unique_read((*_reads_in_expression(aliases, resolver, val), *(lineage[n.id] for n in ast.walk(val) if isinstance(n, ast.Name) and n.id in lineage)))) is None: continue
        src_read = _with_expression_fallback(aliases, resolver, src_read, val, lineage)
        for tname in _assignment_target_names(assignment): lineage[tname] = src_read
    overrides: dict[str, tuple[str | None, bool | None]] = {}
    for node in scope.nodes:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Is):
            operands = (node.test.left, node.test.comparators[0])
            if any((CompactValueExpression.project(op).value_is_none_literal for op in operands)):
                for checked in (op.id for op in operands if isinstance(op, ast.Name)):
                    for stmt in node.body:
                        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and checked in _assignment_target_names(stmt) and stmt.value is not None and (lit := resolver.string(stmt.value)) is not None:
                            overrides[checked] = (lit, None)
                        elif isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                            overrides[checked] = (None, stmt.value.value)
    sites: list[_EnvironmentBooleanParserSite] = []
    seen: set[tuple[int, int]] = set()
    for node in scope.nodes:
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance((op := node.ops[0]), (ast.In, ast.NotIn)) or (token_values := resolver.boolean_tokens(node.comparators[0])) is None: continue
        raw_read = _unique_read((*_reads_in_expression(aliases, resolver, node.left), *(lineage[n.id] for n in ast.walk(node.left) if isinstance(n, ast.Name) and n.id in lineage)))
        if raw_read is None or (ident := (node.lineno, node.col_offset)) in seen: continue
        seen.add(ident)
        read = _with_expression_fallback(aliases, resolver, raw_read, node.left, lineage)
        matched_decision = isinstance(op, ast.In)
        read_id = (read.line, read.column, read.kind)
        src_names = tuple(dict.fromkeys((n.id for n in ast.walk(node.left) if isinstance(n, ast.Name) and n.id in lineage and (lineage[n.id].line, lineage[n.id].column, lineage[n.id].kind) == read_id)))
        abs_dec, abs_src = _resolve_absent_semantics(read, src_names, node.left, overrides, token_values, matched_decision)
        sites.append(_EnvironmentBooleanParserSite(scope.module.file_path, node.lineno, scope.symbol, read.kind, read.key, token_values, matched_decision, abs_dec, abs_src))
    return tuple(sites)
def _scope_has_declared_authority_shape(scope: _FunctionScope) -> bool:
    if 'environment' not in (tokens := _semantic_name_tokens(scope.symbol)) or not (tokens & _ENVIRONMENT_BOOLEAN_TOKENS) or not (tokens & _DECLARED_AUTHORITY_TOKENS): return False
    if not any((_semantic_name_tokens(p) & _ENVIRONMENT_KEY_PARAMETER_TOKENS for p in scope.parameter_names - _INSTANCE_PARAMETER_NAMES)) or (not scope.returns_bool and not (tokens & frozenset(('decision', 'enabled')))): return False
    return any((isinstance(n, ast.Raise) for n in scope.nodes)) or any((not _semantic_name_tokens(ast.unparse(c.func)).isdisjoint(_DECLARED_AUTHORITY_CALL_TOKENS) for c in scope.nodes if isinstance(c, ast.Call)))
def _fixed_key_wrapper_fact(scope: _FunctionScope) -> _FixedKeyAuthorityWrapperFact | None:
    if scope.class_node is None or scope.class_method_count > 2: return None
    body = tuple((s for s in scope.node.body if not is_docstring_statement(s)))
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance((call := body[0].value), ast.Call): return None
    if (selector_chain := ExpressionReference.decoded(call.func).attribute_chain) is None: return None
    key_expr = call.args[0] if call.args else next((kw.value for kw in CallKeywords.of(call.keywords).named if _semantic_name_tokens(kw.name) & _ENVIRONMENT_KEY_PARAMETER_TOKENS), None)
    if key_expr is None or any((isinstance(d, ast.Name) and d.id in scope.parameter_names - _INSTANCE_PARAMETER_NAMES for d in ast.walk(key_expr))): return None
    return None if (env_key := _LiteralResolver.for_scope(scope).string(key_expr)) is None else _FixedKeyAuthorityWrapperFact(scope.module.file_path, scope.node.lineno, scope.symbol, env_key, selector_chain)
@dataclass(frozen=True)
class _EnvironmentBooleanModuleProjection:
    parser_sites: tuple[_EnvironmentBooleanParserSite, ...]
    authorities: tuple[_DeclaredEnvironmentFlagAuthority, ...]
    wrapper_facts: tuple[_FixedKeyAuthorityWrapperFact, ...]
    @classmethod
    def from_scopes(cls, scopes: tuple[_FunctionScope, ...], aliases: _ImportAliases) -> _EnvironmentBooleanModuleProjection:
        read_names = (aliases[0] | frozenset((name for read_kind in EnvironmentReadKind for name in aliases[1].get(read_kind.os_member_name, frozenset()))))
        return cls(
            parser_sites=tuple((site for scope in scopes if any((isinstance(n, ast.Name) and n.id in read_names for n in scope.nodes)) for site in _environment_boolean_parser_sites(scope, aliases))) if read_names else (),
            authorities=tuple((_DeclaredEnvironmentFlagAuthority(scope.module.file_path, scope.node.lineno, scope.symbol, scope.authority_selectors) for scope in scopes if _scope_has_declared_authority_shape(scope))),
            wrapper_facts=tuple((fact for scope in scopes if (fact := _fixed_key_wrapper_fact(scope)) is not None)),
        )
def _native_environment_module_projection(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> list[_EnvironmentBooleanModuleProjection] | None:
    if not syntax_index.is_complete: return None
    try:
        imports = [syntax_index.statement_for(n) for n in syntax_index.tree.root_node.named_children if n.type in {'import_from_statement', 'import_statement'}]
        aliases = _import_aliases_from_module(ast.Module(body=imports, type_ignores=[]))
        parsed_module = source_module.parsed_module(ast.Module(body=[*imports, *[syntax_index.statement_for(n) for n in syntax_index.top_level_assignment_statements()]], type_ignores=[]))
        captures = syntax_index.common_captures()
        functions = tuple(sorted(captures.functions, key=lambda n: (n.start_byte, -n.end_byte)))
        direct_method_counts: dict[object, int] = defaultdict(int)
        for fn_node in functions:
            if (cls_node := syntax_index.direct_enclosing_class(fn_node)) is not None: direct_method_counts[cls_node] += 1
        class_assignments: dict[object, list[ast.stmt]] = defaultdict(list)
        for assignment in captures.assignments:
            if (stmt_node := assignment.parent) is not None and stmt_node.type == 'expression_statement' and (block := stmt_node.parent) is not None and block.type == 'block' and (cls_node := block.parent) is not None and cls_node.type == 'class_definition' and (stmt := syntax_index.statement_for(stmt_node)) not in class_assignments[cls_node]:
                class_assignments[cls_node].append(stmt)
        imported_read_names = frozenset((name for rk in EnvironmentReadKind for name in aliases[1].get(rk.os_member_name, frozenset())))
        scopes: list[_FunctionScope] = []
        for fn_node in functions:
            lexical_scopes = syntax_index.named_scope_nodes(fn_node)
            if any((s.type == 'function_definition' for s in lexical_scopes)): continue
            cls_node = next((s for s in reversed(lexical_scopes) if s.type == 'class_definition'), None)
            cls_method_count = 0 if cls_node is None else direct_method_counts.get(cls_node, 0)
            fn_name = syntax_index.declared_name(fn_node)
            fn_symbol = fn_name if cls_node is None else f'{syntax_index.declared_name(cls_node)}.{fn_name}'
            fn_source = syntax_index.source_for(fn_node)
            may_read_env = b'getenv' in fn_source or b'environ' in fn_source or any((name.encode('utf-8') in fn_source for name in imported_read_names))
            may_declare_auth = 'environment' in (tokens := _semantic_name_tokens(fn_symbol)) and bool(tokens & _ENVIRONMENT_BOOLEAN_TOKENS) and bool(tokens & _DECLARED_AUTHORITY_TOKENS)
            if not (may_read_env or may_declare_auth or (cls_node is not None and cls_method_count <= 2)): continue
            synthetic_cls = ast.ClassDef(name=syntax_index.declared_name(cls_node), bases=[], keywords=[], body=list(class_assignments.get(cls_node, ())), decorator_list=[]) if cls_node is not None else None
            scopes.append(_FunctionScope(parsed_module, syntax_index.function_for(fn_node), synthetic_cls, cls_method_count))
        return [_EnvironmentBooleanModuleProjection.from_scopes(tuple(scopes), aliases)]
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError): return None
_EnvironmentBooleanModuleProjectionFamily = declare_member('_EnvironmentBooleanModuleProjectionFamily', (CollectedFamily[_EnvironmentBooleanModuleProjection],), item_type=_EnvironmentBooleanModuleProjection, report_presence_predicate=staticmethod(lambda items, config: any((item.parser_sites or item.authorities or item.wrapper_facts for item in items if isinstance(item, _EnvironmentBooleanModuleProjection)))), source_collector=staticmethod(_native_environment_module_projection), collect=classmethod(lambda cls, parsed_module: [_EnvironmentBooleanModuleProjection.from_scopes(_function_scopes(parsed_module), _import_aliases_from_module(parsed_module.module))]))
class EnvironmentBooleanAuthorityDriftDetector(CompactModuleProjectionDetectorMixin[_EnvironmentBooleanModuleProjection], SemanticMirrorIssueDetector, PrimaryEvidenceActionKeysMixin, FindingRecipeEvaluator):
    module_projection_family = _EnvironmentBooleanModuleProjectionFamily
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((m for m in modules if includes_path(m.path)))): return []
        target_projs = tuple((p for m in target_modules for p in collect_family_items(m, _EnvironmentBooleanModuleProjectionFamily)))
        if not any((p.parser_sites or p.authorities or p.wrapper_facts for p in target_projs)): return []
        has_target_auth = any((p.authorities for p in target_projs))
        collected = list(target_projs)
        for m in modules:
            if not includes_path(m.path) and (has_target_auth or 'environ' in m.source or 'getenv' in m.source):
                collected.extend(collect_family_items(m, _EnvironmentBooleanModuleProjectionFamily))
        return self._normalize_findings([f for f in self._findings_from_compact_projections(collected, config) if any((includes_path(Path(loc.file_path)) for loc in f.evidence))], config)
    finding_spec = high_confidence_spec(PatternId.AUTHORITATIVE_CONTEXT, 'Environment booleans should have one declared fail-loud authority', 'Local environment reads coupled to ad hoc true/false token collections create independent enabled-state semantics. Missing-value defaults can invert that state, and fixed-key authority wrappers preserve multiple parsing entry points even when a parameterized declared authority already exists.', 'one process-boundary environment flag authority that owns declared tokens and absent decisions, followed by typed immutable configuration', 'direct environment reads or fixed-key wrappers repeat boolean flag semantics outside the declared authority boundary', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST, ObservationTag.PARTIAL_VIEW))
    def _findings_from_compact_projections(self, projections: Sequence[_EnvironmentBooleanModuleProjection], config: DetectorConfig) -> list[RefactorFinding]:
        authorities = tuple((auth for proj in projections for auth in proj.authorities))
        authority_symbols = {auth.symbol for auth in authorities}
        rows: list[tuple[str, int, str, str, EnvironmentBooleanDriftMetrics, str, _DeclaredEnvironmentFlagAuthority | None]] = []
        for proj in projections:
            for site in proj.parser_sites:
                parser_tokens = _semantic_name_tokens(site.symbol)
                scored = sorted(((len(parser_tokens & _semantic_name_tokens(a.symbol)), a) for a in authorities if a.symbol != site.symbol), key=lambda r: (-r[0], r[1].file_path, r[1].line, r[1].symbol))
                auth = None if not scored or scored[0][0] < 2 else scored[0][1]
                abs_suffix = '' if site.absent_decision is None else f"; {site.absent_source} makes absence {'enabled' if site.absent_decision else 'disabled'}"
                detail = f'interprets `{site.read_kind.value}` through local {str(site.matched_decision).lower()}-token values {site.token_values}{abs_suffix}'
                if auth is not None: detail += f' despite existing declared authority `{auth.symbol}`'
                rows.append((site.file_path, site.line, site.symbol, site.environment_key, LocalEnvironmentBooleanParserMetrics(environment_key=site.environment_key, read_kind=site.read_kind, token_values=site.token_values, matched_decision=site.matched_decision, absent_decision=site.absent_decision, absent_source=site.absent_source), detail, auth))
            for fact in proj.wrapper_facts:
                if fact.symbol in authority_symbols: continue
                q_sel = '.'.join(fact.selector_chain[-2:])
                auth = single_item(tuple((a for a in authorities if q_sel in a.selectors))) or single_item(tuple((a for a in authorities if fact.selector_chain[-1] in a.selectors)))
                if auth is not None:
                    rows.append((fact.file_path, fact.line, fact.symbol, fact.environment_key, FixedKeyEnvironmentAuthorityWrapperMetrics(environment_key=fact.environment_key), f'is a one-return fixed-key wrapper around existing declared authority `{auth.symbol}`', auth))
        findings: list[RefactorFinding] = []
        for fp, line, sym, env_key, metrics, detail, auth in sorted(rows, key=lambda r: (r[0], r[1], r[2], r[3])):
            proj_ev = SourceLocation(fp, line, f'{sym}:{env_key}')
            auth_ev = None if auth is None else SourceLocation(auth.file_path, auth.line, auth.symbol)
            findings.append(self.build_finding(f'`{sym}` {detail} for `{env_key}`.', (proj_ev,) if auth_ev is None else (proj_ev, auth_ev), relation_context='AST dataflow links a direct Python environment read or fixed-key wrapper to independently owned boolean flag semantics', metrics=metrics, projection_evidence=proj_ev, authority_evidence=auth_ev))
        return findings
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None = None) -> FindingRecipeEvaluation:
        if not isinstance((metrics := finding.metrics), EnvironmentBooleanDriftMetrics): return self.rejected_evaluation('environment-boolean drift finding lacks typed drift evidence', (NeededInput.PROOF,))
        return self.rejected_evaluation(metrics.recipe_rejection_reason(None), (NeededInput.SOURCE_CHANGE,)) if (auth_loc := finding.authority_evidence) is None else self.rejected_evaluation(metrics.recipe_rejection_reason(auth_loc.symbol), (metrics.proven_authority_need,))
class IdenticalArmsDetector(SingleFamilyRestatedFactDetector, ScopeBranchFindingRecipeSynthesizer):
    operation_type = CollapseIdenticalArmsOperation
    recipe_reason = 'Every arm runs the same code; the branch becomes that code.'
    module_projection_family = IdenticalArmsSiteFamily
    restated = RestatedFact(fact='Every arm of the branch runs the same code, so its tests distinguish cases that the code then treats identically; the distinction exists in the tests alone.', owner='The owner is the one arm: it runs whatever the tests say.', factoring='Replace the branch with its one arm and delete the tests; a test whose evaluation can have an effect stays, so that branch is not collapsed.', operations=(CollapseIdenticalArmsOperation,))
    finding_spec = restated.spec(PatternId.IDENTICAL_ARMS, 'Every arm of a branch runs the same code', 'the branch replaced by its one arm, its tests deleted', 'an if/elif ladder with a final else, a conditional expression or a match ending in `case _:` whose arms are the same code, or `if test: S` followed directly by the same S that leaves the block', (), (ObservationTag.BRANCH_DISPATCH,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f"""`{sites[0].symbol}` branches with identical arms: {_listed((f"line {site.lineno} on {' / '.join((f'`{test}`' for test in site.detail))}" for site in sites))}."""
class UndistinguishedTypeTestDetector(SingleFamilyRestatedFactDetector, ScopeBranchFindingRecipeSynthesizer):
    operation_type = MergeTypeTestArmsOperation
    recipe_reason = 'Type tests whose arms run the same code become one test; rungs that run the else body are deleted.'
    module_projection_family = UndistinguishedTypeArmsSiteFamily
    restated = RestatedFact(fact='The type tests tell these classes apart, then run the same code for each, so the ladder spells a distinction between them that nothing uses.', owner='The owner is one test: a single `isinstance` with every class whose arm is the same, or the else that already runs that code.', factoring='Merge adjacent rungs with the same body into one `isinstance(subject, (A, B))`, and delete trailing rungs whose body is the else body; rungs that are not adjacent stay, since moving a test above another would change which arm an instance of both classes takes.', operations=(MergeTypeTestArmsOperation,))
    finding_spec = restated.spec(PatternId.UNDISTINGUISHED_TYPE_TEST, 'Type tests tell classes apart that the code treats identically', 'one type test per distinct arm', 'an if/elif ladder whose every test is `isinstance` on one subject, with adjacent rungs running the same body, or trailing rungs running the else body', (), (ObservationTag.BRANCH_DISPATCH,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f"""`{sites[0].symbol}` tests classes whose arms run the same code: {_listed((f"line {site.lineno} on {', '.join((f'`{name}`' for name in site.detail))}" for site in sites))}."""
class _FocusedNamedSiteDetectorMixin:
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        site_family = cls.module_projection_families[0]  # type: ignore[attr-defined]
        local_items = scope_context.target_items_by_family.get(site_family, ())
        watched = frozenset(
            site.group
            for item in local_items
            for site in item.sites  # type: ignore[attr-defined]
        )
        if not watched: return {}
        matched = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if mod_name in scope_context.target_module_names
            or any(name in src for name in watched)
        )
        return {site_family: matched}
class NameOnlySubclassDetector(_FocusedNamedSiteDetectorMixin, JoinedRestatedFactDetector[EmptySubclassIndex, RestatingSite], ClassTargetFindingRecipeSynthesizer):
    recipe_reason = 'The subclass differs from its base only by name; its consumers use the base.'
    module_projection_families = (EmptySubclassSiteFamily, CompactModuleClassProjectionFamily)
    compact_class_projection_fact = ModuleClassTypingProjection
    compact_shared_group_context_builder = staticmethod(EmptySubclassIndex.from_projection_groups)
    restated = RestatedFact(fact='The subclass declares nothing and nothing in the scan tells it apart from its base: every spelling of it constructs or raises it, so its name is the only difference.', owner='The owner is the base class, which already is everything the subclass is.', factoring='Delete the subclass and rewrite every import and reference onto the base; a reference that tests, catches, annotates or spells the subclass is a distinction, so the class stays.', operations=(RedirectEmptySubclassOperation,))
    finding_spec = restated.spec(PatternId.NAME_ONLY_SUBCLASS, 'A subclass differs from its base only by name', 'the subclass deleted and its consumers using the base', 'a top-level, undecorated, unregistered class with one concrete base and no body, whose name is unique in the scan and every spelling of which constructs or raises it', (), (ObservationTag.CLASS_FAMILY,))
    def admits(self, sites: Sequence[RestatingSite], context: EmptySubclassIndex) -> bool: return sites[0].detail[0] in context.bases_by_symbol
    def describe(self, sites: Sequence[RestatingSite], context: EmptySubclassIndex) -> str:
        symbol, base = sites[0].detail
        siblings = context.siblings(symbol)
        named = ', '.join((f'`{name}`' for name in siblings))
        return f"`{sites[0].symbol}` differs from its base `{base}` only by name: every spelling of it constructs or raises it{ {0: '', 1: f'; its sibling {named} differs the same way'}.get(len(siblings), f'; its siblings {named} differ the same way')}."
    def operation_for(self, target: SourceRewriteTarget, context: CodemodSelectorContext) -> RefactorRecipeOperation: return RedirectEmptySubclassOperation(target=target)
class UndistinguishedEnumMembersDetector(_FocusedNamedSiteDetectorMixin, JoinedRestatedFactDetector[EnumMemberIndex, RestatingSite], ClassTargetFindingRecipeSynthesizer):
    recipe_reason = 'The members are only ever named together; one member is all the code distinguishes.'
    module_projection_families = (EnumUseSiteFamily, CompactModuleClassProjectionFamily)
    compact_class_projection_fact = ModuleClassTypingProjection
    compact_shared_group_context_builder = staticmethod(EnumMemberIndex.from_projection_groups)
    restated = RestatedFact(fact='Every test that names one of these members names the others with it, so the enum declares a distinction between them that no code makes.', owner='The owner is one member: the first of them, which every grouped test already accepts.', factoring='Delete the other members and drop their spellings from each grouped test; a member read alone, by value, by name or by iterating the enum is a distinction, so the members stay.', operations=(FoldEnumMembersOperation,))
    finding_spec = restated.spec(PatternId.UNDISTINGUISHED_ENUM_MEMBERS, 'Enum members are only ever named together', 'one member where the code never tells them apart', 'members of a plain Enum with literal values, unique in the scan and spelled only by member access or as a type, whose every spelling is in `in (...)`, `case A | B` or `is A or is B` with all of them', (), (ObservationTag.CLOSED_FAMILY_CASES,))
    def admits(self, sites: Sequence[RestatingSite], context: EnumMemberIndex) -> bool: return sites[0].detail[0] in context.folds
    def describe(self, sites: Sequence[RestatingSite], context: EnumMemberIndex) -> str: return f"`{sites[0].symbol}` has members that every spelling names together: {'; '.join((', '.join((f'`{sites[0].symbol}.{member}`' for member in members)) for members in context.folds[sites[0].detail[0]]))}."
    def operation_for(self, target: SourceRewriteTarget, context: CodemodSelectorContext) -> RefactorRecipeOperation:
        snapshot = context.execution_snapshot()
        _, digest, node = snapshot.target_node_for_rewrite_target(target)
        if not (folds := EnumFoldProof.of(snapshot, node, digest.file_path).folds()): raise ValueError(f'`{digest.qualname}` has no members that are only named together')
        return FoldEnumMembersOperation(target=target, members=folds[0])
_MIN_BASE_LEAVES = 2
_MIN_DIRECT_LEAF_MI_SITES = 2
_MIN_DOMINANCE_NUMERATOR = 1
_MIN_DOMINANCE_DENOMINATOR = 2
_MIN_SUITCASE_CLASSES = 2
PartialSiblingCapabilityCandidate = declare_record('PartialSiblingCapabilityCandidate', [('base', 'CompactIndexedClass'), ('mixin', 'CompactIndexedClass'), ('with_mixin_leaves', 'tuple[CompactIndexedClass, ...]'), ('omitted_leaves', 'tuple[CompactIndexedClass, ...]'), ('attachment_sites', 'tuple[CompactIndexedClass, ...]')], namespace={'compression_certificate': property(lambda self: CompressionCertificate.from_object_family(manual_object_count=len(self.attachment_sites), replacement_shape=ObjectFamilyShape(shared_objects=('hoisted_capability_base',)), semantic_axes=(self.mixin.simple_name,))), 'summary': lambda self: f"`{self.base.qualname}` has {len(self.with_mixin_leaves)}/{len(self.with_mixin_leaves) + len(self.omitted_leaves)} concrete leaves directly repeating `{self.mixin.qualname}` in {len(self.attachment_sites)} leaf MI headers (`A_mixin ⊊ A_base`, edit locations > 1), while {len(self.omitted_leaves)} sibling(s) omit it ({', '.join((f'`{leaf.simple_name}`' for leaf in self.omitted_leaves[:4]))}{(f' (+{len(self.omitted_leaves) - 4} more)' if len(self.omitted_leaves) > 4 else '')}); if the omitted sibling(s) should have `{self.mixin.simple_name}`, hoist it onto `{self.base.simple_name}` via `nra codemod hoist-base`; otherwise make `{self.mixin.simple_name}` inherit `{self.base.simple_name}` so the {len(self.attachment_sites)} leaves stop repeating both bases{(f' (note: `{self.base.simple_name}` uses `AutoRegisterMeta`; if it sets a concrete registry key, shadow that key with `None` on an abstract intermediate)' if self.base.declares_autoregister_meta else '')} (Paper1 Prop 4.2, Thm 4.6, Thm 4.14, Cor 6.2).", 'evidence': property(lambda self: (SourceLocation(self.base.file_path, self.base.line, self.base.qualname), SourceLocation(self.mixin.file_path, self.mixin.line, self.mixin.qualname), *tuple((SourceLocation(leaf.file_path, leaf.line, leaf.qualname) for leaf in self.omitted_leaves[:4]))))})
def _is_public_top_level_class(decl: CompactIndexedClass) -> bool:
    return '.' not in decl.qualname and not decl.simple_name.startswith('_') and not PythonSourcePathPolicy.is_test_path(Path(decl.file_path))
def partial_sibling_capability_candidates(class_index: CompactClassFamilyIndex, *, includes_path: Callable[[Path], bool] | None = None, focused_symbols: frozenset[str] | None = None) -> tuple[PartialSiblingCapabilityCandidate, ...]:
    classes = class_index.classes_by_symbol
    unique_paths = {c.file_path for c in classes.values()}
    in_scope_syms: set[str] | None = None
    relevant_bases: set[str] | None = None
    relevant_syms: set[str] | None = None
    if focused_symbols is not None:
        if not (in_scope_syms := {sym for sym in focused_symbols if sym in classes}): return ()
    elif includes_path is not None:
        in_scope_paths = frozenset((p for p in unique_paths if includes_path(Path(p))))
        if not in_scope_paths or not (in_scope_syms := {sym for sym, c in classes.items() if c.file_path in in_scope_paths}): return ()
    if in_scope_syms is not None:
        touching = set(in_scope_syms) | {d for sym in in_scope_syms for d in class_index.descendant_symbols(sym)}
        relevant_bases = touching | {a for sym in touching for a in class_index.ancestor_symbols(sym)}
        relevant_syms = set(relevant_bases)
        for base_sym in tuple(relevant_bases):
            for d in class_index.descendant_symbols(base_sym):
                relevant_syms.add(d)
                if (decl := classes.get(d)) is not None:
                    for b in decl.resolved_base_symbols:
                        if b in classes and b not in relevant_syms:
                            relevant_syms.update((b, *class_index.descendant_symbols(b), *class_index.ancestor_symbols(b)))
    test_paths = frozenset((p for p in unique_paths if PythonSourcePathPolicy.is_test_path(Path(p))))
    authority = ClassMroAuthority(classes, DeclaredBases())
    sym_universe = relevant_syms if relevant_syms is not None else classes.keys()
    mros = {sym: tuple((d.symbol for d in authority.lookup_prefix(sym))) or (sym,) for sym in sym_universe}
    mro_sets = {sym: frozenset(mro) for sym, mro in mros.items()}
    descendants: dict[str, set[str]] = {sym: set() for sym in sym_universe}
    for sub, mro in mros.items():
        for anc in mro[1:]:
            if anc in descendants: descendants[anc].add(sub)
    concrete_leaves = frozenset((sym for sym, desc in descendants.items() if not desc and not classes[sym].is_abstract and classes[sym].file_path not in test_paths))
    behavior_bearing: dict[str, bool] = {}
    def _has_behavior(sym: str) -> bool:
        if (val := behavior_bearing.get(sym)) is None:
            behavior_bearing[sym] = (val := any(((decl := classes.get(a)) is not None and bool(decl.method_names or decl.direct_member_declarations) for a in mros.get(sym, (sym,)))))
        return val
    raw_hits: list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]] = []
    for base_sym in sorted(relevant_bases if relevant_bases is not None else descendants):
        desc = descendants[base_sym]
        if not _is_public_top_level_class(classes[base_sym]) or len((base_leaves := desc & concrete_leaves)) < _MIN_BASE_LEAVES: continue
        if in_scope_syms is not None and base_sym not in in_scope_syms and desc.isdisjoint(in_scope_syms) and not any((b in in_scope_syms for leaf in base_leaves for b in classes[leaf].resolved_base_symbols)): continue
        base_mro = mro_sets[base_sym]
        attach_by_mixin: dict[str, set[str]] = defaultdict(set)
        for sub_sym in base_leaves:
            if len((direct_bases := classes[sub_sym].resolved_base_symbols)) < 2: continue
            for mixin_sym in direct_bases:
                if mixin_sym not in base_mro and mixin_sym in classes and _is_public_top_level_class(classes[mixin_sym]) and _has_behavior(mixin_sym) and base_sym not in (mixin_mro := mro_sets[mixin_sym]) and any((o != mixin_sym and o in mro_sets and base_sym in mro_sets[o] and mixin_sym not in mro_sets[o] and o not in mixin_mro for o in direct_bases)):
                    attach_by_mixin[mixin_sym].add(sub_sym)
        for mixin_sym, attach_sites in sorted(attach_by_mixin.items()):
            if len(attach_sites) < _MIN_DIRECT_LEAF_MI_SITES or sum((1 for s in attach_sites if base_sym in classes[s].resolved_base_symbols)) < _MIN_DIRECT_LEAF_MI_SITES or (descendants[mixin_sym] & concrete_leaves) - base_leaves: continue
            with_m = frozenset((leaf for leaf in base_leaves if mixin_sym in mro_sets[leaf]))
            without_m = frozenset(base_leaves - with_m)
            if not without_m or len(with_m) * _MIN_DOMINANCE_DENOMINATOR < len(base_leaves) * _MIN_DOMINANCE_NUMERATOR: continue
            mixin_ancs = tuple((a for a in mros.get(mixin_sym, (mixin_sym,))[1:] if a in classes and classes[a].simple_name != DeclaredFamily.__name__))
            if any((p in mro_sets[leaf] for p in mixin_ancs for leaf in without_m)) or any((sb != mixin_sym and mixin_sym not in mro_sets[sb] and with_m <= descendants[sb] and without_m.isdisjoint(descendants[sb]) for sb in descendants[base_sym])): continue
            raw_hits.append((base_sym, mixin_sym, with_m, without_m, frozenset(attach_sites)))
    def _filter_hits(hits: list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]], group_idx: int, dominated_fn: Callable[[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]], tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]], bool]) -> list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]:
        grouped: dict[str, list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]] = defaultdict(list)
        for h in hits: grouped[h[group_idx]].append(h)
        return [h for bucket in grouped.values() for h in bucket if not any((dominated_fn(h, o) for o in bucket))]
    filtered = _filter_hits(raw_hits, 1, lambda h, o: o[0] != h[0] and o[0] in descendants[h[0]] and o[2] == h[2])
    filtered = _filter_hits(filtered, 1, lambda h, o: o[0] != h[0] and h[2] < o[2])
    filtered = _filter_hits(filtered, 0, lambda h, o: o[1] != h[1] and o[1] in descendants[h[1]] and o[2] == h[2])
    pair_map = {(h[0], h[1]): h for h in filtered}
    return tuple((PartialSiblingCapabilityCandidate(classes[bs], classes[ms], tuple((classes[s] for s in sorted(h[2]))), tuple((classes[s] for s in sorted(h[3]))), tuple((classes[s] for s in sorted(h[4])))) for (bs, ms), h in sorted(pair_map.items()) if ForgottenCapabilityCandidate.for_pair(class_index, bs, ms) is None and not ((rev := pair_map.get((ms, bs))) and (len(h[2]) + len(h[3]), bs) < (len(rev[2]) + len(rev[3]), ms))))
PartialSiblingCapabilityInheritanceDetector = declare_member('PartialSiblingCapabilityInheritanceDetector', (CompactClassRepositoryCandidateDetector[PartialSiblingCapabilityCandidate], PartialSiblingCapabilityFindingRecipeSynthesizer), finding_spec=finding_spec_template(PatternId.PARTIAL_SIBLING_CAPABILITY_INHERITANCE, 'Dedicated capability mixin repeated directly across >=50% of concrete sibling leaves (IMPL-12)', "A behavior-bearing capability mixin used exclusively under one base (`A_mixin ⊊ A_base`, non-crossing) is manually repeated in `>= 2` direct concrete-leaf MI headers covering `>= 50%` of the base's leaves while sibling(s) omit it. Either the omitted sibling(s) forgot the capability (hoist onto `Base` via `nra codemod hoist-base`), or `Mixin` should inherit `Base` so leaves stop repeating `(Base, Mixin)` (Paper1 Prop 4.2, Thm 4.6, Cor 6.2).", 'hoist the mixin onto the shared base via `nra codemod hoist-base` if omitted siblings should have it, or make the mixin inherit the base so leaves stay at edit locations = 1', 'common base with >= 2 concrete leaves where a dedicated non-crossing capability mixin is repeated directly in >= 2 leaf MI headers covering >= 50% of leaves', (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,)), finding_renderer=CandidateFindingRenderer(summary=lambda c: c.summary(), evidence=lambda c: c.evidence, compression_certificate=lambda c: c.compression_certificate), supports_focused_report_scope=True, detect_focused_report_scope=lambda self, modules, config, includes_path: self._findings_for_candidates(tuple((c for c in partial_sibling_capability_candidates(CompactClassFamilyIndex.from_modules(tuple(modules)), includes_path=includes_path) if any((includes_path(Path(loc.file_path)) for loc in c.evidence)))), config), _candidates_from_compact_context=lambda self, context, config: partial_sibling_capability_candidates(context.class_index, focused_symbols=context.focused_class_symbols))
class ForgottenCapabilityMixinDetector(CompactClassRepositoryCandidateDetector[ForgottenCapabilityCandidate], PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    finding_spec = finding_spec_template(PatternId.FORGOTTEN_CAPABILITY_MIXIN, 'A family member forgot the capability mixin its siblings inherit (IMPL-12)', 'At least three concrete members of a family inherit a capability mixin only that family uses, and they are at least two thirds of the members that have not refused it (declared one of its members themselves); each remaining member forgot it. Inheriting a capability at every leaf is a memory test a new member fails silently (Paper1 Thm 4.6, Thm 4.14, Cor 6.2).', 'the family base inheriting the capability once, so every member, future ones included, carries it', 'family base whose concrete members inherit a capability mixin only they use, at >= 3 members and >= 2/3 of the members that do not refuse it', (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,))
    finding_renderer = CandidateFindingRenderer(summary=lambda c: c.summary(), evidence=lambda c: c.evidence, compression_certificate=lambda c: c.compression_certificate)
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return self._findings_for_candidates(tuple((c for c in forgotten_capability_candidates(CompactClassFamilyIndex.from_modules(tuple(modules)), includes_path=includes_path, is_discriminated=identity_discriminated_predicate(modules)) if any((includes_path(Path(loc.file_path)) for loc in c.evidence)))), config)
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ForgottenCapabilityCandidate, ...]:
        return forgotten_capability_candidates(context.class_index, projections=context.projections, focused_symbols=context.focused_class_symbols)
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if len(finding.evidence) < 2: return self.rejected_evaluation('a forgotten capability finding names its family base and capability', (NeededInput.PROOF,))
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev, mixin_ev = (finding.evidence[0], finding.evidence[1])
        base_sym, mixin_sym = (index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol), index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol))
        if base_sym is None or mixin_sym is None or (cand := ForgottenCapabilityCandidate.for_pair(index, base_sym, mixin_sym, is_discriminated=identity_discriminated_predicate(snapshot.parsed_modules))) is None:
            return self.rejected_evaluation(f'`{base_ev.symbol}` no longer has members that forgot `{mixin_ev.symbol}`', (NeededInput.PROOF,))
        op = HoistForgottenCapabilityOperation(target=source_rewrite_target(cand.base), mixin_target=source_rewrite_target(cand.mixin), covered_targets=tuple((source_rewrite_target(l) for l in cand.covered)))
        return self.prove_operation_for_finding(finding, context, op, f"`{cand.base.qualname}` inherits `{cand.mixin.qualname}` once, so {', '.join((f'`{l.qualname}`' for l in cand.forgetters))} get it and no future member can forget it.", recipe_id=f'{finding.stable_id}-{op.operation_key()}')
SubclassImportSuitcaseSite = declare_record('SubclassImportSuitcaseSite', [('module_name', 'str'), ('reference_chains', 'tuple[tuple[str, ...], ...]')], _bases=(RestatingSite,))
SubclassImportSuitcaseModule = declare_record('SubclassImportSuitcaseModule', [('sites', 'tuple[SubclassImportSuitcaseSite, ...]')], _bases=(RestatingSiteModule,))
class SubclassImportSuitcaseSiteFamily(RestatingSiteFamily[SubclassImportSuitcaseModule]):
    item_type = SubclassImportSuitcaseModule
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[SubclassImportSuitcaseSite]:
        if PythonSourcePathPolicy.is_test_path(parsed_module.path): return
        scope_stack: list[str] = []
        found: list[SubclassImportSuitcaseSite] = []
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef():
                    scope_stack.append(node.name)
                    visit_children(node, _visit)
                    scope_stack.pop()
                case ast.Assign():
                    if len(node.targets) == 1 and ExpressionReference.decoded(node.targets[0]).identifier == '_' and isinstance(node.value, (ast.Tuple, ast.List, ast.Set)) and len(node.value.elts) >= _MIN_SUITCASE_CLASSES:
                        chains = [c for elt in node.value.elts if (c := ExpressionReference.decoded(elt).attribute_chain)]
                        if len(chains) == len(node.value.elts):
                            sym = f"{parsed_module.module_name}.{'.'.join(scope_stack)}" if scope_stack else parsed_module.module_name
                            found.append(SubclassImportSuitcaseSite(parsed_module.file_path, node.lineno, sym, sym, tuple(('.'.join(c) for c in chains)), parsed_module.module_name, tuple(chains)))
                case _: visit_children(node, _visit)
        _visit(parsed_module.module)
        yield from found
class SubclassImportSuitcaseDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    module_projection_families = (SubclassImportSuitcaseSiteFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (local_mods := tuple((item for m in modules if includes_path(m.path) for item in collect_family_items(m, SubclassImportSuitcaseSiteFamily) if item.sites))): return []
        class_projs = tuple((item for m in modules for item in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return self._findings_from_compact_projection_groups_context({SubclassImportSuitcaseSiteFamily: local_mods, CompactModuleClassProjectionFamily: class_projs}, CompactClassFamilyIndex.from_projection_groups({CompactModuleClassProjectionFamily: class_projs}), DetectorConfig())
    finding_spec = finding_spec_template(PatternId.SUBCLASS_IMPORT_SUITCASE, 'Hand-maintained `_ = (SubA, SubB, ...)` suitcase pins family subclasses for registration (MEMB-1)', 'Assigning a tuple/list/set of subclass references to `_` solely to keep their imports loaded for `__subclasses__()` or `DeclaredFamily` discovery forces every new subclass to edit two places (edit locations >= 2) and silently drops any omitted subclass (Paper1 Theorem 4.6, Corollary 6.2; MEMB-1).', 'derive subclass discovery from the family owner (package/module discovery or `DeclaredFamily` auto-load) and delete the `_ = (...)` suitcase so adding a subclass stays at edit locations = 1', '`_ = (SubA, SubB, ...)` where >= 2 referenced classes resolve to indexed subclasses of a shared family root', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: CompactClassFamilyIndex, config: DetectorConfig) -> list[RefactorFinding]:
        resolver = CompactClassReferenceResolver.from_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family), context)
        findings: list[RefactorFinding] = []
        for mod in SubclassImportSuitcaseSiteFamily.modules_in(projections_by_family):
            for site in mod.sites:
                resolved = list(dict.fromkeys((sym for chain in site.reference_chains if (sym := resolver.symbol_for(module_name=site.module_name, reference_parts=chain, allow_unique_unqualified=False)) and sym in context.classes_by_symbol)))
                if len(resolved) < _MIN_SUITCASE_CLASSES: continue
                anc_counts: dict[str, int] = defaultdict(int)
                for sym in resolved:
                    seen = {a for a in context.ancestor_symbols(sym) if a != sym and a in context.classes_by_symbol} | {DeclaredFamily.__name__ for rb in context.classes_by_symbol[sym].declared_base_names if rb.rsplit('.', 1)[-1] == DeclaredFamily.__name__}
                    for a in seen: anc_counts[a] += 1
                if not (shared := sorted(((cnt, a) for a, cnt in anc_counts.items() if cnt >= _MIN_SUITCASE_CLASSES), key=lambda r: (-r[0], r[1]))): continue
                top_anc = shared[0][1]
                shared_root = top_decl.qualname if (top_decl := context.classes_by_symbol.get(top_anc)) else top_anc
                listed = ', '.join((f'`{context.classes_by_symbol[s].simple_name}`' for s in resolved[:6])) + (f' (+{len(resolved) - 6} more)' if len(resolved) > 6 else '')
                findings.append(self.build_finding(f'`{site.symbol}` pins {len(resolved)} `{shared_root}` subclasses in `_ = ({listed})` to keep registration imports alive (MEMB-1, edit locations >= 2); have `{shared_root}` own subclass module discovery and delete the `_ = (...)` suitcase.', (SourceLocation(site.file_path, site.lineno, site.symbol),)))
        return findings
class FlatModulePackageDestinationDetector(ImpureFocusedCompactProjectionMixin, PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, RefactorConcept, CompactModuleProjectionDetectorMixin[CompactModuleClassProjection]):
    stage_proof = OperationCertifiedStages
    module_projection_family = CompactModuleClassProjectionFamily
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not config.package_destination_tables or not (target_paths := frozenset((module.file_path for module in modules if includes_path(module.path)))): return []
        table = DestinationTable.from_texts(config.package_destination_tables)
        return [self.build_finding(f'`{destination.source_path}` belongs in `{destination.destination_path}`, the package its destination table declares.', (SourceLocation(destination.source_path, 1, '<module>'),), metrics=destination.metrics()) for destination in table.destinations(table.module_headers(tuple(modules), lambda mods: CompactModuleClassHeader.from_modules(tuple(mods)))) if destination.source_path in target_paths]
    @classmethod
    def prebuild_in_memory_shared_context(cls, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: MutableMapping[Hashable, object], config: DetectorConfig) -> None: pass
    def detect_with_prepared_projections(self, modules: ParsedModuleSet, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: Mapping[Hashable, object], config: DetectorConfig) -> list[RefactorFinding]: return self.detect(modules, config)
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        projections = DestinationTable.from_texts(config.package_destination_tables).module_headers(tuple(modules), type(self).compact_module_projections)
        return [self.build_finding(f'`{destination.source_path}` belongs in `{destination.destination_path}`, the package its destination table declares.', (SourceLocation(destination.source_path, 1, '<module>'),), metrics=destination.metrics()) for destination in DestinationTable.from_texts(config.package_destination_tables).destinations(projections)]
    @classmethod
    def scan_policy(cls, policy: PythonSourcePathPolicy, roots: tuple[Path, ...], config: DetectorConfig) -> PythonSourcePathPolicy: return DestinationTable.from_texts(config.package_destination_tables).scan_domain(policy, roots)
    missing_context_reason: ClassVar[str] = 'a package move needs source context and its destination metrics'
    min_evidence_count = 1
    missing_evidence_reason = 'a package move needs source context and its destination metrics'
    required_metrics_type = PackageDestinationMetrics
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        metrics = finding.metrics
        if (source_path := finding.evidence[0].file_path) not in (layers := ClusterLayers(context, metrics.cluster_paths, metrics.cluster_destination_paths, metrics.cluster_merge_source_paths)).present_paths:
            return self.rejected_evaluation(f'{source_path!r} is already gone', (NeededInput.PROOF,))
        if layers.mutual_imports:
            return self.rejected_evaluation('; '.join((f'{left} and {right} import each other' for left, right in layers.mutual_imports)) + ', so no move order keeps either importable: declare one merging into the other (`a.py` merges into `b.py`)', (NeededInput.OWNER_PICK,))
        if source_path in layers.dissolve_refusals:
            report = layers.dissolve_refusals[source_path]
            return self.rejected_evaluation(f'stays: its dissolve refused: {report.message}', report.needs)
        if source_path in layers.dissolving_paths[1:]: return self.rejected_evaluation(f"dissolves in {layers.dissolving_paths[0]}'s stage", (NeededInput.OPERATION,))
        if source_path in layers.dissolving_paths: return self.executable_evaluation(layers.dissolve_recipe())
        if (batch := layers.batch_paths) and source_path in layers.batch_refusals:
            report = layers.batch_refusals[source_path]
            return self.rejected_evaluation(f"left {batch[0]}'s batch, refused: {report.message}", report.needs)
        if batch and source_path in layers.batch_exclusions: return self.rejected_evaluation(f"left {batch[0]}'s batch: {layers.batch_exclusions[source_path]}", (NeededInput.OPERATION,))
        if batch: return self.rejected_evaluation(f"moves in {batch[0]}'s batch", (NeededInput.OPERATION,)) if source_path != batch[0] else self.executable_evaluation(layers.batch_recipe())
        if source_path in layers.top_refusals:
            report = layers.top_refusals[source_path]
            return self.rejected_evaluation(f'refused: {report.message}', report.needs)
        return self.rejected_evaluation('every flat module of the table is imported by another one that still declares names, so their imports form a cycle no move order breaks', (NeededInput.SOURCE_CHANGE,)) if layers.next_path is None else self.rejected_evaluation(f"waits for {', '.join(waits_for)}, which import it and move first" if (waits_for := layers.upper_importers(source_path)) else f'waits its turn behind {layers.next_path}', (NeededInput.OPERATION,)) if layers.next_path != source_path else self.executable_evaluation(layers.single_recipe(source_path))
    @classmethod
    def trajectory_depth(cls, target_count: int, declared: int) -> int: return max(declared, 2 * target_count)
CompactMethodSuperSite = declare_record('CompactMethodSuperSite', [('class_qualname', 'str'), ('method_name', 'str'), ('is_abstract', 'bool'), ('is_multi_parent', 'bool'), ('super_called_methods', 'frozenset[str]'), ('direct_class_calls', 'tuple[tuple[str, str], ...]'), ('called_own_helpers', 'frozenset[str]')], _bases=(RestatingSite,))
CompactMethodSuperModule = declare_record('CompactMethodSuperModule', [('sites', 'tuple[CompactMethodSuperSite, ...]')], _bases=(RestatingSiteModule,))
_SUPER_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset((ast.Name, ast.Constant, ast.Load, ast.Store, ast.Del, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass, ast.Break, ast.Continue, ast.Import, ast.ImportFrom, ast.alias, ast.arg))
def _scan_method_super_calls(func: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[frozenset[str], tuple[tuple[str, str], ...], frozenset[str]]:
    receiver = _receiver_name(func)
    func_name = func.name
    super_methods: set[str] = set()
    direct_calls: set[tuple[str, str]] = set()
    called_own_helpers: set[str] = set()
    stack: list[ast.AST] = list(func.body)
    while stack:
        if (node_type := type((node := stack.pop()))) in _SUPER_SKIP_TYPES: continue
        if node_type is ast.Call:
            match node:
                case ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr=attr_name)): super_methods.add(attr_name)
                case ast.Call(func=ast.Attribute(value=ast.Name(id=owner_name), attr=attr_name)): direct_calls.add((owner_name, attr_name))
        elif node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            if receiver and node.attr != func_name and type((value := node.value)) is ast.Name and value.id == receiver and type(node.ctx) is ast.Load: called_own_helpers.add(node.attr)
        stack.extend(ast.iter_child_nodes(node))
    return (frozenset(super_methods), tuple(sorted(direct_calls)), frozenset(called_own_helpers))
class SeveredCooperativeSuperProjectionFamily(RestatingSiteFamily[CompactMethodSuperModule]):
    item_type = CompactMethodSuperModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactMethodSuperSite]:
        if 'class ' not in parsed_module.source: return
        def _walk(stmts: Sequence[ast.stmt], class_stack: list[tuple[str, bool]]) -> Iterator[CompactMethodSuperSite]:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    class_stack.append((node.name, len(node.bases) >= 2))
                    yield from _walk(node.body, class_stack)
                    class_stack.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_stack:
                    qual = '.'.join((name for name, _ in class_stack))
                    super_methods, direct_calls, called_own_helpers = _scan_method_super_calls(node)
                    yield CompactMethodSuperSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=f'{parsed_module.module_name}.{qual}.{node.name}', group=f'{parsed_module.module_name}.{qual}', detail=(node.name,), class_qualname=qual, method_name=node.name, is_abstract=_is_abstract_method(node), is_multi_parent=class_stack[-1][1], super_called_methods=super_methods, direct_class_calls=direct_calls, called_own_helpers=called_own_helpers)
                elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): yield from _walk((child,), class_stack)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): yield from _walk(child.body, class_stack)
        yield from _walk(parsed_module.module.body, [])
def _compact_method_calls_super_or_mixin(methods: dict[str, CompactMethodSuperSite], resolvable: dict[str, CompactMethodSuperSite], start_method: str, target_method_name: str, mixin_names: frozenset[str]) -> bool:
    visited: set[str] = set()
    stack: list[str] = [start_method]
    while stack:
        if (current := stack.pop()) in visited: continue
        visited.add(current)
        if not (method_site := resolvable.get(current)): continue
        if methods.get(current) is method_site and target_method_name in method_site.super_called_methods or any((owner_name in mixin_names and attr_name == target_method_name for owner_name, attr_name in method_site.direct_class_calls)): return True
        stack.extend((helper for helper in method_site.called_own_helpers if helper in resolvable and helper not in visited))
    return False
def _find_severed_supers_from_compact(class_index: CompactClassFamilyIndex, method_modules: Sequence[CompactMethodSuperModule], candidate_symbols: frozenset[str] | None=None) -> tuple[SeveredCooperativeSuperSite, ...]:
    methods_by_symbol: dict[str, dict[str, CompactMethodSuperSite]] = defaultdict(dict)
    multi_parent_by_symbol: dict[str, bool] = {}
    for mod in method_modules:
        for site in mod.sites:
            if (sym := class_index.symbol_for(file_path=site.file_path, qualname=site.class_qualname)):
                methods_by_symbol[sym][site.method_name] = site
                multi_parent_by_symbol[sym] = site.is_multi_parent
    cooperative_methods: dict[tuple[str, str], tuple[CompactMethodSuperSite, bool]] = {}
    for sym, methods in methods_by_symbol.items():
        ancestors: tuple[str, ...] | None = None
        for method_name, method_site in methods.items():
            if method_name.startswith('__') or method_site.is_abstract or method_name not in method_site.super_called_methods: continue
            if ancestors is None: ancestors = class_index.ancestor_symbols(sym)
            cooperative_methods[sym, method_name] = (method_site, not any((method_name in (anc_methods := methods_by_symbol.get(anc, {})) and not anc_methods[method_name].is_abstract for anc in ancestors)))
    if not cooperative_methods: return ()
    coop_method_names = frozenset((name for _, name in cooperative_methods))
    sites: list[SeveredCooperativeSuperSite] = []
    for sym, methods in sorted(methods_by_symbol.items()):
        if (candidate_symbols is not None and sym not in candidate_symbols) or not any((name in coop_method_names and not m.is_abstract for name, m in methods.items())) or not (indexed_sub := class_index.class_for(sym)): continue
        is_multi_parent = multi_parent_by_symbol.get(sym, False)
        ancestors = class_index.ancestor_symbols(sym)
        ancestor_simple_names: frozenset[str] | None = None
        resolvable: dict[str, CompactMethodSuperSite] | None = None
        for method_name, method_site in sorted(methods.items()):
            if method_name not in coop_method_names or method_name.startswith('__') or method_site.is_abstract: continue
            coop_ancestors: list[tuple[CompactIndexedClass, CompactMethodSuperSite]] = []
            for anc_sym in ancestors:
                if not (entry := cooperative_methods.get((anc_sym, method_name))): continue
                mixin_site, is_pure_mixin = entry
                if (is_pure_mixin or is_multi_parent) and (indexed_mixin := class_index.class_for(anc_sym)): coop_ancestors.append((indexed_mixin, mixin_site))
            if not coop_ancestors: continue
            if ancestor_simple_names is None: ancestor_simple_names = frozenset((anc_cls.simple_name for anc_sym in ancestors if (anc_cls := class_index.class_for(anc_sym))))
            if resolvable is None: resolvable = {**{name: site for owner in reversed(ancestors) for name, site in methods_by_symbol.get(owner, {}).items()}, **methods}
            if _compact_method_calls_super_or_mixin(methods, resolvable, method_name, method_name, ancestor_simple_names): continue
            primary_mixin, primary_mixin_site = coop_ancestors[0]
            sites.append(SeveredCooperativeSuperSite(spec=SeveredCooperativeSuperSpec(file_path=indexed_sub.file_path, line=method_site.lineno, subclass_qualname=indexed_sub.qualname, method_name=method_name, mixin_qualname=primary_mixin.qualname), mixin_file_path=primary_mixin.file_path, mixin_method_line=primary_mixin_site.lineno))
    sites.sort(key=lambda s: (s.spec.file_path, s.spec.line, s.spec.method_name))
    return tuple(sites)
class SeveredCooperativeSuperDetector(SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        if not (target_symbols := frozenset((sym for sym, indexed in class_index.classes_by_symbol.items() if indexed.file_path in scope_context.target_file_paths))): return {}
        candidate_subs = set(target_symbols) | {desc for sym in target_symbols for desc in class_index.descendant_symbols(sym)}
        return {} if not (ancestor_symbols := {anc for sub in candidate_subs for anc in class_index.ancestor_symbols(sub)}) else {SeveredCooperativeSuperProjectionFamily: scope_context.module_names_for_symbols(candidate_subs | ancestor_symbols)}
    module_projection_families = (SeveredCooperativeSuperProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.SEVERED_COOPERATIVE_SUPER, 'Subclass override severs inherited cooperative mixin `super()` chain (IMPL-12)', 'A class inherits a pure cooperative capability mixin whose method chains through `super()`, yet overrides that method without invoking `super()` (directly or through a helper) or delegating to the mixin — silently turning the inherited mixin method into dead code in C3 MRO.', 'restore cooperative `super()` chaining or move the subclass specialization to a dedicated hook', 'concrete subclass overriding a method implemented by an inherited cooperative MI mixin without reaching `super()`', (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(f'`{site.spec.subclass_qualname}.{site.spec.method_name}` overrides `{site.spec.method_name}` without calling `super().{site.spec.method_name}()` or `{site.spec.mixin_qualname}.{site.spec.method_name}()`, silently severing inherited cooperative mixin `{site.spec.mixin_qualname}` from C3 MRO (IMPL-12).', (SourceLocation(site.spec.file_path, site.spec.line, f'{site.spec.subclass_qualname}.{site.spec.method_name}'), SourceLocation(site.mixin_file_path, site.mixin_method_line, f'{site.spec.mixin_qualname}.{site.spec.method_name}'))) for site in _find_severed_supers_from_compact(CompactClassFamilyIndex.require(context), SeveredCooperativeSuperProjectionFamily.modules_in(projections_by_family))]
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return FindingRecipeActionKey.from_finding_file_subjects(finding, (((primary := finding.evidence[0]).file_path, f'{primary.symbol}@{primary.line}'),))
    missing_context_reason: ClassVar[str] = 'restoring cooperative super() requires subclass and mixin evidence locations'
    min_evidence_count = 2
    missing_evidence_reason = 'restoring cooperative super() requires subclass and mixin evidence locations'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if '.' not in (sub_loc := finding.evidence[0]).symbol or '.' not in (mixin_loc := finding.evidence[1]).symbol: return self.rejected_evaluation('evidence symbols must name `Class.method` for subclass and mixin', (NeededInput.PROOF,))
        subclass_qualname, method_name = sub_loc.symbol.rsplit('.', 1)
        mixin_qualname, _ = mixin_loc.symbol.rsplit('.', 1)
        snapshot = context.execution_snapshot()
        try:
            sub_resolved = context.resolve_source_paths((sub_loc.file_path,))
            mixin_resolved = context.resolve_source_paths((mixin_loc.file_path,))
        except ValueError: return self.rejected_evaluation('source paths for subclass or mixin could not be resolved', (NeededInput.PROOF,))
        if len(sub_resolved) != 1 or len(mixin_resolved) != 1: return self.rejected_evaluation('source paths did not resolve uniquely', (NeededInput.PROOF,))
        mixin_target = SourceRewriteTarget.for_symbol(next(iter(mixin_resolved)), mixin_qualname)
        operation = RestoreCooperativeSuperOperation(target=mixin_target, site=SeveredCooperativeSuperSpec(file_path=next(iter(sub_resolved)), line=sub_loc.line, subclass_qualname=subclass_qualname, method_name=method_name, mixin_qualname=mixin_qualname))
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=f'Restore cooperative `super().{method_name}()` in `{subclass_qualname}` to preserve `{mixin_qualname}` in C3 MRO.').with_authority_claim(ast_target_authority_claim_from_target(ResolvedClassTarget.from_rewrite_target(snapshot, mixin_target), authority_kind=SemanticAuthorityKind.CLASS_FAMILY)).with_proved_operation(operation, snapshot))
CompactTypeErasedParamSite = declare_record('CompactTypeErasedParamSite', [('module_name', 'str'), ('param_name', 'str'), ('annotation_name', 'str'), ('assert_line', 'int'), ('asserted_type_source', 'str')], _bases=(RestatingSite,))
CompactTypeErasedParamModule = declare_record('CompactTypeErasedParamModule', [('sites', 'tuple[CompactTypeErasedParamSite, ...]')], _bases=(RestatingSiteModule,))
class TypeErasedParameterProjectionFamily(RestatingSiteFamily[CompactTypeErasedParamModule]):
    item_type = CompactTypeErasedParamModule
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactTypeErasedParamSite]:
        if 'assert' not in (source := parsed_module.source) or 'isinstance' not in source: return
        def _walk(stmts: Sequence[ast.stmt], prefix: list[str]) -> Iterator[CompactTypeErasedParamSite]:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    prefix.append(node.name)
                    yield from _walk(node.body, prefix)
                    prefix.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    func_symbol = f"{''.join((f'{p}.' for p in prefix))}{node.name}"
                    if not _is_dunder_name(node.name) and (erased := _function_erased_parameters(node)):
                        for param_arg, assert_stmt, class_expr in _leading_narrowing_asserts(node, erased):
                            if (ann := param_arg.annotation) is None: continue
                            expr_source = ast.unparse(class_expr)
                            yield CompactTypeErasedParamSite(file_path=parsed_module.file_path, lineno=ann.lineno, symbol=f'{func_symbol}.{param_arg.arg}', group=func_symbol, detail=(param_arg.arg, expr_source), module_name=parsed_module.module_name, param_name=param_arg.arg, annotation_name=ann.id if isinstance(ann, ast.Name) else 'object', assert_line=assert_stmt.lineno, asserted_type_source=expr_source)
                    prefix.append(node.name)
                    yield from _walk(node.body, prefix)
                    prefix.pop()
                elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): yield from _walk((child,), prefix)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): yield from _walk(child.body, prefix)
        yield from _walk(parsed_module.module.body, [])
class TypeErasedParameterDetector(FindingEvidenceActionKeysMixin, PrewarmTypeCheckerMixin, SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    module_projection_families = (TypeErasedParameterProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.TYPE_ERASED_PARAMETER, 'Parameter erases its nominal type to object/Any then narrows with assert isinstance (BOUND-1)', 'Declaring a parameter as `object` or `Any` and immediately asserting `isinstance(param, OwnClass)` hides the real contract from callers and static analysis.', 'a parameter annotated directly with its declared nominal class and no narrowing assert', 'non-dunder, non-override function parameter annotated `object`/`Any` narrowed at entry by `assert isinstance(..., OwnClass)`', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.BRANCH_DISPATCH,))
    def _findings_from_param_modules(self, param_modules: Sequence[CompactTypeErasedParamModule], class_projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> list[RefactorFinding]:
        if not any((mod.sites for mod in param_modules)): return []
        class_resolver = CompactClassReferenceResolver.from_index(class_projections, class_index)
        return [self.build_finding(f'`{site.group}` erases parameter `{site.param_name}: {site.annotation_name}` and narrows it with `assert isinstance(..., {site.asserted_type_source})` (`{resolved}`, BOUND-1); declare the nominal type on the signature.', (SourceLocation(site.file_path, site.lineno, site.symbol), SourceLocation(site.file_path, site.assert_line, site.group))) for mod in param_modules for site in mod.sites if (resolved := class_resolver.symbol_for(module_name=site.module_name, reference_parts=tuple(site.asserted_type_source.split('.')))) and resolved in class_index.classes_by_symbol]
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        param_modules = TypeErasedParameterProjectionFamily.modules_in(projections_by_family)
        return [] if not any((mod.sites for mod in param_modules)) else self._findings_from_param_modules(param_modules, CompactModuleClassProjectionFamily.modules_in(projections_by_family), CompactClassFamilyIndex.require(context))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := [module for module in modules if includes_path(module.path)]): return []
        param_modules = tuple((projection for module in target_modules for projection in collect_family_items(module, TypeErasedParameterProjectionFamily)))
        return [] if not any((mod.sites for mod in param_modules)) else self._normalize_findings(self._findings_from_param_modules(param_modules, tuple((projection for module in target_modules for projection in collect_family_items(module, CompactModuleClassProjectionFamily))), CompactClassFamilyIndex.from_modules(tuple(modules))), config)
    missing_context_reason: ClassVar[str] = 'type-erased parameter synthesis needs source context and signature/assert locations'
    min_evidence_count = 2
    missing_evidence_reason = 'type-erased parameter synthesis needs source context and signature/assert locations'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        param_loc, assert_loc = (finding.evidence[0], finding.evidence[1])
        file_path, param_name = (param_loc.file_path, param_loc.symbol.rsplit('.', 1)[-1])
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(file_path, param_loc.line, assert_loc.line)
        target = SourceRewriteTarget(target_id=enclosing.target_id) if enclosing is not None else SourceRewriteTarget(file_path=file_path)
        proof = TightenTypeErasedParameterProof.proved(snapshot, target, param_name, assert_loc.line)
        operation = TightenTypeErasedParameterOperation(target=target, param_name=param_name, assert_line=assert_loc.line)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=proof.rationale()).with_proved_operation(operation, snapshot))
