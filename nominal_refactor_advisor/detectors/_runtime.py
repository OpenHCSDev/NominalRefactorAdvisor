from __future__ import annotations
import ast
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from inspect import Signature, signature
from itertools import combinations
from pathlib import Path
from typing import ClassVar, Self, TypeVar, cast
from tree_sitter import Node
from nominal_refactor_advisor.ast_field_decoders import exception_types, import_modules
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import LITERAL_DISPATCH_CASE_MATCHER, CollectedFamily, CollectedFamilyCacheContext, CollectedFamilyDemand, ParsedModule, ParsedModuleFact, ParsedModuleSet, SourceModule, _builder_call_shape, _walk_nodes, collect_family_items, statements_without_docstring, walk_function_body_nodes
from nominal_refactor_advisor.builtin_calls import BuiltinCall, BuiltinCallName
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, CompactModuleClassHeader, CompactModuleClassProjection, CompactModuleClassProjectionFamily, CompactRepositoryPublicExposureIndex, LatentRosterMatch, LatentRosterObservation, ModuleNominalBindingAuthority, ModuleNominalBindingSnapshot, build_compact_class_family_index, nominal_reference_root
from nominal_refactor_advisor.codemod import ForeignAdapterBindChainConcept, ForeignFamilyRoutingConcept, StaticProjectionAdapterConcept
from nominal_refactor_advisor.codemod_foreign_adapter_source import ForeignAdapterBindChainModuleFamily
from nominal_refactor_advisor.codemod_foreign_family_source import ForeignFamilyFilterModuleFamily
from nominal_refactor_advisor.codemod_module_declarations import SourceTopLevelDeclarationIndex
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_static_projection_source import StaticProjectionCallModuleFamily
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declaration_dependencies import ModuleLexicalDependencyProjection
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactClassProjectionContextCandidateDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactModuleProjectionDetectorMixin, CompactMultiProjectionCandidateDetector, CompactProjectionGroups, ConcreteConfigFieldProbeCandidate, ConfiguredModuleCollectorCandidateDetector, DetectorConfig, FocusedCompactScopeContext, IssueDetector, LatentImplementationRosterCandidate, LineWitnessCandidate, ManualConcreteSubclassRosterCandidate, ModuleBuilderCallShapes, ModuleCollectorCandidateDetector, PerModuleIssueDetector, PredicateSelectedConcreteFamilyCandidate, RequireAnyTargetProjectionMixin, SemanticMirrorIssueDetector, SsotAuthorityBoundaryDetector, _module_builder_call_shapes, _typed_family_items, _zipped_evidence, certified_spec, finding_spec_template, high_confidence_certified_spec, high_confidence_spec
from nominal_refactor_advisor.detectors._helpers import _concrete_config_field_probe_candidates, _guarded_wrapper_spec_pairs
from nominal_refactor_advisor.detectors._substrate_support import _constant_string
from nominal_refactor_advisor.enum_keyed_query import EnumKeyedDerivedMapFacadeComponent, EnumKeyedDerivedMapFacadeModuleProjectionFamily
from nominal_refactor_advisor.exact_method_authority import ParallelMirroredLeafFamilyComponent, ParallelMirroredLeafFamilyComponentBuilder
from nominal_refactor_advisor.foreign_family import AssignmentStatement, ForeignFamily
from nominal_refactor_advisor.installed_owners import RegistrationOwners
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.lexical_scopes import LexicalNameResolution
from nominal_refactor_advisor.models import ConstructorOwnedMappingMetrics, DispatchCountMetrics, HierarchyCandidateMetrics, MappingMetrics, RefactorFinding, RegistrationMetrics
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_families import NumericLiteralDispatchObservationFamily, RegistrationShapeFamily, ShapeFamily
from nominal_refactor_advisor.observation_shapes import BuilderCallShape, ForeignFamilySiteModule, ForeignFamilySiteShape, LiteralDispatchObservation, RegistrationShape, StaticProjectionSiteShape
from nominal_refactor_advisor.owner_candidates import OwnerCandidate, ranked
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.autoregister import ManualClassRegistrationFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.dispatch_polymorphism import LiteralDispatchFindingRecipeSynthesizer, LiteralDispatchLeadRecipeSynthesizer
from nominal_refactor_advisor.refactors.enum_switch_push import evaluate_enum_switch_finding
from nominal_refactor_advisor.refactors.finding_recipes import DescentFindingRecipeSynthesizer, FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, KeyedMirrorFindingRecipeSynthesizer, ParallelMirroredLeafFamilyFindingRecipeSynthesizer, SemanticMirrorFindingRecipeEvaluator, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.function_operations import FoldAdapterBindChainOperation, ProjectStaticCallsToAdapterOperation, RouteForeignFamilyFilterOperation
from nominal_refactor_advisor.refactors.hand_rolled_registration import HandRolledRegistrationFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.latent_roster import DeriveLatentImplementationRosterOperation, LatentRosterDerivationProof, concrete_descendants_of, is_effectively_abstract_class
from nominal_refactor_advisor.refactors.projection_descent import TypedMirror
from nominal_refactor_advisor.refactors.repeated_builder import RepeatedBuilderCallFindingRecipeSynthesizer
from nominal_refactor_advisor.registration_facets import CompactManualSubclassRosterRoot
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.semantic_identity import SemanticRoleIdentityToken, inheritance_identity_attribute_projection_common_names, semantic_identifier_token_projection_project
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.type_keyed_behavior import TypeKeyedBehaviorProjectionComponent, TypeKeyedBehaviorProjectionComponentBuilder

class RegexPatternOperation(StrEnum):
    COMPILE = (re.compile,)
    FINDALL = (re.findall,)
    FINDITER = (re.finditer,)
    SEARCH = (re.search,)
    MATCH = (re.match,)
    FULLMATCH = (re.fullmatch,)
    SPLIT = (re.split,)
    SUB = (re.sub,)
    SUBN = (re.subn,)
    function: Callable[..., object]

    def __new__(cls, function: Callable[..., object]) -> RegexPatternOperation:
        value = f'{function.__module__}.{function.__qualname__}'
        member = str.__new__(cls, value)
        member._value_ = value
        member.function = function
        return member

    @cached_property
    def call_signature(self) -> Signature:
        return signature(self.function)

    @classmethod
    def for_qualified_name(cls, name: str | None) -> RegexPatternOperation | None:
        return next((op for op in cls if op.value == name), None)

    def pattern_literal(self, call: ast.Call) -> str | None:
        if any((isinstance(a, ast.Starred) for a in call.args)) or CallKeywords.of(call.keywords).splats or len({k.arg for k in call.keywords}) != len(call.keywords): return None
        try: bound = self.call_signature.bind(*call.args, **{k.arg: k.value for k in call.keywords})
        except TypeError: return None
        expr = bound.arguments[next(iter(self.call_signature.parameters))]
        return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None
RepeatedLocalRegexBundleCandidate = declare_record('RepeatedLocalRegexBundleCandidate', [('owner_name', 'str'), ('function_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('regex_literals', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': ConstantProperty[str]('repeated local regex bundle'), 'evidence_locations': property(lambda self: _zipped_evidence(self.file_path, self.line_numbers, self.function_names))})

@dataclass(frozen=True)
class RegexBundleModuleProjection(ParsedModuleFact):
    module: ParsedModule

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        return cls(parsed_module)

    @cached_property
    def external_reference_ids(self) -> frozenset[int]:
        return frozenset((id(s.reference) for s in ModuleLexicalDependencyProjection.from_module(self.module.module).direct_name_surfaces if s.resolution is LexicalNameResolution.EXTERNAL))

    @cached_property
    def stable_binding_names(self) -> frozenset[str]:
        return frozenset((n for n, stmts in self.module.fact(SourceTopLevelDeclarationIndex).binding_statements_by_name.items() if len(stmts) == 1))

    @cached_property
    def module_bindings(self) -> ModuleNominalBindingSnapshot:
        return ModuleNominalBindingAuthority(self.module).snapshot_before()

    @cached_property
    def regex_binding_names(self) -> frozenset[str]:
        origins = frozenset((o for op in RegexPatternOperation for o in (op.function.__module__, op.value)))
        return frozenset((n for n, b in self.module_bindings.bindings_by_name.items() if b.qualified_name in origins))

    def pattern_literal(self, call: ast.Call) -> str | None:
        if (root := nominal_reference_root(call.func)) is None or root.id not in self.regex_binding_names or root.id not in self.stable_binding_names or (id(root) not in self.external_reference_ids): return None
        if (parts := ExpressionReference.decoded(call.func).attribute_chain) is None: return None
        op = RegexPatternOperation.for_qualified_name(self.module_bindings.reference_for(parts).qualified_name)
        return None if op is None else op.pattern_literal(call)

    def literals_for(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, int]:
        literals: dict[str, int] = {}
        for node in walk_function_body_nodes(function.body):
            if isinstance(node, ast.Call) and (lit := self.pattern_literal(node)) is not None and (len(lit) >= 12) and any((t in lit for t in ('\\', '[', '(', '{', '^', '$'))) and (sum((c.isalpha() for c in lit)) >= 3): literals.setdefault(lit, node.lineno)
        return literals

    @classmethod
    def collect(cls, module: ParsedModule, config: DetectorConfig) -> tuple[RepeatedLocalRegexBundleCandidate, ...]:
        if not (proj := module.fact(cls)).regex_binding_names: return ()
        grouped: dict[str, list[tuple[str, dict[str, int]]]] = defaultdict(list)
        for qualname, fn in module.syntax_index.named_functions:
            if (lits := proj.literals_for(fn)): grouped[qualname.rpartition('.')[0] or '<module>'].append((qualname, lits))
        cands = []
        for owner, bundles in grouped.items():
            for (l_name, l_lits), (r_name, r_lits) in combinations(bundles, 2):
                if len((shared := sorted_tuple(l_lits.keys() & r_lits.keys()))) < config.min_repeated_local_regex_literals: continue
                lines = (min((l_lits[p] for p in shared)), min((r_lits[p] for p in shared)))
                cands.append(RepeatedLocalRegexBundleCandidate(file_path=module.file_path, line=min(lines), owner_name=owner, function_names=(l_name, r_name), regex_literals=shared, line_numbers=lines))
        return sorted_tuple(cands, key=lambda c: (c.file_path, c.line, c.function_names, c.regex_literals))
RepeatedLocalRegexBundleDetector = declare_member('RepeatedLocalRegexBundleDetector', (ConfiguredModuleCollectorCandidateDetector[RepeatedLocalRegexBundleCandidate],), candidate_collector=RegexBundleModuleProjection.collect, finding_spec=high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Sibling functions repeat regex patterns', 'Calls to imported standard-library regex declarations repeat substantial pattern literals. These sites provide evidence for consolidating syntax; the shared semantic owner remains a practitioner decision.', 'one declared owner for pattern syntax that is intended to change together', 'lexically external calls resolve through stable module bindings to regex declarations', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.NORMALIZED_AST, ObservationTag.DATAFLOW_ROOT)), _finding_for_candidate=lambda self, c: self.build_finding(f"{c.file_path} repeats {len(c.regex_literals)} regex pattern literals across {', '.join(c.function_names)}.", c.evidence_locations, metrics=MappingMetrics.from_field_names(mapping_site_count=len(c.function_names), mapping_name='repeated regex patterns', field_names=c.regex_literals, source_name=c.owner_name, identity_field_names=())))

def _literal_dispatch_findings(detector: IssueDetector, module: ParsedModule, config: DetectorConfig, observation_family: type[CollectedFamily[LiteralDispatchObservation]], *, case_summary_label: str, relation_case_label: str) -> list[RefactorFinding]: return [detector.build_finding(f'{module.path} dispatches on `{obs.dispatch_axis_expression}` through {case_summary_label} {obs.literal_cases}.', (SourceLocation(obs.file_path, obs.line, obs.symbol),), relation_context=f'same observed axis `{obs.dispatch_axis_expression}` is split across {relation_case_label} {obs.literal_cases}', metrics=DispatchCountMetrics.from_literal_family(obs.dispatch_axis_expression, obs.literal_cases)) for obs in _typed_family_items(module, observation_family, LiteralDispatchObservation) if len(obs.literal_cases) >= config.min_string_cases]
_FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS = frozenset({'artifact', 'default', 'formal', 'kernel', 'lean', 'manifest', 'policy', 'profile', 'schema', 'theorem'})
_FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS = 3
_FORMAL_BOUNDARY_STRING_ID_TOKENS = frozenset((*SemanticRoleIdentityToken.pluralized_string_identifier_values(), 'field', 'fields', 'source', 'sources'))
_FORMAL_BOUNDARY_EXTERNAL_FILE_SUFFIXES = frozenset({'.json', '.lean', '.toml', '.yaml', '.yml'})
_FORMAL_BOUNDARY_EXTERNAL_PATH_HINT_TOKENS = frozenset({'artifact', 'bundle', 'formal', 'kernel', 'lean', 'manifest', 'policy', 'profile', 'schema', 'theorem'})
_FORMAL_BOUNDARY_EXTERNAL_IGNORED_DIR_NAMES = frozenset({'.git', '.mypy_cache', '.pytest_cache', '.pytest-tmp', '.ruff_cache', '.venv', '__pycache__', 'benchmark_results', 'build', 'diagnostics', 'dist', 'htmlcov', 'node_modules', 'site-packages', 'venv'})
_FORMAL_BOUNDARY_EXTERNAL_MAX_BYTES = 32 * 1024 * 1024
_FORMAL_BOUNDARY_EXTERNAL_MAX_FILES = 256
_GENERATED_BOUNDARY_TOKENS = frozenset({'autogen', 'autogenerated', 'generated'})
FormalBoundaryPythonStringConstant = declare_record('FormalBoundaryPythonStringConstant', [('target_name', 'str'), ('value', 'str'), ('line', 'int'), ('file_path', 'str')])

def _formal_target_names(target: ast.AST) -> tuple[str, ...]:
    return (target.id,) if isinstance(target, ast.Name) else tuple((e.id for e in target.elts if isinstance(e, ast.Name))) if isinstance(target, (ast.Tuple, ast.List)) else ()

def _is_registry_constant(target_name: str, value: str) -> bool:
    tokens = frozenset((*semantic_identifier_token_projection_project(target_name), *semantic_identifier_token_projection_project(value)))
    return bool(tokens & _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS) and bool(tokens & _FORMAL_BOUNDARY_STRING_ID_TOKENS)

def _constants_from_statements(file_path: str, statements: Sequence[ast.stmt]) -> tuple[FormalBoundaryPythonStringConstant, ...]:
    out: list[FormalBoundaryPythonStringConstant] = []
    for stmt in statements:
        if (assign := AssignmentStatement.decoded(stmt)) is None or assign.value is None or (val := _constant_string(assign.value)) is None: continue
        for target in assign.targets: out.extend((FormalBoundaryPythonStringConstant(target_name=tn, value=val, line=stmt.lineno, file_path=file_path) for tn in _formal_target_names(target) if _is_registry_constant(tn, val)))
    return tuple(out)

def _is_registry_call(node: ast.Call) -> bool:
    cname = ast.unparse(node.func).lower()
    return any((t in cname for t in _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS))

def _call_consumes_constant(node: ast.Call, constant_names: frozenset[str]) -> bool:
    return any((isinstance(ch, ast.Name) and ch.id in constant_names for ch in _walk_nodes(node)))

def _module_formal_constants(module: ParsedModule) -> list[FormalBoundaryPythonStringConstant]:
    consts = _constants_from_statements(module.file_path, tuple((s for s in module.module.body if isinstance(s, (ast.Assign, ast.AnnAssign)))))
    if not consts: return []
    cnames = frozenset((c.target_name for c in consts))
    return list(consts) if any((isinstance(n, ast.Call) and _is_registry_call(n) and _call_consumes_constant(n, cnames) for n in _walk_nodes(module.module))) else []

def _source_formal_constants(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> list[FormalBoundaryPythonStringConstant] | None:
    if not syntax_index.is_complete: return None
    try:
        stmts = tuple((syntax_index.statement_for(n) for n in syntax_index.top_level_assignment_statements() if (low := syntax_index.source_for(n).decode('utf-8').lower()) and any((t in low for t in _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS)) and any((t in low for t in _FORMAL_BOUNDARY_STRING_ID_TOKENS))))
        if not (consts := _constants_from_statements(source_module.file_path, stmts)): return []
        cnames = frozenset((c.target_name for c in consts))
        for call_node in sorted(syntax_index.common_captures().calls, key=lambda n: (n.start_byte, -n.end_byte)):
            if (fn := call_node.child_by_field_name('function')) is None: continue
            fn_src = syntax_index.source_for(fn).decode('utf-8').lower()
            if not any((t in fn_src for t in _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS)): continue
            if not isinstance((expr := syntax_index.expression_for(call_node)), ast.Call): return None
            if _is_registry_call(expr) and _call_consumes_constant(expr, cnames): return list(consts)
        return []
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError): return None
FormalBoundaryPythonStringConstantFamily = declare_member('FormalBoundaryPythonStringConstantFamily', (CollectedFamily[FormalBoundaryPythonStringConstant],), item_type=FormalBoundaryPythonStringConstant, report_presence_predicate=staticmethod(lambda items, config: bool(items)), source_collector=staticmethod(_source_formal_constants), collect=classmethod(lambda cls, parsed_module: _module_formal_constants(parsed_module)))

def _formal_boundary_scan_root(file_paths: Sequence[str]) -> Path | None:
    if not file_paths: return None
    cur = Path(os.path.commonpath(tuple((str(Path(p).resolve()) for p in file_paths))))
    if cur.is_file(): cur = cur.parent
    temp_root = Path(tempfile.gettempdir()).resolve()
    for cand in (cur, *cur.parents):
        if cand.resolve() != temp_root and ((cand / '.git').exists() or (cand / 'pyproject.toml').exists()): return cand
    return cur.parent if cur.parent != cur else cur

def _formal_boundary_external_file_paths(root: Path) -> tuple[Path, ...]:
    paths: list[Path] = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted((d for d in dirnames if d not in _FORMAL_BOUNDARY_EXTERNAL_IGNORED_DIR_NAMES and (not d.startswith(('.', 'benchmark_results'))) and (not d.endswith(('.egg-info', '.dist-info')))))
        dpath = Path(directory)
        for fname in sorted(filenames):
            if (path := (dpath / fname)).suffix not in _FORMAL_BOUNDARY_EXTERNAL_FILE_SUFFIXES: continue
            if not frozenset((t for part in path.with_suffix('').parts for t in semantic_identifier_token_projection_project(part))) & _FORMAL_BOUNDARY_EXTERNAL_PATH_HINT_TOKENS: continue
            try:
                if path.stat().st_size > _FORMAL_BOUNDARY_EXTERNAL_MAX_BYTES: continue
            except OSError: continue
            paths.append(path)
            if len(paths) >= _FORMAL_BOUNDARY_EXTERNAL_MAX_FILES: return tuple(paths)
    return tuple(paths)

def _formal_boundary_external_sites(path: Path, values: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    if not values: return ()
    pattern = re.compile('|'.join((re.escape(v) for v in sorted(values, key=lambda v: (-len(v), v)))))
    sites: list[tuple[str, int]] = []
    try:
        with path.open(encoding='utf-8', errors='ignore') as src:
            for lno, line in enumerate(src, start=1): sites.extend(((m.group(0), lno) for m in pattern.finditer(line)))
    except OSError: return ()
    return tuple(sites)

def _finding_for_external_path(detector: IssueDetector, by_value: Mapping[str, list[FormalBoundaryPythonStringConstant]], values: tuple[str, ...], path: Path) -> RefactorFinding | None:
    ext_lines: dict[str, int] = {}
    for val, lno in _formal_boundary_external_sites(path, values): ext_lines.setdefault(val, lno)
    shared = tuple(sorted(ext_lines.keys() & by_value.keys()))
    if len(shared) < _FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS: return None
    proj_ev = tuple((SourceLocation((c := by_value[v][0]).file_path, c.line, c.target_name) for v in shared[:6]))
    auth_ev = tuple((SourceLocation(str(path), ext_lines[v], v) for v in shared[:6]))
    return detector.build_finding(f"`{path}` and Python runtime code mirror {len(shared)} formal-boundary string ids ({', '.join(shared[:6])}).", proj_ev + auth_ev, projection_evidence=proj_ev[0], authority_evidence=auth_ev[0], metrics=MappingMetrics.from_field_names(mapping_site_count=2, field_names=shared, mapping_name='formal_boundary_external_string_registry', source_name=str(path)))

class FormalBoundaryExternalStringRegistryMirrorDetector(RequireAnyTargetProjectionMixin, CompactModuleProjectionDetectorMixin[FormalBoundaryPythonStringConstant], SemanticMirrorIssueDetector, SemanticMirrorFindingRecipeEvaluator):
    module_projection_family = FormalBoundaryPythonStringConstantFamily
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Formal-boundary string registries should not be mirrored across sources', 'When Python runtime modules and external Lean/formal policy artifacts declare the same proof-relevant string ids, the runtime has a second source of truth. The Python side should consume a generated/typed authority derived from the formal artifact instead of copying the registry values.', 'formal-boundary string ids have one generated authority shared by runtime and formal artifacts', 'Python and external formal artifacts mirror the same string-id registry', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.KEYWORD_MAPPING, ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT))

    def _findings_from_compact_projections(self, projections: Sequence[FormalBoundaryPythonStringConstant], config: DetectorConfig) -> list[RefactorFinding]:
        if len(projections) < _FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS or (root := _formal_boundary_scan_root(tuple((c.file_path for c in projections)))) is None or (not (ext_paths := _formal_boundary_external_file_paths(root))): return []
        by_val: dict[str, list[FormalBoundaryPythonStringConstant]] = defaultdict(list)
        for c in projections: by_val[c.value].append(c)
        vals = tuple(sorted(by_val))
        return [f for p in ext_paths if (f := _finding_for_external_path(self, by_val, vals, p)) is not None]

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        target_consts = tuple((c for m in modules if includes_path(m.path) for c in collect_family_items(m, FormalBoundaryPythonStringConstantFamily)))
        if not target_consts or (root := _formal_boundary_scan_root(tuple((m.file_path for m in modules)))) is None or (not (ext_paths := _formal_boundary_external_file_paths(root))): return []
        tvals = tuple(sorted({c.value for c in target_consts}))
        matching_ext = tuple((p for p in ext_paths if _formal_boundary_external_sites(p, tvals)))
        all_consts = tuple((c for m in modules for c in collect_family_items(m, FormalBoundaryPythonStringConstantFamily))) if matching_ext else ()
        if len(all_consts) < _FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS: return []
        by_val: dict[str, list[FormalBoundaryPythonStringConstant]] = defaultdict(list)
        for c in all_consts: by_val[c.value].append(c)
        vals = tuple(sorted(by_val))
        return self._normalize_findings([f for p in matching_ext if (f := _finding_for_external_path(self, by_val, vals, p)) is not None and any((includes_path(Path(loc.file_path)) for loc in f.evidence))], config)
GeneratedBoundarySemanticConstantSite = declare_record('GeneratedBoundarySemanticConstantSite', [('generated_boundary', 'bool')], _bases=(FormalBoundaryPythonStringConstant,), namespace={'key': property(lambda self: (self.target_name, self.value)), 'source_location': lambda self: SourceLocation(self.file_path, self.line, self.target_name)})

def _source_is_generated_boundary(module_name: str, path: Path, source: str) -> bool:
    if frozenset((t for part in (*module_name.split('.'), path.stem) for t in semantic_identifier_token_projection_project(part))) & _GENERATED_BOUNDARY_TOKENS: return True
    return any((line.lstrip().startswith('#') and bool(frozenset(semantic_identifier_token_projection_project(line)) & _GENERATED_BOUNDARY_TOKENS) for line in source.splitlines()[:8]))

def _generated_sites_from_statements(file_path: str, statements: Sequence[ast.stmt], generated_boundary: bool) -> list[GeneratedBoundarySemanticConstantSite]:
    out: list[GeneratedBoundarySemanticConstantSite] = []
    for stmt in statements:
        if (assign := AssignmentStatement.decoded(stmt)) is None or assign.value is None or (val := _constant_string(assign.value)) is None: continue
        out.extend((GeneratedBoundarySemanticConstantSite(file_path=file_path, target_name=t.id, value=val, line=stmt.lineno, generated_boundary=generated_boundary) for t in assign.targets if isinstance(t, ast.Name) and t.id.isupper() and ('_' in t.id)))
    return out

def _native_assignment_has_semantic_const(syntax_index: NativePythonSyntaxIndex, statement: Node) -> bool:
    pending = list(statement.named_children)
    while pending:
        node = pending.pop()
        if node.type == 'assignment' and (t := node.child_by_field_name('left')) is not None and (t.type == 'identifier'):
            name = syntax_index.source_for(t).decode('utf-8')
            if name.isupper() and '_' in name: return True
        pending.extend(node.named_children)
    return False

def _source_generated_sites(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> list[GeneratedBoundarySemanticConstantSite] | None:
    if not syntax_index.is_complete: return None
    try:
        stmts = tuple((syntax_index.statement_for(n) for n in syntax_index.top_level_assignment_statements() if _native_assignment_has_semantic_const(syntax_index, n)))
        return _generated_sites_from_statements(source_module.file_path, stmts, _source_is_generated_boundary(source_module.module_name, source_module.path, source_module.source))
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError):
        return None

def _generated_mirror_findings(detector: IssueDetector, sites: Sequence[GeneratedBoundarySemanticConstantSite]) -> list[RefactorFinding]:
    by_key: dict[tuple[str, str], list[GeneratedBoundarySemanticConstantSite]] = defaultdict(list)
    for s in sites: by_key[s.key].append(s)
    out: list[RefactorFinding] = []
    for (tname, val), group in sorted(by_key.items()):
        gen = [s for s in group if s.generated_boundary]
        rt = [s for s in group if not s.generated_boundary]
        if not gen or not rt: continue
        auth_ev, proj_ev = (gen[0].source_location(), rt[0].source_location())
        out.append(detector.build_finding(f'`{tname}` mirrors generated semantic constant value {val!r} across generated and non-generated Python modules.', (auth_ev, proj_ev), projection_evidence=proj_ev, authority_evidence=auth_ev, metrics=MappingMetrics.from_field_names(mapping_site_count=len(group), field_names=(tname, val), mapping_name='generated_boundary_semantic_constant', source_name=tname)))
    return out
GeneratedBoundarySemanticConstantSiteFamily = declare_member('GeneratedBoundarySemanticConstantSiteFamily', (CollectedFamily[GeneratedBoundarySemanticConstantSite],), item_type=GeneratedBoundarySemanticConstantSite, report_presence_predicate=staticmethod(lambda items, config: bool(items)), source_collector=staticmethod(_source_generated_sites), collect=classmethod(lambda cls, m: _generated_sites_from_statements(m.file_path, m.module.body, _source_is_generated_boundary(m.module_name, m.path, m.source))))

class GeneratedBoundarySemanticConstantMirrorDetector(RequireAnyTargetProjectionMixin, CompactModuleProjectionDetectorMixin[GeneratedBoundarySemanticConstantSite], SemanticMirrorIssueDetector, SemanticMirrorFindingRecipeEvaluator):
    module_projection_family = GeneratedBoundarySemanticConstantSiteFamily
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Generated semantic constants should not be mirrored in runtime code', 'When generated and non-generated Python modules declare the same uppercase semantic constant with the same value, the generated artifact is no longer the only source of truth. Runtime code should depend on the generated nominal authority or catalog instead of copying the generated fact.', 'generated semantic constants are read from one generated authority', 'same semantic constant name and value is declared on both sides of the generated/runtime boundary', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.KEYWORD_MAPPING, ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT))

    def _findings_from_compact_projections(self, projections: Sequence[GeneratedBoundarySemanticConstantSite], config: DetectorConfig) -> list[RefactorFinding]:
        return _generated_mirror_findings(self, projections)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        target_sites = tuple((s for m in modules if includes_path(m.path) for s in collect_family_items(m, GeneratedBoundarySemanticConstantSiteFamily)))
        if not target_sites or (not any((s.generated_boundary for s in target_sites)) and (not any((_source_is_generated_boundary(m.module_name, m.path, m.source) for m in modules)))): return []
        tkeys = frozenset((s.key for s in target_sites))
        tnames = frozenset((s.target_name for s in target_sites))
        all_sites = [s for m in modules if includes_path(m.path) or any((n in m.source for n in tnames)) for s in collect_family_items(m, GeneratedBoundarySemanticConstantSiteFamily) if s.key in tkeys]
        return self._normalize_findings([f for f in _generated_mirror_findings(self, all_sites) if any((includes_path(Path(loc.file_path)) for loc in f.evidence))], config)
_RUNTIME_BRIDGE_NAMESPACE_NAME = 'runtime_bridge_namespace'

class RuntimeNamespaceBridgeDetector(PerModuleIssueDetector):
    finding_spec = high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Runtime namespace bridges should be replaced with explicit authorities', 'Copying another module namespace into globals, or conditionally defining names only when globals lacks them, creates a hidden compatibility layer. Split modules should import their dependencies explicitly and publish one authoritative public surface so missing names fail loudly.', 'explicit import/authority boundary with no globals namespace copying', 'module mutates globals or guards definitions through a namespace bridge', (CapabilityTag.UNIT_RATE_COHERENCE, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.KEYWORD_MAPPING, ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT))

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if BuiltinCallName.GLOBALS not in module.source and _RUNTIME_BRIDGE_NAMESPACE_NAME not in module.source: return []
        sites: list[tuple[int, str, str]] = []
        for node in _walk_nodes(module.module):
            if isinstance(node, ast.ImportFrom):
                proj = ImportBoundNameProjection(node)
                sites.extend(((int(node.lineno), proj.alias_bound_name(a), 'runtime_bridge_namespace import') for a in node.names if a.name == _RUNTIME_BRIDGE_NAMESPACE_NAME))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and (node.func.attr == 'update') and isinstance(node.func.value, ast.Call) and BuiltinCall.decoded(node.func.value).is_globals:
                if any((isinstance(a, ast.Call) and (ExpressionReference.decoded(a.func).dotted_name or '').endswith(_RUNTIME_BRIDGE_NAMESPACE_NAME) for a in node.args)): sites.append((int(node.lineno), ast.unparse(node), 'runtime_bridge_namespace globals update'))
                elif len(node.args) == 1 and (not node.keywords) and isinstance(node.args[0], (ast.Name, ast.Attribute)): sites.append((int(node.lineno), ast.unparse(node), 'globals update'))
            elif isinstance(node, ast.If) and isinstance((t := node.test), ast.Compare) and (len(t.ops) == 1) and isinstance(t.ops[0], ast.NotIn) and (len(t.comparators) == 1) and isinstance(t.comparators[0], ast.Call) and BuiltinCall.decoded(t.comparators[0]).is_globals and isinstance(t.left, ast.Constant) and isinstance(t.left.value, str): sites.append((int(node.lineno), t.left.value, 'guarded globals definition'))
        if not sites: return []
        return [self.build_finding(f"`{module.path}` has {len(sites)} runtime namespace bridge site(s): {', '.join(sorted_tuple((k for _, _, k in sites)))}.", tuple((SourceLocation(module.file_path, ln, sym) for ln, sym, _ in sites[:12])), capability_gap='no runtime namespace bridge or guarded globals definition remains')]

def _native_call_may_be_builder(syntax_index: NativePythonSyntaxIndex, call: Node) -> bool:
    if (args := call.child_by_field_name('arguments')) is None: return False
    if any((ch.type == 'keyword_argument' for ch in args.named_children)): return True
    fn = call.child_by_field_name('function')
    tname = None if fn is None else syntax_index.source_for(fn).decode('utf-8') if fn.type == 'identifier' else syntax_index.source_for(a).decode('utf-8') if fn.type == 'attribute' and (a := fn.child_by_field_name('attribute')) is not None else None
    return bool(args.named_children and tname is not None and tname.startswith(('for_', 'from_', 'with_')))

def _native_repeated_builder_call_shapes(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> list[BuilderCallShape] | None:
    if not syntax_index.is_complete: return None
    try:
        captures = syntax_index.common_captures()
        class_names = frozenset((syntax_index.declared_name(n) for n in captures.classes))
        functions = tuple(sorted(captures.functions, key=lambda n: (n.start_byte, -n.end_byte)))
        calls_by_fn: dict[Node, list[Node]] = defaultdict(list)
        for call in captures.calls:
            if not _native_call_may_be_builder(syntax_index, call) or not (scopes := syntax_index.named_scope_nodes(call)) or scopes[-1].type != 'function_definition': continue
            fn = scopes[-1]
            if (body := fn.child_by_field_name('body')) is None or not (body.start_byte <= call.start_byte and call.end_byte <= body.end_byte): continue
            cur, in_dec = (call.parent, False)
            while cur is not None and cur != fn:
                if cur.type == 'decorator':
                    in_dec = True
                    break
                cur = cur.parent
            if not in_dec: calls_by_fn[fn].append(call)
        pm = source_module.parsed_module(ast.Module(body=[], type_ignores=[]))
        shapes: list[BuilderCallShape] = []
        for fn in functions:
            cname = '.'.join((syntax_index.declared_name(s) for s in syntax_index.named_scope_nodes(fn) if s.type == 'class_definition')) or None
            fname = syntax_index.declared_name(fn)
            shapes.extend((sh for call in sorted(calls_by_fn.get(fn, ()), key=lambda n: (n.start_byte, -n.end_byte)) if (sh := _builder_call_shape(pm, syntax_index.expression_for(call), cname, fname, class_names)) is not None))
        return sorted(shapes, key=lambda s: (s.file_path, s.lineno, s.symbol, s.field_names, s.value_fingerprint))
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError): return None
RepeatedBuilderCallProjectionDemand = declare_record('RepeatedBuilderCallProjectionDemand', [('callee_names', 'frozenset[str]')], _bases=(CollectedFamilyDemand,), namespace={'from_report_targets': classmethod(lambda cls, target_items: cls(callee_names=frozenset((b.callee_name for b in target_items if isinstance(b, BuilderCallShape))))), 'includes': lambda self, builder: builder.callee_name in self.callee_names, 'project': lambda self, items: tuple((i for i in items if isinstance(i, BuilderCallShape) and self.includes(i)))})

def _require_builder_demand(demand: object) -> RepeatedBuilderCallProjectionDemand:
    if not isinstance(demand, RepeatedBuilderCallProjectionDemand): raise TypeError('repeated-builder demand has the wrong authority type')
    return demand

class RepeatedBuilderCallShapeProjectionFamily(CollectedFamily[BuilderCallShape]):
    item_type = BuilderCallShape
    cache_payload_max_bytes = 3000000
    report_presence_predicate = staticmethod(lambda items, config: bool(items))
    source_collector = staticmethod(_native_repeated_builder_call_shapes)
    source_demand_collector = staticmethod(lambda sm, si, d: None if (bs := _native_repeated_builder_call_shapes(sm, si)) is None else list(_require_builder_demand(d).project(tuple(bs))))
    ast_demand_collector = staticmethod(lambda m, d: list((rd := _require_builder_demand(d)).project(m.fact(ModuleBuilderCallShapes).calling(rd.callee_names))))

    @classmethod
    def project_cached_demand(cls, items: tuple[object, ...], demand: object) -> tuple[BuilderCallShape, ...]:
        return _require_builder_demand(demand).project(items)

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[BuilderCallShape]: return sorted(_module_builder_call_shapes(parsed_module), key=lambda s: (s.file_path, s.lineno, s.symbol, s.field_names, s.value_fingerprint))
_BARE_NAME_VALUE_FINGERPRINT = "Name(id='ROOT', ctx=Load())"

@dataclass(frozen=True)
class KeywordBundle:
    pairs: frozenset[tuple[str, str]]
    builders: tuple[BuilderCallShape, ...]

    @property
    def field_names(self) -> tuple[str, ...]:
        names = {n for n, _ in self.pairs}
        return tuple((n for n in self.builders[0].field_names if n in names))

    @property
    def is_whole_mapping(self) -> bool:
        return all((len(b.field_names) == len(self.pairs) for b in self.builders))

    @property
    def summary(self) -> str:
        callee = self.builders[0].callee_name
        return f'Call `{callee}` repeats the same field-mapping shape across {len(self.builders)} sites.' if self.is_whole_mapping else f"Call `{callee}` repeats the keyword bundle {', '.join((f'`{n}=`' for n in self.field_names))} verbatim across {len(self.builders)} constructions: declare it once (a factory taking its source) and pass only what differs."

    @classmethod
    def repeated(cls, builders: Sequence[BuilderCallShape], module_name_by_file: Mapping[str, str], resolver: CompactClassReferenceResolver, config: DetectorConfig) -> tuple[KeywordBundle, ...]:
        by_callee: dict[str, list[BuilderCallShape]] = defaultdict(list)
        for b in builders:
            if (mname := module_name_by_file.get(b.file_path)) is not None and (sym := resolver.symbol_for(module_name=mname, reference_parts=(b.callee_name,), allow_unique_unqualified=False)) is not None: by_callee[sym].append(b)
        out: list[KeywordBundle] = []
        for _, group in sorted(by_callee.items()):
            pair_sets = [frozenset(((fn, vfp) for fn, vfp in zip(b.field_names, b.value_fingerprint) if vfp != _BARE_NAME_VALUE_FINGERPRINT)) for b in group]
            proposals: set[frozenset[tuple[str, str]]] = set()
            for li in range(len(group)):
                ltot = len(group[li].field_names)
                for ri in range(li + 1, len(group)):
                    shared = pair_sets[li] & pair_sets[ri]
                    if len(shared) == ltot == len(group[ri].field_names):
                        if len(shared) >= config.min_builder_keywords: proposals.add(shared)
                    elif len(shared) >= config.min_shared_builder_keywords: proposals.add(shared)
            ranked_props = sorted(((ps, tuple((b for b, bps in zip(group, pair_sets) if ps <= bps))) for ps in proposals), key=lambda i: (-len(i[1]) * len(i[0]), sorted(i[0])))
            kept: list[KeywordBundle] = []
            for ps, sup in ranked_props:
                sset = frozenset(sup)
                if not any((sset <= frozenset(kb.builders) for kb in kept)): kept.append(cls(ps, sorted_tuple(sup, key=lambda i: (i.file_path, i.lineno))))
            out.extend(kept)
        return tuple(out)

class RepeatedBuilderCallDetector(CompactClassIndexMultiProjectionDetector, SsotAuthorityBoundaryDetector, RepeatedBuilderCallFindingRecipeSynthesizer, IssueDetector):
    module_projection_families = (RepeatedBuilderCallShapeProjectionFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    detector_id = 'repeated_builder_calls'
    finding_spec = certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Repeated field projection should become a source-taking builder', 'Repeated attribute/constant projection from a shared source across call sites is an SSOT violation: declare a source-taking factory once on the target class instead of copying the projection (never add a zero-transform parameter-forwarding classmethod).', 'single authoritative record-builder mapping for a repeated constructor family', 'same builder role repeated across sibling functions or methods', (CapabilityTag.UNIT_RATE_COHERENCE, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.KEYWORD_MAPPING, ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        tbuilders = tuple((i for i in scope_context.target_items_by_family.get(RepeatedBuilderCallShapeProjectionFamily, ()) if isinstance(i, BuilderCallShape)))
        if not tbuilders: return {}
        cprojs = scope_context.class_projections
        resolver = CompactClassReferenceResolver.from_index(cprojs, scope_context.class_index)
        mname_by_file = {p.file_path: p.module_name for p in cprojs}
        tsymbols: set[str] = set()
        watched: set[str] = set()
        for b in tbuilders:
            if (mn := mname_by_file.get(b.file_path)) is not None and (sym := resolver.symbol_for(module_name=mn, reference_parts=(b.callee_name,), allow_unique_unqualified=False)) is not None:
                tsymbols.add(sym)
                watched.update((b.callee_name, sym.rpartition('.')[2]))
        if not tsymbols: return {}
        matching = set(scope_context.target_module_names)
        sources = scope_context.sources_by_mod
        pat = re.compile('|'.join((re.escape(n) for n in sorted(watched)))) if watched else None
        for proj in cprojs:
            if (mn := proj.module_name) in matching: continue
            if pat is not None and pat.search(sources.get(mn, '')) is not None or proj.star_import_origins or any((resolver.symbol_for(module_name=mn, reference_parts=(ln,), allow_unique_unqualified=False) in tsymbols for ln, _ in proj.import_aliases)): matching.add(mn)
        return {RepeatedBuilderCallShapeProjectionFamily: frozenset(matching)}

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        cprojs = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        resolver = CompactClassReferenceResolver.from_index(cprojs, CompactClassFamilyIndex.require(context))
        mname_by_file = {p.file_path: p.module_name for p in cprojs}
        ordered = sorted_tuple(cast(Sequence[BuilderCallShape], projections_by_family[RepeatedBuilderCallShapeProjectionFamily]), key=lambda i: (i.file_path, i.lineno, i.symbol))
        return [self._bundle_finding(b) for b in KeywordBundle.repeated(ordered, mname_by_file, resolver, config)]

    def _bundle_finding(self, bundle: KeywordBundle) -> RefactorFinding:
        first = bundle.builders[0]
        return self.build_finding(bundle.summary, tuple((b.source_location for b in bundle.builders[:6])), capability_gap='single authoritative data-to-record mapping' if bundle.is_whole_mapping else self.finding_spec.capability_gap, projection_evidence=first.source_location, compression_certificate=CompressionCertificate.from_object_family(manual_object_count=len(bundle.builders) * len(bundle.field_names), replacement_shape=ObjectFamilyShape(shared_objects=('authoritative_builder',), per_axis_objects=('field_assignment',)), semantic_axes=bundle.field_names), metrics=ConstructorOwnedMappingMetrics.from_field_names(mapping_site_count=len(bundle.builders), mapping_name=first.callee_name, field_names=bundle.field_names, source_name=first.source_name if bundle.is_whole_mapping else None, identity_field_names=tuple((n for n in first.identity_field_names if n in bundle.field_names))))

class ManualClassRegistrationDetector(RequireAnyTargetProjectionMixin, CompactMultiProjectionCandidateDetector[tuple[tuple[RegistrationShape, ...], RegistrationOwners]], ManualClassRegistrationFindingRecipeSynthesizer):
    module_projection_families = (RegistrationShapeFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    finding_spec = certified_spec(PatternId.AUTO_REGISTER_META, 'Manual class registration should move into class creation', "The docs say repeated class-level registration boilerplate is a class-level non-orthogonal algorithm. It should move into one authoritative class-creation owner, a metaclass or `__init_subclass__` base that stores each class it creates, so abstract-class skipping, uniqueness, and inheritance behavior are enforced in one place. An owner the project's installed dependencies already declare is named in the finding.", 'single authoritative class-creation registration algorithm with nominal class identity', 'same registry key family repeated through manual class-level registration assignments', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.REGISTRY_POPULATION, ObservationTag.CLASS_LEVEL_POSITION, ObservationTag.MANUAL_REGISTRATION))

    def _candidates_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> Sequence[tuple[tuple[RegistrationShape, ...], RegistrationOwners]]:
        cprojs = cast(Sequence[CompactModuleClassProjection], projections_by_family[CompactModuleClassProjectionFamily])
        mnames = {p.file_path: p.module_name for p in cprojs}
        groups: dict[str, list[RegistrationShape]] = defaultdict(list)
        for shape in cast(Sequence[RegistrationShape], projections_by_family[RegistrationShapeFamily]): groups[shape.registry_name].append(shape)
        cands: list[tuple[tuple[RegistrationShape, ...], RegistrationOwners]] = []
        for shapes in groups.values():
            regs = sorted_tuple(shapes, key=lambda i: (i.file_path, i.lineno))
            if len(regs) >= config.min_registration_sites and len({i.registered_class for i in regs}) >= config.min_registration_sites: cands.append((regs, RegistrationOwners.for_package(cprojs, mnames.get(regs[0].file_path, ''), Path(regs[0].file_path))))
        return cands

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        tshapes = tuple((s for m in modules if includes_path(m.path) for s in collect_family_items(m, RegistrationShapeFamily)))
        if not tshapes: return []
        tregs = frozenset((s.registry_name for s in tshapes))
        rtoks = frozenset((n.rsplit('.', 1)[-1] for n in tregs))
        groups: dict[str, list[RegistrationShape]] = defaultdict(list)
        for m in modules:
            if includes_path(m.path) or any((tok in m.source for tok in rtoks)):
                for s in collect_family_items(m, RegistrationShapeFamily):
                    if s.registry_name in tregs: groups[s.registry_name].append(s)
        qualifying = [regs for shapes in groups.values() if len((regs := sorted_tuple(shapes, key=lambda i: (i.file_path, i.lineno)))) >= config.min_registration_sites and len({i.registered_class for i in regs}) >= config.min_registration_sites and any((includes_path(Path(i.file_path)) for i in regs[:6]))]
        if not qualifying: return []
        headers = CompactModuleClassHeader.from_modules(modules.modules)
        mnames = {h.file_path: h.module_name for h in headers}
        return self._normalize_findings([self._finding_for_candidate((regs, RegistrationOwners.for_package(headers, mnames.get(regs[0].file_path, ''), Path(regs[0].file_path)))) for regs in qualifying], config)

    def _finding_for_candidate(self, candidate: tuple[tuple[RegistrationShape, ...], RegistrationOwners]) -> RefactorFinding:
        regs, scope = candidate
        cnames = {i.registered_class for i in regs}
        rname = regs[0].registry_name
        owners = ranked(scope.candidates(frozenset(), (), len(regs)))
        owner_text = 'Installed owners (confidence uncalibrated): ' + OwnerCandidate.ranked_text(owners) + f'. Move: register through `{owners[0].installed.symbol}` at class creation.' if owners else 'No installed dependency declares a class-creation registration owner (gap); declare one in owner-packages, or own registration in one metaclass or `__init_subclass__` base here.'
        return self.build_finding(f'Registry `{rname}` is populated manually for {len(cnames)} classes across {len(regs)} sites. {owner_text} Considered: ' + (', '.join(scope.distributions) or 'no distributions') + f'; {scope.premise}' + ''.join((f'; gap: {g}' for g in scope.gaps)) + '.', tuple((SourceLocation(i.file_path, i.lineno, i.symbol) for i in regs[:6])), compression_certificate=CompressionCertificate.from_object_family(manual_object_count=len(regs), replacement_shape=ObjectFamilyShape(shared_objects=('class_creation_registry',)), semantic_axes=(rname,)), metrics=RegistrationMetrics(registration_site_count=len(regs), registry_name=rname, class_names=sorted_tuple(cnames), class_key_pairs=tuple((f'{i.registered_class}={i.key_expression}' for i in regs))))

def _compact_class_display_name(indexed_class: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> str: return indexed_class.simple_name if len(class_index.symbols_by_simple_name.get(indexed_class.simple_name, ())) <= 1 else indexed_class.symbol
_CompactConcreteFamilyContext = declare_record('_CompactConcreteFamilyContext', [('class_index', 'CompactClassFamilyIndex'), ('class_reference_resolver', 'CompactClassReferenceResolver'), ('module_name_by_file_path', 'tuple[tuple[str, str], ...]'), ('manual_subclass_roster_roots', 'tuple[CompactManualSubclassRosterRoot, ...]'), ('latent_rosters', 'tuple[LatentRosterObservation, ...]'), ('parallel_mirrored_leaf_family_builder', 'ParallelMirroredLeafFamilyComponentBuilder'), ('projections', 'tuple[CompactModuleClassProjection, ...]', ())])

def _compact_concrete_family_context(projections: Sequence[CompactModuleClassProjection], config: DetectorConfig, *, class_index: CompactClassFamilyIndex | None=None) -> _CompactConcreteFamilyContext:
    pt = tuple(projections)
    if class_index is None: class_index = build_compact_class_family_index(pt)
    return _CompactConcreteFamilyContext(class_index=class_index, class_reference_resolver=CompactClassReferenceResolver.from_index(pt, class_index), module_name_by_file_path=tuple(((p.file_path, p.module_name) for p in pt)), manual_subclass_roster_roots=tuple((r for p in pt for r in p.manual_subclass_roster_roots)), latent_rosters=tuple((r for p in pt for r in p.latent_rosters)), parallel_mirrored_leaf_family_builder=ParallelMirroredLeafFamilyComponentBuilder.from_projections(pt, class_index=class_index), projections=pt)

def _compact_concrete_family_context_from_repository(context: object | None) -> _CompactConcreteFamilyContext:
    repo = CompactClassRepositoryContext.require(context)
    return repo.cached(_compact_concrete_family_context, lambda: _compact_concrete_family_context(repo.projections, repo.config, class_index=repo.class_index))
CompactConcreteFamilyCandidateT = TypeVar('CompactConcreteFamilyCandidateT')
_CompactConcreteFamilyDetectorBase = declare_member('_CompactConcreteFamilyDetectorBase', (CompactClassProjectionContextCandidateDetector[_CompactConcreteFamilyContext, CompactConcreteFamilyCandidateT],), _compact_context_from_projections=classmethod(lambda cls, projections, config: _compact_concrete_family_context(projections, config)), _compact_context_from_shared=classmethod(lambda cls, context: _compact_concrete_family_context_from_repository(context)))

def _compact_manual_concrete_subclass_roster_candidates(context: _CompactConcreteFamilyContext, config: DetectorConfig) -> tuple[ManualConcreteSubclassRosterCandidate, ...]:
    ci = context.class_index
    roots_by_sym: dict[str, CompactManualSubclassRosterRoot] = {r.class_symbol: r for r in context.manual_subclass_roster_roots}
    cands: list[ManualConcreteSubclassRosterCandidate] = []
    for ic in sorted(ci.classes_by_symbol.values(), key=lambda i: i.symbol):
        if (root := roots_by_sym.get(ic.symbol)) is None: continue
        descs = tuple((d for s in ci.descendant_symbols(ic.symbol) if (d := ci.class_for(s)) is not None))
        if len(descs) < config.min_registration_sites: continue
        for csite in root.registration_sites:
            consumers = tuple((SourceLocation(fp, ln, sym) for rn, ln, sym, fp in root.consumer_locations if rn == csite.registry_name))
            reg_descs = tuple((d for d in descs if csite.selects_descendant(d.direct_non_none_assignment_names, d.is_abstract)))
            if consumers and len(reg_descs) >= config.min_registration_sites: cands.append(ManualConcreteSubclassRosterCandidate(file_path=ic.file_path, line=root.init_subclass_line, class_name=_compact_class_display_name(ic, ci), registration_site=csite, consumer_locations=consumers, concrete_class_names=sorted_tuple((_compact_class_display_name(d, ci) for d in reg_descs))))
    return tuple(cands)

class ManualConcreteSubclassRosterDetector(HandRolledRegistrationFindingRecipeSynthesizer, _CompactConcreteFamilyDetectorBase[ManualConcreteSubclassRosterCandidate]):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(lambda pbf, cfg: any((p.manual_subclass_roster_roots for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection))))
    finding_spec = high_confidence_spec(PatternId.AUTO_REGISTER_META, 'Manual concrete-subclass roster should become a metaclass-registry base', 'The docs treat mutable subclass rosters maintained through __init_subclass__ as framework logic. Abstract filtering, subclass discovery, and family access should live in one reusable `metaclass-registry` base instead of being reimplemented inside each domain family.', 'single authoritative metaclass-registry concrete-subclass registration hook with reusable family discovery', 'class family maintains a mutable subclass roster through __init_subclass__ and then queries it manually', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.REGISTRY_POPULATION, ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_REGISTRATION))

    def _candidates_from_compact_context(self, context: _CompactConcreteFamilyContext, config: DetectorConfig) -> Sequence[ManualConcreteSubclassRosterCandidate]:
        return _compact_manual_concrete_subclass_roster_candidates(context, config)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        tmods = tuple((m for m in modules if includes_path(m.path) and '__init_subclass__' in m.source))
        if not tmods: return []
        tprojs = tuple((p for m in tmods for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
        roots = tuple((r for p in tprojs for r in p.manual_subclass_roster_roots))
        if not roots: return []
        ci = CompactClassFamilyIndex.from_modules(tuple(modules))
        ctx = _CompactConcreteFamilyContext(class_index=ci, class_reference_resolver=CompactClassReferenceResolver.from_index(tprojs, ci), module_name_by_file_path=tuple(((p.file_path, p.module_name) for p in tprojs)), manual_subclass_roster_roots=roots, latent_rosters=(), parallel_mirrored_leaf_family_builder=ParallelMirroredLeafFamilyComponentBuilder.from_projections((), class_index=ci), projections=tprojs)
        return self._findings_for_candidates(_compact_manual_concrete_subclass_roster_candidates(ctx, config), config)

    def _finding_for_candidate(self, c: ManualConcreteSubclassRosterCandidate) -> RefactorFinding:
        ev = [c.evidence, *(SourceLocation(c.file_path, c.line, f'{c.class_name}.{n}') for n in c.consumer_names[:3]), *(SourceLocation(c.file_path, c.line, cn) for cn in c.concrete_class_names[:2])]
        guard = f' guarded by `{c.registration_site.guard_summary}`' if c.registration_site.guard_summary else ''
        return self.build_finding(f"`{c.class_name}` maintains roster `{c.registry_name}` for {len(c.concrete_class_names)} concrete subclasses ({', '.join(c.concrete_class_names[:3])}){guard} and consumes it via {c.consumer_names}.", tuple(ev[:6]), metrics=RegistrationMetrics.from_class_names(registration_site_count=len(c.concrete_class_names), registry_name=c.registry_name, class_names=c.concrete_class_names))
LatentRosterObservationFamily = declare_member('LatentRosterObservationFamily', (CollectedFamily[LatentRosterObservation],), item_type=LatentRosterObservation, collect=classmethod(lambda cls, m: list(LatentRosterObservation.from_module(m))))
_LatentRosterBaseline = declare_record('_LatentRosterBaseline', [('by_path', 'dict[str, CompactModuleClassProjection]'), ('class_index', 'CompactClassFamilyIndex'), ('candidates_by_root', 'dict[str, tuple[LatentImplementationRosterCandidate, ...]]'), ('root_authority_names', 'dict[str, frozenset[str]]'), ('all_candidates', 'tuple[LatentImplementationRosterCandidate, ...]')])

@ScanCache.cached
def _base_latent_roster_slots() -> dict[int, _LatentRosterBaseline]:
    return {}

def _latent_rosters_indexed(latent_rosters: tuple[LatentRosterObservation, ...]) -> tuple[dict[str, list[tuple[int, LatentRosterObservation]]], list[tuple[int, LatentRosterObservation]]]:
    by_first: dict[str, list[tuple[int, LatentRosterObservation]]] = defaultdict(list)
    empty: list[tuple[int, LatentRosterObservation]] = []
    for idx, roster in LatentRosterObservation.implementation_rosters(latent_rosters):
        if roster.member_names: by_first[roster.member_names[0]].append((idx, roster))
        else: empty.append((idx, roster))
    return (by_first, empty)

def _latent_roster_candidates_for_root(class_index: CompactClassFamilyIndex, indexed_class: CompactIndexedClass, min_descendants: int, rosters_by_first_member: dict[str, list[tuple[int, LatentRosterObservation]]], empty_rosters: list[tuple[int, LatentRosterObservation]]) -> tuple[tuple[LatentImplementationRosterCandidate, ...], frozenset[str] | None]:
    if not is_effectively_abstract_class(class_index, indexed_class): return ((), None)
    has_reg_auth = any((c is not None and c.is_registration_authority for s in (indexed_class.symbol, *class_index.ancestor_symbols(indexed_class.symbol)) for c in (class_index.class_for(s),)))
    if len((descs := concrete_descendants_of(class_index, indexed_class))) < min_descendants: return ((), None)
    cnames = sorted_tuple((_compact_class_display_name(d, class_index) for d in descs))
    snames = sorted_tuple((d.simple_name for d in descs))
    key_vals = tuple(((ka, kvs) for ka in inheritance_identity_attribute_projection_common_names(tuple((d.direct_non_none_assignment_names for d in descs))) if len((kvs := sorted_tuple({v for d in descs for n, v in d.direct_constant_string_assignments if n == ka}))) >= 2))
    auth_names = frozenset((*cnames, *snames, *(v for _, kvs in key_vals for v in kvs)))
    matched = list(empty_rosters)
    for n in auth_names:
        if (bucket := rosters_by_first_member.get(n)) is not None: matched.extend(bucket)
    if not matched: return ((), auth_names)
    if len(matched) > 1: matched.sort(key=lambda pair: pair[0])
    emitted: list[LatentImplementationRosterCandidate] = []
    dname = _compact_class_display_name(indexed_class, class_index)
    bloc = SourceLocation(indexed_class.file_path, indexed_class.line, indexed_class.qualname)
    for _, roster in matched:
        kattr: str | None = None
        match = roster.match(cnames) or roster.match(snames)
        if match is None:
            for ka, kvs in key_vals:
                if (m := roster.match(kvs)) is not None:
                    kattr, match = (ka, m)
                    break
        if match is None or (has_reg_auth and match.coverage_ratio < 1.0): continue
        emitted.append(LatentImplementationRosterCandidate(file_path=roster.file_path, line=roster.line, class_name=dname, roster=roster, match=match, concrete_class_names=cnames, key_attr_name=kattr, base_location=bloc))
    return (tuple(emitted), auth_names)

def _most_specific_latent_roster_candidates(candidates: Sequence[LatentImplementationRosterCandidate]) -> tuple[LatentImplementationRosterCandidate, ...]:
    by_roster: dict[tuple[str, int, str, str], list[LatentImplementationRosterCandidate]] = defaultdict(list)
    for c in candidates:
        r = c.roster
        by_roster[r.file_path, r.line, r.roster_name, r.projection_role].append(c)
    return tuple((i for g in by_roster.values() for mlen in (min((len(x.concrete_class_names) for x in g)),) for i in g if len(i.concrete_class_names) == mlen))

def _compact_latent_implementation_roster_candidates(context: _CompactConcreteFamilyContext, config: DetectorConfig) -> tuple[LatentImplementationRosterCandidate, ...]:
    ci = context.class_index
    min_desc = config.min_family_cases
    cur_projs = context.projections
    if ScanCache.active() is not None and cur_projs and ((base := _base_latent_roster_slots().get(min_desc)) is not None):
        base_by_path = base.by_path
        cur_by_path = {p.file_path: p for p in cur_projs}
        changed = tuple((p for p in cur_projs if base_by_path.get(p.file_path) is not p))
        removed = tuple((p for path, p in base_by_path.items() if path not in cur_by_path))
        if not changed and (not removed): return base.all_candidates
        if len(changed) + len(removed) <= 64:
            bi = base.class_index
            dirty_roots: set[str] = set()
            changed_snames: set[str] = set()

            def _touch(sym: str, sname: str) -> None:
                dirty_roots.add(sym)
                dirty_roots.update(bi.ancestor_symbols(sym), ci.ancestor_symbols(sym), bi.descendant_symbols(sym), ci.descendant_symbols(sym))
                if (len(bi.symbols_by_simple_name.get(sname, ())) > 1) != (len(ci.symbols_by_simple_name.get(sname, ())) > 1): changed_snames.add(sname)
            for p in removed:
                for c in p.classes: _touch(c.symbol, c.simple_name)
            for p in changed:
                if (op := base_by_path.get(p.file_path)) is not None:
                    for c in op.classes: _touch(c.symbol, c.simple_name)
                for c in p.classes: _touch(c.symbol, c.simple_name)
            for sname in changed_snames:
                for sym in (*bi.symbols_by_simple_name.get(sname, ()), *ci.symbols_by_simple_name.get(sname, ())):
                    dirty_roots.add(sym)
                    dirty_roots.update(bi.ancestor_symbols(sym), ci.ancestor_symbols(sym))
            changed_first: set[str] = set()
            empty_changed = False

            def _rec(rosters: tuple[LatentRosterObservation, ...]) -> None:
                nonlocal empty_changed
                for _, r in LatentRosterObservation.implementation_rosters(rosters):
                    if r.member_names: changed_first.add(r.member_names[0])
                    else: empty_changed = True
            for p in removed:
                if p.latent_rosters: _rec(p.latent_rosters)
            for p in changed:
                if (op := base_by_path.get(p.file_path)) is None:
                    if p.latent_rosters: _rec(p.latent_rosters)
                elif op.latent_rosters != p.latent_rosters:
                    _rec(op.latent_rosters)
                    _rec(p.latent_rosters)
            if empty_changed: dirty_roots.update(base.root_authority_names)
            elif changed_first: dirty_roots.update((rs for rs, an in base.root_authority_names.items() if not an.isdisjoint(changed_first)))
            cands_by_root = dict(base.candidates_by_root)
            if dirty_roots:
                by_first, empty = _latent_rosters_indexed(context.latent_rosters)
                for sym in dirty_roots:
                    if (ic := ci.class_for(sym)) is None:
                        cands_by_root.pop(sym, None)
                        continue
                    cands, _ = _latent_roster_candidates_for_root(ci, ic, min_desc, by_first, empty)
                    if cands: cands_by_root[sym] = cands
                    else: cands_by_root.pop(sym, None)
            return _most_specific_latent_roster_candidates(tuple((c for sym in sorted(cands_by_root) for c in cands_by_root[sym])))
    by_first, empty = _latent_rosters_indexed(context.latent_rosters)
    cands_by_root_full: dict[str, tuple[LatentImplementationRosterCandidate, ...]] = {}
    auth_by_root_full: dict[str, frozenset[str]] = {}
    all_cands: list[LatentImplementationRosterCandidate] = []
    for ic in sorted(ci.classes_by_symbol.values(), key=lambda i: i.symbol):
        cands, auth = _latent_roster_candidates_for_root(ci, ic, min_desc, by_first, empty)
        if auth is not None: auth_by_root_full[ic.symbol] = auth
        if cands:
            cands_by_root_full[ic.symbol] = cands
            all_cands.extend(cands)
    result = _most_specific_latent_roster_candidates(all_cands)
    if ScanCache.active() is not None and len(cur_projs) >= 20 and (min_desc not in (slots := _base_latent_roster_slots())): slots[min_desc] = _LatentRosterBaseline(by_path={p.file_path: p for p in cur_projs}, class_index=ci, candidates_by_root=cands_by_root_full, root_authority_names=auth_by_root_full, all_candidates=result)
    return result

class LatentImplementationRosterDetector(FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept, _CompactConcreteFamilyDetectorBase[LatentImplementationRosterCandidate]):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(lambda pbf, cfg: any((p.latent_rosters for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection))))
    finding_spec = high_confidence_certified_spec(PatternId.AUTO_REGISTER_META, 'Manual implementation enumeration should derive from the ABC registry', 'A collection or inline literal whose members mirror concrete implementations of one ABC family is a shadow registry even when it is just strings, class objects, instances, or a dict passed to `update(...)`. Membership should be derived from an AutoRegisterMeta-backed ABC or from a named projection policy over that registry.', 'AutoRegisterMeta-backed implementation registry with generated projection surfaces', 'manual collection or inline literal repeats the complete concrete implementation set of an ABC family', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_SYNCHRONIZATION))

    def _candidates_from_compact_context(self, context: _CompactConcreteFamilyContext, config: DetectorConfig) -> Sequence[LatentImplementationRosterCandidate]:
        return _compact_latent_implementation_roster_candidates(context, config)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))): return []
        tpaths = frozenset((m.file_path for m in tmods))
        ci = CompactClassFamilyIndex.from_modules(modules.modules)
        min_desc = config.min_family_cases
        tauth_sets = [auth for ic in ci.classes_by_symbol.values() if ic.file_path in tpaths for _, auth in (_latent_roster_candidates_for_root(ci, ic, min_desc, {}, []),) if auth] if any(('class ' in m.source for m in tmods)) else []
        if tauth_sets:
            all_tauth = frozenset().union(*tauth_sets)
            cmods: tuple[ParsedModule, ...] = tuple((m for m in modules.modules if m.file_path in tpaths or any((n in m.source for n in all_tauth))))
        else: cmods = tmods
        if (uncached := [m for m in cmods if not m.has_family_batch(CompactModuleClassProjectionFamily)]): CollectedFamilyCacheContext.preload_family_batches(uncached, LatentRosterObservationFamily)
        rosters = tuple((r for m in cmods for r in ((i for p in m.family_batch(CompactModuleClassProjectionFamily).items for i in p.latent_rosters) if m.has_family_batch(CompactModuleClassProjectionFamily) else collect_family_items(m, LatentRosterObservationFamily))))
        if not rosters: return []
        by_first, empty = _latent_rosters_indexed(rosters)
        all_cands = [c for ic in sorted(ci.classes_by_symbol.values(), key=lambda i: i.symbol) for c in _latent_roster_candidates_for_root(ci, ic, min_desc, by_first, empty)[0]]
        return self._findings_for_candidates(tuple((c for c in _most_specific_latent_roster_candidates(all_cands) if any((loc.file_path in tpaths for loc in c.evidence_locations)))), config)

    def _finding_for_candidate(self, c: LatentImplementationRosterCandidate) -> RefactorFinding:
        r, m = (c.roster, c.match)
        return self.build_finding(f"`{r.roster_name}` is a `{r.roster_kind}` roster {r.member_names} via `{r.projection_role}` covering {m.coverage_ratio:.2f} of concrete `{c.class_name}` implementations {c.concrete_class_names}; derive it from registry key `{c.key_attr_name or 'derived_registry_key'}`{m.projection_policy_suffix}.", c.evidence_locations, metrics=RegistrationMetrics.from_class_names(registration_site_count=len(c.concrete_class_names), registry_name=r.roster_name, class_names=c.concrete_class_names))

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or not isinstance(finding.metrics, RegistrationMetrics) or len(finding.evidence) < 2: return self.rejected_evaluation('deriving a latent implementation roster needs source context, roster location, and base class location', (NeededInput.PROOF,))
        rloc, bloc = (finding.evidence[0], finding.evidence[1])
        rname = finding.metrics.registry_name or rloc.symbol
        snap = context.execution_snapshot()
        bmatches = [ic for ic in snap.overlap_class_index.classes_by_symbol.values() if ic.file_path == bloc.file_path and (ic.qualname == bloc.symbol or ic.simple_name == bloc.symbol) and (abs(ic.line - bloc.line) <= 5)]
        if len(bmatches) != 1: return self.rejected_evaluation(f'base class `{bloc.symbol}` at {bloc.file_path}:{bloc.line} does not resolve uniquely', (NeededInput.PROOF,))
        btarget = source_rewrite_target(bmatches[0])
        try:
            proof = LatentRosterDerivationProof.proved(snap, rloc.file_path, rname, rloc.line, btarget)
            op = DeriveLatentImplementationRosterOperation(target=btarget, roster=rloc.line_reference, roster_name=rname)
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=proof.rationale()).with_proved_operation(op, snap)
        except ValueError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

def _predicate_selected_candidates(class_index: CompactClassFamilyIndex, min_sites: int, *, target_paths: frozenset[str] | None=None) -> tuple[PredicateSelectedConcreteFamilyCandidate, ...]:
    cands: list[PredicateSelectedConcreteFamilyCandidate] = []
    for ic in sorted(class_index.classes_by_symbol.values(), key=lambda i: i.symbol):
        if target_paths is not None and ic.file_path not in target_paths or '_registered_types' not in ic.direct_declared_member_names or len((descs := concrete_descendants_of(class_index, ic))) < min_sites: continue
        cnames = sorted_tuple((_compact_class_display_name(d, class_index) for d in descs))
        dname = _compact_class_display_name(ic, class_index)
        cands.extend((PredicateSelectedConcreteFamilyCandidate(file_path=ic.file_path, line=ln, class_name=dname, selector_method_name=sm, predicate_method_name=pm, context_param_name=cp, concrete_class_names=cnames) for ln, sm, pm, cp in ic.predicate_selected_methods))
    return tuple(cands)

class PredicateSelectedConcreteFamilyDetector(_CompactConcreteFamilyDetectorBase[PredicateSelectedConcreteFamilyCandidate]):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(lambda pbf, cfg: any((ic.predicate_selected_methods and '_registered_types' in ic.direct_declared_member_names for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection) for ic in p.classes)))
    finding_spec = high_confidence_spec(PatternId.AUTO_REGISTER_META, 'Predicate-selected concrete family should collapse into one metaclass-registry selector base', 'The docs treat repeated scans over `registered_types()` plus `matches_*` predicates as family-selection framework logic. When a root class manually filters registered concrete descendants, enforces exactly one match, and then consumes the chosen subclass, the selection algorithm should live in one reusable `metaclass-registry` family base.', 'single authoritative metaclass-registry predicate-selected concrete-family substrate', 'registered concrete subclasses are manually scanned and cardinality-checked inside a family root', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY, ObservationTag.PREDICATE_CHAIN, ObservationTag.REGISTRY_POPULATION))

    def _candidates_from_compact_context(self, context: _CompactConcreteFamilyContext, config: DetectorConfig) -> Sequence[PredicateSelectedConcreteFamilyCandidate]:
        return _predicate_selected_candidates(context.class_index, config.min_registration_sites)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path) and '_registered_types' in m.source))): return []
        return self._findings_for_candidates(_predicate_selected_candidates(CompactClassFamilyIndex.from_modules(modules.modules), config.min_registration_sites, target_paths=frozenset((m.file_path for m in tmods))), config)

    def _finding_for_candidate(self, c: PredicateSelectedConcreteFamilyCandidate) -> RefactorFinding:
        ev = (c.evidence, *(SourceLocation(c.file_path, c.line, cn) for cn in c.concrete_class_names[:3]))
        return self.build_finding(f"`{c.class_name}.{c.selector_method_name}` scans `registered_types()` and predicate `{c.predicate_method_name}({c.context_param_name})` across {len(c.concrete_class_names)} concrete leaves ({', '.join(c.concrete_class_names[:4])}) before manually choosing one match.", ev[:6])

class ParallelMirroredLeafFamilyDetector(_CompactConcreteFamilyDetectorBase[ParallelMirroredLeafFamilyComponent], ParallelMirroredLeafFamilyFindingRecipeSynthesizer):
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.AUTO_REGISTER_META, 'Parallel mirrored leaf families should factor into a multiple-inheritance product', 'Mirrored registered leaf catalogs repeat the same role behavior across domain roots. The role behavior belongs on one reusable mixin axis, while each domain root retains its nominal identity; concrete products compose those independent authorities through multiple inheritance.', 'one authoritative role-behavior mixin axis composed with domain roots through multiple inheritance', 'registered abstract roots own mirrored concrete leaf catalogs over the same contract method family', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.REGISTRY_POPULATION, ObservationTag.REPEATED_METHOD_ROLES))

    def _candidates_from_compact_context(self, context: _CompactConcreteFamilyContext, config: DetectorConfig) -> Sequence[ParallelMirroredLeafFamilyComponent]:
        b = context.parallel_mirrored_leaf_family_builder
        return b.proven_components(min_shared_roles=max(b.minimum_product_role_count, config.min_registration_sites))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in tmods)): return []
        tpaths = frozenset((m.file_path for m in tmods))
        ci = CompactClassFamilyIndex.from_modules(modules.modules)
        roots = tuple((ic for ic in ci.classes_by_symbol.values() if '_registered_types' in ic.direct_declared_member_names and ic.abstract_method_names))
        if len(roots) < 2: return []
        involved = {r.file_path for r in roots} | {d.file_path for r in roots for s in ci.descendant_symbols(r.symbol) if (d := ci.class_for(s)) is not None}
        if not involved & tpaths: return []
        b = ParallelMirroredLeafFamilyComponentBuilder.from_projections(tuple((p for m in modules if m.file_path in involved for p in collect_family_items(m, CompactModuleClassProjectionFamily))), class_index=ci)
        return self._findings_for_candidates(tuple((c for c in b.proven_components(min_shared_roles=max(b.minimum_product_role_count, config.min_registration_sites)) if any((loc.file_path in tpaths for loc in c.evidence_locations)))), config)

    def _finding_for_candidate(self, c: ParallelMirroredLeafFamilyComponent) -> RefactorFinding:
        rnames = tuple((r.simple_name for r in c.roots))
        ev = c.evidence_locations
        return self.build_finding(f"{', '.join((f'`{rn}`' for rn in rnames))} expose mirrored `{', '.join(c.contract_method_names)}` leaf catalogs across {len(c.shared_leaf_family_names)} shared role families ({', '.join(c.shared_leaf_family_names[:4])}).", ev, authority_evidence=ev[0], metrics=RegistrationMetrics.from_class_names(registration_site_count=len(c.leaf_classes), registry_name='/'.join(rnames), class_names=(*rnames, *(ic.simple_name for ic in c.leaf_classes))))

class TypeKeyedBehaviorProjectionDetector(CompactClassRepositoryCandidateDetector[TypeKeyedBehaviorProjectionComponent], SsotAuthorityBoundaryDetector, DescentFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    descent_types = (TypedMirror,)
    recipe_reason = 'Move behavior from the external type-keyed projection onto the nominal hierarchy that already owns its dispatch.'
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.TYPE_NAMESPACE_INJECTION, 'Type-keyed behavior projection should descend to its nominal hierarchy', 'An external registered class family repeats behavior for an injectively mapped type hierarchy. The mapped types already own the runtime distinction and MRO fallback, so their namespaces should own the behavior directly.', 'behavior owned once by the mapped nominal type hierarchy and selected through ordinary MRO', 'AutoRegister leaves duplicate one behavior contract while their registry keys reproduce an existing nominal type hierarchy', (CapabilityTag.SHARED_TYPE_NAMESPACE, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.REGISTRY_POPULATION, ObservationTag.REPEATED_METHOD_ROLES))

    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> Sequence[TypeKeyedBehaviorProjectionComponent]:
        return context.cached(TypeKeyedBehaviorProjectionComponentBuilder, lambda: TypeKeyedBehaviorProjectionComponentBuilder.from_projections(context.projections, context.class_index).proven_components())

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in tmods)): return []
        tpaths = frozenset((m.file_path for m in tmods))
        ci = CompactClassFamilyIndex.from_modules(modules.modules)
        if not any((cls.declares_autoregister_meta for cls in ci.classes_by_symbol.values())): return []
        comps = TypeKeyedBehaviorProjectionComponentBuilder(class_index=ci, class_reference_resolver=CompactClassReferenceResolver.from_index(CompactModuleClassHeader.from_modules(tuple(modules)), ci)).proven_components()
        return self._findings_for_candidates(tuple((c for c in comps if any((loc.file_path in tpaths for loc in c.evidence_locations)))), config)

    def _finding_for_candidate(self, c: TypeKeyedBehaviorProjectionComponent) -> RefactorFinding:
        return self.build_finding(f"`{c.projection_root.simple_name}` maps {len(c.bindings)} registered leaves onto `{c.target_root.simple_name}` and its descendants while repeating {', '.join((f'`{m}`' for m in c.behavior_method_names))}; the mapped type hierarchy already supplies the behavior dispatch relation.", c.evidence_locations, projection_evidence=c.projection_evidence, authority_evidence=c.authority_evidence)

    def target_evidence(self, finding: RefactorFinding, authority: SourceLocation) -> SourceLocation:
        if not finding.evidence: raise ValueError('typed_mirror finding lacks projection-root evidence')
        return finding.evidence[0]

def _enum_keyed_derived_map_facade_components(projections_by_family: dict[type[CollectedFamily], Sequence[object]]) -> tuple[EnumKeyedDerivedMapFacadeComponent, ...]:
    exposure = CompactRepositoryPublicExposureIndex(CompactModuleClassProjectionFamily.modules_in(projections_by_family))
    return sorted_tuple((c for p in EnumKeyedDerivedMapFacadeModuleProjectionFamily.modules_in(projections_by_family) for c in p.components if all((exposure.star_imports_exclude(p.module_name, bn) for bn in c.star_import_exclusion_names))), key=lambda c: (c.file_path, c.enum_symbol, c.map_owner_symbol, c.map_method_name))

class EnumKeyedDerivedMapFacadeDetector(CompactMultiProjectionCandidateDetector[EnumKeyedDerivedMapFacadeComponent], SsotAuthorityBoundaryDetector, KeyedMirrorFindingRecipeSynthesizer):
    module_projection_families = (EnumKeyedDerivedMapFacadeModuleProjectionFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.NOMINAL_BOUNDARY, 'Enum keying a map onto a class family restates that family', 'A class-owned map pairs each enum member with a class while callers and a reverse query read classes back through the enum.', 'the class family itself: indexing becomes the class, reverse queries iterate the family, the enum and map are deleted', 'a typed derived map, reverse query, and direct indexed consumer prove the enum mirrors the family', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_TYPE_NAMESPACE), (ObservationTag.CLASS_FAMILY, ObservationTag.REPEATED_METHOD_ROLES))

    def _candidates_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> Sequence[EnumKeyedDerivedMapFacadeComponent]:
        return _enum_keyed_derived_map_facade_components(projections_by_family)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        tprojs = tuple((p for m in modules if includes_path(m.path) for p in collect_family_items(m, EnumKeyedDerivedMapFacadeModuleProjectionFamily)))
        if not any((p.components for p in tprojs)): return []
        comps = _enum_keyed_derived_map_facade_components({EnumKeyedDerivedMapFacadeModuleProjectionFamily: tprojs, CompactModuleClassProjectionFamily: tuple((p for m in modules for p in collect_family_items(m, CompactModuleClassProjectionFamily)))})
        return self._normalize_findings([self._finding_for_candidate(c) for c in comps], config)

    def _finding_for_candidate(self, c: EnumKeyedDerivedMapFacadeComponent) -> RefactorFinding:
        return self.build_finding(f"`{c.map_owner_symbol.rsplit('.', maxsplit=1)[-1]}.{c.map_method_name}` is keyed by `{c.enum_symbol.rsplit('.', maxsplit=1)[-1]}` while `{c.reverse_method_name}` and {len(c.consumers)} direct consumer(s) interpret that enum identity outside its declaration.", c.evidence_locations, projection_evidence=c.projection_evidence, authority_evidence=c.authority_evidence)

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation: return direct if context is not None and (direct := evaluate_enum_switch_finding(self, finding, context)) is not None else super().evaluate_recipe_for_finding(finding, context)
ConcreteConfigFieldProbeDetector = declare_member('ConcreteConfigFieldProbeDetector', (ConfiguredModuleCollectorCandidateDetector[ConcreteConfigFieldProbeCandidate],), candidate_collector=staticmethod(_concrete_config_field_probe_candidates), finding_spec=high_confidence_spec(PatternId.CONFIG_CONTRACTS, 'Concrete config backend is probing fields outside its declared contract', "The docs say concrete config-backed implementations should rely on declared config fields, not reflective probing of attributes that are absent from the concrete config type. That usually means the backend is borrowing another family's contract instead of owning its own configuration boundary.", 'fail-loud concrete config contract for one backend family', 'one concrete backend probes fields that are not declared by its concrete config type', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.ATTRIBUTE_PROBE, ObservationTag.CONFIG_DISPATCH, ObservationTag.CLASS_FAMILY)), _finding_for_candidate=lambda self, c: self.build_finding(f"`{c.class_name}.{c.method_name}` probes undeclared `{c.config_type_name}` fields {', '.join(c.missing_field_names)} through `{'/'.join(c.probe_builtin_names)}` on `{c.config_attr_name}`.", (c.evidence,)))

def _exact_type_guard_candidates(projections: Sequence[CompactModuleClassProjection], *, class_index: CompactClassFamilyIndex | None=None) -> tuple[tuple[object, CompactIndexedClass, tuple[CompactIndexedClass, ...], tuple[SourceLocation, ...]], ...]:
    if class_index is None: class_index = build_compact_class_family_index(projections)
    resolver = CompactClassReferenceResolver.from_index(projections, class_index)
    out = []
    for proj in projections:
        for guard in proj.exact_type_guards:
            if (bsym := resolver.symbol_for(module_name=proj.module_name, reference_parts=guard.type_reference_parts)) is None or (bcls := class_index.class_for(bsym)) is None or bcls.is_final: continue
            descs = tuple((d for ds in class_index.descendant_symbols(bsym) if (d := class_index.class_for(ds)) is not None))
            if descs:
                ev = (SourceLocation(guard.file_path, guard.line, guard.qualname), SourceLocation(bcls.file_path, bcls.line, bcls.simple_name), *(SourceLocation(d.file_path, d.line, d.simple_name) for d in descs[:4]))
                out.append((guard, bcls, descs, ev))
    return sorted_tuple(out, key=lambda c: (c[0].file_path, c[0].line, c[0].qualname, c[1].symbol))

class ExactTypeGuardInheritanceRetreatDetector(CompactClassRepositoryCandidateDetector[tuple[object, CompactIndexedClass, tuple[CompactIndexedClass, ...], tuple[SourceLocation, ...]]]):
    supports_focused_report_scope = True
    finding_spec = high_confidence_certified_spec(PatternId.NOMINAL_INTERFACE_WITNESS, 'Exact-type boundary guard conflicts with nominal descendants', 'A fail-loud boundary accepts exactly one class while the resolved inheritance graph declares descendants of that class. The source proves two incompatible membership surfaces, but not which declaration is wrong: the boundary may need nominal membership, or the hierarchy may not represent substitutability. The owning declaration must resolve that contract.', 'one declared boundary-membership contract consistent with the nominal class graph', 'exact concrete-type validation and a resolved base-to-descendant edge declare incompatible membership sets', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT, ObservationTag.PARTIAL_VIEW))

    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[tuple[object, CompactIndexedClass, tuple[CompactIndexedClass, ...], tuple[SourceLocation, ...]], ...]:
        return _exact_type_guard_candidates(context.projections, class_index=context.class_index)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))): return []
        tpaths = frozenset((m.file_path for m in tmods))
        ci = CompactClassFamilyIndex.from_modules(modules.modules)
        tbases: set[str] = set()
        if any(('class ' in m.source for m in tmods)):
            for sym, ic in ci.classes_by_symbol.items():
                if ic.file_path not in tpaths: continue
                if not ic.is_final and ci.children_by_symbol.get(sym): tbases.add(ic.simple_name)
                tbases.update((a.simple_name for asym in ci.ancestor_symbols(sym) if (a := ci.class_for(asym)) is not None and (not a.is_final)))
        btoks = tuple(sorted(tbases))
        cmods = [m for m in modules if ('type(' in m.source or '__class__' in m.source) and (m.file_path in tpaths or any((t in m.source for t in btoks)))]
        if not cmods: return []
        projs = tuple((p for m in cmods for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return self._findings_for_candidates(tuple((c for c in _exact_type_guard_candidates(projs, class_index=ci) if any((loc.file_path in tpaths for loc in c[3])))), config)

    def _finding_for_candidate(self, candidate: tuple[object, CompactIndexedClass, tuple[CompactIndexedClass, ...], tuple[SourceLocation, ...]]) -> RefactorFinding:
        guard, bcls, descs, ev = candidate
        return self.build_finding(f"`{guard.qualname}` enforces `{guard.expression}` against base `{bcls.simple_name}`, but the resolved inheritance graph contains descendant(s) {', '.join((d.simple_name for d in descs[:6]))}.", ev, metrics=HierarchyCandidateMetrics(duplicate_group_count=1, class_count=1 + len(descs)))

def _source_spelled_elif(lines: list[str], line: int) -> bool:
    return bool(re.match('\\s*elif\\b', lines[line - 1]))

class StringLiteralDispatchOwnershipLeadDetector(PerModuleIssueDetector, LiteralDispatchLeadRecipeSynthesizer):
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_DISPATCH_LEAD, 'String case ladder is a candidate for case ownership', 'Original ordered string cases suggest a possible behavior-bearing family. If the domain contract admits those variants and behavior, the destination is concrete case-owned subclasses of a public ABC with shared implementation inherited, not another enum-plus-switch. Source syntax alone does not establish the family, input domain, binding, effects or equivalence.', 'candidate case ownership and a source-bound whole-migration decision; no automatic async or method recipe', 'original string case comparisons in one source-spelled if/elif ladder; required and forbidden case-consumer pairs remain OPEN', (CapabilityTag.PROVENANCE,), (ObservationTag.LITERAL_ID_DISPATCH, ObservationTag.PARTIAL_VIEW))

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        lines = module.source.splitlines()
        findings: list[RefactorFinding] = []
        for node_index, root in index.indexed_nodes_of_type(ast.If):
            if isinstance((parent := index.parent_node(node_index)), ast.If) and len(parent.orelse) == 1 and (parent.orelse[0] is root) and _source_spelled_elif(lines, root.lineno): continue
            chain, cur = ([root], root)
            while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If) and _source_spelled_elif(lines, cur.orelse[0].lineno):
                cur = cur.orelse[0]
                chain.append(cur)
            if len(chain) < 2: continue
            axis_fp = axis_expr = None
            cases: list[str] = []
            unresolved: list[str] = []
            for branch, item in enumerate(chain, start=1):
                matched = LITERAL_DISPATCH_CASE_MATCHER.match(item.test, str)
                if matched is None or (axis_fp is not None and matched[0] != axis_fp):
                    unresolved.append(f'branch {branch}: {module.source_segment(item.test) or ast.unparse(item.test)}')
                    continue
                if axis_fp is None: axis_fp, axis_expr = (matched[0], matched[1])
                cases.append(matched[2])
            if len(cases) < config.min_string_cases: continue
            assert axis_expr is not None
            symbol = index.lexical_symbol(node_index)
            chain_else = tuple(cur.orelse)
            trailing = () if parent is None else next((tuple((s for s in val[next((i for i, s in enumerate(val) if s is root)) + 1:] if isinstance(s, ast.stmt))) for _, val in ast.iter_fields(parent) if isinstance(val, list) and any((s is root for s in val))), ())
            ev = tuple((SourceLocation(module.file_path, i.lineno, symbol) for i in (*chain, *chain_else, *trailing)))
            findings.append(self.build_finding(f'source-ordered string cases {tuple(cases)} on `{axis_expr}` in {symbol}; unmatched original guards (including root) {tuple(unresolved)}; chain-local else rows {len(chain_else)}, else_nested_if {any((isinstance(i, ast.If) for i in chain_else))} OPEN, trailing sibling rows {len(trailing)} OPEN; binding, effects and domain relation OPEN.', ev, metrics=DispatchCountMetrics.from_literal_family(axis_expr, tuple(cases))))
        return findings

class GuardedStringCaseOwnershipLeadDetector(PerModuleIssueDetector, LiteralDispatchLeadRecipeSynthesizer):
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_DISPATCH_LEAD, 'Selected guarded string cases suggest a variant ownership question', 'Repeated kind checks inside guarded event handling can indicate behavior separated from its nominal variant. For an admitted behavior-bearing family, concrete variants own facts and behavior under a public ABC and inherit shared implementation; independent guards, order and effects cannot be erased from this observation.', 'selected source-backed guarded case sites; full source coverage, domain relation, effects and any whole-migration recipe remain OPEN', 'original equality conjuncts grouped by lexical source owner and axis, without equating distinct decision roots', (CapabilityTag.PROVENANCE,), (ObservationTag.LITERAL_ID_DISPATCH, ObservationTag.PARTIAL_VIEW))

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        lines = module.source.splitlines()
        groups: dict[tuple[ast.AST, str, str], list[tuple[int, int, str, str, bool, str]]] = defaultdict(list)
        for node_index, node in index.indexed_nodes_of_type(ast.If):
            is_guarded = isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And)
            matches = tuple((m for cmp in (node.test.values if is_guarded else (node.test,)) if (m := LITERAL_DISPATCH_CASE_MATCHER.match(cmp, str)) is not None))
            if len(matches) != 1: continue
            symbol = index.lexical_symbol(node_index)
            owner = next((a for a in reversed(index.ancestor_nodes(node_index)) if isinstance(a, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))), module.module)
            root = node
            while isinstance((p := index.parent_by_node.get(root)), ast.If) and len(p.orelse) == 1 and (p.orelse[0] is root) and _source_spelled_elif(lines, root.lineno): root = p
            fp, expr, lcase = matches[0]
            groups[owner, symbol, fp].append((node.lineno, root.lineno, expr, lcase, is_guarded, module.source_segment(node.test) or ast.unparse(node.test)))
        findings: list[RefactorFinding] = []
        for (_, symbol, _), entries in groups.items():
            if not any((e[4] for e in entries)) or len({e[3] for e in entries}) < max(2, config.min_string_cases): continue
            ordered = sorted(entries, key=lambda e: e[0])
            ev = tuple((SourceLocation(module.file_path, e[0], symbol) for e in ordered))
            cases = tuple((e[3] for e in ordered))
            rord = {rl: o for o, rl in enumerate(sorted({e[1] for e in ordered}), start=1)}
            findings.append(self.build_finding(f'selected string cases {cases} on `{ordered[0][2]}` in {symbol}; decision root of each test {tuple((rord[e[1]] for e in ordered))}, conjunctive guards at tests {tuple((pos for pos, e in enumerate(ordered, start=1) if e[4]))}, original whole tests {tuple((e[5] for e in ordered))}; unselected source tests, short-circuit reachability, effects, priority, binding and domain relation OPEN.', ev, metrics=DispatchCountMetrics.from_literal_family(ordered[0][2], cases)))
        return findings
NumericLiteralDispatchDetector = declare_member('NumericLiteralDispatchDetector', (PerModuleIssueDetector, LiteralDispatchFindingRecipeSynthesizer), finding_spec=certified_spec(PatternId.CLOSED_FAMILY_DISPATCH, 'Closed-family dispatch expressed through numeric IDs', 'The docs treat repeated numeric pattern or mode IDs the same way as magic strings: the domain axis is real but undeclared. Replace the literal-ID branches with a nominal family keyed by a stable axis; if the cases select behavior, prefer an auto-registered family over a handwritten lookup table.', 'closed-family dispatch with stable nominal keys and auto-registered type authority for behavioral cases', 'same dispatch role repeated through numeric literal comparisons', (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.AUTHORITATIVE_DISPATCH), (ObservationTag.LITERAL_ID_DISPATCH, ObservationTag.PARTIAL_VIEW)), _findings_for_module=lambda self, m, cfg: _literal_dispatch_findings(self, m, cfg, NumericLiteralDispatchObservationFamily, case_summary_label='numeric cases', relation_case_label='numeric literal cases'))
MirroredImportFallbackCandidate = declare_record('MirroredImportFallbackCandidate', [('imported_modules', 'tuple[str, ...]'), ('imported_name_count', 'int')], _bases=(LineWitnessCandidate,), namespace={'witness_name': ConstantProperty[str]('mirrored import fallback')})

def _import_from_sig(stmt: ast.stmt) -> tuple[str, tuple[tuple[str, str | None], ...], int] | None:
    if isinstance(stmt, ast.ImportFrom):
        for mod in import_modules(stmt): return (mod, tuple(((a.name, a.asname) for a in stmt.names)), stmt.level)
    return None

def _mirrored_import_fallback_candidates(module: ParsedModule) -> tuple[MirroredImportFallbackCandidate, ...]:
    if any((tok not in module.source for tok in ('ImportError', 'try', 'from '))): return ()
    cands: list[MirroredImportFallbackCandidate] = []
    with module.transient_ast() as tree:
        for stmt in statements_without_docstring(tree.body):
            if not isinstance(stmt, ast.Try) or not stmt.handlers: continue
            rel = tuple((sig for s in stmt.body if (sig := _import_from_sig(s)) is not None))
            if not rel or len(rel) != len(stmt.body) or (not all((lv > 0 for _, _, lv in rel))): continue
            rel_pairs = tuple(((m, ns) for m, ns, _ in rel))
            for h in stmt.handlers:
                if not next((et.id == 'ImportError' if isinstance(et, ast.Name) else isinstance(et, ast.Tuple) and any((isinstance(i, ast.Name) and i.id == 'ImportError' for i in et.elts)) for et in exception_types(h)), False): continue
                ab = tuple((sig for s in h.body if (sig := _import_from_sig(s)) is not None))
                if len(ab) == len(h.body) and rel_pairs == tuple(((m, ns) for m, ns, lv in ab if lv == 0)):
                    cands.append(MirroredImportFallbackCandidate(file_path=module.file_path, line=stmt.lineno, imported_modules=tuple((m for m, _, _ in rel)), imported_name_count=sum((len(ns) for _, ns, _ in rel))))
                    break
    return tuple(cands)
MirroredImportFallbackDetector = declare_member('MirroredImportFallbackDetector', (ModuleCollectorCandidateDetector[MirroredImportFallbackCandidate],), candidate_collector=staticmethod(_mirrored_import_fallback_candidates), finding_spec=high_confidence_spec(PatternId.LOCAL_VALUE_AUTHORITY, 'Mirrored import fallback should collapse to one import authority', 'A try/except ImportError block that repeats the same imports once relatively and once absolutely keeps two synchronized import surfaces. Prefer one package bootstrap or import adapter so direct-script and package execution share the same import authority.', 'single import authority for package and direct-script execution', 'relative and absolute import lists are mirrored across an ImportError fallback', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.UNIT_RATE_COHERENCE), (ObservationTag.NORMALIZED_AST, ObservationTag.PARTIAL_VIEW)), _finding_for_candidate=lambda self, c: self.build_finding(f"{c.file_path} mirrors {c.imported_name_count} imported names from {', '.join(c.imported_modules)} across relative and absolute ImportError branches.", (c.evidence,), metrics=MappingMetrics(mapping_site_count=2, field_count=c.imported_name_count, mapping_name='mirrored import fallback', field_names=c.imported_modules)))

class ScopedShapeWrapperDetector(PerModuleIssueDetector):
    finding_spec = high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Parallel guarded wrappers and specs should become a polymorphic family', 'Parallel wrapper functions plus parallel spec declarations mean the code already has a hidden strategy family, but it is encoded as duplicated procedural glue. The docs prefer moving the shared algorithm into an ABC and letting polymorphic spec classes own the node family differences.', 'single authoritative polymorphic wrapper/spec family', 'same node-guarded wrapper skeleton repeated across multiple wrapper/spec pairs', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.SCOPED_SHAPE_WRAPPER, ObservationTag.NORMALIZED_AST))

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if len((pairs := _guarded_wrapper_spec_pairs(module))) < 2: return []
        ev = [SourceLocation(module.file_path, p.spec_line, p.spec_name) for p in pairs[:6]] + [SourceLocation(module.file_path, p.function_line, p.function_name) for p in pairs[:6]]
        return [self.build_finding(f"{module.path} encodes guarded wrapper functions {', '.join((p.function_name for p in pairs))} and specs {', '.join((p.spec_name for p in pairs))} as parallel wrapper/spec pairs over node families {', '.join(sorted({'/'.join(p.node_types) for p in pairs}))}.", tuple(sorted(ev, key=lambda i: (i.line, i.symbol))[:8]))]

class ForeignFamilySiteDetector(CompactModuleProjectionDetectorMixin[ForeignFamilySiteModule], FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer):
    operation_type: ClassVar[type[SourceReprovedOperation]]
    site_family: ClassVar[type[ShapeFamily[ForeignFamilySiteModule]]]
    recipe_id_suffix: ClassVar[str]
    recipe_reason: ClassVar[str]
    finding_message: ClassVar[str]
    family_root_owner: ClassVar[type[ForeignFamily] | type[ForeignAdapter]] = ForeignAdapter

    @classmethod
    def applicable_family_roots(cls) -> frozenset[str]:
        return frozenset((f.import_path().partition('.')[0] for f in cls.family_root_owner.concrete_families()))

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return [] if frozenset((m.module_name.partition('.')[0] for m in modules)).isdisjoint(type(self).applicable_family_roots()) else super()._collect_findings(modules, config)

    def _findings_from_compact_projections(self, projections: Sequence[ForeignFamilySiteModule], config: DetectorConfig) -> list[RefactorFinding]:
        roots = frozenset((p.module_name.partition('.')[0] for p in projections))
        by_fam: dict[str, list[ForeignFamilySiteShape]] = defaultdict(list)
        for p in projections:
            for s in p.sites:
                if s.family.partition('.')[0] in roots: by_fam[s.family].append(s)
        return [self.build_finding(self.finding_message.format(count=len(ss), modules=len({s.file_path for s in ss}), family=fam), tuple((SourceLocation(s.file_path, s.lineno, s.symbol) for s in sorted(ss, key=lambda s: (s.file_path, s.lineno))))) for fam, ss in sorted(by_fam.items())]

    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        snap = context.execution_snapshot()
        lines_by_file: dict[str, set[int]] = defaultdict(set)
        for ev in finding.evidence: lines_by_file[ev.file_path].add(ev.line)
        ops: dict[tuple[str, ...], SourceReprovedOperation] = {}
        refusals: list[str] = []
        needs: list[NeededInput] = []
        for fp, lines in sorted(lines_by_file.items()):
            pm = snap.parsed_module_for_source_path(fp)
            for proj in self.site_family.collect(pm):
                for site in proj.sites:
                    key = self.operation_scope(fp, site)
                    if site.lineno not in lines or key in ops: continue
                    try: ops[key] = self.checked_operation(snap, fp, site)
                    except ValueError as err:
                        refusals.append(str(err))
                        needs.extend(NeedsInput.needs_of(err))
        if not ops: return self.rejected_evaluation('no evidenced function admits family routing' + (f" ({'; '.join(refusals)})" if refusals else ''), NeededInput.distinct(needs) if needs else (NeededInput.PROOF,))
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{self.recipe_id_suffix}', reason=self.recipe_reason)
        for op in ops.values(): recipe = recipe.with_operation(op)
        return self.executable_evaluation(recipe)

    @classmethod
    def operation_scope(cls, file_path: str, site: ForeignFamilySiteShape) -> tuple[str, ...]:
        return (file_path, site.symbol, site.family)

    @classmethod
    def checked_operation(cls, snapshot: CodemodSelectorContext, file_path: str, site: ForeignFamilySiteShape) -> SourceReprovedOperation:
        tid, = SourceIndexTargetSelector.for_function_or_method(file_path, site.symbol).target_ids(snapshot)
        op = cls.operation_type(target=SourceRewriteTarget(target_id=tid), family=site.family)
        op.source_edits_from_snapshot(snapshot.execution_snapshot())
        return op

class ForeignFamilyRoutableFilterDetector(ForeignFamilySiteDetector, ForeignFamilyRoutingConcept):
    operation_type = RouteForeignFamilyFilterOperation
    site_family = ForeignFamilyFilterModuleFamily
    recipe_id_suffix = 'route-foreign-family-filter'
    recipe_reason = "Filters testing exactly a declared family's classes iterate `Family.within(...)` instead of restating the type test."
    module_projection_family = ForeignFamilyFilterModuleFamily
    family_root_owner = ForeignFamily
    finding_message = '{count} filter site(s) in {modules} module(s) test exactly the classes of `{family}`; each can iterate `.within(...)` on it instead of restating the type test.'
    finding_spec = certified_spec(PatternId.FOREIGN_FAMILY_ROUTABLE_FILTER, "Filters restate a declared foreign family's classes", 'A declared foreign family owns its members and the one type test on them. A filter that tests exactly those classes again restates the family instead of iterating it.', 'filters routed through the declared family that owns their tested classes', "loop or comprehension filters whose tested class set equals one declared concrete family's members", (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

class ForeignAdapterBindChainDetector(ForeignFamilySiteDetector, ForeignAdapterBindChainConcept):
    operation_type = FoldAdapterBindChainOperation
    site_family = ForeignAdapterBindChainModuleFamily
    recipe_id_suffix = 'fold-adapter-bind-chain'
    recipe_reason = 'Bindings read class by class from foreign nodes become property reads of the adapter family that already implements them.'
    module_projection_family = ForeignAdapterBindChainModuleFamily
    finding_message = '{count} bind chain(s) in {modules} module(s) read, class by class, what the properties of `{family}` already compute; each can decode once with `.decoded(...)` and read those properties.'
    finding_spec = certified_spec(PatternId.FOREIGN_ADAPTER_BIND_CHAIN, "Bind chains restate a declared adapter family's properties", 'A declared adapter family answers one question about every class it adapts. An isinstance chain that binds the same locals from each class re-derives those answers arm by arm instead of asking the adapter.', 'bind chains folded into one decode and the adapter properties that already compute their values', "isinstance chains over exactly one adapter family's classes whose arms bind names to the adapter properties' bodies", (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

class StaticProjectionAdapterCallDetector(ForeignFamilySiteDetector, StaticProjectionAdapterConcept):
    operation_type = ProjectStaticCallsToAdapterOperation
    site_family = StaticProjectionCallModuleFamily
    recipe_id_suffix = 'project-static-calls-to-adapter'
    recipe_reason = 'Calls of a static projection class read the property of the same name on the adapter family that already answers that question.'
    module_projection_family = StaticProjectionCallModuleFamily
    finding_message = '{count} static projection call(s) in {modules} module(s) ask what the properties of `{family}` already answer; each can decode once with `.decoded(...)` and read the property of the same name.'
    finding_spec = certified_spec(PatternId.STATIC_PROJECTION_ADAPTER_CALL, "Static projection calls restate a declared adapter family's properties", 'A static projection class re-matches the node kinds in every method. A declared adapter family answers each of those questions as a property per kind, so the call can ask the adapter instead.', 'static projection calls rewritten to property reads of the adapter family that answers the same question', 'calls of a loaded class whose public callables are all properties of one adapter family, with one positional argument', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @classmethod
    def operation_scope(cls, file_path: str, site: ForeignFamilySiteShape) -> tuple[str, ...]:
        return (file_path, site.projector, site.family)

    @classmethod
    def checked_operation(cls, snapshot: CodemodSelectorContext, file_path: str, site: StaticProjectionSiteShape) -> SourceReprovedOperation:
        tid, = SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.MODULE,), file_paths=(file_path,)).target_ids(snapshot)
        op = cls.operation_type(target=SourceRewriteTarget(target_id=tid), projector=site.projector, family=site.family)
        op.source_edits_from_snapshot(snapshot.execution_snapshot())
        return op
