from __future__ import annotations
import argparse
import ast
import hashlib
import inspect
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Hashable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum, nonmember
from functools import cached_property, lru_cache
from operator import attrgetter
from pathlib import Path
from typing import Any, Callable, ClassVar, Concatenate, Generic, Iterable, ParamSpec, Self, Sequence, TypeAlias, TypeVar, Unpack, cast
from metaclass_registry import AutoRegisterMeta, LazyDiscoveryDict, RegistryConfig
from nominal_refactor_advisor.ast_field_decoders import ParameterAnnotations, end_line_numbers, optional_values
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import BuilderCallShape, CollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleFact, ParsedModuleSet, SourceModule, _builder_call_shape, _walk_nodes, collect_family_items, statements_without_docstring, structural_ast_hash, walk_function_body_nodes
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.call_binding import CompactFunctionSignature
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex, IndexedClass
from nominal_refactor_advisor.class_index import ClsRegistryMembership, CompactClassFamilyIndex, CompactModuleClassProjection, CompactModuleClassProjectionFamily, CompactRepeatedKeyedFamilyRoot, DeclaredFamilyBase, LatentRosterMatch, LatentRosterObservation, ModuleNominalBindingAuthority, RegistryLookupShape, RegistryLookupStyle, build_compact_class_family_index, repository_settled_projections
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority, sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ClassAliasProperty, ConstantProperty
from nominal_refactor_advisor.detectors._substrate_support import _IGNORED_ANCESTOR_NAMES, _class_methods, _constant_string, _declared_base_names, _descendant_classes, _direct_assignments, _display_name, _display_names, _is_abstract_class, _is_abstract_method, _is_dataclass_class, _is_dataclass_decorator, _method_named
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.implementation_identity import AnswerDeclaration
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.lexical_bindings import CompactParameterKind
from nominal_refactor_advisor.models import CertifiedFindingSpec, DispatchCountMetrics, FindingBuildContext, FindingBuildContextKwargs, FindingMetrics, FindingObligationClass, FindingSpec, HighConfidenceCertifiedFindingSpec, HighConfidenceFindingSpec, MappingMetrics, RefactorFinding, RepeatedMethodMetrics, RequiredRelationDeclaration, SemanticFieldRole, WitnessCarrierMetrics
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.registry_identity import RegistryProtocolMixin
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_algebra import DispatchAxisExpression
from nominal_refactor_advisor.semantic_descent import SemanticDescentGraph
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.semantic_match import NamedValueBinding, as_ast, loaded_nominal_descendants, name_id, named_value_binding, return_call, single_assign_target, single_ast, single_item, single_return_value
from nominal_refactor_advisor.semantic_shape_algebra import InjectiveTypeRegistryProof
from nominal_refactor_advisor.source_location import SourceLineReference, SourceLocation
from nominal_refactor_advisor.taxonomy import AttributedStrEnum, CapabilityTag, CertificationLevel, ConfidenceLevel, ObservationTag
_PIPELINE_ASSIGN_STAGE = 'assign'
_PIPELINE_RETURN_STAGE = 'return'
_TYPE_NAME_LITERAL = 'type'
_EVAL_PARSE_MODE = 'eval'
_CLASS_NAME_TOKEN_PATTERN = '[A-Z]+(?=[A-Z][a-z0-9]|$)|[A-Z]?[a-z0-9]+'
_IDENT_TOKEN_RE = re.compile('[A-Za-z_]\\w*')
_QUOTED_LITERAL_RE = re.compile('(?:\'([^\'\\n\\\\]+)\'|"([^"\\n\\\\]+)")')
_CLASS_DEF_NAME_RE = re.compile('\\bclass\\s+([A-Za-z_]\\w*)\\b')
_TAG_PARAM_NAMES = frozenset({'kind', 'mode', _TYPE_NAME_LITERAL, 'tag', 'backend'})
_GENERIC_FAMILY_CLASS_TOKENS = frozenset({'candidate', 'data', 'entry', 'group', 'item', 'profile', 'record', 'result', 'shape', 'spec'})
_REGISTRY_PROJECTION_POLICY_HINT_TERMS = frozenset({'allow', 'allowed', 'deploy', 'enabled', 'experimental', 'persisted', 'public', 'smoke', 'stable', 'supported'})
FindingSpecT = TypeVar('FindingSpecT', bound=FindingSpec)
FindingSpecSemanticValue: TypeAlias = ConfidenceLevel | CertificationLevel
CompactProjectionItemT = TypeVar('CompactProjectionItemT')
CompactProjectionGroups: TypeAlias = dict[type[CollectedFamily], Sequence[object]]
CompactProjectionContextBuilder: TypeAlias = Callable[[Sequence[object], 'DetectorConfig'], object]
CompactReportContextPromotionPredicate: TypeAlias = Callable[[CompactProjectionGroups, 'DetectorConfig'], bool]
CompactDerivedContextT = TypeVar('CompactDerivedContextT')
CandidateItemT = TypeVar('CandidateItemT')
CompactCandidateContextT = TypeVar('CompactCandidateContextT')
ShapeT = TypeVar('ShapeT')
GroupKeyT = TypeVar('GroupKeyT', bound=Hashable)
CollectedItemT = TypeVar('CollectedItemT')
NamedFunctionCandidateT = TypeVar('NamedFunctionCandidateT')
NamedFunctionProjectorP = ParamSpec('NamedFunctionProjectorP')
NamedFunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
AstNodeCandidateT = TypeVar('AstNodeCandidateT')
AstNodeProjectorP = ParamSpec('AstNodeProjectorP')
AstNodeT = TypeVar('AstNodeT', bound=ast.AST)
_AstValueT = TypeVar('_AstValueT', bound=ast.AST)
_SpecProjectionT = TypeVar('_SpecProjectionT')
CandidateSortKeyPart: TypeAlias = str | int | float | bool | None
CandidateSortKey: TypeAlias = CandidateSortKeyPart | tuple[CandidateSortKeyPart, ...]
NamedFunctionSortKey: TypeAlias = Callable[[NamedFunctionCandidateT], CandidateSortKey] | None
NamedFunctionProjector: TypeAlias = Callable[Concatenate[ParsedModule, str, NamedFunctionNode, NamedFunctionProjectorP], Iterable[NamedFunctionCandidateT]]
CandidateSummaryRenderer: TypeAlias = Callable[[CandidateItemT], str]
CandidateEvidenceRenderer: TypeAlias = Callable[[CandidateItemT], tuple[SourceLocation, ...]]
OptionalCandidateCompressionRenderer: TypeAlias = Callable[[CandidateItemT], CompressionCertificate | None] | None
OptionalCandidateMetricsRenderer: TypeAlias = Callable[[CandidateItemT], FindingMetrics | None] | None
OptionalCandidateValueRenderer: TypeAlias = Callable[[CandidateItemT], SourceLocation | None] | None
ModuleNamedSequenceMap: TypeAlias = dict[str, tuple[int, tuple[ast.AST, ...]]]
NormalizedRoleFieldMap: TypeAlias = tuple[tuple[SemanticFieldRole, tuple[str, ...]], ...]
DetectorCollector: TypeAlias = Callable[..., Sequence[CandidateItemT]]
SourceModuleCandidateCollector: TypeAlias = Callable[[SourceModule, NativePythonSyntaxIndex, 'DetectorConfig'], Sequence[CandidateItemT] | None]

def _zipped_evidence(file_path: str, lines: Sequence[int], symbols: Sequence[str]) -> tuple[SourceLocation, ...]:
    return tuple((SourceLocation(file_path, line, symbol) for line, symbol in zip(lines, symbols, strict=True)))

def _multi_file_zipped_evidence(file_paths: Sequence[str], lines: Sequence[int], symbols: Sequence[str]) -> tuple[SourceLocation, ...]:
    return tuple((SourceLocation(fp, line, symbol) for fp, line, symbol in zip(file_paths, lines, symbols, strict=True)))

@dataclass(frozen=True)
class PositionalForwardingCall:
    callee: ast.expr
    parameter_names: tuple[str, ...]
    argument_names: tuple[str, ...]

    @classmethod
    def from_callable(cls, function: Callable[..., object]) -> PositionalForwardingCall | None:
        return cls.from_function(node) if isinstance((node := NativeDeclaration(function).node), ast.FunctionDef) else None

    @classmethod
    def from_function(cls, function: ast.FunctionDef) -> PositionalForwardingCall | None:
        signature = CompactFunctionSignature.from_arguments(function.args)
        if function.decorator_list or any((p.kind is not CompactParameterKind.POSITIONAL_OR_KEYWORD for p in signature.parameters)) or len(signature.required_names) != len(signature.parameters) or (not (body := statements_without_docstring(function.body))) or (not isinstance(body[-1], ast.Return)) or (not isinstance((call := body[-1].value), ast.Call)) or call.keywords or any((not isinstance(arg, ast.Name) for arg in call.args)): return None
        parameter_names = tuple((p.name for p in signature.parameters))
        argument_names = tuple((arg.id for arg in call.args))
        if not set(argument_names) <= set(parameter_names): return None
        if (prefix := body[:-1]):
            if len(prefix) != 1 or not isinstance(prefix[0], ast.Delete): return None
            targets = prefix[0].targets
            if any((not isinstance(target, ast.Name) for target in targets)): return None
            deleted = tuple((target.id for target in targets))
            if len(set(deleted)) != len(deleted) or not set(deleted) <= set(parameter_names) - set(argument_names) - {n.id for n in ast.walk(call.func) if isinstance(n, ast.Name)}: return None
        return cls(call.func, parameter_names, argument_names)

def _detector_id_value_from_class_name(name: str) -> str | None:
    return None if not name.endswith('Detector') else re.sub('(?<!^)(?=[A-Z])', '_', name.removesuffix('Detector')).lower()

def _has_finding_spec_contract(cls: type[object]) -> bool:
    return True if getattr(cls, 'detector_declaration', None) is not None else any(('finding_spec' in vars(base) for base in cls.__mro__))

def _detector_id_from_class_name(name: str, cls: type[object]) -> str | None:
    return _detector_id_value_from_class_name(name) if _has_finding_spec_contract(cls) else None

class FindingSpecSemanticField(AttributedStrEnum):
    CONFIDENCE = ('confidence', ConfidenceLevel, '_CONFIDENCE')
    CERTIFICATION = ('certification', CertificationLevel, '')
    _semantic_value_type: type[ConfidenceLevel] | type[CertificationLevel]
    _import_name_suffix: str

    @classmethod
    def from_keyword_name(cls, keyword_name: str) -> Self | None:
        try: return cls(keyword_name)
        except ValueError:
            return None

    def semantic_value_from_import_name(self, import_name: str) -> FindingSpecSemanticValue | None:
        return next((value for value in self._semantic_value_type if self.import_name_for_value(value) == import_name), None)

    def import_name_for_value(self, value: FindingSpecSemanticValue) -> str:
        if not isinstance(value, self._semantic_value_type): raise TypeError(f'{value!r} is not a value for {self.value!r}')
        return f'{value.name}{self._import_name_suffix}'

    def default_value(self, defaults: FindingSpecSemanticDefaults) -> FindingSpecSemanticValue: return attrgetter(self.value)(defaults)
FindingSpecSemanticDefaults = declare_record('FindingSpecSemanticDefaults', [('confidence', 'ConfidenceLevel'), ('certification', 'CertificationLevel')], namespace={'value_for_field': lambda self, field_name: field_name.default_value(self)})

@dataclass(frozen=True)
class FindingSpecFactory(Generic[FindingSpecT]):
    spec_type: type[FindingSpecT]
    builder_name: str

    def __call__(self, pattern_id: PatternId, title: str, why: str, capability_gap: str, relation_context: str, capability_tags: tuple[CapabilityTag, ...]=(), observation_tags: tuple[ObservationTag, ...]=()) -> FindingSpecT: return self.spec_type(pattern_id=pattern_id, title=title, why=why, capability_gap=capability_gap, relation_context=relation_context, capability_tags=capability_tags, observation_tags=observation_tags)
    constructor_name = AliasProperty[str]('spec_type.__name__')

    @property
    def semantic_defaults(self) -> FindingSpecSemanticDefaults:
        by_name = {f.name: f for f in fields(self.spec_type)}
        return FindingSpecSemanticDefaults(confidence=by_name[FindingSpecSemanticField.CONFIDENCE.value].default, certification=by_name[FindingSpecSemanticField.CERTIFICATION.value].default)
finding_spec_template = FindingSpecFactory(FindingSpec, 'finding_spec_template')
high_confidence_spec = FindingSpecFactory(HighConfidenceFindingSpec, 'high_confidence_spec')
certified_spec = FindingSpecFactory(CertifiedFindingSpec, 'certified_spec')
high_confidence_certified_spec = FindingSpecFactory(HighConfidenceCertifiedFindingSpec, 'high_confidence_certified_spec')
FINDING_SPEC_FACTORIES = (finding_spec_template, high_confidence_spec, certified_spec, high_confidence_certified_spec)

def finding_spec_factory_for_constructor_name(constructor_name: str) -> FindingSpecFactory | None:
    return next((factory for factory in FINDING_SPEC_FACTORIES if factory.constructor_name == constructor_name), None)

def finding_spec_factory_for_defaults(defaults: FindingSpecSemanticDefaults) -> FindingSpecFactory | None:
    return next((factory for factory in FINDING_SPEC_FACTORIES if factory.semantic_defaults == defaults), None)

def detector_config_option(default: int, help_text: str) -> int:
    return field(default=default, metadata={'cli_help': help_text})

@dataclass(frozen=True)
class DetectorConfig(SemanticRecord):
    min_duplicate_statements: int = detector_config_option(2, 'Minimum statement count for repeated-method detection.')
    min_shared_pipeline_stages: int = 3
    min_string_cases: int = detector_config_option(2, 'Minimum string cases for closed-family dispatch detection.')
    min_builder_keywords: int = detector_config_option(2, 'Minimum keyword count for repeated record-builder detection.')
    min_shared_builder_keywords: int = detector_config_option(3, 'Minimum identical `keyword=value` pairs two constructions of one callee must share to surface a repeated keyword bundle.')
    min_registration_sites: int = detector_config_option(2, 'Minimum manual registration sites before surfacing a class-registration finding.')
    min_reflective_selector_values: int = 2
    min_type_case_functions: int = detector_config_option(3, 'Minimum functions repeating one concrete type case analysis before surfacing it.')
    min_structural_record_classes: int = detector_config_option(3, 'Minimum classes hand-writing one structural record mechanic before surfacing it.')
    min_keyed_family_roots: int = detector_config_option(3, 'Minimum top-level packages repeating one keyed family before surfacing it.')
    min_family_consumers: int = detector_config_option(2, 'Minimum consumers of one implicit contract or keyed registry before surfacing it.')
    min_family_cases: int = detector_config_option(2, 'Minimum cases or descendants of one family before surfacing its hand-kept roster.')
    min_projection_builder_keywords: int = detector_config_option(6, 'Minimum keywords of a projection-only builder (every value a name, attribute or constant) before surfacing it.')
    min_repeated_module_expression_sites: int = detector_config_option(2, 'Minimum sites of one pure module-attribute expression before surfacing a value-owner lead.')
    min_foreign_type_switch_sites: int = detector_config_option(2, "Minimum type tests (isinstance/issubclass, class patterns, type(x) is C) on one foreign module's classes before surfacing a type-switch lead.")
    min_repeated_local_regex_literals: int = detector_config_option(2, 'Minimum shared substantial regex literals before surfacing a local syntax-authority finding.')
    included_detector_ids: tuple[str, ...] = ()
    package_destination_tables: tuple = ()

    def selected_detector_types(self, detector_types: tuple[type[IssueDetector], ...]) -> tuple[type[IssueDetector], ...]:
        if not self.included_detector_ids: return detector_types
        included = frozenset(self.included_detector_ids)
        return tuple((d for d in detector_types if d.detector_id in included))

    @classmethod
    def from_namespace(cls, namespace: argparse.Namespace) -> DetectorConfig:
        return cls()

class DetectorCacheGranularity(AttributedStrEnum):
    _retains_repository_context: bool
    _is_repository_global: bool
    GLOBAL = ('global', True, True)
    PER_MODULE = ('per_module', False, False)
    CONTEXTUAL_MODULE = ('contextual_module', True, False)
    CONTEXTUAL_GLOBAL = ('contextual_global', True, True)
    retains_repository_context = AliasProperty('_retains_repository_context')
    is_repository_global = AliasProperty('_is_repository_global')

    def select_detector_types(self, detector_types: Iterable[type[IssueDetector]]) -> tuple[type[IssueDetector], ...]:
        return tuple((d for d in detector_types if d.cache_granularity is self))

class IssueDetector(RequiredRelationDeclaration, AnswerDeclaration, metaclass=AutoRegisterMeta):
    __registry_config__ = RegistryConfig(registry_dict=LazyDiscoveryDict(), key_attribute='detector_id', key_extractor=_detector_id_from_class_name, skip_if_no_key=True, registry_name='detector', discovery_package=__package__)
    detector_declaration: ClassVar[DetectorDeclaration[object] | None] = None
    detector_id: ClassVar[str | None] = None
    finding_spec: ClassVar[FindingSpec]
    cache_granularity: ClassVar[DetectorCacheGranularity] = DetectorCacheGranularity.GLOBAL
    supports_focused_report_scope: ClassVar[bool] = False
    narrows_focused_context: ClassVar[bool] = False
    _registry_discovered_once: ClassVar[bool] = False
    _cached_raw_detector_types: ClassVar[tuple[type[IssueDetector], ...]] = ()
    _cached_ordered_detector_types: ClassVar[tuple[type[IssueDetector], ...]] = ()

    @classmethod
    def has_finding_spec_contract(cls) -> bool:
        return _has_finding_spec_contract(cls)

    @classmethod
    def prefers_in_process_execution(cls) -> bool:
        return False

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if 'supports_focused_report_scope' not in vars(cls): cls.supports_focused_report_scope = cls.detect_focused_report_scope is not IssueDetector.detect_focused_report_scope
        if 'narrows_focused_context' not in vars(cls):
            cls.narrows_focused_context = getattr(cls, 'focused_target_only_family', None) is not None or any(('focused_context_modules_by_family' in base.__dict__ for base in cls.__mro__ if base is not IssueDetector and base.__name__ != 'CompactMultiModuleProjectionDetectorMixin'))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        return None

    @classmethod
    def allows_unfocused_global_shard(cls) -> bool:
        return not cls.supports_focused_report_scope and (not any((f.focused_report_local_only for f in cls.compact_projection_families())))

    @classmethod
    def carry_forward_projection_families(cls, *, same_report_roots: bool) -> tuple[type[CollectedFamily], ...]:
        return ()

    @classmethod
    def focused_prewarm_plan(cls, modules: ParsedModuleSet, includes_path: Callable[[Path], bool]) -> tuple[ParsedModuleSet, tuple[type[CollectedFamily], ...]] | None:
        return None

    @classmethod
    def report_scope_can_promote(cls, target_modules: ParsedModuleSet, config: DetectorConfig) -> bool:
        return True

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return self.detect(modules, config)

    @classmethod
    def registered_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        detector_registry = cast('dict[str, type[IssueDetector]]', cls.__registry__)
        if cls._registry_discovered_once:
            if (raw_types := tuple(dict.values(detector_registry))) == cls._cached_raw_detector_types: return cls._cached_ordered_detector_types
        else:
            raw_types = tuple(detector_registry.values())
            cls._registry_discovered_once = True
        ordered = cls._ordered_registered_detector_types(raw_types)
        cls._cached_raw_detector_types = raw_types
        cls._cached_ordered_detector_types = ordered
        return ordered

    @classmethod
    def registered_detector_types_with_ids(cls, detector_ids: frozenset[str]) -> tuple[type[IssueDetector], ...]:
        return tuple((d for d in cls.registered_detector_types() if d.effective_detector_id() in detector_ids))

    @staticmethod
    @lru_cache(maxsize=None)
    def _ordered_registered_detector_types(detector_types: tuple[type[IssueDetector], ...]) -> tuple[type[IssueDetector], ...]:
        return sorted_tuple(detector_types, key=lambda item: (item.__module__, vars(item).get('__firstlineno__', 0), item.__qualname__))

    @classmethod
    def registered_detector_type_for_id(cls, detector_id: str) -> type[IssueDetector] | None:
        return cast('dict[str, type[IssueDetector]]', cls.__registry__).get(detector_id)

    @classmethod
    def required_relation_declaration_type(cls) -> type[RequiredRelationDeclaration]:
        for decl in cls.__mro__:
            ns = vars(decl)
            if 'finding_spec' in ns or ns.get('detector_declaration') is not None:
                if not issubclass(decl, RequiredRelationDeclaration): raise TypeError(f'{decl.__name__} supplies finding_spec outside the required-relation declaration hierarchy')
                return decl
        raise TypeError(f'{cls.__name__} has no finding_spec declaration')

    @classmethod
    def resolved_detector_declaration(cls) -> DetectorDeclaration[object] | None:
        if (declaration := cls.detector_declaration) is None: return None
        if not isinstance(declaration, DetectorDeclaration): raise TypeError(f'{cls.__name__}.detector_declaration must be a DetectorDeclaration')
        return declaration

    @classmethod
    @lru_cache(maxsize=None)
    def required_relation_source(cls) -> SourceLocation:
        if (decl := cls.resolved_detector_declaration()) is not None: return decl.source
        decl_type = cls.required_relation_declaration_type()
        if isinstance((declared_loc := decl_type.__dict__.get('_declared_source_location')), tuple) and len(declared_loc) == 2: return SourceLocation(declared_loc[0], declared_loc[1], decl_type.__qualname__)
        if (source_path := inspect.getsourcefile(decl_type)) is None: raise TypeError(f'Cannot recover source for {decl_type.__qualname__}')
        _lines, first_line = inspect.getsourcelines(decl_type)
        return SourceLocation(source_path, first_line, decl_type.__qualname__)

    @classmethod
    def required_relation_pattern_id(cls) -> PatternId:
        return cls.required_relation_finding_spec().pattern_id

    @classmethod
    def required_relation_finding_spec(cls) -> FindingSpec:
        if (decl := cls.resolved_detector_declaration()) is not None: return decl.finding_spec
        return cast(FindingSpec, vars(cls.required_relation_declaration_type())['finding_spec'])

    @classmethod
    def required_relation_for_finding(cls, finding: RefactorFinding) -> FindingObligationClass:
        if (detector_type := cls.registered_detector_type_for_id(finding.detector_id)) is None: raise ValueError(f'Finding {finding.stable_id} names unregistered detector {finding.detector_id!r}; its required relation is unknown.')
        return FindingObligationClass.from_semantics(finding, declaration=detector_type.required_relation_declaration_type())

    @classmethod
    def detector_family_base_names(cls) -> frozenset[str]:
        return frozenset((d.__name__ for d in (cls, *loaded_nominal_descendants(cls))))

    @classmethod
    def ssot_authority_detector_ids(cls) -> frozenset[str]:
        return cls._detector_ids_for_nominal_relation(cls.registered_detector_types(), SsotAuthorityBoundaryDetector)

    @classmethod
    def semantic_mirror_detector_ids(cls) -> frozenset[str]:
        return cls._detector_ids_for_nominal_relation(cls.registered_detector_types(), SemanticMirrorIssueDetector)

    @staticmethod
    @lru_cache(maxsize=None)
    def _detector_ids_for_nominal_relation(detector_types: tuple[type[IssueDetector], ...], relation_type: type[IssueDetector]) -> frozenset[str]:
        return frozenset((did for d in detector_types if (did := d.effective_detector_id()) is not None and issubclass(d, relation_type)))

    @classmethod
    def effective_detector_id(cls) -> str | None:
        return cls.detector_id if cls.detector_id is not None else _detector_id_from_class_name(cls.__name__, cls)

    @classmethod
    def scan_stage(cls, phase: str) -> str:
        return f'{phase}:{cls.effective_detector_id() or cls.__qualname__}'

    @ScanCache.scope()
    def detect(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return self._normalize_findings(self._collect_findings(modules, config), config)

    def detect_with_prepared_projections(self, modules: ParsedModuleSet, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: Mapping[Hashable, object], config: DetectorConfig) -> list[RefactorFinding]:
        return self.detect(modules, config)

    @staticmethod
    def _normalize_findings(findings: list[RefactorFinding], config: DetectorConfig) -> list[RefactorFinding]:
        return sorted(findings, key=lambda f: (f.pattern_id, f.title, f.summary))

    def build_finding(self, summary: str, evidence: tuple[SourceLocation, ...], /, context: FindingBuildContext | None=None, **overrides: Unpack[FindingBuildContextKwargs]) -> RefactorFinding:
        if (detector_id := type(self).effective_detector_id()) is None: raise TypeError(f'{type(self).__name__} has no detector_id')
        return type(self).required_relation_finding_spec().build(detector_id, summary, evidence, context=context, **overrides)

    @abstractmethod
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        raise NotImplementedError

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return ()

    @classmethod
    def implementation_projection_families(cls):
        return ()

    @classmethod
    def dirty_pooled_group_context_builder(cls):
        return None

class SsotAuthorityBoundaryDetector(IssueDetector):

    @staticmethod
    def _normalize_findings(findings: list[RefactorFinding], config: DetectorConfig) -> list[RefactorFinding]:
        normalized = IssueDetector._normalize_findings(findings, config)
        for finding in normalized: finding.required_projection_evidence()
        return normalized
SemanticMirrorIssueDetector = declare_member('SemanticMirrorIssueDetector', (SsotAuthorityBoundaryDetector,))

class PerModuleIssueDetector(IssueDetector):
    cache_granularity: ClassVar[DetectorCacheGranularity] = DetectorCacheGranularity.PER_MODULE

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return [item for module in modules for item in self._findings_for_module(module, config)]

    @abstractmethod
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        raise NotImplementedError

class SourceLocalIssueDetectorMixin(ABC):

    def detect_source(self, module: SourceModule, syntax_index: NativePythonSyntaxIndex, config: DetectorConfig) -> list[RefactorFinding] | None:
        if (findings := self._findings_for_source(module, syntax_index, config)) is None: return None
        if not isinstance(self, IssueDetector): raise TypeError('source-local detector mixin requires IssueDetector')
        return self._normalize_findings(findings, config)

    @abstractmethod
    def _findings_for_source(self, module: SourceModule, syntax_index: NativePythonSyntaxIndex, config: DetectorConfig) -> list[RefactorFinding] | None:
        raise NotImplementedError

class ContextualModuleIssueDetector(IssueDetector):
    cache_granularity: ClassVar[DetectorCacheGranularity] = DetectorCacheGranularity.CONTEXTUAL_MODULE

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return [item for module in modules for item in self.findings_for_module_context(module, modules, config)]

    @classmethod
    @abstractmethod
    def context_signature(cls, modules: ParsedModuleSet, config: DetectorConfig) -> str:
        raise NotImplementedError

    def findings_for_module_context(self, module: ParsedModule, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_module_context(module, modules, config)

    @abstractmethod
    def _findings_for_module_context(self, module: ParsedModule, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        raise NotImplementedError

@dataclass(frozen=True)
class PreparedContextualGlobalAnalysis:
    context_signature: str
    _run: Callable[[], list[RefactorFinding]]

    def findings(self) -> list[RefactorFinding]:
        return self._run()

class ContextualGlobalCacheContract(ABC):
    cache_granularity: ClassVar[DetectorCacheGranularity] = DetectorCacheGranularity.CONTEXTUAL_GLOBAL

    @classmethod
    @abstractmethod
    def context_signature(cls, modules: ParsedModuleSet, config: DetectorConfig) -> str:
        raise NotImplementedError

    def prepare_analysis(self, modules: ParsedModuleSet, config: DetectorConfig) -> PreparedContextualGlobalAnalysis:
        detector = cast(IssueDetector, self)
        return PreparedContextualGlobalAnalysis(type(self).context_signature(modules, config), lambda: detector.detect(modules, config))

    def uses_semantic_descent_graph(self) -> bool:
        return False

@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
def _compact_class_repository_contexts_by_ids() -> dict[tuple[tuple[int, ...], DetectorConfig], tuple[tuple[CompactModuleClassProjection, ...], CompactClassRepositoryContext]]:
    return {}

@ScanCache.cached
def _scan_source_token_cache() -> dict[tuple[str, tuple[tuple[str, int], ...]], tuple[tuple[str, ...], dict[str, tuple[str, ...]]]]:
    return {}

def _cached_inverted_tokens(kind: str, sources_by_mod: Mapping[str, str], extractor: Callable[[str], Iterable[str]]) -> Mapping[str, tuple[str, ...]]:
    cache = _scan_source_token_cache()
    key = (kind, tuple(((mod, id(src)) for mod, src in sources_by_mod.items())))
    if (cached := cache.get(key)) is not None: return cached[1]
    inv: dict[str, list[str]] = {}
    for mod_name, source in sources_by_mod.items():
        for tok in extractor(source): inv.setdefault(tok, []).append(mod_name)
    frozen = {tok: tuple(mods) for tok, mods in inv.items()}
    cache[key] = (tuple(sources_by_mod.values()), frozen)
    return frozen

def cached_identifier_to_modules(sources_by_mod: Mapping[str, str]) -> Mapping[str, tuple[str, ...]]:
    return _cached_inverted_tokens('ident', sources_by_mod, lambda src: set(_IDENT_TOKEN_RE.findall(src)))

def cached_quoted_literal_to_modules(sources_by_mod: Mapping[str, str]) -> Mapping[str, tuple[str, ...]]:

    def _extract(src: str) -> set[str]:
        if "'" not in src and '"' not in src: return set()
        return {m.group(1) or m.group(2) for m in _QUOTED_LITERAL_RE.finditer(src)}
    return _cached_inverted_tokens('quoted', sources_by_mod, _extract)

def cached_class_def_to_modules(sources_by_mod: Mapping[str, str]) -> Mapping[str, tuple[str, ...]]:

    def _extract(src: str) -> set[str]: return set(_CLASS_DEF_NAME_RE.findall(src)) if 'class ' in src or 'class\t' in src else set()
    return _cached_inverted_tokens('class_def', sources_by_mod, _extract)

@dataclass(frozen=True)
class FocusedCompactScopeContext:
    class_index: CompactClassFamilyIndex
    class_projections: tuple[CompactModuleClassProjection, ...]
    target_module_names: frozenset[str]
    target_file_paths: frozenset[str]
    sources_by_mod: Mapping[str, str]
    file_path_by_mod: Mapping[str, str]
    target_items_by_family: Mapping[type[CollectedFamily], tuple[object, ...]]
    config: DetectorConfig
    roots: tuple[Path, ...]

    @cached_property
    def mod_name_by_file_path(self) -> Mapping[str, str]:
        return {fp: mod for mod, fp in self.file_path_by_mod.items()}

    def module_names_for_symbols(self, symbols: Iterable[str]) -> frozenset[str]:
        classes = self.class_index.classes_by_symbol
        return frozenset((indexed.module_name for sym in symbols if (indexed := classes.get(sym)) is not None))

    def _lookup_inverted(self, inv: Mapping[str, tuple[str, ...]], keys: Iterable[str]) -> frozenset[str]:
        out: set[str] = set()
        for key in keys:
            if (mods := inv.get(key)) is not None: out.update(mods)
        return frozenset(out)

    def modules_mentioning_identifiers(self, names: Iterable[str]) -> frozenset[str]:
        return self._lookup_inverted(cached_identifier_to_modules(self.sources_by_mod), names)

    def modules_mentioning_quoted_literals(self, literals: Iterable[str]) -> frozenset[str]:
        return self._lookup_inverted(cached_quoted_literal_to_modules(self.sources_by_mod), literals)

    def modules_defining_classes(self, names: Iterable[str]) -> frozenset[str]:
        return self._lookup_inverted(cached_class_def_to_modules(self.sources_by_mod), names)

@dataclass(frozen=True)
class CompactClassRepositoryContext:
    projections: Sequence[CompactModuleClassProjection]
    config: DetectorConfig
    class_index: CompactClassFamilyIndex
    focused_class_symbols: frozenset[str] | None = None
    _derived: dict[Hashable, object] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_projections(cls, projections: Sequence[CompactModuleClassProjection], config: DetectorConfig) -> CompactClassRepositoryContext:
        raw_tuple = tuple(projections)
        cache = _compact_class_repository_contexts_by_ids() if ScanCache.active() is not None else None
        cache_key = (tuple((id(p) for p in raw_tuple)), config) if cache is not None else None
        if cache is not None and cache_key is not None and ((cached := cache.get(cache_key)) is not None): return cached[1]
        resolved = repository_settled_projections(raw_tuple)
        use_projs = projections if len(resolved) == len(raw_tuple) and all((a is b for a, b in zip(resolved, raw_tuple))) else resolved
        built = cls(projections=resolved, config=config, class_index=build_compact_class_family_index(use_projs))
        if cache is not None and cache_key is not None: cache[cache_key] = (raw_tuple, built)
        return built

    @classmethod
    def from_projection_groups(cls, projections_by_family: CompactProjectionGroups) -> CompactClassRepositoryContext:
        return cls.from_projections(CompactModuleClassProjectionFamily.modules_in(projections_by_family), DetectorConfig())

    @classmethod
    def require(cls, context: object | None) -> CompactClassRepositoryContext:
        if not isinstance(context, cls): raise TypeError('compact class repository context is unavailable')
        return context

    def cached(self, key: Hashable, builder: Callable[[], CompactDerivedContextT]) -> CompactDerivedContextT:
        if key not in self._derived: self._derived[key] = builder()
        return cast(CompactDerivedContextT, self._derived[key])

    @classmethod
    def shared_context_key(cls) -> CompactProjectionContextCacheKey:
        return CompactProjectionContextCacheKey(CompactModuleClassProjectionFamily, cast(CompactProjectionContextBuilder, cls.from_projections))

    def release_derived(self) -> None: self._derived.clear()
CompactProjectionContextCacheKey = declare_record('CompactProjectionContextCacheKey', [('family', 'type[CollectedFamily]'), ('context_builder', 'CompactProjectionContextBuilder')])
CompactProjectionGroupContextCacheKey = declare_record('CompactProjectionGroupContextCacheKey', [('context_builder', 'CompactProjectionGroupContextBuilder')])

class CompactModuleProjectionDetectorMixin(IssueDetector, Generic[CompactProjectionItemT]):
    module_projection_family: ClassVar[type[CollectedFamily]]
    compact_shared_context_builder: ClassVar[CompactProjectionContextBuilder | None] = None
    compact_report_class_header_core_safe: ClassVar[bool] = False
    compact_class_projection_fact: ClassVar[type[object] | None] = None
    compact_report_context_promotion_predicate: ClassVar[CompactReportContextPromotionPredicate | None] = None
    compact_analysis_priority: ClassVar[int] = 0
    pure_compact_projection_function: ClassVar[bool] = True

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (cls.module_projection_family,)

    @classmethod
    def carry_forward_projection_families(cls, *, same_report_roots: bool) -> tuple[type[CollectedFamily], ...]:
        return cls.compact_projection_families() if cls.cache_granularity.is_repository_global else ()

    @classmethod
    def report_scope_can_promote(cls, target_modules: ParsedModuleSet, config: DetectorConfig) -> bool:
        return cls.compact_report_context_can_promote(cls.compact_module_projection_groups(target_modules), config)

    @classmethod
    def compact_report_context_can_promote(cls, target_projections_by_family: CompactProjectionGroups, config: DetectorConfig) -> bool:
        if (predicate := cls.compact_report_context_promotion_predicate) is not None: return predicate(target_projections_by_family, config)
        families = cls.compact_projection_families()
        if len(families) == 1:
            family = families[0]
            if (demand := family.report_demand(target_projections_by_family.get(family, ()), config)) is not None and (not family.report_demand_includes_context(demand)): return False
        return cls.has_required_target_projections(families, target_projections_by_family)

    @classmethod
    def compact_module_projection_groups(cls, modules: Sequence[ParsedModule]) -> CompactProjectionGroups:
        families = cls.compact_projection_families()
        for family in families: CollectedFamilyCacheContext.preload_family_batches(modules, family)
        if len(families) <= 1: return {family: tuple((p for m in modules for p in collect_family_items(m, family))) for family in families}
        grouped: dict[type[CollectedFamily[Any]], list[Any]] = {family: [] for family in families}
        for module in modules:
            for family in families: grouped[family].extend(collect_family_items(module, family))
        return {family: tuple(items) for family, items in grouped.items()}

    @classmethod
    def compact_module_projections(cls, modules: Sequence[ParsedModule]) -> tuple[CompactProjectionItemT, ...]:
        return tuple((cast(CompactProjectionItemT, p) for m in modules for p in collect_family_items(m, cls.module_projection_family)))

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_compact_projection_groups(type(self).compact_module_projection_groups(modules), config)

    def _findings_from_compact_projection_groups(self, projections_by_family: dict[type[CollectedFamily], Sequence[object]], config: DetectorConfig) -> list[RefactorFinding]:
        if len((families := type(self).compact_projection_families())) != 1: raise TypeError(f'{type(self).__name__} must implement its multi-family compact join')
        return self._findings_from_compact_projections(families[0].modules_in(projections_by_family), config)

    def _findings_from_compact_context(self, projections: Sequence[CompactProjectionItemT], context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_compact_projections(projections, config)

    @classmethod
    def builds_single_family_shared_context_for(cls, family: type[CollectedFamily]) -> bool:
        return cls.compact_shared_context_builder is not None and cls.module_projection_family is family

    @classmethod
    def prebuild_in_memory_shared_context(cls, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: MutableMapping[Hashable, object], config: DetectorConfig) -> None:
        if (builder := cls.compact_shared_context_builder) is None or (family := cls.module_projection_family) not in projections_by_family: return
        if (key := CompactProjectionContextCacheKey(family, builder)) not in shared_contexts:
            context = builder(projections_by_family[family], config)
            shared_contexts[key] = context
            if builder is CompactClassRepositoryContext.from_projections:
                shared_contexts.setdefault(CompactProjectionGroupContextCacheKey(CompactClassFamilyIndex.from_projection_groups), CompactClassRepositoryContext.require(context).class_index)

    def detect_with_prepared_projections(self, modules: ParsedModuleSet, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: Mapping[Hashable, object], config: DetectorConfig) -> list[RefactorFinding]:
        if (family := type(self).module_projection_family) not in projections_by_family: return cast(IssueDetector, self).detect(modules, config)
        projections = cast(Sequence[CompactProjectionItemT], projections_by_family[family])
        builder = type(self).compact_shared_context_builder
        context: object | None = None
        if builder is not None:
            key = CompactProjectionContextCacheKey(family, builder)
            context = shared_contexts[key] if key in shared_contexts else builder(projections, config)
        return cast(IssueDetector, self)._normalize_findings(self._findings_from_compact_context(projections, context, config), config)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not type(self).narrows_focused_context: return super().detect_focused_report_scope(modules, config, includes_path)
        if not (target_modules := tuple((m for m in modules.modules if includes_path(m.path)))): return []
        families = type(self).compact_projection_families()
        target_module_names = frozenset((m.module_name for m in target_modules))
        target_file_paths = frozenset((m.file_path for m in target_modules))
        CollectedFamilyCacheContext.preload_family_batches(modules.modules, CompactModuleClassProjectionFamily)
        class_projections = cast(tuple[CompactModuleClassProjection, ...], tuple((p for m in modules.modules for p in collect_family_items(m, CompactModuleClassProjectionFamily))))
        class_index = CompactClassFamilyIndex.from_projection_groups({CompactModuleClassProjectionFamily: class_projections})
        non_class_families = tuple((f for f in families if f is not CompactModuleClassProjectionFamily))
        for family in non_class_families: CollectedFamilyCacheContext.preload_family_batches(target_modules, family)
        target_items_by_family: dict[type[CollectedFamily], tuple[object, ...]] = {family: tuple((item for m in target_modules for item in collect_family_items(m, family))) for family in non_class_families}
        scope_context = FocusedCompactScopeContext(class_index=class_index, class_projections=class_projections, target_module_names=target_module_names, target_file_paths=target_file_paths, sources_by_mod={m.module_name: m.source for m in modules.modules}, file_path_by_mod={m.module_name: m.file_path for m in modules.modules}, target_items_by_family=target_items_by_family, config=config, roots=tuple(dict.fromkeys((m.path.parent for m in target_modules))))
        if (narrowing := type(self).focused_context_modules_by_family(scope_context)) is not None and len(narrowing) == 0: return []
        grouped: CompactProjectionGroups = {}
        for family in families:
            if family is CompactModuleClassProjectionFamily:
                grouped[family] = class_projections
                continue
            if (req_mods := (None if narrowing is None else narrowing.get(family, None))) is None: needed_modules = modules.modules
            else:
                needed_names = req_mods | target_module_names
                needed_modules = tuple((m for m in modules.modules if m.module_name in needed_names))
            CollectedFamilyCacheContext.preload_family_batches(needed_modules, family)
            grouped[family] = tuple((item for m in needed_modules for item in collect_family_items(m, family)))
        return [finding for finding in self.detect_with_prepared_projections(modules, grouped, {CompactProjectionGroupContextCacheKey(CompactClassFamilyIndex.from_projection_groups): class_index}, config) if any((loc.file_path in target_file_paths for loc in finding.evidence))]

    @abstractmethod
    def _findings_from_compact_projections(self, projections: Sequence[CompactProjectionItemT], config: DetectorConfig) -> list[RefactorFinding]:
        raise NotImplementedError

    @classmethod
    def has_required_target_projections(cls, families, target_projections_by_family):
        return True

    @classmethod
    def implementation_projection_families(cls): return cls.compact_projection_families()
RequireAnyTargetProjectionMixin = declare_member('RequireAnyTargetProjectionMixin', has_required_target_projections=classmethod(lambda cls, families, target_projections_by_family: any((target_projections_by_family.get(f, ()) for f in families))))
ImpureFocusedCompactProjectionMixin = declare_member('ImpureFocusedCompactProjectionMixin', pure_compact_projection_function=False, supports_focused_report_scope=True, carry_forward_projection_families=classmethod(lambda cls, *, same_report_roots: ()))

class CompactMultiModuleProjectionDetectorMixin(CompactModuleProjectionDetectorMixin[object]):
    module_projection_families: ClassVar[tuple[type[CollectedFamily], ...]]
    compact_shared_group_context_builder: ClassVar[staticmethod[[CompactProjectionGroups], object] | None] = None
    focused_target_only_family: ClassVar[type[CollectedFamily] | None] = None

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if (fam := cls.focused_target_only_family) is None: return None
        items = scope_context.target_items_by_family.get(fam, ())
        has_sites = any((bool(getattr(item, 'sites', item)) for item in items))
        return {fam: scope_context.target_module_names} if has_sites else {}

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        if len((families := cls.module_projection_families)) < 2 or len(set(families)) != len(families): raise TypeError(f'{cls.__name__} requires at least two distinct compact families')
        return families

    @classmethod
    def compact_module_projections(cls, modules: Sequence[ParsedModule]) -> tuple[object, ...]:
        raise TypeError(f'{cls.__name__} requires compact_module_projection_groups()')

    def _findings_from_compact_projections(self, projections: Sequence[object], config: DetectorConfig) -> list[RefactorFinding]:
        raise TypeError(f'{type(self).__name__} requires grouped compact projections')

    @classmethod
    def compact_projection_group_context(cls, projections_by_family: CompactProjectionGroups) -> object | None:
        return None if (builder := cls.compact_shared_group_context_builder) is None else builder(projections_by_family)

    def _findings_from_compact_projection_groups(self, projections_by_family: CompactProjectionGroups, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_compact_projection_groups_context(projections_by_family, type(self).compact_projection_group_context(projections_by_family), config)

    @abstractmethod
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_compact_projection_groups(projections_by_family, config)

    def _stream_findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> CompactFindingStream | None:
        return None

    @classmethod
    def builds_single_family_shared_context_for(cls, family: type[CollectedFamily]) -> bool:
        return False

    @classmethod
    def prebuild_in_memory_shared_context(cls, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: MutableMapping[Hashable, object], config: DetectorConfig) -> None:
        if (builder := cls.compact_shared_group_context_builder) is None: return
        families = cls.compact_projection_families()
        if not all((f in projections_by_family for f in families)): return
        if (key := CompactProjectionGroupContextCacheKey(builder)) not in shared_contexts:
            shared_contexts[key] = builder({f: projections_by_family[f] for f in families})

    def detect_with_prepared_projections(self, modules: ParsedModuleSet, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: Mapping[Hashable, object], config: DetectorConfig) -> list[RefactorFinding]:
        families = type(self).compact_projection_families()
        if not all((f in projections_by_family for f in families)): return cast(IssueDetector, self).detect(modules, config)
        grouped: CompactProjectionGroups = {f: projections_by_family[f] for f in families}
        builder = type(self).compact_shared_group_context_builder
        context: object | None = None
        if builder is not None:
            key = CompactProjectionGroupContextCacheKey(builder)
            context = shared_contexts[key] if key in shared_contexts else builder(grouped)
        return cast(IssueDetector, self)._normalize_findings(self._findings_from_compact_projection_groups_context(grouped, context, config), config)

    @classmethod
    def dirty_pooled_group_context_builder(cls): return cls.compact_shared_group_context_builder
CompactClassIndexMultiProjectionDetector = declare_member('CompactClassIndexMultiProjectionDetector', (CompactMultiModuleProjectionDetectorMixin,), compact_shared_group_context_builder=staticmethod(CompactClassFamilyIndex.from_projection_groups))

class SingleProjectionSpecDetector(CompactClassIndexMultiProjectionDetector, Generic[_SpecProjectionT]):
    supports_focused_report_scope = True
    primary_projection_family: ClassVar[type[CollectedFamily]]
    extra_projection_families: ClassVar[tuple[type[CollectedFamily], ...]] = ()

    def __init_subclass__(cls, **kwargs: object) -> None:
        if (primary := cls.__dict__.get('primary_projection_family')) is not None and 'module_projection_families' not in cls.__dict__: cls.module_projection_families = (primary, *cls.extra_projection_families, CompactModuleClassProjectionFamily)
        super().__init_subclass__(**kwargs)

    @abstractmethod
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[_SpecProjectionT], *args: object) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(self, class_index: CompactClassFamilyIndex, projections: Sequence[_SpecProjectionT], in_scope_paths: frozenset[str], *extra_projections: Sequence[object]) -> list[RefactorFinding]:
        return [self.build_finding(summary, evidence) for summary, evidence in self._match_specs(class_index, projections, *extra_projections, in_scope_paths)]

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._build_all(CompactClassFamilyIndex.require(context), cast(Sequence[_SpecProjectionT], self.primary_projection_family.modules_in(projections_by_family)), frozenset(), *(family.modules_in(projections_by_family) for family in self.extra_projection_families))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (in_scope_paths := frozenset((m.file_path for m in modules.modules if includes_path(m.path)))): return []
        target_modules = modules.modules
        class_index = CompactClassFamilyIndex.from_modules(target_modules)
        for family in (self.primary_projection_family, *self.extra_projection_families): CollectedFamilyCacheContext.preload_family_batches(target_modules, family)
        return self._build_all(class_index, cast(tuple[_SpecProjectionT, ...], tuple((p for m in target_modules for p in collect_family_items(m, self.primary_projection_family)))), in_scope_paths, *(tuple((p for m in target_modules for p in collect_family_items(m, fam))) for fam in self.extra_projection_families))

def path_outside_scope(paths: tuple[str, ...], in_scope_paths: frozenset[str]) -> bool:
    return bool(in_scope_paths) and (not any((path in in_scope_paths for path in paths)))

@dataclass(frozen=True)
class CompactFindingStream:
    finding_count: int
    chunks: Iterator[tuple[RefactorFinding, ...]]

    def __post_init__(self) -> None:
        if self.finding_count < 0:
            raise ValueError('compact finding stream count must be non-negative')

    def __iter__(self) -> Iterator[RefactorFinding]:
        for chunk in self.chunks:
            yield from chunk

class SemanticDescentGraphIssueDetector(ContextualGlobalCacheContract):

    @abstractmethod
    def _collect_findings_from_graph(self, graph: SemanticDescentGraph, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        raise NotImplementedError

    def _collect_focused_findings_from_graph(self, graph: SemanticDescentGraph, modules: ParsedModuleSet, config: DetectorConfig, *, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return [f for f in self._collect_findings_from_graph(graph, modules, config) if any((includes_path(Path(loc.file_path)) for loc in f.evidence))]

    def uses_semantic_descent_graph(self) -> bool:
        return True

class CandidateFindingRendererABC(Generic[CandidateItemT], ABC):

    @abstractmethod
    def build(self, detector: IssueDetector, candidate: CandidateItemT) -> RefactorFinding: raise NotImplementedError
CallableCandidateFindingRenderer = declare_record('CallableCandidateFindingRenderer', [('render', 'Callable[[IssueDetector, CandidateItemT], RefactorFinding]')], _bases=(CandidateFindingRendererABC[CandidateItemT],), namespace={'build': lambda self, detector, candidate: self.render(detector, candidate)})

@dataclass(frozen=True)
class CandidateFindingRenderer(CandidateFindingRendererABC[CandidateItemT]):
    target_finding_type: ClassVar[type[RefactorFinding]] = RefactorFinding
    summary: CandidateSummaryRenderer[CandidateItemT]
    evidence: CandidateEvidenceRenderer[CandidateItemT]
    compression_certificate: OptionalCandidateCompressionRenderer[CandidateItemT] = None
    metrics: OptionalCandidateMetricsRenderer[CandidateItemT] = None
    projection_evidence: OptionalCandidateValueRenderer[CandidateItemT] = None
    authority_evidence: OptionalCandidateValueRenderer[CandidateItemT] = None

    @classmethod
    def presentation_context_tokens(cls) -> frozenset[str]:
        return frozenset((tok for f in fields(cls) for tok in f.name.split('_')))

    def build_context(self, candidate: CandidateItemT) -> FindingBuildContext:
        return FindingBuildContext(compression_certificate=None if self.compression_certificate is None else self.compression_certificate(candidate), metrics=None if self.metrics is None else self.metrics(candidate), projection_evidence=None if self.projection_evidence is None else self.projection_evidence(candidate), authority_evidence=None if self.authority_evidence is None else self.authority_evidence(candidate))

    def build(self, detector: IssueDetector, candidate: CandidateItemT) -> RefactorFinding:
        return detector.build_finding(self.summary(candidate), self.evidence(candidate), self.build_context(candidate))

def single_candidate_evidence(candidate: Any) -> tuple[SourceLocation, ...]:
    return (candidate.evidence,)

def _contextual_global_rows_digest(detector_type: type[IssueDetector], rows: Iterable[tuple[str, ...]]) -> str:
    digest = hashlib.blake2s(digest_size=16)

    def update_text(marker: bytes, value: str) -> None:
        payload = value.encode('utf-8')
        digest.update(marker)
        digest.update(len(payload).to_bytes(8, byteorder='big'))
        digest.update(payload)
    update_text(b'm', detector_type.__module__)
    update_text(b'q', detector_type.__qualname__)
    for row in rows:
        digest.update(b'r')
        digest.update(len(row).to_bytes(8, byteorder='big'))
        for value in row: update_text(b'v', value)
    digest.update(b'e')
    return digest.hexdigest()

def _stable_context_signature_payload(value):
    if isinstance(value, ast.AST): return (type(value).__qualname__, structural_ast_hash(value, include_attributes=True))
    if is_dataclass(value) and (not isinstance(value, type)): return (type(value).__module__, type(value).__qualname__, tuple(((f.name, _stable_context_signature_payload(getattr(value, f.name))) for f in fields(value))))
    if isinstance(value, Path): return value.as_posix()
    if isinstance(value, dict): return tuple(sorted(((_stable_context_signature_payload(k), _stable_context_signature_payload(v)) for k, v in value.items())))
    if isinstance(value, (tuple, list, set, frozenset)): return tuple((_stable_context_signature_payload(item) for item in value))
    return value

def _contextual_global_candidate_signature(detector_type: type[IssueDetector], candidates: Iterable) -> str:
    return _contextual_global_rows_digest(detector_type, ((repr(_stable_context_signature_payload(c)),) for c in candidates))

class RenderedFindingMixin(Generic[CandidateItemT]):
    candidate_type: ClassVar[type[CandidateItemT]]
    finding_renderer: ClassVar[CandidateFindingRendererABC[CandidateItemT] | None] = None

    @classmethod
    def required_candidate_type(cls) -> type[CandidateItemT]:
        if (decl := cast(type[IssueDetector], cls).resolved_detector_declaration()) is not None: return cast(type[CandidateItemT], decl.candidate_type)
        return cls.candidate_type

    @classmethod
    def required_finding_renderer(cls) -> CandidateFindingRendererABC[CandidateItemT]:
        if (decl := cast(type[IssueDetector], cls).resolved_detector_declaration()) is not None: return cast(CandidateFindingRendererABC[CandidateItemT], decl.finding_renderer)
        if (renderer := cls.finding_renderer) is None: raise NotImplementedError
        return renderer

    def _finding_for_candidate(self, candidate: CandidateItemT) -> RefactorFinding:
        return type(self).required_finding_renderer().build(cast(IssueDetector, self), candidate)

class CandidateFindingDetector(PerModuleIssueDetector, RenderedFindingMixin[CandidateItemT], Generic[CandidateItemT]):

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        return [self._finding_for_candidate(candidate) for candidate in self._candidate_items(module, config)]

    @abstractmethod
    def _candidate_items(self, module: ParsedModule, config: DetectorConfig) -> Sequence[CandidateItemT]:
        raise NotImplementedError

class CandidateCollectorScope(StrEnum):
    MODULE = 'module'
    FLATTENED_MODULE = 'flattened_module'
    CROSS_MODULE = 'cross_module'

    @cached_property
    def direct_forwarding_calls(self) -> tuple[PositionalForwardingCall, ...]:
        return tuple((fwd for decl in DerivedCandidateCollectorMixin.registered_collector_base_types() if decl.collector_scope is self if (fwd := PositionalForwardingCall.from_callable(decl._candidate_items)) is not None))

    @property
    def forwarding_detector_type(self) -> type[IssueDetector]:
        return DerivedCandidateCollectorMixin.forwarding_detector_type_for_scope(self)

    @classmethod
    def for_forwarding_base_name(cls, base_name: str) -> tuple[CandidateCollectorScope, ...]: return tuple((scope for scope in cls if scope.forwarding_detector_type.__name__ == base_name))
CandidateCollectorBaseShape = declare_record('CandidateCollectorBaseShape', [('scope', 'CandidateCollectorScope'), ('uses_config', 'bool')])

def _parameterized_base_source(node: ast.AST) -> tuple[str, str] | None:
    if not isinstance(node, ast.Subscript) or (base_name := ClassSymbolResolutionAuthority.declared_base_name(node.value)) is None: return None
    return (base_name, ast.unparse(node.slice))

@dataclass(frozen=True)
class CandidateCollectorBaseReference:
    source_name: str
    declaration: type[DerivedCandidateCollectorMixin] | None

    @classmethod
    def from_node(cls, module: ParsedModule, node: ast.expr, *, line: int) -> CandidateCollectorBaseReference | None:
        if (source_name := ClassSymbolResolutionAuthority.declared_base_name(node)) is None: return None
        qualified_name = ModuleNominalBindingAuthority(module).qualified_name_at(node, line=line)
        return cls(source_name, next((base for base in DerivedCandidateCollectorMixin.registered_collector_base_types() if qualified_name == f'{base.__module__}.{base.__qualname__}'), None))

    @property
    def is_candidate(self) -> bool:
        return self.declaration is not None or self.source_name.rsplit('.', 1)[-1] in DerivedCandidateCollectorMixin.collector_base_names()

    @classmethod
    def require_for_target(cls, module: ParsedModule, node: ast.AST) -> None:
        owner = next((a for a in (node, *module.syntax_index.parent_index.ancestors(node)) if isinstance(a, ast.ClassDef)), None)
        if owner is None or len(owner.bases) != 1: raise ValueError('rewrite requires one nominal collector base')
        if (ref := cls.from_node(module, owner.bases[0], line=owner.lineno)) is None or ref.declaration is None:
            raise ValueError('source does not prove a nominal collector base')

class DerivedCandidateCollectorMixin(Generic[CandidateItemT]):
    detector_declaration: ClassVar[DetectorDeclaration[object] | None] = None
    candidate_collector: ClassVar[DetectorCollector[CandidateItemT]]
    collector_scope: ClassVar[CandidateCollectorScope | None] = None
    collector_uses_config: ClassVar[bool] = False

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if _has_finding_spec_contract(cls) and ('candidate_collector' not in vars(cls) or cls.candidate_collector is None):
            raise TypeError(f'{cls.__name__} must own its candidate_collector declaration')

    @classmethod
    def collector_base_shape(cls) -> CandidateCollectorBaseShape | None:
        return None if cls.collector_scope is None else CandidateCollectorBaseShape(scope=cls.collector_scope, uses_config=cls.collector_uses_config)

    @classmethod
    def registered_collector_base_types(cls) -> tuple[type[DerivedCandidateCollectorMixin], ...]:
        return sorted_tuple((b for b in loaded_nominal_descendants(cls) if 'collector_scope' in vars(b) and b.collector_base_shape() is not None), key=lambda item: item.__name__)

    @classmethod
    def collector_base_types_by_shape(cls) -> dict[CandidateCollectorBaseShape, type[DerivedCandidateCollectorMixin]]:
        return UniqueIdentityIndexAuthority.declarations_by_handle(cls.registered_collector_base_types(), lambda b: cast(CandidateCollectorBaseShape, b.collector_base_shape()))

    @classmethod
    def collector_base_names(cls) -> frozenset[str]:
        return frozenset((b.__name__ for b in cls.collector_base_types_by_shape().values()))

    @classmethod
    def forwarding_detector_type(cls) -> type[IssueDetector]:
        detector_types = tuple((b for b in cls.__bases__ if isinstance(b, type) and issubclass(b, IssueDetector)))
        if len(detector_types) != 1: raise TypeError(f'{cls.__name__} has {len(detector_types)} direct detector bases')
        return detector_types[0]

    @classmethod
    def forwarding_detector_type_for_scope(cls, scope: CandidateCollectorScope) -> type[IssueDetector]:
        detector_types = frozenset((b.forwarding_detector_type() for shape, b in cls.collector_base_types_by_shape().items() if shape.scope is scope))
        if len(detector_types) != 1: raise TypeError(f'Candidate collector scope {scope.value!r} resolves {len(detector_types)} forwarding detector types')
        return next(iter(detector_types))
ModuleCollectorCandidateDetector = declare_member('ModuleCollectorCandidateDetector', (DerivedCandidateCollectorMixin[CandidateItemT], CandidateFindingDetector[CandidateItemT], Generic[CandidateItemT]), collector_scope=CandidateCollectorScope.MODULE, _candidate_items=lambda self, module, config: type(self).candidate_collector(module))
ConfiguredModuleCollectorCandidateDetector = declare_member('ConfiguredModuleCollectorCandidateDetector', (DerivedCandidateCollectorMixin[CandidateItemT], CandidateFindingDetector[CandidateItemT], Generic[CandidateItemT]), collector_scope=CandidateCollectorScope.MODULE, collector_uses_config=True, _candidate_items=lambda self, module, config: type(self).candidate_collector(module, config))
SourceModuleCollectorCandidateDetector = declare_member('SourceModuleCollectorCandidateDetector', (SourceLocalIssueDetectorMixin, ModuleCollectorCandidateDetector[CandidateItemT], Generic[CandidateItemT]), _findings_for_source=lambda self, module, syntax_index, config: None if (cands := type(self).source_candidate_collector(module, syntax_index, config)) is None else [self._finding_for_candidate(c) for c in cands])

class CrossModuleCandidateDetector(ContextualGlobalCacheContract, IssueDetector, RenderedFindingMixin[CandidateItemT], Generic[CandidateItemT]):

    @classmethod
    def context_signature(cls, modules: ParsedModuleSet, config: DetectorConfig) -> str:
        return _contextual_global_candidate_signature(cls, cls()._candidate_items(modules, config))

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_candidates(self._candidate_items(modules, config), config)

    def _findings_for_candidates(self, candidates: Sequence[CandidateItemT], config: DetectorConfig) -> list[RefactorFinding]:
        return [self._finding_for_candidate(c) for c in candidates]

    def prepare_analysis(self, modules: ParsedModuleSet, config: DetectorConfig) -> PreparedContextualGlobalAnalysis:
        if type(self)._collect_findings not in (CrossModuleCandidateDetector._collect_findings, CompactModuleProjectionDetectorMixin._collect_findings): return super().prepare_analysis(modules, config)
        candidates = tuple(self._candidate_items(modules, config))
        return PreparedContextualGlobalAnalysis(_contextual_global_candidate_signature(type(self), candidates), lambda: self._findings_for_candidates(candidates, config))

    @abstractmethod
    def _candidate_items(self, modules: ParsedModuleSet, config: DetectorConfig) -> Sequence[CandidateItemT]: raise NotImplementedError
CrossModuleCollectorCandidateDetector = declare_member('CrossModuleCollectorCandidateDetector', (DerivedCandidateCollectorMixin[CandidateItemT], CrossModuleCandidateDetector[CandidateItemT], Generic[CandidateItemT]), collector_scope=CandidateCollectorScope.CROSS_MODULE, _candidate_items=lambda self, modules, config: type(self).candidate_collector(modules))
ConfiguredCrossModuleCollectorCandidateDetector = declare_member('ConfiguredCrossModuleCollectorCandidateDetector', (DerivedCandidateCollectorMixin[CandidateItemT], CrossModuleCandidateDetector[CandidateItemT], Generic[CandidateItemT]), collector_scope=CandidateCollectorScope.CROSS_MODULE, collector_uses_config=True, _candidate_items=lambda self, modules, config: type(self).candidate_collector(modules, config))

class CompactProjectionCandidateDetector(CompactModuleProjectionDetectorMixin[CompactProjectionItemT], CrossModuleCandidateDetector[CandidateItemT], Generic[CompactProjectionItemT, CandidateItemT]):

    def _candidate_items(self, modules: ParsedModuleSet, config: DetectorConfig) -> Sequence[CandidateItemT]:
        return self._candidates_from_compact_projections(type(self).compact_module_projections(modules), config)

    def _findings_from_compact_projections(self, projections: Sequence[CompactProjectionItemT], config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_candidates(self._candidates_from_compact_projections(projections, config), config)

    @abstractmethod
    def _candidates_from_compact_projections(self, projections: Sequence[CompactProjectionItemT], config: DetectorConfig) -> Sequence[CandidateItemT]:
        raise NotImplementedError

class CompactMultiProjectionCandidateDetector(CompactMultiModuleProjectionDetectorMixin, CrossModuleCandidateDetector[CandidateItemT], Generic[CandidateItemT]):

    def _candidate_items(self, modules: ParsedModuleSet, config: DetectorConfig) -> Sequence[CandidateItemT]:
        groups = type(self).compact_module_projection_groups(modules)
        return self._candidates_from_compact_projection_groups_context(groups, type(self).compact_projection_group_context(groups), config)

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_candidates(self._candidates_from_compact_projection_groups_context(projections_by_family, context, config), config)

    @abstractmethod
    def _candidates_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> Sequence[CandidateItemT]:
        raise NotImplementedError

class CompactContextCandidateDetector(CompactProjectionCandidateDetector[CompactProjectionItemT, CandidateItemT], Generic[CompactProjectionItemT, CompactCandidateContextT, CandidateItemT]):

    def _candidates_from_compact_projections(self, projections: Sequence[CompactProjectionItemT], config: DetectorConfig) -> Sequence[CandidateItemT]:
        return self._candidates_from_compact_context(type(self)._compact_context_from_projections(projections, config), config)

    def _findings_from_compact_context(self, projections: Sequence[CompactProjectionItemT], context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_candidates(self._candidates_from_compact_context(type(self)._compact_context_from_shared(context), config), config)

    @classmethod
    @abstractmethod
    def _compact_context_from_projections(cls, projections: Sequence[CompactProjectionItemT], config: DetectorConfig) -> CompactCandidateContextT:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def _compact_context_from_shared(cls, context: object | None) -> CompactCandidateContextT:
        raise NotImplementedError

    @abstractmethod
    def _candidates_from_compact_context(self, context: CompactCandidateContextT, config: DetectorConfig) -> Sequence[CandidateItemT]: raise NotImplementedError
CompactClassProjectionContextCandidateDetector = declare_member('CompactClassProjectionContextCandidateDetector', (CompactContextCandidateDetector[CompactModuleClassProjection, CompactCandidateContextT, CandidateItemT], Generic[CompactCandidateContextT, CandidateItemT]), module_projection_family=CompactModuleClassProjectionFamily, compact_shared_context_builder=staticmethod(CompactClassRepositoryContext.from_projections))
CompactClassRepositoryCandidateDetector = declare_member('CompactClassRepositoryCandidateDetector', (CompactClassProjectionContextCandidateDetector[CompactClassRepositoryContext, CandidateItemT],), _compact_context_from_projections=classmethod(lambda cls, projections, config: CompactClassRepositoryContext.from_projections(projections, config)), _compact_context_from_shared=classmethod(lambda cls, context: CompactClassRepositoryContext.require(context)))
SortedCandidateItemsMixin = declare_member('SortedCandidateItemsMixin', (DerivedCandidateCollectorMixin[CandidateItemT], Generic[CandidateItemT]), candidate_sort_key=None, _sorted_candidate_items=classmethod(lambda cls, items: items if cls.candidate_sort_key is None else sorted_tuple(items, key=cls.candidate_sort_key)))
FlattenedModuleCollectorCandidateDetector = declare_member('FlattenedModuleCollectorCandidateDetector', (SortedCandidateItemsMixin[CandidateItemT], CrossModuleCandidateDetector[CandidateItemT], Generic[CandidateItemT]), collector_scope=CandidateCollectorScope.FLATTENED_MODULE, _candidate_items=lambda self, modules, config: type(self)._sorted_candidate_items(tuple((item for m in modules for item in type(self).candidate_collector(m)))))
ConfiguredFlattenedModuleCollectorCandidateDetector = declare_member('ConfiguredFlattenedModuleCollectorCandidateDetector', (SortedCandidateItemsMixin[CandidateItemT], CrossModuleCandidateDetector[CandidateItemT], Generic[CandidateItemT]), collector_scope=CandidateCollectorScope.FLATTENED_MODULE, collector_uses_config=True, _candidate_items=lambda self, modules, config: type(self)._sorted_candidate_items(tuple((item for m in modules for item in type(self).candidate_collector(m, config)))))

@dataclass(frozen=True)
class DetectorDeclarationOptions(Generic[CandidateItemT]):
    detector_name_field_name: ClassVar[str] = 'detector_name'
    detector_base_field_name: ClassVar[str] = 'detector_base'
    detector_name: str | None = None
    detector_base: type[IssueDetector] = ModuleCollectorCandidateDetector
    candidate_collector: DetectorCollector[CandidateItemT] | None = None
    source_candidate_collector: SourceModuleCandidateCollector[CandidateItemT] | None = None

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset((item.name for item in fields(cls) if item.init))

    @classmethod
    def explicit_class_field_names(cls) -> frozenset[str]:
        return frozenset({cls.detector_name_field_name, cls.detector_base_field_name})

    @classmethod
    def from_kwargs(cls, options: Mapping[str, Any]) -> DetectorDeclarationOptions[CandidateItemT]:
        if (unknown := (set(options) - cls.field_names())): raise TypeError(f"Unknown detector declaration option(s): {', '.join(sorted(unknown))}")
        return cls(**options)
_DEFAULT_DETECTOR_DECLARATION_OPTIONS = DetectorDeclarationOptions()

@dataclass(frozen=True)
class DetectorDeclaration(Generic[CandidateItemT]):
    detector_id_field_name: ClassVar[str] = 'detector_id'
    finding_spec_field_name: ClassVar[str] = 'finding_spec'
    finding_renderer_field_name: ClassVar[str] = 'finding_renderer'
    candidate_type: type[CandidateItemT]
    finding_spec: FindingSpec
    finding_renderer: CandidateFindingRendererABC[CandidateItemT]
    module_name: str
    declared_at: SourceLineReference
    options: DetectorDeclarationOptions[CandidateItemT] = _DEFAULT_DETECTOR_DECLARATION_OPTIONS

    @property
    def class_name(self) -> str:
        return self.options.detector_name or self.class_name_from_candidate_name(self.candidate_type.__name__)

    @property
    def source(self) -> SourceLocation:
        return SourceLocation(self.declared_at.file_path, self.declared_at.line, self.class_name)

    @classmethod
    def required_class_shell_field_names(cls) -> tuple[str, ...]:
        return (cls.finding_spec_field_name, cls.finding_renderer_field_name)

    @classmethod
    def optional_class_shell_field_names(cls) -> frozenset[str]:
        return DetectorDeclarationOptions.field_names() - DetectorDeclarationOptions.explicit_class_field_names()

    @classmethod
    def derived_class_shell_field_names(cls) -> frozenset[str]:
        return frozenset({cls.detector_id_field_name})

    @classmethod
    def class_shell_field_names(cls) -> frozenset[str]:
        return frozenset(cls.required_class_shell_field_names()) | cls.optional_class_shell_field_names() | cls.derived_class_shell_field_names()

    @staticmethod
    def class_name_from_candidate_name(candidate_type_name: str) -> str:
        return f"{candidate_type_name.removesuffix('Candidate')}Detector"

    def runtime_namespace(self) -> dict[str, Any]:
        return {'__module__': self.module_name, '__firstlineno__': self.declared_at.line, 'detector_declaration': self, **{name: ClassAliasProperty(f'{source_path}.{name}') for source_path, names in (('detector_declaration', self.required_class_shell_field_names()), ('detector_declaration.options', self.optional_class_shell_field_names())) for name in names}}

    def install(self, caller_globals: MutableMapping[str, Any]) -> type[IssueDetector]:
        detector_type = cast(type[IssueDetector], type(self.class_name, (self.options.detector_base,), self.runtime_namespace()))
        caller_globals[self.class_name] = detector_type
        return detector_type

def _install_declared_detector(frame, candidate_type, finding_spec, renderer, detector_options) -> type[IssueDetector]:
    if frame is None: raise RuntimeError('declare_module_detector() requires a caller frame')
    mod_name = frame.f_globals.get('__name__')
    if not isinstance(mod_name, str): raise TypeError('detector module namespace requires string __name__')
    decl = DetectorDeclaration(candidate_type, finding_spec, renderer, mod_name, SourceLineReference.of_frame(frame), DetectorDeclarationOptions.from_kwargs(detector_options))
    return decl.install(frame.f_globals)

def declare_module_detector(candidate_type: type[CandidateItemT], finding_spec: FindingSpec, finding_renderer: CandidateFindingRendererABC[CandidateItemT], **detector_options: Any) -> type[IssueDetector]:
    frame = inspect.currentframe()
    caller = None if frame is None else frame.f_back
    try: return _install_declared_detector(caller, candidate_type, finding_spec, finding_renderer, detector_options)
    finally:
        del frame, caller

def declare_candidate_rule_detector(candidate_type: type[CandidateItemT], finding_spec: FindingSpec, *, summary: CandidateSummaryRenderer[CandidateItemT], evidence: CandidateEvidenceRenderer[CandidateItemT]=single_candidate_evidence, compression_certificate: OptionalCandidateCompressionRenderer[CandidateItemT]=None, metrics: OptionalCandidateMetricsRenderer[CandidateItemT]=None, projection_evidence: OptionalCandidateValueRenderer[CandidateItemT]=None, authority_evidence: OptionalCandidateValueRenderer[CandidateItemT]=None, **detector_options: Any) -> type[IssueDetector]:
    frame = inspect.currentframe()
    caller = None if frame is None else frame.f_back
    renderer = CandidateFindingRenderer(summary=summary, evidence=evidence, compression_certificate=compression_certificate, metrics=metrics, projection_evidence=projection_evidence, authority_evidence=authority_evidence)
    try: return _install_declared_detector(caller, candidate_type, finding_spec, renderer, detector_options)
    finally:
        del frame, caller

class StaticModulePatternDetector(PerModuleIssueDetector):
    finding_spec: FindingSpec

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        evidence = self._module_evidence(module, config)
        return [] if not evidence else [self.build_finding(self._summary(module, evidence), evidence[:6])]

    @abstractmethod
    def _module_evidence(self, module: ParsedModule, config: DetectorConfig) -> tuple[SourceLocation, ...]:
        raise NotImplementedError

    @abstractmethod
    def _summary(self, module: ParsedModule, evidence: tuple[SourceLocation, ...]) -> str:
        raise NotImplementedError

class GroupedShapeIssueDetector(ContextualGlobalCacheContract, IssueDetector, Generic[ShapeT, GroupKeyT]):

    @classmethod
    def context_signature(cls, modules: ParsedModuleSet, config: DetectorConfig) -> str:
        detector = cls()
        return cls._context_signature_for_shapes(detector, detector._collect_shapes(modules, config))

    @classmethod
    def _context_signature_for_shapes(cls, detector: GroupedShapeIssueDetector[ShapeT, GroupKeyT], shapes: Sequence[ShapeT]) -> str:
        return _contextual_global_rows_digest(cls, sorted(((repr(_stable_context_signature_payload(detector._group_key(s))), repr(_stable_context_signature_payload(s))) for s in shapes)))

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_shapes(self._collect_shapes(modules, config), config)

    def _findings_for_shapes(self, shapes: Sequence[ShapeT], config: DetectorConfig) -> list[RefactorFinding]:
        groups: dict[GroupKeyT, list[ShapeT]] = defaultdict(list)
        for shape in shapes: groups[self._group_key(shape)].append(shape)
        return [f for items in groups.values() if (f := self._finding_from_group(tuple(items), config)) is not None]

    def prepare_analysis(self, modules: ParsedModuleSet, config: DetectorConfig) -> PreparedContextualGlobalAnalysis:
        if type(self).context_signature.__func__ is not GroupedShapeIssueDetector.context_signature.__func__: return super().prepare_analysis(modules, config)
        shapes = tuple(self._collect_shapes(modules, config))
        return PreparedContextualGlobalAnalysis(type(self)._context_signature_for_shapes(self, shapes), lambda: self._findings_for_shapes(shapes, config))

    @abstractmethod
    def _collect_shapes(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[ShapeT]:
        raise NotImplementedError

    @abstractmethod
    def _group_key(self, shape: ShapeT) -> GroupKeyT:
        raise NotImplementedError

    @abstractmethod
    def _finding_from_group(self, shapes: tuple[ShapeT, ...], config: DetectorConfig) -> RefactorFinding | None: raise NotImplementedError
CompactGroupedShapeIssueDetector = declare_member('CompactGroupedShapeIssueDetector', (CompactModuleProjectionDetectorMixin[ShapeT], GroupedShapeIssueDetector[ShapeT, GroupKeyT]), _findings_from_compact_projections=lambda self, projections, config: self._findings_for_shapes(projections, config))

def _typed_family_items(module: ParsedModule, family: type[CollectedFamily], item_type: type[CollectedItemT]) -> tuple[CollectedItemT, ...]:
    items = tuple(collect_family_items(module, family))
    if family.item_type is item_type or all((isinstance(item, item_type) for item in items)): return cast(tuple[CollectedItemT, ...], items)
    raise TypeError(f'Collected items for {family.__name__} did not match {item_type.__name__}')

def _named_function_candidates(module: ParsedModule, projector: NamedFunctionProjector, *projector_args: NamedFunctionProjectorP.args, sort_key: NamedFunctionSortKey[NamedFunctionCandidateT]=None, **projector_kwargs: NamedFunctionProjectorP.kwargs) -> tuple[NamedFunctionCandidateT, ...]:
    gen = (c for qualname, fn in module.syntax_index.named_functions for c in projector(module, qualname, fn, *projector_args, **projector_kwargs))
    return tuple(gen) if sort_key is None else sorted_tuple(gen, key=sort_key)

def _ast_node_candidates(module: ParsedModule, node_type: type[AstNodeT], projector: Callable[Concatenate[ParsedModule, AstNodeT, AstNodeProjectorP], Iterable[AstNodeCandidateT]], *projector_args: AstNodeProjectorP.args, **projector_kwargs: AstNodeProjectorP.kwargs) -> tuple[AstNodeCandidateT, ...]:
    return tuple((c for node in module.syntax_index.instances_of(node_type) for c in projector(module, node, *projector_args, **projector_kwargs)))

def _class_annassign_target_names(node: ast.ClassDef) -> tuple[str, ...]:
    return tuple((stmt.target.id for stmt in node.body if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)))

def _attribute_names_for_roots(node: ast.AST, *, root_names: set[str]) -> tuple[str, ...]:
    return sorted_tuple({n.attr for n in _walk_nodes(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and (n.value.id in root_names)})

def _assigned_self_attr_from_param(node: NamedFunctionNode) -> dict[str, str]:
    param_names = {item.arg for item in (*node.args.posonlyargs, *node.args.args)}
    return {attr: val_name for sub in _walk_nodes(node) if (assign := as_ast(sub, ast.Assign)) is not None if (attr := _self_attr_name(single_assign_target(assign))) is not None if (val_name := name_id(assign.value)) in param_names}

def _method_names(node: ast.ClassDef) -> frozenset[str]:
    return frozenset((item.name for item in FunctionDefinition.within(node.body)))

def _parameter_names(node: NamedFunctionNode) -> tuple[str, ...]:
    return tuple((a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs) if a.arg not in {'self', 'cls'}))

def _annotated_parameter_names(node: NamedFunctionNode) -> frozenset[str]:
    return frozenset((p.arg for p in ParameterAnnotations.of((*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)).annotated if p.arg not in {'self', 'cls'}))

def _shared_record_base_names(node: ast.ClassDef) -> tuple[str, ...]:
    return tuple((name for name in _declared_base_names(node) if name not in _IGNORED_ANCESTOR_NAMES))

def _simple_name_or_attr_expression(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute) and (parent := _simple_name_or_attr_expression(node.value)) is not None: return f'{parent}.{node.attr}'
    return None

def _module_named_value_bindings(module: ParsedModule) -> tuple[NamedValueBinding, ...]:
    return tuple((b for stmt in statements_without_docstring(module.module.body) if (b := named_value_binding(stmt)) is not None))

def _module_level_named_values(module: ParsedModule) -> dict[str, tuple[int, ast.AST]]:
    values: dict[str, tuple[int, ast.AST]] = {}
    for binding in _module_named_value_bindings(module): binding.record_module_value(values)
    return values

def _module_level_named_sequences(module: ParsedModule) -> ModuleNamedSequenceMap:
    return {b.name: (b.line, tuple(b.value.elts)) for b in _module_named_value_bindings(module) if isinstance(b.value, (ast.Tuple, ast.List))}

def _module_level_named_instances(module: ParsedModule, value_type: type[_AstValueT]) -> dict[str, tuple[int, _AstValueT]]:
    return {name: (line, cast(_AstValueT, val)) for name, (line, val) in _module_level_named_values(module).items() if isinstance(val, value_type)}

def _identifier_name_overlap(left_name: str, right_name: str) -> float:
    lt, rt = (CLASS_NAME_ALGEBRA.token_set(left_name), CLASS_NAME_ALGEBRA.token_set(right_name))
    return 0.0 if not lt or not rt else len(lt & rt) / float(min(len(lt), len(rt)))

def _is_empty_dict_expr(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Dict): return not node.keys and (not node.values)
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == 'dict')

def _normalized_semantic_role_fields(field_names: tuple[str, ...]) -> NormalizedRoleFieldMap:
    role_to_fields: dict[SemanticFieldRole, set[str]] = defaultdict(set)
    for fn in field_names:
        for role in SemanticFieldRole.for_field_name(fn): role_to_fields[role].add(fn)
    return tuple(((role, sorted_tuple(fset)) for role, fset in sorted(role_to_fields.items(), key=lambda item: item[0].value)))

def _aliased_field_names_for_role(role: SemanticFieldRole, candidates: tuple[WitnessCarrierClassCandidate, ...]) -> tuple[str, ...]:
    participating = tuple((fnames for c in candidates if (fnames := next((fn for r, fn in c.normalized_role_fields if r is role), ()))))
    if len(participating) < 2: return ()
    aliases = sorted_tuple({fn for fnames in participating for fn in fnames})
    return aliases if len(aliases) >= 2 else ()

def _comparison_dispatch_case(test: ast.AST) -> tuple[str, str] | None:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and (len(test.comparators) == 1) and isinstance(test.ops[0], (ast.Eq, ast.Is)): return (ast.unparse(test.left), ast.unparse(test.comparators[0]))
    return None

def _single_return_case(statements: Sequence[ast.stmt]) -> tuple[ast.AST, int] | None:
    trimmed = statements_without_docstring(list(statements))
    if len(trimmed) == 1 and isinstance(trimmed[0], ast.Return) and (trimmed[0].value is not None): return (trimmed[0].value, trimmed[0].lineno)
    return None

def _case_overlap_ratio(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    return 0.0 if not left or not right else len(set(left) & set(right)) / float(min(len(left), len(right)))

def _axis_dispatch_metrics(literal_cases: tuple[str, ...], dispatch_axis: str, dispatch_site_count: int | None=None) -> DispatchCountMetrics:
    return DispatchCountMetrics(dispatch_site_count=len(literal_cases) if dispatch_site_count is None else dispatch_site_count, dispatch_axis=dispatch_axis, literal_cases=literal_cases)

def _is_upper_snake_identifier(name: str) -> bool:
    return bool(re.fullmatch('[A-Z][A-Z0-9_]*', name))

def _is_classmethod(node: NamedFunctionNode) -> bool:
    return any((ExpressionReference.decoded(dec).terminal_name == 'classmethod' for dec in node.decorator_list))

def _self_attr_name(target: ast.AST | None) -> str | None:
    return target.attr if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and (target.value.id == 'self') else None

def _is_frozen_dataclass(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and _is_dataclass_decorator(dec.func): return next((isinstance(kw.value, ast.Constant) and bool(kw.value.value) for kw in dec.keywords if kw.arg == 'frozen'), False)
        if _is_dataclass_decorator(dec): return False
    return False

def _derive_builder_call_shapes(module: ParsedModule) -> tuple[BuilderCallShape, ...]:
    shapes: list[BuilderCallShape] = []
    module_class_names = module.class_names
    for qualname, fn in module.syntax_index.named_functions:
        owner = qualname.rsplit('.', 1)[0] if '.' in qualname else None
        shapes.extend((s for n in walk_function_body_nodes(fn.body) if isinstance(n, ast.Call) if (s := _builder_call_shape(module, n, owner, fn.name, module_class_names)) is not None))
    return tuple(shapes)
ModuleBuilderCallShapes = declare_record('ModuleBuilderCallShapes', [('shapes', 'tuple[BuilderCallShape, ...]')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls(_derive_builder_call_shapes(parsed_module))), 'calling': lambda self, callee_names: tuple((s for s in self.shapes if s.callee_name in callee_names))})

def _module_builder_call_shapes(module: ParsedModule) -> tuple[BuilderCallShape, ...]:
    return module.fact(ModuleBuilderCallShapes).shapes

def _enum_projection_table_value_summary(value: ast.AST) -> str | None:
    if isinstance(value, ast.Lambda):
        if isinstance(value.body, ast.Attribute): return f'lambda ...: .{value.body.attr}'
        if isinstance(value.body, ast.Subscript): return 'lambda ...: [...]'
        if isinstance(value.body, ast.Name): return f'lambda ...: {value.body.id}'
    if isinstance(value, ast.Attribute): return f'.{value.attr}'
    return value.id if isinstance(value, ast.Name) else None

def _residual_closed_axis_indirection_candidates_for_function(module: ParsedModule, qualname: str, function: NamedFunctionNode, table_by_name: dict[str, EnumProjectionTableCandidate]) -> Iterable[ResidualClosedAxisIndirectionCandidate]:
    axis_expressions_by_table: dict[str, set[str]] = defaultdict(set)
    for node in _walk_nodes(function):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and (node.value.id in table_by_name): axis_expressions_by_table[node.value.id].add(ast.unparse(node.slice))
    for table_name, axis_exprs in axis_expressions_by_table.items():
        table = table_by_name[table_name]
        prefix = f'{table.enum_name}.'
        for axis_expr in sorted(axis_exprs):
            case_names = {op.split('.', 1)[1] for n in _walk_nodes(function) if isinstance(n, ast.Compare) if axis_expr in (ops := (ast.unparse(n.left), *(ast.unparse(c) for c in n.comparators))) for op in ops if op.startswith(prefix)}
            if (shared := tuple((c for c in table.case_names if c in case_names))):
                yield ResidualClosedAxisIndirectionCandidate(file_path=module.file_path, qualname=qualname, line=function.lineno, table_name=table.table_name, table_line=table.line, enum_name=table.enum_name, dispatch_axis_expression=axis_expr, table_case_names=table.case_names, residual_case_names=shared, table_value_summaries=table.value_summaries)

def _residual_closed_axis_indirection_candidates(module: ParsedModule) -> tuple[ResidualClosedAxisIndirectionCandidate, ...]:
    enum_members: dict[str, tuple[str, ...]] = {}
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not PYTHON_ENUM_BASE_AUTHORITY.matches_any(_declared_base_names(node)): continue
        bindings = [(name, val is not None) for name, val in _direct_assignments(node).items()]
        if len((members := PYTHON_ENUM_BASE_AUTHORITY.declared_member_names(bindings))) >= 2: enum_members[node.name] = members
    tables: list[EnumProjectionTableCandidate] = []
    for binding in _module_named_value_bindings(module):
        val = binding.value
        dict_val = val if isinstance(val, ast.Dict) else val.args[0] if isinstance(val, ast.Call) and ExpressionReference.decoded(val.func).terminal_name in {'MappingProxyType', 'dict'} and (len(val.args) == 1) and isinstance(val.args[0], ast.Dict) else None
        if dict_val is None or len(dict_val.keys) < 2: continue
        key_pairs: list[tuple[str, str]] = []
        summaries: list[str] = []
        for k, v in zip(dict_val.keys, dict_val.values, strict=False):
            if k is None or v is None or (chain := ExpressionReference.decoded(k).attribute_chain) is None or (len(chain) != 2) or ((summary := _enum_projection_table_value_summary(v)) is None): break
            key_pairs.append((chain[0], chain[1]))
            summaries.append(summary)
        else:
            enum_names = {e for e, _ in key_pairs}
            case_names = tuple((m for _, m in key_pairs))
            if len(enum_names) == 1 and (enum_name := next(iter(enum_names))) in enum_members and (len(set(case_names)) >= 2): tables.append(EnumProjectionTableCandidate(file_path=module.file_path, table_name=binding.name, line=binding.line, enum_name=enum_name, case_names=case_names, value_summaries=tuple(summaries)))
    tables.sort(key=lambda item: (item.file_path, item.line, item.table_name))
    if not tables: return ()
    return _named_function_candidates(module, _residual_closed_axis_indirection_candidates_for_function, {t.table_name: t for t in tables}, sort_key=lambda item: (item.file_path, item.line, item.qualname, item.table_name))

def witness_carrier_class_candidates(module: ParsedModule) -> tuple[WitnessCarrierClassCandidate, ...]:
    candidates: list[WitnessCarrierClassCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not _is_frozen_dataclass(node) or _is_abstract_class(node): continue
        field_names = _class_annassign_target_names(node)
        role_fields = _normalized_semantic_role_fields(field_names)
        roles = tuple((r for r, _ in role_fields))
        tokens = tuple((t.lower() for t in re.findall(_CLASS_NAME_TOKEN_PATTERN, node.name) if t.lower() not in _GENERIC_FAMILY_CLASS_TOKENS))[-1:]
        if not tokens or len(roles) < 3 or SemanticFieldRole.required_carrier_coordinates() - set(roles) or (not SemanticFieldRole.carrier_naming_roles() & set(roles)): continue
        candidates.append(WitnessCarrierClassCandidate(file_path=module.file_path, line=node.lineno, subject_name=node.name, name_family=field_names, base_names=_shared_record_base_names(node), family_tokens=tokens, normalized_roles=roles, normalized_role_fields=role_fields))
    return tuple(candidates)

def _comprehension_builder_names(module: ParsedModule, family_name: str) -> tuple[str, ...]:
    builder_names: set[str] = set()
    for sub in module.syntax_index.breadth_first_nodes:
        if not isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) or len(sub.generators) != 1: continue
        gen = sub.generators[0]
        if gen.ifs or not isinstance(gen.iter, ast.Name) or gen.iter.id != family_name or (not isinstance(gen.target, ast.Name)): continue
        var = gen.target.id
        roots = (sub.key, sub.value) if isinstance(sub, ast.DictComp) else (sub.elt,)
        for root in roots:
            if root is None: continue
            for nested in _walk_nodes(root):
                if isinstance(nested, ast.Call) and any((isinstance(n, ast.Name) and n.id == var for n in _walk_nodes(nested))):
                    if (cname := ExpressionReference.decoded(nested.func).terminal_name) is not None: builder_names.add(cname)
    return sorted_tuple(builder_names)

def _derived_wrapper_spec_shadow_candidates(module: ParsedModule) -> tuple[DerivedWrapperSpecShadowCandidate, ...]:
    constant_bindings = {name: (line, ast.unparse(val.func) if isinstance(val, ast.Call) else None) for name, (line, val) in _module_level_named_values(module).items() if _is_upper_snake_identifier(name)}
    named_sequences = _module_level_named_sequences(module)
    candidates: list[DerivedWrapperSpecShadowCandidate] = []
    for family_name, (family_line, elements) in sorted(named_sequences.items()):
        if len(elements) < 2 or not all((isinstance(el, ast.Call) for el in elements)): continue
        entry_calls = cast(tuple[ast.Call, ...], elements)
        cnames = {ExpressionReference.decoded(el.func).terminal_name for el in entry_calls}
        if len(cnames) != 1 or None in cnames: continue
        kw_maps = [dict(CallKeywords.of(el.keywords).by_name) for el in entry_calls]
        if any((not km for km in kw_maps)): continue
        common_kws = set.intersection(*(set(km) for km in kw_maps))
        if not common_kws or not (builder_names := _comprehension_builder_names(module, family_name)): continue
        for link_field in sorted(common_kws):
            ref_names = [ref.id for km in kw_maps if isinstance((ref := km[link_field]), ast.Name) and _is_upper_snake_identifier(ref.id)]
            if len(ref_names) != len(kw_maps) or len(set(ref_names)) < 2: continue
            primary_ctors = {ctor for rn in ref_names if (b := constant_bindings.get(rn)) is not None and (ctor := b[1]) is not None}
            if len(primary_ctors) != 1: continue
            primary_consts = tuple(dict.fromkeys(ref_names))
            const_set = set(primary_consts)
            primary_family = next((fn for fn, (_, els) in sorted(named_sequences.items()) if all((isinstance(e, ast.Name) for e in els)) and const_set <= {e.id for e in els}), None)
            evidence = [SourceLocation(module.file_path, family_line, family_name)]
            evidence.extend((SourceLocation(module.file_path, constant_bindings[n][0], n) for n in primary_consts[:3] if n in constant_bindings))
            candidates.append(DerivedWrapperSpecShadowCandidate(file_path=module.file_path, line=family_line, derived_family_name=family_name, derived_constructor_name=next(iter(cnames)), primary_family_name=primary_family, primary_constructor_name=next(iter(primary_ctors)), link_field_name=link_field, primary_constant_names=primary_consts, extra_field_names=sorted_tuple((n for n in common_kws if n != link_field)), builder_names=builder_names, evidence_locations=tuple(evidence[:6])))
            break
    return sorted_tuple(candidates, key=lambda item: (item.file_path, item.line, item.derived_family_name))

def _module_keyed_selection_helper_candidates(module: ParsedModule) -> tuple[ModuleKeyedSelectionHelperCandidate, ...]:
    helper_shapes: list[tuple[str, str, int]] = []
    lookup_shapes: list[tuple[str, int]] = []
    for qualname, fn in module.syntax_index.named_functions:
        if '.' in qualname: continue
        body = statements_without_docstring(fn.body)
        if isinstance((ret := single_return_value(body)), ast.DictComp) and (gen := single_item(ret.generators)) is not None and (not gen.ifs) and isinstance(gen.target, ast.Name):
            tname = gen.target.id
            if isinstance(ret.key, ast.Attribute) and isinstance(ret.key.value, ast.Name) and (ret.key.value.id == tname) and (ret.key.attr == 'key') and isinstance(ret.value, ast.Attribute) and isinstance(ret.value.value, ast.Name) and (ret.value.value.id == tname): helper_shapes.append((fn.name, ret.value.attr, fn.lineno))
        if (try_node := single_ast(body, ast.Try)) is not None:
            ret_sub = as_ast(single_return_value(try_node.body), ast.Subscript)
            handler = single_item(try_node.handlers)
            if ret_sub is not None and name_id(ret_sub.value) is not None and (name_id(ret_sub.slice) is not None) and isinstance(handler, ast.ExceptHandler) and (name_id(handler.type) == 'KeyError') and isinstance(single_item(handler.body), ast.Raise): lookup_shapes.append((fn.name, fn.lineno))
    if not helper_shapes or not lookup_shapes: return ()
    named_sequences = _module_level_named_sequences(module)
    named_calls = _module_level_named_instances(module, ast.Call)
    candidates: list[ModuleKeyedSelectionHelperCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not _is_dataclass_class(node) or len((fnames := _class_annassign_target_names(node))) != 2 or (fnames[0] != 'key'): continue
        sel_field = fnames[1]
        matching_helpers = [h for h in helper_shapes if h[1] == sel_field]
        if not matching_helpers: continue
        rule_tables: list[str] = []
        index_tables: list[str] = []
        evidence = [SourceLocation(module.file_path, node.lineno, node.name)]
        for family_name, (line, els) in sorted(named_sequences.items()):
            if len(els) >= 2 and all((isinstance(e, ast.Call) and ExpressionReference.decoded(e.func).terminal_name == node.name for e in els)):
                if all(('key' in (km := dict(CallKeywords.of(cast(ast.Call, e).keywords).by_name)) and sel_field in km for e in els)):
                    rule_tables.append(family_name)
                    evidence.append(SourceLocation(module.file_path, line, family_name))
        if len(rule_tables) < 2: continue
        helper_names = {h[0] for h in matching_helpers}
        for call_name, (line, call) in sorted(named_calls.items()):
            if ExpressionReference.decoded(call.func).terminal_name in helper_names and call.args and isinstance(call.args[0], ast.Name) and (call.args[0].id in rule_tables):
                index_tables.append(call_name)
                evidence.append(SourceLocation(module.file_path, line, call_name))
        if len(index_tables) >= 2: candidates.append(ModuleKeyedSelectionHelperCandidate(file_path=module.file_path, line=node.lineno, rule_class_name=node.name, selected_field_name=sel_field, helper_function_name=matching_helpers[0][0], lookup_function_name=lookup_shapes[0][0], rule_table_names=tuple(rule_tables), index_table_names=tuple(index_tables), evidence_locations=tuple(evidence[:6])))
    return sorted_tuple(candidates, key=lambda item: (item.file_path, item.line, item.rule_class_name))
_KeyedFamilyAxisSpec = declare_record('_KeyedFamilyAxisSpec', [('file_path', 'str'), ('line', 'int'), ('key_type_name', 'str'), ('case_names', 'tuple[str, ...]'), ('family_name', 'str'), ('family_label', 'str | None'), ('registry_key_attr_name', 'str')], namespace={'shares_family_label_with': lambda self, other: self.family_label is not None and self.family_label == other.family_label})
_ManualSelectorAxisSpec = declare_record('_ManualSelectorAxisSpec', [('file_path', 'str'), ('line', 'int'), ('key_type_name', 'str'), ('case_names', 'tuple[str, ...]'), ('family_name', 'str'), ('selector_method_name', 'str')])

@dataclass(frozen=True)
class _KeyedTableAxisSpec:
    file_path: str
    line: int
    key_type_name: str
    case_names: tuple[str, ...]
    table_name: str
    value_shape_name: str | None

    def value_shape_clause(self) -> str:
        return '' if self.value_shape_name is None else f' of `{self.value_shape_name}` records'

    def name_overlap_with(self, family_name: str) -> float:
        table_overlap = _identifier_name_overlap(self.table_name, family_name)
        return table_overlap if self.value_shape_name is None else max(table_overlap, _identifier_name_overlap(self.value_shape_name, family_name))

def _compact_keyed_family_axis_specs_from_index(class_index: CompactClassFamilyIndex) -> tuple[_KeyedFamilyAxisSpec, ...]:
    specs: list[_KeyedFamilyAxisSpec] = []
    for cls in sorted(class_index.classes_by_symbol.values(), key=lambda item: item.symbol):
        if (key_type := cls.keyed_family_key_type_name) is None or (attr := cls.constant_string_assignment('registry_key_attr')) is None: continue
        cases = sorted_tuple({val for dsym in class_index.descendant_symbols(cls.symbol) if (desc := class_index.class_for(dsym)) is not None if (val := desc.assignments_by_name.get(attr)) is not None})
        if len(cases) < 2: continue
        simple = cls.simple_name
        fname = simple if len(class_index.symbols_by_simple_name.get(simple, ())) <= 1 else cls.symbol
        specs.append(_KeyedFamilyAxisSpec(file_path=cls.file_path, line=cls.line, family_name=fname, key_type_name=key_type, family_label=cls.constant_string_assignment('family_label'), registry_key_attr_name=attr, case_names=cases))
    return tuple(specs)

def _compact_keyed_table_axis_specs(projections: Sequence[CompactModuleClassProjection]) -> tuple[_KeyedTableAxisSpec, ...]:
    return tuple((_KeyedTableAxisSpec(file_path=a.file_path, line=a.line, table_name=a.table_name, key_type_name=a.key_type_name, case_names=a.case_names, value_shape_name=a.value_shape_name) for p in projections for a in p.keyed_table_axes))

def _compact_manual_selector_axis_specs(projections: Sequence[CompactModuleClassProjection]) -> tuple[_ManualSelectorAxisSpec, ...]:
    return tuple((_ManualSelectorAxisSpec(file_path=a.file_path, line=a.line, family_name=a.family_name, selector_method_name=a.selector_method_name, key_type_name=a.key_type_name, case_names=a.case_names) for p in projections for a in p.manual_selector_axes))

def _parallel_keyed_table_and_family_candidates_from_specs(family_specs: Sequence[_KeyedFamilyAxisSpec], table_specs: Sequence[_KeyedTableAxisSpec]) -> tuple[ParallelKeyedTableAndFamilyCandidate, ...]:
    by_file: dict[str, list[_KeyedFamilyAxisSpec]] = defaultdict(list)
    for fs in family_specs: by_file[fs.file_path].append(fs)
    candidates: list[ParallelKeyedTableAndFamilyCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for ts in table_specs:
        for fs in by_file.get(ts.file_path, ()):
            if ts.key_type_name != fs.key_type_name or len((shared := sorted_tuple(set(ts.case_names) & set(fs.case_names)))) < 2 or _case_overlap_ratio(ts.case_names, fs.case_names) < 0.8 or (ts.name_overlap_with(fs.family_name) < 0.5): continue
            key = (ts.file_path, ts.table_name, fs.family_name)
            if key not in seen:
                seen.add(key)
                candidates.append(ParallelKeyedTableAndFamilyCandidate(table=ts, family_name=fs.family_name, family_line=fs.line, shared_case_names=shared))
    return sorted_tuple(candidates, key=lambda item: (item.file_path, item.key_type_name, item.table_name, item.family_name))

def _parallel_keyed_axis_family_candidates_from_specs(specs: Sequence[_KeyedFamilyAxisSpec]) -> tuple[ParallelKeyedAxisFamilyCandidate, ...]:
    candidates: list[ParallelKeyedAxisFamilyCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for i, left in enumerate(specs):
        for right in specs[i + 1:]:
            if left.file_path == right.file_path or left.key_type_name != right.key_type_name or left.registry_key_attr_name != right.registry_key_attr_name: continue
            if len((shared := sorted_tuple(set(left.case_names) & set(right.case_names)))) < 2: continue
            case_score = _case_overlap_ratio(left.case_names, right.case_names)
            name_score = _identifier_name_overlap(left.family_name, right.family_name)
            if not left.shares_family_label_with(right) and (case_score < 0.8 or name_score < 0.6): continue
            key = (*sorted_tuple((left.family_name, right.family_name)), left.key_type_name)
            if key not in seen:
                seen.add(key)
                candidates.append(ParallelKeyedAxisFamilyCandidate(key_type_name=left.key_type_name, left=KeyedAxisFamilySite(file_path=left.file_path, line=left.line, family_name=left.family_name, family_label=left.family_label), right=KeyedAxisFamilySite(file_path=right.file_path, line=right.line, family_name=right.family_name, family_label=right.family_label), shared_case_names=shared, case_overlap_ratio=case_score, name_overlap_ratio=name_score))
    return sorted_tuple(candidates, key=lambda item: (item.key_type_name, item.left.file_path, item.left.family_name, item.right.file_path, item.right.family_name))

def _cross_module_axis_shadow_family_candidates_from_specs(authoritative_specs: Sequence[_KeyedFamilyAxisSpec], shadow_specs: Sequence[_ManualSelectorAxisSpec]) -> tuple[CrossModuleAxisShadowFamilyCandidate, ...]:
    candidates: list[CrossModuleAxisShadowFamilyCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for auth in authoritative_specs:
        for shad in shadow_specs:
            if auth.file_path == shad.file_path or auth.key_type_name != shad.key_type_name or len((shared := sorted_tuple(set(auth.case_names) & set(shad.case_names)))) < 2: continue
            key = (auth.family_name, shad.family_name, auth.key_type_name)
            if key not in seen:
                seen.add(key)
                candidates.append(CrossModuleAxisShadowFamilyCandidate(key_type_name=auth.key_type_name, authoritative=AxisFamilySite(file_path=auth.file_path, line=auth.line, family_name=auth.family_name), shadow=AxisFamilySite(file_path=shad.file_path, line=shad.line, family_name=shad.family_name), selector_method_name=shad.selector_method_name, shared_case_names=shared))
    return sorted_tuple(candidates, key=lambda item: (item.key_type_name, item.authoritative.file_path, item.shadow.file_path))

def _residual_closed_axis_branching_candidates_from_compact_specs(projections: Sequence[CompactModuleClassProjection], keyed_family_specs: tuple[_KeyedFamilyAxisSpec, ...]) -> tuple[ResidualClosedAxisBranchingCandidate, ...]:
    by_key: dict[str, list[_KeyedFamilyAxisSpec]] = defaultdict(list)
    for spec in keyed_family_specs: by_key[spec.key_type_name].append(spec)
    if not by_key: return ()
    candidates: list[ResidualClosedAxisBranchingCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for proj in projections:
        for fn in proj.closed_axis_branch_functions:
            if '/tests/' in fn.file_path: continue
            for axis in fn.axes:
                if not (specs := by_key.get(axis.key_type_name, ())) or any((s.file_path == fn.file_path for s in specs)): continue
                if not (shared := sorted_tuple(set(axis.case_names) & {c for s in specs for c in s.case_names})): continue
                ident = (fn.file_path, fn.qualname, axis.key_type_name)
                if ident not in seen:
                    seen.add(ident)
                    candidates.append(ResidualClosedAxisBranchingCandidate(key_type_name=axis.key_type_name, file_path=fn.file_path, line=fn.line, qualname=fn.qualname, branch_site_count=axis.branch_site_count, case_names=shared, authoritative_families=sorted_tuple(((s.family_name, s.file_path, s.line) for s in specs))))
    return sorted_tuple(candidates, key=lambda item: (item.key_type_name, item.file_path, item.line, item.qualname))

def _registry_maturity_missing_signals(*, registered_case_count: int, lookup_method_names: tuple[str, ...], consumer_count: int, min_case_count: int, min_consumer_count: int) -> tuple[str, ...]:
    missing: list[str] = []
    if registered_case_count < min_case_count: missing.append('registered_case_axis')
    if not lookup_method_names: missing.append('lookup_lifecycle')
    if consumer_count < min_consumer_count: missing.append('consumer_fanout')
    return tuple(missing)
RegistryProjectionMaterialization = StrEnum('RegistryProjectionMaterialization', {'MODULE_ALL_TUPLE': 'module_all_tuple', 'MAPPING_LITERAL': 'mapping_literal', 'PYTEST_PARAM_TUPLE': 'pytest_param_tuple', 'CHOICES_TUPLE': 'choices_tuple', 'SORTED_TUPLE': 'sorted_tuple'}, module=__name__)

@dataclass(frozen=True)
class RegistryProjectionSurfaceEvidence:
    surface_name: str
    shared_key_names: tuple[str, ...]
    shared_type_names: tuple[str, ...]
    has_key_to_type_pairs: bool
    has_type_to_key_pairs: bool

    def is_test_surface(self, file_path: str) -> bool:
        path = Path(file_path)
        stem = path.stem.lower()
        return 'tests' in tuple((p.lower() for p in path.parts)) or stem.startswith('test_') or stem.endswith('_test')

    @property
    def normalized_surface_name(self) -> str:
        return self.surface_name.lower()

    def normalized_module_stem(self, file_path: str) -> str:
        return Path(file_path).stem.lower()

class RegistryProjectionRole(AttributedStrEnum):
    _terms: tuple[str, ...] = nonmember(())
    _roster_materialization: RegistryProjectionMaterialization = nonmember(RegistryProjectionMaterialization.SORTED_TUPLE)
    _test_surface: bool = nonmember(False)
    SERIALIZER_MAP = ('serializer_map', ('serial', 'deserial', 'codec', 'encode', 'decode'))
    CONFIG_CHOICES = ('config_choices', ('config', 'setting', 'schema', 'validation'), RegistryProjectionMaterialization.CHOICES_TUPLE)
    CLI_CHOICES = ('cli_choices', ('cli', 'arg', 'command'), RegistryProjectionMaterialization.CHOICES_TUPLE)
    DOCS_CATALOG = ('docs_catalog', ('docs', 'doc', 'catalog', 'index'))
    UI_OPTIONS = ('ui_options', ('ui', 'view', 'menu', 'dropdown'), RegistryProjectionMaterialization.CHOICES_TUPLE)
    TEST_PARAMS = ('test_params', (), RegistryProjectionMaterialization.PYTEST_PARAM_TUPLE, True)
    OPTION_ROSTER = ('option_roster',)
    LOOKUP_PROJECTION = ('lookup_projection',)
    REGISTRY_PROJECTION = ('registry_projection',)
    roster_materialization = AliasProperty('_roster_materialization')

    def claims_surface_name(self, evidence: RegistryProjectionSurfaceEvidence) -> bool:
        return bool(self._terms and any((term in evidence.normalized_surface_name for term in self._terms)))

    def claims_module(self, evidence: RegistryProjectionSurfaceEvidence, *, file_path: str) -> bool:
        return self._test_surface and evidence.is_test_surface(file_path) or bool(self._terms and any((term in evidence.normalized_module_stem(file_path) for term in self._terms)))

    @classmethod
    def for_surface(cls, evidence: RegistryProjectionSurfaceEvidence, *, file_path: str, default: Self) -> Self | None:
        if (name_roles := tuple((r for r in cls if r.claims_surface_name(evidence)))): return single_item(name_roles)
        if (mod_roles := tuple((r for r in cls if r.claims_module(evidence, file_path=file_path)))): return single_item(mod_roles)
        return default

class RegistryProjectionSurfaceKind(AttributedStrEnum):
    _claims_surface: Callable[[RegistryProjectionSurfaceEvidence], bool]
    _proof_names: Callable[[InjectiveTypeRegistryProof], tuple[str, ...]]
    _shared_names: Callable[[RegistryProjectionSurfaceEvidence], tuple[str, ...]]
    _default_role: RegistryProjectionRole
    _fixed_materialization: RegistryProjectionMaterialization | None
    EXPORT_ROSTER = ('export_roster', lambda e: e.surface_name == '__all__' and bool(e.shared_type_names), lambda p: p.registered_type_names, lambda e: e.shared_type_names, RegistryProjectionRole.REGISTRY_PROJECTION, RegistryProjectionMaterialization.MODULE_ALL_TUPLE)
    KEY_ROSTER = ('key_roster', lambda e: bool(e.shared_key_names) and (not e.shared_type_names) and (not e.has_key_to_type_pairs) and (not e.has_type_to_key_pairs), lambda p: p.key_names, lambda e: e.shared_key_names, RegistryProjectionRole.OPTION_ROSTER, None)
    TYPE_ROSTER = ('type_roster', lambda e: e.surface_name != '__all__' and bool(e.shared_type_names) and (not e.has_key_to_type_pairs) and (not e.has_type_to_key_pairs), lambda p: p.registered_type_names, lambda e: e.shared_type_names, RegistryProjectionRole.OPTION_ROSTER, None)
    KEY_TO_TYPE_INDEX = ('key_to_type_index', lambda e: e.has_key_to_type_pairs, lambda p: p.key_names, lambda e: e.shared_key_names, RegistryProjectionRole.LOOKUP_PROJECTION, RegistryProjectionMaterialization.MAPPING_LITERAL)
    TYPE_TO_KEY_INDEX = ('type_to_key_index', lambda e: e.has_type_to_key_pairs, lambda p: p.registered_type_names, lambda e: e.shared_type_names, RegistryProjectionRole.LOOKUP_PROJECTION, RegistryProjectionMaterialization.MAPPING_LITERAL)
    default_role = AliasProperty('_default_role')

    def claims(self, evidence: RegistryProjectionSurfaceEvidence) -> bool:
        return self._claims_surface(evidence)

    @classmethod
    def for_evidence(cls, evidence: RegistryProjectionSurfaceEvidence) -> Self | None:
        return single_item(tuple((sk for sk in cls if sk.claims(evidence))))

    def materialization_for(self, role: RegistryProjectionRole) -> RegistryProjectionMaterialization:
        return self._fixed_materialization or role.roster_materialization

    def coverage_coordinates(self, proof: InjectiveTypeRegistryProof, evidence: RegistryProjectionSurfaceEvidence) -> tuple[int, int]:
        return (max(len(self._proof_names(proof)), 1), len(self._shared_names(evidence)))

def _registry_projection_surface_candidate(*, file_path: str, fact: KeyedRegistryAxisFact, evidence: RegistryProjectionSurfaceEvidence, line: int, surface_kind: RegistryProjectionSurfaceKind, projected_names: tuple[str, ...]) -> RegistryProjectionSurfaceCandidate | None:
    if (role := RegistryProjectionRole.for_surface(evidence, file_path=file_path, default=surface_kind.default_role)) is None: return None
    lowered = evidence.surface_name.lower()
    hint = next((term for term in sorted(_REGISTRY_PROJECTION_POLICY_HINT_TERMS) if term in lowered), None)
    return RegistryProjectionSurfaceCandidate(file_path=file_path, line=line, registry_class_name=fact.class_name, key_type_name=fact.key_type_name, surface_evidence=evidence, surface_kind=surface_kind, projection_role=role, projected_names=projected_names, subset_policy_hint=hint, injectivity_proof=fact.require_proof())

def _registry_projection_policy_authority_candidates(surface_candidates: Sequence[RegistryProjectionSurfaceCandidate]) -> tuple[RegistryProjectionPolicyAuthorityCandidate, ...]:
    grouped: dict[tuple[str, str, str], list[RegistryProjectionSurfaceCandidate]] = defaultdict(list)
    for c in surface_candidates:
        if (gk := c.subset_policy_group_key()) is not None: grouped[gk].append(c)
    out: list[RegistryProjectionPolicyAuthorityCandidate] = []
    for (reg_cls, key_type, hint), surfaces in sorted(grouped.items()):
        if len(surfaces) < 2: continue
        ordered = sorted_tuple(surfaces, key=lambda item: (item.file_path, item.line, item.surface_evidence.surface_name))
        out.append(RegistryProjectionPolicyAuthorityCandidate(file_path=ordered[0].file_path, line=ordered[0].line, registry_class_name=reg_cls, key_type_name=key_type, policy_hint=hint, surface_names=tuple((s.surface_evidence.surface_name for s in ordered)), surface_roles=sorted_tuple({s.projection_role for s in ordered}), projection_target_names=tuple((s.projection_target_name for s in ordered)), materialization_rules=tuple((s.materialization_rule for s in ordered)), decompression_keys=tuple((s.decompression_key for s in ordered)), file_paths=tuple((s.file_path for s in ordered)), line_numbers=tuple((s.line for s in ordered)), missing_key_names=sorted_tuple({k for s in ordered for k in s.missing_key_names}), missing_type_names=sorted_tuple({t for s in ordered for t in s.missing_type_names})))
    return tuple(out)

def _manual_record_registration_shape(method: NamedFunctionNode) -> tuple[str, str, tuple[str, ...]] | None:
    if not _is_classmethod(method): return None
    body = statements_without_docstring(list(method.body))
    if len(body) < 2 or not isinstance(body[0], ast.If): return None
    membership = ClsRegistryMembership.from_node(body[0].test)
    if membership is None or membership.operator_type is not ast.In: return None
    key_expr = membership.key_expr
    assignment = next((stmt for stmt in body[1:] if RegistryLookupShape.key_expr_from_subscript(single_assign_target(stmt)) == key_expr), None)
    if (call := as_ast(assignment.value if assignment else None, ast.Call)) is None or ExpressionReference.decoded(call.func).terminal_name != 'cls': return None
    ckw = CallKeywords.of(call.keywords)
    key_fields = tuple((kw.name for kw in ckw.named if ast.unparse(kw.value) == key_expr))
    return (key_expr, key_fields[0], tuple(ckw.names)) if len(key_fields) == 1 else None

def _manual_keyed_record_table_group_candidates(module: ParsedModule, config: DetectorConfig) -> tuple[ManualKeyedRecordTableGroupCandidate, ...]:
    classes: list[ManualKeyedRecordTableClassCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not _is_dataclass_class(node) or (not _is_empty_dict_expr(_direct_assignments(node).get('_registry'))): continue
        if (reg_method := _method_named(node, 'register')) is None or (reg_shape := _manual_record_registration_shape(reg_method)) is None: continue
        lookups = [(m, s) for m in _class_methods(node) if _is_classmethod(m) and m.name.startswith('for_') and ((s := RegistryLookupShape.from_method(m)) is not None)]
        if len(lookups) != 1: continue
        lookup_method, lookup_shape = lookups[0]
        key_expr, key_field_name, ctor_fields = reg_shape
        classes.append(ManualKeyedRecordTableClassCandidate(file_path=module.file_path, line=node.lineno, class_name=node.name, register_method_name='register', lookup_method_name=lookup_method.name, lookup_style=lookup_shape.style, key_field_name=key_field_name, key_expr=key_expr, constructor_field_names=ctor_fields))
    if len(classes) < config.min_registration_sites: return ()
    grouped: dict[tuple[str, str], list[ManualKeyedRecordTableClassCandidate]] = defaultdict(list)
    for c in classes: grouped[c.register_method_name, c.lookup_style].append(c)
    return tuple((ManualKeyedRecordTableGroupCandidate(file_path=module.file_path, classes=sorted_tuple(items, key=lambda i: (i.line, i.class_name))) for _, items in sorted(grouped.items()) if len(items) >= config.min_registration_sites))

def _keyed_record_infrastructure_candidates(module: ParsedModule, config: DetectorConfig) -> tuple[KeyedRecordInfrastructureCandidate, ...]:
    return (*_module_keyed_selection_helper_candidates(module), *_manual_keyed_record_table_group_candidates(module, config))

def _returns_tuple_of_self_attributes(method: NamedFunctionNode) -> bool:
    if (returned := _single_return_case(method.body)) is None: return False
    val = returned[0]
    return isinstance(val, ast.Tuple) and all((_self_attr_name(item) is not None for item in val.elts))

def _same_type_constructor_method_names(node: ast.ClassDef, *, include_classmethods: bool, include_instance_methods: bool) -> tuple[str, ...]:
    names: list[str] = []
    for m in _class_methods(node):
        is_cm = _is_classmethod(m)
        if is_cm and (not include_classmethods) or (not is_cm and (not include_instance_methods)): continue
        accepted = ('cls', node.name) if is_cm else (node.name,)
        if (ret := _single_return_case(m.body)) is not None and isinstance(ret[0], ast.Call) and (ExpressionReference.decoded(ret[0].func).terminal_name in accepted): names.append(m.name)
    return sorted_tuple(set(names))

def _manual_structural_record_mechanics_group_candidates(module: ParsedModule, config: DetectorConfig) -> tuple[ManualStructuralRecordMechanicsGroupCandidate, ...]:
    threshold = config.min_structural_record_classes
    classes: list[ManualStructuralRecordMechanicsClassCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not _is_dataclass_class(node) or _is_abstract_class(node): continue
        if not (base_names := _shared_record_base_names(node)) or (validate_m := _method_named(node, 'validate')) is None: continue
        guard_count = sum(((1 if isinstance(n, ast.Attribute) and n.attr in {'ndim', 'shape'} else 0) + (1 if isinstance(n, ast.Compare) and any((isinstance(op, (ast.Lt, ast.LtE, ast.NotEq)) for op in n.ops)) else 0) for n in _walk_nodes(validate_m)))
        if guard_count < 3: continue
        proj_names = sorted_tuple((m.name for m in _class_methods(node) if _returns_tuple_of_self_attributes(m)))
        rt_names = _same_type_constructor_method_names(node, include_classmethods=True, include_instance_methods=False)
        tx_names = tuple((n for n in _same_type_constructor_method_names(node, include_classmethods=False, include_instance_methods=True) if n != 'validate'))
        if proj_names and rt_names and tx_names: classes.append(ManualStructuralRecordMechanicsClassCandidate(file_path=module.file_path, line=node.lineno, class_name=node.name, base_names=base_names, validation_method_name=validate_m.name, projection_method_names=proj_names, roundtrip_method_names=rt_names, transform_method_names=tx_names))
    if len(classes) < threshold: return ()
    grouped: dict[tuple[str, ...], list[ManualStructuralRecordMechanicsClassCandidate]] = defaultdict(list)
    for c in classes: grouped[c.base_names].append(c)
    return tuple((ManualStructuralRecordMechanicsGroupCandidate(file_path=module.file_path, base_names=bnames, classes=sorted_tuple(items, key=lambda i: (i.line, i.class_name))) for bnames, items in sorted(grouped.items()) if len(items) >= threshold and set.intersection(*(set(i.projection_method_names) for i in items)) and set.intersection(*(set(i.roundtrip_method_names) for i in items))))

def _top_level_attribute_aliases(function: NamedFunctionNode) -> dict[str, str]:
    out: dict[str, str] = {}
    for stmt in statements_without_docstring(list(function.body)):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if (expr := _simple_name_or_attr_expression(stmt.value)) is not None and '.' in expr: out[stmt.targets[0].id] = expr
    return out

def _attribute_family_subject_expression(node: ast.AST, *, alias_sources: dict[str, str]) -> str | None:
    expr = alias_sources.get(node.id) if isinstance(node, ast.Name) else _simple_name_or_attr_expression(node)
    return expr if expr is not None and '.' in expr else None

def _flatten_union_member_type_names(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr): return _flatten_union_member_type_names(node.left) + _flatten_union_member_type_names(node.right)
    tname = ExpressionReference.decoded(node).terminal_name
    return () if tname in {None, 'None', 'NoneType'} else (tname,)

def _module_union_type_aliases(module: ParsedModule) -> dict[str, tuple[str, ...]]:
    return {stmt.targets[0].id: names for stmt in module.module.body if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) if len((names := sorted_tuple(set(_flatten_union_member_type_names(stmt.value))))) >= 2}

def _self_cast_alias_names(method: NamedFunctionNode) -> tuple[tuple[str, ...], tuple[str, ...]]:
    aliases: set[str] = set()
    cast_types: set[str] = set()
    for stmt in _walk_nodes(method):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            val = stmt.value
            if isinstance(val, ast.Call) and ExpressionReference.decoded(val.func).terminal_name == 'cast' and (len(val.args) == 2) and (not val.keywords) and isinstance(val.args[1], ast.Name) and (val.args[1].id == 'self'):
                if (tname := ast.unparse(val.args[0])):
                    aliases.add(stmt.targets[0].id)
                    cast_types.add(tname)
    return (sorted_tuple(aliases), sorted_tuple(cast_types))

def _string_dispatch_cases_from_body(body: list[ast.stmt], dispatch_axis_expression: str) -> tuple[str, ...]:
    if not body: return ()
    cases: list[str] = []
    cur: ast.stmt = body[0]
    while isinstance(cur, ast.If):
        if (dc := _comparison_dispatch_case(cur.test)) is None: return ()
        axis, cname = dc
        if axis != dispatch_axis_expression or _constant_string(ast.parse(cname, mode=_EVAL_PARSE_MODE).body) is None: return ()
        cases.append(cname)
        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            cur = cur.orelse[0]
            continue
        break
    return tuple(cases)

def _manual_fiber_tag_candidates(module: ParsedModule) -> tuple[ManualFiberTagCandidate, ...]:
    candidates: list[ManualFiberTagCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef): continue
        methods = {item.name: item for item in FunctionDefinition.within(node.body)}
        if (init_m := methods.get('__init__')) is None: continue
        tag_names = tuple((attr for attr, param in _assigned_self_attr_from_param(init_m).items() if param in _TAG_PARAM_NAMES))
        if not tag_names: continue
        assigned: list[str] = []
        for sub in _walk_nodes(init_m):
            if isinstance(sub, ast.Assign): assigned.extend((a for t in sub.targets if (a := _self_attr_name(t)) is not None))
            elif isinstance(sub, ast.AnnAssign) and (a := _self_attr_name(sub.target)) is not None: assigned.append(a)
        assigned_fields = tuple(dict.fromkeys(assigned))
        for mname, m in methods.items():
            if mname == '__init__' or not m.body: continue
            for tag_name in tag_names:
                cases = _string_dispatch_cases_from_body(m.body, f'self.{tag_name}')
                if len(cases) >= 2 and len(assigned_fields) > len(cases) + 1: candidates.append(ManualFiberTagCandidate(file_path=module.file_path, line=m.lineno, subject_name=node.name, name_family=cases, init_line=init_m.lineno, method_name=mname, tag_name=tag_name, assigned_field_names=assigned_fields))
    return tuple(candidates)

def _shared_abstract_nominal_authority(classes: tuple[ast.ClassDef, ...], *, class_lookup: dict[str, ast.ClassDef]) -> bool:

    def abstract_lineage(node: ast.ClassDef) -> set[str]:
        lineage: set[str] = set()
        seen: set[str] = set()
        stack = [node.name]
        while stack:
            if (cur := stack.pop()) in seen or cur in _IGNORED_ANCESTOR_NAMES: continue
            seen.add(cur)
            if (cn := class_lookup.get(cur)) is None: continue
            if _is_abstract_class(cn): lineage.add(cur)
            stack.extend((b for b in _declared_base_names(cn) if b not in seen))
        return lineage
    sets = [abstract_lineage(n) for n in classes]
    return bool(sets) and all(sets) and bool(set.intersection(*sets))

def _structural_confusability_candidates_for_function(module: ParsedModule, qualname: str, function: NamedFunctionNode, class_nodes: Sequence[ast.ClassDef], class_lookup: dict[str, ast.ClassDef]) -> Iterable[StructuralConfusabilityCandidate]:
    annotated = _annotated_parameter_names(function)
    for param in _parameter_names(function):
        if param in annotated: continue
        obs = sorted_tuple({n.func.attr for n in _walk_nodes(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and (n.func.value.id == param)})
        if len(obs) < 2: continue
        confusable = tuple((n for n in class_nodes if set(obs) <= _method_names(n)))
        if len(confusable) >= 2 and (not _shared_abstract_nominal_authority(confusable, class_lookup=class_lookup)):
            yield StructuralConfusabilityCandidate(file_path=module.file_path, line=function.lineno, subject_name=qualname, name_family=tuple((n.name for n in confusable)), parameter_name=param, observed_method_names=obs)

def _structural_confusability_candidates(module: ParsedModule) -> tuple[StructuralConfusabilityCandidate, ...]:
    class_nodes = [n for n in module.module.body if isinstance(n, ast.ClassDef)]
    return _named_function_candidates(module, _structural_confusability_candidates_for_function, class_nodes, {n.name: n for n in class_nodes})

def _witness_carrier_family_candidates(module: ParsedModule) -> tuple[WitnessCarrierFamilyCandidate, ...]:
    if len((classes := witness_carrier_class_candidates(module))) < 2: return ()
    grouped: dict[str, list[WitnessCarrierClassCandidate]] = defaultdict(list)
    for c in classes:
        for tok in c.family_tokens: grouped[tok].append(c)
    seen: set[tuple[str, ...]] = set()
    findings: list[WitnessCarrierFamilyCandidate] = []
    for _, items in sorted(grouped.items()):
        if len(items) < 3: continue
        ordered = sorted_tuple(items, key=lambda i: (i.line, i.class_name))
        cnames = tuple((i.class_name for i in ordered))
        if cnames in seen or set.intersection(*(set(c.base_names) for c in ordered)): continue
        shared_roles = cast(tuple[SemanticFieldRole, ...], sorted_tuple(set.intersection(*(set(c.normalized_roles) for c in ordered))))
        if len(shared_roles) < 3: continue
        role_fields = tuple(((r, af) for r in SemanticFieldRole.mixin_roles() if (af := _aliased_field_names_for_role(r, ordered))))
        if role_fields:
            seen.add(cnames)
            findings.append(WitnessCarrierFamilyCandidate(file_path=module.file_path, class_names=cnames, line_numbers=tuple((c.line for c in ordered)), shared_role_names=shared_roles, role_field_names=role_fields))
    return tuple(findings)

@dataclass(frozen=True)
class LineWitnessCandidate(RegistryProtocolMixin, SourceLineReference, ABC, metaclass=AutoRegisterMeta):

    @property
    def witness_name(self) -> str:
        return type(self).__name__

    @property
    def evidence(self) -> SourceLocation:
        return SourceLocation(self.file_path, self.line, self.witness_name)

class ModuleCollectedLineWitnessCandidate(LineWitnessCandidate):

    @classmethod
    @abstractmethod
    def from_module(cls, module: ParsedModule) -> tuple[Self, ...]:
        raise NotImplementedError

class ClassDefCollectedLineWitnessCandidate(ModuleCollectedLineWitnessCandidate):

    @classmethod
    @abstractmethod
    def from_class(cls, module: ParsedModule, node: ast.ClassDef) -> tuple[Self, ...]:
        raise NotImplementedError

    @classmethod
    def from_module(cls, module: ParsedModule) -> tuple[Self, ...]: return tuple((c for node in module.module.body if isinstance(node, ast.ClassDef) for c in cls.from_class(module, node)))
EvidenceLocationsWitnessCandidate = declare_record('EvidenceLocationsWitnessCandidate', [('evidence_locations', 'tuple[SourceLocation, ...]')], _bases=(LineWitnessCandidate,), namespace={'evidence': AliasProperty[tuple[SourceLocation, ...]]('evidence_locations')})
ClassLineWitnessCandidate = declare_record('ClassLineWitnessCandidate', [('class_name', 'str')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('class_name')})
FunctionLineWitnessCandidate = declare_record('FunctionLineWitnessCandidate', [('function_name', 'str')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('function_name')})
ClassMethodLineWitnessCandidate = declare_record('ClassMethodLineWitnessCandidate', [('class_name', 'str'), ('method_name', 'str')], _bases=(LineWitnessCandidate,), namespace={'symbol': property(lambda self: f'{self.class_name}.{self.method_name}'), 'witness_name': AliasProperty[str]('symbol')})
WitnessCarrierCandidate = declare_record('WitnessCarrierCandidate', [('subject_name', 'str'), ('name_family', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('subject_name'), 'class_name': AliasProperty[str]('subject_name')})

@dataclass(frozen=True)
class LatentImplementationRosterCandidate(ClassLineWitnessCandidate):
    roster: LatentRosterObservation
    match: LatentRosterMatch
    concrete_class_names: tuple[str, ...]
    key_attr_name: str | None
    base_location: SourceLocation | None = None

    @property
    def evidence_locations(self) -> tuple[SourceLocation, ...]:
        primary = cast(SourceLocation, self.evidence)
        return (primary,) if self.base_location is None else (primary, self.base_location)
ManualConcreteSubclassRosterCandidate = declare_record('ManualConcreteSubclassRosterCandidate', [('registration_site', 'CompactManualSubclassRegistrationSite'), ('consumer_locations', 'tuple[SourceLocation, ...]'), ('concrete_class_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,), namespace={'registry_name': AliasProperty[str]('registration_site.registry_name'), 'consumer_names': property(lambda self: tuple((loc.symbol for loc in self.consumer_locations)))})
PredicateSelectedConcreteFamilyCandidate = declare_record('PredicateSelectedConcreteFamilyCandidate', [('selector_method_name', 'str'), ('predicate_method_name', 'str'), ('context_param_name', 'str'), ('concrete_class_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,))
FragmentedFamilyAuthorityCandidate = declare_record('FragmentedFamilyAuthorityCandidate', [('file_path', 'str'), ('mapping_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('key_family_name', 'str'), ('shared_keys', 'tuple[str, ...]'), ('total_keys', 'tuple[str, ...]')])
FindingAssemblyPipelineCandidate = declare_record('FindingAssemblyPipelineCandidate', [('method_name', 'str'), ('candidate_source_name', 'str'), ('metrics_type_name', 'str | None')], _bases=(WitnessCarrierCandidate,))
GuardedDelegatorCandidate = declare_record('GuardedDelegatorCandidate', [('method_name', 'str'), ('guard_role', 'str'), ('delegate_name', 'str'), ('scope_role', 'str')], _bases=(WitnessCarrierCandidate,))
StructuralObservationPropertyCandidate = declare_record('StructuralObservationPropertyCandidate', [('property_name', 'str'), ('constructor_name', 'str')], _bases=(WitnessCarrierCandidate,), namespace={'keyword_names': AliasProperty[tuple[str, ...]]('name_family')})

@dataclass(frozen=True)
class ClassNameLineNumbersGroup(RegistryProtocolMixin, ABC, metaclass=AutoRegisterMeta):
    class_names: tuple[str, ...]
    line_numbers: tuple[int, ...]

    def evidence_for_file(self, file_path: str) -> tuple[SourceLocation, ...]: return _zipped_evidence(file_path, self.line_numbers, self.class_names)
ClassLineNumbersGroup = declare_record('ClassLineNumbersGroup', [('file_path', 'str')], _bases=(ClassNameLineNumbersGroup,), namespace={'evidence': property(lambda self: self.evidence_for_file(self.file_path))})

@dataclass(frozen=True)
class ClassMethodFamilyCandidate(RegistryProtocolMixin, ABC, metaclass=AutoRegisterMeta):
    file_path: str
    class_name: str
    method_names: tuple[str, ...]
    line_numbers: tuple[int, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]: return tuple((SourceLocation(self.file_path, line, f'{self.class_name}.{m}') for m, line in zip(self.method_names, self.line_numbers, strict=True)))
PropertyAliasHookGroup = declare_record('PropertyAliasHookGroup', [('base_name', 'str'), ('property_name', 'str'), ('returned_attribute', 'str')], _bases=(ClassLineNumbersGroup,), namespace={'repeated_method_metrics': property(lambda self: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(self.class_names), statement_count=1, class_count=len(self.class_names), method_symbols=tuple((f'{cn}.{self.property_name}' for cn in self.class_names))))})
GuardedWrapperSpecPair = declare_record('GuardedWrapperSpecPair', [('file_path', 'str'), ('spec_name', 'str'), ('spec_line', 'int'), ('function_name', 'str'), ('function_line', 'int'), ('constructor_name', 'str'), ('node_types', 'tuple[str, ...]')])
RepeatedBaseBundleCandidate = declare_record('RepeatedBaseBundleCandidate', [('base_names', 'tuple[str, ...]'), ('bundle_width', 'int'), ('class_count', 'int'), ('line_count', 'int')], _bases=(ClassLineNumbersGroup,))
RegisteredUnionSurfaceCandidate = declare_record('RegisteredUnionSurfaceCandidate', [('owner_name', 'str'), ('accessor_name', 'str'), ('root_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,))
ConcreteTypeUnionContractCandidate = declare_record('ConcreteTypeUnionContractCandidate', [('function_name', 'str'), ('parameter_name', 'str'), ('member_type_names', 'tuple[str, ...]'), ('observed_attribute_names', 'tuple[str, ...]'), ('suggested_contract_name', 'str'), ('common_base_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,))
SelfReflectiveBuiltinCandidate = declare_record('SelfReflectiveBuiltinCandidate', [('method_name', 'str'), ('reflective_builtin', 'str')], _bases=(WitnessCarrierCandidate,))
ReflectiveSelfAttributeCandidate = declare_record('ReflectiveSelfAttributeCandidate', [('attribute_name', 'str')], _bases=(SelfReflectiveBuiltinCandidate,))
DynamicSelfFieldSelectionCandidate = declare_record('DynamicSelfFieldSelectionCandidate', [('selector_expression', 'str')], _bases=(SelfReflectiveBuiltinCandidate,))
StringBackedReflectiveNominalLookupCandidate = declare_record('StringBackedReflectiveNominalLookupCandidate', [('method_name', 'str'), ('selector_attr_name', 'str'), ('lookup_kind', 'str'), ('receiver_expression', 'str'), ('concrete_class_names', 'tuple[str, ...]'), ('selector_values', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,))
ConcreteConfigFieldProbeCandidate = declare_record('ConcreteConfigFieldProbeCandidate', [('method_name', 'str'), ('config_attr_name', 'str'), ('config_type_name', 'str'), ('missing_field_names', 'tuple[str, ...]'), ('probe_builtin_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,))
EnumProjectionTableCandidate = declare_record('EnumProjectionTableCandidate', [('enum_name', 'str'), ('case_names', 'tuple[str, ...]'), ('table_name', 'str'), ('value_summaries', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('table_name')})
ResidualClosedAxisIndirectionCandidate = declare_record('ResidualClosedAxisIndirectionCandidate', [('qualname', 'str'), ('table_name', 'str'), ('table_line', 'int'), ('enum_name', 'str'), ('table_case_names', 'tuple[str, ...]'), ('residual_case_names', 'tuple[str, ...]'), ('table_value_summaries', 'tuple[str, ...]')], _bases=(DispatchAxisExpression, LineWitnessCandidate), namespace={'evidence': property(lambda self: (SourceLocation(self.file_path, self.table_line, self.table_name), SourceLocation(self.file_path, self.line, self.qualname)))})
DerivedWrapperSpecShadowCandidate = declare_record('DerivedWrapperSpecShadowCandidate', [('derived_family_name', 'str'), ('derived_constructor_name', 'str'), ('primary_family_name', 'str | None'), ('primary_constructor_name', 'str'), ('link_field_name', 'str'), ('primary_constant_names', 'tuple[str, ...]'), ('extra_field_names', 'tuple[str, ...]'), ('builder_names', 'tuple[str, ...]')], _bases=(EvidenceLocationsWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('derived_family_name')})

class KeyedRecordInfrastructureCandidate(ABC):

    @property
    @abstractmethod
    def finding_summary(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def finding_evidence(self) -> tuple[SourceLocation, ...]:
        raise NotImplementedError

    @property
    @abstractmethod
    def finding_metrics(self) -> MappingMetrics: raise NotImplementedError
ModuleKeyedSelectionHelperCandidate = declare_record('ModuleKeyedSelectionHelperCandidate', [('rule_class_name', 'str'), ('selected_field_name', 'str'), ('helper_function_name', 'str'), ('lookup_function_name', 'str'), ('rule_table_names', 'tuple[str, ...]'), ('index_table_names', 'tuple[str, ...]')], _bases=(EvidenceLocationsWitnessCandidate, KeyedRecordInfrastructureCandidate), namespace={'witness_name': AliasProperty[str]('rule_class_name'), 'finding_summary': property(lambda self: f"`{self.rule_class_name}`, `{self.helper_function_name}`, and `{self.lookup_function_name}` implement a local keyed-selection substrate for {', '.join(self.rule_table_names[:4])} and indexes {', '.join(self.index_table_names[:4])}."), 'finding_evidence': AliasProperty[tuple[SourceLocation, ...]]('evidence'), 'finding_metrics': property(lambda self: MappingMetrics(mapping_site_count=len(self.rule_table_names), field_count=1, mapping_name=self.rule_class_name, field_names=(self.selected_field_name,), source_name=self.helper_function_name, identity_field_names=('key',)))})
AxisFamilySite = declare_record('AxisFamilySite', [('family_name', 'str')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('family_name')})
KeyedAxisFamilySite = declare_record('KeyedAxisFamilySite', [('family_label', 'str | None')], _bases=(AxisFamilySite,))
CrossModuleAxisShadowFamilyCandidate = declare_record('CrossModuleAxisShadowFamilyCandidate', [('key_type_name', 'str'), ('authoritative', 'AxisFamilySite'), ('shadow', 'AxisFamilySite'), ('selector_method_name', 'str'), ('shared_case_names', 'tuple[str, ...]')], namespace={'evidence': property(lambda self: (self.authoritative.evidence, self.shadow.evidence))})

@dataclass(frozen=True)
class ResidualClosedAxisBranchingCandidate(LineWitnessCandidate):
    key_type_name: str
    qualname: str
    branch_site_count: int
    case_names: tuple[str, ...]
    authoritative_families: tuple[tuple[str, str, int], ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]: return (SourceLocation(self.file_path, self.line, self.qualname), *(SourceLocation(fp, ln, fn) for fn, fp, ln in self.authoritative_families))[:6]
ParallelKeyedAxisFamilyCandidate = declare_record('ParallelKeyedAxisFamilyCandidate', [('key_type_name', 'str'), ('left', 'KeyedAxisFamilySite'), ('right', 'KeyedAxisFamilySite'), ('shared_case_names', 'tuple[str, ...]'), ('case_overlap_ratio', 'float'), ('name_overlap_ratio', 'float')], namespace={'evidence': property(lambda self: (self.left.evidence, self.right.evidence)), 'shared_family_label_clause': property(lambda self: f' Both declare family label `{self.left.family_label}`.' if self.left.family_label is not None and self.left.family_label == self.right.family_label else '')})
ParallelKeyedTableAndFamilyCandidate = declare_record('ParallelKeyedTableAndFamilyCandidate', [('table', '_KeyedTableAxisSpec'), ('family_name', 'str'), ('family_line', 'int'), ('shared_case_names', 'tuple[str, ...]')], namespace={'value_shape_clause': property(lambda self: self.table.value_shape_clause()), 'evidence': property(lambda self: (SourceLocation(self.table.file_path, self.table.line, self.table.table_name), SourceLocation(self.table.file_path, self.family_line, self.family_name)))})
DerivedQueryIndexCandidate = declare_record('DerivedQueryIndexCandidate', [('file_path', 'str'), ('function_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('source_expression', 'str'), ('query_key_names', 'tuple[str, ...]'), ('return_expressions', 'tuple[str, ...]'), ('exception_names', 'tuple[str, ...]')], namespace={'evidence_locations': property(lambda self: _zipped_evidence(self.file_path, self.line_numbers, self.function_names))})

@dataclass(frozen=True)
class RepeatedKeyedFamilyCandidate:
    family_base_name: str
    lookup_style: RegistryLookupStyle
    roots: tuple[CompactRepeatedKeyedFamilyRoot, ...]

    @classmethod
    def from_roots(cls, roots: Sequence[CompactRepeatedKeyedFamilyRoot], *, scanned_roots: frozenset[str], minimum_root_count: int) -> tuple[Self, ...]:
        grouped: dict[tuple[tuple[DeclaredFamilyBase, ...], RegistryLookupStyle], list[CompactRepeatedKeyedFamilyRoot]] = defaultdict(list)
        for root in roots: grouped[tuple((b for b in root.family_bases if not b.is_standard_library(scanned_roots))), root.lookup_style].append(root)
        return tuple((cls(family_base_name=', '.join((b.name for b in fam)), lookup_style=style, roots=sorted_tuple(items, key=lambda i: (i.file_path, i.line, i.class_name))) for (fam, style), items in sorted(grouped.items()) if len(items) >= minimum_root_count))

@dataclass(frozen=True)
class KeyedRegistryAxisFact(SourceLineReference):
    key_type_name: str
    registry_key_attr_name: str
    lookup_method_names: tuple[str, ...]
    registered_case_names: tuple[str, ...]
    consumer_symbols: tuple[str, ...]
    class_name: str
    missing_maturity_signals: tuple[str, ...]
    injectivity_proof: InjectiveTypeRegistryProof | None

    def require_proof(self) -> InjectiveTypeRegistryProof:
        if self.injectivity_proof is None: raise ValueError('Registry key equality remains unproved')
        return self.injectivity_proof

    @property
    def is_mature_injective(self) -> bool:
        return (proof := self.injectivity_proof) is not None and (not self.missing_maturity_signals) and proof.is_injective

class KeyedRegistryFactCandidate(ABC):

    @classmethod
    @abstractmethod
    def accepts_fact(cls, fact: KeyedRegistryAxisFact) -> bool:
        raise NotImplementedError

    @classmethod
    def from_facts(cls, facts: Sequence[KeyedRegistryAxisFact]) -> tuple[Self, ...]:
        fnames = tuple((f.name for f in fields(cls)))
        return tuple((cls(**{name: getattr(fact, name) for name in fnames}) for fact in facts if cls.accepts_fact(fact)))
_REGISTRY_FACT_FIELDS = [('key_type_name', 'str'), ('registry_key_attr_name', 'str'), ('lookup_method_names', 'tuple[str, ...]'), ('registered_case_names', 'tuple[str, ...]'), ('consumer_symbols', 'tuple[str, ...]'), ('injectivity_proof', 'InjectiveTypeRegistryProof')]
InjectiveTypeRegistryCandidate = declare_record('InjectiveTypeRegistryCandidate', _REGISTRY_FACT_FIELDS, _bases=(KeyedRegistryFactCandidate, ClassLineWitnessCandidate), namespace={'accepts_fact': classmethod(lambda cls, fact: fact.is_mature_injective)})
NonInjectiveTypeRegistryCandidate = declare_record('NonInjectiveTypeRegistryCandidate', _REGISTRY_FACT_FIELDS, _bases=(KeyedRegistryFactCandidate, ClassLineWitnessCandidate), namespace={'accepts_fact': classmethod(lambda cls, fact: (p := fact.injectivity_proof) is not None and (not p.is_injective))})

@dataclass(frozen=True)
class RegistryProjectionSurfaceCandidate(LineWitnessCandidate):
    registry_class_name: str
    key_type_name: str
    surface_evidence: RegistryProjectionSurfaceEvidence
    surface_kind: RegistryProjectionSurfaceKind
    projection_role: RegistryProjectionRole
    projected_names: tuple[str, ...]
    subset_policy_hint: str | None
    injectivity_proof: InjectiveTypeRegistryProof

    @property
    def projection_coverage_ratio(self) -> float:
        denom, num = self.surface_kind.coverage_coordinates(self.injectivity_proof, self.surface_evidence)
        return num / denom

    def subset_policy_group_key(self) -> tuple[str, str, str] | None:
        return None if self.projection_coverage_ratio >= 1.0 or self.subset_policy_hint is None else (self.registry_class_name, self.key_type_name, self.subset_policy_hint)

    @property
    def coverage_note(self) -> str:
        if self.projection_coverage_ratio >= 1.0: return ''
        if self.subset_policy_hint is not None: return f' Subset policy hint `{self.subset_policy_hint}` names the quotient; repeated use should be owned by a projection policy authority.'
        return f' Missing keys {self.missing_key_names} and types {self.missing_type_names} need a named projection policy.'

    @property
    def missing_key_names(self) -> tuple[str, ...]:
        return sorted_tuple(frozenset(self.injectivity_proof.key_names) - frozenset(self.surface_evidence.shared_key_names))

    @property
    def missing_type_names(self) -> tuple[str, ...]:
        return sorted_tuple(frozenset(self.injectivity_proof.registered_type_names) - frozenset(self.surface_evidence.shared_type_names))

    @property
    def projection_policy_name(self) -> str:
        return self.subset_policy_hint or 'full'

    @property
    def projection_target_name(self) -> str:
        return f'{self.projection_role.value}:{self.surface_kind.value}'

    @property
    def materialization_rule(self) -> RegistryProjectionMaterialization:
        return self.surface_kind.materialization_for(self.projection_role)

    @property
    def decompression_key(self) -> str: return '|'.join((self.registry_class_name, self.key_type_name, self.projection_policy_name, self.projection_target_name, self.materialization_rule.value))
RegistryProjectionPolicyAuthorityCandidate = declare_record('RegistryProjectionPolicyAuthorityCandidate', [('registry_class_name', 'str'), ('key_type_name', 'str'), ('policy_hint', 'str'), ('surface_names', 'tuple[str, ...]'), ('surface_roles', 'tuple[RegistryProjectionRole, ...]'), ('projection_target_names', 'tuple[str, ...]'), ('materialization_rules', 'tuple[RegistryProjectionMaterialization, ...]'), ('decompression_keys', 'tuple[str, ...]'), ('file_paths', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('missing_key_names', 'tuple[str, ...]'), ('missing_type_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _multi_file_zipped_evidence(self.file_paths, self.line_numbers, self.surface_names))})
ManualKeyedRecordTableClassCandidate = declare_record('ManualKeyedRecordTableClassCandidate', [('key_expr', 'str'), ('key_field_name', 'str'), ('constructor_field_names', 'tuple[str, ...]'), ('register_method_name', 'str'), ('lookup_method_name', 'str'), ('lookup_style', 'RegistryLookupStyle')], _bases=(ClassLineWitnessCandidate,))

@dataclass(frozen=True)
class ManualKeyedRecordTableGroupCandidate(KeyedRecordInfrastructureCandidate):
    file_path: str
    classes: tuple[ManualKeyedRecordTableClassCandidate, ...]

    @property
    def finding_summary(self) -> str:
        return f"Record tables {', '.join((i.class_name for i in self.classes[:6]))} each repeat `_registry`, `{self.classes[0].register_method_name}`, and `{', '.join(sorted({i.lookup_method_name for i in self.classes[:6]}))}` around key fields {', '.join(sorted({i.key_field_name for i in self.classes[:6]}))}."

    @property
    def finding_evidence(self) -> tuple[SourceLocation, ...]:
        return tuple((i.evidence for i in self.classes[:6]))

    @property
    def finding_metrics(self) -> MappingMetrics:
        fnames = sorted_tuple({i.key_field_name for i in self.classes})
        return MappingMetrics.from_field_names(mapping_site_count=len(self.classes), mapping_name='keyed_record_table', field_names=fnames, identity_field_names=fnames)
ManualStructuralRecordMechanicsClassCandidate = declare_record('ManualStructuralRecordMechanicsClassCandidate', [('base_names', 'tuple[str, ...]'), ('validation_method_name', 'str'), ('projection_method_names', 'tuple[str, ...]'), ('roundtrip_method_names', 'tuple[str, ...]'), ('transform_method_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,), namespace={'method_names': property(lambda self: (self.validation_method_name, *self.projection_method_names, *self.roundtrip_method_names, *self.transform_method_names))})
ManualStructuralRecordMechanicsGroupCandidate = declare_record('ManualStructuralRecordMechanicsGroupCandidate', [('file_path', 'str'), ('base_names', 'tuple[str, ...]'), ('classes', 'tuple[ManualStructuralRecordMechanicsClassCandidate, ...]')], namespace={'shared_method_names': property(lambda self: sorted_tuple({'validate'} | set.intersection(*(set(c.projection_method_names) for c in self.classes)) | set.intersection(*(set(c.roundtrip_method_names) for c in self.classes)))), 'transform_method_names': property(lambda self: sorted_tuple({m for c in self.classes for m in c.transform_method_names}))})
ConcreteTypeCaseFunctionCandidate = declare_record('ConcreteTypeCaseFunctionCandidate', [('subject_expression', 'str'), ('subject_role', 'str'), ('concrete_class_names', 'tuple[str, ...]'), ('abstract_class_names', 'tuple[str, ...]'), ('union_alias_names', 'tuple[str, ...]'), ('case_site_count', 'int')], _bases=(FunctionLineWitnessCandidate,))
RepeatedConcreteTypeCaseAnalysisCandidate = declare_record('RepeatedConcreteTypeCaseAnalysisCandidate', [('file_path', 'str'), ('functions', 'tuple[ConcreteTypeCaseFunctionCandidate, ...]'), ('abstract_base_names', 'tuple[str, ...]')], namespace={'subject_role': property(lambda self: self.functions[0].subject_role), 'concrete_class_names': property(lambda self: sorted_tuple({cn for f in self.functions for cn in f.concrete_class_names})), 'union_alias_names': property(lambda self: sorted_tuple({an for f in self.functions for an in f.union_alias_names})), 'evidence': property(lambda self: tuple((f.evidence for f in self.functions[:6])))})
ImplicitSelfContractMixinCandidate = declare_record('ImplicitSelfContractMixinCandidate', [('mixin_name', 'str'), ('method_names', 'tuple[str, ...]'), ('method_lines', 'tuple[int, ...]'), ('cast_type_names', 'tuple[str, ...]'), ('consumer_class_names', 'tuple[str, ...]'), ('consumer_lines', 'tuple[int, ...]'), ('accessed_attribute_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'evidence': property(lambda self: tuple([SourceLocation(self.file_path, self.line, self.mixin_name), *(SourceLocation(self.file_path, ln, f'{self.mixin_name}.{n}') for n, ln in zip(self.method_names, self.method_lines, strict=True)), *(SourceLocation(self.file_path, ln, cn) for cn, ln in zip(self.consumer_class_names, self.consumer_lines, strict=True))][:6]))})
PipelineAssemblyStage = declare_record('PipelineAssemblyStage', [('kind', 'str'), ('callee_name', 'str'), ('output_arity', 'int'), ('arg_count', 'int'), ('keyword_names', 'tuple[str, ...]', ())], namespace={'shape_key': property(lambda self: (self.kind, self.callee_name, self.output_arity, self.arg_count, self.keyword_names))})
ResultAssemblyPipelineFunction = declare_record('ResultAssemblyPipelineFunction', [('file_path', 'str'), ('qualname', 'str'), ('lineno', 'int'), ('stages', 'tuple[PipelineAssemblyStage, ...]')], namespace={'evidence': property(lambda self: SourceLocation(self.file_path, self.lineno, self.qualname))})
RepeatedResultAssemblyPipelineCandidate = declare_record('RepeatedResultAssemblyPipelineCandidate', [('file_path', 'str'), ('shared_tail', 'tuple[PipelineAssemblyStage, ...]'), ('functions', 'tuple[ResultAssemblyPipelineFunction, ...]')], namespace={'summary_text': property(lambda self: f"Functions {', '.join((f.qualname for f in self.functions[:4]))} share the same result-assembly tail {', '.join((s.callee_name for s in self.shared_tail))} and differ only in their leading source stages."), 'candidate_evidence': property(lambda self: tuple((f.evidence for f in self.functions[:6]))), 'finding_metrics': property(lambda self: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(self.functions), statement_count=len(self.shared_tail), class_count=len({f.qualname.split('.', 1)[0] for f in self.functions if '.' in f.qualname} or {self.functions[0].qualname}), method_symbols=tuple((f.qualname for f in self.functions)), shared_statement_texts=tuple((s.callee_name for s in self.shared_tail))))})

@dataclass(frozen=True)
class CandidateCollectorBoilerplateCandidate(ClassMethodLineWitnessCandidate, ClassDefCollectedLineWitnessCandidate):
    collector_declaration_name: ClassVar[str] = 'candidate_collector'
    forwarding: PositionalForwardingCall
    collector_scope: CandidateCollectorScope
    candidate_type_source: str
    collector_descriptor_type = ConstantProperty[type[staticmethod]](staticmethod)

    @classmethod
    def from_class(cls, module: ParsedModule, node: ast.ClassDef) -> tuple[CandidateCollectorBoilerplateCandidate, ...]:
        if (shape := cls.detector_shape(node)) is None: return ()
        base_name, cand_type_src = shape
        if (method := next((s for s in node.body if isinstance(s, ast.FunctionDef) and s.name == CandidateFindingDetector._candidate_items.__name__), None)) is None: return ()
        calls = tuple(((sc, call) for sc in CandidateCollectorScope.for_forwarding_base_name(base_name) if (call := cls.collector_call(method, sc)) is not None))
        if len(calls) != 1: return ()
        scope, fwd = calls[0]
        candidate = cls(file_path=module.file_path, line=method.lineno, class_name=node.name, method_name=method.name, forwarding=fwd, collector_scope=scope, candidate_type_source=cand_type_src)
        return () if candidate.recommended_base_name == node.name else (candidate,)

    @staticmethod
    def detector_shape(node: ast.ClassDef) -> tuple[str, str] | None:
        for base in node.bases:
            if (pb := _parameterized_base_source(base)) is not None and CandidateCollectorScope.for_forwarding_base_name(pb[0]): return pb
        return None

    @staticmethod
    def collector_call(method: ast.FunctionDef, collector_scope: CandidateCollectorScope) -> PositionalForwardingCall | None:
        if (fwd := PositionalForwardingCall.from_function(method)) is None: return None
        return fwd if any((fwd.parameter_names[1:] == d.parameter_names[1:] and fwd.argument_names == d.argument_names for d in collector_scope.direct_forwarding_calls)) else None

    @property
    def collector_name(self) -> str:
        return ast.unparse(self.forwarding.callee)

    @property
    def uses_config(self) -> bool:
        return len(self.forwarding.argument_names) == 2

    @property
    def collector_declaration_source(self) -> str:
        return f'{self.collector_declaration_name} = {self.collector_descriptor_type.__name__}({self.collector_name})'

    @property
    def recommended_base_type(self) -> type[DerivedCandidateCollectorMixin]: return DerivedCandidateCollectorMixin.collector_base_types_by_shape()[CandidateCollectorBaseShape(self.collector_scope, self.uses_config)]
    recommended_base_name = AliasProperty[str]('recommended_base_type.__name__')
TypedCandidateCastBoilerplateCandidate = declare_record('TypedCandidateCastBoilerplateCandidate', [('parameter_name', 'str'), ('local_name', 'str'), ('candidate_type_name', 'str'), ('detector_base_name', 'str')], _bases=(ClassMethodLineWitnessCandidate,))
FindingSpecConstructionCandidate = declare_record('FindingSpecConstructionCandidate', [('constructor_name', 'str'), ('recommended_builder_name', 'str'), ('redundant_keyword_names', 'tuple[str, ...]'), ('redundant_keyword_values', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('constructor_name')})

def _concrete_candidate_detector_base_name(module: ParsedModule, node: ast.ClassDef) -> str | None:
    if not any(((b := named_value_binding(s)) is not None and b.name == DetectorDeclaration.detector_id_field_name for s in node.body)): return None
    base_names = tuple((ref.source_name for base in node.bases if (ref := CandidateCollectorBaseReference.from_node(module, base, line=node.lineno)) is not None and ref.is_candidate))
    return base_names[0] if len(base_names) == 1 else None

@dataclass(frozen=True)
class DirectBuildFindingRendererCandidate(ClassMethodLineWitnessCandidate, ClassDefCollectedLineWitnessCandidate):
    positional_arg_count: int
    keyword_names: tuple[str, ...]
    base_name: str
    parameter_name: str

    @staticmethod
    def build_call(method: ast.FunctionDef) -> ast.Call | None:
        if method.decorator_list or len(method.body) != 1 or method.args.posonlyargs or (method.args.vararg is not None) or (method.args.kwarg is not None) or method.args.kwonlyargs or method.args.defaults or method.args.kw_defaults or (len(method.args.args) != 2) or (method.args.args[0].arg != 'self'): return None
        call = return_call(method.body[0])
        if call is not None and isinstance(call.func, ast.Attribute) and (call.func.attr == IssueDetector.build_finding.__name__) and (name_id(call.func.value) == 'self'): return call
        return None

    @classmethod
    def from_class(cls, module: ParsedModule, node: ast.ClassDef) -> tuple[DirectBuildFindingRendererCandidate, ...]:
        if (base_name := _concrete_candidate_detector_base_name(module, node)) is None: return ()
        return tuple((cls(file_path=module.file_path, line=m.lineno, class_name=node.name, method_name=m.name, base_name=base_name, parameter_name=m.args.args[1].arg, positional_arg_count=len(call.args), keyword_names=CallKeywords.of(call.keywords).names) for m in node.body if isinstance(m, ast.FunctionDef) and m.name == CandidateFindingDetector._finding_for_candidate.__name__ if (call := cls.build_call(m)) is not None))

@dataclass(frozen=True)
class DeclarativeDetectorClassCandidate(ClassLineWitnessCandidate, ClassDefCollectedLineWitnessCandidate):
    base_name: str
    candidate_type_name: str
    assignment_names: tuple[str, ...]
    line_count: int

    @classmethod
    def assignment_values(cls, node: ast.ClassDef) -> dict[str, ast.expr] | None:
        if node.decorator_list: return None
        values: dict[str, ast.expr] = {}
        allowed = DetectorDeclaration.class_shell_field_names()
        for stmt in node.body:
            if (binding := named_value_binding(stmt)) is None or not binding.record_unique_allowed_value(values, allowed): return None
        did_field = DetectorDeclaration.detector_id_field_name
        if not frozenset(DetectorDeclaration.required_class_shell_field_names()) <= values.keys(): return None
        if did_field in values and (not (isinstance(values[did_field], ast.Constant) and values[did_field].value == _detector_id_value_from_class_name(node.name))): return None
        return values

    @classmethod
    def from_class(cls, module: ParsedModule, node: ast.ClassDef) -> tuple[DeclarativeDetectorClassCandidate, ...]:
        for end_line in end_line_numbers(node):
            if len(node.bases) == 1:
                pb = _parameterized_base_source(node.bases[0])
                assign_vals = cls.assignment_values(node)
                if pb is None or not pb[1].isidentifier() or assign_vals is None: return ()
                if (ref := CandidateCollectorBaseReference.from_node(module, node.bases[0], line=node.lineno)) is None or not ref.is_candidate: return ()
                return (cls(file_path=module.file_path, line=node.lineno, class_name=node.name, base_name=pb[0], candidate_type_name=pb[1], assignment_names=tuple(assign_vals), line_count=end_line - node.lineno + 1),)
        return ()
StaticTypedObservationDetectorCandidate = declare_record('StaticTypedObservationDetectorCandidate', [('observation_family_name', 'str'), ('observation_type_name', 'str'), ('minimum_evidence_count', 'int'), ('summary_expression', 'str'), ('line_count', 'int')], _bases=(ClassLineWitnessCandidate,))
CollectionProjectionPropertyFamilyCandidate = declare_record('CollectionProjectionPropertyFamilyCandidate', [('property_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('collection_name', 'str'), ('projected_attribute_names', 'tuple[str, ...]'), ('line_count', 'int')], _bases=(ClassLineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _zipped_evidence(self.file_path, self.line_numbers, self.property_names))})
EnumMetadataTableCandidate = declare_record('EnumMetadataTableCandidate', [('table_name', 'str'), ('property_names', 'tuple[str, ...]'), ('case_count', 'int')], _bases=(ClassLineWitnessCandidate,))
TupleIndexSemanticOpacityCandidate = declare_record('TupleIndexSemanticOpacityCandidate', [('index_expressions', 'tuple[str, ...]'), ('nested_index_count', 'int'), ('carrier_call_names', 'tuple[str, ...]')], _bases=(FunctionLineWitnessCandidate,))
DataclassNamespaceCliMirrorCandidate = declare_record('DataclassNamespaceCliMirrorCandidate', [('argument_spec_name', 'str'), ('field_names', 'tuple[str, ...]'), ('cli_field_names', 'tuple[str, ...]'), ('from_namespace_line', 'int'), ('argument_spec_file_path', 'str'), ('argument_spec_line', 'int')], _bases=(ClassLineWitnessCandidate,))
SchemaAccessorFamilyCandidate = declare_record('SchemaAccessorFamilyCandidate', [('line_numbers', 'tuple[int, ...]'), ('line_count', 'int'), ('compression_certificate', 'CompressionCertificate'), ('field_names', 'tuple[str, ...]'), ('enum_name', 'str'), ('method_names', 'tuple[str, ...]'), ('requirement_modes', 'tuple[str, ...]'), ('coercion_kinds', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _zipped_evidence(self.file_path, self.line_numbers, self.method_names))})
_METHOD_FAMILY_COMMON_FIELDS = [('line_numbers', 'tuple[int, ...]'), ('line_count', 'int'), ('compression_certificate', 'CompressionCertificate'), ('base_name', 'str'), ('class_names', 'tuple[str, ...]'), ('file_paths', 'tuple[str, ...]')]
_METHOD_FAMILY_AGG_FIELDS = [*_METHOD_FAMILY_COMMON_FIELDS, ('method_names', 'tuple[str, ...]'), ('method_symbols', 'tuple[str, ...]'), ('lattice_node_count', 'int'), ('lattice_edge_count', 'int'), ('strict_subset_family_specs', 'tuple[str, ...]'), ('partial_overlap_family_specs', 'tuple[str, ...]'), ('shared_statement_count', 'int'), ('residue_declaration_count', 'int'), ('leaf_residue_names', 'tuple[str, ...]')]
_RESIDUE_FIELDS = [('classvar_names', 'tuple[str, ...]'), ('property_hook_names', 'tuple[str, ...]'), ('behavior_hook_names', 'tuple[str, ...]'), ('shared_to_residue_ratio', 'float')]
SemanticOverlapMethodCandidate = declare_record('SemanticOverlapMethodCandidate', [*_METHOD_FAMILY_COMMON_FIELDS, ('strict_subset_family_specs', 'tuple[str, ...]'), ('partial_overlap_family_specs', 'tuple[str, ...]'), ('lattice_node_count', 'int'), ('lattice_edge_count', 'int'), ('shared_statement_count', 'int'), ('residue_declaration_count', 'int'), ('leaf_residue_names', 'tuple[str, ...]'), *_RESIDUE_FIELDS, ('method_name', 'str'), ('varying_coordinate_count', 'int'), ('family_method_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _multi_file_zipped_evidence(self.file_paths, self.line_numbers, self.class_names))})
SemanticOverlapMethodFamilyCandidate = declare_record('SemanticOverlapMethodFamilyCandidate', [*_METHOD_FAMILY_AGG_FIELDS, *_RESIDUE_FIELDS], _bases=(LineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _multi_file_zipped_evidence(self.file_paths, self.line_numbers, self.method_symbols))})
OverlappingInheritanceFamiliesCandidate = declare_record('OverlappingInheritanceFamiliesCandidate', [*_METHOD_FAMILY_AGG_FIELDS, ('family_specs', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _multi_file_zipped_evidence(self.file_paths, self.line_numbers, self.method_symbols))})
SemanticOverlapResidueAxisCandidate = declare_record('SemanticOverlapResidueAxisCandidate', [*_METHOD_FAMILY_COMMON_FIELDS, ('method_names', 'tuple[str, ...]'), ('method_symbols', 'tuple[str, ...]'), ('residue_kinds', 'tuple[Any, ...]'), ('residue_site_count', 'int')], _bases=(LineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: _multi_file_zipped_evidence(self.file_paths, self.line_numbers, self.method_symbols)), 'residue_kind_names': property(lambda self: tuple((rk.value for rk in self.residue_kinds)))})
ManualFiberTagCandidate = declare_record('ManualFiberTagCandidate', [('init_line', 'int'), ('method_name', 'str'), ('tag_name', 'str'), ('assigned_field_names', 'tuple[str, ...]')], _bases=(WitnessCarrierCandidate,), namespace={'method_line': AliasProperty[int]('line'), 'case_names': AliasProperty[tuple[str, ...]]('name_family')})
StructuralConfusabilityCandidate = declare_record('StructuralConfusabilityCandidate', [('parameter_name', 'str'), ('observed_method_names', 'tuple[str, ...]')], _bases=(WitnessCarrierCandidate,), namespace={'class_names': AliasProperty[tuple[str, ...]]('name_family'), 'function_name': AliasProperty[str]('subject_name')})
WitnessCarrierClassCandidate = declare_record('WitnessCarrierClassCandidate', [('base_names', 'tuple[str, ...]'), ('family_tokens', 'tuple[str, ...]'), ('normalized_roles', 'tuple[SemanticFieldRole, ...]'), ('normalized_role_fields', 'NormalizedRoleFieldMap')], _bases=(WitnessCarrierCandidate,), namespace={'field_names': AliasProperty[tuple[str, ...]]('name_family')})
WitnessCarrierFamilyCandidate = declare_record('WitnessCarrierFamilyCandidate', [('shared_role_names', 'tuple[SemanticFieldRole, ...]'), ('role_field_names', 'tuple[tuple[SemanticFieldRole, tuple[str, ...]], ...]')], _bases=(ClassLineNumbersGroup,), namespace={'summary_text': property(lambda self: f"Frozen carrier classes {', '.join(self.class_names)} repeat semantic roles {tuple((r.value for r in self.shared_role_names))} under renamed fields; establish one nominal carrier root and compose {'; '.join((f'{r.require_mixin_name()} for {fn}' for r, fn in self.role_field_names))} through MRO."), 'candidate_evidence': property(lambda self: self.evidence_for_file(self.file_path)), 'finding_metrics': property(lambda self: WitnessCarrierMetrics(class_count=len(self.class_names), shared_role_count=len(self.shared_role_names), class_names=self.class_names, shared_role_names=tuple((r.value for r in self.shared_role_names))))})
__all__ = tuple((name for name in globals() if not name.startswith('__')))
