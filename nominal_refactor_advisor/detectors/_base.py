"""Detector substrate and shared helper machinery.

This module contains the shared detector registry, common base classes, candidate
records, helper functions, and patch utilities used by the concrete
detector implementations.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import ast
import hashlib
import inspect
from pathlib import Path
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterator, Mapping, MutableMapping
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from enum import StrEnum
from functools import cached_property, lru_cache
from operator import attrgetter
from typing import (
    Any,
    Callable,
    ClassVar,
    Concatenate,
    Generic,
    Iterable,
    ParamSpec,
    Self,
    Sequence,
    TypedDict,
    TypeAlias,
    TypeVar,
    Unpack,
    cast,
)

from metaclass_registry import AutoRegisterMeta, LazyDiscoveryDict, RegistryConfig

from nominal_refactor_advisor.ast_field_decoders import (
    ParameterAnnotations,
    end_line_numbers,
    optional_values,
)
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.call_binding import CompactFunctionSignature
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.implementation_identity import AnswerDeclaration
from nominal_refactor_advisor.lexical_bindings import CompactParameterKind
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_families.parsed_index import (
    ClassFamilyIndex,
    IndexedClass,
    build_class_family_index,
)
from nominal_refactor_advisor.class_method_facets import (
    CompactMethodSemanticCoordinateKind,
)
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.class_syntax_facets import annotation_type_names
from nominal_refactor_advisor.constructor_algebra import (
    ConstructorConstant,
    ConstructorDerivedField,
    ConstructorVariantCatalog,
    ConstructorVariantSpec,
)
from nominal_refactor_advisor.descriptor_algebra import (
    AliasProperty,
    ClassAliasProperty,
    CollectionAttributeProjection,
    ConstantProperty,
)
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY
from nominal_refactor_advisor.registration_facets import (
    CompactManualSubclassRegistrationSite,
)
from nominal_refactor_advisor.registry_identity import (
    RegistryProtocolMixin,
    DEFAULT_REGISTRY_KEY_ATTRIBUTE,
)
from nominal_refactor_advisor.semantic_descent import SemanticDescentGraph
from nominal_refactor_advisor.semantic_match import (
    AstPredicateRule,
    Maybe,
    NamedCallAssignment,
    NamedValueBinding,
    as_ast,
    ast_sequence,
    attribute_call_match,
    attribute_name,
    call_attribute_name,
    collection_literal,
    constant_value,
    loaded_nominal_descendants,
    name_id,
    named_call_assignment,
    named_value_binding,
    single_assign_target,
    single_ast,
    single_call_arg,
    single_call_arg_name,
    single_compare_match,
    single_item,
    single_named_call_argument,
    return_call,
    return_value,
    single_return_call,
    single_return_value,
)
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.semantic_algebra import DispatchAxisExpression
from nominal_refactor_advisor.factorization import ResidueHookNamesCarrier
from nominal_refactor_advisor.semantic_shape_algebra import (
    InjectiveTypeRegistryProof,
)

from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModuleFact,
    BuilderCallShape,
    ClassFunctionStackNodeVisitor,
    CollectedFamily,
    CollectedFamilyPresenceDemand,
    FieldObservation,
    DynamicMethodInjectionObservation,
    ParsedModule,
    SourceModule,
    ScopedAstObservation,
    SentinelTypeObservation,
    LiteralDispatchObservation,
    collect_family_items,
    structural_ast_hash,
    walk_function_body_nodes,
    _walk_nodes,
    _builder_call_shape,
)
from nominal_refactor_advisor.observation_families import (
    BuilderCallShapeFamily,
    FieldObservationFamily,
    DynamicMethodInjectionObservationFamily,
    RegistrationShapeFamily,
    SentinelTypeObservationFamily,
    NumericLiteralDispatchObservationFamily,
)
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.class_index import (
    ClsRegistryMembership,
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    CompactRepeatedKeyedFamilyRoot,
    DeclaredFamilyBase,
    LatentRosterMatch,
    LatentRosterObservation,
    ModuleNominalBindingAuthority,
    RegistryLookupShape,
    RegistryLookupStyle,
    module_import_aliases,
    build_compact_class_family_index,
    repository_settled_projections,
)
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.collection_algebra import (
    UniqueIdentityIndexAuthority,
    sorted_tuple,
)
from nominal_refactor_advisor.models import CERTIFIED, STRONG_HEURISTIC, BranchCountMetrics, CertifiedFindingSpec, DispatchCountMetrics, FindingMetrics, FindingBuildContext, FindingBuildContextKwargs, FindingObligationClass, FindingSemantics, FindingSpec, HighConfidenceCertifiedFindingSpec, HighConfidenceFindingSpec, HierarchyCandidateMetrics, ImpactDelta, MappingMetrics, OrchestrationMetrics, ParameterThreadMetrics, ProbeCountMetrics, RefactorFinding, RequiredRelationDeclaration, RegistrationMetrics, RepeatedMethodMetrics, ResolutionAxisMetrics, SemanticFieldRole, SentinelSimulationMetrics, WitnessCarrierMetrics
from nominal_refactor_advisor.observation_graph import (
    ObservationGraph,
    ObservationKind,
    StructuralExecutionLevel,
    StructuralObservation,
    StructuralObservationCarrier,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.source_location import (
    SourceLineReference,
    SourceLocation,
)
from nominal_refactor_advisor.taxonomy import (
    HIGH_CONFIDENCE,
    MEDIUM_CONFIDENCE,
    CapabilityTag,
    CertificationLevel,
    ConfidenceLevel,
    ObservationTag,
    SPECULATIVE,
)
from nominal_refactor_advisor.ast_tools import statements_without_docstring
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.detectors._substrate_support import (
    _constant_string,
    _IGNORED_ANCESTOR_NAMES,
    _is_abstract_method,
    _is_dataclass_class,
    CLASS_INDEX_PROJECTION,
    CLASS_NODE_AUTHORITY,
)
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin
from nominal_refactor_advisor.taxonomy import AttributedStrEnum

@dataclass(frozen=True)
class PositionalForwardingCall:
    """A callable expression receiving named parameters in one return call."""

    callee: ast.expr
    parameter_names: tuple[str, ...]
    argument_names: tuple[str, ...]

    @classmethod
    def from_callable(
        cls, function: Callable[..., object]
    ) -> PositionalForwardingCall | None:
        """Project native source through the same positional-call contract."""
        node = NativeDeclaration(function).node
        if not isinstance(node, ast.FunctionDef):
            return None
        return cls.from_function(node)

    @classmethod
    def from_function(
        cls, function: ast.FunctionDef
    ) -> PositionalForwardingCall | None:
        signature = CompactFunctionSignature.from_arguments(function.args)
        if (
            function.decorator_list
            or any(
                parameter.kind is not CompactParameterKind.POSITIONAL_OR_KEYWORD
                for parameter in signature.parameters
            )
            or len(signature.required_names) != len(signature.parameters)
        ):
            return None
        body = statements_without_docstring(function.body)
        if not body or not isinstance(body[-1], ast.Return):
            return None
        call = body[-1].value
        if (
            not isinstance(call, ast.Call)
            or call.keywords
            or any(not isinstance(argument, ast.Name) for argument in call.args)
        ):
            return None
        parameter_names = tuple(parameter.name for parameter in signature.parameters)
        argument_names = tuple(argument.id for argument in call.args)
        if not set(argument_names) <= set(parameter_names):
            return None
        prefix = body[:-1]
        if prefix:
            if len(prefix) != 1 or not isinstance(prefix[0], ast.Delete):
                return None
            targets = prefix[0].targets
            if any(not isinstance(target, ast.Name) for target in targets):
                return None
            deleted_names = tuple(target.id for target in targets)
            callable_names = {
                name.id for name in ast.walk(call.func) if isinstance(name, ast.Name)
            }
            unused_parameters = (
                set(parameter_names) - set(argument_names) - callable_names
            )
            if (
                len(set(deleted_names)) != len(deleted_names)
                or not set(deleted_names) <= unused_parameters
            ):
                return None
        return cls(call.func, parameter_names, argument_names)


_PIPELINE_ASSIGN_STAGE = "assign"
_PIPELINE_RETURN_STAGE = "return"


def _detector_id_value_from_class_name(name: str) -> str | None:
    if not name.endswith("Detector"):
        return None
    stem = name.removesuffix("Detector")
    return re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower()


class _DetectorDeclarationContract:
    """Nominal contract owning optional declarative detector metadata."""

    detector_declaration: ClassVar[DetectorDeclaration[object] | None] = None

    @classmethod
    def has_finding_spec_contract(cls) -> bool:
        if cls.detector_declaration is not None:
            return True
        return any("finding_spec" in vars(base) for base in cls.__mro__)


def _detector_id_from_class_name(
    name: str, cls: type[_DetectorDeclarationContract]
) -> str | None:
    if not cls.has_finding_spec_contract():
        return None
    return _detector_id_value_from_class_name(name)


FindingSpecT = TypeVar("FindingSpecT", bound=FindingSpec)
FindingSpecSemanticValue: TypeAlias = ConfidenceLevel | CertificationLevel


class FindingSpecSemanticField(AttributedStrEnum):
    CONFIDENCE = ("confidence", ConfidenceLevel, "_CONFIDENCE")
    CERTIFICATION = ("certification", CertificationLevel, "")

    _semantic_value_type: type[ConfidenceLevel] | type[CertificationLevel]
    _import_name_suffix: str

    @classmethod
    def from_keyword_name(cls, keyword_name: str) -> Self | None:
        try:
            return cls(keyword_name)
        except ValueError:
            return None

    def semantic_value_from_import_name(
        self,
        import_name: str,
    ) -> FindingSpecSemanticValue | None:
        return next(
            (
                value
                for value in self._semantic_value_type
                if self.import_name_for_value(value) == import_name
            ),
            None,
        )

    def import_name_for_value(self, value: FindingSpecSemanticValue) -> str:
        if not isinstance(value, self._semantic_value_type):
            raise TypeError(f"{value!r} is not a value for {self.value!r}")
        return f"{value.name}{self._import_name_suffix}"

    def default_value(
        self,
        defaults: FindingSpecSemanticDefaults,
    ) -> FindingSpecSemanticValue:
        return attrgetter(self.value)(defaults)


@dataclass(frozen=True)
class FindingSpecSemanticDefaults:
    confidence: ConfidenceLevel
    certification: CertificationLevel

    def value_for_field(
        self, field_name: FindingSpecSemanticField
    ) -> FindingSpecSemanticValue:
        return field_name.default_value(self)


@dataclass(frozen=True)
class FindingSpecFactory(Generic[FindingSpecT]):
    spec_type: type[FindingSpecT]
    builder_name: str

    def __call__(
        self,
        pattern_id: PatternId,
        title: str,
        why: str,
        capability_gap: str,
        relation_context: str,
        capability_tags: tuple[CapabilityTag, ...] = (),
        observation_tags: tuple[ObservationTag, ...] = (),
    ) -> FindingSpecT:
        return self.spec_type(
            pattern_id=pattern_id,
            title=title,
            why=why,
            capability_gap=capability_gap,
            relation_context=relation_context,
            capability_tags=capability_tags,
            observation_tags=observation_tags,
        )

    constructor_name = AliasProperty[str]('spec_type.__name__')

    @property
    def semantic_defaults(self) -> FindingSpecSemanticDefaults:
        field_by_name = {
            field_item.name: field_item for field_item in fields(self.spec_type)
        }
        return FindingSpecSemanticDefaults(
            confidence=field_by_name[FindingSpecSemanticField.CONFIDENCE.value].default,
            certification=field_by_name[
                FindingSpecSemanticField.CERTIFICATION.value
            ].default,
        )


@dataclass(frozen=True)
class CertifiedLevelFindingSpecFactory:
    certification: CertificationLevel

    def __call__(
        self,
        pattern_id: PatternId,
        title: str,
        why: str,
        capability_gap: str,
        relation_context: str,
        capability_tags: tuple[CapabilityTag, ...] = (),
        observation_tags: tuple[ObservationTag, ...] = (),
    ) -> FindingSpec:
        return FindingSpec(
            pattern_id=pattern_id,
            title=title,
            why=why,
            capability_gap=capability_gap,
            relation_context=relation_context,
            capability_tags=capability_tags,
            observation_tags=observation_tags,
            certification=self.certification,
        )


finding_spec_template = FindingSpecFactory(FindingSpec, "finding_spec_template")
high_confidence_spec = FindingSpecFactory(
    HighConfidenceFindingSpec, "high_confidence_spec"
)
certified_spec = FindingSpecFactory(CertifiedFindingSpec, "certified_spec")
high_confidence_certified_spec = FindingSpecFactory(
    HighConfidenceCertifiedFindingSpec, "high_confidence_certified_spec"
)
speculative_finding_spec = CertifiedLevelFindingSpecFactory(SPECULATIVE)
FINDING_SPEC_FACTORIES = (
    finding_spec_template,
    high_confidence_spec,
    certified_spec,
    high_confidence_certified_spec,
)


def finding_spec_factory_by_constructor_name() -> dict[str, FindingSpecFactory]:
    return {factory.constructor_name: factory for factory in FINDING_SPEC_FACTORIES}


def finding_spec_factory_for_constructor_name(
    constructor_name: str,
) -> FindingSpecFactory | None:
    return finding_spec_factory_by_constructor_name().get(constructor_name)


def finding_spec_factory_for_defaults(
    defaults: FindingSpecSemanticDefaults,
) -> FindingSpecFactory | None:
    for factory in FINDING_SPEC_FACTORIES:
        if factory.semantic_defaults == defaults:
            return factory
    return None


def detector_config_option(default: int, help_text: str) -> int:
    """A threshold the CLI exposes as `--name`, with `help_text` as its help."""
    option: int = field(default=default, metadata={"cli_help": help_text})
    return option


@dataclass(frozen=True)
class DetectorConfig(SemanticRecord):
    """Thresholds and tuning knobs shared by all detectors."""

    min_duplicate_statements: int = detector_config_option(
        2, "Minimum statement count for repeated-method detection."
    )
    min_shared_pipeline_stages: int = 3
    min_string_cases: int = detector_config_option(
        2, "Minimum string cases for closed-family dispatch detection."
    )
    min_builder_keywords: int = detector_config_option(
        2, "Minimum keyword count for repeated record-builder detection."
    )
    min_shared_builder_keywords: int = detector_config_option(
        3,
        "Minimum identical `keyword=value` pairs two constructions of one callee must share to surface a repeated keyword bundle.",
    )
    min_registration_sites: int = detector_config_option(
        2,
        "Minimum manual registration sites before surfacing a class-registration finding.",
    )
    min_reflective_selector_values: int = 2
    min_type_case_functions: int = detector_config_option(
        3,
        "Minimum functions repeating one concrete type case analysis before surfacing it.",
    )
    min_structural_record_classes: int = detector_config_option(
        3,
        "Minimum classes hand-writing one structural record mechanic before surfacing it.",
    )
    min_keyed_family_roots: int = detector_config_option(
        3,
        "Minimum top-level packages repeating one keyed family before surfacing it.",
    )
    min_family_consumers: int = detector_config_option(
        2,
        "Minimum consumers of one implicit contract or keyed registry before surfacing it.",
    )
    min_family_cases: int = detector_config_option(
        2,
        "Minimum cases or descendants of one family before surfacing its hand-kept roster.",
    )
    min_projection_builder_keywords: int = detector_config_option(
        6,
        "Minimum keywords of a projection-only builder (every value a name, attribute or constant) before surfacing it.",
    )
    min_repeated_module_expression_sites: int = detector_config_option(
        2,
        "Minimum sites of one pure module-attribute expression before surfacing a value-owner lead.",
    )
    min_foreign_type_switch_sites: int = detector_config_option(
        2,
        "Minimum type tests (isinstance/issubclass, class patterns, type(x) is C) on one foreign module's classes before surfacing a type-switch lead.",
    )
    min_repeated_local_regex_literals: int = detector_config_option(
        2,
        "Minimum shared substantial regex literals before surfacing a local syntax-authority finding.",
    )
    included_detector_ids: tuple[str, ...] = ()
    package_destination_tables: tuple = ()
    """Markdown destination tables, as text, that declare where flat modules go."""

    def selected_detector_types(
        self,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> tuple[type[IssueDetector], ...]:
        """Filter detector classes by this config's include/exclude policies."""

        selected = detector_types
        if self.included_detector_ids:
            included = frozenset(self.included_detector_ids)
            selected = tuple(
                detector_type
                for detector_type in selected
                if detector_type.detector_id in included
            )
        return selected

    @classmethod
    def from_namespace(cls, namespace: argparse.Namespace) -> DetectorConfig:
        del namespace
        return cls()


class DetectorCacheGranularity(StrEnum):
    """Detector-output cache granularity supported by a detector contract."""

    _is_repository_global: bool

    GLOBAL = "global", True, True
    PER_MODULE = "per_module", False, False
    CONTEXTUAL_MODULE = "contextual_module", True, False
    CONTEXTUAL_GLOBAL = "contextual_global", True, True

    def __new__(
        cls,
        value: str,
        retains_repository_context: bool,
        is_repository_global: bool,
    ) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member._retains_repository_context = retains_repository_context
        member._is_repository_global = is_repository_global
        return member

    @property
    def retains_repository_context(self) -> bool:
        return self._retains_repository_context

    @property
    def is_repository_global(self) -> bool:
        return self._is_repository_global

    def select_detector_types(
        self,
        detector_types: Iterable[type[IssueDetector]],
    ) -> tuple[type[IssueDetector], ...]:
        """Project declarations that selected this cache contract."""

        return tuple(
            detector_type
            for detector_type in detector_types
            if detector_type.cache_granularity is self
        )


class IssueDetector(
    _DetectorDeclarationContract,
    RequiredRelationDeclaration,
    AnswerDeclaration,
    metaclass=AutoRegisterMeta,
):
    """Metaclass-registered detector base class. The registry imports every module of
    this package on its first read, so no importer has to load the family by hand."""

    __registry_config__ = RegistryConfig(
        registry_dict=LazyDiscoveryDict(),
        key_attribute="detector_id",
        key_extractor=_detector_id_from_class_name,
        skip_if_no_key=True,
        registry_name="detector",
        discovery_package=__package__,
    )
    detector_id: ClassVar[str | None] = None
    finding_spec: ClassVar[FindingSpec]
    cache_granularity: ClassVar[DetectorCacheGranularity] = (
        DetectorCacheGranularity.GLOBAL
    )

    @classmethod
    def prefers_in_process_execution(cls) -> bool:
        """Whether this detector keeps stateful incremental caches in the parent
        process and should run there concurrently with any worker pool."""
        return False

    supports_focused_report_scope: ClassVar[bool] = False
    narrows_focused_context: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "supports_focused_report_scope" not in vars(cls):
            cls.supports_focused_report_scope = (
                cls.detect_focused_report_scope
                is not IssueDetector.detect_focused_report_scope
            )
        if "narrows_focused_context" not in vars(cls):
            cls.narrows_focused_context = any(
                "focused_context_modules_by_family" in base.__dict__
                for base in cls.__mro__
                if base is not IssueDetector
            )

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        """Optional per-family closed module subsets for a report-scoped compact scan.

        Return:
        - `None`: no extra narrowing beyond family-level declarations.
        - `{}`: detector is provably empty for this report scope (skip detector).
        - `{family: frozenset(mod_names) | None}`: required context module names per
          family (`None` keeps all context modules; target modules are always included).
        """
        del scope_context
        return None

    @classmethod
    def allows_unfocused_global_shard(cls) -> bool:
        """Whether this detector's unfiltered findings are identical across report scopes."""
        return not cls.supports_focused_report_scope and not any(
            family.focused_report_local_only
            for family in cls.compact_projection_families()
        )

    @classmethod
    def carry_forward_projection_families(
        cls,
        *,
        same_report_roots: bool,
    ) -> tuple[type[CollectedFamily], ...]:
        """Compact projection families whose invariance proves head findings equal base findings."""
        del same_report_roots
        return ()

    @classmethod
    def focused_prewarm_plan(
        cls,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> tuple[ParsedModuleSet, tuple[type[CollectedFamily], ...]] | None:
        """Optional `(subset_modules, families)` to prewarm across workers before focused detection."""

        del cls, modules, includes_path
        return None

    @classmethod
    def report_scope_can_promote(
        cls, target_modules: ParsedModuleSet, config: DetectorConfig
    ) -> bool:
        """Keep full context unless this detector proves its report targets empty."""
        return True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        """Run detection scoped to modules matching `includes_path` while keeping full repo context."""
        del includes_path
        return self.detect(modules, config)

    _registry_discovered_once: ClassVar[bool] = False
    _cached_raw_detector_types: ClassVar[tuple[type[IssueDetector], ...]] = ()
    _cached_ordered_detector_types: ClassVar[tuple[type[IssueDetector], ...]] = ()

    @classmethod
    def registered_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        detector_registry = cast("dict[str, type[IssueDetector]]", cls.__registry__)
        if cls._registry_discovered_once:
            raw_types = tuple(dict.values(detector_registry))
            if raw_types == cls._cached_raw_detector_types:
                return cls._cached_ordered_detector_types
        else:
            raw_types = tuple(detector_registry.values())
            cls._registry_discovered_once = True
        ordered = cls._ordered_registered_detector_types(raw_types)
        cls._cached_raw_detector_types = raw_types
        cls._cached_ordered_detector_types = ordered
        return ordered

    @classmethod
    def registered_detector_types_with_ids(
        cls, detector_ids: frozenset[str]
    ) -> tuple[type[IssueDetector], ...]:
        """The registered detectors whose effective ids are in `detector_ids`, in
        registry order."""

        return tuple(
            detector_type
            for detector_type in cls.registered_detector_types()
            if detector_type.effective_detector_id() in detector_ids
        )

    @staticmethod
    @lru_cache(maxsize=None)
    def _ordered_registered_detector_types(
        detector_types: tuple[type[IssueDetector], ...],
    ) -> tuple[type[IssueDetector], ...]:
        """Sort one immutable registry roster once per process."""

        return sorted_tuple(
            detector_types,
            key=lambda item: (
                item.__module__,
                vars(item).get("__firstlineno__", 0),
                item.__qualname__,
            ),
        )

    @classmethod
    def registered_detector_type_for_id(
        cls,
        detector_id: str,
    ) -> type[IssueDetector] | None:
        detector_registry = cast("dict[str, type[IssueDetector]]", cls.__registry__)
        return detector_registry.get(detector_id)

    @classmethod
    def required_relation_declaration_type(
        cls,
    ) -> type[RequiredRelationDeclaration]:
        """Return the MRO declaration that supplies the executed finding spec."""

        for declaration_type in cls.__mro__:
            declaration_namespace = vars(declaration_type)
            if (
                "finding_spec" in declaration_namespace
                or declaration_namespace.get("detector_declaration") is not None
            ):
                if not issubclass(declaration_type, RequiredRelationDeclaration):
                    raise TypeError(
                        f"{declaration_type.__name__} supplies finding_spec outside "
                        "the required-relation declaration hierarchy"
                    )
                return declaration_type
        raise TypeError(f"{cls.__name__} has no finding_spec declaration")

    @classmethod
    def resolved_detector_declaration(cls) -> DetectorDeclaration[object] | None:
        """Return the generated detector's retained nominal authority, if any."""

        declaration = cls.detector_declaration
        if declaration is None:
            return None
        if not isinstance(declaration, DetectorDeclaration):
            raise TypeError(
                f"{cls.__name__}.detector_declaration must be a DetectorDeclaration"
            )
        return declaration

    @classmethod
    @lru_cache(maxsize=None)
    def required_relation_source(cls) -> SourceLocation:
        """Recover the source declaration that owns the executed relation."""

        detector_declaration = cls.resolved_detector_declaration()
        if detector_declaration is not None:
            return detector_declaration.source
        declaration_type = cls.required_relation_declaration_type()
        source_path = inspect.getsourcefile(declaration_type)
        if source_path is None:
            raise TypeError(
                f"Cannot recover source for {declaration_type.__qualname__}"
            )
        _source_lines, first_line = inspect.getsourcelines(declaration_type)
        return SourceLocation(source_path, first_line, declaration_type.__qualname__)

    @classmethod
    def required_relation_pattern_id(cls) -> PatternId:
        """Derive the required pattern from the MRO-selected spec owner."""

        return cls.required_relation_finding_spec().pattern_id

    @classmethod
    def required_relation_finding_spec(cls) -> FindingSpec:
        """Return the finding semantics owned by the selected MRO declaration."""

        detector_declaration = cls.resolved_detector_declaration()
        if detector_declaration is not None:
            return detector_declaration.finding_spec
        declaration_type = cls.required_relation_declaration_type()
        return cast(FindingSpec, vars(declaration_type)["finding_spec"])

    @classmethod
    def required_relation_for_finding(
        cls,
        finding: RefactorFinding,
    ) -> FindingObligationClass:
        """Resolve a finding's wire id to its nominal required-relation owner."""

        detector_type = cls.registered_detector_type_for_id(finding.detector_id)
        if detector_type is None:
            raise ValueError(
                f"Finding {finding.stable_id} names unregistered detector "
                f"{finding.detector_id!r}; its required relation is unknown."
            )
        return FindingObligationClass.from_semantics(
            finding,
            declaration=detector_type.required_relation_declaration_type(),
        )

    @classmethod
    def detector_family_base_names(cls) -> frozenset[str]:
        return frozenset(
            detector_type.__name__
            for detector_type in (cls, *loaded_nominal_descendants(cls))
        )

    @classmethod
    def ssot_authority_detector_ids(cls) -> frozenset[str]:
        return cls._detector_ids_for_nominal_relation(
            cls.registered_detector_types(),
            SsotAuthorityBoundaryDetector,
        )

    @classmethod
    def semantic_mirror_detector_ids(cls) -> frozenset[str]:
        return cls._detector_ids_for_nominal_relation(
            cls.registered_detector_types(),
            SemanticMirrorIssueDetector,
        )

    @staticmethod
    @lru_cache(maxsize=None)
    def _detector_ids_for_nominal_relation(
        detector_types: tuple[type[IssueDetector], ...],
        relation_type: type[IssueDetector],
    ) -> frozenset[str]:
        return frozenset(
            detector_id
            for detector_type in detector_types
            for detector_id in (detector_type.effective_detector_id(),)
            if detector_id is not None and issubclass(detector_type, relation_type)
        )

    @classmethod
    def effective_detector_id(cls) -> str | None:
        if cls.detector_id is not None:
            return cls.detector_id
        return _detector_id_from_class_name(cls.__name__, cls)

    @classmethod
    def scan_stage(cls, phase: str) -> str:
        """The scan-deadline stage while ``phase`` runs this detector."""
        return f"{phase}:{cls.effective_detector_id() or cls.__qualname__}"

    @ScanCache.scope()
    def detect(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        """One detection is one analysis invocation: its modules share a scan scope."""
        return self._normalize_findings(self._collect_findings(modules, config), config)

    def detect_with_prepared_projections(
        self,
        modules: ParsedModuleSet,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: Mapping[Hashable, object],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        """Run this detector using pre-collected compact projections when applicable."""
        del projections_by_family, shared_contexts
        return self.detect(modules, config)

    @staticmethod
    def _normalize_findings(
        findings: list[RefactorFinding], config: DetectorConfig
    ) -> list[RefactorFinding]:
        """Apply the common detector output contract to one finding stream."""

        return sorted(
            findings,
            key=lambda finding: (finding.pattern_id, finding.title, finding.summary),
        )

    def build_finding(
        self,
        summary: str,
        evidence: tuple[SourceLocation, ...],
        /,
        context: FindingBuildContext | None = None,
        **overrides: Unpack[FindingBuildContextKwargs],
    ) -> RefactorFinding:
        detector_id = type(self).effective_detector_id()
        if detector_id is None:
            raise TypeError(f"{type(self).__name__} has no detector_id")
        return (
            type(self)
            .required_relation_finding_spec()
            .build(
                detector_id,
                summary,
                evidence,
                context=context,
                **overrides,
            )
        )

    @abstractmethod
    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        raise NotImplementedError

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        """Return compact projection families required by this detector, if any."""

        return ()

    @classmethod
    def implementation_projection_families(cls):
        """Return compact projection families that govern this detector's implementation hash."""
        return ()

    @classmethod
    def dirty_pooled_group_context_builder(cls):
        """Return the shared group context builder when this detector pools multiple projection families."""
        return None


class SsotAuthorityBoundaryDetector(IssueDetector):
    """Nominal detector relation whose findings open an SSOT proof boundary."""

    @staticmethod
    def _normalize_findings(
        findings: list[RefactorFinding],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        normalized = IssueDetector._normalize_findings(findings, config)
        for finding in normalized:
            finding.required_projection_evidence()
        return normalized


class SemanticMirrorIssueDetector(SsotAuthorityBoundaryDetector):
    """Semantic mirror whose projection witness is explicit and authority may be unknown."""


class PerModuleIssueDetector(IssueDetector):
    """Detector base that evaluates one parsed module at a time."""

    cache_granularity: ClassVar[DetectorCacheGranularity] = (
        DetectorCacheGranularity.PER_MODULE
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for module in modules:
            findings.extend(self._findings_for_module(module, config))
        return findings

    @abstractmethod
    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        raise NotImplementedError


class SourceLocalIssueDetectorMixin(ABC):
    """Exact source-only producer under an existing local detector authority.

    Returning ``None`` requests the ordinary Python-AST implementation for the
    current source. This keeps migration incremental without creating a second
    detector registry or weakening findings on unsupported syntax.
    """

    def detect_source(
        self,
        module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
        config: DetectorConfig,
    ) -> list[RefactorFinding] | None:
        findings = self._findings_for_source(module, syntax_index, config)
        if findings is None:
            return None
        if not isinstance(self, IssueDetector):
            raise TypeError("source-local detector mixin requires IssueDetector")
        return self._normalize_findings(findings, config)

    @abstractmethod
    def _findings_for_source(
        self,
        module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
        config: DetectorConfig,
    ) -> list[RefactorFinding] | None:
        raise NotImplementedError


class PerModuleSemanticMirrorIssueDetector(
    SemanticMirrorIssueDetector,
    PerModuleIssueDetector,
):
    """Per-module detector base for semantic mirror surfaces."""


class ContextualModuleIssueDetector(IssueDetector):
    """Detector base for per-module findings that need repo-level context."""

    cache_granularity: ClassVar[DetectorCacheGranularity] = (
        DetectorCacheGranularity.CONTEXTUAL_MODULE
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for module in modules:
            findings.extend(self.findings_for_module_context(module, modules, config))
        return findings

    @classmethod
    @abstractmethod
    def context_signature(
        cls, modules: ParsedModuleSet, config: DetectorConfig
    ) -> str:
        raise NotImplementedError

    def findings_for_module_context(
        self,
        module: ParsedModule,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_for_module_context(module, modules, config)

    @abstractmethod
    def _findings_for_module_context(
        self,
        module: ParsedModule,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        raise NotImplementedError


class PreparedContextualGlobalAnalysis(ABC):
    """One immutable context projection shared by cache lookup and detection."""

    context_signature: str

    @abstractmethod
    def findings(self) -> list[RefactorFinding]:
        raise NotImplementedError


@dataclass(frozen=True)
class DeferredContextualGlobalAnalysis(PreparedContextualGlobalAnalysis):
    """Default preparation for detectors without a reusable semantic projection."""

    detector: IssueDetector
    modules: ParsedModuleSet
    config: DetectorConfig
    context_signature: str

    def findings(self) -> list[RefactorFinding]:
        return self.detector.detect(self.modules, self.config)


class ContextualGlobalCacheContract(ABC):
    """Nominal cache contract for global detectors keyed by semantic context."""

    cache_granularity: ClassVar[DetectorCacheGranularity] = (
        DetectorCacheGranularity.CONTEXTUAL_GLOBAL
    )

    @classmethod
    @abstractmethod
    def context_signature(
        cls, modules: ParsedModuleSet, config: DetectorConfig
    ) -> str:
        raise NotImplementedError

    def prepare_analysis(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> PreparedContextualGlobalAnalysis:
        """Project cache identity once and retain any reusable detector state."""

        return DeferredContextualGlobalAnalysis(
            detector=cast(IssueDetector, self),
            modules=modules,
            config=config,
            context_signature=type(self).context_signature(modules, config),
        )

    def uses_semantic_descent_graph(self) -> bool:
        """Whether this cache contract requires the semantic descent graph."""
        return False


CompactProjectionItemT = TypeVar("CompactProjectionItemT")
CompactProjectionGroups: TypeAlias = dict[
    type[CollectedFamily],
    Sequence[object],
]
CompactProjectionContextBuilder: TypeAlias = Callable[
    [Sequence[object], DetectorConfig],
    object,
]
CompactProjectionGroupContextBuilder: TypeAlias = Callable[
    [CompactProjectionGroups],
    object,
]
CompactReportContextPromotionPredicate: TypeAlias = Callable[
    [CompactProjectionGroups, DetectorConfig],
    bool,
]
CompactDerivedContextT = TypeVar("CompactDerivedContextT")


@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
def _compact_class_repository_contexts_by_ids() -> dict[
    tuple[tuple[int, ...], DetectorConfig],
    tuple[tuple[CompactModuleClassProjection, ...], CompactClassRepositoryContext],
]:
    """Share ``CompactClassRepositoryContext`` across detectors inside a ``ScanCache``."""

    return {}




_IDENT_TOKEN_RE = re.compile(r"[A-Za-z_]\w*")
_QUOTED_LITERAL_RE = re.compile(r"""(?:'([^'\n\\]+)'|"([^"\n\\]+)")""")
_CLASS_DEF_NAME_RE = re.compile(r"\bclass\s+([A-Za-z_]\w*)\b")


@ScanCache.cached
def _scan_source_token_cache() -> dict[
    tuple[str, tuple[tuple[str, int], ...]],
    tuple[tuple[str, ...], dict[str, tuple[str, ...]]],
]:
    return {}


def _source_index_cache_key(
    kind: str,
    sources_by_mod: Mapping[str, str],
) -> tuple[tuple[str, tuple[tuple[str, int], ...]], tuple[str, ...]]:
    items = tuple((mod, id(src)) for mod, src in sources_by_mod.items())
    keep_alive = tuple(sources_by_mod.values())
    return (kind, items), keep_alive


def cached_identifier_to_modules(
    sources_by_mod: Mapping[str, str],
) -> Mapping[str, tuple[str, ...]]:
    """Return a scan-cached inverted index from identifier token to module names."""

    cache = _scan_source_token_cache()
    key, keep_alive = _source_index_cache_key("ident", sources_by_mod)
    cached = cache.get(key)
    if cached is not None:
        return cached[1]
    inv: dict[str, list[str]] = {}
    findall = _IDENT_TOKEN_RE.findall
    for mod_name, source in sources_by_mod.items():
        for tok in set(findall(source)):
            bucket = inv.get(tok)
            if bucket is None:
                inv[tok] = [mod_name]
            else:
                bucket.append(mod_name)
    frozen = {tok: tuple(mods) for tok, mods in inv.items()}
    cache[key] = (keep_alive, frozen)
    return frozen


def cached_quoted_literal_to_modules(
    sources_by_mod: Mapping[str, str],
) -> Mapping[str, tuple[str, ...]]:
    """Return a scan-cached inverted index from single-line quoted string literal to module names."""

    cache = _scan_source_token_cache()
    key, keep_alive = _source_index_cache_key("quoted", sources_by_mod)
    cached = cache.get(key)
    if cached is not None:
        return cached[1]
    inv: dict[str, list[str]] = {}
    finditer = _QUOTED_LITERAL_RE.finditer
    for mod_name, source in sources_by_mod.items():
        if "'" not in source and '"' not in source:
            continue
        seen: set[str] = set()
        for match in finditer(source):
            val = match.group(1) or match.group(2)
            if val not in seen:
                seen.add(val)
                bucket = inv.get(val)
                if bucket is None:
                    inv[val] = [mod_name]
                else:
                    bucket.append(mod_name)
    frozen = {lit: tuple(mods) for lit, mods in inv.items()}
    cache[key] = (keep_alive, frozen)
    return frozen


def cached_class_def_to_modules(
    sources_by_mod: Mapping[str, str],
) -> Mapping[str, tuple[str, ...]]:
    """Return a scan-cached inverted index from defined class name to module names."""

    cache = _scan_source_token_cache()
    key, keep_alive = _source_index_cache_key("class_def", sources_by_mod)
    cached = cache.get(key)
    if cached is not None:
        return cached[1]
    inv: dict[str, list[str]] = {}
    findall = _CLASS_DEF_NAME_RE.findall
    for mod_name, source in sources_by_mod.items():
        if "class " not in source and "class\t" not in source:
            continue
        for cls_name in set(findall(source)):
            bucket = inv.get(cls_name)
            if bucket is None:
                inv[cls_name] = [mod_name]
            else:
                bucket.append(mod_name)
    frozen = {name: tuple(mods) for name, mods in inv.items()}
    cache[key] = (keep_alive, frozen)
    return frozen


@dataclass(frozen=True)
class FocusedCompactScopeContext:
    """Shared target projections and class graph for report-scoped compact narrowing."""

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
        return {
            file_path: mod_name
            for mod_name, file_path in self.file_path_by_mod.items()
        }

    def module_names_for_file_paths(
        self, file_paths: Iterable[str]
    ) -> frozenset[str]:
        by_path = self.mod_name_by_file_path
        return frozenset(
            mod_name
            for file_path in file_paths
            if (mod_name := by_path.get(file_path)) is not None
        )

    def module_names_for_symbols(self, symbols: Iterable[str]) -> frozenset[str]:
        classes = self.class_index.classes_by_symbol
        return frozenset(
            indexed.module_name
            for sym in symbols
            if (indexed := classes.get(sym)) is not None
        )

    def modules_mentioning_identifiers(
        self, names: Iterable[str]
    ) -> frozenset[str]:
        inv = cached_identifier_to_modules(self.sources_by_mod)
        out: set[str] = set()
        for name in names:
            mods = inv.get(name)
            if mods is not None:
                out.update(mods)
        return frozenset(out)

    def modules_mentioning_quoted_literals(
        self, literals: Iterable[str]
    ) -> frozenset[str]:
        inv = cached_quoted_literal_to_modules(self.sources_by_mod)
        out: set[str] = set()
        for literal in literals:
            mods = inv.get(literal)
            if mods is not None:
                out.update(mods)
        return frozenset(out)

    def modules_defining_classes(
        self, names: Iterable[str]
    ) -> frozenset[str]:
        inv = cached_class_def_to_modules(self.sources_by_mod)
        out: set[str] = set()
        for name in names:
            mods = inv.get(name)
            if mods is not None:
                out.update(mods)
        return frozenset(out)


@dataclass(frozen=True)
class CompactClassRepositoryContext:
    """One scan-scoped inheritance graph plus lazily shared derived indexes."""

    projections: Sequence[CompactModuleClassProjection]
    config: DetectorConfig
    class_index: CompactClassFamilyIndex
    focused_class_symbols: frozenset[str] | None = None
    _derived: dict[Hashable, object] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def from_projections(
        cls,
        projections: Sequence[CompactModuleClassProjection],
        config: DetectorConfig,
    ) -> CompactClassRepositoryContext:
        raw_tuple = tuple(projections)
        if ScanCache.active() is not None:
            cache = _compact_class_repository_contexts_by_ids()
            cache_key = (tuple(id(projection) for projection in raw_tuple), config)
            cached = cache.get(cache_key)
            if cached is not None:
                return cached[1]
            resolved = repository_settled_projections(raw_tuple)
            index_source = (
                projections
                if len(resolved) == len(raw_tuple)
                and all(
                    settled is original for settled, original in zip(resolved, raw_tuple)
                )
                else resolved
            )
            built = cls(
                projections=resolved,
                config=config,
                class_index=build_compact_class_family_index(index_source),
            )
            cache[cache_key] = (raw_tuple, built)
            return built
        resolved = repository_settled_projections(raw_tuple)
        index_source = (
            projections
            if len(resolved) == len(raw_tuple)
            and all(settled is original for settled, original in zip(resolved, raw_tuple))
            else resolved
        )
        return cls(
            projections=resolved,
            config=config,
            class_index=build_compact_class_family_index(index_source),
        )

    @classmethod
    def from_projection_groups(
        cls,
        projections_by_family: CompactProjectionGroups,
    ) -> CompactClassRepositoryContext:
        return cls.from_projections(
            CompactModuleClassProjectionFamily.modules_in(projections_by_family),
            DetectorConfig(),
        )

    @classmethod
    def require(cls, context: object | None) -> CompactClassRepositoryContext:
        if not isinstance(context, cls):
            raise TypeError("compact class repository context is unavailable")
        return context

    def cached(
        self,
        key: Hashable,
        builder: Callable[[], CompactDerivedContextT],
    ) -> CompactDerivedContextT:
        if key not in self._derived:
            self._derived[key] = builder()
        return cast(CompactDerivedContextT, self._derived[key])

    @classmethod
    def shared_context_key(cls) -> CompactProjectionContextCacheKey:
        return CompactProjectionContextCacheKey(
            CompactModuleClassProjectionFamily,
            cast(CompactProjectionContextBuilder, cls.from_projections),
        )

    def release_derived(self) -> None:
        """Release single-family indexes after their detector group completes."""

        self._derived.clear()


CompactProjectionContextCacheKey = declare_record('CompactProjectionContextCacheKey', [('family', 'type[CollectedFamily]'), ('context_builder', 'CompactProjectionContextBuilder')])


CompactProjectionGroupContextCacheKey = declare_record('CompactProjectionGroupContextCacheKey', [('context_builder', 'CompactProjectionGroupContextBuilder')])


class CompactModuleProjectionDetectorMixin(
    IssueDetector,
    Generic[CompactProjectionItemT],
):
    """Global detector whose cross-module input is a compact cached fact family."""

    module_projection_family: ClassVar[type[CollectedFamily]]
    compact_shared_context_builder: ClassVar[CompactProjectionContextBuilder | None] = (
        None
    )
    compact_report_class_header_core_safe: ClassVar[bool] = False
    compact_class_projection_fact: ClassVar[type[object] | None] = None
    compact_report_context_promotion_predicate: ClassVar[
        CompactReportContextPromotionPredicate | None
    ] = None
    compact_analysis_priority: ClassVar[int] = 0
    pure_compact_projection_function: ClassVar[bool] = True

    @classmethod
    def compact_projection_families(
        cls,
    ) -> tuple[type[CollectedFamily], ...]:
        return (cls.module_projection_family,)

    @classmethod
    def carry_forward_projection_families(
        cls,
        *,
        same_report_roots: bool,
    ) -> tuple[type[CollectedFamily], ...]:
        _ = same_report_roots
        if not cls.cache_granularity.is_repository_global:
            return ()
        return cls.compact_projection_families()

    @classmethod
    def report_scope_can_promote(
        cls, target_modules: ParsedModuleSet, config: DetectorConfig
    ) -> bool:
        return cls.compact_report_context_can_promote(
            cls.compact_module_projection_groups(target_modules), config
        )

    @classmethod
    def compact_report_context_can_promote(
        cls,
        target_projections_by_family: CompactProjectionGroups,
        config: DetectorConfig,
    ) -> bool:
        """Conservatively admit context unless an exact witness rejects it."""

        predicate = cls.compact_report_context_promotion_predicate
        if predicate is not None:
            return predicate(target_projections_by_family, config)
        families = cls.compact_projection_families()
        if len(families) == 1:
            family = families[0]
            demand = family.report_demand(
                target_projections_by_family.get(family, ()),
                config,
            )
            if demand is not None and not family.report_demand_includes_context(demand):
                return False
        return cls.has_required_target_projections(families, target_projections_by_family)

    @classmethod
    def compact_module_projection_groups(
        cls,
        modules: Sequence[ParsedModule],
    ) -> CompactProjectionGroups:
        families = cls.compact_projection_families()
        for family in families:
            CollectedFamilyCacheContext.preload_family_batches(modules, family)
        if len(families) <= 1:
            return {
                family: tuple(
                    projection
                    for module in modules
                    for projection in collect_family_items(module, family)
                )
                for family in families
            }
        grouped: dict[type[CollectedFamily[Any]], list[Any]] = {
            family: [] for family in families
        }
        for module in modules:
            for family in families:
                grouped[family].extend(collect_family_items(module, family))
        return {family: tuple(items) for family, items in grouped.items()}

    @classmethod
    def compact_module_projections(
        cls,
        modules: Sequence[ParsedModule],
    ) -> tuple[CompactProjectionItemT, ...]:
        return tuple(
            cast(CompactProjectionItemT, projection)
            for module in modules
            for projection in collect_family_items(
                module,
                cls.module_projection_family,
            )
        )

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_from_compact_projection_groups(
            type(self).compact_module_projection_groups(modules),
            config,
        )

    def _findings_from_compact_projection_groups(
        self,
        projections_by_family: dict[type[CollectedFamily], Sequence[object]],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        families = type(self).compact_projection_families()
        if len(families) != 1:
            raise TypeError(
                f"{type(self).__name__} must implement its multi-family compact join"
            )
        return self._findings_from_compact_projections(
            families[0].modules_in(projections_by_family),
            config,
        )

    def _findings_from_compact_context(
        self,
        projections: Sequence[CompactProjectionItemT],
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del context
        return self._findings_from_compact_projections(projections, config)

    @classmethod
    def builds_single_family_shared_context_for(
        cls,
        family: type[CollectedFamily],
    ) -> bool:
        return (
            cls.compact_shared_context_builder is not None
            and cls.module_projection_family is family
        )

    @classmethod
    def prebuild_in_memory_shared_context(
        cls,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: MutableMapping[Hashable, object],
        config: DetectorConfig,
    ) -> None:
        """Build this detector's shared single-family context once per scan."""

        builder = cls.compact_shared_context_builder
        if builder is None:
            return
        family = cls.module_projection_family
        if family not in projections_by_family:
            return
        key = CompactProjectionContextCacheKey(family, builder)
        if key not in shared_contexts:
            context = builder(projections_by_family[family], config)
            shared_contexts[key] = context
            if builder is CompactClassRepositoryContext.from_projections:
                shared_contexts.setdefault(
                    CompactProjectionGroupContextCacheKey(
                        CompactClassFamilyIndex.from_projection_groups
                    ),
                    CompactClassRepositoryContext.require(context).class_index,
                )

    def detect_with_prepared_projections(
        self,
        modules: ParsedModuleSet,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: Mapping[Hashable, object],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        family = type(self).module_projection_family
        if family not in projections_by_family:
            return cast(IssueDetector, self).detect(modules, config)
        projections = cast(
            Sequence[CompactProjectionItemT], projections_by_family[family]
        )
        builder = type(self).compact_shared_context_builder
        context: object | None = None
        if builder is not None:
            key = CompactProjectionContextCacheKey(family, builder)
            context = (
                shared_contexts[key]
                if key in shared_contexts
                else builder(projections, config)
            )
        return cast(IssueDetector, self)._normalize_findings(
            self._findings_from_compact_context(projections, context, config),
            config,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        """Derive focused-scope detection once from `focused_context_modules_by_family`."""

        if not type(self).narrows_focused_context:
            return super().detect_focused_report_scope(modules, config, includes_path)
        target_modules = tuple(m for m in modules.modules if includes_path(m.path))
        if not target_modules:
            return []
        families = type(self).compact_projection_families()
        target_module_names = frozenset(m.module_name for m in target_modules)
        target_file_paths = frozenset(m.file_path for m in target_modules)
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            CompactModuleClassProjectionFamily,
        )
        class_projections = cast(
            tuple[CompactModuleClassProjection, ...],
            tuple(
                proj
                for m in modules.modules
                for proj in collect_family_items(m, CompactModuleClassProjectionFamily)
            ),
        )
        class_index = CompactClassFamilyIndex.from_projection_groups(
            {CompactModuleClassProjectionFamily: class_projections}
        )
        non_class_families = tuple(
            family for family in families if family is not CompactModuleClassProjectionFamily
        )
        for family in non_class_families:
            CollectedFamilyCacheContext.preload_family_batches(target_modules, family)
        target_items_by_family: dict[type[CollectedFamily], tuple[object, ...]] = {
            CompactModuleClassProjectionFamily: tuple(
                proj
                for proj in class_projections
                if proj.module_name in target_module_names
            ),
            **{
                family: tuple(
                    item
                    for m in target_modules
                    for item in collect_family_items(m, family)
                )
                for family in non_class_families
            },
        }
        scope_context = FocusedCompactScopeContext(
            class_index=class_index,
            class_projections=class_projections,
            target_module_names=target_module_names,
            target_file_paths=target_file_paths,
            sources_by_mod={m.module_name: m.source for m in modules.modules},
            file_path_by_mod={m.module_name: m.file_path for m in modules.modules},
            target_items_by_family=target_items_by_family,
            config=config,
            roots=tuple(dict.fromkeys(m.path.parent for m in target_modules)),
        )
        narrowing = type(self).focused_context_modules_by_family(scope_context)
        if narrowing is not None and len(narrowing) == 0:
            return []
        grouped: CompactProjectionGroups = {}
        for family in families:
            if family is CompactModuleClassProjectionFamily:
                grouped[family] = class_projections
                continue
            req_mods = None if narrowing is None else narrowing.get(family, None)
            if req_mods is None:
                needed_modules = modules.modules
            else:
                needed_names = req_mods | target_module_names
                needed_modules = tuple(
                    m for m in modules.modules if m.module_name in needed_names
                )
            CollectedFamilyCacheContext.preload_family_batches(needed_modules, family)
            grouped[family] = tuple(
                item
                for m in needed_modules
                for item in collect_family_items(m, family)
            )
        shared_contexts: dict[Hashable, object] = {
            CompactProjectionGroupContextCacheKey(
                CompactClassFamilyIndex.from_projection_groups
            ): class_index
        }
        findings = self.detect_with_prepared_projections(
            modules,
            grouped,
            shared_contexts,
            config,
        )
        return [
            finding
            for finding in findings
            if any(loc.file_path in target_file_paths for loc in finding.evidence)
        ]

    @abstractmethod
    def _findings_from_compact_projections(
        self,
        projections: Sequence[CompactProjectionItemT],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        raise NotImplementedError

    @classmethod
    def has_required_target_projections(cls, families, target_projections_by_family):
        """Check whether target projections satisfy this detector's promotion requirement."""
        return True

    @classmethod
    def implementation_projection_families(cls):
        return cls.compact_projection_families()


class RequireAnyTargetProjectionMixin:
    """Promote report context only when the target holds at least one family projection."""

    @classmethod
    def has_required_target_projections(
        cls,
        families: tuple[type[CollectedFamily], ...],
        target_projections_by_family: CompactProjectionGroups,
    ) -> bool:
        return any(target_projections_by_family.get(family, ()) for family in families)


class ImpureFocusedCompactProjectionMixin:
    """Compact-projection detector that reads external state (type checker or
    destination tables), so it never carries forward cached compact projections
    and runs in focused report scope."""

    pure_compact_projection_function: ClassVar[bool] = False
    supports_focused_report_scope: ClassVar[bool] = True

    @classmethod
    def carry_forward_projection_families(
        cls,
        *,
        same_report_roots: bool,
    ) -> tuple[type[CollectedFamily], ...]:
        del same_report_roots
        return ()


class CompactMultiModuleProjectionDetectorMixin(
    CompactModuleProjectionDetectorMixin[object],
):
    """Global detector joining two or more reusable compact fact families."""

    module_projection_families: ClassVar[tuple[type[CollectedFamily], ...]]
    compact_shared_group_context_builder: ClassVar[
        staticmethod[[CompactProjectionGroups], object] | None
    ] = None

    @classmethod
    def compact_projection_families(
        cls,
    ) -> tuple[type[CollectedFamily], ...]:
        families = cls.module_projection_families
        if len(families) < 2 or len(set(families)) != len(families):
            raise TypeError(
                f"{cls.__name__} requires at least two distinct compact families"
            )
        return families

    @classmethod
    def compact_module_projections(
        cls,
        modules: Sequence[ParsedModule],
    ) -> tuple[object, ...]:
        del modules
        raise TypeError(f"{cls.__name__} requires compact_module_projection_groups()")

    def _findings_from_compact_projections(
        self,
        projections: Sequence[object],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del projections, config
        raise TypeError(f"{type(self).__name__} requires grouped compact projections")

    @classmethod
    def compact_projection_group_context(
        cls,
        projections_by_family: CompactProjectionGroups,
    ) -> object | None:
        builder = cls.compact_shared_group_context_builder
        return None if builder is None else builder(projections_by_family)

    def _findings_from_compact_projection_groups(
        self,
        projections_by_family: CompactProjectionGroups,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_from_compact_projection_groups_context(
            projections_by_family,
            type(self).compact_projection_group_context(projections_by_family),
            config,
        )

    @abstractmethod
    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del context
        return self._findings_from_compact_projection_groups(
            projections_by_family,
            config,
        )

    def _stream_findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> CompactFindingStream | None:
        del projections_by_family, context, config
        return None

    @classmethod
    def builds_single_family_shared_context_for(
        cls,
        family: type[CollectedFamily],
    ) -> bool:
        del family
        return False

    @classmethod
    def prebuild_in_memory_shared_context(
        cls,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: MutableMapping[Hashable, object],
        config: DetectorConfig,
    ) -> None:
        """Build this detector's shared multi-family context once per scan."""

        del config
        builder = cls.compact_shared_group_context_builder
        if builder is None:
            return
        families = cls.compact_projection_families()
        if not all(family in projections_by_family for family in families):
            return
        key = CompactProjectionGroupContextCacheKey(builder)
        if key not in shared_contexts:
            grouped = {family: projections_by_family[family] for family in families}
            shared_contexts[key] = builder(grouped)

    def detect_with_prepared_projections(
        self,
        modules: ParsedModuleSet,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: Mapping[Hashable, object],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        families = type(self).compact_projection_families()
        if not all(family in projections_by_family for family in families):
            return cast(IssueDetector, self).detect(modules, config)
        grouped: CompactProjectionGroups = {
            family: projections_by_family[family] for family in families
        }
        builder = type(self).compact_shared_group_context_builder
        context: object | None = None
        if builder is not None:
            key = CompactProjectionGroupContextCacheKey(builder)
            context = (
                shared_contexts[key] if key in shared_contexts else builder(grouped)
            )
        return cast(IssueDetector, self)._normalize_findings(
            self._findings_from_compact_projection_groups_context(
                grouped, context, config
            ),
            config,
        )

    @classmethod
    def dirty_pooled_group_context_builder(cls):
        return cls.compact_shared_group_context_builder


class CompactClassIndexMultiProjectionDetector(
    CompactMultiModuleProjectionDetectorMixin,
):
    """Multi-family detector whose join is anchored by one compact class graph."""

    compact_shared_group_context_builder = staticmethod(
        CompactClassFamilyIndex.from_projection_groups
    )


_SpecProjectionT = TypeVar("_SpecProjectionT")


def path_outside_scope(paths: tuple[str, ...], in_scope_paths: frozenset[str]) -> bool:
    """True when focused-scope filtering is active and none of `paths` is in scope."""
    return bool(in_scope_paths) and not any(path in in_scope_paths for path in paths)


class SingleProjectionSpecDetector(
    CompactClassIndexMultiProjectionDetector,
    Generic[_SpecProjectionT],
):
    """Shared compact-index substrate for detectors driven by one CollectedFamily."""

    supports_focused_report_scope = True
    primary_projection_family: ClassVar[type[CollectedFamily]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        primary = cls.__dict__.get("primary_projection_family")
        if primary is not None and "module_projection_families" not in cls.__dict__:
            cls.module_projection_families = (
                primary,
                CompactModuleClassProjectionFamily,
            )
        super().__init_subclass__(**kwargs)

    def _focused_target_modules(
        self,
        modules: ParsedModuleSet,
        in_scope_modules: tuple[ParsedModule, ...],
    ) -> tuple[ParsedModule, ...]:
        del in_scope_modules
        return modules.modules

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[_SpecProjectionT],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[_SpecProjectionT],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(
                class_index, projections, in_scope_paths
            )
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = cast(
            Sequence[_SpecProjectionT],
            self.primary_projection_family.modules_in(projections_by_family),
        )
        return self._build_all(class_index, projections, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_modules = tuple(
            module for module in modules.modules if includes_path(module.path)
        )
        in_scope_paths = frozenset(module.file_path for module in in_scope_modules)
        if not in_scope_paths:
            return []
        target_modules = self._focused_target_modules(modules, in_scope_modules)
        class_index = CompactClassFamilyIndex.from_modules(target_modules)
        CollectedFamilyCacheContext.preload_family_batches(
            target_modules,
            self.primary_projection_family,
        )
        projections = cast(
            tuple[_SpecProjectionT, ...],
            tuple(
                projection
                for module in target_modules
                for projection in collect_family_items(
                    module, self.primary_projection_family
                )
            ),
        )
        return self._build_all(class_index, projections, in_scope_paths)


@dataclass(frozen=True)
class CompactFindingStream:
    """Counted one-pass findings emitted by a bounded compact global join."""

    finding_count: int
    chunks: Iterator[tuple[RefactorFinding, ...]]

    def __post_init__(self) -> None:
        if self.finding_count < 0:
            raise ValueError("compact finding stream count must be non-negative")

    def __iter__(self) -> Iterator[RefactorFinding]:
        for chunk in self.chunks:
            yield from chunk


class SemanticDescentGraphIssueDetector(ContextualGlobalCacheContract):
    """Detector contract for findings derived from the cached descent graph."""

    @abstractmethod
    def _collect_findings_from_graph(
        self,
        graph: SemanticDescentGraph,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        raise NotImplementedError

    def _collect_focused_findings_from_graph(
        self,
        graph: SemanticDescentGraph,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        *,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        """Return exact focused findings; subclasses may prune before rendering."""

        return [
            finding
            for finding in self._collect_findings_from_graph(
                graph,
                modules,
                config,
            )
            if any(
                includes_path(Path(evidence.file_path)) for evidence in finding.evidence
            )
        ]

    def uses_semantic_descent_graph(self) -> bool:
        return True


CandidateItemT = TypeVar("CandidateItemT")
FindingValueT = TypeVar("FindingValueT")
AttributeValueT = TypeVar("AttributeValueT")
CandidateSummaryRenderer: TypeAlias = Callable[[CandidateItemT], str]
CandidateEvidenceRenderer: TypeAlias = Callable[
    [CandidateItemT], tuple[SourceLocation, ...]
]
OptionalCandidateCompressionRenderer: TypeAlias = (
    Callable[[CandidateItemT], CompressionCertificate | None] | None
)
OptionalCandidateMetricsRenderer: TypeAlias = (
    Callable[[CandidateItemT], FindingMetrics | None] | None
)
OptionalCandidateValueRenderer: TypeAlias = (
    Callable[[CandidateItemT], FindingValueT | None] | None
)
ManualRecordConstructorFieldPartition: TypeAlias = tuple[
    tuple[str, ...], tuple[str, ...]
]
ModuleNamedSequenceMap: TypeAlias = dict[str, tuple[int, tuple[ast.AST, ...]]]
NormalizedRoleFieldMap: TypeAlias = tuple[
    tuple[SemanticFieldRole, tuple[str, ...]], ...
]


def _attribute_projection(attribute_name: str) -> Callable[[object], AttributeValueT]:
    return cast(Callable[[object], AttributeValueT], attrgetter(attribute_name))


ResolvedTypeNamePartition: TypeAlias = tuple[tuple[str, ...], tuple[str, ...]]
SelfCastAliasPartition: TypeAlias = tuple[tuple[str, ...], tuple[str, ...]]


class CandidateFindingRendererABC(Generic[CandidateItemT], ABC):
    """Render one candidate through the detector's finding construction contract."""

    @abstractmethod
    def build(
        self, detector: IssueDetector, candidate: CandidateItemT
    ) -> RefactorFinding:
        raise NotImplementedError


@dataclass(frozen=True)
class CallableCandidateFindingRenderer(CandidateFindingRendererABC[CandidateItemT]):
    """Keep a renderer's expressions in one invocation and one lexical scope."""

    render: Callable[[IssueDetector, CandidateItemT], RefactorFinding]

    def build(
        self, detector: IssueDetector, candidate: CandidateItemT
    ) -> RefactorFinding:
        return self.render(detector, candidate)


@dataclass(frozen=True)
class CandidateFindingRenderer(CandidateFindingRendererABC[CandidateItemT]):
    target_finding_type: ClassVar[type[RefactorFinding]] = RefactorFinding
    summary: CandidateSummaryRenderer[CandidateItemT]
    evidence: CandidateEvidenceRenderer[CandidateItemT]
    compression_certificate: OptionalCandidateCompressionRenderer[CandidateItemT] = None
    metrics: OptionalCandidateMetricsRenderer[CandidateItemT] = None
    projection_evidence: OptionalCandidateValueRenderer[
        CandidateItemT,
        SourceLocation,
    ] = None
    authority_evidence: OptionalCandidateValueRenderer[
        CandidateItemT,
        SourceLocation,
    ] = None

    @classmethod
    def presentation_context_tokens(cls) -> frozenset[str]:
        return frozenset(
            token for field_item in fields(cls) for token in field_item.name.split("_")
        )

    def _optional_value(
        self,
        candidate: CandidateItemT,
        value: OptionalCandidateValueRenderer[CandidateItemT, FindingValueT],
    ) -> FindingValueT | None:
        return None if value is None else value(candidate)

    def build_context(self, candidate: CandidateItemT) -> FindingBuildContext:
        return FindingBuildContext(
            compression_certificate=self._optional_value(
                candidate, self.compression_certificate
            ),
            metrics=self._optional_value(candidate, self.metrics),
            projection_evidence=self._optional_value(
                candidate,
                self.projection_evidence,
            ),
            authority_evidence=self._optional_value(
                candidate,
                self.authority_evidence,
            ),
        )

    def build(
        self, detector: IssueDetector, candidate: CandidateItemT
    ) -> RefactorFinding:
        return detector.build_finding(
            self.summary(candidate),
            self.evidence(candidate),
            self.build_context(candidate),
        )


@dataclass(frozen=True)
class SourceLocationEvidenceCarrier:
    evidence: SourceLocation


def single_candidate_evidence(
    candidate: SourceLocationEvidenceCarrier,
) -> tuple[SourceLocation, ...]:
    return (candidate.evidence,)


_DEFAULT_FILE_PATH_ATTRIBUTE = "file_path"
_FILE_PATHS_ATTRIBUTE = "file_paths"
_LINE_NUMBERS_ATTRIBUTE = "line_numbers"
_CLASS_NAMES_ATTRIBUTE = "class_names"
_METHOD_SYMBOLS_ATTRIBUTE = "method_symbols"


@dataclass(frozen=True)
class SourceLocationEvidenceProperty:
    file_attribute_name: str = _DEFAULT_FILE_PATH_ATTRIBUTE
    line_attribute_name: str = "line"
    symbol_attribute_name: str = "symbol"

    def __get__(
        self,
        instance: object | None,
        owner: type[object] | None = None,
    ) -> SourceLocation | SourceLocationEvidenceProperty:
        del owner
        if instance is None:
            return self
        return SourceLocation(
            _attribute_projection(self.file_attribute_name)(instance),
            _attribute_projection(self.line_attribute_name)(instance),
            _attribute_projection(self.symbol_attribute_name)(instance),
        )


@dataclass(frozen=True)
class SourceLocationZipEvidenceProperty(SemanticRecord):
    line_numbers_attribute_name: str
    symbol_names_attribute_name: str
    def __get__(
        self,
        instance: object | None,
        owner: type[object] | None = None,
    ) -> tuple[SourceLocation, ...] | SourceLocationZipEvidenceProperty:
        del owner
        if instance is None:
            return self
        return tuple(self._source_locations(instance))

    @abstractmethod
    def _source_locations(self, instance: object) -> Iterable[SourceLocation]:
        raise NotImplementedError


@dataclass(frozen=True)
class ZippedSourceLocationEvidenceProperty(SourceLocationZipEvidenceProperty):
    file_attribute_name: str = _DEFAULT_FILE_PATH_ATTRIBUTE

    def _source_locations(self, instance: object) -> Iterable[SourceLocation]:
        return (
            SourceLocation(
                _attribute_projection(self.file_attribute_name)(instance),
                line,
                symbol,
            )
            for line, symbol in zip(
                _attribute_projection(self.line_numbers_attribute_name)(instance),
                _attribute_projection(self.symbol_names_attribute_name)(instance),
                strict=True,
            )
        )


@dataclass(frozen=True)
class MultiFileZippedSourceLocationEvidenceProperty(SourceLocationZipEvidenceProperty):
    file_paths_attribute_name: str

    def _source_locations(self, instance: object) -> Iterable[SourceLocation]:
        return (
            SourceLocation(file_path, line, symbol)
            for file_path, line, symbol in zip(
                _attribute_projection(self.file_paths_attribute_name)(instance),
                _attribute_projection(self.line_numbers_attribute_name)(instance),
                _attribute_projection(self.symbol_names_attribute_name)(instance),
                strict=True,
            )
        )


_LINE_SYMBOL_EVIDENCE = SourceLocationEvidenceProperty()
_LINE_WITNESS_NAME_EVIDENCE = SourceLocationEvidenceProperty(
    symbol_attribute_name="witness_name"
)
_LINENO_QUALNAME_EVIDENCE = SourceLocationEvidenceProperty(
    line_attribute_name="lineno", symbol_attribute_name="qualname"
)
_LINE_QUALNAME_EVIDENCE = SourceLocationEvidenceProperty(
    symbol_attribute_name="qualname"
)
_LINE_FAMILY_NAME_EVIDENCE = SourceLocationEvidenceProperty(
    symbol_attribute_name="family_name"
)


def _contextual_global_rows_digest(
    detector_type: type[IssueDetector],
    rows: Iterable[tuple[str, ...]],
) -> str:
    """Hash ordered semantic rows without retaining one aggregate repr."""

    digest = hashlib.blake2s(digest_size=16)

    def update_text(marker: bytes, value: str) -> None:
        payload = value.encode("utf-8")
        digest.update(marker)
        digest.update(len(payload).to_bytes(8, byteorder="big"))
        digest.update(payload)

    update_text(b"m", detector_type.__module__)
    update_text(b"q", detector_type.__qualname__)
    for row in rows:
        digest.update(b"r")
        digest.update(len(row).to_bytes(8, byteorder="big"))
        for value in row:
            update_text(b"v", value)
    digest.update(b"e")
    return digest.hexdigest()


def _stable_context_signature_text(value) -> str:
    return repr(_stable_context_signature_payload(value))


def _stable_context_signature_payload(value):
    if isinstance(value, ast.AST):
        return (
            type(value).__qualname__,
            structural_ast_hash(value, include_attributes=True),
        )
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                (
                    dataclass_field.name,
                    _stable_context_signature_payload(
                        _attribute_projection(dataclass_field.name)(value)
                    ),
                )
                for dataclass_field in fields(value)
            ),
        )
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return tuple(
            sorted(
                (
                    _stable_context_signature_payload(key),
                    _stable_context_signature_payload(item),
                )
                for key, item in value.items()
            )
        )
    if isinstance(value, (tuple, list, set, frozenset)):
        return tuple(_stable_context_signature_payload(item) for item in value)
    return value


def _contextual_global_candidate_signature(
    detector_type: type[IssueDetector],
    candidates: Iterable,
) -> str:
    return _contextual_global_rows_digest(
        detector_type,
        ((_stable_context_signature_text(candidate),) for candidate in candidates),
    )


class RenderedFindingMixin(Generic[CandidateItemT]):
    candidate_type: ClassVar[type[CandidateItemT]]
    finding_renderer: ClassVar[CandidateFindingRendererABC[CandidateItemT] | None] = (
        None
    )

    @classmethod
    def required_candidate_type(cls) -> type[CandidateItemT]:
        detector_declaration = cast(
            type[IssueDetector], cls
        ).resolved_detector_declaration()
        if detector_declaration is not None:
            return cast(type[CandidateItemT], detector_declaration.candidate_type)
        return cls.candidate_type

    @classmethod
    def required_finding_renderer(cls) -> CandidateFindingRendererABC[CandidateItemT]:
        detector_declaration = cast(
            type[IssueDetector], cls
        ).resolved_detector_declaration()
        if detector_declaration is not None:
            return cast(
                CandidateFindingRendererABC[CandidateItemT],
                detector_declaration.finding_renderer,
            )
        renderer = cls.finding_renderer
        if renderer is None:
            raise NotImplementedError
        return renderer

    def _finding_for_candidate(self, candidate: CandidateItemT) -> RefactorFinding:
        return (
            type(self)
            .required_finding_renderer()
            .build(cast(IssueDetector, self), candidate)
        )


class CandidateFindingDetector(
    PerModuleIssueDetector,
    RenderedFindingMixin[CandidateItemT],
    Generic[CandidateItemT],
):
    """Detector base for candidate-to-finding pipelines."""

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        return [
            self._finding_for_candidate(candidate)
            for candidate in self._candidate_items(module, config)
        ]

    @abstractmethod
    def _candidate_items(
        self, module: ParsedModule, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        raise NotImplementedError


ModuleCandidateCollector = Callable[[ParsedModule], Sequence[CandidateItemT]]
ConfiguredModuleCandidateCollector = Callable[
    [ParsedModule, DetectorConfig], Sequence[CandidateItemT]
]
SourceModuleCandidateCollector = Callable[
    [SourceModule, NativePythonSyntaxIndex, DetectorConfig],
    Sequence[CandidateItemT] | None,
]
CrossModuleCandidateCollector = Callable[
    [ParsedModuleSet], Sequence[CandidateItemT]
]
ConfiguredCrossModuleCandidateCollector = Callable[
    [ParsedModuleSet, DetectorConfig], Sequence[CandidateItemT]
]
CandidateSortKeyValue: TypeAlias = str | int | float
CandidateSortKey: TypeAlias = tuple[CandidateSortKeyValue, ...]
CandidateSortKeyFunction = Callable[[CandidateItemT], CandidateSortKey]
DetectorCollector: TypeAlias = (
    ModuleCandidateCollector[CandidateItemT]
    | ConfiguredModuleCandidateCollector[CandidateItemT]
    | CrossModuleCandidateCollector[CandidateItemT]
    | ConfiguredCrossModuleCandidateCollector[CandidateItemT]
)


class CandidateCollectorScope(StrEnum):
    """Traversal scope and its collector-input contract."""

    MODULE = "module"
    FLATTENED_MODULE = "flattened_module"
    CROSS_MODULE = "cross_module"

    @cached_property
    def direct_forwarding_calls(self) -> tuple[PositionalForwardingCall, ...]:
        return tuple(
            forwarding
            for declaration in DerivedCandidateCollectorMixin.registered_collector_base_types()
            if declaration.collector_scope is self
            for forwarding in (
                PositionalForwardingCall.from_callable(declaration._candidate_items),
            )
            if forwarding is not None
        )

    @property
    def forwarding_detector_type(self) -> type[IssueDetector]:
        return DerivedCandidateCollectorMixin.forwarding_detector_type_for_scope(self)

    @classmethod
    def for_forwarding_base_name(
        cls,
        base_name: str,
    ) -> tuple[CandidateCollectorScope, ...]:
        return tuple(
            scope
            for scope in cls
            if scope.forwarding_detector_type.__name__ == base_name
        )


CandidateCollectorBaseShape = declare_record('CandidateCollectorBaseShape', [('scope', 'CandidateCollectorScope'), ('uses_config', 'bool')])


@dataclass(frozen=True)
class ParameterizedBaseSource:
    """One source-level generic base and its parameter expression."""

    base_name: str
    parameter_source: str

    @classmethod
    def from_node(cls, node: ast.AST) -> ParameterizedBaseSource | None:
        if not isinstance(node, ast.Subscript):
            return None
        base_name = ClassSymbolResolutionAuthority.declared_base_name(node.value)
        if base_name is None:
            return None
        return cls(base_name, ast.unparse(node.slice))


@dataclass(frozen=True)
class CandidateCollectorBaseReference:
    """One source base spelling and its resolved nominal collector declaration."""

    source_name: str
    declaration: type[DerivedCandidateCollectorMixin] | None

    @classmethod
    def from_node(
        cls,
        module: ParsedModule,
        node: ast.expr,
        *,
        line: int,
    ) -> CandidateCollectorBaseReference | None:
        source_name = ClassSymbolResolutionAuthority.declared_base_name(node)
        if source_name is None:
            return None
        qualified_name = ModuleNominalBindingAuthority(module).qualified_name_at(
            node,
            line=line,
        )
        declaration = next(
            (
                base
                for base in DerivedCandidateCollectorMixin.registered_collector_base_types()
                if qualified_name == f"{base.__module__}.{base.__qualname__}"
            ),
            None,
        )
        return cls(source_name, declaration)

    @property
    def is_candidate(self) -> bool:
        """Retain familiar unresolved spellings as evidence, not rewrite authority."""

        return (
            self.declaration is not None
            or self.source_name.rsplit(".", 1)[-1]
            in DerivedCandidateCollectorMixin.collector_base_names()
        )

    @classmethod
    def require_for_target(cls, module: ParsedModule, node: ast.AST) -> None:
        owner = next(
            (
                ancestor
                for ancestor in (node, *module.syntax_index.parent_index.ancestors(node))
                if isinstance(ancestor, ast.ClassDef)
            ),
            None,
        )
        if owner is None or len(owner.bases) != 1:
            raise ValueError("rewrite requires one nominal collector base")
        reference = cls.from_node(module, owner.bases[0], line=owner.lineno)
        if reference is None or reference.declaration is None:
            raise ValueError("source does not prove a nominal collector base")


class DerivedCandidateCollectorMixin(
    _DetectorDeclarationContract,
    Generic[CandidateItemT],
):
    candidate_collector: ClassVar[DetectorCollector[CandidateItemT]]
    collector_scope: ClassVar[CandidateCollectorScope | None] = None
    collector_uses_config: ClassVar[bool] = False

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.has_finding_spec_contract() and (
            "candidate_collector" not in vars(cls) or cls.candidate_collector is None
        ):
            raise TypeError(
                f"{cls.__name__} must own its candidate_collector declaration"
            )

    @classmethod
    def collector_base_shape(cls) -> CandidateCollectorBaseShape | None:
        if cls.collector_scope is None:
            return None
        return CandidateCollectorBaseShape(
            scope=cls.collector_scope,
            uses_config=cls.collector_uses_config,
        )

    @classmethod
    def registered_collector_base_types(
        cls,
    ) -> tuple[type[DerivedCandidateCollectorMixin], ...]:
        return sorted_tuple(
            (
                collector_base
                for collector_base in loaded_nominal_descendants(cls)
                if "collector_scope" in vars(collector_base)
                and collector_base.collector_base_shape() is not None
            ),
            key=lambda item: item.__name__,
        )

    @classmethod
    def collector_base_types_by_shape(
        cls,
    ) -> dict[
        CandidateCollectorBaseShape,
        type[DerivedCandidateCollectorMixin],
    ]:
        return UniqueIdentityIndexAuthority.declarations_by_handle(
            cls.registered_collector_base_types(),
            lambda collector_base: cast(
                CandidateCollectorBaseShape,
                collector_base.collector_base_shape(),
            ),
        )

    @classmethod
    def collector_base_names(cls) -> frozenset[str]:
        return frozenset(
            collector_base.__name__
            for collector_base in cls.collector_base_types_by_shape().values()
        )

    @classmethod
    def forwarding_detector_type(
        cls,
    ) -> type[IssueDetector]:
        detector_types = tuple(
            base
            for base in cls.__bases__
            if isinstance(base, type) and issubclass(base, IssueDetector)
        )
        if len(detector_types) != 1:
            raise TypeError(
                f"{cls.__name__} has {len(detector_types)} direct detector bases"
            )
        return detector_types[0]

    @classmethod
    def forwarding_detector_type_for_scope(
        cls,
        scope: CandidateCollectorScope,
    ) -> type[IssueDetector]:
        detector_types = frozenset(
            collector_base.forwarding_detector_type()
            for shape, collector_base in cls.collector_base_types_by_shape().items()
            if shape.scope is scope
        )
        if len(detector_types) != 1:
            raise TypeError(
                f"Candidate collector scope {scope.value!r} resolves "
                f"{len(detector_types)} forwarding detector types"
            )
        return next(iter(detector_types))


class ModuleCollectorCandidateDetector(
    DerivedCandidateCollectorMixin[CandidateItemT],
    CandidateFindingDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Candidate detector whose collector is a typed class-level strategy."""

    collector_scope: ClassVar[CandidateCollectorScope | None] = (
        CandidateCollectorScope.MODULE
    )
    candidate_collector: ClassVar[ModuleCandidateCollector[CandidateItemT]]

    def _candidate_items(
        self, module: ParsedModule, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        del config
        return type(self).candidate_collector(module)


class ConfiguredModuleCollectorCandidateDetector(
    DerivedCandidateCollectorMixin[CandidateItemT],
    CandidateFindingDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Candidate detector whose collector depends on detector configuration."""

    collector_scope: ClassVar[CandidateCollectorScope | None] = (
        CandidateCollectorScope.MODULE
    )
    collector_uses_config: ClassVar[bool] = True
    candidate_collector: ClassVar[ConfiguredModuleCandidateCollector[CandidateItemT]]

    def _candidate_items(
        self, module: ParsedModule, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        return type(self).candidate_collector(module, config)


class SourceModuleCollectorCandidateDetector(
    SourceLocalIssueDetectorMixin,
    ModuleCollectorCandidateDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Module candidate detector with an exact shared-source fast path."""

    source_candidate_collector: ClassVar[SourceModuleCandidateCollector[CandidateItemT]]

    def _findings_for_source(
        self,
        module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
        config: DetectorConfig,
    ) -> list[RefactorFinding] | None:
        candidates = type(self).source_candidate_collector(module, syntax_index, config)
        if candidates is None:
            return None
        return [self._finding_for_candidate(candidate) for candidate in candidates]


class CrossModuleCandidateDetector(
    ContextualGlobalCacheContract,
    IssueDetector,
    RenderedFindingMixin[CandidateItemT],
    Generic[CandidateItemT],
):
    """Detector base for repository-wide candidate-to-finding pipelines."""

    @classmethod
    def context_signature(
        cls, modules: ParsedModuleSet, config: DetectorConfig
    ) -> str:
        return _contextual_global_candidate_signature(
            cls,
            cls()._candidate_items(modules, config),
        )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        return self._findings_for_candidates(
            self._candidate_items(modules, config),
            config,
        )

    def _findings_for_candidates(
        self,
        candidates: Sequence[CandidateItemT],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def prepare_analysis(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> PreparedContextualGlobalAnalysis:
        if type(self)._collect_findings not in (
            CrossModuleCandidateDetector._collect_findings,
            CompactModuleProjectionDetectorMixin._collect_findings,
        ):
            return super().prepare_analysis(modules, config)
        candidates = tuple(self._candidate_items(modules, config))
        return PreparedCrossModuleCandidateAnalysis(
            detector=self,
            candidates=candidates,
            config=config,
            context_signature=_contextual_global_candidate_signature(
                type(self),
                candidates,
            ),
        )

    @abstractmethod
    def _candidate_items(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        raise NotImplementedError


@dataclass(frozen=True)
class PreparedCrossModuleCandidateAnalysis(
    PreparedContextualGlobalAnalysis,
    Generic[CandidateItemT],
):
    """Exact candidate snapshot reused after a contextual cache miss."""

    detector: CrossModuleCandidateDetector[CandidateItemT]
    candidates: tuple[CandidateItemT, ...]
    config: DetectorConfig
    context_signature: str

    def findings(self) -> list[RefactorFinding]:
        return self.detector._findings_for_candidates(
            self.candidates,
            self.config,
        )


class CrossModuleCollectorCandidateDetector(
    DerivedCandidateCollectorMixin[CandidateItemT],
    CrossModuleCandidateDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Cross-module candidate detector backed by a typed class-level strategy."""

    collector_scope: ClassVar[CandidateCollectorScope | None] = (
        CandidateCollectorScope.CROSS_MODULE
    )
    candidate_collector: ClassVar[CrossModuleCandidateCollector[CandidateItemT]]

    def _candidate_items(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        del config
        return type(self).candidate_collector(modules)


class ConfiguredCrossModuleCollectorCandidateDetector(
    DerivedCandidateCollectorMixin[CandidateItemT],
    CrossModuleCandidateDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Cross-module candidate detector whose collector needs configuration."""

    collector_scope: ClassVar[CandidateCollectorScope | None] = (
        CandidateCollectorScope.CROSS_MODULE
    )
    collector_uses_config: ClassVar[bool] = True
    candidate_collector: ClassVar[
        ConfiguredCrossModuleCandidateCollector[CandidateItemT]
    ]

    def _candidate_items(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        return type(self).candidate_collector(modules, config)


CompactCandidateContextT = TypeVar("CompactCandidateContextT")


class CompactProjectionCandidateDetector(
    CompactModuleProjectionDetectorMixin[CompactProjectionItemT],
    CrossModuleCandidateDetector[CandidateItemT],
    Generic[CompactProjectionItemT, CandidateItemT],
):
    """Candidate detector derived exclusively from one compact fact family."""

    def _candidate_items(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> Sequence[CandidateItemT]:
        return self._candidates_from_compact_projections(
            type(self).compact_module_projections(modules),
            config,
        )

    def _findings_from_compact_projections(
        self,
        projections: Sequence[CompactProjectionItemT],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_for_candidates(
            self._candidates_from_compact_projections(projections, config),
            config,
        )

    @abstractmethod
    def _candidates_from_compact_projections(
        self,
        projections: Sequence[CompactProjectionItemT],
        config: DetectorConfig,
    ) -> Sequence[CandidateItemT]:
        raise NotImplementedError


class CompactMultiProjectionCandidateDetector(
    CompactMultiModuleProjectionDetectorMixin,
    CrossModuleCandidateDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Candidate detector joining multiple compact fact families once."""

    def _candidate_items(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> Sequence[CandidateItemT]:
        projections_by_family = type(self).compact_module_projection_groups(modules)
        return self._candidates_from_compact_projection_groups_context(
            projections_by_family,
            type(self).compact_projection_group_context(projections_by_family),
            config,
        )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_for_candidates(
            self._candidates_from_compact_projection_groups_context(
                projections_by_family,
                context,
                config,
            ),
            config,
        )

    @abstractmethod
    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> Sequence[CandidateItemT]:
        raise NotImplementedError


class CompactContextCandidateDetector(
    CompactProjectionCandidateDetector[CompactProjectionItemT, CandidateItemT],
    Generic[CompactProjectionItemT, CompactCandidateContextT, CandidateItemT],
):
    """Candidate detector with one typed context across direct and cached paths."""

    def _candidates_from_compact_projections(
        self,
        projections: Sequence[CompactProjectionItemT],
        config: DetectorConfig,
    ) -> Sequence[CandidateItemT]:
        return self._candidates_from_compact_context(
            type(self)._compact_context_from_projections(projections, config),
            config,
        )

    def _findings_from_compact_context(
        self,
        projections: Sequence[CompactProjectionItemT],
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del projections
        return self._findings_for_candidates(
            self._candidates_from_compact_context(
                type(self)._compact_context_from_shared(context),
                config,
            ),
            config,
        )

    @classmethod
    @abstractmethod
    def _compact_context_from_projections(
        cls,
        projections: Sequence[CompactProjectionItemT],
        config: DetectorConfig,
    ) -> CompactCandidateContextT:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def _compact_context_from_shared(
        cls,
        context: object | None,
    ) -> CompactCandidateContextT:
        raise NotImplementedError

    @abstractmethod
    def _candidates_from_compact_context(
        self,
        context: CompactCandidateContextT,
        config: DetectorConfig,
    ) -> Sequence[CandidateItemT]:
        raise NotImplementedError


class CompactClassProjectionContextCandidateDetector(
    CompactContextCandidateDetector[
        CompactModuleClassProjection,
        CompactCandidateContextT,
        CandidateItemT,
    ],
    Generic[CompactCandidateContextT, CandidateItemT],
):
    """Candidate detector built over `CompactModuleClassProjectionFamily`."""

    module_projection_family = CompactModuleClassProjectionFamily
    compact_shared_context_builder = staticmethod(
        CompactClassRepositoryContext.from_projections
    )


class CompactClassRepositoryCandidateDetector(
    CompactClassProjectionContextCandidateDetector[
        CompactClassRepositoryContext,
        CandidateItemT,
    ],
):
    """Candidate detector sharing the canonical compact class repository."""

    @classmethod
    def _compact_context_from_projections(
        cls,
        projections: Sequence[CompactModuleClassProjection],
        config: DetectorConfig,
    ) -> CompactClassRepositoryContext:
        return CompactClassRepositoryContext.from_projections(projections, config)

    @classmethod
    def _compact_context_from_shared(
        cls,
        context: object | None,
    ) -> CompactClassRepositoryContext:
        return CompactClassRepositoryContext.require(context)


class SortedCandidateItemsMixin(
    DerivedCandidateCollectorMixin[CandidateItemT],
    Generic[CandidateItemT],
):
    """Optional class-level sorting for flattened candidate collectors."""

    candidate_sort_key: ClassVar[CandidateSortKeyFunction[CandidateItemT] | None] = None

    @classmethod
    def _sorted_candidate_items(
        cls,
        items: tuple[CandidateItemT, ...],
    ) -> tuple[CandidateItemT, ...]:
        if cls.candidate_sort_key is None:
            return items
        return sorted_tuple(items, key=cls.candidate_sort_key)


class FlattenedModuleCollectorCandidateDetector(
    SortedCandidateItemsMixin[CandidateItemT],
    CrossModuleCandidateDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Cross-module detector backed by one-module candidate collection."""

    collector_scope: ClassVar[CandidateCollectorScope | None] = (
        CandidateCollectorScope.FLATTENED_MODULE
    )
    candidate_collector: ClassVar[ModuleCandidateCollector[CandidateItemT]]

    def _candidate_items(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        del config
        return type(self)._sorted_candidate_items(
            tuple(
                item
                for module in modules
                for item in type(self).candidate_collector(module)
            )
        )


class ConfiguredFlattenedModuleCollectorCandidateDetector(
    SortedCandidateItemsMixin[CandidateItemT],
    CrossModuleCandidateDetector[CandidateItemT],
    Generic[CandidateItemT],
):
    """Cross-module detector backed by configured one-module collection."""

    collector_scope: ClassVar[CandidateCollectorScope | None] = (
        CandidateCollectorScope.FLATTENED_MODULE
    )
    collector_uses_config: ClassVar[bool] = True
    candidate_collector: ClassVar[ConfiguredModuleCandidateCollector[CandidateItemT]]

    def _candidate_items(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> Sequence[CandidateItemT]:
        return type(self)._sorted_candidate_items(
            tuple(
                item
                for module in modules
                for item in type(self).candidate_collector(module, config)
            )
        )


@dataclass(frozen=True)
class DetectorDeclarationOptions(Generic[CandidateItemT]):
    detector_name_field_name: ClassVar[str] = "detector_name"
    detector_base_field_name: ClassVar[str] = "detector_base"

    detector_name: str | None = None
    detector_base: type[IssueDetector] = ModuleCollectorCandidateDetector
    candidate_collector: DetectorCollector[CandidateItemT] | None = None
    source_candidate_collector: (
        SourceModuleCandidateCollector[CandidateItemT] | None
    ) = None

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset(item.name for item in fields(cls) if item.init)

    @classmethod
    def explicit_class_field_names(cls) -> frozenset[str]:
        return frozenset({cls.detector_name_field_name, cls.detector_base_field_name})

    @classmethod
    def from_kwargs(
        cls, options: DetectorDeclarationOptionKwargs[CandidateItemT]
    ) -> DetectorDeclarationOptions[CandidateItemT]:
        unknown_names = set(options) - cls.field_names()
        if unknown_names:
            raise TypeError(
                f"Unknown detector declaration option(s): {', '.join(sorted(unknown_names))}"
            )
        return cls(**options)


_DEFAULT_DETECTOR_DECLARATION_OPTIONS = DetectorDeclarationOptions()


class DetectorDeclarationOptionKwargs(TypedDict, Generic[CandidateItemT], total=False):
    detector_name: str | None
    detector_base: type[IssueDetector]
    candidate_collector: DetectorCollector[CandidateItemT]
    source_candidate_collector: SourceModuleCandidateCollector[CandidateItemT]


@dataclass(frozen=True)
class DetectorDeclaration(Generic[CandidateItemT]):
    detector_id_field_name: ClassVar[str] = "detector_id"
    finding_spec_field_name: ClassVar[str] = "finding_spec"
    finding_renderer_field_name: ClassVar[str] = "finding_renderer"

    candidate_type: type[CandidateItemT]
    finding_spec: FindingSpec
    finding_renderer: CandidateFindingRendererABC[CandidateItemT]
    module_name: str
    declared_at: SourceLineReference
    options: DetectorDeclarationOptions[CandidateItemT] = (
        _DEFAULT_DETECTOR_DECLARATION_OPTIONS
    )

    @property
    def class_name(self) -> str:
        return self.options.detector_name or self.class_name_from_candidate_name(
            self.candidate_type.__name__
        )

    @property
    def source(self) -> SourceLocation:
        return SourceLocation(self.declared_at.file_path, self.declared_at.line, self.class_name)

    @classmethod
    def required_class_shell_field_names(cls) -> tuple[str, ...]:
        return (cls.finding_spec_field_name, cls.finding_renderer_field_name)

    @classmethod
    def optional_class_shell_field_names(cls) -> frozenset[str]:
        return (
            DetectorDeclarationOptions.field_names()
            - DetectorDeclarationOptions.explicit_class_field_names()
        )

    @classmethod
    def derived_class_shell_field_names(cls) -> frozenset[str]:
        return frozenset({cls.detector_id_field_name})

    @classmethod
    def class_shell_field_names(cls) -> frozenset[str]:
        return (
            frozenset(cls.required_class_shell_field_names())
            | cls.optional_class_shell_field_names()
            | cls.derived_class_shell_field_names()
        )

    @staticmethod
    def class_name_from_candidate_name(candidate_type_name: str) -> str:
        return f"{candidate_type_name.removesuffix('Candidate')}Detector"

    def runtime_namespace(
        self,
    ) -> dict[str, DetectorNamespaceValue[CandidateItemT]]:
        return {
            "__module__": self.module_name,
            "__firstlineno__": self.declared_at.line,
            "detector_declaration": self,
            **{
                name: ClassAliasProperty(f"{source_path}.{name}")
                for source_path, names in (
                    ("detector_declaration", self.required_class_shell_field_names()),
                    (
                        "detector_declaration.options",
                        self.optional_class_shell_field_names(),
                    ),
                )
                for name in names
            },
        }

    def install(
        self,
        caller_globals: DetectorModuleNamespace[CandidateItemT],
    ) -> type[IssueDetector]:
        detector_type = cast(
            type[IssueDetector],
            type(
                self.class_name,
                (self.options.detector_base,),
                self.runtime_namespace(),
            ),
        )
        caller_globals.install_detector(self.class_name, detector_type)
        return detector_type


DetectorNamespaceValue: TypeAlias = (
    str
    | int
    | DetectorDeclaration[CandidateItemT]
    | type[IssueDetector]
    | ClassAliasProperty[object]
)


@dataclass(frozen=True)
class DetectorModuleNamespace(Generic[CandidateItemT]):
    values: MutableMapping[str, DetectorNamespaceValue[CandidateItemT]]

    @property
    def module_name(self) -> str:
        module_name = self.values["__name__"]
        if not isinstance(module_name, str):
            raise TypeError("detector module namespace requires string __name__")
        return module_name

    def install_detector(
        self, class_name: str, detector_type: type[IssueDetector]
    ) -> None:
        self.values[class_name] = detector_type


def _declare_module_detector_in(
    caller_globals: DetectorModuleNamespace[CandidateItemT],
    declaration: DetectorDeclaration[CandidateItemT],
) -> type[IssueDetector]:
    return declaration.install(caller_globals)


def declare_module_detector(
    candidate_type: type[CandidateItemT],
    finding_spec: FindingSpec,
    finding_renderer: CandidateFindingRendererABC[CandidateItemT],
    **detector_options: Unpack[DetectorDeclarationOptionKwargs[CandidateItemT]],
) -> type[IssueDetector]:
    frame = inspect.currentframe()
    caller = None if frame is None else frame.f_back
    if caller is None:
        raise RuntimeError("declare_module_detector() requires a caller frame")
    module_namespace = DetectorModuleNamespace(caller.f_globals)
    return _declare_module_detector_in(
        module_namespace,
        DetectorDeclaration(
            candidate_type,
            finding_spec,
            finding_renderer,
            module_namespace.module_name,
            SourceLineReference.of_frame(caller),
            DetectorDeclarationOptions[CandidateItemT].from_kwargs(detector_options),
        ),
    )


def declare_candidate_rule_detector(
    candidate_type: type[CandidateItemT],
    finding_spec: FindingSpec,
    *,
    summary: CandidateSummaryRenderer[CandidateItemT],
    evidence: CandidateEvidenceRenderer[CandidateItemT] = single_candidate_evidence,
    compression_certificate: OptionalCandidateCompressionRenderer[
        CandidateItemT
    ] = None,
    metrics: OptionalCandidateMetricsRenderer[CandidateItemT] = None,
    projection_evidence: OptionalCandidateValueRenderer[
        CandidateItemT,
        SourceLocation,
    ] = None,
    authority_evidence: OptionalCandidateValueRenderer[
        CandidateItemT,
        SourceLocation,
    ] = None,
    **detector_options: Unpack[DetectorDeclarationOptionKwargs[CandidateItemT]],
) -> type[IssueDetector]:
    frame = inspect.currentframe()
    helper_frame = None if frame is None else frame.f_back
    if helper_frame is None:
        raise RuntimeError("declare_candidate_rule_detector() requires a caller frame")
    renderer = CandidateFindingRenderer(
        summary=summary,
        evidence=evidence,
        compression_certificate=compression_certificate,
        metrics=metrics,
        projection_evidence=projection_evidence,
        authority_evidence=authority_evidence,
    )
    try:
        module_namespace = DetectorModuleNamespace(helper_frame.f_globals)
        return _declare_module_detector_in(
            module_namespace,
            DetectorDeclaration(
                candidate_type,
                finding_spec,
                renderer,
                module_namespace.module_name,
                SourceLineReference.of_frame(helper_frame),
                DetectorDeclarationOptions[CandidateItemT].from_kwargs(
                    detector_options
                ),
            ),
        )
    finally:
        del frame, helper_frame


class EvidenceOnlyPerModuleDetector(PerModuleIssueDetector):
    """Per-module detector that first collects evidence and then builds one finding."""

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        evidence = self._module_evidence(module, config)
        if len(evidence) < self._minimum_evidence(config):
            return []
        return [self._build_finding(module, evidence, config)]

    def _minimum_evidence(self, config: DetectorConfig) -> int:
        return 1

    @abstractmethod
    def _module_evidence(
        self, module: ParsedModule, config: DetectorConfig
    ) -> tuple[SourceLocation, ...]:
        raise NotImplementedError

    @abstractmethod
    def _build_finding(
        self,
        module: ParsedModule,
        evidence: tuple[SourceLocation, ...],
        config: DetectorConfig,
    ) -> RefactorFinding:
        raise NotImplementedError


class StaticModulePatternDetector(EvidenceOnlyPerModuleDetector):
    """Evidence-only detector that emits one finding from a fixed spec."""

    finding_spec: FindingSpec

    def _build_finding(
        self,
        module: ParsedModule,
        evidence: tuple[SourceLocation, ...],
        config: DetectorConfig,
    ) -> RefactorFinding:
        return self.build_finding(
            self._summary(module, evidence), self._evidence_slice(evidence)
        )

    def _evidence_slice(
        self, evidence: tuple[SourceLocation, ...]
    ) -> tuple[SourceLocation, ...]:
        return evidence[:6]

    @abstractmethod
    def _summary(
        self, module: ParsedModule, evidence: tuple[SourceLocation, ...]
    ) -> str:
        raise NotImplementedError


ShapeT = TypeVar("ShapeT")
GroupKeyT = TypeVar("GroupKeyT", bound=Hashable)


class GroupedShapeIssueDetector(
    ContextualGlobalCacheContract,
    IssueDetector,
    Generic[ShapeT, GroupKeyT],
):
    @classmethod
    def context_signature(
        cls, modules: ParsedModuleSet, config: DetectorConfig
    ) -> str:
        detector = cls()
        return cls._context_signature_for_shapes(
            detector,
            detector._collect_shapes(modules, config),
        )

    @classmethod
    def _context_signature_for_shapes(
        cls,
        detector: GroupedShapeIssueDetector[ShapeT, GroupKeyT],
        shapes: Sequence[ShapeT],
    ) -> str:
        return _contextual_global_rows_digest(
            cls,
            (
                (group_key, shape)
                for group_key, shape in sorted(
                    (
                        _stable_context_signature_text(detector._group_key(shape)),
                        _stable_context_signature_text(shape),
                    )
                    for shape in shapes
                )
            ),
        )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        return self._findings_for_shapes(
            self._collect_shapes(modules, config),
            config,
        )

    def _findings_for_shapes(
        self,
        shapes: Sequence[ShapeT],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        groups: dict[GroupKeyT, list[ShapeT]] = defaultdict(list)
        for shape in shapes:
            groups[self._group_key(shape)].append(shape)

        findings: list[RefactorFinding] = []
        for shapes in groups.values():
            finding = self._finding_from_group(tuple(shapes), config)
            if finding is not None:
                findings.append(finding)
        return findings

    def prepare_analysis(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> PreparedContextualGlobalAnalysis:
        if (
            type(self).context_signature.__func__
            is not GroupedShapeIssueDetector.context_signature.__func__
        ):
            return super().prepare_analysis(modules, config)
        shapes = tuple(self._collect_shapes(modules, config))
        return PreparedGroupedShapeAnalysis(
            detector=self,
            shapes=shapes,
            config=config,
            context_signature=type(self)._context_signature_for_shapes(
                self,
                shapes,
            ),
        )

    @abstractmethod
    def _collect_shapes(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[ShapeT]:
        raise NotImplementedError

    @abstractmethod
    def _group_key(self, shape: ShapeT) -> GroupKeyT:
        raise NotImplementedError

    @abstractmethod
    def _finding_from_group(
        self, shapes: tuple[ShapeT, ...], config: DetectorConfig
    ) -> RefactorFinding | None:
        raise NotImplementedError


@dataclass(frozen=True)
class PreparedGroupedShapeAnalysis(
    PreparedContextualGlobalAnalysis,
    Generic[ShapeT, GroupKeyT],
):
    """Exact shape snapshot shared by grouped signature and finding projection."""

    detector: GroupedShapeIssueDetector[ShapeT, GroupKeyT]
    shapes: tuple[ShapeT, ...]
    config: DetectorConfig
    context_signature: str

    def findings(self) -> list[RefactorFinding]:
        return self.detector._findings_for_shapes(self.shapes, self.config)


class CompactGroupedShapeIssueDetector(
    CompactModuleProjectionDetectorMixin[ShapeT],
    GroupedShapeIssueDetector[ShapeT, GroupKeyT],
):
    """Grouped detector whose complete input is one compact fact family."""

    def _findings_from_compact_projections(
        self,
        projections: tuple[ShapeT, ...],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return self._findings_for_shapes(projections, config)


class FiberCollectedShapeIssueDetector(
    GroupedShapeIssueDetector[ShapeT, GroupKeyT]
):
    observation_kind: ObservationKind
    execution_level: StructuralExecutionLevel = StructuralExecutionLevel.FUNCTION_BODY

    def _collect_shapes(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[ShapeT]:
        shapes = tuple(
            (
                shape
                for module in modules
                for shape in self._module_shapes(module)
                if self._include_shape(shape, config)
            )
        )
        groups = SUPPORT_PROJECTION_AUTHORITY.fiber_grouped_shapes(
            shapes, self.observation_kind, self.execution_level
        )
        return [shape for group in groups for shape in group]

    @abstractmethod
    def _module_shapes(self, module: ParsedModule) -> tuple[ShapeT, ...]:
        raise NotImplementedError

    @abstractmethod
    def _include_shape(self, shape: ShapeT, config: DetectorConfig) -> bool:
        raise NotImplementedError


class CompactFiberCollectedShapeIssueDetector(
    CompactModuleProjectionDetectorMixin[ShapeT],
    FiberCollectedShapeIssueDetector[ShapeT, GroupKeyT],
):
    """Fiber-grouped detector backed entirely by compact module projections."""

    def _findings_from_compact_projections(
        self,
        projections: tuple[ShapeT, ...],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        included_shapes = tuple(
            shape for shape in projections if self._include_shape(shape, config)
        )
        grouped_shapes = SUPPORT_PROJECTION_AUTHORITY.fiber_grouped_shapes(
            cast(tuple[object, ...], included_shapes),
            self.observation_kind,
            self.execution_level,
        )
        return self._findings_for_shapes(
            [cast(ShapeT, shape) for group in grouped_shapes for shape in group],
            config,
        )


CollectedItemT = TypeVar("CollectedItemT")


def _enum_member_names_by_class(module: ParsedModule) -> dict[str, tuple[str, ...]]:
    enum_members: dict[str, tuple[str, ...]] = {}
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if not PYTHON_ENUM_BASE_AUTHORITY.matches_any(
            CLASS_NODE_AUTHORITY.declared_base_names(node)
        ):
            continue
        bindings: list[tuple[str, bool]] = []
        for statement in node.body:
            target: ast.AST | None = None
            value: ast.AST | None = None
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                value = statement.value
            elif isinstance(statement, ast.AnnAssign):
                target = statement.target
                value = statement.value
            if not isinstance(target, ast.Name):
                continue
            bindings.append((target.id, value is not None))
        members = PYTHON_ENUM_BASE_AUTHORITY.declared_member_names(bindings)
        if len(members) >= 2:
            enum_members[node.name] = members
    return enum_members


def _dict_expr_from_table_value(value: ast.AST | None) -> ast.Dict | None:
    if isinstance(value, ast.Dict):
        return value
    if (
        isinstance(value, ast.Call)
        and ExpressionReference.decoded(value.func).terminal_name
        in {"MappingProxyType", "dict"}
        and (len(value.args) == 1)
        and isinstance(value.args[0], ast.Dict)
    ):
        return value.args[0]
    return None


def _enum_projection_table_value_summary(value: ast.AST) -> str | None:
    if isinstance(value, ast.Lambda):
        if isinstance(value.body, ast.Attribute):
            return f"lambda ...: .{value.body.attr}"
        if isinstance(value.body, ast.Subscript):
            return "lambda ...: [...]"
        if isinstance(value.body, ast.Name):
            return f"lambda ...: {value.body.id}"
    if isinstance(value, ast.Attribute):
        return f".{value.attr}"
    if isinstance(value, ast.Name):
        return value.id
    return None


def _enum_projection_tables(
    module: ParsedModule,
) -> tuple[EnumProjectionTableCandidate, ...]:
    enum_members = _enum_member_names_by_class(module)
    tables: list[EnumProjectionTableCandidate] = []
    for statement in statements_without_docstring(module.module.body):
        target_name: str | None = None
        value: ast.AST | None = None
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                target_name = target.id
                value = statement.value
        elif isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            target_name = statement.target.id
            value = statement.value
        if target_name is None:
            continue
        dict_value = _dict_expr_from_table_value(value)
        if dict_value is None or len(dict_value.keys) < 2:
            continue
        key_pairs: list[tuple[str, str]] = []
        value_summaries: list[str] = []
        for key, item_value in zip(dict_value.keys, dict_value.values, strict=False):
            if key is None or item_value is None:
                break
            key_chain = ExpressionReference.decoded(key).attribute_chain
            if key_chain is None or len(key_chain) != 2:
                break
            summary = _enum_projection_table_value_summary(item_value)
            if summary is None:
                break
            key_pairs.append((key_chain[0], key_chain[1]))
            value_summaries.append(summary)
        else:
            enum_names = {enum_name for enum_name, _ in key_pairs}
            if len(enum_names) != 1:
                continue
            enum_name = next(iter(enum_names))
            if enum_name not in enum_members:
                continue
            case_names = tuple(member_name for _, member_name in key_pairs)
            if len(set(case_names)) < 2:
                continue
            tables.append(
                EnumProjectionTableCandidate(
                    file_path=module.file_path,
                    table_name=target_name,
                    line=statement.lineno,
                    enum_name=enum_name,
                    case_names=case_names,
                    value_summaries=tuple(value_summaries),
                )
            )
    return sorted_tuple(
        tables, key=lambda item: (item.file_path, item.line, item.table_name)
    )


def _subscript_axis_expr_for_table(node: ast.AST, table_name: str) -> str | None:
    if not isinstance(node, ast.Subscript):
        return None
    if not isinstance(node.value, ast.Name) or node.value.id != table_name:
        return None
    return ast.unparse(node.slice)


def _residual_enum_branch_cases(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    enum_name: str,
    dispatch_axis_expression: str,
) -> tuple[str, ...]:
    case_names: set[str] = set()
    for node in _walk_nodes(function):
        if not isinstance(node, ast.Compare):
            continue
        left_expr = ast.unparse(node.left)
        comparators = tuple(ast.unparse(comparator) for comparator in node.comparators)
        operands = (left_expr, *comparators)
        if dispatch_axis_expression not in operands:
            continue
        for operand in operands:
            if operand.startswith(f"{enum_name}."):
                case_names.add(operand.split(".", 1)[1])
    return sorted_tuple(case_names)


def _residual_closed_axis_indirection_candidates_for_function(
    module: ParsedModule,
    qualname: str,
    function: NamedFunctionNode,
    table_by_name: dict[str, EnumProjectionTableCandidate],
) -> Iterable[ResidualClosedAxisIndirectionCandidate]:
    axis_expressions_by_table: dict[str, set[str]] = defaultdict(set)
    for node in _walk_nodes(function):
        for table_name in table_by_name:
            dispatch_axis_expression = _subscript_axis_expr_for_table(node, table_name)
            if dispatch_axis_expression is not None:
                axis_expressions_by_table[table_name].add(dispatch_axis_expression)
    for table_name, axis_expressions in axis_expressions_by_table.items():
        table = table_by_name[table_name]
        for dispatch_axis_expression in sorted(axis_expressions):
            residual_cases = _residual_enum_branch_cases(
                function,
                enum_name=table.enum_name,
                dispatch_axis_expression=dispatch_axis_expression,
            )
            shared_cases = tuple(
                case_name
                for case_name in table.case_names
                if case_name in set(residual_cases)
            )
            if not shared_cases:
                continue
            yield ResidualClosedAxisIndirectionCandidate(
                file_path=module.file_path,
                qualname=qualname,
                line=function.lineno,
                table_name=table.table_name,
                table_line=table.line,
                enum_name=table.enum_name,
                dispatch_axis_expression=dispatch_axis_expression,
                table_case_names=table.case_names,
                residual_case_names=shared_cases,
                table_value_summaries=table.value_summaries,
            )


def _residual_closed_axis_indirection_candidates(
    module: ParsedModule,
) -> tuple[ResidualClosedAxisIndirectionCandidate, ...]:
    tables = _enum_projection_tables(module)
    if not tables:
        return ()
    table_by_name = {table.table_name: table for table in tables}
    return CANDIDATE_COLLECTION_AUTHORITY.named_function_candidates(
        module,
        _residual_closed_axis_indirection_candidates_for_function,
        table_by_name,
        sort_key=lambda item: (
            item.file_path,
            item.line,
            item.qualname,
            item.table_name,
        ),
    )


NamedFunctionCandidateT = TypeVar("NamedFunctionCandidateT")
NamedFunctionProjectorP = ParamSpec("NamedFunctionProjectorP")
NamedFunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
CandidateSortKeyPart: TypeAlias = str | int | float | bool | None
CandidateSortKey: TypeAlias = CandidateSortKeyPart | tuple[CandidateSortKeyPart, ...]
NamedFunctionSortKey: TypeAlias = (
    Callable[[NamedFunctionCandidateT], CandidateSortKey] | None
)
NamedFunctionProjector: TypeAlias = Callable[
    Concatenate[ParsedModule, str, NamedFunctionNode, NamedFunctionProjectorP],
    Iterable[NamedFunctionCandidateT],
]


@dataclass(frozen=True)
class ModuleBuilderCallShapes(ParsedModuleFact):
    """Every builder call shape in one module's named functions."""

    shapes: tuple[BuilderCallShape, ...]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        return cls(_derive_builder_call_shapes(parsed_module))

    def calling(self, callee_names: frozenset[str]) -> tuple[BuilderCallShape, ...]:
        """The shapes whose callee is one of ``callee_names``."""

        return tuple(
            shape for shape in self.shapes if shape.callee_name in callee_names
        )


def _module_builder_call_shapes(module: ParsedModule) -> tuple[BuilderCallShape, ...]:
    return module.fact(ModuleBuilderCallShapes).shapes


def _derive_builder_call_shapes(module: ParsedModule) -> tuple[BuilderCallShape, ...]:
    shapes: list[BuilderCallShape] = []
    module_class_names = module.class_names

    for qualname, function in module.syntax_index.named_functions:
        owner_name = qualname.rsplit(".", 1)[0] if "." in qualname else None
        for node in walk_function_body_nodes(function.body):
            if not isinstance(node, ast.Call):
                continue
            shape = _builder_call_shape(
                module,
                node,
                owner_name,
                function.name,
                module_class_names,
            )
            if shape is not None:
                shapes.append(shape)
    return tuple(shapes)


AstNodeCandidateT = TypeVar("AstNodeCandidateT")
AstNodeProjectorP = ParamSpec("AstNodeProjectorP")
AstNodeT = TypeVar("AstNodeT", bound=ast.AST)
CandidateStreamItemT = TypeVar("CandidateStreamItemT")


@dataclass(frozen=True)
class CandidateStream(Generic[CandidateStreamItemT]):
    items: Iterable[CandidateStreamItemT]
    sort_key: Callable[[CandidateStreamItemT], CandidateSortKey] | None = None

    def materialized(self) -> tuple[CandidateStreamItemT, ...]:
        if self.sort_key is None:
            return tuple(self.items)
        return sorted_tuple(self.items, key=self.sort_key)


class CandidateCollectionAuthority:
    def typed_family_items(
        self,
        module: ParsedModule,
        family: type[CollectedFamily],
        item_type: type[CollectedItemT],
    ) -> tuple[CollectedItemT, ...]:
        items = CandidateStream(collect_family_items(module, family)).materialized()
        if family.item_type is item_type:
            return cast(tuple[CollectedItemT, ...], items)
        if not all((isinstance(item, item_type) for item in items)):
            raise TypeError(
                f"Collected items for {family.__name__} did not match {item_type.__name__}"
            )
        return cast(tuple[CollectedItemT, ...], items)

    def named_function_candidates(
        self,
        module: ParsedModule,
        projector: NamedFunctionProjector,
        *projector_args: NamedFunctionProjectorP.args,
        sort_key: NamedFunctionSortKey[NamedFunctionCandidateT] = None,
        **projector_kwargs: NamedFunctionProjectorP.kwargs,
    ) -> tuple[NamedFunctionCandidateT, ...]:
        projected = (
            candidate
            for qualname, function in module.syntax_index.named_functions
            for candidate in projector(
                module, qualname, function, *projector_args, **projector_kwargs
            )
        )
        return CandidateStream(projected, sort_key).materialized()

    def ast_node_candidates(
        self,
        module: ParsedModule,
        node_type: type[AstNodeT],
        projector: Callable[
            Concatenate[ParsedModule, AstNodeT, AstNodeProjectorP],
            Iterable[AstNodeCandidateT],
        ],
        *projector_args: AstNodeProjectorP.args,
        **projector_kwargs: AstNodeProjectorP.kwargs,
    ) -> tuple[AstNodeCandidateT, ...]:
        nodes = module.syntax_index.instances_of(node_type)
        projected = (
            candidate
            for node in nodes
            for candidate in projector(
                module, node, *projector_args, **projector_kwargs
            )
        )
        return tuple(projected)

    def witness_carrier_class_candidates(
        self, module: ParsedModule
    ) -> tuple[WitnessCarrierClassCandidate, ...]:
        candidates: list[WitnessCarrierClassCandidate] = []
        for node in module.module.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if not _is_frozen_dataclass(node):
                continue
            if CLASS_NODE_AUTHORITY.is_abstract(node):
                continue
            field_names = _annassign_field_names(node)
            normalized_role_fields = (
                SUPPORT_PROJECTION_AUTHORITY.normalized_semantic_role_fields(
                    field_names
                )
            )
            normalized_roles = tuple(
                role_name for role_name, _ in normalized_role_fields
            )
            family_tokens = _carrier_family_tokens(node.name)
            if not family_tokens:
                continue
            if len(normalized_roles) < 3:
                continue
            if SemanticFieldRole.required_carrier_coordinates() - set(normalized_roles):
                continue
            if not SemanticFieldRole.carrier_naming_roles() & set(normalized_roles):
                continue
            candidates.append(
                WitnessCarrierClassCandidate(
                    file_path=module.file_path,
                    line=node.lineno,
                    subject_name=node.name,
                    name_family=field_names,
                    base_names=SUPPORT_PROJECTION_AUTHORITY.shared_record_base_names(
                        node
                    ),
                    family_tokens=family_tokens,
                    normalized_roles=normalized_roles,
                    normalized_role_fields=normalized_role_fields,
                )
            )
        return tuple(candidates)


CANDIDATE_COLLECTION_AUTHORITY = CandidateCollectionAuthority()
witness_carrier_class_candidates = (
    CANDIDATE_COLLECTION_AUTHORITY.witness_carrier_class_candidates
)


class SyntaxProjectionAuthority:
    def non_nested_subnodes(
        self,
        statements: Sequence[ast.stmt],
    ) -> tuple[ast.AST, ...]:
        nodes: list[ast.AST] = []

        class Visitor(ast.NodeVisitor):
            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                return

            visit_AsyncFunctionDef = visit_FunctionDef

            def generic_visit(self, node: ast.AST) -> None:
                nodes.append(node)
                super().generic_visit(node)

        visitor = Visitor()
        for statement in statements:
            visitor.visit(statement)
        return tuple(nodes)

    def class_annassign_target_names(self, node: ast.ClassDef) -> tuple[str, ...]:
        field_names: list[str] = []
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(
                statement.target, ast.Name
            ):
                field_names.append(statement.target.id)
        return tuple(field_names)

    def concrete_indexed_descendant_classes(
        self, class_index: ClassFamilyIndex, indexed_class: IndexedClass
    ) -> tuple[IndexedClass, ...]:
        return tuple(
            (
                descendant
                for descendant in CLASS_INDEX_PROJECTION.descendant_classes(
                    class_index, indexed_class.symbol
                )
                if not CLASS_NODE_AUTHORITY.is_abstract(descendant.node)
            )
        )

    def attribute_names_for_roots(
        self, node: ast.AST, *, root_names: set[str]
    ) -> tuple[str, ...]:
        return sorted_tuple(
            {
                subnode.attr
                for subnode in _walk_nodes(node)
                if isinstance(subnode, ast.Attribute)
                and isinstance(subnode.value, ast.Name)
                and (subnode.value.id in root_names)
            }
        )

    def assigned_self_attr_from_param(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> dict[str, str]:
        param_names = {
            item.arg for item in tuple(node.args.posonlyargs) + tuple(node.args.args)
        }
        assigned: dict[str, str] = {}
        for subnode in _walk_nodes(node):
            assignment = as_ast(subnode, ast.Assign)
            if assignment is None:
                continue
            attr_name = _self_attr_name(single_assign_target(assignment))
            if attr_name is None:
                continue
            value_name = name_id(assignment.value)
            if value_name in param_names:
                assigned[attr_name] = value_name
        return assigned

    def enum_member_refs_for_known_key_types(
        self, node: ast.AST, *, key_type_names: frozenset[str]
    ) -> dict[str, tuple[str, ...]]:
        refs: dict[str, set[str]] = defaultdict(set)
        for subnode in _walk_nodes(node):
            parts = ExpressionReference.decoded(subnode).attribute_chain
            if parts is None or len(parts) < 2:
                continue
            key_type_name = parts[-2]
            if key_type_name not in key_type_names:
                continue
            refs[key_type_name].add(f"{key_type_name}.{parts[-1]}")
        return {
            key_type_name: sorted_tuple(case_names)
            for key_type_name, case_names in refs.items()
        }

    def indexed_class_for_simple_name(
        self,
        module: ParsedModule,
        class_index: ClassFamilyIndex,
        class_name: str,
    ) -> IndexedClass | None:
        module_local_symbol = f"{module.module_name}.{class_name}"
        indexed_class = class_index.class_for(module_local_symbol)
        if indexed_class is not None:
            return indexed_class
        symbols = class_index.symbols_by_simple_name.get(class_name, ())
        if len(symbols) != 1:
            return None
        return class_index.class_for(symbols[0])

    def method_names(self, node: ast.ClassDef) -> frozenset[str]:
        return frozenset(
            (
                item.name
                for item in FunctionDefinition.within(node.body)
            )
        )

    def is_dataclass_decorator(self, node: ast.AST) -> bool:
        return CLASS_NODE_AUTHORITY.is_dataclass_decorator(node)


SYNTAX_PROJECTION_AUTHORITY = SyntaxProjectionAuthority()


class DispatchAlgebraAuthority:
    def comparison_dispatch_case(self, test: ast.AST) -> tuple[str, str] | None:
        if not isinstance(test, ast.Compare):
            return None
        if len(test.ops) != 1 or len(test.comparators) != 1:
            return None
        if not isinstance(test.ops[0], (ast.Eq, ast.Is)):
            return None
        return (ast.unparse(test.left), ast.unparse(test.comparators[0]))

    def single_return_case(
        self,
        statements: Sequence[ast.stmt],
    ) -> tuple[ast.AST, int] | None:
        trimmed = statements_without_docstring(list(statements))
        if len(trimmed) != 1 or not isinstance(trimmed[0], ast.Return):
            return None
        value = trimmed[0].value
        if value is None:
            return None
        return (value, trimmed[0].lineno)

    def case_overlap_ratio(
        self,
        left_case_names: tuple[str, ...],
        right_case_names: tuple[str, ...],
    ) -> float:
        if not left_case_names or not right_case_names:
            return 0.0
        shared_case_count = len(set(left_case_names) & set(right_case_names))
        return shared_case_count / float(
            min(len(left_case_names), len(right_case_names))
        )

    def derivable_registry_key_suffix(
        self,
        class_names: Sequence[str],
        explicit_key_values: Sequence[str] | None = None,
    ) -> str | None:
        if not class_names:
            return None
        normalized_names = tuple(class_names)
        suffix_candidates = []
        shared_suffix = _shared_registry_key_suffix(normalized_names)
        if shared_suffix and all(
            (name.removesuffix(shared_suffix) for name in normalized_names)
        ):
            suffix_candidates.append(shared_suffix)
        suffix_candidates.append("")
        if explicit_key_values is None:
            return suffix_candidates[0]
        for suffix in suffix_candidates:
            stripped_suffix = suffix or None
            derived_values = tuple(
                (
                    _normalized_registry_key_from_class_name(
                        class_name, stripped_suffix=stripped_suffix
                    )
                    for class_name in normalized_names
                )
            )
            if tuple(explicit_key_values) == derived_values:
                return stripped_suffix
        return None

    def derived_registry_key_block(
        self,
        class_names: Sequence[str],
        *,
        registry_key_attr_name: str = DEFAULT_REGISTRY_KEY_ATTRIBUTE,
    ) -> str:
        stripped_suffix = self.derivable_registry_key_suffix(class_names)
        source_name = _NAME_LITERAL
        if stripped_suffix:
            source_name = f'name.removesuffix("{stripped_suffix}")'
        return "\n".join(
            (
                f'    __registry_key__ = "{registry_key_attr_name}"',
                "    __skip_if_no_key__ = True",
                "",
                "    @staticmethod",
                "    def _registry_key(name: str, cls):",
                "        del cls",
                f'        tokens = re.findall(r"{_CLASS_NAME_TOKEN_PATTERN}", {source_name})',
                '        return "_".join(token.lower() for token in tokens)',
                "",
                "    __key_extractor__ = _registry_key",
            )
        )

    def declared_registry_key_block(
        self, key_attr_name: str, *, key_type_name: str | None = None
    ) -> str:
        type_suffix = f": ClassVar[{key_type_name} | None]" if key_type_name else ""
        return "\n".join(
            (
                f'    __registry_key__ = "{key_attr_name}"',
                "    __skip_if_no_key__ = True",
                f"    {key_attr_name}{type_suffix} = None",
            )
        )

    def axis_dispatch_metrics(
        self,
        literal_cases: tuple[str, ...],
        dispatch_axis: str,
        dispatch_site_count: int | None = None,
    ) -> DispatchCountMetrics:
        if dispatch_site_count is None:
            dispatch_site_count = len(literal_cases)
        return DispatchCountMetrics(
            dispatch_site_count=dispatch_site_count,
            dispatch_axis=dispatch_axis,
            literal_cases=literal_cases,
        )


DISPATCH_ALGEBRA_AUTHORITY = DispatchAlgebraAuthority()


_LineCaseSpec = declare_record('_LineCaseSpec', [('line', 'int'), ('case_names', 'tuple[str, ...]')], _bases=(ABC,))


@dataclass(frozen=True)
class _ModuleConstantBinding:
    line: int
    constructor_name: str | None

    @property
    def constructor_names(self) -> tuple[str, ...]:
        return () if self.constructor_name is None else (self.constructor_name,)


_SelectionDictCompContext = declare_record('_SelectionDictCompContext', [('returned', 'ast.DictComp'), ('generator', 'ast.comprehension')])


_SelectionHelperShape = declare_record('_SelectionHelperShape', [('function_name', 'str'), ('selected_field_name', 'str'), ('line', 'int')])


_SelectionLookupShape = declare_record('_SelectionLookupShape', [('function_name', 'str'), ('line', 'int')])


_TYPE_NAME_LITERAL = "type"
_SUBJECT_NAME_FIELD = "subject_name"
_NAME_FAMILY_FIELD = "name_family"
_NAME_LITERAL = "name"
_EVAL_PARSE_MODE = "eval"


def _is_upper_snake_identifier(name: str) -> bool:
    return bool(re.fullmatch("[A-Z][A-Z0-9_]*", name))


_AstValueT = TypeVar("_AstValueT", bound=ast.AST)


def _module_level_named_calls(module: ParsedModule) -> dict[str, tuple[int, ast.Call]]:
    return SUPPORT_PROJECTION_AUTHORITY.module_level_named_instances(module, ast.Call)


def _call_uses_iteration_variable(node: ast.AST, iteration_variable_name: str) -> bool:
    return any(
        (
            isinstance(subnode, ast.Name) and subnode.id == iteration_variable_name
            for subnode in _walk_nodes(node)
        )
    )


def _comprehension_builder_names(
    module: ParsedModule,
    family_name: str,
) -> tuple[str, ...]:
    builder_names: set[str] = set()
    for subnode in module.syntax_index.breadth_first_nodes:
        if not isinstance(
            subnode, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            continue
        if len(subnode.generators) != 1:
            continue
        generator = subnode.generators[0]
        if generator.ifs or not isinstance(generator.iter, ast.Name):
            continue
        if generator.iter.id != family_name or not isinstance(
            generator.target, ast.Name
        ):
            continue
        iteration_variable_name = generator.target.id
        candidate_calls: list[ast.Call] = []
        if isinstance(subnode, ast.DictComp):
            candidate_nodes = (subnode.key, subnode.value)
        else:
            candidate_nodes = (subnode.elt,)
        for candidate_node in candidate_nodes:
            if candidate_node is None:
                continue
            for nested in _walk_nodes(candidate_node):
                if isinstance(nested, ast.Call) and _call_uses_iteration_variable(
                    nested, iteration_variable_name
                ):
                    candidate_calls.append(nested)
        for call in candidate_calls:
            call_name = ExpressionReference.decoded(call.func).terminal_name
            if call_name is not None:
                builder_names.add(call_name)
    return sorted_tuple(builder_names)


def _named_family_for_constants(
    named_sequences: ModuleNamedSequenceMap,
    constant_names: tuple[str, ...],
) -> str | None:
    constant_set = set(constant_names)
    for family_name, (_, elements) in sorted(named_sequences.items()):
        element_names = tuple(
            (element.id for element in elements if isinstance(element, ast.Name))
        )
        if len(element_names) != len(elements):
            continue
        if constant_set <= set(element_names):
            return family_name
    return None


def _derived_wrapper_spec_shadow_candidates(
    module: ParsedModule,
) -> tuple[DerivedWrapperSpecShadowCandidate, ...]:
    constant_bindings = SUPPORT_PROJECTION_AUTHORITY.module_constant_bindings(module)
    named_sequences = SUPPORT_PROJECTION_AUTHORITY.module_level_named_sequences(module)
    candidates: list[DerivedWrapperSpecShadowCandidate] = []
    for family_name, (family_line, elements) in sorted(named_sequences.items()):
        if len(elements) < 2 or not all(
            (isinstance(element, ast.Call) for element in elements)
        ):
            continue
        entry_calls = cast(tuple[ast.Call, ...], elements)
        constructor_names = {
            ExpressionReference.decoded(element.func).terminal_name
            for element in entry_calls
        }
        if len(constructor_names) != 1 or None in constructor_names:
            continue
        keyword_maps: list[dict[str, ast.AST]] = []
        for element in entry_calls:
            keyword_map = dict(CallKeywords.of(element.keywords).by_name)
            if not keyword_map:
                keyword_maps = []
                break
            keyword_maps.append(keyword_map)
        if not keyword_maps:
            continue
        common_keyword_names = set(keyword_maps[0])
        for keyword_map in keyword_maps[1:]:
            common_keyword_names &= set(keyword_map)
        if not common_keyword_names:
            continue
        builder_names = _comprehension_builder_names(module, family_name)
        if not builder_names:
            continue
        for link_field_name in sorted(common_keyword_names):
            referenced_constant_names: list[str] = []
            for keyword_map in keyword_maps:
                referenced = keyword_map[link_field_name]
                if not isinstance(
                    referenced, ast.Name
                ) or not _is_upper_snake_identifier(referenced.id):
                    referenced_constant_names = []
                    break
                referenced_constant_names.append(referenced.id)
            if len(set(referenced_constant_names)) < 2:
                continue
            primary_constructor_names = {
                constructor_name
                for constant_name in referenced_constant_names
                if (binding := constant_bindings.get(constant_name)) is not None
                for constructor_name in binding.constructor_names
            }
            if len(primary_constructor_names) != 1:
                continue
            primary_constant_names = tuple(dict.fromkeys(referenced_constant_names))
            primary_family_name = _named_family_for_constants(
                named_sequences, primary_constant_names
            )
            extra_field_names = sorted_tuple(
                (name for name in common_keyword_names if name != link_field_name)
            )
            evidence: list[SourceLocation] = [
                SourceLocation(module.file_path, family_line, family_name)
            ]
            evidence.extend(
                (
                    SourceLocation(module.file_path, constant_bindings[name].line, name)
                    for name in primary_constant_names[:3]
                    if name in constant_bindings
                )
            )
            candidates.append(
                DerivedWrapperSpecShadowCandidate(
                    file_path=module.file_path,
                    line=family_line,
                    derived_family_name=family_name,
                    derived_constructor_name=next(iter(constructor_names)),
                    primary_family_name=primary_family_name,
                    primary_constructor_name=next(iter(primary_constructor_names)),
                    link_field_name=link_field_name,
                    primary_constant_names=primary_constant_names,
                    extra_field_names=extra_field_names,
                    builder_names=builder_names,
                    evidence_locations=tuple(evidence[:6]),
                )
            )
            break
    return sorted_tuple(
        candidates,
        key=lambda item: (item.file_path, item.line, item.derived_family_name),
    )


def _dataclass_field_names(node: ast.ClassDef) -> tuple[str, ...]:
    return SYNTAX_PROJECTION_AUTHORITY.class_annassign_target_names(node)


def _selection_helper_shape(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> _SelectionHelperShape | None:
    return (
        Maybe.of(
            as_ast(
                single_return_value(statements_without_docstring(function.body)),
                ast.DictComp,
            )
        )
        .combine(
            lambda returned: single_item(returned.generators),
            lambda returned, generator: _SelectionDictCompContext(returned, generator),
        )
        .filter(
            lambda context: (
                not context.generator.ifs
                and isinstance(context.generator.target, ast.Name)
            )
        )
        .combine(
            lambda context: _selection_dict_value_field(
                context.returned, cast(ast.Name, context.generator.target).id
            ),
            lambda context, selected_field_name: _SelectionHelperShape(
                function_name=function.name,
                selected_field_name=selected_field_name,
                line=function.lineno,
            ),
        )
        .unwrap_or_none()
    )


def _selection_dict_value_field(returned: ast.DictComp, target_name: str) -> str | None:
    key = returned.key
    value = returned.value
    if not (
        isinstance(key, ast.Attribute)
        and isinstance(key.value, ast.Name)
        and (key.value.id == target_name)
        and (key.attr == "key")
    ):
        return None
    if not (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and (value.value.id == target_name)
    ):
        return None
    return value.attr


def _selection_lookup_shape(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> _SelectionLookupShape | None:
    try_node = _single_try_statement(function)
    if try_node is None:
        return None
    if not _selection_lookup_returns_subscript(try_node):
        return None
    if not _selection_lookup_raises_key_error(try_node):
        return None
    return _SelectionLookupShape(function_name=function.name, line=function.lineno)


def _single_try_statement(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.Try | None:
    return single_ast(statements_without_docstring(function.body), ast.Try)


def _selection_lookup_returns_subscript(try_node: ast.Try) -> bool:
    returned = as_ast(single_return_value(try_node.body), ast.Subscript)
    return bool(
        returned is not None
        and name_id(returned.value) is not None
        and (name_id(returned.slice) is not None)
    )


def _selection_lookup_raises_key_error(try_node: ast.Try) -> bool:
    handler = single_item(try_node.handlers)
    handler_type_name = name_id(handler.type) if handler is not None else None
    raised = single_item(handler.body) if handler is not None else None
    return bool(
        isinstance(handler, ast.ExceptHandler)
        and handler_type_name == "KeyError"
        and isinstance(raised, ast.Raise)
    )


def _module_keyed_selection_helper_candidates(
    module: ParsedModule,
) -> tuple[ModuleKeyedSelectionHelperCandidate, ...]:
    helper_shapes = tuple(
        (
            helper
            for _, function in module.syntax_index.named_functions
            if "." not in _
            and (helper := _selection_helper_shape(function)) is not None
        )
    )
    lookup_shapes = tuple(
        (
            lookup
            for _, function in module.syntax_index.named_functions
            if "." not in _
            and (lookup := _selection_lookup_shape(function)) is not None
        )
    )
    if not helper_shapes or not lookup_shapes:
        return ()
    named_sequences = SUPPORT_PROJECTION_AUTHORITY.module_level_named_sequences(module)
    named_calls = _module_level_named_calls(module)
    candidates: list[ModuleKeyedSelectionHelperCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not _is_dataclass_class(node):
            continue
        field_names = _dataclass_field_names(node)
        if len(field_names) != 2 or field_names[0] != "key":
            continue
        selected_field_name = field_names[1]
        matching_helpers = tuple(
            (
                helper
                for helper in helper_shapes
                if helper.selected_field_name == selected_field_name
            )
        )
        if not matching_helpers:
            continue
        rule_table_names: list[str] = []
        indexed_table_names: list[str] = []
        evidence: list[SourceLocation] = [
            SourceLocation(module.file_path, node.lineno, node.name)
        ]
        for family_name, (line, elements) in sorted(named_sequences.items()):
            if len(elements) < 2:
                continue
            if not all(
                (
                    isinstance(element, ast.Call)
                    and ExpressionReference.decoded(
                        element.func
                    ).terminal_name == node.name
                    for element in elements
                )
            ):
                continue
            keyword_maps = [
                dict(CallKeywords.of(element.keywords).by_name)
                for element in cast(tuple[ast.Call, ...], elements)
            ]
            if not all(
                (
                    "key" in keyword_map and selected_field_name in keyword_map
                    for keyword_map in keyword_maps
                )
            ):
                continue
            rule_table_names.append(family_name)
            evidence.append(SourceLocation(module.file_path, line, family_name))
        if len(rule_table_names) < 2:
            continue
        helper_names = {helper.function_name for helper in matching_helpers}
        for call_name, (line, call) in sorted(named_calls.items()):
            if (
                ExpressionReference.decoded(call.func).terminal_name not in helper_names
                or not call.args
            ):
                continue
            argument = call.args[0]
            if isinstance(argument, ast.Name) and argument.id in rule_table_names:
                indexed_table_names.append(call_name)
                evidence.append(SourceLocation(module.file_path, line, call_name))
        if len(indexed_table_names) < 2:
            continue
        candidates.append(
            ModuleKeyedSelectionHelperCandidate(
                file_path=module.file_path,
                line=node.lineno,
                rule_class_name=node.name,
                selected_field_name=selected_field_name,
                helper_function_name=matching_helpers[0].function_name,
                lookup_function_name=lookup_shapes[0].function_name,
                rule_table_names=tuple(rule_table_names),
                index_table_names=tuple(indexed_table_names),
                evidence_locations=tuple(evidence[:6]),
            )
        )
    return sorted_tuple(
        candidates, key=lambda item: (item.file_path, item.line, item.rule_class_name)
    )


_FileAxisCaseSpec = declare_record('_FileAxisCaseSpec', [('file_path', 'str'), ('key_type_name', 'str')], _bases=(_LineCaseSpec,))


@dataclass(frozen=True)
class _FamilyAxisSpec(_FileAxisCaseSpec):
    family_name: str


@dataclass(frozen=True)
class _KeyedFamilyAxisSpec(_FamilyAxisSpec):
    family_label: str | None
    registry_key_attr_name: str

    def shares_family_label_with(self, other: _KeyedFamilyAxisSpec) -> bool:
        return self.family_label is not None and self.family_label == other.family_label


@dataclass(frozen=True)
class _ManualSelectorAxisSpec(_FamilyAxisSpec):
    selector_method_name: str


@dataclass(frozen=True)
class _KeyedTableAxisSpec(_FileAxisCaseSpec):
    table_name: str
    value_shape_name: str | None

    def value_shape_clause(self) -> str:
        if self.value_shape_name is None:
            return ""
        return f" of `{self.value_shape_name}` records"

    def name_overlap_with(self, family_name: str) -> float:
        table_overlap = SUPPORT_PROJECTION_AUTHORITY.identifier_name_overlap(
            self.table_name, family_name
        )
        if self.value_shape_name is None:
            return table_overlap
        value_overlap = SUPPORT_PROJECTION_AUTHORITY.identifier_name_overlap(
            self.value_shape_name, family_name
        )
        return max(table_overlap, value_overlap)


KeyedFamilyAxisSpecsByKey: TypeAlias = dict[str, list[_KeyedFamilyAxisSpec]]


def _compact_keyed_family_axis_specs_from_index(
    class_index: CompactClassFamilyIndex,
) -> tuple[_KeyedFamilyAxisSpec, ...]:
    specs: list[_KeyedFamilyAxisSpec] = []
    for indexed_class in sorted(
        class_index.classes_by_symbol.values(), key=lambda item: item.symbol
    ):
        key_type_name = indexed_class.keyed_family_key_type_name
        if key_type_name is None:
            continue
        registry_key_attr_name = indexed_class.constant_string_assignment(
            "registry_key_attr"
        )
        if registry_key_attr_name is None:
            continue
        case_names = sorted_tuple(
            {
                assignment
                for descendant_symbol in class_index.descendant_symbols(
                    indexed_class.symbol
                )
                if (descendant := class_index.class_for(descendant_symbol)) is not None
                if (
                    assignment := descendant.assignments_by_name.get(
                        registry_key_attr_name
                    )
                )
                is not None
            }
        )
        if len(case_names) < 2:
            continue
        simple_name = indexed_class.simple_name
        family_name = (
            simple_name
            if len(class_index.symbols_by_simple_name.get(simple_name, ())) <= 1
            else indexed_class.symbol
        )
        specs.append(
            _KeyedFamilyAxisSpec(
                file_path=indexed_class.file_path,
                line=indexed_class.line,
                family_name=family_name,
                key_type_name=key_type_name,
                family_label=indexed_class.constant_string_assignment("family_label"),
                registry_key_attr_name=registry_key_attr_name,
                case_names=case_names,
            )
        )
    return tuple(specs)


def _compact_keyed_table_axis_specs(
    projections: Sequence[CompactModuleClassProjection],
) -> tuple[_KeyedTableAxisSpec, ...]:
    return tuple(
        _KeyedTableAxisSpec(
            file_path=axis.file_path,
            line=axis.line,
            table_name=axis.table_name,
            key_type_name=axis.key_type_name,
            case_names=axis.case_names,
            value_shape_name=axis.value_shape_name,
        )
        for projection in projections
        for axis in projection.keyed_table_axes
    )


def _compact_manual_selector_axis_specs(
    projections: Sequence[CompactModuleClassProjection],
) -> tuple[_ManualSelectorAxisSpec, ...]:
    return tuple(
        _ManualSelectorAxisSpec(
            file_path=axis.file_path,
            line=axis.line,
            family_name=axis.family_name,
            selector_method_name=axis.selector_method_name,
            key_type_name=axis.key_type_name,
            case_names=axis.case_names,
        )
        for projection in projections
        for axis in projection.manual_selector_axes
    )


def _parallel_keyed_family_name_overlap(
    left_family_name: str,
    right_family_name: str,
) -> float:
    left_tokens = CLASS_NAME_ALGEBRA.token_set(left_family_name)
    right_tokens = CLASS_NAME_ALGEBRA.token_set(right_family_name)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / float(
        min(len(left_tokens), len(right_tokens))
    )


def _parallel_keyed_table_and_family_candidates_from_specs(
    family_specs: Sequence[_KeyedFamilyAxisSpec],
    table_specs: Sequence[_KeyedTableAxisSpec],
) -> tuple[ParallelKeyedTableAndFamilyCandidate, ...]:
    family_specs_by_file: KeyedFamilyAxisSpecsByKey = {}
    for family_spec in family_specs:
        family_specs_by_file.setdefault(family_spec.file_path, []).append(family_spec)
    candidates: list[ParallelKeyedTableAndFamilyCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for table_spec in table_specs:
        local_family_specs = family_specs_by_file.get(table_spec.file_path, ())
        for family_spec in local_family_specs:
            if table_spec.key_type_name != family_spec.key_type_name:
                continue
            shared_case_names = sorted_tuple(
                set(table_spec.case_names) & set(family_spec.case_names)
            )
            if len(shared_case_names) < 2:
                continue
            case_overlap_score = DISPATCH_ALGEBRA_AUTHORITY.case_overlap_ratio(
                table_spec.case_names, family_spec.case_names
            )
            if case_overlap_score < 0.8:
                continue
            if table_spec.name_overlap_with(family_spec.family_name) < 0.5:
                continue
            key = (
                table_spec.file_path,
                table_spec.table_name,
                family_spec.family_name,
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                ParallelKeyedTableAndFamilyCandidate(
                    table=table_spec,
                    family_name=family_spec.family_name,
                    family_line=family_spec.line,
                    shared_case_names=shared_case_names,
                )
            )
    return sorted_tuple(
        candidates,
        key=lambda item: (
            item.file_path,
            item.key_type_name,
            item.table_name,
            item.family_name,
        ),
    )


def _parallel_keyed_axis_family_candidates_from_specs(
    specs: Sequence[_KeyedFamilyAxisSpec],
) -> tuple[ParallelKeyedAxisFamilyCandidate, ...]:
    candidates: list[ParallelKeyedAxisFamilyCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for index, left_spec in enumerate(specs):
        for right_spec in specs[index + 1 :]:
            if left_spec.file_path == right_spec.file_path:
                continue
            if left_spec.key_type_name != right_spec.key_type_name:
                continue
            if left_spec.registry_key_attr_name != right_spec.registry_key_attr_name:
                continue
            shared_case_names = sorted_tuple(
                set(left_spec.case_names) & set(right_spec.case_names)
            )
            if len(shared_case_names) < 2:
                continue
            family_label_match = left_spec.shares_family_label_with(right_spec)
            case_overlap_score = DISPATCH_ALGEBRA_AUTHORITY.case_overlap_ratio(
                left_spec.case_names, right_spec.case_names
            )
            name_overlap_ratio = _parallel_keyed_family_name_overlap(
                left_spec.family_name, right_spec.family_name
            )
            if not family_label_match and (
                case_overlap_score < 0.8 or name_overlap_ratio < 0.6
            ):
                continue
            key = sorted_tuple((left_spec.family_name, right_spec.family_name)) + (
                left_spec.key_type_name,
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                ParallelKeyedAxisFamilyCandidate(
                    key_type_name=left_spec.key_type_name,
                    left=KeyedAxisFamilySite(
                        file_path=left_spec.file_path,
                        line=left_spec.line,
                        family_name=left_spec.family_name,
                        family_label=left_spec.family_label,
                    ),
                    right=KeyedAxisFamilySite(
                        file_path=right_spec.file_path,
                        line=right_spec.line,
                        family_name=right_spec.family_name,
                        family_label=right_spec.family_label,
                    ),
                    shared_case_names=shared_case_names,
                    case_overlap_ratio=case_overlap_score,
                    name_overlap_ratio=name_overlap_ratio,
                )
            )
    return sorted_tuple(
        candidates,
        key=lambda item: (
            item.key_type_name,
            item.left.file_path,
            item.left.family_name,
            item.right.file_path,
            item.right.family_name,
        ),
    )


def _cross_module_axis_shadow_family_candidates_from_specs(
    authoritative_specs: Sequence[_KeyedFamilyAxisSpec],
    shadow_specs: Sequence[_ManualSelectorAxisSpec],
) -> tuple[CrossModuleAxisShadowFamilyCandidate, ...]:
    candidates: list[CrossModuleAxisShadowFamilyCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    for authoritative_spec in authoritative_specs:
        for shadow_spec in shadow_specs:
            if authoritative_spec.file_path == shadow_spec.file_path:
                continue
            if authoritative_spec.key_type_name != shadow_spec.key_type_name:
                continue
            shared_case_names = sorted_tuple(
                set(authoritative_spec.case_names) & set(shadow_spec.case_names)
            )
            if len(shared_case_names) < 2:
                continue
            key = (
                authoritative_spec.family_name,
                shadow_spec.family_name,
                authoritative_spec.key_type_name,
            )
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                CrossModuleAxisShadowFamilyCandidate(
                    key_type_name=authoritative_spec.key_type_name,
                    authoritative=AxisFamilySite(
                        file_path=authoritative_spec.file_path,
                        line=authoritative_spec.line,
                        family_name=authoritative_spec.family_name,
                    ),
                    shadow=AxisFamilySite(
                        file_path=shadow_spec.file_path,
                        line=shadow_spec.line,
                        family_name=shadow_spec.family_name,
                    ),
                    selector_method_name=shadow_spec.selector_method_name,
                    shared_case_names=shared_case_names,
                )
            )
    return sorted_tuple(
        candidates,
        key=lambda item: (
            item.key_type_name,
            item.authoritative.file_path,
            item.shadow.file_path,
        ),
    )


ResidualClosedAxisBranchingIdentity = declare_record('ResidualClosedAxisBranchingIdentity', [('file_path', 'str'), ('qualname', 'str'), ('key_type_name', 'str')])


def _residual_closed_axis_branching_candidates_from_compact_specs(
    projections: Sequence[CompactModuleClassProjection],
    keyed_family_specs: tuple[_KeyedFamilyAxisSpec, ...],
) -> tuple[ResidualClosedAxisBranchingCandidate, ...]:
    authoritative_specs_by_key: KeyedFamilyAxisSpecsByKey = defaultdict(list)
    for spec in keyed_family_specs:
        authoritative_specs_by_key[spec.key_type_name].append(spec)
    if not authoritative_specs_by_key:
        return ()
    candidates: list[ResidualClosedAxisBranchingCandidate] = []
    seen: set[ResidualClosedAxisBranchingIdentity] = set()
    for projection in projections:
        for function in projection.closed_axis_branch_functions:
            if "/tests/" in function.file_path:
                continue
            for axis in function.axes:
                specs = authoritative_specs_by_key.get(axis.key_type_name, ())
                if not specs or any(
                    spec.file_path == function.file_path for spec in specs
                ):
                    continue
                authoritative_case_names = {
                    case_name for spec in specs for case_name in spec.case_names
                }
                shared_case_names = sorted_tuple(
                    set(axis.case_names) & authoritative_case_names
                )
                if not shared_case_names:
                    continue
                identity = ResidualClosedAxisBranchingIdentity(
                    file_path=function.file_path,
                    qualname=function.qualname,
                    key_type_name=axis.key_type_name,
                )
                if identity in seen:
                    continue
                seen.add(identity)
                candidates.append(
                    ResidualClosedAxisBranchingCandidate(
                        key_type_name=axis.key_type_name,
                        file_path=function.file_path,
                        line=function.line,
                        qualname=function.qualname,
                        branch_site_count=axis.branch_site_count,
                        case_names=shared_case_names,
                        authoritative_families=sorted_tuple(
                            (
                                (spec.family_name, spec.file_path, spec.line)
                                for spec in specs
                            )
                        ),
                    )
                )
    return sorted_tuple(
        candidates,
        key=lambda item: (item.key_type_name, item.file_path, item.line, item.qualname),
    )


def _is_classmethod(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        (
            ExpressionReference.decoded(decorator).terminal_name == "classmethod"
            for decorator in node.decorator_list
        )
    )


def _registry_maturity_missing_signals(
    *,
    registered_case_count: int,
    lookup_method_names: tuple[str, ...],
    consumer_count: int,
    min_case_count: int,
    min_consumer_count: int,
) -> tuple[str, ...]:
    missing: list[str] = []
    if registered_case_count < min_case_count:
        missing.append("registered_case_axis")
    if not lookup_method_names:
        missing.append("lookup_lifecycle")
    if consumer_count < min_consumer_count:
        missing.append("consumer_fanout")
    return tuple(missing)


_REGISTRY_PROJECTION_POLICY_HINT_TERMS = frozenset(
    {
        "allow",
        "allowed",
        "deploy",
        "enabled",
        "experimental",
        "persisted",
        "public",
        "smoke",
        "stable",
        "supported",
    }
)


class RegistryProjectionMaterialization(StrEnum):
    MODULE_ALL_TUPLE = "module_all_tuple"
    MAPPING_LITERAL = "mapping_literal"
    PYTEST_PARAM_TUPLE = "pytest_param_tuple"
    CHOICES_TUPLE = "choices_tuple"
    SORTED_TUPLE = "sorted_tuple"


@dataclass(frozen=True)
class RegistryProjectionSurfaceEvidence:
    surface_name: str
    shared_key_names: tuple[str, ...]
    shared_type_names: tuple[str, ...]
    has_key_to_type_pairs: bool
    has_type_to_key_pairs: bool

    def is_test_surface(self, file_path: str) -> bool:
        path = Path(file_path)
        path_parts = tuple(part.lower() for part in path.parts)
        stem = path.stem.lower()
        return (
            "tests" in path_parts or stem.startswith("test_") or stem.endswith("_test")
        )

    @property
    def normalized_surface_name(self) -> str:
        return self.surface_name.lower()

    def normalized_module_stem(self, file_path: str) -> str:
        return Path(file_path).stem.lower()


class RegistryProjectionRole(StrEnum):
    def __new__(
        cls,
        value: str,
        terms: tuple[str, ...] = (),
        roster_materialization: RegistryProjectionMaterialization = (
            RegistryProjectionMaterialization.SORTED_TUPLE
        ),
        test_surface: bool = False,
    ) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member._terms = terms
        member._test_surface = test_surface
        member._roster_materialization = roster_materialization
        return member

    SERIALIZER_MAP = (
        "serializer_map",
        ("serial", "deserial", "codec", "encode", "decode"),
    )
    CONFIG_CHOICES = (
        "config_choices",
        ("config", "setting", "schema", "validation"),
        RegistryProjectionMaterialization.CHOICES_TUPLE,
    )
    CLI_CHOICES = (
        "cli_choices",
        ("cli", "arg", "command"),
        RegistryProjectionMaterialization.CHOICES_TUPLE,
    )
    DOCS_CATALOG = (
        "docs_catalog",
        ("docs", "doc", "catalog", "index"),
    )
    UI_OPTIONS = (
        "ui_options",
        ("ui", "view", "menu", "dropdown"),
        RegistryProjectionMaterialization.CHOICES_TUPLE,
    )
    TEST_PARAMS = (
        "test_params",
        (),
        RegistryProjectionMaterialization.PYTEST_PARAM_TUPLE,
        True,
    )
    OPTION_ROSTER = ("option_roster",)
    LOOKUP_PROJECTION = ("lookup_projection",)
    REGISTRY_PROJECTION = ("registry_projection",)

    def claims_surface_name(
        self,
        evidence: RegistryProjectionSurfaceEvidence,
    ) -> bool:
        return bool(
            self._terms
            and any(term in evidence.normalized_surface_name for term in self._terms)
        )

    def claims_module(
        self,
        evidence: RegistryProjectionSurfaceEvidence,
        *,
        file_path: str,
    ) -> bool:
        return (self._test_surface and evidence.is_test_surface(file_path)) or bool(
            self._terms
            and any(
                term in evidence.normalized_module_stem(file_path)
                for term in self._terms
            )
        )

    @property
    def roster_materialization(self) -> RegistryProjectionMaterialization:
        return self._roster_materialization

    @classmethod
    def for_surface(
        cls,
        evidence: RegistryProjectionSurfaceEvidence,
        *,
        file_path: str,
        default: Self,
    ) -> Self | None:
        name_claimed_roles = tuple(
            role for role in cls if role.claims_surface_name(evidence)
        )
        if name_claimed_roles:
            return single_item(name_claimed_roles)
        module_claimed_roles = tuple(
            role for role in cls if role.claims_module(evidence, file_path=file_path)
        )
        if module_claimed_roles:
            return single_item(module_claimed_roles)
        return default


class RegistryProjectionSurfaceKind(AttributedStrEnum):
    _claims_surface: Callable[[RegistryProjectionSurfaceEvidence], bool]
    _proof_names: Callable[[InjectiveTypeRegistryProof], tuple[str, ...]]
    _shared_names: Callable[[RegistryProjectionSurfaceEvidence], tuple[str, ...]]
    _default_role: RegistryProjectionRole
    _fixed_materialization: RegistryProjectionMaterialization | None

    EXPORT_ROSTER = (
        "export_roster",
        lambda evidence: (
            evidence.surface_name == "__all__" and bool(evidence.shared_type_names)
        ),
        lambda proof: proof.registered_type_names,
        lambda evidence: evidence.shared_type_names,
        RegistryProjectionRole.REGISTRY_PROJECTION,
        RegistryProjectionMaterialization.MODULE_ALL_TUPLE,
    )
    KEY_ROSTER = (
        "key_roster",
        lambda evidence: (
            bool(evidence.shared_key_names)
            and not evidence.shared_type_names
            and not evidence.has_key_to_type_pairs
            and not evidence.has_type_to_key_pairs
        ),
        lambda proof: proof.key_names,
        lambda evidence: evidence.shared_key_names,
        RegistryProjectionRole.OPTION_ROSTER,
        None,
    )
    TYPE_ROSTER = (
        "type_roster",
        lambda evidence: (
            evidence.surface_name != "__all__"
            and bool(evidence.shared_type_names)
            and not evidence.has_key_to_type_pairs
            and not evidence.has_type_to_key_pairs
        ),
        lambda proof: proof.registered_type_names,
        lambda evidence: evidence.shared_type_names,
        RegistryProjectionRole.OPTION_ROSTER,
        None,
    )
    KEY_TO_TYPE_INDEX = (
        "key_to_type_index",
        lambda evidence: evidence.has_key_to_type_pairs,
        lambda proof: proof.key_names,
        lambda evidence: evidence.shared_key_names,
        RegistryProjectionRole.LOOKUP_PROJECTION,
        RegistryProjectionMaterialization.MAPPING_LITERAL,
    )
    TYPE_TO_KEY_INDEX = (
        "type_to_key_index",
        lambda evidence: evidence.has_type_to_key_pairs,
        lambda proof: proof.registered_type_names,
        lambda evidence: evidence.shared_type_names,
        RegistryProjectionRole.LOOKUP_PROJECTION,
        RegistryProjectionMaterialization.MAPPING_LITERAL,
    )

    def claims(self, evidence: RegistryProjectionSurfaceEvidence) -> bool:
        return self._claims_surface(evidence)

    @classmethod
    def for_evidence(
        cls,
        evidence: RegistryProjectionSurfaceEvidence,
    ) -> Self | None:
        return single_item(
            tuple(surface_kind for surface_kind in cls if surface_kind.claims(evidence))
        )

    @property
    def default_role(self) -> RegistryProjectionRole:
        return self._default_role

    def materialization_for(
        self,
        role: RegistryProjectionRole,
    ) -> RegistryProjectionMaterialization:
        return self._fixed_materialization or role.roster_materialization

    def coverage_coordinates(
        self,
        proof: InjectiveTypeRegistryProof,
        evidence: RegistryProjectionSurfaceEvidence,
    ) -> tuple[int, int]:
        return (
            max(len(self._proof_names(proof)), 1),
            len(self._shared_names(evidence)),
        )


class _RegistryProjectionSurfaceAnalyzer:
    def subset_policy_hint(self, surface_name: str) -> str | None:
        lowered_name = surface_name.lower()
        return next(
            (
                term
                for term in sorted(_REGISTRY_PROJECTION_POLICY_HINT_TERMS)
                if term in lowered_name
            ),
            None,
        )

    def candidate(
        self,
        *,
        file_path: str,
        fact: KeyedRegistryAxisFact,
        evidence: RegistryProjectionSurfaceEvidence,
        line: int,
        surface_kind: RegistryProjectionSurfaceKind,
        projected_names: tuple[str, ...],
    ) -> RegistryProjectionSurfaceCandidate | None:
        projection_role = RegistryProjectionRole.for_surface(
            evidence,
            file_path=file_path,
            default=surface_kind.default_role,
        )
        if projection_role is None:
            return None
        return RegistryProjectionSurfaceCandidate(
            file_path=file_path,
            line=line,
            registry_class_name=fact.class_name,
            key_type_name=fact.key_type_name,
            surface_evidence=evidence,
            surface_kind=surface_kind,
            projection_role=projection_role,
            projected_names=projected_names,
            subset_policy_hint=self.subset_policy_hint(evidence.surface_name),
            injectivity_proof=fact.require_proof(),
        )

    def policy_authority_candidates_from_surfaces(
        self,
        surface_candidates: Sequence[RegistryProjectionSurfaceCandidate],
    ) -> tuple[RegistryProjectionPolicyAuthorityCandidate, ...]:
        grouped: dict[
            tuple[str, str, str], list[RegistryProjectionSurfaceCandidate]
        ] = defaultdict(list)
        for candidate in surface_candidates:
            group_key = candidate.subset_policy_group_key()
            if group_key is None:
                continue
            grouped[group_key].append(candidate)
        candidates: list[RegistryProjectionPolicyAuthorityCandidate] = []
        for (
            registry_class_name,
            key_type_name,
            policy_hint,
        ), surfaces in sorted(grouped.items()):
            if len(surfaces) < 2:
                continue
            ordered = sorted_tuple(
                surfaces,
                key=lambda item: (
                    item.file_path,
                    item.line,
                    item.surface_evidence.surface_name,
                ),
            )
            candidates.append(
                RegistryProjectionPolicyAuthorityCandidate(
                    file_path=ordered[0].file_path,
                    line=ordered[0].line,
                    registry_class_name=registry_class_name,
                    key_type_name=key_type_name,
                    policy_hint=policy_hint,
                    surface_names=tuple(
                        surface.surface_evidence.surface_name for surface in ordered
                    ),
                    surface_roles=sorted_tuple(
                        {surface.projection_role for surface in ordered}
                    ),
                    projection_target_names=tuple(
                        (surface.projection_target_name for surface in ordered)
                    ),
                    materialization_rules=tuple(
                        (surface.materialization_rule for surface in ordered)
                    ),
                    decompression_keys=tuple(
                        (surface.decompression_key for surface in ordered)
                    ),
                    file_paths=tuple((surface.file_path for surface in ordered)),
                    line_numbers=tuple((surface.line for surface in ordered)),
                    missing_key_names=sorted_tuple(
                        {
                            key_name
                            for surface in ordered
                            for key_name in surface.missing_key_names
                        }
                    ),
                    missing_type_names=sorted_tuple(
                        {
                            type_name
                            for surface in ordered
                            for type_name in surface.missing_type_names
                        }
                    ),
                )
            )
        return tuple(candidates)


_REGISTRY_PROJECTION_SURFACE_ANALYZER = _RegistryProjectionSurfaceAnalyzer()


def _manual_record_registration_shape(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ManualRecordRegistrationShape | None:
    body = statements_without_docstring(list(method.body))
    return (
        Maybe.of(body)
        .filter(lambda _body: _is_classmethod(method))
        .combine(
            _manual_record_registration_key_expr,
            lambda _body, key_expr: _ManualRecordRegistrationKeyContext(
                body=_body,
                key_expr=key_expr,
            ),
        )
        .combine(
            lambda context: _manual_record_registration_constructor(
                context.body[1:],
                context.key_expr,
            ),
            lambda context, constructor: (
                ManualRecordRegistrationShape(
                    key_expr=context.key_expr,
                    key_field_name=constructor_context.key_field_names[0],
                    constructor_field_names=constructor_context.constructor_field_names,
                )
                if (
                    constructor_context := _ManualRecordRegistrationConstructorContext(
                        constructor_field_names=constructor[0],
                        key_field_names=constructor[1],
                    )
                )
                and len(constructor_context.key_field_names) == 1
                else None
            ),
        )
        .unwrap_or_none()
    )


def _manual_record_registration_key_expr(body: list[ast.stmt]) -> str | None:
    first_statement = body[0] if len(body) >= 2 else None
    if not isinstance(first_statement, ast.If):
        return None
    membership = ClsRegistryMembership.from_node(first_statement.test)
    if membership is None or membership.operator_type is not ast.In:
        return None
    return membership.key_expr


def _manual_record_registration_constructor(
    body: list[ast.stmt], key_expr: str
) -> ManualRecordConstructorFieldPartition | None:
    assignment = next(
        (
            statement
            for statement in body
            if RegistryLookupShape.key_expr_from_subscript(
                single_assign_target(statement)
            )
            == key_expr
        ),
        None,
    )
    assignment_call = as_ast(assignment.value if assignment else None, ast.Call)
    if assignment_call is None:
        return None
    if ExpressionReference.decoded(assignment_call.func).terminal_name != "cls":
        return None
    return (
        tuple(
            CallKeywords.of(assignment_call.keywords).names
        ),
        tuple(
            (
                keyword.name
                for keyword in CallKeywords.of(assignment_call.keywords).named
                if ast.unparse(keyword.value) == key_expr
            )
        ),
    )


def _manual_keyed_record_table_group_candidates(
    module: ParsedModule, config: DetectorConfig
) -> tuple[ManualKeyedRecordTableGroupCandidate, ...]:
    classes: list[ManualKeyedRecordTableClassCandidate] = []
    for node in (
        class_node
        for class_node in module.module.body
        if isinstance(class_node, ast.ClassDef)
    ):
        if not _is_dataclass_class(node):
            continue
        if not SUPPORT_PROJECTION_AUTHORITY.is_empty_dict_expr(
            CLASS_NODE_AUTHORITY.direct_assignments(node).get("_registry")
        ):
            continue
        register_method = CLASS_NODE_AUTHORITY.method_named(node, "register")
        if register_method is None:
            continue
        registration_shape = _manual_record_registration_shape(register_method)
        if registration_shape is None:
            continue
        lookup_methods = [
            (method, shape)
            for method in CLASS_NODE_AUTHORITY.methods(node)
            if _is_classmethod(method)
            and method.name.startswith("for_")
            and (shape := RegistryLookupShape.from_method(method)) is not None
        ]
        if len(lookup_methods) != 1:
            continue
        lookup_method, lookup_shape = lookup_methods[0]
        classes.append(
            ManualKeyedRecordTableClassCandidate(
                file_path=module.file_path,
                line=node.lineno,
                class_name=node.name,
                register_method_name="register",
                lookup_method_name=lookup_method.name,
                lookup_style=lookup_shape.style,
                key_field_name=registration_shape.key_field_name,
                key_expr=registration_shape.key_expr,
                constructor_field_names=registration_shape.constructor_field_names,
            )
        )
    if len(classes) < config.min_registration_sites:
        return ()
    grouped: dict[tuple[str, str], list[ManualKeyedRecordTableClassCandidate]] = (
        defaultdict(list)
    )
    for candidate in classes:
        grouped[candidate.register_method_name, candidate.lookup_style].append(
            candidate
        )
    return tuple(
        (
            ManualKeyedRecordTableGroupCandidate(
                file_path=module.file_path,
                classes=sorted_tuple(
                    items, key=lambda item: (item.line, item.class_name)
                ),
            )
            for _, items in sorted(grouped.items())
            if len(items) >= config.min_registration_sites
        )
    )


def _keyed_record_infrastructure_candidates(
    module: ParsedModule,
    config: DetectorConfig,
) -> tuple[KeyedRecordInfrastructureCandidate, ...]:
    return (
        *_module_keyed_selection_helper_candidates(module),
        *_manual_keyed_record_table_group_candidates(module, config),
    )


def _returns_tuple_of_self_attributes(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    returned = DISPATCH_ALGEBRA_AUTHORITY.single_return_case(method.body)
    if returned is None:
        return False
    return_value, _ = returned
    return isinstance(return_value, ast.Tuple) and all(
        (
            isinstance(item, ast.Attribute)
            and isinstance(item.value, ast.Name)
            and (item.value.id == "self")
            for item in return_value.elts
        )
    )


def _returns_constructor_call(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    accepted_names: tuple[str, ...],
) -> bool:
    returned = DISPATCH_ALGEBRA_AUTHORITY.single_return_case(method.body)
    if returned is None:
        return False
    return_value, _ = returned
    if not isinstance(return_value, ast.Call):
        return False
    call_name = ExpressionReference.decoded(return_value.func).terminal_name
    return call_name in accepted_names


def _validation_guard_count(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> int:
    count = 0
    for node in _walk_nodes(method):
        if isinstance(node, ast.Attribute) and node.attr in {"ndim", "shape"}:
            count += 1
        if isinstance(node, ast.Compare) and any(
            (
                isinstance(operator, (ast.Lt, ast.LtE, ast.NotEq))
                for operator in node.ops
            )
        ):
            count += 1
    return count


def _same_type_constructor_method_names(
    node: ast.ClassDef,
    *,
    include_classmethods: bool,
    include_instance_methods: bool,
) -> tuple[str, ...]:
    accepted_instance_names = (node.name,)
    accepted_class_names = ("cls", node.name)
    names: list[str] = []
    for method in CLASS_NODE_AUTHORITY.methods(node):
        if _is_classmethod(method):
            if include_classmethods and _returns_constructor_call(
                method, accepted_names=accepted_class_names
            ):
                names.append(method.name)
            continue
        if include_instance_methods and _returns_constructor_call(
            method, accepted_names=accepted_instance_names
        ):
            names.append(method.name)
    return sorted_tuple(set(names))


def _shared_record_mechanics_method_names(
    candidates: Sequence[ManualStructuralRecordMechanicsClassCandidate],
) -> tuple[str, ...]:
    shared_projection_method_names = set.intersection(
        *(set(candidate.projection_method_names) for candidate in candidates)
    )
    shared_roundtrip_method_names = set.intersection(
        *(set(candidate.roundtrip_method_names) for candidate in candidates)
    )
    return sorted_tuple(
        {"validate"} | shared_projection_method_names | shared_roundtrip_method_names
    )


def _manual_structural_record_mechanics_group_candidates(
    module: ParsedModule,
    config: DetectorConfig,
) -> tuple[ManualStructuralRecordMechanicsGroupCandidate, ...]:
    threshold = config.min_structural_record_classes
    classes: list[ManualStructuralRecordMechanicsClassCandidate] = []
    for node in (
        class_node
        for class_node in module.module.body
        if isinstance(class_node, ast.ClassDef)
    ):
        if not _is_dataclass_class(node) or CLASS_NODE_AUTHORITY.is_abstract(node):
            continue
        base_names = SUPPORT_PROJECTION_AUTHORITY.shared_record_base_names(node)
        if not base_names:
            continue
        validate_method = CLASS_NODE_AUTHORITY.method_named(node, "validate")
        if validate_method is None or _validation_guard_count(validate_method) < 3:
            continue
        projection_method_names = sorted_tuple(
            (
                method.name
                for method in CLASS_NODE_AUTHORITY.methods(node)
                if _returns_tuple_of_self_attributes(method)
            )
        )
        if not projection_method_names:
            continue
        roundtrip_method_names = _same_type_constructor_method_names(
            node, include_classmethods=True, include_instance_methods=False
        )
        if not roundtrip_method_names:
            continue
        transform_method_names = tuple(
            (
                method_name
                for method_name in _same_type_constructor_method_names(
                    node, include_classmethods=False, include_instance_methods=True
                )
                if method_name != "validate"
            )
        )
        if not transform_method_names:
            continue
        classes.append(
            ManualStructuralRecordMechanicsClassCandidate(
                file_path=module.file_path,
                line=node.lineno,
                class_name=node.name,
                base_names=base_names,
                validation_method_name=validate_method.name,
                projection_method_names=projection_method_names,
                roundtrip_method_names=roundtrip_method_names,
                transform_method_names=transform_method_names,
            )
        )
    if len(classes) < threshold:
        return ()
    grouped: dict[
        tuple[str, ...], list[ManualStructuralRecordMechanicsClassCandidate]
    ] = defaultdict(list)
    for candidate in classes:
        grouped[candidate.base_names].append(candidate)
    return tuple(
        (
            ManualStructuralRecordMechanicsGroupCandidate(
                file_path=module.file_path,
                base_names=base_names,
                classes=sorted_tuple(
                    items, key=lambda item: (item.line, item.class_name)
                ),
            )
            for base_names, items in sorted(grouped.items())
            if len(items) >= threshold
            if set.intersection(*(set(item.projection_method_names) for item in items))
            if set.intersection(*(set(item.roundtrip_method_names) for item in items))
        )
    )


def _top_level_attribute_aliases(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for statement in statements_without_docstring(list(function.body)):
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or (not isinstance(statement.targets[0], ast.Name))
        ):
            continue
        value_expression = SUPPORT_PROJECTION_AUTHORITY.simple_name_or_attr_expression(
            statement.value
        )
        if value_expression is None or "." not in value_expression:
            continue
        aliases[statement.targets[0].id] = value_expression
    return aliases


def _attribute_family_subject_expression(
    node: ast.AST,
    *,
    alias_sources: dict[str, str],
) -> str | None:
    if isinstance(node, ast.Name):
        aliased = alias_sources.get(node.id)
        if aliased is None or "." not in aliased:
            return None
        return aliased
    subject_expression = SUPPORT_PROJECTION_AUTHORITY.simple_name_or_attr_expression(
        node
    )
    if subject_expression is None or "." not in subject_expression:
        return None
    return subject_expression


def _flatten_union_member_type_names(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _flatten_union_member_type_names(
            node.left
        ) + _flatten_union_member_type_names(node.right)
    type_name = ExpressionReference.decoded(node).terminal_name
    if type_name in {None, "None", "NoneType"}:
        return ()
    return (type_name,)


def _module_union_type_aliases(
    module: ParsedModule,
) -> dict[str, tuple[str, ...]]:
    aliases: dict[str, tuple[str, ...]] = {}
    for statement in module.module.body:
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or (not isinstance(statement.targets[0], ast.Name))
        ):
            continue
        member_names = sorted_tuple(
            set(_flatten_union_member_type_names(statement.value))
        )
        if len(member_names) < 2:
            continue
        aliases[statement.targets[0].id] = member_names
    return aliases


def _resolved_isinstance_type_names(
    node: ast.AST,
    *,
    module: ParsedModule,
    class_index: ClassFamilyIndex,
) -> ResolvedTypeNamePartition:
    if isinstance(node, ast.Tuple):
        items = node.elts
    else:
        items = (node,)
    concrete_names: list[str] = []
    abstract_names: list[str] = []
    for item in items:
        type_name = ExpressionReference.decoded(item).terminal_name
        if type_name in {None, "None", "NoneType"}:
            continue
        indexed_class = SYNTAX_PROJECTION_AUTHORITY.indexed_class_for_simple_name(
            module, class_index, type_name
        )
        if indexed_class is None:
            continue
        display_name = CLASS_INDEX_PROJECTION.display_name(indexed_class, class_index)
        if CLASS_NODE_AUTHORITY.is_abstract(indexed_class.node):
            abstract_names.append(display_name)
        else:
            concrete_names.append(display_name)
    return (sorted_tuple(set(concrete_names)), sorted_tuple(set(abstract_names)))


def _indexed_ancestor_symbols(
    class_index: ClassFamilyIndex,
    symbol: str,
) -> tuple[str, ...]:
    ancestors: list[str] = []
    seen: set[str] = set()
    queue = list(
        class_index.class_for(symbol).resolved_base_symbols
        if class_index.class_for(symbol) is not None
        else ()
    )
    while queue:
        current = queue.pop(0)
        if current in seen:
            continue
        seen.add(current)
        ancestors.append(current)
        indexed_class = class_index.class_for(current)
        if indexed_class is None:
            continue
        queue.extend(indexed_class.resolved_base_symbols)
    return tuple(ancestors)


def _common_abstract_base_names(
    module: ParsedModule,
    class_index: ClassFamilyIndex,
    class_names: tuple[str, ...],
) -> tuple[str, ...]:
    indexed_classes = tuple(
        (
            indexed_class
            for class_name in class_names
            if (
                indexed_class := SYNTAX_PROJECTION_AUTHORITY.indexed_class_for_simple_name(
                    module, class_index, class_name
                )
            )
            is not None
        )
    )
    if len(indexed_classes) < 2:
        return ()
    common_symbols = set(
        _indexed_ancestor_symbols(class_index, indexed_classes[0].symbol)
    )
    for indexed_class in indexed_classes[1:]:
        common_symbols &= set(
            _indexed_ancestor_symbols(class_index, indexed_class.symbol)
        )
    abstract_bases = sorted_tuple(
        (
            indexed_class
            for symbol in common_symbols
            if (indexed_class := class_index.class_for(symbol)) is not None
            and CLASS_NODE_AUTHORITY.is_abstract(indexed_class.node)
        ),
        key=lambda item: item.symbol,
    )
    return CLASS_INDEX_PROJECTION.display_names(abstract_bases, class_index)


def _concrete_type_case_function_candidates_for_function(
    module: ParsedModule,
    qualname: str,
    function: NamedFunctionNode,
    union_aliases: dict[str, tuple[str, ...]],
    class_index: ClassFamilyIndex,
) -> Iterable[ConcreteTypeCaseFunctionCandidate]:
    alias_sources = _top_level_attribute_aliases(function)
    grouped_checks: dict[str, list[ResolvedTypeNamePartition]] = defaultdict(list)
    for subnode in module.syntax_index.function_walks[function]:
        isinstance_arguments = BuiltinCallName.isinstance_arguments(subnode)
        if isinstance_arguments is None:
            continue
        subject, type_argument = isinstance_arguments
        subject_expression = _attribute_family_subject_expression(
            subject, alias_sources=alias_sources
        )
        if subject_expression is None:
            continue
        concrete_names, abstract_names = _resolved_isinstance_type_names(
            type_argument, module=module, class_index=class_index
        )
        if not concrete_names:
            continue
        grouped_checks[subject_expression].append((concrete_names, abstract_names))
    for subject_expression, checks in sorted(grouped_checks.items()):
        concrete_class_names = sorted_tuple(
            {name for concrete_names, _ in checks for name in concrete_names}
        )
        if len(concrete_class_names) < 2:
            continue
        subject_role = subject_expression.rsplit(".", 1)[-1]
        union_alias_names = sorted_tuple(
            alias_name
            for alias_name, member_names in union_aliases.items()
            if set(concrete_class_names) <= set(member_names)
        )
        yield ConcreteTypeCaseFunctionCandidate(
            file_path=module.file_path,
            line=function.lineno,
            function_name=qualname,
            subject_expression=subject_expression,
            subject_role=subject_role,
            concrete_class_names=concrete_class_names,
            abstract_class_names=sorted_tuple(
                {name for _, abstract_names in checks for name in abstract_names}
            ),
            union_alias_names=union_alias_names,
            case_site_count=len(checks),
        )


def _concrete_type_case_function_candidates(
    module: ParsedModule,
    *,
    class_index: ClassFamilyIndex,
) -> tuple[ConcreteTypeCaseFunctionCandidate, ...]:
    union_aliases = _module_union_type_aliases(module)
    return CANDIDATE_COLLECTION_AUTHORITY.named_function_candidates(
        module,
        _concrete_type_case_function_candidates_for_function,
        union_aliases,
        class_index,
        sort_key=lambda item: (item.file_path, item.subject_role, item.line),
    )


def _repeated_concrete_type_case_analysis_candidates(
    modules: ParsedModuleSet,
    config: DetectorConfig,
) -> tuple[RepeatedConcreteTypeCaseAnalysisCandidate, ...]:
    class_index = modules.fact(ClassFamilyIndex)
    min_function_count = config.min_type_case_functions
    min_class_count = config.min_reflective_selector_values
    candidates: list[RepeatedConcreteTypeCaseAnalysisCandidate] = []
    for module in modules:
        grouped: dict[str, list[ConcreteTypeCaseFunctionCandidate]] = defaultdict(list)
        for function_candidate in _concrete_type_case_function_candidates(
            module, class_index=class_index
        ):
            grouped[function_candidate.subject_role].append(function_candidate)
        for subject_role, functions in sorted(grouped.items()):
            if len(functions) < min_function_count:
                continue
            concrete_class_names = sorted_tuple(
                {
                    class_name
                    for function in functions
                    for class_name in function.concrete_class_names
                }
            )
            if len(concrete_class_names) < min_class_count:
                continue
            abstract_base_names = _common_abstract_base_names(
                module, class_index, concrete_class_names
            )
            union_alias_names = sorted_tuple(
                {
                    alias_name
                    for function in functions
                    for alias_name in function.union_alias_names
                }
            )
            shared_suffix = CLASS_NAME_ALGEBRA.longest_common_suffix(
                concrete_class_names
            )
            shared_prefix = CLASS_NAME_ALGEBRA.longest_common_prefix(
                concrete_class_names
            )
            if (
                not abstract_base_names
                and (not union_alias_names)
                and (max(len(shared_suffix), len(shared_prefix)) < 6)
            ):
                continue
            candidates.append(
                RepeatedConcreteTypeCaseAnalysisCandidate(
                    file_path=module.file_path,
                    functions=sorted_tuple(
                        functions, key=lambda item: (item.line, item.function_name)
                    ),
                    abstract_base_names=abstract_base_names,
                )
            )
    return tuple(candidates)


def _self_cast_type_name(node: ast.AST) -> str | None:
    if not (
        isinstance(node, ast.Call)
        and ExpressionReference.decoded(node.func).terminal_name == "cast"
        and (len(node.args) == 2)
        and (not node.keywords)
        and isinstance(node.args[1], ast.Name)
        and (node.args[1].id == "self")
    ):
        return None
    type_name = ast.unparse(node.args[0])
    if not type_name:
        return None
    return type_name


def _self_cast_alias_names(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> SelfCastAliasPartition:
    aliases: set[str] = set()
    cast_type_names: set[str] = set()
    for statement in _walk_nodes(method):
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or (not isinstance(statement.targets[0], ast.Name))
        ):
            continue
        cast_type_name = _self_cast_type_name(statement.value)
        if cast_type_name is None:
            continue
        aliases.add(statement.targets[0].id)
        cast_type_names.add(cast_type_name)
    return (sorted_tuple(aliases), sorted_tuple(cast_type_names))


def _implicit_self_contract_mixin_candidates(
    modules: ParsedModuleSet,
    config: DetectorConfig,
) -> tuple[ImplicitSelfContractMixinCandidate, ...]:
    class_index = modules.fact(ClassFamilyIndex)
    min_consumer_count = config.min_family_consumers
    candidates: list[ImplicitSelfContractMixinCandidate] = []
    for indexed_class in sorted(
        class_index.classes_by_symbol.values(), key=lambda item: item.symbol
    ):
        if not indexed_class.simple_name.endswith("Mixin"):
            continue
        if CLASS_NODE_AUTHORITY.is_abstract(indexed_class.node):
            continue
        consumer_classes = tuple(
            (
                descendant
                for descendant in CLASS_INDEX_PROJECTION.descendant_classes(
                    class_index, indexed_class.symbol
                )
                if not CLASS_NODE_AUTHORITY.is_abstract(descendant.node)
            )
        )
        if len(consumer_classes) < min_consumer_count:
            continue
        method_names: list[str] = []
        method_lines: list[int] = []
        cast_type_names: set[str] = set()
        accessed_attr_names: set[str] = set()
        for method in CLASS_NODE_AUTHORITY.methods(indexed_class.node):
            if _is_abstract_method(method):
                continue
            alias_names, method_cast_type_names = _self_cast_alias_names(method)
            if not alias_names:
                continue
            method_names.append(method.name)
            method_lines.append(method.lineno)
            cast_type_names.update(method_cast_type_names)
            accessed_attr_names.update(
                SYNTAX_PROJECTION_AUTHORITY.attribute_names_for_roots(
                    method, root_names=set(alias_names)
                )
            )
        if not method_names:
            continue
        candidates.append(
            ImplicitSelfContractMixinCandidate(
                file_path=indexed_class.file_path,
                line=indexed_class.line,
                mixin_name=CLASS_INDEX_PROJECTION.display_name(
                    indexed_class, class_index
                ),
                method_names=tuple(method_names),
                method_lines=tuple(method_lines),
                cast_type_names=sorted_tuple(cast_type_names),
                consumer_class_names=CLASS_INDEX_PROJECTION.display_names(
                    consumer_classes, class_index
                ),
                consumer_lines=tuple(
                    (consumer_class.line for consumer_class in consumer_classes)
                ),
                accessed_attribute_names=sorted_tuple(accessed_attr_names),
            )
        )
    return tuple(candidates)


def _self_attr_name(target: ast.AST) -> str | None:
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        if target.value.id == "self":
            return target.attr
    return None


def _assigned_self_attrs(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str, ...]:
    assigned: list[str] = []
    for subnode in _walk_nodes(node):
        if isinstance(subnode, ast.Assign):
            for target in subnode.targets:
                attr_name = _self_attr_name(target)
                if attr_name is not None:
                    assigned.append(attr_name)
        elif isinstance(subnode, ast.AnnAssign):
            attr_name = _self_attr_name(subnode.target)
            if attr_name is not None:
                assigned.append(attr_name)
    return tuple(dict.fromkeys(assigned))


def _string_dispatch_cases_from_body(
    body: list[ast.stmt],
    dispatch_axis_expression: str,
) -> tuple[str, ...]:
    cases: list[str] = []
    if not body:
        return ()
    current = body[0]
    while isinstance(current, ast.If):
        dispatch_case = DISPATCH_ALGEBRA_AUTHORITY.comparison_dispatch_case(
            current.test
        )
        if dispatch_case is None:
            return ()
        current_axis, case_name = dispatch_case
        if current_axis != dispatch_axis_expression:
            return ()
        if _constant_string(ast.parse(case_name, mode=_EVAL_PARSE_MODE).body) is None:
            return ()
        cases.append(case_name)
        if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If):
            current = current.orelse[0]
            continue
        break
    return tuple(cases)


_TAG_PARAM_NAMES = frozenset({"kind", "mode", _TYPE_NAME_LITERAL, "tag", "backend"})


def _manual_fiber_tag_candidates(
    module: ParsedModule,
) -> tuple[ManualFiberTagCandidate, ...]:
    candidates: list[ManualFiberTagCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods = {
            item.name: item
            for item in FunctionDefinition.within(node.body)
        }
        init_method = methods.get("__init__")
        if init_method is None:
            continue
        assigned_from_param = SYNTAX_PROJECTION_AUTHORITY.assigned_self_attr_from_param(
            init_method
        )
        tag_names = tuple(
            (
                attr_name
                for attr_name, param_name in assigned_from_param.items()
                if param_name in _TAG_PARAM_NAMES
            )
        )
        if not tag_names:
            continue
        assigned_field_names = _assigned_self_attrs(init_method)
        for method_name, method in methods.items():
            if method_name == "__init__":
                continue
            if not method.body:
                continue
            for tag_name in tag_names:
                case_names = _string_dispatch_cases_from_body(
                    method.body, f"self.{tag_name}"
                )
                if len(case_names) < 2:
                    continue
                if len(assigned_field_names) <= len(case_names) + 1:
                    continue
                candidates.append(
                    ManualFiberTagCandidate(
                        file_path=module.file_path,
                        line=method.lineno,
                        subject_name=node.name,
                        name_family=case_names,
                        init_line=init_method.lineno,
                        method_name=method_name,
                        tag_name=tag_name,
                        assigned_field_names=assigned_field_names,
                    )
                )
    return tuple(candidates)


def _shared_abstract_nominal_authority(
    classes: tuple[ast.ClassDef, ...],
    *,
    class_lookup: dict[str, ast.ClassDef],
) -> bool:
    def abstract_lineage_names(node: ast.ClassDef) -> set[str]:
        lineage: set[str] = set()
        seen: set[str] = set()
        stack = [node.name]
        while stack:
            current_name = stack.pop()
            if current_name in seen or current_name in _IGNORED_ANCESTOR_NAMES:
                continue
            seen.add(current_name)
            current_node = class_lookup.get(current_name)
            if current_node is None:
                continue
            if CLASS_NODE_AUTHORITY.is_abstract(current_node):
                lineage.add(current_name)
            stack.extend(
                (
                    base_name
                    for base_name in CLASS_NODE_AUTHORITY.declared_base_names(
                        current_node
                    )
                    if base_name not in seen
                )
            )
        return lineage

    lineage_sets = [abstract_lineage_names(node) for node in classes]
    if not lineage_sets or any((not lineage for lineage in lineage_sets)):
        return False
    return bool(set.intersection(*lineage_sets))


def _structural_confusability_candidates_for_function(
    module: ParsedModule,
    qualname: str,
    function: NamedFunctionNode,
    class_nodes: Sequence[ast.ClassDef],
    class_lookup: dict[str, ast.ClassDef],
) -> Iterable[StructuralConfusabilityCandidate]:
    annotated_parameter_names = SUPPORT_PROJECTION_AUTHORITY.annotated_parameter_names(
        function
    )
    for parameter_name in SUPPORT_PROJECTION_AUTHORITY.parameter_names(function):
        if parameter_name in annotated_parameter_names:
            continue
        observed_method_names = sorted_tuple(
            {
                subnode.func.attr
                for subnode in _walk_nodes(function)
                if isinstance(subnode, ast.Call)
                and isinstance(subnode.func, ast.Attribute)
                and isinstance(subnode.func.value, ast.Name)
                and (subnode.func.value.id == parameter_name)
            }
        )
        if len(observed_method_names) < 2:
            continue
        confusable_classes = tuple(
            node
            for node in class_nodes
            if set(observed_method_names)
            <= SYNTAX_PROJECTION_AUTHORITY.method_names(node)
        )
        if len(confusable_classes) < 2:
            continue
        if _shared_abstract_nominal_authority(
            confusable_classes, class_lookup=class_lookup
        ):
            continue
        yield StructuralConfusabilityCandidate(
            file_path=module.file_path,
            line=function.lineno,
            subject_name=qualname,
            name_family=tuple((node.name for node in confusable_classes)),
            parameter_name=parameter_name,
            observed_method_names=observed_method_names,
        )


def _structural_confusability_candidates(
    module: ParsedModule,
) -> tuple[StructuralConfusabilityCandidate, ...]:
    class_nodes = [
        node for node in module.module.body if isinstance(node, ast.ClassDef)
    ]
    class_lookup = {node.name: node for node in class_nodes}
    return CANDIDATE_COLLECTION_AUTHORITY.named_function_candidates(
        module,
        _structural_confusability_candidates_for_function,
        class_nodes,
        class_lookup,
    )


def _is_frozen_dataclass(node: ast.ClassDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(
            decorator, ast.Call
        ) and SYNTAX_PROJECTION_AUTHORITY.is_dataclass_decorator(decorator.func):
            for keyword in decorator.keywords:
                if keyword.arg == "frozen":
                    return isinstance(keyword.value, ast.Constant) and bool(
                        keyword.value.value
                    )
            return False
        if SYNTAX_PROJECTION_AUTHORITY.is_dataclass_decorator(decorator):
            return False
    return False


def _annassign_field_names(node: ast.ClassDef) -> tuple[str, ...]:
    return SYNTAX_PROJECTION_AUTHORITY.class_annassign_target_names(node)


_GENERIC_FAMILY_CLASS_TOKENS = frozenset(
    {
        "candidate",
        "data",
        "entry",
        "group",
        "item",
        "profile",
        "record",
        "result",
        "shape",
        "spec",
    }
)


def _carrier_family_tokens(class_name: str) -> tuple[str, ...]:
    tokens = tuple(
        (
            token.lower()
            for token in re.findall(
                "[A-Z]+(?=[A-Z][a-z0-9]|$)|[A-Z]?[a-z0-9]+", class_name
            )
            if token.lower() not in _GENERIC_FAMILY_CLASS_TOKENS
        )
    )
    return tokens[-1:]


def _witness_carrier_family_candidates(
    module: ParsedModule,
) -> tuple[WitnessCarrierFamilyCandidate, ...]:
    classes = witness_carrier_class_candidates(module)
    if len(classes) < 2:
        return ()
    grouped: dict[str, list[WitnessCarrierClassCandidate]] = defaultdict(list)
    for candidate in classes:
        for token in candidate.family_tokens:
            grouped[token].append(candidate)
    seen_class_names: set[tuple[str, ...]] = set()
    findings: list[WitnessCarrierFamilyCandidate] = []
    for token, items in sorted(grouped.items()):
        if len(items) < 3:
            continue
        ordered_items = sorted_tuple(
            items, key=lambda item: (item.line, item.class_name)
        )
        class_names = tuple(item.class_name for item in ordered_items)
        if class_names in seen_class_names:
            continue
        shared_role_names = cast(
            tuple[str, ...],
            sorted_tuple(
                set.intersection(
                    *(set(candidate.normalized_roles) for candidate in ordered_items)
                )
            ),
        )
        if len(shared_role_names) < 3:
            continue
        if set.intersection(
            *(set(candidate.base_names) for candidate in ordered_items)
        ):
            continue
        role_field_names = tuple(
            (
                (role, aliased_field_names)
                for role in SemanticFieldRole.mixin_roles()
                for aliased_field_names in (
                    SUPPORT_PROJECTION_AUTHORITY.aliased_field_names_for_role(
                        role,
                        ordered_items,
                    ),
                )
                if aliased_field_names
            )
        )
        if not role_field_names:
            continue
        seen_class_names.add(class_names)
        findings.append(
            WitnessCarrierFamilyCandidate(
                file_path=module.file_path,
                class_names=class_names,
                line_numbers=tuple((candidate.line for candidate in ordered_items)),
                shared_role_names=shared_role_names,
                role_field_names=role_field_names,
            )
        )
    return tuple(findings)


_CLASS_NAME_TOKEN_PATTERN = r"[A-Z]+(?=[A-Z][a-z0-9]|$)|[A-Z]?[a-z0-9]+"


def _string_constant_expression(expression: str) -> str | None:
    try:
        node = ast.parse(expression, mode=_EVAL_PARSE_MODE).body
    except SyntaxError:
        return None
    return _constant_string(node)


def _normalized_registry_key_from_class_name(
    class_name: str,
    *,
    stripped_suffix: str | None = None,
) -> str:
    source_name = (
        class_name.removesuffix(stripped_suffix) if stripped_suffix else class_name
    )
    tokens = CLASS_NAME_ALGEBRA.ordered_tokens(source_name)
    if tokens:
        return "_".join(tokens)
    return source_name.lower()


def _raw_class_name_tokens(name: str) -> tuple[str, ...]:
    return tuple(re.findall(_CLASS_NAME_TOKEN_PATTERN, name.lstrip("_")))


def _shared_registry_key_suffix(class_names: Sequence[str]) -> str | None:
    if len(class_names) < 2:
        return None
    raw_token_lists = tuple(_raw_class_name_tokens(name) for name in class_names)
    lower_token_lists = tuple(
        (
            tuple((token.lower() for token in token_list))
            for token_list in raw_token_lists
        )
    )
    if not all((token_list for token_list in lower_token_lists)):
        return None
    shared_suffix = SUPPORT_PROJECTION_AUTHORITY.shared_reversed_token_suffix(
        lower_token_lists
    )
    if not shared_suffix:
        return None
    shared_count = len(shared_suffix)
    if len(lower_token_lists[0]) <= shared_count:
        return None
    return "".join(raw_token_lists[0][-shared_count:])


def _carrier_identity(carrier: object) -> tuple[str, int, str]:
    if not isinstance(carrier, StructuralObservationCarrier):
        raise TypeError(f"Unsupported structural carrier: {type(carrier)!r}")
    return carrier.structural_observation.structural_identity


def _carrier_lookup(items: tuple[object, ...]) -> dict[tuple[str, int, str], object]:
    return {_carrier_identity(item): item for item in items}


class SupportProjectionAuthority:
    def parameter_names(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[str, ...]:
        return tuple(
            (
                item.arg
                for item in tuple(node.args.posonlyargs)
                + tuple(node.args.args)
                + tuple(node.args.kwonlyargs)
                if item.arg not in {"self", "cls"}
            )
        )

    def annotated_parameter_names(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> frozenset[str]:
        return frozenset(
            parameter.arg
            for parameter in ParameterAnnotations.of(
                (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            ).annotated
            if parameter.arg not in {"self", "cls"}
        )

    def shared_reversed_token_suffix(
        self, token_lists: tuple[tuple[str, ...], ...]
    ) -> tuple[str, ...]:
        reversed_suffix: list[str] = []
        for shared_tokens in zip(
            *(reversed(tokens) for tokens in token_lists), strict=False
        ):
            if len(set(shared_tokens)) != 1:
                break
            reversed_suffix.append(shared_tokens[0])
        return tuple(reversed(reversed_suffix))

    def shared_record_base_names(self, node: ast.ClassDef) -> tuple[str, ...]:
        return tuple(
            (
                name
                for name in CLASS_NODE_AUTHORITY.declared_base_names(node)
                if name not in _IGNORED_ANCESTOR_NAMES
            )
        )

    def simple_name_or_attr_expression(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = self.simple_name_or_attr_expression(node.value)
            if parent is None:
                return None
            return f"{parent}.{node.attr}"
        return None

    def enum_member_ref(self, node: ast.AST) -> tuple[str, str] | None:
        if not isinstance(node, ast.Attribute):
            return None
        enum_expression = ast.unparse(node.value)
        if not enum_expression:
            return None
        enum_name = enum_expression.rsplit(".", 1)[-1]
        if not enum_name[:1].isupper():
            return None
        return (enum_expression, node.attr)

    def module_named_value_bindings(
        self, module: ParsedModule
    ) -> tuple[NamedValueBinding, ...]:
        return tuple(
            binding
            for statement in statements_without_docstring(module.module.body)
            if (binding := named_value_binding(statement)) is not None
        )

    def module_level_named_values(
        self, module: ParsedModule
    ) -> dict[str, tuple[int, ast.AST]]:
        values: dict[str, tuple[int, ast.AST]] = {}
        for binding in self.module_named_value_bindings(module):
            binding.record_module_value(values)
        return values

    def module_constant_bindings(
        self, module: ParsedModule
    ) -> dict[str, _ModuleConstantBinding]:
        return {
            name: _ModuleConstantBinding(
                line=line,
                constructor_name=(
                    ast.unparse(value.func) if isinstance(value, ast.Call) else None
                ),
            )
            for name, (line, value) in self.module_level_named_values(module).items()
            if _is_upper_snake_identifier(name)
        }

    def module_level_named_sequences(
        self, module: ParsedModule
    ) -> ModuleNamedSequenceMap:
        sequences: ModuleNamedSequenceMap = {}
        for binding in self.module_named_value_bindings(module):
            if not isinstance(binding.value, (ast.Tuple, ast.List)):
                continue
            sequences[binding.name] = (binding.line, tuple(binding.value.elts))
        return sequences

    def module_level_named_instances(
        self, module: ParsedModule, value_type: type[_AstValueT]
    ) -> dict[str, tuple[int, _AstValueT]]:
        return {
            name: (line, cast(_AstValueT, value))
            for name, (line, value) in self.module_level_named_values(module).items()
            if isinstance(value, value_type)
        }

    def identifier_name_overlap(self, left_name: str, right_name: str) -> float:
        left_tokens = CLASS_NAME_ALGEBRA.token_set(left_name)
        right_tokens = CLASS_NAME_ALGEBRA.token_set(right_name)
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / float(
            min(len(left_tokens), len(right_tokens))
        )

    def is_empty_dict_expr(self, node: ast.AST | None) -> bool:
        if isinstance(node, ast.Dict):
            return not node.keys and (not node.values)
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
        )

    def normalize_semantic_field_roles(
        self,
        field_name: str,
    ) -> tuple[SemanticFieldRole, ...]:
        return SemanticFieldRole.for_field_name(field_name)

    def normalized_semantic_role_fields(
        self,
        field_names: tuple[str, ...],
    ) -> NormalizedRoleFieldMap:
        role_to_fields: dict[SemanticFieldRole, set[str]] = defaultdict(set)
        for field_name in field_names:
            for role_name in self.normalize_semantic_field_roles(field_name):
                role_to_fields[role_name].add(field_name)
        return tuple(
            (role_name, sorted_tuple(role_fields))
            for role_name, role_fields in sorted(
                role_to_fields.items(),
                key=lambda item: item[0].value,
            )
        )

    def aliased_field_names_for_role(
        self,
        role: SemanticFieldRole,
        candidates: tuple[WitnessCarrierClassCandidate, ...],
    ) -> tuple[str, ...]:
        """Return distinct field aliases proving one reusable role slice."""

        fields_by_carrier = tuple(
            (
                next(
                    (
                        field_names
                        for candidate_role, field_names in (
                            candidate.normalized_role_fields
                        )
                        if candidate_role is role
                    ),
                    (),
                )
                for candidate in candidates
            )
        )
        participating_fields = tuple(
            field_names for field_names in fields_by_carrier if field_names
        )
        if len(participating_fields) < 2:
            return ()
        aliases = sorted_tuple(
            {
                field_name
                for field_names in participating_fields
                for field_name in field_names
            }
        )
        return aliases if len(aliases) >= 2 else ()

    def materialize_observations(
        self,
        observations: tuple[StructuralObservation, ...],
        lookup: dict[tuple[str, int, str], object],
    ) -> tuple[object, ...]:
        return sorted_tuple(
            (
                lookup[item.structural_identity]
                for item in observations
                if item.structural_identity in lookup
            ),
            key=_carrier_identity,
        )

    def fiber_grouped_shapes(
        self,
        shapes: tuple[object, ...],
        observation_kind: ObservationKind,
        execution_level: StructuralExecutionLevel,
    ) -> list[tuple[object, ...]]:
        lookup = _carrier_lookup(shapes)
        groups: list[tuple[object, ...]] = []
        graph = ObservationGraph(
            tuple(
                (
                    shape.structural_observation
                    for shape in shapes
                    if isinstance(shape, StructuralObservationCarrier)
                )
            )
        )
        for fiber in graph.fibers_for(observation_kind, execution_level):
            grouped_items = self.materialize_observations(fiber.observations, lookup)
            if len(grouped_items) < 2:
                continue
            groups.append(grouped_items)
        return groups


SUPPORT_PROJECTION_AUTHORITY = SupportProjectionAuthority()


@dataclass(frozen=True)
class LineWitnessCandidate(
    RegistryProtocolMixin,
    SourceLineReference,
    ABC,
    metaclass=AutoRegisterMeta,
):
    @property
    def witness_name(self) -> str:
        return type(self).__name__

    evidence = _LINE_WITNESS_NAME_EVIDENCE


class ModuleCollectedLineWitnessCandidate(LineWitnessCandidate):
    """A line witness whose declaration owns its current-source collection."""

    @classmethod
    @abstractmethod
    def from_module(cls, module: ParsedModule) -> tuple[Self, ...]:
        raise NotImplementedError


class ClassDefCollectedLineWitnessCandidate(ModuleCollectedLineWitnessCandidate):
    """A module-collected line witness aggregated over top-level ``ast.ClassDef`` nodes."""

    @classmethod
    @abstractmethod
    def from_class(cls, module: ParsedModule, node: ast.ClassDef) -> tuple[Self, ...]:
        raise NotImplementedError

    @classmethod
    def from_module(cls, module: ParsedModule) -> tuple[Self, ...]:
        return tuple(
            candidate
            for node in module.module.body
            if isinstance(node, ast.ClassDef)
            for candidate in cls.from_class(module, node)
        )


class WitnessNameAliasMixin(ABC):
    """Supplies ``witness_name`` to a line witness; the witness's own family registers it."""

    @property
    @abstractmethod
    def witness_name(self) -> str:
        raise NotImplementedError


class ClassNameWitnessNameMixin(WitnessNameAliasMixin):
    class_name: str
    witness_name = AliasProperty[str]("class_name")


class QualnameWitnessNameMixin(WitnessNameAliasMixin):
    qualname: str
    witness_name = AliasProperty[str]("qualname")




EvidenceLocationsWitnessCandidate = declare_record('EvidenceLocationsWitnessCandidate', [('evidence_locations', 'tuple[SourceLocation, ...]')], _bases=(LineWitnessCandidate,), namespace={'evidence': AliasProperty[tuple[SourceLocation, ...]]('evidence_locations')})


FunctionFamilyEvidenceSurface = declare_record('FunctionFamilyEvidenceSurface', [('function_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('evidence_locations', 'ClassVar[ZippedSourceLocationEvidenceProperty]', ZippedSourceLocationEvidenceProperty('line_numbers', 'function_names'))])


FunctionEvidenceLocationsCandidate = declare_record('FunctionEvidenceLocationsCandidate', _bases=(FunctionFamilyEvidenceSurface, LineWitnessCandidate))


MethodEvidenceLocationsCandidate = declare_record('MethodEvidenceLocationsCandidate', [('method_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('evidence_locations', 'ClassVar[ZippedSourceLocationEvidenceProperty]', ZippedSourceLocationEvidenceProperty('line_numbers', 'method_names'))], _bases=(LineWitnessCandidate,))


@dataclass(frozen=True)
class ClassLineWitnessCandidate(ClassNameWitnessNameMixin, LineWitnessCandidate):
    class_name: str


FunctionLineWitnessCandidate = declare_record('FunctionLineWitnessCandidate', [('function_name', 'str')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('function_name')})


@dataclass(frozen=True)
class ClassMethodLineWitnessCandidate(LineWitnessCandidate):
    class_name: str
    method_name: str

    @property
    def symbol(self) -> str:
        return f"{self.class_name}.{self.method_name}"

    witness_name: ClassVar[AliasProperty[str]] = AliasProperty("symbol")


NominalAuthorityShape = declare_record('NominalAuthorityShape', [('class_name', 'str'), ('declared_base_names', 'tuple[str, ...]'), ('ancestor_names', 'tuple[str, ...]'), ('field_names', 'tuple[str, ...]'), ('field_type_map', 'tuple[tuple[str, str], ...]'), ('method_names', 'tuple[str, ...]'), ('is_abstract', 'bool'), ('is_dataclass_family', 'bool')], _bases=(SourceLineReference,))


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
        if self.base_location is None:
            return (primary,)
        return (primary, self.base_location)


@dataclass(frozen=True)
class ManualConcreteSubclassRosterCandidate(ClassLineWitnessCandidate):
    registration_site: CompactManualSubclassRegistrationSite
    consumer_locations: tuple[SourceLocation, ...]
    concrete_class_names: tuple[str, ...]

    registry_name = AliasProperty[str]('registration_site.registry_name')

    @property
    def consumer_names(self) -> tuple[str, ...]:
        return tuple((location.symbol for location in self.consumer_locations))


PredicateSelectedConcreteFamilyCandidate = declare_record('PredicateSelectedConcreteFamilyCandidate', [('selector_method_name', 'str'), ('predicate_method_name', 'str'), ('context_param_name', 'str'), ('concrete_class_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,))


FragmentedFamilyAuthorityCandidate = declare_record('FragmentedFamilyAuthorityCandidate', [('file_path', 'str'), ('mapping_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('key_family_name', 'str'), ('shared_keys', 'tuple[str, ...]'), ('total_keys', 'tuple[str, ...]')])


WitnessCarrierCandidate = declare_record('WitnessCarrierCandidate', [('subject_name', 'str'), ('name_family', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('subject_name'), 'class_name': AliasProperty[str]('subject_name')})


class NameFamilyClassNamesMixin(ABC):
    name_family: tuple[str, ...]
    class_names = AliasProperty[tuple[str, ...]]("name_family")


class SubjectNameFunctionNameMixin(ABC):
    subject_name: str
    function_name = AliasProperty[str]("subject_name")


FindingAssemblyPipelineCandidate = declare_record('FindingAssemblyPipelineCandidate', [('method_name', 'str'), ('candidate_source_name', 'str'), ('metrics_type_name', 'str | None')], _bases=(WitnessCarrierCandidate,))


GuardedDelegatorCandidate = declare_record('GuardedDelegatorCandidate', [('method_name', 'str'), ('guard_role', 'str'), ('delegate_name', 'str'), ('scope_role', 'str')], _bases=(WitnessCarrierCandidate,))


StructuralObservationPropertyCandidate = declare_record('StructuralObservationPropertyCandidate', [('property_name', 'str'), ('constructor_name', 'str'), ('keyword_names', 'ClassVar[AliasProperty[tuple[str, ...]]]', AliasProperty('name_family'))], _bases=(WitnessCarrierCandidate,))


@dataclass(frozen=True)
class ClassNameLineNumbersGroup(
    RegistryProtocolMixin,
    ABC,
    metaclass=AutoRegisterMeta,
):
    class_names: tuple[str, ...]
    line_numbers: tuple[int, ...]

    def evidence_for_file(self, file_path: str) -> tuple[SourceLocation, ...]:
        return tuple(
            (
                SourceLocation(file_path, line, class_name)
                for class_name, line in zip(
                    self.class_names, self.line_numbers, strict=True
                )
            )
        )


@dataclass(frozen=True)
class ClassLineNumbersGroup(ClassNameLineNumbersGroup):
    file_path: str

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return self.evidence_for_file(self.file_path)


@dataclass(frozen=True)
class MultiFileClassLineNumbersGroup(ClassNameLineNumbersGroup):
    file_paths: tuple[str, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            (
                SourceLocation(file_path, line, class_name)
                for file_path, line, class_name in zip(
                    self.file_paths, self.line_numbers, self.class_names, strict=True
                )
            )
        )


@dataclass(frozen=True)
class ClassMethodFamilyCandidate(
    RegistryProtocolMixin,
    ABC,
    metaclass=AutoRegisterMeta,
):
    file_path: str
    class_name: str
    method_names: tuple[str, ...]
    line_numbers: tuple[int, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            (
                SourceLocation(self.file_path, line, f"{self.class_name}.{method_name}")
                for method_name, line in zip(
                    self.method_names, self.line_numbers, strict=True
                )
            )
        )


@dataclass(frozen=True)
class KeywordMethodFamilyCandidate(ClassMethodFamilyCandidate):
    keyword_names: tuple[str, ...]

    @property
    def mapping_metrics(self) -> MappingMetrics:
        return MappingMetrics.from_field_names(
            mapping_site_count=len(self.method_names),
            mapping_name=self.class_name,
            field_names=self.keyword_names,
        )


@dataclass(frozen=True)
class PropertyHookGroup(ClassLineNumbersGroup):
    base_name: str
    property_name: str

    @property
    def repeated_method_metrics(self) -> RepeatedMethodMetrics:
        return RepeatedMethodMetrics.from_duplicate_family(
            duplicate_site_count=len(self.class_names),
            statement_count=1,
            class_count=len(self.class_names),
            method_symbols=tuple(
                f"{class_name}.{self.property_name}" for class_name in self.class_names
            ),
        )


@dataclass(frozen=True)
class PropertyAliasHookGroup(PropertyHookGroup):
    returned_attribute: str


GuardedWrapperSpecPair = declare_record('GuardedWrapperSpecPair', [('file_path', 'str'), ('spec_name', 'str'), ('spec_line', 'int'), ('function_name', 'str'), ('function_line', 'int'), ('constructor_name', 'str'), ('node_types', 'tuple[str, ...]')])


BuilderKeywordSurface = declare_record('BuilderKeywordSurface', [('builder_name', 'str'), ('keyword_names', 'tuple[str, ...]')])




RepeatedBaseBundleCandidate = declare_record('RepeatedBaseBundleCandidate', [('base_names', 'tuple[str, ...]'), ('bundle_width', 'int'), ('class_count', 'int'), ('line_count', 'int')], _bases=(ClassLineNumbersGroup,))


ExportSurfaceCandidate = declare_record('ExportSurfaceCandidate', [('export_symbol', 'str'), ('exported_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,))


RegisteredUnionSurfaceCandidate = declare_record('RegisteredUnionSurfaceCandidate', [('owner_name', 'str'), ('accessor_name', 'str'), ('root_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,))


ConcreteTypeUnionContractCandidate = declare_record('ConcreteTypeUnionContractCandidate', [('function_name', 'str'), ('parameter_name', 'str'), ('member_type_names', 'tuple[str, ...]'), ('observed_attribute_names', 'tuple[str, ...]'), ('suggested_contract_name', 'str'), ('common_base_names', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,))


SelfReflectiveBuiltinCandidate = declare_record('SelfReflectiveBuiltinCandidate', [('method_name', 'str'), ('reflective_builtin', 'str')], _bases=(WitnessCarrierCandidate,))


@dataclass(frozen=True)
class ReflectiveSelfAttributeCandidate(SelfReflectiveBuiltinCandidate):
    attribute_name: str


@dataclass(frozen=True)
class DynamicSelfFieldSelectionCandidate(SelfReflectiveBuiltinCandidate):
    selector_expression: str


StringBackedReflectiveNominalLookupCandidate = declare_record('StringBackedReflectiveNominalLookupCandidate', [('method_name', 'str'), ('selector_attr_name', 'str'), ('lookup_kind', 'str'), ('receiver_expression', 'str'), ('concrete_class_names', 'tuple[str, ...]'), ('selector_values', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,))


ConcreteConfigFieldProbeCandidate = declare_record('ConcreteConfigFieldProbeCandidate', [('method_name', 'str'), ('config_attr_name', 'str'), ('config_type_name', 'str'), ('missing_field_names', 'tuple[str, ...]'), ('probe_builtin_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,))


@dataclass(frozen=True)
class QualnameLineWitnessCandidate(QualnameWitnessNameMixin, LineWitnessCandidate):
    qualname: str


EnumProjectionTableCandidate = declare_record('EnumProjectionTableCandidate', [('enum_name', 'str'), ('case_names', 'tuple[str, ...]'), ('table_name', 'str'), ('value_summaries', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('table_name')})


@dataclass(frozen=True)
class ResidualClosedAxisIndirectionCandidate(
    DispatchAxisExpression, LineWitnessCandidate
):
    qualname: str
    table_name: str
    table_line: int
    enum_name: str
    table_case_names: tuple[str, ...]
    residual_case_names: tuple[str, ...]
    table_value_summaries: tuple[str, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.file_path, self.table_line, self.table_name),
            SourceLocation(self.file_path, self.line, self.qualname),
        )


DerivedWrapperSpecShadowCandidate = declare_record('DerivedWrapperSpecShadowCandidate', [('derived_family_name', 'str'), ('derived_constructor_name', 'str'), ('primary_family_name', 'str | None'), ('primary_constructor_name', 'str'), ('link_field_name', 'str'), ('primary_constant_names', 'tuple[str, ...]'), ('extra_field_names', 'tuple[str, ...]'), ('builder_names', 'tuple[str, ...]')], _bases=(EvidenceLocationsWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('derived_family_name')})


class KeyedRecordInfrastructureCandidate(ABC):
    """Candidate that owns its keyed-record surface presentation."""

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
    def finding_metrics(self) -> MappingMetrics:
        raise NotImplementedError


@dataclass(frozen=True)
class ModuleKeyedSelectionHelperCandidate(
    EvidenceLocationsWitnessCandidate,
    KeyedRecordInfrastructureCandidate,
):
    rule_class_name: str
    selected_field_name: str
    helper_function_name: str
    lookup_function_name: str
    rule_table_names: tuple[str, ...]
    index_table_names: tuple[str, ...]
    witness_name = AliasProperty[str]("rule_class_name")

    @property
    def finding_summary(self) -> str:
        return (
            f"`{self.rule_class_name}`, `{self.helper_function_name}`, and "
            f"`{self.lookup_function_name}` implement a local keyed-selection "
            f"substrate for {', '.join(self.rule_table_names[:4])} and indexes "
            f"{', '.join(self.index_table_names[:4])}."
        )

    finding_evidence = AliasProperty[tuple[SourceLocation, ...]]('evidence')

    @property
    def finding_metrics(self) -> MappingMetrics:
        return MappingMetrics(
            mapping_site_count=len(self.rule_table_names),
            field_count=1,
            mapping_name=self.rule_class_name,
            field_names=(self.selected_field_name,),
            source_name=self.helper_function_name,
            identity_field_names=("key",),
        )


AxisFamilySite = declare_record('AxisFamilySite', [('family_name', 'str')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('family_name')})


@dataclass(frozen=True)
class KeyedAxisFamilySite(AxisFamilySite):
    family_label: str | None


@dataclass(frozen=True)
class CrossModuleAxisShadowFamilyCandidate:
    key_type_name: str
    authoritative: AxisFamilySite
    shadow: AxisFamilySite
    selector_method_name: str
    shared_case_names: tuple[str, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (self.authoritative.evidence, self.shadow.evidence)


@dataclass(frozen=True)
class ResidualClosedAxisBranchingCandidate(LineWitnessCandidate):
    key_type_name: str
    qualname: str
    branch_site_count: int
    case_names: tuple[str, ...]
    authoritative_families: tuple[tuple[str, str, int], ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        evidence = [SourceLocation(self.file_path, self.line, self.qualname)]
        evidence.extend(
            (
                SourceLocation(file_path, line, family_name)
                for family_name, file_path, line in self.authoritative_families
            )
        )
        return tuple(evidence[:6])


@dataclass(frozen=True)
class ParallelKeyedAxisFamilyCandidate:
    key_type_name: str
    left: KeyedAxisFamilySite
    right: KeyedAxisFamilySite
    shared_case_names: tuple[str, ...]
    case_overlap_ratio: float
    name_overlap_ratio: float

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (self.left.evidence, self.right.evidence)

    @property
    def shared_family_label_clause(self) -> str:
        if (
            self.left.family_label is not None
            and self.left.family_label == self.right.family_label
        ):
            return f" Both declare family label `{self.left.family_label}`."
        return ""


@dataclass(frozen=True)
class ParallelKeyedTableAndFamilyCandidate:
    table: _KeyedTableAxisSpec
    family_name: str
    family_line: int
    shared_case_names: tuple[str, ...]

    @property
    def value_shape_clause(self) -> str:
        return self.table.value_shape_clause()

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(
                self.table.file_path, self.table.line, self.table.table_name
            ),
            SourceLocation(self.table.file_path, self.family_line, self.family_name),
        )


DerivedQueryIndexCandidate = declare_record('DerivedQueryIndexCandidate', [('file_path', 'str'), ('source_expression', 'str'), ('query_key_names', 'tuple[str, ...]'), ('return_expressions', 'tuple[str, ...]'), ('exception_names', 'tuple[str, ...]')], _bases=(FunctionFamilyEvidenceSurface,))


@dataclass(frozen=True)
class RepeatedKeyedFamilyCandidate:
    family_base_name: str
    lookup_style: RegistryLookupStyle
    roots: tuple[CompactRepeatedKeyedFamilyRoot, ...]

    @classmethod
    def from_roots(
        cls,
        roots: Sequence[CompactRepeatedKeyedFamilyRoot],
        *,
        scanned_roots: frozenset[str],
        minimum_root_count: int,
    ) -> tuple[Self, ...]:
        """Roots grouped by the symbols of the bases they declare outside the standard library.

        `ABC` and `Generic[T]` are no family; two classes named `Base` in
        different modules are two families. `scanned_roots` are the scanned
        top-level modules, which a standard-library name does not denote.
        """

        grouped: dict[
            tuple[tuple[DeclaredFamilyBase, ...], RegistryLookupStyle],
            list[CompactRepeatedKeyedFamilyRoot],
        ] = defaultdict(list)
        for root in roots:
            family = tuple(
                base
                for base in root.family_bases
                if not base.is_standard_library(scanned_roots)
            )
            grouped[family, root.lookup_style].append(root)
        return tuple(
            cls(
                family_base_name=", ".join(base.name for base in family),
                lookup_style=lookup_style,
                roots=sorted_tuple(
                    items,
                    key=lambda item: (item.file_path, item.line, item.class_name),
                ),
            )
            for (family, lookup_style), items in sorted(grouped.items())
            if len(items) >= minimum_root_count
        )


KeyedRegistryAxisSurface = declare_record('KeyedRegistryAxisSurface', [('key_type_name', 'str'), ('registry_key_attr_name', 'str'), ('lookup_method_names', 'tuple[str, ...]'), ('registered_case_names', 'tuple[str, ...]'), ('consumer_symbols', 'tuple[str, ...]')])


@dataclass(frozen=True)
class InjectiveRegistryProofSurface(KeyedRegistryAxisSurface):
    injectivity_proof: InjectiveTypeRegistryProof


@dataclass(frozen=True)
class KeyedRegistryAxisFact(SourceLineReference, KeyedRegistryAxisSurface):
    """Neutral source observation; unresolved keys are not counterexamples."""

    class_name: str
    missing_maturity_signals: tuple[str, ...]
    injectivity_proof: InjectiveTypeRegistryProof | None

    def require_proof(self) -> InjectiveTypeRegistryProof:
        if self.injectivity_proof is None:
            raise ValueError("Registry key equality remains unproved")
        return self.injectivity_proof

    @property
    def is_mature_injective(self) -> bool:
        proof = self.injectivity_proof
        return (
            proof is not None
            and not self.missing_maturity_signals
            and proof.is_injective
        )


class KeyedRegistryFactCandidate(ABC):
    """Nominal refinement of keyed-registry facts selected by one invariant."""

    @classmethod
    @abstractmethod
    def accepts_fact(cls, fact: KeyedRegistryAxisFact) -> bool:
        raise NotImplementedError

    @classmethod
    def from_facts(cls, facts: Sequence[KeyedRegistryAxisFact]) -> tuple[Self, ...]:
        field_names = tuple(item.name for item in fields(cls))
        return tuple(
            cls(**{name: getattr(fact, name) for name in field_names})
            for fact in facts
            if cls.accepts_fact(fact)
        )


@dataclass(frozen=True)
class InjectiveTypeRegistryCandidate(
    KeyedRegistryFactCandidate,
    InjectiveRegistryProofSurface,
    ClassLineWitnessCandidate,
):
    @classmethod
    def accepts_fact(cls, fact: KeyedRegistryAxisFact) -> bool:
        del cls
        return fact.is_mature_injective


@dataclass(frozen=True)
class NonInjectiveTypeRegistryCandidate(
    KeyedRegistryFactCandidate,
    InjectiveRegistryProofSurface,
    ClassLineWitnessCandidate,
):
    @classmethod
    def accepts_fact(cls, fact: KeyedRegistryAxisFact) -> bool:
        del cls
        proof = fact.injectivity_proof
        return proof is not None and not proof.is_injective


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
    def registry_key_count(self) -> int:
        return len(self.injectivity_proof.key_names)

    @property
    def registry_type_count(self) -> int:
        return len(self.injectivity_proof.registered_type_names)

    @property
    def projection_coverage_ratio(self) -> float:
        denominator, numerator = self.surface_kind.coverage_coordinates(
            self.injectivity_proof,
            self.surface_evidence,
        )
        return numerator / denominator

    def subset_policy_group_key(self) -> tuple[str, str, str] | None:
        if self.projection_coverage_ratio >= 1.0 or self.subset_policy_hint is None:
            return None
        return (self.registry_class_name, self.key_type_name, self.subset_policy_hint)

    @property
    def coverage_note(self) -> str:
        if self.projection_coverage_ratio >= 1.0:
            return ""
        if self.subset_policy_hint is not None:
            return (
                f" Subset policy hint `{self.subset_policy_hint}` names the quotient; "
                "repeated use should be owned by a projection policy authority."
            )
        return (
            f" Missing keys {self.missing_key_names} and types "
            f"{self.missing_type_names} need a named projection policy."
        )

    @property
    def missing_key_names(self) -> tuple[str, ...]:
        return sorted_tuple(
            frozenset(self.injectivity_proof.key_names)
            - frozenset(self.surface_evidence.shared_key_names)
        )

    @property
    def missing_type_names(self) -> tuple[str, ...]:
        return sorted_tuple(
            frozenset(self.injectivity_proof.registered_type_names)
            - frozenset(self.surface_evidence.shared_type_names)
        )

    @property
    def projection_policy_name(self) -> str:
        return self.subset_policy_hint or "full"

    @property
    def projection_target_name(self) -> str:
        return f"{self.projection_role.value}:{self.surface_kind.value}"

    @property
    def materialization_rule(self) -> RegistryProjectionMaterialization:
        return self.surface_kind.materialization_for(self.projection_role)

    @property
    def decompression_key(self) -> str:
        return "|".join(
            (
                self.registry_class_name,
                self.key_type_name,
                self.projection_policy_name,
                self.projection_target_name,
                self.materialization_rule.value,
            )
        )


RegistryProjectionPolicyAuthorityCandidate = declare_record('RegistryProjectionPolicyAuthorityCandidate', [('registry_class_name', 'str'), ('key_type_name', 'str'), ('policy_hint', 'str'), ('surface_names', 'tuple[str, ...]'), ('surface_roles', 'tuple[RegistryProjectionRole, ...]'), ('projection_target_names', 'tuple[str, ...]'), ('materialization_rules', 'tuple[RegistryProjectionMaterialization, ...]'), ('decompression_keys', 'tuple[str, ...]'), ('file_paths', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('missing_key_names', 'tuple[str, ...]'), ('missing_type_names', 'tuple[str, ...]'), ('evidence_locations', 'ClassVar[MultiFileZippedSourceLocationEvidenceProperty]', MultiFileZippedSourceLocationEvidenceProperty(file_paths_attribute_name=_FILE_PATHS_ATTRIBUTE, line_numbers_attribute_name=_LINE_NUMBERS_ATTRIBUTE, symbol_names_attribute_name='surface_names'))], _bases=(LineWitnessCandidate,))


_ManualRecordRegistrationKeyContext = declare_record('_ManualRecordRegistrationKeyContext', [('body', 'list[ast.stmt]'), ('key_expr', 'str')])


_ManualRecordRegistrationConstructorContext = declare_record('_ManualRecordRegistrationConstructorContext', [('constructor_field_names', 'tuple[str, ...]'), ('key_field_names', 'tuple[str, ...]')])


ManualRecordRegistrationShape = declare_record('ManualRecordRegistrationShape', [('key_expr', 'str'), ('key_field_name', 'str'), ('constructor_field_names', 'tuple[str, ...]')])


ManualKeyedRecordTableClassCandidate = declare_record('ManualKeyedRecordTableClassCandidate', [('register_method_name', 'str'), ('lookup_method_name', 'str'), ('lookup_style', 'RegistryLookupStyle')], _bases=(ClassLineWitnessCandidate, ManualRecordRegistrationShape))


@dataclass(frozen=True)
class ManualKeyedRecordTableGroupCandidate(KeyedRecordInfrastructureCandidate):
    file_path: str
    classes: tuple[ManualKeyedRecordTableClassCandidate, ...]

    @property
    def finding_summary(self) -> str:
        class_names = ", ".join(item.class_name for item in self.classes[:6])
        key_fields = ", ".join(
            sorted({item.key_field_name for item in self.classes[:6]})
        )
        lookup_names = ", ".join(
            sorted({item.lookup_method_name for item in self.classes[:6]})
        )
        return (
            f"Record tables {class_names} each repeat `_registry`, "
            f"`{self.classes[0].register_method_name}`, and `{lookup_names}` "
            f"around key fields {key_fields}."
        )

    @property
    def finding_evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(item.evidence for item in self.classes[:6])

    @property
    def finding_metrics(self) -> MappingMetrics:
        field_names = sorted_tuple({item.key_field_name for item in self.classes})
        return MappingMetrics.from_field_names(
            mapping_site_count=len(self.classes),
            mapping_name="keyed_record_table",
            field_names=field_names,
            identity_field_names=field_names,
        )


CalleeLineSurface = declare_record('CalleeLineSurface', [('callee_name', 'str'), ('line_count', 'int')])


@dataclass(frozen=True)
class ManualStructuralRecordMechanicsClassCandidate(ClassLineWitnessCandidate):
    base_names: tuple[str, ...]
    validation_method_name: str
    projection_method_names: tuple[str, ...]
    roundtrip_method_names: tuple[str, ...]
    transform_method_names: tuple[str, ...]

    @property
    def method_names(self) -> tuple[str, ...]:
        return (
            self.validation_method_name,
            *self.projection_method_names,
            *self.roundtrip_method_names,
            *self.transform_method_names,
        )


@dataclass(frozen=True)
class ManualStructuralRecordMechanicsGroupCandidate:
    file_path: str
    base_names: tuple[str, ...]
    classes: tuple[ManualStructuralRecordMechanicsClassCandidate, ...]

    @property
    def shared_method_names(self) -> tuple[str, ...]:
        return _shared_record_mechanics_method_names(self.classes)

    @property
    def transform_method_names(self) -> tuple[str, ...]:
        return sorted_tuple(
            {
                method_name
                for candidate in self.classes
                for method_name in candidate.transform_method_names
            }
        )


ConcreteTypeCaseFunctionCandidate = declare_record('ConcreteTypeCaseFunctionCandidate', [('subject_expression', 'str'), ('subject_role', 'str'), ('concrete_class_names', 'tuple[str, ...]'), ('abstract_class_names', 'tuple[str, ...]'), ('union_alias_names', 'tuple[str, ...]'), ('case_site_count', 'int')], _bases=(FunctionLineWitnessCandidate,))


@dataclass(frozen=True)
class RepeatedConcreteTypeCaseAnalysisCandidate:
    file_path: str
    functions: tuple[ConcreteTypeCaseFunctionCandidate, ...]
    abstract_base_names: tuple[str, ...]

    @property
    def subject_role(self) -> str:
        return self.functions[0].subject_role

    @property
    def concrete_class_names(self) -> tuple[str, ...]:
        return sorted_tuple(
            {
                class_name
                for function in self.functions
                for class_name in function.concrete_class_names
            }
        )

    @property
    def union_alias_names(self) -> tuple[str, ...]:
        return sorted_tuple(
            {
                alias_name
                for function in self.functions
                for alias_name in function.union_alias_names
            }
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple((function.evidence for function in self.functions[:6]))


@dataclass(frozen=True)
class ImplicitSelfContractMixinCandidate(LineWitnessCandidate):
    mixin_name: str
    method_names: tuple[str, ...]
    method_lines: tuple[int, ...]
    cast_type_names: tuple[str, ...]
    consumer_class_names: tuple[str, ...]
    consumer_lines: tuple[int, ...]
    accessed_attribute_names: tuple[str, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        evidence = [
            SourceLocation(self.file_path, self.line, self.mixin_name),
            *(
                SourceLocation(self.file_path, line, f"{self.mixin_name}.{name}")
                for name, line in zip(self.method_names, self.method_lines, strict=True)
            ),
            *(
                SourceLocation(self.file_path, line, class_name)
                for class_name, line in zip(
                    self.consumer_class_names, self.consumer_lines, strict=True
                )
            ),
        ]
        return tuple(evidence[:6])


@dataclass(frozen=True)
class PipelineAssemblyStage:
    kind: str
    callee_name: str
    output_arity: int
    arg_count: int
    keyword_names: tuple[str, ...] = ()

    @property
    def shape_key(self) -> tuple[object, ...]:
        return (
            self.kind,
            self.callee_name,
            self.output_arity,
            self.arg_count,
            self.keyword_names,
        )


ResultAssemblyPipelineFunction = declare_record('ResultAssemblyPipelineFunction', [('file_path', 'str'), ('qualname', 'str'), ('lineno', 'int'), ('stages', 'tuple[PipelineAssemblyStage, ...]')], namespace={'evidence': _LINENO_QUALNAME_EVIDENCE})


@dataclass(frozen=True)
class RepeatedResultAssemblyPipelineCandidate:
    file_path: str
    shared_tail: tuple[PipelineAssemblyStage, ...]
    functions: tuple[ResultAssemblyPipelineFunction, ...]

    @property
    def summary_text(self) -> str:
        function_names = ", ".join(
            function.qualname for function in self.functions[:4]
        )
        stage_names = ", ".join(stage.callee_name for stage in self.shared_tail)
        return (
            f"Functions {function_names} share the same result-assembly tail "
            f"{stage_names} and differ only in their leading source stages."
        )

    @property
    def candidate_evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(function.evidence for function in self.functions[:6])

    @property
    def finding_metrics(self) -> RepeatedMethodMetrics:
        return RepeatedMethodMetrics.from_duplicate_family(
            duplicate_site_count=len(self.functions),
            statement_count=len(self.shared_tail),
            class_count=len(
                {
                    function.qualname.split(".", 1)[0]
                    for function in self.functions
                    if "." in function.qualname
                }
                or {self.functions[0].qualname}
            ),
            method_symbols=tuple(function.qualname for function in self.functions),
            shared_statement_texts=tuple(
                stage.callee_name for stage in self.shared_tail
            ),
        )


@dataclass(frozen=True)
class CandidateCollectorBoilerplateCandidate(
    ClassMethodLineWitnessCandidate,
    ClassDefCollectedLineWitnessCandidate,
):
    collector_declaration_name: ClassVar[str] = "candidate_collector"

    forwarding: PositionalForwardingCall
    collector_scope: CandidateCollectorScope
    candidate_type_source: str

    collector_descriptor_type = ConstantProperty[type[staticmethod]](staticmethod)

    @classmethod
    def from_class(
        cls,
        module: ParsedModule,
        node: ast.ClassDef,
    ) -> tuple[CandidateCollectorBoilerplateCandidate, ...]:
        detector_shape = cls.detector_shape(node)
        if detector_shape is None:
            return ()
        forwarding_base_name, candidate_type_source = detector_shape
        method = next(
            (
                statement
                for statement in node.body
                if isinstance(statement, ast.FunctionDef)
                and statement.name == CandidateFindingDetector._candidate_items.__name__
            ),
            None,
        )
        if method is None:
            return ()
        collector_calls = tuple(
            (scope, call)
            for scope in CandidateCollectorScope.for_forwarding_base_name(
                forwarding_base_name
            )
            for call in (cls.collector_call(method, scope),)
            if call is not None
        )
        if len(collector_calls) != 1:
            return ()
        collector_scope, forwarding = collector_calls[0]
        candidate = cls(
            file_path=module.file_path,
            line=method.lineno,
            class_name=node.name,
            method_name=method.name,
            forwarding=forwarding,
            collector_scope=collector_scope,
            candidate_type_source=candidate_type_source,
        )
        return () if candidate.recommended_base_name == node.name else (candidate,)

    @staticmethod
    def detector_shape(
        node: ast.ClassDef,
    ) -> tuple[str, str] | None:
        for base in node.bases:
            parameterized_base = ParameterizedBaseSource.from_node(base)
            if parameterized_base is None:
                continue
            if CandidateCollectorScope.for_forwarding_base_name(
                parameterized_base.base_name
            ):
                return parameterized_base.base_name, parameterized_base.parameter_source
        return None

    @staticmethod
    def collector_call(
        method: ast.FunctionDef, collector_scope: CandidateCollectorScope
    ) -> PositionalForwardingCall | None:
        forwarding = PositionalForwardingCall.from_function(method)
        if forwarding is None:
            return None
        return (
            forwarding
            if any(
                forwarding.parameter_names[1:] == declared.parameter_names[1:]
                and forwarding.argument_names == declared.argument_names
                for declared in collector_scope.direct_forwarding_calls
            )
            else None
        )

    @property
    def collector_name(self) -> str:
        return ast.unparse(self.forwarding.callee)

    @property
    def uses_config(self) -> bool:
        return len(self.forwarding.argument_names) == 2

    @property
    def collector_declaration_source(self) -> str:
        return (
            f"{self.collector_declaration_name} = "
            f"{self.collector_descriptor_type.__name__}({self.collector_name})"
        )

    @property
    def recommended_base_type(self) -> type[DerivedCandidateCollectorMixin]:
        return DerivedCandidateCollectorMixin.collector_base_types_by_shape()[
            CandidateCollectorBaseShape(self.collector_scope, self.uses_config)
        ]

    recommended_base_name = AliasProperty[str]('recommended_base_type.__name__')


TypedCandidateCastBoilerplateCandidate = declare_record('TypedCandidateCastBoilerplateCandidate', [('parameter_name', 'str'), ('local_name', 'str'), ('candidate_type_name', 'str'), ('detector_base_name', 'str')], _bases=(ClassMethodLineWitnessCandidate,))


FindingSpecConstructionCandidate = declare_record('FindingSpecConstructionCandidate', [('constructor_name', 'str'), ('recommended_builder_name', 'str'), ('redundant_keyword_names', 'tuple[str, ...]'), ('redundant_keyword_values', 'tuple[str, ...]')], _bases=(LineWitnessCandidate,), namespace={'witness_name': AliasProperty[str]('constructor_name')})


@dataclass(frozen=True)
class ConcreteCandidateDetectorShape:
    base_name: str

    @classmethod
    def from_class(
        cls,
        module: ParsedModule,
        node: ast.ClassDef,
    ) -> ConcreteCandidateDetectorShape | None:
        declares_detector_id = any(
            binding is not None
            and binding.name == DetectorDeclaration.detector_id_field_name
            for statement in node.body
            for binding in (named_value_binding(statement),)
        )
        if not declares_detector_id:
            return None
        base_names = tuple(
            reference.source_name
            for base in node.bases
            for reference in (
                CandidateCollectorBaseReference.from_node(
                    module, base, line=node.lineno
                ),
            )
            if reference is not None and reference.is_candidate
        )
        if len(base_names) != 1:
            return None
        return cls(base_names[0])


@dataclass(frozen=True)
class DirectBuildFindingRendererCandidate(
    ClassMethodLineWitnessCandidate,
    ClassDefCollectedLineWitnessCandidate,
):
    positional_arg_count: int
    keyword_names: tuple[str, ...]
    base_name: str
    parameter_name: str

    @staticmethod
    def build_call(method: ast.FunctionDef) -> ast.Call | None:
        if (
            method.decorator_list
            or len(method.body) != 1
            or method.args.posonlyargs
            or method.args.vararg is not None
            or method.args.kwarg is not None
            or method.args.kwonlyargs
            or method.args.defaults
            or method.args.kw_defaults
            or len(method.args.args) != 2
            or method.args.args[0].arg != "self"
        ):
            return None
        call = return_call(method.body[0])
        function = call.func if call is not None else None
        if not (
            isinstance(function, ast.Attribute)
            and function.attr == IssueDetector.build_finding.__name__
            and name_id(function.value) == "self"
        ):
            return None
        return call

    @classmethod
    def from_class(
        cls,
        module: ParsedModule,
        node: ast.ClassDef,
    ) -> tuple[DirectBuildFindingRendererCandidate, ...]:
        shape = ConcreteCandidateDetectorShape.from_class(module, node)
        if shape is None:
            return ()
        return tuple(
            cls(
                file_path=module.file_path,
                line=method.lineno,
                class_name=node.name,
                method_name=method.name,
                base_name=shape.base_name,
                parameter_name=method.args.args[1].arg,
                positional_arg_count=len(call.args),
                keyword_names=CallKeywords.of(call.keywords).names,
            )
            for method in node.body
            if isinstance(method, ast.FunctionDef)
            and method.name == CandidateFindingDetector._finding_for_candidate.__name__
            for call in (cls.build_call(method),)
            if call is not None
        )


@dataclass(frozen=True)
class DeclarativeDetectorClassCandidate(
    ClassLineWitnessCandidate,
    ClassDefCollectedLineWitnessCandidate,
):
    base_name: str
    candidate_type_name: str
    assignment_names: tuple[str, ...]
    line_count: int

    @classmethod
    def assignment_values(cls, node: ast.ClassDef) -> dict[str, ast.expr] | None:
        if node.decorator_list:
            return None
        values: dict[str, ast.expr] = {}
        allowed_names = DetectorDeclaration.class_shell_field_names()
        for statement in node.body:
            binding = named_value_binding(statement)
            if binding is None or not binding.record_unique_allowed_value(
                values, allowed_names
            ):
                return None
        required_names = frozenset(
            DetectorDeclaration.required_class_shell_field_names()
        )
        if not required_names <= values.keys():
            return None
        detector_id_field_name = DetectorDeclaration.detector_id_field_name
        if detector_id_field_name in values:
            detector_id = values[detector_id_field_name]
            if not (
                isinstance(detector_id, ast.Constant)
                and detector_id.value == _detector_id_value_from_class_name(node.name)
            ):
                return None
        return values

    @classmethod
    def from_class(
        cls,
        module: ParsedModule,
        node: ast.ClassDef,
    ) -> tuple[DeclarativeDetectorClassCandidate, ...]:
        for end_line in end_line_numbers(node):
            if len(node.bases) == 1:
                base = ParameterizedBaseSource.from_node(node.bases[0])
                assignment_values = cls.assignment_values(node)
                if (
                    base is None
                    or not base.parameter_source.isidentifier()
                    or assignment_values is None
                ):
                    return ()
                reference = CandidateCollectorBaseReference.from_node(
                    module,
                    node.bases[0],
                    line=node.lineno,
                )
                if reference is None or not reference.is_candidate:
                    return ()
                return (
                    cls(
                        file_path=module.file_path,
                        line=node.lineno,
                        class_name=node.name,
                        base_name=base.base_name,
                        candidate_type_name=base.parameter_source,
                        assignment_names=tuple(assignment_values),
                        line_count=end_line - node.lineno + 1,
                    ),
                )
        return ()


StaticTypedObservationDetectorCandidate = declare_record('StaticTypedObservationDetectorCandidate', [('observation_family_name', 'str'), ('observation_type_name', 'str'), ('minimum_evidence_count', 'int'), ('summary_expression', 'str'), ('line_count', 'int')], _bases=(ClassLineWitnessCandidate,))


CollectionProjectionPropertyFamilyCandidate = declare_record('CollectionProjectionPropertyFamilyCandidate', [('property_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('collection_name', 'str'), ('projected_attribute_names', 'tuple[str, ...]'), ('line_count', 'int'), ('evidence_locations', 'ClassVar[ZippedSourceLocationEvidenceProperty]', ZippedSourceLocationEvidenceProperty('line_numbers', 'property_names'))], _bases=(ClassLineWitnessCandidate,))


@dataclass(frozen=True)
class FieldOnlyFrozenDataclassCandidate(ClassLineWitnessCandidate):
    base_names: tuple[str, ...]
    field_specs: tuple[tuple[str, str], ...]
    default_specs: tuple[tuple[str, str], ...]
    docstring: str | None
    kw_only: bool
    line_count: int

    @staticmethod
    def _dataclass_keyword_bool(node: ast.ClassDef, keyword_name: str) -> bool:
        for decorator in node.decorator_list:
            call = as_ast(decorator, ast.Call)
            if call is None or name_id(call.func) != "dataclass":
                continue
            for keyword in call.keywords:
                if (
                    keyword.arg == keyword_name
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, bool)
                ):
                    return keyword.value.value
        return False

    @classmethod
    def from_class(
        cls,
        module: ParsedModule,
        node: ast.ClassDef,
    ) -> FieldOnlyFrozenDataclassCandidate | None:
        if not _is_frozen_dataclass(node):
            return None
        product_fields: list[tuple[str, str, str | None]] = []
        for statement in statements_without_docstring(node.body):
            if isinstance(statement, ast.Pass):
                continue
            assignment = as_ast(statement, ast.AnnAssign)
            target = (
                as_ast(assignment.target, ast.Name) if assignment is not None else None
            )
            if assignment is None or target is None:
                return None
            product_fields.append(
                (
                    target.id,
                    ast.unparse(assignment.annotation),
                    (
                        next(
                            (
                                ast.unparse(optional_value)
                                for optional_value in optional_values(assignment)
                            ),
                            None,
                        )
                    ),
                )
            )
        if not product_fields:
            return None
        return cls(
            file_path=module.file_path,
            line=node.lineno,
            class_name=node.name,
            base_names=tuple(ast.unparse(base) for base in node.bases),
            field_specs=tuple(
                (name, annotation) for name, annotation, _ in product_fields
            ),
            default_specs=tuple(
                (name, default)
                for name, _, default in product_fields
                if default is not None
            ),
            docstring=ast.get_docstring(node),
            kw_only=cls._dataclass_keyword_bool(node, "kw_only"),
            line_count=(node.end_lineno or node.lineno) - node.lineno + 1,
        )


EnumMetadataTableCandidate = declare_record('EnumMetadataTableCandidate', [('table_name', 'str'), ('property_names', 'tuple[str, ...]'), ('case_count', 'int')], _bases=(ClassLineWitnessCandidate,))


TupleIndexSemanticOpacityCandidate = declare_record('TupleIndexSemanticOpacityCandidate', [('function_name', 'str'), ('index_expressions', 'tuple[str, ...]'), ('nested_index_count', 'int'), ('carrier_call_names', 'tuple[str, ...]')], _bases=(FunctionLineWitnessCandidate,))


DataclassNamespaceCliMirrorCandidate = declare_record('DataclassNamespaceCliMirrorCandidate', [('argument_spec_name', 'str'), ('field_names', 'tuple[str, ...]'), ('cli_field_names', 'tuple[str, ...]'), ('from_namespace_line', 'int'), ('argument_spec_file_path', 'str'), ('argument_spec_line', 'int')], _bases=(ClassLineWitnessCandidate,))


MethodFamilyLineCompressionSurface = declare_record('MethodFamilyLineCompressionSurface', [('line_numbers', 'tuple[int, ...]'), ('line_count', 'int'), ('compression_certificate', 'CompressionCertificate')], _bases=(LineWitnessCandidate,))


@dataclass(frozen=True)
class FieldFamilyCompressionSurface(MethodFamilyLineCompressionSurface):
    field_names: tuple[str, ...]


SchemaAccessorFamilyCandidate = declare_record('SchemaAccessorFamilyCandidate', [('enum_name', 'str'), ('method_names', 'tuple[str, ...]'), ('requirement_modes', 'tuple[str, ...]'), ('coercion_kinds', 'tuple[str, ...]'), ('evidence_locations', 'ClassVar[ZippedSourceLocationEvidenceProperty]', ZippedSourceLocationEvidenceProperty('line_numbers', 'method_names'))], _bases=(FieldFamilyCompressionSurface, ClassLineWitnessCandidate))


ClassFamilyWitnessCarrier = declare_record('ClassFamilyWitnessCarrier', [('base_name', 'str'), ('class_names', 'tuple[str, ...]'), ('file_paths', 'tuple[str, ...]')])


MethodFamilyLatticeMetricsCarrier = declare_record('MethodFamilyLatticeMetricsCarrier', [('lattice_node_count', 'int'), ('lattice_edge_count', 'int')])


MethodFamilyRelationSpecCarrier = declare_record('MethodFamilyRelationSpecCarrier', [('strict_subset_family_specs', 'tuple[str, ...]'), ('partial_overlap_family_specs', 'tuple[str, ...]')])


MethodFamilySharedResidueCarrier = declare_record('MethodFamilySharedResidueCarrier', [('shared_statement_count', 'int'), ('residue_declaration_count', 'int'), ('leaf_residue_names', 'tuple[str, ...]')])


MethodFamilyResidueEvidenceCarrier = declare_record('MethodFamilyResidueEvidenceCarrier', [('shared_to_residue_ratio', 'float')], _bases=(MethodFamilySharedResidueCarrier, ResidueHookNamesCarrier))


ClassFamilyCompressionSurface = declare_record('ClassFamilyCompressionSurface', _bases=(MethodFamilyLineCompressionSurface, ClassFamilyWitnessCarrier))


MethodFamilyEvidenceSurface = declare_record('MethodFamilyEvidenceSurface', [('method_names', 'tuple[str, ...]'), ('method_symbols', 'tuple[str, ...]'), ('evidence_locations', 'ClassVar[MultiFileZippedSourceLocationEvidenceProperty]', MultiFileZippedSourceLocationEvidenceProperty(file_paths_attribute_name=_FILE_PATHS_ATTRIBUTE, line_numbers_attribute_name=_LINE_NUMBERS_ATTRIBUTE, symbol_names_attribute_name=_METHOD_SYMBOLS_ATTRIBUTE))], _bases=(ClassFamilyCompressionSurface,))


MethodFamilyAggregateEvidenceSurface = declare_record('MethodFamilyAggregateEvidenceSurface', _bases=(MethodFamilyEvidenceSurface, MethodFamilyLatticeMetricsCarrier, MethodFamilyRelationSpecCarrier, MethodFamilySharedResidueCarrier))


SemanticOverlapMethodCandidate = declare_record('SemanticOverlapMethodCandidate', [('method_name', 'str'), ('varying_coordinate_count', 'int'), ('family_method_names', 'tuple[str, ...]'), ('evidence_locations', 'ClassVar[MultiFileZippedSourceLocationEvidenceProperty]', MultiFileZippedSourceLocationEvidenceProperty(file_paths_attribute_name=_FILE_PATHS_ATTRIBUTE, line_numbers_attribute_name=_LINE_NUMBERS_ATTRIBUTE, symbol_names_attribute_name=_CLASS_NAMES_ATTRIBUTE))], _bases=(ClassFamilyCompressionSurface, MethodFamilyRelationSpecCarrier, MethodFamilyLatticeMetricsCarrier, MethodFamilyResidueEvidenceCarrier))


SemanticOverlapMethodFamilyCandidate = declare_record('SemanticOverlapMethodFamilyCandidate', _bases=(MethodFamilyAggregateEvidenceSurface, MethodFamilyResidueEvidenceCarrier))


OverlappingInheritanceFamiliesCandidate = declare_record('OverlappingInheritanceFamiliesCandidate', [('family_specs', 'tuple[str, ...]')], _bases=(MethodFamilyAggregateEvidenceSurface,))


@dataclass(frozen=True)
class SemanticOverlapResidueAxisCandidate(
    MethodFamilyEvidenceSurface,
):
    residue_kinds: tuple[CompactMethodSemanticCoordinateKind, ...]
    residue_site_count: int

    @property
    def residue_kind_names(self) -> tuple[str, ...]:
        return tuple(residue_kind.value for residue_kind in self.residue_kinds)


ManualFiberTagCandidate = declare_record('ManualFiberTagCandidate', [('init_line', 'int'), ('method_name', 'str'), ('tag_name', 'str'), ('assigned_field_names', 'tuple[str, ...]')], _bases=(WitnessCarrierCandidate,), namespace={'method_line': AliasProperty[int]('line'), 'case_names': AliasProperty[tuple[str, ...]]('name_family')})


StructuralConfusabilityCandidate = declare_record('StructuralConfusabilityCandidate', [('parameter_name', 'str'), ('observed_method_names', 'tuple[str, ...]')], _bases=(WitnessCarrierCandidate, NameFamilyClassNamesMixin, SubjectNameFunctionNameMixin))


WitnessCarrierClassCandidate = declare_record('WitnessCarrierClassCandidate', [('base_names', 'tuple[str, ...]'), ('family_tokens', 'tuple[str, ...]'), ('normalized_roles', 'tuple[SemanticFieldRole, ...]'), ('normalized_role_fields', 'NormalizedRoleFieldMap')], _bases=(WitnessCarrierCandidate,), namespace={'field_names': AliasProperty[tuple[str, ...]]('name_family')})


@dataclass(frozen=True)
class WitnessCarrierFamilyCandidate(ClassLineNumbersGroup):
    shared_role_names: tuple[SemanticFieldRole, ...]
    role_field_names: tuple[tuple[SemanticFieldRole, tuple[str, ...]], ...]

    @property
    def summary_text(self) -> str:
        role_summary = "; ".join(
            f"{role.require_mixin_name()} for {field_names}"
            for role, field_names in self.role_field_names
        )
        shared_role_names = tuple(role.value for role in self.shared_role_names)
        return (
            f"Frozen carrier classes {', '.join(self.class_names)} repeat semantic roles "
            f"{shared_role_names} under renamed fields; establish one nominal carrier root "
            f"and compose {role_summary} through MRO."
        )

    @property
    def candidate_evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            SourceLocation(self.file_path, line, class_name)
            for class_name, line in zip(
                self.class_names,
                self.line_numbers,
                strict=True,
            )
        )

    @property
    def finding_metrics(self) -> WitnessCarrierMetrics:
        return WitnessCarrierMetrics(
            class_count=len(self.class_names),
            shared_role_count=len(self.shared_role_names),
            class_names=self.class_names,
            shared_role_names=tuple(role.value for role in self.shared_role_names),
        )


class ShallowMethodVisitor(FunctionDefVisitorMixin, ast.NodeVisitor):
    """Walk top-level statements and route sync/async function definitions through `_visit_function`."""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Module(self, node: ast.Module) -> None:
        for stmt in node.body:
            self.visit(stmt)

    def _visit_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        return

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)


class CallAttributeProbe(ast.NodeVisitor):
    """Extract `(receiver, attr)` from an `ast.Attribute` call target without AST type tests."""

    def __init__(self) -> None:
        self.receiver: ast.expr | None = None
        self.attr = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receiver = node.value
        self.attr = node.attr


__all__ = tuple(name for name in globals() if not name.startswith("__"))
