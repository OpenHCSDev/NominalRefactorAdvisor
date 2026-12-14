"""Runtime and wrapper detector implementations.

This module groups detector classes around builder duplication, runtime
selection, wrapper surfaces, and dynamic dispatch residue.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from enum import StrEnum
from functools import lru_cache
from typing import Generic, TypeAlias, TypeVar, cast

from tree_sitter import Node

from nominal_refactor_advisor.ast_field_decoders import exception_types, import_modules
from nominal_refactor_advisor.builtin_calls import (
    BuiltinCall,
    BuiltinCallName,
)
from nominal_refactor_advisor.detectors._regex_bundle import (
    RepeatedLocalRegexBundleDetector,
)

from nominal_refactor_advisor.class_syntax_facets import CompactExactTypeGuard
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.foreign_family import (
    AssignmentStatement,
    ForeignFamily,
)
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    CollectedFamilyDemand,
    LITERAL_DISPATCH_CASE_MATCHER,
    ParsedModule,
    ParsedModuleSet,
    suspend_cyclic_gc,
    SourceModule,
    collect_family_items,
    walk_function_body_nodes,
)
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactIndexedClass,
    CompactModuleClassHeader,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    CompactRepositoryPublicExposureIndex,
    LatentRosterMatch,
    LatentRosterObservation,
    build_compact_class_family_index,
)
from nominal_refactor_advisor.exact_method_authority import (
    ParallelMirroredLeafFamilyComponent,
    ParallelMirroredLeafFamilyComponentBuilder,
)
from nominal_refactor_advisor.enum_keyed_query import (
    EnumKeyedDerivedMapFacadeComponent,
    EnumKeyedDerivedMapFacadeModuleProjection,
    EnumKeyedDerivedMapFacadeModuleProjectionFamily,
)
from nominal_refactor_advisor.codemod_foreign_adapter_source import (
    ForeignAdapterBindChainModuleFamily,
)
from nominal_refactor_advisor.codemod_static_projection_source import (
    StaticProjectionCallModuleFamily,
)
from nominal_refactor_advisor.codemod_foreign_family_recipe import (
    ForeignFamilySiteFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.codemod_foreign_family_source import (
    ForeignFamilyFilterModuleFamily,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    SemanticMirrorFindingRecipeEvaluator,
    SourceDesignLeadRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.latent_roster import (
    concrete_descendants_of,
    is_effectively_abstract_class,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.installed_owners import RegistrationOwners
from nominal_refactor_advisor.owner_candidates import OwnerCandidate, ranked
from nominal_refactor_advisor.models import (
    ConstructorOwnedMappingMetrics,
    HierarchyCandidateMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.observation_shapes import (
    ForeignFamilySiteModule,
    ForeignFamilySiteShape,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.autoregister import (
    ManualClassRegistrationFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.dispatch_polymorphism import (
    LiteralDispatchLeadRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.hand_rolled_registration import (
    HandRolledRegistrationFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.registration_facets import CompactManualSubclassRosterRoot
from nominal_refactor_advisor.semantic_identity import (
    InheritanceIdentityAttributeProjection,
    SemanticIdentifierTokenProjection,
    SemanticRoleIdentityToken,
)
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.type_keyed_behavior import (
    TypeKeyedBehaviorProjectionComponent,
    TypeKeyedBehaviorProjectionComponentBuilder,
)
from abc import ABC
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.ast_tools import (
    _builder_call_shape,
    statements_without_docstring,
)
from nominal_refactor_advisor.models import (
    DispatchCountMetrics,
    MappingMetrics,
    RegistrationMetrics,
)
from nominal_refactor_advisor.observation_families import (
    NumericLiteralDispatchObservationFamily,
    RegistrationShapeFamily,
)
from nominal_refactor_advisor.observation_shapes import (
    BuilderCallShape,
    LiteralDispatchObservation,
    RegistrationShape,
)
from nominal_refactor_advisor.detectors._base import (
    ModuleBuilderCallShapes,
    _module_builder_call_shapes,
    CANDIDATE_COLLECTION_AUTHORITY,
    certified_spec,
    CompactClassIndexMultiProjectionDetector,
    CompactClassProjectionContextCandidateDetector,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    CompactContextCandidateDetector,
    CompactModuleProjectionDetectorMixin,
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    ConcreteConfigFieldProbeCandidate,
    FocusedCompactScopeContext,
    ConfiguredModuleCollectorCandidateDetector,
    DetectorConfig,
    finding_spec_template,
    FlattenedModuleCollectorCandidateDetector,
    high_confidence_spec,
    IssueDetector,
    LatentImplementationRosterCandidate,
    LineWitnessCandidate,
    ManualConcreteSubclassRosterCandidate,
    ModuleCollectorCandidateDetector,
    PerModuleIssueDetector,
    PredicateSelectedConcreteFamilyCandidate,
    RequireAnyTargetProjectionMixin,
    SemanticMirrorIssueDetector,
    SsotAuthorityBoundaryDetector,
)
from nominal_refactor_advisor.detectors._helpers import (
    _concrete_config_field_probe_candidates,
    _guarded_wrapper_spec_pairs,
)
from nominal_refactor_advisor.detectors._substrate_support import _constant_string
from nominal_refactor_advisor.detectors._base import high_confidence_certified_spec
from nominal_refactor_advisor.codemod import ForeignFamilyRoutingConcept
from nominal_refactor_advisor.refactors.function_operations import RouteForeignFamilyFilterOperation
from nominal_refactor_advisor.refactors.function_operations import FoldAdapterBindChainOperation
from nominal_refactor_advisor.codemod import ForeignAdapterBindChainConcept
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.function_operations import ProjectStaticCallsToAdapterOperation
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod import StaticProjectionAdapterConcept
from nominal_refactor_advisor.observation_shapes import StaticProjectionSiteShape
from nominal_refactor_advisor.refactors.dispatch_polymorphism import LiteralDispatchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.finding_recipes import DescentFindingRecipeSynthesizer
from nominal_refactor_advisor.descent import KeyedMirror
from nominal_refactor_advisor.refactors.class_member_authority import FactorParallelMirroredLeafFamilyOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactors.projection_descent import TypedMirror
from nominal_refactor_advisor.refactors.latent_roster import DeriveLatentImplementationRosterOperation
from nominal_refactor_advisor.refactor_concepts import LatentImplementationRosterConcept
from nominal_refactor_advisor.refactors.latent_roster import LatentRosterDerivationProof
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.source_index import AstTargetDigest
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.refactor_concepts import ConstructorKwargCollapseConcept
from nominal_refactor_advisor.codemod_runtime import DelegatedRecipeDeclaration
from nominal_refactor_advisor.refactors.repeated_builder import DeriveRepeatedBuilderAuthorityOperation
from nominal_refactor_advisor.codemod_runtime import ExecutableRecipeEvaluation
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.repeated_builder import RepeatedBuilderAuthorityRecipeParts
from nominal_refactor_advisor.codemod_paths import SourcePathResolutionAuthority


class LiteralDispatchFindingFactory:
    def finding(
        self,
        detector: PerModuleIssueDetector,
        module: ParsedModule,
        observation: LiteralDispatchObservation,
        *,
        case_summary_label: str,
        relation_case_label: str,
    ) -> RefactorFinding:
        return detector.build_finding(
            f"{module.path} dispatches on `{observation.dispatch_axis_expression}` through {case_summary_label} {observation.literal_cases}.",
            (
                SourceLocation(
                    observation.file_path, observation.line, observation.symbol
                ),
            ),
            relation_context=(
                f"same observed axis `{observation.dispatch_axis_expression}` is split across {relation_case_label} {observation.literal_cases}"
            ),
            metrics=DispatchCountMetrics.from_literal_family(
                observation.dispatch_axis_expression,
                observation.literal_cases,
            ),
        )

    def findings(
        self,
        detector: PerModuleIssueDetector,
        module: ParsedModule,
        config: DetectorConfig,
        observation_family: type[object],
        *,
        case_summary_label: str,
        relation_case_label: str,
    ) -> list[RefactorFinding]:
        observations: tuple[LiteralDispatchObservation, ...] = (
            CANDIDATE_COLLECTION_AUTHORITY.typed_family_items(
                module,
                observation_family,
                LiteralDispatchObservation,
            )
        )
        return [
            self.finding(
                detector,
                module,
                observation,
                case_summary_label=case_summary_label,
                relation_case_label=relation_case_label,
            )
            for observation in observations
            if len(observation.literal_cases) >= config.min_string_cases
        ]


LITERAL_DISPATCH_FINDING_FACTORY = LiteralDispatchFindingFactory()


_FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS = frozenset(
    {
        "artifact",
        "default",
        "formal",
        "kernel",
        "lean",
        "manifest",
        "policy",
        "profile",
        "schema",
        "theorem",
    }
)
_FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS = 3
_FORMAL_BOUNDARY_STRING_ID_TOKENS = frozenset(
    (
        *SemanticRoleIdentityToken.pluralized_string_identifier_values(),
        "field",
        "fields",
        "source",
        "sources",
    )
)


@dataclass(frozen=True)
class FormalBoundaryStringRegistryConstant:
    target_name: str
    value: str
    line: int


class FormalBoundaryStringRegistryAuthority:
    @classmethod
    def module_constants(
        cls,
        module: ParsedModule,
    ) -> tuple[FormalBoundaryStringRegistryConstant, ...]:
        statements = tuple(
            statement
            for statement in module.module.body
            if isinstance(statement, (ast.Assign, ast.AnnAssign))
        )
        constants = cls.constants_from_statements(statements)
        if not constants:
            return ()
        calls = tuple(
            node
            for node in ast.walk(module.module)
            if isinstance(node, ast.Call) and cls.is_registry_call(node)
        )
        if not cls.has_formal_boundary_consumer(calls, constants):
            return ()
        return constants

    @classmethod
    def constants_from_statements(
        cls,
        statements: Sequence[ast.stmt],
    ) -> tuple[FormalBoundaryStringRegistryConstant, ...]:
        constants: list[FormalBoundaryStringRegistryConstant] = []
        for statement in statements:
            assignment_targets: tuple[ast.AST, ...]
            assignment_value: ast.AST | None
            assignment_statement = AssignmentStatement.decoded(statement)
            if assignment_statement is None:
                continue
            assignment_targets = assignment_statement.targets
            assignment_value = assignment_statement.value
            if assignment_value is None:
                continue
            value = _constant_string(assignment_value)
            if value is None:
                continue
            for target in assignment_targets:
                for target_name in cls.target_names(target):
                    if cls.is_registry_constant(target_name, value):
                        constants.append(
                            FormalBoundaryStringRegistryConstant(
                                target_name=target_name,
                                value=value,
                                line=statement.lineno,
                            )
                        )
        return tuple(constants)

    @classmethod
    def has_formal_boundary_consumer(
        cls,
        calls: Sequence[ast.Call],
        constants: tuple[FormalBoundaryStringRegistryConstant, ...],
    ) -> bool:
        constant_names = frozenset(constant.target_name for constant in constants)
        if not constant_names:
            return False
        return any(cls.call_consumes_constant(node, constant_names) for node in calls)

    @staticmethod
    def is_registry_call(node: ast.Call) -> bool:
        call_name = ast.unparse(node.func).lower()
        return any(
            token in call_name
            for token in _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS
        )

    @staticmethod
    def target_names(target: ast.AST) -> tuple[str, ...]:
        if isinstance(target, ast.Name):
            return (target.id,)
        if isinstance(target, (ast.Tuple, ast.List)):
            return tuple(
                element.id for element in target.elts if isinstance(element, ast.Name)
            )
        return ()

    @staticmethod
    def is_registry_constant(target_name: str, value: str) -> bool:
        boundary_tokens = frozenset(
            (
                *SemanticIdentifierTokenProjection.project(target_name),
                *SemanticIdentifierTokenProjection.project(value),
            )
        )
        return bool(
            boundary_tokens & _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS
        ) and bool(boundary_tokens & _FORMAL_BOUNDARY_STRING_ID_TOKENS)

    @staticmethod
    def call_consumes_constant(
        node: ast.Call,
        constant_names: frozenset[str],
    ) -> bool:
        return any(
            isinstance(child, ast.Name) and child.id in constant_names
            for child in ast.walk(node)
        )

    @classmethod
    def source_constants(
        cls,
        source_module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
    ) -> list[FormalBoundaryPythonStringConstant] | None:
        """Collect formal-boundary constants without materializing a module AST."""

        if not syntax_index.is_complete:
            return None
        try:
            statements = tuple(
                syntax_index.statement_for(node)
                for node in syntax_index.top_level_assignment_statements()
                if cls.native_assignment_may_declare_constant(syntax_index, node)
            )
            constants = cls.constants_from_statements(statements)
            if not constants:
                return []
            constant_names = frozenset(constant.target_name for constant in constants)
            calls: list[ast.Call] = []
            for call_node in sorted(
                syntax_index.common_captures().calls,
                key=lambda node: (node.start_byte, -node.end_byte),
            ):
                function = call_node.child_by_field_name("function")
                if function is None:
                    continue
                function_source = (
                    syntax_index.source_for(function).decode("utf-8").lower()
                )
                if not any(
                    token in function_source
                    for token in _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS
                ):
                    continue
                expression = syntax_index.expression_for(call_node)
                if not isinstance(expression, ast.Call):
                    return None
                if cls.is_registry_call(expression) and cls.call_consumes_constant(
                    expression,
                    constant_names,
                ):
                    calls.append(expression)
                    break
            if not cls.has_formal_boundary_consumer(calls, constants):
                return []
            return [
                FormalBoundaryPythonStringConstant(
                    file_path=source_module.file_path,
                    target_name=constant.target_name,
                    value=constant.value,
                    line=constant.line,
                )
                for constant in constants
            ]
        except (SyntaxError, UnicodeDecodeError, ValueError, TypeError):
            return None

    @staticmethod
    def native_assignment_may_declare_constant(
        syntax_index: NativePythonSyntaxIndex,
        statement: Node,
    ) -> bool:
        statement_source = syntax_index.source_for(statement).decode("utf-8")
        lowered_source = statement_source.lower()
        return (
            bool(statement_source)
            and any(
                token in lowered_source
                for token in _FORMAL_BOUNDARY_LITERAL_REGISTRY_CALL_TOKENS
            )
            and any(
                token in lowered_source for token in _FORMAL_BOUNDARY_STRING_ID_TOKENS
            )
        )


_FORMAL_BOUNDARY_EXTERNAL_FILE_SUFFIXES = frozenset(
    {".json", ".lean", ".toml", ".yaml", ".yml"}
)
_FORMAL_BOUNDARY_EXTERNAL_PATH_HINT_TOKENS = frozenset(
    {
        "artifact",
        "bundle",
        "formal",
        "kernel",
        "lean",
        "manifest",
        "policy",
        "profile",
        "schema",
        "theorem",
    }
)
_FORMAL_BOUNDARY_EXTERNAL_IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".pytest-tmp",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "benchmark_results",
        "build",
        "diagnostics",
        "dist",
        "htmlcov",
        "node_modules",
        "site-packages",
        "venv",
    }
)
_FORMAL_BOUNDARY_EXTERNAL_MAX_BYTES = 32 * 1024 * 1024
_FORMAL_BOUNDARY_EXTERNAL_MAX_FILES = 256


@dataclass(frozen=True)
class FormalBoundaryExternalStringSite(FormalBoundaryStringRegistryConstant):
    path: Path


@dataclass(frozen=True)
class FormalBoundaryPythonStringConstant(FormalBoundaryStringRegistryConstant):
    file_path: str


class FormalBoundaryPythonStringConstantFamily(
    CollectedFamily[FormalBoundaryPythonStringConstant]
):
    """Persist compact Python-side formal-boundary constant facts."""

    item_type = FormalBoundaryPythonStringConstant
    report_presence_predicate = staticmethod(lambda items, config: bool(items))
    source_collector = staticmethod(
        FormalBoundaryStringRegistryAuthority.source_constants
    )

    @classmethod
    def collect(
        cls,
        parsed_module: ParsedModule,
    ) -> list[FormalBoundaryPythonStringConstant]:
        del cls
        return [
            FormalBoundaryPythonStringConstant(
                file_path=parsed_module.file_path,
                target_name=constant.target_name,
                value=constant.value,
                line=constant.line,
            )
            for constant in FormalBoundaryStringRegistryAuthority.module_constants(
                parsed_module
            )
        ]


FormalBoundaryStringConstantRecord: TypeAlias = FormalBoundaryPythonStringConstant
FormalBoundaryStringConstantRecords: TypeAlias = tuple[
    FormalBoundaryStringConstantRecord,
    ...,
]
FormalBoundaryStringConstantsByValue: TypeAlias = dict[
    str,
    list[FormalBoundaryStringConstantRecord],
]
FormalBoundaryExternalSitesByValue: TypeAlias = dict[
    str,
    list[FormalBoundaryExternalStringSite],
]


def _module_formal_boundary_string_constants(
    modules: ParsedModuleSet,
) -> FormalBoundaryStringConstantRecords:
    return tuple(
        constant
        for module in modules
        for constant in collect_family_items(
            module,
            FormalBoundaryPythonStringConstantFamily,
        )
    )


def _formal_boundary_python_constants_by_value(
    constants: FormalBoundaryStringConstantRecords,
) -> FormalBoundaryStringConstantsByValue:
    grouped: FormalBoundaryStringConstantsByValue = defaultdict(list)
    for constant in constants:
        grouped[constant.value].append(constant)
    return grouped


def _formal_boundary_nearest_repository_root(path: Path) -> Path:
    current = path if path.is_dir() else path.parent
    fallback_root = current.parent if current.parent != current else current
    temp_root = Path(tempfile.gettempdir()).resolve()
    for candidate in (current, *current.parents):
        if candidate.resolve() == temp_root:
            continue
        if (candidate / ".git").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return fallback_root


def _formal_boundary_scan_root_for_paths(file_paths: Sequence[str]) -> Path | None:
    if not file_paths:
        return None
    resolved_paths = tuple(str(Path(path).resolve()) for path in file_paths)
    common_path = Path(os.path.commonpath(resolved_paths))
    if common_path.is_file():
        common_path = common_path.parent
    return _formal_boundary_nearest_repository_root(common_path)


def _formal_boundary_external_path_has_authority_hint(path: Path) -> bool:
    path_tokens = frozenset(
        token
        for part in path.with_suffix("").parts
        for token in SemanticIdentifierTokenProjection.project(part)
    )
    return bool(path_tokens & _FORMAL_BOUNDARY_EXTERNAL_PATH_HINT_TOKENS)


def _formal_boundary_external_file_paths(root: Path) -> tuple[Path, ...]:
    paths: list[Path] = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            (
                dirname
                for dirname in dirnames
                if dirname not in _FORMAL_BOUNDARY_EXTERNAL_IGNORED_DIR_NAMES
                and not dirname.startswith(".")
                and not dirname.startswith("benchmark_results")
                and not dirname.endswith((".egg-info", ".dist-info"))
            )
        )
        directory_path = Path(directory)
        for filename in sorted(filenames):
            path = directory_path / filename
            if path.suffix not in _FORMAL_BOUNDARY_EXTERNAL_FILE_SUFFIXES:
                continue
            if not _formal_boundary_external_path_has_authority_hint(path):
                continue
            try:
                if path.stat().st_size > _FORMAL_BOUNDARY_EXTERNAL_MAX_BYTES:
                    continue
            except OSError:
                continue
            paths.append(path)
            if len(paths) >= _FORMAL_BOUNDARY_EXTERNAL_MAX_FILES:
                return tuple(paths)
    return tuple(paths)


def _formal_boundary_external_string_sites(
    path: Path,
    values: tuple[str, ...],
) -> tuple[FormalBoundaryExternalStringSite, ...]:
    if not values:
        return ()
    ordered_values = tuple(sorted(values, key=lambda value: (-len(value), value)))
    pattern = re.compile("|".join(re.escape(value) for value in ordered_values))
    sites: list[FormalBoundaryExternalStringSite] = []
    try:
        with path.open(encoding="utf-8", errors="ignore") as source:
            for line_number, line in enumerate(source, start=1):
                for match in pattern.finditer(line):
                    sites.append(
                        FormalBoundaryExternalStringSite(
                            target_name=match.group(0),
                            value=match.group(0),
                            line=line_number,
                            path=path,
                        )
                    )
    except OSError:
        return ()
    return tuple(sites)


def _formal_boundary_external_sites_by_value(
    path: Path,
    values: tuple[str, ...],
) -> FormalBoundaryExternalSitesByValue:
    grouped: FormalBoundaryExternalSitesByValue = defaultdict(list)
    for site in _formal_boundary_external_string_sites(path, values):
        grouped[site.value].append(site)
    return grouped


def _formal_boundary_python_evidence_for_values(
    constants_by_value: FormalBoundaryStringConstantsByValue,
    values: tuple[str, ...],
) -> tuple[SourceLocation, ...]:
    evidence: list[SourceLocation] = []
    for value in values:
        constant = constants_by_value[value][0]
        evidence.append(
            SourceLocation(constant.file_path, constant.line, constant.target_name)
        )
    return tuple(evidence)


def _formal_boundary_external_evidence_for_values(
    sites_by_value: FormalBoundaryExternalSitesByValue,
    values: tuple[str, ...],
) -> tuple[SourceLocation, ...]:
    evidence: list[SourceLocation] = []
    for value in values:
        site = sites_by_value[value][0]
        evidence.append(SourceLocation(str(site.path), site.line, value))
    return tuple(evidence)


class FormalBoundaryExternalStringRegistryMirrorAuthority:
    @classmethod
    def findings(
        cls,
        detector: IssueDetector,
        modules: ParsedModuleSet,
    ) -> list[RefactorFinding]:
        constants = _module_formal_boundary_string_constants(modules)
        return cls.findings_from_constants(detector, constants)

    @classmethod
    def findings_from_constants(
        cls,
        detector: IssueDetector,
        constants: FormalBoundaryStringConstantRecords,
    ) -> list[RefactorFinding]:
        if len(constants) < _FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS:
            return []
        root = _formal_boundary_scan_root_for_paths(
            tuple(constant.file_path for constant in constants)
        )
        if root is None:
            return []
        external_paths = _formal_boundary_external_file_paths(root)
        if not external_paths:
            return []
        constants_by_value = _formal_boundary_python_constants_by_value(constants)
        values = tuple(sorted(constants_by_value))
        return [
            finding
            for path in external_paths
            if (
                finding := cls.finding_for_external_path(
                    detector,
                    constants_by_value,
                    values,
                    path,
                )
            )
            is not None
        ]

    @staticmethod
    def finding_for_external_path(
        detector: IssueDetector,
        constants_by_value: FormalBoundaryStringConstantsByValue,
        values: tuple[str, ...],
        path: Path,
    ) -> RefactorFinding | None:
        sites_by_value = _formal_boundary_external_sites_by_value(path, values)
        shared_values = tuple(sorted(set(sites_by_value) & set(constants_by_value)))
        if len(shared_values) < _FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS:
            return None
        projection_evidence = _formal_boundary_python_evidence_for_values(
            constants_by_value,
            shared_values[:6],
        )
        authority_evidence = _formal_boundary_external_evidence_for_values(
            sites_by_value,
            shared_values[:6],
        )
        return detector.build_finding(
            FormalBoundaryExternalStringRegistryMirrorAuthority.summary(
                path,
                shared_values,
            ),
            projection_evidence + authority_evidence,
            projection_evidence=projection_evidence[0],
            authority_evidence=authority_evidence[0],
            metrics=MappingMetrics.from_field_names(
                mapping_site_count=2,
                field_names=shared_values,
                mapping_name="formal_boundary_external_string_registry",
                source_name=str(path),
            ),
        )

    @staticmethod
    def summary(path: Path, shared_values: tuple[str, ...]) -> str:
        preview_values = ", ".join(shared_values[:6])
        return (
            f"`{path}` and Python runtime code mirror "
            f"{len(shared_values)} formal-boundary string ids ({preview_values})."
        )


class FormalBoundaryExternalStringRegistryMirrorDetector(
    RequireAnyTargetProjectionMixin,
    CompactModuleProjectionDetectorMixin[FormalBoundaryPythonStringConstant],
    SemanticMirrorIssueDetector,
    SemanticMirrorFindingRecipeEvaluator,
):
    module_projection_family = FormalBoundaryPythonStringConstantFamily
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(
        PatternId.AUTHORITATIVE_SCHEMA,
        "Formal-boundary string registries should not be mirrored across sources",
        "When Python runtime modules and external Lean/formal policy artifacts declare the same proof-relevant string ids, the runtime has a second source of truth. The Python side should consume a generated/typed authority derived from the formal artifact instead of copying the registry values.",
        "formal-boundary string ids have one generated authority shared by runtime and formal artifacts",
        "Python and external formal artifacts mirror the same string-id registry",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.KEYWORD_MAPPING,
            ObservationTag.BUILDER_CALL,
            ObservationTag.DATAFLOW_ROOT,
        ),
    )

    def _findings_from_compact_projections(
        self,
        projections: Sequence[FormalBoundaryPythonStringConstant],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return (
            FormalBoundaryExternalStringRegistryMirrorAuthority.findings_from_constants(
                self,
                projections,
            )
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_constants = tuple(
            constant
            for module in modules
            if includes_path(module.path)
            for constant in collect_family_items(
                module, FormalBoundaryPythonStringConstantFamily
            )
        )
        if not target_constants:
            return []
        root = _formal_boundary_scan_root_for_paths(
            tuple(module.file_path for module in modules)
        )
        if root is None:
            return []
        external_paths = _formal_boundary_external_file_paths(root)
        if not external_paths:
            return []
        target_values = tuple(sorted({constant.value for constant in target_constants}))
        matching_external = tuple(
            path
            for path in external_paths
            if _formal_boundary_external_string_sites(path, target_values)
        )
        if not matching_external:
            return []
        all_constants = _module_formal_boundary_string_constants(modules)
        if len(all_constants) < _FORMAL_BOUNDARY_LITERAL_REGISTRY_MIN_FIELDS:
            return []
        constants_by_value = _formal_boundary_python_constants_by_value(all_constants)
        values = tuple(sorted(constants_by_value))
        findings = [
            finding
            for path in matching_external
            if (
                finding := FormalBoundaryExternalStringRegistryMirrorAuthority.finding_for_external_path(
                    self,
                    constants_by_value,
                    values,
                    path,
                )
            )
            is not None
            and any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]
        return self._normalize_findings(findings, config)


_GENERATED_BOUNDARY_TOKENS = frozenset({"autogen", "autogenerated", "generated"})


@dataclass(frozen=True)
class GeneratedBoundarySemanticConstantSite(FormalBoundaryPythonStringConstant):
    generated_boundary: bool

    @property
    def key(self) -> tuple[str, str]:
        return self.target_name, self.value

    def source_location(self) -> SourceLocation:
        return SourceLocation(self.file_path, self.line, self.target_name)


class GeneratedBoundarySemanticConstantAuthority:
    @classmethod
    def source_sites(
        cls,
        source_module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
    ) -> list[GeneratedBoundarySemanticConstantSite] | None:
        """Collect top-level semantic constants without materializing an AST."""

        if not syntax_index.is_complete:
            return None
        try:
            statements = tuple(
                syntax_index.statement_for(node)
                for node in syntax_index.top_level_assignment_statements()
                if cls.native_assignment_may_declare_constant(syntax_index, node)
            )
            return list(
                cls.sites_from_statements(
                    source_module.file_path,
                    statements,
                    cls.source_is_generated_boundary(
                        source_module.module_name,
                        source_module.path,
                        source_module.source,
                    ),
                )
            )
        except (SyntaxError, UnicodeDecodeError, ValueError, TypeError):
            return None

    @classmethod
    def native_assignment_may_declare_constant(
        cls,
        syntax_index: NativePythonSyntaxIndex,
        statement: Node,
    ) -> bool:
        """Return whether native syntax can contain an owned constant site."""

        pending = list(statement.named_children)
        while pending:
            node = pending.pop()
            if node.type == "assignment":
                target = node.child_by_field_name("left")
                if target is not None and target.type == "identifier":
                    name = syntax_index.source_for(target).decode("utf-8")
                    if cls.is_semantic_constant_name(name):
                        return True
            pending.extend(node.named_children)
        return False

    @classmethod
    def findings(
        cls,
        detector: IssueDetector,
        modules: ParsedModuleSet,
    ) -> list[RefactorFinding]:
        sites = tuple(
            site
            for module in modules
            for site in collect_family_items(
                module,
                GeneratedBoundarySemanticConstantSiteFamily,
            )
        )
        return cls.findings_from_sites(detector, sites)

    @classmethod
    def findings_from_sites(
        cls,
        detector: IssueDetector,
        sites: Sequence[GeneratedBoundarySemanticConstantSite],
    ) -> list[RefactorFinding]:
        keys = tuple(sorted({site.key for site in sites}))
        return [
            finding
            for key in keys
            if (finding := cls.finding_for_key(detector, key, sites)) is not None
        ]

    @classmethod
    def module_sites(
        cls,
        module: ParsedModule,
    ) -> tuple[GeneratedBoundarySemanticConstantSite, ...]:
        generated_boundary = cls.module_is_generated_boundary(module)
        return cls.sites_from_statements(
            module.file_path,
            module.module.body,
            generated_boundary,
        )

    @classmethod
    def sites_from_statements(
        cls,
        file_path: str,
        statements: Sequence[ast.stmt],
        generated_boundary: bool,
    ) -> tuple[GeneratedBoundarySemanticConstantSite, ...]:
        sites: list[GeneratedBoundarySemanticConstantSite] = []
        for statement in statements:
            assignment_targets: tuple[ast.AST, ...]
            assignment_value: ast.AST | None
            assignment_statement = AssignmentStatement.decoded(statement)
            if assignment_statement is None:
                continue
            assignment_targets = assignment_statement.targets
            assignment_value = assignment_statement.value
            if assignment_value is None:
                continue
            value = _constant_string(assignment_value)
            if value is None:
                continue
            for target in assignment_targets:
                if not isinstance(target, ast.Name):
                    continue
                if not cls.is_semantic_constant_name(target.id):
                    continue
                sites.append(
                    GeneratedBoundarySemanticConstantSite(
                        file_path=file_path,
                        target_name=target.id,
                        value=value,
                        line=statement.lineno,
                        generated_boundary=generated_boundary,
                    )
                )
        return tuple(sites)

    @staticmethod
    def is_semantic_constant_name(name: str) -> bool:
        return name.isupper() and "_" in name

    @classmethod
    def module_is_generated_boundary(cls, module: ParsedModule) -> bool:
        return cls.source_is_generated_boundary(
            module.module_name,
            module.path,
            module.source,
        )

    @staticmethod
    def source_is_generated_boundary(
        module_name: str,
        path: Path,
        source: str,
    ) -> bool:
        path_tokens = frozenset(
            token
            for part in (*module_name.split("."), path.stem)
            for token in SemanticIdentifierTokenProjection.project(part)
        )
        if path_tokens & _GENERATED_BOUNDARY_TOKENS:
            return True
        return any(
            line.lstrip().startswith("#")
            and bool(
                frozenset(SemanticIdentifierTokenProjection.project(line))
                & _GENERATED_BOUNDARY_TOKENS
            )
            for line in source.splitlines()[:8]
        )

    @staticmethod
    def finding_for_key(
        detector: IssueDetector,
        key: tuple[str, str],
        sites: Sequence[GeneratedBoundarySemanticConstantSite],
    ) -> RefactorFinding | None:
        matching_sites = tuple(site for site in sites if site.key == key)
        generated_sites = tuple(
            site for site in matching_sites if site.generated_boundary
        )
        runtime_sites = tuple(
            site for site in matching_sites if not site.generated_boundary
        )
        if not generated_sites or not runtime_sites:
            return None
        target_name, value = key
        authority_evidence = generated_sites[0].source_location()
        projection_evidence = runtime_sites[0].source_location()
        evidence = (
            authority_evidence,
            projection_evidence,
        )
        return detector.build_finding(
            (
                f"`{target_name}` mirrors generated semantic constant value "
                f"{value!r} across generated and non-generated Python modules."
            ),
            evidence,
            projection_evidence=projection_evidence,
            authority_evidence=authority_evidence,
            metrics=MappingMetrics.from_field_names(
                mapping_site_count=len(matching_sites),
                field_names=(target_name, value),
                mapping_name="generated_boundary_semantic_constant",
                source_name=target_name,
            ),
        )


class GeneratedBoundarySemanticConstantSiteFamily(
    CollectedFamily[GeneratedBoundarySemanticConstantSite]
):
    """Persist compact module facts used by the generated-boundary detector."""

    item_type = GeneratedBoundarySemanticConstantSite
    report_presence_predicate = staticmethod(lambda items, config: bool(items))
    source_collector = staticmethod(
        GeneratedBoundarySemanticConstantAuthority.source_sites
    )

    @classmethod
    def collect(
        cls,
        parsed_module: ParsedModule,
    ) -> list[GeneratedBoundarySemanticConstantSite]:
        del cls
        return list(
            GeneratedBoundarySemanticConstantAuthority.module_sites(parsed_module)
        )


class GeneratedBoundarySemanticConstantMirrorDetector(
    RequireAnyTargetProjectionMixin,
    CompactModuleProjectionDetectorMixin[GeneratedBoundarySemanticConstantSite],
    SemanticMirrorIssueDetector,
    SemanticMirrorFindingRecipeEvaluator,
):
    module_projection_family = GeneratedBoundarySemanticConstantSiteFamily
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(
        PatternId.AUTHORITATIVE_SCHEMA,
        "Generated semantic constants should not be mirrored in runtime code",
        "When generated and non-generated Python modules declare the same uppercase semantic constant with the same value, the generated artifact is no longer the only source of truth. Runtime code should depend on the generated nominal authority or catalog instead of copying the generated fact.",
        "generated semantic constants are read from one generated authority",
        "same semantic constant name and value is declared on both sides of the generated/runtime boundary",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.KEYWORD_MAPPING,
            ObservationTag.BUILDER_CALL,
            ObservationTag.DATAFLOW_ROOT,
        ),
    )

    def _findings_from_compact_projections(
        self,
        projections: Sequence[GeneratedBoundarySemanticConstantSite],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return GeneratedBoundarySemanticConstantAuthority.findings_from_sites(
            self,
            projections,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_sites = tuple(
            site
            for module in modules
            if includes_path(module.path)
            for site in collect_family_items(
                module, GeneratedBoundarySemanticConstantSiteFamily
            )
        )
        if not target_sites:
            return []
        target_keys = frozenset(site.key for site in target_sites)
        target_names = frozenset(site.target_name for site in target_sites)
        has_target_gen = any(site.generated_boundary for site in target_sites)
        if not has_target_gen and not any(
            GeneratedBoundarySemanticConstantAuthority.module_is_generated_boundary(
                module
            )
            for module in modules
        ):
            return []
        collected: list[GeneratedBoundarySemanticConstantSite] = []
        for module in modules:
            if not includes_path(module.path) and not any(
                name in module.source for name in target_names
            ):
                continue
            for site in collect_family_items(
                module, GeneratedBoundarySemanticConstantSiteFamily
            ):
                if site.key in target_keys:
                    collected.append(site)
        findings = [
            finding
            for finding in GeneratedBoundarySemanticConstantAuthority.findings_from_sites(
                self, collected
            )
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]
        return self._normalize_findings(findings, config)


@dataclass(frozen=True)
class RuntimeNamespaceBridgeSite:
    line: int
    symbol: str
    bridge_kind: RuntimeNamespaceBridgeKind


class RuntimeNamespaceBridgeKind(StrEnum):
    """Exact runtime namespace compatibility mechanisms witnessed in source."""

    RUNTIME_BRIDGE_IMPORT = "runtime_bridge_namespace import"
    GLOBALS_UPDATE = "globals update"
    RUNTIME_BRIDGE_GLOBALS_UPDATE = "runtime_bridge_namespace globals update"
    GUARDED_GLOBALS_DEFINITION = "guarded globals definition"


_RUNTIME_BRIDGE_NAMESPACE_NAME = "runtime_bridge_namespace"


def _runtime_namespace_bridge_source_may_match(source: str) -> bool:
    """Return whether source contains a symbol required by every bridge witness."""

    return BuiltinCallName.GLOBALS in source or _RUNTIME_BRIDGE_NAMESPACE_NAME in source


def _call_symbol(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _call_symbol(node.value)
        return f"{owner}.{node.attr}" if owner else node.attr
    return ""


def _is_globals_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and BuiltinCall.decoded(node).is_globals


def _is_runtime_bridge_namespace_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _call_symbol(node.func).endswith(
        _RUNTIME_BRIDGE_NAMESPACE_NAME
    )


def _runtime_namespace_bridge_kind_for_call(
    node: ast.Call,
) -> RuntimeNamespaceBridgeKind | None:
    if not (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "update"
        and _is_globals_call(node.func.value)
    ):
        return None
    if any(_is_runtime_bridge_namespace_call(argument) for argument in node.args):
        return RuntimeNamespaceBridgeKind.RUNTIME_BRIDGE_GLOBALS_UPDATE
    if (
        len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Name | ast.Attribute)
    ):
        return RuntimeNamespaceBridgeKind.GLOBALS_UPDATE
    return None


def _globals_guard_symbol(node: ast.If) -> str | None:
    test = node.test
    if not isinstance(test, ast.Compare):
        return None
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.NotIn):
        return None
    if len(test.comparators) != 1 or not _is_globals_call(test.comparators[0]):
        return None
    if isinstance(test.left, ast.Constant) and isinstance(test.left.value, str):
        return test.left.value
    return None


class RuntimeNamespaceBridgeDetector(PerModuleIssueDetector):
    finding_spec = high_confidence_spec(
        PatternId.AUTHORITATIVE_SCHEMA,
        "Runtime namespace bridges should be replaced with explicit authorities",
        "Copying another module namespace into globals, or conditionally defining names only when globals lacks them, creates a hidden compatibility layer. Split modules should import their dependencies explicitly and publish one authoritative public surface so missing names fail loudly.",
        "explicit import/authority boundary with no globals namespace copying",
        "module mutates globals or guards definitions through a namespace bridge",
        (
            CapabilityTag.UNIT_RATE_COHERENCE,
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
        ),
        (
            ObservationTag.KEYWORD_MAPPING,
            ObservationTag.BUILDER_CALL,
            ObservationTag.DATAFLOW_ROOT,
        ),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        if not _runtime_namespace_bridge_source_may_match(module.source):
            return []
        sites: list[RuntimeNamespaceBridgeSite] = []

        class Visitor(ast.NodeVisitor):
            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                for alias in node.names:
                    if alias.name == _RUNTIME_BRIDGE_NAMESPACE_NAME:
                        sites.append(
                            RuntimeNamespaceBridgeSite(
                                line=int(node.lineno),
                                symbol=ImportBoundNameProjection(node).alias_bound_name(alias),
                                bridge_kind=(
                                    RuntimeNamespaceBridgeKind.RUNTIME_BRIDGE_IMPORT
                                ),
                            )
                        )
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                bridge_kind = _runtime_namespace_bridge_kind_for_call(node)
                if bridge_kind is not None:
                    sites.append(
                        RuntimeNamespaceBridgeSite(
                            line=int(node.lineno),
                            symbol=ast.unparse(node),
                            bridge_kind=bridge_kind,
                        )
                    )
                self.generic_visit(node)

            def visit_If(self, node: ast.If) -> None:
                guarded_symbol = _globals_guard_symbol(node)
                if guarded_symbol is not None:
                    sites.append(
                        RuntimeNamespaceBridgeSite(
                            line=int(node.lineno),
                            symbol=guarded_symbol,
                            bridge_kind=(
                                RuntimeNamespaceBridgeKind.GUARDED_GLOBALS_DEFINITION
                            ),
                        )
                    )
                self.generic_visit(node)

        Visitor().visit(module.module)
        if not sites:
            return []
        bridge_kinds = sorted_tuple(site.bridge_kind.value for site in sites)
        evidence = tuple(
            SourceLocation(module.file_path, site.line, site.symbol)
            for site in sites[:12]
        )
        return [
            self.build_finding(
                (
                    f"`{module.path}` has {len(sites)} runtime namespace bridge "
                    f"site(s): {', '.join(bridge_kinds)}."
                ),
                evidence,
                capability_gap="no runtime namespace bridge or guarded globals definition remains",
            )
        ]


def _native_call_terminal_name(
    syntax_index: NativePythonSyntaxIndex,
    call: Node,
) -> str | None:
    function = call.child_by_field_name("function")
    if function is None:
        return None
    if function.type == "identifier":
        return syntax_index.source_for(function).decode("utf-8")
    if function.type == "attribute":
        attribute = function.child_by_field_name("attribute")
        if attribute is not None:
            return syntax_index.source_for(attribute).decode("utf-8")
    return None


def _native_call_may_be_builder(
    syntax_index: NativePythonSyntaxIndex,
    call: Node,
) -> bool:
    arguments = call.child_by_field_name("arguments")
    if arguments is None:
        return False
    if any(child.type == "keyword_argument" for child in arguments.named_children):
        return True
    terminal_name = _native_call_terminal_name(syntax_index, call)
    return bool(
        arguments.named_children
        and terminal_name is not None
        and terminal_name.startswith(("for_", "from_", "with_"))
    )


def _native_repeated_builder_call_shapes(
    source_module: SourceModule,
    syntax_index: NativePythonSyntaxIndex,
) -> list[BuilderCallShape] | None:
    """Project normalized builder calls from native-selected expressions."""

    if not syntax_index.is_complete:
        return None
    try:
        captures = syntax_index.common_captures()
        module_class_names = frozenset(
            syntax_index.declared_name(node) for node in captures.classes
        )
        functions = tuple(
            sorted(
                captures.functions,
                key=lambda node: (node.start_byte, -node.end_byte),
            )
        )
        calls_by_function: dict[Node, list[Node]] = defaultdict(list)
        for call in captures.calls:
            if not _native_call_may_be_builder(syntax_index, call):
                continue
            scopes = syntax_index.named_scope_nodes(call)
            if not scopes or scopes[-1].type != "function_definition":
                continue
            function = scopes[-1]
            body = function.child_by_field_name("body")
            if body is None or not (
                body.start_byte <= call.start_byte and call.end_byte <= body.end_byte
            ):
                continue
            if any(
                ancestor.type == "decorator"
                for ancestor in _native_ancestors_until(call, function)
            ):
                continue
            calls_by_function[function].append(call)

        parsed_module = source_module.parsed_module(
            ast.Module(body=[], type_ignores=[]),
        )
        shapes: list[BuilderCallShape] = []
        for function in functions:
            class_name = (
                ".".join(
                    syntax_index.declared_name(scope)
                    for scope in syntax_index.named_scope_nodes(function)
                    if scope.type == "class_definition"
                )
                or None
            )
            function_name = syntax_index.declared_name(function)
            for call in sorted(
                calls_by_function.get(function, ()),
                key=lambda node: (node.start_byte, -node.end_byte),
            ):
                expression = syntax_index.expression_for(call)
                shape = _builder_call_shape(
                    parsed_module,
                    expression,
                    class_name,
                    function_name,
                    module_class_names,
                )
                if shape is not None:
                    shapes.append(shape)
        return sorted(shapes, key=_builder_call_projection_sort_key)
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _native_ancestors_until(node: Node, boundary: Node) -> tuple[Node, ...]:
    ancestors: list[Node] = []
    current = node.parent
    while current is not None and current != boundary:
        ancestors.append(current)
        current = current.parent
    return tuple(ancestors)


def _builder_call_projection_sort_key(
    shape: BuilderCallShape,
) -> tuple[str, int, str, tuple[str, ...], tuple[str, ...]]:
    """Canonical family order independent of parser traversal details."""

    return (
        shape.file_path,
        shape.lineno,
        shape.symbol,
        shape.field_names,
        shape.value_fingerprint,
    )


@dataclass(frozen=True)
class RepeatedBuilderCallProjectionDemand(CollectedFamilyDemand):
    """Callees whose constructions can share a keyword bundle with a report target."""

    callee_names: frozenset[str]

    @classmethod
    def from_report_targets(
        cls,
        target_items: tuple[object, ...],
    ) -> RepeatedBuilderCallProjectionDemand:
        """Derive the demanded callees from report-target shapes: any construction of
        the same callee can share a sub-bundle of keywords with a target."""

        return cls(
            callee_names=frozenset(
                builder.callee_name
                for builder in target_items
                if isinstance(builder, BuilderCallShape)
            )
        )

    def includes(self, builder: BuilderCallShape) -> bool:
        """Return whether one builder participates in the demanded mapping."""

        return builder.callee_name in self.callee_names

    def project(self, items: tuple[object, ...]) -> tuple[BuilderCallShape, ...]:
        """Project cached or freshly collected shapes through this demand."""

        return tuple(
            item
            for item in items
            if isinstance(item, BuilderCallShape) and self.includes(item)
        )


def _collect_repeated_builder_call_ast_demand(
    module: ParsedModule,
    demand: object,
) -> list[object]:
    if not isinstance(demand, RepeatedBuilderCallProjectionDemand):
        raise TypeError("repeated-builder demand has the wrong authority type")
    return list(
        demand.project(
            module.fact(ModuleBuilderCallShapes).calling(demand.callee_names)
        )
    )


def _collect_repeated_builder_call_source_demand(
    source_module: SourceModule,
    syntax_index: NativePythonSyntaxIndex,
    demand: object,
) -> list[object] | None:
    if not isinstance(demand, RepeatedBuilderCallProjectionDemand):
        raise TypeError("repeated-builder demand has the wrong authority type")
    builders = _native_repeated_builder_call_shapes(source_module, syntax_index)
    if builders is None:
        return None
    return list(demand.project(tuple(builders)))


def _has_repeated_builder_items(items: tuple[object, ...], config: object) -> bool:
    del config
    return bool(items)


class RepeatedBuilderCallShapeProjectionFamily(CollectedFamily[BuilderCallShape]):
    """Persist normalized builder calls for repository-wide grouping."""

    item_type = BuilderCallShape
    cache_payload_max_bytes = 3_000_000
    report_presence_predicate = staticmethod(_has_repeated_builder_items)
    source_collector = staticmethod(_native_repeated_builder_call_shapes)
    source_demand_collector = staticmethod(_collect_repeated_builder_call_source_demand)
    ast_demand_collector = staticmethod(_collect_repeated_builder_call_ast_demand)

    @classmethod
    def project_cached_demand(
        cls,
        items: tuple[object, ...],
        demand: object,
    ) -> tuple[BuilderCallShape, ...]:
        """Project cached builder shapes through their exact demand."""

        del cls
        if not isinstance(demand, RepeatedBuilderCallProjectionDemand):
            raise TypeError("repeated-builder demand has the wrong authority type")
        return demand.project(items)

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[BuilderCallShape]:
        del cls
        return sorted(
            _module_builder_call_shapes(parsed_module),
            key=_builder_call_projection_sort_key,
        )


@dataclass(frozen=True)
class KeywordBundle:
    """`keyword=value` pairs that two or more constructions of one callee repeat verbatim.

    A bundle is the pairs those constructions share, not their whole argument lists:
    `HealStopStep(should_stop=False, promotes_best=reading.promotes_best, ...)` and
    `HealStopStep(should_stop=True, reason=..., promotes_best=reading.promotes_best, ...)`
    restate one projection of `reading` even though their full keyword sets differ.
    """

    pairs: frozenset[tuple[str, str]]
    builders: tuple[BuilderCallShape, ...]

    @property
    def field_names(self) -> tuple[str, ...]:
        order = self.builders[0].field_names
        names = {name for name, _value in self.pairs}
        return tuple(name for name in order if name in names)

    @property
    def is_whole_mapping(self) -> bool:
        return all(len(builder.field_names) == len(self.pairs) for builder in self.builders)

    @property
    def summary(self) -> str:
        callee = self.builders[0].callee_name
        if self.is_whole_mapping:
            return (
                f"Call `{callee}` repeats the same field-mapping shape across "
                f"{len(self.builders)} sites."
            )
        keywords = ", ".join(f"`{name}=`" for name in self.field_names)
        return (
            f"Call `{callee}` repeats the keyword bundle {keywords} verbatim across "
            f"{len(self.builders)} constructions: declare it once (a factory taking its "
            "source) and pass only what differs."
        )

    @staticmethod
    def pairs_of(builder: BuilderCallShape) -> frozenset[tuple[str, str]]:
        return frozenset(zip(builder.field_names, builder.value_fingerprint))

    @classmethod
    def repeated(
        cls,
        builders: Sequence[BuilderCallShape],
        module_name_by_file: Mapping[str, str],
        resolver: CompactClassReferenceResolver,
        config: DetectorConfig,
    ) -> tuple[KeywordBundle, ...]:
        by_callee: dict[str, list[BuilderCallShape]] = defaultdict(list)
        for builder in builders:
            module_name = module_name_by_file.get(builder.file_path)
            if module_name is None:
                continue
            callee_symbol = resolver.symbol_for(
                module_name=module_name,
                reference_parts=(builder.callee_name,),
                allow_unique_unqualified=False,
            )
            if callee_symbol is not None:
                by_callee[callee_symbol].append(builder)
        bundles: list[KeywordBundle] = []
        for _callee, group in sorted(by_callee.items()):
            bundles.extend(cls._maximal_bundles(group, config))
        return tuple(bundles)

    @classmethod
    def _maximal_bundles(
        cls,
        group: Sequence[BuilderCallShape],
        config: DetectorConfig,
    ) -> list[KeywordBundle]:
        """Every pair of constructions proposes its shared pairs; a proposal is kept when
        its supporting constructions are not already covered by a larger kept bundle."""

        pair_sets = [cls.pairs_of(builder) for builder in group]
        proposals: set[frozenset[tuple[str, str]]] = set()
        for left in range(len(group)):
            for right in range(left + 1, len(group)):
                shared = pair_sets[left] & pair_sets[right]
                if len(shared) == len(pair_sets[left]) == len(pair_sets[right]):
                    if len(shared) >= config.min_builder_keywords:
                        proposals.add(shared)
                elif len(shared) >= config.min_shared_builder_keywords:
                    proposals.add(shared)
        ranked = sorted(
            (
                (
                    pairs,
                    tuple(
                        builder
                        for builder, builder_pairs in zip(group, pair_sets)
                        if pairs <= builder_pairs
                    ),
                )
                for pairs in proposals
            ),
            key=lambda item: (-len(item[1]) * len(item[0]), sorted(item[0])),
        )
        kept: list[KeywordBundle] = []
        for pairs, supporters in ranked:
            support = frozenset(supporters)
            if any(support <= frozenset(bundle.builders) for bundle in kept):
                continue
            kept.append(
                cls(
                    pairs,
                    sorted_tuple(supporters, key=lambda item: (item.file_path, item.lineno)),
                )
            )
        return kept


class RepeatedBuilderCallDetector(
    CompactClassIndexMultiProjectionDetector,
    SsotAuthorityBoundaryDetector,
    IssueDetector,
    DelegatedRecipeDeclaration,
    FindingRecipeSynthesizer,
    ConstructorKwargCollapseConcept,
):
    module_projection_families = (
        RepeatedBuilderCallShapeProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_builders = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                RepeatedBuilderCallShapeProjectionFamily, ()
            )
            if isinstance(item, BuilderCallShape)
        )
        if not target_builders:
            return {}
        class_projections = scope_context.class_projections
        resolver = CompactClassReferenceResolver.from_index(
            class_projections, scope_context.class_index
        )
        module_name_by_file = {
            proj.file_path: proj.module_name for proj in class_projections
        }
        target_symbols: set[str] = set()
        watched_names: set[str] = set()
        for builder in target_builders:
            mod_name = module_name_by_file.get(builder.file_path)
            if mod_name is None:
                continue
            sym = resolver.symbol_for(
                module_name=mod_name,
                reference_parts=(builder.callee_name,),
                allow_unique_unqualified=False,
            )
            if sym is not None:
                target_symbols.add(sym)
                watched_names.add(builder.callee_name)
                watched_names.add(sym.rpartition(".")[2])
        if not target_symbols:
            return {}
        matching: set[str] = set(scope_context.target_module_names)
        sources_by_mod = scope_context.sources_by_mod
        watched_pattern = (
            re.compile("|".join(re.escape(name) for name in sorted(watched_names)))
            if watched_names
            else None
        )
        for proj in class_projections:
            mod_name = proj.module_name
            if mod_name in matching:
                continue
            src = sources_by_mod.get(mod_name, "")
            if (
                watched_pattern is not None and watched_pattern.search(src) is not None
            ) or proj.star_import_origins:
                matching.add(mod_name)
                continue
            for local_name, _target in proj.import_aliases:
                if (
                    resolver.symbol_for(
                        module_name=mod_name,
                        reference_parts=(local_name,),
                        allow_unique_unqualified=False,
                    )
                    in target_symbols
                ):
                    matching.add(mod_name)
                    break
        return {RepeatedBuilderCallShapeProjectionFamily: frozenset(matching)}

    detector_id = "repeated_builder_calls"
    finding_spec = certified_spec(
        PatternId.AUTHORITATIVE_SCHEMA,
        "Repeated field assignment should become an authoritative builder",
        "The docs say repeated manual field assignment is an SSOT violation: the mapping should be declared once in an authoritative constructor, classmethod, or shared builder rather than copied across call sites.",
        "single authoritative record-builder mapping for a repeated constructor family",
        "same builder role repeated across sibling functions or methods",
        (
            CapabilityTag.UNIT_RATE_COHERENCE,
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
        ),
        (
            ObservationTag.KEYWORD_MAPPING,
            ObservationTag.BUILDER_CALL,
            ObservationTag.DATAFLOW_ROOT,
        ),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        class_index = CompactClassFamilyIndex.require(context)
        resolver = CompactClassReferenceResolver.from_index(
            class_projections, class_index
        )
        module_name_by_file = {
            projection.file_path: projection.module_name
            for projection in class_projections
        }
        builders = sorted_tuple(
            cast(
                Sequence[BuilderCallShape],
                projections_by_family[RepeatedBuilderCallShapeProjectionFamily],
            ),
            key=lambda item: (item.file_path, item.lineno, item.symbol),
        )
        return [
            self._bundle_finding(bundle)
            for bundle in KeywordBundle.repeated(
                builders, module_name_by_file, resolver, config
            )
        ]

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_builders = tuple(
            builder
            for module in target_modules
            for builder in collect_family_items(
                module, RepeatedBuilderCallShapeProjectionFamily
            )
        )
        if not target_builders:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_paths = frozenset(m.file_path for m in target_modules)
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(
                target_modules, CompactModuleClassProjectionFamily
            )
            target_class_projs = tuple(
                proj
                for module in target_modules
                for proj in collect_family_items(module, CompactModuleClassProjectionFamily)
            )
        target_resolver = CompactClassReferenceResolver.from_index(
            target_class_projs, class_index
        )
        target_mod_by_file = {m.file_path: m.module_name for m in target_modules}
        target_callee_symbols: set[str] = set()
        for builder in target_builders:
            mod_name = target_mod_by_file.get(builder.file_path)
            if mod_name is None:
                continue
            sym = target_resolver.symbol_for(
                module_name=mod_name,
                reference_parts=(builder.callee_name,),
                allow_unique_unqualified=False,
            )
            if sym is not None:
                target_callee_symbols.add(sym)
        if not target_callee_symbols:
            return []
        target_leaves = frozenset(
            sym.rsplit(".", 1)[-1] for sym in target_callee_symbols
        )
        candidate_modules = tuple(
            module
            for module in modules.modules
            if module.file_path in target_paths
            or "import *" in module.source
            or any(leaf in module.source for leaf in target_leaves)
        )
        with suspend_cyclic_gc():
            if candidate_modules:
                CollectedFamilyCacheContext.preload_family_batches(
                    candidate_modules, CompactModuleClassProjectionFamily
                )
                CollectedFamilyCacheContext.preload_family_batches(
                    candidate_modules, RepeatedBuilderCallShapeProjectionFamily
                )
            cand_class_projs = tuple(
                proj
                for module in candidate_modules
                for proj in collect_family_items(module, CompactModuleClassProjectionFamily)
            )
            resolver = CompactClassReferenceResolver.from_index(
                cand_class_projs, class_index
            )
            module_name_by_file = {
                proj.file_path: proj.module_name for proj in cand_class_projs
            }
            by_callee: dict[str, list[BuilderCallShape]] = defaultdict(list)
            all_builders = sorted_tuple(
                (
                    builder
                    for module in candidate_modules
                    for builder in collect_family_items(
                        module, RepeatedBuilderCallShapeProjectionFamily
                    )
                ),
                key=lambda item: (item.file_path, item.lineno, item.symbol),
            )
        for builder in all_builders:
            mod_name = module_name_by_file.get(builder.file_path)
            if mod_name is None:
                continue
            sym = resolver.symbol_for(
                module_name=mod_name,
                reference_parts=(builder.callee_name,),
                allow_unique_unqualified=False,
            )
            if sym in target_callee_symbols:
                by_callee[sym].append(builder)
        findings: list[RefactorFinding] = []
        for _callee, group in sorted(by_callee.items()):
            for bundle in KeywordBundle._maximal_bundles(group, config):
                finding = self._bundle_finding(bundle)
                if any(includes_path(Path(loc.file_path)) for loc in finding.evidence):
                    findings.append(finding)
        return self._normalize_findings(findings, config)

    def _bundle_finding(self, bundle: KeywordBundle) -> RefactorFinding:
        first = bundle.builders[0]
        return self.build_finding(
            bundle.summary,
            tuple(builder.source_location for builder in bundle.builders[:6]),
            capability_gap=(
                "single authoritative data-to-record mapping"
                if bundle.is_whole_mapping
                else self.finding_spec.capability_gap
            ),
            projection_evidence=first.source_location,
            compression_certificate=CompressionCertificate.from_object_family(
                manual_object_count=len(bundle.builders) * len(bundle.field_names),
                replacement_shape=ObjectFamilyShape(
                    shared_objects=("authoritative_builder",),
                    per_axis_objects=("field_assignment",),
                ),
                semantic_axes=bundle.field_names,
            ),
            metrics=ConstructorOwnedMappingMetrics.from_field_names(
                mapping_site_count=len(bundle.builders),
                mapping_name=first.callee_name,
                field_names=bundle.field_names,
                source_name=first.source_name if bundle.is_whole_mapping else None,
                identity_field_names=tuple(
                    name for name in first.identity_field_names if name in bundle.field_names
                ),
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "repeated-builder authority extraction requires a source selector context",
                (NeededInput.PROOF,),
            )
        if context.class_family_index is None:
            context = context.execution_snapshot()
        parts, rejection_error = self.recipe_parts_for_finding(finding, context)
        if rejection_error is not None:
            return self.stopped_evaluation(rejection_error)
        if parts is None:
            return self.rejected_evaluation(
                "repeated-builder authority extraction found no recipe parts",
                (NeededInput.OPERATION,),
            )
        return ExecutableRecipeEvaluation(
            executable_recipe=parts.recipe_for(finding),
            evaluation_declaration_type=parts.derivation.executable_declaration_type,
        )

    def recipe_parts_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> tuple[RepeatedBuilderAuthorityRecipeParts | None, ValueError | None]:
        try:
            expected_constructor = (
                finding.metrics.plan_mapping_name
                if isinstance(finding.metrics, MappingMetrics)
                else None
            )
            evidence_targets = tuple(
                self.evidence_target(
                    context,
                    evidence,
                    constructor_name=expected_constructor,
                )
                for evidence in finding.evidence
            )
            constructor_symbols = frozenset(
                context.class_reference_resolver_for_source_path(
                    target.file_path
                ).symbol_for_reference(call.func)
                for target, call in evidence_targets
            )
            if None in constructor_symbols or len(constructor_symbols) != 1:
                raise NeedsInput(
                    "Repeated-builder evidence must resolve one nominal constructor",
                    NeededInput.OPERATION,
                )
            constructor_symbol = cast(str, next(iter(constructor_symbols)))
            indexed_class = context.required_class_family_index.class_for(
                constructor_symbol
            )
            if indexed_class is None:
                raise NeedsInput(
                    "Repeated-builder constructor is absent from the class index",
                    NeededInput.OPERATION,
                )
            authority_target_ids = SourceIndexTargetSelector(
                node_kinds=(AstTargetNodeKind.CLASS,),
                file_paths=(indexed_class.file_path,),
                qualnames=(indexed_class.qualname,),
            ).target_ids(context)
            if len(authority_target_ids) != 1:
                raise NeedsInput(
                    "Repeated-builder constructor must resolve to one exact class",
                    NeededInput.OPERATION,
                )
            constructor_target = context.source_index.target_by_id[
                authority_target_ids[0]
            ]
            projection_target = self.unique_constructor_participant(
                context,
                evidence_targets,
                constructor_symbol,
            )
            operation = DeriveRepeatedBuilderAuthorityOperation(
                target=SourceRewriteTarget(target_id=constructor_target.target_id),
                projection_target=SourceRewriteTarget.from_semantic_target(
                    projection_target
                ),
            )
            derivation = operation.required_derivation(context)
            evidence_source_identities = frozenset(
                (target.target_id, call.lineno, call.col_offset)
                for target, call in evidence_targets
            )
            if not evidence_source_identities.issubset(
                frozenset(
                    call_site.source_identity for call_site in derivation.call_sites
                )
            ):
                raise NeedsInput(
                    "Repeated-builder evidence does not belong to the unique "
                    "current proven family",
                    NeededInput.OPERATION,
                )
            derivation.required_source_edits(context)
        except ValueError as error:
            return None, error
        return (
            RepeatedBuilderAuthorityRecipeParts(
                authority_claim=AstTargetAuthorityClaim.from_target(
                    derivation.authority_target(context),
                    authority_kind=derivation.authority_kind,
                ),
                operation=operation,
                derivation=derivation,
            ),
            None,
        )

    @staticmethod
    def evidence_target(
        context: CodemodSelectorContext,
        evidence: SourceLocation,
        *,
        constructor_name: str | None = None,
    ) -> tuple[AstTargetDigest, ast.Call]:
        source_path = SourcePathResolutionAuthority.from_source_index(
            evidence.file_path,
            context.source_index,
        ).required_path()
        target_ids = SourceIndexTargetSelector.for_function_or_method(
            file_path=source_path,
            qualname=evidence.subject_symbol,
        ).target_ids(context)
        if len(target_ids) != 1:
            raise NeedsInput(
                "Repeated-builder evidence must resolve one exact participant",
                NeededInput.OPERATION,
            )
        target = context.source_index.target_by_id[target_ids[0]]
        node = context.ast_target_nodes_by_id.get(target.target_id)
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            raise NeedsInput(
                "Repeated-builder participant must be a function",
                NeededInput.OPERATION,
            )
        resolver = context.class_reference_resolver_for_source_path(source_path)
        nominal_calls = tuple(
            child
            for child in walk_function_body_nodes(node.body)
            if isinstance(child, ast.Call)
            and child.lineno == evidence.line
            and resolver.symbol_for_reference(child.func) is not None
        )
        if len(nominal_calls) > 1 and constructor_name is not None:
            matched_by_name = tuple(
                call
                for call in nominal_calls
                if (symbol := resolver.symbol_for_reference(call.func)) is not None
                and symbol.rsplit(".", 1)[-1] == constructor_name
            )
            if len(matched_by_name) == 1:
                nominal_calls = matched_by_name
        if len(nominal_calls) != 1:
            raise NeedsInput(
                "Repeated-builder evidence line must identify one nominal "
                "constructor call",
                NeededInput.OPERATION,
            )
        return target, nominal_calls[0]

    @staticmethod
    def unique_constructor_participant(
        context: CodemodSelectorContext,
        evidence_targets: tuple[tuple[AstTargetDigest, ast.Call], ...],
        constructor_symbol: str,
    ) -> AstTargetDigest:
        participants = tuple(
            dict.fromkeys(target for target, _call in evidence_targets)
        )
        candidates = tuple(
            target
            for target in participants
            for node in FunctionDefinition.within(
                (context.ast_target_nodes_by_id.get(target.target_id),)
            )
            if sum(
                1
                for call in walk_function_body_nodes(node.body)
                if isinstance(call, ast.Call)
                and context.class_reference_resolver_for_source_path(
                    target.file_path
                ).symbol_for_reference(call.func)
                == constructor_symbol
            )
            == 1
        )
        if not candidates:
            schema_candidates: list[AstTargetDigest] = []
            for target in participants:
                for node in FunctionDefinition.within(
                    (context.ast_target_nodes_by_id.get(target.target_id),)
                ):
                    resolver = context.class_reference_resolver_for_source_path(
                        target.file_path
                    )
                    matched_calls = tuple(
                        call
                        for call in walk_function_body_nodes(node.body)
                        if isinstance(call, ast.Call)
                        and resolver.symbol_for_reference(call.func)
                        == constructor_symbol
                    )
                    if not matched_calls:
                        continue
                    schemas = {
                        CallKeywords.of(call.keywords).names
                        for call in matched_calls
                        if not call.args and not CallKeywords.of(call.keywords).splats
                    }
                    if len(schemas) == 1 and len(matched_calls) == sum(
                        1
                        for call in matched_calls
                        if not call.args and not CallKeywords.of(call.keywords).splats
                    ):
                        schema_candidates.append(target)
            candidates = tuple(schema_candidates)
        if not candidates:
            raise NeedsInput(
                "Repeated-builder evidence has no participant with one nominal "
                "constructor call",
                NeededInput.OPERATION,
            )
        return candidates[0]

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        if not isinstance(finding.metrics, MappingMetrics):
            return ()
        constructor_name = finding.metrics.plan_mapping_name
        if constructor_name is None:
            return ()
        subjects = {
            (evidence.file_path, evidence.subject_symbol)
            for evidence in finding.evidence
        }
        subjects.add((finding.evidence[0].file_path, constructor_name))
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            sorted(subjects),
        )


@dataclass(frozen=True)
class ManualRegistrationGroup:
    """One registry's manual registration sites, with the installed owners the
    registering package may compose instead."""

    registrations: tuple[RegistrationShape, ...]
    scope: RegistrationOwners


class ManualClassRegistrationDetector(
    RequireAnyTargetProjectionMixin,
    CompactMultiProjectionCandidateDetector[ManualRegistrationGroup],
    ManualClassRegistrationFindingRecipeSynthesizer,
):
    module_projection_families = (
        RegistrationShapeFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    finding_spec = certified_spec(
        PatternId.AUTO_REGISTER_META,
        "Manual class registration should move into class creation",
        "The docs say repeated class-level registration boilerplate is a class-level non-orthogonal algorithm. It should move into one authoritative class-creation owner, a metaclass or `__init_subclass__` base that stores each class it creates, so abstract-class skipping, uniqueness, and inheritance behavior are enforced in one place. An owner the project's installed dependencies already declare is named in the finding.",
        "single authoritative class-creation registration algorithm with nominal class identity",
        "same registry key family repeated through manual class-level registration assignments",
        (
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
        ),
        (
            ObservationTag.REGISTRY_POPULATION,
            ObservationTag.CLASS_LEVEL_POSITION,
            ObservationTag.MANUAL_REGISTRATION,
        ),
    )

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> Sequence[ManualRegistrationGroup]:
        del context
        class_projections = cast(
            Sequence[CompactModuleClassProjection],
            projections_by_family[CompactModuleClassProjectionFamily],
        )
        module_names = {
            projection.file_path: projection.module_name
            for projection in class_projections
        }
        groups: dict[str, list[RegistrationShape]] = defaultdict(list)
        for shape in cast(
            Sequence[RegistrationShape], projections_by_family[RegistrationShapeFamily]
        ):
            groups[shape.registry_name].append(shape)
        candidates: list[ManualRegistrationGroup] = []
        for shapes in groups.values():
            registrations = sorted_tuple(
                shapes,
                key=lambda item: (item.file_path, item.lineno),
            )
            if len(registrations) < config.min_registration_sites:
                continue
            if (
                len({item.registered_class for item in registrations})
                < config.min_registration_sites
            ):
                continue
            first = registrations[0]
            candidates.append(
                ManualRegistrationGroup(
                    registrations,
                    RegistrationOwners.for_package(
                        class_projections,
                        module_names.get(first.file_path, ""),
                        Path(first.file_path),
                    ),
                )
            )
        return candidates

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_shapes = tuple(
            shape
            for module in modules
            if includes_path(module.path)
            for shape in collect_family_items(module, RegistrationShapeFamily)
        )
        if not target_shapes:
            return []
        target_registries = frozenset(shape.registry_name for shape in target_shapes)
        registry_tokens = frozenset(
            name.rsplit(".", 1)[-1] for name in target_registries
        )
        groups: dict[str, list[RegistrationShape]] = defaultdict(list)
        for module in modules:
            if not includes_path(module.path) and not any(
                token in module.source for token in registry_tokens
            ):
                continue
            for shape in collect_family_items(module, RegistrationShapeFamily):
                if shape.registry_name in target_registries:
                    groups[shape.registry_name].append(shape)
        qualifying: list[tuple[RegistrationShape, ...]] = []
        for shapes in groups.values():
            registrations = sorted_tuple(
                shapes, key=lambda item: (item.file_path, item.lineno)
            )
            if len(registrations) < config.min_registration_sites:
                continue
            if (
                len({item.registered_class for item in registrations})
                < config.min_registration_sites
            ):
                continue
            if not any(
                includes_path(Path(item.file_path)) for item in registrations[:6]
            ):
                continue
            qualifying.append(registrations)
        if not qualifying:
            return []
        class_headers = CompactModuleClassHeader.from_modules(modules.modules)
        module_names = {
            header.file_path: header.module_name for header in class_headers
        }
        findings = [
            self._finding_for_candidate(
                ManualRegistrationGroup(
                    registrations,
                    RegistrationOwners.for_package(
                        class_headers,
                        module_names.get(registrations[0].file_path, ""),
                        Path(registrations[0].file_path),
                    ),
                )
            )
            for registrations in qualifying
        ]
        return self._normalize_findings(findings, config)

    def _finding_for_candidate(
        self, candidate: ManualRegistrationGroup
    ) -> RefactorFinding:
        registrations = candidate.registrations
        class_names = {item.registered_class for item in registrations}
        registry_name = registrations[0].registry_name
        scope = candidate.scope
        owners = ranked(scope.candidates(frozenset(), (), len(registrations)))
        owner_text = (
            "Installed owners (confidence uncalibrated): "
            + OwnerCandidate.ranked_text(owners)
            + f". Move: register through `{owners[0].installed.symbol}` "
            + "at class creation."
            if owners
            else "No installed dependency declares a class-creation registration "
            "owner (gap); declare one in owner-packages, or own registration in one "
            "metaclass or `__init_subclass__` base here."
        )
        return self.build_finding(
            f"Registry `{registry_name}` is populated manually for {len(class_names)} "
            f"classes across {len(registrations)} sites. {owner_text} Considered: "
            + (", ".join(scope.distributions) or "no distributions")
            + f"; {scope.premise}"
            + "".join(f"; gap: {gap}" for gap in scope.gaps)
            + ".",
            tuple(
                SourceLocation(item.file_path, item.lineno, item.symbol)
                for item in registrations[:6]
            ),
            compression_certificate=CompressionCertificate.from_object_family(
                manual_object_count=len(registrations),
                replacement_shape=ObjectFamilyShape(
                    shared_objects=("class_creation_registry",),
                ),
                semantic_axes=(registry_name,),
            ),
            metrics=RegistrationMetrics(
                registration_site_count=len(registrations),
                registry_name=registry_name,
                class_names=sorted_tuple(class_names),
                class_key_pairs=tuple(
                    f"{item.registered_class}={item.key_expression}"
                    for item in registrations
                ),
            ),
        )


def _target_has_manual_subclass_roster_root(
    projections_by_family: dict[type[CollectedFamily], Sequence[object]],
    config: DetectorConfig,
) -> bool:
    """A roster finding reports the root that owns the roster, not its leaves."""

    del config
    return any(
        projection.manual_subclass_roster_roots
        for projection in projections_by_family.get(
            CompactModuleClassProjectionFamily, ()
        )
        if isinstance(projection, CompactModuleClassProjection)
    )


def _target_has_latent_roster(
    projections_by_family: dict[type[CollectedFamily], Sequence[object]],
    config: DetectorConfig,
) -> bool:
    """A latent-roster finding is anchored at the roster declaration itself."""

    del config
    return any(
        projection.latent_rosters
        for projection in projections_by_family.get(
            CompactModuleClassProjectionFamily, ()
        )
        if isinstance(projection, CompactModuleClassProjection)
    )


def _target_has_predicate_selected_root(
    projections_by_family: dict[type[CollectedFamily], Sequence[object]],
    config: DetectorConfig,
) -> bool:
    """Predicate-family evidence is located on its selector root."""

    del config
    return any(
        indexed_class.predicate_selected_methods
        and "_registered_types" in indexed_class.direct_declared_member_names
        for projection in projections_by_family.get(
            CompactModuleClassProjectionFamily, ()
        )
        if isinstance(projection, CompactModuleClassProjection)
        for indexed_class in projection.classes
    )


@dataclass(frozen=True)
class _CompactConcreteFamilyContext:
    class_index: CompactClassFamilyIndex
    class_reference_resolver: CompactClassReferenceResolver
    module_name_by_file_path: tuple[tuple[str, str], ...]
    manual_subclass_roster_roots: tuple[CompactManualSubclassRosterRoot, ...]
    latent_rosters: tuple[LatentRosterObservation, ...]
    parallel_mirrored_leaf_family_builder: ParallelMirroredLeafFamilyComponentBuilder
    projections: tuple[CompactModuleClassProjection, ...] = ()


def _compact_concrete_family_context(
    projections: Sequence[CompactModuleClassProjection],
    config: DetectorConfig,
    *,
    class_index: CompactClassFamilyIndex | None = None,
) -> _CompactConcreteFamilyContext:
    del config
    proj_tuple = tuple(projections)
    if class_index is None:
        class_index = build_compact_class_family_index(proj_tuple)
    return _CompactConcreteFamilyContext(
        class_index=class_index,
        class_reference_resolver=CompactClassReferenceResolver.from_index(
            proj_tuple,
            class_index,
        ),
        module_name_by_file_path=tuple(
            (projection.file_path, projection.module_name) for projection in proj_tuple
        ),
        manual_subclass_roster_roots=tuple(
            root
            for projection in proj_tuple
            for root in projection.manual_subclass_roster_roots
        ),
        latent_rosters=tuple(
            roster for projection in proj_tuple for roster in projection.latent_rosters
        ),
        parallel_mirrored_leaf_family_builder=(
            ParallelMirroredLeafFamilyComponentBuilder.from_projections(
                proj_tuple,
                class_index=class_index,
            )
        ),
        projections=proj_tuple,
    )


def _compact_concrete_family_context_from_repository(
    context: object | None,
) -> _CompactConcreteFamilyContext:
    repository = CompactClassRepositoryContext.require(context)
    return repository.cached(
        _compact_concrete_family_context,
        lambda: _compact_concrete_family_context(
            repository.projections,
            repository.config,
            class_index=repository.class_index,
        ),
    )


CompactConcreteFamilyCandidateT = TypeVar("CompactConcreteFamilyCandidateT")


class _CompactConcreteFamilyDetectorBase(
    CompactClassProjectionContextCandidateDetector[
        _CompactConcreteFamilyContext,
        CompactConcreteFamilyCandidateT,
    ],
):
    @classmethod
    def _compact_context_from_projections(
        cls,
        projections: Sequence[CompactModuleClassProjection],
        config: DetectorConfig,
    ) -> _CompactConcreteFamilyContext:
        return _compact_concrete_family_context(projections, config)

    @classmethod
    def _compact_context_from_shared(
        cls,
        context: object | None,
    ) -> _CompactConcreteFamilyContext:
        return _compact_concrete_family_context_from_repository(context)


class ManualConcreteSubclassRosterDetector(
    HandRolledRegistrationFindingRecipeSynthesizer,
    _CompactConcreteFamilyDetectorBase[ManualConcreteSubclassRosterCandidate],
):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(
        _target_has_manual_subclass_roster_root
    )
    finding_spec = high_confidence_spec(
        PatternId.AUTO_REGISTER_META,
        "Manual concrete-subclass roster should become a metaclass-registry base",
        "The docs treat mutable subclass rosters maintained through __init_subclass__ as framework logic. Abstract filtering, subclass discovery, and family access should live in one reusable `metaclass-registry` base instead of being reimplemented inside each domain family.",
        "single authoritative metaclass-registry concrete-subclass registration hook with reusable family discovery",
        "class family maintains a mutable subclass roster through __init_subclass__ and then queries it manually",
        (
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.MRO_ORDERING,
        ),
        (
            ObservationTag.REGISTRY_POPULATION,
            ObservationTag.CLASS_FAMILY,
            ObservationTag.MANUAL_REGISTRATION,
        ),
    )

    def _candidates_from_compact_context(
        self,
        context: _CompactConcreteFamilyContext,
        config: DetectorConfig,
    ) -> Sequence[ManualConcreteSubclassRosterCandidate]:
        return _compact_manual_concrete_subclass_roster_candidates(context, config)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(
            m
            for m in modules
            if includes_path(m.path) and "__init_subclass__" in m.source
        )
        if not target_modules:
            return []
        target_projs = tuple(
            proj
            for mod in target_modules
            for proj in collect_family_items(mod, CompactModuleClassProjectionFamily)
        )
        roots = tuple(
            root for proj in target_projs for root in proj.manual_subclass_roster_roots
        )
        if not roots:
            return []
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        context = _CompactConcreteFamilyContext(
            class_index=class_index,
            class_reference_resolver=CompactClassReferenceResolver.from_index(
                target_projs, class_index
            ),
            module_name_by_file_path=tuple(
                (p.file_path, p.module_name) for p in target_projs
            ),
            manual_subclass_roster_roots=roots,
            latent_rosters=(),
            parallel_mirrored_leaf_family_builder=(
                ParallelMirroredLeafFamilyComponentBuilder.from_projections(
                    (), class_index=class_index
                )
            ),
            projections=target_projs,
        )
        return self._findings_for_candidates(
            _compact_manual_concrete_subclass_roster_candidates(context, config),
            config,
        )

    def _finding_for_candidate(
        self, roster_candidate: ManualConcreteSubclassRosterCandidate
    ) -> RefactorFinding:
        evidence = [roster_candidate.evidence]
        evidence.extend(
            (
                SourceLocation(
                    roster_candidate.file_path,
                    roster_candidate.line,
                    f"{roster_candidate.class_name}.{consumer_name}",
                )
                for consumer_name in roster_candidate.consumer_names[:3]
            )
        )
        evidence.extend(
            (
                SourceLocation(
                    roster_candidate.file_path, roster_candidate.line, class_name
                )
                for class_name in roster_candidate.concrete_class_names[:2]
            )
        )
        guard_summary = (
            f" guarded by `{roster_candidate.registration_site.guard_summary}`"
            if roster_candidate.registration_site.guard_summary
            else ""
        )
        concrete_preview = ", ".join(roster_candidate.concrete_class_names[:3])
        return self.build_finding(
            (
                f"`{roster_candidate.class_name}` maintains roster `{roster_candidate.registry_name}` for {len(roster_candidate.concrete_class_names)} concrete subclasses ({concrete_preview}){guard_summary} and consumes it via {roster_candidate.consumer_names}."
            ),
            tuple(evidence[:6]),
            metrics=RegistrationMetrics.from_class_names(
                registration_site_count=len(roster_candidate.concrete_class_names),
                registry_name=roster_candidate.registry_name,
                class_names=roster_candidate.concrete_class_names,
            ),
        )


class LatentRosterObservationFamily(CollectedFamily[LatentRosterObservation]):
    """Disk-cached latent implementation roster observations per module."""

    item_type = LatentRosterObservation

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[LatentRosterObservation]:
        return list(LatentRosterObservation.from_module(parsed_module))


class LatentImplementationRosterDetector(
    _CompactConcreteFamilyDetectorBase[LatentImplementationRosterCandidate],
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    LatentImplementationRosterConcept,
):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(_target_has_latent_roster)
    finding_spec = high_confidence_certified_spec(
        PatternId.AUTO_REGISTER_META,
        "Manual implementation enumeration should derive from the ABC registry",
        "A collection or inline literal whose members mirror concrete implementations of one ABC family is a shadow registry even when it is just strings, class objects, instances, or a dict passed to `update(...)`. Membership should be derived from an AutoRegisterMeta-backed ABC or from a named projection policy over that registry.",
        "AutoRegisterMeta-backed implementation registry with generated projection surfaces",
        "manual collection or inline literal repeats the complete concrete implementation set of an ABC family",
        (
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.MANUAL_SYNCHRONIZATION,
        ),
    )

    def _candidates_from_compact_context(
        self,
        context: _CompactConcreteFamilyContext,
        config: DetectorConfig,
    ) -> Sequence[LatentImplementationRosterCandidate]:
        return _compact_latent_implementation_roster_candidates(
            context,
            config,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        min_descendants = config.min_family_cases
        target_root_auth_sets: list[frozenset[str]] = []
        if any("class " in m.source for m in target_modules):
            for indexed_class in class_index.classes_by_symbol.values():
                if indexed_class.file_path not in target_paths:
                    continue
                _cands, auth_names = _latent_roster_candidates_for_root(
                    class_index, indexed_class, min_descendants, {}, []
                )
                if auth_names:
                    target_root_auth_sets.append(auth_names)
        if target_root_auth_sets:
            all_target_auth_names = frozenset().union(*target_root_auth_sets)
            candidate_modules: tuple[ParsedModule, ...] = tuple(
                mod
                for mod in modules.modules
                if mod.file_path in target_paths
                or any(name in mod.source for name in all_target_auth_names)
            )
        else:
            candidate_modules = target_modules
        uncached_modules = [
            mod
            for mod in candidate_modules
            if not mod.has_family_batch(CompactModuleClassProjectionFamily)
        ]
        if uncached_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                uncached_modules, LatentRosterObservationFamily
            )
        rosters = tuple(
            roster
            for mod in candidate_modules
            for roster in (
                (
                    item
                    for proj in mod.family_batch(CompactModuleClassProjectionFamily).items
                    for item in proj.latent_rosters
                )
                if mod.has_family_batch(CompactModuleClassProjectionFamily)
                else collect_family_items(mod, LatentRosterObservationFamily)
            )
        )
        if not rosters:
            return []
        rosters_by_first_member, empty_rosters = _latent_rosters_indexed(rosters)
        all_candidates: list[LatentImplementationRosterCandidate] = []
        for indexed_class in sorted(
            class_index.classes_by_symbol.values(), key=lambda item: item.symbol
        ):
            cands, _auth = _latent_roster_candidates_for_root(
                class_index,
                indexed_class,
                min_descendants,
                rosters_by_first_member,
                empty_rosters,
            )
            if cands:
                all_candidates.extend(cands)
        focused = tuple(
            cand
            for cand in _most_specific_latent_roster_candidates(all_candidates)
            if any(loc.file_path in target_paths for loc in cand.evidence_locations)
        )
        return self._findings_for_candidates(focused, config)

    def _finding_for_candidate(
        self, roster_candidate: LatentImplementationRosterCandidate
    ) -> RefactorFinding:
        roster = roster_candidate.roster
        match = roster_candidate.match
        key_attr = roster_candidate.key_attr_name or "derived_registry_key"
        projection_suffix = match.projection_policy_suffix
        return self.build_finding(
            (
                f"`{roster.roster_name}` is a `{roster.roster_kind}` roster "
                f"{roster.member_names} via `{roster.projection_role}` "
                f"covering {match.coverage_ratio:.2f} of concrete `{roster_candidate.class_name}` "
                f"implementations {roster_candidate.concrete_class_names}; derive it from registry key `{key_attr}`"
                f"{projection_suffix}."
            ),
            roster_candidate.evidence_locations,
            metrics=RegistrationMetrics.from_class_names(
                registration_site_count=len(roster_candidate.concrete_class_names),
                registry_name=roster.roster_name,
                class_names=roster_candidate.concrete_class_names,
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if (
            context is None
            or not isinstance(finding.metrics, RegistrationMetrics)
            or len(finding.evidence) < 2
        ):
            return self.rejected_evaluation(
                "deriving a latent implementation roster needs source context, roster location, and base class location",
                (NeededInput.PROOF,),
            )
        roster_loc = finding.evidence[0]
        base_loc = finding.evidence[1]
        roster_name = finding.metrics.registry_name or roster_loc.symbol
        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        base_matches = [
            indexed
            for indexed in classes.values()
            if indexed.file_path == base_loc.file_path
            and (
                indexed.qualname == base_loc.symbol
                or indexed.simple_name == base_loc.symbol
            )
            and abs(indexed.line - base_loc.line) <= 5
        ]
        if len(base_matches) != 1:
            return self.rejected_evaluation(
                f"base class `{base_loc.symbol}` at {base_loc.file_path}:{base_loc.line} "
                "does not resolve uniquely",
                (NeededInput.PROOF,),
            )
        base_target = source_rewrite_target(base_matches[0])
        try:
            proof = LatentRosterDerivationProof.proved(
                snapshot,
                roster_loc.file_path,
                roster_name,
                roster_loc.line,
                base_target,
            )
            operation = DeriveLatentImplementationRosterOperation(
                target=base_target,
                roster=roster_loc.line_reference,
                roster_name=roster_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


def _compact_class_display_name(
    indexed_class: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> str:
    if len(class_index.symbols_by_simple_name.get(indexed_class.simple_name, ())) <= 1:
        return indexed_class.simple_name
    return indexed_class.symbol


def _compact_concrete_descendants(
    class_index: CompactClassFamilyIndex,
    indexed_class: CompactIndexedClass,
) -> tuple[CompactIndexedClass, ...]:
    return concrete_descendants_of(class_index, indexed_class)


def _compact_manual_concrete_subclass_roster_candidates(
    context: _CompactConcreteFamilyContext,
    config: DetectorConfig,
) -> tuple[ManualConcreteSubclassRosterCandidate, ...]:
    class_index = context.class_index
    roots_by_symbol: dict[str, CompactManualSubclassRosterRoot] = {
        root.class_symbol: root for root in context.manual_subclass_roster_roots
    }
    candidates: list[ManualConcreteSubclassRosterCandidate] = []
    for indexed_class in sorted(
        class_index.classes_by_symbol.values(), key=lambda item: item.symbol
    ):
        root = roots_by_symbol.get(indexed_class.symbol)
        if root is None:
            continue
        descendants = tuple(
            descendant
            for symbol in class_index.descendant_symbols(indexed_class.symbol)
            if (descendant := class_index.class_for(symbol)) is not None
        )
        if len(descendants) < config.min_registration_sites:
            continue
        for compact_site in root.registration_sites:
            consumers = tuple(
                SourceLocation(file_path, line, symbol)
                for registry_name, line, symbol, file_path in root.consumer_locations
                if registry_name == compact_site.registry_name
            )
            if not consumers:
                continue
            registered_descendants = tuple(
                descendant
                for descendant in descendants
                if compact_site.selects_descendant(
                    descendant.direct_non_none_assignment_names,
                    descendant.is_abstract,
                )
            )
            if len(registered_descendants) < config.min_registration_sites:
                continue
            candidates.append(
                ManualConcreteSubclassRosterCandidate(
                    file_path=indexed_class.file_path,
                    line=root.init_subclass_line,
                    class_name=_compact_class_display_name(indexed_class, class_index),
                    registration_site=compact_site,
                    consumer_locations=consumers,
                    concrete_class_names=sorted_tuple(
                        _compact_class_display_name(descendant, class_index)
                        for descendant in registered_descendants
                    ),
                )
            )
    return tuple(candidates)


def _compact_descendant_key_values(
    descendants: tuple[CompactIndexedClass, ...], key_attr_name: str
) -> tuple[str, ...]:
    return sorted_tuple(
        {
            value
            for descendant in descendants
            for name, value in descendant.direct_constant_string_assignments
            if name == key_attr_name
        }
    )


def _compact_matched_latent_roster_key_attr(
    roster: LatentRosterObservation,
    key_values_by_attr: tuple[tuple[str, tuple[str, ...]], ...],
) -> tuple[str, LatentRosterMatch] | None:
    for key_attr_name, key_values in key_values_by_attr:
        match = roster.match(key_values)
        if match is not None:
            return key_attr_name, match
    return None


@dataclass(frozen=True)
class _LatentRosterBaseline:
    by_path: dict[str, CompactModuleClassProjection]
    class_index: CompactClassFamilyIndex
    candidates_by_root: dict[str, tuple[LatentImplementationRosterCandidate, ...]]
    root_authority_names: dict[str, frozenset[str]]
    all_candidates: tuple[LatentImplementationRosterCandidate, ...]


@ScanCache.cached
def _base_latent_roster_slots() -> dict[int, _LatentRosterBaseline]:
    return {}


def _latent_rosters_indexed(
    latent_rosters: tuple[LatentRosterObservation, ...],
) -> tuple[
    dict[str, list[tuple[int, LatentRosterObservation]]],
    list[tuple[int, LatentRosterObservation]],
]:
    rosters_by_first_member: dict[str, list[tuple[int, LatentRosterObservation]]] = (
        defaultdict(list)
    )
    empty_rosters: list[tuple[int, LatentRosterObservation]] = []
    for roster_idx, roster in LatentRosterObservation.implementation_rosters(
        latent_rosters
    ):
        if roster.member_names:
            rosters_by_first_member[roster.member_names[0]].append((roster_idx, roster))
        else:
            empty_rosters.append((roster_idx, roster))
    return rosters_by_first_member, empty_rosters


def _latent_roster_candidates_for_root(
    class_index: CompactClassFamilyIndex,
    indexed_class: CompactIndexedClass,
    min_descendants: int,
    rosters_by_first_member: dict[str, list[tuple[int, LatentRosterObservation]]],
    empty_rosters: list[tuple[int, LatentRosterObservation]],
) -> tuple[tuple[LatentImplementationRosterCandidate, ...], frozenset[str] | None]:
    if not is_effectively_abstract_class(class_index, indexed_class):
        return (), None
    has_registration_authority = _compact_family_has_registration_authority(
        class_index, indexed_class
    )
    descendants = _compact_concrete_descendants(class_index, indexed_class)
    if len(descendants) < min_descendants:
        return (), None
    concrete_class_names = sorted_tuple(
        _compact_class_display_name(descendant, class_index)
        for descendant in descendants
    )
    concrete_simple_names = sorted_tuple(
        descendant.simple_name for descendant in descendants
    )
    key_values_by_attr = tuple(
        (key_attr_name, key_values)
        for key_attr_name in InheritanceIdentityAttributeProjection.common_names(
            tuple(
                descendant.direct_non_none_assignment_names
                for descendant in descendants
            )
        )
        if len(
            key_values := _compact_descendant_key_values(
                descendants,
                key_attr_name,
            )
        )
        >= 2
    )
    authority_names_set: set[str] = set(concrete_class_names)
    authority_names_set.update(concrete_simple_names)
    for _, key_values in key_values_by_attr:
        authority_names_set.update(key_values)
    authority_names = frozenset(authority_names_set)
    matched_rosters: list[tuple[int, LatentRosterObservation]] = list(empty_rosters)
    for name in authority_names:
        bucket = rosters_by_first_member.get(name)
        if bucket is not None:
            matched_rosters.extend(bucket)
    if not matched_rosters:
        return (), authority_names
    if len(matched_rosters) > 1:
        matched_rosters.sort(key=lambda pair: pair[0])
    emitted: list[LatentImplementationRosterCandidate] = []
    display_name = _compact_class_display_name(indexed_class, class_index)
    base_location = SourceLocation(
        indexed_class.file_path, indexed_class.line, indexed_class.qualname
    )
    for _, roster in matched_rosters:
        key_attr_name: str | None = None
        match = roster.match(concrete_class_names) or roster.match(
            concrete_simple_names
        )
        if match is None:
            key_match = _compact_matched_latent_roster_key_attr(
                roster,
                key_values_by_attr,
            )
            if key_match is not None:
                key_attr_name, match = key_match
        if match is None:
            continue
        if has_registration_authority and match.coverage_ratio < 1.0:
            continue
        emitted.append(
            LatentImplementationRosterCandidate(
                file_path=roster.file_path,
                line=roster.line,
                class_name=display_name,
                roster=roster,
                match=match,
                concrete_class_names=concrete_class_names,
                key_attr_name=key_attr_name,
                base_location=base_location,
            )
        )
    return tuple(emitted), authority_names


def _most_specific_latent_roster_candidates(
    candidates: Sequence[LatentImplementationRosterCandidate],
) -> tuple[LatentImplementationRosterCandidate, ...]:
    """Keep only the most specific matched base class(es) for each source roster."""

    by_roster: dict[
        tuple[str, int, str, str], list[LatentImplementationRosterCandidate]
    ] = defaultdict(list)
    for candidate in candidates:
        roster = candidate.roster
        key = (roster.file_path, roster.line, roster.roster_name, roster.projection_role)
        by_roster[key].append(candidate)
    kept: list[LatentImplementationRosterCandidate] = []
    for group in by_roster.values():
        min_size = min(len(item.concrete_class_names) for item in group)
        kept.extend(
            item for item in group if len(item.concrete_class_names) == min_size
        )
    return tuple(kept)


def _compact_latent_implementation_roster_candidates(
    context: _CompactConcreteFamilyContext,
    config: DetectorConfig,
) -> tuple[LatentImplementationRosterCandidate, ...]:
    class_index = context.class_index
    min_descendants = config.min_family_cases
    cur_projs = context.projections
    if ScanCache.active() is not None and cur_projs:
        slots = _base_latent_roster_slots()
        base = slots.get(min_descendants)
        if base is not None:
            base_by_path = base.by_path
            cur_by_path = {p.file_path: p for p in cur_projs}
            changed = tuple(
                p for p in cur_projs if base_by_path.get(p.file_path) is not p
            )
            removed = tuple(
                p for path, p in base_by_path.items() if path not in cur_by_path
            )
            if not changed and not removed:
                return base.all_candidates
            if len(changed) + len(removed) <= 64:
                base_index = base.class_index
                dirty_roots: set[str] = set()
                changed_simple_names: set[str] = set()

                def _touch_class(sym: str, simple_name: str) -> None:
                    dirty_roots.add(sym)
                    dirty_roots.update(base_index.ancestor_symbols(sym))
                    dirty_roots.update(class_index.ancestor_symbols(sym))
                    dirty_roots.update(base_index.descendant_symbols(sym))
                    dirty_roots.update(class_index.descendant_symbols(sym))
                    old_multi = len(base_index.symbols_by_simple_name.get(simple_name, ())) > 1
                    new_multi = len(class_index.symbols_by_simple_name.get(simple_name, ())) > 1
                    if old_multi != new_multi:
                        changed_simple_names.add(simple_name)

                for p in removed:
                    for c in p.classes:
                        _touch_class(c.symbol, c.simple_name)
                for p in changed:
                    old_p = base_by_path.get(p.file_path)
                    if old_p is not None:
                        for c in old_p.classes:
                            _touch_class(c.symbol, c.simple_name)
                    for c in p.classes:
                        _touch_class(c.symbol, c.simple_name)
                for simple_name in changed_simple_names:
                    for sym in (
                        *base_index.symbols_by_simple_name.get(simple_name, ()),
                        *class_index.symbols_by_simple_name.get(simple_name, ()),
                    ):
                        dirty_roots.add(sym)
                        dirty_roots.update(base_index.ancestor_symbols(sym))
                        dirty_roots.update(class_index.ancestor_symbols(sym))

                changed_first_members: set[str] = set()
                empty_roster_changed = False

                def _record_rosters(rosters: tuple[LatentRosterObservation, ...]) -> None:
                    nonlocal empty_roster_changed
                    for _roster_idx, r in LatentRosterObservation.implementation_rosters(
                        rosters
                    ):
                        if r.member_names:
                            changed_first_members.add(r.member_names[0])
                        else:
                            empty_roster_changed = True

                for p in removed:
                    if p.latent_rosters:
                        _record_rosters(p.latent_rosters)
                for p in changed:
                    old_p = base_by_path.get(p.file_path)
                    if old_p is None:
                        if p.latent_rosters:
                            _record_rosters(p.latent_rosters)
                    elif old_p.latent_rosters != p.latent_rosters:
                        _record_rosters(old_p.latent_rosters)
                        _record_rosters(p.latent_rosters)

                if empty_roster_changed:
                    dirty_roots.update(base.root_authority_names)
                elif changed_first_members:
                    for root_sym, auth_names in base.root_authority_names.items():
                        if not auth_names.isdisjoint(changed_first_members):
                            dirty_roots.add(root_sym)

                candidates_by_root = dict(base.candidates_by_root)
                if dirty_roots:
                    rosters_by_first_member, empty_rosters = _latent_rosters_indexed(
                        context.latent_rosters
                    )
                    for sym in dirty_roots:
                        indexed = class_index.class_for(sym)
                        if indexed is None:
                            candidates_by_root.pop(sym, None)
                            continue
                        cands, _auth = _latent_roster_candidates_for_root(
                            class_index,
                            indexed,
                            min_descendants,
                            rosters_by_first_member,
                            empty_rosters,
                        )
                        if cands:
                            candidates_by_root[sym] = cands
                        else:
                            candidates_by_root.pop(sym, None)
                return _most_specific_latent_roster_candidates(
                    tuple(
                        cand
                        for sym in sorted(candidates_by_root)
                        for cand in candidates_by_root[sym]
                    )
                )

    rosters_by_first_member, empty_rosters = _latent_rosters_indexed(
        context.latent_rosters
    )
    candidates_by_root_full: dict[str, tuple[LatentImplementationRosterCandidate, ...]] = {}
    root_authority_names_full: dict[str, frozenset[str]] = {}
    all_candidates: list[LatentImplementationRosterCandidate] = []
    for indexed_class in sorted(
        class_index.classes_by_symbol.values(), key=lambda item: item.symbol
    ):
        cands, auth_names = _latent_roster_candidates_for_root(
            class_index,
            indexed_class,
            min_descendants,
            rosters_by_first_member,
            empty_rosters,
        )
        if auth_names is not None:
            root_authority_names_full[indexed_class.symbol] = auth_names
        if cands:
            candidates_by_root_full[indexed_class.symbol] = cands
            all_candidates.extend(cands)
    result = _most_specific_latent_roster_candidates(all_candidates)
    if ScanCache.active() is not None and len(cur_projs) >= 20:
        slots = _base_latent_roster_slots()
        if min_descendants not in slots:
            slots[min_descendants] = _LatentRosterBaseline(
                by_path={p.file_path: p for p in cur_projs},
                class_index=class_index,
                candidates_by_root=candidates_by_root_full,
                root_authority_names=root_authority_names_full,
                all_candidates=result,
            )
    return result


def _compact_predicate_selected_concrete_family_candidates(
    context: _CompactConcreteFamilyContext,
    config: DetectorConfig,
) -> tuple[PredicateSelectedConcreteFamilyCandidate, ...]:
    class_index = context.class_index
    candidates: list[PredicateSelectedConcreteFamilyCandidate] = []
    for indexed_class in sorted(
        class_index.classes_by_symbol.values(), key=lambda item: item.symbol
    ):
        if "_registered_types" not in indexed_class.direct_declared_member_names:
            continue
        descendants = _compact_concrete_descendants(class_index, indexed_class)
        if len(descendants) < config.min_registration_sites:
            continue
        concrete_class_names = sorted_tuple(
            _compact_class_display_name(descendant, class_index)
            for descendant in descendants
        )
        for (
            line,
            selector_method_name,
            predicate_method_name,
            context_param_name,
        ) in indexed_class.predicate_selected_methods:
            candidates.append(
                PredicateSelectedConcreteFamilyCandidate(
                    file_path=indexed_class.file_path,
                    line=line,
                    class_name=_compact_class_display_name(indexed_class, class_index),
                    selector_method_name=selector_method_name,
                    predicate_method_name=predicate_method_name,
                    context_param_name=context_param_name,
                    concrete_class_names=concrete_class_names,
                )
            )
    return tuple(candidates)


def _compact_parallel_mirrored_leaf_family_candidates(
    context: _CompactConcreteFamilyContext,
    config: DetectorConfig,
) -> tuple[ParallelMirroredLeafFamilyComponent, ...]:
    builder = context.parallel_mirrored_leaf_family_builder
    return builder.proven_components(
        min_shared_roles=max(
            builder.minimum_product_role_count,
            config.min_registration_sites,
        ),
    )


def _type_keyed_behavior_projection_components(
    repository: CompactClassRepositoryContext,
) -> tuple[TypeKeyedBehaviorProjectionComponent, ...]:
    builder = TypeKeyedBehaviorProjectionComponentBuilder.from_projections(
        repository.projections,
        repository.class_index,
    )
    return builder.proven_components()


def _enum_keyed_derived_map_facade_components(
    projections_by_family: dict[type[CollectedFamily], Sequence[object]],
) -> tuple[EnumKeyedDerivedMapFacadeComponent, ...]:
    facade_projections = EnumKeyedDerivedMapFacadeModuleProjectionFamily.modules_in(projections_by_family)
    class_projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
    exposure_authority = CompactRepositoryPublicExposureIndex(class_projections)
    return sorted_tuple(
        (
            component
            for projection in facade_projections
            for component in projection.components
            if all(
                exposure_authority.star_imports_exclude(
                    projection.module_name,
                    binding_name,
                )
                for binding_name in component.star_import_exclusion_names
            )
        ),
        key=lambda component: (
            component.file_path,
            component.enum_symbol,
            component.map_owner_symbol,
            component.map_method_name,
        ),
    )


def _compact_family_has_registration_authority(
    class_index: CompactClassFamilyIndex,
    indexed_class: CompactIndexedClass,
) -> bool:
    return any(
        candidate is not None and candidate.is_registration_authority
        for symbol in (
            indexed_class.symbol,
            *class_index.ancestor_symbols(indexed_class.symbol),
        )
        for candidate in (class_index.class_for(symbol),)
    )


class PredicateSelectedConcreteFamilyDetector(
    _CompactConcreteFamilyDetectorBase[PredicateSelectedConcreteFamilyCandidate],
):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(
        _target_has_predicate_selected_root
    )
    finding_spec = high_confidence_spec(
        PatternId.AUTO_REGISTER_META,
        "Predicate-selected concrete family should collapse into one metaclass-registry selector base",
        "The docs treat repeated scans over `registered_types()` plus `matches_*` predicates as family-selection framework logic. When a root class manually filters registered concrete descendants, enforces exactly one match, and then consumes the chosen subclass, the selection algorithm should live in one reusable `metaclass-registry` family base.",
        "single authoritative metaclass-registry predicate-selected concrete-family substrate",
        "registered concrete subclasses are manually scanned and cardinality-checked inside a family root",
        (
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.AUTHORITATIVE_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.PREDICATE_CHAIN,
            ObservationTag.REGISTRY_POPULATION,
        ),
    )

    def _candidates_from_compact_context(
        self,
        context: _CompactConcreteFamilyContext,
        config: DetectorConfig,
    ) -> Sequence[PredicateSelectedConcreteFamilyCandidate]:
        return _compact_predicate_selected_concrete_family_candidates(context, config)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(
            m
            for m in modules
            if includes_path(m.path) and "_registered_types" in m.source
        )
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        candidates: list[PredicateSelectedConcreteFamilyCandidate] = []
        for indexed_class in sorted(
            class_index.classes_by_symbol.values(), key=lambda item: item.symbol
        ):
            if indexed_class.file_path not in target_paths:
                continue
            if "_registered_types" not in indexed_class.direct_declared_member_names:
                continue
            descendants = _compact_concrete_descendants(class_index, indexed_class)
            if len(descendants) < config.min_registration_sites:
                continue
            concrete_class_names = sorted_tuple(
                _compact_class_display_name(descendant, class_index)
                for descendant in descendants
            )
            for (
                line,
                selector_method_name,
                predicate_method_name,
                context_param_name,
            ) in indexed_class.predicate_selected_methods:
                candidates.append(
                    PredicateSelectedConcreteFamilyCandidate(
                        file_path=indexed_class.file_path,
                        line=line,
                        class_name=_compact_class_display_name(
                            indexed_class, class_index
                        ),
                        selector_method_name=selector_method_name,
                        predicate_method_name=predicate_method_name,
                        context_param_name=context_param_name,
                        concrete_class_names=concrete_class_names,
                    )
                )
        return self._findings_for_candidates(tuple(candidates), config)

    def _finding_for_candidate(
        self, family_candidate: PredicateSelectedConcreteFamilyCandidate
    ) -> RefactorFinding:
        concrete_preview = ", ".join(family_candidate.concrete_class_names[:4])
        evidence = [family_candidate.evidence]
        evidence.extend(
            (
                SourceLocation(
                    family_candidate.file_path, family_candidate.line, class_name
                )
                for class_name in family_candidate.concrete_class_names[:3]
            )
        )
        return self.build_finding(
            (
                f"`{family_candidate.class_name}.{family_candidate.selector_method_name}` scans `registered_types()` and "
                f"predicate `{family_candidate.predicate_method_name}({family_candidate.context_param_name})` across "
                f"{len(family_candidate.concrete_class_names)} concrete leaves ({concrete_preview}) before manually choosing one match."
            ),
            tuple(evidence[:6]),
        )


class ParallelMirroredLeafFamilyDetector(
    _CompactConcreteFamilyDetectorBase[ParallelMirroredLeafFamilyComponent],
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(
        PatternId.AUTO_REGISTER_META,
        "Parallel mirrored leaf families should factor into a multiple-inheritance product",
        "Mirrored registered leaf catalogs repeat the same role behavior across domain roots. The role behavior belongs on one reusable mixin axis, while each domain root retains its nominal identity; concrete products compose those independent authorities through multiple inheritance.",
        "one authoritative role-behavior mixin axis composed with domain roots through multiple inheritance",
        "registered abstract roots own mirrored concrete leaf catalogs over the same contract method family",
        (
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.MRO_ORDERING,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.REGISTRY_POPULATION,
            ObservationTag.REPEATED_METHOD_ROLES,
        ),
    )

    def _candidates_from_compact_context(
        self,
        context: _CompactConcreteFamilyContext,
        config: DetectorConfig,
    ) -> Sequence[ParallelMirroredLeafFamilyComponent]:
        return _compact_parallel_mirrored_leaf_family_candidates(
            context,
            config,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        roots = tuple(
            indexed_class
            for indexed_class in class_index.classes_by_symbol.values()
            if "_registered_types" in indexed_class.direct_declared_member_names
            and indexed_class.abstract_method_names
        )
        if len(roots) < 2:
            return []
        involved_paths: set[str] = set()
        for root in roots:
            involved_paths.add(root.file_path)
            for sym in class_index.descendant_symbols(root.symbol):
                if (desc := class_index.class_for(sym)) is not None:
                    involved_paths.add(desc.file_path)
        if not (involved_paths & target_paths):
            return []
        projs = tuple(
            proj
            for mod in modules
            if mod.file_path in involved_paths
            for proj in collect_family_items(mod, CompactModuleClassProjectionFamily)
        )
        builder = ParallelMirroredLeafFamilyComponentBuilder.from_projections(
            projs, class_index=class_index
        )
        components = tuple(
            comp
            for comp in builder.proven_components(
                min_shared_roles=max(
                    builder.minimum_product_role_count,
                    config.min_registration_sites,
                )
            )
            if any(loc.file_path in target_paths for loc in comp.evidence_locations)
        )
        return self._findings_for_candidates(components, config)

    def _finding_for_candidate(
        self, mirrored_candidate: ParallelMirroredLeafFamilyComponent
    ) -> RefactorFinding:
        shared_preview = ", ".join(mirrored_candidate.shared_leaf_family_names[:4])
        contract_preview = ", ".join(mirrored_candidate.contract_method_names)
        root_names = tuple(root.simple_name for root in mirrored_candidate.roots)
        class_names = (
            *root_names,
            *(
                indexed_class.simple_name
                for indexed_class in mirrored_candidate.leaf_classes
            ),
        )
        evidence = mirrored_candidate.evidence_locations
        return self.build_finding(
            (
                f"{', '.join(f'`{root_name}`' for root_name in root_names)} expose "
                f"mirrored `{contract_preview}` leaf catalogs "
                f"across {len(mirrored_candidate.shared_leaf_family_names)} shared role families ({shared_preview})."
            ),
            evidence,
            authority_evidence=evidence[0],
            metrics=RegistrationMetrics.from_class_names(
                registration_site_count=len(mirrored_candidate.leaf_classes),
                registry_name="/".join(root_names),
                class_names=class_names,
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "parallel leaf-family factoring requires source context",
                (NeededInput.PROOF,),
            )
        authority_location = finding.authority_evidence
        if authority_location is None:
            return self.rejected_evaluation(
                "parallel leaf-family finding lacks authority evidence",
                (NeededInput.PROOF,),
            )
        try:
            snapshot = context.execution_snapshot()
            authority_target = snapshot.required_class_target_for_authority_evidence(
                authority_location
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-factor-parallel-leaf-family",
                reason=(
                    "Move exact role behavior to one authority per role and compose "
                    "each domain leaf through MRO."
                ),
            ).with_operation(
                FactorParallelMirroredLeafFamilyOperation(
                    target=SourceRewriteTarget(target_id=authority_target.target_id),
                    rationale="",
                )
            )
        )


class TypeKeyedBehaviorProjectionDetector(
    CompactClassRepositoryCandidateDetector[TypeKeyedBehaviorProjectionComponent],
    SsotAuthorityBoundaryDetector,
    DescentFindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(
        PatternId.TYPE_NAMESPACE_INJECTION,
        "Type-keyed behavior projection should descend to its nominal hierarchy",
        "An external registered class family repeats behavior for an injectively mapped type hierarchy. The mapped types already own the runtime distinction and MRO fallback, so their namespaces should own the behavior directly.",
        "behavior owned once by the mapped nominal type hierarchy and selected through ordinary MRO",
        "AutoRegister leaves duplicate one behavior contract while their registry keys reproduce an existing nominal type hierarchy",
        (
            CapabilityTag.SHARED_TYPE_NAMESPACE,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.MRO_ORDERING,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.REGISTRY_POPULATION,
            ObservationTag.REPEATED_METHOD_ROLES,
        ),
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> Sequence[TypeKeyedBehaviorProjectionComponent]:
        del config
        return context.cached(
            TypeKeyedBehaviorProjectionComponentBuilder,
            lambda: _type_keyed_behavior_projection_components(context),
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        if not any(
            cls.declares_autoregister_meta
            for cls in class_index.classes_by_symbol.values()
        ):
            return []
        headers = CompactModuleClassHeader.from_modules(tuple(modules))
        builder = TypeKeyedBehaviorProjectionComponentBuilder(
            class_index=class_index,
            class_reference_resolver=CompactClassReferenceResolver.from_index(
                headers, class_index
            ),
        )
        components = tuple(
            comp
            for comp in builder.proven_components()
            if any(loc.file_path in target_paths for loc in comp.evidence_locations)
        )
        return self._findings_for_candidates(components, config)

    def _finding_for_candidate(
        self,
        component: TypeKeyedBehaviorProjectionComponent,
    ) -> RefactorFinding:
        method_names = ", ".join(
            f"`{method_name}`" for method_name in component.behavior_method_names
        )
        return self.build_finding(
            (
                f"`{component.projection_root.simple_name}` maps {len(component.bindings)} "
                f"registered leaves onto `{component.target_root.simple_name}` and its "
                f"descendants while repeating {method_names}; the mapped type hierarchy "
                "already supplies the behavior dispatch relation."
            ),
            component.evidence_locations,
            projection_evidence=component.projection_evidence,
            authority_evidence=component.authority_evidence,
        )

    descent_types = (TypedMirror,)

    recipe_reason = (
        "Move behavior from the external type-keyed projection onto "
        "the nominal hierarchy that already owns its dispatch."
    )

    def target_evidence(
        self, finding: RefactorFinding, authority: SourceLocation
    ) -> SourceLocation:
        """The projection root the finding's first evidence names."""

        if not finding.evidence:
            raise ValueError("typed_mirror finding lacks projection-root evidence")
        return finding.evidence[0]


class EnumKeyedDerivedMapFacadeDetector(
    CompactMultiProjectionCandidateDetector[EnumKeyedDerivedMapFacadeComponent],
    SsotAuthorityBoundaryDetector,
    DescentFindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    finding_spec = high_confidence_spec(
        PatternId.NOMINAL_BOUNDARY,
        "Enum keying a map onto a class family restates that family",
        "A class-owned map pairs each enum member with a class while callers and a reverse query read classes back through the enum.",
        "the class family itself: indexing becomes the class, reverse queries iterate the family, the enum and map are deleted",
        "a typed derived map, reverse query, and direct indexed consumer prove the enum mirrors the family",
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_TYPE_NAMESPACE,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.REPEATED_METHOD_ROLES,
        ),
    )
    module_projection_families = (
        EnumKeyedDerivedMapFacadeModuleProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> Sequence[EnumKeyedDerivedMapFacadeComponent]:
        del context, config
        return _enum_keyed_derived_map_facade_components(projections_by_family)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_projections = tuple(
            proj
            for module in modules
            if includes_path(module.path)
            for proj in collect_family_items(
                module, EnumKeyedDerivedMapFacadeModuleProjectionFamily
            )
        )
        if not any(proj.components for proj in target_projections):
            return []
        class_projections = tuple(
            proj
            for module in modules
            for proj in collect_family_items(module, CompactModuleClassProjectionFamily)
        )
        components = _enum_keyed_derived_map_facade_components(
            {
                EnumKeyedDerivedMapFacadeModuleProjectionFamily: target_projections,
                CompactModuleClassProjectionFamily: class_projections,
            }
        )
        findings = [
            self._finding_for_candidate(component) for component in components
        ]
        return self._normalize_findings(findings, config)

    def _finding_for_candidate(
        self,
        component: EnumKeyedDerivedMapFacadeComponent,
    ) -> RefactorFinding:
        enum_name = component.enum_symbol.rsplit(".", maxsplit=1)[-1]
        owner_name = component.map_owner_symbol.rsplit(".", maxsplit=1)[-1]
        return self.build_finding(
            (
                f"`{owner_name}.{component.map_method_name}` is keyed by "
                f"`{enum_name}` while `{component.reverse_method_name}` and "
                f"{len(component.consumers)} direct consumer(s) interpret that "
                "enum identity outside its declaration."
            ),
            component.evidence_locations,
            projection_evidence=component.projection_evidence,
            authority_evidence=component.authority_evidence,
        )

    descent_types = (KeyedMirror,)

    recipe_reason = (
        "Delete the enum and its map; the class family they restate answers "
        "every lookup and reverse query."
    )


class ConcreteConfigFieldProbeDetector(
    ConfiguredModuleCollectorCandidateDetector[ConcreteConfigFieldProbeCandidate]
):
    candidate_collector = staticmethod(_concrete_config_field_probe_candidates)
    finding_spec = high_confidence_spec(
        PatternId.CONFIG_CONTRACTS,
        "Concrete config backend is probing fields outside its declared contract",
        "The docs say concrete config-backed implementations should rely on declared config fields, not reflective probing of attributes that are absent from the concrete config type. That usually means the backend is borrowing another family's contract instead of owning its own configuration boundary.",
        "fail-loud concrete config contract for one backend family",
        "one concrete backend probes fields that are not declared by its concrete config type",
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
        (
            ObservationTag.ATTRIBUTE_PROBE,
            ObservationTag.CONFIG_DISPATCH,
            ObservationTag.CLASS_FAMILY,
        ),
    )

    def _finding_for_candidate(
        self, probe_candidate: ConcreteConfigFieldProbeCandidate
    ) -> RefactorFinding:
        missing_fields = ", ".join(probe_candidate.missing_field_names)
        reflective_builtins = "/".join(probe_candidate.probe_builtin_names)
        return self.build_finding(
            (
                f"`{probe_candidate.class_name}.{probe_candidate.method_name}` probes undeclared `{probe_candidate.config_type_name}` "
                f"fields {missing_fields} through `{reflective_builtins}` on `{probe_candidate.config_attr_name}`."
            ),
            (probe_candidate.evidence,),
        )


@dataclass(frozen=True)
class ExactTypeGuardInheritanceRetreatCandidate:
    guard: CompactExactTypeGuard
    base_class: CompactIndexedClass
    descendant_classes: tuple[CompactIndexedClass, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.guard.file_path, self.guard.line, self.guard.qualname),
            SourceLocation(
                self.base_class.file_path,
                self.base_class.line,
                self.base_class.simple_name,
            ),
            *(
                SourceLocation(
                    descendant.file_path,
                    descendant.line,
                    descendant.simple_name,
                )
                for descendant in self.descendant_classes[:4]
            ),
        )


def _exact_type_guard_candidates_from_compact_projections(
    projections: Sequence[CompactModuleClassProjection],
    *,
    class_index: CompactClassFamilyIndex | None = None,
) -> tuple[ExactTypeGuardInheritanceRetreatCandidate, ...]:
    if class_index is None:
        class_index = build_compact_class_family_index(projections)
    resolver = CompactClassReferenceResolver.from_index(projections, class_index)
    candidates: list[ExactTypeGuardInheritanceRetreatCandidate] = []
    for projection in projections:
        for guard in projection.exact_type_guards:
            base_symbol = resolver.symbol_for(
                module_name=projection.module_name,
                reference_parts=guard.type_reference_parts,
            )
            if base_symbol is None:
                continue
            base_class = class_index.class_for(base_symbol)
            if base_class is None or base_class.is_final:
                continue
            descendants = tuple(
                descendant
                for descendant_symbol in class_index.descendant_symbols(base_symbol)
                if (descendant := class_index.class_for(descendant_symbol)) is not None
            )
            if not descendants:
                continue
            candidates.append(
                ExactTypeGuardInheritanceRetreatCandidate(
                    guard=guard,
                    base_class=base_class,
                    descendant_classes=descendants,
                )
            )
    return sorted_tuple(
        candidates,
        key=lambda candidate: (
            candidate.guard.file_path,
            candidate.guard.line,
            candidate.guard.qualname,
            candidate.base_class.symbol,
        ),
    )


class ExactTypeGuardInheritanceRetreatDetector(
    CompactClassRepositoryCandidateDetector[ExactTypeGuardInheritanceRetreatCandidate],
):
    supports_focused_report_scope = True
    finding_spec = high_confidence_certified_spec(
        PatternId.NOMINAL_INTERFACE_WITNESS,
        "Exact-type boundary guard conflicts with nominal descendants",
        "A fail-loud boundary accepts exactly one class while the resolved inheritance graph declares descendants of that class. The source proves two incompatible membership surfaces, but not which declaration is wrong: the boundary may need nominal membership, or the hierarchy may not represent substitutability. The owning declaration must resolve that contract.",
        "one declared boundary-membership contract consistent with the nominal class graph",
        "exact concrete-type validation and a resolved base-to-descendant edge declare incompatible membership sets",
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.DATAFLOW_ROOT,
            ObservationTag.PARTIAL_VIEW,
        ),
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ExactTypeGuardInheritanceRetreatCandidate, ...]:
        del config
        return _exact_type_guard_candidates_from_compact_projections(
            context.projections,
            class_index=context.class_index,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_base_names: set[str] = set()
        if any("class " in m.source for m in target_modules):
            for sym, indexed in class_index.classes_by_symbol.items():
                if indexed.file_path not in target_paths:
                    continue
                if not indexed.is_final and class_index.children_by_symbol.get(sym):
                    target_base_names.add(indexed.simple_name)
                for anc_sym in class_index.ancestor_symbols(sym):
                    anc = class_index.class_for(anc_sym)
                    if anc is not None and not anc.is_final:
                        target_base_names.add(anc.simple_name)
        base_tokens = tuple(sorted(target_base_names))
        candidate_modules: list[ParsedModule] = []
        for mod in modules:
            src = mod.source
            if "type(" not in src and "__class__" not in src:
                continue
            if mod.file_path in target_paths or any(
                tok in src for tok in base_tokens
            ):
                candidate_modules.append(mod)
        if not candidate_modules:
            return []
        projs = tuple(
            proj
            for mod in candidate_modules
            for proj in collect_family_items(mod, CompactModuleClassProjectionFamily)
        )
        candidates = tuple(
            cand
            for cand in _exact_type_guard_candidates_from_compact_projections(
                projs, class_index=class_index
            )
            if any(loc.file_path in target_paths for loc in cand.evidence)
        )
        return self._findings_for_candidates(candidates, config)

    def _finding_for_candidate(
        self,
        candidate: ExactTypeGuardInheritanceRetreatCandidate,
    ) -> RefactorFinding:
        guard = candidate.guard
        descendants = ", ".join(
            descendant.simple_name for descendant in candidate.descendant_classes[:6]
        )
        return self.build_finding(
            (
                f"`{guard.qualname}` enforces `{guard.expression}` "
                f"against base `{candidate.base_class.simple_name}`, but the resolved "
                f"inheritance graph contains descendant(s) {descendants}."
            ),
            candidate.evidence,
            metrics=HierarchyCandidateMetrics(
                duplicate_group_count=1,
                class_count=1 + len(candidate.descendant_classes),
            ),
        )


def _source_spelled_elif(lines: list[str], line: int) -> bool:
    """Disambiguate AST-identical elif and else/if using original source."""
    return bool(re.match(r"\s*elif\b", lines[line - 1]))


def _following_original_statements(
    parent: ast.AST, root: ast.If
) -> tuple[ast.stmt, ...]:
    """Retain block siblings after a ladder; do not infer they are its fallback."""
    for _field, value in ast.iter_fields(parent):
        if isinstance(value, list) and any(statement is root for statement in value):
            position = next(i for i, statement in enumerate(value) if statement is root)
            return tuple(
                statement
                for statement in value[position + 1:]
                if isinstance(statement, ast.stmt)
            )
    return ()


class StringLiteralDispatchOwnershipLeadDetector(
    PerModuleIssueDetector,
    LiteralDispatchLeadRecipeSynthesizer,
):
    """Retain original ordered cases, including guards the matcher cannot bind.

    The shared syntax index and literal matcher own parsing/recognition. Unlike
    compact literal observations, the original if/elif chain keeps intervening
    membership/compound guards, chain-local else and trailing siblings as OPEN rows.
    AST's identical shape for `elif` and `else: if` must not invent one ladder.
    """

    finding_spec = finding_spec_template(
        PatternId.SOURCE_BACKED_DISPATCH_LEAD,
        "String case ladder is a candidate for case ownership",
        "Original ordered string cases suggest a possible behavior-bearing family. If the domain contract admits those variants and behavior, the destination is concrete case-owned subclasses of a public ABC with shared implementation inherited, not another enum-plus-switch. Source syntax alone does not establish the family, input domain, binding, effects or equivalence.",
        "candidate case ownership and a source-bound whole-migration decision; no automatic async or method recipe",
        "original string case comparisons in one source-spelled if/elif ladder; required and forbidden case-consumer pairs remain OPEN",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.LITERAL_ID_DISPATCH, ObservationTag.PARTIAL_VIEW),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        index = module.syntax_index
        lines = module.source.splitlines()
        findings: list[RefactorFinding] = []
        for node_index, root in index.indexed_nodes_of_type(ast.If):
            parent = index.parent_node(node_index)
            if (
                isinstance(parent, ast.If)
                and len(parent.orelse) == 1
                and parent.orelse[0] is root
                and _source_spelled_elif(lines, root.lineno)
            ):
                continue
            chain: list[ast.If] = [root]
            current = root
            while len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If):
                following = current.orelse[0]
                if not _source_spelled_elif(lines, following.lineno):
                    break
                chain.append(following)
                current = following
            if len(chain) < 2:
                continue
            axis_fingerprint: str | None = None
            axis_expression: str | None = None
            literal_cases: list[str] = []
            unresolved: list[str] = []
            for branch, item in enumerate(chain, start=1):
                matched = LITERAL_DISPATCH_CASE_MATCHER.match(item.test, str)
                if matched is None:
                    original_test = module.source_segment(item.test)
                    unresolved.append(f"branch {branch}: {original_test or ast.unparse(item.test)}")
                    continue
                fingerprint, expression, literal_case = matched
                if axis_fingerprint is None:
                    axis_fingerprint, axis_expression = fingerprint, expression
                if fingerprint != axis_fingerprint:
                    original_test = module.source_segment(item.test)
                    unresolved.append(f"branch {branch}: {original_test or ast.unparse(item.test)}")
                    continue
                literal_cases.append(literal_case)
            if len(literal_cases) < config.min_string_cases:
                continue
            assert axis_expression is not None
            symbol = index.lexical_symbol(node_index)
            chain_else = tuple(current.orelse)
            trailing = (
                ()
                if parent is None
                else _following_original_statements(parent, root)
            )
            evidence = tuple(
                SourceLocation(module.file_path, item.lineno, symbol)
                for item in (*chain, *chain_else, *trailing)
            )
            findings.append(
                self.build_finding(
                    f"source-ordered string cases {tuple(literal_cases)} on `{axis_expression}` in {symbol}; "
                    f"unmatched original guards (including root) {tuple(unresolved)}; "
                    f"chain-local else rows {len(chain_else)}, "
                    f"else_nested_if {any(isinstance(item, ast.If) for item in chain_else)} OPEN, "
                    f"trailing sibling rows {len(trailing)} OPEN; "
                    "binding, effects and domain relation OPEN.",
                    evidence,
                    metrics=DispatchCountMetrics.from_literal_family(
                        axis_expression, tuple(literal_cases)
                    ),
                )
            )
        return findings


@dataclass(frozen=True)
class _OriginalGuardedStringCase:
    line: int
    root_line: int
    axis: str
    literal_case: str
    is_guarded: bool
    source_test: str

    def location(self, module: ParsedModule, symbol: str) -> SourceLocation:
        return SourceLocation(module.file_path, self.line, symbol)


class GuardedStringCaseOwnershipLeadDetector(
    PerModuleIssueDetector,
    LiteralDispatchLeadRecipeSynthesizer,
):
    """Surface selected direct conjunctive cases, not a closed event inventory.

    The original AST index owns source order and lexical scope. Only one
    direct string equality within an And test is recognized at each site;
    other tests can be missed. Every selected test retains its original source
    and root; full source closure, short-circuit behavior and effects are OPEN.
    """

    finding_spec = finding_spec_template(
        PatternId.SOURCE_BACKED_DISPATCH_LEAD,
        "Selected guarded string cases suggest a variant ownership question",
        "Repeated kind checks inside guarded event handling can indicate behavior separated from its nominal variant. For an admitted behavior-bearing family, concrete variants own facts and behavior under a public ABC and inherit shared implementation; independent guards, order and effects cannot be erased from this observation.",
        "selected source-backed guarded case sites; full source coverage, domain relation, effects and any whole-migration recipe remain OPEN",
        "original equality conjuncts grouped by lexical source owner and axis, without equating distinct decision roots",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.LITERAL_ID_DISPATCH, ObservationTag.PARTIAL_VIEW),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        index = module.syntax_index
        lines = module.source.splitlines()
        # Preserve original whole tests and roots even though only selected
        # direct conjuncts are recognized; this is not an exhaustive inventory.
        groups: dict[
            tuple[ast.AST, str, str],
            list[_OriginalGuardedStringCase],
        ] = defaultdict(list)
        for node_index, node in index.indexed_nodes_of_type(ast.If):
            is_guarded = isinstance(node.test, ast.BoolOp) and isinstance(
                node.test.op, ast.And
            )
            comparisons = node.test.values if is_guarded else (node.test,)
            ancestors = index.ancestor_nodes(node_index)
            symbol = index.lexical_symbol(node_index)
            owner = next(
                (
                    ancestor
                    for ancestor in reversed(ancestors)
                    if isinstance(ancestor, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                module.module,
            )
            root: ast.If = node
            parent = index.parent_by_node.get(root)
            while (
                isinstance(parent, ast.If)
                and len(parent.orelse) == 1
                and parent.orelse[0] is root
                and _source_spelled_elif(lines, root.lineno)
            ):
                root = parent
                parent = index.parent_by_node.get(root)
            matches = tuple(
                matched
                for comparison in comparisons
                if (matched := LITERAL_DISPATCH_CASE_MATCHER.match(comparison, str))
                is not None
            )
            # Two kind equalities in one conjunction are not two alternative
            # cases. Keep that test outside this narrow grouped candidate.
            if len(matches) != 1:
                continue
            fingerprint, expression, literal_case = matches[0]
            groups[(owner, symbol, fingerprint)].append(
                _OriginalGuardedStringCase(
                    node.lineno,
                    root.lineno,
                    expression,
                    literal_case,
                    is_guarded,
                    module.source_segment(node.test)
                    or ast.unparse(node.test),
                )
            )
        findings: list[RefactorFinding] = []
        for (_owner, symbol, _fingerprint), entries in groups.items():
            if not any(entry.is_guarded for entry in entries):
                continue
            if len({entry.literal_case for entry in entries}) < max(
                2, config.min_string_cases
            ):
                continue
            ordered = sorted(entries, key=lambda entry: entry.line)
            evidence = tuple(entry.location(module, symbol) for entry in ordered)
            cases = tuple(entry.literal_case for entry in ordered)
            root_ordinals = {
                root_line: ordinal
                for ordinal, root_line in enumerate(
                    sorted({entry.root_line for entry in ordered}), start=1
                )
            }
            roots = tuple(root_ordinals[entry.root_line] for entry in ordered)
            guarded_tests = tuple(
                position
                for position, entry in enumerate(ordered, start=1)
                if entry.is_guarded
            )
            original_tests = tuple(entry.source_test for entry in ordered)
            findings.append(
                self.build_finding(
                    f"selected string cases {cases} on `{ordered[0].axis}` in {symbol}; "
                    f"decision root of each test {roots}, conjunctive guards at tests {guarded_tests}, "
                    f"original whole tests {original_tests}; "
                    "unselected source tests, short-circuit reachability, effects, "
                    "priority, binding and domain relation OPEN.",
                    evidence,
                    metrics=DispatchCountMetrics.from_literal_family(ordered[0].axis, cases),
                )
            )
        return findings


class NumericLiteralDispatchDetector(
    PerModuleIssueDetector,
    LiteralDispatchFindingRecipeSynthesizer,
):
    finding_spec = certified_spec(
        PatternId.CLOSED_FAMILY_DISPATCH,
        "Closed-family dispatch expressed through numeric IDs",
        "The docs treat repeated numeric pattern or mode IDs the same way as magic strings: the domain axis is real but undeclared. Replace the literal-ID branches with a nominal family keyed by a stable axis; if the cases select behavior, prefer an auto-registered family over a handwritten lookup table.",
        "closed-family dispatch with stable nominal keys and auto-registered type authority for behavioral cases",
        "same dispatch role repeated through numeric literal comparisons",
        (
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.AUTHORITATIVE_DISPATCH,
        ),
        (
            ObservationTag.LITERAL_ID_DISPATCH,
            ObservationTag.PARTIAL_VIEW,
        ),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        return LITERAL_DISPATCH_FINDING_FACTORY.findings(
            self,
            module,
            config,
            NumericLiteralDispatchObservationFamily,
            case_summary_label="numeric cases",
            relation_case_label="numeric literal cases",
        )


@dataclass(frozen=True)
class MirroredImportFallbackCandidate(LineWitnessCandidate):
    imported_modules: tuple[str, ...]
    imported_name_count: int

    @property
    def witness_name(self) -> str:
        return "mirrored import fallback"


def _import_from_signature(
    statement: ast.stmt,
) -> tuple[str, tuple[tuple[str, str | None], ...], int] | None:
    if isinstance(statement, ast.ImportFrom):
        for import_module in import_modules(statement):
            return (
                import_module,
                tuple(((alias.name, alias.asname) for alias in statement.names)),
                statement.level,
            )
    return None


def _is_import_error_handler(handler: ast.ExceptHandler) -> bool:
    for exception_type in exception_types(handler):
        if isinstance(exception_type, ast.Name):
            return exception_type.id == "ImportError"
        return isinstance(exception_type, ast.Tuple) and any(
            isinstance(item, ast.Name) and item.id == "ImportError"
            for item in exception_type.elts
        )
    return False


def _mirrored_import_fallback_candidates(
    module: ParsedModule,
) -> tuple[MirroredImportFallbackCandidate, ...]:
    candidates: list[MirroredImportFallbackCandidate] = []
    for statement in statements_without_docstring(module.module.body):
        if not isinstance(statement, ast.Try) or not statement.handlers:
            continue
        relative_imports = tuple(
            (
                signature
                for body_statement in statement.body
                if (signature := _import_from_signature(body_statement)) is not None
            )
        )
        if not relative_imports or len(relative_imports) != len(statement.body):
            continue
        if not all((level > 0 for _, _, level in relative_imports)):
            continue
        for handler in statement.handlers:
            if not _is_import_error_handler(handler):
                continue
            absolute_imports = tuple(
                (
                    signature
                    for body_statement in handler.body
                    if (signature := _import_from_signature(body_statement)) is not None
                )
            )
            if len(absolute_imports) != len(handler.body):
                continue
            normalized_relative = tuple(
                (module_name, names) for module_name, names, _ in relative_imports
            )
            normalized_absolute = tuple(
                (
                    (module_name, names)
                    for module_name, names, level in absolute_imports
                    if level == 0
                )
            )
            if normalized_relative != normalized_absolute:
                continue
            candidates.append(
                MirroredImportFallbackCandidate(
                    file_path=module.file_path,
                    line=statement.lineno,
                    imported_modules=tuple(
                        (module_name for module_name, _, _ in relative_imports)
                    ),
                    imported_name_count=sum(
                        (len(names) for _, names, _ in relative_imports)
                    ),
                )
            )
            break
    return tuple(candidates)


class MirroredImportFallbackDetector(
    ModuleCollectorCandidateDetector[MirroredImportFallbackCandidate]
):
    candidate_collector = staticmethod(_mirrored_import_fallback_candidates)
    finding_spec = high_confidence_spec(
        PatternId.LOCAL_VALUE_AUTHORITY,
        "Mirrored import fallback should collapse to one import authority",
        "A try/except ImportError block that repeats the same imports once relatively and once absolutely keeps two synchronized import surfaces. Prefer one package bootstrap or import adapter so direct-script and package execution share the same import authority.",
        "single import authority for package and direct-script execution",
        "relative and absolute import lists are mirrored across an ImportError fallback",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.UNIT_RATE_COHERENCE,
        ),
        (
            ObservationTag.NORMALIZED_AST,
            ObservationTag.PARTIAL_VIEW,
        ),
    )

    def _finding_for_candidate(
        self, import_candidate: MirroredImportFallbackCandidate
    ) -> RefactorFinding:
        module_summary = ", ".join(import_candidate.imported_modules)
        return self.build_finding(
            (
                f"{import_candidate.file_path} mirrors {import_candidate.imported_name_count} imported names "
                f"from {module_summary} across relative and absolute ImportError branches."
            ),
            (import_candidate.evidence,),
            metrics=MappingMetrics(
                mapping_site_count=2,
                field_count=import_candidate.imported_name_count,
                mapping_name="mirrored import fallback",
                field_names=import_candidate.imported_modules,
            ),
        )


class ScopedShapeWrapperDetector(PerModuleIssueDetector):
    finding_spec = high_confidence_certified_spec(
        PatternId.SHARED_ALGORITHM_AUTHORITY,
        "Parallel guarded wrappers and specs should become a polymorphic family",
        "Parallel wrapper functions plus parallel spec declarations mean the code already has a hidden strategy family, but it is encoded as duplicated procedural glue. The docs prefer moving the shared algorithm into an ABC and letting polymorphic spec classes own the node family differences.",
        "single authoritative polymorphic wrapper/spec family",
        "same node-guarded wrapper skeleton repeated across multiple wrapper/spec pairs",
        (
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.SCOPED_SHAPE_WRAPPER,
            ObservationTag.NORMALIZED_AST,
        ),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        wrapper_pairs = _guarded_wrapper_spec_pairs(module)
        if len(wrapper_pairs) < 2:
            return []
        evidence_items = [
            SourceLocation(module.file_path, pair.spec_line, pair.spec_name)
            for pair in wrapper_pairs[:6]
        ]
        evidence_items.extend(
            (
                SourceLocation(module.file_path, pair.function_line, pair.function_name)
                for pair in wrapper_pairs[:6]
            )
        )
        evidence = tuple(
            sorted(evidence_items, key=lambda item: (item.line, item.symbol))[:8]
        )
        function_names = ", ".join(pair.function_name for pair in wrapper_pairs)
        spec_names = ", ".join(pair.spec_name for pair in wrapper_pairs)
        node_families = ", ".join(
            sorted({"/".join(pair.node_types) for pair in wrapper_pairs})
        )
        return [
            self.build_finding(
                f"{module.path} encodes guarded wrapper functions {function_names} and specs {spec_names} as parallel wrapper/spec pairs over node families {node_families}.",
                evidence,
            )
        ]


class ForeignFamilySiteDetector(
    CompactModuleProjectionDetectorMixin[ForeignFamilySiteModule],
    ForeignFamilySiteFindingRecipeSynthesizer,
):
    """Report, per declared family, the sites its recipe can move onto it."""

    finding_message: ClassVar[str]
    family_root_owner: ClassVar[type[ForeignFamily] | type[ForeignAdapter]] = ForeignAdapter

    @classmethod
    def applicable_family_roots(cls) -> frozenset[str]:
        """Top-level package roots declaring concrete families this detector can emit."""

        return frozenset(
            family.import_path().partition(".")[0]
            for family in cls.family_root_owner.concrete_families()
        )

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        scanned_roots = frozenset(
            module.module_name.partition(".")[0] for module in modules
        )
        if scanned_roots.isdisjoint(type(self).applicable_family_roots()):
            return []
        return super()._collect_findings(modules, config)

    def _findings_from_compact_projections(
        self,
        projections: Sequence[ForeignFamilySiteModule],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        scanned_roots = frozenset(
            projection.module_name.partition(".")[0] for projection in projections
        )
        sites_by_family: dict[str, list[ForeignFamilySiteShape]] = defaultdict(list)
        for projection in projections:
            for site in projection.sites:
                family_root = site.family.partition(".")[0]
                if family_root not in scanned_roots:
                    continue
                sites_by_family[site.family].append(site)
        return [
            self.build_finding(
                self.finding_message.format(
                    count=len(sites),
                    modules=len({site.file_path for site in sites}),
                    family=family,
                ),
                tuple(
                    SourceLocation(site.file_path, site.lineno, site.symbol)
                    for site in sorted(
                        sites, key=lambda site: (site.file_path, site.lineno)
                    )
                ),
            )
            for family, sites in sorted(sites_by_family.items())
        ]


class ForeignFamilyRoutableFilterDetector(
    ForeignFamilySiteDetector,
    ForeignFamilySiteFindingRecipeSynthesizer,
    ForeignFamilyRoutingConcept,
):
    """Find filters that restate the classes a declared foreign family owns."""

    module_projection_family = ForeignFamilyFilterModuleFamily
    family_root_owner = ForeignFamily
    finding_message = (
        "{count} filter site(s) in {modules} module(s) test exactly the classes "
        "of `{family}`; each can iterate `.within(...)` on it instead of "
        "restating the type test."
    )

    finding_spec = certified_spec(
        PatternId.FOREIGN_FAMILY_ROUTABLE_FILTER,
        "Filters restate a declared foreign family's classes",
        "A declared foreign family owns its members and the one type test on them. A filter that tests exactly those classes again restates the family instead of iterating it.",
        "filters routed through the declared family that owns their tested classes",
        "loop or comprehension filters whose tested class set equals one declared concrete family's members",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    operation_type = RouteForeignFamilyFilterOperation

    site_family = ForeignFamilyFilterModuleFamily

    recipe_id_suffix = "route-foreign-family-filter"

    recipe_reason = (
        "Filters testing exactly a declared family's classes iterate "
        "`Family.within(...)` instead of restating the type test."
    )


class ForeignAdapterBindChainDetector(
    ForeignFamilySiteDetector,
    ForeignFamilySiteFindingRecipeSynthesizer,
    ForeignAdapterBindChainConcept,
):
    """Find bind chains that restate what a declared adapter family computes."""

    module_projection_family = ForeignAdapterBindChainModuleFamily
    finding_message = (
        "{count} bind chain(s) in {modules} module(s) read, class by class, "
        "what the properties of `{family}` already compute; each can decode "
        "once with `.decoded(...)` and read those properties."
    )

    finding_spec = certified_spec(
        PatternId.FOREIGN_ADAPTER_BIND_CHAIN,
        "Bind chains restate a declared adapter family's properties",
        "A declared adapter family answers one question about every class it adapts. An isinstance chain that binds the same locals from each class re-derives those answers arm by arm instead of asking the adapter.",
        "bind chains folded into one decode and the adapter properties that already compute their values",
        "isinstance chains over exactly one adapter family's classes whose arms bind names to the adapter properties' bodies",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    operation_type = FoldAdapterBindChainOperation

    site_family = ForeignAdapterBindChainModuleFamily

    recipe_id_suffix = "fold-adapter-bind-chain"

    recipe_reason = (
        "Bindings read class by class from foreign nodes become property reads "
        "of the adapter family that already implements them."
    )


class StaticProjectionAdapterCallDetector(
    ForeignFamilySiteDetector,
    ForeignFamilySiteFindingRecipeSynthesizer,
    StaticProjectionAdapterConcept,
):
    """Find static projection calls that a declared adapter family answers."""

    module_projection_family = StaticProjectionCallModuleFamily
    finding_message = (
        "{count} static projection call(s) in {modules} module(s) ask what the "
        "properties of `{family}` already answer; each can decode once with "
        "`.decoded(...)` and read the property of the same name."
    )

    finding_spec = certified_spec(
        PatternId.STATIC_PROJECTION_ADAPTER_CALL,
        "Static projection calls restate a declared adapter family's properties",
        "A static projection class re-matches the node kinds in every method. A declared adapter family answers each of those questions as a property per kind, so the call can ask the adapter instead.",
        "static projection calls rewritten to property reads of the adapter family that answers the same question",
        "calls of a loaded class whose public callables are all properties of one adapter family, with one positional argument",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    operation_type = ProjectStaticCallsToAdapterOperation

    site_family = StaticProjectionCallModuleFamily

    recipe_id_suffix = "project-static-calls-to-adapter"

    recipe_reason = (
        "Calls of a static projection class read the property of the same "
        "name on the adapter family that already answers that question."
    )

    @classmethod
    def operation_scope(
        cls, file_path: str, site: ForeignFamilySiteShape
    ) -> tuple[str, ...]:
        """One operation per module and projector: it owns the module's imports."""

        return (file_path, site.projector, site.family)

    @classmethod
    def checked_operation(
        cls,
        snapshot: CodemodSelectorContext,
        file_path: str,
        site: StaticProjectionSiteShape,
    ) -> SourceReprovedOperation:
        (target_id,) = SourceIndexTargetSelector(
            node_kinds=(AstTargetNodeKind.MODULE,), file_paths=(file_path,)
        ).target_ids(snapshot)
        operation = cls.operation_type(
            target=SourceRewriteTarget(target_id=target_id),
            projector=site.projector,
            family=site.family,
        )
        operation.source_edits_from_snapshot(snapshot.execution_snapshot())
        return operation
