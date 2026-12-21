"""Semantic-descent graph for nominal authority and mirror detection.

The descent graph separates three concerns that older detectors often mixed
together: the nominal owner of a semantic fact, presentation-level projections
of those facts, and the certificate explaining whether a projection is derived
or mirrored.  Detectors can then report descent failures without hardcoding one
surface form at a time.
"""

from __future__ import annotations

import ast
import hashlib
import heapq
import keyword
import os
import pickle
import re
import tempfile
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from enum import Flag, StrEnum, auto
from functools import cached_property, lru_cache
from itertools import groupby
from pathlib import Path
from typing import ClassVar, Generic, TypeAlias, TypeVar, cast

from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.resident_store import sheddable_lru_cache

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_families.parsed_index import (
    ClassFamilyIndex,
    IndexedClass,
    ClassFamilyIndexBuilder,
    ModuleClassReferenceResolver,
)
from nominal_refactor_advisor.class_symbols import iter_class_definitions
from nominal_refactor_advisor.foreign_family import (
    CallExpression,
    ElementDisplay,
    FunctionDefinition,
    NameExpression,
    NestedScope,
    ReturnStatement,
)
from nominal_refactor_advisor.interpreter import PythonVersion
from nominal_refactor_advisor.assignment_projection import (
    SingleAssignmentAndValueNameProjection,
)
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    NoStatementValue,
    StatementValue,
    StatementValueQuestion,
    SuppliedValue,
)
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.ast_tools import (
    AstFreeCollectedFamily,
    StableCacheDigest,
    fast_portable_cache_digest,
    ClassFunctionStackNodeVisitor,
    CollectedFamily,
    CollectedFamilyDemand,
    CompactModuleIdentity,
    ParsedModule,
    ParsedModuleSet,
    PythonModuleInputs,
    PythonSourcePathPolicy,
    python_module_path_identities_for_roots,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.cache_checkout import (
    CacheCheckoutPathError,
    checkout_relative_path,
    inferred_checkout_roots,
    presentation_root_texts,
    rebase_checkout_path,
)
from nominal_refactor_advisor.cache_paths import default_semantic_descent_cache_dir
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.class_index import (
    ClassDeclaration,
    ClassDeclarationIndex,
    CompactCallableMemberDeclaration,
    DefinedOrAbsent,
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    build_compact_class_family_index,
)
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    EmptyDefaultStringPayloadValueCodec,
    OptionalStrEnumPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.collection_algebra import (
    UniqueIdentityIndexAuthority,
    sorted_tuple,
)
from nominal_refactor_advisor.deadline import scan_deadline_checkpoint
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY
from nominal_refactor_advisor.export_tools import PYTHON_PUBLIC_EXPORT_ASSIGNMENT
from nominal_refactor_advisor.implementation_identity import (
    ImplementationSource,
    implementation_module_names,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.json_reports import (
    DataclassJsonReport,
    SemanticRecord,
    json_report_alias,
)
from nominal_refactor_advisor.models import (
    FindingMetrics,
    MappingMetrics,
    RefactorFinding,
    RegistrationMetrics,
    SemanticMirrorMetricRelation,
)
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.record_checks import DeclaredTypeCheckModule
from nominal_refactor_advisor.registry_identity import (
    AutoRegisterClassAuthority,
    class_name_registry_key,
)
from nominal_refactor_advisor.semantic_identity import (
    SemanticRoleIdentityToken,
    semantic_identifier_token_projection_project,
)
from nominal_refactor_advisor.source_identity import resolved_source_path_text
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

_SEMANTIC_STRING_LITERAL_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]*$")
_CLASS_SUFFIXES = (
    "Detector",
    "Candidate",
    "Handler",
    "Adapter",
    "Renderer",
    "Operation",
    "Strategy",
    "Authority",
    "Report",
    "Config",
    "Payload",
    "Record",
    "Spec",
)
SemanticClassFamilyIndex: TypeAlias = ClassFamilyIndex | CompactClassFamilyIndex
IndexedClassDeclarationT = TypeVar(
    "IndexedClassDeclarationT",
    bound=ClassDeclaration,
)


class SemanticAuthorityKind(StrEnum):
    """Nominal owner categories that can anchor semantic facts."""

    CLASS_FAMILY = (
        "class_family",
        True,
        "derived class-family registry or polymorphic dispatch",
        "members",
        "derive it by iterating the authority registry or subclass family instead "
        "of maintaining a parallel presentation surface",
    )
    AUTOREGISTER_FAMILY = (
        "autoregister_family",
        True,
        "derived class-family registry or polymorphic dispatch",
        "members",
        "derive it by iterating the AutoRegisterMeta registry instead of "
        "maintaining a parallel presentation surface",
    )
    DATACLASS_SCHEMA = (
        "dataclass_schema",
        False,
        "dataclass-schema-derived projection",
        "fields",
        "derive it from dataclass fields through a declaration-owned projection",
    )
    ENUM = (
        "enum",
        False,
        "enum-derived case table or enum-owned behavior",
        "members",
        "derive it by iterating enum members or move behavior onto the enum cases",
    )
    FINDING_DECLARED_AUTHORITY = (
        "finding_declared_authority",
        False,
        "detector-declared semantic mirror authority",
        "facts",
        "replace the detector-observed mirror with a graph-certified derivation path",
    )

    def __new__(
        cls,
        value: str,
        is_class_family_like: bool,
        reporting_capability_gap: str,
        mirrored_fact_label: str,
        missing_derivation_instruction: str,
    ) -> SemanticAuthorityKind:
        member = str.__new__(cls, value)
        member._value_ = value
        member._is_class_family_like = is_class_family_like
        member._reporting_capability_gap = reporting_capability_gap
        member._mirrored_fact_label = mirrored_fact_label
        member._missing_derivation_instruction = missing_derivation_instruction
        return member

    @property
    def is_class_family_like(self) -> bool:
        return self._is_class_family_like

    @property
    def reporting_capability_gap(self) -> str:
        return self._reporting_capability_gap

    @property
    def mirrored_fact_label(self) -> str:
        return self._mirrored_fact_label

    @property
    def missing_derivation_instruction(self) -> str:
        return self._missing_derivation_instruction

    def _record_dataclass_authority_class_family(
        self,
        authority: SemanticAuthority,
        out: list[SemanticAuthority],
    ) -> None:
        del authority, out

    def _record_dataclass_authority_dataclass_schema(
        self,
        authority: SemanticAuthority,
        out: list[SemanticAuthority],
    ) -> None:
        out.append(authority)

    def record_dataclass_authority(
        self,
        authority: SemanticAuthority,
        out: list[SemanticAuthority],
    ) -> None:
        {
            SemanticAuthorityKind.CLASS_FAMILY: SemanticAuthorityKind._record_dataclass_authority_class_family,
            SemanticAuthorityKind.AUTOREGISTER_FAMILY: SemanticAuthorityKind._record_dataclass_authority_class_family,
            SemanticAuthorityKind.DATACLASS_SCHEMA: SemanticAuthorityKind._record_dataclass_authority_dataclass_schema,
            SemanticAuthorityKind.ENUM: SemanticAuthorityKind._record_dataclass_authority_class_family,
            SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY: SemanticAuthorityKind._record_dataclass_authority_class_family,
        }[self](self, authority, out)

    def _record_qualified_token_authority_id_class_family(
        self,
        authority_id: str,
        out: set[str],
    ) -> None:
        out.add(authority_id)

    def _record_qualified_token_authority_id_enum(
        self,
        authority_id: str,
        out: set[str],
    ) -> None:
        del authority_id, out

    def record_qualified_token_authority_id(
        self,
        authority_id: str,
        out: set[str],
    ) -> None:
        {
            SemanticAuthorityKind.CLASS_FAMILY: SemanticAuthorityKind._record_qualified_token_authority_id_class_family,
            SemanticAuthorityKind.AUTOREGISTER_FAMILY: SemanticAuthorityKind._record_qualified_token_authority_id_class_family,
            SemanticAuthorityKind.DATACLASS_SCHEMA: SemanticAuthorityKind._record_qualified_token_authority_id_class_family,
            SemanticAuthorityKind.ENUM: SemanticAuthorityKind._record_qualified_token_authority_id_enum,
            SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY: SemanticAuthorityKind._record_qualified_token_authority_id_class_family,
        }[self](self, authority_id, out)

    def _semantic_mirror_metrics_class_family(
        self,
        relation: SemanticMirrorMetricRelation,
    ) -> FindingMetrics:
        return RegistrationMetrics.from_class_names(
            registration_site_count=len(relation.fact_names),
            class_names=relation.fact_names,
            registry_name=relation.projection_name,
            class_key_pairs=relation.class_key_pairs,
        )

    def _semantic_mirror_metrics_dataclass_schema(
        self,
        relation: SemanticMirrorMetricRelation,
    ) -> FindingMetrics:
        return MappingMetrics.from_field_names(
            mapping_site_count=max(2, len(relation.fact_names)),
            field_names=relation.fact_names,
            mapping_name=relation.projection_name,
            source_name=relation.authority_name,
            identity_field_names=relation.identity_field_names,
        )

    def semantic_mirror_metrics(
        self,
        relation: SemanticMirrorMetricRelation,
    ) -> FindingMetrics:
        return {
            SemanticAuthorityKind.CLASS_FAMILY: SemanticAuthorityKind._semantic_mirror_metrics_class_family,
            SemanticAuthorityKind.AUTOREGISTER_FAMILY: SemanticAuthorityKind._semantic_mirror_metrics_class_family,
            SemanticAuthorityKind.DATACLASS_SCHEMA: SemanticAuthorityKind._semantic_mirror_metrics_dataclass_schema,
            SemanticAuthorityKind.ENUM: SemanticAuthorityKind._semantic_mirror_metrics_dataclass_schema,
            SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY: SemanticAuthorityKind._semantic_mirror_metrics_dataclass_schema,
        }[self](self, relation)

    def _token_names_fact_class_family(self, token: PresentationToken, fact: SemanticFact) -> bool:
        if not token.kind.is_string_literal:
            return False
        if token.written == fact.name:
            return CLASS_NAME_ALGEBRA.names_several_words(token.written)
        return token.written in fact.aliases

    def _token_names_fact_dataclass_schema(self, token: PresentationToken, fact: SemanticFact) -> bool:
        del token, fact
        return True

    def token_names_fact(self, token: PresentationToken, fact: SemanticFact) -> bool:
        """Whether a projection token spelling one of the fact's names names the fact.

            A field-like authority's facts are names, so spelling one names it.
            """
        return {
            SemanticAuthorityKind.CLASS_FAMILY: SemanticAuthorityKind._token_names_fact_class_family,
            SemanticAuthorityKind.AUTOREGISTER_FAMILY: SemanticAuthorityKind._token_names_fact_class_family,
            SemanticAuthorityKind.DATACLASS_SCHEMA: SemanticAuthorityKind._token_names_fact_dataclass_schema,
            SemanticAuthorityKind.ENUM: SemanticAuthorityKind._token_names_fact_dataclass_schema,
            SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY: SemanticAuthorityKind._token_names_fact_dataclass_schema,
        }[self](self, token, fact)

    def _edge_is_admissible_class_family(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        if candidate.projection.kind.is_mapping_read:
            return False
        if candidate.projection.is_public_export_contract:
            return False
        if len(candidate.match.tokens) < 2:
            return False
        if self.call_projection_is_inadmissible(context, candidate):
            return False
        matched_tokens = frozenset(candidate.match.tokens)
        matched_proj_tokens = tuple(
            token
            for token in candidate.projection.tokens
            if token.value in matched_tokens
        )
        all_matched_dict_keys = bool(matched_proj_tokens) and all(
            token.role.is_dict_key for token in matched_proj_tokens
        )
        has_class_ref = context.projection_semantics.has_matched_class_reference(
            candidate.projection,
            candidate.matched_facts,
        )
        has_affinity = context.projection_semantics.has_authority_affinity(
            candidate.projection,
            candidate.authority,
        )
        has_qualified = (
            context.projection_semantics.has_qualified_authority_reference(
                candidate.projection,
                candidate.authority,
            )
        )
        if len(candidate.match.tokens) < candidate.match.fact_count and not (
            has_class_ref or has_qualified
        ):
            return False
        cross_file = (
            candidate.projection.location.file_path
            != candidate.authority.location.file_path
        )
        non_call_target_tokens = frozenset(
            token.value
            for token in candidate.projection.tokens
            if token.role is not PresentationTokenRole.CALL_TARGET
        )
        exact_full_call_mirror = (
            candidate.projection.kind.is_call_literal
            and candidate.match.coverage_ratio == 1.0
            and matched_tokens == non_call_target_tokens
        )
        has_nominal_anchor = has_class_ref or has_qualified or has_affinity
        if cross_file and not has_nominal_anchor:
            if not exact_full_call_mirror and candidate.match.fact_count <= 2:
                if candidate.projection.kind.cross_file_pair_affinity_required:
                    return False
            if candidate.projection.kind.low_precision_cross_file_filter_applies:
                unique_proj_tokens = frozenset(
                    token.value for token in candidate.projection.tokens
                )
                if (
                    len(unique_proj_tokens) >= 20
                    and len(matched_tokens) * 4 < len(unique_proj_tokens)
                ):
                    return False
        if (
            candidate.projection.kind.has_structured_key_source(
                has_key_value_pairs=True
            )
            or all_matched_dict_keys
        ):
            if not (has_class_ref or has_qualified):
                if not has_affinity and candidate.match.coverage_ratio < 1.0:
                    if candidate.match.fact_count <= 2:
                        return False
                if context.dataclass_descent.matched_tokens_belong_to_co_located_dataclass_schema(
                    candidate.authority,
                    matched_tokens,
                ):
                    return False
        has_uniform_attr_roster = (
            has_class_ref
            and candidate.projection.is_uniform_class_attribute_roster(
                frozenset(fact.name for fact in candidate.matched_facts)
            )
        )
        if self._is_call_value_only_collection(
            candidate, has_class_ref, matched_proj_tokens
        ):
            return False
        if self._is_low_coverage_cross_file_collection(
            candidate,
            cross_file=cross_file,
            has_qualified=has_qualified,
            has_uniform_attr_roster=has_uniform_attr_roster,
            has_affinity=has_affinity,
        ):
            return False
        has_nominal_evidence = has_uniform_attr_roster or has_affinity or has_qualified
        if (
            context.fact_specificity.matched_facts_are_reused_roles(
                candidate.matched_facts
            )
            and not has_nominal_evidence
        ):
            return False
        return not (
            candidate.projection.kind.low_coverage_authority_affinity_required
            and candidate.match.fact_count <= 2
            and not has_affinity
        )

    def _edge_is_admissible_dataclass_schema(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        if candidate.projection.kind.is_mapping_read:
            if (
                candidate.projection.class_symbols
                and candidate.authority.authority_id
                not in candidate.projection.class_symbols
            ):
                return False
            if not (
                set(candidate.projection.normalized_tokens)
                <= {fact.name for fact in candidate.facts}
            ):
                return False
            if self._is_unreferenced_two_key_cross_file_mapping(context, candidate):
                return False
            return True
        names_authority = context.projection_semantics.names_authority(
            candidate.projection,
            candidate.authority,
        )
        has_qualified = context.projection_semantics.has_qualified_authority_reference(
            candidate.projection,
            candidate.authority,
        )
        has_declared_relation = (
            has_qualified
            or context.dataclass_descent.projection_has_nominal_authority_relation(
                candidate.projection,
                candidate.authority,
                candidate.matched_facts,
            )
        )
        if not (names_authority or has_declared_relation):
            return False
        if (
            not has_declared_relation
            and context.dataclass_descent.matched_facts_are_reused_roles(
                candidate.matched_facts
            )
        ):
            return False
        if not names_authority and candidate.match.coverage_ratio < 1.0:
            if candidate.match.fact_count <= 2:
                return False
        if candidate.branch_like_projection and not has_qualified:
            if not context.projection_semantics.dataclass_branch_has_field_syntax(
                candidate.projection,
                frozenset(candidate.match.tokens),
            ):
                return False
        if context.dataclass_descent.projection_constructs_distinct_dataclass_authority(
            candidate.projection,
            candidate.authority,
        ):
            return False
        materializes_any_dataclass = (
            context.dataclass_descent.projection_materializes_any_dataclass_authority(
                candidate.projection,
            )
        )
        has_direct_authority = names_authority or has_qualified
        if materializes_any_dataclass and not has_direct_authority:
            return False
        if candidate.match.coverage_ratio < 1.0:
            if materializes_any_dataclass:
                return False
            if context.dataclass_descent.projection_descends_to_any_dataclass_authority(
                candidate.projection,
            ):
                return False
        return True

    def _edge_is_admissible_enum(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        if not context.projection_semantics.has_typed_authority_axis(
            candidate.projection,
            candidate.authority,
        ):
            return False
        if candidate.branch_like_projection:
            return context.projection_semantics.enum_branch_has_case_syntax(
                candidate.projection,
                frozenset(candidate.match.tokens),
            )
        return context.projection_semantics.enum_projection_has_literal_syntax(
            candidate.projection,
            frozenset(candidate.match.tokens),
        )

    def _edge_is_admissible_finding_declared_authority(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        del context, candidate
        return True

    def edge_is_admissible(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        return {
            SemanticAuthorityKind.CLASS_FAMILY: SemanticAuthorityKind._edge_is_admissible_class_family,
            SemanticAuthorityKind.AUTOREGISTER_FAMILY: SemanticAuthorityKind._edge_is_admissible_class_family,
            SemanticAuthorityKind.DATACLASS_SCHEMA: SemanticAuthorityKind._edge_is_admissible_dataclass_schema,
            SemanticAuthorityKind.ENUM: SemanticAuthorityKind._edge_is_admissible_enum,
            SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY: SemanticAuthorityKind._edge_is_admissible_finding_declared_authority,
        }[self](self, context, candidate)

    def classify(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> SemanticAuthorityProjectionResolution:
        if candidate.selects or not self.edge_is_admissible(context, candidate):
            return SemanticAuthorityProjectionResolution.suppressed()
        return self.classify_admissible(context, candidate)

    def _classify_admissible_class_family(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> SemanticAuthorityProjectionResolution:
        proof_edge = context.construction_resolver.family_member_proof_edge(
            candidate.projection,
            candidate.authority,
            candidate.matched_facts,
        )
        if proof_edge is not None:
            return SemanticAuthorityProjectionResolution.derived(
                candidate,
                (proof_edge,),
            )
        return SemanticAuthorityProjectionResolution.mirrored(candidate)

    def _classify_admissible_dataclass_schema(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> SemanticAuthorityProjectionResolution:
        if candidate.projection.kind.is_mapping_read:
            if candidate.authority.authority_id in candidate.projection.class_symbols:
                return SemanticAuthorityProjectionResolution.derived(
                    candidate,
                    (
                        AuthorityProofEdge.from_location(
                            candidate.authority,
                            candidate.projection.location,
                            AuthorityProofEdgeKind.OWNS_FIELD_SET,
                            detail="mapping reads feed the resolved schema constructor's fields",
                        ),
                    ),
                )
            return SemanticAuthorityProjectionResolution.mirrored(candidate)
        proof_edges = context.dataclass_descent.derivation_proof_edges(
            candidate.projection,
            candidate.authority,
            candidate.matched_facts,
        )
        if proof_edges:
            return SemanticAuthorityProjectionResolution.derived(
                candidate,
                proof_edges,
            )
        if context.dataclass_descent.projection_owner_constructs_dataclass_authority(
            candidate.projection,
            candidate.authority,
            candidate.matched_facts,
        ):
            return SemanticAuthorityProjectionResolution.suppressed()
        return SemanticAuthorityProjectionResolution.mirrored(candidate)

    def _classify_admissible_enum(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> SemanticAuthorityProjectionResolution:
        del context
        return SemanticAuthorityProjectionResolution.mirrored(candidate)

    def classify_admissible(
        self,
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> SemanticAuthorityProjectionResolution:
        return {
            SemanticAuthorityKind.CLASS_FAMILY: SemanticAuthorityKind._classify_admissible_class_family,
            SemanticAuthorityKind.AUTOREGISTER_FAMILY: SemanticAuthorityKind._classify_admissible_class_family,
            SemanticAuthorityKind.DATACLASS_SCHEMA: SemanticAuthorityKind._classify_admissible_dataclass_schema,
            SemanticAuthorityKind.ENUM: SemanticAuthorityKind._classify_admissible_enum,
            SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY: SemanticAuthorityKind._classify_admissible_enum,
        }[self](self, context, candidate)

    @staticmethod
    def call_projection_is_inadmissible(
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        matched_tokens = frozenset(candidate.match.tokens)
        matched_token_roles = frozenset(
            token.role
            for token in candidate.projection.tokens
            if token.value in matched_tokens
        )
        has_matched_class_reference = (
            context.projection_semantics.has_matched_class_reference(
                candidate.projection,
                candidate.matched_facts,
            )
        )
        return candidate.projection.kind.class_family_call_policy_applies and (
            (
                context.dataclass_descent.projection_constructs_any_dataclass_authority(
                    candidate.projection,
                )
                and not has_matched_class_reference
            )
            or (
                candidate.match.coverage_ratio < 1.0
                and matched_token_roles
                == frozenset((PresentationTokenRole.CALL_TARGET,))
                and has_matched_class_reference
            )
        )

    @staticmethod
    def _is_call_value_only_collection(
        candidate: SemanticMirrorEdgeCandidate,
        has_class_ref: bool,
        matched_proj_tokens: tuple[PresentationToken, ...],
    ) -> bool:
        if candidate.projection.kind is not PresentationProjectionKind.COLLECTION_LITERAL:
            return False
        if has_class_ref or not matched_proj_tokens:
            return False
        return all(token.role.is_call_value for token in matched_proj_tokens)

    @staticmethod
    def _is_low_coverage_cross_file_collection(
        candidate: SemanticMirrorEdgeCandidate,
        *,
        cross_file: bool,
        has_qualified: bool,
        has_uniform_attr_roster: bool,
        has_affinity: bool,
    ) -> bool:
        if candidate.projection.kind is not PresentationProjectionKind.COLLECTION_LITERAL:
            return False
        if not cross_file or candidate.match.coverage_ratio >= 0.5:
            return False
        if has_qualified or has_uniform_attr_roster:
            return False
        if not has_affinity:
            return True
        label_has_affinity = SemanticAuthorityAffinityPolicy(
            authority_name=candidate.authority.name,
            projection_label=candidate.projection.label,
            projection_owner_symbol="",
            projection_location_symbol="",
        ).has_authority_affinity()
        return candidate.match.coverage_ratio < 0.35 and not label_has_affinity

    @staticmethod
    def _is_unreferenced_two_key_cross_file_mapping(
        context: SemanticAuthorityProjectionResolutionContext,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> bool:
        if candidate.match.fact_count > 2:
            return False
        if (
            candidate.projection.location.file_path
            == candidate.authority.location.file_path
        ):
            return False
        if candidate.authority.authority_id in candidate.projection.class_symbols:
            return False
        if context.projection_semantics.names_authority(
            candidate.projection,
            candidate.authority,
        ):
            return False
        return not context.projection_semantics.has_qualified_authority_reference(
            candidate.projection,
            candidate.authority,
        )


class SemanticFactKind(StrEnum):
    """Facts owned by a semantic authority."""

    CLASS_MEMBER = "class_member"
    DATACLASS_FIELD = "dataclass_field"
    ENUM_MEMBER = "enum_member"
    FINDING_EVIDENCE = "finding_evidence"


class AuthorityClaimStatus(Case):
    """Resolution state for an agent- or detector-authored authority claim."""

    is_actionable: bool
    _minimum_authorities: int
    _maximum_authorities: int | None
    requires_discovery: bool

    @classmethod
    def accepts_authority_count(cls, authority_count: int) -> bool:
        return authority_count >= cls._minimum_authorities and (
            cls._maximum_authorities is None
            or authority_count <= cls._maximum_authorities
        )

    @classmethod
    def from_authority_count(cls, authority_count: int) -> type[AuthorityClaimStatus]:
        if authority_count < 1:
            raise ValueError("proved authority resolution requires a proof edge")
        if authority_count == 1:
            return Resolved
        return Ambiguous

    @classmethod
    def require_discovery_shape(cls, has_discovery: bool) -> None:
        if has_discovery is not cls.requires_discovery:
            raise ValueError(
                f"{cls.value} authority resolution discovery shape is invalid"
            )

    @classmethod
    def discovery_for_claim(cls, searched_symbols, authority_count, ambiguity_reason, claim):
        """Build discovery guidance for this status when unresolved or ambiguous."""
        del searched_symbols, authority_count, ambiguity_reason, claim
        return None


class _DiscoveryRequiredClaimStatus(AuthorityClaimStatus):
    is_actionable = False
    requires_discovery = True

    @classmethod
    def discovery_for_claim(cls, searched_symbols, authority_count, ambiguity_reason, claim):
        return AuthorityDiscoveryRequired(
            claimed_symbol=claim.claimed_symbol,
            searched_symbols=searched_symbols,
            candidate_count=authority_count,
            reason=ambiguity_reason,
        )


class Resolved(AuthorityClaimStatus):
    value = "resolved"
    is_actionable = True
    _minimum_authorities = 1
    _maximum_authorities = 1
    requires_discovery = False


class Ambiguous(_DiscoveryRequiredClaimStatus):
    value = "ambiguous"
    _minimum_authorities = 2
    _maximum_authorities = None


class Unresolved(_DiscoveryRequiredClaimStatus):
    value = "unresolved"
    _minimum_authorities = 0
    _maximum_authorities = 0


class Declared(AuthorityClaimStatus):
    value = "declared"
    is_actionable = True
    _minimum_authorities = 1
    _maximum_authorities = 1
    requires_discovery = False


class AuthorityClaimProvenance(StrEnum):
    """Whether a graph authority can prove a source-level authority claim."""

    def __new__(
        cls,
        value: str,
        proves_claim: bool,
    ) -> AuthorityClaimProvenance:
        member = str.__new__(cls, value)
        member._value_ = value
        member._proves_claim = proves_claim
        return member

    SOURCE_DECLARATION = ("source_declaration", True)
    DETECTOR_SOURCE_EVIDENCE = ("detector_source_evidence", True)
    INFERRED_FROM_PROJECTION = ("inferred_from_projection", False)

    @property
    def proves_claim(self) -> bool:
        return self._proves_claim


class AuthorityProofEdgeKind(StrEnum):
    """Proof edge categories that make an authority claim non-prose."""

    SOURCE_INDEX_TARGET = "source_index_target"
    SEMANTIC_DESCENT_GRAPH = "semantic_descent_graph"
    EXPLICIT_DECLARATION = "explicit_declaration"
    INHERITS_FROM = "inherits_from"
    REGISTERED_BY = "registered_by"
    OWNS_FIELD_SET = "owns_field_set"
    DECLARES_ENUM_MEMBERS = "declares_enum_members"
    PROVIDES_QUERY_METHOD = "provides_query_method"


class PresentationProjectionPolicy(Flag):
    """Orthogonal semantic policies carried by projection-kind members."""

    NONE = 0
    CLASS_FAMILY_CALL = auto()
    FUNCTION_LOCAL_STRING_EVIDENCE = auto()
    STRUCTURED_KEY_SOURCE = auto()
    LOW_COVERAGE_AUTHORITY_AFFINITY = auto()
    CROSS_FILE_PAIR_AFFINITY = auto()
    LOW_PRECISION_CROSS_FILE_FILTER = auto()
    BRANCH_LIKE = auto()
    UNIFORM_CLASS_ATTRIBUTE_ROSTER = auto()


class PresentationProjectionKind(StrEnum):
    """Raw presentation shapes that may mirror a semantic authority."""

    CALL_LITERAL = (
        "call_literal",
        "call projection",
        PresentationProjectionPolicy.CLASS_FAMILY_CALL
        | PresentationProjectionPolicy.CROSS_FILE_PAIR_AFFINITY,
    )
    COLLECTION_LITERAL = (
        "collection_literal",
        "collection literal",
        PresentationProjectionPolicy.FUNCTION_LOCAL_STRING_EVIDENCE
        | PresentationProjectionPolicy.CROSS_FILE_PAIR_AFFINITY
        | PresentationProjectionPolicy.LOW_PRECISION_CROSS_FILE_FILTER
        | PresentationProjectionPolicy.UNIFORM_CLASS_ATTRIBUTE_ROSTER,
    )
    DETECTOR_FINDING = (
        "detector_finding",
        "detector finding",
        PresentationProjectionPolicy.NONE,
    )
    MAPPING_READ = (
        "mapping_read",
        "mapping read",
        PresentationProjectionPolicy.NONE,
    )
    MAPPING_LITERAL = (
        "mapping_literal",
        "mapping literal",
        PresentationProjectionPolicy.STRUCTURED_KEY_SOURCE
        | PresentationProjectionPolicy.CROSS_FILE_PAIR_AFFINITY,
    )
    BRANCH_LITERAL = (
        "branch_literal",
        "branch literal",
        PresentationProjectionPolicy.LOW_COVERAGE_AUTHORITY_AFFINITY
        | PresentationProjectionPolicy.BRANCH_LIKE,
    )
    MATCH_LITERAL = (
        "match_literal",
        "match literal",
        PresentationProjectionPolicy.BRANCH_LIKE,
    )

    def __new__(
        cls,
        value: str,
        surface_label: str,
        policy: PresentationProjectionPolicy,
    ) -> PresentationProjectionKind:
        member = str.__new__(cls, value)
        member._value_ = value
        member._surface_label = surface_label
        member._policy = policy
        return member

    @property
    def class_family_call_policy_applies(self) -> bool:
        return PresentationProjectionPolicy.CLASS_FAMILY_CALL in self._policy

    @property
    def is_branch_like(self) -> bool:
        return PresentationProjectionPolicy.BRANCH_LIKE in self._policy

    @property
    def is_mapping_read(self) -> bool:
        return self is PresentationProjectionKind.MAPPING_READ

    @property
    def is_call_literal(self) -> bool:
        return self is PresentationProjectionKind.CALL_LITERAL

    @property
    def supports_uniform_class_attribute_roster(self) -> bool:
        return (
            PresentationProjectionPolicy.UNIFORM_CLASS_ATTRIBUTE_ROSTER
            in self._policy
        )

    def has_uniform_class_attribute_roster(
        self,
        tokens: tuple[PresentationToken, ...],
        fact_names: frozenset[str],
    ) -> bool:
        """Return whether a collection of this kind reads one attribute on >=2 matched classes."""

        if PresentationProjectionPolicy.UNIFORM_CLASS_ATTRIBUTE_ROSTER not in self._policy:
            return False
        matched_attrs: dict[str, set[str]] = {}
        for token in tokens:
            if not token.kind.is_qualified_attribute:
                continue
            qualifier = token.qualifier
            if qualifier is not None and qualifier in fact_names:
                matched_attrs.setdefault(token.value, set()).add(qualifier)
        return any(len(qualifiers) >= 2 for qualifiers in matched_attrs.values())

    @property
    def low_coverage_authority_affinity_required(self) -> bool:
        return (
            PresentationProjectionPolicy.LOW_COVERAGE_AUTHORITY_AFFINITY in self._policy
        )

    @property
    def cross_file_pair_affinity_required(self) -> bool:
        return PresentationProjectionPolicy.CROSS_FILE_PAIR_AFFINITY in self._policy

    @property
    def low_precision_cross_file_filter_applies(self) -> bool:
        return (
            PresentationProjectionPolicy.LOW_PRECISION_CROSS_FILE_FILTER
            in self._policy
        )

    def admits_function_local_tokens(
        self,
        *,
        has_string_literal: bool,
        has_class_name_tokens: bool = False,
    ) -> bool:
        """Apply the member-owned evidence rule for function-local values."""

        return (
            PresentationProjectionPolicy.FUNCTION_LOCAL_STRING_EVIDENCE
            not in self._policy
            or has_string_literal
            or has_class_name_tokens
        )

    def has_structured_key_source(self, *, has_key_value_pairs: bool) -> bool:
        """Return whether this member owns usable structured mapping keys."""

        return (
            PresentationProjectionPolicy.STRUCTURED_KEY_SOURCE in self._policy
            and has_key_value_pairs
        )

    @property
    def surface_label(self) -> str:
        return self._surface_label


class PresentationProjectionSiteKind(StrEnum):
    """Lexical role of a projection site within its nominal owner."""

    ASSIGNMENT = "assignment"
    BRANCH = "if"
    FOR_ITER = "for"
    MATCH = "match"
    RETURN = "return"

    def label_for(self, owner_symbol: str) -> str:
        """Return the stable semantic label for this owner-local site role."""

        return f"{owner_symbol}:{self.value}"


class PresentationTokenKind(StrEnum):
    """Source syntax category for one normalized presentation token."""

    STRING_LITERAL = ("string_literal", True, False)
    NAME_REFERENCE = ("name_reference", False, False)
    QUALIFIED_ATTRIBUTE = ("qualified_attribute", False, True)

    def __new__(
        cls,
        value: str,
        is_string_literal: bool,
        is_qualified_attribute: bool,
    ) -> PresentationTokenKind:
        member = str.__new__(cls, value)
        member._value_ = value
        member._is_string_literal = is_string_literal
        member._is_qualified_attribute = is_qualified_attribute
        return member

    @property
    def is_string_literal(self) -> bool:
        return self._is_string_literal

    @property
    def is_qualified_attribute(self) -> bool:
        return self._is_qualified_attribute


class PresentationTokenRole(StrEnum):
    """Structural role of one token within its presentation surface."""

    CALL_ARGUMENT = "call_argument"
    CALL_KEYWORD_NAME = "call_keyword_name"
    CALL_KEYWORD_VALUE = "call_keyword_value"
    CALL_TARGET = "call_target"
    COLLECTION_ITEM = "collection_item"
    DICT_KEY = "dict_key"
    DICT_VALUE = "dict_value"
    CONDITION = "condition"
    MATCH_CASE = "match_case"

    @property
    def is_dict_key(self) -> bool:
        """Whether this token appears as a dictionary key literal."""

        return self is PresentationTokenRole.DICT_KEY

    @property
    def admits_attribute_qualifier_reference(self) -> bool:
        """Whether `Class.attr` items in this role also emit a qualifier name token."""

        return self is PresentationTokenRole.COLLECTION_ITEM

    @property
    def is_call_value(self) -> bool:
        """Whether this token appears as a positional or keyword argument value inside a call."""

        return self in (
            PresentationTokenRole.CALL_ARGUMENT,
            PresentationTokenRole.CALL_KEYWORD_VALUE,
        )


class DescentStatus(StrEnum):
    """Whether a presentation descends to its semantic authority."""

    MIRRORED_WITHOUT_DESCENT = "mirrored_without_descent"
    DESCENDS_TO_AUTHORITY = "descends_to_authority"


@dataclass(frozen=True)
class SemanticDescentGraphCacheSchema:
    """Nominal schema identity for persisted semantic-descent graph entries."""

    version: int = 14
    digest_size: int = 16


semantic_descent_graph_cache_schema = SemanticDescentGraphCacheSchema()


@dataclass(frozen=True)
class SemanticDescentImplementationSignature:
    """Implementation identity for graph semantics that affect cache validity."""

    source_hashes: tuple[tuple[str, str], ...]

    @classmethod
    def current(cls) -> SemanticDescentImplementationSignature:
        return cls(
            source_hashes=tuple(
                (
                    source.module_name,
                    source.source_signature,
                )
                for source in (
                    ImplementationSource.from_module_name(module_name)
                    for module_name in cls.module_names()
                )
            )
        )

    @staticmethod
    @ScanCache.cached
    def module_names() -> tuple[str, ...]:
        """Derive every persisted graph producer from executable declarations."""

        return implementation_module_names(
            (
                SemanticDescentGraphBuildRequest,
                CompactSemanticDescentRepository,
                build_compact_semantic_descent_graph,
                CompactSemanticModuleProjectionFamily,
                CompactModuleClassProjectionFamily,
            )
        )


@dataclass(frozen=True)
class SemanticDescentModuleFamilySignature:
    """Source-set member identity for latest semantic-descent graph reuse."""

    path: str
    parsed_import_name: str


@dataclass(frozen=True)
class SemanticDescentModuleSignature(SemanticDescentModuleFamilySignature):
    """Parsed module identity used to invalidate semantic-descent graphs."""

    source_hash: str

    @property
    def family_signature(self) -> SemanticDescentModuleFamilySignature:
        """Project this content identity to its hash-independent source family."""

        return SemanticDescentModuleFamilySignature(
            path=self.path,
            parsed_import_name=self.parsed_import_name,
        )

    @classmethod
    def from_module(
        cls,
        module: ParsedModule,
        roots: tuple[Path | str, ...],
    ) -> SemanticDescentModuleSignature:
        return cls(
            path=checkout_relative_path(module.path, roots),
            parsed_import_name=module.module_name,
            source_hash=_text_hash(module.source),
        )

    @classmethod
    def from_path_identity(
        cls,
        identity: PythonModulePathIdentity,
        roots: tuple[Path | str, ...],
        *,
        source_hash_for_path: Callable[[Path], str] | None = None,
    ) -> SemanticDescentModuleSignature:
        hash_fn = _source_file_hash if source_hash_for_path is None else source_hash_for_path
        return cls(
            path=checkout_relative_path(identity.path, roots),
            parsed_import_name=identity.import_name,
            source_hash=hash_fn(identity.path),
        )


@dataclass(frozen=True)
class SemanticDescentGraphCacheIdentity:
    """Complete invalidation identity for one semantic-descent graph."""

    schema: SemanticDescentGraphCacheSchema
    implementation: SemanticDescentImplementationSignature
    python_version: PythonVersion
    modules: tuple[SemanticDescentModuleSignature, ...]
    presentation_roots: tuple[str, ...] = field(
        default=(),
        compare=False,
        repr=False,
    )

    @classmethod
    def from_modules(
        cls,
        modules: ParsedModuleSet,
        *,
        roots: tuple[Path | str, ...] | None = None,
    ) -> SemanticDescentGraphCacheIdentity:
        effective_roots = (
            inferred_checkout_roots(tuple(module.path for module in modules))
            if roots is None
            else roots
        )
        return cls(
            schema=semantic_descent_graph_cache_schema,
            implementation=SemanticDescentImplementationSignature.current(),
            python_version=PythonVersion.running(),
            modules=tuple(
                sorted(
                    (
                        SemanticDescentModuleSignature.from_module(
                            module,
                            effective_roots,
                        )
                        for module in modules
                    ),
                    key=lambda item: item.path,
                )
            ),
            presentation_roots=presentation_root_texts(effective_roots),
        )

    @classmethod
    def from_path_identities(
        cls,
        identities: tuple[PythonModulePathIdentity, ...],
        *,
        roots: tuple[Path | str, ...] | None = None,
        source_hash_for_path: Callable[[Path], str] | None = None,
    ) -> SemanticDescentGraphCacheIdentity:
        effective_roots = (
            inferred_checkout_roots(tuple(identity.path for identity in identities))
            if roots is None
            else roots
        )
        return cls(
            schema=semantic_descent_graph_cache_schema,
            implementation=SemanticDescentImplementationSignature.current(),
            python_version=PythonVersion.running(),
            modules=tuple(
                sorted(
                    (
                        SemanticDescentModuleSignature.from_path_identity(
                            identity,
                            effective_roots,
                            source_hash_for_path=source_hash_for_path,
                        )
                        for identity in identities
                    ),
                    key=lambda item: item.path,
                )
            ),
            presentation_roots=presentation_root_texts(effective_roots),
        )

    @classmethod
    def from_roots(
        cls,
        roots: tuple[Path, ...],
        *,
        source_policy: PythonSourcePathPolicy | None = None,
        source_hash_for_path: Callable[[Path], str] | None = None,
    ) -> SemanticDescentGraphCacheIdentity:
        return cls.from_path_identities(
            python_module_path_identities_for_roots(
                roots,
                source_policy=source_policy,
            ),
            roots=roots,
            source_hash_for_path=source_hash_for_path,
        )

    def relocated_to(
        self,
        roots: tuple[Path | str, ...],
    ) -> SemanticDescentGraphCacheIdentity:
        """Bind checkout-independent semantics to a current presentation root."""

        return replace(self, presentation_roots=presentation_root_texts(roots))

    @property
    def module_paths(self) -> frozenset[str]:
        """Source-set membership used for incremental predecessor selection."""

        return frozenset(module.path for module in self.modules)

    def is_incremental_predecessor_of(
        self,
        requested_identity: SemanticDescentGraphCacheIdentity,
    ) -> bool:
        """Whether this graph can be safely overlaid toward the requested graph."""

        return (
            self.schema == requested_identity.schema
            and self.implementation == requested_identity.implementation
            and self.python_version == requested_identity.python_version
            and self.module_paths <= requested_identity.module_paths
        )

    @property
    def cache_token(self) -> str:
        return hashlib.blake2s(
            repr(self).encode("utf-8"),
            digest_size=self.schema.digest_size,
        ).hexdigest()


@dataclass(frozen=True)
class SemanticDescentGraphCacheFamilyIdentity:
    """Source-set family identity for latest semantic-descent graph reuse."""

    schema: SemanticDescentGraphCacheSchema
    implementation: SemanticDescentImplementationSignature
    python_version: PythonVersion
    modules: tuple[SemanticDescentModuleFamilySignature, ...]
    presentation_roots: tuple[str, ...] = field(
        default=(),
        compare=False,
        repr=False,
    )

    @classmethod
    def from_identity(
        cls,
        identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphCacheFamilyIdentity:
        return cls(
            schema=identity.schema,
            implementation=identity.implementation,
            python_version=identity.python_version,
            modules=tuple(module.family_signature for module in identity.modules),
            presentation_roots=identity.presentation_roots,
        )

    @classmethod
    def from_path_identities(
        cls,
        identities: tuple[PythonModulePathIdentity, ...],
        *,
        roots: tuple[Path | str, ...] | None = None,
    ) -> SemanticDescentGraphCacheFamilyIdentity:
        return cls.from_identity(
            SemanticDescentGraphCacheIdentity.from_path_identities(
                identities,
                roots=roots,
            )
        )

    @property
    def cache_token(self) -> str:
        return hashlib.blake2s(
            repr(self).encode("utf-8"),
            digest_size=self.schema.digest_size,
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class SemanticAuthorityReference(DataclassJsonReport):
    """Reference to one nominal semantic authority."""

    authority_id: str


@dataclass(frozen=True, slots=True)
class SemanticFactReference(SemanticAuthorityReference):
    """Reference to one semantic fact under a nominal authority."""

    fact_id: str


@dataclass(frozen=True)
class SemanticProjectionReference(DataclassJsonReport):
    """Reference to one presentation projection."""

    projection_id: str




@dataclass(frozen=True, slots=True)
class SemanticFact(SemanticFactReference):
    """One semantic member owned by a nominal authority."""

    kind: SemanticFactKind
    name: str
    aliases: tuple[str, ...]
    location: SourceLocation

    @property
    def normalized_aliases(self) -> tuple[str, ...]:
        return sorted_tuple(
            {
                variant
                for alias in self.aliases
                for variant in normalized_name_variants(alias)
            }
        )

    @classmethod
    def class_member(
        cls,
        authority_symbol: str,
        indexed_class: ClassDeclaration,
        aliases: Iterable[str],
    ) -> SemanticFact:
        return cls(
            fact_id=f"{authority_symbol}:{indexed_class.symbol}",
            authority_id=authority_symbol,
            kind=SemanticFactKind.CLASS_MEMBER,
            name=indexed_class.simple_name,
            aliases=sorted_tuple((indexed_class.simple_name, *aliases)),
            location=SourceLocation(
                indexed_class.file_path,
                indexed_class.line,
                indexed_class.qualname,
            ),
        )

    @classmethod
    def dataclass_field(
        cls,
        indexed_class: ClassDeclaration,
        name: str,
        line: int,
    ) -> SemanticFact:
        return cls(
            fact_id=f"{indexed_class.symbol}:{name}",
            authority_id=indexed_class.symbol,
            kind=SemanticFactKind.DATACLASS_FIELD,
            name=name,
            aliases=(name,),
            location=SourceLocation(
                indexed_class.file_path,
                line,
                f"{indexed_class.qualname}.{name}",
            ),
        )

    @classmethod
    def enum_member(
        cls,
        indexed_class: ClassDeclaration,
        name: str,
        line: int,
        string_value: str | None,
    ) -> SemanticFact:
        return cls(
            fact_id=f"{indexed_class.symbol}:{name}",
            authority_id=indexed_class.symbol,
            kind=SemanticFactKind.ENUM_MEMBER,
            name=name,
            aliases=(
                (name,) if string_value is None else sorted_tuple((name, string_value))
            ),
            location=SourceLocation(
                indexed_class.file_path,
                line,
                f"{indexed_class.qualname}.{name}",
            ),
        )


@dataclass(frozen=True)
class SemanticAuthority(SemanticAuthorityReference):
    """Nominal source of truth for a semantic fact family."""

    kind: SemanticAuthorityKind
    name: str
    location: SourceLocation
    fact_ids: tuple[str, ...]
    claim_provenance: AuthorityClaimProvenance = (
        AuthorityClaimProvenance.SOURCE_DECLARATION
    )


@dataclass(frozen=True)
class AuthorityClaim(CodemodPayloadRecord):
    """Structured claim that a named authority exists or is being declared."""

    claimed_symbol: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    authority_kind: SemanticAuthorityKind | None = codemod_payload_field(
        OptionalStrEnumPayloadValueCodec(SemanticAuthorityKind),
        default=None,
    )
    file_path: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(),
        default="",
    )
    qualname: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(),
        default="",
    )
    authority_id: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(),
        default="",
    )

    def __post_init__(self) -> None:
        if self.authority_kind is not None and not isinstance(
            self.authority_kind,
            SemanticAuthorityKind,
        ):
            raise TypeError("authority_kind must be a SemanticAuthorityKind")

    @classmethod
    def from_authority(cls, authority: SemanticAuthority) -> AuthorityClaim:
        return cls(
            claimed_symbol=authority.name,
            authority_kind=authority.kind,
            file_path=authority.location.file_path,
            qualname=authority.location.symbol,
            authority_id=authority.authority_id,
        )

    @property
    def searched_symbols(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                symbol
                for symbol in (
                    self.claimed_symbol,
                    self.qualname,
                    self.qualname.rsplit(".", maxsplit=1)[-1],
                )
                if symbol
            )
        )

    def matches_declared_claim(self, declared_claim: AuthorityClaim) -> bool:
        return self.matches_source_identity(
            authority_id=declared_claim.authority_id,
            name=declared_claim.claimed_symbol,
            file_path=declared_claim.file_path,
            qualname=declared_claim.qualname,
        ) and self.compatible_authority_kind(declared_claim)

    def matches_authority(self, authority: SemanticAuthority) -> bool:
        return self.matches_authority_kind(authority) and self.matches_source_identity(
            authority_id=authority.authority_id,
            name=authority.name,
            file_path=authority.location.file_path,
            qualname=authority.location.symbol,
        )

    def matches_authority_kind(self, authority: SemanticAuthority) -> bool:
        return self.authority_kind is None or authority.kind is self.authority_kind

    def compatible_authority_kind(self, declared_claim: AuthorityClaim) -> bool:
        return (
            self.authority_kind is None
            or declared_claim.authority_kind is self.authority_kind
        )

    def matches_source_identity(
        self,
        *,
        authority_id: str,
        name: str,
        file_path: str,
        qualname: str,
    ) -> bool:
        return (
            (not self.authority_id or authority_id == self.authority_id)
            and name == self.claimed_symbol
            and self.matches_file_qualname(
                file_path,
                qualname,
            )
        )

    def matches_file_qualname(
        self,
        file_path: str,
        qualname: str,
    ) -> bool:
        return (not self.file_path or file_path == self.file_path) and (
            not self.qualname or qualname == self.qualname
        )

@dataclass(frozen=True, kw_only=True)
class AuthorityClaimCarrier(SemanticRecord):
    """Shared carrier for records that own one authority claim."""

    authority_claim: AuthorityClaim


@dataclass(frozen=True)
class AuthorityProofEdge(SemanticRecord):
    """Concrete graph/source edge proving an authority claim."""

    edge_kind: AuthorityProofEdgeKind
    authority_id: str
    authority_kind: SemanticAuthorityKind | None
    file_path: str
    line: int
    symbol: str
    detail: str = ""

    @classmethod
    def from_authority(
        cls,
        authority: SemanticAuthority,
        edge_kind: AuthorityProofEdgeKind,
        *,
        detail: str = "",
    ) -> AuthorityProofEdge:
        return cls.from_location(
            authority,
            authority.location,
            edge_kind,
            detail=detail,
        )

    @classmethod
    def from_location(
        cls,
        authority: SemanticAuthority,
        location: SourceLocation,
        edge_kind: AuthorityProofEdgeKind,
        *,
        detail: str,
    ) -> AuthorityProofEdge:
        return cls(
            edge_kind=edge_kind,
            authority_id=authority.authority_id,
            authority_kind=authority.kind,
            file_path=location.file_path,
            line=location.line,
            symbol=location.symbol,
            detail=detail,
        )


@dataclass(frozen=True)
class AuthorityDiscoveryRequired(SemanticRecord):
    """First-class unknown result when an authority claim cannot be proved."""

    claimed_symbol: str
    searched_symbols: tuple[str, ...]
    candidate_count: int
    reason: str


@dataclass(frozen=True)
class AuthorityClaimResolution(DataclassJsonReport):
    """Resolved, ambiguous, declared, or unresolved authority claim."""

    claim: AuthorityClaim
    status: type[AuthorityClaimStatus]
    proof_edges: tuple[AuthorityProofEdge, ...] = ()
    discovery_required: AuthorityDiscoveryRequired | None = None

    is_actionable = AliasProperty[bool]('status.is_actionable')

    def __post_init__(self) -> None:
        authority_count = len(frozenset(edge.authority_id for edge in self.proof_edges))
        if not self.status.accepts_authority_count(authority_count):
            raise ValueError(
                f"{self.status.value} authority resolution does not accept "
                f"{authority_count} proved authority identity or identities"
            )
        has_discovery = self.discovery_required is not None
        self.status.require_discovery_shape(has_discovery)

    @classmethod
    def from_proof_edges(
        cls,
        claim: AuthorityClaim,
        proof_edges: tuple[AuthorityProofEdge, ...],
        *,
        searched_symbols: tuple[str, ...],
        ambiguity_reason: str,
    ) -> AuthorityClaimResolution:
        authority_count = len(frozenset(edge.authority_id for edge in proof_edges))
        status = AuthorityClaimStatus.from_authority_count(authority_count)
        discovery_required = (
            status.discovery_for_claim(searched_symbols, authority_count, ambiguity_reason, claim)
        )
        return cls(
            claim=claim,
            status=status,
            proof_edges=proof_edges,
            discovery_required=discovery_required,
        )

    @classmethod
    def declared(
        cls,
        claim: AuthorityClaim,
        *,
        detail: str = "recipe declares this authority boundary",
    ) -> AuthorityClaimResolution:
        proof = AuthorityProofEdge(
            edge_kind=AuthorityProofEdgeKind.EXPLICIT_DECLARATION,
            authority_id=claim.authority_id or claim.claimed_symbol,
            authority_kind=claim.authority_kind,
            file_path=claim.file_path,
            line=0,
            symbol=claim.qualname or claim.claimed_symbol,
            detail=detail,
        )
        return cls(
            claim=claim,
            status=Declared,
            proof_edges=(proof,),
        )

    @classmethod
    def unresolved(
        cls,
        claim: AuthorityClaim,
        *,
        searched_symbols: tuple[str, ...],
        candidate_count: int = 0,
        reason: str = "no source-backed authority matched the claim",
    ) -> AuthorityClaimResolution:
        return cls(
            claim=claim,
            status=Unresolved,
            discovery_required=AuthorityDiscoveryRequired(
                claimed_symbol=claim.claimed_symbol,
                searched_symbols=searched_symbols,
                candidate_count=candidate_count,
                reason=reason,
            ),
        )

@dataclass(frozen=True)
class AuthorityClaimResolver:
    """Resolve authority claims against a semantic-descent graph catalog."""

    graph: SemanticDescentGraph

    def resolve(self, claim: AuthorityClaim) -> AuthorityClaimResolution:
        candidates = self._candidate_authorities(claim)
        searched_symbols = claim.searched_symbols
        if not candidates:
            return AuthorityClaimResolution.unresolved(
                claim,
                searched_symbols=searched_symbols,
            )
        proved_candidates = tuple(
            authority
            for authority in candidates
            if authority.claim_provenance.proves_claim
        )
        if not proved_candidates:
            return AuthorityClaimResolution.unresolved(
                claim,
                searched_symbols=searched_symbols,
                candidate_count=len(candidates),
                reason=(
                    "matching graph authorities were inferred from presentation "
                    "evidence rather than proved by a source declaration"
                ),
            )
        return AuthorityClaimResolution.from_proof_edges(
            claim,
            tuple(
                AuthorityProofEdge.from_authority(
                    authority,
                    AuthorityProofEdgeKind.SEMANTIC_DESCENT_GRAPH,
                    detail="claim matched semantic-descent authority catalog",
                )
                for authority in proved_candidates
            ),
            searched_symbols=searched_symbols,
            ambiguity_reason="multiple source-backed authorities match the claim",
        )

    def _candidate_authorities(
        self,
        claim: AuthorityClaim,
    ) -> tuple[SemanticAuthority, ...]:
        if claim.authority_id:
            authority = self.graph.authority_catalog.by_id.get(claim.authority_id)
            if authority is None:
                return ()
            return self._filter_authorities((authority,), claim)
        authority_ids = tuple(
            dict.fromkeys(
                authority_id
                for name in claim.searched_symbols
                for authority_id in self.graph.authority_name_index.by_name.get(
                    name, ()
                )
            )
        )
        return self._filter_authorities(
            tuple(
                self.graph.authority_catalog.authority(item) for item in authority_ids
            ),
            claim,
        )

    def _filter_authorities(
        self,
        authorities: tuple[SemanticAuthority, ...],
        claim: AuthorityClaim,
    ) -> tuple[SemanticAuthority, ...]:
        return tuple(
            authority for authority in authorities if claim.matches_authority(authority)
        )


@dataclass(frozen=True, slots=True)
class PresentationToken:
    """One token observed inside a presentation-level syntax surface.

    `value` is one normalized variant of `written`, the literal, identifier or
    attribute name exactly as the source spells it.
    """

    value: str
    kind: PresentationTokenKind
    role: PresentationTokenRole
    written: str
    qualifier: str | None = None


@dataclass(frozen=True, slots=True)
class PresentationAuthorityConstruction:
    """Nominal construction observed in the owner that contains a projection."""

    type_name: str
    field_tokens: tuple[str, ...]
    call_target_parts: tuple[str, ...] = ()

    def queries_authority(self, authority: SemanticAuthority) -> bool:
        return authority.name in self.call_target_parts[:-1]


@dataclass(frozen=True, slots=True)
class ProjectionOwnerSymbol:
    """Nominal projection-owner symbol, including module-level ownership."""

    module_owner_value: ClassVar[str] = "<module>"
    value: str

    @property
    def module_level(self) -> bool:
        return self.value == self.module_owner_value

    @property
    def qualname_parts(self) -> tuple[str, ...]:
        if self.module_level:
            return ()
        return tuple(self.value.split("."))


ConstructionAuthorityPredicate: TypeAlias = Callable[
    [PresentationAuthorityConstruction, SemanticAuthority],
    bool,
]


@dataclass(frozen=True)
class PresentationKeyValuePair:
    """One source-level key/value binding inside a presentation projection."""

    key_source: str
    value_source: str
    value_tokens: tuple[str, ...]
    value_class_symbols: tuple[str, ...] = ()
    value_class_reference_parts: tuple[tuple[str, ...], ...] = ()

    @classmethod
    def from_nodes(
        cls,
        *,
        key: ast.AST,
        value: ast.AST,
        class_reference_resolver: ModuleClassReferenceResolver,
    ) -> PresentationKeyValuePair:
        value_class_symbols = class_reference_resolver.symbols_for_node(value)
        return cls(
            key_source=ast.unparse(key),
            value_source=ast.unparse(value),
            value_tokens=sorted_tuple(
                {
                    token.value
                    for token in PresentationTokenProjection.tokens_for_node(
                        value,
                        PresentationTokenRole.DICT_VALUE,
                    )
                }
                | _class_reference_normalized_tokens(
                    class_reference_resolver.class_index,
                    value_class_symbols,
                )
            ),
            value_class_symbols=value_class_symbols,
        )


@dataclass(frozen=True)
class MappingReadArgument(ABC):
    """One literal-key read feeding an original constructor argument."""

    reference_parts: tuple[str, ...]
    key: str

    @abstractmethod
    def matches_fields(self, fields: tuple[str, ...]) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class KeywordMappingReadArgument(MappingReadArgument):
    field_name: str

    def matches_fields(self, fields: tuple[str, ...]) -> bool:
        if self.field_name not in fields:
            return False
        return self.key == self.field_name or (
            self.field_name == f"{self.key}_" and keyword.iskeyword(self.key)
        )


@dataclass(frozen=True)
class PositionalMappingReadArgument(MappingReadArgument):
    position: int

    def matches_fields(self, fields: tuple[str, ...]) -> bool:
        if self.position >= len(fields):
            return False
        field_name = fields[self.position]
        return field_name == self.key or (
            field_name == f"{self.key}_" and keyword.iskeyword(self.key)
        )


@dataclass(frozen=True)
class MappingReadConstructor:
    reference_parts: tuple[str, ...]
    arguments: tuple[MappingReadArgument, ...]

    def schema_symbol(
        self,
        resolve_class: Callable[[tuple[str, ...]], str | None],
        class_index: SemanticClassFamilyIndex,
    ) -> str | None:
        symbol = resolve_class(self.reference_parts)
        if symbol is None:
            return None
        fields = class_index.standard_dataclass_field_names(symbol)
        if fields is None:
            return None
        return (
            symbol
            if all(arg.matches_fields(fields) for arg in self.arguments)
            else None
        )


@dataclass(frozen=True)
class PresentationProjection(SemanticProjectionReference):
    """Raw syntax projection that may duplicate a semantic fact family."""

    kind: PresentationProjectionKind
    label: str
    owner_symbol: str
    location: SourceLocation
    tokens: tuple[PresentationToken, ...]
    source_text: str
    owner_constructions: tuple[PresentationAuthorityConstruction, ...] = ()
    projection_constructions: tuple[PresentationAuthorityConstruction, ...] = ()
    key_value_pairs: tuple[PresentationKeyValuePair, ...] = ()
    class_symbols: tuple[str, ...] = ()
    class_reference_parts: tuple[tuple[str, ...], ...] = ()
    axis_type_names: tuple[str, ...] = ()
    mapping_read_constructors: tuple[MappingReadConstructor, ...] = ()

    def resolved_read_constructor_symbols(
        self,
        resolve_class: Callable[[tuple[str, ...]], str | None],
        class_index: SemanticClassFamilyIndex,
    ) -> tuple[str, ...]:
        return sorted_tuple(
            {
                symbol
                for construction in self.mapping_read_constructors
                if (symbol := construction.schema_symbol(resolve_class, class_index))
                is not None
            }
        )

    @cached_property
    def normalized_tokens(self) -> tuple[str, ...]:
        return sorted_tuple({token.value for token in self.tokens})

    @cached_property
    def owner(self) -> ProjectionOwnerSymbol:
        return ProjectionOwnerSymbol(self.owner_symbol)

    @property
    def is_public_export_contract(self) -> bool:
        """Return whether this projection declares Python's module export API."""

        return (
            self.owner.module_level
            and self.label == PYTHON_PUBLIC_EXPORT_ASSIGNMENT
        )

    @property
    def has_structured_key_source(self) -> bool:
        """Return whether the projection carries authoritative mapping keys."""

        return self.kind.has_structured_key_source(
            has_key_value_pairs=bool(self.key_value_pairs)
        )

    def is_uniform_class_attribute_roster(
        self,
        fact_names: frozenset[str],
    ) -> bool:
        """Return whether this collection accesses one attribute on >=2 matched classes."""

        if self.projection_constructions:
            return False
        return self.kind.has_uniform_class_attribute_roster(
            self.tokens,
            fact_names,
        )


@dataclass(frozen=True)
class SemanticClassSupplement:
    """AST-free class facts shared by every semantic authority source."""

    class_symbol: str
    constant_assignments: tuple[tuple[str, int, str | None], ...]
    declared_type_names: tuple[str, ...]
    constructed_type_names: tuple[str, ...]
    declares_registry_shape: bool
    receiver_constructor_factories: tuple[tuple[str, int], ...] = ()

    @staticmethod
    def _receiver_constructor_factory(node: FunctionDefinition) -> tuple[str, int] | None:
        """A plain classmethod forwarding its untouched keyword bag to its receiver."""
        if len(node.decorator_list) != 1 or not any(
            name.id == classmethod.__name__ for name in NameExpression.within(node.decorator_list)
        ):
            return None
        parameters = (*node.args.posonlyargs, *node.args.args)
        keyword_bag = node.args.kwarg
        if not parameters or keyword_bag is None:
            return None
        function = cast(ast.FunctionDef | ast.AsyncFunctionDef, node)
        body = node.body[1:] if ast.get_docstring(function, clean=False) is not None else node.body
        if len(body) != 1:
            return None
        for returned in ReturnStatement.within(body):
            for call in CallExpression.within((returned.value,)):
                if not any(
                    name.id == parameters[0].arg for name in NameExpression.within((call.func,))
                ):
                    continue
                forwarded = tuple(
                    name
                    for keyword in call.keywords
                    if keyword.arg is None
                    for name in NameExpression.within((keyword.value,))
                    if name.id == keyword_bag.arg
                )
                references = tuple(
                    name for name in NameExpression.within(ast.walk(node))
                    if name.id == keyword_bag.arg
                )
                if len(forwarded) == 1 and references == forwarded:
                    return node.name, node.lineno
        return None

    @classmethod
    def from_class_declaration(
        cls,
        class_symbol: str,
        node: ast.ClassDef,
        *,
        constructed_type_names: Iterable[str] | None = None,
    ) -> SemanticClassSupplement | None:
        """Project one class declaration into its compact semantic facts."""

        authority = AutoRegisterClassAuthority(node)
        constant_assignments = tuple(
            (
                name,
                value.lineno,
                value.value if isinstance(value.value, str) else None,
            )
            for name, value in authority.assignment_pairs
            if isinstance(value, ast.Constant)
        )
        declared_type_names = sorted_tuple(
            {
                terminal_name
                for _, value in authority.assignment_pairs
                if (
                    terminal_name
                    := ExpressionReference.decoded(value).terminal_name
                )
            }
            | {
                type_name
                for statement in node.body
                if isinstance(statement, ast.AnnAssign)
                for type_name in ProjectionTypeScope.annotation_type_names(
                    statement.annotation
                )
            }
        )
        if constructed_type_names is None:
            collected_constructed_type_names: set[str] = set()
            for statement in FunctionDefinition.within(node.body):
                for child in ast.walk(statement):
                    if isinstance(child, ast.Call):
                        collected_constructed_type_names.update(
                            construction_type_names(
                                child
                            )
                        )
        else:
            collected_constructed_type_names = set(constructed_type_names)
        receiver_constructor_factories = sorted_tuple(
            factory
            for statement in FunctionDefinition.within(node.body)
            if (factory := cls._receiver_constructor_factory(statement)) is not None
        )
        if not (
            constant_assignments
            or declared_type_names
            or collected_constructed_type_names
            or authority.declared_registry_shape
            or receiver_constructor_factories
        ):
            return None
        return cls(
            class_symbol=class_symbol,
            constant_assignments=constant_assignments,
            declared_type_names=declared_type_names,
            constructed_type_names=sorted_tuple(collected_constructed_type_names),
            declares_registry_shape=authority.declared_registry_shape,
            receiver_constructor_factories=receiver_constructor_factories,
        )


@dataclass(frozen=True)
class ReceiverConstructorAuthority(DefinedOrAbsent[bool]):
    """Resolve constructor calls through source-proved classmethod forwarding."""

    class_index: CompactClassFamilyIndex
    supplements: Mapping[str, SemanticClassSupplement]

    def defined(
        self, owner: CompactIndexedClass, declaration: CompactCallableMemberDeclaration
    ) -> tuple[bool, ...]:
        supplement = self.supplements.get(owner.symbol)
        if supplement is None or declaration.is_coroutine:
            return ()
        return ((declaration.name, declaration.line) in supplement.receiver_constructor_factories,)

    def constructor_symbol(
        self,
        parts: tuple[str, ...],
        resolve_class: Callable[[tuple[str, ...]], str | None],
    ) -> str | None:
        direct = resolve_class(parts)
        if direct is not None or len(parts) < 2:
            return direct
        receiver = resolve_class(parts[:-1])
        if receiver is None:
            return None
        method = parts[-1]
        return (
            receiver
            if any(self.class_index.member_in_mro(receiver, method).answer(self))
            else None
        )


@dataclass(frozen=True)
class CompactSemanticModuleProjection(CompactModuleIdentity):
    """One module's deferred semantic projections and class supplements."""

    projections: tuple[PresentationProjection, ...]
    class_supplements: tuple[SemanticClassSupplement, ...]
    type_checks: DeclaredTypeCheckModule


@dataclass(frozen=True)
class CompactSemanticProjectionDemand(CollectedFamilyDemand):
    """Focused-scan view that retains authorities but no context reports."""

    include_presentations: bool


def _class_reference_parts(node: ast.AST) -> tuple[str, ...] | None:
    if isinstance(node, ast.Subscript):
        return _class_reference_parts(node.value)
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        parent = _class_reference_parts(node.value)
        return None if parent is None else (*parent, node.attr)
    return None


@dataclass(frozen=True)
class DeferredModuleClassReferenceCollector:
    """Collect resolvable reference parts before the global class index exists."""

    parsed_module: ParsedModule

    @cached_property
    def constructor_assignment_reference_parts(
        self,
    ) -> dict[str, tuple[str, ...]]:
        assignments: dict[str, tuple[str, ...]] = {}
        for statement in self.parsed_module.module.body:
            pair = SingleAssignmentAndValueNameProjection(statement).pair
            if pair is None:
                continue
            target_name, value = pair
            if not isinstance(value, ast.Call):
                continue
            reference_parts = _class_reference_parts(value.func)
            if reference_parts is not None:
                assignments[target_name] = reference_parts
        return assignments

    def reference_parts_for_node(
        self,
        node: ast.AST,
    ) -> tuple[tuple[str, ...], ...]:
        collector = _DeferredClassReferencePartsVisitor(
            self.constructor_assignment_reference_parts
        )
        collector.visit(node)
        return sorted_tuple(collector.reference_parts)

    def collection_reference_parts_for_node(
        self,
        node: ast.AST,
    ) -> tuple[tuple[str, ...], ...]:
        collector = _CollectionDeferredClassReferencePartsVisitor(
            self.constructor_assignment_reference_parts
        )
        collector.visit(node)
        return sorted_tuple(collector.reference_parts)


class _DeferredClassReferencePartsVisitor(ast.NodeVisitor):
    def __init__(
        self,
        constructor_assignment_reference_parts: dict[str, tuple[str, ...]],
    ) -> None:
        self.constructor_assignment_reference_parts = (
            constructor_assignment_reference_parts
        )
        self.reference_parts: set[tuple[str, ...]] = set()

    def visit_Call(self, node: ast.Call) -> None:
        self._add(_class_reference_parts(node.func))
        for argument in node.args:
            self.visit(argument)
        for keyword in node.keywords:
            self.visit(keyword.value)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._add(_class_reference_parts(node))

    def visit_Name(self, node: ast.Name) -> None:
        self._add(
            self.constructor_assignment_reference_parts.get(
                node.id,
                (node.id,),
            )
        )

    def _add(self, reference_parts: tuple[str, ...] | None) -> None:
        if reference_parts is not None:
            self.reference_parts.add(reference_parts)


class _CollectionDeferredClassReferencePartsVisitor(_DeferredClassReferencePartsVisitor):
    """Also collect class qualifiers of `Class.attr` items inside collection literals,
    without scooping unrelated class arguments buried inside item constructor calls."""

    def visit_Call(self, node: ast.Call) -> None:
        self._add(_class_reference_parts(node.func))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._add(_class_reference_parts(node))
        self.visit(node.value)


class ProjectionSuppressionIntent(StrEnum):
    """Assignment-label intent tokens that mark lexical suppression vocabularies."""

    EXCLUDE = "exclude"
    EXCLUDED = "excluded"
    GENERIC = "generic"
    OPAQUE = "opaque"
    STOP = "stop"
    STOPWORD = "stopword"
    STOPWORDS = "stopwords"
    WEAK = "weak"


@dataclass(frozen=True)
class ProjectionSuppressionPolicy:
    """Classify projections whose labels declare non-authoritative suppression sets."""

    label: str

    @cached_property
    def label_tokens(self) -> frozenset[str]:
        return token_set(self.label)

    def suppresses_semantic_projection(self) -> bool:
        return any(
            intent.value in self.label_tokens for intent in ProjectionSuppressionIntent
        )


@dataclass(frozen=True, kw_only=True)
class AuthorityProjectionNames:
    """The affinity policy compares exactly the names a certificate summary reports."""

    authority_name: str
    projection_label: str
    projection_owner_symbol: str


@dataclass(frozen=True, kw_only=True)
class SemanticAuthorityAffinityPolicy(AuthorityProjectionNames):
    """Compare authority/projection names without generic role-token affinity."""

    projection_location_symbol: str

    @cached_property
    def authority_tokens(self) -> frozenset[str]:
        return self._specific_tokens(self.authority_name)

    @cached_property
    def projection_tokens(self) -> frozenset[str]:
        return self._specific_tokens(
            " ".join(
                (
                    self.projection_label,
                    self.projection_owner_symbol,
                    self.projection_location_symbol,
                )
            )
        )

    def has_authority_affinity(self) -> bool:
        return bool(self.authority_tokens & self.projection_tokens)

    @staticmethod
    def _specific_tokens(raw_name: str) -> frozenset[str]:
        weak_tokens = SemanticRoleIdentityToken.authority_affinity_weak_values()
        return frozenset(
            token
            for token in token_set(raw_name)
            if token not in weak_tokens
        )


@dataclass(frozen=True)
class SemanticAuthorityMatch(DataclassJsonReport):
    """Fact/token overlap carried by one authority-projection relation."""

    fact_refs: tuple[SemanticFactReference, ...]
    tokens: tuple[str, ...]
    coverage_ratio: float

    @classmethod
    def from_facts(cls, facts: tuple[SemanticFact, ...]) -> SemanticAuthorityMatch:
        return cls(
            fact_refs=tuple(
                SemanticFactReference(fact.authority_id, fact.fact_id) for fact in facts
            ),
            tokens=sorted_tuple(
                {
                    variant
                    for fact in facts
                    for variant in normalized_name_variants(fact.name)
                }
            ),
            coverage_ratio=1.0,
        )

    @classmethod
    def from_authority_matches(
        cls,
        facts: tuple[SemanticFact, ...],
        matches_by_fact_id: dict[str, set[str]],
        fact_references_by_id: dict[str, SemanticFactReference] | None = None,
        *,
        min_low_coverage_facts: int = 3,
    ) -> SemanticAuthorityMatch | None:
        if len(facts) < 2:
            return None
        active_fact_references = (
            {} if fact_references_by_id is None else fact_references_by_id
        )
        fact_refs: list[SemanticFactReference] = []
        for fact in facts:
            if fact.fact_id not in matches_by_fact_id:
                continue
            fact_ref = active_fact_references.get(fact.fact_id)
            if fact_ref is None:
                fact_ref = SemanticFactReference(fact.authority_id, fact.fact_id)
                active_fact_references[fact.fact_id] = fact_ref
            fact_refs.append(fact_ref)
        if len(fact_refs) < 2:
            return None
        tokens: set[str] = set()
        for fact_ref in fact_refs:
            tokens.update(matches_by_fact_id[fact_ref.fact_id])
        coverage_ratio = len(fact_refs) / len(facts)
        if coverage_ratio < 0.5 and len(fact_refs) < min_low_coverage_facts:
            return None
        return cls(
            fact_refs=tuple(fact_refs),
            tokens=sorted_tuple(tokens),
            coverage_ratio=coverage_ratio,
        )

    @property
    def fact_count(self) -> int:
        return len(self.fact_refs)


@dataclass(frozen=True)
class SemanticAuthorityProjectionRelation(
    SemanticAuthorityReference,
    SemanticProjectionReference,
):
    """Nominal classification of one authority-projection relationship."""

    match: SemanticAuthorityMatch

    @property
    def identity(self) -> tuple[str, str]:
        """Return the unique authority-projection endpoint identity."""
        return (self.authority_id, self.projection_id)

    @abstractmethod
    def certificate(
        self,
        graph_space: SemanticDescentGraphSpace,
    ) -> SemanticDescentCertificate:
        """Build the certificate owned by this relation leaf."""

    @abstractmethod
    def missing_descent_relations(self) -> tuple[MirrorEdge, ...]:
        """Project this relation into the detector's failure-only view."""

    @abstractmethod
    def rebase_proof_paths(
        self,
        source_roots: tuple[str, ...],
        target_roots: tuple[str, ...],
    ) -> SemanticAuthorityProjectionRelation:
        """Rebase source-bearing proof paths owned by this relation."""

    @abstractmethod
    def proof_file_paths(self) -> tuple[str, ...]:
        """Return source paths carried only by positive proof edges."""


@dataclass(frozen=True)
class MirrorEdge(SemanticAuthorityProjectionRelation):
    """Projection that repeats authority facts without a derivation path."""

    missing_derivation_path: str = ""

    def certificate(
        self,
        graph_space: SemanticDescentGraphSpace,
    ) -> DescentCertificate:
        if self.missing_derivation_path:
            return DescentCertificate.mirrored_without_descent(
                self,
                self.missing_derivation_path,
            )
        authority = graph_space.authority_catalog.authority_for_edge(self)
        projection = graph_space.projection_catalog.projection_for_edge(self)
        return DescentCertificate.from_mirror_candidate(
            self,
            SemanticMirrorEdgeCandidate(
                projection=projection,
                authority=authority,
                facts=(),
                match=self.match,
            ),
        )

    def missing_descent_relations(self) -> tuple[MirrorEdge, ...]:
        return (self,)

    def rebase_proof_paths(
        self,
        source_roots: tuple[str, ...],
        target_roots: tuple[str, ...],
    ) -> MirrorEdge:
        del source_roots, target_roots
        return self

    def proof_file_paths(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class SemanticDerivationEdge(SemanticAuthorityProjectionRelation):
    """Positive source-backed derivation from a projection to its authority."""

    proof_edges: tuple[AuthorityProofEdge, ...]

    def certificate(
        self,
        graph_space: SemanticDescentGraphSpace,
    ) -> SemanticDerivationCertificate:
        del graph_space
        return SemanticDerivationCertificate(self)

    def missing_descent_relations(self) -> tuple[MirrorEdge, ...]:
        return ()

    def rebase_proof_paths(
        self,
        source_roots: tuple[str, ...],
        target_roots: tuple[str, ...],
    ) -> SemanticDerivationEdge:
        return replace(
            self,
            proof_edges=tuple(
                replace(
                    proof,
                    file_path=rebase_checkout_path(
                        proof.file_path,
                        source_roots,
                        target_roots,
                    ),
                )
                for proof in self.proof_edges
            ),
        )

    def proof_file_paths(self) -> tuple[str, ...]:
        return tuple(proof.file_path for proof in self.proof_edges)


@dataclass(frozen=True)
class SemanticAuthorityProjectionResolution:
    """Complete typed classification of authority-projection candidates."""

    relations: tuple[SemanticAuthorityProjectionRelation, ...] = ()

    @classmethod
    def suppressed(cls) -> SemanticAuthorityProjectionResolution:
        return cls()

    @classmethod
    def mirrored(
        cls,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> SemanticAuthorityProjectionResolution:
        return cls(
            relations=(
                MirrorEdge(
                    authority_id=candidate.authority.authority_id,
                    projection_id=candidate.projection.projection_id,
                    match=candidate.match,
                ),
            ),
        )

    @classmethod
    def derived(
        cls,
        candidate: SemanticMirrorEdgeCandidate,
        proof_edges: tuple[AuthorityProofEdge, ...],
    ) -> SemanticAuthorityProjectionResolution:
        if not proof_edges:
            raise ValueError("semantic derivation requires at least one proof edge")
        return cls(
            relations=(
                SemanticDerivationEdge(
                    authority_id=candidate.authority.authority_id,
                    projection_id=candidate.projection.projection_id,
                    match=candidate.match,
                    proof_edges=proof_edges,
                ),
            ),
        )

    @classmethod
    def combine(
        cls,
        resolutions: Iterable[SemanticAuthorityProjectionResolution],
    ) -> SemanticAuthorityProjectionResolution:
        relation_index = UniqueIdentityIndexAuthority[
            tuple[str, str],
            SemanticAuthorityProjectionRelation,
            SemanticAuthorityProjectionRelation,
        ]()
        for resolution in resolutions:
            for relation in resolution.relations:
                relation_index.add(relation.identity, relation, relation)
        return cls(
            relations=sorted_tuple(
                relation_index.values_by_handle().values(),
                key=lambda item: (
                    -item.match.fact_count,
                    item.authority_id,
                    item.projection_id,
                ),
            ),
        )


@dataclass(frozen=True)
class SemanticMirrorEdgeCandidate:
    """Resolved projection/fact overlap before policy admissibility filtering."""

    projection: PresentationProjection
    authority: SemanticAuthority
    facts: tuple[SemanticFact, ...]
    match: SemanticAuthorityMatch

    @cached_property
    def matched_facts(self) -> tuple[SemanticFact, ...]:
        fact_ids = frozenset(ref.fact_id for ref in self.match.fact_refs)
        return tuple(fact for fact in self.facts if fact.fact_id in fact_ids)

    @cached_property
    def branch_like_projection(self) -> bool:
        return self.projection.kind.is_branch_like

    @cached_property
    def selects(self) -> bool:
        """Whether the projection reads only some of the authority's fields.

        Reading two keys of a record uses the record; it restates no
        enumeration the authority owns, and two shared field names do not say
        which record it is. A read of every field still mirrors the schema.
        A literal naming some members stays a mirror: the roster's choice
        belongs on the members, which is the repair its recipe writes.
        """

        if not self.projection.kind.is_mapping_read:
            return False
        named = frozenset(fact.fact_id for fact in self.matched_facts)
        return any(fact.fact_id not in named for fact in self.facts)

    @cached_property
    def authority_affinity(self) -> SemanticAuthorityAffinityPolicy:
        return SemanticAuthorityAffinityPolicy(
            authority_name=self.authority.name,
            projection_label=self.projection.label,
            projection_owner_symbol=self.projection.owner_symbol,
            projection_location_symbol=self.projection.location.symbol,
        )

    @cached_property
    def missing_derivation_path(self) -> str:
        return (
            f"{self.projection.kind.surface_label} `{self.projection.label}` "
            f"repeats {self.authority.kind.mirrored_fact_label} from "
            f"{self.authority.kind.value} `{self.authority.name}`; "
            f"{self.authority.kind.missing_derivation_instruction}"
        )


FactsByAuthorityId: TypeAlias = dict[str, tuple[SemanticFact, ...]]
AuthorityIdsByName: TypeAlias = dict[str, tuple[str, ...]]
AuthorityIdsByFactName: TypeAlias = dict[tuple[SemanticFactKind, str], frozenset[str]]
FactRefsByToken: TypeAlias = dict[str, tuple[SemanticFact, ...]]
FactMatchesByAuthority: TypeAlias = dict[str, dict[str, set[str]]]
ConstructionAuthorityCacheKey: TypeAlias = tuple[str, str]
CompactAuthorityIdsByNameValue: TypeAlias = str | tuple[str, ...]
_EMPTY_STRING_FROZENSET: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SemanticFactAuthorityIndex:
    """Authority-owned facts indexed without runtime default fallbacks."""

    facts: tuple[SemanticFact, ...]

    @cached_property
    def by_id(self) -> dict[str, SemanticFact]:
        return {fact.fact_id: fact for fact in self.facts}

    @cached_property
    def by_authority_id(self) -> FactsByAuthorityId:
        ordered_facts = sorted_tuple(
            self.facts,
            key=lambda fact: (fact.authority_id, fact.name, fact.fact_id),
        )
        return {
            authority_id: tuple(facts)
            for authority_id, facts in groupby(
                ordered_facts,
                key=lambda fact: fact.authority_id,
            )
        }

    def facts_for_authority(self, authority_id: str) -> tuple[SemanticFact, ...]:
        return self.by_authority_id[authority_id]

    def fact(self, fact_id: str) -> SemanticFact:
        return self.by_id[fact_id]

    def facts_for_edge(
        self,
        edge: SemanticAuthorityProjectionRelation,
    ) -> tuple[SemanticFact, ...]:
        return tuple(self.fact(fact_ref.fact_id) for fact_ref in edge.match.fact_refs)


@dataclass(frozen=True)
class SemanticFactSpecificityIndex:
    """Score whether matched facts identify a specific authority or generic roles."""

    facts: tuple[SemanticFact, ...]

    @cached_property
    def authority_ids_by_fact_name(self) -> AuthorityIdsByFactName:
        authority_ids: dict[tuple[SemanticFactKind, str], set[str]] = {}
        for fact in self.facts:
            authority_ids.setdefault((fact.kind, fact.name), set()).add(
                fact.authority_id
            )
        return {
            key: frozenset(value)
            for key, value in sorted(
                authority_ids.items(),
                key=lambda item: (item[0][0].value, item[0][1]),
            )
        }

    @cached_property
    def reused_fact_names(self) -> frozenset[tuple[SemanticFactKind, str]]:
        authority_id_by_fact_name: dict[tuple[SemanticFactKind, str], str] = {}
        reused_fact_names: set[tuple[SemanticFactKind, str]] = set()
        for fact in self.facts:
            key = (fact.kind, fact.name)
            authority_id = authority_id_by_fact_name.get(key)
            if authority_id is None:
                authority_id_by_fact_name[key] = fact.authority_id
            elif authority_id != fact.authority_id:
                reused_fact_names.add(key)
        return frozenset(reused_fact_names)

    def fact_is_reused_role(self, fact: SemanticFact) -> bool:
        return (fact.kind, fact.name) in self.reused_fact_names

    def matched_facts_are_reused_roles(
        self,
        matched_facts: tuple[SemanticFact, ...],
    ) -> bool:
        return bool(matched_facts) and all(
            self.fact_is_reused_role(fact) for fact in matched_facts
        )


@dataclass(frozen=True)
class SemanticAuthorityNameIndex:
    """Authority ids grouped by nominal source name."""

    authorities: tuple[SemanticAuthority, ...]

    @cached_property
    def by_name(self) -> AuthorityIdsByName:
        ordered_authorities = sorted_tuple(
            self.authorities,
            key=lambda authority: (authority.name, authority.authority_id),
        )
        return {
            name: tuple(authority.authority_id for authority in authorities)
            for name, authorities in groupby(
                ordered_authorities,
                key=lambda authority: authority.name,
            )
        }

    def contains_name(self, name: str) -> bool:
        return name in self.by_name

    def authority_ids_for_name(self, name: str) -> tuple[str, ...]:
        return self.by_name[name]


@dataclass(frozen=True)
class SemanticAuthorityCatalog:
    """Nominal lookup catalog for semantic authorities."""

    authorities: tuple[SemanticAuthority, ...]

    @cached_property
    def by_id(self) -> dict[str, SemanticAuthority]:
        return {authority.authority_id: authority for authority in self.authorities}

    def authority(self, authority_id: str) -> SemanticAuthority:
        return self.by_id[authority_id]

    def authority_for_edge(
        self,
        edge: SemanticAuthorityProjectionRelation,
    ) -> SemanticAuthority:
        return self.authority(edge.authority_id)


@dataclass(frozen=True)
class PresentationProjectionCatalog:
    """Nominal lookup catalog for presentation projections."""

    projections: tuple[PresentationProjection, ...]

    @cached_property
    def by_id(self) -> dict[str, PresentationProjection]:
        return {projection.projection_id: projection for projection in self.projections}

    def projection(self, projection_id: str) -> PresentationProjection:
        return self.by_id[projection_id]

    def projection_for_edge(
        self,
        edge: SemanticAuthorityProjectionRelation,
    ) -> PresentationProjection:
        return self.projection(edge.projection_id)


@dataclass(frozen=True)
class SemanticFactTokenIndex:
    """Fact references grouped by normalized presentation token."""

    facts: tuple[SemanticFact, ...]

    @cached_property
    def by_token(self) -> FactRefsByToken:
        refs_by_token: dict[str, list[SemanticFact]] = {}
        for fact in sorted(
            self.facts,
            key=lambda item: (item.authority_id, item.fact_id),
        ):
            for alias in fact.normalized_aliases:
                refs_by_token.setdefault(alias, []).append(fact)
        ordered_refs: FactRefsByToken = {}
        for token in sorted(refs_by_token):
            ordered_refs[token] = tuple(refs_by_token.pop(token))
        return ordered_refs

    def contains_token(self, token: str) -> bool:
        return token in self.by_token

    def refs_for_token(self, token: str) -> tuple[SemanticFact, ...]:
        return self.by_token[token]


@dataclass(frozen=True)
class SemanticFactTokenMatch(SemanticFactReference):
    """One presentation-token match against one authority-owned fact."""

    token_value: str


@dataclass(frozen=True)
class SemanticFactMatchIndex:
    """Projection matches grouped by authority and fact."""

    matches: tuple[SemanticFactTokenMatch, ...]

    @cached_property
    def by_authority(self) -> FactMatchesByAuthority:
        ordered_matches = sorted_tuple(
            self.matches,
            key=lambda match: (match.authority_id, match.fact_id, match.token_value),
        )
        return {
            authority_id: self._fact_matches(tuple(authority_matches))
            for authority_id, authority_matches in groupby(
                ordered_matches,
                key=lambda match: match.authority_id,
            )
        }

    @staticmethod
    def _fact_matches(
        matches: tuple[SemanticFactTokenMatch, ...],
    ) -> dict[str, set[str]]:
        return {
            fact_id: {match.token_value for match in fact_matches}
            for fact_id, fact_matches in groupby(
                matches,
                key=lambda match: match.fact_id,
            )
        }


@dataclass(frozen=True)
class ProjectionClassSymbolFactMatcher:
    """Match resolved projection class references to class-family facts."""

    projection: PresentationProjection
    class_index: ClassFamilyIndex
    authority_catalog: SemanticAuthorityCatalog
    fact_authority_index: SemanticFactAuthorityIndex

    def matches(self) -> tuple[SemanticFactTokenMatch, ...]:
        matches: list[SemanticFactTokenMatch] = []
        for class_symbol in self.projection.class_symbols:
            indexed_class = self.class_index.class_for(class_symbol)
            if indexed_class is None:
                continue
            matches.extend(self._matches_for_indexed_class(indexed_class))
        return tuple(matches)

    def _matches_for_indexed_class(
        self,
        indexed_class: IndexedClass,
    ) -> tuple[SemanticFactTokenMatch, ...]:
        matches: list[SemanticFactTokenMatch] = []
        for authority_id in self.class_index.ancestor_symbols(indexed_class.symbol):
            if authority_id not in self.authority_catalog.by_id:
                continue
            authority = self.authority_catalog.authority(authority_id)
            if not authority.kind.is_class_family_like:
                continue
            fact_id = f"{authority_id}:{indexed_class.symbol}"
            if fact_id not in self.fact_authority_index.by_id:
                continue
            matches.extend(
                SemanticFactTokenMatch(
                    authority_id=authority_id,
                    fact_id=fact_id,
                    token_value=token_value,
                )
                for token_value in normalized_name_variants(indexed_class.simple_name)
            )
        return tuple(matches)


@dataclass(frozen=True)
class SemanticDescentCertificate(DataclassJsonReport):
    """Nominal certificate emitted by one authority-projection relation leaf."""

    edge: SemanticAuthorityProjectionRelation
    status: ClassVar[DescentStatus]
    report_status = json_report_alias("status", field_name="status")


@dataclass(frozen=True)
class DescentCertificate(SemanticDescentCertificate):
    """Certificate for a mirror relation that lacks semantic descent."""

    status = DescentStatus.MIRRORED_WITHOUT_DESCENT
    edge: MirrorEdge
    missing_derivation_path: str

    @classmethod
    def mirrored_without_descent(
        cls,
        edge: MirrorEdge,
        path_description: str,
    ) -> DescentCertificate:
        return cls(edge, path_description)

    @classmethod
    def from_mirror_candidate(
        cls,
        edge: MirrorEdge,
        candidate: SemanticMirrorEdgeCandidate,
    ) -> DescentCertificate:
        return cls.mirrored_without_descent(edge, candidate.missing_derivation_path)


@dataclass(frozen=True)
class SemanticDerivationCertificate(SemanticDescentCertificate):
    """Positive certificate preserving the source edges that prove descent."""

    status = DescentStatus.DESCENDS_TO_AUTHORITY
    edge: SemanticDerivationEdge

    proof_edges = AliasProperty[tuple[AuthorityProofEdge, ...]]('edge.proof_edges')


@dataclass(frozen=True)
class SemanticAuthorityInventory:
    """Authorities and their facts as one construction result."""

    authorities: tuple[SemanticAuthority, ...]
    facts: tuple[SemanticFact, ...]


@dataclass(frozen=True)
class SemanticDescentGraphSpace(SemanticAuthorityInventory):
    projections: tuple[PresentationProjection, ...]

    @cached_property
    def fact_authority_index(self) -> SemanticFactAuthorityIndex:
        return SemanticFactAuthorityIndex(self.facts)

    @cached_property
    def authority_name_index(self) -> SemanticAuthorityNameIndex:
        return SemanticAuthorityNameIndex(self.authorities)

    @cached_property
    def authority_catalog(self) -> SemanticAuthorityCatalog:
        return SemanticAuthorityCatalog(self.authorities)

    @cached_property
    def projection_catalog(self) -> PresentationProjectionCatalog:
        return PresentationProjectionCatalog(self.projections)

    @cached_property
    def fact_token_index(self) -> SemanticFactTokenIndex:
        return SemanticFactTokenIndex(self.facts)

    @cached_property
    def fact_specificity_index(self) -> SemanticFactSpecificityIndex:
        return SemanticFactSpecificityIndex(self.facts)

    @cached_property
    def facts_by_authority_id(self) -> FactsByAuthorityId:
        return self.fact_authority_index.by_authority_id


@dataclass(frozen=True)
class ResolvedDescentCertificate:
    """One missing-descent certificate joined to its graph-owned declarations."""

    certificate: DescentCertificate
    authority: SemanticAuthority
    projection: PresentationProjection
    _fact_authority_index: SemanticFactAuthorityIndex = field(
        repr=False,
        compare=False,
    )

    @classmethod
    def from_graph(
        cls,
        graph: SemanticDescentGraphSpace,
        certificate: DescentCertificate,
    ) -> ResolvedDescentCertificate:
        edge = certificate.edge
        return cls(
            certificate=certificate,
            authority=graph.authority_catalog.authority_for_edge(edge),
            projection=graph.projection_catalog.projection_for_edge(edge),
            _fact_authority_index=graph.fact_authority_index,
        )

    @cached_property
    def matched_facts(self) -> tuple[SemanticFact, ...]:
        return self._fact_authority_index.facts_for_edge(self.certificate.edge)

    @cached_property
    def matched_names(self) -> tuple[str, ...]:
        return tuple(fact.name for fact in self.matched_facts)

    @cached_property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            self.projection.location,
            self.authority.location,
            *(fact.location for fact in self.matched_facts),
        )


@dataclass(frozen=True)
class ResolvedDescentCertificateSelection:
    """One exact finding selection projected from resolved graph certificates."""

    graph: SemanticDescentGraph
    certificates: tuple[ResolvedDescentCertificate, ...]

    @cached_property
    def authority_names(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(certificate.authority.name for certificate in self.certificates)
        )

    @cached_property
    def matched_fact_count(self) -> int:
        return sum(
            resolved.certificate.edge.match.fact_count
            for resolved in self.certificates
        )

    @cached_property
    def authority_kinds(self) -> tuple[SemanticAuthorityKind, ...]:
        return tuple(
            dict.fromkeys(
                resolved.authority.kind for resolved in self.certificates
            )
        )

    @cached_property
    def projection_kinds(self) -> tuple[PresentationProjectionKind, ...]:
        return tuple(
            dict.fromkeys(
                resolved.projection.kind for resolved in self.certificates
            )
        )

    def authority_claim_resolver(self) -> AuthorityClaimResolver:
        return AuthorityClaimResolver(self.graph)

    def authority_claim_for_certificate(
        self,
        certificate: ResolvedDescentCertificate,
    ) -> AuthorityClaim:
        return AuthorityClaim.from_authority(certificate.authority)

    @cached_property
    def authority_claims(self) -> tuple[AuthorityClaimResolution, ...]:
        resolutions_by_claim: dict[AuthorityClaim, AuthorityClaimResolution] = {}
        resolver = self.authority_claim_resolver()
        for certificate in self.certificates:
            resolution = resolver.resolve(
                self.authority_claim_for_certificate(certificate)
            )
            resolutions_by_claim[resolution.claim] = resolution
        return tuple(resolutions_by_claim.values())


@dataclass(frozen=True)
class RepositoryBackedDescentCertificateSelection(ResolvedDescentCertificateSelection):
    """Certificate selection resolving authority claims against proved repository declarations."""

    repository_graph: SemanticDescentGraph

    def authority_claim_resolver(self) -> AuthorityClaimResolver:
        return AuthorityClaimResolver(self.repository_graph)

    def authority_claim_for_certificate(
        self,
        certificate: ResolvedDescentCertificate,
    ) -> AuthorityClaim:
        return AuthorityClaim(claimed_symbol=certificate.authority.name)


@dataclass(frozen=True)
class FindingDescentCertificateAuthority:
    """Resolve finding identities to exact graph-owned descent certificates."""

    graph: SemanticDescentGraph

    @cached_property
    def certificates_by_projection_id(
        self,
    ) -> dict[str, tuple[DescentCertificate, ...]]:
        grouped: dict[str, list[DescentCertificate]] = {}
        for certificate in self.graph.missing_descent_certificates:
            grouped.setdefault(certificate.edge.projection_id, []).append(certificate)
        return {
            projection_id: tuple(certificates)
            for projection_id, certificates in grouped.items()
        }

    @cached_property
    def certificate_rank_by_relation_identity(self) -> dict[tuple[str, str], int]:
        return {
            certificate.edge.identity: rank
            for rank, certificate in enumerate(self.graph.missing_descent_certificates)
        }

    def resolved_certificate_for_finding(
        self,
        finding: RefactorFinding,
    ) -> ResolvedDescentCertificate:
        return self.resolved_selection_for_findings((finding,)).certificates[0]

    def resolved_selection_for_findings(
        self,
        findings: tuple[RefactorFinding, ...],
    ) -> ResolvedDescentCertificateSelection:
        certificates_by_identity: dict[tuple[str, str], DescentCertificate] = {}
        for finding in findings:
            certificates = self.certificates_by_projection_id.get(
                semantic_descent_finding_projection_id(finding),
                (),
            )
            if len(certificates) != 1:
                raise ValueError(
                    f"Finding {finding.stable_id} requires exactly one "
                    "semantic-descent certificate; "
                    f"found {len(certificates)}."
                )
            certificate = certificates[0]
            certificates_by_identity.setdefault(
                certificate.edge.identity,
                certificate,
            )
        return self._selection(
            tuple(
                ResolvedDescentCertificate.from_graph(self.graph, certificate)
                for certificate in sorted(
                    certificates_by_identity.values(),
                    key=lambda certificate: self.certificate_rank_by_relation_identity[
                        certificate.edge.identity
                    ],
                )
            )
        )

    def _selection(
        self,
        certificates: tuple[ResolvedDescentCertificate, ...],
    ) -> ResolvedDescentCertificateSelection:
        return ResolvedDescentCertificateSelection(
            graph=self.graph,
            certificates=certificates,
        )


@dataclass(frozen=True)
class SemanticDescentGraph(SemanticDescentGraphSpace):
    """Repository graph with one nominal authority-projection relation set."""

    relations: tuple[SemanticAuthorityProjectionRelation, ...]
    supports_incremental_overlay: bool = False

    @property
    def certificates(self) -> tuple[SemanticDescentCertificate, ...]:
        return tuple(relation.certificate(self) for relation in self.relations)

    @property
    def missing_descent_relations(self) -> tuple[MirrorEdge, ...]:
        return tuple(
            missing_relation
            for relation in self.relations
            for missing_relation in relation.missing_descent_relations()
        )

    @property
    def missing_descent_certificates(self) -> tuple[DescentCertificate, ...]:
        return tuple(
            relation.certificate(self) for relation in self.missing_descent_relations
        )

    @classmethod
    def from_resolution(
        cls,
        graph_space: SemanticDescentGraphSpace,
        resolution: SemanticAuthorityProjectionResolution,
        *,
        supports_incremental_overlay: bool = False,
    ) -> SemanticDescentGraph:
        return cls(
            authorities=graph_space.authorities,
            facts=graph_space.facts,
            projections=graph_space.projections,
            relations=resolution.relations,
            supports_incremental_overlay=supports_incremental_overlay,
        )

    def as_incremental_predecessor(
        self,
        identity: SemanticDescentGraphCacheIdentity,
        current_identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraph | None:
        """Return this graph when it can serve as an incremental predecessor or exact match."""

        if not self.supports_incremental_overlay and identity.cache_token != current_identity.cache_token:
            return None
        return self

    def overlay_if_supported(
        self,
        modules: tuple[ParsedModule, ...],
        changed_modules: tuple[ParsedModule, ...],
    ) -> SemanticDescentGraph | None:
        """Overlay changed modules when this graph supports incremental module overlay."""

        if not self.supports_incremental_overlay:
            return None
        return self.overlay_modules(modules, changed_modules)

    def overlay_modules(
        self,
        modules: tuple[ParsedModule, ...],
        changed_modules: tuple[ParsedModule, ...],
    ) -> SemanticDescentGraph:
        """This graph over `modules`, of which `changed_modules` changed."""

        if not changed_modules or not self.supports_incremental_overlay:
            return self
        return SemanticDescentGraphModuleOverlay(
            base_graph=self,
            modules=modules,
            changed_modules=changed_modules,
        ).graph()


@dataclass(frozen=True)
class SemanticDescentGraphModuleOverlay:
    """Refresh changed modules inside a cached repository semantic graph."""

    base_graph: SemanticDescentGraph
    modules: tuple[ParsedModule, ...]
    changed_modules: tuple[ParsedModule, ...]

    def graph(self) -> SemanticDescentGraph:
        class_index = self.merged_class_index()
        authority_catalog = SemanticAuthorityBuilder.from_class_index(
            class_index
        ).build()
        projections = self.merged_projections(class_index)
        graph_space = SemanticDescentGraphSpace(
            authority_catalog.authorities,
            authority_catalog.facts,
            projections,
        )
        resolution = self.merged_resolution(graph_space, class_index)
        return SemanticDescentGraph.from_resolution(
            graph_space,
            resolution,
            supports_incremental_overlay=True,
        )

    def merged_resolution(
        self,
        graph_space: SemanticDescentGraphSpace,
        class_index: ClassFamilyIndex,
    ) -> SemanticAuthorityProjectionResolution:
        return SemanticMirrorResolver(
            graph_space.authorities,
            graph_space.facts,
            graph_space.projections,
            class_index,
        ).resolve()

    def merged_class_index(self) -> ClassFamilyIndex:
        return ClassFamilyIndexBuilder(self.modules).build()

    def merged_projections(
        self,
        class_index: ClassFamilyIndex,
    ) -> tuple[PresentationProjection, ...]:
        changed_path_texts = self.changed_path_texts
        unchanged_projections = tuple(
            projection
            for projection in self.base_graph.projections
            if resolved_source_path_text(projection.location.file_path)
            not in changed_path_texts
        )
        changed_projections = SemanticProjectionCollector(
            self.changed_modules,
            class_index,
        ).collect()
        return sorted_tuple(
            (*unchanged_projections, *changed_projections),
            key=lambda item: (item.location.file_path, item.location.line, item.label),
        )

    @cached_property
    def changed_path_texts(self) -> frozenset[str]:
        return frozenset(module.resolved_file_path for module in self.changed_modules)


@dataclass(frozen=True)
class SemanticDescentAuthorityKindCount(SemanticRecord):
    """Count of graph authorities for one nominal authority kind."""

    authority_kind: SemanticAuthorityKind
    count: int


@dataclass(frozen=True)
class SemanticDescentProjectionKindCount(SemanticRecord):
    """Count of graph projections for one presentation projection kind."""

    projection_kind: PresentationProjectionKind
    count: int


@dataclass(frozen=True, kw_only=True)
class SemanticDescentCertificateSummary(AuthorityProjectionNames, SemanticRecord):
    """Compact report row for one missing semantic-descent certificate."""

    authority_kind: SemanticAuthorityKind
    projection_kind: PresentationProjectionKind
    file_path: str
    line: int
    matched_fact_count: int
    coverage_ratio: float
    matched_tokens: tuple[str, ...]
    missing_derivation_path: str

    @classmethod
    def from_resolved_certificate(
        cls,
        resolved: ResolvedDescentCertificate,
    ) -> SemanticDescentCertificateSummary:
        certificate = resolved.certificate
        edge = certificate.edge
        authority = resolved.authority
        projection = resolved.projection
        return cls(
            authority_name=authority.name,
            authority_kind=authority.kind,
            projection_label=projection.label,
            projection_kind=projection.kind,
            projection_owner_symbol=projection.owner_symbol,
            file_path=projection.location.file_path,
            line=projection.location.line,
            matched_fact_count=edge.match.fact_count,
            coverage_ratio=edge.match.coverage_ratio,
            matched_tokens=edge.match.tokens,
            missing_derivation_path=certificate.missing_derivation_path,
        )


@dataclass(frozen=True)
class SemanticDescentGraphReport(SemanticRecord):
    """Compact acceptance report for cached semantic-descent graph objects."""

    authority_count: int
    fact_count: int
    projection_count: int
    relation_count: int
    missing_descent_count: int
    authorities_by_kind: tuple[SemanticDescentAuthorityKindCount, ...]
    projections_by_kind: tuple[SemanticDescentProjectionKindCount, ...]
    top_certificates: tuple[SemanticDescentCertificateSummary, ...]

    @classmethod
    def from_graph(
        cls,
        graph: SemanticDescentGraph,
        *,
        certificate_limit: int = 10,
    ) -> SemanticDescentGraphReport:
        resolved_certificates = sorted_tuple(
            (
                ResolvedDescentCertificate.from_graph(graph, certificate)
                for certificate in graph.missing_descent_certificates
            ),
            key=lambda item: (
                -item.certificate.edge.match.fact_count,
                item.authority.name,
                item.projection.label,
            ),
        )
        return cls(
            authority_count=len(graph.authorities),
            fact_count=len(graph.facts),
            projection_count=len(graph.projections),
            relation_count=len(graph.relations),
            missing_descent_count=len(graph.missing_descent_relations),
            authorities_by_kind=tuple(
                SemanticDescentAuthorityKindCount(authority_kind, count)
                for authority_kind, count in sorted(
                    Counter(authority.kind for authority in graph.authorities).items()
                )
            ),
            projections_by_kind=tuple(
                SemanticDescentProjectionKindCount(projection_kind, count)
                for projection_kind, count in sorted(
                    Counter(projection.kind for projection in graph.projections).items()
                )
            ),
            top_certificates=tuple(
                SemanticDescentCertificateSummary.from_resolved_certificate(resolved)
                for resolved in resolved_certificates[:certificate_limit]
            ),
        )


@dataclass(frozen=True)
class SemanticDescentGraphPayloadReport(SemanticRecord):
    """JSON-facing report that separates repository and finding-backed graphs."""

    active_graph_source: str
    repository_graph: SemanticDescentGraphReport
    finding_backed_graph: SemanticDescentGraphReport | None = None

    @classmethod
    def from_graphs(
        cls,
        repository_graph: SemanticDescentGraph,
        *,
        finding_backed_graph: SemanticDescentGraph | None = None,
        certificate_limit: int = 10,
    ) -> SemanticDescentGraphPayloadReport:
        repository_report = SemanticDescentGraphReport.from_graph(
            repository_graph,
            certificate_limit=certificate_limit,
        )
        finding_backed_report = (
            None
            if finding_backed_graph is None
            else SemanticDescentGraphReport.from_graph(
                finding_backed_graph,
                certificate_limit=certificate_limit,
            )
        )
        active_graph_source = "repository"
        if (
            not repository_report.missing_descent_count
            and finding_backed_report is not None
            and finding_backed_report.missing_descent_count
        ):
            active_graph_source = "finding_backed"
        return cls(
            active_graph_source=active_graph_source,
            repository_graph=repository_report,
            finding_backed_graph=finding_backed_report,
        )


def semantic_descent_finding_authority_id(finding: RefactorFinding) -> str:
    return f"finding:{finding.stable_id}:authority"


def semantic_descent_finding_projection_id(finding: RefactorFinding) -> str:
    return f"finding:{finding.stable_id}:projection"


@dataclass(frozen=True)
class FindingBackedSemanticDescentGraphRequest:
    """Graph request for findings projected into semantic-descent certificates."""

    findings: tuple[RefactorFinding, ...]

    @cached_property
    def graph(self) -> SemanticDescentGraph:
        """The graph this immutable request derives, held by the request."""

        authorities: list[SemanticAuthority] = []
        facts: list[SemanticFact] = []
        projections: list[PresentationProjection] = []
        edges: list[MirrorEdge] = []
        for finding in self.findings:
            descent = FindingBackedSemanticDescent(finding)
            authorities.append(descent.authority)
            facts.extend(descent.facts)
            projections.append(descent.projection)
            edges.append(descent.edge)
        graph_space = SemanticDescentGraphSpace(
            authorities=sorted_tuple(authorities, key=lambda item: item.authority_id),
            facts=sorted_tuple(facts, key=lambda item: item.fact_id),
            projections=sorted_tuple(projections, key=lambda item: item.projection_id),
        )
        graph = SemanticDescentGraph.from_resolution(
            graph_space,
            SemanticAuthorityProjectionResolution(
                relations=sorted_tuple(
                    edges,
                    key=lambda item: item.projection_id,
                ),
            ),
        )
        return graph


@dataclass(frozen=True)
class FindingBackedSemanticDescent:
    """One finding projected once into its complete semantic-descent subgraph."""

    finding: RefactorFinding

    @cached_property
    def projection_location(self) -> SourceLocation:
        return self.finding.required_projection_evidence()

    @cached_property
    def _resolved_authority_evidence(self) -> tuple[SourceLocation, bool]:
        return self.finding.resolved_authority_evidence()

    @property
    def authority_location(self) -> SourceLocation:
        return self._resolved_authority_evidence[0]

    @property
    def authority_claim_provenance(self) -> AuthorityClaimProvenance:
        return (
            AuthorityClaimProvenance.DETECTOR_SOURCE_EVIDENCE
            if self._resolved_authority_evidence[1]
            else AuthorityClaimProvenance.INFERRED_FROM_PROJECTION
        )

    @cached_property
    def authority_id(self) -> str:
        return semantic_descent_finding_authority_id(self.finding)

    @cached_property
    def authority_name(self) -> str:
        location, is_detector_source = self._resolved_authority_evidence
        metric_candidates = self.finding.metrics.semantic_authority_name_candidates()
        evidence_candidates = self.evidence_owner_candidates
        location_candidates = self._authority_name_candidates(location.symbol)
        authority_candidates = (
            (*location_candidates, *evidence_candidates)
            if is_detector_source
            else (
                *metric_candidates[:1],
                *evidence_candidates,
                *location_candidates,
                *metric_candidates[1:],
            )
        )
        return (
            first_specific_name(*authority_candidates)
            or location.symbol
        )

    @cached_property
    def evidence_owner_candidates(self) -> tuple[str, ...]:
        owner_names = tuple(
            self._symbol_owner_name(location.symbol)
            for location in self.finding.evidence
        )
        owner_names = tuple(name for name in owner_names if name)
        if len(owner_names) <= 1:
            return owner_names
        return tuple(
            dict.fromkeys(
                (
                    CLASS_NAME_ALGEBRA.public_name_from_tokens(
                        CLASS_NAME_ALGEBRA.longest_common_token_prefix(owner_names)
                    ),
                    CLASS_NAME_ALGEBRA.public_name_from_tokens(
                        CLASS_NAME_ALGEBRA.longest_common_token_suffix(owner_names)
                    ),
                    *owner_names,
                )
            )
        )

    @cached_property
    def facts(self) -> tuple[SemanticFact, ...]:
        metric_names = self.finding.metrics.semantic_fact_names()
        witnesses = (
            tuple((name, self.projection_location) for name in metric_names)
            if metric_names
            else tuple(
                (location.symbol, location) for location in self.finding.evidence
            )
        )
        return tuple(
            SemanticFact(
                authority_id=self.authority_id,
                fact_id=f"{self.authority_id}:fact:{index}",
                kind=SemanticFactKind.FINDING_EVIDENCE,
                name=name,
                aliases=(name,),
                location=location,
            )
            for index, (name, location) in enumerate(witnesses)
        )

    @cached_property
    def authority(self) -> SemanticAuthority:
        return SemanticAuthority(
            authority_id=self.authority_id,
            kind=SemanticAuthorityKind.FINDING_DECLARED_AUTHORITY,
            name=self.authority_name,
            location=self.authority_location,
            fact_ids=tuple(fact.fact_id for fact in self.facts),
            claim_provenance=self.authority_claim_provenance,
        )

    @cached_property
    def projection(self) -> PresentationProjection:
        return PresentationProjection(
            projection_id=semantic_descent_finding_projection_id(self.finding),
            kind=PresentationProjectionKind.DETECTOR_FINDING,
            label=self.finding.title,
            owner_symbol=self.finding.detector_id,
            location=self.projection_location,
            tokens=tuple(
                PresentationToken(
                    value=fact.name,
                    kind=PresentationTokenKind.STRING_LITERAL,
                    role=PresentationTokenRole.COLLECTION_ITEM,
                    written=fact.name,
                )
                for fact in self.facts
            ),
            source_text=self.finding.stable_id,
        )

    @cached_property
    def edge(self) -> MirrorEdge:
        return MirrorEdge(
            authority_id=self.authority_id,
            projection_id=self.projection.projection_id,
            match=SemanticAuthorityMatch.from_facts(self.facts),
            missing_derivation_path=(
                self.finding.relation_context
                or "detector finding reports a mirror without a derivation path"
            ),
        )

    @staticmethod
    def _authority_name_candidates(symbol: str) -> tuple[str, ...]:
        if "." not in symbol:
            return (symbol,)
        owner, _member = symbol.split(".", 1)
        return (owner, symbol)

    @classmethod
    def _symbol_owner_name(cls, symbol: str) -> str:
        owner = symbol.split(":", 1)[0]
        return cls._authority_name_candidates(owner)[0]


def build_finding_backed_semantic_descent_graph(
    findings: tuple[RefactorFinding, ...],
) -> SemanticDescentGraph:
    """Project semantic-mirror detector findings into descent graph certificates."""

    return FindingBackedSemanticDescentGraphRequest(findings).graph


bag_delimiters: frozenset[str] = frozenset((",", "/", "|"))

generic_tokens: frozenset[str] = (
    SemanticRoleIdentityToken.identity_axis_values()
    | frozenset(
        (
            "authority",
            "candidate",
            "generic",
            "level",
            "local",
            "logic",
            "mapping",
            "projection",
            "semantic",
            "unknown",
        )
    )
)

def first_specific_name(*names: str | None) -> str | None:
    for name in names:
        if name is not None and is_specific_name(name):
            return name
    return None

def is_specific_name(name: str) -> bool:
    tokens = token_set(name)
    return bool(
        name
        and not any(delimiter in name for delimiter in bag_delimiters)
        and tokens
        and tokens - generic_tokens
    )


class SemanticDescentGraphCacheLookup:
    """Base result of loading one semantic-descent graph cache entry."""

    graph: SemanticDescentGraph | None = None
    identity: SemanticDescentGraphCacheIdentity | None = None

    def resolve_or_store(self, request, identity, cache):
        """Return the cached graph when present, else build and store it."""
        if self.graph is not None:
            return self.graph
        graph = request.graph
        cache.store(identity, graph)
        return graph

    def predecessor_graph(
        self,
        current_identity: SemanticDescentGraphCacheIdentity,
        loaded_graphs: dict[str, SemanticDescentGraph],
    ) -> SemanticDescentGraph | None:
        del current_identity, loaded_graphs
        return None

    def overlay_for_modules(
        self,
        modules: ParsedModuleSet,
        roots: tuple[Path, ...],
        current_identity: SemanticDescentGraphCacheIdentity,
        cache: SemanticDescentGraphCache,
        loaded_graphs: dict[str, SemanticDescentGraph],
    ) -> SemanticDescentGraph | None:
        del modules, roots, current_identity, cache, loaded_graphs
        return None

    def or_nearest_predecessor(
        self,
        cache: SemanticDescentGraphCache,
        identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphCacheLookup:
        """Return this lookup on a hit, otherwise search `cache` for the nearest predecessor."""

        return cache.load_nearest_predecessor(identity, fallback=self)


@dataclass(frozen=True)
class SemanticDescentGraphCacheDisabled(SemanticDescentGraphCacheLookup):
    """Graph cache lookup result when persistence is disabled."""


@dataclass(frozen=True)
class SemanticDescentGraphCacheMiss(SemanticDescentGraphCacheLookup):
    """Graph cache lookup result when no matching entry exists."""


@dataclass(frozen=True)
class SemanticDescentGraphCacheHit(SemanticDescentGraphCacheLookup):
    """Graph cache lookup result with a valid graph payload."""

    graph: SemanticDescentGraph
    identity: SemanticDescentGraphCacheIdentity

    def or_nearest_predecessor(
        self,
        cache: SemanticDescentGraphCache,
        identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphCacheLookup:
        del cache, identity
        return self

    def predecessor_graph(
        self,
        current_identity: SemanticDescentGraphCacheIdentity,
        loaded_graphs: dict[str, SemanticDescentGraph],
    ) -> SemanticDescentGraph | None:
        graph = self.graph.as_incremental_predecessor(self.identity, current_identity)
        if graph is not None:
            loaded_graphs[self.identity.cache_token] = graph
        return graph

    def overlay_for_modules(
        self,
        modules: ParsedModuleSet,
        roots: tuple[Path, ...],
        current_identity: SemanticDescentGraphCacheIdentity,
        cache: SemanticDescentGraphCache,
        loaded_graphs: dict[str, SemanticDescentGraph],
    ) -> SemanticDescentGraph | None:
        previous_signatures_by_path = {
            signature.path: signature for signature in self.identity.modules
        }
        current_signatures_by_path = {
            signature.path: signature for signature in current_identity.modules
        }
        if not (
            previous_signatures_by_path.keys() <= current_signatures_by_path.keys()
        ):
            return None
        module_signatures = tuple(
            SemanticDescentModuleSignature.from_module(module, roots)
            for module in modules
        )
        changed_modules = tuple(
            module
            for module, module_signature in zip(
                modules,
                module_signatures,
                strict=True,
            )
            if previous_signatures_by_path.get(module_signature.path)
            != current_signatures_by_path[module_signature.path]
        )
        graph = self.graph.overlay_if_supported(tuple(modules), changed_modules)
        if graph is None:
            return None
        cache.store(current_identity, graph)
        loaded_graphs[current_identity.cache_token] = graph
        return graph


def _rebase_source_location(
    location: SourceLocation,
    source_roots: tuple[str, ...],
    target_roots: tuple[str, ...],
) -> SourceLocation:
    if not location.file_path:
        return location
    return replace(
        location,
        file_path=rebase_checkout_path(
            location.file_path,
            source_roots,
            target_roots,
        ),
    )



def rebase_semantic_descent_graph(
    graph: SemanticDescentGraph,
    source_roots: tuple[str, ...],
    target_roots: tuple[str, ...],
) -> SemanticDescentGraph:
    """Validate and rebase every source-bearing graph record to target roots."""

    if not source_roots or not target_roots:
        raise CacheCheckoutPathError(
            "semantic graph cache has no admitted presentation roots"
        )
    if source_roots == target_roots:
        # Exact-cache publication and lookup do not relocate the graph.  Keep
        # path admission validation, but perform it once per distinct path and
        # retain the already immutable graph instead of rebuilding tens of
        # thousands of duplicate source-bearing records.
        file_paths = {
            location.file_path
            for location in (
                *(authority.location for authority in graph.authorities),
                *(fact.location for fact in graph.facts),
                *(projection.location for projection in graph.projections),
            )
            if location.file_path
        }
        file_paths.update(
            file_path
            for relation in graph.relations
            for file_path in relation.proof_file_paths()
            if file_path
        )
        for file_path in file_paths:
            checkout_relative_path(file_path, source_roots)
        return graph
    return replace(
        graph,
        authorities=tuple(
            replace(
                authority,
                location=_rebase_source_location(
                    authority.location,
                    source_roots,
                    target_roots,
                ),
            )
            for authority in graph.authorities
        ),
        facts=tuple(
            replace(
                fact,
                location=_rebase_source_location(
                    fact.location,
                    source_roots,
                    target_roots,
                ),
            )
            for fact in graph.facts
        ),
        projections=tuple(
            replace(
                projection,
                location=_rebase_source_location(
                    projection.location,
                    source_roots,
                    target_roots,
                ),
            )
            for projection in graph.projections
        ),
        relations=tuple(
            relation.rebase_proof_paths(source_roots, target_roots)
            for relation in graph.relations
        ),
    )


@dataclass(frozen=True)
class SemanticDescentGraphCacheEntry:
    """Persisted exact semantic graph and its invalidation identity."""

    identity: SemanticDescentGraphCacheIdentity
    graph: SemanticDescentGraph

    def lookup(
        self,
        requested_identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphCacheLookup:
        if self.identity != requested_identity:
            return SemanticDescentGraphCacheMiss()
        try:
            graph = rebase_semantic_descent_graph(
                self.graph,
                self.identity.presentation_roots,
                requested_identity.presentation_roots,
            )
        except CacheCheckoutPathError:
            return SemanticDescentGraphCacheMiss()
        return SemanticDescentGraphCacheHit(graph, requested_identity)


@dataclass(frozen=True)
class SemanticDescentGraphLatestPointer:
    """Persisted lightweight pointer to the latest exact graph in one family."""

    family_identity: SemanticDescentGraphCacheFamilyIdentity
    identity: SemanticDescentGraphCacheIdentity

    @classmethod
    def from_identity(
        cls,
        identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphLatestPointer:
        return cls(
            SemanticDescentGraphCacheFamilyIdentity.from_identity(identity),
            identity,
        )

    def identity_for(
        self,
        requested_family_identity: SemanticDescentGraphCacheFamilyIdentity,
    ) -> SemanticDescentGraphCacheIdentity | None:
        if (
            self.family_identity != requested_family_identity
            or SemanticDescentGraphCacheFamilyIdentity.from_identity(self.identity)
            != self.family_identity
        ):
            return None
        return self.identity.relocated_to(
            requested_family_identity.presentation_roots
        )


SemanticDescentGraphCachePayloadT = TypeVar("SemanticDescentGraphCachePayloadT")


@dataclass(frozen=True)
class SemanticDescentGraphCache:
    """Persistent graph cache for repo-wide semantic descent context."""

    storage_root: Path | None
    max_exact_entry_count: int = 4

    def _load_typed_payload(
        self,
        cache_path: Path,
        payload_type: type[SemanticDescentGraphCachePayloadT],
    ) -> SemanticDescentGraphCachePayloadT | None:
        scan_deadline_checkpoint("semantic_descent_cache_load")
        try:
            with suspend_cyclic_gc():
                with cache_path.open("rb") as handle:
                    payload = pickle.load(handle)
        except FileNotFoundError:
            return None
        except (
            OSError,
            pickle.PickleError,
            EOFError,
            AttributeError,
            ImportError,
            TypeError,
            ValueError,
        ):
            # Cache entries are derived artifacts.  A process may have been
            # interrupted while publishing an entry created by an older,
            # non-atomic writer, or a Python/schema upgrade may make the
            # pickle unreadable.  Neither condition is a source-analysis
            # failure: verify it as a miss and rebuild from authoritative
            # source instead.
            return None
        scan_deadline_checkpoint("semantic_descent_cache_validation")
        return payload if isinstance(payload, payload_type) else None

    def load(
        self,
        identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphCacheLookup:
        if self.storage_root is None:
            return SemanticDescentGraphCacheDisabled()
        entry = self._load_typed_payload(
            self._entry_path(identity),
            SemanticDescentGraphCacheEntry,
        )
        if entry is None:
            return SemanticDescentGraphCacheMiss()
        return entry.lookup(identity)

    def load_latest(
        self,
        family_identity: SemanticDescentGraphCacheFamilyIdentity,
    ) -> SemanticDescentGraphCacheLookup:
        if self.storage_root is None:
            return SemanticDescentGraphCacheDisabled()
        pointer = self._load_typed_payload(
            self._latest_path(family_identity),
            SemanticDescentGraphLatestPointer,
        )
        if pointer is None:
            return SemanticDescentGraphCacheMiss()
        identity = pointer.identity_for(family_identity)
        if identity is None:
            return SemanticDescentGraphCacheMiss()
        return self.load(identity)

    def load_incremental_predecessor(
        self,
        identity: SemanticDescentGraphCacheIdentity,
    ) -> SemanticDescentGraphCacheLookup:
        """Load the nearest exact graph that can be overlaid toward identity."""

        exact_family_lookup = self.load_latest(
            SemanticDescentGraphCacheFamilyIdentity.from_identity(identity)
        )
        return exact_family_lookup.or_nearest_predecessor(self, identity)

    def load_nearest_predecessor(
        self,
        identity: SemanticDescentGraphCacheIdentity,
        *,
        fallback: SemanticDescentGraphCacheLookup,
    ) -> SemanticDescentGraphCacheLookup:
        if self.storage_root is None:
            return fallback
        nearest_identity = max(
            (
                candidate
                for candidate in self._latest_identities()
                if candidate.is_incremental_predecessor_of(identity)
            ),
            key=lambda candidate: (
                len(candidate.modules),
                candidate.cache_token,
            ),
            default=None,
        )
        if nearest_identity is None:
            return fallback
        return self.load(
            nearest_identity.relocated_to(identity.presentation_roots)
        )

    def _latest_identities(self) -> tuple[SemanticDescentGraphCacheIdentity, ...]:
        if self.storage_root is None:
            return ()
        identities: list[SemanticDescentGraphCacheIdentity] = []
        for latest_path in self.storage_root.glob("latest-*.pickle"):
            pointer = self._load_typed_payload(
                latest_path,
                SemanticDescentGraphLatestPointer,
            )
            if pointer is None:
                continue
            identity = pointer.identity_for(pointer.family_identity)
            if identity is not None:
                identities.append(identity)
        return tuple(identities)

    @staticmethod
    def _store_typed_payload_atomic(
        cache_path: Path,
        payload: SemanticDescentGraphCachePayloadT,
    ) -> None:
        """Publish one pickle only after its complete bytes are durable."""

        file_descriptor, temporary_path_text = tempfile.mkstemp(
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_path_text)
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, cache_path)
            SemanticDescentGraphCache._sync_directory_if_supported(cache_path.parent)
        except BaseException:
            try:
                os.close(file_descriptor)
            except OSError:
                pass
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _sync_directory_if_supported(directory_path: Path) -> None:
        """Durably sync a cache directory where the host filesystem permits it."""

        try:
            directory_descriptor = os.open(directory_path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_descriptor)
        except OSError:
            pass
        finally:
            try:
                os.close(directory_descriptor)
            except OSError:
                pass

    def store(
        self,
        identity: SemanticDescentGraphCacheIdentity,
        graph: SemanticDescentGraph,
    ) -> None:
        if self.storage_root is None:
            return
        try:
            validated_graph = rebase_semantic_descent_graph(
                graph,
                identity.presentation_roots,
                identity.presentation_roots,
            )
            self.storage_root.mkdir(parents=True, exist_ok=True)
            self._store_typed_payload_atomic(
                self._entry_path(identity),
                SemanticDescentGraphCacheEntry(identity, validated_graph),
            )
            pointer = SemanticDescentGraphLatestPointer.from_identity(identity)
            self._store_typed_payload_atomic(
                self._latest_path(pointer.family_identity),
                pointer,
            )
            self._prune_exact_entries(self._entry_path(identity))
        except (OSError, CacheCheckoutPathError):
            return

    def _prune_exact_entries(self, protected_path: Path) -> None:
        if self.storage_root is None:
            return
        exact_paths = [
            path
            for path in self.storage_root.glob("*.pickle")
            if not path.name.startswith("latest-")
        ]
        exact_paths.sort(
            key=lambda path: (
                path == protected_path,
                path.stat().st_mtime,
            ),
            reverse=True,
        )
        for stale_path in exact_paths[max(1, self.max_exact_entry_count) :]:
            try:
                stale_path.unlink()
            except OSError:
                continue

    def _entry_path(self, identity: SemanticDescentGraphCacheIdentity) -> Path:
        if self.storage_root is None:
            raise ValueError("semantic descent graph cache directory is disabled")
        return self.storage_root / f"{identity.cache_token}.pickle"

    def _latest_path(
        self,
        family_identity: SemanticDescentGraphCacheFamilyIdentity,
    ) -> Path:
        if self.storage_root is None:
            raise ValueError("semantic descent graph cache directory is disabled")
        return self.storage_root / f"latest-{family_identity.cache_token}.pickle"


@dataclass(frozen=True)
class SemanticDescentGraphBuildRequest:
    """Immutable authority for deriving one repository semantic-descent graph."""

    modules: ParsedModuleSet

    @cached_property
    def graph(self) -> SemanticDescentGraph:
        """This request's graph, built once and held by the request."""

        scan_deadline_checkpoint("semantic_descent_class_index")
        class_index = self.modules.fact(ClassFamilyIndex)
        scan_deadline_checkpoint("semantic_descent_authorities")
        authority_catalog = SemanticAuthorityBuilder.from_class_index(
            class_index
        ).build()
        scan_deadline_checkpoint("semantic_descent_projections")
        projections = SemanticProjectionCollector(
            self.modules,
            class_index,
        ).collect()
        scan_deadline_checkpoint("semantic_descent_mirror_edges")
        resolution = SemanticMirrorResolver(
            authority_catalog.authorities,
            authority_catalog.facts,
            projections,
            class_index,
        ).resolve()
        graph_space = SemanticDescentGraphSpace(
            authority_catalog.authorities,
            authority_catalog.facts,
            projections,
        )
        scan_deadline_checkpoint("semantic_descent_certificates")
        return SemanticDescentGraph.from_resolution(
            graph_space,
            resolution,
            supports_incremental_overlay=True,
        )


def build_semantic_descent_graph(
    modules: ParsedModuleSet,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> SemanticDescentGraph:
    """Build the cached semantic-descent graph for parsed modules."""

    request = SemanticDescentGraphBuildRequest(modules)
    resolved_cache_dir = (
        cache_dir
        if cache_dir is not None
        else semantic_descent_graph_cache_dir_authority_cache_dir(request.modules)
    )
    if use_cache and resolved_cache_dir is not None:
        identity = SemanticDescentGraphCacheIdentity.from_modules(request.modules)
        cache = SemanticDescentGraphCache(resolved_cache_dir)
        cache_lookup = cache.load(identity)
        return cache_lookup.resolve_or_store(request, identity, cache)
    return request.graph


def load_cached_semantic_descent_graph_for_roots(
    roots: tuple[Path, ...],
    *,
    cache_dir: Path | None,
    source_policy: PythonSourcePathPolicy | None = None,
) -> SemanticDescentGraph | None:
    """Load a semantic-descent graph cache entry addressable before AST parsing."""

    identities = python_module_path_identities_for_roots(
        roots,
        source_policy=source_policy,
    )
    identity = SemanticDescentGraphCacheIdentity.from_path_identities(
        identities,
        roots=roots,
    )
    return SemanticDescentGraphCache(cache_dir).load(identity).graph


def load_latest_semantic_descent_graph_for_roots(
    roots: tuple[Path, ...],
    *,
    cache_dir: Path | None,
    source_policy: PythonSourcePathPolicy | None = None,
) -> SemanticDescentGraph | None:
    """Load the latest graph for a source-set family before AST parsing."""

    identities = python_module_path_identities_for_roots(
        roots,
        source_policy=source_policy,
    )
    family_identity = SemanticDescentGraphCacheFamilyIdentity.from_path_identities(
        identities,
        roots=roots,
    )
    return SemanticDescentGraphCache(cache_dir).load_latest(family_identity).graph


def semantic_descent_graph_cache_dir_authority_cache_dir(modules: ParsedModuleSet) -> Path | None:
    if not modules:
        return None
    return default_semantic_descent_cache_dir()


@dataclass(frozen=True)
class SemanticAuthorityBuilder:
    """Build authorities once from source-form-independent declarations."""

    declarations: tuple[SemanticAuthorityDeclaration, ...]

    @classmethod
    def from_class_index(
        cls,
        class_index: ClassFamilyIndex,
    ) -> SemanticAuthorityBuilder:
        context = AstSemanticAuthorityBuildContext(class_index)
        return cls(
            tuple(
                context.declaration_for(indexed_class)
                for indexed_class in sorted_tuple(
                    class_index.classes_by_symbol.values(),
                    key=lambda item: item.symbol,
                )
            )
        )

    @classmethod
    def from_compact_class_index(
        cls,
        class_index: CompactClassFamilyIndex,
        supplements_by_symbol: Mapping[str, SemanticClassSupplement],
    ) -> SemanticAuthorityBuilder:
        with suspend_cyclic_gc():
            context = CompactSemanticAuthorityBuildContext(
                class_index,
                supplements_by_symbol,
            )
            return cls(
                tuple(
                    context.declaration_for(indexed_class)
                    for indexed_class in sorted_tuple(
                        class_index.classes_by_symbol.values(),
                        key=lambda item: item.symbol,
                    )
                )
            )

    def build(self) -> SemanticAuthorityInventory:
        with suspend_cyclic_gc():
            authorities: list[SemanticAuthority] = []
            facts: list[SemanticFact] = []
            provider = SemanticAuthorityProvider()
            for declaration in self.declarations:
                provider_result = provider.provide(declaration)
                if provider_result is None:
                    continue
                indexed_class = declaration.indexed_class
                authorities.append(
                    SemanticAuthority(
                        authority_id=indexed_class.symbol,
                        kind=provider_result.kind,
                        name=indexed_class.simple_name,
                        location=SourceLocation(
                            indexed_class.file_path,
                            indexed_class.line,
                            indexed_class.qualname,
                        ),
                        fact_ids=tuple(fact.fact_id for fact in provider_result.facts),
                    )
                )
                facts.extend(provider_result.facts)
            return SemanticAuthorityInventory(
                authorities=sorted_tuple(
                    authorities,
                    key=lambda item: item.authority_id,
                ),
                facts=sorted_tuple(facts, key=lambda item: item.fact_id),
            )


@dataclass(frozen=True)
class SemanticAuthorityProviderResult:
    """Authority kind and facts selected by one authority provider."""

    kind: SemanticAuthorityKind
    facts: tuple[SemanticFact, ...]


@dataclass(frozen=True)
class SemanticAuthorityBuildContext(ABC, Generic[IndexedClassDeclarationT]):
    """Project one indexed source form into shared authority declarations."""

    class_index: ClassDeclarationIndex[IndexedClassDeclarationT]
    _aliases_by_symbol: dict[str, tuple[str, ...]] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def declaration_for(
        self,
        indexed_class: IndexedClassDeclarationT,
    ) -> SemanticAuthorityDeclaration:
        symbol = indexed_class.symbol
        return SemanticAuthorityDeclaration(
            indexed_class=indexed_class,
            supplement=self.supplement_for(indexed_class),
            _class_facts_loader=(
                (lambda s=symbol: self.class_facts_for(s))  # type: ignore[misc]
                if len(self.class_index.descendant_symbols(symbol)) >= 2
                else None
            ),
        )

    def _cached_aliases_for(
        self,
        indexed_class: IndexedClassDeclarationT,
    ) -> tuple[str, ...]:
        cache = self._aliases_by_symbol
        symbol = indexed_class.symbol
        cached = cache.get(symbol)
        if cached is not None:
            return cached
        computed = self.aliases_for(indexed_class)
        cache[symbol] = computed
        return computed

    def class_facts_for(
        self,
        authority_symbol: str,
    ) -> tuple[SemanticFact, ...]:
        descendant_symbols = self.class_index.descendant_symbols(authority_symbol)
        if len(descendant_symbols) < 2:
            return ()
        return tuple(
            SemanticFact.class_member(
                authority_symbol,
                descendant,
                self._cached_aliases_for(descendant),
            )
            for descendant_symbol in descendant_symbols
            if (descendant := self.class_index.class_for(descendant_symbol)) is not None
        )

    @abstractmethod
    def supplement_for(
        self,
        indexed_class: IndexedClassDeclarationT,
    ) -> SemanticClassSupplement | None:
        raise NotImplementedError

    @abstractmethod
    def aliases_for(
        self,
        indexed_class: IndexedClassDeclarationT,
    ) -> tuple[str, ...]:
        raise NotImplementedError


@dataclass(frozen=True)
class AstSemanticAuthorityBuildContext(SemanticAuthorityBuildContext[IndexedClass]):
    """Project AST-backed class declarations into provider input."""

    class_index: ClassFamilyIndex

    def supplement_for(
        self,
        indexed_class: IndexedClass,
    ) -> SemanticClassSupplement | None:
        return SemanticClassSupplement.from_class_declaration(
            indexed_class.symbol,
            indexed_class.node,
            constructed_type_names=(),
        )

    def aliases_for(self, indexed_class: IndexedClass) -> tuple[str, ...]:
        values: list[str] = []
        for name, value in AutoRegisterClassAuthority(
            indexed_class.node
        ).assignment_pairs:
            if name.startswith("__"):
                continue
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, str)
                and PresentationTokenProjection.looks_like_semantic_literal(value.value)
            ):
                values.append(value.value)
        return sorted_tuple(values)


@dataclass(frozen=True)
class CompactSemanticAuthorityBuildContext(
    SemanticAuthorityBuildContext[CompactIndexedClass]
):
    """Project compact class declarations into the same provider input."""

    class_index: CompactClassFamilyIndex
    supplements_by_symbol: Mapping[str, SemanticClassSupplement]

    def supplement_for(
        self,
        indexed_class: CompactIndexedClass,
    ) -> SemanticClassSupplement | None:
        return self.supplements_by_symbol.get(indexed_class.symbol)

    def aliases_for(
        self,
        indexed_class: CompactIndexedClass,
    ) -> tuple[str, ...]:
        return tuple(
            value
            for name, value in indexed_class.direct_constant_string_assignments
            if not name.startswith("__")
            if PresentationTokenProjection.looks_like_semantic_literal(value)
        )


@dataclass(frozen=True)
class SemanticAuthorityDeclaration:
    """One source-form-independent class declaration for authority selection."""

    indexed_class: ClassDeclaration
    supplement: SemanticClassSupplement | None
    _class_facts: tuple[SemanticFact, ...] | None = None
    _class_facts_loader: Callable[[], tuple[SemanticFact, ...]] | None = None

    @property
    def class_facts(self) -> tuple[SemanticFact, ...]:
        if self._class_facts is not None:
            return self._class_facts
        if self._class_facts_loader is None:
            return ()
        return self._class_facts_loader()

    @property
    def is_enum(self) -> bool:
        return PYTHON_ENUM_BASE_AUTHORITY.matches_any(
            self.indexed_class.declared_base_names
        )


class ClassFamilySemanticAuthorityProvider:
    """Terminal fallback for conventional and AutoRegister class families."""

    def provide(
        self,
        declaration: SemanticAuthorityDeclaration,
    ) -> SemanticAuthorityProviderResult | None:
        class_facts = declaration.class_facts
        if not class_facts:
            return None
        supplement = declaration.supplement
        return SemanticAuthorityProviderResult(
            (
                SemanticAuthorityKind.AUTOREGISTER_FAMILY
                if declaration.indexed_class.declares_autoregister_meta
                or (supplement is not None and supplement.declares_registry_shape)
                else SemanticAuthorityKind.CLASS_FAMILY
            ),
            class_facts,
        )


class DataclassSemanticAuthorityProvider(ClassFamilySemanticAuthorityProvider):
    """Prefer dataclass field schemas, then continue to class-family facts."""

    def provide(
        self,
        declaration: SemanticAuthorityDeclaration,
    ) -> SemanticAuthorityProviderResult | None:
        indexed_class = declaration.indexed_class
        dataclass_declaration = indexed_class.dataclass_declaration
        runtime_declaration = dataclass_declaration.runtime_declaration
        if runtime_declaration is None or not runtime_declaration.is_dataclass_decorator:
            return super().provide(declaration)
        facts = tuple(
            SemanticFact.dataclass_field(indexed_class, field.name, field.line)
            for field in dataclass_declaration.fields
            if field.role.contributes_semantic_field
        )
        if len(facts) >= 2:
            return SemanticAuthorityProviderResult(
                SemanticAuthorityKind.DATACLASS_SCHEMA,
                facts,
            )
        return super().provide(declaration)


class SemanticAuthorityProvider(DataclassSemanticAuthorityProvider):
    """Complete MRO-owned authority selection: enum, dataclass, then family."""

    def provide(
        self,
        declaration: SemanticAuthorityDeclaration,
    ) -> SemanticAuthorityProviderResult | None:
        indexed_class = declaration.indexed_class
        supplement = declaration.supplement
        if declaration.is_enum and supplement is not None:
            facts = tuple(
                SemanticFact.enum_member(
                    indexed_class,
                    name,
                    line,
                    string_value,
                )
                for name, line, string_value in supplement.constant_assignments
            )
            if len(facts) >= 2:
                return SemanticAuthorityProviderResult(
                    SemanticAuthorityKind.ENUM,
                    facts,
                )
        return super().provide(declaration)


@dataclass(frozen=True)
class SemanticProjectionCollector:
    """Collect presentation-level projections from parsed modules."""

    modules: Sequence[ParsedModule]
    class_index: ClassFamilyIndex

    def collect(self) -> tuple[PresentationProjection, ...]:
        projections: list[PresentationProjection] = []
        supplements: dict[str, SemanticClassSupplement] = {}
        resolvers: dict[str, ModuleClassReferenceResolver] = {}
        for parsed_module in self.modules:
            visitor = _ProjectionVisitor(parsed_module, self.class_index)
            visitor.visit(parsed_module.module)
            projections.extend(visitor.projections)
            supplements.update(
                (item.class_symbol, item) for item in visitor.class_supplements
            )
            resolvers[parsed_module.file_path] = ModuleClassReferenceResolver(
                parsed_module, self.class_index
            )
        if any(item.receiver_constructor_factories for item in supplements.values()):
            authority = ReceiverConstructorAuthority(
                CompactClassFamilyIndex.from_modules(tuple(self.modules)), supplements
            )
            for index, projection in enumerate(projections):
                resolver = resolvers[projection.location.file_path]
                symbols = projection.resolved_read_constructor_symbols(
                    lambda parts: authority.constructor_symbol(
                        parts,
                        lambda reference: resolver.symbol_for_reference(
                            ast.parse(".".join(reference), mode="eval").body
                        ),
                    ),
                    self.class_index,
                )
                projections[index] = replace(
                    projection,
                    class_symbols=sorted_tuple(set(projection.class_symbols) | set(symbols)),
                )
        return sorted_tuple(
            projections,
            key=lambda item: (item.location.file_path, item.location.line, item.label),
        )


def _collect_demanded_semantic_projection_from_ast(
    parsed_module: ParsedModule,
    demand: object,
) -> list[object]:
    if not isinstance(demand, CompactSemanticProjectionDemand):
        raise TypeError("semantic projection demand has the wrong authority type")
    return list(
        CompactSemanticModuleProjectionFamily._collect(
            parsed_module,
            include_presentations=demand.include_presentations,
        )
    )


class CompactSemanticModuleProjectionFamily(
    AstFreeCollectedFamily[CompactSemanticModuleProjection]
):
    """Persist deferred semantic-descent facts without repository ASTs."""

    item_type = CompactSemanticModuleProjection
    cache_payload_max_bytes = 1_000_000

    @classmethod
    def stable_cache_digest_for_checkout(
        cls,
        items: tuple[CompactSemanticModuleProjection, ...],
        relocation: CheckoutRelocation,
    ) -> StableCacheDigest:
        return fast_portable_cache_digest(
            items,
            relocation,
            file_path_types=(
                CompactSemanticModuleProjection,
                SourceLocation,
            ),
        )
    ast_demand_collector = staticmethod(
        _collect_demanded_semantic_projection_from_ast
    )

    @classmethod
    def class_supplements_from_syntax_index(
        cls,
        parsed_module: ParsedModule,
    ) -> tuple[SemanticClassSupplement, ...]:
        """Derive context-only supplements from the module's class definitions."""

        if "class " not in parsed_module.source:
            return ()
        indexed_class_nodes = iter_class_definitions(
            list(parsed_module.module.body)
        )
        if not indexed_class_nodes:
            return ()
        constructed_type_names_by_class_id: dict[int, set[str]] = {}
        for _qualname, class_node in indexed_class_nodes:
            class_id = id(class_node)
            names: set[str] | None = None
            stack: list[ast.AST] = [
                statement
                for statement in class_node.body
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            while stack:
                node = stack.pop()
                node_type = type(node)
                if node_type is ast.Call:
                    assert isinstance(node, ast.Call)
                    func = node.func
                    func_type = type(func)
                    if func_type is ast.Name:
                        assert isinstance(func, ast.Name)
                        if names is None:
                            names = set()
                        names.add(func.id)
                    elif func_type is ast.Attribute:
                        assert isinstance(func, ast.Attribute)
                        last = func.attr
                        prev: str | None = None
                        cur: ast.expr = func.value
                        if type(cur) is ast.Name:
                            assert isinstance(cur, ast.Name)
                            prev = cur.id
                        elif type(cur) is ast.Attribute:
                            assert isinstance(cur, ast.Attribute)
                            prev = cur.attr
                            cur = cur.value
                            while type(cur) is ast.Attribute:
                                assert isinstance(cur, ast.Attribute)
                                cur = cur.value
                            if type(cur) is not ast.Name:
                                prev = None
                        if prev is not None:
                            if names is None:
                                names = set()
                            names.add(last)
                            names.add(prev)
                if node_type in (ast.Name, ast.Constant, ast.Load, ast.Store, ast.Del):
                    continue
                node_dict = node.__dict__
                for field_name in node_type._fields:
                    child = node_dict.get(field_name)
                    if type(child) is list:
                        for item in child:
                            if isinstance(item, ast.AST):
                                stack.append(item)
                    elif isinstance(child, ast.AST):
                        stack.append(child)
            if names:
                constructed_type_names_by_class_id[class_id] = names

        return tuple(
            supplement
            for qualname, class_node in indexed_class_nodes
            if (
                supplement := SemanticClassSupplement.from_class_declaration(
                    f"{parsed_module.module_name}.{qualname}",
                    class_node,
                    constructed_type_names=constructed_type_names_by_class_id.get(
                        id(class_node), ()
                    ),
                )
            )
            is not None
        )

    @classmethod
    def report_demand(
        cls,
        target_items: tuple[object, ...],
        config: object,
    ) -> CompactSemanticProjectionDemand:
        """Retain authority supplements while omitting unused presentations."""

        del cls, target_items, config
        return CompactSemanticProjectionDemand(include_presentations=False)

    @classmethod
    def project_cached_demand(
        cls,
        items: tuple[object, ...],
        demand: object,
    ) -> tuple[CompactSemanticModuleProjection, ...]:
        """Project a cached semantic family through its exact demand."""

        if not isinstance(demand, CompactSemanticProjectionDemand):
            raise TypeError("semantic projection demand has the wrong authority type")
        return tuple(
            replace(
                item,
                projections=(item.projections if demand.include_presentations else ()),
                type_checks=(
                    item.type_checks
                    if demand.include_presentations
                    else replace(item.type_checks, checks=())
                ),
            )
            for item in items
            if isinstance(item, cls.item_type)
        )

    @classmethod
    def collect(
        cls,
        parsed_module: ParsedModule,
    ) -> list[CompactSemanticModuleProjection]:
        return cls._collect(parsed_module, include_presentations=True)

    @classmethod
    def _collect(
        cls,
        parsed_module: ParsedModule,
        *,
        include_presentations: bool,
    ) -> list[CompactSemanticModuleProjection]:
        visitor = None
        if include_presentations:
            visitor = _ProjectionVisitor(parsed_module, None)
            visitor.visit(parsed_module.module)
        return [
            CompactSemanticModuleProjection(
                module_name=parsed_module.module_name,
                file_path=parsed_module.file_path,
                type_checks=DeclaredTypeCheckModule.collect(
                    parsed_module, include_checks=include_presentations
                ),
                projections=sorted_tuple(
                    (() if visitor is None else visitor.projections),
                    key=lambda item: (
                        item.location.file_path,
                        item.location.line,
                        item.label,
                    ),
                ),
                class_supplements=(
                    cls.class_supplements_from_syntax_index(parsed_module)
                    if visitor is None
                    else visitor.class_supplements
                ),
            )
        ]


class CompactSemanticAuthorityModuleProjectionFamily(
    CollectedFamily[CompactSemanticModuleProjection]
):
    """Persist presentation-free semantic authorities for focused scans."""

    item_type = CompactSemanticModuleProjection
    cache_payload_max_bytes = 1_000_000

    @classmethod
    def collect(
        cls,
        parsed_module: ParsedModule,
    ) -> list[CompactSemanticModuleProjection]:
        return CompactSemanticModuleProjectionFamily._collect(
            parsed_module,
            include_presentations=False,
        )


@dataclass(frozen=True)
class CompactSemanticDescentResolution:
    """Resolved compact graph space and its declaration-to-view relations."""

    graph_space: SemanticDescentGraphSpace
    relation_resolution: SemanticAuthorityProjectionResolution

    def graph(self) -> SemanticDescentGraph:
        return SemanticDescentGraph.from_resolution(
            self.graph_space,
            self.relation_resolution,
        )


@dataclass(frozen=True)
class _CompactSemanticDescentBaseline:
    """Settled baseline for incremental semantic-descent updates within one scan scope."""

    class_by_path: Mapping[str, CompactModuleClassProjection]
    sem_by_path: Mapping[str, CompactSemanticModuleProjection]
    class_index: CompactClassFamilyIndex
    supplements_by_symbol: Mapping[str, SemanticClassSupplement]
    inventory: SemanticAuthorityInventory
    authority_by_id: Mapping[str, SemanticAuthority]
    facts_by_authority_id: Mapping[str, tuple[SemanticFact, ...]]
    authority_catalog: SemanticAuthorityCatalog
    fact_authority_index: SemanticFactAuthorityIndex
    fact_token_index: SemanticFactTokenIndex
    fact_specificity_index: SemanticFactSpecificityIndex
    fact_name_authority_ids: Mapping[tuple[SemanticFactKind, str], frozenset[str]]
    resolved_projections_by_path: Mapping[str, tuple[PresentationProjection, ...]]
    resolved_projections: tuple[PresentationProjection, ...]
    modules_with_refs: frozenset[str]
    resolved_syms_by_path: Mapping[str, frozenset[str]]
    importers_by_target_module: Mapping[str, frozenset[str]]
    star_import_paths: frozenset[str]
    reused_fact_names: frozenset[tuple[SemanticFactKind, str]]
    all_relations: tuple[SemanticAuthorityProjectionRelation, ...]
    resolution: CompactSemanticDescentResolution
    proj_by_id: Mapping[str, PresentationProjection]
    projs_by_token: Mapping[str, tuple[PresentationProjection, ...]]
    projs_by_class_symbol: Mapping[str, tuple[PresentationProjection, ...]]
    projs_by_owner_construction_name: Mapping[str, tuple[PresentationProjection, ...]]
    projs_by_lineage_class_symbol: Mapping[str, tuple[PresentationProjection, ...]]


@ScanCache.cached
def _base_semantic_descent_slot() -> list[_CompactSemanticDescentBaseline | None]:
    return [None]


def _module_has_unresolved_projection_refs(
    module_projection: CompactSemanticModuleProjection,
) -> bool:
    for projection in module_projection.projections:
        if projection.class_reference_parts or projection.mapping_read_constructors:
            return True
        if any(pair.value_class_reference_parts for pair in projection.key_value_pairs):
            return True
    return False


@dataclass(frozen=True)
class CompactSemanticDescentRepository:
    """Nominal owner of an AST-free repository semantic-descent derivation."""

    semantic_projections: Sequence[CompactSemanticModuleProjection]
    class_projections: Sequence[CompactModuleClassProjection]
    class_index: CompactClassFamilyIndex

    @cached_property
    def _baseline_delta(
        self,
    ) -> tuple[
        _CompactSemanticDescentBaseline,
        frozenset[str],
        frozenset[str],
    ] | None:
        if ScanCache.active() is None:
            return None
        base = _base_semantic_descent_slot()[0]
        if base is None:
            return None
        if len(self.class_projections) < 20:
            return None
        cur_class_by_path = {p.file_path: p for p in self.class_projections}
        cur_sem_by_path = {p.file_path: p for p in self.semantic_projections}
        changed_class_paths = {
            path
            for path, proj in cur_class_by_path.items()
            if base.class_by_path.get(path) is not proj
        } | (set(base.class_by_path) - set(cur_class_by_path))
        changed_sem_paths = {
            path
            for path, proj in cur_sem_by_path.items()
            if base.sem_by_path.get(path) is not proj
        } | (set(base.sem_by_path) - set(cur_sem_by_path))
        if len(changed_class_paths | changed_sem_paths) > max(
            32, len(self.class_projections) // 4
        ):
            return None
        return (
            base,
            frozenset(changed_class_paths),
            frozenset(changed_sem_paths),
        )

    @cached_property
    def _supplements_by_symbol(self) -> dict[str, SemanticClassSupplement]:
        return {
            supplement.class_symbol: supplement for supplement in self.supplements
        }

    @classmethod
    def from_projection_groups(
        cls,
        projections_by_family: dict[
            type[CollectedFamily],
            Sequence[object],
        ],
        *,
        class_index: CompactClassFamilyIndex,
    ) -> CompactSemanticDescentRepository:
        """Recover the typed semantic join declared by its fact families."""

        return cls.from_projections(
            CompactSemanticModuleProjectionFamily.modules_in(projections_by_family),
            CompactModuleClassProjectionFamily.modules_in(projections_by_family),
            class_index=class_index,
        )

    @classmethod
    def from_projection_groups_with_index(
        cls,
        projections_by_family: dict[
            type[CollectedFamily],
            Sequence[object],
        ],
    ) -> CompactSemanticDescentRepository:
        """Build one shared semantic-descent repository anchored by the scan's class index."""

        repo = cls.from_projection_groups(
            projections_by_family,
            class_index=CompactClassFamilyIndex.from_projection_groups(
                projections_by_family
            ),
        )
        if ScanCache.active() is not None and _base_semantic_descent_slot()[0] is None:
            _ = repo.resolve()
        else:
            _ = repo.authority_catalog
        return repo

    @classmethod
    def require(cls, context: object | None) -> CompactSemanticDescentRepository:
        if not isinstance(context, cls):
            raise TypeError("compact semantic-descent repository context is unavailable")
        return context

    @classmethod
    def from_projections(
        cls,
        semantic_projections: Sequence[CompactSemanticModuleProjection],
        class_projections: Sequence[CompactModuleClassProjection],
        *,
        class_index: CompactClassFamilyIndex | None = None,
    ) -> CompactSemanticDescentRepository:
        return cls(
            semantic_projections=semantic_projections,
            class_projections=class_projections,
            class_index=(
                build_compact_class_family_index(class_projections)
                if class_index is None
                else class_index
            ),
        )

    @cached_property
    def class_reference_resolver(self) -> CompactClassReferenceResolver:
        return CompactClassReferenceResolver.from_index(
            self.class_projections,
            self.class_index,
        )

    @cached_property
    def supplements(self) -> tuple[SemanticClassSupplement, ...]:
        return tuple(
            supplement
            for projection in self.semantic_projections
            for supplement in projection.class_supplements
        )

    @cached_property
    def authority_catalog(self) -> SemanticAuthorityInventory:
        delta = self._baseline_delta
        if delta is not None:
            base, changed_class_paths, changed_sem_paths = delta
            if not changed_class_paths and not changed_sem_paths:
                return base.inventory
            cur_class_by_path = {p.file_path: p for p in self.class_projections}
            cur_sem_by_path = {p.file_path: p for p in self.semantic_projections}
            direct_changed_symbols: set[str] = set()
            for path in changed_class_paths:
                old_p = base.class_by_path.get(path)
                cur_p = cur_class_by_path.get(path)
                old_by_sym = (
                    {c.symbol: c for c in old_p.classes} if old_p is not None else {}
                )
                cur_by_sym = (
                    {c.symbol: c for c in cur_p.classes} if cur_p is not None else {}
                )
                for sym in old_by_sym.keys() | cur_by_sym.keys():
                    if old_by_sym.get(sym) != cur_by_sym.get(sym):
                        direct_changed_symbols.add(sym)
            for path in changed_sem_paths:
                old_s = base.sem_by_path.get(path)
                cur_s = cur_sem_by_path.get(path)
                old_sup = (
                    {s.class_symbol: s for s in old_s.class_supplements}
                    if old_s is not None
                    else {}
                )
                cur_sup = (
                    {s.class_symbol: s for s in cur_s.class_supplements}
                    if cur_s is not None
                    else {}
                )
                for sym in old_sup.keys() | cur_sup.keys():
                    if old_sup.get(sym) != cur_sup.get(sym):
                        direct_changed_symbols.add(sym)
            if not direct_changed_symbols:
                return base.inventory
            affected_symbols: set[str] = set(direct_changed_symbols)
            for sym in direct_changed_symbols:
                affected_symbols.update(base.class_index.ancestor_symbols(sym))
                affected_symbols.update(self.class_index.ancestor_symbols(sym))
            context = CompactSemanticAuthorityBuildContext(
                self.class_index,
                self._supplements_by_symbol,
            )
            provider = SemanticAuthorityProvider()
            actually_changed: dict[
                str, tuple[SemanticAuthority | None, tuple[SemanticFact, ...]]
            ] = {}
            for sym in affected_symbols:
                indexed_class = self.class_index.classes_by_symbol.get(sym)
                if indexed_class is None:
                    new_auth: SemanticAuthority | None = None
                    new_facts: tuple[SemanticFact, ...] = ()
                else:
                    declaration = context.declaration_for(indexed_class)
                    provider_result = provider.provide(declaration)
                    if provider_result is None:
                        new_auth = None
                        new_facts = ()
                    else:
                        new_auth = SemanticAuthority(
                            authority_id=indexed_class.symbol,
                            kind=provider_result.kind,
                            name=indexed_class.simple_name,
                            location=SourceLocation(
                                indexed_class.file_path,
                                indexed_class.line,
                                indexed_class.qualname,
                            ),
                            fact_ids=tuple(
                                fact.fact_id for fact in provider_result.facts
                            ),
                        )
                        new_facts = tuple(
                            sorted(
                                provider_result.facts,
                                key=lambda fact: (fact.name, fact.fact_id),
                            )
                        )
                if (
                    new_auth != base.authority_by_id.get(sym)
                    or new_facts != base.facts_by_authority_id.get(sym, ())
                ):
                    actually_changed[sym] = (new_auth, new_facts)
            if not actually_changed:
                return base.inventory
            changed_aids = frozenset(actually_changed)
            new_auths_sorted = sorted(
                (auth for auth, _ in actually_changed.values() if auth is not None),
                key=lambda item: item.authority_id,
            )
            merged_auths = tuple(
                heapq.merge(
                    (
                        a
                        for a in base.inventory.authorities
                        if a.authority_id not in changed_aids
                    ),
                    new_auths_sorted,
                    key=lambda item: item.authority_id,
                )
            )
            new_facts_sorted = sorted(
                (fact for _, flist in actually_changed.values() for fact in flist),
                key=lambda item: item.fact_id,
            )
            merged_facts = tuple(
                heapq.merge(
                    (
                        f
                        for f in base.inventory.facts
                        if f.authority_id not in changed_aids
                    ),
                    new_facts_sorted,
                    key=lambda item: item.fact_id,
                )
            )
            touched_fact_keys: set[tuple[SemanticFactKind, str]] = set()
            new_aids_by_fact_key: dict[tuple[SemanticFactKind, str], set[str]] = {}
            for aid, (_new_auth, new_flist) in actually_changed.items():
                for f in base.facts_by_authority_id.get(aid, ()):
                    touched_fact_keys.add((f.kind, f.name))
                for f in new_flist:
                    key = (f.kind, f.name)
                    touched_fact_keys.add(key)
                    new_aids_by_fact_key.setdefault(key, set()).add(aid)
            cur_reused_mut = set(base.reused_fact_names)
            reused_affected_aids: set[str] = set()
            for key in touched_fact_keys:
                aids_for_key = (
                    base.fact_name_authority_ids.get(key, _EMPTY_STRING_FROZENSET)
                    - changed_aids
                ) | new_aids_by_fact_key.get(key, _EMPTY_STRING_FROZENSET)
                is_reused = len(aids_for_key) >= 2
                was_reused = key in cur_reused_mut
                if is_reused != was_reused:
                    if is_reused:
                        cur_reused_mut.add(key)
                    else:
                        cur_reused_mut.discard(key)
                    reused_affected_aids.update(aids_for_key)
            self.__dict__["_incremental_authority_delta"] = (
                actually_changed,
                frozenset(cur_reused_mut),
                frozenset(reused_affected_aids),
            )
            return SemanticAuthorityInventory(
                authorities=merged_auths,
                facts=merged_facts,
            )
        return SemanticAuthorityBuilder.from_compact_class_index(
            self.class_index,
            self._supplements_by_symbol,
        ).build()

    def resolved_class_symbols(
        self,
        *,
        module_name: str,
        reference_parts: tuple[tuple[str, ...], ...],
    ) -> tuple[str, ...]:
        return sorted_tuple(
            {
                symbol
                for parts in reference_parts
                if (
                    symbol := self.class_reference_resolver.symbol_for(
                        module_name=module_name,
                        reference_parts=parts,
                        allow_unique_unqualified=False,
                    )
                )
                is not None
            }
        )

    def resolved_key_value_pair(
        self,
        module_name: str,
        pair: PresentationKeyValuePair,
    ) -> PresentationKeyValuePair:
        value_class_symbols = self.resolved_class_symbols(
            module_name=module_name,
            reference_parts=pair.value_class_reference_parts,
        )
        value_tokens = sorted_tuple(
            set(pair.value_tokens)
            | _class_reference_normalized_tokens(
                self.class_index,
                value_class_symbols,
            )
        )
        if (
            pair.value_tokens == value_tokens
            and pair.value_class_symbols == value_class_symbols
            and not pair.value_class_reference_parts
        ):
            return pair
        return replace(
            pair,
            value_tokens=value_tokens,
            value_class_symbols=value_class_symbols,
            value_class_reference_parts=(),
        )

    @cached_property
    def receiver_constructor_authority(self) -> ReceiverConstructorAuthority:
        return ReceiverConstructorAuthority(self.class_index, self._supplements_by_symbol)

    def resolved_projection(
        self,
        module_projection: CompactSemanticModuleProjection,
        projection: PresentationProjection,
    ) -> PresentationProjection:
        class_symbols = sorted_tuple(
            set(
                self.resolved_class_symbols(
                    module_name=module_projection.module_name,
                    reference_parts=projection.class_reference_parts,
                )
            )
            | set(
                projection.resolved_read_constructor_symbols(
                    lambda parts: self.receiver_constructor_authority.constructor_symbol(
                        parts,
                        lambda reference: self.class_reference_resolver.symbol_for(
                            module_name=module_projection.module_name,
                            reference_parts=reference,
                            allow_unique_unqualified=False,
                        ),
                    ),
                    self.class_index,
                )
            )
        )
        key_value_pairs = tuple(
            self.resolved_key_value_pair(module_projection.module_name, pair)
            for pair in projection.key_value_pairs
        )
        if (
            projection.key_value_pairs == key_value_pairs
            and projection.class_symbols == class_symbols
            and not projection.class_reference_parts
        ):
            return projection
        return replace(
            projection,
            key_value_pairs=key_value_pairs,
            class_symbols=class_symbols,
            class_reference_parts=(),
        )

    @cached_property
    def _resolved_projections_by_path(
        self,
    ) -> dict[str, tuple[PresentationProjection, ...]]:
        delta = self._baseline_delta
        if delta is not None:
            base, changed_class_paths, changed_sem_paths = delta
            if not changed_class_paths and not changed_sem_paths:
                return dict(base.resolved_projections_by_path)
            cur_class_by_path = {p.file_path: p for p in self.class_projections}
            changed_export_modules: set[str] = set()
            direct_changed_syms: set[str] = set()
            for path in changed_class_paths:
                old_p = base.class_by_path.get(path)
                cur_p = cur_class_by_path.get(path)
                if old_p is None or cur_p is None:
                    if old_p is not None:
                        changed_export_modules.add(old_p.module_name)
                        direct_changed_syms.update(c.symbol for c in old_p.classes)
                    if cur_p is not None:
                        changed_export_modules.add(cur_p.module_name)
                        direct_changed_syms.update(c.symbol for c in cur_p.classes)
                    continue
                if (
                    old_p.import_aliases != cur_p.import_aliases
                    or old_p.star_import_origins != cur_p.star_import_origins
                    or old_p.classes != cur_p.classes
                ):
                    changed_export_modules.add(cur_p.module_name)
                    direct_changed_syms.update(c.symbol for c in old_p.classes)
                    direct_changed_syms.update(c.symbol for c in cur_p.classes)
            affected_syms: set[str] = set(direct_changed_syms)
            for sym in direct_changed_syms:
                affected_syms.update(base.class_index.descendant_symbols(sym))
                affected_syms.update(self.class_index.descendant_symbols(sym))
            affected_modules: set[str] = set(changed_export_modules)
            frontier = list(changed_export_modules)
            importers = base.importers_by_target_module
            while frontier:
                mod_name = frontier.pop()
                for importer in importers.get(mod_name, ()):
                    if importer not in affected_modules:
                        affected_modules.add(importer)
                        frontier.append(importer)
            resolved_by_path: dict[str, tuple[PresentationProjection, ...]] = {}
            changed_paths = changed_class_paths | changed_sem_paths
            for module_projection in self.semantic_projections:
                path = module_projection.file_path
                if (
                    path not in changed_paths
                    and path in base.resolved_projections_by_path
                    and (
                        path not in base.modules_with_refs
                        or (
                            path not in base.star_import_paths
                            and module_projection.module_name not in affected_modules
                            and base.resolved_syms_by_path.get(path, frozenset()).isdisjoint(
                                affected_syms
                            )
                        )
                    )
                ):
                    resolved_by_path[path] = base.resolved_projections_by_path[path]
                else:
                    resolved_by_path[path] = tuple(
                        self.resolved_projection(module_projection, projection)
                        for projection in module_projection.projections
                    )
            return resolved_by_path
        return {
            module_projection.file_path: tuple(
                self.resolved_projection(module_projection, projection)
                for projection in module_projection.projections
            )
            for module_projection in self.semantic_projections
        }

    @cached_property
    def resolved_projections(self) -> tuple[PresentationProjection, ...]:
        delta = self._baseline_delta
        if delta is not None:
            base, changed_class_paths, changed_sem_paths = delta
            if not changed_class_paths and not changed_sem_paths:
                return base.resolved_projections
            cur_by_path = self._resolved_projections_by_path
            base_by_path = base.resolved_projections_by_path
            if all(
                all(p.location.file_path == path for p in projs)
                for path, projs in cur_by_path.items()
                if projs is not base_by_path.get(path)
            ):
                ordered: list[PresentationProjection] = []
                for path in sorted(cur_by_path):
                    projs = cur_by_path[path]
                    if projs is base_by_path.get(path):
                        ordered.extend(projs)
                    else:
                        ordered.extend(
                            sorted(
                                projs,
                                key=lambda item: (
                                    item.location.file_path,
                                    item.location.line,
                                    item.label,
                                ),
                            )
                        )
                return tuple(ordered)
        return sorted_tuple(
            (
                projection
                for projections in self._resolved_projections_by_path.values()
                for projection in projections
            ),
            key=lambda item: (item.location.file_path, item.location.line, item.label),
        )

    def _incremental_resolve(
        self,
        base: _CompactSemanticDescentBaseline,
        changed_class_paths: frozenset[str],
        changed_sem_paths: frozenset[str],
    ) -> CompactSemanticDescentResolution:
        if not changed_class_paths and not changed_sem_paths:
            return base.resolution
        inventory = self.authority_catalog
        resolved_projs = self.resolved_projections
        resolver = SemanticMirrorResolver(
            inventory.authorities,
            inventory.facts,
            resolved_projs,
            self.class_index,
            self.supplements,
        )
        inc_delta = self.__dict__.get("_incremental_authority_delta")
        if inventory is base.inventory:
            resolver.__dict__["authority_catalog"] = base.authority_catalog
            resolver.__dict__["fact_authority_index"] = base.fact_authority_index
            resolver.__dict__["fact_token_index"] = base.fact_token_index
            resolver.__dict__["fact_specificity_index"] = base.fact_specificity_index
            cur_auth_by_id: Mapping[str, SemanticAuthority] = base.authority_by_id
            cur_facts_tuple_by_aid: Mapping[str, tuple[SemanticFact, ...]] = (
                base.facts_by_authority_id
            )
            changed_aids: set[str] = set()
        elif inc_delta is not None:
            actually_changed, cur_reused_fact_names, reused_affected_aids = inc_delta
            cur_auth_mut = dict(base.authority_by_id)
            cur_facts_mut = dict(base.facts_by_authority_id)
            for aid, (new_auth, new_flist) in actually_changed.items():
                if new_auth is None:
                    cur_auth_mut.pop(aid, None)
                else:
                    cur_auth_mut[aid] = new_auth
                if new_flist:
                    cur_facts_mut[aid] = new_flist
                else:
                    cur_facts_mut.pop(aid, None)
            resolver.authority_catalog.__dict__["by_id"] = cur_auth_mut
            resolver.fact_authority_index.__dict__["by_authority_id"] = cur_facts_mut
            cur_fact_by_id = dict(base.fact_authority_index.by_id)
            for aid, (_new_auth, new_flist) in actually_changed.items():
                for old_f in base.facts_by_authority_id.get(aid, ()):
                    cur_fact_by_id.pop(old_f.fact_id, None)
                for new_f in new_flist:
                    cur_fact_by_id[new_f.fact_id] = new_f
            resolver.fact_authority_index.__dict__["by_id"] = cur_fact_by_id
            resolver.fact_specificity_index.__dict__["reused_fact_names"] = (
                cur_reused_fact_names
            )
            cur_auth_by_id = cur_auth_mut
            cur_facts_tuple_by_aid = cur_facts_mut
            changed_aids = set(actually_changed) | set(reused_affected_aids)
        else:
            cur_auth_by_id = {a.authority_id: a for a in inventory.authorities}
            cur_facts_by_aid: dict[str, list[SemanticFact]] = {}
            for fact in inventory.facts:
                cur_facts_by_aid.setdefault(fact.authority_id, []).append(fact)
            cur_facts_tuple_by_aid = {
                aid: tuple(
                    sorted(flist, key=lambda fact: (fact.name, fact.fact_id))
                )
                for aid, flist in cur_facts_by_aid.items()
            }
            changed_aids = set(cur_auth_by_id.keys() ^ base.authority_by_id.keys())
            for aid in cur_auth_by_id.keys() & base.authority_by_id.keys():
                if (
                    cur_auth_by_id[aid] != base.authority_by_id[aid]
                    or cur_facts_tuple_by_aid.get(aid, ())
                    != base.facts_by_authority_id.get(aid, ())
                ):
                    changed_aids.add(aid)

        cur_class_by_path = {p.file_path: p for p in self.class_projections}
        cur_sem_by_path = {p.file_path: p for p in self.semantic_projections}
        direct_changed_symbols: set[str] = set()
        changed_constructed_types: set[str] = set()
        for path in changed_class_paths:
            old_p = base.class_by_path.get(path)
            cur_p = cur_class_by_path.get(path)
            old_by_sym = (
                {c.symbol: c for c in old_p.classes} if old_p is not None else {}
            )
            cur_by_sym = (
                {c.symbol: c for c in cur_p.classes} if cur_p is not None else {}
            )
            for sym in old_by_sym.keys() | cur_by_sym.keys():
                if old_by_sym.get(sym) != cur_by_sym.get(sym):
                    direct_changed_symbols.add(sym)
        for path in changed_sem_paths:
            old_s = base.sem_by_path.get(path)
            cur_s = cur_sem_by_path.get(path)
            old_sup = (
                {s.class_symbol: s for s in old_s.class_supplements}
                if old_s is not None
                else {}
            )
            cur_sup = (
                {s.class_symbol: s for s in cur_s.class_supplements}
                if cur_s is not None
                else {}
            )
            for sym in old_sup.keys() | cur_sup.keys():
                if old_sup.get(sym) != cur_sup.get(sym):
                    direct_changed_symbols.add(sym)
                    if (os_item := old_sup.get(sym)) is not None:
                        changed_constructed_types.update(os_item.constructed_type_names)
                    if (cs_item := cur_sup.get(sym)) is not None:
                        changed_constructed_types.update(cs_item.constructed_type_names)

        hierarchy_changed_symbols: set[str] = set(direct_changed_symbols)
        for sym in direct_changed_symbols:
            hierarchy_changed_symbols.update(base.class_index.ancestor_symbols(sym))
            hierarchy_changed_symbols.update(base.class_index.descendant_symbols(sym))
            hierarchy_changed_symbols.update(self.class_index.ancestor_symbols(sym))
            hierarchy_changed_symbols.update(self.class_index.descendant_symbols(sym))
        for sym in hierarchy_changed_symbols:
            if sym in cur_auth_by_id or sym in base.authority_by_id:
                changed_aids.add(sym)
        if changed_constructed_types:
            for aid, auth in cur_auth_by_id.items():
                if auth.name in changed_constructed_types:
                    changed_aids.add(aid)

        if inventory is not base.inventory and inc_delta is None:
            reused_diff = (
                resolver.fact_specificity_index.reused_fact_names
                ^ base.reused_fact_names
            )
            if reused_diff:
                for fact in inventory.facts:
                    if (fact.kind, fact.name) in reused_diff:
                        changed_aids.add(fact.authority_id)

        changed_dataclass_names = frozenset(
            a.name
            for aid in changed_aids
            if (
                (a := cur_auth_by_id.get(aid) or base.authority_by_id.get(aid))
                is not None
                and a.kind is SemanticAuthorityKind.DATACLASS_SCHEMA
            )
        )
        cur_resolved_by_path = self._resolved_projections_by_path
        base_resolved_by_path = base.resolved_projections_by_path
        dirty_proj_ids: set[str] = set()
        dirty_projs: list[PresentationProjection] = []
        removed_proj_ids: set[str] = set()
        lineage = resolver.projection_class_symbol_lineage
        for path, cur_p in cur_resolved_by_path.items():
            base_p = base_resolved_by_path.get(path)
            if cur_p is base_p:
                continue
            cur_ids_in_path: set[str] = set()
            for proj in cur_p:
                pid = proj.projection_id
                cur_ids_in_path.add(pid)
                if (
                    base.proj_by_id.get(pid) != proj
                    or (
                        hierarchy_changed_symbols
                        and (cls_sym := lineage.class_symbol_for_projection(proj))
                        is not None
                        and cls_sym in hierarchy_changed_symbols
                    )
                    or (
                        changed_dataclass_names
                        and any(
                            c.type_name in changed_dataclass_names
                            for c in proj.owner_constructions
                        )
                    )
                ):
                    dirty_proj_ids.add(pid)
                    dirty_projs.append(proj)
            if base_p is not None:
                for p in base_p:
                    if p.projection_id not in cur_ids_in_path:
                        removed_proj_ids.add(p.projection_id)
        for path, base_p in base_resolved_by_path.items():
            if path not in cur_resolved_by_path:
                for p in base_p:
                    removed_proj_ids.add(p.projection_id)
        if hierarchy_changed_symbols:
            for sym in hierarchy_changed_symbols:
                for proj in base.projs_by_lineage_class_symbol.get(sym, ()):
                    pid = proj.projection_id
                    if (
                        pid not in dirty_proj_ids
                        and pid not in removed_proj_ids
                        and cur_resolved_by_path.get(proj.location.file_path)
                        is base_resolved_by_path.get(proj.location.file_path)
                    ):
                        dirty_proj_ids.add(pid)
                        dirty_projs.append(proj)
        if changed_dataclass_names:
            for cname in changed_dataclass_names:
                for proj in base.projs_by_owner_construction_name.get(cname, ()):
                    pid = proj.projection_id
                    if (
                        pid not in dirty_proj_ids
                        and pid not in removed_proj_ids
                        and cur_resolved_by_path.get(proj.location.file_path)
                        is base_resolved_by_path.get(proj.location.file_path)
                    ):
                        dirty_proj_ids.add(pid)
                        dirty_projs.append(proj)

        classifications: list[SemanticAuthorityProjectionResolution] = [
            SemanticAuthorityProjectionResolution(
                relations=tuple(
                    rel
                    for rel in base.all_relations
                    if rel.projection_id not in dirty_proj_ids
                    and rel.projection_id not in removed_proj_ids
                    and rel.authority_id not in changed_aids
                    and rel.authority_id in cur_auth_by_id
                )
            )
        ]
        if dirty_projs and inventory is not base.inventory and inc_delta is not None:
            actually_changed_tok = inc_delta[0]
            touched_tokens: set[str] = set()
            new_by_token: dict[str, list[SemanticFact]] = {}
            for aid, (_new_auth, new_flist) in actually_changed_tok.items():
                for f in base.facts_by_authority_id.get(aid, ()):
                    touched_tokens.update(f.normalized_aliases)
                for f in new_flist:
                    for alias in f.normalized_aliases:
                        touched_tokens.add(alias)
                        new_by_token.setdefault(alias, []).append(f)
            if touched_tokens:
                patched_by_token = dict(base.fact_token_index.by_token)
                changed_tok_aids = frozenset(actually_changed_tok)
                for tok in touched_tokens:
                    kept = [
                        f
                        for f in patched_by_token.get(tok, ())
                        if f.authority_id not in changed_tok_aids
                    ]
                    if (added_f := new_by_token.get(tok)) is not None:
                        kept.extend(added_f)
                    if kept:
                        kept.sort(key=lambda item: (item.authority_id, item.fact_id))
                        patched_by_token[tok] = tuple(kept)
                    else:
                        patched_by_token.pop(tok, None)
                resolver.fact_token_index.__dict__["by_token"] = patched_by_token
            else:
                resolver.fact_token_index.__dict__["by_token"] = (
                    base.fact_token_index.by_token
                )
        for projection in dirty_projs:
            classifications.extend(
                resolver.resolutions_for_projection(projection)
            )

        live_changed_aids = frozenset(aid for aid in changed_aids if aid in cur_auth_by_id)
        if live_changed_aids:
            changed_by_token: dict[str, list[SemanticFact]] = {}
            for aid in live_changed_aids:
                for fact in cur_facts_tuple_by_aid.get(aid, ()):
                    for token_val in fact.normalized_aliases:
                        changed_by_token.setdefault(token_val, []).append(fact)
            changed_token_map = {
                tok: tuple(flist) for tok, flist in changed_by_token.items()
            }
            candidate_clean_by_id: dict[str, PresentationProjection] = {}
            for tok in changed_token_map:
                for proj in base.projs_by_token.get(tok, ()):
                    pid = proj.projection_id
                    if pid not in dirty_proj_ids and pid not in removed_proj_ids:
                        candidate_clean_by_id[pid] = proj
            for aid in live_changed_aids:
                for sym in (aid, *self.class_index.descendant_symbols(aid)):
                    for proj in base.projs_by_class_symbol.get(sym, ()):
                        pid = proj.projection_id
                        if pid not in dirty_proj_ids and pid not in removed_proj_ids:
                            candidate_clean_by_id[pid] = proj
            changed_token_cache: dict[PresentationToken, tuple[SemanticFact, ...]] = {}
            for projection in candidate_clean_by_id.values():
                classifications.extend(
                    resolver.resolutions_for_changed_authorities(
                        projection,
                        changed_token_map,
                        changed_token_cache,
                        live_changed_aids,
                    )
                )

        relation_resolution = SemanticAuthorityProjectionResolution.combine(
            classifications
        )
        graph_space = SemanticDescentGraphSpace(
            resolver.authorities,
            resolver.facts,
            resolver.projections,
        )
        graph_space.__dict__["authority_catalog"] = resolver.authority_catalog
        graph_space.__dict__["fact_authority_index"] = resolver.fact_authority_index
        cur_proj_by_id = dict(base.proj_by_id)
        for pid in removed_proj_ids:
            cur_proj_by_id.pop(pid, None)
        for path, cur_p in cur_resolved_by_path.items():
            if cur_p is not base_resolved_by_path.get(path):
                for proj in cur_p:
                    cur_proj_by_id[proj.projection_id] = proj
        proj_catalog = PresentationProjectionCatalog(resolver.projections)
        proj_catalog.__dict__["by_id"] = cur_proj_by_id
        graph_space.__dict__["projection_catalog"] = proj_catalog
        return CompactSemanticDescentResolution(
            graph_space=graph_space,
            relation_resolution=relation_resolution,
        )

    def resolve(self) -> CompactSemanticDescentResolution:
        """Resolve mirror relations without retaining matching-only caches."""

        with suspend_cyclic_gc():
            return self._resolve_without_gc()

    def _resolve_without_gc(self) -> CompactSemanticDescentResolution:
        delta = self._baseline_delta
        if delta is not None:
            return self._incremental_resolve(*delta)
        resolver = SemanticMirrorResolver(
            self.authority_catalog.authorities,
            self.authority_catalog.facts,
            self.resolved_projections,
            self.class_index,
            self.supplements,
        )
        relation_resolution = resolver.resolve()
        resolution = CompactSemanticDescentResolution(
            graph_space=SemanticDescentGraphSpace(
                resolver.authorities,
                resolver.facts,
                resolver.projections,
            ),
            relation_resolution=relation_resolution,
        )
        if ScanCache.active() is not None and len(self.class_projections) >= 20:
            slot = _base_semantic_descent_slot()
            if slot[0] is None:
                _ = resolver.authority_catalog.by_id
                _ = resolver.fact_authority_index.by_authority_id
                _ = resolver.fact_authority_index.by_id
                _ = resolver.fact_token_index.by_token
                _ = resolver.fact_specificity_index.reused_fact_names
                fact_name_authority_ids = (
                    resolver.fact_specificity_index.authority_ids_by_fact_name
                )
                resolved_by_path = {
                    path: tuple(
                        sorted(
                            projs_in_path,
                            key=lambda item: (
                                item.location.file_path,
                                item.location.line,
                                item.label,
                            ),
                        )
                    )
                    for path, projs_in_path in self._resolved_projections_by_path.items()
                }
                resolved_syms_by_path: dict[str, frozenset[str]] = {}
                for path, projs_in_path in resolved_by_path.items():
                    syms: set[str] = set()
                    for proj in projs_in_path:
                        syms.update(proj.class_symbols)
                        for pair in proj.key_value_pairs:
                            syms.update(pair.value_class_symbols)
                    if syms:
                        resolved_syms_by_path[path] = frozenset(syms)
                importers_mut: dict[str, set[str]] = {}
                star_paths: set[str] = set()
                for proj in self.class_projections:
                    if proj.star_import_origins:
                        star_paths.add(proj.file_path)
                    importer_mod = proj.module_name
                    for _local_name, target in proj.import_aliases:
                        importers_mut.setdefault(target, set()).add(importer_mod)
                        parent_mod = target.rpartition(".")[0]
                        if parent_mod:
                            importers_mut.setdefault(parent_mod, set()).add(importer_mod)
                base_lineage = resolver.projection_class_symbol_lineage
                proj_by_id: dict[str, PresentationProjection] = {}
                projs_by_token_mut: dict[str, list[PresentationProjection]] = {}
                projs_by_class_symbol_mut: dict[str, list[PresentationProjection]] = {}
                projs_by_owner_construction_mut: dict[
                    str, list[PresentationProjection]
                ] = {}
                projs_by_lineage_mut: dict[str, list[PresentationProjection]] = {}
                for proj in resolver.projections:
                    proj_by_id[proj.projection_id] = proj
                    seen_toks: set[str] = set()
                    for tok in proj.tokens:
                        tv = tok.value
                        if tv not in seen_toks:
                            seen_toks.add(tv)
                            projs_by_token_mut.setdefault(tv, []).append(proj)
                    for sym in proj.class_symbols:
                        projs_by_class_symbol_mut.setdefault(sym, []).append(proj)
                    seen_cnames: set[str] = set()
                    for cons in proj.owner_constructions:
                        cn = cons.type_name
                        if cn not in seen_cnames:
                            seen_cnames.add(cn)
                            projs_by_owner_construction_mut.setdefault(cn, []).append(
                                proj
                            )
                    cls_sym = base_lineage.class_symbol_for_projection(proj)
                    if cls_sym is not None:
                        projs_by_lineage_mut.setdefault(cls_sym, []).append(proj)
                slot[0] = _CompactSemanticDescentBaseline(
                    class_by_path={p.file_path: p for p in self.class_projections},
                    sem_by_path={p.file_path: p for p in self.semantic_projections},
                    class_index=self.class_index,
                    supplements_by_symbol=dict(self._supplements_by_symbol),
                    inventory=self.authority_catalog,
                    authority_by_id=resolver.authority_catalog.by_id,
                    facts_by_authority_id=resolver.fact_authority_index.by_authority_id,
                    authority_catalog=resolver.authority_catalog,
                    fact_authority_index=resolver.fact_authority_index,
                    fact_token_index=resolver.fact_token_index,
                    fact_specificity_index=resolver.fact_specificity_index,
                    fact_name_authority_ids=fact_name_authority_ids,
                    resolved_projections_by_path=resolved_by_path,
                    resolved_projections=resolver.projections,
                    modules_with_refs=frozenset(
                        mp.file_path
                        for mp in self.semantic_projections
                        if _module_has_unresolved_projection_refs(mp)
                    ),
                    resolved_syms_by_path=resolved_syms_by_path,
                    importers_by_target_module={
                        mod: frozenset(imps) for mod, imps in importers_mut.items()
                    },
                    star_import_paths=frozenset(star_paths),
                    reused_fact_names=resolver.fact_specificity_index.reused_fact_names,
                    all_relations=relation_resolution.relations,
                    resolution=resolution,
                    proj_by_id=proj_by_id,
                    projs_by_token={
                        tok: tuple(plist) for tok, plist in projs_by_token_mut.items()
                    },
                    projs_by_class_symbol={
                        sym: tuple(plist)
                        for sym, plist in projs_by_class_symbol_mut.items()
                    },
                    projs_by_owner_construction_name={
                        cn: tuple(plist)
                        for cn, plist in projs_by_owner_construction_mut.items()
                    },
                    projs_by_lineage_class_symbol={
                        sym: tuple(plist) for sym, plist in projs_by_lineage_mut.items()
                    },
                )
        return resolution

    def graph(self) -> SemanticDescentGraph:
        return self.resolve().graph()


def build_compact_semantic_descent_graph(
    semantic_projections: Sequence[CompactSemanticModuleProjection],
    class_projections: Sequence[CompactModuleClassProjection],
    *,
    class_index: CompactClassFamilyIndex | None = None,
) -> SemanticDescentGraph:
    """Build the exact semantic graph from AST-free repository projections."""

    return CompactSemanticDescentRepository.from_projections(
        semantic_projections,
        class_projections,
        class_index=class_index,
    ).graph()


class MappingReadProjectionCollector(ast.NodeVisitor):
    """Read sets for one lexical function, with site-local constructor descent.

    Only stable name/attribute subjects are grouped. A constructor is evidence
    only when every read feeds its declared keyword or positional field; another call in
    the function cannot excuse a raw consumer. These are source shape leads,
    not value-flow or domain-equivalence proofs.
    """

    def __init__(self) -> None:
        self.reads: dict[str, list[tuple[ast.AST, str, set[MappingReadArgument]]]] = {}
        self.parents: list[ast.AST] = []

    def visit(self, node: ast.AST) -> None:
        self.parents.append(node)
        try:
            super().visit(node)
        finally:
            self.parents.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            self._record(node, node.value, node.slice)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and 1 <= len(node.args) <= 2
            and not node.keywords
        ):
            self._record(node, node.func.value, node.args[0])
        self.generic_visit(node)

    @classmethod
    def _constructions_for_ancestors(
        cls,
        parents: Sequence[ast.AST],
        key: str,
    ) -> set[MappingReadArgument]:
        constructions: set[MappingReadArgument] = set()
        for index in range(len(parents) - 1):
            ancestor = parents[index]
            if not isinstance(ancestor, ast.Call):
                continue
            parts = ExpressionReference.decoded(ancestor.func).attribute_chain
            if not parts:
                continue
            child = parents[index + 1]
            if isinstance(child, ast.keyword):
                for keyword in CallKeywords.of((child,)).named:
                    constructions.add(
                        KeywordMappingReadArgument(parts, key, keyword.name)
                    )
            for position, argument in enumerate(ancestor.args):
                if argument is child:
                    constructions.add(
                        PositionalMappingReadArgument(parts, key, position)
                    )
        return constructions

    @classmethod
    def by_function(
        cls,
        parsed_module: ParsedModule,
    ) -> dict[
        ast.FunctionDef | ast.AsyncFunctionDef,
        dict[str, list[tuple[ast.AST, str, set[MappingReadArgument]]]],
    ]:
        """Collect all lexical-function mapping reads in one direct AST walk without building syntax_index."""

        subscripts_by_function: dict[
            ast.FunctionDef | ast.AsyncFunctionDef,
            dict[str, list[tuple[ast.AST, str, set[MappingReadArgument]]]],
        ] = {}
        calls_by_function: dict[
            ast.FunctionDef | ast.AsyncFunctionDef,
            dict[str, list[tuple[ast.AST, str, set[MappingReadArgument]]]],
        ] = {}
        leaf_types = _PROJECTION_VISITOR_LEAF_TYPES
        function_types = _MAPPING_READ_FUNCTION_TYPES
        class_types = _MAPPING_READ_CLASS_TYPES
        lambda_types = _MAPPING_READ_LAMBDA_TYPES
        subscript_types = _MAPPING_READ_SUBSCRIPT_TYPES
        call_types = _MAPPING_READ_CALL_TYPES
        load_types = _MAPPING_READ_LOAD_TYPES
        attr_types = _MAPPING_READ_ATTR_TYPES

        def record_read(
            target_map: dict[
                ast.FunctionDef | ast.AsyncFunctionDef,
                dict[str, list[tuple[ast.AST, str, set[MappingReadArgument]]]],
            ],
            enclosing_function: ast.FunctionDef | ast.AsyncFunctionDef,
            chain: list[ast.AST],
            node: ast.AST,
            subject: ast.AST,
            key_node: ast.AST,
        ) -> None:
            if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
                return
            if not ExpressionReference.decoded(subject).attribute_chain:
                return
            key = key_node.value
            constructions = cls._constructions_for_ancestors(chain, key)
            target_map.setdefault(enclosing_function, {}).setdefault(
                ast.unparse(subject), []
            ).append((node, key, constructions))

        def walk_function(function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            chain: list[ast.AST] = []
            for stmt in function.body:
                walk_in_function(stmt, function, chain)

        def walk_in_function(
            node: ast.AST,
            enclosing_function: ast.FunctionDef | ast.AsyncFunctionDef,
            chain: list[ast.AST],
        ) -> None:
            node_type = type(node)
            if node_type in leaf_types or node_type in lambda_types:
                return
            if node_type in function_types:
                walk_function(node)  # type: ignore[arg-type]
                return
            if node_type in class_types:
                walk_outer_statements(node.body)  # type: ignore[attr-defined]
                return
            chain.append(node)
            if node_type in subscript_types:
                if type(node.ctx) in load_types:  # type: ignore[attr-defined]
                    record_read(
                        subscripts_by_function,
                        enclosing_function,
                        chain,
                        node,
                        node.value,  # type: ignore[attr-defined]
                        node.slice,  # type: ignore[attr-defined]
                    )
            elif node_type in call_types:
                func = node.func  # type: ignore[attr-defined]
                if type(func) in attr_types and func.attr == "get":
                    if 1 <= len(node.args) <= 2 and not node.keywords:  # type: ignore[attr-defined]
                        record_read(
                            calls_by_function,
                            enclosing_function,
                            chain,
                            node,
                            func.value,
                            node.args[0],  # type: ignore[attr-defined]
                        )
            for child in ast.iter_child_nodes(node):
                if type(child) not in leaf_types:
                    walk_in_function(child, enclosing_function, chain)
            chain.pop()

        def walk_outer_statements(statements: list[ast.stmt]) -> None:
            stack: list[ast.AST] = list(reversed(statements))
            while stack:
                node = stack.pop()
                node_type = type(node)
                if node_type in leaf_types or node_type in lambda_types:
                    continue
                if node_type in function_types:
                    walk_function(node)  # type: ignore[arg-type]
                    continue
                if node_type in class_types:
                    stack.extend(reversed(node.body))  # type: ignore[attr-defined]
                    continue
                children = [
                    child for child in ast.iter_child_nodes(node) if type(child) not in leaf_types
                ]
                if children:
                    stack.extend(reversed(children))

        walk_outer_statements(parsed_module.module.body)

        reads_by_function = subscripts_by_function
        for enclosing_function, call_reads_by_subject in calls_by_function.items():
            target_reads = reads_by_function.setdefault(enclosing_function, {})
            for subject_key, entries in call_reads_by_subject.items():
                target_reads.setdefault(subject_key, []).extend(entries)

        for enclosing_function, reads_by_subject in reads_by_function.items():
            cls._augment_with_local_flow_and_kwargs(enclosing_function, reads_by_subject)

        return reads_by_function

    @classmethod
    def _augment_with_local_flow_and_kwargs(
        cls,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        reads_by_subject: dict[
            str, list[tuple[ast.AST, str, set[MappingReadArgument]]]
        ],
    ) -> None:
        """Propagate constructor argument targets through single-assignment locals and `cls(**subject)`."""

        nested_scopes = NestedScope.members
        store_counts: dict[str, int] = {}
        rhs_by_var: dict[str, ast.expr] = {}
        starstar_calls: dict[str, set[tuple[str, ...]]] = {}

        def _count_and_collect(node: ast.AST) -> None:
            if isinstance(node, nested_scopes):
                return
            match node:
                case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                    store_counts[name] = store_counts.get(name, 0) + 1
                case ast.Assign(targets=[ast.Name(id=name)], value=rhs):
                    rhs_by_var[name] = rhs
                case ast.AnnAssign(target=ast.Name(id=name), value=rhs) if rhs is not None:
                    rhs_by_var[name] = rhs
                case ast.Assign(
                    targets=[ast.Tuple(elts=lhs) | ast.List(elts=lhs)],
                    value=ast.Tuple(elts=rhs) | ast.List(elts=rhs),
                ) if len(lhs) == len(rhs) and all(isinstance(elt, ast.Name) for elt in lhs):
                    for target_elt, rhs_elt in zip(lhs, rhs):
                        assert isinstance(target_elt, ast.Name)
                        rhs_by_var[target_elt.id] = rhs_elt
                case ast.Call(func=callee, keywords=keywords):
                    parts = ExpressionReference.decoded(callee).attribute_chain
                    if parts:
                        for splat in CallKeywords.of(keywords).splats:
                            starstar_calls.setdefault(ast.unparse(splat.value), set()).add(parts)
            for child in ast.iter_child_nodes(node):
                _count_and_collect(child)

        for stmt in function.body:
            _count_and_collect(stmt)

        single_defs: dict[str, ast.expr] = {
            name: rhs
            for name, rhs in rhs_by_var.items()
            if store_counts.get(name, 0) == 1
        }
        var_call_templates: dict[str, set[MappingReadArgument]] = {}
        var_depends_on: dict[str, set[str]] = {}
        read_node_to_vars: dict[int, set[str]] = {}
        var_read_sources: dict[str, set[tuple[str, str]]] = {}

        if single_defs:
            read_id_to_source = {
                id(read_node): (subject, key)
                for subject, read_list in reads_by_subject.items()
                for read_node, key, _ in read_list
            }

            def _scan_rhs(var_name: str, expr: ast.AST) -> None:
                if isinstance(expr, nested_scopes):
                    return
                source = read_id_to_source.get(id(expr))
                if source is not None:
                    read_node_to_vars.setdefault(id(expr), set()).add(var_name)
                    var_read_sources.setdefault(var_name, set()).add(source)
                if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load) and expr.id in single_defs:
                    var_depends_on.setdefault(var_name, set()).add(expr.id)
                for child in ast.iter_child_nodes(expr):
                    _scan_rhs(var_name, child)

            for var_name, rhs in single_defs.items():
                _scan_rhs(var_name, rhs)

            changed = True
            while changed:
                changed = False
                for consumer_var, dep_vars in var_depends_on.items():
                    consumer_sources = var_read_sources.setdefault(consumer_var, set())
                    before = len(consumer_sources)
                    for dep_var in dep_vars:
                        consumer_sources.update(var_read_sources.get(dep_var, ()))
                    if len(consumer_sources) > before:
                        changed = True

            scalar_vars = frozenset(
                var_name
                for var_name, sources in var_read_sources.items()
                if len(sources) == 1
            )

            parents: list[ast.AST] = []

            def _scan_loads(node: ast.AST) -> None:
                if isinstance(node, nested_scopes):
                    return
                parents.append(node)
                try:
                    if (
                        isinstance(node, ast.Name)
                        and isinstance(node.ctx, ast.Load)
                        and node.id in scalar_vars
                    ):
                        args = cls._constructions_for_ancestors(parents, "")
                        if args:
                            var_call_templates.setdefault(node.id, set()).update(args)
                    for child in ast.iter_child_nodes(node):
                        _scan_loads(child)
                finally:
                    parents.pop()

            for stmt in function.body:
                _scan_loads(stmt)

            changed = True
            while changed:
                changed = False
                for consumer_var, dep_vars in var_depends_on.items():
                    if consumer_var not in scalar_vars:
                        continue
                    consumer_templates = var_call_templates.get(consumer_var)
                    if not consumer_templates:
                        continue
                    for dep_var in dep_vars:
                        if dep_var not in scalar_vars:
                            continue
                        dep_bucket = var_call_templates.setdefault(dep_var, set())
                        before = len(dep_bucket)
                        dep_bucket.update(consumer_templates)
                        if len(dep_bucket) > before:
                            changed = True

        for subject, read_list in reads_by_subject.items():
            kw_parts = starstar_calls.get(subject, ())
            for read_node, key, constructions in read_list:
                for parts in kw_parts:
                    constructions.add(KeywordMappingReadArgument(parts, key, key))
                for var_name in read_node_to_vars.get(id(read_node), ()):
                    for template in var_call_templates.get(var_name, ()):
                        constructions.add(replace(template, key=key))

    def _record(self, node: ast.AST, subject: ast.AST, key_node: ast.AST) -> None:
        if (
            not isinstance(key_node, ast.Constant)
            or not isinstance(key_node.value, str)
            or not ExpressionReference.decoded(subject).attribute_chain
        ):
            return
        key = key_node.value
        constructions = self._constructions_for_ancestors(self.parents, key)
        self.reads.setdefault(ast.unparse(subject), []).append(
            (node, key, constructions)
        )


@dataclass
class ProjectionOwnerConstructionFrame:
    """Single-pass function construction state for direct owner projections."""

    constructions: set[PresentationAuthorityConstruction]
    projection_indices: list[int]


@dataclass(frozen=True)
class ProjectionTypeScope:
    """Typed value and return axes visible to one function projection scope."""

    type_names_by_value: Mapping[str, tuple[str, ...]]
    return_type_names: tuple[str, ...]

    @classmethod
    def from_function(
        cls,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        parent: ProjectionTypeScope | None,
    ) -> ProjectionTypeScope:
        type_names_by_value = dict(
            parent.type_names_by_value if parent is not None else {}
        )
        arguments = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *variadic_parameters(node.args),
        )
        for argument in arguments:
            argument_annotations = declared_annotations(argument)
            if not argument_annotations:
                type_names_by_value.pop(argument.arg, None)
            else:
                type_names_by_value[argument.arg] = cls.annotation_type_names(
                    argument_annotations[0]
                )
        return cls(
            type_names_by_value=type_names_by_value,
            return_type_names=(
                next(
                    (
                        cls.annotation_type_names(declared_annotation)
                        for declared_annotation in declared_annotations(node)
                    ),
                    (),
                )
            ),
        )

    @staticmethod
    def annotation_type_names(annotation: ast.AST) -> tuple[str, ...]:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return ()
        return sorted_tuple(
            {
                name
                for child in ast.walk(annotation)
                for name in (
                    (child.id,)
                    if isinstance(child, ast.Name)
                    else ((child.attr,) if isinstance(child, ast.Attribute) else ())
                )
            }
        )

    def projection_type_names(
        self,
        node: ast.AST,
        *,
        include_return: bool = False,
    ) -> tuple[str, ...]:
        referenced_names = frozenset(
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        )
        return sorted_tuple(
            {
                type_name
                for name in referenced_names
                for type_name in self.type_names_by_value.get(name, ())
            }
            | (set(self.return_type_names) if include_return else set())
        )


@dataclass
class CompactSemanticClassSupplementFrame:
    """Accumulate class construction facts during the projection traversal."""

    node: ast.ClassDef
    qualname: str
    direct_method_ids: frozenset[int]
    supplement_index: int
    constructed_type_names: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _ProjectionStatementValueQuestion(StatementValueQuestion[None]):
    """Shared fallback descending statements whose value is absent."""

    visitor: _ProjectionVisitor
    statement: ast.stmt

    def bare(self, value: NoStatementValue) -> None:
        self.visitor.generic_visit(self.statement)


_MAPPING_READ_FUNCTION_TYPES: frozenset[type[ast.AST]] = frozenset(
    {ast.FunctionDef, ast.AsyncFunctionDef}
)
_MAPPING_READ_CLASS_TYPES: frozenset[type[ast.AST]] = frozenset({ast.ClassDef})
_MAPPING_READ_LAMBDA_TYPES: frozenset[type[ast.AST]] = frozenset({ast.Lambda})
_MAPPING_READ_SUBSCRIPT_TYPES: frozenset[type[ast.AST]] = frozenset({ast.Subscript})
_MAPPING_READ_CALL_TYPES: frozenset[type[ast.AST]] = frozenset({ast.Call})
_MAPPING_READ_LOAD_TYPES: frozenset[type[ast.AST]] = frozenset({ast.Load})
_MAPPING_READ_ATTR_TYPES: frozenset[type[ast.AST]] = frozenset({ast.Attribute})
_PROJECTION_VISITOR_LEAF_TYPES: frozenset[type[ast.AST]] = frozenset(
    (
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.arg,
        ast.alias,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.Nonlocal,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.BitOr,
        ast.BitAnd,
        ast.BitXor,
        ast.LShift,
        ast.RShift,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.Is,
        ast.IsNot,
        ast.In,
        ast.NotIn,
        ast.And,
        ast.Or,
        ast.Not,
        ast.USub,
        ast.UAdd,
        ast.Invert,
    )
)


@dataclass(frozen=True)
class _AnnotatedPresentation(_ProjectionStatementValueQuestion):
    """A valued annotation may present a projection; anything else is descended."""

    statement: ast.AnnAssign

    def supplied(self, value: SuppliedValue) -> None:
        if not self.visitor._collect_assignment_projection(
            self.statement,
            value.value,
            annotation=self.statement.annotation,
        ):
            self.visitor.generic_visit(self.statement)


@dataclass(frozen=True)
class _ReturnedPresentation(_ProjectionStatementValueQuestion):
    """A valued return may present a projection; anything else is descended."""

    statement: ast.Return

    def supplied(self, value: SuppliedValue) -> None:
        if not self.visitor._collect_return_projection(self.statement, value.value):
            self.visitor.generic_visit(self.statement)


class _ProjectionVisitor(ClassFunctionStackNodeVisitor):
    def __init__(
        self,
        parsed_module: ParsedModule,
        class_index: ClassFamilyIndex | None,
        *,
        include_presentations: bool = True,
    ) -> None:
        super().__init__()
        self.parsed_module = parsed_module
        self.include_presentations = include_presentations
        self.class_reference_resolver = (
            None
            if class_index is None or not include_presentations
            else ModuleClassReferenceResolver(parsed_module, class_index)
        )
        self.deferred_class_reference_collector = (
            DeferredModuleClassReferenceCollector(parsed_module)
            if class_index is None and include_presentations
            else None
        )
        self.projections: list[PresentationProjection] = []
        self.owner_construction_stack: list[ProjectionOwnerConstructionFrame] = []
        self.type_scopes: list[ProjectionTypeScope] = []
        self.class_supplement_stack: list[CompactSemanticClassSupplementFrame] = []
        self.active_class_method_frames: list[CompactSemanticClassSupplementFrame] = []
        self._class_supplements: list[SemanticClassSupplement | None] = []
        self.mapping_reads_by_function = (
            MappingReadProjectionCollector.by_function(parsed_module)
            if include_presentations
            else {}
        )

    def visit(self, node: ast.AST) -> None:
        node_type = type(node)
        if node_type in _PROJECTION_VISITOR_LEAF_TYPES:
            return
        handler = _PROJECTION_VISITOR_DISPATCH.get(node_type)
        if handler is not None:
            handler(self, node)
            return
        self.generic_visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        leaf_types = _PROJECTION_VISITOR_LEAF_TYPES
        dispatch = _PROJECTION_VISITOR_DISPATCH
        stack: list[ast.AST] = [
            child for child in ast.iter_child_nodes(node) if type(child) not in leaf_types
        ]
        stack.reverse()
        while stack:
            current = stack.pop()
            handler = dispatch.get(type(current))
            if handler is not None:
                handler(self, current)
                continue
            children = [
                child for child in ast.iter_child_nodes(current) if type(child) not in leaf_types
            ]
            if children:
                children.reverse()
                stack.extend(children)

    @property
    def class_supplements(self) -> tuple[SemanticClassSupplement, ...]:
        return tuple(
            supplement
            for supplement in self._class_supplements
            if supplement is not None
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        frame: CompactSemanticClassSupplementFrame | None = None
        if not self.function_stack:
            frame = CompactSemanticClassSupplementFrame(
                node=node,
                qualname=".".join((*self.class_stack, node.name)),
                direct_method_ids=frozenset(
                    id(statement)
                    for statement in FunctionDefinition.within(node.body)
                ),
                supplement_index=len(self._class_supplements),
            )
            self._class_supplements.append(None)
            self.class_supplement_stack.append(frame)
        try:
            super().visit_ClassDef(node)
        finally:
            if frame is not None:
                self.class_supplement_stack.pop()
                self._class_supplements[frame.supplement_index] = (
                    SemanticClassSupplement.from_class_declaration(
                        f"{self.parsed_module.module_name}.{frame.qualname}",
                        node,
                        constructed_type_names=frame.constructed_type_names,
                    )
                )

    def visit_FunctionDef(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        direct_class_frames = tuple(
            frame
            for frame in self.class_supplement_stack
            if id(node) in frame.direct_method_ids
        )
        self.active_class_method_frames.extend(direct_class_frames)
        frame = (
            ProjectionOwnerConstructionFrame(
                constructions=set(),
                projection_indices=[],
            )
            if self.include_presentations
            else None
        )
        if frame is not None:
            self.owner_construction_stack.append(frame)
        self.type_scopes.append(
            ProjectionTypeScope.from_function(
                node,
                self.type_scopes[-1] if self.type_scopes else None,
            )
        )
        try:
            super().visit_FunctionDef(node)
            if self.include_presentations and (
                reads_by_subject := self.mapping_reads_by_function.get(node)
            ):
                body_bound_names: frozenset[str] | None = None
                bound_names: frozenset[str] | None = None
                for subject, reads in reads_by_subject.items():
                    keys = sorted_tuple({key for _, key, _ in reads})
                    if len(keys) < 2:
                        continue
                    if bound_names is None:
                        body_bound_names = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                            node.body
                        )
                        bound_names = (
                            body_bound_names
                            | LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node)
                        )
                    assert body_bound_names is not None
                    targets_by_key: dict[str, set[MappingReadArgument]] = {}
                    for _, read_key, targets in reads:
                        targets_by_key.setdefault(read_key, set()).update(targets)
                    common_references = set.intersection(
                        *(
                            {argument.reference_parts for argument in key_targets}
                            for key_targets in targets_by_key.values()
                        )
                    )
                    positional_parameters = (*node.args.posonlyargs, *node.args.args)
                    classmethod_receiver = (
                        positional_parameters[0].arg
                        if self.class_stack
                        and positional_parameters
                        and any(
                            isinstance(d, ast.Name) and d.id == "classmethod"
                            for d in node.decorator_list
                        )
                        else None
                    )
                    constructors = tuple(
                        MappingReadConstructor(
                            (
                                (*self.class_stack, *parts[1:])
                                if parts[:1] == (classmethod_receiver,)
                                else parts
                            ),
                            tuple(
                                sorted(
                                    {
                                        argument
                                        for _, _, targets in reads
                                        for argument in targets
                                        if argument.reference_parts == parts
                                    },
                                    key=repr,
                                )
                            ),
                        )
                        for parts in sorted(common_references)
                        if parts[0] not in bound_names
                        or (
                            parts[:1] == (classmethod_receiver,)
                            and classmethod_receiver not in body_bound_names
                        )
                    )
                    self.function_stack.append(node.name)
                    self._append_projection(
                        node,
                        PresentationProjectionKind.MAPPING_READ,
                        f"{node.name}:{subject}",
                        tuple(
                            PresentationToken(
                                key,
                                PresentationTokenKind.STRING_LITERAL,
                                PresentationTokenRole.DICT_KEY,
                                written=key,
                            )
                            for key in keys
                        ),
                        mapping_read_constructors=constructors,
                    )
                    if self.class_reference_resolver is not None:
                        projection = self.projections[-1]
                        self.projections[-1] = replace(
                            projection,
                            class_symbols=projection.resolved_read_constructor_symbols(
                                lambda parts: self.class_reference_resolver.symbol_for_reference(
                                    ast.parse(".".join(parts), mode="eval").body
                                ),
                                self.class_reference_resolver.class_index,
                            ),
                        )
                    self.function_stack.pop()
        finally:
            self.type_scopes.pop()
            if frame is not None:
                self.owner_construction_stack.pop()
                owner_constructions = frozenset(frame.constructions)
                for projection_index in frame.projection_indices:
                    projection = self.projections[projection_index]
                    self.projections[projection_index] = replace(
                        projection,
                        owner_constructions=sorted_tuple(
                            frozenset(
                                (*projection.owner_constructions, *owner_constructions)
                            ),
                            key=lambda item: (item.type_name, item.field_tokens),
                        ),
                    )
            if direct_class_frames:
                del self.active_class_method_frames[-len(direct_class_frames) :]

    visit_AsyncFunctionDef = visit_FunctionDef

    def _axis_type_names_for_node(self, node: ast.AST) -> tuple[str, ...]:
        return (
            self.type_scopes[-1].projection_type_names(node) if self.type_scopes else ()
        )

    def visit_Call(self, node: ast.Call) -> None:
        if self.active_class_method_frames:
            self._record_class_construction_type_names(
                construction_type_names(node)
            )
        if self.include_presentations:
            self._record_owner_constructions(
                constructions_for_call(node)
            )
        self.generic_visit(node)

    def _record_class_construction_type_names(
        self,
        type_names: Iterable[str],
    ) -> None:
        type_name_tuple = tuple(type_names)
        if not type_name_tuple:
            return
        for frame in self.active_class_method_frames:
            frame.constructed_type_names.update(type_name_tuple)

    def _record_class_construction_type_names_for_node(self, node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                self._record_class_construction_type_names(
                    construction_type_names(
                        child
                    )
                )

    def _record_owner_constructions(
        self,
        constructions: tuple[PresentationAuthorityConstruction, ...],
    ) -> None:
        if not constructions:
            return
        for frame in self.owner_construction_stack:
            frame.constructions.update(constructions)

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self.include_presentations:
            self.generic_visit(node)
            return
        if self._collect_assignment_projection(node, node.value):
            return
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not self.include_presentations:
            self.generic_visit(node)
            return
        StatementValue.of(node).answer(_AnnotatedPresentation(self, node))

    def visit_Return(self, node: ast.Return) -> None:
        if not self.include_presentations:
            self.generic_visit(node)
            return
        StatementValue.of(node).answer(_ReturnedPresentation(self, node))

    def visit_If(self, node: ast.If) -> None:
        if not self.include_presentations:
            self.generic_visit(node)
            return
        tokens = tuple(
            PresentationTokenProjection.tokens_for_node(
                node.test,
                PresentationTokenRole.CONDITION,
            )
        )
        if len({token.value for token in tokens}) >= 2:
            self._append_projection(
                node,
                PresentationProjectionKind.BRANCH_LITERAL,
                PresentationProjectionSiteKind.BRANCH.label_for(self.qualname),
                tokens,
                axis_type_names=self._axis_type_names_for_node(node.test),
            )
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        if not self.include_presentations:
            self.generic_visit(node)
            return
        tokens: list[PresentationToken] = []
        for case in node.cases:
            tokens.extend(
                PresentationTokenProjection.tokens_for_node(
                    case.pattern,
                    PresentationTokenRole.MATCH_CASE,
                )
            )
        if len({token.value for token in tokens}) >= 2:
            self._append_projection(
                node,
                PresentationProjectionKind.MATCH_LITERAL,
                PresentationProjectionSiteKind.MATCH.label_for(self.qualname),
                tuple(tokens),
                axis_type_names=self._axis_type_names_for_node(node.subject),
            )
        self.generic_visit(node)

    def _visit_for_loop(self, node: ast.For | ast.AsyncFor) -> None:
        if self.include_presentations and isinstance(
            node.iter, ast.Tuple | ast.List | ast.Set
        ):
            self._collect_value_projection(
                node,
                node.iter,
                label=PresentationProjectionSiteKind.FOR_ITER.label_for(self.qualname),
                allow_call_projection=False,
            )
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._visit_for_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_for_loop(node)

    def _collect_assignment_projection(
        self,
        node: ast.stmt,
        value: ast.AST,
        *,
        annotation: ast.expr | None = None,
    ) -> bool:
        label = SingleAssignmentAndValueNameProjection.direct_name_for(node)
        if label is None:
            return False
        if ProjectionSuppressionPolicy(label).suppresses_semantic_projection():
            return False
        return self._collect_value_projection(
            node,
            value,
            label=label,
            allow_call_projection=self.current_function_name is None,
            annotation=annotation,
        )

    def _collect_return_projection(self, node: ast.Return, value: ast.AST) -> bool:
        return self._collect_value_projection(
            node,
            value,
            label=PresentationProjectionSiteKind.RETURN.label_for(self.qualname),
            allow_call_projection=False,
            include_return_axis=True,
        )

    def _collect_value_projection(
        self,
        node: ast.stmt,
        value: ast.AST,
        *,
        label: str,
        allow_call_projection: bool,
        annotation: ast.expr | None = None,
        include_return_axis: bool = False,
    ) -> bool:
        projection_kind = self._projection_kind(value, allow_call_projection)
        if projection_kind is None:
            return False
        key_value_pairs = (
            self._projection_key_value_pairs(value)
            if isinstance(value, ast.Dict)
            else ()
        )
        projection_constructions = self._projection_constructions(value)
        self._record_owner_constructions(projection_constructions)
        if self.class_reference_resolver is None:
            class_symbols = ()
        elif projection_kind.supports_uniform_class_attribute_roster:
            class_symbols = self.class_reference_resolver.collection_symbols_for_node(value)
        else:
            class_symbols = self.class_reference_resolver.symbols_for_node(value)
        if self.deferred_class_reference_collector is None:
            class_reference_parts = ()
        elif projection_kind.supports_uniform_class_attribute_roster:
            class_reference_parts = (
                self.deferred_class_reference_collector.collection_reference_parts_for_node(
                    value
                )
            )
        else:
            class_reference_parts = (
                self.deferred_class_reference_collector.reference_parts_for_node(value)
            )
        tokens = tuple(
            PresentationTokenProjection.tokens_for_node(
                value,
                PresentationTokenRole.COLLECTION_ITEM,
            )
        )
        has_uniform_class_attrs = False
        if not projection_constructions:
            pascal_attr_qualifiers: dict[str, set[str]] = {}
            for token in tokens:
                if not token.kind.is_qualified_attribute:
                    continue
                qualifier = token.qualifier
                if qualifier is None or not qualifier[:1].isupper():
                    continue
                if any(character.islower() for character in qualifier):
                    pascal_attr_qualifiers.setdefault(token.value, set()).add(qualifier)
            has_uniform_class_attrs = any(
                len(qualifiers) >= 2 for qualifiers in pascal_attr_qualifiers.values()
            )
        if (
            self.current_function_name is not None
            and not projection_kind.admits_function_local_tokens(
                has_string_literal=any(token.kind.is_string_literal for token in tokens),
                has_class_name_tokens=has_uniform_class_attrs,
            )
        ):
            return False
        if len({token.value for token in tokens}) < 2:
            return False
        if annotation is not None:
            axis_type_names = (
                ProjectionTypeScope.annotation_type_names(annotation)
                or self._axis_type_names_for_node(value)
            )
        elif include_return_axis:
            axis_type_names = (
                self.type_scopes[-1].projection_type_names(
                    value,
                    include_return=True,
                )
                if self.type_scopes
                else ()
            )
        else:
            axis_type_names = self._axis_type_names_for_node(value)
        self._record_class_construction_type_names_for_node(value)
        self._append_projection(
            node,
            projection_kind,
            label,
            tokens,
            projection_constructions,
            key_value_pairs,
            class_symbols,
            class_reference_parts,
            axis_type_names,
        )
        return True

    @staticmethod
    def _projection_kind(
        value: ast.AST,
        allow_call_projection: bool,
    ) -> PresentationProjectionKind | None:
        if isinstance(value, ast.Dict):
            return PresentationProjectionKind.MAPPING_LITERAL
        if isinstance(value, ast.List | ast.Tuple | ast.Set):
            return (
                PresentationProjectionKind.COLLECTION_LITERAL
                if len(value.elts) >= 2
                else None
            )
        if isinstance(value, ast.Call) and allow_call_projection:
            return PresentationProjectionKind.CALL_LITERAL
        return None

    @staticmethod
    def _projection_constructions(
        value: ast.AST,
    ) -> tuple[PresentationAuthorityConstruction, ...]:
        return constructions_for_projection(
            value
        )

    def _projection_key_value_pairs(
        self,
        value: ast.Dict,
    ) -> tuple[PresentationKeyValuePair, ...]:
        pairs: list[PresentationKeyValuePair] = []
        for key, item_value in zip(value.keys, value.values, strict=True):
            if key is None:
                continue
            if self.class_reference_resolver is not None:
                pairs.append(
                    PresentationKeyValuePair.from_nodes(
                        key=key,
                        value=item_value,
                        class_reference_resolver=self.class_reference_resolver,
                    )
                )
                continue
            if self.deferred_class_reference_collector is None:
                raise RuntimeError("deferred class-reference collector disappeared")
            pairs.append(
                PresentationKeyValuePair(
                    key_source=ast.unparse(key),
                    value_source=ast.unparse(item_value),
                    value_tokens=sorted_tuple(
                        {
                            token.value
                            for token in PresentationTokenProjection.tokens_for_node(
                                item_value,
                                PresentationTokenRole.DICT_VALUE,
                            )
                        }
                    ),
                    value_class_reference_parts=(
                        self.deferred_class_reference_collector.reference_parts_for_node(
                            item_value
                        )
                    ),
                )
            )
        return sorted_tuple(
            pairs,
            key=lambda item: (item.key_source, item.value_source),
        )

    def _append_projection(
        self,
        node: ast.stmt,
        kind: PresentationProjectionKind,
        label: str,
        tokens: tuple[PresentationToken, ...],
        projection_constructions: tuple[PresentationAuthorityConstruction, ...] = (),
        key_value_pairs: tuple[PresentationKeyValuePair, ...] = (),
        class_symbols: tuple[str, ...] = (),
        class_reference_parts: tuple[tuple[str, ...], ...] = (),
        axis_type_names: tuple[str, ...] = (),
        mapping_read_constructors: tuple[MappingReadConstructor, ...] = (),
    ) -> None:
        line = node.lineno
        projection_id = f"{self.parsed_module.file_path}:{line}:{self.qualname}:{kind.value}:{label}"
        self.projections.append(
            PresentationProjection(
                projection_id=projection_id,
                kind=kind,
                label=label,
                owner_symbol=self.qualname,
                location=SourceLocation(self.parsed_module.file_path, line, label),
                tokens=sorted_tuple(
                    frozenset(tokens),
                    key=lambda item: (
                        item.value,
                        item.kind,
                        item.role,
                        item.qualifier or "",
                    ),
                ),
                source_text="",
                owner_constructions=sorted_tuple(
                    frozenset(projection_constructions),
                    key=lambda item: (item.type_name, item.field_tokens),
                ),
                projection_constructions=sorted_tuple(
                    frozenset(projection_constructions),
                    key=lambda item: (item.type_name, item.field_tokens),
                ),
                key_value_pairs=key_value_pairs,
                class_symbols=class_symbols,
                class_reference_parts=class_reference_parts,
                axis_type_names=axis_type_names,
                mapping_read_constructors=mapping_read_constructors,
            )
        )
        if self.owner_construction_stack:
            self.owner_construction_stack[-1].projection_indices.append(
                len(self.projections) - 1
            )


_PROJECTION_VISITOR_DISPATCH: dict[type[ast.AST], Callable[[_ProjectionVisitor, ast.AST], None]] = {
    ast.ClassDef: _ProjectionVisitor.visit_ClassDef,  # type: ignore[dict-item]
    ast.FunctionDef: _ProjectionVisitor.visit_FunctionDef,  # type: ignore[dict-item]
    ast.AsyncFunctionDef: _ProjectionVisitor.visit_AsyncFunctionDef,  # type: ignore[dict-item]
    ast.Call: _ProjectionVisitor.visit_Call,  # type: ignore[dict-item]
    ast.Assign: _ProjectionVisitor.visit_Assign,  # type: ignore[dict-item]
    ast.AnnAssign: _ProjectionVisitor.visit_AnnAssign,  # type: ignore[dict-item]
    ast.Return: _ProjectionVisitor.visit_Return,  # type: ignore[dict-item]
    ast.If: _ProjectionVisitor.visit_If,  # type: ignore[dict-item]
    ast.Match: _ProjectionVisitor.visit_Match,  # type: ignore[dict-item]
    ast.For: _ProjectionVisitor.visit_For,  # type: ignore[dict-item]
    ast.AsyncFor: _ProjectionVisitor.visit_AsyncFor,  # type: ignore[dict-item]
}


@dataclass(frozen=True)
class SemanticMirrorPolicyCatalog:
    """Nominal policy lookup for semantic mirror authority kinds."""

    authority_catalog: SemanticAuthorityCatalog

    def policy_for_authority(
        self,
        authority: SemanticAuthority,
    ) -> SemanticAuthorityKind:
        return authority.kind

    def policy_for_authority_id(
        self,
        authority_id: str,
    ) -> SemanticAuthorityKind:
        return self.policy_for_authority(self.authority_catalog.authority(authority_id))


@dataclass(frozen=True)
class ProjectionSemanticAuthority:
    """Projection-level syntax and affinity predicates for mirror policies."""

    @staticmethod
    def has_authority_affinity(
        projection: PresentationProjection,
        authority: SemanticAuthority,
    ) -> bool:
        authority_tokens = token_set(authority.name)
        projection_tokens = token_set(
            f"{projection.label} {projection.owner_symbol} {projection.location.symbol}"
        )
        return len(authority_tokens & projection_tokens) >= 2

    @staticmethod
    def names_authority(
        projection: PresentationProjection,
        authority: SemanticAuthority,
    ) -> bool:
        projection_names = tuple(
            normalize(name)
            for name in (
                projection.label,
                projection.owner_symbol,
                projection.location.symbol,
            )
        )
        return any(
            f"_{authority_name}_" in f"_{projection_name}_"
            for authority_name in normalized_name_variants(authority.name)
            for projection_name in projection_names
            if authority_name and projection_name
        )

    @staticmethod
    def has_qualified_authority_reference(
        projection: PresentationProjection,
        authority: SemanticAuthority,
    ) -> bool:
        return any(
            token.kind.is_qualified_attribute and token.qualifier == authority.name
            for token in projection.tokens
        )

    @staticmethod
    def has_typed_authority_axis(
        projection: PresentationProjection,
        authority: SemanticAuthority,
    ) -> bool:
        return authority.name in projection.axis_type_names

    @staticmethod
    def has_matched_class_reference(
        projection: PresentationProjection,
        matched_facts: tuple[SemanticFact, ...],
    ) -> bool:
        """Return whether a projection names one of the matched family leaves."""

        referenced_class_names = frozenset(
            symbol.rpartition(".")[2] for symbol in projection.class_symbols
        )
        return any(
            fact.location.symbol.rpartition(".")[2] in referenced_class_names
            for fact in matched_facts
        )

    @staticmethod
    def enum_branch_has_case_syntax(
        projection: PresentationProjection,
        matched_tokens: frozenset[str],
    ) -> bool:
        return (
            len(
                {
                    token.value
                    for token in projection.tokens
                    if token.kind.is_string_literal and token.value in matched_tokens
                }
            )
            >= 2
        )

    @staticmethod
    def enum_projection_has_literal_syntax(
        projection: PresentationProjection,
        matched_tokens: frozenset[str],
    ) -> bool:
        return any(
            token.kind.is_string_literal and token.value in matched_tokens
            for token in projection.tokens
        )

    @staticmethod
    def dataclass_branch_has_field_syntax(
        projection: PresentationProjection,
        matched_tokens: frozenset[str],
    ) -> bool:
        return any(
            token.kind.is_string_literal and token.value in matched_tokens
            for token in projection.tokens
        )


@dataclass(frozen=True)
class ProjectionClassSymbolLineageIndex:
    """Resolve presentation projections into indexed class lineage."""

    class_index: SemanticClassFamilyIndex
    projections: tuple[PresentationProjection, ...]

    @cached_property
    def class_symbols_by_projection_id(self) -> dict[str, str | None]:
        return {}

    @cached_property
    def ancestor_symbols_by_class_symbol(self) -> dict[str, frozenset[str]]:
        return {}

    def class_symbol_for_projection(
        self,
        projection: PresentationProjection,
    ) -> str | None:
        cache = self.class_symbols_by_projection_id
        if projection.projection_id not in cache:
            cache[projection.projection_id] = self._resolve_class_symbol(projection)
        return cache[projection.projection_id]

    def ancestor_symbols_for_class(self, class_symbol: str) -> frozenset[str]:
        cache = self.ancestor_symbols_by_class_symbol
        if class_symbol not in cache:
            cache[class_symbol] = frozenset(
                self.class_index.ancestor_symbols(class_symbol)
            )
        return cache[class_symbol]

    def _resolve_class_symbol(
        self,
        projection: PresentationProjection,
    ) -> str | None:
        if projection.owner_symbol == ProjectionOwnerSymbol.module_owner_value:
            return None
        owner_qualname_parts = tuple(projection.owner_symbol.split("."))
        for end_index in range(len(owner_qualname_parts), 0, -1):
            owner_qualname = ".".join(owner_qualname_parts[:end_index])
            symbol = self.class_index.symbol_for(
                file_path=projection.location.file_path,
                qualname=owner_qualname,
            )
            if symbol is not None:
                return symbol
        return None


@dataclass(frozen=True)
class ConstructionAuthorityResolver:
    """Resolve owner construction sites that descend to semantic authorities."""

    class_index: SemanticClassFamilyIndex
    authorities: tuple[SemanticAuthority, ...]
    projection_construction_type_names: frozenset[str] = frozenset()
    compact_class_supplements_by_symbol: Mapping[str, SemanticClassSupplement] = field(
        default_factory=dict
    )

    @cached_property
    def construction_authority_class_cache(
        self,
    ) -> dict[ConstructionAuthorityCacheKey, bool]:
        return {}

    def construction_type_descends_to_authority(
        self,
        construction: PresentationAuthorityConstruction,
        authority: SemanticAuthority,
    ) -> bool:
        return authority.authority_id in (
            self.descended_authority_ids_for_construction_type(construction.type_name)
        )

    def family_member_proof_edge(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
    ) -> AuthorityProofEdge | None:
        constructed_member_names = frozenset(
            variant
            for construction in projection.projection_constructions
            if self.construction_type_descends_to_authority(construction, authority)
            for variant in normalized_name_variants(construction.type_name)
        )
        if not matched_facts or not all(
            constructed_member_names & frozenset(fact.normalized_aliases)
            for fact in matched_facts
        ):
            return None
        return AuthorityProofEdge.from_location(
            authority,
            projection.location,
            AuthorityProofEdgeKind.INHERITS_FROM,
            detail="projection constructs nominal class-family members",
        )

    @cached_property
    def descended_authority_ids_by_construction_type(
        self,
    ) -> dict[str, frozenset[str]]:
        """Memoize the complete descent target set for each constructed type.

        A construction's type relationship is independent of the projection and
        of the candidate edge.  Keeping the relationship as an authority-id set
        turns later projection resolution into set membership instead of one
        class-lineage/materializer query per projection-authority pair.
        """

        return {}

    def descended_authority_ids_for_construction_type(
        self,
        construction_type: str,
    ) -> frozenset[str]:
        descended = self.descended_authority_ids_by_construction_type
        if construction_type not in descended:
            descended[construction_type] = frozenset(
                self.authority_ids_for_constructed_type_name(construction_type)
                | self.materialized_authority_ids_for_construction_type(
                    construction_type
                )
            )
        return descended[construction_type]

    def construction_type_is_authority_class(
        self,
        construction: PresentationAuthorityConstruction,
        authority: SemanticAuthority,
    ) -> bool:
        return self._construction_authority_cache_result(
            self.construction_authority_class_cache,
            construction,
            authority,
            self._construction_type_is_authority_class_uncached,
        )

    def construction_type_materializes_authority(
        self,
        construction: PresentationAuthorityConstruction,
        authority: SemanticAuthority,
    ) -> bool:
        return authority.authority_id in (
            self.materialized_authority_ids_for_construction_type(
                construction.type_name
            )
        )

    def materialized_authority_ids_for_construction_type(
        self,
        construction_type: str,
    ) -> frozenset[str]:
        materialized = self.materialized_authority_ids_by_construction_type
        if (
            construction_type not in materialized
            and construction_type not in self.projection_construction_type_names
            and construction_type
            not in self.resolved_additional_materialization_type_names
        ):
            authority_ids = self._materialized_authority_ids_for_construction_type(
                construction_type
            )
            if authority_ids:
                materialized[construction_type] = authority_ids
            self.resolved_additional_materialization_type_names.add(construction_type)
        return materialized.get(construction_type, _EMPTY_STRING_FROZENSET)

    def _construction_authority_cache_result(
        self,
        cache: dict[ConstructionAuthorityCacheKey, bool],
        construction: PresentationAuthorityConstruction,
        authority: SemanticAuthority,
        compute: ConstructionAuthorityPredicate,
    ) -> bool:
        cache_key = (construction.type_name, authority.authority_id)
        if cache_key not in cache:
            cache[cache_key] = compute(construction, authority)
        return cache[cache_key]

    def _construction_type_is_authority_class_uncached(
        self,
        construction: PresentationAuthorityConstruction,
        authority: SemanticAuthority,
    ) -> bool:
        if construction.type_name == authority.name:
            return True
        for class_symbol in self.class_index.symbols_by_simple_name.get(
            construction.type_name, ()
        ):
            if authority.authority_id in self.class_index.ancestor_symbols(
                class_symbol
            ):
                return True
        return False

    @cached_property
    def compact_authority_ids_by_name(
        self,
    ) -> dict[str, CompactAuthorityIdsByNameValue]:
        authority_ids: dict[str, CompactAuthorityIdsByNameValue] = {}
        for authority in self.authorities:
            existing = authority_ids.get(authority.name)
            if existing is None:
                authority_ids[authority.name] = authority.authority_id
            elif isinstance(existing, str):
                authority_ids[authority.name] = (existing, authority.authority_id)
            else:
                authority_ids[authority.name] = (*existing, authority.authority_id)
        return authority_ids

    @cached_property
    def known_authority_ids(self) -> frozenset[str]:
        return frozenset(authority.authority_id for authority in self.authorities)

    @cached_property
    def authority_ids_by_constructed_type_name(
        self,
    ) -> dict[str, frozenset[str]]:
        """Memoize only constructed types reached from relevant materializers."""

        return {}

    @cached_property
    def resolved_constructed_type_names(self) -> set[str]:
        return set()

    def authority_ids_for_constructed_type_name(
        self,
        type_name: str,
    ) -> frozenset[str]:
        authority_ids_by_type = self.authority_ids_by_constructed_type_name
        if type_name in self.resolved_constructed_type_names:
            return authority_ids_by_type.get(type_name, _EMPTY_STRING_FROZENSET)
        direct_authority_ids = self.compact_authority_ids_by_name.get(type_name)
        if direct_authority_ids is None:
            authority_ids: set[str] = set()
        elif isinstance(direct_authority_ids, str):
            authority_ids = {direct_authority_ids}
        else:
            authority_ids = set(direct_authority_ids)
        for class_symbol in self.class_index.symbols_by_simple_name.get(
            type_name,
            (),
        ):
            if class_symbol in self.known_authority_ids:
                authority_ids.add(class_symbol)
            authority_ids.update(
                self.known_authority_ids.intersection(
                    self.class_index.ancestor_symbols(class_symbol)
                )
            )
        resolved_ids = (
            frozenset(authority_ids) if authority_ids else _EMPTY_STRING_FROZENSET
        )
        if resolved_ids:
            authority_ids_by_type[type_name] = resolved_ids
        self.resolved_constructed_type_names.add(type_name)
        return resolved_ids

    def _class_materialization_inputs(
        self,
        indexed_class: IndexedClass | CompactIndexedClass,
    ) -> tuple[frozenset[str], frozenset[str]]:
        class_node = indexed_class.ast_class_node()
        if class_node is None:
            supplement = self.compact_class_supplements_by_symbol.get(
                indexed_class.symbol
            )
            if supplement is None:
                return _EMPTY_STRING_FROZENSET, _EMPTY_STRING_FROZENSET
            return (
                frozenset(supplement.declared_type_names),
                frozenset(supplement.constructed_type_names),
            )
        declared_type_names = frozenset(
            {
                terminal_name
                for _, value in AutoRegisterClassAuthority(
                    class_node
                ).assignment_pairs
                if (
                    terminal_name
                    := ExpressionReference.decoded(value).terminal_name
                )
                is not None
            }
            | {
                type_name
                for statement in class_node.body
                if isinstance(statement, ast.AnnAssign)
                for type_name in ProjectionTypeScope.annotation_type_names(
                    statement.annotation
                )
            }
        )
        constructed_type_names: set[str] = set()
        for statement in FunctionDefinition.within(class_node.body):
            for child in ast.walk(statement):
                if isinstance(child, ast.Call):
                    constructed_type_names.update(
                        construction_type_names(
                            child
                        )
                    )
        return declared_type_names, frozenset(constructed_type_names)

    @cached_property
    def materialized_authority_ids_by_construction_type(
        self,
    ) -> dict[str, frozenset[str]]:
        """Preindex only materializers named by projection construction evidence."""

        materialized: dict[str, frozenset[str]] = {}
        for construction_type in self.projection_construction_type_names:
            authority_ids = self._materialized_authority_ids_for_construction_type(
                construction_type
            )
            if authority_ids:
                materialized[construction_type] = authority_ids
        return materialized

    @cached_property
    def resolved_additional_materialization_type_names(self) -> set[str]:
        return set()

    @cached_property
    def class_materialization_inputs_by_symbol(
        self,
    ) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
        return {}

    def class_materialization_inputs(
        self,
        class_symbol: str,
    ) -> tuple[frozenset[str], frozenset[str]]:
        cache = self.class_materialization_inputs_by_symbol
        if class_symbol not in cache:
            indexed_class = self.class_index.class_for(class_symbol)
            cache[class_symbol] = (
                (_EMPTY_STRING_FROZENSET, _EMPTY_STRING_FROZENSET)
                if indexed_class is None
                else self._class_materialization_inputs(indexed_class)
            )
        return cache[class_symbol]

    def _materialized_authority_ids_for_construction_type(
        self,
        construction_type: str,
    ) -> frozenset[str]:
        authority_ids: set[str] = set()
        for class_symbol in self.class_index.symbols_by_simple_name.get(
            construction_type,
            (),
        ):
            declared_type_names, constructed_type_names = (
                self.class_materialization_inputs(class_symbol)
            )
            for type_name in declared_type_names:
                declared_authority_ids = self.compact_authority_ids_by_name.get(
                    type_name
                )
                if isinstance(declared_authority_ids, str):
                    authority_ids.add(declared_authority_ids)
                elif declared_authority_ids is not None:
                    authority_ids.update(declared_authority_ids)
            for type_name in constructed_type_names:
                authority_ids.update(
                    self.authority_ids_for_constructed_type_name(type_name)
                )
        return frozenset(authority_ids) if authority_ids else _EMPTY_STRING_FROZENSET


@dataclass(frozen=True)
class DataclassProjectionDescentAuthority:
    """Dataclass-schema descent semantics for presentation projections."""

    authorities: tuple[SemanticAuthority, ...]
    projections: tuple[PresentationProjection, ...]
    fact_authority_index: SemanticFactAuthorityIndex
    policy_catalog: SemanticMirrorPolicyCatalog
    projection_class_symbol_lineage: ProjectionClassSymbolLineageIndex
    construction_resolver: ConstructionAuthorityResolver

    @cached_property
    def dataclass_authorities(self) -> tuple[SemanticAuthority, ...]:
        selected: list[SemanticAuthority] = []
        for authority in self.authorities:
            self.policy_catalog.policy_for_authority(authority).record_dataclass_authority(
                authority,
                selected,
            )
        return tuple(selected)

    @cached_property
    def dataclass_authority_ids(self) -> frozenset[str]:
        return frozenset(
            authority.authority_id for authority in self.dataclass_authorities
        )

    @cached_property
    def fact_specificity(self) -> SemanticFactSpecificityIndex:
        """Score field reuse only within the dataclass authority family."""

        return SemanticFactSpecificityIndex(
            tuple(
                fact
                for authority_id in sorted(self.dataclass_authority_ids)
                for fact in self.fact_authority_index.facts_for_authority(authority_id)
            )
        )

    def matched_facts_are_reused_roles(
        self,
        matched_facts: tuple[SemanticFact, ...],
    ) -> bool:
        return self.fact_specificity.matched_facts_are_reused_roles(matched_facts)

    @cached_property
    def dataclass_authorities_by_id(self) -> dict[str, SemanticAuthority]:
        return {
            authority.authority_id: authority
            for authority in self.dataclass_authorities
        }

    @cached_property
    def dataclass_authorities_by_file_path(
        self,
    ) -> dict[str, tuple[SemanticAuthority, ...]]:
        grouped: dict[str, list[SemanticAuthority]] = {}
        for authority in self.dataclass_authorities:
            grouped.setdefault(authority.location.file_path, []).append(authority)
        return {file_path: tuple(items) for file_path, items in grouped.items()}

    def matched_tokens_belong_to_co_located_dataclass_schema(
        self,
        authority: SemanticAuthority,
        matched_tokens: frozenset[str],
    ) -> bool:
        """Whether a dataclass schema in the same module as `authority` declares every
        token in `matched_tokens` as a field, marking a plain mapping literal with those
        keys as a wire/record literal rather than a mirror of a class-family registry."""

        if not matched_tokens:
            return False
        co_located = self.dataclass_authorities_by_file_path.get(
            authority.location.file_path, ()
        )
        if not co_located:
            return False
        normalized_matched = frozenset(
            normalize(token) for token in matched_tokens
        )
        return any(
            normalized_matched <= self.fact_tokens_for_authority(dc_authority.authority_id)
            for dc_authority in co_located
        )

    @cached_property
    def dataclass_fact_tokens_by_authority_id(
        self,
    ) -> dict[str, frozenset[str]]:
        return {}

    def fact_tokens_for_authority(self, authority_id: str) -> frozenset[str]:
        cache = self.dataclass_fact_tokens_by_authority_id
        if authority_id not in cache:
            cache[authority_id] = frozenset(
                variant
                for fact in self.fact_authority_index.facts_for_authority(authority_id)
                for variant in normalized_name_variants(fact.name)
            )
        return cache[authority_id]

    @cached_property
    def projection_descent_authority_ids(self) -> dict[str, frozenset[str]]:
        return {}

    def descent_authority_ids_for_projection(
        self,
        projection: PresentationProjection,
    ) -> frozenset[str]:
        cache = self.projection_descent_authority_ids
        if projection.projection_id not in cache:
            cache[projection.projection_id] = self._projection_descent_authority_ids(
                projection
            )
        return cache[projection.projection_id]

    @cached_property
    def projection_materializes_any_dataclass_authority_cache(self) -> dict[str, bool]:
        return {}

    @cached_property
    def constructed_dataclass_authorities_by_projection_id(
        self,
    ) -> dict[str, tuple[SemanticAuthority, ...]]:
        return {}

    @cached_property
    def constructed_dataclass_authority_ids_by_projection_id(
        self,
    ) -> dict[str, frozenset[str]]:
        return {}

    def projection_descends_to_any_dataclass_authority(
        self,
        projection: PresentationProjection,
    ) -> bool:
        return bool(self.descent_authority_ids_for_projection(projection))

    def projection_materializes_any_dataclass_authority(
        self,
        projection: PresentationProjection,
    ) -> bool:
        cache = self.projection_materializes_any_dataclass_authority_cache
        if projection.projection_id not in cache:
            cache[projection.projection_id] = (
                self._projection_materializes_any_dataclass_authority_uncached(
                    projection,
                )
            )
        return cache[projection.projection_id]

    def projection_constructs_any_dataclass_authority(
        self,
        projection: PresentationProjection,
    ) -> bool:
        return bool(self.constructed_dataclass_authorities(projection))

    def projection_constructs_distinct_dataclass_authority(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
    ) -> bool:
        """Return whether a nominal construction targets another schema.

        A direct dataclass construction already has a nominal output authority.
        Similar names do not turn its keyword arguments into a projection of a
        sibling schema; any such relationship belongs on the declarations, not
        on the constructor call.
        """

        return bool(
            self.constructed_dataclass_authority_ids(projection)
            - {authority.authority_id}
        )

    def projection_has_nominal_authority_relation(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
    ) -> bool:
        projection_class_symbol = (
            self.projection_class_symbol_lineage.class_symbol_for_projection(projection)
        )
        owner_declared_type_names = (
            _EMPTY_STRING_FROZENSET
            if projection_class_symbol is None
            else self.construction_resolver.class_materialization_inputs(
                projection_class_symbol
            )[0]
        )
        return (
            authority.name in projection.axis_type_names
            or authority.name in owner_declared_type_names
            or authority.authority_id
            in self.descent_authority_ids_for_projection(projection)
            or authority.authority_id
            in self.constructed_dataclass_authority_ids(projection)
            or self.projection_owner_constructs_dataclass_authority(
                projection,
                authority,
                matched_facts,
            )
            or self.projection_owner_materializes_dataclass_authority(
                projection,
                authority,
                matched_facts,
            )
            or self.projection_shares_dataclass_base_with_authority(
                projection,
                authority,
            )
        )

    def constructed_dataclass_authorities(
        self,
        projection: PresentationProjection,
    ) -> tuple[SemanticAuthority, ...]:
        cache = self.constructed_dataclass_authorities_by_projection_id
        if projection.projection_id not in cache:
            cache[projection.projection_id] = tuple(
                self.dataclass_authorities_by_id[authority_id]
                for authority_id in sorted(
                    self.constructed_dataclass_authority_ids(projection)
                )
            )
        return cache[projection.projection_id]

    def constructed_dataclass_authority_ids(
        self,
        projection: PresentationProjection,
    ) -> frozenset[str]:
        cache = self.constructed_dataclass_authority_ids_by_projection_id
        if projection.projection_id not in cache:
            cache[projection.projection_id] = (
                self._constructed_dataclass_authority_ids_uncached(projection)
            )
        return cache[projection.projection_id]

    def _constructed_dataclass_authority_ids_uncached(
        self,
        projection: PresentationProjection,
    ) -> frozenset[str]:
        """Resolve nominal constructor targets independent of omitted defaults."""

        return frozenset().union(
            *(
                self.construction_resolver.authority_ids_for_constructed_type_name(
                    construction.type_name
                )
                & self.dataclass_authority_ids
                for construction in projection.projection_constructions
            )
        )

    def derivation_proof_edges(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
    ) -> tuple[AuthorityProofEdge, ...]:
        proof_edge = self._construction_derivation_proof(
            projection,
            authority,
            matched_facts,
            projection.projection_constructions,
            self.construction_resolver.construction_type_descends_to_authority,
            AuthorityProofEdgeKind.OWNS_FIELD_SET,
            "projection constructs the authority-owned field set",
        )
        if proof_edge is None:
            proof_edge = self._construction_derivation_proof(
                projection,
                authority,
                matched_facts,
                projection.projection_constructions,
                self.construction_resolver.construction_type_materializes_authority,
                AuthorityProofEdgeKind.PROVIDES_QUERY_METHOD,
                "projection uses a declared materializer for the authority-owned field set",
            )
        return () if proof_edge is None else (proof_edge,)

    def _construction_derivation_proof(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
        constructions: tuple[PresentationAuthorityConstruction, ...],
        accepts_construction: ConstructionAuthorityPredicate,
        edge_kind: AuthorityProofEdgeKind,
        detail: str,
    ) -> AuthorityProofEdge | None:
        if not self._constructions_derive_dataclass_authority(
            constructions,
            authority,
            matched_facts,
            accepts_construction,
        ):
            return None
        if any(
            construction.queries_authority(authority)
            and accepts_construction(construction, authority)
            for construction in constructions
        ):
            edge_kind = AuthorityProofEdgeKind.PROVIDES_QUERY_METHOD
            detail = "projection calls an authority-owned derivation method"
        return AuthorityProofEdge.from_location(
            authority,
            projection.location,
            edge_kind,
            detail=detail,
        )

    def projection_owner_constructs_dataclass_authority(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
    ) -> bool:
        return self._projection_owner_derives_dataclass_authority(
            projection,
            authority,
            matched_facts,
            self.construction_resolver.construction_type_descends_to_authority,
        )

    def projection_owner_materializes_dataclass_authority(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
    ) -> bool:
        return self._projection_owner_derives_dataclass_authority(
            projection,
            authority,
            matched_facts,
            self.construction_resolver.construction_type_materializes_authority,
        )

    def projection_shares_dataclass_base_with_authority(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
    ) -> bool:
        projection_class_symbol = (
            self.projection_class_symbol_lineage.class_symbol_for_projection(projection)
        )
        if projection_class_symbol is None:
            return False
        shared_ancestors = (
            self.projection_class_symbol_lineage.ancestor_symbols_for_class(
                projection_class_symbol
            )
            & self.projection_class_symbol_lineage.ancestor_symbols_for_class(
                authority.authority_id
            )
            & self.dataclass_authority_ids
        )
        return bool(shared_ancestors)

    def _projection_descent_authority_ids(
        self,
        projection: PresentationProjection,
    ) -> frozenset[str]:
        projection_class_symbol = (
            self.projection_class_symbol_lineage.class_symbol_for_projection(projection)
        )
        if projection_class_symbol is None:
            return _EMPTY_STRING_FROZENSET
        projection_ancestor_symbols = (
            self.projection_class_symbol_lineage.ancestor_symbols_for_class(
                projection_class_symbol
            )
        )
        authority_ids = {
            projection_class_symbol,
            *projection_ancestor_symbols,
        }.intersection(self.dataclass_authority_ids)
        return frozenset(authority_ids) if authority_ids else _EMPTY_STRING_FROZENSET

    def _projection_materializes_any_dataclass_authority_uncached(
        self,
        projection: PresentationProjection,
    ) -> bool:
        candidate_authority_ids = frozenset(
            authority_id
            for construction in projection.owner_constructions
            for authority_id in (
                self.construction_resolver.materialized_authority_ids_for_construction_type(
                    construction.type_name
                )
            )
            if authority_id in self.dataclass_authority_ids
        )
        return any(
            self._constructions_derive_dataclass_authority_from_tokens(
                projection.owner_constructions,
                self.dataclass_authorities_by_id[authority_id],
                self.fact_tokens_for_authority(authority_id),
                self.construction_resolver.construction_type_materializes_authority,
            )
            for authority_id in candidate_authority_ids
        )

    def _projection_owner_derives_dataclass_authority(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
        accepts_construction: ConstructionAuthorityPredicate,
    ) -> bool:
        return self._constructions_derive_dataclass_authority(
            projection.owner_constructions,
            authority,
            matched_facts,
            accepts_construction,
        )

    @classmethod
    def _constructions_derive_dataclass_authority(
        cls,
        constructions: tuple[PresentationAuthorityConstruction, ...],
        authority: SemanticAuthority,
        matched_facts: tuple[SemanticFact, ...],
        accepts_construction: ConstructionAuthorityPredicate,
    ) -> bool:
        if not matched_facts:
            return False
        return cls._constructions_derive_dataclass_authority_from_tokens(
            constructions,
            authority,
            frozenset(
                variant
                for fact in matched_facts
                for variant in normalized_name_variants(fact.name)
            ),
            accepts_construction,
        )

    @staticmethod
    def _constructions_derive_dataclass_authority_from_tokens(
        constructions: tuple[PresentationAuthorityConstruction, ...],
        authority: SemanticAuthority,
        matched_tokens: frozenset[str],
        accepts_construction: ConstructionAuthorityPredicate,
    ) -> bool:
        if not matched_tokens:
            return False
        descended_field_tokens: set[str] = set()
        for construction in constructions:
            if not accepts_construction(construction, authority):
                continue
            descended_field_tokens.update(construction.field_tokens)
            if matched_tokens <= frozenset(construction.field_tokens):
                return True
        return matched_tokens <= frozenset(descended_field_tokens)


@dataclass(frozen=True)
class SemanticAuthorityProjectionResolutionContext:
    """Composed policy context for deciding mirror admissibility and descent."""

    projection_semantics: ProjectionSemanticAuthority
    construction_resolver: ConstructionAuthorityResolver
    dataclass_descent: DataclassProjectionDescentAuthority
    fact_specificity: SemanticFactSpecificityIndex


@dataclass(frozen=True)
class SemanticMirrorResolver(SemanticDescentGraphSpace):
    """Resolve graph edges where a projection mirrors an authority."""

    class_index: SemanticClassFamilyIndex
    compact_class_supplements: tuple[SemanticClassSupplement, ...] = ()

    @cached_property
    def policy_catalog(self) -> SemanticMirrorPolicyCatalog:
        return SemanticMirrorPolicyCatalog(self.authority_catalog)

    @cached_property
    def projection_semantics(self) -> ProjectionSemanticAuthority:
        return ProjectionSemanticAuthority()

    @cached_property
    def projection_class_symbol_lineage(self) -> ProjectionClassSymbolLineageIndex:
        return ProjectionClassSymbolLineageIndex(self.class_index, self.projections)

    @cached_property
    def construction_resolver(self) -> ConstructionAuthorityResolver:
        return ConstructionAuthorityResolver(
            class_index=self.class_index,
            authorities=self.authorities,
            projection_construction_type_names=frozenset(
                construction.type_name
                for projection in self.projections
                for construction in projection.owner_constructions
            ),
            compact_class_supplements_by_symbol={
                supplement.class_symbol: supplement
                for supplement in self.compact_class_supplements
            },
        )

    @cached_property
    def dataclass_descent(self) -> DataclassProjectionDescentAuthority:
        return DataclassProjectionDescentAuthority(
            authorities=self.authorities,
            projections=self.projections,
            fact_authority_index=self.fact_authority_index,
            policy_catalog=self.policy_catalog,
            projection_class_symbol_lineage=self.projection_class_symbol_lineage,
            construction_resolver=self.construction_resolver,
        )

    @cached_property
    def resolution_context(self) -> SemanticAuthorityProjectionResolutionContext:
        return SemanticAuthorityProjectionResolutionContext(
            projection_semantics=self.projection_semantics,
            construction_resolver=self.construction_resolver,
            dataclass_descent=self.dataclass_descent,
            fact_specificity=self.fact_specificity_index,
        )

    def resolve(self) -> SemanticAuthorityProjectionResolution:
        classifications: list[SemanticAuthorityProjectionResolution] = []
        for projection in self.projections:
            classifications.extend(self.resolutions_for_projection(projection))
        return SemanticAuthorityProjectionResolution.combine(classifications)

    def resolutions_for_projection(
        self,
        projection: PresentationProjection,
    ) -> list[SemanticAuthorityProjectionResolution]:
        return self._resolutions_for_matches(
            projection,
            self._matches_by_authority(projection),
        )

    def resolutions_for_changed_authorities(
        self,
        projection: PresentationProjection,
        changed_token_map: Mapping[str, tuple[SemanticFact, ...]],
        changed_token_cache: dict[PresentationToken, tuple[SemanticFact, ...]],
        live_changed_aids: frozenset[str],
    ) -> list[SemanticAuthorityProjectionResolution]:
        matches_by_authority = self._collect_token_matches(
            projection,
            changed_token_map,
            changed_token_cache,
        )
        if projection.class_symbols:
            for match in ProjectionClassSymbolFactMatcher(
                projection,
                self.class_index,
                self.authority_catalog,
                self.fact_authority_index,
            ).matches():
                if match.authority_id in live_changed_aids:
                    matches_by_authority.setdefault(match.authority_id, {}).setdefault(
                        match.fact_id,
                        set(),
                    ).add(match.token_value)
        return self._resolutions_for_matches(
            projection,
            self._filter_mirror_matches(projection, matches_by_authority),
        )

    def _resolutions_for_matches(
        self,
        projection: PresentationProjection,
        matches_by_authority: FactMatchesByAuthority,
    ) -> list[SemanticAuthorityProjectionResolution]:
        return [
            self._resolution_for(
                projection,
                self.authority_catalog.authority(authority_id),
                self.fact_authority_index.facts_for_authority(authority_id),
                matches,
            )
            for authority_id, matches in matches_by_authority.items()
        ]

    def _collect_token_matches(
        self,
        projection: PresentationProjection,
        token_map: Mapping[str, tuple[SemanticFact, ...]],
        token_cache: dict[PresentationToken, tuple[SemanticFact, ...]],
    ) -> FactMatchesByAuthority:
        matches_by_authority: FactMatchesByAuthority = {}
        constructed_dataclass_authority_ids: frozenset[str] | None = None
        for token in projection.tokens:
            is_call_kw = token.role is PresentationTokenRole.CALL_KEYWORD_NAME
            if is_call_kw:
                if constructed_dataclass_authority_ids is None:
                    constructed_dataclass_authority_ids = (
                        self.dataclass_descent.constructed_dataclass_authority_ids(
                            projection
                        )
                    )
                if not constructed_dataclass_authority_ids:
                    continue
            refs = self._candidate_refs_for_token_in(token, token_map, token_cache)
            if not refs:
                continue
            token_val = token.value
            call_kw_allowed = constructed_dataclass_authority_ids if is_call_kw else None
            for ref in refs:
                aid = ref.authority_id
                if call_kw_allowed is not None and aid not in call_kw_allowed:
                    continue
                by_fact = matches_by_authority.get(aid)
                if by_fact is None:
                    matches_by_authority[aid] = {ref.fact_id: {token_val}}
                    continue
                fid = ref.fact_id
                vals = by_fact.get(fid)
                if vals is None:
                    by_fact[fid] = {token_val}
                else:
                    vals.add(token_val)
        return matches_by_authority

    def _filter_mirror_matches(
        self,
        projection: PresentationProjection,
        matches_by_authority: FactMatchesByAuthority,
    ) -> FactMatchesByAuthority:
        return {
            authority_id: matches_by_fact_id
            for authority_id, matches_by_fact_id in matches_by_authority.items()
            if self._matches_can_form_mirror(
                projection,
                authority_id,
                matches_by_fact_id,
            )
        }

    def _matches_by_authority(
        self,
        projection: PresentationProjection,
    ) -> FactMatchesByAuthority:
        matches_by_authority = self._collect_token_matches(
            projection,
            self.fact_token_index.by_token,
            self.candidate_refs_by_token,
        )
        for match in ProjectionClassSymbolFactMatcher(
            projection,
            self.class_index,
            self.authority_catalog,
            self.fact_authority_index,
        ).matches():
            matches_by_authority.setdefault(match.authority_id, {}).setdefault(
                match.fact_id,
                set(),
            ).add(match.token_value)
        return self._filter_mirror_matches(projection, matches_by_authority)

    def _matches_can_form_mirror(
        self,
        projection: PresentationProjection,
        authority_id: str,
        matches_by_fact_id: dict[str, set[str]],
    ) -> bool:
        matched_fact_count = len(matches_by_fact_id)
        if matched_fact_count < 2:
            return False
        authority_fact_count = len(
            self.fact_authority_index.facts_for_authority(authority_id)
        )
        return (
            matched_fact_count >= 3
            or (matched_fact_count / authority_fact_count >= 0.5)
            or self._is_uniform_class_attribute_roster(
                projection,
                authority_id,
                matches_by_fact_id,
            )
        )

    def _is_uniform_class_attribute_roster(
        self,
        projection: PresentationProjection,
        authority_id: str,
        matches_by_fact_id: dict[str, set[str]],
    ) -> bool:
        if len(matches_by_fact_id) < 2:
            return False
        matched_fact_names = frozenset(
            fact.name
            for fact in self.fact_authority_index.facts_for_authority(authority_id)
            if fact.fact_id in matches_by_fact_id
        )
        return projection.is_uniform_class_attribute_roster(matched_fact_names)

    @cached_property
    def candidate_refs_by_token_signature(
        self,
    ) -> dict[
        tuple[str, PresentationTokenKind, str | None],
        tuple[SemanticFact, ...],
    ]:
        return {}

    @cached_property
    def candidate_refs_by_token(
        self,
    ) -> dict[PresentationToken, tuple[SemanticFact, ...]]:
        return {}

    @cached_property
    def fact_references_by_id(self) -> dict[str, SemanticFactReference]:
        return {}

    def _candidate_refs_for_token_in(
        self,
        token: PresentationToken,
        token_map: Mapping[str, tuple[SemanticFact, ...]],
        cache: dict[PresentationToken, tuple[SemanticFact, ...]],
    ) -> tuple[SemanticFact, ...]:
        cached = cache.get(token)
        if cached is not None:
            return cached
        refs = token_map.get(token.value, ())
        if not refs:
            cache[token] = ()
            return ()
        if token.kind.is_qualified_attribute:
            refs = self._qualified_candidate_refs_for_token(token, refs)
        policy_for = self.policy_catalog.policy_for_authority_id
        filtered = tuple(
            ref for ref in refs if policy_for(ref.authority_id).token_names_fact(token, ref)
        )
        cache[token] = filtered
        return filtered

    def _candidate_refs_for_token(
        self,
        token: PresentationToken,
    ) -> tuple[SemanticFact, ...]:
        return self._candidate_refs_for_token_in(
            token,
            self.fact_token_index.by_token,
            self.candidate_refs_by_token,
        )

    def _qualified_candidate_refs_for_token(
        self,
        token: PresentationToken,
        refs: tuple[SemanticFact, ...],
    ) -> tuple[SemanticFact, ...]:
        qualifier = token.qualifier
        if qualifier is not None and self.authority_name_index.contains_name(qualifier):
            allowed_authority_ids: set[str] = set()
            for authority_id in self.authority_name_index.authority_ids_for_name(
                qualifier
            ):
                self.policy_catalog.policy_for_authority_id(
                    authority_id
                ).record_qualified_token_authority_id(
                    authority_id,
                    allowed_authority_ids,
                )
            return tuple(
                ref for ref in refs if ref.authority_id in allowed_authority_ids
            )
        return ()

    def _resolution_for(
        self,
        projection: PresentationProjection,
        authority: SemanticAuthority,
        facts: tuple[SemanticFact, ...],
        matches_by_fact_id: dict[str, set[str]],
    ) -> SemanticAuthorityProjectionResolution:
        min_low_coverage_facts = (
            2
            if self._is_uniform_class_attribute_roster(
                projection,
                authority.authority_id,
                matches_by_fact_id,
            )
            else 3
        )
        match = SemanticAuthorityMatch.from_authority_matches(
            facts,
            matches_by_fact_id,
            self.fact_references_by_id,
            min_low_coverage_facts=min_low_coverage_facts,
        )
        if match is None:
            return SemanticAuthorityProjectionResolution.suppressed()
        candidate = SemanticMirrorEdgeCandidate(
            projection=projection,
            authority=authority,
            facts=facts,
            match=match,
        )
        policy = self.policy_catalog.policy_for_authority(authority)
        return policy.classify(self.resolution_context, candidate)


@sheddable_lru_cache(maxsize=8_192)
def normalize_name_projection_variants(raw_name: str) -> tuple[str, ...]:
    normalized = normalize(raw_name)
    variants = {normalized} if normalized else set()
    for suffix in _CLASS_SUFFIXES:
        if raw_name.endswith(suffix) and len(raw_name) > len(suffix):
            suffix_trimmed = normalize(raw_name[: -len(suffix)])
            if suffix_trimmed:
                variants.add(suffix_trimmed)
    return sorted_tuple(variants)

@sheddable_lru_cache(maxsize=4_096)
def token_set(raw_name: str) -> frozenset[str]:
    return frozenset(
        token
        for variant in normalize_name_projection_variants(raw_name)
        for token in variant.split("_")
        if token
    )

def normalize(raw_name: str) -> str:
    return "_".join(semantic_identifier_token_projection_project(raw_name))


def normalized_name_variants(raw_name: str) -> tuple[str, ...]:
    """Return conservative normalized variants for names and semantic keys."""

    return normalize_name_projection_variants(raw_name)


def _class_reference_normalized_tokens(
    class_index: SemanticClassFamilyIndex,
    class_symbols: tuple[str, ...],
) -> frozenset[str]:
    tokens: set[str] = set()
    for class_symbol in class_symbols:
        indexed_class = class_index.class_for(class_symbol)
        if indexed_class is None:
            continue
        tokens.update(normalized_name_variants(indexed_class.simple_name))
    return frozenset(tokens)


class PresentationTokenNodeProjector(ABC, metaclass=AutoRegisterMeta):
    """Registered projection rule for one AST node family."""

    __registry_key__ = "projector_id"
    __key_extractor__ = staticmethod(class_name_registry_key)
    __skip_if_no_key__ = True

    node_type: ClassVar[type[ast.AST] | tuple[type[ast.AST], ...]]

    @classmethod
    def registered_projector_types(
        cls,
    ) -> tuple[type[PresentationTokenNodeProjector], ...]:
        return sorted_tuple(
            cls.__registry__.values(),
            key=lambda projector_type: projector_type.__name__,
        )

    @classmethod
    def projector_for_node(
        cls,
        node: ast.AST,
    ) -> type[PresentationTokenNodeProjector] | None:
        return cls.projector_for_node_type(type(node))

    @classmethod
    @lru_cache(maxsize=None)
    def projector_for_node_type(
        cls,
        node_type: type[ast.AST],
    ) -> type[PresentationTokenNodeProjector] | None:
        for projector_type in cls.registered_projector_types():
            if issubclass(node_type, projector_type.node_type):
                return projector_type
        return None

    @classmethod
    @abstractmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        """Project one supported AST node into normalized semantic tokens."""


class PresentationTokenProjection:
    """Project AST syntax into normalized presentation tokens."""

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        projector_type = PresentationTokenNodeProjector.projector_for_node(node)
        if projector_type is None:
            return ()
        return projector_type.tokens_for_node(node, role)

    @staticmethod
    def looks_like_semantic_literal(value: str) -> bool:
        stripped = value.strip()
        if stripped != value:
            return False
        return bool(_SEMANTIC_STRING_LITERAL_PATTERN.fullmatch(value))


class IterChildPresentationTokenProjectorMixin(ABC):
    """Project all child AST nodes with the inherited token role."""

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        if not isinstance(node, cls.node_type):
            raise TypeError(f"Expected {cls.node_type!r}, got {type(node)!r}")
        tokens: list[PresentationToken] = []
        for child in ast.iter_child_nodes(node):
            tokens.extend(PresentationTokenProjection.tokens_for_node(child, role))
        return tuple(tokens)


class ConstantPresentationTokenProjector(PresentationTokenNodeProjector):
    """Project semantic string constants."""

    node_type = ast.Constant

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        if not isinstance(node, ast.Constant):
            raise TypeError(f"Expected ast.Constant, got {type(node)!r}")
        if not isinstance(node.value, str):
            return ()
        if not PresentationTokenProjection.looks_like_semantic_literal(node.value):
            return ()
        return tuple(
            PresentationToken(
                value,
                PresentationTokenKind.STRING_LITERAL,
                role,
                written=node.value,
            )
            for value in normalized_name_variants(node.value)
        )


class NamePresentationTokenProjector(PresentationTokenNodeProjector):
    """Project identifier references."""

    node_type = ast.Name

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        if not isinstance(node, ast.Name):
            raise TypeError(f"Expected ast.Name, got {type(node)!r}")
        return tuple(
            PresentationToken(
                value, PresentationTokenKind.NAME_REFERENCE, role, written=node.id
            )
            for value in normalized_name_variants(node.id)
        )


class AttributePresentationTokenProjector(PresentationTokenNodeProjector):
    """Project attribute terminals and their immediate qualifier."""

    node_type = ast.Attribute

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        if not isinstance(node, ast.Attribute):
            raise TypeError(f"Expected ast.Attribute, got {type(node)!r}")
        chain = ExpressionReference.decoded(node).attribute_chain or ()
        if len(chain) >= 2:
            qualifier = chain[-2]
            tokens = [
                PresentationToken(
                    value,
                    PresentationTokenKind.QUALIFIED_ATTRIBUTE,
                    role,
                    written=chain[-1],
                    qualifier=qualifier,
                )
                for value in normalized_name_variants(chain[-1])
            ]
            if (
                role.admits_attribute_qualifier_reference
                and qualifier[:1].isupper()
                and any(ch.islower() for ch in qualifier)
            ):
                tokens.extend(
                    PresentationToken(
                        value,
                        PresentationTokenKind.NAME_REFERENCE,
                        role,
                        written=qualifier,
                    )
                    for value in normalized_name_variants(qualifier)
                )
            return tuple(tokens)
        return tuple(
            PresentationToken(
                value, PresentationTokenKind.NAME_REFERENCE, role, written=node.attr
            )
            for value in normalized_name_variants(node.attr)
        )


class DictPresentationTokenProjector(PresentationTokenNodeProjector):
    """Project dictionary keys and values into distinct token roles."""

    node_type = (ast.Dict,)

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls, role
        if not isinstance(node, ast.Dict):
            raise TypeError(f"Expected ast.Dict, got {type(node)!r}")
        tokens: list[PresentationToken] = []
        for key in node.keys:
            if key is not None:
                tokens.extend(
                    PresentationTokenProjection.tokens_for_node(
                        key, PresentationTokenRole.DICT_KEY
                    )
                )
        for value in node.values:
            tokens.extend(
                PresentationTokenProjection.tokens_for_node(
                    value, PresentationTokenRole.DICT_VALUE
                )
            )
        return tuple(tokens)


class SequencePresentationTokenProjector(PresentationTokenNodeProjector):
    """Project list, tuple, and set members."""

    node_type = ElementDisplay.members

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        if not isinstance(node, ast.List | ast.Tuple | ast.Set):
            raise TypeError(f"Expected sequence literal, got {type(node)!r}")
        tokens: list[PresentationToken] = []
        for item in node.elts:
            tokens.extend(PresentationTokenProjection.tokens_for_node(item, role))
        return tuple(tokens)


class StarredPresentationTokenProjector(PresentationTokenNodeProjector):
    """Preserve semantic tokens exposed through iterable unpacking."""

    node_type = ast.Starred

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        if not isinstance(node, ast.Starred):
            raise TypeError(f"Expected ast.Starred, got {type(node)!r}")
        return PresentationTokenProjection.tokens_for_node(node.value, role)


class CallPresentationTokenProjector(PresentationTokenNodeProjector):
    """Project call targets, positional arguments, and keyword arguments."""

    node_type = ast.Call

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls, role
        if not isinstance(node, ast.Call):
            raise TypeError(f"Expected ast.Call, got {type(node)!r}")
        tokens: list[PresentationToken] = []
        tokens.extend(
            PresentationTokenProjection.tokens_for_node(
                node.func, PresentationTokenRole.CALL_TARGET
            )
        )
        for arg in node.args:
            tokens.extend(
                PresentationTokenProjection.tokens_for_node(
                    arg, PresentationTokenRole.CALL_ARGUMENT
                )
            )
        for keyword in CallKeywords.of(node.keywords).entries:
            for name in keyword.names:
                tokens.extend(
                    PresentationToken(
                        value,
                        PresentationTokenKind.STRING_LITERAL,
                        PresentationTokenRole.CALL_KEYWORD_NAME,
                        written=name,
                    )
                    for value in normalized_name_variants(name)
                )
            tokens.extend(
                PresentationTokenProjection.tokens_for_node(
                    keyword.value, PresentationTokenRole.CALL_KEYWORD_VALUE
                )
            )
        return tuple(tokens)


class ComparePresentationTokenProjector(
    IterChildPresentationTokenProjectorMixin,
    PresentationTokenNodeProjector,
):
    """Project comparison operands."""

    node_type = ast.Compare


class BoolOpPresentationTokenProjector(
    IterChildPresentationTokenProjectorMixin,
    PresentationTokenNodeProjector,
):
    """Project boolean operands."""

    node_type = ast.BoolOp


class MatchValuePresentationTokenProjector(PresentationTokenNodeProjector):
    """Project value-pattern payloads."""

    node_type = ast.MatchValue

    @classmethod
    def tokens_for_node(
        cls,
        node: ast.AST,
        role: PresentationTokenRole,
    ) -> tuple[PresentationToken, ...]:
        del cls
        if not isinstance(node, ast.MatchValue):
            raise TypeError(f"Expected ast.MatchValue, got {type(node)!r}")
        return PresentationTokenProjection.tokens_for_node(node.value, role)


class MatchSequencePresentationTokenProjector(
    IterChildPresentationTokenProjectorMixin,
    PresentationTokenNodeProjector,
):
    """Project sequence-pattern payloads."""

    node_type = ast.MatchSequence


class MatchOrPresentationTokenProjector(
    IterChildPresentationTokenProjectorMixin,
    PresentationTokenNodeProjector,
):
    """Project alternative-pattern payloads."""

    node_type = ast.MatchOr


def constructions_for_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[PresentationAuthorityConstruction, ...]:
    return constructions_for_node(node)

def constructions_for_node(
    node: ast.AST,
) -> tuple[PresentationAuthorityConstruction, ...]:
    return _constructions_for_node(node, minimum_field_count=2)

def constructions_for_projection(
    node: ast.AST,
) -> tuple[PresentationAuthorityConstruction, ...]:
    return _constructions_for_node(node, minimum_field_count=1)

def _constructions_for_node(
    node: ast.AST,
    *,
    minimum_field_count: int,
) -> tuple[PresentationAuthorityConstruction, ...]:
    constructions: list[PresentationAuthorityConstruction] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        constructions.extend(
            _constructions_for_call(
                child,
                minimum_field_count=minimum_field_count,
            )
        )
    return sorted_tuple(
        frozenset(constructions),
        key=lambda item: (item.type_name, item.field_tokens),
    )

def constructions_for_call(
    node: ast.Call,
) -> tuple[PresentationAuthorityConstruction, ...]:
    return _constructions_for_call(node, minimum_field_count=2)

def _constructions_for_call(
    node: ast.Call,
    *,
    minimum_field_count: int,
) -> tuple[PresentationAuthorityConstruction, ...]:
    field_tokens = constructor_field_tokens(node)
    if len(field_tokens) < minimum_field_count:
        return ()
    type_names = construction_type_names(node)
    return tuple(
        PresentationAuthorityConstruction(
            type_name=type_name,
            field_tokens=field_tokens,
            call_target_parts=(
                ExpressionReference.decoded(node.func).attribute_chain or ()
            ),
        )
        for type_name in type_names
    )

def construction_type_names(node: ast.Call) -> tuple[str, ...]:
    chain = ExpressionReference.decoded(node.func).attribute_chain
    if not chain:
        return ()
    type_names = {chain[-1]}
    if len(chain) >= 2:
        type_names.add(chain[-2])
    return sorted_tuple(type_names)

def constructor_field_tokens(node: ast.Call) -> tuple[str, ...]:
    field_names = list(CallKeywords.of(node.keywords).names)
    field_names.extend(argument_field_name(argument) for argument in node.args)
    return sorted_tuple(
        variant
        for field_name in field_names
        if field_name is not None
        for variant in normalized_name_variants(field_name)
    )

def argument_field_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if chain:
            return chain[-1]
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and PresentationTokenProjection.looks_like_semantic_literal(node.value)
    ):
        return node.value
    return None


def _source_file_hash(path: Path) -> str:
    return hashlib.blake2s(
        PythonModuleInputs.current().read_bytes(path),
        digest_size=semantic_descent_graph_cache_schema.digest_size,
    ).hexdigest()


def _text_hash(value: str) -> str:
    return hashlib.blake2s(
        value.encode("utf-8"),
        digest_size=semantic_descent_graph_cache_schema.digest_size,
    ).hexdigest()
