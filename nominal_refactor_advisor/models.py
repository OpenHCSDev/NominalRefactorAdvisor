from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import hashlib
import keyword
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Callable, ClassVar, Self, TypedDict, TypeVar, Unpack, cast
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.json_reports import SemanticRecord as SemanticRecord, json_report_cached_property, json_report_field, json_report_property
from nominal_refactor_advisor.fresh_names import reserve_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relation_factorization import RelationFactorizationCertificate
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
_EvaluationT = TypeVar('_EvaluationT')
from nominal_refactor_advisor.source_location import SourceLocation, stable_source_location_id
from nominal_refactor_advisor.taxonomy import CERTIFIED, HIGH_CONFIDENCE, MEDIUM_CONFIDENCE, STRONG_HEURISTIC, CapabilityTag, CertificationLevel, ConfidenceLevel, ObservationTag
NominalDeclarationIdentity = declare_record('NominalDeclarationIdentity', [('module_name', 'str'), ('qualname', 'str')], _bases=(SemanticRecord,), order=True, namespace={'from_declaration': classmethod(lambda cls, declaration_type: cls(module_name=declaration_type.__module__, qualname=declaration_type.__qualname__))})
RequiredRelationIdentity = declare_member('RequiredRelationIdentity', (NominalDeclarationIdentity,))

class RequiredRelationDeclaration(ABC):
    @classmethod
    @abstractmethod
    def required_relation_pattern_id(cls) -> PatternId: raise NotImplementedError
    @classmethod
    def required_relation_identity(cls) -> RequiredRelationIdentity: return RequiredRelationIdentity.from_declaration(cls)

class SemanticFieldRole(StrEnum):
    mixin_name: str | None
    exact_field_names: frozenset[str]
    field_name_suffixes: tuple[str, ...]
    required_carrier_coordinate: bool
    carrier_naming_role: bool
    def __new__(cls, value: str, exact_field_names: tuple[str, ...], field_name_suffixes: tuple[str, ...], mixin_name: str | None=None, required_carrier_coordinate: bool=False, carrier_naming_role: bool=False) -> SemanticFieldRole:
        member = str.__new__(cls, value)
        member._value_ = value
        member.exact_field_names = frozenset(exact_field_names)
        member.field_name_suffixes = field_name_suffixes
        member.mixin_name = mixin_name
        member.required_carrier_coordinate = required_carrier_coordinate
        member.carrier_naming_role = carrier_naming_role
        return member
    SOURCE_PATH = ('source_path', (), ('_path',), 'SourcePathMixin', True)
    SOURCE_LINE = ('source_line', ('line', 'lineno'), ('_line',), 'SourceLineMixin', True)
    OWNER_SYMBOL = ('owner_symbol', ('symbol',), ('_symbol',))
    SUBJECT_NAME = ('subject_name', ('subject_name', 'class_name', 'function_name'), (), None, False, True)
    OBSERVED_NAME = ('observed_name', ('observed_name', 'method_name', 'builder_name', 'export_name'), (), None, False, True)
    NAME_PAYLOAD = ('name_payload', ('name',), ('_name',), 'PrimaryNameMixin', False, True)
    NAME_FAMILY = ('name_family', ('name_family',), ('_names',), 'NameFamilyMixin', False, True)
    def matches_field_name(self, field_name: str) -> bool: return field_name in self.exact_field_names or field_name.endswith(self.field_name_suffixes)
    @classmethod
    def for_field_name(cls, field_name: str) -> tuple[SemanticFieldRole, ...]: return tuple((role for role in cls if role.matches_field_name(field_name)))
    @classmethod
    def required_carrier_coordinates(cls) -> frozenset[SemanticFieldRole]: return frozenset((role for role in cls if role.required_carrier_coordinate))
    @classmethod
    def carrier_naming_roles(cls) -> frozenset[SemanticFieldRole]: return frozenset((role for role in cls if role.carrier_naming_role))
    @classmethod
    def mixin_roles(cls) -> tuple[SemanticFieldRole, ...]: return tuple((role for role in cls if role.mixin_name is not None))
    def require_mixin_name(self) -> str:
        if self.mixin_name is None: raise TypeError(f'Semantic role {self.value!r} does not own a mixin.')
        return self.mixin_name

class EnvironmentReadKind(StrEnum):
    GETENV = 'getenv'
    ENVIRON_GET = 'environ.get'
    ENVIRON_SUBSCRIPT = 'environ[...]'
    @property
    def os_member_name(self) -> str: return self.value.partition('.')[0].partition('[')[0]
    @property
    def method_name(self) -> str | None:
        _owner, separator, method_name = self.value.partition('.')
        return method_name if separator else None

@dataclass(frozen=True)
class ImpactDelta(SemanticRecord):
    lower_bound_removable_loc: int = 0
    upper_bound_removable_loc: int = 0
    loci_of_change_before: int = 0
    loci_of_change_after: int = 0
    repeated_mappings_centralized: int = 0
    dispatch_sites_eliminated: int = 0
    registration_sites_removed: int = 0
    shared_algorithm_sites_centralized: int = 0
    description_length_before: int = 0
    description_length_after: int = 0
    description_length_savings: int = 0
    def __add__(self, other: ImpactDelta) -> ImpactDelta:
        return ImpactDelta(lower_bound_removable_loc=self.lower_bound_removable_loc + other.lower_bound_removable_loc, upper_bound_removable_loc=self.upper_bound_removable_loc + other.upper_bound_removable_loc, loci_of_change_before=self.loci_of_change_before + other.loci_of_change_before, loci_of_change_after=self.loci_of_change_after + other.loci_of_change_after, repeated_mappings_centralized=self.repeated_mappings_centralized + other.repeated_mappings_centralized, dispatch_sites_eliminated=self.dispatch_sites_eliminated + other.dispatch_sites_eliminated, registration_sites_removed=self.registration_sites_removed + other.registration_sites_removed, shared_algorithm_sites_centralized=self.shared_algorithm_sites_centralized + other.shared_algorithm_sites_centralized, description_length_before=self.description_length_before + other.description_length_before, description_length_after=self.description_length_after + other.description_length_after, description_length_savings=self.description_length_savings + other.description_length_savings)
    @classmethod
    def from_repeated_mapping_family(cls, owner_count: int, repeated_component_count: int) -> ImpactDelta:
        return cls(lower_bound_removable_loc=(removable := max((owner_count - 1) * repeated_component_count, 0)), upper_bound_removable_loc=removable, loci_of_change_before=owner_count, loci_of_change_after=1, repeated_mappings_centralized=removable)

OutcomeEstimate = declare_record('OutcomeEstimate', _bases=(ImpactDelta,))

CheckoutPathField = declare_member('CheckoutPathField', (ABC,), moved=abstractmethod(lambda self, value, rebase: None))

OneCheckoutPath = declare_member('OneCheckoutPath', (CheckoutPathField,), moved=lambda self, value, rebase: rebase(str(value)))
CheckoutPaths = declare_member('CheckoutPaths', (CheckoutPathField,), moved=lambda self, value, rebase: tuple((rebase(path) for path in cast(tuple[str, ...], value))))

def _local_symbol_for_file(file_path: str, symbol: str) -> str:
    if not symbol or symbol == '<module>': return ''
    if (parts := [part for part in (file_path[:-3] if file_path.endswith('.py') else file_path).split('/') if part]) and parts[-1] == '__init__': parts = parts[:-1]
    for start in range(len(parts)):
        if symbol.startswith((prefix := ('.'.join(parts[start:]) + '.'))): return symbol[len(prefix):]
    return symbol

FindingMetrics = declare_member('FindingMetrics', (SemanticRecord,), shared_algorithm_sites=ConstantProperty[int](0), registration_sites=ConstantProperty[int](0), mapping_sites=ConstantProperty[int](0), dispatch_sites=ConstantProperty[int](0), impact_delta=property(lambda self: ImpactDelta()), plan_class_names=ConstantProperty[tuple[str, ...]](()), plan_field_names=ConstantProperty[tuple[str, ...]](()), plan_registry_name=ConstantProperty[str | None](None), plan_mapping_name=ConstantProperty[str | None](None), plan_source_name=ConstantProperty[str | None](None), plan_identity_field_names=ConstantProperty[tuple[str, ...]](()), plan_statement_count=ConstantProperty[int](0), plan_shared_statement_texts=ConstantProperty[tuple[str, ...]](()), plan_class_key_pairs=ConstantProperty[tuple[str, ...]](()), plan_dispatch_axis=ConstantProperty[str | None](None), plan_literal_cases=ConstantProperty[tuple[str, ...]](()), plan_field_execution_level=ConstantProperty[str | None](None), semantic_authority_name_candidates=lambda self: (), action_key_child_subject=lambda self: None, owner_pick_template_defaults=lambda self, authority_evidence: ('', '', []), with_checkout_paths=lambda self, rebase: replace(self, **moved) if (moved := {metric.name: metric.metadata[CheckoutPathField].moved(getattr(self, metric.name), rebase) for metric in fields(self) if CheckoutPathField in metric.metadata}) else self, semantic_fact_names=lambda self: (), picked_base=ConstantProperty(None), estimated_removable_loc=lambda self: 0 if (delta := self.impact_delta) is None else max(0, int(delta.upper_bound_removable_loc or delta.lower_bound_removable_loc or 0)), is_micro_split_candidate=lambda self: False, finding_identity=lambda self, summary, evidence: (summary, '|'.join(sorted((item.subject_key for item in evidence)))), diff_delta_key=lambda self, finding: finding.pattern_id.diff_delta_key(finding, finding.primary_evidence), relocated_diff_delta_key=lambda self, finding: None if (primary := finding.primary_evidence) is None else None if not (local_symbol := _local_symbol_for_file(primary.file_path, primary.symbol)) else (finding.detector_id, str(finding.pattern_id.value), finding.title, local_symbol), regressed_against=lambda self, base: False, has_fewer_sites_than=lambda self, head_site_count: False, product_factorization_bundles=lambda self: (), product_factorization_family_base=lambda self: '', base_pick_owner_name=lambda self, evidence: None, aggregate_site_count=lambda self: None, focus_diff_regression=lambda self, head_finding, base_finding, changed_files: head_finding, focus_diff_addition=lambda self, head_finding, changed_files: head_finding, has_fewer_sibling_steps_than=lambda self, head_overrider_count, head_step_count: False, missing_cycle_readers_for=lambda self, head_readers: (), has_fewer_consumer_locations_than=lambda self, head_count: False)

def _focused_addition_evidence(head_finding: RefactorFinding, changed_files: frozenset[str]) -> tuple[SourceLocation, ...]: return () if not changed_files else tuple((loc for loc in head_finding.evidence if loc.file_path in changed_files))

def _focused_regression_evidence(head_finding: RefactorFinding, base_finding: RefactorFinding, changed_files: frozenset[str]) -> tuple[SourceLocation, ...]:
    remaining_base = Counter(((loc.file_path, loc.symbol) for loc in base_finding.evidence))
    added: list[SourceLocation] = []
    for loc in head_finding.evidence:
        if remaining_base[(key := (loc.file_path, loc.symbol))] > 0: remaining_base[key] -= 1
        else: added.append(loc)
    return changed_added if (changed_added := tuple((loc for loc in added if not changed_files or loc.file_path in changed_files))) else tuple(added) if added else _focused_addition_evidence(head_finding, changed_files)

def _with_focused_diff_evidence(head_finding: RefactorFinding, focused: tuple[SourceLocation, ...], *, summary_prefix: str='') -> RefactorFinding:
    if not focused and (not summary_prefix): return head_finding
    focused_set = frozenset(focused)
    return replace(head_finding, evidence=(*focused, *(loc for loc in head_finding.evidence if loc not in focused_set)), summary=f'{summary_prefix}{head_finding.summary}' if summary_prefix else head_finding.summary)

@dataclass(frozen=True)
class SiblingOverrideStepMetrics(FindingMetrics):
    declaring_symbol: str
    method_name: str
    overrider_count: int
    step_count: int
    def finding_identity(self, summary: str, evidence: tuple[SourceLocation, ...]) -> tuple[str, ...]: return (f'declaring={self.declaring_symbol}.{self.method_name}',)
    def estimated_removable_loc(self) -> int: return base_loc if (base_loc := super().estimated_removable_loc()) > 0 else (self.overrider_count - 1) * self.step_count * 2 if self.overrider_count >= 2 and self.step_count >= 1 else 0
    def is_micro_split_candidate(self) -> bool: return self.overrider_count <= 2 and self.step_count <= 1
    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]: return (finding.detector_id, str(finding.pattern_id.value), finding.title, f'declaring={self.declaring_symbol}.{self.method_name}')
    def regressed_against(self, base: FindingMetrics) -> bool: return base.has_fewer_sibling_steps_than(self.overrider_count, self.step_count)
    def focus_diff_regression(self, head_finding: RefactorFinding, base_finding: RefactorFinding, changed_files: frozenset[str]) -> RefactorFinding: return _with_focused_diff_evidence(head_finding, _focused_regression_evidence(head_finding, base_finding, changed_files))
    def focus_diff_addition(self, head_finding: RefactorFinding, changed_files: frozenset[str]) -> RefactorFinding: return _with_focused_diff_evidence(head_finding, _focused_addition_evidence(head_finding, changed_files))
    def has_fewer_sibling_steps_than(self, head_overrider_count: int, head_step_count: int) -> bool: return self.overrider_count < head_overrider_count or self.step_count < head_step_count

class AggregateDiffDeltaMixin(ABC):
    @abstractmethod
    def aggregate_identity_key(self) -> str: """Stable key identifying this aggregate across site insertions and deletions."""
    @abstractmethod
    def aggregate_site_count(self) -> int | None: """Current site count for regression comparison."""
    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]: return (finding.detector_id, str(finding.pattern_id.value), finding.title, self.aggregate_identity_key())
    def relocated_diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...] | None: return self.diff_delta_key(finding)
    def regressed_against(self, base: FindingMetrics) -> bool: return (count := self.aggregate_site_count()) is not None and base.has_fewer_sites_than(count)
    def has_fewer_sites_than(self, head_site_count: int) -> bool: return (count := self.aggregate_site_count()) is not None and count < head_site_count

@dataclass(frozen=True)
class AggregateSiteCountMetrics(AggregateDiffDeltaMixin, FindingMetrics):
    site_count: int
    def finding_identity(self, summary: str, evidence: tuple[SourceLocation, ...]) -> tuple[str, ...]: return (self.aggregate_identity_key(),)
    def aggregate_site_count(self) -> int | None: return self.site_count
    def focus_diff_regression(self, head_finding: RefactorFinding, base_finding: RefactorFinding, changed_files: frozenset[str]) -> RefactorFinding:
        focused = _focused_regression_evidence(head_finding, base_finding, changed_files)
        base_count = base_finding.metrics.aggregate_site_count()
        return _with_focused_diff_evidence(head_finding, focused, summary_prefix=f'[+{self.site_count - base_count} site(s) in diff: {base_count} -> {self.site_count}] ' if base_count is not None and self.site_count > base_count else '')
    def focus_diff_addition(self, head_finding: RefactorFinding, changed_files: frozenset[str]) -> RefactorFinding:
        return _with_focused_diff_evidence(head_finding, (focused := _focused_addition_evidence(head_finding, changed_files)), summary_prefix=f'[+{len(focused)} site(s) in changed file(s); {self.site_count} repo-wide] ' if focused and len(focused) < self.site_count else '')

ForeignTypeSwitchMetrics = declare_record('ForeignTypeSwitchMetrics', [('foreign_owner', 'str'), ('module_count', 'int')], _bases=(AggregateSiteCountMetrics,), namespace={'aggregate_identity_key': lambda self: f'foreign_owner={self.foreign_owner}'})
RepeatedModuleExpressionMetrics = declare_record('RepeatedModuleExpressionMetrics', [('expression_key', 'str'), ('module_count', 'int')], _bases=(AggregateSiteCountMetrics,), namespace={'aggregate_identity_key': lambda self: f'expression={self.expression_key}'})
SemanticMirrorMetricRelation = declare_record('SemanticMirrorMetricRelation', [('fact_names', 'tuple[str, ...]'), ('projection_name', 'str'), ('authority_name', 'str'), ('identity_field_names', 'tuple[str, ...]'), ('class_key_pairs', 'tuple[str, ...]')])
BehaviorFindingMetrics = declare_member('BehaviorFindingMetrics', (FindingMetrics,))
EmptyFindingMetrics = declare_record('EmptyFindingMetrics', _bases=(FindingMetrics,))
DeclarationReferenceMetrics = declare_record('DeclarationReferenceMetrics', _bases=(FindingMetrics,), namespace={'carried_rewrites': property(lambda self: ()), 'uncarried_evaluation': lambda self, *, reject, cover: reject('every site of this finding needs a change before it can take the reference where it stands', (NeededInput.SOURCE_CHANGE,))})

StoppedReferenceRewrites = declare_record('StoppedReferenceRewrites', [('site_kinds', 'tuple[str, ...]')], _bases=(DeclarationReferenceMetrics,), namespace={'uncarried_evaluation': lambda self, *, reject, cover: reject("reading a family member's spelling as text (`flattened`) needs callers to pass the member directly instead of flattening it", (NeededInput.SOURCE_CHANGE,)) if self.site_kinds == ('flattened',) else reject(f"every site of this finding ({', '.join(self.site_kinds)}) needs a change before it can take the reference where it stands", (NeededInput.SOURCE_CHANGE,))})

CarriedReferenceRewrites = declare_record('CarriedReferenceRewrites', [('rewrites', 'tuple[tuple[str, tuple[str, ...]], ...]')], _bases=(DeclarationReferenceMetrics,), namespace={'carried_rewrites': AliasProperty[tuple[tuple[str, tuple[str, ...]], ...]]('rewrites')})
CoveredReferenceRewrites = declare_record('CoveredReferenceRewrites', [('carriers', 'tuple[tuple[str, str], ...]')], _bases=(DeclarationReferenceMetrics,), namespace={'uncarried_evaluation': lambda self, *, reject, cover: cover(', '.join((f'the {kind} rewrite carried at {where}' for kind, where in self.carriers)))})
PackageDestinationMetrics = declare_record('PackageDestinationMetrics', [('destination_path', 'str', field(metadata={CheckoutPathField: OneCheckoutPath()})), ('cluster_paths', 'tuple[str, ...]', field(metadata={CheckoutPathField: CheckoutPaths()})), ('cluster_destination_paths', 'tuple[str, ...]', field(metadata={CheckoutPathField: CheckoutPaths()})), ('cluster_merge_source_paths', 'tuple[str, ...]', field(default=(), metadata={CheckoutPathField: CheckoutPaths()}))], _bases=(FindingMetrics,))
ForwardingFacadeMetrics = declare_record('ForwardingFacadeMetrics', [('forwarded_member_count', 'int')], _bases=(FindingMetrics,), namespace={'impact_delta': property(lambda self: ImpactDelta(lower_bound_removable_loc=(count := self.forwarded_member_count), upper_bound_removable_loc=2 * count, loci_of_change_before=count, loci_of_change_after=0))})

@dataclass(frozen=True)
class RepeatedMethodMetrics(BehaviorFindingMetrics):
    duplicate_site_count: int
    statement_count: int
    class_count: int
    method_symbols: tuple[str, ...] = ()
    shared_statement_texts: tuple[str, ...] = ()
    @classmethod
    def from_duplicate_family(cls, *, duplicate_site_count: int, statement_count: int, class_count: int, method_symbols: tuple[str, ...], shared_statement_texts: tuple[str, ...]=()) -> RepeatedMethodMetrics:
        return cls(duplicate_site_count=duplicate_site_count, statement_count=statement_count, class_count=class_count, method_symbols=method_symbols, shared_statement_texts=shared_statement_texts)
    shared_algorithm_sites: ClassVar[AliasProperty[int]] = AliasProperty('duplicate_site_count')
    @property
    def impact_delta(self) -> ImpactDelta:
        lower_bound = max((self.duplicate_site_count - 1) * max(self.statement_count - 2, 0), 0)
        return ImpactDelta(lower_bound_removable_loc=lower_bound, upper_bound_removable_loc=max((self.duplicate_site_count - 1) * self.statement_count, lower_bound), loci_of_change_before=self.duplicate_site_count, loci_of_change_after=1, shared_algorithm_sites_centralized=max(self.duplicate_site_count - 1, 0))
    plan_statement_count: ClassVar[AliasProperty[int]] = AliasProperty('statement_count')
    plan_shared_statement_texts: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty('shared_statement_texts')
    @property
    def plan_class_names(self) -> tuple[str, ...]: return tuple([symbol.split('.', 1)[0] for symbol in self.method_symbols if '.' in symbol])
    def semantic_fact_names(self) -> tuple[str, ...]: return self.plan_class_names

@dataclass(frozen=True)
class EnvironmentBooleanDriftMetrics(BehaviorFindingMetrics):
    environment_key: str
    proven_authority_need: ClassVar[NeededInput]
    @abstractmethod
    def recipe_rejection_reason(self, authority_symbol: str | None) -> str: raise NotImplementedError

LocalEnvironmentBooleanParserMetrics = declare_record('LocalEnvironmentBooleanParserMetrics', [('read_kind', 'EnvironmentReadKind'), ('token_values', 'tuple[str, ...]'), ('matched_decision', 'bool'), ('absent_decision', 'bool | None'), ('absent_source', 'str | None')], _bases=(EnvironmentBooleanDriftMetrics,), namespace={'proven_authority_need': NeededInput.PROOF, 'recipe_rejection_reason': lambda self, authority_symbol: 'local environment parser has no source-proven declared authority' if authority_symbol is None else f'candidate authority {authority_symbol!r} is shape-correlated, but its token and absent-state semantics are not proven equivalent'})
FixedKeyEnvironmentAuthorityWrapperMetrics = declare_record('FixedKeyEnvironmentAuthorityWrapperMetrics', _bases=(EnvironmentBooleanDriftMetrics,), namespace={'proven_authority_need': NeededInput.OPERATION, 'recipe_rejection_reason': lambda self, authority_symbol: 'fixed-key wrapper has no source-proven declared authority' if authority_symbol is None else f'removing the fixed-key wrapper around {authority_symbol!r} requires complete call and import reference closure'})
HierarchyCandidateMetrics = declare_record('HierarchyCandidateMetrics', [('duplicate_group_count', 'int'), ('class_count', 'int')], _bases=(BehaviorFindingMetrics,), namespace={'shared_algorithm_sites': AliasProperty[int]('duplicate_group_count')})
WitnessCarrierMetrics = declare_record('WitnessCarrierMetrics', [('class_count', 'int'), ('shared_role_count', 'int'), ('class_names', 'tuple[str, ...]'), ('shared_role_names', 'tuple[str, ...]'), ('plan_field_names', 'ClassVar[AliasProperty[tuple[str, ...]]]', AliasProperty('shared_role_names')), ('plan_class_names', 'ClassVar[AliasProperty[tuple[str, ...]]]', AliasProperty('class_names'))], _bases=(BehaviorFindingMetrics,), namespace={'impact_delta': property(lambda self: ImpactDelta.from_repeated_mapping_family(self.class_count, self.shared_role_count)), 'semantic_fact_names': lambda self: self.shared_role_names})

@dataclass(frozen=True)
class MappingMetrics(FindingMetrics):
    mapping_site_count: int
    field_count: int
    mapping_name: str | None = None
    field_names: tuple[str, ...] = ()
    source_name: str | None = None
    identity_field_names: tuple[str, ...] = ()
    @classmethod
    def from_field_names(cls, *, mapping_site_count: int, field_names: tuple[str, ...], mapping_name: str | None=None, source_name: str | None=None, identity_field_names: tuple[str, ...]=()) -> Self:
        return cls(mapping_site_count=mapping_site_count, field_count=len(field_names), mapping_name=mapping_name, field_names=field_names, source_name=source_name, identity_field_names=identity_field_names)
    mapping_sites: ClassVar[AliasProperty[int]] = AliasProperty('mapping_site_count')
    @property
    def impact_delta(self) -> ImpactDelta:
        lower_bound = max((self.mapping_site_count - 1) * max(self.field_count - 1, 0), 0)
        return ImpactDelta(lower_bound_removable_loc=lower_bound, upper_bound_removable_loc=max((self.mapping_site_count - 1) * self.field_count, lower_bound), loci_of_change_before=self.mapping_site_count, loci_of_change_after=1, repeated_mappings_centralized=max((self.mapping_site_count - 1) * self.field_count, 0))
    plan_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty('field_names')
    plan_mapping_name: ClassVar[AliasProperty[str | None]] = AliasProperty('mapping_name')
    plan_source_name: ClassVar[AliasProperty[str | None]] = AliasProperty('source_name')
    plan_identity_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty('identity_field_names')
    def semantic_authority_name_candidates(self) -> tuple[str | None, ...]: return (self.source_name, self.mapping_name)
    def semantic_fact_names(self) -> tuple[str, ...]: return self.field_names or self.identity_field_names

ConstructorOwnedMappingMetrics = declare_record('ConstructorOwnedMappingMetrics', _bases=(AggregateDiffDeltaMixin, MappingMetrics), namespace={'semantic_authority_name_candidates': lambda self: (self.mapping_name,), 'aggregate_identity_key': lambda self: f"{self.mapping_name or ''}|{','.join(self.field_names)}", 'aggregate_site_count': lambda self: self.mapping_site_count})

@dataclass(frozen=True)
class ConsumerMethodPick(SemanticRecord):
    line: int
    name: str
    judgement: str
    symbol: str | None = None
    @classmethod
    def from_wire_mapping(cls, raw: Mapping[str, object]) -> ConsumerMethodPick:
        symbol = raw.get('symbol')
        return cls(line=int(str(raw['line'])), name=str(raw['name']), judgement=str(raw['judgement']), symbol=None if symbol is None else str(symbol))

@dataclass(frozen=True)
class ProductAxisPick(SemanticRecord):
    members: tuple[str, ...]
    name: str
    judgement: str
    home_module: str | None = None
    @classmethod
    def from_wire_mapping(cls, raw: Mapping[str, object]) -> ProductAxisPick:
        raw_members = raw["members"]
        home_module = raw.get("home_module")
        return cls(
            members=tuple(str(member) for member in raw_members),  # type: ignore[attr-defined]
            name=str(raw["name"]),
            judgement=str(raw["judgement"]),
            home_module=None if home_module is None else str(home_module),
        )

BasePickExtensions = declare_record('BasePickExtensions', [('hoisted_name', 'str | None', None), ('hoisted_judgement', 'str | None', None), ('consumer_methods', 'tuple[ConsumerMethodPick, ...]', ()), ('product_axes', 'tuple[ProductAxisPick, ...]', ())], kw_only=True)
DeclaredBasePick = declare_record('DeclaredBasePick', [('name', 'str'), ('judgement', 'str')], _bases=(BasePickExtensions, SemanticRecord), namespace={'dispatch_method_selection': lambda self, probe_existing: (self.name, self.judgement), 'explicit_product_axes': lambda self: self.product_axes})
DefaultSynthesizedBasePick = declare_record('DefaultSynthesizedBasePick', _bases=(DeclaredBasePick,), namespace={'dispatch_method_selection': lambda self, probe_existing: (existing[0], None) if (existing := probe_existing()) else (self.name, self.judgement), 'explicit_product_axes': lambda self: ()})

def _default_pascal_name(raw: str, fallback: str='Shared') -> str:
    if not (tokens := [tok for tok in re.split('[^0-9A-Za-z]+', raw) if tok]): return fallback
    if not (candidate := ''.join((tok[0].upper() + tok[1:] for tok in tokens))) or not candidate[0].isalpha(): candidate = f'{fallback}{candidate}'
    if keyword.iskeyword(candidate): candidate = f'{candidate}Type'
    return candidate

def _default_snake_name(raw: str, fallback: str='handle') -> str:
    if not (cleaned := re.sub('[^0-9A-Za-z]+', '_', re.sub('([a-z0-9])([A-Z])', '\\1_\\2', raw)).strip('_').lower()) or not cleaned[0].isalpha(): cleaned = f'{fallback}_{cleaned}' if cleaned else fallback
    if keyword.iskeyword(cleaned): cleaned = f'{cleaned}_value'
    return cleaned

def _clean_pick_docstring(text: str) -> str: return ' '.join(text.replace('"', '').replace("'", '').split()) or 'Nominal shared declaration.'
DefaultBasePickSpec = declare_record('DefaultBasePickSpec', [('owner', 'str'), ('name', 'str'), ('judgement', 'str')], _bases=(BasePickExtensions,))

@dataclass(frozen=True)
class DeclaredBasePickMetrics(FindingMetrics):
    base_pick: DeclaredBasePick | None = field(default=None, kw_only=True)
    picked_base = AliasProperty[DeclaredBasePick | None]('base_pick')
    def with_base_pick(self, pick: DeclaredBasePick) -> Self: return replace(self, base_pick=pick)
    def base_pick_owner_name(self, authority_evidence: SourceLocation | None) -> str | None: return None if authority_evidence is None else authority_evidence.symbol
    def owner_pick_template_defaults(self, authority_evidence: SourceLocation | None) -> tuple[str, str, list[dict[str, object]]]: return (self.base_pick_owner_name(authority_evidence) or '', '', [])
    def base_pick_owner_label(self) -> str: return 'declaring family'
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        if not (owner := self.base_pick_owner_name(authority_evidence)): return None
        short = owner.rpartition('.')[2]
        return None if (name := reserve_fresh_declaration_name(f"{_default_pascal_name(short, 'Shared')}Subset", used_names)) is None else DefaultBasePickSpec(owner=owner, name=name, judgement=_clean_pick_docstring(f'Shared subset base beneath {short}.'))

@dataclass(frozen=True)
class SiblingOverrideMetrics(DeclaredBasePickMetrics):
    member_name: str
    declaring_qualname: str
    declaring_symbol: str
    sibling_count: int
    parent_qualname: str | None = None
    def base_pick_owner_name(self, authority_evidence: SourceLocation | None) -> str | None: return self.declaring_qualname
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        base_short = (self.parent_qualname or self.declaring_qualname).rpartition('.')[2]
        member_pascal = _default_pascal_name(self.member_name, 'Shared')
        base_pascal = _default_pascal_name(base_short, 'Base')
        name = reserve_fresh_declaration_name(f'Shared{base_pascal}' if member_pascal.lower() in base_pascal.lower() else f'{member_pascal}{base_pascal}', used_names)
        return None if name is None else DefaultBasePickSpec(owner=self.declaring_qualname, name=name, judgement=_clean_pick_docstring(f'Shared {self.member_name} override beneath {base_short}.'))

@dataclass(frozen=True)
class HiddenImportCycleMetrics(DeclaredBasePickMetrics):
    hub: str
    readers: tuple[str, ...] = ()
    def finding_identity(self, summary: str, evidence: tuple[SourceLocation, ...]) -> tuple[str, ...]: return (self.hub, *self.readers)
    def missing_cycle_readers_for(self, head_readers: tuple[str, ...]) -> tuple[str, ...]: return tuple((reader for reader in head_readers if reader not in self.readers))
    def regressed_against(self, base: FindingMetrics) -> bool: return bool(base.missing_cycle_readers_for(self.readers))
    def focus_diff_regression(self, head_finding: RefactorFinding, base_finding: RefactorFinding, changed_files: frozenset[str]) -> RefactorFinding:
        return head_finding if not (added := base_finding.metrics.missing_cycle_readers_for(self.readers)) else replace(head_finding, summary=f"{f'[+{len(added)} reader(s) in diff: ' + ', '.join((f'`{reader}`' for reader in added)) + '] '}{head_finding.summary}")
    def base_pick_owner_name(self, authority_evidence: SourceLocation | None) -> str | None: return self.hub
    def base_pick_owner_label(self) -> str: return 'cycle hub'
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        short = self.hub.rpartition('.')[2]
        return None if (name := reserve_fresh_declaration_name(f"{_default_pascal_name(short, 'Hub')}Contract", used_names)) is None else DefaultBasePickSpec(owner=self.hub, name=name, judgement=_clean_pick_docstring(f'Contract base for {short}.'))

ConsumerBasePickMetrics = declare_member('ConsumerBasePickMetrics', (DeclaredBasePickMetrics,), _annotations={'consumer_symbol': 'str'}, base_pick_owner_name=lambda self, authority_evidence: self.consumer_symbol, base_pick_owner_label=lambda self: 'consumer')
FunctionBasePickMetrics = declare_member('FunctionBasePickMetrics', (DeclaredBasePickMetrics,), _annotations={'function_symbol': 'str'}, base_pick_owner_name=lambda self, authority_evidence: self.function_symbol, base_pick_owner_label=lambda self: 'function')

@dataclass(frozen=True)
class OwnTypeTestMetrics(ConsumerBasePickMetrics):
    consumer_symbol: str
    test_line: int
    tested_symbols: tuple[str, ...] = ()
    def action_key_child_subject(self) -> str | None: return f"line:{self.test_line}:{','.join(self.tested_symbols)}" if self.tested_symbols else f'line:{self.test_line}'
    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        return (finding.detector_id, str(finding.pattern_id.value), '' if (primary := finding.primary_evidence) is None else primary.file_path, '' if primary is None else primary.symbol, *sorted(self.tested_symbols)) if self.tested_symbols else super().diff_delta_key(finding)
    def relocated_diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...] | None: return (finding.detector_id, str(finding.pattern_id.value), *sorted(self.tested_symbols)) if self.tested_symbols else super().relocated_diff_delta_key(finding)
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        prefix, _, short = self.consumer_symbol.rpartition('.')
        snake = _default_snake_name(short, 'dispatch')
        preferred = snake if snake.startswith('handle_') else f'handle_{snake}'
        owner_short = prefix.rpartition('.')[2]
        name = reserve_fresh_declaration_name(preferred, used_names, alternatives=(f"{preferred}_for_{_default_snake_name(owner_short, 'owner')}",) if owner_short else ())
        return None if name is None else DefaultBasePickSpec(owner=self.consumer_symbol, name=name, judgement=_clean_pick_docstring(f'Dispatch behavior for {short}.'))

SilentExceptionFallbackMetrics = declare_record('SilentExceptionFallbackMetrics', [('handler_signature', 'str')], _bases=(FindingMetrics,), namespace={'diff_delta_key': lambda self, finding: (finding.detector_id, str(finding.pattern_id.value), '' if (primary := finding.primary_evidence) is None else primary.file_path, '' if primary is None else primary.symbol, self.handler_signature), 'relocated_diff_delta_key': lambda self, finding: (finding.detector_id, str(finding.pattern_id.value), self.handler_signature)})
ConsumerLocationRegressionMixin = declare_member('ConsumerLocationRegressionMixin', (FindingMetrics,), _annotations={'consumer_locations': 'tuple[SourceLocation, ...]'}, has_fewer_consumer_locations_than=lambda self, head_count: len(self.consumer_locations) < head_count, regressed_against=lambda self, base: base.has_fewer_consumer_locations_than(len(self.consumer_locations)))

@dataclass(frozen=True)
class ConstantSubtypeAnswerMetrics(ConsumerLocationRegressionMixin, ConsumerBasePickMetrics):
    member_name: str
    declaring_family: str
    consumer_symbol: str
    consumer_locations: tuple[SourceLocation, ...] = ()
    def relocated_diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...] | None: return None if (base_key := super().relocated_diff_delta_key(finding)) is None else (*base_key, self.member_name)
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        member_snake = _default_snake_name(self.member_name, 'answer')
        if len(self.consumer_locations) > 1:
            reserved_methods: list[ConsumerMethodPick] = []
            for loc in self.consumer_locations:
                if (method_name := reserve_fresh_declaration_name(f"for_{member_snake}_{_default_snake_name(loc.symbol.rpartition('.')[2], 'case')}", used_names)) is None: return None
                reserved_methods.append(ConsumerMethodPick(line=loc.line, name=method_name, judgement=_clean_pick_docstring(f'Answer {self.member_name} branch for {loc.symbol}.'), symbol=loc.symbol))
            return DefaultBasePickSpec(owner=self.consumer_symbol, name=(methods := tuple(reserved_methods))[0].name, judgement=methods[0].judgement, consumer_methods=methods)
        name = reserve_fresh_declaration_name(f'answer_{member_snake}', used_names, alternatives=(f"answer_{member_snake}_for_{_default_snake_name(self.consumer_symbol.rpartition('.')[2], 'case')}",))
        return None if name is None else DefaultBasePickSpec(owner=self.consumer_symbol, name=name, judgement=_clean_pick_docstring(f'Answer {self.member_name} branch on {self.declaring_family}.'))

@dataclass(frozen=True)
class OwnStateBranchAnswerMetrics(ConsumerLocationRegressionMixin, DeclaredBasePickMetrics):
    record_symbol: str
    record_qualname: str
    member_name: str
    accessed_as: str
    consumer_locations: tuple[SourceLocation, ...] = ()
    def base_pick_owner_name(self, authority_evidence: SourceLocation | None) -> str | None: return f'{self.record_qualname}.{self.member_name}'
    def base_pick_owner_label(self) -> str: return 'own-state predicate'
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        rec_short = self.record_qualname.rpartition('.')[2]
        pred_pascal = _default_pascal_name(self.member_name, 'Active')
        pred_snake = _default_snake_name(self.member_name, 'state')
        subtype_name = reserve_fresh_declaration_name(f"{pred_pascal}{_default_pascal_name(rec_short, 'Record')}", used_names)
        method_name = reserve_fresh_declaration_name(f'when_{pred_snake}', used_names, alternatives=(f"when_{_default_snake_name(rec_short, 'record')}_{pred_snake}",))
        return None if subtype_name is None or method_name is None else DefaultBasePickSpec(owner=f'{self.record_qualname}.{self.member_name}', name=subtype_name, judgement=_clean_pick_docstring(f'{rec_short} subtype where {self.member_name} holds.'), hoisted_name=method_name, hoisted_judgement=_clean_pick_docstring(f'Handle {self.member_name} branch on {rec_short}.'))

@dataclass(frozen=True)
class ForeignAbsenceProbeMetrics(ConsumerBasePickMetrics):
    consumer_symbol: str
    subject_source: str
    probe_lines: tuple[int, ...]
    owner_symbol: str | None = None
    def action_key_child_subject(self) -> str | None:
        lines = ','.join((str(line) for line in self.probe_lines))
        return f'{self.subject_source}@{lines}' if self.subject_source and lines else f'lines:{lines}' if lines else self.subject_source or None
    def relocated_diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...] | None: return None if (base_key := super().relocated_diff_delta_key(finding)) is None else (*base_key, self.subject_source)
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        method_name = reserve_fresh_declaration_name(f"for_{_default_snake_name(self.subject_source.rpartition('.')[2] or self.subject_source, 'field')}_{_default_snake_name(self.consumer_symbol.rpartition('.')[2], 'use')}", used_names)
        return None if method_name is None else DefaultBasePickSpec(owner=self.consumer_symbol, name=method_name, judgement=_clean_pick_docstring(f'Handle {self.subject_source} presence for {self.consumer_symbol}.'))

@dataclass(frozen=True)
class ThreadedAbsenceMetrics(FunctionBasePickMetrics):
    function_symbol: str
    parameter_name: str
    probe_lines: tuple[int, ...]
    def action_key_child_subject(self) -> str | None: return f'{self.parameter_name}@{lines}' if (lines := ','.join((str(line) for line in self.probe_lines))) else self.parameter_name
    def relocated_diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...] | None: return None if (base_key := super().relocated_diff_delta_key(finding)) is None else (*base_key, self.parameter_name)
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None: return None

@dataclass(frozen=True)
class ZeroOneTupleMetrics(FunctionBasePickMetrics):
    function_symbol: str
    def default_base_pick_spec(self, authority_evidence: SourceLocation | None, used_names: set[str]) -> DefaultBasePickSpec | None:
        fn_short = self.function_symbol.rpartition('.')[2]
        family_name = reserve_fresh_declaration_name(f"{_default_pascal_name(fn_short, 'Present')}Result", used_names)
        method_name = reserve_fresh_declaration_name(f"with_{_default_snake_name(fn_short, 'result')}", used_names)
        return None if family_name is None or method_name is None else DefaultBasePickSpec(owner=self.function_symbol, name=family_name, judgement=_clean_pick_docstring(f'Presence family returned by {self.function_symbol}.'), hoisted_name=method_name, hoisted_judgement=_clean_pick_docstring(f'Handle result of {self.function_symbol}.'))

@dataclass(frozen=True)
class RegistrationMetrics(DeclaredBasePickMetrics):
    registration_site_count: int
    registry_name: str | None = None
    class_names: tuple[str, ...] = ()
    class_key_pairs: tuple[str, ...] = ()
    @classmethod
    def from_class_names(cls, *, registration_site_count: int, class_names: tuple[str, ...], registry_name: str | None=None, class_key_pairs: tuple[str, ...]=()) -> Self: return cls(registration_site_count=registration_site_count, registry_name=registry_name, class_names=class_names, class_key_pairs=class_key_pairs)
    registration_sites = AliasProperty[int]('registration_site_count')
    @property
    def impact_delta(self) -> ImpactDelta:
        lower_bound = max(self.registration_site_count - 1, 0)
        return ImpactDelta(lower_bound_removable_loc=lower_bound, upper_bound_removable_loc=max(self.registration_site_count, lower_bound), loci_of_change_before=self.registration_site_count, loci_of_change_after=1, registration_sites_removed=self.registration_site_count)
    plan_class_names = AliasProperty[tuple[str, ...]]('class_names')
    plan_registry_name = AliasProperty[str | None]('registry_name')
    plan_field_names = AliasProperty[tuple[str, ...]]('class_key_pairs')
    plan_class_key_pairs = AliasProperty[tuple[str, ...]]('class_key_pairs')
    def semantic_authority_name_candidates(self) -> tuple[str | None, ...]: return (self.registry_name,)
    def semantic_fact_names(self) -> tuple[str, ...]: return self.class_names or tuple((class_key_pair.split('=', 1)[0] for class_key_pair in self.class_key_pairs))

SentinelSimulationMetrics = declare_record('SentinelSimulationMetrics', [('class_count', 'int'), ('branch_site_count', 'int')], _bases=(FindingMetrics,))

class CountedDispatchMetrics(FindingMetrics, metaclass=AutoRegisterMeta):
    __registry_key__ = 'count_field_name'
    __skip_if_no_key__ = True
    count_field_name: ClassVar[str]
    @property
    @abstractmethod
    def count_value(self) -> int: raise NotImplementedError
    dispatch_sites = AliasProperty[int]('count_value')
    @property
    def impact_delta(self) -> ImpactDelta:
        count = self.count_value
        return ImpactDelta(lower_bound_removable_loc=(lower_bound := max(count - 1, 0)), upper_bound_removable_loc=max(count, lower_bound), loci_of_change_before=count, loci_of_change_after=1, dispatch_sites_eliminated=count)
    def semantic_fact_names(self) -> tuple[str, ...]: return self.plan_literal_cases

BranchCountMetrics = declare_record('BranchCountMetrics', [('count_field_name', 'ClassVar[str]', 'branch_site_count'), ('branch_site_count', 'int'), ('dispatch_axis', 'str | None', None), ('literal_cases', 'tuple[str, ...]', ()), ('plan_dispatch_axis', 'ClassVar[AliasProperty[str | None]]', AliasProperty('dispatch_axis')), ('plan_literal_cases', 'ClassVar[AliasProperty[tuple[str, ...]]]', AliasProperty('literal_cases'))], _bases=(CountedDispatchMetrics,), namespace={'count_value': AliasProperty[int]('branch_site_count')})
ResolutionAxisMetrics = declare_record('ResolutionAxisMetrics', [('resolution_axis_count', 'int')], _bases=(FindingMetrics,))
ProbeCountMetrics = declare_record('ProbeCountMetrics', [('count_field_name', 'ClassVar[str]', 'probe_site_count'), ('probe_site_count', 'int')], _bases=(CountedDispatchMetrics,), namespace={'count_value': AliasProperty[int]('probe_site_count')})
DispatchCountMetrics = declare_record('DispatchCountMetrics', [('count_field_name', 'ClassVar[str]', 'dispatch_site_count'), ('dispatch_site_count', 'int'), ('dispatch_axis', 'str | None', None), ('literal_cases', 'tuple[str, ...]', ()), ('count_value', 'ClassVar[AliasProperty[int]]', AliasProperty('dispatch_site_count')), ('plan_dispatch_axis', 'ClassVar[AliasProperty[str | None]]', AliasProperty('dispatch_axis')), ('plan_literal_cases', 'ClassVar[AliasProperty[tuple[str, ...]]]', AliasProperty('literal_cases'))], _bases=(CountedDispatchMetrics,), namespace={'from_literal_family': classmethod(lambda cls, dispatch_axis, literal_cases: cls(dispatch_site_count=len(literal_cases), dispatch_axis=dispatch_axis, literal_cases=literal_cases))})

@dataclass(frozen=True)
class OrchestrationMetrics(BehaviorFindingMetrics):
    call_site_count: int
    function_line_count: int
    branch_site_count: int
    parameter_count: int
    callee_family_count: int
    shared_algorithm_sites: ClassVar[AliasProperty[int]] = AliasProperty('branch_site_count')
    @property
    def impact_delta(self) -> ImpactDelta:
        removable = max(self.function_line_count // 2, 0)
        return ImpactDelta(lower_bound_removable_loc=removable, upper_bound_removable_loc=max(self.function_line_count - 1, removable), loci_of_change_before=1, loci_of_change_after=max(self.callee_family_count, 2), shared_algorithm_sites_centralized=max(self.callee_family_count - 1, 0))

@dataclass(frozen=True)
class ParameterThreadMetrics(FindingMetrics):
    function_count: int
    shared_parameter_count: int
    shared_parameter_names: tuple[str, ...]
    @property
    def impact_delta(self) -> ImpactDelta:
        removable = max((self.function_count - 1) * self.shared_parameter_count, 0)
        return ImpactDelta(lower_bound_removable_loc=removable, upper_bound_removable_loc=removable, loci_of_change_before=self.function_count, loci_of_change_after=1, repeated_mappings_centralized=removable)
    plan_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty('shared_parameter_names')
    def semantic_fact_names(self) -> tuple[str, ...]: return self.shared_parameter_names

FindingSemantics = declare_record('FindingSemantics', [('pattern_id', 'PatternId'), ('title', 'str'), ('why', 'str'), ('capability_gap', 'str'), ('relation_context', 'str'), ('confidence', 'ConfidenceLevel', MEDIUM_CONFIDENCE), ('certification', 'CertificationLevel', STRONG_HEURISTIC), ('capability_tags', 'tuple[CapabilityTag, ...]', field(default_factory=tuple)), ('observation_tags', 'tuple[ObservationTag, ...]', field(default_factory=tuple))], _bases=(SemanticRecord,), kw_only=True)

class FindingBuildContextKwargs(TypedDict, total=False):
    compression_certificate: CompressionCertificate | None
    metrics: FindingMetrics | None
    title: str | None
    why: str | None
    capability_gap: str | None
    confidence: ConfidenceLevel | None
    relation_context: str | None
    projection_evidence: SourceLocation | None
    authority_evidence: SourceLocation | None
    certification: CertificationLevel | None
    capability_tags: tuple[CapabilityTag, ...] | None
    observation_tags: tuple[ObservationTag, ...] | None

@dataclass(frozen=True)
class FindingBuildContext:
    compression_certificate: CompressionCertificate | None = None
    metrics: FindingMetrics | None = None
    title: str | None = None
    why: str | None = None
    capability_gap: str | None = None
    confidence: ConfidenceLevel | None = None
    relation_context: str | None = None
    projection_evidence: SourceLocation | None = None
    authority_evidence: SourceLocation | None = None
    certification: CertificationLevel | None = None
    capability_tags: tuple[CapabilityTag, ...] | None = None
    observation_tags: tuple[ObservationTag, ...] | None = None
    @classmethod
    def merge(cls, base: FindingBuildContext | None=None, **overrides: Unpack[FindingBuildContextKwargs]) -> FindingBuildContext:
        context = cls() if base is None else base
        return context if not overrides else replace(context, **overrides)
    def finding(self, spec: FindingSpec, detector_id: str, summary: str, evidence: tuple[SourceLocation, ...], /) -> RefactorFinding:
        return RefactorFinding(detector_id=detector_id, pattern_id=spec.pattern_id, title=self.title or spec.title, summary=summary, why=self.why or spec.why, capability_gap=self.capability_gap or spec.capability_gap, confidence=self.confidence or spec.confidence, relation_context=self.relation_context or spec.relation_context, evidence=evidence, projection_evidence=self.projection_evidence, authority_evidence=self.authority_evidence, compression_certificate=self.compression_certificate, certification=self.certification or spec.certification, capability_tags=self.capability_tags or spec.capability_tags, observation_tags=self.observation_tags or spec.observation_tags, metrics=self.metrics or EmptyFindingMetrics())

@dataclass(frozen=True, order=True)
class FindingObligationClass(SemanticRecord):
    declaration: RequiredRelationIdentity
    @classmethod
    def from_semantics(cls, semantics: FindingSemantics, *, declaration: type[RequiredRelationDeclaration]) -> FindingObligationClass:
        if semantics.pattern_id is not (pattern_id := declaration.required_relation_pattern_id()):
            raise ValueError(f'{declaration.required_relation_identity()} owns {pattern_id.name}, but the finding reports {semantics.pattern_id.name}.')
        return cls(declaration=declaration.required_relation_identity())

@dataclass(frozen=True)
class RefactorFinding(FindingSemantics):
    detector_id: str
    summary: str
    evidence: tuple[SourceLocation, ...] = field(default_factory=tuple)
    projection_evidence: SourceLocation | None = None
    authority_evidence: SourceLocation | None = None
    compression_certificate: CompressionCertificate | None = None
    metrics: FindingMetrics = field(default_factory=EmptyFindingMetrics)
    occurrence: int = 0
    'Source-order position among distinct findings sharing one identity: two\n    identical decisions in one function are two obligations, not one. Numbered\n    once, by ``SortedFindingsAuthority``; 0 for every finding with no twin.'
    def __post_init__(self) -> None:
        if not isinstance(self.evidence, tuple): raise TypeError(f'{type(self).__name__}.evidence for detector {self.detector_id!r} must be a tuple of SourceLocation records; got {type(self.evidence).__name__}.')
        if (invalid_items := tuple((item for item in self.evidence if not isinstance(item, SourceLocation)))):
            raise TypeError(f"{type(self).__name__}.evidence for detector {self.detector_id!r} must contain SourceLocation records; got {', '.join(sorted({type(item).__name__ for item in invalid_items}))}.")
        if self.projection_evidence is not None: self.require_declared_evidence_member(self.projection_evidence, field_name='projection_evidence')
        if self.authority_evidence is not None: self.require_declared_evidence_member(self.authority_evidence, field_name='authority_evidence')
    def require_declared_evidence_member(self, location: SourceLocation, *, field_name: str) -> None:
        if not isinstance(location, SourceLocation): raise TypeError(f'{type(self).__name__}.{field_name} for detector {self.detector_id!r} must be a SourceLocation; got {type(location).__name__}.')
        if location not in self.evidence: raise ValueError(f'{type(self).__name__}.{field_name} for detector {self.detector_id!r} must also occur in evidence.')
    def record_compression_certificate(self, target: list[CompressionCertificate]) -> None:
        if self.compression_certificate is not None: target.append(self.compression_certificate)
    def semantic_description_length_line(self) -> str | None:
        certificate = self.compression_certificate
        return None if certificate is None else f'   - Semantic description length: {certificate.before_description_length} -> {certificate.description_cost.description_length}; certified savings {certificate.certified_description_length_savings}'
    def required_projection_evidence(self) -> SourceLocation:
        if self.projection_evidence is None: raise TypeError(f'Finding {self.stable_id} from detector {self.detector_id!r} requires declared projection evidence.')
        return self.projection_evidence
    def resolved_authority_evidence(self) -> tuple[SourceLocation, bool]: return (self.authority_evidence, True) if self.authority_evidence is not None else (self.required_projection_evidence(), False)
    def map_evidence(self, transform: Callable[[SourceLocation], SourceLocation]) -> Self:
        transformed_evidence = tuple(((location, transform(location)) for location in self.evidence))
        evidence = tuple((transformed for _location, transformed in transformed_evidence))
        projection_evidence = None if self.projection_evidence is None else next((transformed for location, transformed in transformed_evidence if location == self.projection_evidence))
        authority_evidence = None if self.authority_evidence is None else next((transformed for location, transformed in transformed_evidence if location == self.authority_evidence))
        return self if evidence == self.evidence and projection_evidence == self.projection_evidence and (authority_evidence == self.authority_evidence) else replace(self, evidence=evidence, projection_evidence=projection_evidence, authority_evidence=authority_evidence)
    def with_checkout_paths(self, rebase: Callable[[str], str]) -> Self: return replace(self.map_evidence(lambda location: replace(location, file_path=rebase(location.file_path)) if location.file_path else location), metrics=self.metrics.with_checkout_paths(rebase))
    @property
    def primary_evidence(self) -> SourceLocation | None: return self.evidence[0] if self.evidence else None
    @json_report_cached_property()
    def stable_id(self) -> str: return hashlib.blake2s('|'.join((self.detector_id, str(self.pattern_id.value), *self.metrics.finding_identity(self.summary, self.evidence), *((f'occurrence={self.occurrence}',) if self.occurrence else ()))).encode('utf-8'), digest_size=5).hexdigest()
    @json_report_property()
    def evidence_ids(self) -> tuple[str, ...]: return tuple((stable_source_location_id(item) for item in self.evidence))
    def with_normalized_paths(self, normalize: Callable[[str], str]) -> RefactorFinding:
        return replace(self, evidence=tuple((replace(item, file_path=normalize(item.file_path)) for item in self.evidence)), projection_evidence=None if self.projection_evidence is None else replace(self.projection_evidence, file_path=normalize(self.projection_evidence.file_path)), authority_evidence=None if self.authority_evidence is None else replace(self.authority_evidence, file_path=normalize(self.authority_evidence.file_path)))

FindingSpec = declare_record('FindingSpec', _bases=(FindingSemantics,), namespace={'build': lambda self, detector_id, summary, evidence, /, context=None, **overrides: FindingBuildContext.merge(context, **overrides).finding(self, detector_id, summary, evidence)})
HighConfidenceFindingSpec = declare_record('HighConfidenceFindingSpec', [('confidence', 'ConfidenceLevel', HIGH_CONFIDENCE)], _bases=(FindingSpec,))
CertifiedFindingSpec = declare_record('CertifiedFindingSpec', [('certification', 'CertificationLevel', CERTIFIED)], _bases=(FindingSpec,))
HighConfidenceCertifiedFindingSpec = declare_record('HighConfidenceCertifiedFindingSpec', [('certification', 'CertificationLevel', CERTIFIED)], _bases=(HighConfidenceFindingSpec,))

@dataclass(frozen=True)
class RefactorPatternEvidence(SemanticRecord):
    pattern_ids: tuple[PatternId, ...]
    def __post_init__(self) -> None:
        if not self.pattern_ids: raise ValueError('RefactorPatternEvidence requires at least one pattern.')
        if self.pattern_ids != tuple(sorted(set(self.pattern_ids))): raise ValueError('RefactorPatternEvidence requires unique patterns in stable id order.')

RefactorPatternEvidenceCarrier = declare_record('RefactorPatternEvidenceCarrier', [('pattern_evidence', 'RefactorPatternEvidence')], _bases=(SemanticRecord,))

@dataclass(frozen=True)
class RefactorPlan(RefactorPatternEvidenceCarrier):
    subsystem: str
    summary: str
    current_partial_view: str
    collapsed_distinctions: tuple[str, ...]
    missing_capabilities: tuple[str, ...]
    certification: CertificationLevel
    findings: tuple[RefactorFinding, ...] = json_report_field(included=False)
    evidence: tuple[SourceLocation, ...]
    outcome: OutcomeEstimate
    relation_factorization: RelationFactorizationCertificate | None = None
    @json_report_property()
    def finding_ids(self) -> tuple[str, ...]: return tuple((finding.stable_id for finding in self.findings))
    @json_report_property()
    def supporting_findings(self) -> tuple[str, ...]: return tuple(dict.fromkeys((finding.title for finding in self.findings)))
    def factorization_prescription_lines(self) -> tuple[str, ...]: return () if not self.relation_factorization else self.relation_factorization.prescription_lines()
    def leverage_sort_key(self) -> tuple[int, int, int, int, str, tuple[PatternId, ...], str]:
        return (-self.outcome.description_length_savings, -(self.relation_factorization.compounding_choke_count() if self.relation_factorization else 0), self.certification.leverage_rank(), -len(self.evidence), self.subsystem, self.pattern_evidence.pattern_ids, self.summary)
    def momentum_headline(self) -> str:
        badges = [str(self.certification)]
        if self.outcome.description_length_before: badges.append(f'MDL {self.outcome.description_length_before} -> {self.outcome.description_length_after} (-{self.outcome.description_length_savings})')
        return f"`{self.subsystem}` [{' | '.join(badges)}] — {(self.relation_factorization.headline_action() if self.relation_factorization else self.supporting_findings[0] if self.supporting_findings else self.summary)}"
    def touched_files(self) -> frozenset[str]: return frozenset((item.file_path for item in self.evidence if item.file_path))

AnalysisReport = declare_record('AnalysisReport', [('findings', 'tuple[RefactorFinding, ...]', ()), ('plans', 'tuple[RefactorPlan, ...]', ())], _bases=(SemanticRecord,))
