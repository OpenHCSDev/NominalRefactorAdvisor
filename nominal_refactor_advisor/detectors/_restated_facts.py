"""Restated facts: a second copy of a fact that its owner should hold.

Each finding names the restating sites, the fact they restate, the owner that
should hold it, and the factoring that moves it there. A restated fact is slop
because the copy can disagree with its owner; the finding is not a guess, only
the factoring's equivalence with the old behaviour needs proof, and that proof
is the recipe's job. The detectors here share this base and differ in what they
match and which fact they name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from functools import cached_property
import hashlib
import importlib
import os
from pathlib import Path
import pickle
import re
import sys
from typing import ClassVar, Generic, TypeVar, cast

from nominal_refactor_advisor.refactors.target_deletion import (
    EraseDeadCompatibilityOperation,
)
from nominal_refactor_advisor.codemod import RefactorRecipeOperation
from nominal_refactor_advisor.class_index import (
    ProvedUnbound,
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
    ModuleClassTypingProjection,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.probe_owner import (
    InferredReceiverType,
    ProbeOwnerContext,
    ReceiverSpan,
    ScannedClasses,
)
from nominal_refactor_advisor.refactors.absent_attribute_probe import (
    FoldAbsentAttributeProbeOperation,
)
from nominal_refactor_advisor.refactors.direct_attribute_access import (
    DirectAttributeAccessOperation,
)
from nominal_refactor_advisor.refactors.exact_key_set import DeriveExactKeySetOperation
from nominal_refactor_advisor.refactors.dispatch_polymorphism import (
    DispatchToPolymorphismOperation,
    LiteralDispatchFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.type_checker_session import (
    SourceFiles,
    SourceTexts,
    TypeCheckerSession,
    TypeCheckerSources,
)
from nominal_refactor_advisor.refactors.coincident_spelling import (
    RealignCoincidentSpellingOperation,
)
from nominal_refactor_advisor.refactors.erased_decode_record import (
    TypeErasedDecodeRecordOperation,
)
from nominal_refactor_advisor.refactors.function_operations import InlineForwarderOperation
from nominal_refactor_advisor.refactors.module_move import DissolveModuleOperation
from nominal_refactor_advisor.refactors.restated_fact_recipes import (
    ForwarderInlineFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.foreign_absence_branch import (
    PushForeignAbsenceBranchOperation,
)
from nominal_refactor_advisor.refactors.optional_ast_field import (
    OptionalAstFieldDecoder,
    RouteOptionalAstFieldProbesOperation,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    OwnTypeTestFindingRecipeSynthesizer,
    PushTypeTestDispatchOperation,
)
from nominal_refactor_advisor.models import (
    DispatchCountMetrics,
    ForeignAbsenceProbeMetrics,
    ForwardingFacadeMetrics,
    OwnTypeTestMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.observation_families import (
    FieldObservationFamily,
    TypeTestModuleFamily,
    resolve_declared_union_type_aliases,
    resolve_declared_union_type_aliases_from_modules,
)
from nominal_refactor_advisor.observation_shapes import (
    DeclaredClassScope,
    FieldObservation,
    ForeignUnionSubject,
    ImportedTypeAliasSubject,
    TypeTestModule,
    TypeTestShape,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    DeadModuleSiteFamily,
    ErasedRecordSite,
    ErasedRecordSiteFamily,
    ExactKeySetSiteFamily,
    ForwardingFacadeSiteFamily,
    ForeignAbsenceSite,
    ForeignAbsenceSiteFamily,
    ForeignAbsenceSiteModule,
    LegacyMarkerSiteFamily,
    ModuleReferenceFacts,
    ModuleReferenceFamily,
    NamedAttributeSite,
    NamedAttributeSiteFamily,
    ReceiverMethodCallModule,
    ReceiverMethodCallSite,
    ReceiverMethodCallSiteFamily,
    ReferenceIndex,
    RestatingSiteFamily,
    RestatingSiteModule,
    StringDispatchSiteFamily,
    UnreachedModules,
    is_dunder,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactModuleProjectionDetectorMixin,
    CompactMultiModuleProjectionDetectorMixin,
    CompactProjectionGroupContextCacheKey,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    high_confidence_certified_spec,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.refactors.coincident_spelling import ModuleSpellings
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactors.finding_recipes import SingleEvidenceSiteFindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.coincident_spelling import SpellingOwner
from nominal_refactor_advisor.refactors.coincident_spelling import class_target
from nominal_refactor_advisor.refactors.coincident_spelling import declared_spelling
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_legacy_path_recipe import EnclosingProjectConsumers
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactor_concepts import LegacyPathErasureConcept
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.refactors.absent_attribute_probe import FoldAbsentAttributeProbeProof
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.refactors.absent_attribute_probe import _ABSENT_SUMMARY_GROUP_RE
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.direct_attribute_access import DirectAttributeAccessProof
from nominal_refactor_advisor.refactor_concepts import NamedAttributeConcept
from nominal_refactor_advisor.refactors.direct_attribute_access import _SUMMARY_GROUP_RE
from nominal_refactor_advisor.refactor_concepts import ExactKeySetConcept
from nominal_refactor_advisor.refactors.exact_key_set import ExactKeySetDerivationProof
from nominal_refactor_advisor.refactors.exact_key_set import _extract_set_literal_node
from nominal_refactor_advisor.refactors.exact_key_set import matching_dataclass_authorities
from nominal_refactor_advisor.refactors.exact_key_set import matching_declared_family_authorities
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.refactors.foreign_absence_branch import AbsenceBranchSite
from nominal_refactor_advisor.refactors.foreign_absence_branch import ForeignAbsenceBranchProof
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry
from nominal_refactor_advisor.refactors.type_test_dispatch import TypeTestDispatchProof
from nominal_refactor_advisor.refactors.foreign_absence_branch import _module_imports_ast
from nominal_refactor_advisor.refactors.foreign_absence_branch import _non_none_callee_names
from nominal_refactor_advisor.refactors.foreign_absence_branch import find_absence_branch_site
from nominal_refactor_advisor.refactor_concepts import OptionalAstFieldDecoderConcept
from nominal_refactor_advisor.refactors.optional_ast_field import PendingDecoderMigration
from nominal_refactor_advisor.refactors.optional_ast_field import ProjectDecoderOwners
from nominal_refactor_advisor.codemod_source_edits import SourceTextMutation
from nominal_refactor_advisor.refactors.optional_ast_field import _none_probe
from nominal_refactor_advisor.refactors.optional_ast_field import _routing

ContextT = TypeVar("ContextT")
SiteT = TypeVar("SiteT", bound=RestatingSite)

# A finding lists this many consumers or keys in its text; evidence keeps them all.
LISTED_SITES = 8
# Consumers of a legacy path are kept as evidence up to this many.
EVIDENCED_CONSUMERS = 25


@dataclass(frozen=True)
class RestatedFact:
    """The claim every restated-fact finding makes.

    `fact` is what the sites restate, `owner` is what should hold it, `factoring`
    is the move from one to the other, and `operations` are the codemod
    operations that perform it, empty when only the prescription exists.
    """

    fact: str
    owner: str
    factoring: str
    operations: tuple[type[RefactorRecipeOperation], ...] = ()

    @property
    def why(self) -> str:
        return f"{self.fact} {self.owner}"

    @property
    def recipe_status(self) -> str:
        if not self.operations:
            return "No codemod operation performs this factoring yet; this finding is the prescription."
        named = " or ".join(f"`{operation.__name__}`" for operation in self.operations)
        return f"Recipe: {named}, proved against current source before it is offered; a site no recipe rewrites keeps this prescription."

    def spec(
        self,
        pattern_id: PatternId,
        title: str,
        capability_gap: str,
        relation_context: str,
        capability_tags: tuple[CapabilityTag, ...],
        observation_tags: tuple[ObservationTag, ...],
    ):
        return high_confidence_certified_spec(
            pattern_id,
            title,
            self.why,
            capability_gap,
            relation_context,
            (CapabilityTag.PROVENANCE, *capability_tags),
            observation_tags,
        )


def _listed(items: Iterable[str]) -> str:
    items = tuple(items)
    shown = ", ".join(items[:LISTED_SITES])
    hidden = len(items) - LISTED_SITES
    return f"{shown}, and {hidden} more" if hidden > 0 else shown


class RestatedFactDetector(IssueDetector, Generic[ContextT, SiteT]):
    """One finding per restater: the sites, the fact, the owner, the factoring."""

    restated: ClassVar[RestatedFact]

    @abstractmethod
    def describe(self, sites: Sequence[SiteT], context: ContextT) -> str:
        """What the restater's sites say, in the terms of their own detector."""

        raise NotImplementedError

    def restates(self, site: SiteT, context: ContextT) -> bool:
        """Whether one site restates the fact; every site does unless a join says otherwise."""

        return True

    def admits(self, sites: Sequence[SiteT], context: ContextT) -> bool:
        """Whether this restater is a finding; every restater is unless a join says otherwise."""

        return True

    def owner(self, sites: Sequence[SiteT], context: ContextT) -> str:
        """The owner that should hold the fact: a resolved declaration or the shape to create."""

        return self.restated.owner

    def evidence(
        self, sites: Sequence[SiteT], context: ContextT
    ) -> tuple[SourceLocation, ...]:
        return tuple(site.location for site in sites)

    def compression_certificate(
        self, sites: Sequence[SiteT], context: ContextT
    ) -> CompressionCertificate | None:
        """Before/after MDL certificate for compressing multi-site restated facts."""

        del context
        if len(sites) < 2:
            return None
        return CompressionCertificate.from_object_family(
            manual_object_count=len(sites),
            replacement_shape=ObjectFamilyShape(
                shared_objects=("restated_fact_owner",),
            ),
            semantic_axes=(self.effective_detector_id(),),
        )

    def finding_context(
        self, sites: Sequence[SiteT], context: ContextT
    ) -> dict[str, object]:
        """Typed extras a recipe reads from the finding (empty unless a recipe needs them)."""

        return {}

    def restater_of(self, site: SiteT, context: ContextT) -> tuple[str, str, str]:
        """The restater one finding covers: the site's group within its symbol and
        file, unless the fact is restated across symbols or files."""

        return (site.file_path, site.symbol, site.group)

    def findings_from_sites(
        self, sites: Iterable[SiteT], context: ContextT
    ) -> list[RefactorFinding]:
        groups: dict[tuple[str, str, str], list[SiteT]] = defaultdict(list)
        for site in sites:
            if self.restates(site, context):
                groups[self.restater_of(site, context)].append(site)
        findings = []
        for _key, group in sorted(groups.items()):
            ordered = sorted(group, key=lambda site: (site.file_path, site.lineno, site.detail))
            if not self.admits(ordered, context):
                continue
            summary = (
                f"{self.describe(ordered, context)} {self.restated.fact} "
                f"Owner: {self.owner(ordered, context)} "
                f"Factoring: {self.restated.factoring} {self.restated.recipe_status}"
            )
            findings.append(
                self.build_finding(
                    summary,
                    self.evidence(ordered, context),
                    **{
                        "compression_certificate": self.compression_certificate(
                            ordered, context
                        ),
                        **self.finding_context(ordered, context),
                    },
                )
            )
        return findings


class SingleFamilyRestatedFactDetector(
    CompactModuleProjectionDetectorMixin[RestatingSiteModule],
    RestatedFactDetector[None, RestatingSite],
):
    """A restated-fact detector whose sites come from one family alone."""

    module_projection_family: ClassVar[type[RestatingSiteFamily]]
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        family = type(self).module_projection_family
        local_sites = [
            site
            for m in modules
            if includes_path(m.path)
            for item in collect_family_items(m, family)
            for site in item.sites
        ]
        if not local_sites:
            return []
        return self.findings_from_sites(local_sites, None)

    def _findings_from_compact_projections(
        self,
        projections: Sequence[RestatingSiteModule],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return self.findings_from_sites(
            (site for module in projections for site in module.sites), None
        )


class JoinedRestatedFactDetector(
    CompactMultiModuleProjectionDetectorMixin,
    RestatedFactDetector[ContextT, SiteT],
):
    """A restated-fact detector that joins its sites with a second family.

    The first of `module_projection_families` carries the sites;
    `compact_shared_group_context_builder` builds what the other families add,
    once per scan.
    """

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: ContextT,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        site_family, *_joined = type(self).module_projection_families
        return self.findings_from_sites(
            (
                site
                for module in projections_by_family[site_family]
                for site in module.sites
            ),
            context,
        )


def _family_class_symbols_from_index(
    index: CompactClassFamilyIndex,
) -> frozenset[str]:
    return frozenset(
        symbol
        for child, indexed_class in index.classes_by_symbol.items()
        for base in indexed_class.resolved_base_symbols
        if base in index.known_symbols
        for symbol in (child, base)
    )


def family_class_symbols(projections_by_family: CompactProjectionGroups) -> frozenset[str]:
    """The symbol of every class in one of the scan's own families: a class one of
    whose resolved bases the scan declares, and each such base."""

    return _family_class_symbols_from_index(
        CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    )


def _declared_class_scope(
    projections_by_family: CompactProjectionGroups,
) -> DeclaredClassScope:
    """The scan's module names, its family classes, and all scanned class symbols."""

    class_projections = CompactModuleClassProjectionFamily.modules_in(
        projections_by_family
    )
    index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    return DeclaredClassScope(
        tuple(projection.module_name for projection in class_projections),
        _family_class_symbols_from_index(index),
        resolve_declared_union_type_aliases(class_projections),
        frozenset(index.known_symbols),
    )


def _declared_class_scope_for_sites(
    modules: ParsedModuleSet,
    index: CompactClassFamilyIndex,
    sites: Sequence[TypeTestShape],
) -> DeclaredClassScope:
    module_names = tuple(m.module_name for m in modules)
    module_name_set = frozenset(module_names)
    known_symbols = frozenset(index.known_symbols)

    def _may_be_scanned_alias(name: str) -> bool:
        if name in known_symbols:
            return False
        owner = name.rpartition(".")[0]
        return bool(owner) and owner in module_name_set

    needs_union_aliases = any(
        any(_may_be_scanned_alias(name) for name in site.type_names)
        or (
            isinstance(site.subject, ForeignUnionSubject)
            and any(_may_be_scanned_alias(member) for member in site.subject.members)
        )
        or (
            isinstance(site.subject, ImportedTypeAliasSubject)
            and _may_be_scanned_alias(site.subject.alias_name)
        )
        for site in sites
    )
    return DeclaredClassScope(
        module_names,
        _family_class_symbols_from_index(index),
        resolve_declared_union_type_aliases_from_modules(modules)
        if needs_union_aliases
        else (),
        known_symbols,
    )


class OwnTypeTestDetector(
    JoinedRestatedFactDetector[DeclaredClassScope, TypeTestShape],
    OwnTypeTestFindingRecipeSynthesizer,
):
    """A type test (`isinstance`, `issubclass`, `type(x) is`, `x is C`, a class
    pattern) on a class the scan declares."""

    module_projection_families = (
        TypeTestModuleFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(_declared_class_scope)

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        has_target_sites = any(
            isinstance(item, TypeTestModule) and bool(item.sites)
            for item in scope_context.target_items_by_family.get(
                TypeTestModuleFamily, ()
            )
        )
        if not has_target_sites:
            return {}
        return {TypeTestModuleFamily: scope_context.target_module_names}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        local_sites = [
            site
            for m in modules
            if includes_path(m.path)
            for item in collect_family_items(m, TypeTestModuleFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        index = CompactClassFamilyIndex.from_modules(modules.modules)
        context = _declared_class_scope_for_sites(modules, index, local_sites)
        return self.findings_from_sites(local_sites, context)
    restated = RestatedFact(
        fact="The test re-derives at the consumer which class the value is, a fact the class already is; every own class added later must find this site.",
        owner="The owner is the tested class family: a method on the base that answers the default, overridden in each tested class.",
        factoring="Move each arm's domain work onto its tested class as the override of one base method, keep the else as the base default, and replace the test with the call; foreign values are tested once at the boundary decoder (annotate genuinely foreign boundary parameters, such as external framework plugin hooks, as `object`). Never keep the branches at the caller behind a Church-encoded selector (`select_*(a, b)`) or subtype-named callback hook (`when_<Subclass>(action)`): NRA flags those as `church_encoded_dispatch`.",
        operations=(PushTypeTestDispatchOperation,),
    )
    finding_spec = restated.spec(
        PatternId.OWN_TYPE_TEST,
        "Type test on a class the scan declares",
        "a method on the tested class family whose overrides own each arm",
        "a type test whose tested classes resolve, at least one of them a class declared in the scanned modules",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def restates(self, site: TypeTestShape, context: DeclaredClassScope) -> bool:
        return bool(site.own_type_names(context))

    def describe(self, sites: Sequence[TypeTestShape], context: DeclaredClassScope) -> str:
        classes = sorted({name for site in sites for name in site.own_type_names(context)})
        return (
            f"`{sites[0].symbol}` tests one value against the scan's own "
            f"{_listed(f'`{name}`' for name in classes)} at "
            f"{_listed(f'line {site.lineno}' for site in sites)}."
        )

    def finding_context(
        self, sites: Sequence[TypeTestShape], context: DeclaredClassScope
    ) -> dict[str, object]:
        tested_symbols = tuple(
            sorted({name for site in sites for name in site.own_type_names(context)})
        )
        return {
            "metrics": OwnTypeTestMetrics(
                consumer_symbol=sites[0].symbol,
                test_line=sites[0].lineno,
                tested_symbols=tested_symbols,
            )
        }


@dataclass(frozen=True)
class SpellingFamilies:
    """What the scan declares, and the families each declared class belongs to:
    its abstract scanned ancestors. Two members share a family when they share one."""

    scope: DeclaredClassScope
    index: CompactClassFamilyIndex

    def families_of(self, symbol: str) -> frozenset[str]:
        classes = self.index.classes_by_symbol
        return frozenset(
            ancestor
            for ancestor in self.index.ancestor_symbols(symbol)
            if ancestor in classes and classes[ancestor].is_abstract
        )

    def unrelated_groups(self, symbols: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        """The members split by family when no abstract ancestor holds them all;
        empty when one does, or when a member's families do not resolve."""

        families = {symbol: self.families_of(symbol) for symbol in symbols}
        if len(families) < 2 or not all(families.values()):
            return ()
        if frozenset.intersection(*families.values()):
            return ()
        groups: list[list[str]] = []
        for symbol in sorted(families):
            group = next(
                (
                    group
                    for group in groups
                    if families[group[0]] & families[symbol]
                ),
                None,
            )
            if group is None:
                groups.append([symbol])
            else:
                group.append(symbol)
        return tuple(tuple(group) for group in groups)


def _spelling_families(projections_by_family: CompactProjectionGroups) -> SpellingFamilies:
    return SpellingFamilies(
        _declared_class_scope(projections_by_family),
        CompactClassFamilyIndex.from_projection_groups(projections_by_family),
    )


class CoincidentSpellingDetector(
    JoinedRestatedFactDetector[SpellingFamilies, TypeTestShape],
    SingleEvidenceSiteFindingRecipeSynthesizer,
    NominalBoundaryConcept,
):
    """One value compared with declared names of members of unrelated families."""

    supports_focused_report_scope = True
    module_projection_families = (
        TypeTestModuleFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(_spelling_families)

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        has_target_sites = any(
            isinstance(item, TypeTestModule) and bool(item.sites)
            for item in scope_context.target_items_by_family.get(
                TypeTestModuleFamily, ()
            )
        )
        if not has_target_sites:
            return {}
        return {TypeTestModuleFamily: scope_context.target_module_names}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        local_sites = [
            site
            for m in modules
            if includes_path(m.path)
            for item in collect_family_items(m, TypeTestModuleFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        index = CompactClassFamilyIndex.from_modules(modules.modules)
        scope = _declared_class_scope_for_sites(modules, index, local_sites)
        return self.findings_from_sites(local_sites, SpellingFamilies(scope, index))
    restated = RestatedFact(
        fact="The value is compared with the declared names of members of families that share no abstract ancestor, so at least one comparison names a class only because its spelling coincides with the value's; the consumer is coupled to a family that does not own the value and moves when that family renames.",
        owner="The owner is the one family that decodes the value: each comparison names that family's member with the same spelling.",
        factoring="Name the owning family's member in every comparison (its spelling is the same text, so behaviour is unchanged), import it from its own module, then decode the value into that family and ask the member instead of comparing names.",
        operations=(RealignCoincidentSpellingOperation,),
    )
    finding_spec = restated.spec(
        PatternId.COINCIDENT_SPELLING,
        "Declared-name test spans unrelated families",
        "one owning family whose members the value's comparisons name",
        "one value compared with the declared names of members of two or more families that share no abstract ancestor",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def restates(self, site: TypeTestShape, context: SpellingFamilies) -> bool:
        return bool(site.spelled_type_names(context.scope))

    def admits(self, sites: Sequence[TypeTestShape], context: SpellingFamilies) -> bool:
        return bool(context.unrelated_groups(self.spelled(sites, context)))

    @staticmethod
    def spelled(sites: Sequence[TypeTestShape], context: SpellingFamilies) -> tuple[str, ...]:
        return tuple(
            sorted({name for site in sites for name in site.spelled_type_names(context.scope)})
        )

    def describe(self, sites: Sequence[TypeTestShape], context: SpellingFamilies) -> str:
        groups = context.unrelated_groups(self.spelled(sites, context))
        return (
            f"`{sites[0].symbol}` compares one value with the declared names of "
            f"{_listed(' + '.join(f'`{name}`' for name in group) for group in groups)}, "
            f"members of {len(groups)} families with no shared abstract ancestor, at "
            f"{_listed(f'line {site.lineno}' for site in sites)}."
        )

    missing_context_reason: ClassVar[str] = (
        "realigning spellings needs source context and the consumer's location"
    )

    def _recipe_for_evidence_site(
        self,
        finding: RefactorFinding,
        site: SourceLocation,
        snapshot: CodemodSourceSnapshot,
    ) -> RefactorRecipe:
        source_path = SourceRewriteTarget(file_path=site.file_path).required_file_path(
            snapshot.source_index
        )
        spellings = ModuleSpellings(snapshot.parsed_module_for_source_path(source_path))
        compared = frozenset(comparison.symbol for comparison in spellings.in_consumer(site.symbol))
        family = self.owning_family(snapshot, compared)
        operation = RealignCoincidentSpellingOperation(
            target=SourceRewriteTarget(file_path=site.file_path),
            family=class_target(snapshot, family.family_symbol),
            coincident=tuple(
                class_target(snapshot, symbol)
                for symbol in sorted(compared - family.members)
            ),
        )
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Name `{family.family_symbol}` members in `{site.symbol}`'s declared-name "
                "comparisons, where the spelling coincides with another family's."
            ),
        ).with_proved_operation(operation, snapshot)

    @staticmethod
    def owning_family(snapshot: CodemodSourceSnapshot, compared: frozenset[str]) -> SpellingOwner:
        """The one abstract family, among the compared classes' ancestors, with a
        member for every spelling compared and no covering ancestor of its own."""

        index = snapshot.compact_class_index
        classes = index.classes_by_symbol
        wanted = {declared_spelling(snapshot, symbol) for symbol in compared}
        if not compared or None in wanted:
            raise NeedsInput("a compared class declares no literal spelling", NeededInput.PROOF)
        candidates = {
            ancestor
            for symbol in compared
            for ancestor in index.ancestor_symbols(symbol)
            if ancestor in classes and classes[ancestor].is_abstract
        }
        covering = {
            family: SpellingOwner(snapshot, family)
            for family in sorted(candidates)
            if wanted <= SpellingOwner(snapshot, family).by_spelling.keys()
        }
        topmost = tuple(
            owner
            for family, owner in covering.items()
            if not any(ancestor in covering for ancestor in index.ancestor_symbols(family))
        )
        if len(topmost) != 1:
            raise NeedsInput(
                f"{len(topmost)} families spell every compared name "
                f"({', '.join(owner.family_symbol for owner in topmost) or 'none'})",
                NeededInput.OWNER_PICK,
            )
        return topmost[0]


class ErasedDecodeRecordDetector(
    SingleFamilyRestatedFactDetector,
    SingleEvidenceSiteFindingRecipeSynthesizer,
    NominalBoundaryConcept,
):
    """A module-private record of erased fields built once from one mapping's reads."""

    module_projection_family = ErasedRecordSiteFamily
    restated = RestatedFact(
        fact="The record lists exactly the keys its one construction reads, each typed `object`, so it restates that read site's key set one-for-one and models nothing the mapping did not already say; the raw-read detectors stop seeing the reads while the shape stays unowned.",
        owner="The owner is the family or dataclass that already decodes this mapping (a declared-name family whose root decodes the raw value), or, when none exists, this record with each field typed by what its consumers do with it.",
        factoring="Decode the mapping through its owning family's decoder at the boundary and ask the decoded member, deleting the record; with no owner, type every field from its consumers and keep one record per shape, built wherever that shape is read.",
        operations=(TypeErasedDecodeRecordOperation,),
    )
    finding_spec = restated.spec(
        PatternId.ERASED_DECODE_RECORD,
        "Erased record restates one read site's keys",
        "an owner that types the mapping's shape: the decoding family, or a typed record",
        "a module-private dataclass whose every field is typed object/Any, built at exactly one call site whose every keyword reads one mapping by a literal key",
        (CapabilityTag.NOMINAL_IDENTITY,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(self, sites: Sequence[ErasedRecordSite], context: None) -> str:
        site = sites[0]
        return (
            f"`{site.group}` (line {site.record_line}) types all {len(site.detail)} of its "
            f"fields `object` and is built only at line {site.lineno} in {site.symbol}, "
            f"from reads of keys {_listed(repr(key) for key in site.detail)}."
        )

    def evidence(
        self, sites: Sequence[ErasedRecordSite], context: None
    ) -> tuple[SourceLocation, ...]:
        return (sites[0].record_location, *(site.location for site in sites))

    missing_context_reason: ClassVar[str] = (
        "typing an erased decode record needs source context and the record location"
    )

    def _recipe_for_evidence_site(
        self,
        finding: RefactorFinding,
        site: SourceLocation,
        snapshot: CodemodSourceSnapshot,
    ) -> RefactorRecipe:
        operation = TypeErasedDecodeRecordOperation(
            target=SourceRewriteTarget(
                file_path=site.file_path,
                qualname=site.symbol,
            ),
        )
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Fold proved straight-line consumer coercions onto `{site.symbol}` "
                "and replace its erased `object` annotations with concrete types."
            ),
        ).with_proved_operation(operation, snapshot)


class StringKindDispatchDetector(
    SingleFamilyRestatedFactDetector, LiteralDispatchFindingRecipeSynthesizer
):
    """One subject compared with three or more string literals across at least two arms in one function."""

    module_projection_family = StringDispatchSiteFamily
    restated = RestatedFact(
        fact="Each comparison restates which strings belong to the kind, a second copy of the family's membership that can disagree with the family.",
        owner="The owner is the class family of the kind: an abstract base with one subclass per string.",
        factoring="Declare an abstract base per kind and one subclass per string with the behaviour on the subclass, fill the registry at class creation (AutoRegisterMeta), and keep the strings only in the boundary decoder.",
        operations=(DispatchToPolymorphismOperation,),
    )
    finding_spec = restated.spec(
        PatternId.STRING_KIND_DISPATCH,
        "String dispatch restates a kind's family",
        "a class family per kind whose subclasses own the behaviour the string comparisons select",
        "one subject compared with three or more distinct string literals across at least two comparison or match-case arms inside one function",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.STRING_DISPATCH,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        arms = sorted({literal for site in sites for literal in site.detail})
        return (
            f"`{sites[0].group}` is compared with {len(arms)} strings "
            f"({_listed(repr(arm) for arm in arms)}) at {len(sites)} comparison(s) in "
            f"{sites[0].symbol}."
        )

    def finding_context(
        self, sites: Sequence[RestatingSite], context: None
    ) -> dict[str, object]:
        arms = tuple(sorted({literal for site in sites for literal in site.detail}))
        return {
            "metrics": DispatchCountMetrics.from_literal_family(sites[0].group, arms)
        }


@dataclass(frozen=True)
class AttributeReach:
    """The classes a probed receiver can be, and whether any of them can hold a name.

    The receiver's classes come from its declarations alone
    (`DeclaredReceiverTyping`): every scanned class it is declared as, and every
    scanned subclass of those. An instance of one of them can hold a name when
    its MRO (`member_in_mro`) binds the name or a lookup hook, when the MRO is
    open, or when a class along it stores the name on its own object; a store
    on any other receiver may reach any object, so it holds the name for all.
    """

    index: CompactClassFamilyIndex
    typing: DeclaredReceiverTyping
    stored_by_class: Mapping[str, frozenset[str]]
    unbounded_classes: frozenset[str]
    stored_elsewhere: frozenset[str]

    LOOKUP_HOOKS: ClassVar[tuple[str, ...]] = ("__getattr__", "__getattribute__")

    @classmethod
    def of(cls, projections_by_family: CompactProjectionGroups) -> AttributeReach:
        projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        stores = tuple(
            module.stores
            for module in NamedAttributeSiteFamily.modules_in(projections_by_family)
        )
        return cls(
            index,
            DeclaredReceiverTyping.from_projections(projections, index),
            {
                symbol: frozenset(names)
                for module_stores in stores
                for symbol, names in module_stores.by_class
            },
            frozenset(
                symbol for module_stores in stores for symbol in module_stores.unbounded_classes
            ),
            frozenset(name for module_stores in stores for name in module_stores.elsewhere),
        )

    def reaching(self, site: NamedAttributeSite) -> tuple[str, ...]:
        """Every scanned class the receiver can be an instance of, or none when a
        declared class is outside the scan or the receiver is not declared an instance."""

        symbols = site.owner.path.declared(self.typing).instance_symbols()
        if not symbols or any(symbol not in self.index.classes_by_symbol for symbol in symbols):
            return ()
        return tuple(
            sorted(
                {
                    reached
                    for symbol in symbols
                    for reached in (symbol, *self.index.descendant_symbols(symbol))
                }
            )
        )

    def holds(self, symbol: str, name: str) -> bool:
        """Whether an instance of `symbol` can have attribute `name`."""

        if not all(
            self.index.member_in_mro(symbol, member).answer(ProvedUnbound())
            for member in (name, *self.LOOKUP_HOOKS)
        ):
            return True
        mro = self.index.mro_authority.resolve(symbol).mro_type
        if mro is None:
            return True
        return any(
            declaration.symbol in self.unbounded_classes
            or name in self.stored_by_class.get(declaration.symbol, frozenset())
            for declaration in mro.declarations
        )

    def absent_from(self, site: NamedAttributeSite) -> tuple[str, ...]:
        """The classes the receiver can be when none of them can hold the probed
        name, so the probe's answer is fixed; empty otherwise. An exempt probe is
        never absent: a guard against an unfinished `__init__` or a misused
        subclass asks about objects the scan does not hold."""

        name = site.probed_name
        if (
            site.exemption is not None
            or not site.looks_up
            or is_dunder(name)
            or name in self.stored_elsewhere
        ):
            return ()
        reached = self.reaching(site)
        if not reached or any(self.holds(symbol, name) for symbol in reached):
            return ()
        return reached


def _attribute_reach(projections_by_family: CompactProjectionGroups) -> AttributeReach:
    return AttributeReach.of(projections_by_family)


class NamedAttributeDetector(
    JoinedRestatedFactDetector[AttributeReach, NamedAttributeSite],
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    NamedAttributeConcept,
):
    """getattr, hasattr, setattr or delattr by a literal name, and getattr with a default.

    A probe an `AttributeProbeExemption` recognises restates no declaration of
    the scan's, and a probe no class of its receiver can answer is the
    `AbsentAttributeProbeDetector`'s; every other probe is this detector's.
    """

    module_projection_families = (
        NamedAttributeSiteFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(_attribute_reach)
    restated = RestatedFact(
        fact="Each call names an attribute the receiver's type should declare, a second copy of that type's attribute list.",
        owner="The owner is the type that declares the attribute, or an adapter family or capability base when the receiver is another module's object.",
        factoring="Declare the attribute on the type (an abstract property on the base or a dataclass field) and read it directly; for a foreign object's optional attribute, decode once into an adapter family (ForeignAdapter) or a capability base.",
        operations=(DirectAttributeAccessOperation,),
    )
    finding_spec = restated.spec(
        PatternId.ATTRIBUTE_ACCESS_BY_NAME,
        "Attribute access by name restates a type's attributes",
        "attributes declared on the receiver's type and read directly",
        "getattr, hasattr, setattr or delattr with a string-literal name, or getattr with a default, on one receiver in one function",
        (),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def restates(self, site: NamedAttributeSite, context: AttributeReach) -> bool:
        return site.exemption is None and not context.absent_from(site)

    def describe(self, sites: Sequence[NamedAttributeSite], context: AttributeReach) -> str:
        spelled = [f"{site.detail[0]}(.., {site.detail[1]!r})" for site in sites]
        return (
            f"`{sites[0].group}` is reached by attribute name {len(sites)} time(s) in "
            f"{sites[0].symbol}: {_listed(spelled)}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "direct attribute access needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        match = _SUMMARY_GROUP_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not extract receiver expression from named_attribute finding summary",
                (NeededInput.PROOF,),
            )
        receiver_source = match.group(1)
        primary = finding.evidence[0]
        file_path = primary.file_path
        site_lines = tuple(
            dict.fromkeys(
                loc.line for loc in finding.evidence if loc.file_path == file_path
            )
        )
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            min(site_lines),
            max(site_lines),
        )
        if enclosing is not None:
            target = SourceRewriteTarget(target_id=enclosing.target_id)
        else:
            target = SourceRewriteTarget(file_path=file_path)
        try:
            proof = DirectAttributeAccessProof.proved(
                snapshot,
                target,
                receiver_source,
                site_lines,
            )
            operation = DirectAttributeAccessOperation(
                target=target,
                receiver_source=receiver_source,
                site_lines=site_lines,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class AbsentAttributeProbeDetector(
    JoinedRestatedFactDetector[AttributeReach, NamedAttributeSite],
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    NominalBoundaryConcept,
):
    """getattr or hasattr by a literal name that no class the receiver can be binds or stores."""

    module_projection_families = (
        NamedAttributeSiteFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(_attribute_reach)
    restated = RestatedFact(
        fact="The probe asks for an attribute that no class the receiver is declared as, nor any of their subclasses, binds or stores, so its answer is fixed and the branch it guards never runs.",
        owner="The owner is the receiver's declared class family, which has no such member.",
        factoring="Delete the probe and the branch that waits for the missing attribute, or read the member the family does declare under its real name.",
        operations=(FoldAbsentAttributeProbeOperation,),
    )
    finding_spec = restated.spec(
        PatternId.ABSENT_ATTRIBUTE_PROBE,
        "Attribute probe that never succeeds",
        "the probe removed, or the member the receiver's family declares read by its own name",
        "getattr or hasattr with a string-literal name on a receiver whose declared classes, all scanned, neither bind nor store that name",
        (),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def restates(self, site: NamedAttributeSite, context: AttributeReach) -> bool:
        return bool(context.absent_from(site))

    def describe(self, sites: Sequence[NamedAttributeSite], context: AttributeReach) -> str:
        probes = [f"{site.detail[0]}(.., {site.detail[1]!r}) at line {site.lineno}" for site in sites]
        classes = sorted({symbol for site in sites for symbol in context.absent_from(site)})
        return (
            f"`{sites[0].group}` in {sites[0].symbol} is probed for {_listed(probes)}; "
            f"no class it can be binds or stores the name: {_listed(f'`{symbol}`' for symbol in classes)}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "absent attribute probe folding needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        match = _ABSENT_SUMMARY_GROUP_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not extract receiver expression from absent_attribute_probe summary",
                (NeededInput.PROOF,),
            )
        receiver_source = match.group(1)
        primary = finding.evidence[0]
        file_path = primary.file_path
        site_lines = tuple(
            dict.fromkeys(
                loc.line for loc in finding.evidence if loc.file_path == file_path
            )
        )
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            min(site_lines),
            max(site_lines),
        )
        target = (
            SourceRewriteTarget(target_id=enclosing.target_id)
            if enclosing is not None
            else SourceRewriteTarget(file_path=file_path)
        )
        try:
            proof = FoldAbsentAttributeProbeProof.proved(
                snapshot,
                target,
                receiver_source,
                site_lines,
            )
            operation = FoldAbsentAttributeProbeOperation(
                target=target,
                receiver_source=receiver_source,
                site_lines=site_lines,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


@dataclass(frozen=True)
class DeclaredRecords:
    """Record classes of the scan by their exact field sets."""

    owners_by_fields: dict[frozenset[str], tuple[SourceLocation, ...]]

    @classmethod
    def from_observations(cls, fields: Iterable[FieldObservation]) -> DeclaredRecords:
        names: dict[tuple[str, str], set[str]] = defaultdict(set)
        first: dict[tuple[str, str], int] = {}
        for observed in fields:
            if not observed.origin_kind.declares_record_field:
                continue
            key = (observed.file_path, observed.class_name)
            names[key].add(observed.field_name)
            first[key] = min(first.get(key, observed.lineno), observed.lineno)
        owners: dict[frozenset[str], list[SourceLocation]] = defaultdict(list)
        for (file_path, class_name), found in sorted(names.items()):
            owners[frozenset(found)].append(
                SourceLocation(file_path, first[(file_path, class_name)], class_name)
            )
        return cls({fields: tuple(found) for fields, found in owners.items()})


def _declared_records(
    projections_by_family: CompactProjectionGroups,
) -> DeclaredRecords:
    return DeclaredRecords.from_observations(
        FieldObservationFamily.modules_in(projections_by_family)
    )


def _reference_facts(
    projections_by_family: CompactProjectionGroups,
) -> Sequence[ModuleReferenceFacts]:
    return ModuleReferenceFamily.modules_in(projections_by_family)


def _reference_index(projections_by_family: CompactProjectionGroups) -> ReferenceIndex:
    return ReferenceIndex.from_facts(_reference_facts(projections_by_family))


def _unreached_modules(
    projections_by_family: CompactProjectionGroups,
) -> UnreachedModules:
    return UnreachedModules.from_facts(_reference_facts(projections_by_family))


class ExactKeySetDetector(
    JoinedRestatedFactDetector[DeclaredRecords, RestatingSite],
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ExactKeySetConcept,
):
    """A literal key collection compared with, or subtracted from, a mapping's keys."""

    module_projection_families = (ExactKeySetSiteFamily, FieldObservationFamily)
    restated = RestatedFact(
        fact="The literal restates the field list of a record, a second copy of that record's fields.",
        owner="The owner is a record class whose fields are these keys.",
        factoring="Make a dataclass (or use the record class that already has these fields) whose fields are the key set, and decode the mapping into it once at the boundary.",
        operations=(DeriveExactKeySetOperation,),
    )
    finding_spec = restated.spec(
        PatternId.EXACT_KEY_SET,
        "Exact key set restates a record's fields",
        "a record class whose fields are the key set, decoded once at the boundary",
        "a literal collection of two or more string keys compared with, subtracted from or checked against a mapping's keys",
        (),
        (ObservationTag.SEMANTIC_STRING_LITERAL,),
    )

    compact_shared_group_context_builder = staticmethod(_declared_records)

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                ExactKeySetSiteFamily, ()
            )
            if isinstance(item, RestatingSiteModule)
            for site in item.sites
        )
        if not target_sites:
            return {}
        key_sets = tuple(tuple(site.detail[1:]) for site in target_sites)
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if (
                mod_name not in req_mods
                and "class " in source
                and any(all(key in source for key in keys) for keys in key_sets)
            ):
                req_mods.add(mod_name)
        return {
            ExactKeySetSiteFamily: scope_context.target_module_names,
            FieldObservationFamily: frozenset(req_mods),
        }

    def describe(self, sites: Sequence[RestatingSite], context: DeclaredRecords) -> str:
        (site,) = sites
        mapping, *keys = site.detail
        return (
            f"The keys of `{mapping}` are checked against the literal "
            f"{{{_listed(repr(key) for key in keys)}}} in {site.symbol}."
        )

    def declared(
        self, sites: Sequence[RestatingSite], context: DeclaredRecords
    ) -> tuple[SourceLocation, ...]:
        (site,) = sites
        return context.owners_by_fields.get(frozenset(site.detail[1:]), ())

    def owner(self, sites: Sequence[RestatingSite], context: DeclaredRecords) -> str:
        declared = self.declared(sites, context)
        if not declared:
            return self.restated.owner
        names = _listed(
            f"`{location.symbol}` ({location.file_path}:{location.line})"
            for location in declared
        )
        return f"{names} already declares exactly these fields."

    def evidence(
        self, sites: Sequence[RestatingSite], context: DeclaredRecords
    ) -> tuple[SourceLocation, ...]:
        return (*super().evidence(sites, context), *self.declared(sites, context))

    def finding_context(
        self, sites: Sequence[RestatingSite], context: DeclaredRecords
    ) -> dict[str, object]:
        declared = self.declared(sites, context)
        return {} if not declared else {"authority_evidence": declared[0]}

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "deriving an exact key set needs source context and evidence location",
                (NeededInput.PROOF,),
            )
        site_loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        module_node = snapshot.module_nodes_by_file_path.get(site_loc.file_path)
        if module_node is None:
            return self.rejected_evaluation(
                f"source for {site_loc.file_path} is unavailable",
                (NeededInput.PROOF,),
            )
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            site_loc.file_path,
            site_loc.line,
            site_loc.line,
        )
        enclosing_node = (
            snapshot.ast_target_nodes_by_id.get(enclosing.target_id)
            if enclosing is not None
            else None
        )
        scope_nodes: Iterable[ast.AST] = (
            walk_function_body_nodes(enclosing_node.body)
            if isinstance(enclosing_node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else ast.walk(module_node)
        )
        extracted = _extract_set_literal_node(scope_nodes, site_loc.line)
        if extracted is None:
            return self.rejected_evaluation(
                f"no unique literal set of 2+ string keys found at {site_loc.file_path}:{site_loc.line}; "
                "declare a record class or family for these keys",
                (NeededInput.SOURCE_CHANGE,),
            )
        _lit_node, _container_kind, key_set = extracted
        class_index = snapshot.overlap_class_index
        df_matches = matching_declared_family_authorities(snapshot, class_index, key_set)
        dc_matches = matching_dataclass_authorities(class_index, key_set)
        candidates = df_matches if len(df_matches) == 1 else (
            dc_matches if len(dc_matches) == 1 and not df_matches else ()
        )
        if not candidates:
            all_matches = (*df_matches, *dc_matches)
            if len(all_matches) > 1:
                names = ", ".join(c.qualname for c in all_matches[:4])
                return self.rejected_evaluation(
                    f"multiple scanned authorities match key set {sorted(key_set)} ({names}); "
                    "pick the owning declaration",
                    (NeededInput.OWNER_PICK,),
                )
            return self.rejected_evaluation(
                f"no scanned dataclass or DeclaredFamily owns exact key set {sorted(key_set)}; "
                "declare a record class or family for these keys",
                (NeededInput.SOURCE_CHANGE,),
            )
        owner = candidates[0]
        owner_target = source_rewrite_target(owner)
        try:
            proof = ExactKeySetDerivationProof.proved(
                snapshot,
                site_loc.file_path,
                site_loc.line,
                owner_target,
            )
            operation = DeriveExactKeySetOperation(
                target=owner_target,
                site=site_loc.line_reference,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


@dataclass(frozen=True)
class ProbeOwnerQuery:
    """The scan's classes and declared receiver typing, and the receivers it leaves undeclared.

    An owner resolves only to a scanned class, so its declaring file is a
    source of the type checker's build too.
    """

    classes: ScannedClasses
    typing: DeclaredReceiverTyping
    spans: tuple[ReceiverSpan, ...]
    module_references: tuple[ModuleReferenceFacts, ...] = ()

    @classmethod
    def of(cls, projections_by_family: CompactProjectionGroups) -> ProbeOwnerQuery:
        projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        typing = DeclaredReceiverTyping.from_projections(projections, index)
        return cls(
            ScannedClasses(index.classes_by_symbol),
            typing,
            tuple(
                span
                for module in ForeignAbsenceSiteFamily.modules_in(projections_by_family)
                for site in module.sites
                for span in site.owner.resolved(typing).type_checker_spans()
            ),
            tuple(ModuleReferenceFamily.modules_in(projections_by_family)),
        )

    @cached_property
    def file_paths(self) -> frozenset[str]:
        span_files = frozenset(span.file_path for span in self.spans)
        if not span_files:
            return frozenset()
        by_name = {module.module_name: module for module in self.module_references}
        by_path = {module.file_path: module.module_name for module in self.module_references}
        if not by_name or not span_files <= by_path.keys():
            return span_files | frozenset(
                indexed_class.file_path for indexed_class in self.classes.by_symbol.values()
            )
        visited: set[str] = set()
        pending = [by_path[path] for path in sorted(span_files)]
        while pending:
            module_name = pending.pop()
            if module_name in visited:
                continue
            visited.add(module_name)
            prefix = module_name
            while "." in prefix:
                prefix = prefix.rpartition(".")[0]
                if prefix in by_name and prefix not in visited:
                    pending.append(prefix)
            for imported in by_name[module_name].imported:
                if imported in by_name and imported not in visited:
                    pending.append(imported)
        return span_files | frozenset(by_name[name].file_path for name in visited)

    def answered(self, sources: TypeCheckerSources) -> ProbeOwnerContext:
        """The type checker's owner for each undeclared receiver; it runs only when there is one."""

        if not self.spans:
            return ProbeOwnerContext(self.classes, {}, self.typing)
        answers = TypeCheckerSession.answers(sources, self.spans)
        return ProbeOwnerContext(
            self.classes,
            {span: answer.owner(self.classes) for span, answer in answers.items()},
            self.typing,
        )


def _probe_owner_span_cache_key(
    file_paths: frozenset[str],
    spans: tuple[ReceiverSpan, ...],
) -> str | None:
    """Exact content-addressed key over span coordinates + every closure file's bytes."""
    hasher = hashlib.blake2s(digest_size=16)
    mypy_version = getattr(
        importlib.import_module("mypy.version"), "__version__", "unknown"
    )
    hasher.update(
        f"probe-owner-spans-v1|{sys.version_info[0]}.{sys.version_info[1]}|{mypy_version}|".encode(
            "utf-8"
        )
    )
    for span in sorted(
        spans,
        key=lambda item: (
            item.file_path,
            item.line,
            item.column,
            item.end_line,
            item.end_column,
        ),
    ):
        hasher.update(
            f"S:{span.file_path}:{span.line}:{span.column}:{span.end_line}:{span.end_column}\n".encode(
                "utf-8"
            )
        )
    for file_path in sorted(file_paths):
        try:
            raw = Path(file_path).read_bytes()
        except OSError:
            return None
        file_digest = hashlib.blake2s(raw, digest_size=16).hexdigest()
        hasher.update(f"F:{file_path}:{file_digest}\n".encode("utf-8"))
    return hasher.hexdigest()


def _probe_owner_context_from_files(
    projections_by_family: CompactProjectionGroups,
) -> ProbeOwnerContext:
    """The compact roots path holds projections, not parsed text: it types the files it read."""

    query = ProbeOwnerQuery.of(projections_by_family)
    if not query.spans:
        return ProbeOwnerContext(query.classes, {}, query.typing)
    cache_key = _probe_owner_span_cache_key(query.file_paths, query.spans)
    cache_path: Path | None = None
    if cache_key is not None:
        cache_dir = advisor_cache_layout.type_baseline_cache_dir() / "probe-owner-spans-v1"
        cache_path = cache_dir / f"{cache_key}.pkl"
        if cache_path.is_file():
            try:
                loaded = pickle.loads(cache_path.read_bytes())
                if isinstance(loaded, dict):
                    cached_answers = cast(
                        dict[ReceiverSpan, InferredReceiverType], loaded
                    )
                    return ProbeOwnerContext(
                        query.classes,
                        {
                            span: answer.owner(query.classes)
                            for span, answer in cached_answers.items()
                        },
                        query.typing,
                    )
            except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError):
                pass
    answers = dict(TypeCheckerSession.answers(SourceFiles(query.file_paths), query.spans))
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            staged = cache_path.with_suffix(f".{os.getpid()}.tmp")
            staged.write_bytes(pickle.dumps(answers, protocol=pickle.HIGHEST_PROTOCOL))
            staged.replace(cache_path)
        except (OSError, pickle.PickleError):
            pass
    return ProbeOwnerContext(
        query.classes,
        {span: answer.owner(query.classes) for span, answer in answers.items()},
        query.typing,
    )


def _has_optional_ast_field_decoder(qualified_name: str, field_name: str) -> bool:
    """Whether a registered `OptionalAstFieldDecoder` owns `(qualified_name, field_name)`."""

    module_name, _, short_name = qualified_name.rpartition(".")
    if module_name not in {"ast", "_ast"}:
        return False
    for decoder in OptionalAstFieldDecoder.for_field(field_name):
        if short_name in decoder.classes_with(field_name):
            return True
        if any(
            base.__name__ == short_name
            for node_type, owned in decoder.fields.items()
            if owned == field_name
            for base in node_type.__mro__
        ):
            return True
    return False


class ForeignAbsenceProbeDetector(
    JoinedRestatedFactDetector[ProbeOwnerContext, ForeignAbsenceSite],
    PrewarmTypeCheckerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    OptionalAstFieldDecoderConcept,
):
    """`other.attr is None` or `is not None` on an object that is not the method's own."""

    module_projection_families = (
        ForeignAbsenceSiteFamily,
        CompactModuleClassProjectionFamily,
        ModuleReferenceFamily,
    )

    compact_shared_group_context_builder = staticmethod(_probe_owner_context_from_files)
    compact_class_projection_fact = ModuleClassTypingProjection
    compact_analysis_priority = 2
    pure_compact_projection_function = False
    _ast_decoder_classes_id: int = -1
    _ast_decoder_present: bool = False

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        has_target_sites = any(
            isinstance(item, ForeignAbsenceSiteModule) and bool(item.sites)
            for item in scope_context.target_items_by_family.get(
                ForeignAbsenceSiteFamily, ()
            )
        )
        if not has_target_sites:
            return {}
        return {
            ForeignAbsenceSiteFamily: scope_context.target_module_names,
            ModuleReferenceFamily: None,
        }

    @classmethod
    def carry_forward_projection_families(
        cls,
        *,
        same_report_roots: bool,
    ) -> tuple[type[CollectedFamily], ...]:
        del same_report_roots
        return ()

    @classmethod
    def prefers_in_process_execution(cls) -> bool:
        return True

    restated = RestatedFact(
        fact="Each probe restates a state of the other object's type, a second copy of that type's state that the type does not declare.",
        owner="The owner is the other object's type: its states as subclasses, or a null member.",
        factoring="Split the probed class into nominal state subclasses (for example `ActiveGoal` and `PausedGoal`, or present/absent members) decided once at construction, and move the consumer's domain operation onto those subclasses. Never keep the flat `T | None` attribute and wrap `if self.<field> is None` in a `resolve_*(cb)` / `with_*(fn)` callback trampoline: NRA flags those as `optional_field_trampoline`.",
        operations=(
            RouteOptionalAstFieldProbesOperation,
            PushForeignAbsenceBranchOperation,
        ),
    )
    finding_spec = restated.spec(
        PatternId.FOREIGN_ABSENCE_PROBE,
        "Absence probes on another object restate its type's states",
        "the other type's states declared as subclasses or a null member, and consumers calling a method",
        "an attribute of an object that is neither the method's own nor an imported module compared with None",
        (),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    @classmethod
    def prebuild_in_memory_shared_context(
        cls,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: MutableMapping[Hashable, object],
        config: DetectorConfig,
    ) -> None:
        """Build the AST-free probe query once in the parent, warming stub caches
        before fork without reading disk source files."""
        del config
        families = cls.compact_projection_families()
        if not all(family in projections_by_family for family in families):
            return
        key = CompactProjectionGroupContextCacheKey(ProbeOwnerQuery.of)
        if key not in shared_contexts:
            grouped: CompactProjectionGroups = {
                family: projections_by_family[family] for family in families
            }
            shared_contexts[key] = ProbeOwnerQuery.of(grouped)

    def detect_with_prepared_projections(
        self,
        modules: ParsedModuleSet,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: Mapping[Hashable, object],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        families = type(self).compact_projection_families()
        if not all(family in projections_by_family for family in families):
            return self.detect(modules, config)
        grouped: CompactProjectionGroups = {
            family: projections_by_family[family] for family in families
        }
        key = CompactProjectionGroupContextCacheKey(ProbeOwnerQuery.of)
        cached_query = shared_contexts.get(key)
        query = (
            cast(ProbeOwnerQuery, cached_query)
            if cached_query is not None
            else ProbeOwnerQuery.of(grouped)
        )
        return self._normalize_findings(
            self._findings_from_compact_projection_groups_context(
                grouped,
                query.answered(
                    SourceTexts(
                        tuple(
                            module
                            for module in modules
                            if module.file_path in query.file_paths
                        )
                    )
                ),
                config,
            ),
            config,
        )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        """Parsed modules type as their own text, so a state held only in memory
        types as itself, not as the files on disk."""

        projections_by_family = type(self).compact_module_projection_groups(modules)
        query = ProbeOwnerQuery.of(projections_by_family)
        return self._findings_from_compact_projection_groups_context(
            projections_by_family,
            query.answered(
                SourceTexts(
                    tuple(module for module in modules if module.file_path in query.file_paths)
                )
            ),
            config,
        )

    def restates(self, site: ForeignAbsenceSite, context: ProbeOwnerContext) -> bool:
        """A probe restates state only when its owner is a scanned class outside
        the enclosing class family (or unresolved/top-type, or an external `ast.*`
        field owned by a registered `OptionalAstFieldDecoder`), never an external
        stdlib/third-party class the project cannot subclass."""

        field_name = site.detail[0]
        scope = context.classes.enclosing_scope(site.file_path, site.symbol)
        classes_id = id(context.classes)
        if self._ast_decoder_classes_id != classes_id:
            self._ast_decoder_classes_id = classes_id
            self._ast_decoder_present = any(
                decl.simple_name == OptionalAstFieldDecoder.__name__
                for decl in context.classes.by_symbol.values()
            )
        repo_declares_ast_decoders = self._ast_decoder_present
        return site.owner.resolved_in(context).is_foreign_scanned_owner(
            context.classes,
            scope,
            external_decoded=lambda qualified_name: (
                repo_declares_ast_decoders
                and _has_optional_ast_field_decoder(qualified_name, field_name)
            ),
        )

    def finding_context(
        self, sites: Sequence[ForeignAbsenceSite], context: ProbeOwnerContext
    ) -> dict[str, object]:
        resolved_symbols = {
            symbol
            for site in sites
            for symbol in site.owner.resolved_in(context).class_symbols()
            if symbol in context.classes.by_symbol
        }
        owner_symbol = (
            next(iter(resolved_symbols)) if len(resolved_symbols) == 1 else None
        )
        return {
            "metrics": ForeignAbsenceProbeMetrics(
                consumer_symbol=sites[0].symbol,
                subject_source=sites[0].group,
                probe_lines=tuple(sorted({site.lineno for site in sites})),
                owner_symbol=owner_symbol,
            )
        }

    def describe(
        self, sites: Sequence[ForeignAbsenceSite], context: ProbeOwnerContext
    ) -> str:
        probes = sorted({f"{site.detail[0]} {site.detail[1]}" for site in sites})
        located = "; ".join(
            f"{site.file_path}:{site.lineno} `{site.group}.{site.detail[0]} "
            f"{site.detail[1]}`, {site.owner.describe(site.detail[0], context)}"
            for site in sites
        )
        return (
            f"`{sites[0].group}` is probed for absence {len(sites)} time(s) in "
            f"{sites[0].symbol}: {_listed(probes)}. Probes: {located}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        ast_evaluation = super().evaluate_recipe_for_finding(finding, context)
        if not ast_evaluation.rejection_reason:
            return ast_evaluation
        if context is None or not finding.evidence:
            return ast_evaluation
        snapshot = context.execution_snapshot()
        metrics = (
            finding.metrics
            if isinstance(finding.metrics, ForeignAbsenceProbeMetrics)
            else None
        )
        owner_symbol = None if metrics is None else metrics.owner_symbol
        if owner_symbol is None:
            if ast_evaluation.needs == (NeededInput.OPERATION,) or not any(
                _module_imports_ast(
                    snapshot.parsed_module_for_source_path(ev.file_path).module
                )
                for ev in finding.evidence
            ):
                subject = (
                    metrics.subject_source
                    if metrics is not None and metrics.subject_source
                    else "receiver"
                )
                return self.stopped_evaluation(
                    NeedsInput(
                        f"probed receiver `{subject}` has no resolved scanned owner class",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            return ast_evaluation
        classes = snapshot.compact_class_index.classes_by_symbol
        if owner_symbol not in classes:
            if owner_symbol.startswith(("ast.", "_ast.")):
                return ast_evaluation
            return self.stopped_evaluation(
                NeedsInput(
                    f"owner `{owner_symbol}` is outside the scanned repository",
                    NeededInput.SOURCE_CHANGE,
                )
            )

        primary = finding.evidence[0]
        target = SourceRewriteTarget(
            file_path=primary.file_path, qualname=primary.symbol
        )
        subject_source = None if metrics is None else metrics.subject_source
        probe_lines = (
            metrics.probe_lines
            if metrics is not None and metrics.probe_lines
            else tuple(sorted({ev.line for ev in finding.evidence}))
        )
        try:
            _path, _enclosure, function = TypeTestDispatchProof.locate_function(
                snapshot, target, test_line=probe_lines[0]
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        source_text = snapshot.sources_by_file_path[primary.file_path]
        non_none_callees = _non_none_callee_names(
            snapshot, primary.file_path, _enclosure, function
        )
        site = find_absence_branch_site(
            function,
            source_text,
            probe_lines[0],
            subject_source=subject_source,
            non_none_callees=non_none_callees,
        )
        disjoint_sites: list[tuple[int, AbsenceBranchSite]] = []
        if site is not None and site.covers_lines(probe_lines):
            disjoint_sites.append((probe_lines[0], site))
        else:
            geometry = SourceTextGeometry(source_text)
            covered_lines: set[int] = set()
            used_spans: list[tuple[int, int]] = []
            for line in probe_lines:
                if line in covered_lines:
                    continue
                candidate = find_absence_branch_site(
                    function,
                    source_text,
                    line,
                    subject_source=subject_source,
                    non_none_callees=non_none_callees,
                )
                if candidate is None:
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"absence probe at {primary.file_path}:{line} is not a pushable branch shape",
                            NeededInput.SOURCE_CHANGE,
                        )
                    )
                try:
                    c_start, c_end = candidate.replaced_offsets(geometry)
                except ValueError as error:
                    return self.stopped_evaluation(error)
                if any(not (c_end <= s or c_start >= e) for s, e in used_spans):
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"absence probe at {primary.file_path}:{line} overlaps another branch in `{primary.symbol}`",
                            NeededInput.SOURCE_CHANGE,
                        )
                    )
                used_spans.append((c_start, c_end))
                disjoint_sites.append((line, candidate))
                for p_line in probe_lines:
                    if candidate.covers_lines((p_line,)):
                        covered_lines.add(p_line)

        pick = finding.metrics.picked_base
        owner_decl = classes[owner_symbol]
        owner_target = source_rewrite_target(owner_decl)
        is_dunder = function.name.startswith("__") and function.name.endswith("__")

        planned_sites: list[tuple[int, str, str | None, ForeignAbsenceBranchProof]] = []
        new_method_count = 0
        for site_line, site_item in disjoint_sites:
            probe_name = "__nra_probe_absence_method"
            try:
                probe_proof = ForeignAbsenceBranchProof.proved(
                    snapshot,
                    target,
                    site_line,
                    owner_target,
                    probe_name,
                    None,
                    subject_source=subject_source,
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            if len(probe_proof.matching_existing_methods) == 1:
                chosen_name = probe_proof.matching_existing_methods[0]
                chosen_doc: str | None = None
            elif (
                matching_planned := next(
                    (
                        prev_name
                        for _prev_line, prev_name, _prev_doc, prev_proof in planned_sites
                        if prev_proof.is_async == probe_proof.is_async
                        and tuple(a.param_name for a in prev_proof.captured_args)
                        == tuple(a.param_name for a in probe_proof.captured_args)
                        and tuple(ast.dump(s) for s in prev_proof.method_body)
                        == tuple(ast.dump(s) for s in probe_proof.method_body)
                    ),
                    None,
                )
            ) is not None:
                chosen_name = matching_planned
                chosen_doc = None
            elif pick is not None:
                new_method_count += 1
                if new_method_count > 1:
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"`{primary.symbol}` has {len(disjoint_sites)} distinct absence branches; "
                            f"supply distinct domain method names instead of numbering `{pick.name}`",
                            NeededInput.OWNER_PICK,
                        )
                    )
                chosen_name = pick.name
                chosen_doc = pick.judgement
            elif len(disjoint_sites) == 1 and site_item.is_whole_function and not is_dunder:
                chosen_name = function.name
                chosen_doc = ast.get_docstring(function)
            else:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"embedded absence probe in `{primary.symbol}` ({len(disjoint_sites)} branch(es)) can push onto "
                        f"`{probe_proof.owner.qualname}`; supply `owner` `{primary.symbol}` with a "
                        "method name and one-line judgement in `--codemod-owner-picks`",
                        NeededInput.OWNER_PICK,
                    )
                )
            try:
                proved_site = ForeignAbsenceBranchProof.proved(
                    snapshot,
                    target,
                    site_line,
                    owner_target,
                    chosen_name,
                    chosen_doc,
                    subject_source=subject_source,
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            planned_sites.append((site_line, chosen_name, chosen_doc, proved_site))

        first_proof = planned_sites[0][3]
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{PushForeignAbsenceBranchOperation.operation_key_value}",
            reason=first_proof.rationale(),
        )
        try:
            for site_line, chosen_name, chosen_doc, proved_site in planned_sites:
                operation = PushForeignAbsenceBranchOperation(
                    target=target,
                    test_line=site_line,
                    owner=SourceRewriteTarget(
                        file_path=proved_site.owner.file_path,
                        qualname=proved_site.owner.qualname,
                    ),
                    method_name=chosen_name,
                    docstring=chosen_doc,
                    subject_source=subject_source,
                )
                recipe = recipe.with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class LegacyPathMarkerDetector(
    JoinedRestatedFactDetector[ReferenceIndex, RestatingSite],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    LegacyPathErasureConcept,
):
    """A declaration, parameter, import alias or warning that says it is the old path."""

    module_projection_families = (LegacyMarkerSiteFamily, ModuleReferenceFamily)
    restated = RestatedFact(
        fact="The path declares itself legacy, compatibility or deprecated, so it restates behaviour its replacement already owns.",
        owner="The owner is the replacement; the old path has nothing left to own.",
        factoring="Move the consumers listed onto the replacement, then delete the old path.",
        operations=(EraseDeadCompatibilityOperation,),
    )
    finding_spec = restated.spec(
        PatternId.LEGACY_PATH_MARKER,
        "A legacy path is kept beside its replacement",
        "the old path deleted once its consumers use the replacement",
        "a function, class, parameter, assignment, import alias or warning that names itself legacy, compatibility, deprecated, backward or shim",
        (),
        (ObservationTag.PARTIAL_VIEW,),
    )

    compact_shared_group_context_builder = staticmethod(_reference_index)

    def consumers(
        self, sites: Sequence[RestatingSite], context: ReferenceIndex
    ) -> tuple[tuple[str, int], ...]:
        site = sites[0]
        return context.consumers_of(site.group, (site.file_path, site.lineno))

    def describe(self, sites: Sequence[RestatingSite], context: ReferenceIndex) -> str:
        site = sites[0]
        kind, why = site.detail
        consumers = self.consumers(sites, context)
        where = _listed(f"{path}:{line}" for path, line in consumers)
        still = (
            f"{len(consumers)} module(s) still use the identifier `{site.group}`: {where}."
            if consumers
            else f"no scanned module uses the identifier `{site.group}`."
        )
        return f"`{site.symbol}` ({kind}, {why}) is the old path; {still}"

    def evidence(
        self, sites: Sequence[RestatingSite], context: ReferenceIndex
    ) -> tuple[SourceLocation, ...]:
        return (
            *super().evidence(sites, context),
            *(
                SourceLocation(path, line, f"uses {sites[0].group}")
                for path, line in self.consumers(sites, context)[:EVIDENCED_CONSUMERS]
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "legacy path erasure requires source context and a primary witness",
                (NeededInput.PROOF,),
            )
        targets = [
            context.source_index.target_by_id[target_id]
            for target_id in SourceIndexTargetSelector(
                node_kinds=(
                    AstTargetNodeKind.FUNCTION,
                    AstTargetNodeKind.METHOD,
                    AstTargetNodeKind.CLASS,
                ),
                file_paths=(evidence.file_path,),
                qualnames=(evidence.symbol,),
            ).target_ids(context)
        ]
        targets = [target for target in targets if target.line == evidence.line]
        if len(targets) != 1:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` at line {evidence.line} is not a function or "
                "class declaration, so only a reader can retire it",
                (NeededInput.SOURCE_CHANGE,),
            )
        (target,) = targets
        snapshot = context.execution_snapshot()
        consumers = snapshot.reference_index.consumers_of(
            target.name, (target.file_path, target.line)
        )
        if consumers:
            where = ", ".join(f"{path}:{line}" for path, line in consumers[:4])
            return self.stopped_evaluation(
                NeedsInput(
                    f"`{target.qualname}` still has {len(consumers)} consumer(s) "
                    f"({where}); migrate them onto the replacement before erasing it",
                    NeededInput.SOURCE_CHANGE,
                )
            )
        outside = EnclosingProjectConsumers.outside_scan(
            snapshot, target.file_path, target.name
        )
        if outside:
            where = ", ".join(f"{path}:{line}" for path, line in outside[:4])
            return self.stopped_evaluation(
                NeedsInput(
                    f"`{target.qualname}` still has {len(outside)} consumer(s) outside "
                    f"the scanned path ({where}); migrate them or scan the repository "
                    "root before erasing it",
                    NeededInput.SOURCE_CHANGE,
                )
            )
        operation = EraseDeadCompatibilityOperation(
            target=SourceRewriteTarget(target_id=target.target_id),
            forbidden_call_names=(target.name,),
            rationale="Delete the path that declares itself legacy.",
        )
        try:
            operation.source_edits(context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-erase-legacy-path",
                reason="Erase the legacy path once its consumers use the replacement.",
            ).with_operation(operation)
        )


def _class_family_index(
    projections_by_family: CompactProjectionGroups,
) -> CompactClassFamilyIndex:
    return CompactClassFamilyIndex.from_projection_groups(projections_by_family)


class ForwardingFacadeDetector(
    JoinedRestatedFactDetector[CompactClassFamilyIndex, RestatingSite],
    ForwarderInlineFindingRecipeSynthesizer,
):
    """A class holding an object in an attribute, with members that only forward to it.

    It stands beside `RepeatedPropertyAliasHookDetector` and does not subsume it:
    that detector matches `return self.x` hooks repeated across sibling
    subclasses of one base (one fact, owned by the base), while this one matches
    `return self.held.attr` and `return self.held.method(same args)` inside one
    class (a different fact, owned by the held class).
    """

    module_projection_families = (
        ForwardingFacadeSiteFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(_class_family_index)
    restated = RestatedFact(
        fact="The forwarding members restate the held class's attribute and method set, so they silently go stale when the held class changes.",
        owner="The owner is the held class: consumers read it directly, or the facade is-a held class and inherits it.",
        factoring="Either consumers read the held object directly and the forwards are deleted, or, when the facade is-a the held thing, the held class becomes a parent and the forwards are deleted; never keep forwards for API compatibility.",
        operations=(InlineForwarderOperation,),
    )
    finding_spec = restated.spec(
        PatternId.FORWARDING_FACADE,
        "A facade forwards members to the object it holds",
        "consumers reading the held class directly, or the held class as a parent, with the forwards deleted",
        "a class holding an object in an attribute with two or more members that only forward to it: properties returning the held attribute's attribute, and methods returning the held attribute's method called with the member's own parameters",
        (CapabilityTag.NOMINAL_IDENTITY,),
        (ObservationTag.PROJECTION_HELPER,),
    )

    @staticmethod
    def forwards(sites: Sequence[RestatingSite]) -> list[RestatingSite]:
        return [
            site
            for site in sites
            if site.detail[0] != ForwardingFacadeSiteFamily.CLASS_SITE
        ]

    def restates(self, site: RestatingSite, context: CompactClassFamilyIndex) -> bool:
        """A member that overrides an ancestor or is overridden by any descendant
        is the family's polymorphic dispatch, not a pure forward: a receiver typed
        as the family reaches the overriding subclass through the MRO."""

        if site.detail[0] == ForwardingFacadeSiteFamily.CLASS_SITE:
            return True
        return not _participates_in_dispatch(context, site.file_path, site.symbol, site.detail[0])

    def admits(self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex) -> bool:
        return len(self.forwards(sites)) >= ForwardingFacadeSiteFamily.MIN_FORWARDS

    def describe(self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex) -> str:
        facade = sites[0]
        held_class = facade.detail[1]
        resolved = (
            f"of class `{held_class}`"
            if held_class
            else "of a class neither annotated nor constructed in the facade"
        )
        forwarded = [
            f"{site.detail[0]} -> {site.detail[2]}" for site in self.forwards(sites)
        ]
        return (
            f"`{facade.symbol}` holds `self.{facade.group}` ({resolved}) and forwards "
            f"{len(forwarded)} member(s) to it: {_listed(forwarded)}."
        )

    def evidence(
        self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex
    ) -> tuple[SourceLocation, ...]:
        facade, *members = sites
        return (
            facade.location,
            *(
                SourceLocation(
                    site.file_path, site.lineno, f"{site.symbol}.{site.detail[0]}"
                )
                for site in members
            ),
        )

    def finding_context(
        self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex
    ) -> dict[str, object]:
        return {"metrics": ForwardingFacadeMetrics(len(self.forwards(sites)))}


def _participates_in_dispatch(
    index: CompactClassFamilyIndex, file_path: str, qualname: str, member: str
) -> bool:
    """Whether the member overrides a declaration the class inherits or is
    overridden by any descendant in its subclass hierarchy; a class the index
    does not know is not proven free of dispatch."""

    symbol = index.symbol_for(file_path=file_path, qualname=qualname)
    if symbol is None:
        return True
    if index.overridden_declarations(symbol, member):
        return True
    classes = index.classes_by_symbol
    return any(
        (descendant := classes.get(desc_symbol)) is not None
        and member in descendant.member_binding_names
        for desc_symbol in index.descendant_symbols(symbol)
    )


class DeadModuleDetector(
    JoinedRestatedFactDetector[UnreachedModules, RestatingSite],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    NominalBoundaryConcept,
):
    """A scanned module that nothing imports and that is not an entry point."""

    module_projection_families = (DeadModuleSiteFamily, ModuleReferenceFamily)
    supports_focused_report_scope = True
    restated = RestatedFact(
        fact="No scanned module imports or names this module, so whatever it holds is a second copy of what its readers use instead, or nothing.",
        owner="The owner of its behaviour is the module the scan already imports; the dead module owns nothing.",
        factoring="Delete the module.",
        operations=(DissolveModuleOperation,),
    )
    finding_spec = restated.spec(
        PatternId.DEAD_MODULE,
        "A module nothing imports",
        "the module deleted, or imported by the entry point that needs it",
        "a scanned module no other scanned module imports or names, that is not __init__ or __main__, is declared by no pyproject entry point, is listed by no package-enumerating loader, and has no main guard",
        (),
        (ObservationTag.PARTIAL_VIEW,),
    )

    compact_shared_group_context_builder = staticmethod(_unreached_modules)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_sites = [
            site
            for m in target_modules
            for item in collect_family_items(m, DeadModuleSiteFamily)
            for site in item.sites
        ]
        if not target_sites:
            return []
        candidate_names = {site.group for site in target_sites}
        # Fast pass 1: check top-level `import` / `from ... import` AST statements only
        # on modules whose source actually mentions a remaining candidate's leaf name.
        remaining = set(candidate_names)
        leaf_by_name = {name: name.rsplit(".", 1)[-1] for name in remaining}
        for other in modules.modules:
            if not remaining:
                break
            other_mod = other.module_name
            src = other.source
            if not any(
                name != other_mod and leaf_by_name[name] in src for name in remaining
            ):
                continue
            for stmt in other.module.body:
                match stmt:
                    case ast.Import(names=aliases):
                        for alias in aliases:
                            if alias.name in remaining and alias.name != other_mod:
                                remaining.discard(alias.name)
                    case ast.ImportFrom(module=raw_mod, level=level, names=aliases):
                        resolved = (
                            other.module_path_identity.resolve_import_from_module(
                                imported_module=raw_mod,
                                level=level,
                            )
                        )
                        if resolved:
                            if resolved in remaining and resolved != other_mod:
                                remaining.discard(resolved)
                            for alias in aliases:
                                cand = f"{resolved}.{alias.name}"
                                if cand in remaining and cand != other_mod:
                                    remaining.discard(cand)
        if not remaining:
            return []
        # Fast pass 2: any other module naming/importing remaining candidates via
        # `ModuleReferenceFamily` (catches local imports & string module names).
        pass2_candidates = [
            (other, matching_names)
            for other in modules.modules
            if (
                matching_names := [
                    name
                    for name in remaining
                    if name != other.module_name and leaf_by_name[name] in other.source
                ]
            )
        ]
        if pass2_candidates:
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(
                    tuple(other for other, _ in pass2_candidates), ModuleReferenceFamily
                )
                for other, matching_names in pass2_candidates:
                    if not remaining:
                        break
                    for facts in collect_family_items(other, ModuleReferenceFamily):
                        reached = frozenset((*facts.imported, *facts.named))
                        for name in matching_names:
                            if name in reached:
                                remaining.discard(name)
        if not remaining:
            return []
        all_facts = tuple(
            facts
            for module in modules
            for facts in collect_family_items(module, ModuleReferenceFamily)
        )
        context = UnreachedModules.from_facts(all_facts)
        return self.findings_from_sites(target_sites, context)

    def admits(self, sites: Sequence[RestatingSite], context: UnreachedModules) -> bool:
        return sites[0].group in context.module_names

    def describe(
        self, sites: Sequence[RestatingSite], context: UnreachedModules
    ) -> str:
        return (
            f"`{sites[0].group}` ({sites[0].file_path}) is imported by no scanned "
            "module, named by no string, listed by no module loader, declared by no "
            "entry point, and has no main guard."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "dissolving a dead module requires source context and its path",
                (NeededInput.PROOF,),
            )
        operation = DissolveModuleOperation(
            target=SourceRewriteTarget(file_path=evidence.file_path),
            rationale="Nothing imports the module.",
        )
        try:
            operation.source_edits(context)
            operation.source_file_deletions(context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-dissolve-module",
                reason="Delete the module nothing imports.",
            ).with_operation(operation)
        )


_NON_STATE_BASE_NAMES: frozenset[str] = frozenset(
    {
        "builtins.object",
        "object",
        "abc.ABC",
        "ABC",
        "typing.Generic",
        "Generic",
        "typing.Protocol",
        "Protocol",
    }
)

_GENERIC_EXTERNAL_METHODS: frozenset[str] = frozenset(
    {
        "add",
        "addWidget",
        "append",
        "apply",
        "as_posix",
        "backward",
        "bfloat16",
        "blockSignals",
        "children",
        "clear",
        "clone",
        "close",
        "connect",
        "copy",
        "count",
        "cpu",
        "cuda",
        "decode",
        "deleteLater",
        "detach",
        "difference",
        "discard",
        "disconnect",
        "double",
        "emit",
        "encode",
        "endswith",
        "eval",
        "exists",
        "extend",
        "findChild",
        "findChildren",
        "float",
        "flush",
        "format",
        "get",
        "glob",
        "half",
        "hide",
        "index",
        "insert",
        "intersection",
        "isChecked",
        "items",
        "iterdir",
        "join",
        "keys",
        "layout",
        "load_state_dict",
        "lower",
        "mkdir",
        "modules",
        "move",
        "named_children",
        "named_modules",
        "objectName",
        "open",
        "parent",
        "pop",
        "property",
        "raise_",
        "read",
        "register_buffer",
        "register_parameter",
        "relative_to",
        "remove",
        "repaint",
        "replace",
        "requires_grad_",
        "resize",
        "resolve",
        "reverse",
        "rglob",
        "seek",
        "setChecked",
        "setEnabled",
        "setFocus",
        "setLayout",
        "setObjectName",
        "setParent",
        "setProperty",
        "setStyleSheet",
        "setText",
        "setToolTip",
        "setVisible",
        "show",
        "sort",
        "split",
        "startswith",
        "state_dict",
        "step",
        "strip",
        "text",
        "to",
        "to_empty",
        "train",
        "type",
        "union",
        "unlink",
        "update",
        "upper",
        "values",
        "with_name",
        "with_suffix",
        "write",
        "zero_grad",
    }
)


@dataclass(frozen=True)
class PartialPolicyBypassGroup:
    """One `(family_root, raw_method, policy_method)` pair where peer consumer(s)
    honor the family policy alongside `raw_method` while >= 2 consumers bypass it."""

    family_root: str
    family_qualname: str
    raw_method: str
    policy_method: str
    policy_location: SourceLocation
    adopters: tuple[SourceLocation, ...]
    bypassers: tuple[SourceLocation, ...]


@dataclass(frozen=True)
class PartialPolicyBypassContext:
    """All partial owner-policy bypass groups detected across the scan."""

    groups: tuple[PartialPolicyBypassGroup, ...]


def _partial_policy_bypass_context(
    projections_by_family: CompactProjectionGroups,
) -> PartialPolicyBypassContext:
    index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    scanned = index.classes_by_symbol

    def _has_external_base(lineage: frozenset[str]) -> bool:
        return any(
            ".".join(ref.resolved_parts) not in scanned
            and ".".join(ref.resolved_parts) not in _NON_STATE_BASE_NAMES
            for sym in lineage
            if sym in scanned
            for ref in scanned[sym].base_references
        )

    candidate_families: list[
        tuple[str, CompactIndexedClass, frozenset[str], frozenset[str], list[str]]
    ] = []
    candidate_family_symbols: set[str] = set()
    for root_sym in sorted(scanned):
        descendants = frozenset(
            sym for sym in index.descendant_symbols(root_sym) if sym in scanned
        )
        if not descendants:
            continue
        root_indexed = scanned[root_sym]
        ancestors = frozenset(
            sym for sym in index.ancestor_symbols(root_sym) if sym in scanned
        )
        family = frozenset((root_sym, *descendants))
        lineage = family | ancestors
        if not _has_external_base(lineage):
            continue

        ancestor_methods = frozenset(
            method_name
            for anc in ancestors
            for method_name in scanned[anc].method_names
        )
        # Polymorphic policy methods declared at `root_sym` and overridden by >= 1 descendant.
        policy_methods = sorted(
            method_name
            for method_name in root_indexed.method_names
            if not method_name.startswith("_")
            and method_name not in ancestor_methods
            and method_name not in _GENERIC_EXTERNAL_METHODS
            and any(method_name in scanned[desc].method_names for desc in descendants)
        )
        if not policy_methods:
            continue
        candidate_families.append(
            (root_sym, root_indexed, family, lineage, policy_methods)
        )
        candidate_family_symbols.update(family)

    if not candidate_families:
        return PartialPolicyBypassContext(())

    projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
    call_modules = ReceiverMethodCallSiteFamily.modules_in(projections_by_family)

    # Collect class `self.<method>` delegation graphs across all scanned modules.
    self_calls_by_class: dict[str, dict[str, frozenset[str]]] = {}
    for mod in call_modules:
        for profile in mod.class_self_calls:
            self_calls_by_class[profile.class_symbol] = {
                m: frozenset(calls) for m, calls in profile.method_self_calls
            }

    # Precompute declared members and policy-honoring method sets before resolving
    # any consumer site receiver types: a PartialPolicyBypassGroup requires >= 1
    # adopter site calling both a raw external method and a policy-honoring method.
    family_metadata: list[
        tuple[
            str,
            CompactIndexedClass,
            frozenset[str],
            frozenset[str],
            list[str],
            frozenset[str],
            dict[str, frozenset[str]],
            frozenset[str],
        ]
    ] = []
    families_by_symbol: dict[str, list[int]] = defaultdict(list)
    all_honoring_methods: set[str] = set()
    for root_sym, root_indexed, family, lineage, policy_methods in candidate_families:
        declared_members = frozenset(
            member
            for sym in lineage
            for member in scanned[sym].member_binding_names
        )
        reverse_self_edges: dict[str, set[str]] = defaultdict(set)
        for sym in lineage:
            for caller_method, callees in self_calls_by_class.get(sym, {}).items():
                for callee in callees:
                    reverse_self_edges[callee].add(caller_method)

        honoring_by_policy: dict[str, frozenset[str]] = {}
        family_honoring: set[str] = set()
        for policy in policy_methods:
            honoring: set[str] = {policy}
            worklist = [policy]
            while worklist:
                current = worklist.pop()
                for caller in reverse_self_edges.get(current, ()):
                    if caller not in honoring:
                        honoring.add(caller)
                        worklist.append(caller)
            frozen_honoring = frozenset(honoring)
            honoring_by_policy[policy] = frozen_honoring
            family_honoring.update(frozen_honoring)

        fam_idx = len(family_metadata)
        family_metadata.append(
            (
                root_sym,
                root_indexed,
                family,
                lineage,
                policy_methods,
                declared_members,
                honoring_by_policy,
                frozenset(family_honoring),
            )
        )
        all_honoring_methods.update(family_honoring)
        for sym in family:
            families_by_symbol[sym].append(fam_idx)

    if not all_honoring_methods:
        return PartialPolicyBypassContext(())

    typing = DeclaredReceiverTyping.from_projections(projections, index)

    # Phase 2 (adopter-first): only resolve receiver types on sites that call at
    # least one policy-honoring method across any candidate family. This finds
    # every possible adopter AND every function-level policy-honoring suppression
    # (`fn_honored_methods`) while skipping 95-100% of unrelated consumer sites.
    resolved_honoring_sites: dict[tuple[int, int], frozenset[str]] = {}
    fn_honored_methods: dict[tuple[int, tuple[str, str]], set[str]] = defaultdict(set)
    adopters_by_triple: dict[
        tuple[int, str, str], dict[tuple[str, str], SourceLocation]
    ] = defaultdict(dict)
    active_raw_methods_by_family: dict[int, set[str]] = defaultdict(set)
    active_policies_by_family_raw: dict[tuple[int, str], set[str]] = defaultdict(set)

    for mod_idx, mod in enumerate(call_modules):
        for site_idx, site in enumerate(mod.sites):
            if not any(m in all_honoring_methods for m, _ in site.called_methods):
                continue
            inst_syms = site.owner.instance_class_symbols(typing)
            if not inst_syms:
                continue
            sym_set = frozenset(inst_syms)
            if sym_set.isdisjoint(candidate_family_symbols):
                continue
            resolved_honoring_sites[(mod_idx, site_idx)] = sym_set
            method_map = dict(site.called_methods)
            fn_key = (site.file_path, site.symbol)

            matching_fam_indices: set[int] = set()
            for sym in sym_set:
                matching_fam_indices.update(families_by_symbol.get(sym, ()))
            for fam_idx in matching_fam_indices:
                (
                    _root_sym,
                    _root_indexed,
                    family,
                    lineage,
                    policy_methods,
                    declared_members,
                    honoring_by_policy,
                    fam_honoring_set,
                ) = family_metadata[fam_idx]
                if not (sym_set <= family):
                    continue
                if site.enclosing_class_symbol in lineage:
                    continue
                hit_honoring = fam_honoring_set.intersection(method_map)
                if not hit_honoring:
                    continue
                fn_honored_methods[(fam_idx, fn_key)].update(hit_honoring)
                raw_methods = [
                    method_name
                    for method_name in method_map
                    if method_name not in declared_members
                    and method_name not in _GENERIC_EXTERNAL_METHODS
                ]
                if not raw_methods:
                    continue
                for policy in policy_methods:
                    if honoring_by_policy[policy].intersection(hit_honoring):
                        for raw_method in raw_methods:
                            loc = SourceLocation(
                                site.file_path, method_map[raw_method], site.symbol
                            )
                            adopters_by_triple[(fam_idx, raw_method, policy)].setdefault(
                                fn_key, loc
                            )
                            active_raw_methods_by_family[fam_idx].add(raw_method)
                            active_policies_by_family_raw[(fam_idx, raw_method)].add(
                                policy
                            )

    if not adopters_by_triple:
        return PartialPolicyBypassContext(())

    # Phase 3 (bypassers): only resolve sites calling a raw method that already
    # has >= 1 confirmed adopter in some candidate family.
    all_active_raw_methods: frozenset[str] = frozenset(
        raw_method
        for methods in active_raw_methods_by_family.values()
        for raw_method in methods
    )
    active_families = frozenset(active_raw_methods_by_family)
    active_family_symbols = frozenset(
        sym
        for fam_idx in active_families
        for sym in family_metadata[fam_idx][2]
    )
    bypassers_by_triple: dict[
        tuple[int, str, str], dict[tuple[str, str], SourceLocation]
    ] = defaultdict(dict)

    for mod_idx, mod in enumerate(call_modules):
        for site_idx, site in enumerate(mod.sites):
            if not any(m in all_active_raw_methods for m, _ in site.called_methods):
                continue
            sym_set_cached = resolved_honoring_sites.get((mod_idx, site_idx))
            if sym_set_cached is None:
                inst_syms = site.owner.instance_class_symbols(typing)
                if not inst_syms:
                    continue
                sym_set_cached = frozenset(inst_syms)
            if sym_set_cached.isdisjoint(active_family_symbols):
                continue
            method_map = dict(site.called_methods)
            fn_key = (site.file_path, site.symbol)

            matching_fam_indices = set()
            for sym in sym_set_cached:
                for fam_idx in families_by_symbol.get(sym, ()):
                    if fam_idx in active_families:
                        matching_fam_indices.add(fam_idx)
            for fam_idx in matching_fam_indices:
                (
                    _root_sym,
                    _root_indexed,
                    family,
                    lineage,
                    _policy_methods,
                    _declared_members,
                    honoring_by_policy,
                    _family_honoring,
                ) = family_metadata[fam_idx]
                if not (sym_set_cached <= family):
                    continue
                if site.enclosing_class_symbol in lineage:
                    continue
                fam_active_raws = active_raw_methods_by_family[fam_idx]
                fn_honored: set[str] | frozenset[str] = fn_honored_methods.get(
                    (fam_idx, fn_key), frozenset()
                )
                for raw_method in method_map:
                    if raw_method not in fam_active_raws:
                        continue
                    loc = SourceLocation(
                        site.file_path, method_map[raw_method], site.symbol
                    )
                    for policy in active_policies_by_family_raw[(fam_idx, raw_method)]:
                        policy_honoring = honoring_by_policy[policy]
                        if not policy_honoring.intersection(
                            method_map
                        ) and not policy_honoring.intersection(fn_honored):
                            bypassers_by_triple[(fam_idx, raw_method, policy)].setdefault(
                                fn_key, loc
                            )

    groups: list[PartialPolicyBypassGroup] = []
    for fam_idx, (
        root_sym,
        root_indexed,
        _family,
        _lineage,
        policy_methods,
        _declared_members,
        _honoring_by_policy,
        _family_honoring,
    ) in enumerate(family_metadata):
        fam_active_raws_opt = active_raw_methods_by_family.get(fam_idx)
        if not fam_active_raws_opt:
            continue
        for raw_method in sorted(fam_active_raws_opt):
            for policy in policy_methods:
                adopter_by_fn = adopters_by_triple.get((fam_idx, raw_method, policy))
                if not adopter_by_fn:
                    continue
                bypasser_by_fn = dict(
                    bypassers_by_triple.get((fam_idx, raw_method, policy), {})
                )
                for fn_key in adopter_by_fn:
                    bypasser_by_fn.pop(fn_key, None)
                if len(adopter_by_fn) >= 1 and len(bypasser_by_fn) >= 2:
                    groups.append(
                        PartialPolicyBypassGroup(
                            family_root=root_sym,
                            family_qualname=root_indexed.qualname,
                            raw_method=raw_method,
                            policy_method=policy,
                            policy_location=SourceLocation(
                                root_indexed.file_path,
                                root_indexed.line,
                                f"{root_indexed.qualname}.{policy}",
                            ),
                            adopters=tuple(
                                adopter_by_fn[k] for k in sorted(adopter_by_fn)
                            ),
                            bypassers=tuple(
                                bypasser_by_fn[k] for k in sorted(bypasser_by_fn)
                            ),
                        )
                    )

    return PartialPolicyBypassContext(tuple(groups))


class PartialPolicyBypassDetector(
    JoinedRestatedFactDetector[PartialPolicyBypassContext, ReceiverMethodCallSite]
):
    """External consumers calling an external-base raw-state method on an owned
    family while bypassing a polymorphic policy method that peer consumers honor."""

    module_projection_families = (
        ReceiverMethodCallSiteFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    restated = RestatedFact(
        fact=(
            "These consumers reach around the family's polymorphic policy through an "
            "external base escape hatch, so policy updates apply only to adopting sites "
            "while bypassing sites silently use raw defaults."
        ),
        owner="The owned class family should expose one complete consumer entrypoint that bundles the raw state with its policy.",
        factoring=(
            "Declare one policy-complete method on the family root (or route every "
            "consumer through the policy method) and replace every raw-state bypass."
        ),
    )
    finding_spec = restated.spec(
        PatternId.PARTIAL_POLICY_BYPASS,
        "Consumers bypass an owned family's polymorphic policy via an external base method",
        "one complete entrypoint on the owned family replacing every raw-state bypass",
        (
            "a scanned class family inheriting an external base with a polymorphic policy "
            "method declared on >= 2 classes, where >= 1 external consumer pairs an "
            "external-base method with that policy (or a delegator) while >= 2 other "
            "external consumers call the external-base method without it"
        ),
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    compact_shared_group_context_builder = staticmethod(_partial_policy_bypass_context)

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        index = scope_context.class_index
        scanned = index.classes_by_symbol
        target_paths = scope_context.target_file_paths

        def _has_external_base(lineage: frozenset[str]) -> bool:
            return any(
                ".".join(ref.resolved_parts) not in scanned
                and ".".join(ref.resolved_parts) not in _NON_STATE_BASE_NAMES
                for sym in lineage
                if sym in scanned
                for ref in scanned[sym].base_references
            )

        candidate_families: list[tuple[str, frozenset[str], frozenset[str], list[str]]] = []
        for root_sym in sorted(scanned):
            descendants = frozenset(
                sym for sym in index.descendant_symbols(root_sym) if sym in scanned
            )
            if not descendants:
                continue
            ancestors = frozenset(
                sym for sym in index.ancestor_symbols(root_sym) if sym in scanned
            )
            family = frozenset((root_sym, *descendants))
            lineage = family | ancestors
            if not _has_external_base(lineage):
                continue
            ancestor_methods = frozenset(
                method_name
                for anc in ancestors
                for method_name in scanned[anc].method_names
            )
            policy_methods = sorted(
                method_name
                for method_name in scanned[root_sym].method_names
                if not method_name.startswith("_")
                and method_name not in ancestor_methods
                and method_name not in _GENERIC_EXTERNAL_METHODS
                and any(method_name in scanned[desc].method_names for desc in descendants)
            )
            if policy_methods:
                candidate_families.append((root_sym, family, lineage, policy_methods))
        if not candidate_families:
            return {}

        target_call_modules = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                ReceiverMethodCallSiteFamily, ()
            )
            if isinstance(item, ReceiverMethodCallModule)
        )
        root_in_target = {
            root_sym
            for root_sym, _fam, _lin, _pms in candidate_families
            if scanned[root_sym].file_path in target_paths
        }
        candidate_target_sites = tuple(
            (site, non_generic)
            for mod in target_call_modules
            for site in mod.sites
            if (
                non_generic := frozenset(
                    name
                    for name, _line in site.called_methods
                    if name not in _GENERIC_EXTERNAL_METHODS
                )
            )
        )
        if not root_in_target and not candidate_target_sites:
            return {}
        if root_in_target:
            return None

        typing = DeclaredReceiverTyping.from_projections(
            scope_context.class_projections, index
        )
        container_stub_roots = frozenset(
            ("builtins", "typing", "typing_extensions", "collections")
        )
        candidate_ext_roots = frozenset(
            ref.resolved_parts[0]
            for _r, _f, lin, _pms in candidate_families
            for sym in lin
            if sym in scanned
            for ref in scanned[sym].base_references
            if ref.resolved_parts
        )
        target_typing = typing.scanned_instance_typing(
            allowed_stub_roots=container_stub_roots | candidate_ext_roots
        )
        owner_syms_cache: dict[object, frozenset[str]] = {}
        target_site_records: list[
            tuple[ReceiverMethodCallSite, frozenset[str], frozenset[str]]
        ] = []
        for site, non_generic in candidate_target_sites:
            cached_syms = owner_syms_cache.get(site.owner)
            if cached_syms is None:
                inst_syms = site.owner.instance_class_symbols(target_typing)
                cached_syms = frozenset(inst_syms) if inst_syms else frozenset()
                owner_syms_cache[site.owner] = cached_syms
            if cached_syms:
                target_site_records.append((site, cached_syms, non_generic))

        req_mods = set(scope_context.target_module_names)
        watch_methods: set[str] = set()
        has_active = False
        for root_sym, family, lineage, _policy_methods in candidate_families:
            declared_members = frozenset(
                member
                for sym in lineage
                for member in scanned[sym].member_binding_names
            )
            target_raw_methods = frozenset(
                method_name
                for site, sym_set, called_names in target_site_records
                if sym_set <= family and site.enclosing_class_symbol not in lineage
                for method_name in called_names
                if method_name not in declared_members
                and method_name not in _GENERIC_EXTERNAL_METHODS
            )
            if not target_raw_methods:
                continue
            has_active = True
            watch_methods.update(target_raw_methods)
            for sym in lineage:
                indexed = scanned.get(sym)
                if indexed is not None:
                    req_mods.add(indexed.module_name)
        if not has_active:
            return {}
        watch_pattern = re.compile(
            r"\.\s*(?:" + "|".join(re.escape(name) for name in sorted(watch_methods)) + r")\b"
        )
        for mod_name, source in scope_context.sources_by_mod.items():
            if (
                mod_name not in req_mods
                and "(" in source
                and watch_pattern.search(source) is not None
            ):
                req_mods.add(mod_name)
        return {ReceiverMethodCallSiteFamily: frozenset(req_mods)}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        index = CompactClassFamilyIndex.from_modules(modules.modules)
        scanned = index.classes_by_symbol

        def _has_external_base(lineage: frozenset[str]) -> bool:
            return any(
                ".".join(ref.resolved_parts) not in scanned
                and ".".join(ref.resolved_parts) not in _NON_STATE_BASE_NAMES
                for sym in lineage
                if sym in scanned
                for ref in scanned[sym].base_references
            )

        candidate_families: list[tuple[str, frozenset[str], frozenset[str], list[str]]] = []
        for root_sym in sorted(scanned):
            descendants = frozenset(
                sym for sym in index.descendant_symbols(root_sym) if sym in scanned
            )
            if not descendants:
                continue
            ancestors = frozenset(
                sym for sym in index.ancestor_symbols(root_sym) if sym in scanned
            )
            family = frozenset((root_sym, *descendants))
            lineage = family | ancestors
            if not _has_external_base(lineage):
                continue
            ancestor_methods = frozenset(
                method_name
                for anc in ancestors
                for method_name in scanned[anc].method_names
            )
            policy_methods = sorted(
                method_name
                for method_name in scanned[root_sym].method_names
                if not method_name.startswith("_")
                and method_name not in ancestor_methods
                and method_name not in _GENERIC_EXTERNAL_METHODS
                and any(method_name in scanned[desc].method_names for desc in descendants)
            )
            if policy_methods:
                candidate_families.append((root_sym, family, lineage, policy_methods))
        if not candidate_families:
            return []

        target_call_modules = tuple(
            item
            for m in target_modules
            for item in collect_family_items(m, ReceiverMethodCallSiteFamily)
        )
        root_in_target = {
            root_sym
            for root_sym, _fam, _lin, _pms in candidate_families
            if scanned[root_sym].file_path in target_paths
        }
        has_target_sites = any(mod.sites for mod in target_call_modules)
        if not root_in_target and not has_target_sites:
            return []

        typing = DeclaredReceiverTyping.from_modules(modules, index)
        container_stub_roots = frozenset(
            ("builtins", "typing", "typing_extensions", "collections")
        )
        candidate_ext_roots = frozenset(
            ref.resolved_parts[0]
            for _r, _f, lin, _pms in candidate_families
            for sym in lin
            if sym in scanned
            for ref in scanned[sym].base_references
            if ref.resolved_parts
        )
        target_typing = typing.scanned_instance_typing(
            allowed_stub_roots=container_stub_roots | candidate_ext_roots
        )

        target_site_records: list[
            tuple[ReceiverMethodCallSite, frozenset[str], frozenset[str]]
        ] = []
        for mod in target_call_modules:
            for site in mod.sites:
                inst_syms = site.owner.instance_class_symbols(target_typing)
                if inst_syms:
                    target_site_records.append(
                        (
                            site,
                            frozenset(inst_syms),
                            frozenset(name for name, _line in site.called_methods),
                        )
                    )

        active_families: list[
            tuple[str, frozenset[str], frozenset[str], list[str], frozenset[str] | None]
        ] = []
        for entry in candidate_families:
            root_sym, family, lineage, policy_methods = entry
            if root_sym in root_in_target:
                active_families.append((root_sym, family, lineage, policy_methods, None))
                continue
            declared_members = frozenset(
                member
                for sym in lineage
                for member in scanned[sym].member_binding_names
            )
            target_raw_methods = frozenset(
                method_name
                for site, sym_set, called_names in target_site_records
                if sym_set <= family and site.enclosing_class_symbol not in lineage
                for method_name in called_names
                if method_name not in declared_members
                and method_name not in _GENERIC_EXTERNAL_METHODS
            )
            if target_raw_methods:
                active_families.append(
                    (root_sym, family, lineage, policy_methods, target_raw_methods)
                )
        if not active_families:
            return []

        active_ext_roots = frozenset(
            ref.resolved_parts[0]
            for _r, _f, lin, _pms, _traw in active_families
            for sym in lin
            if sym in scanned
            for ref in scanned[sym].base_references
            if ref.resolved_parts
        )
        repo_typing = typing.scanned_instance_typing(
            allowed_stub_roots=container_stub_roots | active_ext_roots
        )

        # Phase 1: load self-call profiles only from modules declaring classes in
        # active lineages so we know every honoring method before scanning consumers.
        lineage_paths = frozenset(
            scanned[sym].file_path
            for _r, _f, lin, _pms, _traw in active_families
            for sym in lin
            if sym in scanned
        )
        call_modules_by_path: dict[str, tuple[ReceiverMethodCallModule, ...]] = {}
        with suspend_cyclic_gc():
            lineage_parsed = tuple(
                m for m in modules.modules if m.file_path in lineage_paths
            )
            if lineage_parsed:
                CollectedFamilyCacheContext.preload_family_batches(
                    lineage_parsed, ReceiverMethodCallSiteFamily
                )
                for m in lineage_parsed:
                    call_modules_by_path[m.file_path] = tuple(
                        collect_family_items(m, ReceiverMethodCallSiteFamily)
                    )
            self_calls_by_class: dict[str, dict[str, frozenset[str]]] = {}
            for mods_tuple in call_modules_by_path.values():
                for mod in mods_tuple:
                    for profile in mod.class_self_calls:
                        self_calls_by_class[profile.class_symbol] = {
                            m_name: frozenset(calls)
                            for m_name, calls in profile.method_self_calls
                        }

            honoring_by_root: dict[str, dict[str, frozenset[str]]] = {}
            declared_members_by_root: dict[str, frozenset[str]] = {}
            all_honoring_methods: set[str] = set()
            for root_sym, _fam, lineage, policy_methods, _traw in active_families:
                declared_members_by_root[root_sym] = frozenset(
                    member
                    for sym in lineage
                    for member in scanned[sym].member_binding_names
                )
                reverse_self_edges: dict[str, set[str]] = defaultdict(set)
                for sym in lineage:
                    for caller_method, callees in self_calls_by_class.get(
                        sym, {}
                    ).items():
                        for callee in callees:
                            reverse_self_edges[callee].add(caller_method)
                per_policy: dict[str, frozenset[str]] = {}
                for policy in policy_methods:
                    honoring: set[str] = {policy}
                    worklist = [policy]
                    while worklist:
                        current = worklist.pop()
                        for caller in reverse_self_edges.get(current, ()):
                            if caller not in honoring:
                                honoring.add(caller)
                                worklist.append(caller)
                    per_policy[policy] = frozenset(honoring)
                    all_honoring_methods.update(honoring)
                honoring_by_root[root_sym] = per_policy

            # Phase 2: adopters must call a honoring method AND a raw method on the
            # same receiver site. Load only modules mentioning an active honoring
            # method and type only sites that call >= 2 methods including one.
            adopter_parsed = tuple(
                m
                for m in modules.modules
                if any(name in m.source for name in all_honoring_methods)
            )
            missing_adopter_parsed = tuple(
                m for m in adopter_parsed if m.file_path not in call_modules_by_path
            )
            if missing_adopter_parsed:
                CollectedFamilyCacheContext.preload_family_batches(
                    missing_adopter_parsed, ReceiverMethodCallSiteFamily
                )
                for m in missing_adopter_parsed:
                    call_modules_by_path[m.file_path] = tuple(
                        collect_family_items(m, ReceiverMethodCallSiteFamily)
                    )

            active_member_syms = frozenset(
                sym
                for _root, family, _lin, _pms, _traw in active_families
                for sym in family
            )
            owner_syms_cache: dict[object, frozenset[str]] = {}

            def _owner_syms(owner: object) -> frozenset[str]:
                cached = owner_syms_cache.get(owner)
                if cached is not None:
                    return cached
                inst_syms = owner.instance_class_symbols(repo_typing)  # type: ignore[attr-defined]
                resolved = frozenset(inst_syms) if inst_syms else frozenset()
                owner_syms_cache[owner] = resolved
                return resolved

            adopter_raw_by_root: dict[str, set[str]] = defaultdict(set)
            for m in adopter_parsed:
                for mod in call_modules_by_path[m.file_path]:
                    for site in mod.sites:
                        if len(site.called_methods) < 2:
                            continue
                        called_names = {name for name, _line in site.called_methods}
                        if not called_names.intersection(all_honoring_methods):
                            continue
                        sym_set = _owner_syms(site.owner)
                        if not sym_set or not (sym_set & active_member_syms):
                            continue
                        for (
                            root_sym,
                            family,
                            lineage,
                            policy_methods,
                            target_raws,
                        ) in active_families:
                            if not (sym_set <= family):
                                continue
                            if site.enclosing_class_symbol in lineage:
                                continue
                            per_policy = honoring_by_root[root_sym]
                            if not any(
                                per_policy[p].intersection(called_names)
                                for p in policy_methods
                            ):
                                continue
                            declared_members = declared_members_by_root[root_sym]
                            for method_name in called_names:
                                if (
                                    method_name not in declared_members
                                    and method_name not in _GENERIC_EXTERNAL_METHODS
                                    and (
                                        target_raws is None
                                        or method_name in target_raws
                                    )
                                ):
                                    adopter_raw_by_root[root_sym].add(method_name)

            surviving_families = [
                entry
                for entry in active_families
                if adopter_raw_by_root.get(entry[0])
            ]
            if not surviving_families:
                return []

            # Phase 3: load only modules mentioning a surviving raw method that has
            # >= 1 adopter, and type only sites calling a surviving raw or honoring method.
            surviving_raw_methods = frozenset(
                raw
                for root_sym, _f, _l, _p, _t in surviving_families
                for raw in adopter_raw_by_root[root_sym]
            )
            surviving_honoring_methods = frozenset(
                h
                for root_sym, _f, _l, pms, _t in surviving_families
                for p in pms
                for h in honoring_by_root[root_sym][p]
            )
            watched_site_methods = surviving_raw_methods | surviving_honoring_methods
            surviving_member_syms = frozenset(
                sym
                for _root, family, _lin, _pms, _traw in surviving_families
                for sym in family
            )
            bypasser_parsed = tuple(
                m
                for m in modules.modules
                if any(name in m.source for name in surviving_raw_methods)
            )
            missing_bypasser_parsed = tuple(
                m for m in bypasser_parsed if m.file_path not in call_modules_by_path
            )
            if missing_bypasser_parsed:
                CollectedFamilyCacheContext.preload_family_batches(
                    missing_bypasser_parsed, ReceiverMethodCallSiteFamily
                )
                for m in missing_bypasser_parsed:
                    call_modules_by_path[m.file_path] = tuple(
                        collect_family_items(m, ReceiverMethodCallSiteFamily)
                    )

            instance_sites: list[
                tuple[ReceiverMethodCallSite, frozenset[str], dict[str, int]]
            ] = []
            sites_by_symbol: dict[str, list[int]] = defaultdict(list)
            for m in bypasser_parsed:
                for mod in call_modules_by_path[m.file_path]:
                    for site in mod.sites:
                        if not any(
                            name in watched_site_methods
                            for name, _line in site.called_methods
                        ):
                            continue
                        sym_set = _owner_syms(site.owner)
                        if not sym_set or not (sym_set & surviving_member_syms):
                            continue
                        idx_pos = len(instance_sites)
                        instance_sites.append((site, sym_set, dict(site.called_methods)))
                        for sym in sym_set:
                            sites_by_symbol[sym].append(idx_pos)
        if not instance_sites:
            return []

        groups: list[PartialPolicyBypassGroup] = []
        for (
            root_sym,
            family,
            lineage,
            policy_methods,
            _target_raws,
        ) in surviving_families:
            root_indexed = scanned[root_sym]
            candidate_indices: set[int] = set()
            for sym in family:
                candidate_indices.update(sites_by_symbol.get(sym, ()))
            family_sites: list[tuple[ReceiverMethodCallSite, dict[str, int]]] = []
            for idx_pos in sorted(candidate_indices):
                site, sym_set, method_map = instance_sites[idx_pos]
                if not (sym_set <= family):
                    continue
                if site.enclosing_class_symbol in lineage:
                    continue
                family_sites.append((site, method_map))
            if len(family_sites) < 3:
                continue
            declared_members = declared_members_by_root[root_sym]
            honoring_by_policy = honoring_by_root[root_sym]
            allowed_raws = adopter_raw_by_root[root_sym]
            fn_all_methods: dict[tuple[str, str], set[str]] = defaultdict(set)
            raw_sites_by_method: dict[
                str, list[tuple[ReceiverMethodCallSite, dict[str, int]]]
            ] = defaultdict(list)
            for site, method_map in family_sites:
                fn_all_methods[(site.file_path, site.symbol)].update(method_map)
                for method_name in method_map:
                    if (
                        method_name in allowed_raws
                        and method_name not in declared_members
                        and method_name not in _GENERIC_EXTERNAL_METHODS
                    ):
                        raw_sites_by_method[method_name].append((site, method_map))
            for raw_method in sorted(raw_sites_by_method):
                raw_sites = raw_sites_by_method[raw_method]
                if len({(s.file_path, s.symbol) for s, _ in raw_sites}) < 3:
                    continue
                for policy in policy_methods:
                    honoring_methods = honoring_by_policy[policy]
                    adopter_by_fn: dict[tuple[str, str], SourceLocation] = {}
                    bypasser_by_fn: dict[tuple[str, str], SourceLocation] = {}
                    for site, method_map in raw_sites:
                        fn_key = (site.file_path, site.symbol)
                        loc = SourceLocation(
                            site.file_path, method_map[raw_method], site.symbol
                        )
                        if honoring_methods.intersection(method_map):
                            adopter_by_fn.setdefault(fn_key, loc)
                        elif not honoring_methods.intersection(fn_all_methods[fn_key]):
                            bypasser_by_fn.setdefault(fn_key, loc)
                    for fn_key in adopter_by_fn:
                        bypasser_by_fn.pop(fn_key, None)
                    if len(adopter_by_fn) >= 1 and len(bypasser_by_fn) >= 2:
                        groups.append(
                            PartialPolicyBypassGroup(
                                family_root=root_sym,
                                family_qualname=root_indexed.qualname,
                                raw_method=raw_method,
                                policy_method=policy,
                                policy_location=SourceLocation(
                                    root_indexed.file_path,
                                    root_indexed.line,
                                    f"{root_indexed.qualname}.{policy}",
                                ),
                                adopters=tuple(
                                    adopter_by_fn[k] for k in sorted(adopter_by_fn)
                                ),
                                bypassers=tuple(
                                    bypasser_by_fn[k] for k in sorted(bypasser_by_fn)
                                ),
                            )
                        )
        context = PartialPolicyBypassContext(tuple(groups))
        return [
            finding
            for finding in self._findings_from_compact_projection_groups_context(
                {}, context, DetectorConfig()
            )
            if any(loc.file_path in target_paths for loc in finding.evidence)
        ]

    def describe(
        self,
        sites: Sequence[ReceiverMethodCallSite],
        context: PartialPolicyBypassContext,
    ) -> str:
        del sites, context
        return ""

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: PartialPolicyBypassContext,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del projections_by_family, config
        findings: list[RefactorFinding] = []
        for group in context.groups:
            adopter_list = _listed(
                f"`{loc.symbol}` ({loc.file_path}:{loc.line})" for loc in group.adopters
            )
            bypasser_list = _listed(
                f"`{loc.symbol}` ({loc.file_path}:{loc.line})" for loc in group.bypassers
            )
            summary = (
                f"{len(group.bypassers)} consumer(s) call `.{group.raw_method}()` on "
                f"`{group.family_qualname}` without consulting polymorphic policy "
                f"`.{group.policy_method}()` ({bypasser_list}), while peer consumer(s) "
                f"{adopter_list} pair `.{group.raw_method}()` with `.{group.policy_method}()`. "
                f"{self.restated.fact} "
                f"Owner: `{group.family_qualname}` ({group.policy_location.file_path}:{group.policy_location.line}). "
                f"Factoring: {self.restated.factoring} {self.restated.recipe_status}"
            )
            findings.append(
                self.build_finding(
                    summary,
                    (*group.bypassers, group.policy_location),
                    authority_evidence=group.policy_location,
                )
            )
        return findings


__all__ = (
    "AbsentAttributeProbeDetector",
    "AttributeReach",
    "DeadModuleDetector",
    "ExactKeySetDetector",
    "ForeignAbsenceProbeDetector",
    "ForwardingFacadeDetector",
    "LegacyPathMarkerDetector",
    "NamedAttributeDetector",
    "PartialPolicyBypassDetector",
    "StringKindDispatchDetector",
)
