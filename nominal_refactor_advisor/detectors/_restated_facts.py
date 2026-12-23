from __future__ import annotations
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
import ast
import hashlib
import importlib
import os
import pickle
import re
import sys
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Generic, TypeVar, cast
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModuleSet, PythonSourcePathDiscovery, PythonSourcePathPolicy, _walk_nodes, collect_family_items, suspend_cyclic_gc, walk_function_body_nodes
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassProjectionFamily, ModuleClassTypingProjection, ProvedUnbound
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import CompactModuleProjectionDetectorMixin, CompactMultiModuleProjectionDetectorMixin, CompactProjectionGroupContextCacheKey, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, ImpureFocusedCompactProjectionMixin, IssueDetector, high_confidence_certified_spec
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.models import DispatchCountMetrics, ForeignAbsenceProbeMetrics, ForwardingFacadeMetrics, OwnTypeTestMetrics, RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_families import FieldObservationFamily, TypeTestModuleFamily, resolve_declared_union_type_aliases
from nominal_refactor_advisor.observation_shapes import DeclaredClassScope, RestatingSite, TypeTestShape
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.probe_owner import InferredReceiverType, ProbeOwnerContext, ScannedClasses
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.absent_attribute_probe import _ABSENT_SUMMARY_GROUP_RE, FoldAbsentAttributeProbeOperation, FoldAbsentAttributeProbeProof
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.coincident_spelling import ModuleSpellings, RealignCoincidentSpellingOperation, SpellingOwner, class_target, declared_spelling
from nominal_refactor_advisor.refactors.direct_attribute_access import _SUMMARY_GROUP_RE, DirectAttributeAccessOperation, DirectAttributeAccessProof
from nominal_refactor_advisor.refactors.dispatch_polymorphism import DispatchToPolymorphismOperation, LiteralDispatchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.erased_decode_record import ErasedDecodeRecordFindingRecipeSynthesizer, TypeErasedDecodeRecordOperation
from nominal_refactor_advisor.refactors.exact_key_set import DeriveExactKeySetOperation, ExactKeySetDerivationProof, _extract_set_literal_node, matching_dataclass_authorities, matching_declared_family_authorities
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, PrewarmTypeCheckerMixin, PrimaryEvidenceActionKeysMixin, SingleEvidenceSiteFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.foreign_absence_branch import PushForeignAbsenceBranchOperation
from nominal_refactor_advisor.refactors.function_operations import InlineForwarderOperation
from nominal_refactor_advisor.refactors.module_collapse import DeleteDeadModuleOperation
from nominal_refactor_advisor.refactors.module_move import DissolveModuleOperation
from nominal_refactor_advisor.refactors.optional_ast_field import OptionalAstFieldDecoder, RouteOptionalAstFieldProbesOperation
from nominal_refactor_advisor.refactors.restated_fact_recipes import ForwarderInlineFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.target_deletion import EraseDeadCompatibilityOperation
from nominal_refactor_advisor.refactors.type_test_dispatch import OwnTypeTestFindingRecipeSynthesizer, PushTypeTestDispatchOperation
from nominal_refactor_advisor.restated_fact_observations import DeadModuleSiteFamily, ErasedRecordSite, ErasedRecordSiteFamily, ExactKeySetSiteFamily, ForeignAbsenceSite, ForeignAbsenceSiteFamily, ForwardingFacadeSiteFamily, LegacyMarkerSiteFamily, ModuleReferenceFacts, ModuleReferenceFamily, NamedAttributeSite, NamedAttributeSiteFamily, ReceiverMethodCallModule, ReceiverMethodCallSite, ReceiverMethodCallSiteFamily, ReferenceIndex, RestatingSiteFamily, RestatingSiteModule, StringDispatchSiteFamily, UnreachedModules, is_dunder
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.type_checker_session import SourceFiles, SourceTexts, TypeCheckerSession, TypeCheckerSources
from nominal_refactor_advisor.refactors.foreign_absence_branch import AbsenceBranchSite, ForeignAbsenceBranchProof, _AST_MODULE_NAMES, _non_none_callee_names, find_absence_branch_site
from nominal_refactor_advisor.refactors.optional_ast_field import OptionalAstFieldDecoderFindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry
from nominal_refactor_advisor.refactors.type_test_dispatch import TypeTestDispatchProof
ContextT = TypeVar('ContextT')
SiteT = TypeVar('SiteT', bound=RestatingSite)
LISTED_SITES = 8
EVIDENCED_CONSUMERS = 25
_NON_STATE_BASE_NAMES: frozenset[str] = frozenset({'builtins.object', 'object', 'abc.ABC', 'ABC', 'typing.Generic', 'Generic', 'typing.Protocol', 'Protocol'})
_GENERIC_EXTERNAL_METHODS: frozenset[str] = frozenset({'add', 'addWidget', 'append', 'apply', 'as_posix', 'backward', 'bfloat16', 'blockSignals', 'children', 'clear', 'clone', 'close', 'connect', 'copy', 'count', 'cpu', 'cuda', 'decode', 'deleteLater', 'detach', 'difference', 'discard', 'disconnect', 'double', 'emit', 'encode', 'endswith', 'eval', 'exists', 'extend', 'findChild', 'findChildren', 'float', 'flush', 'format', 'get', 'glob', 'half', 'hide', 'index', 'insert', 'intersection', 'isChecked', 'items', 'iterdir', 'join', 'keys', 'layout', 'load_state_dict', 'lower', 'mkdir', 'modules', 'move', 'named_children', 'named_modules', 'objectName', 'open', 'parent', 'pop', 'property', 'raise_', 'read', 'register_buffer', 'register_parameter', 'relative_to', 'remove', 'repaint', 'replace', 'requires_grad_', 'resize', 'resolve', 'reverse', 'rglob', 'seek', 'setChecked', 'setEnabled', 'setFocus', 'setLayout', 'setObjectName', 'setParent', 'setProperty', 'setStyleSheet', 'setText', 'setToolTip', 'setVisible', 'show', 'sort', 'split', 'startswith', 'state_dict', 'step', 'strip', 'text', 'to', 'to_empty', 'train', 'type', 'union', 'unlink', 'update', 'upper', 'values', 'with_name', 'with_suffix', 'write', 'zero_grad'})

def _enclosing_project_consumers_outside_scan(snapshot: CodemodSourceSnapshot, target_file_path: str, name: str) -> tuple[tuple[str, int], ...]:
    target_path = Path(target_file_path)
    if not target_path.is_file(): return ()
    root = pyproject.parent.resolve() if (pyproject := DeclaredRoot.nearest_pyproject(target_path)) is not None else checkout.root.resolve() if (checkout := CheckoutRelocation.containing(target_path)) is not None else None
    if root is None: return ()
    scanned = snapshot.retained_operation_derivation((_enclosing_project_consumers_outside_scan, 'scanned'), lambda: frozenset((Path(fp).resolve() for fp in snapshot.sources_by_file_path)))
    cands = snapshot.retained_operation_derivation((_enclosing_project_consumers_outside_scan, str(root)), lambda: PythonSourcePathDiscovery(root, PythonSourcePathPolicy(include_tests=True)).paths())
    found: list[tuple[str, int]] = []
    for path in cands:
        if (res := path.resolve()) in scanned: continue
        try: src = res.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError): continue
        if name not in src: continue
        try: tree = ast.parse(src)
        except SyntaxError: continue
        earliest: int | None = None
        for node in _walk_nodes(tree):
            line: int | None = None
            match node:
                case ast.Name(id=f, lineno=ln) if f == name: line = ln
                case ast.Attribute(attr=f, lineno=ln) if f == name: line = ln
                case ast.ImportFrom(names=als, lineno=ln) if any((a.name == name for a in als)): line = ln
                case ast.keyword(arg=f, value=val) if f == name: line = val.lineno
            if line is not None and (earliest is None or line < earliest): earliest = line
        if earliest is not None: found.append((str(res), earliest))
    return tuple(found)
@dataclass(frozen=True)
class RestatedFact:
    fact: str
    owner: str
    factoring: str
    operations: tuple[type[RefactorRecipeOperation], ...] = ()
    @property
    def why(self): return f'{self.fact} {self.owner}'
    @property
    def recipe_status(self): return 'No codemod operation performs this factoring yet; this finding is the prescription.' if not self.operations else f"Recipe: {' or '.join((f'`{op.__name__}`' for op in self.operations))}, proved against current source before it is offered; a site no recipe rewrites keeps this prescription."
    def spec(self, pattern_id, title, capability_gap, relation_context, capability_tags, observation_tags): return high_confidence_certified_spec(pattern_id, title, self.why, capability_gap, relation_context, (CapabilityTag.PROVENANCE, *capability_tags), observation_tags)

def _listed(items: Iterable[str]) -> str:
    t = tuple(items)
    shown = ', '.join(t[:LISTED_SITES])
    return f'{shown}, and {hidden} more' if (hidden := (len(t) - LISTED_SITES)) > 0 else shown

class RestatedFactDetector(IssueDetector, Generic[ContextT, SiteT]):
    restated: ClassVar[RestatedFact]

    @abstractmethod
    def describe(self, sites: Sequence[SiteT], context: ContextT) -> str:
        raise NotImplementedError

    def restates(self, site: SiteT, context: ContextT) -> bool:
        return True

    def admits(self, sites: Sequence[SiteT], context: ContextT) -> bool:
        return True

    def owner(self, sites: Sequence[SiteT], context: ContextT) -> str:
        return self.restated.owner

    def evidence(self, sites: Sequence[SiteT], context: ContextT) -> tuple[SourceLocation, ...]:
        return tuple((s.location for s in sites))

    def compression_certificate(self, sites: Sequence[SiteT], context: ContextT) -> CompressionCertificate | None:
        return None if len(sites) < 2 else CompressionCertificate.from_object_family(manual_object_count=len(sites), replacement_shape=ObjectFamilyShape(shared_objects=('restated_fact_owner',)), semantic_axes=(self.effective_detector_id(),))

    def finding_context(self, sites: Sequence[SiteT], context: ContextT) -> dict[str, object]:
        return {}

    def restater_of(self, site: SiteT, context: ContextT) -> tuple[str, str, str]:
        return (site.file_path, site.symbol, site.group)

    def findings_from_sites(self, sites: Iterable[SiteT], context: ContextT) -> list[RefactorFinding]:
        groups: dict[tuple[str, str, str], list[SiteT]] = defaultdict(list)
        for s in sites:
            if self.restates(s, context): groups[self.restater_of(s, context)].append(s)
        return [self.build_finding(f'{self.describe(ordered, context)} {self.restated.fact} Owner: {self.owner(ordered, context)} Factoring: {self.restated.factoring} {self.restated.recipe_status}', self.evidence(ordered, context), **{'compression_certificate': self.compression_certificate(ordered, context), **self.finding_context(ordered, context)}) for _, grp in sorted(groups.items()) if self.admits((ordered := sorted(grp, key=lambda s: (s.file_path, s.lineno, s.detail))), context)]

class SingleFamilyRestatedFactDetector(CompactModuleProjectionDetectorMixin[RestatingSiteModule], RestatedFactDetector[None, RestatingSite]):
    module_projection_family: ClassVar[type[RestatingSiteFamily]]
    supports_focused_report_scope = True

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        fam = type(self).module_projection_family
        sites = [s for m in modules if includes_path(m.path) for i in collect_family_items(m, fam) for s in i.sites]
        return self.findings_from_sites(sites, None) if sites else []

    def _findings_from_compact_projections(self, projections: Sequence[RestatingSiteModule], config: DetectorConfig) -> list[RefactorFinding]:
        return self.findings_from_sites((s for m in projections for s in m.sites), None)

class JoinedRestatedFactDetector(CompactMultiModuleProjectionDetectorMixin, RestatedFactDetector[ContextT, SiteT]):

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: ContextT, config: DetectorConfig) -> list[RefactorFinding]:
        return self.findings_from_sites((s for m in projections_by_family[type(self).module_projection_families[0]] for s in m.sites), context)

def _family_class_symbols_from_index(index: CompactClassFamilyIndex) -> frozenset[str]:
    return frozenset((sym for child, ic in index.classes_by_symbol.items() for base in ic.resolved_base_symbols if base in index.known_symbols for sym in (child, base)))

def family_class_symbols(projections_by_family: CompactProjectionGroups) -> frozenset[str]:
    return _family_class_symbols_from_index(CompactClassFamilyIndex.from_projection_groups(projections_by_family))

def _declared_class_scope(projections_by_family: CompactProjectionGroups) -> DeclaredClassScope:
    cprojs = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
    index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    return DeclaredClassScope(tuple((p.module_name for p in cprojs)), _family_class_symbols_from_index(index), resolve_declared_union_type_aliases(cprojs), frozenset(index.known_symbols))

class OwnTypeTestDetector(JoinedRestatedFactDetector[DeclaredClassScope, TypeTestShape], OwnTypeTestFindingRecipeSynthesizer):
    module_projection_families = (TypeTestModuleFamily, CompactModuleClassProjectionFamily)
    focused_target_only_family = TypeTestModuleFamily
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(_declared_class_scope)
    restated = RestatedFact(fact='The test re-derives at the consumer which class the value is, a fact the class already is; every own class added later must find this site.', owner='The owner is the tested class family: a method on the base that answers the default, overridden in each tested class.', factoring="Move each arm's domain work onto its tested class as the override of one base method, keep the else as the base default, and replace the test with the call; foreign values are tested once at the boundary decoder (annotate genuinely foreign boundary parameters, such as external framework plugin hooks, as `object`). Never keep the branches at the caller behind a Church-encoded selector (`select_*(a, b)`) or subtype-named callback hook (`when_<Subclass>(action)`): NRA flags those as `church_encoded_dispatch`.", operations=(PushTypeTestDispatchOperation,))
    finding_spec = restated.spec(PatternId.OWN_TYPE_TEST, 'Type test on a class the scan declares', 'a method on the tested class family whose overrides own each arm', 'a type test whose tested classes resolve, at least one of them a class declared in the scanned modules', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.BRANCH_DISPATCH,))

    def restates(self, site: TypeTestShape, context: DeclaredClassScope) -> bool:
        return bool(site.own_type_names(context))

    def describe(self, sites: Sequence[TypeTestShape], context: DeclaredClassScope) -> str:
        return f"`{sites[0].symbol}` tests one value against the scan's own {_listed((f'`{n}`' for n in sorted({n for s in sites for n in s.own_type_names(context)})))} at {_listed((f'line {s.lineno}' for s in sites))}."

    def finding_context(self, sites: Sequence[TypeTestShape], context: DeclaredClassScope) -> dict[str, object]:
        return {'metrics': OwnTypeTestMetrics(consumer_symbol=sites[0].symbol, test_line=sites[0].lineno, tested_symbols=tuple(sorted({n for s in sites for n in s.own_type_names(context)})))}

@dataclass(frozen=True)
class SpellingFamilies:
    scope: DeclaredClassScope
    index: CompactClassFamilyIndex

    def unrelated_groups(self, symbols: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        classes = self.index.classes_by_symbol
        fams = {s: frozenset((a for a in self.index.ancestor_symbols(s) if a in classes and classes[a].is_abstract)) for s in symbols}
        if len(fams) < 2 or not all(fams.values()) or frozenset.intersection(*fams.values()): return ()
        groups: list[list[str]] = []
        for s in sorted(fams):
            if (g := next((g for g in groups if fams[g[0]] & fams[s]), None)) is None: groups.append([s])
            else: g.append(s)
        return tuple((tuple(g) for g in groups))

class CoincidentSpellingDetector(JoinedRestatedFactDetector[SpellingFamilies, TypeTestShape], SingleEvidenceSiteFindingRecipeSynthesizer, NominalBoundaryConcept):
    missing_context_reason: ClassVar[str] = "realigning spellings needs source context and the consumer's location"
    supports_focused_report_scope = True
    module_projection_families = (TypeTestModuleFamily, CompactModuleClassProjectionFamily)
    focused_target_only_family = TypeTestModuleFamily
    compact_shared_group_context_builder = staticmethod(lambda pbf: SpellingFamilies(_declared_class_scope(pbf), CompactClassFamilyIndex.from_projection_groups(pbf)))
    restated = RestatedFact(fact="The value is compared with the declared names of members of families that share no abstract ancestor, so at least one comparison names a class only because its spelling coincides with the value's; the consumer is coupled to a family that does not own the value and moves when that family renames.", owner="The owner is the one family that decodes the value: each comparison names that family's member with the same spelling.", factoring="Name the owning family's member in every comparison (its spelling is the same text, so behaviour is unchanged), import it from its own module, then decode the value into that family and ask the member instead of comparing names.", operations=(RealignCoincidentSpellingOperation,))
    finding_spec = restated.spec(PatternId.COINCIDENT_SPELLING, 'Declared-name test spans unrelated families', "one owning family whose members the value's comparisons name", 'one value compared with the declared names of members of two or more families that share no abstract ancestor', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.BRANCH_DISPATCH,))

    def restates(self, site: TypeTestShape, context: SpellingFamilies) -> bool:
        return bool(site.spelled_type_names(context.scope))

    def admits(self, sites: Sequence[TypeTestShape], context: SpellingFamilies) -> bool:
        return bool(context.unrelated_groups(self.spelled(sites, context)))

    @staticmethod
    def spelled(sites: Sequence[TypeTestShape], context: SpellingFamilies) -> tuple[str, ...]:
        return tuple(sorted({n for s in sites for n in s.spelled_type_names(context.scope)}))

    def describe(self, sites: Sequence[TypeTestShape], context: SpellingFamilies) -> str:
        groups = context.unrelated_groups(self.spelled(sites, context))
        return f"`{sites[0].symbol}` compares one value with the declared names of {_listed((' + '.join((f'`{n}`' for n in g)) for g in groups))}, members of {len(groups)} families with no shared abstract ancestor, at {_listed((f'line {s.lineno}' for s in sites))}."

    def _recipe_for_evidence_site(self, finding: RefactorFinding, site: SourceLocation, snapshot: CodemodSourceSnapshot) -> RefactorRecipe:
        compared = frozenset((c.symbol for c in ModuleSpellings(snapshot.parsed_module_for_source_path(SourceRewriteTarget(file_path=site.file_path).required_file_path(snapshot.source_index))).in_consumer(site.symbol)))
        fam = self.owning_family(snapshot, compared)
        op = RealignCoincidentSpellingOperation(target=SourceRewriteTarget(file_path=site.file_path), family=class_target(snapshot, fam.family_symbol), coincident=tuple((class_target(snapshot, s) for s in sorted(compared - fam.members))))
        return RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=f"Name `{fam.family_symbol}` members in `{site.symbol}`'s declared-name comparisons, where the spelling coincides with another family's.").with_proved_operation(op, snapshot)

    @staticmethod
    def owning_family(snapshot: CodemodSourceSnapshot, compared: frozenset[str]) -> SpellingOwner:
        idx = snapshot.compact_class_index
        classes = idx.classes_by_symbol
        wanted = {declared_spelling(snapshot, s) for s in compared}
        NeedsInput.fail_if(not compared or None in wanted, 'a compared class declares no literal spelling', NeededInput.PROOF)
        covering = {f: SpellingOwner(snapshot, f) for f in sorted({a for s in compared for a in idx.ancestor_symbols(s) if a in classes and classes[a].is_abstract}) if wanted <= SpellingOwner(snapshot, f).by_spelling.keys()}
        topmost = tuple((o for f, o in covering.items() if not any((a in covering for a in idx.ancestor_symbols(f)))))
        if len(topmost) != 1: raise NeedsInput(f"{len(topmost)} families spell every compared name ({', '.join((o.family_symbol for o in topmost)) or 'none'})", NeededInput.OWNER_PICK)
        return topmost[0]

class ErasedDecodeRecordDetector(SingleFamilyRestatedFactDetector, ErasedDecodeRecordFindingRecipeSynthesizer):
    module_projection_family = ErasedRecordSiteFamily
    restated = RestatedFact(fact="The record lists exactly the keys its one construction reads, each typed `object`, so it restates that read site's key set one-for-one and models nothing the mapping did not already say; the raw-read detectors stop seeing the reads while the shape stays unowned.", owner='The owner is the family or dataclass that already decodes this mapping (a declared-name family whose root decodes the raw value), or, when none exists, this record with each field typed by what its consumers do with it.', factoring="Decode the mapping through its owning family's decoder at the boundary and ask the decoded member, deleting the record; with no owner, type every field from its consumers and keep one record per shape, built wherever that shape is read.", operations=(TypeErasedDecodeRecordOperation,))
    finding_spec = restated.spec(PatternId.ERASED_DECODE_RECORD, "Erased record restates one read site's keys", "an owner that types the mapping's shape: the decoding family, or a typed record", 'a module-private dataclass whose every field is typed object/Any, built at exactly one call site whose every keyword reads one mapping by a literal key', (CapabilityTag.NOMINAL_IDENTITY,), (ObservationTag.PARTIAL_VIEW,))

    def describe(self, sites: Sequence[ErasedRecordSite], context: None) -> str:
        s = sites[0]
        return f'`{s.group}` (line {s.record_line}) types all {len(s.detail)} of its fields `object` and is built only at line {s.lineno} in {s.symbol}, from reads of keys {_listed((repr(k) for k in s.detail))}.'

    def evidence(self, sites: Sequence[ErasedRecordSite], context: None) -> tuple[SourceLocation, ...]:
        return (sites[0].record_location, *(s.location for s in sites))

class StringKindDispatchDetector(SingleFamilyRestatedFactDetector, LiteralDispatchFindingRecipeSynthesizer):
    module_projection_family = StringDispatchSiteFamily
    restated = RestatedFact(fact="Each comparison restates which strings belong to the kind, a second copy of the family's membership that can disagree with the family.", owner='The owner is the class family of the kind: an abstract base with one subclass per string.', factoring='Declare an abstract base per kind and one subclass per string with the behaviour on the subclass, fill the registry at class creation (AutoRegisterMeta), and keep the strings only in the boundary decoder.', operations=(DispatchToPolymorphismOperation,))
    finding_spec = restated.spec(PatternId.STRING_KIND_DISPATCH, "String dispatch restates a kind's family", 'a class family per kind whose subclasses own the behaviour the string comparisons select', 'one subject compared with three or more distinct string literals across at least two comparison or match-case arms inside one function', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.STRING_DISPATCH,))

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        arms = sorted({lit for s in sites for lit in s.detail})
        return f'`{sites[0].group}` is compared with {len(arms)} strings ({_listed((repr(a) for a in arms))}) at {len(sites)} comparison(s) in {sites[0].symbol}.'

    def finding_context(self, sites: Sequence[RestatingSite], context: None) -> dict[str, object]:
        return {'metrics': DispatchCountMetrics.from_literal_family(sites[0].group, tuple(sorted({lit for s in sites for lit in s.detail})))}

@dataclass(frozen=True)
class AttributeReach:
    index: CompactClassFamilyIndex
    typing: DeclaredReceiverTyping
    stored_by_class: Mapping[str, frozenset[str]]
    unbounded_classes: frozenset[str]
    stored_elsewhere: frozenset[str]
    LOOKUP_HOOKS: ClassVar[tuple[str, ...]] = ('__getattr__', '__getattribute__')

    @classmethod
    def of(cls, projections_by_family: CompactProjectionGroups) -> AttributeReach:
        projs = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        idx = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        stores = tuple((m.stores for m in NamedAttributeSiteFamily.modules_in(projections_by_family)))
        return cls(idx, DeclaredReceiverTyping.from_projections(projs, idx), {s: frozenset(ns) for ms in stores for s, ns in ms.by_class}, frozenset((s for ms in stores for s in ms.unbounded_classes)), frozenset((n for ms in stores for n in ms.elsewhere)))

    def reaching(self, site: NamedAttributeSite) -> tuple[str, ...]:
        syms = site.owner.path.declared(self.typing).instance_symbols()
        return () if not syms or any((s not in self.index.classes_by_symbol for s in syms)) else tuple(sorted({r for s in syms for r in (s, *self.index.descendant_symbols(s))}))

    def holds(self, symbol: str, name: str) -> bool:
        if not all((self.index.member_in_mro(symbol, m).answer(ProvedUnbound()) for m in (name, *self.LOOKUP_HOOKS))): return True
        if (mro := self.index.mro_authority.resolve(symbol).mro_type) is None: return True
        return any((d.symbol in self.unbounded_classes or name in self.stored_by_class.get(d.symbol, frozenset()) for d in mro.declarations))

    def absent_from(self, site: NamedAttributeSite) -> tuple[str, ...]:
        name = site.probed_name
        if site.exemption is not None or not site.looks_up or is_dunder(name) or (name in self.stored_elsewhere): return ()
        reached = self.reaching(site)
        return reached if reached and (not any((self.holds(s, name) for s in reached))) else ()

class _AttributeProbeDetectorBase(FindingEvidenceActionKeysMixin, PrewarmTypeCheckerMixin, FindingRecipeSynthesizer, NominalBoundaryConcept, JoinedRestatedFactDetector[AttributeReach, NamedAttributeSite]):
    module_projection_families = (NamedAttributeSiteFamily, CompactModuleClassProjectionFamily)
    compact_shared_group_context_builder = staticmethod(AttributeReach.of)
    _summary_group_re: ClassVar[re.Pattern[str]]
    _proof_type: ClassVar[type]
    _operation_type: ClassVar[type]
    _missing_context_msg: ClassVar[str]
    _missing_receiver_msg: ClassVar[str]

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence: return self.rejected_evaluation(self._missing_context_msg, (NeededInput.PROOF,))
        if (match := self._summary_group_re.match(finding.summary)) is None: return self.rejected_evaluation(self._missing_receiver_msg, (NeededInput.PROOF,))
        recv = match.group(1)
        fp = finding.evidence[0].file_path
        slines = tuple(dict.fromkeys((loc.line for loc in finding.evidence if loc.file_path == fp)))
        snap = context.execution_snapshot()
        enc = snap.source_index.targets_by_file.smallest_enclosing_target(fp, min(slines), max(slines))
        target = SourceRewriteTarget(target_id=enc.target_id) if enc is not None else SourceRewriteTarget(file_path=fp)
        try:
            proof = self._proof_type.proved(snap, target, recv, slines)
            op = self._operation_type(target=target, receiver_source=recv, site_lines=slines)
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=proof.rationale()).with_proved_operation(op, snap)
        except ValueError as err: return self.stopped_evaluation(err)
        return self.executable_evaluation(recipe)

class NamedAttributeDetector(_AttributeProbeDetectorBase):
    _summary_group_re = _SUMMARY_GROUP_RE
    _proof_type = DirectAttributeAccessProof
    _operation_type = DirectAttributeAccessOperation
    _missing_context_msg = 'direct attribute access needs source context and evidence locations'
    _missing_receiver_msg = 'could not extract receiver expression from named_attribute finding summary'
    restated = RestatedFact(fact="Each call names an attribute the receiver's type should declare, a second copy of that type's attribute list.", owner="The owner is the type that declares the attribute, or an adapter family or capability base when the receiver is another module's object.", factoring="Declare the attribute on the type (an abstract property on the base or a dataclass field) and read it directly; for a foreign object's optional attribute, decode once into an adapter family (ForeignAdapter) or a capability base.", operations=(DirectAttributeAccessOperation,))
    finding_spec = restated.spec(PatternId.ATTRIBUTE_ACCESS_BY_NAME, "Attribute access by name restates a type's attributes", "attributes declared on the receiver's type and read directly", 'getattr, hasattr, setattr or delattr with a string-literal name, or getattr with a default, on one receiver in one function', (), (ObservationTag.ATTRIBUTE_PROBE,))

    def restates(self, site: NamedAttributeSite, context: AttributeReach) -> bool:
        return site.exemption is None and (not context.absent_from(site))

    def describe(self, sites: Sequence[NamedAttributeSite], context: AttributeReach) -> str:
        return f"`{sites[0].group}` is reached by attribute name {len(sites)} time(s) in {sites[0].symbol}: {_listed((f'{s.detail[0]}(.., {s.detail[1]!r})' for s in sites))}."

class AbsentAttributeProbeDetector(_AttributeProbeDetectorBase):
    _summary_group_re = _ABSENT_SUMMARY_GROUP_RE
    _proof_type = FoldAbsentAttributeProbeProof
    _operation_type = FoldAbsentAttributeProbeOperation
    _missing_context_msg = 'absent attribute probe folding needs source context and evidence locations'
    _missing_receiver_msg = 'could not extract receiver expression from absent_attribute_probe summary'
    restated = RestatedFact(fact='The probe asks for an attribute that no class the receiver is declared as, nor any of their subclasses, binds or stores, so its answer is fixed and the branch it guards never runs.', owner="The owner is the receiver's declared class family, which has no such member.", factoring='Delete the probe and the branch that waits for the missing attribute, or read the member the family does declare under its real name.', operations=(FoldAbsentAttributeProbeOperation,))
    finding_spec = restated.spec(PatternId.ABSENT_ATTRIBUTE_PROBE, 'Attribute probe that never succeeds', "the probe removed, or the member the receiver's family declares read by its own name", 'getattr or hasattr with a string-literal name on a receiver whose declared classes, all scanned, neither bind nor store that name', (), (ObservationTag.ATTRIBUTE_PROBE,))

    def restates(self, site: NamedAttributeSite, context: AttributeReach) -> bool:
        return bool(context.absent_from(site))

    def describe(self, sites: Sequence[NamedAttributeSite], context: AttributeReach) -> str:
        probes = [f'{s.detail[0]}(.., {s.detail[1]!r}) at line {s.lineno}' for s in sites]
        classes = sorted({sym for s in sites for sym in context.absent_from(s)})
        return f"`{sites[0].group}` in {sites[0].symbol} is probed for {_listed(probes)}; no class it can be binds or stores the name: {_listed((f'`{sym}`' for sym in classes))}."

def _declared_records(projections_by_family: CompactProjectionGroups) -> dict[frozenset[str], tuple[SourceLocation, ...]]:
    names: dict[tuple[str, str], set[str]] = defaultdict(set)
    first: dict[tuple[str, str], int] = {}
    for obs in FieldObservationFamily.modules_in(projections_by_family):
        if obs.origin_kind.declares_record_field:
            key = (obs.file_path, obs.class_name)
            names[key].add(obs.field_name)
            first[key] = min(first.get(key, obs.lineno), obs.lineno)
    owners: dict[frozenset[str], list[SourceLocation]] = defaultdict(list)
    for (fp, cn), found in sorted(names.items()): owners[frozenset(found)].append(SourceLocation(fp, first[fp, cn], cn))
    return {fs: tuple(locs) for fs, locs in owners.items()}

class ExactKeySetDetector(FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, NominalBoundaryConcept, JoinedRestatedFactDetector[dict[frozenset[str], tuple[SourceLocation, ...]], RestatingSite]):
    module_projection_families = (ExactKeySetSiteFamily, FieldObservationFamily)
    restated = RestatedFact(fact="The literal restates the field list of a record, a second copy of that record's fields.", owner='The owner is a record class whose fields are these keys.', factoring='Make a dataclass (or use the record class that already has these fields) whose fields are the key set, and decode the mapping into it once at the boundary.', operations=(DeriveExactKeySetOperation,))
    finding_spec = restated.spec(PatternId.EXACT_KEY_SET, "Exact key set restates a record's fields", 'a record class whose fields are the key set, decoded once at the boundary', "a literal collection of two or more string keys compared with, subtracted from or checked against a mapping's keys", (), (ObservationTag.SEMANTIC_STRING_LITERAL,))
    compact_shared_group_context_builder = staticmethod(_declared_records)

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        tsites = tuple((s for i in scope_context.target_items_by_family.get(ExactKeySetSiteFamily, ()) if isinstance(i, RestatingSiteModule) for s in i.sites))
        if not tsites: return {}
        ksets = tuple((tuple(s.detail[1:]) for s in tsites))
        req = set(scope_context.target_module_names)
        for mn, src in scope_context.sources_by_mod.items():
            if mn not in req and 'class ' in src and any((all((k in src for k in ks)) for ks in ksets)): req.add(mn)
        return {ExactKeySetSiteFamily: scope_context.target_module_names, FieldObservationFamily: frozenset(req)}

    def describe(self, sites: Sequence[RestatingSite], context: dict[frozenset[str], tuple[SourceLocation, ...]]) -> str:
        site, = sites
        mapping, *keys = site.detail
        return f'The keys of `{mapping}` are checked against the literal {{{_listed((repr(k) for k in keys))}}} in {site.symbol}.'

    def declared(self, sites: Sequence[RestatingSite], context: dict[frozenset[str], tuple[SourceLocation, ...]]) -> tuple[SourceLocation, ...]:
        return context.get(frozenset(sites[0].detail[1:]), ())

    def owner(self, sites: Sequence[RestatingSite], context: dict[frozenset[str], tuple[SourceLocation, ...]]) -> str:
        dec = self.declared(sites, context)
        return f"{_listed((f'`{loc.symbol}` ({loc.file_path}:{loc.line})' for loc in dec))} already declares exactly these fields." if dec else self.restated.owner

    def evidence(self, sites: Sequence[RestatingSite], context: dict[frozenset[str], tuple[SourceLocation, ...]]) -> tuple[SourceLocation, ...]:
        return (*super().evidence(sites, context), *self.declared(sites, context))

    def finding_context(self, sites: Sequence[RestatingSite], context: dict[frozenset[str], tuple[SourceLocation, ...]]) -> dict[str, object]:
        return {'authority_evidence': dec[0]} if (dec := self.declared(sites, context)) else {}

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence: return self.rejected_evaluation('deriving an exact key set needs source context and evidence location', (NeededInput.PROOF,))
        snap = context.execution_snapshot()
        sloc = finding.evidence[0]
        if (mnode := snap.module_nodes_by_file_path.get(sloc.file_path)) is None: return self.rejected_evaluation(f'source for {sloc.file_path} is unavailable', (NeededInput.PROOF,))
        enc = snap.source_index.targets_by_file.smallest_enclosing_target(sloc.file_path, sloc.line, sloc.line)
        enode = snap.ast_target_nodes_by_id.get(enc.target_id) if enc is not None else None
        extracted = _extract_set_literal_node(walk_function_body_nodes(enode.body) if isinstance(enode, (ast.FunctionDef, ast.AsyncFunctionDef)) else _walk_nodes(mnode), sloc.line)
        if extracted is None: return self.rejected_evaluation(f'no unique literal set of 2+ string keys found at {sloc.file_path}:{sloc.line}; declare a record class or family for these keys', (NeededInput.SOURCE_CHANGE,))
        _, _, kset = extracted
        ci = snap.overlap_class_index
        df_m = matching_declared_family_authorities(snap, ci, kset)
        dc_m = matching_dataclass_authorities(ci, kset)
        if not (cands := (df_m if len(df_m) == 1 else dc_m if len(dc_m) == 1 and (not df_m) else ())):
            all_m = (*df_m, *dc_m)
            return self.rejected_evaluation(f"multiple scanned authorities match key set {sorted(kset)} ({', '.join((c.qualname for c in all_m[:4]))}); pick the owning declaration", (NeededInput.OWNER_PICK,)) if len(all_m) > 1 else self.rejected_evaluation(f'no scanned dataclass or DeclaredFamily owns exact key set {sorted(kset)}; declare a record class or family for these keys', (NeededInput.SOURCE_CHANGE,))
        otarget = source_rewrite_target(cands[0])
        try:
            proof = ExactKeySetDerivationProof.proved(snap, sloc.file_path, sloc.line, otarget)
            op = DeriveExactKeySetOperation(target=otarget, site=sloc.line_reference)
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=proof.rationale()).with_proved_operation(op, snap)
        except ValueError as err: return self.stopped_evaluation(err)
        return self.executable_evaluation(recipe)

@dataclass(frozen=True)
class ProbeOwnerQuery:
    classes: ScannedClasses
    typing: DeclaredReceiverTyping
    spans: tuple[ReceiverSpan, ...]
    module_references: tuple[ModuleReferenceFacts, ...] = ()

    @classmethod
    def of(cls, projections_by_family: CompactProjectionGroups) -> ProbeOwnerQuery:
        projs = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        idx = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        typing = DeclaredReceiverTyping.from_projections(projs, idx)
        spans = tuple((sp for m in ForeignAbsenceSiteFamily.modules_in(projections_by_family) for s in m.sites for sp in s.owner.resolved(typing).type_checker_spans()))
        return cls(ScannedClasses(idx.classes_by_symbol), typing, spans, tuple(ModuleReferenceFamily.modules_in(projections_by_family)))

    @cached_property
    def file_paths(self) -> frozenset[str]:
        if not (sfiles := frozenset((sp.file_path for sp in self.spans))): return frozenset()
        by_name = {m.module_name: m for m in self.module_references}
        by_path = {m.file_path: m.module_name for m in self.module_references}
        if not by_name or not sfiles <= by_path.keys(): return sfiles | frozenset((ic.file_path for ic in self.classes.by_symbol.values()))
        visited: set[str] = set()
        pending = [by_path[p] for p in sorted(sfiles)]
        while pending:
            if (mn := pending.pop()) in visited: continue
            visited.add(mn)
            pref = mn
            while '.' in pref:
                if (pref := pref.rpartition('.')[0]) in by_name and pref not in visited: pending.append(pref)
            pending.extend((imp for imp in by_name[mn].imported if imp in by_name and imp not in visited))
        return sfiles | frozenset((by_name[n].file_path for n in visited))

def _probe_owner_common_root(file_paths: frozenset[str], spans: tuple[ReceiverSpan, ...]) -> str | None:
    if not (apaths := [os.path.abspath(p) for p in (*file_paths, *(sp.file_path for sp in spans)) if p]): return None
    try: common = os.path.commonpath(apaths)
    except ValueError: return None
    if any((p == common for p in apaths)): common = os.path.dirname(common)
    return common if common and common != os.sep else None

def _probe_owner_rel_path(path: str, common_root: str) -> str:
    try: return os.path.relpath(os.path.abspath(path), common_root).replace(os.sep, '/')
    except ValueError:
        return path

def _probe_owner_span_cache_key(file_paths: frozenset[str], spans: tuple[ReceiverSpan, ...], source_bytes_by_path: Mapping[str, bytes] | None=None) -> str | None:
    if (croot := _probe_owner_common_root(file_paths, spans)) is None: return None
    h = hashlib.blake2s(digest_size=16)
    h.update(f"probe-owner-spans-v2|{sys.version_info[0]}.{sys.version_info[1]}|{getattr(importlib.import_module('mypy.version'), '__version__', 'unknown')}|".encode('utf-8'))
    for rel, ln, col, eln, ecol in sorted(((_probe_owner_rel_path(s.file_path, croot), s.line, s.column, s.end_line, s.end_column) for s in spans)): h.update(f'S:{rel}:{ln}:{col}:{eln}:{ecol}\n'.encode('utf-8'))
    for rel, fp in sorted(((_probe_owner_rel_path(fp, croot), fp) for fp in file_paths)):
        if (raw := (source_bytes_by_path.get(fp) if source_bytes_by_path is not None else None)) is None:
            try: raw = Path(fp).read_bytes()
            except OSError: return None
        h.update(f'F:{rel}:{hashlib.blake2s(raw, digest_size=16).hexdigest()}\n'.encode('utf-8'))
    return h.hexdigest()

def _probe_owner_context_cached(query: ProbeOwnerQuery, sources: TypeCheckerSources, source_bytes_by_path: Mapping[str, bytes] | None=None) -> ProbeOwnerContext:
    if not query.spans: return ProbeOwnerContext(query.classes, {}, query.typing)
    croot = _probe_owner_common_root(query.file_paths, query.spans)
    ckey = _probe_owner_span_cache_key(query.file_paths, query.spans, source_bytes_by_path) if croot is not None else None
    cpath = advisor_cache_layout.type_baseline_cache_dir() / 'probe-owner-spans-v2' / f'{ckey}.pkl' if croot is not None and ckey is not None else None
    if cpath is not None and cpath.is_file() and (croot is not None):
        try:
            if isinstance((loaded := pickle.loads(cpath.read_bytes())), dict):
                rel_to_span = {ReceiverSpan(_probe_owner_rel_path(s.file_path, croot), s.line, s.column, s.end_line, s.end_column): s for s in query.spans}
                return ProbeOwnerContext(query.classes, {orig: ans.owner(query.classes) for rspan, ans in cast(dict[ReceiverSpan, InferredReceiverType], loaded).items() if (orig := rel_to_span.get(rspan)) is not None}, query.typing)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError): pass
    answers = dict(TypeCheckerSession.answers(sources, query.spans))
    if croot is not None and cpath is not None:
        try:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            staged = cpath.with_suffix(f'.{os.getpid()}.tmp')
            staged.write_bytes(pickle.dumps({ReceiverSpan(_probe_owner_rel_path(s.file_path, croot), s.line, s.column, s.end_line, s.end_column): a for s, a in answers.items()}, protocol=pickle.HIGHEST_PROTOCOL))
            staged.replace(cpath)
        except (OSError, pickle.PickleError): pass
    return ProbeOwnerContext(query.classes, {s: a.owner(query.classes) for s, a in answers.items()}, query.typing)

def _probe_owner_context_from_modules(query: ProbeOwnerQuery, modules: ParsedModuleSet) -> ProbeOwnerContext:
    return _probe_owner_context_cached(query, SourceTexts(tuple(modules)), {m.file_path: m.source.encode('utf-8') for m in modules if m.file_path in query.file_paths})

def _probe_owner_context_from_files(projections_by_family: CompactProjectionGroups) -> ProbeOwnerContext:
    q = ProbeOwnerQuery.of(projections_by_family)
    return _probe_owner_context_cached(q, SourceFiles(q.file_paths))

def _has_optional_ast_field_decoder(qualified_name: str, field_name: str) -> bool:
    mod, _, short = qualified_name.rpartition('.')
    return mod in {'ast', '_ast'} and any((short in d.classes_with(field_name) or any((b.__name__ == short for nt, owned in d.fields.items() if owned == field_name for b in nt.__mro__)) for d in OptionalAstFieldDecoder.for_field(field_name)))

class ForeignAbsenceProbeDetector(ImpureFocusedCompactProjectionMixin, JoinedRestatedFactDetector[ProbeOwnerContext, ForeignAbsenceSite], OptionalAstFieldDecoderFindingRecipeSynthesizer, PrewarmTypeCheckerMixin):
    module_projection_families = (ForeignAbsenceSiteFamily, CompactModuleClassProjectionFamily, ModuleReferenceFamily)
    compact_shared_group_context_builder = staticmethod(_probe_owner_context_from_files)
    compact_class_projection_fact = ModuleClassTypingProjection
    compact_analysis_priority = 2
    _ast_decoder_classes_id: int = -1
    _ast_decoder_present: bool = False
    restated = RestatedFact(fact="Each probe restates a state of the other object's type, a second copy of that type's state that the type does not declare.", owner="The owner is the other object's type: its states as subclasses, or a null member.", factoring="Split the probed class into nominal state subclasses (for example `ActiveGoal` and `PausedGoal`, or present/absent members) decided once at construction, and move the consumer's domain operation onto those subclasses. Never keep the flat `T | None` attribute and wrap `if self.<field> is None` in a `resolve_*(cb)` / `with_*(fn)` callback trampoline: NRA flags those as `optional_field_trampoline`.", operations=(RouteOptionalAstFieldProbesOperation, PushForeignAbsenceBranchOperation))
    finding_spec = restated.spec(PatternId.FOREIGN_ABSENCE_PROBE, "Absence probes on another object restate its type's states", "the other type's states declared as subclasses or a null member, and consumers calling a method", "an attribute of an object that is neither the method's own nor an imported module compared with None", (), (ObservationTag.ATTRIBUTE_PROBE,))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        return {} if not any((isinstance(i, RestatingSiteModule) and bool(i.sites) for i in scope_context.target_items_by_family.get(ForeignAbsenceSiteFamily, ()))) else {ForeignAbsenceSiteFamily: scope_context.target_module_names, ModuleReferenceFamily: None}

    @classmethod
    def prefers_in_process_execution(cls) -> bool:
        return True

    @classmethod
    def prebuild_in_memory_shared_context(cls, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: MutableMapping[Hashable, object], config: DetectorConfig) -> None:
        fams = cls.compact_projection_families()
        if all((f in projections_by_family for f in fams)) and (key := CompactProjectionGroupContextCacheKey(ProbeOwnerQuery.of)) not in shared_contexts:
            shared_contexts[key] = ProbeOwnerQuery.of({f: projections_by_family[f] for f in fams})

    def detect_with_prepared_projections(self, modules: ParsedModuleSet, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: Mapping[Hashable, object], config: DetectorConfig) -> list[RefactorFinding]:
        fams = type(self).compact_projection_families()
        if not all((f in projections_by_family for f in fams)): return self.detect(modules, config)
        grouped: CompactProjectionGroups = {f: projections_by_family[f] for f in fams}
        cq = shared_contexts.get(CompactProjectionGroupContextCacheKey(ProbeOwnerQuery.of))
        return self._normalize_findings(self._findings_from_compact_projection_groups_context(grouped, _probe_owner_context_from_modules(cast(ProbeOwnerQuery, cq) if cq is not None else ProbeOwnerQuery.of(grouped), modules), config), config)

    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
        pbf = type(self).compact_module_projection_groups(modules)
        return self._findings_from_compact_projection_groups_context(pbf, _probe_owner_context_from_modules(ProbeOwnerQuery.of(pbf), modules), config)

    def restates(self, site: ForeignAbsenceSite, context: ProbeOwnerContext) -> bool:
        fn = site.detail[0]
        scope = context.classes.enclosing_scope(site.file_path, site.symbol)
        if self._ast_decoder_classes_id != (cid := id(context.classes)):
            self._ast_decoder_classes_id = cid
            self._ast_decoder_present = any((d.simple_name == OptionalAstFieldDecoder.__name__ for d in context.classes.by_symbol.values()))
        return site.owner.resolved_in(context).is_foreign_scanned_owner(context.classes, scope, external_decoded=lambda qn: self._ast_decoder_present and _has_optional_ast_field_decoder(qn, fn))

    def finding_context(self, sites: Sequence[ForeignAbsenceSite], context: ProbeOwnerContext) -> dict[str, object]:
        rsyms = {sym for s in sites for sym in s.owner.resolved_in(context).class_symbols() if sym in context.classes.by_symbol}
        return {'metrics': ForeignAbsenceProbeMetrics(consumer_symbol=sites[0].symbol, subject_source=sites[0].group, probe_lines=tuple(sorted({s.lineno for s in sites})), owner_symbol=next(iter(rsyms)) if len(rsyms) == 1 else None)}

    def describe(self, sites: Sequence[ForeignAbsenceSite], context: ProbeOwnerContext) -> str:
        probes = sorted({f'{s.detail[0]} {s.detail[1]}' for s in sites})
        located = '; '.join((f'{s.file_path}:{s.lineno} `{s.group}.{s.detail[0]} {s.detail[1]}`, {s.owner.describe(s.detail[0], context)}' for s in sites))
        return f'`{sites[0].group}` is probed for absence {len(sites)} time(s) in {sites[0].symbol}: {_listed(probes)}. Probes: {located}.'

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if not (ast_eval := super().evaluate_recipe_for_finding(finding, context)).rejection_reason or context is None or not finding.evidence: return ast_eval
        snapshot = context.execution_snapshot()
        metrics = finding.metrics if isinstance(finding.metrics, ForeignAbsenceProbeMetrics) else None
        if (owner_symbol := (None if metrics is None else metrics.owner_symbol)) is None:
            imports_ast = any(any((isinstance(n, ast.Import) and any(a.name in _AST_MODULE_NAMES for a in n.names)) or (isinstance(n, ast.ImportFrom) and n.module in _AST_MODULE_NAMES) for n in ast.walk(snapshot.parsed_module_for_source_path(ev.file_path).module)) for ev in finding.evidence)
            return self.stopped_evaluation(NeedsInput(f"probed receiver `{(metrics.subject_source if metrics is not None and metrics.subject_source else 'receiver')}` has no resolved scanned owner class", NeededInput.SOURCE_CHANGE)) if ast_eval.needs == (NeededInput.OPERATION,) or not imports_ast else ast_eval
        classes = snapshot.compact_class_index.classes_by_symbol
        if owner_symbol not in classes:
            return ast_eval if owner_symbol.startswith(('ast.', '_ast.')) else self.stopped_evaluation(NeedsInput(f'owner `{owner_symbol}` is outside the scanned repository', NeededInput.SOURCE_CHANGE))
        primary = finding.evidence[0]
        target = SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol)
        subj_src = None if metrics is None else metrics.subject_source
        probe_lines = metrics.probe_lines if metrics is not None and metrics.probe_lines else tuple(sorted({ev.line for ev in finding.evidence}))
        try: _, enc, fn = TypeTestDispatchProof.locate_function(snapshot, target, test_line=probe_lines[0])
        except ValueError as err: return self.stopped_evaluation(err)
        src_text = snapshot.sources_by_file_path[primary.file_path]
        nn_callees = _non_none_callee_names(snapshot, primary.file_path, enc, fn)
        site = find_absence_branch_site(fn, src_text, probe_lines[0], subject_source=subj_src, non_none_callees=nn_callees)
        disjoint: list[tuple[int, AbsenceBranchSite]] = []
        if site is not None and site.covers_lines(probe_lines): disjoint.append((probe_lines[0], site))
        else:
            geom, covered, used_spans = SourceTextGeometry(src_text), set(), []
            for ln in probe_lines:
                if ln in covered: continue
                if (cand := find_absence_branch_site(fn, src_text, ln, subject_source=subj_src, non_none_callees=nn_callees)) is None:
                    return self.stopped_evaluation(NeedsInput(f'absence probe at {primary.file_path}:{ln} is not a pushable branch shape', NeededInput.SOURCE_CHANGE))
                try: cs, ce = cand.replaced_offsets(geom)
                except ValueError as err: return self.stopped_evaluation(err)
                if any(not (ce <= s or cs >= e) for s, e in used_spans):
                    return self.stopped_evaluation(NeedsInput(f'absence probe at {primary.file_path}:{ln} overlaps another branch in `{primary.symbol}`', NeededInput.SOURCE_CHANGE))
                used_spans.append((cs, ce)); disjoint.append((ln, cand))
                covered.update(pl for pl in probe_lines if cand.covers_lines((pl,)))
        pick, owner_target = finding.metrics.picked_base, source_rewrite_target(classes[owner_symbol])
        is_dunder = fn.name.startswith('__') and fn.name.endswith('__')
        planned: list[tuple[int, str, str | None, ForeignAbsenceBranchProof]] = []
        new_cnt = 0
        for sln, sitem in disjoint:
            try: pp = ForeignAbsenceBranchProof.proved(snapshot, target, sln, owner_target, '__nra_probe_absence_method', None, subject_source=subj_src)
            except ValueError as err: return self.stopped_evaluation(err)
            if len(pp.matching_existing_methods) == 1: cname, cdoc = pp.matching_existing_methods[0], None
            elif (mp := next((pn for _, pn, _, pr in planned if pr.is_async == pp.is_async and tuple(a.param_name for a in pr.captured_args) == tuple(a.param_name for a in pp.captured_args) and tuple(ast.dump(s) for s in pr.method_body) == tuple(ast.dump(s) for s in pp.method_body)), None)) is not None:
                cname, cdoc = mp, None
            elif pick is not None:
                new_cnt += 1
                if new_cnt > 1: return self.stopped_evaluation(NeedsInput(f'`{primary.symbol}` has {len(disjoint)} distinct absence branches; supply distinct domain method names instead of numbering `{pick.name}`', NeededInput.OWNER_PICK))
                cname, cdoc = pick.name, pick.judgement
            elif len(disjoint) == 1 and sitem.is_whole_function and not is_dunder: cname, cdoc = fn.name, ast.get_docstring(fn)
            else:
                return self.stopped_evaluation(NeedsInput(f'embedded absence probe in `{primary.symbol}` ({len(disjoint)} branch(es)) can push onto `{pp.owner.qualname}`; supply `owner` `{primary.symbol}` with a method name and one-line judgement in `--codemod-owner-picks`', NeededInput.OWNER_PICK))
            try: ps = ForeignAbsenceBranchProof.proved(snapshot, target, sln, owner_target, cname, cdoc, subject_source=subj_src)
            except ValueError as err: return self.stopped_evaluation(err)
            planned.append((sln, cname, cdoc, ps))
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{PushForeignAbsenceBranchOperation.operation_key_value}', reason=planned[0][3].rationale())
        try:
            for sln, cname, cdoc, ps in planned:
                recipe = recipe.with_proved_operation(PushForeignAbsenceBranchOperation(target=target, test_line=sln, owner=SourceRewriteTarget(file_path=ps.owner.file_path, qualname=ps.owner.qualname), method_name=cname, docstring=cdoc, subject_source=subj_src), context)
        except ValueError as err: return self.stopped_evaluation(err)
        return self.executable_evaluation(recipe)

class LegacyPathMarkerDetector(JoinedRestatedFactDetector[ReferenceIndex, RestatingSite], PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer, NominalBoundaryConcept):
    module_projection_families = (LegacyMarkerSiteFamily, ModuleReferenceFamily)
    restated = RestatedFact(fact='The path declares itself legacy, compatibility or deprecated, so it restates behaviour its replacement already owns.', owner='The owner is the replacement; the old path has nothing left to own.', factoring='Move the consumers listed onto the replacement, then delete the old path.', operations=(EraseDeadCompatibilityOperation,))
    finding_spec = restated.spec(PatternId.LEGACY_PATH_MARKER, 'A legacy path is kept beside its replacement', 'the old path deleted once its consumers use the replacement', 'a function, class, parameter, assignment, import alias or warning that names itself legacy, compatibility, deprecated, backward or shim', (), (ObservationTag.PARTIAL_VIEW,))
    compact_shared_group_context_builder = staticmethod(lambda pbf: ReferenceIndex.from_facts(ModuleReferenceFamily.modules_in(pbf)))

    def consumers(self, sites: Sequence[RestatingSite], context: ReferenceIndex) -> tuple[tuple[str, int], ...]:
        s = sites[0]
        return context.consumers_of(s.group, (s.file_path, s.lineno))

    def describe(self, sites: Sequence[RestatingSite], context: ReferenceIndex) -> str:
        s = sites[0]
        kind, why = s.detail
        cons = self.consumers(sites, context)
        tail = f"{len(cons)} module(s) still use the identifier `{s.group}`: {_listed((f'{p}:{ln}' for p, ln in cons))}." if cons else f'no scanned module uses the identifier `{s.group}`.'
        return f'`{s.symbol}` ({kind}, {why}) is the old path; {tail}'

    def evidence(self, sites: Sequence[RestatingSite], context: ReferenceIndex) -> tuple[SourceLocation, ...]:
        return (*super().evidence(sites, context), *(SourceLocation(p, ln, f'uses {sites[0].group}') for p, ln in self.consumers(sites, context)[:EVIDENCED_CONSUMERS]))

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or (ev := finding.primary_evidence) is None: return self.rejected_evaluation('legacy path erasure requires source context and a primary witness', (NeededInput.PROOF,))
        targets = [t for tid in SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.FUNCTION, AstTargetNodeKind.METHOD, AstTargetNodeKind.CLASS), file_paths=(ev.file_path,), qualnames=(ev.symbol,)).target_ids(context) if (t := context.source_index.target_by_id[tid]).line == ev.line]
        if len(targets) != 1: return self.rejected_evaluation(f'`{ev.symbol}` at line {ev.line} is not a function or class declaration, so only a reader can retire it', (NeededInput.SOURCE_CHANGE,))
        target, = targets
        snap = context.execution_snapshot()
        if (cons := snap.reference_index.consumers_of(target.name, (target.file_path, target.line))): return self.stopped_evaluation(NeedsInput(f"`{target.qualname}` still has {len(cons)} consumer(s) ({', '.join((f'{p}:{ln}' for p, ln in cons[:4]))}); migrate them onto the replacement before erasing it", NeededInput.SOURCE_CHANGE))
        if (outside := _enclosing_project_consumers_outside_scan(snap, target.file_path, target.name)): return self.stopped_evaluation(NeedsInput(f"`{target.qualname}` still has {len(outside)} consumer(s) outside the scanned path ({', '.join((f'{p}:{ln}' for p, ln in outside[:4]))}); migrate them or scan the repository root before erasing it", NeededInput.SOURCE_CHANGE))
        op = EraseDeadCompatibilityOperation(target=SourceRewriteTarget(target_id=target.target_id), forbidden_call_names=(target.name,), rationale='Delete the path that declares itself legacy.')
        try: op.source_edits(context)
        except ValueError as err: return self.stopped_evaluation(err)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-erase-legacy-path', reason='Erase the legacy path once its consumers use the replacement.').with_operation(op))

class ForwardingFacadeDetector(JoinedRestatedFactDetector[CompactClassFamilyIndex, RestatingSite], ForwarderInlineFindingRecipeSynthesizer):
    module_projection_families = (ForwardingFacadeSiteFamily, CompactModuleClassProjectionFamily)
    compact_shared_group_context_builder = staticmethod(CompactClassFamilyIndex.from_projection_groups)
    restated = RestatedFact(fact="The forwarding members restate the held class's attribute and method set, so they silently go stale when the held class changes.", owner='The owner is the held class: consumers read it directly, or the facade is-a held class and inherits it.', factoring='Either consumers read the held object directly and the forwards are deleted, or, when the facade is-a the held thing, the held class becomes a parent and the forwards are deleted; never keep forwards for API compatibility.', operations=(InlineForwarderOperation,))
    finding_spec = restated.spec(PatternId.FORWARDING_FACADE, 'A facade forwards members to the object it holds', 'consumers reading the held class directly, or the held class as a parent, with the forwards deleted', "a class holding an object in an attribute with two or more members that only forward to it: properties returning the held attribute's attribute, and methods returning the held attribute's method called with the member's own parameters", (CapabilityTag.NOMINAL_IDENTITY,), (ObservationTag.PROJECTION_HELPER,))

    @staticmethod
    def forwards(sites: Sequence[RestatingSite]) -> list[RestatingSite]:
        return [s for s in sites if s.detail[0] != ForwardingFacadeSiteFamily.CLASS_SITE]

    def restates(self, site: RestatingSite, context: CompactClassFamilyIndex) -> bool:
        if site.detail[0] == ForwardingFacadeSiteFamily.CLASS_SITE: return True
        if (sym := context.symbol_for(file_path=site.file_path, qualname=site.symbol)) is None or context.overridden_declarations(sym, site.detail[0]): return False
        return not any(((d := context.classes_by_symbol.get(ds)) is not None and site.detail[0] in d.member_binding_names for ds in context.descendant_symbols(sym)))

    def admits(self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex) -> bool:
        return len(self.forwards(sites)) >= ForwardingFacadeSiteFamily.MIN_FORWARDS

    def describe(self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex) -> str:
        f = sites[0]
        fwds = [f'{s.detail[0]} -> {s.detail[2]}' for s in self.forwards(sites)]
        return f'`{f.symbol}` holds `self.{f.group}` ({(f'of class `{f.detail[1]}`' if f.detail[1] else 'of a class neither annotated nor constructed in the facade')}) and forwards {len(fwds)} member(s) to it: {_listed(fwds)}.'

    def evidence(self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex) -> tuple[SourceLocation, ...]:
        facade, *members = sites
        return (facade.location, *(SourceLocation(s.file_path, s.lineno, f'{s.symbol}.{s.detail[0]}') for s in members))

    def finding_context(self, sites: Sequence[RestatingSite], context: CompactClassFamilyIndex) -> dict[str, object]:
        return {'metrics': ForwardingFacadeMetrics(len(self.forwards(sites)))}

class DeadModuleDetector(JoinedRestatedFactDetector[UnreachedModules, RestatingSite], PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer, NominalBoundaryConcept):
    module_projection_families = (DeadModuleSiteFamily, ModuleReferenceFamily)
    supports_focused_report_scope = True
    restated = RestatedFact(fact='No scanned module imports or names this module, so whatever it holds is a second copy of what its readers use instead, or nothing.', owner='The owner of its behaviour is the module the scan already imports; the dead module owns nothing.', factoring='Delete the module if internal; if it is a public library module for downstream consumers, export it from a cycle-free package above its dependencies or list it in [tool.nominal-refactor-advisor] public-modules (or pyproject entry points).', operations=(DissolveModuleOperation,))
    finding_spec = restated.spec(PatternId.DEAD_MODULE, 'A module nothing imports', 'the module deleted if internal, exported from a cycle-free package above its dependencies, or declared in [tool.nominal-refactor-advisor] public-modules / entry points', 'a scanned module no other scanned module imports or names, that is not __init__ or __main__, is declared by no pyproject entry point, is listed by no package-enumerating loader, and has no main guard', (), (ObservationTag.PARTIAL_VIEW,))
    compact_shared_group_context_builder = staticmethod(lambda pbf: UnreachedModules.from_facts(ModuleReferenceFamily.modules_in(pbf)))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tsites := [s for m in modules if includes_path(m.path) for i in collect_family_items(m, DeadModuleSiteFamily) for s in i.sites]): return []
        remaining = {s.group for s in tsites}
        leaf = {n: n.rsplit('.', 1)[-1] for n in remaining}
        for other in modules.modules:
            if not remaining: break
            omod, src = (other.module_name, other.source)
            if not any((n != omod and leaf[n] in src for n in remaining)): continue
            with other.transient_ast() as tree:
                for stmt in tree.body:
                    if isinstance(stmt, ast.Import): remaining.difference_update((a.name for a in stmt.names if a.name != omod))
                    elif isinstance(stmt, ast.ImportFrom) and (res := other.module_path_identity.resolve_import_from_module(imported_module=stmt.module, level=stmt.level)):
                        if res != omod: remaining.discard(res)
                        remaining.difference_update((f'{res}.{a.name}' for a in stmt.names if f'{res}.{a.name}' != omod))
        if not remaining: return []
        pass2 = [(o, ms) for o in modules.modules if (ms := [n for n in remaining if n != o.module_name and leaf[n] in o.source])]
        if pass2:
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(tuple((o for o, _ in pass2)), ModuleReferenceFamily)
                for o, ms in pass2:
                    if not remaining: break
                    for facts in collect_family_items(o, ModuleReferenceFamily):
                        reached = frozenset((*facts.imported, *facts.named))
                        remaining.difference_update((n for n in ms if n in reached))
        return [] if not remaining else self.findings_from_sites(tsites, UnreachedModules.from_facts(tuple((f for m in modules for f in collect_family_items(m, ModuleReferenceFamily)))))

    def admits(self, sites: Sequence[RestatingSite], context: UnreachedModules) -> bool:
        return sites[0].group in context.module_names

    def describe(self, sites: Sequence[RestatingSite], context: UnreachedModules) -> str:
        return f'`{sites[0].group}` ({sites[0].file_path}) is imported by no scanned module, named by no string, listed by no module loader, declared by no entry point, and has no main guard.'

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or (ev := finding.primary_evidence) is None: return self.rejected_evaluation('dissolving a dead module requires source context and its path', (NeededInput.PROOF,))
        target = SourceRewriteTarget(file_path=ev.file_path)
        for op_cls, rid, reason in ((DissolveModuleOperation, 'dissolve-module', 'Delete the module nothing imports.'), (DeleteDeadModuleOperation, 'delete-dead-module', 'Delete the dead module nothing reaches.')):
            op = op_cls(target=target, rationale='Nothing imports the module.')
            try:
                op.source_edits(context)
                op.source_file_deletions(context)
                return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{rid}', reason=reason).with_operation(op))
            except ValueError as err: last_err = err
        return self.stopped_evaluation(last_err)
@dataclass(frozen=True)
class PartialPolicyBypassGroup:
    family_root: str
    family_qualname: str
    raw_method: str
    policy_method: str
    policy_location: SourceLocation
    adopters: tuple[SourceLocation, ...]
    bypassers: tuple[SourceLocation, ...]

def _candidate_policy_families(index: CompactClassFamilyIndex) -> list[tuple[str, CompactIndexedClass, frozenset[str], frozenset[str], list[str]]]:
    scanned = index.classes_by_symbol
    out: list[tuple[str, CompactIndexedClass, frozenset[str], frozenset[str], list[str]]] = []
    for rsym in sorted(scanned):
        if not (descs := frozenset((s for s in index.descendant_symbols(rsym) if s in scanned))): continue
        ancs = frozenset((s for s in index.ancestor_symbols(rsym) if s in scanned))
        fam = frozenset((rsym, *descs))
        lin = fam | ancs
        if not any(('.'.join(r.resolved_parts) not in scanned and '.'.join(r.resolved_parts) not in _NON_STATE_BASE_NAMES for s in lin if s in scanned for r in scanned[s].base_references)): continue
        anc_m = frozenset((m for a in ancs for m in scanned[a].method_names))
        pm = sorted((m for m in scanned[rsym].method_names if not m.startswith('_') and m not in anc_m and (m not in _GENERIC_EXTERNAL_METHODS) and any((m in scanned[d].method_names for d in descs))))
        if pm: out.append((rsym, scanned[rsym], fam, lin, pm))
    return out

def _partial_policy_bypass_groups(projections_by_family: CompactProjectionGroups) -> tuple[PartialPolicyBypassGroup, ...]:
    index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    scanned = index.classes_by_symbol
    if not (cfams := _candidate_policy_families(index)): return ()
    cfam_syms = frozenset((s for _, _, fam, _, _ in cfams for s in fam))
    projs = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
    cmods = ReceiverMethodCallSiteFamily.modules_in(projections_by_family)
    self_calls = {p.class_symbol: {m: frozenset(cs) for m, cs in p.method_self_calls} for mod in cmods for p in mod.class_self_calls}
    fmeta = []
    fams_by_sym: dict[str, list[int]] = defaultdict(list)
    all_honoring: set[str] = set()
    for rsym, ric, fam, lin, pms in cfams:
        dmem = frozenset((m for s in lin for m in scanned[s].member_binding_names))
        rev: dict[str, set[str]] = defaultdict(set)
        for s in lin:
            for caller, callees in self_calls.get(s, {}).items():
                for callee in callees: rev[callee].add(caller)
        h_by_p: dict[str, frozenset[str]] = {}
        f_hon: set[str] = set()
        for pol in pms:
            hon, wl = ({pol}, [pol])
            while wl:
                for caller in rev.get(wl.pop(), ()):
                    if caller not in hon:
                        hon.add(caller)
                        wl.append(caller)
            fh = frozenset(hon)
            h_by_p[pol] = fh
            f_hon.update(fh)
        fi = len(fmeta)
        fmeta.append((rsym, ric, fam, lin, pms, dmem, h_by_p, frozenset(f_hon)))
        all_honoring.update(f_hon)
        for s in fam: fams_by_sym[s].append(fi)
    if not all_honoring: return ()
    typing = DeclaredReceiverTyping.from_projections(projs, index)
    res_hon: dict[tuple[int, int], frozenset[str]] = {}
    fn_hon: dict[tuple[int, tuple[str, str]], set[str]] = defaultdict(set)
    adopters: dict[tuple[int, str, str], dict[tuple[str, str], SourceLocation]] = defaultdict(dict)
    active_raw: dict[int, set[str]] = defaultdict(set)
    active_pols: dict[tuple[int, str], set[str]] = defaultdict(set)
    for mi, mod in enumerate(cmods):
        for si, site in enumerate(mod.sites):
            if not any((m in all_honoring for m, _ in site.called_methods)) or not (isyms := site.owner.instance_class_symbols(typing)) or (sset := frozenset(isyms)).isdisjoint(cfam_syms): continue
            res_hon[mi, si] = sset
            mmap = dict(site.called_methods)
            fkey = (site.file_path, site.symbol)
            for fi in {i for s in sset for i in fams_by_sym.get(s, ())}:
                _, _, fam, lin, pms, dmem, h_by_p, fhon = fmeta[fi]
                if not sset <= fam or site.enclosing_class_symbol in lin or (not (hits := fhon.intersection(mmap))): continue
                fn_hon[fi, fkey].update(hits)
                rmethods = [m for m in mmap if m not in dmem and m not in _GENERIC_EXTERNAL_METHODS]
                fpairs = frozenset(site.policy_flow_pairs)
                if not rmethods or not fpairs: continue
                for pol in pms:
                    if (hhits := h_by_p[pol].intersection(hits)):
                        for rm in rmethods:
                            if any(((h, rm) in fpairs for h in hhits)):
                                adopters[fi, rm, pol].setdefault(fkey, SourceLocation(site.file_path, mmap[rm], site.symbol))
                                active_raw[fi].add(rm)
                                active_pols[fi, rm].add(pol)
    if not adopters: return ()
    all_raw = frozenset((rm for ms in active_raw.values() for rm in ms))
    afams = frozenset(active_raw)
    afam_syms = frozenset((s for fi in afams for s in fmeta[fi][2]))
    bypassers: dict[tuple[int, str, str], dict[tuple[str, str], SourceLocation]] = defaultdict(dict)
    for mi, mod in enumerate(cmods):
        for si, site in enumerate(mod.sites):
            if not any((m in all_raw for m, _ in site.called_methods)): continue
            if (sset := res_hon.get((mi, si))) is None:
                if not (isyms := site.owner.instance_class_symbols(typing)): continue
                sset = frozenset(isyms)
            if sset.isdisjoint(afam_syms): continue
            mmap = dict(site.called_methods)
            fkey = (site.file_path, site.symbol)
            for fi in {i for s in sset for i in fams_by_sym.get(s, ()) if i in afams}:
                _, _, fam, lin, _, _, h_by_p, _ = fmeta[fi]
                if not sset <= fam or site.enclosing_class_symbol in lin: continue
                fhon_m = fn_hon.get((fi, fkey), frozenset())
                for rm in mmap:
                    if rm not in active_raw[fi]: continue
                    loc = SourceLocation(site.file_path, mmap[rm], site.symbol)
                    for pol in active_pols[fi, rm]:
                        ph = h_by_p[pol]
                        if not ph.intersection(mmap) and (not ph.intersection(fhon_m)): bypassers[fi, rm, pol].setdefault(fkey, loc)
    groups: list[PartialPolicyBypassGroup] = []
    for fi, (rsym, ric, _, _, pms, _, _, _) in enumerate(fmeta):
        for rm in sorted(active_raw.get(fi, ())):
            for pol in pms:
                if not (ad := adopters.get((fi, rm, pol))): continue
                bp = {k: v for k, v in bypassers.get((fi, rm, pol), {}).items() if k not in ad}
                if len(ad) >= 1 and len(bp) >= 2: groups.append(PartialPolicyBypassGroup(family_root=rsym, family_qualname=ric.qualname, raw_method=rm, policy_method=pol, policy_location=SourceLocation(ric.file_path, ric.line, f'{ric.qualname}.{pol}'), adopters=tuple((ad[k] for k in sorted(ad))), bypassers=tuple((bp[k] for k in sorted(bp)))))
    return tuple(groups)

class PartialPolicyBypassDetector(JoinedRestatedFactDetector[tuple[PartialPolicyBypassGroup, ...], ReceiverMethodCallSite]):
    module_projection_families = (ReceiverMethodCallSiteFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    restated = RestatedFact(fact="These consumers reach around the family's polymorphic policy through an external base escape hatch, so policy updates apply only to adopting sites while bypassing sites silently use raw defaults.", owner='The owned class family should expose one complete consumer entrypoint that bundles the raw state with its policy.', factoring='Declare one policy-complete method on the family root (or route every consumer through the policy method) and replace every raw-state bypass.')
    finding_spec = restated.spec(PatternId.PARTIAL_POLICY_BYPASS, "Consumers bypass an owned family's polymorphic policy via an external base method", 'one complete entrypoint on the owned family replacing every raw-state bypass', 'a scanned class family inheriting an external base with a polymorphic policy method declared on >= 2 classes, where >= 1 external consumer pairs an external-base method with that policy (or a delegator) while >= 2 other external consumers call the external-base method without it', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,))
    compact_shared_group_context_builder = staticmethod(_partial_policy_bypass_groups)

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        idx = scope_context.class_index
        scanned = idx.classes_by_symbol
        tpaths = scope_context.target_file_paths
        if not (cfams := _candidate_policy_families(idx)): return {}
        if any((ric.file_path in tpaths for _, ric, _, _, _ in cfams)): return None
        tcmods = tuple((i for i in scope_context.target_items_by_family.get(ReceiverMethodCallSiteFamily, ()) if isinstance(i, ReceiverMethodCallModule)))
        tsites = tuple(((s, ng) for mod in tcmods for s in mod.sites if (ng := frozenset((n for n, _ in s.called_methods if n not in _GENERIC_EXTERNAL_METHODS)))))
        if not tsites: return {}
        ttyping = DeclaredReceiverTyping.from_projections(scope_context.class_projections, idx).scanned_instance_typing(allowed_stub_roots=frozenset(('builtins', 'typing', 'typing_extensions', 'collections')) | frozenset((r.resolved_parts[0] for _, _, _, lin, _ in cfams for s in lin if s in scanned for r in scanned[s].base_references if r.resolved_parts)))
        ocache: dict[object, frozenset[str]] = {}
        trecs: list[tuple[ReceiverMethodCallSite, frozenset[str], frozenset[str]]] = []
        for s, ng in tsites:
            if (cs := ocache.get(s.owner)) is None:
                isyms = s.owner.instance_class_symbols(ttyping)
                cs = frozenset(isyms) if isyms else frozenset()
                ocache[s.owner] = cs
            if cs: trecs.append((s, cs, ng))
        req = set(scope_context.target_module_names)
        watch: set[str] = set()
        active = False
        for _, _, fam, lin, _ in cfams:
            dmem = frozenset((m for s in lin for m in scanned[s].member_binding_names))
            traw = frozenset((m for s, sset, cnames in trecs if sset <= fam and s.enclosing_class_symbol not in lin for m in cnames if m not in dmem and m not in _GENERIC_EXTERNAL_METHODS))
            if traw:
                active = True
                watch.update(traw)
                req.update((ic.module_name for s in lin if (ic := scanned.get(s)) is not None))
        if not active: return {}
        wpat = re.compile('\\.\\s*(?:' + '|'.join((re.escape(n) for n in sorted(watch))) + ')\\b')
        imethods = [n for n in watch if n.isidentifier()]
        for mn in scope_context.modules_mentioning_identifiers(imethods) if len(imethods) == len(watch) else scope_context.sources_by_mod.keys():
            if mn not in req and '(' in (src := scope_context.sources_by_mod[mn]) and (wpat.search(src) is not None): req.add(mn)
        return {ReceiverMethodCallSiteFamily: frozenset(req)}

    def describe(self, sites: Sequence[ReceiverMethodCallSite], context: tuple[PartialPolicyBypassGroup, ...]) -> str:
        return ''

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: tuple[PartialPolicyBypassGroup, ...], config: DetectorConfig) -> list[RefactorFinding]: return [self.build_finding(f"{len(g.bypassers)} consumer(s) call `.{g.raw_method}()` on `{g.family_qualname}` without consulting polymorphic policy `.{g.policy_method}()` ({_listed((f'`{loc.symbol}` ({loc.file_path}:{loc.line})' for loc in g.bypassers))}), while peer consumer(s) {_listed((f'`{loc.symbol}` ({loc.file_path}:{loc.line})' for loc in g.adopters))} pair `.{g.raw_method}()` with `.{g.policy_method}()`. {self.restated.fact} Owner: `{g.family_qualname}` ({g.policy_location.file_path}:{g.policy_location.line}). Factoring: {self.restated.factoring} {self.restated.recipe_status}", (*g.bypassers, g.policy_location), authority_evidence=g.policy_location) for g in context]
__all__ = ('AbsentAttributeProbeDetector', 'AttributeReach', 'DeadModuleDetector', 'ExactKeySetDetector', 'ForeignAbsenceProbeDetector', 'ForwardingFacadeDetector', 'LegacyPathMarkerDetector', 'NamedAttributeDetector', 'PartialPolicyBypassDetector', 'StringKindDispatchDetector')
