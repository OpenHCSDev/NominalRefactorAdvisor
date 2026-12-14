"""Relocated probes: the shapes an absence or kind branch takes after its probe is removed.

A count of `x is None` probes drops when the probe moves behind a family
member's constant answer, a frozen record's derived bool, a fold over
call-site lambdas, a 0/1 tuple or an `X | None` parameter; the branch stays. Each detector here names one of those
spellings with the fact it restates, the owner, and the factoring. No codemod
performs these factorings yet, so every finding carries the prescription.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from operator import attrgetter
from pathlib import Path
import re
from typing import ClassVar, Generic, TypeVar

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    ScanCache,
    collect_family_items,
    suspend_cyclic_gc,
)

from nominal_refactor_advisor.class_index import (
    NATIVE_METACLASS_BASES,
    CompactClassFamilyIndex,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
    CompactRepositoryPublicExposureIndex,
)
from nominal_refactor_advisor.detectors._sibling_family_duplication import (
    external_base_qualified_names,
)
from nominal_refactor_advisor.installed_ancestry import (
    InstalledAncestry,
    external_method_declares_plural_return,
    installed_external_ancestry,
)

from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.hidden_imports import HiddenImportModuleFamily
from nominal_refactor_advisor.models import (
    ConstantSubtypeAnswerMetrics,
    EmptyFindingMetrics,
    FindingMetrics,
    OwnStateBranchAnswerMetrics,
    RefactorFinding,
    ThreadedAbsenceMetrics,
    ZeroOneTupleMetrics,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.constant_subtype_answer import (
    DeleteConstantSubtypeAnswerOperation,
    PushConstantSubtypeAnswerOperation,
)
from nominal_refactor_advisor.refactors.own_state_branch_answer import (
    OwnStateBranchAnswerOperation,
)
from nominal_refactor_advisor.refactors.threaded_absence import (
    ThreadedAbsenceToFamilyOperation,
)
from nominal_refactor_advisor.refactors.zero_one_tuple import (
    ZeroOneTupleToFamilyOperation,
)
from nominal_refactor_advisor.relocation_observations import (
    BranchRead,
    ChurchDispatchRole,
    ChurchDispatchSiteFamily,
    ChurchFamilySummary,
    ClassShape,
    ClassShapeFamily,
    ConstantAnswerSiteFamily,
    ConsumerShapeFamily,
    ConsumerShapesModule,
    IteratedAbsenceSiteFamily,
    LambdaCall,
    LambdaFoldSiteFamily,
    MemberUse,
    OptionalFieldTrampolineSiteFamily,
    OwnStateBoolSiteFamily,
    RestatingSiteFamily,
    RestatingSiteModule,
    ThreadedAbsenceSiteFamily,
    ZeroOneIterableClassFamily,
    ZeroOneIterableClassInfo,
    ZeroOneIterableModule,
    ZeroOneTupleSiteFamily,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.detectors._restated_facts import (
    EVIDENCED_CONSUMERS,
    JoinedRestatedFactDetector,
    RestatedFact,
    SingleFamilyRestatedFactDetector,
    _family_class_symbols_from_index,
    _listed,
    family_class_symbols,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.constant_subtype_answer import ConstantAnswerFamily
from nominal_refactor_advisor.refactors.constant_subtype_answer import ConstantAnswerPushConsumer
from nominal_refactor_advisor.refactors.constant_subtype_answer import ConstantAnswerPushProof
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.type_test_dispatch import InstanceDispatchKind
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.type_test_dispatch import TypeTestDispatchProof
import ast
from nominal_refactor_advisor.refactors.constant_subtype_answer import find_answer_dispatch_site
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactor_concepts import OwnStateBranchAnswerConcept
from nominal_refactor_advisor.refactors.own_state_branch_answer import OwnStateBranchAnswerProof
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.refactor_concepts import ThreadedAbsenceFamilyConcept
from nominal_refactor_advisor.refactors.threaded_absence import ThreadedAbsenceProof
from nominal_refactor_advisor.refactor_concepts import ZeroOneTupleFamilyConcept
from nominal_refactor_advisor.refactors.zero_one_tuple import ZeroOneTupleProof
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept


UseT = TypeVar("UseT", bound=MemberUse)


@dataclass(frozen=True)
class ReachingUses(Generic[UseT]):
    """The uses of one member that reach its family, and the ones shown but not counted.

    `counted` read the member off a receiver declared as a class whose
    declarations of it are the family. `uncounted` read it off a receiver no
    declaration resolves to a closed class, or one declared as a metaclass, in a
    file holding a counted use or one of the family's declarations: shown as
    detail, never admitting a finding.
    """

    counted: tuple[UseT, ...]
    uncounted: tuple[UseT, ...]

    def locations(self) -> tuple[SourceLocation, ...]:
        """Where the first counted uses stand: the finding's consumer evidence."""

        return tuple(
            SourceLocation(use.file_path, use.lineno, use.symbol)
            for use in self.counted[:EVIDENCED_CONSUMERS]
        )

    def text(self, what: str) -> str:
        """The counted uses as `what`, then the uncounted ones as detail."""

        if not self.counted:
            return f"no scanned {what}."
        located = _listed(f"{use.file_path}:{use.lineno}" for use in self.counted)
        shown = (
            " Not counted, their receiver resolves to no closed class: "
            + _listed(f"{use.file_path}:{use.lineno}" for use in self.uncounted)
            + "."
            if self.uncounted
            else ""
        )
        return f"{len(self.counted)} {what}: {located}.{shown}"


@dataclass
class MemberFamilies:
    """Which declarations of one member answer the same question.

    The class graph is the compact class index's: each class's bases as
    `resolved_base_symbols`, never a spelled name. A declaration's family is the
    set of its topmost declaring ancestors. A class whose own or an ancestor's
    base references are incomplete is open: it stays alone, never joined by a
    guess.
    """

    class_index: CompactClassFamilyIndex
    shapes: dict[str, ClassShape]
    _open_cache: dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    _creates_classes_cache: dict[str, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _family_cache: dict[tuple[str, str], str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _computed_by_member_cache: dict[str, dict[str, list[str]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def is_open(self, symbol: str) -> bool:
        cached = self._open_cache.get(symbol)
        if cached is not None:
            return cached
        classes = self.class_index.classes_by_symbol
        result = symbol not in classes or not all(
            classes[lineage].base_references_are_complete
            for lineage in (symbol, *self.class_index.ancestor_symbols(symbol))
        )
        self._open_cache[symbol] = result
        return result

    def creates_classes(self, symbol: str) -> bool:
        """Whether `symbol` is a metaclass: its lineage has a base naming one Python provides.

        An object declared as a metaclass is a class that metaclass creates,
        and no declaration names which one.
        """

        cached = self._creates_classes_cache.get(symbol)
        if cached is not None:
            return cached
        classes = self.class_index.classes_by_symbol
        result = any(
            reference.builtin_qualified_name in NATIVE_METACLASS_BASES
            for lineage in (symbol, *self.class_index.ancestor_symbols(symbol))
            if lineage in classes
            for reference in classes[lineage].base_references
        )
        self._creates_classes_cache[symbol] = result
        return result

    def declares(self, symbol: str, member: str) -> bool:
        return symbol in self.shapes and member in self.shapes[symbol].declared

    def family(self, symbol: str, member: str) -> str:
        """The topmost declarations of `member` above `symbol`, as one key."""

        key = (symbol, member)
        cached = self._family_cache.get(key)
        if cached is not None:
            return cached
        if self.is_open(symbol):
            result = f"open {symbol}"
        else:
            declaring = [
                lineage
                for lineage in (symbol, *self.class_index.ancestor_symbols(symbol))
                if self.declares(lineage, member)
            ]
            if len(declaring) <= 1:
                result = declaring[0] if declaring else ""
            else:
                result = ", ".join(
                    sorted(
                        lineage
                        for lineage in declaring
                        if not any(
                            self.declares(ancestor, member)
                            for ancestor in self.class_index.ancestor_symbols(lineage)
                        )
                    )
                )
        self._family_cache[key] = result
        return result

    @cached_property
    def _computed_symbols_by_member(self) -> dict[str, list[str]]:
        by_member: dict[str, list[str]] = defaultdict(list)
        for symbol, shape in self.shapes.items():
            for member in shape.computed:
                by_member[member].append(symbol)
        return dict(by_member)

    def computed_in_family(self, family: str, member: str) -> list[str]:
        by_family = self._computed_by_member_cache.get(member)
        if by_family is None:
            grouped: dict[str, list[str]] = defaultdict(list)
            for symbol in self._computed_symbols_by_member.get(member, ()):
                grouped[self.family(symbol, member)].append(symbol)
            by_family = dict(grouped)
            self._computed_by_member_cache[member] = by_family
        return by_family.get(family, [])

    def non_church_computed_in_family(self, family: str, member: str) -> list[str]:
        """Members of `family` whose implementation of `member` computes real work
        rather than acting as a pure Church-encoded branch selector or no-op."""

        return [
            symbol
            for symbol in self.computed_in_family(family, member)
            if (shape := self.shapes.get(symbol)) is None
            or member not in shape.church_methods
        ]

    def all_church_in_family(self, sites: Sequence[RestatingSite]) -> bool:
        """Whether every member declaring `sites[0].group` in this family is a pure
        Church-encoded dispatch override (owned by `ChurchEncodedDispatchDetector`)."""

        member = sites[0].group
        family = self.family(sites[0].detail[0], member)
        if self.non_church_computed_in_family(family, member):
            return False
        return all(
            (shape := self.shapes.get(site.detail[0])) is not None
            and member in shape.church_methods
            for site in sites
        )

    @cached_property
    def computed_by_family(self) -> dict[tuple[str, str], list[str]]:
        computed: dict[tuple[str, str], list[str]] = defaultdict(list)
        for symbol, shape in self.shapes.items():
            for member in shape.computed:
                computed[(self.family(symbol, member), member)].append(symbol)
        return dict(computed)



@dataclass
class RelocationIndex:
    """The scan's member families and the consumers that use members."""

    families: MemberFamilies
    branch_reads: dict[str, list[BranchRead]]
    lambda_calls: dict[str, list[LambdaCall]]
    typing: DeclaredReceiverTyping
    imported_modules: Mapping[str, tuple[str, ...]]
    """Each scanned module's top-level imports."""

    def imports_reach(self, source: str, target: str) -> bool:
        """Whether importing `source` loads `target`, through scanned top-level imports."""

        seen: set[str] = set()
        pending = [source]
        while pending:
            module = pending.pop()
            if module == target:
                return True
            if module not in seen:
                seen.add(module)
                pending.extend(self.imported_modules.get(module, ()))
        return False

    def movable(self, read: BranchRead, sites: Sequence[RestatingSite]) -> bool:
        """Whether `read`'s branches can move onto the modules declaring the sites. A
        branch drawing on a module that loads one of them would make that module
        import its own consumer: the branch is pinned there, and the member it tests
        is that consumer's declaration, not a restated subtype."""

        homes = {
            indexed.module_name
            for site in sites
            if (indexed := self.families.class_index.classes_by_symbol.get(site.detail[0]))
            is not None
        }
        return not any(
            source not in homes and self.imports_reach(source, home)
            for source in read.body_sources
            for home in homes
        )

    def reaching(
        self, uses: Iterable[UseT], sites: Sequence[RestatingSite]
    ) -> ReachingUses[UseT]:
        """The uses of the sites' member whose receiver is declared as a class of their family.

        A use links by the class its receiver is declared as
        (`MemberUse.receiver`), never by the member's name: the sites' own
        class counts it, open or not, since the receiver is that class; a
        closed class whose declarations of the member are the sites' family
        (`MemberFamilies.family`) counts it; any other class excludes it. An
        unresolved receiver, an open class, or a metaclass
        (`MemberFamilies.creates_classes`: the receiver is a class it creates,
        not itself) only shows it, uncounted.
        """

        member = sites[0].group
        family = self.families.family(sites[0].detail[0], member)
        counted: list[UseT] = []
        unresolved: list[UseT] = []
        for use in uses:
            match use.receiver.resolved(self.typing).class_symbols():
                case (symbol,) if self.families.creates_classes(symbol):
                    unresolved.append(use)
                case (symbol,) if symbol == sites[0].detail[0]:
                    counted.append(use)
                case (symbol,) if not self.families.is_open(symbol):
                    if self.families.family(symbol, member) == family:
                        counted.append(use)
                case _:
                    unresolved.append(use)
        shown = {use.file_path for use in counted} | {site.file_path for site in sites}
        return ReachingUses(
            tuple(counted),
            tuple(use for use in unresolved if use.file_path in shown),
        )


def _relocation_index(projections_by_family: CompactProjectionGroups) -> RelocationIndex:
    reads: dict[str, list[BranchRead]] = defaultdict(list)
    calls: dict[str, list[LambdaCall]] = defaultdict(list)
    imported: dict[str, tuple[str, ...]] = {}
    for module in ConsumerShapeFamily.modules_in(projections_by_family):
        imported[module.module_name] = module.imported_modules
        for read in module.branch_reads:
            reads[read.member].append(read)
        for call in module.lambda_calls:
            calls[call.member].append(call)
    if HiddenImportModuleFamily in projections_by_family:
        for hidden_mod in HiddenImportModuleFamily.modules_in(projections_by_family):
            imported[hidden_mod.module_name] = hidden_mod.top_level_imported_modules
    class_index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    return RelocationIndex(
        MemberFamilies(
            class_index,
            {
                shape.symbol: shape
                for module in ClassShapeFamily.modules_in(projections_by_family)
                for shape in module.classes
            },
        ),
        dict(reads),
        dict(calls),
        DeclaredReceiverTyping.from_projections(
            CompactModuleClassProjectionFamily.modules_in(projections_by_family),
            class_index,
        ),
        imported,
    )


@ScanCache.cached
def _class_symbols_by_member_name(
    modules: ParsedModuleSet,
) -> dict[str, tuple[str, ...]]:
    class_index = CompactClassFamilyIndex.from_modules(modules.modules)
    by_member: dict[str, list[str]] = defaultdict(list)
    for symbol, indexed_cls in class_index.classes_by_symbol.items():
        for member in indexed_cls.member_binding_names:
            by_member[member].append(symbol)
    return {member: tuple(symbols) for member, symbols in by_member.items()}


@ScanCache.cached
def _top_level_imported_modules_by_name(
    modules: ParsedModuleSet,
) -> dict[str, tuple[str, ...]]:
    with suspend_cyclic_gc():
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules, HiddenImportModuleFamily
        )
        result: dict[str, tuple[str, ...]] = {}
        for parsed_module in modules.modules:
            items = parsed_module.family_batch(HiddenImportModuleFamily).items
            result[parsed_module.module_name] = (
                items[0].top_level_imported_modules if items else ()
            )
        return result


def _focused_relocation_index(
    modules: ParsedModuleSet,
    class_index: CompactClassFamilyIndex,
    consumer_modules: Sequence[ConsumerShapesModule],
    shape_modules: Sequence[object],
    *,
    include_imported_modules: bool,
) -> RelocationIndex:
    reads: dict[str, list[BranchRead]] = defaultdict(list)
    calls: dict[str, list[LambdaCall]] = defaultdict(list)
    for module in consumer_modules:
        for read in module.branch_reads:
            reads[read.member].append(read)
        for call in module.lambda_calls:
            calls[call.member].append(call)
    shapes: dict[str, ClassShape] = {
        shape.symbol: shape
        for module in ClassShapeFamily.modules_in({ClassShapeFamily: shape_modules})
        for shape in module.classes
    }
    imported = (
        _top_level_imported_modules_by_name(modules)
        if include_imported_modules
        else {}
    )
    return RelocationIndex(
        MemberFamilies(class_index, shapes),
        dict(reads),
        dict(calls),
        DeclaredReceiverTyping.from_modules(modules, class_index),
        imported,
    )


class RelocationDetector(
    JoinedRestatedFactDetector[RelocationIndex, RestatingSite]
):
    """A relocation joined with the scan's class families and branch consumers."""

    compact_shared_group_context_builder = staticmethod(_relocation_index)
    focused_site_family: ClassVar[type[RestatingSiteFamily[RestatingSiteModule]] | None] = None
    focused_min_sites_per_member: ClassVar[int] = 1
    focused_needs_imported_modules: ClassVar[bool] = False

    @classmethod
    def _focused_consumer_members(
        cls, item: ConsumerShapesModule
    ) -> Iterable[str]:
        return (read.member for read in item.branch_reads)

    @classmethod
    def _focused_consumer_source_matches(
        cls, source: str, pattern: re.Pattern[str]
    ) -> bool:
        return pattern.search(source) is not None

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        site_family = cls.focused_site_family
        if site_family is None:
            return None
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(site_family, ())
            if isinstance(item, RestatingSiteModule)
            for site in item.sites
        )
        target_cons = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                ConsumerShapeFamily, ()
            )
            if isinstance(item, ConsumerShapesModule)
        )
        local_site_counts = Counter(site.group for site in target_sites)
        local_members = frozenset(
            set(local_site_counts)
            | {
                member
                for item in target_cons
                for member in cls._focused_consumer_members(item)
            }
        )
        if not local_members:
            return {}
        classes = scope_context.class_index.classes_by_symbol
        by_member: dict[str, list[str]] = defaultdict(list)
        for symbol, indexed_cls in classes.items():
            for member in indexed_cls.member_binding_names:
                if member in local_members:
                    by_member[member].append(symbol)
        surviving_members = frozenset(
            member
            for member in local_members
            if max(len(by_member.get(member, ())), local_site_counts.get(member, 0))
            >= cls.focused_min_sites_per_member
        )
        if not surviving_members:
            return {}
        declaring_mods = set(scope_context.target_module_names)
        for member in surviving_members:
            for sym in by_member.get(member, ()):
                declaring_cls = classes.get(sym)
                if declaring_cls is not None:
                    declaring_mods.add(declaring_cls.module_name)
        consumer_pattern = re.compile(
            r"\.\s*(?:"
            + "|".join(re.escape(member) for member in sorted(surviving_members))
            + r")\b"
        )
        consumer_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in consumer_mods and cls._focused_consumer_source_matches(
                source, consumer_pattern
            ):
                consumer_mods.add(mod_name)
        declaring_frozen = frozenset(declaring_mods)
        result: dict[type[CollectedFamily], frozenset[str] | None] = {
            site_family: declaring_frozen,
            ClassShapeFamily: declaring_frozen,
            ConsumerShapeFamily: frozenset(consumer_mods),
        }
        if cls.focused_needs_imported_modules:
            result[HiddenImportModuleFamily] = None
        return result

    def _detect_focused_relocation(
        self,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        site_family = self.focused_site_family
        if site_family is None:
            return []
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        local_sites = [
            site
            for m in target_modules
            for item in collect_family_items(m, site_family)
            for site in item.sites
        ]
        local_cons_by_path: dict[str, list[ConsumerShapesModule]] = defaultdict(list)
        for m in target_modules:
            local_cons_by_path[m.file_path].extend(
                collect_family_items(m, ConsumerShapeFamily)
            )
        local_members = frozenset(
            {site.group for site in local_sites}
            | {
                member
                for items in local_cons_by_path.values()
                for item in items
                for member in self._focused_consumer_members(item)
            }
        )
        if not local_members:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        by_member = _class_symbols_by_member_name(modules)
        site_candidate_paths = {
            indexed_cls.file_path
            for member in local_members
            for sym in by_member.get(member, ())
            if (indexed_cls := class_index.classes_by_symbol.get(sym)) is not None
        }
        site_candidate_modules = tuple(
            m
            for m in modules
            if m.file_path not in target_paths and m.file_path in site_candidate_paths
        )
        if site_candidate_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                site_candidate_modules, site_family
            )
        all_sites = list(local_sites)
        for m in site_candidate_modules:
            for item in collect_family_items(m, site_family):
                all_sites.extend(item.sites)
        member_counts = Counter(
            site.group for site in all_sites if site.group in local_members
        )
        surviving_members = frozenset(
            member
            for member, count in member_counts.items()
            if count >= self.focused_min_sites_per_member
        )
        if not surviving_members:
            return []
        surviving_sites = [
            site for site in all_sites if site.group in surviving_members
        ]
        consumer_pattern = re.compile(
            r"\.(?:"
            + "|".join(re.escape(member) for member in sorted(surviving_members))
            + r")\b"
        )
        extra_consumer_modules = tuple(
            m
            for m in modules
            if m.file_path not in target_paths
            and consumer_pattern.search(m.source) is not None
        )
        if extra_consumer_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                extra_consumer_modules, ConsumerShapeFamily
            )
        extra_consumer_paths = frozenset(m.file_path for m in extra_consumer_modules)
        all_cons: list[ConsumerShapesModule] = []
        for m in modules:
            if m.file_path in target_paths:
                all_cons.extend(local_cons_by_path[m.file_path])
            elif m.file_path in extra_consumer_paths:
                all_cons.extend(collect_family_items(m, ConsumerShapeFamily))
        shape_paths = {site.file_path for site in surviving_sites}
        for member in surviving_members:
            for sym in by_member.get(member, ()):
                indexed_cls = class_index.classes_by_symbol.get(sym)
                if indexed_cls is not None:
                    shape_paths.add(indexed_cls.file_path)
        shape_modules = tuple(m for m in modules if m.file_path in shape_paths)
        if shape_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                shape_modules, ClassShapeFamily
            )
        all_shapes = [
            item
            for m in shape_modules
            for item in collect_family_items(m, ClassShapeFamily)
        ]
        context = _focused_relocation_index(
            modules,
            class_index,
            all_cons,
            all_shapes,
            include_imported_modules=self.focused_needs_imported_modules,
        )
        return [
            finding
            for finding in self.findings_from_sites(surviving_sites, context)
            if any(loc.file_path in target_paths for loc in finding.evidence)
        ]

    @abstractmethod
    def group_of(self, site: RestatingSite, context: RelocationIndex) -> tuple[str, str, str]:
        """The (file, symbol, group) one finding covers."""
        raise NotImplementedError

    def metrics_for(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> FindingMetrics:
        del sites, context
        return EmptyFindingMetrics()

    def findings_from_sites(
        self, sites: Iterable[RestatingSite], context: RelocationIndex
    ) -> list[RefactorFinding]:
        groups: dict[tuple[str, str, str], list[RestatingSite]] = defaultdict(list)
        for site in sites:
            groups[self.group_of(site, context)].append(site)
        findings = []
        for _key, group in sorted(groups.items()):
            ordered = sorted(group, key=attrgetter("file_path", "lineno"))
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
                    metrics=self.metrics_for(ordered, context),
                )
            )
        return findings


class FamilyMemberRelocationDetector(RelocationDetector):
    """One finding per (member family, member): the sites are its declarations.

    `detail[0]` of each site is the declaring class's symbol.
    """

    def group_of(self, site: RestatingSite, context: RelocationIndex) -> tuple[str, str, str]:
        return (context.families.family(site.detail[0], site.group), site.group, "")

    def owner(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        family = context.families.family(sites[0].detail[0], sites[0].group)
        return f"{self.restated.owner} Declared first by: {family}."


class ConstantSubtypeAnswerDetector(
    FamilyMemberRelocationDetector,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    ClassFamilyAuthorityConcept,
):
    """Every member of a family answers one zero-argument question with a constant."""

    module_projection_families = (
        ConstantAnswerSiteFamily,
        CompactModuleClassProjectionFamily,
        ClassShapeFamily,
        ConsumerShapeFamily,
        HiddenImportModuleFamily,
    )
    supports_focused_report_scope = True
    focused_site_family = ConstantAnswerSiteFamily
    focused_min_sites_per_member = 2
    focused_needs_imported_modules = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        return self._detect_focused_relocation(modules, includes_path)
    restated = RestatedFact(
        fact="Each constant answer restates which member of the family the object is, a second copy of the subtype identity the class already is; a consumer that branches on it re-derives the subtype.",
        owner="The owner is the family: the work each consumer selects with the answer belongs on the members as an override.",
        factoring="Replace each consumer's `if x.answer:` with a call of a method named for that consumer's work, declared abstract on the family base and overridden per member with the branch body; then delete the answer.",
        operations=(
            PushConstantSubtypeAnswerOperation,
            DeleteConstantSubtypeAnswerOperation,
        ),
    )
    finding_spec = restated.spec(
        PatternId.CONSTANT_SUBTYPE_ANSWER,
        "A family's members answer which member they are",
        "a method per consumer's work, overridden on each member, instead of a constant answer the consumer branches on",
        "a zero-argument method or property returning one bool or str constant, a bool class attribute, or a bool or str ClassVar, declared by two or more members of one class family, computed by none, and read by name in a branch test",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH),
    )

    def metrics_for(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> FindingMetrics:
        member = sites[0].group
        family = context.families.family(sites[0].detail[0], member)
        counted = self.consumers(sites, context).counted
        consumer_locations = tuple(
            SourceLocation(use.file_path, use.lineno, use.symbol)
            for use in counted
        )
        consumer_symbol = (
            consumer_locations[0].symbol
            if len(consumer_locations) == 1
            else family.rsplit(".", 1)[-1]
        )
        return ConstantSubtypeAnswerMetrics(
            member_name=member,
            declaring_family=family,
            consumer_symbol=consumer_symbol,
            consumer_locations=consumer_locations,
        )

    def computed_elsewhere(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> list[str]:
        member = sites[0].group
        family = context.families.family(sites[0].detail[0], member)
        return context.families.computed_in_family(family, member)

    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool:
        return (
            len(sites) >= 2
            and not self.computed_elsewhere(sites, context)
            and bool(self.consumers(sites, context).counted)
        )

    def consumers(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> ReachingUses[BranchRead]:
        reaching = context.reaching(context.branch_reads.get(sites[0].group, ()), sites)
        return ReachingUses(
            tuple(read for read in reaching.counted if context.movable(read, sites)),
            reaching.uncounted,
        )

    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        answers = _listed(
            f"{site.detail[0].rsplit('.', 1)[-1]}={site.detail[1]}" for site in sites
        )
        return (
            f"`{sites[0].group}` is answered by a constant in {len(sites)} members "
            f"of one family ({answers}); "
            f"{self.consumers(sites, context).text('branch test(s) read the name')}"
        )

    def evidence(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> tuple[SourceLocation, ...]:
        return (
            *super().evidence(sites, context),
            *self.consumers(sites, context).locations(),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not isinstance(finding.metrics, ConstantSubtypeAnswerMetrics):
            return self.rejected_evaluation(
                "pushing a constant subtype answer needs source context and family metrics",
                (NeededInput.PROOF,),
            )
        metrics = finding.metrics
        if not metrics.consumer_locations:
            return self.rejected_evaluation(
                "finding carries no branch-read consumers",
                (NeededInput.PROOF,),
            )
        if metrics.declaring_family.startswith("open ") or ", " in metrics.declaring_family:
            return self.stopped_evaluation(
                NeedsInput(
                    f"family `{metrics.declaring_family}` is open or spans multiple roots",
                    NeededInput.PROOF,
                )
            )
        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        base_indexed = classes.get(metrics.declaring_family)
        if base_indexed is None:
            return self.rejected_evaluation(
                f"declaring family `{metrics.declaring_family}` left the source",
                (NeededInput.PROOF,),
            )
        base_target = source_rewrite_target(base_indexed)
        try:
            family = ConstantAnswerFamily.resolve(snapshot, base_target, metrics.member_name)
        except ValueError as error:
            return self.stopped_evaluation(error)

        pick = finding.metrics.picked_base
        family_bound_names: frozenset[str] = frozenset(
            name
            for sym in family.family_symbols
            for indexed in (classes[sym],)
            for name in ResolvedClassTarget.from_rewrite_target(
                snapshot,
                SourceRewriteTarget(
                    file_path=indexed.file_path, qualname=indexed.qualname
                ),
            ).bound_names
        )
        resolved_consumers: list[
            tuple[
                object,
                SourceRewriteTarget,
                ast.FunctionDef | ast.AsyncFunctionDef,
                object,
                bool,
            ]
        ] = []
        skipped_test_consumers = 0
        for consumer in metrics.consumer_locations:
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(
                consumer.file_path, base_indexed.file_path
            ):
                skipped_test_consumers += 1
                continue
            consumer_target = SourceRewriteTarget(
                file_path=consumer.file_path, qualname=consumer.symbol
            )
            try:
                _path, enclosure, function = TypeTestDispatchProof.locate_function(
                    snapshot, consumer_target
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            raw_site = find_answer_dispatch_site(
                function, consumer.line, metrics.member_name, InstanceDispatchKind()
            )
            if raw_site is None:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"branch on `{metrics.member_name}` at {consumer.file_path}:{consumer.line} "
                        "is not a pushable dispatch shape",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            is_dunder = function.name.startswith("__") and function.name.endswith("__")
            positional = (*function.args.posonlyargs, *function.args.args)
            first_param = positional[0].arg if positional else None
            enclosure_symbol = enclosure.class_receiver_symbol(snapshot)
            in_place_candidate = (
                enclosure_symbol is not None
                and enclosure_symbol in family.family_symbols
                and isinstance(raw_site.dispatch.subject, ast.Name)
                and raw_site.dispatch.subject.id == first_param
                and raw_site.dispatch.is_whole_function
            )
            name_already_bound = (
                not in_place_candidate and function.name in family_bound_names
            )
            needs_pick = (
                not (raw_site.dispatch.is_whole_function and not is_dunder)
                or name_already_bound
            )
            resolved_consumers.append(
                (consumer, consumer_target, function, raw_site, needs_pick)
            )

        if not resolved_consumers and skipped_test_consumers > 0:
            return self.stopped_evaluation(
                NeedsInput(
                    f"test-module consumer(s) cannot push `{metrics.member_name}` onto "
                    f"production family `{base_indexed.qualname}` in {base_indexed.file_path}",
                    NeededInput.SOURCE_CHANGE,
                )
            )

        whole_name_counts = Counter(
            function.name
            for _c, _t, function, _s, needs_pick in resolved_consumers
            if not needs_pick
        )
        resolved_consumers = [
            (
                consumer,
                consumer_target,
                function,
                raw_site,
                needs_pick or whole_name_counts[function.name] > 1,
            )
            for consumer, consumer_target, function, raw_site, needs_pick in resolved_consumers
        ]

        embedded_consumers = [
            consumer for consumer, _t, _f, _s, needs_pick in resolved_consumers if needs_pick
        ]
        embedded_count = len(embedded_consumers)
        existing_dispatches = family.existing_dispatch_summary(snapshot)
        consumers: list[ConstantAnswerPushConsumer] = []
        for consumer, consumer_target, function, _raw_site, needs_pick in resolved_consumers:
            if not needs_pick:
                method_name = function.name
                docstring: str | None = ast.get_docstring(function)
            elif pick is not None and pick.consumer_methods:
                matched = [
                    entry
                    for entry in pick.consumer_methods
                    if entry.line == consumer.line
                    and (entry.symbol is None or entry.symbol == consumer.symbol)
                ]
                if len(matched) == 1:
                    method_name = matched[0].name
                    docstring = matched[0].judgement
                else:
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"embedded branch on `{metrics.member_name}` at "
                            f"{consumer.symbol}:{consumer.line} needs one matching entry in "
                            "`consumer_methods` (found "
                            f"{len(matched)})" + existing_dispatches,
                            NeededInput.OWNER_PICK,
                        )
                    )
            elif pick is not None and embedded_count == 1:
                method_name = pick.name
                docstring = pick.judgement
            else:
                probe_name = "__nra_probe_answer_method"
                try:
                    ConstantAnswerPushProof.proved(
                        snapshot,
                        consumer_target,
                        consumer.line,
                        base_target,
                        metrics.member_name,
                        probe_name,
                        None,
                        family=family,
                    )
                except ValueError as error:
                    return self.stopped_evaluation(error)
                if embedded_count > 1:
                    sites = ", ".join(
                        f"{site.symbol}:{site.line}" for site in embedded_consumers
                    )
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"multiple embedded branches ({embedded_count}) on `{metrics.member_name}` "
                            f"can push onto `{base_indexed.qualname}` ({sites}); supply `owner` "
                            f"`{metrics.consumer_symbol}` with `consumer_methods` entries "
                            "(`line`, `name`, `judgement`) in `--codemod-owner-picks`"
                            + existing_dispatches,
                            NeededInput.OWNER_PICK,
                        )
                    )
                return self.stopped_evaluation(
                    NeedsInput(
                        f"embedded branch on `{metrics.member_name}` in `{consumer.symbol}` "
                        f"can push onto `{base_indexed.qualname}`; supply `owner` "
                        f"`{metrics.consumer_symbol}` with a method name and one-line judgement "
                        "in `--codemod-owner-picks`" + existing_dispatches,
                        NeededInput.OWNER_PICK,
                    )
                )
            consumers.append(
                ConstantAnswerPushConsumer(
                    target=consumer_target,
                    test_line=consumer.line,
                    method_name=method_name,
                    docstring=docstring,
                )
            )
        chosen_names = [entry.method_name for entry in consumers]
        if len(set(chosen_names)) != len(chosen_names):
            return self.stopped_evaluation(
                NeedsInput(
                    f"pushed method names for `{metrics.member_name}` on `{base_indexed.qualname}` "
                    f"must be distinct (got {chosen_names})",
                    NeededInput.OWNER_PICK,
                )
            )

        operation = PushConstantSubtypeAnswerOperation(
            target=base_target,
            member_name=metrics.member_name,
            consumers=tuple(consumers),
            delete_if_unread=True,
        )
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-push-constant-subtype-answer",
            reason=(
                f"Pushes branch consumer(s) of `{base_indexed.qualname}.{metrics.member_name}` "
                "onto polymorphic methods on the family." + existing_dispatches
            ),
        ).with_operation(operation)
        try:
            sim = recipe.simulate(snapshot)
            if not sim.is_clean:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"pushing `{metrics.member_name}` consumers produced conflicting edits",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        except ValueError as error:
            return self.stopped_evaluation(error)

        return self.executable_evaluation(recipe)


class OwnStateBranchAnswerDetector(
    RelocationDetector,
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    OwnStateBranchAnswerConcept,
):
    """A frozen record's `-> bool` derived from its own state, and branches on it."""

    module_projection_families = (
        OwnStateBoolSiteFamily,
        CompactModuleClassProjectionFamily,
        ClassShapeFamily,
        ConsumerShapeFamily,
    )
    supports_focused_report_scope = True
    focused_site_family = OwnStateBoolSiteFamily
    focused_min_sites_per_member = 1

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        return self._detect_focused_relocation(modules, includes_path)
    restated = RestatedFact(
        fact="The record is frozen, so the bool is fixed when the record is built; each branch on it restates a state of the record (an optional field present or absent, a kind) that its type does not declare.",
        owner="The owner is the record's type: its states as subtypes decided once at construction (present/absent subtypes for an optional field, one subtype per kind).",
        factoring="Decide the state where the record is built and build a subtype; move each caller's branch body onto the subtypes as a method named for the caller's work; delete the bool.",
        operations=(OwnStateBranchAnswerOperation,),
    )
    finding_spec = restated.spec(
        PatternId.OWN_STATE_BRANCH_ANSWER,
        "A frozen record's derived bool selects its callers' branches",
        "the record's states declared as subtypes, with each caller's branch body as a method on them",
        "a `-> bool` property or zero-argument method of a frozen dataclass or NamedTuple whose single return probes one of the record's own fields for absence or a kind and calls only pure builtins, read by name in a branch test",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.BRANCH_DISPATCH, ObservationTag.ATTRIBUTE_PROBE),
    )

    def metrics_for(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> FindingMetrics:
        site = sites[0]
        record_symbol = site.detail[0]
        record_qualname = site.symbol.rpartition(".")[0]
        counted = self.consumers(sites, context).counted
        consumer_locations = tuple(
            SourceLocation(use.file_path, use.lineno, use.symbol)
            for use in counted
        )
        return OwnStateBranchAnswerMetrics(
            record_symbol=record_symbol,
            record_qualname=record_qualname,
            member_name=site.group,
            accessed_as=site.detail[1],
            consumer_locations=consumer_locations,
        )

    def group_of(self, site: RestatingSite, context: RelocationIndex) -> tuple[str, str, str]:
        return (site.file_path, site.symbol, site.group)

    def consumers(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> ReachingUses[BranchRead]:
        called = sites[0].detail[1] == "method"
        return context.reaching(
            (
                read
                for read in context.branch_reads.get(sites[0].group, ())
                if read.called is called
            ),
            sites,
        )

    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool:
        return bool(self.consumers(sites, context).counted)

    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        site = sites[0]
        return (
            f"`{site.symbol}` ({site.detail[1]}) {site.detail[2]}; "
            f"{self.consumers(sites, context).text('branch test(s) select on it')}"
        )

    def evidence(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> tuple[SourceLocation, ...]:
        return (
            *super().evidence(sites, context),
            *self.consumers(sites, context).locations(),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not isinstance(
            finding.metrics, OwnStateBranchAnswerMetrics
        ):
            return self.rejected_evaluation(
                "splitting an own-state branch answer needs source context and structured metrics",
                (NeededInput.PROOF,),
            )
        metrics = finding.metrics
        if not metrics.consumer_locations:
            return self.rejected_evaluation(
                "finding carries no branch-read consumers",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        record_indexed = classes.get(metrics.record_symbol)
        if record_indexed is None:
            return self.rejected_evaluation(
                f"record `{metrics.record_symbol}` left the source",
                (NeededInput.PROOF,),
            )
        record_target = source_rewrite_target(record_indexed)
        pick = metrics.picked_base

        # Inspect consumers to see which ones are auto-named whole functions vs embedded,
        # deduplicating two same-predicate tests that share the exact same replaced span
        # (e.g. `self.has_weights() or other.has_weights()`).
        embedded_indices: list[int] = []
        consumer_entries: list[tuple[SourceRewriteTarget, int, str | None, str | None]] = []
        seen_spans: set[tuple[str, int, int]] = set()
        for consumer in metrics.consumer_locations:
            consumer_target = SourceRewriteTarget(
                file_path=consumer.file_path, qualname=consumer.symbol
            )
            try:
                _path, _enclosure, function = TypeTestDispatchProof.locate_function(
                    snapshot, consumer_target, test_line=consumer.line
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            raw_site = find_answer_dispatch_site(
                function, consumer.line, metrics.member_name, InstanceDispatchKind()
            )
            if raw_site is None:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"branch on `{metrics.member_name}` at {consumer.file_path}:{consumer.line} "
                        "is not a pushable dispatch shape",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            span_geom = SourceTextGeometry(
                snapshot.sources_by_file_path[consumer.file_path]
            )
            rep_start, rep_end = raw_site.dispatch.replaced_offsets(span_geom)
            span_key = (consumer.file_path, rep_start, rep_end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)
            is_dunder = function.name.startswith("__") and function.name.endswith("__")
            if raw_site.dispatch.is_whole_function and not is_dunder:
                consumer_entries.append(
                    (consumer_target, consumer.line, function.name, ast.get_docstring(function))
                )
            else:
                embedded_indices.append(len(consumer_entries))
                consumer_entries.append((consumer_target, consumer.line, None, None))

        needs_method_name = bool(embedded_indices)
        if pick is None or (needs_method_name and not pick.hoisted_name):
            probe_consumers = tuple(
                ConstantAnswerPushConsumer(
                    target=c_target,
                    test_line=c_line,
                    method_name=c_name or f"__nra_own_state_method_{idx}",
                    docstring=c_doc,
                )
                for idx, (c_target, c_line, c_name, c_doc) in enumerate(consumer_entries)
            )
            try:
                OwnStateBranchAnswerProof.proved(
                    snapshot,
                    record_target,
                    metrics.member_name,
                    "__NraOwnStateSubtype",
                    "Nominal state subtype.",
                    probe_consumers,
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            if len(embedded_indices) > 1:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"`{metrics.record_qualname}.{metrics.member_name}` has {len(embedded_indices)} "
                        "embedded branch consumers; supply per-consumer method names via JSON replay",
                        NeededInput.OWNER_PICK,
                    )
                )
            method_hint = (
                " and `hoisted_name` (pushed method name)"
                if needs_method_name
                else ""
            )
            return self.stopped_evaluation(
                NeedsInput(
                    f"own-state predicate `{metrics.record_qualname}.{metrics.member_name}` can split into a subtype; "
                    f"supply `owner` `{metrics.record_qualname}.{metrics.member_name}` with `name` (True-state subtype class), "
                    f"`judgement` (one-line docstring){method_hint} in `--codemod-owner-picks`",
                    NeededInput.OWNER_PICK,
                )
            )

        used_method_names: set[str] = set(record_indexed.member_binding_names)
        for desc_symbol in snapshot.overlap_class_index.descendant_symbols(metrics.record_symbol):
            desc = classes.get(desc_symbol)
            if desc is not None:
                used_method_names.update(desc.member_binding_names)
        for _t, _l, c_name, _d in consumer_entries:
            if c_name is not None:
                used_method_names.add(c_name)

        def _allocate_embedded_name(base_name: str) -> str:
            candidate = require_fresh_declaration_name(
                base_name,
                used_method_names,
                kind="method",
            )
            used_method_names.add(candidate)
            return candidate

        try:
            resolved_consumers = tuple(
                ConstantAnswerPushConsumer(
                    target=c_target,
                    test_line=c_line,
                    method_name=(
                        c_name
                        if c_name is not None
                        else _allocate_embedded_name(pick.hoisted_name or "")
                    ),
                    docstring=c_doc if c_name is not None else pick.hoisted_judgement,
                )
                for c_target, c_line, c_name, c_doc in consumer_entries
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        operation = OwnStateBranchAnswerOperation(
            target=record_target,
            member_name=metrics.member_name,
            subtype_name=pick.name,
            subtype_docstring=pick.judgement,
            consumers=resolved_consumers,
        )
        try:
            proof = OwnStateBranchAnswerProof.proved(
                snapshot,
                record_target,
                metrics.member_name,
                pick.name,
                pick.judgement,
                resolved_consumers,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class LambdaFoldDetector(FamilyMemberRelocationDetector):
    """Each override calls exactly one callable parameter and callers pass lambdas."""

    module_projection_families = (
        LambdaFoldSiteFamily,
        CompactModuleClassProjectionFamily,
        ClassShapeFamily,
        ConsumerShapeFamily,
    )
    supports_focused_report_scope = True
    focused_site_family = LambdaFoldSiteFamily
    focused_min_sites_per_member = 2

    @classmethod
    def _focused_consumer_members(
        cls, item: ConsumerShapesModule
    ) -> Iterable[str]:
        return (call.member for call in item.lambda_calls)

    @classmethod
    def _focused_consumer_source_matches(
        cls, source: str, pattern: re.Pattern[str]
    ) -> bool:
        return "lambda" in source and pattern.search(source) is not None

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        return self._detect_focused_relocation(modules, includes_path)
    restated = RestatedFact(
        fact="The method is an optional encoded as a fold: each member calls exactly one of the callables it is given, so every caller restates the family's members as lambdas at its call site.",
        owner="The owner is the family: one named method per caller's question, overridden on each member with that member's lambda body.",
        factoring="Replace each `fold(lambda ..., lambda ...)` call with a method named for the caller's question whose overrides hold the corresponding lambda bodies; delete the fold.",
    )
    finding_spec = restated.spec(
        PatternId.LAMBDA_FOLD,
        "A fold over call-site lambdas selects a family member",
        "a named method per caller's question, overridden on each member",
        "a method declared by two or more members of one family whose overrides each return a call of a different one of its parameters, called with two or more lambdas",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH),
    )

    def calls(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> ReachingUses[LambdaCall]:
        return context.reaching(context.lambda_calls.get(sites[0].group, ()), sites)

    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool:
        return (
            len({site.detail[1] for site in sites}) >= 2
            and not context.families.all_church_in_family(sites)
            and bool(self.calls(sites, context).counted)
        )

    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        overrides = _listed(
            f"{site.detail[0].rsplit('.', 1)[-1]} calls `{site.detail[1]}`" for site in sites
        )
        return (
            f"`{sites[0].group}` folds over its callables ({overrides}); "
            f"{self.calls(sites, context).text('call(s) pass lambdas')}"
        )

    def evidence(
        self, sites: Sequence[RestatingSite], context: RelocationIndex
    ) -> tuple[SourceLocation, ...]:
        return (
            *super().evidence(sites, context),
            *self.calls(sites, context).locations(),
        )


@dataclass(frozen=True)
class _ZeroOneOverrideContext:
    """Overriding-hierarchy lookup for suppressing plural-contract leaf overrides."""

    index: CompactClassFamilyIndex
    shapes_by_symbol: dict[str, ClassShape]
    module_name_by_file_path: dict[str, str]
    siblings_by_external_base: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    unscanned: CompactRepositoryPublicExposureIndex = field(
        default_factory=lambda: CompactRepositoryPublicExposureIndex(())
    )

    @cached_property
    def _ext_ancestry_cache(self) -> dict[str, InstalledAncestry | None]:
        return {}

    @classmethod
    def from_projection_groups(
        cls, projections_by_family: CompactProjectionGroups
    ) -> _ZeroOneOverrideContext:
        projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        shapes_by_symbol = {
            shape.symbol: shape
            for module in ClassShapeFamily.modules_in(projections_by_family)
            for shape in module.classes
        }
        module_name_by_file_path = {
            projection.file_path: projection.module_name
            for projection in projections
        }
        by_ext: dict[str, list[str]] = defaultdict(list)
        for sym, decl in index.classes_by_symbol.items():
            for ext_base in external_base_qualified_names(decl, index):
                by_ext[ext_base].append(sym)
        return cls(
            index=index,
            shapes_by_symbol=shapes_by_symbol,
            module_name_by_file_path=module_name_by_file_path,
            siblings_by_external_base={k: tuple(v) for k, v in by_ext.items()},
            unscanned=CompactRepositoryPublicExposureIndex(tuple(projections)),
        )

    def overrides_plural_contract(self, site: RestatingSite) -> bool:
        """Whether ``site`` overrides a base method whose family has plural returns."""

        if "." not in site.symbol:
            return False
        module_name = self.module_name_by_file_path.get(site.file_path)
        if module_name is None:
            return False
        class_qualname, method_name = site.symbol.rsplit(".", 1)
        class_symbol = f"{module_name}.{class_qualname}"
        declaring_ancestors = tuple(
            ancestor
            for ancestor in self.index.ancestor_symbols(class_symbol)
            if (shape := self.shapes_by_symbol.get(ancestor)) is not None
            and method_name in shape.declared
        )
        if declaring_ancestors:
            family_symbols = set(declaring_ancestors)
            for ancestor in declaring_ancestors:
                family_symbols.update(self.index.descendant_symbols(ancestor))
            for member_symbol in family_symbols:
                shape = self.shapes_by_symbol.get(member_symbol)
                if (
                    shape is not None
                    and method_name in shape.computed
                    and method_name not in shape.zero_one_methods
                ):
                    return True
        class_decl = self.index.classes_by_symbol.get(class_symbol)
        if class_decl is None:
            return False
        for ext_base in external_base_qualified_names(class_decl, self.index):
            ancestry = installed_external_ancestry(
                ext_base, self.unscanned, self._ext_ancestry_cache
            )
            if ancestry is not None:
                if (
                    method_name not in ancestry.member_names
                    and not ancestry.dispatches(method_name)
                ):
                    continue
                if external_method_declares_plural_return(
                    ext_base, method_name, self.unscanned
                ):
                    return True
            for sibling_symbol in self.siblings_by_external_base.get(ext_base, ()):
                if sibling_symbol == class_symbol:
                    continue
                shape = self.shapes_by_symbol.get(sibling_symbol)
                if (
                    shape is not None
                    and method_name in shape.computed
                    and method_name not in shape.zero_one_methods
                ):
                    return True
        return False


class ZeroOneTupleDetector(
    JoinedRestatedFactDetector[_ZeroOneOverrideContext, RestatingSite],
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    ZeroOneTupleFamilyConcept,
):
    """A function whose returns are all `()` or `(x,)`, with both."""

    module_projection_families = (
        ZeroOneTupleSiteFamily,
        ClassShapeFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(
        _ZeroOneOverrideContext.from_projection_groups
    )

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        local_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                ZeroOneTupleSiteFamily, ()
            )
            if isinstance(item, RestatingSiteModule)
            for site in item.sites
        )
        if not local_sites:
            return {}
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        mod_by_path = scope_context.mod_name_by_file_path
        needed_mods = set(scope_context.target_module_names)
        needed_ext_bases: set[str] = set()
        for site in local_sites:
            if "." not in site.symbol:
                continue
            module_name = mod_by_path.get(site.file_path)
            if module_name is None:
                continue
            class_qualname, _method_name = site.symbol.rsplit(".", 1)
            class_symbol = f"{module_name}.{class_qualname}"
            for ancestor in class_index.ancestor_symbols(class_symbol):
                anc_cls = classes.get(ancestor)
                if anc_cls is not None:
                    needed_mods.add(anc_cls.module_name)
                for desc in class_index.descendant_symbols(ancestor):
                    desc_cls = classes.get(desc)
                    if desc_cls is not None:
                        needed_mods.add(desc_cls.module_name)
            class_decl = classes.get(class_symbol)
            if class_decl is not None:
                needed_ext_bases.update(
                    external_base_qualified_names(class_decl, class_index)
                )
        if needed_ext_bases:
            for decl in classes.values():
                if external_base_qualified_names(decl, class_index) & needed_ext_bases:
                    needed_mods.add(decl.module_name)
        return {
            ZeroOneTupleSiteFamily: scope_context.target_module_names,
            ClassShapeFamily: frozenset(needed_mods),
        }

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(m for m in modules if includes_path(m.path))
        local_sites = [
            site
            for m in target_modules
            for item in collect_family_items(m, ZeroOneTupleSiteFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        module_name_by_file_path = {m.file_path: m.module_name for m in target_modules}
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        needed_paths: set[str] = set()
        needed_ext_bases: set[str] = set()
        for site in local_sites:
            if "." not in site.symbol:
                continue
            module_name = module_name_by_file_path.get(site.file_path)
            if module_name is None:
                continue
            class_qualname, _method_name = site.symbol.rsplit(".", 1)
            class_symbol = f"{module_name}.{class_qualname}"
            for ancestor in class_index.ancestor_symbols(class_symbol):
                anc_cls = class_index.classes_by_symbol.get(ancestor)
                if anc_cls is not None:
                    needed_paths.add(anc_cls.file_path)
                for desc in class_index.descendant_symbols(ancestor):
                    desc_cls = class_index.classes_by_symbol.get(desc)
                    if desc_cls is not None:
                        needed_paths.add(desc_cls.file_path)
            class_decl = class_index.classes_by_symbol.get(class_symbol)
            if class_decl is not None:
                needed_ext_bases.update(
                    external_base_qualified_names(class_decl, class_index)
                )
        siblings_by_external_base: dict[str, tuple[str, ...]] = {}
        if needed_ext_bases:
            by_ext: dict[str, list[str]] = defaultdict(list)
            for sym, decl in class_index.classes_by_symbol.items():
                shared = external_base_qualified_names(decl, class_index) & needed_ext_bases
                if not shared:
                    continue
                for ext_base in shared:
                    by_ext[ext_base].append(sym)
                needed_paths.add(decl.file_path)
            siblings_by_external_base = {k: tuple(v) for k, v in by_ext.items()}
        shapes_by_symbol = (
            {
                shape.symbol: shape
                for m in modules
                if m.file_path in needed_paths
                for mod_shapes in collect_family_items(m, ClassShapeFamily)
                for shape in mod_shapes.classes
            }
            if needed_paths
            else {}
        )
        unscanned = CompactRepositoryPublicExposureIndex(
            CompactModuleClassHeader.from_modules(modules.modules)
        )
        context = _ZeroOneOverrideContext(
            index=class_index,
            shapes_by_symbol=shapes_by_symbol,
            module_name_by_file_path=module_name_by_file_path,
            siblings_by_external_base=siblings_by_external_base,
            unscanned=unscanned,
        )
        return self.findings_from_sites(local_sites, context)
    restated = RestatedFact(
        fact="Returning `()` or a one-element tuple spells present and absent as a collection, so each caller that iterates it branches on absence without naming it.",
        owner="The owner is a family with a present member and an absent member (or a null member) that the function returns instead.",
        factoring="Return a member of a present/absent family instead of the tuple, and move each `for x in ...:` consumer body onto the present member as a method the absent member answers with nothing.",
        operations=(ZeroOneTupleToFamilyOperation,),
    )
    finding_spec = restated.spec(
        PatternId.ZERO_ONE_TUPLE,
        "A 0/1 tuple stands for presence and absence",
        "a present/absent family returned instead of the tuple",
        "a function whose every return is `()` or a one-element tuple, with both",
        (),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def restates(
        self, site: RestatingSite, context: _ZeroOneOverrideContext
    ) -> bool:
        """Suppress leaf overrides fulfilling a plural base contract (paper1 Thm 6.1)."""

        return not context.overrides_plural_contract(site)

    def finding_context(
        self, sites: Sequence[RestatingSite], context: _ZeroOneOverrideContext
    ) -> dict[str, object]:
        del context
        return {"metrics": ZeroOneTupleMetrics(function_symbol=sites[0].symbol)}

    def describe(
        self, sites: Sequence[RestatingSite], context: _ZeroOneOverrideContext
    ) -> str:
        del context
        return f"`{sites[0].symbol}` encodes absence as a 0/1 tuple: it returns `()` on one path and `(x,)` on another."

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "0/1 tuple refactoring requires source context and finding evidence",
                (NeededInput.PROOF,),
            )
        if not isinstance(finding.metrics, ZeroOneTupleMetrics):
            return self.rejected_evaluation(
                "0/1 tuple finding is missing structured metrics",
                (NeededInput.PROOF,),
            )
        metrics = finding.metrics
        snapshot = context.execution_snapshot()
        target = self.primary_evidence_target(finding)
        pick = metrics.picked_base
        if pick is None:
            try:
                probe_proof = ZeroOneTupleProof.proved(
                    snapshot,
                    target,
                    "_NraZeroOneTupleFamily",
                    "Nominal held/absent family.",
                    "apply",
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            loop_hint = probe_proof.pushed_loop_plan.owner_pick_hint()
            return self.stopped_evaluation(
                NeedsInput(
                    f"0/1 tuple return in `{metrics.function_symbol}` can become a held/absent family; "
                    f"supply `owner` `{metrics.function_symbol}` with `name` (family base class) "
                    f"and `judgement` (one-line docstring){loop_hint} in `--codemod-owner-picks`",
                    NeededInput.OWNER_PICK,
                )
            )
        family_name = pick.name
        family_docstring = pick.judgement
        method_name = pick.hoisted_name or "apply"
        method_docstring = pick.hoisted_judgement
        try:
            proof = ZeroOneTupleProof.proved(
                snapshot,
                target,
                family_name,
                family_docstring,
                method_name,
                method_docstring,
            )
            operation = ZeroOneTupleToFamilyOperation(
                target=target,
                family_name=family_name,
                family_docstring=family_docstring,
                method_name=method_name,
                method_docstring=method_docstring,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class ThreadedAbsenceDetector(
    JoinedRestatedFactDetector[frozenset[str], RestatingSite],
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    ThreadedAbsenceFamilyConcept,
):
    """An undefaulted `X | None` parameter compared with None in its own body, or
    the `None` default its private callees are passed."""

    module_projection_families = (ThreadedAbsenceSiteFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(family_class_symbols)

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
            for item in collect_family_items(m, ThreadedAbsenceSiteFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        if any(site.detail[1] for site in local_sites):
            context = _family_class_symbols_from_index(
                CompactClassFamilyIndex.from_modules(tuple(modules))
            )
        else:
            context = frozenset()
        return self.findings_from_sites(local_sites, context)
    restated = RestatedFact(
        fact="The caller already knows whether the value is there, yet passes it as `X | None` and the callee asks again, so absence is restated at every function the value is threaded through.",
        owner="The owner is the caller's contract or the value's type: narrow `X | None` to `X` if all callers pass non-optional values, split literal-`None` callers into two non-optional methods, or use a holding family when genuine runtime optionality must cross boundaries.",
        factoring="First check whether all callers already pass non-optional `X` (narrow the parameter to `X`) or pass literal `None` (split into two non-optional methods, or read the default from its owner). Only when genuine runtime absence crosses boundaries, pass a member of a held/absent family instead of `X | None` so the callee calls one method on it and deletes the `is None` probes.",
        operations=(ThreadedAbsenceToFamilyOperation,),
    )
    finding_spec = restated.spec(
        PatternId.THREADED_ABSENCE,
        "Absence is threaded through a parameter and asked again",
        "check if callers already pass non-optional `X` or literal `None` -> narrow the parameter or split methods first; otherwise pass a held/absent family instead of `X | None` with the callee's branches as its methods",
        "a parameter annotated `X | None` or `Optional[X]` without a default, compared with None in the function's own body other than to choose between itself and a replacement",
        (),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def restates(self, site: RestatingSite, context: frozenset[str]) -> bool:
        """A probe whose None branch answers with a family class is that family's decoder."""

        return site.detail[1] not in context

    def finding_context(
        self, sites: Sequence[RestatingSite], context: frozenset[str]
    ) -> dict[str, object]:
        del context
        primary = sites[0]
        return {
            "metrics": ThreadedAbsenceMetrics(
                function_symbol=primary.symbol,
                parameter_name=primary.group,
                probe_lines=tuple(sorted({site.lineno for site in sites})),
            )
        }

    def describe(self, sites: Sequence[RestatingSite], context: frozenset[str]) -> str:
        probes = _listed(f"line {site.lineno} `{site.group} {site.detail[0]}`" for site in sites)
        return (
            f"{sites[0].symbol} takes `{sites[0].group}` as `X | None` and probes it "
            f"{len(sites)} time(s): {probes}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "threaded-absence refactoring requires source context and finding evidence",
                (NeededInput.PROOF,),
            )
        if not isinstance(finding.metrics, ThreadedAbsenceMetrics):
            return self.rejected_evaluation(
                "threaded-absence finding is missing structured metrics",
                (NeededInput.PROOF,),
            )
        metrics = finding.metrics
        snapshot = context.execution_snapshot()
        primary = finding.evidence[0]
        target = SourceRewriteTarget(
            file_path=primary.file_path, qualname=primary.symbol
        )
        probe_line = metrics.probe_lines[0] if metrics.probe_lines else primary.line
        pick = metrics.picked_base
        if pick is None:
            try:
                probe_proof = ThreadedAbsenceProof.proved(
                    snapshot,
                    target,
                    metrics.parameter_name,
                    probe_line,
                    "__NraThreadedAbsenceFamily",
                    "Nominal held/absent family.",
                    "__nra_threaded_absence_method",
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            default_method_hint = (
                f" (defaults to `{probe_proof.function.name}` if `hoisted_name` is omitted)"
                if probe_proof.site.is_whole_function
                else "; also supply `hoisted_name` for the method name"
            )
            return self.stopped_evaluation(
                NeedsInput(
                    f"threaded absence on `{metrics.parameter_name}` in `{metrics.function_symbol}` "
                    f"can become a held/absent family; supply `owner` `{metrics.function_symbol}` "
                    f"with `name` (family base class) and `judgement` (one-line docstring)"
                    f"{default_method_hint} in `--codemod-owner-picks`",
                    NeededInput.OWNER_PICK,
                )
            )
        family_name = pick.name
        family_docstring = pick.judgement
        method_name = pick.hoisted_name or primary.symbol.rsplit(".", 1)[-1]
        method_docstring = pick.hoisted_judgement
        try:
            proof = ThreadedAbsenceProof.proved(
                snapshot,
                target,
                metrics.parameter_name,
                probe_line,
                family_name,
                family_docstring,
                method_name,
                method_docstring,
            )
            operation = ThreadedAbsenceToFamilyOperation(
                target=target,
                parameter_name=metrics.parameter_name,
                probe_line=probe_line,
                family_name=family_name,
                family_docstring=family_docstring,
                method_name=method_name,
                method_docstring=method_docstring,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


class ChurchEncodedDispatchDetector(FamilyMemberRelocationDetector):
    """A class family's overrides only select/call caller parameters or no-op."""

    module_projection_families = (
        ChurchDispatchSiteFamily,
        CompactModuleClassProjectionFamily,
        ClassShapeFamily,
        ConsumerShapeFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                ChurchDispatchSiteFamily, ()
            )
            if isinstance(item, RestatingSiteModule)
            for site in item.sites
        )
        if not target_sites:
            return {}
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        needed_mods = set(scope_context.target_module_names)
        seen_pairs: set[tuple[str, str]] = set()
        for site in target_sites:
            class_sym = site.detail[0]
            member = site.group
            pair = (class_sym, member)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            lineage = (class_sym, *class_index.ancestor_symbols(class_sym))
            declaring_ancestors = [
                anc
                for anc in lineage
                if anc in classes and member in classes[anc].member_binding_names
            ]
            for anc in declaring_ancestors:
                needed_mods.add(classes[anc].module_name)
                for desc in class_index.descendant_symbols(anc):
                    desc_cls = classes.get(desc)
                    if (
                        desc_cls is not None
                        and member in desc_cls.member_binding_names
                    ):
                        needed_mods.add(desc_cls.module_name)
                        for desc_anc in class_index.ancestor_symbols(desc):
                            desc_anc_cls = classes.get(desc_anc)
                            if (
                                desc_anc_cls is not None
                                and member in desc_anc_cls.member_binding_names
                            ):
                                needed_mods.add(desc_anc_cls.module_name)
        needed_frozen = frozenset(needed_mods)
        return {
            ChurchDispatchSiteFamily: needed_frozen,
            ClassShapeFamily: needed_frozen,
            ConsumerShapeFamily: frozenset(),
        }

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(
            m for m in modules if includes_path(m.path) and "class " in m.source
        )
        if not target_modules:
            return []
        local_church = [
            item
            for m in target_modules
            for item in collect_family_items(m, ChurchDispatchSiteFamily)
        ]
        target_sites = [site for item in local_church for site in item.sites]
        if not target_sites:
            return []
        del config
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        classes = class_index.classes_by_symbol
        needed_paths: set[str] = {m.file_path for m in target_modules}
        seen_pairs: set[tuple[str, str]] = set()
        for site in target_sites:
            class_sym = site.detail[0]
            member = site.group
            pair = (class_sym, member)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            lineage = (class_sym, *class_index.ancestor_symbols(class_sym))
            declaring_ancestors = [
                anc
                for anc in lineage
                if anc in classes
                and member in classes[anc].method_names
            ]
            for anc in declaring_ancestors:
                needed_paths.add(classes[anc].file_path)
                for desc in class_index.descendant_symbols(anc):
                    desc_cls = classes.get(desc)
                    if (
                        desc_cls is not None
                        and member in desc_cls.method_names
                    ):
                        needed_paths.add(desc_cls.file_path)
                        for desc_anc in class_index.ancestor_symbols(desc):
                            desc_anc_cls = classes.get(desc_anc)
                            if (
                                desc_anc_cls is not None
                                and member in desc_anc_cls.method_names
                            ):
                                needed_paths.add(desc_anc_cls.file_path)
        target_paths = frozenset(m.file_path for m in target_modules)
        all_church = list(local_church)
        all_shapes = [
            item
            for m in target_modules
            for item in collect_family_items(m, ClassShapeFamily)
        ]
        for m in modules:
            if m.file_path in target_paths or m.file_path not in needed_paths:
                continue
            all_church.extend(collect_family_items(m, ChurchDispatchSiteFamily))
            all_shapes.extend(collect_family_items(m, ClassShapeFamily))
        shapes = {
            shape.symbol: shape
            for item in all_shapes
            for shape in item.classes
        }
        context = RelocationIndex(
            MemberFamilies(class_index, shapes),
            {},
            {},
            DeclaredReceiverTyping.from_projections((), class_index),
            {},
        )
        return [
            finding
            for finding in self.findings_from_sites(
                (site for item in all_church for site in item.sites),
                context,
            )
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]
    restated = RestatedFact(
        fact="The method Church-encodes an `isinstance` branch across the family (`select_*(a, b)` or `when_<Subclass>(action)`): overrides never read receiver state and only pick or invoke caller-supplied branch arguments, so every caller still owns both branches outside the lattice.",
        owner="The owner is the class family: one domain method per consumer operation, with each subclass owning its actual work instead of selecting caller arguments.",
        factoring="Delete the branch-selector or `when_<Subclass>` hook and move the caller's domain operation onto the family base and overriding subclasses directly.",
    )
    finding_spec = restated.spec(
        PatternId.CHURCH_ENCODED_DISPATCH,
        "A class family Church-encodes branch selection via caller parameters or no-op hooks",
        "domain methods owned by the family subclasses instead of parameter selectors or `when_<Subclass>` callback hooks",
        "two or more concrete overrides in one class family with no non-Church computation in the family, where overrides either invoke a caller callback vs no-op/return a parameter, or return distinct parametric (`Any`/unannotated/`TypeVar`/`Callable`) parameters",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH),
    )

    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool:
        if len(sites) < 2:
            return False
        member = sites[0].group
        family = context.families.family(sites[0].detail[0], member)
        if context.families.non_church_computed_in_family(family, member):
            return False
        summary = ChurchFamilySummary()
        for site in sites:
            ChurchDispatchRole.__registry__[site.detail[1]].record_in(
                summary, site.detail[2]
            )
        return summary.is_church_encoded()

    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        del context
        overrides = _listed(
            ChurchDispatchRole.__registry__[site.detail[1]].describe(
                site.detail[0].rsplit(".", 1)[-1], site.detail[2]
            )
            for site in sites
        )
        return (
            f"`{sites[0].group}` Church-encodes dispatch across {len(sites)} members "
            f"of one family ({overrides})."
        )


class OptionalFieldTrampolineDetector(SingleFamilyRestatedFactDetector):
    """An instance method probing `self.<attr> is [not] None` solely to call a parameter callback."""

    module_projection_family = OptionalFieldTrampolineSiteFamily
    restated = RestatedFact(
        fact="The class still stores a flat `T | None` attribute and hides the absence check behind a caller-supplied callback parameter (`resolve_*(cb)` / `with_*(fn)` / `render_content(on_a=..., on_b=...)`), relocating the `None` probe without splitting the state.",
        owner="The owner is the class's nominal state family: separate present and absent subclasses decided once at construction.",
        factoring="Split the flat `T | None` class into explicit nominal state subclasses (or use a shared present/absent family), move the caller's domain operation onto those subclasses as a polymorphic method, and delete the callback trampoline.",
    )
    finding_spec = restated.spec(
        PatternId.OPTIONAL_FIELD_TRAMPOLINE,
        "A flat `T | None` class hides an absence check behind a callback trampoline",
        "explicit present/absent state subclasses owning the domain operation directly",
        "an instance method that tests `self.<attr> is [not] None` solely to invoke caller-supplied callback parameters or forward `self.<attr>` to a callback parameter",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.ATTRIBUTE_PROBE, ObservationTag.BRANCH_DISPATCH),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        return (
            f"`{site.symbol}` probes flat optional attribute(s) `{site.detail[1]}` "
            f"for `None` to dispatch callback parameter(s) `{site.detail[2]}`."
        )


@dataclass(frozen=True)
class _IteratedAbsenceContext:
    """Resolved 0/1-iterable absence wrapper classes, factories, and returning callables."""

    wrapper_classes: frozenset[str]
    wrapper_factories: frozenset[tuple[str, str]]
    wrapper_producers: dict[str, str]

    @classmethod
    def from_projection_groups(
        cls, projections_by_family: CompactProjectionGroups
    ) -> _IteratedAbsenceContext:
        index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        return cls.from_index_and_items(
            index, ZeroOneIterableClassFamily.modules_in(projections_by_family)
        )

    @classmethod
    def from_index_and_items(
        cls,
        index: CompactClassFamilyIndex,
        iter_modules: Iterable[ZeroOneIterableModule],
    ) -> _IteratedAbsenceContext:
        info_by_symbol: dict[str, ZeroOneIterableClassInfo] = {}
        return_types: dict[str, str] = {}
        for module in iter_modules:
            for info in module.classes:
                info_by_symbol[info.symbol] = info
            for fn_symbol, target_symbol in module.return_types:
                return_types[fn_symbol] = target_symbol

        wrapper_classes: set[str] = set()
        wrapper_factories: set[tuple[str, str]] = set()
        seen_roots: set[str] = set()

        for symbol in sorted(info_by_symbol):
            ancestors = tuple(
                anc
                for anc in index.ancestor_symbols(symbol)
                if anc in info_by_symbol
            )
            roots = ancestors or (symbol,)
            for root in roots:
                if root in seen_roots:
                    continue
                seen_roots.add(root)
                family_members = {root} | set(index.descendant_symbols(root))
                family_arities: set[int] = set()
                has_domain_methods = False
                for member in family_members:
                    member_info = info_by_symbol.get(member)
                    if member_info is None:
                        continue
                    family_arities.update(member_info.iter_arities)
                    if member_info.has_domain_methods:
                        has_domain_methods = True
                if family_arities != {0, 1}:
                    continue
                if not has_domain_methods:
                    wrapper_classes.update(family_members)
                for member in family_members:
                    member_info = info_by_symbol.get(member)
                    if member_info is None:
                        continue
                    for factory_name in member_info.none_factories:
                        wrapper_factories.add((member, factory_name))

        wrapper_producers = {
            fn_symbol: target
            for fn_symbol, target in return_types.items()
            if target in wrapper_classes
        }
        return cls(
            wrapper_classes=frozenset(wrapper_classes),
            wrapper_factories=frozenset(wrapper_factories),
            wrapper_producers=wrapper_producers,
        )

    def matches(self, site: RestatingSite) -> bool:
        callee_symbol, method_name, iter_kind, _display, _loop_kind = site.detail
        if iter_kind == "factory":
            return (
                (callee_symbol, method_name) in self.wrapper_factories
                or callee_symbol in self.wrapper_classes
            )
        return (
            callee_symbol in self.wrapper_classes
            or callee_symbol in self.wrapper_producers
        )


class IteratedAbsenceWrapperDetector(
    JoinedRestatedFactDetector[_IteratedAbsenceContext, RestatingSite]
):
    """A `for` loop or comprehension iterating over a 0/1-yielding absence wrapper."""

    module_projection_families = (
        IteratedAbsenceSiteFamily,
        ZeroOneIterableClassFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(
        _IteratedAbsenceContext.from_projection_groups
    )

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        local_sites = [
            site
            for item in scope_context.target_items_by_family.get(
                IteratedAbsenceSiteFamily, ()
            )
            for site in item.sites  # type: ignore[attr-defined]
        ]
        if not local_sites:
            return {}
        iter_mods = {
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if "def __iter__" in src
        }
        if not iter_mods:
            return {}
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        needed_mods: set[str] = set(iter_mods) | set(scope_context.target_module_names)
        for sym, indexed in classes.items():
            if indexed.module_name not in iter_mods:
                continue
            for anc in class_index.ancestor_symbols(sym):
                if (anc_cls := classes.get(anc)) is not None:
                    needed_mods.add(anc_cls.module_name)
                for desc in class_index.descendant_symbols(anc):
                    if (desc_cls := classes.get(desc)) is not None:
                        needed_mods.add(desc_cls.module_name)
            for desc in class_index.descendant_symbols(sym):
                if (desc_cls := classes.get(desc)) is not None:
                    needed_mods.add(desc_cls.module_name)
        for site in local_sites:
            callee = site.detail[0] if site.detail else ""
            if callee:
                parts = callee.split(".")
                for i in range(1, len(parts)):
                    prefix = ".".join(parts[:i])
                    if prefix in scope_context.sources_by_mod:
                        needed_mods.add(prefix)
        return {
            IteratedAbsenceSiteFamily: scope_context.target_module_names,
            ZeroOneIterableClassFamily: frozenset(needed_mods),
        }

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
            for item in collect_family_items(m, IteratedAbsenceSiteFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        iter_modules = [m for m in modules if "def __iter__" in m.source]
        if not iter_modules:
            return []
        iter_items = [
            item
            for m in iter_modules
            for item in collect_family_items(m, ZeroOneIterableClassFamily)
        ]
        iter_class_infos = [
            cls_info
            for item in iter_items
            for cls_info in item.classes
            if cls_info.iter_arities
        ]
        if not iter_class_infos:
            return []
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        iter_arities_by_sym = {info.symbol: info.iter_arities for info in iter_class_infos}
        candidate_family_members: set[str] = set()
        seen_roots: set[str] = set()
        for sym in iter_arities_by_sym:
            ancestors = tuple(
                anc for anc in class_index.ancestor_symbols(sym) if anc in class_index.classes_by_symbol
            )
            roots = ancestors or (sym,)
            for root in roots:
                if root in seen_roots:
                    continue
                seen_roots.add(root)
                members = {root} | set(class_index.descendant_symbols(root))
                arities: set[int] = set()
                for member in members:
                    arities.update(iter_arities_by_sym.get(member, ()))
                if arities == {0, 1}:
                    candidate_family_members.update(members)
        if not candidate_family_members:
            return []
        needed_paths = {
            class_index.classes_by_symbol[sym].file_path
            for sym in candidate_family_members
            if sym in class_index.classes_by_symbol
        }
        callee_symbols = frozenset(site.detail[0] for site in local_sites if site.detail[0])
        callee_prefixes: set[str] = set()
        for sym in callee_symbols:
            parts = sym.split(".")
            for i in range(1, len(parts)):
                callee_prefixes.add(".".join(parts[:i]))
        iter_paths = {m.file_path for m in iter_modules}
        wrapper_items = list(iter_items)
        for m in modules:
            if m.file_path in iter_paths:
                continue
            if m.file_path in needed_paths or m.module_name in callee_prefixes:
                wrapper_items.extend(collect_family_items(m, ZeroOneIterableClassFamily))
        context = _IteratedAbsenceContext.from_index_and_items(class_index, wrapper_items)
        return self.findings_from_sites(local_sites, context)
    restated = RestatedFact(
        fact="Iterating a zero-or-one presence wrapper (`for x in Wrapper.from_optional(v):`) restates `if v is not None:` as a loop while keeping the branch body at every consumer instead of on a domain owner.",
        owner="The owner is a domain family with present and absent members that own the consumer's operation as polymorphic methods, rather than a generic 0/1 iterable box.",
        factoring="Delete the zero-or-one presence loop and move the branch body onto a real domain family's present and absent subclasses (or decide absence once at the boundary without wrapping it in a 0/1 iterator).",
    )
    finding_spec = restated.spec(
        PatternId.ITERATED_ABSENCE_WRAPPER,
        "Absence probe disguised as zero-or-one iteration",
        "domain methods owned by present/absent subclasses instead of a 0/1-yielding iterable wrapper",
        "a `for` loop or comprehension iterating over a zero-or-one iterable wrapper class, an `is None` factory returning zero-or-one iterable members, or a callable annotated to return one",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH),
    )

    def restates(self, site: RestatingSite, context: _IteratedAbsenceContext) -> bool:
        return context.matches(site)

    def describe(
        self, sites: Sequence[RestatingSite], context: _IteratedAbsenceContext
    ) -> str:
        del context
        primary = sites[0]
        display = primary.detail[3]
        loop_sites = _listed(f"line {site.lineno} ({site.detail[4]})" for site in sites)
        return (
            f"`{primary.symbol}` probes absence by iterating `{display}` "
            f"at {loop_sites}."
        )


__all__ = (
    "ChurchEncodedDispatchDetector",
    "ConstantSubtypeAnswerDetector",
    "IteratedAbsenceWrapperDetector",
    "LambdaFoldDetector",
    "OptionalFieldTrampolineDetector",
    "OwnStateBranchAnswerDetector",
    "ThreadedAbsenceDetector",
    "ZeroOneTupleDetector",
)
