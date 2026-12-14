"""False distinctions: tests, classes and members that distinguish in name only.

Each detector here names code that tells cases apart and then treats them the
same, the fact that distinction restates, and the factoring that removes it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
    ModuleClassTypingProjection,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactors.false_distinctions import (
    CollapseIdenticalArmsOperation,
    FoldEnumMembersOperation,
    RedirectEmptySubclassOperation,
    MergeTypeTestArmsOperation,
)
from nominal_refactor_advisor.false_distinction_observations import (
    EmptySubclassIndex,
    EnumMemberIndex,
    EnumUseSiteFamily,
    EmptySubclassSiteFamily,
    IdenticalArmsSiteFamily,
    UndistinguishedTypeArmsSiteFamily,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.taxonomy import ObservationTag
from nominal_refactor_advisor.detectors._restated_facts import (
    JoinedRestatedFactDetector,
    RestatedFact,
    SingleFamilyRestatedFactDetector,
    _listed,
)
from nominal_refactor_advisor.refactors.false_distinctions import ScopeBranchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.false_distinctions import EnumFoldProof


class IdenticalArmsDetector(
    SingleFamilyRestatedFactDetector,
    ScopeBranchFindingRecipeSynthesizer,
):
    """A branch whose every arm is the same code."""

    module_projection_family = IdenticalArmsSiteFamily
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        local_sites = [
            site
            for module in modules
            if includes_path(module.path)
            for item in collect_family_items(module, IdenticalArmsSiteFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        return self.findings_from_sites(local_sites, None)
    restated = RestatedFact(
        fact="Every arm of the branch runs the same code, so its tests distinguish cases that the code then treats identically; the distinction exists in the tests alone.",
        owner="The owner is the one arm: it runs whatever the tests say.",
        factoring="Replace the branch with its one arm and delete the tests; a test whose evaluation can have an effect stays, so that branch is not collapsed.",
        operations=(CollapseIdenticalArmsOperation,),
    )
    finding_spec = restated.spec(
        PatternId.IDENTICAL_ARMS,
        "Every arm of a branch runs the same code",
        "the branch replaced by its one arm, its tests deleted",
        "an if/elif ladder with a final else, a conditional expression or a match ending in `case _:` whose arms are the same code, or `if test: S` followed directly by the same S that leaves the block",
        (),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        branches = _listed(
            f"line {site.lineno} on {' / '.join(f'`{test}`' for test in site.detail)}"
            for site in sites
        )
        return f"`{sites[0].symbol}` branches with identical arms: {branches}."

    operation_type = CollapseIdenticalArmsOperation

    recipe_reason = "Every arm runs the same code; the branch becomes that code."


class UndistinguishedTypeTestDetector(
    SingleFamilyRestatedFactDetector,
    ScopeBranchFindingRecipeSynthesizer,
):
    """`isinstance` rungs that run the same code as their neighbour or as the else."""

    module_projection_family = UndistinguishedTypeArmsSiteFamily
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        local_sites = [
            site
            for module in modules
            if includes_path(module.path)
            for item in collect_family_items(module, UndistinguishedTypeArmsSiteFamily)
            for site in item.sites
        ]
        if not local_sites:
            return []
        return self.findings_from_sites(local_sites, None)
    restated = RestatedFact(
        fact="The type tests tell these classes apart, then run the same code for each, so the ladder spells a distinction between them that nothing uses.",
        owner="The owner is one test: a single `isinstance` with every class whose arm is the same, or the else that already runs that code.",
        factoring="Merge adjacent rungs with the same body into one `isinstance(subject, (A, B))`, and delete trailing rungs whose body is the else body; rungs that are not adjacent stay, since moving a test above another would change which arm an instance of both classes takes.",
        operations=(MergeTypeTestArmsOperation,),
    )
    finding_spec = restated.spec(
        PatternId.UNDISTINGUISHED_TYPE_TEST,
        "Type tests tell classes apart that the code treats identically",
        "one type test per distinct arm",
        "an if/elif ladder whose every test is `isinstance` on one subject, with adjacent rungs running the same body, or trailing rungs running the else body",
        (),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        groups = _listed(
            f"line {site.lineno} on {', '.join(f'`{name}`' for name in site.detail)}"
            for site in sites
        )
        return f"`{sites[0].symbol}` tests classes whose arms run the same code: {groups}."

    operation_type = MergeTypeTestArmsOperation

    recipe_reason = (
        "Type tests whose arms run the same code become one test; "
        "rungs that run the else body are deleted."
    )


class _FocusedNamedSiteDetectorMixin:
    """Focus whole-repo site scans onto modules mentioning locally declared targets."""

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
        if not watched:
            return {}
        matched = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if mod_name in scope_context.target_module_names
            or any(name in src for name in watched)
        )
        return {site_family: matched}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        site_family = type(self).module_projection_families[0]
        target_modules = [module for module in modules if includes_path(module.path)]
        if not target_modules:
            return []
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(
                target_modules, site_family
            )
            local_items = [
                item
                for module in target_modules
                for item in collect_family_items(module, site_family)
            ]
        watched = frozenset(
            site.group for item in local_items for site in item.sites
        )
        if not watched:
            return []
        target_paths = frozenset(module.file_path for module in target_modules)
        matched_modules = [
            module
            for module in modules
            if module.file_path not in target_paths
            and any(name in module.source for name in watched)
        ]
        all_site_items = list(local_items)
        if matched_modules:
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(
                    matched_modules, site_family
                )
                for module in matched_modules:
                    all_site_items.extend(collect_family_items(module, site_family))
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        projections_by_family: dict[type[CollectedFamily], Sequence[object]] = {
            site_family: tuple(all_site_items),
        }
        builder = type(self).compact_shared_group_context_builder
        context = (
            builder(projections_by_family, class_index=class_index)
            if builder is not None
            else None
        )
        return self._findings_from_compact_projection_groups_context(
            projections_by_family, context, config
        )


class NameOnlySubclassDetector(
    _FocusedNamedSiteDetectorMixin,
    JoinedRestatedFactDetector[EmptySubclassIndex, RestatingSite],
    ClassTargetFindingRecipeSynthesizer,
):
    """An empty subclass that every spelling only constructs or raises."""

    module_projection_families = (
        EmptySubclassSiteFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_class_projection_fact = ModuleClassTypingProjection
    compact_shared_group_context_builder = staticmethod(
        EmptySubclassIndex.from_projection_groups
    )
    restated = RestatedFact(
        fact="The subclass declares nothing and nothing in the scan tells it apart from its base: every spelling of it constructs or raises it, so its name is the only difference.",
        owner="The owner is the base class, which already is everything the subclass is.",
        factoring="Delete the subclass and rewrite every import and reference onto the base; a reference that tests, catches, annotates or spells the subclass is a distinction, so the class stays.",
        operations=(RedirectEmptySubclassOperation,),
    )
    finding_spec = restated.spec(
        PatternId.NAME_ONLY_SUBCLASS,
        "A subclass differs from its base only by name",
        "the subclass deleted and its consumers using the base",
        "a top-level, undecorated, unregistered class with one concrete base and no body, whose name is unique in the scan and every spelling of which constructs or raises it",
        (),
        (ObservationTag.CLASS_FAMILY,),
    )

    def admits(self, sites: Sequence[RestatingSite], context: EmptySubclassIndex) -> bool:
        return sites[0].detail[0] in context.bases_by_symbol

    def describe(self, sites: Sequence[RestatingSite], context: EmptySubclassIndex) -> str:
        symbol, base = sites[0].detail
        siblings = context.siblings(symbol)
        named = ", ".join(f"`{name}`" for name in siblings)
        alongside = {
            0: "",
            1: f"; its sibling {named} differs the same way",
        }.get(len(siblings), f"; its siblings {named} differ the same way")
        return (
            f"`{sites[0].symbol}` differs from its base `{base}` only by name: "
            f"every spelling of it constructs or raises it{alongside}."
        )

    recipe_reason = "The subclass differs from its base only by name; its consumers use the base."

    def operation_for(
        self, target: SourceRewriteTarget, context: CodemodSelectorContext
    ) -> RefactorRecipeOperation:
        del context
        return RedirectEmptySubclassOperation(target=target)


class UndistinguishedEnumMembersDetector(
    _FocusedNamedSiteDetectorMixin,
    JoinedRestatedFactDetector[EnumMemberIndex, RestatingSite],
    ClassTargetFindingRecipeSynthesizer,
):
    """Plain-Enum members that every spelling names together."""

    module_projection_families = (EnumUseSiteFamily, CompactModuleClassProjectionFamily)
    compact_class_projection_fact = ModuleClassTypingProjection
    compact_shared_group_context_builder = staticmethod(
        EnumMemberIndex.from_projection_groups
    )
    restated = RestatedFact(
        fact="Every test that names one of these members names the others with it, so the enum declares a distinction between them that no code makes.",
        owner="The owner is one member: the first of them, which every grouped test already accepts.",
        factoring="Delete the other members and drop their spellings from each grouped test; a member read alone, by value, by name or by iterating the enum is a distinction, so the members stay.",
        operations=(FoldEnumMembersOperation,),
    )
    finding_spec = restated.spec(
        PatternId.UNDISTINGUISHED_ENUM_MEMBERS,
        "Enum members are only ever named together",
        "one member where the code never tells them apart",
        "members of a plain Enum with literal values, unique in the scan and spelled only by member access or as a type, whose every spelling is in `in (...)`, `case A | B` or `is A or is B` with all of them",
        (),
        (ObservationTag.CLOSED_FAMILY_CASES,),
    )

    def admits(self, sites: Sequence[RestatingSite], context: EnumMemberIndex) -> bool:
        return sites[0].detail[0] in context.folds

    def describe(self, sites: Sequence[RestatingSite], context: EnumMemberIndex) -> str:
        folds = "; ".join(
            ", ".join(f"`{sites[0].symbol}.{member}`" for member in members)
            for members in context.folds[sites[0].detail[0]]
        )
        return f"`{sites[0].symbol}` has members that every spelling names together: {folds}."

    recipe_reason = "The members are only ever named together; one member is all the code distinguishes."

    def operation_for(
        self, target: SourceRewriteTarget, context: CodemodSelectorContext
    ) -> RefactorRecipeOperation:
        snapshot = context.execution_snapshot()
        _, digest, node = snapshot.target_node_for_rewrite_target(target)
        folds = EnumFoldProof.of(snapshot, node, digest.file_path).folds()
        if not folds:
            raise ValueError(f"`{digest.qualname}` has no members that are only named together")
        return FoldEnumMembersOperation(target=target, members=folds[0])


__all__ = (
    "IdenticalArmsDetector",
    "UndistinguishedEnumMembersDetector",
    "NameOnlySubclassDetector",
    "UndistinguishedTypeTestDetector",
)
