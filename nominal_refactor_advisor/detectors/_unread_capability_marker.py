"""Detect capability markers nothing asks about (PatternId 96)."""

from __future__ import annotations

from abc import ABC
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import ClassVar, Generic, Protocol

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import CompactModuleClassHeader
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocation_escapes import (
    FileScopedEscapeDetector,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import ScanModule
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.unread_marker_observations import (
    ClassHeader,
    MemberlessClassSiteFamily,
    ModuleNameUses,
    collect_module_class_headers,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.class_base import CollapseIntermediateClassAuthorityOperation
from nominal_refactor_advisor.refactors.class_base import DeleteUnusedBaseOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactor_concepts import UnreadCapabilityMarkerConcept
from nominal_refactor_advisor.refactors.class_base import _INERT_EXTERNAL_BASES

_INDENTED_CLASS_RE = re.compile(r"^[ \t]+class ", re.MULTILINE)


@dataclass(frozen=True)
class ClassNameUses:
    """The scan's class names: how many classes declare each, the bases each is
    written with, how many headers inherit each, and which are read anywhere else."""

    declarations: Counter[str]
    bases_by_class: dict[str, frozenset[str]]
    inheritors: Counter[str]
    read: frozenset[str]
    NEUTRAL_BASES: ClassVar[frozenset[str]] = frozenset(
        {object.__name__, ABC.__name__, Generic.__name__, Protocol.__name__}
    )

    def ancestors(self, name: str) -> frozenset[str]:
        seen: set[str] = set()
        pending = [name]
        while pending:
            for base in self.bases_by_class.get(pending.pop(), frozenset()):
                if base not in seen:
                    seen.add(base)
                    pending.append(base)
        return frozenset(seen)

    def is_unasked(self, name: str) -> bool:
        """Whether the scan declares the class once and reads its name nowhere but
        base lists."""

        return self.declarations[name] == 1 and name not in self.read

    def lineage_is_unasked(self, name: str) -> bool:
        """Whether every ancestor is a neutral base or a scanned class nothing reads.
        A read ancestor can enumerate its subclasses; an unscanned one can register them."""

        return all(
            ancestor in self.NEUTRAL_BASES or self.is_unasked(ancestor)
            for ancestor in self.ancestors(name)
        )


class UnreadCapabilityMarkerDetector(
    FileScopedEscapeDetector[RestatingSite, ModuleNameUses, ClassNameUses],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    UnreadCapabilityMarkerConcept,
):
    """A member-less class that other classes inherit and nothing else names."""

    supports_focused_report_scope = True
    module_projection_family = MemberlessClassSiteFamily

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = [module for module in modules if includes_path(module.path)]
        if not target_modules:
            return []
        target_sites = tuple(
            site
            for module in target_modules
            for site in MemberlessClassSiteFamily.sites(module)
        )
        if not target_sites:
            return []
        # Fast header-only precheck across the repo before any expression walks:
        # reuse cached CompactModuleClassHeader for top-level classes and only
        # wake ASTs on the rare modules containing indented (nested) `class ` defs.
        compact_headers = CompactModuleClassHeader.from_modules(modules.modules)
        headers_list: list[ClassHeader] = []
        for module, compact_header in zip(modules.modules, compact_headers):
            if _INDENTED_CLASS_RE.search(module.source) is not None:
                headers_list.extend(collect_module_class_headers(module))
            else:
                for cls in compact_header.classes:
                    headers_list.append(
                        ClassHeader(
                            cls.simple_name,
                            tuple(
                                base.rsplit(".", 1)[-1]
                                for base in cls.declared_base_names
                            ),
                        )
                    )
        headers = tuple(headers_list)
        declarations = Counter(header.name for header in headers)
        bases_by_class = {header.name: frozenset(header.bases) for header in headers}
        inheritors = Counter(base for header in headers for base in header.bases)
        base_context = ClassNameUses(
            declarations=declarations,
            bases_by_class=bases_by_class,
            inheritors=inheritors,
            read=frozenset(),
        )
        surviving = [
            site
            for site in target_sites
            if inheritors[site.group] > 0
            and declarations[site.group] == 1
            and all(
                ancestor in ClassNameUses.NEUTRAL_BASES or declarations[ancestor] == 1
                for ancestor in base_context.ancestors(site.group)
            )
        ]
        if not surviving:
            return []
        needed_names = frozenset(
            {site.group for site in surviving}
            | {
                ancestor
                for site in surviving
                for ancestor in base_context.ancestors(site.group)
                if ancestor not in ClassNameUses.NEUTRAL_BASES
            }
        )
        name_pattern = re.compile(
            "|".join(re.escape(name) for name in sorted(needed_names))
        )
        candidate_modules = tuple(
            module for module in modules if name_pattern.search(module.source) is not None
        )
        CollectedFamilyCacheContext.preload_family_batches(
            candidate_modules, MemberlessClassSiteFamily
        )
        read_names: set[str] = set()
        for module in candidate_modules:
            for projection in collect_family_items(module, MemberlessClassSiteFamily):
                read_names.update(projection.facts.read)
        context = ClassNameUses(
            declarations=declarations,
            bases_by_class=bases_by_class,
            inheritors=inheritors,
            read=frozenset(read_names),
        )
        findings = self.findings_from_sites(surviving, context)
        return self._normalize_findings(findings, config)

    def joined(self, modules: Sequence[ScanModule[RestatingSite, ModuleNameUses]]) -> ClassNameUses:
        headers = tuple(header for module in modules for header in module.facts.headers)
        return ClassNameUses(
            declarations=Counter(header.name for header in headers),
            bases_by_class={header.name: frozenset(header.bases) for header in headers},
            inheritors=Counter(base for header in headers for base in header.bases),
            read=frozenset(name for module in modules for name in module.facts.read),
        )

    restated = RestatedFact(
        fact="The class has no members, other classes inherit it, and the scan names it nowhere but base lists: no isinstance or issubclass test, no registry query, no annotation. Inheriting it changes no lookup and answers no question, so the capability its name declares is implemented, if at all, by code this class does not own, and a class that lacks that code looks the same as one that has it.",
        owner="The owner of a capability is the class that carries its behaviour. A member-less marker is the owner of one fact, membership, and that fact exists when a consumer asks for it by this name.",
        factoring="Move the behaviour the name promises onto this class so every inheritor gets it and a class without the base visibly lacks it; or have the consumer that depends on the capability ask for it by this class. If neither exists, delete the class and its base-list entries.",
    )
    finding_spec = restated.spec(
        PatternId.UNREAD_CAPABILITY_MARKER,
        "Capability marker nothing asks about",
        "the capability's behaviour on the class that names it, or a consumer that asks for the class by name",
        "a module-level class whose body is at most a docstring, with no decorator, no class keyword and at most one base, declared once in the scan, inherited by at least one class, whose name and whose ancestors' names are read nowhere but base lists, every ancestor being scanned or neutral",
        (
            CapabilityTag.CAPABILITY_MARKER_IDENTITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (ObservationTag.CLASS_FAMILY,),
    )

    def restates(self, site: RestatingSite, context: ClassNameUses) -> bool:
        return (
            context.inheritors[site.group] > 0
            and context.is_unasked(site.group)
            and context.lineage_is_unasked(site.group)
        )

    def describe(self, sites: Sequence[RestatingSite], context: ClassNameUses) -> str:
        named = _listed(
            f"`{site.group}` (inherited by {context.inheritors[site.group]})" for site in sites
        )
        return (
            f"{len(sites)} class(es) with no members are named only in base lists: {named}."
        )

    def compression_certificate(
        self, sites: Sequence[RestatingSite], context: ClassNameUses
    ) -> CompressionCertificate:
        return CompressionCertificate.from_object_family(
            manual_object_count=sum(
                1 + context.inheritors[site.group] for site in sites
            ),
            replacement_shape=ObjectFamilyShape(shared_objects=()),
            semantic_axes=tuple(site.group for site in sites),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "deleting an unread capability marker requires source context and marker evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        family_index = snapshot.required_class_family_index
        index = snapshot.overlap_class_index
        operations: list[RepositorySourceReprovedOperation] = []
        for location in finding.evidence:
            marker_sym = index.symbol_for(
                file_path=location.file_path, qualname=location.symbol
            )
            if marker_sym is None or marker_sym not in family_index.classes_by_symbol:
                return self.rejected_evaluation(
                    f"`{location.symbol}` left the source",
                    (NeededInput.PROOF,),
                )
            marker_cls = family_index.classes_by_symbol[marker_sym]
            non_neutral = tuple(
                base
                for base in marker_cls.resolved_base_symbols
                if base not in _INERT_EXTERNAL_BASES
            )
            target = SourceRewriteTarget(
                file_path=marker_cls.file_path,
                qualname=marker_cls.qualname,
            )
            if not non_neutral:
                operations.append(
                    DeleteUnusedBaseOperation(
                        target=target,
                        rationale=(
                            f"Delete unread capability marker `{marker_cls.qualname}` "
                            "and drop it from subclass base lists."
                        ),
                    )
                )
            elif len(non_neutral) == 1 and non_neutral[0] in family_index.classes_by_symbol:
                parent_cls = family_index.classes_by_symbol[non_neutral[0]]
                operations.append(
                    CollapseIntermediateClassAuthorityOperation(
                        target=target,
                        replacement_base=SourceRewriteTarget(
                            file_path=parent_cls.file_path,
                            qualname=parent_cls.qualname,
                        ),
                        rationale=(
                            f"Collapse unread intermediate marker `{marker_cls.qualname}` "
                            f"into `{parent_cls.qualname}`."
                        ),
                    )
                )
            else:
                return self.rejected_evaluation(
                    f"`{marker_cls.qualname}` inherits non-neutral base(s) {', '.join(non_neutral)}",
                    (NeededInput.SOURCE_CHANGE,),
                )
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-delete-unused-base",
            reason="Delete empty capability marker(s) that nothing queries and drop them from subclass headers.",
        )
        try:
            for operation in operations:
                recipe = recipe.with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = ("UnreadCapabilityMarkerDetector",)
