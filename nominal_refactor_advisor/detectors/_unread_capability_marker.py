"""Detect capability markers nothing asks about (PatternId 96)."""

from __future__ import annotations

import ast
from abc import ABC
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import ClassVar, Generic, Protocol

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import CompactModuleClassHeader
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocation_escapes import (
    ScanJoinedEscapeDetector,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
    base_names,
    statements_after_docstring,
)
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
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
from nominal_refactor_advisor.refactors.class_base import _INERT_EXTERNAL_BASES
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept

@dataclass(frozen=True)
class ClassHeader:
    """One class as its header writes it: its name and the simple names of its bases."""

    name: str
    bases: tuple[str, ...]


@dataclass(frozen=True)
class ModuleNameUses:
    """What one module says about class names: every header it declares, at any
    depth, and every name it reads anywhere but a base list."""

    headers: tuple[ClassHeader, ...]
    read: tuple[str, ...]


class NamesReadOutsideBases(ast.NodeVisitor):
    """Every name a module reads, apart from the bases of its class headers and its
    export list. A string that spells an identifier counts: registries are keyed
    that way."""

    EXPORT_LIST: ClassVar[str] = "__all__"

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for read in (*node.decorator_list, *(keyword.value for keyword in node.keywords), *node.body):
            self.visit(read)

    def visit_Assign(self, node: ast.Assign) -> None:
        match node.targets:
            case [ast.Name(id=self.EXPORT_LIST)]:
                return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.names.add(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        match node.value:
            case str(text) if text.isidentifier():
                self.names.add(text)


@dataclass(frozen=True)
class MarkerNamesModule(ScanModule[RestatingSite, ModuleNameUses]):
    pass


_SKIP_READ_WALK_TYPES: tuple[type[ast.AST], ...] = (
    ast.Load,
    ast.Store,
    ast.Del,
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
    ast.UAdd,
    ast.USub,
    ast.Invert,
)


_STMT_CONTAINER_TYPES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def collect_module_class_headers(parsed_module: ParsedModule) -> tuple[ClassHeader, ...]:
    """Fast statement-only walk collecting every `ClassHeader` in `parsed_module`."""

    if "class " not in parsed_module.source:
        return ()
    headers: list[ClassHeader] = []
    containers = _STMT_CONTAINER_TYPES
    stack: list[ast.AST] = list(parsed_module.module.body)
    while stack:
        node = stack.pop()
        node_type = type(node)
        if node_type is ast.ClassDef:
            assert isinstance(node, ast.ClassDef)
            headers.append(ClassHeader(node.name, base_names(node)))
            stack.extend(node.body)
        elif node_type in containers:
            stack.extend(ast.iter_child_nodes(node))
    return tuple(headers)


def _collect_module_name_uses(module: ast.Module) -> ModuleNameUses:
    """Single-pass iterative collection of all class headers and non-base name reads."""

    headers: list[ClassHeader] = []
    names: set[str] = set()
    export_list = NamesReadOutsideBases.EXPORT_LIST
    iter_children = ast.iter_child_nodes
    skip_types = _SKIP_READ_WALK_TYPES
    stack: list[ast.AST] = list(module.body)
    while stack:
        node = stack.pop()
        node_type = type(node)
        if node_type in skip_types:
            continue
        if node_type is ast.Name:
            assert isinstance(node, ast.Name)
            names.add(node.id)
            continue
        if node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            names.add(node.attr)
            stack.append(node.value)
            continue
        if node_type is ast.Constant:
            assert isinstance(node, ast.Constant)
            value = node.value
            if type(value) is str and value.isidentifier():
                names.add(value)
            continue
        if node_type is ast.ClassDef:
            assert isinstance(node, ast.ClassDef)
            headers.append(ClassHeader(node.name, base_names(node)))
            stack.extend(node.body)
            for keyword in node.keywords:
                stack.append(keyword.value)
            stack.extend(node.decorator_list)
            continue
        if node_type is ast.Assign:
            assert isinstance(node, ast.Assign)
            targets = node.targets
            if len(targets) == 1:
                first_target = targets[0]
                if type(first_target) is ast.Name and first_target.id == export_list:
                    continue
        stack.extend(iter_children(node))
    return ModuleNameUses(
        headers=tuple(headers),
        read=tuple(sorted(names)),
    )


class MemberlessClassSiteFamily(ScanSiteFamily[RestatingSite, ModuleNameUses]):
    """A module-level class whose body is at most a docstring, written with no
    decorator, no class keyword and at most one plainly named base.

    Two or more bases name a combination and a subscripted base binds a type
    argument, each a fact the header itself states; a keyword or a decorator hands
    the class to code that may read it.
    """

    item_type = MarkerNamesModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> ModuleNameUses:
        return _collect_module_name_uses(parsed_module.module)

    @classmethod
    def is_memberless(cls, node: ast.ClassDef) -> bool:
        return all(
            isinstance(statement, ast.Pass) for statement in statements_after_docstring(node.body)
        )

    @classmethod
    def header_states_nothing(cls, node: ast.ClassDef) -> bool:
        """No decorator, no keyword, and at most one base, written as a plain name."""

        return (
            not node.keywords
            and not node.decorator_list
            and len(node.bases) <= 1
            and all(isinstance(base, ast.Name | ast.Attribute) for base in node.bases)
        )

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for node in parsed_module.module.body:
            if (
                isinstance(node, ast.ClassDef)
                and cls.is_memberless(node)
                and cls.header_states_nothing(node)
            ):
                yield cls.site(parsed_module, node, node.name, node.name, base_names(node))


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
    ScanJoinedEscapeDetector[RestatingSite, ModuleNameUses, ClassNameUses],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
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
        indented_candidates: list[tuple[ParsedModule, CompactModuleClassHeader]] = []
        for module, compact_header in zip(modules.modules, compact_headers):
            if _INDENTED_CLASS_RE.search(module.source) is not None:
                indented_candidates.append((module, compact_header))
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
        if indented_candidates:
            # Only wake ASTs on modules with nested `class ` defs when they actually
            # mention a target marker name or one of its declared ancestors.
            top_bases: dict[str, set[str]] = {}
            for header in headers_list:
                top_bases.setdefault(header.name, set()).update(header.bases)
            for _mod, compact_header in indented_candidates:
                for cls in compact_header.classes:
                    top_bases.setdefault(cls.simple_name, set()).update(
                        base.rsplit(".", 1)[-1] for base in cls.declared_base_names
                    )
            interesting: set[str] = {site.group for site in target_sites}
            frontier = list(interesting)
            while frontier:
                cur = frontier.pop()
                for base_name in top_bases.get(cur, ()):
                    if (
                        base_name not in ClassNameUses.NEUTRAL_BASES
                        and base_name not in interesting
                    ):
                        interesting.add(base_name)
                        frontier.append(base_name)
            interesting_re = re.compile(
                "|".join(re.escape(name) for name in sorted(interesting))
            )
            for module, compact_header in indented_candidates:
                if interesting_re.search(module.source) is not None:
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
