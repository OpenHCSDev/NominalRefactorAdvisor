"""Detect unreferenced private top-level functions (P99) and private methods (P173).

An undecorated module-level `def _*` / `async def _*` (not a `__dunder__` hook
and not exported in `__all__`) or an undecorated/`@staticmethod`/`@classmethod`
non-dunder private method (`def _*`) on a non-Protocol class whose name is never
loaded, read as an attribute, imported, or named in a string literal anywhere in
the scanned repository is dead code carried across refactors (TIME-6).
"""

from __future__ import annotations

import ast
from typing import cast
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import singledispatch
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import (
    SelectionCountExpectation,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_target_selectors import (
    SourceIndexTargetSelector,
    TargetSetExpressionSelector,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.detectors._relocation_escapes import (
    ScanJoinedEscapeDetector,
    is_test_module_path,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.foreign_family import (
    AttributeAccess,
    ClassDefinition,
    FunctionDefinition,
    NameExpression,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind
from nominal_refactor_advisor.refactor_concepts import RefactorConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.target_deletion import (
    DeleteSelectedTargetsOperation,
    _PrivateHelperReferenceProbe,
)
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag





_TRIVIAL_BASE_NAMES: frozenset[str] = frozenset(
    {
        "object",
        "ABC",
        "Generic",
        "NamedTuple",
        "TypedDict",
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "Exception",
        "BaseException",
    }
)


@singledispatch
def _base_class_simple_name(expr: ast.AST) -> str:
    return ""


@_base_class_simple_name.register
def _(expr: ast.Name) -> str:
    return expr.id


@_base_class_simple_name.register
def _(expr: ast.Attribute) -> str:
    return expr.attr


@_base_class_simple_name.register
def _(expr: ast.Subscript) -> str:
    return _base_class_simple_name(expr.value)


def _non_trivial_base_names(bases: Sequence[ast.expr]) -> tuple[str, ...]:
    names = {
        simple
        for base in bases
        if (simple := _base_class_simple_name(base))
        and simple not in _TRIVIAL_BASE_NAMES
    }
    return tuple(sorted(names))


@dataclass(frozen=True)
class PrivateNameReads:
    """Private identifier reads (`_*`) and class inheritance headers collected from one scanned module."""

    names: frozenset[str]
    defined_classes: frozenset[str] = frozenset()
    class_bases: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class _PrivateMethodScanContext:
    """Joined private-name reads and scanned class inheritance closure for `DeadPrivateMethodDetector`."""

    referenced_names: frozenset[str]
    defined_classes: frozenset[str]
    classes_with_external_base: frozenset[str]


class _PrivateNameReferenceProbe(ast.NodeVisitor):
    """Collect every `_*` name referenced as a Load, Attribute, ImportFrom, or str literal."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.defined_classes: set[str] = set()
        self.class_bases: list[tuple[str, tuple[str, ...]]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.defined_classes.add(node.name)
        bases = _non_trivial_base_names(node.bases)
        if bases:
            self.class_bases.append((node.name, bases))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            match node.ctx:
                case ast.Load():
                    self.names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.names.add(node.attr)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name.startswith("_"):
                self.names.add(alias.name)

    def visit_Constant(self, node: ast.Constant) -> None:
        match node.value:
            case str() as text if text.startswith("_"):
                self.names.add(text)


def _has_only_safe_method_decorators(decorators: Sequence[ast.expr]) -> bool:
    allowed = frozenset(
        sub.decorator_name
        for sub in MethodBindingKind.__subclasses__()
        if sub.decorator_name
    )
    for dec in decorators:
        names = tuple(NameExpression.within((dec,)))
        if len(names) != 1 or names[0].id not in allowed:
            return False
    return True


def _is_protocol_class_def(node: ClassDefinition) -> bool:
    for base in node.bases:
        for sub in ast.walk(base):
            for name_node in NameExpression.within((sub,)):
                if name_node.id == "Protocol":
                    return True
            for attr_node in AttributeAccess.within((sub,)):
                if attr_node.attr == "Protocol":
                    return True
    return False


def _is_private_method_candidate(fn: FunctionDefinition) -> bool:
    name = fn.name
    if not name.startswith("_") or name.startswith("__"):
        return False
    return _has_only_safe_method_decorators(fn.decorator_list)


def _collect_private_methods(
    body: Sequence[ast.stmt], prefix: str = ""
) -> list[tuple[str, FunctionDefinition, tuple[str, ...]]]:
    """Collect direct private method declarations on non-Protocol classes with non-trivial direct bases."""
    found: list[tuple[str, FunctionDefinition, tuple[str, ...]]] = []
    for cls_node in ClassDefinition.within(body):
        if _is_protocol_class_def(cls_node):
            continue
        qualname = f"{prefix}.{cls_node.name}" if prefix else cls_node.name
        direct_bases = _non_trivial_base_names(cls_node.bases)
        for fn in FunctionDefinition.within(cls_node.body):
            if _is_private_method_candidate(fn):
                found.append((qualname, fn, direct_bases))
        found.extend(_collect_private_methods(cls_node.body, qualname))
    return found


class DeadPrivateFunctionSiteFamily(ScanSiteFamily[RestatingSite, PrivateNameReads]):
    """Collect undecorated top-level `def _*` declarations and all `_*` reads."""

    item_type = ScanModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> PrivateNameReads:
        probe = _PrivateNameReferenceProbe()
        probe.visit(parsed_module.module)
        return PrivateNameReads(
            frozenset(probe.names),
            frozenset(probe.defined_classes),
            tuple(probe.class_bases),
        )

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        for node in FunctionDefinition.within(parsed_module.module.body):
            name = node.name
            if (
                not name.startswith("_")
                or (name.startswith("__") and name.endswith("__"))
                or node.decorator_list
            ):
                continue
            yield cls.site(parsed_module, node, name, name, (name,))


class DeadPrivateMethodSiteFamily(ScanSiteFamily[RestatingSite, PrivateNameReads]):
    """Collect non-dunder private method declarations on non-Protocol classes and all `_*` reads."""

    item_type = DeadPrivateFunctionSiteFamily.item_type

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> PrivateNameReads:
        return DeadPrivateFunctionSiteFamily.facts(parsed_module)

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        for class_qualname, fn_node, direct_bases in _collect_private_methods(
            parsed_module.module.body
        ):
            name = fn_node.name
            yield cls.site(
                parsed_module,
                cast(ast.stmt, fn_node),
                f"{class_qualname}.{name}",
                name,
                (class_qualname, name, *direct_bases),
            )


class DeadPrivateFunctionDetector(
    ScanJoinedEscapeDetector[RestatingSite, PrivateNameReads, frozenset[str]],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RefactorConcept,
):
    """Undecorated top-level private function with zero references across the scan."""

    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        family = cls.module_projection_family
        target_items = tuple(
            item
            for item in scope_context.target_items_by_family.get(family, ())
            if isinstance(item, ScanModule)
        )
        target_reads: set[str] = set()
        declared: set[str] = set()
        for item in target_items:
            for site in item.sites:
                declared.add(site.group)
            if isinstance(item.facts, PrivateNameReads):
                target_reads.update(item.facts.names)
        remaining = declared - target_reads
        if not remaining:
            return {}
        search = re.compile(
            "|".join((*sorted(map(re.escape, remaining)), r"\\x", r"\\u", r"\\N\{"))
        ).search
        matching = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if search(src) is not None
        )
        return {family: matching}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        family = self.module_projection_family
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        target_sites = [
            site
            for module in target_modules
            for site in family.sites(module)
        ]
        if not target_sites:
            return []
        remaining = {site.group for site in target_sites}
        referenced: set[str] = set()
        target_paths = frozenset(module.path for module in target_modules)
        ordered_modules = (
            *target_modules,
            *(module for module in modules if module.path not in target_paths),
        )
        for module in ordered_modules:
            source = module.source
            if (
                not any(name in source for name in remaining)
                and "\\x" not in source
                and "\\u" not in source
                and "\\N{" not in source
            ):
                continue
            batch = module.in_memory_family_batch(family)
            if batch is not None and batch.items:
                names = batch.items[0].facts.names
            else:
                names = family.facts(module).names
            hit = remaining & names
            if hit:
                referenced.update(hit)
                remaining.difference_update(hit)
                if not remaining:
                    return []
        return self.findings_from_sites(target_sites, frozenset(referenced))

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, PrivateNameReads]]
    ) -> frozenset[str]:
        referenced: set[str] = set()
        for module in modules:
            referenced.update(module.facts.names)
        return frozenset(referenced)

    def restates(self, site: RestatingSite, context: frozenset[str]) -> bool:
        return site.group not in context


    module_projection_family = DeadPrivateFunctionSiteFamily

    restated = RestatedFact(
        fact="The undecorated top-level private function has zero references (name loads, attribute reads, imports, or string literals) anywhere in the scanned repository: dead code left behind after refactoring.",
        owner="Live helper logic is owned by its callers or by a class in the domain family; unreferenced private helpers belong in git history, not in the module.",
        factoring="Delete the unreferenced private function (and any imports that become unused once it is removed).",
    )
    finding_spec = restated.spec(
        PatternId.DEAD_PRIVATE_FUNCTION,
        "Unreferenced private top-level function",
        "live callers or deletion of dead private helpers",
        "an undecorated non-dunder top-level `def _*` / `async def _*` in a non-test module whose name is never loaded, imported, accessed as an attribute, or named in a string literal anywhere in the scanned modules",
        (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self, sites: Sequence[RestatingSite], context: frozenset[str]
    ) -> str:
        del context
        listed = _listed(f"`{site.group}`" for site in sites)
        return (
            f"{len(sites)} undecorated top-level private function(s) have zero "
            f"references across the scan: {listed}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "deleting unreferenced private helpers requires full source context",
                (NeededInput.PROOF,),
            )
        if not finding.evidence:
            return self.rejected_evaluation(
                "dead private function finding carries no target evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        candidates: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for evidence in finding.evidence:
            name = evidence.symbol
            if not name.startswith("_") or (
                name.startswith("__") and name.endswith("__")
            ):
                return self.rejected_evaluation(
                    f"target `{name}` is not a private top-level helper",
                    (NeededInput.PROOF,),
                )
            key = (evidence.file_path, name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            candidates.append((evidence.file_path, name))

        candidate_names = frozenset(name for _, name in candidates)
        probe = _PrivateHelperReferenceProbe(candidate_names)
        for module in snapshot.module_nodes_by_file_path.values():
            probe.visit(module)
        if probe.referenced:
            live = ", ".join(sorted(probe.referenced))
            return self.rejected_evaluation(
                f"private helper(s) still referenced across full snapshot context: {live}",
                (NeededInput.PROOF,),
            )

        names_by_file: dict[str, list[str]] = {}
        for file_path, name in candidates:
            names_by_file.setdefault(file_path, []).append(name)
        selector = TargetSetExpressionSelector(
            include=tuple(
                SourceIndexTargetSelector(
                    node_kinds=(AstTargetNodeKind.FUNCTION,),
                    file_paths=(file_path,),
                    qualnames=tuple(names),
                )
                for file_path, names in names_by_file.items()
            )
        )
        selected = selector.target_ids(context)
        if len(selected) != len(candidates) or any(
            snapshot.source_index.target_by_id[target_id].decorators
            for target_id in selected
        ):
            return self.rejected_evaluation(
                "every target must be one undecorated top-level function: "
                + ", ".join(f"`{name}`" for _, name in candidates),
                (NeededInput.PROOF,),
            )
        recipe = RefactorRecipe(
            recipe_id=f"delete-dead-private-function-{finding.stable_id}",
            reason=f"Delete unreferenced private helper(s) in {finding.evidence[0].file_path}",
            operations=(
                DeleteSelectedTargetsOperation(
                    selector=selector,
                    selection_count=SelectionCountExpectation(exact=len(candidates)),
                    rationale="Delete unreferenced private helper(s): "
                    + ", ".join(f"`{name}`" for _, name in candidates)
                    + ".",
                ),
            ),
        )
        return self.executable_evaluation(recipe)


class DeadPrivateMethodDetector(
    ScanJoinedEscapeDetector[RestatingSite, PrivateNameReads, _PrivateMethodScanContext],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RefactorConcept,
):
    """Unreferenced non-dunder private method (`def _*`) with zero references across the scan."""

    module_projection_family = DeadPrivateMethodSiteFamily

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, PrivateNameReads]]
    ) -> _PrivateMethodScanContext:
        referenced: set[str] = set()
        defined: set[str] = set()
        bases_by_class: dict[str, set[str]] = {}
        for module in modules:
            referenced.update(module.facts.names)
            defined.update(module.facts.defined_classes)
            for cls_name, bases in module.facts.class_bases:
                bases_by_class.setdefault(cls_name, set()).update(bases)
        external: set[str] = {
            cls_name
            for cls_name, base_set in bases_by_class.items()
            if any(base not in defined for base in base_set)
        }
        changed = True
        while changed:
            changed = False
            for cls_name, base_set in bases_by_class.items():
                if cls_name not in external and any(base in external for base in base_set):
                    external.add(cls_name)
                    changed = True
        return _PrivateMethodScanContext(
            referenced_names=frozenset(referenced),
            defined_classes=frozenset(defined),
            classes_with_external_base=frozenset(external),
        )

    def restates(self, site: RestatingSite, context: _PrivateMethodScanContext) -> bool:
        if site.group in context.referenced_names:
            return False
        for base_name in site.detail[2:]:
            if base_name not in context.defined_classes or base_name in context.classes_with_external_base:
                return False
        return True

    restated = RestatedFact(
        fact="The private method has zero references (attribute reads, name loads, imports, or string literals) anywhere in the scanned repository: dead code left behind after refactoring.",
        owner="Live helper behavior is owned by its callers or by a class in the domain family; unreferenced private methods belong in git history, not in the class body.",
        factoring="Delete the unreferenced private method via `DeleteClassMemberOperation` (`nra codemod delete-member`).",
        operations=(DeleteClassMemberOperation,),
    )
    finding_spec = restated.spec(
        PatternId.DEAD_PRIVATE_METHOD,
        "Unreferenced private method",
        "live callers or deletion of dead private methods (`nra codemod delete-member`)",
        "an undecorated or `@staticmethod`/`@classmethod` non-dunder private method (`def _*`) on a non-Protocol class in a non-test module whose name is never loaded, imported, accessed as an attribute, or named in a string literal anywhere in the scanned modules",
        (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self, sites: Sequence[RestatingSite], context: _PrivateMethodScanContext
    ) -> str:
        del context
        listed = _listed(f"`{site.symbol}`" for site in sites)
        return (
            f"{len(sites)} private method(s) have zero references across the scan: "
            f"{listed}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "deleting unreferenced private methods requires full source context",
                (NeededInput.PROOF,),
            )
        if not finding.evidence:
            return self.rejected_evaluation(
                "dead private method finding carries no target evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        candidates: list[tuple[str, str, str]] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for evidence in finding.evidence:
            if "." not in evidence.symbol:
                return self.rejected_evaluation(
                    f"target `{evidence.symbol}` is not a qualified class method",
                    (NeededInput.PROOF,),
                )
            class_qualname, method_name = evidence.symbol.rsplit(".", 1)
            if not method_name.startswith("_") or method_name.startswith("__"):
                return self.rejected_evaluation(
                    f"target `{evidence.symbol}` is not a non-dunder private method",
                    (NeededInput.PROOF,),
                )
            key = (evidence.file_path, class_qualname, method_name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            candidates.append(key)

        candidate_names = frozenset(method_name for _, _, method_name in candidates)
        probe = _PrivateHelperReferenceProbe(candidate_names)
        for module in snapshot.module_nodes_by_file_path.values():
            probe.visit(module)
        if probe.referenced:
            live = ", ".join(sorted(probe.referenced))
            return self.rejected_evaluation(
                f"private method(s) still referenced across full snapshot context: {live}",
                (NeededInput.PROOF,),
            )

        recipe = RefactorRecipe(
            recipe_id=f"delete-dead-private-method-{finding.stable_id}",
            reason=f"Delete unreferenced private method(s) in {finding.evidence[0].file_path}",
        )
        for file_path, class_qualname, method_name in candidates:
            target_ids = SourceIndexTargetSelector(
                node_kinds=(AstTargetNodeKind.CLASS,),
                file_paths=(file_path,),
                qualnames=(class_qualname,),
            ).target_ids(context)
            if len(target_ids) != 1:
                return self.rejected_evaluation(
                    f"`{class_qualname}` is not one class in {file_path}",
                    (NeededInput.PROOF,),
                )
            operation = DeleteClassMemberOperation(
                target=SourceRewriteTarget(
                    target_id=target_ids[0],
                    file_path=file_path,
                    qualname=class_qualname,
                ),
                member_name=method_name,
                rationale=f"Delete unreferenced private method `{class_qualname}.{method_name}`.",
            )
            try:
                recipe = recipe.with_proved_operation(operation, context)
            except ValueError as error:
                return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DeadPrivateFunctionDetector",
    "DeadPrivateFunctionSiteFamily",
    "DeadPrivateMethodDetector",
    "DeadPrivateMethodSiteFamily",
    "PrivateNameReads",
)
