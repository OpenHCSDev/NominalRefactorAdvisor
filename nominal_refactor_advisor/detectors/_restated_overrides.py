"""A member its class declares exactly as the class it would inherit it from."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryContext,
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._restated_bases import (
    ClassRestatementDetector,
    RestatedBaseCandidate,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.restated_overrides import (
    inherited_restatements,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.restated_overrides import DeleteRestatedOverridesOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactor_concepts import RestatedOverrideConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target


@ScanCache.cached
def _base_restated_override_slot() -> list[
    tuple[
        tuple[CompactModuleClassProjection, ...],
        CompactClassFamilyIndex,
        dict[str, RestatedOverrideCandidate],
    ]
    | None
]:
    return [None]


@dataclass(frozen=True)
class RestatedOverrideCandidate(RestatedBaseCandidate):
    """One class and the members it restates, each with the class it would inherit it from."""


@dataclass(frozen=True)
class OwnDictKeyReadSite(RestatingSite):
    """One constant attribute key read directly from a class/object own `__dict__` or `vars(...)`."""


@dataclass(frozen=True)
class OwnDictKeyReadModule(RestatingSiteModule):
    """All own-`__dict__` constant key reads collected from one module."""

    sites: tuple[OwnDictKeyReadSite, ...]


def _constant_string_key(expr: ast.expr) -> str:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str) and expr.value.isidentifier():
        return expr.value
    return ""


def _is_own_namespace_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Attribute):
        return expr.attr == "__dict__"
    if isinstance(expr, ast.Call):
        return isinstance(expr.func, ast.Name) and expr.func.id == "vars"
    return False


class _OwnDictKeyReadCollector(ast.NodeVisitor):
    """Collect constant string keys read directly from `.__dict__` or `vars(...)`."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self.keys: dict[str, int] = {}

    def _record_key_expr(self, expr: ast.expr, lineno: int) -> None:
        key = _constant_string_key(expr)
        if key and key not in self.keys:
            self.keys[key] = lineno

    def visit_Call(self, node: ast.Call) -> None:
        if (
            node.args
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "pop"}
            and _is_own_namespace_expr(node.func.value)
        ):
            self._record_key_expr(node.args[0], node.lineno)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _is_own_namespace_expr(node.value):
            self._record_key_expr(node.slice, node.lineno)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if (
            len(node.ops) == 1
            and len(node.comparators) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and _is_own_namespace_expr(node.comparators[0])
        ):
            self._record_key_expr(node.left, node.lineno)
        self.generic_visit(node)


class OwnDictKeyReadProjectionFamily(RestatingSiteFamily[OwnDictKeyReadModule]):
    """Per-module compact projection of constant keys probed directly on `.__dict__` / `vars(...)`."""

    item_type = OwnDictKeyReadModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OwnDictKeyReadSite]:
        if "__dict__" not in parsed_module.source and "vars(" not in parsed_module.source:
            return
        collector = _OwnDictKeyReadCollector(parsed_module)
        collector.visit(parsed_module.module)
        for key_name, lineno in sorted(collector.keys.items()):
            yield OwnDictKeyReadSite(
                file_path=parsed_module.file_path,
                lineno=lineno,
                symbol=parsed_module.module_name,
                group=key_name,
                detail=(key_name,),
            )


class RestatedOverrideDetector(
    ClassRestatementDetector[object, RestatedOverrideCandidate],
    CompactMultiProjectionCandidateDetector[RestatedOverrideCandidate],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    RestatedOverrideConcept,
):
    """A class restating a member it would inherit unchanged."""

    module_projection_families = (
        CompactModuleClassProjectionFamily,
        OwnDictKeyReadProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(
        CompactClassRepositoryContext.from_projection_groups
    )

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_classes = tuple(
            indexed
            for proj in scope_context.target_items_by_family.get(
                CompactModuleClassProjectionFamily, ()
            )
            for indexed in proj.classes  # type: ignore[attr-defined]
            if indexed.base_references
        )
        if not target_classes:
            return {}
        own_dict_mods = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if "__dict__" in src or "vars(" in src
        )
        return {OwnDictKeyReadProjectionFamily: own_dict_mods}

    finding_spec = finding_spec_template(
        PatternId.RESTATED_OVERRIDE,
        "A class restates a member it would inherit",
        "The class declares a member exactly as the next class in its order that declares it: the same declaration, bound to the same names, reading nothing of the class it sits in. Without the copy every lookup reaches the inherited one, so the copy is a second statement of one answer that has to be kept in step with it.",
        "the class without the restated member",
        "a member whose class-body normal form equals the next declaring class's, with neither reading its class",
        (CapabilityTag.MRO_ORDERING,),
        (ObservationTag.CLASS_FAMILY,),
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
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(
                target_modules, CompactModuleClassProjectionFamily
            )
            target_projs = tuple(
                item
                for m in target_modules
                for item in collect_family_items(m, CompactModuleClassProjectionFamily)
            )
            target_classes = tuple(
                indexed
                for proj in target_projs
                for indexed in proj.classes
                if indexed.base_references
            )
            if not target_classes:
                return []
            class_index = CompactClassFamilyIndex.from_modules(modules.modules)
            needed_paths = {indexed.file_path for indexed in target_classes}
            for indexed in target_classes:
                for anc in class_index.ancestor_symbols(indexed.symbol):
                    anc_cls = class_index.classes_by_symbol.get(anc)
                    if anc_cls is not None:
                        needed_paths.add(anc_cls.file_path)
            relevant_modules = tuple(
                m for m in modules.modules if m.file_path in needed_paths
            )
            CollectedFamilyCacheContext.preload_family_batches(
                relevant_modules, CompactModuleClassProjectionFamily
            )
            relevant_projs = tuple(
                item
                for m in relevant_modules
                for item in collect_family_items(m, CompactModuleClassProjectionFamily)
            )
            verdicts = ClassOverlapVerdicts(relevant_projs, class_index)
            candidates = tuple(
                candidate
                for indexed in target_classes
                if (candidate := self._candidate_for_class(verdicts, indexed))
                is not None
            )
            if not candidates:
                return []
            own_dict_modules = tuple(
                m
                for m in modules.modules
                if "__dict__" in m.source or "vars(" in m.source
            )
            if own_dict_modules:
                CollectedFamilyCacheContext.preload_family_batches(
                    own_dict_modules, OwnDictKeyReadProjectionFamily
                )
            own_dict_items = tuple(
                item
                for m in own_dict_modules
                for item in collect_family_items(m, OwnDictKeyReadProjectionFamily)
            )
        filtered = self._filter_candidates(
            {OwnDictKeyReadProjectionFamily: own_dict_items},
            candidates,
        )
        return self._normalize_findings(
            self._findings_for_candidates(filtered, config),
            config,
        )

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> tuple[RestatedOverrideCandidate, ...]:
        repo_context = CompactClassRepositoryContext.require(context)
        return self._filter_candidates(
            projections_by_family,
            self._candidates_from_compact_context(repo_context, config),
        )

    def _filter_candidates(
        self,
        projections_by_family: CompactProjectionGroups,
        candidates: tuple[RestatedOverrideCandidate, ...],
    ) -> tuple[RestatedOverrideCandidate, ...]:
        own_dict_modules = OwnDictKeyReadProjectionFamily.modules_in(
            projections_by_family
        )
        own_dict_keys = frozenset(
            site.group for mod in own_dict_modules for site in mod.sites
        )
        if not own_dict_keys:
            return candidates
        filtered: list[RestatedOverrideCandidate] = []
        for candidate in candidates:
            kept = tuple(
                (name, inherited)
                for name, inherited in candidate.restated
                if name not in own_dict_keys
            )
            if kept:
                filtered.append(replace(candidate, restated=kept))
        return tuple(filtered)

    def _candidate_for_class(
        self, verdicts: ClassOverlapVerdicts, indexed: CompactIndexedClass
    ) -> RestatedOverrideCandidate | None:
        restated = inherited_restatements(verdicts, indexed.symbol)
        return RestatedOverrideCandidate(indexed, restated) if restated else None

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[RestatedOverrideCandidate, ...]:
        del config
        verdicts = self._verdicts(context)
        if ScanCache.active() is not None:
            slot = _base_restated_override_slot()
            base_entry = slot[0]
            if base_entry is not None:
                base_projs, base_index, base_by_symbol = base_entry
                base_by_path = {p.file_path: p for p in base_projs}
                cur_projs = tuple(context.projections)
                cur_by_path = {p.file_path: p for p in cur_projs}
                changed = tuple(
                    p for p in cur_projs if base_by_path.get(p.file_path) is not p
                )
                removed = tuple(
                    p for path, p in base_by_path.items() if path not in cur_by_path
                )
                if len(changed) + len(removed) <= 64:
                    old_by_sym = {
                        c.symbol: c
                        for p in (
                            *(
                                base_by_path[p.file_path]
                                for p in changed
                                if p.file_path in base_by_path
                            ),
                            *removed,
                        )
                        for c in p.classes
                    }
                    new_by_sym = {c.symbol: c for p in changed for c in p.classes}

                    def _ro_sig(c: CompactIndexedClass) -> tuple[object, ...]:
                        return (
                            c.base_references,
                            c.base_references_are_complete,
                            c.resolved_base_symbols,
                            c.declared_base_names,
                            c.mro_bases_are_static,
                            c.star_resolution,
                            c.abstract_method_names,
                            tuple(
                                (
                                    d.kind,
                                    d.name,
                                    d.digest,
                                    d.bindings,
                                    d.deferred,
                                    d.unbound,
                                    d.field_declaration,
                                    d.reads_its_class,
                                )
                                for d in c.body_declarations
                            ),
                        )

                    semantically_changed: set[str] = set()
                    line_shifted: dict[str, CompactIndexedClass] = {}
                    for sym in old_by_sym.keys() | new_by_sym.keys():
                        old_c = old_by_sym.get(sym)
                        new_c = new_by_sym.get(sym)
                        if old_c is None or new_c is None or _ro_sig(old_c) != _ro_sig(new_c):
                            semantically_changed.add(sym)
                        elif old_c.line != new_c.line:
                            line_shifted[sym] = new_c
                    affected: set[str] = set(semantically_changed)
                    for sym in semantically_changed:
                        affected.update(base_index.descendant_symbols(sym))
                        affected.update(context.class_index.descendant_symbols(sym))
                    classes = context.class_index.classes_by_symbol
                    by_symbol = {
                        sym: (
                            replace(cand, indexed=line_shifted[sym])
                            if sym in line_shifted
                            else cand
                        )
                        for sym, cand in base_by_symbol.items()
                        if sym in classes and sym not in affected
                    }
                    for sym in affected:
                        indexed = classes.get(sym)
                        if indexed is None:
                            continue
                        if candidate := self._candidate_for_class(verdicts, indexed):
                            by_symbol[sym] = candidate
                    return tuple(
                        sorted(
                            by_symbol.values(),
                            key=lambda candidate: (
                                candidate.indexed.file_path,
                                candidate.indexed.line,
                            ),
                        )
                    )

        by_symbol_full = {
            indexed.symbol: candidate
            for indexed in context.class_index.classes_by_symbol.values()
            if (candidate := self._candidate_for_class(verdicts, indexed)) is not None
        }
        if ScanCache.active() is not None:
            slot = _base_restated_override_slot()
            if slot[0] is None:
                slot[0] = (
                    tuple(context.projections),
                    context.class_index,
                    by_symbol_full,
                )
        return tuple(
            sorted(
                by_symbol_full.values(),
                key=lambda candidate: (candidate.indexed.file_path, candidate.indexed.line),
            )
        )

    def _finding_for_candidate(self, candidate: RestatedOverrideCandidate) -> RefactorFinding:
        return self.build_finding(
            f"`{candidate.indexed.qualname}` declares "
            + ", ".join(
                f"`{name}` exactly as `{inherited.rpartition('.')[2]}` does"
                for name, inherited in candidate.restated
            )
            + ": lookup reaches the same declaration without it.",
            candidate.evidence,
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "deleting a restated member needs source context and its class",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        symbol = index.symbol_for(file_path=evidence.file_path, qualname=evidence.symbol)
        indexed = None if symbol is None else index.classes_by_symbol.get(symbol)
        if indexed is None:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        operation = DeleteRestatedOverridesOperation(target=source_rewrite_target(indexed))
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason="The class inherits the same declaration: every lookup reaches an identical copy.",
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "OwnDictKeyReadModule",
    "OwnDictKeyReadProjectionFamily",
    "OwnDictKeyReadSite",
    "RestatedOverrideCandidate",
    "RestatedOverrideDetector",
)
