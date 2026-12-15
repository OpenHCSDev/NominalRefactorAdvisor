"""Standalone finding-recipe synthesizers for dispatch, facades, wrappers, type tests, and registries."""

from __future__ import annotations

import ast
from dataclasses import replace

from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.constant_subtype_answer import (
    ConstantSubtypeAnswerFindingRecipeSynthesizer,
    ConstantSubtypeAnswerMetrics,
)
from nominal_refactor_advisor.refactors.dispatch_polymorphism import (
    LiteralDispatchFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.inheritance_family_recipes import (
    _registered_detectors,
)
from nominal_refactor_advisor.refactors.owned_single_dispatch import (
    OwnedSingleDispatchFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.restated_fact_recipes import (
    ForwarderInlineFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.subclass_lookup_family import (
    SubclassLookupFamilyFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    OwnTypeTestFindingRecipeSynthesizer,
)


class OwnedDispatchStandaloneSynthesizer(OwnedSingleDispatchFindingRecipeSynthesizer):
    """Route concrete-type / closed-axis / trampoline dispatch findings through owned single-dispatch synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "repeated_concrete_type_case_analysis",
            "residual_closed_axis_branching",
            "residual_closed_axis_indirection",
            "church_encoded_dispatch",
            "dispatch_trampoline_method",
            "predicate_selected_concrete_family",
        )


class TypeTestGuardStandaloneSynthesizer(OwnTypeTestFindingRecipeSynthesizer):
    """Route concrete type-guard and union-contract findings through owned type-test dispatch synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "exact_type_guard_inheritance_retreat",
            "concrete_type_union_contract",
            "concrete_config_field_probe",
            "registered_union_surface",
        )


class LiteralAndTableDispatchStandaloneSynthesizer(
    LiteralDispatchFindingRecipeSynthesizer
):
    """Route handler-table, enum-metadata, and parallel keyed-table findings through literal dispatch synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "kind_keyed_handler_table",
            "enum_metadata_table",
            "parallel_keyed_axis_family",
            "parallel_keyed_table_and_family",
            "repeated_keyed_family",
        )


class RegistryAndLookupStandaloneSynthesizer(
    SubclassLookupFamilyFindingRecipeSynthesizer
):
    """Route type-registry and reflective nominal-lookup findings through subclass-lookup synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "injective_type_registry",
            "non_injective_type_registry",
            "formal_boundary_external_string_registry_mirror",
            "registry_projection_policy_authority",
            "registry_projection_surface",
            "string_backed_reflective_nominal_lookup",
        )


class WrapperAndDelegatorInlineStandaloneSynthesizer(
    ForwarderInlineFindingRecipeSynthesizer
):
    """Route delegator, wrapper, bridge, and trampoline findings through forwarder-inline synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "guarded_delegator_spec",
            "derived_wrapper_spec_shadow",
            "scoped_shape_wrapper",
            "runtime_namespace_bridge",
            "iterated_absence_wrapper",
            "optional_field_trampoline",
        )


class ConstantDiscriminantStandaloneSynthesizer(
    ConstantSubtypeAnswerFindingRecipeSynthesizer
):
    """Route fiber-tag, ClassVar discriminant, capability-patch, and reflective-self findings through constant-subtype synthesis."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "manual_fiber_tag",
            "base_classvar_discriminant_or_noop_optout",
            "boolean_capability_patch",
            "reflective_self_attribute_escape",
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        initial = super().evaluate_recipe_for_finding(finding, context)
        if initial.candidate_recipes or context is None:
            return initial
        if not finding.evidence:
            return initial
        if "needs source context and family metrics" not in initial.rejection_reason:
            return initial
        snapshot = context.execution_snapshot()
        adapted = _adapt_constant_discriminant_finding(finding, snapshot)
        if adapted is None:
            return initial
        return super().evaluate_recipe_for_finding(adapted, context)

def _adapt_constant_discriminant_finding(
    finding: RefactorFinding,
    snapshot: CodemodSourceSnapshot,
) -> RefactorFinding | None:
    index = snapshot.overlap_class_index
    family_index = snapshot.required_class_family_index
    declaring_syms: list[str] = []
    member_names: list[str] = []
    consumers: list[SourceLocation] = []
    for loc in finding.evidence:
        if "." in loc.symbol:
            cls_part, member_part = loc.symbol.rsplit(".", 1)
            sym = index.symbol_for(file_path=loc.file_path, qualname=cls_part)
            if sym is not None and sym in family_index.classes_by_symbol:
                if sym not in declaring_syms:
                    declaring_syms.append(sym)
                member_names.append(member_part)
                continue
        enclosing = _enclosing_callable_qualname(snapshot, loc)
        consumers.append(replace(loc, symbol=enclosing) if enclosing is not None else loc)
    if not declaring_syms or not member_names:
        return None
    anc_sets = [
        {
            a
            for a in (set(family_index.ancestor_symbols(s)) | {s})
            if a in family_index.classes_by_symbol
        }
        for s in declaring_syms
    ]
    shared = set.intersection(*anc_sets) if anc_sets else set()
    declaring_family = (
        max(shared, key=lambda a: len(family_index.ancestor_symbols(a)))
        if shared
        else declaring_syms[0]
    )
    adapted_metrics = ConstantSubtypeAnswerMetrics(
        base_pick=None,
        member_name=member_names[0],
        declaring_family=declaring_family,
        consumer_symbol=consumers[0].symbol if consumers else "",
        consumer_locations=tuple(consumers),
    )
    return replace(finding, metrics=adapted_metrics)


class _EnclosingCallableFinder(ast.NodeVisitor):
    """Find the innermost top-level function or method qualname covering a target line."""

    def __init__(self, target_line: int) -> None:
        self._target_line = target_line
        self._prefix: list[str] = []
        self.best: tuple[int, str] | None = None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        end = node.end_lineno
        if end is None or not (node.lineno <= self._target_line <= end):
            return
        self._prefix.append(node.name)
        self.generic_visit(node)
        self._prefix.pop()

    def _visit_callable(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        end = node.end_lineno
        if end is None or not (node.lineno <= self._target_line <= end):
            return
        span = end - node.lineno
        qualname = ".".join((*self._prefix, node.name))
        if self.best is None or span < self.best[0]:
            self.best = (span, qualname)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_callable(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_callable(node)

    def resolved_qualname(self) -> str | None:
        return self.best[1] if self.best is not None else None


def _enclosing_callable_qualname(
    snapshot: CodemodSourceSnapshot, loc: SourceLocation
) -> str | None:
    """Resolve the enclosing top-level function or class method qualname covering `loc.line`."""
    tree = snapshot.module_nodes_by_file_path.get(loc.file_path)
    if tree is None:
        return None
    finder = _EnclosingCallableFinder(loc.line)
    finder.visit(tree)
    return finder.resolved_qualname()
