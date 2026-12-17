"""Detect standalone single-field methodless `*Mixin` bags (PatternId 95).

A zero-base, zero-method `*Mixin` class declaring only a single instance field
(e.g., `QuestionFieldMixin`, `AnswerFieldMixin`, `ModeMixin`) shreds cohesive
record schemas into one-field micro-mixins instead of sharing a domain record
base or declaring the field directly on its owner (Paper 1 Theorem 4.6; IMPL-12).
Genuine zero-field capability marker mixins (`class MutatesSession: pass`),
descriptor-binding mixins (`AliasProperty`), and behavior-bearing mixins
(`>= 1` method) are unaffected.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    base_names,
    qualified,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_NEUTRAL_BASES = frozenset({"object", "ABC", "Generic", "Protocol"})


class _MixinBodySummaryProbe(ast.NodeVisitor):
    """Collect annotated instance fields and whether any descriptor/value assignment exists."""

    def __init__(self) -> None:
        self.instance_fields: list[str] = []
        self.has_assign = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        del node
        self.has_assign = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if not name:
            return
        ann_head = ast.unparse(node.annotation).split("[", 1)[0].rsplit(".", 1)[-1]
        if ann_head != "ClassVar":
            self.instance_fields.append(name)


class SingleFieldMarkerMixinSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Per-module collector for zero-base, zero-method, single-field `*Mixin` classes."""

    item_type = RestatingSiteModule
    focused_report_local_only = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        index = parsed_module.syntax_index
        for cls_index, node in index.indexed_nodes_of_type(ast.ClassDef):
            if not node.name.endswith("Mixin"):
                continue
            if node.keywords:
                continue
            non_neutral_bases = [
                base for base in base_names(node) if base not in _NEUTRAL_BASES
            ]
            if non_neutral_bases:
                continue
            if any(FunctionDefinition.within(node.body)):
                continue
            body_probe = _MixinBodySummaryProbe()
            for stmt in node.body:
                body_probe.visit(stmt)
            if body_probe.has_assign or len(body_probe.instance_fields) != 1:
                continue
            cls_symbol = qualified(index.lexical_symbol(cls_index), node.name)
            yield cls.site(
                parsed_module,
                node,
                cls_symbol,
                cls_symbol,
                (body_probe.instance_fields[0],),
            )


class SingleFieldMarkerMixinDetector(
    SingleFamilyRestatedFactDetector,
    ClassTargetFindingRecipeSynthesizer,
):
    """A zero-base, zero-method `*Mixin` declaring only a single instance field."""

    module_projection_family = SingleFieldMarkerMixinSiteFamily
    recipe_reason = "Fold single-field marker mixin into its sole concrete owner."
    restated = RestatedFact(
        fact="The `*Mixin` carries zero behavior and only a single field, shredding a cohesive record schema into one-field micro-mixins that add base-list noise without factoring shared behavior or cohesive field groups.",
        owner="The owner is either a cohesive domain base record grouping fields that evolve together (or carrying shared behavior over those fields), or the concrete record class declaring the field directly.",
        factoring="Fold single-field `*Mixin` bags into the cohesive domain record base (or attach the shared behavior operating on that field to the mixin) and delete empty one-field field-shredding mixins.",
        operations=(CollapseSingleConsumerMixinOperation,),
    )

    collapse_operation_type = CollapseSingleConsumerMixinOperation
    finding_spec = restated.spec(
        PatternId.SINGLE_FIELD_MARKER_MIXIN,
        "Zero-method `*Mixin` declares only a single field",
        "cohesive domain record base or behavior-bearing mixin instead of one-field `*Mixin` bags",
        "a class whose name ends with `Mixin` with zero non-neutral bases, zero class keywords, zero methods, zero descriptor bindings, and exactly one annotated instance field",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        (field_name,) = site.detail
        return (
            f"`{site.symbol}` is a zero-method, zero-base `*Mixin` declaring only "
            f"a single field `{field_name}`."
        )


__all__ = (
    "SingleFieldMarkerMixinDetector",
    "SingleFieldMarkerMixinSiteFamily",
)
