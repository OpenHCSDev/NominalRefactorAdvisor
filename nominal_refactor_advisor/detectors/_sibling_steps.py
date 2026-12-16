"""Classes that override one inherited method differently and take the same step in it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._class_overlap import (
    _focused_header_overlap_state,
)
from nominal_refactor_advisor.models import RefactorFinding, SiblingOverrideStepMetrics
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_override_steps import OmittedStep, SiblingOverrideStepCandidate, focused_sibling_override_step_candidates, sibling_override_step_candidates
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.sibling_override_steps import HoistSiblingOverrideStepOperation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactors.sibling_override_steps import _snapshot_sibling_override_step_by_evidence
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept


class SiblingOverrideStepDetector(
    CompactClassRepositoryCandidateDetector[SiblingOverrideStepCandidate],
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Two or more classes overriding one inherited method differently, with a step in common.

    `SiblingOverrideDetector` finds overrides that are one declaration. Most overrides of a
    hook are not: each class does its own thing around steps every one of them takes. Those
    steps are the ancestor's sequence, written in its leaves, and a leaf can leave one out
    with nothing to say so. Toad's Textual conversation answered `history_painted` by
    retiring its splash, telling the application a history was displayed (which froze the
    heap) and settling submissions; its Qt thread view answered it by settling submissions.
    The freeze was missing from one frontend for as long as nobody compared the two
    (2026-11-22).

    Two facts are reported for one overridden method:

    - a *restated* step: a call through the receiver (`self.submissions.settle()`) that every
      override makes. It belongs in the ancestor's method, with what differs left to a hook.
    - an *omitted* step: a call made on a member of the receiver (`self.app.f()`) by every
      override but one, which calls nothing on that member, while its class reads the
      member in some method of its own or of an ancestor: the collaborator is there and
      this override does not go to it. The method called is one some scanned class
      declares: `self.document.setVisible()` in one frontend's override is a call into
      its toolkit, which the other frontend has no reason to make (on Toad, of 40 hooks
      left across its frontends after two rounds of hoists, the next four read were all
      this: a window opened, a widget queried). Two overrides that each call something else on one
      member (`self.progress.setText()` and `self.progress.update()`) are each class's
      own spelling and are not reported: Toad's two frontends gave 107 such "omissions"
      in 88 hooks before this was required, nearly all a widget under one name in both.

    What is compared is the member path a call names on the receiver, so two classes that
    reach one collaborator under different attribute names are not matched, and a call made
    inside a nested function counts as the method's. Whether the classes hold the same
    object under a shared member name is not proved here: a member a common ancestor
    declares is, one each class assigns for itself is the reader's to check.
    """

    finding_spec = finding_spec_template(
        PatternId.SIBLING_OVERRIDE_STEP,
        "Classes override one inherited method differently and take the same step in it",
        "Each class answers the method its ancestor declares in its own way, and a call through the receiver is in every "
        "answer, or in every answer but one whose class reads the same member. The ancestor's sequence is written once per "
        "class, so a step added to it is added in every override or one class goes without, silently.",
        "the shared steps in the ancestor's method, calling a hook for what differs",
        "overrides of one declaration of a shared ancestor, not one declaration themselves, compared by the member paths each calls on its receiver",
        (CapabilityTag.MRO_ORDERING,),
        (ObservationTag.CLASS_FAMILY,),
    )

    supports_focused_report_scope = True

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[SiblingOverrideStepCandidate, ...]:
        del config
        verdicts = context.cached(
            ClassOverlapVerdicts,
            lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index),
        )
        return sibling_override_step_candidates(verdicts, context.projections)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        light_projections, class_index, bodies, _aliases = (
            _focused_header_overlap_state(modules)
        )
        target_symbols = frozenset(
            sym
            for sym, indexed in class_index.classes_by_symbol.items()
            if indexed.file_path in target_paths
        )
        if not target_symbols:
            return []
        verdicts = ClassOverlapVerdicts(light_projections, class_index)
        verdicts.__dict__["bodies"] = bodies
        modules_by_path = {m.file_path: m for m in modules}

        def _load_projections(
            needed_paths: frozenset[str],
        ) -> tuple[CompactModuleClassProjection, ...]:
            return tuple(
                proj
                for file_path in sorted(needed_paths)
                if (mod := modules_by_path.get(file_path)) is not None
                for proj in collect_family_items(mod, CompactModuleClassProjectionFamily)
            )

        candidates = focused_sibling_override_step_candidates(
            verdicts, _load_projections, target_symbols
        )
        return self._normalize_findings(
            [self._finding_for_candidate(candidate) for candidate in candidates],
            config,
        )

    def _finding_for_candidate(self, candidate: SiblingOverrideStepCandidate) -> RefactorFinding:
        classes = ", ".join(f"`{indexed.qualname}`" for indexed, _ in candidate.overriding)
        declaring = candidate.declaring.qualname
        owner = (
            f"`{declaring}.{candidate.name}` is an abstract hook, so the whole sequence is theirs"
            if candidate.unanswered
            else f"`{declaring}.{candidate.name}` has an answer of its own they replace"
        )
        restated = (
            ""
            if not candidate.restated
            else "; every one of them calls "
            + ", ".join(f"`self.{call}()`" for call in candidate.restated)
            + f": {len(candidate.restated)} step(s) of the sequence written once per class"
        )
        omitted = "".join(
            f"; `{step.omitting.qualname}` alone does not call `self.{step.call}()`, and it reads `self.{step.call.split('.', 1)[0]}`"
            for step in candidate.omitted
        )
        step_count = len(candidate.restated) + len(candidate.omitted)
        micro_note = (
            " (Low-leverage 2-sibling 1-step case: only extract if net LOC/AST decreases; "
            "do not add template+hook boilerplate for a 1-line expression.)"
            if len(candidate.overriding) <= 2 and step_count <= 1
            else ""
        )
        return self.build_finding(
            f"{classes} each override `{declaring}.{candidate.name}` differently: {owner}{restated}{omitted}.{micro_note}",
            candidate.evidence,
            metrics=SiblingOverrideStepMetrics(
                declaring_symbol=candidate.declaring.symbol,
                method_name=candidate.name,
                overrider_count=len(candidate.overriding),
                step_count=len(candidate.restated) + len(candidate.omitted),
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "hoisting a sibling override step needs source context and sibling evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        evidence_keys = frozenset(
            (location.file_path, location.symbol) for location in finding.evidence
        )
        candidate = _snapshot_sibling_override_step_by_evidence(snapshot).get(
            evidence_keys
        )
        if candidate is None:
            return self.rejected_evaluation(
                "the sibling override step left the source",
                (NeededInput.PROOF,),
            )
        hook_name = f"_{candidate.name}_step"
        operation = HoistSiblingOverrideStepOperation(
            target=source_rewrite_target(candidate.declaring),
            member_name=candidate.name,
            hook_name=hook_name,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Every override of `{candidate.declaring.qualname}.{candidate.name}` "
                    f"shares hoistable step(s); move them once into "
                    f"`{candidate.declaring.qualname}.{candidate.name}` calling `{hook_name}`."
                ),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = ("OmittedStep", "SiblingOverrideStepCandidate", "SiblingOverrideStepDetector")
