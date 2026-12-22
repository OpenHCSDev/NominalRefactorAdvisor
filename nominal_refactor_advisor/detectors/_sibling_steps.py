from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.ast_tools import ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.class_index import CompactModuleClassProjection, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._base import CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, DetectorConfig, finding_spec_template
from nominal_refactor_advisor.detectors._class_overlap import _focused_header_overlap_state
from nominal_refactor_advisor.models import RefactorFinding, SiblingOverrideStepMetrics
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_override_steps import OmittedStep, SiblingOverrideStepCandidate, focused_sibling_override_step_candidates, sibling_override_step_candidates, HoistSiblingOverrideStepOperation, _snapshot_sibling_override_step_by_evidence
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept

class SiblingOverrideStepDetector(CompactClassRepositoryCandidateDetector[SiblingOverrideStepCandidate], FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    finding_spec = finding_spec_template(PatternId.SIBLING_OVERRIDE_STEP, 'Classes override one inherited method differently and take the same step in it', "Each class answers the method its ancestor declares in its own way, and a call through the receiver is in every answer, or in every answer but one whose class reads the same member. The ancestor's sequence is written once per class, so a step added to it is added in every override or one class goes without, silently.", "the shared steps in the ancestor's method, calling a hook for what differs", 'overrides of one declaration of a shared ancestor, not one declaration themselves, compared by the member paths each calls on its receiver', (CapabilityTag.MRO_ORDERING,), (ObservationTag.CLASS_FAMILY,))
    supports_focused_report_scope = True
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[SiblingOverrideStepCandidate, ...]: return sibling_override_step_candidates(context.cached(ClassOverlapVerdicts, lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index)), context.projections)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in target_modules)): return []
        target_paths = frozenset((m.file_path for m in target_modules))
        light_projections, class_index, bodies, _aliases = _focused_header_overlap_state(modules)
        if not (target_symbols := frozenset((sym for sym, indexed in class_index.classes_by_symbol.items() if indexed.file_path in target_paths))): return []
        verdicts = ClassOverlapVerdicts(light_projections, class_index)
        verdicts.__dict__['bodies'] = bodies
        modules_by_path = {m.file_path: m for m in modules}
        def _load_projections(needed_paths: frozenset[str]) -> tuple[CompactModuleClassProjection, ...]: return tuple((proj for file_path in sorted(needed_paths) if (mod := modules_by_path.get(file_path)) is not None for proj in collect_family_items(mod, CompactModuleClassProjectionFamily)))
        return self._normalize_findings([self._finding_for_candidate(candidate) for candidate in focused_sibling_override_step_candidates(verdicts, _load_projections, target_symbols)], config)
    def _finding_for_candidate(self, candidate: SiblingOverrideStepCandidate) -> RefactorFinding:
        classes = ', '.join((f'`{indexed.qualname}`' for indexed, _ in candidate.overriding))
        declaring = candidate.declaring.qualname
        owner = f'`{declaring}.{candidate.name}` is an abstract hook, so the whole sequence is theirs' if candidate.unanswered else f'`{declaring}.{candidate.name}` has an answer of its own they replace'
        restated = '' if not candidate.restated else '; every one of them calls ' + ', '.join((f'`self.{call}()`' for call in candidate.restated)) + f': {len(candidate.restated)} step(s) of the sequence written once per class'
        omitted = ''.join((f"; `{step.omitting.qualname}` alone does not call `self.{step.call}()`, and it reads `self.{step.call.split('.', 1)[0]}`" for step in candidate.omitted))
        return self.build_finding(f"{classes} each override `{declaring}.{candidate.name}` differently: {owner}{restated}{omitted}.{(' (Low-leverage 2-sibling 1-step case: only extract if net LOC/AST decreases; do not add template+hook boilerplate for a 1-line expression.)' if len(candidate.overriding) <= 2 and len(candidate.restated) + len(candidate.omitted) <= 1 else '')}", candidate.evidence, metrics=SiblingOverrideStepMetrics(declaring_symbol=candidate.declaring.symbol, method_name=candidate.name, overrider_count=len(candidate.overriding), step_count=len(candidate.restated) + len(candidate.omitted)))
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (candidate := _snapshot_sibling_override_step_by_evidence(context.execution_snapshot()).get(frozenset(((location.file_path, location.symbol) for location in finding.evidence)))) is None:
            return self.rejected_evaluation('the sibling override step left the source', (NeededInput.PROOF,))
        hook_name = f'_{candidate.name}_step'
        operation = HoistSiblingOverrideStepOperation(target=source_rewrite_target(candidate.declaring), member_name=candidate.name, hook_name=hook_name)
        return self.prove_operation_for_finding(finding, context, operation, f'Every override of `{candidate.declaring.qualname}.{candidate.name}` shares hoistable step(s); move them once into `{candidate.declaring.qualname}.{candidate.name}` calling `{hook_name}`.', recipe_id=f'{finding.stable_id}-{operation.operation_key()}')
__all__ = ('OmittedStep', 'SiblingOverrideStepCandidate', 'SiblingOverrideStepDetector')
