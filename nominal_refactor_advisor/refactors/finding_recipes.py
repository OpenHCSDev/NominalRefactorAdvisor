from __future__ import annotations
from dataclasses import field
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any, ClassVar, cast
from nominal_refactor_advisor.refactors.cases_family import CasesFamily as CasesFamily
from nominal_refactor_advisor.refactors.class_member_authority import FactorParallelMirroredLeafFamilyOperation
from nominal_refactor_advisor.refactors.semantic_mirror import SemanticMirrorFindingRecipeStrategy
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_runtime import DelegatedRecipeDeclaration, CodemodPlanDocument, CodemodSourceSnapshot, ExecutableRecipeEvaluation, FindingRecipeEvaluation, FindingRecipeEvaluator, FindingRecipePlan, FindingRecipeSynthesisRecord, RefactorRecipe, codemod_plan_from_findings
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.descent import CasesFold as CasesFold, Descent, KeyedMirror
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.planner import RefactorExecutionClass, RefactorExecutionPlanReport, build_refactor_execution_plan, build_refactor_execution_plan_from_groups
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept, RefactorConcept, NominalBoundaryConcept
from nominal_refactor_advisor.semantic_descent import FindingDescentCertificateAuthority, build_finding_backed_semantic_descent_graph
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

@dataclass(frozen=True)
class FindingRecipeClassPlan:
    execution_class: RefactorExecutionClass = field()
    finding_plan: FindingRecipePlan = field()

    @property
    def class_id(self) -> str:
        return self.execution_class.class_id

    @cached_property
    def synthesis_records(self) -> tuple[FindingRecipeSynthesisRecord, ...]:
        finding_ids = frozenset(self.execution_class.finding_ids)
        return tuple((record for record in self.finding_plan.report.records if record.finding_id in finding_ids))

    @property
    def document(self) -> CodemodPlanDocument:
        return self.document_from_records(self.synthesis_records)
    finding_ids = AliasProperty[tuple[str, ...]]('execution_class.finding_ids')

    @property
    def expected_removed_finding_ids(self) -> tuple[str, ...]:
        return tuple((record.finding_id for record in self.synthesis_records if record.candidate_recipes))

    @staticmethod
    def document_from_records(records: Iterable[FindingRecipeSynthesisRecord]) -> CodemodPlanDocument:
        return CodemodPlanDocument(recipes=tuple((recipe for record in records for recipe in record.candidate_recipes)))

@dataclass(frozen=True)
class FindingRecipeClassPlanReport:
    execution_plan: RefactorExecutionPlanReport
    finding_plan: FindingRecipePlan = field()

    @cached_property
    def classes(self) -> tuple[FindingRecipeClassPlan, ...]:
        return tuple((FindingRecipeClassPlan(execution_class, self.finding_plan) for execution_class in self.execution_plan.classes))

    @classmethod
    def from_findings(cls, findings: Iterable[RefactorFinding], *, root: Path, context: CodemodSourceSnapshot, detector_ids: Iterable[str]=()) -> FindingRecipeClassPlanReport:
        detector_id_set = frozenset(detector_ids)
        return cls.from_finding_plan((planning_findings := tuple((finding for finding in tuple(findings) if not detector_id_set or finding.detector_id in detector_id_set))), root=root, finding_plan=codemod_plan_from_findings(planning_findings, selector_context=context))

    @classmethod
    def from_finding_plan(cls, findings: Iterable[RefactorFinding], *, root: Path, finding_plan: FindingRecipePlan) -> FindingRecipeClassPlanReport:
        return cls(execution_plan=cls.execution_plan_for_findings(tuple(findings), root), finding_plan=finding_plan)

    @classmethod
    def execution_plan_for_findings(cls, findings: tuple[RefactorFinding, ...], root: Path) -> RefactorExecutionPlanReport:
        return build_refactor_execution_plan(list(findings), root) if (semantic_groups := cls.semantic_descent_finding_groups(findings, root)) is None else build_refactor_execution_plan_from_groups(semantic_groups, root)

    @staticmethod
    def semantic_descent_finding_groups(findings: tuple[RefactorFinding, ...], root: Path) -> tuple[tuple[RefactorFinding, ...], ...] | None:
        semantic_detector_ids = IssueDetector.semantic_mirror_detector_ids()
        if not (semantic_findings := tuple((finding for finding in findings if finding.detector_id in semantic_detector_ids))):
            return None
        ordinary_findings = tuple((finding for finding in findings if finding.detector_id not in semantic_detector_ids))
        certificate_authority = FindingDescentCertificateAuthority(build_finding_backed_semantic_descent_graph(semantic_findings))
        grouped: dict[tuple[str, str], list[RefactorFinding]] = defaultdict(list)
        for finding in semantic_findings:
            resolved = certificate_authority.resolved_certificate_for_finding(finding)
            grouped[resolved.authority.name, resolved.certificate.missing_derivation_path].append(finding)
        return (*tuple((tuple(group_findings) for _group_key, group_findings in sorted(grouped.items()))), *FindingRecipeClassPlanReport.ordinary_finding_groups(ordinary_findings, root))

    @staticmethod
    def ordinary_finding_groups(findings: tuple[RefactorFinding, ...], root: Path) -> tuple[tuple[RefactorFinding, ...], ...]:
        if not findings:
            return ()
        findings_by_id = UniqueIdentityIndexAuthority.declarations_by_handle(findings, lambda finding: finding.stable_id)
        return tuple((tuple((findings_by_id[finding_id] for finding_id in execution_class.finding_ids)) for execution_class in build_refactor_execution_plan(list(findings), root).classes))

class PrewarmTypeCheckerMixin(FindingRecipeEvaluator):

    @classmethod
    def register_parallel_synthesis(cls, det_id: str, idx: int, *, parallel_indices: list[int], serial_indices: list[int], parallel_detectors: dict[str, type[FindingRecipeEvaluator]]) -> None:
        serial_indices.append(idx)

    @classmethod
    def prewarm_parallel_synthesis(cls, snapshot: CodemodSourceSnapshot, findings: Sequence[RefactorFinding]) -> None:
        if len(snapshot.parsed_modules) < 16 or not (prewarm_files := frozenset((item.file_path for finding in findings if isinstance(FindingRecipeEvaluator.for_finding(finding), PrewarmTypeCheckerMixin) for item in finding.evidence if item.file_path))):
            return
        snapshot.type_checker.prewarm_files(prewarm_files)

class FindingRecipeSynthesizer(FindingRecipeEvaluator):
    target_detector_names: ClassVar[tuple[str, ...]] = ()
    target_detector_classes: ClassVar[tuple[type[IssueDetector], ...]] = ()

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return cls.target_detector_classes if cls.target_detector_classes else tuple((det for detector_id in cls.target_detector_names if (det := IssueDetector.registered_detector_type_for_id(detector_id)) is not None)) if cls.target_detector_names else super().target_detector_types()

    @classmethod
    def finding_matches_concept(cls, finding: RefactorFinding, concept_type: type[RefactorConcept], selector_context: CodemodSelectorContext) -> bool:
        return False if (evaluator := FindingRecipeEvaluator.for_finding(finding)) is None else evaluator.matches_concept(finding, concept_type, selector_context)

    @classmethod
    def findings_for_concept(cls, findings: Iterable[RefactorFinding], concept_type: type[RefactorConcept], selector_context: CodemodSelectorContext) -> tuple[RefactorFinding, ...]:
        return tuple((finding for finding in findings if cls.finding_matches_concept(finding, concept_type, selector_context)))

    @classmethod
    def findings_by_concepts(cls, findings: Iterable[RefactorFinding], concept_types: Iterable[type[RefactorConcept]], selector_context: CodemodSelectorContext) -> dict[type[RefactorConcept], tuple[RefactorFinding, ...]]:
        concepts = tuple(concept_types)
        buckets: dict[type[RefactorConcept], list[RefactorFinding]] = {concept: [] for concept in concepts}
        matching_by_declaration: dict[type, tuple[type[RefactorConcept], ...]] = {}
        for finding in findings:
            if (evaluator := FindingRecipeEvaluator.for_finding(finding)) is None:
                continue
            if (matched := matching_by_declaration.get((declaration := evaluator.evaluation_declaration_for_finding(finding, selector_context)))) is None:
                matched = tuple((concept for concept in concepts if issubclass(declaration, concept)))
                matching_by_declaration[declaration] = matched
            for concept in matched:
                buckets[concept].append(finding)
        return {concept: tuple(items) for concept, items in buckets.items()}

    @classmethod
    def detector_ids_for_concept(cls, concept_type: type[RefactorConcept]) -> frozenset[str]:
        return _cached_detector_ids_for_concept(cls, concept_type, IssueDetector.registered_detector_types())

    @classmethod
    def scan_policy(cls, policy: PythonSourcePathPolicy, roots: tuple[Path, ...], config: DetectorConfig) -> PythonSourcePathPolicy:
        return policy

    def executable_evaluation(self, recipe: RefactorRecipe) -> ExecutableRecipeEvaluation:
        return ExecutableRecipeEvaluation(executable_recipe=recipe, evaluation_declaration_type=type(self))

    def prove_operation_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext, operation: RefactorRecipeOperation, reason: str, *, recipe_id: str | None=None, authority_claim: object | None=None) -> FindingRecipeEvaluation:
        resolved_id = recipe_id if recipe_id is not None else f'{finding.stable_id}-{operation.operation_key()}'
        try:
            recipe = RefactorRecipe(recipe_id=resolved_id, reason=reason)
            if authority_claim is not None:
                recipe = recipe.with_authority_claim(cast(Any, authority_claim))
            recipe = recipe.with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    def prove_operations_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext, operations: Sequence[RefactorRecipeOperation], reason: str, *, recipe_id: str) -> FindingRecipeEvaluation:
        try:
            recipe = RefactorRecipe(recipe_id=recipe_id, reason=reason).with_proved_operations(operations, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    @staticmethod
    def primary_evidence_target(finding: RefactorFinding) -> SourceRewriteTarget:
        return SourceRewriteTarget(file_path=(primary := finding.evidence[0]).file_path, qualname=primary.symbol)

class SourceContextFindingRecipeSynthesizer(FindingRecipeSynthesizer):
    missing_context_reason: ClassVar[str] = 'recipe synthesis requires source context'
    missing_context_inputs: ClassVar[tuple[NeededInput, ...]] = (NeededInput.PROOF,)
    requires_evidence: ClassVar[bool] = False
    min_evidence_count: ClassVar[int] = 0
    required_metrics_type: ClassVar[type[object] | None] = None
    missing_evidence_reason: ClassVar[str] = 'finding lacks primary evidence'
    missing_evidence_inputs: ClassVar[tuple[NeededInput, ...]] = (NeededInput.PROOF,)

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or (self.required_metrics_type is not None and (not isinstance(finding.metrics, self.required_metrics_type))):
            return self.rejected_evaluation(self.missing_context_reason, self.missing_context_inputs)
        if (min_ev := max(self.min_evidence_count, 1 if self.requires_evidence else 0)) and len(finding.evidence) < min_ev:
            return self.rejected_evaluation(self.missing_evidence_reason, self.missing_evidence_inputs)
        try:
            return self.synthesize_recipe_for_finding(finding, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)

    @abstractmethod
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        raise NotImplementedError

class PrimaryEvidenceActionKeysMixin:
    action_key_child_subject: ClassVar[str | None] = None

    def action_keys_for_finding(self, finding):
        return () if (evidence := finding.primary_evidence) is None else FindingRecipeActionKey.from_finding_file_subjects(finding, ((evidence.file_path, self.primary_action_subject(evidence)),))

    def primary_action_subject(self, evidence):
        return evidence.subject_symbol if self.action_key_child_subject is None else FindingRecipeActionKey.child_subject(evidence.subject_symbol, self.action_key_child_subject)

class PrimaryEvidenceLineActionKeysMixin(PrimaryEvidenceActionKeysMixin):

    def primary_action_subject(self, evidence: SourceLocation) -> str:
        return f'{super().primary_action_subject(evidence)}:{evidence.line}'

class FindingEvidenceActionKeysMixin:

    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        child_subject = finding.metrics.action_key_child_subject()
        return FindingRecipeActionKey.from_finding_file_subjects(finding, sorted({(evidence.file_path, evidence.subject_symbol if child_subject is None else FindingRecipeActionKey.child_subject(evidence.subject_symbol, child_subject)) for evidence in finding.evidence}))

class SingleSourcePathFindingMixin:

    @staticmethod
    def source_path(finding):
        return None if len((file_paths := frozenset((evidence.file_path for evidence in finding.evidence)))) != 1 else next(iter(file_paths))

class ParallelMirroredLeafFamilyFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    missing_context_reason: ClassVar[str] = 'parallel leaf-family factoring requires source context'

    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (authority_location := finding.authority_evidence) is None:
            return self.rejected_evaluation('parallel leaf-family finding lacks authority evidence', (NeededInput.PROOF,))
        authority_target = context.execution_snapshot().required_class_target_for_authority_evidence(authority_location)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-factor-parallel-leaf-family', reason='Move exact role behavior to one authority per role and compose each domain leaf through MRO.').with_operation(FactorParallelMirroredLeafFamilyOperation(target=SourceRewriteTarget(target_id=authority_target.target_id), rationale='')))

class DescentFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer):
    descent_types: ClassVar[tuple[type[Descent], ...]] = ()
    recipe_reason: ClassVar[str]

    def resolved_descent_types(self) -> tuple[type[Descent], ...]:
        return self.descent_types

    def target_evidence(self, finding: RefactorFinding, authority: SourceLocation) -> SourceLocation:
        return authority

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        descent_types = self.resolved_descent_types()
        keys = '/'.join((descent.operation_key() for descent in descent_types))
        if context is None:
            return self.rejected_evaluation(f'{keys} requires source context', (NeededInput.PROOF,))
        if (authority_location := finding.authority_evidence) is None:
            return self.rejected_evaluation(f'{keys} finding lacks authority evidence', (NeededInput.PROOF,))
        try:
            authority = context.required_class_target_for_authority_evidence(authority_location)
            target = context.required_class_target_for_authority_evidence(self.target_evidence(finding, authority_location))
        except (CodemodOperationPreflightError, ValueError) as error:
            return self.stopped_evaluation(error)
        refusals: list[str] = []
        needs: list[NeededInput] = []
        for descent_type in descent_types:
            operation = descent_type(target=SourceRewriteTarget(target_id=target.target_id), rationale='')
            try:
                operation.synthesis_proof(context.execution_snapshot())
            except (CodemodOperationPreflightError, ValueError) as error:
                refusals.append(f'{descent_type.operation_key()}: {error}')
                needs.extend(NeedsInput.needs_of(error))
                continue
            return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{descent_type.operation_key()}', reason=self.recipe_reason).with_authority_claim(ast_target_authority_claim_from_target(authority)).with_operation(operation))
        return self.rejected_evaluation('; '.join(refusals), tuple((need for need in needs if need is not NeededInput.UNTYPED)) or tuple(needs))

class KeyedMirrorFindingRecipeSynthesizer(DescentFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    descent_types = (KeyedMirror,)
    recipe_reason = 'Delete the enum and its map; the class family they restate answers every lookup and reverse query.'

class SourceDesignLeadRecipeSynthesizer(FindingRecipeSynthesizer, NominalBoundaryConcept):
    prefers_parallel_synthesis: ClassVar[bool] = True
    source_change_reason = 'this finding requires a domain-level source design change before mechanical refactoring'

    def evaluate_recipe_for_finding(self, finding, context=None):
        return self.rejected_evaluation(self.source_change_reason, (NeededInput.SOURCE_CHANGE,))

class SemanticMirrorFindingRecipeEvaluator(DelegatedRecipeDeclaration):

    @classmethod
    def possible_declaration_types(cls, finding):
        return (cls,) if (strategy := SemanticMirrorFindingRecipeStrategy.strategy_for(finding.metrics)) is None else strategy.possible_declaration_types()

    def action_keys_for_finding(self, finding):
        return () if (strategy := SemanticMirrorFindingRecipeStrategy.strategy_for(finding.metrics)) is None else strategy.action_keys_for_finding(finding)

    def evaluate_recipe_for_finding(self, finding, context=None):
        return self.rejected_evaluation('semantic mirror metrics have no registered recipe strategy', (NeededInput.OPERATION,)) if (strategy := SemanticMirrorFindingRecipeStrategy.strategy_for(finding.metrics)) is None else strategy.evaluate_mirror_recipe(finding, context)

class SingleEvidenceSiteFindingRecipeSynthesizer(FindingRecipeSynthesizer):
    missing_context_reason: ClassVar[str] = 'this refactor requires source context and a primary evidence location'

    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return () if not finding.evidence else FindingRecipeActionKey.from_finding_file_subjects(finding, (((site := finding.evidence[0]).file_path, site.symbol),))

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(self.missing_context_reason, (NeededInput.PROOF,))
        try:
            recipe = self._recipe_for_evidence_site(finding, finding.evidence[0], context.execution_snapshot())
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    @abstractmethod
    def _recipe_for_evidence_site(self, finding: RefactorFinding, site: SourceLocation, snapshot: CodemodSourceSnapshot) -> RefactorRecipe:
        raise NotImplementedError

@dataclass(frozen=True)
class StandaloneRecipeSynthesizer(FindingRecipeSynthesizer):
    detector_ids: tuple[str, ...]
    evaluate_fn: Callable[[FindingRecipeSynthesizer, RefactorFinding, CodemodSelectorContext | None], FindingRecipeEvaluation] | None = None
    synthesize_fn: Callable[[FindingRecipeSynthesizer, RefactorFinding, CodemodSelectorContext], FindingRecipeEvaluation] | None = None
    concept_types: tuple[type[RefactorConcept], ...] = ()
    action_keys_fn: Callable[[RefactorFinding], tuple[FindingRecipeActionKey, ...]] | None = None
    missing_context_reason: str = 'recipe synthesis requires source context'
    requires_evidence: bool = False
    min_evidence_count: int = 0
    required_metrics_type: type[object] | None = None
    missing_evidence_reason: str = 'finding lacks primary evidence'

    def __post_init__(self) -> None:
        FindingRecipeEvaluator.register_standalone(self.detector_ids, self)

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if self.evaluate_fn is not None:
            return self.evaluate_fn(self, finding, context)
        if context is None or (self.required_metrics_type is not None and (not isinstance(finding.metrics, self.required_metrics_type))):
            return self.rejected_evaluation(self.missing_context_reason, (NeededInput.PROOF,))
        if (min_ev := max(self.min_evidence_count, 1 if self.requires_evidence else 0)) and len(finding.evidence) < min_ev:
            return self.rejected_evaluation(self.missing_evidence_reason, (NeededInput.PROOF,))
        assert self.synthesize_fn is not None
        try:
            return self.synthesize_fn(self, finding, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)

    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return self.action_keys_fn(finding) if self.action_keys_fn is not None else ()

    def matches_concept(self, finding: RefactorFinding, concept_type: type[RefactorConcept], selector_context: CodemodSelectorContext) -> bool:
        return any((issubclass(c, concept_type) for c in self.concept_types)) if self.concept_types else super().matches_concept(finding, concept_type, selector_context)

@cache
def _cached_declarations_for_concept(synthesizer_type: type[FindingRecipeSynthesizer], concept_type: type[RefactorConcept], registered_detectors: tuple[type[IssueDetector], ...]) -> tuple[type[IssueDetector], ...]:
    matched: list[type[IssueDetector]] = [detector_type for detector_type in registered_detectors if issubclass(detector_type, synthesizer_type) and issubclass(detector_type, concept_type)]
    for detector_type in registered_detectors:
        if detector_type in matched:
            continue
        det_id = detector_type.effective_detector_id()
        if det_id is not None and isinstance((ev := FindingRecipeEvaluator._standalone_evaluators.get(det_id)), StandaloneRecipeSynthesizer) and any((issubclass(c, concept_type) for c in ev.concept_types)):
            matched.append(detector_type)
    return tuple(matched)

@cache
def _cached_detector_ids_for_concept(synthesizer_type: type[FindingRecipeSynthesizer], concept_type: type[RefactorConcept], registered_detectors: tuple[type[IssueDetector], ...]) -> frozenset[str]:
    return frozenset((detector_id for detector_type in _cached_declarations_for_concept(synthesizer_type, concept_type, registered_detectors) for detector_id in (detector_type.effective_detector_id(),) if detector_id is not None))

def codemod_class_plan_from_findings(findings: Iterable[RefactorFinding], *, root: Path, selector_context: CodemodSourceSnapshot, detector_ids: Iterable[str]=()) -> FindingRecipeClassPlanReport:
    return FindingRecipeClassPlanReport.from_findings(findings, root=root, context=selector_context, detector_ids=detector_ids)
