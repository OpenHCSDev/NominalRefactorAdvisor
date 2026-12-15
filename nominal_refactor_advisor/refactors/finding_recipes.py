from __future__ import annotations

from abc import abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.refactors.cases_family import (
    CasesFamily as CasesFamily,
)
from nominal_refactor_advisor.refactors.class_member_authority import (
    FactorParallelMirroredLeafFamilyOperation,
    PromoteExactLeafMethodsToAncestorOperation,
)
from nominal_refactor_advisor.refactors.semantic_mirror import (
    SemanticMirrorFindingRecipeStrategy,
)
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_runtime import (
    DelegatedRecipeDeclaration,
    CodemodPlanDocument,
    CodemodSourceSnapshot,
    ExecutableRecipeEvaluation,
    FindingRecipeEvaluation,
    FindingRecipeEvaluator,
    FindingRecipePlan,
    FindingRecipeSynthesisRecord,
    RefactorRecipe,
    codemod_plan_from_findings,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.descent import (
    Cases,
    CasesFold as CasesFold,
    Descent,
    KeyedMirror,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.json_reports import (
    DataclassJsonReport,
    json_report_cached_property,
    json_report_field,
    json_report_property,
)
from nominal_refactor_advisor.models import (
    EnvironmentBooleanDriftMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.planner import (
    RefactorExecutionClass,
    RefactorExecutionPlanReport,
    build_refactor_execution_plan,
    build_refactor_execution_plan_from_groups,
)
from nominal_refactor_advisor.refactors.projection_descent import TypedMirror
from nominal_refactor_advisor.refactor_concepts import (
    ClassFamilyAuthorityConcept,
    DomainDesignSourceChangeConcept,
    RefactorConcept,
)
from nominal_refactor_advisor.semantic_descent import (
    FindingDescentCertificateAuthority,
    build_finding_backed_semantic_descent_graph,
)
from nominal_refactor_advisor.source_location import SourceLocation


@dataclass(frozen=True)
class FindingRecipeClassPlan(DataclassJsonReport):
    """One graph-clustered smell class with executable DSL planning context."""

    execution_class: RefactorExecutionClass = json_report_field(included=False)
    finding_plan: FindingRecipePlan = json_report_field(included=False)

    @json_report_property()
    def class_id(self) -> str:
        return self.execution_class.class_id

    @cached_property
    def synthesis_records(self) -> tuple[FindingRecipeSynthesisRecord, ...]:
        finding_ids = frozenset(self.execution_class.finding_ids)
        return tuple(
            record
            for record in self.finding_plan.report.records
            if record.finding_id in finding_ids
        )

    @json_report_property()
    def document(self) -> CodemodPlanDocument:
        return self.document_from_records(self.synthesis_records)

    @property
    def finding_ids(self) -> tuple[str, ...]:
        return self.execution_class.finding_ids

    @property
    def expected_removed_finding_ids(self) -> tuple[str, ...]:
        return tuple(
            record.finding_id
            for record in self.synthesis_records
            if record.candidate_recipes
        )

    @staticmethod
    def document_from_records(
        records: Iterable[FindingRecipeSynthesisRecord],
    ) -> CodemodPlanDocument:
        recipes = tuple(
            recipe for record in records for recipe in record.candidate_recipes
        )
        return CodemodPlanDocument(recipes=recipes)


@dataclass(frozen=True)
class FindingRecipeClassPlanReport(DataclassJsonReport):
    """Executable plan mode grouped by graph-derived refactor classes."""

    execution_plan: RefactorExecutionPlanReport
    finding_plan: FindingRecipePlan = json_report_field(
        field_name="finding_recipe_plan"
    )

    @json_report_cached_property()
    def classes(self) -> tuple[FindingRecipeClassPlan, ...]:
        return tuple(
            FindingRecipeClassPlan(execution_class, self.finding_plan)
            for execution_class in self.execution_plan.classes
        )

    @classmethod
    def from_findings(
        cls,
        findings: Iterable[RefactorFinding],
        *,
        root: Path,
        context: CodemodSourceSnapshot,
        detector_ids: Iterable[str] = (),
    ) -> FindingRecipeClassPlanReport:
        finding_tuple = tuple(findings)
        detector_id_set = frozenset(detector_ids)
        planning_findings = tuple(
            finding
            for finding in finding_tuple
            if not detector_id_set or finding.detector_id in detector_id_set
        )
        finding_plan = codemod_plan_from_findings(
            planning_findings,
            selector_context=context,
        )
        return cls.from_finding_plan(
            planning_findings,
            root=root,
            finding_plan=finding_plan,
        )

    @classmethod
    def from_finding_plan(
        cls,
        findings: Iterable[RefactorFinding],
        *,
        root: Path,
        finding_plan: FindingRecipePlan,
    ) -> FindingRecipeClassPlanReport:
        """Group a precomputed finding-backed recipe plan by execution class."""

        planning_findings = tuple(findings)
        execution_plan = cls.execution_plan_for_findings(planning_findings, root)
        return cls(
            execution_plan=execution_plan,
            finding_plan=finding_plan,
        )

    @classmethod
    def execution_plan_for_findings(
        cls,
        findings: tuple[RefactorFinding, ...],
        root: Path,
    ) -> RefactorExecutionPlanReport:
        semantic_groups = cls.semantic_descent_finding_groups(findings, root)
        if semantic_groups is None:
            return build_refactor_execution_plan(list(findings), root)
        return build_refactor_execution_plan_from_groups(semantic_groups, root)

    @staticmethod
    def semantic_descent_finding_groups(
        findings: tuple[RefactorFinding, ...],
        root: Path,
    ) -> tuple[tuple[RefactorFinding, ...], ...] | None:
        semantic_detector_ids = IssueDetector.semantic_mirror_detector_ids()
        semantic_findings = tuple(
            finding
            for finding in findings
            if finding.detector_id in semantic_detector_ids
        )
        if not semantic_findings:
            return None
        ordinary_findings = tuple(
            finding
            for finding in findings
            if finding.detector_id not in semantic_detector_ids
        )
        graph = build_finding_backed_semantic_descent_graph(
            semantic_findings,
        )
        certificate_authority = FindingDescentCertificateAuthority(graph)
        grouped: dict[tuple[str, str], list[RefactorFinding]] = defaultdict(list)
        for finding in semantic_findings:
            resolved = certificate_authority.resolved_certificate_for_finding(finding)
            group_key = (
                resolved.authority.name,
                resolved.certificate.missing_derivation_path,
            )
            grouped[group_key].append(finding)
        ordinary_groups = FindingRecipeClassPlanReport.ordinary_finding_groups(
            ordinary_findings,
            root,
        )
        semantic_groups = tuple(
            tuple(group_findings)
            for _group_key, group_findings in sorted(grouped.items())
        )
        return (*semantic_groups, *ordinary_groups)

    @staticmethod
    def ordinary_finding_groups(
        findings: tuple[RefactorFinding, ...],
        root: Path,
    ) -> tuple[tuple[RefactorFinding, ...], ...]:
        if not findings:
            return ()
        findings_by_id = UniqueIdentityIndexAuthority.declarations_by_handle(
            findings,
            lambda finding: finding.stable_id,
        )
        execution_plan = build_refactor_execution_plan(list(findings), root)
        return tuple(
            tuple(
                findings_by_id[finding_id] for finding_id in execution_class.finding_ids
            )
            for execution_class in execution_plan.classes
        )


def codemod_class_plan_from_findings(
    findings: Iterable[RefactorFinding],
    *,
    root: Path,
    selector_context: CodemodSourceSnapshot,
    detector_ids: Iterable[str] = (),
) -> FindingRecipeClassPlanReport:
    """Group executable finding-backed plans by graph-derived refactor class."""

    return FindingRecipeClassPlanReport.from_findings(
        findings,
        root=root,
        context=selector_context,
        detector_ids=detector_ids,
    )


class PrewarmTypeCheckerMixin(FindingRecipeEvaluator):
    """Start and bind the snapshot's type checker once before parallel synthesis forks."""

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        if len(snapshot.parsed_modules) < 16:
            return
        prewarm_files = frozenset(
            item.file_path
            for finding in findings
            if isinstance(FindingRecipeEvaluator.for_finding(finding), PrewarmTypeCheckerMixin)
            for item in finding.evidence
            if item.file_path
        )
        if not prewarm_files:
            return
        snapshot.type_checker.prewarm_files(prewarm_files)


class FindingRecipeSynthesizer(FindingRecipeEvaluator):
    """Proof-bearing recipe production inherited by detector declarations."""

    @classmethod
    def finding_matches_concept(
        cls,
        finding: RefactorFinding,
        concept_type: type[RefactorConcept],
        selector_context: CodemodSelectorContext,
    ) -> bool:
        """Project one finding through its executable declaration's concept MRO."""

        evaluator = FindingRecipeEvaluator.for_finding(finding)
        if evaluator is None:
            return False
        return evaluator.matches_concept(finding, concept_type, selector_context)

    @classmethod
    def findings_for_concept(
        cls,
        findings: Iterable[RefactorFinding],
        concept_type: type[RefactorConcept],
        selector_context: CodemodSelectorContext,
    ) -> tuple[RefactorFinding, ...]:
        """Return findings whose executable declarations inherit one concept."""

        return tuple(
            finding
            for finding in findings
            if cls.finding_matches_concept(
                finding,
                concept_type,
                selector_context,
            )
        )

    @classmethod
    def findings_by_concepts(
        cls,
        findings: Iterable[RefactorFinding],
        concept_types: Iterable[type[RefactorConcept]],
        selector_context: CodemodSelectorContext,
    ) -> dict[type[RefactorConcept], tuple[RefactorFinding, ...]]:
        """Bucket findings across concepts by evaluating each finding once."""

        concepts = tuple(concept_types)
        buckets: dict[type[RefactorConcept], list[RefactorFinding]] = {
            concept: [] for concept in concepts
        }
        matching_by_declaration: dict[type, tuple[type[RefactorConcept], ...]] = {}
        for finding in findings:
            evaluator = FindingRecipeEvaluator.for_finding(finding)
            if evaluator is None:
                continue
            declaration = evaluator.evaluation_declaration_for_finding(
                finding, selector_context
            )
            matched = matching_by_declaration.get(declaration)
            if matched is None:
                matched = tuple(
                    concept for concept in concepts if issubclass(declaration, concept)
                )
                matching_by_declaration[declaration] = matched
            for concept in matched:
                buckets[concept].append(finding)
        return {concept: tuple(items) for concept, items in buckets.items()}

    @classmethod
    def detector_ids_for_concept(
        cls,
        concept_type: type[RefactorConcept],
    ) -> frozenset[str]:
        """Project detector identities through executable declaration MROs."""

        return _cached_detector_ids_for_concept(
            cls,
            concept_type,
            IssueDetector.registered_detector_types(),
        )

    @classmethod
    def declarations_for_concept(
        cls,
        concept_type: type[RefactorConcept],
    ) -> tuple[type[IssueDetector], ...]:
        """The registered detectors declaring this synthesizer for the concept."""

        return _cached_declarations_for_concept(
            cls,
            concept_type,
            IssueDetector.registered_detector_types(),
        )

    @classmethod
    def scan_policy(
        cls,
        policy: PythonSourcePathPolicy,
        roots: tuple[Path, ...],
        config: DetectorConfig,
    ) -> PythonSourcePathPolicy:
        """The files a goal of this declaration's concept can read under `roots`:
        every file `policy` admits, unless the declaration knows its domain."""

        return policy

    @classmethod
    def scan_policy_for_concept(
        cls,
        concept_type: type[RefactorConcept],
        policy: PythonSourcePathPolicy,
        roots: tuple[Path, ...],
        config: DetectorConfig,
    ) -> PythonSourcePathPolicy:
        """The concept's scan: its declarations' domain when they agree on one,
        every file otherwise."""

        policies = {
            detector_type.scan_policy(policy, roots, config)
            for detector_type in cls.declarations_for_concept(concept_type)
        }
        return policies.pop() if len(policies) == 1 else policy

    def executable_evaluation(
        self,
        recipe: RefactorRecipe,
    ) -> ExecutableRecipeEvaluation:
        return ExecutableRecipeEvaluation(
            executable_recipe=recipe,
            evaluation_declaration_type=type(self),
        )

    @staticmethod
    def primary_evidence_target(finding: RefactorFinding) -> SourceRewriteTarget:
        """Build a rewrite target from a finding's primary evidence location."""

        primary = finding.evidence[0]
        return SourceRewriteTarget(
            file_path=primary.file_path,
            qualname=primary.symbol,
        )


class PrimaryEvidenceActionKeysMixin:
    """Derive one conflict key from a finding's primary source witness."""

    action_key_child_subject: ClassVar[str | None] = None

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        evidence = finding.primary_evidence
        if evidence is None:
            return ()
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((evidence.file_path, self.primary_action_subject(evidence)),),
        )

    def primary_action_subject(self, evidence: SourceLocation) -> str:
        """The subject the key names: the witness's symbol, or its declared child."""

        if self.action_key_child_subject is None:
            return evidence.subject_symbol
        return FindingRecipeActionKey.child_subject(
            evidence.subject_symbol,
            self.action_key_child_subject,
        )


class PrimaryEvidenceLineActionKeysMixin(PrimaryEvidenceActionKeysMixin):
    """One conflict key per witnessed line, for findings that name several sites in one
    symbol."""

    def primary_action_subject(self, evidence: SourceLocation) -> str:
        return f"{super().primary_action_subject(evidence)}:{evidence.line}"


class FindingEvidenceActionKeysMixin:
    """Derive conflict keys from every source subject carried by a finding."""

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        child_subject = finding.metrics.action_key_child_subject()
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            sorted(
                {
                    (
                        evidence.file_path,
                        (
                            evidence.subject_symbol
                            if child_subject is None
                            else FindingRecipeActionKey.child_subject(
                                evidence.subject_symbol,
                                child_subject,
                            )
                        ),
                    )
                    for evidence in finding.evidence
                }
            ),
        )


class SingleSourcePathFindingMixin:
    @staticmethod
    def source_path(finding: RefactorFinding) -> str | None:
        file_paths = frozenset(evidence.file_path for evidence in finding.evidence)
        if len(file_paths) != 1:
            return None
        return next(iter(file_paths))


class EnvironmentBooleanAuthorityDriftFindingRecipeEvaluator(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeEvaluator,
):
    """Preserve the exact proof gap for environment-boolean drift findings."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        del context
        metrics = finding.metrics
        if not isinstance(metrics, EnvironmentBooleanDriftMetrics):
            return self.rejected_evaluation(
                "environment-boolean drift finding lacks typed drift evidence",
                (NeededInput.PROOF,),
            )
        authority_location = finding.authority_evidence
        if authority_location is None:
            return self.rejected_evaluation(
                metrics.recipe_rejection_reason(None),
                (NeededInput.SOURCE_CHANGE,),
            )
        return self.rejected_evaluation(
            metrics.recipe_rejection_reason(authority_location.symbol),
            (metrics.proven_authority_need,),
        )


class ExactMethodRoleFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Expose the proved operation while leaving its semantic name explicit."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        del finding, context
        return self.rejected_evaluation(
            "Exact-method role factoring requires an explicit semantic authority "
            "name; author factor_exact_method_role against any evidence method",
            (NeededInput.OWNER_PICK,),
        )


class ExactLeafMethodAncestorPromotionFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Promote exact methods only to a source-proven existing authority."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "closed-family method promotion requires source context",
                (NeededInput.PROOF,),
            )
        authority_location = finding.authority_evidence
        if authority_location is None:
            return self.rejected_evaluation(
                "closed-family method promotion lacks authority evidence",
                (NeededInput.PROOF,),
            )
        try:
            authority_target = context.required_class_target_for_authority_evidence(
                authority_location
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        operation = PromoteExactLeafMethodsToAncestorOperation(
            target=SourceRewriteTarget(target_id=authority_target.target_id),
            rationale="",
        )
        recipe = (
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-promote-exact-leaf-methods",
                reason=(
                    "Move the complete exact method set to its proved existing "
                    "nominal authority."
                ),
            )
            .with_authority_claim(AstTargetAuthorityClaim.from_target(authority_target))
            .with_operation(operation)
        )
        return self.executable_evaluation(recipe)


class ParallelMirroredLeafFamilyFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Factor a currently proved parallel leaf family through MI role axes."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "parallel leaf-family factoring requires source context",
                (NeededInput.PROOF,),
            )
        authority_location = finding.authority_evidence
        if authority_location is None:
            return self.rejected_evaluation(
                "parallel leaf-family finding lacks authority evidence",
                (NeededInput.PROOF,),
            )
        try:
            snapshot = context.execution_snapshot()
            authority_target = snapshot.required_class_target_for_authority_evidence(
                authority_location
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-factor-parallel-leaf-family",
                reason=(
                    "Move exact role behavior to one authority per role and compose "
                    "each domain leaf through MRO."
                ),
            ).with_operation(
                FactorParallelMirroredLeafFamilyOperation(
                    target=SourceRewriteTarget(target_id=authority_target.target_id),
                    rationale="",
                )
            )
        )


class DescentFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
):
    """Re-prove a descent on the class the finding's authority evidence names.

    ``descent_types`` are end states in preference order; each one's own proof
    admits or refuses the class, and the first admitted becomes the recipe. A
    refusal that lists questions is a handback: the same operation becomes
    executable once its ``names`` answer them.
    """

    descent_types: ClassVar[tuple[type[Descent], ...]] = ()
    recipe_reason: ClassVar[str]

    def resolved_descent_types(self) -> tuple[type[Descent], ...]:
        """The concrete `Descent` operation types tried for one finding."""

        return self.descent_types

    def target_evidence(
        self, finding: RefactorFinding, authority: SourceLocation
    ) -> SourceLocation:
        """The class the descent rewrites; by default the authority itself."""

        return authority

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        descent_types = self.resolved_descent_types()
        keys = "/".join(descent.operation_key() for descent in descent_types)
        if context is None:
            return self.rejected_evaluation(
                f"{keys} requires source context",
                (NeededInput.PROOF,),
            )
        authority_location = finding.authority_evidence
        if authority_location is None:
            return self.rejected_evaluation(
                f"{keys} finding lacks authority evidence",
                (NeededInput.PROOF,),
            )
        try:
            authority = context.required_class_target_for_authority_evidence(
                authority_location
            )
            target = context.required_class_target_for_authority_evidence(
                self.target_evidence(finding, authority_location)
            )
        except (CodemodOperationPreflightError, ValueError) as error:
            return self.stopped_evaluation(error)
        refusals: list[str] = []
        needs: list[NeededInput] = []
        for descent_type in descent_types:
            operation = descent_type(
                target=SourceRewriteTarget(target_id=target.target_id),
                rationale="",
            )
            try:
                operation.synthesis_proof(context.execution_snapshot())
            except (CodemodOperationPreflightError, ValueError) as error:
                refusals.append(f"{descent_type.operation_key()}: {error}")
                needs.extend(NeedsInput.needs_of(error))
                continue
            return self.executable_evaluation(
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{descent_type.operation_key()}",
                    reason=self.recipe_reason,
                )
                .with_authority_claim(AstTargetAuthorityClaim.from_target(authority))
                .with_operation(operation)
            )
        typed_needs = tuple(need for need in needs if need is not NeededInput.UNTYPED)
        return self.rejected_evaluation("; ".join(refusals), typed_needs or tuple(needs))


class TypedMirrorFindingRecipeSynthesizer(
    DescentFindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Behavior keyed by a family's own classes descends onto those classes."""

    descent_types = (TypedMirror,)
    recipe_reason = (
        "Move behavior from the external type-keyed projection onto "
        "the nominal hierarchy that already owns its dispatch."
    )

    def target_evidence(
        self, finding: RefactorFinding, authority: SourceLocation
    ) -> SourceLocation:
        """The projection root the finding's first evidence names."""

        if not finding.evidence:
            raise ValueError("typed_mirror finding lacks projection-root evidence")
        return finding.evidence[0]


class KeyedMirrorFindingRecipeSynthesizer(
    DescentFindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """An enum keying one map onto a family is the family restated: delete it."""

    descent_types = (KeyedMirror,)
    recipe_reason = (
        "Delete the enum and its map; the class family they restate answers "
        "every lookup and reverse query."
    )


class CasesFindingRecipeSynthesizer(
    DescentFindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """An enum branched on outside itself becomes a class family.

    Held by one class and data only, it folds into that holder's family; an
    enum that declares behaviour becomes the family itself.
    """

    recipe_reason = (
        "Members become subclasses and each branch on them becomes one "
        "override per class it decides."
    )

    def resolved_descent_types(self) -> tuple[type[Descent], ...]:
        return Cases.leaf_operations()


class SourceDesignLeadRecipeSynthesizer(
    FindingRecipeSynthesizer,
    DomainDesignSourceChangeConcept,
):
    """Classify open domain-design and boundary leads as needing source changes."""

    source_change_reason: ClassVar[str] = (
        "this finding requires a domain-level source design change before mechanical refactoring"
    )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        del finding, context
        return self.rejected_evaluation(
            self.source_change_reason,
            (NeededInput.SOURCE_CHANGE,),
        )


class SemanticMirrorFindingRecipeEvaluator(DelegatedRecipeDeclaration):
    """Evaluate a declared semantic-mirror finding through its metric contract."""

    @classmethod
    def possible_declaration_types(
        cls,
        finding: RefactorFinding,
    ) -> tuple[type[object], ...] | None:
        strategy = SemanticMirrorFindingRecipeStrategy.strategy_for(finding.metrics)
        if strategy is None:
            return (cls,)
        return strategy.possible_declaration_types()

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        strategy = SemanticMirrorFindingRecipeStrategy.strategy_for(finding.metrics)
        if strategy is None:
            return ()
        return strategy.action_keys_for_finding(finding)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        strategy = SemanticMirrorFindingRecipeStrategy.strategy_for(finding.metrics)
        if strategy is None:
            return self.rejected_evaluation(
                "semantic mirror metrics have no registered recipe strategy",
                (NeededInput.OPERATION,),
            )
        return strategy.evaluate_mirror_recipe(finding, context)


class SingleEvidenceSiteFindingRecipeSynthesizer(FindingRecipeSynthesizer):
    """Synthesizer keyed and evaluated from `finding.evidence[0]`."""

    missing_context_reason: ClassVar[str] = (
        "this refactor requires source context and a primary evidence location"
    )

    def action_keys_for_finding(
        self, finding: RefactorFinding
    ) -> tuple[FindingRecipeActionKey, ...]:
        if not finding.evidence:
            return ()
        site = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding, ((site.file_path, site.symbol),)
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                self.missing_context_reason,
                (NeededInput.PROOF,),
            )
        try:
            recipe = self._recipe_for_evidence_site(
                finding,
                finding.evidence[0],
                context.execution_snapshot(),
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    @abstractmethod
    def _recipe_for_evidence_site(
        self,
        finding: RefactorFinding,
        site: SourceLocation,
        snapshot: CodemodSourceSnapshot,
    ) -> RefactorRecipe:
        raise NotImplementedError


@cache
def _cached_declarations_for_concept(
    synthesizer_type: type[FindingRecipeSynthesizer],
    concept_type: type[RefactorConcept],
    registered_detectors: tuple[type[IssueDetector], ...],
) -> tuple[type[IssueDetector], ...]:
    return tuple(
        detector_type
        for detector_type in registered_detectors
        if issubclass(detector_type, synthesizer_type)
        and issubclass(detector_type, concept_type)
    )


@cache
def _cached_detector_ids_for_concept(
    synthesizer_type: type[FindingRecipeSynthesizer],
    concept_type: type[RefactorConcept],
    registered_detectors: tuple[type[IssueDetector], ...],
) -> frozenset[str]:
    return frozenset(
        detector_id
        for detector_type in _cached_declarations_for_concept(
            synthesizer_type,
            concept_type,
            registered_detectors,
        )
        for detector_id in (detector_type.effective_detector_id(),)
        if detector_id is not None
    )
