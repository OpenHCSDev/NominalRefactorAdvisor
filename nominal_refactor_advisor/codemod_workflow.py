"""Reusable closed-loop workflows for executable codemod DSL plans."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, deque
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import StrEnum
import fcntl
from functools import cached_property
import gc
import os
from pathlib import Path
import pickle
import selectors
import signal
import sys
import time
import traceback
from typing import ClassVar, Generic, Self, TextIO, TypeVar, cast

from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.worker_plan import DetectorAnalysisWorkerPlan
from nominal_refactor_advisor.cache_paths import default_parse_cache_dir
from nominal_refactor_advisor.analysis import (
    EvidenceLocalFindingReuseAuthority,
    EvidenceLocalPartialDetectorSelection,
    SemanticDescentGraphAnalysisSource,
    SortedFindingsAuthority,
    _prewarm_compact_families,
    analyze_detector_types,
    analyze_modules,
    analyze_modules_with_cache,
    default_detector_types_for_analysis,
    prewarm_compact_families_and_analyze_per_module,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSourceProjection,
    collect_family_items,
    parse_python_module_roots,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
    build_compact_class_family_index,
    register_base_modules_for_class_digests,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeClassPlan,
    FindingRecipeClassPlanReport,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.codemod_architecture_guards import (
    ArchitectureGuardReport,
    ArchitectureGuardSuite,
)
from nominal_refactor_advisor.codemod_semantics import FindingRecipeSynthesisStatus
from nominal_refactor_advisor.codemod_source_edits import FileText, TextFileRewrite
from nominal_refactor_advisor.codemod_runtime import (
    CodemodAfterSnapshotProjection,
    CodemodPlanDocument,
    CodemodPlanDocumentSimulation,
    CodemodPlanSequence,
    CodemodPlanSequenceContinuationReport,
    CodemodSimulationReport,
    CodemodSourceSnapshot,
    FindingRecipeFrontierBudget,
    FindingRecipePlan,
    FindingRecipeSetAssessment,
    FindingRecipeSynthesisRecord,
    FindingRecipeSynthesisReport,
    FindingRecipeTrajectoryBranch,
    FindingRecipeTrajectoryFrontier,
    FindingRecipeTrajectoryObstacle,
    apply_codemod_simulation,
)
from nominal_refactor_advisor.detectors._base import (
    CompactModuleProjectionDetectorMixin,
    CompactMultiModuleProjectionDetectorMixin,
    DetectorCacheGranularity,
    DetectorConfig,
    IssueDetector,
    SemanticDescentGraphIssueDetector,
)
from nominal_refactor_advisor.owner_picks import OwnerPickReport, OwnerPicks
from nominal_refactor_advisor.json_reports import (
    DataclassJsonReport,
    JsonReportAliasProperty,
    json_report_alias,
    json_report_cached_property,
    json_report_field,
    json_report_property,
)
from nominal_refactor_advisor.models import FindingObligationClass, RefactorFinding
from nominal_refactor_advisor.source_index import SourceIndex
from nominal_refactor_advisor.refactor_concepts import RefactorConcept
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.stage_proof import TrajectoryScans
from nominal_refactor_advisor.type_checker_session import SourceTexts, TypeCheckerSession


IdentityT = TypeVar("IdentityT", bound=Hashable)


class CodemodWorkflowStopReason(StrEnum):
    """Terminal state for staged codemod workflows."""

    def __new__(cls, value: str, completed: bool) -> CodemodWorkflowStopReason:
        member = str.__new__(cls, value)
        member._value_ = value
        member._completed = completed
        return member

    ACHIEVED = ("achieved", True)
    PARTIALLY_ACHIEVED = ("partially_achieved", True)
    PROVED_PREFIX = ("proved_prefix", True)
    ARCHITECTURE_GUARD_FAILED = ("architecture_guard_failed", False)
    UNPROVED_TRAJECTORY = ("unproved_trajectory", False)
    NO_PROVED_TRAJECTORY = ("no_proved_trajectory", False)

    @property
    def completed(self) -> bool:
        return self._completed


class CodemodRefactorTrajectoryStatus(StrEnum):
    """Proof status for exhaustive reachable-state exploration."""

    PROVED = (
        "proved",
        CodemodWorkflowStopReason.ACHIEVED,
        True,
        lambda proof: not proof.obstacles and len(proof.terminals) == 1,
    )
    PARTIALLY_PROVED = (
        "partially_proved",
        CodemodWorkflowStopReason.PARTIALLY_ACHIEVED,
        True,
        lambda proof: not proof.obstacles
        and not proof.terminals
        and len(proof.best_partial_terminals) == 1,
    )
    NO_TERMINAL_STATE = (
        "no_terminal_state",
        CodemodWorkflowStopReason.NO_PROVED_TRAJECTORY,
        False,
        lambda proof: not proof.obstacles
        and not proof.terminals
        and not proof.partial_terminals,
    )
    AMBIGUOUS_TERMINAL_STATES = (
        "ambiguous_terminal_states",
        CodemodWorkflowStopReason.UNPROVED_TRAJECTORY,
        False,
        lambda proof: not proof.obstacles
        and (
            len(proof.terminals) > 1
            or (
                not proof.terminals
                and len(proof.best_partial_terminals) > 1
            )
        ),
    )
    PREFIX_PROVED = (
        "prefix_proved",
        CodemodWorkflowStopReason.PROVED_PREFIX,
        True,
        lambda proof: proof.landable_prefix,
    )
    INCOMPLETE = (
        "incomplete",
        CodemodWorkflowStopReason.UNPROVED_TRAJECTORY,
        False,
        lambda proof: bool(proof.obstacles) and not proof.landable_prefix,
    )

    def __new__(
        cls,
        value: str,
        stop_reason: CodemodWorkflowStopReason,
        proved: bool,
        matcher: Callable[[CodemodRefactorTrajectoryProof], bool],
    ) -> CodemodRefactorTrajectoryStatus:
        member = str.__new__(cls, value)
        member._value_ = value
        member._stop_reason = stop_reason
        member._proved = proved
        member._matcher = matcher
        return member

    @property
    def stop_reason(self) -> CodemodWorkflowStopReason:
        return self._stop_reason

    @property
    def proved(self) -> bool:
        return self._proved

    def matches(self, proof: CodemodRefactorTrajectoryProof) -> bool:
        return self._matcher(proof)

    @classmethod
    def from_proof(
        cls,
        proof: CodemodRefactorTrajectoryProof,
    ) -> CodemodRefactorTrajectoryStatus:
        matching_statuses = frozenset(status for status in cls if status.matches(proof))
        if len(matching_statuses) != 1:
            raise TypeError(
                "trajectory proof must match exactly one status; matched "
                f"{tuple(sorted(status.value for status in matching_statuses))!r}"
            )
        return next(iter(matching_statuses))


class CodemodRefactorTrajectoryObstacleKind(StrEnum):
    """Typed source of incomplete reachable-state coverage."""

    RECIPE_FRONTIER = "recipe_frontier"
    DEPTH_BUDGET = "depth_budget"
    STATE_BUDGET = "state_budget"


@dataclass(frozen=True)
class CodemodRefactorTrajectoryBudget(DataclassJsonReport):
    """Single proof-search budget shared by frontier and graph exploration."""

    max_depth: int = 8
    max_states: int = 512
    recipe_frontier: FindingRecipeFrontierBudget = field(
        default_factory=FindingRecipeFrontierBudget
    )

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError("trajectory depth budget must be at least 1")
        if self.max_states < 1:
            raise ValueError("trajectory state budget must be at least 1")

class CodemodProjectedScanMode(StrEnum):
    """Completeness contract for a projected post-codemod scan."""

    EXACT = ("exact", True)
    EVIDENCE_LOCAL_PARTIAL = ("evidence_local_partial", False)
    TARGET_DETECTOR_PARTIAL = ("target_detector_partial", False)

    def __new__(cls, value: str, exact: bool) -> CodemodProjectedScanMode:
        member = str.__new__(cls, value)
        member._value_ = value
        member._exact = exact
        return member

    @property
    def exact(self) -> bool:
        return self._exact


class CodemodFindingClassStatus(StrEnum):
    """Projected status for one semantic class of advisor findings."""

    def __new__(
        cls,
        value: str,
        matcher: Callable[[CodemodFindingClassChange], bool] | None,
    ) -> CodemodFindingClassStatus:
        member = str.__new__(cls, value)
        member._value_ = value
        member._matcher = matcher
        return member

    ELIMINATED = (
        "eliminated",
        lambda change: bool(change.before_ids) and not change.after_ids,
    )
    MOVED = (
        "moved",
        lambda change: (
            bool(change.moved_ids)
            and not change.removed_ids
            and not change.added_ids
            and not change.expected_removed_finding_ids
        ),
    )
    """The same obligations, by stable id, with some evidence elsewhere."""
    REPLACED = (
        "replaced",
        lambda change: (
            bool(change.before_ids)
            and bool(change.after_ids)
            and change.before_count == change.after_count
            and bool(change.removed_ids or change.added_ids)
        ),
    )
    """As many obligations of the class, but some are other obligations: the
    smell left one subject and appeared at another."""
    EXPANDED = (
        "expanded",
        lambda change: (
            bool(change.before_ids)
            and change.after_count > change.before_count
        ),
    )
    PARTIALLY_ELIMINATED = (
        "partially_eliminated",
        lambda change: (
            bool(change.after_ids)
            and change.after_count < change.before_count
        ),
    )
    PERSISTED = (
        "persisted",
        lambda change: (
            bool(change.before_ids)
            and change.before_count == change.after_count
            and not change.removed_ids
            and bool(change.expected_removed_finding_ids)
        ),
    )
    INTRODUCED = (
        "introduced",
        lambda change: not change.before_ids and bool(change.after_ids),
    )
    UNCHANGED = ("unchanged", None)

    def matches(self, change: CodemodFindingClassChange) -> bool:
        return self._matcher is not None and self._matcher(change)

    @classmethod
    def from_change(
        cls,
        change: CodemodFindingClassChange,
    ) -> CodemodFindingClassStatus:
        matching_statuses = frozenset(
            status for status in cls if status.matches(change)
        )
        if len(matching_statuses) > 1:
            raise TypeError(
                "finding-class transition matches multiple statuses: "
                f"{tuple(sorted(status.value for status in matching_statuses))!r}"
            )
        return next(iter(matching_statuses), cls.UNCHANGED)

    @classmethod
    def counts(
        cls,
        changes: tuple[CodemodFindingClassChange, ...],
    ) -> dict[CodemodFindingClassStatus, int]:
        change_counts = Counter(change.status for change in changes)
        return {
            status: change_counts[status]
            for status in cls
            if change_counts[status]
        }


@dataclass(frozen=True)
class CodemodIdentityTransition(Generic[IdentityT]):
    """Before/after transition algebra shared by nominal identity roles."""

    before_ids: tuple[IdentityT, ...]
    after_ids: tuple[IdentityT, ...]

    def with_after_ids(
        self,
        after_ids: Iterable[IdentityT],
    ) -> Self:
        """Project the same before-state onto one newly observed after-state."""

        return replace(self, after_ids=tuple(after_ids))

    @property
    def removed_ids(self) -> tuple[IdentityT, ...]:
        after_ids = frozenset(self.after_ids)
        return tuple(item for item in self.before_ids if item not in after_ids)

    @property
    def added_ids(self) -> tuple[IdentityT, ...]:
        before_ids = frozenset(self.before_ids)
        return tuple(item for item in self.after_ids if item not in before_ids)

    @property
    def surviving_ids(self) -> tuple[IdentityT, ...]:
        after_ids = frozenset(self.after_ids)
        return tuple(item for item in self.before_ids if item in after_ids)

    @property
    def before_count(self) -> int:
        return len(self.before_ids)

    @property
    def after_count(self) -> int:
        return len(self.after_ids)

    @property
    def removed_count(self) -> int:
        return len(self.removed_ids)

    @property
    def added_count(self) -> int:
        return len(self.added_ids)


@dataclass(frozen=True)
class CodemodFindingIdTransition(CodemodIdentityTransition[str]):
    """Finding identity transition independent of any report vocabulary."""

    @classmethod
    def from_findings(
        cls,
        before_findings: Iterable[RefactorFinding],
        after_findings: Iterable[RefactorFinding],
    ) -> Self:
        """Project finding declarations onto their stable identity transition."""

        return cls(
            before_ids=tuple(finding.stable_id for finding in before_findings),
            after_ids=tuple(finding.stable_id for finding in after_findings),
        )


@dataclass(frozen=True)
class CodemodDetectorIdTransition(
    CodemodIdentityTransition[str],
    DataclassJsonReport,
):
    """Detector provenance before and after one semantic obligation transition."""

    before_ids: tuple[str, ...] = json_report_field(included=False)
    after_ids: tuple[str, ...] = json_report_field(included=False)

    before_detector_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("before_ids")
    )
    after_detector_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("after_ids")
    )
    removed_detector_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("removed_ids")
    )
    added_detector_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("added_ids")
    )

    @classmethod
    def from_findings(
        cls,
        before_findings: Iterable[RefactorFinding],
        after_findings: Iterable[RefactorFinding],
    ) -> Self:
        return cls(
            before_ids=tuple(
                dict.fromkeys(finding.detector_id for finding in before_findings)
            ),
            after_ids=tuple(
                dict.fromkeys(finding.detector_id for finding in after_findings)
            ),
        )


@dataclass(frozen=True)
class CodemodFindingDelta(CodemodFindingIdTransition, DataclassJsonReport):
    """Before/after finding transition for one codemod batch."""

    before_ids: tuple[str, ...] = json_report_field(included=False)
    after_ids: tuple[str, ...] = json_report_field(included=False)
    expected_removed_finding_ids: tuple[str, ...] = field(
        default=(),
        kw_only=True,
    )

    before_finding_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("before_ids")
    )
    after_finding_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("after_ids")
    )
    removed_finding_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("removed_ids")
    )
    added_finding_ids: ClassVar[JsonReportAliasProperty[tuple[str, ...]]] = (
        json_report_alias("added_ids")
    )
    before_finding_count: ClassVar[JsonReportAliasProperty[int]] = json_report_alias(
        "before_count"
    )
    after_finding_count: ClassVar[JsonReportAliasProperty[int]] = json_report_alias(
        "after_count"
    )
    removed_finding_count: ClassVar[JsonReportAliasProperty[int]] = json_report_alias(
        "removed_count"
    )
    added_finding_count: ClassVar[JsonReportAliasProperty[int]] = json_report_alias(
        "added_count"
    )

    def __post_init__(self) -> None:
        before_ids = frozenset(self.before_ids)
        unknown_expected_ids = tuple(
            finding_id
            for finding_id in self.expected_removed_finding_ids
            if finding_id not in before_ids
        )
        if unknown_expected_ids:
            raise ValueError(
                "expected removals must belong to the before-state: "
                f"{unknown_expected_ids!r}"
            )

    @classmethod
    def from_findings(
        cls,
        before_findings: Iterable[RefactorFinding],
        after_findings: Iterable[RefactorFinding],
        *,
        expected_removed_finding_ids: tuple[str, ...] = (),
    ) -> Self:
        transition = CodemodFindingIdTransition.from_findings(
            before_findings,
            after_findings,
        )
        return cls(
            before_ids=transition.before_ids,
            after_ids=transition.after_ids,
            expected_removed_finding_ids=expected_removed_finding_ids,
        )

    @json_report_property()
    def expected_removed_finding_count(self) -> int:
        return len(self.expected_removed_finding_ids)

    @json_report_property()
    def confirmed_expected_removed_finding_ids(self) -> tuple[str, ...]:
        removed_ids = frozenset(self.removed_ids)
        return tuple(
            finding_id
            for finding_id in self.expected_removed_finding_ids
            if finding_id in removed_ids
        )

    @json_report_property()
    def surviving_expected_removed_finding_ids(self) -> tuple[str, ...]:
        after_ids = frozenset(self.after_ids)
        return tuple(
            finding_id
            for finding_id in self.expected_removed_finding_ids
            if finding_id in after_ids
        )

    @json_report_property()
    def confirmed_expected_removed_finding_count(self) -> int:
        return len(self.confirmed_expected_removed_finding_ids)

    @json_report_property()
    def surviving_expected_removed_finding_count(self) -> int:
        return len(self.surviving_expected_removed_finding_ids)

    @json_report_property()
    def fulfilled_expected_removals(self) -> bool:
        return self.surviving_expected_removed_finding_count == 0


@dataclass(frozen=True)
class CodemodFindingClassChange(CodemodFindingDelta):
    """Before/after membership for one semantic finding class."""

    obligation_class: FindingObligationClass
    detector_ids: CodemodDetectorIdTransition = json_report_field(
        field_name="detector_transition"
    )
    moved_ids: tuple[str, ...] = field(default=(), kw_only=True)
    """Stable ids present before and after whose evidence changed."""

    @classmethod
    def from_findings(
        cls,
        obligation_class: FindingObligationClass,
        before_findings: tuple[RefactorFinding, ...],
        after_findings: tuple[RefactorFinding, ...],
        *,
        expected_removed_finding_ids: tuple[str, ...] = (),
    ) -> CodemodFindingClassChange:
        transition = CodemodFindingIdTransition.from_findings(
            before_findings,
            after_findings,
        )
        evidence_before = {finding.stable_id: finding.evidence for finding in before_findings}
        return cls(
            before_ids=transition.before_ids,
            after_ids=transition.after_ids,
            expected_removed_finding_ids=expected_removed_finding_ids,
            moved_ids=tuple(
                finding.stable_id
                for finding in after_findings
                if finding.stable_id in evidence_before
                and evidence_before[finding.stable_id] != finding.evidence
            ),
            obligation_class=obligation_class,
            detector_ids=CodemodDetectorIdTransition.from_findings(
                before_findings,
                after_findings,
            ),
        )

    @json_report_property()
    def status(self) -> CodemodFindingClassStatus:
        return CodemodFindingClassStatus.from_change(self)

    @json_report_property()
    def finding_count_increase(self) -> int:
        """Return newly introduced obligations in this semantic class."""

        return max(self.after_count - self.before_count, 0)


@dataclass(frozen=True)
class CodemodFindingClassDelta(DataclassJsonReport):
    """The before/after diff of finding stable ids, counted per obligation class.

    The stable id is the one finding identity: an id in both scans is the same
    obligation, moved when its evidence changed. The obligation class only
    groups ids so the no-increase gate counts per class.
    """

    changes: tuple[CodemodFindingClassChange, ...]

    @classmethod
    def from_findings(
        cls,
        before_findings: tuple[RefactorFinding, ...],
        after_findings: tuple[RefactorFinding, ...],
        *,
        expected_removed_finding_ids: tuple[str, ...] = (),
    ) -> CodemodFindingClassDelta:
        expected_ids = frozenset(expected_removed_finding_ids)
        before_findings_by_class = cls.group_findings(before_findings)
        after_findings_by_class = cls.group_findings(after_findings)
        changes = []
        for obligation_class in sorted(
            set(before_findings_by_class) | set(after_findings_by_class)
        ):
            before_class_findings = before_findings_by_class.get(obligation_class, ())
            after_class_findings = after_findings_by_class.get(obligation_class, ())
            changes.append(
                CodemodFindingClassChange.from_findings(
                    obligation_class,
                    before_class_findings,
                    after_class_findings,
                    expected_removed_finding_ids=tuple(
                        finding.stable_id
                        for finding in before_class_findings
                        if finding.stable_id in expected_ids
                    ),
                )
            )
        return cls(changes=tuple(changes))

    @staticmethod
    def group_findings(
        findings: tuple[RefactorFinding, ...],
    ) -> dict[FindingObligationClass, tuple[RefactorFinding, ...]]:
        grouped_findings: dict[FindingObligationClass, list[RefactorFinding]] = {}
        for finding in findings:
            obligation_class = IssueDetector.required_relation_for_finding(finding)
            grouped_findings.setdefault(obligation_class, []).append(finding)
        return {
            obligation_class: tuple(class_findings)
            for obligation_class, class_findings in grouped_findings.items()
        }

    @json_report_property(field_name="class_change_count")
    def change_count(self) -> int:
        return len(self.changes)

    @json_report_property()
    def moved_class_count(self) -> int:
        return self.count_status(CodemodFindingClassStatus.MOVED)

    @json_report_property()
    def replaced_class_count(self) -> int:
        return self.count_status(CodemodFindingClassStatus.REPLACED)

    @json_report_property()
    def moved_finding_ids(self) -> tuple[str, ...]:
        """Obligations that kept their stable id while their evidence moved."""

        return tuple(finding_id for change in self.changes for finding_id in change.moved_ids)

    @json_report_property()
    def eliminated_class_count(self) -> int:
        return self.count_status(CodemodFindingClassStatus.ELIMINATED)

    @property
    def increased_changes(self) -> tuple[CodemodFindingClassChange, ...]:
        """Return semantic classes whose finding obligations increased."""

        return tuple(
            change for change in self.changes if change.finding_count_increase > 0
        )

    @json_report_property()
    def finding_count_increase(self) -> int:
        return sum(change.finding_count_increase for change in self.increased_changes)

    def count_status(self, status: CodemodFindingClassStatus) -> int:
        return sum(1 for change in self.changes if change.status is status)

    @json_report_property()
    def status_counts(self) -> dict[CodemodFindingClassStatus, int]:
        return CodemodFindingClassStatus.counts(self.changes)

    @property
    def surviving_finding_ids(self) -> frozenset[str]:
        return frozenset(
            finding_id
            for change in self.changes
            for finding_id in change.after_ids
        )

    def fulfills_expected_removals(
        self,
        expected_removed_finding_ids: Iterable[str],
    ) -> bool:
        return self.surviving_finding_ids.isdisjoint(expected_removed_finding_ids)

    def changes_for_before_ids(
        self,
        finding_ids: tuple[str, ...],
    ) -> tuple[CodemodFindingClassChange, ...]:
        selected_ids = frozenset(finding_ids)
        return tuple(
            change
            for change in self.changes
            if selected_ids.intersection(change.before_ids)
        )


@dataclass(frozen=True)
class CodemodRefactorGoalProgress(
    CodemodFindingIdTransition,
    DataclassJsonReport,
):
    """Before/after target-finding progress for one goal stage."""

    before_ids: tuple[str, ...] = json_report_field(included=False)
    after_ids: tuple[str, ...] = json_report_field(included=False)

    before_target_finding_ids: ClassVar[
        JsonReportAliasProperty[tuple[str, ...]]
    ] = json_report_alias("before_ids")
    after_target_finding_ids: ClassVar[
        JsonReportAliasProperty[tuple[str, ...]]
    ] = json_report_alias("after_ids")
    removed_target_finding_ids: ClassVar[
        JsonReportAliasProperty[tuple[str, ...]]
    ] = json_report_alias("removed_ids")
    surviving_target_finding_ids: ClassVar[
        JsonReportAliasProperty[tuple[str, ...]]
    ] = json_report_alias("surviving_ids")
    removed_target_finding_count: ClassVar[JsonReportAliasProperty[int]] = (
        json_report_alias("removed_count")
    )
    surviving_target_finding_count: ClassVar[JsonReportAliasProperty[int]] = (
        json_report_alias("after_count")
    )

    @json_report_property()
    def achieved(self) -> bool:
        return not self.after_ids

    @json_report_property()
    def made_progress(self) -> bool:
        return self.removed_count > 0


@dataclass(frozen=True)
class CodemodRefactorGoalStage(DataclassJsonReport):
    """One simulated or applied staged plan toward a refactor goal."""

    class_plan_report: FindingRecipeClassPlanReport
    simulation: CodemodPlanDocumentSimulation
    progress: CodemodRefactorGoalProgress
    applied: bool = False

    @json_report_property()
    def finding_delta(self) -> CodemodFindingDelta:
        return CodemodFindingDelta(
            before_ids=self.progress.before_ids,
            after_ids=self.progress.after_ids,
            expected_removed_finding_ids=self.expected_removed_finding_ids,
        )

    @property
    def expected_removed_finding_ids(self) -> tuple[str, ...]:
        return self.class_plan_report.finding_plan.expected_removed_finding_ids

    @property
    def rewrite_count(self) -> int:
        return self.simulation.simulation.applied_rewrite_count

    def with_applied_target_findings(
        self,
        findings: Iterable[RefactorFinding],
    ) -> CodemodRefactorGoalStage:
        """Record the exact post-commit target state on the final stage."""

        after_ids = tuple(finding.stable_id for finding in findings)
        return replace(
            self,
            progress=self.progress.with_after_ids(after_ids),
            applied=True,
        )

class StopCause(ABC):
    """A record that explains why a run stopped short of a proof."""

    @property
    @abstractmethod
    def causes(self) -> tuple[str, ...]:
        """What a reader of the stop needs to act on."""


@dataclass(frozen=True)
class CodemodRefactorTrajectoryObstacle(DataclassJsonReport, StopCause):
    """Nominal proof obstacle for one unexhausted exact source state."""

    kind: ClassVar[CodemodRefactorTrajectoryObstacleKind]
    source_state_id: str
    depth: int

    @json_report_property()
    @abstractmethod
    def reason(self) -> str:
        raise NotImplementedError

    @json_report_property(field_name="kind")
    def report_kind(self) -> CodemodRefactorTrajectoryObstacleKind:
        return self.kind

    @property
    def causes(self) -> tuple[str, ...]:
        """What a reader of the stop needs to act on: the obstacle's own reason."""

        return (self.reason,)

    def markdown_lines(self) -> tuple[str, ...]:
        return (
            "   - Trajectory obstacle: "
            f"{self.kind.value} at depth {self.depth}: {self.reason}",
        )


@dataclass(frozen=True)
class CodemodRefactorRecipeFrontierObstacle(CodemodRefactorTrajectoryObstacle):
    """Preserve typed current-state frontier evidence that failed closed."""

    kind = CodemodRefactorTrajectoryObstacleKind.RECIPE_FRONTIER
    recipe_obstacles: tuple[FindingRecipeTrajectoryObstacle, ...]

    @property
    def reason(self) -> str:
        return "the current-state recipe frontier is incomplete"

    @property
    def causes(self) -> tuple[str, ...]:
        """"Incomplete" names no cause: the stopped recipes' reasons and needs do."""

        return tuple(dict.fromkeys(obstacle.reason for obstacle in self.recipe_obstacles)) or (
            self.reason,
        )

    def markdown_lines(self) -> tuple[str, ...]:
        return (
            *super().markdown_lines(),
            *(
                "     - "
                f"{obstacle.kind.value} [{', '.join(obstacle.finding_ids)}]: "
                f"{obstacle.reason}"
                for obstacle in self.recipe_obstacles
            ),
        )


@dataclass(frozen=True)
class CodemodRefactorDepthBudgetObstacle(CodemodRefactorTrajectoryObstacle):
    """Record a reachable state beyond the declared proof depth."""

    kind = CodemodRefactorTrajectoryObstacleKind.DEPTH_BUDGET
    max_depth: int

    @property
    def reason(self) -> str:
        return (
            f"reachable transitions exceed the declared depth limit of {self.max_depth}"
        )

@dataclass(frozen=True)
class CodemodRefactorStateBudgetObstacle(CodemodRefactorTrajectoryObstacle):
    """Record a reachable state beyond the declared graph-size proof budget."""

    kind = CodemodRefactorTrajectoryObstacleKind.STATE_BUDGET
    max_states: int

    @property
    def reason(self) -> str:
        return f"reachable source states exceed the declared limit of {self.max_states}"

@dataclass(frozen=True)
class CodemodRefactorTrajectoryState:
    """One exact in-memory source state and the path that first reached it."""

    scan: CodemodWorkflowScan = field(compare=False, repr=False)
    stages: tuple[CodemodRefactorGoalStage, ...] = ()

    @property
    def source_state_id(self) -> str:
        return self.scan.source_state_id

    @property
    def depth(self) -> int:
        return len(self.stages)


@dataclass(frozen=True)
class CodemodRefactorGuardEvaluatedTerminal(DataclassJsonReport):
    """Shared state projection for terminals evaluated by architecture guards."""

    state: CodemodRefactorTrajectoryState = json_report_field(
        included=False,
        compare=False,
        repr=False,
    )
    guard_report: ArchitectureGuardReport

    @abstractmethod
    def __post_init__(self) -> None:
        """Validate the leaf's nominal guard outcome."""
        raise NotImplementedError

    @json_report_property()
    def source_state_id(self) -> str:
        return self.state.source_state_id

    @property
    def stages(self) -> tuple[CodemodRefactorGoalStage, ...]:
        return self.state.stages

    @json_report_property()
    def stage_count(self) -> int:
        return self.state.depth

    def markdown_lines(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class CodemodRefactorTrajectoryTerminal(CodemodRefactorGuardEvaluatedTerminal):
    """One exact goal state reached by a completely explored trajectory graph."""

    stop_reason: ClassVar[CodemodWorkflowStopReason] = CodemodWorkflowStopReason.ACHIEVED

    def __post_init__(self) -> None:
        if not self.guard_report.is_clean:
            raise ValueError("proved trajectory terminal requires clean guard evidence")


@dataclass(frozen=True)
class CodemodRefactorBudgetPrefix(CodemodRefactorGuardEvaluatedTerminal):
    """A state at the depth budget that still has moves left, settled clean.

    Its stages are proved and the exact scan, guards and finding classes
    agree, so they land as a plan; the targets it leaves are the next run's.
    """

    stop_reason: ClassVar[CodemodWorkflowStopReason] = (
        CodemodWorkflowStopReason.PROVED_PREFIX
    )
    remaining_target_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.guard_report.is_clean:
            raise ValueError("proved prefix requires clean guard evidence")
        if not self.state.stages:
            raise ValueError("proved prefix requires at least one stage")

    @json_report_property()
    def remaining_target_count(self) -> int:
        return len(self.remaining_target_ids)

    def markdown_lines(self) -> tuple[str, ...]:
        return (
            f"   - Proved prefix: {self.stage_count} stages land; "
            f"{self.remaining_target_count} targets left for the next run",
        )


@dataclass(frozen=True)
class CodemodExactSettlement:
    """A state's exact scan and guards, and why it cannot settle ("" when it can)."""

    scan: CodemodWorkflowScan
    guard_report: ArchitectureGuardReport
    rejection: str


@dataclass(frozen=True)
class CodemodRefactorRemainingTargets(DataclassJsonReport):
    """Target findings a partial terminal leaves, for one synthesis outcome and reason."""

    status: FindingRecipeSynthesisStatus
    reason: str
    needs: tuple[NeededInput, ...]
    finding_ids: tuple[str, ...]

    @json_report_property()
    def finding_count(self) -> int:
        return len(self.finding_ids)

    @classmethod
    def grouped(
        cls,
        target_findings: Iterable[RefactorFinding],
        records: Iterable[FindingRecipeSynthesisRecord],
    ) -> tuple[CodemodRefactorRemainingTargets, ...]:
        """Every remaining target under why no recipe removes it, largest group first.

        A target with no synthesis record, or one still executable, stops the
        grouping: a partial terminal reports every target it leaves and why.
        """

        records_by_id = {record.finding_id: record for record in records}
        target_records = []
        for finding in target_findings:
            record = records_by_id.get(finding.stable_id)
            if record is None:
                raise ValueError(f"target {finding.stable_id} has no synthesis record")
            if record.status is FindingRecipeSynthesisStatus.EXECUTABLE_CANDIDATE:
                raise ValueError(f"target {finding.stable_id} is still executable")
            target_records.append(record)
        return cls.of_records(target_records)

    @classmethod
    def of_records(
        cls,
        records: Iterable[FindingRecipeSynthesisRecord],
    ) -> tuple[CodemodRefactorRemainingTargets, ...]:
        """The records' targets under each synthesis outcome and reason, largest group first."""

        groups: dict[
            tuple[FindingRecipeSynthesisStatus, str, tuple[NeededInput, ...]], list[str]
        ] = {}
        for record in records:
            groups.setdefault((record.status, record.reason, record.needs), []).append(
                record.finding_id
            )
        return tuple(
            cls(status, reason, needs, tuple(sorted(finding_ids)))
            for (status, reason, needs), finding_ids in sorted(
                groups.items(), key=lambda item: (-len(item[1]), item[0][1])
            )
        )


@dataclass(frozen=True)
class CodemodRefactorPartialTerminal(CodemodRefactorGuardEvaluatedTerminal):
    """A completely explored state the goal's recipes reached and cannot leave.

    Some stages ran, the exact scan confirms the remaining targets, the
    guards pass, no finding class grew, and every remaining target is
    rejected for a stated reason. A full terminal, when one is reachable,
    is always preferred.
    """

    stop_reason: ClassVar[CodemodWorkflowStopReason] = (
        CodemodWorkflowStopReason.PARTIALLY_ACHIEVED
    )
    remaining_targets: tuple[CodemodRefactorRemainingTargets, ...]

    def __post_init__(self) -> None:
        if not self.guard_report.is_clean:
            raise ValueError("partial terminal requires clean guard evidence")
        if not self.state.stages:
            raise ValueError("partial terminal requires at least one stage")
        if not self.remaining_targets:
            raise ValueError("a state with no remaining target is a full terminal")

    @json_report_property()
    def remaining_target_count(self) -> int:
        return sum(group.finding_count for group in self.remaining_targets)

    @property
    def remaining_target_ids(self) -> frozenset[str]:
        return frozenset(
            finding_id
            for group in self.remaining_targets
            for finding_id in group.finding_ids
        )

    @json_report_property()
    def reaching_stages(self) -> tuple[CodemodRefactorReachingStage, ...]:
        return tuple(CodemodRefactorReachingStage.of(stage) for stage in self.stages)

    def markdown_lines(self) -> tuple[str, ...]:
        return (
            f"   - Unremoved targets: {self.remaining_target_count}, by reason:",
            *(
                f"     - {group.finding_count} {group.status.value}: {group.reason}"
                for group in self.remaining_targets
            ),
        )


@dataclass(frozen=True)
class CodemodRefactorGuardRejectedTerminal(CodemodRefactorGuardEvaluatedTerminal):
    """One target-free source state rejected by terminal architecture guards."""

    def __post_init__(self) -> None:
        if self.guard_report.is_clean:
            raise ValueError("guard-rejected terminal requires guard violations")


@dataclass(frozen=True)
class CodemodRefactorUnjustifiedDebtTerminal(DataclassJsonReport):
    """Target-free state that introduced an unproved finding obligation."""

    state: CodemodRefactorTrajectoryState = json_report_field(
        included=False,
        compare=False,
        repr=False,
    )
    finding_class_changes: tuple[CodemodFindingClassChange, ...]

    @json_report_property()
    def source_state_id(self) -> str:
        return self.state.source_state_id

    @json_report_property()
    def stage_count(self) -> int:
        return self.state.depth

    @json_report_property()
    def finding_count_increase(self) -> int:
        return sum(
            change.finding_count_increase for change in self.finding_class_changes
        )

@dataclass(frozen=True)
class CodemodRefactorReachingStage(DataclassJsonReport):
    """One stage on the path to a reported state: the recipes it ran and the
    findings it removed or added."""

    recipe_ids: tuple[str, ...]
    finding_delta: CodemodFindingDelta

    @classmethod
    def of(cls, stage: CodemodRefactorGoalStage) -> CodemodRefactorReachingStage:
        return cls(
            recipe_ids=tuple(
                recipe.recipe_id for recipe in stage.simulation.document.recipes
            ),
            finding_delta=stage.finding_delta,
        )


@dataclass(frozen=True)
class CodemodRefactorTrajectoryDeadEnd(DataclassJsonReport, StopCause):
    """One fully explored non-goal state with no executable transition."""

    state: CodemodRefactorTrajectoryState = json_report_field(
        included=False,
        compare=False,
        repr=False,
    )
    class_plan_report: FindingRecipeClassPlanReport = json_report_field(
        compare=False,
        repr=False,
    )
    partial_rejection: str = ""
    """Why a state that ran stages is not a partial terminal; empty at depth 0."""

    @json_report_property()
    def target_outcomes(self) -> tuple[CodemodRefactorRemainingTargets, ...]:
        """Each target this state planned, under why no stage it proposed leaves the state."""

        return CodemodRefactorRemainingTargets.of_records(
            self.class_plan_report.finding_plan.report.records
        )

    @property
    def causes(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    *((self.partial_rejection,) if self.partial_rejection else ()),
                    *(group.reason for group in self.target_outcomes),
                )
            )
        )

    def markdown_lines(self) -> tuple[str, ...]:
        return (
            f"   - Dead end at depth {self.depth}"
            + (f": {self.partial_rejection}" if self.partial_rejection else "")
            + ", targets by reason:",
            *(
                f"     - {group.finding_count} {group.status.value}: {group.reason}"
                for group in self.target_outcomes
            ),
        )

    @json_report_property()
    def source_state_id(self) -> str:
        return self.state.source_state_id

    @json_report_property()
    def depth(self) -> int:
        return self.state.depth

    @json_report_property()
    def reaching_stages(self) -> tuple[CodemodRefactorReachingStage, ...]:
        """The executed path here, so a finding a stage removed is never silently absent."""

        return tuple(CodemodRefactorReachingStage.of(stage) for stage in self.state.stages)


@dataclass(frozen=True)
class CodemodRefactorTrajectoryProof(DataclassJsonReport):
    """Complete reachable-state evidence with no local branch preference."""

    initial_source_state_id: str
    budget: CodemodRefactorTrajectoryBudget
    visited_state_count: int
    transition_count: int
    terminals: tuple[CodemodRefactorTrajectoryTerminal, ...] = ()
    guard_rejected_terminals: tuple[CodemodRefactorGuardRejectedTerminal, ...] = ()
    unjustified_debt_terminals: tuple[CodemodRefactorUnjustifiedDebtTerminal, ...] = ()
    dead_ends: tuple[CodemodRefactorTrajectoryDeadEnd, ...] = ()
    obstacles: tuple[CodemodRefactorTrajectoryObstacle, ...] = ()
    partial_terminals: tuple[CodemodRefactorPartialTerminal, ...] = ()
    budget_prefixes: tuple[CodemodRefactorBudgetPrefix, ...] = ()

    @property
    def landable_prefix(self) -> bool:
        """Only the depth budget stopped exploration, along one clean path."""

        return (
            bool(self.obstacles)
            and all(
                obstacle.kind is CodemodRefactorTrajectoryObstacleKind.DEPTH_BUDGET
                for obstacle in self.obstacles
            )
            and not self.terminals
            and not self.partial_terminals
            and len(self.budget_prefixes) == 1
        )

    @json_report_property()
    def status(self) -> CodemodRefactorTrajectoryStatus:
        return CodemodRefactorTrajectoryStatus.from_proof(self)

    @json_report_property()
    def terminal_count(self) -> int:
        return len(self.terminals)

    @json_report_property()
    def guard_rejected_terminal_count(self) -> int:
        return len(self.guard_rejected_terminals)

    @json_report_property()
    def unjustified_debt_terminal_count(self) -> int:
        return len(self.unjustified_debt_terminals)

    @json_report_property()
    def dead_end_count(self) -> int:
        return len(self.dead_ends)

    @json_report_property()
    def partial_terminal_count(self) -> int:
        return len(self.partial_terminals)

    @property
    def best_partial_terminals(self) -> tuple[CodemodRefactorPartialTerminal, ...]:
        """The partial terminals tied for leaving the fewest targets."""

        fewest = min(
            (terminal.remaining_target_count for terminal in self.partial_terminals),
            default=0,
        )
        return tuple(
            terminal
            for terminal in self.partial_terminals
            if terminal.remaining_target_count == fewest
        )

    @property
    def proved_terminal(
        self,
    ) -> (
        CodemodRefactorTrajectoryTerminal
        | CodemodRefactorPartialTerminal
        | CodemodRefactorBudgetPrefix
    ):
        if not self.status.proved:
            raise TypeError("trajectory proof has no unique proved terminal state")
        if self.landable_prefix:
            return self.budget_prefixes[0]
        if self.terminals:
            return next(iter(self.terminals))
        (best,) = self.best_partial_terminals
        return best

@dataclass(frozen=True)
class CodemodRefactorGoalReport(DataclassJsonReport):
    """Machine-readable result of a goal-directed staged codemod run."""

    stop_reason: CodemodWorkflowStopReason
    final_finding_count: int
    final_target_finding_ids: tuple[str, ...]
    final_finding_coverage: FindingCoverage
    migration_type: type[RefactorConcept] = json_report_field(included=False)
    stages: tuple[CodemodRefactorGoalStage, ...]
    trajectory_proof: CodemodRefactorTrajectoryProof
    owner_picks: OwnerPickReport | None = None
    """What became of each extract-mixin finding under the owner picks (#67)."""

    @json_report_property()
    def stage_count(self) -> int:
        return len(self.stages)

    @json_report_property()
    def total_rewrite_count(self) -> int:
        return sum(stage.rewrite_count for stage in self.stages)

    @json_report_property()
    def replay_sequence(self) -> CodemodPlanSequence:
        return CodemodPlanSequence(
            documents=tuple(
                stage.simulation.document
                for stage in self.stages
                if stage.simulation.document.has_recipes
            )
        )

    @property
    def proved_simulation(self) -> CodemodSimulationReport:
        """The plan's whole write set, composed from the stages' own proved
        simulations; the composition refuses a stage whose base revisions are
        not the previous stage's result."""

        return CodemodSimulationReport.from_sequential_reports(
            stage.simulation.simulation
            for stage in self.stages
            if stage.simulation.document.has_recipes
        )

    @json_report_property()
    def migration(self) -> str:
        return self.migration_type.concept_key()

    @json_report_property()
    def stop_causes(self) -> tuple[str, ...]:
        """Why the run stopped without a proof, named in the stop itself: each
        dead end's and obstacle's causes, once. A proved run has none."""

        proof = self.trajectory_proof
        if proof.status.proved:
            return ()
        stops: tuple[StopCause, ...] = (*proof.dead_ends, *proof.obstacles)
        return tuple(dict.fromkeys(cause for stop in stops for cause in stop.causes))

    def to_markdown(self) -> str:
        lines = [
            "Codemod refactor goal report:",
            f"   - Migration: {self.migration_type.concept_key()}",
            "   - Stop reason: "
            + "; ".join((self.stop_reason.value, *self.stop_causes)),
            f"   - Stages: {self.stage_count}",
            f"   - Rewrites: {self.total_rewrite_count}",
            "   - Final findings: "
            + self.final_finding_coverage.counted(self.final_finding_count),
            f"   - Remaining target findings: {len(self.final_target_finding_ids)}",
            f"   - Trajectory proof: {self.trajectory_proof.status.value}",
            (
                "   - Reachable graph: "
                f"states={self.trajectory_proof.visited_state_count}, "
                f"transitions={self.trajectory_proof.transition_count}, "
                f"terminals={len(self.trajectory_proof.terminals)}, "
                "guard_rejected_terminals="
                f"{len(self.trajectory_proof.guard_rejected_terminals)}, "
                "unjustified_debt_terminals="
                f"{len(self.trajectory_proof.unjustified_debt_terminals)}, "
                f"partial_terminals={len(self.trajectory_proof.partial_terminals)}, "
                f"budget_prefixes={len(self.trajectory_proof.budget_prefixes)}, "
                f"dead_ends={len(self.trajectory_proof.dead_ends)}, "
                f"obstacles={len(self.trajectory_proof.obstacles)}"
            ),
        ]
        for stage_number, stage in enumerate(self.stages, start=1):
            lines.append(
                "   - "
                f"Stage {stage_number}: "
                f"rewrites={stage.rewrite_count}, "
                f"removed_targets={stage.progress.removed_count}, "
                f"surviving_targets={len(stage.progress.surviving_ids)}, "
                f"applied={stage.applied}"
            )
        if self.trajectory_proof.status.proved:
            lines.extend(self.trajectory_proof.proved_terminal.markdown_lines())
        else:
            for dead_end in self.trajectory_proof.dead_ends:
                lines.extend(dead_end.markdown_lines())
        for obstacle in self.trajectory_proof.obstacles:
            lines.extend(obstacle.markdown_lines())
        return "\n".join(lines)

@dataclass(frozen=True)
class CodemodProjectedFindingReport(DataclassJsonReport):
    """Before/after advisor findings for one simulated codemod source state."""

    before_findings: tuple[RefactorFinding, ...] = json_report_field(included=False)
    after_scan: CodemodWorkflowScan = json_report_field(included=False)
    source_sequence: CodemodPlanSequence | None = json_report_field(
        included=False,
        default=None,
    )
    expected_removed_finding_ids: tuple[str, ...] = json_report_field(
        included=False,
        default=(),
    )
    include_source_index: bool = json_report_field(included=False, default=False)
    include_continuation: bool = json_report_field(included=False, default=False)

    @json_report_property()
    def scan_mode(self) -> CodemodProjectedScanMode:
        return self.after_scan.scan_mode

    @json_report_property()
    def before_finding_count(self) -> int:
        return len(self.before_findings)

    @json_report_property()
    def after_findings(self) -> tuple[RefactorFinding, ...]:
        return tuple(self.after_scan.findings)

    @json_report_property()
    def after_finding_count(self) -> int:
        return len(self.after_findings)

    @json_report_property(omit_none=True)
    def projected_source_index(self) -> SourceIndex | None:
        if self.include_source_index:
            return self.after_scan.source_index
        return None

    @json_report_cached_property()
    def finding_delta(self) -> CodemodFindingDelta:
        return CodemodFindingDelta.from_findings(
            self.before_findings,
            self.after_findings,
            expected_removed_finding_ids=self.expected_removed_finding_ids,
        )

    @json_report_cached_property()
    def finding_class_delta(self) -> CodemodFindingClassDelta:
        return CodemodFindingClassDelta.from_findings(
            self.before_findings,
            self.after_findings,
            expected_removed_finding_ids=self.expected_removed_finding_ids,
        )

    @cached_property
    def continuation_report(self) -> CodemodPlanSequenceContinuationReport:
        projected_snapshot = self.after_scan.source_snapshot
        after_findings = self.after_findings
        return CodemodPlanSequenceContinuationReport(
            sequence=self.source_sequence or CodemodPlanSequence(),
            source_index=projected_snapshot.source_index,
            findings=after_findings,
            plan=projected_snapshot.plan_from_findings(after_findings),
        )

    @json_report_property(omit_none=True)
    def projected_finding_recipe_plan(self) -> FindingRecipePlan | None:
        if self.include_continuation:
            return self.continuation_report.plan
        return None

    @json_report_property(omit_none=True)
    def projected_finding_continuation(
        self,
    ) -> CodemodPlanSequenceContinuationReport | None:
        if self.include_continuation:
            return self.continuation_report
        return None

    def class_plan_delta_report(
        self,
        class_plan_report: FindingRecipeClassPlanReport,
    ) -> CodemodClassPlanProjectedDeltaReport:
        return CodemodClassPlanProjectedDeltaReport(
            class_plan_report=class_plan_report,
            projected_finding_report=self,
        )

@dataclass(frozen=True)
class CodemodClassPlanProjectedDelta(CodemodFindingClassDelta):
    """Projected before/after finding-class result for one execution class plan."""

    changes: tuple[CodemodFindingClassChange, ...]
    class_plan: FindingRecipeClassPlan = json_report_field(included=False)

    @classmethod
    def from_class_plan(
        cls,
        class_plan: FindingRecipeClassPlan,
        finding_class_delta: CodemodFindingClassDelta,
    ) -> CodemodClassPlanProjectedDelta:
        return cls(
            class_plan=class_plan,
            changes=finding_class_delta.changes_for_before_ids(class_plan.finding_ids),
        )

    @json_report_property()
    def site_deltas(self) -> tuple[CodemodClassPlanSiteProjectedDelta, ...]:
        return tuple(
            CodemodClassPlanSiteProjectedDelta.from_synthesis_record(
                synthesis_record,
                self.changes,
                expected_removed_finding_ids=(
                    self.class_plan.expected_removed_finding_ids
                ),
            )
            for synthesis_record in self.class_plan.synthesis_records
        )

    @json_report_property()
    def fulfilled_expected_removals(self) -> bool:
        return self.fulfills_expected_removals(
            self.class_plan.expected_removed_finding_ids
        )

    @json_report_property()
    def class_id(self) -> str:
        return self.class_plan.execution_class.class_id


@dataclass(frozen=True)
class CodemodClassPlanSiteProjectedDelta(CodemodFindingClassDelta):
    """Projected finding-class status for one planned site inside a class plan."""

    changes: tuple[CodemodFindingClassChange, ...]
    synthesis_record: FindingRecipeSynthesisRecord = json_report_field(included=False)
    expected_removed_finding_ids: tuple[str, ...] = json_report_field(
        included=False,
        default=(),
    )

    @classmethod
    def from_synthesis_record(
        cls,
        synthesis_record: FindingRecipeSynthesisRecord,
        changes: tuple[CodemodFindingClassChange, ...],
        *,
        expected_removed_finding_ids: tuple[str, ...],
    ) -> CodemodClassPlanSiteProjectedDelta:
        return cls(
            synthesis_record=synthesis_record,
            changes=tuple(
                change
                for change in changes
                if synthesis_record.finding_id in change.before_ids
            ),
            expected_removed_finding_ids=tuple(
                finding_id
                for finding_id in expected_removed_finding_ids
                if finding_id == synthesis_record.finding_id
            ),
        )

    @json_report_property()
    def fulfilled_expected_removal(self) -> bool:
        return self.fulfills_expected_removals(self.expected_removed_finding_ids)

    @json_report_property()
    def finding_id(self) -> str:
        return self.synthesis_record.finding_id


@dataclass(frozen=True)
class CodemodClassPlanProjectedDeltaReport(DataclassJsonReport):
    """Join simulated finding-class deltas back onto synthesized class plans."""

    class_plan_report: FindingRecipeClassPlanReport = json_report_field(included=False)
    projected_finding_report: CodemodProjectedFindingReport = json_report_field(
        included=False
    )

    @property
    def finding_class_delta(self) -> CodemodFindingClassDelta:
        return self.projected_finding_report.finding_class_delta

    @json_report_property(field_name="classes")
    def class_deltas(self) -> tuple[CodemodClassPlanProjectedDelta, ...]:
        return tuple(
            CodemodClassPlanProjectedDelta.from_class_plan(
                class_plan,
                self.finding_class_delta,
            )
            for class_plan in self.class_plan_report.classes
        )

class FindingCoverage(DataclassJsonReport):
    """Which detectors' findings a scan holds over the whole tree, and so the
    completeness contract it was made under."""

    mode: ClassVar[CodemodProjectedScanMode]

    @abstractmethod
    def covers(self, finding: RefactorFinding) -> bool:
        raise NotImplementedError

    @abstractmethod
    def counted(self, count: int) -> str:
        """A finding count of this coverage, said with what it counts."""
        raise NotImplementedError

    @property
    def stale_file_paths(self) -> frozenset[str]:
        """Files whose findings this coverage still owes; none by default."""

        return frozenset()

    @property
    def exact_detector_ids(self) -> frozenset[str]:
        """Detectors whose findings in this scan are already exact over the whole tree."""

        return frozenset()

    def settled(
        self, scans: CodemodRefactorGoalRunner, scan: CodemodWorkflowScan
    ) -> CodemodWorkflowScan:
        """The scan with every finding this coverage owes paid; already so here."""

        return scan


@dataclass(frozen=True)
class EveryDetectorCoverage(FindingCoverage):
    """Every registered detector ran over the whole tree."""

    mode = CodemodProjectedScanMode.EXACT

    def covers(self, finding: RefactorFinding) -> bool:
        return True

    def counted(self, count: int) -> str:
        return str(count)


@dataclass(frozen=True)
class NamedDetectorCoverage(FindingCoverage):
    """Only these detectors' findings are current over the whole tree."""

    detector_ids: tuple[str, ...]
    source: ClassVar[str]

    def covers(self, finding: RefactorFinding) -> bool:
        return finding.detector_id in self.detector_ids

    def counted(self, count: int) -> str:
        return (
            f"{count} from {self.source}'s {len(self.detector_ids)} detectors; "
            "every other detector's findings are the next full scan's"
        )


@dataclass(frozen=True)
class StageProofCoverage(NamedDetectorCoverage):
    """The detectors a concept's stage proof reran or carried exactly."""

    mode = CodemodProjectedScanMode.TARGET_DETECTOR_PARTIAL
    source = "the stage proof"

    @property
    def exact_detector_ids(self) -> frozenset[str]:
        return frozenset(self.detector_ids)


@dataclass(frozen=True)
class DeferredStageProofCoverage(StageProofCoverage):
    """A stage proof's detectors, with the per-module ones not yet re-proved on
    the files the stages so far rewrote. No stage plans from a per-module
    finding (its targets are the concept's), so each rewritten file is
    re-proved once, when the trajectory settles, not at every stage that
    rewrites it again."""

    deferred_detector_ids: tuple[str, ...] = ()
    deferred_file_paths: tuple[str, ...] = ()

    @property
    def stale_file_paths(self) -> frozenset[str]:
        return frozenset(self.deferred_file_paths)

    @property
    def exact_detector_ids(self) -> frozenset[str]:
        return frozenset(self.detector_ids) - frozenset(self.deferred_detector_ids)

    def covers(self, finding: RefactorFinding) -> bool:
        return super().covers(finding) and not (
            finding.detector_id in self.deferred_detector_ids
            and any(evidence.file_path in self.stale_file_paths for evidence in finding.evidence)
        )

    def settled(
        self, scans: CodemodRefactorGoalRunner, scan: CodemodWorkflowScan
    ) -> CodemodWorkflowScan:
        return scans.reproved_files(
            scan,
            detector_ids=frozenset(self.deferred_detector_ids),
            file_paths=self.stale_file_paths,
            coverage=StageProofCoverage(self.detector_ids),
        )


@dataclass(frozen=True)
class EvidenceLocalCoverage(NamedDetectorCoverage):
    """The detectors an evidence-local rerun recomputed over the changed files."""

    mode = CodemodProjectedScanMode.EVIDENCE_LOCAL_PARTIAL
    source = "an evidence-local rerun"


@dataclass(frozen=True)
class CodemodWorkflowScan:
    """Parsed modules and findings for one migration state. A later scan of
    the same parses carries the same module set, so the set's facts are
    shared."""

    modules: ParsedModuleSet
    findings: list[RefactorFinding]
    text_files: Mapping[str, FileText] = field(default_factory=dict, repr=False)
    """The files outside the Python index the stages so far have rewritten."""
    coverage: FindingCoverage = EveryDetectorCoverage()
    """What this scan's findings are current for; a scan of every detector by default."""

    @property
    def scan_mode(self) -> CodemodProjectedScanMode:
        return self.coverage.mode

    def covered_findings(
        self, findings: Iterable[RefactorFinding]
    ) -> tuple[RefactorFinding, ...]:
        """Another scan's findings, restricted to the detectors this one covers."""

        return tuple(finding for finding in findings if self.coverage.covers(finding))

    @property
    def source_index(self) -> SourceIndex:
        return self.source_snapshot.source_index

    @property
    def sources_by_file_path(self) -> dict[str, str]:
        return dict(self.source_snapshot.sources_by_file_path)

    @cached_property
    def source_snapshot(self) -> CodemodSourceSnapshot:
        return CodemodSourceSnapshot.from_modules(self.modules, self.findings).with_text_files(
            self.text_files
        )

    @property
    def source_state_id(self) -> str:
        return self.source_snapshot.source_state_id

    def warm_compact_class_index(self) -> CompactClassFamilyIndex:
        return self.source_snapshot.compact_class_index

    @cached_property
    def _findings_by_concept(
        self,
    ) -> dict[type[RefactorConcept], tuple[RefactorFinding, ...]]:
        return {}

    def populate_concept_findings(
        self, concept_types: Iterable[type[RefactorConcept]]
    ) -> None:
        """Bucket this scan's findings across all `concept_types` in one pass."""

        by_concept = self._findings_by_concept
        missing = tuple(
            concept for concept in concept_types if concept not in by_concept
        )
        if not missing:
            return
        by_concept.update(
            FindingRecipeSynthesizer.findings_by_concepts(
                self.findings,
                missing,
                self.source_snapshot,
            )
        )

    def concept_findings(
        self, concept_type: type[RefactorConcept]
    ) -> tuple[RefactorFinding, ...]:
        """This state's findings whose executable declarations inherit the
        concept. Deciding it can evaluate every finding's recipe, so a state
        answers once per concept, however many stages ask."""

        by_concept = self._findings_by_concept
        if concept_type not in by_concept:
            by_concept[concept_type] = FindingRecipeSynthesizer.findings_for_concept(
                self.findings,
                concept_type,
                self.source_snapshot,
            )
        return by_concept[concept_type]

    @classmethod
    def parsed(
        cls,
        roots: tuple[Path, ...],
        config: DetectorConfig,
        *,
        cache_dir: Path | None,
        use_parse_cache: bool,
        analysis_workers: int = 1,
    ) -> CodemodWorkflowScan:
        """Parse ``roots`` and run every detector over them."""
        modules = parse_python_module_roots(
            roots,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
        )
        analysis_cache_dir = (cache_dir or default_parse_cache_dir()) if use_parse_cache else None
        findings = (
            analyze_modules_with_cache(
                roots,
                modules,
                config,
                analysis_cache_dir=analysis_cache_dir,
                analysis_workers=analysis_workers,
            ).findings
            if analysis_cache_dir is not None
            else analyze_modules(modules, config, analysis_workers=analysis_workers)
        )
        return cls(
            modules=modules,
            findings=findings,
        )


@dataclass(frozen=True)
class ProvedWorkflowScanABC(CodemodWorkflowScan):
    """Shared proved-snapshot scan state and warm class-index forwarding.

    ``proved`` is declared here as a field every member has; each member supplies it its
    own way, a constructor argument or a lazily built projection. An abstract property in
    its place shadowed the member's dataclass field, whose class attribute ``@dataclass``
    deletes, so the frozen ``__init__`` assigned through a setter-less property."""

    proved: CodemodSourceSnapshot = field(init=False, repr=False, compare=False)
    modules: ParsedModuleSet = field(init=False, repr=False)
    text_files: Mapping[str, FileText] = field(init=False, repr=False)

    def __getattr__(self, name: str) -> object:
        """Parses and text files are the proved snapshot's, taken on first read."""
        if name == "modules":
            value: object = self.proved.module_set
        elif name == "text_files":
            value = self.proved.text_files
        else:
            raise AttributeError(name)
        object.__setattr__(self, name, value)
        return value

    @cached_property
    def source_snapshot(self) -> CodemodSourceSnapshot:
        return self.proved.with_findings(self.findings)

    def warm_compact_class_index(self) -> CompactClassFamilyIndex:
        index = self.proved.compact_class_index
        if "source_snapshot" in self.__dict__:
            snap_dict = self.__dict__["source_snapshot"].__dict__
            snap_dict.setdefault(
                "compact_class_projections", self.proved.compact_class_projections
            )
            snap_dict.setdefault("compact_class_index", index)
        return index


@dataclass(frozen=True)
class ProvedWorkflowScan(ProvedWorkflowScanABC):
    """The scan of a state whose snapshot a stage already proved. Its parses,
    text files and indexes are that snapshot's, never built again; only the
    evidence rows follow this scan's own findings."""

    proved: CodemodSourceSnapshot = field(kw_only=True, repr=False)


@dataclass(frozen=True)
class LazyProvedWorkflowScan(ProvedWorkflowScanABC):
    """A proved branch scan whose ``CodemodAfterSnapshotProjection`` is
    materialized only if its parsed modules or snapshot are actually read."""

    projection: CodemodAfterSnapshotProjection = field(kw_only=True, repr=False)
    changed_projections: Mapping[str, tuple[tuple[object, ...], str]] = field(
        default_factory=dict, kw_only=True, repr=False
    )

    def __getattr__(self, name: str) -> object:
        if name != "proved":
            return super().__getattr__(name)
        value = self.materialized_snapshot()
        object.__setattr__(self, "proved", value)
        return value

    def materialized_snapshot(self) -> CodemodSourceSnapshot:
        after_snapshot = self.projection.snapshot
        if self.changed_projections:
            for file_path, (items, sig) in self.changed_projections.items():
                if file_path in after_snapshot.sources_by_file_path:
                    after_snapshot.parsed_module_for_source_path(
                        file_path
                    ).install_family_batch(
                        CompactModuleClassProjectionFamily, items, sig
                    )
        return after_snapshot

    @property
    def source_state_id(self) -> str:
        return self.projection.source_state_id


@dataclass(frozen=True)
class CodemodSimulationFindingProjection:
    """Analyze advisor findings after applying a simulation in memory."""

    modules: tuple[ParsedModule, ...]
    findings: tuple[RefactorFinding, ...]
    simulation: CodemodSimulationReport
    config: DetectorConfig
    roots: tuple[Path, ...] = ()
    report_roots: tuple[Path, ...] = ()
    analysis_workers: int = 1
    semantic_descent_source: SemanticDescentGraphAnalysisSource = field(
        default_factory=SemanticDescentGraphAnalysisSource
    )
    source_sequence: CodemodPlanSequence | None = None
    expected_removed_finding_ids: tuple[str, ...] = ()
    include_continuation: bool = False
    include_source_index: bool = False
    text_files: Mapping[str, FileText] = field(default_factory=dict)
    """The plan's rewritten files outside the index before `simulation`."""

    @property
    def text_files_after(self) -> Mapping[str, FileText]:
        return TextFileRewrite.carried(self.text_files, self.simulation.text_file_rewrites)

    def scan(self) -> CodemodWorkflowScan:
        projected_modules = ProjectedScanModuleSet(
            modules=self.modules,
            simulation=self.simulation,
            roots=self.roots,
        ).modules_after_projection()
        if self.report_roots:
            return self.evidence_local_projected_scan(projected_modules)
        module_set = ParsedModuleSet.of(projected_modules)
        return CodemodWorkflowScan(
            modules=module_set,
            findings=analyze_modules(
                module_set, self.config, analysis_workers=self.analysis_workers
            ),
            text_files=self.text_files_after,
        )

    def evidence_local_projected_scan(
        self,
        projected_modules: tuple[ParsedModule, ...],
    ) -> CodemodWorkflowScan:
        changed_paths = self.changed_paths
        if not changed_paths:
            return CodemodWorkflowScan(
                modules=ParsedModuleSet.of(projected_modules),
                findings=list(self.findings),
                coverage=EvidenceLocalCoverage(()),
                text_files=self.text_files_after,
            )
        detector_types = default_detector_types_for_analysis()
        detector_selection = EvidenceLocalPartialDetectorSelection.from_detector_types(
            detector_types
        )
        rerun_detector_types = detector_selection.rerun_detector_family
        reuse_authority = EvidenceLocalFindingReuseAuthority(rerun_detector_types)
        changed_findings = self.changed_findings(
            projected_modules,
            changed_paths,
            detector_types=rerun_detector_types,
        )
        findings = self.report_scoped_findings(
            SortedFindingsAuthority.sort(
                [
                    *EvidenceLocalFindingReuseAuthority.unchanged_findings(
                        self.findings,
                        changed_paths,
                    ),
                    *reuse_authority.retained_changed_findings(
                        self.findings,
                        changed_paths,
                    ),
                    *reuse_authority.changed_findings(
                        changed_findings,
                        changed_paths,
                    ),
                ]
            )
        )
        return CodemodWorkflowScan(
            modules=ParsedModuleSet.of(projected_modules),
            findings=findings,
            coverage=EvidenceLocalCoverage(
                tuple(
                    sorted(
                        detector_type.effective_detector_id()
                        for detector_type in rerun_detector_types
                    )
                )
            ),
            text_files=self.text_files_after,
        )

    def changed_findings(
        self,
        projected_modules: tuple[ParsedModule, ...],
        changed_paths: frozenset[str],
        *,
        detector_types: tuple[type[IssueDetector], ...],
    ) -> list[RefactorFinding]:
        if not detector_types:
            return []
        changed_modules = self.changed_modules(projected_modules, changed_paths)
        if not changed_modules:
            return []
        return analyze_detector_types(
            changed_modules,
            self.config,
            detector_types=detector_types,
            semantic_descent_source=self.projected_semantic_descent_source(
                projected_modules,
                detector_types,
            ),
            analysis_workers=self.analysis_workers,
            detector_type_minimum_auto_work_items=4,
        )

    def projected_semantic_descent_source(
        self,
        projected_modules: tuple[ParsedModule, ...],
        detector_types: tuple[type[IssueDetector], ...],
    ) -> SemanticDescentGraphAnalysisSource:
        if not any(
            issubclass(detector_type, SemanticDescentGraphIssueDetector)
            for detector_type in detector_types
        ):
            return self.semantic_descent_source
        return SemanticDescentGraphAnalysisSource(
            cached_graph=self.semantic_descent_source.graph_for_modules(
                ParsedModuleSet.of(projected_modules)
            )
        )

    def changed_modules(
        self,
        projected_modules: tuple[ParsedModule, ...],
        changed_paths: frozenset[str],
    ) -> ParsedModuleSet:
        return ParsedModuleSet.of(
            module
            for module in projected_modules
            if Path(module.path).resolve().as_posix() in changed_paths
        )

    @property
    def changed_paths(self) -> frozenset[str]:
        return frozenset(
            Path(path).resolve().as_posix()
            for path in self.simulation.rewritten_sources
        )

    def report_scoped_findings(
        self,
        findings: list[RefactorFinding],
    ) -> list[RefactorFinding]:
        return AnalysisPathScope(
            analysis_roots=self.roots,
            report_roots=self.report_roots,
        ).filter_findings(findings)

    def report(self) -> CodemodProjectedFindingReport:
        after_scan = self.scan()
        return CodemodProjectedFindingReport(
            before_findings=self.findings,
            after_scan=after_scan,
            source_sequence=self.source_sequence,
            expected_removed_finding_ids=self.expected_removed_finding_ids,
            include_source_index=self.include_source_index,
            include_continuation=self.include_continuation,
        )


@dataclass
class CodemodGoalProgress:
    """One line per goal phase on a stream, so a long run says where it is."""

    stream: TextIO = field(default_factory=lambda: sys.stderr)
    started: float = field(default_factory=time.perf_counter)

    @contextmanager
    def phase(self, label: str) -> Iterator[list[str]]:
        """Time one phase; the caller may append details to the yielded list."""

        start = time.perf_counter()
        details: list[str] = []
        yield details
        print(
            f"nra goal: {label} {time.perf_counter() - start:.1f}s"
            + "".join(f" {detail}" for detail in details)
            + f" (total {time.perf_counter() - self.started:.1f}s)",
            file=self.stream,
            flush=True,
        )


@dataclass
class _Stage0Prewarm:
    """Background worker that prewarms compact families and per-module findings
    for stage-0 edited modules while multi-stage planning continues."""

    done_r: int
    mem_fd: int
    pid: int
    _closed: bool = False

    @classmethod
    def start(
        cls,
        modules: tuple[ParsedModule, ...],
        config: DetectorConfig,
        *,
        close_fds: Iterable[int] = (),
    ) -> _Stage0Prewarm | None:
        if not sys.platform.startswith("linux") or not modules:
            return None
        all_detectors = default_detector_types_for_analysis()
        per_module_types = DetectorCacheGranularity.PER_MODULE.select_detector_types(
            all_detectors
        )
        cross_module_types = tuple(
            dt for dt in all_detectors if dt not in per_module_types
        )
        pooled_cross = tuple(
            dt for dt in cross_module_types if not dt.prefers_in_process_execution()
        )
        pure_families: tuple[type[CollectedFamily], ...] = tuple(
            dict.fromkeys(
                family
                for dt in pooled_cross
                if issubclass(dt, CompactModuleProjectionDetectorMixin)
                and dt.pure_compact_projection_function
                for family in dt.compact_projection_families()
            )
        )
        done_r, done_w = os.pipe()
        mem_fd = os.memfd_create("nra_stage0_prewarm")
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            try:
                os.setpgrp()
            except OSError:
                pass
            os.close(done_r)
            for fd in close_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            gc.disable()
            try:
                try:
                    def _prewarm_tasks(
                        tasks: tuple[
                            tuple[ParsedModule, tuple[type[CollectedFamily], ...], bool],
                            ...,
                        ],
                    ) -> dict[
                        str,
                        tuple[
                            str,
                            dict[type[CollectedFamily], tuple[tuple[object, ...], str]],
                            list[RefactorFinding],
                        ],
                    ]:
                        local_entries: dict[
                            str,
                            tuple[
                                str,
                                dict[type[CollectedFamily], tuple[tuple[object, ...], str]],
                                list[RefactorFinding],
                            ],
                        ] = {}
                        for module, fam_subset, run_local in tasks:
                            batches: dict[
                                type[CollectedFamily], tuple[tuple[object, ...], str]
                            ] = {}
                            for family in fam_subset:
                                batch_obj = module.family_batch(family)
                                batches[family] = (
                                    batch_obj.items,
                                    batch_obj.content_signature,
                                )
                            mod_findings = (
                                analyze_detector_types(
                                    ParsedModuleSet((module,)),
                                    config,
                                    detector_types=per_module_types,
                                    analysis_workers=1,
                                )
                                if run_local and per_module_types
                                else []
                            )
                            existing = local_entries.get(module.file_path)
                            if existing is None:
                                local_entries[module.file_path] = (
                                    module.source,
                                    batches,
                                    mod_findings,
                                )
                            else:
                                existing[1].update(batches)
                                if mod_findings:
                                    existing[2].extend(mod_findings)
                        return local_entries

                    # Split large files across family shards so a single huge
                    # module (e.g. 160 KB) does not serialize prewarm on one core.
                    work_items: list[
                        tuple[
                            int,
                            ParsedModule,
                            tuple[type[CollectedFamily], ...],
                            bool,
                        ]
                    ] = []
                    has_large_module = False
                    for module in modules:
                        src_len = len(module.source)
                        if src_len >= 48_000 and len(pure_families) >= 6:
                            has_large_module = True
                            shard_count = 3 if src_len >= 80_000 else 2
                            for shard_idx in range(shard_count):
                                fam_shard = pure_families[shard_idx::shard_count]
                                work_items.append(
                                    (
                                        max(1, src_len // shard_count),
                                        module,
                                        fam_shard,
                                        shard_idx == shard_count - 1,
                                    )
                                )
                        else:
                            work_items.append((src_len, module, pure_families, True))

                    worker_count = (
                        4
                        if len(modules) >= 10 or has_large_module
                        else (2 if len(modules) >= 4 else 1)
                    )
                    if worker_count > 1 and len(work_items) > 1:
                        work_items.sort(key=lambda item: -item[0])
                        bins: list[
                            list[
                                tuple[
                                    ParsedModule,
                                    tuple[type[CollectedFamily], ...],
                                    bool,
                                ]
                            ]
                        ] = [[] for _ in range(worker_count)]
                        loads = [0] * worker_count
                        for weight, module, fam_subset, run_local in work_items:
                            lightest = min(range(worker_count), key=loads.__getitem__)
                            bins[lightest].append((module, fam_subset, run_local))
                            loads[lightest] += weight
                        packed = [tuple(b) for b in bins if b]
                        sub_children: dict[int, tuple[int, bytearray]] = {}
                        for bucket in packed[1:]:
                            sr, sw = os.pipe()
                            _enlarge_pipe(sw)
                            spid = os.fork()
                            if spid == 0:
                                os.close(sr)
                                os.close(done_w)
                                os.close(mem_fd)
                                for ofd in list(sub_children):
                                    os.close(ofd)
                                gc.disable()
                                try:
                                    try:
                                        sub_payload = pickle.dumps(
                                            (True, _prewarm_tasks(bucket))
                                        )
                                    except BaseException:  # noqa: BLE001
                                        sub_payload = pickle.dumps(
                                            (False, traceback.format_exc())
                                        )
                                    with os.fdopen(sw, "wb") as out:
                                        out.write(sub_payload)
                                finally:
                                    os._exit(0)
                            os.close(sw)
                            sub_children[sr] = (spid, bytearray())
                        entries = _prewarm_tasks(packed[0])
                        with selectors.DefaultSelector() as sel:
                            for sfd in sub_children:
                                sel.register(sfd, selectors.EVENT_READ)
                            while sub_children:
                                for skey, _ in sel.select():
                                    sfd = skey.fd
                                    spid, sbuf = sub_children[sfd]
                                    schunk = os.read(sfd, 1 << 20)
                                    if schunk:
                                        sbuf += schunk
                                        continue
                                    sel.unregister(sfd)
                                    os.close(sfd)
                                    del sub_children[sfd]
                                    os.waitpid(spid, 0)
                                    if sbuf:
                                        sok, sval = pickle.loads(bytes(sbuf))
                                        if sok:
                                            for path, (
                                                src_text,
                                                sub_batches,
                                                sub_findings,
                                            ) in sval.items():
                                                existing = entries.get(path)
                                                if existing is None:
                                                    entries[path] = (
                                                        src_text,
                                                        sub_batches,
                                                        sub_findings,
                                                    )
                                                else:
                                                    existing[1].update(sub_batches)
                                                    if sub_findings:
                                                        existing[2].extend(
                                                            sub_findings
                                                        )
                    else:
                        entries = _prewarm_tasks(
                            tuple(
                                (module, pure_families, True) for module in modules
                            )
                        )
                    payload = pickle.dumps((True, entries))
                except BaseException:  # noqa: BLE001
                    payload = pickle.dumps((False, traceback.format_exc()))
                view = memoryview(payload)
                offset = 0
                while offset < len(view):
                    written = os.pwrite(mem_fd, view[offset:], offset)
                    offset += written
                os.close(mem_fd)
                try:
                    os.write(done_w, b"1")
                except OSError:
                    pass
                os.close(done_w)
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os._exit(0)
        os.close(done_w)
        if gc_was_enabled:
            gc.enable()
        return cls(done_r=done_r, mem_fd=mem_fd, pid=pid)

    def read_entries(
        self,
    ) -> dict[
        str,
        tuple[
            str,
            dict[type[CollectedFamily], tuple[tuple[object, ...], str]],
            list[RefactorFinding],
        ],
    ] | None:
        if self._closed:
            return None
        try:
            os.read(self.done_r, 1)
        except OSError:
            return None
        chunks: list[bytes] = []
        offset = 0
        while True:
            chunk = os.pread(self.mem_fd, 1 << 20, offset)
            if not chunk:
                break
            chunks.append(chunk)
            offset += len(chunk)
        if not chunks:
            return None
        ok, payload = pickle.loads(b"".join(chunks))
        if not ok:
            return None
        return payload

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            os.close(self.done_r)
        except OSError:
            pass
        try:
            os.close(self.mem_fd)
        except OSError:
            pass
        try:
            os.killpg(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                os.kill(self.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            os.waitpid(self.pid, 0)
        except ChildProcessError:
            pass


_ACTIVE_STAGE0_PREWARM: ContextVar[tuple[_Stage0Prewarm, ...]] = ContextVar(
    "nra_active_stage0_prewarm", default=()
)


def _enlarge_pipe(fd: int, size: int = 1 << 20) -> None:
    if sys.platform.startswith("linux"):
        try:
            fcntl.fcntl(fd, 1031, size)  # F_SETPIPE_SZ
        except OSError:
            pass


class _PendingTrajectoryEntry(ABC):
    """One BFS queue entry: either an already-proved trajectory state or a
    forked sibling branch whose reproof (and optional preplan) finishes in
    parallel while earlier branches advance."""

    @property
    @abstractmethod
    def depth(self) -> int: ...

    @property
    @abstractmethod
    def source_state_id(self) -> str: ...

    @abstractmethod
    def open_fds(self) -> tuple[int, ...]: ...

    @abstractmethod
    def ready_state_for_preplan(self) -> CodemodRefactorTrajectoryState | None: ...

    @abstractmethod
    def materialize(
        self,
        runner: CodemodRefactorGoalRunner,
        preplanned: dict[str, tuple[int, int]],
    ) -> CodemodRefactorTrajectoryState: ...

    @abstractmethod
    def cleanup(self) -> None: ...


@dataclass(frozen=True)
class _ReadyTrajectoryEntry(_PendingTrajectoryEntry):
    state: CodemodRefactorTrajectoryState

    @property
    def depth(self) -> int:
        return self.state.depth

    @property
    def source_state_id(self) -> str:
        return self.state.source_state_id

    def open_fds(self) -> tuple[int, ...]:
        return ()

    def ready_state_for_preplan(self) -> CodemodRefactorTrajectoryState | None:
        return self.state

    def materialize(
        self,
        runner: CodemodRefactorGoalRunner,
        preplanned: dict[str, tuple[int, int]],
    ) -> CodemodRefactorTrajectoryState:
        del runner, preplanned
        return self.state

    def cleanup(self) -> None:
        return None


@dataclass(frozen=True)
class _DeferredBranchEntry(_PendingTrajectoryEntry):
    source_state_id_value: str
    depth_value: int
    parent_scan: CodemodWorkflowScan
    parent_stages: tuple[CodemodRefactorTrajectoryStage, ...]
    class_plan_report: FindingRecipeClassPlanReport
    simulation: CodemodPlanDocumentSimulation
    reproof_reader: int
    reproof_pid: int
    preplan_reader: int | None

    @property
    def depth(self) -> int:
        return self.depth_value

    @property
    def source_state_id(self) -> str:
        return self.source_state_id_value

    def open_fds(self) -> tuple[int, ...]:
        return (
            (self.reproof_reader, self.preplan_reader)
            if self.preplan_reader is not None
            else (self.reproof_reader,)
        )

    def ready_state_for_preplan(self) -> CodemodRefactorTrajectoryState | None:
        return None

    def materialize(
        self,
        runner: CodemodRefactorGoalRunner,
        preplanned: dict[str, tuple[int, int]],
    ) -> CodemodRefactorTrajectoryState:
        buf = bytearray()
        try:
            while True:
                chunk = os.read(self.reproof_reader, 1 << 20)
                if not chunk:
                    break
                buf += chunk
        finally:
            os.close(self.reproof_reader)
        if not buf:
            if self.preplan_reader is not None:
                os.close(self.preplan_reader)
            _, status = os.waitpid(self.reproof_pid, 0)
            raise RuntimeError(
                f"branch reproof worker exited without results (wait status {status})"
            )
        ok, value = pickle.loads(bytes(buf))
        if not ok:
            if self.preplan_reader is not None:
                os.close(self.preplan_reader)
            os.waitpid(self.reproof_pid, 0)
            raise RuntimeError(f"branch reproof worker failed:\n{value}")
        findings, coverage, changed_projections, will_preplan = value
        projected: CodemodWorkflowScan = LazyProvedWorkflowScan(
            projection=self.simulation.after_snapshot_projection,
            changed_projections=changed_projections,
            findings=findings,
            coverage=coverage,
        )
        if will_preplan and self.preplan_reader is not None:
            preplanned[self.source_state_id_value] = (
                self.preplan_reader,
                self.reproof_pid,
            )
        else:
            if self.preplan_reader is not None:
                os.close(self.preplan_reader)
            ScanCache.defer_child_reap(self.reproof_pid)
        if not runner.target_findings(projected):
            projected = runner.certified(projected)
        stage = runner.stage(
            self.parent_scan,
            projected,
            class_plan_report=self.class_plan_report,
            simulation=self.simulation,
        )
        return CodemodRefactorTrajectoryState(
            scan=projected,
            stages=(*self.parent_stages, stage),
        )

    def cleanup(self) -> None:
        os.close(self.reproof_reader)
        if self.preplan_reader is not None:
            os.close(self.preplan_reader)
        try:
            os.kill(self.reproof_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        os.waitpid(self.reproof_pid, 0)


@dataclass(frozen=True, kw_only=True)
class CodemodRefactorGoalRunner(TrajectoryScans[CodemodWorkflowScan]):
    """Prove virtual stages, then commit one revision-checked migration batch."""

    resolved_dir: Path | None = None
    enabled: bool = False
    roots: tuple[Path, ...]
    report_roots: tuple[Path, ...] = ()
    config: DetectorConfig
    analysis_workers: int = 1
    """Detector-analysis workers for every scan the goal runs, as the CLI resolved
    them for its first scan (0 chooses automatically)."""
    dry_run: bool
    guard_suite: ArchitectureGuardSuite
    initial_scan: CodemodWorkflowScan | None = None
    migration_type: type[RefactorConcept]
    trajectory_budget: CodemodRefactorTrajectoryBudget = field(
        default_factory=CodemodRefactorTrajectoryBudget
    )
    owner_picks: OwnerPicks | None = None
    progress: CodemodGoalProgress = field(default_factory=CodemodGoalProgress)
    """A picker's owner choices, applied to every scan's extract-mixin findings."""

    def starting_scan(self) -> CodemodWorkflowScan:
        if self.initial_scan is None:
            return self.fresh_scan()
        if not self.report_roots:
            return self.initial_scan
        return replace(
            self.initial_scan,
            findings=self.report_scoped_findings(self.initial_scan.findings),
        )

    def effective_analysis_workers(self) -> int:
        """Worker count for the next scan this goal runs."""

        if self.analysis_workers == 0:
            return DetectorAnalysisWorkerPlan(
                requested_worker_count=0,
                work_item_count=16,
            ).effective_worker_count
        return self.analysis_workers

    def _pooled_exact_reproof_workers(self, effective_workers: int) -> int:
        """Worker count for pooled cross-module reproofs overlapped with mypy."""

        return max(1, min(6, effective_workers - 1))

    def fresh_scan(self) -> CodemodWorkflowScan:
        scan = CodemodWorkflowScan.parsed(
            self.roots,
            self.config,
            cache_dir=self.resolved_dir,
            use_parse_cache=self.enabled,
            analysis_workers=self.effective_analysis_workers(),
        )
        return replace(scan, findings=self.report_scoped_findings(scan.findings))

    def projected_scan(
        self,
        scan: CodemodWorkflowScan,
        simulation: CodemodSimulationReport,
    ) -> CodemodWorkflowScan:
        return CodemodSimulationFindingProjection(
            modules=tuple(scan.modules),
            findings=tuple(scan.findings),
            simulation=simulation,
            config=self.config,
            roots=self.roots,
            report_roots=self.report_roots,
            analysis_workers=self.effective_analysis_workers(),
            text_files=scan.text_files,
        ).scan()

    def projected_target_scan(
        self,
        scan: CodemodWorkflowScan,
        stage: CodemodPlanDocumentSimulation,
        target_findings: tuple[RefactorFinding, ...],
    ) -> CodemodWorkflowScan:
        """Rerun only active goal detector declarations between stages, over the
        state the stage's simulation already projected."""

        simulation = stage.simulation

        # Acceptance reads only the concept's own findings (`target_findings`), so a
        # stage reruns only the detectors that can produce them; every other
        # detector is measured when the trajectory settles.
        detector_ids = frozenset(
            (
                *(finding.detector_id for finding in target_findings),
                *FindingRecipeSynthesizer.detector_ids_for_concept(self.migration_type),
            )
        )
        registered = IssueDetector.registered_detector_types()
        detector_types = IssueDetector.registered_detector_types_with_ids(detector_ids)
        if len(detector_types) != len(detector_ids):
            return self.projected_scan(scan, simulation)
        carried_ids = self.migration_type.stage_proof.carried_detector_ids(
            frozenset(
                detector_type.effective_detector_id()
                for detector_type in DetectorCacheGranularity.PER_MODULE.select_detector_types(
                    registered
                )
            )
        ) - detector_ids
        after = stage.required_after_snapshot
        module_set = after.module_set
        present = frozenset(module.file_path for module in module_set)
        stale = (scan.coverage.stale_file_paths | frozenset(simulation.changed_file_paths)) & present
        carried = [
            finding
            for finding in scan.findings
            if finding.detector_id in carried_ids
            and not any(
                evidence.file_path in stale or evidence.file_path not in present
                for evidence in finding.evidence
            )
        ]
        return ProvedWorkflowScan(
            proved=after,
            findings=self.report_scoped_findings(
                (
                    *analyze_detector_types(
                        module_set,
                        self.config,
                        detector_types=detector_types,
                        analysis_workers=(
                            1 if len(detector_types) <= 8 else self.effective_analysis_workers()
                        ),
                    ),
                    *carried,
                )
            ),
            coverage=DeferredStageProofCoverage(
                tuple(sorted(detector_ids | carried_ids)),
                deferred_detector_ids=tuple(sorted(carried_ids)),
                deferred_file_paths=tuple(sorted(stale)),
            ),
        )

    def reproved_files(
        self,
        scan: CodemodWorkflowScan,
        *,
        detector_ids: frozenset[str],
        file_paths: frozenset[str],
        coverage: FindingCoverage,
    ) -> CodemodWorkflowScan:
        """`scan` with `detector_ids` rerun once over `file_paths`, the files the
        stages rewrote since those detectors last ran there."""

        return replace(
            scan,
            findings=self.report_scoped_findings(
                (
                    *scan.findings,
                    *analyze_detector_types(
                        ParsedModuleSet.of(
                            module for module in scan.modules if module.file_path in file_paths
                        ),
                        self.config,
                        detector_types=IssueDetector.registered_detector_types_with_ids(
                            detector_ids
                        ),
                        analysis_workers=self.effective_analysis_workers(),
                    ),
                )
            ),
            coverage=coverage,
        )

    def settled(self, scan: CodemodWorkflowScan) -> CodemodWorkflowScan:
        return scan.coverage.settled(self, scan)

    def exact_scan(self, scan: CodemodWorkflowScan) -> CodemodWorkflowScan:
        """Certify every detector over an in-memory migration state once."""

        if scan.scan_mode.exact:
            return scan
        effective_workers = self.effective_analysis_workers()
        baseline = self.initial_scan
        if baseline is not None and baseline.scan_mode.exact:
            before_by_path = {module.file_path: module for module in baseline.modules}
            after_by_path = {module.file_path: module for module in scan.modules}
            changed_or_created = tuple(
                module
                for path, module in after_by_path.items()
                if before_by_path.get(path) is not module
            )
            removed_paths = frozenset(before_by_path) - frozenset(after_by_path)
            invalidated = frozenset(
                module.file_path for module in changed_or_created
            ) | removed_paths
            already_exact_ids = scan.coverage.exact_detector_ids
            all_detectors = default_detector_types_for_analysis()
            remaining_detectors = tuple(
                detector_type
                for detector_type in all_detectors
                if detector_type.effective_detector_id() not in already_exact_ids
            )
            per_module_types = DetectorCacheGranularity.PER_MODULE.select_detector_types(
                remaining_detectors
            )
            per_module_ids = frozenset(
                detector_type.effective_detector_id()
                for detector_type in per_module_types
            )
            cross_module_types = tuple(
                detector_type
                for detector_type in remaining_detectors
                if detector_type not in per_module_types
            )
            carried_exact = [
                finding
                for finding in scan.findings
                if finding.detector_id in already_exact_ids
            ]
            carried = [
                finding
                for finding in baseline.findings
                if finding.detector_id in per_module_ids
                and not any(
                    evidence.file_path in invalidated
                    for evidence in finding.evidence
                )
            ]
            in_process_cross = tuple(
                detector_type
                for detector_type in cross_module_types
                if detector_type.prefers_in_process_execution()
            )
            pooled_cross = tuple(
                detector_type
                for detector_type in cross_module_types
                if not detector_type.prefers_in_process_execution()
            )
            skipped_cross_ids: frozenset[str] = frozenset()
            if (
                (effective_workers >= 2 or len(changed_or_created) >= 4)
                and in_process_cross
                and (pooled_cross or (changed_or_created and per_module_types))
                and (len(changed_or_created) >= 3 or bool(removed_paths))
                and sys.platform.startswith("linux")
            ):
                reproved_local, reproved_cross, skipped_cross_ids = (
                    self._overlapped_exact_reproof(
                        scan=scan,
                        before_by_path=before_by_path,
                        removed_paths=removed_paths,
                        changed_or_created=changed_or_created,
                        per_module_types=per_module_types,
                        in_process_cross=in_process_cross,
                        pooled_cross=pooled_cross,
                        effective_workers=effective_workers,
                    )
                )
            else:
                pure_families: tuple[type[CollectedFamily], ...] = tuple(
                    dict.fromkeys(
                        family
                        for dt in cross_module_types
                        if issubclass(dt, CompactModuleProjectionDetectorMixin)
                        and dt.pure_compact_projection_function
                        for family in dt.compact_projection_families()
                    )
                )
                reproved_local = (
                    prewarm_compact_families_and_analyze_per_module(
                        ParsedModuleSet.of(changed_or_created),
                        self.config,
                        per_module_types=per_module_types,
                        families=pure_families,
                        analysis_workers=effective_workers,
                    )
                    if changed_or_created and (per_module_types or pure_families)
                    else []
                )
                dirty_cross, skipped_cross_ids = self._partition_unchanged_cross_detectors(
                    before_by_path=before_by_path,
                    removed_paths=removed_paths,
                    changed_or_created=changed_or_created,
                    cross_detectors=cross_module_types,
                    analysis_workers=1,
                )
                reproved_cross = (
                    analyze_detector_types(
                        scan.modules,
                        self.config,
                        detector_types=dirty_cross,
                        analysis_workers=effective_workers,
                    )
                    if dirty_cross
                    else []
                )
            carried_cross = (
                [
                    finding
                    for finding in baseline.findings
                    if finding.detector_id in skipped_cross_ids
                ]
                if skipped_cross_ids
                else []
            )
            return replace(
                scan,
                findings=self.report_scoped_findings(
                    SortedFindingsAuthority.sort(
                        (
                            *carried_exact,
                            *carried,
                            *carried_cross,
                            *reproved_local,
                            *reproved_cross,
                        )
                    )
                ),
                coverage=EveryDetectorCoverage(),
            )
        return replace(
            scan,
            findings=self.report_scoped_findings(
                analyze_modules(
                    scan.modules, self.config, analysis_workers=effective_workers
                )
            ),
            coverage=EveryDetectorCoverage(),
        )

    @staticmethod
    def _partition_unchanged_cross_detectors(
        *,
        before_by_path: Mapping[str, ParsedModule],
        removed_paths: frozenset[str],
        changed_or_created: tuple[ParsedModule, ...],
        cross_detectors: tuple[type[IssueDetector], ...],
        analysis_workers: int,
    ) -> tuple[tuple[type[IssueDetector], ...], frozenset[str]]:
        """Separate pure compact cross-module detectors whose input families are
        bit-for-bit identical to the exact baseline scan so their baseline
        findings carry forward without re-running them."""

        pure_detectors = tuple(
            dt
            for dt in cross_detectors
            if issubclass(dt, CompactModuleProjectionDetectorMixin)
            and dt.pure_compact_projection_function
        )
        if not pure_detectors:
            return cross_detectors, frozenset()
        families: tuple[type[CollectedFamily], ...] = tuple(
            dict.fromkeys(
                family
                for dt in pure_detectors
                for family in dt.compact_projection_families()
            )
        )
        if changed_or_created:
            _prewarm_compact_families(
                ParsedModuleSet.of(changed_or_created),
                families,
                analysis_workers,
            )
        changed_families: set[type[CollectedFamily]] = set()
        for family in families:
            dirty = False
            for module in changed_or_created:
                old_module = before_by_path.get(module.file_path)
                if old_module is None:
                    dirty = True
                    break
                old_batch = old_module.cached_family_batch(family)
                if old_batch is None or module.family_batch(family).items != old_batch.items:
                    dirty = True
                    break
            if not dirty and removed_paths:
                for path in removed_paths:
                    old_module = before_by_path.get(path)
                    if old_module is None:
                        dirty = True
                        break
                    old_batch = old_module.cached_family_batch(family)
                    if old_batch is None or old_batch.items:
                        dirty = True
                        break
            if dirty:
                changed_families.add(family)
        dirty_detectors: list[type[IssueDetector]] = []
        skipped_ids: set[str] = set()
        for dt in cross_detectors:
            if (
                issubclass(dt, CompactModuleProjectionDetectorMixin)
                and dt.pure_compact_projection_function
                and all(
                    family not in changed_families
                    for family in dt.compact_projection_families()
                )
            ):
                skipped_ids.add(dt.effective_detector_id())
            else:
                dirty_detectors.append(dt)
        return tuple(dirty_detectors), frozenset(skipped_ids)

    @staticmethod
    def _partition_dirty_pooled_groups(
        dirty_pooled: tuple[type[IssueDetector], ...],
        *,
        three_way: bool,
    ) -> tuple[tuple[type[IssueDetector], ...], ...]:
        """Partition `dirty_pooled` cross-module detectors into 2 or 3 balanced
        groups while keeping shared-group-context detectors atomic."""

        class_only_dirty = tuple(
            dt
            for dt in dirty_pooled
            if issubclass(dt, CompactModuleProjectionDetectorMixin)
            and not issubclass(dt, CompactMultiModuleProjectionDetectorMixin)
            and dt.module_projection_family is CompactModuleClassProjectionFamily
        )
        other_dirty = tuple(dt for dt in dirty_pooled if dt not in class_only_dirty)
        if not class_only_dirty or not other_dirty:
            return (dirty_pooled,)
        if three_way and len(other_dirty) >= 8:
            shared_buckets: dict[object, list[type[IssueDetector]]] = {}
            atomic_units: list[list[type[IssueDetector]]] = []
            for dt in other_dirty:
                builder = (
                    dt.dirty_pooled_group_context_builder()
                )
                if builder is not None:
                    bucket = shared_buckets.get(builder)
                    if bucket is None:
                        bucket = []
                        shared_buckets[builder] = bucket
                        atomic_units.append(bucket)
                    bucket.append(dt)
                else:
                    atomic_units.append([dt])
            if len(atomic_units) >= 2:
                other_a: list[type[IssueDetector]] = []
                other_b: list[type[IssueDetector]] = []
                for unit in sorted(atomic_units, key=len, reverse=True):
                    if len(other_a) <= len(other_b):
                        other_a.extend(unit)
                    else:
                        other_b.extend(unit)
                return (class_only_dirty, tuple(other_a), tuple(other_b))
        return (class_only_dirty, other_dirty)

    def _overlapped_exact_reproof(
        self,
        *,
        scan: CodemodWorkflowScan,
        before_by_path: Mapping[str, ParsedModule],
        removed_paths: frozenset[str],
        changed_or_created: tuple[ParsedModule, ...],
        per_module_types: tuple[type[IssueDetector], ...],
        in_process_cross: tuple[type[IssueDetector], ...],
        pooled_cross: tuple[type[IssueDetector], ...],
        effective_workers: int,
    ) -> tuple[list[RefactorFinding], list[RefactorFinding], frozenset[str]]:
        """Run non-type-checker local + cross-module reproofs (including their
        compact-family prewarms) in forked children concurrently with stateful
        in-process detectors (e.g. incremental mypy) in the parent."""

        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        stage0_prewarm = _ACTIVE_STAGE0_PREWARM.get()
        pure_families: tuple[type[CollectedFamily], ...] = tuple(
            dict.fromkeys(
                family
                for dt in pooled_cross
                if issubclass(dt, CompactModuleProjectionDetectorMixin)
                and dt.pure_compact_projection_function
                for family in dt.compact_projection_families()
            )
        )
        # Fast path when speculative stage-0 prewarm already computed compact
        # families and per-module findings: install them in the parent before
        # forking so direct child workers share the prewarmed batches and class
        # index via copy-on-write with zero nested grandchild forks and while
        # the parent overlaps mypy + one pooled shard.
        if stage0_prewarm and changed_or_created and (per_module_types or pure_families):
            prewarmed_parent: dict[
                str,
                tuple[
                    str,
                    dict[type[CollectedFamily], tuple[tuple[object, ...], str]],
                    list[RefactorFinding],
                ],
            ] = {}
            for pw in stage0_prewarm:
                pw_entries = pw.read_entries()
                if pw_entries:
                    prewarmed_parent.update(pw_entries)
            if prewarmed_parent:
                wanted_local_ids = frozenset(
                    dt.effective_detector_id() for dt in per_module_types
                )
                parent_local: list[RefactorFinding] = []
                parent_misses: list[ParsedModule] = []
                for module in changed_or_created:
                    hit = prewarmed_parent.get(module.file_path)
                    if (
                        hit is not None
                        and hit[0] == module.source
                        and all(fam in hit[1] for fam in pure_families)
                    ):
                        for fam in pure_families:
                            items, sig = hit[1][fam]
                            module.install_family_batch(fam, items, sig)
                        if wanted_local_ids:
                            parent_local.extend(
                                f
                                for f in hit[2]
                                if f.detector_id in wanted_local_ids
                            )
                    else:
                        parent_misses.append(module)
                if len(parent_misses) <= 2:
                    if parent_misses:
                        parent_local.extend(
                            prewarm_compact_families_and_analyze_per_module(
                                ParsedModuleSet.of(tuple(parent_misses)),
                                self.config,
                                per_module_types=per_module_types,
                                families=pure_families,
                                analysis_workers=1,
                            )
                        )
                    dirty_pooled, skipped_ids = self._partition_unchanged_cross_detectors(
                        before_by_path=before_by_path,
                        removed_paths=removed_paths,
                        changed_or_created=changed_or_created,
                        cross_detectors=pooled_cross,
                        analysis_workers=1,
                    )
                    if dirty_pooled:
                        groups = self._partition_dirty_pooled_groups(
                            dirty_pooled,
                            three_way=False,
                        )
                        scan.warm_compact_class_index()
                        direct_children: dict[int, tuple[int, bytearray]] = {}
                        reap_pids: list[int] = []
                        sys.stdout.flush()
                        sys.stderr.flush()
                        try:
                            for group in groups:
                                sub_r, sub_w = os.pipe()
                                _enlarge_pipe(sub_w)
                                sub_pid = os.fork()
                                if sub_pid == 0:
                                    os.close(sub_r)
                                    for open_fd in list(direct_children):
                                        os.close(open_fd)
                                    gc.disable()
                                    try:
                                        try:
                                            sub_findings = analyze_detector_types(
                                                scan.modules,
                                                self.config,
                                                detector_types=group,
                                                analysis_workers=1,
                                            )
                                            sub_payload = pickle.dumps(
                                                (True, sub_findings)
                                            )
                                        except BaseException:  # noqa: BLE001
                                            sub_payload = pickle.dumps(
                                                (False, traceback.format_exc())
                                            )
                                        with os.fdopen(sub_w, "wb") as out:
                                            out.write(sub_payload)
                                    finally:
                                        os._exit(0)
                                os.close(sub_w)
                                direct_children[sub_r] = (sub_pid, bytearray())
                            if (
                                TypeCheckerSession.has_active_incremental()
                                and any(
                                    dt.prefers_in_process_execution()
                                    for dt in in_process_cross
                                )
                            ):
                                TypeCheckerSession.started(
                                    SourceTexts(tuple(scan.modules))
                                )
                            in_process_findings = analyze_detector_types(
                                scan.modules,
                                self.config,
                                detector_types=in_process_cross,
                                analysis_workers=1,
                            )
                            pooled_findings: list[RefactorFinding] = []
                            raw_payloads: list[bytes] = []
                            with selectors.DefaultSelector() as sub_sel:
                                for sfd in direct_children:
                                    sub_sel.register(sfd, selectors.EVENT_READ)
                                while direct_children:
                                    for skey, _ in sub_sel.select():
                                        sfd = skey.fd
                                        spid, sbuf = direct_children[sfd]
                                        schunk = os.read(sfd, 1 << 20)
                                        if schunk:
                                            sbuf += schunk
                                            continue
                                        sub_sel.unregister(sfd)
                                        os.close(sfd)
                                        del direct_children[sfd]
                                        reap_pids.append(spid)
                                        raw_payloads.append(bytes(sbuf))
                            for raw_sub in raw_payloads:
                                sub_ok, sub_val = pickle.loads(raw_sub)
                                if not sub_ok:
                                    raise RuntimeError(
                                        f"direct exact reproof worker failed:\n{sub_val}"
                                    )
                                pooled_findings.extend(sub_val)
                        finally:
                            for sfd, (spid, _sbuf) in direct_children.items():
                                os.close(sfd)
                                try:
                                    os.kill(spid, signal.SIGTERM)
                                except ProcessLookupError:
                                    pass
                                os.waitpid(spid, 0)
                            for spid in reap_pids:
                                ScanCache.defer_child_reap(spid)
                            if gc_was_enabled:
                                gc.enable()
                        return (
                            parent_local,
                            [*in_process_findings, *pooled_findings],
                            skipped_ids,
                        )
                    if (
                        TypeCheckerSession.has_active_incremental()
                        and any(
                            dt.prefers_in_process_execution()
                            for dt in in_process_cross
                        )
                    ):
                        TypeCheckerSession.started(SourceTexts(tuple(scan.modules)))
                    in_process_findings = analyze_detector_types(
                        scan.modules,
                        self.config,
                        detector_types=in_process_cross,
                        analysis_workers=1,
                    )
                    if gc_was_enabled:
                        gc.enable()
                    return (
                        parent_local,
                        list(in_process_findings),
                        skipped_ids,
                    )

        reader, writer = os.pipe()
        _enlarge_pipe(writer)
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            os.close(reader)
            gc.disable()
            try:
                try:
                    pooled_workers = self._pooled_exact_reproof_workers(
                        effective_workers
                    )
                    local: list[RefactorFinding] = []
                    remaining_changed = changed_or_created
                    if (
                        stage0_prewarm
                        and changed_or_created
                        and (per_module_types or pure_families)
                    ):
                        prewarmed: dict[
                            str,
                            tuple[
                                str,
                                dict[
                                    type[CollectedFamily],
                                    tuple[tuple[object, ...], str],
                                ],
                                list[RefactorFinding],
                            ],
                        ] = {}
                        for pw in stage0_prewarm:
                            pw_entries = pw.read_entries()
                            if pw_entries:
                                prewarmed.update(pw_entries)
                        if prewarmed:
                            wanted_local_ids = frozenset(
                                dt.effective_detector_id() for dt in per_module_types
                            )
                            misses: list[ParsedModule] = []
                            for module in changed_or_created:
                                hit = prewarmed.get(module.file_path)
                                if (
                                    hit is not None
                                    and hit[0] == module.source
                                    and all(fam in hit[1] for fam in pure_families)
                                ):
                                    for fam in pure_families:
                                        items, sig = hit[1][fam]
                                        module.install_family_batch(fam, items, sig)
                                    if wanted_local_ids:
                                        local.extend(
                                            f
                                            for f in hit[2]
                                            if f.detector_id in wanted_local_ids
                                        )
                                else:
                                    misses.append(module)
                            remaining_changed = tuple(misses)
                    if remaining_changed and (per_module_types or pure_families):
                        local.extend(
                            prewarm_compact_families_and_analyze_per_module(
                                ParsedModuleSet.of(remaining_changed),
                                self.config,
                                per_module_types=per_module_types,
                                families=pure_families,
                                analysis_workers=(
                                    max(pooled_workers, 2)
                                    if len(remaining_changed) >= 8
                                    else pooled_workers
                                ),
                            )
                        )
                    dirty_pooled, skipped_ids = self._partition_unchanged_cross_detectors(
                        before_by_path=before_by_path,
                        removed_paths=removed_paths,
                        changed_or_created=changed_or_created,
                        cross_detectors=pooled_cross,
                        analysis_workers=1,
                    )
                    if dirty_pooled:
                        # Re-query live shared worker budget after prewarm_local:
                        # peer plays may have finished while prewarm ran, freeing
                        # cores for the remaining cross-module detectors.
                        live_pooled_workers = self._pooled_exact_reproof_workers(
                            self.effective_analysis_workers()
                        )
                        if len(changed_or_created) >= 8:
                            live_pooled_workers = max(live_pooled_workers, 2)
                        groups = (
                            self._partition_dirty_pooled_groups(
                                dirty_pooled,
                                three_way=live_pooled_workers >= 3,
                            )
                            if live_pooled_workers >= 2
                            else (dirty_pooled,)
                        )
                        if len(groups) >= 2:
                            scan.warm_compact_class_index()
                            sub_groups = groups[:-1]
                            local_group = groups[-1]
                            sub_workers: dict[int, tuple[int, bytearray]] = {}
                            sub_reap_pids: list[int] = []
                            for group in sub_groups:
                                sub_r, sub_w = os.pipe()
                                _enlarge_pipe(sub_w)
                                sub_pid = os.fork()
                                if sub_pid == 0:
                                    os.close(sub_r)
                                    os.close(writer)
                                    for open_fd in list(sub_workers):
                                        os.close(open_fd)
                                    gc.disable()
                                    try:
                                        try:
                                            sub_findings = analyze_detector_types(
                                                scan.modules,
                                                self.config,
                                                detector_types=group,
                                                analysis_workers=1,
                                            )
                                            sub_payload = pickle.dumps((True, sub_findings))
                                        except BaseException:  # noqa: BLE001
                                            sub_payload = pickle.dumps(
                                                (False, traceback.format_exc())
                                            )
                                        with os.fdopen(sub_w, "wb") as out:
                                            out.write(sub_payload)
                                    finally:
                                        os._exit(0)
                                os.close(sub_w)
                                sub_workers[sub_r] = (sub_pid, bytearray())
                            pooled = list(
                                analyze_detector_types(
                                    scan.modules,
                                    self.config,
                                    detector_types=local_group,
                                    analysis_workers=1,
                                )
                            )
                            try:
                                sub_raw_payloads: list[bytes] = []
                                with selectors.DefaultSelector() as sub_sel:
                                    for sfd in sub_workers:
                                        sub_sel.register(sfd, selectors.EVENT_READ)
                                    while sub_workers:
                                        for skey, _ in sub_sel.select():
                                            sfd = skey.fd
                                            spid, sbuf = sub_workers[sfd]
                                            schunk = os.read(sfd, 1 << 20)
                                            if schunk:
                                                sbuf += schunk
                                                continue
                                            sub_sel.unregister(sfd)
                                            os.close(sfd)
                                            del sub_workers[sfd]
                                            sub_reap_pids.append(spid)
                                            sub_raw_payloads.append(bytes(sbuf))
                                for sub_raw in sub_raw_payloads:
                                    sub_ok, sub_val = pickle.loads(sub_raw)
                                    if not sub_ok:
                                        raise RuntimeError(
                                            f"split exact reproof worker failed:\n{sub_val}"
                                        )
                                    pooled.extend(sub_val)
                            finally:
                                for sfd, (spid, _sbuf) in sub_workers.items():
                                    os.close(sfd)
                                    try:
                                        os.kill(spid, signal.SIGTERM)
                                    except ProcessLookupError:
                                        pass
                                    os.waitpid(spid, 0)
                                for spid in sub_reap_pids:
                                    ScanCache.defer_child_reap(spid)
                        else:
                            pooled = analyze_detector_types(
                                scan.modules,
                                self.config,
                                detector_types=dirty_pooled,
                                analysis_workers=live_pooled_workers,
                            )
                    else:
                        pooled = []
                    changed_projections = {
                        module.file_path: (
                            (b := module.family_batch(CompactModuleClassProjectionFamily)).items,
                            b.content_signature,
                        )
                        for module in changed_or_created
                        if module.has_family_batch(CompactModuleClassProjectionFamily)
                    }
                    payload = pickle.dumps(
                        (True, (local, pooled, skipped_ids, changed_projections))
                    )
                except BaseException:  # noqa: BLE001
                    payload = pickle.dumps((False, traceback.format_exc()))
                with os.fdopen(writer, "wb") as out:
                    out.write(payload)
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os._exit(0)
        os.close(writer)
        try:
            if (
                TypeCheckerSession.has_active_incremental()
                and any(
                    dt.prefers_in_process_execution() for dt in in_process_cross
                )
            ):
                # Sync the full changed corpus once (including files without
                # ForeignAbsenceSite) so a parallel split covers every edited
                # module and follow-up score(end) hits zero changes without
                # flushing a deferred split delta.
                TypeCheckerSession.started(SourceTexts(tuple(scan.modules)))
            in_process_findings = analyze_detector_types(
                scan.modules,
                self.config,
                detector_types=in_process_cross,
                analysis_workers=1,
            )
            chunks: list[bytes] = []
            while chunk := os.read(reader, 1 << 20):
                chunks.append(chunk)
        except BaseException:
            os.close(reader)
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            if gc_was_enabled:
                gc.enable()
            raise
        os.close(reader)
        if gc_was_enabled:
            gc.enable()
        raw = b"".join(chunks)
        if not raw:
            _, status = os.waitpid(pid, 0)
            raise RuntimeError(
                f"exact reproof worker exited without findings (wait status {status})"
            )
        ScanCache.defer_child_reap(pid)
        ok, value = pickle.loads(raw)
        if not ok:
            raise RuntimeError(f"exact reproof worker failed:\n{value}")
        local_findings, pooled_findings, skipped_ids, changed_projections = value
        if changed_projections:
            modules_by_path = {module.file_path: module for module in changed_or_created}
            for file_path, (items, sig) in changed_projections.items():
                module = modules_by_path.get(file_path)
                if module is not None:
                    module.install_family_batch(CompactModuleClassProjectionFamily, items, sig)
        return local_findings, [*in_process_findings, *pooled_findings], skipped_ids

    def certified(self, scan: CodemodWorkflowScan) -> CodemodWorkflowScan:
        """The scan a terminal state and its report are judged on, as the
        concept's stage proof declares it."""

        return self.migration_type.stage_proof.certified(self, scan)

    def report_scoped_findings(
        self,
        findings: Iterable[RefactorFinding],
    ) -> list[RefactorFinding]:
        scoped = AnalysisPathScope(
            analysis_roots=self.roots,
            report_roots=self.report_roots,
        ).filter_findings(list(findings))
        if self.owner_picks is None:
            return scoped
        return self.owner_picks.applied(scoped)[0]

    def run(self) -> CodemodRefactorGoalReport:
        with ScanCache.scope():
            with self.progress.phase("starting scan") as details:
                starting_scan = self.starting_scan()
                details.append(f"{len(starting_scan.findings)} findings")
            register_base_modules_for_class_digests(starting_scan.modules)
            if self.owner_picks is not None:
                starting_scan = replace(
                    starting_scan,
                    findings=self.owner_picks.applied(starting_scan.findings)[0],
                )
            runner = self
            if runner.initial_scan is None and starting_scan.scan_mode.exact:
                runner = replace(runner, initial_scan=starting_scan)
            report = runner.proved_run(starting_scan)
            if self.owner_picks is None:
                return report
            return replace(
                report, owner_picks=self.owner_picks.applied(starting_scan.findings)[1]
            )

    def proved_run(self, starting_scan: CodemodWorkflowScan) -> CodemodRefactorGoalReport:
        trajectory_proof = self.prove_trajectory(starting_scan)
        if not trajectory_proof.status.proved:
            return self.report(
                (),
                starting_scan,
                trajectory_proof.status.stop_reason,
                trajectory_proof,
            )
        terminal = trajectory_proof.proved_terminal
        if not terminal.stages:
            return self.report(
                (),
                terminal.state.scan,
                terminal.stop_reason,
                trajectory_proof,
            )
        return self.achieved_report(
            terminal=terminal,
            trajectory_proof=trajectory_proof,
        )

    def prove_trajectory(
        self,
        starting_scan: CodemodWorkflowScan,
    ) -> CodemodRefactorTrajectoryProof:
        """Exhaust exact reachable source states without ranking local moves."""

        budget = replace(
            self.trajectory_budget,
            max_depth=self.migration_type.trajectory_depth(
                len(self.target_findings(starting_scan)),
                self.trajectory_budget.max_depth,
            ),
        )
        initial_state = CodemodRefactorTrajectoryState(scan=starting_scan)
        pending: deque[_PendingTrajectoryEntry] = deque(
            (_ReadyTrajectoryEntry(initial_state),)
        )
        visited_source_state_ids = {initial_state.source_state_id}
        terminals_by_source_state_id: dict[
            str,
            CodemodRefactorTrajectoryTerminal,
        ] = {}
        guard_rejected_terminals: list[CodemodRefactorGuardRejectedTerminal] = []
        unjustified_debt_terminals: list[CodemodRefactorUnjustifiedDebtTerminal] = []
        dead_ends: list[CodemodRefactorTrajectoryDeadEnd] = []
        partial_terminals: list[CodemodRefactorPartialTerminal] = []
        budget_prefixes: list[CodemodRefactorBudgetPrefix] = []
        obstacles: list[CodemodRefactorTrajectoryObstacle] = []
        transition_count = 0

        def settle_dead_end(
            state: CodemodRefactorTrajectoryState,
            class_plan_report: FindingRecipeClassPlanReport,
        ) -> None:
            with self.progress.phase(f"depth {state.depth} settle") as details:
                settled = self.partial_terminal_or_dead_end(
                    starting_scan, state, class_plan_report
                )
                details.append(type(settled).__name__)
            if isinstance(settled, CodemodRefactorPartialTerminal):
                partial_terminals.append(settled)
            else:
                dead_ends.append(settled)

        preplanned: dict[str, tuple[int, int]] = {}
        stage_prewarms: list[_Stage0Prewarm] = []
        stage_tokens: list[object] = []
        stage1_followup_sent = False

        def _open_background_fds() -> tuple[int, ...]:
            fds: list[int] = [fd for fd, _pid in preplanned.values()]
            for queued_entry in pending:
                fds.extend(queued_entry.open_fds())
            return tuple(fds)

        def _maybe_preplan_next_sibling(current_depth: int) -> None:
            if (
                not sys.platform.startswith("linux")
                or not pending
                or current_depth >= budget.max_depth
            ):
                return
            next_state = pending[0].ready_state_for_preplan()
            if (
                next_state is None
                or next_state.depth != current_depth
                or next_state.source_state_id in preplanned
                or len(next_state.scan.modules) < 16
            ):
                return
            next_targets = self.target_findings(next_state.scan)
            if not next_targets:
                return
            gc_was_enabled = gc.isenabled()
            if gc_was_enabled:
                gc.disable()
            sys.stdout.flush()
            sys.stderr.flush()
            bg_fds = _open_background_fds()
            reader, writer = os.pipe()
            _enlarge_pipe(writer)
            pid = os.fork()
            if pid == 0:
                os.close(reader)
                for p_fd in bg_fds:
                    os.close(p_fd)
                gc.disable()
                try:
                    try:
                        next_plan = next_state.scan.source_snapshot.plan_from_findings(
                            next_targets,
                            frontier_budget=budget.recipe_frontier,
                        )
                        next_frontier = next_plan.trajectory_frontier
                        branch_summaries = tuple(
                            (
                                branch_number,
                                branch.assessment,
                                bool(
                                    branch.document_simulation.simulation.changed_file_paths
                                ),
                                branch.document_simulation.after_snapshot_projection.source_state_id,
                                branch.document_simulation.document,
                            )
                            for branch_number, branch in enumerate(
                                next_frontier.branches, start=1
                            )
                        )
                        payload = pickle.dumps(
                            (
                                True,
                                (
                                    next_plan.document,
                                    next_plan.report,
                                    next_frontier.complete,
                                    next_frontier.obstacles,
                                    branch_summaries,
                                ),
                            )
                        )
                    except BaseException:  # noqa: BLE001
                        payload = pickle.dumps((False, traceback.format_exc()))
                    with os.fdopen(writer, "wb") as out:
                        out.write(payload)
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(0)
            os.close(writer)
            if gc_was_enabled:
                gc.enable()
            preplanned[next_state.source_state_id] = (reader, pid)

        def _collect_preplanned(
            source_state_id: str,
        ) -> tuple[
            CodemodPlanDocument,
            FindingRecipeSynthesisReport,
            bool,
            tuple[FindingRecipeTrajectoryObstacle, ...],
            tuple[tuple[int, FindingRecipeSetAssessment, bool, str, CodemodPlanDocument], ...],
        ]:
            reader, pid = preplanned.pop(source_state_id)
            buf = bytearray()
            try:
                while True:
                    chunk = os.read(reader, 1 << 20)
                    if not chunk:
                        break
                    buf += chunk
            finally:
                os.close(reader)
                ScanCache.defer_child_reap(pid)
            if not buf:
                raise RuntimeError("preplanned trajectory worker exited without result")
            ok, payload_val = pickle.loads(bytes(buf))
            if not ok:
                raise RuntimeError(f"preplanned trajectory worker failed:\n{payload_val}")
            return payload_val

        try:
            while pending:
                state = pending.popleft().materialize(self, preplanned)
                active_scan = state.scan
                with self.progress.phase(f"depth {state.depth} targets") as details:
                    target_findings = self.target_findings(active_scan)
                    details.append(f"{len(target_findings)} targets")
                if not target_findings:
                    active_scan = self.certified(active_scan)
                    target_findings = self.target_findings(active_scan)
                    state = replace(state, scan=active_scan)
                    if not target_findings:
                        finding_class_delta = CodemodFindingClassDelta.from_findings(
                            active_scan.covered_findings(starting_scan.findings),
                            tuple(active_scan.findings),
                        )
                        terminal_rejected = False
                        unjustified = self.migration_type.stage_proof.unjustified(
                            finding_class_delta.increased_changes
                        )
                        if unjustified:
                            unjustified_debt_terminals.append(
                                CodemodRefactorUnjustifiedDebtTerminal(
                                    state=state,
                                    finding_class_changes=unjustified,
                                )
                            )
                            terminal_rejected = True
                        terminal_guard_report = self.terminal_guard_report(active_scan)
                        if not terminal_guard_report.is_clean:
                            guard_rejected_terminals.append(
                                CodemodRefactorGuardRejectedTerminal(
                                    state=state,
                                    guard_report=terminal_guard_report,
                                )
                            )
                            terminal_rejected = True
                        if not terminal_rejected:
                            terminals_by_source_state_id[state.source_state_id] = (
                                CodemodRefactorTrajectoryTerminal(
                                    state,
                                    terminal_guard_report,
                                )
                            )
                        continue

                _maybe_preplan_next_sibling(state.depth)
                if state.source_state_id in preplanned:
                    with self.progress.phase(f"depth {state.depth} plan") as details:
                        (
                            pre_document,
                            pre_report,
                            frontier_complete,
                            frontier_obstacles,
                            branch_summaries,
                        ) = _collect_preplanned(state.source_state_id)
                        details.append(f"{len(branch_summaries)} branches")
                    if not frontier_complete:
                        obstacles.append(
                            CodemodRefactorRecipeFrontierObstacle(
                                source_state_id=state.source_state_id,
                                depth=state.depth,
                                recipe_obstacles=frontier_obstacles,
                            )
                        )
                        continue
                    if not branch_summaries:
                        rebuilt_plan = FindingRecipePlan(
                            document=pre_document,
                            trajectory_frontier=FindingRecipeTrajectoryFrontier(
                                branches=(),
                                complete=frontier_complete,
                                obstacles=frontier_obstacles,
                            ),
                            report=pre_report,
                        )
                        class_plan_report = FindingRecipeClassPlanReport.from_finding_plan(
                            target_findings,
                            root=self.class_plan_root(),
                            finding_plan=rebuilt_plan,
                        )
                        settle_dead_end(state, class_plan_report)
                        continue
                    valid_transition_count = 0
                    analyzed_rewritten_source_digests: set[str] = set()
                    reproof_branches: list[tuple[int, CodemodPlanDocumentSimulation]] = []
                    reproof_complete_flags: list[bool] = []
                    rebuilt_branches: list[FindingRecipeTrajectoryBranch] = []
                    for (
                        branch_number,
                        branch_assessment,
                        has_changes,
                        after_state_id,
                        document,
                    ) in branch_summaries:
                        if not has_changes:
                            continue
                        valid_transition_count += 1
                        transition_count += 1
                        rewritten_source_digest = branch_assessment.rewritten_source_digest
                        if rewritten_source_digest in analyzed_rewritten_source_digests:
                            continue
                        analyzed_rewritten_source_digests.add(rewritten_source_digest)
                        if after_state_id in visited_source_state_ids:
                            continue
                        simulation = document.simulate(active_scan.source_snapshot)
                        reproof_branches.append((branch_number, simulation))
                        reproof_complete_flags.append(
                            len(branch_assessment.candidate_indices)
                            == len(target_findings)
                        )
                        rebuilt_branches.append(
                            FindingRecipeTrajectoryBranch(
                                assessment=branch_assessment,
                                document_simulation=simulation,
                            )
                        )
                    total_branch_count = len(branch_summaries)
                    if reproof_branches or valid_transition_count == 0:
                        rebuilt_plan = FindingRecipePlan(
                            document=pre_document,
                            trajectory_frontier=FindingRecipeTrajectoryFrontier(
                                branches=tuple(rebuilt_branches),
                                complete=frontier_complete,
                                obstacles=frontier_obstacles,
                            ),
                            report=pre_report,
                        )
                        class_plan_report = FindingRecipeClassPlanReport.from_finding_plan(
                            target_findings,
                            root=self.class_plan_root(),
                            finding_plan=rebuilt_plan,
                        )
                    else:
                        class_plan_report = cast(FindingRecipeClassPlanReport, None)
                else:
                    snapshot = active_scan.source_snapshot
                    with self.progress.phase(f"depth {state.depth} plan") as details:
                        plan = snapshot.plan_from_findings(
                            target_findings,
                            frontier_budget=budget.recipe_frontier,
                        )
                        details.append(
                            f"{len(plan.trajectory_frontier.branches)} branches"
                        )
                    class_plan_report = FindingRecipeClassPlanReport.from_finding_plan(
                        target_findings,
                        root=self.class_plan_root(),
                        finding_plan=plan,
                    )
                    frontier = plan.trajectory_frontier
                    if not frontier.complete:
                        obstacles.append(
                            CodemodRefactorRecipeFrontierObstacle(
                                source_state_id=state.source_state_id,
                                depth=state.depth,
                                recipe_obstacles=frontier.obstacles,
                            )
                        )
                        continue
                    if not frontier.branches:
                        settle_dead_end(state, class_plan_report)
                        continue
                    if state.depth >= budget.max_depth:
                        obstacles.append(
                            CodemodRefactorDepthBudgetObstacle(
                                source_state_id=state.source_state_id,
                                depth=state.depth,
                                max_depth=budget.max_depth,
                            )
                        )
                        with self.progress.phase(f"depth {state.depth} prefix") as details:
                            settlement = self.exact_settlement(starting_scan, state)
                            details.append(settlement.rejection or "clean")
                        if not settlement.rejection:
                            budget_prefixes.append(
                                CodemodRefactorBudgetPrefix(
                                    state=replace(state, scan=settlement.scan),
                                    guard_report=settlement.guard_report,
                                    remaining_target_ids=tuple(
                                        sorted(
                                            finding.stable_id
                                            for finding in self.target_findings(
                                                settlement.scan
                                            )
                                        )
                                    ),
                                )
                            )
                        continue

                    valid_transition_count = 0
                    analyzed_rewritten_source_digests = set()
                    reproof_branches = []
                    reproof_complete_flags = []
                    for branch_number, branch in enumerate(frontier.branches, start=1):
                        simulation = branch.document_simulation
                        if not simulation.simulation.changed_file_paths:
                            continue
                        valid_transition_count += 1
                        transition_count += 1
                        rewritten_source_digest = branch.assessment.rewritten_source_digest
                        if rewritten_source_digest in analyzed_rewritten_source_digests:
                            continue
                        analyzed_rewritten_source_digests.add(rewritten_source_digest)
                        if (
                            state.depth == 0
                            and len(visited_source_state_ids) == 1
                            and (
                                bool(simulation.simulation.deleted_file_paths)
                                or bool(simulation.simulation.text_file_rewrites)
                                or any(
                                    active_scan.sources_by_file_path.get(path) != src
                                    for path, src in simulation.simulation.rewritten_sources.items()
                                )
                            )
                        ):
                            pass
                        elif (
                            simulation.after_snapshot_projection.source_state_id
                            in visited_source_state_ids
                        ):
                            continue
                        reproof_branches.append((branch_number, simulation))
                        reproof_complete_flags.append(
                            len(branch.assessment.candidate_indices)
                            == len(target_findings)
                        )
                    total_branch_count = len(frontier.branches)
                if (
                    state.depth == 0
                    and reproof_branches
                    and (
                        self.effective_analysis_workers() >= 2
                        or len(reproof_branches) >= 2
                    )
                    and len(reproof_branches[0][1].simulation.changed_file_paths) >= 3
                ):
                    stage0_sim = reproof_branches[0][1]
                    if TypeCheckerSession.has_active_incremental():
                        TypeCheckerSession.start_active_speculative_sync(
                            SourceTexts(
                                tuple(stage0_sim.required_after_snapshot.parsed_modules)
                            )
                        )
                    if (
                        not stage_prewarms
                        and budget.max_depth >= 2
                        and self.migration_type.stage_proof.prewarms_full_rescan
                    ):
                        stage0_changed_paths = frozenset(
                            stage0_sim.simulation.changed_file_paths
                        )
                        stage0_modules = tuple(
                            module
                            for module in stage0_sim.required_after_snapshot.parsed_modules
                            if module.file_path in stage0_changed_paths
                        )
                        pw0 = _Stage0Prewarm.start(
                            stage0_modules,
                            self.config,
                            close_fds=_open_background_fds(),
                        )
                        if pw0 is not None:
                            stage_prewarms.append(pw0)
                            stage_tokens.append(
                                _ACTIVE_STAGE0_PREWARM.set(tuple(stage_prewarms))
                            )
                elif (
                    state.depth == 1
                    and not stage1_followup_sent
                    and reproof_branches
                    and (
                        self.effective_analysis_workers() >= 2
                        or bool(stage_prewarms)
                    )
                    and budget.max_depth >= 2
                    and self.migration_type.stage_proof.prewarms_full_rescan
                ):
                    stage1_followup_sent = True
                    stage1_sim = reproof_branches[0][1]
                    if TypeCheckerSession.has_active_incremental():
                        TypeCheckerSession.send_active_speculative_followup(
                            SourceTexts(
                                tuple(stage1_sim.required_after_snapshot.parsed_modules)
                            )
                        )
                    stage1_changed_paths = frozenset(
                        stage1_sim.simulation.changed_file_paths
                    )
                    stage1_modules = tuple(
                        module
                        for module in stage1_sim.required_after_snapshot.parsed_modules
                        if module.file_path in stage1_changed_paths
                    )
                    if len(stage1_modules) >= 3:
                        pw1 = _Stage0Prewarm.start(
                            stage1_modules,
                            self.config,
                            close_fds=_open_background_fds(),
                        )
                        if pw1 is not None:
                            stage_prewarms.append(pw1)
                            stage_tokens.append(
                                _ACTIVE_STAGE0_PREWARM.set(tuple(stage_prewarms))
                            )
                branch_entries = self._reprove_branches(
                    active_scan,
                    state,
                    class_plan_report,
                    reproof_branches,
                    target_findings,
                    depth=state.depth,
                    total_branches=total_branch_count,
                    preplan_frontier_budget=(
                        budget.recipe_frontier
                        if state.depth + 1 < budget.max_depth
                        else None
                    ),
                    complete_branch_flags=reproof_complete_flags,
                    close_fds=_open_background_fds(),
                )
                for entry in branch_entries:
                    if entry.source_state_id in visited_source_state_ids:
                        entry.cleanup()
                        continue
                    if len(visited_source_state_ids) >= budget.max_states:
                        entry.cleanup()
                        obstacles.append(
                            CodemodRefactorStateBudgetObstacle(
                                source_state_id=state.source_state_id,
                                depth=state.depth,
                                max_states=budget.max_states,
                            )
                        )
                        continue
                    visited_source_state_ids.add(entry.source_state_id)
                    pending.append(entry)
                if valid_transition_count == 0:
                    settle_dead_end(state, class_plan_report)
        finally:
            TypeCheckerSession.cancel_active_speculative_sync()
            for tok in reversed(stage_tokens):
                _ACTIVE_STAGE0_PREWARM.reset(tok)  # type: ignore[arg-type]
            for pw in stage_prewarms:
                pw.close()
            for queued_entry in pending:
                queued_entry.cleanup()
            for reader, pid in preplanned.values():
                os.close(reader)
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)

        return CodemodRefactorTrajectoryProof(
            initial_source_state_id=initial_state.source_state_id,
            budget=budget,
            visited_state_count=len(visited_source_state_ids),
            transition_count=transition_count,
            terminals=tuple(
                terminals_by_source_state_id[source_state_id]
                for source_state_id in sorted(terminals_by_source_state_id)
            ),
            guard_rejected_terminals=tuple(guard_rejected_terminals),
            unjustified_debt_terminals=tuple(unjustified_debt_terminals),
            dead_ends=tuple(dead_ends),
            obstacles=tuple(obstacles),
            partial_terminals=tuple(
                sorted(partial_terminals, key=lambda terminal: terminal.source_state_id)
            ),
            budget_prefixes=tuple(budget_prefixes),
        )

    def _reprove_branches(
        self,
        active_scan: CodemodWorkflowScan,
        parent_state: CodemodRefactorTrajectoryState,
        class_plan_report: FindingRecipeClassPlanReport,
        branches: list[tuple[int, CodemodPlanDocumentSimulation]],
        target_findings: tuple[RefactorFinding, ...],
        *,
        depth: int,
        total_branches: int,
        preplan_frontier_budget: FindingRecipeFrontierBudget | None = None,
        complete_branch_flags: Sequence[bool] = (),
        close_fds: Sequence[int] = (),
    ) -> list[_PendingTrajectoryEntry]:
        """Re-prove frontier branches, overlapping sibling branches across forked
        workers when the runner has multiple workers available.

        Branches ``1..N-1`` run in forked children and return deferred queue
        entries immediately once branch ``0`` finishes in the parent, so the
        parent advances branch ``0``'s next depth without waiting for slower
        siblings while those siblings complete both their reproof and next-depth
        preplan in the background."""

        if not branches:
            return []
        if (
            len(branches) < 2
            or not sys.platform.startswith("linux")
            or len(active_scan.modules) < 16
        ):
            results: list[_PendingTrajectoryEntry] = []
            for idx, (branch_number, simulation) in enumerate(branches):
                all_targets_covered = (
                    idx < len(complete_branch_flags) and complete_branch_flags[idx]
                )
                with self.progress.phase(
                    f"depth {depth} reproof {branch_number}/{total_branches}"
                ) as details:
                    if all_targets_covered:
                        projected = self.migration_type.stage_proof.reprove_complete_branch(
                            self,
                            lambda sim=simulation: ProvedWorkflowScan(
                                proved=sim.required_after_snapshot,
                                findings=(),
                                coverage=DeferredStageProofCoverage(
                                    (),
                                    deferred_detector_ids=(),
                                    deferred_file_paths=(),
                                ),
                            ),
                            lambda sim=simulation: self.projected_target_scan(
                                active_scan, sim, target_findings
                            ),
                        )
                    else:
                        projected = self.projected_target_scan(
                            active_scan, simulation, target_findings
                        )
                    if not self.target_findings(projected):
                        projected = self.certified(projected)
                    details.append(f"{len(projected.findings)} findings")
                stage = self.stage(
                    active_scan,
                    projected,
                    class_plan_report=class_plan_report,
                    simulation=simulation,
                )
                results.append(
                    _ReadyTrajectoryEntry(
                        CodemodRefactorTrajectoryState(
                            scan=projected,
                            stages=(*parent_state.stages, stage),
                        )
                    )
                )
            return results

        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        deferred_entries: list[_DeferredBranchEntry] = []
        want_preplan = preplan_frontier_budget is not None
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            for index in range(1, len(branches)):
                _branch_number, simulation = branches[index]
                reader, writer = os.pipe()
                _enlarge_pipe(writer)
                pre_r: int | None = None
                pre_w: int | None = None
                if want_preplan:
                    pre_r, pre_w = os.pipe()
                    _enlarge_pipe(pre_w)
                pid = os.fork()
                if pid == 0:
                    os.close(reader)
                    if pre_r is not None:
                        os.close(pre_r)
                    for open_fd in close_fds:
                        os.close(open_fd)
                    for prev_entry in deferred_entries:
                        for prev_fd in prev_entry.open_fds():
                            os.close(prev_fd)
                    gc.disable()
                    try:
                        projected: CodemodWorkflowScan | None = None
                        try:
                            projected = self.projected_target_scan(
                                active_scan, simulation, target_findings
                            )
                            changed_paths = frozenset(
                                simulation.simulation.changed_file_paths
                            )
                            changed_projections = {
                                module.file_path: (
                                    (b := module.family_batch(CompactModuleClassProjectionFamily)).items,
                                    b.content_signature,
                                )
                                for module in projected.modules
                                if module.file_path in changed_paths
                                and module.has_family_batch(
                                    CompactModuleClassProjectionFamily
                                )
                            }
                            next_targets = (
                                self.target_findings(projected)
                                if pre_w is not None
                                else ()
                            )
                            will_preplan = bool(next_targets) and pre_w is not None
                            payload = pickle.dumps(
                                (
                                    True,
                                    (
                                        projected.findings,
                                        projected.coverage,
                                        changed_projections,
                                        will_preplan,
                                    ),
                                )
                            )
                        except BaseException:  # noqa: BLE001
                            will_preplan = False
                            next_targets = ()
                            payload = pickle.dumps((False, traceback.format_exc()))
                        with os.fdopen(writer, "wb") as out:
                            out.write(payload)
                        if pre_w is not None:
                            if will_preplan and projected is not None:
                                try:
                                    next_plan = (
                                        projected.source_snapshot.plan_from_findings(
                                            next_targets,
                                            frontier_budget=preplan_frontier_budget,
                                        )
                                    )
                                    next_frontier = next_plan.trajectory_frontier
                                    branch_summaries = tuple(
                                        (
                                            branch_number,
                                            branch.assessment,
                                            bool(
                                                branch.document_simulation.simulation.changed_file_paths
                                            ),
                                            branch.document_simulation.after_snapshot_projection.source_state_id,
                                            branch.document_simulation.document,
                                        )
                                        for branch_number, branch in enumerate(
                                            next_frontier.branches, start=1
                                        )
                                    )
                                    pre_payload = pickle.dumps(
                                        (
                                            True,
                                            (
                                                next_plan.document,
                                                next_plan.report,
                                                next_frontier.complete,
                                                next_frontier.obstacles,
                                                branch_summaries,
                                            ),
                                        )
                                    )
                                except BaseException:  # noqa: BLE001
                                    pre_payload = pickle.dumps(
                                        (False, traceback.format_exc())
                                    )
                                with os.fdopen(pre_w, "wb") as out:
                                    out.write(pre_payload)
                            else:
                                os.close(pre_w)
                        sys.stdout.flush()
                        sys.stderr.flush()
                    finally:
                        os._exit(0)
                os.close(writer)
                if pre_w is not None:
                    os.close(pre_w)
                deferred_entries.append(
                    _DeferredBranchEntry(
                        source_state_id_value=simulation.after_snapshot_projection.source_state_id,
                        depth_value=depth + 1,
                        parent_scan=active_scan,
                        parent_stages=parent_state.stages,
                        class_plan_report=class_plan_report,
                        simulation=simulation,
                        reproof_reader=reader,
                        reproof_pid=pid,
                        preplan_reader=pre_r,
                    )
                )

            first_number, first_simulation = branches[0]
            with self.progress.phase(
                f"depth {depth} reproof {first_number}/{total_branches}"
            ) as details:
                first_projected = self.projected_target_scan(
                    active_scan, first_simulation, target_findings
                )
                if not self.target_findings(first_projected):
                    first_projected = self.certified(first_projected)
                details.append(f"{len(first_projected.findings)} findings")
            first_stage = self.stage(
                active_scan,
                first_projected,
                class_plan_report=class_plan_report,
                simulation=first_simulation,
            )
            first_entry = _ReadyTrajectoryEntry(
                CodemodRefactorTrajectoryState(
                    scan=first_projected,
                    stages=(*parent_state.stages, first_stage),
                )
            )
            return [first_entry, *deferred_entries]
        except BaseException:
            for entry in deferred_entries:
                entry.cleanup()
            raise
        finally:
            if gc_was_enabled:
                gc.enable()

    def terminal_guard_report(self, scan: CodemodWorkflowScan) -> ArchitectureGuardReport:
        return (
            self.guard_suite.clean_report()
            if self.guard_suite.is_empty
            else self.guard_suite.evaluate(scan.source_index, scan.sources_by_file_path)
        )

    def partial_terminal_or_dead_end(
        self,
        starting_scan: CodemodWorkflowScan,
        state: CodemodRefactorTrajectoryState,
        class_plan_report: FindingRecipeClassPlanReport,
    ) -> CodemodRefactorPartialTerminal | CodemodRefactorTrajectoryDeadEnd:
        """A state with no executable transition: a partial terminal when it earns one.

        It earns one when stages ran, the exact scan confirms the projected
        remaining targets, every one of them has a non-executable synthesis
        record, no finding class grew and the guards pass. Otherwise it stays
        a dead end that says which of those failed.
        """

        def dead_end(reason: str = "") -> CodemodRefactorTrajectoryDeadEnd:
            return CodemodRefactorTrajectoryDeadEnd(
                state=state,
                class_plan_report=class_plan_report,
                partial_rejection=reason,
            )

        if not state.stages:
            return dead_end()
        settlement = self.exact_settlement(starting_scan, state)
        if settlement.rejection:
            return dead_end(settlement.rejection)
        try:
            remaining = CodemodRefactorRemainingTargets.grouped(
                self.target_findings(settlement.scan),
                class_plan_report.finding_plan.report.records,
            )
        except ValueError as error:
            return dead_end(str(error))
        return CodemodRefactorPartialTerminal(
            state=replace(state, scan=settlement.scan),
            guard_report=settlement.guard_report,
            remaining_targets=remaining,
        )

    def exact_settlement(
        self,
        starting_scan: CodemodWorkflowScan,
        state: CodemodRefactorTrajectoryState,
    ) -> CodemodExactSettlement:
        """Rescan a projected state exactly: its targets must match the
        projection, no finding class may grow, and the guards must pass."""

        exact_scan = self.exact_scan(state.scan)
        guard_report = self.terminal_guard_report(exact_scan)
        exact_ids = sorted(f.stable_id for f in self.target_findings(exact_scan))
        projected_ids = sorted(f.stable_id for f in self.target_findings(state.scan))
        increased = CodemodFindingClassDelta.from_findings(
            tuple(starting_scan.findings), tuple(exact_scan.findings)
        ).increased_changes
        rejection = ""
        if exact_ids != projected_ids:
            rejection = "the exact scan's remaining targets differ from the projected ones"
        elif increased:
            rejection = f"it grows {len(increased)} finding class(es): " + "; ".join(
                f"{change.obligation_class.declaration.qualname} "
                f"{change.before_count}->{change.after_count} "
                f"(added {', '.join(change.added_ids)})"
                for change in increased
            )
        elif not guard_report.is_clean:
            rejection = "its architecture guards fail"
        return CodemodExactSettlement(exact_scan, guard_report, rejection)

    def stages_with_terminal_guards(
        self,
        stages: tuple[CodemodRefactorGoalStage, ...],
        terminal_guard_report: ArchitectureGuardReport,
    ) -> tuple[CodemodRefactorGoalStage, ...]:
        """Attach the proved caller guards only to the final stage."""

        if not terminal_guard_report.rules:
            return stages
        guarded_terminal = replace(
            stages[-1],
            simulation=stages[-1].simulation.with_additional_clean_guard_report(
                terminal_guard_report
            ),
        )
        return (*stages[:-1], guarded_terminal)

    def achieved_report(
        self,
        *,
        terminal: (
            CodemodRefactorTrajectoryTerminal
            | CodemodRefactorPartialTerminal
            | CodemodRefactorBudgetPrefix
        ),
        trajectory_proof: CodemodRefactorTrajectoryProof,
    ) -> CodemodRefactorGoalReport:
        """Commit a proved migration sequence once, or return its dry run."""

        guarded_stages = self.stages_with_terminal_guards(
            terminal.stages,
            terminal.guard_report,
        )
        projected_report = self.report(
            guarded_stages,
            terminal.state.scan,
            terminal.stop_reason,
            trajectory_proof,
        )
        if self.dry_run:
            return projected_report
        committed_scan = terminal.state.scan
        final_snapshot = committed_scan.source_snapshot
        if not final_snapshot.evaluate_guard_suite(
            projected_report.replay_sequence.guard_suite
        ).is_clean:
            return replace(
                projected_report,
                stop_reason=CodemodWorkflowStopReason.ARCHITECTURE_GUARD_FAILED,
            )
        apply_codemod_simulation(projected_report.proved_simulation)
        committed_target_findings = self.target_findings(committed_scan)
        applied_stages = (
            *(replace(stage, applied=True) for stage in guarded_stages[:-1]),
            guarded_stages[-1].with_applied_target_findings(committed_target_findings),
        )
        return self.report(
            applied_stages,
            committed_scan,
            terminal.stop_reason,
            trajectory_proof,
        )

    def target_findings(
        self,
        scan: CodemodWorkflowScan,
    ) -> tuple[RefactorFinding, ...]:
        """The concept's findings; with a picks file, only the picked ones, so
        no stage serves a finding nobody reviewed."""

        findings = scan.concept_findings(self.migration_type)
        if self.owner_picks is None or not self.owner_picks.restrict_to_picked:
            return findings
        picked = self.owner_picks.picked_finding_ids
        return tuple(finding for finding in findings if finding.stable_id in picked)

    def class_plan_root(self) -> Path:
        if self.roots:
            return self.roots[0]
        return Path.cwd()

    def stage(
        self,
        before_scan: CodemodWorkflowScan,
        after_scan: CodemodWorkflowScan,
        *,
        class_plan_report: FindingRecipeClassPlanReport,
        simulation: CodemodPlanDocumentSimulation,
    ) -> CodemodRefactorGoalStage:
        before_target_findings = self.target_findings(before_scan)
        after_target_findings = self.target_findings(after_scan)
        return CodemodRefactorGoalStage(
            class_plan_report=class_plan_report,
            simulation=simulation,
            progress=CodemodRefactorGoalProgress.from_findings(
                before_target_findings,
                after_target_findings,
            ),
        )

    def report(
        self,
        stages: tuple[CodemodRefactorGoalStage, ...],
        scan: CodemodWorkflowScan,
        reason: CodemodWorkflowStopReason,
        trajectory_proof: CodemodRefactorTrajectoryProof,
    ) -> CodemodRefactorGoalReport:
        verified_scan = self.certified(scan)
        return CodemodRefactorGoalReport(
            migration_type=self.migration_type,
            stages=stages,
            stop_reason=reason,
            final_finding_count=len(verified_scan.findings),
            final_finding_coverage=verified_scan.coverage,
            final_target_finding_ids=tuple(
                finding.stable_id for finding in self.target_findings(verified_scan)
            ),
            trajectory_proof=trajectory_proof,
        )


@dataclass(frozen=True)
class ProjectedScanModuleSet:
    """Parsed module set after a codemod simulation: created files in, deleted
    files out."""

    modules: tuple[ParsedModule, ...]
    simulation: CodemodSimulationReport
    roots: tuple[Path, ...] = ()

    def modules_after_projection(self) -> tuple[ParsedModule, ...]:
        deleted = frozenset(self.simulation.deleted_file_paths)
        return tuple(
            module
            for module in ParsedModuleSourceProjection(
                modules=self.modules,
                source_overlay_by_file_path=self.simulation.rewritten_sources,
                analysis_roots=self.roots,
            ).projected_modules
            if module.file_path not in deleted
        )
