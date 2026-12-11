"""Typed result and metric records used across analysis and planning.

The advisor routes all externally visible results through frozen dataclasses so the
analysis pipeline, JSON output, tests, and future docs share one stable semantic
record vocabulary.
"""

from __future__ import annotations

import hashlib
import keyword
import re
from abc import ABC, abstractmethod
from collections import Counter
from types import FrameType
from dataclasses import (
    dataclass,
    field,
    fields,
    replace,
)
from enum import StrEnum
from functools import cache
from typing import (
    TYPE_CHECKING,
    Callable,
    ClassVar,
    Self,
    TypedDict,
    Unpack,
    cast,
)

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.json_reports import (
    SemanticRecord as SemanticRecord,
)
from nominal_refactor_advisor.fresh_names import reserve_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.json_reports import (
    json_report_cached_property,
    json_report_property,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relation_factorization import (
    RelationFactorizationCertificate,
)
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.cache_checkout import checkout_identity_text
from nominal_refactor_advisor.source_identity import source_path_text

if TYPE_CHECKING:
    from nominal_refactor_advisor.codemod_runtime import (
        FindingRecipeEvaluation,
        FindingRecipeEvaluator,
    )
from nominal_refactor_advisor.taxonomy import (
    CERTIFIED,
    HIGH_CONFIDENCE,
    MEDIUM_CONFIDENCE,
    STRONG_HEURISTIC,
    CapabilityTag,
    CertificationLevel,
    ConfidenceLevel,
    ObservationTag,
)


@dataclass(frozen=True, order=True)
class NominalDeclarationIdentity(SemanticRecord):
    """Structured identity derived from one nominal Python declaration."""

    module_name: str
    qualname: str

    @classmethod
    def from_declaration(cls, declaration_type: type[object]) -> Self:
        return cls(
            module_name=declaration_type.__module__,
            qualname=declaration_type.__qualname__,
        )


class RequiredRelationIdentity(NominalDeclarationIdentity):
    """Identity of a declaration that owns one required relation."""


class RequiredRelationDeclaration(ABC):
    """Nominal declaration that owns one executable required relation."""

    @classmethod
    @abstractmethod
    def required_relation_pattern_id(cls) -> PatternId:
        """Return the pattern whose relation this declaration executes."""

        raise NotImplementedError

    @classmethod
    def required_relation_identity(cls) -> RequiredRelationIdentity:
        """Project the nominal declaration as a structured immutable identity."""

        return RequiredRelationIdentity.from_declaration(cls)


class SemanticFieldRole(StrEnum):
    """Normalized semantic role owned independently of source field spelling."""

    mixin_name: str | None
    exact_field_names: frozenset[str]
    field_name_suffixes: tuple[str, ...]
    required_carrier_coordinate: bool
    carrier_naming_role: bool

    def __new__(
        cls,
        value: str,
        exact_field_names: tuple[str, ...],
        field_name_suffixes: tuple[str, ...],
        mixin_name: str | None = None,
        required_carrier_coordinate: bool = False,
        carrier_naming_role: bool = False,
    ) -> SemanticFieldRole:
        member = str.__new__(cls, value)
        member._value_ = value
        member.exact_field_names = frozenset(exact_field_names)
        member.field_name_suffixes = field_name_suffixes
        member.mixin_name = mixin_name
        member.required_carrier_coordinate = required_carrier_coordinate
        member.carrier_naming_role = carrier_naming_role
        return member

    SOURCE_PATH = ("source_path", (), ("_path",), "SourcePathMixin", True)
    SOURCE_LINE = (
        "source_line",
        ("line", "lineno"),
        ("_line",),
        "SourceLineMixin",
        True,
    )
    OWNER_SYMBOL = ("owner_symbol", ("symbol",), ("_symbol",))
    SUBJECT_NAME = (
        "subject_name",
        ("subject_name", "class_name", "function_name"),
        (),
        None,
        False,
        True,
    )
    OBSERVED_NAME = (
        "observed_name",
        ("observed_name", "method_name", "builder_name", "export_name"),
        (),
        None,
        False,
        True,
    )
    NAME_PAYLOAD = (
        "name_payload",
        ("name",),
        ("_name",),
        "PrimaryNameMixin",
        False,
        True,
    )
    NAME_FAMILY = (
        "name_family",
        ("name_family",),
        ("_names",),
        "NameFamilyMixin",
        False,
        True,
    )

    def matches_field_name(self, field_name: str) -> bool:
        """Return whether one source field spells this semantic role."""

        return field_name in self.exact_field_names or field_name.endswith(
            self.field_name_suffixes
        )

    @classmethod
    def for_field_name(cls, field_name: str) -> tuple[SemanticFieldRole, ...]:
        """Derive every overlapping semantic role for one source field."""

        return tuple(role for role in cls if role.matches_field_name(field_name))

    @classmethod
    def required_carrier_coordinates(cls) -> frozenset[SemanticFieldRole]:
        return frozenset(role for role in cls if role.required_carrier_coordinate)

    @classmethod
    def carrier_naming_roles(cls) -> frozenset[SemanticFieldRole]:
        return frozenset(role for role in cls if role.carrier_naming_role)

    @classmethod
    def mixin_roles(cls) -> tuple[SemanticFieldRole, ...]:
        """Return roles whose reusable nominal mixin is declaration-owned."""

        return tuple(role for role in cls if role.mixin_name is not None)

    def require_mixin_name(self) -> str:
        """Return this role's mixin owner or fail on a non-mixin role."""

        if self.mixin_name is None:
            raise TypeError(f"Semantic role {self.value!r} does not own a mixin.")
        return self.mixin_name


class EnvironmentReadKind(StrEnum):
    """Direct Python environment access forms recognized by analysis."""

    GETENV = "getenv"
    ENVIRON_GET = "environ.get"
    ENVIRON_SUBSCRIPT = "environ[...]"

    @property
    def os_member_name(self) -> str:
        return self.value.partition(".")[0].partition("[")[0]

    @property
    def method_name(self) -> str | None:
        _owner, separator, method_name = self.value.partition(".")
        return method_name if separator else None


@dataclass(frozen=True)
class SourceLineReference:
    """One source file and line reference shared by source evidence records."""

    file_path: str
    line: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "file_path", source_path_text(self.file_path))

    @property
    def line_reference(self) -> SourceLineReference:
        """This file and line alone, apart from whatever else a subclass records."""

        return SourceLineReference(file_path=self.file_path, line=self.line)

    @classmethod
    def of_frame(cls, frame: FrameType) -> Self:
        """Where `frame` is executing: its code's file and its current line."""
        return cls(frame.f_code.co_filename, frame.f_lineno)


@dataclass(frozen=True)
class EvidenceSymbol(SemanticRecord):
    """Structured view of a detector evidence symbol."""

    value: str

    @property
    def subject(self) -> str:
        return self.value.split(":", 1)[0]


@dataclass(frozen=True)
class SourceLocation(SourceLineReference, SemanticRecord):
    """One evidence site in source code."""

    symbol: str

    @property
    def subject_symbol(self) -> str:
        return EvidenceSymbol(self.symbol).subject

    @property
    def subject_key(self) -> str:
        """The file and symbol this evidence sits in, without its line; the file
        as it sits in its checkout, so every worktree names one finding alike."""

        return f"{checkout_identity_text(self.file_path)}::{self.symbol}"

@dataclass(frozen=True)
class SourceLocationZipDescriptorShape(SemanticRecord):
    """Shared schema for zipped source-location descriptor declarations."""

    line_numbers_attribute_name: str
    symbol_names_attribute_name: str


@cache
def stable_source_location_id(source_location: SourceLocation) -> str:
    """Return a compact, repeatable id for one source evidence coordinate."""

    payload = (
        f"{checkout_identity_text(source_location.file_path)}:"
        f"{source_location.line}:{source_location.symbol}"
    )
    return hashlib.blake2s(payload.encode("utf-8"), digest_size=5).hexdigest()


@dataclass(frozen=True)
class ImpactDelta(SemanticRecord):
    """Finding-local compression delta, not a refactor action recommendation."""

    lower_bound_removable_loc: int = 0
    upper_bound_removable_loc: int = 0
    loci_of_change_before: int = 0
    loci_of_change_after: int = 0
    repeated_mappings_centralized: int = 0
    dispatch_sites_eliminated: int = 0
    registration_sites_removed: int = 0
    shared_algorithm_sites_centralized: int = 0
    description_length_before: int = 0
    description_length_after: int = 0
    description_length_savings: int = 0

    def __add__(self, other: ImpactDelta) -> ImpactDelta:
        return ImpactDelta(
            lower_bound_removable_loc=self.lower_bound_removable_loc
            + other.lower_bound_removable_loc,
            upper_bound_removable_loc=self.upper_bound_removable_loc
            + other.upper_bound_removable_loc,
            loci_of_change_before=self.loci_of_change_before
            + other.loci_of_change_before,
            loci_of_change_after=self.loci_of_change_after + other.loci_of_change_after,
            repeated_mappings_centralized=self.repeated_mappings_centralized
            + other.repeated_mappings_centralized,
            dispatch_sites_eliminated=self.dispatch_sites_eliminated
            + other.dispatch_sites_eliminated,
            registration_sites_removed=self.registration_sites_removed
            + other.registration_sites_removed,
            shared_algorithm_sites_centralized=self.shared_algorithm_sites_centralized
            + other.shared_algorithm_sites_centralized,
            description_length_before=self.description_length_before
            + other.description_length_before,
            description_length_after=self.description_length_after
            + other.description_length_after,
            description_length_savings=self.description_length_savings
            + other.description_length_savings,
        )

    @classmethod
    def from_repeated_mapping_family(
        cls, owner_count: int, repeated_component_count: int
    ) -> ImpactDelta:
        removable = max((owner_count - 1) * repeated_component_count, 0)
        return cls(
            lower_bound_removable_loc=removable,
            upper_bound_removable_loc=removable,
            loci_of_change_before=owner_count,
            loci_of_change_after=1,
            repeated_mappings_centralized=removable,
        )


@dataclass(frozen=True)
class OutcomeEstimate(ImpactDelta):
    pass


class CheckoutPathField(ABC):
    """Metadata a metrics field declares when its value names source paths of the
    scanned checkout, so a cached finding moved to another checkout moves them."""

    @abstractmethod
    def moved(self, value: object, rebase: Callable[[str], str]) -> object: ...


class OneCheckoutPath(CheckoutPathField):
    def moved(self, value: object, rebase: Callable[[str], str]) -> object:
        return rebase(str(value))


class CheckoutPaths(CheckoutPathField):
    def moved(self, value: object, rebase: Callable[[str], str]) -> object:
        return tuple(rebase(path) for path in cast(tuple[str, ...], value))


def _local_symbol_for_file(file_path: str, symbol: str) -> str:
    """Return `symbol` with any leading module path derived from `file_path` stripped."""

    if not symbol or symbol == "<module>":
        return ""
    stem = file_path[:-3] if file_path.endswith(".py") else file_path
    parts = [part for part in stem.split("/") if part]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    for start in range(len(parts)):
        prefix = ".".join(parts[start:]) + "."
        if symbol.startswith(prefix):
            return symbol[len(prefix) :]
    return symbol


class FindingMetrics(SemanticRecord):
    """Base class for typed metric bags attached to findings."""

    shared_algorithm_sites = ConstantProperty[int](0)
    registration_sites = ConstantProperty[int](0)
    mapping_sites = ConstantProperty[int](0)
    dispatch_sites = ConstantProperty[int](0)

    @property
    def impact_delta(self) -> ImpactDelta:
        return ImpactDelta()

    plan_class_names = ConstantProperty[tuple[str, ...]](())
    plan_field_names = ConstantProperty[tuple[str, ...]](())
    plan_registry_name = ConstantProperty[str | None](None)
    plan_mapping_name = ConstantProperty[str | None](None)
    plan_source_name = ConstantProperty[str | None](None)
    plan_identity_field_names = ConstantProperty[tuple[str, ...]](())
    plan_statement_count = ConstantProperty[int](0)
    plan_shared_statement_texts = ConstantProperty[tuple[str, ...]](())
    plan_class_key_pairs = ConstantProperty[tuple[str, ...]](())
    plan_dispatch_axis = ConstantProperty[str | None](None)
    plan_literal_cases = ConstantProperty[tuple[str, ...]](())
    plan_field_execution_level = ConstantProperty[str | None](None)

    def semantic_authority_name_candidates(self) -> tuple[str | None, ...]:
        """Return declaration-owned authority candidates for descent graphs."""

        return ()

    def action_key_child_subject(self) -> str | None:
        """Optional sub-subject inside each evidenced declaration for action conflict keys."""

        return None

    def owner_pick_template_defaults(
        self,
        authority_evidence: SourceLocation | None,
    ) -> tuple[str, str, list[dict[str, object]]]:
        """Default (owner, because, ranked_candidates) for --emit-owner-picks-template."""

        del authority_evidence
        return ("", "", [])

    def with_checkout_paths(self, rebase: Callable[[str], str]) -> Self:
        """These metrics with every source path they name moved by `rebase`, as
        a cached finding moves to another checkout: each field whose metadata
        declares a CheckoutPathField moves by it."""

        moved = {
            metric.name: metric.metadata[CheckoutPathField].moved(
                getattr(self, metric.name), rebase
            )
            for metric in fields(self)
            if CheckoutPathField in metric.metadata
        }
        return replace(self, **moved) if moved else self

    def semantic_fact_names(self) -> tuple[str, ...]:
        """Return declaration-owned fact names for descent graphs."""

        return ()

    @property
    def picked_base(self) -> DeclaredBasePick | None:
        """The picker's intermediate base choice, when these metrics accept one."""

        return None

    def finding_identity(
        self, summary: str, evidence: tuple[SourceLocation, ...]
    ) -> tuple[str, ...]:
        """What makes a finding the same finding across scans and edits.

        By default that is its rendered summary and the symbols its evidence
        sits in. Line numbers are evidence, not identity: an edit that only
        moves a finding keeps its id. Metrics whose summary carries derived
        scores override this with the obligation itself, so rescoring does not
        re-key the finding.
        """

        return (
            summary,
            "|".join(sorted(item.subject_key for item in evidence)),
        )

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        """Stable `--diff-base` matching key for this finding across edits."""

        primary = finding.primary_evidence
        return (
            finding.detector_id,
            str(finding.pattern_id.value),
            finding.title,
            "" if primary is None else primary.file_path,
            "" if primary is None else primary.symbol,
        )

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        """File-independent `--diff-base` key for matching a symbol carved/moved to another file."""

        primary = finding.primary_evidence
        if primary is None:
            return None
        local_symbol = _local_symbol_for_file(primary.file_path, primary.symbol)
        if not local_symbol:
            return None
        return (
            finding.detector_id,
            str(finding.pattern_id.value),
            finding.title,
            local_symbol,
        )

    def regressed_against(self, base: FindingMetrics) -> bool:
        """Whether this head finding grew worse than a matched base finding."""

        del base
        return False

    def has_fewer_sites_than(self, head_site_count: int) -> bool:
        """Whether this base aggregate had strictly fewer sites than ``head_site_count``."""

        del head_site_count
        return False

    def product_factorization_bundles(
        self,
    ) -> tuple[tuple[tuple[str, ...], tuple[str, ...], bool], ...]:
        """Crossing `(classes, members, has_method)` bundles when this finding is a product."""

        return ()

    def product_factorization_family_base(self) -> str:
        """Owning family base symbol for a crossing product finding, or empty string."""

        return ""

    def base_pick_owner_name(
        self, evidence: tuple[SourceLocation, ...]
    ) -> str | None:
        """Owner class name matched by an explicit base pick, if any."""

        del evidence
        return None

    def aggregate_site_count(self) -> int | None:
        """Aggregate site count when this metrics bag counts sites, else ``None``."""

        return None

    def focus_diff_regression(
        self,
        head_finding: RefactorFinding,
        base_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        """Anchor a regressed diff-base finding on newly added/changed evidence site(s)."""

        del base_finding, changed_files
        return head_finding

    def focus_diff_addition(
        self,
        head_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        """Anchor a newly entered diff-base finding on evidence in changed file(s)."""

        del changed_files
        return head_finding

    def has_fewer_sibling_steps_than(
        self, head_overrider_count: int, head_step_count: int
    ) -> bool:
        """Whether this base sibling-override finding had strictly fewer overriders or steps."""

        del head_overrider_count, head_step_count
        return False

    def missing_cycle_readers_for(
        self, head_readers: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Cycle-refused reader modules present in ``head_readers`` but absent in this base."""

        del head_readers
        return ()

    def has_fewer_consumer_locations_than(self, head_count: int) -> bool:
        """Whether this base consumer-joined finding had strictly fewer consumer sites."""

        del head_count
        return False


def _focused_addition_evidence(
    head_finding: RefactorFinding,
    changed_files: frozenset[str],
) -> tuple[SourceLocation, ...]:
    """Select evidence sites residing in changed files."""

    if not changed_files:
        return ()
    return tuple(loc for loc in head_finding.evidence if loc.file_path in changed_files)


def _focused_regression_evidence(
    head_finding: RefactorFinding,
    base_finding: RefactorFinding,
    changed_files: frozenset[str],
) -> tuple[SourceLocation, ...]:
    """Select newly added evidence sites, resilient to line shifts in unchanged functions."""

    remaining_base = Counter(
        (loc.file_path, loc.symbol) for loc in base_finding.evidence
    )
    added: list[SourceLocation] = []
    for loc in head_finding.evidence:
        key = (loc.file_path, loc.symbol)
        if remaining_base[key] > 0:
            remaining_base[key] -= 1
        else:
            added.append(loc)
    changed_added = tuple(
        loc for loc in added if not changed_files or loc.file_path in changed_files
    )
    if changed_added:
        return changed_added
    if added:
        return tuple(added)
    return _focused_addition_evidence(head_finding, changed_files)


def _with_focused_diff_evidence(
    head_finding: RefactorFinding,
    focused: tuple[SourceLocation, ...],
    *,
    summary_prefix: str = "",
) -> RefactorFinding:
    if not focused and not summary_prefix:
        return head_finding
    focused_set = frozenset(focused)
    reordered = (
        *focused,
        *(loc for loc in head_finding.evidence if loc not in focused_set),
    )
    summary = (
        f"{summary_prefix}{head_finding.summary}"
        if summary_prefix
        else head_finding.summary
    )
    return replace(head_finding, evidence=reordered, summary=summary)


@dataclass(frozen=True)
class SiblingOverrideStepMetrics(FindingMetrics):
    """One ancestor method whose sibling overrides share or omit receiver steps."""

    declaring_symbol: str
    method_name: str
    overrider_count: int
    step_count: int

    def finding_identity(
        self, summary: str, evidence: tuple[SourceLocation, ...]
    ) -> tuple[str, ...]:
        del summary, evidence
        return (f"declaring={self.declaring_symbol}.{self.method_name}",)

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        return (
            finding.detector_id,
            str(finding.pattern_id.value),
            finding.title,
            f"declaring={self.declaring_symbol}.{self.method_name}",
        )

    def regressed_against(self, base: FindingMetrics) -> bool:
        return base.has_fewer_sibling_steps_than(self.overrider_count, self.step_count)

    def focus_diff_regression(
        self,
        head_finding: RefactorFinding,
        base_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        focused = _focused_regression_evidence(head_finding, base_finding, changed_files)
        return _with_focused_diff_evidence(head_finding, focused)

    def focus_diff_addition(
        self,
        head_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        focused = _focused_addition_evidence(head_finding, changed_files)
        return _with_focused_diff_evidence(head_finding, focused)

    def has_fewer_sibling_steps_than(
        self, head_overrider_count: int, head_step_count: int
    ) -> bool:
        return (
            self.overrider_count < head_overrider_count
            or self.step_count < head_step_count
        )


class AggregateDiffDeltaMixin(ABC):
    """Shared stable `--diff-base` identity and site-count regression logic for aggregate metrics."""

    @abstractmethod
    def aggregate_identity_key(self) -> str:
        """Stable key identifying this aggregate across site insertions and deletions."""

    @abstractmethod
    def aggregate_site_count(self) -> int | None:
        """Current site count for regression comparison."""

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        return (
            finding.detector_id,
            str(finding.pattern_id.value),
            finding.title,
            self.aggregate_identity_key(),
        )

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        return self.diff_delta_key(finding)

    def regressed_against(self, base: FindingMetrics) -> bool:
        count = self.aggregate_site_count()
        return count is not None and base.has_fewer_sites_than(count)

    def has_fewer_sites_than(self, head_site_count: int) -> bool:
        count = self.aggregate_site_count()
        return count is not None and count < head_site_count


@dataclass(frozen=True)
class AggregateSiteCountMetrics(AggregateDiffDeltaMixin, FindingMetrics):
    """Aggregate finding whose `--diff-base` identity is its subject key, not its first site."""

    site_count: int

    def finding_identity(
        self, summary: str, evidence: tuple[SourceLocation, ...]
    ) -> tuple[str, ...]:
        del summary, evidence
        return (self.aggregate_identity_key(),)

    def aggregate_site_count(self) -> int | None:
        return self.site_count

    def focus_diff_regression(
        self,
        head_finding: RefactorFinding,
        base_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        focused = _focused_regression_evidence(head_finding, base_finding, changed_files)
        base_count = base_finding.metrics.aggregate_site_count()
        summary_prefix = ""
        if base_count is not None and self.site_count > base_count:
            delta = self.site_count - base_count
            summary_prefix = (
                f"[+{delta} site(s) in diff: {base_count} -> {self.site_count}] "
            )
        return _with_focused_diff_evidence(
            head_finding,
            focused,
            summary_prefix=summary_prefix,
        )

    def focus_diff_addition(
        self,
        head_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        focused = _focused_addition_evidence(head_finding, changed_files)
        summary_prefix = (
            f"[+{len(focused)} site(s) in changed file(s); "
            f"{self.site_count} repo-wide] "
            if focused and len(focused) < self.site_count
            else ""
        )
        return _with_focused_diff_evidence(
            head_finding,
            focused,
            summary_prefix=summary_prefix,
        )


@dataclass(frozen=True)
class ForeignTypeSwitchMetrics(AggregateSiteCountMetrics):
    """Repo-wide aggregate of type tests targeting one foreign module."""

    foreign_owner: str
    module_count: int

    def aggregate_identity_key(self) -> str:
        return f"foreign_owner={self.foreign_owner}"


@dataclass(frozen=True)
class RepeatedModuleExpressionMetrics(AggregateSiteCountMetrics):
    """Repo-wide aggregate of one repeated pure module-attribute expression."""

    expression_key: str
    module_count: int

    def aggregate_identity_key(self) -> str:
        return f"expression={self.expression_key}"


@dataclass(frozen=True)
class SemanticMirrorMetricRelation:
    """One authority-to-projection relation rendered as finding metrics."""

    fact_names: tuple[str, ...]
    projection_name: str
    authority_name: str
    identity_field_names: tuple[str, ...]
    class_key_pairs: tuple[str, ...]


class BehaviorFindingMetrics(FindingMetrics):
    pass


class MappingFindingMetrics(FindingMetrics):
    pass


class RegistrationFindingMetrics(FindingMetrics):
    pass


class DispatchFindingMetrics(FindingMetrics):
    pass


@dataclass(frozen=True)
class EmptyFindingMetrics(FindingMetrics):
    pass


@dataclass(frozen=True)
class DeclarationReferenceMetrics(FindingMetrics):
    """How a restated-identity finding stands toward the scan-wide reference rewrites.

    Each rewrite kind is carried by one finding (`CarriedReferenceRewrites`);
    another finding whose sites it rewrites is covered by it
    (`CoveredReferenceRewrites`). This base is a finding neither carries nor is
    covered by any rewrite.
    """

    @property
    def carried_rewrites(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """The rewrite kinds this finding carries, each with the files it rewrites."""

        return ()

    def uncarried_evaluation(
        self, evaluator: FindingRecipeEvaluator
    ) -> FindingRecipeEvaluation:
        """The evaluation of this finding when it carries no rewrite: no site of it is rewritable."""

        return evaluator.rejected_evaluation(
            "every site of this finding needs a change before it can take the "
            "reference where it stands",
            needs=(NeededInput.SOURCE_CHANGE,),
        )


@dataclass(frozen=True)
class StoppedReferenceRewrites(DeclarationReferenceMetrics):
    """A restated-identity finding whose sites have no mechanical rewrite yet, naming the
    exact site kinds (`flattened`, `module`, `member`, `word`, ...) that stopped it."""

    site_kinds: tuple[str, ...]

    def uncarried_evaluation(
        self, evaluator: FindingRecipeEvaluator
    ) -> FindingRecipeEvaluation:
        kinds = ", ".join(self.site_kinds)
        if self.site_kinds == ("flattened",):
            return evaluator.rejected_evaluation(
                "reading a family member's spelling as text (`flattened`) needs callers "
                "to pass the member directly instead of flattening it",
                needs=(NeededInput.SOURCE_CHANGE,),
            )
        return evaluator.rejected_evaluation(
            f"every site of this finding ({kinds}) needs a change before it can take "
            "the reference where it stands",
            needs=(NeededInput.SOURCE_CHANGE,),
        )


@dataclass(frozen=True)
class CarriedReferenceRewrites(DeclarationReferenceMetrics):
    """The finding a scan-wide reference rewrite is offered on."""

    rewrites: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def carried_rewrites(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return self.rewrites


@dataclass(frozen=True)
class CoveredReferenceRewrites(DeclarationReferenceMetrics):
    """A finding whose sites rewrites carried by other findings remove."""

    carriers: tuple[tuple[str, str], ...]

    def uncarried_evaluation(
        self, evaluator: FindingRecipeEvaluator
    ) -> FindingRecipeEvaluation:
        """Covered by the rewrites other findings carry, each named with where its carrier stands."""

        return evaluator.covered_evaluation(
            ", ".join(
                f"the {kind} rewrite carried at {where}" for kind, where in self.carriers
            )
        )


@dataclass(frozen=True)
class PackageDestinationMetrics(FindingMetrics):
    """Where a destination table sends one flat module, and the flat modules
    the same table sends anywhere in its root package: the cluster whose
    import graph orders the moves."""

    destination_path: str = field(metadata={CheckoutPathField: OneCheckoutPath()})
    cluster_paths: tuple[str, ...] = field(metadata={CheckoutPathField: CheckoutPaths()})
    cluster_destination_paths: tuple[str, ...] = field(
        metadata={CheckoutPathField: CheckoutPaths()}
    )
    cluster_merge_source_paths: tuple[str, ...] = field(
        default=(), metadata={CheckoutPathField: CheckoutPaths()}
    )
    """The cluster's modules a row declares merging into another."""


@dataclass(frozen=True)
class ForwardingFacadeMetrics(FindingMetrics):
    """Forwarding members of one facade; every one is deletable once consumers go direct."""

    forwarded_member_count: int

    @property
    def impact_delta(self) -> ImpactDelta:
        count = self.forwarded_member_count
        return ImpactDelta(
            lower_bound_removable_loc=count,
            upper_bound_removable_loc=2 * count,
            loci_of_change_before=count,
            loci_of_change_after=0,
        )


@dataclass(frozen=True)
class RepeatedMethodMetrics(BehaviorFindingMetrics):
    """Metrics describing a repeated method or hook family."""

    duplicate_site_count: int
    statement_count: int
    class_count: int
    method_symbols: tuple[str, ...] = ()
    shared_statement_texts: tuple[str, ...] = ()

    @classmethod
    def from_duplicate_family(
        cls,
        *,
        duplicate_site_count: int,
        statement_count: int,
        class_count: int,
        method_symbols: tuple[str, ...],
        shared_statement_texts: tuple[str, ...] = (),
    ) -> RepeatedMethodMetrics:
        return cls(
            duplicate_site_count=duplicate_site_count,
            statement_count=statement_count,
            class_count=class_count,
            method_symbols=method_symbols,
            shared_statement_texts=shared_statement_texts,
        )

    shared_algorithm_sites: ClassVar[AliasProperty[int]] = AliasProperty(
        "duplicate_site_count"
    )

    @property
    def impact_delta(self) -> ImpactDelta:
        lower_bound = max(
            (self.duplicate_site_count - 1) * max(self.statement_count - 2, 0), 0
        )
        upper_bound = max(
            (self.duplicate_site_count - 1) * self.statement_count, lower_bound
        )
        return ImpactDelta(
            lower_bound_removable_loc=lower_bound,
            upper_bound_removable_loc=upper_bound,
            loci_of_change_before=self.duplicate_site_count,
            loci_of_change_after=1,
            shared_algorithm_sites_centralized=max(self.duplicate_site_count - 1, 0),
        )

    plan_statement_count: ClassVar[AliasProperty[int]] = AliasProperty(
        "statement_count"
    )
    plan_shared_statement_texts: ClassVar[AliasProperty[tuple[str, ...]]] = (
        AliasProperty("shared_statement_texts")
    )

    @property
    def plan_class_names(self) -> tuple[str, ...]:
        names = []
        for symbol in self.method_symbols:
            if "." in symbol:
                names.append(symbol.split(".", 1)[0])
        return tuple(names)

    def semantic_fact_names(self) -> tuple[str, ...]:
        return self.plan_class_names


@dataclass(frozen=True)
class EnvironmentBooleanDriftMetrics(BehaviorFindingMetrics):
    """Typed evidence shared by environment-boolean drift shapes."""

    environment_key: str
    proven_authority_need: ClassVar[NeededInput]

    @abstractmethod
    def recipe_rejection_reason(self, authority_symbol: str | None) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class LocalEnvironmentBooleanParserMetrics(EnvironmentBooleanDriftMetrics):
    """Observed local token parser and its absence semantics."""

    proven_authority_need = NeededInput.PROOF
    read_kind: EnvironmentReadKind
    token_values: tuple[str, ...]
    matched_decision: bool
    absent_decision: bool | None
    absent_source: str | None

    def recipe_rejection_reason(self, authority_symbol: str | None) -> str:
        if authority_symbol is None:
            return "local environment parser has no source-proven declared authority"
        return (
            f"candidate authority {authority_symbol!r} is shape-correlated, but its "
            "token and absent-state semantics are not proven equivalent"
        )


@dataclass(frozen=True)
class FixedKeyEnvironmentAuthorityWrapperMetrics(EnvironmentBooleanDriftMetrics):
    """One fixed-key wrapper around a parameterized environment authority."""

    proven_authority_need = NeededInput.OPERATION

    def recipe_rejection_reason(self, authority_symbol: str | None) -> str:
        if authority_symbol is None:
            return "fixed-key wrapper has no source-proven declared authority"
        return (
            f"removing the fixed-key wrapper around {authority_symbol!r} requires "
            "complete call and import reference closure"
        )


@dataclass(frozen=True)
class HierarchyCandidateMetrics(BehaviorFindingMetrics):
    duplicate_group_count: int
    class_count: int
    shared_algorithm_sites = AliasProperty[int]("duplicate_group_count")


@dataclass(frozen=True)
class WitnessCarrierMetrics(BehaviorFindingMetrics):
    """Metrics for repeated witness-carrier families."""

    class_count: int
    shared_role_count: int
    class_names: tuple[str, ...]
    shared_role_names: tuple[str, ...]

    @property
    def impact_delta(self) -> ImpactDelta:
        return ImpactDelta.from_repeated_mapping_family(
            self.class_count, self.shared_role_count
        )

    plan_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "shared_role_names"
    )
    plan_class_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "class_names"
    )

    def semantic_fact_names(self) -> tuple[str, ...]:
        return self.shared_role_names


@dataclass(frozen=True)
class MappingMetrics(MappingFindingMetrics):
    """Metrics for repeated projection or mapping surfaces."""

    mapping_site_count: int
    field_count: int
    mapping_name: str | None = None
    field_names: tuple[str, ...] = ()
    source_name: str | None = None
    identity_field_names: tuple[str, ...] = ()

    @classmethod
    def from_field_names(
        cls,
        *,
        mapping_site_count: int,
        field_names: tuple[str, ...],
        mapping_name: str | None = None,
        source_name: str | None = None,
        identity_field_names: tuple[str, ...] = (),
    ) -> Self:
        return cls(
            mapping_site_count=mapping_site_count,
            field_count=len(field_names),
            mapping_name=mapping_name,
            field_names=field_names,
            source_name=source_name,
            identity_field_names=identity_field_names,
        )

    mapping_sites: ClassVar[AliasProperty[int]] = AliasProperty("mapping_site_count")

    @property
    def impact_delta(self) -> ImpactDelta:
        lower_bound = max(
            (self.mapping_site_count - 1) * max(self.field_count - 1, 0), 0
        )
        upper_bound = max((self.mapping_site_count - 1) * self.field_count, lower_bound)
        return ImpactDelta(
            lower_bound_removable_loc=lower_bound,
            upper_bound_removable_loc=upper_bound,
            loci_of_change_before=self.mapping_site_count,
            loci_of_change_after=1,
            repeated_mappings_centralized=max(
                (self.mapping_site_count - 1) * self.field_count, 0
            ),
        )

    plan_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "field_names"
    )
    plan_mapping_name: ClassVar[AliasProperty[str | None]] = AliasProperty(
        "mapping_name"
    )
    plan_source_name: ClassVar[AliasProperty[str | None]] = AliasProperty("source_name")
    plan_identity_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "identity_field_names"
    )

    def semantic_authority_name_candidates(self) -> tuple[str | None, ...]:
        return self.source_name, self.mapping_name

    def semantic_fact_names(self) -> tuple[str, ...]:
        return self.field_names or self.identity_field_names


@dataclass(frozen=True)
class ConstructorOwnedMappingMetrics(AggregateDiffDeltaMixin, MappingMetrics):
    """Mapping metrics whose nominal constructor owns the projected schema."""

    def semantic_authority_name_candidates(self) -> tuple[str | None, ...]:
        return (self.mapping_name,)

    def aggregate_identity_key(self) -> str:
        fields_key = ",".join(self.field_names)
        return f"{self.mapping_name or ''}|{fields_key}|{self.source_name or ''}"

    def aggregate_site_count(self) -> int | None:
        return self.mapping_site_count


@dataclass(frozen=True)
class ConsumerMethodPick(SemanticRecord):
    """One embedded branch's chosen polymorphic method name and docstring."""

    line: int
    name: str
    judgement: str
    symbol: str | None = None

    @classmethod
    def from_wire_mapping(cls, raw: Mapping[str, object]) -> ConsumerMethodPick:
        symbol = raw.get("symbol")
        return cls(
            line=int(str(raw["line"])),
            name=str(raw["name"]),
            judgement=str(raw["judgement"]),
            symbol=None if symbol is None else str(symbol),
        )


@dataclass(frozen=True)
class ProductAxisPick(SemanticRecord):
    """One orthogonal product-mixin axis's chosen class name, docstring, and optional home."""

    members: tuple[str, ...]
    name: str
    judgement: str
    home_module: str | None = None

    @classmethod
    def from_wire_mapping(cls, raw: Mapping[str, object]) -> ProductAxisPick:
        raw_members = raw["members"]
        home_module = raw.get("home_module")
        return cls(
            members=tuple(str(member) for member in raw_members),  # type: ignore[attr-defined]
            name=str(raw["name"]),
            judgement=str(raw["judgement"]),
            home_module=None if home_module is None else str(home_module),
        )


@dataclass(frozen=True, kw_only=True)
class BasePickExtensions:
    """Optional hoist, consumer-method, and orthogonal product-axis pick attachments."""

    hoisted_name: str | None = None
    hoisted_judgement: str | None = None
    consumer_methods: tuple[ConsumerMethodPick, ...] = ()
    product_axes: tuple[ProductAxisPick, ...] = ()


@dataclass(frozen=True)
class DeclaredBasePick(BasePickExtensions, SemanticRecord):
    """A picker's new base for the classes one finding names: its class name and
    the one sentence its docstring says they share. Naming a new identity is the
    picker's decision; where it goes and what moves onto it is proved."""

    name: str
    judgement: str

    def dispatch_method_selection(
        self, probe_existing: Callable[[], tuple[str, ...]]
    ) -> tuple[str, str | None]:
        """Explicit picker names win directly without probing existing methods."""
        del probe_existing
        return self.name, self.judgement

    def explicit_product_axes(self) -> tuple[ProductAxisPick, ...]:
        """Return explicit domain product-axis picks supplied by a picker."""

        return self.product_axes


@dataclass(frozen=True)
class DefaultSynthesizedBasePick(DeclaredBasePick):
    """A deterministic default base pick synthesized when no explicit pick was supplied."""

    def dispatch_method_selection(
        self, probe_existing: Callable[[], tuple[str, ...]]
    ) -> tuple[str, str | None]:
        """Reuse an existing exact-matching family method before minting a synthesized name."""
        existing = probe_existing()
        if existing:
            return existing[0], None
        return self.name, self.judgement

    def explicit_product_axes(self) -> tuple[ProductAxisPick, ...]:
        """Synthesized default picks never name orthogonal product mixins."""

        return ()


def _default_pascal_name(raw: str, fallback: str = "Shared") -> str:
    tokens = [tok for tok in re.split(r"[^0-9A-Za-z]+", raw) if tok]
    if not tokens:
        return fallback
    candidate = "".join(tok[0].upper() + tok[1:] for tok in tokens)
    if not candidate or not candidate[0].isalpha():
        candidate = f"{fallback}{candidate}"
    if keyword.iskeyword(candidate):
        candidate = f"{candidate}Type"
    return candidate


def _default_snake_name(raw: str, fallback: str = "handle") -> str:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw)
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", spaced).strip("_").lower()
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_value"
    return cleaned


def _clean_pick_docstring(text: str) -> str:
    cleaned = " ".join(text.replace('"', "").replace("'", "").split())
    return cleaned or "Nominal shared declaration."


@dataclass(frozen=True)
class DefaultBasePickSpec(BasePickExtensions):
    """Deterministic default pick parameters synthesized by a `DeclaredBasePickMetrics`."""

    owner: str
    name: str
    judgement: str


@dataclass(frozen=True)
class DeclaredBasePickMetrics(FindingMetrics):
    """Finding metrics that can carry a picker's intermediate base choice."""

    base_pick: DeclaredBasePick | None = field(default=None, kw_only=True)

    @property
    def picked_base(self) -> DeclaredBasePick | None:
        return self.base_pick

    def with_base_pick(self, pick: DeclaredBasePick) -> Self:
        return replace(self, base_pick=pick)

    def base_pick_owner_name(
        self, authority_evidence: SourceLocation | None
    ) -> str | None:
        return None if authority_evidence is None else authority_evidence.symbol

    def owner_pick_template_defaults(
        self,
        authority_evidence: SourceLocation | None,
    ) -> tuple[str, str, list[dict[str, object]]]:
        return (self.base_pick_owner_name(authority_evidence) or "", "", [])

    def base_pick_owner_label(self) -> str:
        return "declaring family"

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        owner = self.base_pick_owner_name(authority_evidence)
        if not owner:
            return None
        short = owner.rpartition(".")[2]
        name = reserve_fresh_declaration_name(
            f"{_default_pascal_name(short, 'Shared')}Subset", used_names
        )
        if name is None:
            return None
        return DefaultBasePickSpec(
            owner=owner,
            name=name,
            judgement=_clean_pick_docstring(f"Shared subset base beneath {short}."),
        )


@dataclass(frozen=True)
class SiblingOverrideMetrics(DeclaredBasePickMetrics):
    """One inherited member overridden identically by sibling classes."""

    member_name: str
    declaring_qualname: str
    declaring_symbol: str
    sibling_count: int
    parent_qualname: str | None = None

    def base_pick_owner_name(
        self, authority_evidence: SourceLocation | None
    ) -> str | None:
        del authority_evidence
        return self.declaring_qualname

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        parent_qual = self.parent_qualname or self.declaring_qualname
        base_short = parent_qual.rpartition(".")[2]
        member_pascal = _default_pascal_name(self.member_name, "Shared")
        base_pascal = _default_pascal_name(base_short, "Base")
        stem = (
            f"Shared{base_pascal}"
            if member_pascal.lower() in base_pascal.lower()
            else f"{member_pascal}{base_pascal}"
        )
        name = reserve_fresh_declaration_name(stem, used_names)
        if name is None:
            return None
        return DefaultBasePickSpec(
            owner=self.declaring_qualname,
            name=name,
            judgement=_clean_pick_docstring(
                f"Shared {self.member_name} override beneath {base_short}."
            ),
        )


@dataclass(frozen=True)
class HiddenImportCycleMetrics(DeclaredBasePickMetrics):
    """One hub whose cycle-refused hidden imports sit above their readers."""

    hub: str
    readers: tuple[str, ...] = ()

    def finding_identity(
        self, summary: str, evidence: tuple[SourceLocation, ...]
    ) -> tuple[str, ...]:
        del summary, evidence
        return (self.hub, *self.readers)

    def missing_cycle_readers_for(
        self, head_readers: tuple[str, ...]
    ) -> tuple[str, ...]:
        return tuple(
            reader for reader in head_readers if reader not in self.readers
        )

    def regressed_against(self, base: FindingMetrics) -> bool:
        return bool(base.missing_cycle_readers_for(self.readers))

    def focus_diff_regression(
        self,
        head_finding: RefactorFinding,
        base_finding: RefactorFinding,
        changed_files: frozenset[str],
    ) -> RefactorFinding:
        del changed_files
        added = base_finding.metrics.missing_cycle_readers_for(self.readers)
        if not added:
            return head_finding
        prefix = (
            f"[+{len(added)} reader(s) in diff: "
            + ", ".join(f"`{reader}`" for reader in added)
            + "] "
        )
        return replace(head_finding, summary=f"{prefix}{head_finding.summary}")

    def base_pick_owner_name(
        self, authority_evidence: SourceLocation | None
    ) -> str | None:
        del authority_evidence
        return self.hub

    def base_pick_owner_label(self) -> str:
        return "cycle hub"

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        short = self.hub.rpartition(".")[2]
        name = reserve_fresh_declaration_name(
            f"{_default_pascal_name(short, 'Hub')}Contract", used_names
        )
        if name is None:
            return None
        return DefaultBasePickSpec(
            owner=self.hub,
            name=name,
            judgement=_clean_pick_docstring(f"Contract base for {short}."),
        )


class ConsumerBasePickMetrics(DeclaredBasePickMetrics):
    """Declared-base-pick metrics whose owner is a consumer symbol."""

    consumer_symbol: str

    def base_pick_owner_name(
        self, authority_evidence: SourceLocation | None
    ) -> str | None:
        del authority_evidence
        return self.consumer_symbol

    def base_pick_owner_label(self) -> str:
        return "consumer"


class FunctionBasePickMetrics(DeclaredBasePickMetrics):
    """Declared-base-pick metrics whose owner is a function symbol."""

    function_symbol: str

    def base_pick_owner_name(
        self, authority_evidence: SourceLocation | None
    ) -> str | None:
        del authority_evidence
        return self.function_symbol

    def base_pick_owner_label(self) -> str:
        return "function"


@dataclass(frozen=True)
class OwnTypeTestMetrics(ConsumerBasePickMetrics):
    """One type-test site on a scanned class family, ready for a method-name pick when embedded."""

    consumer_symbol: str
    test_line: int
    tested_symbols: tuple[str, ...] = ()

    def action_key_child_subject(self) -> str | None:
        if self.tested_symbols:
            return f"line:{self.test_line}:{','.join(self.tested_symbols)}"
        return f"line:{self.test_line}"

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        if self.tested_symbols:
            primary = finding.primary_evidence
            return (
                finding.detector_id,
                str(finding.pattern_id.value),
                "" if primary is None else primary.file_path,
                "" if primary is None else primary.symbol,
                *sorted(self.tested_symbols),
            )
        return super().diff_delta_key(finding)

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        if self.tested_symbols:
            return (
                finding.detector_id,
                str(finding.pattern_id.value),
                *sorted(self.tested_symbols),
            )
        return super().relocated_diff_delta_key(finding)

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        prefix, _, short = self.consumer_symbol.rpartition(".")
        snake = _default_snake_name(short, "dispatch")
        preferred = snake if snake.startswith("handle_") else f"handle_{snake}"
        owner_short = prefix.rpartition(".")[2]
        alternatives = (
            (f"{preferred}_for_{_default_snake_name(owner_short, 'owner')}",)
            if owner_short
            else ()
        )
        name = reserve_fresh_declaration_name(
            preferred, used_names, alternatives=alternatives
        )
        if name is None:
            return None
        return DefaultBasePickSpec(
            owner=self.consumer_symbol,
            name=name,
            judgement=_clean_pick_docstring(f"Dispatch behavior for {short}."),
        )


@dataclass(frozen=True)
class SilentExceptionFallbackMetrics(FindingMetrics):
    """Metrics for one silent exception handler so moves stay unchanged across `--diff-base`."""

    handler_signature: str

    def diff_delta_key(self, finding: RefactorFinding) -> tuple[str, ...]:
        primary = finding.primary_evidence
        return (
            finding.detector_id,
            str(finding.pattern_id.value),
            "" if primary is None else primary.file_path,
            "" if primary is None else primary.symbol,
            self.handler_signature,
        )

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        return (
            finding.detector_id,
            str(finding.pattern_id.value),
            self.handler_signature,
        )


class ConsumerLocationRegressionMixin(FindingMetrics):
    """Shared consumer-count regression tracking for consumer-joined findings."""

    consumer_locations: tuple[SourceLocation, ...]

    def has_fewer_consumer_locations_than(self, head_count: int) -> bool:
        return len(self.consumer_locations) < head_count

    def regressed_against(self, base: FindingMetrics) -> bool:
        return base.has_fewer_consumer_locations_than(len(self.consumer_locations))


@dataclass(frozen=True)
class ConstantSubtypeAnswerMetrics(
    ConsumerLocationRegressionMixin, ConsumerBasePickMetrics
):
    """One family's constant subtype answer and its branch-read consumers."""

    member_name: str
    declaring_family: str
    consumer_symbol: str
    consumer_locations: tuple[SourceLocation, ...] = ()

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        base_key = super().relocated_diff_delta_key(finding)
        return None if base_key is None else (*base_key, self.member_name)

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        member_snake = _default_snake_name(self.member_name, "answer")
        if len(self.consumer_locations) > 1:
            reserved_methods: list[ConsumerMethodPick] = []
            for loc in self.consumer_locations:
                method_name = reserve_fresh_declaration_name(
                    f"for_{member_snake}_{_default_snake_name(loc.symbol.rpartition('.')[2], 'case')}",
                    used_names,
                )
                if method_name is None:
                    return None
                reserved_methods.append(
                    ConsumerMethodPick(
                        line=loc.line,
                        name=method_name,
                        judgement=_clean_pick_docstring(
                            f"Answer {self.member_name} branch for {loc.symbol}."
                        ),
                        symbol=loc.symbol,
                    )
                )
            methods = tuple(reserved_methods)
            return DefaultBasePickSpec(
                owner=self.consumer_symbol,
                name=methods[0].name,
                judgement=methods[0].judgement,
                consumer_methods=methods,
            )
        consumer_snake = _default_snake_name(
            self.consumer_symbol.rpartition(".")[2], "case"
        )
        name = reserve_fresh_declaration_name(
            f"answer_{member_snake}",
            used_names,
            alternatives=(f"answer_{member_snake}_for_{consumer_snake}",),
        )
        if name is None:
            return None
        return DefaultBasePickSpec(
            owner=self.consumer_symbol,
            name=name,
            judgement=_clean_pick_docstring(
                f"Answer {self.member_name} branch on {self.declaring_family}."
            ),
        )


@dataclass(frozen=True)
class OwnStateBranchAnswerMetrics(
    ConsumerLocationRegressionMixin, DeclaredBasePickMetrics
):
    """One frozen record's derived bool predicate and its branch-read consumers."""

    record_symbol: str
    record_qualname: str
    member_name: str
    accessed_as: str
    consumer_locations: tuple[SourceLocation, ...] = ()

    def base_pick_owner_name(
        self, authority_evidence: SourceLocation | None
    ) -> str | None:
        del authority_evidence
        return f"{self.record_qualname}.{self.member_name}"

    def base_pick_owner_label(self) -> str:
        return "own-state predicate"

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        rec_short = self.record_qualname.rpartition(".")[2]
        pred_pascal = _default_pascal_name(self.member_name, "Active")
        pred_snake = _default_snake_name(self.member_name, "state")
        subtype_name = reserve_fresh_declaration_name(
            f"{pred_pascal}{_default_pascal_name(rec_short, 'Record')}",
            used_names,
        )
        method_name = reserve_fresh_declaration_name(
            f"when_{pred_snake}",
            used_names,
            alternatives=(f"when_{_default_snake_name(rec_short, 'record')}_{pred_snake}",),
        )
        if subtype_name is None or method_name is None:
            return None
        return DefaultBasePickSpec(
            owner=f"{self.record_qualname}.{self.member_name}",
            name=subtype_name,
            judgement=_clean_pick_docstring(
                f"{rec_short} subtype where {self.member_name} holds."
            ),
            hoisted_name=method_name,
            hoisted_judgement=_clean_pick_docstring(
                f"Handle {self.member_name} branch on {rec_short}."
            ),
        )


@dataclass(frozen=True)
class ForeignAbsenceProbeMetrics(ConsumerBasePickMetrics):
    """One foreign absence probe group on a receiver, ready for a method-name pick when embedded."""

    consumer_symbol: str
    subject_source: str
    probe_lines: tuple[int, ...]
    owner_symbol: str | None = None

    def action_key_child_subject(self) -> str | None:
        lines = ",".join(str(line) for line in self.probe_lines)
        if self.subject_source and lines:
            return f"{self.subject_source}@{lines}"
        if lines:
            return f"lines:{lines}"
        return self.subject_source or None

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        base_key = super().relocated_diff_delta_key(finding)
        return None if base_key is None else (*base_key, self.subject_source)

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        attr_snake = _default_snake_name(
            self.subject_source.rpartition(".")[2] or self.subject_source,
            "field",
        )
        consumer_short = _default_snake_name(
            self.consumer_symbol.rpartition(".")[2], "use"
        )
        method_name = reserve_fresh_declaration_name(
            f"for_{attr_snake}_{consumer_short}", used_names
        )
        if method_name is None:
            return None
        return DefaultBasePickSpec(
            owner=self.consumer_symbol,
            name=method_name,
            judgement=_clean_pick_docstring(
                f"Handle {self.subject_source} presence for {self.consumer_symbol}."
            ),
        )


@dataclass(frozen=True)
class ThreadedAbsenceMetrics(FunctionBasePickMetrics):
    """One threaded optional parameter and its None-probe lines, ready for a family name pick."""

    function_symbol: str
    parameter_name: str
    probe_lines: tuple[int, ...]

    def action_key_child_subject(self) -> str | None:
        lines = ",".join(str(line) for line in self.probe_lines)
        if lines:
            return f"{self.parameter_name}@{lines}"
        return self.parameter_name

    def relocated_diff_delta_key(
        self, finding: RefactorFinding
    ) -> tuple[str, ...] | None:
        base_key = super().relocated_diff_delta_key(finding)
        return None if base_key is None else (*base_key, self.parameter_name)

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        """Threaded-absence families require explicit domain naming, never auto-minted `*Presence` classes."""
        del authority_evidence, used_names
        return None


@dataclass(frozen=True)
class ZeroOneTupleMetrics(FunctionBasePickMetrics):
    """One function returning `()` or `(x,)`, ready for a present/absent family name pick."""

    function_symbol: str

    def default_base_pick_spec(
        self,
        authority_evidence: SourceLocation | None,
        used_names: set[str],
    ) -> DefaultBasePickSpec | None:
        del authority_evidence
        fn_short = self.function_symbol.rpartition(".")[2]
        family_name = reserve_fresh_declaration_name(
            f"{_default_pascal_name(fn_short, 'Present')}Result", used_names
        )
        method_name = reserve_fresh_declaration_name(
            f"with_{_default_snake_name(fn_short, 'result')}", used_names
        )
        if family_name is None or method_name is None:
            return None
        return DefaultBasePickSpec(
            owner=self.function_symbol,
            name=family_name,
            judgement=_clean_pick_docstring(
                f"Presence family returned by {self.function_symbol}."
            ),
            hoisted_name=method_name,
            hoisted_judgement=_clean_pick_docstring(
                f"Handle result of {self.function_symbol}."
            ),
        )


@dataclass(frozen=True)
class RegistrationMetrics(RegistrationFindingMetrics, DeclaredBasePickMetrics):
    """Metrics for manual or duplicated class-registration surfaces."""

    registration_site_count: int
    registry_name: str | None = None
    class_names: tuple[str, ...] = ()
    class_key_pairs: tuple[str, ...] = ()

    @classmethod
    def from_class_names(
        cls,
        *,
        registration_site_count: int,
        class_names: tuple[str, ...],
        registry_name: str | None = None,
        class_key_pairs: tuple[str, ...] = (),
    ) -> Self:
        return cls(
            registration_site_count=registration_site_count,
            registry_name=registry_name,
            class_names=class_names,
            class_key_pairs=class_key_pairs,
        )

    registration_sites = AliasProperty[int]("registration_site_count")

    @property
    def impact_delta(self) -> ImpactDelta:
        lower_bound = max(self.registration_site_count - 1, 0)
        return ImpactDelta(
            lower_bound_removable_loc=lower_bound,
            upper_bound_removable_loc=max(self.registration_site_count, lower_bound),
            loci_of_change_before=self.registration_site_count,
            loci_of_change_after=1,
            registration_sites_removed=self.registration_site_count,
        )

    plan_class_names = AliasProperty[tuple[str, ...]]("class_names")

    plan_registry_name = AliasProperty[str | None]("registry_name")
    plan_field_names = AliasProperty[tuple[str, ...]]("class_key_pairs")
    plan_class_key_pairs = AliasProperty[tuple[str, ...]]("class_key_pairs")

    def semantic_authority_name_candidates(self) -> tuple[str | None, ...]:
        return (self.registry_name,)

    def semantic_fact_names(self) -> tuple[str, ...]:
        return self.class_names or tuple(
            class_key_pair.split("=", 1)[0]
            for class_key_pair in self.class_key_pairs
        )


@dataclass(frozen=True)
class SentinelSimulationMetrics(FindingMetrics):
    class_count: int
    branch_site_count: int


class CountedDispatchMetrics(DispatchFindingMetrics, metaclass=AutoRegisterMeta):
    """Shared dispatch-count substrate for dispatch-oriented findings."""

    __registry_key__ = "count_field_name"
    __skip_if_no_key__ = True

    count_field_name: ClassVar[str]

    @property
    @abstractmethod
    def count_value(self) -> int:
        raise NotImplementedError

    dispatch_sites = AliasProperty[int]("count_value")

    @property
    def impact_delta(self) -> ImpactDelta:
        count = self.count_value
        lower_bound = max(count - 1, 0)
        return ImpactDelta(
            lower_bound_removable_loc=lower_bound,
            upper_bound_removable_loc=max(count, lower_bound),
            loci_of_change_before=count,
            loci_of_change_after=1,
            dispatch_sites_eliminated=count,
        )

    def semantic_fact_names(self) -> tuple[str, ...]:
        return self.plan_literal_cases


@dataclass(frozen=True)
class BranchCountMetrics(CountedDispatchMetrics):
    count_field_name: ClassVar[str] = "branch_site_count"
    branch_site_count: int
    dispatch_axis: str | None = None
    literal_cases: tuple[str, ...] = ()
    count_value = AliasProperty[int]("branch_site_count")
    plan_dispatch_axis: ClassVar[AliasProperty[str | None]] = AliasProperty(
        "dispatch_axis"
    )
    plan_literal_cases: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "literal_cases"
    )


@dataclass(frozen=True)
class ResolutionAxisMetrics(FindingMetrics):
    resolution_axis_count: int


@dataclass(frozen=True)
class ProbeCountMetrics(CountedDispatchMetrics):
    count_field_name: ClassVar[str] = "probe_site_count"
    probe_site_count: int
    count_value = AliasProperty[int]("probe_site_count")


@dataclass(frozen=True)
class DispatchCountMetrics(CountedDispatchMetrics):
    count_field_name: ClassVar[str] = "dispatch_site_count"
    dispatch_site_count: int
    dispatch_axis: str | None = None
    literal_cases: tuple[str, ...] = ()

    count_value: ClassVar[AliasProperty[int]] = AliasProperty("dispatch_site_count")

    @classmethod
    def from_literal_family(
        cls, dispatch_axis: str | None, literal_cases: tuple[str, ...]
    ) -> DispatchCountMetrics:
        return cls(
            dispatch_site_count=len(literal_cases),
            dispatch_axis=dispatch_axis,
            literal_cases=literal_cases,
        )

    plan_dispatch_axis: ClassVar[AliasProperty[str | None]] = AliasProperty(
        "dispatch_axis"
    )
    plan_literal_cases: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "literal_cases"
    )


@dataclass(frozen=True)
class CallSiteCountMetric:
    """Nominal carrier for call-site count evidence."""

    call_site_count: int


@dataclass(frozen=True)
class OrchestrationMetrics(CallSiteCountMetric, BehaviorFindingMetrics):
    function_line_count: int
    branch_site_count: int
    parameter_count: int
    callee_family_count: int

    shared_algorithm_sites: ClassVar[AliasProperty[int]] = AliasProperty(
        "branch_site_count"
    )

    @property
    def impact_delta(self) -> ImpactDelta:
        removable = max(self.function_line_count // 2, 0)
        return ImpactDelta(
            lower_bound_removable_loc=removable,
            upper_bound_removable_loc=max(self.function_line_count - 1, removable),
            loci_of_change_before=1,
            loci_of_change_after=max(self.callee_family_count, 2),
            shared_algorithm_sites_centralized=max(self.callee_family_count - 1, 0),
        )


@dataclass(frozen=True)
class ParameterThreadMetrics(FindingMetrics):
    function_count: int
    shared_parameter_count: int
    shared_parameter_names: tuple[str, ...]

    @property
    def impact_delta(self) -> ImpactDelta:
        removable = max((self.function_count - 1) * self.shared_parameter_count, 0)
        return ImpactDelta(
            lower_bound_removable_loc=removable,
            upper_bound_removable_loc=removable,
            loci_of_change_before=self.function_count,
            loci_of_change_after=1,
            repeated_mappings_centralized=removable,
        )

    plan_field_names: ClassVar[AliasProperty[tuple[str, ...]]] = AliasProperty(
        "shared_parameter_names"
    )

    def semantic_fact_names(self) -> tuple[str, ...]:
        return self.shared_parameter_names


@dataclass(frozen=True, kw_only=True)
class FindingSemantics(SemanticRecord):
    """Stable descriptive fields shared by specs and emitted findings."""

    pattern_id: PatternId
    title: str
    why: str
    capability_gap: str
    relation_context: str
    confidence: ConfidenceLevel = MEDIUM_CONFIDENCE
    certification: CertificationLevel = STRONG_HEURISTIC
    capability_tags: tuple[CapabilityTag, ...] = field(default_factory=tuple)
    observation_tags: tuple[ObservationTag, ...] = field(default_factory=tuple)


class FindingBuildContextKwargs(TypedDict, total=False):
    """Typed per-finding values that can refine a reusable finding spec."""

    compression_certificate: CompressionCertificate | None
    metrics: FindingMetrics | None
    title: str | None
    why: str | None
    capability_gap: str | None
    confidence: ConfidenceLevel | None
    relation_context: str | None
    projection_evidence: SourceLocation | None
    authority_evidence: SourceLocation | None
    certification: CertificationLevel | None
    capability_tags: tuple[CapabilityTag, ...] | None
    observation_tags: tuple[ObservationTag, ...] | None


@dataclass(frozen=True)
class FindingBuildContext:
    """Nominal owner of per-finding evidence, metrics, and spec refinements."""

    compression_certificate: CompressionCertificate | None = None
    metrics: FindingMetrics | None = None
    title: str | None = None
    why: str | None = None
    capability_gap: str | None = None
    confidence: ConfidenceLevel | None = None
    relation_context: str | None = None
    projection_evidence: SourceLocation | None = None
    authority_evidence: SourceLocation | None = None
    certification: CertificationLevel | None = None
    capability_tags: tuple[CapabilityTag, ...] | None = None
    observation_tags: tuple[ObservationTag, ...] | None = None

    @classmethod
    def merge(
        cls,
        base: FindingBuildContext | None = None,
        **overrides: Unpack[FindingBuildContextKwargs],
    ) -> FindingBuildContext:
        context = cls() if base is None else base
        return context if not overrides else replace(context, **overrides)

    def finding(
        self,
        spec: FindingSpec,
        detector_id: str,
        summary: str,
        evidence: tuple[SourceLocation, ...],
        /,
    ) -> RefactorFinding:
        """Apply this context once while constructing a concrete finding."""

        return RefactorFinding(
            detector_id=detector_id,
            pattern_id=spec.pattern_id,
            title=self.title or spec.title,
            summary=summary,
            why=self.why or spec.why,
            capability_gap=self.capability_gap or spec.capability_gap,
            confidence=self.confidence or spec.confidence,
            relation_context=self.relation_context or spec.relation_context,
            evidence=evidence,
            projection_evidence=self.projection_evidence,
            authority_evidence=self.authority_evidence,
            compression_certificate=self.compression_certificate,
            certification=self.certification or spec.certification,
            capability_tags=self.capability_tags or spec.capability_tags,
            observation_tags=self.observation_tags or spec.observation_tags,
            metrics=self.metrics or EmptyFindingMetrics(),
        )


@dataclass(frozen=True, order=True)
class FindingObligationClass(SemanticRecord):
    """Canonical identity of one unresolved required-relation obligation."""

    declaration: RequiredRelationIdentity

    @classmethod
    def from_semantics(
        cls,
        semantics: FindingSemantics,
        *,
        declaration: type[RequiredRelationDeclaration],
    ) -> FindingObligationClass:
        pattern_id = declaration.required_relation_pattern_id()
        if semantics.pattern_id is not pattern_id:
            raise ValueError(
                f"{declaration.required_relation_identity()} owns "
                f"{pattern_id.name}, but the finding reports "
                f"{semantics.pattern_id.name}."
            )
        return cls(declaration=declaration.required_relation_identity())


@dataclass(frozen=True)
class RefactorFinding(FindingSemantics):
    """One concrete structural finding emitted by a detector."""

    detector_id: str
    summary: str
    evidence: tuple[SourceLocation, ...] = field(default_factory=tuple)
    projection_evidence: SourceLocation | None = None
    authority_evidence: SourceLocation | None = None
    compression_certificate: CompressionCertificate | None = None
    metrics: FindingMetrics = field(default_factory=EmptyFindingMetrics)
    occurrence: int = 0
    """Source-order position among distinct findings sharing one identity: two
    identical decisions in one function are two obligations, not one. Numbered
    once, by ``SortedFindingsAuthority``; 0 for every finding with no twin."""

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, tuple):
            raise TypeError(
                f"{type(self).__name__}.evidence for detector "
                f"{self.detector_id!r} must be a tuple of SourceLocation records; "
                f"got {type(self.evidence).__name__}."
            )
        invalid_items = tuple(
            item for item in self.evidence if not isinstance(item, SourceLocation)
        )
        if invalid_items:
            invalid_types = ", ".join(
                sorted({type(item).__name__ for item in invalid_items})
            )
            raise TypeError(
                f"{type(self).__name__}.evidence for detector "
                f"{self.detector_id!r} must contain SourceLocation records; "
                f"got {invalid_types}."
            )
        if self.projection_evidence is not None:
            self.require_declared_evidence_member(
                self.projection_evidence,
                field_name="projection_evidence",
            )
        if self.authority_evidence is not None:
            self.require_declared_evidence_member(
                self.authority_evidence,
                field_name="authority_evidence",
            )

    def require_declared_evidence_member(
        self,
        location: SourceLocation,
        *,
        field_name: str,
    ) -> None:
        if not isinstance(location, SourceLocation):
            raise TypeError(
                f"{type(self).__name__}.{field_name} for detector "
                f"{self.detector_id!r} must be a SourceLocation; got "
                f"{type(location).__name__}."
            )
        if location not in self.evidence:
            raise ValueError(
                f"{type(self).__name__}.{field_name} for detector "
                f"{self.detector_id!r} must also occur in evidence."
            )

    def record_compression_certificate(
        self, target: list[CompressionCertificate]
    ) -> None:
        """Append this finding's compression certificate to `target` when present."""

        if self.compression_certificate is not None:
            target.append(self.compression_certificate)

    def semantic_description_length_line(self) -> str | None:
        certificate = self.compression_certificate
        if certificate is None:
            return None
        return (
            "   - Semantic description length: "
            f"{certificate.before_description_length} -> "
            f"{certificate.description_cost.description_length}; "
            "certified savings "
            f"{certificate.certified_description_length_savings}"
        )

    def required_projection_evidence(self) -> SourceLocation:
        """Return the declared projection witness or fail the proof boundary."""

        if self.projection_evidence is None:
            raise TypeError(
                f"Finding {self.stable_id} from detector {self.detector_id!r} "
                "requires declared projection evidence."
            )
        return self.projection_evidence

    def resolved_authority_evidence(self) -> tuple[SourceLocation, bool]:
        """Return `(location, is_detector_source)` for this finding's authority."""

        if self.authority_evidence is not None:
            return self.authority_evidence, True
        return self.required_projection_evidence(), False

    def map_evidence(
        self,
        transform: Callable[[SourceLocation], SourceLocation],
    ) -> Self:
        """Transform evidence and its authority witness as one semantic record."""

        transformed_evidence = tuple(
            (location, transform(location)) for location in self.evidence
        )
        evidence = tuple(transformed for _location, transformed in transformed_evidence)
        projection_evidence = (
            None
            if self.projection_evidence is None
            else next(
                transformed
                for location, transformed in transformed_evidence
                if location == self.projection_evidence
            )
        )
        authority_evidence = (
            None
            if self.authority_evidence is None
            else next(
                transformed
                for location, transformed in transformed_evidence
                if location == self.authority_evidence
            )
        )
        if (
            evidence == self.evidence
            and projection_evidence == self.projection_evidence
            and authority_evidence == self.authority_evidence
        ):
            return self
        return replace(
            self,
            evidence=evidence,
            projection_evidence=projection_evidence,
            authority_evidence=authority_evidence,
        )

    def with_checkout_paths(self, rebase: Callable[[str], str]) -> Self:
        """This finding moved to another checkout: its evidence and every source
        path its metrics name, both by `rebase`."""

        moved = self.map_evidence(
            lambda location: (
                replace(location, file_path=rebase(location.file_path))
                if location.file_path
                else location
            )
        )
        return replace(moved, metrics=self.metrics.with_checkout_paths(rebase))

    @property
    def primary_evidence(self) -> SourceLocation | None:
        """Return the finding's primary source witness when one was emitted."""

        return self.evidence[0] if self.evidence else None

    @json_report_cached_property()
    def stable_id(self) -> str:
        """The finding's subject as a compact id; line moves keep it.

        A twin (``occurrence`` above 0) adds its position, so a finding with no
        twin keeps the id it always had.
        """

        payload = "|".join(
            (
                self.detector_id,
                str(self.pattern_id.value),
                *self.metrics.finding_identity(self.summary, self.evidence),
                *((f"occurrence={self.occurrence}",) if self.occurrence else ()),
            )
        )
        return hashlib.blake2s(payload.encode("utf-8"), digest_size=5).hexdigest()

    @json_report_property()
    def evidence_ids(self) -> tuple[str, ...]:
        """Stable identities for the source evidence projected by this finding."""

        return tuple(stable_source_location_id(item) for item in self.evidence)

    def with_normalized_paths(
        self,
        normalize: Callable[[str], str],
    ) -> RefactorFinding:
        """Return a copy whose evidence paths are mapped through `normalize`."""

        return replace(
            self,
            evidence=tuple(
                replace(item, file_path=normalize(item.file_path))
                for item in self.evidence
            ),
            projection_evidence=(
                None
                if self.projection_evidence is None
                else replace(
                    self.projection_evidence,
                    file_path=normalize(self.projection_evidence.file_path),
                )
            ),
            authority_evidence=(
                None
                if self.authority_evidence is None
                else replace(
                    self.authority_evidence,
                    file_path=normalize(self.authority_evidence.file_path),
                )
            ),
        )

@dataclass(frozen=True)
class FindingSpec(FindingSemantics):
    """Reusable finding template shared by detector implementations."""

    def build(
        self,
        detector_id: str,
        summary: str,
        evidence: tuple[SourceLocation, ...],
        /,
        context: FindingBuildContext | None = None,
        **overrides: Unpack[FindingBuildContextKwargs],
    ) -> RefactorFinding:
        return FindingBuildContext.merge(context, **overrides).finding(
            self,
            detector_id,
            summary,
            evidence,
        )


@dataclass(frozen=True)
class HighConfidenceFindingSpec(FindingSpec):
    """Finding spec whose confidence is intentionally high by construction."""

    confidence: ConfidenceLevel = HIGH_CONFIDENCE


@dataclass(frozen=True)
class CertifiedFindingSpec(FindingSpec):
    """Finding spec whose certification is intentionally certified by construction."""

    certification: CertificationLevel = CERTIFIED


@dataclass(frozen=True)
class HighConfidenceCertifiedFindingSpec(HighConfidenceFindingSpec):
    """Finding spec whose high-confidence certified status is constructor-level."""

    certification: CertificationLevel = CERTIFIED


@dataclass(frozen=True)
class RefactorPatternEvidence(SemanticRecord):
    """Stable set of patterns observed in one structural finding cluster."""

    pattern_ids: tuple[PatternId, ...]

    def __post_init__(self) -> None:
        if not self.pattern_ids:
            raise ValueError("RefactorPatternEvidence requires at least one pattern.")
        if self.pattern_ids != tuple(sorted(set(self.pattern_ids))):
            raise ValueError(
                "RefactorPatternEvidence requires unique patterns in stable id order."
            )


@dataclass(frozen=True)
class RefactorPatternEvidenceCarrier(SemanticRecord):
    """Record surface for values derived from observed pattern evidence."""

    pattern_evidence: RefactorPatternEvidence


@dataclass(frozen=True)
class RefactorPlan(RefactorPatternEvidenceCarrier):
    """Non-actionable subsystem evidence cluster."""

    subsystem: str
    summary: str
    current_partial_view: str
    collapsed_distinctions: tuple[str, ...]
    missing_capabilities: tuple[str, ...]
    certification: CertificationLevel
    supporting_findings: tuple[str, ...]
    evidence: tuple[SourceLocation, ...]
    outcome: OutcomeEstimate
    relation_factorization: RelationFactorizationCertificate | None = None

    def factorization_prescription_lines(self) -> tuple[str, ...]:
        if not self.relation_factorization:
            return ()
        return self.relation_factorization.prescription_lines()

    def leverage_sort_key(
        self,
    ) -> tuple[int, int, int, int, str, tuple[PatternId, ...], str]:
        choke_count = (
            self.relation_factorization.compounding_choke_count()
            if self.relation_factorization
            else 0
        )
        return (
            -self.outcome.description_length_savings,
            -choke_count,
            self.certification.leverage_rank(),
            -len(self.evidence),
            self.subsystem,
            self.pattern_evidence.pattern_ids,
            self.summary,
        )

    def momentum_headline(self) -> str:
        badges = [str(self.certification)]
        if self.outcome.description_length_before:
            badges.append(
                f"MDL {self.outcome.description_length_before} -> "
                f"{self.outcome.description_length_after} "
                f"(-{self.outcome.description_length_savings})"
            )
        action = (
            self.relation_factorization.headline_action()
            if self.relation_factorization
            else (
                self.supporting_findings[0]
                if self.supporting_findings
                else self.summary
            )
        )
        return f"`{self.subsystem}` [{' | '.join(badges)}] — {action}"

    def touched_files(self) -> frozenset[str]:
        return frozenset(item.file_path for item in self.evidence if item.file_path)


@dataclass(frozen=True)
class RefactorPlanSlice(SemanticRecord):
    """One disjoint, parallel-claimable connected component of refactor plans."""

    slice_id: str
    plans: tuple[RefactorPlan, ...]
    files: tuple[str, ...]
    certified_mdl_savings: int
    in_frontier: bool

    def headline(self) -> str:
        lead = self.plans[0]
        extra = (
            f" (+{len(self.plans) - 1} coupled plan(s))"
            if len(self.plans) > 1
            else ""
        )
        file_label = f"{len(self.files)} file(s)" if self.files else "0 files"
        return f"`{self.slice_id}` [{file_label}] {lead.momentum_headline()}{extra}"


@dataclass(frozen=True)
class RefactorPlanFrontier(SemanticRecord):
    """Bounded leverage frontier separating parallel-claimable wins from long-tail polish."""

    slices: tuple[RefactorPlanSlice, ...]
    total_certified_savings: int
    frontier_savings: int

    @property
    def frontier_slices(self) -> tuple[RefactorPlanSlice, ...]:
        return tuple(item for item in self.slices if item.in_frontier)

    @property
    def long_tail_slices(self) -> tuple[RefactorPlanSlice, ...]:
        return tuple(item for item in self.slices if not item.in_frontier)

    def has_high_leverage_moves(self) -> bool:
        return bool(self.frontier_slices)

    @classmethod
    def from_plans(
        cls,
        plans: list[RefactorPlan] | tuple[RefactorPlan, ...],
        *,
        target_share: float = 0.80,
        min_slice_savings: int = 2,
    ) -> Self:
        if not plans:
            return cls(slices=(), total_certified_savings=0, frontier_savings=0)
        ranked = sorted(plans, key=RefactorPlan.leverage_sort_key)
        components = cls._partition_disjoint_components(ranked)
        total_savings = sum(
            plan.outcome.description_length_savings for plan in ranked
        )
        raw_slices: list[tuple[int, tuple[RefactorPlan, ...], tuple[str, ...]]] = []
        for component in components:
            ordered = tuple(sorted(component, key=RefactorPlan.leverage_sort_key))
            files = tuple(
                sorted({fp for plan in ordered for fp in plan.touched_files()})
            )
            savings = sum(
                plan.outcome.description_length_savings for plan in ordered
            )
            raw_slices.append((savings, ordered, files))
        raw_slices.sort(key=lambda item: (-item[0], item[1][0].leverage_sort_key()))

        built: list[RefactorPlanSlice] = []
        cumulative = 0
        for idx, (savings, ordered, files) in enumerate(raw_slices, start=1):
            in_frontier = False
            if total_savings > 0 and savings > 0:
                if idx == 1 or (
                    savings >= min_slice_savings
                    and cumulative < total_savings * target_share
                ):
                    in_frontier = True
                    cumulative += savings
            built.append(
                RefactorPlanSlice(
                    slice_id=f"S{idx}",
                    plans=ordered,
                    files=files,
                    certified_mdl_savings=savings,
                    in_frontier=in_frontier,
                )
            )
        return cls(
            slices=tuple(built),
            total_certified_savings=total_savings,
            frontier_savings=cumulative,
        )

    @staticmethod
    def _partition_disjoint_components(
        plans: list[RefactorPlan],
    ) -> list[list[RefactorPlan]]:
        parent = list(range(len(plans)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        file_owner: dict[str, int] = {}
        for idx, plan in enumerate(plans):
            for file_path in plan.touched_files():
                owner = file_owner.get(file_path)
                if owner is None:
                    file_owner[file_path] = idx
                else:
                    ra, rb = find(owner), find(idx)
                    if ra != rb:
                        parent[rb] = ra

        grouped: dict[int, list[RefactorPlan]] = {}
        for idx, plan in enumerate(plans):
            grouped.setdefault(find(idx), []).append(plan)
        return list(grouped.values())

    def markdown_summary_lines(self) -> tuple[str, ...]:
        frontier = self.frontier_slices
        if not frontier:
            return (
                "   - Frontier status: NO_HIGH_LEVERAGE_MOVES "
                "(0 certified MDL savings above threshold — stop structural cleanup "
                "unless explicitly targeting a file)",
            )
        pct = round(100 * self.frontier_savings / self.total_certified_savings)
        lines = [
            "   - High-leverage frontier "
            f"({len(frontier)} disjoint claimable slice(s) — "
            f"{self.frontier_savings}/{self.total_certified_savings} certified MDL "
            f"savings [{pct}%]; zero file overlap between slices):"
        ]
        for item in frontier:
            lines.append(f"     {item.headline()}")
        tail = self.long_tail_slices
        if tail:
            tail_plans = sum(len(item.plans) for item in tail)
            tail_savings = sum(item.certified_mdl_savings for item in tail)
            lines.append(
                f"   - Stopping line: {tail_plans} remaining long-tail plan(s) "
                f"({tail_savings} certified savings across {len(tail)} slice(s)) — "
                "stop here unless explicitly targeting those files."
            )
        return tuple(lines)


@dataclass(frozen=True)
class AnalysisReport(SemanticRecord):
    """Top-level report containing findings and synthesized plans."""

    findings: tuple[RefactorFinding, ...] = ()
    plans: tuple[RefactorPlan, ...] = ()
