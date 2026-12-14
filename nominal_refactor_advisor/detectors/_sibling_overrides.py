"""Classes that answer one inherited member with the same declaration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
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
from nominal_refactor_advisor.models import RefactorFinding, SiblingOverrideMetrics
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_overrides import (
    SiblingOverrideCandidate,
    SiblingOverrideFindingRecipeSynthesizer,
    focused_sibling_override_candidates,
    sibling_override_candidates,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class SiblingOverrideDetector(
    CompactClassRepositoryCandidateDetector[SiblingOverrideCandidate],
    SiblingOverrideFindingRecipeSynthesizer,
):
    """Two or more classes overriding one inherited member with the same declaration.

    `RestatedOverrideDetector` finds a class restating what it would inherit, and
    `MissingMixinDetector` two classes declaring a block neither inherits. This is the
    case between them: the member is inherited, each class overrides it, and the
    overrides are one declaration. It is how two frontends of one client drift (Toad's
    Textual and Qt conversations each implemented `thread_scope`, `status_thread` and
    `history_loading` identically under one abstract parent, 2026-11-20).

    A class is grouped under every scanned ancestor that declares the member, so two
    classes are found whichever of several declarations each reaches first, and a class
    whose order is not proved (a widget over a C-extension base) is still found, with
    that said: the frontends this is for are exactly such classes.

    A value several classes share (`bold = True`) is a row of the family's value table,
    not a second copy of behaviour (`class_overlap`'s rule), unless a class already
    exists to hold it: then the row is written once per class for no reason.
    """

    finding_spec = finding_spec_template(
        PatternId.SIBLING_OVERRIDE,
        "Classes override one inherited member with the same declaration",
        "Each class answers the member its ancestor declares, and the answers are one declaration: the same syntax, bound to the same names, "
        "reading no class body. The answer exists once per class, so a change to it is made in every copy or the classes drift.",
        "the answer declared once, on the ancestor or on a class these alone share beneath it",
        "members whose class-body normal forms are equal, each overriding a declaration of one shared ancestor, none reading its class",
        (CapabilityTag.MRO_ORDERING,),
        (ObservationTag.CLASS_FAMILY,),
    )

    supports_focused_report_scope = True

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[SiblingOverrideCandidate, ...]:
        del config
        if context.focused_class_symbols is not None:
            if not context.focused_class_symbols:
                return ()
            verdicts = context.cached(
                ClassOverlapVerdicts,
                lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index),
            )
            return focused_sibling_override_candidates(
                verdicts,
                context.focused_class_symbols,
            )
        verdicts = context.cached(
            ClassOverlapVerdicts,
            lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index),
        )
        return sibling_override_candidates(verdicts)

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
        candidates = focused_sibling_override_candidates(verdicts, target_symbols)
        return self._normalize_findings(
            [self._finding_for_candidate(candidate) for candidate in candidates],
            config,
        )

    def _finding_for_candidate(self, candidate: SiblingOverrideCandidate) -> RefactorFinding:
        classes = ", ".join(f"`{indexed.qualname}`" for indexed, _ in candidate.answering)
        declaring = candidate.declaring.qualname
        owner = (
            f"`{declaring}.{candidate.name}` is an abstract hook, so this is the only answer they could inherit"
            if candidate.unanswered
            else f"`{declaring}.{candidate.name}` answers otherwise"
        )
        others = (
            f"; {candidate.answering_otherwise} other class(es) override it with another answer"
            if candidate.answering_otherwise
            else ""
        )
        unordered = (
            "; the lookup order of "
            + ", ".join(f"`{name}`" for name in candidate.unordered)
            + " is not proved (a base has no source the scan reads), so a base outside the scan may declare the member first"
            if candidate.unordered
            else ""
        )
        home = (
            candidate.existing_home_note()
        )
        return self.build_finding(
            f"{classes} each override `{declaring}.{candidate.name}` with the same declaration: {owner}{others}{home}{unordered}.",
            candidate.evidence,
            metrics=SiblingOverrideMetrics(
                member_name=candidate.name,
                declaring_qualname=declaring,
                declaring_symbol=candidate.declaring.symbol,
                sibling_count=len(candidate.answering),
                parent_qualname=candidate.rebase_parent.qualname,
            ),
        )


__all__ = ("SiblingOverrideCandidate", "SiblingOverrideDetector")
