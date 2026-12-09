"""A picker's choice of owner for each verdict that needs one (#67).

NRA ranks where an extracted block could live; it does not choose. A picker
(a person or an agent) writes a picks file::

    {"picks": [
      {"finding": "<finding stable id>",
       "owner": "<candidate_id from metrics.owner_candidates>",
       "because": "<the receipt kind the pick rests on>",
       "name": "<class name, for a new mixin>"}
    ]}

Each pick must name a candidate the finding offers and no guard refuses, and
must cite a receipt kind that candidate carries, so a wrong pick shows up as
a disagreement with a cited fact. A new mixin needs a name: naming a new
identity is the picker's decision. A pick whose `owner` is null declines the
finding, with `because` saying why (the classes are not one concept, or
another pick already decides them). A pick also covers every other verdict
among the classes that would compose the same owner. An extract-mixin
verdict with no valid pick and no covering pick is reported as missing,
never guessed; a pick naming no current finding is reported as unmatched.

A roster naming some of a family's members takes the same pick: `owner` is the
family (the class the new base goes below), `name` and `judgement` are the new
base's class name and docstring::

    {"finding": "<id>", "owner": "VirtualBusPhase", "because": "...",
     "name": "BusReaderPhase", "judgement": "The phases that read what the writer wrote."}
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from nominal_refactor_advisor.class_overlap import ClassOverlapMetrics, ExtractMixin
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.models import (
    ConsumerMethodPick,
    DeclaredBasePick,
    DeclaredBasePickMetrics,
    ProductAxisPick,
    RefactorFinding,
)
from nominal_refactor_advisor.owner_candidates import (
    BlockOwnerCandidate,
    OwnerPick,
    OwnerPickOutcome,
    PickedOwner,
)


@dataclass(frozen=True)
class OwnerPickReport(SemanticRecord):
    """Every extract-mixin finding's outcome, each picked roster's, and the picks
    that matched nothing."""

    picks_file: str
    picks_sha256: str
    outcomes: tuple[OwnerPickOutcome, ...]
    unmatched: tuple[str, ...]


@dataclass(frozen=True)
class OwnerPicks:
    """A picks file, read once."""

    path: str
    digest: str
    picks: tuple[OwnerPick, ...]
    restrict_to_picked: bool = True

    @classmethod
    def with_defaults(
        cls,
        findings: Iterable[RefactorFinding],
        *,
        explicit: OwnerPicks | None = None,
        used_names: Iterable[str] = (),
    ) -> OwnerPicks:
        """Synthesize deterministic default picks for pickable findings lacking an
        explicit pick, keeping explicit picks (including explicit declines) first."""

        finding_list = list(findings)
        existing_picks = () if explicit is None else explicit.picks
        by_finding = {pick.finding: pick for pick in existing_picks}
        reserved: set[str] = set(used_names)
        for pick in existing_picks:
            if pick.name:
                reserved.add(pick.name)
            if pick.hoisted_name:
                reserved.add(pick.hoisted_name)
        synthesized: list[OwnerPick] = list(existing_picks)
        covered_mixin_groups: list[tuple[frozenset[str], str]] = []
        for finding in finding_list:
            if finding.stable_id in by_finding:
                pick = by_finding[finding.stable_id]
                if (
                    pick.owner is not None
                    and isinstance(finding.metrics, ClassOverlapMetrics)
                    and finding.metrics.move is ExtractMixin
                ):
                    match_cand = next(
                        (
                            c
                            for c in finding.metrics.owner_candidates
                            if c.candidate_id == pick.owner
                        ),
                        None,
                    )
                    if isinstance(match_cand, BlockOwnerCandidate):
                        covered_mixin_groups.append(
                            (frozenset(match_cand.composers), match_cand.candidate_id)
                        )
                continue
            metrics = finding.metrics
            if isinstance(metrics, ClassOverlapMetrics) and metrics.move is ExtractMixin:
                classes = frozenset((metrics.owner_symbol, *metrics.restating_symbols))
                if any(
                    classes <= composers
                    and any(c.candidate_id == cid for c in metrics.owner_candidates)
                    for composers, cid in covered_mixin_groups
                ):
                    continue
                permitted = [
                    candidate
                    for candidate in metrics.owner_candidates
                    if candidate.permitted or candidate.keyword_cure
                ]
                if not permitted:
                    continue
                best = max(permitted, key=lambda c: c.confidence)
                default = best.default_pick(finding.stable_id, reserved)
                if default is None:
                    continue
                synthesized.append(default)
                if isinstance(best, BlockOwnerCandidate):
                    covered_mixin_groups.append(
                        (frozenset(best.composers), best.candidate_id)
                    )
            elif isinstance(metrics, DeclaredBasePickMetrics):
                spec = metrics.default_base_pick_spec(
                    finding.authority_evidence, reserved
                )
                if spec is None:
                    continue
                synthesized.append(
                    OwnerPick(
                        finding=finding.stable_id,
                        owner=spec.owner,
                        because=OwnerPick.DEFAULT_SYNTHESIZED_BECAUSE,
                        name=spec.name,
                        judgement=spec.judgement,
                        hoisted_name=spec.hoisted_name,
                        hoisted_judgement=spec.hoisted_judgement,
                        consumer_methods=spec.consumer_methods,
                    )
                )
        return cls(
            path="<default-synthesized>" if explicit is None else explicit.path,
            digest="" if explicit is None else explicit.digest,
            picks=tuple(synthesized),
            restrict_to_picked=explicit is not None and explicit.restrict_to_picked,
        )

    @staticmethod
    def named_pick_fields() -> tuple[str, ...]:
        """The pick fields one `--pick NAME=VALUE` can set: every text field but
        the finding it picks for."""

        return tuple(
            pick_field.name
            for pick_field in fields(OwnerPick)
            if pick_field.name != "finding" and pick_field.type in ("str", "str | None")
        )

    @classmethod
    def from_named_values(
        cls,
        findings: Iterable[RefactorFinding],
        named: Mapping[str, str],
    ) -> OwnerPicks:
        """One pick per finding from `nra fix --pick NAME=VALUE`; `owner` and
        `because` default to what the finding's own template offers."""

        settable = cls.named_pick_fields()
        unknown = sorted(set(named) - set(settable))
        if unknown:
            raise ValueError(
                f"unknown --pick name(s) {', '.join(unknown)}; "
                f"pick one of: {', '.join(settable)}"
            )
        picks: list[OwnerPick] = []
        for finding in findings:
            owner, because, _candidates = finding.metrics.owner_pick_template_defaults(
                finding.authority_evidence
            )
            values: dict[str, Any] = {
                "owner": owner,
                "because": because or "picked with nra fix --pick",
                **named,
            }
            pick = OwnerPick(finding=finding.stable_id, **values)
            if not pick.owner:
                raise ValueError(
                    f"{finding.detector_id} offers no default owner; "
                    "pass --pick owner=CANDIDATE"
                )
            picks.append(pick)
        content = json.dumps(dict(named), sort_keys=True).encode()
        return cls(
            path="<nra fix --pick>",
            digest=hashlib.sha256(content).hexdigest(),
            picks=tuple(picks),
        )

    @classmethod
    def read(cls, path: Path) -> OwnerPicks:
        content = path.read_bytes()
        payload = json.loads(content)
        return cls(
            str(path),
            hashlib.sha256(content).hexdigest(),
            tuple(
                OwnerPick(
                    finding=str(item["finding"]),
                    owner=None if item.get("owner") is None else str(item["owner"]),
                    because=str(item.get("because", "")),
                    name=None if item.get("name") is None else str(item["name"]),
                    judgement=(
                        None if item.get("judgement") is None else str(item["judgement"])
                    ),
                    hoisted_name=(
                        None if item.get("hoisted_name") is None else str(item["hoisted_name"])
                    ),
                    hoisted_judgement=(
                        None
                        if item.get("hoisted_judgement") is None
                        else str(item["hoisted_judgement"])
                    ),
                    consumer_methods=tuple(
                        ConsumerMethodPick.from_wire_mapping(raw_method)
                        for raw_method in (item.get("consumer_methods") or ())
                    ),
                    product_axes=tuple(
                        ProductAxisPick.from_wire_mapping(raw_axis)
                        for raw_axis in (item.get("product_axes") or ())
                    ),
                )
                for item in payload["picks"]
            ),
        )

    def applied(
        self, findings: Iterable[RefactorFinding]
    ) -> tuple[list[RefactorFinding], OwnerPickReport]:
        """The findings with each valid pick on its metrics, and the report."""

        findings = list(findings)
        by_finding = {pick.finding: pick for pick in self.picks}
        mixins = [
            finding
            for finding in findings
            if isinstance(finding.metrics, ClassOverlapMetrics)
            and finding.metrics.move is ExtractMixin
        ]
        outcomes: dict[str, OwnerPickOutcome] = {}
        chosen: dict[str, PickedOwner] = {}
        for finding in mixins:
            pick = by_finding.get(finding.stable_id)
            if pick is None:
                continue
            resolution = pick.resolved(finding.metrics.owner_candidates)
            outcomes[finding.stable_id] = resolution.outcome(finding.stable_id)
            for picked in resolution.picked():
                chosen[finding.stable_id] = picked
        picks_by_finding: dict[str, PickedOwner] = dict(chosen)
        for finding in mixins:
            if finding.stable_id in outcomes:
                continue
            classes = frozenset(
                (finding.metrics.owner_symbol, *finding.metrics.restating_symbols)
            )
            covering = next(
                (
                    (finding_id, picked)
                    for finding_id, picked in chosen.items()
                    if classes <= frozenset(picked.candidate.composers)
                    and any(
                        owner.candidate_id == picked.candidate.candidate_id
                        for owner in finding.metrics.owner_candidates
                    )
                ),
                None,
            )
            if covering is not None:
                picks_by_finding[finding.stable_id] = covering[1]
                outcomes[finding.stable_id] = OwnerPickOutcome(
                    finding.stable_id, "covered", f"by the pick on {covering[0]}"
                )
                continue
            outcomes[finding.stable_id] = OwnerPickOutcome(
                finding.stable_id,
                "missing",
                "no pick; candidates: "
                + ", ".join(
                    f"{owner.candidate_id} ({owner.confidence:.2f})"
                    for owner in finding.metrics.owner_candidates
                    if owner.permitted
                ),
            )
        base_pickables = [
            finding
            for finding in findings
            if isinstance(finding.metrics, DeclaredBasePickMetrics)
            and finding.stable_id in by_finding
        ]
        bases: dict[str, DeclaredBasePick] = {}
        for finding in base_pickables:
            pick = by_finding[finding.stable_id]
            outcome, base = self.base_outcome(finding, pick)
            outcomes[finding.stable_id] = outcome
            if base is not None:
                bases[finding.stable_id] = base
        present = frozenset(finding.stable_id for finding in (*mixins, *base_pickables))
        return (
            [
                replace(
                    finding,
                    metrics=replace(
                        finding.metrics, owner_pick=picks_by_finding[finding.stable_id]
                    ),
                )
                if finding.stable_id in picks_by_finding
                else replace(
                    finding,
                    metrics=finding.metrics.with_base_pick(bases[finding.stable_id]),
                )
                if finding.stable_id in bases
                and isinstance(finding.metrics, DeclaredBasePickMetrics)
                else finding
                for finding in findings
            ],
            OwnerPickReport(
                picks_file=self.path,
                picks_sha256=self.digest,
                outcomes=tuple(
                    outcomes[finding.stable_id] for finding in (*mixins, *base_pickables)
                ),
                unmatched=tuple(
                    pick.finding for pick in self.picks if pick.finding not in present
                ),
            ),
        )

    @staticmethod
    def base_outcome(
        finding: RefactorFinding, pick: OwnerPick
    ) -> tuple[OwnerPickOutcome, DeclaredBasePick | None]:
        """A roster's pick names the family the new base goes below, so a pick
        read against another finding's family is a disagreement, not a base."""

        return pick.base_outcome(finding)

    @property
    def picked_finding_ids(self) -> frozenset[str]:
        """The findings a pick chooses an owner for: with a picks file, the goal's
        only targets."""

        return frozenset(pick.finding for pick in self.picks if pick.owner is not None)

    @classmethod
    def template_payload(
        cls,
        findings: Iterable[RefactorFinding],
        owner_pick_reasons: Mapping[str, str],
    ) -> dict[str, object]:
        """Build a ready-to-fill `--codemod-owner-picks` JSON payload for remaining
        `owner_pick` findings, prefilling the top ranked candidate where available."""

        findings_by_id = {finding.stable_id: finding for finding in findings}
        entries: list[dict[str, object]] = []
        for finding_id, reason in owner_pick_reasons.items():
            finding = findings_by_id.get(finding_id)
            owner = ""
            because = ""
            name = ""
            judgement = ""
            candidates: list[dict[str, object]] = []
            location = ""
            symbol = ""
            detector_id = ""
            if finding is not None:
                detector_id = finding.detector_id
                primary = finding.primary_evidence
                if primary is not None:
                    location = f"{primary.file_path}:{primary.line}"
                    symbol = primary.symbol
                owner, because, candidates = (
                    finding.metrics.owner_pick_template_defaults(
                        finding.authority_evidence
                    )
                )
            entries.append(
                {
                    "finding": finding_id,
                    "owner": owner,
                    "because": because,
                    "name": name,
                    "judgement": judgement,
                    "_hint": {
                        "detector_id": detector_id,
                        "location": location,
                        "symbol": symbol,
                        "reason": reason,
                        "candidates": candidates,
                    },
                }
            )
        return {
            "_instructions": (
                "Fill `owner`, `because`, `name`, and `judgement` (or set `owner` to "
                "null with a concrete `because` to decline), then re-run NRA with "
                "`--codemod-owner-picks <this-file> --codemod-apply`."
            ),
            "picks": entries,
        }


__all__ = ("OwnerPick", "OwnerPickOutcome", "OwnerPickReport", "OwnerPicks")
