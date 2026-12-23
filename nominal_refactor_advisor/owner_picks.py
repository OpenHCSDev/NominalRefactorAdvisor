from __future__ import annotations
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from nominal_refactor_advisor.class_overlap import ClassOverlapMetrics, ExtractMixin
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.models import ConsumerMethodPick, DeclaredBasePickMetrics, ProductAxisPick, RefactorFinding, DefaultSynthesizedBasePick
from nominal_refactor_advisor.owner_candidates import OwnerPick, OwnerPickOutcome, PickedOwner
@dataclass(frozen=True)
class OwnerPickReport(SemanticRecord):
    picks_file: str
    picks_sha256: str
    outcomes: tuple[OwnerPickOutcome, ...]
    unmatched: tuple[str, ...]

@dataclass(frozen=True)
class OwnerPicks:
    path: str
    digest: str
    picks: tuple[OwnerPick, ...]
    restrict_to_picked: bool = True
    @classmethod
    def read(cls, path: Path) -> OwnerPicks:
        content = path.read_bytes()
        payload = json.loads(content)
        return cls(str(path), hashlib.sha256(content).hexdigest(), tuple((OwnerPick(finding=str(item['finding']), owner=None if item.get('owner') is None else str(item['owner']), because=str(item.get('because', '')), name=None if item.get('name') is None else str(item['name']), judgement=None if item.get('judgement') is None else str(item['judgement']), hoisted_name=None if item.get('hoisted_name') is None else str(item['hoisted_name']), hoisted_judgement=None if item.get('hoisted_judgement') is None else str(item['hoisted_judgement']), consumer_methods=tuple((ConsumerMethodPick.from_wire_mapping(raw_method) for raw_method in item.get('consumer_methods') or ())), product_axes=tuple((ProductAxisPick.from_wire_mapping(raw_axis) for raw_axis in item.get('product_axes') or ()))) for item in payload['picks'])))
    def applied(self, findings: Iterable[RefactorFinding]) -> tuple[list[RefactorFinding], OwnerPickReport]:
        findings = list(findings)
        by_finding = {pick.finding: pick for pick in self.picks}
        mixins = [finding for finding in findings if isinstance(finding.metrics, ClassOverlapMetrics) and finding.metrics.move is ExtractMixin]
        outcomes: dict[str, OwnerPickOutcome] = {}
        chosen: dict[str, PickedOwner] = {}
        for finding in mixins:
            if (pick := by_finding.get(finding.stable_id)) is None: continue
            resolution = pick.resolved(finding.metrics.owner_candidates)
            outcomes[finding.stable_id] = resolution.outcome(finding.stable_id)
            for picked in resolution.picked(): chosen[finding.stable_id] = picked
        picks_by_finding: dict[str, PickedOwner] = dict(chosen)
        for finding in mixins:
            if finding.stable_id in outcomes: continue
            classes = frozenset((finding.metrics.owner_symbol, *finding.metrics.restating_symbols))
            if (covering := next(((finding_id, picked) for finding_id, picked in chosen.items() if classes <= frozenset(picked.candidate.composers) and any((owner.candidate_id == picked.candidate.candidate_id for owner in finding.metrics.owner_candidates))), None)) is not None:
                picks_by_finding[finding.stable_id] = covering[1]
                outcomes[finding.stable_id] = OwnerPickOutcome(finding.stable_id, 'covered', f'by the pick on {covering[0]}')
                continue
            outcomes[finding.stable_id] = OwnerPickOutcome(finding.stable_id, 'missing', 'no pick; candidates: ' + ', '.join((f'{owner.candidate_id} ({owner.confidence:.2f})' for owner in finding.metrics.owner_candidates if owner.permitted)))
        base_pickables = [finding for finding in findings if isinstance(finding.metrics, DeclaredBasePickMetrics) and finding.stable_id in by_finding]
        bases: dict[str, DefaultSynthesizedBasePick] = {}
        for finding in base_pickables:
            pick = by_finding[finding.stable_id]
            outcome, base = self.base_outcome(finding, pick)
            outcomes[finding.stable_id] = outcome
            if base is not None: bases[finding.stable_id] = base
        present = frozenset((finding.stable_id for finding in (*mixins, *base_pickables)))
        return ([replace(finding, metrics=replace(finding.metrics, owner_pick=picks_by_finding[finding.stable_id])) if finding.stable_id in picks_by_finding else replace(finding, metrics=finding.metrics.with_base_pick(bases[finding.stable_id])) if finding.stable_id in bases and isinstance(finding.metrics, DeclaredBasePickMetrics) else finding for finding in findings], OwnerPickReport(picks_file=self.path, picks_sha256=self.digest, outcomes=tuple((outcomes[finding.stable_id] for finding in (*mixins, *base_pickables))), unmatched=tuple((pick.finding for pick in self.picks if pick.finding not in present))))
    @staticmethod
    def base_outcome(finding: RefactorFinding, pick: OwnerPick) -> tuple[OwnerPickOutcome, DefaultSynthesizedBasePick | None]: return pick.base_outcome(finding)
    @property
    def picked_finding_ids(self) -> frozenset[str]: return frozenset((pick.finding for pick in self.picks if pick.owner is not None))
    @classmethod
    def template_payload(cls, findings: Iterable[RefactorFinding], owner_pick_reasons: Mapping[str, str]) -> dict[str, object]:
        findings_by_id = {finding.stable_id: finding for finding in findings}
        entries: list[dict[str, object]] = []
        for finding_id, reason in owner_pick_reasons.items():
            finding = findings_by_id.get(finding_id)
            owner = ''
            because = ''
            candidates: list[dict[str, object]] = []
            location = ''
            symbol = ''
            detector_id = ''
            if finding is not None:
                detector_id = finding.detector_id
                if (primary := finding.primary_evidence) is not None:
                    location = f'{primary.file_path}:{primary.line}'
                    symbol = primary.symbol
                owner, because, candidates = finding.metrics.owner_pick_template_defaults(finding.authority_evidence)
            entries.append({'finding': finding_id, 'owner': owner, 'because': because, 'name': '', 'judgement': '', '_hint': {'detector_id': detector_id, 'location': location, 'symbol': symbol, 'reason': reason, 'candidates': candidates}})
        return {'_instructions': 'Fill `owner`, `because`, `name`, and `judgement` (or set `owner` to null with a concrete `because` to decline), then re-run NRA with `--codemod-owner-picks <this-file> --codemod-apply`.', 'picks': entries}
__all__ = ('OwnerPick', 'OwnerPickOutcome', 'OwnerPickReport', 'OwnerPicks')
