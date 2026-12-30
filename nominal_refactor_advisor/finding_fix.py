from __future__ import annotations
from abc import ABC, abstractmethod
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.source_location import SourceLocation

def display_path(path: str | Path) -> str: return str(resolved.relative_to(cwd)) if (resolved := Path(path).resolve()).is_relative_to((cwd := Path.cwd())) else str(resolved)

@dataclass(frozen=True)
class FixAnchor:
    file_path: Path
    line: int
    @classmethod
    def parse(cls, text: str) -> FixAnchor:
        path, _separator, line = text.rpartition(':')
        if not path or not line.isdigit(): raise ValueError(f'expected FILE:LINE (e.g. pkg/mod.py:42), got {text!r}')
        return cls(Path(path).resolve(), int(line))
    @classmethod
    def of(cls, location: SourceLocation) -> FixAnchor: return cls(Path(location.file_path).resolve(), location.line)
    @classmethod
    def of_finding(cls, finding: RefactorFinding) -> FixAnchor | None: return None if (location := finding.primary_evidence) is None else cls.of(location)
    def findings_at(self, findings: Iterable[RefactorFinding]) -> tuple[RefactorFinding, ...]:
        candidates = tuple(findings)
        return tuple((finding for finding in candidates if FixAnchor.of_finding(finding) == self)) or tuple((finding for finding in candidates if any((FixAnchor.of(location) == self for location in finding.evidence))))
    def __str__(self) -> str: return f'{display_path(self.file_path)}:{self.line}'
    def command(self, *, detector_id: str | None=None, picks: Iterable[tuple[str, str]]=(), apply: bool=False) -> str:
        parts = ['nra', 'fix', str(self)]
        if detector_id is not None: parts.extend(('--detector', detector_id))
        for name, value in picks: parts.extend(('--pick', f'{name}={value}'))
        if apply: parts.append('--apply')
        return shlex.join(parts)

def findings_matching_stable_id(findings: Iterable[RefactorFinding], stable_id: str) -> tuple[RefactorFinding, ...]:
    if not (token := stable_id.strip()): return ()
    candidates = tuple(findings)
    return exact if (exact := tuple((finding for finding in candidates if finding.stable_id == token))) else () if len(token) < 8 else tuple((finding for finding in candidates if finding.stable_id.startswith(token)))

@dataclass(frozen=True)
class FindingNeedPrompt(ABC):
    finding: RefactorFinding
    needs: tuple[NeededInput, ...]
    reason: str
    @classmethod
    def of(cls, finding: RefactorFinding, needs: tuple[NeededInput, ...], reason: str) -> FindingNeedPrompt:
        prompt_cls: type[FindingNeedPrompt] = OwnerPickNeedPrompt if any((need.covers_sibling_pick for need in needs)) else ObligationNeedPrompt
        return prompt_cls(finding, needs, reason)
    @property
    def where(self) -> str: return '(no source location)' if (anchor := FixAnchor.of_finding(self.finding)) is None else str(anchor)
    @property
    @abstractmethod
    def next_step(self) -> str: ...
    @abstractmethod
    def lines(self) -> tuple[str, ...]: ...

@dataclass(frozen=True)
class ObligationNeedPrompt(FindingNeedPrompt):
    @property
    def needs_label(self) -> str: return ', '.join((f'{need.value} (from {need.supplied_by})' for need in self.needs))
    @property
    def next_step(self) -> str:
        action = self.needs[0].action if self.needs else ''
        return f'needs {self.needs_label} at {self.where}: {self.reason} {action}'.strip()
    def lines(self) -> tuple[str, ...]:
        return (f'  [{self.finding.detector_id}] {self.where} needs {self.needs_label}:', f'      {self.reason}', *tuple((f'      at {FixAnchor.of(location)} ({location.symbol})' for location in self.finding.evidence[:4])), *(f'      next: {need.action}' for need in self.needs[:1]))

@dataclass(frozen=True)
class OwnerPickNeedPrompt(FindingNeedPrompt):
    NEW_NAME_PLACEHOLDER: ClassVar[str] = '<NewClassName>'
    JUDGEMENT_PLACEHOLDER: ClassVar[str] = '<one-line docstring>'
    OWNER_PLACEHOLDER: ClassVar[str] = '<candidate>'
    @property
    def template_defaults(self) -> tuple[str, str, tuple[str, ...]]:
        owner, because, candidates = self.finding.metrics.owner_pick_template_defaults(self.finding.authority_evidence)
        return (owner, because, tuple((str(candidate['candidate_id']) for candidate in candidates)) or ((owner,) if owner else ()))
    @property
    def rerun_command(self) -> str:
        owner, _because, _candidates = self.template_defaults
        return '' if (anchor := FixAnchor.of_finding(self.finding)) is None else anchor.command(detector_id=self.finding.detector_id, picks=(*(() if owner else (('owner', self.OWNER_PLACEHOLDER),)), ('name', self.NEW_NAME_PLACEHOLDER), ('judgement', self.JUDGEMENT_PLACEHOLDER)))
    @property
    def next_step(self) -> str: return f'owner pick at {self.where}: {self.reason}; rerun: {self.rerun_command}'
    def lines(self) -> tuple[str, ...]:
        owner, because, candidates = self.template_defaults
        return (f'  [{self.finding.detector_id}] {self.where} needs owner picks:', f'      {self.reason}', f"      --pick owner=...      {owner or self.OWNER_PLACEHOLDER}  (candidates: {', '.join(candidates) or 'none offered; name the owner yourself'}){('  [default]' if owner else '')}", *((f'      --pick because=...    {because}  [default]',) if because else ()), "      --pick name=...       the new class's name (you choose it)", '      --pick judgement=...  its one-line docstring (you write it)', f'      rerun: {self.rerun_command}')

__all__ = ('FindingNeedPrompt', 'FixAnchor', 'ObligationNeedPrompt', 'OwnerPickNeedPrompt', 'display_path')
