"""Where `nra fix` finds a finding, and what a finding still needs to be fixed.

A finding is anchored at its primary evidence location. `nra fix FILE:LINE` reads
that anchor back, and every surface that points at a fix (the diff gate's NEW list,
a synthesized plan's records and summary) renders its command through `FixAnchor`,
so the command an agent is shown is the command that runs.
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.source_location import SourceLocation


def display_path(path: str | Path) -> str:
    """A file as the reader would type it: relative to the working directory when
    it sits below it."""

    resolved = Path(path).resolve()
    cwd = Path.cwd()
    if resolved.is_relative_to(cwd):
        return str(resolved.relative_to(cwd))
    return str(resolved)


@dataclass(frozen=True)
class FixAnchor:
    """One FILE:LINE, resolved, where `nra fix` looks for findings."""

    file_path: Path
    line: int

    @classmethod
    def parse(cls, text: str) -> FixAnchor:
        """`FILE:LINE` as typed; a refusal names the shape it expects."""

        path, _separator, line = text.rpartition(":")
        if not path or not line.isdigit():
            raise ValueError(f"expected FILE:LINE (e.g. pkg/mod.py:42), got {text!r}")
        return cls(Path(path).resolve(), int(line))

    @classmethod
    def of(cls, location: SourceLocation) -> FixAnchor:
        return cls(Path(location.file_path).resolve(), location.line)

    @classmethod
    def of_finding(cls, finding: RefactorFinding) -> FixAnchor | None:
        location = finding.primary_evidence
        return None if location is None else cls.of(location)

    def findings_at(
        self, findings: Iterable[RefactorFinding]
    ) -> tuple[RefactorFinding, ...]:
        """The findings whose primary location is here; failing any, the findings
        with any evidence location here."""

        candidates = tuple(findings)
        primary = tuple(
            finding for finding in candidates if FixAnchor.of_finding(finding) == self
        )
        return primary or tuple(
            finding
            for finding in candidates
            if any(FixAnchor.of(location) == self for location in finding.evidence)
        )

    def __str__(self) -> str:
        return f"{display_path(self.file_path)}:{self.line}"

    def command(
        self,
        *,
        detector_id: str | None = None,
        picks: Iterable[tuple[str, str]] = (),
        apply: bool = False,
    ) -> str:
        """The `nra fix` command for this anchor, quoted ready to paste."""

        parts = ["nra", "fix", str(self)]
        if detector_id is not None:
            parts.extend(("--detector", detector_id))
        for name, value in picks:
            parts.extend(("--pick", f"{name}={value}"))
        if apply:
            parts.append("--apply")
        return shlex.join(parts)


def findings_matching_stable_id(
    findings: Iterable[RefactorFinding],
    stable_id: str,
) -> tuple[RefactorFinding, ...]:
    """Match findings by exact ``stable_id``, or by unambiguous prefix (length >= 8)."""

    token = stable_id.strip()
    if not token:
        return ()
    candidates = tuple(findings)
    exact = tuple(finding for finding in candidates if finding.stable_id == token)
    if exact:
        return exact
    if len(token) < 8:
        return ()
    return tuple(
        finding for finding in candidates if finding.stable_id.startswith(token)
    )


@dataclass(frozen=True)
class FindingNeedPrompt:
    """What one finding's fix still needs, said as the reader's next move: the
    finding's location, NRA's reason, and the command or source line to act on."""

    finding: RefactorFinding
    needs: tuple[NeededInput, ...]
    reason: str

    @classmethod
    def of(
        cls,
        finding: RefactorFinding,
        needs: tuple[NeededInput, ...],
        reason: str,
    ) -> FindingNeedPrompt:
        prompt_type = (
            OwnerPickNeedPrompt if NeededInput.OWNER_PICK in needs else FindingNeedPrompt
        )
        return prompt_type(finding, needs, reason)

    @property
    def where(self) -> str:
        anchor = FixAnchor.of_finding(self.finding)
        return "(no source location)" if anchor is None else str(anchor)

    @property
    def needs_label(self) -> str:
        return ", ".join(
            f"{need.value} (from {need.supplied_by})" for need in self.needs
        )

    @property
    def next_step(self) -> str:
        """One line: where the fix is stuck and who moves it."""

        action = self.needs[0].action if self.needs else ""
        return f"needs {self.needs_label} at {self.where}: {self.reason} {action}".strip()

    def lines(self) -> tuple[str, ...]:
        """The finding's need, then each source location it rests on."""

        locations = tuple(
            f"      at {FixAnchor.of(location)} ({location.symbol})"
            for location in self.finding.evidence[:4]
        )
        return (
            f"  [{self.finding.detector_id}] {self.where} needs {self.needs_label}:",
            f"      {self.reason}",
            *locations,
            *(f"      next: {need.action}" for need in self.needs[:1]),
        )


@dataclass(frozen=True)
class OwnerPickNeedPrompt(FindingNeedPrompt):
    """A fix that waits only on a picker's choice: each pick by name, the
    candidates the finding offers, and the `nra fix --pick` rerun that supplies them."""

    NEW_NAME_PLACEHOLDER = "<NewClassName>"
    JUDGEMENT_PLACEHOLDER = "<one-line docstring>"
    OWNER_PLACEHOLDER = "<candidate>"

    @property
    def template_defaults(self) -> tuple[str, str, tuple[str, ...]]:
        owner, because, candidates = self.finding.metrics.owner_pick_template_defaults(
            self.finding.authority_evidence
        )
        return (
            owner,
            because,
            tuple(str(candidate["candidate_id"]) for candidate in candidates)
            or ((owner,) if owner else ()),
        )

    @property
    def rerun_command(self) -> str:
        owner, _because, _candidates = self.template_defaults
        anchor = FixAnchor.of_finding(self.finding)
        picks = (
            *(() if owner else (("owner", self.OWNER_PLACEHOLDER),)),
            ("name", self.NEW_NAME_PLACEHOLDER),
            ("judgement", self.JUDGEMENT_PLACEHOLDER),
        )
        if anchor is None:
            return ""
        return anchor.command(detector_id=self.finding.detector_id, picks=picks)

    @property
    def next_step(self) -> str:
        return f"owner pick at {self.where}: {self.reason}; rerun: {self.rerun_command}"

    def lines(self) -> tuple[str, ...]:
        owner, because, candidates = self.template_defaults
        listed = ", ".join(candidates) or "none offered; name the owner yourself"
        return (
            f"  [{self.finding.detector_id}] {self.where} needs owner picks:",
            f"      {self.reason}",
            f"      --pick owner=...      {owner or self.OWNER_PLACEHOLDER}"
            f"  (candidates: {listed}){'  [default]' if owner else ''}",
            *(
                (f"      --pick because=...    {because}  [default]",)
                if because
                else ()
            ),
            "      --pick name=...       the new class's name (you choose it)",
            "      --pick judgement=...  its one-line docstring (you write it)",
            f"      rerun: {self.rerun_command}",
        )


__all__ = ("FindingNeedPrompt", "FixAnchor", "OwnerPickNeedPrompt", "display_path")
