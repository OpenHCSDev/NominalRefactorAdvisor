"""Names a diff writes that nothing binds: ruff's F821 and F823, gated against the base.

Python resolves a free name when the line runs, so a function calling a class its module never
imports, or reading a local before the assignment that makes it local, imports cleanly and
passes every test that skips the line (personal-model `_HeldOutUnit.group` calling `ChoiceMenu`;
a local `row_source` shadowing the module function `row_source()`). ruff's scope analysis
answers both exactly; NRA runs those two rules in isolated mode, so a repository's ruff
configuration cannot switch them off, over the changed files at head and at the base. A
diagnostic counts as this diff's when the base copy of the file lacks the same diagnostic on a
line with the same text.

ruff is a dependency of NRA, run as `python -m ruff` in NRA's own interpreter; if it is missing
the run raises, rather than passing the gate.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.audit.checkers import CheckerSite, LintFindings
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

UNRESOLVED_NAME_RULES = ("F821", "F823")
"""ruff's undefined-name and local-read-before-assignment rules."""


@dataclass(frozen=True)
class RuffNameSite(CheckerSite):
    """A ruff finding with the text of its line: a finding the base has on a line with the same
    text is not this diff's, wherever the line moved."""

    line_text: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.path, self.message, self.line_text)


def ruff_unresolved_names(root: Path, relative_paths: Sequence[str]) -> list[RuffNameSite]:
    """F821/F823 findings for `relative_paths` under `root`, in ruff's isolated mode."""
    if not relative_paths:
        return []
    completed = subprocess.run(
        (
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--no-cache",
            "--exit-zero",
            "--select",
            ",".join(UNRESOLVED_NAME_RULES),
            "--output-format",
            "concise",
            *relative_paths,
        ),
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = {path: (root / path).read_text().splitlines() for path in relative_paths}
    return [
        RuffNameSite(site.path, site.line, site.message, lines[site.path][site.line - 1].strip())
        for site in LintFindings.reported(completed.stdout)
    ]


@dataclass(frozen=True)
class UnresolvedNameWritten(DiffGateFinding):
    """A name this diff loads that no scope binds, or a local it reads before binding."""

    diagnostic: RuffNameSite

    pattern_id: ClassVar[PatternId] = PatternId.UNRESOLVED_NAME_WRITTEN
    detector_id = "unresolved_name_written"
    title = "Diff writes a name nothing binds"
    why = (
        "Python looks a free name up only when the line runs: the module imports and every test "
        "that skips the line passes, and the first call raises NameError or UnboundLocalError "
        "(Paper1 Cor 4.10; FAIL-LOUD)."
    )
    capability_gap = "import the name, or rename the local that shadows it"
    capability_tags = (CapabilityTag.FAIL_LOUD_CONTRACTS,)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)

    @property
    def relation(self) -> str:
        return "ruff F821/F823 in isolated mode, absent from the base copy"

    @property
    def summary(self) -> str:
        return (
            f"{self.diagnostic.message}: `{self.diagnostic.line_text}`. "
            "It imports cleanly and fails when this line runs."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.diagnostic.path, self.diagnostic.line, self.diagnostic.line_text),
        )


def unresolved_names_written(
    repo_root: Path, changed_files: Sequence[str], base_sources: Mapping[str, str]
) -> tuple[UnresolvedNameWritten, ...]:
    """The F821/F823 diagnostics in the changed files that their base copies lack.

    `base_sources` maps a changed file's repository-relative path to its base source; a file
    absent from it is new, and every diagnostic in it is this diff's."""

    head_paths = [
        path for path in changed_files if path.endswith(".py") and (repo_root / path).is_file()
    ]
    head = ruff_unresolved_names(repo_root, head_paths)
    with tempfile.TemporaryDirectory(prefix="nra-base-names-") as scratch:
        base_root = Path(scratch)
        for path, source in base_sources.items():
            (base_root / path).parent.mkdir(parents=True, exist_ok=True)
            (base_root / path).write_text(source)
        base = Counter(site.key for site in ruff_unresolved_names(base_root, sorted(base_sources)))
    written = []
    for diagnostic in head:
        if base[diagnostic.key]:
            base[diagnostic.key] -= 1
        else:
            written.append(UnresolvedNameWritten(diagnostic))
    return tuple(written)
