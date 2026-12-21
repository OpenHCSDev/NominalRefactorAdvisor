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

import json
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.audit.checkers import CheckerSite, LintFindings
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty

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


class RuffTargetVersion:
    """An unresolved Ruff target deliberately leaves its own default in force."""

    @property
    def arguments(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class ExplicitRuffTargetVersion(RuffTargetVersion):
    version: str

    @property
    def arguments(self) -> tuple[str, ...]:
        return ('--target-version', self.version)


@dataclass(frozen=True)
class RuffInvocation:
    """Ruff's interpreter and project directory for settings and isolated diagnostics."""

    root: Path

    def run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            (sys.executable, "-I", "-m", "ruff", *arguments),
            cwd=self.root,
            capture_output=True,
            text=True,
            check=True,
        )

    def target_version(self, relative_path: str) -> RuffTargetVersion:
        """Let Ruff interpret the source project's requires-python in an isolated project."""
        requirement: str | None = None
        project = DeclaredRoot.nearest_pyproject(self.root / relative_path)
        if project is not None:
            match tomllib.loads(project.read_text()):
                case {"project": {"requires-python": str(value)}}:
                    requirement = value
                case {"project": {"requires-python": _}}:
                    raise ValueError(f"{project}: requires-python must be a string")
        cache_home = advisor_cache_layout.persistent_cache_home()
        cache_home.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="nra-python-target-", dir=cache_home) as scratch:
            policy_root = Path(scratch)
            policy = "[tool.ruff]\n"
            if requirement is not None:
                policy += "\n[project]\nrequires-python = " + json.dumps(requirement) + "\n"
            (policy_root / "pyproject.toml").write_text(policy)
            settings = RuffInvocation(policy_root).run(
                "check", "--show-settings", "pyproject.toml"
            )
        prefix = "linter.unresolved_target_version = "
        versions = tuple(
            line.removeprefix(prefix).strip()
            for line in settings.stdout.splitlines()
            if line.startswith(prefix)
        )
        if len(versions) != 1:
            raise ValueError(f"{self.root}: Ruff did not report one project Python target")
        if versions[0] == 'none':
            return RuffTargetVersion()
        return ExplicitRuffTargetVersion('py' + versions[0].replace('.', ''))


def ruff_unresolved_names(
    root: Path, relative_paths: Sequence[str], *, target_version: RuffTargetVersion
) -> list[RuffNameSite]:
    """F821/F823 with isolated rules and the source project's resolved language target."""
    if not relative_paths:
        return []
    completed = RuffInvocation(root).run(
        "check",
        "--isolated",
        *target_version.arguments,
        "--no-cache",
        "--exit-zero",
        "--select",
        ",".join(UNRESOLVED_NAME_RULES),
        "--output-format",
        "concise",
        *relative_paths,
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

    relation = ConstantProperty[str]('ruff F821/F823 in isolated mode, absent from the base copy')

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
    """New F821/F823 diagnostics under each source project's current language policy.

    The same policy checks head and base text; the base snapshot must not accidentally
    acquire Ruff's default target when it loses its original project directory.
    """
    head_paths = frozenset(
        path for path in changed_files if path.endswith(".py") and (repo_root / path).is_file()
    )
    projects: dict[Path | None, list[str]] = {}
    for path in sorted(head_paths | base_sources.keys()):
        project = DeclaredRoot.nearest_pyproject(repo_root / path)
        projects.setdefault(project, []).append(path)
    if not projects:
        return ()
    head: list[RuffNameSite] = []
    base: Counter[tuple[str, str, str]] = Counter()
    cache_home = advisor_cache_layout.persistent_cache_home()
    cache_home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nra-base-names-", dir=cache_home) as scratch:
        base_root = Path(scratch)
        for path, source in base_sources.items():
            (base_root / path).parent.mkdir(parents=True, exist_ok=True)
            (base_root / path).write_text(source)
        for paths in projects.values():
            target_version = RuffInvocation(repo_root).target_version(paths[0])
            head.extend(ruff_unresolved_names(
                repo_root, tuple(path for path in paths if path in head_paths),
                target_version=target_version,
            ))
            base.update(
                site.key for site in ruff_unresolved_names(
                    base_root, tuple(path for path in paths if path in base_sources),
                    target_version=target_version,
                )
            )
    written = []
    for diagnostic in head:
        if base[diagnostic.key]:
            base[diagnostic.key] -= 1
        else:
            written.append(UnresolvedNameWritten(diagnostic))
    return tuple(written)
