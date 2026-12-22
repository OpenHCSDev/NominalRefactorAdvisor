from __future__ import annotations
from typing import ClassVar
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import json
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.audit.checkers import CheckerSite, LintFindings
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty
UNRESOLVED_NAME_RULES = ('F821', 'F823')
"""ruff's undefined-name and local-read-before-assignment rules."""
RuffNameSite = declare_record('RuffNameSite', [('line_text', 'str')], _bases=(CheckerSite,), namespace={'key': property(lambda self: (self.path, self.message, self.line_text))})
RuffTargetVersion = declare_member('RuffTargetVersion', arguments=property(lambda self: ()))
ExplicitRuffTargetVersion = declare_record('ExplicitRuffTargetVersion', [('version', 'str')], _bases=(RuffTargetVersion,), namespace={'arguments': property(lambda self: ('--target-version', self.version))})

@dataclass(frozen=True)
class RuffInvocation:
    root: Path
    def run(self, *arguments: str) -> subprocess.CompletedProcess[str]: return subprocess.run((sys.executable, '-I', '-m', 'ruff', *arguments), cwd=self.root, capture_output=True, text=True, check=True)
    def target_version(self, relative_path: str) -> RuffTargetVersion:
        requirement: str | None = None
        if (project := DeclaredRoot.nearest_pyproject(self.root / relative_path)) is not None:
            match tomllib.loads(project.read_text()):
                case {'project': {'requires-python': str(value)}}: requirement = value
                case {'project': {'requires-python': _}}: raise ValueError(f'{project}: requires-python must be a string')
        cache_home = advisor_cache_layout.persistent_cache_home()
        cache_home.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='nra-python-target-', dir=cache_home) as scratch:
            policy_root = Path(scratch)
            policy = '[tool.ruff]\n'
            if requirement is not None: policy += '\n[project]\nrequires-python = ' + json.dumps(requirement) + '\n'
            (policy_root / 'pyproject.toml').write_text(policy)
            settings = RuffInvocation(policy_root).run('check', '--show-settings', 'pyproject.toml')
        prefix = 'linter.unresolved_target_version = '
        if len((versions := tuple((line.removeprefix(prefix).strip() for line in settings.stdout.splitlines() if line.startswith(prefix))))) != 1:
            raise ValueError(f'{self.root}: Ruff did not report one project Python target')
        return RuffTargetVersion() if versions[0] == 'none' else ExplicitRuffTargetVersion('py' + versions[0].replace('.', ''))

def ruff_unresolved_names(root: Path, relative_paths: Sequence[str], *, target_version: RuffTargetVersion) -> list[RuffNameSite]:
    if not relative_paths: return []
    completed = RuffInvocation(root).run('check', '--isolated', *target_version.arguments, '--no-cache', '--exit-zero', '--select', ','.join(UNRESOLVED_NAME_RULES), '--output-format', 'concise', *relative_paths)
    lines = {path: (root / path).read_text().splitlines() for path in relative_paths}
    return [RuffNameSite(site.path, site.line, site.message, lines[site.path][site.line - 1].strip()) for site in LintFindings.reported(completed.stdout)]

UnresolvedNameWritten = declare_record('UnresolvedNameWritten', [('diagnostic', 'RuffNameSite'), ('pattern_id', 'ClassVar[PatternId]', PatternId.UNRESOLVED_NAME_WRITTEN)], _bases=(DiffGateFinding,), namespace={'detector_id': 'unresolved_name_written', 'title': 'Diff writes a name nothing binds', 'why': 'Python looks a free name up only when the line runs: the module imports and every test that skips the line passes, and the first call raises NameError or UnboundLocalError (Paper1 Cor 4.10; FAIL-LOUD).', 'capability_gap': 'import the name, or rename the local that shadows it', 'capability_tags': (CapabilityTag.FAIL_LOUD_CONTRACTS,), 'observation_tags': (ObservationTag.PARTIAL_VIEW,), 'relation': ConstantProperty[str]('ruff F821/F823 in isolated mode, absent from the base copy'), 'summary': property(lambda self: f'{self.diagnostic.message}: `{self.diagnostic.line_text}`. It imports cleanly and fails when this line runs.'), 'evidence': property(lambda self: (SourceLocation(self.diagnostic.path, self.diagnostic.line, self.diagnostic.line_text),))})

def unresolved_names_written(repo_root: Path, changed_files: Sequence[str], base_sources: Mapping[str, str]) -> tuple[UnresolvedNameWritten, ...]:
    head_paths = frozenset((path for path in changed_files if path.endswith('.py') and (repo_root / path).is_file()))
    projects: dict[Path | None, list[str]] = {}
    for path in sorted(head_paths | base_sources.keys()): projects.setdefault(DeclaredRoot.nearest_pyproject(repo_root / path), []).append(path)
    if not projects: return ()
    head: list[RuffNameSite] = []
    base: Counter[tuple[str, str, str]] = Counter()
    cache_home = advisor_cache_layout.persistent_cache_home()
    cache_home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nra-base-names-', dir=cache_home) as scratch:
        base_root = Path(scratch)
        for path, source in base_sources.items():
            (base_root / path).parent.mkdir(parents=True, exist_ok=True)
            (base_root / path).write_text(source)
        for paths in projects.values():
            target_version = RuffInvocation(repo_root).target_version(paths[0])
            head.extend(ruff_unresolved_names(repo_root, tuple((path for path in paths if path in head_paths)), target_version=target_version))
            base.update((site.key for site in ruff_unresolved_names(base_root, tuple((path for path in paths if path in base_sources)), target_version=target_version)))
    written = []
    for diagnostic in head:
        if base[diagnostic.key]: base[diagnostic.key] -= 1
        else: written.append(UnresolvedNameWritten(diagnostic))
    return tuple(written)
