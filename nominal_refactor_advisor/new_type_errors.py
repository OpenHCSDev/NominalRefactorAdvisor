from __future__ import annotations
from typing import ClassVar
from nominal_refactor_advisor.class_families.declarative import declare_record
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
import re
from nominal_refactor_advisor.ast_tools import ParsedModuleSet, PythonModuleInputs
from nominal_refactor_advisor.audit.checkers import CheckerSite
from nominal_refactor_advisor.type_checker_session import _LINE_IN_MESSAGE, SourceTexts, TypeErrors
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.fork_point_types import ForkPointKey, ForkPointTypes, PendingTypeComparison
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty
UNANALYZED_BASE_ARTIFACTS = ('for "__init_subclass__" of "object"',)
'Messages that say nothing about the code: the shared build skips imports it does not scan\n(`TypeErrors.options`, `follow_imports = "skip"`), so a base from an installed package\ntypes as `Any`, and mypy then checks the class keywords against `object.__init_subclass__`\n(personal-model `class WarmStatePolicy(DeclaredFamily, affix=...)`: "Unexpected keyword argument\n"affix" for "__init_subclass__" of "object""). A new file subclassing such a base would report\nit on every class.'
TypeErrorsWritten = declare_record('TypeErrorsWritten', [('path', 'str'), ('line', 'int'), ('errors', 'tuple[CheckerSite, ...]'), ('pattern_id', 'ClassVar[PatternId]', PatternId.NEW_TYPE_ERROR_WRITTEN)], _bases=(DiffGateFinding,), namespace={'detector_id': 'new_type_error_written', 'title': 'Diff introduces a type error', 'why': 'A call that omits a required field or passes the wrong type imports cleanly and passes every test that never builds it; the first run that does crashes or mislabels (Paper1 Cor 4.10; FAIL-LOUD).', 'capability_gap': 'pass what the declaration requires, or change the declaration', 'capability_tags': (CapabilityTag.FAIL_LOUD_CONTRACTS,), 'observation_tags': (ObservationTag.PARTIAL_VIEW,), 'relation': ConstantProperty[str]('mypy errors in the head build that the base build lacks, matched by file and message'), 'summary': property(lambda self: '; '.join((error.message for error in self.errors))), 'evidence': property(lambda self: (SourceLocation(self.path, self.line, self.errors[0].message),))})
TypeErrorsReadyProgress = declare_record('TypeErrorsReadyProgress', [('findings', 'tuple[TypeErrorsWritten, ...]')], _bases=(HeavyRunProgress,), namespace={'label': 'TYPE_ERRORS_READY', 'description': property(lambda self: '\n'.join((f'Fresh type diagnostics ready: {sum((len(finding.errors) for finding in self.findings))} introduced errors; structural analysis pending', *(f'{finding.path}:{finding.line}: {finding.summary}' for finding in self.findings)))), 'publish': lambda self: (self._deliver(), None)[1], 'retain_result': lambda self, write: (write(self), None)[1]})

def _make_message_normalizer(relocated_symbols: Mapping[str, str]) -> Callable[[str], str]:
    if not relocated_symbols: return lambda message: _LINE_IN_MESSAGE.sub('line N', message)
    pattern = re.compile(f"(?<![A-Za-z0-9_.])(?:{'|'.join((re.escape(symbol) for symbol in sorted(relocated_symbols, key=len, reverse=True)))})(?![A-Za-z0-9_])")
    return lambda message: pattern.sub(lambda match: relocated_symbols[match.group(0)], _LINE_IN_MESSAGE.sub('line N', message))

def _format_introduced_type_errors(head: TypeErrors, built: TypeErrors, repo_root: Path, renamed: Mapping[str, str], relocated_symbols: Mapping[str, str]={}) -> tuple[TypeErrorsWritten, ...]:
    head_key = {str(Path(path).resolve()): path for path in head.by_file}
    moved = {str((repo_root / old).resolve()): head_key.get(str((repo_root / new).resolve()), str((repo_root / new).resolve())) for old, new in renamed.items()}
    base = TypeErrors({moved.get(str(Path(path).resolve()), path): errors for path, errors in built.by_file.items()})
    normalize_message = _make_message_normalizer(relocated_symbols)
    gone_messages = Counter((normalize_message(error.message) for error in base.introduced_since(head)))
    by_line: defaultdict[tuple[str, int], list[CheckerSite]] = defaultdict(list)
    for error in head.introduced_since(base):
        if any((artifact in error.message for artifact in UNANALYZED_BASE_ARTIFACTS)): continue
        if gone_messages[(norm_message := normalize_message(error.message))]:
            gone_messages[norm_message] -= 1
            continue
        by_line[Path(error.path).resolve().as_posix(), error.line].append(error)
    return tuple((TypeErrorsWritten(path, line, tuple(errors)) for (path, line), errors in sorted(by_line.items())))

@dataclass(frozen=True)
class PendingTypeErrorsWritten:
    pending: PendingTypeComparison
    repo_root: Path
    renamed: Mapping[str, str]
    relocated_symbols: Mapping[str, str] = field(default_factory=dict)
    @cached_property
    def _result(self) -> TypeErrorsReadyProgress:
        head, built = self.pending.wait()
        return TypeErrorsReadyProgress(_format_introduced_type_errors(head, built, self.repo_root, self.renamed, self.relocated_symbols))
    @cached_property
    def _published(self) -> TypeErrorsReadyProgress:
        result = self._result
        result.publish()
        return result
    def finish(self) -> tuple[TypeErrorsWritten, ...]: return self._published.findings
    def publish_ready(self) -> None:
        if self.pending.ready(): self.finish()
    @contextmanager
    def overlapping(self) -> Iterator[None]:
        try:
            with HeavyRunProgress.observing(self.publish_ready): yield
        finally: self.terminate()
    def terminate(self) -> None: self.pending.terminate()

def start_type_errors_written(head_modules: ParsedModuleSet, base_modules: ParsedModuleSet, repo_root: Path, renamed: Mapping[str, str], fork_point: ForkPointKey, *, baseline_inputs: PythonModuleInputs | None=None, relocated_symbols: Mapping[str, str] | None=None) -> PendingTypeErrorsWritten:
    return PendingTypeErrorsWritten(ForkPointTypes.start_compared(fork_point, SourceTexts(tuple(head_modules)), SourceTexts(tuple(base_modules)), baseline_inputs=baseline_inputs), repo_root, renamed, dict(relocated_symbols or {}))

def type_errors_written(head_modules: ParsedModuleSet, base_modules: ParsedModuleSet, repo_root: Path, renamed: Mapping[str, str], fork_point: ForkPointKey, *, baseline_inputs: PythonModuleInputs | None=None, relocated_symbols: Mapping[str, str] | None=None) -> tuple[TypeErrorsWritten, ...]:
    head, built = ForkPointTypes.compared(fork_point, SourceTexts(tuple(head_modules)), SourceTexts(tuple(base_modules)), baseline_inputs=baseline_inputs)
    return _format_introduced_type_errors(head, built, repo_root, renamed, dict(relocated_symbols or {}))
