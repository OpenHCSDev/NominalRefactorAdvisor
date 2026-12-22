from __future__ import annotations
import ast
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from nominal_refactor_advisor.audit.project import Project, StoredFormat
from nominal_refactor_advisor.audit.gate import ChangeMeasure, Compared, Counts, MeasureCount, PhaseSiteCount

@dataclass(frozen=True)
class UncarriedFormatCount(MeasureCount):
    record: str
    key: str
    @property
    def text(self) -> str: return f'{super().text}:{self.record}::{self.key}'

class UncarriedRecordFormat(ChangeMeasure):
    @staticmethod
    def declares_version(source: bytes) -> bool:
        for node in ast.walk(ast.parse(source)):
            for item in node.body if isinstance(node, ast.ClassDef) else ():
                match item:
                    case ast.AnnAssign(target=ast.Name(id='version')) | ast.Assign(targets=[ast.Name(id='version')]): return True
        return False
    @classmethod
    def formats(cls, repo: Project, ref: str, root: str, changed: set[str]) -> dict[str, StoredFormat]:
        versioned = {path for path, source in repo.sources(ref, changed & repo.python_paths(ref, root)) if cls.declares_version(source)}
        return {} if not versioned else repo.memo(partial(repo.stored_formats, ref, root, versioned), cls.__name__, repo.revision(ref), root, *sorted(changed))
    @classmethod
    def counted(cls, repo: Project, base: str, head: str, changed: set[str], root: str) -> tuple[Counts, Counts]:
        carried = repo.carried(base, head)
        before = cls.formats(repo, base, root, changed)
        return (dict.fromkeys((uncarried := {UncarriedFormatCount(cls, name, form.narrowed(before[name])[0]): 1 for name, form in cls.formats(repo, head, root, changed).items() if name in before and (not form.widens(before[name])) and (before[name].version == form.version or not carried)}), 0), uncarried)

class DonePhaseBroken(Compared):
    @classmethod
    def parts(cls, repo: Project, base: str, head: str, changed: set[str], root: str) -> tuple[Callable[[], object], ...]: return () if root not in repo.guard_roots() else tuple((partial(cls.failing, repo, repo.revision(ref)) for ref in (base, head)))
    @classmethod
    def combine(cls, results: list, repo: Project, base: str, head: str, changed: set[str], root: str) -> tuple[Counts, Counts]:
        if not results: return ({}, {})
        before, after = results
        head_commit = repo.revision(head)
        return (dict.fromkeys((broken := {PhaseSiteCount(cls, guard, site): 1 for guard in sorted(after - before, key=lambda guard: guard.__name__) for site in repo.guard_sites(head_commit, guard)}), 0), broken)
    @classmethod
    def failing[Guard](cls, repo: Project[Guard], commit: str) -> frozenset[type[Guard]]: return repo.memo(partial(repo.failing_guards, commit), cls.__name__, commit)
