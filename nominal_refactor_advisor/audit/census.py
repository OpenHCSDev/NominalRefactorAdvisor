from __future__ import annotations
from nominal_refactor_advisor.codemod_payload import PayloadObject
from nominal_refactor_advisor.audit.repository import Repository
from dataclasses import dataclass, field
from typing import ClassVar, Iterable
from nominal_refactor_advisor.audit.measures import (
    Headline,
    MechanismOwners,
    Measured,
    NodeCount,
    NodeTable,
    Tally,
    Unparsed,
    interpreter,
)

def Undeclared() -> MechanismOwners:
    return MechanismOwners(_fn_owns_mechanism=lambda path: False)

@dataclass(frozen=True)
class CensusRun:
    repo: Repository
    owners: MechanismOwners
    table: NodeTable = field(default_factory=NodeTable.of_family)

    def read(self, path, text):
        return self.table.measure(self.owners, path, text)

    def measure(self, rev, path):
        return self.read(path, self.repo.source(rev, path))

@dataclass(frozen=True)
class Census:
    table: NodeTable
    measured: tuple[Measured, ...]
    unparsed: tuple[Unparsed, ...]

    @classmethod
    def of(cls, table: NodeTable, outcomes: Iterable[Measured | Unparsed]) -> Census:
        outcomes = tuple(outcomes)
        return cls(table, tuple((m for o in outcomes for m in o.measured())), tuple((u for o in outcomes for u in o.unparsed())))

    @property
    def tally(self) -> Tally:
        return sum((o.tally for o in self.measured), Tally())

    def coverage_warning(self) -> str:
        lost = sum((o.code_lines for o in self.unparsed))
        return f"WARNING: {len(self.unparsed)} files ({lost} of {lost + sum((o.code_lines for o in self.measured))} code lines) did not parse under Python {interpreter()} and were NOT measured. Re-run with the project's Python."

    def render_coverage(self) -> str:
        return self.coverage_warning() if self.unparsed else ''

    def render_top(self, n: int) -> str:
        ranked = sorted(self.measured, key=lambda o: -o.tally.score())[:n]
        lines = [f"Top {n} files by weighted debt ({', '.join((f'{m.family_name} x{m.weight}' for m in self.table.measures if m.weight))}):"]
        lines += [f'  {o.tally.score():>6}  {o.path}  (code lines {o.tally.code_lines:+})' for o in ranked]
        return '\n'.join(lines) if ranked else ''
