"""Aggregates of parse outcomes, and the tables that render them."""
from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record

from dataclasses import dataclass, field
from typing import ClassVar, Iterable

from nominal_refactor_advisor.json_reports import JsonObject, JsonReport
from nominal_refactor_advisor.audit.measures import (
    Headline,
    Measure,
    MeasuredRevisions,
    MechanismOwners,
    Measured,
    NodeCount,
    NodeTable,
    ParseOutcome,
    Tally,
    Unparsed,
    interpreter,
)
from nominal_refactor_advisor.audit.repository import Repository


Undeclared = declare_member('Undeclared', (MechanismOwners,), owns_mechanism=lambda self, path: False)


CensusRun = declare_record('CensusRun', [('repo', 'Repository'), ('owners', 'MechanismOwners'), ('table', 'NodeTable', field(default_factory=NodeTable.of_family))], _bases=(MeasuredRevisions,), namespace={'read': lambda self, path, text: self.table.measure(self.owners, path, text), 'measure': lambda self, rev, path: self.read(path, self.repo.source(rev, path))})


@dataclass(frozen=True)
class Census(JsonReport):
    table: NodeTable
    measured: tuple[Measured, ...]
    unparsed: tuple[Unparsed, ...]

    @classmethod
    def of(cls, table: NodeTable, outcomes: Iterable[ParseOutcome]) -> Census:
        outcomes = tuple(outcomes)
        return cls(table, tuple(m for o in outcomes for m in o.measured()),
                   tuple(u for o in outcomes for u in o.unparsed()))

    @property
    def tally(self) -> Tally:
        return sum((o.tally for o in self.measured), Tally())

    def coverage_warning(self) -> str:
        lost = sum(o.code_lines for o in self.unparsed)
        total = lost + sum(o.code_lines for o in self.measured)
        return (f"WARNING: {len(self.unparsed)} files ({lost} of {total} code lines) did not parse under Python "
                f"{interpreter()} and were NOT measured. Re-run with the project's Python.")

    def render_coverage(self) -> str:
        return self.coverage_warning() if self.unparsed else ""

    def render_top(self, n: int) -> str:
        ranked = sorted(self.measured, key=lambda o: -o.tally.score())[:n]
        weighted = ", ".join(f"{m.family_name} x{m.weight}" for m in self.table.measures if m.weight)
        lines = [f"Top {n} files by weighted debt ({weighted}):"]
        lines += [f"  {o.tally.score():>6}  {o.path}  (code lines {o.tally.code_lines:+})" for o in ranked]
        return "\n".join(lines) if ranked else ""

    @classmethod
    def project_json_object(cls, report: Census) -> JsonObject:
        measures = report.table.measures
        return JsonObject({"tally": report.tally.as_record(measures),
                           "files": {o.path: o.tally.as_record(measures) for o in report.measured},
                           "unparsed": [o.path for o in report.unparsed]})


@dataclass(frozen=True)
class DensityTable:
    columns: tuple[tuple[str, Tally], ...]
    minimum_lines: ClassVar[int] = 500

    def render(self) -> str:
        if any(tally.code_lines < self.minimum_lines for _, tally in self.columns):
            return (f"(densities omitted: under {self.minimum_lines} net code lines, "
                    "a ratio of changes to net lines is meaningless)")
        header = "per 1,000 code lines".ljust(24) + "".join(name.rjust(14) for name, _ in self.columns)
        rows = [measure.family_name.ljust(24) + "".join(f"{tally.density(measure):14.2f}" for _, tally in self.columns)
                for measure in NodeCount.members()]
        headline = " + ".join(m.family_name for m in Headline.members())
        rows.append("HEADLINE".ljust(24) + "".join(f"{tally.headline():14.1f}" for _, tally in self.columns) + f"   ({headline})")
        rows.append("code lines".ljust(24) + "".join(f"{tally.code_lines:14}" for _, tally in self.columns))
        return "\n".join([header, *rows])


