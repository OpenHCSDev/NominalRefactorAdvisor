"""Measure structural debt in a Python package, or in what changed between two revisions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.audit.census import Census, CensusRun, Undeclared
from nominal_refactor_advisor.audit.repository import Repository
from nominal_refactor_advisor.audit.measures import NodeCount, Tally
from typing import ClassVar
from nominal_refactor_advisor.audit.measures import Headline

def count_table_render(label: str, tally: Tally) -> str: return '\n'.join([f'change in counts ({label}): read these first when code was deleted as well as added', *[f'  {m.family_name:<24}{tally[m]:>+8}' for m in NodeCount.members()], f"  {'code lines':<24}{tally.code_lines:>+8}"])

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', type=Path, default=Path('.'))
    ap.add_argument('--root', required=True, help='package directory, e.g. src/toad')
    ap.add_argument('--rev', default='HEAD')
    ap.add_argument('--exclude', action='append', default=[], help='path prefix to leave out (repeatable)')
    ap.add_argument('--top', type=int, default=12)
    ap.add_argument('--json', type=Path)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--base', metavar='REV', help='measure what changed between this revision and --rev')
    modes.add_argument('--upstream', metavar='REV', help='compare upstream at the merge-base with everything the fork changed since')
    return ap

def main() -> int:
    args = parser().parse_args()
    census_run = CensusRun(Repository(args.repo), Undeclared())
    excluded = tuple(args.exclude)
    def includes(p: str) -> bool: return not p.startswith(excluded)
    def snap(rev: str) -> Census: return Census.of(census_run.table, (census_run.measure(rev, p) for p in sorted(census_run.repo.python_paths(rev, args.root)) if includes(p)))
    def changes(base: str) -> Census: return Census.of(census_run.table, (c.delta(census_run, base, args.rev) for c in census_run.repo.python_changes(base, args.rev, args.root) if includes(c.path)))
    if args.base:
        c = changes(args.base)
        label = f'{args.base}..{args.rev}'
        rendered = '\n\n'.join(p for p in (f'changed between {label} (touched files, after minus before)', count_table_render(label, c.tally), density_table_render((('added', c.tally),)), c.render_coverage(), c.render_top(args.top)) if p)
        payload: object = {'base': args.base, 'rev': args.rev, 'change': json_report_object(c)}
    elif args.upstream:
        mb = census_run.repo.merge_base(args.rev, args.upstream)
        up, fk = snap(mb), changes(mb)
        rendered = '\n\n'.join(p for p in (f'upstream measured at merge-base {mb[:10]}; fork = everything changed since', density_table_render((('upstream', up.tally), ('fork adds', fk.tally))), up.render_coverage(), fk.render_coverage(), fk.render_top(args.top)) if p)
        payload = {'merge_base': mb, 'upstream': json_report_object(up), 'fork': json_report_object(fk)}
    else:
        c = snap(args.rev)
        rendered = '\n\n'.join(p for p in (f'snapshot at {args.rev}', density_table_render((('snapshot', c.tally),)), c.render_coverage(), c.render_top(args.top)) if p)
        payload = {'snapshot': json_report_object(c)}
    print(rendered)
    if args.json: args.json.write_text(json.dumps(payload, indent=1))
    return 0


minimum_lines: int = 500


def density_table_render(columns: tuple[tuple[str, Tally], ...]) -> str:
    if any((tally.code_lines < minimum_lines for _, tally in columns)): return f'(densities omitted: under {minimum_lines} net code lines, a ratio of changes to net lines is meaningless)'
    header = 'per 1,000 code lines'.ljust(24) + ''.join((name.rjust(14) for name, _ in columns))
    rows = [measure.family_name.ljust(24) + ''.join((f'{tally.density(measure):14.2f}' for _, tally in columns)) for measure in NodeCount.members()]
    headline = ' + '.join((m.family_name for m in Headline.members()))
    rows.append('HEADLINE'.ljust(24) + ''.join((f'{tally.headline():14.1f}' for _, tally in columns)) + f'   ({headline})')
    rows.append('code lines'.ljust(24) + ''.join((f'{tally.code_lines:14}' for _, tally in columns)))
    return '\n'.join([header, *rows])


if __name__ == '__main__': raise SystemExit(main())
