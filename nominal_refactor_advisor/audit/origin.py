from __future__ import annotations
import collections
import re
from dataclasses import dataclass, field
from nominal_refactor_advisor.audit.measures import Measured, Tally, interpreter
from nominal_refactor_advisor.audit.repository import Repository

_GH_MERGE = re.compile(r'Merge pull request #(\d+) from [^/\s]+/(\S+)')
_SQ_MERGE = re.compile(r'\(#(\d+)\)\s*$')

@dataclass(frozen=True)
class ModuleOrigin:
    merged_at: int
    number: int | None
    text: str
    def kind(self, refactor_branches: re.Pattern) -> str: return 'direct' if self.number is None else ('refactor' if refactor_branches.search(self.text) else 'feature')
    def label(self) -> str: return f'direct  {self.text[:48]}' if self.number is None else f'#{self.number:<5} {self.text[:48]}'
    @property
    def branch_kind(self) -> str: return 'direct' if self.number is None else self.text.partition('/')[0]

def origin_of(repo: Repository, rev: str, path: str) -> ModuleOrigin: return decode_origin((added := repo.added_at(rev, path)).time, added.subject)

def decode_origin(merged_at: int, subject: str) -> ModuleOrigin:
    if (m := _GH_MERGE.search(subject)): return ModuleOrigin(merged_at, int(m.group(1)), m.group(2))
    if (s := _SQ_MERGE.search(subject)): return ModuleOrigin(merged_at, int(s.group(1)), subject)
    return ModuleOrigin(merged_at, None, subject)

@dataclass
class Attribution:
    since: str
    rev: str
    by_kind: dict[str, list] = field(default_factory=lambda: collections.defaultdict(lambda: [0, Tally()]))
    by_origin: dict[ModuleOrigin, list] = field(default_factory=lambda: collections.defaultdict(lambda: [0, Tally()]))
    timing: collections.Counter = field(default_factory=collections.Counter)
    unparsed: list[str] = field(default_factory=list)
    def record(self, origin: ModuleOrigin, kind: str, measured: Measured, foundation: ModuleOrigin | None) -> None:
        g = self.by_kind[kind]; g[0] += 1; g[1] = g[1] + measured.tally
        if kind != 'refactor':
            og = self.by_origin[origin]; og[0] += 1; og[1] = og[1] + measured.tally
            if foundation is not None: self.timing['merged_before' if origin.merged_at < foundation.merged_at else 'merged_after'] += 1
    def render(self, foundation: str) -> str:
        lines = [f'{sum(g[0] for g in self.by_kind.values())} modules added between {self.since} and {self.rev}', '', f"{'':<12}{'modules':>8}{'code lines':>12}{'headline /kL':>14}"]
        lines += [f'{kind:<12}{g[0]:>8}{g[1].code_lines:>12}{g[1].headline():>14.0f}' for kind, g in self.by_kind.items()]
        if self.timing:
            lines += ['', f"""feature modules relative to {foundation}: {', '.join(f"{t.replace('_', ' ')}: {n}" for t, n in self.timing.items())}""", '(first-parent merge times: when the code became visible on the main line)']
        lines += ['', 'modules by origin (feature, direct):']
        lines += [f'  {o.label():<56}{g[0]:>4} modules {g[1].code_lines:>7} lines  headline {g[1].headline():>5.0f}/kL' for o, g in sorted(self.by_origin.items(), key=lambda kv: -kv[1][1].code_lines)]
        if self.unparsed: lines += ['', f"WARNING: {len(self.unparsed)} modules did not parse under Python {interpreter()}; re-run with the project's Python."]
        return '\n'.join(lines)
