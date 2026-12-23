from __future__ import annotations
from dataclasses import dataclass
import argparse
from collections import defaultdict
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_report_rows import TextReportRow
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_MIN_FOLLOWING_SITES = 2
'Construction sites that must make the same follow-up call before it reads as a protocol.'
@dataclass(frozen=True)
class ConstructionSite:
    path: str
    line: int
    scope: str
    bound: str
    @property
    def text(self): return f"{self.path}:{self.line} {self.scope.rpartition('.')[2]} `{self.bound}`"
@dataclass(frozen=True)
class ConstructionProtocol(TextReportRow):
    constructed: str
    method: str
    following: tuple[ConstructionSite, ...]
    skipping: tuple[ConstructionSite, ...]
    literal_following: int
    @property
    def short(self): return self.constructed.rsplit('.', 1)[-1]
    @property
    def strength(self): return (self.literal_following, len(self.following), len(self.skipping))
    @property
    def remedy(self): return f'move the `{self.method}` call into `{self.short}.__init__` (take its argument as a constructor parameter) and delete it from every site'
    def lines(self): return [f'  {self.short} [{self.location}]: {len(self.following)} of {len(self.following) + len(self.skipping)} construction sites call `.{self.method}(...)` right after; {len(self.skipping)} never do', *(f'    calls    {site.text}' for site in self.following), *(f'    skips    {site.text}' for site in self.skipping), f'    Next: {self.remedy}']
def SkippedSetupCall(protocol: ConstructionProtocol, site: ConstructionSite) -> DiffGateFinding: return DiffGateFinding(_state_diffgatefinding=(protocol, site), pattern_id=PatternId.CONSTRUCTION_SITE_SKIPS_SETUP_CALL, detector_id='construction_site_skips_setup_call', title='Construction site skips the setup call its siblings make', why='Other construction sites of this class call one method on the new object before any other use; that call is a step of constructing it, and a site that skips it builds an object the others never see (Paper1 Thm 4.6; IMPL-12).', capability_gap='move the call into the constructor so no site can skip it', capability_tags=(CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), observation_tags=(ObservationTag.METHOD_ROLE,), _fn_summary=lambda self: f"`{self._state_diffgatefinding[1].bound} = {self._state_diffgatefinding[0].short}(...)` in `{self._state_diffgatefinding[1].scope}` never calls `.{self._state_diffgatefinding[0].method}(...)`, which {', '.join((site.text for site in self._state_diffgatefinding[0].following))} call right after construction; {self._state_diffgatefinding[0].remedy}.", _fn_evidence=lambda self: (SourceLocation(self._state_diffgatefinding[1].path, self._state_diffgatefinding[1].line, self._state_diffgatefinding[1].bound),), _fn_relation=lambda self: f'`{self._state_diffgatefinding[0].short}(...)` is followed by `.{self._state_diffgatefinding[0].method}(...)` at {len(self._state_diffgatefinding[0].following)} other site(s)')

def construction_protocols(index: RepositoryQueryIndex) -> list[ConstructionProtocol]:
    sites: dict[str, list[tuple[ConstructionSite, str, bool]]] = defaultdict(list)
    deferred_or_value_methods: dict[str, set[str]] = defaultdict(set)
    for module in index.modules:
        path = index.relpath(module.source_path)
        for constructed, scope, line, bound, member, literal, handed_on in module.constructions:
            if constructed not in index.classes_by_fqn: continue
            if handed_on:
                if member: deferred_or_value_methods[constructed].add(member)
                continue
            sites[constructed].append((ConstructionSite(path, line, scope, bound), member, literal))
    rows = []
    for constructed, constructed_at in sites.items():
        blocked = deferred_or_value_methods.get(constructed, set())
        calls: dict[str, list[tuple[ConstructionSite, bool]]] = defaultdict(list)
        for site, member, literal in constructed_at:
            if member and member not in blocked: calls[member].append((site, literal))
        if not calls: continue
        method, following = max(calls.items(), key=lambda item: len(item[1]))
        followed = {site for site, _ in following}
        skipping = tuple(sorted((site for site, _, _ in constructed_at if site not in followed), key=str))
        if len(following) >= _MIN_FOLLOWING_SITES and skipping:
            record = index.classes_by_fqn[constructed]
            rows.append(ConstructionProtocol(location=f'{index.relpath(index.module_source_path(record.owner_module))}:{record.start_line}', constructed=constructed, method=method, following=tuple(sorted(followed, key=str)), skipping=skipping, literal_following=sum((1 for _, literal in following if literal))))
    return sorted(rows, key=lambda row: row.strength, reverse=True)

class ConstructionProtocolsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'construction-protocols'
    help_text = 'Classes whose callers call one method right after construction at some sites and skip it at others: a step the constructor owns'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        ResultLimit.add_argument(parser, default=20, what='Classes')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        protocols = [protocol for protocol in construction_protocols(index) if cls.in_scope(args, protocol.location)]
        shown = args.limit.take(protocols)
        return QueryResult.from_lines([cls.heading(index, args), f'  summary: protocols={len(protocols)}', *(line for protocol in shown for line in protocol.lines())], {'root': str(index.root), 'in_subtrees': list(args.in_subtrees), 'protocols': [protocol.to_payload() for protocol in protocols]})
