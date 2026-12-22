from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import argparse
import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.ast_projection import CallNodeCollector, ExpressionReference
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.query_callers import CallerEdge, DefaultFactoryEdge, ReportedKind, StaticCallers, TypedReceiverEdge
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_report_rows import CallSiteRow
from nominal_refactor_advisor.query_records import _CALLABLE_MEMBER_KINDS, CallSiteTuple, matches_subtrees, normalize_subtree_prefixes
from nominal_refactor_advisor.query_verbs.base import _BatchTargetQueryVerb
from nominal_refactor_advisor.query_verbs.sinks import _ProcSinkCategory, _resolve_entrypoint_scopes
_EntryPoint = declare_record('_EntryPoint', [('scope', 'str'), ('how', 'str'), ('location', 'str')])

class _EntryPointKind(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_EntryPointKind]]]
    __registry_key__: ClassVar[str] = 'label'
    label: ClassVar[str]
    @classmethod
    def found(cls, index: RepositoryQueryIndex) -> Iterator[_EntryPoint]: return cls.found_among(index, tuple(((mod.import_name, Path(mod.source_path)) for mod in index.modules if Path(mod.source_path).is_relative_to(index.root))))
    @classmethod
    @abstractmethod
    def found_among(cls, index: RepositoryQueryIndex, own_modules: Sequence[tuple[str, Path]]) -> Iterator[_EntryPoint]: pass

def _string_argument(call: ast.Call, position: int) -> str: return ''.join((text for argument in ExpressionReference.decoded(call).arguments[position:position + 1] for text in _constant_str_values(argument)))

@dataclass(frozen=True)
class _SiteSyntax:
    calls_by_line: dict[str, dict[int, tuple[ast.Call, ...]]] = field(default_factory=dict)
    def calls(self, src_path: str, line: int, name: str) -> tuple[ast.Call, ...]:
        if src_path not in self.calls_by_line:
            collector = CallNodeCollector()
            collector.visit(ast.parse(Path(src_path).read_text(encoding='utf-8', errors='replace')))
            grouped: dict[int, list[ast.Call]] = defaultdict(list)
            for call in collector.calls: grouped[call.lineno].append(call)
            self.calls_by_line[src_path] = {lineno: tuple(calls) for lineno, calls in grouped.items()}
        return tuple((call for call in self.calls_by_line[src_path].get(line, ()) if ExpressionReference.decoded(call).called_name == name))
    def called_on_the_spot(self, src_path: str, call: ast.Call) -> bool: return any((other.func is call for other in self.calls_by_line[src_path].get(call.lineno, ())))

@dataclass(frozen=True)
class _OpenProbe:
    index: RepositoryQueryIndex
    callers: StaticCallers
    known_scopes: frozenset[str]
    syntax: _SiteSyntax = field(default_factory=_SiteSyntax)
    _BUILTINS: ClassVar[frozenset[str]] = frozenset(dir(builtins))
    def callees(self, src_path: str, site: CallSiteTuple) -> frozenset[str]:
        leaf, _dotted, line, _scope, _loop, expr = site
        return frozenset((edge.callee for edge in self.callers.edges_by_site.get((src_path, line), ()) if edge.callee.rsplit('.', 1)[-1] == leaf or edge.expr == expr))
    def names_a_value(self, callee: str) -> bool:
        owner, _dot, member = callee.rpartition('.')
        return owner in self.index.classes_by_fqn and callee not in self.known_scopes and any((row[0] == member and row[1] != 'property' for row in self.index.classes_by_fqn[owner].members))
    def declares_bare_name(self, scope: str, leaf: str) -> bool:
        parts = scope.split('.')
        return leaf in self._BUILTINS or any((f"{'.'.join(parts[:end])}.{leaf}" in self.known_scopes for end in range(len(parts), 0, -1)))
_TargetView = declare_record('_TargetView', [('reacher_leaves', 'frozenset[str]'), ('escapes', 'tuple[str, ...]')])

class _OpenEdgeKind(ReportedKind, metaclass=AutoRegisterMeta):
    @classmethod
    @abstractmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool: pass
    @classmethod
    def applies(cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe) -> bool: return True
_GetattrOpen = declare_member('_GetattrOpen', (_OpenEdgeKind,), label='getattr', meaning='a member fetched by name and called where it is fetched (`getattr(obj, name)(...)`); a literal name counts only when it names a method that reaches the target. A fetched member bound to a name and called later is a callable-value site', matches=classmethod(lambda cls, src_path, site, probe: site[1] in {'getattr', 'builtins.getattr'} and any((probe.syntax.called_on_the_spot(src_path, call) for call in probe.syntax.calls(src_path, site[2], 'getattr')))), applies=classmethod(lambda cls, src_path, site, view, probe: any((_string_argument(call, 1) in {'', *view.reacher_leaves} for call in probe.syntax.calls(src_path, site[2], 'getattr')))))
_ComputedImportOpen = declare_member('_ComputedImportOpen', (_OpenEdgeKind,), label='computed-import', meaning='a module named by a value computed at run time (a literal name is a static import)', matches=classmethod(lambda cls, src_path, site, probe: site[0] in {'import_module', '__import__'} and any((not _string_argument(call, 0) for call in probe.syntax.calls(src_path, site[2], site[0])))))
_SubprocessOpen = declare_member('_SubprocessOpen', (_OpenEdgeKind,), label='subprocess', meaning="starts another process; that process's own entry point is reported on its own", matches=classmethod(lambda cls, src_path, site, probe: bool(_ProcSinkCategory.matched_category(site[0], site[1], site[5]))))
_OpenSite = declare_record('_OpenSite', [('kind', 'str'), ('via', 'tuple[str, ...]')], _bases=(CallSiteRow,))

class _ReachStatus(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_ReachStatus]]]
    __registry_key__: ClassVar[str] = 'label'
    label: ClassVar[str]
    rank: ClassVar[int]
_Reaches = declare_member('_Reaches', (_ReachStatus,), label='REACHES', rank=0)
_Open = declare_member('_Open', (_ReachStatus,), label='OPEN', rank=1)
_DoesNotReach = declare_member('_DoesNotReach', (_ReachStatus,), label='DOES NOT REACH', rank=2)
_EntryVerdict = declare_record('_EntryVerdict', [('entry', '_EntryPoint'), ('status', 'type[_ReachStatus]'), ('chain', 'tuple[CallerEdge, ...]'), ('open_sites', 'tuple[_OpenSite, ...]')])

@dataclass(frozen=True)
class _EntryReach:
    entry: _EntryPoint
    reached_by: Mapping[str, CallerEdge]
    unresolved: tuple[tuple[type[_OpenEdgeKind], str, CallSiteTuple], ...]
    @classmethod
    def of(cls, entry: _EntryPoint, callers: StaticCallers, sites_by_scope: Mapping[str, Sequence[tuple[str, CallSiteTuple]]], probe: _OpenProbe) -> _EntryReach:
        reached_by = callers.shortest_from(entry.scope)
        unresolved: list[tuple[type[_OpenEdgeKind], str, CallSiteTuple]] = []
        for scope in (entry.scope, *reached_by):
            for src_path, site in sites_by_scope.get(scope, ()):
                for kind in _OpenEdgeKind.members():
                    if kind.matches(src_path, site, probe):
                        unresolved.append((kind, src_path, site))
                        break
        return cls(entry, reached_by, tuple(unresolved))
    def via(self, scope: str) -> tuple[str, ...]:
        hops: list[str] = [scope]
        cursor = scope
        while cursor in self.reached_by:
            cursor = self.reached_by[cursor].caller
            hops.append(cursor)
        return tuple(reversed(hops))
    def open_sites(self, index: RepositoryQueryIndex, view: _TargetView, probe: _OpenProbe) -> tuple[_OpenSite, ...]:
        return tuple(sorted((_OpenSite(kind=kind.label, location=f'{index.relpath(src_path)}:{site[2]}', scope=site[3], expr=site[5], via=self.via(site[3])) for kind, src_path, site in self.unresolved if kind.applies(src_path, site, view, probe)), key=lambda row: (len(row.via), row.location, row.kind)))

@dataclass(frozen=True)
class _ValueUses:
    locations: Mapping[str, tuple[str, ...]]
    @classmethod
    def of(cls, index: RepositoryQueryIndex, callers: StaticCallers) -> _ValueUses:
        called = {(src_path, site[2], site[0]) for src_path, sites in index.call_sites_by_path.items() for site in sites}
        modelled = {(edge.src_path, edge.line, edge.callee) for edge in callers.edges_by_kind.get(DefaultFactoryEdge, ())}
        grouped: dict[str, list[str]] = defaultdict(list)
        for src_path, refs in index.references_by_path.items():
            for target_sym, line, _scope, role, _expr in refs:
                if role == 'reference' and (src_path, line, target_sym) not in modelled: grouped[target_sym].append(f'{index.relpath(src_path)}:{line}')
        methods = frozenset((f'{cls_rec.fqn}.{member[0]}' for cls_rec in index.classes_by_fqn.values() for member in cls_rec.members if member[1] in _CALLABLE_MEMBER_KINDS))
        for edge in callers.edges_by_kind.get(TypedReceiverEdge, ()):
            if edge.callee in methods and (edge.src_path, edge.line, edge.callee.rsplit('.', 1)[-1]) not in called: grouped[edge.callee].append(edge.location(index))
        return cls({callee: tuple(locs) for callee, locs in grouped.items()})
    def of_defs(self, scopes: Sequence[str], defs: frozenset[str]) -> tuple[str, ...]: return tuple((f'{scope} at {location}' for scope in scopes if scope in defs for location in self.locations.get(scope, ())))

class ReachersQueryVerb(_BatchTargetQueryVerb):
    verb_name = 'reachers'
    help_text = 'Scopes, and with --entry-points the process entry points (`__main__` guards, `__main__.py`, pyproject scripts), whose static call graph reaches a callable, each with its shortest call chain'
    target_help = 'Target callable(s) (`Class.method`, `module.function`, bare name, or a class)'
    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--entry-points', action='store_true', help='Report each entry point (`if __name__ == "__main__"` module, `__main__.py`, [project.scripts]/entry-points target) as REACHES / OPEN / DOES NOT REACH')
        ResultLimit.add_argument(parser, default=20, what='Max rows per section and open sites per entry point')
    @classmethod
    def execute_one(cls, index: RepositoryQueryIndex, target: str, args: argparse.Namespace) -> QueryResult: return cls._report(index, (target,), args)
    @classmethod
    def execute_targets(cls, index: RepositoryQueryIndex, targets: Sequence[str], args: argparse.Namespace) -> QueryResult: return cls._report(index, targets, args)
    @classmethod
    def _report(cls, index: RepositoryQueryIndex, targets: Sequence[str], args: argparse.Namespace) -> QueryResult:
        resolved: list[tuple[str, tuple[tuple[str, str, int], ...]]] = []
        for target in targets:
            _scopes_2, _error = _resolve_entrypoint_scopes(index, target)
            scopes, error = (_scopes_2, QueryResult.from_lines((), {})) if _scopes_2 else ((((found := classes[0]).fqn, index.relpath(index.module_source_path(found.owner_module)), found.start_line),), QueryResult.from_lines((), {})) if len((classes := index.find_classes(target))) == 1 else ((), _error or QueryResult.not_found('callable', target, index.root))
            if not scopes: return error
            resolved.append((target, scopes))
        callers = StaticCallers.build(index)
        reachers_by_target = {target: callers.shortest_to(tuple((scope for scope, _rel, _line in scopes))) for target, scopes in resolved}
        limit: ResultLimit = args.limit
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        lines = [f"REACHERS {' '.join(targets)}{(' --entry-points' if args.entry_points else '')}  root={index.root}"]
        lines.extend(('  target ' + target + ': ' + ', '.join((f'{scope} ({rel}:{line})' for scope, rel, line in scopes)) for target, scopes in resolved))
        lines.append('  edges followed (static, from the cached index):')
        lines.extend((f'    {kind.label}: {kind.meaning}' for kind in callers.kinds))
        payload: dict[str, object] = {'root': str(index.root), 'targets': [{'target': target, 'scopes': [{'scope': scope, 'file': rel, 'line': line} for scope, rel, line in scopes]} for target, scopes in resolved], 'edges_followed': {kind.label: kind.meaning for kind in callers.kinds}}
        if args.entry_points:
            entries_by_scope: dict[str, list[_EntryPoint]] = defaultdict(list)
            for _kind in _EntryPointKind.__registry__.values():
                for entry in _kind.found(index):
                    if matches_subtrees(entry.location, subtrees): entries_by_scope[entry.scope].append(entry)
            entries = tuple((_EntryPoint(_scope, '; '.join((entry.how for entry in _found)), _found[0].location) for _scope, _found in sorted(entries_by_scope.items())))
            sites_by_scope: dict[str, list[tuple[str, CallSiteTuple]]] = defaultdict(list)
            for src_path, sites in index.call_sites_by_path.items():
                for site in sites: sites_by_scope[site[3]].append((src_path, site))
            callable_scopes = StaticCallers.callable_scopes(index)
            defs = callable_scopes | frozenset((_scope for _scope in sites_by_scope if _scope.rpartition('.')[0] in callable_scopes))
            probe = _OpenProbe(index, callers, defs | frozenset(sites_by_scope) | frozenset(index.classes_by_fqn))
            entry_reaches = {entry.scope: _EntryReach.of(entry, callers, sites_by_scope, probe) for entry in entries}
            value_uses = _ValueUses.of(index, callers)
            lines.append('  open call sites (not followed; an entry point with no static chain but')
            lines.append('  one of these in its static reach is OPEN, not DOES NOT REACH):')
            lines.extend((f'    {_kind.label}: {_kind.meaning}' for _kind in _OpenEdgeKind.members()))
            lines.append("  caveat: a static over-approximation. REACHES names a chain the index sees; DOES NOT REACH means no chain and no open site in the entry point's static reach.")
            target_payloads: list[dict[str, object]] = []
            for _target, _scopes_3 in resolved:
                _reachers = reachers_by_target[_target]
                reaching_defs = (*(_row[0] for _row in _scopes_3), *_reachers)
                view = _TargetView(reacher_leaves=frozenset((_scope.rsplit('.', 1)[-1] for _scope in reaching_defs if _scope in callable_scopes)), escapes=value_uses.of_defs(reaching_defs, defs))
                verdicts = []
                for entry in entries:
                    chain = StaticCallers.chain(_reachers, entry.scope)
                    open_sites = () if chain else entry_reaches[entry.scope].open_sites(index, view, probe)
                    verdicts.append(_EntryVerdict(entry, _Reaches if chain else _Open if open_sites else _DoesNotReach, chain, open_sites))
                verdicts.sort(key=lambda _row: (_row.status.rank, len(_row.chain), _row.entry.scope))
                counts = {status.label: 0 for status in _ReachStatus.__registry__.values()}
                for verdict in verdicts: counts[verdict.status.label] += 1
                lines.append('')
                lines.append(f'[{_target}] entry points: {len(verdicts)} | ' + ' | '.join((f'{label} {count}' for label, count in counts.items())))
                lines.append(f'  defs reaching it used as values ({len(view.escapes)}): ' + (', '.join(view.escapes[:5]) + (' ...' if len(view.escapes) > 5 else '') if view.escapes else 'none, so callable-value sites cannot reach it'))
                by_status: dict[str, list[_EntryVerdict]] = defaultdict(list)
                for _verdict in verdicts: by_status[_verdict.status.label].append(_verdict)
                for _label, _rows in by_status.items():
                    for _verdict in limit.take(_rows):
                        _entry = _verdict.entry
                        lines.append(f'  [{_label}] {_entry.scope}  ({_entry.how}; {_entry.location})')
                        if _verdict.chain:
                            lines.append(f'    chain ({len(_verdict.chain)} hops):')
                            lines.extend((f'      {_edge_2.report_line(index)}' for _edge_2 in _verdict.chain))
                        if (_sites := _verdict.open_sites): lines.append(f'    open sites in its static reach ({len(_sites)}):')
                        lines.extend((f"      [{_site.kind}] {_site.location} in {_site.scope} :: {_site.expr}  (via {' -> '.join(_site.via)})" for _site in limit.take(_sites)))
                        lines.extend(limit.more(len(_sites), '      '))
                    lines.extend(limit.more(len(_rows), '  '))
                target_payloads.append({'target': _target, 'counts': counts, 'defs_used_as_values': list(view.escapes), 'entry_points': [{'scope': verdict.entry.scope, 'how': verdict.entry.how, 'location': verdict.entry.location, 'status': verdict.status.label, 'chain': [_edge.report_payload(index) for _edge in verdict.chain], 'open_sites': [site.to_payload() for site in verdict.open_sites]} for verdict in verdicts]})
            payload['open_kinds'] = {_kind.label: _kind.meaning for _kind in _OpenEdgeKind.members()}
            payload['entry_point_reports'] = target_payloads
            return QueryResult.from_lines(lines, payload)
        reacher_payloads: list[dict[str, object]] = []
        for target, _scopes in resolved:
            reachers = reachers_by_target[target]
            rows = sorted(((len(StaticCallers.chain(reachers, scope)), scope, edge) for scope, edge in reachers.items() if matches_subtrees(index.relpath(edge.src_path), subtrees)), key=lambda row: (row[0], row[1]))
            lines.append('')
            lines.append(f'[{target}] reached by {len(rows)} scope(s) (hops to target):')
            lines.extend((f'  [{hops}] {scope}  first hop: {edge.report_line(index)}' for hops, scope, edge in limit.take(rows)))
            lines.extend(limit.more(len(rows), '  '))
            reacher_payloads.append({'target': target, 'reachers': [{'scope': scope, 'hops': hops, 'first_hop': edge.report_payload(index)} for hops, scope, edge in rows]})
        payload['reacher_reports'] = reacher_payloads
        return QueryResult.from_lines(lines, payload)
