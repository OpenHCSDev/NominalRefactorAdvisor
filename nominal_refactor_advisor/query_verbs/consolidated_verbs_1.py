from __future__ import annotations
import argparse
import ast
import builtins
import re
import subprocess
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_arguments import BindLeadingArgArguments
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.dependency_invalidation import SourceDependencyGraph
from nominal_refactor_advisor.ghost_telemetry import GhostHitRecord, GhostTelemetryStore
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.query_callers import CallerEdge, DefaultFactoryEdge, ReportedKind, StaticCallers, TypedReceiverEdge
from nominal_refactor_advisor.query_cross_repo import with_sibling_field_uses
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import AccessMode, CallSiteTuple, CallableDecl, ClassMemberTuple, QueryClassRecord, ReadAccess, _CALLABLE_MEMBER_KINDS, _is_receiver_param_name, is_public_concrete_callable, matches_subtrees, normalize_subtree_prefixes
from nominal_refactor_advisor.query_report_rows import CallSiteRow, QueryReportRow, TextReportRow
from nominal_refactor_advisor.query_stale_references import SourceMemberReadCoverage, StaleReferences
from nominal_refactor_advisor.query_verbs.base import IndexRepoMap, MergedSiblingsQueryVerbMixin, SubtreeScoped, SubtreeScopedQueryVerb, _BatchTargetQueryVerb, _FileTargetQueryVerb
from nominal_refactor_advisor.query_verbs.sinks import _InterproceduralCallResolver, _ProcSinkCategory, _resolve_entrypoint_scopes
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily, ProjectEntryPoints
from nominal_refactor_advisor.semantic_match import iter_ast_nodes
from pathlib import Path
from typing import ClassVar

def run_git_authority_run(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]: return subprocess.run(['git', '-C', str(root), *arguments], check=False, capture_output=True, text=True)


def git_command_output_success_lines(result: subprocess.CompletedProcess[str]) -> tuple[str, ...]: return () if result.returncode != 0 else tuple(result.stdout.splitlines())


def changed_python_paths(root: Path, compare_ref: str='HEAD') -> tuple[str, ...]:
    if (diff_result := run_git_authority_run(root, 'diff', '--name-only', compare_ref)).returncode != 0: return ()
    untracked_paths = git_command_output_success_lines(run_git_authority_run(root, 'ls-files', '--others', '--exclude-standard', '*.py'))
    return sorted_tuple({path for path in (*diff_result.stdout.splitlines(), *untracked_paths) if path.endswith('.py')})

@dataclass(frozen=True)
class _EntryPoint:
    scope: str
    how: str
    location: str
class _EntryPointKind(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_EntryPointKind]]]
    __registry_key__: ClassVar[str] = 'label'
    label: ClassVar[str]
    @classmethod
    def found(cls, index: RepositoryQueryIndex) -> Iterator[_EntryPoint]: return cls.found_among(index, tuple(((mod.import_name, Path(mod.source_path)) for mod in index.modules if Path(mod.source_path).is_relative_to(index.root))))
    @classmethod
    @abstractmethod
    def found_among(cls, index: RepositoryQueryIndex, own_modules: Sequence[tuple[str, Path]]) -> Iterator[_EntryPoint]: pass
class _MainGuardEntry(_EntryPointKind):
    label = 'main-guard'
    @classmethod
    def found_among(cls, index: RepositoryQueryIndex, own_modules: Sequence[tuple[str, Path]]) -> Iterator[_EntryPoint]:
        for import_name, path in own_modules:
            source = path.read_text(encoding='utf-8', errors='replace')
            if '__main__' not in source: continue
            for statement in ast.parse(source).body:
                if ModuleReferenceFamily.is_main_guard(statement):
                    yield _EntryPoint(import_name, 'if __name__ == "__main__"', f'{index.relpath(str(path))}:{statement.lineno}')
class _PackageMainEntry(_EntryPointKind):
    label = 'package-main'
    @classmethod
    def found_among(cls, index: RepositoryQueryIndex, own_modules: Sequence[tuple[str, Path]]) -> Iterator[_EntryPoint]:
        for import_name, path in own_modules:
            if path.name == '__main__.py': yield _EntryPoint(import_name, '__main__.py', f'{index.relpath(str(path))}:1')
class _ProjectScriptEntry(_EntryPointKind):
    label = 'project-script'
    @classmethod
    def found_among(cls, index: RepositoryQueryIndex, own_modules: Sequence[tuple[str, Path]]) -> Iterator[_EntryPoint]:
        directories = {directory for _name, path in own_modules for directory in (path.parent, *path.parent.parents) if directory.is_relative_to(index.root)}
        declared_lines = {sym.fqn: f'{index.relpath(mod.source_path)}:{sym.start_line}' for mod in index.modules for sym in mod.symbols}
        for pyproject in sorted((directory / 'pyproject.toml' for directory in directories if (directory / 'pyproject.toml').is_file())):
            for name, target in ProjectEntryPoints.declared_targets(pyproject):
                module, _colon, attr = target.partition('[')[0].strip().partition(':')
                scope = f'{module.strip()}.{attr.strip()}' if attr.strip() else module.strip()
                yield _EntryPoint(scope, f'pyproject {name} = {target!r}', declared_lines.get(scope, index.relpath(str(pyproject))))
def _string_argument(call: ast.Call, position: int) -> str: return ''.join((text for argument in ExpressionReference.decoded(call).arguments[position:position + 1] for text in _constant_str_values(argument)))
@dataclass(frozen=True)
class _SiteSyntax:
    calls_by_line: dict[str, dict[int, tuple[ast.Call, ...]]] = field(default_factory=dict)
    def calls(self, src_path: str, line: int, name: str) -> tuple[ast.Call, ...]:
        if src_path not in self.calls_by_line:
            grouped: dict[int, list[ast.Call]] = defaultdict(list)
            for call in iter_ast_nodes(ast.parse(Path(src_path).read_text(encoding='utf-8', errors='replace')), ast.Call): grouped[call.lineno].append(call)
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
@dataclass(frozen=True)
class _TargetView:
    reacher_leaves: frozenset[str]
    escapes: tuple[str, ...]
class _OpenEdgeKind(ReportedKind, metaclass=AutoRegisterMeta):
    @classmethod
    @abstractmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool: pass
    @classmethod
    def applies(cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe) -> bool: return True
class _GetattrOpen(_OpenEdgeKind):
    label = 'getattr'
    meaning = 'a member fetched by name and called where it is fetched (`getattr(obj, name)(...)`); a literal name counts only when it names a method that reaches the target. A fetched member bound to a name and called later is a callable-value site'
    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool: return site[1] in {'getattr', 'builtins.getattr'} and any((probe.syntax.called_on_the_spot(src_path, call) for call in probe.syntax.calls(src_path, site[2], 'getattr')))
    @classmethod
    def applies(cls, src_path: str, site: CallSiteTuple, view: _TargetView, probe: _OpenProbe) -> bool: return any((_string_argument(call, 1) in {'', *view.reacher_leaves} for call in probe.syntax.calls(src_path, site[2], 'getattr')))
class _ComputedImportOpen(_OpenEdgeKind):
    label = 'computed-import'
    meaning = 'a module named by a value computed at run time (a literal name is a static import)'
    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool: return site[0] in {'import_module', '__import__'} and any((not _string_argument(call, 0) for call in probe.syntax.calls(src_path, site[2], site[0])))
class _SubprocessOpen(_OpenEdgeKind):
    label = 'subprocess'
    meaning = "starts another process; that process's own entry point is reported on its own"
    @classmethod
    def matches(cls, src_path: str, site: CallSiteTuple, probe: _OpenProbe) -> bool: return bool(_ProcSinkCategory.matched_category(site[0], site[1], site[5]))
@dataclass(frozen=True)
class _OpenSite(CallSiteRow):
    kind: str
    via: tuple[str, ...]
class _ReachStatus(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_ReachStatus]]]
    __registry_key__: ClassVar[str] = 'label'
    label: ClassVar[str]
    rank: ClassVar[int]
class _Reaches(_ReachStatus):
    label = 'REACHES'
    rank = 0
class _Open(_ReachStatus):
    label = 'OPEN'
    rank = 1
class _DoesNotReach(_ReachStatus):
    label = 'DOES NOT REACH'
    rank = 2
@dataclass(frozen=True)
class _EntryVerdict:
    entry: _EntryPoint
    status: type[_ReachStatus]
    chain: tuple[CallerEdge, ...]
    open_sites: tuple[_OpenSite, ...]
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
def _value_uses_of(index: RepositoryQueryIndex, callers: StaticCallers) -> Mapping[str, tuple[str, ...]]:
    called = {(src_path, site[2], site[0]) for src_path, sites in index.call_sites_by_path.items() for site in sites}
    modelled = {(edge.src_path, edge.line, edge.callee) for edge in callers.edges_by_kind.get(DefaultFactoryEdge, ())}
    grouped: dict[str, list[str]] = defaultdict(list)
    for src_path, refs in index.references_by_path.items():
        for target_sym, line, _scope, role, _expr in refs:
            if role == 'reference' and (src_path, line, target_sym) not in modelled: grouped[target_sym].append(f'{index.relpath(src_path)}:{line}')
    methods = frozenset((f'{cls_rec.fqn}.{member[0]}' for cls_rec in index.classes_by_fqn.values() for member in cls_rec.members if member[1] in _CALLABLE_MEMBER_KINDS))
    for edge in callers.edges_by_kind.get(TypedReceiverEdge, ()):
        if edge.callee in methods and (edge.src_path, edge.line, edge.callee.rsplit('.', 1)[-1]) not in called: grouped[edge.callee].append(edge.location(index))
    return ({callee: tuple(locs) for callee, locs in grouped.items()})

def _value_uses_of_defs(self: Mapping[str, tuple[str, ...]], scopes: Sequence[str], defs: frozenset[str]) -> tuple[str, ...]:
    return tuple((f'{scope} at {location}' for scope in scopes if scope in defs for location in self.get(scope, ())))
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
            value_uses = _value_uses_of(index, callers)
            lines.append('  open call sites (not followed; an entry point with no static chain but')
            lines.append('  one of these in its static reach is OPEN, not DOES NOT REACH):')
            lines.extend((f'    {_kind.label}: {_kind.meaning}' for _kind in _OpenEdgeKind.members()))
            lines.append("  caveat: a static over-approximation. REACHES names a chain the index sees; DOES NOT REACH means no chain and no open site in the entry point's static reach.")
            target_payloads: list[dict[str, object]] = []
            for _target, _scopes_3 in resolved:
                _reachers = reachers_by_target[_target]
                reaching_defs = (*(_row[0] for _row in _scopes_3), *_reachers)
                view = _TargetView(reacher_leaves=frozenset((_scope.rsplit('.', 1)[-1] for _scope in reaching_defs if _scope in callable_scopes)), escapes=_value_uses_of_defs(value_uses, reaching_defs, defs))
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
_COMMAND_KEY_ATTRS: tuple[str, ...] = ('verb_name', 'command_name', 'command_id', 'subcommand', 'cli_name', 'tool_name', 'action_name')
_ALLOWED_REGISTRY_KEYS: frozenset[str] = frozenset((*_COMMAND_KEY_ATTRS, 'name', 'method_name'))
_COMMAND_HOOK_METHODS: tuple[str, ...] = ('execute', 'execute_one', 'execute_for_siblings', 'execute_on_snapshot', 'build_operation', 'build_operations', 'run', 'handle', 'dispatch', 'invoke', 'apply', 'called', 'posted')
_COMMAND_SURFACE_METHODS: frozenset[str] = frozenset({'add_parser', 'add_arguments', 'from_arguments', 'invocation', 'context_bindings', 'descriptor', 'configure_parser'})
_SETUP_METHOD_NAMES: frozenset[str] = frozenset({'configure_parser', 'configure_example_parser', 'add_arguments', 'add_parser', 'build_mcp_argv', 'descriptor', 'schema'})
_QUOTED_STR_RE = re.compile('[\'"]([^\'"]+)[\'"]')
_ASSIGN_STR_RE = re.compile('=\\s*[\'"]([^\'"]+)[\'"]')
_MECHANICAL_SWEEP_RE = re.compile('\\b(?:codemod|rename|relocate|move|reformat|ruff|lint|mypy|format|hoist|extract|import|cleanup|sweep|chore|sync|pin|auto-?fix)\\b', re.IGNORECASE)
_MECHANICAL_FILE_COUNT_THRESHOLD = 10
_UBIQUITY_RATIO_CAP = 0.25
_DEFAULT_MIN_OVERLAP = 0.5
_DEFAULT_MIN_SHARED = 2
_DEFAULT_MAX_DEPTH = 4
_DEFAULT_GIT_COMMITS = 15
@dataclass(frozen=True, slots=True)
class EntryPointCandidate:
    entry_id: str
    group_id: str
    label: str
    scopes: tuple[str, ...]
    location: str
    rel_path: str
    kind: str
@dataclass(frozen=True, slots=True)
class _FileGitTouchProfile:
    rel_path: str
    total_commits: int
    feature_commits: int
    mechanical_commits: int
    last_feature_ts: int
    last_commit_ts: int
    first_commit_ts: int
    last_feature_subject: str
    @property
    def only_mechanical_recently(self): return self.total_commits > 0 and self.feature_commits == 0
    @property
    def activity_ts(self): return self.last_feature_ts or self.first_commit_ts or self.last_commit_ts
@dataclass(frozen=True, slots=True)
class _SupersededPair:
    group_id: str
    older: EntryPointCandidate
    newer: EntryPointCandidate
    older_git: _FileGitTouchProfile
    newer_git: _FileGitTouchProfile
    overlap_containment: float
    jaccard: float
    shared_callees: tuple[str, ...]
    older_size: int
    newer_size: int
    superseded_signal: bool
    cross_repo: bool = False
def _mro_records(index: RepositoryQueryIndex, class_fqn: str) -> tuple[QueryClassRecord, ...]: return tuple((rec for fqn in index.c3_mro(class_fqn) if (rec := index.classes_by_fqn.get(fqn)) is not None))
def _extract_attr_literal(cls_rec: QueryClassRecord, attr_names: Sequence[str]) -> str:
    for attr in attr_names:
        if (member := cls_rec.member_named(attr)) is not None and (match := _ASSIGN_STR_RE.search(member[3])): return match.group(1)
    return ''
def _extract_mro_attr_literal(mro_recs: Sequence[QueryClassRecord], attr_names: Sequence[str]) -> str:
    for rec in mro_recs:
        if (val := _extract_attr_literal(rec, attr_names)): return val
    return ''
def _extract_mro_command_prefix(mro_recs: Sequence[QueryClassRecord]) -> str:
    for rec in mro_recs:
        if (member := rec.member_named('command_prefix')) is not None and (tokens := _QUOTED_STR_RE.findall(member[3])): return ':'.join(tokens)
    return ''
def _concrete_hook_scopes(cls_rec: QueryClassRecord) -> tuple[str, ...]:
    preferred: list[str] = []
    fallback: list[str] = []
    for member in cls_rec.members:
        name, _kind, _line, _sig, is_abstract, has_body = member[:6]
        if is_abstract or not has_body or (name.startswith('__') and name.endswith('__')) or (name in _SETUP_METHOD_NAMES): continue
        fqn = f'{cls_rec.fqn}.{name}'
        if name in _COMMAND_HOOK_METHODS: preferred.append(fqn)
        else: fallback.append(fqn)
    return tuple(preferred or fallback)
def _concrete_hook_scopes_for_member(index: RepositoryQueryIndex, sub_rec: QueryClassRecord, root_fqn: str) -> tuple[str, ...]:
    if (direct := _concrete_hook_scopes(sub_rec)): return direct
    for ancestor_fqn in index.c3_mro(sub_rec.fqn)[1:]:
        if ancestor_fqn == root_fqn: break
        if (ancestor := index.classes_by_fqn.get(ancestor_fqn)) is None: continue
        if (inherited := _concrete_hook_scopes(ancestor)): return inherited
    return ()
def _is_declared_command_family(index: RepositoryQueryIndex, base_rec: QueryClassRecord, mro_recs: Sequence[QueryClassRecord]) -> bool:
    if not base_rec.is_nominal_family: return False
    member_names = {member[0] for rec in mro_recs for member in rec.members}
    return False if not any((hook in member_names for hook in _COMMAND_HOOK_METHODS)) or not any((surface in member_names for surface in _COMMAND_SURFACE_METHODS)) else bool(index.family_member_names(base_rec))
def _make_candidate(*, entry_id: str, group_id: str, label: str, scopes: tuple[str, ...], location: str, kind: str) -> EntryPointCandidate: return EntryPointCandidate(entry_id=entry_id, group_id=group_id, label=label, scopes=scopes, location=location, rel_path=location.partition(':')[0], kind=kind)
def discover_entrypoint_candidates(index: RepositoryQueryIndex, *, include_telemetry_hooks: bool=False) -> tuple[EntryPointCandidate, ...]:
    candidates: list[EntryPointCandidate] = []
    seen_ids: set[str] = set()
    for kind_cls in _EntryPointKind.__registry__.values():
        for ep in kind_cls.found(index):
            if (entry_id := f'{kind_cls.label}:{ep.scope}') in seen_ids: continue
            seen_ids.add(entry_id)
            candidates.append(_make_candidate(entry_id=entry_id, group_id=f'entrypoint:{kind_cls.label}', label=f'{ep.scope} ({ep.how})', scopes=(ep.scope,), location=ep.location, kind=kind_cls.label))
    accepted_family_roots: set[str] = set()
    for base_fqn, base_rec in sorted(index.classes_by_fqn.items(), key=lambda item: (len(index.c3_mro(item[0])), item[0])):
        if any((ancestor in accepted_family_roots for ancestor in index.c3_mro(base_fqn)[1:])): continue
        mro_recs = _mro_records(index, base_fqn)
        member_names = {member[0] for _rec in mro_recs for member in _rec.members}
        key_attrs = () if not any((hook in member_names for hook in _COMMAND_HOOK_METHODS)) else (reg_key, *_COMMAND_KEY_ATTRS) if (reg_key := _extract_mro_attr_literal(mro_recs, ('__registry_key__',))) in _ALLOWED_REGISTRY_KEYS and reg_key in member_names else tuple((key for key in _COMMAND_KEY_ATTRS if key in member_names))
        is_declared = False if key_attrs else _is_declared_command_family(index, base_rec, mro_recs)
        if not key_attrs and (not is_declared): continue
        prefix = _extract_mro_command_prefix(mro_recs) or base_rec.short_name
        family_members: list[tuple[str, QueryClassRecord]] = []
        if is_declared:
            family_members.extend(((wire_name, sub) for wire_name, member_fqn in sorted(index.family_member_names(base_rec).items()) if not ((sub := index.classes_by_fqn.get(member_fqn)) is None or sub.is_abstract or sub.fqn == base_fqn)))
        else:
            family_members.extend(((key_val, sub) for sub in sorted(index.all_subclasses(base_fqn), key=lambda rec: rec.fqn) if not sub.is_abstract if (key_val := _extract_mro_attr_literal(_mro_records(index, sub.fqn), key_attrs))))
        if not family_members: continue
        accepted_family_roots.add(base_fqn)
        for key_val, sub in family_members:
            if not (scopes := _concrete_hook_scopes_for_member(index, sub, base_fqn)): continue
            src_path = index.module_source_path(sub.owner_module)
            rel_path = index.relpath(src_path) if src_path else sub.owner_module
            if (entry_id := f'{prefix}:{key_val}') in seen_ids: continue
            seen_ids.add(entry_id)
            candidates.append(_make_candidate(entry_id=entry_id, group_id=f'family:{base_rec.short_name}', label=f'{base_rec.short_name}/{key_val} ({sub.short_name})', scopes=scopes, location=f'{rel_path}:{sub.start_line}', kind='command-family'))
    if include_telemetry_hooks:
        for src_path, sites in sorted(index.call_sites_by_path.items()):
            rel_path = index.relpath(src_path)
            for callee_leaf, _dotted, lineno, scope, _depth, expr in sites:
                if callee_leaf != 'record_ghost_hit' or not (match := _QUOTED_STR_RE.search(expr)) or (hook_id := match.group(1)) in seen_ids: continue
                seen_ids.add(hook_id)
                candidates.append(_make_candidate(entry_id=hook_id, group_id='telemetry-hook', label=f'hook:{hook_id} ({scope})', scopes=(scope,), location=f'{rel_path}:{lineno}', kind='telemetry-hook'))
    return tuple(candidates)
def _downstream_callees(resolver: _InterproceduralCallResolver, start_scopes: Sequence[str], *, max_depth: int) -> frozenset[str]:
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque(((scope, 0) for scope in start_scopes))
    seen_starts = set(start_scopes)
    while queue:
        cur_scope, depth = queue.popleft()
        if depth >= max_depth: continue
        for src_path, site in resolver.calls_by_scope.get(cur_scope, ()):
            for target in resolver.resolve_callees(cur_scope, src_path, site):
                if target in seen_starts or target in visited: continue
                visited.add(target)
                queue.append((target, depth + 1))
    return frozenset(visited)
def _git_touch_profile(repo_map: IndexRepoMap, location: str, *, max_commits: int, cache: dict[str, _FileGitTouchProfile]) -> _FileGitTouchProfile:
    if (cached := cache.get((rel_path := location.partition(':')[0]))) is not None: return cached
    empty = _FileGitTouchProfile(rel_path=rel_path, total_commits=0, feature_commits=0, mechanical_commits=0, last_feature_ts=0, last_commit_ts=0, first_commit_ts=0, last_feature_subject='')
    if (resolved_git := (repo_map.git_root_and_relpath(location) if rel_path else None)) is None:
        cache[rel_path] = empty
        return empty
    git_root, git_rel_path = resolved_git
    try:
        proc = subprocess.run(['git', '-C', str(git_root), 'log', '--follow', f'-n{max_commits}', '--format=__COMMIT__%x1f%H%x1f%ct%x1f%s', '--shortstat', '--', git_rel_path], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        cache[rel_path] = empty
        return empty
    if proc.returncode != 0 or not proc.stdout.strip():
        cache[rel_path] = empty
        return empty
    commits: list[tuple[int, str, int]] = []
    cur_ts = 0
    cur_subj = ''
    cur_files = 1
    in_commit = False
    for raw_line in proc.stdout.splitlines():
        if (line := raw_line.strip()).startswith('__COMMIT__\x1f'):
            if in_commit: commits.append((cur_ts, cur_subj, cur_files))
            parts = line.split('\x1f', 3)
            cur_ts = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
            cur_subj = parts[3] if len(parts) > 3 else ''
            cur_files = 1
            in_commit = True
        elif in_commit and 'file' in line and ('changed' in line) and (first_tok := line.split(' ', 1)[0]).isdigit(): cur_files = int(first_tok)
    if in_commit: commits.append((cur_ts, cur_subj, cur_files))
    feature_count = 0
    mech_count = 0
    last_feature_ts = 0
    last_feature_subj = ''
    for ts, subj, files_changed in commits:
        if files_changed >= _MECHANICAL_FILE_COUNT_THRESHOLD or bool(_MECHANICAL_SWEEP_RE.search(subj)): mech_count += 1
        else:
            feature_count += 1
            if ts > last_feature_ts:
                last_feature_ts = ts
                last_feature_subj = subj
    profile = _FileGitTouchProfile(rel_path=rel_path, total_commits=len(commits), feature_commits=feature_count, mechanical_commits=mech_count, last_feature_ts=last_feature_ts, last_commit_ts=commits[0][0] if commits else 0, first_commit_ts=commits[-1][0] if commits else 0, last_feature_subject=last_feature_subj)
    cache[rel_path] = profile
    return profile
def _format_ts(ts: int) -> str: return 'unknown' if ts <= 0 else datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%Y-%m-%d')
class SupersededEntrypointsQueryVerb(MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb):
    verb_name = 'superseded-entrypoints'
    help_text = 'Flag sibling CLI subcommands or entry points (single-repo or --with cross-repo) whose downstream static call subgraphs heavily overlap, ranked by git feature vs mechanical-sweep history'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument('--min-overlap', type=float, default=_DEFAULT_MIN_OVERLAP, help=f'Minimum downstream callee containment/Jaccard overlap (default {_DEFAULT_MIN_OVERLAP})')
        parser.add_argument('--min-shared', type=int, default=_DEFAULT_MIN_SHARED, help=f'Minimum shared non-ubiquitous downstream callees (default {_DEFAULT_MIN_SHARED})')
        parser.add_argument('--max-depth', type=int, default=_DEFAULT_MAX_DEPTH, help=f'Forward call-graph BFS depth (default {_DEFAULT_MAX_DEPTH})')
        parser.add_argument('--git-commits', type=int, default=_DEFAULT_GIT_COMMITS, help=f'Recent git commits inspected per entry-point file (default {_DEFAULT_GIT_COMMITS})')
        parser.add_argument('--cross-repo-only', action='store_true', help='When --with sibling repos are provided, report only entry-point pairs spanning different repos')
        ResultLimit.add_argument(parser, default=40, what='Max superseded entry-point pairs')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        min_overlap = float(args.min_overlap)
        min_shared = int(args.min_shared)
        max_depth = int(args.max_depth)
        git_commits = int(args.git_commits)
        cross_repo_only = bool(args.cross_repo_only)
        repo_map = IndexRepoMap.from_index(index)
        all_candidates = discover_entrypoint_candidates(index)
        by_group: dict[str, list[EntryPointCandidate]] = defaultdict(list)
        for cand in all_candidates: by_group[cand.group_id].append(cand)
        resolver = _InterproceduralCallResolver(index)
        git_cache: dict[str, _FileGitTouchProfile] = {}
        pairs: list[_SupersededPair] = []
        for group_id, group_cands in sorted(by_group.items()):
            if len(group_cands) < 2: continue
            raw_subgraphs: dict[str, frozenset[str]] = {cand.entry_id: _downstream_callees(resolver, cand.scopes, max_depth=max_depth) for cand in group_cands}
            callee_freq: dict[str, int] = defaultdict(int)
            for callees in raw_subgraphs.values():
                for callee in callees: callee_freq[callee] += 1
            max_allowed_freq = max(2, int(len(group_cands) * _UBIQUITY_RATIO_CAP))
            filtered: dict[str, frozenset[str]] = {eid: frozenset((c for c in callees if callee_freq[c] <= max_allowed_freq)) for eid, callees in raw_subgraphs.items()}
            for i, left in enumerate(group_cands):
                if not len((left_set := filtered[left.entry_id])) < min_shared:
                    for right in group_cands[i + 1:]:
                        if subtrees and (not matches_subtrees(left.rel_path, subtrees)) and (not matches_subtrees(right.rel_path, subtrees)): continue
                        if left.scopes == right.scopes: continue
                        is_cross_repo = repo_map.spans_multiple_repos((left.location, right.location))
                        if cross_repo_only and (not is_cross_repo) or len((right_set := filtered[right.entry_id])) < min_shared or len((shared := (left_set & right_set))) < min_shared or (max((containment := (len(shared) / min(len(left_set), len(right_set)))), (jaccard := (len(shared) / len(left_set | right_set)))) < min_overlap):
                            continue
                        if (left_git := _git_touch_profile(repo_map, left.location, max_commits=git_commits, cache=git_cache)).activity_ts <= (right_git := _git_touch_profile(repo_map, right.location, max_commits=git_commits, cache=git_cache)).activity_ts:
                            older, newer = (left, right)
                            older_git, newer_git = (left_git, right_git)
                            older_size, newer_size = (len(left_set), len(right_set))
                        else:
                            older, newer = (right, left)
                            older_git, newer_git = (right_git, left_git)
                            older_size, newer_size = (len(right_set), len(left_set))
                        pairs.append(_SupersededPair(group_id=group_id, older=older, newer=newer, older_git=older_git, newer_git=newer_git, overlap_containment=containment, jaccard=jaccard, shared_callees=tuple(sorted(shared)), older_size=older_size, newer_size=newer_size, superseded_signal=older_git.only_mechanical_recently and newer_git.feature_commits > 0 or (newer_git.feature_commits > 0 and older_git.activity_ts < newer_git.activity_ts), cross_repo=is_cross_repo))
        pairs.sort(key=lambda p: (not p.cross_repo, not p.superseded_signal, not p.older_git.only_mechanical_recently, -p.overlap_containment, -len(p.shared_callees), p.older.entry_id))
        shown = args.limit.take(pairs)
        lines = [cls.heading(index, args), f'  entry points discovered: {len(all_candidates)} across {len(by_group)} group(s) | overlapping pairs: {len(pairs)} (showing {len(shown)}; min_overlap={min_overlap:.2f}, min_shared={min_shared})']
        if not shown: lines.append('  No overlapping sibling entry points found at current thresholds.')
        for pair in shown:
            tag = 'SUPERSEDED (mechanical-only touches)' if pair.older_git.only_mechanical_recently and pair.newer_git.feature_commits > 0 else 'OVERLAP (older feature history)' if pair.superseded_signal else 'OVERLAP'
            shared_preview = ', '.join(('.'.join(c.rsplit('.', 2)[-2:]) for c in pair.shared_callees[:5]))
            lines.append(f"  {('[CROSS-REPO] ' if pair.cross_repo else '')}[{tag}] {pair.older.entry_id} -> {pair.newer.entry_id} (containment={pair.overlap_containment:.0%}, jaccard={pair.jaccard:.0%}, shared={len(pair.shared_callees)}/{pair.older_size}v{pair.newer_size})")
            lines.append(f'    older: {pair.older.location} | git: {pair.older_git.feature_commits} feature / {pair.older_git.mechanical_commits} mechanical (last feature: {_format_ts(pair.older_git.last_feature_ts)})')
            lines.append(f'    newer: {pair.newer.location} | git: {pair.newer_git.feature_commits} feature / {pair.newer_git.mechanical_commits} mechanical (last feature: {_format_ts(pair.newer_git.last_feature_ts)})')
            lines.append(f'    shared core callees: {shared_preview}')
        return QueryResult.from_lines(lines, {'root': str(index.root), 'entrypoints_discovered': len(all_candidates), 'pair_count': len(pairs), 'cross_repo_only': cross_repo_only, 'pairs': [{'group': p.group_id, 'cross_repo': p.cross_repo, 'older_id': p.older.entry_id, 'older_location': p.older.location, 'newer_id': p.newer.entry_id, 'newer_location': p.newer.location, 'containment': round(p.overlap_containment, 4), 'jaccard': round(p.jaccard, 4), 'shared_callee_count': len(p.shared_callees), 'shared_callees': list(p.shared_callees), 'older_mechanical_only': p.older_git.only_mechanical_recently, 'older_feature_commits': p.older_git.feature_commits, 'older_mechanical_commits': p.older_git.mechanical_commits, 'older_last_feature_ts': p.older_git.last_feature_ts, 'newer_feature_commits': p.newer_git.feature_commits, 'newer_mechanical_commits': p.newer_git.mechanical_commits, 'newer_last_feature_ts': p.newer_git.last_feature_ts, 'superseded_signal': p.superseded_signal} for p in shown]})
def _pinned_commit(superproject: Path, ref: str, submodule: Path) -> str: return listed[2] if len((listed := subprocess.run(('git', '-C', str(superproject), 'ls-tree', ref, str(submodule.relative_to(superproject))), capture_output=True, text=True, check=False).stdout.split())) >= 3 and listed[1] == 'commit' else ''
def changed_source_paths(index: RepositoryQueryIndex, ref: str) -> frozenset[str]:
    changed = {str((index.root / path).resolve()) for path in changed_python_paths(index.root, ref)}
    for base in index.vendored_import_bases(index.root):
        if (pinned := _pinned_commit(index.root, ref, (repository := (base.parent if base.name == 'src' else base)))): changed |= {str((repository / path).resolve()) for path in changed_python_paths(repository, pinned)}
    return frozenset(changed)
class AffectedQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'affected'
    help_text = 'Tests and probes (under --in) whose import closure contains a module changed since --diff-base REF, each with its import chain: the proofs a diff can actually reach'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument('--diff-base', required=True, metavar='REF', help='Git ref the change is measured from')
        parser.add_argument('--include-local', action='store_true', help='Also follow imports inside functions (default: module-level imports only)')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        changed_paths = changed_source_paths(index, args.diff_base)
        changed = sorted((module.import_name for module in index.modules if str(Path(module.source_path).resolve()) in changed_paths))
        reached_from: dict[str, str] = {module: '' if parent is None else parent for module, parent in SourceDependencyGraph.from_query_index(index, include_local_imports=bool(args.include_local)).reverse_import_graph.closure_parents_from(changed).items()}
        affected_conftests = [Path(index.modules_by_name[module].source_path).parent for module in reached_from if module.rsplit('.', 1)[-1] == 'conftest']
        for record in index.modules:
            directory = Path(record.source_path).parent
            if (conftest := next((folder for folder in affected_conftests if directory.is_relative_to(folder)), None)) is not None and record.import_name not in reached_from:
                reached_from[record.import_name] = next((module for module in reached_from if Path(index.modules_by_name[module].source_path) == conftest / 'conftest.py'))
        def chain(module: str) -> list[str]:
            path = [module]
            while reached_from.get(path[-1]):
                path.append(reached_from[path[-1]])
            return path
        affected = sorted(((index.relpath(index.modules_by_name[module].source_path), module) for module in reached_from if cls.in_scope(args, index.relpath(index.modules_by_name[module].source_path))))
        return QueryResult.from_lines([cls.heading(index, args) + f' since {args.diff_base}', f"  changed modules ({len(changed)}): {', '.join(changed) or '(none)'}", f'  affected ({len(affected)}):', *(f"    {path}  via {' -> '.join(chain(module))}" for path, module in affected), '  not seen: code reached by subprocess, a computed importlib name or an entry point', *([] if index.include_tests else ['  tests are not indexed: pass --include-tests to select test modules'])], {'root': str(index.root), 'diff_base': args.diff_base, 'changed_modules': changed, 'affected': [{'path': path, 'module': module, 'chain': chain(module)} for path, module in affected]})
_DEFAULT_MIN_METHODS = 4
_DEFAULT_MIN_CALL_SITES = 3
@dataclass(frozen=True)
class DerivedPair:
    answering: str
    answered_from: str
    @property
    def text(self): return f'{self.answering} answers from {self.answered_from}'
@dataclass(frozen=True)
class WrapperPair(DerivedPair):
    fallback: str
    @property
    def text(self) -> str: return f'{super().text}: {self.fallback}'
def _boundargumentfamily_strength(self): return (len(self._state[6]), len(self._state[4]), len(self._state[5]), len(self._state[2]))
def _boundargumentfamily_lines(self): return [f"  {self._state[0].rsplit('.', 1)[-1]} [{self.location}]: {len(self._state[2])} methods take `{self._state[1]}` first; {len(self._state[4])} co-call scope(s), {len(self._state[5])} derived pair(s), {len(self._state[6])} wrapper pair(s)", f"    methods: {', '.join(self._state[2])}", *([f"    introduced across: {', '.join(self._state[3])}"] if len(self._state[3]) > 1 else []), *(f'    co-call  {co_call}' for co_call in self._state[4]), *(f'    wrapper  {pair.text}' for pair in self._state[6]), *(f'    derived  {pair.text}' for pair in self._state[5] if DerivedPair(pair.answering, pair.answered_from) not in {DerivedPair(w.answering, w.answered_from) for w in self._state[6]}), f'    Next: {self._state[7]}']
def BoundArgumentFamily(location, owner: str, parameter: str, methods: tuple[str, ...], introducers: tuple[str, ...], co_calls: tuple[str, ...], derived_pairs: tuple[DerivedPair, ...], wrapper_pairs: tuple[WrapperPair, ...], codemod_hint: str) -> TextReportRow: return TextReportRow(location=location, _state=(owner, parameter, methods, introducers, co_calls, derived_pairs, wrapper_pairs, codemod_hint), _fn_strength=_boundargumentfamily_strength, _fn_lines=_boundargumentfamily_lines)
def _bound_argument_families_introducer(index: RepositoryQueryIndex, method_fqn: str) -> str:
    cls, _, name = method_fqn.rpartition('.')
    return next((f'{ancestor}.{name}' for ancestor in reversed(index.c3_mro(cls)) if (record := index.classes_by_fqn.get(ancestor)) is not None and any((member[0] == name for member in record.members))), method_fqn)
def bound_argument_families_families(_wrapper_index: RepositoryQueryIndex, min_methods: int) -> list[TextReportRow]:
    index = _wrapper_index
    introduced: dict[tuple[str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    for _func_fqn, (_leading, _annotation_2) in _wrapper_index.leading_params.items():
        if (_cls_2 := _func_fqn.rpartition('.')[0]) in _wrapper_index.classes_by_fqn and _bound_argument_families_introducer(_wrapper_index, _func_fqn) == _func_fqn:
            introduced[_cls_2, _leading][_func_fqn.rpartition('.')[2]] = (_cls_2, _annotation_2)
    _groups: dict[tuple[str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    for (_cls_2, _leading), _methods in introduced.items(): _groups[next((ancestor for ancestor in reversed(_wrapper_index.c3_mro(_cls_2)) if (ancestor, _leading) in introduced)), _leading].update(_methods)
    groups = {_key: _methods for _key, _methods in _groups.items() if len(_methods) >= min_methods}
    member_of = {f'{introducer}.{name}': (cls, leading) for (cls, leading), methods in groups.items() for name, (introducer, _annotation) in methods.items()}
    co_called: dict[tuple[str, str], dict[tuple[str, str, str], set[str]]] = defaultdict(lambda: defaultdict(set))
    derived: dict[tuple[str, str], set[DerivedPair]] = defaultdict(set)
    for module in index.modules:
        for owner_key, member, _keywords, line, scope, leading_arg in module.call_shapes:
            if not leading_arg: continue
            func_fqn, _receiver, _bound = index.callee(owner_key, member)
            if (key := (member_of.get(_bound_argument_families_introducer(_wrapper_index, func_fqn)) if func_fqn else None)) is None: continue
            caller_key = member_of.get(_bound_argument_families_introducer(_wrapper_index, scope))
            caller_name = scope.rpartition('.')[2]
            if caller_key == key and leading_arg == key[1]:
                if not caller_name.startswith('_') and (not member.startswith('_')) and (caller_name != member): derived[key].add(DerivedPair(caller_name, member))
                continue
            co_called[key][index.relpath(module.source_path), scope, leading_arg].add(f'{member}@{line}')
    rows = []
    for (cls, leading), methods in groups.items():
        record = index.classes_by_fqn[cls]
        sites = [f"{path} {scope.rpartition('.')[2]}: `{arg}` -> {', '.join(sorted(calls))}" for (path, scope, arg), calls in sorted(co_called[cls, leading].items()) if len({call.partition('@')[0] for call in calls}) >= 2]
        annotation = next((text for _cls, text in methods.values() if text), '')
        rows.append(BoundArgumentFamily(location=f'{index.relpath(index.module_source_path(record.owner_module))}:{record.start_line}', owner=cls, parameter=f'{leading}: {annotation}' if annotation else leading, methods=tuple(sorted(methods)), introducers=tuple(sorted({introducer.rsplit('.', 1)[-1] for introducer, _ in methods.values()})), co_calls=tuple(sites), derived_pairs=tuple(sorted(derived[cls, leading], key=str)), wrapper_pairs=tuple(sorted((WrapperPair(name, sibling, fallback) for name, (introducer, _annotation) in methods.items() for sibling, fallback in [_wrapper_index.answered_from.get(f'{introducer}.{name}', ('', ''))] if sibling in methods and sibling != name), key=str)), codemod_hint=BindLeadingArgArguments.example_command(target_file=str(index.module_source_path(record.owner_module)), target_class=record.local_qualname, parameter=leading, root=str(index.root))))
    return sorted(rows, key=lambda row: row.strength, reverse=True)
class BoundArgumentsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'bound-arguments'
    help_text = 'Families whose methods share a leading argument callers thread through several of them: a missing owner bound to that argument (getter bags)'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument('--min-methods', type=int, default=_DEFAULT_MIN_METHODS, help=f'Methods sharing the leading parameter (default: {_DEFAULT_MIN_METHODS})')
        parser.add_argument('--min-call-sites', type=int, default=_DEFAULT_MIN_CALL_SITES, help=f'Distinct call sites threading the leading parameter (default: {_DEFAULT_MIN_CALL_SITES})')
        ResultLimit.add_argument(parser, default=20, what='Families')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        min_call_sites = int(args.min_call_sites)
        families = [family for family in bound_argument_families_families(index, int(args.min_methods)) if len(family.co_calls) >= min_call_sites if cls.in_scope(args, family.location)]
        shown = args.limit.take(families)
        return QueryResult.from_lines([cls.heading(index, args), f'  summary: families={len(families)} (with co-calls or derived pairs)', *(line for family in shown for line in family.lines())], {'root': str(index.root), 'in_subtrees': list(args.in_subtrees), 'families': [family.to_payload() for family in families]})
@dataclass(frozen=True)
class ImportClosure:
    starts: tuple[str, ...]
    importer: dict[str, str]
    boundary: dict[str, frozenset[str]]
    lines: dict[str, int]
    @classmethod
    def of(cls, index: RepositoryQueryIndex, starts: Sequence[str], stop_at: Sequence[str], *, include_local: bool) -> ImportClosure:
        upstream, _downstream = index.internal_graph(include_local=include_local)
        known = index.modules_by_name
        def stops(module: str) -> bool: return any((module == stop or module.startswith(f'{stop}.') for stop in stop_at))
        def dependencies(module: str) -> list[str]:
            parents = [module.rsplit('.', depth)[0] for depth in range(1, module.count('.') + 1)]
            return [*sorted(upstream.get(module, ())), *(p for p in parents if p in known)]
        importer: dict[str, str] = dict.fromkeys(starts, '')
        boundary: dict[str, set[str]] = defaultdict(set)
        queue = deque(starts)
        while queue:
            module = queue.popleft()
            for dependency in dependencies(module):
                if stops(dependency): boundary[dependency].add(module)
                elif dependency not in importer:
                    importer[dependency] = module
                    queue.append(dependency)
        return cls(starts=tuple(starts), importer=importer, boundary={module: frozenset(by) for module, by in boundary.items()}, lines={module: Path(known[module].source_path).read_text().count('\n') for module in importer})
    def chain(self, module: str) -> list[str]:
        path = [module]
        while self.importer.get(path[-1]):
            path.append(self.importer[path[-1]])
        return path[::-1]
    def pulled_by(self) -> dict[str, set[str]]:
        pulled: dict[str, set[str]] = defaultdict(set)
        for module in self.importer:
            for ancestor in self.chain(module)[1:-1]: pulled[ancestor].add(module)
        return pulled
class ClosureQueryVerb(_FileTargetQueryVerb):
    verb_name = 'closure'
    help_text = 'In-repo transitive import closure of modules, with line counts, package `__init__` modules and the hub modules that pull each extra module in'
    target_help = 'Module(s) whose closure to compute (dotted or path)'
    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--stop-at', action='append', default=[], metavar='PKG', help='Package treated as a boundary: listed as a dependency, not walked (repeatable)')
        parser.add_argument('--include-local', action='store_true', help='Also follow imports inside functions (default: module-level imports only)')
        parser.add_argument('--hubs', type=int, default=10, help='Hub modules to print (default: 10)')
    @classmethod
    def execute_one(cls, index: RepositoryQueryIndex, target: str, args: argparse.Namespace) -> QueryResult: return cls.closure_result(index, (target,), args)
    @classmethod
    def execute_targets(cls, index: RepositoryQueryIndex, targets: Sequence[str], args: argparse.Namespace) -> QueryResult: return cls.closure_result(index, targets, args)
    @classmethod
    def closure_result(cls, index: RepositoryQueryIndex, targets: Sequence[str], args: argparse.Namespace) -> QueryResult:
        starts = []
        for target in targets:
            if (record := index.find_module(target)) is None: return QueryResult.not_found('module', target, index.root, suggestions=index.suggest_modules(target))
            starts.append(record.import_name)
        closure = ImportClosure.of(index, starts, tuple(args.stop_at), include_local=bool(args.include_local))
        extra = [module for module in closure.importer if module not in closure.starts]
        by_package: dict[str, list[str]] = defaultdict(list)
        own = {start.split('.')[0] for start in closure.starts}
        for module in closure.importer:
            top = module.split('.')[0]
            by_package['.'.join(module.split('.')[:2 if top in own else 1])].append(module)
        pulled = closure.pulled_by()
        hubs = sorted((hub for hub in pulled if hub not in closure.starts), key=lambda hub: sum((closure.lines[m] for m in pulled[hub])), reverse=True)[:args.hubs]
        total = sum(closure.lines.values())
        lines = [f"CLOSURE of {', '.join(closure.starts)}: {len(closure.importer)} modules, {total} lines ({len(extra)} modules beyond the start)", '  by package:', *(f'    {package}: {len(modules)} modules, {sum((closure.lines[m] for m in modules))} lines' for package, modules in sorted(by_package.items(), key=lambda item: -sum((closure.lines[m] for m in item[1])))), '  hubs (modules pulling the most code in through themselves):', *(f"    {hub}: pulls {len(pulled[hub])} modules, {sum((closure.lines[m] for m in pulled[hub]))} lines; via {' -> '.join(closure.chain(hub))}" for hub in hubs)]
        if closure.boundary:
            crossing: dict[str, set[str]] = defaultdict(set)
            for module, by in closure.boundary.items(): crossing[module.split('.')[0]] |= by
            lines.append(f"  boundary ({', '.join(args.stop_at)}): {len(closure.boundary)} modules used (full list in --json)")
            lines.extend((f'    {package}: imported by {len(by)} closure module(s)' for package, by in sorted(crossing.items())))
        lines.append('  modules:')
        lines.extend((f'    {module} ({closure.lines[module]} lines)' + (f' <- {closure.importer[module]}' if closure.importer[module] else ' [start]') for module in closure.importer))
        return QueryResult.from_lines(lines, {'root': str(index.root), 'starts': list(closure.starts), 'modules': {module: {'lines': closure.lines[module], 'imported_by': closure.importer[module]} for module in closure.importer}, 'boundary': {module: sorted(by) for module, by in closure.boundary.items()}, 'hubs': [{'module': hub, 'pulls': sorted(pulled[hub]), 'chain': closure.chain(hub)} for hub in hubs]})
class FieldQueryVerb(_BatchTargetQueryVerb):
    verb_name = 'field'
    help_text = 'Every indexed declaration, write, and read of an attribute or field across the repo'
    target_help = 'Attribute or field name'
    constructor_keyword_coverage = 'unproved'
    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--receiver', default='', help='Filter accesses to receivers matching this class or family')
        parser.add_argument('--typed-only', action='store_true', help='Exclude untyped/name-only accesses (show statically typed receivers only)')
        parser.add_argument('--in-loop', action='store_true', help='Only show accesses inside for/async for/while/comprehension loops')
        ResultLimit.add_argument(parser, default=30, what='Max sites per category (declare/write/read)')
    @classmethod
    def execute_for_siblings(cls, index: RepositoryQueryIndex, args: argparse.Namespace, siblings: Sequence[RepositoryQueryIndex]) -> QueryResult: return with_sibling_field_uses(cls.execute(index, args), index, siblings, cls.target_tokens(args), receiver=str(args.receiver or ''))
    @classmethod
    def execute_one(cls, index: RepositoryQueryIndex, field_name: str, args: argparse.Namespace) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)
        typed_only = bool(args.typed_only)
        receiver_query = str(args.receiver or '')
        receiver_filter = index.receiver_family_set(receiver_query) if receiver_query else None
        by_mode: dict[str, list[tuple[str, int, str, str, int, str]]] = defaultdict(list)
        untyped_sites: list[tuple[str, int, str, str, str, int]] = []
        other_receiver_counts: Counter[str] = Counter()
        all_receiver_counts: Counter[str] = Counter()
        for src_path, lineno, scope, mode, owner_hint, loop_depth, receiver_type in index.field_accesses_by_name.get(field_name, ()):
            if subtrees and (not matches_subtrees(index.relpath(src_path), subtrees)) or (in_loop_only and loop_depth <= 0) or (typed_only and (not receiver_type)): continue
            recv_short = receiver_type.rsplit('.', 1)[-1] if receiver_type else '<untyped>'
            all_receiver_counts[recv_short] += 1
            if receiver_filter is not None:
                _label, target_fqns, target_shorts = receiver_filter
                index.classify_receiver(receiver_type, target_fqns, target_shorts).record_field_site(src_path=src_path, lineno=lineno, scope=scope, mode=mode, owner_hint=owner_hint, loop_depth=loop_depth, receiver_type=receiver_type, recv_short=recv_short, by_mode=by_mode, untyped_sites=untyped_sites, other_receiver_counts=other_receiver_counts)
                continue
            by_mode[mode].append((src_path, lineno, scope, owner_hint, loop_depth, receiver_type))
        categories = tuple(((label, sorted(by_mode.get(label, ()), key=lambda s: (s[0], s[1]))) for label in AccessMode.__registry__))
        untyped_sites.sort(key=lambda s: (s[0], s[1]))
        summary_counts = ', '.join((f'{len(sites)} {label}' for label, sites in categories))
        total = sum((len(sites) for _label, sites in categories))
        other_total = sum(other_receiver_counts.values())
        if receiver_filter is not None:
            lines = [f'FIELD {field_name!r} receiver={receiver_filter[0]} in {index.root} ({total} typed match [{summary_counts}], {len(untyped_sites)} untyped / name-only, {other_total} other typed excluded)']
        else:
            lines = [f'FIELD {field_name!r} in {index.root} ({total} indexed attribute sites: {summary_counts})']
            if (typed_breakdown := [f'{name} ({cnt})' for name, cnt in sorted(all_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]):
                lines.append(f"  receivers: {', '.join(typed_breakdown)}{(f' (+{len(all_receiver_counts) - 10} more)' if len(all_receiver_counts) > 10 else '')}")
        lines.append(f'  constructor-keyword caller coverage: {cls.constructor_keyword_coverage} (attribute sites are not a complete constructor-call search)')
        counts_json: dict[str, int] = {}
        sites_json: dict[str, list[dict[str, object]]] = {}
        limit = args.limit
        for label, sites in categories:
            counts_json[label] = len(sites)
            sites_json[label] = [{'file': index.relpath(s[0]), 'line': s[1], 'scope': s[2], 'owner_hint': s[3], 'loop_depth': s[4], 'receiver_type': s[5]} for s in sites]
            if not sites: continue
            lines.append(f'  [{label}] ({len(sites)}):')
            for s_path, s_line, s_scope, s_owner, s_loop, s_recv in limit.take(sites):
                loop_tag = f' [loop={s_loop}]' if s_loop > 0 else ''
                recv_tag = f" : {s_recv.rsplit('.', 1)[-1]}" if s_recv else ''
                lines.append(f'    {index.relpath(s_path)}:{s_line}  in {s_scope}  ({s_owner}.{field_name}{recv_tag}){loop_tag}')
            lines.extend(limit.more(len(sites), '    '))
        if receiver_filter is not None and untyped_sites:
            lines.append(f'  [untyped / name-only] ({len(untyped_sites)}):')
            for u_path, u_line, u_scope, u_mode, u_owner, u_loop in limit.take(untyped_sites):
                loop_tag = f' [loop={u_loop}]' if u_loop > 0 else ''
                lines.append(f'    {index.relpath(u_path)}:{u_line}  in {u_scope}  ({u_owner}.{field_name}) [{u_mode}]{loop_tag}')
            lines.extend(limit.more(len(untyped_sites), '    '))
        if receiver_filter is not None and other_receiver_counts:
            lines.append(f"  [excluded other typed receivers] ({other_total}): {', '.join((f'{name} ({cnt})' for name, cnt in sorted(other_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]))}{(f' (+{len(other_receiver_counts) - 10} types)' if len(other_receiver_counts) > 10 else '')}")
        inspector = StaleReferences(index)
        coverage_reads = [inspector.read_coverage(field_name, (path, line, scope, ReadAccess.label, owner, loop, receiver)) for path, line, scope, owner, loop, receiver in by_mode.get(ReadAccess.label, ())]
        coverage_reads.extend((inspector.read_coverage(field_name, (path, line, scope, mode, owner, loop, '')) for path, line, scope, mode, owner, loop in untyped_sites if mode == ReadAccess.label))
        coverage = SourceMemberReadCoverage(location=f'{index.root} field {field_name}', indexed=True, reads=tuple(coverage_reads))
        lines.extend(coverage.lines(limit))
        payload: dict[str, object] = {'field': field_name, 'member_read_coverage': coverage.to_payload(), 'constructor_keyword_coverage': cls.constructor_keyword_coverage, 'receiver': receiver_filter[0] if receiver_filter is not None else '', 'in_subtrees': list(subtrees), 'in_loop_only': in_loop_only, 'counts': counts_json, 'sites': sites_json, 'receiver_counts': dict(sorted(all_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0])))}
        if receiver_filter is not None:
            payload['untyped_sites'] = [{'file': index.relpath(u[0]), 'line': u[1], 'scope': u[2], 'mode': u[3], 'owner_hint': u[4], 'loop_depth': u[5]} for u in untyped_sites]
            payload['excluded_other_receiver_counts'] = dict(sorted(other_receiver_counts.items(), key=lambda kv: (-kv[1], kv[0])))
        return QueryResult.from_lines(lines, payload)
_SECONDS_PER_DAY = 86400.0
_DEFAULT_UNUSED_DAYS = 14.0
def _default_repo_name(root: Path) -> str:
    resolved = root.resolve()
    for candidate in (resolved, *resolved.parents):
        if (git_entry := (candidate / '.git')).is_dir(): return candidate.name
        if git_entry.is_file():
            if (line := git_entry.read_text(encoding='utf-8', errors='ignore').strip()).startswith('gitdir:'):
                if not (gitdir := Path(line[len('gitdir:'):].strip())).is_absolute(): gitdir = (candidate / gitdir).resolve()
                if gitdir.parent.name == 'worktrees' and gitdir.parent.parent.name == '.git': return gitdir.parent.parent.parent.name
                if gitdir.name == '.git': return gitdir.parent.name
            return candidate.name
    return resolved.name
@dataclass(frozen=True, slots=True)
class _GhostPathRow(ABC):
    path_id: str
    kind: str
    location: str
    status_label: ClassVar[str]
    sort_rank: ClassVar[int]
    def included(self, *, include_hit: bool) -> bool: return True
    def sort_key(self) -> tuple[int, float, str]: return (self.sort_rank, 0.0, self.path_id)
    def render_line(self) -> str: return f'  [{self.status_label}] {self.path_id} ({self.kind}) @ {self.location} — {self.age_text()}'
    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {fld.name: getattr(self, fld.name) for fld in fields(_GhostPathRow)}
        payload['status'] = self.status_label
        payload.update(self._telemetry_json())
        return payload
    @abstractmethod
    def age_text(self) -> str: ...
    @abstractmethod
    def _telemetry_json(self) -> dict[str, object]: ...
@dataclass(frozen=True, slots=True)
class _NeverHitGhostRow(_GhostPathRow):
    status_label: ClassVar[str] = 'NEVER_HIT'
    sort_rank: ClassVar[int] = 1
    def age_text(self): return '0 hits'
    def _telemetry_json(self): return {'hit_count': 0, 'last_hit_ts': 0.0, 'days_since_hit': None}
@dataclass(frozen=True, slots=True)
class _StaleGhostRow(_GhostPathRow):
    hit: GhostHitRecord
    days_since_hit: float
    status_label: ClassVar[str] = 'STALE'
    sort_rank: ClassVar[int] = 0

    def sort_key(self): return (self.sort_rank, -self.days_since_hit, self.path_id)

    def age_text(self): return f"{self.days_since_hit:.1f}d ago ({('never' if self.hit.last_hit_ts <= 0.0 else datetime.fromtimestamp(
        self.hit.last_hit_ts,
        tz=timezone.utc,
    ).strftime('%Y-%m-%d %H:%M UTC'))}, hits={self.hit.hit_count})"

    def _telemetry_json(self): return {'hit_count': self.hit.hit_count, 'last_hit_ts': self.hit.last_hit_ts, 'days_since_hit': round(self.days_since_hit, 3)}
@dataclass(frozen=True, slots=True)
class _ActiveGhostRow(_GhostPathRow):
    hit: GhostHitRecord
    days_since_hit: float
    status_label: ClassVar[str] = 'ACTIVE'
    sort_rank: ClassVar[int] = 2
    def included(self, *, include_hit): return include_hit

    def sort_key(self): return (self.sort_rank, -self.days_since_hit, self.path_id)

    def age_text(self): return f"{self.days_since_hit:.1f}d ago ({('never' if self.hit.last_hit_ts <= 0.0 else datetime.fromtimestamp(
        self.hit.last_hit_ts,
        tz=timezone.utc,
    ).strftime('%Y-%m-%d %H:%M UTC'))}, hits={self.hit.hit_count})"

    def _telemetry_json(self): return {'hit_count': self.hit.hit_count, 'last_hit_ts': self.hit.last_hit_ts, 'days_since_hit': round(self.days_since_hit, 3)}
def _observed_row(*, path_id: str, kind: str, location: str, hit: GhostHitRecord, now: float, unused_days: float) -> _StaleGhostRow | _ActiveGhostRow: return (_StaleGhostRow if (days := max(0.0, (now - hit.last_hit_ts) / _SECONDS_PER_DAY)) >= unused_days else _ActiveGhostRow)(path_id=path_id, kind=kind, location=location, hit=hit, days_since_hit=days)
class GhostPathsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'ghost-paths'
    help_text = 'List entry points, CLI subcommands, and instrumented fallback branches unused for >= --unused-days N days (or never hit) from local ghost-path telemetry'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument('--unused-days', type=float, default=_DEFAULT_UNUSED_DAYS, help=f'Flag paths not hit in at least this many days (default {_DEFAULT_UNUSED_DAYS:g})')
        parser.add_argument('--repo', default='', help='Filter telemetry rows to one repo name (default: inferred from audited root)')
        parser.add_argument('--all-repos', action='store_true', help='Include telemetry rows from all repositories in the local telemetry DB')
        parser.add_argument('--db', default='', help='Override telemetry SQLite database path')
        parser.add_argument('--include-hit', action='store_true', help='Also display recently active paths alongside ghost/stale paths')
        ResultLimit.add_argument(parser, default=80, what='Max ghost-path rows')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        unused_days = max(0.0, float(args.unused_days))
        explicit_repo = str(args.repo or '').strip()
        repo_filter = '' if bool(args.all_repos) else explicit_repo or _default_repo_name(index.root)
        repo_label = repo_filter or 'all'
        db_override = str(args.db or '').strip()
        include_hit = bool(args.include_hit)
        now = time.time()
        store = GhostTelemetryStore(Path(db_override)) if db_override else GhostTelemetryStore.default()
        db_records = store.records(repo=repo_filter)
        hits_by_id: dict[str, GhostHitRecord] = {}
        for rec in db_records:
            if (prev := hits_by_id.get(rec.path_id)) is None or rec.last_hit_ts >= prev.last_hit_ts: hits_by_id[rec.path_id] = rec
        oldest_ts = min((rec.first_hit_ts for rec in db_records), default=0.0)
        window_days = max(0.0, (now - oldest_ts) / _SECONDS_PER_DAY) if oldest_ts > 0.0 else 0.0
        static_candidates: tuple[EntryPointCandidate, ...] = discover_entrypoint_candidates(index, include_telemetry_hooks=True)
        rows: list[_GhostPathRow] = []
        seen_ids: set[str] = set()
        for cand in static_candidates:
            if subtrees and (not matches_subtrees(cand.rel_path, subtrees)): continue
            seen_ids.add(cand.entry_id)
            if (hit := hits_by_id.get(cand.entry_id)) is not None and hit.hit_count > 0:
                rows.append(_observed_row(path_id=cand.entry_id, kind=cand.kind, location=cand.location, hit=hit, now=now, unused_days=unused_days))
            else: rows.append(_NeverHitGhostRow(path_id=cand.entry_id, kind=cand.kind, location=cand.location))
        if not subtrees:
            rows.extend((_observed_row(path_id=path_id, kind='telemetry-only', location=rec.repo or '<telemetry>', hit=rec, now=now, unused_days=unused_days) for path_id, rec in sorted(hits_by_id.items()) if not (path_id in seen_ids or rec.hit_count <= 0)))
        counts = Counter((type(row) for row in rows))
        stale_count = counts[_StaleGhostRow]
        never_count = counts[_NeverHitGhostRow]
        active_count = counts[_ActiveGhostRow]
        visible = [row for row in rows if row.included(include_hit=include_hit)]
        visible.sort(key=lambda row: row.sort_key())
        shown = args.limit.take(visible)
        lines = [cls.heading(index, args), f'  telemetry db: {store.db_path} | repo: {repo_label} | recorded ids: {len(hits_by_id)} | observation window: {window_days:.1f}d | threshold: >= {unused_days:g}d', f'  summary: stale={stale_count}, never_hit={never_count}, active={active_count} (showing {len(shown)}/{len(visible)})']
        if window_days < unused_days and never_count > 0:
            lines.append(f'  note: telemetry window ({window_days:.1f}d) is shorter than --unused-days ({unused_days:g}d); NEVER_HIT rows need {unused_days - window_days:.1f}d more observation.')
        lines.extend((row.render_line() for row in shown))
        return QueryResult.from_lines(lines, {'root': str(index.root), 'repo': repo_label, 'db_path': str(store.db_path), 'unused_days': unused_days, 'observation_window_days': round(window_days, 3), 'recorded_id_count': len(hits_by_id), 'stale_count': stale_count, 'never_hit_count': never_count, 'active_count': active_count, 'rows': [row.to_json() for row in shown]})
@dataclass(frozen=True)
class _ImpactMethodRow:
    role: str
    class_fqn: str
    class_short: str
    file: str
    line: int
    signature: str
    is_abstract: bool
    def format_lines(self): return (f"  [{self.role:<8s}] {self.class_short}  ({self.file}:{self.line}){(' [abstract]' if self.is_abstract else '')}", f'             {self.signature}')
@dataclass(frozen=True)
class _ImpactCallerRow:
    file: str
    line: int
    scope: str
    receiver_type: str
    receiver_short: str
    expr: str
    def format_line(self): return f'  {self.file}:{self.line}  in {self.scope}  [{self.receiver_short}]  :: {self.expr}'
def _find_declared_member(cls_rec: QueryClassRecord, member_name: str) -> ClassMemberTuple | None: return next((member for member in cls_rec.members if member[0] == member_name), None)
def _member_row(index: RepositoryQueryIndex, cls_rec: QueryClassRecord, member: ClassMemberTuple, role: str) -> _ImpactMethodRow:
    return _ImpactMethodRow(role=role, class_fqn=cls_rec.fqn, class_short=cls_rec.short_name, file=index.relpath(index.module_source_path(cls_rec.owner_module)), line=member[2], signature=member[3], is_abstract=bool(member[4]))
class ImpactQueryVerb(SubtreeScoped):
    verb_name = 'impact'
    help_text = 'Pre-flight signature matrix: base + every subclass override and typed caller for Class.method'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('target', help='Dotted Class.method (or pkg.Class.method) to inspect')
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, 'Only report callers under this repository-relative path (repeatable)')
        ResultLimit.add_argument(parser, default=80, what='Max caller rows shown')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        raw_target: str = args.target
        head, sep, member_name = raw_target.rpartition('.')
        if not all((sep, head, member_name)): return QueryResult.not_found('impact target (expected Class.method)', raw_target, index.root)
        if not (matches := index.find_classes(head)): return QueryResult.not_found('class', head, index.root)
        if len(matches) > 1: return QueryResult.ambiguous_classes(index, head, matches)
        target_cls = matches[0]
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        ancestor_rows: list[_ImpactMethodRow] = [_member_row(index, anc, anc_member, 'ancestor') for anc_fqn in index.c3_mro(target_cls.fqn)[1:] if (anc := index.classes_by_fqn.get(anc_fqn)) is not None if (anc_member := _find_declared_member(anc, member_name)) is not None]
        base_rows: list[_ImpactMethodRow] = []
        if (base_member := _find_declared_member(target_cls, member_name)) is not None: base_rows.append(_member_row(index, target_cls, base_member, 'base'))
        override_rows: list[_ImpactMethodRow] = []
        inheriting_subclasses = 0
        for sub in index.all_subclasses(target_cls.fqn):
            if (sub_member := _find_declared_member(sub, member_name)) is None:
                inheriting_subclasses += 1
                continue
            override_rows.append(_member_row(index, sub, sub_member, 'override'))
        override_rows.sort(key=lambda row: (row.file, row.line, row.class_fqn))
        method_rows = [*ancestor_rows, *base_rows, *override_rows]
        exprs: dict[tuple[str, int], str] = {}
        for _src_path, sites in index.call_sites_by_path.items():
            for callee_leaf, _callee_dotted, _lineno, _scope, __loop_depth, _expr in sites:
                if callee_leaf == member_name: exprs.setdefault((_src_path, _lineno), _expr)
        call_exprs = exprs
        _callers: list[_ImpactCallerRow] = []
        seen: set[tuple[str, int, str]] = set()
        _unresolved = 0
        for src_path, lineno, scope, _mode, owner_hint, _loop_depth, receiver_fqn in index.accesses_by_name(ReadAccess).get(member_name, ()):
            if not matches_subtrees((rel_path := index.relpath(src_path)), subtrees): continue
            if not receiver_fqn:
                _unresolved += 1
                continue
            if target_cls.fqn not in index.c3_mro(receiver_fqn) or (key := (rel_path, lineno, scope)) in seen: continue
            seen.add(key)
            expr = call_exprs.get((src_path, lineno), f'{owner_hint}.{member_name}')
            _callers.append(_ImpactCallerRow(file=rel_path, line=lineno, scope=scope, receiver_type=receiver_fqn, receiver_short=receiver_fqn.rsplit('.', 1)[-1], expr=expr))
        _callers.sort(key=lambda row: (row.file, row.line, row.scope))
        callers, unresolved = (_callers, _unresolved)
        affected_files = sorted({row.file for row in method_rows} | {row.file for row in callers})
        override_files = sorted({row.file for row in override_rows})
        lines: list[str] = [f"""IMPACT {target_cls.fqn}.{member_name}{(f" in {','.join(subtrees)}" if subtrees else '')} ({len(ancestor_rows)} ancestor, {len(base_rows)} base, {len(override_rows)} overrides across {len(override_files)} file(s), {len(callers)} typed callers, {inheriting_subclasses} inheriting subclasses)"""]
        lines.append(f'DECLARATIONS & OVERRIDES ({len(method_rows)}):')
        if method_rows:
            for row in method_rows: lines.extend(row.format_lines())
        else: lines.append(f'  <no declaration of {member_name!r} found on {target_cls.short_name} or its subclasses>')
        limit: ResultLimit = args.limit
        shown_callers = limit.take(callers)
        lines.append(f'TYPED CALLERS ({len(callers)}):')
        lines.extend((caller.format_line() for caller in shown_callers))
        lines.extend(limit.more(len(callers), '  '))
        if unresolved: lines.append(f'  unresolved untyped receivers: {unresolved} `x.{member_name}` reads not attributed to any class')
        files_preview = ', '.join(affected_files) if affected_files else '(none)'
        lines.append(f'EDIT SET ({len(affected_files)} file(s)): {files_preview}')
        return QueryResult.from_lines(lines, {'target': f'{target_cls.fqn}.{member_name}', 'class_fqn': target_cls.fqn, 'method': member_name, 'in_subtrees': list(subtrees), 'ancestors': [asdict(row) for row in ancestor_rows], 'base': [asdict(row) for row in base_rows], 'overrides': [asdict(row) for row in override_rows], 'inheriting_subclass_count': inheriting_subclasses, 'callers': [asdict(row) for row in callers], 'unresolved_receivers': unresolved, 'affected_files': affected_files})
_STOP_WORDS = frozenset({'the', 'and', 'for', 'with', 'from', 'into', 'that', 'this', 'its', 'per', 'each', 'any'})
_IDENTIFIER_PARTS = re.compile('[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\\d+')
def terms(text: str) -> frozenset[str]: return frozenset((_trimmed(part.lower()) for part in _IDENTIFIER_PARTS.findall(text) if len(part) >= 3 and part.lower() not in _STOP_WORDS))
def _trimmed(word: str) -> str: return word[:-1] if len(word) > 3 and word.endswith('s') else word
@dataclass(frozen=True)
class _Evidence:
    weight: int
    where: str
@dataclass
class OwnerCandidate:
    fqn: str
    location: str
    owner_class: str
    name_terms: frozenset[str]
    doc: str
    calls: frozenset[str]
    evidence: dict[str, _Evidence] = field(default_factory=dict)
    def score(self, words: Iterable[str]) -> None:
        doc_terms = terms(self.doc)
        call_terms = frozenset((term for call in self.calls for term in terms(call)))
        for word in words:
            for weight, label, vocabulary in ((3, 'name', self.name_terms), (2, 'docstring', doc_terms), (1, 'calls', call_terms)):
                if (hit := next((term for term in vocabulary if word in term or term in word), '')):
                    self.evidence[word] = _Evidence(weight, f'{label} ({hit})')
                    break
    @property
    def rank(self) -> tuple[int, int]: return (len(self.evidence), sum((evidence.weight for evidence in self.evidence.values())))
    def explanation(self) -> str: return '; '.join((f'{word}: {e.where}' for word, e in sorted(self.evidence.items())))
def owner_candidates(index: RepositoryQueryIndex) -> list[OwnerCandidate]:
    calls_by_scope: dict[str, set[str]] = defaultdict(set)
    for sites in index.call_sites_by_path.values():
        for leaf, dotted, _line, scope, _depth, _expr in sites: calls_by_scope[scope].add(dotted or leaf)
    candidates: list[OwnerCandidate] = []
    for module in index.modules:
        docs: Mapping[str, str] = dict(module.docstrings)
        location = index.relpath(module.source_path)
        candidates.extend((OwnerCandidate(symbol.fqn, f'{location}:{symbol.start_line}', '', terms(symbol.local_qualname), symbol.doc_summary, frozenset(calls_by_scope.get(symbol.fqn, ()))) for symbol in module.symbols if symbol.declares(CallableDecl)))
        for cls in module.classes:
            for name, kind, line, _signature, _abstract, is_function in cls.members:
                if not is_function: continue
                fqn = f'{cls.fqn}.{name}'
                candidates.append(OwnerCandidate(fqn, f'{location}:{line}', cls.fqn, terms(name) | terms(cls.short_name), docs.get(fqn, '') or cls.doc_summary, frozenset(calls_by_scope.get(fqn, ()))))
    return candidates
class OwnersQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'owners'
    help_text = 'Existing functions, methods and classes that already own an intent (`owners "digest of tensors"`), ranked by name, docstring and the calls they make'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('intent', help='What the code you are about to write does, in words')
        super().configure_parser(parser)
        ResultLimit.add_argument(parser, default=12, what='Candidates')
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]: return [cls.verb_name, ' '.join(targets), root]
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        if not (words := sorted(terms(args.intent))): return QueryResult.from_lines([f'OWNERS: no searchable words in {args.intent!r} (three letters or more)'], {'intent': args.intent, 'words': [], 'candidates': []})
        candidates = [candidate for candidate in owner_candidates(index) if cls.in_scope(args, candidate.location)]
        for candidate in candidates: candidate.score(words)
        ranked = args.limit.take(sorted((candidate for candidate in candidates if candidate.evidence), key=lambda candidate: (candidate.rank, candidate.fqn), reverse=True))
        by_class: dict[str, list[OwnerCandidate]] = defaultdict(list)
        for candidate in ranked:
            if candidate.owner_class: by_class[candidate.owner_class].append(candidate)
        lines = [cls.heading(index, args) + f": {args.intent!r} (words: {', '.join(words)})", *(f'  {candidate.fqn}  {candidate.location}  [{len(candidate.evidence)}/{len(words)} words] {candidate.explanation()}' for candidate in ranked)]
        if by_class:
            lines.append('  classes holding these:')
            lines.extend((f"    {owner}: {', '.join((c.fqn.rsplit('.', 1)[-1] for c in members))}" for owner, members in by_class.items()))
        if not ranked: lines.append('  no function or method matches any word; nothing owns this yet')
        return QueryResult.from_lines(lines, {'intent': args.intent, 'words': words, 'candidates': [{'fqn': candidate.fqn, 'location': candidate.location, 'class': candidate.owner_class, 'matched': {word: evidence.where for word, evidence in candidate.evidence.items()}} for candidate in ranked]})
@dataclass(frozen=True)
class OwnedFactoryRow(QueryReportRow):
    name: str
    kind: str
    owner: str
    signature: str
    caller_count: int
    consumer_modules: tuple[str, ...]
@dataclass(frozen=True)
class ExternalProducerRow(QueryReportRow):
    name: str
    signature: str
    called_factories: tuple[str, ...]
def _return_annotation_names_type(signature: str, type_short_name: str) -> bool: return False if '->' not in signature else False if not (ret_part := signature.rsplit('->', 1)[-1].strip()) else type_short_name in re.findall('[A-Za-z_][A-Za-z0-9_]*', ret_part)
class ProducersQueryVerb(SubtreeScoped):
    verb_name = 'producers'
    help_text = 'List every factory/sampler producing a domain type and group callers by consumer module'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('target', help='Target class name or dotted qualname')
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, 'Restrict caller/external-producer reporting to relative subtree prefix(es)')
        ResultLimit.add_argument(parser, default=40, what='Max rows per section')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        if not (matches := index.find_classes(args.target)): return QueryResult.not_found('class', args.target, index.root, suggestions=index.suggest_classes(args.target))
        if len(matches) > 1: return QueryResult.ambiguous_classes(index, args.target, matches, exit_code=1)
        target = matches[0]
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        subclasses = index.all_subclasses(target.fqn)
        family_fqns = frozenset({target.fqn, *(sub.fqn for sub in subclasses)})
        family_short_names = frozenset({target.short_name, *(sub.short_name for sub in subclasses)})
        seen_factory_names: set[str] = set()
        factory_meta: list[tuple[str, str, str, str, str]] = []
        for anc_fqn in index.c3_mro(target.fqn):
            if not (anc_rec := classes_by_fqn.get(anc_fqn)): continue
            anc_mod = modules_by_name.get(anc_rec.owner_module)
            anc_rel = index.relpath(anc_mod.source_path) if anc_mod else anc_rec.owner_module
            for m_name, kind, lineno, sig, is_abs, is_callable in anc_rec.members:
                if m_name in seen_factory_names or not (False if not is_public_concrete_callable(m_name, is_abs=is_abs, is_callable=is_callable) else kind in {'classmethod', 'staticmethod'}): continue
                seen_factory_names.add(m_name)
                factory_meta.append((m_name, kind, anc_rec.short_name, f'{anc_rel}:{lineno}', sig))
        target_mod = modules_by_name.get(target.owner_module)
        target_rel = index.relpath(target_mod.source_path) if target_mod else target.owner_module
        calls_by_path = index.call_sites_by_path
        factory_caller_modules: dict[str, Counter[str]] = defaultdict(Counter)
        consumer_module_factories: dict[str, Counter[str]] = defaultdict(Counter)
        scope_called_factories: dict[tuple[str, str], set[str]] = defaultdict(set)
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and (not matches_subtrees(rel_path, subtrees)): continue
            for callee_leaf, dotted, _ln, scope, _depth, _expr in calls_by_path.get(mod.source_path, ()):
                if callee_leaf in family_short_names:
                    factory_caller_modules['__init__'][rel_path] += 1
                    consumer_module_factories[rel_path][f'{callee_leaf}(...)'] += 1
                    scope_called_factories[mod.source_path, scope].add(f'{callee_leaf}(...)')
                    continue
                if callee_leaf in seen_factory_names and ((owner_tail := (owner_part.rsplit('.', 1)[-1] if (owner_part := (dotted.rsplit('.', 1)[0] if '.' in dotted else '')) else '')) in family_short_names or _is_receiver_param_name(owner_tail)):
                    if _is_receiver_param_name(owner_tail) and mod.import_name != target.owner_module: continue
                    factory_caller_modules[callee_leaf][rel_path] += 1
                    consumer_module_factories[rel_path][callee_leaf] += 1
                    scope_called_factories[mod.source_path, scope].add(f'{target.short_name}.{callee_leaf}')
        owned_rows: list[OwnedFactoryRow] = [OwnedFactoryRow(name='__init__', location=f'{target_rel}:{target.start_line}', kind='constructor', owner=target.short_name, signature=f'{target.short_name}(...)', caller_count=sum(factory_caller_modules['__init__'].values()), consumer_modules=tuple(sorted(factory_caller_modules['__init__'])))]
        for m_name, kind, owner_short, loc, sig in factory_meta:
            counts = factory_caller_modules.get(m_name, Counter())
            owned_rows.append(OwnedFactoryRow(name=m_name, location=loc, kind=kind, owner=owner_short, signature=sig, caller_count=sum(counts.values()), consumer_modules=tuple(sorted(counts))))
        owned_rows.sort(key=lambda r: (-r.caller_count, r.name))
        external_producers: list[ExternalProducerRow] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and (not matches_subtrees(rel_path, subtrees)): continue
            for sym in mod.symbols:
                if sym.declares(CallableDecl) and _return_annotation_names_type(sym.call_sig, target.short_name):
                    scope_key = (mod.source_path, f'{mod.import_name}.{sym.local_qualname}')
                    called = tuple(sorted(scope_called_factories.get(scope_key, ())))
                    external_producers.append(ExternalProducerRow(name=sym.fqn, location=f'{rel_path}:{sym.start_line}', signature=sym.call_sig, called_factories=called))
            for cls_rec in mod.classes:
                if cls_rec.fqn not in family_fqns:
                    for m_name, _kind, lineno, sig, is_abs, is_callable in cls_rec.members:
                        if not (not is_callable or is_abs) and _return_annotation_names_type(sig, target.short_name):
                            scope_key = (mod.source_path, f'{mod.import_name}.{cls_rec.local_qualname}.{m_name}')
                            called = tuple(sorted(scope_called_factories.get(scope_key, ())))
                            external_producers.append(ExternalProducerRow(name=f'{cls_rec.short_name}.{m_name}', location=f'{rel_path}:{lineno}', signature=sig, called_factories=called))
        external_producers.sort(key=lambda r: (r.location, r.name))
        limit = args.limit
        lines = [f'PRODUCERS {target.fqn}  ({target_rel}:{target.start_line})', f'  owned_factories={len(owned_rows)} | external_producers={len(external_producers)} | consumer_modules={len(consumer_module_factories)}', '', f'OWNED FACTORIES ({len(owned_rows)}):']
        for row in limit.take(owned_rows):
            mods_preview = ', '.join(row.consumer_modules[:4])
            extra = f' (+{len(row.consumer_modules) - 4})' if len(row.consumer_modules) > 4 else ''
            lines.append(f"  [{row.kind}] {row.owner}.{row.name}  ({row.location})  calls={row.caller_count}{(f'  callers=[{mods_preview}{extra}]' if row.consumer_modules else '')}")
        lines.append('')
        lines.append(f'EXTERNAL PRODUCERS (-> {target.short_name}) ({len(external_producers)}):')
        lines.extend((f"""  {ext_row.name}  ({ext_row.location}){(f"  via=[{', '.join(ext_row.called_factories)}]" if ext_row.called_factories else '')}""" for ext_row in limit.take(external_producers)))
        lines.extend(limit.more(len(external_producers), '  '))
        lines.append('')
        lines.append(f'CONSUMER MODULES ({len(consumer_module_factories)}):')
        consumer_items = sorted(consumer_module_factories.items(), key=lambda item: (-sum(item[1].values()), item[0]))
        lines.extend((f"  {mod_rel} -> {', '.join((f'{fname} x{cnt}' for fname, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0]))))}" for mod_rel, counter in limit.take(consumer_items)))
        lines.extend(limit.more(len(consumer_items), '  '))
        return QueryResult.from_lines(lines, {'target': target.fqn, 'location': f'{target_rel}:{target.start_line}', 'owned_factories': [r.to_payload() for r in owned_rows], 'external_producers': [r.to_payload() for r in external_producers], 'consumer_modules': {mod_rel: dict(counter) for mod_rel, counter in consumer_items}})
