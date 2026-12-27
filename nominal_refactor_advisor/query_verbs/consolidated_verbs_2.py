from __future__ import annotations
import abc
import argparse
import ast
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.codemod_arguments import ExtractArguments
from nominal_refactor_advisor.codemod_cli import MovePackageCodemodVerb
from nominal_refactor_advisor.codemod_cli import MoveCodemodVerb
from nominal_refactor_advisor.codemod_cli import ReplacePatternCodemodVerb
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.foreign_family import FunctionDefinition, NestedScope, ast_within
from nominal_refactor_advisor.import_cycle_cuts import CycleCutEdge, TopLevelImportEdge, rank_scc_cut_edges
from nominal_refactor_advisor.query_fast_absent import ABSENT_CLASS_PRECHECK
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex, _tarjan_sccs
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import ClassDecl, DeclareAccess, QueryClassRecord, QueryModuleRecord, ReadAccess, ResolvedFieldAccessTuple, UseAccess, WriteAccess, matches_subtrees, normalize_subtree_prefixes
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_root import has_root, reject_directory_as_target
from nominal_refactor_advisor.query_verbs.base import SubtreeScoped, SubtreeScopedQueryVerb, UnscopedQueryVerb, _BatchTargetQueryVerb, _FileTargetQueryVerb, _OptionalTargetQueryVerb
from nominal_refactor_advisor.query_verbs.family_joins import attach_family_keys_companion_joins
from nominal_refactor_advisor.query_verbs.slice import SliceQueryVerb
from nominal_refactor_advisor.repeated_measurement import MeasurementGraph, collect_functions, repeated_measurements
from nominal_refactor_advisor.role_suffixes import EXTERNAL_NON_FAMILY_BASES, VISITOR_BASE_NAMES, is_non_dunder_method, trailing_role_suffix
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.subgraph_leverage import compute_clean_siblings, compute_layer_import_edges, compute_transitive_taint
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph
from nominal_refactor_advisor.value_expression import LexicalValueReference
from pathlib import Path
from typing import ClassVar, cast
from nominal_refactor_advisor.import_cycle_cuts import ImportEdgeRecord

@dataclass(frozen=True)
class _ArgvBuilderHit(QueryReportRow):
    file: str
    lineno: int
    enclosing_scope: str
    builder_kind: str
    flags: tuple[str, ...]
    refs: tuple[str, ...]
    preview: str
    matched_reasons: tuple[str, ...]
class ArgvBuildersQueryVerb(_OptionalTargetQueryVerb):
    verb_name = 'argv-builders'
    help_text = 'Find hand-built CLI argv lists/tuples and shell/f-string commands restating flags, scripts, or action subcommands'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('target', nargs='?', default='', help='Optional CLI action family/class (e.g. LiveVmAction), script path, or subcommand substring; omit to list all builders in repo/subtree')
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, 'Restrict results to relative file/directory prefix (repeatable)')
        parser.add_argument('--flag', dest='flags', action='append', default=[], metavar='FLAG', help='Only include builders containing this CLI flag (repeatable; e.g. --direction)')
        parser.add_argument('--min-flags', type=int, default=0, help='Minimum distinct --flags required on a builder site (default: 0)')
        ResultLimit.add_argument(parser, default=40, what='Max builder sites')
    @staticmethod
    def _normalize_flag(raw: str) -> str: return '' if not (cleaned := raw.strip()) else cleaned if cleaned.startswith('-') else f'--{cleaned}'
    @staticmethod
    def _collect_family_contract(index: RepositoryQueryIndex, family_cls: QueryClassRecord) -> tuple[str, str, str, dict[str, str], dict[str, str], dict[str, str], set[str]]:
        owner_rel = index.relpath(index.module_source_path(family_cls.owner_module))
        owner_name = Path(owner_rel).name
        member_names = index.family_member_names(family_cls)
        member_fqn_to_wire: dict[str, str] = {}
        member_short_to_wire: dict[str, str] = {}
        short_counts: Counter[str] = Counter()
        for wire, fqn in member_names.items():
            member_fqn_to_wire[fqn] = wire
            short = fqn.rsplit('.', 1)[-1]
            short_counts[short] += 1
            member_short_to_wire[short] = wire
        unique_short_to_wire = {short: wire for short, wire in member_short_to_wire.items() if short_counts[short] == 1}
        family_flags: set[str] = set()
        for cls_rec in [family_cls, *index.all_subclasses(family_cls.fqn)]:
            for dc_field in cls_rec.dataclass_fields:
                if not (fname := dc_field[0]) or fname.startswith('_'): continue
                family_flags.add(f"--{fname.replace('_', '-')}")
                family_flags.add(f'--{fname}')
        return (owner_rel, owner_name, family_cls.owner_module, member_names, member_fqn_to_wire, unique_short_to_wire, family_flags)
    @staticmethod
    def _preview_allows_python_subcommand(preview: str) -> bool: return True if not (head := (preview.split(None, 1)[0] if preview else '')) or head.startswith('{') else head.rsplit('/', 1)[-1] in ('python', 'python3', 'uv', 'cd', 'sh', 'bash', 'env')
    @classmethod
    def _match_family_site(cls, *, mod_rel: str, flags: tuple[str, ...], refs: tuple[str, ...], preview: str, owner_rel: str, owner_name: str, owner_module: str, member_names: dict[str, str], member_fqn_to_wire: dict[str, str], member_short_to_wire: dict[str, str], family_flags: set[str]) -> tuple[str, ...]:
        reasons: list[str] = []
        matched_scripts: list[str] = []
        matched_members: list[str] = []
        for ref in refs:
            if ref.startswith('@member:'):
                if (wire := member_fqn_to_wire.get((raw_ref := ref[len('@member:'):]))) is None: wire = member_short_to_wire.get(raw_ref.rsplit('.', 1)[-1])
                if wire is not None: matched_members.append(f'{wire} (@member)')
                continue
            if ref == owner_rel or ref.endswith(f'/{owner_name}') or ref == owner_name or ref == f'-m {owner_module}': matched_scripts.append(ref)
        if not matched_members and (bool(matched_scripts) or cls._preview_allows_python_subcommand(preview)):
            matched_members.extend((wire for wire in sorted(member_names) if not len(wire) < 3 if re.search(f'(?<![A-Za-z0-9_-]){re.escape(wire)}(?![A-Za-z0-9_-])', preview)))
        matched_flags = sorted(set(flags) & family_flags)
        if matched_scripts: reasons.append(f"script={','.join(dict.fromkeys(matched_scripts))}")
        if matched_members: reasons.append(f"member={','.join(dict.fromkeys(matched_members))}")
        if matched_flags: reasons.append(f"flags={','.join(matched_flags)}")
        return tuple(reasons) if matched_scripts or matched_members else tuple(reasons) if len(matched_flags) >= 2 else tuple(reasons) if matched_flags and mod_rel == owner_rel else ()
    @staticmethod
    def _cluster_key(hit: _ArgvBuilderHit) -> str:
        for ref in hit.refs:
            if not ref.startswith('@member:'): return ref
        return ' '.join(hit.flags[:4]) if len(hit.flags) >= 2 else ''
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        target, _root_path = cls._split_target_and_root(args)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        req_flags = tuple((norm for raw in args.flags if (norm := cls._normalize_flag(str(raw)))))
        req_flag_set = frozenset(req_flags)
        min_flags = max(0, int(args.min_flags))
        family_cls: QueryClassRecord | None = None
        if target:
            cls_matches = index.find_classes(target)
            if subtrees and len(cls_matches) > 1 and (scoped_cls := tuple((item for item in cls_matches if matches_subtrees(index.relpath(index.module_source_path(item.owner_module)), subtrees)))):
                cls_matches = scoped_cls
            if len(cls_matches) > 1: return QueryResult.ambiguous_classes(index, target, cls_matches)
            if len(cls_matches) == 1: family_cls = cls_matches[0]
        family_contract = cls._collect_family_contract(index, family_cls) if family_cls is not None else None
        needle = target.lower()
        hits: list[_ArgvBuilderHit] = []
        for mod in index.modules:
            mod_rel = index.relpath(mod.source_path)
            if subtrees and (not matches_subtrees(mod_rel, subtrees)): continue
            for lineno, scope, kind, flags, refs, preview in mod.argv_builders:
                if len(flags) < min_flags or (req_flag_set and (not req_flag_set.issubset(flags))): continue
                matched_reasons: tuple[str, ...] = ()
                if family_contract is not None:
                    owner_rel, owner_name, owner_module, member_names, member_fqn_to_wire, member_short_to_wire, family_flags = family_contract
                    if not (matched_reasons := cls._match_family_site(mod_rel=mod_rel, flags=flags, refs=refs, preview=preview, owner_rel=owner_rel, owner_name=owner_name, owner_module=owner_module, member_names=member_names, member_fqn_to_wire=member_fqn_to_wire, member_short_to_wire=member_short_to_wire, family_flags=family_flags)):
                        continue
                elif needle:
                    if not (True if needle in preview.lower() or needle in mod_rel.lower() or any((needle in ref.lower() for ref in refs)) else any((needle in flag.lower() for flag in flags))): continue
                    matched_reasons = (f'match={target}',)
                hits.append(_ArgvBuilderHit(location=f'{mod_rel}:{lineno}', file=mod_rel, lineno=lineno, enclosing_scope=scope, builder_kind=kind, flags=flags, refs=refs, preview=preview, matched_reasons=matched_reasons))
        hits.sort(key=lambda item: (-len(item.matched_reasons), -len(item.flags), item.file, item.lineno))
        clusters_map: dict[str, list[_ArgvBuilderHit]] = defaultdict(list)
        for hit in hits:
            if (ckey := cls._cluster_key(hit)): clusters_map[ckey].append(hit)
        repeated_clusters = sorted(((ckey, rows) for ckey, rows in clusters_map.items() if len(rows) >= 2), key=lambda kv: (-len(kv[1]), kv[0]))
        scope_note = f" in {', '.join(subtrees)}" if subtrees else ''
        flag_note = f" flags={','.join(req_flags)}" if req_flags else ''
        if family_cls is not None and family_contract is not None:
            owner_rel = family_contract[0]
            header = f'ARGV BUILDERS for {family_cls.fqn} ({owner_rel}:{family_cls.start_line}) — {len(hits)} sites{scope_note}{flag_note} (family: {len(family_contract[3])} members, {len(family_contract[6]) // 2} dataclass fields)'
        else: header = f'ARGV BUILDERS matching {target!r} — {len(hits)} sites{scope_note}{flag_note}' if target else f'ARGV BUILDERS in {index.root} — {len(hits)} sites{scope_note}{flag_note}'
        lines = [header]
        limit = args.limit
        for hit in limit.take(hits):
            flag_text = ', '.join(hit.flags[:8])
            extra_flags = f' (+{len(hit.flags) - 8})' if len(hit.flags) > 8 else ''
            lines.append(f"""  {hit.location}  in {hit.enclosing_scope}  [{hit.builder_kind}]{(f"  restates=[{'; '.join(hit.matched_reasons)}]" if hit.matched_reasons else '')}{(f'  flags=[{flag_text}{extra_flags}]' if hit.flags else '')}""")
            lines.append(f'    :: {hit.preview}')
        lines.extend(limit.more(len(hits), '  '))
        if repeated_clusters:
            lines.append(f'  repeated command clusters ({len(repeated_clusters)}):')
            for ckey, rows in repeated_clusters[:12]:
                locs = ', '.join((r.location for r in rows[:4]))
                lines.append(f"    {ckey} ({len(rows)} sites): {locs}{(f', +{len(rows) - 4}' if len(rows) > 4 else '')}")
        return QueryResult.from_lines(lines, {'target': family_cls.fqn if family_cls is not None else target, 'in_subtrees': list(subtrees), 'required_flags': list(req_flags), 'min_flags': min_flags, 'count': len(hits), 'sites': [hit.to_payload() for hit in hits], 'repeated_clusters': [{'key': ckey, 'count': len(rows), 'sites': [r.location for r in rows]} for ckey, rows in repeated_clusters]})
@dataclass(frozen=True)
class _TypedMemberTarget:
    token: str
    head: str
    member: str
    class_fqn: str
    scope_note: str
    @classmethod
    def parse(cls, index: RepositoryQueryIndex, token: str) -> _TypedMemberTarget:
        head, _, member = token.rpartition('.')
        return cls(token, head, member, matches[0].fqn, '') if len((matches := index.find_classes(head))) == 1 else cls(token, head, member, '', f"{head} names {len(matches)} classes here ({', '.join(sorted((match.fqn for match in matches))[:4])}); only receivers typed exactly as one of them are matched") if matches else cls(token, head, member, '', f'scope: this repo only. {head} is declared outside {index.root}: receivers typed {head} are matched, but subclasses and callers in other repos are not seen')
    def matches_spelling(self, full_chain: str) -> bool: return full_chain == self.token or full_chain.endswith(f'.{self.token}')
    def receiver_reads(self, index: RepositoryQueryIndex) -> Sequence[ResolvedFieldAccessTuple]: return index.accesses_by_name(ReadAccess).get(self.member, ())
    def scope_text(self) -> str: return self.scope_note
    def admits_receiver(self, index: RepositoryQueryIndex, receiver_fqn: str) -> bool: return self.class_fqn in index.c3_mro(receiver_fqn) if self.class_fqn else receiver_fqn == self.head or receiver_fqn.endswith(f'.{self.head}')
class CallsQueryVerb(SubtreeScoped):
    verb_name = 'calls'
    help_text = 'Cross-repo call sites (including external/tensor methods) & dotted attribute probes with loop-depth ranking'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('target', help='Comma-separated call/method names or dotted attribute probes (e.g. item,tolist,nonzero,cpu or config.hidden_size,config.num_hidden_layers)')
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, 'Restrict results to relative file/directory prefix (repeatable)')
        parser.add_argument('--in-loop', action='store_true', help='Only show sites inside for/async for/while/comprehension loops')
        ResultLimit.add_argument(parser, default=80, what='Max matching sites')
    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        if not has_root(args.root, args.root_override): reject_directory_as_target(cls.verb_name, str(args.target))
        return super().resolve_root(args)
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        if not targets: raise ValueError("Verb 'calls' requires at least one call target")
        return [cls.verb_name, ','.join(targets), root]
    @classmethod
    def target_tokens(cls, args: argparse.Namespace) -> tuple[str, ...]: return tuple((part.strip() for part in args.target.split(',') if part.strip()))
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        if not (targets := tuple(dict.fromkeys((part.strip() for part in args.target.split(',') if part.strip())))): return QueryResult.not_found('call target', args.target, index.root)
        bare_targets = frozenset((tok for tok in targets if '.' not in tok))
        dotted_targets = tuple((_TypedMemberTarget.parse(index, token) for token in targets if '.' in token))
        resolved_calls: dict[tuple[str, int, str, str], str] = {}
        for target in dotted_targets:
            for path, line, scope, role, expr in index.references_to(target.token, short_name=''):
                if role == 'call': resolved_calls.setdefault((path, line, scope, expr), target.token)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)
        hits: list[tuple[str, int, str, str, str, int, str]] = []
        called_dotted_keys: set[tuple[str, int, str]] = set()
        calls_by_path = index.call_sites_by_path
        fields_by_path = index.accesses_by_path(UseAccess) if dotted_targets else {}
        for mod in index.modules:
            if not matches_subtrees((rel_path := index.relpath(mod.source_path)), subtrees): continue
            for callee_leaf, callee_dotted, lineno, scope, loop_depth, expr in calls_by_path.get(mod.source_path, ()):
                if in_loop_only and loop_depth <= 0: continue
                matched_target = ''
                if callee_leaf in bare_targets: matched_target = callee_leaf
                else:
                    if not (matched_target := resolved_calls.get((mod.source_path, lineno, scope, expr), '')):
                        for target in dotted_targets:
                            if target.matches_spelling(callee_dotted):
                                matched_target = target.token
                                break
                    if matched_target: called_dotted_keys.add((rel_path, lineno, callee_dotted))
                if matched_target: hits.append((rel_path, lineno, scope, matched_target, 'call', loop_depth, expr))
            if dotted_targets:
                for fname, lineno, scope, mode, owner_hint, loop_depth, _receiver_type, _receiver_chain in fields_by_path.get(mod.source_path, ()):
                    if not (in_loop_only and loop_depth <= 0 or (rel_path, lineno, (full_chain := f'{owner_hint}.{fname}')) in called_dotted_keys):
                        for target in dotted_targets:
                            if target.matches_spelling(full_chain):
                                hits.append((rel_path, lineno, scope, target.token, f'attr:{mode}', loop_depth, full_chain))
                                break
        typed_targets = dotted_targets
        hit_sites = {(item[0], item[1], item[3]) for item in hits}
        unresolved_receivers: dict[str, int] = {}
        for typed in typed_targets:
            unresolved = 0
            for src_path, lineno, scope, mode, owner_hint, loop_depth, receiver_fqn in typed.receiver_reads(index):
                if not matches_subtrees((rel_path := index.relpath(src_path)), subtrees) or (in_loop_only and loop_depth <= 0): continue
                if not receiver_fqn:
                    unresolved += 1
                    continue
                if (rel_path, lineno, typed.token) in hit_sites: continue
                if typed.admits_receiver(index, receiver_fqn):
                    hit_sites.add((rel_path, lineno, typed.token))
                    hits.append((rel_path, lineno, scope, typed.token, f"typed:{receiver_fqn.rsplit('.', 1)[-1]} as {typed.token}", loop_depth, f'{owner_hint}.{typed.member}'))
            unresolved_receivers[typed.token] = unresolved
        hits.sort(key=lambda item: (-item[5], item[0], item[1], item[3], item[6]))
        in_loop_count = sum((1 for item in hits if item[5] > 0))
        counts_by_target: dict[str, int] = dict.fromkeys(targets, 0)
        for item in hits: counts_by_target[item[3]] = counts_by_target.get(item[3], 0) + 1
        breakdown = ', '.join((f'{tok}={counts_by_target[tok]}' for tok in targets))
        scope_note = f" --in {','.join(subtrees)}" if subtrees else ''
        lines = [f"CALLS {','.join(targets)!r} in {index.root}{scope_note}{(' --in-loop' if in_loop_only else '')} ({len(hits)} sites, {in_loop_count} in-loop; {breakdown})"]
        for typed in typed_targets:
            if (note := typed.scope_text()): lines.append(f'  {typed.token}: {note}')
            if unresolved_receivers.get(typed.token): lines.append(f'  {typed.token}: unresolved receivers: {unresolved_receivers[typed.token]} untyped `x.{typed.member}` reads not attributed to any class')
        limit = args.limit
        lines.extend((f"  {f'[loop={loop_depth}]':<8s} {rel_path}:{lineno}  in {scope}  :: {expr}  [{kind}]" for rel_path, lineno, scope, matched_target, kind, loop_depth, expr in limit.take(hits)))
        lines.extend(limit.more(len(hits), '  '))
        return QueryResult.from_lines(lines, {'targets': list(targets), 'in_subtrees': list(subtrees), 'in_loop_only': in_loop_only, 'total': len(hits), 'in_loop_count': in_loop_count, 'counts_by_target': counts_by_target, 'unresolved_receivers': unresolved_receivers, 'scope_notes': {typed.token: note for typed in typed_targets if (note := typed.scope_text())}, 'sites': [{'file': item[0], 'line': item[1], 'scope': item[2], 'target': item[3], 'kind': item[4], 'loop_depth': item[5], 'expr': item[6]} for item in hits]})
class FamilyKeysQueryVerb(_BatchTargetQueryVerb):
    verb_name = 'family-keys'
    fast_absent_precheck = ABSENT_CLASS_PRECHECK
    help_text = "List every dict literal, frozenset/set/tuple roster, and colliding sibling DeclaredFamily/Enum/Case whose keys intersect a family's member names"
    target_help = 'Family root class name or dotted qualname'
    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--min-overlap', type=int, default=2, help='Minimum intersecting member names required to report a roster or sibling family (default: 2)')
        ResultLimit.add_argument(parser, default=40, what='Max roster/family hits per section')
    @classmethod
    def execute_one(cls, index: RepositoryQueryIndex, target_name: str, args: argparse.Namespace) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        matches = index.find_classes(target_name)
        if subtrees and len(matches) > 1 and (scoped := tuple((item for item in matches if matches_subtrees(index.relpath(index.module_source_path(item.owner_module)), subtrees)))): matches = scoped
        if not matches: return QueryResult.not_found('class', target_name, index.root, suggestions=index.suggest_classes(target_name))
        if len(matches) > 1: return QueryResult.ambiguous_classes(index, target_name, matches)
        family_cls = matches[0]
        member_names = index.family_member_names(family_cls)
        rel_file = index.relpath(index.module_source_path(family_cls.owner_module))
        if not member_names:
            return QueryResult.from_lines([f'FAMILY KEYS {family_cls.fqn} ({rel_file}:{family_cls.start_line}) — 0 derived member names (no DeclaredFamily/Enum/Case members found)'], {'family': family_cls.fqn, 'file': rel_file, 'line': family_cls.start_line, 'members': {}, 'rosters': [], 'colliding_families': []})
        min_overlap = max(1, min(int(args.min_overlap), len(member_names)))
        member_fqn_to_wire: dict[str, str] = {}
        member_short_counts: Counter[str] = Counter()
        member_short_to_wire: dict[str, str] = {}
        for wire_name, member_fqn in member_names.items():
            member_fqn_to_wire[member_fqn] = wire_name
            short = member_fqn.rsplit('.', 1)[-1]
            member_short_counts[short] += 1
            member_short_to_wire[short] = wire_name
        roster_hits: list[tuple[str, int, str, str, tuple[str, ...], int, tuple[str, ...], bool]] = []
        for mod in index.modules:
            mod_rel = index.relpath(mod.source_path)
            if subtrees and (not matches_subtrees(mod_rel, subtrees)): continue
            for lineno, scope, kind, raw_keys in mod.rosters:
                matched_wires: set[str] = set()
                extra_keys: list[str] = []
                via_member_attr = False
                for tok in raw_keys:
                    if tok.startswith('@member:'):
                        if (wire := member_fqn_to_wire.get((ref := tok[len('@member:'):]))) is None and member_short_counts.get((ref_short := ref.rsplit('.', 1)[-1]), 0) == 1: wire = member_short_to_wire.get(ref_short)
                        if wire is not None:
                            matched_wires.add(wire)
                            via_member_attr = True
                        else: extra_keys.append(ref.rsplit('.', 1)[-1])
                    elif tok in member_names: matched_wires.add(tok)
                    else: extra_keys.append(tok)
                if len(matched_wires) >= min_overlap: roster_hits.append((mod_rel, lineno, scope, kind, tuple(sorted(matched_wires)), len(raw_keys), tuple(extra_keys), via_member_attr))
        roster_hits.sort(key=lambda item: (-len(item[4]), item[0], item[1]))
        excluded_fqns = frozenset(index.c3_mro(family_cls.fqn)) | frozenset((sub.fqn for sub in index.all_subclasses(family_cls.fqn)))
        member_name_set = frozenset(member_names)
        colliding_families: list[tuple[str, str, int, tuple[str, ...], int]] = []
        for cand_fqn, cand_names in index.family_roots_member_names.items():
            if not (cand_fqn in excluded_fqns or family_cls.fqn in index.c3_mro(cand_fqn)) and len((overlap := tuple(sorted(member_name_set & set(cand_names))))) >= min_overlap:
                cand_cls = index.classes_by_fqn[cand_fqn]
                cand_rel = index.relpath(index.module_source_path(cand_cls.owner_module))
                if subtrees and (not matches_subtrees(cand_rel, subtrees)): continue
                colliding_families.append((cand_fqn, cand_rel, cand_cls.start_line, overlap, len(cand_names)))
        colliding_families.sort(key=lambda item: (-len(item[3]), item[0]))
        member_preview = ', '.join((f"{wire} ({fqn.rsplit('.', 1)[-1]})" for wire, fqn in sorted(member_names.items())))
        scope_note = f" in {', '.join(subtrees)}" if subtrees else ''
        lines = [f'FAMILY KEYS {family_cls.fqn} ({rel_file}:{family_cls.start_line}) — {len(member_names)} member names', f'  members: {member_preview}', f'  dict / literal rosters intersecting >= {min_overlap} names ({len(roster_hits)}{scope_note}):']
        limit = args.limit
        for r_file, r_line, r_scope, r_kind, r_matched, r_total, r_extra, r_via_attr in limit.take(roster_hits):
            extra_note = f" (+{len(r_extra)} other: {', '.join(r_extra[:4])})" if r_extra else ''
            lines.append(f"    {r_file}:{r_line}  in {r_scope}  [{(f'{r_kind}:member.declared_name' if r_via_attr else r_kind)}]  {len(r_matched)}/{r_total} matched: {', '.join(r_matched)}{extra_note}")
        lines.extend(limit.more(len(roster_hits), '    '))
        lines.append(f'  colliding sibling families ({len(colliding_families)}):')
        lines.extend((f"    {c_fqn}  ({c_file}:{c_line})  {len(c_overlap)}/{c_total} matched: {', '.join(c_overlap)}" for c_fqn, c_file, c_line, c_overlap, c_total in limit.take(colliding_families)))
        lines.extend(limit.more(len(colliding_families), '    '))
        if roster_hits or colliding_families:
            lines.append('')
            lines.append(f'Next: derive rosters from {family_cls.short_name}.members_with(...) or rewrite repeated call sites via `{ReplacePatternCodemodVerb.example_command(root=str(index.root))}`')
        return QueryResult.from_lines(lines, {'family': family_cls.fqn, 'file': rel_file, 'line': family_cls.start_line, 'in_subtrees': list(subtrees), 'min_overlap': min_overlap, 'members': dict(sorted(member_names.items())), 'rosters': [{'file': item[0], 'line': item[1], 'scope': item[2], 'kind': item[3], 'via_member_attr': item[7], 'matched_names': list(item[4]), 'total_keys': item[5], 'extra_keys': list(item[6])} for item in roster_hits], 'colliding_families': [{'fqn': item[0], 'file': item[1], 'line': item[2], 'matched_names': list(item[3]), 'total_members': item[4]} for item in colliding_families]})
    @classmethod
    def enrich_result(cls, index: RepositoryQueryIndex, result: QueryResult, args: argparse.Namespace) -> QueryResult: return attach_family_keys_companion_joins(index, result, lambda redirected: cls.execute_one(index, redirected, args))
def _query_class_non_dunder_methods(cls_rec: QueryClassRecord) -> frozenset[str]: return frozenset((member[0] for member in cls_rec.members if is_non_dunder_method(member[0])))
def _query_class_is_unrooted_concrete(cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool:
    return False if cls_rec.is_abstract or cls_rec.short_name.startswith('Test') or any((base.rsplit('.', 1)[-1] in EXTERNAL_NON_FAMILY_BASES or base.rsplit('.', 1)[-1] in VISITOR_BASE_NAMES for base in cls_rec.raw_bases)) else not ([anc for anc in index.c3_mro(cls_rec.fqn)[1:] if anc in index.classes_by_fqn] or index.all_subclasses(cls_rec.fqn))
_CLOSED_MRO_STDLIB_BASES: frozenset[str] = frozenset({'ABC', 'Exception', 'Generic', 'KeyError', 'LookupError', 'Protocol', 'RuntimeError', 'TypeError', 'ValueError', 'object'})
_ENUM_BASE_SHORT_NAMES: frozenset[str] = frozenset({'Enum', 'Flag', 'IntEnum', 'IntFlag', 'StrEnum'})
_DYNAMIC_EXTERNAL_BASES: frozenset[str] = frozenset({'BaseModel', 'Module', 'Namespace'})
_DYNAMIC_LOOKUP_DUNDERS: frozenset[str] = frozenset({'__getattr__', '__getattribute__'})
class _MroAlertReceiverForm(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_MroAlertReceiverForm]]]
    __registry_key__: ClassVar[str] = 'form_name'
    form_name: ClassVar[str]
    @classmethod
    @abstractmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool: ...
    @classmethod
    @abstractmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool: ...
    @classmethod
    @abstractmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool: ...
    @classmethod
    @abstractmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None: ...
    @classmethod
    def naming(cls, owner_hint: str, recv: str) -> type[_MroAlertReceiverForm] | None: return next((form for form in cls.__registry__.values() if form.names_receiver(owner_hint, recv)), None)
class _InstanceReceiverForm(_MroAlertReceiverForm):
    form_name = 'instance'
    @classmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool: return owner_hint == 'self'
    @classmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool: return src_path == mod_source_path
    @classmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool: return False if cls_rec.is_abstract or index.all_subclasses(cls_rec.fqn) else True if cls_rec.raw_bases or cls_rec.is_dataclass_class else any((member[0] == '__init__' for member in cls_rec.members))
    @classmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None: return None if closed.instance_lookup_open else closed.attrs
class _ExplicitClassReceiverForm(_MroAlertReceiverForm):
    form_name = 'explicit_class'
    type_level_attrs: ClassVar[frozenset[str]] = frozenset((name for name in dir(abc.ABCMeta) if not (name.startswith('__') and name.endswith('__'))))
    @classmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool: return owner_hint.rsplit('.', 1)[-1] == recv.rsplit('.', 1)[-1]
    @classmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool: return True
    @classmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool: return True
    @classmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None: return closed.attrs | cls.type_level_attrs
@dataclass(frozen=True)
class _MroAlertRead:
    form: type[_MroAlertReceiverForm]
    src_path: str
    lineno: int
    owner_hint: str
    attr_name: str
    @property
    def access(self): return f'{self.owner_hint}.{self.attr_name}'
@dataclass(frozen=True)
class _MroAlert:
    read: _MroAlertRead
    defining_classes: tuple[tuple[str, str], ...]
    def location(self, index: RepositoryQueryIndex, mod_source_path: str) -> str: return f'L{self.read.lineno}' if self.read.src_path == mod_source_path else f'{index.relpath(self.read.src_path)}:{self.read.lineno}'
    def line_text(self, index: RepositoryQueryIndex, mod_source_path: str) -> str:
        defined_note = f" — defined on {', '.join((f'{relation} {qualname}' for qualname, relation in self.defining_classes[:3]))} (possible edit-splicing method theft)" if self.defining_classes else ''
        return f'    MRO ALERT: {self.read.access} ({self.location(index, mod_source_path)}) missing from closed MRO{defined_note}'
    def payload(self, index: RepositoryQueryIndex) -> dict[str, object]:
        return {'line': self.read.lineno, 'path': index.relpath(self.read.src_path), 'attr': self.read.attr_name, 'access': self.read.access, 'receiver_form': self.read.form.form_name, 'sibling_owners': [qualname for qualname, _ in self.defining_classes], 'defining_relations': [relation for _, relation in self.defining_classes]}
class _MroAlertAccessHandler(metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_MroAlertAccessHandler]]]
    __registry_key__: ClassVar[str] = 'mode_name'
    mode_name: ClassVar[str]
    @classmethod
    def record(cls, *, attr_name: str, src_path: str, lineno: int, owner_hint: str, recv: str, mod_source_path: str, file_class_fqns: set[str], mro_ancestors: set[str], writes_by_cls: dict[str, set[str]], reads_by_cls: dict[str, list[_MroAlertRead]]) -> None:
        if recv in mro_ancestors: writes_by_cls[recv].add(attr_name)
class _MroAlertWriteHandler(_MroAlertAccessHandler):
    mode_name = WriteAccess.label
class _MroAlertDeclareHandler(_MroAlertAccessHandler):
    mode_name = DeclareAccess.label
def _injects_subclass_attrs(cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool:
    if (owner := index.modules_by_name.get(cls_rec.owner_module)) is None: return False
    hook_scope = f'{cls_rec.fqn}.__init_subclass__'
    return any((site[0] == 'setattr' and site[3] == hook_scope for site in index.call_sites_by_path.get(owner.source_path, ())))
@dataclass(frozen=True)
class _ClosedMro:
    attrs: frozenset[str]
    instance_lookup_open: bool
def _closed_mro(cls_rec: QueryClassRecord, index: RepositoryQueryIndex, writes_by_cls: dict[str, set[str]]) -> _ClosedMro | None:
    attrs: set[str] = set()
    instance_lookup_open = False
    for anc_fqn in index.c3_mro(cls_rec.fqn):
        if (anc := index.classes_by_fqn.get(anc_fqn)) is not None:
            if _injects_subclass_attrs(anc, index): return None
            for member in anc.members:
                instance_lookup_open |= member[0] in _DYNAMIC_LOOKUP_DUNDERS
                attrs.add(member[0])
            attrs.update((dc_field[0] for dc_field in anc.dataclass_fields))
            attrs.update(writes_by_cls.get(anc_fqn, ()))
            continue
        if (short := anc_fqn.rsplit('.', 1)[-1]) in _DYNAMIC_EXTERNAL_BASES: return None
        if short in _CLOSED_MRO_STDLIB_BASES: continue
        if short in _ENUM_BASE_SHORT_NAMES:
            attrs.update(('name', 'value'))
            continue
        if not (ext_mro := index.external_mro(anc_fqn)): return None
        for ext_cls, _ext_src in ext_mro:
            if ext_cls.short_name in _DYNAMIC_EXTERNAL_BASES: return None
            for member in ext_cls.members:
                instance_lookup_open |= member[0] in _DYNAMIC_LOOKUP_DUNDERS
                instance_lookup_open |= member[0] == '__init__'
                attrs.add(member[0])
            attrs.update((dc_field[0] for dc_field in ext_cls.dataclass_fields))
    return _ClosedMro(frozenset(attrs), instance_lookup_open)
def _collect_file_mro_alerts(mod: QueryModuleRecord, classes: Sequence[QueryClassRecord], index: RepositoryQueryIndex) -> dict[str, list[_MroAlert]]:
    if not classes: return {}
    file_class_fqns = {cls_rec.fqn for cls_rec in classes}
    mro_ancestors: set[str] = {_item for cls_rec in classes for _item in index.c3_mro(cls_rec.fqn)}
    writes_by_cls: dict[str, set[str]] = defaultdict(set)
    reads_by_cls: dict[str, list[_MroAlertRead]] = defaultdict(list)
    accesses_by_receiver = index.field_accesses_by_receiver
    for receiver in mro_ancestors:
        for attr_name, site in accesses_by_receiver.get(receiver, ()):
            if attr_name.startswith('__') and attr_name.endswith('__'): continue
            src_path, lineno, _scope, mode, owner_hint, _ld, recv = site
            if (handler := _MroAlertAccessHandler.__registry__.get(mode)) is not None:
                handler.record(attr_name=attr_name, src_path=src_path, lineno=lineno, owner_hint=owner_hint, recv=recv, mod_source_path=mod.source_path, file_class_fqns=file_class_fqns, mro_ancestors=mro_ancestors, writes_by_cls=writes_by_cls, reads_by_cls=reads_by_cls)
    own_attrs_by_cls: dict[str, set[str]] = {}
    for cls_rec in classes:
        own: set[str] = {m[0] for m in cls_rec.members}
        own.update((f[0] for f in cls_rec.dataclass_fields))
        own.update(writes_by_cls.get(cls_rec.fqn, ()))
        own_attrs_by_cls[cls_rec.fqn] = own
    alerts_by_cls: dict[str, list[_MroAlert]] = defaultdict(list)
    for cls_rec in classes:
        if not (checked := [read for read in reads_by_cls.get(cls_rec.fqn, ()) if read.form.checks_class(cls_rec, index)]) or (closed := _closed_mro(cls_rec, index, writes_by_cls)) is None: continue
        subclass_fqns = {sub.fqn for sub in index.all_subclasses(cls_rec.fqn)}
        seen_sites: set[tuple[str, int, str]] = set()
        for read in sorted(checked, key=lambda item: (item.src_path != mod.source_path, item.src_path, item.lineno, item.attr_name)):
            if (known := read.form.known_attrs(closed)) is None or read.attr_name in known or (read_site := (read.src_path, read.lineno, read.attr_name)) in seen_sites: continue
            seen_sites.add(read_site)
            defining_classes = tuple(sorted(((other.local_qualname, 'subclass' if other.fqn in subclass_fqns else 'sibling') for other in classes if other.fqn != cls_rec.fqn and read.attr_name in own_attrs_by_cls[other.fqn])))
            alerts_by_cls[cls_rec.fqn].append(_MroAlert(read, defining_classes))
    return alerts_by_cls
class FileContextQueryVerb(_FileTargetQueryVerb):
    verb_name = 'file-context'
    help_text = 'Pre-edit family context (MRO, siblings, repeated sibling methods, unrooted peers) for every class in a file'
    target_help = 'Python file path or dotted module name'
    @classmethod
    def execute_one(cls, index: RepositoryQueryIndex, target_name: str, args: argparse.Namespace) -> QueryResult:
        if (mod := index.find_module(target_name)) is None: return QueryResult.not_found('module/file', target_name, index.root)
        rel_file = index.relpath(mod.source_path)
        classes = sorted(mod.classes, key=lambda item: (item.start_line, item.fqn))
        mro_alerts_by_cls = _collect_file_mro_alerts(mod, classes, index)
        lines = [f'FILE CONTEXT {mod.import_name} ({rel_file}) — {len(classes)} class(es)']
        entries_payload: list[dict[str, object]] = []
        for cls_rec in classes:
            repo_ancs = [anc for anc in index.c3_mro(cls_rec.fqn)[1:] if anc in index.classes_by_fqn]
            mro_len = 1 + len(repo_ancs)
            primary_base = ''
            concrete_subs: list[QueryClassRecord] = []
            for anc_fqn in repo_ancs:
                if len((subs := [sub for sub in index.all_subclasses(anc_fqn) if not sub.is_abstract])) >= 2:
                    primary_base = anc_fqn
                    concrete_subs = subs
                    break
            if not primary_base and repo_ancs:
                primary_base = repo_ancs[0]
                concrete_subs = [sub for sub in index.all_subclasses(primary_base) if not sub.is_abstract]
            sibling_count = len(concrete_subs)
            repeated_methods: list[str] = []
            if primary_base and sibling_count >= 2:
                base_abstract: set[str] = set()
                base_declared: set[str] = set()
                for anc_fqn in index.c3_mro(primary_base):
                    if (anc_rec := index.classes_by_fqn.get(anc_fqn)) is None: continue
                    base_abstract.update((member[0] for member in anc_rec.members if member[5]))
                    base_declared.update((member[0] for member in anc_rec.members))
                by_method: dict[str, int] = defaultdict(int)
                for sub in concrete_subs:
                    for mname in _query_class_non_dunder_methods(sub): by_method[mname] += 1
                repeated_methods.extend((f"{mname} ({count}, {('abstract' if mname in base_abstract else 'override' if mname in base_declared else 'unhooked')})" for mname, count in sorted(by_method.items(), key=lambda kv: (-kv[1], kv[0])) if not count < 2))
            unrooted_peers: list[str] = []
            if (suffix := trailing_role_suffix(cls_rec.short_name)) and _query_class_is_unrooted_concrete(cls_rec, index) and (len((own_methods := _query_class_non_dunder_methods(cls_rec))) >= 2):
                unrooted_peers.extend((f"{other.local_qualname} ({', '.join(shared[:3])})" for other_fqn, other in sorted(index.classes_by_fqn.items()) if not (other_fqn == cls_rec.fqn or other.owner_module == cls_rec.owner_module or trailing_role_suffix(other.short_name) != suffix or (not _query_class_is_unrooted_concrete(other, index))) if len((shared := sorted(own_methods & _query_class_non_dunder_methods(other)))) >= 2))
            parts = [f"{cls_rec.local_qualname} ({rel_file}:{cls_rec.start_line}-{cls_rec.stop_line}): mro_len={mro_len} | bases=[{(', '.join(cls_rec.raw_bases) if cls_rec.raw_bases else 'object')}]"]
            if primary_base: parts.append(f'siblings={sibling_count} under {primary_base}')
            if repeated_methods: parts.append(f"repeated_sibling_methods=[{', '.join(repeated_methods[:6])}]")
            if unrooted_peers: parts.append(f"unrooted_peers=[{', '.join(unrooted_peers[:4])}]")
            lines.append('  ' + ' | '.join(parts))
            if (ordered_members := sorted(cls_rec.members, key=lambda m: (m[2], m[0]))):
                member_preview = ', '.join((f'{m[0]}:{m[2]}' for m in ordered_members[:16]))
                lines.append(f"    members ({len(ordered_members)}): {member_preview}{(f' (+{len(ordered_members) - 16} more)' if len(ordered_members) > 16 else '')}")
            cls_alerts = mro_alerts_by_cls.get(cls_rec.fqn, [])
            lines.extend((alert.line_text(index, mod.source_path) for alert in cls_alerts[:8]))
            entries_payload.append({'fqn': cls_rec.fqn, 'line': cls_rec.start_line, 'end_line': cls_rec.stop_line, 'mro_length': mro_len, 'direct_bases': list(cls_rec.raw_bases), 'primary_base': primary_base, 'sibling_count': sibling_count, 'repeated_sibling_methods': repeated_methods[:8], 'unrooted_peers': unrooted_peers[:4], 'mro_alerts': [alert.payload(index) for alert in cls_alerts], 'members': [{'name': m[0], 'kind': m[1], 'line': m[2], 'signature': m[3]} for m in ordered_members]})
        if (top_symbols := sorted((sym for sym in mod.symbols if not sym.declares(ClassDecl)), key=lambda s: (s.start_line, s.local_qualname))):
            lines.append(f'  top-level symbols ({len(top_symbols)}):')
            lines.extend((f'    {sym.local_qualname} [{sym.decl_kind}] ({rel_file}:{sym.start_line}-{sym.stop_line})  :: {sym.call_sig}' for sym in top_symbols[:30]))
            if len(top_symbols) > 30: lines.append(f'    ... +{len(top_symbols) - 30} more')
        return QueryResult.from_lines(lines, {'module': mod.import_name, 'file': rel_file, 'classes': entries_payload, 'top_level_symbols': [{'name': sym.local_qualname, 'fqn': sym.fqn, 'kind': sym.decl_kind, 'line': sym.start_line, 'end_line': sym.stop_line, 'signature': sym.call_sig} for sym in top_symbols]})
class DepsQueryVerb(UnscopedQueryVerb):
    verb_name = 'deps'
    help_text = 'Direct/transitive upstream and downstream module dependencies & cycles'
    unscoped_because = "One module's import edges: there is no list of sites for a path prefix to narrow."
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('target', help='Dotted module name or path')
        cls.add_root_argument(parser)
        parser.add_argument('--include-local', action='store_true', help='Include function-local imports in addition to top-level imports')
        parser.add_argument('--transitive', action='store_true', help='List full transitive upstream closure')
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        if not (mod := index.find_module(args.target)): return QueryResult.not_found('module', args.target, index.root, suggestions=index.suggest_modules(args.target))
        upstream, downstream = index.internal_graph(include_local=args.include_local)
        direct_up = upstream.get(mod.import_name, ())
        direct_down = downstream.get(mod.import_name, ())
        paths = index.shortest_internal_paths(mod.import_name, include_local=args.include_local)
        transitive_up = sorted((k for k in paths if k != mod.import_name))
        sccs = _tarjan_sccs(list(upstream.keys()), upstream)
        cycle_scc: tuple[str, ...] = ()
        for scc in sccs:
            if mod.import_name in scc and len(scc) > 1:
                cycle_scc = scc
                break
        rel_file = index.relpath(mod.source_path)
        lines = [f'MODULE {mod.import_name} ({rel_file})', f"  direct upstream ({len(direct_up)}): {(', '.join(direct_up) if direct_up else '(none)')}", f"  direct downstream ({len(direct_down)}): {(', '.join(direct_down[:20]) if direct_down else '(none)')}" + (f' (+{len(direct_down) - 20} more)' if len(direct_down) > 20 else ''), f'  transitive upstream: {len(transitive_up)} modules', f"  direct external roots ({len(mod.external_roots)}): {(', '.join(mod.external_roots) if mod.external_roots else '(none)')}"]
        cut_edges: tuple[ImportEdgeRecord, ...] = ()
        cycle_class_payload: dict[str, object] | None = None
        if cycle_scc:
            lines.append(f"  CYCLE SCC ({len(cycle_scc)} modules): {', '.join(cycle_scc)}")
            classification = SymbolDependencyGraph.from_query_index(index).classify_file_scc(cycle_scc)
            lines.append(f'  symbol-level cycle check: {classification.summary_line()}')
            cycle_class_payload = {'is_colocation_only': classification.is_colocation_only, 'semantic_symbol_sccs': [list(s) for s in classification.semantic_symbol_sccs]}
            scc_set = frozenset(cycle_scc)
            scc_adj = {m: frozenset(upstream.get(m, ())) for m in cycle_scc}
            scc_edge_imports_mut: dict[tuple[str, str], list[TopLevelImportEdge]] = defaultdict(list)
            scc_aliases: dict[str, frozenset[str]] = {}
            scc_markers: dict[str, frozenset[str]] = {}
            by_name = index.modules_by_name
            for m_name in cycle_scc:
                if (rec := by_name.get(m_name)) is None: continue
                if rec.type_aliases: scc_aliases[m_name] = frozenset(rec.type_aliases)
                if rec.marker_classes: scc_markers[m_name] = frozenset(rec.marker_classes)
                for target, imported_names, lineno, is_top_level in rec.import_edges:
                    if not args.include_local and (not is_top_level): continue
                    if target in scc_set and target != m_name: scc_edge_imports_mut[m_name, target].append(TopLevelImportEdge(target=target, lineno=lineno, members=imported_names, is_import_from=bool(imported_names)))
                    for imported_name in imported_names:
                        if '*' not in imported_name and (submod := f'{target}.{imported_name}') in scc_set and (submod != m_name):
                            scc_edge_imports_mut[m_name, submod].append(TopLevelImportEdge(target=submod, lineno=lineno, members=(imported_name,), is_import_from=True))
            if (cut_edges := rank_scc_cut_edges(scc_modules=cycle_scc, adj=scc_adj, edge_imports={pair: tuple(items) for pair, items in scc_edge_imports_mut.items()}, type_aliases_by_module=scc_aliases, marker_classes_by_module=scc_markers, limit=5)):
                lines.append(f'  cheapest cut edges ({len(cut_edges)}):')
                lines.extend((f'    {edge.format_prescription()}' for edge in cut_edges))
        else: lines.append('  cycle scc: acyclic')
        if args.transitive and transitive_up:
            lines.append('  transitive upstream paths:')
            lines.extend((f"    {' -> '.join(paths[target_mod])}" for target_mod in transitive_up))
        lines.append('')
        source_path = str(index.module_source_path(mod.import_name))
        if cycle_scc:
            lines.append(f'Next: {SliceQueryVerb.example_command(targets=(mod.import_name,), root_override=str(index.root), min_lines=40)}  |  {ExtractArguments.example_command(source=source_path, root=str(index.root))}')
        else:
            hints = [MoveCodemodVerb.example_command(source=source_path, root=str(index.root))]
            if Path(rel_file).parent.as_posix() != '.': hints.append(MovePackageCodemodVerb.example_command(source_dir=str(Path(source_path).parent), root=str(index.root)))
            lines.append('Next: ' + '  |  '.join(hints))
        return QueryResult.from_lines(lines, {'module': mod.import_name, 'file': rel_file, 'direct_upstream': list(direct_up), 'direct_downstream': list(direct_down), 'transitive_upstream': transitive_up, 'direct_external_roots': list(mod.external_roots), 'cycle_scc': list(cycle_scc), 'symbol_cycle_classification': cycle_class_payload, 'cheapest_cut_edges': [edge.to_json_dict() for edge in cut_edges]})
def _resolve_prefix_tokens(tokens: Sequence[str], stratum_graph: StratumGraph) -> tuple[tuple[str, ...], str]:
    prefixes: list[str] = []
    labels: list[str] = []
    by_name = {decl.name: decl for decl in stratum_graph.strata}
    for raw in tokens:
        if (cleaned := raw.strip().replace('/', '.').rstrip('.')).endswith('.py'): cleaned = cleaned[:-3]
        if cleaned in by_name:
            prefixes.extend(by_name[cleaned].modules)
            labels.append(cleaned)
        elif cleaned:
            prefixes.append(cleaned)
            labels.append(cleaned)
    return (tuple(dict.fromkeys(prefixes)), ', '.join(labels))
class ImportsQueryVerb(UnscopedQueryVerb):
    verb_name = 'imports'
    help_text = 'List direct or transitive import edges from one package/stratum to another'
    unscoped_because = 'Takes explicit --from and --to package/stratum selectors directly.'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--from', dest='from_specs', action='append', required=True, help='Source stratum name or module/package prefix (repeatable)')
        parser.add_argument('--to', dest='to_specs', action='append', required=True, help='Target stratum name or module/package prefix (repeatable)')
        parser.add_argument('--transitive', action='store_true', help='Find shortest transitive import paths instead of direct edges only')
        parser.add_argument('--include-local', action='store_true', help='Include function-local imports in addition to top-level imports')
        parser.add_argument('--limit', type=int, default=50, help='Maximum edges to print (default: 50)')
        cls.add_root_argument(parser)
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        from_prefixes, from_label = _resolve_prefix_tokens(args.from_specs, stratum_graph)
        to_prefixes, to_label = _resolve_prefix_tokens(args.to_specs, stratum_graph)
        upstream, _downstream = index.internal_graph(include_local=args.include_local)
        edges = compute_layer_import_edges(upstream, from_prefixes=from_prefixes, to_prefixes=to_prefixes, transitive=bool(args.transitive))
        mode = 'transitive' if args.transitive else 'direct'
        limit = max(int(args.limit), 1)
        lines = [f'imports ({mode}): {len(edges)} edge(s) from `{from_label}` -> `{to_label}`']
        lines.extend((f'  {edge.render_edge_line()}' for edge in edges[:limit]))
        if len(edges) > limit: lines.append(f'  ... ({len(edges) - limit} more; pass --limit to expand)')
        return QueryResult.from_lines(lines, {'mode': mode, 'from': from_label, 'to': to_label, 'count': len(edges), 'edges': [{'source': e.source_module, 'target': e.target_module, 'path': list(e.via_path)} for e in edges]})
class TaintQueryVerb(UnscopedQueryVerb):
    verb_name = 'taint'
    help_text = 'Rank the minimal bottleneck hub modules causing transitive taint between layers'
    unscoped_because = 'Computes transitive taint dominators between explicit --from and --to selectors.'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('--from', dest='from_specs', action='append', required=True, help='Tainted source stratum name or module/package prefix (repeatable)')
        parser.add_argument('--to', dest='to_specs', action='append', required=True, help='Forbidden target stratum name or module/package prefix (repeatable)')
        parser.add_argument('--top-hubs', type=int, default=5, help='Maximum bottleneck hubs to select in greedy hitting-set order (default: 5)')
        parser.add_argument('--include-local', action='store_true', help='Include function-local imports in addition to top-level imports')
        cls.add_root_argument(parser)
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        from_prefixes, from_label = _resolve_prefix_tokens(args.from_specs, stratum_graph)
        to_prefixes, to_label = _resolve_prefix_tokens(args.to_specs, stratum_graph)
        upstream, _downstream = index.internal_graph(include_local=args.include_local)
        report = compute_transitive_taint(upstream, from_prefixes=from_prefixes, to_prefixes=to_prefixes, from_label=from_label, to_label=to_label, top_hubs=max(int(args.top_hubs), 1))
        lines = [report.render_taint_summary()]
        lines.extend((f'  {hub.render_hub_line(rank)}' for rank, hub in enumerate(report.hubs, start=1)))
        return QueryResult.from_lines(lines, {'from': from_label, 'to': to_label, 'total_from_modules': report.total_from_modules, 'tainted_count': len(report.tainted_sources), 'tainted_sources': list(report.tainted_sources), 'hubs': [{'hub_module': h.hub_module, 'exclusive_clear_count': h.exclusive_clear_count, 'passing_source_count': h.passing_source_count, 'sample_tainted_sources': list(h.sample_tainted_sources), 'sample_targets': list(h.sample_targets)} for h in report.hubs]})
class CleanSiblingsQueryVerb(UnscopedQueryVerb):
    verb_name = 'clean-siblings'
    help_text = 'Find sibling modules in a package with 0 transitive dependencies on a forbidden layer'
    unscoped_because = 'Evaluates a single target package prefix against an --avoid layer selector.'
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('package', help='Package prefix or path to scan for clean sibling modules')
        parser.add_argument('--avoid', dest='avoid_specs', action='append', required=True, help='Forbidden stratum name or module/package prefix to avoid (repeatable)')
        parser.add_argument('--target-stratum', default='', help='Optional destination stratum label for display (e.g. L1_kernel)')
        parser.add_argument('--include-local', action='store_true', help='Include function-local imports in addition to top-level imports')
        cls.add_root_argument(parser)
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        pkg_prefixes, pkg_label = _resolve_prefix_tokens((args.package,), stratum_graph)
        avoid_prefixes, avoid_label = _resolve_prefix_tokens(args.avoid_specs, stratum_graph)
        upstream, _downstream = index.internal_graph(include_local=args.include_local)
        cluster = compute_clean_siblings(upstream, package_prefixes=pkg_prefixes, avoid_prefixes=avoid_prefixes, avoid_label=avoid_label, target_stratum=str(args.target_stratum or ''))
        lines = [cluster.render_clean_sibling_summary()]
        if cluster.clean_sibling_modules:
            lines.append('Clean modules (0 transitive edges):')
            lines.extend((f'  - {mod}' for mod in cluster.clean_sibling_modules))
            lines.append(f'Move hint: `{cluster.suggested_move_command()}`')
        if cluster.tainted_sibling_modules: lines.append(f'Tainted modules ({len(cluster.tainted_sibling_modules)}): ' + ', '.join(cluster.tainted_sibling_modules[:8]))
        return QueryResult.from_lines(lines, {'package': cluster.package_prefix, 'avoid': cluster.avoid_label, 'target_stratum': cluster.target_stratum, 'clean_modules': list(cluster.clean_sibling_modules), 'tainted_modules': list(cluster.tainted_sibling_modules), 'suggested_move_command': cluster.suggested_move_command()})
@dataclass(frozen=True)
class Slot:
    callee: str
    subject: str
    keyword: str
    def __str__(self): return f'{self.callee}({self.subject}, {self.keyword}=)'
@dataclass(frozen=True)
class SlotFeed:
    line: int
    facts: frozenset[str]
    def __str__(self): return f"{self.line}: {', '.join(sorted(self.facts))}"
@dataclass(frozen=True)
class ParallelFacts:
    file: str
    function: str
    slot: Slot
    feeds: tuple[SlotFeed, ...]
    @property
    def line(self): return self.feeds[0].line
    @property
    def summary(self): return f'{self.function}: {self.slot} fed by ' + ' | '.join(map(str, self.feeds))
def parallel_facts(file: str, tree: ast.Module) -> Iterator[ParallelFacts]:
    for function in ast_within(ast.walk(tree), FunctionDefinition):
        feeds: dict[Slot, list[SlotFeed]] = defaultdict(list)
        for call in _calls(_own_nodes(cast(ast.AST, function))):
            for subject in ast_within(call.args[:1], ast.Name):
                for callee in _spelled(call.func):
                    for keyword, value in CallKeywords.of(call.keywords).by_name.items():
                        if (facts := _facts(value)): feeds[Slot(callee, subject.id, keyword)].append(SlotFeed(call.lineno, facts))
        for slot, sites in feeds.items():
            if any((not first.facts & second.facts for first, second in combinations(sites, 2))): yield ParallelFacts(file, function.name, slot, tuple(sites))
def _facts(value: ast.expr) -> frozenset[str]:
    calls = tuple(_calls(ast.walk(value)))
    return frozenset({f'{access.attr}()' for call in calls if not (call.args or call.keywords) for access in ast_within((call.func,), ast.Attribute) if access.attr[:1].islower()} | {f'bool({held})' for call in calls if len(call.args) == 1 for function in ast_within((call.func,), ast.Name) if function.id == bool.__name__ for held in _spelled(call.args[0])})
def _calls(nodes: Iterable[object]) -> Iterator[ast.Call]: return (cast(ast.Call, call) for call in ast_within(nodes, ast.Call))
def _spelled(expression: ast.expr) -> Iterator[str]: return (reference.terminal_name for reference in filter(None, (LexicalValueReference.from_expression(expression),)))
def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        yield child
        if not any(ast_within((child,), NestedScope)): yield from _own_nodes(child)
class ParallelFactsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'parallel-facts'
    help_text = 'One keyword of one rebuilt object fed, in one function, by values reading disjoint facts: one fact kept in two stores'
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        findings = [finding for module in index.modules if cls.in_scope(args, (file := index.relpath(module.source_path))) for finding in parallel_facts(file, ast.parse(Path(module.source_path).read_text()))]
        return QueryResult.from_lines([cls.heading(index, args) + f': {len(findings)} slot(s) fed by two stores', *(f'  {finding.file}:{finding.line}  {finding.summary}' for finding in findings)], {'root': str(index.root), 'slots': [{'file': finding.file, 'function': finding.function, 'callee': finding.slot.callee, 'subject': finding.slot.subject, 'keyword': finding.slot.keyword, 'feeds': [{'line': feed.line, 'facts': sorted(feed.facts)} for feed in finding.feeds]} for finding in findings]})
class RepeatedMeasurementsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = 'repeated-measurements'
    help_text = 'Pure measurements (inference-mode forward passes) reached twice in one function on the same unchanged arguments, each with the measurement to memoize'
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        graph = MeasurementGraph(collect_functions(((index.relpath(module.source_path), module.import_name, ast.parse(Path(module.source_path).read_text())) for module in index.modules)))
        repeats = [repeat for repeat in repeated_measurements(graph) if cls.in_scope(args, repeat.file)]
        measurements = sorted((q for q, reached in graph.reaches.items() if reached == {q}))
        return QueryResult.from_lines([cls.heading(index, args) + f': {len(repeats)} repeat(s); {len(measurements)} measurement(s), {len(graph.reaches)} function(s) reaching one', *(f'  {repeat.file}:{repeat.second.line}  {repeat.summary}' for repeat in repeats), '  measurements: ' + (', '.join(measurements) or '(none)')], {'root': str(index.root), 'measurements': measurements, 'repeats': [{'file': repeat.file, 'function': repeat.function, 'arguments': repeat.argument, 'first': repeat.first.line, 'second': repeat.second.line, 'measurements': list(repeat.measurements)} for repeat in repeats]})
