from __future__ import annotations
import contextlib
import gc
import io
import os
import sys
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.heavy_run_reservations import HeavyAuditLane, HostMemory
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.cli import main as run_nra_cli_main
from nominal_refactor_advisor.codemod_cli import _registered_codemod_verbs, run_codemod_argv
from nominal_refactor_advisor.mcp_transport import _as_mapping, _decode_rpc_request, _optional_bool, _optional_float, _optional_int, _optional_mapping_tuple, _optional_str, _optional_str_tuple, _StdioJsonRpcTransport
from nominal_refactor_advisor.query import execute_query_with_index, parse_query_argv, registered_query_verbs
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.exit_status import ExitStatus
from enum import Enum
MCP_PROTOCOL_VERSION = '2024-11-05'
SERVER_NAME = 'nra-mcp'
SERVER_VERSION = '0.3.0'
_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603

_MAX_INLINE_MCP_TEXT_CHARS = 12000


def _cap_inline_mcp_text(text: str) -> str:
    if len(text) <= _MAX_INLINE_MCP_TEXT_CHARS:
        return text
    lines = text.splitlines()
    budget = _MAX_INLINE_MCP_TEXT_CHARS - 320
    kept: list[str] = []
    used = 0
    body_lines = lines[:-2] if len(lines) > 2 else lines
    for line in body_lines:
        next_used = used + len(line) + 1
        if next_used > budget:
            break
        kept.append(line)
        used = next_used
    tail = lines[-2:] if len(lines) > 2 else []
    omitted = max(0, len(lines) - len(kept) - len(tail))
    kept.append(f'  ... [{omitted} lines omitted to stay inline (<12 KB); narrow with `in_subtrees`, `receiver`, or `limit`]')
    kept.extend(tail)
    return chr(10).join(kept)


def _render_query_result(result: QueryResult) -> str:
    return _cap_inline_mcp_text(result.text)


def _render_query_batch(items: Sequence[tuple[str, tuple[str, ...], QueryResult]]) -> str:
    joined = chr(10).join(
        [f"=== [{idx}] {verb} {(' '.join(targets) if targets else '.')} ==={chr(10)}{res.text}" for idx, (verb, targets, res) in enumerate(items, start=1)]
    )
    return _cap_inline_mcp_text(joined)


class _QueryOptionSpecKind(Enum):
    BOOL_QUERY_OPT = ('bool_query_opt', lambda self: {'type': 'boolean', 'default': False, 'description': self.description})
    FLOAT_QUERY_OPT = ('float_query_opt', lambda self: {'type': 'number', 'description': self.description})
    INT_QUERY_OPT = ('int_query_opt', lambda self: {'type': 'integer', 'description': self.description})
    STR_TUPLE_QUERY_OPT = ('str_tuple_query_opt', lambda self: {'type': 'array', 'items': {'type': 'string'}, 'description': self.description})
    def __init__(self, _key: str, _m_schema) -> None:
        self._m_schema = _m_schema
@dataclass(frozen=True)
class _QueryOptionSpecVariant(ABC):
    key: str
    flag: str
    description: str
    kind: _QueryOptionSpecKind
    def schema(self) -> dict[str, object]: return self.kind._m_schema(self)
    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        match self.kind:
            case _QueryOptionSpecKind.BOOL_QUERY_OPT:
                if _optional_bool(raw, self.key, False):
                    argv.append(self.flag)
            case _QueryOptionSpecKind.FLOAT_QUERY_OPT:
                if (val := _optional_float(raw, self.key)) is not None:
                    argv.extend((self.flag, str(val)))
            case _QueryOptionSpecKind.INT_QUERY_OPT:
                if (val := _optional_int(raw, self.key)) is not None:
                    argv.extend((self.flag, str(val)))
            case _QueryOptionSpecKind.STR_TUPLE_QUERY_OPT:
                for item in _optional_str_tuple(raw, self.key):
                    argv.extend((self.flag, item))
            case _:
                raise AssertionError(f"Unhandled {self.kind!r}")


@dataclass(frozen=True)
class _StrQueryOpt(ABC):
    key: str
    flag: str
    description: str
    enum: tuple[str, ...] = ()

    def schema(self) -> dict[str, object]:
        out: dict[str, object] = {'type': 'string', 'description': self.description}
        if self.enum:
            out['enum'] = list(self.enum)
        return out

    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        if (val := _optional_str(raw, self.key, '').strip()):
            argv.extend((self.flag, val))


_QUERY_OPTION_SPECS: tuple[_QueryOptionSpecVariant | _StrQueryOpt, ...] = (_QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='source', flag='--source', description='Include exact source lines for `symbol`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='all_sources', flag='--all-sources', description='Include exact source lines for the root AND every polymorphic override on `symbol`.'), _StrQueryOpt('receiver', '--receiver', 'Filter/classify `symbol` or `field` refs by receiver class/family.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='typed_only', flag='--typed-only', description='Show only statically typed receiver matches on `symbol` or `field`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='limit', flag='--limit', description='Max sites/rows per section (0 = unlimited).'), _StrQueryOpt('method', '--method', 'Filter `mro` override table to one method/attribute name.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='in_subtrees', flag='--in', description='Restrict `symbol`/`mro`/`field`/`family-keys`/`calls`/`producers`/`argv-builders` to relative subtree prefixes.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='in_loop', flag='--in-loop', description='Only show loop accesses for `field`/`calls`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='include_local', flag='--include-local', description='Include function-local imports for `deps`/`external-deps`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='transitive', flag='--transitive', description='Print full transitive upstream paths for `deps`.'), _StrQueryOpt('pkg', '--pkg', 'Third-party package root filter or reverse lookup for `external-deps`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_lines', flag='--min-lines', description='Minimum SCC line count for `slice`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='full_sccs', flag='--full-sccs', description='List every symbol in each SCC for `slice`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_overlap', flag='--min-overlap', description='Minimum intersecting member count for `family-keys`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='flags', flag='--flag', description='Required CLI `--flag` filters for `argv-builders`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_flags', flag='--min-flags', description='Minimum distinct CLI `--flags` required for `argv-builders`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='consumers', flag='--consumers', description='Consumer subtree prefixes for `adoption-matrix`.'), _StrQueryOpt('capabilities', '--capabilities', 'Capability class name globs for `adoption-matrix`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='consumer_bases', flag='--consumer-base', description='Consumer base classes for `adoption-matrix`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='consumer_entries', flag='--consumer-entry', description='Consumer entry modules for `adoption-matrix`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='hops', flag='--hops', description='Class-reference reach hops for `adoption-matrix`.'), _StrQueryOpt('to', '--to', 'Side-effect sink category (`disk`, `cuda`, `proc`, `net`, `all`) for `sinks`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='max_depth', flag='--max-depth', description='Max inter-procedural call hops for `sinks`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_ops', flag='--min-ops', description='Minimum shared non-plumbing call ops per motif pair for `parallel-paths`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.FLOAT_QUERY_OPT, key='min_similarity', flag='--min-similarity', description='Minimum IDF-cosine / containment motif score in [0, 1] for `parallel-paths`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_cluster', flag='--min-cluster', description='Minimum members per cluster for `parallel-paths`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='convergent_only', flag='--convergent-only', description='Show only convergent-caller / sibling-stage clusters for `parallel-paths`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='cross_module', flag='--cross-module', description='Track B of `parallel-paths`: join only motif copies living in different modules.'), _StrQueryOpt('kind', '--kind', 'Declaration kind for `shared-members`: member, field, method, or base.', enum=('member', 'field', 'method', 'base')), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_declarations', flag='--min-declarations', description='Minimum shared declarations per block for `shared-members`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='emit_chain', flag='--emit-chain', description='For `shared-members`: emit a ready-to-run JSON `steps` plan pipeable into `nra codemod chain --plan -`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.FLOAT_QUERY_OPT, key='unused_days', flag='--unused-days', description='Unused-day cutoff for `ghost-paths`.'), _StrQueryOpt('repo', '--repo', 'Repository name filter for `ghost-paths`.'), _StrQueryOpt('db', '--db', 'Telemetry SQLite path override for `ghost-paths`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='include_hit', flag='--include-hit', description='Include recently hit entrypoints in `ghost-paths`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_shared', flag='--min-shared', description='Minimum shared downstream callees for `superseded-entrypoints`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='git_commits', flag='--git-commits', description='Recent git commit window for `superseded-entrypoints`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_call_sites', flag='--min-call-sites', description='Minimum call sites for `bound-arguments`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.INT_QUERY_OPT, key='min_methods', flag='--min-methods', description='Minimum methods sharing a bound argument for `bound-arguments`.'), _StrQueryOpt('diff_base', '--diff-base', 'Git revision diff base for `affected` / `analysis`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='entry_points', flag='--entry-points', description='Entry-point module prefixes for `reachers`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='stop_at', flag='--stop-at', description='Stop-boundary modules for `closure`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.BOOL_QUERY_OPT, key='hubs', flag='--hubs', description='Show hub modules in `closure`.'), _QueryOptionSpecVariant(kind=_QueryOptionSpecKind.STR_TUPLE_QUERY_OPT, key='read_only_paths', flag='--read-only-path', description='Protect relative or absolute file/directory paths from emitted codemod plan mutations.'))

@dataclass(frozen=True)
class _NraQueryToolArgs:
    verb: str
    targets: tuple[str, ...]
    root: str
    flag_argv: tuple[str, ...]
    def to_argv(self) -> list[str]:
        if (verb_cls := (verbs := registered_query_verbs()).get(self.verb)) is None: raise ValueError(f"Unknown nra_query verb {self.verb!r}; expected one of: {', '.join(sorted(verbs))}")
        return [*verb_cls.build_mcp_argv(targets=self.targets, root=self.root), *self.flag_argv]



def _decode_query_args(raw: Mapping[str, object], *, default_root: str='.', default_include_tests: bool=False, default_format: str='', default_with_roots: tuple[str, ...]=()) -> _NraQueryToolArgs:
    if (unknown := sorted(set(raw) - _ALLOWED_QUERY_ITEM_KEYS)): raise ValueError(f"Unknown nra_query parameter(s): {', '.join(unknown)}. Accepted keys: {', '.join(sorted(_ALLOWED_QUERY_ITEM_KEYS))}")
    if not (verb := _optional_str(raw, 'verb').strip()): raise ValueError("Missing required parameter 'verb'")
    if not (targets := _optional_str_tuple(raw, 'targets')) and (single_target := _optional_str(raw, 'target').strip()): targets = (single_target,)
    argv: list[str] = []
    if _optional_bool(raw, 'include_tests', default_include_tests): argv.append('--include-tests')
    for spec in _QUERY_OPTION_SPECS: spec.decode_argv(raw, argv)
    for sibling_root in _optional_str_tuple(raw, 'with_roots') or default_with_roots: argv.extend(('--with', sibling_root))
    return _NraQueryToolArgs(verb=verb, targets=targets, root=_optional_str(raw, 'root', default_root).strip() or default_root, flag_argv=tuple(argv))

def _query_item_properties(verb_names: Sequence[str], format_names: Sequence[str]) -> dict[str, object]:
    props: dict[str, object] = {'verb': {'type': 'string', 'enum': list(verb_names), 'description': 'Query verb: leverage, mro, symbol, field, family-keys, file-context, deps, external-deps, slice, producers, calls, sinks, parallel-paths, argv-builders, adoption-matrix.'}, 'targets': {'type': 'array', 'items': {'type': 'string'}, 'description': 'One or more targets (class names, Class.member, bare methods, field names, file paths, or dotted module names).'}, 'root': {'type': 'string', 'default': '.', 'description': 'Repository root path to query.'}, 'include_tests': {'type': 'boolean', 'default': False, 'description': 'Include tests/ and test_*.py modules.'}}
    props.update({spec.key: spec.schema() for spec in _QUERY_OPTION_SPECS})
    props['with_roots'] = {'type': 'array', 'items': {'type': 'string'}, 'description': "Sibling repository roots: also report the named declarations' subclasses, constructions, keyword arguments and typed member calls inside each one."}
    props['format'] = {'type': 'string', 'enum': list(format_names), 'default': 'text', 'description': 'Render output as compact text or JSON.'}
    return props
_ALLOWED_QUERY_ITEM_KEYS: frozenset[str] = frozenset(_query_item_properties((), ())) | {'target'}
_ALLOWED_QUERY_BATCH_KEYS: frozenset[str] = frozenset({'root', 'include_tests', 'with_roots', 'format', 'queries'})

class _McpToolHandler(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_McpToolHandler]]]
    __registry_key__: ClassVar[str] = 'tool_name'
    command_prefix: ClassVar[tuple[str, ...]] = ('nra', 'mcp')
    tool_name: ClassVar[str]
    @classmethod
    @abstractmethod
    def descriptor(cls) -> dict[str, object]: ...
    @classmethod
    @abstractmethod
    def execute(cls, raw_args: Mapping[str, object], server: NraMcpServer) -> dict[str, object]: ...

class _NraQueryToolHandler(_McpToolHandler):
    tool_name = 'nra_query'
    @classmethod
    def descriptor(cls) -> dict[str, object]: return {'name': cls.tool_name, 'description': '[FAST LANE: <15ms warm, Turn-0 default BEFORE grep/rg/read_file — NOT heavy-audit] Indexed Python brain with zero import tax. Top verbs: `symbol` (def + callers + `--source` + member-read coverage), `mro` (bases/subclasses/overrides), `stale-members` (instant AttributeError finder), `shared-members` (duplicate blocks across classes), `file-context` (MRO alerts), `leverage`, `slice`, `sinks`, `parallel-paths`, `family-keys`, `deps`.', 'inputSchema': {'type': 'object', 'properties': _query_item_properties(sorted(registered_query_verbs()), ['text']), 'required': ['verb'], 'additionalProperties': False}}
    @classmethod
    def execute(cls, raw_args: Mapping[str, object], server: NraMcpServer) -> dict[str, object]: return server.execute_nra_query(raw_args)

class _NraCodemodToolHandler(_McpToolHandler):
    tool_name = 'nra_codemod'
    @classmethod
    def descriptor(cls) -> dict[str, object]: return {'name': cls.tool_name, 'description': "[FAST LANE: ~8s preflight, atomic refactor — NOT heavy-audit] Proof-checked repo-wide Python codemod (DRY-RUN by default; pass apply=true to write, zero TIME-3 shims). Groups: Carve & Move (extract, move, move-package, dissolve) | Mixins & Bases (extract-mixin, collapse-mixin, hoist-base, compose-bases) | Rename & Rewrite (rename-member, rename-param, replace-pattern). Example: verb='extract-mixin', args=['--members', 'a,b', '--from', 'A,B', '--to', 'mod.py:Mix'], root='.', apply=false, diff=true. Pass args=['--help'] for exact flags.", 'inputSchema': {'type': 'object', 'properties': {'verb': {'type': 'string', 'enum': sorted(_registered_codemod_verbs()), 'description': 'Codemod verb to simulate or apply.'}, 'args': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Verb-specific positional arguments and flags (exact `nra codemod <verb>` syntax).'}, 'root': {'type': 'string', 'default': '.', 'description': 'Repository root path to rewrite imports across.'}, 'roots': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional multiple repository roots (for cross-repo moves/extracts).'}, 'apply': {'type': 'boolean', 'default': False, 'description': 'Write proved edits to disk (default false = safe dry-run).'}, 'diff': {'type': 'boolean', 'default': False, 'description': 'Include unified diff of all created/modified/deleted files.'}, 'format': {'type': 'string', 'enum': ['text'], 'default': 'text', 'description': 'Emit compact text summary or structured JSON report.'}}, 'required': ['verb']}}
    @classmethod
    def execute(cls, raw_args: Mapping[str, object], server: NraMcpServer) -> dict[str, object]: return server.execute_nra_codemod(raw_args)

class _NraCheckToolHandler(_McpToolHandler):
    tool_name = 'nra_check'
    @classmethod
    def descriptor(cls) -> dict[str, object]: return {'name': cls.tool_name, 'description': '[HEAVY MERGE GATE — run before merge, NOT for Turn-0 lookup (use nra_query first)] Full-repo structural audit, `--diff-base origin/main --fail-on-new` gate, `--class-complete` / `--class ... --expect-zero`, or `--codemod-synthesize-plan`.', 'inputSchema': {'type': 'object', 'properties': {'paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Python files or packages to scan (default: repo root / cwd).'}, 'root': {'type': 'string', 'default': '.', 'description': 'Repository root working directory to run the check from.'}, 'diff_base': {'type': 'string', 'description': "Git ref for diff-gated audit (e.g. 'origin/main', 'HEAD')."}, 'fail_on_new': {'type': 'boolean', 'description': 'Exit non-zero if NEW findings appear (defaults true when diff_base is set).'}, 'class_complete': {'type': 'boolean', 'default': False, 'description': 'With diff_base, fail if any touched pattern class still has survivors in the package.'}, 'pattern_classes': {'type': 'array', 'items': {'type': 'string'}, 'description': "Filter scan/expect-zero to specific pattern IDs (e.g. ['P37', 'P24'])."}, 'expect_zero': {'type': 'boolean', 'default': False, 'description': 'Fail non-zero if any finding remains in the selected --class set.'}, 'raw_findings': {'type': 'boolean', 'default': False, 'description': 'Include all raw findings alongside semantic boundary groups.'}, 'with_roots': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional sibling repository roots to include via --with for cross-repo caller resolution.'}, 'synthesize_plan': {'type': 'boolean', 'default': False, 'description': 'Synthesize a proof-checked codemod plan directly from findings.'}, 'synthesize_class_plan': {'type': 'boolean', 'default': False, 'description': 'Synthesize a whole-class family codemod plan across touched hierarchies.'}, 'search_refactors': {'type': 'boolean', 'default': False, 'description': 'Run multi-move global refactor search (--search-refactors) to find highest-leverage sequences.'}, 'apply': {'type': 'boolean', 'default': False, 'description': 'Apply synthesized proved codemods to disk (requires synthesize_plan=true or synthesize_class_plan=true; default false = dry-run).'}, 'extra_args': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional extra raw `nra` CLI flags.'}, 'format': {'type': 'string', 'enum': ['text'], 'default': 'text', 'description': 'Render audit output as Markdown text or JSON.'}}}}
    @classmethod
    def execute(cls, raw_args: Mapping[str, object], server: NraMcpServer) -> dict[str, object]: return server.execute_nra_check(raw_args)

class _NraFixToolHandler(_McpToolHandler):
    tool_name = 'nra_fix'
    @classmethod
    def descriptor(cls) -> dict[str, object]: return {'name': cls.tool_name, 'description': 'Synthesize and optionally apply the proved 1-command global refactor for a specific NRA finding (`nra fix FILE:LINE [--apply]`) or the top multi-finding refactor frontier slice (`nra fix --frontier [--apply]`). Dry-run by default; set apply=true to rewrite all affected sites across the repo in one pass.', 'inputSchema': {'type': 'object', 'properties': {'frontier': {'type': 'boolean', 'default': False, 'description': 'When true, synthesize/apply the top multi-finding refactor frontier plan across root (`nra fix --frontier [--apply]`) instead of a single FILE:LINE target.'}, 'target': {'type': 'string', 'description': "FILE:LINE anchor from an NRA finding (e.g. 'pkg/mod.py:42')."}, 'root': {'type': 'string', 'default': '.', 'description': 'Repository root directory to run from.'}, 'apply': {'type': 'boolean', 'default': False, 'description': 'Apply the proved global refactor to disk (default false = preview).'}, 'pick': {'type': 'string', 'description': 'Optional JSON payload for --pick (owner/name/judgement for OWNER_PICK findings).'}, 'with_roots': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional sibling repository roots to include via --with.'}, 'format': {'type': 'string', 'enum': ['text'], 'default': 'text', 'description': 'Render output as text or JSON.'}}}}
    @classmethod
    def execute(cls, raw_args: Mapping[str, object], server: NraMcpServer) -> dict[str, object]: return server.execute_nra_fix(raw_args)

class _McpMethodHandler(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_McpMethodHandler]]]
    __registry_key__: ClassVar[str] = 'method_name'
    method_name: ClassVar[str]
    @classmethod
    @abstractmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None: ...

class _InitializeMethodHandler(_McpMethodHandler):
    method_name = 'initialize'
    @classmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None: return {'protocolVersion': _optional_str(params, 'protocolVersion', '') or MCP_PROTOCOL_VERSION, 'capabilities': {'tools': {}}, 'serverInfo': {'name': SERVER_NAME, 'version': SERVER_VERSION}}

class _InitializedNotificationHandler(_McpMethodHandler):
    method_name = 'notifications/initialized'
    @classmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None: return None

class _PingMethodHandler(_McpMethodHandler):
    method_name = 'ping'
    @classmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None: return {}

class _ToolsListMethodHandler(_McpMethodHandler):
    method_name = 'tools/list'
    @classmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None: return {'tools': [handler_cls.descriptor() for _name, handler_cls in sorted(_McpToolHandler.__registry__.items())]}

class _ToolsCallMethodHandler(_McpMethodHandler):
    method_name = 'tools/call'
    @classmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None:
        tool_name = _optional_str(params, 'name').strip()
        if (handler_cls := _McpToolHandler.__registry__.get(tool_name)) is None: raise ValueError(f"Unknown tool {tool_name!r}; expected one of: {', '.join(sorted(_McpToolHandler.__registry__))}")
        raw_arguments = params.get('arguments')
        arg_map = {} if raw_arguments is None else _as_mapping(raw_arguments, "Tool 'arguments'")
        record_ghost_hit(f'nra:mcp:{handler_cls.tool_name}', repo='NominalRefactorAdvisor')
        return handler_cls.execute(arg_map, server)

class NraMcpServer:
    def __init__(self) -> None:
        self.runtime = RuntimeRef.running()
        if not (package := ChildSearchPath.package_directory()).is_relative_to(self.runtime.root): raise RuntimeError(f'MCP worker imported {package} outside its pinned runtime {self.runtime.root}')
        self.runtime_metadata = {**asdict(self.runtime.manifest), 'root': str(self.runtime.root)}
        self._entries: OrderedDict[tuple[str, bool], RepositoryQueryIndex] = OrderedDict()
    def _run_one_query(self, tool_args: _NraQueryToolArgs) -> tuple[QueryResult, bool, int]:
        verb_cls, parsed = parse_query_argv(tool_args.to_argv())
        index, warm_hit = self.get(verb_cls.resolve_root(parsed), include_tests=bool(parsed.include_tests))
        return (execute_query_with_index(index, verb_cls, parsed, tuple((self.get(Path(sibling_root), include_tests=bool(parsed.include_tests))[0] for sibling_root in parsed.with_roots))), warm_hit, len(index.modules))
    def execute_nra_query(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            tool_args = _decode_query_args(raw_args)
            result, warm_hit, module_count = self._run_one_query(tool_args)
        except ValueError as exc: return {'content': [{'type': 'text', 'text': f'nra_query error: {exc}'}], 'isError': True}
        return {'content': [{'type': 'text', 'text': _render_query_result(result)}], 'isError': result.exit_code != 0, '_meta': {'warm_index_hit': warm_hit, 'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2), 'module_count': module_count, 'exit_code': result.exit_code}}
    def execute_nra_query_batch(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            if (unknown_top := sorted(set(raw_args) - _ALLOWED_QUERY_BATCH_KEYS)):
                raise ValueError(f"Unknown nra_query_batch parameter(s): {', '.join(unknown_top)}. Accepted keys: {', '.join(sorted(_ALLOWED_QUERY_BATCH_KEYS))}")
            default_root = _optional_str(raw_args, 'root', '.').strip() or '.'
            default_include_tests = _optional_bool(raw_args, 'include_tests', False)
            default_with_roots = _optional_str_tuple(raw_args, 'with_roots')
            if not (query_entries := _optional_mapping_tuple(raw_args, 'queries')): raise ValueError("Parameter 'queries' must contain at least one query object")
            items: list[tuple[str, tuple[str, ...], QueryResult]] = []
            warm_hits = 0
            for entry in query_entries:
                tool_args = _decode_query_args(entry, default_root=default_root, default_include_tests=default_include_tests, default_with_roots=default_with_roots)
                result, warm_hit, _mod_count = self._run_one_query(tool_args)
                if warm_hit: warm_hits += 1
                items.append((tool_args.verb, tool_args.targets, result))
        except ValueError as exc: return {'content': [{'type': 'text', 'text': f'nra_query_batch error: {exc}'}], 'isError': True}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        max_exit = max((res.exit_code for _v, _t, res in items), default=0)
        return {'content': [{'type': 'text', 'text': _render_query_batch(items)}], 'isError': max_exit != 0, '_meta': {'query_count': len(items), 'warm_index_hits': warm_hits, 'elapsed_ms': round(elapsed_ms, 2), 'exit_code': max_exit}}
    def execute_nra_codemod(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            if (verb := _optional_str(raw_args, 'verb').strip()) not in (known_verbs := _registered_codemod_verbs()):
                raise ValueError(f"Unknown nra_codemod verb {verb!r}; expected one of: {', '.join(sorted(known_verbs))}")
            extra_args = _optional_str_tuple(raw_args, 'args')
            roots = _optional_str_tuple(raw_args, 'roots')
            single_root = _optional_str(raw_args, 'root', '').strip()
            apply = _optional_bool(raw_args, 'apply', False)
            diff = _optional_bool(raw_args, 'diff', False)
        except ValueError as exc: return {'content': [{'type': 'text', 'text': f'nra_codemod error: {exc}'}], 'isError': True}
        argv: list[str] = [verb, *extra_args]
        if not ('--help' in extra_args or '-h' in extra_args):
            for root_item in roots: argv.extend(('--root', root_item))
            if not roots and single_root: argv.extend(('--root', single_root))
            if apply: argv.append('--apply')
            if diff: argv.append('--diff')
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        exit_code = 0
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            try: exit_code = run_codemod_argv(argv)
            except SystemExit as exc: exit_code = ExitStatus.of(exc)
        if apply and exit_code == 0: self.clear()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        return {'content': [{'type': 'text', 'text': (out_text if not err_text else f'{out_text}\n{err_text}' if out_text else err_text).strip() or '(no output)'}], 'isError': exit_code != 0, '_meta': {'verb': verb, 'applied': apply and exit_code == 0, 'elapsed_ms': round(elapsed_ms, 2), 'exit_code': exit_code}}
    def _run_cli_in_root(self, tool_label: str, root: str, argv: list[str], *, apply: bool, meta_extra: dict[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        if not (root_path := Path(root).resolve()).is_dir(): return {'content': [{'type': 'text', 'text': f'{tool_label} error: root directory does not exist: {root_path}'}], 'isError': True}
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        exit_code = 0
        prev_cwd = os.getcwd()
        prev_argv = sys.argv[:]
        try:
            os.chdir(root_path)
            sys.argv = argv
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                try: exit_code = run_nra_cli_main(hard_exit_on_deadline=False)
                except SystemExit as exc: exit_code = ExitStatus.of(exc)
        finally:
            os.chdir(prev_cwd)
            sys.argv = prev_argv
            if apply and exit_code == 0: self.clear()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        return {'content': [{'type': 'text', 'text': (out_text if not err_text else f'{out_text}\n{err_text}' if out_text else err_text).strip() or '(no output)'}], 'isError': exit_code != 0, '_meta': {**meta_extra, 'applied': apply and exit_code == 0, 'elapsed_ms': round(elapsed_ms, 2), 'exit_code': exit_code}}
    def execute_nra_check(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        try:
            paths = _optional_str_tuple(raw_args, 'paths')
            root = _optional_str(raw_args, 'root', '.').strip() or '.'
            diff_base = _optional_str(raw_args, 'diff_base', '').strip()
            fail_on_new = bool(diff_base) if raw_args.get('fail_on_new') is None else _optional_bool(raw_args, 'fail_on_new', False)
            class_complete = _optional_bool(raw_args, 'class_complete', False)
            pattern_classes = _optional_str_tuple(raw_args, 'pattern_classes')
            expect_zero = _optional_bool(raw_args, 'expect_zero', False)
            raw_findings = _optional_bool(raw_args, 'raw_findings', False)
            with_roots = _optional_str_tuple(raw_args, 'with_roots')
            synthesize_plan = _optional_bool(raw_args, 'synthesize_plan', False)
            synthesize_class_plan = _optional_bool(raw_args, 'synthesize_class_plan', False)
            search_refactors = _optional_bool(raw_args, 'search_refactors', False)
            apply = _optional_bool(raw_args, 'apply', False)
            extra_args = _optional_str_tuple(raw_args, 'extra_args')
            if apply and (not (synthesize_plan or synthesize_class_plan)): raise ValueError('apply=true requires synthesize_plan=true or synthesize_class_plan=true')
        except ValueError as exc: return {'content': [{'type': 'text', 'text': f'nra_check error: {exc}'}], 'isError': True}
        argv: list[str] = ['nra', *paths]
        if diff_base: argv.extend(('--diff-base', diff_base))
        if fail_on_new: argv.append('--fail-on-new')
        if class_complete: argv.append('--class-complete')
        if pattern_classes: argv.extend(('--class', ','.join(pattern_classes)))
        if expect_zero: argv.append('--expect-zero')
        if raw_findings: argv.append('--raw-findings')
        for extra_root in with_roots: argv.extend(('--with', extra_root))
        if synthesize_plan: argv.append('--codemod-synthesize-plan')
        if synthesize_class_plan: argv.append('--codemod-synthesize-class-plan')
        if search_refactors: argv.append('--search-refactors')
        if apply: argv.append('--codemod-apply')
        argv.extend(extra_args)
        return self._run_cli_in_root('nra_check', root, argv, apply=apply, meta_extra={'diff_base': diff_base})
    def execute_nra_fix(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        try:
            frontier = _optional_bool(raw_args, 'frontier', False)
            target = _optional_str(raw_args, 'target', '').strip()
            if frontier and target: raise ValueError('pass either target (FILE:LINE) or frontier=true, not both')
            if not frontier and (not target): raise ValueError('target (FILE:LINE) is required unless frontier=true')
            root = _optional_str(raw_args, 'root', '.').strip() or '.'
            apply = _optional_bool(raw_args, 'apply', False)
            pick = _optional_str(raw_args, 'pick', '').strip()
            if frontier and pick: raise ValueError('pick only applies to a single target (FILE:LINE), not frontier=true')
            with_roots = _optional_str_tuple(raw_args, 'with_roots')
        except ValueError as exc: return {'content': [{'type': 'text', 'text': f'nra_fix error: {exc}'}], 'isError': True}
        argv: list[str] = ['nra', 'fix', '--frontier'] if frontier else ['nra', 'fix', target]
        if apply: argv.append('--apply')
        if pick: argv.extend(('--pick', pick))
        for extra_root in with_roots: argv.extend(('--with', extra_root))
        return self._run_cli_in_root('nra_fix', root, argv, apply=apply, meta_extra={'frontier': frontier, 'target': target})
    def dispatch_raw(self, raw_message: object) -> dict[str, object] | None:
        try: request = _decode_rpc_request(raw_message)
        except ValueError as exc: return {'jsonrpc': '2.0', 'id': None, 'error': {'code': _JSONRPC_INVALID_REQUEST, 'message': str(exc)}}
        if (handler_cls := _McpMethodHandler.__registry__.get(request.method)) is None:
            return None if not request.has_id else {'jsonrpc': '2.0', 'id': request.id, 'error': {'code': _JSONRPC_METHOD_NOT_FOUND, 'message': f'Unknown MCP method: {request.method!r}'}}
        try: result = handler_cls.handle(request.params, self)
        except ValueError as exc: return None if not request.has_id else {'jsonrpc': '2.0', 'id': request.id, 'error': {'code': _JSONRPC_INVALID_PARAMS, 'message': str(exc)}}
        except Exception as exc: return None if not request.has_id else {'jsonrpc': '2.0', 'id': request.id, 'error': {'code': _JSONRPC_INTERNAL_ERROR, 'message': f'{type(exc).__name__}: {exc}'}}
        if not request.has_id or result is None: return None
        raw_meta = result.get('_meta')
        result['_meta'] = {**({} if raw_meta is None else _as_mapping(raw_meta, 'MCP result metadata')), 'nra_runtime': self.runtime_metadata}
        return {'jsonrpc': '2.0', 'id': request.id, 'result': result}
    def serve_stdio(self, reader: BinaryIO | None=None, writer: BinaryIO | None=None) -> int:
        transport = _StdioJsonRpcTransport(reader or sys.stdin.buffer, writer or sys.stdout.buffer)
        while True:
            try: raw_msg, is_eof = transport.read_message()
            except ValueError as exc:
                transport.write_message({'jsonrpc': '2.0', 'id': None, 'error': {'code': _JSONRPC_INVALID_REQUEST, 'message': str(exc)}})
                continue
            if is_eof: return 0
            if (response := self.dispatch_raw(raw_msg)) is not None: transport.write_message(response)
    max_entries: ClassVar[int] = 4
    def get(self, root: Path, *, include_tests: bool) -> tuple[RepositoryQueryIndex, bool]:
        resolved = root.resolve()
        if (cached := self._entries.get((key := (str(resolved), include_tests)))) is not None and (not cached.is_stale()):
            self._entries.move_to_end(key)
            return (cached, True)
        self._evict_under_pressure(keep_key=key)
        loaded = RepositoryQueryIndex.load(resolved, include_tests=include_tests, use_cache=True)
        self._entries[key] = loaded
        self._entries.move_to_end(key)
        evicted = False
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            evicted = True
        if evicted: gc.collect()
        return (loaded, False)
    def _evict_under_pressure(self, *, keep_key: tuple[str, bool]) -> None:
        if not self._entries: return
        try: spare_kib = HeavyAuditLane().budget_kib(HostMemory.read())
        except OSError: return
        if spare_kib > 0: return
        evicted = False
        for stale_key in [entry_key for entry_key in self._entries if entry_key != keep_key]:
            del self._entries[stale_key]
            evicted = True
        if evicted: gc.collect()
    def clear(self) -> None:
        if self._entries:
            self._entries.clear()
            gc.collect()

def main() -> int: return NraMcpServer().serve_stdio()
if __name__ == '__main__': raise SystemExit(main())
