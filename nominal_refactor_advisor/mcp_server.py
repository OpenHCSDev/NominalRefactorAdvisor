from __future__ import annotations
import gc
import sys
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_reservations import HeavyAuditLane, HostMemory
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.mcp_transport import _decode_rpc_request, _JsonValueAdapter, _optional_str, _StdioJsonRpcTransport
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from functools import partial
MCP_PROTOCOL_VERSION = '2024-11-05'
SERVER_NAME = 'nra-mcp'
SERVER_VERSION = '0.3.0'
_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603

class _McpOutputFormat(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_McpOutputFormat]]]
    __registry_key__: ClassVar[str] = 'format_name'
    format_name: ClassVar[str]
    @classmethod
    def decode(cls, raw_name: str) -> type[_McpOutputFormat]:
        if (chosen := cls.__registry__.get(raw_name.strip().lower() or _TextOutputFormat.format_name)) is None: raise ValueError(f"Parameter 'format' must be one of: {', '.join(sorted(cls.__registry__))}")
        return chosen
    @classmethod
    @abstractmethod
    def render(cls, result: QueryResult) -> str: ...
    @classmethod
    @abstractmethod
    def render_batch(cls, items: Sequence[tuple[str, tuple[str, ...], QueryResult]]) -> str: ...

class _TextOutputFormat(_McpOutputFormat):
    format_name = 'text'
    @classmethod
    def render(cls, result: QueryResult) -> str: return result.text
    @classmethod
    def render_batch(cls, items: Sequence[tuple[str, tuple[str, ...], QueryResult]]) -> str: return '\n\n'.join([f"=== [{idx}] {verb} {(' '.join(targets) if targets else '.')} ===\n{res.text}" for idx, (verb, targets, res) in enumerate(items, start=1)])

@dataclass(frozen=True)
class _QueryOptionSpec(ABC):
    key: str
    flag: str
    description: str
    _state: tuple[object, ...] = ()
    _fn_decode_argv: object = None
    _fn_schema: object = None
    def schema(self) -> dict[str, object]: return self._fn_schema(self)
    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None: return self._fn_decode_argv(self, raw, argv)

def __boolqueryopt_decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
    if _optional_bool(raw, self.key, False): argv.append(self.flag)
_BoolQueryOpt = partial(_QueryOptionSpec, _fn_decode_argv=__boolqueryopt_decode_argv, _fn_schema=lambda self: {'type': 'boolean', 'default': False, 'description': self.description})
def __strqueryopt_decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
    if (val := _optional_str(raw, self.key, '').strip()): argv.extend((self.flag, val))
def __strqueryopt_schema(self) -> dict[str, object]:
    out: dict[str, object] = {'type': 'string', 'description': self.description}
    if self._state[0]: out['enum'] = list(self._state[0])
    return out
def _StrQueryOpt(key, flag, description, enum: tuple[str, ...] = ()) -> _QueryOptionSpec: return _QueryOptionSpec(key=key, flag=flag, description=description, _state=(enum,), _fn_decode_argv=__strqueryopt_decode_argv, _fn_schema=__strqueryopt_schema)
def __intqueryopt_decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
    if (val := _JsonValueAdapter.decode(raw.get(self.key)).as_optional_int(self.key)) is not None: argv.extend((self.flag, str(val)))
_IntQueryOpt = partial(_QueryOptionSpec, _fn_decode_argv=__intqueryopt_decode_argv, _fn_schema=lambda self: {'type': 'integer', 'description': self.description})
def __floatqueryopt_decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
    if (val := _JsonValueAdapter.decode(raw.get(self.key)).as_optional_float(self.key)) is not None: argv.extend((self.flag, str(val)))
_FloatQueryOpt = partial(_QueryOptionSpec, _fn_decode_argv=__floatqueryopt_decode_argv, _fn_schema=lambda self: {'type': 'number', 'description': self.description})
def __strtuplequeryopt_decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
    for item in _optional_str_tuple(raw, self.key): argv.extend((self.flag, item))
_StrTupleQueryOpt = partial(_QueryOptionSpec, _fn_decode_argv=__strtuplequeryopt_decode_argv, _fn_schema=lambda self: {'type': 'array', 'items': {'type': 'string'}, 'description': self.description})
_QUERY_OPTION_SPECS: tuple[_QueryOptionSpec, ...] = (_BoolQueryOpt('source', '--source', 'Include exact source lines for `symbol`.'), _BoolQueryOpt('all_sources', '--all-sources', 'Include exact source lines for the root AND every polymorphic override on `symbol`.'), _StrQueryOpt('receiver', '--receiver', 'Filter/classify `symbol` or `field` refs by receiver class/family.'), _BoolQueryOpt('typed_only', '--typed-only', 'Show only statically typed receiver matches on `symbol` or `field`.'), _IntQueryOpt('limit', '--limit', 'Max sites/rows per section (0 = unlimited).'), _StrQueryOpt('method', '--method', 'Filter `mro` override table to one method/attribute name.'), _StrTupleQueryOpt('in_subtrees', '--in', 'Restrict `symbol`/`mro`/`field`/`family-keys`/`calls`/`producers`/`argv-builders` to relative subtree prefixes.'), _BoolQueryOpt('in_loop', '--in-loop', 'Only show loop accesses for `field`/`calls`.'), _BoolQueryOpt('include_local', '--include-local', 'Include function-local imports for `deps`/`external-deps`.'), _BoolQueryOpt('transitive', '--transitive', 'Print full transitive upstream paths for `deps`.'), _StrQueryOpt('pkg', '--pkg', 'Third-party package root filter or reverse lookup for `external-deps`.'), _IntQueryOpt('min_lines', '--min-lines', 'Minimum SCC line count for `slice`.'), _BoolQueryOpt('full_sccs', '--full-sccs', 'List every symbol in each SCC for `slice`.'), _IntQueryOpt('min_overlap', '--min-overlap', 'Minimum intersecting member count for `family-keys`.'), _StrTupleQueryOpt('flags', '--flag', 'Required CLI `--flag` filters for `argv-builders`.'), _IntQueryOpt('min_flags', '--min-flags', 'Minimum distinct CLI `--flags` required for `argv-builders`.'), _StrTupleQueryOpt('consumers', '--consumers', 'Consumer subtree prefixes for `adoption-matrix`.'), _StrQueryOpt('capabilities', '--capabilities', 'Capability class name globs for `adoption-matrix`.'), _StrTupleQueryOpt('consumer_bases', '--consumer-base', 'Consumer base classes for `adoption-matrix`.'), _StrTupleQueryOpt('consumer_entries', '--consumer-entry', 'Consumer entry modules for `adoption-matrix`.'), _IntQueryOpt('hops', '--hops', 'Class-reference reach hops for `adoption-matrix`.'), _StrQueryOpt('to', '--to', 'Side-effect sink category (`disk`, `cuda`, `proc`, `net`, `all`) for `sinks`.'), _IntQueryOpt('max_depth', '--max-depth', 'Max inter-procedural call hops for `sinks`.'), _IntQueryOpt('min_ops', '--min-ops', 'Minimum shared non-plumbing call ops per motif pair for `parallel-paths`.'), _FloatQueryOpt('min_similarity', '--min-similarity', 'Minimum IDF-cosine / containment motif score in [0, 1] for `parallel-paths`.'), _IntQueryOpt('min_cluster', '--min-cluster', 'Minimum members per cluster for `parallel-paths`.'), _BoolQueryOpt('convergent_only', '--convergent-only', 'Show only convergent-caller / sibling-stage clusters for `parallel-paths`.'), _BoolQueryOpt('cross_module', '--cross-module', 'Track B of `parallel-paths`: join only motif copies living in different modules.'), _StrQueryOpt('kind', '--kind', 'Declaration kind for `shared-members`: member, field, method, or base.', enum=('member', 'field', 'method', 'base')), _IntQueryOpt('min_declarations', '--min-declarations', 'Minimum shared declarations per block for `shared-members`.'), _BoolQueryOpt('emit_chain', '--emit-chain', 'For `shared-members`: emit a ready-to-run JSON `steps` plan pipeable into `nra codemod chain --skip-unproved --plan -`.'), _FloatQueryOpt('unused_days', '--unused-days', 'Unused-day cutoff for `ghost-paths`.'), _StrQueryOpt('repo', '--repo', 'Repository name filter for `ghost-paths`.'), _StrQueryOpt('db', '--db', 'Telemetry SQLite path override for `ghost-paths`.'), _BoolQueryOpt('include_hit', '--include-hit', 'Include recently hit entrypoints in `ghost-paths`.'), _IntQueryOpt('min_shared', '--min-shared', 'Minimum shared downstream callees for `superseded-entrypoints`.'), _IntQueryOpt('git_commits', '--git-commits', 'Recent git commit window for `superseded-entrypoints`.'), _IntQueryOpt('min_call_sites', '--min-call-sites', 'Minimum call sites for `bound-arguments`.'), _IntQueryOpt('min_methods', '--min-methods', 'Minimum methods sharing a bound argument for `bound-arguments`.'), _StrQueryOpt('diff_base', '--diff-base', 'Git revision diff base for `affected` / `analysis`.'), _StrTupleQueryOpt('entry_points', '--entry-points', 'Entry-point module prefixes for `reachers`.'), _StrTupleQueryOpt('stop_at', '--stop-at', 'Stop-boundary modules for `closure`.'), _BoolQueryOpt('hubs', '--hubs', 'Show hub modules in `closure`.'))

def _optional_bool(params: Mapping[str, object], key: str, default: bool=False) -> bool: return _JsonValueAdapter.decode(params.get(key)).as_optional_bool(key, default)

def _optional_str_tuple(params: Mapping[str, object], key: str) -> tuple[str, ...]: return _JsonValueAdapter.decode(params.get(key)).as_str_tuple(key)

def _query_item_properties(verb_names: Sequence[str], format_names: Sequence[str]) -> dict[str, object]:
    props: dict[str, object] = {'verb': {'type': 'string', 'enum': list(verb_names), 'description': 'Query verb: leverage, mro, symbol, field, family-keys, file-context, deps, external-deps, slice, producers, calls, sinks, parallel-paths, argv-builders, adoption-matrix.'}, 'targets': {'type': 'array', 'items': {'type': 'string'}, 'description': 'One or more targets (class names, Class.member, bare methods, field names, file paths, or dotted module names).'}, 'root': {'type': 'string', 'default': '.', 'description': 'Repository root path to query.'}, 'include_tests': {'type': 'boolean', 'default': False, 'description': 'Include tests/ and test_*.py modules.'}}
    props.update({spec.key: spec.schema() for spec in _QUERY_OPTION_SPECS})
    props['with_roots'] = {'type': 'array', 'items': {'type': 'string'}, 'description': "Sibling repository roots: also report the named declarations' subclasses, constructions, keyword arguments and typed member calls inside each one."}
    props['format'] = {'type': 'string', 'enum': list(format_names), 'default': _TextOutputFormat.format_name, 'description': 'Render output as compact text or JSON.'}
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

class _McpMethodHandler(ABC, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[_McpMethodHandler]]]
    __registry_key__: ClassVar[str] = 'method_name'
    method_name: ClassVar[str]
    @classmethod
    @abstractmethod
    def handle(cls, params: Mapping[str, object], server: NraMcpServer) -> dict[str, object] | None: ...

class NraMcpServer:
    def __init__(self) -> None:
        self.runtime = RuntimeRef.running()
        if not (package := ChildSearchPath.package_directory()).is_relative_to(self.runtime.root): raise RuntimeError(f'MCP worker imported {package} outside its pinned runtime {self.runtime.root}')
        self.runtime_metadata = {**asdict(self.runtime.manifest), 'root': str(self.runtime.root)}
        self._entries: OrderedDict[tuple[str, bool], RepositoryQueryIndex] = OrderedDict()
    def dispatch_raw(self, raw_message: object) -> dict[str, object] | None:
        try: request = _decode_rpc_request(raw_message)
        except ValueError as exc: return {'jsonrpc': '2.0', 'id': None, 'error': {'code': _JSONRPC_INVALID_REQUEST, 'message': str(exc)}}
        if (handler_cls := _McpMethodHandler.__registry__.get(request.method)) is None:
            return None if not request.has_id else {'jsonrpc': '2.0', 'id': request.id, 'error': {'code': _JSONRPC_METHOD_NOT_FOUND, 'message': f'Unknown MCP method: {request.method!r}'}}
        try: result = handler_cls.handle(request.params, self)
        except ValueError as exc: return None if not request.has_id else {'jsonrpc': '2.0', 'id': request.id, 'error': {'code': _JSONRPC_INVALID_PARAMS, 'message': str(exc)}}
        except Exception as exc: return None if not request.has_id else {'jsonrpc': '2.0', 'id': request.id, 'error': {'code': _JSONRPC_INTERNAL_ERROR, 'message': f'{type(exc).__name__}: {exc}'}}
        if not request.has_id or result is None: return None
        result['_meta'] = {**_JsonValueAdapter.decode(result.get('_meta', {})).as_mapping('MCP result metadata'), 'nra_runtime': self.runtime_metadata}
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
