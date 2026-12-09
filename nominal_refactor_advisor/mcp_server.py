"""Warm pure-stdlib JSON-RPC 2.0 stdio MCP server for `nra query` (`nra-mcp`).

Keeps `RepositoryQueryIndex` warm in memory per `(resolved_root, include_tests)`
and stat-validates cached modules via `RepositoryQueryIndex.is_stale()` so batch
structural queries (`mro`, `symbol`, `field`, `file-context`, `family-keys`,
`deps`, `external-deps`, `slice`, `producers`, `adoption-matrix`, `calls`)
return in milliseconds with zero cold Python boot.
"""

from __future__ import annotations

import json
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query import (
    QueryResult,
    RepositoryQueryIndex,
    execute_query_with_index,
    parse_query_argv,
    registered_query_verbs,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "nra-mcp"
SERVER_VERSION = "0.1.0"
NRA_QUERY_TOOL_NAME = "nra_query"

_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603

JsonRpcId = str | int | None


@dataclass(frozen=True)
class _JsonValueAdapter(ABC, metaclass=AutoRegisterMeta):
    """Single-boundary MRO decoder for foreign JSON builtin values."""

    __registry__: ClassVar[dict[type, type[_JsonValueAdapter]]]
    __registry_key__: ClassVar[str] = "adapts"
    adapts: ClassVar[type]
    value: object

    @classmethod
    def decode(cls, value: object) -> _JsonValueAdapter:
        registry = cls.__registry__
        for foreign in type(value).__mro__:
            adapter_cls = registry.get(foreign)
            if adapter_cls is not None:
                return adapter_cls(value)
        return _UnsupportedJsonAdapter(value)

    def as_optional_str(self, key: str, default: str = "") -> str:
        raise ValueError(f"Parameter {key!r} must be a string")

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        raise ValueError(f"Parameter {key!r} must be a boolean")

    def as_optional_int(self, key: str) -> int | None:
        raise ValueError(f"Parameter {key!r} must be an integer")

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        raise ValueError(f"Parameter {key!r} must be a string or list of strings")

    def as_mapping(self, label: str) -> Mapping[str, object]:
        raise ValueError(f"{label} must be an object")

    def as_optional_mapping(self, label: str) -> Mapping[str, object]:
        return self.as_mapping(label)

    def as_rpc_id(self) -> JsonRpcId:
        raise ValueError("JSON-RPC 'id' must be string, integer, or null")


@dataclass(frozen=True)
class _UnsupportedJsonAdapter(_JsonValueAdapter):
    adapts = object


@dataclass(frozen=True)
class _RpcIdJsonAdapter(_JsonValueAdapter):
    """Mixin for JSON scalar types that are valid JSON-RPC request IDs."""

    value: JsonRpcId

    def as_rpc_id(self) -> JsonRpcId:
        return self.value


@dataclass(frozen=True)
class _NoneJsonAdapter(_RpcIdJsonAdapter):
    adapts = type(None)
    value: None

    def as_optional_str(self, key: str, default: str = "") -> str:
        return default

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        return default

    def as_optional_int(self, key: str) -> int | None:
        return None

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        return ()

    def as_optional_mapping(self, label: str) -> Mapping[str, object]:
        return {}


@dataclass(frozen=True)
class _StrJsonAdapter(_RpcIdJsonAdapter):
    adapts = str
    value: str

    def as_optional_str(self, key: str, default: str = "") -> str:
        return self.value

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        stripped = self.value.strip()
        return (stripped,) if stripped else ()


@dataclass(frozen=True)
class _BoolJsonAdapter(_JsonValueAdapter):
    adapts = bool
    value: bool

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        return self.value


@dataclass(frozen=True)
class _IntJsonAdapter(_RpcIdJsonAdapter):
    adapts = int
    value: int

    def as_optional_int(self, key: str) -> int | None:
        return self.value


@dataclass(frozen=True)
class _IterableJsonAdapter(_JsonValueAdapter):
    value: Sequence[object]

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        out: list[str] = []
        for item in self.value:
            text = _JsonValueAdapter.decode(item).as_optional_str(f"{key}[]").strip()
            if text:
                out.append(text)
        return tuple(out)


@dataclass(frozen=True)
class _ListJsonAdapter(_IterableJsonAdapter):
    adapts = list


@dataclass(frozen=True)
class _TupleJsonAdapter(_IterableJsonAdapter):
    adapts = tuple


@dataclass(frozen=True)
class _DictJsonAdapter(_JsonValueAdapter):
    adapts = dict
    value: dict[str, object]

    def as_mapping(self, label: str) -> Mapping[str, object]:
        return self.value


class _McpOutputFormat(ABC, metaclass=AutoRegisterMeta):
    """Nominal output renderer for `nra_query` MCP tool responses."""

    __registry__: ClassVar[dict[str, type[_McpOutputFormat]]]
    __registry_key__: ClassVar[str] = "format_name"
    format_name: ClassVar[str]

    @classmethod
    def decode(cls, raw_name: str) -> type[_McpOutputFormat]:
        normalized = raw_name.strip().lower() or _TextOutputFormat.format_name
        chosen = cls.__registry__.get(normalized)
        if chosen is None:
            known = ", ".join(sorted(cls.__registry__))
            raise ValueError(f"Parameter 'format' must be one of: {known}")
        return chosen

    @classmethod
    @abstractmethod
    def render(cls, result: QueryResult) -> str: ...


class _TextOutputFormat(_McpOutputFormat):
    format_name = "text"

    @classmethod
    def render(cls, result: QueryResult) -> str:
        return result.text


class _JsonOutputFormat(_McpOutputFormat):
    format_name = "json"

    @classmethod
    def render(cls, result: QueryResult) -> str:
        return json.dumps(result.json_payload, indent=2, sort_keys=True)


@dataclass(frozen=True)
class _RpcRequest:
    id: JsonRpcId
    has_id: bool
    method: str
    params: Mapping[str, object]


@dataclass(frozen=True)
class _NraQueryToolArgs:
    verb: str
    targets: tuple[str, ...]
    root: str
    include_tests: bool
    source: bool
    receiver: str
    limit: int | None
    method: str
    in_subtrees: tuple[str, ...]
    in_loop: bool
    include_local: bool
    transitive: bool
    pkg: str
    min_lines: int | None
    full_sccs: bool
    min_overlap: int | None
    consumers: tuple[str, ...]
    capabilities: str
    consumer_bases: tuple[str, ...]
    consumer_entries: tuple[str, ...]
    hops: int | None
    output_format: type[_McpOutputFormat]

    def to_argv(self) -> list[str]:
        verbs = registered_query_verbs()
        verb_cls = verbs.get(self.verb)
        if verb_cls is None:
            known = ", ".join(sorted(verbs))
            raise ValueError(
                f"Unknown nra_query verb {self.verb!r}; expected one of: {known}"
            )
        argv = verb_cls.build_mcp_argv(targets=self.targets, root=self.root)
        if self.include_tests:
            argv.append("--include-tests")
        if self.source:
            argv.append("--source")
        if self.receiver:
            argv.extend(("--receiver", self.receiver))
        if self.limit is not None:
            argv.extend(("--limit", str(self.limit)))
        if self.method:
            argv.extend(("--method", self.method))
        for subtree in self.in_subtrees:
            argv.extend(("--in", subtree))
        if self.in_loop:
            argv.append("--in-loop")
        if self.include_local:
            argv.append("--include-local")
        if self.transitive:
            argv.append("--transitive")
        if self.pkg:
            argv.extend(("--pkg", self.pkg))
        if self.min_lines is not None:
            argv.extend(("--min-lines", str(self.min_lines)))
        if self.full_sccs:
            argv.append("--full-sccs")
        if self.min_overlap is not None:
            argv.extend(("--min-overlap", str(self.min_overlap)))
        for consumer in self.consumers:
            argv.extend(("--consumers", consumer))
        if self.capabilities:
            argv.extend(("--capabilities", self.capabilities))
        for base in self.consumer_bases:
            argv.extend(("--consumer-base", base))
        for entry in self.consumer_entries:
            argv.extend(("--consumer-entry", entry))
        if self.hops is not None:
            argv.extend(("--hops", str(self.hops)))
        return argv


def _optional_str(params: Mapping[str, object], key: str, default: str = "") -> str:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_str(key, default)


def _optional_bool(params: Mapping[str, object], key: str, default: bool = False) -> bool:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_bool(key, default)


def _optional_int(params: Mapping[str, object], key: str) -> int | None:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_int(key)


def _optional_str_tuple(params: Mapping[str, object], key: str) -> tuple[str, ...]:
    return _JsonValueAdapter.decode(params.get(key)).as_str_tuple(key)


def _decode_tool_args(raw: Mapping[str, object]) -> _NraQueryToolArgs:
    verb = _optional_str(raw, "verb").strip()
    if not verb:
        raise ValueError("Missing required parameter 'verb'")
    targets = _optional_str_tuple(raw, "targets")
    if not targets:
        single_target = _optional_str(raw, "target").strip()
        if single_target:
            targets = (single_target,)
    output_format = _McpOutputFormat.decode(_optional_str(raw, "format"))
    return _NraQueryToolArgs(
        verb=verb,
        targets=targets,
        root=_optional_str(raw, "root", ".").strip() or ".",
        include_tests=_optional_bool(raw, "include_tests", False),
        source=_optional_bool(raw, "source", False),
        receiver=_optional_str(raw, "receiver", "").strip(),
        limit=_optional_int(raw, "limit"),
        method=_optional_str(raw, "method", "").strip(),
        in_subtrees=_optional_str_tuple(raw, "in_subtrees"),
        in_loop=_optional_bool(raw, "in_loop", False),
        include_local=_optional_bool(raw, "include_local", False),
        transitive=_optional_bool(raw, "transitive", False),
        pkg=_optional_str(raw, "pkg", "").strip(),
        min_lines=_optional_int(raw, "min_lines"),
        full_sccs=_optional_bool(raw, "full_sccs", False),
        min_overlap=_optional_int(raw, "min_overlap"),
        consumers=_optional_str_tuple(raw, "consumers"),
        capabilities=_optional_str(raw, "capabilities", "").strip(),
        consumer_bases=_optional_str_tuple(raw, "consumer_bases"),
        consumer_entries=_optional_str_tuple(raw, "consumer_entries"),
        hops=_optional_int(raw, "hops"),
        output_format=output_format,
    )


def _decode_rpc_request(raw: object) -> _RpcRequest:
    envelope = _JsonValueAdapter.decode(raw).as_mapping("JSON-RPC message")
    has_id = "id" in envelope
    req_id = _JsonValueAdapter.decode(envelope.get("id")).as_rpc_id()
    method = _optional_str(envelope, "method")
    if not method:
        raise ValueError("JSON-RPC request missing string 'method'")
    params = _JsonValueAdapter.decode(envelope.get("params")).as_optional_mapping(
        "JSON-RPC 'params'"
    )
    return _RpcRequest(
        id=req_id,
        has_id=has_id,
        method=method,
        params=params,
    )


class _WarmQueryIndexCache:
    """In-memory cache of `RepositoryQueryIndex` instances auto-refreshed on file changes."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, bool], RepositoryQueryIndex] = {}

    def get(
        self,
        root: Path,
        *,
        include_tests: bool,
    ) -> tuple[RepositoryQueryIndex, bool]:
        resolved = root.resolve()
        key = (str(resolved), include_tests)
        cached = self._entries.get(key)
        if cached is not None and not cached.is_stale():
            return cached, True
        loaded = RepositoryQueryIndex.load(
            resolved,
            include_tests=include_tests,
            use_cache=True,
        )
        self._entries[key] = loaded
        return loaded, False


def _nra_query_tool_descriptor() -> dict[str, object]:
    verb_names = sorted(registered_query_verbs())
    format_names = sorted(_McpOutputFormat.__registry__)
    return {
        "name": NRA_QUERY_TOOL_NAME,
        "description": (
            "Warm in-memory static Python compiler query (`nra query`) with zero cold boot "
            "and zero runtime import tax. Supports batch targets on mro, symbol, field, "
            "file-context, and family-keys, plus receiver-typed symbol/field refs, external "
            "installed-package base member resolution, deps, external-deps, slice, producers, "
            "calls, and adoption-matrix."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "verb": {
                    "type": "string",
                    "enum": verb_names,
                    "description": "Query verb to execute.",
                },
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "One or more query targets (class names, Class.member, bare methods, "
                        "field names, file paths, or dotted module names)."
                    ),
                },
                "root": {
                    "type": "string",
                    "default": ".",
                    "description": "Repository root path to query.",
                },
                "source": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include exact source lines for `symbol`.",
                },
                "receiver": {
                    "type": "string",
                    "description": "Filter/classify `symbol` or `field` refs by receiver class/family.",
                },
                "include_tests": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include tests/ and test_*.py modules.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max sites/rows per section (0 = unlimited).",
                },
                "method": {
                    "type": "string",
                    "description": "Filter `mro` override table to one method/attribute name.",
                },
                "in_subtrees": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict `field`/`calls`/`producers` to relative subtree prefixes.",
                },
                "in_loop": {
                    "type": "boolean",
                    "default": False,
                    "description": "Only show loop accesses for `field`/`calls`.",
                },
                "include_local": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include function-local imports for `deps`/`external-deps`.",
                },
                "transitive": {
                    "type": "boolean",
                    "default": False,
                    "description": "Print full transitive upstream paths for `deps`.",
                },
                "pkg": {
                    "type": "string",
                    "description": "Third-party package root filter or reverse lookup for `external-deps`.",
                },
                "min_lines": {
                    "type": "integer",
                    "description": "Minimum SCC line count for `slice`.",
                },
                "full_sccs": {
                    "type": "boolean",
                    "default": False,
                    "description": "List every symbol in each SCC for `slice`.",
                },
                "min_overlap": {
                    "type": "integer",
                    "description": "Minimum intersecting member count for `family-keys`.",
                },
                "consumers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Consumer subtree prefixes for `adoption-matrix`.",
                },
                "capabilities": {
                    "type": "string",
                    "description": "Capability class name globs for `adoption-matrix`.",
                },
                "consumer_bases": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Consumer base classes for `adoption-matrix`.",
                },
                "consumer_entries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Consumer entry modules for `adoption-matrix`.",
                },
                "hops": {
                    "type": "integer",
                    "description": "Class-reference reach hops for `adoption-matrix`.",
                },
                "format": {
                    "type": "string",
                    "enum": format_names,
                    "default": _TextOutputFormat.format_name,
                    "description": "Render query output as compact text or JSON.",
                },
            },
            "required": ["verb"],
        },
    }


class _McpMethodHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of JSON-RPC 2.0 MCP method handlers."""

    __registry__: ClassVar[dict[str, type[_McpMethodHandler]]]
    __registry_key__: ClassVar[str] = "method_name"
    method_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object] | None: ...


class _InitializeMethodHandler(_McpMethodHandler):
    method_name = "initialize"

    @classmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        del server
        client_version = _optional_str(params, "protocolVersion", "")
        protocol_version = client_version or MCP_PROTOCOL_VERSION
        return {
            "protocolVersion": protocol_version,
            "capabilities": {"tools": {}},
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
            },
        }


class _InitializedNotificationHandler(_McpMethodHandler):
    method_name = "notifications/initialized"

    @classmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> None:
        del params, server
        return None


class _PingMethodHandler(_McpMethodHandler):
    method_name = "ping"

    @classmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        del params, server
        return {}


class _ToolsListMethodHandler(_McpMethodHandler):
    method_name = "tools/list"

    @classmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        del params, server
        return {"tools": [_nra_query_tool_descriptor()]}


class _ToolsCallMethodHandler(_McpMethodHandler):
    method_name = "tools/call"

    @classmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        tool_name = _optional_str(params, "name").strip()
        if tool_name != NRA_QUERY_TOOL_NAME:
            raise ValueError(
                f"Unknown tool {tool_name!r}; expected {NRA_QUERY_TOOL_NAME!r}"
            )
        arg_map = _JsonValueAdapter.decode(params.get("arguments")).as_optional_mapping(
            "Tool 'arguments'"
        )
        return server.execute_nra_query(arg_map)


class _StdioJsonRpcTransport:
    """Auto-detecting stdio JSON-RPC framing (newline-delimited JSON or Content-Length)."""

    def __init__(self, reader: BinaryIO, writer: BinaryIO) -> None:
        self._reader = reader
        self._writer = writer
        self._use_content_length = False

    def read_message(self) -> tuple[object, bool]:
        """Return `(decoded_json, eof)`."""

        while True:
            raw_line = self._reader.readline()
            if not raw_line:
                return None, True
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(b"{") or stripped.startswith(b"["):
                self._use_content_length = False
                return json.loads(stripped.decode("utf-8")), False

            headers: dict[str, str] = {}
            header_line = stripped
            while header_line:
                name, sep, val = header_line.decode("ascii", errors="replace").partition(":")
                if sep:
                    headers[name.strip().lower()] = val.strip()
                next_line = self._reader.readline()
                if not next_line:
                    return None, True
                header_line = next_line.strip()
            length_text = headers.get("content-length", "")
            if not length_text.isdigit():
                raise ValueError(f"Malformed Content-Length header: {length_text!r}")
            body = self._reader.read(int(length_text))
            if not body:
                return None, True
            self._use_content_length = True
            return json.loads(body.decode("utf-8")), False

    def write_message(self, payload: Mapping[str, object]) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if self._use_content_length:
            header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
            self._writer.write(header)
            self._writer.write(encoded)
        else:
            self._writer.write(encoded)
            self._writer.write(b"\n")
        self._writer.flush()


class NraMcpServer:
    """Warm stdio MCP server exposing `nra_query` over in-memory cached indexes."""

    def __init__(self) -> None:
        self._index_cache = _WarmQueryIndexCache()

    def execute_nra_query(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            tool_args = _decode_tool_args(raw_args)
            argv = tool_args.to_argv()
            verb_cls, parsed = parse_query_argv(argv)
            root_path = verb_cls.resolve_root(parsed)
            index, warm_hit = self._index_cache.get(
                root_path,
                include_tests=bool(parsed.include_tests),
            )
            result: QueryResult = execute_query_with_index(index, verb_cls, parsed)
        except ValueError as exc:
            return {
                "content": [{"type": "text", "text": f"nra_query error: {exc}"}],
                "isError": True,
            }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rendered = tool_args.output_format.render(result)
        return {
            "content": [{"type": "text", "text": rendered}],
            "isError": result.exit_code != 0,
            "_meta": {
                "warm_index_hit": warm_hit,
                "elapsed_ms": round(elapsed_ms, 2),
                "module_count": len(index.modules),
                "exit_code": result.exit_code,
            },
        }

    def dispatch_raw(self, raw_message: object) -> dict[str, object] | None:
        try:
            request = _decode_rpc_request(raw_message)
        except ValueError as exc:
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": _JSONRPC_INVALID_REQUEST, "message": str(exc)},
            }

        handler_cls = _McpMethodHandler.__registry__.get(request.method)
        if handler_cls is None:
            if not request.has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": request.id,
                "error": {
                    "code": _JSONRPC_METHOD_NOT_FOUND,
                    "message": f"Unknown MCP method: {request.method!r}",
                },
            }

        try:
            result = handler_cls.handle(request.params, self)
        except ValueError as exc:
            if not request.has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": request.id,
                "error": {"code": _JSONRPC_INVALID_PARAMS, "message": str(exc)},
            }
        except Exception as exc:
            if not request.has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": request.id,
                "error": {
                    "code": _JSONRPC_INTERNAL_ERROR,
                    "message": f"{type(exc).__name__}: {exc}",
                },
            }

        if not request.has_id or result is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": request.id,
            "result": result,
        }

    def serve_stdio(
        self,
        reader: BinaryIO | None = None,
        writer: BinaryIO | None = None,
    ) -> int:
        transport = _StdioJsonRpcTransport(
            reader or sys.stdin.buffer,
            writer or sys.stdout.buffer,
        )
        while True:
            try:
                raw_msg, is_eof = transport.read_message()
            except ValueError as exc:
                transport.write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": _JSONRPC_INVALID_REQUEST,
                            "message": str(exc),
                        },
                    }
                )
                continue
            if is_eof:
                return 0
            response = self.dispatch_raw(raw_msg)
            if response is not None:
                transport.write_message(response)


def main() -> int:
    """Entry point for the `nra-mcp` stdio MCP server."""

    return NraMcpServer().serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
