"""Warm pure-stdlib JSON-RPC 2.0 stdio MCP server for NRA (`nra-mcp`).

Exposes four cohesive, low-cognitive-load tools on the same shelf as `read_file`
and `edit_file` covering the complete inspect -> edit -> verify/refactor loop:
- `nra_query`: warm single/batch static compiler query (<15ms, zero import tax)
- `nra_query_batch`: heterogeneous multi-verb query batch in ONE warm round-trip
- `nra_codemod`: proof-checked repo-wide structural surgery (dry-run by default)
- `nra_check`: warm --diff-base / --class-complete / --class --expect-zero /
  --raw-findings / --codemod-synthesize-plan verification & auto-refactor gate
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.cli import main as run_nra_cli_main
from nominal_refactor_advisor.codemod_cli import (
    _registered_codemod_verbs,
    run_codemod_argv,
)
from nominal_refactor_advisor.query import (
    execute_query_with_index,
    parse_query_argv,
    registered_query_verbs,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import ForeignValueAdapter

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "nra-mcp"
SERVER_VERSION = "0.3.0"

_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603

JsonRpcId = str | int | None


@dataclass(frozen=True)
class _JsonValueAdapter(ForeignValueAdapter):
    """Single-boundary MRO decoder for foreign JSON builtin values."""

    __registry__: ClassVar[dict[type, type[_JsonValueAdapter]]]
    __registry_key__: ClassVar[str] = "adapts"

    @classmethod
    def decode(cls, value: object) -> _JsonValueAdapter:
        return cls.decode_with_fallback(value, cls.__registry__, _UnsupportedJsonAdapter)

    def as_optional_str(self, key: str, default: str = "") -> str:
        raise ValueError(f"Parameter {key!r} must be a string")

    def as_optional_bool(self, key: str, default: bool = False) -> bool:
        raise ValueError(f"Parameter {key!r} must be a boolean")

    def as_optional_int(self, key: str) -> int | None:
        raise ValueError(f"Parameter {key!r} must be an integer")

    def as_optional_float(self, key: str) -> float | None:
        raise ValueError(f"Parameter {key!r} must be a number")

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        raise ValueError(f"Parameter {key!r} must be a string or list of strings")

    def as_mapping(self, label: str) -> Mapping[str, object]:
        raise ValueError(f"{label} must be an object")

    def as_optional_mapping(self, label: str) -> Mapping[str, object]:
        return self.as_mapping(label)

    def as_mapping_tuple(self, key: str) -> tuple[Mapping[str, object], ...]:
        raise ValueError(f"Parameter {key!r} must be a list of objects")

    def as_rpc_id(self) -> JsonRpcId:
        raise ValueError("JSON-RPC 'id' must be string, integer, or null")

    def as_exit_code(self) -> int:
        return 1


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

    def as_optional_float(self, key: str) -> float | None:
        return None

    def as_str_tuple(self, key: str) -> tuple[str, ...]:
        return ()

    def as_optional_mapping(self, label: str) -> Mapping[str, object]:
        return {}

    def as_mapping_tuple(self, key: str) -> tuple[Mapping[str, object], ...]:
        return ()

    def as_exit_code(self) -> int:
        return 0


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

    def as_optional_float(self, key: str) -> float | None:
        return float(self.value)

    def as_exit_code(self) -> int:
        return self.value


@dataclass(frozen=True)
class _FloatJsonAdapter(_JsonValueAdapter):
    adapts = float
    value: float

    def as_optional_float(self, key: str) -> float | None:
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

    def as_mapping_tuple(self, key: str) -> tuple[Mapping[str, object], ...]:
        return tuple(
            _JsonValueAdapter.decode(item).as_mapping(f"{key}[{idx}]")
            for idx, item in enumerate(self.value)
        )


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
    """Nominal output renderer for `nra_query` / `nra_query_batch` MCP tool responses."""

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

    @classmethod
    def codemod_cli_flags(cls) -> tuple[str, ...]:
        return ()

    @classmethod
    @abstractmethod
    def render_batch(
        cls,
        items: Sequence[tuple[str, tuple[str, ...], QueryResult]],
    ) -> str: ...


class _TextOutputFormat(_McpOutputFormat):
    format_name = "text"

    @classmethod
    def render(cls, result: QueryResult) -> str:
        return result.text

    @classmethod
    def render_batch(
        cls,
        items: Sequence[tuple[str, tuple[str, ...], QueryResult]],
    ) -> str:
        blocks: list[str] = []
        for idx, (verb, targets, res) in enumerate(items, start=1):
            target_label = " ".join(targets) if targets else "."
            blocks.append(f"=== [{idx}] {verb} {target_label} ===\n{res.text}")
        return "\n\n".join(blocks)


class _JsonOutputFormat(_McpOutputFormat):
    format_name = "json"

    @classmethod
    def codemod_cli_flags(cls) -> tuple[str, ...]:
        return ("--json",)

    @classmethod
    def render(cls, result: QueryResult) -> str:
        return json.dumps(result.json_payload, indent=2, sort_keys=True)

    @classmethod
    def render_batch(
        cls,
        items: Sequence[tuple[str, tuple[str, ...], QueryResult]],
    ) -> str:
        payload = {
            "results": [
                {
                    "verb": verb,
                    "targets": list(targets),
                    "exit_code": res.exit_code,
                    "result": res.json_payload,
                }
                for verb, targets, res in items
            ]
        }
        return json.dumps(payload, indent=2, sort_keys=True)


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
    all_sources: bool
    receiver: str
    typed_only: bool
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
    flags: tuple[str, ...]
    min_flags: int | None
    consumers: tuple[str, ...]
    capabilities: str
    consumer_bases: tuple[str, ...]
    consumer_entries: tuple[str, ...]
    hops: int | None
    to: str
    max_depth: int | None
    min_ops: int | None
    min_similarity: float | None
    min_cluster: int | None
    convergent_only: bool
    cross_module: bool
    with_roots: tuple[str, ...]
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
        if self.all_sources:
            argv.append("--all-sources")
        if self.receiver:
            argv.extend(("--receiver", self.receiver))
        if self.typed_only:
            argv.append("--typed-only")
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
        for flag in self.flags:
            argv.extend(("--flag", flag))
        if self.min_flags is not None:
            argv.extend(("--min-flags", str(self.min_flags)))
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
        if self.to:
            argv.extend(("--to", self.to))
        if self.max_depth is not None:
            argv.extend(("--max-depth", str(self.max_depth)))
        if self.min_ops is not None:
            argv.extend(("--min-ops", str(self.min_ops)))
        if self.min_similarity is not None:
            argv.extend(("--min-similarity", str(self.min_similarity)))
        if self.min_cluster is not None:
            argv.extend(("--min-cluster", str(self.min_cluster)))
        if self.convergent_only:
            argv.append("--convergent-only")
        if self.cross_module:
            argv.append("--cross-module")
        for sibling_root in self.with_roots:
            argv.extend(("--with", sibling_root))
        return argv


def _optional_str(params: Mapping[str, object], key: str, default: str = "") -> str:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_str(key, default)


def _optional_bool(params: Mapping[str, object], key: str, default: bool = False) -> bool:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_bool(key, default)


def _optional_int(params: Mapping[str, object], key: str) -> int | None:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_int(key)


def _optional_float(params: Mapping[str, object], key: str) -> float | None:
    return _JsonValueAdapter.decode(params.get(key)).as_optional_float(key)


def _optional_str_tuple(params: Mapping[str, object], key: str) -> tuple[str, ...]:
    return _JsonValueAdapter.decode(params.get(key)).as_str_tuple(key)


def _decode_query_args(
    raw: Mapping[str, object],
    *,
    default_root: str = ".",
    default_include_tests: bool = False,
    default_format: str = "",
) -> _NraQueryToolArgs:
    verb = _optional_str(raw, "verb").strip()
    if not verb:
        raise ValueError("Missing required parameter 'verb'")
    targets = _optional_str_tuple(raw, "targets")
    if not targets:
        single_target = _optional_str(raw, "target").strip()
        if single_target:
            targets = (single_target,)
    output_format = _McpOutputFormat.decode(_optional_str(raw, "format", default_format))
    return _NraQueryToolArgs(
        verb=verb,
        targets=targets,
        root=_optional_str(raw, "root", default_root).strip() or default_root,
        include_tests=_optional_bool(raw, "include_tests", default_include_tests),
        source=_optional_bool(raw, "source", False),
        all_sources=_optional_bool(raw, "all_sources", False),
        receiver=_optional_str(raw, "receiver", "").strip(),
        typed_only=_optional_bool(raw, "typed_only", False),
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
        flags=_optional_str_tuple(raw, "flags"),
        min_flags=_optional_int(raw, "min_flags"),
        consumers=_optional_str_tuple(raw, "consumers"),
        capabilities=_optional_str(raw, "capabilities", "").strip(),
        consumer_bases=_optional_str_tuple(raw, "consumer_bases"),
        consumer_entries=_optional_str_tuple(raw, "consumer_entries"),
        hops=_optional_int(raw, "hops"),
        to=_optional_str(raw, "to", "").strip(),
        max_depth=_optional_int(raw, "max_depth"),
        min_ops=_optional_int(raw, "min_ops"),
        min_similarity=_optional_float(raw, "min_similarity"),
        min_cluster=_optional_int(raw, "min_cluster"),
        convergent_only=_optional_bool(raw, "convergent_only", False),
        cross_module=_optional_bool(raw, "cross_module", False),
        with_roots=_optional_str_tuple(raw, "with_roots"),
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

    def clear(self) -> None:
        self._entries.clear()


def _query_item_properties(
    verb_names: Sequence[str],
    format_names: Sequence[str],
) -> dict[str, object]:
    return {
        "verb": {
            "type": "string",
            "enum": list(verb_names),
            "description": (
                "Query verb: leverage, mro, symbol, field, family-keys, file-context, "
                "deps, external-deps, slice, producers, calls, sinks, parallel-paths, "
                "argv-builders, adoption-matrix."
            ),
        },
        "targets": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "One or more targets (class names, Class.member, bare methods, "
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
        "all_sources": {
            "type": "boolean",
            "default": False,
            "description": "Include exact source lines for the root AND every polymorphic override on `symbol`.",
        },
        "receiver": {
            "type": "string",
            "description": "Filter/classify `symbol` or `field` refs by receiver class/family.",
        },
        "typed_only": {
            "type": "boolean",
            "default": False,
            "description": "Show only statically typed receiver matches on `symbol` or `field`.",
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
            "description": (
                "Restrict `symbol`/`mro`/`field`/`family-keys`/`calls`/`producers`/"
                "`argv-builders` to relative subtree prefixes."
            ),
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
        "flags": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Required CLI `--flag` filters for `argv-builders`.",
        },
        "min_flags": {
            "type": "integer",
            "description": "Minimum distinct CLI `--flags` required for `argv-builders`.",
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
        "to": {
            "type": "string",
            "description": "Side-effect sink category (`disk`, `cuda`, `proc`, `net`, `all`) for `sinks`.",
        },
        "max_depth": {
            "type": "integer",
            "description": "Max inter-procedural call hops for `sinks`.",
        },
        "min_ops": {
            "type": "integer",
            "description": "Minimum shared non-plumbing call ops per motif pair for `parallel-paths`.",
        },
        "min_similarity": {
            "type": "number",
            "description": "Minimum IDF-cosine / containment motif score in [0, 1] for `parallel-paths`.",
        },
        "min_cluster": {
            "type": "integer",
            "description": "Minimum members per cluster for `parallel-paths`.",
        },
        "convergent_only": {
            "type": "boolean",
            "default": False,
            "description": "Show only convergent-caller / sibling-stage clusters for `parallel-paths`.",
        },
        "cross_module": {
            "type": "boolean",
            "default": False,
            "description": "Track B of `parallel-paths`: join only motif copies living in different modules.",
        },
        "with_roots": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Sibling repository roots: also report the named declarations' subclasses, "
                "constructions, keyword arguments and typed member calls inside each one."
            ),
        },
        "format": {
            "type": "string",
            "enum": list(format_names),
            "default": _TextOutputFormat.format_name,
            "description": "Render output as compact text or JSON.",
        },
    }


class _McpToolHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of tools exposed by `nra-mcp`."""

    __registry__: ClassVar[dict[str, type[_McpToolHandler]]]
    __registry_key__: ClassVar[str] = "tool_name"
    tool_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def descriptor(cls) -> dict[str, object]: ...

    @classmethod
    @abstractmethod
    def execute(
        cls,
        raw_args: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]: ...


class _NraQueryToolHandler(_McpToolHandler):
    tool_name = "nra_query"

    @classmethod
    def descriptor(cls) -> dict[str, object]:
        verb_names = sorted(registered_query_verbs())
        format_names = sorted(_McpOutputFormat.__registry__)
        return {
            "name": cls.tool_name,
            "description": (
                "Fast warm static Python query (<15ms, zero import tax). Use BEFORE "
                "read_file/grep to run `leverage` (1-shot blast-radius levers), `mro`, "
                "`symbol` (polymorphic + `--all-sources`), `sinks` (inter-procedural "
                "in-loop vs outside-loop disk/cuda/proc/net chains), `parallel-paths` "
                "(unrooted contracts + convergent motif clusters), `adoption-matrix`, "
                "`family-keys`, `argv-builders`, `file-context` (with MRO alerts), "
                "`deps`, `external-deps`, and `slice`."
            ),
            "inputSchema": {
                "type": "object",
                "properties": _query_item_properties(verb_names, format_names),
                "required": ["verb"],
            },
        }

    @classmethod
    def execute(
        cls,
        raw_args: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        return server.execute_nra_query(raw_args)


class _NraQueryBatchToolHandler(_McpToolHandler):
    tool_name = "nra_query_batch"

    @classmethod
    def descriptor(cls) -> dict[str, object]:
        verb_names = sorted(registered_query_verbs())
        format_names = sorted(_McpOutputFormat.__registry__)
        return {
            "name": cls.tool_name,
            "description": (
                "Run multiple heterogeneous `nra_query` calls (e.g. mro + symbol --source "
                "+ family-keys + field + file-context) in ONE <30ms warm round-trip over "
                "the shared in-memory repository index. Top-level `root`, `include_tests`, "
                "and `format` act as defaults for each query entry."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "root": {
                        "type": "string",
                        "default": ".",
                        "description": "Default repository root path for all queries in the batch.",
                    },
                    "include_tests": {
                        "type": "boolean",
                        "default": False,
                        "description": "Default include_tests flag for all queries in the batch.",
                    },
                    "format": {
                        "type": "string",
                        "enum": format_names,
                        "default": _TextOutputFormat.format_name,
                        "description": "Render combined batch output as compact text or JSON.",
                    },
                    "queries": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": _query_item_properties(verb_names, format_names),
                            "required": ["verb"],
                        },
                        "description": "Ordered list of query objects to execute in one warm pass.",
                    },
                },
                "required": ["queries"],
            },
        }

    @classmethod
    def execute(
        cls,
        raw_args: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        return server.execute_nra_query_batch(raw_args)


class _NraCodemodToolHandler(_McpToolHandler):
    tool_name = "nra_codemod"

    @classmethod
    def descriptor(cls) -> dict[str, object]:
        verb_names = sorted(_registered_codemod_verbs())
        format_names = sorted(_McpOutputFormat.__registry__)
        return {
            "name": cls.tool_name,
            "description": (
                "Proof-checked repo-wide Python structural codemod (DRY-RUN by default; "
                "pass apply=true to write, zero TIME-3 shims). Groups: "
                "Carve & Move (extract, move, move-package, dissolve) | "
                "Rename & Rewrite (rename-member, rename-param, replace-pattern) | "
                "Hoist & Collapse (hoist-base, introduce-param-object). "
                "Example: verb='extract', args=['pkg/monolith.py', 'pkg/wire.py', '--roots', 'WireCodec'], "
                "root='.', apply=false, diff=true. Pass args=['--help'] for any verb's exact flags."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "verb": {
                        "type": "string",
                        "enum": verb_names,
                        "description": "Codemod verb to simulate or apply.",
                    },
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Verb-specific positional arguments and flags (exact `nra codemod <verb>` syntax).",
                    },
                    "root": {
                        "type": "string",
                        "default": ".",
                        "description": "Repository root path to rewrite imports across.",
                    },
                    "roots": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional multiple repository roots (for cross-repo moves/extracts).",
                    },
                    "apply": {
                        "type": "boolean",
                        "default": False,
                        "description": "Write proved edits to disk (default false = safe dry-run).",
                    },
                    "diff": {
                        "type": "boolean",
                        "default": False,
                        "description": "Include unified diff of all created/modified/deleted files.",
                    },
                    "exclude_tests": {
                        "type": "boolean",
                        "default": False,
                        "description": "Skip test files when rewriting imports (default false).",
                    },
                    "no_auto_context": {
                        "type": "boolean",
                        "default": False,
                        "description": "Keep exact root paths without widening to enclosing packages.",
                    },
                    "format": {
                        "type": "string",
                        "enum": format_names,
                        "default": _TextOutputFormat.format_name,
                        "description": "Emit compact text summary or structured JSON report.",
                    },
                },
                "required": ["verb"],
            },
        }

    @classmethod
    def execute(
        cls,
        raw_args: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        return server.execute_nra_codemod(raw_args)


class _NraCheckToolHandler(_McpToolHandler):
    tool_name = "nra_check"

    @classmethod
    def descriptor(cls) -> dict[str, object]:
        format_names = sorted(_McpOutputFormat.__registry__)
        return {
            "name": cls.tool_name,
            "description": (
                "Run NRA structural audit, pre-merge `--diff-base` gate, whole-class "
                "`--class-complete` / `--class ... --expect-zero` check, or automatic "
                "`--codemod-synthesize-plan` (DRY-RUN by default; pass apply=true to "
                "apply proved refactors directly from findings). Zero CLI flag memorization."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Python files or packages to scan (default: repo root / cwd).",
                    },
                    "root": {
                        "type": "string",
                        "default": ".",
                        "description": "Repository root working directory to run the check from.",
                    },
                    "diff_base": {
                        "type": "string",
                        "description": "Git ref for diff-gated audit (e.g. 'origin/main', 'HEAD').",
                    },
                    "fail_on_new": {
                        "type": "boolean",
                        "description": "Exit non-zero if NEW findings appear (defaults true when diff_base is set).",
                    },
                    "class_complete": {
                        "type": "boolean",
                        "default": False,
                        "description": "With diff_base, fail if any touched pattern class still has survivors in the package.",
                    },
                    "class_complete_allow": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Explicit PATTERN:file:line exceptions for --class-complete.",
                    },
                    "pattern_classes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter scan/expect-zero to specific pattern IDs (e.g. ['P37', 'P24']).",
                    },
                    "expect_zero": {
                        "type": "boolean",
                        "default": False,
                        "description": "Fail non-zero if any finding remains in the selected --class set.",
                    },
                    "raw_findings": {
                        "type": "boolean",
                        "default": False,
                        "description": "Include all raw findings alongside semantic boundary groups.",
                    },
                    "no_structural_overlap": {
                        "type": "boolean",
                        "default": False,
                        "description": "Skip structural-overlap pass for faster focused audits.",
                    },
                    "synthesize_plan": {
                        "type": "boolean",
                        "default": False,
                        "description": "Synthesize a proof-checked codemod plan directly from findings.",
                    },
                    "apply": {
                        "type": "boolean",
                        "default": False,
                        "description": "Apply synthesized proved codemods to disk (requires synthesize_plan=true; default false = dry-run).",
                    },
                    "extra_args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional extra raw `nra` CLI flags.",
                    },
                    "format": {
                        "type": "string",
                        "enum": format_names,
                        "default": _TextOutputFormat.format_name,
                        "description": "Render audit output as Markdown text or JSON.",
                    },
                },
            },
        }

    @classmethod
    def execute(
        cls,
        raw_args: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        return server.execute_nra_check(raw_args)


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
        tools = [
            handler_cls.descriptor()
            for _name, handler_cls in sorted(_McpToolHandler.__registry__.items())
        ]
        return {"tools": tools}


class _ToolsCallMethodHandler(_McpMethodHandler):
    method_name = "tools/call"

    @classmethod
    def handle(
        cls,
        params: Mapping[str, object],
        server: NraMcpServer,
    ) -> dict[str, object]:
        tool_name = _optional_str(params, "name").strip()
        handler_cls = _McpToolHandler.__registry__.get(tool_name)
        if handler_cls is None:
            known = ", ".join(sorted(_McpToolHandler.__registry__))
            raise ValueError(f"Unknown tool {tool_name!r}; expected one of: {known}")
        arg_map = _JsonValueAdapter.decode(params.get("arguments")).as_optional_mapping(
            "Tool 'arguments'"
        )
        return handler_cls.execute(arg_map, server)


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
    """Warm stdio MCP server exposing `nra_query`, `nra_query_batch`, `nra_codemod`, and `nra_check`."""

    def __init__(self) -> None:
        self._index_cache = _WarmQueryIndexCache()

    def _run_one_query(
        self,
        tool_args: _NraQueryToolArgs,
    ) -> tuple[QueryResult, bool, int]:
        argv = tool_args.to_argv()
        verb_cls, parsed = parse_query_argv(argv)
        root_path = verb_cls.resolve_root(parsed)
        index, warm_hit = self._index_cache.get(
            root_path,
            include_tests=bool(parsed.include_tests),
        )
        siblings = tuple(
            self._index_cache.get(Path(sibling_root), include_tests=bool(parsed.include_tests))[0]
            for sibling_root in parsed.with_roots
        )
        result = execute_query_with_index(index, verb_cls, parsed, siblings)
        return result, warm_hit, len(index.modules)

    def execute_nra_query(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            tool_args = _decode_query_args(raw_args)
            result, warm_hit, module_count = self._run_one_query(tool_args)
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
                "module_count": module_count,
                "exit_code": result.exit_code,
            },
        }

    def execute_nra_query_batch(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            default_root = _optional_str(raw_args, "root", ".").strip() or "."
            default_include_tests = _optional_bool(raw_args, "include_tests", False)
            batch_format_raw = _optional_str(raw_args, "format", "")
            output_format = _McpOutputFormat.decode(batch_format_raw)
            query_entries = _JsonValueAdapter.decode(
                raw_args.get("queries")
            ).as_mapping_tuple("queries")
            if not query_entries:
                raise ValueError("Parameter 'queries' must contain at least one query object")
            items: list[tuple[str, tuple[str, ...], QueryResult]] = []
            warm_hits = 0
            for entry in query_entries:
                tool_args = _decode_query_args(
                    entry,
                    default_root=default_root,
                    default_include_tests=default_include_tests,
                    default_format=batch_format_raw,
                )
                result, warm_hit, _mod_count = self._run_one_query(tool_args)
                if warm_hit:
                    warm_hits += 1
                items.append((tool_args.verb, tool_args.targets, result))
        except ValueError as exc:
            return {
                "content": [{"type": "text", "text": f"nra_query_batch error: {exc}"}],
                "isError": True,
            }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        max_exit = max((res.exit_code for _v, _t, res in items), default=0)
        return {
            "content": [{"type": "text", "text": output_format.render_batch(items)}],
            "isError": max_exit != 0,
            "_meta": {
                "query_count": len(items),
                "warm_index_hits": warm_hits,
                "elapsed_ms": round(elapsed_ms, 2),
                "exit_code": max_exit,
            },
        }

    def execute_nra_codemod(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            verb = _optional_str(raw_args, "verb").strip()
            known_verbs = _registered_codemod_verbs()
            if verb not in known_verbs:
                known = ", ".join(sorted(known_verbs))
                raise ValueError(
                    f"Unknown nra_codemod verb {verb!r}; expected one of: {known}"
                )
            extra_args = _optional_str_tuple(raw_args, "args")
            roots = _optional_str_tuple(raw_args, "roots")
            single_root = _optional_str(raw_args, "root", "").strip()
            apply = _optional_bool(raw_args, "apply", False)
            diff = _optional_bool(raw_args, "diff", False)
            exclude_tests = _optional_bool(raw_args, "exclude_tests", False)
            no_auto_context = _optional_bool(raw_args, "no_auto_context", False)
            output_format = _McpOutputFormat.decode(_optional_str(raw_args, "format", ""))
        except ValueError as exc:
            return {
                "content": [{"type": "text", "text": f"nra_codemod error: {exc}"}],
                "isError": True,
            }

        argv: list[str] = [verb, *extra_args]
        is_help = "--help" in extra_args or "-h" in extra_args
        if not is_help:
            for root_item in roots:
                argv.extend(("--root", root_item))
            if not roots and single_root:
                argv.extend(("--root", single_root))
            if apply:
                argv.append("--apply")
            if diff:
                argv.append("--diff")
            if exclude_tests:
                argv.append("--exclude-tests")
            if no_auto_context:
                argv.append("--no-auto-context")
            argv.extend(output_format.codemod_cli_flags())

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        exit_code = 0
        with (
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            try:
                exit_code = run_codemod_argv(argv)
            except SystemExit as exc:
                exit_code = _JsonValueAdapter.decode(exc.code).as_exit_code()

        if apply and exit_code == 0:
            self._index_cache.clear()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        combined = out_text if not err_text else (
            f"{out_text}\n{err_text}" if out_text else err_text
        )
        return {
            "content": [{"type": "text", "text": combined.strip() or "(no output)"}],
            "isError": exit_code != 0,
            "_meta": {
                "verb": verb,
                "applied": apply and exit_code == 0,
                "elapsed_ms": round(elapsed_ms, 2),
                "exit_code": exit_code,
            },
        }

    def execute_nra_check(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        t0 = time.perf_counter()
        try:
            paths = _optional_str_tuple(raw_args, "paths")
            root = _optional_str(raw_args, "root", ".").strip() or "."
            diff_base = _optional_str(raw_args, "diff_base", "").strip()
            raw_fail_on_new = raw_args.get("fail_on_new")
            fail_on_new = (
                bool(diff_base)
                if raw_fail_on_new is None
                else _optional_bool(raw_args, "fail_on_new", False)
            )
            class_complete = _optional_bool(raw_args, "class_complete", False)
            class_complete_allow = _optional_str_tuple(
                raw_args, "class_complete_allow"
            )
            pattern_classes = _optional_str_tuple(raw_args, "pattern_classes")
            expect_zero = _optional_bool(raw_args, "expect_zero", False)
            raw_findings = _optional_bool(raw_args, "raw_findings", False)
            no_structural_overlap = _optional_bool(
                raw_args, "no_structural_overlap", False
            )
            synthesize_plan = _optional_bool(raw_args, "synthesize_plan", False)
            apply = _optional_bool(raw_args, "apply", False)
            extra_args = _optional_str_tuple(raw_args, "extra_args")
            output_format = _McpOutputFormat.decode(_optional_str(raw_args, "format", ""))
            if apply and not synthesize_plan:
                raise ValueError("apply=true requires synthesize_plan=true")
        except ValueError as exc:
            return {
                "content": [{"type": "text", "text": f"nra_check error: {exc}"}],
                "isError": True,
            }

        root_path = Path(root).resolve()
        if not root_path.is_dir():
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"nra_check error: root directory does not exist: {root_path}",
                    }
                ],
                "isError": True,
            }

        argv: list[str] = ["nra", *paths]
        if diff_base:
            argv.extend(("--diff-base", diff_base))
        if fail_on_new:
            argv.append("--fail-on-new")
        if class_complete:
            argv.append("--class-complete")
        for allow_entry in class_complete_allow:
            argv.extend(("--class-complete-allow", allow_entry))
        if pattern_classes:
            argv.extend(("--class", ",".join(pattern_classes)))
        if expect_zero:
            argv.append("--expect-zero")
        if raw_findings:
            argv.append("--raw-findings")
        if no_structural_overlap:
            argv.append("--no-structural-overlap")
        if synthesize_plan:
            argv.append("--codemod-synthesize-plan")
        if apply:
            argv.append("--codemod-apply")
        argv.extend(output_format.codemod_cli_flags())
        argv.extend(extra_args)

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        exit_code = 0
        prev_cwd = os.getcwd()
        prev_argv = sys.argv[:]
        try:
            os.chdir(root_path)
            sys.argv = argv
            with (
                contextlib.redirect_stdout(stdout_buf),
                contextlib.redirect_stderr(stderr_buf),
            ):
                try:
                    exit_code = run_nra_cli_main(hard_exit_on_deadline=False)
                except SystemExit as exc:
                    exit_code = _JsonValueAdapter.decode(exc.code).as_exit_code()
        finally:
            sys.argv = prev_argv
            os.chdir(prev_cwd)

        if apply and exit_code == 0:
            self._index_cache.clear()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        combined = out_text if not err_text else (
            f"{out_text}\n{err_text}" if out_text else err_text
        )
        return {
            "content": [{"type": "text", "text": combined.strip() or "(no output)"}],
            "isError": exit_code != 0,
            "_meta": {
                "diff_base": diff_base,
                "applied": apply and exit_code == 0,
                "elapsed_ms": round(elapsed_ms, 2),
                "exit_code": exit_code,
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
