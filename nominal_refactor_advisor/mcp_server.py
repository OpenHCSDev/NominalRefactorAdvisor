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
import gc
import io
import json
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
from nominal_refactor_advisor.heavy_run_reservations import HeavyAuditLane, HostMemory
from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.cli import main as run_nra_cli_main
from nominal_refactor_advisor.codemod_cli import (
    _registered_codemod_verbs,
    run_codemod_argv,
)
from nominal_refactor_advisor.mcp_transport import (
    _decode_rpc_request,
    _JsonValueAdapter,
    _optional_str,
    _StdioJsonRpcTransport,
)
from nominal_refactor_advisor.query import (
    execute_query_with_index,
    parse_query_argv,
    registered_query_verbs,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.exit_status import ExitStatus

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "nra-mcp"
SERVER_VERSION = "0.3.0"

_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603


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
class _QueryOptionSpec(ABC):
    """Single declaration of one `nra_query` option owning JSON schema, decoding, and CLI argv."""

    key: str
    flag: str
    description: str

    @abstractmethod
    def schema(self) -> dict[str, object]:
        raise NotImplementedError

    @abstractmethod
    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class _BoolQueryOpt(_QueryOptionSpec):
    def schema(self) -> dict[str, object]:
        return {"type": "boolean", "default": False, "description": self.description}

    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        if _optional_bool(raw, self.key, False):
            argv.append(self.flag)


@dataclass(frozen=True)
class _StrQueryOpt(_QueryOptionSpec):
    enum: tuple[str, ...] = ()

    def schema(self) -> dict[str, object]:
        out: dict[str, object] = {"type": "string", "description": self.description}
        if self.enum:
            out["enum"] = list(self.enum)
        return out

    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        val = _optional_str(raw, self.key, "").strip()
        if val:
            argv.extend((self.flag, val))


@dataclass(frozen=True)
class _IntQueryOpt(_QueryOptionSpec):
    def schema(self) -> dict[str, object]:
        return {"type": "integer", "description": self.description}

    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        val = _optional_int(raw, self.key)
        if val is not None:
            argv.extend((self.flag, str(val)))


@dataclass(frozen=True)
class _FloatQueryOpt(_QueryOptionSpec):
    def schema(self) -> dict[str, object]:
        return {"type": "number", "description": self.description}

    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        val = _optional_float(raw, self.key)
        if val is not None:
            argv.extend((self.flag, str(val)))


@dataclass(frozen=True)
class _StrTupleQueryOpt(_QueryOptionSpec):
    def schema(self) -> dict[str, object]:
        return {"type": "array", "items": {"type": "string"}, "description": self.description}

    def decode_argv(self, raw: Mapping[str, object], argv: list[str]) -> None:
        for item in _optional_str_tuple(raw, self.key):
            argv.extend((self.flag, item))


_QUERY_OPTION_SPECS: tuple[_QueryOptionSpec, ...] = (
    _BoolQueryOpt("source", "--source", "Include exact source lines for `symbol`."),
    _BoolQueryOpt("all_sources", "--all-sources", "Include exact source lines for the root AND every polymorphic override on `symbol`."),
    _StrQueryOpt("receiver", "--receiver", "Filter/classify `symbol` or `field` refs by receiver class/family."),
    _BoolQueryOpt("typed_only", "--typed-only", "Show only statically typed receiver matches on `symbol` or `field`."),
    _IntQueryOpt("limit", "--limit", "Max sites/rows per section (0 = unlimited)."),
    _StrQueryOpt("method", "--method", "Filter `mro` override table to one method/attribute name."),
    _StrTupleQueryOpt("in_subtrees", "--in", "Restrict `symbol`/`mro`/`field`/`family-keys`/`calls`/`producers`/`argv-builders` to relative subtree prefixes."),
    _BoolQueryOpt("in_loop", "--in-loop", "Only show loop accesses for `field`/`calls`."),
    _BoolQueryOpt("include_local", "--include-local", "Include function-local imports for `deps`/`external-deps`."),
    _BoolQueryOpt("transitive", "--transitive", "Print full transitive upstream paths for `deps`."),
    _StrQueryOpt("pkg", "--pkg", "Third-party package root filter or reverse lookup for `external-deps`."),
    _IntQueryOpt("min_lines", "--min-lines", "Minimum SCC line count for `slice`."),
    _BoolQueryOpt("full_sccs", "--full-sccs", "List every symbol in each SCC for `slice`."),
    _IntQueryOpt("min_overlap", "--min-overlap", "Minimum intersecting member count for `family-keys`."),
    _StrTupleQueryOpt("flags", "--flag", "Required CLI `--flag` filters for `argv-builders`."),
    _IntQueryOpt("min_flags", "--min-flags", "Minimum distinct CLI `--flags` required for `argv-builders`."),
    _StrTupleQueryOpt("consumers", "--consumers", "Consumer subtree prefixes for `adoption-matrix`."),
    _StrQueryOpt("capabilities", "--capabilities", "Capability class name globs for `adoption-matrix`."),
    _StrTupleQueryOpt("consumer_bases", "--consumer-base", "Consumer base classes for `adoption-matrix`."),
    _StrTupleQueryOpt("consumer_entries", "--consumer-entry", "Consumer entry modules for `adoption-matrix`."),
    _IntQueryOpt("hops", "--hops", "Class-reference reach hops for `adoption-matrix`."),
    _StrQueryOpt("to", "--to", "Side-effect sink category (`disk`, `cuda`, `proc`, `net`, `all`) for `sinks`."),
    _IntQueryOpt("max_depth", "--max-depth", "Max inter-procedural call hops for `sinks`."),
    _IntQueryOpt("min_ops", "--min-ops", "Minimum shared non-plumbing call ops per motif pair for `parallel-paths`."),
    _FloatQueryOpt("min_similarity", "--min-similarity", "Minimum IDF-cosine / containment motif score in [0, 1] for `parallel-paths`."),
    _IntQueryOpt("min_cluster", "--min-cluster", "Minimum members per cluster for `parallel-paths`."),
    _BoolQueryOpt("convergent_only", "--convergent-only", "Show only convergent-caller / sibling-stage clusters for `parallel-paths`."),
    _BoolQueryOpt("cross_module", "--cross-module", "Track B of `parallel-paths`: join only motif copies living in different modules."),
    _StrQueryOpt("kind", "--kind", "Declaration kind for `shared-members`: member, field, method, or base.", enum=("member", "field", "method", "base")),
    _IntQueryOpt("min_declarations", "--min-declarations", "Minimum shared declarations per block for `shared-members`."),
    _BoolQueryOpt("emit_chain", "--emit-chain", "For `shared-members`: emit a ready-to-run JSON `steps` plan pipeable into `nra codemod chain --skip-unproved --plan -`."),
    _FloatQueryOpt("unused_days", "--unused-days", "Unused-day cutoff for `ghost-paths`."),
    _StrQueryOpt("repo", "--repo", "Repository name filter for `ghost-paths`."),
    _StrQueryOpt("db", "--db", "Telemetry SQLite path override for `ghost-paths`."),
    _BoolQueryOpt("include_hit", "--include-hit", "Include recently hit entrypoints in `ghost-paths`."),
    _IntQueryOpt("min_shared", "--min-shared", "Minimum shared downstream callees for `superseded-entrypoints`."),
    _IntQueryOpt("git_commits", "--git-commits", "Recent git commit window for `superseded-entrypoints`."),
    _IntQueryOpt("min_call_sites", "--min-call-sites", "Minimum call sites for `bound-arguments`."),
    _IntQueryOpt("min_methods", "--min-methods", "Minimum methods sharing a bound argument for `bound-arguments`."),
    _StrQueryOpt("diff_base", "--diff-base", "Git revision diff base for `affected` / `analysis`."),
    _StrTupleQueryOpt("entry_points", "--entry-points", "Entry-point module prefixes for `reachers`."),
    _StrTupleQueryOpt("stop_at", "--stop-at", "Stop-boundary modules for `closure`."),
    _BoolQueryOpt("hubs", "--hubs", "Show hub modules in `closure`."),
)


@dataclass(frozen=True)
class _NraQueryToolArgs:
    verb: str
    targets: tuple[str, ...]
    root: str
    flag_argv: tuple[str, ...]
    output_format: type[_McpOutputFormat]

    def to_argv(self) -> list[str]:
        verbs = registered_query_verbs()
        verb_cls = verbs.get(self.verb)
        if verb_cls is None:
            known = ", ".join(sorted(verbs))
            raise ValueError(
                f"Unknown nra_query verb {self.verb!r}; expected one of: {known}"
            )
        return [*verb_cls.build_mcp_argv(targets=self.targets, root=self.root), *self.flag_argv]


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
    default_with_roots: tuple[str, ...] = (),
) -> _NraQueryToolArgs:
    unknown = sorted(set(raw) - _ALLOWED_QUERY_ITEM_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown nra_query parameter(s): {', '.join(unknown)}. "
            f"Accepted keys: {', '.join(sorted(_ALLOWED_QUERY_ITEM_KEYS))}"
        )
    verb = _optional_str(raw, "verb").strip()
    if not verb:
        raise ValueError("Missing required parameter 'verb'")
    targets = _optional_str_tuple(raw, "targets")
    if not targets:
        single_target = _optional_str(raw, "target").strip()
        if single_target:
            targets = (single_target,)
    output_format = _McpOutputFormat.decode(_optional_str(raw, "format", default_format))
    argv: list[str] = []
    if _optional_bool(raw, "include_tests", default_include_tests):
        argv.append("--include-tests")
    for spec in _QUERY_OPTION_SPECS:
        spec.decode_argv(raw, argv)
    for sibling_root in _optional_str_tuple(raw, "with_roots") or default_with_roots:
        argv.extend(("--with", sibling_root))
    return _NraQueryToolArgs(
        verb=verb,
        targets=targets,
        root=_optional_str(raw, "root", default_root).strip() or default_root,
        flag_argv=tuple(argv),
        output_format=output_format,
    )


def _query_item_properties(
    verb_names: Sequence[str],
    format_names: Sequence[str],
) -> dict[str, object]:
    props: dict[str, object] = {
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
        "root": {"type": "string", "default": ".", "description": "Repository root path to query."},
        "include_tests": {"type": "boolean", "default": False, "description": "Include tests/ and test_*.py modules."},
    }
    for spec in _QUERY_OPTION_SPECS:
        props[spec.key] = spec.schema()
    props["with_roots"] = {
        "type": "array",
        "items": {"type": "string"},
        "description": (
            "Sibling repository roots: also report the named declarations' subclasses, "
            "constructions, keyword arguments and typed member calls inside each one."
        ),
    }
    props["format"] = {
        "type": "string",
        "enum": list(format_names),
        "default": _TextOutputFormat.format_name,
        "description": "Render output as compact text or JSON.",
    }
    return props


_ALLOWED_QUERY_ITEM_KEYS: frozenset[str] = frozenset(_query_item_properties((), ())) | {"target"}
_ALLOWED_QUERY_BATCH_KEYS: frozenset[str] = frozenset(
    {"root", "include_tests", "with_roots", "format", "queries"}
)


class _McpToolHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of tools exposed by `nra-mcp`."""

    __registry__: ClassVar[dict[str, type[_McpToolHandler]]]
    __registry_key__: ClassVar[str] = "tool_name"
    command_prefix: ClassVar[tuple[str, ...]] = ("nra", "mcp")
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
                "[FAST LANE: <15ms warm, Turn-0 default BEFORE grep/rg/read_file — NOT heavy-audit] "
                "Indexed Python brain with zero import tax. Top verbs: "
                "`symbol` (def + callers + `--source` + member-read coverage), "
                "`mro` (bases/subclasses/overrides), `stale-members` (instant AttributeError finder), "
                "`shared-members` (duplicate blocks across classes), `file-context` (MRO alerts), "
                "`leverage`, `slice`, `sinks`, `parallel-paths`, `family-keys`, `deps`."
            ),
            "inputSchema": {
                "type": "object",
                "properties": _query_item_properties(verb_names, format_names),
                "required": ["verb"],
                "additionalProperties": False,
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
                "[FAST LANE: <30ms warm, Turn-0 batch — NOT heavy-audit] "
                "Run multiple `nra_query` calls (e.g. mro + symbol --source + stale-members + "
                "file-context) in ONE round-trip over the shared in-memory repository index. "
                "Top-level `root`, `include_tests`, and `format` act as defaults per entry."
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
                    "with_roots": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Default sibling repository roots (`--with`) for all queries in the batch.",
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
                            "additionalProperties": False,
                        },
                        "description": "Ordered list of query objects to execute in one warm pass.",
                    },
                },
                "required": ["queries"],
                "additionalProperties": False,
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
                "[FAST LANE: ~8s preflight, atomic refactor — NOT heavy-audit] "
                "Proof-checked repo-wide Python codemod (DRY-RUN by default; pass apply=true to write, "
                "zero TIME-3 shims). Groups: Carve & Move (extract, move, move-package, dissolve) | "
                "Mixins & Bases (extract-mixin, collapse-mixin, hoist-base, compose-bases) | "
                "Rename & Rewrite (rename-member, rename-param, replace-pattern). "
                "Example: verb='extract-mixin', args=['--members', 'a,b', '--from', 'A,B', '--to', 'mod.py:Mix'], "
                "root='.', apply=false, diff=true. Pass args=['--help'] for exact flags."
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
                "[HEAVY MERGE GATE — run before merge, NOT for Turn-0 lookup (use nra_query first)] "
                "Full-repo structural audit, `--diff-base origin/main --fail-on-new` gate, "
                "`--class-complete` / `--class ... --expect-zero`, or `--codemod-synthesize-plan`."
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
                    "with_roots": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional sibling repository roots to include via --with for cross-repo caller resolution.",
                    },
                    "synthesize_plan": {
                        "type": "boolean",
                        "default": False,
                        "description": "Synthesize a proof-checked codemod plan directly from findings.",
                    },
                    "synthesize_class_plan": {
                        "type": "boolean",
                        "default": False,
                        "description": "Synthesize a whole-class family codemod plan across touched hierarchies.",
                    },
                    "search_refactors": {
                        "type": "boolean",
                        "default": False,
                        "description": "Run multi-move global refactor search (--search-refactors) to find highest-leverage sequences.",
                    },
                    "apply": {
                        "type": "boolean",
                        "default": False,
                        "description": "Apply synthesized proved codemods to disk (requires synthesize_plan=true or synthesize_class_plan=true; default false = dry-run).",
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


class _NraFixToolHandler(_McpToolHandler):
    """One-call global refactor for a specific NRA finding anchor (`nra fix FILE:LINE`)."""

    tool_name = "nra_fix"

    @classmethod
    def descriptor(cls) -> dict[str, object]:
        format_names = sorted(_McpOutputFormat.__registry__)
        return {
            "name": cls.tool_name,
            "description": (
                "Synthesize and optionally apply the proved 1-command global refactor for a "
                "specific NRA finding (`nra fix FILE:LINE [--apply]`) or the top multi-finding "
                "refactor frontier slice (`nra fix --frontier [--apply]`). Dry-run by default; "
                "set apply=true to rewrite all affected sites across the repo in one pass."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "frontier": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true, synthesize/apply the top multi-finding refactor frontier "
                            "plan across root (`nra fix --frontier [--apply]`) instead of a single "
                            "FILE:LINE target."
                        ),
                    },
                    "target": {
                        "type": "string",
                        "description": "FILE:LINE anchor from an NRA finding (e.g. 'pkg/mod.py:42').",
                    },
                    "root": {
                        "type": "string",
                        "default": ".",
                        "description": "Repository root directory to run from.",
                    },
                    "apply": {
                        "type": "boolean",
                        "default": False,
                        "description": "Apply the proved global refactor to disk (default false = preview).",
                    },
                    "pick": {
                        "type": "string",
                        "description": "Optional JSON payload for --pick (owner/name/judgement for OWNER_PICK findings).",
                    },
                    "with_roots": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional sibling repository roots to include via --with.",
                    },
                    "format": {
                        "type": "string",
                        "enum": format_names,
                        "default": _TextOutputFormat.format_name,
                        "description": "Render output as text or JSON.",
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
        return server.execute_nra_fix(raw_args)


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
        record_ghost_hit(f"nra:mcp:{handler_cls.tool_name}", repo="NominalRefactorAdvisor")
        return handler_cls.execute(arg_map, server)


class NraMcpServer:
    """Warm stdio MCP server exposing `nra_query`, `nra_query_batch`, `nra_codemod`, and `nra_check`."""

    def __init__(self) -> None:
        self.runtime = RuntimeRef.running()
        package = ChildSearchPath.package_directory()
        if not package.is_relative_to(self.runtime.root):
            raise RuntimeError(f'MCP worker imported {package} outside its pinned runtime {self.runtime.root}')
        self.runtime_metadata = {**asdict(self.runtime.manifest), 'root': str(self.runtime.root)}
        self._entries: OrderedDict[tuple[str, bool], RepositoryQueryIndex] = OrderedDict()

    def _run_one_query(
        self,
        tool_args: _NraQueryToolArgs,
    ) -> tuple[QueryResult, bool, int]:
        argv = tool_args.to_argv()
        verb_cls, parsed = parse_query_argv(argv)
        root_path = verb_cls.resolve_root(parsed)
        index, warm_hit = self.get(
            root_path,
            include_tests=bool(parsed.include_tests),
        )
        siblings = tuple(
            self.get(Path(sibling_root), include_tests=bool(parsed.include_tests))[0]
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
            unknown_top = sorted(set(raw_args) - _ALLOWED_QUERY_BATCH_KEYS)
            if unknown_top:
                raise ValueError(
                    f"Unknown nra_query_batch parameter(s): {', '.join(unknown_top)}. "
                    f"Accepted keys: {', '.join(sorted(_ALLOWED_QUERY_BATCH_KEYS))}"
                )
            default_root = _optional_str(raw_args, "root", ".").strip() or "."
            default_include_tests = _optional_bool(raw_args, "include_tests", False)
            default_with_roots = _optional_str_tuple(raw_args, "with_roots")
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
                    default_with_roots=default_with_roots,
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
                exit_code = ExitStatus.of(exc)

        if apply and exit_code == 0:
            self.clear()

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

    def _run_cli_in_root(
        self,
        tool_label: str,
        root: str,
        argv: list[str],
        *,
        apply: bool,
        meta_extra: dict[str, object],
    ) -> dict[str, object]:
        t0 = time.perf_counter()
        root_path = Path(root).resolve()
        if not root_path.is_dir():
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"{tool_label} error: root directory does not exist: {root_path}",
                    }
                ],
                "isError": True,
            }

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
                    exit_code = ExitStatus.of(exc)
        finally:
            os.chdir(prev_cwd)
            sys.argv = prev_argv
            if apply and exit_code == 0:
                self.clear()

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
                **meta_extra,
                "applied": apply and exit_code == 0,
                "elapsed_ms": round(elapsed_ms, 2),
                "exit_code": exit_code,
            },
        }

    def execute_nra_check(self, raw_args: Mapping[str, object]) -> dict[str, object]:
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
            pattern_classes = _optional_str_tuple(raw_args, "pattern_classes")
            expect_zero = _optional_bool(raw_args, "expect_zero", False)
            raw_findings = _optional_bool(raw_args, "raw_findings", False)
            with_roots = _optional_str_tuple(raw_args, "with_roots")
            synthesize_plan = _optional_bool(raw_args, "synthesize_plan", False)
            synthesize_class_plan = _optional_bool(raw_args, "synthesize_class_plan", False)
            search_refactors = _optional_bool(raw_args, "search_refactors", False)
            apply = _optional_bool(raw_args, "apply", False)
            extra_args = _optional_str_tuple(raw_args, "extra_args")
            output_format = _McpOutputFormat.decode(_optional_str(raw_args, "format", ""))
            if apply and not (synthesize_plan or synthesize_class_plan):
                raise ValueError(
                    "apply=true requires synthesize_plan=true or synthesize_class_plan=true"
                )
        except ValueError as exc:
            return {
                "content": [{"type": "text", "text": f"nra_check error: {exc}"}],
                "isError": True,
            }

        argv: list[str] = ["nra", *paths]
        if diff_base:
            argv.extend(("--diff-base", diff_base))
        if fail_on_new:
            argv.append("--fail-on-new")
        if class_complete:
            argv.append("--class-complete")
        if pattern_classes:
            argv.extend(("--class", ",".join(pattern_classes)))
        if expect_zero:
            argv.append("--expect-zero")
        if raw_findings:
            argv.append("--raw-findings")
        for extra_root in with_roots:
            argv.extend(("--with", extra_root))
        if synthesize_plan:
            argv.append("--codemod-synthesize-plan")
        if synthesize_class_plan:
            argv.append("--codemod-synthesize-class-plan")
        if search_refactors:
            argv.append("--search-refactors")
        if apply:
            argv.append("--codemod-apply")
        argv.extend(output_format.codemod_cli_flags())
        argv.extend(extra_args)
        return self._run_cli_in_root(
            "nra_check", root, argv, apply=apply, meta_extra={"diff_base": diff_base}
        )

    def execute_nra_fix(self, raw_args: Mapping[str, object]) -> dict[str, object]:
        try:
            frontier = _optional_bool(raw_args, "frontier", False)
            target = _optional_str(raw_args, "target", "").strip()
            if frontier and target:
                raise ValueError("pass either target (FILE:LINE) or frontier=true, not both")
            if not frontier and not target:
                raise ValueError("target (FILE:LINE) is required unless frontier=true")
            root = _optional_str(raw_args, "root", ".").strip() or "."
            apply = _optional_bool(raw_args, "apply", False)
            pick = _optional_str(raw_args, "pick", "").strip()
            if frontier and pick:
                raise ValueError("pick only applies to a single target (FILE:LINE), not frontier=true")
            with_roots = _optional_str_tuple(raw_args, "with_roots")
            output_format = _McpOutputFormat.decode(_optional_str(raw_args, "format", ""))
        except ValueError as exc:
            return {
                "content": [{"type": "text", "text": f"nra_fix error: {exc}"}],
                "isError": True,
            }

        argv: list[str] = ["nra", "fix", "--frontier"] if frontier else ["nra", "fix", target]
        if apply:
            argv.append("--apply")
        if pick:
            argv.extend(("--pick", pick))
        for extra_root in with_roots:
            argv.extend(("--with", extra_root))
        argv.extend(output_format.codemod_cli_flags())
        return self._run_cli_in_root(
            "nra_fix",
            root,
            argv,
            apply=apply,
            meta_extra={"frontier": frontier, "target": target},
        )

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
        metadata = _JsonValueAdapter.decode(result.get('_meta', {})).as_mapping('MCP result metadata')
        result['_meta'] = {**metadata, 'nra_runtime': self.runtime_metadata}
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

    max_entries: ClassVar[int] = 4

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
            self._entries.move_to_end(key)
            return cached, True
        self._evict_under_pressure(keep_key=key)
        loaded = RepositoryQueryIndex.load(
            resolved,
            include_tests=include_tests,
            use_cache=True,
        )
        self._entries[key] = loaded
        self._entries.move_to_end(key)
        evicted = False
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            evicted = True
        if evicted:
            gc.collect()
        return loaded, False

    def _evict_under_pressure(self, *, keep_key: tuple[str, bool]) -> None:
        if not self._entries:
            return
        try:
            spare_kib = HeavyAuditLane().budget_kib(HostMemory.read())
        except OSError:
            return
        if spare_kib > 0:
            return
        evicted = False
        for stale_key in [entry_key for entry_key in self._entries if entry_key != keep_key]:
            del self._entries[stale_key]
            evicted = True
        if evicted:
            gc.collect()

    def clear(self) -> None:
        if self._entries:
            self._entries.clear()
            gc.collect()


def main() -> int:
    """Entry point for the version-pinned `nra-mcp-worker`."""

    return NraMcpServer().serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
