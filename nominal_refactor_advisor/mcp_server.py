"""MCP JSON-RPC 2.0 worker exposing nra_query, nra_check, nra_fix, and nra_codemod."""

from __future__ import annotations

import io
import sys
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily

from nominal_refactor_advisor.cli import main as run_cli_main
from nominal_refactor_advisor.cli import run_fix_argv
from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.mcp_transport import (
    _as_mapping,
    _decode_rpc_request,
    _optional_str_tuple,
    _StdioJsonRpcTransport,
)
from nominal_refactor_advisor.morphisms import registered_operations
from nominal_refactor_advisor.queries import registered_query_verbs
from nominal_refactor_advisor.query import execute_query

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "nra-mcp"
SERVER_VERSION = "0.2.0"


class McpToolHandler(DeclaredFamily, affix="Tool"):
    """Nominal family of MCP tools served by ``nra-mcp-worker``."""

    tool_name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    _TOOLS: ClassVar[dict[str, type[McpToolHandler]]] = {}

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.tool_name:
            McpToolHandler._TOOLS[cls.tool_name] = cls

    def input_schema(self) -> dict[str, object]:
        return {"type": "object", "properties": {}}

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        """Return ``(text_output, is_error)``."""
        del arguments
        return ("", False)


class NraQueryTool(McpToolHandler):
    tool_name = "nra_query"
    description = (
        "Execute structural queries (mro, owners, file-context, sinks, dead, stale-members, "
        "slice, symbol, reachers, field, shared-members, boundary, external-deps, parallel-paths, leverage)."
    )

    def input_schema(self) -> dict[str, object]:
        verbs = [v.verb_name for v in registered_query_verbs()]
        return {
            "type": "object",
            "properties": {
                "verb": {"type": "string", "enum": verbs},
                "targets": {"type": "array", "items": {"type": "string"}},
                "root": {"type": "string"},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "in_subtrees": {"type": "array", "items": {"type": "string"}},
                "include_source": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 40},
            },
            "required": ["verb"],
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        verb = str(arguments.get("verb", ""))
        targets = _optional_str_tuple(arguments, "targets")
        root_str = str(arguments.get("root", "."))
        root = Path(root_str).resolve()
        siblings = [
            Path(p).resolve() for p in _optional_str_tuple(arguments, "with_siblings")
        ]
        subtrees = [
            (root / p).resolve() for p in _optional_str_tuple(arguments, "in_subtrees")
        ]
        include_source = bool(arguments.get("include_source", False))
        raw_limit = arguments.get("limit", 40)
        limit = int(raw_limit) if isinstance(raw_limit, int) else 40
        res = execute_query(
            verb,
            targets,
            root=root,
            subtrees=subtrees,
            sibling_roots=siblings,
            include_source=include_source,
            limit=limit,
        )
        return (res.text, False)


class NraCheckTool(McpToolHandler):
    tool_name = "nra_check"
    description = (
        "Run TOSEM Paper 1 Rung-5 structural laws or --diff-base ratchet gate."
    )

    def input_schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}},
                "diff_base": {"type": "string"},
                "fail_on_new": {"type": "boolean", "default": False},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
            },
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        paths = list(_optional_str_tuple(arguments, "paths")) or ["."]
        argv: list[str] = [*paths]
        diff_base = str(arguments.get("diff_base", ""))
        if diff_base:
            argv.extend(["--diff-base", diff_base])
        if bool(arguments.get("fail_on_new", False)):
            argv.append("--fail-on-new")
        for sib in _optional_str_tuple(arguments, "with_siblings"):
            argv.extend(["--with", sib])
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            code = run_cli_main(argv)
        return (buf.getvalue().strip(), code != 0)


class NraFixTool(McpToolHandler):
    tool_name = "nra_fix"
    description = "Preview or apply Rung-5 C3-verified fixpoint compression morphisms."

    def input_schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "targets": {"type": "array", "items": {"type": "string"}},
                "root": {"type": "string"},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "mutate_siblings": {"type": "boolean", "default": False},
                "apply": {"type": "boolean", "default": False},
                "normalize_dynamic": {"type": "boolean", "default": False},
            },
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        targets = list(_optional_str_tuple(arguments, "targets")) or ["."]
        argv: list[str] = [*targets]
        root_s = str(arguments.get("root", ""))
        if root_s:
            argv.extend(["--root", root_s])
        for sib in _optional_str_tuple(arguments, "with_siblings"):
            argv.extend(["--with", sib])
        if bool(arguments.get("mutate_siblings", False)):
            argv.append("--mutate-siblings")
        if bool(arguments.get("apply", False)):
            argv.append("--apply")
        if bool(arguments.get("normalize_dynamic", False)):
            argv.append("--normalize-dynamic")
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            code = run_fix_argv(argv)
        return (buf.getvalue().strip(), code != 0)


class NraCodemodTool(McpToolHandler):
    tool_name = "nra_codemod"
    description = (
        "Run a named C3-verified algebraic codemod (quotient-merge, collapse-hierarchy, "
        "factor-c3-providers, descend-type-switch, normalize-declarations, move, move-package, "
        "move-symbol, rename-symbol, rename-member, chain)."
    )

    def input_schema(self) -> dict[str, object]:
        ops = [op.verb_name for op in registered_operations()]
        return {
            "type": "object",
            "properties": {
                "verb": {"type": "string", "enum": ops},
                "targets": {"type": "array", "items": {"type": "string"}},
                "root": {"type": "string"},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "mutate_siblings": {"type": "boolean", "default": False},
                "into_existing": {"type": "boolean", "default": False},
                "apply": {"type": "boolean", "default": False},
                "fixpoint": {"type": "boolean", "default": False},
            },
            "required": ["verb"],
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        verb = str(arguments.get("verb", ""))
        targets = list(_optional_str_tuple(arguments, "targets"))
        argv: list[str] = [verb, *targets]
        root_s = str(arguments.get("root", ""))
        if root_s:
            argv.extend(["--root", root_s])
        for sib in _optional_str_tuple(arguments, "with_siblings"):
            argv.extend(["--with", sib])
        if bool(arguments.get("mutate_siblings", False)):
            argv.append("--mutate-siblings")
        if bool(arguments.get("into_existing", False)):
            argv.append("--into-existing")
        if bool(arguments.get("apply", False)):
            argv.append("--apply")
        if bool(arguments.get("fixpoint", False)):
            argv.append("--fixpoint")
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            code = run_codemod_argv(argv)
        return (buf.getvalue().strip(), code != 0)


def _handle_rpc_method(method: str, params: Mapping[str, object]) -> dict[str, object]:
    if method == "initialize":
        req_ver = str(params.get("protocolVersion", MCP_PROTOCOL_VERSION))
        return {
            "protocolVersion": req_ver,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        tools_list = [
            {
                "name": cls.tool_name,
                "description": cls.description,
                "inputSchema": cls().input_schema(),
            }
            for _, cls in sorted(McpToolHandler._TOOLS.items())
        ]
        return {"tools": tools_list}
    if method == "tools/call":
        name = str(params.get("name", ""))
        args = _as_mapping(params.get("arguments"), "tool arguments", optional=True)
        tool_cls = McpToolHandler._TOOLS.get(name)
        if tool_cls is None:
            return {
                "content": [{"type": "text", "text": f"Unknown tool {name!r}"}],
                "isError": True,
            }
        try:
            text, is_err = tool_cls().invoke(args)
            return {
                "content": [{"type": "text", "text": text}],
                "isError": is_err,
            }
        except (
            OSError,
            ValueError,
            TypeError,
            LookupError,
            AttributeError,
            RuntimeError,
            SyntaxError,
        ) as exc:
            return {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                "isError": True,
            }
    raise KeyError(f"Unsupported JSON-RPC method {method!r}")


def main() -> int:
    transport = _StdioJsonRpcTransport(sys.stdin.buffer, sys.stdout.buffer)
    while True:
        raw_msg, eof = transport.read_message()
        if eof:
            return 0
        try:
            req = _decode_rpc_request(raw_msg)
        except ValueError as exc:
            transport.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": str(exc)},
                }
            )
            continue
        if not req.has_id:
            continue
        try:
            result = _handle_rpc_method(req.method, req.params)
            transport.write_message({"jsonrpc": "2.0", "id": req.id, "result": result})
        except KeyError as exc:
            transport.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req.id,
                    "error": {"code": -32601, "message": str(exc)},
                }
            )
        except (
            OSError,
            ValueError,
            TypeError,
            LookupError,
            AttributeError,
            RuntimeError,
            SyntaxError,
        ) as exc:
            transport.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req.id,
                    "error": {
                        "code": -32603,
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                }
            )


if __name__ == "__main__":
    raise SystemExit(main())
