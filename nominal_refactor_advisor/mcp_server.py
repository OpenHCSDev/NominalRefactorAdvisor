"""MCP JSON-RPC 2.0 worker exposing nra_query, nra_check, nra_fix, and nra_codemod."""

from __future__ import annotations

import io
import json as _json
import os
import sys
from collections.abc import Mapping, Sequence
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
_MAX_INLINE_MCP_TEXT_CHARS = 12000


def _cap_mcp_text(text: str) -> str:
    if len(text) <= _MAX_INLINE_MCP_TEXT_CHARS:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    used = 0
    budget = _MAX_INLINE_MCP_TEXT_CHARS - 240
    for ln in lines:
        if used + len(ln) + 1 > budget:
            break
        kept.append(ln)
        used += len(ln) + 1
    omitted = max(0, len(lines) - len(kept))
    kept.append(
        f"  ... [{omitted} line(s) omitted to stay <12 KB; narrow with `in_subtrees` or `limit`]"
    )
    return "\n".join(kept)


def _merged_siblings(arguments: Mapping[str, object]) -> tuple[str, ...]:
    s1 = _optional_str_tuple(arguments, "with_siblings")
    s2 = _optional_str_tuple(arguments, "with_roots")
    seen: list[str] = []
    for item in (*s1, *s2):
        if item not in seen:
            seen.append(item)
    return tuple(seen)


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
        "Execute cached AST structural queries (mro, owners, file-context, sinks, dead, stale-members, "
        "slice, symbol, reachers, field, shared-members, boundary, external-deps, parallel-paths, "
        "leverage, calls, deps, producers, family-keys, affected)."
    )

    def input_schema(self) -> dict[str, object]:
        verbs = sorted(
            {
                *[v.verb_name for v in registered_query_verbs()],
                *(a for v in registered_query_verbs() for a in v.aliases),
            }
        )
        return {
            "type": "object",
            "properties": {
                "verb": {"type": "string", "enum": verbs},
                "target": {"type": "string"},
                "targets": {"type": "array", "items": {"type": "string"}},
                "queries": {"type": "array", "items": {"type": "object"}},
                "root": {"type": "string", "default": "."},
                "with_roots": {"type": "array", "items": {"type": "string"}},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "in_subtrees": {"type": "array", "items": {"type": "string"}},
                "include_tests": {"type": "boolean", "default": True},
                "source": {"type": "boolean", "default": False},
                "all_sources": {"type": "boolean", "default": False},
                "include_source": {"type": "boolean", "default": False},
                "in_loop": {"type": "boolean", "default": False},
                "include_local": {"type": "boolean", "default": False},
                "transitive": {"type": "boolean", "default": False},
                "diff_base": {"type": "string"},
                "emit_chain": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 40},
            },
        }

    def _run_single(
        self,
        item: Mapping[str, object],
        *,
        default_root: str = ".",
        default_include_tests: bool = True,
        default_siblings: Sequence[str] = (),
    ) -> str:
        verb = str(item.get("verb", "")).strip()
        if not verb:
            raise ValueError("Missing required parameter 'verb'")
        targets = list(_optional_str_tuple(item, "targets"))
        single_t = str(item.get("target", "")).strip()
        if not targets and single_t:
            targets = [single_t]
        if bool(item.get("in_loop", False)):
            targets.append("--in-loop")
        if bool(item.get("include_local", False)):
            targets.append("--include-local")
        if bool(item.get("transitive", False)):
            targets.append("--transitive")
        diff_b = str(item.get("diff_base", "")).strip()
        if diff_b:
            targets.extend(["--diff-base", diff_b])

        root_str = str(item.get("root", default_root)).strip() or default_root
        root = Path(root_str).resolve()
        sib_strs = _merged_siblings(item) or tuple(default_siblings)
        siblings = [Path(p).resolve() for p in sib_strs]
        subtrees = [
            (root / p).resolve() for p in _optional_str_tuple(item, "in_subtrees")
        ]
        inc_tests = (
            default_include_tests
            if item.get("include_tests") is None
            else bool(item.get("include_tests"))
        )
        inc_src = bool(
            item.get("include_source", False)
            or item.get("source", False)
            or item.get("all_sources", False)
        )
        raw_limit = item.get("limit", 40)
        limit = int(raw_limit) if isinstance(raw_limit, int) and raw_limit > 0 else 40
        res = execute_query(
            verb,
            targets,
            root=root,
            subtrees=subtrees,
            sibling_roots=siblings,
            include_tests=inc_tests,
            include_source=inc_src,
            limit=limit,
        )
        if bool(item.get("emit_chain", False)):
            return _json.dumps(res.payload.get("chain", []), indent=2)
        return res.text

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        raw_queries = arguments.get("queries")
        if isinstance(raw_queries, Sequence) and not isinstance(
            raw_queries, (str, bytes)
        ):
            if not raw_queries:
                raise ValueError(
                    "Parameter 'queries' must contain at least one query object"
                )
            def_root = str(arguments.get("root", ".")).strip() or "."
            def_tests = (
                True
                if arguments.get("include_tests") is None
                else bool(arguments.get("include_tests"))
            )
            def_sibs = _merged_siblings(arguments)
            sections: list[str] = []
            for idx, entry in enumerate(raw_queries, 1):
                if not isinstance(entry, Mapping):
                    raise TypeError(f"queries[{idx - 1}] must be an object")
                v_name = str(entry.get("verb", ""))
                out = self._run_single(
                    entry,
                    default_root=def_root,
                    default_include_tests=def_tests,
                    default_siblings=def_sibs,
                )
                sections.append(f"=== [{idx}] {v_name} ===\n{out}")
            return (_cap_mcp_text("\n".join(sections)), False)
        return (_cap_mcp_text(self._run_single(arguments)), False)


class NraCheckTool(McpToolHandler):
    tool_name = "nra_check"
    description = "Run TOSEM Paper 1 Rung-5 structural laws, --class/--expect-zero checks, or --diff-base ratchet gate."

    def input_schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}},
                "root": {"type": "string", "default": "."},
                "diff_base": {"type": "string"},
                "fail_on_new": {"type": "boolean"},
                "require_compression": {"type": "boolean", "default": False},
                "allow_zero_compression": {"type": "boolean", "default": False},
                "class_complete": {"type": "boolean", "default": False},
                "pattern_classes": {"type": "array", "items": {"type": "string"}},
                "expect_zero": {"type": "boolean", "default": False},
                "raw_findings": {"type": "boolean", "default": False},
                "advisory": {"type": "boolean", "default": False},
                "with_roots": {"type": "array", "items": {"type": "string"}},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "extra_args": {"type": "array", "items": {"type": "string"}},
            },
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        root_str = str(arguments.get("root", ".")).strip() or "."
        root_path = Path(root_str).resolve()
        raw_paths = list(_optional_str_tuple(arguments, "paths")) or ["."]
        resolved_paths = [
            str((root_path / p).resolve()) if not Path(p).is_absolute() else p
            for p in raw_paths
        ]
        argv: list[str] = [*resolved_paths]
        diff_base = str(arguments.get("diff_base", "")).strip()
        if diff_base:
            argv.extend(["--diff-base", diff_base])
        fail_on_new = (
            bool(diff_base)
            if arguments.get("fail_on_new") is None
            else bool(arguments.get("fail_on_new"))
        )
        if fail_on_new:
            argv.append("--fail-on-new")
        if bool(arguments.get("require_compression", False)):
            argv.append("--require-compression")
        if bool(arguments.get("allow_zero_compression", False)):
            argv.append("--allow-zero-compression")
        if bool(arguments.get("class_complete", False)):
            argv.append("--class-complete")
        p_classes = _optional_str_tuple(arguments, "pattern_classes")
        if p_classes:
            argv.extend(["--class", ",".join(p_classes)])
        if bool(arguments.get("expect_zero", False)):
            argv.append("--expect-zero")
        if bool(arguments.get("raw_findings", False)):
            argv.append("--raw-findings")
        if bool(arguments.get("advisory", False)):
            argv.append("--advisory")
        for sib in _merged_siblings(arguments):
            sib_p = (
                str((root_path / sib).resolve()) if not Path(sib).is_absolute() else sib
            )
            argv.extend(["--with", sib_p])
        argv.extend(_optional_str_tuple(arguments, "extra_args"))
        buf = io.StringIO()
        prev_cwd = os.getcwd()
        try:
            if root_path.is_dir():
                os.chdir(root_path)
            with redirect_stdout(buf), redirect_stderr(buf):
                code = run_cli_main(argv)
        finally:
            os.chdir(prev_cwd)
        return (_cap_mcp_text(buf.getvalue().strip()), code != 0)


class NraFixTool(McpToolHandler):
    tool_name = "nra_fix"
    description = "Preview or apply Rung-5 C3-verified fixpoint compression morphisms (`target`/`targets` or `frontier=true`)."

    def input_schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "frontier": {"type": "boolean", "default": False},
                "target": {"type": "string"},
                "targets": {"type": "array", "items": {"type": "string"}},
                "root": {"type": "string", "default": "."},
                "with_roots": {"type": "array", "items": {"type": "string"}},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "mutate_siblings": {"type": "boolean", "default": False},
                "apply": {"type": "boolean", "default": False},
                "normalize_dynamic": {"type": "boolean", "default": False},
                "max_rounds": {"type": "integer", "default": 6},
            },
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        targets = list(_optional_str_tuple(arguments, "targets"))
        single_t = str(arguments.get("target", "")).strip()
        if not targets and single_t:
            targets = [single_t]
        argv: list[str] = [*targets]
        if bool(arguments.get("frontier", False)):
            argv.append("--frontier")
        root_s = str(arguments.get("root", "")).strip()
        if root_s:
            argv.extend(["--root", root_s])
        for sib in _merged_siblings(arguments):
            argv.extend(["--with", sib])
        if bool(arguments.get("mutate_siblings", False)):
            argv.append("--mutate-siblings")
        if bool(arguments.get("apply", False)):
            argv.append("--apply")
        if bool(arguments.get("normalize_dynamic", False)):
            argv.append("--normalize-dynamic")
        raw_rounds = arguments.get("max_rounds")
        if isinstance(raw_rounds, int) and raw_rounds > 0:
            argv.extend(["--max-rounds", str(raw_rounds)])
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            code = run_fix_argv(argv)
        return (_cap_mcp_text(buf.getvalue().strip()), code != 0)


class NraCodemodTool(McpToolHandler):
    tool_name = "nra_codemod"
    description = (
        "Run a named C3-verified algebraic codemod (quotient-merge, collapse-hierarchy, "
        "dissolve-data-leaves, dissolve-single-owner, eliminate-declaration-classes, "
        "factor-c3-providers, descend-type-switch, normalize-declarations, move, move-package, "
        "move-symbol, rename-symbol, rename-member, rename-param, add-param, replace-pattern, "
        "promote-local-imports, rebase-class, delete-member, chain)."
    )

    def input_schema(self) -> dict[str, object]:
        ops = sorted(
            {
                *[op.verb_name for op in registered_operations()],
                *(a for op in registered_operations() for a in op.aliases),
            }
        )
        return {
            "type": "object",
            "properties": {
                "verb": {"type": "string", "enum": ops},
                "args": {"type": "array", "items": {"type": "string"}},
                "targets": {"type": "array", "items": {"type": "string"}},
                "root": {"type": "string", "default": "."},
                "roots": {"type": "array", "items": {"type": "string"}},
                "with_roots": {"type": "array", "items": {"type": "string"}},
                "with_siblings": {"type": "array", "items": {"type": "string"}},
                "mutate_siblings": {"type": "boolean", "default": False},
                "into_existing": {"type": "boolean", "default": False},
                "apply": {"type": "boolean", "default": False},
                "diff": {"type": "boolean", "default": False},
                "fixpoint": {"type": "boolean", "default": False},
                "plan": {"type": "string"},
            },
            "required": ["verb"],
        }

    def invoke(self, arguments: Mapping[str, object]) -> tuple[str, bool]:
        verb = str(arguments.get("verb", "")).strip()
        pos_args = [
            *_optional_str_tuple(arguments, "args"),
            *_optional_str_tuple(arguments, "targets"),
        ]
        argv: list[str] = [verb, *pos_args]
        roots = _optional_str_tuple(arguments, "roots")
        root_s = str(arguments.get("root", "")).strip()
        if roots:
            argv.extend(["--root", roots[0]])
            for extra_r in roots[1:]:
                argv.extend(["--with", extra_r])
        elif root_s:
            argv.extend(["--root", root_s])
        for sib in _merged_siblings(arguments):
            argv.extend(["--with", sib])
        if bool(arguments.get("mutate_siblings", False)) or len(roots) > 1:
            argv.append("--mutate-siblings")
        if bool(arguments.get("into_existing", False)):
            argv.append("--into-existing")
        if bool(arguments.get("apply", False)):
            argv.append("--apply")
        if bool(arguments.get("diff", False)):
            argv.append("--diff")
        if bool(arguments.get("fixpoint", False)):
            argv.append("--fixpoint")
        plan_s = str(arguments.get("plan", "")).strip()
        if plan_s:
            argv.extend(["--plan", plan_s])
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            code = run_codemod_argv(argv)
        return (_cap_mcp_text(buf.getvalue().strip()), code != 0)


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
