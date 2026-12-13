"""Detect inline raw-mapping hand-maps bypassing boundary decoders (PatternId 94).

Catches non-decoder functions that construct a local wire record from raw mapping
`.get(...)` / `['key']` reads or `_MISSING_KEY` / `_require_mapping_key` sentinels
solely to unpack its attributes locally, evading Pattern 1 (`raw_shape`) while
retaining hand-mapped `BOUND-1` / `BOUND-2` / `MEMB-5` boilerplate.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable, Iterator, Sequence

from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    walk_function_body_nodes,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    FunctionNode,
    is_load_context,
    qualified,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_DECODER_FUNCTION_NAMES = frozenset(
    {
        "from_wire",
        "from_wire_row",
        "from_dict",
        "from_mapping",
        "from_json",
        "from_row",
        "from_payload",
        "decode",
        "_decode",
        "parse",
        "load",
        "deserialize",
    }
)
_DECODER_PREFIXES = (
    "from_wire",
    "from_dict",
    "from_mapping",
    "from_row",
    "from_payload",
    "decode_",
)
_SENTINEL_NAMES = frozenset({"_MISSING_KEY", "_require_mapping_key"})
_MIN_RAW_MAPPING_KEYS = 2


def _is_decoder_function(name: str) -> bool:
    return name in _DECODER_FUNCTION_NAMES or name.startswith(_DECODER_PREFIXES)


def _callee_class_name(func: ast.expr) -> str:
    leaf = ExpressionReference.decoded(func).terminal_name
    if not leaf:
        return ""
    stripped = leaf.lstrip("_")
    if stripped and stripped[0].isupper():
        return leaf
    return ""


def _is_string_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _fast_expr_source(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts: list[str] = [node.attr]
        cur: ast.expr = node.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts.reverse()
            return ".".join(parts)
    return ast.unparse(node)


def _contains_sentinel(expr: ast.AST) -> bool:
    for child in ast.walk(expr):
        if isinstance(child, ast.Name) and child.id in _SENTINEL_NAMES:
            return True
    return False


def _extract_require_mapping_key(node: ast.Call) -> tuple[str, bool]:
    if len(node.args) >= 2 and _is_string_literal(node.args[1]):
        return (_fast_expr_source(node.args[0]), True)
    return ("", False)


def _extract_mapping_get(node: ast.Call) -> tuple[str, bool]:
    if node.args and _is_string_literal(node.args[0]) and isinstance(node.func, ast.Attribute):
        return (_fast_expr_source(node.func.value), False)
    return ("", False)


def _mapping_source_for_expr(expr: ast.expr) -> tuple[str, bool]:
    mapping_src = ""
    uses_sentinel = False
    if isinstance(expr, ast.Subscript):
        if _is_string_literal(expr.slice):
            mapping_src = _fast_expr_source(expr.value)
    elif isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Attribute) and func.attr == "get":
            mapping_src, uses_sentinel = _extract_mapping_get(expr)
        elif isinstance(func, ast.Name) and func.id == "_require_mapping_key":
            mapping_src, uses_sentinel = _extract_require_mapping_key(expr)
        elif isinstance(func, ast.Attribute) and func.attr == "_require_mapping_key":
            mapping_src, uses_sentinel = _extract_require_mapping_key(expr)
    if not uses_sentinel:
        uses_sentinel = _contains_sentinel(expr)
    return (mapping_src, uses_sentinel)


def _collect_assigned_calls_and_usage(
    body_nodes: Sequence[ast.AST],
) -> tuple[
    list[tuple[ast.stmt, str, ast.Call]],
    dict[str, set[int]],
    dict[str, set[int]],
]:
    assigned: list[tuple[ast.stmt, str, ast.Call]] = []
    attr_value_ids: dict[str, set[int]] = {}
    load_ids: dict[str, set[int]] = {}
    for node in body_nodes:
        if isinstance(node, ast.Assign):
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
            ):
                assigned.append((node, node.targets[0].id, node.value))
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.value is not None
                and isinstance(node.value, ast.Call)
            ):
                assigned.append((node, node.target.id, node.value))
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                attr_value_ids.setdefault(node.value.id, set()).add(id(node.value))
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                load_ids.setdefault(node.id, set()).add(id(node))
    return assigned, attr_value_ids, load_ids


def _iter_scoped_functions(
    stmts: list[ast.stmt],
    prefix: str,
) -> Iterator[tuple[str, FunctionNode]]:
    for stmt in stmts:
        if isinstance(stmt, ast.ClassDef):
            cls_prefix = f"{prefix}.{stmt.name}" if prefix else stmt.name
            yield from _iter_scoped_functions(stmt.body, cls_prefix)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_symbol = qualified(prefix, stmt.name)
            yield fn_symbol, stmt
            yield from _iter_scoped_functions(stmt.body, fn_symbol)
        elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_scoped_functions(stmt.body, prefix)
            if stmt.orelse:
                yield from _iter_scoped_functions(stmt.orelse, prefix)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_scoped_functions(stmt.body, prefix)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _iter_scoped_functions(stmt.body, prefix)
            for handler in stmt.handlers:
                yield from _iter_scoped_functions(handler.body, prefix)
            if stmt.orelse:
                yield from _iter_scoped_functions(stmt.orelse, prefix)
            if stmt.finalbody:
                yield from _iter_scoped_functions(stmt.finalbody, prefix)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_scoped_functions(case.body, prefix)


class InlineWireHandMapSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Per-module collector for inline raw-mapping constructor hand-maps."""

    item_type = RestatingSiteModule
    focused_report_local_only = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for fn_symbol, fn in _iter_scoped_functions(
            parsed_module.module.body, parsed_module.module_name
        ):
            if _is_decoder_function(fn.name):
                continue
            body_nodes = walk_function_body_nodes(fn.body)
            assigned_items, attr_value_ids, load_ids_map = _collect_assigned_calls_and_usage(
                body_nodes
            )
            if not assigned_items:
                continue
            for stmt, var_name, call in assigned_items:
                if call.args or not call.keywords:
                    continue
                callee_name = _callee_class_name(call.func)
                if not callee_name:
                    continue
                mapping_counts: Counter[str] = Counter()
                uses_sentinel = False
                for kw in call.keywords:
                    mapping_src, kw_sentinel = _mapping_source_for_expr(kw.value)
                    if kw_sentinel:
                        uses_sentinel = True
                    if mapping_src:
                        mapping_counts[mapping_src] += 1
                max_keys = max(mapping_counts.values(), default=0)
                if uses_sentinel and max_keys >= 1:
                    yield cls.site(
                        parsed_module,
                        stmt,
                        f"{fn_symbol}.{var_name}",
                        f"{fn_symbol}:{stmt.lineno}",
                        (callee_name, var_name, str(max_keys), "missing-key-sentinel"),
                    )
                    continue
                attr_ids = attr_value_ids.get(var_name, set())
                load_ids = load_ids_map.get(var_name, set())
                if max_keys >= _MIN_RAW_MAPPING_KEYS and attr_ids and load_ids <= attr_ids:
                    yield cls.site(
                        parsed_module,
                        stmt,
                        f"{fn_symbol}.{var_name}",
                        f"{fn_symbol}:{stmt.lineno}",
                        (callee_name, var_name, str(max_keys), "local-unpack"),
                    )


class InlineWireHandMapDetector(SingleFamilyRestatedFactDetector):
    """Inline `WireClass(k=d.get('k', ...), ...)` hand-map bypassing a boundary decoder."""

    module_projection_family = InlineWireHandMapSiteFamily
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        sites = [
            site
            for module in modules
            if includes_path(module.path)
            for item in collect_family_items(module, InlineWireHandMapSiteFamily)
            for site in item.sites
        ]
        if not sites:
            return []
        return self.findings_from_sites(sites, None)
    restated = RestatedFact(
        fact="The consumer hand-constructs a local wire record from raw mapping `.get(...)`/`['key']` reads (or `_MISSING_KEY`/`_require_mapping_key`) only to unpack its fields immediately, duplicating the record's boundary schema outside its decoder.",
        owner="The owner is the wire record class itself (`.from_wire(...)` / `.from_mapping(...)` / `FieldCodec.decode(...)`), which should decode once at the ingestion boundary.",
        factoring="Move raw mapping extraction into a single `@classmethod` decoder (`from_mapping` / `from_wire`) or `FieldCodec.decode` on the record class and call it once at the boundary instead of hand-mapping keys inline.",
    )
    finding_spec = restated.spec(
        PatternId.INLINE_WIRE_HAND_MAP,
        "Inline raw-mapping hand-map bypasses boundary decoder",
        "single boundary decoder (`.from_mapping` / `.from_wire` / `FieldCodec.decode`) on the record class",
        "a non-decoder function constructing a CamelCase record from raw mapping `.get(...)`/`['key']` reads with `_MISSING_KEY`/`_require_mapping_key` or >= 2 keys solely to unpack its attributes locally",
        (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE),
        (ObservationTag.BUILDER_CALL, ObservationTag.KEYWORD_MAPPING),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        callee_name, var_name, key_count, kind = site.detail
        return (
            f"`{var_name} = {callee_name}(...)` inline-maps {key_count} raw key(s) "
            f"({kind}) outside a boundary decoder."
        )


__all__ = (
    "InlineWireHandMapDetector",
    "InlineWireHandMapSiteFamily",
)
