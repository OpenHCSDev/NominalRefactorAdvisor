"""Detect inline raw-mapping hand-maps bypassing boundary decoders (PatternId 94).

Catches non-decoder functions that construct a local wire record from raw mapping
`.get(...)` / `['key']` reads or `_MISSING_KEY` / `_require_mapping_key` sentinels
solely to unpack its attributes locally, evading Pattern 1 (`raw_shape`) while
retaining hand-mapped `BOUND-1` / `BOUND-2` / `MEMB-5` boilerplate; and records NRA
generated with their own `_MISSING_KEY` sentinel, decode classmethod and `require_*()`
accessors, a copy of the decoder the project's record base owns.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable, Iterator, Sequence

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, walk_function_body_nodes
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.record_migration import (
    GeneratedRecordMigrationRecipeSynthesizer,
    GeneratedRecordShape,
    MigrateGeneratedRecordsOperation,
)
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


class _StringLiteralCheck(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_str = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_str = ast.unparse(node).startswith(("'", '"'))


def _is_string_literal(node: ast.AST) -> bool:
    probe = _StringLiteralCheck()
    probe.visit(node)
    return probe.is_str


class _SentinelWalkProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.found = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _SENTINEL_NAMES:
            self.found = True


class _AttrReceiverProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.receiver_src = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receiver_src = ast.unparse(node.value)


def _extract_require_mapping_key(node: ast.Call) -> tuple[str, bool]:
    if len(node.args) >= 2 and _is_string_literal(node.args[1]):
        return (ast.unparse(node.args[0]), True)
    return ("", False)


def _extract_mapping_get(node: ast.Call) -> tuple[str, bool]:
    if node.args and _is_string_literal(node.args[0]):
        attr_probe = _AttrReceiverProbe()
        attr_probe.visit(node.func)
        if attr_probe.receiver_src:
            return (attr_probe.receiver_src, False)
    return ("", False)


_MAPPING_CALL_EXTRACTORS: dict[str, Callable[[ast.Call], tuple[str, bool]]] = {
    "_require_mapping_key": _extract_require_mapping_key,
    "get": _extract_mapping_get,
}


class _MappingSourceProbe(ast.NodeVisitor):
    """Extract mapping source expression from `m.get('k', ...)`, `m['k']`, or `_require_mapping_key(m, 'k')`."""

    def __init__(self) -> None:
        self.mapping_src = ""
        self.uses_sentinel = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _is_string_literal(node.slice):
            self.mapping_src = ast.unparse(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        leaf = ExpressionReference.decoded(node.func).terminal_name
        extractor = _MAPPING_CALL_EXTRACTORS.get(leaf or "")
        if extractor is not None:
            self.mapping_src, self.uses_sentinel = extractor(node)


def _mapping_source_for_expr(expr: ast.expr) -> tuple[str, bool]:
    sentinel_probe = _SentinelWalkProbe()
    sentinel_probe.visit(expr)
    source_probe = _MappingSourceProbe()
    source_probe.visit(expr)
    return (source_probe.mapping_src, sentinel_probe.found or source_probe.uses_sentinel)


class _CallValueProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)


class _AssignedCallCollector(ast.NodeVisitor):
    """Collect simple `var = Call(...)` statements from a function body."""

    def __init__(self) -> None:
        self.items: list[tuple[ast.stmt, str, ast.Call]] = []

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = ExpressionReference.decoded(node.targets[0]).identifier
        if not name:
            return
        call_probe = _CallValueProbe()
        call_probe.visit(node.value)
        if call_probe.calls:
            self.items.append((node, name, call_probe.calls[0]))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if not name:
            return
        for val in optional_values(node):
            call_probe = _CallValueProbe()
            call_probe.visit(val)
            if call_probe.calls:
                self.items.append((node, name, call_probe.calls[0]))


class _LocalUnpackUsageCollector(ast.NodeVisitor):
    """Record every `Name` load and whether it sits directly as an `Attribute.value`."""

    def __init__(self) -> None:
        self.attr_value_ids: dict[str, set[int]] = {}
        self.load_ids: dict[str, set[int]] = {}

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        name = ExpressionReference.decoded(node.value).identifier
        if name:
            self.attr_value_ids.setdefault(name, set()).add(id(node.value))

    def visit_Name(self, node: ast.Name) -> None:
        if is_load_context(node.ctx):
            self.load_ids.setdefault(node.id, set()).add(id(node))


class InlineWireHandMapSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Per-module collector for inline raw-mapping constructor hand-maps."""

    item_type = RestatingSiteModule
    focused_report_local_only = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        index = parsed_module.syntax_index
        functions: list[tuple[int, FunctionNode]] = [
            *index.indexed_nodes_of_type(ast.FunctionDef),
            *index.indexed_nodes_of_type(ast.AsyncFunctionDef),
        ]
        for fn_index, fn in functions:
            if _is_decoder_function(fn.name):
                continue
            fn_symbol = qualified(index.lexical_symbol(fn_index), fn.name)
            body_nodes = walk_function_body_nodes(fn.body)
            assigned_collector = _AssignedCallCollector()
            usage_collector = _LocalUnpackUsageCollector()
            for node in body_nodes:
                assigned_collector.visit(node)
                usage_collector.visit(node)
            for stmt, var_name, call in assigned_collector.items:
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
                attr_ids = usage_collector.attr_value_ids.get(var_name, set())
                load_ids = usage_collector.load_ids.get(var_name, set())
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


class GeneratedRecordCopySiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Per-module collector for records carrying a generated copy of the boundary decoder."""

    item_type = RestatingSiteModule
    focused_report_local_only = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for shape in GeneratedRecordShape.declared_in(parsed_module.module):
            yield cls.site(
                parsed_module,
                shape.node,
                shape.node.name,
                shape.node.name,
                (
                    shape.sentinel_name,
                    shape.decoder.name,
                    str(len(shape.accessors)),
                ),
            )


class GeneratedRecordCopyDetector(
    SingleFamilyRestatedFactDetector,
    GeneratedRecordMigrationRecipeSynthesizer,
):
    """A record still carrying the sentinel, decode classmethod and `require_*()` accessors
    NRA generated before records inherited one base."""

    module_projection_family = GeneratedRecordCopySiteFamily
    restated = RestatedFact(
        fact="The record carries its own copy of the boundary decoder: a module missing-key sentinel its fields default to, a classmethod decoding a raw mapping with that sentinel for every absent key, and one `require_<field>()` per lazily required key, so every such record restates the decoder one base owns.",
        owner="The owner is the project's record base (the mapping-record base the scan declares, or the wire-record base the project names), which decodes by the record's declared fields.",
        factoring="Inherit the base, decode with its classmethod at every call, read `rec.x` where `rec.require_x()` was, and delete the sentinel default, classmethod and accessors; a field some decode does not require before an effect stays lazy through the base or is refused (`nra codemod migrate-records PATH [--base module:Class]`).",
        operations=(MigrateGeneratedRecordsOperation,),
    )
    finding_spec = restated.spec(
        PatternId.INLINE_WIRE_HAND_MAP,
        "Generated record restates its boundary decoder",
        "the project's record base, decoding by declared fields",
        "a class whose `require_*()` accessors (or decode classmethod) read a module `object()` sentinel its fields default to",
        (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        sentinel, decoder, accessors = site.detail
        decoded = f", decode classmethod `{decoder}`" if decoder else ""
        return (
            f"`{site.group}` (line {site.lineno}) declares its own missing-key sentinel "
            f"`{sentinel}`{decoded} and {accessors} `require_*()` accessor(s)."
        )


__all__ = (
    "GeneratedRecordCopyDetector",
    "GeneratedRecordCopySiteFamily",
    "InlineWireHandMapDetector",
    "InlineWireHandMapSiteFamily",
)
