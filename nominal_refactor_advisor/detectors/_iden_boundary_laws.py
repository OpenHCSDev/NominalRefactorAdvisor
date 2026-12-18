"""IDEN boundary law detectors (P144-P147) enforcing nominal wire decoding, carrier forwarding,
unit/scope separation, and protocol/subtype capability dispatch.

All four detectors are 100% structural and generic over any Python codebase:
1. `StringlyTypedWireReadDetector` (P144 / IDEN-3): flags raw dict subscripting or `.get("...")`
   on wire/JSON rows, heterogeneous `Mapping[str, object]`/`dict[str, object]` parameters, or
   multi-key schema dicts when a repository nominal record already declares that schema.
2. `DroppedCarrierFieldDetector` (P145): flags (a) fields written/accumulated on an intermediate
   carrier class with zero production reads, (b) dead local variables derived from carrier fields,
   and (c) never-populated optional (`= None`) fields on an emitted nominal record when the
   constructing function computes/reads a matching carrier/local variable and omits the field.
3. `BarePrimitiveUnitScopeConflationDetector` (P146 / IDEN-4): flags comparisons, ratios, or
   deltas between bare primitive operands carrying distinct physical unit suffixes or opposing
   measurement/split scope qualifiers over the same metric stem.
4. `BooleanCapabilityPatchDetector` (P147 / IDEN-2): flags `ClassVar[bool]` / class-level boolean
   opt-out flags on a base hierarchy that subclasses flip and consumers branch on instead of
   distinct nominal subtypes or protocols.
"""

from __future__ import annotations

import ast
import re
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from typing import NamedTuple, Protocol

from nominal_refactor_advisor.ast_field_decoders import ParameterAnnotations
from nominal_refactor_advisor.ast_projection import (
    AstNodeVisitor,
    CallKeywords,
    ExpressionReference,
    LoadContextProbe,
    StatementValues,
    single_name_targets,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    fast_ast_nodes,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.dataclass_projectors import DATACLASS_PROJECTOR_CALL_NAMES
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.relocation_hints import package_of_module
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_MIN_RECORD_SCHEMA_FIELDS = 3
_MIN_MULTI_KEY_SCHEMA_MATCH = 3
_MIN_SCHEMA_OVERLAP_RATIO = 0.6
_MAX_AMBIGUOUS_WIRE_KEY_CLASSES = 30
_MIN_EMISSION_KWARGS = 5
_MIN_PRODUCER_TOKEN_OVERLAP = 2

_DECODER_NAME_PREFIXES = ("from_", "decode", "parse", "deserialize", "load", "read_")
_WIRE_DECODE_CALL_NAMES = frozenset(
    {"loads", "load", "safe_load", "json_loads", "read_json", "read_jsonl", "iter_jsonl"}
)
_REFLECTION_CALL_NAMES = frozenset({"asdict", "astuple", "fields", "vars", "getattr", "model_dump", "to_dict", "replace"})
_NON_CARRIER_BASES = frozenset(
    {
        DeclaredFamily.__name__,
        Protocol.__name__,
        Enum.__name__,
        IntEnum.__name__,
        StrEnum.__name__,
        BaseException.__name__,
    }
)
_NOMINAL_RECORD_BASES = frozenset({NamedTuple.__name__, "TypedDict", "BaseModel"})
_MAPPING_TYPE_NAMES = frozenset({"Mapping", "MutableMapping", "dict", "Dict"})
_UNTYPED_VALUE_NAMES = frozenset({"object", "Any"})
_COMMON_STOP_TOKENS = frozenset(
    {"step", "row", "rows", "val", "value", "values", "count", "sum", "mean", "avg", "total", "num", "max", "min", "is", "has", "get", "set"}
)

_UNIT_FAMILIES: tuple[tuple[str, frozenset[str]], ...] = (
    ("time", frozenset({"ns", "us", "ms", "s", "sec", "secs", "min", "mins", "hr", "hrs"})),
    ("bytes", frozenset({"bytes", "kb", "kib", "mb", "mib", "gb", "gib"})),
    ("length", frozenset({"nm", "um", "mm", "cm", "km", "px"})),
    ("angle", frozenset({"deg", "rad"})),
    ("frequency", frozenset({"hz", "khz", "mhz", "ghz"})),
    ("proportion", frozenset({"pct", "percent", "bps", "ratio", "frac"})),
)

_OPPOSING_SCOPE_GROUPS: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    (
        "estimate_vs_observed",
        frozenset({"pred", "predicted", "est", "estimated", "forecast"}),
        frozenset({"elapsed", "measured", "observed", "obs", "true", "real"}),
    ),
    (
        "data_split",
        frozenset({"train", "tr"}),
        frozenset({"val", "valid", "eval", "test", "unseen", "heldout", "ood"}),
    ),
    (
        "clock_domain",
        frozenset({"wall"}),
        frozenset({"cpu", "gpu", "sys", "user"}),
    ),
    (
        "scale_domain",
        frozenset({"raw", "unscaled"}),
        frozenset({"norm", "normalized", "scaled", "log"}),
    ),
)

_NUMERIC_WRAPPER_CALLS = frozenset({"float", "int", "abs"})


@dataclass(frozen=True, slots=True)
class NominalSchemaRecord(FastSlottedState):
    """A repository-declared nominal record class and its declared / optional-None fields."""

    schema_symbol: str
    location: SourceLocation
    field_names: frozenset[str]
    optional_none_fields: frozenset[str]


@dataclass(frozen=True, slots=True)
class DictKeyReadGroupRecord(FastSlottedState):
    """String-key dict subscript / `.get()` reads on one receiver within a function."""

    function_name: str
    receiver_name: str
    is_wire_decoded: bool
    read_keys: tuple[str, ...]
    location: SourceLocation
    decoded_into_classes: tuple[str, ...] = ()


_BUILTIN_CARRIER_BASES = frozenset(
    {"object", "ABC", "Generic", "Protocol", "NamedTuple", "TypedDict"}
)


@dataclass(frozen=True, slots=True)
class CarrierClassRecord(FastSlottedState):
    """A repository class declaring instance fields that may act as a mutable carrier."""

    carrier_symbol: str
    location: SourceLocation
    declared_fields: tuple[str, ...]
    is_excluded_carrier: bool
    uses_reflection: bool
    annotated_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DeadDerivedCarrierReadRecord(FastSlottedState):
    """A carrier attribute read whose value is assigned only to a never-read local variable."""

    function_name: str
    local_name: str
    source_attrs: tuple[str, ...]
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class RecordEmissionCallRecord(FastSlottedState):
    """A keyword-rich constructor call emitting a nominal record inside a function."""

    record_name: str
    function_name: str
    passed_kwargs: frozenset[str]
    function_symbols: frozenset[str]
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class ClassBoolFlagRecord(FastSlottedState):
    """A class-level boolean flag declaration or override on a repository class."""

    owner_symbol: str
    flag_name: str
    bool_value: bool
    is_classvar_bool: bool
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class UnitScopeConflationSiteRecord(FastSlottedState):
    """A binary comparison, ratio, or delta mixing distinct unit or scope qualifiers."""

    left_name: str
    right_name: str
    operator_label: str
    mismatch_kind: str
    mismatch_detail: str
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class IdenBoundaryModuleProjection(FastSlottedState):
    """Per-module projection supporting P144-P147 IDEN boundary law detectors."""

    file_path: str
    module_name: str
    nominal_schemas: tuple[NominalSchemaRecord, ...]
    dict_read_groups: tuple[DictKeyReadGroupRecord, ...]
    carrier_classes: tuple[CarrierClassRecord, ...]
    dead_derived_reads: tuple[DeadDerivedCarrierReadRecord, ...]
    emission_calls: tuple[RecordEmissionCallRecord, ...]
    non_init_attr_writes: frozenset[str]
    attr_load_reads: frozenset[str]
    string_literals: frozenset[str]
    reflected_class_names: frozenset[str]
    class_bool_flags: tuple[ClassBoolFlagRecord, ...]
    branched_attr_names: tuple[tuple[str, SourceLocation], ...]
    unit_scope_sites: tuple[UnitScopeConflationSiteRecord, ...]
    reflected_owner_symbols: frozenset[str] = frozenset()
    projected_target_names: frozenset[str] = frozenset()
    replace_kwarg_writes: tuple[tuple[str, frozenset[str]], ...] = ()
    class_field_type_names: tuple[tuple[str, tuple[str, ...]], ...] = ()
    branched_attr_sites: tuple[tuple[str, str, SourceLocation], ...] = ()


def _base_simple_name(expr: ast.expr) -> str:
    current: ast.expr = expr
    if isinstance(current, ast.Subscript):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    if isinstance(current, ast.Attribute):
        return current.attr
    return ""


def _is_dataclass_decorated(decorators: Sequence[ast.expr]) -> bool:
    for dec in decorators:
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "dataclass":
            return True
        if isinstance(dec, ast.Call) and _base_simple_name(dec.func) == "dataclass":
            return True
    return False


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    if isinstance(annotation, ast.Subscript):
        return _base_simple_name(annotation.value) == "ClassVar"
    return _base_simple_name(annotation) == "ClassVar"


def _is_classvar_bool_annotation(annotation: ast.expr) -> bool:
    if not isinstance(annotation, ast.Subscript):
        return False
    if _base_simple_name(annotation.value) != "ClassVar":
        return False
    return _base_simple_name(annotation.slice) == "bool"


def _is_untyped_str_mapping_annotation(annotation: ast.expr | None) -> bool:
    if not isinstance(annotation, ast.Subscript):
        return False
    if _base_simple_name(annotation.value) not in _MAPPING_TYPE_NAMES:
        return False
    slc = annotation.slice
    if not isinstance(slc, ast.Tuple) or len(slc.elts) != 2:
        return False
    return (
        _base_simple_name(slc.elts[0]) == "str"
        and _base_simple_name(slc.elts[1]) in _UNTYPED_VALUE_NAMES
    )


def _bool_constant_value(expr: ast.expr | None) -> bool | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, bool):
        return expr.value
    return None


def _is_none_constant(expr: ast.expr | None) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is None


def _string_constant_value(expr: ast.expr) -> str | None:
    if not isinstance(expr, ast.Constant):
        return None
    val = expr.value
    return val if isinstance(val, str) and val else None


def _receiver_key(expr: ast.expr) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        return f"{expr.value.id}.{expr.attr}"
    return ""


def _single_numeric_cast_arg(expr: ast.expr) -> ast.expr | None:
    if not isinstance(expr, ast.Call):
        return None
    if not isinstance(expr.func, ast.Name):
        return None
    if expr.func.id not in _NUMERIC_WRAPPER_CALLS or len(expr.args) != 1:
        return None
    return expr.args[0]


def _unwrap_numeric_operand(expr: ast.expr) -> str:
    current: ast.expr = expr
    while (inner := _single_numeric_cast_arg(current)) is not None:
        current = inner
    if isinstance(current, ast.Name):
        return current.id
    if isinstance(current, ast.Attribute):
        return current.attr
    return ""


def _split_identifier_tokens(name: str) -> tuple[str, ...]:
    return tuple(tok for tok in name.strip("_").lower().split("_") if tok)


def _meaningful_tokens(name: str) -> frozenset[str]:
    return frozenset(
        tok
        for tok in _split_identifier_tokens(name)
        if len(tok) >= 3 and tok not in _COMMON_STOP_TOKENS
    )


def _unit_family_for_tokens(tokens: tuple[str, ...]) -> tuple[str, str] | None:
    if len(tokens) < 2:
        return None
    suffix = tokens[-1]
    for family_name, units in _UNIT_FAMILIES:
        if suffix in units:
            return family_name, suffix
    return None


def _classify_unit_scope_pair(left_name: str, right_name: str) -> tuple[str, str] | None:
    if not left_name or not right_name:
        return None
    if left_name == right_name:
        return None
    left_tokens = _split_identifier_tokens(left_name)
    right_tokens = _split_identifier_tokens(right_name)
    if len(left_tokens) < 2 or len(right_tokens) < 2:
        return None

    left_unit = _unit_family_for_tokens(left_tokens)
    right_unit = _unit_family_for_tokens(right_tokens)
    if left_unit is not None and right_unit is not None:
        if left_unit[0] == right_unit[0] and left_unit[1] != right_unit[1]:
            return (
                "unit_mismatch",
                f"{left_unit[0]} units `_{left_unit[1]}` vs `_{right_unit[1]}`",
            )

    left_prefix, left_stem = left_tokens[0], left_tokens[1:]
    right_prefix, right_stem = right_tokens[0], right_tokens[1:]
    if left_stem != right_stem or not left_stem:
        return None
    for group_name, side_a, side_b in _OPPOSING_SCOPE_GROUPS:
        if (left_prefix in side_a and right_prefix in side_b) or (
            left_prefix in side_b and right_prefix in side_a
        ):
            stem = "_".join(left_stem)
            return (
                "scope_conflation",
                f"{group_name} scopes `{left_prefix}_*` vs `{right_prefix}_*` on `{stem}`",
            )
    return None


def _op_label(op: ast.AST) -> str:
    if isinstance(op, ast.Sub):
        return "-"
    if isinstance(op, ast.Div):
        return "/"
    if isinstance(op, ast.Lt):
        return "<"
    if isinstance(op, ast.LtE):
        return "<="
    if isinstance(op, ast.Gt):
        return ">"
    if isinstance(op, ast.GtE):
        return ">="
    if isinstance(op, ast.Eq):
        return "=="
    if isinstance(op, ast.NotEq):
        return "!="
    return ""


def _collect_unit_scope_sites(
    mod_nodes: Sequence[ast.AST], file_path: str
) -> list[UnitScopeConflationSiteRecord]:
    sites: list[UnitScopeConflationSiteRecord] = []
    seen: set[tuple[int, str, str]] = set()

    def record(left_expr: ast.expr, right_expr: ast.expr, op: ast.AST, lineno: int) -> None:
        left_name = _unwrap_numeric_operand(left_expr)
        right_name = _unwrap_numeric_operand(right_expr)
        classified = _classify_unit_scope_pair(left_name, right_name)
        if classified is None:
            return
        label = _op_label(op)
        if not label:
            return
        dedup_key = (lineno, min(left_name, right_name), max(left_name, right_name))
        if dedup_key in seen:
            return
        seen.add(dedup_key)
        sites.append(
            UnitScopeConflationSiteRecord(
                left_name=left_name,
                right_name=right_name,
                operator_label=label,
                mismatch_kind=classified[0],
                mismatch_detail=classified[1],
                location=SourceLocation(file_path, lineno, f"{left_name} {label} {right_name}"),
            )
        )

    for node in mod_nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div)):
            record(node.left, node.right, node.op, node.lineno)
        elif isinstance(node, ast.Compare):
            left = node.left
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                    record(left, comparator, op, node.lineno)
                left = comparator
    return sites


def _is_wire_decode_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    called = _base_simple_name(expr.func)
    return called in _WIRE_DECODE_CALL_NAMES


def _collect_dead_derived_reads(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_nodes: Sequence[ast.AST],
    file_path: str,
) -> list[DeadDerivedCarrierReadRecord]:
    loaded_names: set[str] = set()
    assigned_exprs: list[tuple[str, ast.expr, int]] = []
    for node in fn_nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded_names.add(node.id)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                assigned_exprs.append((tgt.id, node.value, node.lineno))

    dead: list[DeadDerivedCarrierReadRecord] = []
    for local_name, value_expr, lineno in assigned_exprs:
        if local_name not in loaded_names:
            attrs = tuple(
                dict.fromkeys(
                    sub.attr
                    for sub in fast_ast_nodes(value_expr)
                    if isinstance(sub, ast.Attribute)
                    and isinstance(sub.ctx, ast.Load)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id != "self"
                )
            )
            if attrs:
                dead.append(
                    DeadDerivedCarrierReadRecord(
                        function_name=fn.name,
                        local_name=local_name,
                        source_attrs=attrs,
                        location=SourceLocation(file_path, lineno, local_name),
                    )
                )
    return dead


def _collect_emission_calls(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_nodes: Sequence[ast.AST],
    file_path: str,
) -> list[RecordEmissionCallRecord]:
    fn_symbols: set[str] = set()
    raw_calls: list[tuple[str, frozenset[str], int]] = []
    for node in fn_nodes:
        if isinstance(node, ast.Name):
            fn_symbols.add(node.id)
        elif isinstance(node, ast.Attribute):
            fn_symbols.add(node.attr)
        elif isinstance(node, ast.Call):
            called = _base_simple_name(node.func)
            stripped = called.lstrip("_")
            if stripped and stripped[0].isupper():
                kw_names = frozenset(kw.arg for kw in node.keywords if kw.arg is not None)
                if len(kw_names) >= _MIN_EMISSION_KWARGS:
                    raw_calls.append((called, kw_names, node.lineno))
    frozen_syms = frozenset(fn_symbols)
    return [
        RecordEmissionCallRecord(
            record_name=rec_name,
            function_name=fn.name,
            passed_kwargs=kw_names,
            function_symbols=frozen_syms,
            location=SourceLocation(file_path, lineno, rec_name),
        )
        for rec_name, kw_names, lineno in raw_calls
    ]


class _NameIdsByContext(ast.NodeVisitor):
    """Collect loaded and stored `ast.Name` identifiers via NodeVisitor dispatch."""

    def __init__(self) -> None:
        self.loaded: set[str] = set()
        self.stored: set[str] = set()
        self._active_names: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self._active_names.append(node.id)
        try:
            self.visit(node.ctx)
        finally:
            self._active_names.pop()

    def visit_Load(self, node: ast.Load) -> None:
        del node
        if self._active_names:
            self.loaded.add(self._active_names[-1])

    def visit_Store(self, node: ast.Store) -> None:
        del node
        if self._active_names:
            self.stored.add(self._active_names[-1])


def _loaded_name_ids(expr: ast.AST) -> set[str]:
    collector = _NameIdsByContext()
    collector.visit(expr)
    return collector.loaded


def _stored_name_ids(target: ast.AST) -> set[str]:
    collector = _NameIdsByContext()
    collector.visit(target)
    return collector.stored


class _DecoderFlowVisitor(ast.NodeVisitor):
    """Collect intra-function assignment dependencies and class constructor calls."""

    def __init__(self) -> None:
        self.assignment_deps: list[tuple[set[str], set[str]]] = []
        self.class_calls: list[tuple[str, set[str]]] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        rhs_names = _loaded_name_ids(node.value)
        lhs_names: set[str] = set()
        for target in node.targets:
            lhs_names.update(_stored_name_ids(target))
        if lhs_names and rhs_names:
            self.assignment_deps.append((lhs_names, rhs_names))
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        for value in StatementValues.of((node,)).values:
            lhs_names = _stored_name_ids(node.target)
            rhs_names = _loaded_name_ids(value)
            if lhs_names and rhs_names:
                self.assignment_deps.append((lhs_names, rhs_names))
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        lhs_names = _stored_name_ids(node.target)
        rhs_names = _loaded_name_ids(node.iter)
        if lhs_names and rhs_names:
            self.assignment_deps.append((lhs_names, rhs_names))
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        lhs_names = _stored_name_ids(node.target)
        rhs_names = _loaded_name_ids(node.iter)
        if lhs_names and rhs_names:
            self.assignment_deps.append((lhs_names, rhs_names))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        called = _base_simple_name(node.func)
        stripped = called.lstrip("_")
        if stripped and stripped[0].isupper():
            arg_names: set[str] = set()
            for arg in node.args:
                arg_names.update(_loaded_name_ids(arg))
            for kw in node.keywords:
                arg_names.update(_loaded_name_ids(kw.value))
            if arg_names:
                self.class_calls.append((called, arg_names))
        self.generic_visit(node)


def _decoded_into_classes_by_receiver(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    receivers: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """Return nominal class names constructed in `fn` from values flowing out of each receiver."""

    if not receivers:
        return {}
    visitor = _DecoderFlowVisitor()
    visitor.visit(fn)
    if not visitor.class_calls:
        return {}

    result: dict[str, tuple[str, ...]] = {}
    for recv in receivers:
        tainted: set[str] = {recv}
        changed = True
        while changed:
            changed = False
            for lhs_names, rhs_names in visitor.assignment_deps:
                if rhs_names & tainted and not lhs_names <= tainted:
                    tainted.update(lhs_names)
                    changed = True
        matched = sorted(
            {called for called, arg_names in visitor.class_calls if arg_names & tainted}
        )
        if matched:
            result[recv] = tuple(matched)
    return result


def _collect_dict_reads_in_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_nodes: Sequence[ast.AST],
    file_path: str,
    inside_record_class: bool,
) -> list[DictKeyReadGroupRecord]:
    if inside_record_class:
        return []
    lower_name = fn.name.lstrip("_").lower()
    if any(lower_name.startswith(prefix) for prefix in _DECODER_NAME_PREFIXES):
        return []

    wire_vars: set[str] = set()
    all_args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    for arg in all_args:
        if _is_untyped_str_mapping_annotation(arg.annotation):
            wire_vars.add(arg.arg)

    reads_by_receiver: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for node in fn_nodes:
        if isinstance(node, ast.Assign) and _is_wire_decode_call(node.value):
            for target in node.targets:
                key = _receiver_key(target)
                if key:
                    wire_vars.add(key)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None and _is_wire_decode_call(node.value):
                key = _receiver_key(node.target)
                if key:
                    wire_vars.add(key)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            recv = _receiver_key(node.value)
            key_str = _string_constant_value(node.slice)
            if recv and key_str is not None:
                reads_by_receiver[recv].append((key_str, node.lineno))
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "get":
                recv = _receiver_key(func.value)
                key_str = _string_constant_value(node.args[0])
                if recv and key_str is not None:
                    reads_by_receiver[recv].append((key_str, node.lineno))

    qualifying: list[tuple[str, bool, tuple[str, ...], int]] = []
    for recv, items in reads_by_receiver.items():
        distinct_keys = tuple(dict.fromkeys(k for k, _ in items))
        is_wire = recv in wire_vars
        if is_wire or len(distinct_keys) >= _MIN_MULTI_KEY_SCHEMA_MATCH:
            qualifying.append((recv, is_wire, distinct_keys, items[0][1]))
    if not qualifying:
        return []
    decoded_by_receiver = _decoded_into_classes_by_receiver(
        fn, tuple(recv for recv, _, _, _ in qualifying)
    )
    return [
        DictKeyReadGroupRecord(
            function_name=fn.name,
            receiver_name=recv,
            is_wire_decoded=is_wire,
            read_keys=distinct_keys,
            location=SourceLocation(file_path, lineno, fn.name),
            decoded_into_classes=decoded_by_receiver.get(recv, ()),
        )
        for recv, is_wire, distinct_keys, lineno in qualifying
    ]


_TYPING_WRAPPER_NAMES = frozenset(
    {
        "None",
        "Optional",
        "Union",
        "Any",
        "Final",
        "ClassVar",
        "Annotated",
        "Sequence",
        "Mapping",
        "MutableMapping",
        "MutableSequence",
        "Iterable",
        "Iterator",
        "Callable",
        "Literal",
        "Tuple",
        "List",
        "Dict",
        "Set",
        "FrozenSet",
        "Collection",
        "Type",
        "Generic",
        "Protocol",
        "Self",
    }
)
_NOMINAL_TYPE_NAME_RE = re.compile(r"\b_?[A-Z][A-Za-z0-9_]*\b")
_REPLACE_CALL_ARITY: dict[str, int] = {"replace": 1, "_replace": 0}


def _is_nominal_type_name(name: str) -> bool:
    stripped = name.lstrip("_")
    return bool(stripped) and stripped[0].isupper() and name not in _TYPING_WRAPPER_NAMES


def _annotation_type_names(annotation: ast.expr) -> tuple[str, ...]:
    names = [
        match
        for match in _NOMINAL_TYPE_NAME_RE.findall(ast.unparse(annotation))
        if _is_nominal_type_name(match)
    ]
    return tuple(dict.fromkeys(names))


def _single_annotation_type(annotation: ast.expr) -> str:
    names = _annotation_type_names(annotation)
    return names[0] if len(names) == 1 else ""


def _call_result_type_name(expr: ast.expr) -> str:
    called = ExpressionReference.decoded(expr).called_name
    if called in ("parse_args", "parse_known_args"):
        return "Namespace"
    return called if _is_nominal_type_name(called) else ""


def _resolve_expr_type(
    expr: ast.expr,
    local_types: dict[str, str],
    class_attr_types: dict[str, str],
) -> str:
    ref = ExpressionReference.decoded(expr)
    ident = ref.identifier
    if ident:
        if ident in local_types:
            return local_types[ident]
        return ident if _is_nominal_type_name(ident) else ""
    chain = ref.attribute_chain or ()
    if len(chain) == 2 and chain[0] == "self":
        return class_attr_types.get(chain[1], "")
    return _call_result_type_name(expr)


class _BranchedAttrLoadVisitor(AstNodeVisitor):
    """Collect loaded attribute accesses inside a branch test expression."""

    def __init__(
        self,
        file_path: str,
        local_types: dict[str, str],
        class_attr_types: dict[str, str],
        out: list[tuple[str, str, SourceLocation]],
    ) -> None:
        self._file_path = file_path
        self._local_types = local_types
        self._class_attr_types = class_attr_types
        self._out = out

    def visit_Attribute(self, node: ast.Attribute) -> None:
        is_dunder = node.attr.startswith("__") and node.attr.endswith("__")
        if not is_dunder and LoadContextProbe.is_load_context(node.ctx):
            recv_type = _resolve_expr_type(node.value, self._local_types, self._class_attr_types)
            self._out.append(
                (node.attr, recv_type, SourceLocation(self._file_path, node.lineno, node.attr))
            )
        self.generic_visit(node)


class _ScopeBoundaryFactsVisitor(AstNodeVisitor):
    """Collect local type hints, replace() calls, and branch tests within one scope."""

    def __init__(self, initial_types: dict[str, str]) -> None:
        self.local_types: dict[str, str] = dict(initial_types)
        self.calls: list[ast.Call] = []
        self.branch_tests: list[ast.expr] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ident = ExpressionReference.decoded(node.target).identifier
        if ident:
            ann_type = _single_annotation_type(node.annotation)
            if ann_type:
                self.local_types[ident] = ann_type
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        inferred = _call_result_type_name(node.value)
        if inferred:
            for tgt in single_name_targets(node):
                self.local_types[tgt.id] = inferred
        self.generic_visit(node)

    def _visit_loop(self, node: ast.For | ast.AsyncFor) -> None:
        tgt_id = ExpressionReference.decoded(node.target).identifier
        iter_id = ExpressionReference.decoded(node.iter).identifier
        if tgt_id and iter_id in self.local_types:
            self.local_types.setdefault(tgt_id, self.local_types[iter_id])
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._visit_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_loop(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        self.branch_tests.append(node.test)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.branch_tests.append(node.test)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.branch_tests.append(node.test)
        self.generic_visit(node)


def _record_scope_boundary_facts(
    root_node: ast.AST,
    file_path: str,
    initial_types: dict[str, str],
    class_attr_types: dict[str, str],
    replace_kwarg_writes: list[tuple[str, frozenset[str]]],
    branched_attr_sites: list[tuple[str, str, SourceLocation]],
) -> None:
    visitor = _ScopeBoundaryFactsVisitor(initial_types)
    visitor.visit(root_node)
    for call in visitor.calls:
        kw_names = frozenset(CallKeywords.of(call.keywords).names)
        if not kw_names:
            continue
        func_ref = ExpressionReference.decoded(call.func)
        callee_name = func_ref.terminal_name or ""
        expected_arity = _REPLACE_CALL_ARITY.get(callee_name)
        if expected_arity is None or len(call.args) != expected_arity:
            continue
        resolved = ""
        if call.args:
            resolved = _resolve_expr_type(call.args[0], visitor.local_types, class_attr_types)
        else:
            chain = func_ref.attribute_chain or ()
            if len(chain) == 2:
                resolved = visitor.local_types.get(chain[0], "")
        simple = resolved.rpartition(".")[2] if resolved else ""
        replace_kwarg_writes.append((simple, kw_names))
    attr_visitor = _BranchedAttrLoadVisitor(
        file_path, visitor.local_types, class_attr_types, branched_attr_sites
    )
    for test_expr in visitor.branch_tests:
        attr_visitor.visit(test_expr)


def _collect_class_info(
    stmt: ast.ClassDef,
    *,
    class_symbol: str,
    file_path: str,
    has_reflection_token: bool,
    nominal_schemas: list[NominalSchemaRecord],
    carrier_classes: list[CarrierClassRecord],
    class_bool_flags: list[ClassBoolFlagRecord],
    reflected_owner_symbols: set[str],
    class_field_type_names: list[tuple[str, tuple[str, ...]]],
    class_attr_types_by_symbol: dict[str, dict[str, str]],
) -> bool:
    base_names = {_base_simple_name(base) for base in stmt.bases}
    is_dataclass = _is_dataclass_decorated(stmt.decorator_list)
    is_nominal_record = is_dataclass or bool(base_names & _NOMINAL_RECORD_BASES)
    is_excluded_carrier = bool(base_names & _NON_CARRIER_BASES) or any(
        kw.arg == "declared_name" for kw in stmt.keywords
    )

    instance_fields: list[str] = []
    annotated_fields: list[str] = []
    optional_none_fields: set[str] = set()
    field_type_names: list[str] = []
    attr_types: dict[str, str] = {}
    uses_reflection = False

    for item in stmt.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            name = item.target.id
            if _is_classvar_annotation(item.annotation):
                bval = _bool_constant_value(item.value)
                if bval is not None and _is_classvar_bool_annotation(item.annotation):
                    class_bool_flags.append(
                        ClassBoolFlagRecord(
                            owner_symbol=class_symbol,
                            flag_name=name,
                            bool_value=bval,
                            is_classvar_bool=True,
                            location=SourceLocation(file_path, item.lineno, f"{stmt.name}.{name}"),
                        )
                    )
            elif not (name.startswith("__") and name.endswith("__")):
                instance_fields.append(name)
                annotated_fields.append(name)
                ann_types = _annotation_type_names(item.annotation)
                field_type_names.extend(ann_types)
                if len(ann_types) == 1:
                    attr_types[name] = ann_types[0]
                if _is_none_constant(item.value):
                    optional_none_fields.add(name)
        elif isinstance(item, ast.Assign) and len(item.targets) == 1:
            target = item.targets[0]
            bval = _bool_constant_value(item.value)
            if isinstance(target, ast.Name) and bval is not None:
                if not (target.id.startswith("__") and target.id.endswith("__")):
                    class_bool_flags.append(
                        ClassBoolFlagRecord(
                            owner_symbol=class_symbol,
                            flag_name=target.id,
                            bool_value=bval,
                            is_classvar_bool=False,
                            location=SourceLocation(file_path, item.lineno, f"{stmt.name}.{target.id}"),
                        )
                    )
        elif isinstance(item, ast.FunctionDef) and item.name == "__init__":
            for sub in fast_ast_nodes(item):
                if isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if not isinstance(tgt, ast.Attribute):
                            continue
                        if isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                            if tgt.attr not in instance_fields:
                                instance_fields.append(tgt.attr)

    if has_reflection_token:
        for node in fast_ast_nodes(stmt):
            if isinstance(node, ast.Call) and _base_simple_name(node.func) in _REFLECTION_CALL_NAMES:
                uses_reflection = True
                break
            if isinstance(node, ast.Attribute) and node.attr in ("__dict__", "__dataclass_fields__"):
                uses_reflection = True
                break
    if uses_reflection:
        reflected_owner_symbols.add(class_symbol)
    if field_type_names:
        class_field_type_names.append((class_symbol, tuple(dict.fromkeys(field_type_names))))
    if attr_types:
        class_attr_types_by_symbol[class_symbol] = attr_types

    if is_nominal_record and len(instance_fields) >= _MIN_RECORD_SCHEMA_FIELDS:
        nominal_schemas.append(
            NominalSchemaRecord(
                schema_symbol=class_symbol,
                location=SourceLocation(file_path, stmt.lineno, stmt.name),
                field_names=frozenset(instance_fields),
                optional_none_fields=frozenset(optional_none_fields),
            )
        )

    if len(instance_fields) >= 2:
        carrier_classes.append(
            CarrierClassRecord(
                carrier_symbol=class_symbol,
                location=SourceLocation(file_path, stmt.lineno, stmt.name),
                declared_fields=tuple(dict.fromkeys(instance_fields)),
                is_excluded_carrier=is_excluded_carrier,
                uses_reflection=uses_reflection,
                annotated_fields=tuple(dict.fromkeys(annotated_fields)),
            )
        )

    return is_nominal_record


class IdenBoundaryModuleFamily(CollectedFamily[IdenBoundaryModuleProjection]):
    """Per-module projection for IDEN boundary law detectors (P144-P147)."""

    item_type = IdenBoundaryModuleProjection
    focused_report_local_only = False

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[IdenBoundaryModuleProjection]:
        if is_test_module_path(parsed_module.file_path):
            return []

        source = parsed_module.source
        has_reflection_token = (
            "__dict__" in source
            or "__dataclass_fields__" in source
            or any(token in source for token in _REFLECTION_CALL_NAMES)
        )
        nominal_schemas: list[NominalSchemaRecord] = []
        dict_read_groups: list[DictKeyReadGroupRecord] = []
        carrier_classes: list[CarrierClassRecord] = []
        dead_derived_reads: list[DeadDerivedCarrierReadRecord] = []
        emission_calls: list[RecordEmissionCallRecord] = []
        class_bool_flags: list[ClassBoolFlagRecord] = []
        non_init_attr_writes: set[str] = set()
        attr_load_reads: set[str] = set()
        string_literals: set[str] = set()
        reflected_class_names: set[str] = set()
        reflected_owner_symbols: set[str] = set()
        projected_target_names: set[str] = set()
        replace_kwarg_writes: list[tuple[str, frozenset[str]]] = []
        class_field_type_names: list[tuple[str, tuple[str, ...]]] = []
        class_attr_types_by_symbol: dict[str, dict[str, str]] = {}
        branched_attr_sites: list[tuple[str, str, SourceLocation]] = []

        def visit_body(
            statements: Sequence[ast.stmt],
            class_stack: tuple[str, ...],
            inside_record_class: bool,
        ) -> None:
            enclosing_sym = (
                f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else ""
            )
            enclosing_attr_types = class_attr_types_by_symbol.get(enclosing_sym, {})
            for stmt in statements:
                if isinstance(stmt, ast.ClassDef):
                    next_stack = (*class_stack, stmt.name)
                    class_symbol = f"{parsed_module.module_name}.{'.'.join(next_stack)}"
                    is_rec = _collect_class_info(
                        stmt,
                        class_symbol=class_symbol,
                        file_path=parsed_module.file_path,
                        has_reflection_token=has_reflection_token,
                        nominal_schemas=nominal_schemas,
                        carrier_classes=carrier_classes,
                        class_bool_flags=class_bool_flags,
                        reflected_owner_symbols=reflected_owner_symbols,
                        class_field_type_names=class_field_type_names,
                        class_attr_types_by_symbol=class_attr_types_by_symbol,
                    )
                    visit_body(stmt.body, next_stack, is_rec)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    stmt_nodes = fast_ast_nodes(stmt)
                    initial_types: dict[str, str] = {}
                    if enclosing_sym:
                        initial_types["self"] = enclosing_sym
                        initial_types["cls"] = enclosing_sym
                    for param in ParameterAnnotations.of((*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)).annotated:
                        ann_type = _single_annotation_type(param.annotation)
                        if ann_type:
                            initial_types[param.arg] = ann_type
                    dict_read_groups.extend(
                        _collect_dict_reads_in_function(
                            stmt, stmt_nodes, parsed_module.file_path, inside_record_class
                        )
                    )
                    dead_derived_reads.extend(
                        _collect_dead_derived_reads(stmt, stmt_nodes, parsed_module.file_path)
                    )
                    emission_calls.extend(
                        _collect_emission_calls(stmt, stmt_nodes, parsed_module.file_path)
                    )
                    _record_scope_boundary_facts(
                        stmt,
                        parsed_module.file_path,
                        initial_types,
                        enclosing_attr_types,
                        replace_kwarg_writes,
                        branched_attr_sites,
                    )
                    is_init = bool(class_stack) and stmt.name == "__init__"
                    if not is_init:
                        for sub in stmt_nodes:
                            if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Attribute):
                                non_init_attr_writes.add(sub.target.attr)
                            elif isinstance(sub, ast.Assign):
                                for tgt in sub.targets:
                                    if isinstance(tgt, ast.Attribute):
                                        non_init_attr_writes.add(tgt.attr)
                else:
                    _record_scope_boundary_facts(
                        stmt,
                        parsed_module.file_path,
                        {},
                        enclosing_attr_types,
                        replace_kwarg_writes,
                        branched_attr_sites,
                    )

        visit_body(parsed_module.module.body, (), False)

        mod_nodes = fast_ast_nodes(parsed_module.module)
        for node in mod_nodes:
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                attr_load_reads.add(node.attr)
            elif isinstance(node, ast.Constant):
                val = node.value
                if isinstance(val, str) and val and len(val) <= 64 and " " not in val:
                    string_literals.add(val)
            elif isinstance(node, ast.Call):
                called = _base_simple_name(node.func)
                if called in _REFLECTION_CALL_NAMES and node.args:
                    arg_name = _base_simple_name(node.args[0])
                    if arg_name:
                        reflected_class_names.add(arg_name)
                elif called in DATACLASS_PROJECTOR_CALL_NAMES and node.args:
                    target_name = _base_simple_name(node.args[0])
                    if target_name:
                        projected_target_names.add(target_name)

        unit_scope_sites = tuple(_collect_unit_scope_sites(mod_nodes, parsed_module.file_path))

        return [
            IdenBoundaryModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                nominal_schemas=tuple(nominal_schemas),
                dict_read_groups=tuple(dict_read_groups),
                carrier_classes=tuple(carrier_classes),
                dead_derived_reads=tuple(dead_derived_reads),
                emission_calls=tuple(emission_calls),
                non_init_attr_writes=frozenset(non_init_attr_writes),
                attr_load_reads=frozenset(attr_load_reads),
                string_literals=frozenset(string_literals),
                reflected_class_names=frozenset(reflected_class_names),
                class_bool_flags=tuple(class_bool_flags),
                branched_attr_names=tuple((attr, loc) for attr, _recv, loc in branched_attr_sites),
                unit_scope_sites=unit_scope_sites,
                reflected_owner_symbols=frozenset(reflected_owner_symbols),
                projected_target_names=frozenset(projected_target_names),
                replace_kwarg_writes=tuple(replace_kwarg_writes),
                class_field_type_names=tuple(class_field_type_names),
                branched_attr_sites=tuple(branched_attr_sites),
            )
        ]


def _path_outside_scope(paths: tuple[str, ...], in_scope_paths: frozenset[str]) -> bool:
    return bool(in_scope_paths) and not any(path in in_scope_paths for path in paths)


class _IdenBoundaryDetector(CompactClassIndexMultiProjectionDetector):
    """Shared substrate for IDEN boundary law detectors."""

    supports_focused_report_scope = True
    module_projection_families = (
        IdenBoundaryModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(class_index, projections, in_scope_paths)
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = IdenBoundaryModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    focused_scope_local_only: bool = False

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_modules = tuple(
            module for module in modules.modules if includes_path(module.path)
        )
        in_scope_paths = frozenset(module.file_path for module in in_scope_modules)
        if not in_scope_paths:
            return []
        target_modules = in_scope_modules if self.focused_scope_local_only else modules.modules
        class_index = CompactClassFamilyIndex.from_modules(target_modules)
        CollectedFamilyCacheContext.preload_family_batches(
            target_modules,
            IdenBoundaryModuleFamily,
        )
        projections = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(module, IdenBoundaryModuleFamily)
        )
        return self._build_all(class_index, projections, in_scope_paths)


class StringlyTypedWireReadDetector(_IdenBoundaryDetector):
    """IDEN-3: Flag raw dict subscripting / `.get()` on wire rows when a nominal record declares that schema."""

    detector_id = "stringly_typed_wire_read"

    finding_spec = finding_spec_template(
        PatternId.STRINGLY_TYPED_WIRE_READ,
        "Stringly-typed wire/dict read bypasses an existing nominal record schema",
        "Reading raw string keys via `d[...]` or `d.get(...)` on wire/JSON rows or schema dicts "
        "when a nominal record class already declares those fields silently hides key renames and "
        "wrong-key defaults. Decode once at the boundary into the nominal record and read typed "
        "attributes.",
        "boundary decode into the declared nominal record followed by typed attribute access",
        "raw string-key dict subscripting or `.get()` matching a declared nominal record schema",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        schemas: list[NominalSchemaRecord] = [
            schema for proj in projections for schema in proj.nominal_schemas
        ]
        if not schemas:
            return []

        ancestor_names_by_class: dict[str, set[str]] = defaultdict(set)
        for sym, indexed_cls in class_index.classes_by_symbol.items():
            names = ancestor_names_by_class[indexed_cls.simple_name]
            names.add(indexed_cls.simple_name)
            for anc_sym in class_index.ancestor_symbols(sym):
                anc_cls = class_index.class_for(anc_sym)
                if anc_cls is not None:
                    names.add(anc_cls.simple_name)

        schemas_by_key: dict[str, list[NominalSchemaRecord]] = defaultdict(list)
        for schema in schemas:
            for key in schema.field_names:
                schemas_by_key[key].append(schema)

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths):
                continue
            for group in proj.dict_read_groups:
                read_set = frozenset(group.read_keys)
                best_schema: NominalSchemaRecord | None = None
                best_overlap = 0
                candidate_counts: dict[str, tuple[NominalSchemaRecord, int]] = {}
                for key in read_set:
                    holders = schemas_by_key.get(key, ())
                    if group.is_wire_decoded and len(holders) > _MAX_AMBIGUOUS_WIRE_KEY_CLASSES:
                        continue
                    for schema in holders:
                        prev = candidate_counts.get(schema.schema_symbol)
                        count = (prev[1] + 1) if prev is not None else 1
                        candidate_counts[schema.schema_symbol] = (schema, count)

                for schema, count in candidate_counts.values():
                    if count > best_overlap:
                        best_overlap = count
                        best_schema = schema

                if best_schema is None:
                    continue
                overlap_ratio = best_overlap / len(read_set)
                is_wire_hit = group.is_wire_decoded and best_overlap >= 2
                is_multi_key_hit = (
                    best_overlap >= _MIN_MULTI_KEY_SCHEMA_MATCH
                    and overlap_ratio >= _MIN_SCHEMA_OVERLAP_RATIO
                )
                if not (is_wire_hit or is_multi_key_hit):
                    continue
                if any(
                    best_schema.location.symbol
                    in ancestor_names_by_class.get(cls_name, (cls_name,))
                    for cls_name in group.decoded_into_classes
                ):
                    continue

                keys_preview = ", ".join(repr(k) for k in group.read_keys[:4])
                mode = "wire/JSON-decoded row" if group.is_wire_decoded else "raw dict"
                summary = (
                    f"`{group.function_name}` reads {mode} `{group.receiver_name}` with string keys "
                    f"({keys_preview}) overlapping nominal record `{best_schema.location.symbol}` "
                    f"({best_overlap}/{len(read_set)} keys): decode into `{best_schema.location.symbol}` "
                    "at the boundary and read typed attributes instead of raw dict keys."
                )
                matches.append((summary, (group.location, best_schema.location)))
        return matches


def _inherits_external_framework_base(
    indexed: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    """True when `indexed` or any scanned ancestor inherits a non-builtin base outside the scan."""
    lineage: list[CompactIndexedClass] = [indexed]
    for anc_sym in class_index.ancestor_symbols(indexed.symbol):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is not None:
            lineage.append(anc)
    for cls in lineage:
        non_builtin_declared = sum(
            1
            for base in cls.declared_base_names
            if base.rsplit(".", 1)[-1] not in _BUILTIN_CARRIER_BASES
        )
        resolved_local = sum(
            1 for sym in cls.resolved_base_symbols if sym in class_index.classes_by_symbol
        )
        if non_builtin_declared > resolved_local:
            return True
    return False


class _CarrierFieldBoundaryDetector(_IdenBoundaryDetector):
    """Shared reflection and dataclass-projection field-read helpers for carrier-field detectors."""

    @staticmethod
    def _effective_reflected_symbols(
        class_index: CompactClassFamilyIndex,
        reflected_owner_symbols: frozenset[str],
        reflected_names: frozenset[str],
        field_type_names_by_symbol: dict[str, tuple[str, ...]],
    ) -> frozenset[str]:
        direct: set[str] = set(reflected_owner_symbols)
        symbols_by_simple: dict[str, list[str]] = defaultdict(list)
        for sym in class_index.classes_by_symbol:
            simple = sym.rpartition(".")[2]
            symbols_by_simple[simple].append(sym)
            if simple in reflected_names:
                direct.add(sym)
        if not direct:
            return frozenset()
        effective: set[str] = set(direct)
        work: list[str] = list(direct)
        while work:
            sym = work.pop()
            if sym in class_index.classes_by_symbol:
                for rel in class_index.descendant_symbols(sym):
                    if rel not in effective:
                        effective.add(rel)
                        work.append(rel)
                for rel in class_index.ancestor_symbols(sym):
                    if rel not in effective:
                        effective.add(rel)
                        work.append(rel)
            for type_name in field_type_names_by_symbol.get(sym, ()):
                for target_sym in symbols_by_simple.get(type_name, ()):
                    if target_sym not in effective:
                        effective.add(target_sym)
                        work.append(target_sym)
        return frozenset(effective)

    @staticmethod
    def _projected_field_reads_by_module(
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
    ) -> dict[str, set[str]]:
        if not any(proj.projected_target_names for proj in projections):
            return {}
        fields_by_name: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            for carrier in proj.carrier_classes:
                fields_by_name[carrier.location.symbol].update(carrier.declared_fields)
            for schema in proj.nominal_schemas:
                fields_by_name[schema.location.symbol].update(schema.field_names)
        all_targets = {
            name for proj in projections for name in proj.projected_target_names
        }
        for sym, indexed in class_index.classes_by_symbol.items():
            simple = indexed.qualname.rpartition(".")[2]
            if simple not in all_targets:
                continue
            std_fields = class_index.standard_dataclass_fields(sym)
            if std_fields is not None:
                fields_by_name[simple].update(fname for fname, _owner, _f in std_fields)
        reads_by_attr: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            for target_name in proj.projected_target_names:
                for field_name in fields_by_name.get(target_name, ()):
                    reads_by_attr[field_name].add(proj.module_name)
        return reads_by_attr

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        reflected_names: set[str] = set()
        reflected_owner_symbols: set[str] = set()
        field_type_names_by_symbol: dict[str, tuple[str, ...]] = {}
        for proj in projections:
            reflected_names.update(proj.reflected_class_names)
            reflected_owner_symbols.update(proj.reflected_owner_symbols)
            for owner_sym, type_names in proj.class_field_type_names:
                field_type_names_by_symbol[owner_sym] = type_names
        for proj in projections:
            for carrier in proj.carrier_classes:
                if carrier.uses_reflection or carrier.location.symbol in reflected_names:
                    reflected_owner_symbols.add(carrier.carrier_symbol)
        effective_reflected = self._effective_reflected_symbols(
            class_index,
            frozenset(reflected_owner_symbols),
            frozenset(reflected_names),
            field_type_names_by_symbol,
        )
        projected_reads = self._projected_field_reads_by_module(class_index, projections)
        return self._match_carrier_specs(
            class_index,
            projections,
            in_scope_paths,
            effective_reflected,
            projected_reads,
        )

    @abstractmethod
    def _match_carrier_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
        effective_reflected: frozenset[str],
        projected_reads: dict[str, set[str]],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError


class DroppedCarrierFieldDetector(_CarrierFieldBoundaryDetector):
    """Flag fields accumulated on an intermediate carrier or omitted at record emission."""

    detector_id = "dropped_carrier_field"

    finding_spec = finding_spec_template(
        PatternId.DROPPED_CARRIER_FIELD,
        "Intermediate carrier or emitted record field is computed/declared but dropped downstream",
        "A field written on an intermediate carrier with zero production reads, reduced into a "
        "dead unforwarded local, or declared as an optional `= None` field on an emitted record "
        "that is never passed to the constructor despite matching in-function carrier symbols is "
        "silently dropped. Wire the field into the emitted record or delete the dead computation.",
        "every computed carrier field forwarded into its emitted downstream record or deleted",
        "a dropped carrier field or never-populated emitted record field matching producer symbols",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_carrier_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
        effective_reflected: frozenset[str],
        projected_reads: dict[str, set[str]],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        all_reads: set[str] = set(projected_reads)
        all_writes: set[str] = set()
        all_strings: set[str] = set()
        carrier_fields_by_name: dict[str, list[CarrierClassRecord]] = defaultdict(list)
        schemas_by_simple_name: dict[str, list[NominalSchemaRecord]] = defaultdict(list)
        opt_none_by_symbol: dict[str, frozenset[str]] = {}
        passed_kwargs_by_record: dict[str, set[str]] = defaultdict(set)
        untyped_replace_kwargs: set[str] = set()

        for proj in projections:
            all_reads.update(proj.attr_load_reads)
            all_writes.update(proj.non_init_attr_writes)
            all_strings.update(proj.string_literals)
            for carrier in proj.carrier_classes:
                if carrier.is_excluded_carrier or carrier.uses_reflection:
                    continue
                for field in carrier.declared_fields:
                    carrier_fields_by_name[field].append(carrier)
            for schema in proj.nominal_schemas:
                schemas_by_simple_name[schema.location.symbol].append(schema)
                opt_none_by_symbol[schema.schema_symbol] = schema.optional_none_fields
            for call in proj.emission_calls:
                passed_kwargs_by_record[call.record_name].update(call.passed_kwargs)
            for target_name, kw_names in proj.replace_kwarg_writes:
                if target_name:
                    passed_kwargs_by_record[target_name].update(kw_names)
                else:
                    untyped_replace_kwargs.update(kw_names)


        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths):
                continue

            # Case A: Carrier writes/accumulates a field with zero production reads
            for carrier in proj.carrier_classes:
                if carrier.is_excluded_carrier:
                    continue
                if carrier.carrier_symbol in effective_reflected:
                    continue
                indexed = class_index.classes_by_symbol.get(carrier.carrier_symbol)
                if indexed is not None and indexed.is_abstract:
                    continue
                candidate_fields = (
                    carrier.annotated_fields
                    if indexed is not None
                    and _inherits_external_framework_base(indexed, class_index)
                    else carrier.declared_fields
                )
                read_fields = [f for f in carrier.declared_fields if f in all_reads]
                if not read_fields:
                    continue
                dropped_fields = [
                    f
                    for f in candidate_fields
                    if f in all_writes and f not in all_reads
                ]
                if not dropped_fields:
                    continue
                dropped_list = ", ".join(f"`{f}`" for f in dropped_fields[:4])
                summary = (
                    f"Carrier `{carrier.location.symbol}` writes/accumulates {dropped_list} "
                    "with zero production attribute reads (silently dropped before downstream "
                    "emission): forward into the emitted record or remove the dead field."
                )
                matches.append((summary, (carrier.location,)))

            # Case B: Dead local variable computed from carrier attributes and never read
            for dead in proj.dead_derived_reads:
                matched_carriers = [
                    c
                    for attr in dead.source_attrs
                    if attr in all_writes
                    for c in carrier_fields_by_name.get(attr, ())
                    if not c.carrier_symbol in effective_reflected
                ]
                if not matched_carriers:
                    continue
                carrier = matched_carriers[0]
                attrs_str = ", ".join(f"`{a}`" for a in dead.source_attrs[:3])
                summary = (
                    f"`{dead.function_name}` computes `{dead.local_name}` from carrier "
                    f"`{carrier.location.symbol}` ({attrs_str}) but never reads or forwards "
                    f"`{dead.local_name}` downstream: wire it into the emitted record or delete it."
                )
                matches.append((summary, (dead.location, carrier.location)))

            # Case C: Emitted record declares optional `= None` field never populated anywhere,
            # while the constructing function computes/reads a matching carrier/local symbol
            for call in proj.emission_calls:
                schemas = schemas_by_simple_name.get(call.record_name, ())
                if len(schemas) != 1:
                    continue
                schema = schemas[0]
                populated: set[str] = set(passed_kwargs_by_record.get(call.record_name, ()))
                inherited_opt: set[str] = set(schema.optional_none_fields)
                for anc_sym in class_index.ancestor_symbols(schema.schema_symbol):
                    inherited_opt.update(opt_none_by_symbol.get(anc_sym, ()))
                    populated.update(passed_kwargs_by_record.get(anc_sym.rpartition(".")[2], ()))
                for desc_sym in class_index.descendant_symbols(schema.schema_symbol):
                    populated.update(passed_kwargs_by_record.get(desc_sym.rpartition(".")[2], ()))
                populated_anywhere = populated | all_writes | untyped_replace_kwargs
                for opt_field in sorted(inherited_opt):
                    if opt_field in populated_anywhere:
                        continue
                    if opt_field in proj.string_literals:
                        continue
                    field_tokens = _meaningful_tokens(opt_field)
                    if len(field_tokens) < _MIN_PRODUCER_TOKEN_OVERLAP:
                        continue
                    matching_sym = next(
                        (
                            sym
                            for sym in sorted(call.function_symbols)
                            if sym != opt_field
                            and len(field_tokens & _meaningful_tokens(sym)) >= _MIN_PRODUCER_TOKEN_OVERLAP
                        ),
                        None,
                    )
                    if matching_sym is None:
                        continue
                    summary = (
                        f"`{call.function_name}` emits `{call.record_name}(...)` without passing "
                        f"optional field `{opt_field}` (never populated anywhere in production) "
                        f"despite computing/reading `{matching_sym}` in the same scope: forward "
                        f"`{opt_field}` into `{call.record_name}` or delete the dead field."
                    )
                    matches.append((summary, (call.location, schema.location)))
        return matches


class BarePrimitiveUnitScopeConflationDetector(_IdenBoundaryDetector):
    """IDEN-4: Flag comparisons, ratios, or deltas mixing distinct bare-primitive units or scopes."""

    detector_id = "bare_primitive_unit_scope_conflation"
    focused_scope_local_only = True

    finding_spec = finding_spec_template(
        PatternId.BARE_PRIMITIVE_UNIT_SCOPE_CONFLATION,
        "Bare-primitive comparison, ratio, or delta conflates distinct unit or scope qualifiers",
        "Comparing, dividing, or subtracting two bare `float`/`int` fields or variables carrying "
        "distinct unit suffixes or opposing measurement/split scope qualifiers invites silent unit "
        "or scope conflation. Wrap distinct units and scopes in nominal types with explicit "
        "conversion methods.",
        "distinct nominal unit/scope types with explicit conversion methods",
        "a comparison, ratio, or delta between bare primitives with distinct unit or scope qualifiers",
        (CapabilityTag.UNIT_RATE_COHERENCE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del class_index
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths):
                continue
            for site in proj.unit_scope_sites:
                summary = (
                    f"Bare-primitive `{site.left_name} {site.operator_label} {site.right_name}` "
                    f"mixes {site.mismatch_detail}: introduce distinct nominal unit/scope types "
                    "with explicit conversion instead of comparing bare numbers."
                )
                matches.append((summary, (site.location,)))
        return matches


class BooleanCapabilityPatchDetector(_IdenBoundaryDetector):
    """IDEN-2: Flag `ClassVar[bool]` / class-level boolean opt-out flags on base hierarchies."""

    detector_id = "boolean_capability_patch"

    finding_spec = finding_spec_template(
        PatternId.BOOLEAN_CAPABILITY_PATCH,
        "Base hierarchy boolean opt-out flag patched onto subtypes instead of nominal dispatch",
        "Declaring a `ClassVar[bool]` or class-level boolean flag on a base hierarchy that "
        "subclasses flip and consumers branch on (`if x.<flag>:`) patches around a capability "
        "mismatch instead of modeling distinct nominal subtypes or protocols. Replace the boolean "
        "flag with subtype methods or a dedicated capability protocol.",
        "distinct nominal subtypes or capability protocols without boolean opt-out flags",
        "a base-class boolean flag flipped by subclasses and branched on by consumers",
        (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.CLOSED_FAMILY_DISPATCH),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        flags_by_class: dict[str, dict[str, ClassBoolFlagRecord]] = defaultdict(dict)
        branch_sites_by_attr: dict[str, list[tuple[str, SourceLocation]]] = defaultdict(list)
        for proj in projections:
            for rec in proj.class_bool_flags:
                flags_by_class[rec.owner_symbol][rec.flag_name] = rec
            if proj.branched_attr_sites:
                for attr, recv_type, loc in proj.branched_attr_sites:
                    branch_sites_by_attr[attr].append((recv_type, loc))
            else:
                for attr, loc in proj.branched_attr_names:
                    branch_sites_by_attr[attr].append(("", loc))

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for base_sym in sorted(flags_by_class):
            descendants = class_index.descendant_symbols(base_sym)
            if not descendants:
                continue
            base_cls = class_index.classes_by_symbol.get(base_sym)
            if base_cls is None or is_test_module_path(base_cls.file_path):
                continue
            family_symbols = {base_sym, *descendants}
            family_simple_names = {sym.rpartition(".")[2] for sym in family_symbols}

            for flag_name, base_flag in sorted(flags_by_class[base_sym].items()):
                branch_locs = [
                    loc
                    for recv_type, loc in branch_sites_by_attr.get(flag_name, ())
                    if recv_type in family_symbols or recv_type in family_simple_names
                ]
                if not branch_locs:
                    continue
                flipped_subs = [
                    flags_by_class[desc_sym][flag_name]
                    for desc_sym in sorted(descendants)
                    if flag_name in flags_by_class.get(desc_sym, {})
                    and flags_by_class[desc_sym][flag_name].bool_value != base_flag.bool_value
                ]
                if not flipped_subs:
                    continue
                involved_paths = (
                    base_flag.location.file_path,
                    *(sub.location.file_path for sub in flipped_subs),
                    *(loc.file_path for loc in branch_locs[:3]),
                )
                if _path_outside_scope(involved_paths, in_scope_paths):
                    continue
                summary = (
                    f"Base `{base_cls.simple_name}` declares boolean capability flag `{flag_name}` "
                    f"(default `{base_flag.bool_value}`, flipped in {len(flipped_subs)} subclass(es) "
                    f"and branched on at {len(branch_locs)} site(s)): push the divergent behavior "
                    "onto distinct nominal subtypes or a capability protocol and delete the flag."
                )
                evidence = (
                    base_flag.location,
                    flipped_subs[0].location,
                    branch_locs[0],
                )
                matches.append((summary, evidence))
        return matches



class MisplacedCarrierFieldDetector(_CarrierFieldBoundaryDetector):
    """Flag fields on a lower-layer carrier record whose production readers all live in upper layer(s)."""

    detector_id = "misplaced_carrier_field"
    finding_spec = finding_spec_template(
        PatternId.MISPLACED_CARRIER_FIELD,
        "Lower-layer carrier record parks fields consumed only in upper layer(s)",
        "relocate upper-layer-only fields off the lower-layer carrier record into the upper-layer package(s) that consume them",
        "a carrier record whose own package reads other fields of the record, while one or more declared fields have zero readers in the defining package/stratum and all readers live in distinct upper package(s)/stratum(s)",
        "Parking upper-layer-only fields on a lower-layer carrier record forces lower layers to bridge or erase upper-layer types; relocate the field group to the upper-layer package(s) that actually read it.",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def _match_carrier_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[IdenBoundaryModuleProjection],
        in_scope_paths: frozenset[str],
        effective_reflected: frozenset[str],
        projected_reads: dict[str, set[str]],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        reader_modules_by_attr: dict[str, set[str]] = defaultdict(set)
        for field_name, reader_mods in projected_reads.items():
            reader_modules_by_attr[field_name].update(reader_mods)
        declared_pkgs_by_field: dict[str, set[str]] = defaultdict(set)

        for proj in projections:
            pkg = package_of_module(proj.module_name)
            for attr in proj.attr_load_reads:
                reader_modules_by_attr[attr].add(proj.module_name)
            for carrier in proj.carrier_classes:
                if carrier.is_excluded_carrier or carrier.uses_reflection:
                    continue
                for field in carrier.declared_fields:
                    declared_pkgs_by_field[field].add(pkg or proj.module_name)
            for schema in proj.nominal_schemas:
                for field in schema.field_names:
                    declared_pkgs_by_field[field].add(pkg or proj.module_name)


        stratum_graph: StratumGraph | None = None
        if projections:
            candidate_graph = DeclaredRoot.stratum_graph_for(Path(projections[0].file_path))
            if candidate_graph.has_strata:
                stratum_graph = candidate_graph

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths):
                continue
            owner_pkg = package_of_module(proj.module_name)
            if not owner_pkg:
                continue
            owner_stratum = (
                stratum_graph.stratum_for_module(proj.module_name)
                if stratum_graph is not None
                else None
            )

            for carrier in proj.carrier_classes:
                if carrier.is_excluded_carrier:
                    continue
                if carrier.carrier_symbol in effective_reflected:
                    continue
                indexed = class_index.classes_by_symbol.get(carrier.carrier_symbol)
                if indexed is not None and indexed.is_abstract:
                    continue
                if len(carrier.declared_fields) < 2:
                    continue

                # Require at least one field of this carrier to be read inside its own package
                # so pure DTO/schema modules (e.g. models.py) are not misclassified.
                has_local_read = False
                for field in carrier.declared_fields:
                    for reader_mod in reader_modules_by_attr.get(field, ()):
                        reader_pkg = package_of_module(reader_mod)
                        if reader_pkg == owner_pkg or reader_pkg.startswith(f"{owner_pkg}."):
                            has_local_read = True
                            break
                    if has_local_read:
                        break
                if not has_local_read:
                    continue

                misplaced_fields: list[str] = []
                external_reader_mods: set[str] = set()
                external_reader_pkgs: set[str] = set()
                for field in carrier.declared_fields:
                    if field.startswith("_"):
                        continue
                    readers = reader_modules_by_attr.get(field, set())
                    if not readers:
                        continue
                    field_pkgs: set[str] = set()
                    in_owner_layer = False
                    for reader_mod in readers:
                        reader_pkg = package_of_module(reader_mod)
                        if reader_pkg == owner_pkg or reader_pkg.startswith(f"{owner_pkg}."):
                            in_owner_layer = True
                            break
                        if stratum_graph is not None and owner_stratum is not None:
                            reader_stratum = stratum_graph.stratum_for_module(reader_mod)
                            if reader_stratum is not None and (
                                reader_stratum == owner_stratum
                                or stratum_graph.allows(owner_stratum, reader_stratum)
                            ):
                                in_owner_layer = True
                                break
                        field_pkgs.add(reader_pkg or reader_mod)
                    if in_owner_layer or not field_pkgs:
                        continue
                    # Skip common field names also declared on classes in the consumer packages.
                    if declared_pkgs_by_field.get(field, set()) & field_pkgs:
                        continue
                    misplaced_fields.append(field)
                    external_reader_mods.update(readers)
                    external_reader_pkgs.update(field_pkgs)

                if not misplaced_fields:
                    continue
                fields_preview = ", ".join(f"`{f}`" for f in misplaced_fields[:5])
                if len(misplaced_fields) > 5:
                    fields_preview += f" (+{len(misplaced_fields) - 5} more)"
                pkgs_sorted = sorted(external_reader_pkgs)
                pkgs_preview = ", ".join(f"`{p}`" for p in pkgs_sorted[:4])
                if len(pkgs_sorted) > 4:
                    pkgs_preview += f" (+{len(pkgs_sorted) - 4} more)"
                summary = (
                    f"`{carrier.location.symbol}` (in `{owner_pkg}`) parks field(s) "
                    f"{fields_preview} with zero readers in `{owner_pkg}` — all "
                    f"{len(external_reader_mods)} production reader module(s) live in "
                    f"{pkgs_preview}. Relocate this field group to the upper-layer package(s) "
                    f"rather than bridging it through `{carrier.location.symbol}`."
                )
                matches.append((summary, (carrier.location,)))
        return matches


__all__ = (
    "BarePrimitiveUnitScopeConflationDetector",
    "BooleanCapabilityPatchDetector",
    "CarrierClassRecord",
    "ClassBoolFlagRecord",
    "DeadDerivedCarrierReadRecord",
    "DictKeyReadGroupRecord",
    "DroppedCarrierFieldDetector",
    "MisplacedCarrierFieldDetector",
    "IdenBoundaryModuleFamily",
    "IdenBoundaryModuleProjection",
    "NominalSchemaRecord",
    "RecordEmissionCallRecord",
    "StringlyTypedWireReadDetector",
    "UnitScopeConflationSiteRecord",
)
