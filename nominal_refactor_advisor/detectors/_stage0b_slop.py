"""Stage 0b structural slop detectors (PR #94624).

Four targeted single-module detectors addressing real bugs missed by existing queries:
1. Pseudo-abstract methods (`raise NotImplementedError` without `ABC` + `@abstractmethod`).
2. Silent field-stripping in same-type `@dataclass` factory/transform methods.
3. Intra-class near-duplicate sibling methods executing the same multi-step body.
4. Split-predicate / feature-envy invariant checks pulling multiple scalar bounds out of
   one owner object and re-implementing the same compound comparison across callers.
"""

from __future__ import annotations

import ast
import dataclasses
import typing
from collections import defaultdict
from collections.abc import Iterator, Sequence
from functools import singledispatch

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
    _listed,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef

_ABC_BASE_NAMES = frozenset({"ABC", "ABCMeta", "Protocol"})
_KNOWN_CONCRETE_BASES = frozenset({"object", "Module", "nn.Module", "NamedTuple", "TypedDict"})
_ZERO_ARG_FACTORY_NAMES = frozenset({"empty", "default", "zero", "zeros", "blank", "none", "null"})
_MIN_SIBLING_STMTS = 10
_MIN_SIBLING_LINES = 14
_MIN_SIBLING_JACCARD = 0.72
_MIN_SIBLING_SHARED_SHINGLES = 6


# ---------------------------------------------------------------------------
# Shared @singledispatch AST leaf helpers (zero foreign_type_switch)
# ---------------------------------------------------------------------------


@singledispatch
def _leaf_name(_node: ast.AST) -> str:
    return ""


@_leaf_name.register
def _leaf_name_name(node: ast.Name) -> str:
    return node.id


@_leaf_name.register
def _leaf_name_attr(node: ast.Attribute) -> str:
    return node.attr


@_leaf_name.register
def _leaf_name_call(node: ast.Call) -> str:
    return _leaf_name(node.func)


@singledispatch
def _is_docstring_stmt(_stmt: ast.stmt) -> bool:
    return False


@_is_docstring_stmt.register
def _is_docstring_stmt_expr(stmt: ast.Expr) -> bool:
    return _is_str_constant(stmt.value)


@singledispatch
def _is_str_constant(_expr: ast.expr) -> bool:
    return False


@singledispatch
def _is_str_value(_value: object) -> bool:
    return False


@_is_str_value.register
def _is_str_value_str(_value: str) -> bool:
    return True


@_is_str_constant.register
def _is_str_constant_const(expr: ast.Constant) -> bool:
    return _is_str_value(expr.value)


@singledispatch
def _is_not_implemented_raise(_stmt: ast.stmt) -> bool:
    return False


@_is_not_implemented_raise.register
def _is_not_implemented_raise_stmt(stmt: ast.Raise) -> bool:
    if stmt.exc is None:
        return False
    return _leaf_name(stmt.exc) == "NotImplementedError"


@singledispatch
def _collect_class_defs(_node: ast.AST, _prefix: tuple[str, ...], _out: list[tuple[str, ast.ClassDef]]) -> None:
    return None


@_collect_class_defs.register
def _collect_class_defs_module(
    node: ast.Module,
    prefix: tuple[str, ...],
    out: list[tuple[str, ast.ClassDef]],
) -> None:
    for stmt in node.body:
        _collect_class_defs(stmt, prefix, out)


@_collect_class_defs.register
def _collect_class_defs_cls(
    node: ast.ClassDef,
    prefix: tuple[str, ...],
    out: list[tuple[str, ast.ClassDef]],
) -> None:
    qual = ".".join((*prefix, node.name))
    out.append((qual, node))
    next_prefix = (*prefix, node.name)
    for stmt in node.body:
        _collect_class_defs(stmt, next_prefix, out)


@singledispatch
def _append_method(_stmt: ast.stmt, _out: list[_FunctionNode]) -> None:
    return None


@_append_method.register(ast.FunctionDef)
@_append_method.register(ast.AsyncFunctionDef)
def _append_method_fn(stmt: _FunctionNode, out: list[_FunctionNode]) -> None:
    out.append(stmt)


def _class_methods(cls_node: ast.ClassDef) -> list[_FunctionNode]:
    methods: list[_FunctionNode] = []
    for stmt in cls_node.body:
        _append_method(stmt, methods)
    return methods


def _class_has_abc_contract(cls_node: ast.ClassDef) -> bool:
    for base in cls_node.bases:
        if _leaf_name(base) in _ABC_BASE_NAMES:
            return True
    for kw in cls_node.keywords:
        if kw.arg == "metaclass" and _leaf_name(kw.value) == "ABCMeta":
            return True
    return False


def _class_has_only_known_concrete_or_empty_bases(cls_node: ast.ClassDef) -> bool:
    if not cls_node.bases:
        return True
    return all(_leaf_name(base) in _KNOWN_CONCRETE_BASES for base in cls_node.bases)


# ---------------------------------------------------------------------------
# 1. Pseudo-abstract methods
# ---------------------------------------------------------------------------


def _make_site(
    file_path: str,
    lineno: int,
    symbol: str,
    group: str,
    detail: tuple[str, ...],
) -> RestatingSite:
    return RestatingSite(
        file_path=file_path,
        lineno=lineno,
        symbol=symbol,
        group=group,
        detail=detail,
    )


class PseudoAbstractMethodSiteFamily(RestatingSiteFamily):
    """Collect methods raising `NotImplementedError` without an enforced `ABC` + `@abstractmethod`."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        if "NotImplementedError" not in parsed_module.source:
            return
        classes: list[tuple[str, ast.ClassDef]] = []
        _collect_class_defs(parsed_module.module, (), classes)
        for qual, cls_node in classes:
            has_abc = _class_has_abc_contract(cls_node)
            concrete_only_bases = _class_has_only_known_concrete_or_empty_bases(cls_node)
            for method in _class_methods(cls_node):
                body = [stmt for stmt in method.body if not _is_docstring_stmt(stmt)]
                if len(body) != 1 or not _is_not_implemented_raise(body[0]):
                    continue
                dec_names = {_leaf_name(d) for d in method.decorator_list}
                has_abstract_dec = "abstractmethod" in dec_names
                if has_abstract_dec and (has_abc or not concrete_only_bases):
                    continue
                reason = (
                    "missing @abstractmethod"
                    if not has_abstract_dec
                    else "decorated @abstractmethod on non-ABC class"
                )
                yield _make_site(
                    parsed_module.file_path,
                    method.lineno,
                    f"{qual}.{method.name}",
                    reason,
                    (f"{qual}.{method.name}: {reason}",),
                )


class PseudoAbstractMethodDetector(SingleFamilyRestatedFactDetector):
    """Method raises `NotImplementedError` without enforced `ABC` + `@abstractmethod`."""

    module_projection_family = PseudoAbstractMethodSiteFamily

    restated = RestatedFact(
        fact=(
            "This method raises `NotImplementedError` without an enforced `ABC` + `@abstractmethod` "
            "contract: concrete subclasses that forget to override it instantiate cleanly and only "
            "crash later at runtime."
        ),
        owner=(
            "Inherit from `abc.ABC` (or `metaclass=ABCMeta`) and decorate the abstract method with "
            "`@abstractmethod` so missing overrides fail immediately on instantiation."
        ),
        factoring=(
            "Add `ABC` to the base class list and `@abstractmethod` on the method declaration "
            "(keeping `@property` / `@classmethod` / `@staticmethod` outermost)."
        ),
    )
    finding_spec = restated.spec(
        PatternId.PSEUDO_ABSTRACT_METHOD,
        "Pseudo-abstract method without enforced ABC + @abstractmethod",
        "enforced `ABC` base with `@abstractmethod`",
        "method body only raises `NotImplementedError` without `ABC` + `@abstractmethod`",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        reasons = _listed(site.group for site in sites)
        return (
            f"`{symbol}` raises `NotImplementedError` ({reasons}) — "
            "missing overrides will not fail at instantiation time."
        )


# ---------------------------------------------------------------------------
# 2. Silent field-stripping in same-type dataclass factories/transforms
# ---------------------------------------------------------------------------


def _is_dataclass_class(cls_node: ast.ClassDef) -> bool:
    return any(_leaf_name(dec) == "dataclass" for dec in cls_node.decorator_list)


@singledispatch
def _is_init_false_call(_expr: ast.expr) -> bool:
    return False


_DC_FIELD_FN = dataclasses.field.__name__
_DC_DEFAULT_KWS: frozenset[str] = frozenset(dataclasses.field.__code__.co_varnames[:2])
_DC_NON_FIELD_TYPES: frozenset[str] = frozenset(
    (str(typing.ClassVar).rsplit(".", 1)[-1], dataclasses.InitVar.__name__)
)


def _is_dc_field_call(expr: ast.Call) -> bool:
    return _leaf_name(expr.func) == _DC_FIELD_FN


@_is_init_false_call.register
def _is_init_false_call_call(expr: ast.Call) -> bool:
    if not _is_dc_field_call(expr):
        return False
    for kw in expr.keywords:
        if kw.arg == "init" and _is_false_constant(kw.value):
            return True
    return False


@singledispatch
def _is_false_constant(_expr: ast.expr) -> bool:
    return False


@_is_false_constant.register
def _is_false_constant_const(expr: ast.Constant) -> bool:
    return expr.value is False


@singledispatch
def _field_has_default(_expr: ast.expr) -> bool:
    return True


@_field_has_default.register
def _field_has_default_call(expr: ast.Call) -> bool:
    if not _is_dc_field_call(expr):
        return True
    return any(kw.arg in _DC_DEFAULT_KWS for kw in expr.keywords)


@singledispatch
def _is_classvar_or_initvar(_ann: ast.expr) -> bool:
    return _leaf_name(_ann) in _DC_NON_FIELD_TYPES


@_is_classvar_or_initvar.register
def _is_classvar_or_initvar_sub(ann: ast.Subscript) -> bool:
    return _leaf_name(ann.value) in _DC_NON_FIELD_TYPES


@singledispatch
def _record_dataclass_field(
    _stmt: ast.stmt,
    _required: list[str],
    _defaulted: list[str],
) -> None:
    return None


@_record_dataclass_field.register
def _record_dataclass_field_ann(
    stmt: ast.AnnAssign,
    required: list[str],
    defaulted: list[str],
) -> None:
    name = _leaf_name(stmt.target)
    if not name or _is_classvar_or_initvar(stmt.annotation):
        return
    values = optional_values(stmt)
    if not values:
        required.append(name)
        return
    val = values[0]
    if _is_init_false_call(val):
        return
    if _field_has_default(val):
        defaulted.append(name)
    else:
        required.append(name)


@singledispatch
def _collect_same_type_calls(
    node: ast.AST,
    cls_name: str,
    out: list[ast.Call],
) -> None:
    for child in ast.iter_child_nodes(node):
        _collect_same_type_calls(child, cls_name, out)


@_collect_same_type_calls.register
def _collect_same_type_calls_call(
    node: ast.Call,
    cls_name: str,
    out: list[ast.Call],
) -> None:
    callee = _leaf_name(node.func)
    if callee in {"cls", cls_name}:
        out.append(node)
    for child in ast.iter_child_nodes(node):
        _collect_same_type_calls(child, cls_name, out)


class DataclassFactoryOmitsDefaultedFieldSiteFamily(RestatingSiteFamily):
    """Collect same-type dataclass factories/transforms that silently omit defaulted fields."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        if "dataclass" not in parsed_module.source:
            return
        classes: list[tuple[str, ast.ClassDef]] = []
        _collect_class_defs(parsed_module.module, (), classes)
        for qual, cls_node in classes:
            if not _is_dataclass_class(cls_node):
                continue
            required: list[str] = []
            defaulted: list[str] = []
            for stmt in cls_node.body:
                _record_dataclass_field(stmt, required, defaulted)
            if not defaulted or (len(required) + len(defaulted)) < 2:
                continue
            defaulted_set = set(defaulted)
            for method in _class_methods(cls_node):
                if method.name.startswith("__") and method.name.endswith("__"):
                    continue
                if method.name in _ZERO_ARG_FACTORY_NAMES:
                    continue
                calls: list[ast.Call] = []
                for stmt in method.body:
                    _collect_same_type_calls(stmt, cls_node.name, calls)
                for call in calls:
                    if call.args:
                        continue
                    if not all(kw.arg for kw in call.keywords):
                        continue
                    provided = {kw.arg for kw in call.keywords if kw.arg}
                    if not provided:
                        continue
                    omitted = sorted(defaulted_set - provided)
                    if not omitted:
                        continue
                    yield _make_site(
                        parsed_module.file_path,
                        call.lineno,
                        f"{qual}.{method.name}",
                        ", ".join(omitted),
                        (f"omits {", ".join(omitted)}",),
                    )


class DataclassFactoryOmitsDefaultedFieldDetector(SingleFamilyRestatedFactDetector):
    """Same-type dataclass factory/transform omits declared defaulted fields."""

    module_projection_family = DataclassFactoryOmitsDefaultedFieldSiteFamily

    restated = RestatedFact(
        fact=(
            "This same-type `@dataclass` factory or transform constructs the class by keyword "
            "arguments while silently omitting one or more declared defaulted fields, reverting "
            "them to defaults and risking invariant drift."
        ),
        owner=(
            "Same-type dataclass builders and transforms should explicitly pass every declared "
            "field or derive from `self` via `dataclasses.replace(self, ...)`."
        ),
        factoring=(
            "Pass the omitted defaulted field(s) explicitly in the `cls(...)` / `Class(...)` call, "
            "or use `dataclasses.replace(self, ...)` for instance transforms."
        ),
    )
    finding_spec = restated.spec(
        PatternId.DATACLASS_FACTORY_OMITS_DEFAULTED_FIELD,
        "Same-type dataclass factory silently omits defaulted field(s)",
        "explicit forwarding of all dataclass fields or `dataclasses.replace(...)`",
        "same-type keyword constructor omits declared defaulted field(s)",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.AUTHORITATIVE_DISPATCH),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        fields = _listed(site.group for site in sites)
        return (
            f"`{symbol}` constructs its own dataclass while omitting defaulted field(s) {fields} — "
            "this silently drops those fields back to defaults."
        )


# ---------------------------------------------------------------------------
# 3. Intra-class near-duplicate sibling methods
# ---------------------------------------------------------------------------


@singledispatch
def _node_shape_token(node: ast.AST) -> str:
    return type(node).__name__


@_node_shape_token.register
def _node_shape_token_attr(node: ast.Attribute) -> str:
    return f"Attr:{node.attr}"


@_node_shape_token.register
def _node_shape_token_call(node: ast.Call) -> str:
    name = _leaf_name(node.func)
    return f"Call:{name}" if name else "Call"


@_node_shape_token.register
def _node_shape_token_cmp(node: ast.Compare) -> str:
    ops = ",".join(type(op).__name__ for op in node.ops)
    return f"Cmp:{ops}"


def _method_shape_shingles(method: _FunctionNode) -> set[tuple[str, str, str]]:
    tokens: list[str] = []
    for stmt in method.body:
        if _is_docstring_stmt(stmt):
            continue
        for node in ast.walk(stmt):
            tokens.append(_node_shape_token(node))
    if len(tokens) < 3:
        return set()
    return {(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2)}


@singledispatch
def _is_counted_stmt(_node: ast.AST) -> bool:
    return False


for _stmt_cls in (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Return,
    ast.Expr,
    ast.With,
    ast.AsyncWith,
    ast.Try,
):
    _is_counted_stmt.register(_stmt_cls)(lambda _node: True)


def _method_statement_count(method: _FunctionNode) -> int:
    count = 0
    for stmt in method.body:
        if _is_docstring_stmt(stmt):
            continue
        count += 1
        for child in ast.walk(stmt):
            if _is_counted_stmt(child):
                count += 1
    return count


def _method_span_lines(method: _FunctionNode) -> int:
    end = method.end_lineno or method.lineno
    return end - method.lineno + 1


class IntraClassNearDuplicateSiblingSiteFamily(RestatingSiteFamily):
    """Collect pairs of substantial sibling methods on the same class with near-identical bodies."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        classes: list[tuple[str, ast.ClassDef]] = []
        _collect_class_defs(parsed_module.module, (), classes)
        for qual, cls_node in classes:
            candidates: list[tuple[_FunctionNode, set[tuple[str, str, str]]]] = []
            for method in _class_methods(cls_node):
                if method.name.startswith("__") and method.name.endswith("__"):
                    continue
                if _method_span_lines(method) < _MIN_SIBLING_LINES:
                    continue
                if _method_statement_count(method) < _MIN_SIBLING_STMTS:
                    continue
                shingles = _method_shape_shingles(method)
                if len(shingles) < _MIN_SIBLING_SHARED_SHINGLES:
                    continue
                candidates.append((method, shingles))
            for idx, (m_a, sh_a) in enumerate(candidates):
                for m_b, sh_b in candidates[idx + 1 :]:
                    union_len = len(sh_a | sh_b)
                    if union_len == 0:
                        continue
                    shared = len(sh_a & sh_b)
                    jaccard = shared / union_len
                    min_len = min(len(sh_a), len(sh_b))
                    overlap_min = shared / min_len if min_len else 0.0
                    is_match = (
                        shared >= _MIN_SIBLING_SHARED_SHINGLES and jaccard >= _MIN_SIBLING_JACCARD
                    ) or (shared >= 12 and jaccard >= 0.48 and overlap_min >= 0.65)
                    if is_match:
                        pct = round(jaccard * 100)
                        yield _make_site(
                            parsed_module.file_path,
                            m_a.lineno,
                            f"{qual}.{m_a.name}",
                            f"{m_b.name} ({pct}% structural overlap)",
                            (f"matches {m_b.name} ({pct}%)",),
                        )


class IntraClassNearDuplicateSiblingDetector(SingleFamilyRestatedFactDetector):
    """Sibling methods on the same class duplicate the same multi-step state machine."""

    module_projection_family = IntraClassNearDuplicateSiblingSiteFamily

    restated = RestatedFact(
        fact=(
            "These sibling methods on the same class execute near-identical multi-step control "
            "flow and attribute operations, so fixes to one branch silently drift from the other."
        ),
        owner=(
            "Parameterize the shared state machine into one private helper on the class and let "
            "each sibling supply only the varying step or input adapter."
        ),
        factoring=(
            "Extract the shared multi-step body into one helper method on the class and delegate "
            "both sibling methods to it."
        ),
    )
    finding_spec = restated.spec(
        PatternId.INTRA_CLASS_NEAR_DUPLICATE_SIBLING_METHODS,
        "Intra-class near-duplicate sibling methods",
        "single parameterized helper method on the class",
        "two substantial sibling methods share >=72% structural AST shape",
        (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        peers = _listed(site.group for site in sites)
        return (
            f"`{symbol}` duplicates the control-flow body of sibling method(s) {peers} — "
            "parameterize the shared state machine into one helper."
        )


# ---------------------------------------------------------------------------
# 4. Split-predicate / feature-envy invariant checks
# ---------------------------------------------------------------------------


@singledispatch
def _bound_source_pair(_expr: ast.AST) -> tuple[str, str] | None:
    return None


@_bound_source_pair.register
def _bound_source_pair_attr(expr: ast.Attribute) -> tuple[str, str] | None:
    recv = _leaf_name(expr.value)
    if recv and recv not in {"self", "cls"}:
        return recv, expr.attr
    return None


@_bound_source_pair.register
def _bound_source_pair_call(expr: ast.Call) -> tuple[str, str] | None:
    return _bound_source_pair(expr.func)


@singledispatch
def _record_bound_binding(
    _stmt: ast.AST,
    _bindings: dict[str, tuple[str, str]],
) -> None:
    return None


@_record_bound_binding.register
def _record_bound_binding_assign(
    stmt: ast.Assign,
    bindings: dict[str, tuple[str, str]],
) -> None:
    pair = _bound_source_pair(stmt.value)
    if pair is None:
        return
    for target in stmt.targets:
        name = _leaf_name(target)
        if name:
            bindings[name] = pair


@_record_bound_binding.register
def _record_bound_binding_ann(
    stmt: ast.AnnAssign,
    bindings: dict[str, tuple[str, str]],
) -> None:
    values = optional_values(stmt)
    if not values:
        return
    pair = _bound_source_pair(values[0])
    if pair is None:
        return
    name = _leaf_name(stmt.target)
    if name:
        bindings[name] = pair


def _collect_bound_sources_in_expr(
    expr: ast.AST,
    bindings: dict[str, tuple[str, str]],
    order_aliases: dict[str, tuple[tuple[str, str], ...]],
    out: dict[str, set[str]],
) -> None:
    for node in ast.walk(expr):
        pair = _bound_source_pair(node)
        if pair is not None:
            recv, attr = pair
            out[recv].add(attr)
        else:
            name = _leaf_name(node)
            if name and name in bindings:
                recv, attr = bindings[name]
                out[recv].add(attr)
            elif name and name in order_aliases:
                for recv, attr in order_aliases[name]:
                    out[recv].add(attr)


@singledispatch
def _is_order_compare(_node: ast.AST) -> bool:
    return False


@_is_order_compare.register
def _is_order_compare_cmp(node: ast.Compare) -> bool:
    return any(type(op).__name__ in {"Gt", "GtE", "Lt", "LtE"} for op in node.ops)


def _contains_order_compare(
    expr: ast.AST,
    order_aliases: dict[str, tuple[tuple[str, str], ...]],
) -> bool:
    for node in ast.walk(expr):
        if _is_order_compare(node):
            return True
        name = _leaf_name(node)
        if name and name in order_aliases:
            return True
    return False


@singledispatch
def _record_order_alias(
    _stmt: ast.AST,
    _bindings: dict[str, tuple[str, str]],
    _order_aliases: dict[str, tuple[tuple[str, str], ...]],
) -> None:
    return None


@_record_order_alias.register
def _record_order_alias_assign(
    stmt: ast.Assign,
    bindings: dict[str, tuple[str, str]],
    order_aliases: dict[str, tuple[tuple[str, str], ...]],
) -> None:
    if not _contains_order_compare(stmt.value, order_aliases):
        return
    by_recv: dict[str, set[str]] = defaultdict(set)
    _collect_bound_sources_in_expr(stmt.value, bindings, order_aliases, by_recv)
    pairs = tuple(
        (recv, attr)
        for recv, attrs in sorted(by_recv.items())
        for attr in sorted(attrs)
    )
    if not pairs:
        return
    for target in stmt.targets:
        name = _leaf_name(target)
        if name:
            order_aliases[name] = pairs


@singledispatch
def _collect_compound_predicates(
    node: ast.AST,
    bindings: dict[str, tuple[str, str]],
    order_aliases: dict[str, tuple[tuple[str, str], ...]],
    out: list[tuple[int, str, tuple[str, ...]]],
) -> None:
    for child in ast.iter_child_nodes(node):
        _collect_compound_predicates(child, bindings, order_aliases, out)


@_collect_compound_predicates.register
def _collect_compound_predicates_boolop(
    node: ast.BoolOp,
    bindings: dict[str, tuple[str, str]],
    order_aliases: dict[str, tuple[tuple[str, str], ...]],
    out: list[tuple[int, str, tuple[str, ...]]],
) -> None:
    order_branches = [val for val in node.values if _contains_order_compare(val, order_aliases)]
    if len(order_branches) >= 2:
        by_recv: dict[str, set[str]] = defaultdict(set)
        for branch_expr in order_branches:
            _collect_bound_sources_in_expr(branch_expr, bindings, order_aliases, by_recv)
        for recv, attrs in by_recv.items():
            if len(attrs) >= 2:
                out.append((node.lineno, recv, tuple(sorted(attrs))))
    for child in ast.iter_child_nodes(node):
        _collect_compound_predicates(child, bindings, order_aliases, out)


def _iter_module_functions(module: ast.Module) -> Iterator[tuple[str, _FunctionNode]]:
    for stmt in module.body:
        methods: list[_FunctionNode] = []
        _append_method(stmt, methods)
        for fn in methods:
            yield fn.name, fn
    classes: list[tuple[str, ast.ClassDef]] = []
    _collect_class_defs(module, (), classes)
    for qual, cls_node in classes:
        for method in _class_methods(cls_node):
            yield f"{qual}.{method.name}", method


class SplitPredicateFeatureEnvySiteFamily(RestatingSiteFamily):
    """Collect repeated inline compound bound checks pulling >=2 scalar bounds from one owner."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        # Group occurrences by the sorted tuple of extracted bound-accessor names.
        by_attr_sig: dict[tuple[str, ...], list[tuple[int, str, str]]] = defaultdict(list)
        for qual_fn, fn_node in _iter_module_functions(parsed_module.module):
            bindings: dict[str, tuple[str, str]] = {}
            order_aliases: dict[str, tuple[tuple[str, str], ...]] = {}
            for node in ast.walk(fn_node):
                _record_bound_binding(node, bindings)
            for node in ast.walk(fn_node):
                _record_order_alias(node, bindings, order_aliases)
            hits: list[tuple[int, str, tuple[str, ...]]] = []
            _collect_compound_predicates(fn_node, bindings, order_aliases, hits)
            seen_in_fn: set[tuple[str, ...]] = set()
            for lineno, recv, attrs in hits:
                if attrs in seen_in_fn:
                    continue
                seen_in_fn.add(attrs)
                by_attr_sig[attrs].append((lineno, qual_fn, recv))
        for attrs, occurrences in by_attr_sig.items():
            if len(occurrences) < 2:
                continue
            attr_label = ", ".join(attrs)
            for lineno, qual_fn, recv in occurrences:
                yield _make_site(
                    parsed_module.file_path,
                    lineno,
                    qual_fn,
                    f"{recv}.{{{attr_label}}} ({len(occurrences)} callers)",
                    (f"inline predicate over {recv}.{{{attr_label}}}",),
                )


class SplitPredicateFeatureEnvyDetector(SingleFamilyRestatedFactDetector):
    """Multiple callers extract >=2 bounds from one owner and re-implement the same check inline."""

    module_projection_family = SplitPredicateFeatureEnvySiteFamily

    restated = RestatedFact(
        fact=(
            "Multiple callers pull the same scalar bounds out of one owner object and re-implement "
            "the same compound comparison inline instead of asking the owner via one predicate."
        ),
        owner=(
            "Move the compound bound check into a single predicate method on the owner type so "
            "new invariants (such as a second cap dimension) apply everywhere automatically."
        ),
        factoring=(
            "Add one predicate method on the owner object (e.g. `caps.exceeds(...)` / `caps.fits(...)`) "
            "and replace each inline compound comparison across callers with a call to it."
        ),
    )
    finding_spec = restated.spec(
        PatternId.SPLIT_PREDICATE_FEATURE_ENVY,
        "Split-predicate / feature-envy invariant check across callers",
        "single predicate method on the bound-owning object",
        "multiple callers extract >=2 scalar bounds from one receiver and re-implement compound comparison",
        (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        groups = _listed(site.group for site in sites)
        return (
            f"`{symbol}` re-implements a compound bound predicate inline over {groups} — "
            "move the check to one predicate method on the owner."
        )


__all__ = [
    "DataclassFactoryOmitsDefaultedFieldDetector",
    "DataclassFactoryOmitsDefaultedFieldSiteFamily",
    "IntraClassNearDuplicateSiblingDetector",
    "IntraClassNearDuplicateSiblingSiteFamily",
    "PseudoAbstractMethodDetector",
    "PseudoAbstractMethodSiteFamily",
    "SplitPredicateFeatureEnvyDetector",
    "SplitPredicateFeatureEnvySiteFamily",
]
