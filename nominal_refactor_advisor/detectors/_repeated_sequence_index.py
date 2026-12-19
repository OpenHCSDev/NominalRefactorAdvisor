"""Detect repeated `<outer_seq>.index(<loop_var>)` scans inside loops and comprehensions."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from functools import singledispatch

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    PerModuleIssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import ObservationTag

_MAX_TRIVIAL_LITERAL_LEN = 4


@dataclass(frozen=True)
class _IndexHit:
    line: int
    receiver_expr: str
    arg_expr: str
    loop_vars: tuple[str, ...]


@singledispatch
def _is_load_ctx(_ctx: ast.expr_context) -> bool:
    return False


@_is_load_ctx.register(ast.Load)
def _is_load_ctx_load(_ctx: ast.Load) -> bool:
    return True


@singledispatch
def _is_str_value(_value: object) -> bool:
    return False


@_is_str_value.register(str)
def _is_str_value_str(_value: str) -> bool:
    return True


@singledispatch
def _collect_loaded_name(_node: ast.AST, _out: set[str]) -> None:
    return


@_collect_loaded_name.register(ast.Name)
def _collect_loaded_name_ident(node: ast.Name, out: set[str]) -> None:
    if _is_load_ctx(node.ctx):
        out.add(node.id)


def _loaded_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        _collect_loaded_name(child, names)
    return names


@singledispatch
def _collect_target_name(_node: ast.AST, _out: set[str]) -> None:
    return


@_collect_target_name.register(ast.Name)
def _collect_target_name_ident(node: ast.Name, out: set[str]) -> None:
    out.add(node.id)


def _target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        _collect_target_name(child, names)
    return names


@singledispatch
def _is_trivial_literal_receiver(_node: ast.expr) -> bool:
    return False


@_is_trivial_literal_receiver.register(ast.Tuple)
@_is_trivial_literal_receiver.register(ast.List)
@_is_trivial_literal_receiver.register(ast.Set)
def _is_trivial_seq_receiver(node: ast.Tuple | ast.List | ast.Set) -> bool:
    return len(node.elts) <= _MAX_TRIVIAL_LITERAL_LEN


@_is_trivial_literal_receiver.register(ast.Constant)
def _is_trivial_const_receiver(node: ast.Constant) -> bool:
    return _is_str_value(node.value)


@singledispatch
def _attr_owner_text(_expr: ast.expr) -> str | None:
    return None


@_attr_owner_text.register(ast.Attribute)
def _attr_owner_text_attr(expr: ast.Attribute) -> str | None:
    return ast.unparse(expr)


@singledispatch
def _is_membership_op(_op: ast.cmpop) -> bool:
    return False


@_is_membership_op.register(ast.In)
@_is_membership_op.register(ast.NotIn)
def _is_membership_op_hit(_op: ast.In | ast.NotIn) -> bool:
    return True


def _record_attr_owner(expr: ast.expr, owners: list[str], seen: set[str]) -> None:
    text = _attr_owner_text(expr)
    if text is not None and text not in seen:
        seen.add(text)
        owners.append(text)


@singledispatch
def _record_map_owner_node(_node: ast.AST, _owners: list[str], _seen: set[str]) -> None:
    return


@_record_map_owner_node.register(ast.Subscript)
def _record_map_owner_subscript(node: ast.Subscript, owners: list[str], seen: set[str]) -> None:
    if _is_load_ctx(node.ctx):
        _record_attr_owner(node.value, owners, seen)


@_record_map_owner_node.register(ast.Call)
def _record_map_owner_call(node: ast.Call, owners: list[str], seen: set[str]) -> None:
    if not node.args:
        return
    receiver = _named_attr_receiver(node.func, "get")
    if receiver is not None:
        _record_attr_owner(receiver, owners, seen)


@_record_map_owner_node.register(ast.Compare)
def _record_map_owner_compare(node: ast.Compare, owners: list[str], seen: set[str]) -> None:
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return
    if _is_membership_op(node.ops[0]):
        _record_attr_owner(node.comparators[0], owners, seen)


def _nearby_map_owners(scope: ast.AST) -> tuple[str, ...]:
    """Find dict/map owners already indexed or queried with `.get(...)` or `in` in the same scope."""
    owners: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(scope):
        _record_map_owner_node(node, owners, seen)
    return tuple(owners)


@singledispatch
def _named_attr_receiver(_expr: ast.expr, _attr: str) -> ast.expr | None:
    return None


@_named_attr_receiver.register(ast.Attribute)
def _named_attr_receiver_attr(expr: ast.Attribute, attr: str) -> ast.expr | None:
    return expr.value if expr.attr == attr else None


def _extract_index_hit(node: ast.Call, active_loop_vars: frozenset[str]) -> _IndexHit | None:
    if not active_loop_vars or not node.args:
        return None
    receiver = _named_attr_receiver(node.func, "index")
    if receiver is None or _is_trivial_literal_receiver(receiver):
        return None
    if _loaded_names(receiver) & active_loop_vars:
        return None
    matched = sorted(_loaded_names(node.args[0]) & active_loop_vars)
    if not matched:
        return None
    return _IndexHit(
        line=node.lineno,
        receiver_expr=ast.unparse(receiver),
        arg_expr=ast.unparse(node.args[0]),
        loop_vars=tuple(matched),
    )


def _walk_generators(
    generators: Sequence[ast.comprehension],
    active_loop_vars: frozenset[str],
    out: list[_IndexHit],
) -> frozenset[str]:
    cur = active_loop_vars
    for gen in generators:
        _collect_loop_index_hits(gen.iter, cur, out)
        cur = cur | _target_names(gen.target)
        for cond in gen.ifs:
            _collect_loop_index_hits(cond, cur, out)
    return cur


@singledispatch
def _collect_loop_index_hits(
    node: ast.AST,
    active_loop_vars: frozenset[str],
    out: list[_IndexHit],
) -> None:
    for child in ast.iter_child_nodes(node):
        _collect_loop_index_hits(child, active_loop_vars, out)


@_collect_loop_index_hits.register(ast.For)
@_collect_loop_index_hits.register(ast.AsyncFor)
def _collect_loop_index_for(
    node: ast.For | ast.AsyncFor,
    active_loop_vars: frozenset[str],
    out: list[_IndexHit],
) -> None:
    _collect_loop_index_hits(node.iter, active_loop_vars, out)
    inner_vars = active_loop_vars | _target_names(node.target)
    for stmt in node.body:
        _collect_loop_index_hits(stmt, inner_vars, out)
    for stmt in node.orelse:
        _collect_loop_index_hits(stmt, active_loop_vars, out)


@_collect_loop_index_hits.register(ast.ListComp)
@_collect_loop_index_hits.register(ast.SetComp)
@_collect_loop_index_hits.register(ast.GeneratorExp)
def _collect_loop_index_comp(
    node: ast.ListComp | ast.SetComp | ast.GeneratorExp,
    active_loop_vars: frozenset[str],
    out: list[_IndexHit],
) -> None:
    cur = _walk_generators(node.generators, active_loop_vars, out)
    _collect_loop_index_hits(node.elt, cur, out)


@_collect_loop_index_hits.register(ast.DictComp)
def _collect_loop_index_dictcomp(
    node: ast.DictComp,
    active_loop_vars: frozenset[str],
    out: list[_IndexHit],
) -> None:
    cur = _walk_generators(node.generators, active_loop_vars, out)
    _collect_loop_index_hits(node.key, cur, out)
    _collect_loop_index_hits(node.value, cur, out)


@_collect_loop_index_hits.register(ast.Call)
def _collect_loop_index_call(
    node: ast.Call,
    active_loop_vars: frozenset[str],
    out: list[_IndexHit],
) -> None:
    hit = _extract_index_hit(node, active_loop_vars)
    if hit is not None:
        out.append(hit)
    for child in ast.iter_child_nodes(node):
        _collect_loop_index_hits(child, active_loop_vars, out)


@singledispatch
def _collect_function_scopes(
    _node: ast.AST,
    _class_prefix: str,
    _out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    return


@_collect_function_scopes.register(ast.Module)
def _collect_function_scopes_module(
    node: ast.Module,
    class_prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    for stmt in node.body:
        _collect_function_scopes(stmt, class_prefix, out)


@_collect_function_scopes.register(ast.ClassDef)
def _collect_function_scopes_class(
    node: ast.ClassDef,
    class_prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    next_prefix = f"{class_prefix}.{node.name}" if class_prefix else node.name
    for stmt in node.body:
        _collect_function_scopes(stmt, next_prefix, out)


@_collect_function_scopes.register(ast.FunctionDef)
@_collect_function_scopes.register(ast.AsyncFunctionDef)
def _collect_function_scopes_func(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    class_prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    qualname = f"{class_prefix}.{node.name}" if class_prefix else node.name
    out.append((qualname, node))


class RepeatedSequenceIndexInLoopDetector(PerModuleIssueDetector):
    """P175: Repeated `<outer_seq>.index(<loop_var>)` linear scan inside a loop or comprehension."""

    detector_id = "repeated_sequence_index_in_loop"
    finding_spec = finding_spec_template(
        PatternId.REPEATED_SEQUENCE_INDEX_IN_LOOP,
        "Repeated sequence .index(...) scan inside a loop or comprehension",
        (
            "Calling `<outer_seq>.index(<loop_var>)` inside a loop or comprehension performs an "
            "O(N*M) linear scan on every iteration."
        ),
        "Pre-index the sequence into a dict once before the loop (or extend the existing index-map owner).",
        "Repeated linear `.index(...)` lookup over an outer sequence keyed by a loop variable.",
        observation_tags=(ObservationTag.METHOD_ROLE,),
    )

    def _build_hit_finding(
        self,
        file_path: str,
        qualname: str,
        hit: _IndexHit,
        nearby_maps: tuple[str, ...],
    ) -> RefactorFinding:
        other_maps = [m for m in nearby_maps if m != hit.receiver_expr]
        if other_maps:
            shown = ", ".join(f"`{m}`" for m in other_maps[:3])
            map_hint = (
                f" This scope already indexes map owner(s) {shown}; "
                "pre-index the fallback sequence into the same index map once before the loop."
            )
        else:
            map_hint = (
                " Pre-build a `{item: idx}` lookup dict once before the loop instead of "
                "scanning with `.index(...)` on every iteration."
            )
        summary = (
            f"`{qualname}` calls `{hit.receiver_expr}.index({hit.arg_expr})` inside a loop/"
            f"comprehension over `{', '.join(hit.loop_vars)}` (O(N*M) repeated linear scan)."
            f"{map_hint}"
        )
        return self.build_finding(
            summary,
            (SourceLocation(file_path=file_path, line=hit.line, symbol=qualname),),
        )

    def _findings_for_module(
        self,
        module: ParsedModule,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        source = module.source
        if any(token not in source for token in ("def ", "for ", ".index(")):
            return []
        findings: list[RefactorFinding] = []
        scopes: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
        with module.transient_ast() as tree:
            _collect_function_scopes(tree, "", scopes)
            for qualname, func_node in scopes:
                hits: list[_IndexHit] = []
                for stmt in func_node.body:
                    _collect_loop_index_hits(stmt, frozenset(), hits)
                if not hits:
                    continue
                nearby_maps = _nearby_map_owners(func_node)
                for hit in hits:
                    findings.append(
                        self._build_hit_finding(str(module.path), qualname, hit, nearby_maps)
                    )
        return findings
