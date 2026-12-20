"""Whole-family shared-work analysis across functions, methods, loops, and `@singledispatch` matrices.

Implements:
- Pure literal-data callable suppression (82149 negative fixture: training-example tables).
- Recursive AST statement-region matching with dense-window trimming, live-ins, live-outs, and
  divergent branches (82758: nested loop region matching; 82149: whole-family metadata).
- `@singledispatch` operation x receiver-type matrix clustering including foreign receiver types
  (82264: grouping repeated DynamicLayer / LinearAttentionLayer handlers).
"""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import singledispatch
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import matches_subtrees
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_summary_cache import load_many, store_many
from nominal_refactor_advisor.refactors.converter_chain import (
    _is_load_ctx,
    _node_end_line,
    collect_loaded_names,
    collect_scope_rebindings,
    extract_annotation_base,
    extract_pure_attr_chain,
)

_PLUMBING_OPS: frozenset[str] = frozenset(
    {
        "len",
        "range",
        "enumerate",
        "zip",
        "list",
        "tuple",
        "dict",
        "set",
        "frozenset",
        "str",
        "int",
        "float",
        "bool",
        "min",
        "max",
        "sum",
        "abs",
        "sorted",
        "reversed",
        "iter",
        "next",
        "any",
        "all",
        "isinstance",
        "getattr",
        " hasattr",
        "hasattr",
        "append",
        "extend",
        "update",
        "get",
        "items",
        "keys",
        "values",
        "strip",
        "split",
        "rsplit",
        "join",
        "format",
    }
)

_MUTATING_METHOD_TAILS: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "update",
        "add",
        "discard",
        "setdefault",
        "visit",
        "record",
        "record_depth",
        "observe",
        "write",
    }
)

_NON_LITERAL_SENTINEL = ast.Pass()


# ---------------------------------------------------------------------------
# 1. Pure literal-data callable suppression (82149 negative fixture)
# ---------------------------------------------------------------------------


@singledispatch
def _is_literal_unary_op(op: ast.AST) -> bool:
    del op
    return False


@_is_literal_unary_op.register(ast.UAdd)
@_is_literal_unary_op.register(ast.USub)
@_is_literal_unary_op.register(ast.Invert)
def _literal_unary_true(op: ast.AST) -> bool:
    del op
    return True


@singledispatch
def _is_literal_bin_op(op: ast.AST) -> bool:
    del op
    return False


@_is_literal_bin_op.register(ast.Add)
@_is_literal_bin_op.register(ast.Sub)
def _literal_bin_true(op: ast.AST) -> bool:
    del op
    return True


@singledispatch
def is_pure_literal_expr(node: ast.AST) -> bool:
    """True when `node` is built exclusively from constant literals and literal containers."""
    del node
    return False


@is_pure_literal_expr.register
def _literal_constant(node: ast.Constant) -> bool:
    del node
    return True


@is_pure_literal_expr.register(ast.Tuple)
@is_pure_literal_expr.register(ast.List)
@is_pure_literal_expr.register(ast.Set)
def _literal_sequence_container(node: ast.Tuple | ast.List | ast.Set) -> bool:
    return all(is_pure_literal_expr(elt) for elt in node.elts)


@is_pure_literal_expr.register
def _literal_dict_container(node: ast.Dict) -> bool:
    return all(is_pure_literal_expr(k or _NON_LITERAL_SENTINEL) for k in node.keys) and all(
        is_pure_literal_expr(v) for v in node.values
    )


@is_pure_literal_expr.register
def _literal_unary(node: ast.UnaryOp) -> bool:
    return _is_literal_unary_op(node.op) and is_pure_literal_expr(node.operand)


@is_pure_literal_expr.register
def _literal_binop(node: ast.BinOp) -> bool:
    return (
        _is_literal_bin_op(node.op)
        and is_pure_literal_expr(node.left)
        and is_pure_literal_expr(node.right)
    )


@singledispatch
def _is_docstring_stmt(stmt: ast.AST) -> bool:
    del stmt
    return False


@_is_docstring_stmt.register
def _docstring_expr_stmt(stmt: ast.Expr) -> bool:
    return is_pure_literal_expr(stmt.value)


def _strip_docstring(stmts: Sequence[ast.stmt]) -> Sequence[ast.stmt]:
    if stmts and _is_docstring_stmt(stmts[0]):
        return stmts[1:]
    return stmts


@singledispatch
def _is_pure_literal_stmt(stmt: ast.AST) -> bool:
    del stmt
    return False


@_is_pure_literal_stmt.register
def _literal_return_stmt(stmt: ast.Return) -> bool:
    vals = optional_values(stmt)
    return not vals or is_pure_literal_expr(vals[0])


@_is_pure_literal_stmt.register
def _literal_assign_stmt(stmt: ast.Assign) -> bool:
    return is_pure_literal_expr(stmt.value)


@_is_pure_literal_stmt.register
def _literal_ann_assign_stmt(stmt: ast.AnnAssign) -> bool:
    vals = optional_values(stmt)
    return bool(vals) and is_pure_literal_expr(vals[0])


def is_pure_literal_data_body(stmts: Sequence[ast.stmt]) -> bool:
    """True when `stmts` (after docstring) only constructs/returns literal constant tables."""
    core = _strip_docstring(stmts)
    if not core:
        return False
    return all(_is_pure_literal_stmt(stmt) for stmt in core)


def is_pure_literal_data_callable(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when a function or method body is a static constant-literal table."""
    return is_pure_literal_data_body(node.body)


# ---------------------------------------------------------------------------
# 2. Statement-region matching with live-ins, live-outs & divergent branches (82758 / 82149)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatementRegionMatch:
    """Aligned shared statement region across 2+ functions or methods."""

    matched_statements: int = 0
    shared_loc: int = 0
    removable_loc: int = 0
    member_spans: tuple[str, ...] = ()
    common_owner: str = ""
    live_ins: tuple[str, ...] = ()
    live_outs: tuple[str, ...] = ()
    divergent_branches: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.matched_statements > 0 and self.shared_loc > 0

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = json.loads(json.dumps(asdict(self)))
        return payload


NO_STATEMENT_REGION_MATCH = StatementRegionMatch()


@singledispatch
def _record_call_op(node: ast.AST, out: list[str]) -> None:
    del node, out


@_record_call_op.register
def _record_ast_call_op(node: ast.Call, out: list[str]) -> None:
    parts = extract_pure_attr_chain(node.func)
    if parts:
        tail = parts[-1]
        if tail not in _PLUMBING_OPS:
            out.append(tail)
        return
    # Chained call e.g. `self.entry.layer_slot(idx).call(...)` -> capture `.call` and inner `.layer_slot`
    tail_name = _attr_tail(node.func)
    if tail_name and tail_name not in _PLUMBING_OPS:
        out.append(tail_name)


@singledispatch
def _attr_tail(node: ast.AST) -> str:
    del node
    return ""


@_attr_tail.register
def _attr_tail_attribute(node: ast.Attribute) -> str:
    return node.attr


@singledispatch
def _node_start_line(node: ast.AST) -> int:
    del node
    return 1


@_node_start_line.register(ast.stmt)
@_node_start_line.register(ast.expr)
def _node_start_line_located(node: ast.stmt | ast.expr) -> int:
    return node.lineno


def _collect_subtree_ops(node: ast.AST) -> tuple[str, ...]:
    ops: list[str] = []
    for child in ast.walk(node):
        _record_call_op(child, ops)
    return tuple(ops)


@dataclass(frozen=True)
class _StmtDigest:
    kind: str
    start_line: int
    end_line: int
    span_loc: int
    header_text: str
    header_ops: frozenset[str]
    all_ops: frozenset[str]
    lhs_names: frozenset[str]
    body_children: tuple[_StmtDigest, ...] = ()
    else_children: tuple[_StmtDigest, ...] = ()


@singledispatch
def _digest_stmt(stmt: ast.AST) -> _StmtDigest:
    start = _node_start_line(stmt)
    end = max(_node_end_line(stmt), start)
    ops = frozenset(_collect_subtree_ops(stmt))
    return _StmtDigest("Other", start, end, end - start + 1, "", ops, ops, frozenset())


def _digest_block(stmts: Sequence[ast.stmt]) -> tuple[_StmtDigest, ...]:
    return tuple(_digest_stmt(s) for s in stmts if not _is_docstring_stmt(s))


@_digest_stmt.register(ast.For)
@_digest_stmt.register(ast.AsyncFor)
def _digest_for(stmt: ast.For | ast.AsyncFor) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    hdr_ops = frozenset(_collect_subtree_ops(stmt.iter))
    hdr_txt = f"for {ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}"
    body_d = _digest_block(stmt.body)
    else_d = _digest_block(stmt.orelse)
    all_ops = hdr_ops | frozenset(op for c in (*body_d, *else_d) for op in c.all_ops)
    lhs = collect_scope_rebindings([stmt.target])
    return _StmtDigest("For", stmt.lineno, end, end - stmt.lineno + 1, hdr_txt, hdr_ops, all_ops, lhs, body_d, else_d)


@_digest_stmt.register
def _digest_while(stmt: ast.While) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    hdr_ops = frozenset(_collect_subtree_ops(stmt.test))
    hdr_txt = f"while {ast.unparse(stmt.test)}"
    body_d = _digest_block(stmt.body)
    else_d = _digest_block(stmt.orelse)
    all_ops = hdr_ops | frozenset(op for c in (*body_d, *else_d) for op in c.all_ops)
    return _StmtDigest("While", stmt.lineno, end, end - stmt.lineno + 1, hdr_txt, hdr_ops, all_ops, frozenset(), body_d, else_d)


@_digest_stmt.register
def _digest_if(stmt: ast.If) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    hdr_ops = frozenset(_collect_subtree_ops(stmt.test))
    hdr_txt = f"if {ast.unparse(stmt.test)}"
    body_d = _digest_block(stmt.body)
    else_d = _digest_block(stmt.orelse)
    all_ops = hdr_ops | frozenset(op for c in (*body_d, *else_d) for op in c.all_ops)
    return _StmtDigest("If", stmt.lineno, end, end - stmt.lineno + 1, hdr_txt, hdr_ops, all_ops, frozenset(), body_d, else_d)


@_digest_stmt.register(ast.With)
@_digest_stmt.register(ast.AsyncWith)
def _digest_with(stmt: ast.With | ast.AsyncWith) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    hdr_ops = frozenset(op for item in stmt.items for op in _collect_subtree_ops(item.context_expr))
    hdr_txt = "with " + ", ".join(ast.unparse(item.context_expr) for item in stmt.items)
    body_d = _digest_block(stmt.body)
    all_ops = hdr_ops | frozenset(op for c in body_d for op in c.all_ops)
    return _StmtDigest("With", stmt.lineno, end, end - stmt.lineno + 1, hdr_txt, hdr_ops, all_ops, frozenset(), body_d)


@_digest_stmt.register
def _digest_try(stmt: ast.Try) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    body_d = _digest_block(stmt.body)
    else_d = _digest_block([*stmt.orelse, *stmt.finalbody])
    all_ops = frozenset(op for c in (*body_d, *else_d) for op in c.all_ops)
    return _StmtDigest("Try", stmt.lineno, end, end - stmt.lineno + 1, "try", frozenset(), all_ops, frozenset(), body_d, else_d)


@_digest_stmt.register
def _digest_assign(stmt: ast.Assign) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    ops = frozenset(_collect_subtree_ops(stmt.value))
    lhs = collect_scope_rebindings(stmt.targets)
    return _StmtDigest("Assign", stmt.lineno, end, end - stmt.lineno + 1, "", ops, ops, lhs)


@_digest_stmt.register
def _digest_ann_assign(stmt: ast.AnnAssign) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    vals = optional_values(stmt)
    ops = frozenset(_collect_subtree_ops(vals[0])) if vals else frozenset()
    lhs = collect_scope_rebindings([stmt.target])
    return _StmtDigest("Assign", stmt.lineno, end, end - stmt.lineno + 1, "", ops, ops, lhs)


@_digest_stmt.register
def _digest_aug_assign(stmt: ast.AugAssign) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    ops = frozenset(_collect_subtree_ops(stmt.value))
    lhs = collect_scope_rebindings([stmt.target]) | collect_loaded_names(stmt.target)
    return _StmtDigest("AugAssign", stmt.lineno, end, end - stmt.lineno + 1, "", ops, ops, lhs)


@_digest_stmt.register
def _digest_return(stmt: ast.Return) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    vals = optional_values(stmt)
    ops = frozenset(_collect_subtree_ops(vals[0])) if vals else frozenset()
    return _StmtDigest("Return", stmt.lineno, end, end - stmt.lineno + 1, "return", ops, ops, frozenset())


@_digest_stmt.register
def _digest_expr(stmt: ast.Expr) -> _StmtDigest:
    end = max(_node_end_line(stmt), stmt.lineno)
    ops = frozenset(_collect_subtree_ops(stmt.value))
    return _StmtDigest("Expr", stmt.lineno, end, end - stmt.lineno + 1, "", ops, ops, frozenset())


_COMPOUND_KINDS: frozenset[str] = frozenset({"For", "While", "If", "With", "Try"})
_ASSIGN_COMPATIBLE: frozenset[str] = frozenset({"Assign", "AugAssign"})


def _short_divergent_summary(label: str, d: _StmtDigest) -> str:
    hdr = d.header_text[:48] if d.header_text else d.kind
    ops_preview = f" [{', '.join(sorted(d.all_ops)[:3])}]" if d.all_ops else ""
    return f"{label} L{d.start_line}-{d.end_line}: {hdr}{ops_preview}"


_LOOP_KINDS = frozenset({"For", "While"})
_IGNORED_ANCESTORS = frozenset({"builtins.object", "object", "abc.ABC", "typing.Protocol"})
_IGNORED_DISPATCH_TYPES = frozenset({"object", "Any", "None"})
_RECEIVER_PARAM_NAMES = frozenset({"self", "cls"})


def _is_unmatched_loop_pair(a: _StmtDigest, b: _StmtDigest) -> bool:
    if a.kind not in _LOOP_KINDS:
        return False
    return not (a.all_ops & b.all_ops) and not (a.lhs_names & b.lhs_names)


def _has_divergent_loop_header(a: _StmtDigest, b: _StmtDigest) -> bool:
    if a.kind not in _LOOP_KINDS:
        return False
    if not a.header_text or not b.header_text:
        return False
    return a.header_text != b.header_text


def _class_ancestors(index: RepositoryQueryIndex, cls_fqn: str) -> tuple[str, ...]:
    return tuple(anc for anc in index.c3_mro(cls_fqn) if anc not in _IGNORED_ANCESTORS)


def _score_stmt_match(
    a: _StmtDigest,
    b: _StmtDigest,
    label_a: str,
    label_b: str,
) -> tuple[int, int, tuple[str, ...]]:
    """Return `(matched_stmts, shared_loc, divergent_notes)` between `a` and `b`."""
    if a.kind in _COMPOUND_KINDS or b.kind in _COMPOUND_KINDS:
        if a.kind != b.kind:
            return (0, 0, ())
        if _is_unmatched_loop_pair(a, b):
            return (0, 0, ())
        body_stmts, body_loc, body_div, _pairs = _align_digest_sequences(
            a.body_children,
            b.body_children,
            label_a=label_a,
            label_b=label_b,
            record_unmatched=(a.kind in ("For", "While")),
        )
        else_stmts, else_loc, else_div, _epairs = _align_digest_sequences(
            a.else_children,
            b.else_children,
            label_a=label_a,
            label_b=label_b,
            record_unmatched=False,
        )
        total_inner_stmts = body_stmts + else_stmts
        if total_inner_stmts == 0:
            if not (a.header_ops & b.header_ops) and a.header_text != b.header_text:
                return (0, 0, ())
        div_list: list[str] = []
        if _has_divergent_loop_header(a, b):
            div_list.append(
                f"loop header L{a.start_line} `{a.header_text[:44]}` vs L{b.start_line} `{b.header_text[:44]}`"
            )
        div_list.extend(body_div)
        div_list.extend(else_div)
        return (1 + total_inner_stmts, 1 + body_loc + else_loc, tuple(div_list[:6]))

    kinds_compatible = a.kind == b.kind or (a.kind in _ASSIGN_COMPATIBLE and b.kind in _ASSIGN_COMPATIBLE)
    if not kinds_compatible:
        return (0, 0, ())
    shared_ops = a.all_ops & b.all_ops
    shared_lhs = a.lhs_names & b.lhs_names
    if not shared_ops and not shared_lhs:
        return (0, 0, ())
    return (1, min(a.span_loc, b.span_loc), ())


def _align_digest_sequences(
    seq_a: Sequence[_StmtDigest],
    seq_b: Sequence[_StmtDigest],
    *,
    label_a: str,
    label_b: str,
    record_unmatched: bool,
) -> tuple[int, int, tuple[str, ...], tuple[tuple[int, int, int, int, tuple[str, ...]], ...]]:
    """DP statement-sequence alignment maximizing `shared_loc * 4 + matched_stmts`."""
    na = len(seq_a)
    nb = len(seq_b)
    if na == 0 or nb == 0:
        return (0, 0, (), ())

    pair_cache: dict[tuple[int, int], tuple[int, int, tuple[str, ...]]] = {}
    dp = [[0] * (nb + 1) for _ in range(na + 1)]
    next_step: list[list[tuple[int, int, bool]]] = [
        [(0, 0, False)] * (nb + 1) for _ in range(na + 1)
    ]

    for i in range(na - 1, -1, -1):
        da = seq_a[i]
        for j in range(nb - 1, -1, -1):
            best = dp[i + 1][j]
            step = (i + 1, j, False)
            if dp[i][j + 1] > best:
                best = dp[i][j + 1]
                step = (i, j + 1, False)
            m_stmts, m_loc, m_div = _score_stmt_match(da, seq_b[j], label_a, label_b)
            if m_stmts > 0:
                pair_cache[(i, j)] = (m_stmts, m_loc, m_div)
                cand = (m_loc * 4 + m_stmts) + dp[i + 1][j + 1]
                if cand >= best:
                    best = cand
                    step = (i + 1, j + 1, True)
            dp[i][j] = best
            next_step[i][j] = step

    pairs: list[tuple[int, int, int, int, tuple[str, ...]]] = []
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    i = 0
    j = 0
    while i < na and j < nb:
        ni, nj, matched = next_step[i][j]
        if matched:
            m_stmts, m_loc, m_div = pair_cache[(i, j)]
            pairs.append((i, j, m_stmts, m_loc, m_div))
            matched_a.add(i)
            matched_b.add(j)
        i, j = ni, nj

    total_stmts = sum(p[2] for p in pairs)
    total_loc = sum(p[3] for p in pairs)
    div_notes: list[str] = []
    for _ia, _jb, _ms, _ml, p_div in pairs:
        for note in p_div:
            if note not in div_notes:
                div_notes.append(note)

    if record_unmatched and pairs:
        first_a, last_a = pairs[0][0], pairs[-1][0]
        first_b, last_b = pairs[0][1], pairs[-1][1]
        for ia in range(first_a, last_a + 1):
            if ia not in matched_a and (seq_a[ia].span_loc >= 3 or seq_a[ia].kind in _COMPOUND_KINDS):
                div_notes.append(_short_divergent_summary(f"only {label_a}", seq_a[ia]))
        for jb in range(first_b, last_b + 1):
            if jb not in matched_b and (seq_b[jb].span_loc >= 3 or seq_b[jb].kind in _COMPOUND_KINDS):
                div_notes.append(_short_divergent_summary(f"only {label_b}", seq_b[jb]))

    return (total_stmts, total_loc, tuple(div_notes[:8]), tuple(pairs))


def _select_dense_pair_window(
    seq_a: Sequence[_StmtDigest],
    seq_b: Sequence[_StmtDigest],
    pairs: Sequence[tuple[int, int, int, int, tuple[str, ...]]],
) -> Sequence[tuple[int, int, int, int, tuple[str, ...]]]:
    """Select the contiguous slice of aligned top-level pairs maximizing shared LOC minus huge unmatched gaps."""
    n = len(pairs)
    if n <= 1:
        return pairs
    best_score = -10**9
    best_slice = (0, n)
    for start in range(n):
        cum_shared = 0
        for end in range(start, n):
            cum_shared += pairs[end][3]
            ia0, jb0 = pairs[start][0], pairs[start][1]
            ia1, jb1 = pairs[end][0], pairs[end][1]
            span_a = seq_a[ia1].end_line - seq_a[ia0].start_line + 1
            span_b = seq_b[jb1].end_line - seq_b[jb0].start_line + 1
            unmatched_gap = max(0, min(span_a, span_b) - cum_shared)
            score = cum_shared * 10 - unmatched_gap * 4
            if score > best_score:
                best_score = score
                best_slice = (start, end + 1)
    return pairs[best_slice[0] : best_slice[1]]


@singledispatch
def _record_mutated_receiver(node: ast.AST, out: set[str]) -> None:
    del node, out


@_record_mutated_receiver.register
def _record_aug_mutated(node: ast.AugAssign, out: set[str]) -> None:
    parts = extract_pure_attr_chain(node.target)
    if parts:
        out.add(parts[0])
    else:
        out.update(collect_loaded_names(node.target))


@_record_mutated_receiver.register
def _record_assign_sub_mutated(node: ast.Assign, out: set[str]) -> None:
    for tgt in node.targets:
        parts = extract_pure_attr_chain(tgt)
        if len(parts) != 1:
            # Subscript or attribute mutation e.g. `layer_visits[:, :, idx] = ...`
            out.update(collect_loaded_names(tgt))


@singledispatch
def _extract_subscript_base(node: ast.AST) -> tuple[str, ...]:
    del node
    return ()


@_extract_subscript_base.register
def _subscript_base_chain(node: ast.Subscript) -> tuple[str, ...]:
    return extract_pure_attr_chain(node.value)


@singledispatch
def _extract_mutated_attr_receiver(func: ast.AST) -> str:
    del func
    return ""


@_extract_mutated_attr_receiver.register
def _mutated_attr_receiver(func: ast.Attribute) -> str:
    if func.attr not in _MUTATING_METHOD_TAILS:
        return ""
    direct = extract_pure_attr_chain(func.value)
    if direct:
        return direct[0]
    sub = _extract_subscript_base(func.value)
    return sub[0] if sub else ""


@_record_mutated_receiver.register
def _record_call_mutated(node: ast.Call, out: set[str]) -> None:
    rec = _extract_mutated_attr_receiver(node.func)
    if rec:
        out.add(rec)


@singledispatch
def _record_top_unconditional_kills(
    stmt: ast.AST,
    stmt_loads: frozenset[str],
    killed: list[str],
) -> None:
    del stmt, stmt_loads, killed


@_record_top_unconditional_kills.register
def _kills_assign(stmt: ast.Assign, stmt_loads: frozenset[str], killed: list[str]) -> None:
    for tgt in stmt.targets:
        parts = extract_pure_attr_chain(tgt)
        if len(parts) == 1 and parts[0] not in stmt_loads:
            killed.append(parts[0])


@_record_top_unconditional_kills.register
def _kills_ann_assign(stmt: ast.AnnAssign, stmt_loads: frozenset[str], killed: list[str]) -> None:
    if not optional_values(stmt):
        return
    parts = extract_pure_attr_chain(stmt.target)
    if len(parts) == 1 and parts[0] not in stmt_loads:
        killed.append(parts[0])


@singledispatch
def _record_return_loads(node: ast.AST, out: set[str]) -> None:
    del node, out


@_record_return_loads.register
def _record_ast_return_loads(node: ast.Return, out: set[str]) -> None:
    for val in optional_values(node):
        out.update(collect_loaded_names(val))


def _compute_region_liveness(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    core_stmts: Sequence[ast.stmt],
    start_idx: int,
    end_idx: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Compute `(live_ins, live_outs)` for `core_stmts[start_idx:end_idx]` inside `fn_node`."""
    params: list[str] = [
        *(a.arg for a in fn_node.args.posonlyargs),
        *(a.arg for a in fn_node.args.args),
        *(a.arg for a in fn_node.args.kwonlyargs),
    ]
    if fn_node.args.vararg:
        params.append(fn_node.args.vararg.arg)
    if fn_node.args.kwarg:
        params.append(fn_node.args.kwarg.arg)

    before_stmts = core_stmts[:start_idx]
    region_stmts = core_stmts[start_idx:end_idx]
    after_stmts = core_stmts[end_idx:]

    defined_before = set(params) | set(collect_scope_rebindings(before_stmts))

    # Walk top-level region statements in order to find vars read before being overwritten
    overwritten_top: set[str] = set()
    live_in_set: set[str] = set()
    for stmt in region_stmts:
        # Collect loads in RHS / control header before killing simple top-level LHS rebinding
        stmt_loads = collect_loaded_names(stmt)
        for ident in stmt_loads:
            if ident in defined_before and ident not in overwritten_top:
                live_in_set.add(ident)
        stmt_kills: list[str] = []
        _record_top_unconditional_kills(stmt, stmt_loads, stmt_kills)
        for killed in stmt_kills:
            overwritten_top.add(killed)

    written_in_region = set(collect_scope_rebindings(region_stmts))
    for r_stmt in region_stmts:
        for child in ast.walk(r_stmt):
            _record_mutated_receiver(child, written_in_region)
    written_in_region.discard("self")
    written_in_region.discard("cls")

    read_after = set(collect_loaded_names(*after_stmts)) if after_stmts else set()
    for r_stmt in region_stmts:
        for child in ast.walk(r_stmt):
            _record_return_loads(child, read_after)

    live_out_set = written_in_region & read_after

    # Preserve deterministic source/declaration ordering
    ordered_ins = [p for p in params if p in live_in_set] + sorted(live_in_set - set(params))
    ordered_outs = sorted(live_out_set)
    return (tuple(ordered_ins), tuple(ordered_outs))


class _CallableLocator(ast.NodeVisitor):
    """Index functions and methods in a module AST by local qualname."""

    def __init__(self) -> None:
        self._stack: list[str] = []
        self.by_qualname: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    @classmethod
    def from_parsed_module(cls, parsed: ParsedModule) -> _CallableLocator:
        """Index callables by lexical qualname via statement-only traversal without building syntax_index."""
        locator = cls()
        with parsed.transient_ast() as tree:
            locator.visit(tree)
        return locator

    @classmethod
    def from_source_path(cls, src_path: str) -> _CallableLocator:
        locator = cls()
        try:
            tree: ast.AST = ast.parse(Path(src_path).read_text(encoding="utf-8"), filename=src_path)
        except (OSError, SyntaxError):
            tree = ast.Module(body=[], type_ignores=[])
        locator.visit(tree)
        return locator

    def generic_visit(self, node: ast.AST) -> None:
        """Skip expressions and leaf statements: classes and functions only live in statement suites."""
        return

    def _visit_suite(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def _visit_body_only(self, node: ast.Module | ast.With | ast.AsyncWith) -> None:
        self._visit_suite(node.body)

    def _visit_body_orelse(
        self, node: ast.If | ast.For | ast.AsyncFor | ast.While
    ) -> None:
        self._visit_suite(node.body)
        self._visit_suite(node.orelse)

    def _visit_try(self, node: ast.Try | ast.TryStar) -> None:
        self._visit_suite(node.body)
        for handler in node.handlers:
            self._visit_suite(handler.body)
        self._visit_suite(node.orelse)
        self._visit_suite(node.finalbody)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            self._visit_suite(case.body)

    visit_Module = _visit_body_only
    visit_With = _visit_body_only
    visit_AsyncWith = _visit_body_only
    visit_If = _visit_body_orelse
    visit_For = _visit_body_orelse
    visit_AsyncFor = _visit_body_orelse
    visit_While = _visit_body_orelse
    visit_Try = _visit_try
    visit_TryStar = _visit_try

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        self._visit_suite(node.body)
        self._stack.pop()

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._stack.append(node.name)
        qn = ".".join(self._stack)
        self.by_qualname.setdefault(qn, node)
        self._visit_suite(node.body)
        self._stack.pop()

    visit_FunctionDef = _visit_fn
    visit_AsyncFunctionDef = _visit_fn


def resolve_common_family_owner(
    index: RepositoryQueryIndex,
    scope_fqns: Sequence[str],
) -> str:
    """Resolve the tightest common owner (enclosing class, shared MRO base, or module/package)."""
    enclosing_classes: list[str] = []
    modules: list[str] = []
    for fqn in scope_fqns:
        parent = fqn.rsplit(".", 1)[0] if "." in fqn else fqn
        if parent in index.classes_by_fqn:
            enclosing_classes.append(parent)
            modules.append(index.classes_by_fqn[parent].owner_module)
        elif parent in index.modules_by_name:
            modules.append(parent)
        else:
            # Try longest module prefix
            parts = fqn.split(".")
            for k in range(len(parts) - 1, 0, -1):
                cand = ".".join(parts[:k])
                if cand in index.modules_by_name:
                    modules.append(cand)
                    break

    unique_classes = list(dict.fromkeys(enclosing_classes))
    if len(unique_classes) == 1 and len(enclosing_classes) == len(scope_fqns):
        return unique_classes[0]
    if len(unique_classes) >= 2 and len(enclosing_classes) == len(scope_fqns):
        mro_sets = [
            frozenset(_class_ancestors(index, cls_fqn))
            for cls_fqn in unique_classes
        ]
        common_anc = set.intersection(*(set(s) for s in mro_sets)) if mro_sets else set()
        if common_anc:
            for anc in _class_ancestors(index, unique_classes[0]):
                if anc in common_anc:
                    return anc
    unique_mods = list(dict.fromkeys(modules))
    if len(unique_mods) == 1:
        return unique_mods[0]
    if len(unique_mods) >= 2:
        split_mods = [m.split(".") for m in unique_mods]
        prefix: list[str] = []
        for segs in zip(*split_mods):
            if len(set(segs)) == 1:
                prefix.append(segs[0])
            else:
                break
        if prefix:
            return ".".join(prefix)
    return unique_mods[0] if unique_mods else ""


def _split_scope_module_and_qualname(
    index: RepositoryQueryIndex,
    scope_fqn: str,
) -> tuple[str, str]:
    parts = scope_fqn.split(".")
    for k in range(len(parts) - 1, 0, -1):
        cand = ".".join(parts[:k])
        if cand in index.modules_by_name:
            return cand, ".".join(parts[k:])
    return "", ""


_MAX_LOCATOR_CACHE_ENTRIES = 64


def _store_locator_cache_entry(
    locator_cache: dict[str, tuple[str, _CallableLocator]],
    src_path: str,
    entry: tuple[str, _CallableLocator],
) -> None:
    """Keep cross-cluster callable-AST caches bounded so bulk scans cannot pin whole-repo ASTs."""
    if src_path in locator_cache:
        locator_cache.pop(src_path, None)
    elif len(locator_cache) >= _MAX_LOCATOR_CACHE_ENTRIES:
        locator_cache.pop(next(iter(locator_cache)), None)
    locator_cache[src_path] = entry


def _resolve_scope_ast(
    index: RepositoryQueryIndex,
    scope_fqn: str,
    locator_cache: dict[str, tuple[str, _CallableLocator]],
) -> tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef] | None:
    mod_name, local_qn = _split_scope_module_and_qualname(index, scope_fqn)
    if not mod_name or not local_qn:
        return None
    src_path = index.module_source_path(mod_name)
    if not src_path:
        return None
    cached = locator_cache.get(src_path)
    if cached is None:
        loc = _CallableLocator.from_parsed_module(index.module_parsed_source(mod_name))
        cached = (index.relpath(src_path), loc)
        _store_locator_cache_entry(locator_cache, src_path, cached)
    rel_file, locator = cached
    fn_node = locator.by_qualname.get(local_qn)
    if fn_node is None:
        return None
    return (rel_file, local_qn, fn_node)


def match_cluster_statement_region(
    index: RepositoryQueryIndex,
    member_scope_fqns: Sequence[str],
    *,
    locator_cache: dict[str, tuple[str, _CallableLocator]] | None = None,
) -> StatementRegionMatch:
    """Align the primary shared statement/loop region across `member_scope_fqns`."""
    cache = locator_cache if locator_cache is not None else {}
    resolved: list[tuple[str, str, str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for fqn in member_scope_fqns:
        found = _resolve_scope_ast(index, fqn, cache)
        if found is None:
            continue
        rel_file, local_qn, fn_node = found
        if is_pure_literal_data_callable(fn_node):
            continue
        resolved.append((fqn, rel_file, local_qn, fn_node))

    if len(resolved) < 2:
        return NO_STATEMENT_REGION_MATCH

    fqn_a, rel_a, qn_a, fn_a = resolved[0]
    fqn_b, rel_b, qn_b, fn_b = resolved[1]
    core_a = list(_strip_docstring(fn_a.body))
    core_b = list(_strip_docstring(fn_b.body))
    seq_a = tuple(_digest_stmt(s) for s in core_a)
    seq_b = tuple(_digest_stmt(s) for s in core_b)

    label_a = qn_a.rsplit(".", 1)[-1]
    label_b = qn_b.rsplit(".", 1)[-1]
    if label_a == label_b:
        label_a = qn_a
        label_b = qn_b

    _tot_s, _tot_l, _div, raw_pairs = _align_digest_sequences(
        seq_a,
        seq_b,
        label_a=label_a,
        label_b=label_b,
        record_unmatched=True,
    )
    window = _select_dense_pair_window(seq_a, seq_b, raw_pairs)
    if not window:
        return NO_STATEMENT_REGION_MATCH

    matched_stmts = sum(p[2] for p in window)
    shared_loc = sum(p[3] for p in window)
    if matched_stmts < 2 or shared_loc < 3:
        return NO_STATEMENT_REGION_MATCH

    ia0, jb0 = window[0][0], window[0][1]
    ia1, jb1 = window[-1][0], window[-1][1]

    spans: list[str] = [
        f"{rel_a}:{seq_a[ia0].start_line}-{seq_a[ia1].end_line}",
        f"{rel_b}:{seq_b[jb0].start_line}-{seq_b[jb1].end_line}",
    ]
    ins_a, outs_a = _compute_region_liveness(fn_a, core_a, ia0, ia1 + 1)
    ins_b, outs_b = _compute_region_liveness(fn_b, core_b, jb0, jb1 + 1)

    # Align additional members (3..N) against member 0 to capture their spans too
    valid_count = 2
    for _fqn_k, rel_k, qn_k, fn_k in resolved[2:6]:
        core_k = list(_strip_docstring(fn_k.body))
        seq_k = tuple(_digest_stmt(s) for s in core_k)
        _ks, _kl, _kd, pairs_k = _align_digest_sequences(
            seq_a[ia0 : ia1 + 1],
            seq_k,
            label_a=label_a,
            label_b=qn_k.rsplit(".", 1)[-1],
            record_unmatched=False,
        )
        win_k = _select_dense_pair_window(seq_a[ia0 : ia1 + 1], seq_k, pairs_k)
        if win_k:
            jk0, jk1 = win_k[0][1], win_k[-1][1]
            spans.append(f"{rel_k}:{seq_k[jk0].start_line}-{seq_k[jk1].end_line}")
            valid_count += 1
    valid_count += max(len(resolved) - 6, 0)

    # Combine live-ins (shared first, then member-specific) and live-outs
    shared_ins = [x for x in ins_a if x in set(ins_b)]
    extra_ins = [x for x in (*ins_a, *ins_b) if x not in set(shared_ins)]
    live_ins = tuple((shared_ins + extra_ins)[:14])

    shared_outs = [x for x in outs_a if x in set(outs_b)]
    extra_outs = [x for x in (*outs_a, *outs_b) if x not in set(shared_outs)]
    live_outs = tuple((shared_outs + extra_outs)[:12])

    # Collect divergent branches inside the selected window
    matched_ia = {p[0] for p in window}
    matched_jb = {p[1] for p in window}
    div_notes: list[str] = []
    for _pi, _pj, _pms, _pml, pdiv in window:
        for note in pdiv:
            if note not in div_notes:
                div_notes.append(note)
    for ia in range(ia0, ia1 + 1):
        if ia not in matched_ia and (seq_a[ia].span_loc >= 3 or seq_a[ia].kind in _COMPOUND_KINDS):
            note = _short_divergent_summary(f"only {label_a}", seq_a[ia])
            if note not in div_notes:
                div_notes.append(note)
    for jb in range(jb0, jb1 + 1):
        if jb not in matched_jb and (seq_b[jb].span_loc >= 3 or seq_b[jb].kind in _COMPOUND_KINDS):
            note = _short_divergent_summary(f"only {label_b}", seq_b[jb])
            if note not in div_notes:
                div_notes.append(note)

    common_owner = resolve_common_family_owner(index, [r[0] for r in resolved])
    removable_loc = shared_loc * max(valid_count - 1, 1)
    return StatementRegionMatch(
        matched_statements=matched_stmts,
        shared_loc=shared_loc,
        removable_loc=removable_loc,
        member_spans=tuple(spans),
        common_owner=common_owner,
        live_ins=live_ins,
        live_outs=live_outs,
        divergent_branches=tuple(div_notes[:8]),
    )


_STATEMENT_REGION_MEMORY_CACHE_LIMIT = 4096
_STATEMENT_REGION_MEMORY_CACHE: dict[str, StatementRegionMatch] = {}
_STATEMENT_REGION_CACHE_BUCKET = "statement_region_match_v1"
_STATEMENT_REGION_CODE_DIGEST = hashlib.blake2b(
    Path(__file__).read_bytes(), digest_size=8
).hexdigest()


_CALLABLE_SOURCE_DIGEST_CACHE_LIMIT = 2048
_CALLABLE_SOURCE_DIGEST_CACHE: dict[tuple[str, str], dict[str, str]] = {}


def _callable_source_digests_for_module(
    index: RepositoryQueryIndex,
    mod_name: str,
    src_path: str,
    file_digest: str,
    locator_cache: dict[str, tuple[str, _CallableLocator]] | None = None,
) -> dict[str, str]:
    cache_id = (src_path, file_digest)
    cached = _CALLABLE_SOURCE_DIGEST_CACHE.get(cache_id)
    if cached is not None:
        return cached
    locator_entry = locator_cache.get(src_path) if locator_cache is not None else None
    if locator_entry is not None:
        locator = locator_entry[1]
    else:
        locator = _CallableLocator.from_parsed_module(index.module_parsed_source(mod_name))
        if locator_cache is not None:
            _store_locator_cache_entry(locator_cache, src_path, (index.relpath(src_path), locator))
    snapshot = index.module_source_snapshot(mod_name)
    source_lines = snapshot.source_text.text.splitlines()
    digests: dict[str, str] = {}
    for local_qn, fn_node in locator.by_qualname.items():
        start = max(int(fn_node.lineno) - 1, 0)
        end = int(fn_node.end_lineno or fn_node.lineno)
        segment = "\n".join(source_lines[start:end])
        digests[local_qn] = hashlib.blake2b(
            f"{fn_node.lineno}:{end}:{segment}".encode("utf-8"),
            digest_size=12,
        ).hexdigest()
    if len(_CALLABLE_SOURCE_DIGEST_CACHE) >= _CALLABLE_SOURCE_DIGEST_CACHE_LIMIT:
        _CALLABLE_SOURCE_DIGEST_CACHE.pop(next(iter(_CALLABLE_SOURCE_DIGEST_CACHE)))
    _CALLABLE_SOURCE_DIGEST_CACHE[cache_id] = digests
    return digests


def _statement_region_cluster_cache_key(
    index: RepositoryQueryIndex,
    member_scope_fqns: Sequence[str],
    *,
    locator_cache: dict[str, tuple[str, _CallableLocator]] | None = None,
) -> str:
    entries: list[tuple[str, str, str, str, str]] = []
    for fqn in member_scope_fqns:
        mod_name, local_qn = _split_scope_module_and_qualname(index, fqn)
        if not mod_name or not local_qn:
            entries.append((fqn, "", "", "", ""))
            continue
        src_path = index.module_source_path(mod_name)
        if not src_path:
            entries.append((fqn, mod_name, local_qn, "", ""))
            continue
        snapshot = index.module_source_snapshot(mod_name)
        callable_digests = _callable_source_digests_for_module(
            index,
            mod_name,
            src_path,
            snapshot.source_text.digest,
            locator_cache=locator_cache,
        )
        member_digest = callable_digests.get(local_qn) or snapshot.source_text.digest
        entries.append(
            (fqn, mod_name, local_qn, index.relpath(src_path), member_digest)
        )
    return hashlib.blake2b(
        pickle.dumps(
            (_STATEMENT_REGION_CODE_DIGEST, tuple(entries)),
            protocol=pickle.HIGHEST_PROTOCOL,
        ),
        digest_size=16,
    ).hexdigest()


def _remember_statement_region(cache_key: str, match: StatementRegionMatch) -> None:
    if len(_STATEMENT_REGION_MEMORY_CACHE) >= _STATEMENT_REGION_MEMORY_CACHE_LIMIT:
        _STATEMENT_REGION_MEMORY_CACHE.pop(next(iter(_STATEMENT_REGION_MEMORY_CACHE)))
    _STATEMENT_REGION_MEMORY_CACHE[cache_key] = match


def _encode_cached_statement_region(
    cache_key: str,
    match: StatementRegionMatch,
) -> bytes:
    return pickle.dumps(
        (
            cache_key,
            match.matched_statements,
            match.shared_loc,
            match.removable_loc,
            match.member_spans,
            match.common_owner,
            match.live_ins,
            match.live_outs,
            match.divergent_branches,
        ),
        protocol=pickle.HIGHEST_PROTOCOL,
    )


def _decode_cached_statement_region(
    cache_key: str,
    payload: bytes,
) -> StatementRegionMatch | None:
    try:
        (
            saved_key,
            matched_statements,
            shared_loc,
            removable_loc,
            member_spans,
            common_owner,
            live_ins,
            live_outs,
            divergent_branches,
        ) = pickle.loads(payload)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        AttributeError,
        TypeError,
        ValueError,
    ):
        return None
    if saved_key != cache_key:
        return None
    return StatementRegionMatch(
        matched_statements=int(matched_statements),
        shared_loc=int(shared_loc),
        removable_loc=int(removable_loc),
        member_spans=tuple(member_spans),
        common_owner=str(common_owner),
        live_ins=tuple(live_ins),
        live_outs=tuple(live_outs),
        divergent_branches=tuple(divergent_branches),
    )


def match_cluster_statement_regions_cached(
    index: RepositoryQueryIndex,
    cluster_member_fqns_list: Sequence[Sequence[str]],
    *,
    locator_cache: dict[str, tuple[str, _CallableLocator]] | None = None,
    cache_dir: Path | None = None,
) -> tuple[StatementRegionMatch, ...]:
    """Batched per-cluster statement-region matching keyed by member module digests."""
    if not cluster_member_fqns_list:
        return ()
    cache = locator_cache if locator_cache is not None else {}
    keys = [
        _statement_region_cluster_cache_key(index, fqns, locator_cache=cache)
        for fqns in cluster_member_fqns_list
    ]
    resolved: dict[str, StatementRegionMatch] = {}
    disk_lookup_keys: list[str] = []
    seen_disk: set[str] = set()
    for key in keys:
        mem_hit = _STATEMENT_REGION_MEMORY_CACHE.get(key)
        if mem_hit is not None:
            resolved[key] = mem_hit
        elif key not in seen_disk:
            seen_disk.add(key)
            disk_lookup_keys.append(key)

    if disk_lookup_keys and cache_dir is not None:
        blobs = load_many(
            cache_dir,
            [(_STATEMENT_REGION_CACHE_BUCKET, key) for key in disk_lookup_keys],
        )
        for key in disk_lookup_keys:
            blob = blobs.get((_STATEMENT_REGION_CACHE_BUCKET, key))
            if blob is None:
                continue
            decoded = _decode_cached_statement_region(key, blob)
            if decoded is not None:
                _remember_statement_region(key, decoded)
                resolved[key] = decoded

    rows_to_store: list[tuple[str, str, bytes]] = []
    for key, fqns in zip(keys, cluster_member_fqns_list, strict=True):
        if key in resolved:
            continue
        computed = match_cluster_statement_region(index, fqns, locator_cache=cache)
        _remember_statement_region(key, computed)
        resolved[key] = computed
        if cache_dir is not None:
            rows_to_store.append(
                (
                    _STATEMENT_REGION_CACHE_BUCKET,
                    key,
                    _encode_cached_statement_region(key, computed),
                )
            )
    if rows_to_store and cache_dir is not None:
        store_many(cache_dir, rows_to_store)
    return tuple(resolved[key] for key in keys)


# ---------------------------------------------------------------------------
# 3. `@singledispatch` operation x receiver-type matrices (82264)
# ---------------------------------------------------------------------------


def _record_union_base(expr: ast.AST, out: list[str]) -> None:
    parts = extract_annotation_base(expr)
    if not parts:
        return
    leaf = parts[-1]
    if leaf not in _IGNORED_DISPATCH_TYPES and leaf not in out:
        out.append(leaf)


@singledispatch
def _subscript_union_elts(node: ast.AST) -> tuple[ast.AST, ...]:
    return (node,)


@_subscript_union_elts.register
def _subscript_union_tuple(node: ast.Tuple) -> tuple[ast.AST, ...]:
    return tuple(node.elts)


@singledispatch
def _extract_union_types(expr: object, out: list[str]) -> None:
    del expr, out


@_extract_union_types.register
def _extract_ast_union(expr: ast.AST, out: list[str]) -> None:
    _record_union_base(expr, out)


@singledispatch
def _is_bitor_op(op: ast.AST) -> bool:
    del op
    return False


@_is_bitor_op.register
def _bitor_true(op: ast.BitOr) -> bool:
    del op
    return True


@_extract_union_types.register
def _extract_bitor_union(expr: ast.BinOp, out: list[str]) -> None:
    if _is_bitor_op(expr.op):
        _extract_union_types(expr.left, out)
        _extract_union_types(expr.right, out)
        return
    _record_union_base(expr, out)


@_extract_union_types.register
def _extract_subscript_union(expr: ast.Subscript, out: list[str]) -> None:
    head = extract_pure_attr_chain(expr.value)
    if head and head[-1] == "Union":
        for elt in _subscript_union_elts(expr.slice):
            _extract_union_types(elt, out)
        return
    _record_union_base(expr, out)


def _is_singledispatch_decorator(dec: ast.expr) -> bool:
    parts = extract_pure_attr_chain(dec)
    return bool(parts) and parts[-1] in ("singledispatch", "singledispatchmethod")


@singledispatch
def _extract_register_decorator(dec: ast.AST) -> tuple[str, tuple[str, ...]]:
    """Return `(base_op_name, explicit_type_names)` if `dec` is `@<op>.register` or `@<op>.register(T)`."""
    del dec
    return ("", ())


@_extract_register_decorator.register
def _extract_bare_register(dec: ast.Attribute) -> tuple[str, tuple[str, ...]]:
    parts = extract_pure_attr_chain(dec)
    if len(parts) >= 2 and parts[-1] == "register":
        return (parts[-2], ())
    return ("", ())


@_extract_register_decorator.register
def _extract_call_register(dec: ast.Call) -> tuple[str, tuple[str, ...]]:
    parts = extract_pure_attr_chain(dec.func)
    if len(parts) >= 2 and parts[-1] == "register":
        types: list[str] = []
        for arg in dec.args:
            _extract_union_types(arg, types)
        return (parts[-2], tuple(types))
    return ("", ())


@singledispatch
def _count_single_stmt(stmt: ast.AST) -> int:
    del stmt
    return 1


@_count_single_stmt.register(ast.For)
@_count_single_stmt.register(ast.AsyncFor)
@_count_single_stmt.register(ast.While)
@_count_single_stmt.register(ast.If)
def _count_branch_or_loop_stmt(stmt: ast.For | ast.AsyncFor | ast.While | ast.If) -> int:
    return 1 + _count_ast_statements(stmt.body) + _count_ast_statements(stmt.orelse)


@_count_single_stmt.register(ast.With)
@_count_single_stmt.register(ast.AsyncWith)
def _count_with_stmt(stmt: ast.With | ast.AsyncWith) -> int:
    return 1 + _count_ast_statements(stmt.body)


@_count_single_stmt.register
def _count_try_stmt(stmt: ast.Try) -> int:
    return (
        1
        + _count_ast_statements(stmt.body)
        + _count_ast_statements(stmt.orelse)
        + _count_ast_statements(stmt.finalbody)
        + sum(1 + _count_ast_statements(h.body) for h in stmt.handlers)
    )


def _count_ast_statements(stmts: Sequence[ast.stmt]) -> int:
    return sum(_count_single_stmt(s) for s in _strip_docstring(stmts))


def _first_receiver_annotation_types(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    all_pos = [*fn_node.args.posonlyargs, *fn_node.args.args]
    for arg in all_pos:
        if arg.arg in _RECEIVER_PARAM_NAMES:
            continue
        types: list[str] = []
        _extract_union_types(arg.annotation, types)
        return tuple(types)
    return ()


@dataclass(frozen=True)
class _DispatchHandlerInfo:
    op_name: str
    receiver_types: tuple[str, ...]
    handler_name: str
    start_line: int
    end_line: int
    stmt_count: int


@dataclass(frozen=True)
class SingledispatchMatrixRow(QueryReportRow):
    """Cluster of `@singledispatch` operations repeatedly dispatching over shared receiver types."""

    owner_module: str
    rel_file: str
    operations: tuple[str, ...]
    receiver_types: tuple[str, ...]
    foreign_types: tuple[str, ...]
    matrix_cells: tuple[tuple[str, tuple[str, ...]], ...]
    source_spans: tuple[str, ...]
    repeated_statements: int
    shared_work_loc: int
    caller_count: int

    def matrix_summary(self) -> str:
        type_counts: dict[str, int] = defaultdict(int)
        for _op, rtypes in self.matrix_cells:
            for rt in rtypes:
                type_counts[rt] += 1
        op_total = len(self.operations)
        foreign_set = frozenset(self.foreign_types)
        cov = ", ".join(
            f"{rt}[{type_counts[rt]}/{op_total}{'*' if rt in foreign_set else ''}]"
            for rt in self.receiver_types
        )
        cells = ", ".join(
            f"{op}({','.join(rtypes)})" for op, rtypes in self.matrix_cells[:6]
        )
        if len(self.matrix_cells) > 6:
            cells += f", +{len(self.matrix_cells) - 6} ops"
        foreign_note = " (*=foreign type -> local decoder + typed views)" if foreign_set else ""
        return f"{op_total} ops x {len(self.receiver_types)} types [{cov}]{foreign_note}; matrix: {cells}"

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {
            "owner_module": self.owner_module,
            "rel_file": self.rel_file,
            "operations": list(self.operations),
            "receiver_types": list(self.receiver_types),
            "foreign_types": list(self.foreign_types),
            "matrix": {op: list(rtypes) for op, rtypes in self.matrix_cells},
            "source_spans": list(self.source_spans),
            "repeated_statements": self.repeated_statements,
            "shared_work_loc": self.shared_work_loc,
            "caller_count": self.caller_count,
        }


def _coalesce_line_spans(rel_file: str, intervals: Sequence[tuple[int, int]], *, max_gap: int = 8) -> tuple[str, ...]:
    if not intervals:
        return ()
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + max_gap:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return tuple(f"{rel_file}:{s}-{e}" for s, e in merged)


@singledispatch
def _collect_dispatch_candidate_fns(
    node: ast.AST, out: list[ast.FunctionDef | ast.AsyncFunctionDef]
) -> None:
    del node, out


@_collect_dispatch_candidate_fns.register(ast.FunctionDef)
@_collect_dispatch_candidate_fns.register(ast.AsyncFunctionDef)
def _collect_top_fn(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    out: list[ast.FunctionDef | ast.AsyncFunctionDef],
) -> None:
    out.append(node)


@_collect_dispatch_candidate_fns.register
def _collect_cls_fns(
    node: ast.ClassDef, out: list[ast.FunctionDef | ast.AsyncFunctionDef]
) -> None:
    for member in node.body:
        _collect_top_only_fn(member, out)


@singledispatch
def _collect_top_only_fn(
    node: ast.AST, out: list[ast.FunctionDef | ast.AsyncFunctionDef]
) -> None:
    del node, out


@_collect_top_only_fn.register(ast.FunctionDef)
@_collect_top_only_fn.register(ast.AsyncFunctionDef)
def _append_member_fn(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    out: list[ast.FunctionDef | ast.AsyncFunctionDef],
) -> None:
    out.append(node)


def find_singledispatch_matrices(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str] = (),
) -> list[SingledispatchMatrixRow]:
    """Discover `@singledispatch` operation x receiver-type clusters across modules."""
    known_short_classes = frozenset(rec.short_name for rec in index.classes_by_fqn.values())

    # Pre-count callers by callee short name across indexed call sites
    callers_by_short_op: dict[str, set[str]] = defaultdict(set)
    for sites in index.call_sites_by_path.values():
        for site in sites:
            callee_short = site[0]
            caller_scope = site[3]
            if callee_short and caller_scope:
                callers_by_short_op[callee_short].add(caller_scope)

    rows: list[SingledispatchMatrixRow] = []
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel_file, subtrees):
            continue
        try:
            src_text = Path(mod.source_path).read_text(encoding="utf-8")
        except OSError:
            continue
        if "singledispatch" not in src_text:
            continue
        try:
            tree = ast.parse(src_text, filename=mod.source_path)
        except SyntaxError:
            continue

        base_ops: dict[str, tuple[int, int, int]] = {}  # op_name -> (start_ln, end_ln, stmt_count)
        handlers_by_op: dict[str, list[_DispatchHandlerInfo]] = defaultdict(list)

        fn_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for top in tree.body:
            _collect_dispatch_candidate_fns(top, fn_nodes)

        for fn_node in fn_nodes:
            if not fn_node.decorator_list:
                continue
            dec_start = min((d.lineno for d in fn_node.decorator_list), default=fn_node.lineno)
            end_ln = max(_node_end_line(fn_node), fn_node.lineno)
            stmt_cnt = max(_count_ast_statements(fn_node.body), 1)
            if any(_is_singledispatch_decorator(d) for d in fn_node.decorator_list):
                base_ops[fn_node.name] = (dec_start, end_ln, stmt_cnt)
                continue

            reg_op = ""
            reg_types: list[str] = []
            for dec in fn_node.decorator_list:
                op_name, explicit_types = _extract_register_decorator(dec)
                if op_name:
                    reg_op = op_name
                    for rt in explicit_types:
                        if rt not in reg_types:
                            reg_types.append(rt)
            if reg_op:
                if not reg_types:
                    for rt in _first_receiver_annotation_types(fn_node):
                        if rt not in reg_types:
                            reg_types.append(rt)
                if reg_types:
                    handlers_by_op[reg_op].append(
                        _DispatchHandlerInfo(
                            op_name=reg_op,
                            receiver_types=tuple(reg_types),
                            handler_name=fn_node.name,
                            start_line=dec_start,
                            end_line=end_ln,
                            stmt_count=stmt_cnt,
                        )
                    )

        active_ops = [op for op in base_ops if handlers_by_op.get(op)]
        if len(active_ops) < 3:
            continue

        # Connected components over shared receiver types
        types_by_op: dict[str, frozenset[str]] = {
            op: frozenset(rt for h in handlers_by_op[op] for rt in h.receiver_types)
            for op in active_ops
        }
        ops_by_type: dict[str, set[str]] = defaultdict(set)
        for op, rtypes in types_by_op.items():
            for rt in rtypes:
                ops_by_type[rt].add(op)

        visited_ops: set[str] = set()
        for seed_op in active_ops:
            if seed_op in visited_ops:
                continue
            comp_ops: list[str] = []
            queue = [seed_op]
            visited_ops.add(seed_op)
            while queue:
                cur = queue.pop()
                comp_ops.append(cur)
                for rt in types_by_op[cur]:
                    # Only bridge through types shared by >= 2 operations!
                    if len(ops_by_type[rt]) < 2:
                        continue
                    for nxt in ops_by_type[rt]:
                        if nxt not in visited_ops:
                            visited_ops.add(nxt)
                            queue.append(nxt)

            if len(comp_ops) < 3:
                continue
            comp_ops.sort(key=lambda op: base_ops[op][0])

            type_freq: dict[str, int] = defaultdict(int)
            for op in comp_ops:
                for rt in types_by_op[op]:
                    type_freq[rt] += 1
            ordered_types = tuple(
                sorted(type_freq, key=lambda rt: (-type_freq[rt], rt))
            )
            shared_type_count = sum(1 for rt in ordered_types if type_freq[rt] >= 2)
            if shared_type_count < 1 or (len(comp_ops) < 4 and len(ordered_types) < 2):
                continue

            intervals: list[tuple[int, int]] = []
            repeated_stmts = 0
            raw_loc = 0
            matrix_cells: list[tuple[str, tuple[str, ...]]] = []
            distinct_callers: set[str] = set()

            for op in comp_ops:
                b_start, b_end, b_stmts = base_ops[op]
                intervals.append((b_start, b_end))
                repeated_stmts += b_stmts
                raw_loc += b_end - b_start + 1
                op_types_seen: list[str] = []
                for h in handlers_by_op[op]:
                    intervals.append((h.start_line, h.end_line))
                    repeated_stmts += h.stmt_count
                    raw_loc += h.end_line - h.start_line + 1
                    for rt in h.receiver_types:
                        if rt not in op_types_seen:
                            op_types_seen.append(rt)
                op_types_ordered = tuple(rt for rt in ordered_types if rt in op_types_seen)
                matrix_cells.append((op, op_types_ordered))
                distinct_callers.update(
                    c for c in callers_by_short_op.get(op, ()) if not c.endswith(f".{op}")
                )

            # Shared/removable work estimate: eliminating repeated `@singledispatch` plumbing
            # and per-type field/state decoding across N operations (~68% of raw cluster LOC,
            # matching the measured -201 net LOC on `layer_cache.py`'s ~295-LOC 9-op cluster).
            shared_work_loc = max(int(round(raw_loc * 0.68)), len(comp_ops) * 4)
            spans = _coalesce_line_spans(rel_file, intervals)
            foreign_types = tuple(rt for rt in ordered_types if rt not in known_short_classes)
            first_ln = base_ops[comp_ops[0]][0]

            rows.append(
                SingledispatchMatrixRow(
                    location=f"{rel_file}:{first_ln}",
                    owner_module=mod.import_name,
                    rel_file=rel_file,
                    operations=tuple(comp_ops),
                    receiver_types=ordered_types,
                    foreign_types=foreign_types,
                    matrix_cells=tuple(matrix_cells),
                    source_spans=spans,
                    repeated_statements=repeated_stmts,
                    shared_work_loc=shared_work_loc,
                    caller_count=len(distinct_callers),
                )
            )

    rows.sort(key=lambda r: (-r.shared_work_loc, -len(r.operations), r.location))
    return rows
