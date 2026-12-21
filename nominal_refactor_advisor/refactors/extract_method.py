"""Bounded statement-span method/function extraction with free-variable binding."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from functools import singledispatch

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    end_line_numbers,
    statement_start_line,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin
from collections.abc import Iterable

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _line_start_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _source_segment_single_line(source: str, node: ast.AST) -> str:
    segment = ast.get_source_segment(source, node)
    if not segment:
        return ""
    return " ".join(part.strip() for part in segment.splitlines()).strip()


def _end_line_of(stmt: ast.stmt) -> int:
    ends = end_line_numbers(stmt)
    return ends[0] if ends else stmt.lineno


def _all_param_names(args: ast.arguments) -> tuple[str, ...]:
    names: list[str] = []
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        names.append(arg.arg)
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return tuple(names)


def _param_annotations(source: str, args: ast.arguments) -> dict[str, str]:
    annotations: dict[str, str] = {}
    all_args: list[ast.arg] = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg:
        all_args.append(args.vararg)
    if args.kwarg:
        all_args.append(args.kwarg)
    for arg in all_args:
        decls = declared_annotations(arg)
        if decls:
            rendered = _source_segment_single_line(source, decls[0])
            if rendered:
                annotations[arg.arg] = rendered
    return annotations


def _decorator_leaf_name(node: ast.AST) -> str:
    match node:
        case ast.Name():
            return node.id
        case ast.Attribute():
            return node.attr
    return ''


def _decorator_leaf_names(fn: _FunctionNode) -> tuple[str, ...]:
    return tuple(name for dec in fn.decorator_list if (name := _decorator_leaf_name(dec)))


def _record_local_annotation(stmt: ast.stmt, source: str, out: dict[str, str]) -> None:
    match stmt:
        case ast.AnnAssign():
            target_name = _plain_name_id(stmt.target)
            if target_name:
                rendered = _source_segment_single_line(source, stmt.annotation)
                if rendered:
                    out[target_name] = rendered
    return None


def _collect_local_annotations(source: str, stmts: Sequence[ast.stmt]) -> dict[str, str]:
    annotations: dict[str, str] = {}
    for stmt in stmts:
        _record_local_annotation(stmt, source, annotations)
    return annotations


class _FunctionLocator(ast.NodeVisitor):
    """Find a target method/function by `(owner_qualname, method_name)` and sibling names."""

    def __init__(self, owner_qualname: str, method_name: str) -> None:
        self._target_parts = tuple(p for p in owner_qualname.split(".") if p)
        self._method_name = method_name
        self._class_stack: list[str] = []
        self.matched: list[_FunctionNode] = []
        self.sibling_names: set[str] = set()

    def _visit_scope_body(self, body: Sequence[ast.stmt]) -> None:
        if tuple(self._class_stack) == self._target_parts:
            for stmt in body:
                _record_sibling_member(stmt, self)
            return
        for stmt in body:
            _descend_into_class(stmt, self)

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_scope_body(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self._visit_scope_body(node.body)
        self._class_stack.pop()


def _record_sibling_member(stmt: ast.stmt, locator: _FunctionLocator) -> None:
    match stmt:
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            locator.sibling_names.add(stmt.name)
            if stmt.name == locator._method_name:
                locator.matched.append(stmt)
        case ast.ClassDef():
            locator.sibling_names.add(stmt.name)
    return None


def _descend_into_class(stmt: ast.stmt, locator: _FunctionLocator) -> None:
    match stmt:
        case ast.ClassDef():
            locator.visit(stmt)
    return None


@singledispatch
def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    for child in ast.iter_child_nodes(node):
        _collect_target_names(child, out)


@_collect_target_names.register
def _collect_target_names_name(node: ast.Name, out: set[str]) -> None:
    out.add(node.id)


def _record_name_access(_ctx: ast.expr_context, name: str, collector: _ScopeBindingCollector) -> None:
    match _ctx:
        case ast.Load():
            collector._record_read(name)
        case ast.Store() | ast.Del():
            collector._record_store(name)
    return None


def _plain_name_id(node: ast.AST) -> str:
    match node:
        case ast.Name():
            return node.id
    return ''


def _is_async_fn(_node: ast.AST) -> bool:
    match _node:
        case ast.AsyncFunctionDef():
            return True
    return False


class _ScopeBindingCollector:
    """Collect reads before local writes and all local bindings across a statement slice."""

    def __init__(self) -> None:
        self.reads_in_order: list[str] = []
        self._reads_seen: set[str] = set()
        self.stored_in_order: list[str] = []
        self._stored_seen: set[str] = set()
        self._shadow_scopes: list[set[str]] = []

    def _is_shadowed(self, name: str) -> bool:
        return any(name in scope for scope in self._shadow_scopes)

    def _record_read(self, name: str) -> None:
        if self._is_shadowed(name):
            return
        if name not in self._stored_seen and name not in self._reads_seen:
            self._reads_seen.add(name)
            self.reads_in_order.append(name)

    def _record_store(self, name: str) -> None:
        if self._is_shadowed(name):
            return
        if name not in self._stored_seen:
            self._stored_seen.add(name)
            self.stored_in_order.append(name)

    def scan(self, node: ast.AST) -> None:
        _scan_scope_binding(node, self)

    def scan_comprehension(
        self,
        generators: Sequence[ast.comprehension],
        body_exprs: Sequence[ast.expr],
    ) -> None:
        if not generators:
            for expr in body_exprs:
                self.scan(expr)
            return
        self.scan(generators[0].iter)
        scope: set[str] = set()
        self._shadow_scopes.append(scope)
        try:
            for idx, gen in enumerate(generators):
                if idx > 0:
                    self.scan(gen.iter)
                _collect_target_names(gen.target, scope)
                for cond in gen.ifs:
                    self.scan(cond)
            for expr in body_exprs:
                self.scan(expr)
        finally:
            self._shadow_scopes.pop()


def _scan_scope_binding(node: ast.AST, collector: _ScopeBindingCollector) -> None:
    match node:
        case ast.Name():
            _record_name_access(node.ctx, node.id, collector)
        case ast.AugAssign():
            target_name = _plain_name_id(node.target)
            if target_name:
                collector._record_read(target_name)
                collector.scan(node.value)
                collector._record_store(target_name)
                return
            collector.scan(node.target)
            collector.scan(node.value)
        case ast.ExceptHandler():
            if node.type:
                collector.scan(node.type)
            if node.name:
                collector._record_store(node.name)
            for stmt in node.body:
                collector.scan(stmt)
        case ast.Import():
            for alias in node.names:
                bound = alias.asname if alias.asname else alias.name.split('.', 1)[0]
                collector._record_store(bound)
        case ast.ImportFrom():
            for alias in node.names:
                if alias.name == '*':
                    continue
                bound = alias.asname if alias.asname else alias.name
                collector._record_store(bound)
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            for dec in node.decorator_list:
                collector.scan(dec)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default:
                    collector.scan(default)
            collector._record_store(node.name)
            nested_params = set(_all_param_names(node.args))
            collector._shadow_scopes.append(nested_params)
            try:
                for stmt in node.body:
                    collector.scan(stmt)
            finally:
                collector._shadow_scopes.pop()
        case ast.ClassDef():
            for dec in node.decorator_list:
                collector.scan(dec)
            for base in node.bases:
                collector.scan(base)
            for kw in node.keywords:
                collector.scan(kw.value)
            collector._record_store(node.name)
        case ast.Lambda():
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default:
                    collector.scan(default)
            collector._shadow_scopes.append(set(_all_param_names(node.args)))
            try:
                collector.scan(node.body)
            finally:
                collector._shadow_scopes.pop()
        case ast.ListComp() | ast.SetComp() | ast.GeneratorExp():
            collector.scan_comprehension(node.generators, (node.elt,))
        case ast.DictComp():
            collector.scan_comprehension(node.generators, (node.key, node.value))
        case _:
            for child in ast.iter_child_nodes(node):
                _scan_scope_binding(child, collector)

def _control_flow_probe(_roots: Iterable[ast.AST]):
    has_return = False
    has_yield = False
    has_scope_mutation = False
    has_outer_loop_jump = False
    _loop_depth = 0

    def _visit_children(_cur: ast.AST) -> None:
        for _ch in ast.iter_child_nodes(_cur):
            _visit(_ch)

    def _visit(_node: ast.AST) -> None:
        nonlocal _loop_depth, has_outer_loop_jump, has_return, has_scope_mutation, has_yield
        match _node:
            case ast.Return():
                has_return = True
            case ast.Yield():
                has_yield = True
            case ast.YieldFrom():
                has_yield = True
            case ast.Global():
                has_scope_mutation = True
            case ast.Nonlocal():
                has_scope_mutation = True
            case ast.Break():
                if _loop_depth == 0:
                    has_outer_loop_jump = True
            case ast.Continue():
                if _loop_depth == 0:
                    has_outer_loop_jump = True
            case ast.For():
                _loop_depth += 1
                _visit_children(_node)
                _loop_depth -= 1
            case ast.AsyncFor():
                _loop_depth += 1
                _visit_children(_node)
                _loop_depth -= 1
            case ast.While():
                _loop_depth += 1
                _visit_children(_node)
                _loop_depth -= 1
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                return
            case ast.ClassDef():
                return
            case _:
                _visit_children(_node)
    for _root in _roots:
        _visit(_root)
    return (has_outer_loop_jump, has_return, has_scope_mutation, has_yield)


def _stmt_always_returns(_stmt: ast.stmt) -> bool:
    match _stmt:
        case ast.Return() | ast.Raise():
            return True
        case ast.If():
            return bool(_stmt.orelse) and _stmts_always_return(_stmt.body) and _stmts_always_return(_stmt.orelse)
        case ast.With() | ast.AsyncWith():
            return _stmts_always_return(_stmt.body)
        case ast.Try():
            if _stmt.finalbody and _stmts_always_return(_stmt.finalbody):
                return True
            body_ok = _stmts_always_return(_stmt.body) or (bool(_stmt.orelse) and _stmts_always_return(_stmt.orelse))
            return body_ok and all((_stmts_always_return(h.body) for h in _stmt.handlers))
    return False


def _stmts_always_return(stmts: Sequence[ast.stmt]) -> bool:
    return any(_stmt_always_returns(stmt) for stmt in stmts)


def _dedent_and_reindent(lines: Sequence[str], target_indent: str) -> str:
    non_blank = [line for line in lines if line.strip()]
    min_indent = min((len(line) - len(line.lstrip(" ")) for line in non_blank), default=0)
    rendered: list[str] = []
    for line in lines:
        if not line.strip():
            rendered.append("\n")
        else:
            rendered.append(f"{target_indent}{line[min_indent:]}")
    return "".join(rendered)


@dataclass(frozen=True, kw_only=True)
class ExtractMethodOperation(RepositorySourceReprovedOperation):
    """Extract a contiguous statement span in a method or function into a named helper."""

    owner_qualname: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec())
    method_name: str
    start_line: int
    end_line: int
    helper_name: str

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if not self.helper_name.isidentifier():
            raise ValueError(f"invalid helper name {self.helper_name!r}")
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError(
                f"invalid line range {self.start_line}-{self.end_line}: must satisfy 1 <= start <= end"
            )
        source_path = self.target.file_path
        if not source_path:
            raise ValueError("extract-method requires a target file_path")
        parsed = snapshot.parsed_module_for_source_path(source_path)
        locator = _FunctionLocator(self.owner_qualname, self.method_name)
        locator.visit(parsed.module)
        if len(locator.matched) != 1:
            owner_label = f"{self.owner_qualname}." if self.owner_qualname else ""
            raise ValueError(
                f"expected exactly one definition of {owner_label}{self.method_name} in {source_path}; "
                f"found {len(locator.matched)}"
            )
        if self.helper_name in locator.sibling_names:
            raise ValueError(
                f"helper name {self.helper_name!r} already exists in target scope"
            )
        fn_node = locator.matched[0]
        is_async = _is_async_fn(fn_node)

        # Select contiguous top-level statements inside fn_node.body overlapping [start_line, end_line].
        selected_indices: list[int] = []
        for idx, stmt in enumerate(fn_node.body):
            s_start = statement_start_line(stmt)
            s_end = _end_line_of(stmt)
            if s_end < self.start_line or s_start > self.end_line:
                continue
            if s_start < self.start_line or s_end > self.end_line:
                raise ValueError(
                    f"line range {self.start_line}-{self.end_line} cuts through statement at lines {s_start}-{s_end}"
                )
            selected_indices.append(idx)
        if not selected_indices:
            raise ValueError(
                f"no top-level statements in {self.method_name} fall within lines {self.start_line}-{self.end_line}"
            )
        first_idx = selected_indices[0]
        last_idx = selected_indices[-1]
        if selected_indices != list(range(first_idx, last_idx + 1)):
            raise ValueError("selected statements must form a contiguous span")

        before_stmts = fn_node.body[:first_idx]
        span_stmts = fn_node.body[first_idx : last_idx + 1]
        after_stmts = fn_node.body[last_idx + 1 :]

        # Control-flow safety check.
        _cf_has_outer_loop_jump, _cf_has_return, _cf_has_scope_mutation, _cf_has_yield = _control_flow_probe(span_stmts)
        if _cf_has_yield:
            raise ValueError("cannot extract a statement span containing yield / yield from")
        if _cf_has_scope_mutation:
            raise ValueError("cannot extract a statement span containing global / nonlocal")
        if _cf_has_outer_loop_jump:
            raise ValueError("cannot extract a statement span containing break / continue targeting an outer loop")

        tail_returns = False
        if _cf_has_return:
            if after_stmts or not _stmts_always_return(span_stmts):
                raise ValueError(
                    "cannot extract a span with an early return that falls through to later statements"
                )
            tail_returns = True

        # Determine receiver kind (instance / classmethod / staticmethod / module function).
        decorators = _decorator_leaf_names(fn_node)
        all_params = _all_param_names(fn_node.args)
        receiver_param = ""
        helper_decorator = ""
        call_prefix = ""
        if self.owner_qualname:
            if "staticmethod" in decorators:
                helper_decorator = "@staticmethod"
                call_prefix = f"{self.owner_qualname.rsplit('.', 1)[-1]}."
            elif "classmethod" in decorators:
                receiver_param = all_params[0] if all_params else "cls"
                helper_decorator = "@classmethod"
                call_prefix = f"{receiver_param}."
            else:
                receiver_param = all_params[0] if all_params else "self"
                call_prefix = f"{receiver_param}."

        # Dataflow analysis: bound before span, read inside span, written inside span, read after span.
        before_collector = _ScopeBindingCollector()
        for stmt in before_stmts:
            before_collector.scan(stmt)
        bound_before: set[str] = set(all_params) | set(before_collector.stored_in_order)

        span_collector = _ScopeBindingCollector()
        for stmt in span_stmts:
            span_collector.scan(stmt)

        after_collector = _ScopeBindingCollector()
        for stmt in after_stmts:
            after_collector.scan(stmt)

        # Free inputs: local names read in span (before local store) that were bound before span,
        # excluding the method receiver (`self` / `cls`).
        free_inputs = tuple(
            name
            for name in span_collector.reads_in_order
            if name in bound_before and name != receiver_param
        )

        # Live outputs: names stored in span that are read in statements after span.
        after_reads = set(after_collector.reads_in_order)
        live_outputs = tuple(
            name
            for name in span_collector.stored_in_order
            if name in after_reads and name != receiver_param
        )

        # Gather parameter and return type annotations.
        ann_map = _param_annotations(parsed.source, fn_node.args)
        ann_map.update(_collect_local_annotations(parsed.source, before_stmts))
        formatted_params: list[str] = []
        if receiver_param:
            formatted_params.append(receiver_param)
        for name in free_inputs:
            ann = ann_map.get(name, "")
            formatted_params.append(f"{name}: {ann}" if ann else name)

        ret_ann_suffix = ""
        if tail_returns:
            fn_ret_decls = declared_annotations(fn_node)
            if fn_ret_decls:
                ret_src = _source_segment_single_line(parsed.source, fn_ret_decls[0])
                if ret_src:
                    ret_ann_suffix = f" -> {ret_src}"
        elif not live_outputs:
            ret_ann_suffix = " -> None"

        # Render extracted helper body and call replacement.
        lines = parsed.source.splitlines(keepends=True)
        offsets = _line_start_offsets(parsed.source)

        span_start_line = statement_start_line(span_stmts[0])
        span_end_line = _end_line_of(span_stmts[-1])
        span_start_off = offsets[span_start_line - 1]
        span_end_off = offsets[span_end_line]

        fn_indent = " " * fn_node.col_offset
        body_indent = f"{fn_indent}    "
        stmt_indent = " " * span_stmts[0].col_offset

        raw_span_lines = lines[span_start_line - 1 : span_end_line]
        helper_body = _dedent_and_reindent(raw_span_lines, body_indent)
        if not helper_body.endswith("\n"):
            helper_body += "\n"
        if not tail_returns and live_outputs:
            ret_targets = ", ".join(live_outputs)
            helper_body += f"{body_indent}return {ret_targets}\n"

        def_kw = "async def" if is_async else "def"
        header_lines: list[str] = ["\n"]
        if helper_decorator:
            header_lines.append(f"{fn_indent}{helper_decorator}\n")
        header_lines.append(
            f"{fn_indent}{def_kw} {self.helper_name}({', '.join(formatted_params)}){ret_ann_suffix}:\n"
        )
        helper_source = "".join(header_lines) + helper_body

        call_args = ", ".join(free_inputs)
        await_prefix = "await " if is_async else ""
        call_expr = f"{await_prefix}{call_prefix}{self.helper_name}({call_args})"
        if tail_returns:
            call_line = f"{stmt_indent}return {call_expr}\n"
        elif live_outputs:
            lhs = ", ".join(live_outputs)
            call_line = f"{stmt_indent}{lhs} = {call_expr}\n"
        else:
            call_line = f"{stmt_indent}{call_expr}\n"

        fn_end_line = _end_line_of(fn_node)
        insert_offset = offsets[fn_end_line]

        replacements = (
            SourceTextSpanReplacement.from_offsets(
                start_offset=span_start_off,
                end_offset=span_end_off,
                replacement_source=call_line,
            ),
            SourceTextSpanReplacement.from_offsets(
                start_offset=insert_offset,
                end_offset=insert_offset,
                replacement_source=helper_source,
            ),
        )
        return (
            SourceTextGeometry(parsed.source).nominal_edit(
                file_path=source_path,
                replacements=replacements,
            ),
        )
