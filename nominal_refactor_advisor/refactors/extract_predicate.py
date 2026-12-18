"""Extract a repeated predicate expression across sibling methods into a class helper."""

from __future__ import annotations

import ast
from functools import singledispatch
import symtable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    end_column_offsets,
    end_line_numbers,
    variadic_parameters,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import (
    SourceRewriteTarget,
)
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)


class _HelperKind:
    """Nominal helper dispatch kind for an extracted class predicate."""

    def render_header(
        self, helper_name: str, formatted_params: list[str], indent: str
    ) -> str:
        raise NotImplementedError

    def allows_instance_helper(self) -> bool:
        return False

    def allows_classmethod_helper(self) -> bool:
        return False


class _StaticHelperKind(_HelperKind):
    def render_header(
        self, helper_name: str, formatted_params: list[str], indent: str
    ) -> str:
        sig_args = ", ".join(formatted_params)
        return (
            f"{indent}@staticmethod\n"
            f"{indent}def {helper_name}({sig_args}) -> bool:\n"
        )


class _BoundHelperKind(_HelperKind):
    def allows_classmethod_helper(self) -> bool:
        return True


class _ClassmethodHelperKind(_BoundHelperKind):
    def render_header(
        self, helper_name: str, formatted_params: list[str], indent: str
    ) -> str:
        sig_args = ", ".join(["cls", *formatted_params])
        return (
            f"{indent}@classmethod\n"
            f"{indent}def {helper_name}({sig_args}) -> bool:\n"
        )


class _InstanceHelperKind(_BoundHelperKind):
    def render_header(
        self, helper_name: str, formatted_params: list[str], indent: str
    ) -> str:
        sig_args = ", ".join(["self", *formatted_params])
        return f"{indent}def {helper_name}({sig_args}) -> bool:\n"

    def allows_instance_helper(self) -> bool:
        return True


_STATIC_HELPER: _HelperKind = _StaticHelperKind()
_CLASSMETHOD_HELPER: _HelperKind = _ClassmethodHelperKind()
_INSTANCE_HELPER: _HelperKind = _InstanceHelperKind()


def _decorator_simple_names(decorators: list[ast.expr]) -> frozenset[str]:
    return frozenset(ast.unparse(dec).split(".")[-1] for dec in decorators)


@dataclass(frozen=True)
class _MethodKindInfo:
    kind: _HelperKind
    receiver_name: str

    @classmethod
    def from_method(
        cls, method: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> _MethodKindInfo:
        decorators = _decorator_simple_names(method.decorator_list)
        all_pos = [*method.args.posonlyargs, *method.args.args]
        first_arg = all_pos[0].arg if all_pos else ""
        if "staticmethod" in decorators:
            return cls(kind=_STATIC_HELPER, receiver_name="")
        if "classmethod" in decorators:
            return cls(kind=_CLASSMETHOD_HELPER, receiver_name=first_arg or "cls")
        return cls(kind=_INSTANCE_HELPER, receiver_name=first_arg or "self")

    def call_prefix(self, cls_name: str) -> str:
        return self.receiver_name or cls_name


class _ClassLocateVisitor(ast.NodeVisitor):
    """Locate a ClassDef matching a simple or dotted class qualname."""

    def __init__(self, target_qualname: str) -> None:
        self.target_qualname = target_qualname
        self._stack: list[str] = []
        self.matched_class: ast.ClassDef | None = None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        qualname = ".".join(self._stack)
        if qualname == self.target_qualname or (
            "." not in self.target_qualname and node.name == self.target_qualname
        ):
            if self.matched_class is None:
                self.matched_class = node
        self.generic_visit(node)
        self._stack.pop()


class _DirectClassMemberCollector(ast.NodeVisitor):
    """Collect direct method definitions and member names on a ClassDef."""

    def __init__(self) -> None:
        self.methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.member_names: set[str] = set()

    def collect(self, cls_node: ast.ClassDef) -> None:
        for stmt in cls_node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.methods.append(node)
        self.member_names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.methods.append(node)
        self.member_names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.member_names.add(node.name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._record_target(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_target(node.target)

    def _record_target(self, target: ast.expr) -> None:
        recorder = _TargetNameRecorder(self.member_names)
        recorder.visit(target)


class _TargetNameRecorder(ast.NodeVisitor):
    def __init__(self, names: set[str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> None:
        self.names.add(node.id)


class _MethodLocalCollector(ast.NodeVisitor):
    """Collect parameter names, local assignments, and parameter annotations for a method."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.bound_names: set[str] = set()
        self.param_annotations: dict[str, str] = {}
        self._pending_name: str = ""

    def collect_method(self, method: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        all_args: list[ast.arg] = [
            *method.args.posonlyargs,
            *method.args.args,
            *method.args.kwonlyargs,
            *variadic_parameters(method.args),
        ]
        for arg in all_args:
            self.bound_names.add(arg.arg)
            for annotation in declared_annotations(arg):
                ann_src = ast.get_source_segment(self.source, annotation)
                self.param_annotations[arg.arg] = ann_src or ast.unparse(annotation)
        for stmt in method.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.bound_names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.bound_names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.bound_names.add(node.name)

    def visit_Name(self, node: ast.Name) -> None:
        self._pending_name = node.id
        self.visit(node.ctx)

    def visit_Store(self, _node: ast.Store) -> None:
        self.bound_names.add(self._pending_name)

    def visit_Del(self, _node: ast.Del) -> None:
        self.bound_names.add(self._pending_name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.bound_names.add(node.name)
        self.generic_visit(node)


def _symtable_free_names(expr_source: str) -> frozenset[str]:
    """Return names referenced from enclosing/global scope in an expression."""
    root = symtable.symtable(expr_source, "<predicate>", "eval")
    free_names: set[str] = set()
    stack = [root]
    while stack:
        table = stack.pop()
        for sym in table.get_symbols():
            if sym.is_referenced() and sym.is_global():
                free_names.add(sym.get_name())
        stack.extend(table.get_children())
    return frozenset(free_names)


class _OrderedFreeNameCollector(ast.NodeVisitor):
    """Collect free variable names in stable left-to-right AST order."""

    def __init__(self, allowed_free_names: frozenset[str]) -> None:
        self._allowed = allowed_free_names
        self._seen: set[str] = set()
        self._pending_name: str = ""
        self.names: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self._pending_name = node.id
        self.visit(node.ctx)

    def visit_Load(self, _node: ast.Load) -> None:
        name = self._pending_name
        if name in self._allowed and name not in self._seen:
            self._seen.add(name)
            self.names.append(name)


def _ordered_free_load_names(expr: ast.expr) -> tuple[str, ...]:
    free_set = _symtable_free_names(ast.unparse(expr))
    collector = _OrderedFreeNameCollector(free_set)
    collector.visit(expr)
    return tuple(collector.names)




def _ast_key(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


@singledispatch
def _is_none_literal(_node: ast.expr) -> bool:
    return False


@_is_none_literal.register(ast.Constant)
def _is_none_literal_const(node: ast.Constant) -> bool:
    return node.value is None


@singledispatch
def _is_identity_cmp(_op: ast.cmpop) -> bool:
    return False


@_is_identity_cmp.register(ast.Is)
@_is_identity_cmp.register(ast.IsNot)
def _is_identity_cmp_hit(_op: ast.Is | ast.IsNot) -> bool:
    return True


@singledispatch
def _is_isinstance_name(_expr: ast.expr) -> bool:
    return False


@_is_isinstance_name.register(ast.Name)
def _is_isinstance_name_ident(expr: ast.Name) -> bool:
    return expr.id == "isinstance"


@singledispatch
def _record_narrowing_target(_node: ast.AST, _targets: dict[str, str]) -> None:
    return


@_record_narrowing_target.register(ast.Compare)
def _record_narrowing_compare(node: ast.Compare, targets: dict[str, str]) -> None:
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return
    if not _is_identity_cmp(node.ops[0]):
        return
    left, right = node.left, node.comparators[0]
    if _is_none_literal(right) and not _is_none_literal(left):
        targets[_ast_key(left)] = ast.unparse(left)
    elif _is_none_literal(left) and not _is_none_literal(right):
        targets[_ast_key(right)] = ast.unparse(right)


@_record_narrowing_target.register(ast.Call)
def _record_narrowing_call(node: ast.Call, targets: dict[str, str]) -> None:
    if node.args and _is_isinstance_name(node.func):
        subject = node.args[0]
        targets[_ast_key(subject)] = ast.unparse(subject)


def _collect_narrowing_targets(predicate_ast: ast.expr) -> dict[str, str]:
    targets: dict[str, str] = {}
    for node in ast.walk(predicate_ast):
        _record_narrowing_target(node, targets)
    return targets


@singledispatch
def _deref_base(_node: ast.AST) -> tuple[ast.expr, int] | None:
    return None


@_deref_base.register(ast.Attribute)
@_deref_base.register(ast.Subscript)
def _deref_base_value(node: ast.Attribute | ast.Subscript) -> tuple[ast.expr, int] | None:
    return (node.value, node.lineno)


@_deref_base.register(ast.Call)
def _deref_base_call(node: ast.Call) -> tuple[ast.expr, int] | None:
    return (node.func, node.lineno)


def _find_deref_hit(
    stmts: Sequence[ast.stmt],
    target_dumps: dict[str, str],
) -> tuple[int, str] | None:
    best: tuple[int, str] | None = None
    for stmt in stmts:
        for node in ast.walk(stmt):
            pair = _deref_base(node)
            if pair is None:
                continue
            base, lineno = pair
            label = target_dumps.get(_ast_key(base))
            if label is not None and (best is None or lineno < best[0]):
                best = (lineno, label)
    return best


@singledispatch
def _is_exit_stmt(_stmt: ast.stmt) -> bool:
    return False


@_is_exit_stmt.register(ast.Return)
@_is_exit_stmt.register(ast.Raise)
@_is_exit_stmt.register(ast.Continue)
@_is_exit_stmt.register(ast.Break)
def _is_exit_stmt_hit(_stmt: ast.stmt) -> bool:
    return True


def _exits_block(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and _is_exit_stmt(stmts[-1])


@singledispatch
def _unwrap_not(_expr: ast.expr) -> ast.expr | None:
    return None


@_unwrap_not.register(ast.UnaryOp)
def _unwrap_not_unary(expr: ast.UnaryOp) -> ast.expr | None:
    return expr.operand if _is_not_op(expr.op) else None


@singledispatch
def _is_not_op(_op: ast.unaryop) -> bool:
    return False


@_is_not_op.register(ast.Not)
def _is_not_op_hit(_op: ast.Not) -> bool:
    return True


def _test_matches_dump(test: ast.expr, target_dump: str) -> bool:
    if _ast_key(test) == target_dump:
        return True
    unwrapped = _unwrap_not(test)
    return unwrapped is not None and _ast_key(unwrapped) == target_dump


@singledispatch
def _nested_stmt_lists(_stmt: ast.stmt) -> tuple[list[ast.stmt], ...]:
    return ()


@_nested_stmt_lists.register(ast.If)
@_nested_stmt_lists.register(ast.For)
@_nested_stmt_lists.register(ast.AsyncFor)
@_nested_stmt_lists.register(ast.While)
def _nested_stmt_lists_branch(
    stmt: ast.If | ast.For | ast.AsyncFor | ast.While,
) -> tuple[list[ast.stmt], ...]:
    return tuple(part for part in (stmt.body, stmt.orelse) if part)


@_nested_stmt_lists.register(ast.With)
@_nested_stmt_lists.register(ast.AsyncWith)
def _nested_stmt_lists_with(stmt: ast.With | ast.AsyncWith) -> tuple[list[ast.stmt], ...]:
    return (stmt.body,) if stmt.body else ()


@_nested_stmt_lists.register(ast.Try)
@_nested_stmt_lists.register(ast.TryStar)
def _nested_stmt_lists_try(stmt: ast.Try | ast.TryStar) -> tuple[list[ast.stmt], ...]:
    parts = [part for part in (stmt.body, stmt.orelse, stmt.finalbody) if part]
    parts.extend(handler.body for handler in stmt.handlers if handler.body)
    return tuple(parts)


@singledispatch
def _as_if_stmt(_stmt: ast.stmt) -> ast.If | None:
    return None


@_as_if_stmt.register(ast.If)
def _as_if_stmt_hit(stmt: ast.If) -> ast.If | None:
    return stmt


def _scan_block_for_narrowing_loss(
    stmts: list[ast.stmt],
    predicate_dump: str,
    target_dumps: dict[str, str],
    method_name: str,
    out: list[tuple[str, int, str]],
) -> None:
    for idx, stmt in enumerate(stmts):
        if_stmt = _as_if_stmt(stmt)
        if if_stmt is not None and _test_matches_dump(if_stmt.test, predicate_dump):
            guarded: list[ast.stmt] = []
            if _exits_block(if_stmt.body):
                guarded.extend(stmts[idx + 1 :])
            else:
                guarded.extend(if_stmt.body)
            if if_stmt.orelse:
                guarded.extend(if_stmt.orelse)
            hit = _find_deref_hit(guarded, target_dumps)
            if hit is not None:
                out.append((method_name, hit[0], hit[1]))
                return
        for child_body in _nested_stmt_lists(stmt):
            _scan_block_for_narrowing_loss(
                child_body, predicate_dump, target_dumps, method_name, out
            )


def narrowing_loss_sites(
    predicate_ast: ast.expr,
    methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
) -> list[tuple[str, int, str]]:
    """Return `(method_name, deref_line, narrowed_expr)` sites where extracting `predicate_ast`
    into a `-> bool` helper would break static Optional/type narrowing for following dereferences."""
    targets = _collect_narrowing_targets(predicate_ast)
    if not targets:
        return []
    predicate_dump = _ast_key(predicate_ast)
    losses: list[tuple[str, int, str]] = []
    for method in methods:
        _scan_block_for_narrowing_loss(
            method.body, predicate_dump, targets, method.name, losses
        )
    return losses


class _PredicateExprMatcher(ast.NodeVisitor):
    """Find non-overlapping AST expression nodes matching a target normalized AST dump."""

    def __init__(self, target_dump: str) -> None:
        self.target_dump = target_dump
        self.matches: list[ast.expr] = []

    def generic_visit(self, node: ast.AST) -> None:
        if ast.dump(node, include_attributes=False) == self.target_dump:
            # target_dump is produced from an ast.expr, so any exact dump match is an ast.expr.
            self.matches.append(cast(ast.expr, node))
            return
        super().generic_visit(node)


def _line_start_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _expr_char_span(
    node: ast.expr, line_offsets: list[int], lines: list[str]
) -> tuple[int, int]:
    start_line_offset = line_offsets[node.lineno - 1]
    end_lines = end_line_numbers(node)
    end_line = end_lines[0] if end_lines else node.lineno
    end_line_offset = line_offsets[end_line - 1]
    start_col = len(
        lines[node.lineno - 1].encode("utf-8")[: node.col_offset].decode("utf-8")
    )
    end_cols = end_column_offsets(node)
    end_col_byte = end_cols[0] if end_cols else node.col_offset
    end_col = len(lines[end_line - 1].encode("utf-8")[:end_col_byte].decode("utf-8"))
    return start_line_offset + start_col, end_line_offset + end_col


def _method_start_line(method: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    if method.decorator_list:
        return min(dec.lineno for dec in method.decorator_list)
    return method.lineno


def _shared_param_annotations(
    params: tuple[str, ...],
    locals_by_method: list[_MethodLocalCollector],
) -> dict[str, str]:
    annotations: dict[str, str] = {}
    for param in params:
        seen = {
            collector.param_annotations[param]
            for collector in locals_by_method
            if param in collector.param_annotations
        }
        if len(seen) == 1:
            annotations[param] = next(iter(seen))
    return annotations


@dataclass(frozen=True)
class ExtractPredicateOperation(RepositorySourceReprovedOperation):
    """Extract a repeated predicate expression across sibling methods into a class helper."""

    target: SourceRewriteTarget
    class_qualname: str
    predicate_expr: str
    helper_name: str
    method_names: tuple[str, ...] = ()

    def _parse_predicate(self) -> tuple[ast.expr, str]:
        try:
            parsed = ast.parse(self.predicate_expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(
                f"invalid predicate expression {self.predicate_expr!r}: {exc}"
            ) from exc
        return parsed.body, ast.dump(parsed.body, include_attributes=False)

    def _select_helper_kind(
        self,
        free_names: tuple[str, ...],
        kinds: list[_MethodKindInfo],
    ) -> tuple[_HelperKind, tuple[str, ...]]:
        if not self.helper_name.isidentifier():
            raise ValueError(f"invalid helper name {self.helper_name!r}")
        if "self" in free_names:
            if not all(k.kind.allows_instance_helper() for k in kinds):
                raise ValueError(
                    "predicate references 'self' but not all matched methods are instance methods"
                )
            return _INSTANCE_HELPER, tuple(n for n in free_names if n != "self")
        if "cls" in free_names:
            if not all(k.kind.allows_classmethod_helper() for k in kinds):
                raise ValueError(
                    "predicate references 'cls' but a matched method is a staticmethod"
                )
            return _CLASSMETHOD_HELPER, tuple(n for n in free_names if n != "cls")
        return _STATIC_HELPER, free_names

    def _resolve_params(
        self,
        param_candidates: tuple[str, ...],
        matched_methods: list[ast.FunctionDef | ast.AsyncFunctionDef],
        locals_by_method: list[_MethodLocalCollector],
    ) -> tuple[str, ...]:
        params: list[str] = []
        for name in param_candidates:
            bound_flags = [
                name in collector.bound_names for collector in locals_by_method
            ]
            if not any(bound_flags):
                continue
            if not all(bound_flags):
                missing = [
                    method.name
                    for method, has_name in zip(
                        matched_methods, bound_flags, strict=True
                    )
                    if not has_name
                ]
                raise ValueError(
                    f"predicate variable {name!r} is not bound in matched method(s): "
                    f"{', '.join(missing)}"
                )
            params.append(name)
        return tuple(params)

    def _render_helper(
        self,
        helper_kind: _HelperKind,
        params: tuple[str, ...],
        annotations: dict[str, str],
        indent: str,
    ) -> str:
        formatted_params = [
            f"{param}: {annotations[param]}" if param in annotations else param
            for param in params
        ]
        header = helper_kind.render_header(self.helper_name, formatted_params, indent)
        return f"{header}{indent}    return {self.predicate_expr.strip()}\n\n"

    def _call_expression(
        self,
        caller_kind: _MethodKindInfo,
        cls_name: str,
        params: tuple[str, ...],
    ) -> str:
        args = ", ".join(params)
        return f"{caller_kind.call_prefix(cls_name)}.{self.helper_name}({args})"

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        predicate_ast, target_dump = self._parse_predicate()
        source_path = self.target.file_path
        parsed = snapshot.parsed_module_for_source_path(source_path)

        locator = _ClassLocateVisitor(self.class_qualname)
        locator.visit(parsed.module)
        cls_node = locator.matched_class
        if cls_node is None:
            raise ValueError(
                f"class {self.class_qualname!r} not found in {source_path!r}"
            )

        members = _DirectClassMemberCollector()
        members.collect(cls_node)
        if self.helper_name in members.member_names:
            raise ValueError(
                f"class {self.class_qualname!r} already defines member {self.helper_name!r}"
            )

        allowed_methods = frozenset(self.method_names) if self.method_names else None
        matched_methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        matched_nodes: list[
            tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[ast.expr]]
        ] = []
        for method in members.methods:
            if allowed_methods is not None and method.name not in allowed_methods:
                continue
            matcher = _PredicateExprMatcher(target_dump)
            matcher.visit(method)
            if matcher.matches:
                matched_methods.append(method)
                matched_nodes.append((method, matcher.matches))

        if len(matched_methods) < 2:
            raise ValueError(
                f"expected at least 2 sibling methods on {self.class_qualname!r} "
                f"matching {self.predicate_expr!r}, found {len(matched_methods)}"
            )

        narrowing_losses = narrowing_loss_sites(predicate_ast, matched_methods)
        if narrowing_losses:
            sites = ", ".join(
                f"{m_name}:{line} dereferences `{expr}`"
                for m_name, line, expr in narrowing_losses
            )
            narrowed_expr = narrowing_losses[0][2]
            raise ValueError(
                f"extracting {self.predicate_expr!r} into a `-> bool` helper would lose "
                f"Optional/type narrowing ({sites}); instead extract a helper that returns the "
                f"narrowed value `{narrowed_expr}` (or `None`) so callers keep static narrowing"
            )

        free_names = _ordered_free_load_names(predicate_ast)
        kinds = [_MethodKindInfo.from_method(method) for method in matched_methods]
        helper_kind, param_candidates = self._select_helper_kind(free_names, kinds)

        locals_by_method: list[_MethodLocalCollector] = []
        for method in matched_methods:
            collector = _MethodLocalCollector(parsed.source)
            collector.collect_method(method)
            locals_by_method.append(collector)

        params = self._resolve_params(
            param_candidates, matched_methods, locals_by_method
        )
        annotations = _shared_param_annotations(params, locals_by_method)

        line_offsets = _line_start_offsets(parsed.source)
        lines = parsed.source.splitlines(keepends=True)
        first_method = matched_methods[0]
        insert_line = _method_start_line(first_method)
        indent = " " * first_method.col_offset
        insert_offset = line_offsets[insert_line - 1]
        helper_source = self._render_helper(helper_kind, params, annotations, indent)

        replacements: list[SourceTextSpanReplacement] = [
            SourceTextSpanReplacement.from_offsets(
                start_offset=insert_offset,
                end_offset=insert_offset,
                replacement_source=helper_source,
            )
        ]
        for (_method, nodes), kind in zip(matched_nodes, kinds, strict=True):
            call_expr = self._call_expression(kind, cls_node.name, params)
            for expr_node in nodes:
                start_off, end_off = _expr_char_span(expr_node, line_offsets, lines)
                replacements.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start_off,
                        end_offset=end_off,
                        replacement_source=call_expr,
                    )
                )

        return (
            SourceTextGeometry(parsed.source).nominal_edit(
                file_path=source_path,
                replacements=tuple(replacements),
            ),
        )
