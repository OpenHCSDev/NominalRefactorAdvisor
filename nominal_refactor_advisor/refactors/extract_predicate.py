"""Extract a repeated predicate expression across sibling methods into a class helper."""

from __future__ import annotations

import ast
import builtins
import copy
from functools import singledispatch
import symtable
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    end_column_offsets,
    end_line_numbers,
    variadic_parameters,
)
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringArrayPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
)
from nominal_refactor_advisor.codemod_declaration_source import ClassSourceAuthority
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

    class_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    predicate_expr: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    helper_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_names: tuple[str, ...] = codemod_payload_field(
        OptionalStringArrayPayloadValueCodec(),
        default=(),
    )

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


_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))


@dataclass(frozen=True)
class _DeclaredOwnerClass:
    owner_file_path: str
    module_name: str
    owner_qualname: str
    source_authority: ClassSourceAuthority

    @property
    def fqn(self) -> str:
        return (
            f"{self.module_name}.{self.owner_qualname}"
            if self.module_name
            else self.owner_qualname
        )

    @property
    def declaration_key(self) -> tuple[str, str]:
        return (self.module_name, self.owner_qualname)


@singledispatch
def _collect_classes_in_stmt(
    _stmt: ast.stmt,
    _prefix: tuple[str, ...],
    _out: list[tuple[str, ast.ClassDef]],
) -> None:
    return


@_collect_classes_in_stmt.register(ast.ClassDef)
def _collect_classes_in_classdef(
    stmt: ast.ClassDef,
    prefix: tuple[str, ...],
    out: list[tuple[str, ast.ClassDef]],
) -> None:
    next_prefix = (*prefix, stmt.name)
    out.append((".".join(next_prefix), stmt))
    for child in stmt.body:
        _collect_classes_in_stmt(child, next_prefix, out)


@singledispatch
def _collect_consumer_funcs_in_stmt(
    _stmt: ast.stmt,
    _class_prefix: tuple[str, ...],
    _out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    return


@_collect_consumer_funcs_in_stmt.register(ast.ClassDef)
def _collect_consumer_funcs_in_classdef(
    stmt: ast.ClassDef,
    class_prefix: tuple[str, ...],
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    next_prefix = (*class_prefix, stmt.name)
    for child in stmt.body:
        _collect_consumer_funcs_in_stmt(child, next_prefix, out)


@_collect_consumer_funcs_in_stmt.register(ast.FunctionDef)
@_collect_consumer_funcs_in_stmt.register(ast.AsyncFunctionDef)
def _collect_consumer_funcs_in_funcdef(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
    class_prefix: tuple[str, ...],
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
) -> None:
    out.append((".".join((*class_prefix, stmt.name)), stmt))


@singledispatch
def _as_str(_value: object) -> str | None:
    return None


@_as_str.register(str)
def _as_str_hit(value: str) -> str | None:
    return value


@singledispatch
def _load_name_id(_node: ast.AST) -> str | None:
    return None


@_load_name_id.register(ast.Name)
def _load_name_id_name(node: ast.Name) -> str | None:
    return node.id if _is_load_ctx(node.ctx) else None


@singledispatch
def _is_load_ctx(_ctx: ast.expr_context) -> bool:
    return False


@_is_load_ctx.register(ast.Load)
def _is_load_ctx_hit(_ctx: ast.Load) -> bool:
    return True


@singledispatch
def _store_name_id(_node: ast.AST) -> str | None:
    return None


@_store_name_id.register(ast.Name)
def _store_name_id_name(node: ast.Name) -> str | None:
    return node.id


@singledispatch
def _call_func(_node: ast.AST) -> ast.expr | None:
    return None


@_call_func.register(ast.Call)
def _call_func_hit(node: ast.Call) -> ast.expr | None:
    return node.func


@singledispatch
def _dotted_expr_parts(_node: ast.AST) -> tuple[str, ...] | None:
    return None


@_dotted_expr_parts.register(ast.Name)
def _dotted_expr_parts_name(node: ast.Name) -> tuple[str, ...] | None:
    return (node.id,)


@_dotted_expr_parts.register(ast.Attribute)
def _dotted_expr_parts_attr(node: ast.Attribute) -> tuple[str, ...] | None:
    base = _dotted_expr_parts(node.value)
    if base is None:
        return None
    return (*base, node.attr)


@_dotted_expr_parts.register(ast.Constant)
def _dotted_expr_parts_constant(node: ast.Constant) -> tuple[str, ...] | None:
    text = _as_str(node.value)
    if text is None:
        return None
    try:
        parsed = ast.parse(text, mode="eval")
    except SyntaxError:
        return None
    return _dotted_expr_parts(parsed.body)


class _AttributeBaseNameCollector(ast.NodeVisitor):
    """Collect free variable names that are dereferenced via attribute access."""

    def __init__(self, allowed_free_names: frozenset[str]) -> None:
        self._allowed = allowed_free_names
        self._seen: set[str] = set()
        self.names: list[str] = []

    def _record_if_eligible(self, base_name: str) -> None:
        if base_name in self._allowed and base_name not in self._seen:
            self._seen.add(base_name)
            self.names.append(base_name)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base_name = _load_name_id(node.value)
        if base_name is not None:
            self._record_if_eligible(base_name)
        self.generic_visit(node)


@dataclass
class _ModuleBindings:
    import_bindings: dict[str, tuple[str, str]]
    module_aliases: dict[str, str]
    local_classes: set[str]
    resolve_import_from: Callable[..., str | None] | None


@singledispatch
def _record_module_stmt(_stmt: ast.stmt, _bindings: _ModuleBindings) -> None:
    return


@_record_module_stmt.register(ast.ClassDef)
def _record_module_classdef(stmt: ast.ClassDef, bindings: _ModuleBindings) -> None:
    bindings.local_classes.add(stmt.name)


@_record_module_stmt.register(ast.Import)
def _record_module_import(stmt: ast.Import, bindings: _ModuleBindings) -> None:
    for alias in stmt.names:
        bound_alias = alias.asname or alias.name.split(".", 1)[0]
        target_module = alias.name if alias.asname else bound_alias
        bindings.module_aliases[bound_alias] = target_module


@_record_module_stmt.register(ast.ImportFrom)
def _record_module_import_from(stmt: ast.ImportFrom, bindings: _ModuleBindings) -> None:
    resolver = bindings.resolve_import_from
    if resolver is None:
        return
    resolved_module = resolver(imported_module=stmt.module, level=stmt.level)
    if not resolved_module:
        return
    for alias in stmt.names:
        if alias.name == "*":
            continue
        bound = alias.asname or alias.name
        bindings.import_bindings[bound] = (resolved_module, alias.name)


class _ModuleTypeResolver:
    """Resolve type annotations and constructor targets in a module to (module, qualname)."""

    def __init__(self, snapshot: CodemodSourceSnapshot, file_path: str) -> None:
        self._snapshot = snapshot
        self._file_path = file_path
        source_file = snapshot.module_import_graph.source_file_for_path(file_path)
        self._module_name = (
            source_file.module_path_identity.import_name
            if source_file is not None
            else ""
        )
        resolver = (
            source_file.module_path_identity.resolve_import_from_module
            if source_file is not None
            else None
        )
        bindings = _ModuleBindings(
            import_bindings={},
            module_aliases={},
            local_classes=set(),
            resolve_import_from=resolver,
        )
        for stmt in snapshot.module_nodes_by_file_path[file_path].body:
            _record_module_stmt(stmt, bindings)
        self._import_bindings = bindings.import_bindings
        self._module_aliases = bindings.module_aliases
        self._local_classes = bindings.local_classes

    def resolve_expr(self, expr: ast.expr, *, _hops: int = 0) -> tuple[str, str] | None:
        parts = _dotted_expr_parts(expr)
        if parts is None:
            return None
        return self._resolve_parts(parts, hops=_hops)

    def _resolve_parts(
        self, parts: tuple[str, ...], *, hops: int
    ) -> tuple[str, str] | None:
        if hops > 4 or not parts:
            return None
        head = parts[0]
        tail = parts[1:]
        if not tail:
            if head in self._local_classes:
                return (self._module_name, head)
            if head in self._import_bindings:
                target_mod, target_name = self._import_bindings[head]
                return self._follow_reexport(target_mod, target_name, hops=hops + 1)
            return None
        if head in self._local_classes:
            return (self._module_name, ".".join(parts))
        if head in self._import_bindings:
            target_mod, target_name = self._import_bindings[head]
            if len(tail) == 1:
                candidate_mod = f"{target_mod}.{target_name}"
                provider = (
                    self._snapshot.module_import_graph.unique_source_file_for_module_name(
                        candidate_mod
                    )
                )
                if provider is not None:
                    return self._follow_reexport(candidate_mod, tail[0], hops=hops + 1)
            return (target_mod, ".".join((target_name, *tail)))
        if head in self._module_aliases:
            prefix = self._module_aliases[head]
            full_dotted = ".".join((prefix, *tail))
            for split_idx in range(len(tail), 0, -1):
                mod_candidate = ".".join((prefix, *tail[: split_idx - 1]))
                cls_candidate = ".".join(tail[split_idx - 1 :])
                provider = (
                    self._snapshot.module_import_graph.unique_source_file_for_module_name(
                        mod_candidate
                    )
                )
                if provider is not None:
                    return self._follow_reexport(
                        mod_candidate, cls_candidate, hops=hops + 1
                    )
            mod_part, _, cls_part = full_dotted.rpartition(".")
            return (mod_part, cls_part) if mod_part else None
        return None

    def _follow_reexport(
        self, module_name: str, symbol_name: str, *, hops: int
    ) -> tuple[str, str]:
        if hops > 4 or "." in symbol_name:
            return (module_name, symbol_name)
        provider = self._snapshot.module_import_graph.unique_source_file_for_module_name(
            module_name
        )
        if provider is None:
            return (module_name, symbol_name)
        sub_resolver = _ModuleTypeResolver(self._snapshot, provider.file_path)
        if symbol_name in sub_resolver._local_classes:
            return (module_name, symbol_name)
        if symbol_name in sub_resolver._import_bindings:
            next_mod, next_name = sub_resolver._import_bindings[symbol_name]
            return sub_resolver._follow_reexport(next_mod, next_name, hops=hops + 1)
        return (module_name, symbol_name)

    def can_keep_annotation(
        self,
        annotation_source: str,
        owner_resolver: _ModuleTypeResolver,
    ) -> bool:
        try:
            parsed = ast.parse(annotation_source, mode="eval")
        except SyntaxError:
            return False
        free_names = _ordered_free_load_names(parsed.body)
        for name in free_names:
            if name in _BUILTIN_NAMES:
                continue
            src_decl = self._resolve_parts((name,), hops=0)
            dst_decl = owner_resolver._resolve_parts((name,), hops=0)
            if src_decl is None or src_decl != dst_decl:
                return False
        return True


@dataclass
class _ReceiverBindingState:
    receiver: str
    resolver: _ModuleTypeResolver
    proved_types: list[tuple[str, str]]
    has_unproved_binding: bool = False

    def record_expr(self, expr: ast.expr) -> None:
        resolved = self.resolver.resolve_expr(expr)
        if resolved is None:
            self.has_unproved_binding = True
        else:
            self.proved_types.append(resolved)

    def record_unproved(self) -> None:
        self.has_unproved_binding = True


@singledispatch
def _scan_receiver_stmt(_stmt: ast.stmt, _state: _ReceiverBindingState) -> None:
    for nested in _nested_stmt_lists(_stmt):
        for child in nested:
            _scan_receiver_stmt(child, _state)


@_scan_receiver_stmt.register(ast.FunctionDef)
@_scan_receiver_stmt.register(ast.AsyncFunctionDef)
@_scan_receiver_stmt.register(ast.ClassDef)
def _scan_receiver_nested_def(
    _stmt: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    _state: _ReceiverBindingState,
) -> None:
    return


@_scan_receiver_stmt.register(ast.AnnAssign)
def _scan_receiver_ann_assign(
    stmt: ast.AnnAssign, state: _ReceiverBindingState
) -> None:
    if _store_name_id(stmt.target) == state.receiver:
        state.record_expr(stmt.annotation)


@_scan_receiver_stmt.register(ast.Assign)
def _scan_receiver_assign(stmt: ast.Assign, state: _ReceiverBindingState) -> None:
    for target in stmt.targets:
        if _store_name_id(target) == state.receiver:
            callee = _call_func(stmt.value)
            if callee is None:
                state.record_unproved()
            else:
                state.record_expr(callee)


def _collect_receiver_bindings(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    receiver_name: str,
    resolver: _ModuleTypeResolver,
) -> _ReceiverBindingState:
    state = _ReceiverBindingState(
        receiver=receiver_name,
        resolver=resolver,
        proved_types=[],
    )
    all_args = [
        *func.args.posonlyargs,
        *func.args.args,
        *func.args.kwonlyargs,
    ]
    for arg in all_args:
        if arg.arg == receiver_name:
            annotations = declared_annotations(arg)
            if annotations:
                state.record_expr(annotations[0])
            else:
                state.record_unproved()
    for stmt in func.body:
        _scan_receiver_stmt(stmt, state)
    return state


class _ReplaceReceiverTransformer(ast.NodeTransformer):
    """Replace free Load references to receiver_name with `self` while preserving AST order."""

    def __init__(self, receiver_name: str) -> None:
        self._receiver = receiver_name

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self._receiver and _is_load_ctx(node.ctx):
            return ast.copy_location(ast.Name(id="self", ctx=ast.Load()), node)
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        arg_names = {
            a.arg
            for a in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
        }
        if self._receiver in arg_names:
            return node
        return self.generic_visit(node)

    def _comprehension_shadows_receiver(
        self, generators: list[ast.comprehension]
    ) -> bool:
        return any(
            _store_name_id(node) == self._receiver
            for gen in generators
            for node in ast.walk(gen.target)
        )

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        if self._comprehension_shadows_receiver(node.generators):
            return node
        return self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        if self._comprehension_shadows_receiver(node.generators):
            return node
        return self.generic_visit(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        if self._comprehension_shadows_receiver(node.generators):
            return node
        return self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        if self._comprehension_shadows_receiver(node.generators):
            return node
        return self.generic_visit(node)


def _resolve_owner_class(
    snapshot: CodemodSourceSnapshot,
    owner_qualname: str,
    file_paths: tuple[str, ...],
    *,
    single_file_scoped: bool,
) -> _DeclaredOwnerClass:
    candidates: list[_DeclaredOwnerClass] = []
    for file_path in file_paths:
        mod_node = snapshot.module_nodes_by_file_path[file_path]
        source_file = snapshot.module_import_graph.source_file_for_path(file_path)
        mod_name = (
            source_file.module_path_identity.import_name
            if source_file is not None
            else ""
        )
        found: list[tuple[str, ast.ClassDef]] = []
        for stmt in mod_node.body:
            _collect_classes_in_stmt(stmt, (), found)
        for qualname, cls_node in found:
            candidates.append(
                _DeclaredOwnerClass(
                    owner_file_path=file_path,
                    module_name=mod_name,
                    owner_qualname=qualname,
                    source_authority=ClassSourceAuthority(
                        node=cls_node,
                        source=snapshot.sources_by_file_path[file_path],
                    ),
                )
            )

    if single_file_scoped:
        matches = [
            c
            for c in candidates
            if c.owner_qualname == owner_qualname or c.fqn == owner_qualname
        ]
    else:
        matches = [c for c in candidates if c.fqn == owner_qualname]
        if not matches and "." not in owner_qualname:
            matches = [c for c in candidates if c.owner_qualname == owner_qualname]

    if not matches:
        raise ValueError(f"owner class {owner_qualname!r} not found in snapshot")
    if len(matches) > 1:
        options = ", ".join(sorted(c.fqn for c in matches))
        raise ValueError(
            f"owner class {owner_qualname!r} is ambiguous (matches: {options}); "
            f"pass a module-qualified owner name"
        )
    return matches[0]


@dataclass(frozen=True)
class ExtractPredicateToOwnerOperation(RepositorySourceReprovedOperation):
    """Move a foreign-receiver predicate onto its proved declared owner class atomically."""

    owner_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    predicate_expr: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    helper_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    receiver_name: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )
    consumer_symbols: tuple[str, ...] = codemod_payload_field(
        OptionalStringArrayPayloadValueCodec(),
        default=(),
    )
    owner_file_path: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )

    def _parse_predicate(self) -> tuple[ast.expr, str]:
        try:
            parsed = ast.parse(self.predicate_expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(
                f"invalid predicate expression {self.predicate_expr!r}: {exc}"
            ) from exc
        return parsed.body, ast.dump(parsed.body, include_attributes=False)

    def _prove_receiver_for_functions(
        self,
        receiver_name: str,
        owner: _DeclaredOwnerClass,
        matched_funcs: Sequence[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
        resolver: _ModuleTypeResolver,
    ) -> str | None:
        expected = owner.declaration_key
        for qualname, func in matched_funcs:
            binding_state = _collect_receiver_bindings(func, receiver_name, resolver)
            if binding_state.has_unproved_binding or not binding_state.proved_types:
                return (
                    f"cannot prove receiver {receiver_name!r} binds to "
                    f"{owner.fqn!r} in {qualname!r}"
                )
            for bound in binding_state.proved_types:
                if bound != expected:
                    found_fqn = f"{bound[0]}.{bound[1]}" if bound[0] else bound[1]
                    return (
                        f"receiver {receiver_name!r} in {qualname!r} is bound to "
                        f"{found_fqn!r}, not declared owner {owner.fqn!r}"
                    )
        return None

    def _select_receiver(
        self,
        predicate_ast: ast.expr,
        free_names: tuple[str, ...],
        owner: _DeclaredOwnerClass,
        matched_funcs: Sequence[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]],
        resolver: _ModuleTypeResolver,
    ) -> str:
        free_set = frozenset(free_names)
        if self.receiver_name is not None:
            if self.receiver_name not in free_set:
                raise ValueError(
                    f"receiver {self.receiver_name!r} is not a free variable in "
                    f"predicate {self.predicate_expr!r}"
                )
            error = self._prove_receiver_for_functions(
                self.receiver_name, owner, matched_funcs, resolver
            )
            if error is not None:
                raise ValueError(error)
            return self.receiver_name

        attr_collector = _AttributeBaseNameCollector(free_set - _BUILTIN_NAMES)
        attr_collector.visit(predicate_ast)
        candidates = attr_collector.names
        if not candidates:
            raise ValueError(
                f"cannot infer receiver for predicate {self.predicate_expr!r}; "
                f"pass receiver_name explicitly"
            )
        proved: list[str] = []
        errors: list[str] = []
        for candidate in candidates:
            error = self._prove_receiver_for_functions(
                candidate, owner, matched_funcs, resolver
            )
            if error is None:
                proved.append(candidate)
            else:
                errors.append(error)
        if len(proved) == 1:
            return proved[0]
        if len(proved) > 1:
            raise ValueError(
                f"multiple receivers in {self.predicate_expr!r} bind to {owner.fqn!r}: "
                f"{', '.join(proved)}; pass --receiver explicitly"
            )
        raise ValueError("; ".join(errors))

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        predicate_ast, target_dump = self._parse_predicate()
        owner_search_paths: tuple[str, ...]
        if self.owner_file_path is not None:
            owner_parsed = snapshot.parsed_module_for_source_path(self.owner_file_path)
            owner_search_paths = (owner_parsed.file_path,)
            single_file_scoped = True
        else:
            owner_search_paths = tuple(sorted(snapshot.module_nodes_by_file_path))
            single_file_scoped = False

        owner = _resolve_owner_class(
            snapshot,
            self.owner_qualname,
            owner_search_paths,
            single_file_scoped=single_file_scoped,
        )
        if self.helper_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            owner.source_authority.node.body
        ):
            raise ValueError(
                f"owner class {owner.fqn!r} already defines {self.helper_name!r}"
            )
        if owner.source_authority.node.body and owner.source_authority.node.body[0].lineno == owner.source_authority.node.lineno:
            raise ValueError(
                f"owner class {owner.fqn!r} keeps its body on the class header line"
            )

        target_file_path = self.target.file_path
        if target_file_path is None:
            raise ValueError("extract-predicate-to-owner requires a target file_path")
        consumer_parsed = snapshot.parsed_module_for_source_path(target_file_path)
        consumer_path = consumer_parsed.file_path
        consumer_functions: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
        for stmt in consumer_parsed.module.body:
            _collect_consumer_funcs_in_stmt(stmt, (), consumer_functions)

        allowed = frozenset(self.consumer_symbols) if self.consumer_symbols else None
        if allowed is not None:
            available = {q for q, _ in consumer_functions}
            missing = sorted(allowed - available)
            if missing:
                raise ValueError(
                    f"consumer symbol(s) not found in {consumer_path!r}: "
                    f"{', '.join(missing)}"
                )

        matched: list[
            tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, list[ast.expr]]
        ] = []
        for qualname, func in consumer_functions:
            if allowed is not None and qualname not in allowed:
                continue
            matcher = _PredicateExprMatcher(target_dump)
            matcher.visit(func)
            if matcher.matches:
                matched.append((qualname, func, matcher.matches))

        if not matched:
            raise ValueError(
                f"no occurrences of {self.predicate_expr!r} found in {consumer_path!r}"
            )

        matched_funcs = [(qualname, func) for qualname, func, _ in matched]
        narrowing_losses = narrowing_loss_sites(
            predicate_ast, [func for _, func in matched_funcs]
        )
        if narrowing_losses:
            sites = ", ".join(
                f"{m_name}:{line} dereferences `{expr}`"
                for m_name, line, expr in narrowing_losses
            )
            narrowed_expr = narrowing_losses[0][2]
            raise ValueError(
                f"extracting {self.predicate_expr!r} into a `-> bool` method on "
                f"{owner.fqn!r} would lose Optional/type narrowing ({sites}); "
                f"instead extract a helper returning `{narrowed_expr}` (or `None`)"
            )

        consumer_resolver = _ModuleTypeResolver(snapshot, consumer_path)
        owner_resolver = _ModuleTypeResolver(snapshot, owner.owner_file_path)
        free_names = _ordered_free_load_names(predicate_ast)
        receiver = self._select_receiver(
            predicate_ast, free_names, owner, matched_funcs, consumer_resolver
        )

        locals_by_func: list[_MethodLocalCollector] = []
        for _, func in matched_funcs:
            local_collector = _MethodLocalCollector(consumer_parsed.source)
            local_collector.collect_method(func)
            locals_by_func.append(local_collector)

        extra_params: list[str] = []
        for name in free_names:
            if name == receiver or name in _BUILTIN_NAMES:
                continue
            bound_flags = [name in col.bound_names for col in locals_by_func]
            if all(bound_flags):
                extra_params.append(name)
                continue
            if any(bound_flags):
                missing_in = [
                    q
                    for (q, _), is_bound in zip(matched_funcs, bound_flags, strict=True)
                    if not is_bound
                ]
                raise ValueError(
                    f"predicate variable {name!r} is not bound in matched consumer(s): "
                    f"{', '.join(missing_in)}"
                )
            src_decl = consumer_resolver._resolve_parts((name,), hops=0)
            dst_decl = owner_resolver._resolve_parts((name,), hops=0)
            if src_decl is None or src_decl != dst_decl:
                raise ValueError(
                    f"predicate references non-local name {name!r} not identically "
                    f"bound in owner module {owner.owner_file_path!r}"
                )

        shared_annotations = _shared_param_annotations(
            tuple(extra_params), locals_by_func
        )
        safe_annotations = {
            param: ann
            for param, ann in shared_annotations.items()
            if consumer_resolver.can_keep_annotation(ann, owner_resolver)
        }
        formatted_params = [
            f"{param}: {safe_annotations[param]}" if param in safe_annotations else param
            for param in extra_params
        ]

        rewritten_ast = _ReplaceReceiverTransformer(receiver).visit(
            copy.deepcopy(predicate_ast)
        )
        ast.fix_missing_locations(rewritten_ast)
        rewritten_expr = ast.unparse(rewritten_ast)

        owner_source = owner.source_authority.source
        owner_lines = owner_source.splitlines(keepends=True)
        member_indent = (
            " " * owner.source_authority.node.body[0].col_offset
            if owner.source_authority.node.body
            else " " * (owner.source_authority.node.col_offset + 4)
        )
        sig_args = ", ".join(["self", *formatted_params])
        method_source = (
            f"\n{member_indent}def {self.helper_name}({sig_args}) -> bool:\n"
            f"{member_indent}    return {rewritten_expr}\n"
        )
        owner_end_line = owner.source_authority.node.end_lineno or owner.source_authority.node.lineno
        owner_insert_offset = sum(len(line) for line in owner_lines[:owner_end_line])

        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        replacements_by_file.setdefault(owner.owner_file_path, []).append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=owner_insert_offset,
                end_offset=owner_insert_offset,
                replacement_source=method_source,
            )
        )

        consumer_offsets = _line_start_offsets(consumer_parsed.source)
        consumer_lines = consumer_parsed.source.splitlines(keepends=True)
        call_expr = f"{receiver}.{self.helper_name}({', '.join(extra_params)})"
        for _, _, nodes in matched:
            for expr_node in nodes:
                start_off, end_off = _expr_char_span(
                    expr_node, consumer_offsets, consumer_lines
                )
                replacements_by_file.setdefault(consumer_path, []).append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start_off,
                        end_offset=end_off,
                        replacement_source=call_expr,
                    )
                )

        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in replacements_by_file.items():
            file_source = snapshot.sources_by_file_path[file_path]
            edits.append(
                SourceTextGeometry(file_source).nominal_edit(
                    file_path=file_path,
                    replacements=tuple(
                        sorted(file_replacements, key=lambda item: item.start_offset)
                    ),
                )
            )
        return tuple(edits)
