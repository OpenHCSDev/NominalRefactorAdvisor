"""Replace a threaded `T | None` parameter with a `Held` / `Absent` nominal family.

When a function or method accepts `param: T | None`, probes `param is [not] None`
inside its own body, and all call sites are proved closed, introducing a nominal
family (`Base`, `AbsentBase`, `HeldBase(value: T)`) moves the two branch bodies
onto the family and replaces every call site's `None` / value argument with the
family member decided once by the caller.
"""

from __future__ import annotations

import ast
import builtins
import copy
import keyword as keyword_module
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringPayloadValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import (
    RefactorFinding,
    ThreadedAbsenceMetrics,
)
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import (
    MethodOwnerReceiverProof,
    ReceiverSpan,
)
from nominal_refactor_advisor.refactor_concepts import ThreadedAbsenceFamilyConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
)
from nominal_refactor_advisor.local_dataflow import (
    FunctionNode,
    body_bound_names,
    escaping_local_stores,
    names_referenced_outside,
    names_stored_in,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    AnalysisDispatchSiteAdapter,
    CapturedArgument,
    DispatchSite,
    FunctionEnclosure,
    InstanceDispatchKind,
    MAX_DISPATCH_CAPTURED_ARGS,
    OuterReceiverAlias,
    ResolvedMethodAnnotations,
    TypeTestDispatchProof,
    _always_terminates,
    _always_void_terminates,
    _analyze_arm_bodies,
    _body_without_docstring,
    _definitely_assigns_in_block,
    _ends_with_continue_only,
    _has_any_return,
    _has_break_or_continue,
    _has_future_annotations,
    _has_loop_escape,
    _has_non_continue_loop_escape,
    _has_value_return,
    _is_bound_before_line,
    _is_definitely_bound_before,
    _outer_receiver_aliases,
    _reads_before_assign_in_block,
    _render_indented_statements,
    _render_method,
    _rewrite_bare_returns_for_assigning_targets,
    _rewrite_loop_continues_to_returns,
    _statement_list_children,
)


def _node_covers_line(node: ast.AST, line: int) -> bool:
    start = getattr(node, "lineno", None)
    if start is None:
        return False
    end = getattr(node, "end_lineno", start) or start
    return start <= line <= end


def _is_none_const(node: ast.AST) -> bool:
    match node:
        case ast.Constant(value=None):
            return True
    return False


def _parse_param_probe(
    node: ast.AST, param_name: str
) -> tuple[bool, ast.Compare] | None:
    """Match `param is [not] None` or `None is [not] param` -> `(is_none, node)`."""

    match node:
        case ast.Compare(
            left=ast.Name(id=name),
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[comp],
        ) if name == param_name and _is_none_const(comp):
            return (isinstance(op, ast.Is), node)
        case ast.Compare(
            left=comp,
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Name(id=name)],
        ) if name == param_name and _is_none_const(comp):
            return (isinstance(op, ast.Is), node)
    return None


def _strip_none_from_annotation(annotation: ast.expr) -> ast.expr | None:
    """Remove `None` from `X | None`, `Optional[X]`, or `Union[X, None]`."""

    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        parts: list[ast.expr] = []

        def collect(expr: ast.expr) -> None:
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                collect(expr.left)
                collect(expr.right)
            else:
                parts.append(expr)

        collect(annotation)
        non_none = [p for p in parts if not _is_none_const(p)]
        if len(non_none) == len(parts) or not non_none:
            return None
        result = copy.deepcopy(non_none[0])
        for extra in non_none[1:]:
            result = ast.BinOp(left=result, op=ast.BitOr(), right=copy.deepcopy(extra))
        return result
    if isinstance(annotation, ast.Subscript):
        base_name = (
            annotation.value.id
            if isinstance(annotation.value, ast.Name)
            else (
                annotation.value.attr
                if isinstance(annotation.value, ast.Attribute)
                else None
            )
        )
        if base_name == "Optional":
            return copy.deepcopy(annotation.slice)
        if base_name == "Union" and isinstance(annotation.slice, ast.Tuple):
            elts = [e for e in annotation.slice.elts if not _is_none_const(e)]
            if len(elts) == len(annotation.slice.elts) or not elts:
                return None
            if len(elts) == 1:
                return copy.deepcopy(elts[0])
            return ast.Subscript(
                value=copy.deepcopy(annotation.value),
                slice=ast.Tuple(
                    elts=[copy.deepcopy(e) for e in elts], ctx=ast.Load()
                ),
                ctx=ast.Load(),
            )
    return None


def _is_noop_body(statements: Sequence[ast.stmt]) -> bool:
    if not statements:
        return True
    if len(statements) != 1:
        return False
    match statements[0]:
        case ast.Pass():
            return True
        case ast.Return(value=None):
            return True
        case ast.Return(value=ast.Constant(value=None)):
            return True
    return False


def _is_self_value_attr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == "value"
    )


def _simplify_non_none_self_value(
    statements: tuple[ast.stmt, ...],
) -> tuple[ast.stmt, ...]:
    """Fold proven `self.value is None` -> `False` / `self.value is not None` -> `True`
    checks inside `Held*` bodies where `self.value` is guaranteed non-None."""

    class _Simplifier(ast.NodeTransformer):
        def visit_Compare(self, node: ast.Compare) -> ast.AST:
            node = self.generic_visit(node)
            assert isinstance(node, ast.Compare)
            if len(node.ops) == 1 and len(node.comparators) == 1:
                op = node.ops[0]
                left, right = node.left, node.comparators[0]
                is_pair = (
                    (_is_self_value_attr(left) and _is_none_const(right))
                    or (_is_none_const(left) and _is_self_value_attr(right))
                )
                if is_pair and isinstance(op, ast.Is):
                    return ast.Constant(value=False)
                if is_pair and isinstance(op, ast.IsNot):
                    return ast.Constant(value=True)
            return node

        def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
            node = self.generic_visit(node)
            assert isinstance(node, ast.UnaryOp)
            if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant) and isinstance(
                node.operand.value, bool
            ):
                return ast.Constant(value=not node.operand.value)
            return node

        def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
            node = self.generic_visit(node)
            assert isinstance(node, ast.BoolOp)
            if isinstance(node.op, ast.Or):
                kept: list[ast.expr] = []
                for idx, val in enumerate(node.values):
                    if isinstance(val, ast.Constant) and val.value is False:
                        continue
                    if isinstance(val, ast.Constant) and val.value is True and not kept:
                        return ast.Constant(value=True)
                    kept.append(val)
                if not kept:
                    return ast.Constant(value=False)
                if len(kept) == 1:
                    return kept[0]
                node.values = kept
                return node
            if isinstance(node.op, ast.And):
                kept = []
                for idx, val in enumerate(node.values):
                    if isinstance(val, ast.Constant) and val.value is True:
                        continue
                    if isinstance(val, ast.Constant) and val.value is False and not kept:
                        return ast.Constant(value=False)
                    kept.append(val)
                if not kept:
                    return ast.Constant(value=True)
                if len(kept) == 1:
                    return kept[0]
                node.values = kept
                return node
            return node

        def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
            node = self.generic_visit(node)
            assert isinstance(node, ast.IfExp)
            if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
                return node.body if node.test.value else node.orelse
            return node

        def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
            node = self.generic_visit(node)
            assert isinstance(node, ast.If)
            if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
                return list(node.body) if node.test.value else list(node.orelse)
            return node

    simplifier = _Simplifier()
    out: list[ast.stmt] = []
    for stmt in statements:
        visited = simplifier.visit(stmt)
        if isinstance(visited, list):
            out.extend(visited)
        elif isinstance(visited, ast.stmt):
            out.append(visited)
    return tuple(ast.fix_missing_locations(stmt) for stmt in out)


def _rewrite_param_to_self_value(
    statements: tuple[ast.stmt, ...],
    param_name: str,
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...],
) -> tuple[ast.stmt, ...]:
    outer_map = {item.source_name: item.param_name for item in outer_receiver_aliases}

    class _Rewriter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load):
                if node.id == param_name:
                    return ast.Attribute(
                        value=ast.Name(id="self", ctx=ast.Load()),
                        attr="value",
                        ctx=ast.Load(),
                    )
                if node.id in outer_map:
                    return ast.Name(id=outer_map[node.id], ctx=ast.Load())
            return node

    rewriter = _Rewriter()
    rewritten = tuple(
        ast.fix_missing_locations(rewriter.visit(copy.deepcopy(stmt)))
        for stmt in statements
    )
    return _simplify_non_none_self_value(rewritten)


def _rewrite_outer_aliases_only(
    statements: tuple[ast.stmt, ...],
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...],
) -> tuple[ast.stmt, ...]:
    if not outer_receiver_aliases:
        return tuple(copy.deepcopy(stmt) for stmt in statements)
    outer_map = {item.source_name: item.param_name for item in outer_receiver_aliases}

    class _Rewriter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id in outer_map:
                return ast.Name(id=outer_map[node.id], ctx=ast.Load())
            return node

    rewriter = _Rewriter()
    return tuple(
        ast.fix_missing_locations(rewriter.visit(copy.deepcopy(stmt)))
        for stmt in statements
    )


def _name_used_in(name: str, nodes: Sequence[ast.AST]) -> bool:
    for root in nodes:
        for child in ast.walk(root):
            if isinstance(child, ast.Name) and child.id == name:
                return True
    return False


def _strip_trailing_bare_return(
    statements: Sequence[ast.stmt],
) -> tuple[ast.stmt, ...]:
    if statements and isinstance(statements[-1], ast.Return):
        if not optional_values(statements[-1]):
            return tuple(statements[:-1])
    return tuple(statements)


def _strip_trailing_continue(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if statements and isinstance(statements[-1], ast.Continue):
        return tuple(statements[:-1])
    return tuple(statements)


@dataclass(frozen=True)
class ThreadedAbsenceBranchSite(ABC):
    """One `param is [not] None` branch normalized into absent and held method bodies."""

    param_name: str
    probe_node: ast.Compare
    absent_body: tuple[ast.stmt, ...]
    held_body: tuple[ast.stmt, ...]
    is_whole_function: bool

    @abstractmethod
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        raise NotImplementedError

    @abstractmethod
    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        raise NotImplementedError

    @abstractmethod
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        raise NotImplementedError

    @property
    def checks_local_store_escapes(self) -> bool:
        return False

    @property
    def propagates_function_return_type(self) -> bool:
        return self.is_whole_function

    @property
    def is_void_method(self) -> bool:
        return False

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return frozenset()

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        absent_body: tuple[ast.stmt, ...],
        held_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> ThreadedAbsenceBranchSite | None:
        del target_names, absent_body, held_body, reassigned_targets
        return None

    def as_dispatch_adapter(self) -> DispatchSite:
        return AnalysisDispatchSiteAdapter(
            subject=ast.Name(id=self.param_name, ctx=ast.Load()),
            kind=InstanceDispatchKind(),
            arms=(),
            default_body=(),
            is_whole_function=self.is_whole_function,
            test_nodes=(self.probe_node,),
            _reassigned_targets=self.reassigned_targets,
        )


@dataclass(frozen=True)
class ReturningThreadedSite(ThreadedAbsenceBranchSite):
    """Returning `if param is [not] None:` branch replaced by `return param.method(...)`."""

    replaced_nodes: tuple[ast.stmt, ...]

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"return {call_expr}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def propagates_function_return_type(self) -> bool:
        return True


@dataclass(frozen=True)
class VoidThreadedSite(ThreadedAbsenceBranchSite):
    """Void or raising `if param is [not] None:` branch replaced by `param.method(...)`."""

    replaced_nodes: tuple[ast.stmt, ...]

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return call_expr

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def checks_local_store_escapes(self) -> bool:
        return not self.is_whole_function

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return True

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        absent_body: tuple[ast.stmt, ...],
        held_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> ThreadedAbsenceBranchSite | None:
        return AssigningThreadedSite(
            param_name=self.param_name,
            probe_node=self.probe_node,
            absent_body=absent_body,
            held_body=held_body,
            is_whole_function=False,
            replaced_nodes=self.replaced_nodes,
            target_names=target_names,
            _reassigned_targets=reassigned_targets,
        )


@dataclass(frozen=True)
class ElifThreadedSite(ThreadedAbsenceBranchSite):
    """`elif` branch rewritten to `else:\\n    <inner replacement>` so mutual exclusion holds."""

    inner: ThreadedAbsenceBranchSite

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return self.inner.replaced_offsets(geometry)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        body_indent = f"{line_indent}    "
        inner_rendered = self.inner.render_call_replacement(call_expr, body_indent)
        return f"else:\n{body_indent}{inner_rendered}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.inner.replaced_ast_nodes()

    @property
    def checks_local_store_escapes(self) -> bool:
        return self.inner.checks_local_store_escapes

    @property
    def propagates_function_return_type(self) -> bool:
        return self.inner.propagates_function_return_type

    @property
    def is_void_method(self) -> bool:
        return self.inner.is_void_method

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return self.inner.reassigned_targets

    @classmethod
    def wrapping(cls, inner: ThreadedAbsenceBranchSite) -> ElifThreadedSite:
        return cls(
            param_name=inner.param_name,
            probe_node=inner.probe_node,
            absent_body=inner.absent_body,
            held_body=inner.held_body,
            is_whole_function=False,
            inner=inner,
        )

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        absent_body: tuple[ast.stmt, ...],
        held_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> ThreadedAbsenceBranchSite | None:
        promoted = self.inner.with_assigning_targets(
            target_names,
            absent_body,
            held_body,
            reassigned_targets=reassigned_targets,
        )
        if promoted is None:
            return None
        return type(self).wrapping(promoted)


@dataclass(frozen=True)
class AssigningThreadedSite(ThreadedAbsenceBranchSite):
    """Branch computing or updating local(s), replaced by `t1, ... = param.method(...)`."""

    replaced_nodes: tuple[ast.stmt, ...]
    target_names: tuple[str, ...]
    _reassigned_targets: frozenset[str] = frozenset()

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        lhs = ", ".join(self.target_names)
        return f"{lhs} = {call_expr}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return self._reassigned_targets


@dataclass(frozen=True)
class TernaryThreadedSite(ThreadedAbsenceBranchSite):
    """Inline `a if param is [not] None else b` or compound boolean expression replaced by `param.method(...)`."""

    node: ast.expr

    @classmethod
    def from_exprs(
        cls,
        *,
        param_name: str,
        probe_node: ast.Compare,
        absent_expr: ast.expr,
        held_expr: ast.expr,
        is_whole_function: bool,
        node: ast.expr,
    ) -> TernaryThreadedSite:
        return cls(
            param_name=param_name,
            probe_node=probe_node,
            absent_body=(ast.Return(value=absent_expr),),
            held_body=(ast.Return(value=held_expr),),
            is_whole_function=is_whole_function,
            node=node,
        )

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.node)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return call_expr

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return (self.node,)


@dataclass(frozen=True)
class PrefixGuardedTernaryThreadedSite(ThreadedAbsenceBranchSite):
    """Inline `a if PREFIX and|or param is [not] None else b` replaced by
    `param.method(...) if PREFIX else b` (for `and`) or `a if PREFIX else param.method(...)` (for `or`)."""

    node: ast.IfExp
    guard_expr: ast.expr
    fallback_expr: ast.expr
    guard_selects_call: bool

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.node)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        guard_src = ast.unparse(self.guard_expr)
        fallback_src = ast.unparse(self.fallback_expr)
        if self.guard_selects_call:
            return f"{call_expr} if {guard_src} else {fallback_src}"
        return f"{fallback_src} if {guard_src} else {call_expr}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return (self.node,)


@dataclass(frozen=True)
class PrefixGuardedAndReturningThreadedSite(ThreadedAbsenceBranchSite):
    """Returning `if PREFIX and param is [not] None: return ...; return <trivial>` replaced by
    `if PREFIX:\\n    return param.method(...)\\nreturn <trivial>`."""

    replaced_nodes: tuple[ast.stmt, ...]
    guard_expr: ast.expr
    fallback_return: ast.Return

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return "\n".join(
            (
                f"if {ast.unparse(self.guard_expr)}:",
                f"{line_indent}    return {call_expr}",
                f"{line_indent}{ast.unparse(self.fallback_return)}",
            )
        )

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def propagates_function_return_type(self) -> bool:
        return True


@dataclass(frozen=True)
class PrefixGuardedAndThreadedSite(ThreadedAbsenceBranchSite):
    """Void `if PREFIX and param is [not] None: body` replaced by
    `if PREFIX:\\n    param.method(...)`."""

    replaced_nodes: tuple[ast.stmt, ...]
    guard_expr: ast.expr

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"if {ast.unparse(self.guard_expr)}:\n{line_indent}    {call_expr}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return True


@dataclass(frozen=True)
class PrefixGuardedOrThreadedSite(ThreadedAbsenceBranchSite):
    """`if PREFIX or param is [not] None: early_exit` replaced by
    `if PREFIX:\\n    <early_exit>\\n[return ]param.method(...)`."""

    replaced_nodes: tuple[ast.stmt, ...]
    guard_expr: ast.expr
    guard_body: tuple[ast.stmt, ...]
    returns_value: bool

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        body_lines = _render_indented_statements(self.guard_body, f"{line_indent}    ")
        call_line = (
            f"{line_indent}return {call_expr}"
            if self.returns_value
            else f"{line_indent}{call_expr}"
        )
        return "\n".join(
            (f"if {ast.unparse(self.guard_expr)}:", *body_lines, call_line)
        )

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def checks_local_store_escapes(self) -> bool:
        return not self.returns_value

    @property
    def propagates_function_return_type(self) -> bool:
        return self.returns_value

    @property
    def is_void_method(self) -> bool:
        return not self.returns_value


def _is_trivial_expr(expr: ast.expr) -> bool:
    """Whether `expr` is a side-effect-free trivial literal/name/attribute safe to emit in a guard fallback."""

    match expr:
        case ast.Constant() | ast.Name():
            return True
        case ast.Attribute(value=ast.Name()):
            return True
        case ast.Tuple(elts=[]) | ast.List(elts=[]) | ast.Set(elts=[]) | ast.Dict(keys=[]):
            return True
    return False


def _is_trivial_return_tail(tail: Sequence[ast.stmt]) -> ast.Return | None:
    if len(tail) != 1 or not isinstance(tail[0], ast.Return):
        return None
    ret = tail[0]
    vals = optional_values(ret)
    if not vals or _is_trivial_expr(vals[0]):
        return ret
    return None


def _extract_threaded_if_site(
    container: list[ast.stmt],
    index: int,
    stmt: ast.If,
    whole_fn_body: list[ast.stmt],
    param_name: str,
    probe_line: int,
    *,
    in_loop_body: bool,
) -> ThreadedAbsenceBranchSite | None:
    direct = _parse_param_probe(stmt.test, param_name)
    if direct is not None and _node_covers_line(stmt.test, probe_line):
        is_none, probe_node = direct
        if stmt.orelse:
            replaced = (stmt,)
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            absent_body = tuple(stmt.body) if is_none else tuple(stmt.orelse)
            held_body = tuple(stmt.orelse) if is_none else tuple(stmt.body)
            if _has_any_return(replaced):
                if _always_terminates(stmt.body) and _always_terminates(stmt.orelse):
                    return ReturningThreadedSite(
                        param_name=param_name,
                        probe_node=probe_node,
                        absent_body=absent_body,
                        held_body=held_body,
                        is_whole_function=is_whole,
                        replaced_nodes=replaced,
                    )
                return None
            if _has_loop_escape(replaced):
                return None
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )

        tail = container[index + 1 :]
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
            and not _has_break_or_continue((stmt, *tail))
        ):
            replaced = tuple(container[index:])
            is_whole = container is whole_fn_body and index == 0
            hit_body = (
                tuple(stmt.body)
                if _always_terminates(stmt.body)
                else (*stmt.body, *tail)
            )
            absent_body = hit_body if is_none else tuple(tail)
            held_body = tuple(tail) if is_none else hit_body
            if _has_any_return(replaced):
                return ReturningThreadedSite(
                    param_name=param_name,
                    probe_node=probe_node,
                    absent_body=absent_body,
                    held_body=held_body,
                    is_whole_function=is_whole,
                    replaced_nodes=replaced,
                )
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )
        if (
            container is whole_fn_body
            and tail
            and _always_void_terminates(stmt.body)
            and not _has_value_return(tail)
        ):
            stripped = _strip_trailing_bare_return(stmt.body)
            absent_body = stripped if is_none else tuple(tail)
            held_body = tuple(tail) if is_none else stripped
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=index == 0,
                replaced_nodes=tuple(container[index:]),
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            stripped = _strip_trailing_continue(stmt.body)
            rewritten_tail = _rewrite_loop_continues_to_returns(tail)
            absent_body = stripped if is_none else rewritten_tail
            held_body = rewritten_tail if is_none else stripped
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=False,
                replaced_nodes=tuple(container[index:]),
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            absent_body = tuple(stmt.body) if is_none else ()
            held_body = () if is_none else tuple(stmt.body)
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1,
                replaced_nodes=(stmt,),
            )
        return None

    # Compound BoolOp `if PREFIX and param is [not] None:` / `if param is [not] None and|or SUFFIX:`
    if not isinstance(stmt.test, ast.BoolOp) or len(stmt.test.values) < 2:
        return None
    match_idx: int | None = None
    matched_probe: tuple[bool, ast.Compare] | None = None
    for idx, value in enumerate(stmt.test.values):
        if not _node_covers_line(value, probe_line):
            continue
        parsed = _parse_param_probe(value, param_name)
        if parsed is not None:
            match_idx = idx
            matched_probe = parsed
            break
    if match_idx is None or matched_probe is None:
        return None
    is_none, probe_node = matched_probe
    prefix_values = stmt.test.values[:match_idx]
    suffix_values = stmt.test.values[match_idx + 1 :]
    if any(_name_used_in(param_name, (v,)) for v in prefix_values):
        return None
    guard_expr: ast.expr | None = (
        None
        if not prefix_values
        else (
            prefix_values[0]
            if len(prefix_values) == 1
            else ast.BoolOp(op=stmt.test.op, values=prefix_values)
        )
    )
    suffix_expr: ast.expr | None = (
        None
        if not suffix_values
        else (
            suffix_values[0]
            if len(suffix_values) == 1
            else ast.BoolOp(op=stmt.test.op, values=suffix_values)
        )
    )
    if isinstance(stmt.test.op, ast.And):
        if guard_expr is not None:
            if stmt.orelse:
                return None
            if _has_any_return(stmt.body):
                tail = container[index + 1 :]
                trivial_ret = _is_trivial_return_tail(tail)
                if (
                    trivial_ret is not None
                    and _always_terminates(stmt.body)
                    and not _has_break_or_continue((stmt, *tail))
                    and not any(
                        isinstance(node, (ast.Yield, ast.YieldFrom))
                        for body_stmt in stmt.body
                        for node in ast.walk(body_stmt)
                    )
                ):
                    cond_body: tuple[ast.stmt, ...] = (
                        (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *tail)
                        if suffix_expr is not None
                        else tuple(stmt.body)
                    )
                    absent_body = cond_body if is_none else tuple(tail)
                    held_body = tuple(tail) if is_none else cond_body
                    return PrefixGuardedAndReturningThreadedSite(
                        param_name=param_name,
                        probe_node=probe_node,
                        absent_body=absent_body,
                        held_body=held_body,
                        is_whole_function=False,
                        replaced_nodes=tuple(container[index:]),
                        guard_expr=guard_expr,
                        fallback_return=trivial_ret,
                    )
                return None
            if _has_loop_escape(stmt.body):
                return None
            hit_body: tuple[ast.stmt, ...] = (
                (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),)
                if suffix_expr is not None
                else tuple(stmt.body)
            )
            absent_body = hit_body if is_none else ()
            held_body = () if is_none else hit_body
            return PrefixGuardedAndThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=False,
                replaced_nodes=(stmt,),
                guard_expr=guard_expr,
            )
        if suffix_expr is None:
            return None
        if stmt.orelse:
            replaced = (stmt,)
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            cond_body: tuple[ast.stmt, ...] = (
                ast.If(test=suffix_expr, body=list(stmt.body), orelse=list(stmt.orelse)),
            )
            absent_body = cond_body if is_none else tuple(stmt.orelse)
            held_body = tuple(stmt.orelse) if is_none else cond_body
            if _has_any_return(replaced):
                if _always_terminates(stmt.body) and _always_terminates(stmt.orelse):
                    return ReturningThreadedSite(
                        param_name=param_name,
                        probe_node=probe_node,
                        absent_body=absent_body,
                        held_body=held_body,
                        is_whole_function=is_whole,
                        replaced_nodes=replaced,
                    )
                return None
            if _has_loop_escape(replaced):
                return None
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )
        tail = container[index + 1 :]
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
            and not _has_break_or_continue((stmt, *tail))
        ):
            replaced = tuple(container[index:])
            is_whole = container is whole_fn_body and index == 0
            cond_body = (
                ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            absent_body = cond_body if is_none else tuple(tail)
            held_body = tuple(tail) if is_none else cond_body
            if _has_any_return(replaced):
                return ReturningThreadedSite(
                    param_name=param_name,
                    probe_node=probe_node,
                    absent_body=absent_body,
                    held_body=held_body,
                    is_whole_function=is_whole,
                    replaced_nodes=replaced,
                )
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )
        if (
            container is whole_fn_body
            and tail
            and _always_void_terminates(stmt.body)
            and not _has_value_return(tail)
        ):
            cond_body = (
                ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            absent_body = cond_body if is_none else tuple(tail)
            held_body = tuple(tail) if is_none else cond_body
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=index == 0,
                replaced_nodes=tuple(container[index:]),
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            rewritten_tail = _rewrite_loop_continues_to_returns(tail)
            cond_body = (
                ast.If(
                    test=suffix_expr,
                    body=list(_strip_trailing_continue(stmt.body)),
                    orelse=list(rewritten_tail),
                ),
            )
            absent_body = cond_body if is_none else rewritten_tail
            held_body = rewritten_tail if is_none else cond_body
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=False,
                replaced_nodes=tuple(container[index:]),
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            hit_body = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),)
            absent_body = hit_body if is_none else ()
            held_body = () if is_none else hit_body
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1,
                replaced_nodes=(stmt,),
            )
        return None

    if isinstance(stmt.test.op, ast.Or):
        if guard_expr is not None:
            if stmt.orelse:
                return None
            tail = container[index + 1 :]
            if (
                tail
                and _always_terminates(stmt.body)
                and _always_terminates(tail)
                and not _has_break_or_continue((stmt, *tail))
            ):
                fallback_body: tuple[ast.stmt, ...] = (
                    (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *tail)
                    if suffix_expr is not None
                    else tuple(tail)
                )
                absent_body = tuple(stmt.body) if is_none else fallback_body
                held_body = fallback_body if is_none else tuple(stmt.body)
                replaced = tuple(container[index:])
                return PrefixGuardedOrThreadedSite(
                    param_name=param_name,
                    probe_node=probe_node,
                    absent_body=absent_body,
                    held_body=held_body,
                    is_whole_function=False,
                    replaced_nodes=replaced,
                    guard_expr=guard_expr,
                    guard_body=tuple(stmt.body),
                    returns_value=_has_any_return(replaced),
                )
            if (
                container is whole_fn_body
                and tail
                and _always_void_terminates(stmt.body)
                and not _has_value_return(tail)
                and not _has_break_or_continue((stmt, *tail))
            ):
                stripped = _strip_trailing_bare_return(stmt.body)
                fallback_body = (
                    (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *tail)
                    if suffix_expr is not None
                    else tuple(tail)
                )
                absent_body = stripped if is_none else fallback_body
                held_body = fallback_body if is_none else stripped
                return PrefixGuardedOrThreadedSite(
                    param_name=param_name,
                    probe_node=probe_node,
                    absent_body=absent_body,
                    held_body=held_body,
                    is_whole_function=False,
                    replaced_nodes=tuple(container[index:]),
                    guard_expr=guard_expr,
                    guard_body=tuple(stmt.body),
                    returns_value=False,
                )
            return None
        if suffix_expr is None:
            return None
        if stmt.orelse:
            replaced = (stmt,)
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            fallback_body = (
                ast.If(test=suffix_expr, body=list(stmt.body), orelse=list(stmt.orelse)),
            )
            absent_body = tuple(stmt.body) if is_none else fallback_body
            held_body = fallback_body if is_none else tuple(stmt.body)
            if _has_any_return(replaced):
                if _always_terminates(stmt.body) and _always_terminates(stmt.orelse):
                    return ReturningThreadedSite(
                        param_name=param_name,
                        probe_node=probe_node,
                        absent_body=absent_body,
                        held_body=held_body,
                        is_whole_function=is_whole,
                        replaced_nodes=replaced,
                    )
                return None
            if _has_loop_escape(replaced):
                return None
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )
        tail = container[index + 1 :]
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
            and not _has_break_or_continue((stmt, *tail))
        ):
            replaced = tuple(container[index:])
            is_whole = container is whole_fn_body and index == 0
            hit_body = (
                tuple(stmt.body)
                if _always_terminates(stmt.body)
                else (*stmt.body, *tail)
            )
            fallback_body = (
                ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            absent_body = hit_body if is_none else fallback_body
            held_body = fallback_body if is_none else hit_body
            if _has_any_return(replaced):
                return ReturningThreadedSite(
                    param_name=param_name,
                    probe_node=probe_node,
                    absent_body=absent_body,
                    held_body=held_body,
                    is_whole_function=is_whole,
                    replaced_nodes=replaced,
                )
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )
        if (
            container is whole_fn_body
            and tail
            and _always_void_terminates(stmt.body)
            and not _has_value_return(tail)
        ):
            stripped = _strip_trailing_bare_return(stmt.body)
            fallback_body = (
                ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            absent_body = stripped if is_none else fallback_body
            held_body = fallback_body if is_none else stripped
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=index == 0,
                replaced_nodes=tuple(container[index:]),
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            stripped = _strip_trailing_continue(stmt.body)
            rewritten_tail = _rewrite_loop_continues_to_returns(tail)
            fallback_body = (
                ast.If(
                    test=suffix_expr,
                    body=list(stripped),
                    orelse=list(rewritten_tail),
                ),
            )
            absent_body = stripped if is_none else fallback_body
            held_body = fallback_body if is_none else stripped
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=False,
                replaced_nodes=tuple(container[index:]),
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            fallback_body = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),)
            absent_body = tuple(stmt.body) if is_none else fallback_body
            held_body = fallback_body if is_none else tuple(stmt.body)
            return VoidThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=absent_body,
                held_body=held_body,
                is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1,
                replaced_nodes=(stmt,),
            )
    return None


def _extract_threaded_ifexp_site(
    node: ast.IfExp,
    param_name: str,
    probe_line: int,
    *,
    is_whole_function: bool,
) -> ThreadedAbsenceBranchSite | None:
    if not _node_covers_line(node.test, probe_line):
        return None
    direct = _parse_param_probe(node.test, param_name)
    if direct is not None:
        is_none, probe_node = direct
        absent_expr = node.body if is_none else node.orelse
        held_expr = node.orelse if is_none else node.body
        return TernaryThreadedSite.from_exprs(
            param_name=param_name,
            probe_node=probe_node,
            absent_expr=absent_expr,
            held_expr=held_expr,
            is_whole_function=is_whole_function,
            node=node,
        )
    if isinstance(node.test, ast.BoolOp) and len(node.test.values) >= 2:
        match_idx: int | None = None
        matched_probe: tuple[bool, ast.Compare] | None = None
        for idx, value in enumerate(node.test.values):
            if not _node_covers_line(value, probe_line):
                continue
            parsed = _parse_param_probe(value, param_name)
            if parsed is not None:
                match_idx = idx
                matched_probe = parsed
                break
        if match_idx is None or matched_probe is None:
            return None
        is_none, probe_node = matched_probe
        prefix_values = node.test.values[:match_idx]
        suffix_values = node.test.values[match_idx + 1 :]
        if any(_name_used_in(param_name, (v,)) for v in prefix_values):
            return None
        suffix_expr: ast.expr | None = (
            None
            if not suffix_values
            else (
                suffix_values[0]
                if len(suffix_values) == 1
                else ast.BoolOp(op=node.test.op, values=suffix_values)
            )
        )
        if not prefix_values:
            assert suffix_expr is not None
            deferred = ast.IfExp(test=suffix_expr, body=node.body, orelse=node.orelse)
            if isinstance(node.test.op, ast.Or):
                absent_expr = node.body if is_none else deferred
                held_expr = deferred if is_none else node.body
            else:
                absent_expr = deferred if is_none else node.orelse
                held_expr = node.orelse if is_none else deferred
            return TernaryThreadedSite.from_exprs(
                param_name=param_name,
                probe_node=probe_node,
                absent_expr=absent_expr,
                held_expr=held_expr,
                is_whole_function=is_whole_function,
                node=node,
            )
        guard_expr: ast.expr = (
            prefix_values[0]
            if len(prefix_values) == 1
            else ast.BoolOp(op=node.test.op, values=prefix_values)
        )
        if isinstance(node.test.op, ast.And):
            if not _is_trivial_expr(node.orelse) or _name_used_in(
                param_name, (node.orelse,)
            ):
                return None
            deferred_and: ast.expr = (
                ast.IfExp(test=suffix_expr, body=node.body, orelse=node.orelse)
                if suffix_expr is not None
                else node.body
            )
            absent_expr = deferred_and if is_none else node.orelse
            held_expr = node.orelse if is_none else deferred_and
            return PrefixGuardedTernaryThreadedSite(
                param_name=param_name,
                probe_node=probe_node,
                absent_body=(ast.Return(value=absent_expr),),
                held_body=(ast.Return(value=held_expr),),
                is_whole_function=is_whole_function,
                node=node,
                guard_expr=guard_expr,
                fallback_expr=node.orelse,
                guard_selects_call=True,
            )
        if not _is_trivial_expr(node.body) or _name_used_in(param_name, (node.body,)):
            return None
        deferred_or: ast.expr = (
            ast.IfExp(test=suffix_expr, body=node.body, orelse=node.orelse)
            if suffix_expr is not None
            else node.orelse
        )
        absent_expr = node.body if is_none else deferred_or
        held_expr = deferred_or if is_none else node.body
        return PrefixGuardedTernaryThreadedSite(
            param_name=param_name,
            probe_node=probe_node,
            absent_body=(ast.Return(value=absent_expr),),
            held_body=(ast.Return(value=held_expr),),
            is_whole_function=is_whole_function,
            node=node,
            guard_expr=guard_expr,
            fallback_expr=node.body,
            guard_selects_call=False,
        )
    return None


def _extract_threaded_boolop_expr_site(
    expr: ast.expr,
    param_name: str,
    probe_line: int,
    *,
    is_whole_function: bool,
) -> TernaryThreadedSite | None:
    """Match `param is [not] None and|or SUFFIX` or `bool(param is [not] None and|or SUFFIX)`."""

    wrapped_bool = False
    target_boolop: ast.BoolOp | None = None
    match expr:
        case ast.Call(
            func=ast.Name(id="bool"),
            args=[ast.BoolOp() as inner_op],
            keywords=[],
        ):
            wrapped_bool = True
            target_boolop = inner_op
        case ast.BoolOp() as inner_op:
            target_boolop = inner_op
    if target_boolop is None or len(target_boolop.values) < 2:
        return None
    first_val = target_boolop.values[0]
    if not _node_covers_line(first_val, probe_line):
        return None
    parsed = _parse_param_probe(first_val, param_name)
    if parsed is None:
        return None
    is_none, probe_node = parsed
    suffix_values = target_boolop.values[1:]
    suffix_expr: ast.expr = (
        suffix_values[0]
        if len(suffix_values) == 1
        else ast.BoolOp(op=target_boolop.op, values=suffix_values)
    )
    continue_expr: ast.expr = (
        ast.Call(
            func=ast.Name(id="bool", ctx=ast.Load()),
            args=[suffix_expr],
            keywords=[],
        )
        if wrapped_bool
        else suffix_expr
    )
    if isinstance(target_boolop.op, ast.Or):
        short_circuit = ast.Constant(value=True)
        absent_expr = short_circuit if is_none else continue_expr
        held_expr = continue_expr if is_none else short_circuit
    else:
        short_circuit = ast.Constant(value=False)
        absent_expr = continue_expr if is_none else short_circuit
        held_expr = short_circuit if is_none else continue_expr
    return TernaryThreadedSite.from_exprs(
        param_name=param_name,
        probe_node=probe_node,
        absent_expr=absent_expr,
        held_expr=held_expr,
        is_whole_function=is_whole_function,
        node=expr,
    )


def find_threaded_absence_site(
    function: FunctionNode,
    param_name: str,
    probe_line: int,
) -> ThreadedAbsenceBranchSite | None:
    """Locate a pushable `if`, `IfExp`, or compound `BoolOp` branching on `param_name is [not] None`."""

    body = _body_without_docstring(function)
    children = _statement_list_children(body)
    elif_if_ids: frozenset[int] = frozenset(
        id(stmt.orelse[0])
        for _c, _i, stmt, _l in children
        if isinstance(stmt, ast.If)
        and len(stmt.orelse) == 1
        and isinstance(stmt.orelse[0], ast.If)
        and stmt.orelse[0].col_offset == stmt.col_offset
    )
    for container, index, stmt, in_loop_body in children:
        if isinstance(stmt, ast.If):
            extracted = _extract_threaded_if_site(
                container,
                index,
                stmt,
                body,
                param_name,
                probe_line,
                in_loop_body=in_loop_body,
            )
            if extracted is not None:
                if id(stmt) in elif_if_ids:
                    if extracted.replaced_ast_nodes() == (stmt,):
                        return ElifThreadedSite.wrapping(extracted)
                    continue
                return extracted
        if isinstance(stmt, ast.Return):
            for ret_val in optional_values(stmt):
                is_whole = container is body and len(body) == 1
                if isinstance(ret_val, ast.IfExp):
                    site = _extract_threaded_ifexp_site(
                        ret_val, param_name, probe_line, is_whole_function=is_whole
                    )
                    if site is not None:
                        return site
                bool_site = _extract_threaded_boolop_expr_site(
                    ret_val, param_name, probe_line, is_whole_function=is_whole
                )
                if bool_site is not None:
                    return bool_site
    for node in ast.walk(function):
        if isinstance(node, ast.IfExp):
            site = _extract_threaded_ifexp_site(
                node, param_name, probe_line, is_whole_function=False
            )
            if site is not None:
                return site
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "bool":
            bool_site = _extract_threaded_boolop_expr_site(
                node, param_name, probe_line, is_whole_function=False
            )
            if bool_site is not None:
                return bool_site
    for node in ast.walk(function):
        if isinstance(node, ast.BoolOp):
            bool_site = _extract_threaded_boolop_expr_site(
                node, param_name, probe_line, is_whole_function=False
            )
            if bool_site is not None:
                return bool_site
    # Fallback: standalone presence boolean probe `param is [not] None`
    # (e.g. `(binding is not None) != expected` or `flag or opt is not None`).
    stack: list[ast.AST] = list(function.body)
    while stack:
        cur = stack.pop()
        if isinstance(
            cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        if isinstance(cur, ast.Compare) and _node_covers_line(cur, probe_line):
            parsed = _parse_param_probe(cur, param_name)
            if parsed is not None:
                is_none, probe_node = parsed
                return TernaryThreadedSite.from_exprs(
                    param_name=param_name,
                    probe_node=probe_node,
                    absent_expr=ast.Constant(value=is_none),
                    held_expr=ast.Constant(value=not is_none),
                    is_whole_function=False,
                    node=probe_node,
                )
        stack.extend(ast.iter_child_nodes(cur))
    return None


def _upgrade_threaded_to_assigning(
    function: FunctionNode,
    site: ThreadedAbsenceBranchSite,
    escaping: Sequence[str],
) -> ThreadedAbsenceBranchSite | None:
    if not escaping:
        return None
    target_names = tuple(escaping)
    target_set = frozenset(target_names)
    if any(
        isinstance(node, (ast.Global, ast.Nonlocal))
        and any(name in target_set for name in node.names)
        for node in ast.walk(function)
    ):
        return None
    if any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Del)
        and node.id in target_set
        for body in (site.absent_body, site.held_body)
        for stmt in body
        for node in ast.walk(stmt)
    ):
        return None
    return_value: ast.expr = (
        ast.Name(id=target_names[0], ctx=ast.Load())
        if len(target_names) == 1
        else ast.Tuple(
            elts=[ast.Name(id=name, ctx=ast.Load()) for name in target_names],
            ctx=ast.Load(),
        )
    )
    definitely_fresh = frozenset(
        name
        for name in target_names
        if bool(site.absent_body)
        and bool(site.held_body)
        and not _has_any_return(site.absent_body)
        and not _has_any_return(site.held_body)
        and _definitely_assigns_in_block(site.absent_body, name)
        and _definitely_assigns_in_block(site.held_body, name)
        and not _reads_before_assign_in_block(site.absent_body, name)
        and not _reads_before_assign_in_block(site.held_body, name)
    )
    if definitely_fresh == target_set:
        return site.with_assigning_targets(
            target_names,
            (*site.absent_body, ast.Return(value=return_value)),
            (*site.held_body, ast.Return(value=copy.deepcopy(return_value))),
            reassigned_targets=frozenset(),
        )
    replaced = site.replaced_ast_nodes()
    need_prebound = target_set - definitely_fresh
    if (
        replaced
        and not _has_any_return(replaced)
        and all(
            _is_definitely_bound_before(function, replaced[0], name)
            for name in need_prebound
        )
    ):
        rewritten_absent = _rewrite_bare_returns_for_assigning_targets(
            site.absent_body, target_names
        )
        rewritten_held = _rewrite_bare_returns_for_assigning_targets(
            site.held_body, target_names
        )
        if rewritten_absent is None or rewritten_held is None:
            return None
        return site.with_assigning_targets(
            target_names,
            (*rewritten_absent, ast.Return(value=return_value)),
            (*rewritten_held, ast.Return(value=copy.deepcopy(return_value))),
            reassigned_targets=need_prebound,
        )
    return None


class _CallArgWrapping(ABC):
    """How one caller's argument expression is wrapped into the new nominal family."""

    @abstractmethod
    def render(self, source: str, family_name: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def needed_symbols(self, family_name: str) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    def uses_from_optional(self) -> bool:
        return False

    @property
    def is_always_held(self) -> bool:
        return False


@dataclass(frozen=True)
class _AbsentArgWrap(_CallArgWrapping):
    """Literal `None` becomes `Absent<Family>()`."""

    def render(self, source: str, family_name: str) -> str:
        del source
        return f"Absent{family_name}()"

    def needed_symbols(self, family_name: str) -> tuple[str, ...]:
        return (f"Absent{family_name}",)


@dataclass(frozen=True)
class _HeldArgWrap(_CallArgWrapping):
    """Provably non-None expression `expr` becomes `Held<Family>(expr)`."""

    expr: ast.expr

    @property
    def is_always_held(self) -> bool:
        return True

    def render(self, source: str, family_name: str) -> str:
        geometry = SourceTextGeometry(source)
        start, end = geometry.required_node_offsets(self.expr)
        return f"Held{family_name}({source[start:end]})"

    def needed_symbols(self, family_name: str) -> tuple[str, ...]:
        return (f"Held{family_name}",)


@dataclass(frozen=True)
class _ConditionalArgWrap(_CallArgWrapping):
    """`A if cond else None` or `None if cond else A` becomes `Held(A) if cond else Absent()`."""

    test: ast.expr
    present_expr: ast.expr
    absent_when_true: bool

    def render(self, source: str, family_name: str) -> str:
        geometry = SourceTextGeometry(source)
        t_start, t_end = geometry.required_node_offsets(self.test)
        p_start, p_end = geometry.required_node_offsets(self.present_expr)
        test_src = source[t_start:t_end]
        held_src = f"Held{family_name}({source[p_start:p_end]})"
        absent_src = f"Absent{family_name}()"
        if self.absent_when_true:
            return f"{absent_src} if {test_src} else {held_src}"
        return f"{held_src} if {test_src} else {absent_src}"

    def needed_symbols(self, family_name: str) -> tuple[str, ...]:
        return (f"Absent{family_name}", f"Held{family_name}")


@dataclass(frozen=True)
class _FromOptionalArgWrap(_CallArgWrapping):
    """Dynamic `T | None` expression becomes `<Family>.from_optional(expr)`."""

    expr: ast.expr

    def render(self, source: str, family_name: str) -> str:
        geometry = SourceTextGeometry(source)
        start, end = geometry.required_node_offsets(self.expr)
        return f"{family_name}.from_optional({source[start:end]})"

    def needed_symbols(self, family_name: str) -> tuple[str, ...]:
        return (family_name,)

    @property
    def uses_from_optional(self) -> bool:
        return True


@dataclass(frozen=True)
class _RewrittenCallArg:
    file_path: str
    arg_expr: ast.expr
    wrapping: _CallArgWrapping


def _is_syntactically_non_none(expr: ast.expr) -> bool:
    """Whether `expr` is guaranteed non-None by Python syntax alone (independent of annotations)."""

    match expr:
        case ast.Constant(value=None):
            return False
        case ast.Constant():
            return True
    return isinstance(
        expr,
        (
            ast.List,
            ast.Tuple,
            ast.Set,
            ast.Dict,
            ast.JoinedStr,
            ast.ListComp,
            ast.SetComp,
            ast.DictComp,
            ast.GeneratorExp,
            ast.Lambda,
        ),
    )


def _classify_call_args_batched(
    snapshot: CodemodSourceSnapshot,
    raw_args: Sequence[tuple[str, ast.expr]],
) -> tuple[_RewrittenCallArg, ...]:
    """Classify caller argument expressions without trusting unchecked annotations.

    Literal `None` becomes `Absent()`, syntactically guaranteed non-None literals and
    containers become `Held(expr)`, and every dynamic expression (attributes, variables,
    calls) uses `<Family>.from_optional(expr)` so runtime `None` values are preserved
    even when a caller's type annotation omits `| None`.
    """

    del snapshot
    results: list[_RewrittenCallArg] = []
    for file_path, expr in raw_args:
        if _is_none_const(expr):
            wrapping: _CallArgWrapping = _AbsentArgWrap()
        elif (
            isinstance(expr, ast.IfExp)
            and _is_none_const(expr.orelse)
            and _is_syntactically_non_none(expr.body)
        ):
            wrapping = _ConditionalArgWrap(
                test=expr.test, present_expr=expr.body, absent_when_true=False
            )
        elif (
            isinstance(expr, ast.IfExp)
            and _is_none_const(expr.body)
            and _is_syntactically_non_none(expr.orelse)
        ):
            wrapping = _ConditionalArgWrap(
                test=expr.test, present_expr=expr.orelse, absent_when_true=True
            )
        elif _is_syntactically_non_none(expr):
            wrapping = _HeldArgWrap(expr=expr)
        else:
            wrapping = _FromOptionalArgWrap(expr=expr)
        results.append(
            _RewrittenCallArg(file_path=file_path, arg_expr=expr, wrapping=wrapping)
        )
    return tuple(results)


def _locate_parameter(
    function: FunctionNode,
    param_name: str,
    *,
    skip_first_receiver: bool,
) -> tuple[ast.arg, ast.expr, int | None, ast.expr | None]:
    """Return `(arg_node, annotation, positional_index_for_call, default_expr_or_none)`."""

    args = function.args
    positional = (*args.posonlyargs, *args.args)
    defaults_offset = len(positional) - len(args.defaults)
    for idx, arg in enumerate(positional):
        if arg.arg != param_name:
            continue
        anns = tuple(declared_annotations(arg))
        if not anns:
            raise NeedsInput(
                f"parameter `{param_name}` of `{function.name}` has no type annotation",
                NeededInput.PROOF,
            )
        call_pos = idx - 1 if skip_first_receiver else idx
        if call_pos < 0:
            raise NeedsInput(
                f"`{param_name}` is the receiver parameter of `{function.name}`",
                NeededInput.PROOF,
            )
        default_expr = (
            args.defaults[idx - defaults_offset] if idx >= defaults_offset else None
        )
        return arg, anns[0], call_pos, default_expr
    for idx, arg in enumerate(args.kwonlyargs):
        if arg.arg != param_name:
            continue
        anns = tuple(declared_annotations(arg))
        if not anns:
            raise NeedsInput(
                f"parameter `{param_name}` of `{function.name}` has no type annotation",
                NeededInput.PROOF,
            )
        default_expr = args.kw_defaults[idx]
        return arg, anns[0], None, default_expr
    raise NeedsInput(
        f"`{function.name}` declares no parameter `{param_name}`",
        NeededInput.SOURCE_CHANGE,
    )


def _extract_call_argument(
    call: ast.Call,
    param_name: str,
    call_pos: int | None,
    has_default: bool,
) -> ast.expr | None:
    """Return the argument passed for `param_name`, `None` if omitted with default,
    or raise `NeedsInput` if the call uses `*args`/`**kwargs` splats."""

    if any(isinstance(arg, ast.Starred) for arg in call.args) or CallKeywords.of(
        call.keywords
    ).splats:
        raise NeedsInput(
            f"call at line {call.lineno} uses `*args` or `**kwargs`; cannot prove `{param_name}` argument",
            NeededInput.PROOF,
        )
    for kw in CallKeywords.of(call.keywords).named:
        if kw.name == param_name:
            return kw.value
    if call_pos is not None and call_pos < len(call.args):
        return call.args[call_pos]
    if has_default:
        return None
    raise NeedsInput(
        f"call at line {call.lineno} does not supply `{param_name}`",
        NeededInput.PROOF,
    )


def _module_exports_name(module: ast.Module, name: str) -> bool:
    for stmt in module.body:
        match stmt:
            case ast.Assign(
                targets=[ast.Name(id="__all__")],
                value=ast.Tuple(elts=elts) | ast.List(elts=elts),
            ):
                for elt in elts:
                    if isinstance(elt, ast.Constant) and elt.value == name:
                        return True
    return False


def _top_level_enclosing_stmt(module: ast.Module, line: int) -> ast.stmt | None:
    for stmt in module.body:
        start = getattr(stmt, "lineno", 0)
        end = getattr(stmt, "end_lineno", start) or start
        if start <= line <= end:
            return stmt
    return None


def _module_top_level_bound_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in module.body:
        match stmt:
            case ast.ClassDef(name=n) | ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n):
                names.add(n)
            case ast.Assign(targets=targets):
                for target in targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
            case ast.AnnAssign(target=ast.Name(id=n)):
                names.add(n)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    names.add(alias.asname or alias.name.split(".", 1)[0])
    return frozenset(names)


def _is_abstract_or_stub_body(function: FunctionNode) -> bool:
    """Whether `function` is an abstract/stub declaration with no concrete execution path."""

    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return True
    if len(body) == 1:
        stmt = body[0]
        if isinstance(stmt, (ast.Pass, ast.Raise)):
            return True
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            return True
    return False


def _locate_class_method(
    mod: ParsedModule,
    class_symbol: str,
    method_name: str,
) -> tuple[ast.ClassDef, FunctionNode] | None:
    for _cls_idx, cls_node in mod.syntax_index.indexed_nodes_of_type(ast.ClassDef):
        if f"{mod.module_name}.{cls_node.name}" != class_symbol:
            continue
        for stmt in cls_node.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == method_name
            ):
                return cls_node, stmt
    return None


def _is_passive_override(function: FunctionNode, param_name: str) -> bool:
    """Whether `function` is a stub or never loads `param_name` (unused or `del`-only)."""

    if _is_abstract_or_stub_body(function):
        return True
    for stmt in function.body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and node.id == param_name
                and isinstance(node.ctx, ast.Load)
            ):
                return False
    return True


@dataclass(frozen=True)
class _PassiveOverrideParamEdit:
    """Parameter annotation/default rewrite for a passive (stub/unused/del-only) override."""

    file_path: str
    param_annotations: tuple[ast.expr, ...]
    default_exprs: tuple[ast.expr, ...]

    def needed_family_names(self, family_name: str) -> tuple[str, ...]:
        names: list[str] = []
        if self.param_annotations:
            names.append(family_name)
        if self.default_exprs:
            names.append(f"Absent{family_name}")
        return tuple(names)

    def span_replacements(
        self, geometry: SourceTextGeometry, family_name: str
    ) -> tuple[SourceTextSpanReplacement, ...]:
        reps: list[SourceTextSpanReplacement] = []
        for ann in self.param_annotations:
            a_start, a_end = geometry.required_node_offsets(ann)
            reps.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=a_start,
                    end_offset=a_end,
                    replacement_source=family_name,
                )
            )
        for default_expr in self.default_exprs:
            d_start, d_end = geometry.required_node_offsets(default_expr)
            reps.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=d_start,
                    end_offset=d_end,
                    replacement_source=f"Absent{family_name}()",
                )
            )
        return tuple(reps)


@dataclass(frozen=True)
class _FamilyMethodSpec:
    """One branching method (primary or concrete override) pushed onto the Held/Absent family."""

    file_path: str
    probe_line: int
    function: FunctionNode
    enclosure: FunctionEnclosure
    param_name: str
    param_annotations: tuple[ast.expr, ...]
    default_exprs: tuple[ast.expr, ...]
    site: ThreadedAbsenceBranchSite
    method_name: str
    method_docstring: str | None
    absent_body: tuple[ast.stmt, ...]
    held_body: tuple[ast.stmt, ...]
    captured_args: tuple[CapturedArgument, ...]
    is_async: bool
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...]

    @property
    def absent_is_noop(self) -> bool:
        return _is_noop_body(self.absent_body)


@dataclass(frozen=True)
class _ResolvedThreadedHierarchy:
    """Connected single-function or overriding hierarchy for a threaded parameter."""

    family_anchor_line: int
    passive_overrides: tuple[_PassiveOverrideParamEdit, ...]
    branching_overrides: tuple[_FamilyMethodSpec, ...]
    passthrough_super_args: frozenset[tuple[str, int, int]]
    reaching_symbols: frozenset[str]
    owner_qualnames_by_file: Mapping[str, frozenset[str]]


class _OverrideParamPlacement(ABC):
    """Expected positional or keyword-only placement of a parameter on hierarchy overrides."""

    @abstractmethod
    def require_positional(self, idx: int, func_name: str, param_name: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def require_keyword_only(self, func_name: str, param_name: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def extract_passthrough_arg(
        self, call: ast.Call, param_name: str
    ) -> ast.Name | None:
        raise NotImplementedError


@dataclass(frozen=True)
class _PositionalPlacement(_OverrideParamPlacement):
    """Parameter must appear at positional index `index` on every override."""

    index: int

    def require_positional(self, idx: int, func_name: str, param_name: str) -> None:
        if idx != self.index:
            raise NeedsInput(
                f"override `{func_name}` places `{param_name}` at a different parameter position",
                NeededInput.PROOF,
            )

    def require_keyword_only(self, func_name: str, param_name: str) -> None:
        raise NeedsInput(
            f"override `{func_name}` makes `{param_name}` keyword-only",
            NeededInput.PROOF,
        )

    def extract_passthrough_arg(
        self, call: ast.Call, param_name: str
    ) -> ast.Name | None:
        for kw in call.keywords:
            if kw.arg == param_name:
                return (
                    kw.value
                    if isinstance(kw.value, ast.Name) and kw.value.id == param_name
                    else None
                )
        if self.index < len(call.args):
            if any(isinstance(a, ast.Starred) for a in call.args[: self.index + 1]):
                return None
            arg = call.args[self.index]
            if isinstance(arg, ast.Name) and arg.id == param_name:
                return arg
        return None


@dataclass(frozen=True)
class _KeywordOnlyPlacement(_OverrideParamPlacement):
    """Parameter must remain keyword-only on every override."""

    def require_positional(self, idx: int, func_name: str, param_name: str) -> None:
        del idx
        raise NeedsInput(
            f"override `{func_name}` places `{param_name}` at a different parameter position",
            NeededInput.PROOF,
        )

    def require_keyword_only(self, func_name: str, param_name: str) -> None:
        del func_name, param_name

    def extract_passthrough_arg(
        self, call: ast.Call, param_name: str
    ) -> ast.Name | None:
        for kw in call.keywords:
            if kw.arg == param_name:
                return (
                    kw.value
                    if isinstance(kw.value, ast.Name) and kw.value.id == param_name
                    else None
                )
        return None


def _collect_param_probe_lines(
    function: FunctionNode, param_name: str
) -> tuple[int, ...]:
    """Return source-ordered lines in `function` probing `param_name is [not] None`."""

    lines: list[int] = []
    seen: set[int] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return
        if _parse_param_probe(node, param_name) is not None and isinstance(
            node, ast.Compare
        ):
            if node.lineno not in seen:
                seen.add(node.lineno)
                lines.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in function.body:
        _visit(stmt)
    return tuple(lines)


@dataclass(frozen=True)
class _ProvedBranch:
    """One proved absence branch ready to become a method on the Held/Absent family."""

    probe_line: int
    site: ThreadedAbsenceBranchSite
    absent_body: tuple[ast.stmt, ...]
    held_body: tuple[ast.stmt, ...]
    captured_args: tuple[CapturedArgument, ...]
    is_async: bool
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...]


def _resolve_local_store_escapes(
    function: FunctionNode, site: ThreadedAbsenceBranchSite
) -> ThreadedAbsenceBranchSite:
    if not site.checks_local_store_escapes:
        return site
    escaping = escaping_local_stores(
        function,
        site.replaced_ast_nodes(),
        (site.absent_body, site.held_body),
    )
    if not escaping:
        return site
    upgraded = _upgrade_threaded_to_assigning(function, site, escaping)
    if upgraded is not None:
        return upgraded
    raise NeedsInput(
        f"`{function.name}` assigns outer local(s) {', '.join(escaping)} inside the absence branch",
        NeededInput.SOURCE_CHANGE,
    )


def _site_ast_ids(site: ThreadedAbsenceBranchSite) -> set[int]:
    """Object identities of every statement/expression node replaced by `site`."""

    return {
        id(node)
        for root in site.replaced_ast_nodes()
        for node in ast.walk(root)
        if isinstance(node, (ast.stmt, ast.expr))
    }


def _prove_pushed_branches(
    source_path: str,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
    parameter_name: str,
    probe_line: int,
) -> tuple[_ProvedBranch, ...]:
    """Prove one or more disjoint absence branches on `parameter_name` in `function`
    can be pushed onto the same Held/Absent family."""

    primary_site = find_threaded_absence_site(function, parameter_name, probe_line)
    if primary_site is None:
        raise NeedsInput(
            f"absence probe on `{parameter_name}` at {source_path}:{probe_line} is not a pushable branch shape",
            NeededInput.SOURCE_CHANGE,
        )
    primary_site = _resolve_local_store_escapes(function, primary_site)
    selected: list[tuple[int, ThreadedAbsenceBranchSite]] = [(probe_line, primary_site)]

    outside_names = names_referenced_outside(
        function, primary_site.replaced_ast_nodes()
    )
    if parameter_name in outside_names:
        covered_ids = _site_ast_ids(primary_site)
        for other_line in _collect_param_probe_lines(function, parameter_name):
            if other_line == probe_line:
                continue
            extra_site = find_threaded_absence_site(
                function, parameter_name, other_line
            )
            if extra_site is None:
                continue
            extra_ids = _site_ast_ids(extra_site)
            if extra_ids & covered_ids:
                continue
            try:
                extra_site = _resolve_local_store_escapes(function, extra_site)
            except NeedsInput:
                continue
            extra_ids = _site_ast_ids(extra_site)
            if extra_ids & covered_ids:
                continue
            selected.append((other_line, extra_site))
            covered_ids |= extra_ids

    # Soundness: `parameter_name` must not be referenced outside the union of replaced branches,
    # must not be read in any absent arm, and must not be stored/deleted anywhere in `function`.
    all_replaced = tuple(
        node for _, site in selected for node in site.replaced_ast_nodes()
    )
    if parameter_name in names_referenced_outside(function, all_replaced):
        raise NeedsInput(
            f"parameter `{parameter_name}` is still referenced outside the pushed absence branch",
            NeededInput.SOURCE_CHANGE,
        )
    for _, site in selected:
        if _name_used_in(parameter_name, site.absent_body):
            raise NeedsInput(
                f"absent branch still reads `{parameter_name}`",
                NeededInput.SOURCE_CHANGE,
            )
    if parameter_name in names_stored_in(function.body):
        raise NeedsInput(
            f"`{function.name}` rebinds `{parameter_name}`",
            NeededInput.SOURCE_CHANGE,
        )

    enclosing_locals = enclosure.enclosing_local_names()
    proved: list[_ProvedBranch] = []
    for line, site in selected:
        adapter = site.as_dispatch_adapter()
        outer_receiver_aliases = _outer_receiver_aliases(
            function,
            adapter,
            (site.absent_body, site.held_body),
            enclosing_locals=enclosing_locals,
        )
        rewritten_absent = _rewrite_outer_aliases_only(
            site.absent_body, outer_receiver_aliases
        )
        rewritten_held = _rewrite_param_to_self_value(
            site.held_body, parameter_name, outer_receiver_aliases
        )
        captured_args, is_async = _analyze_arm_bodies(
            function,
            adapter,
            (rewritten_absent, rewritten_held),
            outer_receiver_aliases=outer_receiver_aliases,
            enclosing_locals=enclosing_locals,
        )
        proved.append(
            _ProvedBranch(
                probe_line=line,
                site=site,
                absent_body=rewritten_absent,
                held_body=rewritten_held,
                captured_args=captured_args,
                is_async=is_async,
                outer_receiver_aliases=outer_receiver_aliases,
            )
        )
    return tuple(proved)


def _method_specs_for_branches(
    *,
    file_path: str,
    function: FunctionNode,
    enclosure: FunctionEnclosure,
    param_name: str,
    param_annotations: tuple[ast.expr, ...],
    default_exprs: tuple[ast.expr, ...],
    base_method_name: str,
    primary_docstring: str | None,
    branches: Sequence[_ProvedBranch],
    used_method_names: set[str],
) -> tuple[_FamilyMethodSpec, ...]:
    specs: list[_FamilyMethodSpec] = []
    for idx, branch in enumerate(branches):
        if idx > 0:
            raise NeedsInput(
                f"`{function.name}` has {len(branches)} separate absence probes on "
                f"`{param_name}`; supply distinct domain method names instead of "
                f"numbering `{base_method_name}`",
                NeededInput.OWNER_PICK,
            )
        name = base_method_name
        if (
            not name.isidentifier()
            or keyword_module.iskeyword(name)
            or name in used_method_names
        ):
            raise NeedsInput(
                f"generated method name `{name}` collides on family",
                NeededInput.OWNER_PICK,
            )
        used_method_names.add(name)
        specs.append(
            _FamilyMethodSpec(
                file_path=file_path,
                probe_line=branch.probe_line,
                function=function,
                enclosure=enclosure,
                param_name=param_name,
                param_annotations=param_annotations if idx == 0 else (),
                default_exprs=default_exprs if idx == 0 else (),
                site=branch.site,
                method_name=name,
                method_docstring=primary_docstring if idx == 0 else None,
                absent_body=branch.absent_body,
                held_body=branch.held_body,
                captured_args=branch.captured_args,
                is_async=branch.is_async,
                outer_receiver_aliases=branch.outer_receiver_aliases,
            )
        )
    return tuple(specs)


def _collect_super_passthrough_arg_nodes(
    function: FunctionNode,
    method_name: str,
    param_name: str,
    placement: _OverrideParamPlacement,
) -> tuple[ast.Name, ...]:
    """Return `super().<method_name>(..., param_name, ...)` argument nodes when
    every load of `param_name` in `function` is a direct passthrough to `super()`."""

    if param_name in names_stored_in(function.body):
        return ()

    matched: list[ast.Name] = []
    matched_ids: set[int] = set()
    for stmt in function.body:
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == method_name
                and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Name)
                and func.value.func.id == "super"
            ):
                continue
            arg_node = placement.extract_passthrough_arg(node, param_name)
            if arg_node is not None and id(arg_node) not in matched_ids:
                matched_ids.add(id(arg_node))
                matched.append(arg_node)

    if not matched:
        return ()

    for stmt in function.body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and node.id == param_name
                and isinstance(node.ctx, ast.Load)
                and id(node) not in matched_ids
            ):
                return ()
    return tuple(matched)


def _locate_passive_override_param(
    function: FunctionNode,
    param_name: str,
    placement: _OverrideParamPlacement,
    *,
    skip_first_receiver: bool,
) -> tuple[tuple[ast.expr, ...], tuple[ast.expr, ...]]:
    """Verify `function` accepts `param_name` compatibly and return its annotation/default tuples."""

    args = function.args
    pos_args = list(args.posonlyargs) + list(args.args)
    offset = 1 if skip_first_receiver and pos_args else 0
    pos_params = pos_args[offset:]
    pos_defaults_start = len(pos_params) - len(args.defaults)
    for idx, arg in enumerate(pos_params):
        if arg.arg != param_name:
            continue
        placement.require_positional(idx, function.name, param_name)
        anns = declared_annotations(arg)
        if anns and _strip_none_from_annotation(anns[0]) is None:
            raise NeedsInput(
                f"override `{function.name}` annotation `{ast.unparse(anns[0])}` on `{param_name}` is not `T | None`",
                NeededInput.PROOF,
            )
        default_idx = idx - pos_defaults_start
        if default_idx >= 0:
            default_expr = args.defaults[default_idx]
            if not _is_none_const(default_expr):
                raise NeedsInput(
                    f"override `{function.name}` parameter `{param_name}` has non-None default `{ast.unparse(default_expr)}`",
                    NeededInput.SOURCE_CHANGE,
                )
            return anns, (default_expr,)
        return anns, ()

    for idx, arg in enumerate(args.kwonlyargs):
        if arg.arg != param_name:
            continue
        placement.require_keyword_only(function.name, param_name)
        anns = declared_annotations(arg)
        if anns and _strip_none_from_annotation(anns[0]) is None:
            raise NeedsInput(
                f"override `{function.name}` annotation `{ast.unparse(anns[0])}` on `{param_name}` is not `T | None`",
                NeededInput.PROOF,
            )
        kw_default = args.kw_defaults[idx]
        if kw_default is not None:
            if not _is_none_const(kw_default):
                raise NeedsInput(
                    f"override `{function.name}` parameter `{param_name}` has non-None default `{ast.unparse(kw_default)}`",
                    NeededInput.SOURCE_CHANGE,
                )
            return anns, (kw_default,)
        return anns, ()

    if variadic_parameters(args):
        return (), ()
    raise NeedsInput(
        f"override `{function.name}` does not accept parameter `{param_name}`",
        NeededInput.PROOF,
    )


@dataclass(frozen=True)
class _ForwardedCalleeTarget:
    """Private same-module callee that owns the absence branch for a forwarding origin."""

    is_method: bool
    name: str
    param_name: str
    call_pos: int | None
    enclosure: FunctionEnclosure
    function: FunctionNode
    param_ann: ast.expr
    default_expr: ast.expr | None
    branches: tuple[_ProvedBranch, ...]
    origin_arg_locs: frozenset[tuple[str, int, int]]

    def default_exprs(self) -> tuple[ast.expr, ...]:
        return (self.default_expr,) if self.default_expr is not None else ()

    def has_default(self) -> bool:
        return self.default_expr is not None

    def override_placement(self) -> _OverrideParamPlacement:
        return (
            _KeywordOnlyPlacement()
            if self.call_pos is None
            else _PositionalPlacement(self.call_pos)
        )


def _function_body_param_refs_and_parents(
    function: FunctionNode, param_name: str
) -> tuple[list[ast.Name], dict[int, ast.AST]] | None:
    """Collect every non-nested `Name(id=param_name)` in `function.body` and its parent map;
    return `None` if `param_name` is stored, deleted, or never referenced."""

    refs: list[ast.Name] = []
    parents: dict[int, ast.AST] = {}
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        if isinstance(node, ast.Name) and node.id == param_name:
            if not isinstance(node.ctx, ast.Load):
                return None
            refs.append(node)
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
            stack.append(child)
    return (refs, parents) if refs else None


def _callee_param_name_for_arg(
    callee_fn: FunctionNode,
    callee_skip_first: bool,
    call: ast.Call,
    arg_node: ast.Name,
) -> str | None:
    """Resolve the parameter name of `callee_fn` bound by `arg_node` in `call`."""

    for kw in call.keywords:
        if kw.value is arg_node:
            return kw.arg
    pos_args = (*callee_fn.args.posonlyargs, *callee_fn.args.args)
    effective_pos = pos_args[1:] if callee_skip_first else pos_args
    for idx, pos_val in enumerate(call.args):
        if pos_val is arg_node:
            if any(isinstance(a, ast.Starred) for a in call.args[: idx + 1]):
                return None
            return effective_pos[idx].arg if idx < len(effective_pos) else None
    return None


def _matching_forwarded_arg_locs(
    file_path: str,
    function: FunctionNode,
    param_name: str,
    callee_target: _ForwardedCalleeTarget,
) -> frozenset[tuple[str, int, int]] | None:
    """Return every `(file_path, lineno, col_offset)` where `function` purely forwards
    `param_name` to `callee_target`, or `None` if `function` uses `param_name` otherwise."""

    found = _function_body_param_refs_and_parents(function, param_name)
    if found is None:
        return None
    refs, parents = found
    first_pos = (*function.args.posonlyargs, *function.args.args)
    first_name = first_pos[0].arg if first_pos else None
    locs: set[tuple[str, int, int]] = set()
    for ref in refs:
        parent = parents.get(id(ref))
        call: ast.Call | None = None
        if isinstance(parent, ast.Call) and ref in parent.args:
            call = parent
        elif isinstance(parent, ast.keyword) and parent.value is ref:
            grand = parents.get(id(parent))
            if isinstance(grand, ast.Call):
                call = grand
        if call is None:
            return None
        if callee_target.is_method:
            match call.func:
                case ast.Attribute(value=ast.Name(id=recv), attr=attr) if (
                    recv == first_name and attr == callee_target.name
                ):
                    pass
                case _:
                    return None
        else:
            match call.func:
                case ast.Name(id=name) if name == callee_target.name:
                    pass
                case _:
                    return None
        bound = _callee_param_name_for_arg(
            callee_target.function,
            callee_target.is_method,
            call,
            ref,
        )
        if bound != callee_target.param_name:
            return None
        locs.add((file_path, ref.lineno, ref.col_offset))
    return frozenset(locs) if locs else None


def _resolve_forwarded_probing_callee(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
    parameter_name: str,
    inner_type: ast.expr,
) -> _ForwardedCalleeTarget | None:
    """When an origin function only forwards `parameter_name` to one private same-module
    probing callee, resolve and prove that callee's branches."""

    if _collect_param_probe_lines(function, parameter_name):
        return None
    found = _function_body_param_refs_and_parents(function, parameter_name)
    if found is None:
        return None
    refs, parents = found
    first_pos = (*function.args.posonlyargs, *function.args.args)
    first_name = first_pos[0].arg if first_pos else None
    owner_symbol = enclosure.declaring_class_symbol(snapshot)
    owner_qualname = (
        snapshot.compact_class_index.classes_by_symbol[owner_symbol].qualname
        if owner_symbol is not None
        and owner_symbol in snapshot.compact_class_index.classes_by_symbol
        else None
    )

    callee_key: tuple[bool, str] | None = None
    call_pairs: list[tuple[ast.Call, ast.Name]] = []
    for ref in refs:
        parent = parents.get(id(ref))
        call: ast.Call | None = None
        if isinstance(parent, ast.Call) and ref in parent.args:
            call = parent
        elif isinstance(parent, ast.keyword) and parent.value is ref:
            grand = parents.get(id(parent))
            if isinstance(grand, ast.Call):
                call = grand
        if call is None:
            return None
        match call.func:
            case ast.Name(id=fn_name) if fn_name.startswith("_"):
                cand_key = (False, fn_name)
            case ast.Attribute(value=ast.Name(id=recv), attr=m_name) if (
                owner_qualname is not None
                and recv == first_name
                and m_name.startswith("_")
            ):
                cand_key = (True, m_name)
            case _:
                return None
        if callee_key is None:
            callee_key = cand_key
        elif callee_key != cand_key:
            return None
        call_pairs.append((call, ref))
    if callee_key is None:
        return None

    is_method, callee_name = callee_key
    callee_qualname = (
        f"{owner_qualname}.{callee_name}"
        if is_method and owner_qualname is not None
        else callee_name
    )
    try:
        _, callee_enclosure, callee_fn = TypeTestDispatchProof.locate_function(
            snapshot,
            SourceRewriteTarget(file_path=source_path, qualname=callee_qualname),
        )
    except ValueError:
        return None
    if callee_fn is function:
        return None
    callee_skip_first = callee_enclosure.class_receiver_symbol(snapshot) is not None
    callee_param_names = {
        _callee_param_name_for_arg(callee_fn, callee_skip_first, call, ref)
        for call, ref in call_pairs
    }
    if len(callee_param_names) != 1:
        return None
    (callee_param_name,) = callee_param_names
    if callee_param_name is None:
        return None
    try:
        _, callee_ann, callee_call_pos, callee_default = _locate_parameter(
            callee_fn, callee_param_name, skip_first_receiver=callee_skip_first
        )
    except ValueError:
        return None
    if callee_default is not None and not _is_none_const(callee_default):
        return None
    callee_inner = _strip_none_from_annotation(callee_ann)
    if callee_inner is None or ast.unparse(callee_inner) != ast.unparse(inner_type):
        return None
    callee_probe_lines = _collect_param_probe_lines(callee_fn, callee_param_name)
    if not callee_probe_lines:
        return None
    callee_branches = _prove_pushed_branches(
        source_path,
        callee_enclosure,
        callee_fn,
        callee_param_name,
        callee_probe_lines[0],
    )
    origin_arg_locs = frozenset(
        (source_path, ref.lineno, ref.col_offset) for _, ref in call_pairs
    )
    return _ForwardedCalleeTarget(
        is_method=is_method,
        name=callee_name,
        param_name=callee_param_name,
        call_pos=callee_call_pos,
        enclosure=callee_enclosure,
        function=callee_fn,
        param_ann=callee_ann,
        default_expr=callee_default,
        branches=callee_branches,
        origin_arg_locs=origin_arg_locs,
    )


def _resolve_threaded_hierarchy(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
    param_name: str,
    inner_type: ast.expr,
    method_name: str,
    used_method_names: set[str],
    placement: _OverrideParamPlacement,
    forwarded_callee: _ForwardedCalleeTarget | None = None,
) -> _ResolvedThreadedHierarchy:
    """Resolve a standalone function or an overriding hierarchy (passive, `super()`-forwarding,
    and same-module multi-brancher overrides sharing one Held/Absent family)."""

    owner_symbol = enclosure.declaring_class_symbol(snapshot)
    if owner_symbol is None:
        return _ResolvedThreadedHierarchy(
            family_anchor_line=function.lineno,
            passive_overrides=(),
            branching_overrides=(),
            passthrough_super_args=frozenset(),
            reaching_symbols=frozenset(),
            owner_qualnames_by_file={},
        )

    index = snapshot.compact_class_index
    classes = index.classes_by_symbol
    if owner_symbol not in classes:
        raise NeedsInput(
            f"`{owner_symbol}` is not in the scanned class index",
            NeededInput.PROOF,
        )

    declared_syms: set[str] = {owner_symbol}
    queue = [owner_symbol]
    while queue:
        sym = queue.pop()
        for other_sym in (*index.ancestor_symbols(sym), *index.descendant_symbols(sym)):
            if other_sym in declared_syms:
                continue
            decl = classes.get(other_sym)
            if decl is not None and function.name in decl.member_binding_names:
                declared_syms.add(other_sym)
                queue.append(other_sym)

    is_async = isinstance(function, ast.AsyncFunctionDef)
    skip_first = enclosure.class_receiver_symbol(snapshot) is not None
    primary_inner_src = ast.unparse(inner_type)
    passive_overrides: list[_PassiveOverrideParamEdit] = []
    branching_overrides: list[_FamilyMethodSpec] = []
    passthrough_super_args: set[tuple[str, int, int]] = set()
    anchor_lines: list[int] = [function.lineno]
    qualnames_by_file: dict[str, set[str]] = {
        source_path: {classes[owner_symbol].qualname}
    }

    for sym in sorted(declared_syms):
        if sym == owner_symbol:
            continue
        decl = classes[sym]
        cmod = snapshot.parsed_module_for_source_path(decl.file_path)
        found = _locate_class_method(cmod, sym, function.name)
        if found is None:
            raise NeedsInput(
                f"`{decl.qualname}` also declares `{function.name}`; overriding hierarchy is not rewritten",
                NeededInput.PROOF,
            )
        cls_node, other_fn = found
        if isinstance(other_fn, ast.AsyncFunctionDef) != is_async:
            raise NeedsInput(
                f"`{decl.qualname}.{function.name}` mixes sync and async overrides",
                NeededInput.PROOF,
            )
        other_is_static = any(
            isinstance(dec, ast.Name) and dec.id == "staticmethod"
            for dec in other_fn.decorator_list
        )
        if other_is_static == skip_first:
            raise NeedsInput(
                f"`{decl.qualname}.{function.name}` mixes staticmethod and bound-method overrides",
                NeededInput.PROOF,
            )
        anns, defs = _locate_passive_override_param(
            other_fn,
            param_name,
            placement,
            skip_first_receiver=skip_first,
        )
        if _is_passive_override(other_fn, param_name):
            passive_overrides.append(
                _PassiveOverrideParamEdit(
                    file_path=decl.file_path,
                    param_annotations=anns,
                    default_exprs=defs,
                )
            )
        else:
            passthrough = _collect_super_passthrough_arg_nodes(
                other_fn, function.name, param_name, placement
            )
            forwarded_sibling_locs = (
                _matching_forwarded_arg_locs(
                    decl.file_path, other_fn, param_name, forwarded_callee
                )
                if forwarded_callee is not None and decl.file_path == source_path
                else None
            )
            if passthrough or forwarded_sibling_locs:
                passive_overrides.append(
                    _PassiveOverrideParamEdit(
                        file_path=decl.file_path,
                        param_annotations=anns,
                        default_exprs=defs,
                    )
                )
                for arg_node in passthrough:
                    passthrough_super_args.add(
                        (decl.file_path, arg_node.lineno, arg_node.col_offset)
                    )
                if forwarded_sibling_locs:
                    passthrough_super_args.update(forwarded_sibling_locs)
            elif decl.file_path == source_path:
                if anns:
                    other_inner = _strip_none_from_annotation(anns[0])
                    if other_inner is None or ast.unparse(other_inner) != primary_inner_src:
                        raise NeedsInput(
                            f"override `{decl.qualname}.{function.name}` parameter `{param_name}` inner type does not match `{primary_inner_src}`",
                            NeededInput.PROOF,
                        )
                probe_lines = _collect_param_probe_lines(other_fn, param_name)
                proved_specs: tuple[_FamilyMethodSpec, ...] = ()
                for other_probe_line in probe_lines:
                    try:
                        _, other_enclosure, located_fn = TypeTestDispatchProof.locate_function(
                            snapshot,
                            SourceRewriteTarget(
                                file_path=decl.file_path,
                                qualname=f"{decl.qualname}.{function.name}",
                            ),
                            test_line=other_probe_line,
                        )
                        other_branches = _prove_pushed_branches(
                            decl.file_path,
                            other_enclosure,
                            located_fn,
                            param_name,
                            other_probe_line,
                        )
                    except NeedsInput:
                        continue
                    override_method_name = (
                        f"{method_name}_for_{snake_case(decl.qualname.rsplit('.', 1)[-1])}"
                    )
                    proved_specs = _method_specs_for_branches(
                        file_path=decl.file_path,
                        function=located_fn,
                        enclosure=other_enclosure,
                        param_name=param_name,
                        param_annotations=anns,
                        default_exprs=defs,
                        base_method_name=override_method_name,
                        primary_docstring=None,
                        branches=other_branches,
                        used_method_names=used_method_names,
                    )
                    break
                if not proved_specs:
                    raise NeedsInput(
                        f"`{decl.qualname}` also uses `{param_name}` in `{function.name}`; "
                        "overriding hierarchy is not rewritten",
                        NeededInput.PROOF,
                    )
                branching_overrides.extend(proved_specs)
            else:
                raise NeedsInput(
                    f"`{decl.qualname}` also uses `{param_name}` in `{function.name}`; "
                    "overriding hierarchy is not rewritten",
                    NeededInput.PROOF,
                )
        qualnames_by_file.setdefault(decl.file_path, set()).add(decl.qualname)
        if decl.file_path == source_path:
            anchor_lines.append(cls_node.lineno)

    reaching_symbols = frozenset().union(
        *(frozenset((sym, *index.descendant_symbols(sym))) for sym in declared_syms)
    )
    return _ResolvedThreadedHierarchy(
        family_anchor_line=min(anchor_lines),
        passive_overrides=tuple(passive_overrides),
        branching_overrides=tuple(branching_overrides),
        passthrough_super_args=frozenset(passthrough_super_args),
        reaching_symbols=reaching_symbols,
        owner_qualnames_by_file={
            fp: frozenset(names) for fp, names in qualnames_by_file.items()
        },
    )


_IDENTITY_CALLBACK_CONSUMERS = frozenset(
    {"disconnect", "unsubscribe", "remove", "discard", "pop", "index", "count"}
)

_NON_LAMBDA_CALLBACK_KEYWORDS = frozenset({"initializer", "target"})
_INDIRECT_ARGS_KEYWORDS = frozenset({"initargs", "args", "kwargs"})
_PROCESS_BOUNDARY_METHODS = frozenset(
    {"submit", "apply", "apply_async", "map", "map_async", "starmap", "starmap_async"}
)
_PROCESS_BOUNDARY_MODULES = (
    "multiprocessing",
    "concurrent.futures",
    "threading",
    "pickle",
    "copyreg",
)


@dataclass(frozen=True)
class _CallbackAdapterArg:
    """A sync single-parameter function/method passed directly as a callback value,
    wrapped at the boundary with `lambda <p>: <ref>(<Family>.from_optional(<p>))`."""

    file_path: str
    ref_expr: ast.expr
    lambda_param: str
    has_default: bool

    def render(self, source: str, family_name: str) -> str:
        start, end = SourceTextGeometry(source).required_node_offsets(self.ref_expr)
        ref_src = source[start:end]
        param_spec = (
            f"{self.lambda_param}=None" if self.has_default else self.lambda_param
        )
        return f"lambda {param_spec}: {ref_src}({family_name}.from_optional({self.lambda_param}))"


def _is_functools_partial_call(
    bindings: ModuleBindingProof,
    mod: ParsedModule,
    call: ast.Call,
) -> bool:
    witness = bindings.reference_or_builtin_witness_at(mod, call.func, line=call.lineno)
    return witness is not None and witness.qualified_name == "functools.partial"


def _extract_partial_argument(
    partial_call: ast.Call,
    param_name: str,
    call_pos: int | None,
    partial_parent: ast.AST | None,
) -> ast.expr | None:
    """Extract the argument expression bound to `param_name` inside `functools.partial(fn, ...)`."""

    bound_args = partial_call.args[1:]
    if any(isinstance(arg, ast.Starred) for arg in bound_args) or any(
        kw.arg is None for kw in partial_call.keywords
    ):
        raise NeedsInput(
            f"line {partial_call.lineno} passes starred `*`/`**` arguments through `functools.partial`",
            NeededInput.PROOF,
        )
    if call_pos is not None and call_pos < len(bound_args):
        return bound_args[call_pos]
    for kw in partial_call.keywords:
        if kw.arg == param_name and isinstance(partial_parent, ast.Call | ast.keyword):
            return kw.value
    return None


def _single_param_callback_lambda_name(
    function: FunctionNode,
    param_name: str,
    skip_first_receiver: bool,
    ref_node: ast.expr,
    parent: ast.AST | None,
    grandparent: ast.AST | None,
    bindings: ModuleBindingProof,
    mod: ParsedModule,
) -> str | None:
    """Return a non-colliding lambda parameter name when `ref_node` is a sync
    single-parameter callback passed directly to an outer call (not a removal/
    identity consumer such as `.disconnect(...)` or a process/pickling boundary)."""

    if isinstance(function, ast.AsyncFunctionDef):
        return None
    if function.args.vararg is not None or function.args.kwarg is not None:
        return None
    all_pos = (*function.args.posonlyargs, *function.args.args)
    non_receiver = (
        *(all_pos[1:] if skip_first_receiver else all_pos),
        *function.args.kwonlyargs,
    )
    if len(non_receiver) != 1 or non_receiver[0].arg != param_name:
        return None
    outer_call: ast.Call | None = None
    if isinstance(parent, ast.Call) and ref_node in parent.args:
        outer_call = parent
    elif (
        isinstance(parent, ast.keyword)
        and parent.value is ref_node
        and isinstance(grandparent, ast.Call)
    ):
        if parent.arg in _NON_LAMBDA_CALLBACK_KEYWORDS:
            return None
        outer_call = grandparent
    if outer_call is None:
        return None
    if any(kw.arg in _INDIRECT_ARGS_KEYWORDS for kw in outer_call.keywords):
        return None
    match outer_call.func:
        case ast.Attribute(attr=attr) if (
            attr in _IDENTITY_CALLBACK_CONSUMERS or attr in _PROCESS_BOUNDARY_METHODS
        ):
            return None
    outer_witness = bindings.reference_or_builtin_witness_at(
        mod, outer_call.func, line=outer_call.lineno
    )
    if outer_witness is not None and any(
        outer_witness.qualified_name == prefix
        or outer_witness.qualified_name.startswith(f"{prefix}.")
        for prefix in _PROCESS_BOUNDARY_MODULES
    ):
        return None
    used_names = {
        node.id for node in ast.walk(ref_node) if isinstance(node, ast.Name)
    }
    for candidate in (param_name, f"_{param_name}", "_value"):
        if candidate not in used_names:
            return candidate
    return "_callback_value"


_CLOSED_METHOD_DECORATORS: frozenset[str] = frozenset(
    {"staticmethod", "classmethod", "abstractmethod", "override"}
)

_JIT_DECORATOR_NAMES: frozenset[str] = frozenset(
    {"njit", "jit", "cfunc", "vectorize", "guvectorize"}
)


def _has_jit_decorator(function: FunctionNode) -> bool:
    for dec in function.decorator_list:
        expr = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(expr, ast.Name) and expr.id in _JIT_DECORATOR_NAMES:
            return True
        if isinstance(expr, ast.Attribute) and expr.attr in _JIT_DECORATOR_NAMES:
            return True
    return False


def _is_unshadowed_in_enclosing_function(
    node: ast.Name,
    target_name: str,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    """True when `node` sits inside at least one enclosing function/lambda scope and
    none of its enclosing scopes locally shadows `target_name`."""

    in_function = False
    cursor: ast.AST | None = parents.get(node)
    while cursor is not None:
        match cursor:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                in_function = True
                params = {
                    arg.arg for arg in ast.walk(cursor.args) if isinstance(arg, ast.arg)
                }
                if target_name in params:
                    return False
                bound = set(body_bound_names(cursor.body))
                if target_name in bound:
                    has_global = any(
                        isinstance(stmt, ast.Global) and target_name in stmt.names
                        for stmt in cursor.body
                    )
                    if not has_global:
                        return False
            case ast.Lambda():
                in_function = True
                params = {
                    arg.arg for arg in ast.walk(cursor.args) if isinstance(arg, ast.arg)
                }
                if target_name in params:
                    return False
            case (
                ast.ListComp(generators=gens)
                | ast.SetComp(generators=gens)
                | ast.DictComp(generators=gens)
                | ast.GeneratorExp(generators=gens)
            ):
                for gen in gens:
                    for target_node in ast.walk(gen.target):
                        if (
                            isinstance(target_node, ast.Name)
                            and isinstance(target_node.ctx, ast.Store)
                            and target_node.id == target_name
                        ):
                            return False
            case ast.Module():
                break
        cursor = parents.get(cursor)
    return in_function


def _collect_closed_call_args(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
    param_name: str,
    call_pos: int | None,
    has_default: bool,
    hierarchy: _ResolvedThreadedHierarchy,
) -> tuple[tuple[_RewrittenCallArg, ...], tuple[_CallbackAdapterArg, ...]]:
    """Prove every reference to `function` across the scanned repo is a direct call,
    a closed `functools.partial(...)` binding, or a wrappable sync callback, and
    collect every call argument and callback adapter to rewrite."""

    is_private = function.name.startswith("_")
    bindings = snapshot.module_binding_proof
    source_module = snapshot.parsed_module_for_source_path(source_path)
    raw_args: list[tuple[str, ast.expr]] = []
    callback_adapters: list[_CallbackAdapterArg] = []
    owner_symbol = enclosure.declaring_class_symbol(snapshot)

    if owner_symbol is None:
        if enclosure.enclosing_function_chain():
            raise NeedsInput(
                f"`{function.name}` is nested inside another function; cannot prove closed callers",
                NeededInput.PROOF,
            )
        if function.decorator_list:
            raise NeedsInput(
                f"`{function.name}` is decorated; indirect callers through its decorator are not closed",
                NeededInput.PROOF,
            )
        if _module_exports_name(source_module.module, function.name):
            raise NeedsInput(
                f"`{function.name}` is listed in `__all__`; callers are not closed",
                NeededInput.PROOF,
            )
        target_symbol = f"{source_module.module_name}.{function.name}"
        proven_call_sites = 0
        for mod in snapshot.parsed_modules:
            if function.name not in mod.source:
                continue
            node_index = mod.fact(ModuleNodeIndex)
            candidates: tuple[ast.Name | ast.Attribute, ...] = (
                *(
                    name_node
                    for name_node in node_index.names_by_id.get(function.name, ())
                    if isinstance(name_node.ctx, ast.Load)
                ),
                *node_index.attributes_by_attr.get(function.name, ()),
            )
            for node in candidates:
                witness = bindings.reference_or_builtin_witness_at(
                    mod, node, line=node.lineno
                )
                if (
                    witness is None
                    and mod.file_path == source_path
                    and isinstance(node, ast.Name)
                    and node.lineno < function.lineno
                    and _is_unshadowed_in_enclosing_function(
                        node, function.name, node_index.parents
                    )
                ):
                    module_end_line = (
                        (mod.module.body[-1].end_lineno or function.lineno) + 1
                        if mod.module.body
                        else function.lineno + 1
                    )
                    witness = bindings.reference_or_builtin_witness_at(
                        mod, node, line=module_end_line
                    )
                if witness is None or witness.qualified_name != target_symbol:
                    continue
                parent = node_index.parents.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    if (
                        isinstance(parent, ast.Call)
                        and parent.args
                        and parent.args[0] is node
                        and _is_functools_partial_call(bindings, mod, parent)
                    ):
                        partial_arg = _extract_partial_argument(
                            parent,
                            param_name,
                            call_pos,
                            node_index.parents.get(parent),
                        )
                        if partial_arg is not None:
                            proven_call_sites += 1
                            raw_args.append((mod.file_path, partial_arg))
                            continue
                    grandparent = (
                        node_index.parents.get(parent) if parent is not None else None
                    )
                    lambda_param = _single_param_callback_lambda_name(
                        function, param_name, False, node, parent, grandparent, bindings, mod
                    )
                    if lambda_param is not None:
                        proven_call_sites += 1
                        callback_adapters.append(
                            _CallbackAdapterArg(
                                mod.file_path, node, lambda_param, has_default
                            )
                        )
                        continue
                    raise NeedsInput(
                        f"{mod.file_path}:{node.lineno} references `{function.name}` as a value; callers are not closed",
                        NeededInput.PROOF,
                    )
                proven_call_sites += 1
                arg_expr = _extract_call_argument(
                    parent, param_name, call_pos, has_default
                )
                if arg_expr is not None:
                    if (
                        mod.file_path,
                        arg_expr.lineno,
                        arg_expr.col_offset,
                    ) in hierarchy.passthrough_super_args:
                        continue
                    raw_args.append((mod.file_path, arg_expr))
        if proven_call_sites == 0 or (
            not is_private and not raw_args and not callback_adapters
        ):
            raise NeedsInput(
                f"function `{function.name}` has no scanned callers; cannot prove callers are closed",
                NeededInput.PROOF,
            )
        return _classify_call_args_batched(snapshot, raw_args), tuple(callback_adapters)

    if any(
        not (
            (isinstance(dec, ast.Name) and dec.id in _CLOSED_METHOD_DECORATORS)
            or (isinstance(dec, ast.Attribute) and dec.attr in _CLOSED_METHOD_DECORATORS)
        )
        for dec in function.decorator_list
    ):
        raise NeedsInput(
            f"`{owner_symbol}.{function.name}` carries a decorator whose indirect callers are not closed",
            NeededInput.PROOF,
        )

    index = snapshot.compact_class_index
    classes = index.classes_by_symbol
    reaching_symbols = hierarchy.reaching_symbols
    owner_qualname = classes[owner_symbol].qualname
    reaching_files = frozenset(
        (
            source_path,
            *(
                classes[sym].file_path
                for sym in reaching_symbols
                if sym in classes
            ),
        )
    )

    # Pass 1: collect definite hits and defer receiver-type queries for one batched mypy call.
    definite_hits: list[tuple[ParsedModule, ast.Attribute, ast.Call | None]] = []
    deferred_checks: list[tuple[ParsedModule, ast.Attribute, ast.Call | None, ReceiverSpan]] = []
    for mod in snapshot.parsed_modules:
        if function.name not in mod.source:
            continue
        node_index = mod.fact(ModuleNodeIndex)
        attr_nodes = node_index.attributes_by_attr.get(function.name, ())
        if not attr_nodes:
            continue
        reaching_class_ranges: list[tuple[int, int]] = []
        if mod.file_path in reaching_files:
            for _cls_idx, cls_node in mod.syntax_index.indexed_nodes_of_type(
                ast.ClassDef
            ):
                sym = f"{mod.module_name}.{cls_node.name}"
                if sym in reaching_symbols:
                    reaching_class_ranges.append(
                        (cls_node.lineno, cls_node.end_lineno or cls_node.lineno)
                    )
        local_owner_qualnames = hierarchy.owner_qualnames_by_file.get(
            mod.file_path, frozenset()
        )

        for node in attr_nodes:
            parent = node_index.parents.get(node)
            parent_call = (
                parent if isinstance(parent, ast.Call) and parent.func is node else None
            )
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in ("self", "cls")
                or (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "super"
                )
            ):
                if any(lo <= node.lineno <= hi for lo, hi in reaching_class_ranges):
                    definite_hits.append((mod, node, parent_call))
                    continue
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in local_owner_qualnames
            ):
                definite_hits.append((mod, node, parent_call))
                continue
            witness = bindings.reference_or_builtin_witness_at(
                mod, node.value, line=node.lineno
            )
            if witness is not None and witness.qualified_name in reaching_symbols:
                definite_hits.append((mod, node, parent_call))
                continue
            deferred_checks.append(
                (
                    mod,
                    node,
                    parent_call,
                    ReceiverSpan.of(mod.file_path, node.value),
                )
            )

    def _partial_call_for_ref(
        mod: ParsedModule, node: ast.Attribute, parent: ast.AST | None
    ) -> ast.Call | None:
        if not isinstance(parent, ast.Call):
            return None
        if not parent.args or parent.args[0] is not node:
            return None
        if not _is_functools_partial_call(bindings, mod, parent):
            return None
        return parent

    # Fast fail on definite non-call value references before querying mypy.
    for mod, node, parent_call in definite_hits:
        if parent_call is not None:
            continue
        node_index = mod.fact(ModuleNodeIndex)
        parent = node_index.parents.get(node)
        partial_call = _partial_call_for_ref(mod, node, parent)
        if partial_call is not None:
            if (
                _extract_partial_argument(
                    partial_call, param_name, call_pos, node_index.parents.get(partial_call)
                )
                is not None
            ):
                continue
        grandparent = node_index.parents.get(parent) if parent is not None else None
        if (
            _single_param_callback_lambda_name(
                function, param_name, True, node, parent, grandparent, bindings, mod
            )
            is not None
        ):
            continue
        raise NeedsInput(
            f"{mod.file_path}:{node.lineno} references `.{function.name}` as a value; callers are not closed",
            NeededInput.PROOF,
        )

    receiver_proof = MethodOwnerReceiverProof(
        snapshot.compact_class_index,
        snapshot.declared_receiver_typing,
        reaching_symbols,
    )
    unresolved_checks: list[
        tuple[ParsedModule, ast.Attribute, ast.Call | None, ReceiverSpan]
    ] = []
    for item in deferred_checks:
        mod, node, _parent_call, _span = item
        if (
            receiver_proof.declared_verdict(
                mod, node.value, method_name=function.name
            )
            is False
        ):
            continue
        unresolved_checks.append(item)

    inferred_receivers = (
        snapshot.type_checker.receiver_types(
            tuple(dict.fromkeys(span for _, _, _, span in unresolved_checks))
        )
        if unresolved_checks
        else {}
    )
    all_hits = list(definite_hits)
    for mod, node, parent_call, span in unresolved_checks:
        if receiver_proof.reaches(
            inferred_receivers.get(span),
            mod,
            node.value,
            method_name=function.name,
            line=node.lineno,
        ):
            all_hits.append((mod, node, parent_call))

    for mod, node, parent_call in all_hits:
        file_path = mod.file_path
        if parent_call is None:
            node_index = mod.fact(ModuleNodeIndex)
            parent = node_index.parents.get(node)
            partial_call = _partial_call_for_ref(mod, node, parent)
            if partial_call is not None:
                partial_arg = _extract_partial_argument(
                    partial_call,
                    param_name,
                    call_pos,
                    node_index.parents.get(partial_call),
                )
                if partial_arg is not None:
                    raw_args.append((file_path, partial_arg))
                    continue
            grandparent = (
                node_index.parents.get(parent) if parent is not None else None
            )
            lambda_param = _single_param_callback_lambda_name(
                function, param_name, True, node, parent, grandparent, bindings, mod
            )
            if lambda_param is not None:
                callback_adapters.append(
                    _CallbackAdapterArg(file_path, node, lambda_param, has_default)
                )
                continue
            raise NeedsInput(
                f"{file_path}:{node.lineno} references `.{function.name}` as a value; callers are not closed",
                NeededInput.PROOF,
            )
        arg_expr = _extract_call_argument(
            parent_call, param_name, call_pos, has_default
        )
        if arg_expr is not None:
            if (
                file_path,
                arg_expr.lineno,
                arg_expr.col_offset,
            ) in hierarchy.passthrough_super_args:
                continue
            raw_args.append((file_path, arg_expr))

    if not all_hits or (not is_private and not raw_args and not callback_adapters):
        raise NeedsInput(
            f"method `{owner_qualname}.{function.name}` has no scanned callers; cannot prove callers are closed",
            NeededInput.PROOF,
        )
    return _classify_call_args_batched(snapshot, raw_args), tuple(callback_adapters)


_PLACEHOLDER_PRESENCE_DOCSTRING_RE = re.compile(
    r"^Presence family for .+ in .+\.?$", re.IGNORECASE
)


def _existing_shared_presence_hint(snapshot: CodemodSourceSnapshot) -> str:
    """Return a short hint naming an existing `OptionalPresence` family in the repo, if any."""

    for indexed in snapshot.compact_class_index.classes_by_symbol.values():
        if indexed.qualname.rsplit(".", 1)[-1] == "OptionalPresence":
            return f" (existing `{indexed.qualname}` at `{indexed.file_path}:{indexed.line}`)"
    return ""


@dataclass(frozen=True)
class ThreadedAbsenceProof:
    """A threaded `T | None` parameter proved safe to replace with a Held/Absent family."""

    source_path: str
    function: FunctionNode
    param_arg: ast.arg
    param_annotation: ast.expr
    inner_type: ast.expr
    site: ThreadedAbsenceBranchSite
    family_name: str
    family_docstring: str
    method_specs: tuple[_FamilyMethodSpec, ...]
    call_args: tuple[_RewrittenCallArg, ...]
    callback_adapters: tuple[_CallbackAdapterArg, ...]
    passive_overrides: tuple[_PassiveOverrideParamEdit, ...]
    insert_before_stmt: ast.stmt

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        parameter_name: str,
        probe_line: int,
        family_name: str,
        family_docstring: str,
        method_name: str,
        method_docstring: str | None = None,
    ) -> ThreadedAbsenceProof:
        for label, ident in (("family_name", family_name), ("method_name", method_name)):
            if (
                not ident.isidentifier()
                or keyword_module.iskeyword(ident)
                or (ident.startswith("__") and ident.endswith("__"))
            ):
                raise NeedsInput(
                    f"`{ident}` is not a valid non-dunder {label}",
                    NeededInput.OWNER_PICK,
                )
            if has_numbered_declaration_suffix(ident):
                raise NeedsInput(
                    f"`{ident}` uses a numbered suffix for `{label}`; choose a domain "
                    "concept name or reuse an existing presence family",
                    NeededInput.OWNER_PICK,
                )
        if _PLACEHOLDER_PRESENCE_DOCSTRING_RE.match(family_docstring.strip()):
            raise NeedsInput(
                f"placeholder docstring `{family_docstring.strip()}` restates the parameter; "
                "state the domain concept this family models",
                NeededInput.OWNER_PICK,
            )
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(
            snapshot, target, test_line=probe_line
        )
        if function.name.startswith("__") and function.name.endswith("__"):
            raise NeedsInput(
                f"`{function.name}` is a dunder method whose signature is fixed by Python",
                NeededInput.PROOF,
            )
        if _has_jit_decorator(function):
            raise NeedsInput(
                f"`{function.name}` is a JIT-compiled kernel (`@njit`/`@jit`) that cannot accept a Presence family",
                NeededInput.SOURCE_CHANGE,
            )
        skip_first = enclosure.class_receiver_symbol(snapshot) is not None
        param_arg, param_ann, call_pos, default_expr = _locate_parameter(
            function, parameter_name, skip_first_receiver=skip_first
        )
        if default_expr is not None and not _is_none_const(default_expr):
            raise NeedsInput(
                f"parameter `{parameter_name}` has non-None default `{ast.unparse(default_expr)}`",
                NeededInput.SOURCE_CHANGE,
            )
        inner_type = _strip_none_from_annotation(param_ann)
        if inner_type is None:
            raise NeedsInput(
                f"annotation `{ast.unparse(param_ann)}` on `{parameter_name}` is not a `T | None` union",
                NeededInput.PROOF,
            )

        used_method_names: set[str] = {"from_optional"}
        forwarded_callee: _ForwardedCalleeTarget | None = None
        if find_threaded_absence_site(function, parameter_name, probe_line) is None:
            forwarded_callee = _resolve_forwarded_probing_callee(
                snapshot,
                source_path,
                enclosure,
                function,
                parameter_name,
                inner_type,
            )

        if forwarded_callee is not None:
            primary_specs = _method_specs_for_branches(
                file_path=source_path,
                function=forwarded_callee.function,
                enclosure=forwarded_callee.enclosure,
                param_name=forwarded_callee.param_name,
                param_annotations=(forwarded_callee.param_ann,),
                default_exprs=forwarded_callee.default_exprs(),
                base_method_name=method_name,
                primary_docstring=method_docstring,
                branches=forwarded_callee.branches,
                used_method_names=used_method_names,
            )
        else:
            primary_branches = _prove_pushed_branches(
                source_path,
                enclosure,
                function,
                parameter_name,
                probe_line,
            )
            primary_specs = _method_specs_for_branches(
                file_path=source_path,
                function=function,
                enclosure=enclosure,
                param_name=parameter_name,
                param_annotations=(param_ann,),
                default_exprs=(default_expr,) if default_expr is not None else (),
                base_method_name=method_name,
                primary_docstring=method_docstring,
                branches=primary_branches,
                used_method_names=used_method_names,
            )
        site = primary_specs[0].site

        source_module = snapshot.parsed_module_for_source_path(source_path)
        existing_top = _module_top_level_bound_names(source_module.module)
        new_family_names = (
            family_name,
            f"Absent{family_name}",
            f"Held{family_name}",
        )
        for new_name in new_family_names:
            if new_name in existing_top:
                raise NeedsInput(
                    f"`{new_name}` is already bound in {source_path}",
                    NeededInput.OWNER_PICK,
                )

        placement: _OverrideParamPlacement = (
            _KeywordOnlyPlacement()
            if call_pos is None
            else _PositionalPlacement(call_pos)
        )
        hierarchy = _resolve_threaded_hierarchy(
            snapshot,
            source_path,
            enclosure,
            function,
            parameter_name,
            inner_type,
            method_name,
            used_method_names,
            placement,
            forwarded_callee=forwarded_callee,
        )

        if forwarded_callee is not None:
            callee_placement = forwarded_callee.override_placement()
            raw_callee_hierarchy = _resolve_threaded_hierarchy(
                snapshot,
                source_path,
                forwarded_callee.enclosure,
                forwarded_callee.function,
                forwarded_callee.param_name,
                inner_type,
                method_name,
                used_method_names,
                callee_placement,
            )
            all_forwarded_locs = (
                forwarded_callee.origin_arg_locs | hierarchy.passthrough_super_args
            )
            callee_hierarchy = _ResolvedThreadedHierarchy(
                family_anchor_line=raw_callee_hierarchy.family_anchor_line,
                passive_overrides=raw_callee_hierarchy.passive_overrides,
                branching_overrides=raw_callee_hierarchy.branching_overrides,
                passthrough_super_args=(
                    raw_callee_hierarchy.passthrough_super_args | all_forwarded_locs
                ),
                reaching_symbols=raw_callee_hierarchy.reaching_symbols,
                owner_qualnames_by_file=raw_callee_hierarchy.owner_qualnames_by_file,
            )
            anchor_line = min(
                hierarchy.family_anchor_line, callee_hierarchy.family_anchor_line
            )
            origin_passive = _PassiveOverrideParamEdit(
                file_path=source_path,
                param_annotations=(param_ann,),
                default_exprs=(default_expr,) if default_expr is not None else (),
            )
            all_passive_overrides = (
                origin_passive,
                *hierarchy.passive_overrides,
                *callee_hierarchy.passive_overrides,
            )
            all_branching_overrides = (
                *hierarchy.branching_overrides,
                *callee_hierarchy.branching_overrides,
            )
            origin_call_args, origin_callbacks = _collect_closed_call_args(
                snapshot,
                source_path,
                enclosure,
                function,
                parameter_name,
                call_pos,
                default_expr is not None,
                hierarchy,
            )
            callee_call_args, callee_callbacks = _collect_closed_call_args(
                snapshot,
                source_path,
                forwarded_callee.enclosure,
                forwarded_callee.function,
                forwarded_callee.param_name,
                forwarded_callee.call_pos,
                forwarded_callee.has_default(),
                callee_hierarchy,
            )
            seen_arg_keys: set[tuple[str, int, int]] = set()
            merged_call_args: list[_RewrittenCallArg] = []
            for item in (*origin_call_args, *callee_call_args):
                key = (item.file_path, item.arg_expr.lineno, item.arg_expr.col_offset)
                if key not in seen_arg_keys:
                    seen_arg_keys.add(key)
                    merged_call_args.append(item)
            call_args = tuple(merged_call_args)
            seen_cb_keys: set[tuple[str, int, int]] = set()
            merged_callbacks: list[_CallbackAdapterArg] = []
            for cb in (*origin_callbacks, *callee_callbacks):
                key = (cb.file_path, cb.ref_expr.lineno, cb.ref_expr.col_offset)
                if key not in seen_cb_keys:
                    seen_cb_keys.add(key)
                    merged_callbacks.append(cb)
            callback_adapters = tuple(merged_callbacks)
        else:
            anchor_line = hierarchy.family_anchor_line
            all_passive_overrides = hierarchy.passive_overrides
            all_branching_overrides = hierarchy.branching_overrides
            call_args, callback_adapters = _collect_closed_call_args(
                snapshot,
                source_path,
                enclosure,
                function,
                parameter_name,
                call_pos,
                default_expr is not None,
                hierarchy,
            )

        all_callers_always_held = bool(call_args) and all(
            item.wrapping.is_always_held for item in call_args
        )
        if all_callers_always_held and not callback_adapters and default_expr is None:
            raise NeedsInput(
                f"every caller of `{function.name}` passes a non-None value for "
                f"`{parameter_name}`; narrow `{parameter_name}` to non-optional and delete "
                "the dead `is None` branch instead of minting an `Absent`/`Held` family",
                NeededInput.SOURCE_CHANGE,
            )
        single_branch = (
            forwarded_callee is None
            and len(primary_specs) == 1
            and not all_passive_overrides
            and not all_branching_overrides
        )
        all_callers_local = (
            not callback_adapters
            and all(item.file_path == source_path for item in call_args)
        )
        if single_branch and (
            len(call_args) + len(callback_adapters) <= 1
            or (all_callers_local and len(call_args) <= 2)
        ):
            presence_hint = _existing_shared_presence_hint(snapshot)
            raise NeedsInput(
                f"`{function.name}` is a single-probe function with at most "
                f"{len(call_args) + len(callback_adapters)} local call site(s) on "
                f"`{parameter_name}` — minting a 3-class `Absent`/`Held` family would "
                "violate Pattern 84 (`single_site_family`); split into two non-optional "
                f"entrypoints, narrow `{parameter_name}`, or declare the default on the "
                f"owning request/config class{presence_hint} instead",
                NeededInput.SOURCE_CHANGE,
            )
        for spec in (*primary_specs, *all_branching_overrides):
            if len(spec.captured_args) > MAX_DISPATCH_CAPTURED_ARGS:
                names_text = ", ".join(arg.param_name for arg in spec.captured_args)
                raise NeedsInput(
                    f"pushing `{spec.function.name}` onto `{family_name}` would synthesize a "
                    f"{len(spec.captured_args)}-parameter trampoline ({names_text}; limit "
                    f"{MAX_DISPATCH_CAPTURED_ARGS}); split the consumer or move the owning "
                    "state first",
                    NeededInput.SOURCE_CHANGE,
                )
        needs_from_optional = (
            any(item.wrapping.uses_from_optional for item in call_args)
            or bool(callback_adapters)
        )
        has_static_caller = any(
            not item.wrapping.uses_from_optional for item in call_args
        )
        if single_branch and needs_from_optional and not has_static_caller:
            presence_hint = _existing_shared_presence_hint(snapshot)
            raise NeedsInput(
                f"every caller of `{function.name}` passes a dynamic `T | None` for "
                f"`{parameter_name}` requiring `from_optional`, so minting a per-site "
                "3-class `*Presence` family only relocates `is None` without removing "
                "any absence test (AGENT-6); type the upstream producer or reuse "
                f"`OptionalPresence[T]`{presence_hint} instead",
                NeededInput.SOURCE_CHANGE,
            )

        insert_before = _top_level_enclosing_stmt(source_module.module, anchor_line)
        if insert_before is None:
            raise NeedsInput(
                f"cannot locate top-level declaration enclosing `{function.name}`",
                NeededInput.PROOF,
            )

        # Verify cross-module imports for external callers and passive overrides are cycle-free.
        import_graph = snapshot.module_import_graph
        external_imports_needed: list[tuple[str, tuple[str, ...]]] = [
            (item.file_path, item.wrapping.needed_symbols(family_name))
            for item in call_args
            if item.file_path != source_path
        ]
        external_imports_needed.extend(
            (adapter.file_path, (family_name,))
            for adapter in callback_adapters
            if adapter.file_path != source_path
        )
        external_imports_needed.extend(
            (override.file_path, override.needed_family_names(family_name))
            for override in all_passive_overrides
            if override.file_path != source_path
        )
        for ext_file, sym_names in external_imports_needed:
            ext_mod = snapshot.parsed_module_for_source_path(ext_file)
            ext_bound = _module_top_level_bound_names(ext_mod.module)
            for sym_name in sym_names:
                if sym_name in ext_bound:
                    raise NeedsInput(
                        f"`{sym_name}` is already bound in {ext_file}",
                        NeededInput.OWNER_PICK,
                    )
                try:
                    import_graph.required_import_source(
                        importing_file_path=ext_file,
                        imported_file_path=source_path,
                        imported_name=sym_name,
                    )
                except ValueError as error:
                    raise NeedsInput(str(error), NeededInput.SOURCE_CHANGE) from error

        all_method_specs = (*primary_specs, *all_branching_overrides)
        spans_by_file: dict[str, list[tuple[int, int, str]]] = {}
        source_geom = SourceTextGeometry(snapshot.sources_by_file_path[source_path])
        for spec in all_method_specs:
            b_start, b_end = spec.site.replaced_offsets(source_geom)
            spans_by_file.setdefault(source_path, []).append(
                (b_start, b_end, f"absence branch in `{spec.function.name}`")
            )
            for ann in spec.param_annotations:
                a_start, a_end = source_geom.required_node_offsets(ann)
                spans_by_file[source_path].append(
                    (a_start, a_end, f"parameter annotation in `{spec.function.name}`")
                )
            for default_expr in spec.default_exprs:
                d_start, d_end = source_geom.required_node_offsets(default_expr)
                spans_by_file[source_path].append(
                    (d_start, d_end, f"parameter default in `{spec.function.name}`")
                )
        for item in call_args:
            caller_geom = SourceTextGeometry(snapshot.sources_by_file_path[item.file_path])
            c_start, c_end = caller_geom.required_node_offsets(item.arg_expr)
            spans_by_file.setdefault(item.file_path, []).append(
                (c_start, c_end, f"caller argument at line {item.arg_expr.lineno}")
            )
        for adapter in callback_adapters:
            caller_geom = SourceTextGeometry(snapshot.sources_by_file_path[adapter.file_path])
            r_start, r_end = caller_geom.required_node_offsets(adapter.ref_expr)
            spans_by_file.setdefault(adapter.file_path, []).append(
                (r_start, r_end, f"callback reference at line {adapter.ref_expr.lineno}")
            )
        for checked_file, file_spans in spans_by_file.items():
            ordered_spans = sorted(file_spans, key=lambda span: (span[0], span[1]))
            for prev_span, next_span in zip(ordered_spans, ordered_spans[1:]):
                if prev_span[1] > next_span[0]:
                    raise NeedsInput(
                        f"overlapping threaded-absence rewrite spans "
                        f"({prev_span[2]} and {next_span[2]}) in {checked_file}",
                        NeededInput.OPERATION,
                    )

        return cls(
            source_path=source_path,
            function=function,
            param_arg=param_arg,
            param_annotation=param_ann,
            inner_type=inner_type,
            site=site,
            family_name=family_name,
            family_docstring=family_docstring,
            method_specs=all_method_specs,
            call_args=call_args,
            callback_adapters=callback_adapters,
            passive_overrides=all_passive_overrides,
            insert_before_stmt=insert_before,
        )

    def rationale(self) -> str:
        return (
            f"Replace threaded optional parameter `{self.param_arg.arg}` in "
            f"`{self.function.name}` with `{self.family_name}` "
            f"(`Absent{self.family_name}` / `Held{self.family_name}`)."
        )

    def _render_family_classes(
        self,
        source_module: ParsedModule,
        source_module_future_ann: bool,
        rendered_specs: Sequence[tuple[_FamilyMethodSpec, ResolvedMethodAnnotations]],
    ) -> tuple[str, bool]:
        def format_annotation(ann_expr: ast.expr) -> str:
            rendered = ast.unparse(ann_expr)
            if source_module_future_ann:
                return rendered
            insertion_line = self.insert_before_stmt.lineno
            needs_quote = any(
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id not in builtins.__dict__
                and not _is_bound_before_line(
                    source_module.module, node.id, insertion_line
                )
                for node in ast.walk(ann_expr)
            )
            return repr(rendered) if needs_quote else rendered

        needs_abstractmethod = any(not spec.absent_is_noop for spec, _ in rendered_specs)
        needs_from_optional = (
            any(item.wrapping.uses_from_optional for item in self.call_args)
            or bool(self.callback_adapters)
        )

        base_lines = [
            f"class {self.family_name}(ABC):",
            f'    """{self.family_docstring}"""',
        ]
        for spec, resolved in rendered_specs:
            params = tuple(arg.param_name for arg in spec.captured_args)
            base_lines.append("")
            if spec.absent_is_noop:
                base_method = _render_method(
                    InstanceDispatchKind(),
                    spec.method_name,
                    params,
                    (ast.Pass(),),
                    is_async=spec.is_async,
                    docstring=spec.method_docstring,
                    param_annotations=resolved.param_map,
                    return_annotation=resolved.return_annotation,
                )
            else:
                base_lines.append("    @abstractmethod")
                base_method = _render_method(
                    InstanceDispatchKind(),
                    spec.method_name,
                    params,
                    (ast.Expr(value=ast.Constant(value=...)),),
                    is_async=spec.is_async,
                    docstring=spec.method_docstring,
                    param_annotations=resolved.param_map,
                    return_annotation=resolved.return_annotation,
                )
            for line in base_method.splitlines():
                base_lines.append(f"    {line}" if line else "")

        if needs_from_optional:
            orig_ann_src = format_annotation(self.param_annotation)
            ret_type = (
                self.family_name
                if source_module_future_ann
                else repr(self.family_name)
            )
            base_lines.extend(
                [
                    "",
                    "    @classmethod",
                    f"    def from_optional(cls, value: {orig_ann_src}) -> {ret_type}:",
                    f"        return Absent{self.family_name}() if value is None else Held{self.family_name}(value)",
                ]
            )

        absent_lines = [
            "",
            "",
            "@dataclass(frozen=True)",
            f"class Absent{self.family_name}({self.family_name}):",
            f'    """Absent `{self.family_name}` carrying no value."""',
        ]
        for spec, resolved in rendered_specs:
            if spec.absent_is_noop:
                continue
            params = tuple(arg.param_name for arg in spec.captured_args)
            absent_lines.append("")
            absent_method = _render_method(
                InstanceDispatchKind(),
                spec.method_name,
                params,
                spec.absent_body,
                is_async=spec.is_async,
                docstring=None,
                param_annotations=resolved.param_map,
                return_annotation=resolved.return_annotation,
            )
            for line in absent_method.splitlines():
                absent_lines.append(f"    {line}" if line else "")

        inner_type_src = format_annotation(self.inner_type)
        held_lines = [
            "",
            "",
            "@dataclass(frozen=True)",
            f"class Held{self.family_name}({self.family_name}):",
            f'    """Held `{self.family_name}` carrying its present value."""',
            "",
            f"    value: {inner_type_src}",
        ]
        for spec, resolved in rendered_specs:
            params = tuple(arg.param_name for arg in spec.captured_args)
            held_body = spec.held_body if spec.held_body else (ast.Pass(),)
            held_lines.append("")
            held_method = _render_method(
                InstanceDispatchKind(),
                spec.method_name,
                params,
                held_body,
                is_async=spec.is_async,
                docstring=None,
                param_annotations=resolved.param_map,
                return_annotation=resolved.return_annotation,
            )
            for line in held_method.splitlines():
                held_lines.append(f"    {line}" if line else "")

        return "\n".join((*base_lines, *absent_lines, *held_lines)) + "\n\n\n", needs_abstractmethod

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        source_module = snapshot.parsed_module_for_source_path(self.source_path)
        future_ann = _has_future_annotations(source_module.module)
        source_geometry = SourceTextGeometry(
            snapshot.sources_by_file_path[self.source_path]
        )
        rendered_specs = tuple(
            (
                spec,
                ResolvedMethodAnnotations.for_push(
                    snapshot,
                    source_module,
                    spec.probe_line,
                    spec.enclosure,
                    spec.function,
                    spec.outer_receiver_aliases,
                    spec.captured_args,
                    (),
                    propagates_function_return_type=spec.site.propagates_function_return_type,
                    is_void_method=spec.site.is_void_method,
                    insertion_line=self.insert_before_stmt.lineno,
                    rationale=rationale,
                ),
            )
            for spec in self.method_specs
        )
        family_block, needs_abstractmethod = self._render_family_classes(
            source_module,
            future_ann,
            rendered_specs,
        )

        # Build non-overlapping replacements in `source_path`.
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}

        first_anchor: ast.AST = (
            self.insert_before_stmt.decorator_list[0]
            if isinstance(
                self.insert_before_stmt,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            )
            and self.insert_before_stmt.decorator_list
            else self.insert_before_stmt
        )
        ins_start, _ = source_geometry.required_node_offsets(first_anchor)
        ins_line_start = source_geometry.source.rfind("\n", 0, ins_start) + 1
        replacements_by_file.setdefault(self.source_path, []).append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=ins_line_start,
                end_offset=ins_line_start,
                replacement_source=family_block,
            )
        )

        # Rewrite parameter annotation/default and absence branch for every branching method.
        for spec in self.method_specs:
            for ann in spec.param_annotations:
                ann_start, ann_end = source_geometry.required_node_offsets(ann)
                replacements_by_file[self.source_path].append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=ann_start,
                        end_offset=ann_end,
                        replacement_source=self.family_name,
                    )
                )
            for default_expr in spec.default_exprs:
                def_start, def_end = source_geometry.required_node_offsets(default_expr)
                replacements_by_file[self.source_path].append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=def_start,
                        end_offset=def_end,
                        replacement_source=f"Absent{self.family_name}()",
                    )
                )
            call_args_str = ", ".join(arg.call_expr for arg in spec.captured_args)
            raw_call = f"{spec.param_name}.{spec.method_name}({call_args_str})"
            call_expr = f"await {raw_call}" if spec.is_async else raw_call
            rep_start, rep_end = spec.site.replaced_offsets(source_geometry)
            line_start = source_geometry.source.rfind("\n", 0, rep_start) + 1
            line_indent = source_geometry.source[line_start:rep_start]
            if not line_indent.isspace():
                line_indent = ""
            replacements_by_file[self.source_path].append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=rep_start,
                    end_offset=rep_end,
                    replacement_source=spec.site.render_call_replacement(
                        call_expr, line_indent
                    ),
                )
            )

        # Rewrite every caller's argument expression and collect cross-module imports.
        needed_caller_imports: dict[tuple[str, str], ModuleImportMutation] = {}
        import_graph = snapshot.module_import_graph
        for item in self.call_args:
            caller_source = snapshot.sources_by_file_path[item.file_path]
            caller_geom = SourceTextGeometry(caller_source)
            a_start, a_end = caller_geom.required_node_offsets(item.arg_expr)
            replacements_by_file.setdefault(item.file_path, []).append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=a_start,
                    end_offset=a_end,
                    replacement_source=item.wrapping.render(
                        caller_source, self.family_name
                    ),
                )
            )
            if item.file_path != self.source_path:
                for sym_name in item.wrapping.needed_symbols(self.family_name):
                    key = (item.file_path, sym_name)
                    if key not in needed_caller_imports:
                        needed_caller_imports[key] = ModuleImportMutation.from_source(
                            file_path=item.file_path,
                            import_source=import_graph.required_import_source(
                                importing_file_path=item.file_path,
                                imported_file_path=self.source_path,
                                imported_name=sym_name,
                            ),
                            rationale=rationale,
                        )
        for adapter in self.callback_adapters:
            caller_source = snapshot.sources_by_file_path[adapter.file_path]
            caller_geom = SourceTextGeometry(caller_source)
            r_start, r_end = caller_geom.required_node_offsets(adapter.ref_expr)
            replacements_by_file.setdefault(adapter.file_path, []).append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=r_start,
                    end_offset=r_end,
                    replacement_source=adapter.render(caller_source, self.family_name),
                )
            )
            if adapter.file_path != self.source_path:
                key = (adapter.file_path, self.family_name)
                if key not in needed_caller_imports:
                    needed_caller_imports[key] = ModuleImportMutation.from_source(
                        file_path=adapter.file_path,
                        import_source=import_graph.required_import_source(
                            importing_file_path=adapter.file_path,
                            imported_file_path=self.source_path,
                            imported_name=self.family_name,
                        ),
                        rationale=rationale,
                    )

        # Rewrite parameter annotations/defaults on passive overrides (stub/unused/del-only).
        for override in self.passive_overrides:
            ov_geom = SourceTextGeometry(snapshot.sources_by_file_path[override.file_path])
            replacements_by_file.setdefault(override.file_path, []).extend(
                override.span_replacements(ov_geom, self.family_name)
            )
            if override.file_path != self.source_path:
                for sym_name in override.needed_family_names(self.family_name):
                    key = (override.file_path, sym_name)
                    if key not in needed_caller_imports:
                        needed_caller_imports[key] = ModuleImportMutation.from_source(
                            file_path=override.file_path,
                            import_source=import_graph.required_import_source(
                                importing_file_path=override.file_path,
                                imported_file_path=self.source_path,
                                imported_name=sym_name,
                            ),
                            rationale=rationale,
                        )

        all_edits: list[NominalSourceEdit] = []
        # Ensure `ABC`, `abstractmethod` (when needed), and `dataclass` are imported in `source_path`.
        bound_in_source = _module_top_level_bound_names(source_module.module)
        abc_needed = [
            name
            for name in (("ABC", "abstractmethod") if needs_abstractmethod else ("ABC",))
            if name not in bound_in_source
        ]
        if abc_needed:
            all_edits.append(
                ModuleImportMutation.from_source(
                    file_path=self.source_path,
                    import_source=f"from abc import {', '.join(abc_needed)}",
                    rationale=rationale,
                )
            )
        if "dataclass" not in bound_in_source:
            all_edits.append(
                ModuleImportMutation.from_source(
                    file_path=self.source_path,
                    import_source="from dataclasses import dataclass",
                    rationale=rationale,
                )
            )
        all_edits.extend(needed_caller_imports.values())
        for file_path, reps in replacements_by_file.items():
            geom = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            all_edits.append(
                geom.nominal_edit(
                    file_path=file_path,
                    replacements=tuple(
                        sorted(reps, key=lambda r: (r.start_offset, r.end_offset))
                    ),
                    rationale=rationale,
                )
            )
        return tuple(all_edits)


@dataclass(frozen=True, kw_only=True)
class ThreadedAbsenceToFamilyOperation(RepositorySourceReprovedOperation):
    """Replace a threaded `T | None` parameter with a `Held` / `Absent` nominal family."""

    parameter_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    probe_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    family_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    family_docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_docstring: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )

    def __post_init__(self) -> None:
        if self.probe_line < 1:
            raise ValueError("probe_line must be a positive line number")
        for label, value in (
            ("parameter_name", self.parameter_name),
            ("family_name", self.family_name),
            ("method_name", self.method_name),
        ):
            if not value.isidentifier() or keyword_module.iskeyword(value):
                raise ValueError(f"{label} must be a Python identifier")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = ThreadedAbsenceProof.proved(
            snapshot,
            self.target,
            self.parameter_name,
            self.probe_line,
            self.family_name,
            self.family_docstring,
            self.method_name,
            self.method_docstring,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class ThreadedAbsenceFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    ThreadedAbsenceFamilyConcept,
    ABC,
):
    """Turn a proved threaded-absence finding into an owner-picked Held/Absent family codemod."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "threaded-absence refactoring requires source context and finding evidence",
                (NeededInput.PROOF,),
            )
        if not isinstance(finding.metrics, ThreadedAbsenceMetrics):
            return self.rejected_evaluation(
                "threaded-absence finding is missing structured metrics",
                (NeededInput.PROOF,),
            )
        metrics = finding.metrics
        snapshot = context.execution_snapshot()
        primary = finding.evidence[0]
        target = SourceRewriteTarget(
            file_path=primary.file_path, qualname=primary.symbol
        )
        probe_line = metrics.probe_lines[0] if metrics.probe_lines else primary.line
        pick = metrics.picked_base
        if pick is None:
            try:
                probe_proof = ThreadedAbsenceProof.proved(
                    snapshot,
                    target,
                    metrics.parameter_name,
                    probe_line,
                    "__NraThreadedAbsenceFamily",
                    "Nominal held/absent family.",
                    "__nra_threaded_absence_method",
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            default_method_hint = (
                f" (defaults to `{probe_proof.function.name}` if `hoisted_name` is omitted)"
                if probe_proof.site.is_whole_function
                else "; also supply `hoisted_name` for the method name"
            )
            return self.stopped_evaluation(
                NeedsInput(
                    f"threaded absence on `{metrics.parameter_name}` in `{metrics.function_symbol}` "
                    f"can become a held/absent family; supply `owner` `{metrics.function_symbol}` "
                    f"with `name` (family base class) and `judgement` (one-line docstring)"
                    f"{default_method_hint} in `--codemod-owner-picks`",
                    NeededInput.OWNER_PICK,
                )
            )
        family_name = pick.name
        family_docstring = pick.judgement
        method_name = pick.hoisted_name or primary.symbol.rsplit(".", 1)[-1]
        method_docstring = pick.hoisted_judgement
        try:
            proof = ThreadedAbsenceProof.proved(
                snapshot,
                target,
                metrics.parameter_name,
                probe_line,
                family_name,
                family_docstring,
                method_name,
                method_docstring,
            )
            operation = ThreadedAbsenceToFamilyOperation(
                target=target,
                parameter_name=metrics.parameter_name,
                probe_line=probe_line,
                family_name=family_name,
                family_docstring=family_docstring,
                method_name=method_name,
                method_docstring=method_docstring,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "AssigningThreadedSite",
    "PrefixGuardedAndThreadedSite",
    "PrefixGuardedOrThreadedSite",
    "ReturningThreadedSite",
    "TernaryThreadedSite",
    "ThreadedAbsenceBranchSite",
    "ThreadedAbsenceFindingRecipeSynthesizer",
    "ThreadedAbsenceProof",
    "ThreadedAbsenceToFamilyOperation",
    "VoidThreadedSite",
    "find_threaded_absence_site",
)
