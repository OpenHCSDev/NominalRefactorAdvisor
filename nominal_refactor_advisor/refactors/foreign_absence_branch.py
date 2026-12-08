"""Push absence-probing consumer branches onto the scanned class that owns the probed field.

When a consumer branches on `other.attr is None` / `other.attr is not None` and
`other` is an instance of a scanned concrete class, moving the branch onto that
class as a method eliminates the foreign absence probe without exporting a
derived boolean predicate back to callers.
"""

from __future__ import annotations

import ast
import copy
import keyword as keyword_module
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_field_decoders import (
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringPayloadValueCodec,
    PayloadRecordValueCodec,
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
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declared_receivers import (
    DeclaredClassObject,
    DeclaredInstance,
    DeclaredReceiverTyping,
)
from nominal_refactor_advisor.models import (
    ForeignAbsenceProbeMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.probe_owner import (
    InferredReceiverType,
    ProbeOwnerResolver,
    ReceiverSpan,
)
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.refactors.optional_ast_field import (
    OptionalAstFieldDecoderFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.local_dataflow import (
    FunctionNode,
    escaping_local_stores,
    names_stored_in,
)
from nominal_refactor_advisor.relocation_observations import (
    PURE_BUILTINS,
    _IdentityCompareOpProbe,
    effective_method_statements,
)
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    AnalysisDispatchSiteAdapter,
    CompOffsetsMixin,
    ComprehensionFlatteningRenderMixin,
    CapturedArgument,
    ClassDispatchKind,
    DispatchKind,
    DispatchSite,
    FunctionEnclosure,
    InstanceDispatchKind,
    ModuleEnclosure,
    NestedFunctionEnclosure,
    _expr_call,
    _expr_name_id,
    _is_none_const_expr,
    OuterReceiverAlias,
    ResolvedMethodAnnotations,
    TypeTestDispatchProof,
    _all_returns_proved_non_none,
    _always_terminates,
    _always_void_terminates,
    _analyze_arm_bodies,
    _body_without_docstring,
    _class_append_edits,
    _cross_module_imports_for_body,
    _definitely_assigns_in_block,
    _ends_with_continue_only,
    _expr_proved_non_none,
    _has_any_return,
    _has_break_or_continue,
    _has_loop_escape,
    _has_non_continue_loop_escape,
    _has_value_return,
    _is_definitely_bound_before,
    _is_dispatchable_match_subject,
    _is_not_none_guard_dumps,
    _is_pure_subject,
    _normalized_body_dumps,
    _outer_receiver_aliases,
    _reads_before_assign_in_block,
    _render_indented_statements,
    _render_method,
    _rewrite_bare_returns_for_assigning_targets,
    _rewrite_loop_continues_to_returns,
    _rewrite_subject_to_receiver,
    _statement_list_children,
    require_non_trampoline_dispatch,
    _trivial_pure_return,
)

NON_CONCRETE_OWNER_BASES = frozenset(
    (
        "typing.Protocol",
        "typing_extensions.Protocol",
        "typing.TypedDict",
        "typing_extensions.TypedDict",
    )
)


@dataclass(frozen=True)
class ParsedAbsenceProbe:
    """One `subject.attr is None` or `subject.attr is not None` comparison."""

    subject: ast.expr
    attr_name: str
    node: ast.Compare


def _node_covers_line(node: ast.AST, line: int) -> bool:
    start = getattr(node, "lineno", None)
    if start is None:
        return False
    end = getattr(node, "end_lineno", start) or start
    return start <= line <= end


def _is_pure_slice(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant():
            return True
        case ast.Name() | ast.Attribute():
            return _is_pure_subject(expr)
        case ast.Tuple(elts=elts):
            return all(_is_pure_slice(elt) for elt in elts)
    return False


def _is_pure_subscript(expr: ast.expr) -> bool:
    match expr:
        case ast.Subscript(value=value, slice=sl):
            return (
                _is_pure_subject(value) or _is_pure_subscript(value)
            ) and _is_pure_slice(sl)
        case ast.Attribute(value=value):
            return _is_pure_subscript(value)
    return False


def _subject_occurs_outside_probes(
    subject_dump: str,
    nodes: Sequence[ast.AST],
    excluded_probe_subject_ids: frozenset[int],
) -> bool:
    for root in nodes:
        for child in ast.walk(root):
            if (
                isinstance(child, ast.expr)
                and id(child) not in excluded_probe_subject_ids
                and ast.dump(child) == subject_dump
            ):
                return True
    return False


def _subject_allowed_for_branch(
    subject: ast.expr,
    probe_nodes: tuple[ast.Compare, ...],
    method_body: tuple[ast.stmt, ...],
    extra_exprs: Sequence[ast.expr] = (),
) -> bool:
    if _is_pure_subject(subject):
        return True
    if not _is_dispatchable_match_subject(subject):
        return False
    probe_subject_ids = frozenset(
        id(probe.left.value)
        for probe in probe_nodes
        if isinstance(probe.left, ast.Attribute)
    )
    subject_dump = ast.dump(subject)
    extra_roots: list[ast.AST] = [*method_body, *extra_exprs]
    if not _subject_occurs_outside_probes(subject_dump, extra_roots, probe_subject_ids):
        return len(probe_nodes) == 1
    if _is_pure_subscript(subject):
        subject_names = frozenset(
            child.id
            for child in ast.walk(subject)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        )
        if subject_names & names_stored_in(method_body):
            return False
        for stmt in method_body:
            for child in ast.walk(stmt):
                match child:
                    case ast.Subscript(value=ast.Name(id=nm), ctx=ast.Store() | ast.Del()) if (
                        nm in subject_names
                    ):
                        return False
        return True
    return False


def _parse_absence_probe(node: ast.AST) -> ParsedAbsenceProbe | None:
    match node:
        case ast.Compare(
            left=ast.Attribute(value=subject, attr=attr_name),
            ops=[ast.Is() | ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ) if _is_dispatchable_match_subject(subject) and not (
            isinstance(subject, ast.Name) and subject.id in ("self", "cls")
        ):
            return ParsedAbsenceProbe(subject=subject, attr_name=attr_name, node=node)
    return None


def _absence_probes_in(
    node: ast.AST, target_lines: frozenset[int]
) -> tuple[ParsedAbsenceProbe, ...]:
    found: list[ParsedAbsenceProbe] = []
    for child in ast.walk(node):
        if not any(_node_covers_line(child, line) for line in target_lines):
            continue
        parsed = _parse_absence_probe(child)
        if parsed is not None:
            found.append(parsed)
    return tuple(found)


def _leading_unconditional_probe(expr: ast.expr) -> ParsedAbsenceProbe | None:
    """The absence probe guaranteed to execute first when `expr` is evaluated, or None.

    A short-circuiting `if current is None or current.attr is None:` or
    `if guard and current.attr is not None:` does NOT unconditionally evaluate
    `current.attr` on entry, so pushing `current.method(...)` would dereference
    `current` before the short-circuit guard ran.
    """

    parsed = _parse_absence_probe(expr)
    if parsed is not None:
        return parsed
    match expr:
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return _leading_unconditional_probe(operand)
        case ast.BoolOp(values=[first, *_rest]):
            return _leading_unconditional_probe(first)
    return None


def _unconditional_absence_probes_in(
    test: ast.expr, target_lines: frozenset[int], subject_source: str | None = None
) -> tuple[ParsedAbsenceProbe, ...]:
    """Return probes on `target_lines` inside `test` only when `test` unconditionally
    evaluates a probe on that exact subject before any short-circuiting guard."""

    leading = _leading_unconditional_probe(test)
    if leading is None:
        return ()
    leading_dump = ast.dump(leading.subject)
    if subject_source is not None and ast.unparse(leading.subject) != subject_source:
        return ()
    probes = _absence_probes_in(test, target_lines)
    if subject_source is not None:
        probes = tuple(
            probe for probe in probes if ast.unparse(probe.subject) == subject_source
        )
    if not probes or any(ast.dump(probe.subject) != leading_dump for probe in probes):
        return ()
    return probes
def _is_bool_constant(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and isinstance(expr.value, bool)


def _is_zero_one_tuple_pair(first: ast.expr, second: ast.expr) -> bool:
    """Whether `(first, second)` returns `()` on one arm and `(x,)` on the other (ZERO_ONE_TUPLE)."""

    def _tuple_len(expr: ast.expr) -> int | None:
        return len(expr.elts) if isinstance(expr, ast.Tuple) else None

    return {_tuple_len(first), _tuple_len(second)} == {0, 1}


def _is_trivial_constant_expr(expr: ast.expr) -> bool:
    """Whether `expr` is a tiny literal safe to retain at a short-circuiting `IfExp` guard."""

    match expr:
        case ast.Constant():
            return True
        case ast.Tuple(elts=[]) | ast.List(elts=[]) | ast.Set(elts=[]) | ast.Dict(keys=[]):
            return True
    return False


def _replace_trailing_continue_with_return(
    statements: Sequence[ast.stmt],
) -> tuple[ast.stmt, ...]:
    return (*statements[:-1], ast.Return(value=None))


def _line_is_elif(source_text: str, lineno: int) -> bool:
    lines = source_text.splitlines()
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].lstrip().startswith("elif ")
    return False


@dataclass(frozen=True)
class AbsenceBranchSite(ABC):
    """One consumer-side absence-probe branch normalized for pushing onto the owner class."""

    subject: ast.expr
    probe_nodes: tuple[ast.Compare, ...]
    method_body: tuple[ast.stmt, ...]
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
    def returns_bool(self) -> bool:
        return False

    yields_items: ClassVar[bool] = False

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return frozenset()

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        method_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> AbsenceBranchSite | None:
        """Promote this void branch to return and assign `target_names` when supported."""

        del target_names, method_body, reassigned_targets
        return None

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return ()

    def subject_allowed(self) -> bool:
        return _subject_allowed_for_branch(
            self.subject, self.probe_nodes, self.method_body, self.guard_exprs()
        )

    def covers_lines(self, lines: Sequence[int]) -> bool:
        nodes = self.replaced_ast_nodes()
        if not nodes:
            return False
        start = min(getattr(node, "lineno", 0) for node in nodes)
        end = max(getattr(node, "end_lineno", getattr(node, "lineno", 0)) for node in nodes)
        return all(start <= line <= end for line in lines)

    def as_dispatch_adapter(
        self, dispatch_kind: DispatchKind = InstanceDispatchKind()
    ) -> DispatchSite:
        """Minimal `DispatchSite` view for reusing `_outer_receiver_alias` / `_analyze_arm_bodies`."""

        return AnalysisDispatchSiteAdapter(
            subject=self.subject,
            kind=dispatch_kind,
            arms=(),
            default_body=self.method_body,
            is_whole_function=self.is_whole_function,
            test_nodes=self.probe_nodes,
            _reassigned_targets=self.reassigned_targets,
            _is_yielding=self.yields_items,
        )


@dataclass(frozen=True)
class ReturningAbsenceBranchSite(AbsenceBranchSite):
    """Returning `if` / `if-else` / early-return tail replaced by `return subject.method(...)`."""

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
class VoidAbsenceBranchSite(AbsenceBranchSite):
    """Void or raising `if` / void early-return tail / loop-continue tail replaced by `subject.method(...)`."""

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
        method_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> AbsenceBranchSite | None:
        return AssigningAbsenceBranchSite(
            subject=self.subject,
            probe_nodes=self.probe_nodes,
            method_body=method_body,
            is_whole_function=False,
            replaced_nodes=self.replaced_nodes,
            target_names=target_names,
            _reassigned_targets=reassigned_targets,
        )


@dataclass(frozen=True)
class AssigningAbsenceBranchSite(AbsenceBranchSite):
    """Absence branch computing or updating local(s), replaced by `t1, ... = subject.method(...)`."""

    replaced_nodes: tuple[ast.stmt, ...]
    target_names: tuple[str, ...]
    _reassigned_targets: frozenset[str] = frozenset()

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"{', '.join(self.target_names)} = {call_expr}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return self._reassigned_targets


@dataclass(frozen=True)
class PrefixGuardedAndAssigningAbsenceBranchSite(AssigningAbsenceBranchSite):
    """`if PREFIX and subject.attr is [not] None: target = ...` replaced by
    `if PREFIX:\\n    target = subject.method(...)`."""

    guard_expr: ast.expr = ast.Constant(value=True)

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return (
            f"if {ast.unparse(self.guard_expr)}:\n"
            f"{line_indent}    {', '.join(self.target_names)} = {call_expr}"
        )


@dataclass(frozen=True)
class ContinuingAbsenceBranchSite(VoidAbsenceBranchSite):
    """Nested-block loop-`continue` tail replaced by `subject.method(...)\\ncontinue`."""

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"{call_expr}\n{line_indent}continue"

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        method_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> AbsenceBranchSite | None:
        del target_names, method_body, reassigned_targets
        return None


@dataclass(frozen=True)
class ElifAbsenceBranchSite(AbsenceBranchSite):
    """`elif` branch rewritten to `else:\\n    <inner replacement>`."""

    inner: AbsenceBranchSite

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return self.inner.replaced_offsets(geometry)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        body_indent = f"{line_indent}    "
        inner_rendered = self.inner.render_call_replacement(call_expr, body_indent)
        return f"else:\n{body_indent}{inner_rendered}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.inner.replaced_ast_nodes()

    def subject_allowed(self) -> bool:
        return self.inner.subject_allowed()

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
    def returns_bool(self) -> bool:
        return self.inner.returns_bool

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return self.inner.reassigned_targets

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return self.inner.guard_exprs()

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        method_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> AbsenceBranchSite | None:
        promoted = self.inner.with_assigning_targets(
            target_names, method_body, reassigned_targets=reassigned_targets
        )
        if promoted is None:
            return None
        return ElifAbsenceBranchSite(
            subject=self.subject,
            probe_nodes=self.probe_nodes,
            method_body=promoted.method_body,
            is_whole_function=False,
            inner=promoted,
        )


@dataclass(frozen=True)
class PrefixGuardedOrAbsenceBranchSite(AbsenceBranchSite):
    """`if PREFIX or subject.attr is [not] None: early_exit` replaced by
    `if PREFIX:\\n    <early_exit>\\n[return ]subject.method(...)`."""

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

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    @property
    def checks_local_store_escapes(self) -> bool:
        return not self.returns_value

    @property
    def propagates_function_return_type(self) -> bool:
        return self.returns_value

    @property
    def is_void_method(self) -> bool:
        return not self.returns_value


@dataclass(frozen=True)
class OrElseGuardedAbsenceBranchSite(PrefixGuardedOrAbsenceBranchSite):
    """Void `if PREFIX or subject.attr is [not] None: body` replaced by
    `if PREFIX:\\n    body\\nelse:\\n    subject.method(...)`."""

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        body_indent = f"{line_indent}    "
        body_lines = _render_indented_statements(self.guard_body, body_indent)
        return "\n".join(
            (
                f"if {ast.unparse(self.guard_expr)}:",
                *body_lines,
                f"{line_indent}else:",
                f"{body_indent}{call_expr}",
            )
        )


@dataclass(frozen=True)
class PrefixGuardedAndAbsenceBranchSite(AbsenceBranchSite):
    """Void `if PREFIX and subject.attr is [not] None: body` replaced by
    `if PREFIX:\\n    subject.method(...)`."""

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

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return True

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        method_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> AbsenceBranchSite | None:
        return PrefixGuardedAndAssigningAbsenceBranchSite(
            subject=self.subject,
            probe_nodes=self.probe_nodes,
            method_body=method_body,
            is_whole_function=False,
            replaced_nodes=self.replaced_nodes,
            target_names=target_names,
            _reassigned_targets=reassigned_targets,
            guard_expr=self.guard_expr,
        )


@dataclass(frozen=True)
class PrefixGuardedAndReturningAbsenceBranchSite(AbsenceBranchSite):
    """Returning `if PREFIX and subject.attr is [not] None: return ...` with a trivial pure
    fallback return replaced by `if PREFIX:\\n    return subject.method(...)\\n<fallback>`."""

    replaced_nodes: tuple[ast.stmt, ...]
    guard_expr: ast.expr
    fallback_return: ast.Return

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return (
            f"if {ast.unparse(self.guard_expr)}:\n"
            f"{line_indent}    return {call_expr}\n"
            f"{line_indent}{ast.unparse(self.fallback_return)}"
        )

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    @property
    def propagates_function_return_type(self) -> bool:
        return True


@dataclass(frozen=True)
class CompositeTernaryAbsenceBranchSite(AbsenceBranchSite):
    """Composite expression containing multiple non-boolean `IfExp`s on one subject replaced by `subject.method(...)`."""

    node: ast.expr

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.node)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return call_expr

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return (self.node,)

    def subject_allowed(self) -> bool:
        return _is_pure_subject(self.subject) or _is_pure_subscript(self.subject)


@dataclass(frozen=True)
class TernaryAbsenceBranchSite(AbsenceBranchSite):
    """Non-boolean `a if subject.attr is [not] None else b` replaced inline by `subject.method(...)`."""

    node: ast.IfExp

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.node)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return call_expr

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return (self.node,)


@dataclass(frozen=True)
class PrefixGuardedOrTernaryAbsenceBranchSite(TernaryAbsenceBranchSite):
    """`A if PREFIX or subject.attr is [not] None else B` replaced by `A if PREFIX else subject.method(...)`."""

    guard_expr: ast.expr
    short_circuit_expr: ast.expr

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"{ast.unparse(self.short_circuit_expr)} if {ast.unparse(self.guard_expr)} else {call_expr}"


@dataclass(frozen=True)
class PrefixGuardedAndTernaryAbsenceBranchSite(TernaryAbsenceBranchSite):
    """`A if PREFIX and subject.attr is [not] None else B` replaced by `subject.method(...) if PREFIX else B`."""

    guard_expr: ast.expr
    short_circuit_expr: ast.expr

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"{call_expr} if {ast.unparse(self.guard_expr)} else {ast.unparse(self.short_circuit_expr)}"


@dataclass(frozen=True)
class NonNoneReturnAbsenceBranchSite(AbsenceBranchSite):
    """Absence branch returning a proved non-`None` value (or falling through as `None`),
    replaced by `if (_found := subject.method(...)) is not None:\\n    return _found`."""

    replaced_nodes: tuple[ast.stmt, ...]

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"if (_found := {call_expr}) is not None:\n{line_indent}    return _found"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False


@dataclass(frozen=True)
class PrefixGuardedAndNonNoneReturnAbsenceBranchSite(NonNoneReturnAbsenceBranchSite):
    """`if PREFIX and subject.attr is [not] None: return <non-None>` replaced by
    `if PREFIX and (_found := subject.method(...)) is not None:\\n    return _found`."""

    guard_expr: ast.expr = ast.Constant(value=True)

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return (
            f"if {ast.unparse(self.guard_expr)} and (_found := {call_expr}) is not None:\n"
            f"{line_indent}    return _found"
        )


_UNPUSHABLE_EXPR_NODES = (
    ast.NamedExpr,
    ast.Yield,
    ast.YieldFrom,
    ast.Lambda,
)


class _BoolReturningAbsenceSiteMixin:
    """Shared `returns_bool = True` capability for boolean-returning absence sites."""

    @property
    def returns_bool(self) -> bool:
        return True


@dataclass(frozen=True)
class VoidReturnAbsenceBranchSite(_BoolReturningAbsenceSiteMixin, AbsenceBranchSite):
    """Nested-block bare-`return` early-exit tail replaced by `if subject.method(...):\\n    return`."""

    replaced_nodes: tuple[ast.stmt, ...]

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"if {call_expr}:\n{line_indent}    return"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False


@dataclass(frozen=True)
class PrefixGuardedAndLoopContinueAbsenceBranchSite(
    _BoolReturningAbsenceSiteMixin, AbsenceBranchSite
):
    """Loop `if PREFIX and subject.attr is [not] None: ... continue` replaced by
    `if PREFIX and subject.method(...):\\n    continue`."""

    replaced_nodes: tuple[ast.stmt, ...]
    guard_expr: ast.expr

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"if {ast.unparse(self.guard_expr)} and {call_expr}:\n{line_indent}    continue"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False


@dataclass(frozen=True)
class PrefixGuardedAndNonNoneTernaryAbsenceBranchSite(TernaryAbsenceBranchSite):
    """`A if PREFIX and subject.attr is [not] None else B` (proved non-`None` `A`) replaced by
    `(_found if PREFIX and (_found := subject.method(...)) is not None else B)`."""

    guard_expr: ast.expr
    short_circuit_expr: ast.expr

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return (
            f"(_found if {ast.unparse(self.guard_expr)} and (_found := {call_expr}) is not None "
            f"else {ast.unparse(self.short_circuit_expr)})"
        )


@dataclass(frozen=True)
class _ComprehensionAbsenceBranchSite(CompOffsetsMixin, AbsenceBranchSite):
    """Shared base for comprehension-based absence sites."""

    comp: ast.GeneratorExp | ast.ListComp | ast.SetComp
    remaining_last_ifs: tuple[ast.expr, ...]

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return (self.comp,)

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return self.remaining_last_ifs


@dataclass(frozen=True)
class GeneratorComprehensionAbsenceBranchSite(_ComprehensionAbsenceBranchSite):
    """Comprehension absence check pushed onto the comprehension target."""

    comp: ast.GeneratorExp

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        new_comp = copy.deepcopy(self.comp)
        new_comp.elt = ast.parse(call_expr, mode="eval").body
        new_comp.generators[-1].ifs = [copy.deepcopy(expr) for expr in self.remaining_last_ifs]
        return ast.unparse(ast.fix_missing_locations(new_comp))


@dataclass(frozen=True)
class SumComprehensionAbsenceBranchSite(GeneratorComprehensionAbsenceBranchSite):
    """Numeric `sum(elt for x in xs if [prefix and] x.attr is [not] None)` pushed onto `x`."""


@dataclass(frozen=True)
class AnyAllComprehensionAbsenceBranchSite(
    _BoolReturningAbsenceSiteMixin, GeneratorComprehensionAbsenceBranchSite
):
    """Boolean `any/all(x.attr is [not] None for x in xs [if ...])` pushed onto `x`."""


@dataclass(frozen=True)
class _ComprehensionFilterAbsenceBranchSite(_ComprehensionAbsenceBranchSite):
    """Shared base for comprehension-filter absence sites with trailing `if` clauses."""

    trailing_ifs: tuple[ast.expr, ...] = ()

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (*self.remaining_last_ifs, *self.trailing_ifs)


@dataclass(frozen=True)
class PredicateComprehensionFilterAbsenceBranchSite(
    _BoolReturningAbsenceSiteMixin, _ComprehensionFilterAbsenceBranchSite
):
    """Filtered comprehension whose `elt` does not read probed attrs: `[elt for x in xs if x.method(...)]`."""

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        new_comp = copy.deepcopy(self.comp)
        new_comp.generators[-1].ifs = [
            *(copy.deepcopy(expr) for expr in self.remaining_last_ifs),
            ast.parse(call_expr, mode="eval").body,
            *(copy.deepcopy(expr) for expr in self.trailing_ifs),
        ]
        return ast.unparse(ast.fix_missing_locations(new_comp))


@dataclass(frozen=True)
class YieldingComprehensionFilterAbsenceBranchSite(
    ComprehensionFlatteningRenderMixin, _ComprehensionFilterAbsenceBranchSite
):
    """Filtered comprehension whose `elt` reads probed attrs: flattened via yielding owner method."""

    yields_items: ClassVar[bool] = True
    item_name: str = "_item"


def _fresh_comp_item_name(function: FunctionNode, comp: ast.AST) -> str:
    used = {
        node.id
        for root in (function, comp)
        for node in ast.walk(root)
        if isinstance(node, ast.Name)
    }
    for candidate in ("_item", "_value", "_elem", "_yielded"):
        if candidate not in used:
            return candidate
    idx = 2
    while f"_item_{idx}" in used:
        idx += 1
    return f"_item_{idx}"


def _expr_reads_subject_attrs(
    nodes: Sequence[ast.expr], subject_dump: str, attrs: frozenset[str]
) -> bool:
    for root in nodes:
        for sub in ast.walk(root):
            if (
                isinstance(sub, ast.Attribute)
                and sub.attr in attrs
                and ast.dump(sub.value) == subject_dump
            ):
                return True
    return False


def _extract_comprehension_filter_absence_site(
    function: FunctionNode,
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
) -> GeneratorComprehensionAbsenceBranchSite | None:
    """Locate a `ListComp`/`SetComp`/`GeneratorExp` whose last generator filters on `subject.attr is [not] None`."""

    for node in ast.walk(function):
        if not isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            continue
        if not node.generators or any(gen.is_async for gen in node.generators):
            continue
        if any(isinstance(sub, _UNPUSHABLE_EXPR_NODES) for sub in ast.walk(node)):
            continue
        last_gen = node.generators[-1]
        if not last_gen.ifs:
            continue
        for idx, if_expr in enumerate(last_gen.ifs):
            probes = _unconditional_absence_probes_in(
                if_expr, target_lines, subject_source=subject_source
            )
            remaining_test: ast.expr | None = None
            prefix_expr: ast.expr | None = None
            if probes:
                remaining_test = if_expr
            else:
                split = _split_prefix_guarded_boolop(
                    if_expr, target_lines, subject_source=subject_source
                )
                if split is None:
                    continue
                op, guard_expr, rem_test, split_probes = split
                if not isinstance(op, ast.And):
                    continue
                probes = split_probes
                prefix_expr = guard_expr
                remaining_test = rem_test
            assert remaining_test is not None
            subject = probes[0].subject
            subject_dump = ast.dump(subject)
            # Ensure no other `if` clause on the same generator also probes the same subject.
            if any(
                other_idx != idx
                and any(
                    (parsed := _parse_absence_probe(child)) is not None
                    and ast.dump(parsed.subject) == subject_dump
                    for child in ast.walk(other_if)
                )
                for other_idx, other_if in enumerate(last_gen.ifs)
            ):
                continue
            remaining_ifs: list[ast.expr] = list(last_gen.ifs[:idx])
            if prefix_expr is not None:
                remaining_ifs.append(prefix_expr)
            trailing_ifs = tuple(last_gen.ifs[idx + 1 :])
            probed_attrs = frozenset(probe.attr_name for probe in probes)
            # If elt or trailing_ifs reads any probed attr (needing mypy narrowing) or probes
            # the same subject in elt, emit a yielding generator method on the owner; otherwise
            # push a clean bool predicate right into the `if` clause.
            needs_yield = _expr_reads_subject_attrs(
                (node.elt, *trailing_ifs), subject_dump, probed_attrs
            ) or any(
                (parsed := _parse_absence_probe(child)) is not None
                and ast.dump(parsed.subject) == subject_dump
                for child in ast.walk(node.elt)
            )
            probe_nodes = tuple(probe.node for probe in probes)
            if needs_yield:
                # If trailing_ifs reference subject directly, fold them into the yielded guard too.
                yield_test: ast.expr = copy.deepcopy(remaining_test)
                kept_trailing: list[ast.expr] = []
                for t_if in trailing_ifs:
                    if any(
                        isinstance(sub, ast.expr) and ast.dump(sub) == subject_dump
                        for sub in ast.walk(t_if)
                    ):
                        yield_test = ast.BoolOp(
                            op=ast.And(),
                            values=[yield_test, copy.deepcopy(t_if)],
                        )
                    else:
                        kept_trailing.append(t_if)
                site: _ComprehensionFilterAbsenceBranchSite = (
                    YieldingComprehensionFilterAbsenceBranchSite(
                        subject=subject,
                        probe_nodes=probe_nodes,
                        method_body=(
                            ast.If(
                                test=yield_test,
                                body=[ast.Expr(value=ast.Yield(value=copy.deepcopy(node.elt)))],
                                orelse=[],
                            ),
                        ),
                        is_whole_function=False,
                        comp=node,
                        remaining_last_ifs=tuple(remaining_ifs),
                        trailing_ifs=tuple(kept_trailing),
                        item_name=_fresh_comp_item_name(function, node),
                    )
                )
            else:
                site = PredicateComprehensionFilterAbsenceBranchSite(
                    subject=subject,
                    probe_nodes=probe_nodes,
                    method_body=(ast.Return(value=copy.deepcopy(remaining_test)),),
                    is_whole_function=False,
                    comp=node,
                    remaining_last_ifs=tuple(remaining_ifs),
                    trailing_ifs=trailing_ifs,
                )
            if site.subject_allowed():
                return site
    return None


def _extract_any_all_comprehension_absence_site(
    function: FunctionNode,
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
) -> AnyAllComprehensionAbsenceBranchSite | None:
    """Locate a 1-arg `any/all(subject.attr is [not] None for ...)` on `target_lines`."""

    for node in ast.walk(function):
        match node:
            case ast.Call(
                func=ast.Name(id="any" | "all"),
                args=[ast.GeneratorExp(elt=elt, generators=generators) as comp],
                keywords=[],
            ) if generators:
                pass
            case _:
                continue
        if any(isinstance(sub, _UNPUSHABLE_EXPR_NODES) for sub in ast.walk(comp)):
            continue
        last_gen = generators[-1]
        if last_gen.is_async or not isinstance(last_gen.target, ast.Name):
            continue
        probe = _parse_absence_probe(elt)
        if probe is None or probe.node.lineno not in target_lines:
            continue
        if not (isinstance(probe.subject, ast.Name) and probe.subject.id == last_gen.target.id):
            continue
        if subject_source is not None and ast.unparse(probe.subject) != subject_source:
            continue
        subject_dump = ast.dump(probe.subject)
        if any(
            ast.dump(other.subject) == subject_dump
            for if_expr in last_gen.ifs
            for other in _absence_probes_in(if_expr)
        ):
            continue
        site = AnyAllComprehensionAbsenceBranchSite(
            subject=probe.subject,
            probe_nodes=(probe.node,),
            method_body=(ast.Return(value=copy.deepcopy(elt)),),
            is_whole_function=False,
            comp=comp,
            remaining_last_ifs=tuple(last_gen.ifs),
        )
        if site.subject_allowed():
            return site
    return None


def _extract_sum_comprehension_absence_site(
    function: FunctionNode,
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
) -> SumComprehensionAbsenceBranchSite | None:
    """Locate a 1-arg `sum(elt for ... if [prefix and] subject.attr is [not] None)` on `target_lines`."""

    for node in ast.walk(function):
        match node:
            case ast.Call(
                func=ast.Name(id="sum"),
                args=[ast.GeneratorExp(elt=elt, generators=gens) as comp],
                keywords=[],
            ) if gens and not any(gen.is_async for gen in gens):
                last_gen = gens[-1]
                if not last_gen.ifs:
                    continue
                if any(
                    isinstance(sub, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Lambda))
                    for expr in (elt, *last_gen.ifs)
                    for sub in ast.walk(expr)
                ):
                    continue
                last_if = last_gen.ifs[-1]
                probes = _unconditional_absence_probes_in(
                    last_if, target_lines, subject_source=subject_source
                )
                prefix_expr: ast.expr | None = None
                pushed_cond: ast.expr | None = None
                if probes:
                    pushed_cond = last_if
                else:
                    split = _split_prefix_guarded_boolop(
                        last_if, target_lines, subject_source=subject_source
                    )
                    if split is not None:
                        op, guard_expr, remaining_test, split_probes = split
                        if isinstance(op, ast.And):
                            probes = split_probes
                            prefix_expr = guard_expr
                            pushed_cond = remaining_test
                if not probes or pushed_cond is None:
                    continue
                remaining_ifs = list(last_gen.ifs[:-1])
                if prefix_expr is not None:
                    remaining_ifs.append(prefix_expr)
                method_body: tuple[ast.stmt, ...] = (
                    ast.If(
                        test=copy.deepcopy(pushed_cond),
                        body=[ast.Return(value=copy.deepcopy(elt))],
                        orelse=[],
                    ),
                    ast.Return(value=ast.Constant(value=0)),
                )
                site = SumComprehensionAbsenceBranchSite(
                    subject=probes[0].subject,
                    probe_nodes=tuple(probe.node for probe in probes),
                    method_body=method_body,
                    is_whole_function=False,
                    comp=comp,
                    remaining_last_ifs=tuple(remaining_ifs),
                )
                if site.subject_allowed():
                    return site
    return None


def _has_break_or_yield(statements: Sequence[ast.stmt]) -> bool:
    """True when `statements` contain loop `break`, `yield`, or `yield from` outside nested defs/loops."""
    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(node, ast.Break):
            return True
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            # `break` inside a nested loop stays inside that loop, while `yield` still escapes.
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Yield, ast.YieldFrom)):
                    return True
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _uses_local_name(function: FunctionNode, target: str) -> bool:
    return any(
        isinstance(node, ast.Name) and node.id == target
        for node in ast.walk(function)
    )


def _is_vacuous_attr_return(stmt: ast.If, subject_dump: str) -> bool:
    """True when `stmt.body` is solely `return subject.<attr>` with no domain work."""
    if len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Return):
        return False
    values = optional_values(stmt.body[0])
    if not values:
        return False
    return _is_bare_subject_attr(values[0], subject_dump)


def _is_bare_subject_attr(expr: ast.expr, subject_dump: str) -> bool:
    return isinstance(expr, ast.Attribute) and ast.dump(expr.value) == subject_dump


def _rewrite_bare_returns_to_true(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    """Deep-copy `statements`, replacing bare `return` with `return True` outside nested defs."""

    class _Rewriter(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            return node

        def visit_Return(self, node: ast.Return) -> ast.AST:
            return ast.Return(value=ast.Constant(value=True))

    rewriter = _Rewriter()
    return tuple(rewriter.visit(copy.deepcopy(stmt)) for stmt in statements)


def _rewrite_loop_continues_to_true(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    """Deep-copy `statements`, replacing loop-level `continue` with `return True`."""

    class _Rewriter(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            return node

        def visit_For(self, node: ast.For) -> ast.AST:
            return node

        def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
            return node

        def visit_While(self, node: ast.While) -> ast.AST:
            return node

        def visit_Continue(self, node: ast.Continue) -> ast.AST:
            del node
            return ast.Return(value=ast.Constant(value=True))

    rewriter = _Rewriter()
    return tuple(rewriter.visit(copy.deepcopy(stmt)) for stmt in statements)


def _all_subject_probes_in(
    nodes: Sequence[ast.AST], subject_dump: str
) -> tuple[ast.Compare, ...]:
    found: list[ast.Compare] = []
    for root in nodes:
        for node in ast.walk(root):
            probe = _parse_absence_probe(node)
            if probe is not None and ast.dump(probe.subject) == subject_dump:
                found.append(probe.node)
    return tuple(found)


def _non_none_callee_names(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
) -> frozenset[str]:
    """Names in `source_path` resolving to scanned classes with closed MROs and no custom `__new__`."""
    index = snapshot.compact_class_index
    classes = index.classes_by_symbol
    authority = index.declared_mro_authority
    safe: set[str] = set()

    def class_never_returns_none(symbol: str) -> bool:
        if symbol not in classes:
            return False
        mro = authority.resolve(symbol).mro_type
        if mro is None:
            return False
        return not any("__new__" in decl.member_binding_names for decl in mro.declarations)

    parsed = snapshot.parsed_module_for_source_path(source_path)
    module_identity = parsed.module_path_identity
    for decl in classes.values():
        if decl.file_path == source_path and "." not in decl.qualname:
            if class_never_returns_none(decl.symbol):
                safe.add(decl.qualname)
    for node in parsed.module.body:
        match node:
            case ast.ImportFrom(module=mod, names=aliases, level=level):
                resolved_mod = module_identity.resolve_import_from_module(
                    imported_module=mod, level=level
                )
                if resolved_mod is None:
                    continue
                for alias in aliases:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    if class_never_returns_none(f"{resolved_mod}.{alias.name}"):
                        safe.add(bound)
    enclosing_sym = enclosure.class_receiver_symbol(snapshot)
    if (
        enclosing_sym is not None
        and class_never_returns_none(enclosing_sym)
        and any(
            isinstance(dec, ast.Name) and dec.id == "classmethod"
            for dec in function.decorator_list
        )
        and function.args.args
    ):
        safe.add(function.args.args[0].arg)
    return frozenset(safe)


@dataclass(frozen=True)
class BoolOpAbsenceBranchSite(AbsenceBranchSite):
    """Compound `subject.attr is [not] None and/or <domain>` expression replaced inline by `subject.method(...)`."""

    node: ast.BoolOp
    is_bool_expr: bool = False

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.node)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return call_expr

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return (self.node,)

    @property
    def returns_bool(self) -> bool:
        return self.is_bool_expr


@dataclass(frozen=True)
class PrefixGuardedBoolOpAbsenceBranchSite(BoolOpAbsenceBranchSite):
    """`PREFIX and/or subject.attr is [not] None and/or <domain>` replaced by `PREFIX and/or subject.method(...)`."""

    guard_expr: ast.expr = ast.Constant(value=True)
    op_keyword: str = "and"

    def guard_exprs(self) -> tuple[ast.expr, ...]:
        return (self.guard_expr,)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"{ast.unparse(self.guard_expr)} {self.op_keyword} {call_expr}"


def _extract_absence_if_site(
    container: list[ast.stmt],
    index: int,
    stmt: ast.If,
    whole_fn_body: list[ast.stmt],
    probes: tuple[ParsedAbsenceProbe, ...],
    *,
    in_loop_body: bool,
    allow_found_walrus: bool = False,
    non_none_callees: frozenset[str] = frozenset(),
) -> AbsenceBranchSite | None:
    subject = probes[0].subject
    subject_dump = ast.dump(subject)
    probe_nodes = tuple(probe.node for probe in probes)

    if stmt.orelse:
        replaced = (stmt,)
        is_whole = container is whole_fn_body and len(whole_fn_body) == 1
        any_returns = _has_any_return(replaced)
        if any_returns:
            if _always_terminates(stmt.body) and _always_terminates(stmt.orelse):
                return ReturningAbsenceBranchSite(
                    subject=subject,
                    probe_nodes=probe_nodes,
                    method_body=replaced,
                    is_whole_function=is_whole,
                    replaced_nodes=replaced,
                )
            tail = container[index + 1 :]
            if (
                tail
                and _always_terminates(tail)
                and not _has_break_or_continue((stmt, *tail))
            ):
                extended = tuple(container[index:])
                return ReturningAbsenceBranchSite(
                    subject=subject,
                    probe_nodes=probe_nodes,
                    method_body=extended,
                    is_whole_function=container is whole_fn_body and index == 0,
                    replaced_nodes=extended,
                )
            return None
        if _has_loop_escape(replaced):
            return None
        return VoidAbsenceBranchSite(
            subject=subject,
            probe_nodes=probe_nodes,
            method_body=replaced,
            is_whole_function=is_whole,
            replaced_nodes=replaced,
        )

    # No explicit `else:`: terminating/partial-return tail, void early-return tail, loop continue tail,
    # proved non-`None` early-return, or void/multi-probe sibling slice.
    tail = container[index + 1 :]
    if (
        tail
        and _always_terminates(tail)
        and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
        and not _has_break_or_continue((stmt, *tail))
    ):
        replaced = tuple(container[index:])
        is_whole = container is whole_fn_body and index == 0
        if _has_any_return(replaced):
            return ReturningAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=replaced,
                is_whole_function=is_whole,
                replaced_nodes=replaced,
            )
        return VoidAbsenceBranchSite(
            subject=subject,
            probe_nodes=probe_nodes,
            method_body=replaced,
            is_whole_function=is_whole,
            replaced_nodes=replaced,
        )
    if (
        container is whole_fn_body
        and tail
        and _always_void_terminates(stmt.body)
        and not _has_value_return(tail)
    ):
        replaced = tuple(container[index:])
        return VoidAbsenceBranchSite(
            subject=subject,
            probe_nodes=probe_nodes,
            method_body=replaced,
            is_whole_function=index == 0,
            replaced_nodes=replaced,
        )
    if (
        container is not whole_fn_body
        and tail
        and _always_void_terminates(stmt.body)
        and _has_any_return(stmt.body)
        and not _has_value_return(tail)
        and not _has_loop_escape(tail)
    ):
        replaced = tuple(container[index:])
        return VoidReturnAbsenceBranchSite(
            subject=subject,
            probe_nodes=_all_subject_probes_in(replaced, subject_dump) or probe_nodes,
            method_body=(
                *_rewrite_bare_returns_to_true(replaced),
                ast.Return(value=ast.Constant(value=False)),
            ),
            is_whole_function=False,
            replaced_nodes=replaced,
        )
    if (
        in_loop_body
        and tail
        and _ends_with_continue_only(stmt.body)
        and not _has_non_continue_loop_escape(tail)
    ):
        rewritten_if = ast.If(
            test=stmt.test,
            body=list(_replace_trailing_continue_with_return(stmt.body)),
            orelse=[],
        )
        return VoidAbsenceBranchSite(
            subject=subject,
            probe_nodes=probe_nodes,
            method_body=(rewritten_if, *_rewrite_loop_continues_to_returns(tail)),
            is_whole_function=False,
            replaced_nodes=tuple(container[index:]),
        )
    if (
        not in_loop_body
        and len(tail) >= 2
        and isinstance(tail[-1], ast.Continue)
        and _ends_with_continue_only(stmt.body)
        and not _has_non_continue_loop_escape(tail)
    ):
        rewritten_if = ast.If(
            test=stmt.test,
            body=list(_replace_trailing_continue_with_return(stmt.body)),
            orelse=[],
        )
        return ContinuingAbsenceBranchSite(
            subject=subject,
            probe_nodes=probe_nodes,
            method_body=(rewritten_if, *_rewrite_loop_continues_to_returns(tail[:-1])),
            is_whole_function=False,
            replaced_nodes=tuple(container[index:]),
        )
    if allow_found_walrus and in_loop_body:
        loop_slice = tuple(container[index:])
        if (
            _has_value_return(loop_slice)
            and not _has_break_or_yield(loop_slice)
            and _all_returns_proved_non_none(
                loop_slice, subject_dump, non_none_callees
            )
            and (len(loop_slice) > 1 or not _is_vacuous_attr_return(stmt, subject_dump))
        ):
            rewritten_slice = _rewrite_loop_continues_to_returns(loop_slice)
            return NonNoneReturnAbsenceBranchSite(
                subject=subject,
                probe_nodes=_all_subject_probes_in(loop_slice, subject_dump)
                or probe_nodes,
                method_body=(
                    *rewritten_slice,
                    ast.Return(value=ast.Constant(value=None)),
                ),
                is_whole_function=False,
                replaced_nodes=loop_slice,
            )
    if (
        allow_found_walrus
        and _always_terminates(stmt.body)
        and _has_value_return(stmt.body)
        and not _has_break_or_continue(stmt.body)
        and not _has_break_or_yield(stmt.body)
        and _all_returns_proved_non_none((stmt,), subject_dump, non_none_callees)
        and not _is_vacuous_attr_return(stmt, subject_dump)
    ):
        return NonNoneReturnAbsenceBranchSite(
            subject=subject,
            probe_nodes=probe_nodes,
            method_body=(stmt, ast.Return(value=ast.Constant(value=None))),
            is_whole_function=False,
            replaced_nodes=(stmt,),
        )
    if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
        # Coalesce contiguous sibling void statements probing the same subject (e.g. two
        # sequential `if call.a is not None: ...; if call.b is not None: ...` checks).
        subject_name = subject.id if isinstance(subject, ast.Name) else None
        end_idx = index
        for candidate_idx in range(index + 1, len(container)):
            sibling = container[candidate_idx]
            if _has_any_return((sibling,)) or _has_loop_escape((sibling,)):
                break
            if subject_name is not None and subject_name in names_stored_in((sibling,)):
                break
            if _all_subject_probes_in((sibling,), subject_dump):
                end_idx = candidate_idx
        replaced = tuple(container[index : end_idx + 1])
        is_whole = (
            container is whole_fn_body
            and index == 0
            and end_idx == len(whole_fn_body) - 1
        )
        return VoidAbsenceBranchSite(
            subject=subject,
            probe_nodes=_all_subject_probes_in(replaced, subject_dump) or probe_nodes,
            method_body=replaced,
            is_whole_function=is_whole,
            replaced_nodes=replaced,
        )
    return None


def _split_prefix_guarded_boolop(
    test: ast.expr,
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
) -> tuple[ast.boolop, ast.expr, ast.expr, tuple[ParsedAbsenceProbe, ...]] | None:
    """Split `PREFIX <op> subject.attr is [not] None [<op> SUFFIX]` when all target probes
    sit unconditionally at or after the first matching operand."""

    if not isinstance(test, ast.BoolOp) or len(test.values) < 2:
        return None
    all_probes = _absence_probes_in(test, target_lines)
    if subject_source is not None:
        all_probes = tuple(
            probe for probe in all_probes if ast.unparse(probe.subject) == subject_source
        )
    if not all_probes:
        return None
    target_subject_dumps = frozenset(ast.dump(probe.subject) for probe in all_probes)
    if len(target_subject_dumps) != 1:
        return None
    (target_dump,) = target_subject_dumps
    match_index: int | None = None
    leading: ParsedAbsenceProbe | None = None
    for idx, value in enumerate(test.values[1:], start=1):
        candidate = _leading_unconditional_probe(value)
        if candidate is None or ast.dump(candidate.subject) != target_dump:
            continue
        if subject_source is not None and ast.unparse(candidate.subject) != subject_source:
            continue
        match_index = idx
        leading = candidate
        break
    if match_index is None or leading is None:
        return None
    leading_dump = ast.dump(leading.subject)
    if any(ast.dump(probe.subject) != leading_dump for probe in all_probes):
        return None
    prefix_values = test.values[:match_index]
    for prefix_expr in prefix_values:
        if any(
            ast.dump(probe.subject) == leading_dump
            for probe in _absence_probes_in(prefix_expr, target_lines)
        ):
            return None
    remaining_values = test.values[match_index:]
    remaining_probes = tuple(
        probe
        for rem in remaining_values
        for probe in _absence_probes_in(rem, target_lines)
        if ast.dump(probe.subject) == leading_dump
    )
    if len(remaining_probes) != len(all_probes):
        return None
    guard_expr: ast.expr = (
        prefix_values[0]
        if len(prefix_values) == 1
        else ast.BoolOp(op=test.op, values=prefix_values)
    )
    remaining_test: ast.expr = (
        remaining_values[0]
        if len(remaining_values) == 1
        else ast.BoolOp(op=test.op, values=remaining_values)
    )
    return (test.op, guard_expr, remaining_test, remaining_probes)


def _extract_prefix_guarded_absence_if_site(
    container: list[ast.stmt],
    index: int,
    stmt: ast.If,
    whole_fn_body: list[ast.stmt],
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
    in_loop_body: bool,
    allow_found_walrus: bool = False,
    non_none_callees: frozenset[str] = frozenset(),
) -> AbsenceBranchSite | None:
    same_guard_elif: ast.If | None = None
    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
        same_guard_elif = stmt.orelse[0]
    split = _split_prefix_guarded_boolop(
        stmt.test, target_lines, subject_source=subject_source
    )
    if split is None:
        return None
    op, guard_expr, remaining_test, probes = split
    if same_guard_elif is not None:
        if (
            not isinstance(op, ast.And)
            or same_guard_elif.orelse
            or ast.dump(same_guard_elif.test) != ast.dump(guard_expr)
        ):
            return None
        inner_if = ast.If(
            test=remaining_test,
            body=list(stmt.body),
            orelse=list(same_guard_elif.body),
        )
        if _has_any_return((inner_if,)) or _has_loop_escape((inner_if,)):
            return None
        return PrefixGuardedAndAbsenceBranchSite(
            subject=probes[0].subject,
            probe_nodes=tuple(probe.node for probe in probes),
            method_body=(inner_if,),
            is_whole_function=False,
            replaced_nodes=(stmt,),
            guard_expr=guard_expr,
        )
    subject = probes[0].subject
    subject_dump = ast.dump(subject)
    probe_nodes = tuple(probe.node for probe in probes)

    if isinstance(op, ast.Or):
        if stmt.orelse:
            replaced = (stmt,)
            if _has_any_return(replaced):
                if not (_always_terminates(stmt.body) and _always_terminates(stmt.orelse)):
                    return None
                return PrefixGuardedOrAbsenceBranchSite(
                    subject=subject,
                    probe_nodes=probe_nodes,
                    method_body=(
                        ast.If(
                            test=remaining_test,
                            body=list(stmt.body),
                            orelse=list(stmt.orelse),
                        ),
                    ),
                    is_whole_function=False,
                    replaced_nodes=replaced,
                    guard_expr=guard_expr,
                    guard_body=tuple(stmt.body),
                    returns_value=True,
                )
            return None
        tail = container[index + 1 :]
        if tail and _always_terminates(stmt.body) and _always_terminates(tail):
            replaced = tuple(container[index:])
            return PrefixGuardedOrAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),
                    *tail,
                ),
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
        ):
            return PrefixGuardedOrAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),
                    *tail,
                ),
                is_whole_function=False,
                replaced_nodes=tuple(container[index:]),
                guard_expr=guard_expr,
                guard_body=tuple(stmt.body),
                returns_value=False,
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            return PrefixGuardedOrAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(
                        test=remaining_test,
                        body=list(_replace_trailing_continue_with_return(stmt.body)),
                        orelse=[],
                    ),
                    *_rewrite_loop_continues_to_returns(tail),
                ),
                is_whole_function=False,
                replaced_nodes=tuple(container[index:]),
                guard_expr=guard_expr,
                guard_body=tuple(stmt.body),
                returns_value=False,
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            site_cls = (
                PrefixGuardedOrAbsenceBranchSite
                if _always_terminates(stmt.body)
                else OrElseGuardedAbsenceBranchSite
            )
            return site_cls(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),
                ),
                is_whole_function=False,
                replaced_nodes=(stmt,),
                guard_expr=guard_expr,
                guard_body=tuple(stmt.body),
                returns_value=False,
            )
        return None

    if isinstance(op, ast.And):
        if stmt.orelse:
            if (
                _always_terminates(stmt.body)
                and _has_any_return(stmt.body)
                and (fallback := _trivial_pure_return(stmt.orelse)) is not None
            ):
                return PrefixGuardedAndReturningAbsenceBranchSite(
                    subject=subject,
                    probe_nodes=probe_nodes,
                    method_body=(
                        ast.If(
                            test=remaining_test,
                            body=list(stmt.body),
                            orelse=list(stmt.orelse),
                        ),
                    ),
                    is_whole_function=False,
                    replaced_nodes=(stmt,),
                    guard_expr=guard_expr,
                    fallback_return=fallback,
                )
            return None
        tail = container[index + 1 :]
        if (
            tail
            and _always_terminates(stmt.body)
            and _has_any_return(stmt.body)
            and (fallback := _trivial_pure_return(tail)) is not None
        ):
            return PrefixGuardedAndReturningAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),
                    *tail,
                ),
                is_whole_function=False,
                replaced_nodes=tuple(container[index:]),
                guard_expr=guard_expr,
                fallback_return=fallback,
            )
        if (
            allow_found_walrus
            and _always_terminates(stmt.body)
            and _has_value_return(stmt.body)
            and not _has_break_or_continue(stmt.body)
            and not _has_break_or_yield(stmt.body)
            and _all_returns_proved_non_none(
                (ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),),
                subject_dump,
                non_none_callees,
            )
            and not _is_vacuous_attr_return(stmt, subject_dump)
        ):
            return PrefixGuardedAndNonNoneReturnAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),
                    ast.Return(value=ast.Constant(value=None)),
                ),
                is_whole_function=False,
                replaced_nodes=(stmt,),
                guard_expr=guard_expr,
            )
        if (
            in_loop_body
            and not _has_any_return(stmt.body)
            and not _has_non_continue_loop_escape(stmt.body)
            and _has_break_or_continue(stmt.body)
        ):
            return PrefixGuardedAndLoopContinueAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(
                        test=remaining_test,
                        body=list(_rewrite_loop_continues_to_true(stmt.body)),
                        orelse=[],
                    ),
                    ast.Return(value=ast.Constant(value=False)),
                ),
                is_whole_function=False,
                replaced_nodes=(stmt,),
                guard_expr=guard_expr,
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            return PrefixGuardedAndAbsenceBranchSite(
                subject=subject,
                probe_nodes=probe_nodes,
                method_body=(
                    ast.If(test=remaining_test, body=list(stmt.body), orelse=[]),
                ),
                is_whole_function=False,
                replaced_nodes=(stmt,),
                guard_expr=guard_expr,
            )
    return None


def _extract_absence_ternary_site(
    node: ast.IfExp,
    probes: tuple[ParsedAbsenceProbe, ...],
    *,
    is_whole_return: bool,
) -> TernaryAbsenceBranchSite | None:
    if (
        (_is_bool_constant(node.body) and _is_bool_constant(node.orelse))
        or _is_zero_one_tuple_pair(node.body, node.orelse)
    ):
        return None
    return TernaryAbsenceBranchSite(
        subject=probes[0].subject,
        probe_nodes=tuple(probe.node for probe in probes),
        method_body=(ast.Return(value=node),),
        is_whole_function=is_whole_return,
        node=node,
    )


def _is_trivial_short_circuit_expr(expr: ast.expr, subject: ast.expr) -> bool:
    """Whether `expr` is a literal or non-subject local name safe at a short-circuiting `IfExp`."""

    if _is_trivial_constant_expr(expr):
        return True
    return isinstance(expr, ast.Name) and ast.dump(expr) != ast.dump(subject)


def _extract_prefix_guarded_absence_ternary_site(
    node: ast.IfExp,
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
    allow_found_walrus: bool = False,
    non_none_callees: frozenset[str] = frozenset(),
) -> TernaryAbsenceBranchSite | None:
    if (
        (_is_bool_constant(node.body) and _is_bool_constant(node.orelse))
        or _is_zero_one_tuple_pair(node.body, node.orelse)
    ):
        return None
    split = _split_prefix_guarded_boolop(
        node.test, target_lines, subject_source=subject_source
    )
    if split is None:
        return None
    op, guard_expr, remaining_test, probes = split
    inner_ifexp = ast.IfExp(test=remaining_test, body=node.body, orelse=node.orelse)
    if isinstance(op, ast.Or) and _is_trivial_short_circuit_expr(
        node.body, probes[0].subject
    ):
        return PrefixGuardedOrTernaryAbsenceBranchSite(
            subject=probes[0].subject,
            probe_nodes=tuple(probe.node for probe in probes),
            method_body=(ast.Return(value=inner_ifexp),),
            is_whole_function=False,
            node=node,
            guard_expr=guard_expr,
            short_circuit_expr=node.body,
        )
    if isinstance(op, ast.And) and _is_trivial_short_circuit_expr(
        node.orelse, probes[0].subject
    ):
        return PrefixGuardedAndTernaryAbsenceBranchSite(
            subject=probes[0].subject,
            probe_nodes=tuple(probe.node for probe in probes),
            method_body=(ast.Return(value=inner_ifexp),),
            is_whole_function=False,
            node=node,
            guard_expr=guard_expr,
            short_circuit_expr=node.orelse,
        )
    if isinstance(op, ast.And) and allow_found_walrus:
        subject = probes[0].subject
        subject_dump = ast.dump(subject)
        guard_dump = ast.dump(guard_expr)
        non_none_dumps = _is_not_none_guard_dumps(remaining_test)
        if _expr_proved_non_none(
            node.body, non_none_dumps, subject_dump, non_none_callees
        ) and not _is_bare_subject_attr(node.body, subject_dump):
            # Fold chained nested `B if SAME_GUARD and subj.b is [not] None else C` arms
            # into one owner method so all probes on `subj` in the chain collapse together.
            chain_arms: list[tuple[ast.expr, ast.expr]] = [(remaining_test, node.body)]
            chain_probes: list[ast.Compare] = [probe.node for probe in probes]
            tail_expr: ast.expr = node.orelse
            while isinstance(tail_expr, ast.IfExp):
                next_lines = frozenset(
                    range(
                        tail_expr.test.lineno,
                        (tail_expr.test.end_lineno or tail_expr.test.lineno) + 1,
                    )
                )
                next_split = _split_prefix_guarded_boolop(
                    tail_expr.test, next_lines, subject_source=subject_source
                )
                if next_split is None:
                    break
                next_op, next_guard, next_rem, next_probes = next_split
                if (
                    not isinstance(next_op, ast.And)
                    or ast.dump(next_guard) != guard_dump
                    or ast.dump(next_probes[0].subject) != subject_dump
                ):
                    break
                next_non_none = _is_not_none_guard_dumps(next_rem)
                if not _expr_proved_non_none(
                    tail_expr.body, next_non_none, subject_dump, non_none_callees
                ) or _is_bare_subject_attr(tail_expr.body, subject_dump):
                    break
                chain_arms.append((next_rem, tail_expr.body))
                chain_probes.extend(probe.node for probe in next_probes)
                tail_expr = tail_expr.orelse
            method_expr: ast.expr = ast.Constant(value=None)
            for arm_test, arm_body in reversed(chain_arms):
                method_expr = ast.IfExp(
                    test=arm_test, body=arm_body, orelse=method_expr
                )
            return PrefixGuardedAndNonNoneTernaryAbsenceBranchSite(
                subject=subject,
                probe_nodes=tuple(chain_probes),
                method_body=(ast.Return(value=method_expr),),
                is_whole_function=False,
                node=node,
                guard_expr=guard_expr,
                short_circuit_expr=tail_expr,
            )
    return None


def _extract_composite_ternary_site(
    function: FunctionNode,
    body: list[ast.stmt],
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
) -> CompositeTernaryAbsenceBranchSite | None:
    """Locate the smallest enclosing composite expression (`Tuple`/`List`/`Dict`/`Call`)
    containing >=2 non-boolean `IfExp`s probing the same subject when one sits on `target_lines`."""

    whole_return_expr: ast.expr | None = None
    if len(body) == 1 and isinstance(body[0], ast.Return):
        whole_return_expr = body[0].value

    if not target_lines:
        return None
    min_target = min(target_lines)
    max_target = max(target_lines)

    # Linear pre-pass: skip functions that lack >=2 `IfExp`s or any `IfExp` overlapping `target_lines`.
    ifexp_count = 0
    has_target_ifexp = False
    for sub in ast.walk(function):
        if isinstance(sub, ast.IfExp):
            ifexp_count += 1
            sub_end = sub.end_lineno or sub.lineno
            if sub.lineno <= max_target and sub_end >= min_target:
                has_target_ifexp = True
    if ifexp_count < 2 or not has_target_ifexp:
        return None

    best: tuple[int, CompositeTernaryAbsenceBranchSite] | None = None
    for node in ast.walk(function):
        if not isinstance(node, (ast.Tuple, ast.List, ast.Dict, ast.Call)):
            continue
        node_end = node.end_lineno or node.lineno
        if node_end < min_target or node.lineno > max_target:
            continue
        if any(
            isinstance(
                sub,
                (
                    ast.NamedExpr,
                    ast.Yield,
                    ast.YieldFrom,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                ),
            )
            for sub in ast.walk(node)
        ):
            continue
        ifexps = [sub for sub in ast.walk(node) if isinstance(sub, ast.IfExp)]
        if len(ifexps) < 2:
            continue
        matched_subject: ast.expr | None = None
        matched_dump: str | None = None
        probe_nodes: list[ast.Compare] = []
        valid_ifexp_count = 0
        hits_target = False
        valid = True
        for ifexp in ifexps:
            if (
                (_is_bool_constant(ifexp.body) and _is_bool_constant(ifexp.orelse))
                or _is_zero_one_tuple_pair(ifexp.body, ifexp.orelse)
            ):
                continue
            leading = _leading_unconditional_probe(ifexp.test)
            if leading is None:
                continue
            if subject_source is not None and ast.unparse(leading.subject) != subject_source:
                continue
            cand_dump = ast.dump(leading.subject)
            if matched_dump is None:
                matched_subject = leading.subject
                matched_dump = cand_dump
            elif cand_dump != matched_dump:
                continue
            ifexp_probes = tuple(
                probe
                for sub in ast.walk(ifexp.test)
                if (probe := _parse_absence_probe(sub)) is not None
                and ast.dump(probe.subject) == matched_dump
            )
            if not ifexp_probes:
                continue
            valid_ifexp_count += 1
            for probe in ifexp_probes:
                probe_nodes.append(probe.node)
                if probe.node.lineno in target_lines:
                    hits_target = True
        if not hits_target or valid_ifexp_count < 2 or matched_subject is None or matched_dump is None:
            continue
        # Ensure every absence probe on this subject inside `node` lives in the collected `IfExp`s.
        collected_ids = {id(p) for p in probe_nodes}
        for sub in ast.walk(node):
            probe = _parse_absence_probe(sub)
            if probe is not None and ast.dump(probe.subject) == matched_dump and id(probe.node) not in collected_ids:
                valid = False
                break
        if not valid:
            continue
        span = (getattr(node, "end_lineno", node.lineno) or node.lineno) - node.lineno
        candidate = CompositeTernaryAbsenceBranchSite(
            subject=matched_subject,
            probe_nodes=tuple(probe_nodes),
            method_body=(ast.Return(value=node),),
            is_whole_function=node is whole_return_expr,
            node=node,
        )
        if best is None or span < best[0]:
            best = (span, candidate)
    return None if best is None else best[1]


def _is_statically_bool_expr(expr: ast.expr) -> bool:
    """Whether `expr` always evaluates to `bool` (safe for `-> bool` annotation)."""

    match expr:
        case ast.Compare() | ast.UnaryOp(op=ast.Not()):
            return True
        case ast.Constant(value=bool()):
            return True
        case ast.BoolOp(values=values):
            return all(_is_statically_bool_expr(val) for val in values)
        case ast.Call(func=ast.Name(id="bool" | "isinstance" | "issubclass" | "any" | "all")):
            return True
    return False


def _boolop_is_domain_predicate(expr: ast.BoolOp, subject: ast.expr) -> bool:
    """True when `expr` pairs an absence probe with real domain logic rather than a
    zero-arg pure own-field boolean (which would relocate into OwnStateBranchAnswer)."""

    if len(expr.values) < 2:
        return False
    if any(isinstance(sub, _UNPUSHABLE_EXPR_NODES) for sub in ast.walk(expr)):
        return False
    subject_dump = ast.dump(subject)

    def _has_external_work(node: ast.AST) -> bool:
        if isinstance(node, ast.expr) and ast.dump(node) == subject_dump:
            return False
        match node:
            case ast.Call(func=ast.Name(id=name)) if name not in PURE_BUILTINS:
                return True
            case ast.Call(func=ast.Attribute()):
                return True
            case ast.Name(id=name, ctx=ast.Load()) if name not in PURE_BUILTINS:
                return True
        return any(_has_external_work(child) for child in ast.iter_child_nodes(node))

    return _has_external_work(expr)


def _extract_boolop_absence_site(
    function: FunctionNode,
    body: list[ast.stmt],
    target_lines: frozenset[int],
    *,
    subject_source: str | None = None,
) -> BoolOpAbsenceBranchSite | None:
    """Locate a pushable compound `BoolOp` (optionally prefix-guarded) probing `subject.attr is [not] None`."""

    whole_return_expr: ast.expr | None = None
    if len(body) == 1 and isinstance(body[0], ast.Return):
        whole_return_expr = body[0].value

    for node in ast.walk(function):
        if not isinstance(node, ast.BoolOp) or len(node.values) < 2:
            continue
        probes = _unconditional_absence_probes_in(
            node, target_lines, subject_source=subject_source
        )
        if probes and _boolop_is_domain_predicate(node, probes[0].subject):
            site = BoolOpAbsenceBranchSite(
                subject=probes[0].subject,
                probe_nodes=tuple(probe.node for probe in probes),
                method_body=(ast.Return(value=node),),
                is_whole_function=node is whole_return_expr,
                node=node,
                is_bool_expr=_is_statically_bool_expr(node),
            )
            if site.subject_allowed():
                return site
        split = _split_prefix_guarded_boolop(
            node, target_lines, subject_source=subject_source
        )
        if split is not None:
            op, guard_expr, remaining_test, split_probes = split
            if isinstance(remaining_test, ast.BoolOp) and _boolop_is_domain_predicate(
                remaining_test, split_probes[0].subject
            ):
                guarded_site = PrefixGuardedBoolOpAbsenceBranchSite(
                    subject=split_probes[0].subject,
                    probe_nodes=tuple(probe.node for probe in split_probes),
                    method_body=(ast.Return(value=remaining_test),),
                    is_whole_function=False,
                    node=node,
                    is_bool_expr=_is_statically_bool_expr(remaining_test),
                    guard_expr=guard_expr,
                    op_keyword="and" if isinstance(op, ast.And) else "or",
                )
                if guarded_site.subject_allowed():
                    return guarded_site
    return None


def _enclosing_comprehension_locals(
    function: FunctionNode,
    target: ast.AST,
    subject: ast.expr,
) -> frozenset[str]:
    """Return comprehension loop variables in scope around `target` (excluding `subject` if a Name)."""

    target_id = id(target)
    subject_name = subject.id if isinstance(subject, ast.Name) else None
    found: set[str] = set()
    for node in ast.walk(function):
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ) and any(id(sub) == target_id for sub in ast.walk(node)):
            for gen in node.generators:
                for sub in ast.walk(gen.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        if sub.id != subject_name:
                            found.add(sub.id)
    return frozenset(found)


def find_absence_branch_site(
    function: FunctionNode,
    source_text: str,
    test_line: int,
    *,
    subject_source: str | None = None,
    non_none_callees: frozenset[str] = frozenset(),
) -> AbsenceBranchSite | None:
    """Locate a pushable `if`, `elif`, or non-boolean `IfExp` probing `subject.attr is [not] None` on `test_line`."""

    target_lines = frozenset((test_line,))
    allow_found_walrus = not _uses_local_name(function, "_found")
    body = _body_without_docstring(function)
    for container, index, stmt, in_loop_body in _statement_list_children(body):
        if isinstance(stmt, ast.If):
            is_elif = _line_is_elif(source_text, stmt.lineno)
            extract_container = [stmt] if is_elif else container
            extract_index = 0 if is_elif else index
            extract_in_loop = False if is_elif else in_loop_body
            probes = _unconditional_absence_probes_in(
                stmt.test, target_lines, subject_source=subject_source
            )
            extracted: AbsenceBranchSite | None = None
            if probes:
                extracted = _extract_absence_if_site(
                    extract_container,
                    extract_index,
                    stmt,
                    body,
                    probes,
                    in_loop_body=extract_in_loop,
                    allow_found_walrus=allow_found_walrus,
                    non_none_callees=non_none_callees,
                )
            if extracted is None:
                extracted = _extract_prefix_guarded_absence_if_site(
                    extract_container,
                    extract_index,
                    stmt,
                    body,
                    target_lines,
                    subject_source=subject_source,
                    in_loop_body=extract_in_loop,
                    allow_found_walrus=allow_found_walrus,
                    non_none_callees=non_none_callees,
                )
            if extracted is not None:
                if is_elif:
                    if extracted.replaced_ast_nodes() == (stmt,):
                        elif_site = ElifAbsenceBranchSite(
                            subject=extracted.subject,
                            probe_nodes=extracted.probe_nodes,
                            method_body=extracted.method_body,
                            is_whole_function=False,
                            inner=extracted,
                        )
                        if elif_site.subject_allowed():
                            return elif_site
                elif extracted.subject_allowed():
                    return extracted
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.IfExp):
            ifexp = stmt.value
            probes = _unconditional_absence_probes_in(
                ifexp.test, target_lines, subject_source=subject_source
            )
            if probes:
                is_whole = container is body and len(body) == 1
                extracted = _extract_absence_ternary_site(
                    ifexp, probes, is_whole_return=is_whole
                )
                if extracted is not None and extracted.subject_allowed():
                    return extracted
            extracted = _extract_prefix_guarded_absence_ternary_site(
                ifexp,
                target_lines,
                subject_source=subject_source,
                allow_found_walrus=allow_found_walrus,
                non_none_callees=non_none_callees,
            )
            if extracted is not None and extracted.subject_allowed():
                return extracted
    composite = _extract_composite_ternary_site(
        function, body, target_lines, subject_source=subject_source
    )
    if composite is not None and composite.subject_allowed():
        return composite
    for node in ast.walk(function):
        if isinstance(node, ast.IfExp):
            probes = _unconditional_absence_probes_in(
                node.test, target_lines, subject_source=subject_source
            )
            if probes:
                extracted = _extract_absence_ternary_site(
                    node, probes, is_whole_return=False
                )
                if extracted is not None and extracted.subject_allowed():
                    return extracted
            extracted = _extract_prefix_guarded_absence_ternary_site(
                node,
                target_lines,
                subject_source=subject_source,
                allow_found_walrus=allow_found_walrus,
                non_none_callees=non_none_callees,
            )
            if extracted is not None and extracted.subject_allowed():
                return extracted
    sum_comp = _extract_sum_comprehension_absence_site(
        function, target_lines, subject_source=subject_source
    )
    if sum_comp is not None:
        return sum_comp
    any_all_comp = _extract_any_all_comprehension_absence_site(
        function, target_lines, subject_source=subject_source
    )
    if any_all_comp is not None:
        return any_all_comp
    comp_filter = _extract_comprehension_filter_absence_site(
        function, target_lines, subject_source=subject_source
    )
    if comp_filter is not None:
        return comp_filter
    return _extract_boolop_absence_site(
        function, body, target_lines, subject_source=subject_source
    )


def _resolve_scanned_owner(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    subject: ast.expr,
) -> tuple[ResolvedClassTarget, DispatchKind]:
    """Resolve `subject` to a single scanned concrete class owner and dispatch kind."""

    parsed = snapshot.parsed_module_for_source_path(source_path)
    index = snapshot.compact_class_index
    classes = index.classes_by_symbol
    typing = DeclaredReceiverTyping.from_projections(
        snapshot.compact_class_projections, index
    )
    path_owner = ProbeOwnerResolver.of(parsed).owner(subject)
    declared = path_owner.path.declared(typing)
    owner_symbol: str | None = None
    dispatch_kind: DispatchKind = InstanceDispatchKind()
    if isinstance(declared, DeclaredClassObject):
        symbols = declared.class_symbols()
        if len(symbols) != 1 or symbols[0] not in classes:
            raise NeedsInput(
                f"`{ast.unparse(subject)}` has no single scanned class owner",
                NeededInput.SOURCE_CHANGE,
            )
        owner_symbol = symbols[0]
        dispatch_kind = ClassDispatchKind()
    elif isinstance(declared, DeclaredInstance):
        symbols = declared.class_symbols()
        if len(symbols) == 1 and symbols[0] in classes:
            owner_symbol = symbols[0]
    if owner_symbol is None:
        span = ReceiverSpan.of(source_path, subject)
        answer = snapshot.type_checker.receiver_types((span,)).get(span)
        if not isinstance(answer, InferredReceiverType) or not answer.classes:
            raise NeedsInput(
                f"`{ast.unparse(subject)}` has no single scanned instance owner class",
                NeededInput.SOURCE_CHANGE,
            )
        if (
            re.search(r"\bNone\b", answer.spelled)
            or len(answer.classes) != 1
            or answer.classes[0] not in classes
        ):
            raise NeedsInput(
                f"the type checker infers `{answer.spelled}` for `{ast.unparse(subject)}`, "
                "which is not a single non-None scanned class",
                NeededInput.SOURCE_CHANGE,
            )
        owner_symbol = answer.classes[0]
        if not answer.instances:
            dispatch_kind = ClassDispatchKind()
    owner_indexed = classes[owner_symbol]
    ancestors = frozenset((owner_symbol, *index.ancestor_symbols(owner_symbol)))
    if ancestors & NON_CONCRETE_OWNER_BASES or any(
        ".".join(ref.resolved_parts) in NON_CONCRETE_OWNER_BASES
        for sym in ancestors
        if (decl := classes.get(sym)) is not None
        for ref in decl.base_references
    ):
        raise NeedsInput(
            f"`{owner_indexed.qualname}` is a Protocol or TypedDict and cannot own concrete methods",
            NeededInput.SOURCE_CHANGE,
        )
    return (
        ResolvedClassTarget.from_rewrite_target(
            snapshot, source_rewrite_target(owner_indexed)
        ),
        dispatch_kind,
    )


def _subject_probed_attributes(site: AbsenceBranchSite) -> frozenset[str]:
    """Attribute names read directly off `site.subject` inside its absence guard(s)."""

    subject_dump = ast.dump(site.subject)
    attrs: set[str] = set()
    for expr in site.guard_exprs():
        for node in ast.walk(expr):
            match node:
                case ast.Attribute(value=value, attr=attr) if ast.dump(value) == subject_dump:
                    attrs.add(attr)
    return frozenset(attrs)


def _call_argument_for_parameter(
    call: ast.Call,
    param_name: str,
    positional_indices: tuple[int, ...],
) -> ast.expr | None:
    """The argument expression `call` passes for `param_name`, or None if omitted/unpacked."""

    for kw in call.keywords:
        if kw.arg == param_name:
            return kw.value
    for positional_index in positional_indices:
        if positional_index >= len(call.args):
            return None
        if any(isinstance(arg, ast.Starred) for arg in call.args[: positional_index + 1]):
            return None
        return call.args[positional_index]
    return None


def _require_parameter_callers_within_owner(
    snapshot: CodemodSourceSnapshot,
    source_path: str,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
    site: AbsenceBranchSite,
    owner_symbol: str,
    owner_qualname: str,
) -> None:
    """Verify no scanned caller passes a supertype or unrelated instance to the
    probed parameter. Python does not enforce parameter annotations at runtime, so
    moving a branch onto a narrowed subclass (e.g. `EvidencedFragment` when callers
    pass `HistoryFragment`, which also owns the probed attribute) raises
    `AttributeError` on every non-subclass instance."""

    match site.subject:
        case ast.Name(id=param_name):
            pass
        case _:
            return

    all_positional = (*function.args.posonlyargs, *function.args.args)
    has_bound_receiver = (
        enclosure.receiver_symbol(snapshot) is not None
        or enclosure.class_receiver_symbol(snapshot) is not None
    )
    call_positional = all_positional[1:] if has_bound_receiver else all_positional
    kwonly_names = {arg.arg for arg in function.args.kwonlyargs}
    positional_indices = tuple(
        idx for idx, arg in enumerate(call_positional) if arg.arg == param_name
    )
    if not positional_indices and param_name not in kwonly_names:
        return

    index = snapshot.compact_class_index
    classes = index.classes_by_symbol
    owner_family = frozenset((owner_symbol, *index.descendant_symbols(owner_symbol)))
    typing = DeclaredReceiverTyping.from_projections(
        snapshot.compact_class_projections, index
    )
    probed_attrs = _subject_probed_attributes(site)
    ancestors_with_attr = tuple(
        anc
        for anc in index.ancestor_symbols(owner_symbol)
        if (decl := classes.get(anc)) is not None
        and any(attr in decl.member_binding_names for attr in probed_attrs)
    )

    declaring_class = enclosure.declaring_class_symbol(snapshot)
    callee_family: frozenset[str] = (
        frozenset(
            (
                declaring_class,
                *index.descendant_symbols(declaring_class),
                *index.ancestor_symbols(declaring_class),
            )
        )
        if declaring_class is not None
        else frozenset()
    )
    source_module = snapshot.parsed_module_for_source_path(source_path)
    bindings = snapshot.module_binding_proof
    expected_fn_qualified = f"{source_module.module_name}.{function.name}"

    if isinstance(enclosure, NestedFunctionEnclosure):
        outer_fn = enclosure.enclosing_function_chain()[0]
        candidate_modules = (
            (source_module, tuple(n for n in ast.walk(outer_fn) if isinstance(n, ast.Call))),
        )
    else:
        candidate_modules = tuple(
            (parsed, parsed.syntax_index.instances_of(ast.Call))
            for parsed in snapshot.parsed_modules
            if function.name in parsed.source
        )

    unproved_calls: list[tuple[str, int, ast.expr]] = []
    for parsed, calls in candidate_modules:
        resolver = ProbeOwnerResolver.of(parsed)
        for call in calls:
            if declaring_class is not None:
                match call.func:
                    case ast.Attribute(value=recv, attr=attr) if attr == function.name:
                        recv_syms = resolver.owner(recv).path.declared(typing).class_symbols()
                        if recv_syms and all(
                            sym in classes
                            and sym not in callee_family
                            and callee_family.isdisjoint(index.descendant_symbols(sym))
                            for sym in recv_syms
                        ):
                            continue
                    case _:
                        continue
            else:
                match call.func:
                    case ast.Name(id=fn_name) | ast.Attribute(attr=fn_name) if fn_name == function.name:
                        witness = bindings.reference_or_builtin_witness_at(
                            parsed, call.func, line=call.lineno
                        )
                        if witness is not None and witness.qualified_name != expected_fn_qualified:
                            continue
                    case _:
                        continue

            arg_expr = _call_argument_for_parameter(call, param_name, positional_indices)
            if arg_expr is None:
                continue
            match arg_expr:
                case ast.Constant(value=None):
                    raise NeedsInput(
                        f"{parsed.file_path}:{call.lineno} passes `None` to "
                        f"`{function.name}({param_name}: {owner_qualname})`; "
                        f"pushing onto `{owner_qualname}` would raise `AttributeError` at runtime",
                        NeededInput.SOURCE_CHANGE,
                    )
            path_owner = resolver.owner(arg_expr)
            declared_syms = path_owner.path.declared(typing).class_symbols()
            if declared_syms:
                outside = path_owner.outside_family_symbols(typing, owner_family)
                if outside:
                    raise NeedsInput(
                        f"{parsed.file_path}:{call.lineno} passes `{ast.unparse(arg_expr)}` of type "
                        f"`{outside[0]}` to `{function.name}({param_name}: {owner_qualname})`, "
                        f"outside `{owner_qualname}`'s hierarchy; widen `{function.name}`'s parameter "
                        "annotation or narrow the caller before pushing",
                        NeededInput.SOURCE_CHANGE,
                    )
                continue
            if ancestors_with_attr:
                unproved_calls.append((parsed.file_path, call.lineno, arg_expr))

    if unproved_calls:
        spans = tuple(ReceiverSpan.of(fp, expr) for fp, _, expr in unproved_calls)
        inferred = snapshot.type_checker.receiver_types(spans)
        for (fp, lineno, arg_expr), span in zip(unproved_calls, spans):
            answer = inferred.get(span)
            if isinstance(answer, InferredReceiverType) and answer.classes:
                outside = tuple(sym for sym in answer.classes if sym not in owner_family)
                if outside:
                    raise NeedsInput(
                        f"{fp}:{lineno} passes `{ast.unparse(arg_expr)}` of inferred type "
                        f"`{answer.spelled}` to `{function.name}({param_name}: {owner_qualname})`, "
                        f"outside `{owner_qualname}`'s hierarchy; widen `{function.name}`'s parameter "
                        "annotation or narrow the caller before pushing",
                        NeededInput.SOURCE_CHANGE,
                    )


def _matching_existing_method_names(
    owner_node: ast.ClassDef,
    index: object,
    owner_symbol: str,
    rewritten_body: tuple[ast.stmt, ...],
    captured_args: tuple[CapturedArgument, ...],
    is_async: bool,
    import_edits: tuple[NominalSourceEdit, ...],
    dispatch_kind: DispatchKind = InstanceDispatchKind(),
) -> tuple[str, ...]:
    """Find matching methods on `owner_node` with the exact generated signature and body."""

    if import_edits:
        return ()
    generated_params = (dispatch_kind.receiver, *(arg.param_name for arg in captured_args))
    generated_dumps = _normalized_body_dumps(rewritten_body, generated_params)
    if generated_dumps is None:
        return ()
    classes = index.classes_by_symbol  # type: ignore[attr-defined]
    descendant_names: set[str] = set()
    for desc_symbol in index.descendant_symbols(owner_symbol):  # type: ignore[attr-defined]
        desc = classes.get(desc_symbol)
        if desc is not None:
            descendant_names.update(desc.member_binding_names)

    matches: list[str] = []
    for stmt in owner_node.body:
        if not isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if not dispatch_kind.matches_method_decorators(stmt.decorator_list):
            continue
        if isinstance(stmt, ast.AsyncFunctionDef) != is_async:
            continue
        if stmt.name.startswith("__") and stmt.name.endswith("__"):
            continue
        if stmt.name in descendant_names:
            continue
        args = stmt.args
        if (
            args.posonlyargs
            or args.kwonlyargs
            or variadic_parameters(args)
            or args.defaults
            or len(args.args) != len(generated_params)
        ):
            continue
        existing_dumps = _normalized_body_dumps(
            stmt.body, tuple(arg.arg for arg in args.args)
        )
        if existing_dumps == generated_dumps:
            matches.append(stmt.name)
    return tuple(matches)


@dataclass(frozen=True)
class OwnerAbsenceMethodTarget(ABC):
    """Whether an absence-branch push adds a new method or reuses an exact existing one."""

    method_name: str

    @abstractmethod
    def owner_edits(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        owner_geometry: SourceTextGeometry,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        raise NotImplementedError

    @abstractmethod
    def import_edits(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        raise NotImplementedError

    @abstractmethod
    def rationale(self, proof: ForeignAbsenceBranchProof) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class ExistingOwnerAbsenceMethod(OwnerAbsenceMethodTarget):
    """Reuse an already-declared owner method whose body matches identically."""

    def owner_edits(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        owner_geometry: SourceTextGeometry,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        del proof, snapshot, owner_geometry, rationale
        return ()

    def import_edits(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        del proof, snapshot, rationale
        return ()

    def rationale(self, proof: ForeignAbsenceBranchProof) -> str:
        return (
            f"Reuse existing `{proof.owner.qualname}.{self.method_name}` for foreign "
            f"absence branch on `{ast.unparse(proof.site.subject)}` in "
            f"`{proof.function.name}`."
        )


@dataclass(frozen=True)
class NewOwnerAbsenceMethod(OwnerAbsenceMethodTarget):
    """Append a newly factored method onto the scanned owner class."""

    docstring: str | None = None

    def _resolved_annotations(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> ResolvedMethodAnnotations:
        source_module = snapshot.parsed_module_for_source_path(proof.source_path)
        return ResolvedMethodAnnotations.for_push(
            snapshot,
            source_module,
            proof.test_line,
            proof.enclosure,
            proof.function,
            proof.outer_receiver_aliases,
            proof.captured_args,
            (proof.owner,),
            propagates_function_return_type=proof.site.propagates_function_return_type,
            is_void_method=proof.site.is_void_method,
            constant_bool_return=proof.site.returns_bool,
            rationale=rationale,
        )

    def owner_edits(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        owner_geometry: SourceTextGeometry,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        params = tuple(arg.param_name for arg in proof.captured_args)
        method_annotations = self._resolved_annotations(proof, snapshot, rationale)
        method_source = _render_method(
            proof.dispatch_kind,
            self.method_name,
            params,
            proof.method_body,
            is_async=proof.is_async,
            docstring=self.docstring,
            param_annotations=method_annotations.param_map,
            return_annotation=method_annotations.return_annotation,
        )
        return _class_append_edits(
            proof.owner.file_path,
            owner_geometry,
            proof.owner.node,
            method_source,
            member_names=(self.method_name,),
            rationale=rationale,
        )

    def import_edits(
        self,
        proof: ForeignAbsenceBranchProof,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        source_module = snapshot.parsed_module_for_source_path(proof.source_path)
        local_exclusions = frozenset(
            (
                proof.dispatch_kind.receiver,
                *(arg.param_name for arg in proof.captured_args),
                *names_stored_in(proof.method_body),
            )
        )
        method_annotations = self._resolved_annotations(proof, snapshot, rationale)
        return (
            *method_annotations.import_edits,
            *_cross_module_imports_for_body(
                snapshot,
                source_module,
                proof.test_line,
                proof.owner,
                proof.method_body,
                local_exclusions,
                rationale=rationale,
            ),
        )

    def rationale(self, proof: ForeignAbsenceBranchProof) -> str:
        return (
            f"Push foreign absence branch on `{ast.unparse(proof.site.subject)}` in "
            f"`{proof.function.name}` onto `{proof.owner.qualname}.{self.method_name}`."
        )


def _upgrade_to_assigning_site(
    function: FunctionNode,
    site: AbsenceBranchSite,
    escaping: Sequence[str],
) -> AbsenceBranchSite | None:
    """Promote a void absence branch assigning one escaping local into `target = subject.method(...)`."""

    if not escaping:
        return None
    target_names = tuple(escaping)
    target_set = frozenset(target_names)
    if not site.method_body or not isinstance(site.method_body[0], ast.If):
        return None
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
        for stmt in site.method_body
        for node in ast.walk(stmt)
    ):
        return None

    subject_id = site.subject.id if isinstance(site.subject, ast.Name) else None
    has_subject_target = subject_id is not None and subject_id in target_set
    replaced = site.replaced_ast_nodes()
    return_value: ast.expr = (
        ast.Name(id=target_names[0], ctx=ast.Load())
        if len(target_names) == 1
        else ast.Tuple(
            elts=[ast.Name(id=name, ctx=ast.Load()) for name in target_names],
            ctx=ast.Load(),
        )
    )
    all_rebindable = (
        bool(replaced)
        and not _has_any_return(replaced)
        and all(
            _is_definitely_bound_before(function, replaced[0], name)
            for name in target_names
        )
    )
    if len(site.method_body) > 1:
        if not has_subject_target and all_rebindable:
            rewritten_body = _rewrite_bare_returns_for_assigning_targets(
                site.method_body, target_names
            )
            if rewritten_body is None:
                return None
            new_body = (*rewritten_body, ast.Return(value=return_value))
            return site.with_assigning_targets(
                target_names, new_body, reassigned_targets=target_set
            )
        return None
    if_stmt = site.method_body[0]

    # Definite assignment across all arms of an `if ... else:` without pre-reads.
    definitely_fresh = frozenset(
        name
        for name in target_names
        if if_stmt.orelse
        and not _has_any_return((if_stmt,))
        and _definitely_assigns_in_block((if_stmt,), name)
        and not _reads_before_assign_in_block((if_stmt,), name)
    )
    if not has_subject_target and definitely_fresh == target_set:
        new_body = (if_stmt, ast.Return(value=return_value))
        return site.with_assigning_targets(
            target_names, new_body, reassigned_targets=frozenset()
        )

    # Rebindable `if ... else:` updating already-bound outer local(s) (or mixing fresh + prebound).
    need_prebound = target_set - definitely_fresh
    if (
        if_stmt.orelse
        and not has_subject_target
        and bool(replaced)
        and not _has_any_return(replaced)
        and all(
            _is_definitely_bound_before(function, replaced[0], name)
            for name in need_prebound
        )
    ):
        rewritten_both = _rewrite_bare_returns_for_assigning_targets(
            (if_stmt,), target_names
        )
        if rewritten_both is None:
            return None
        new_body = (*rewritten_both, ast.Return(value=return_value))
        return site.with_assigning_targets(
            target_names, new_body, reassigned_targets=need_prebound
        )

    # Single-branch conditional rebind or augassign on already-bound local(s).
    if not if_stmt.orelse and all_rebindable:
        rewritten_single = _rewrite_bare_returns_for_assigning_targets(
            (if_stmt,), target_names
        )
        if rewritten_single is None:
            return None
        rewritten_if_stmt = rewritten_single[0]
        assert isinstance(rewritten_if_stmt, ast.If)
        if len(target_names) == 1:
            target_name = target_names[0]
            body = rewritten_if_stmt.body
            match body[-1] if body else None:
                case ast.Assign(targets=[ast.Name(id=lhs)], value=rhs) if (
                    lhs == target_name
                    and target_name not in names_stored_in(body[:-1])
                ):
                    rewritten_if = ast.If(
                        test=rewritten_if_stmt.test,
                        body=[*body[:-1], ast.Return(value=rhs)],
                        orelse=[],
                    )
                    new_body = (rewritten_if, ast.Return(value=return_value))
                    return site.with_assigning_targets(
                        target_names, new_body, reassigned_targets=frozenset()
                    )
        if not has_subject_target:
            new_body = (rewritten_if_stmt, ast.Return(value=return_value))
            return site.with_assigning_targets(
                target_names, new_body, reassigned_targets=target_set
            )
    return None


class _ReceiverAttrProbe(ShallowAstNodeProbe):
    def __init__(self, receiver: str) -> None:
        self._receiver = receiver
        self.attr: str | None = None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _expr_name_id(node.value) == self._receiver:
            self.attr = node.attr


def _receiver_attr_name(node: ast.AST, receiver: str) -> str | None:
    probe = _ReceiverAttrProbe(receiver)
    probe.visit(node)
    return probe.attr


def _is_owner_constructor_call(call: ast.Call, receiver: str, class_name: str) -> bool:
    if _expr_name_id(call.func) == class_name:
        return True
    inner = _expr_call(call.func)
    return (
        inner is not None
        and _expr_name_id(inner.func) == "type"
        and len(inner.args) == 1
        and not inner.keywords
        and _expr_name_id(inner.args[0]) == receiver
    )


class _AbsenceTrampolineBodyAudit(ast.NodeVisitor):
    """Detect whether a pushed absence branch would create a flat optional-field callback trampoline."""

    def __init__(
        self,
        receiver: str,
        class_name: str,
        param_names: frozenset[str],
    ) -> None:
        self._receiver = receiver
        self._class_name = class_name
        self._param_names = param_names
        self.probed_attrs: set[str] = set()
        self.callback_calls: list[tuple[ast.Call, str]] = []
        self.wrapped_by_owner: set[int] = set()
        self.has_other_calls = False

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op_probe = _IdentityCompareOpProbe()
            op_probe.visit(node.ops[0])
            if op_probe.is_identity:
                if _is_none_const_expr(node.comparators[0]):
                    attr = _receiver_attr_name(node.left, self._receiver)
                    if attr is not None:
                        self.probed_attrs.add(attr)
                elif _is_none_const_expr(node.left):
                    attr = _receiver_attr_name(node.comparators[0], self._receiver)
                    if attr is not None:
                        self.probed_attrs.add(attr)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _expr_name_id(node.func)
        if callee is not None and callee in self._param_names:
            self.callback_calls.append((node, callee))
            self.generic_visit(node)
            return
        self.has_other_calls = True
        if _is_owner_constructor_call(node, self._receiver, self._class_name):
            for arg in (*node.args, *(kw.value for kw in node.keywords)):
                if _expr_call(arg) is not None:
                    self.wrapped_by_owner.add(id(arg))
        self.generic_visit(node)


class _SimpleTrampolineStmtProbe(ShallowAstNodeProbe):
    def __init__(self, param_names: frozenset[str]) -> None:
        self._param_names = param_names
        self.is_simple = False

    def visit_Return(self, node: ast.Return) -> None:
        del node
        self.is_simple = True

    def visit_Expr(self, node: ast.Expr) -> None:
        call = _expr_call(node.value)
        callee = None if call is None else _expr_name_id(call.func)
        self.is_simple = callee is not None and callee in self._param_names

    def visit_If(self, node: ast.If) -> None:
        self.is_simple = all(
            _is_simple_trampoline_stmt(child, self._param_names)
            for child in (*node.body, *node.orelse)
        )


def _is_simple_trampoline_stmt(stmt: ast.stmt, param_names: frozenset[str]) -> bool:
    probe = _SimpleTrampolineStmtProbe(param_names)
    probe.visit(stmt)
    return probe.is_simple


def _optional_callback_trampoline_reason(
    body: tuple[ast.stmt, ...],
    receiver: str,
    owner_name: str,
    param_names: frozenset[str],
) -> str | None:
    """Return a refusal reason if pushing `body` onto `owner_name` creates a Pattern 82 trampoline."""

    if not param_names:
        return None
    audit = _AbsenceTrampolineBodyAudit(receiver, owner_name, param_names)
    for stmt in body:
        audit.visit(stmt)
    if not audit.probed_attrs or not audit.callback_calls:
        return None
    effective = effective_method_statements(list(body), param_names)
    is_pure = (
        not audit.has_other_calls
        and bool(effective)
        and all(_is_simple_trampoline_stmt(stmt, param_names) for stmt in effective)
    )
    forwards_probed = any(
        id(call) not in audit.wrapped_by_owner
        and any(
            (attr := _receiver_attr_name(arg, receiver)) is not None
            and attr in audit.probed_attrs
            for arg in (*call.args, *(kw.value for kw in call.keywords))
        )
        for call, _callee in audit.callback_calls
    )
    if not (is_pure or forwards_probed):
        return None
    callbacks = ", ".join(sorted({callee for _call, callee in audit.callback_calls}))
    attrs = ", ".join(sorted(audit.probed_attrs))
    return (
        f"pushing this absence branch onto flat `{owner_name}` would synthesize an "
        f"optional-field callback trampoline (Pattern 82: probing `self.{attrs}` to "
        f"invoke caller callback(s) `{callbacks}`); split `{owner_name}` into "
        "present/absent state subtypes owning the domain behavior instead"
    )


@dataclass(frozen=True)
class ForeignAbsenceBranchProof:
    """A foreign absence probe proved safe to push onto the scanned owner class."""

    source_path: str
    test_line: int
    function: FunctionNode
    site: AbsenceBranchSite
    owner: ResolvedClassTarget
    owner_symbol: str
    method_body: tuple[ast.stmt, ...]
    captured_args: tuple[CapturedArgument, ...]
    is_async: bool
    method_target: OwnerAbsenceMethodTarget
    matching_existing_methods: tuple[str, ...] = ()
    enclosure: FunctionEnclosure = ModuleEnclosure()
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...] = ()
    dispatch_kind: DispatchKind = InstanceDispatchKind()

    @property
    def method_name(self) -> str:
        return self.method_target.method_name

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        test_line: int,
        owner_target: SourceRewriteTarget | None,
        method_name: str,
        docstring: str | None = None,
        *,
        subject_source: str | None = None,
    ) -> ForeignAbsenceBranchProof:
        if (
            not method_name.isidentifier()
            or keyword_module.iskeyword(method_name)
            or (method_name.startswith("__") and method_name.endswith("__"))
        ):
            raise NeedsInput(
                f"`{method_name}` is not a valid non-dunder method name",
                NeededInput.OWNER_PICK,
            )
        if has_numbered_declaration_suffix(method_name):
            raise NeedsInput(
                f"method name `{method_name}` uses a numbered suffix; choose a domain method name",
                NeededInput.OWNER_PICK,
            )
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(
            snapshot, target, test_line=test_line
        )
        source_text = snapshot.sources_by_file_path[source_path]
        non_none_callees = _non_none_callee_names(
            snapshot, source_path, enclosure, function
        )
        site = find_absence_branch_site(
            function,
            source_text,
            test_line,
            subject_source=subject_source,
            non_none_callees=non_none_callees,
        )
        if site is None:
            raise NeedsInput(
                f"absence probe at {source_path}:{test_line} is not a pushable branch shape",
                NeededInput.SOURCE_CHANGE,
            )

        resolved_owner, dispatch_kind = _resolve_scanned_owner(
            snapshot, source_path, site.subject
        )
        if PythonSourcePathPolicy.crosses_test_to_production_boundary(
            source_path, resolved_owner.file_path
        ):
            raise NeedsInput(
                f"test module {source_path} cannot push absence branch `{method_name}` onto "
                f"production class `{resolved_owner.qualname}` in {resolved_owner.file_path}",
                NeededInput.SOURCE_CHANGE,
            )
        resolved_symbol = resolved_owner.required_symbol(snapshot)
        _require_parameter_callers_within_owner(
            snapshot,
            source_path,
            enclosure,
            function,
            site,
            resolved_symbol,
            resolved_owner.qualname,
        )
        if owner_target is not None:
            explicit = ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)
            if explicit.required_symbol(snapshot) != resolved_symbol:
                raise NeedsInput(
                    f"explicit owner `{explicit.qualname}` does not match proved owner `{resolved_owner.qualname}`",
                    NeededInput.PROOF,
                )

        if site.checks_local_store_escapes:
            escaping = escaping_local_stores(
                function, site.replaced_ast_nodes(), (site.method_body,)
            )
            if escaping:
                upgraded = _upgrade_to_assigning_site(function, site, escaping)
                if upgraded is not None:
                    site = upgraded
                else:
                    raise NeedsInput(
                        f"`{function.name}` assigns outer local(s) {', '.join(escaping)} inside the absence branch",
                        NeededInput.SOURCE_CHANGE,
                    )

        adapter = site.as_dispatch_adapter(dispatch_kind)
        enclosing_locals = enclosure.enclosing_local_names() | _enclosing_comprehension_locals(
            function, site.replaced_ast_nodes()[0], site.subject
        )
        outer_receiver_aliases = _outer_receiver_aliases(
            function, adapter, (site.method_body,), enclosing_locals=enclosing_locals
        )
        rewritten_body = _rewrite_subject_to_receiver(
            site.method_body,
            site.subject,
            dispatch_kind.receiver,
            outer_receiver_aliases=outer_receiver_aliases,
        )
        captured_args, is_async = _analyze_arm_bodies(
            function,
            adapter,
            (rewritten_body,),
            outer_receiver_aliases=outer_receiver_aliases,
            enclosing_locals=enclosing_locals,
        )
        trampoline_reason = _optional_callback_trampoline_reason(
            rewritten_body,
            dispatch_kind.receiver,
            resolved_owner.node.name,
            frozenset(arg.param_name for arg in captured_args),
        )
        if trampoline_reason is not None:
            raise NeedsInput(trampoline_reason, NeededInput.SOURCE_CHANGE)
        require_non_trampoline_dispatch(
            resolved_owner.qualname,
            (rewritten_body,),
            captured_args,
            dispatch_kind.receiver,
            check_church=False,
        )

        # Verify cross-module imports are cycle-free and resolvable.
        source_module = snapshot.parsed_module_for_source_path(source_path)
        local_exclusions = frozenset(
            (
                dispatch_kind.receiver,
                *(arg.param_name for arg in captured_args),
                *names_stored_in(rewritten_body),
            )
        )
        try:
            import_edits = _cross_module_imports_for_body(
                snapshot,
                source_module,
                test_line,
                resolved_owner,
                rewritten_body,
                local_exclusions,
                rationale=f"Import symbols needed by `{resolved_owner.qualname}.{method_name}`.",
            )
        except NeedsInput:
            raise
        except ValueError as error:
            raise NeedsInput(str(error), NeededInput.SOURCE_CHANGE) from error

        index = snapshot.compact_class_index
        classes = index.classes_by_symbol
        matching_existing = _matching_existing_method_names(
            resolved_owner.node,
            index,
            resolved_symbol,
            rewritten_body,
            captured_args,
            is_async,
            import_edits,
            dispatch_kind,
        )
        method_target: OwnerAbsenceMethodTarget
        if method_name in matching_existing:
            method_target = ExistingOwnerAbsenceMethod(method_name=method_name)
        else:
            family_symbols = (
                resolved_symbol,
                *index.ancestor_symbols(resolved_symbol),
                *index.descendant_symbols(resolved_symbol),
            )
            for symbol in family_symbols:
                decl = classes.get(symbol)
                if decl is not None and method_name in decl.member_binding_names:
                    raise NeedsInput(
                        f"`{decl.qualname}` already declares `{method_name}`",
                        NeededInput.OWNER_PICK,
                    )
            method_target = NewOwnerAbsenceMethod(
                method_name=method_name, docstring=docstring
            )

        return cls(
            source_path=source_path,
            test_line=test_line,
            function=function,
            site=site,
            owner=resolved_owner,
            owner_symbol=resolved_symbol,
            method_body=rewritten_body,
            captured_args=captured_args,
            is_async=is_async,
            method_target=method_target,
            matching_existing_methods=matching_existing,
            enclosure=enclosure,
            outer_receiver_aliases=outer_receiver_aliases,
            dispatch_kind=dispatch_kind,
        )

    def rationale(self) -> str:
        return self.method_target.rationale(self)

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        import_edits = self.method_target.import_edits(self, snapshot, rationale)
        owner_geometry = SourceTextGeometry(
            snapshot.sources_by_file_path[self.owner.file_path]
        )
        owner_edits = self.method_target.owner_edits(
            self, snapshot, owner_geometry, rationale
        )

        subject_source = ast.unparse(self.site.subject)
        call_args = ", ".join(arg.call_expr for arg in self.captured_args)
        raw_call = f"{subject_source}.{self.method_name}({call_args})"
        call_expr = f"await {raw_call}" if self.is_async else raw_call
        consumer_geometry = SourceTextGeometry(
            snapshot.sources_by_file_path[self.source_path]
        )
        rep_start, rep_end = self.site.replaced_offsets(consumer_geometry)
        line_start = consumer_geometry.source.rfind("\n", 0, rep_start) + 1
        line_indent = consumer_geometry.source[line_start:rep_start]
        if not line_indent.isspace():
            line_indent = ""
        replacement = self.site.render_call_replacement(call_expr, line_indent)

        consumer_edit = consumer_geometry.nominal_edit(
            file_path=self.source_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=rep_start,
                    end_offset=rep_end,
                    replacement_source=replacement,
                ),
            ),
            rationale=rationale,
        )
        return (*owner_edits, consumer_edit, *import_edits)


@dataclass(frozen=True, kw_only=True)
class PushForeignAbsenceBranchOperation(RepositorySourceReprovedOperation):
    """Push a foreign absence-probe branch onto the scanned class that owns the probed field."""

    test_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    owner: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    subject_source: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )

    def __post_init__(self) -> None:
        if self.test_line < 1:
            raise ValueError("test_line must be a positive line number")
        if not self.method_name.isidentifier() or keyword_module.iskeyword(
            self.method_name
        ):
            raise ValueError("method_name must be a Python identifier")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = ForeignAbsenceBranchProof.proved(
            snapshot,
            self.target,
            self.test_line,
            self.owner,
            self.method_name,
            self.docstring,
            subject_source=self.subject_source,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


def _module_imports_ast(module: ast.Module) -> bool:
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            if any(alias.name in ("ast", "_ast") for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("ast", "_ast"):
                return True
    return False


class ForeignAbsenceProbeFindingRecipeSynthesizer(
    OptionalAstFieldDecoderFindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    ABC,
):
    """Route optional AST field probes through boundary decoders, or push scanned-class absence branches onto their owner."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        ast_evaluation = super().evaluate_recipe_for_finding(finding, context)
        if not ast_evaluation.rejection_reason:
            return ast_evaluation
        if context is None or not finding.evidence:
            return ast_evaluation
        snapshot = context.execution_snapshot()
        metrics = (
            finding.metrics
            if isinstance(finding.metrics, ForeignAbsenceProbeMetrics)
            else None
        )
        owner_symbol = None if metrics is None else metrics.owner_symbol
        if owner_symbol is None:
            if ast_evaluation.needs == (NeededInput.OPERATION,) or not any(
                _module_imports_ast(
                    snapshot.parsed_module_for_source_path(ev.file_path).module
                )
                for ev in finding.evidence
            ):
                subject = (
                    metrics.subject_source
                    if metrics is not None and metrics.subject_source
                    else "receiver"
                )
                return self.stopped_evaluation(
                    NeedsInput(
                        f"probed receiver `{subject}` has no resolved scanned owner class",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            return ast_evaluation
        classes = snapshot.compact_class_index.classes_by_symbol
        if owner_symbol not in classes:
            if owner_symbol.startswith(("ast.", "_ast.")):
                return ast_evaluation
            return self.stopped_evaluation(
                NeedsInput(
                    f"owner `{owner_symbol}` is outside the scanned repository",
                    NeededInput.SOURCE_CHANGE,
                )
            )

        primary = finding.evidence[0]
        target = SourceRewriteTarget(
            file_path=primary.file_path, qualname=primary.symbol
        )
        subject_source = None if metrics is None else metrics.subject_source
        probe_lines = (
            metrics.probe_lines
            if metrics is not None and metrics.probe_lines
            else tuple(sorted({ev.line for ev in finding.evidence}))
        )
        try:
            _path, _enclosure, function = TypeTestDispatchProof.locate_function(
                snapshot, target, test_line=probe_lines[0]
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        source_text = snapshot.sources_by_file_path[primary.file_path]
        non_none_callees = _non_none_callee_names(
            snapshot, primary.file_path, _enclosure, function
        )
        site = find_absence_branch_site(
            function,
            source_text,
            probe_lines[0],
            subject_source=subject_source,
            non_none_callees=non_none_callees,
        )
        disjoint_sites: list[tuple[int, AbsenceBranchSite]] = []
        if site is not None and site.covers_lines(probe_lines):
            disjoint_sites.append((probe_lines[0], site))
        else:
            geometry = SourceTextGeometry(source_text)
            covered_lines: set[int] = set()
            used_spans: list[tuple[int, int]] = []
            for line in probe_lines:
                if line in covered_lines:
                    continue
                candidate = find_absence_branch_site(
                    function,
                    source_text,
                    line,
                    subject_source=subject_source,
                    non_none_callees=non_none_callees,
                )
                if candidate is None:
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"absence probe at {primary.file_path}:{line} is not a pushable branch shape",
                            NeededInput.SOURCE_CHANGE,
                        )
                    )
                try:
                    c_start, c_end = candidate.replaced_offsets(geometry)
                except ValueError as error:
                    return self.stopped_evaluation(error)
                if any(not (c_end <= s or c_start >= e) for s, e in used_spans):
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"absence probe at {primary.file_path}:{line} overlaps another branch in `{primary.symbol}`",
                            NeededInput.SOURCE_CHANGE,
                        )
                    )
                used_spans.append((c_start, c_end))
                disjoint_sites.append((line, candidate))
                for p_line in probe_lines:
                    if candidate.covers_lines((p_line,)):
                        covered_lines.add(p_line)

        pick = finding.metrics.picked_base
        owner_decl = classes[owner_symbol]
        owner_target = source_rewrite_target(owner_decl)
        is_dunder = function.name.startswith("__") and function.name.endswith("__")

        planned_sites: list[tuple[int, str, str | None, ForeignAbsenceBranchProof]] = []
        new_method_count = 0
        for site_line, site_item in disjoint_sites:
            probe_name = "__nra_probe_absence_method"
            try:
                probe_proof = ForeignAbsenceBranchProof.proved(
                    snapshot,
                    target,
                    site_line,
                    owner_target,
                    probe_name,
                    None,
                    subject_source=subject_source,
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            if len(probe_proof.matching_existing_methods) == 1:
                chosen_name = probe_proof.matching_existing_methods[0]
                chosen_doc: str | None = None
            elif (
                matching_planned := next(
                    (
                        prev_name
                        for _prev_line, prev_name, _prev_doc, prev_proof in planned_sites
                        if prev_proof.is_async == probe_proof.is_async
                        and tuple(a.param_name for a in prev_proof.captured_args)
                        == tuple(a.param_name for a in probe_proof.captured_args)
                        and tuple(ast.dump(s) for s in prev_proof.method_body)
                        == tuple(ast.dump(s) for s in probe_proof.method_body)
                    ),
                    None,
                )
            ) is not None:
                chosen_name = matching_planned
                chosen_doc = None
            elif pick is not None:
                new_method_count += 1
                if new_method_count > 1:
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"`{primary.symbol}` has {len(disjoint_sites)} distinct absence branches; "
                            f"supply distinct domain method names instead of numbering `{pick.name}`",
                            NeededInput.OWNER_PICK,
                        )
                    )
                chosen_name = pick.name
                chosen_doc = pick.judgement
            elif len(disjoint_sites) == 1 and site_item.is_whole_function and not is_dunder:
                chosen_name = function.name
                chosen_doc = ast.get_docstring(function)
            else:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"embedded absence probe in `{primary.symbol}` ({len(disjoint_sites)} branch(es)) can push onto "
                        f"`{probe_proof.owner.qualname}`; supply `owner` `{primary.symbol}` with a "
                        "method name and one-line judgement in `--codemod-owner-picks`",
                        NeededInput.OWNER_PICK,
                    )
                )
            try:
                proved_site = ForeignAbsenceBranchProof.proved(
                    snapshot,
                    target,
                    site_line,
                    owner_target,
                    chosen_name,
                    chosen_doc,
                    subject_source=subject_source,
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            planned_sites.append((site_line, chosen_name, chosen_doc, proved_site))

        first_proof = planned_sites[0][3]
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{PushForeignAbsenceBranchOperation.operation_key_value}",
            reason=first_proof.rationale(),
        )
        try:
            for site_line, chosen_name, chosen_doc, proved_site in planned_sites:
                operation = PushForeignAbsenceBranchOperation(
                    target=target,
                    test_line=site_line,
                    owner=SourceRewriteTarget(
                        file_path=proved_site.owner.file_path,
                        qualname=proved_site.owner.qualname,
                    ),
                    method_name=chosen_name,
                    docstring=chosen_doc,
                    subject_source=subject_source,
                )
                recipe = recipe.with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "AbsenceBranchSite",
    "AssigningAbsenceBranchSite",
    "ForeignAbsenceBranchProof",
    "ForeignAbsenceProbeFindingRecipeSynthesizer",
    "ParsedAbsenceProbe",
    "PrefixGuardedAndAssigningAbsenceBranchSite",
    "PushForeignAbsenceBranchOperation",
    "ReturningAbsenceBranchSite",
    "TernaryAbsenceBranchSite",
    "VoidAbsenceBranchSite",
    "find_absence_branch_site",
)
