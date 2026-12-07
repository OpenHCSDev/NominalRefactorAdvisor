"""Push a type test on a scanned class family onto a polymorphic method of that family.

When a consumer branches on `isinstance(x, Sub)`, `issubclass(cls, Sub)`,
`type(x) is Sub`, `cls is Sub`, or a class pattern `case Sub():` for classes the
scan declares, and every runtime value of `x` is proved to belong to a closed
scanned family rooted at `Base`, moving each arm's body onto its tested class as
an override of one `Base` method deletes the type test at the consumer.

Whole-function dispatches reuse the enclosing function's name automatically when
it is unbound on the family; embedded dispatches inside larger functions ask for
a method name and one-line docstring via `--codemod-owner-picks` (`OWNER_PICK`).
"""

from __future__ import annotations

import ast
import builtins
import copy
import io
import keyword as keyword_module
import re
import textwrap
import tokenize
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar, cast

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    exception_types,
    kwarg_parameters,
    match_guards,
    match_patterns,
    optional_values,
    vararg_parameters,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_tools import (
    AstParentIndex,
    ParsedModule,
    PythonSourcePathPolicy,
)
from nominal_refactor_advisor.class_index import (
    CompactIndexedClass,
    ModuleNominalBindingWitness,
)
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclarationMroType
from nominal_refactor_advisor.codemod_declaration_source import (
    ClassHeaderSpanSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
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
    PhysicalSourceEdit,
    SourceInsertion,
    SourceLineSpan,
    SourceSpanDeletion,
    SourceTextGeometry,
    SourceTextSpan,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.codemod_spacing import (
    SourceInsertionBoundary,
    SourceInsertionLayer,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.declared_receivers import (
    DeclaredClassObject,
    DeclaredInstance,
)
from nominal_refactor_advisor.models import (
    OwnTypeTestMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import (
    InferredReceiverType,
    ProbeOwnerResolver,
    ReceiverSpan,
)
from nominal_refactor_advisor.refactor_concepts import TypeTestDispatchConcept
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod,
    closed_parameter_call_argument_spans,
)
from nominal_refactor_advisor.refactors.class_overlap import obsolete_import_edits
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
)
from nominal_refactor_advisor.source_index import AstTargetNodeKind

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class DispatchKind(ABC):
    """Whether the tested value is an instance (`self`) or a class (`cls`)."""

    receiver: ClassVar[str]
    decorators: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def unwrap_annotation(self, annotation: ast.expr) -> ast.expr | None:
        raise NotImplementedError

    @abstractmethod
    def require_inferred_compatible(
        self, answer: InferredReceiverType, spelled_subject: str
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def matches_method_decorators(self, decorators: Sequence[ast.expr]) -> bool:
        raise NotImplementedError

    @abstractmethod
    def in_place_override_decorators(
        self, function: FunctionNode, base_node: ast.ClassDef
    ) -> tuple[str, ...] | None:
        """Decorators for subclass overrides when splitting `function` on `base_node` in place."""
        raise NotImplementedError

    def direct_subject_symbol(
        self,
        resolver: AnsweredMethod,
        source_path: str,
        subject: ast.expr,
        parents: AstParentIndex,
    ) -> str | None:
        """Scanned class symbol when `subject` itself denotes a class object (`issubclass(Sub, Base)`)."""
        del resolver, source_path, subject, parents
        return None


@dataclass(frozen=True)
class InstanceDispatchKind(DispatchKind):
    """Instance dispatch: plain method with `self`."""

    receiver: ClassVar[str] = "self"

    def unwrap_annotation(self, annotation: ast.expr) -> ast.expr | None:
        match annotation:
            case ast.Subscript(value=ast.Name(id="type")):
                return None
            case ast.Subscript(value=inner):
                return inner
        return annotation

    def require_inferred_compatible(
        self, answer: InferredReceiverType, spelled_subject: str
    ) -> None:
        if re.search(r"\bNone\b", answer.spelled) or not answer.instances:
            raise NeedsInput(
                f"the type checker infers `{answer.spelled}` for `{spelled_subject}`, "
                "whose values are not all instances with methods: decode it into the "
                "family where it enters",
                NeededInput.SOURCE_CHANGE,
            )

    def matches_method_decorators(self, decorators: Sequence[ast.expr]) -> bool:
        return not decorators

    def in_place_override_decorators(
        self, function: FunctionNode, base_node: ast.ClassDef
    ) -> tuple[str, ...] | None:
        if not function.decorator_list:
            return ()
        if (
            len(function.decorator_list) == 1
            and isinstance(function.decorator_list[0], ast.Name)
            and function.decorator_list[0].id == "property"
        ):
            for stmt in base_node.body:
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for dec in stmt.decorator_list:
                    match dec:
                        case ast.Attribute(
                            value=ast.Name(id=prop_name), attr="setter" | "deleter"
                        ) if prop_name == function.name:
                            return None
            return ("@property",)
        return None


@dataclass(frozen=True)
class ClassDispatchKind(DispatchKind):
    """Class dispatch: `@classmethod` with `cls`."""

    receiver: ClassVar[str] = "cls"
    decorators: ClassVar[tuple[str, ...]] = ("@classmethod",)

    def unwrap_annotation(self, annotation: ast.expr) -> ast.expr | None:
        match annotation:
            case ast.Subscript(value=ast.Name(id="type"), slice=inner):
                return inner
        return None

    def require_inferred_compatible(
        self, answer: InferredReceiverType, spelled_subject: str
    ) -> None:
        if re.search(r"\bNone\b", answer.spelled) or answer.instances:
            raise NeedsInput(
                f"the type checker infers `{answer.spelled}` for `{spelled_subject}`, "
                "which is not a class type (`type[Base]`)",
                NeededInput.SOURCE_CHANGE,
            )

    def matches_method_decorators(self, decorators: Sequence[ast.expr]) -> bool:
        return (
            len(decorators) == 1
            and isinstance(decorators[0], ast.Name)
            and decorators[0].id == "classmethod"
        )

    def in_place_override_decorators(
        self, function: FunctionNode, base_node: ast.ClassDef
    ) -> tuple[str, ...] | None:
        del base_node
        if self.matches_method_decorators(function.decorator_list):
            return self.decorators
        return None

    def direct_subject_symbol(
        self,
        resolver: AnsweredMethod,
        source_path: str,
        subject: ast.expr,
        parents: AstParentIndex,
    ) -> str | None:
        return resolver.class_symbol(
            source_path, subject, cast(dict[ast.AST, ast.AST], parents)
        )


@dataclass(frozen=True)
class ParsedTypeTest:
    """One parsed type test expression: `isinstance`, `issubclass`, `type(x) is`, `x is`."""

    subject: ast.expr
    tested_exprs: tuple[ast.expr, ...]
    kind: DispatchKind
    negated: bool
    exact: bool
    test_node: ast.expr


def _is_pure_subject(expr: ast.expr) -> bool:
    """Whether `expr` is a side-effect-free `Name` or attribute chain (`a.b.c`)."""

    current = expr
    while isinstance(current, ast.Attribute):
        current = current.value
    return isinstance(current, ast.Name)


def _is_dispatchable_type_test_subject(expr: ast.expr) -> bool:
    """Pure Name/Attribute chain, or single-evaluation Call/Subscript chain."""

    if _is_pure_subject(expr):
        return True
    if not isinstance(expr, (ast.Attribute, ast.Call, ast.Subscript)):
        return False
    return _is_dispatchable_match_subject(expr)


def _looks_like_class_reference(expr: ast.expr) -> bool:
    """Whether `expr` is a `Name` or `Attribute` whose leaf name starts uppercase."""

    match expr:
        case ast.Name(id=leaf) | ast.Attribute(attr=leaf):
            stripped = leaf.lstrip("_")
            return bool(stripped) and stripped[0].isupper()
    return False


def _unpack_exact_class_members(expr: ast.expr) -> tuple[ast.expr, ...] | None:
    """Unpack `(SubA, SubB)`, `{SubA, SubB}`, `[SubA, SubB]`, or `frozenset((SubA, SubB))`."""

    elts: list[ast.expr]
    match expr:
        case ast.Tuple(elts=items) | ast.Set(elts=items) | ast.List(elts=items):
            elts = items
        case ast.Call(
            func=ast.Name(id="frozenset" | "set"),
            args=[ast.Tuple(elts=items) | ast.Set(elts=items) | ast.List(elts=items)],
            keywords=[],
        ):
            elts = items
        case _:
            return None
    if not elts or not all(_looks_like_class_reference(item) for item in elts):
        return None
    return tuple(elts)


def _unpack_type_targets(expr: ast.expr) -> tuple[ast.expr, ...] | None:
    match expr:
        case ast.Tuple(elts=elts) if elts:
            return tuple(elts)
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            left_items = _unpack_type_targets(left)
            right_items = _unpack_type_targets(right)
            if left_items is not None and right_items is not None:
                return (*left_items, *right_items)
            return None
        case ast.Name() | ast.Attribute():
            return (expr,)
    return None


def _parse_type_test(expr: ast.expr) -> ParsedTypeTest | None:
    negated = False
    inner = expr
    match expr:
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            negated = True
            inner = operand
    match inner:
        case ast.Call(
            func=ast.Name(id="issubclass"),
            args=[
                ast.Call(func=ast.Name(id="type"), args=[subject], keywords=[]),
                target,
            ],
            keywords=[],
        ) if _is_dispatchable_type_test_subject(subject):
            targets = _unpack_type_targets(target)
            if targets is None:
                return None
            return ParsedTypeTest(subject, targets, InstanceDispatchKind(), negated, False, expr)
        case ast.Call(
            func=ast.Name(id="isinstance" | "issubclass" as func_name),
            args=[subject, target],
            keywords=[],
        ) if _is_dispatchable_type_test_subject(subject):
            targets = _unpack_type_targets(target)
            if targets is None:
                return None
            kind: DispatchKind = (
                ClassDispatchKind()
                if func_name == "issubclass"
                else InstanceDispatchKind()
            )
            return ParsedTypeTest(subject, targets, kind, negated, False, expr)
        case ast.Compare(
            left=ast.Call(func=ast.Name(id="type"), args=[subject], keywords=[]),
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Name() | ast.Attribute() as target],
        ) if _is_dispatchable_type_test_subject(subject):
            is_negated = negated ^ isinstance(op, ast.IsNot)
            return ParsedTypeTest(
                subject, (target,), InstanceDispatchKind(), is_negated, True, expr
            )
        case ast.Compare(
            left=subject,
            ops=[ast.Is() | ast.IsNot() as op],
            comparators=[ast.Name() | ast.Attribute() as target],
        ) if _is_dispatchable_type_test_subject(subject):
            is_negated = negated ^ isinstance(op, ast.IsNot)
            return ParsedTypeTest(
                subject, (target,), ClassDispatchKind(), is_negated, True, expr
            )
        case ast.Compare(
            left=subject,
            ops=[ast.In() | ast.NotIn() as op],
            comparators=[container],
        ) if _is_dispatchable_type_test_subject(subject):
            targets = _unpack_exact_class_members(container)
            if targets is None:
                return None
            is_negated = negated ^ isinstance(op, ast.NotIn)
            return ParsedTypeTest(
                subject, targets, ClassDispatchKind(), is_negated, True, expr
            )
        case ast.BoolOp(op=ast.Or() | ast.And() as bool_op, values=values) if (
            len(values) >= 2
        ):
            want_negated = isinstance(bool_op, ast.And)
            parsed_parts: list[ParsedTypeTest] = []
            for value in values:
                part = _parse_type_test(value)
                if part is None or part.negated != want_negated:
                    return None
                parsed_parts.append(part)
            first = parsed_parts[0]
            first_dump = ast.dump(first.subject)
            first_kind_type = type(first.kind)
            if any(
                ast.dump(part.subject) != first_dump
                or type(part.kind) is not first_kind_type
                or part.exact != first.exact
                for part in parsed_parts[1:]
            ):
                return None
            combined_targets = tuple(
                target for part in parsed_parts for target in part.tested_exprs
            )
            return ParsedTypeTest(
                first.subject,
                combined_targets,
                first.kind,
                negated ^ want_negated,
                first.exact,
                expr,
            )
    return None


def _tested_leaf_names(tested_exprs: Sequence[ast.expr]) -> frozenset[str]:
    names: set[str] = set()
    for expr in tested_exprs:
        match expr:
            case ast.Name(id=leaf) | ast.Attribute(attr=leaf):
                names.add(leaf)
    return frozenset(names)


def _matches_preferred_tested(
    parsed: ParsedTypeTest,
    preferred_tested_names: frozenset[str],
) -> bool:
    return not preferred_tested_names or bool(
        _tested_leaf_names(parsed.tested_exprs) & preferred_tested_names
    )


@dataclass(frozen=True)
class TypeTestArm:
    """One arm of a type-test dispatch targeting one or more classes."""

    tested_exprs: tuple[ast.expr, ...]
    body: tuple[ast.stmt, ...]
    exact: bool
    alias: str | None = None
    embeds_default: bool = False
    falls_through_to_default: bool = False

    def is_exact_base_arm(self) -> bool:
        return self.exact and not self.falls_through_to_default and not self.embeds_default

    def is_plain_tautological_arm(self) -> bool:
        if self.exact or self.embeds_default or self.falls_through_to_default:
            return False
        return self.alias is None and len(self.tested_exprs) == 1


@dataclass(frozen=True)
class DispatchSite(ABC):
    """One consumer-side type-test site normalized into arms plus a base default."""

    subject: ast.expr
    kind: DispatchKind
    arms: tuple[TypeTestArm, ...]
    default_body: tuple[ast.stmt, ...]
    is_whole_function: bool
    test_nodes: tuple[ast.AST, ...]

    @abstractmethod
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        raise NotImplementedError

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return call_expr

    def render_in_place_default(
        self, default_body: tuple[ast.stmt, ...], line_indent: str = ""
    ) -> str | None:
        """Render the replacement text for `default_body` when splitting a base method in place."""
        del default_body, line_indent
        return None

    @property
    def checks_local_store_escapes(self) -> bool:
        return False

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return ()

    def tested_expr_nodes(self) -> tuple[ast.AST, ...]:
        return tuple(
            expr for arm in self.arms for expr in arm.tested_exprs
        )

    @property
    def propagates_function_return_type(self) -> bool:
        return self.is_whole_function

    @property
    def is_void_method(self) -> bool:
        return False

    @property
    def is_yielding(self) -> bool:
        return False

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None

    @property
    def returns_constant_bool(self) -> bool:
        return False

    @property
    def covers_whole_expression(self) -> bool:
        """Whether this expression-level dispatch replaces the entire enclosing expression."""
        return True

    @property
    def reassigned_targets(self) -> frozenset[str]:
        """Outer locals explicitly passed in, rebound/augmented, and returned by the pushed method."""
        return frozenset()

    def has_single_evaluation_subject(self) -> bool:
        """Whether evaluating `self.subject` once at the dispatch call preserves side effects."""

        if _is_pure_subject(self.subject):
            return True
        subject_dump = ast.dump(self.subject)
        body_nodes: list[ast.AST] = [
            stmt
            for body in (*(arm.body for arm in self.arms), self.default_body)
            for stmt in body
        ]
        return not _expr_occurs_in_nodes(subject_dump, body_nodes)

    def tautological_unwrap_edit(
        self, geometry: SourceTextGeometry
    ) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        """Return `(start, end, replacement, obsolete_nodes)` unwrapping a proved-always-true test."""
        del geometry
        return None

    def with_tautological_conjunction(self) -> DispatchSite:
        """Fold consecutive same-subject `and`-chained positive type tests for tautological unwrapping."""
        return self

    @property
    def extra_conjunctive_tested_exprs(self) -> tuple[ast.expr, ...]:
        """Additional tested class expressions proved alongside `arms[0].tested_exprs` in an `and`-chain."""
        return ()

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        """Promote this void branch to return and assign `target_names` when supported."""

        del target_names, arms, default_body, reassigned_targets
        return None


class _GuardedNoTautologicalUnwrap:
    """Mixin for dispatch sites carrying an extra guard or loop control that blocks direct unwrapping."""

    def tautological_unwrap_edit(
        self, geometry: SourceTextGeometry
    ) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        del geometry
        return None


@dataclass(frozen=True)
class TernaryDispatchSite(DispatchSite):
    """`a if isinstance(x, Sub) else b` replaced inline by `x.method(...)`."""

    node: ast.IfExp

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.node)

    def tautological_unwrap_edit(
        self, geometry: SourceTextGeometry
    ) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        if len(self.arms) != 1:
            return None
        branch_expr = (
            self.node.orelse
            if isinstance(self.node.test, ast.UnaryOp)
            and isinstance(self.node.test.op, ast.Not)
            else self.node.body
        )
        segment = geometry.segment_for_node(branch_expr)
        if segment is None:
            return None
        start, end = geometry.required_node_offsets(self.node)
        if SourceTextSpan(start, end).contains_comment(geometry.source):
            return None
        return start, end, segment, (self.node,)

    def render_in_place_default(
        self, default_body: tuple[ast.stmt, ...], line_indent: str = ""
    ) -> str | None:
        del line_indent
        if len(default_body) == 1 and isinstance(default_body[0], ast.Return):
            for value in optional_values(default_body[0]):
                return ast.unparse(ast.fix_missing_locations(value))
        return None


@dataclass(frozen=True)
class PrefixGuardedTernaryDispatchSite(_GuardedNoTautologicalUnwrap, TernaryDispatchSite):
    """Ternary type test preceded by a short-circuiting boolean prefix guard."""

    guard_expr: ast.expr
    short_circuit_expr: ast.expr

    @property
    def covers_whole_expression(self) -> bool:
        return False


@dataclass(frozen=True)
class PrefixGuardedAndTernaryDispatchSite(PrefixGuardedTernaryDispatchSite):
    """`A if PREFIX and [not] TEST else B` replaced by `x.method(...) if PREFIX else B`."""

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return (
            f"{call_expr} if {ast.unparse(self.guard_expr)} "
            f"else {ast.unparse(self.short_circuit_expr)}"
        )


@dataclass(frozen=True)
class PrefixGuardedOrTernaryDispatchSite(PrefixGuardedTernaryDispatchSite):
    """`A if PREFIX or [not] TEST else B` replaced by `A if PREFIX else x.method(...)`."""

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return (
            f"{ast.unparse(self.short_circuit_expr)} if {ast.unparse(self.guard_expr)} "
            f"else {call_expr}"
        )


@dataclass(frozen=True)
class BooleanPredicateDispatchSite(DispatchSite):
    """`return isinstance(x, Sub)` replaced by `return x.method()`."""

    predicate_expr: ast.expr
    conjunctive_tested_exprs: tuple[ast.expr, ...] = field(default=(), kw_only=True)

    @property
    def extra_conjunctive_tested_exprs(self) -> tuple[ast.expr, ...]:
        return self.conjunctive_tested_exprs

    @property
    def constant_tautological_obsolete_nodes(self) -> tuple[ast.AST, ...]:
        return (self.predicate_expr,)

    def with_tautological_conjunction(self) -> DispatchSite:
        if (
            len(self.arms) != 1
            or not self.arms[0].is_plain_tautological_arm()
            or not isinstance(self.predicate_expr, ast.BoolOp)
            or not isinstance(self.predicate_expr.op, ast.And)
            or len(self.test_nodes) != 1
            or self.predicate_expr.values[0] is not self.test_nodes[0]
        ):
            return self
        first_parsed = _parse_type_test(self.predicate_expr.values[0])
        if first_parsed is None or first_parsed.negated or first_parsed.exact:
            return self
        subject_dump = ast.dump(self.subject)
        extra_tested: list[ast.expr] = []
        collected_nodes: list[ast.AST] = [self.test_nodes[0]]
        consumed = 1
        for value in self.predicate_expr.values[1:]:
            candidate = _parse_type_test(value)
            if (
                candidate is None
                or candidate.negated
                or candidate.exact
                or len(candidate.tested_exprs) != 1
                or candidate.kind != self.kind
                or ast.dump(candidate.subject) != subject_dump
            ):
                break
            extra_tested.append(candidate.tested_exprs[0])
            collected_nodes.append(candidate.test_node)
            consumed += 1
        if not extra_tested:
            return self
        rest_values = self.predicate_expr.values[consumed:]
        arm_value: ast.expr = (
            ast.Constant(value=True)
            if not rest_values
            else (
                rest_values[0]
                if len(rest_values) == 1
                else ast.BoolOp(op=ast.And(), values=rest_values)
            )
        )
        return BooleanPredicateDispatchSite(
            subject=self.subject,
            kind=self.kind,
            arms=(
                TypeTestArm(
                    self.arms[0].tested_exprs,
                    (ast.Return(value=arm_value),),
                    self.arms[0].exact,
                ),
            ),
            default_body=self.default_body,
            is_whole_function=self.is_whole_function,
            test_nodes=tuple(collected_nodes),
            predicate_expr=self.predicate_expr,
            conjunctive_tested_exprs=tuple(extra_tested),
        )

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.predicate_expr)

    def render_in_place_default(
        self, default_body: tuple[ast.stmt, ...], line_indent: str = ""
    ) -> str | None:
        del line_indent
        if len(default_body) == 1 and isinstance(default_body[0], ast.Return):
            for value in optional_values(default_body[0]):
                return ast.unparse(ast.fix_missing_locations(value))
        return None

    @property
    def is_yielding(self) -> bool:
        return False

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None

    @property
    def returns_constant_bool(self) -> bool:
        return all(
            len(body) == 1
            and isinstance(body[0], ast.Return)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, bool)
            for body in (*(arm.body for arm in self.arms), self.default_body)
        )

    def tautological_unwrap_edit(
        self, geometry: SourceTextGeometry
    ) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        if len(self.arms) != 1:
            return None
        arm_body = self.arms[0].body
        if (
            len(arm_body) != 1
            or not isinstance(arm_body[0], ast.Return)
            or arm_body[0].value is None
        ):
            return None
        start, end = self.replaced_offsets(geometry)
        if SourceTextSpan(start, end).contains_comment(geometry.source):
            return None
        value = arm_body[0].value
        match value:
            case ast.Constant(value=bool() as flag):
                replacement = repr(flag)
                obsolete = self.constant_tautological_obsolete_nodes
            case ast.BoolOp(values=[first_val, *_, last_val]):
                first_start, _ = geometry.required_node_offsets(first_val)
                _, last_end = geometry.required_node_offsets(last_val)
                replacement = geometry.source[first_start:last_end]
                obsolete = self.test_nodes
            case _:
                segment = geometry.segment_for_node(value)
                if segment is None:
                    return None
                replacement = segment
                obsolete = self.test_nodes
        return start, end, replacement, obsolete


@dataclass(frozen=True)
class BoolOpSuffixDispatchSite(BooleanPredicateDispatchSite):
    """Suffix `isinstance(x, Sub) and/or REST` inside a longer `BoolOp`."""

    end_expr: ast.expr

    @property
    def constant_tautological_obsolete_nodes(self) -> tuple[ast.AST, ...]:
        return self.test_nodes

    def with_tautological_conjunction(self) -> DispatchSite:
        return self

    @property
    def covers_whole_expression(self) -> bool:
        return False

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.predicate_expr)
        _, end = geometry.required_node_offsets(self.end_expr)
        tail = geometry.source[start:]
        rel_end = end - start
        line_offsets = [0]
        for line in tail.splitlines(keepends=True):
            line_offsets.append(line_offsets[-1] + len(line))
        depth = 0
        for tok in tokenize.generate_tokens(io.StringIO(tail).readline):
            tok_end = line_offsets[tok.end[0] - 1] + tok.end[1]
            if tok.type == tokenize.OP:
                if tok.string in ("(", "[", "{"):
                    depth += 1
                elif tok.string in (")", "]", "}"):
                    if depth == 0:
                        break
                    depth -= 1
                    if tok_end > rel_end and depth == 0:
                        return start, start + tok_end
            if tok_end >= rel_end and depth == 0:
                break
        return start, end


@dataclass(frozen=True)
class ElifDispatchSite(DispatchSite):
    """`elif` branch rewritten to `else:\\n    <inner replacement>` so mutual exclusion holds."""

    inner: DispatchSite

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return self.inner.replaced_offsets(geometry)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        body_indent = f"{line_indent}    "
        inner_rendered = self.inner.render_call_replacement(call_expr, body_indent)
        return f"else:\n{body_indent}{inner_rendered}"

    def render_in_place_default(
        self, default_body: tuple[ast.stmt, ...], line_indent: str = ""
    ) -> str | None:
        body_indent = f"{line_indent}    "
        inner_rendered = self.inner.render_in_place_default(default_body, body_indent)
        if inner_rendered is None:
            return None
        return f"else:\n{body_indent}{inner_rendered}"

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.inner.replaced_ast_nodes()

    def has_single_evaluation_subject(self) -> bool:
        return self.inner.has_single_evaluation_subject()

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
    def is_yielding(self) -> bool:
        return False

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None

    @property
    def returns_constant_bool(self) -> bool:
        return self.inner.returns_constant_bool

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return self.inner.reassigned_targets

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        promoted = self.inner.with_assigning_targets(
            target_names,
            arms,
            default_body,
            reassigned_targets=reassigned_targets,
        )
        if promoted is None:
            return None
        return ElifDispatchSite(
            subject=promoted.subject,
            kind=promoted.kind,
            arms=promoted.arms,
            default_body=promoted.default_body,
            is_whole_function=False,
            test_nodes=promoted.test_nodes,
            inner=promoted,
        )


@dataclass(frozen=True)
class StatementDispatchSite(DispatchSite):
    """`if/elif/else`, early-return `if`, or `match` replaced by a statement call."""

    replaced_nodes: tuple[ast.stmt, ...]

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start, _ = geometry.required_node_offsets(self.replaced_nodes[0])
        _, end = geometry.required_node_offsets(self.replaced_nodes[-1])
        return start, end

    def tautological_unwrap_edit(
        self, geometry: SourceTextGeometry
    ) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        if len(self.arms) != 1 or not self.replaced_nodes:
            return None
        first_stmt = self.replaced_nodes[0]
        if not isinstance(first_stmt, ast.If):
            return None
        arm_body = self.arms[0].body
        if not arm_body:
            return None
        is_negated = isinstance(first_stmt.test, ast.UnaryOp) and isinstance(
            first_stmt.test.op, ast.Not
        )
        if (
            is_negated
            and not first_stmt.orelse
            and len(self.replaced_nodes) == 1 + len(arm_body)
        ):
            guard_start, _ = geometry.required_node_offsets(first_stmt)
            next_start, _ = geometry.required_node_offsets(self.replaced_nodes[1])
            guard_line_start = geometry.source.rfind("\n", 0, guard_start) + 1
            next_line_start = geometry.source.rfind("\n", 0, next_start) + 1
            if (
                guard_line_start >= next_line_start
                or SourceTextSpan(guard_line_start, next_line_start).contains_comment(
                    geometry.source
                )
            ):
                return None
            return guard_line_start, next_line_start, "", (first_stmt,)
        if (
            not is_negated
            and len(self.replaced_nodes) == 1
            and len(first_stmt.body) == len(arm_body)
        ):
            start, end = geometry.required_node_offsets(first_stmt)
            if SourceTextSpan(start, end).contains_comment(geometry.source):
                return None
            line_start = geometry.source.rfind("\n", 0, start) + 1
            line_indent = geometry.source[line_start:start]
            if not line_indent.isspace() and line_indent:
                return None
            rendered = self.render_in_place_default(tuple(first_stmt.body), line_indent)
            if rendered is None:
                return None
            return start, end, rendered, (first_stmt,)
        return None

    def render_in_place_default(
        self, default_body: tuple[ast.stmt, ...], line_indent: str = ""
    ) -> str | None:
        lines = _render_indented_statements(default_body, line_indent)
        if not lines:
            return None
        first = lines[0][len(line_indent) :] if lines[0].startswith(line_indent) else lines[0]
        return "\n".join((first, *lines[1:]))

    @property
    def checks_local_store_escapes(self) -> bool:
        return not self.is_whole_function

    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return True

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        return AssigningStatementDispatchSite(
            subject=self.subject,
            kind=self.kind,
            arms=arms,
            default_body=default_body,
            is_whole_function=False,
            test_nodes=self.test_nodes,
            replaced_nodes=self.replaced_nodes,
            target_names=target_names,
            _reassigned_targets=reassigned_targets,
        )


    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        return YieldingStatementDispatchSite(
            subject=self.subject,
            kind=self.kind,
            arms=arms,
            default_body=default_body,
            is_whole_function=self.is_whole_function,
            test_nodes=self.test_nodes,
            replaced_nodes=self.replaced_nodes,
        )


@dataclass(frozen=True)
class YieldingStatementDispatchSite(StatementDispatchSite):
    """Synchronous generator type-test branch replaced by `yield from x.method(...)`."""

    @property
    def is_yielding(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return self.is_whole_function

    @property
    def is_void_method(self) -> bool:
        return False

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"yield from {call_expr}"

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None


class _ReassignedTargetsMixin:
    """Shared `reassigned_targets` property for dispatch sites tracking rebound outer locals."""

    _reassigned_targets: frozenset[str]

    @property
    def reassigned_targets(self) -> frozenset[str]:
        return self._reassigned_targets


class CompOffsetsMixin:
    """Shared offset calculation for comprehension dispatch and absence sites."""

    comp: ast.GeneratorExp | ast.ListComp | ast.SetComp

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.comp)


class ComprehensionFlatteningRenderMixin(CompOffsetsMixin):
    """Shared flattening render for filtered comprehensions calling a yielding method."""

    remaining_last_ifs: tuple[ast.expr, ...]
    trailing_ifs: tuple[ast.expr, ...]
    item_name: str

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        new_comp = copy.deepcopy(self.comp)
        new_comp.elt = ast.Name(id=self.item_name, ctx=ast.Load())
        new_comp.generators[-1].ifs = [copy.deepcopy(expr) for expr in self.remaining_last_ifs]
        new_comp.generators.append(
            ast.comprehension(
                target=ast.Name(id=self.item_name, ctx=ast.Store()),
                iter=ast.parse(call_expr, mode="eval").body,
                ifs=[copy.deepcopy(expr) for expr in self.trailing_ifs],
                is_async=0,
            )
        )
        return ast.unparse(ast.fix_missing_locations(new_comp))


@dataclass(frozen=True)
class AnalysisDispatchSiteAdapter(_ReassignedTargetsMixin, DispatchSite):
    """Minimal `DispatchSite` view so absence/threaded sites reuse body-analysis helpers."""

    _reassigned_targets: frozenset[str] = frozenset()
    _is_yielding: bool = False

    @property
    def is_yielding(self) -> bool:
        return self._is_yielding

    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        raise NotImplementedError


@dataclass(frozen=True)
class AssigningStatementDispatchSite(
    _ReassignedTargetsMixin, _GuardedNoTautologicalUnwrap, StatementDispatchSite
):
    """Type-test branch computing or updating one or more locals, replaced by `a, b = x.method(...)`."""

    target_names: tuple[str, ...]
    _reassigned_targets: frozenset[str] = frozenset()

    @property
    def checks_local_store_escapes(self) -> bool:
        return False

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return False

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"{', '.join(self.target_names)} = {call_expr}"

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None


@dataclass(frozen=True)
class PrefixGuardedAndAssigningDispatchSite(AssigningStatementDispatchSite):
    """`if PREFIX and [not] TEST: target = ...` replaced by
    `if PREFIX:\\n    target = x.method(...)`."""

    guard_expr: ast.expr = ast.Constant(value=True)

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return (
            f"if {ast.unparse(self.guard_expr)}:\n"
            f"{line_indent}    {', '.join(self.target_names)} = {call_expr}"
        )


@dataclass(frozen=True)
class ReturningStatementDispatchSite(StatementDispatchSite):
    """Returning `if/elif/else`, early-return `if`, or `match` replaced by `return x.method(...)`."""

    @property
    def checks_local_store_escapes(self) -> bool:
        return False

    @property
    def propagates_function_return_type(self) -> bool:
        return True

    @property
    def is_void_method(self) -> bool:
        return False

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        del line_indent
        return f"return {call_expr}"

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None


@dataclass(frozen=True)
class PrefixGuardedStatementDispatchSite(_GuardedNoTautologicalUnwrap, StatementDispatchSite):
    """Void `if PREFIX and isinstance(x, Sub): body` replaced by `if PREFIX:\\n    x.method(...)`."""

    guard_expr: ast.expr

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"if {ast.unparse(self.guard_expr)}:\n{line_indent}    {call_expr}"

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        return PrefixGuardedAndAssigningDispatchSite(
            subject=self.subject,
            kind=self.kind,
            arms=arms,
            default_body=default_body,
            is_whole_function=False,
            test_nodes=self.test_nodes,
            replaced_nodes=self.replaced_nodes,
            target_names=target_names,
            _reassigned_targets=reassigned_targets,
            guard_expr=self.guard_expr,
        )


@dataclass(frozen=True)
class PrefixGuardedAndReturningDispatchSite(_GuardedNoTautologicalUnwrap, StatementDispatchSite):
    """Returning `if PREFIX and [not] TEST [and SUFFIX]: return ...` with a trivial pure
    fallback return replaced by `if PREFIX:\\n    return x.method(...)\\n<fallback>`."""

    guard_expr: ast.expr
    fallback_return: ast.Return

    @property
    def checks_local_store_escapes(self) -> bool:
        return False

    @property
    def propagates_function_return_type(self) -> bool:
        return True

    @property
    def is_void_method(self) -> bool:
        return False

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return (
            f"if {ast.unparse(self.guard_expr)}:\n"
            f"{line_indent}    return {call_expr}\n"
            f"{line_indent}{ast.unparse(self.fallback_return)}"
        )

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None


def _render_indented_statements(
    statements: Sequence[ast.stmt], body_indent: str
) -> list[str]:
    return [
        f"{body_indent}{raw}" if raw else ""
        for stmt in statements
        for raw in ast.unparse(ast.fix_missing_locations(stmt)).splitlines()
    ]


@dataclass(frozen=True)
class PrefixGuardedOrDispatchSite(_GuardedNoTautologicalUnwrap, StatementDispatchSite):
    """`if PREFIX or not isinstance(x, Sub): early_exit` + tail/else replaced by
    `if PREFIX:\\n    <early_exit>\\n[return ]x.method(...)`."""

    guard_expr: ast.expr
    guard_body: tuple[ast.stmt, ...]
    returns_value: bool

    @property
    def checks_local_store_escapes(self) -> bool:
        return not self.returns_value

    @property
    def propagates_function_return_type(self) -> bool:
        return self.returns_value

    @property
    def is_void_method(self) -> bool:
        return not self.returns_value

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

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None


@dataclass(frozen=True)
class OrElseGuardedStatementDispatchSite(_GuardedNoTautologicalUnwrap, StatementDispatchSite):
    """Void `if PREFIX or TEST: body` replaced by `if PREFIX:\\n    body\\nelse:\\n    x.method(...)`."""

    guard_expr: ast.expr
    guard_body: tuple[ast.stmt, ...]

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

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None


@dataclass(frozen=True)
class LoopBoolReturnDispatchSite(_GuardedNoTautologicalUnwrap, StatementDispatchSite):
    """Type-test or answer dispatch whose every early return yields one pure expression,
    replaced by `if x.method(...):\\n    return <expr>` (default `True`)."""

    return_expr: ast.expr = field(default_factory=lambda: ast.Constant(value=True))

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return False

    @property
    def is_yielding(self) -> bool:
        return False

    def with_yielding_arms(
        self,
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
    ) -> DispatchSite | None:
        del arms, default_body
        return None

    @property
    def returns_constant_bool(self) -> bool:
        return True

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return f"if {call_expr}:\n{line_indent}    return {ast.unparse(self.return_expr)}"

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None


@dataclass(frozen=True)
class LoopNonNoneReturnDispatchSite(_GuardedNoTautologicalUnwrap, StatementDispatchSite):
    """Loop body type-test dispatch whose every early return is proved non-`None`,
    replaced by `if (_found := x.method(...)) is not None:\\n    return _found`."""

    result_binding: str = "_found"

    @property
    def checks_local_store_escapes(self) -> bool:
        return True

    @property
    def propagates_function_return_type(self) -> bool:
        return False

    @property
    def is_void_method(self) -> bool:
        return False

    def render_call_replacement(self, call_expr: str, line_indent: str = "") -> str:
        return (
            f"if ({self.result_binding} := {call_expr}) is not None:\n"
            f"{line_indent}    return {self.result_binding}"
        )

    def with_assigning_targets(
        self,
        target_names: tuple[str, ...],
        arms: tuple[TypeTestArm, ...],
        default_body: tuple[ast.stmt, ...],
        *,
        reassigned_targets: frozenset[str] = frozenset(),
    ) -> DispatchSite | None:
        del target_names, arms, default_body, reassigned_targets
        return None


def _is_sibling_attribute(expr: ast.Attribute, subject: ast.expr) -> bool:
    """Whether `expr` reads a different attribute off the same receiver as `subject`."""

    return (
        isinstance(subject, ast.Attribute)
        and expr.attr != subject.attr
        and ast.dump(expr.value) == ast.dump(subject.value)
    )


def _subject_root_name(expr: ast.expr) -> str | None:
    current = expr
    while isinstance(current, ast.Attribute):
        current = current.value
    return current.id if isinstance(current, ast.Name) else None


def _is_pure_independent_guard(expr: ast.expr, subject: ast.expr) -> bool:
    """Whether `expr` is side-effect-free and does not guard `subject`
    (so evaluating `subject` before `expr` preserves short-circuit semantics)."""

    subject_root_name = _subject_root_name(subject)
    if subject_root_name is None:
        return False
    match expr:
        case ast.Constant():
            return True
        case ast.Name(id=name):
            return name != subject_root_name
        case ast.Attribute(value=value):
            if _is_sibling_attribute(expr, subject):
                return True
            return _is_pure_independent_guard(value, subject)
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return _is_pure_independent_guard(operand, subject)
        case ast.BoolOp(values=values):
            return all(_is_pure_independent_guard(v, subject) for v in values)
        case ast.Compare(left=left, comparators=comparators):
            return _is_pure_independent_guard(left, subject) and all(
                _is_pure_independent_guard(c, subject) for c in comparators
            )
    return False


def _is_trivial_pure_return_expr(expr: ast.expr) -> bool:
    """Whether `expr` is a pure literal, local name, or small container of them with no calls or attributes."""

    match expr:
        case ast.Constant() | ast.Name():
            return True
        case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
            return all(_is_trivial_pure_return_expr(elt) for elt in elts)
        case ast.Dict(keys=[]):
            return True
    return False


def _trivial_pure_return(statements: Sequence[ast.stmt]) -> ast.Return | None:
    """Return the sole `return` statement when `statements` is one pure, call-free `return`."""

    if len(statements) != 1 or not isinstance(statements[0], ast.Return):
        return None
    ret = statements[0]
    if all(
        _is_trivial_pure_return_expr(optional_value)
        for optional_value in optional_values(ret)
    ):
        return ret
    return None


def _expr_loads_name(node: ast.AST, name: str) -> bool:
    return any(
        isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Load)
        and child.id == name
        for child in ast.walk(node)
    )


def _assign_targets_name(targets: Sequence[ast.expr], name: str) -> bool:
    return any(
        isinstance(child, ast.Name)
        and isinstance(child.ctx, ast.Store)
        and child.id == name
        for target in targets
        for child in ast.walk(target)
    )


def _definitely_assigns_in_block(stmts: Sequence[ast.stmt], name: str) -> bool:
    for stmt in stmts:
        match stmt:
            case ast.Assign(targets=targets) if _assign_targets_name(targets, name):
                return True
            case ast.AnnAssign(target=ast.Name(id=target_name)) if (
                target_name == name and bool(optional_values(stmt))
            ):
                return True
            case ast.If(body=body, orelse=orelse) if orelse:
                body_ok = _definitely_assigns_in_block(body, name) or _always_terminates(
                    body
                )
                orelse_ok = _definitely_assigns_in_block(
                    orelse, name
                ) or _always_terminates(orelse)
                if body_ok and orelse_ok:
                    return True
    return False


def _reads_before_assign_in_block(stmts: Sequence[ast.stmt], name: str) -> bool:
    for stmt in stmts:
        match stmt:
            case ast.Assign(targets=targets, value=val):
                if _expr_loads_name(val, name):
                    return True
                if _assign_targets_name(targets, name):
                    return False
            case ast.AnnAssign(target=ast.Name(id=target_name)):
                for val in optional_values(stmt):
                    if _expr_loads_name(val, name):
                        return True
                    if target_name == name:
                        return False
            case ast.AugAssign(target=ast.Name(id=target_name), value=val):
                if target_name == name or _expr_loads_name(val, name):
                    return True
            case ast.If(test=test, body=body, orelse=orelse):
                if _expr_loads_name(test, name):
                    return True
                if _reads_before_assign_in_block(body, name):
                    return True
                if orelse and _reads_before_assign_in_block(orelse, name):
                    return True
                if (
                    orelse
                    and (
                        _definitely_assigns_in_block(body, name)
                        or _always_terminates(body)
                    )
                    and (
                        _definitely_assigns_in_block(orelse, name)
                        or _always_terminates(orelse)
                    )
                ):
                    return False
            case _:
                if _expr_loads_name(stmt, name):
                    return True
    return False


def _is_definitely_bound_before(
    function: FunctionNode, target_stmt: ast.AST, name: str
) -> bool:
    args = function.args
    param_names = {
        arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
    }
    for variadic in variadic_parameters(args):
        param_names.add(variadic.arg)
    if name in param_names:
        return True

    target_id = id(target_stmt)

    def search(stmts: Sequence[ast.stmt], bound: bool) -> bool | None:
        current = bound
        for stmt in stmts:
            if id(stmt) == target_id:
                return current
            match stmt:
                case ast.If(body=body, orelse=orelse):
                    for branch in (body, orelse):
                        found = search(branch, current)
                        if found is not None:
                            return found
                case (
                    ast.For(target=loop_target, body=body, orelse=orelse)
                    | ast.AsyncFor(target=loop_target, body=body, orelse=orelse)
                ):
                    loop_bound = current or _assign_targets_name((loop_target,), name)
                    found = search(body, loop_bound)
                    if found is not None:
                        return found
                    found = search(orelse, current)
                    if found is not None:
                        return found
                case ast.While(body=body, orelse=orelse):
                    for branch in (body, orelse):
                        found = search(branch, current)
                        if found is not None:
                            return found
                case (
                    ast.With(items=items, body=body)
                    | ast.AsyncWith(items=items, body=body)
                ):
                    with_bound = current or any(
                        _assign_targets_name((opt,), name)
                        for item in items
                        if isinstance((opt := item.optional_vars), ast.expr)
                    )
                    found = search(body, with_bound)
                    if found is not None:
                        return found
                case ast.Try(
                    body=body, handlers=handlers, orelse=orelse, finalbody=finalbody
                ):
                    found = search(body, current)
                    if found is not None:
                        return found
                    for handler in handlers:
                        h_bound = current or handler.name == name
                        found = search(handler.body, h_bound)
                        if found is not None:
                            return found
                    for branch in (orelse, finalbody):
                        found = search(branch, current)
                        if found is not None:
                            return found
                case ast.Match(cases=cases):
                    for case in cases:
                        found = search(case.body, current)
                        if found is not None:
                            return found
            if not current and _definitely_assigns_in_block((stmt,), name):
                current = True
        return None

    return bool(search(function.body, False))


def _is_docstring_stmt(statement: ast.stmt) -> bool:
    match statement:
        case ast.Expr(value=ast.Constant(value=str())):
            return True
    return False


def _body_without_docstring(function: FunctionNode) -> list[ast.stmt]:
    if function.body and _is_docstring_stmt(function.body[0]):
        return list(function.body[1:])
    return list(function.body)


def _always_terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether every control-flow path through `statements` returns or raises."""

    if not statements:
        return False
    last = statements[-1]
    match last:
        case ast.Return() | ast.Raise():
            return True
        case ast.If(body=body, orelse=orelse) if orelse:
            return _always_terminates(body) and _always_terminates(orelse)
        case ast.Try(body=body, handlers=handlers, orelse=[]):
            if handlers:
                return _always_terminates(body) and all(
                    _always_terminates(handler.body) for handler in handlers
                )
            return bool(last.finalbody) and _always_terminates(body)
        case ast.With(body=body) | ast.AsyncWith(body=body):
            return _always_terminates(body)
        case ast.Match(cases=cases) if (
            cases
            and not match_guards(cases[-1])
            and isinstance(cases[-1].pattern, ast.MatchAs)
            and not match_patterns(cases[-1].pattern)
        ):
            return all(_always_terminates(case.body) for case in cases)
    return False


def _iter_within_function(statements: Sequence[ast.stmt]) -> Iterator[ast.AST]:
    """Yield AST nodes in `statements` without descending into nested defs or classes."""

    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _has_any_return(statements: Sequence[ast.stmt]) -> bool:
    return any(isinstance(node, ast.Return) for node in _iter_within_function(statements))


def _has_value_return(statements: Sequence[ast.stmt]) -> bool:
    return any(
        isinstance(node, ast.Return) and optional_values(node)
        for node in _iter_within_function(statements)
    )


def _always_void_terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether every path exits via bare `return` or `raise`, never returning a value."""

    return _always_terminates(statements) and not _has_value_return(statements)


def _strip_trailing_bare_return(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if (
        statements
        and isinstance(statements[-1], ast.Return)
        and not optional_values(statements[-1])
    ):
        remaining = statements[:-1]
        return tuple(remaining) if remaining else (ast.Pass(),)
    return tuple(statements)


def _has_loop_escape(statements: Sequence[ast.stmt]) -> bool:
    """Whether `statements` contains `return`, `break`, or `continue` escaping an enclosing loop."""

    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Return, ast.Break, ast.Continue)):
            return True
        if isinstance(
            node,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _has_break_or_continue(statements: Sequence[ast.stmt]) -> bool:
    """Whether `statements` contains `break` or `continue` targeting an enclosing loop."""

    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Break, ast.Continue)):
            return True
        if isinstance(
            node,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _has_non_continue_loop_escape(statements: Sequence[ast.stmt]) -> bool:
    """Whether `statements` contains a `break` escaping the current loop or any `return`."""

    if _has_any_return(statements):
        return True
    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Break):
            return True
        if isinstance(
            node,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


class _LocalScopeNodeTransformer(ast.NodeTransformer):
    """AST transformer that stops at nested function and class scope boundaries."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return node


class _LoopContinueToReturnRewriter(_LocalScopeNodeTransformer):
    """Replace `continue` targeting the current loop with `return <value>`."""

    def __init__(self, return_value: ast.expr | None = None) -> None:
        self._return_value = return_value

    def visit_Continue(self, node: ast.Continue) -> ast.AST:
        value = (
            copy.deepcopy(self._return_value)
            if self._return_value is not None
            else None
        )
        return ast.copy_location(ast.Return(value=value), node)

    def visit_For(self, node: ast.For) -> ast.AST:
        return node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        return node


def _rewrite_loop_continues_to_returns(
    statements: Sequence[ast.stmt],
    *,
    return_value: ast.expr | None = None,
) -> tuple[ast.stmt, ...]:
    rewriter = _LoopContinueToReturnRewriter(return_value)
    return tuple(
        cast(ast.stmt, rewriter.visit(copy.deepcopy(stmt)))
        for stmt in statements
    )


class _BareReturnToExprRewriter(_LocalScopeNodeTransformer):
    """Replace top-level bare `return` with `return <expr>`, refusing value returns."""

    def __init__(self, return_value: ast.expr) -> None:
        self._return_value = return_value
        self.saw_value_return = False

    def visit_Return(self, node: ast.Return) -> ast.AST:
        match node:
            case ast.Return(value=None):
                return ast.copy_location(
                    ast.Return(value=copy.deepcopy(self._return_value)), node
                )
            case _:
                self.saw_value_return = True
                return node


def _assigning_return_expr(target_names: tuple[str, ...]) -> ast.expr:
    if len(target_names) == 1:
        return ast.Name(id=target_names[0], ctx=ast.Load())
    return ast.Tuple(
        elts=[ast.Name(id=name, ctx=ast.Load()) for name in target_names],
        ctx=ast.Load(),
    )


def _rewrite_bare_returns_for_assigning_targets(
    statements: Sequence[ast.stmt],
    target_names: tuple[str, ...],
) -> tuple[ast.stmt, ...] | None:
    """Rewrite bare `return` statements (originating from loop `continue`) to return `target_names`.

    Returns `None` if any top-level `return <value>` exists, since assigning-target
    promotion cannot preserve an enclosing value return.
    """

    rewriter = _BareReturnToExprRewriter(_assigning_return_expr(target_names))
    rewritten = tuple(
        cast(ast.stmt, rewriter.visit(copy.deepcopy(stmt)))
        for stmt in statements
    )
    if rewriter.saw_value_return:
        return None
    return rewritten


def _has_loop_break_or_yield(statements: Sequence[ast.stmt]) -> bool:
    """Whether `statements` contains a `break` targeting the current loop or any `yield`."""

    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Break, ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(
            node,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


_NON_NONE_BUILTIN_CALLS: frozenset[str] = frozenset(
    {
        "tuple",
        "list",
        "set",
        "frozenset",
        "dict",
        "str",
        "int",
        "float",
        "bool",
        "len",
        "bytes",
        "bytearray",
        "repr",
        "sum",
        "abs",
        "round",
        "sorted",
        "any",
        "all",
        "type",
        "id",
        "hash",
        "ord",
        "chr",
        "hex",
        "oct",
        "bin",
    }
)


def _is_not_none_guard_dumps(test: ast.expr) -> frozenset[str]:
    match test:
        case ast.Compare(
            left=left,
            ops=[ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ) if _is_pure_subject(left):
            return frozenset((ast.dump(left),))
        case ast.Compare(
            left=ast.Constant(value=None),
            ops=[ast.IsNot()],
            comparators=[right],
        ) if _is_pure_subject(right):
            return frozenset((ast.dump(right),))
        case ast.BoolOp(op=ast.And(), values=values):
            found: set[str] = set()
            for value in values:
                found.update(_is_not_none_guard_dumps(value))
            return frozenset(found)
    return frozenset()


def _is_none_guard_dump(test: ast.expr) -> str:
    match test:
        case ast.Compare(
            left=left,
            ops=[ast.Is()],
            comparators=[ast.Constant(value=None)],
        ) if _is_pure_subject(left):
            return ast.dump(left)
        case ast.Compare(
            left=ast.Constant(value=None),
            ops=[ast.Is()],
            comparators=[right],
        ) if _is_pure_subject(right):
            return ast.dump(right)
    return ""


def _expr_proved_non_none(
    expr: ast.expr,
    non_none_dumps: frozenset[str],
    subject_dump: str,
    tested_class_names: frozenset[str],
) -> bool:
    expr_dump = ast.dump(expr)
    if expr_dump == subject_dump or expr_dump in non_none_dumps:
        return True
    match expr:
        case (
            ast.Tuple()
            | ast.List()
            | ast.Set()
            | ast.Dict()
            | ast.JoinedStr()
            | ast.ListComp()
            | ast.SetComp()
            | ast.DictComp()
            | ast.GeneratorExp()
        ):
            return True
        case ast.Constant(value=val):
            return val is not None
        case ast.Call(func=ast.Name(id=func_name)):
            return (
                func_name in _NON_NONE_BUILTIN_CALLS
                or func_name in tested_class_names
            )
    return False


def _uniform_pure_return_expr(statements: Sequence[ast.stmt]) -> ast.expr | None:
    """When every non-nested `return` in `statements` yields the same pure constant or
    unreassigned local `Name`, return that expression; otherwise return `None`."""

    stored = _names_stored_in(statements)
    uniform: ast.expr | None = None
    uniform_dump: str | None = None
    stack: list[ast.AST] = list(statements)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Return):
            values = optional_values(node)
            if not values:
                return None
            val = values[0]
            if not (
                isinstance(val, ast.Constant)
                or (isinstance(val, ast.Name) and val.id not in stored)
            ):
                return None
            val_dump = ast.dump(val)
            if uniform_dump is None:
                uniform = val
                uniform_dump = val_dump
            elif val_dump != uniform_dump:
                return None
            continue
        stack.extend(ast.iter_child_nodes(node))
    return uniform


class _ReturnToTrueRewriter(_LocalScopeNodeTransformer):
    """Replace non-nested `return <expr>` statements with `return True`."""

    def visit_Return(self, node: ast.Return) -> ast.Return:
        return ast.copy_location(ast.Return(value=ast.Constant(value=True)), node)


def _rewrite_returns_to_true(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    rewriter = _ReturnToTrueRewriter()
    return tuple(rewriter.visit(copy.deepcopy(stmt)) for stmt in statements)


def _all_returns_proved_non_none(
    statements: Sequence[ast.stmt],
    subject_dump: str,
    tested_class_names: frozenset[str],
    initial_non_none: frozenset[str] = frozenset(),
) -> bool:
    seen_return = False

    def check_block(
        stmts: Sequence[ast.stmt], non_none: frozenset[str]
    ) -> bool:
        nonlocal seen_return
        current = non_none
        for stmt in stmts:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    continue
                case ast.Return():
                    seen_return = True
                    values = optional_values(stmt)
                    if not values or not _expr_proved_non_none(
                        values[0], current, subject_dump, tested_class_names
                    ):
                        return False
                case ast.If(test=test, body=body, orelse=orelse):
                    pos_dumps = _is_not_none_guard_dumps(test)
                    neg_dump = _is_none_guard_dump(test)
                    body_non_none = current | pos_dumps if pos_dumps else current
                    orelse_non_none = (
                        current | frozenset((neg_dump,)) if neg_dump else current
                    )
                    if not check_block(body, body_non_none):
                        return False
                    if not check_block(orelse, orelse_non_none):
                        return False
                    if neg_dump and not orelse and _always_terminates(body):
                        current = current | frozenset((neg_dump,))
                case ast.For(body=body, orelse=orelse) | ast.AsyncFor(
                    body=body, orelse=orelse
                ) | ast.While(body=body, orelse=orelse):
                    if not check_block(body, current) or not check_block(
                        orelse, current
                    ):
                        return False
                case ast.With(body=body) | ast.AsyncWith(body=body):
                    if not check_block(body, current):
                        return False
                case ast.Try(
                    body=body,
                    handlers=handlers,
                    orelse=orelse,
                    finalbody=finalbody,
                ):
                    if not check_block(body, current):
                        return False
                    for handler in handlers:
                        if not check_block(handler.body, current):
                            return False
                    if not check_block(orelse, current) or not check_block(
                        finalbody, current
                    ):
                        return False
                case ast.Match(cases=cases):
                    for case in cases:
                        if not check_block(case.body, current):
                            return False
                case _:
                    stored = _names_stored_in((stmt,))
                    if stored and current:
                        current = frozenset(
                            dump
                            for dump in current
                            if not any(f"id='{name}'" in dump for name in stored)
                        )
        return True

    return check_block(statements, initial_non_none) and seen_return


def _with_loop_fallback_return(
    statements: Sequence[ast.stmt],
    fallback_expr: ast.expr,
) -> tuple[ast.stmt, ...]:
    rewritten = _rewrite_loop_continues_to_returns(
        statements, return_value=copy.deepcopy(fallback_expr)
    )
    if _always_terminates(rewritten):
        return rewritten
    return (*rewritten, ast.Return(value=copy.deepcopy(fallback_expr)))


def _fresh_loop_result_binding(used_names: frozenset[str]) -> str:
    candidate = "_found"
    suffix = 2
    while candidate in used_names:
        candidate = f"_found_{suffix}"
        suffix += 1
    return candidate


def _build_loop_return_site(
    first_test: ParsedTypeTest,
    arms: tuple[TypeTestArm, ...],
    default_body: tuple[ast.stmt, ...],
    replaced_nodes: tuple[ast.stmt, ...],
    test_nodes: tuple[ast.AST, ...],
    used_local_names: frozenset[str],
) -> DispatchSite | None:
    """Build `LoopBoolReturnDispatchSite` or `LoopNonNoneReturnDispatchSite` when every
    early return in the loop bodies is `True` or provably non-`None`."""

    all_bodies = (*(arm.body for arm in arms), default_body)
    if any(_has_loop_break_or_yield(body) for body in all_bodies):
        return None
    flat_stmts = tuple(stmt for body in all_bodies for stmt in body)
    if (uniform_return := _uniform_pure_return_expr(flat_stmts)) is not None:
        false_expr = ast.Constant(value=False)
        rewritten_arms = tuple(
            TypeTestArm(
                arm.tested_exprs,
                _with_loop_fallback_return(_rewrite_returns_to_true(arm.body), false_expr),
                arm.exact,
                alias=arm.alias,
            )
            for arm in arms
        )
        return LoopBoolReturnDispatchSite(
            subject=first_test.subject,
            kind=first_test.kind,
            arms=rewritten_arms,
            default_body=_with_loop_fallback_return(
                _rewrite_returns_to_true(default_body), false_expr
            ),
            is_whole_function=False,
            test_nodes=test_nodes,
            replaced_nodes=replaced_nodes,
            return_expr=uniform_return,
        )
    subject_dump = ast.dump(first_test.subject)
    tested_names = frozenset().union(
        *(_tested_leaf_names(arm.tested_exprs) for arm in arms)
    )
    if _all_returns_proved_non_none(flat_stmts, subject_dump, tested_names):
        none_expr = ast.Constant(value=None)
        rewritten_arms = tuple(
            TypeTestArm(
                arm.tested_exprs,
                _with_loop_fallback_return(arm.body, none_expr),
                arm.exact,
                alias=arm.alias,
            )
            for arm in arms
        )
        return LoopNonNoneReturnDispatchSite(
            subject=first_test.subject,
            kind=first_test.kind,
            arms=rewritten_arms,
            default_body=_with_loop_fallback_return(default_body, none_expr),
            is_whole_function=False,
            test_nodes=test_nodes,
            replaced_nodes=replaced_nodes,
            result_binding=_fresh_loop_result_binding(used_local_names),
        )
    return None


def _names_loaded_in(nodes: Sequence[ast.AST]) -> frozenset[str]:
    loaded: set[str] = set()
    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
    return frozenset(loaded)


def _names_loaded_in_source(source: str) -> frozenset[str]:
    dedented = textwrap.dedent(source)
    try:
        parsed = ast.parse(dedented)
    except SyntaxError:
        try:
            parsed = ast.parse(dedented, mode="eval")
        except SyntaxError:
            return frozenset()
    return _names_loaded_in((parsed,))


def _super_fallback_return(
    method_name: str,
    param_names: Sequence[str],
    *,
    is_async: bool,
    is_yielding: bool = False,
) -> ast.stmt:
    call: ast.expr = ast.Call(
        func=ast.Attribute(
            value=ast.Call(func=ast.Name(id="super", ctx=ast.Load()), args=[], keywords=[]),
            attr=method_name,
            ctx=ast.Load(),
        ),
        args=[ast.Name(id=name, ctx=ast.Load()) for name in param_names],
        keywords=[],
    )
    if is_yielding:
        return ast.Expr(value=ast.YieldFrom(value=call))
    if is_async:
        call = ast.Await(value=call)
    return ast.Return(value=call)


def _target_store_names(node: ast.AST) -> frozenset[str]:
    """Names bound by an assignment or comprehension target expression."""

    return frozenset(
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    )


def _walk_comprehension_walrus_stores(node: ast.AST, stored: set[str]) -> None:
    """Collect PEP 572 `NamedExpr` targets inside a comprehension without entering nested defs/lambdas."""

    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
            return
        case ast.NamedExpr(target=ast.Name(id=name), value=value):
            stored.add(name)
            _walk_comprehension_walrus_stores(value, stored)
            return
    for child in ast.iter_child_nodes(node):
        _walk_comprehension_walrus_stores(child, stored)


def _names_stored_in(nodes: Sequence[ast.AST]) -> frozenset[str]:
    """Names bound or deleted in the enclosing function scope by `nodes`."""

    stored: set[str] = set()

    def walk(node: ast.AST) -> None:
        match node:
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                stored.add(name)
                return
            case ast.ExceptHandler(name=name, body=body):
                if isinstance(name, str):
                    stored.add(name)
                for exc_type in exception_types(node):
                    walk(exc_type)
                for stmt in body:
                    walk(stmt)
                return
            case ast.MatchAs(name=name):
                if isinstance(name, str):
                    stored.add(name)
                for pattern in match_patterns(node):
                    walk(pattern)
                return
            case ast.MatchStar(name=name):
                if isinstance(name, str):
                    stored.add(name)
                return
            case ast.MatchMapping(keys=keys, patterns=patterns, rest=rest):
                if isinstance(rest, str):
                    stored.add(rest)
                for item in (*keys, *patterns):
                    walk(item)
                return
            case ast.FunctionDef(
                name=name,
                decorator_list=decorators,
                args=args,
            ) | ast.AsyncFunctionDef(
                name=name,
                decorator_list=decorators,
                args=args,
            ):
                stored.add(name)
                for expr in (
                    *decorators,
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                    *declared_annotations(node),
                ):
                    walk(expr)
                return
            case ast.ClassDef(
                name=name,
                decorator_list=decorators,
                bases=bases,
                keywords=keywords,
            ):
                stored.add(name)
                for item in (*decorators, *bases, *keywords):
                    walk(item)
                return
            case ast.Lambda(args=args):
                for expr in (
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                ):
                    walk(expr)
                return
            case ast.ListComp(elt=elt, generators=generators) | ast.SetComp(
                elt=elt, generators=generators
            ) | ast.GeneratorExp(elt=elt, generators=generators):
                if generators:
                    walk(generators[0].iter)
                    for gen in generators[1:]:
                        _walk_comprehension_walrus_stores(gen.iter, stored)
                    for gen in generators:
                        for cond in gen.ifs:
                            _walk_comprehension_walrus_stores(cond, stored)
                _walk_comprehension_walrus_stores(elt, stored)
                return
            case ast.DictComp(key=key, value=value, generators=generators):
                if generators:
                    walk(generators[0].iter)
                    for gen in generators[1:]:
                        _walk_comprehension_walrus_stores(gen.iter, stored)
                    for gen in generators:
                        for cond in gen.ifs:
                            _walk_comprehension_walrus_stores(cond, stored)
                _walk_comprehension_walrus_stores(key, stored)
                _walk_comprehension_walrus_stores(value, stored)
                return
        for child in ast.iter_child_nodes(node):
            walk(child)

    for root in nodes:
        walk(root)
    return frozenset(stored)


def _walrus_bound_before_loads(expr: ast.expr) -> set[str]:
    """Names unconditionally assigned by `:=` before any read inside a comprehension `if` clause."""

    bound: set[str] = set()
    read_before: set[str] = set()

    def walk(node: ast.AST) -> None:
        match node:
            case ast.NamedExpr(target=ast.Name(id=name), value=value):
                walk(value)
                if name not in read_before:
                    bound.add(name)
                return
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in bound:
                    read_before.add(name)
                return
            case ast.BoolOp(op=ast.And(), values=values):
                for value in values:
                    walk(value)
                return
            case ast.BoolOp(op=ast.Or(), values=values):
                if values:
                    walk(values[0])
                return
            case ast.Compare(left=left, comparators=comparators):
                walk(left)
                for comp in comparators:
                    walk(comp)
                return
            case ast.UnaryOp(operand=operand):
                walk(operand)
                return
            case ast.IfExp(test=test, body=body, orelse=orelse):
                walk(test)
                for branch in (body, orelse):
                    for inner in ast.walk(branch):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
                            if inner.id not in bound:
                                read_before.add(inner.id)
                return
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
                return
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(expr)
    return bound


def _pattern_bound_names(pattern: ast.pattern) -> set[str]:
    names: set[str] = set()

    def _visit(pat: ast.pattern) -> None:
        match pat:
            case ast.MatchAs(pattern=inner, name=name):
                if inner is not None:
                    _visit(inner)
                if name:
                    names.add(name)
            case ast.MatchStar(name=name):
                if name:
                    names.add(name)
            case ast.MatchMapping(patterns=pats, rest=rest):
                for p in pats:
                    _visit(p)
                if rest:
                    names.add(rest)
            case ast.MatchSequence(patterns=pats) | ast.MatchOr(patterns=pats):
                for p in pats:
                    _visit(p)
            case ast.MatchClass(patterns=pats, kwd_patterns=kw_pats):
                for p in pats:
                    _visit(p)
                for p in kw_pats:
                    _visit(p)

    _visit(pattern)
    return names


def _live_in_names(body: Sequence[ast.stmt]) -> frozenset[str]:
    """Names that may be read in `body` before being definitely assigned on every path.

    Replaces naive `loads - stores` so variables that are both read and rebound inside
    an extracted arm (`if contracts is None: contracts = {}`, `payload = f(payload)`)
    stay captured as parameters instead of raising `UnboundLocalError`.
    """

    live_in: set[str] = set()

    def _eval_target_loads(target: ast.AST, da: set[str]) -> None:
        match target:
            case ast.Name():
                return
            case ast.Attribute(value=val):
                _eval_expr(val, da)
            case ast.Subscript(value=val, slice=sl):
                _eval_expr(val, da)
                _eval_expr(sl, da)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts:
                    _eval_target_loads(elt, da)
            case ast.Starred(value=inner):
                _eval_target_loads(inner, da)

    def _eval_expr(expr: ast.AST, da: set[str]) -> None:
        match expr:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in da:
                    live_in.add(name)
                return
            case ast.Name():
                return
            case ast.NamedExpr(target=ast.Name(id=name), value=val):
                _eval_expr(val, da)
                da.add(name)
                return
            case ast.Lambda(args=args, body=lbody):
                for default in (
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                ):
                    _eval_expr(default, da)
                param_names = {
                    arg.arg for arg in ast.walk(args) if isinstance(arg, ast.arg)
                }
                _eval_expr(lbody, set(da) | param_names)
                return
            case ast.ListComp(elt=elt, generators=gens) | ast.SetComp(
                elt=elt, generators=gens
            ) | ast.GeneratorExp(elt=elt, generators=gens):
                comp_da = set(da)
                for idx, gen in enumerate(gens):
                    _eval_expr(gen.iter, da if idx == 0 else comp_da)
                    comp_da.update(_target_store_names(gen.target))
                    for cond in gen.ifs:
                        _eval_expr(cond, comp_da)
                _eval_expr(elt, comp_da)
                return
            case ast.DictComp(key=key, value=val, generators=gens):
                comp_da = set(da)
                for idx, gen in enumerate(gens):
                    _eval_expr(gen.iter, da if idx == 0 else comp_da)
                    comp_da.update(_target_store_names(gen.target))
                    for cond in gen.ifs:
                        _eval_expr(cond, comp_da)
                _eval_expr(key, comp_da)
                _eval_expr(val, comp_da)
                return
            case ast.IfExp(test=test, body=b, orelse=o):
                _eval_expr(test, da)
                da_b, da_o = set(da), set(da)
                _eval_expr(b, da_b)
                _eval_expr(o, da_o)
                da.update(da_b & da_o)
                return
            case ast.BoolOp(values=vals):
                if vals:
                    _eval_expr(vals[0], da)
                    sub_da = set(da)
                    for val in vals[1:]:
                        _eval_expr(val, sub_da)
                return
        for child in ast.iter_child_nodes(expr):
            _eval_expr(child, da)

    def _eval_block(stmts: Sequence[ast.stmt], da: set[str]) -> bool:
        for stmt in stmts:
            match stmt:
                case ast.Assign(targets=targets, value=val):
                    _eval_expr(val, da)
                    for target in targets:
                        _eval_target_loads(target, da)
                        da.update(_target_store_names(target))
                case ast.AnnAssign(target=target, value=val):
                    if val is not None:
                        _eval_expr(val, da)
                        _eval_target_loads(target, da)
                        da.update(_target_store_names(target))
                case ast.AugAssign(target=target, value=val):
                    if isinstance(target, ast.Name):
                        if target.id not in da:
                            live_in.add(target.id)
                    else:
                        _eval_target_loads(target, da)
                    _eval_expr(val, da)
                    da.update(_target_store_names(target))
                case ast.Delete(targets=targets):
                    for target in targets:
                        _eval_target_loads(target, da)
                        da.difference_update(_target_store_names(target))
                case ast.If(test=test, body=b, orelse=o):
                    _eval_expr(test, da)
                    da_b, da_o = set(da), set(da)
                    term_b = _eval_block(b, da_b)
                    term_o = _eval_block(o, da_o) if o else False
                    if term_b and term_o:
                        return True
                    if term_b:
                        da.clear()
                        da.update(da_o)
                    elif term_o:
                        da.clear()
                        da.update(da_b)
                    else:
                        da.clear()
                        da.update(da_b & da_o)
                case ast.For(target=target, iter=it, body=b, orelse=o) | ast.AsyncFor(
                    target=target, iter=it, body=b, orelse=o
                ):
                    _eval_expr(it, da)
                    da_loop = set(da)
                    _eval_target_loads(target, da_loop)
                    da_loop.update(_target_store_names(target))
                    _eval_block(b, da_loop)
                    if o:
                        _eval_block(o, set(da))
                case ast.While(test=test, body=b, orelse=o):
                    _eval_expr(test, da)
                    _eval_block(b, set(da))
                    if o:
                        _eval_block(o, set(da))
                case ast.With(items=items, body=b) | ast.AsyncWith(
                    items=items, body=b
                ):
                    for item in items:
                        _eval_expr(item.context_expr, da)
                        if item.optional_vars is not None:
                            _eval_target_loads(item.optional_vars, da)
                            da.update(_target_store_names(item.optional_vars))
                    if _eval_block(b, da):
                        return True
                case ast.Try(
                    body=b, handlers=handlers, orelse=o, finalbody=finalbody
                ) | ast.TryStar(
                    body=b, handlers=handlers, orelse=o, finalbody=finalbody
                ):
                    da_before = set(da)
                    da_try = set(da)
                    term_try = _eval_block(b, da_try)
                    da_else = set(da_try)
                    term_else = term_try or (
                        _eval_block(o, da_else) if o else False
                    )
                    surviving: list[set[str]] = []
                    if not term_else:
                        surviving.append(da_else)
                    for handler in handlers:
                        if handler.type is not None:
                            _eval_expr(handler.type, da_before)
                        da_h = set(da_before)
                        if handler.name:
                            da_h.add(handler.name)
                        if not _eval_block(handler.body, da_h):
                            surviving.append(da_h)
                    if surviving:
                        merged = set(surviving[0])
                        for other in surviving[1:]:
                            merged &= other
                        da.clear()
                        da.update(merged)
                    if finalbody:
                        if _eval_block(finalbody, da):
                            return True
                    if not surviving:
                        return True
                case ast.Match(subject=subject, cases=cases):
                    _eval_expr(subject, da)
                    for case in cases:
                        da_c = set(da) | _pattern_bound_names(case.pattern)
                        if case.guard is not None:
                            _eval_expr(case.guard, da_c)
                        _eval_block(case.body, da_c)
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    for dec in stmt.decorator_list:
                        _eval_expr(dec, da)
                    for default in (
                        *stmt.args.defaults,
                        *(d for d in stmt.args.kw_defaults if d is not None),
                    ):
                        _eval_expr(default, da)
                    da.add(stmt.name)
                    inner_params = {
                        arg.arg
                        for arg in ast.walk(stmt.args)
                        if isinstance(arg, ast.arg)
                    }
                    inner_bound = set(_body_bound_names(stmt.body)) | inner_params
                    for inner_name in _live_in_names(stmt.body):
                        if inner_name not in inner_bound and inner_name not in da:
                            live_in.add(inner_name)
                case ast.ClassDef():
                    for dec in stmt.decorator_list:
                        _eval_expr(dec, da)
                    for base in stmt.bases:
                        _eval_expr(base, da)
                    for kw in stmt.keywords:
                        _eval_expr(kw.value, da)
                    da.add(stmt.name)
                case ast.Import(names=aliases):
                    for alias in aliases:
                        da.add(alias.asname or alias.name.split(".", 1)[0])
                case ast.ImportFrom(names=aliases):
                    for alias in aliases:
                        if alias.name != "*":
                            da.add(alias.asname or alias.name)
                case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
                    for child in ast.iter_child_nodes(stmt):
                        _eval_expr(child, da)
                    return True
                case _:
                    for child in ast.iter_child_nodes(stmt):
                        _eval_expr(child, da)
        return False

    _eval_block(body, set())
    return frozenset(live_in)


def _is_enclosed_in_loop(
    function: FunctionNode, target_nodes: Sequence[ast.AST]
) -> bool:
    """True when any node in `target_nodes` executes inside a loop within `function`."""

    target_ids = {id(node) for node in target_nodes}
    if not target_ids:
        return False

    def _walk(node: ast.AST, in_loop: bool) -> bool:
        if id(node) in target_ids:
            return in_loop
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
                return False
            case ast.For() | ast.AsyncFor() | ast.While():
                if any(_walk(stmt, True) for stmt in node.body):
                    return True
                if any(_walk(stmt, in_loop) for stmt in node.orelse):
                    return True
                return False
        return any(_walk(child, in_loop) for child in ast.iter_child_nodes(node))

    return any(_walk(stmt, False) for stmt in function.body)


def _escaping_local_stores(
    function: FunctionNode,
    replaced_nodes: Sequence[ast.AST],
    bodies: Sequence[tuple[ast.stmt, ...]],
) -> list[str]:
    """Variables assigned inside `bodies` that escape either after `replaced_nodes` or
    across iterations of an enclosing loop (loop-carried state)."""

    if not replaced_nodes:
        return []
    stored = _names_stored_in(tuple(stmt for body in bodies for stmt in body))
    if not stored:
        return []
    used_outside = _names_referenced_outside(function, replaced_nodes)
    escaping: set[str] = set(stored & used_outside)
    if _is_enclosed_in_loop(function, replaced_nodes):
        all_live_in = frozenset().union(*(_live_in_names(body) for body in bodies))
        escaping.update(stored & all_live_in)
    return sorted(escaping)


def _names_referenced_outside(
    function: FunctionNode, excluded_nodes: Sequence[ast.AST]
) -> frozenset[str]:
    """Enclosing-scope `Load` references outside `excluded_nodes`, respecting inner scopes."""

    excluded_ids = {id(node) for node in excluded_nodes}
    referenced: set[str] = set()

    def walk(node: ast.AST, shadowed: frozenset[str]) -> None:
        if id(node) in excluded_ids:
            return
        match node:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in shadowed:
                    referenced.add(name)
                return
            case ast.Name():
                return
            case ast.ListComp(elt=elt, generators=generators) | ast.SetComp(
                elt=elt, generators=generators
            ) | ast.GeneratorExp(elt=elt, generators=generators):
                comp_shadow = shadowed
                for idx, gen in enumerate(generators):
                    walk(gen.iter, shadowed if idx == 0 else comp_shadow)
                    comp_shadow = comp_shadow | _target_store_names(gen.target)
                    for cond in gen.ifs:
                        # Any name bound by `:=` before its own read in `cond` shadows
                        # outer bindings for `cond`'s trailing uses, later `ifs`, and `elt`.
                        walrus = _walrus_bound_before_loads(cond)
                        walk(cond, comp_shadow | walrus)
                        comp_shadow = comp_shadow | walrus
                walk(elt, comp_shadow)
                return
            case ast.DictComp(key=key, value=value, generators=generators):
                comp_shadow = shadowed
                for idx, gen in enumerate(generators):
                    walk(gen.iter, shadowed if idx == 0 else comp_shadow)
                    comp_shadow = comp_shadow | _target_store_names(gen.target)
                    for cond in gen.ifs:
                        walrus = _walrus_bound_before_loads(cond)
                        walk(cond, comp_shadow | walrus)
                        comp_shadow = comp_shadow | walrus
                walk(key, comp_shadow)
                walk(value, comp_shadow)
                return
            case ast.Lambda(args=args, body=body):
                for expr in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
                    walk(expr, shadowed)
                param_names = frozenset(
                    arg.arg
                    for arg in (
                        *args.posonlyargs,
                        *args.args,
                        *args.kwonlyargs,
                        *variadic_parameters(args),
                    )
                )
                walk(body, shadowed | param_names)
                return
            case ast.FunctionDef(
                decorator_list=decorators, args=args, body=body
            ) | ast.AsyncFunctionDef(
                decorator_list=decorators, args=args, body=body
            ):
                for expr in (
                    *decorators,
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                    *declared_annotations(node),
                ):
                    walk(expr, shadowed)
                param_names = frozenset(
                    arg.arg
                    for arg in (
                        *args.posonlyargs,
                        *args.args,
                        *args.kwonlyargs,
                        *variadic_parameters(args),
                    )
                )
                nonlocals = frozenset(
                    name
                    for stmt in body
                    for inner in ast.walk(stmt)
                    if isinstance(inner, ast.Nonlocal)
                    for name in inner.names
                )
                inner_shadow = shadowed | param_names | (_names_stored_in(body) - nonlocals)
                for stmt in body:
                    walk(stmt, inner_shadow)
                return
            case ast.ClassDef(
                decorator_list=decorators, bases=bases, keywords=keywords, body=body
            ):
                for item in (*decorators, *bases, *keywords):
                    walk(item, shadowed)
                inner_shadow = shadowed | _names_stored_in(body)
                for stmt in body:
                    walk(stmt, inner_shadow)
                return
        for child in ast.iter_child_nodes(node):
            walk(child, shadowed)

    for stmt in function.body:
        walk(stmt, frozenset())
    return frozenset(referenced)


def _ends_with_continue_only(statements: Sequence[ast.stmt]) -> bool:
    """Whether `statements` ends with `continue` and has no other loop-escaping jumps."""

    return (
        bool(statements)
        and isinstance(statements[-1], ast.Continue)
        and not _has_loop_escape(statements[:-1])
    )


def _strip_trailing_continue(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    remaining = statements[:-1]
    return tuple(remaining) if remaining else (ast.Pass(),)


def _statement_list_children_with_fallthrough(
    block: list[ast.stmt],
) -> list[tuple[list[ast.stmt], int, ast.stmt, bool, tuple[ast.Return, ...]]]:
    """Every `(containing_list, index, stmt, in_loop_body, fallthrough_returns)` in `block`."""

    found: list[tuple[list[ast.stmt], int, ast.stmt, bool, tuple[ast.Return, ...]]] = []
    stack: list[tuple[list[ast.stmt], bool, tuple[ast.Return, ...]]] = [
        (block, False, ())
    ]
    while stack:
        current, in_loop_body, inherited_fallthrough = stack.pop()
        last_idx = len(current) - 1
        for idx, stmt in enumerate(current):
            found.append((current, idx, stmt, in_loop_body, inherited_fallthrough))
            if idx == last_idx:
                child_fallthrough = inherited_fallthrough
            else:
                trailing_ret = _trivial_pure_return(current[idx + 1 :])
                child_fallthrough = (
                    (trailing_ret,) if trailing_ret is not None else ()
                )
            match stmt:
                case ast.If(body=b, orelse=o):
                    stack.append((o, False, child_fallthrough))
                    stack.append((b, False, child_fallthrough))
                case ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o):
                    stack.append((o, False, ()))
                    stack.append((b, True, ()))
                case ast.With(body=b) | ast.AsyncWith(body=b):
                    stack.append((b, False, child_fallthrough))
                case ast.Try(body=b, handlers=hs, orelse=o, finalbody=f):
                    stack.append((f, False, ()))
                    stack.append((o, False, ()))
                    for h in hs:
                        stack.append((h.body, False, ()))
                    stack.append((b, False, ()))
                case ast.Match(cases=cases):
                    for case in cases:
                        stack.append((case.body, False, child_fallthrough))
    return found


def _statement_list_children(
    block: list[ast.stmt],
) -> list[tuple[list[ast.stmt], int, ast.stmt, bool]]:
    """Every `(containing_list, index, stmt, in_loop_body)` in `block` (excluding nested defs/classes)."""

    return [
        (container, index, stmt, in_loop_body)
        for container, index, stmt, in_loop_body, _ in _statement_list_children_with_fallthrough(
            block
        )
    ]


def _polarity_bodies(
    negated: bool,
    hit_body: tuple[ast.stmt, ...],
    miss_body: tuple[ast.stmt, ...],
) -> tuple[tuple[ast.stmt, ...], tuple[ast.stmt, ...]]:
    """Order `(arm_body, default_body)` for a positive or negated type test."""

    if negated:
        return miss_body, hit_body
    return hit_body, miss_body


def _extract_compound_if_site(
    container: list[ast.stmt],
    index: int,
    stmt: ast.If,
    whole_fn_body: list[ast.stmt],
    test_line: int,
    in_loop_body: bool = False,
    preferred_tested_names: frozenset[str] = frozenset(),
    fallthrough_returns: tuple[ast.Return, ...] = (),
) -> DispatchSite | None:
    """Extract `if [PREFIX and/or] [not] TEST [and/or REST]:`."""

    if not isinstance(stmt.test, ast.BoolOp) or len(stmt.test.values) < 2:
        return None
    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
        return None
    first_value = stmt.test.values[0]
    first_candidate = (
        _parse_type_test(first_value)
        if first_value.lineno <= test_line <= (first_value.end_lineno or first_value.lineno)
        else None
    )
    first_test = (
        first_candidate
        if first_candidate is not None
        and _matches_preferred_tested(first_candidate, preferred_tested_names)
        else None
    )
    if first_test is None:
        if isinstance(stmt.test.op, ast.Or):
            match_index: int | None = None
            matched_test: ParsedTypeTest | None = None
            for idx, value in enumerate(stmt.test.values[1:], start=1):
                parsed = _parse_type_test(value)
                if (
                    parsed is not None
                    and value.lineno <= test_line <= (value.end_lineno or value.lineno)
                    and _matches_preferred_tested(parsed, preferred_tested_names)
                ):
                    match_index = idx
                    matched_test = parsed
                    break
            if match_index is None or matched_test is None:
                return None
            prefix_values = stmt.test.values[:match_index]
            guard_expr: ast.expr = (
                prefix_values[0]
                if len(prefix_values) == 1
                else ast.BoolOp(op=ast.Or(), values=prefix_values)
            )
            suffix_values = stmt.test.values[match_index + 1 :]
            suffix_expr: ast.expr | None = (
                None
                if not suffix_values
                else (
                    suffix_values[0]
                    if len(suffix_values) == 1
                    else ast.BoolOp(op=ast.Or(), values=suffix_values)
                )
            )
            if stmt.orelse:
                replaced = (stmt,)
                if _has_any_return((stmt,)):
                    if not (
                        _always_terminates(stmt.body) and _always_terminates(stmt.orelse)
                    ):
                        return None
                    fallback_body: tuple[ast.stmt, ...] = (
                        (
                            ast.If(
                                test=suffix_expr,
                                body=list(stmt.body),
                                orelse=list(stmt.orelse),
                            ),
                        )
                        if suffix_expr is not None
                        else tuple(stmt.orelse)
                    )
                    arm_body, default_body = _polarity_bodies(
                        matched_test.negated, tuple(stmt.body), fallback_body
                    )
                    return PrefixGuardedOrDispatchSite(
                        subject=matched_test.subject,
                        kind=matched_test.kind,
                        arms=(
                            TypeTestArm(
                                matched_test.tested_exprs, arm_body, matched_test.exact
                            ),
                        ),
                        default_body=default_body,
                        is_whole_function=False,
                        test_nodes=(matched_test.test_node,),
                        replaced_nodes=replaced,
                        guard_expr=guard_expr,
                        guard_body=tuple(stmt.body),
                        returns_value=True,
                    )
                return None
            tail = container[index + 1 :]
            if tail and _always_terminates(stmt.body) and _always_terminates(tail):
                replaced = tuple(container[index:])
                fallback_body = (
                    (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *tail)
                    if suffix_expr is not None
                    else tuple(tail)
                )
                arm_body, default_body = _polarity_bodies(
                    matched_test.negated, tuple(stmt.body), fallback_body
                )
                return PrefixGuardedOrDispatchSite(
                    subject=matched_test.subject,
                    kind=matched_test.kind,
                    arms=(
                        TypeTestArm(
                            matched_test.tested_exprs, arm_body, matched_test.exact
                        ),
                    ),
                    default_body=default_body,
                    is_whole_function=False,
                    test_nodes=(matched_test.test_node,),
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
                stripped = _strip_trailing_bare_return(stmt.body)
                fallback_body = (
                    (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *tail)
                    if suffix_expr is not None
                    else tuple(tail)
                )
                arm_body, default_body = _polarity_bodies(
                    matched_test.negated, stripped, fallback_body
                )
                return PrefixGuardedOrDispatchSite(
                    subject=matched_test.subject,
                    kind=matched_test.kind,
                    arms=(
                        TypeTestArm(
                            matched_test.tested_exprs, arm_body, matched_test.exact
                        ),
                    ),
                    default_body=default_body,
                    is_whole_function=False,
                    test_nodes=(matched_test.test_node,),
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
                stripped = _strip_trailing_continue(stmt.body)
                rewritten_tail = _rewrite_loop_continues_to_returns(tail)
                fallback_body = (
                    (
                        ast.If(
                            test=suffix_expr,
                            body=[*stmt.body[:-1], ast.Return(value=None)],
                            orelse=[],
                        ),
                        *rewritten_tail,
                    )
                    if suffix_expr is not None
                    else rewritten_tail
                )
                arm_body, default_body = _polarity_bodies(
                    matched_test.negated, stripped, fallback_body
                )
                return PrefixGuardedOrDispatchSite(
                    subject=matched_test.subject,
                    kind=matched_test.kind,
                    arms=(
                        TypeTestArm(
                            matched_test.tested_exprs, arm_body, matched_test.exact
                        ),
                    ),
                    default_body=default_body,
                    is_whole_function=False,
                    test_nodes=(matched_test.test_node,),
                    replaced_nodes=tuple(container[index:]),
                    guard_expr=guard_expr,
                    guard_body=tuple(stmt.body),
                    returns_value=False,
                )
            if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
                fallback_body = (
                    (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),)
                    if suffix_expr is not None
                    else (ast.Pass(),)
                )
                arm_body, default_body = _polarity_bodies(
                    matched_test.negated, tuple(stmt.body), fallback_body
                )
                return OrElseGuardedStatementDispatchSite(
                    subject=matched_test.subject,
                    kind=matched_test.kind,
                    arms=(
                        TypeTestArm(
                            matched_test.tested_exprs, arm_body, matched_test.exact
                        ),
                    ),
                    default_body=default_body,
                    is_whole_function=False,
                    test_nodes=(matched_test.test_node,),
                    replaced_nodes=(stmt,),
                    guard_expr=guard_expr,
                    guard_body=tuple(stmt.body),
                )
            return None
        # `if PREFIX and [not] TEST [and SUFFIX]: body` preserves PREFIX short-circuiting.
        if not isinstance(stmt.test.op, ast.And):
            return None
        match_index = None
        matched_test = None
        for idx, value in enumerate(stmt.test.values[1:], start=1):
            parsed = _parse_type_test(value)
            if (
                parsed is not None
                and value.lineno <= test_line <= (value.end_lineno or value.lineno)
                and _matches_preferred_tested(parsed, preferred_tested_names)
            ):
                match_index = idx
                matched_test = parsed
                break
        if match_index is None or matched_test is None:
            return None
        prefix_values = stmt.test.values[:match_index]
        guard_expr = (
            prefix_values[0]
            if len(prefix_values) == 1
            else ast.BoolOp(op=ast.And(), values=prefix_values)
        )
        suffix_values = stmt.test.values[match_index + 1 :]
        suffix_expr: ast.expr | None = (
            None
            if not suffix_values
            else (
                suffix_values[0]
                if len(suffix_values) == 1
                else ast.BoolOp(op=ast.And(), values=suffix_values)
            )
        )
        if stmt.orelse:
            if (
                _always_terminates(stmt.body)
                and _has_any_return(stmt.body)
                and not _has_break_or_continue(stmt.body)
                and (fallback := _trivial_pure_return(stmt.orelse)) is not None
            ):
                hit_body: tuple[ast.stmt, ...] = (
                    (
                        ast.If(
                            test=suffix_expr,
                            body=list(stmt.body),
                            orelse=[fallback],
                        ),
                    )
                    if suffix_expr is not None
                    else tuple(stmt.body)
                )
                arm_body, default_body = _polarity_bodies(
                    matched_test.negated, hit_body, (fallback,)
                )
                return PrefixGuardedAndReturningDispatchSite(
                    subject=matched_test.subject,
                    kind=matched_test.kind,
                    arms=(
                        TypeTestArm(
                            matched_test.tested_exprs, arm_body, matched_test.exact
                        ),
                    ),
                    default_body=default_body,
                    is_whole_function=False,
                    test_nodes=(matched_test.test_node,),
                    replaced_nodes=(stmt,),
                    guard_expr=guard_expr,
                    fallback_return=fallback,
                )
            if (
                _is_pure_subject(matched_test.subject)
                and _subject_root_name(matched_test.subject) is not None
                and all(
                    _is_pure_independent_guard(val, matched_test.subject)
                    for val in prefix_values
                )
            ):
                other_values = [*prefix_values, *suffix_values]
                other_expr: ast.expr = (
                    other_values[0]
                    if len(other_values) == 1
                    else ast.BoolOp(op=ast.And(), values=other_values)
                )
                cond_body: tuple[ast.stmt, ...] = (
                    ast.If(
                        test=other_expr,
                        body=list(stmt.body),
                        orelse=list(stmt.orelse),
                    ),
                )
                arm_body, default_body = _polarity_bodies(
                    matched_test.negated, cond_body, tuple(stmt.orelse)
                )
                return _build_statement_site(
                    matched_test,
                    (TypeTestArm(matched_test.tested_exprs, arm_body, matched_test.exact),),
                    default_body,
                    (stmt,),
                    container is whole_fn_body and len(whole_fn_body) == 1,
                    (matched_test.test_node,),
                    container=container,
                    index=index,
                    whole_fn_body=whole_fn_body,
                )
            return None
        tail = container[index + 1 :]
        if (
            (tail or fallthrough_returns)
            and _always_terminates(stmt.body)
            and _has_any_return(stmt.body)
            and not _has_break_or_continue(stmt.body)
            and (
                fallback := (
                    _trivial_pure_return(tail)
                    if tail
                    else fallthrough_returns[0]
                )
            )
            is not None
        ):
            hit_body = (
                (
                    ast.If(
                        test=suffix_expr,
                        body=list(stmt.body),
                        orelse=[fallback],
                    ),
                )
                if suffix_expr is not None
                else tuple(stmt.body)
            )
            arm_body, default_body = _polarity_bodies(
                matched_test.negated, hit_body, (fallback,)
            )
            return PrefixGuardedAndReturningDispatchSite(
                subject=matched_test.subject,
                kind=matched_test.kind,
                arms=(
                    TypeTestArm(
                        matched_test.tested_exprs, arm_body, matched_test.exact
                    ),
                ),
                default_body=default_body,
                is_whole_function=False,
                test_nodes=(matched_test.test_node,),
                replaced_nodes=tuple(container[index:]) if tail else (stmt,),
                guard_expr=guard_expr,
                fallback_return=fallback,
            )
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
            and not _has_break_or_continue(stmt.body)
            and not _has_break_or_continue(tail)
            and _is_pure_subject(matched_test.subject)
            and _subject_root_name(matched_test.subject) is not None
            and all(
                _is_pure_independent_guard(val, matched_test.subject)
                for val in prefix_values
            )
        ):
            other_values = [*prefix_values, *suffix_values]
            other_expr = (
                other_values[0]
                if len(other_values) == 1
                else ast.BoolOp(op=ast.And(), values=other_values)
            )
            cond_body = (
                ast.If(test=other_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            arm_body, default_body = _polarity_bodies(
                matched_test.negated, cond_body, tuple(tail)
            )
            return _build_statement_site(
                matched_test,
                (TypeTestArm(matched_test.tested_exprs, arm_body, matched_test.exact),),
                default_body,
                tuple(container[index:]),
                container is whole_fn_body and index == 0,
                (matched_test.test_node,),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        if _has_any_return(stmt.body) or _has_loop_escape(stmt.body):
            return None
        hit_body = (
            (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),)
            if suffix_expr is not None
            else tuple(stmt.body)
        )
        arm_body, default_body = _polarity_bodies(
            matched_test.negated, hit_body, (ast.Pass(),)
        )
        return PrefixGuardedStatementDispatchSite(
            subject=matched_test.subject,
            kind=matched_test.kind,
            arms=(
                TypeTestArm(
                    matched_test.tested_exprs, arm_body, matched_test.exact
                ),
            ),
            default_body=default_body,
            is_whole_function=False,
            test_nodes=(matched_test.test_node,),
            replaced_nodes=(stmt,),
            guard_expr=guard_expr,
        )
    rest_values = stmt.test.values[1:]
    rest_expr: ast.expr = (
        rest_values[0]
        if len(rest_values) == 1
        else ast.BoolOp(op=stmt.test.op, values=rest_values)
    )
    if isinstance(stmt.test.op, ast.And):
        # `if [not] TEST and REST: body [else: orelse]`
        tail = container[index + 1 :]
        if stmt.orelse:
            hit_body = (
                ast.If(test=rest_expr, body=list(stmt.body), orelse=list(stmt.orelse)),
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, hit_body, tuple(stmt.orelse)
            )
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            return _build_statement_site(
                first_test,
                (TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body,
                (stmt,),
                is_whole,
                (first_test.test_node,),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
            and not _has_break_or_continue(stmt.body)
            and not _has_break_or_continue(tail)
        ):
            tail_tuple = tuple(tail)
            if not first_test.negated and _names_stored_in(stmt.body).isdisjoint(
                _names_loaded_in(tail_tuple)
            ):
                arm_only: tuple[ast.stmt, ...] = (
                    ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),
                )
                return ReturningStatementDispatchSite(
                    subject=first_test.subject,
                    kind=first_test.kind,
                    arms=(
                        TypeTestArm(
                            first_test.tested_exprs,
                            arm_only,
                            first_test.exact,
                            falls_through_to_default=True,
                        ),
                    ),
                    default_body=tail_tuple,
                    is_whole_function=container is whole_fn_body and index == 0,
                    test_nodes=(first_test.test_node,),
                    replaced_nodes=tuple(container[index:]),
                )
            hit_body = (
                ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, hit_body, tail_tuple
            )
            is_whole = container is whole_fn_body and index == 0
            return _build_statement_site(
                first_test,
                (TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body,
                tuple(container[index:]),
                is_whole,
                (first_test.test_node,),
            )
        if (
            container is whole_fn_body
            and tail
            and _always_void_terminates(stmt.body)
            and not _has_value_return(tail)
        ):
            hit_body = (
                ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, hit_body, tuple(tail)
            )
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body=default_body,
                is_whole_function=index == 0,
                test_nodes=(first_test.test_node,),
                replaced_nodes=tuple(container[index:]),
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            rewritten_tail = _rewrite_loop_continues_to_returns(tail)
            hit_body = (
                ast.If(
                    test=rest_expr,
                    body=list(_strip_trailing_continue(stmt.body)),
                    orelse=list(rewritten_tail),
                ),
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, hit_body, rewritten_tail
            )
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body=default_body,
                is_whole_function=False,
                test_nodes=(first_test.test_node,),
                replaced_nodes=tuple(container[index:]),
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            hit_body = (ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),)
            arm_body, default_body = _polarity_bodies(
                first_test.negated, hit_body, (ast.Pass(),)
            )
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body=default_body,
                is_whole_function=is_whole,
                test_nodes=(first_test.test_node,),
                replaced_nodes=(stmt,),
            )
        return None
    if isinstance(stmt.test.op, ast.Or):
        # `if [not] TEST or REST: body [else: orelse]`
        tail = container[index + 1 :]
        if stmt.orelse:
            miss_body: tuple[ast.stmt, ...] = (
                ast.If(test=rest_expr, body=list(stmt.body), orelse=list(stmt.orelse)),
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, tuple(stmt.body), miss_body
            )
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            return _build_statement_site(
                first_test,
                (TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body,
                (stmt,),
                is_whole,
                (first_test.test_node,),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
        ):
            miss_body = (
                ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, tuple(stmt.body), miss_body
            )
            is_whole = container is whole_fn_body and index == 0
            return _build_statement_site(
                first_test,
                (TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body,
                tuple(container[index:]),
                is_whole,
                (first_test.test_node,),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        if (
            container is whole_fn_body
            and tail
            and _always_void_terminates(stmt.body)
            and not _has_value_return(tail)
        ):
            miss_body = (
                ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),
                *tail,
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, _strip_trailing_bare_return(stmt.body), miss_body
            )
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body=default_body,
                is_whole_function=index == 0,
                test_nodes=(first_test.test_node,),
                replaced_nodes=tuple(container[index:]),
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            rewritten_tail = _rewrite_loop_continues_to_returns(tail)
            miss_body = (
                ast.If(
                    test=rest_expr,
                    body=list(_strip_trailing_continue(stmt.body)),
                    orelse=list(rewritten_tail),
                ),
            )
            arm_body, default_body = _polarity_bodies(
                first_test.negated, _strip_trailing_continue(stmt.body), miss_body
            )
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body=default_body,
                is_whole_function=False,
                test_nodes=(first_test.test_node,),
                replaced_nodes=tuple(container[index:]),
            )
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            miss_body = (ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),)
            arm_body, default_body = _polarity_bodies(
                first_test.negated, tuple(stmt.body), miss_body
            )
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, arm_body, first_test.exact),),
                default_body=default_body,
                is_whole_function=is_whole,
                test_nodes=(first_test.test_node,),
                replaced_nodes=(stmt,),
            )
        return None
    return None


def _contains_type_test_on(node: ast.AST, subject_dump: str) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.expr):
            parsed = _parse_type_test(child)
            if parsed is not None and ast.dump(parsed.subject) == subject_dump:
                return True
    return False


def _extract_if_site(
    container: list[ast.stmt],
    index: int,
    stmt: ast.If,
    whole_fn_body: list[ast.stmt],
    test_line: int,
    in_loop_body: bool = False,
    preferred_tested_names: frozenset[str] = frozenset(),
    fallthrough_returns: tuple[ast.Return, ...] = (),
    used_local_names: frozenset[str] = frozenset(),
) -> DispatchSite | None:
    first_test = _parse_type_test(stmt.test)
    if first_test is None:
        return _extract_compound_if_site(
            container,
            index,
            stmt,
            whole_fn_body,
            test_line,
            in_loop_body=in_loop_body,
            preferred_tested_names=preferred_tested_names,
            fallthrough_returns=fallthrough_returns,
        )
    if not _matches_preferred_tested(first_test, preferred_tested_names):
        return None
    subject_dump = ast.dump(first_test.subject)

    # Negated single `if not test:` with early return/raise or else.
    replaced: tuple[ast.stmt, ...]
    if first_test.negated:
        if stmt.orelse:
            # `if not isinstance(x, Sub): default else: arm`
            if (
                len(stmt.orelse) == 1
                and isinstance(stmt.orelse[0], ast.If)
                and _contains_type_test_on(stmt.orelse[0], subject_dump)
            ):
                return None
            replaced = (stmt,)
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            arms = (TypeTestArm(first_test.tested_exprs, tuple(stmt.orelse), first_test.exact),)
            default_body = tuple(stmt.body)
            return _build_statement_site(
                first_test,
                arms,
                default_body,
                replaced,
                is_whole,
                (first_test.test_node,),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        # Guard without else: early return followed by tail, loop continue, or void/raising `if not test:`.
        tail = container[index + 1 :]
        if (
            tail
            and _always_terminates(tail)
            and (_always_terminates(stmt.body) or _has_any_return(stmt.body))
        ):
            replaced = tuple(container[index:])
            is_whole = container is whole_fn_body and index == 0
            arms = (TypeTestArm(first_test.tested_exprs, tuple(tail), first_test.exact),)
            return _build_statement_site(
                first_test,
                arms,
                tuple(stmt.body),
                replaced,
                is_whole,
                (first_test.test_node,),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        if (
            container is whole_fn_body
            and tail
            and _always_void_terminates(stmt.body)
            and not _has_value_return(tail)
        ):
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, tuple(tail), first_test.exact),),
                default_body=_strip_trailing_bare_return(stmt.body),
                is_whole_function=index == 0,
                test_nodes=(first_test.test_node,),
                replaced_nodes=tuple(container[index:]),
            )
        if (
            in_loop_body
            and tail
            and _ends_with_continue_only(stmt.body)
            and not _has_non_continue_loop_escape(tail)
        ):
            rewritten_tail = _rewrite_loop_continues_to_returns(tail)
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=(TypeTestArm(first_test.tested_exprs, rewritten_tail, first_test.exact),),
                default_body=_strip_trailing_continue(stmt.body),
                is_whole_function=False,
                test_nodes=(first_test.test_node,),
                replaced_nodes=tuple(container[index:]),
            )
        if in_loop_body and tail and _ends_with_continue_only(stmt.body):
            loop_ret = _build_loop_return_site(
                first_test,
                (TypeTestArm(first_test.tested_exprs, tuple(tail), first_test.exact),),
                tuple(stmt.body),
                tuple(container[index:]),
                (first_test.test_node,),
                used_local_names,
            )
            if loop_ret is not None:
                return loop_ret
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            replaced = (stmt,)
            is_whole = container is whole_fn_body and len(whole_fn_body) == 1
            arms = (TypeTestArm(first_test.tested_exprs, (ast.Pass(),), first_test.exact),)
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=arms,
                default_body=tuple(stmt.body),
                is_whole_function=is_whole,
                test_nodes=(first_test.test_node,),
                replaced_nodes=replaced,
            )
        return None

    # Positive `if test:` / `elif test:` chain.
    arms_list: list[TypeTestArm] = [
        TypeTestArm(first_test.tested_exprs, tuple(stmt.body), first_test.exact)
    ]
    test_nodes: list[ast.AST] = [first_test.test_node]
    current_orelse = stmt.orelse
    while len(current_orelse) == 1 and isinstance(current_orelse[0], ast.If):
        branch = current_orelse[0]
        branch_test = _parse_type_test(branch.test)
        if branch_test is None:
            if _contains_type_test_on(branch, subject_dump):
                return None
            break
        if branch_test.negated:
            return None
        same_subject = ast.dump(branch_test.subject) == subject_dump
        same_kind = type(branch_test.kind) is type(first_test.kind)
        if not (same_subject and same_kind):
            if _contains_type_test_on(branch, subject_dump):
                return None
            break
        arms_list.append(
            TypeTestArm(branch_test.tested_exprs, tuple(branch.body), branch_test.exact)
        )
        test_nodes.append(branch_test.test_node)
        current_orelse = branch.orelse

    if current_orelse:
        replaced = (stmt,)
        is_whole = container is whole_fn_body and len(whole_fn_body) == 1
        return _build_statement_site(
            first_test,
            tuple(arms_list),
            tuple(current_orelse),
            replaced,
            is_whole,
            tuple(test_nodes),
            container=container,
            index=index,
            whole_fn_body=whole_fn_body,
        )

    # No explicit `else:`: absorb consecutive terminating `if` chains on the same subject
    # (e.g. `if isinstance(x, A): return ...; if isinstance(x, B): return ...; <tail>`),
    # then handle early-return tail, void early-return, loop continue, or void `if`.
    merged_arms = list(arms_list)
    merged_test_nodes = list(test_nodes)
    end_index = index + 1
    if all(_always_terminates(arm.body) for arm in merged_arms):
        while end_index < len(container):
            nxt = container[end_index]
            if not isinstance(nxt, ast.If):
                break
            nxt_test = _parse_type_test(nxt.test)
            if (
                nxt_test is None
                or nxt_test.negated
                or ast.dump(nxt_test.subject) != subject_dump
                or type(nxt_test.kind) is not type(first_test.kind)
            ):
                break
            nxt_arms: list[TypeTestArm] = [
                TypeTestArm(nxt_test.tested_exprs, tuple(nxt.body), nxt_test.exact)
            ]
            nxt_test_nodes: list[ast.AST] = [nxt_test.test_node]
            nxt_orelse = nxt.orelse
            valid_chain = True
            while len(nxt_orelse) == 1 and isinstance(nxt_orelse[0], ast.If):
                branch = nxt_orelse[0]
                branch_test = _parse_type_test(branch.test)
                if (
                    branch_test is None
                    or branch_test.negated
                    or ast.dump(branch_test.subject) != subject_dump
                    or type(branch_test.kind) is not type(first_test.kind)
                ):
                    valid_chain = False
                    break
                nxt_arms.append(
                    TypeTestArm(
                        branch_test.tested_exprs, tuple(branch.body), branch_test.exact
                    )
                )
                nxt_test_nodes.append(branch_test.test_node)
                nxt_orelse = branch.orelse
            if (
                not valid_chain
                or nxt_orelse
                or not all(_always_terminates(arm.body) for arm in nxt_arms)
            ):
                break
            merged_arms.extend(nxt_arms)
            merged_test_nodes.extend(nxt_test_nodes)
            end_index += 1

        if end_index == len(container) - 1:
            match container[end_index]:
                case ast.Return(value=ast.expr() as returned):
                    trailing: DispatchSite | None = (
                        _extract_ternary_site(returned, is_whole_return=False)
                        if isinstance(returned, ast.IfExp)
                        else _extract_boolean_expr_site(returned, is_whole_return=False)
                    )
                    if (
                        trailing is not None
                        and trailing.covers_whole_expression
                        and ast.dump(trailing.subject) == subject_dump
                        and type(trailing.kind) is type(first_test.kind)
                    ):
                        merged_arms.extend(trailing.arms)
                        merged_test_nodes.extend(trailing.test_nodes)
                        return _build_statement_site(
                            first_test,
                            tuple(merged_arms),
                            trailing.default_body,
                            tuple(container[index:]),
                            container is whole_fn_body and index == 0,
                            tuple(merged_test_nodes),
                            container=container,
                            index=index,
                            whole_fn_body=whole_fn_body,
                        )

    if end_index > index + 1:
        merged_tail = container[end_index:]
        if merged_tail and _always_terminates(merged_tail):
            return _build_statement_site(
                first_test,
                tuple(merged_arms),
                tuple(merged_tail),
                tuple(container[index:]),
                container is whole_fn_body and index == 0,
                tuple(merged_test_nodes),
                container=container,
                index=index,
                whole_fn_body=whole_fn_body,
            )
        if (
            container is whole_fn_body
            and merged_tail
            and all(_always_void_terminates(arm.body) for arm in merged_arms)
            and not _has_value_return(merged_tail)
        ):
            stripped_merged = tuple(
                TypeTestArm(
                    arm.tested_exprs,
                    _strip_trailing_bare_return(arm.body),
                    arm.exact,
                    alias=arm.alias,
                )
                for arm in merged_arms
            )
            return StatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=stripped_merged,
                default_body=tuple(merged_tail),
                is_whole_function=index == 0,
                test_nodes=tuple(merged_test_nodes),
                replaced_nodes=tuple(container[index:]),
            )

    tail = container[index + 1 :]
    if (
        tail
        and _always_terminates(tail)
        and (
            all(_always_terminates(arm.body) for arm in arms_list)
            or any(_has_any_return(arm.body) for arm in arms_list)
        )
    ):
        replaced = tuple(container[index:])
        is_whole = container is whole_fn_body and index == 0
        return _build_statement_site(
            first_test,
            tuple(arms_list),
            tuple(tail),
            replaced,
            is_whole,
            tuple(test_nodes),
            container=container,
            index=index,
            whole_fn_body=whole_fn_body,
        )
    if (
        container is whole_fn_body
        and tail
        and all(_always_void_terminates(arm.body) for arm in arms_list)
        and not _has_value_return(tail)
    ):
        stripped_arms = tuple(
            TypeTestArm(
                arm.tested_exprs,
                _strip_trailing_bare_return(arm.body),
                arm.exact,
                alias=arm.alias,
            )
            for arm in arms_list
        )
        return StatementDispatchSite(
            subject=first_test.subject,
            kind=first_test.kind,
            arms=stripped_arms,
            default_body=tuple(tail),
            is_whole_function=index == 0,
            test_nodes=tuple(test_nodes),
            replaced_nodes=tuple(container[index:]),
        )
    if (
        in_loop_body
        and tail
        and all(_ends_with_continue_only(arm.body) for arm in arms_list)
        and not _has_non_continue_loop_escape(tail)
    ):
        rewritten_tail = _rewrite_loop_continues_to_returns(tail)
        stripped_arms = tuple(
            TypeTestArm(
                arm.tested_exprs,
                _strip_trailing_continue(arm.body),
                arm.exact,
                alias=arm.alias,
            )
            for arm in arms_list
        )
        return StatementDispatchSite(
            subject=first_test.subject,
            kind=first_test.kind,
            arms=stripped_arms,
            default_body=rewritten_tail,
            is_whole_function=False,
            test_nodes=tuple(test_nodes),
            replaced_nodes=tuple(container[index:]),
        )
    if (
        not tail
        and fallthrough_returns
        and all(_always_terminates(arm.body) for arm in arms_list)
        and any(_has_any_return(arm.body) for arm in arms_list)
    ):
        return _build_statement_site(
            first_test,
            tuple(arms_list),
            fallthrough_returns,
            (stmt,),
            False,
            tuple(test_nodes),
        )
    if (
        in_loop_body
        and any(_has_any_return(arm.body) for arm in arms_list)
    ):
        loop_ret = _build_loop_return_site(
            first_test,
            tuple(arms_list),
            tuple(tail),
            tuple(container[index:]),
            tuple(test_nodes),
            used_local_names,
        )
        if loop_ret is not None:
            return loop_ret
    if not any(_has_any_return(arm.body) for arm in arms_list):
        if (
            len(arms_list) == 1
            and first_test.exact
            and not _has_loop_escape(stmt.body)
        ):
            exact_void_arms = list(arms_list)
            exact_void_tests = list(test_nodes)
            seen_targets = {ast.dump(e) for e in first_test.tested_exprs}
            void_end = index + 1
            while void_end < len(container):
                nxt = container[void_end]
                if not isinstance(nxt, ast.If) or nxt.orelse:
                    break
                nxt_test = _parse_type_test(nxt.test)
                if (
                    nxt_test is None
                    or nxt_test.negated
                    or not nxt_test.exact
                    or ast.dump(nxt_test.subject) != subject_dump
                    or type(nxt_test.kind) is not type(first_test.kind)
                    or _has_any_return(nxt.body)
                    or _has_loop_escape(nxt.body)
                ):
                    break
                nxt_dumps = {ast.dump(e) for e in nxt_test.tested_exprs}
                if not seen_targets.isdisjoint(nxt_dumps):
                    break
                seen_targets.update(nxt_dumps)
                exact_void_arms.append(
                    TypeTestArm(nxt_test.tested_exprs, tuple(nxt.body), nxt_test.exact)
                )
                exact_void_tests.append(nxt_test.test_node)
                void_end += 1
            if void_end > index + 1:
                replaced = tuple(container[index:void_end])
                is_whole = container is whole_fn_body and index == 0 and void_end == len(container)
                return StatementDispatchSite(
                    subject=first_test.subject,
                    kind=first_test.kind,
                    arms=tuple(exact_void_arms),
                    default_body=(ast.Pass(),),
                    is_whole_function=is_whole,
                    test_nodes=tuple(exact_void_tests),
                    replaced_nodes=replaced,
                )
        replaced = (stmt,)
        is_whole = container is whole_fn_body and len(whole_fn_body) == 1
        return StatementDispatchSite(
            subject=first_test.subject,
            kind=first_test.kind,
            arms=tuple(arms_list),
            default_body=(ast.Pass(),),
            is_whole_function=is_whole,
            test_nodes=tuple(test_nodes),
            replaced_nodes=replaced,
        )
    return None


def _build_statement_site(
    first_test: ParsedTypeTest,
    arms: tuple[TypeTestArm, ...],
    default_body: tuple[ast.stmt, ...],
    replaced_nodes: tuple[ast.stmt, ...],
    is_whole_function: bool,
    test_nodes: tuple[ast.AST, ...],
    *,
    container: list[ast.stmt] | None = None,
    index: int | None = None,
    whole_fn_body: list[ast.stmt] | None = None,
) -> DispatchSite | None:
    all_bodies = (*(arm.body for arm in arms), default_body)
    any_returns = any(_has_any_return(body) for body in all_bodies)
    if any_returns:
        if all(_always_terminates(body) for body in all_bodies):
            return ReturningStatementDispatchSite(
                subject=first_test.subject,
                kind=first_test.kind,
                arms=arms,
                default_body=default_body,
                is_whole_function=is_whole_function,
                test_nodes=test_nodes,
                replaced_nodes=replaced_nodes,
            )
        if container is None or index is None or whole_fn_body is None:
            return None
        tail = tuple(container[index + 1 :])
        if not tail or not _always_terminates(tail) or _has_break_or_continue(tail):
            return None
        if any(
            not _always_terminates(body) and _has_break_or_continue(body)
            for body in all_bodies
        ):
            return None
        extended_default = (
            default_body
            if _always_terminates(default_body)
            else (*default_body, *tail)
        )
        default_is_tail = extended_default == tail
        tail_loads = _names_loaded_in(tail) if default_is_tail else frozenset()
        extended_arms = tuple(
            arm
            if _always_terminates(arm.body)
            else (
                TypeTestArm(
                    arm.tested_exprs,
                    arm.body,
                    arm.exact,
                    alias=arm.alias,
                    embeds_default=arm.embeds_default,
                    falls_through_to_default=True,
                )
                if default_is_tail
                and _names_stored_in(arm.body).isdisjoint(tail_loads)
                else TypeTestArm(
                    arm.tested_exprs,
                    (*arm.body, *tail),
                    arm.exact,
                    alias=arm.alias,
                    embeds_default=arm.embeds_default,
                )
            )
            for arm in arms
        )
        return ReturningStatementDispatchSite(
            subject=first_test.subject,
            kind=first_test.kind,
            arms=extended_arms,
            default_body=extended_default,
            is_whole_function=container is whole_fn_body and index == 0,
            test_nodes=test_nodes,
            replaced_nodes=tuple(container[index:]),
        )
    return StatementDispatchSite(
        subject=first_test.subject,
        kind=first_test.kind,
        arms=arms,
        default_body=default_body,
        is_whole_function=is_whole_function,
        test_nodes=test_nodes,
        replaced_nodes=replaced_nodes,
    )


@dataclass(frozen=True)
class _ExtractedMatchClassCase:
    """One class-pattern `match` case with its tested class(es), optional alias, and keyword patterns."""

    tested_exprs: tuple[ast.expr, ...]
    alias: str | None
    kwd_attrs: tuple[str, ...]
    kwd_patterns: tuple[ast.pattern, ...]

    @property
    def has_subpatterns(self) -> bool:
        return any(
            not (
                isinstance(pat, ast.MatchAs)
                and not match_patterns(pat)
                and isinstance(pat.name, str)
            )
            for pat in self.kwd_patterns
        )


def _extract_match_pattern_classes(
    pattern: ast.pattern,
) -> _ExtractedMatchClassCase | None:
    match pattern:
        case ast.MatchClass(
            cls=cls_expr, patterns=[], kwd_attrs=kwd_attrs, kwd_patterns=kwd_patterns
        ):
            return _ExtractedMatchClassCase(
                tested_exprs=(cls_expr,),
                alias=None,
                kwd_attrs=tuple(kwd_attrs),
                kwd_patterns=tuple(kwd_patterns),
            )
        case ast.MatchAs(
            pattern=ast.MatchClass(
                cls=cls_expr, patterns=[], kwd_attrs=kwd_attrs, kwd_patterns=kwd_patterns
            ),
            name=str() as alias,
        ):
            return _ExtractedMatchClassCase(
                tested_exprs=(cls_expr,),
                alias=alias,
                kwd_attrs=tuple(kwd_attrs),
                kwd_patterns=tuple(kwd_patterns),
            )
        case ast.MatchOr(patterns=subpatterns) if subpatterns:
            classes: list[ast.expr] = []
            for sub in subpatterns:
                extracted = _extract_match_pattern_classes(sub)
                if extracted is None or extracted.alias is not None or extracted.kwd_attrs:
                    return None
                classes.extend(extracted.tested_exprs)
            return _ExtractedMatchClassCase(
                tested_exprs=tuple(classes),
                alias=None,
                kwd_attrs=(),
                kwd_patterns=(),
            )
    return None


def _is_pass_only(statements: Sequence[ast.stmt]) -> bool:
    return len(statements) == 1 and isinstance(statements[0], ast.Pass)


def _is_dispatchable_match_subject(expr: ast.expr) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)):
            return False
    return True


def _expr_occurs_in_nodes(expr_dump: str, nodes: Sequence[ast.AST]) -> bool:
    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.expr) and ast.dump(node) == expr_dump:
                return True
    return False


def _build_match_arm_body(
    subject: ast.expr,
    extracted: _ExtractedMatchClassCase,
    guard: ast.expr | None,
    case_body: tuple[ast.stmt, ...],
    fallback_body: tuple[ast.stmt, ...],
) -> tuple[ast.stmt, ...]:
    if not extracted.has_subpatterns:
        binding_stmts: tuple[ast.stmt, ...] = tuple(
            ast.Assign(
                targets=[ast.Name(id=cast(str, cast(ast.MatchAs, pat).name), ctx=ast.Store())],
                value=ast.Attribute(
                    value=copy.deepcopy(subject), attr=attr, ctx=ast.Load()
                ),
            )
            for attr, pat in zip(extracted.kwd_attrs, extracted.kwd_patterns, strict=True)
        )
        if guard is None:
            return (*binding_stmts, *case_body)
        orelse = [] if _is_pass_only(fallback_body) else list(fallback_body)
        return (
            *binding_stmts,
            ast.If(test=copy.deepcopy(guard), body=list(case_body), orelse=orelse),
        )

    attr_exprs: list[ast.expr] = [
        ast.Attribute(value=copy.deepcopy(subject), attr=attr, ctx=ast.Load())
        for attr in extracted.kwd_attrs
    ]
    if len(attr_exprs) == 1:
        inner_subject: ast.expr = attr_exprs[0]
        inner_pattern: ast.pattern = copy.deepcopy(extracted.kwd_patterns[0])
    else:
        inner_subject = ast.Tuple(elts=attr_exprs, ctx=ast.Load())
        inner_pattern = ast.MatchSequence(
            patterns=[copy.deepcopy(pat) for pat in extracted.kwd_patterns]
        )
    inner_cases = [
        ast.match_case(
            pattern=inner_pattern,
            guard=None if guard is None else copy.deepcopy(guard),
            body=list(case_body),
        )
    ]
    if not _is_pass_only(fallback_body):
        inner_cases.append(
            ast.match_case(
                pattern=ast.MatchAs(pattern=None, name=None),
                guard=None,
                body=list(fallback_body),
            )
        )
    return (ast.Match(subject=inner_subject, cases=inner_cases),)


def _extract_match_site(
    container: list[ast.stmt],
    index: int,
    stmt: ast.Match,
    whole_fn_body: list[ast.stmt],
    in_loop_body: bool = False,
    fallthrough_returns: tuple[ast.Return, ...] = (),
) -> DispatchSite | None:
    if not stmt.cases or not _is_dispatchable_match_subject(stmt.subject):
        return None
    raw_arms: list[tuple[_ExtractedMatchClassCase, ast.expr | None, tuple[ast.stmt, ...]]] = []
    explicit_default: tuple[ast.stmt, ...] | None = None
    for case_idx, case in enumerate(stmt.cases):
        match case.pattern:
            case ast.MatchAs(pattern=None, name=None) if (not match_guards(case)):
                if case_idx != len(stmt.cases) - 1:
                    return None
                explicit_default = tuple(case.body)
                continue
        extracted = _extract_match_pattern_classes(case.pattern)
        if extracted is None:
            return None
        raw_arms.append((extracted, case.guard, tuple(case.body)))
    if not raw_arms:
        return None
    # A case with a guard or nested subpattern may fail at runtime and fall through;
    # allow it only on the last class arm so failure always reaches `default_body`.
    for extracted, guard, _body in raw_arms[:-1]:
        if guard is not None or extracted.has_subpatterns:
            return None

    # For impure subjects (e.g. `match BuiltinCall.decoded(node):`), ensure no arm or
    # default body re-evaluates the subject expression directly.
    impure_subject = not _is_pure_subject(stmt.subject)
    subject_dump = ast.dump(stmt.subject) if impure_subject else ""
    if impure_subject:
        check_nodes: list[ast.AST] = [
            node
            for _ex, guard, body in raw_arms
            for node in (*body, *((guard,) if guard is not None else ()))
        ]
        if explicit_default is not None:
            check_nodes.extend(explicit_default)
        if _expr_occurs_in_nodes(subject_dump, check_nodes):
            return None

    has_last_fallthrough = raw_arms[-1][1] is not None or raw_arms[-1][0].has_subpatterns

    def finalize(
        default_body: tuple[ast.stmt, ...],
        replaced: tuple[ast.stmt, ...],
        is_whole: bool,
        *,
        strip_bare_return: bool = False,
        strip_continue: bool = False,
        include_container: bool = False,
    ) -> DispatchSite | None:
        if impure_subject and explicit_default is None and _expr_occurs_in_nodes(
            subject_dump, default_body
        ):
            return None
        arms: list[TypeTestArm] = []
        for idx, (extracted, guard, raw_body) in enumerate(raw_arms):
            case_body = raw_body
            if strip_bare_return:
                case_body = _strip_trailing_bare_return(case_body)
            elif strip_continue:
                case_body = _strip_trailing_continue(case_body)
            is_conditional = idx == len(raw_arms) - 1 and has_last_fallthrough
            built_body = _build_match_arm_body(
                stmt.subject,
                extracted,
                guard,
                case_body,
                default_body if is_conditional else (ast.Pass(),),
            )
            arms.append(
                TypeTestArm(
                    extracted.tested_exprs,
                    built_body,
                    False,
                    alias=extracted.alias,
                    embeds_default=is_conditional,
                )
            )
        test_nodes = tuple(expr for arm in arms for expr in arm.tested_exprs)
        if strip_bare_return or strip_continue:
            return StatementDispatchSite(
                subject=stmt.subject,
                kind=InstanceDispatchKind(),
                arms=tuple(arms),
                default_body=default_body,
                is_whole_function=is_whole,
                test_nodes=test_nodes,
                replaced_nodes=replaced,
            )
        synthetic_test = ParsedTypeTest(
            stmt.subject,
            arms[0].tested_exprs,
            InstanceDispatchKind(),
            False,
            False,
            stmt.subject,
        )
        return _build_statement_site(
            synthetic_test,
            tuple(arms),
            default_body,
            replaced,
            is_whole,
            test_nodes,
            container=container if include_container else None,
            index=index if include_container else None,
            whole_fn_body=whole_fn_body if include_container else None,
        )

    if explicit_default is not None:
        return finalize(
            explicit_default,
            (stmt,),
            container is whole_fn_body and len(whole_fn_body) == 1,
            include_container=True,
        )

    tail = container[index + 1 :]
    if (
        tail
        and _always_terminates(tail)
        and (
            all(_always_terminates(body) for _ex, _g, body in raw_arms)
            or any(_has_any_return(body) for _ex, _g, body in raw_arms)
        )
    ):
        return finalize(
            tuple(tail),
            tuple(container[index:]),
            container is whole_fn_body and index == 0,
            include_container=True,
        )
    if (
        container is whole_fn_body
        and tail
        and all(_always_void_terminates(body) for _ex, _g, body in raw_arms)
        and not _has_value_return(tail)
    ):
        return finalize(
            tuple(tail),
            tuple(container[index:]),
            index == 0,
            strip_bare_return=True,
        )
    if (
        in_loop_body
        and tail
        and all(_ends_with_continue_only(body) for _ex, _g, body in raw_arms)
        and not _has_non_continue_loop_escape(tail)
    ):
        return finalize(
            _rewrite_loop_continues_to_returns(tail),
            tuple(container[index:]),
            False,
            strip_continue=True,
        )
    if (
        not tail
        and fallthrough_returns
        and all(_always_terminates(body) for _ex, _g, body in raw_arms)
        and any(_has_any_return(body) for _ex, _g, body in raw_arms)
    ):
        return finalize(
            fallthrough_returns,
            (stmt,),
            False,
        )
    if not any(_has_any_return(body) for _ex, _g, body in raw_arms):
        return finalize(
            (ast.Pass(),),
            (stmt,),
            container is whole_fn_body and len(whole_fn_body) == 1,
        )
    return None


def _is_pure_short_circuit_expr(expr: ast.expr) -> bool:
    """Whether `expr` is a side-effect-free literal or pure name/attribute chain safe to retain at an `IfExp` guard."""

    match expr:
        case (
            ast.Constant()
            | ast.Tuple(elts=[])
            | ast.List(elts=[])
            | ast.Set(elts=[])
            | ast.Dict(keys=[])
        ):
            return True
    return _is_pure_subject(expr)


def _extract_ternary_site(
    node: ast.IfExp,
    is_whole_return: bool,
    test_line: int | None = None,
    preferred_tested_names: frozenset[str] = frozenset(),
) -> TernaryDispatchSite | None:
    parsed = _parse_type_test(node.test)
    if parsed is not None:
        if not _matches_preferred_tested(parsed, preferred_tested_names):
            return None
        if parsed.negated:
            arm_body = (ast.Return(value=node.orelse),)
            default_body = (ast.Return(value=node.body),)
        else:
            arm_body = (ast.Return(value=node.body),)
            default_body = (ast.Return(value=node.orelse),)
        return TernaryDispatchSite(
            subject=parsed.subject,
            kind=parsed.kind,
            arms=(TypeTestArm(parsed.tested_exprs, arm_body, parsed.exact),),
            default_body=default_body,
            is_whole_function=is_whole_return,
            test_nodes=(parsed.test_node,),
            node=node,
        )
    if not isinstance(node.test, ast.BoolOp) or len(node.test.values) < 2:
        return None
    match_idx: int | None = None
    matched: ParsedTypeTest | None = None
    for idx, value in enumerate(node.test.values):
        if test_line is not None and not (
            value.lineno <= test_line <= (value.end_lineno or value.lineno)
        ):
            continue
        candidate = _parse_type_test(value)
        if candidate is not None and _matches_preferred_tested(
            candidate, preferred_tested_names
        ):
            match_idx = idx
            matched = candidate
            break
    if match_idx is None or matched is None:
        return None
    prefix_values = node.test.values[:match_idx]
    suffix_values = node.test.values[match_idx + 1 :]
    suffix_expr: ast.expr | None = (
        None
        if not suffix_values
        else (
            suffix_values[0]
            if len(suffix_values) == 1
            else ast.BoolOp(op=node.test.op, values=suffix_values)
        )
    )
    if isinstance(node.test.op, ast.And):
        hit_expr: ast.expr = (
            ast.IfExp(test=suffix_expr, body=node.body, orelse=node.orelse)
            if suffix_expr is not None
            else node.body
        )
        miss_expr: ast.expr = node.orelse
        arm_body, default_body = _polarity_bodies(
            matched.negated, (ast.Return(value=hit_expr),), (ast.Return(value=miss_expr),)
        )
        if not prefix_values:
            return TernaryDispatchSite(
                subject=matched.subject,
                kind=matched.kind,
                arms=(TypeTestArm(matched.tested_exprs, arm_body, matched.exact),),
                default_body=default_body,
                is_whole_function=is_whole_return,
                test_nodes=(matched.test_node,),
                node=node,
            )
        if not _is_pure_short_circuit_expr(node.orelse):
            return None
        guard_expr: ast.expr = (
            prefix_values[0]
            if len(prefix_values) == 1
            else ast.BoolOp(op=ast.And(), values=prefix_values)
        )
        return PrefixGuardedAndTernaryDispatchSite(
            subject=matched.subject,
            kind=matched.kind,
            arms=(TypeTestArm(matched.tested_exprs, arm_body, matched.exact),),
            default_body=default_body,
            is_whole_function=False,
            test_nodes=(matched.test_node,),
            node=node,
            guard_expr=guard_expr,
            short_circuit_expr=node.orelse,
        )
    if isinstance(node.test.op, ast.Or):
        hit_expr = node.body
        miss_expr = (
            ast.IfExp(test=suffix_expr, body=node.body, orelse=node.orelse)
            if suffix_expr is not None
            else node.orelse
        )
        arm_body, default_body = _polarity_bodies(
            matched.negated, (ast.Return(value=hit_expr),), (ast.Return(value=miss_expr),)
        )
        if not prefix_values:
            return TernaryDispatchSite(
                subject=matched.subject,
                kind=matched.kind,
                arms=(TypeTestArm(matched.tested_exprs, arm_body, matched.exact),),
                default_body=default_body,
                is_whole_function=is_whole_return,
                test_nodes=(matched.test_node,),
                node=node,
            )
        if not _is_pure_short_circuit_expr(node.body):
            return None
        guard_expr = (
            prefix_values[0]
            if len(prefix_values) == 1
            else ast.BoolOp(op=ast.Or(), values=prefix_values)
        )
        return PrefixGuardedOrTernaryDispatchSite(
            subject=matched.subject,
            kind=matched.kind,
            arms=(TypeTestArm(matched.tested_exprs, arm_body, matched.exact),),
            default_body=default_body,
            is_whole_function=False,
            test_nodes=(matched.test_node,),
            node=node,
            guard_expr=guard_expr,
            short_circuit_expr=node.body,
        )
    return None


def _node_covers_line(node: ast.AST, line: int | None) -> bool:
    if line is None:
        return True
    start = getattr(node, "lineno", None)
    if start is None:
        return False
    end = getattr(node, "end_lineno", start) or start
    return start <= line <= end


def _extract_multi_test_boolop_site(
    expr: ast.BoolOp,
    is_whole_return: bool,
    test_line: int | None = None,
) -> BooleanPredicateDispatchSite | None:
    """Extract multi-arm same-subject `BoolOp` chains (`T1 or (T2 and C)`, `not T1 or T2`,
    `T1 and not T2`, `not T1 and not T2`) into one polymorphic predicate dispatch."""

    values = expr.values
    is_or = isinstance(expr.op, ast.Or)
    for start_idx, first_val in enumerate(values):
        first = _parse_type_test(first_val)
        if first is None:
            continue
        subject_dump = ast.dump(first.subject)
        kind_cls = type(first.kind)
        arms: list[TypeTestArm] = []
        test_nodes: list[ast.AST] = []
        end_idx = start_idx + 1
        default_expr: ast.expr

        if is_or and not first.negated:
            # `TEST(A) or TEST(B) [or (TEST(C) and COND)] [or REST]`
            arms.append(
                TypeTestArm(
                    first.tested_exprs,
                    (ast.Return(value=ast.Constant(value=True)),),
                    first.exact,
                )
            )
            test_nodes.append(first.test_node)
            while end_idx < len(values):
                val = values[end_idx]
                parsed = _parse_type_test(val)
                if (
                    parsed is not None
                    and not parsed.negated
                    and ast.dump(parsed.subject) == subject_dump
                    and type(parsed.kind) is kind_cls
                ):
                    arms.append(
                        TypeTestArm(
                            parsed.tested_exprs,
                            (ast.Return(value=ast.Constant(value=True)),),
                            parsed.exact,
                        )
                    )
                    test_nodes.append(parsed.test_node)
                    end_idx += 1
                    continue
                if (
                    end_idx == len(values) - 1
                    and isinstance(val, ast.BoolOp)
                    and isinstance(val.op, ast.And)
                    and len(val.values) >= 2
                ):
                    head = _parse_type_test(val.values[0])
                    if (
                        head is not None
                        and not head.negated
                        and ast.dump(head.subject) == subject_dump
                        and type(head.kind) is kind_cls
                    ):
                        cond_values = val.values[1:]
                        cond_expr: ast.expr = (
                            cond_values[0]
                            if len(cond_values) == 1
                            else ast.BoolOp(op=ast.And(), values=cond_values)
                        )
                        arms.append(
                            TypeTestArm(
                                head.tested_exprs,
                                (ast.Return(value=cond_expr),),
                                head.exact,
                            )
                        )
                        test_nodes.append(head.test_node)
                        end_idx += 1
                break
            rest_values = values[end_idx:]
            default_expr = (
                ast.Constant(value=False)
                if not rest_values
                else (
                    rest_values[0]
                    if len(rest_values) == 1
                    else ast.BoolOp(op=ast.Or(), values=rest_values)
                )
            )
        elif is_or and first.negated:
            # `not TEST(A) or TEST(B1) [or TEST(B2)...] [or REST]`
            # Positive overrides have priority over `A` (if `x` is both `A` and `B`, `True` wins).
            positive_arms: list[TypeTestArm] = []
            positive_nodes: list[ast.AST] = []
            while end_idx < len(values):
                parsed = _parse_type_test(values[end_idx])
                if (
                    parsed is not None
                    and not parsed.negated
                    and ast.dump(parsed.subject) == subject_dump
                    and type(parsed.kind) is kind_cls
                ):
                    positive_arms.append(
                        TypeTestArm(
                            parsed.tested_exprs,
                            (ast.Return(value=ast.Constant(value=True)),),
                            parsed.exact,
                        )
                    )
                    positive_nodes.append(parsed.test_node)
                    end_idx += 1
                    continue
                break
            if not positive_arms:
                continue
            rest_values = values[end_idx:]
            a_expr: ast.expr = (
                ast.Constant(value=False)
                if not rest_values
                else (
                    rest_values[0]
                    if len(rest_values) == 1
                    else ast.BoolOp(op=ast.Or(), values=rest_values)
                )
            )
            arms = [
                *positive_arms,
                TypeTestArm(first.tested_exprs, (ast.Return(value=a_expr),), first.exact),
            ]
            test_nodes = [*positive_nodes, first.test_node]
            default_expr = ast.Constant(value=True)
        elif not is_or and not first.negated:
            # `TEST(A) and not TEST(B1) [and not TEST(B2)...] [and REST]`
            # Negated exclusions have priority over `A` (if `x` is both `A` and `B`, `False` wins).
            neg_arms: list[TypeTestArm] = []
            neg_nodes: list[ast.AST] = []
            while end_idx < len(values):
                parsed = _parse_type_test(values[end_idx])
                if (
                    parsed is not None
                    and parsed.negated
                    and ast.dump(parsed.subject) == subject_dump
                    and type(parsed.kind) is kind_cls
                ):
                    neg_arms.append(
                        TypeTestArm(
                            parsed.tested_exprs,
                            (ast.Return(value=ast.Constant(value=False)),),
                            parsed.exact,
                        )
                    )
                    neg_nodes.append(parsed.test_node)
                    end_idx += 1
                    continue
                break
            if not neg_arms:
                continue
            rest_values = values[end_idx:]
            a_expr = (
                ast.Constant(value=True)
                if not rest_values
                else (
                    rest_values[0]
                    if len(rest_values) == 1
                    else ast.BoolOp(op=ast.And(), values=rest_values)
                )
            )
            arms = [
                *neg_arms,
                TypeTestArm(first.tested_exprs, (ast.Return(value=a_expr),), first.exact),
            ]
            test_nodes = [*neg_nodes, first.test_node]
            default_expr = ast.Constant(value=False)
        else:
            # `not TEST(A) and not TEST(B) [...] [and REST]`
            arms.append(
                TypeTestArm(
                    first.tested_exprs,
                    (ast.Return(value=ast.Constant(value=False)),),
                    first.exact,
                )
            )
            test_nodes.append(first.test_node)
            while end_idx < len(values):
                parsed = _parse_type_test(values[end_idx])
                if (
                    parsed is not None
                    and parsed.negated
                    and ast.dump(parsed.subject) == subject_dump
                    and type(parsed.kind) is kind_cls
                ):
                    arms.append(
                        TypeTestArm(
                            parsed.tested_exprs,
                            (ast.Return(value=ast.Constant(value=False)),),
                            parsed.exact,
                        )
                    )
                    test_nodes.append(parsed.test_node)
                    end_idx += 1
                    continue
                break
            rest_values = values[end_idx:]
            default_expr = (
                ast.Constant(value=True)
                if not rest_values
                else (
                    rest_values[0]
                    if len(rest_values) == 1
                    else ast.BoolOp(op=ast.And(), values=rest_values)
                )
            )

        if len(arms) < 2:
            continue
        if not any(_node_covers_line(node, test_line) for node in test_nodes):
            continue
        default_body = (ast.Return(value=default_expr),)
        if start_idx == 0:
            return BooleanPredicateDispatchSite(
                subject=first.subject,
                kind=first.kind,
                arms=tuple(arms),
                default_body=default_body,
                is_whole_function=is_whole_return,
                test_nodes=tuple(test_nodes),
                predicate_expr=expr,
            )
        return BoolOpSuffixDispatchSite(
            subject=first.subject,
            kind=first.kind,
            arms=tuple(arms),
            default_body=default_body,
            is_whole_function=False,
            test_nodes=tuple(test_nodes),
            predicate_expr=values[start_idx],
            end_expr=values[-1],
        )
    return None


def _extract_boolean_expr_site(
    expr: ast.expr,
    is_whole_return: bool,
    test_line: int | None = None,
    preferred_tested_names: frozenset[str] = frozenset(),
) -> BooleanPredicateDispatchSite | None:
    """Extract bare `isinstance(x, Sub)` or compound `[PREFIX and/or] isinstance(x, Sub) [and/or REST]`."""

    parsed = _parse_type_test(expr)
    if parsed is not None:
        if not _matches_preferred_tested(parsed, preferred_tested_names):
            return None
        true_val = not parsed.negated
        return BooleanPredicateDispatchSite(
            subject=parsed.subject,
            kind=parsed.kind,
            arms=(
                TypeTestArm(
                    parsed.tested_exprs,
                    (ast.Return(value=ast.Constant(value=true_val)),),
                    parsed.exact,
                ),
            ),
            default_body=(ast.Return(value=ast.Constant(value=not true_val)),),
            is_whole_function=is_whole_return,
            test_nodes=(parsed.test_node,),
            predicate_expr=expr,
        )
    if not isinstance(expr, ast.BoolOp) or len(expr.values) < 2:
        return None
    multi = _extract_multi_test_boolop_site(expr, is_whole_return, test_line=test_line)
    if multi is not None and (
        not preferred_tested_names
        or bool(
            frozenset().union(*(_tested_leaf_names(arm.tested_exprs) for arm in multi.arms))
            & preferred_tested_names
        )
    ):
        return multi
    match_idx: int | None = None
    matched: ParsedTypeTest | None = None
    for idx, value in enumerate(expr.values):
        if test_line is not None and not (
            value.lineno <= test_line <= (value.end_lineno or value.lineno)
        ):
            continue
        candidate = _parse_type_test(value)
        if candidate is not None and _matches_preferred_tested(
            candidate, preferred_tested_names
        ):
            match_idx = idx
            matched = candidate
            break
    if match_idx is None or matched is None:
        return None
    rest_values = expr.values[match_idx + 1 :]
    if not rest_values:
        true_val = not matched.negated
        return BooleanPredicateDispatchSite(
            subject=matched.subject,
            kind=matched.kind,
            arms=(
                TypeTestArm(
                    matched.tested_exprs,
                    (ast.Return(value=ast.Constant(value=true_val)),),
                    matched.exact,
                ),
            ),
            default_body=(ast.Return(value=ast.Constant(value=not true_val)),),
            is_whole_function=False,
            test_nodes=(matched.test_node,),
            predicate_expr=expr.values[match_idx],
        )
    rest_expr: ast.expr = (
        rest_values[0]
        if len(rest_values) == 1
        else ast.BoolOp(op=expr.op, values=rest_values)
    )
    if isinstance(expr.op, ast.And):
        if matched.negated:
            arm_body: tuple[ast.stmt, ...] = (ast.Return(value=ast.Constant(value=False)),)
            default_body: tuple[ast.stmt, ...] = (ast.Return(value=rest_expr),)
        else:
            arm_body = (ast.Return(value=rest_expr),)
            default_body = (ast.Return(value=ast.Constant(value=False)),)
    else:
        if matched.negated:
            arm_body = (ast.Return(value=rest_expr),)
            default_body = (ast.Return(value=ast.Constant(value=True)),)
        else:
            arm_body = (ast.Return(value=ast.Constant(value=True)),)
            default_body = (ast.Return(value=rest_expr),)
    if match_idx == 0:
        return BooleanPredicateDispatchSite(
            subject=matched.subject,
            kind=matched.kind,
            arms=(TypeTestArm(matched.tested_exprs, arm_body, matched.exact),),
            default_body=default_body,
            is_whole_function=is_whole_return,
            test_nodes=(matched.test_node,),
            predicate_expr=expr,
        )
    return BoolOpSuffixDispatchSite(
        subject=matched.subject,
        kind=matched.kind,
        arms=(TypeTestArm(matched.tested_exprs, arm_body, matched.exact),),
        default_body=default_body,
        is_whole_function=False,
        test_nodes=(matched.test_node,),
        predicate_expr=expr.values[match_idx],
        end_expr=expr.values[-1],
    )


def _find_dispatch_site_pass(
    function: FunctionNode,
    test_line: int,
    preferred_tested_names: frozenset[str],
) -> DispatchSite | None:
    body = _body_without_docstring(function)
    used_local_names = _function_local_names(function)
    children = _statement_list_children_with_fallthrough(body)
    elif_if_ids: frozenset[int] = frozenset(
        id(stmt.orelse[0])
        for _c, _i, stmt, _l, _f in children
        if isinstance(stmt, ast.If)
        and len(stmt.orelse) == 1
        and isinstance(stmt.orelse[0], ast.If)
        and stmt.orelse[0].col_offset == stmt.col_offset
    )
    for (
        container,
        index,
        stmt,
        in_loop_body,
        fallthrough_returns,
    ) in children:
        if isinstance(stmt, ast.If) and (
            _node_covers_line(stmt.test, test_line)
            or (
                isinstance(stmt.test, ast.BoolOp)
                and any(_node_covers_line(value, test_line) for value in stmt.test.values)
            )
        ):
            extracted = _extract_if_site(
                container,
                index,
                stmt,
                body,
                test_line,
                in_loop_body=in_loop_body,
                preferred_tested_names=preferred_tested_names,
                fallthrough_returns=fallthrough_returns,
                used_local_names=used_local_names,
            )
            if extracted is not None and extracted.has_single_evaluation_subject():
                if id(stmt) in elif_if_ids:
                    if extracted.replaced_ast_nodes() == (stmt,):
                        return ElifDispatchSite(
                            subject=extracted.subject,
                            kind=extracted.kind,
                            arms=extracted.arms,
                            default_body=extracted.default_body,
                            is_whole_function=False,
                            test_nodes=extracted.test_nodes,
                            inner=extracted,
                        )
                    continue
                return extracted
        if isinstance(stmt, ast.Match) and (
            stmt.lineno == test_line
            or any(case.pattern.lineno == test_line for case in stmt.cases)
        ):
            extracted = _extract_match_site(
                container,
                index,
                stmt,
                body,
                in_loop_body=in_loop_body,
                fallthrough_returns=fallthrough_returns,
            )
            if extracted is not None and (
                not preferred_tested_names
                or bool(
                    frozenset().union(
                        *(_tested_leaf_names(arm.tested_exprs) for arm in extracted.arms)
                    )
                    & preferred_tested_names
                )
            ):
                return extracted
        if isinstance(stmt, ast.Return):
            match stmt:
                case ast.Return(value=ast.IfExp() as ifexp) if (
                    ifexp.test.lineno <= test_line <= (ifexp.test.end_lineno or ifexp.test.lineno)
                ):
                    is_whole = container is body and len(body) == 1
                    extracted = _extract_ternary_site(
                        ifexp,
                        is_whole,
                        test_line=test_line,
                        preferred_tested_names=preferred_tested_names,
                    )
                    if extracted is not None and extracted.has_single_evaluation_subject():
                        return extracted
                case ast.Return(value=ast.expr() as returned) if (
                    _node_covers_line(returned, test_line)
                    or (
                        isinstance(returned, ast.BoolOp)
                        and any(
                            _node_covers_line(value, test_line)
                            for value in returned.values
                        )
                    )
                ):
                    is_whole = container is body and len(body) == 1
                    extracted = _extract_boolean_expr_site(
                        returned,
                        is_whole,
                        test_line,
                        preferred_tested_names=preferred_tested_names,
                    )
                    if extracted is not None and extracted.has_single_evaluation_subject():
                        return extracted
    # Fallback: ternary `IfExp`, compound `BoolOp` (including non-constant-bool suffixes
    # inside unpushable `if`/`IfExp` conditions), or bare boolean type-test expression
    # (e.g. inside `any(...)`, `all(...)`, assignments, comprehensions) on `test_line`.
    branch_tests: set[int] = set()
    excluded_bare_tests: set[int] = set()
    for node in ast.walk(function):
        if isinstance(node, (ast.If, ast.IfExp)):
            branch_tests.add(id(node.test))
            excluded_bare_tests.add(id(node.test))
            if isinstance(node.test, ast.BoolOp):
                for val in node.test.values:
                    excluded_bare_tests.add(id(val))
        elif (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.Not)
            and _parse_type_test(node) is not None
        ):
            excluded_bare_tests.add(id(node.operand))
    for node in ast.walk(function):
        if isinstance(node, ast.IfExp) and (
            node.test.lineno <= test_line <= (node.test.end_lineno or node.test.lineno)
        ):
            extracted = _extract_ternary_site(
                node,
                is_whole_return=False,
                test_line=test_line,
                preferred_tested_names=preferred_tested_names,
            )
            if extracted is not None and extracted.has_single_evaluation_subject():
                return extracted
    for node in ast.walk(function):
        if isinstance(node, ast.BoolOp) and any(
            _node_covers_line(value, test_line) for value in node.values
        ):
            extracted = _extract_boolean_expr_site(
                node,
                is_whole_return=False,
                test_line=test_line,
                preferred_tested_names=preferred_tested_names,
            )
            if (
                extracted is not None
                and extracted.has_single_evaluation_subject()
                and (id(node) not in branch_tests or not extracted.returns_constant_bool)
            ):
                return extracted
    for node in ast.walk(function):
        if (
            isinstance(node, ast.expr)
            and id(node) not in excluded_bare_tests
            and _node_covers_line(node, test_line)
            and _parse_type_test(node) is not None
        ):
            extracted = _extract_boolean_expr_site(
                node,
                is_whole_return=False,
                test_line=test_line,
                preferred_tested_names=preferred_tested_names,
            )
            if extracted is not None and extracted.has_single_evaluation_subject():
                return extracted
    return None


def find_dispatch_site(
    function: FunctionNode,
    test_line: int,
    *,
    preferred_tested_names: frozenset[str] = frozenset(),
) -> DispatchSite | None:
    """Locate the normalized type-test dispatch in `function` whose test sits on `test_line`."""

    found = _find_dispatch_site_pass(function, test_line, preferred_tested_names)
    if found is not None or not preferred_tested_names:
        return found
    return _find_dispatch_site_pass(function, test_line, frozenset())


def _function_declared_outer_scope_names(
    function: FunctionNode,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(global_names, nonlocal_names)` declared directly in `function`'s own scope."""

    global_names: set[str] = set()
    nonlocal_names: set[str] = set()
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        match node:
            case ast.Global(names=names):
                global_names.update(names)
            case ast.Nonlocal(names=names):
                nonlocal_names.update(names)
            case _:
                stack.extend(ast.iter_child_nodes(node))
    return frozenset(global_names), frozenset(nonlocal_names)


def _body_mutated_names(body: Sequence[ast.stmt]) -> frozenset[str]:
    """Names bound, augmented, or deleted directly in `body` (without crossing nested scopes)."""

    names: set[str] = set()
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(
                name=name
            ):
                names.add(name)
                continue
            case ast.Lambda():
                continue
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                for child in ast.walk(node):
                    if isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name):
                        names.add(child.target.id)
                continue
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                names.add(name)
            case ast.AugAssign(target=ast.Name(id=name)):
                names.add(name)
            case ast.ExceptHandler(name=str() as name):
                names.add(name)
            case (
                ast.MatchAs(name=str() as name)
                | ast.MatchStar(name=str() as name)
                | ast.MatchMapping(rest=str() as name)
            ):
                names.add(name)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    bound = alias.asname or alias.name.partition(".")[0]
                    if bound != "*":
                        names.add(bound)
            case ast.TypeAlias(name=ast.Name(id=name)):
                names.add(name)
        stack.extend(ast.iter_child_nodes(node))
    return frozenset(names)


def _function_local_names(function: FunctionNode) -> frozenset[str]:
    global_names, _nonlocal_names = _function_declared_outer_scope_names(function)
    names: set[str] = {
        arg.arg for arg in ast.walk(function.args) if isinstance(arg, ast.arg)
    }
    names.update(_body_mutated_names(function.body))
    names.difference_update(global_names)
    return frozenset(names)


@dataclass(frozen=True)
class CapturedArgument:
    """One outer local forwarded into the pushed method, renaming on receiver collision."""

    call_expr: str
    param_name: str


@dataclass(frozen=True)
class OuterReceiverAlias:
    """One enclosing `self`/`cls` receiver renamed when forwarded into a pushed method."""

    source_name: str
    param_name: str


def _site_comprehension_locals(
    function: FunctionNode,
    site: DispatchSite,
) -> frozenset[str]:
    """Target names bound by comprehensions enclosing `site.test_nodes` inside `function`."""

    if not site.test_nodes:
        return frozenset()
    target_ids = frozenset(id(node) for node in site.test_nodes)
    names: set[str] = set()
    for node in ast.walk(function):
        match node:
            case (
                ast.ListComp(generators=gens)
                | ast.SetComp(generators=gens)
                | ast.DictComp(generators=gens)
                | ast.GeneratorExp(generators=gens)
            ):
                if any(id(sub) in target_ids for sub in ast.walk(node)):
                    for gen in gens:
                        for target_node in ast.walk(gen.target):
                            if isinstance(target_node, ast.Name) and isinstance(
                                target_node.ctx, ast.Store
                            ):
                                names.add(target_node.id)
    return frozenset(names)


def _outer_receiver_aliases(
    function: FunctionNode,
    site: DispatchSite,
    raw_bodies: Sequence[tuple[ast.stmt, ...]],
    enclosing_locals: frozenset[str] = frozenset(),
) -> tuple[OuterReceiverAlias, ...]:
    """Fresh parameter names for outer `self`/`cls` locals referenced independently of `site.subject`."""

    receiver = site.kind.receiver
    subject_name = site.subject.id if isinstance(site.subject, ast.Name) else None
    fn_locals = (
        _function_local_names(function)
        | enclosing_locals
        | _site_comprehension_locals(function, site)
    )
    opposite = "cls" if receiver == "self" else "self"
    candidates = tuple(
        src
        for src in (receiver, opposite)
        if src in fn_locals and src != subject_name
    )
    if not candidates:
        return ()
    subject_dump = ast.dump(site.subject)
    referenced: set[str] = set()

    def scan(node: ast.AST) -> None:
        if isinstance(node, ast.expr) and ast.dump(node) == subject_dump:
            return
        if isinstance(node, ast.Name) and node.id in candidates:
            referenced.add(node.id)
            return
        for child in ast.iter_child_nodes(node):
            scan(child)

    for body in raw_bodies:
        for stmt in body:
            scan(stmt)
    if not referenced:
        return ()
    used_names = set(fn_locals)
    for body in raw_bodies:
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name):
                    used_names.add(node.id)
    aliases: list[OuterReceiverAlias] = []
    for src in candidates:
        if src not in referenced:
            continue
        chosen: str | None = None
        for candidate in ("owner", "caller", "other"):
            if candidate not in used_names:
                chosen = candidate
                break
        if chosen is None:
            suffix = 1
            while f"outer_{src}_{suffix}" in used_names:
                suffix += 1
            chosen = f"outer_{src}_{suffix}"
        used_names.add(chosen)
        aliases.append(OuterReceiverAlias(source_name=src, param_name=chosen))
    return tuple(aliases)


def _rewrite_subject_to_receiver(
    statements: tuple[ast.stmt, ...],
    subject: ast.expr,
    receiver: str,
    alias: str | None = None,
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...] = (),
) -> tuple[ast.stmt, ...]:
    subject_dump = ast.dump(subject)
    outer_map = {item.source_name: item.param_name for item in outer_receiver_aliases}

    class _Rewriter(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if isinstance(node, ast.expr) and ast.dump(node) == subject_dump:
                return ast.Name(id=receiver, ctx=ast.Load())
            match node:
                case ast.Name(id=name, ctx=ast.Load()) if name == alias:
                    return ast.Name(id=receiver, ctx=ast.Load())
                case ast.Name(id=name, ctx=ast.Load()) if name in outer_map:
                    return ast.Name(id=outer_map[name], ctx=ast.Load())
            return super().visit(node)

    rewriter = _Rewriter()
    return tuple(cast(ast.stmt, rewriter.visit(copy.deepcopy(stmt))) for stmt in statements)


def _iter_arm_scope_nodes(body: Sequence[ast.stmt]) -> list[tuple[ast.AST, bool]]:
    """Walk statements in an arm's own function scope without descending into nested
    function/class/lambda/generator-expression bodies, tracking enclosing inner loops."""

    result: list[tuple[ast.AST, bool]] = []
    stack: list[tuple[ast.AST, bool]] = [(stmt, False) for stmt in reversed(body)]
    while stack:
        node, in_loop = stack.pop()
        result.append((node, in_loop))
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for child in (*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                    stack.append((child, in_loop))
                if node.returns is not None:
                    stack.append((node.returns, in_loop))
            case ast.ClassDef():
                for child in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
                    stack.append((child, in_loop))
            case ast.Lambda():
                for child in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
                    stack.append((child, in_loop))
            case ast.GeneratorExp():
                if node.generators:
                    stack.append((node.generators[0].iter, in_loop))
            case ast.For() | ast.AsyncFor():
                for child in reversed(node.orelse):
                    stack.append((child, in_loop))
                for child in reversed(node.body):
                    stack.append((child, True))
                stack.append((node.iter, in_loop))
                stack.append((node.target, in_loop))
            case ast.While():
                for child in reversed(node.orelse):
                    stack.append((child, in_loop))
                for child in reversed(node.body):
                    stack.append((child, True))
                stack.append((node.test, in_loop))
            case _:
                for child in reversed(list(ast.iter_child_nodes(node))):
                    stack.append((child, in_loop))
    return result


def _has_top_level_yield(body: Sequence[ast.stmt]) -> bool:
    return any(
        isinstance(node, (ast.Yield, ast.YieldFrom))
        for node, _in_loop in _iter_arm_scope_nodes(body)
    )


def _has_top_level_value_return(body: Sequence[ast.stmt]) -> bool:
    return any(
        isinstance(node, ast.Return) and node.value is not None
        for node, _in_loop in _iter_arm_scope_nodes(body)
    )


def _ensure_generator_body(body: tuple[ast.stmt, ...]) -> tuple[ast.stmt, ...]:
    if _has_top_level_yield(body):
        return body
    empty_yield = ast.Expr(
        value=ast.YieldFrom(value=ast.Tuple(elts=[], ctx=ast.Load()))
    )
    if len(body) == 1 and isinstance(body[0], ast.Pass):
        return (empty_yield,)
    return (*body, empty_yield)


def _analyze_arm_bodies(
    function: FunctionNode,
    site: DispatchSite,
    rewritten_bodies: Sequence[tuple[ast.stmt, ...]],
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...] = (),
    enclosing_locals: frozenset[str] = frozenset(),
) -> tuple[tuple[CapturedArgument, ...], bool]:
    """Validate purity of rewritten bodies and return `(captured_args, is_async)`."""

    fn_locals = (
        _function_local_names(function)
        | enclosing_locals
        | _site_comprehension_locals(function, site)
    )
    global_names, nonlocal_names = _function_declared_outer_scope_names(function)
    declared_outer_scope = global_names | nonlocal_names
    receiver = site.kind.receiver
    alias_to_source = {
        item.param_name: item.source_name for item in outer_receiver_aliases
    }
    captured: list[CapturedArgument] = []
    seen_captured: set[str] = set()
    uses_await = False

    reassigned = site.reassigned_targets
    for body in rewritten_bodies:
        if declared_outer_scope:
            rebound_outer = sorted(declared_outer_scope & _body_mutated_names(body))
            if rebound_outer:
                raise NeedsInput(
                    f"`{function.name}` rebinds `global`/`nonlocal` "
                    f"{', '.join(rebound_outer)} inside a pushed arm",
                    NeededInput.SOURCE_CHANGE,
                )
        body_live_in = _live_in_names(body) | (reassigned & _names_loaded_in(body))
        for node, in_loop in _iter_arm_scope_nodes(body):
            if isinstance(node, (ast.Break, ast.Continue)) and not in_loop:
                raise NeedsInput(
                    f"`{function.name}` uses `{type(node).__name__}` inside a type-test "
                    "arm, which cannot be moved into a separate method",
                    NeededInput.SOURCE_CHANGE,
                )
            if isinstance(node, (ast.Yield, ast.YieldFrom)) and not site.is_yielding:
                raise NeedsInput(
                    f"`{function.name}` uses `{type(node).__name__}` inside a type-test "
                    "arm, which cannot be moved into a separate method",
                    NeededInput.SOURCE_CHANGE,
                )
            if isinstance(node, ast.Await):
                uses_await = True
            match node:
                case ast.Call(func=ast.Name(id="super")):
                    raise NeedsInput(
                        f"`{function.name}` calls `super()` inside a type-test arm",
                        NeededInput.SOURCE_CHANGE,
                    )
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, (ast.Global, ast.Nonlocal)):
                    raise NeedsInput(
                        f"`{function.name}` uses `global`/`nonlocal` inside a type-test arm",
                        NeededInput.SOURCE_CHANGE,
                    )
        for stmt in body:
            for node in ast.walk(stmt):
                match node:
                    case ast.Name(id=name, ctx=ast.Load()) if (
                        name in alias_to_source
                        and name in body_live_in
                        and name not in seen_captured
                    ):
                        seen_captured.add(name)
                        captured.append(
                            CapturedArgument(
                                call_expr=alias_to_source[name], param_name=name
                            )
                        )
                    case ast.Name(id=name, ctx=ast.Load()) if (
                        name != receiver
                        and name in fn_locals
                        and name in body_live_in
                        and name not in seen_captured
                    ):
                        seen_captured.add(name)
                        captured.append(CapturedArgument(call_expr=name, param_name=name))
                    case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == receiver:
                        raise NeedsInput(
                            f"`{function.name}` rebinds the tested subject `{ast.unparse(site.subject)}`",
                            NeededInput.SOURCE_CHANGE,
                        )

    # Reject if an arm mutates or assigns a local variable read outside the replaced span
    # or carried across iterations of an enclosing loop.
    if not site.is_whole_function:
        for body in rewritten_bodies:
            for stmt in body:
                for node in ast.walk(stmt):
                    match node:
                        case ast.AugAssign(target=ast.Name(id=name)) if (
                            name in fn_locals and name not in reassigned
                        ):
                            raise NeedsInput(
                                f"`{function.name}` mutates outer local `{name}` inside a type-test arm",
                                NeededInput.SOURCE_CHANGE,
                            )
    if site.checks_local_store_escapes:
        replaced_nodes = site.replaced_ast_nodes()
        escaping = _escaping_local_stores(function, replaced_nodes, rewritten_bodies)
        if escaping:
            raise NeedsInput(
                f"`{function.name}` assigns outer local(s) {', '.join(escaping)} inside a dispatch arm",
                NeededInput.SOURCE_CHANGE,
            )

    if uses_await and not isinstance(function, ast.AsyncFunctionDef):
        raise NeedsInput(
            f"`{function.name}` uses `await` outside an async function",
            NeededInput.PROOF,
        )
    if site.is_yielding and (uses_await or isinstance(function, ast.AsyncFunctionDef)):
        raise NeedsInput(
            f"`{function.name}` is an async generator; `yield from` is not valid in async def",
            NeededInput.SOURCE_CHANGE,
        )
    return tuple(captured), uses_await


def _unpack_union_annotations(expr: ast.expr) -> tuple[ast.expr, ...]:
    match expr:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return (*_unpack_union_annotations(left), *_unpack_union_annotations(right))
        case ast.Subscript(
            value=ast.Name(id="Union") | ast.Attribute(attr="Union"),
            slice=ast.Tuple(elts=elts),
        ):
            return tuple(elts)
    return (expr,)


class FunctionEnclosure(ABC):
    """Whether a consumer function is module-level, a class method, or nested in a function."""

    @abstractmethod
    def body_statements(self, module: ast.Module) -> list[ast.stmt]:
        raise NotImplementedError

    def receiver_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        del snapshot
        return None

    def field_annotation(self, field_name: str) -> ast.expr | None:
        del field_name
        return None

    def enclosing_local_names(self) -> frozenset[str]:
        return frozenset()

    def enclosing_function_chain(self) -> tuple[FunctionNode, ...]:
        return ()

    def enclosing_receiver_annotation(
        self, function: FunctionNode, receiver: str
    ) -> ast.expr | None:
        del function, receiver
        return None

    def enclosing_type_param_names(self) -> frozenset[str]:
        return frozenset()

    def class_receiver_symbol(self, snapshot):
        """Return enclosing class symbol for ClassEnclosure or None."""
        return None

    def declaring_class_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        """Return enclosing class symbol for any method (including `@staticmethod`), or None."""
        del snapshot
        return None

    def dispatch_kind_for_receiver(self, subject, first_param, function, source_path, snapshot):
        """Return dispatch kind if subject is this class enclosure's receiver."""
        parsed = snapshot.parsed_module_for_source_path(source_path)
        declared = ProbeOwnerResolver.of(parsed).builder.path_of(subject).declared(snapshot.declared_receiver_typing)
        if isinstance(declared, DeclaredClassObject):
            return ClassDispatchKind()
        if isinstance(declared, DeclaredInstance):
            return InstanceDispatchKind()
        span = ReceiverSpan.of(source_path, subject)
        inferred = snapshot.type_checker.receiver_types((span,)).get(span)
        if isinstance(inferred, InferredReceiverType):
            if inferred.instances:
                return InstanceDispatchKind()
            if inferred.families:
                return ClassDispatchKind()
        raise NeedsInput(f'cannot determine whether `{ast.unparse(subject)}` at {source_path}:{subject.lineno} is a class object (`type[...]`) or an instance', NeededInput.PROOF)


@dataclass(frozen=True)
class ModuleEnclosure(FunctionEnclosure):
    """Top-level function declared directly in a module."""

    def body_statements(self, module: ast.Module) -> list[ast.stmt]:
        return module.body


def _is_staticmethod(function: FunctionNode) -> bool:
    return any(
        isinstance(dec, ast.Name) and dec.id == "staticmethod"
        for dec in function.decorator_list
    )


@dataclass(frozen=True)
class StaticMethodEnclosure(FunctionEnclosure):
    """`@staticmethod` declared directly on a scanned class (no `self`/`cls` receiver)."""

    owner: ResolvedClassTarget

    def body_statements(self, module: ast.Module) -> list[ast.stmt]:
        del module
        return self.owner.node.body

    def enclosing_type_param_names(self) -> frozenset[str]:
        return frozenset(
            tp.name for tp in getattr(self.owner.node, "type_params", ())
        )

    def declaring_class_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return self.owner.required_symbol(snapshot)


@dataclass(frozen=True)
class ClassEnclosure(StaticMethodEnclosure):
    """Instance or class method declared directly on a scanned class."""

    def receiver_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return self.owner.required_symbol(snapshot)

    def field_annotation(self, field_name: str) -> ast.expr | None:
        for statement in self.owner.node.body:
            match statement:
                case ast.AnnAssign(
                    target=ast.Name(id=target_name), annotation=ann
                ) if target_name == field_name:
                    return ann
        return None

    def class_receiver_symbol(self, snapshot):
        return self.receiver_symbol(snapshot)

    def enclosing_receiver_annotation(
        self, function: FunctionNode, receiver: str
    ) -> ast.expr | None:
        positional = (*function.args.posonlyargs, *function.args.args)
        if not positional or positional[0].arg != receiver:
            return None
        owner_expr = _qualname_expr(self.owner.qualname)
        is_classmethod = any(
            isinstance(dec, ast.Name) and dec.id == "classmethod"
            for dec in function.decorator_list
        )
        if is_classmethod:
            return ast.Subscript(
                value=ast.Name(id="type", ctx=ast.Load()),
                slice=owner_expr,
                ctx=ast.Load(),
            )
        return owner_expr

    def dispatch_kind_for_receiver(self, subject, first_param, function, source_path, snapshot):
        if isinstance(subject, ast.Name) and subject.id == first_param:
            is_cm = any((isinstance(dec, ast.Name) and dec.id == 'classmethod' for dec in function.decorator_list))
            return ClassDispatchKind() if is_cm else InstanceDispatchKind()
        return super().dispatch_kind_for_receiver(subject, first_param, function, source_path, snapshot)


@dataclass(frozen=True)
class NestedFunctionEnclosure(FunctionEnclosure):
    """Function nested inside one or more enclosing functions (optionally inside a class)."""

    enclosing_functions: tuple[FunctionNode, ...]
    enclosing_class: StaticMethodEnclosure | None = None

    def body_statements(self, module: ast.Module) -> list[ast.stmt]:
        del module
        return self.enclosing_functions[-1].body

    def enclosing_local_names(self) -> frozenset[str]:
        return frozenset().union(
            *(_function_local_names(fn) for fn in self.enclosing_functions)
        )

    def enclosing_function_chain(self) -> tuple[FunctionNode, ...]:
        return self.enclosing_functions

    def enclosing_receiver_annotation(
        self, function: FunctionNode, receiver: str
    ) -> ast.expr | None:
        del function
        if self.enclosing_class is None or not self.enclosing_functions:
            return None
        return self.enclosing_class.enclosing_receiver_annotation(
            self.enclosing_functions[0], receiver
        )

    def enclosing_type_param_names(self) -> frozenset[str]:
        names = set(
            self.enclosing_class.enclosing_type_param_names()
            if self.enclosing_class is not None
            else ()
        )
        for fn in self.enclosing_functions:
            names.update(tp.name for tp in getattr(fn, "type_params", ()))
        return frozenset(names)


def _find_child_function(
    statements: list[ast.stmt],
    name: str,
    *,
    test_line: int | None = None,
    search_nested_blocks: bool = False,
) -> FunctionNode | None:
    """Locate `def name` in `statements` (optionally inside compound blocks, never crossing inner defs/classes)."""

    candidates: list[FunctionNode] = []
    if search_nested_blocks:
        for _container, _idx, stmt, _in_loop in _statement_list_children(statements):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == name:
                candidates.append(stmt)
    else:
        for stmt in statements:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == name:
                candidates.append(stmt)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    if test_line is not None:
        containing = [
            fn
            for fn in candidates
            if fn.lineno <= test_line <= (fn.end_lineno or fn.lineno)
        ]
        if len(containing) == 1:
            return containing[0]
    return None


def _format_receiver_call(subject: ast.expr, method_name: str, call_args: str) -> str:
    subject_source = ast.unparse(subject)
    if isinstance(subject, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)):
        return f"{subject_source}.{method_name}({call_args})"
    return f"({subject_source}).{method_name}({call_args})"


def _declared_subject_annotation(
    subject: ast.expr,
    first_param: str | None,
    positional: tuple[ast.arg, ...],
    kwonlyargs: Sequence[ast.arg],
    enclosure: FunctionEnclosure,
) -> ast.expr | None:
    match subject:
        case ast.Name(id=name):
            matched_param = next(
                (arg for arg in (*positional, *kwonlyargs) if arg.arg == name),
                None,
            )
            if matched_param is not None:
                ann_tuple = declared_annotations(matched_param)
                return ann_tuple[0] if ann_tuple else None
        case ast.Attribute(value=ast.Name(id=name), attr=field_name) if (
            name == first_param
        ):
            return enclosure.field_annotation(field_name)
    return None


def _subscript_element_annotations(container_annotation: ast.expr) -> tuple[ast.expr, ...]:
    """Element annotations yielded by indexing a declared tuple, list, or sequence."""

    elements: list[ast.expr] = []
    for branch in _unpack_union_annotations(container_annotation):
        if not isinstance(branch, ast.Subscript):
            return ()
        base_name = (
            branch.value.id
            if isinstance(branch.value, ast.Name)
            else branch.value.attr
            if isinstance(branch.value, ast.Attribute)
            else None
        )
        if base_name in {"tuple", "Tuple"}:
            match branch.slice:
                case ast.Tuple(elts=[element, ast.Constant(value=Ellipsis)]):
                    elements.append(element)
                case ast.Tuple(elts=tuple_elts) if tuple_elts and not any(
                    isinstance(item, ast.Constant) and item.value is Ellipsis
                    for item in tuple_elts
                ):
                    elements.extend(tuple_elts)
                case _:
                    return ()
        elif base_name in {"list", "List", "Sequence", "MutableSequence"}:
            elements.append(branch.slice)
        else:
            return ()
    return tuple(elements)


def _resolve_subject_roots(
    snapshot: CodemodSourceSnapshot,
    resolver: AnsweredMethod,
    enclosure: FunctionEnclosure,
    function: FunctionNode,
    site: DispatchSite,
    parents: AstParentIndex,
    source_path: str,
) -> tuple[tuple[str, ...], ...]:
    """Union branches of conjunctive scanned root classes every value of `site.subject` inhabits."""

    positional = (*function.args.posonlyargs, *function.args.args)
    first_param = positional[0].arg if positional else None
    annotations: tuple[ast.expr, ...] = ()
    branches: list[tuple[str, ...]] = []

    direct_symbol = site.kind.direct_subject_symbol(
        resolver, source_path, site.subject, parents
    )
    if direct_symbol is not None:
        return ((direct_symbol,),)

    match site.subject:
        case ast.Name(id=name) if name == first_param:
            owner_symbol = enclosure.receiver_symbol(snapshot)
            if owner_symbol is not None:
                branches.append((owner_symbol,))
            else:
                ann = _declared_subject_annotation(
                    site.subject, first_param, positional, function.args.kwonlyargs, enclosure
                )
                annotations = (ann,) if ann is not None else ()
        case ast.Subscript(value=container_expr, slice=index_expr) if not isinstance(
            index_expr, ast.Slice
        ):
            container_ann = _declared_subject_annotation(
                container_expr,
                first_param,
                positional,
                function.args.kwonlyargs,
                enclosure,
            )
            if container_ann is not None:
                annotations = _subscript_element_annotations(container_ann)
        case _:
            ann = _declared_subject_annotation(
                site.subject, first_param, positional, function.args.kwonlyargs, enclosure
            )
            annotations = (ann,) if ann is not None else ()

    if not branches and annotations:
        resolved_all = True
        for annotation in annotations:
            for branch in _unpack_union_annotations(annotation):
                unwrapped = site.kind.unwrap_annotation(branch)
                symbol = (
                    None
                    if unwrapped is None
                    else resolver.class_symbol(
                        source_path, unwrapped, cast(dict[ast.AST, ast.AST], parents)
                    )
                )
                if symbol is None:
                    resolved_all = False
                    break
                branches.append((symbol,))
            if not resolved_all:
                break
        if not resolved_all:
            branches.clear()

    if not branches:
        # Check that a bare local is not rebound before trusting mypy's inferred type.
        if isinstance(site.subject, ast.Name):
            parsed = snapshot.parsed_module_for_source_path(source_path)
            if not parsed.fact(ModuleNodeIndex).bound_once(site.subject):
                raise NeedsInput(
                    f"`{site.subject.id}` is bound more than once in `{function.name}`, "
                    "so no single inferred type holds every value it reaches",
                    NeededInput.PROOF,
                )
        span = ReceiverSpan.of(source_path, site.subject)
        answer = snapshot.type_checker.receiver_types((span,)).get(span)
        classes_by_symbol = snapshot.required_class_family_index.classes_by_symbol
        if not isinstance(answer, InferredReceiverType) or not answer.classes:
            # Fallback for unannotated parameters of closed-caller functions/methods:
            # prove the parameter type from all direct call sites in the snapshot.
            parsed = snapshot.parsed_module_for_source_path(source_path)
            fallback_branches: list[tuple[str, ...]] = []
            match site.subject:
                case ast.Name() as subject_name:
                    call_spans = closed_parameter_call_argument_spans(
                        snapshot, parsed, subject_name
                    )
                    if call_spans is not None:
                        call_answers = snapshot.type_checker.receiver_types(call_spans)
                        if all(
                            isinstance(call_answers.get(cs), InferredReceiverType)
                            and bool(cast(InferredReceiverType, call_answers[cs]).classes)
                            for cs in call_spans
                        ):
                            for cs in call_spans:
                                cs_ans = cast(InferredReceiverType, call_answers[cs])
                                site.kind.require_inferred_compatible(
                                    cs_ans, ast.unparse(site.subject)
                                )
                                for conj in cs_ans.branch_conjunctions():
                                    scanned = tuple(
                                        sym for sym in conj if sym in classes_by_symbol
                                    )
                                    if not scanned:
                                        fallback_branches.clear()
                                        break
                                    fallback_branches.append(scanned)
                                else:
                                    continue
                                break
                case ast.Attribute(value=ast.Name() as root_name, attr=attr_name):
                    call_spans = closed_parameter_call_argument_spans(
                        snapshot, parsed, root_name
                    )
                    if call_spans is not None:
                        call_answers = snapshot.type_checker.receiver_types(call_spans)
                        typing_ctx = snapshot.declared_receiver_typing
                        if all(
                            isinstance(call_answers.get(cs), InferredReceiverType)
                            and bool(cast(InferredReceiverType, call_answers[cs]).classes)
                            for cs in call_spans
                        ):
                            resolved_all_calls = True
                            for cs in call_spans:
                                cs_ans = cast(InferredReceiverType, call_answers[cs])
                                for cls_sym in cs_ans.classes:
                                    if cls_sym not in classes_by_symbol:
                                        resolved_all_calls = False
                                        break
                                    attr_type = DeclaredInstance((cls_sym,)).attribute(
                                        typing_ctx, attr_name
                                    )
                                    attr_syms = tuple(
                                        sym
                                        for sym in attr_type.class_symbols()
                                        if sym in classes_by_symbol
                                    )
                                    if not attr_syms:
                                        resolved_all_calls = False
                                        break
                                    for sym in attr_syms:
                                        fallback_branches.append((sym,))
                                if not resolved_all_calls:
                                    fallback_branches.clear()
                                    break
            if fallback_branches:
                branches.extend(fallback_branches)
            else:
                raise NeedsInput(
                    f"`{ast.unparse(site.subject)}` has no declared or inferred scanned class family",
                    NeededInput.SOURCE_CHANGE,
                )
        else:
            inferred_branches = answer.branch_conjunctions()
            scanned_branches: list[tuple[str, ...]] = []
            for conjunction in inferred_branches:
                scanned = tuple(
                    symbol for symbol in conjunction if symbol in classes_by_symbol
                )
                if not scanned:
                    raise NeedsInput(
                        f"the type checker infers `{answer.spelled}` for `{ast.unparse(site.subject)}`, "
                        "which includes classes outside the scanned repository",
                        NeededInput.SOURCE_CHANGE,
                    )
                scanned_branches.append(scanned)
            site.kind.require_inferred_compatible(answer, ast.unparse(site.subject))
            branches.extend(scanned_branches)

    return tuple(dict.fromkeys(branches))


def _nearest_shared_ancestor(
    snapshot: CodemodSourceSnapshot, branches: Sequence[tuple[str, ...]]
) -> str | None:
    index = snapshot.required_class_family_index
    if not branches:
        return None
    covered_per_branch = [
        frozenset().union(
            *(
                frozenset((sym, *index.ancestor_symbols(sym)))
                for sym in branch
                if sym in index.classes_by_symbol
            )
        )
        for branch in branches
    ]
    if any(not covered for covered in covered_per_branch):
        return None
    common = frozenset.intersection(*covered_per_branch)
    scanned = [sym for sym in common if sym in index.classes_by_symbol]
    if not scanned:
        return None
    return max(scanned, key=lambda sym: (len(index.ancestor_symbols(sym)), sym))


def _body_bound_names(body: Sequence[ast.stmt]) -> frozenset[str]:
    """Every lexical name bound inside `body` (stores, comprehensions, lambdas, defs, handlers, aliases)."""

    bound: set[str] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            match node:
                case ast.Name(id=name, ctx=ast.Store()):
                    bound.add(name)
                case ast.arg(arg=name):
                    bound.add(name)
                case ast.ExceptHandler(name=str() as name):
                    bound.add(name)
                case ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name):
                    bound.add(name)
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                    bound.add(name)
                case ast.alias(name=raw_name, asname=asname):
                    bound.add(asname or raw_name.split(".", 1)[0])
    return frozenset(bound)


def _module_binds_top_level(module: ast.Module, attr_name: str) -> bool:
    """Whether `attr_name` is directly bound at top level of `module`."""

    for stmt in module.body:
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(
                name=name
            ) if name == attr_name:
                return True
            case ast.Assign(targets=targets):
                for target in targets:
                    if any(
                        isinstance(node, ast.Name) and node.id == attr_name
                        for node in ast.walk(target)
                    ):
                        return True
            case ast.AnnAssign(target=ast.Name(id=name)) if name == attr_name:
                return True
            case ast.TypeAlias(name=ast.Name(id=name)) if name == attr_name:
                return True
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                if any(
                    (alias.asname or alias.name.partition(".")[0]) == attr_name
                    for alias in aliases
                ):
                    return True
    return False


def _import_source_for_binding(
    snapshot: CodemodSourceSnapshot,
    source_module: ParsedModule,
    destination_file_path: str,
    name: str,
    expected: ModuleNominalBindingWitness,
    scanned_module_names: frozenset[str],
) -> str | None:
    """Resolve the acyclic import statement that binds `name` to `expected` in
    `destination_file_path`, preserving module imports and `as` aliases."""

    import_graph = snapshot.module_import_graph
    targets = snapshot.source_index.targets_matching_repository_symbol(
        expected.qualified_name
    )
    if len(targets) == 1:
        target = targets[0]
        if target.node_kind is AstTargetNodeKind.MODULE:
            return import_graph.required_module_import_source(
                importing_file_path=destination_file_path,
                imported_file_path=target.file_path,
                bound_name=name,
            )
        if "." in target.qualname:
            return None
        return import_graph.required_import_source(
            importing_file_path=destination_file_path,
            imported_file_path=target.file_path,
            imported_name=target.qualname,
            bound_name=name,
        )
    module_name, sep, attr_name = expected.qualified_name.rpartition(".")
    if sep and module_name in scanned_module_names and attr_name.isidentifier():
        imported_file = import_graph.unique_source_file_for_module_name(module_name)
        if imported_file is not None:
            imported_parsed = snapshot.parsed_module_for_source_path(
                imported_file.file_path
            )
            if _module_binds_top_level(imported_parsed.module, attr_name):
                return import_graph.required_import_source(
                    importing_file_path=destination_file_path,
                    imported_file_path=imported_file.file_path,
                    imported_name=attr_name,
                    bound_name=name,
                )
    return _external_import_source_for_name(
        source_module.module, name, scanned_module_names
    )


def _imported_file_for_binding(
    snapshot: CodemodSourceSnapshot,
    expected: ModuleNominalBindingWitness,
    scanned_module_names: frozenset[str],
) -> str | None:
    """Return the scanned source file a cross-module import of `expected` would read."""

    import_graph = snapshot.module_import_graph
    targets = snapshot.source_index.targets_matching_repository_symbol(
        expected.qualified_name
    )
    if len(targets) == 1:
        target = targets[0]
        if target.node_kind is AstTargetNodeKind.MODULE or "." not in target.qualname:
            return target.file_path
        return None
    module_name, sep, attr_name = expected.qualified_name.rpartition(".")
    if sep and module_name in scanned_module_names and attr_name.isidentifier():
        imported_file = import_graph.unique_source_file_for_module_name(module_name)
        if imported_file is not None:
            imported_parsed = snapshot.parsed_module_for_source_path(
                imported_file.file_path
            )
            if _module_binds_top_level(imported_parsed.module, attr_name):
                return imported_file.file_path
    return None


def _annotation_loaded_names(body: tuple[ast.stmt, ...]) -> frozenset[str]:
    """Return loaded `ast.Name` identifiers appearing inside type annotations in `body`."""

    names: set[str] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            annotation_nodes: tuple[ast.expr, ...] = ()
            match node:
                case ast.AnnAssign(annotation=ann):
                    annotation_nodes = (ann,)
                case ast.arg(annotation=ann) if ann is not None:
                    annotation_nodes = (ann,)
                case ast.FunctionDef(returns=ret) | ast.AsyncFunctionDef(returns=ret) if (
                    ret is not None
                ):
                    annotation_nodes = (ret,)
            for ann_expr in annotation_nodes:
                names.update(_names_loaded_in((ann_expr,)))
    return frozenset(names)


def _strip_cyclic_local_annotations(
    body: tuple[ast.stmt, ...], cyclic_names: frozenset[str]
) -> tuple[ast.stmt, ...]:
    """Drop local-variable annotations referencing `cyclic_names` inside a pushed method body.

    Local variable annotations inside function bodies have zero runtime effect (PEP 526);
    stripping a cyclic annotation preserves exact runtime semantics without adding a cycle.
    """

    if not cyclic_names:
        return body

    class _LocalAnnotationStripper(ast.NodeTransformer):
        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            return node

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
            self.generic_visit(node)
            value = node.value
            if not value:
                return node
            if _names_loaded_in((node.annotation,)) & cyclic_names:
                return ast.copy_location(
                    ast.Assign(targets=[node.target], value=value),
                    node,
                )
            return node

    stripper = _LocalAnnotationStripper()
    return tuple(
        cast(ast.stmt, stripper.visit(copy.deepcopy(stmt))) for stmt in body
    )


MAX_CYCLE_BREAKING_FORWARDED_GLOBALS = 2


def _forward_unimportable_consumer_globals(
    snapshot: CodemodSourceSnapshot,
    source_module: ParsedModule,
    source_line: int,
    function: FunctionNode,
    receiver: str,
    enclosing_locals: frozenset[str],
    captured_args: tuple[CapturedArgument, ...],
    targets_and_bodies: Sequence[tuple[ResolvedClassTarget, tuple[ast.stmt, ...]]],
    *,
    forward_unindexed_module_globals: bool = False,
) -> tuple[tuple[CapturedArgument, ...], frozenset[str]]:
    """Find unshadowed, non-mutated consumer globals whose import into a destination module
    would create a cycle (or, when enabled, unindexed top-level module globals) and return
    the updated `captured_args` plus the cyclic/unimportable names for annotation stripping."""

    bindings = snapshot.module_binding_proof
    import_graph = snapshot.module_import_graph
    scanned_module_names = frozenset(import_graph.source_files_by_module_name)
    existing_params = frozenset((receiver, *(arg.param_name for arg in captured_args)))
    all_body_bound = frozenset().union(
        *(_body_bound_names(body) for _, body in targets_and_bodies)
    )
    function_locals = enclosing_locals | _body_bound_names(tuple(function.body))
    source_top_level = (
        frozenset(
            name
            for name in _body_bound_names(tuple(source_module.module.body))
            if name not in builtins.__dict__
        )
        if forward_unindexed_module_globals
        else frozenset()
    )
    forwarded_names: set[str] = set()
    for destination, body in targets_and_bodies:
        if destination.file_path == source_module.file_path:
            continue
        dest_module = snapshot.parsed_module_for_source_path(destination.file_path)
        dest_module_name = import_graph.module_name_for_file_path(destination.file_path)
        dest_end_line = (
            max(
                (stmt.end_lineno or stmt.lineno for stmt in dest_module.module.body),
                default=destination.node.lineno,
            )
            + 1
        )
        excluded = existing_params | _body_bound_names(body)
        loaded_names = _names_loaded_in(body) - excluded
        for name in loaded_names:
            reference = ast.Name(id=name, ctx=ast.Load())
            expected = bindings.reference_or_builtin_witness_at(
                source_module, reference, line=source_line
            )
            if expected is None:
                if name in source_top_level:
                    forwarded_names.add(name)
                continue
            actual = bindings.reference_or_builtin_witness_at(
                dest_module, reference, line=dest_end_line
            )
            if actual is not None:
                continue
            if (
                dest_module_name is not None
                and expected.qualified_name == f"{dest_module_name}.{name}"
                and _module_binds_top_level(dest_module.module, name)
            ):
                continue
            imported_file = _imported_file_for_binding(
                snapshot, expected, scanned_module_names
            )
            if imported_file is not None and import_graph.import_would_create_cycle(
                importing_file_path=destination.file_path,
                imported_file_path=imported_file,
            ):
                forwarded_names.add(name)

    if not forwarded_names:
        return captured_args, frozenset()

    frozen_forwarded = frozenset(forwarded_names)
    stripped_bodies = tuple(
        _strip_cyclic_local_annotations(body, frozen_forwarded)
        for _, body in targets_and_bodies
    )
    remaining_annotations = frozenset().union(
        *(_annotation_loaded_names(body) for body in stripped_bodies)
    )
    remaining_loads = frozenset().union(
        *(_names_loaded_in(body) for body in stripped_bodies)
    )
    extra_captures = tuple(
        CapturedArgument(call_expr=name, param_name=name)
        for name in sorted(forwarded_names)
        if name in remaining_loads
        and name not in existing_params
        and name not in all_body_bound
        and name not in function_locals
        and name not in remaining_annotations
    )
    if len(extra_captures) > MAX_CYCLE_BREAKING_FORWARDED_GLOBALS:
        injected = ", ".join(arg.param_name for arg in extra_captures)
        raise NeedsInput(
            f"pushing `{function.name}` would inject {len(extra_captures)} cycle-breaking "
            f"foreign bindings ({injected}) as positional parameters (limit "
            f"{MAX_CYCLE_BREAKING_FORWARDED_GLOBALS}); break the module cycle first",
            NeededInput.SOURCE_CHANGE,
        )
    return (*captured_args, *extra_captures), frozen_forwarded


def _cycle_breaking_global_captures(
    snapshot: CodemodSourceSnapshot,
    source_module: ParsedModule,
    source_line: int,
    function: FunctionNode,
    receiver: str,
    enclosing_locals: frozenset[str],
    captured_args: tuple[CapturedArgument, ...],
    base: ResolvedClassTarget,
    mro_plan: _MroDispatchPlan,
    rewritten_arms: list[ResolvedTargetArm],
    rewritten_default: tuple[ast.stmt, ...],
) -> tuple[tuple[CapturedArgument, ...], list[ResolvedTargetArm], tuple[ast.stmt, ...]]:
    """Forward cycle-causing consumer-module globals as explicit parameters on pushed methods.

    When pushing a dispatch from a higher-layer consumer module onto a lower-layer class
    family, importing a consumer-module helper/class back into the lower layer would close
    an import cycle. Passing that unshadowed module-level value from the consumer call site
    eliminates the cycle while preserving exact runtime behavior.
    """

    base_body = mro_plan.base_body_for(rewritten_arms, rewritten_default)
    targets_and_bodies: list[tuple[ResolvedClassTarget, tuple[ast.stmt, ...]]] = [
        (base, base_body),
        *(
            (target_cls, resolved_arm.body)
            for arm_idx, resolved_arm in enumerate(rewritten_arms)
            for target_cls in mro_plan.arm_override_targets(arm_idx, resolved_arm, base)
        ),
        *(
            (target_cls, rewritten_default)
            for target_cls in mro_plan.default_override_targets
        ),
    ]
    updated_args, frozen_cyclic = _forward_unimportable_consumer_globals(
        snapshot,
        source_module,
        source_line,
        function,
        receiver,
        enclosing_locals,
        captured_args,
        targets_and_bodies,
    )
    if not frozen_cyclic:
        return captured_args, rewritten_arms, rewritten_default

    stripped_arms = [
        replace(arm, body=_strip_cyclic_local_annotations(arm.body, frozen_cyclic))
        for arm in rewritten_arms
    ]
    stripped_default = _strip_cyclic_local_annotations(rewritten_default, frozen_cyclic)
    return updated_args, stripped_arms, stripped_default


def _cross_module_imports_for_body(
    snapshot: CodemodSourceSnapshot,
    source_module: ParsedModule,
    source_line: int,
    destination: ResolvedClassTarget,
    body: tuple[ast.stmt, ...],
    local_exclusions: frozenset[str],
    rationale: str,
) -> tuple[ModuleImportMutation, ...]:
    """Import free module-level names referenced by `body` into `destination.file_path`."""

    if source_module.file_path == destination.file_path:
        return ()
    bindings = snapshot.module_binding_proof
    import_graph = snapshot.module_import_graph
    scanned_module_names = frozenset(import_graph.source_files_by_module_name)
    dest_module = snapshot.parsed_module_for_source_path(destination.file_path)
    excluded = local_exclusions | _body_bound_names(body)
    imports: list[ModuleImportMutation] = []
    names = sorted(
        {
            node.id
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id not in excluded
        }
    )
    dest_end_line = (
        max(
            (
                stmt.end_lineno if stmt.end_lineno is not None else stmt.lineno
                for stmt in dest_module.module.body
            ),
            default=destination.node.lineno,
        )
        + 1
    )
    for name in names:
        reference = ast.Name(id=name, ctx=ast.Load())
        expected = bindings.reference_or_builtin_witness_at(
            source_module, reference, line=source_line
        )
        if expected is None:
            if name in builtins.__dict__:
                continue
            raise NeedsInput(
                f"free name `{name}` in {source_module.file_path} has no proved "
                f"cross-module import for {destination.file_path}",
                NeededInput.SOURCE_CHANGE,
            )
        actual = bindings.reference_or_builtin_witness_at(
            dest_module, reference, line=dest_end_line
        )
        if actual is not None:
            if actual.qualified_name != expected.qualified_name:
                raise NeedsInput(
                    f"`{name}` is `{actual.qualified_name}` in {destination.file_path}, "
                    f"not `{expected.qualified_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            continue
        dest_module_name = import_graph.module_name_for_file_path(destination.file_path)
        if (
            dest_module_name is not None
            and expected.qualified_name == f"{dest_module_name}.{name}"
            and _module_binds_top_level(dest_module.module, name)
        ):
            continue
        import_source = _import_source_for_binding(
            snapshot,
            source_module,
            destination.file_path,
            name,
            expected,
            scanned_module_names,
        )
        if import_source is None:
            raise NeedsInput(
                f"`{expected.qualified_name}` has no single scanned declaration to import",
                NeededInput.PROOF,
            )
        extra_deps = import_graph.introduced_external_roots_for_import_source(
            importing_file_path=destination.file_path,
            import_source=import_source,
        )
        if extra_deps:
            raise NeedsInput(
                f"importing `{name}` into {destination.file_path} would introduce external "
                f"dependency {', '.join(extra_deps)}",
                NeededInput.SOURCE_CHANGE,
            )
        imports.append(
            ModuleImportMutation.from_source(
                file_path=destination.file_path,
                import_source=import_source,
                rationale=rationale,
            )
        )
    return tuple(imports)


def _qualname_expr(qualname: str) -> ast.expr:
    parts = [part for part in qualname.split(".") if part]
    expr: ast.expr = ast.Name(id=parts[0], ctx=ast.Load())
    for part in parts[1:]:
        expr = ast.Attribute(value=expr, attr=part, ctx=ast.Load())
    return expr


def _has_future_annotations(module: ast.Module) -> bool:
    for stmt in module.body:
        match stmt:
            case ast.ImportFrom(module="__future__", names=aliases):
                if any(alias.name == "annotations" for alias in aliases):
                    return True
    return False


def _is_bound_before_line(module: ast.Module, name: str, line: int) -> bool:
    """Whether `name` is unconditionally bound at top-level of `module` strictly before `line`."""

    for stmt in module.body:
        if stmt.lineno >= line:
            break
        match stmt:
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if bound == name:
                        return True
            case (
                ast.ClassDef(name=decl_name)
                | ast.FunctionDef(name=decl_name)
                | ast.AsyncFunctionDef(name=decl_name)
            ) if decl_name == name:
                return True
            case ast.Assign(targets=targets):
                for target in targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        return True
            case ast.AnnAssign(target=ast.Name(id=target_name)) if target_name == name:
                return True
            case ast.TypeAlias(name=ast.Name(id=target_name)) if target_name == name:
                return True
    return False


def _module_typevar_names(module: ast.Module) -> frozenset[str]:
    """Top-level names bound to `TypeVar`, `ParamSpec`, or `TypeVarTuple`."""

    typevar_ctors = frozenset(("TypeVar", "ParamSpec", "TypeVarTuple"))
    names: set[str] = set()
    for stmt in module.body:
        target_name: str | None = None
        value: ast.expr | None = None
        match stmt:
            case ast.Assign(targets=[ast.Name(id=bound)], value=rhs):
                target_name = bound
                value = rhs
            case ast.AnnAssign(target=ast.Name(id=bound), value=rhs) if rhs is not None:
                target_name = bound
                value = rhs
        if target_name is None or not isinstance(value, ast.Call):
            continue
        match value.func:
            case ast.Name(id=ctor) | ast.Attribute(attr=ctor) if ctor in typevar_ctors:
                names.add(target_name)
    return frozenset(names)


def _contains_forward_ref_string(expr: ast.expr) -> bool:
    """Whether `expr` contains a string literal outside `Literal[...]`."""

    match expr:
        case ast.Constant(value=str()):
            return True
        case ast.Subscript(
            value=ast.Name(id="Literal") | ast.Attribute(attr="Literal")
        ):
            return False
    return any(
        _contains_forward_ref_string(child)
        for child in ast.iter_child_nodes(expr)
        if isinstance(child, ast.expr)
    )


def _function_has_yield(function: FunctionNode) -> bool:
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _external_import_source_for_name(
    module: ast.Module,
    name: str,
    scanned_module_names: frozenset[str],
) -> str | None:
    """Return an import statement for `name` from `module` when it targets a non-scanned module."""

    for stmt in module.body:
        match stmt:
            case ast.Import(names=aliases):
                for alias in aliases:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if bound != name:
                        continue
                    top_mod = alias.name.split(".", 1)[0]
                    if (
                        alias.name in scanned_module_names
                        or top_mod in scanned_module_names
                    ):
                        return None
                    if alias.asname:
                        return f"import {alias.name} as {alias.asname}"
                    return f"import {alias.name}"
            case ast.ImportFrom(module=mod_name, names=aliases, level=0) if (
                mod_name is not None and mod_name != "__future__"
            ):
                for alias in aliases:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    if bound != name:
                        continue
                    top_mod = mod_name.split(".", 1)[0]
                    if (
                        mod_name in scanned_module_names
                        or top_mod in scanned_module_names
                    ):
                        return None
                    if alias.asname:
                        return f"from {mod_name} import {alias.name} as {alias.asname}"
                    return f"from {mod_name} import {alias.name}"
    return None


def _parameter_annotation_in_scope(
    function: FunctionNode,
    enclosing_functions: tuple[FunctionNode, ...],
    name: str,
) -> ast.expr | None:
    """Find the declared annotation for parameter or annotated local `name` in lexical scope."""

    for fn in (function, *reversed(enclosing_functions)):
        for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
            if arg.arg == name:
                return arg.annotation
        if any(
            (
                variadic_parameter.arg == name
                for variadic_parameter in variadic_parameters(fn.args)
            )
        ):
            return None
        ann_candidates: list[ast.expr] = []
        assigned_without_ann = False
        for _container, _idx, stmt, _in_loop in _statement_list_children(fn.body):
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=target_name), annotation=ann) if (
                    target_name == name
                ):
                    ann_candidates.append(ann)
                case ast.Assign(targets=targets):
                    for target in targets:
                        if any(
                            isinstance(node, ast.Name) and node.id == name
                            for node in ast.walk(target)
                        ):
                            assigned_without_ann = True
        if ann_candidates:
            dumps = {ast.dump(ann) for ann in ann_candidates}
            return ann_candidates[0] if len(dumps) == 1 else None
        if assigned_without_ann:
            return None
    return None


@dataclass(frozen=True)
class ResolvedMethodAnnotations:
    """Sound parameter and return annotations resolved across every destination class."""

    param_annotations: tuple[tuple[str, ast.expr], ...] = ()
    return_annotation: ast.expr | None = None
    import_edits: tuple[ModuleImportMutation, ...] = ()

    @property
    def param_map(self) -> dict[str, ast.expr]:
        return dict(self.param_annotations)

    def annotation_nodes(self) -> tuple[ast.expr, ...]:
        nodes = [ann for _name, ann in self.param_annotations]
        if self.return_annotation is not None:
            nodes.append(self.return_annotation)
        return tuple(nodes)

    @classmethod
    def for_push(
        cls,
        snapshot: CodemodSourceSnapshot,
        source_module: ParsedModule,
        source_line: int,
        enclosure: FunctionEnclosure,
        function: FunctionNode,
        outer_receiver_aliases: tuple[OuterReceiverAlias, ...],
        captured_args: tuple[CapturedArgument, ...],
        destinations: Sequence[ResolvedClassTarget],
        *,
        propagates_function_return_type: bool,
        is_void_method: bool,
        constant_bool_return: bool = False,
        insertion_line: int | None = None,
        rationale: str,
    ) -> ResolvedMethodAnnotations:
        bindings = snapshot.module_binding_proof
        import_graph = snapshot.module_import_graph
        scanned_module_names = frozenset(import_graph.source_files_by_module_name)
        enclosing_chain = enclosure.enclosing_function_chain()
        forbidden_names = (
            frozenset(tp.name for tp in getattr(function, "type_params", ()))
            | enclosure.enclosing_type_param_names()
            | _module_typevar_names(source_module.module)
        )

        def resolve_expr(
            expr: ast.expr,
        ) -> tuple[ast.expr, dict[tuple[str, str], ModuleImportMutation]] | None:
            if _contains_forward_ref_string(expr):
                return None
            names = sorted(
                {
                    node.id
                    for node in ast.walk(expr)
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                }
            )
            if any(name in forbidden_names for name in names):
                return None
            needed_imports: dict[tuple[str, str], ModuleImportMutation] = {}
            for name in names:
                reference = ast.Name(id=name, ctx=ast.Load())
                expected = bindings.reference_or_builtin_witness_at(
                    source_module, reference, line=source_line
                )
                if expected is None:
                    if name in builtins.__dict__:
                        continue
                    return None
                if expected.qualified_name in ("typing.Self", "typing_extensions.Self"):
                    return None
                if not destinations and insertion_line is not None:
                    eager_unresolved = (
                        not _has_future_annotations(source_module.module)
                        and name not in builtins.__dict__
                        and not _is_bound_before_line(
                            source_module.module, name, insertion_line
                        )
                    )
                    if eager_unresolved:
                        return None
                for dest in destinations:
                    dest_module = snapshot.parsed_module_for_source_path(dest.file_path)
                    future_ann = _has_future_annotations(dest_module.module)
                    lookup_line = (
                        dest_module.module.body[-1].end_lineno
                        or dest_module.module.body[-1].lineno
                        if future_ann and dest_module.module.body
                        else dest.node.lineno
                    )
                    actual = bindings.reference_or_builtin_witness_at(
                        dest_module, reference, line=lookup_line
                    )
                    if actual is not None:
                        if actual.qualified_name != expected.qualified_name:
                            return None
                        if not future_ann and name not in builtins.__dict__:
                            if not _is_bound_before_line(
                                dest_module.module, name, dest.node.lineno
                            ):
                                return None
                        continue
                    if dest.file_path == source_module.file_path:
                        return None
                    try:
                        import_source = _import_source_for_binding(
                            snapshot,
                            source_module,
                            dest.file_path,
                            name,
                            expected,
                            scanned_module_names,
                        )
                    except ValueError:
                        return None
                    if import_source is None:
                        return None
                    if snapshot.module_import_graph.introduced_external_roots_for_import_source(
                        importing_file_path=dest.file_path,
                        import_source=import_source,
                    ):
                        return None
                    key = (dest.file_path, import_source)
                    if key not in needed_imports:
                        needed_imports[key] = ModuleImportMutation.from_source(
                            file_path=dest.file_path,
                            import_source=import_source,
                            rationale=rationale,
                        )
            return expr, needed_imports

        all_imports: dict[tuple[str, str], ModuleImportMutation] = {}
        alias_by_param = {
            item.param_name: item.source_name for item in outer_receiver_aliases
        }
        resolved_params: list[tuple[str, ast.expr]] = []
        for arg in captured_args:
            outer_source = alias_by_param.get(arg.param_name)
            if outer_source is not None:
                candidate = _parameter_annotation_in_scope(
                    function, enclosing_chain, outer_source
                )
                if candidate is None:
                    candidate = enclosure.enclosing_receiver_annotation(
                        function, outer_source
                    )
            else:
                candidate = _parameter_annotation_in_scope(
                    function, enclosing_chain, arg.call_expr
                )
            if candidate is None:
                continue
            resolved = resolve_expr(candidate)
            if resolved is None:
                continue
            ann, imports = resolved
            resolved_params.append((arg.param_name, ann))
            for key, mut in imports.items():
                all_imports.setdefault(key, mut)

        return_candidate: ast.expr | None = None
        if is_void_method:
            return_candidate = ast.Constant(value=None)
        elif (
            propagates_function_return_type
            and function.returns is not None
            and not _function_has_yield(function)
        ):
            return_candidate = function.returns
        elif constant_bool_return:
            return_candidate = ast.Name(id="bool", ctx=ast.Load())

        resolved_return: ast.expr | None = None
        if return_candidate is not None:
            resolved = resolve_expr(return_candidate)
            if resolved is not None:
                resolved_return, imports = resolved
                for key, mut in imports.items():
                    all_imports.setdefault(key, mut)

        return cls(
            param_annotations=tuple(resolved_params),
            return_annotation=resolved_return,
            import_edits=tuple(all_imports.values()),
        )


def _function_signature_param_names(args: ast.arguments) -> tuple[str, ...]:
    """Every parameter name declared on `args` (excluding the first receiver param)."""

    positional = (*args.posonlyargs, *args.args)
    names: list[str] = [arg.arg for arg in positional[1:]]
    for var in variadic_parameters(args):
        names.append(var.arg)
    for kw in args.kwonlyargs:
        names.append(kw.arg)
    return tuple(names)


def _function_signature_default_exprs(args: ast.arguments) -> tuple[ast.expr, ...]:
    return (
        *args.defaults,
        *(d for d in args.kw_defaults if isinstance(d, ast.expr)),
    )


def _forward_call_arguments(
    args: ast.arguments,
) -> tuple[list[ast.expr], list[ast.keyword]]:
    """Build call `(args, keywords)` forwarding every non-receiver parameter of `args`."""

    positional = (*args.posonlyargs, *args.args)
    call_args: list[ast.expr] = [
        ast.Name(id=arg.arg, ctx=ast.Load()) for arg in positional[1:]
    ]
    for vararg in vararg_parameters(args):
        call_args.append(
            ast.Starred(
                value=ast.Name(id=vararg.arg, ctx=ast.Load()), ctx=ast.Load()
            )
        )
    call_keywords: list[ast.keyword] = [
        ast.keyword(arg=kw.arg, value=ast.Name(id=kw.arg, ctx=ast.Load()))
        for kw in args.kwonlyargs
    ]
    for kwarg in kwarg_parameters(args):
        call_keywords.append(
            ast.keyword(arg=None, value=ast.Name(id=kwarg.arg, ctx=ast.Load()))
        )
    return call_args, call_keywords


def _render_method_with_signature(
    decorators: Sequence[str],
    receiver: str,
    method_name: str,
    fn_args: ast.arguments,
    body: tuple[ast.stmt, ...],
    *,
    is_async: bool,
    param_annotations: Mapping[str, ast.expr] = {},
    return_annotation: ast.expr | None = None,
) -> str:
    """Render an override method preserving `fn_args` (defaults, kwonly, *args, **kwargs)."""

    cloned = copy.deepcopy(fn_args)
    positional = (*cloned.posonlyargs, *cloned.args)
    if positional:
        positional[0].arg = receiver
        positional[0].annotation = None
    for arg in (*positional[1:], *cloned.kwonlyargs):
        arg.annotation = param_annotations.get(arg.arg)
    for variadic in variadic_parameters(cloned):
        variadic.annotation = param_annotations.get(variadic.arg)
    fn_cls: type[ast.FunctionDef] | type[ast.AsyncFunctionDef] = (
        ast.AsyncFunctionDef if is_async else ast.FunctionDef
    )
    fn_node = fn_cls(
        name=method_name,
        args=cloned,
        body=[copy.deepcopy(stmt) for stmt in body],
        decorator_list=[],
        returns=copy.deepcopy(return_annotation) if return_annotation is not None else None,
        type_params=[],
    )
    rendered = ast.unparse(ast.fix_missing_locations(fn_node))
    if not decorators:
        return rendered
    return "\n".join((*decorators, rendered))


def _render_method(
    kind: DispatchKind,
    method_name: str,
    params: tuple[str, ...],
    body: tuple[ast.stmt, ...],
    *,
    is_async: bool,
    docstring: str | None = None,
    param_annotations: Mapping[str, ast.expr] = {},
    return_annotation: ast.expr | None = None,
) -> str:
    prefix = "async def" if is_async else "def"
    rendered_params = [kind.receiver]
    for name in params:
        ann = param_annotations.get(name)
        rendered_params.append(
            name if ann is None else f"{name}: {ast.unparse(ann)}"
        )
    sig_params = ", ".join(rendered_params)
    ret_suffix = (
        "" if return_annotation is None else f" -> {ast.unparse(return_annotation)}"
    )
    lines: list[str] = [
        *kind.decorators,
        f"{prefix} {method_name}({sig_params}){ret_suffix}:",
    ]
    if docstring:
        lines.append(f'    """{docstring}"""')
    for stmt in body:
        for raw_line in ast.unparse(ast.fix_missing_locations(stmt)).splitlines():
            lines.append(f"    {raw_line}" if raw_line else "")
    return "\n".join(lines)


def _class_append_span(
    geometry: SourceTextGeometry, node: ast.ClassDef, member_source: str
) -> tuple[int, int, str]:
    """Append `member_source` onto `node`, replacing a bare `pass` body cleanly."""

    last = node.body[-1]
    indent = " " * last.col_offset
    if len(node.body) == 1 and isinstance(last, ast.Pass):
        start, end = geometry.required_node_offsets(last)
        rendered = "\n".join(
            f"{indent}{line}" if idx > 0 and line else line
            for idx, line in enumerate(member_source.splitlines())
        )
        return start, end, rendered
    if (
        len(node.body) == 2
        and _is_docstring_stmt(node.body[0])
        and isinstance(last, ast.Pass)
    ):
        start, end = geometry.required_node_offsets(last)
        rendered = "\n".join(
            f"{indent}{line}" if idx > 0 and line else line
            for idx, line in enumerate(member_source.splitlines())
        )
        return start, end, rendered
    _start, end = geometry.required_node_offsets(last)
    text = "".join(
        f"\n{indent}{line}" if line else "\n"
        for line in ("", *member_source.splitlines())
    )
    return end, end, text


def _class_append_edits(
    file_path: str,
    geometry: SourceTextGeometry,
    node: ast.ClassDef,
    member_source: str,
    *,
    member_names: tuple[str, ...],
    rationale: str,
) -> tuple[PhysicalSourceEdit, ...]:
    """Emit commutative class-member insertion edits for appending `member_source` onto `node`."""

    last = node.body[-1]
    _start, end = geometry.required_node_offsets(last)
    last_end_line = geometry.line_number_for_offset(max(0, end - 1))
    logical_lines = geometry.logical_lines
    if (
        last.lineno == node.lineno
        or last_end_line < 1
        or last_end_line > len(logical_lines)
        or not logical_lines[last_end_line - 1].endswith("\n")
    ):
        start, stop, text = _class_append_span(geometry, node, member_source)
        return (
            geometry.nominal_edit(
                file_path=file_path,
                replacements=(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start,
                        end_offset=stop,
                        replacement_source=text,
                    ),
                ),
                rationale=rationale,
            ),
        )

    indent = " " * last.col_offset
    body_lines = tuple(
        f"{indent}{line}\n" if line else "\n"
        for line in member_source.splitlines()
    )
    is_placeholder_pass = isinstance(last, ast.Pass) and (
        len(node.body) == 1
        or (len(node.body) == 2 and _is_docstring_stmt(node.body[0]))
    )
    if is_placeholder_pass:
        pass_line = last.lineno
        return (
            SourceSpanDeletion(
                file_path=file_path,
                span=SourceLineSpan(pass_line, pass_line),
                rationale=rationale,
            ),
            SourceInsertion(
                file_path=file_path,
                insertion_line=pass_line + 1,
                inserted_lines=body_lines,
                leading_boundary=SourceInsertionBoundary.ONE_BLANK_LINE,
                layer=SourceInsertionLayer.CLASS_MEMBER,
                declared_member_names=member_names,
                rationale=rationale,
            ),
        )
    return (
        SourceInsertion(
            file_path=file_path,
            insertion_line=last_end_line + 1,
            inserted_lines=("\n", *body_lines),
            leading_boundary=SourceInsertionBoundary.ONE_BLANK_LINE,
            layer=SourceInsertionLayer.CLASS_MEMBER,
            declared_member_names=member_names,
            rationale=rationale,
        ),
    )


@dataclass(frozen=True)
class ResolvedTargetArm:
    """One arm resolved to its scanned target classes and rewritten method body."""

    targets: tuple[ResolvedClassTarget, ...]
    symbols: tuple[str, ...]
    body: tuple[ast.stmt, ...]
    exact: bool


class TargetBaseSelection(ABC):
    """How the base class receiving the pushed dispatch method is chosen."""

    def preferred_tested_names(
        self, snapshot: CodemodSourceSnapshot
    ) -> frozenset[str]:
        del snapshot
        return frozenset()

    @abstractmethod
    def resolver_class(self, snapshot: CodemodSourceSnapshot) -> ResolvedClassTarget:
        raise NotImplementedError

    @abstractmethod
    def select_base(
        self,
        snapshot: CodemodSourceSnapshot,
        subject_roots: tuple[tuple[str, ...], ...],
        arms: Sequence[TypeTestArm],
        resolved_arm_symbols: Sequence[tuple[str, ...]],
        spelled_subject: str,
    ) -> tuple[ResolvedClassTarget, str]:
        raise NotImplementedError


@dataclass(frozen=True)
class ExplicitBaseSelection(TargetBaseSelection):
    """Base class explicitly named on `PushTypeTestDispatchOperation`."""

    target: SourceRewriteTarget

    def preferred_tested_names(
        self, snapshot: CodemodSourceSnapshot
    ) -> frozenset[str]:
        try:
            resolved = self.resolver_class(snapshot)
            symbol = resolved.required_symbol(snapshot)
        except ValueError:
            return frozenset()
        index = snapshot.required_class_family_index
        family = (symbol, *index.descendant_symbols(symbol))
        related = (
            *family,
            *(
                ancestor
                for member in family
                for ancestor in index.ancestor_symbols(member)
            ),
        )
        return frozenset(item.rsplit(".", 1)[-1] for item in related)

    def resolver_class(self, snapshot: CodemodSourceSnapshot) -> ResolvedClassTarget:
        return ResolvedClassTarget.from_rewrite_target(snapshot, self.target)

    def select_base(
        self,
        snapshot: CodemodSourceSnapshot,
        subject_roots: tuple[tuple[str, ...], ...],
        arms: Sequence[TypeTestArm],
        resolved_arm_symbols: Sequence[tuple[str, ...]],
        spelled_subject: str,
    ) -> tuple[ResolvedClassTarget, str]:
        del subject_roots, arms, resolved_arm_symbols, spelled_subject
        resolved = self.resolver_class(snapshot)
        return resolved, resolved.required_symbol(snapshot)


@dataclass(frozen=True)
class SharedAncestorBaseSelection(TargetBaseSelection):
    """Nearest scanned ancestor shared by the subject's family and every tested class,
    or the unique default base of a closed scanned union whose other branches are
    completely covered by the tested arms."""

    def resolver_class(self, snapshot: CodemodSourceSnapshot) -> ResolvedClassTarget:
        classes_by_symbol = snapshot.required_class_family_index.classes_by_symbol
        first_symbol = next(iter(classes_by_symbol), None)
        if first_symbol is None:
            raise NeedsInput("scan has no declared classes", NeededInput.SOURCE_CHANGE)
        decl = classes_by_symbol[first_symbol]
        return ResolvedClassTarget.from_rewrite_target(
            snapshot,
            SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname),
        )

    def select_base(
        self,
        snapshot: CodemodSourceSnapshot,
        subject_roots: tuple[tuple[str, ...], ...],
        arms: Sequence[TypeTestArm],
        resolved_arm_symbols: Sequence[tuple[str, ...]],
        spelled_subject: str,
    ) -> tuple[ResolvedClassTarget, str]:
        tested_symbols = tuple(
            symbol for arm_syms in resolved_arm_symbols for symbol in arm_syms
        )
        shared_base = _nearest_shared_ancestor(
            snapshot, (*subject_roots, *((symbol,) for symbol in tested_symbols))
        )
        if shared_base is None:
            # Multiple-inheritance mixin dispatch: subject belongs to a scanned base and
            # each tested class is a scanned mixin composed into subclasses of that base.
            # `_require_dispatch_mro_safe` proves C3 MRO dispatch equivalence for every member.
            subject_base = _nearest_shared_ancestor(snapshot, subject_roots)
            if subject_base is not None:
                index = snapshot.required_class_family_index
                family = frozenset(
                    (subject_base, *index.descendant_symbols(subject_base))
                )
                if tested_symbols and all(
                    any(
                        tested in (member, *index.ancestor_symbols(member))
                        for member in family
                    )
                    for tested in tested_symbols
                ):
                    shared_base = subject_base
        if shared_base is None and len(subject_roots) >= 2 and tested_symbols:
            # Closed multi-root scanned union dispatch: when every branch outside the
            # default arm is completely covered by tested arms and all uncovered
            # branches share one scanned base class, place the default method on that
            # base and each tested arm on its tested class (zero duplicated defaults).
            index = snapshot.required_class_family_index
            branch_families = [
                frozenset.intersection(
                    *(
                        frozenset((symbol, *index.descendant_symbols(symbol)))
                        for symbol in branch
                    )
                )
                for branch in subject_roots
            ]
            subject_family = frozenset().union(*branch_families)
            if all(
                any(
                    tested in (member, *index.ancestor_symbols(member))
                    for member in subject_family
                )
                for tested in tested_symbols
            ):
                uncovered_roots = [
                    branch
                    for branch, members in zip(
                        subject_roots, branch_families, strict=True
                    )
                    if not all(
                        any(
                            member in arm_syms
                            if arm.exact
                            else any(
                                tested in (member, *index.ancestor_symbols(member))
                                for tested in arm_syms
                            )
                            for arm, arm_syms in zip(
                                arms, resolved_arm_symbols, strict=True
                            )
                        )
                        for member in members
                    )
                ]
                if uncovered_roots:
                    shared_base = _nearest_shared_ancestor(snapshot, uncovered_roots)
        if shared_base is None:
            raise NeedsInput(
                f"`{spelled_subject}` and its tested classes share no scanned base class",
                NeededInput.SOURCE_CHANGE,
            )
        decl = snapshot.required_class_family_index.classes_by_symbol[shared_base]
        return (
            ResolvedClassTarget.from_rewrite_target(
                snapshot,
                SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname),
            ),
            shared_base,
        )


@dataclass(frozen=True)
class BaseReorderPlan:
    """One minimal conflicting class whose direct base list reorders cleanly with zero lookup change."""

    target: ResolvedClassTarget
    symbol: str
    new_base_order: tuple[int, ...]


@dataclass(frozen=True)
class PrecedenceOverridePlan:
    """One minimal conflicting class resolving MI lookup precedence via `super(<winner>, self/cls)`."""

    target: ResolvedClassTarget
    symbol: str
    winner_target: ResolvedClassTarget
    winner_symbol: str
    expected_arm: int
    import_source: str | None = None

    def import_mutations(self, rationale: str) -> tuple[ModuleImportMutation, ...]:
        if self.import_source is None:
            return ()
        return (
            ModuleImportMutation.from_source(
                file_path=self.target.file_path,
                import_source=self.import_source,
                rationale=rationale,
            ),
        )


@dataclass(frozen=True)
class _MroDispatchPlan:
    super_safe_arms: frozenset[int] = frozenset()
    base_reorders: tuple[BaseReorderPlan, ...] = ()
    precedence_overrides: tuple[PrecedenceOverridePlan, ...] = ()
    exact_base_arm_idx: int | None = None
    default_override_targets: tuple[ResolvedClassTarget, ...] = ()

    def base_body_for(
        self,
        arms: Sequence[ResolvedTargetArm],
        default_body: tuple[ast.stmt, ...],
    ) -> tuple[ast.stmt, ...]:
        if self.exact_base_arm_idx is not None:
            return arms[self.exact_base_arm_idx].body
        return default_body

    def arm_override_targets(
        self,
        arm_idx: int,
        arm: ResolvedTargetArm,
        base: ResolvedClassTarget,
    ) -> tuple[ResolvedClassTarget, ...]:
        if arm_idx != self.exact_base_arm_idx:
            return arm.targets
        return tuple(target_cls for target_cls in arm.targets if target_cls != base)


def _has_nonempty_slots(
    snapshot: CodemodSourceSnapshot, decl: CompactIndexedClass
) -> bool:
    if "__slots__" not in decl.member_binding_names:
        return False
    if decl.file_path not in snapshot.sources_by_file_path:
        return True
    target = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname)
    )
    for stmt in target.node.body:
        value: ast.expr | None = None
        match stmt:
            case ast.Assign(targets=targets, value=rhs) if any(
                isinstance(t, ast.Name) and t.id == "__slots__" for t in targets
            ):
                value = rhs
            case ast.AnnAssign(target=ast.Name(id="__slots__"), value=rhs):
                value = rhs
        if value is None:
            continue
        if isinstance(value, (ast.Tuple, ast.List)) and not value.elts:
            continue
        return True
    return False


def _has_annotated_instance_fields(
    snapshot: CodemodSourceSnapshot, decl: CompactIndexedClass
) -> bool:
    if decl.file_path not in snapshot.sources_by_file_path:
        return True
    target = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname)
    )
    for stmt in target.node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(), annotation=ann):
                match ann:
                    case ast.Subscript(
                        value=ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar")
                    ):
                        continue
                    case ast.Name(id="ClassVar") | ast.Attribute(attr="ClassVar"):
                        continue
                return True
    return False


def _super_precedence_statement(
    winner_name: str,
    receiver: str,
    method_name: str,
    param_names: Sequence[str],
    *,
    is_async: bool,
    is_void: bool,
) -> ast.stmt:
    call: ast.expr = ast.Call(
        func=ast.Attribute(
            value=ast.Call(
                func=ast.Name(id="super", ctx=ast.Load()),
                args=[
                    ast.Name(id=winner_name, ctx=ast.Load()),
                    ast.Name(id=receiver, ctx=ast.Load()),
                ],
                keywords=[],
            ),
            attr=method_name,
            ctx=ast.Load(),
        ),
        args=[ast.Name(id=name, ctx=ast.Load()) for name in param_names],
        keywords=[],
    )
    if is_async:
        call = ast.Await(value=call)
    return ast.Expr(value=call) if is_void else ast.Return(value=call)


class _AlphaRenameParameters(_LocalScopeNodeTransformer):
    """Alpha-rename free parameter references without entering nested scopes."""

    def __init__(self, rename_map: dict[str, str]) -> None:
        self.rename_map = rename_map

    def visit_Name(self, node: ast.Name) -> ast.AST:
        mapped = self.rename_map.get(node.id)
        if mapped is None:
            return node
        return ast.copy_location(ast.Name(id=mapped, ctx=node.ctx), node)

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        return node


def _statements_without_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if (
        len(body) > 1
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return tuple(body[1:])
    return tuple(body)


def _body_shadows_parameter(body: Sequence[ast.stmt], param_names: frozenset[str]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.comprehension):
                for target_node in ast.walk(node.target):
                    if isinstance(target_node, ast.Name) and target_node.id in param_names:
                        return True
    return False


def _normalized_body_dumps(
    body: Sequence[ast.stmt], param_names: Sequence[str]
) -> tuple[str, ...] | None:
    stripped = _statements_without_docstring(body)
    if _body_shadows_parameter(stripped, frozenset(param_names)):
        return None
    rename_map = {name: f"__p{index}" for index, name in enumerate(param_names)}
    transformer = _AlphaRenameParameters(rename_map)
    return tuple(
        ast.dump(transformer.visit(copy.deepcopy(stmt)), include_attributes=False)
        for stmt in stripped
    )


def _free_module_bindings_match(
    snapshot: CodemodSourceSnapshot,
    source_module: ParsedModule,
    source_line: int,
    dest_module: ParsedModule,
    dest_line: int,
    expected_body: tuple[ast.stmt, ...],
    local_exclusions: frozenset[str],
) -> bool:
    """Whether every free module-level name in `expected_body` resolves identically in `dest_module`."""

    if source_module.file_path == dest_module.file_path:
        return True
    bindings = snapshot.module_binding_proof
    excluded = local_exclusions | _body_bound_names(expected_body)
    names = {
        node.id
        for stmt in expected_body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id not in excluded
    }
    for name in names:
        reference = ast.Name(id=name, ctx=ast.Load())
        expected = bindings.reference_or_builtin_witness_at(
            source_module, reference, line=source_line
        )
        if expected is None:
            if name in builtins.__dict__:
                actual = bindings.reference_or_builtin_witness_at(
                    dest_module, reference, line=dest_line
                )
                if actual is not None and not actual.qualified_name.startswith("builtins."):
                    return False
                continue
            return False
        actual = bindings.reference_or_builtin_witness_at(
            dest_module, reference, line=dest_line
        )
        if actual is None or actual.qualified_name != expected.qualified_name:
            return False
    return True


def _class_method_def(
    snapshot: CodemodSourceSnapshot,
    decl: CompactIndexedClass,
    method_name: str,
) -> tuple[ParsedModule, FunctionNode] | None:
    if decl.file_path not in snapshot.sources_by_file_path:
        return None
    target = ResolvedClassTarget.from_rewrite_target(
        snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname)
    )
    matches = [
        stmt
        for stmt in target.node.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        and stmt.name == method_name
    ]
    if len(matches) != 1:
        return None
    return snapshot.parsed_module_for_source_path(decl.file_path), matches[0]


def _matching_existing_dispatch_methods(
    snapshot: CodemodSourceSnapshot,
    source_module: ParsedModule,
    test_line: int,
    subject_family: frozenset[str],
    base: ResolvedClassTarget,
    base_symbol: str,
    checked_arms: tuple[TypeTestArm, ...],
    checked_arm_symbols: list[tuple[str, ...]],
    kind: DispatchKind,
    rewritten_default: tuple[ast.stmt, ...],
    rewritten_arm_bodies: Sequence[tuple[ast.stmt, ...]],
    captured_args: tuple[CapturedArgument, ...],
    is_async: bool,
    site_is_yielding: bool = False,
) -> tuple[str, ...]:
    """Find non-dunder methods already declared on `base` whose family-wide C3 dispatch
    matches the exact generated bodies for every member of `subject_family`."""

    receiver = kind.receiver
    param_names = tuple(arg.param_name for arg in captured_args)
    generated_params = (receiver, *param_names)
    local_exclusions = frozenset(generated_params)
    default_dumps = _normalized_body_dumps(rewritten_default, generated_params)
    if default_dumps is None:
        return ()

    arm_full_bodies: list[tuple[ast.stmt, ...]] = []
    arm_full_dumps: list[tuple[str, ...] | None] = []
    for arm, body in zip(checked_arms, rewritten_arm_bodies, strict=True):
        full_body = (*body, *rewritten_default) if arm.falls_through_to_default else body
        arm_full_bodies.append(full_body)
        arm_full_dumps.append(_normalized_body_dumps(full_body, generated_params))
    if any(dumps is None for dumps in arm_full_dumps):
        return ()

    candidate_names: list[str] = []
    for stmt in base.node.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if stmt.name.startswith("__") and stmt.name.endswith("__"):
            continue
        if isinstance(stmt, ast.AsyncFunctionDef) != is_async:
            continue
        if not kind.matches_method_decorators(stmt.decorator_list):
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
        candidate_names.append(stmt.name)
    if not candidate_names:
        return ()

    compact_index = snapshot.compact_class_index
    authority = compact_index.declared_mro_authority
    family_mros: list[tuple[str, tuple[CompactIndexedClass, ...], int | None]] = []
    for symbol in sorted(subject_family):
        mro = authority.resolve(symbol).mro_type
        if mro is None:
            return ()
        order = tuple(decl.symbol for decl in mro.declarations)
        expected_arm: int | None = None
        for arm_idx, (arm, arm_syms) in enumerate(
            zip(checked_arms, checked_arm_symbols, strict=True)
        ):
            matched = (
                symbol in arm_syms
                if arm.exact
                else any(tested in order for tested in arm_syms)
            )
            if matched:
                expected_arm = arm_idx
                break
        family_mros.append((symbol, mro.declarations, expected_arm))

    method_cache: dict[tuple[str, str], tuple[ParsedModule, FunctionNode] | None] = {}
    matched_names: list[str] = []
    for cand in candidate_names:
        ok = True
        for _symbol, declarations, expected_arm in family_mros:
            winner_idx: int | None = None
            for idx, decl in enumerate(declarations):
                if cand in decl.member_binding_names:
                    winner_idx = idx
                    break
            if winner_idx is None:
                ok = False
                break
            winner_decl = declarations[winner_idx]
            cache_key = (winner_decl.symbol, cand)
            if cache_key not in method_cache:
                method_cache[cache_key] = _class_method_def(snapshot, winner_decl, cand)
            located = method_cache[cache_key]
            if located is None:
                ok = False
                break
            dest_module, existing_fn = located
            if isinstance(existing_fn, ast.AsyncFunctionDef) != is_async:
                ok = False
                break
            if not kind.matches_method_decorators(existing_fn.decorator_list):
                ok = False
                break
            args = existing_fn.args
            if (
                args.posonlyargs
                or args.kwonlyargs
                or variadic_parameters(args)
                or args.defaults
                or len(args.args) != len(generated_params)
            ):
                ok = False
                break
            existing_dumps = _normalized_body_dumps(
                existing_fn.body, tuple(arg.arg for arg in args.args)
            )
            if existing_dumps is None:
                ok = False
                break
            if expected_arm is None:
                expected_body = rewritten_default
                expected_options = (default_dumps,)
            else:
                expected_body = arm_full_bodies[expected_arm]
                arm_dump = arm_full_dumps[expected_arm]
                assert arm_dump is not None
                if checked_arms[expected_arm].falls_through_to_default:
                    next_decl_sym: str | None = None
                    for later in declarations[winner_idx + 1 :]:
                        if cand in later.member_binding_names:
                            next_decl_sym = later.symbol
                            break
                    if next_decl_sym == base_symbol:
                        super_body = (
                            *rewritten_arm_bodies[expected_arm],
                            _super_fallback_return(
                                cand,
                                param_names,
                                is_async=is_async,
                                is_yielding=site_is_yielding,
                            ),
                        )
                        super_dump = _normalized_body_dumps(super_body, generated_params)
                        expected_options = (
                            (arm_dump, super_dump)
                            if super_dump is not None
                            else (arm_dump,)
                        )
                    else:
                        expected_options = (arm_dump,)
                else:
                    expected_options = (arm_dump,)
            if existing_dumps not in expected_options:
                ok = False
                break
            if not _free_module_bindings_match(
                snapshot,
                source_module,
                test_line,
                dest_module,
                existing_fn.lineno,
                expected_body,
                local_exclusions,
            ):
                ok = False
                break
        if ok:
            matched_names.append(cand)
    return tuple(matched_names)


@dataclass(frozen=True)
class DispatchMethodTarget(ABC):
    """Whether a type-test push adds a new polymorphic method family or reuses an exact existing one."""

    method_name: str

    @property
    def docstring(self) -> str | None:
        return None

    def consumer_replacement(
        self, proof: TypeTestDispatchProof, line_indent: str
    ) -> str:
        call_args = ", ".join(arg.call_expr for arg in proof.captured_args)
        call = _format_receiver_call(proof.site.subject, self.method_name, call_args)
        if proof.is_async:
            call = f"await {call}"
        return proof.site.render_call_replacement(call, line_indent)

    @abstractmethod
    def member_and_import_edits(
        self,
        proof: TypeTestDispatchProof,
        snapshot: CodemodSourceSnapshot,
        geometry: object,
        param_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        """Return `(extra_edits, retained_names_in_source)` beyond the consumer call replacement."""
        raise NotImplementedError

    @abstractmethod
    def rationale(self, proof: TypeTestDispatchProof) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class ExistingDispatchMethod(DispatchMethodTarget):
    """Reuse an already-declared polymorphic method family whose C3 dispatch matches identically."""

    def member_and_import_edits(
        self,
        proof: TypeTestDispatchProof,
        snapshot: CodemodSourceSnapshot,
        geometry: object,
        param_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        del proof, snapshot, geometry, param_names, rationale
        return (), frozenset()

    def rationale(self, proof: TypeTestDispatchProof) -> str:
        return (
            f"Reuses existing `{proof.base.qualname}.{self.method_name}` for the "
            f"type test in `{proof.function.name}`."
        )


@dataclass(frozen=True)
class NewDispatchMethod(DispatchMethodTarget):
    """Append a newly factored polymorphic method onto the base and tested classes."""

    _docstring: str | None = None

    @property
    def docstring(self) -> str | None:
        return self._docstring

    def member_and_import_edits(
        self,
        proof: TypeTestDispatchProof,
        snapshot: CodemodSourceSnapshot,
        geometry: object,
        param_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        parsed_source = snapshot.parsed_module_for_source_path(proof.source_path)
        all_destinations = (
            proof.base,
            *(
                target_cls
                for arm_idx, arm in enumerate(proof.arms)
                for target_cls in proof.mro_plan.arm_override_targets(
                    arm_idx, arm, proof.base
                )
            ),
            *proof.mro_plan.default_override_targets,
            *(po.target for po in proof.mro_plan.precedence_overrides),
        )
        method_annotations = ResolvedMethodAnnotations.for_push(
            snapshot,
            parsed_source,
            proof.test_line,
            proof.enclosure,
            proof.function,
            proof.outer_receiver_aliases,
            proof.captured_args,
            all_destinations,
            propagates_function_return_type=proof.site.propagates_function_return_type,
            is_void_method=proof.site.is_void_method,
            constant_bool_return=proof.site.returns_constant_bool,
            rationale=rationale,
        )
        param_annotations = method_annotations.param_map
        base_body = proof.mro_plan.base_body_for(proof.arms, proof.default_body)
        base_method = _render_method(
            proof.site.kind,
            self.method_name,
            param_names,
            base_body,
            is_async=proof.is_async,
            docstring=self._docstring,
            param_annotations=param_annotations,
            return_annotation=method_annotations.return_annotation,
        )
        member_edits: list[NominalSourceEdit] = [
            *_class_append_edits(
                proof.base.file_path,
                geometry(proof.base.file_path),  # type: ignore[operator]
                proof.base.node,
                base_method,
                member_names=(self.method_name,),
                rationale=rationale,
            )
        ]
        for arm_idx, resolved_arm in enumerate(proof.arms):
            arm_targets = proof.mro_plan.arm_override_targets(
                arm_idx, resolved_arm, proof.base
            )
            if not arm_targets:
                continue
            arm_method = _render_method(
                proof.site.kind,
                self.method_name,
                param_names,
                resolved_arm.body,
                is_async=proof.is_async,
                param_annotations=param_annotations,
                return_annotation=method_annotations.return_annotation,
            )
            for target_cls in arm_targets:
                member_edits.extend(
                    _class_append_edits(
                        target_cls.file_path,
                        geometry(target_cls.file_path),  # type: ignore[operator]
                        target_cls.node,
                        arm_method,
                        member_names=(self.method_name,),
                        rationale=rationale,
                    )
                )
        if proof.mro_plan.default_override_targets:
            default_override_method = _render_method(
                proof.site.kind,
                self.method_name,
                param_names,
                proof.default_body,
                is_async=proof.is_async,
                param_annotations=param_annotations,
                return_annotation=method_annotations.return_annotation,
            )
            for target_cls in proof.mro_plan.default_override_targets:
                member_edits.extend(
                    _class_append_edits(
                        target_cls.file_path,
                        geometry(target_cls.file_path),  # type: ignore[operator]
                        target_cls.node,
                        default_override_method,
                        member_names=(self.method_name,),
                        rationale=rationale,
                    )
                )
        for reorder in proof.mro_plan.base_reorders:
            header = ClassHeaderSpanSourceAuthority(
                node=reorder.target.node,
                source=snapshot.sources_by_file_path[reorder.target.file_path],
            )
            reordered_items = tuple(
                header.base_items[i] for i in reorder.new_base_order
            )
            member_edits.extend(
                header.source_edits(
                    header.with_base_items(reordered_items),
                    file_path=reorder.target.file_path,
                    rationale=rationale,
                )
            )
        precedence_imports: list[NominalSourceEdit] = []
        for po in proof.mro_plan.precedence_overrides:
            po_stmt = _super_precedence_statement(
                po.winner_target.qualname,
                proof.site.kind.receiver,
                self.method_name,
                param_names,
                is_async=proof.is_async,
                is_void=proof.site.is_void_method,
            )
            po_method = _render_method(
                proof.site.kind,
                self.method_name,
                param_names,
                (po_stmt,),
                is_async=proof.is_async,
                param_annotations=param_annotations,
                return_annotation=method_annotations.return_annotation,
            )
            member_edits.extend(
                _class_append_edits(
                    po.target.file_path,
                    geometry(po.target.file_path),  # type: ignore[operator]
                    po.target.node,
                    po_method,
                    member_names=(self.method_name,),
                    rationale=rationale,
                )
            )
            precedence_imports.extend(po.import_mutations(rationale))

        local_exclusions = frozenset((proof.site.kind.receiver, *param_names))
        extra_edits: list[NominalSourceEdit] = [
            *member_edits,
            *precedence_imports,
            *method_annotations.import_edits,
            *_cross_module_imports_for_body(
                snapshot,
                parsed_source,
                proof.test_line,
                proof.base,
                base_body,
                local_exclusions,
                rationale,
            ),
        ]
        for arm_idx, resolved_arm in enumerate(proof.arms):
            for target_cls in proof.mro_plan.arm_override_targets(
                arm_idx, resolved_arm, proof.base
            ):
                extra_edits.extend(
                    _cross_module_imports_for_body(
                        snapshot,
                        parsed_source,
                        proof.test_line,
                        target_cls,
                        resolved_arm.body,
                        local_exclusions,
                        rationale,
                    )
                )
        for target_cls in proof.mro_plan.default_override_targets:
            extra_edits.extend(
                _cross_module_imports_for_body(
                    snapshot,
                    parsed_source,
                    proof.test_line,
                    target_cls,
                    proof.default_body,
                    local_exclusions,
                    rationale,
                )
            )
        retained_in_source: set[str] = set()
        if any(dest.file_path == proof.source_path for dest in all_destinations):
            retained_in_source.update(
                _names_loaded_in(method_annotations.annotation_nodes())
            )
        for po in proof.mro_plan.precedence_overrides:
            if po.target.file_path == proof.source_path:
                retained_in_source.add(po.winner_target.qualname)
        if proof.base.file_path == proof.source_path:
            retained_in_source.update(_names_loaded_in(base_body))
        for arm_idx, resolved_arm in enumerate(proof.arms):
            if any(
                target_cls.file_path == proof.source_path
                for target_cls in proof.mro_plan.arm_override_targets(
                    arm_idx, resolved_arm, proof.base
                )
            ):
                retained_in_source.update(_names_loaded_in(resolved_arm.body))
        if any(
            target_cls.file_path == proof.source_path
            for target_cls in proof.mro_plan.default_override_targets
        ):
            retained_in_source.update(_names_loaded_in(proof.default_body))
        return tuple(extra_edits), frozenset(retained_in_source)

    def rationale(self, proof: TypeTestDispatchProof) -> str:
        targets = ", ".join(
            f"`{cls.qualname}`"
            for cls in (
                *(
                    cls
                    for arm_idx, arm in enumerate(proof.arms)
                    for cls in proof.mro_plan.arm_override_targets(
                        arm_idx, arm, proof.base
                    )
                ),
                *proof.mro_plan.default_override_targets,
            )
        )
        if not targets:
            return (
                f"Pushes the type test in `{proof.function.name}` onto "
                f"`{proof.base.qualname}.{self.method_name}`."
            )
        return (
            f"Pushes the type test in `{proof.function.name}` onto "
            f"`{proof.base.qualname}.{self.method_name}` with overrides on {targets}."
        )


@dataclass(frozen=True)
class InPlaceBaseDispatchMethod(DispatchMethodTarget):
    """Split an existing whole-method `self`/`cls` type test on `base` in place:
    keep `default_body` in `base`'s own method and push overrides onto each tested class."""

    override_decorators: tuple[str, ...] = ()

    def consumer_replacement(
        self, proof: TypeTestDispatchProof, line_indent: str
    ) -> str:
        rendered = proof.site.render_in_place_default(proof.default_body, line_indent)
        assert rendered is not None
        return rendered

    def member_and_import_edits(
        self,
        proof: TypeTestDispatchProof,
        snapshot: CodemodSourceSnapshot,
        geometry: object,
        param_names: tuple[str, ...],
        rationale: str,
    ) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        del param_names
        parsed_source = snapshot.parsed_module_for_source_path(proof.source_path)
        override_destinations = (
            *(target_cls for arm in proof.arms for target_cls in arm.targets),
            *(po.target for po in proof.mro_plan.precedence_overrides),
        )
        all_sig_params = _function_signature_param_names(proof.function.args)
        sig_captured = tuple(
            CapturedArgument(call_expr=name, param_name=name)
            for name in all_sig_params
        )
        method_annotations = ResolvedMethodAnnotations.for_push(
            snapshot,
            parsed_source,
            proof.test_line,
            proof.enclosure,
            proof.function,
            (),
            sig_captured,
            override_destinations,
            propagates_function_return_type=proof.site.propagates_function_return_type,
            is_void_method=proof.site.is_void_method,
            constant_bool_return=proof.site.returns_constant_bool,
            rationale=rationale,
        )
        param_annotations = method_annotations.param_map
        member_edits: list[NominalSourceEdit] = []
        for resolved_arm in proof.arms:
            arm_method = _render_method_with_signature(
                self.override_decorators,
                proof.site.kind.receiver,
                self.method_name,
                proof.function.args,
                resolved_arm.body,
                is_async=proof.is_async,
                param_annotations=param_annotations,
                return_annotation=method_annotations.return_annotation,
            )
            for target_cls in resolved_arm.targets:
                member_edits.extend(
                    _class_append_edits(
                        target_cls.file_path,
                        geometry(target_cls.file_path),  # type: ignore[operator]
                        target_cls.node,
                        arm_method,
                        member_names=(self.method_name,),
                        rationale=rationale,
                    )
                )
        for reorder in proof.mro_plan.base_reorders:
            header = ClassHeaderSpanSourceAuthority(
                node=reorder.target.node,
                source=snapshot.sources_by_file_path[reorder.target.file_path],
            )
            reordered_items = tuple(
                header.base_items[i] for i in reorder.new_base_order
            )
            member_edits.extend(
                header.source_edits(
                    header.with_base_items(reordered_items),
                    file_path=reorder.target.file_path,
                    rationale=rationale,
                )
            )
        precedence_imports: list[NominalSourceEdit] = []
        fwd_args, fwd_keywords = _forward_call_arguments(proof.function.args)
        for po in proof.mro_plan.precedence_overrides:
            po_call: ast.expr = ast.Call(
                func=ast.Attribute(
                    value=ast.Call(
                        func=ast.Name(id="super", ctx=ast.Load()),
                        args=[
                            ast.Name(id=po.winner_target.qualname, ctx=ast.Load()),
                            ast.Name(id=proof.site.kind.receiver, ctx=ast.Load()),
                        ],
                        keywords=[],
                    ),
                    attr=self.method_name,
                    ctx=ast.Load(),
                ),
                args=copy.deepcopy(fwd_args),
                keywords=copy.deepcopy(fwd_keywords),
            )
            if proof.is_async:
                po_call = ast.Await(value=po_call)
            po_stmt: ast.stmt = (
                ast.Expr(value=po_call)
                if proof.site.is_void_method
                else ast.Return(value=po_call)
            )
            po_method = _render_method_with_signature(
                self.override_decorators,
                proof.site.kind.receiver,
                self.method_name,
                proof.function.args,
                (po_stmt,),
                is_async=proof.is_async,
                param_annotations=param_annotations,
                return_annotation=method_annotations.return_annotation,
            )
            member_edits.extend(
                _class_append_edits(
                    po.target.file_path,
                    geometry(po.target.file_path),  # type: ignore[operator]
                    po.target.node,
                    po_method,
                    member_names=(self.method_name,),
                    rationale=rationale,
                )
            )
            precedence_imports.extend(po.import_mutations(rationale))

        local_exclusions = frozenset((proof.site.kind.receiver, *all_sig_params))
        default_expr_stmts = tuple(
            ast.Expr(value=expr)
            for expr in _function_signature_default_exprs(proof.function.args)
        )
        extra_edits: list[NominalSourceEdit] = [
            *member_edits,
            *precedence_imports,
            *method_annotations.import_edits,
        ]
        for resolved_arm in proof.arms:
            for target_cls in resolved_arm.targets:
                extra_edits.extend(
                    _cross_module_imports_for_body(
                        snapshot,
                        parsed_source,
                        proof.test_line,
                        target_cls,
                        (*resolved_arm.body, *default_expr_stmts),
                        local_exclusions,
                        rationale,
                    )
                )
        for po in proof.mro_plan.precedence_overrides:
            if default_expr_stmts:
                extra_edits.extend(
                    _cross_module_imports_for_body(
                        snapshot,
                        parsed_source,
                        proof.test_line,
                        po.target,
                        default_expr_stmts,
                        local_exclusions,
                        rationale,
                    )
                )
        retained_in_source: set[str] = set()
        if any(dest.file_path == proof.source_path for dest in override_destinations):
            retained_in_source.update(
                _names_loaded_in(method_annotations.annotation_nodes())
            )
        for po in proof.mro_plan.precedence_overrides:
            if po.target.file_path == proof.source_path:
                retained_in_source.add(po.winner_target.qualname)
        for resolved_arm in proof.arms:
            if any(
                target_cls.file_path == proof.source_path
                for target_cls in resolved_arm.targets
            ):
                retained_in_source.update(_names_loaded_in(resolved_arm.body))
        return tuple(extra_edits), frozenset(retained_in_source)

    def rationale(self, proof: TypeTestDispatchProof) -> str:
        targets = ", ".join(
            f"`{cls.qualname}`"
            for arm in proof.arms
            for cls in arm.targets
        )
        return (
            f"Splits `{proof.base.qualname}.{self.method_name}` in place with "
            f"overrides on {targets}."
        )


def _rewrite_body_for_assigning_targets(
    body: tuple[ast.stmt, ...],
    target_names: tuple[str, ...],
    *,
    allow_target_store: bool,
    allow_bare_return_rewrite: bool = False,
) -> tuple[ast.stmt, ...] | None:
    """Transform one arm/default body to return the computed or preserved `target_names`."""

    target_set = frozenset(target_names)
    if _is_pass_only(body):
        return (ast.Return(value=_assigning_return_expr(target_names)),)
    has_return = _has_any_return(body)
    if has_return:
        if not allow_bare_return_rewrite:
            return None
        rewritten_returns = _rewrite_bare_returns_for_assigning_targets(
            body, target_names
        )
        if rewritten_returns is None:
            return None
        body = rewritten_returns
    if _always_terminates(body):
        if not allow_target_store and bool(target_set & _names_stored_in(body)):
            return None
        return body
    if (
        len(target_names) == 1
        and body
        and isinstance(body[-1], ast.Assign)
        and len(body[-1].targets) == 1
        and isinstance(body[-1].targets[0], ast.Name)
        and body[-1].targets[0].id == target_names[0]
        and target_names[0] not in _names_stored_in(body[:-1])
    ):
        return (*body[:-1], ast.Return(value=body[-1].value))
    if not allow_target_store:
        return None
    return (*body, ast.Return(value=_assigning_return_expr(target_names)))


def _upgrade_dispatch_site_to_assigning(
    function: FunctionNode,
    site: DispatchSite,
    escaping: Sequence[str],
) -> DispatchSite | None:
    """Promote a void type-test branch assigning escaping locals into `a, b = x.method(...)`."""

    if not escaping:
        return None
    target_names = tuple(escaping)
    replaced = site.replaced_ast_nodes()
    if not replaced:
        return None
    if any(arm.embeds_default or arm.falls_through_to_default for arm in site.arms):
        return None
    is_single_subject = (
        len(target_names) == 1
        and isinstance(site.subject, ast.Name)
        and site.subject.id == target_names[0]
    )
    if not is_single_subject and any(name in ("self", "cls") for name in target_names):
        return None
    if any(
        isinstance(node, (ast.Global, ast.Nonlocal))
        and any(name in node.names for name in target_names)
        for node in ast.walk(function)
    ):
        return None
    all_bodies = (*(arm.body for arm in site.arms), site.default_body)
    target_set = frozenset(target_names)
    if any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Del)
        and node.id in target_set
        for body in all_bodies
        for stmt in body
        for node in ast.walk(stmt)
    ):
        return None

    def build(
        *,
        allow_target_store: bool,
        reassigned_targets: frozenset[str],
        allow_bare_return_rewrite: bool,
    ) -> DispatchSite | None:
        new_arms: list[TypeTestArm] = []
        for arm in site.arms:
            rewritten = _rewrite_body_for_assigning_targets(
                arm.body,
                target_names,
                allow_target_store=allow_target_store,
                allow_bare_return_rewrite=allow_bare_return_rewrite,
            )
            if rewritten is None:
                return None
            new_arms.append(
                TypeTestArm(
                    arm.tested_exprs,
                    rewritten,
                    arm.exact,
                    alias=arm.alias,
                    embeds_default=arm.embeds_default,
                    falls_through_to_default=arm.falls_through_to_default,
                )
            )
        new_default = _rewrite_body_for_assigning_targets(
            site.default_body,
            target_names,
            allow_target_store=allow_target_store,
            allow_bare_return_rewrite=allow_bare_return_rewrite,
        )
        if new_default is None:
            return None
        return site.with_assigning_targets(
            target_names,
            tuple(new_arms),
            new_default,
            reassigned_targets=reassigned_targets,
        )

    def _is_definitely_fresh_target(name: str) -> bool:
        return (
            not _is_pass_only(site.default_body)
            and all(
                _definitely_assigns_in_block(body, name) or _always_terminates(body)
                for body in all_bodies
            )
            and not any(
                _reads_before_assign_in_block(body, name) for body in all_bodies
            )
        )

    # Definite assignment across all arms + default without pre-reads (single or multi-target).
    if not is_single_subject and all(_is_definitely_fresh_target(name) for name in target_names):
        return build(
            allow_target_store=True,
            reassigned_targets=frozenset(),
            allow_bare_return_rewrite=False,
        )

    # Conditional rebind or augassign on already-bound locals (including subject self-rebind).
    reassigned: set[str] = set()
    for name in target_names:
        if not is_single_subject and _is_definitely_fresh_target(name):
            continue
        if not _is_definitely_bound_before(function, replaced[0], name):
            return None
        if not is_single_subject:
            reassigned.add(name)
    if _has_any_return(replaced):
        return None
    return build(
        allow_target_store=not is_single_subject,
        reassigned_targets=frozenset(reassigned),
        allow_bare_return_rewrite=True,
    )


@dataclass(frozen=True)
class TypeTestDispatchProof:
    """A type test proved safe to push onto a closed scanned class family."""

    source_path: str
    test_line: int
    function: FunctionNode
    site: DispatchSite
    base: ResolvedClassTarget
    base_symbol: str
    arms: tuple[ResolvedTargetArm, ...]
    default_body: tuple[ast.stmt, ...]
    captured_args: tuple[CapturedArgument, ...]
    is_async: bool
    method_target: DispatchMethodTarget
    matching_existing_methods: tuple[str, ...] = ()
    enclosure: FunctionEnclosure = ModuleEnclosure()
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...] = ()
    mro_plan: _MroDispatchPlan = field(default_factory=_MroDispatchPlan)

    @property
    def method_name(self) -> str:
        return self.method_target.method_name

    @property
    def docstring(self) -> str | None:
        return self.method_target.docstring

    @classmethod
    def locate_function(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        *,
        test_line: int | None = None,
    ) -> tuple[str, FunctionEnclosure, FunctionNode]:
        source_path = target.file_path
        if not source_path or source_path not in snapshot.module_nodes_by_file_path:
            raise NeedsInput("target module is not in the source snapshot", NeededInput.SOURCE_CHANGE)
        qualname = target.qualname or ""
        parts = [part for part in qualname.split(".") if part and part != "<locals>"]
        if not parts:
            raise NeedsInput(
                f"`{qualname}` is not a top-level function or method in `{source_path}`",
                NeededInput.SOURCE_CHANGE,
            )
        function_name = parts[-1]
        owner_parts = parts[:-1]
        module = snapshot.module_nodes_by_file_path[source_path]

        enclosing_class: ClassEnclosure | None = None
        enclosing_functions: list[FunctionNode] = []
        current_body: list[ast.stmt] = module.body
        class_prefix: list[str] = []

        for part in owner_parts:
            if not enclosing_functions:
                candidate_class_name = ".".join((*class_prefix, part))
                try:
                    owner = ResolvedClassTarget.from_rewrite_target(
                        snapshot,
                        SourceRewriteTarget(
                            file_path=source_path, qualname=candidate_class_name
                        ),
                    )
                except ValueError:
                    owner = None
                if owner is not None:
                    class_prefix.append(part)
                    enclosing_class = ClassEnclosure(owner)
                    current_body = owner.node.body
                    continue
            outer_fn = _find_child_function(
                current_body,
                part,
                test_line=test_line,
                search_nested_blocks=bool(enclosing_functions),
            )
            if outer_fn is None:
                raise NeedsInput(
                    f"`{qualname}` is nested inside non-class `{'.'.join(owner_parts)}`",
                    NeededInput.SOURCE_CHANGE,
                )
            enclosing_functions.append(outer_fn)
            current_body = outer_fn.body

        function = _find_child_function(
            current_body,
            function_name,
            test_line=test_line,
            search_nested_blocks=bool(enclosing_functions),
        )
        if function is None:
            raise NeedsInput(
                f"`{qualname}` is not a top-level function or method in `{source_path}`",
                NeededInput.SOURCE_CHANGE,
            )
        if enclosing_functions:
            nested_class: StaticMethodEnclosure | None = (
                StaticMethodEnclosure(enclosing_class.owner)
                if enclosing_class is not None and _is_staticmethod(enclosing_functions[0])
                else enclosing_class
            )
            enclosure: FunctionEnclosure = NestedFunctionEnclosure(
                enclosing_functions=tuple(enclosing_functions),
                enclosing_class=nested_class,
            )
        elif enclosing_class is not None:
            enclosure = (
                StaticMethodEnclosure(enclosing_class.owner)
                if _is_staticmethod(function)
                else enclosing_class
            )
        else:
            enclosure = ModuleEnclosure()
        return source_path, enclosure, function

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        test_line: int,
        base_selection: TargetBaseSelection,
        method_name: str,
        docstring: str | None = None,
        *,
        required_tested_symbols: Sequence[str] = (),
    ) -> TypeTestDispatchProof:
        if (
            not method_name.isidentifier()
            or keyword_module.iskeyword(method_name)
            or (method_name.startswith("__") and method_name.endswith("__"))
        ):
            raise NeedsInput(
                f"`{method_name}` is not a valid non-dunder method name",
                NeededInput.OWNER_PICK,
            )
        source_path, enclosure, function = cls.locate_function(
            snapshot, target, test_line=test_line
        )
        preferred_tested_names = (
            frozenset(symbol.rsplit(".", 1)[-1] for symbol in required_tested_symbols)
            if required_tested_symbols
            else base_selection.preferred_tested_names(snapshot)
        )
        site = find_dispatch_site(
            function, test_line, preferred_tested_names=preferred_tested_names
        )
        if site is None:
            raise NeedsInput(
                f"type test at {source_path}:{test_line} is not a pushable dispatch shape",
                NeededInput.SOURCE_CHANGE,
            )
        parsed_module = snapshot.parsed_module_for_source_path(source_path)
        parents = parsed_module.fact(ModuleNodeIndex).parents

        index = snapshot.required_class_family_index
        classes_by_symbol = index.classes_by_symbol
        resolver = AnsweredMethod(snapshot, base_selection.resolver_class(snapshot), function)

        resolved_arm_symbols: list[tuple[str, ...]] = []
        all_tested_symbols: list[str] = []
        for arm in site.arms:
            symbols_for_arm: list[str] = []
            for expr in arm.tested_exprs:
                symbol = resolver.class_symbol(
                    source_path, expr, cast(dict[ast.AST, ast.AST], parents)
                )
                if symbol is None or symbol not in classes_by_symbol:
                    raise NeedsInput(
                        f"`{ast.unparse(expr)}` is not a class declared in the scan",
                        NeededInput.SOURCE_CHANGE,
                    )
                symbols_for_arm.append(symbol)
                all_tested_symbols.append(symbol)
            resolved_arm_symbols.append(tuple(symbols_for_arm))

        if required_tested_symbols and not frozenset(required_tested_symbols).issubset(
            all_tested_symbols
        ):
            raise NeedsInput(
                f"type test at {source_path}:{test_line} is not a pushable dispatch shape",
                NeededInput.SOURCE_CHANGE,
            )

        subject_roots = _resolve_subject_roots(
            snapshot, resolver, enclosure, function, site, parents, source_path
        )
        subject_family = frozenset().union(
            *(
                frozenset.intersection(
                    *(
                        frozenset((symbol, *index.descendant_symbols(symbol)))
                        for symbol in branch
                    )
                )
                for branch in subject_roots
            )
        )

        base, base_symbol = base_selection.select_base(
            snapshot,
            subject_roots,
            site.arms,
            resolved_arm_symbols,
            ast.unparse(site.subject),
        )
        if PythonSourcePathPolicy.crosses_test_to_production_boundary(
            source_path, base.file_path
        ) or any(
            PythonSourcePathPolicy.crosses_test_to_production_boundary(
                source_path, classes_by_symbol[sym].file_path
            )
            for sym in all_tested_symbols
        ):
            raise NeedsInput(
                f"test module {source_path} cannot push dispatch `{method_name}` onto "
                f"production class `{base.qualname}` in {base.file_path}",
                NeededInput.SOURCE_CHANGE,
            )

        # When the sole non-exact arm tests `base_symbol` itself AND already embeds
        # `default_body` (e.g. a conditional `match` arm with `case _: <default>`),
        # every member of `subject_family` enters that arm; push it directly onto `base`.
        folds_onto_base = (
            len(site.arms) == 1
            and resolved_arm_symbols == [(base_symbol,)]
            and not site.arms[0].exact
            and site.arms[0].embeds_default
        )
        if site.checks_local_store_escapes and not folds_onto_base:
            replaced_nodes = site.replaced_ast_nodes()
            escaping = _escaping_local_stores(
                function,
                replaced_nodes,
                (*(arm.body for arm in site.arms), site.default_body),
            )
            if escaping:
                upgraded = _upgrade_dispatch_site_to_assigning(
                    function, site, escaping
                )
                if upgraded is not None:
                    site = upgraded
        if (
            not folds_onto_base
            and not isinstance(function, ast.AsyncFunctionDef)
            and any(
                _has_top_level_yield(body)
                for body in (*(arm.body for arm in site.arms), site.default_body)
            )
            and not any(
                _has_top_level_value_return(body)
                for body in (*(arm.body for arm in site.arms), site.default_body)
            )
        ):
            upgraded_yielding = site.with_yielding_arms(
                tuple(
                    replace(arm, body=_ensure_generator_body(arm.body))
                    for arm in site.arms
                ),
                _ensure_generator_body(site.default_body),
            )
            if upgraded_yielding is not None:
                site = upgraded_yielding
        checked_arms = () if folds_onto_base else site.arms
        checked_arm_symbols: list[tuple[str, ...]] = (
            [] if folds_onto_base else resolved_arm_symbols
        )

        receiver = site.kind.receiver
        enclosing_locals = enclosure.enclosing_local_names()
        if site.test_nodes:
            enclosing_locals = enclosing_locals | _enclosing_comprehension_locals(
                site.test_nodes[0], function, parents
            )
        raw_bodies: tuple[tuple[ast.stmt, ...], ...] = (
            (site.arms[0].body,)
            if folds_onto_base
            else (*(arm.body for arm in site.arms), site.default_body)
        )
        outer_receiver_aliases = _outer_receiver_aliases(
            function, site, raw_bodies, enclosing_locals=enclosing_locals
        )
        rewritten_arms: list[ResolvedTargetArm] = []
        if folds_onto_base:
            rewritten_default = _rewrite_subject_to_receiver(
                site.arms[0].body,
                site.subject,
                receiver,
                alias=site.arms[0].alias,
                outer_receiver_aliases=outer_receiver_aliases,
            )
        else:
            for arm, arm_symbols in zip(site.arms, resolved_arm_symbols):
                targets = tuple(
                    ResolvedClassTarget.from_rewrite_target(
                        snapshot,
                        SourceRewriteTarget(
                            file_path=classes_by_symbol[sym].file_path,
                            qualname=classes_by_symbol[sym].qualname,
                        ),
                    )
                    for sym in arm_symbols
                )
                rewritten_arms.append(
                    ResolvedTargetArm(
                        targets=targets,
                        symbols=arm_symbols,
                        body=_rewrite_subject_to_receiver(
                            arm.body,
                            site.subject,
                            receiver,
                            alias=arm.alias,
                            outer_receiver_aliases=outer_receiver_aliases,
                        ),
                        exact=arm.exact,
                    )
                )
            rewritten_default = _rewrite_subject_to_receiver(
                site.default_body,
                site.subject,
                receiver,
                outer_receiver_aliases=outer_receiver_aliases,
            )

        captured_args, is_async = _analyze_arm_bodies(
            function,
            site,
            (*(arm.body for arm in rewritten_arms), rewritten_default),
            outer_receiver_aliases=outer_receiver_aliases,
            enclosing_locals=enclosing_locals,
        )

        matching_existing = _matching_existing_dispatch_methods(
            snapshot,
            parsed_module,
            test_line,
            subject_family,
            base,
            base_symbol,
            checked_arms,
            checked_arm_symbols,
            site.kind,
            rewritten_default,
            tuple(arm.body for arm in rewritten_arms),
            captured_args,
            is_async,
            site.is_yielding,
        )
        if method_name in matching_existing:
            return cls(
                source_path=source_path,
                test_line=test_line,
                function=function,
                site=site,
                base=base,
                base_symbol=base_symbol,
                arms=tuple(rewritten_arms),
                default_body=rewritten_default,
                captured_args=captured_args,
                is_async=is_async,
                method_target=ExistingDispatchMethod(method_name=method_name),
                matching_existing_methods=matching_existing,
                enclosure=enclosure,
                outer_receiver_aliases=outer_receiver_aliases,
            )

        positional_params = (*function.args.posonlyargs, *function.args.args)
        override_decorators = (
            site.kind.in_place_override_decorators(function, base.node)
            if (
                site.is_whole_function
                and not folds_onto_base
                and not outer_receiver_aliases
                and method_name == function.name
                and enclosure.class_receiver_symbol(snapshot) == base_symbol
                and bool(positional_params)
                and isinstance(site.subject, ast.Name)
                and site.subject.id == positional_params[0].arg
                and site.render_in_place_default(rewritten_default) is not None
            )
            else None
        )
        is_in_place_base_method = override_decorators is not None

        mro_plan = cls._require_dispatch_mro_safe(
            snapshot,
            subject_family,
            base,
            base_symbol,
            checked_arms,
            checked_arm_symbols,
            method_name,
            allow_existing_base_binding=is_in_place_base_method,
        )
        super_safe_arms = mro_plan.super_safe_arms

        if not is_in_place_base_method:
            captured_args, rewritten_arms, rewritten_default = (
                _cycle_breaking_global_captures(
                    snapshot,
                    parsed_module,
                    test_line,
                    function,
                    receiver,
                    enclosing_locals,
                    captured_args,
                    base,
                    mro_plan,
                    rewritten_arms,
                    rewritten_default,
                )
            )

        if not folds_onto_base:
            param_names = tuple(arg.param_name for arg in captured_args)
            fwd_args, fwd_keywords = (
                _forward_call_arguments(function.args)
                if is_in_place_base_method
                else ([], [])
            )
            finalized_arms: list[ResolvedTargetArm] = []
            for arm_idx, (arm, resolved_arm) in enumerate(
                zip(site.arms, rewritten_arms, strict=True)
            ):
                if not arm.falls_through_to_default:
                    finalized_arms.append(resolved_arm)
                    continue
                if arm_idx in super_safe_arms:
                    if is_in_place_base_method:
                        super_call: ast.expr = ast.Call(
                            func=ast.Attribute(
                                value=ast.Call(
                                    func=ast.Name(id="super", ctx=ast.Load()),
                                    args=[],
                                    keywords=[],
                                ),
                                attr=method_name,
                                ctx=ast.Load(),
                            ),
                            args=copy.deepcopy(fwd_args),
                            keywords=copy.deepcopy(fwd_keywords),
                        )
                        if site.is_yielding:
                            fallback_stmts: tuple[ast.stmt, ...] = (
                                ast.Expr(value=ast.YieldFrom(value=super_call)),
                            )
                        else:
                            if is_async:
                                super_call = ast.Await(value=super_call)
                            fallback_stmts = (ast.Return(value=super_call),)
                    else:
                        fallback_stmts = (
                            _super_fallback_return(
                                method_name,
                                param_names,
                                is_async=is_async,
                                is_yielding=site.is_yielding,
                            ),
                        )
                else:
                    fallback_stmts = rewritten_default
                finalized_arms.append(
                    ResolvedTargetArm(
                        targets=resolved_arm.targets,
                        symbols=resolved_arm.symbols,
                        body=(*resolved_arm.body, *fallback_stmts),
                        exact=resolved_arm.exact,
                    )
                )
            rewritten_arms = finalized_arms

        # Verify cross-module imports are cycle-free and unambiguous during proof.
        if is_in_place_base_method:
            all_sig_params = _function_signature_param_names(function.args)
            local_exclusions = frozenset((receiver, *all_sig_params))
            default_expr_stmts = tuple(
                ast.Expr(value=expr)
                for expr in _function_signature_default_exprs(function.args)
            )
            rationale_probe = f"Split `{base.qualname}.{method_name}` in place."
            for resolved_arm in rewritten_arms:
                for target_cls in resolved_arm.targets:
                    _cross_module_imports_for_body(
                        snapshot,
                        parsed_module,
                        test_line,
                        target_cls,
                        (*resolved_arm.body, *default_expr_stmts),
                        local_exclusions,
                        rationale_probe,
                    )
            for po in mro_plan.precedence_overrides:
                if default_expr_stmts:
                    _cross_module_imports_for_body(
                        snapshot,
                        parsed_module,
                        test_line,
                        po.target,
                        default_expr_stmts,
                        local_exclusions,
                        rationale_probe,
                    )
            assert override_decorators is not None
            method_target: DispatchMethodTarget = InPlaceBaseDispatchMethod(
                method_name=method_name,
                override_decorators=override_decorators,
            )
        else:
            local_exclusions = frozenset(
                (receiver, *(arg.param_name for arg in captured_args))
            )
            rationale_probe = f"Push `{method_name}` onto `{base.qualname}`."
            base_probe_body = mro_plan.base_body_for(rewritten_arms, rewritten_default)
            _cross_module_imports_for_body(
                snapshot,
                parsed_module,
                test_line,
                base,
                base_probe_body,
                local_exclusions,
                rationale_probe,
            )
            for arm_idx, resolved_arm in enumerate(rewritten_arms):
                for target_cls in mro_plan.arm_override_targets(
                    arm_idx, resolved_arm, base
                ):
                    _cross_module_imports_for_body(
                        snapshot,
                        parsed_module,
                        test_line,
                        target_cls,
                        resolved_arm.body,
                        local_exclusions,
                        rationale_probe,
                    )
            for target_cls in mro_plan.default_override_targets:
                _cross_module_imports_for_body(
                    snapshot,
                    parsed_module,
                    test_line,
                    target_cls,
                    rewritten_default,
                    local_exclusions,
                    rationale_probe,
                )
            method_target = NewDispatchMethod(
                method_name=method_name,
                _docstring=docstring.strip() if docstring else None,
            )

        return cls(
            source_path=source_path,
            test_line=test_line,
            function=function,
            site=site,
            base=base,
            base_symbol=base_symbol,
            arms=tuple(rewritten_arms),
            default_body=rewritten_default,
            captured_args=captured_args,
            is_async=is_async,
            method_target=method_target,
            matching_existing_methods=matching_existing,
            enclosure=enclosure,
            outer_receiver_aliases=outer_receiver_aliases,
            mro_plan=mro_plan,
        )

    @staticmethod
    def _reordered_base_permutation(
        snapshot: CodemodSourceSnapshot,
        authority: ClassMroAuthority,
        compact_classes: Mapping[str, CompactIndexedClass],
        decl: CompactIndexedClass,
        winner_symbol: str,
        arm_symbols: tuple[str, ...],
    ) -> tuple[ResolvedClassTarget, tuple[int, ...]] | None:
        if (
            not decl.base_references_are_complete
            or not decl.class_header_is_reconstructible
            or not authority.bases.creation_is_static(decl)
            or decl.file_path not in snapshot.sources_by_file_path
        ):
            return None
        target_cls = ResolvedClassTarget.from_rewrite_target(
            snapshot,
            SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname),
        )
        if len(target_cls.node.bases) != len(decl.base_references):
            return None
        header = ClassHeaderSpanSourceAuthority(
            node=target_cls.node,
            source=snapshot.sources_by_file_path[target_cls.file_path],
        )
        if not header.can_rewrite:
            return None
        win_idx: int | None = None
        arm_idx: int | None = None
        for idx, ref in enumerate(decl.base_references):
            b_sym = ref.qualified_name
            if b_sym not in compact_classes:
                continue
            b_mro = authority.resolve(b_sym).mro_type
            if b_mro is None:
                return None
            b_order = frozenset(d.symbol for d in b_mro.declarations)
            if win_idx is None and winner_symbol in b_order:
                win_idx = idx
            if arm_idx is None and any(sym in b_order for sym in arm_symbols):
                arm_idx = idx
        if win_idx is None or arm_idx is None or arm_idx <= win_idx:
            return None
        perm = (
            *range(0, win_idx),
            arm_idx,
            *range(win_idx, arm_idx),
            *range(arm_idx + 1, len(decl.base_references)),
        )
        return target_cls, perm

    @staticmethod
    def _verify_reorder_lookup_neutral(
        snapshot: CodemodSourceSnapshot,
        old_authority: ClassMroAuthority,
        new_authority: ClassMroAuthority,
        compact_classes: Mapping[str, CompactIndexedClass],
        affected_symbols: Sequence[str],
    ) -> bool:
        nonempty_slots_cache: dict[str, bool] = {}
        annotated_fields_cache: dict[str, bool] = {}

        def nonempty_slots(decl: CompactIndexedClass) -> bool:
            cached = nonempty_slots_cache.get(decl.symbol)
            if cached is None:
                cached = _has_nonempty_slots(snapshot, decl)
                nonempty_slots_cache[decl.symbol] = cached
            return cached

        def annotated_fields(decl: CompactIndexedClass) -> bool:
            cached = annotated_fields_cache.get(decl.symbol)
            if cached is None:
                cached = _has_annotated_instance_fields(snapshot, decl)
                annotated_fields_cache[decl.symbol] = cached
            return cached

        for sym in affected_symbols:
            old_mro = old_authority.resolve(sym).mro_type
            new_mro = new_authority.resolve(sym).mro_type
            if old_mro is None or new_mro is None:
                return False
            old_native = tuple(
                entry
                for entry in old_mro.__mro__
                if not isinstance(entry, DeclarationMroType)
            )
            new_native = tuple(
                entry
                for entry in new_mro.__mro__
                if not isinstance(entry, DeclarationMroType)
            )
            if old_native != new_native:
                return False
            old_decls = old_mro.declarations
            new_decls = new_mro.declarations
            all_names: set[str] = set()
            for decl in old_decls:
                all_names.update(decl.member_binding_names)
            for name in all_names:
                if name == "__slots__":
                    old_seq = tuple(
                        d.symbol for d in old_decls if nonempty_slots(d)
                    )
                    new_seq = tuple(
                        d.symbol for d in new_decls if nonempty_slots(d)
                    )
                else:
                    old_seq = tuple(
                        d.symbol for d in old_decls if name in d.member_binding_names
                    )
                    new_seq = tuple(
                        d.symbol for d in new_decls if name in d.member_binding_names
                    )
                if old_seq != new_seq:
                    return False
            decl_obj = compact_classes.get(sym)
            if (
                decl_obj is not None
                and decl_obj.dataclass_declaration.generates_construction
            ):
                old_dc = tuple(d.symbol for d in old_decls if annotated_fields(d))
                new_dc = tuple(d.symbol for d in new_decls if annotated_fields(d))
                if old_dc != new_dc:
                    return False
        return True

    @classmethod
    def _require_dispatch_mro_safe(
        cls,
        snapshot: CodemodSourceSnapshot,
        subject_family: frozenset[str],
        base: ResolvedClassTarget,
        base_symbol: str,
        arms: tuple[TypeTestArm, ...],
        resolved_arm_symbols: list[tuple[str, ...]],
        method_name: str,
        *,
        allow_existing_base_binding: bool = False,
    ) -> _MroDispatchPlan:
        classes_by_symbol = snapshot.required_class_family_index.classes_by_symbol
        exact_base_arm_idx: int | None = None
        if not allow_existing_base_binding:
            base_arm_indices = [
                arm_idx
                for arm_idx, symbols_for_arm in enumerate(resolved_arm_symbols)
                if base_symbol in symbols_for_arm
            ]
            if len(base_arm_indices) == 1 and arms[base_arm_indices[0]].is_exact_base_arm():
                exact_base_arm_idx = base_arm_indices[0]
        owner_arm: dict[str, int | None] = {base_symbol: exact_base_arm_idx}
        arm_targets: list[tuple[str, ResolvedClassTarget]] = []
        for arm_idx, symbols_for_arm in enumerate(resolved_arm_symbols):
            for sym in symbols_for_arm:
                if sym == base_symbol and arm_idx == exact_base_arm_idx:
                    continue
                if sym in owner_arm:
                    raise NeedsInput(
                        f"`{classes_by_symbol[sym].qualname}` is tested in conflicting arms",
                        NeededInput.PROOF,
                    )
                target_cls = ResolvedClassTarget.from_rewrite_target(
                    snapshot,
                    SourceRewriteTarget(
                        file_path=classes_by_symbol[sym].file_path,
                        qualname=classes_by_symbol[sym].qualname,
                    ),
                )
                arm_targets.append((sym, target_cls))
                owner_arm[sym] = arm_idx

        compact_index = snapshot.compact_class_index
        compact_classes = compact_index.classes_by_symbol
        authority = compact_index.declared_mro_authority

        def expected_arm_for(symbol: str, order: tuple[str, ...]) -> int | None:
            for arm_idx, (arm, arm_syms) in enumerate(zip(arms, resolved_arm_symbols)):
                matched = (
                    symbol in arm_syms
                    if arm.exact
                    else any(tested in order for tested in arm_syms)
                )
                if matched:
                    return arm_idx
            return None

        default_override_targets: list[tuple[str, ResolvedClassTarget]] = []
        if exact_base_arm_idx is not None:
            default_member_decls: dict[str, tuple[CompactIndexedClass, ...]] = {}
            for symbol in sorted(subject_family):
                mro = authority.resolve(symbol).mro_type
                if mro is None:
                    raise NeedsInput(
                        f"`{symbol}` has an open MRO, so dispatch of `{method_name}` cannot be proved",
                        NeededInput.PROOF,
                    )
                order = tuple(decl.symbol for decl in mro.declarations)
                if expected_arm_for(symbol, order) is None:
                    default_member_decls[symbol] = mro.declarations
            default_member_set = frozenset(default_member_decls)
            for symbol in sorted(default_member_decls):
                decls = default_member_decls[symbol]
                if any(d.symbol in default_member_set for d in decls[1:]):
                    continue
                if symbol in owner_arm:
                    raise NeedsInput(
                        f"`{classes_by_symbol[symbol].qualname}` is tested in conflicting arms",
                        NeededInput.PROOF,
                    )
                target_cls = ResolvedClassTarget.from_rewrite_target(
                    snapshot,
                    SourceRewriteTarget(
                        file_path=classes_by_symbol[symbol].file_path,
                        qualname=classes_by_symbol[symbol].qualname,
                    ),
                )
                default_override_targets.append((symbol, target_cls))
                owner_arm[symbol] = None

        def evaluate_family(
            active_authority: ClassMroAuthority,
        ) -> tuple[
            list[tuple[str, tuple[CompactIndexedClass, ...], str, int | None]],
            dict[str, tuple[str, int | None, tuple[CompactIndexedClass, ...]]],
        ]:
            evaluated: list[
                tuple[str, tuple[CompactIndexedClass, ...], str, int | None]
            ] = []
            mismatches: dict[
                str, tuple[str, int | None, tuple[CompactIndexedClass, ...]]
            ] = {}
            for symbol in sorted(subject_family):
                mro = active_authority.resolve(symbol).mro_type
                if mro is None:
                    raise NeedsInput(
                        f"`{symbol}` has an open MRO, so dispatch of `{method_name}` cannot be proved",
                        NeededInput.PROOF,
                    )
                order = tuple(decl.symbol for decl in mro.declarations)
                expected_arm = expected_arm_for(symbol, order)
                winner_symbol: str | None = None
                for decl in mro.declarations:
                    if decl.symbol in owner_arm:
                        winner_symbol = decl.symbol
                        break
                if winner_symbol is None:
                    raise NeedsInput(
                        f"`{symbol}` reaches neither `{base.qualname}` nor any tested class",
                        NeededInput.PROOF,
                    )
                if owner_arm[winner_symbol] != expected_arm:
                    mismatches[symbol] = (winner_symbol, expected_arm, mro.declarations)
                evaluated.append((symbol, mro.declarations, winner_symbol, expected_arm))
            return evaluated, mismatches

        def raise_branch_order_mismatch(symbol: str, winner_symbol: str) -> None:
            raise NeedsInput(
                f"`{symbol}` would dispatch `{method_name}` via `{winner_symbol}`, "
                "which disagrees with the original type-test branch order",
                NeededInput.PROOF,
            )

        # Check name-independent MRO dispatch soundness (PROOF) before name-dependent
        # binding collisions (OWNER_PICK), so unfixable MRO/order mismatches never ask
        # the owner to pick a method name that still fails dispatch proof.
        evaluated, conflicts = evaluate_family(authority)
        base_reorders: list[BaseReorderPlan] = []
        precedence_overrides: list[PrecedenceOverridePlan] = []
        active_authority = authority

        if conflicts:
            # Only resolve genuine MI branch-order conflicts where a non-exact arm class
            # sits behind an incomparable winning class in C3 MRO.
            for sym, (winner_symbol, expected_arm, _decls) in conflicts.items():
                if (
                    expected_arm is None
                    or arms[expected_arm].exact
                    or winner_symbol == sym
                ):
                    raise_branch_order_mismatch(sym, winner_symbol)
                arm_syms = resolved_arm_symbols[expected_arm]
                winner_ancestors = compact_index.ancestor_symbols(winner_symbol)
                if any(t in winner_ancestors for t in arm_syms):
                    raise_branch_order_mismatch(sym, winner_symbol)

            conflict_expected = {
                sym: exp for sym, (_win, exp, _decls) in conflicts.items()
            }
            minimal_conflicts = [
                sym
                for sym in sorted(conflicts)
                if not any(
                    conflict_expected.get(d.symbol) == conflict_expected[sym]
                    for d in conflicts[sym][2][1:]
                )
            ]

            # Tier 1: lookup-neutral direct base reordering on minimal conflicting classes.
            accepted_patches: dict[str, tuple[BaseReorderPlan, CompactIndexedClass]] = {}
            for sym in minimal_conflicts:
                winner_symbol, expected_arm, _decls = conflicts[sym]
                assert expected_arm is not None
                decl = compact_classes.get(sym)
                if decl is None:
                    continue
                candidate = cls._reordered_base_permutation(
                    snapshot,
                    authority,
                    compact_classes,
                    decl,
                    winner_symbol,
                    resolved_arm_symbols[expected_arm],
                )
                if candidate is None:
                    continue
                target_cls, perm = candidate
                new_refs = tuple(decl.base_references[i] for i in perm)
                new_resolved_syms = tuple(
                    ref.qualified_name
                    for ref in new_refs
                    if ref.qualified_name in compact_classes
                )
                patched_decl = replace(
                    decl,
                    base_references=new_refs,
                    resolved_base_symbols=new_resolved_syms,
                )
                trial_authority = ClassMroAuthority(
                    {**compact_classes, sym: patched_decl},
                    bases=authority.bases,
                )
                affected = (sym, *compact_index.descendant_symbols(sym))
                if cls._verify_reorder_lookup_neutral(
                    snapshot, authority, trial_authority, compact_classes, affected
                ):
                    accepted_patches[sym] = (
                        BaseReorderPlan(
                            target=target_cls, symbol=sym, new_base_order=perm
                        ),
                        patched_decl,
                    )

            if accepted_patches:
                joint_classes = {
                    **compact_classes,
                    **{sym: pdecl for sym, (_plan, pdecl) in accepted_patches.items()},
                }
                joint_authority = ClassMroAuthority(joint_classes, bases=authority.bases)
                all_affected = sorted(
                    frozenset().union(
                        *(
                            (sym, *compact_index.descendant_symbols(sym))
                            for sym in accepted_patches
                        )
                    )
                )
                if cls._verify_reorder_lookup_neutral(
                    snapshot, authority, joint_authority, compact_classes, all_affected
                ):
                    base_reorders = [
                        plan for _sym, (plan, _pdecl) in sorted(accepted_patches.items())
                    ]
                    active_authority = joint_authority
                    evaluated, conflicts = evaluate_family(active_authority)

            # Tier 2: C3-proved `super(<winner>, self/cls)` precedence binding on remaining
            # minimal conflicting classes where existing member overlaps prevent reordering.
            if conflicts:
                rem_expected = {
                    sym: exp for sym, (_win, exp, _decls) in conflicts.items()
                }
                tier2_minimal = [
                    sym
                    for sym in sorted(conflicts)
                    if not any(
                        rem_expected.get(d.symbol) == rem_expected[sym]
                        for d in conflicts[sym][2][1:]
                    )
                ]
                tier2_set = frozenset(tier2_minimal)
                bindings = snapshot.module_binding_proof
                import_graph = snapshot.module_import_graph
                tier2_plans: dict[str, PrecedenceOverridePlan] = {}

                for sym in tier2_minimal:
                    winner_symbol, expected_arm, decls = conflicts[sym]
                    if expected_arm is None or arms[expected_arm].exact:
                        raise_branch_order_mismatch(sym, winner_symbol)
                    decl = compact_classes.get(sym)
                    winner_decl = compact_classes.get(winner_symbol)
                    if (
                        decl is None
                        or winner_decl is None
                        or "." in winner_decl.qualname
                        or decl.file_path not in snapshot.sources_by_file_path
                        or winner_decl.file_path not in snapshot.sources_by_file_path
                    ):
                        raise_branch_order_mismatch(sym, winner_symbol)
                    target_cls = ResolvedClassTarget.from_rewrite_target(
                        snapshot,
                        SourceRewriteTarget(
                            file_path=decl.file_path, qualname=decl.qualname
                        ),
                    )
                    winner_target = ResolvedClassTarget.from_rewrite_target(
                        snapshot,
                        SourceRewriteTarget(
                            file_path=winner_decl.file_path,
                            qualname=winner_decl.qualname,
                        ),
                    )
                    dest_module = snapshot.parsed_module_for_source_path(
                        target_cls.file_path
                    )
                    actual = bindings.reference_or_builtin_witness_at(
                        dest_module,
                        ast.Name(id=winner_decl.qualname, ctx=ast.Load()),
                        line=target_cls.node.lineno,
                    )
                    import_source: str | None = None
                    if actual is not None:
                        if actual.qualified_name != winner_symbol:
                            raise_branch_order_mismatch(sym, winner_symbol)
                    elif winner_target.file_path == target_cls.file_path:
                        raise_branch_order_mismatch(sym, winner_symbol)
                    else:
                        try:
                            import_source = import_graph.required_import_source(
                                importing_file_path=target_cls.file_path,
                                imported_file_path=winner_target.file_path,
                                imported_name=winner_decl.qualname,
                            )
                        except ValueError:
                            raise_branch_order_mismatch(sym, winner_symbol)

                    tier2_plans[sym] = PrecedenceOverridePlan(
                        target=target_cls,
                        symbol=sym,
                        winner_target=winner_target,
                        winner_symbol=winner_symbol,
                        expected_arm=expected_arm,
                        import_source=import_source,
                    )

                # Prove every member of `subject_family` dispatches to its exact expected arm
                # once `tier2_plans` are installed, and record effective executing owners.
                updated_evaluated: list[
                    tuple[str, tuple[CompactIndexedClass, ...], str, int | None]
                ] = []
                for symbol, decls, winner_symbol, expected_arm in evaluated:
                    first_hook: str | None = None
                    for decl in decls:
                        if decl.symbol in tier2_set or decl.symbol in owner_arm:
                            first_hook = decl.symbol
                            break
                    if first_hook in tier2_plans:
                        plan = tier2_plans[first_hook]
                        seen_winner = False
                        delegated_owner: str | None = None
                        for decl in decls:
                            if not seen_winner:
                                if decl.symbol == plan.winner_symbol:
                                    seen_winner = True
                                continue
                            if decl.symbol in owner_arm:
                                delegated_owner = decl.symbol
                                break
                        if (
                            delegated_owner is None
                            or owner_arm[delegated_owner] != expected_arm
                        ):
                            raise_branch_order_mismatch(symbol, winner_symbol)
                        updated_evaluated.append(
                            (symbol, decls, delegated_owner, expected_arm)
                        )
                    else:
                        if owner_arm[winner_symbol] != expected_arm:
                            raise_branch_order_mismatch(symbol, winner_symbol)
                        updated_evaluated.append(
                            (symbol, decls, winner_symbol, expected_arm)
                        )
                evaluated = updated_evaluated
                precedence_overrides = [
                    tier2_plans[sym] for sym in sorted(tier2_plans)
                ]

        resolved_mros: list[tuple[str, tuple[CompactIndexedClass, ...], str]] = [
            (symbol, decls, winner_symbol)
            for symbol, decls, winner_symbol, _expected_arm in evaluated
        ]

        if not allow_existing_base_binding and method_name in base.bound_names:
            raise NeedsInput(
                f"`{base.qualname}` already binds `{method_name}`",
                NeededInput.OWNER_PICK,
            )
        for sym, target_cls in arm_targets:
            if method_name in target_cls.bound_names:
                raise NeedsInput(
                    f"`{target_cls.qualname}` already binds `{method_name}`",
                    NeededInput.OWNER_PICK,
                )
            # When a tested class is a mixin outside `base`'s subtree, verify no
            # ancestor or descendant of the mixin already binds `method_name`.
            if base_symbol not in (sym, *compact_index.ancestor_symbols(sym)):
                for related in (
                    *compact_index.ancestor_symbols(sym),
                    *compact_index.descendant_symbols(sym),
                ):
                    related_decl = compact_classes.get(related)
                    if (
                        related_decl is not None
                        and method_name in related_decl.member_binding_names
                    ):
                        raise NeedsInput(
                            f"`{related_decl.qualname}` already declares `{method_name}` "
                            f"along mixin `{target_cls.qualname}`'s hierarchy",
                            NeededInput.OWNER_PICK,
                        )
        for _sym, target_cls in default_override_targets:
            if method_name in target_cls.bound_names:
                raise NeedsInput(
                    f"`{target_cls.qualname}` already binds `{method_name}`",
                    NeededInput.OWNER_PICK,
                )
        for po in precedence_overrides:
            if method_name in po.target.bound_names:
                raise NeedsInput(
                    f"`{po.target.qualname}` already binds `{method_name}`",
                    NeededInput.OWNER_PICK,
                )

        added_override_symbols = frozenset(
            (
                *(sym for sym, _target in arm_targets),
                *(sym for sym, _target in default_override_targets),
                *(po.symbol for po in precedence_overrides),
            )
        )
        po_by_symbol = {po.symbol: po for po in precedence_overrides}
        for symbol, declarations, winner_symbol in resolved_mros:
            active_po: PrecedenceOverridePlan | None = None
            for decl in declarations:
                if decl.symbol in po_by_symbol:
                    active_po = po_by_symbol[decl.symbol]
                    break
            skipping_po_span = False
            for decl in declarations:
                if decl.symbol == winner_symbol:
                    break
                if active_po is not None:
                    if decl.symbol == active_po.symbol:
                        skipping_po_span = True
                        continue
                    if skipping_po_span:
                        if decl.symbol == active_po.winner_symbol:
                            skipping_po_span = False
                        continue
                if method_name in decl.member_binding_names:
                    # During an in-place base split, a sibling subclass that already
                    # overrides `base.<method>` and inherits none of the newly overridden
                    # arm classes keeps dispatching to its existing override (and any
                    # `super()` call still reaches `base`'s unchanged default branch).
                    if (
                        allow_existing_base_binding
                        and winner_symbol == base_symbol
                        and not any(
                            d.symbol in added_override_symbols for d in declarations
                        )
                    ):
                        break
                    raise NeedsInput(
                        f"`{decl.symbol}` already declares `{method_name}` ahead of "
                        f"`{base.qualname}` for `{symbol}`",
                        NeededInput.OWNER_PICK,
                    )

        # Determine which arms can delegate fallthrough to `base_symbol` via `super()`.
        # An arm is super-safe iff for every member in `subject_family` dispatched to that
        # arm, the very next `owner_arm` entry after `winner_symbol` in C3 MRO is `base_symbol`
        # and no intervening class declares `method_name`.
        arm_has_member: set[int] = set()
        super_unsafe_arms: set[int] = set()
        for _symbol, declarations, winner_symbol in resolved_mros:
            winning_arm = owner_arm.get(winner_symbol)
            if winning_arm is None:
                continue
            arm_has_member.add(winning_arm)
            after_winner = False
            next_owner: str | None = None
            intervening_conflict = False
            for decl in declarations:
                if not after_winner:
                    if decl.symbol == winner_symbol:
                        after_winner = True
                    continue
                if decl.symbol in owner_arm:
                    next_owner = decl.symbol
                    break
                if method_name in decl.member_binding_names:
                    intervening_conflict = True
                    break
            if next_owner != base_symbol or intervening_conflict:
                super_unsafe_arms.add(winning_arm)
        return _MroDispatchPlan(
            super_safe_arms=frozenset(arm_has_member - super_unsafe_arms),
            base_reorders=tuple(base_reorders),
            precedence_overrides=tuple(precedence_overrides),
            exact_base_arm_idx=exact_base_arm_idx,
            default_override_targets=tuple(
                target_cls for _sym, target_cls in default_override_targets
            ),
        )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        geometries: dict[str, SourceTextGeometry] = {}
        replacements_by_file: dict[str, list[tuple[int, int, str]]] = {}

        def geometry(file_path: str) -> SourceTextGeometry:
            return geometries.setdefault(
                file_path, SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            )

        def add_span(file_path: str, start: int, end: int, text: str) -> None:
            replacements_by_file.setdefault(file_path, []).append((start, end, text))

        # 1. Consumer call replacement (or in-place base-method default body).
        param_names = tuple(arg.param_name for arg in self.captured_args)
        source_geometry = geometry(self.source_path)
        start, end = self.site.replaced_offsets(source_geometry)
        line_start = source_geometry.source.rfind("\n", 0, start) + 1
        line_indent = source_geometry.source[line_start:start]
        if not line_indent.isspace():
            line_indent = ""
        replacement_text = self.method_target.consumer_replacement(self, line_indent)
        add_span(
            self.source_path,
            start,
            end,
            replacement_text,
        )

        # 2. Target-method edits (new polymorphic family or empty for exact existing-method reuse).
        target_edits, target_retained = self.method_target.member_and_import_edits(
            self, snapshot, geometry, param_names, rationale
        )
        retained_in_source = set(_names_loaded_in_source(line_indent + replacement_text)) | set(
            target_retained
        )
        obsolete_nodes = (
            *self.site.tested_expr_nodes(),
            *self.site.replaced_ast_nodes(),
        )
        extra_edits: list[NominalSourceEdit] = [
            *target_edits,
            *obsolete_import_edits(
                snapshot,
                self.source_path,
                obsolete_nodes,
                rationale,
                retained_names=frozenset(retained_in_source),
            ),
        ]

        span_edits = tuple(
            geometry(file_path).nominal_edit(
                file_path=file_path,
                replacements=tuple(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=s, end_offset=e, replacement_source=text
                    )
                    for s, e, text in spans
                ),
                rationale=rationale,
            )
            for file_path, spans in replacements_by_file.items()
        )
        return (*span_edits, *extra_edits)

    def rationale(self) -> str:
        return self.method_target.rationale(self)


def _enclosing_comprehension_locals(
    node: ast.AST,
    function: FunctionNode,
    parents: AstParentIndex,
) -> frozenset[str]:
    """Target names bound by comprehensions enclosing `node` inside `function`."""

    names: set[str] = set()
    cur = parents.get(node)
    while cur is not None and cur is not function:
        match cur:
            case (
                ast.ListComp(generators=gens)
                | ast.SetComp(generators=gens)
                | ast.DictComp(generators=gens)
                | ast.GeneratorExp(generators=gens)
            ):
                for gen in gens:
                    for child in ast.walk(gen.target):
                        if isinstance(child, ast.Name):
                            names.add(child.id)
        cur = parents.get(cur)
    return frozenset(names)


@dataclass(frozen=True)
class TautologicalTypeTestProof:
    """A single-arm non-exact type test proved unconditionally true on every member of its subject family."""

    source_path: str
    function_name: str
    tested_qualname: str
    replace_start: int
    replace_end: int
    replacement_text: str
    obsolete_nodes: tuple[ast.AST, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        test_line: int,
        *,
        required_tested_symbols: Sequence[str] = (),
    ) -> TautologicalTypeTestProof:
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(
            snapshot, target, test_line=test_line
        )
        preferred_tested_names = frozenset(
            symbol.rsplit(".", 1)[-1] for symbol in required_tested_symbols
        )
        site = find_dispatch_site(
            function, test_line, preferred_tested_names=preferred_tested_names
        )
        if site is None or len(site.arms) != 1:
            raise NeedsInput(
                f"type test at {source_path}:{test_line} is not a tautological guard",
                NeededInput.PROOF,
            )
        site = site.with_tautological_conjunction()
        arm = site.arms[0]
        if not arm.is_plain_tautological_arm() or not _is_pure_subject(site.subject):
            raise NeedsInput(
                f"type test at {source_path}:{test_line} is not a tautological guard",
                NeededInput.PROOF,
            )
        if (
            isinstance(site.subject, ast.Name)
            and site.subject.id in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(function)
        ):
            raise NeedsInput(
                f"`{site.subject.id}` is a function parameter; defensive runtime guards on parameters are retained",
                NeededInput.PROOF,
            )
        parsed_module = snapshot.parsed_module_for_source_path(source_path)
        parents = parsed_module.fact(ModuleNodeIndex).parents
        index = snapshot.required_class_family_index
        classes_by_symbol = index.classes_by_symbol
        resolver = AnsweredMethod(
            snapshot, SharedAncestorBaseSelection().resolver_class(snapshot), function
        )
        all_tested_exprs = (*arm.tested_exprs, *site.extra_conjunctive_tested_exprs)
        tested_symbols: list[str] = []
        for tested_expr in all_tested_exprs:
            resolved_symbol = resolver.class_symbol(
                source_path,
                tested_expr,
                cast(dict[ast.AST, ast.AST], parents),
            )
            if resolved_symbol is None or resolved_symbol not in classes_by_symbol:
                raise NeedsInput(
                    f"`{ast.unparse(tested_expr)}` is not a class declared in the scan",
                    NeededInput.SOURCE_CHANGE,
                )
            tested_symbols.append(resolved_symbol)
        if required_tested_symbols and not frozenset(required_tested_symbols).issubset(
            tested_symbols
        ):
            raise NeedsInput(
                f"type test at {source_path}:{test_line} does not match required tested class",
                NeededInput.PROOF,
            )
        subject_roots = _resolve_subject_roots(
            snapshot, resolver, enclosure, function, site, parents, source_path
        )
        subject_family = frozenset().union(
            *(
                frozenset.intersection(
                    *(
                        frozenset((symbol, *index.descendant_symbols(symbol)))
                        for symbol in branch
                    )
                )
                for branch in subject_roots
            )
        )
        for tested_symbol in tested_symbols:
            if not subject_family or not all(
                tested_symbol in (member, *index.ancestor_symbols(member))
                for member in subject_family
            ):
                raise NeedsInput(
                    f"`{ast.unparse(site.subject)}` is not proved to inhabit `{classes_by_symbol[tested_symbol].qualname}`",
                    NeededInput.PROOF,
                )
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[source_path])
        unwrap = site.tautological_unwrap_edit(geometry)
        if unwrap is None:
            raise NeedsInput(
                f"tautological type test at {source_path}:{test_line} cannot be unwrapped cleanly",
                NeededInput.PROOF,
            )
        replace_start, replace_end, replacement_text, obsolete_nodes = unwrap
        return cls(
            source_path=source_path,
            function_name=function.name,
            tested_qualname=classes_by_symbol[tested_symbols[0]].qualname,
            replace_start=replace_start,
            replace_end=replace_end,
            replacement_text=replacement_text,
            obsolete_nodes=obsolete_nodes,
        )

    @classmethod
    def try_proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        test_line: int,
        *,
        required_tested_symbols: Sequence[str] = (),
    ) -> TautologicalTypeTestProof | None:
        try:
            return cls.proved(
                snapshot,
                target,
                test_line,
                required_tested_symbols=required_tested_symbols,
            )
        except ValueError:
            return None

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.source_path])
        span_edit = geometry.nominal_edit(
            file_path=self.source_path,
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=self.replace_start,
                    end_offset=self.replace_end,
                    replacement_source=self.replacement_text,
                ),
            ),
            rationale=rationale,
        )
        retained = (
            frozenset(_names_loaded_in_source(self.replacement_text))
            if self.replacement_text
            else frozenset()
        )
        import_edits = obsolete_import_edits(
            snapshot,
            self.source_path,
            self.obsolete_nodes,
            rationale,
            retained_names=retained,
        )
        return (span_edit, *import_edits)

    def rationale(self) -> str:
        return (
            f"Removes the tautological `{self.tested_qualname}` type test in "
            f"`{self.function_name}` because its subject is already proved to inherit `{self.tested_qualname}`."
        )


@dataclass(frozen=True, kw_only=True)
class EliminateTautologicalTypeTestOperation(RepositorySourceReprovedOperation):
    """Remove a type test proved unconditionally true on its scanned subject family."""

    test_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def __post_init__(self) -> None:
        if self.test_line < 1:
            raise ValueError("test_line must be a positive line number")

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = TautologicalTypeTestProof.proved(
            snapshot,
            self.target,
            self.test_line,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


@dataclass(frozen=True, kw_only=True)
class PushTypeTestDispatchOperation(RepositorySourceReprovedOperation):
    """Push one consumer type test on a scanned class family onto a method of that family."""

    test_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    base: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    docstring: str | None = codemod_payload_field(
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
        proof = TypeTestDispatchProof.proved(
            snapshot,
            self.target,
            self.test_line,
            ExplicitBaseSelection(self.base),
            self.method_name,
            self.docstring,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class OwnTypeTestFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    TypeTestDispatchConcept,
    ABC,
):
    """Push an `OWN_TYPE_TEST` site onto its tested class family when proved safe."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "pushing a type test onto its class family needs source context and evidence"
            )
        snapshot = context.execution_snapshot()
        primary = finding.evidence[0]
        target = SourceRewriteTarget(
            file_path=primary.file_path, qualname=primary.symbol
        )
        try:
            _path, _owner, function = TypeTestDispatchProof.locate_function(
                snapshot, target, test_line=primary.line
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        required_tested_symbols = (
            finding.metrics.tested_symbols
            if isinstance(finding.metrics, OwnTypeTestMetrics)
            else ()
        )
        preferred_tested_names = frozenset(
            symbol.rsplit(".", 1)[-1] for symbol in required_tested_symbols
        )
        candidate_lines = tuple(dict.fromkeys(ev.line for ev in finding.evidence))
        line_required_symbols = (
            required_tested_symbols if len(candidate_lines) == 1 else ()
        )
        stopped_evaluations: list[FindingRecipeEvaluation] = []
        for test_line in candidate_lines:
            evaluation = self._evaluate_line(
                finding=finding,
                context=context,
                snapshot=snapshot,
                primary_file_path=primary.file_path,
                primary_symbol=primary.symbol,
                target=target,
                function=function,
                test_line=test_line,
                preferred_tested_names=preferred_tested_names,
                required_tested_symbols=line_required_symbols,
            )
            if evaluation.candidate_recipes:
                return evaluation
            stopped_evaluations.append(evaluation)
        return min(
            stopped_evaluations,
            key=lambda evaluation: NeededInput.priority_rank(evaluation.needs),
        )

    def _evaluate_line(
        self,
        *,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
        snapshot: CodemodSourceSnapshot,
        primary_file_path: str,
        primary_symbol: str,
        target: SourceRewriteTarget,
        function: FunctionNode,
        test_line: int,
        preferred_tested_names: frozenset[str],
        required_tested_symbols: tuple[str, ...],
    ) -> FindingRecipeEvaluation:
        pick = finding.metrics.picked_base
        site = find_dispatch_site(
            function, test_line, preferred_tested_names=preferred_tested_names
        )
        if site is None:
            return self.stopped_evaluation(
                NeedsInput(
                    f"type test at {primary_file_path}:{test_line} is not a pushable dispatch shape",
                    NeededInput.SOURCE_CHANGE,
                )
            )
        tautological = TautologicalTypeTestProof.try_proved(
            snapshot,
            target,
            test_line,
            required_tested_symbols=required_tested_symbols,
        )
        if tautological is not None:
            taut_operation = EliminateTautologicalTypeTestOperation(
                target=target,
                test_line=test_line,
            )
            try:
                taut_recipe = RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{taut_operation.operation_key()}",
                    reason=tautological.rationale(),
                ).with_proved_operation(taut_operation, context)
            except ValueError as error:
                return self.stopped_evaluation(error)
            return self.executable_evaluation(taut_recipe)
        def _probe_existing_methods() -> tuple[str, ...]:
            probe_proof = TypeTestDispatchProof.proved(
                snapshot,
                target,
                test_line,
                SharedAncestorBaseSelection(),
                "__nra_probe_method",
                None,
                required_tested_symbols=required_tested_symbols,
            )
            return probe_proof.matching_existing_methods

        if pick is not None:
            try:
                method_name, docstring = pick.dispatch_method_selection(
                    _probe_existing_methods
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
        else:
            # Verify the site is structurally proved and reuse an exact existing family method first.
            try:
                probe_proof = TypeTestDispatchProof.proved(
                    snapshot,
                    target,
                    test_line,
                    SharedAncestorBaseSelection(),
                    "__nra_probe_method",
                    None,
                    required_tested_symbols=required_tested_symbols,
                )
            except ValueError as error:
                return self.stopped_evaluation(error)
            if probe_proof.matching_existing_methods:
                method_name = probe_proof.matching_existing_methods[0]
                docstring = None
            elif site.is_whole_function and not (
                function.name.startswith("__") and function.name.endswith("__")
            ):
                method_name = function.name
                docstring = ast.get_docstring(function)
            else:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"embedded type test in `{primary_symbol}` can push onto "
                        f"`{probe_proof.base.qualname}`; supply `owner` `{primary_symbol}` with a "
                        "method name and one-line judgement in `--codemod-owner-picks`",
                        NeededInput.OWNER_PICK,
                    )
                )

        try:
            proof = TypeTestDispatchProof.proved(
                snapshot,
                target,
                test_line,
                SharedAncestorBaseSelection(),
                method_name,
                docstring,
                required_tested_symbols=required_tested_symbols,
            )
        except ValueError as error:
            return self.stopped_evaluation(error)

        operation = PushTypeTestDispatchOperation(
            target=target,
            test_line=test_line,
            base=SourceRewriteTarget(
                file_path=proof.base.file_path, qualname=proof.base.qualname
            ),
            method_name=method_name,
            docstring=docstring,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "BoolOpSuffixDispatchSite",
    "BooleanPredicateDispatchSite",
    "ClassDispatchKind",
    "DispatchKind",
    "DispatchSite",
    "EliminateTautologicalTypeTestOperation",
    "InstanceDispatchKind",
    "OwnTypeTestFindingRecipeSynthesizer",
    "ParsedTypeTest",
    "PushTypeTestDispatchOperation",
    "ResolvedTargetArm",
    "ReturningStatementDispatchSite",
    "StatementDispatchSite",
    "TautologicalTypeTestProof",
    "TernaryDispatchSite",
    "TypeTestArm",
    "TypeTestDispatchProof",
    "find_dispatch_site",
)
