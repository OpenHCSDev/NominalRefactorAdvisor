from __future__ import annotations

import ast
import copy
import hashlib
from abc import (
    ABC,
    abstractmethod,
)
from collections import Counter
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import (
    ClassVar,
    Self,
    TypeAlias,
)

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_field_decoders import match_guards
from nominal_refactor_advisor.ast_projection import (
    EFFECTFUL_EXPRESSION_NODES,
    EXIT_STATEMENT_NODES,
    LOOP_CONTROL_NODES,
    SCOPE_DECLARATION_NODES,
    YIELD_EXPRESSION_NODES,
)
from nominal_refactor_advisor.ast_tools import (
    statements_without_docstring,
    walk_function_body_nodes,
)
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation
from nominal_refactor_advisor.codemod_architecture_guards import (
    ArchitectureGuardRule,
    ArchitectureGuardTargetScope,
    ForbiddenDispatchArchitectureGuardConstraint,
)
from nominal_refactor_advisor.codemod_declaration_source import (
    NamedDeclarationSourceAuthority,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceLineSpan,
    SourceSpanReplacement,
    SourceTargetEditor,
)
from nominal_refactor_advisor.codemod_target_selectors import (
    FindingEvidenceTargetSelector,
    SourceIndexTargetSelector,
    TargetSetExpressionSelector,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.lexical_bindings import (
    ImportBoundNameProjection,
    LEXICAL_SCOPE_BINDING_AUTHORITY,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.quoted_reference import (
    DeclaredInterpreter,
    ModuleReferenceScope,
)
from nominal_refactor_advisor.refactor_concepts import AutoRegisterStrategyFamilyConcept
from nominal_refactor_advisor.semantic_descent import (
    AuthorityClaim,
    SemanticAuthorityKind,
)
from nominal_refactor_advisor.source_index import (
    AstTargetDigest,
    AstTargetNode,
    AstTargetNodeKind,
)


def _unparsed_lines(statements: Iterable[ast.stmt]) -> tuple[str, ...]:
    return tuple(
        line
        for statement in statements
        for line in ast.unparse(statement).splitlines()
    )


def _bound_target_names_in_order(target: ast.AST) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()

    def collect(node: ast.AST) -> None:
        match node:
            case ast.Name(id=name):
                if name not in seen:
                    seen.add(name)
                    names.append(name)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for element in elts:
                    collect(element)
            case ast.Starred(value=value):
                collect(value)

    collect(target)
    return tuple(names)


def _parameter_names_of_args(arguments: ast.arguments) -> tuple[str, ...]:
    names = [
        arg.arg
        for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
    ]
    vararg = arguments.vararg
    if vararg is not None:
        names.append(vararg.arg)
    kwarg = arguments.kwarg
    if kwarg is not None:
        names.append(kwarg.arg)
    return tuple(names)


def _free_loaded_names(statements: Iterable[ast.stmt]) -> frozenset[str]:
    """Free variable loads within ``statements``, respecting inner Python scopes."""

    loaded: set[str] = set()

    def walk(node: ast.AST, masked: frozenset[str]) -> None:
        match node:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in masked:
                    loaded.add(name)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for child in (
                    *node.decorator_list,
                    *node.args.defaults,
                    *(item for item in node.args.kw_defaults if item is not None),
                ):
                    walk(child, masked)
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ):
                    annotation = arg.annotation
                    if annotation is not None:
                        walk(annotation, masked)
                returns = node.returns
                if returns is not None:
                    walk(returns, masked)
                inner_masked = (
                    masked
                    | frozenset(_parameter_names_of_args(node.args))
                    | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
                )
                for statement in node.body:
                    walk(statement, inner_masked)
            case ast.Lambda():
                for child in (
                    *node.args.defaults,
                    *(item for item in node.args.kw_defaults if item is not None),
                ):
                    walk(child, masked)
                inner_masked = masked | frozenset(_parameter_names_of_args(node.args))
                walk(node.body, inner_masked)
            case ast.ClassDef():
                for child in (*node.bases, *node.keywords, *node.decorator_list):
                    walk(child, masked)
                inner_masked = masked | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                    node.body
                )
                for statement in node.body:
                    walk(statement, inner_masked)
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                walk(node.generators[0].iter, masked)
                comp_masked = set(masked)
                for index, generator in enumerate(node.generators):
                    if index > 0:
                        walk(generator.iter, frozenset(comp_masked))
                    comp_masked.update(_bound_target_names_in_order(generator.target))
                    for condition in generator.ifs:
                        walk(condition, frozenset(comp_masked))
                frozen_comp = frozenset(comp_masked)
                if isinstance(node, ast.DictComp):
                    walk(node.key, frozen_comp)
                    walk(node.value, frozen_comp)
                else:
                    walk(node.elt, frozen_comp)
            case ast.ExceptHandler():
                exc_type = node.type
                if exc_type is not None:
                    walk(exc_type, masked)
                exc_name = node.name
                handler_masked = (
                    masked | frozenset((exc_name,)) if exc_name else masked
                )
                for statement in node.body:
                    walk(statement, handler_masked)
            case _:
                for child in ast.iter_child_nodes(node):
                    walk(child, masked)

    empty = frozenset[str]()
    for statement in statements:
        walk(statement, empty)
    return frozenset(loaded)


def _merge_ordered(
    first: Iterable[str],
    second: Iterable[str],
    *,
    exclude: frozenset[str],
) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set(exclude)
    for name in (*first, *second):
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return tuple(ordered)


def _definitely_bound_names_in_order(
    statements: Iterable[ast.stmt],
) -> tuple[str, ...]:
    """Locals unconditionally bound on every fall-through path through ``statements``."""

    ordered: list[str] = []
    bound: set[str] = set()

    def record(names: Iterable[str]) -> None:
        for name in names:
            if name not in bound:
                bound.add(name)
                ordered.append(name)

    for statement in statements:
        match statement:
            case ast.Assign(targets=targets):
                for target in targets:
                    record(_bound_target_names_in_order(target))
            case ast.AnnAssign(target=target, value=value) if value is not None:
                record(_bound_target_names_in_order(target))
            case ast.With(items=items, body=body) | ast.AsyncWith(
                items=items, body=body
            ):
                for item in items:
                    optional_vars = item.optional_vars
                    if optional_vars is not None:
                        record(_bound_target_names_in_order(optional_vars))
                record(_definitely_bound_names_in_order(body))
            case ast.If(body=body, orelse=orelse):
                body_terminal = _DispatchExtractor.terminal(body)
                orelse_terminal = _DispatchExtractor.terminal(orelse)
                if body_terminal and not orelse_terminal:
                    record(_definitely_bound_names_in_order(orelse))
                elif orelse_terminal and not body_terminal:
                    record(_definitely_bound_names_in_order(body))
                elif body and orelse:
                    body_bound = _definitely_bound_names_in_order(body)
                    orelse_bound = frozenset(_definitely_bound_names_in_order(orelse))
                    record(name for name in body_bound if name in orelse_bound)
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                if handlers and all(_DispatchExtractor.terminal(h.body) for h in handlers):
                    record(_definitely_bound_names_in_order(body))
                    record(_definitely_bound_names_in_order(orelse))
                record(_definitely_bound_names_in_order(finalbody))
            case ast.Delete(targets=targets):
                removed = frozenset(
                    name
                    for target in targets
                    for name in _bound_target_names_in_order(target)
                )
                if removed:
                    bound.difference_update(removed)
                    ordered = [name for name in ordered if name not in removed]
    return tuple(ordered)


def _analyze_arm_control_flow(
    statements: Iterable[ast.stmt],
    *,
    allow_tail_return_none: bool,
    allow_loop_continue: bool,
    allow_loop_break: bool,
) -> tuple[bool, bool, bool]:
    """Return `(valid, has_continue, has_break)` for non-terminal dispatch arm control flow."""

    has_continue = False
    has_break = False

    def check(node: ast.AST, *, in_nested_loop: bool) -> bool:
        nonlocal has_continue, has_break
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                return True
            case ast.Yield() | ast.YieldFrom():
                return False
            case ast.Return(value=value):
                return allow_tail_return_none and value is None
            case ast.Continue():
                if in_nested_loop:
                    return True
                if not allow_loop_continue:
                    return False
                has_continue = True
                return True
            case ast.Break():
                if in_nested_loop:
                    return True
                if not allow_loop_break:
                    return False
                has_break = True
                return True
            case ast.For(body=body, orelse=orelse) | ast.AsyncFor(
                body=body, orelse=orelse
            ):
                return all(check(child, in_nested_loop=True) for child in body) and all(
                    check(child, in_nested_loop=in_nested_loop) for child in orelse
                )
            case ast.While(body=body, orelse=orelse):
                return all(check(child, in_nested_loop=True) for child in body) and all(
                    check(child, in_nested_loop=in_nested_loop) for child in orelse
                )
            case _:
                return all(
                    check(child, in_nested_loop=in_nested_loop)
                    for child in ast.iter_child_nodes(node)
                )

    valid = all(check(statement, in_nested_loop=False) for statement in statements)
    return valid, has_continue, has_break


def _return_expr_node(expr_source: str) -> ast.Return:
    return ast.Return(value=ast.parse(expr_source, mode="eval").body)


def _rewrite_loop_exits(
    statements: tuple[ast.stmt, ...],
    *,
    continue_return: ast.Return,
    break_return: ast.Return,
) -> tuple[ast.stmt, ...]:
    """Rewrite unenclosed `continue` and `break` statements inside arm bodies into `return` statements."""

    class _Rewriter(ast.NodeTransformer):
        def __init__(self) -> None:
            self._loop_depth = 0

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            return node

        def visit_For(self, node: ast.For) -> ast.AST:
            self._loop_depth += 1
            node.body = [self.visit(stmt) for stmt in node.body]
            self._loop_depth -= 1
            node.orelse = [self.visit(stmt) for stmt in node.orelse]
            return node

        def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
            self._loop_depth += 1
            node.body = [self.visit(stmt) for stmt in node.body]
            self._loop_depth -= 1
            node.orelse = [self.visit(stmt) for stmt in node.orelse]
            return node

        def visit_While(self, node: ast.While) -> ast.AST:
            self._loop_depth += 1
            node.body = [self.visit(stmt) for stmt in node.body]
            self._loop_depth -= 1
            node.orelse = [self.visit(stmt) for stmt in node.orelse]
            return node

        def visit_Continue(self, node: ast.Continue) -> ast.AST:
            if self._loop_depth == 0:
                return ast.copy_location(copy.deepcopy(continue_return), node)
            return node

        def visit_Break(self, node: ast.Break) -> ast.AST:
            if self._loop_depth == 0:
                return ast.copy_location(copy.deepcopy(break_return), node)
            return node

    rewriter = _Rewriter()
    return tuple(
        rewriter.visit(copy.deepcopy(statement))
        for statement in statements
    )


def _has_control_escape(statements: Iterable[ast.stmt]) -> bool:
    """Return whether any statement escapes this block via return/yield, or via an unenclosed break/continue."""

    valid, _has_continue, _has_break = _analyze_arm_control_flow(
        statements,
        allow_tail_return_none=False,
        allow_loop_continue=False,
        allow_loop_break=False,
    )
    return not valid


def _conditional_expr_assignment(
    statement: ast.stmt,
) -> tuple[str, ast.IfExp] | None:
    match statement:
        case ast.Assign(targets=[ast.Name(id=target_name)], value=ast.IfExp() as expr):
            return target_name, expr
        case ast.AnnAssign(
            target=ast.Name(id=target_name),
            annotation=annotation,
            value=ast.IfExp() as expr,
        ):
            return f"{target_name}: {ast.unparse(annotation)}", expr
    return None


@dataclass(frozen=True)
class DispatchAxis:
    """Bound-name-rooted chain of attribute loads (optionally ending in `.get('key')`) selecting a dispatch case."""

    root_name: str
    attribute_path: tuple[str, ...]
    mapping_key: str | None = None

    @classmethod
    def decoded(
        cls,
        expression: ast.expr,
        root_names: Iterable[str],
    ) -> DispatchAxis | None:
        mapping_key: str | None = None
        current = expression
        match current:
            case ast.Call(
                func=ast.Attribute(value=receiver, attr="get"),
                args=[ast.Constant(value=str() as key)],
                keywords=[],
            ):
                mapping_key = key
                current = receiver
        attribute_path: list[str] = []
        while isinstance(current, ast.Attribute):
            attribute_path.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        allowed = (
            root_names
            if isinstance(root_names, frozenset)
            else frozenset(root_names)
        )
        if current.id not in allowed:
            return None
        return cls(
            current.id,
            tuple(reversed(attribute_path)),
            mapping_key=mapping_key,
        )

    def selects(self, expression: ast.expr) -> bool:
        return self.decoded(expression, frozenset((self.root_name,))) == self

    @property
    def expression(self) -> ast.expr:
        expression: ast.expr = ast.Name(id=self.root_name, ctx=ast.Load())
        for attribute in self.attribute_path:
            expression = ast.Attribute(value=expression, attr=attribute, ctx=ast.Load())
        if self.mapping_key is not None:
            expression = ast.Call(
                func=ast.Attribute(value=expression, attr="get", ctx=ast.Load()),
                args=[ast.Constant(value=self.mapping_key)],
                keywords=[],
            )
        return expression

    @property
    def source(self) -> str:
        return ast.unparse(self.expression)


@dataclass(frozen=True)
class DispatchPolymorphismArm:
    """One branch body and every literal that selects it."""

    is_guarded: ClassVar[bool] = False

    literals: tuple[ast.Constant, ...]
    statements: tuple[ast.stmt, ...]

    @property
    def cases(self) -> tuple[DispatchPolymorphismCase, ...]:
        return tuple(DispatchPolymorphismCase(literal, self) for literal in self.literals)

    def guard_return_statements(self) -> tuple[ast.stmt, ...]:
        return ()

    def guard_loaded_names(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class GuardedDispatchPolymorphismArm(DispatchPolymorphismArm):
    """One branch body guarded by an additional side-effect-preserving predicate."""

    is_guarded: ClassVar[bool] = True

    guard: ast.expr

    def guard_return_statements(self) -> tuple[ast.stmt, ...]:
        return (ast.Return(value=self.guard),)

    def guard_loaded_names(self) -> frozenset[str]:
        return _free_loaded_names((ast.Expr(value=self.guard),))


@dataclass(frozen=True)
class DispatchPolymorphismCase:
    """One literal dispatch case lifted into a concrete strategy class.

    The first literal of an arm owns the arm's body; every further literal
    of the same arm is a subclass of that leaf that only declares its key.
    """

    literal: ast.Constant
    arm: DispatchPolymorphismArm

    @property
    def registry_key(self) -> str | int | float:
        value = self.literal.value
        if not isinstance(value, str | int | float):
            raise NeedsInput(
                f"Unsupported dispatch registry key {value!r}",
                NeededInput.OPERATION,
            )
        return value

    @property
    def literal_source(self) -> str:
        return ast.unparse(self.literal)

    def class_name_for(self, base_name: str) -> str:
        case_name = CLASS_NAME_ALGEBRA.pascal_identifier(str(self.registry_key))
        if not case_name or not case_name.isidentifier():
            digest = hashlib.blake2s(
                self.literal_source.encode("utf-8"),
                digest_size=3,
            ).hexdigest()
            case_name = f"Case{case_name or 'Value'}{digest}"
        return f"{case_name}{base_name}"

    def disambiguated_class_name_for(self, base_name: str) -> str:
        case_name = CLASS_NAME_ALGEBRA.pascal_identifier(str(self.registry_key))
        digest = hashlib.blake2s(
            self.literal_source.encode("utf-8"),
            digest_size=3,
        ).hexdigest()
        prefix = (
            case_name
            if case_name and case_name.isidentifier()
            else f"Case{case_name or 'Value'}"
        )
        return f"{prefix}{digest}{base_name}"


DispatchPolymorphismCases: TypeAlias = tuple[DispatchPolymorphismCase, ...]


class DispatchCallSiteFraming(ABC):
    """How a replaced dispatch site frames its generated call lines."""

    @abstractmethod
    def frame(self, lines: tuple[str, ...]) -> tuple[str, ...]:
        raise NotImplementedError


@dataclass(frozen=True)
class DirectCallSiteFraming(DispatchCallSiteFraming):
    """Emit the dispatch call directly at the replaced statement's indentation."""

    def frame(self, lines: tuple[str, ...]) -> tuple[str, ...]:
        return lines


@dataclass(frozen=True)
class ElifElseCallSiteFraming(DispatchCallSiteFraming):
    """Wrap an extracted `elif` dispatch tail inside an `else:` branch."""

    def frame(self, lines: tuple[str, ...]) -> tuple[str, ...]:
        return ("else:", *(f"    {line}" for line in lines))


class DispatchControlFlow(ABC):
    """How a non-terminal dispatch arm returns control (and optional loop-break signal) to the host."""

    @abstractmethod
    def void_case_exit_lines(self) -> tuple[str, ...]:
        raise NotImplementedError

    @abstractmethod
    def assign_case_exit_lines(self, return_expr: str) -> tuple[str, ...]:
        raise NotImplementedError

    @abstractmethod
    def void_invoke_lines(self, call_expr: str) -> tuple[str, ...]:
        raise NotImplementedError

    @abstractmethod
    def assign_invoke_lines(
        self,
        call_expr: str,
        target_source: str,
    ) -> tuple[str, ...]:
        raise NotImplementedError

    @abstractmethod
    def void_continue_return(self) -> ast.Return:
        raise NotImplementedError

    @abstractmethod
    def assign_continue_return(self, return_expr: str) -> ast.Return:
        raise NotImplementedError

    @abstractmethod
    def void_break_return(self) -> ast.Return:
        raise NotImplementedError

    @abstractmethod
    def assign_break_return(self, return_expr: str) -> ast.Return:
        raise NotImplementedError


@dataclass(frozen=True)
class DirectControlFlow(DispatchControlFlow):
    """Direct void or assigning call without loop-break signaling."""

    def void_case_exit_lines(self) -> tuple[str, ...]:
        return ()

    def assign_case_exit_lines(self, return_expr: str) -> tuple[str, ...]:
        return (f"        return {return_expr}",)

    def void_invoke_lines(self, call_expr: str) -> tuple[str, ...]:
        return (call_expr,)

    def assign_invoke_lines(
        self,
        call_expr: str,
        target_source: str,
    ) -> tuple[str, ...]:
        return (f"{target_source} = {call_expr}",)

    def void_continue_return(self) -> ast.Return:
        return ast.Return(value=None)

    def assign_continue_return(self, return_expr: str) -> ast.Return:
        return _return_expr_node(return_expr)

    def void_break_return(self) -> ast.Return:
        return ast.Return(value=None)

    def assign_break_return(self, return_expr: str) -> ast.Return:
        return _return_expr_node(return_expr)


@dataclass(frozen=True)
class LoopBreakControlFlow(DispatchControlFlow):
    """Loop dispatch call that propagates `break` via a leading boolean return value."""

    break_binding: str

    def void_case_exit_lines(self) -> tuple[str, ...]:
        return ("        return False",)

    def assign_case_exit_lines(self, return_expr: str) -> tuple[str, ...]:
        return (f"        return (False, {return_expr})",)

    def void_invoke_lines(self, call_expr: str) -> tuple[str, ...]:
        return (
            f"if {call_expr}:",
            "    break",
        )

    def assign_invoke_lines(
        self,
        call_expr: str,
        target_source: str,
    ) -> tuple[str, ...]:
        return (
            f"{self.break_binding}, {target_source} = {call_expr}",
            f"if {self.break_binding}:",
            "    break",
        )

    def void_continue_return(self) -> ast.Return:
        return _return_expr_node("False")

    def assign_continue_return(self, return_expr: str) -> ast.Return:
        return _return_expr_node(f"(False, {return_expr})")

    def void_break_return(self) -> ast.Return:
        return _return_expr_node("True")

    def assign_break_return(self, return_expr: str) -> ast.Return:
        return _return_expr_node(f"(True, {return_expr})")


@dataclass(frozen=True)
class DispatchPolymorphismExtraction(ABC):
    """AST-derived dispatch data for one mechanically convertible function."""

    arms: tuple[DispatchPolymorphismArm, ...]
    fallback_statements: tuple[ast.stmt, ...]
    replaced_statements: tuple[ast.stmt, ...]
    captured_locals: tuple[str, ...]
    call_site_framing: DispatchCallSiteFraming = field(
        default=DirectCallSiteFraming(),
        kw_only=True,
    )
    control_flow: DispatchControlFlow = field(
        default=DirectControlFlow(),
        kw_only=True,
    )

    @property
    def cases(self) -> DispatchPolymorphismCases:
        return tuple(case for arm in self.arms for case in arm.cases)

    def case_statement_lines(
        self,
        statements: tuple[ast.stmt, ...],
    ) -> tuple[str, ...]:
        body_lines = tuple(f"        {line}" for line in _unparsed_lines(statements))
        if statements and isinstance(statements[-1], EXIT_STATEMENT_NODES):
            return body_lines
        return (
            *body_lines,
            *self.control_flow.void_case_exit_lines(),
        )

    def extra_base_lines(self, *, matches_signature: str) -> tuple[str, ...]:
        del matches_signature
        return ()

    def extra_case_lines(
        self,
        arm: DispatchPolymorphismArm,
        *,
        matches_signature: str,
        rewrite_statements: Callable[[tuple[ast.stmt, ...]], tuple[ast.stmt, ...]],
    ) -> tuple[str, ...]:
        del arm, matches_signature, rewrite_statements
        return ()

    def with_scope_return(self) -> DispatchPolymorphismExtraction:
        return self

    def with_elif_else_framing(self) -> DispatchPolymorphismExtraction:
        return replace(self, call_site_framing=ElifElseCallSiteFraming())

    @abstractmethod
    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        raise NotImplementedError


@dataclass(frozen=True)
class TerminalDispatchExtraction(DispatchPolymorphismExtraction):
    """Terminal dispatch where every arm and the fallback return or raise."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        fallback_lines = _unparsed_lines(self.fallback_statements)
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            f"if {case_type_binding} is None:",
            *(f"    {line}" for line in fallback_lines),
            f"return {case_type_binding}().{method_name}({call_arguments})",
        )


class _GuardedDispatchMatchesMixin(DispatchPolymorphismExtraction):
    """Shared `matches(...)` protocol for guarded dispatch extractions."""

    def extra_base_lines(self, *, matches_signature: str) -> tuple[str, ...]:
        return (
            "",
            f"    {matches_signature}:",
            "        return True",
        )

    def extra_case_lines(
        self,
        arm: DispatchPolymorphismArm,
        *,
        matches_signature: str,
        rewrite_statements: Callable[[tuple[ast.stmt, ...]], tuple[ast.stmt, ...]],
    ) -> tuple[str, ...]:
        guard_statements = arm.guard_return_statements()
        if not guard_statements:
            return ()
        rewritten = rewrite_statements(guard_statements)
        return (
            "",
            f"    {matches_signature}:",
            *(f"        {line}" for line in _unparsed_lines(rewritten)),
        )


@dataclass(frozen=True)
class GuardedTerminalDispatchExtraction(_GuardedDispatchMatchesMixin):
    """Terminal dispatch whose arms may require a per-case predicate guard."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        lines = [
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            (
                f"if {case_type_binding} is not None and "
                f"{case_type_binding}().matches({call_arguments}):"
            ),
            f"    return {case_type_binding}().{method_name}({call_arguments})",
        ]
        if self.fallback_statements:
            lines.extend(_unparsed_lines(self.fallback_statements))
        return tuple(lines)


@dataclass(frozen=True)
class GuardedVoidDispatchExtraction(_GuardedDispatchMatchesMixin):
    """Side-effect dispatch whose arms may require a per-case predicate guard."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            (
                f"if {case_type_binding} is not None and "
                f"{case_type_binding}().matches({call_arguments}):"
            ),
            *(f"    {line}" for line in self.control_flow.void_invoke_lines(call_expr)),
        )


@dataclass(frozen=True)
class GuardedFallbackVoidDispatchExtraction(_GuardedDispatchMatchesMixin):
    """Guarded side-effect dispatch with an inline fallback when no guarded case matches."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        fallback_lines = _unparsed_lines(self.fallback_statements)
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            (
                f"if {case_type_binding} is not None and "
                f"{case_type_binding}().matches({call_arguments}):"
            ),
            *(f"    {line}" for line in self.control_flow.void_invoke_lines(call_expr)),
            "else:",
            *(f"    {line}" for line in fallback_lines),
        )


@dataclass(frozen=True)
class ConditionalExprDispatchExtraction(DispatchPolymorphismExtraction):
    """Single-name assignment from a nested conditional-expression literal dispatch."""

    target_lhs: str
    fallback_source: str

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            (
                f"{self.target_lhs} = {self.fallback_source} if {case_type_binding} is None "
                f"else {case_type_binding}().{method_name}({call_arguments})"
            ),
        )


@dataclass(frozen=True)
class VoidDispatchExtraction(DispatchPolymorphismExtraction):
    """Side-effect dispatch with no fallback and no local bindings escaping."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            f"if {case_type_binding} is not None:",
            *(f"    {line}" for line in self.control_flow.void_invoke_lines(call_expr)),
        )


@dataclass(frozen=True)
class FallbackVoidDispatchExtraction(DispatchPolymorphismExtraction):
    """Side-effect dispatch with an inline fallback branch and no escaping locals."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        fallback_lines = _unparsed_lines(self.fallback_statements)
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            f"if {case_type_binding} is None:",
            *(f"    {line}" for line in fallback_lines),
            "else:",
            *(f"    {line}" for line in self.control_flow.void_invoke_lines(call_expr)),
        )


@dataclass(frozen=True)
class AssigningDispatchExtraction(DispatchPolymorphismExtraction):
    """Non-terminal dispatch whose arms return one or more reassigned local targets."""

    assigned_names: tuple[str, ...]

    @property
    def target_source(self) -> str:
        return ", ".join(self.assigned_names)

    @property
    def return_expression_source(self) -> str:
        if len(self.assigned_names) == 1:
            return self.assigned_names[0]
        return f"({self.target_source})"

    def case_statement_lines(
        self,
        statements: tuple[ast.stmt, ...],
    ) -> tuple[str, ...]:
        body_lines = tuple(f"        {line}" for line in _unparsed_lines(statements))
        if statements and isinstance(statements[-1], EXIT_STATEMENT_NODES):
            return body_lines
        return (
            *body_lines,
            *self.control_flow.assign_case_exit_lines(self.return_expression_source),
        )


@dataclass(frozen=True)
class YieldDispatchExtraction(DispatchPolymorphismExtraction):
    """Generator dispatch where arms yield values and the host delegates via `yield from`."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        if self.fallback_statements:
            fallback_lines = _unparsed_lines(self.fallback_statements)
            return (
                f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
                f"if {case_type_binding} is None:",
                *(f"    {line}" for line in fallback_lines),
                "else:",
                f"    yield from {case_type_binding}().{method_name}({call_arguments})",
            )
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            f"if {case_type_binding} is not None:",
            f"    yield from {case_type_binding}().{method_name}({call_arguments})",
        )

    def with_scope_return(self) -> DispatchPolymorphismExtraction:
        return ReturningYieldDispatchExtraction(
            arms=self.arms,
            fallback_statements=self.fallback_statements,
            replaced_statements=self.replaced_statements,
            captured_locals=self.captured_locals,
        )


@dataclass(frozen=True)
class ReturningYieldDispatchExtraction(YieldDispatchExtraction):
    """Terminal generator dispatch inside an enclosing branch where execution must return after `yield from`."""

    def with_scope_return(self) -> DispatchPolymorphismExtraction:
        return self

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        return (
            *super().dispatch_call_lines(
                case_type_binding=case_type_binding,
                base_name=base_name,
                axis_source=axis_source,
                method_name=method_name,
                call_arguments=call_arguments,
            ),
            "return",
        )


@dataclass(frozen=True)
class GuardedAssigningDispatchExtraction(AssigningDispatchExtraction):
    """Assigning dispatch with no fallback, updating already-bound targets on hit."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            f"if {case_type_binding} is not None:",
            *(
                f"    {line}"
                for line in self.control_flow.assign_invoke_lines(call_expr, self.target_source)
            ),
        )


@dataclass(frozen=True)
class FallbackAssigningDispatchExtraction(AssigningDispatchExtraction):
    """Assigning dispatch with an inline fallback binding the same targets."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        fallback_lines = _unparsed_lines(self.fallback_statements)
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            f"if {case_type_binding} is None:",
            *(f"    {line}" for line in fallback_lines),
            "else:",
            *(
                f"    {line}"
                for line in self.control_flow.assign_invoke_lines(call_expr, self.target_source)
            ),
        )


@dataclass(frozen=True)
class MatchedGuardedAssigningDispatchExtraction(
    _GuardedDispatchMatchesMixin,
    AssigningDispatchExtraction,
):
    """Guarded assigning dispatch with no fallback, updating already-bound targets on guarded match."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            (
                f"if {case_type_binding} is not None and "
                f"{case_type_binding}().matches({call_arguments}):"
            ),
            *(
                f"    {line}"
                for line in self.control_flow.assign_invoke_lines(call_expr, self.target_source)
            ),
        )


@dataclass(frozen=True)
class GuardedFallbackAssigningDispatchExtraction(
    _GuardedDispatchMatchesMixin,
    AssigningDispatchExtraction,
):
    """Guarded assigning dispatch with an inline fallback binding the same targets."""

    def dispatch_call_lines(
        self,
        *,
        case_type_binding: str,
        base_name: str,
        axis_source: str,
        method_name: str,
        call_arguments: str,
    ) -> tuple[str, ...]:
        fallback_lines = _unparsed_lines(self.fallback_statements)
        call_expr = f"{case_type_binding}().{method_name}({call_arguments})"
        return (
            f"{case_type_binding} = {base_name}.__registry__.get({axis_source})",
            (
                f"if {case_type_binding} is not None and "
                f"{case_type_binding}().matches({call_arguments}):"
            ),
            *(
                f"    {line}"
                for line in self.control_flow.assign_invoke_lines(call_expr, self.target_source)
            ),
            "else:",
            *(f"    {line}" for line in fallback_lines),
        )


@dataclass(frozen=True)
class _DispatchScope:
    """One statement block (function top level, for loop, or try body) searched for a dispatch."""

    statements: tuple[ast.stmt, ...]
    enclosing_prefix_bound_order: tuple[str, ...]
    enclosing_all_prefix_bound: frozenset[str]
    enclosing_outside_statements: tuple[ast.stmt, ...]
    enclosing_outside_loads: frozenset[str]
    allows_terminal: bool
    allows_yield_loop_tail: bool = False
    in_loop: bool = False

    def finalize_extraction(
        self,
        extraction: DispatchPolymorphismExtraction,
    ) -> DispatchPolymorphismExtraction:
        return extraction


@dataclass(frozen=True)
class _ReturningDispatchScope(_DispatchScope):
    """Terminal `if` scope with trailing statements after it, requiring generator dispatches to return."""

    def finalize_extraction(
        self,
        extraction: DispatchPolymorphismExtraction,
    ) -> DispatchPolymorphismExtraction:
        return extraction.with_scope_return()


@dataclass(frozen=True)
class _ElifTailDispatchScope(_DispatchScope):
    """Trailing `elif` dispatch chain inside an outer non-axis `if`/`elif`, rewritten under `else:`."""

    def finalize_extraction(
        self,
        extraction: DispatchPolymorphismExtraction,
    ) -> DispatchPolymorphismExtraction:
        return extraction.with_elif_else_framing()


@dataclass(frozen=True, kw_only=True)
class _DispatchExtractor:
    """Strict recognizer for literal branch functions convertible to strategies.

    Supports terminal, void, and assigning literal dispatches rooted at a
    function parameter or a definitely-bound prefix local, either at function
    top level or inside a single top-level ``for`` loop.
    """

    node: ast.FunctionDef
    axis: DispatchAxis

    @classmethod
    def compared_expressions(cls, node: ast.FunctionDef) -> tuple[ast.expr, ...]:
        return tuple(
            expression
            for statement in node.body
            for expression in cls.compared_expressions_within(statement)
        )

    @staticmethod
    def compared_expressions_within(statement: ast.stmt) -> tuple[ast.expr, ...]:
        return tuple(
            expression
            for child in walk_function_body_nodes([statement])
            for expression in (
                (child.left, *child.comparators)
                if isinstance(child, ast.Compare)
                else (child.subject,)
                if isinstance(child, ast.Match)
                else ()
            )
        )

    def extract(self) -> DispatchPolymorphismExtraction | None:
        if self.unsupported_signature:
            return None
        for scope in self._candidate_scopes():
            extraction = self._extract_from_scope(scope)
            if extraction is not None:
                registry_keys = tuple(case.registry_key for case in extraction.cases)
                if len(registry_keys) >= 2 and len(frozenset(registry_keys)) == len(
                    registry_keys
                ):
                    return extraction
        return None

    def _candidate_scopes(self) -> tuple[_DispatchScope, ...]:
        scopes: list[_DispatchScope] = []
        param_set = frozenset(self.parameter_names)
        self._collect_scopes(
            statements=self.executable_body,
            enclosing_prefix_bound_order=(),
            enclosing_all_prefix_bound=frozenset(),
            enclosing_outside_statements=(),
            enclosing_outside_loads=frozenset(),
            allows_terminal=True,
            allows_yield_loop_tail=False,
            in_loop=False,
            param_set=param_set,
            scopes=scopes,
            scope_cls=_DispatchScope,
        )
        return tuple(scopes)

    @staticmethod
    def _is_elif_continuation(parent_if: ast.If) -> ast.If | None:
        if len(parent_if.orelse) == 1:
            candidate = parent_if.orelse[0]
            if (
                isinstance(candidate, ast.If)
                and candidate.col_offset == parent_if.col_offset
            ):
                return candidate
        return None

    def _collect_scopes(
        self,
        *,
        statements: tuple[ast.stmt, ...],
        enclosing_prefix_bound_order: tuple[str, ...],
        enclosing_all_prefix_bound: frozenset[str],
        enclosing_outside_statements: tuple[ast.stmt, ...],
        enclosing_outside_loads: frozenset[str],
        allows_terminal: bool,
        allows_yield_loop_tail: bool,
        in_loop: bool,
        param_set: frozenset[str],
        scopes: list[_DispatchScope],
        scope_cls: type[_DispatchScope],
    ) -> None:
        scopes.append(
            scope_cls(
                statements=statements,
                enclosing_prefix_bound_order=enclosing_prefix_bound_order,
                enclosing_all_prefix_bound=enclosing_all_prefix_bound,
                enclosing_outside_statements=enclosing_outside_statements,
                enclosing_outside_loads=enclosing_outside_loads,
                allows_terminal=allows_terminal,
                allows_yield_loop_tail=allows_yield_loop_tail,
                in_loop=in_loop,
            )
        )
        for index, statement in enumerate(statements):
            before = statements[:index]
            after = statements[index + 1 :]
            before_order = _merge_ordered(
                enclosing_prefix_bound_order,
                _definitely_bound_names_in_order(before),
                exclude=param_set,
            )
            before_all = enclosing_all_prefix_bound | (
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(before) - param_set
            )
            after_loads = enclosing_outside_loads | _free_loaded_names(after)
            match statement:
                case ast.For(target=target, body=loop_body, orelse=loop_orelse) | ast.AsyncFor(
                    target=target, body=loop_body, orelse=loop_orelse
                ):
                    after_loop = (*after, *loop_orelse)
                    loop_targets = _bound_target_names_in_order(target)
                    loop_order = _merge_ordered(
                        before_order,
                        loop_targets,
                        exclude=param_set,
                    )
                    loop_all = before_all | (frozenset(loop_targets) - param_set)
                    self._collect_scopes(
                        statements=tuple(loop_body),
                        enclosing_prefix_bound_order=loop_order,
                        enclosing_all_prefix_bound=loop_all,
                        enclosing_outside_statements=(
                            *enclosing_outside_statements,
                            *before,
                            *after_loop,
                        ),
                        enclosing_outside_loads=enclosing_outside_loads
                        | _free_loaded_names(after_loop),
                        allows_terminal=False,
                        allows_yield_loop_tail=True,
                        in_loop=True,
                        param_set=param_set,
                        scopes=scopes,
                        scope_cls=_DispatchScope,
                    )
                    if loop_orelse:
                        self._collect_scopes(
                            statements=tuple(loop_orelse),
                            enclosing_prefix_bound_order=before_order,
                            enclosing_all_prefix_bound=before_all
                            | (
                                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(loop_body)
                                - param_set
                            ),
                            enclosing_outside_statements=(
                                *enclosing_outside_statements,
                                *before,
                                *loop_body,
                                *after,
                            ),
                            enclosing_outside_loads=after_loads,
                            allows_terminal=allows_terminal and not after,
                            allows_yield_loop_tail=allows_yield_loop_tail and not after,
                            in_loop=in_loop,
                            param_set=param_set,
                            scopes=scopes,
                            scope_cls=_DispatchScope,
                        )
                case ast.While(test=while_test, body=loop_body, orelse=loop_orelse):
                    after_loop = (*after, *loop_orelse)
                    self._collect_scopes(
                        statements=tuple(loop_body),
                        enclosing_prefix_bound_order=before_order,
                        enclosing_all_prefix_bound=before_all,
                        enclosing_outside_statements=(
                            *enclosing_outside_statements,
                            *before,
                            ast.Expr(value=while_test),
                            *after_loop,
                        ),
                        enclosing_outside_loads=enclosing_outside_loads
                        | _free_loaded_names((ast.Expr(value=while_test), *after_loop)),
                        allows_terminal=False,
                        allows_yield_loop_tail=True,
                        in_loop=True,
                        param_set=param_set,
                        scopes=scopes,
                        scope_cls=_DispatchScope,
                    )
                    if loop_orelse:
                        self._collect_scopes(
                            statements=tuple(loop_orelse),
                            enclosing_prefix_bound_order=before_order,
                            enclosing_all_prefix_bound=before_all
                            | (
                                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(loop_body)
                                - param_set
                            ),
                            enclosing_outside_statements=(
                                *enclosing_outside_statements,
                                *before,
                                ast.Expr(value=while_test),
                                *loop_body,
                                *after,
                            ),
                            enclosing_outside_loads=after_loads,
                            allows_terminal=allows_terminal and not after,
                            allows_yield_loop_tail=allows_yield_loop_tail and not after,
                            in_loop=in_loop,
                            param_set=param_set,
                            scopes=scopes,
                            scope_cls=_DispatchScope,
                        )
                case ast.With(items=items, body=with_body) | ast.AsyncWith(
                    items=items, body=with_body
                ):
                    with_targets = tuple(
                        name
                        for item in items
                        for name in (
                            _bound_target_names_in_order(item.optional_vars)
                            if isinstance(item.optional_vars, ast.expr)
                            else ()
                        )
                    )
                    with_order = _merge_ordered(
                        before_order,
                        with_targets,
                        exclude=param_set,
                    )
                    with_all = before_all | (frozenset(with_targets) - param_set)
                    item_exprs = tuple(ast.Expr(value=item.context_expr) for item in items)
                    self._collect_scopes(
                        statements=tuple(with_body),
                        enclosing_prefix_bound_order=with_order,
                        enclosing_all_prefix_bound=with_all,
                        enclosing_outside_statements=(
                            *enclosing_outside_statements,
                            *before,
                            *item_exprs,
                            *after,
                        ),
                        enclosing_outside_loads=after_loads,
                        allows_terminal=allows_terminal and not after,
                        allows_yield_loop_tail=allows_yield_loop_tail and not after,
                        in_loop=in_loop,
                        param_set=param_set,
                        scopes=scopes,
                        scope_cls=_DispatchScope,
                    )
                case ast.Try(
                    body=try_body,
                    handlers=handlers,
                    orelse=try_orelse,
                    finalbody=try_finalbody,
                ) if not try_orelse:
                    handler_stmts = tuple(
                        h_stmt
                        for handler in handlers
                        for h_stmt in handler.body
                    )
                    final_stmts = tuple(try_finalbody)
                    self._collect_scopes(
                        statements=tuple(try_body),
                        enclosing_prefix_bound_order=before_order,
                        enclosing_all_prefix_bound=before_all,
                        enclosing_outside_statements=(
                            *enclosing_outside_statements,
                            *before,
                            *after,
                            *handler_stmts,
                            *final_stmts,
                        ),
                        enclosing_outside_loads=enclosing_outside_loads
                        | _free_loaded_names((*after, *handler_stmts, *final_stmts)),
                        allows_terminal=allows_terminal
                        and not after
                        and not final_stmts,
                        allows_yield_loop_tail=allows_yield_loop_tail
                        and not after
                        and not final_stmts,
                        in_loop=in_loop,
                        param_set=param_set,
                        scopes=scopes,
                        scope_cls=_DispatchScope,
                    )
                case ast.If():
                    prior_branch_stmts: list[ast.stmt] = []
                    current_if: ast.If = statement
                    while True:
                        test_stmt = ast.Expr(value=current_if.test)
                        next_elif = self._is_elif_continuation(current_if)
                        remaining_siblings: tuple[ast.stmt, ...] = (
                            tuple(current_if.orelse) if current_if.orelse else ()
                        )
                        body_tuple = tuple(current_if.body)
                        body_is_terminal_guard = (
                            allows_terminal
                            and not current_if.orelse
                            and not prior_branch_stmts
                            and self.terminal(body_tuple)
                            and not self.selects_axis_within((test_stmt,))
                        )
                        branch_allows_terminal = (
                            True
                            if body_is_terminal_guard
                            else (allows_terminal and not after)
                        )
                        branch_scope_cls = (
                            _ReturningDispatchScope
                            if (body_is_terminal_guard and after)
                            else _DispatchScope
                        )
                        self._collect_scopes(
                            statements=body_tuple,
                            enclosing_prefix_bound_order=before_order,
                            enclosing_all_prefix_bound=before_all,
                            enclosing_outside_statements=(
                                *enclosing_outside_statements,
                                *before,
                                *prior_branch_stmts,
                                test_stmt,
                                *remaining_siblings,
                                *after,
                            ),
                            enclosing_outside_loads=after_loads,
                            allows_terminal=branch_allows_terminal,
                            allows_yield_loop_tail=allows_yield_loop_tail
                            and not after,
                            in_loop=in_loop,
                            param_set=param_set,
                            scopes=scopes,
                            scope_cls=branch_scope_cls,
                        )
                        prior_branch_stmts.append(test_stmt)
                        prior_branch_stmts.extend(body_tuple)
                        if next_elif is not None:
                            if not self.selects_axis_within(
                                (*enclosing_outside_statements, *before, *prior_branch_stmts)
                            ):
                                scopes.append(
                                    _ElifTailDispatchScope(
                                        statements=(next_elif,),
                                        enclosing_prefix_bound_order=before_order,
                                        enclosing_all_prefix_bound=before_all,
                                        enclosing_outside_statements=(
                                            *enclosing_outside_statements,
                                            *before,
                                            *prior_branch_stmts,
                                            *after,
                                        ),
                                        enclosing_outside_loads=after_loads,
                                        allows_terminal=allows_terminal and not after,
                                        allows_yield_loop_tail=allows_yield_loop_tail
                                        and not after,
                                        in_loop=in_loop,
                                    )
                                )
                            current_if = next_elif
                            continue
                        if current_if.orelse:
                            self._collect_scopes(
                                statements=tuple(current_if.orelse),
                                enclosing_prefix_bound_order=before_order,
                                enclosing_all_prefix_bound=before_all,
                                enclosing_outside_statements=(
                                    *enclosing_outside_statements,
                                    *before,
                                    *prior_branch_stmts,
                                    *after,
                                ),
                                enclosing_outside_loads=after_loads,
                                allows_terminal=allows_terminal and not after,
                                allows_yield_loop_tail=allows_yield_loop_tail
                                and not after,
                                in_loop=in_loop,
                                param_set=param_set,
                                scopes=scopes,
                                scope_cls=_DispatchScope,
                            )
                        break

    def _dispatch_index_in(self, statements: tuple[ast.stmt, ...]) -> int | None:
        for index, statement in enumerate(statements):
            if isinstance(statement, ast.If) and (
                self.disjunctive_guarded_arms(statement.test)
                or self.negated_test_literals(statement.test)
            ):
                return index
            if isinstance(statement, ast.Match) and self.axis.selects(
                statement.subject
            ):
                return index
            conditional = _conditional_expr_assignment(statement)
            if conditional is not None and self.test_literals(conditional[1].test):
                return index
        return None

    def _extract_from_scope(
        self,
        scope: _DispatchScope,
    ) -> DispatchPolymorphismExtraction | None:
        dispatch_index = self._dispatch_index_in(scope.statements)
        if dispatch_index is None:
            return None
        prefix_statements = scope.statements[:dispatch_index]
        if self.selects_axis_within(scope.enclosing_outside_statements):
            return None
        if self.selects_axis_within(prefix_statements):
            return None
        param_set = frozenset(self.parameter_names)
        prefix_bound_order = _merge_ordered(
            scope.enclosing_prefix_bound_order,
            _definitely_bound_names_in_order(prefix_statements),
            exclude=param_set,
        )
        prefix_definitely_bound = frozenset(prefix_bound_order)
        prefix_all_bound = scope.enclosing_all_prefix_bound | (
            LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prefix_statements) - param_set
        )
        if (
            self.axis.root_name not in param_set
            and self.axis.root_name not in prefix_definitely_bound
        ):
            return None
        dispatch_body = scope.statements[dispatch_index:]
        if self.has_yield:
            if not scope.allows_terminal and not scope.allows_yield_loop_tail:
                return None
            if scope.allows_terminal:
                for yield_extractor in (
                    self._terminal_yield_branch_extraction,
                    self._terminal_yield_sequential_guard_extraction,
                ):
                    extraction = yield_extractor(
                        dispatch_body,
                        prefix_bound_order,
                        prefix_definitely_bound,
                        prefix_all_bound,
                    )
                    if extraction is not None:
                        return scope.finalize_extraction(extraction)
            extraction = self._terminal_yield_match_extraction(
                dispatch_body,
                prefix_bound_order,
                prefix_definitely_bound,
                prefix_all_bound,
                outside_loads=scope.enclosing_outside_loads,
                allow_return_empty=scope.allows_terminal,
                allow_continue_empty=scope.allows_yield_loop_tail,
            )
            if extraction is not None:
                return scope.finalize_extraction(extraction)
            return None
        if scope.allows_terminal:
            for extractor in (
                self._terminal_branch_extraction,
                self._terminal_match_extraction,
                self._terminal_sequential_guard_extraction,
            ):
                extraction = extractor(
                    dispatch_body,
                    prefix_bound_order,
                    prefix_definitely_bound,
                    prefix_all_bound,
                )
                if extraction is not None:
                    return scope.finalize_extraction(extraction)
        loop_prefix_loads = (
            frozenset[str]()
            if scope.allows_terminal
            else _free_loaded_names(prefix_statements)
        )
        outside_loads = scope.enclosing_outside_loads | loop_prefix_loads
        for non_terminal_extractor in (
            self._non_terminal_branch_extraction,
            self._non_terminal_match_extraction,
            self._non_terminal_conditional_expr_extraction,
        ):
            extraction = non_terminal_extractor(
                dispatch_body,
                prefix_bound_order,
                prefix_definitely_bound,
                prefix_all_bound,
                outside_loads,
                in_loop=scope.in_loop,
                at_function_tail=scope.allows_terminal,
                at_loop_tail=scope.allows_yield_loop_tail,
            )
            if extraction is not None:
                return scope.finalize_extraction(extraction)
        return None

    def selects_axis_within(self, statements: Iterable[ast.stmt]) -> bool:
        """Whether a residual statement still branches, matches, or literal-compares the axis."""

        for statement in statements:
            for child in walk_function_body_nodes([statement]):
                match child:
                    case ast.If(test=test):
                        for node in ast.walk(test):
                            if isinstance(node, ast.Compare) and (
                                self.test_literals(node)
                                or self.negated_test_literals(node)
                            ):
                                return True
                    case ast.Match(subject=subject):
                        subjects = (
                            subject.elts
                            if isinstance(subject, ast.Tuple)
                            else (subject,)
                        )
                        if any(self.axis.selects(item) for item in subjects):
                            return True
                    case ast.Compare():
                        if self.test_literals(child) or self.negated_test_literals(
                            child
                        ):
                            return True
                    case ast.Subscript(value=ast.Dict(), slice=slice_node):
                        if self.axis.selects(slice_node):
                            return True
                    case ast.Call(
                        func=ast.Attribute(value=ast.Dict(), attr="get"),
                        args=[first_arg, *_],
                    ):
                        if self.axis.selects(first_arg):
                            return True
        return False

    @property
    def has_yield(self) -> bool:
        return any(
            isinstance(node, YIELD_EXPRESSION_NODES)
            for node in walk_function_body_nodes(self.node.body)
        )

    @property
    def unsupported_signature(self) -> bool:
        return bool(
            self.node.args.vararg
            or self.node.args.kwarg
            or any(
                isinstance(node, SCOPE_DECLARATION_NODES)
                for node in walk_function_body_nodes(self.node.body)
            )
        )

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(
            parameter.arg
            for parameter in (
                *self.node.args.posonlyargs,
                *self.node.args.args,
                *self.node.args.kwonlyargs,
            )
        )

    @property
    def executable_body(self) -> tuple[ast.stmt, ...]:
        return tuple(statements_without_docstring(self.node.body))

    @cached_property
    def function_locals(self) -> frozenset[str]:
        return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            self.executable_body
        ) - frozenset(self.parameter_names)

    def _captured_locals_for(
        self,
        arms: Iterable[DispatchPolymorphismArm],
        prefix_bound_order: tuple[str, ...],
    ) -> tuple[str, ...]:
        arm_list = tuple(arms)
        arm_loaded = frozenset[str]().union(
            *(_free_loaded_names(arm.statements) for arm in arm_list),
            *(arm.guard_loaded_names() for arm in arm_list),
        )
        return tuple(name for name in prefix_bound_order if name in arm_loaded)

    def _terminal_extraction(
        self,
        arms: list[DispatchPolymorphismArm],
        fallback: tuple[ast.stmt, ...],
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
    ) -> TerminalDispatchExtraction:
        arm_tuple = tuple(arms)
        return TerminalDispatchExtraction(
            arms=arm_tuple,
            fallback_statements=fallback,
            replaced_statements=body,
            captured_locals=self._captured_locals_for(arm_tuple, prefix_bound_order),
        )

    def _terminal_branch_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.If):
            return None
        arms: list[DispatchPolymorphismArm] = []
        current = body[0]
        chain_else: tuple[ast.stmt, ...] = ()
        fallback: tuple[ast.stmt, ...] = body[1:]
        while True:
            parsed_arms = self.disjunctive_guarded_arms(current.test)
            statements = self.case_statements(
                current.body, prefix_definitely_bound, prefix_all_bound
            )
            if (
                not parsed_arms
                or statements is None
                or any(
                    guard is not None
                    and not self.preserves_bindings(
                        (ast.Expr(value=guard),),
                        prefix_definitely_bound,
                        prefix_all_bound,
                    )
                    for _literals, guard in parsed_arms
                )
            ):
                return None
            for literals, guard in parsed_arms:
                arms.append(
                    GuardedDispatchPolymorphismArm(literals, statements, guard)
                    if guard is not None
                    else DispatchPolymorphismArm(literals, statements)
                )
            if (
                len(current.orelse) == 1
                and isinstance(current.orelse[0], ast.If)
                and self.disjunctive_guarded_arms(current.orelse[0].test)
            ):
                current = current.orelse[0]
                continue
            chain_else = tuple(current.orelse)
            fallback = (*chain_else, *fallback)
            break
        if any(arm.is_guarded for arm in arms):
            if self.selects_axis_within(fallback):
                return None
            arm_tuple = tuple(arms)
            return GuardedTerminalDispatchExtraction(
                arms=arm_tuple,
                fallback_statements=chain_else,
                replaced_statements=(body[0],),
                captured_locals=self._captured_locals_for(arm_tuple, prefix_bound_order),
            )
        if not self.is_preservable_fallback(
            fallback, prefix_definitely_bound, prefix_all_bound
        ):
            return None
        return self._terminal_extraction(arms, fallback, body, prefix_bound_order)

    def _terminal_match_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.Match):
            return None
        match_node = body[0]
        if not self.axis.selects(match_node.subject):
            return None
        arms: list[DispatchPolymorphismArm] = []
        fallback: tuple[ast.stmt, ...] = body[1:]
        for index, match_case in enumerate(match_node.cases):
            if match_guards(match_case):
                return None
            if self.is_default_match_pattern(match_case.pattern):
                if index != len(match_node.cases) - 1 or fallback:
                    return None
                fallback = tuple(match_case.body)
                continue
            literals = self.pattern_literals(match_case.pattern)
            statements = self.case_statements(
                match_case.body, prefix_definitely_bound, prefix_all_bound
            )
            if not literals or statements is None:
                return None
            arms.append(DispatchPolymorphismArm(literals, statements))
        if not self.is_preservable_fallback(
            fallback, prefix_definitely_bound, prefix_all_bound
        ):
            return None
        return self._terminal_extraction(arms, fallback, body, prefix_bound_order)

    def _terminal_sequential_guard_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> DispatchPolymorphismExtraction | None:
        arms: list[DispatchPolymorphismArm] = []
        index = 0
        fallback: tuple[ast.stmt, ...] = ()
        consumed_negated_final = False
        while index < len(body):
            statement = body[index]
            if not isinstance(statement, ast.If) or statement.orelse:
                break
            literals, guard = self.conjunctive_test_literals(statement.test)
            if literals:
                if guard is not None and not self.preserves_bindings(
                    (ast.Expr(value=guard),),
                    prefix_definitely_bound,
                    prefix_all_bound,
                ):
                    return None
                statements = self.case_statements(
                    statement.body, prefix_definitely_bound, prefix_all_bound
                )
                if statements is None:
                    return None
                arms.append(
                    GuardedDispatchPolymorphismArm(literals, statements, guard)
                    if guard is not None
                    else DispatchPolymorphismArm(literals, statements)
                )
                index += 1
                continue
            if any(arm.is_guarded for arm in arms):
                break
            negated_literals = self.negated_test_literals(statement.test)
            if negated_literals:
                tail = body[index + 1 :]
                negated_fallback = tuple(statement.body)
                tail_statements = self.case_statements(
                    list(tail), prefix_definitely_bound, prefix_all_bound
                )
                if (
                    tail_statements is None
                    or self.selects_axis_within(tail_statements)
                    or not self.is_preservable_fallback(
                        negated_fallback, prefix_definitely_bound, prefix_all_bound
                    )
                ):
                    return None
                arms.append(DispatchPolymorphismArm(negated_literals, tail_statements))
                fallback = negated_fallback
                consumed_negated_final = True
                break
            break
        if not consumed_negated_final and arms and index < len(body):
            if not any(arm.is_guarded for arm in arms):
                # Support trailing pure local setup followed by `if axis in (...): <body...> else: <terminal>` + `<terminal tail>`.
                remaining = body[index:]
                setup_end = 0
                while setup_end < len(remaining):
                    match remaining[setup_end]:
                        case ast.Assign() | ast.AnnAssign():
                            setup_end += 1
                        case _:
                            break
                if setup_end < len(remaining):
                    match remaining[setup_end]:
                        case ast.If(orelse=[_, *_]) as final_if:
                            setup_stmts = remaining[:setup_end]
                            tail_stmts = remaining[setup_end + 1 :]
                            final_literals = self.test_literals(final_if.test)
                            setup_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(setup_stmts)
                            setup_clean = (
                                bool(final_literals)
                                and not self.selects_axis_within(setup_stmts)
                                and not _has_control_escape(setup_stmts)
                            )
                            fallback_clean = (
                                setup_clean
                                and self.terminal(final_if.orelse)
                                and not (
                                    setup_bound
                                    & (
                                        _free_loaded_names(final_if.orelse)
                                        | _free_loaded_names((ast.Expr(value=final_if.test),))
                                    )
                                )
                            )
                            if fallback_clean and self.is_preservable_fallback(
                                tuple(final_if.orelse),
                                prefix_definitely_bound,
                                prefix_all_bound,
                            ):
                                combined_body = self.case_statements(
                                    (*setup_stmts, *final_if.body, *tail_stmts),
                                    prefix_definitely_bound,
                                    prefix_all_bound,
                                )
                                if (
                                    combined_body is not None
                                    and not self.selects_axis_within(combined_body)
                                ):
                                    arms.append(
                                        DispatchPolymorphismArm(final_literals, combined_body)
                                    )
                                    fallback = tuple(final_if.orelse)
                                    consumed_negated_final = True
        if not consumed_negated_final:
            fallback = body[index:]
            if not arms:
                return None
            if any(arm.is_guarded for arm in arms):
                if self.selects_axis_within(fallback):
                    return None
                arm_tuple = tuple(arms)
                return GuardedTerminalDispatchExtraction(
                    arms=arm_tuple,
                    fallback_statements=(),
                    replaced_statements=body[:index],
                    captured_locals=self._captured_locals_for(
                        arm_tuple, prefix_bound_order
                    ),
                )
            if not self.is_preservable_fallback(
                fallback, prefix_definitely_bound, prefix_all_bound
            ):
                return None
        return self._terminal_extraction(arms, fallback, body, prefix_bound_order)

    def _non_terminal_branch_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
        outside_loads: frozenset[str],
        *,
        in_loop: bool = False,
        at_function_tail: bool = False,
        at_loop_tail: bool = False,
    ) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.If):
            return None
        dispatch_stmt = body[0]
        post_statements = body[1:]
        if not dispatch_stmt.orelse and post_statements:
            negated_literals = self.negated_test_literals(dispatch_stmt.test)
            if (
                negated_literals
                and self.terminal(dispatch_stmt.body)
                and not _has_control_escape(dispatch_stmt.body)
            ):
                return self._finalize_non_terminal_extraction(
                    (DispatchPolymorphismArm(negated_literals, post_statements),),
                    tuple(dispatch_stmt.body),
                    body,
                    (),
                    prefix_bound_order,
                    prefix_definitely_bound,
                    prefix_all_bound,
                    outside_loads,
                    in_loop=in_loop,
                    at_function_tail=at_function_tail,
                    at_loop_tail=at_loop_tail,
                )
        arms: list[DispatchPolymorphismArm] = []
        current = dispatch_stmt
        fallback: tuple[ast.stmt, ...] = ()
        while True:
            parsed_arms = self.disjunctive_guarded_arms(current.test)
            if not parsed_arms or not current.body:
                return None
            if any(
                guard is not None
                and not self.preserves_bindings(
                    (ast.Expr(value=guard),),
                    prefix_definitely_bound,
                    prefix_all_bound,
                )
                for _literals, guard in parsed_arms
            ):
                return None
            for literals, guard in parsed_arms:
                arms.append(
                    GuardedDispatchPolymorphismArm(literals, tuple(current.body), guard)
                    if guard is not None
                    else DispatchPolymorphismArm(literals, tuple(current.body))
                )
            if (
                len(current.orelse) == 1
                and isinstance(current.orelse[0], ast.If)
                and self.disjunctive_guarded_arms(current.orelse[0].test)
            ):
                current = current.orelse[0]
                continue
            fallback = tuple(current.orelse)
            break
        return self._finalize_non_terminal_extraction(
            tuple(arms),
            fallback,
            (dispatch_stmt,),
            post_statements,
            prefix_bound_order,
            prefix_definitely_bound,
            prefix_all_bound,
            outside_loads,
            in_loop=in_loop,
            at_function_tail=at_function_tail,
            at_loop_tail=at_loop_tail,
        )

    def _non_terminal_conditional_expr_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
        outside_loads: frozenset[str],
        *,
        in_loop: bool = False,
        at_function_tail: bool = False,
        at_loop_tail: bool = False,
    ) -> DispatchPolymorphismExtraction | None:
        del outside_loads, in_loop, at_function_tail, at_loop_tail
        if not body:
            return None
        parsed = _conditional_expr_assignment(body[0])
        if parsed is None:
            return None
        target_lhs, current_expr = parsed
        arms: list[DispatchPolymorphismArm] = []
        expr: ast.expr = current_expr
        while isinstance(expr, ast.IfExp):
            literals = self.test_literals(expr.test)
            if not literals:
                return None
            if any(
                isinstance(
                    child,
                    EFFECTFUL_EXPRESSION_NODES,
                )
                for child in ast.walk(expr.body)
            ):
                return None
            arm_stmt = ast.Return(value=expr.body)
            if not self.preserves_bindings(
                (arm_stmt,), prefix_definitely_bound, prefix_all_bound
            ) or self.selects_axis_within((arm_stmt,)):
                return None
            arms.append(DispatchPolymorphismArm(literals, (arm_stmt,)))
            expr = expr.orelse
        if any(
            isinstance(
                child,
                EFFECTFUL_EXPRESSION_NODES,
            )
            for child in ast.walk(expr)
        ):
            return None
        if self.selects_axis_within((ast.Expr(value=expr),)) or self.selects_axis_within(
            body[1:]
        ):
            return None
        arm_tuple = tuple(arms)
        return ConditionalExprDispatchExtraction(
            arms=arm_tuple,
            fallback_statements=(),
            replaced_statements=(body[0],),
            captured_locals=self._captured_locals_for(arm_tuple, prefix_bound_order),
            target_lhs=target_lhs,
            fallback_source=ast.unparse(expr),
        )

    def _non_terminal_match_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
        outside_loads: frozenset[str],
        *,
        in_loop: bool = False,
        at_function_tail: bool = False,
        at_loop_tail: bool = False,
    ) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.Match):
            return None
        match_node = body[0]
        if not self.axis.selects(match_node.subject):
            return None
        post_statements = body[1:]
        arms: list[DispatchPolymorphismArm] = []
        fallback: tuple[ast.stmt, ...] = ()
        for index, match_case in enumerate(match_node.cases):
            if match_guards(match_case):
                return None
            if self.is_default_match_pattern(match_case.pattern):
                if index != len(match_node.cases) - 1:
                    return None
                fallback = tuple(match_case.body)
                continue
            literals = self.pattern_literals(match_case.pattern)
            if not literals or not match_case.body:
                return None
            arms.append(DispatchPolymorphismArm(literals, tuple(match_case.body)))
        if not arms:
            return None
        return self._finalize_non_terminal_extraction(
            tuple(arms),
            fallback,
            (match_node,),
            post_statements,
            prefix_bound_order,
            prefix_definitely_bound,
            prefix_all_bound,
            outside_loads,
            in_loop=in_loop,
            at_function_tail=at_function_tail,
            at_loop_tail=at_loop_tail,
        )

    @staticmethod
    def _empty_generator_arm_statements() -> tuple[ast.stmt, ...]:
        return (
            ast.Expr(
                value=ast.YieldFrom(
                    value=ast.Tuple(elts=[], ctx=ast.Load())
                )
            ),
        )

    @classmethod
    def _normalized_generator_arm(
        cls,
        statements: Sequence[ast.stmt],
        *,
        allow_return_empty: bool = False,
        allow_continue_empty: bool = False,
    ) -> tuple[ast.stmt, ...] | None:
        if not statements:
            return None
        if (
            allow_return_empty
            and len(statements) == 1
            and isinstance(statements[0], ast.Return)
            and statements[0].value is None
        ):
            return cls._empty_generator_arm_statements()
        if (
            allow_continue_empty
            and len(statements) == 1
            and isinstance(statements[0], ast.Continue)
        ):
            return cls._empty_generator_arm_statements()
        if cls._is_valid_generator_arm(statements, allow_bare_return=allow_return_empty):
            return tuple(statements)
        return None

    @staticmethod
    def _is_valid_generator_arm(
        statements: Sequence[ast.stmt], *, allow_bare_return: bool = True
    ) -> bool:
        if not statements:
            return False
        has_yield = False
        for node in walk_function_body_nodes(list(statements)):
            if isinstance(node, YIELD_EXPRESSION_NODES):
                has_yield = True
            elif isinstance(node, LOOP_CONTROL_NODES):
                return False
            elif isinstance(node, ast.Return) and (
                not allow_bare_return or node.value is not None
            ):
                return False
        if has_yield:
            return True
        return isinstance(statements[-1], ast.Raise)

    def _terminal_yield_branch_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> DispatchPolymorphismExtraction | None:
        if len(body) != 1 or not isinstance(body[0], ast.If):
            return None
        dispatch_stmt = body[0]
        arms: list[DispatchPolymorphismArm] = []
        current = dispatch_stmt
        fallback: tuple[ast.stmt, ...] = ()
        while True:
            literals = self.test_literals(current.test)
            if (
                not literals
                or not self._is_valid_generator_arm(current.body)
                or not self.preserves_bindings(
                    current.body, prefix_definitely_bound, prefix_all_bound
                )
            ):
                return None
            arms.append(DispatchPolymorphismArm(literals, tuple(current.body)))
            if (
                len(current.orelse) == 1
                and isinstance(current.orelse[0], ast.If)
                and self.disjunctive_guarded_arms(current.orelse[0].test)
            ):
                current = current.orelse[0]
                continue
            fallback = tuple(current.orelse)
            break
        if fallback and (
            self.selects_axis_within(fallback)
            or not self.preserves_bindings(
                fallback, prefix_definitely_bound, prefix_all_bound
            )
        ):
            return None
        return YieldDispatchExtraction(
            arms=tuple(arms),
            fallback_statements=fallback,
            replaced_statements=(dispatch_stmt,),
            captured_locals=self._captured_locals_for(arms, prefix_bound_order),
        )

    def _terminal_yield_sequential_guard_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> DispatchPolymorphismExtraction | None:
        """Extract sequential generator guards (`if axis in (...): yield/return; if axis != ...: return; <tail>`)."""

        arms: list[DispatchPolymorphismArm] = []
        index = 0
        fallback: tuple[ast.stmt, ...] = ()
        consumed_negated_final = False
        while index < len(body):
            statement = body[index]
            if not isinstance(statement, ast.If) or statement.orelse:
                break
            literals = self.test_literals(statement.test)
            if literals:
                normalized = self._normalized_generator_arm(
                    statement.body,
                    allow_return_empty=True,
                )
                if (
                    normalized is None
                    or not self.terminal(statement.body)
                    or not self.preserves_bindings(
                        statement.body, prefix_definitely_bound, prefix_all_bound
                    )
                ):
                    return None
                arms.append(DispatchPolymorphismArm(literals, normalized))
                index += 1
                continue
            negated_literals = self.negated_test_literals(statement.test)
            if negated_literals:
                tail = body[index + 1 :]
                negated_fallback = tuple(statement.body)
                if not self.terminal(negated_fallback):
                    return None
                normalized_tail = self._normalized_generator_arm(
                    tail,
                    allow_return_empty=True,
                )
                if normalized_tail is None or self.selects_axis_within(tail):
                    return None
                if self.selects_axis_within(negated_fallback):
                    return None
                if not self.preserves_bindings(
                    tail, prefix_definitely_bound, prefix_all_bound
                ) or not self.preserves_bindings(
                    negated_fallback, prefix_definitely_bound, prefix_all_bound
                ):
                    return None
                arms.append(DispatchPolymorphismArm(negated_literals, normalized_tail))
                fallback = negated_fallback
                consumed_negated_final = True
                break
            break
        if not consumed_negated_final:
            fallback = body[index:]
            if not arms:
                return None
            if fallback and (
                self.selects_axis_within(fallback)
                or not self.preserves_bindings(
                    fallback, prefix_definitely_bound, prefix_all_bound
                )
            ):
                return None
        return YieldDispatchExtraction(
            arms=tuple(arms),
            fallback_statements=fallback,
            replaced_statements=body,
            captured_locals=self._captured_locals_for(arms, prefix_bound_order),
        )

    def _terminal_yield_match_extraction(
        self,
        body: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
        *,
        outside_loads: frozenset[str] = frozenset(),
        allow_return_empty: bool = False,
        allow_continue_empty: bool = False,
    ) -> DispatchPolymorphismExtraction | None:
        if len(body) != 1 or not isinstance(body[0], ast.Match):
            return None
        match_node = body[0]
        if not self.axis.selects(match_node.subject):
            return None
        arms: list[DispatchPolymorphismArm] = []
        fallback: tuple[ast.stmt, ...] = ()
        outer_names = frozenset(self.parameter_names) | prefix_all_bound | outside_loads
        for index, match_case in enumerate(match_node.cases):
            if match_guards(match_case):
                return None
            if self.is_default_match_pattern(match_case.pattern):
                if index != len(match_node.cases) - 1:
                    return None
                fallback = tuple(match_case.body)
                continue
            literals = self.pattern_literals(match_case.pattern)
            normalized = self._normalized_generator_arm(
                match_case.body,
                allow_return_empty=allow_return_empty,
                allow_continue_empty=allow_continue_empty,
            )
            if (
                not literals
                or normalized is None
                or not self.preserves_bindings(
                    normalized, prefix_definitely_bound, prefix_all_bound
                )
                or (LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(normalized) & outer_names)
            ):
                return None
            arms.append(DispatchPolymorphismArm(literals, normalized))
        if not arms:
            return None
        if fallback and (
            self.selects_axis_within(fallback)
            or not self.preserves_bindings(
                fallback, prefix_definitely_bound, prefix_all_bound
            )
        ):
            return None
        return YieldDispatchExtraction(
            arms=tuple(arms),
            fallback_statements=fallback,
            replaced_statements=(match_node,),
            captured_locals=self._captured_locals_for(arms, prefix_bound_order),
        )

    def _fresh_local_name(self, base: str) -> str:
        taken = frozenset(self.parameter_names) | self.function_locals
        return require_fresh_declaration_name(
            base,
            taken,
            kind="local variable",
            alternatives=(f"_{base}", f"{base}_value", f"dispatched_{base}"),
        )

    def _finalize_non_terminal_extraction(
        self,
        arms: tuple[DispatchPolymorphismArm, ...],
        fallback: tuple[ast.stmt, ...],
        replaced_statements: tuple[ast.stmt, ...],
        post_statements: tuple[ast.stmt, ...],
        prefix_bound_order: tuple[str, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
        outside_loads: frozenset[str],
        *,
        in_loop: bool = False,
        at_function_tail: bool = False,
        at_loop_tail: bool = False,
    ) -> DispatchPolymorphismExtraction | None:
        if self.selects_axis_within(post_statements):
            return None
        if fallback and (
            self.selects_axis_within(fallback)
            or not self.preserves_bindings(
                fallback, prefix_definitely_bound, prefix_all_bound
            )
        ):
            return None
        for arm in arms:
            if not self.preserves_bindings(
                arm.statements, prefix_definitely_bound, prefix_all_bound
            ):
                return None
        post_loaded = _free_loaded_names(post_statements) | outside_loads
        arm_bound = frozenset[str]().union(
            *(
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(arm.statements)
                for arm in arms
            )
        )
        loop_carried = (
            (arm_bound & (frozenset(self.parameter_names) | prefix_all_bound))
            if in_loop
            else frozenset[str]()
        )
        escaped = (arm_bound & post_loaded) | loop_carried
        already_bound = frozenset(self.parameter_names) | prefix_definitely_bound
        required_in_every_arm = escaped - already_bound
        allow_tail_return_none = at_function_tail and not post_statements and not escaped
        allow_loop_continue = (
            at_loop_tail and not post_statements and not required_in_every_arm
        )
        allow_loop_break = in_loop and not required_in_every_arm
        any_continue = False
        any_break = False
        for arm in arms:
            valid, arm_continue, arm_break = _analyze_arm_control_flow(
                arm.statements,
                allow_tail_return_none=allow_tail_return_none,
                allow_loop_continue=allow_loop_continue,
                allow_loop_break=allow_loop_break,
            )
            if not valid:
                return None
            any_continue = any_continue or arm_continue
            any_break = any_break or arm_break
        control_flow: DispatchControlFlow = (
            LoopBreakControlFlow(self._fresh_local_name("_dispatch_break"))
            if any_break
            else DirectControlFlow()
        )
        captured_locals = self._captured_locals_for(arms, prefix_bound_order)
        has_guarded = any(arm.is_guarded for arm in arms)

        def rewrite_arms(
            *,
            continue_return: ast.Return,
            break_return: ast.Return,
        ) -> tuple[DispatchPolymorphismArm, ...]:
            if not any_continue and not any_break:
                return arms
            return tuple(
                replace(
                    arm,
                    statements=_rewrite_loop_exits(
                        arm.statements,
                        continue_return=continue_return,
                        break_return=break_return,
                    ),
                )
                for arm in arms
            )

        if not escaped:
            rewritten_arms = rewrite_arms(
                continue_return=control_flow.void_continue_return(),
                break_return=control_flow.void_break_return(),
            )
            if has_guarded:
                if fallback:
                    return GuardedFallbackVoidDispatchExtraction(
                        arms=rewritten_arms,
                        fallback_statements=fallback,
                        replaced_statements=replaced_statements,
                        captured_locals=captured_locals,
                        control_flow=control_flow,
                    )
                return GuardedVoidDispatchExtraction(
                    arms=rewritten_arms,
                    fallback_statements=(),
                    replaced_statements=replaced_statements,
                    captured_locals=captured_locals,
                    control_flow=control_flow,
                )
            if fallback:
                return FallbackVoidDispatchExtraction(
                    arms=rewritten_arms,
                    fallback_statements=fallback,
                    replaced_statements=replaced_statements,
                    captured_locals=captured_locals,
                    control_flow=control_flow,
                )
            return VoidDispatchExtraction(
                arms=rewritten_arms,
                fallback_statements=(),
                replaced_statements=replaced_statements,
                captured_locals=captured_locals,
                control_flow=control_flow,
            )
        for arm in arms:
            if any(
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Del)
                and node.id in escaped
                for node in walk_function_body_nodes(list(arm.statements))
            ):
                return None
            if not required_in_every_arm <= frozenset(
                _definitely_bound_names_in_order(arm.statements)
            ):
                return None
        first_arm_order = _definitely_bound_names_in_order(arms[0].statements)
        assigned_names = tuple(
            dict.fromkeys(
                (
                    *(name for name in first_arm_order if name in escaped),
                    *(name for name in prefix_bound_order if name in escaped),
                    *(name for name in self.parameter_names if name in escaped),
                )
            )
        )
        return_expr = (
            assigned_names[0]
            if len(assigned_names) == 1
            else f"({', '.join(assigned_names)})"
        )
        rewritten_arms = rewrite_arms(
            continue_return=control_flow.assign_continue_return(return_expr),
            break_return=control_flow.assign_break_return(return_expr),
        )
        captured_with_escaped = tuple(
            name
            for name in prefix_bound_order
            if name in captured_locals or name in escaped
        )
        if fallback:
            if not self.terminal(fallback) and not required_in_every_arm <= frozenset(
                _definitely_bound_names_in_order(fallback)
            ):
                return None
            extraction_cls: type[AssigningDispatchExtraction] = (
                GuardedFallbackAssigningDispatchExtraction
                if has_guarded
                else FallbackAssigningDispatchExtraction
            )
            return extraction_cls(
                arms=rewritten_arms,
                fallback_statements=fallback,
                replaced_statements=replaced_statements,
                captured_locals=captured_with_escaped,
                assigned_names=assigned_names,
                control_flow=control_flow,
            )
        if required_in_every_arm:
            return None
        guarded_cls: type[AssigningDispatchExtraction] = (
            MatchedGuardedAssigningDispatchExtraction
            if has_guarded
            else GuardedAssigningDispatchExtraction
        )
        return guarded_cls(
            arms=rewritten_arms,
            fallback_statements=(),
            replaced_statements=replaced_statements,
            captured_locals=captured_with_escaped,
            assigned_names=assigned_names,
            control_flow=control_flow,
        )

    def disjunctive_guarded_arms(
        self,
        test: ast.expr,
    ) -> tuple[tuple[tuple[ast.Constant, ...], ast.expr | None], ...]:
        """Match one conjunctive literal test or an `or` of disjoint literal/guarded tests."""

        literals, guard = self.conjunctive_test_literals(test)
        if literals:
            return ((literals, guard),)
        if not (
            isinstance(test, ast.BoolOp)
            and isinstance(test.op, ast.Or)
            and len(test.values) >= 2
        ):
            return ()
        parsed: list[tuple[tuple[ast.Constant, ...], ast.expr | None]] = []
        seen_values: set[object] = set()
        for value in test.values:
            sub_literals, sub_guard = self.conjunctive_test_literals(value)
            if not sub_literals:
                return ()
            for lit in sub_literals:
                if lit.value in seen_values:
                    return ()
                seen_values.add(lit.value)
            parsed.append((sub_literals, sub_guard))
        return tuple(parsed)

    def conjunctive_test_literals(
        self,
        test: ast.expr,
    ) -> tuple[tuple[ast.Constant, ...], ast.expr | None]:
        """Match a direct axis literal test or one leading a side-effect-preserving `and` guard."""

        direct = self.test_literals(test)
        if direct:
            return direct, None
        if not (
            isinstance(test, ast.BoolOp)
            and isinstance(test.op, ast.And)
            and len(test.values) >= 2
        ):
            return (), None
        literals = self.test_literals(test.values[0])
        if not literals:
            return (), None
        rest = test.values[1:]
        for term in rest:
            if any(
                isinstance(
                    child,
                    EFFECTFUL_EXPRESSION_NODES,
                )
                for child in ast.walk(term)
            ):
                return (), None
        guard: ast.expr = (
            rest[0]
            if len(rest) == 1
            else ast.BoolOp(op=ast.And(), values=list(rest))
        )
        if self.selects_axis_within((ast.Expr(value=guard),)):
            return (), None
        return literals, guard

    def test_literals(self, test: ast.expr) -> tuple[ast.Constant, ...]:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return ()
        operator = test.ops[0]
        comparator = test.comparators[0]
        sides = ((test.left, comparator, True), (comparator, test.left, False))
        for subject, candidate, allow_collection in sides:
            literals = self.dispatch_literals_for_side(
                subject,
                candidate,
                operator,
                allow_collection=allow_collection,
            )
            if literals:
                return literals
        return ()

    def negated_test_literals(self, test: ast.expr) -> tuple[ast.Constant, ...]:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return ()
        operator = test.ops[0]
        comparator = test.comparators[0]
        sides = ((test.left, comparator, True), (comparator, test.left, False))
        for subject, candidate, allow_collection in sides:
            if not self.axis.selects(subject):
                continue
            if (
                isinstance(operator, ast.NotEq)
                and isinstance(candidate, ast.Constant)
                and self.is_literal(candidate)
            ):
                return (candidate,)
            if allow_collection and isinstance(operator, ast.NotIn):
                return self.collection_literals(candidate)
        return ()

    def dispatch_literals_for_side(
        self,
        subject: ast.expr,
        candidate: ast.expr,
        operator: ast.cmpop,
        *,
        allow_collection: bool,
    ) -> tuple[ast.Constant, ...]:
        if not self.axis.selects(subject):
            return ()
        if (
            isinstance(operator, ast.Eq)
            and isinstance(candidate, ast.Constant)
            and self.is_literal(candidate)
        ):
            return (candidate,)
        if allow_collection and isinstance(operator, ast.In):
            return self.collection_literals(candidate)
        return ()

    def pattern_literals(self, pattern: ast.pattern) -> tuple[ast.Constant, ...]:
        if (
            isinstance(pattern, ast.MatchValue)
            and isinstance(pattern.value, ast.Constant)
            and self.is_literal(pattern.value)
        ):
            return (pattern.value,)
        if isinstance(pattern, ast.MatchOr):
            return tuple(
                literal
                for child_pattern in pattern.patterns
                for literal in self.pattern_literals(child_pattern)
            )
        return ()

    @staticmethod
    def collection_literals(node: ast.expr) -> tuple[ast.Constant, ...]:
        if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return ()
        literals = tuple(
            element for element in node.elts if isinstance(element, ast.Constant)
        )
        if not all(
            _DispatchExtractor.is_literal(element) for element in node.elts
        ) or len(literals) != len(node.elts):
            return ()
        return literals

    def case_statements(
        self,
        statements: list[ast.stmt],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> tuple[ast.stmt, ...] | None:
        """Statements that execute unchanged as one strategy leaf's body."""

        if not self.terminal(statements) or not self.preserves_bindings(
            statements, prefix_definitely_bound, prefix_all_bound
        ):
            return None
        return tuple(statements)

    def preserves_bindings(
        self,
        statements: Iterable[ast.stmt],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> bool:
        """Leave the axis root bound and read only parameters, own locals, or definitely-bound prefix locals."""

        statements = tuple(statements)
        bound_here = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(statements)
        loaded = _free_loaded_names(statements)
        conditionally_bound_prefix = prefix_all_bound - prefix_definitely_bound
        return (
            self.axis.root_name not in bound_here
            and not (loaded & conditionally_bound_prefix)
            and not (
                loaded
                & (self.function_locals - bound_here - prefix_definitely_bound)
            )
        )

    @staticmethod
    def terminal(statements: Iterable[ast.stmt]) -> bool:
        """Every path through the statements ends in a return or a raise."""

        statements = tuple(statements)
        if not statements:
            return False
        last = statements[-1]
        if isinstance(last, ast.If):
            return _DispatchExtractor.terminal(
                last.body
            ) and _DispatchExtractor.terminal(last.orelse)
        return isinstance(last, EXIT_STATEMENT_NODES)

    def is_preservable_fallback(
        self,
        statements: tuple[ast.stmt, ...],
        prefix_definitely_bound: frozenset[str],
        prefix_all_bound: frozenset[str],
    ) -> bool:
        return (
            self.terminal(statements)
            and self.preserves_bindings(
                statements, prefix_definitely_bound, prefix_all_bound
            )
            and not self.selects_axis_within(statements)
        )

    @staticmethod
    def is_default_match_pattern(pattern: ast.pattern) -> bool:
        return isinstance(pattern, ast.MatchAs) and pattern.name is None

    @staticmethod
    def is_literal(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (str, int, float))
            and not isinstance(node.value, bool)
        )


@dataclass(frozen=True, kw_only=True)
class DispatchPolymorphismFunction:
    """One proved mechanically convertible literal dispatch function."""

    node: ast.FunctionDef
    axis: DispatchAxis
    extraction: DispatchPolymorphismExtraction

    @classmethod
    def derived_from_function(
        cls,
        node: ast.FunctionDef,
    ) -> tuple[Self, ...]:
        """Recover supported literal dispatches from one function."""

        executable_body = tuple(statements_without_docstring(node.body))
        parameter_names = frozenset(_parameter_names_of_args(node.args))
        root_names = parameter_names | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            executable_body
        )
        axes = dict.fromkeys(
            axis
            for expression in _DispatchExtractor.compared_expressions(node)
            if (axis := DispatchAxis.decoded(expression, root_names)) is not None
        )
        candidates: list[Self] = []
        for axis in axes:
            extracted = _DispatchExtractor(node=node, axis=axis).extract()
            if extracted is None:
                continue
            distinct_arm_bodies = {
                ast.dump(ast.Module(body=list(arm.statements), type_ignores=[]))
                for arm in extracted.arms
            }
            if len(distinct_arm_bodies) < 2:
                continue
            candidates.append(cls(node=node, axis=axis, extraction=extracted))
        return tuple(candidates)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(
            parameter.arg
            for parameter in (
                *self.node.args.posonlyargs,
                *self.node.args.args,
                *self.node.args.kwonlyargs,
            )
        )


@dataclass(frozen=True)
class DispatchPolymorphismHost(ABC, metaclass=AutoRegisterMeta):
    """Lexical owner of one dispatch target and of its strategy family's position."""

    __registry__: ClassVar[
        dict[AstTargetNodeKind, type[DispatchPolymorphismHost]]
    ] = {}
    __registry_key__ = "target_kind"
    __skip_if_no_key__ = True
    target_kind: ClassVar[AstTargetNodeKind | None] = None

    node: ast.FunctionDef

    @classmethod
    def for_target(
        cls,
        target_digest: AstTargetDigest,
        node: AstTargetNode,
        module: ast.Module,
    ) -> DispatchPolymorphismHost:
        """The host owning a target, or a ValueError naming the refused premise."""

        host_type = cls.__registry__.get(target_digest.node_kind)
        if host_type is None:
            raise NeedsInput(
                "dispatch_to_polymorphism rewrites functions and methods, not "
                f"{target_digest.node_kind.value} target {target_digest.qualname!r}",
                NeededInput.SOURCE_CHANGE,
            )
        if not isinstance(node, ast.FunctionDef):
            raise NeedsInput(
                "dispatch_to_polymorphism requires a synchronous function target; "
                f"{target_digest.qualname!r} is not one",
                NeededInput.SOURCE_CHANGE,
            )
        return host_type.resolved(target_digest, node, module)

    @classmethod
    @abstractmethod
    def resolved(
        cls,
        target_digest: AstTargetDigest,
        node: ast.FunctionDef,
        module: ast.Module,
    ) -> DispatchPolymorphismHost:
        raise NotImplementedError

    @property
    @abstractmethod
    def insertion_anchor(self) -> ast.stmt:
        """Top-level statement the strategy family is declared immediately before."""

        raise NotImplementedError

    @property
    @abstractmethod
    def strategy_name_source(self) -> str:
        raise NotImplementedError

    def rewrite_case_statements(
        self,
        statements: tuple[ast.stmt, ...],
        target_qualname: str,
    ) -> tuple[ast.stmt, ...]:
        """Rewrite any class-cell syntax in statements leaving this host, or refuse."""

        del target_qualname
        return statements


@dataclass(frozen=True)
class ModuleFunctionDispatchHost(DispatchPolymorphismHost):
    """A module function whose family is declared just above it."""

    target_kind = AstTargetNodeKind.FUNCTION

    @classmethod
    def resolved(
        cls,
        target_digest: AstTargetDigest,
        node: ast.FunctionDef,
        module: ast.Module,
    ) -> ModuleFunctionDispatchHost:
        del target_digest, module
        return cls(node)

    @property
    def insertion_anchor(self) -> ast.stmt:
        return self.node

    @property
    def strategy_name_source(self) -> str:
        return self.node.name


class _ClassCellCaseRewriter(ast.NodeTransformer):
    """Rewrite zero-arg `super()` and bare `__class__` inside extracted case arms."""

    def __init__(
        self,
        *,
        target_qualname: str,
        owner_name: str,
        first_param: str | None,
        is_staticmethod: bool,
        owner_shadowed: bool,
        super_shadowed: bool,
        class_shadowed: bool,
        first_param_rebound: bool,
    ) -> None:
        self._target_qualname = target_qualname
        self._owner_name = owner_name
        self._first_param = first_param
        self._is_staticmethod = is_staticmethod
        self._owner_shadowed = owner_shadowed
        self._super_shadowed = super_shadowed
        self._class_shadowed = class_shadowed
        self._first_param_rebound = first_param_rebound
        self._nested_depth = 0

    def _visit_nested_scope(self, node: ast.AST) -> ast.AST:
        self._nested_depth += 1
        try:
            return self.generic_visit(node)
        finally:
            self._nested_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._visit_nested_scope(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._visit_nested_scope(node)

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        return self._visit_nested_scope(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return self._visit_nested_scope(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "super"
            and not node.args
            and not node.keywords
            and not self._super_shadowed
        ):
            if (
                self._nested_depth > 0
                or self._is_staticmethod
                or self._first_param is None
                or self._owner_shadowed
                or self._first_param_rebound
            ):
                raise NeedsInput(
                    f"method target {self._target_qualname!r} uses zero-arg super() "
                    "in a scope that a module strategy leaf cannot lower safely",
                    NeededInput.PROOF,
                )
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="super", ctx=ast.Load()),
                    args=[
                        ast.Name(id=self._owner_name, ctx=ast.Load()),
                        ast.Name(id=self._first_param, ctx=ast.Load()),
                    ],
                    keywords=[],
                ),
                node,
            )
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == "__class__" and not self._class_shadowed:
            if self._nested_depth > 0 or self._owner_shadowed:
                raise NeedsInput(
                    f"method target {self._target_qualname!r} uses __class__ "
                    "in a scope that a module strategy leaf cannot lower safely",
                    NeededInput.PROOF,
                )
            return ast.copy_location(
                ast.Name(id=self._owner_name, ctx=node.ctx),
                node,
            )
        return node


@dataclass(frozen=True)
class ClassMethodDispatchHost(DispatchPolymorphismHost):
    """A method of a top-level class whose family precedes the class.

    The case bodies leave the class body, so the method may not depend on
    class-body compilation: only standard descriptor decorators
    (``staticmethod``, ``classmethod``, ``property``, ``cached_property``) that
    leave the body semantics unchanged are allowed, with no ``__class__`` cell
    (which any ``super`` or ``__class__`` reference creates) and no private
    name that the class would mangle.
    """

    target_kind = AstTargetNodeKind.METHOD
    class_cell_names: ClassVar[frozenset[str]] = frozenset({"super", "__class__"})
    builtin_descriptor_decorators: ClassVar[frozenset[str]] = frozenset(
        {"staticmethod", "classmethod", "property"}
    )

    owner: ast.ClassDef

    @classmethod
    def resolved(
        cls,
        target_digest: AstTargetDigest,
        node: ast.FunctionDef,
        module: ast.Module,
    ) -> ClassMethodDispatchHost:
        owners = tuple(
            statement
            for statement in module.body
            if isinstance(statement, ast.ClassDef)
            and any(member is node for member in statement.body)
        )
        if len(owners) != 1:
            raise NeedsInput(
                f"method target {target_digest.qualname!r} is not declared directly "
                "on a top-level module class",
                NeededInput.SOURCE_CHANGE,
            )
        identifiers = cls.identifiers(node)
        mangled = sorted_tuple(
            identifier
            for identifier in identifiers
            if identifier.startswith("__") and not identifier.endswith("__")
        )
        if mangled:
            raise NeedsInput(
                f"method target {target_digest.qualname!r} uses class-mangled names "
                f"{mangled!r}, which change meaning outside the class body",
                NeededInput.SOURCE_CHANGE,
            )
        return cls(node, owners[0])

    def _is_staticmethod(self) -> bool:
        return any(
            isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
            for decorator in self.node.decorator_list
        )

    def _first_positional_param(self) -> str | None:
        positional = (*self.node.args.posonlyargs, *self.node.args.args)
        return positional[0].arg if positional else None

    def rewrite_case_statements(
        self,
        statements: tuple[ast.stmt, ...],
        target_qualname: str,
    ) -> tuple[ast.stmt, ...]:
        """Lower zero-arg `super()` and `__class__` inside extracted case arms to
        explicit `super(Owner, first_param)` and `Owner` so module strategy leaves
        keep identical MRO dispatch without needing a class cell."""

        owner_name = self.owner.name
        first_param = self._first_positional_param()
        is_staticmethod = self._is_staticmethod()
        bound_in_method = frozenset(_parameter_names_of_args(self.node.args)) | (
            LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(tuple(self.node.body))
        )
        rebound_in_body = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
            tuple(self.node.body)
        )
        rewriter = _ClassCellCaseRewriter(
            target_qualname=target_qualname,
            owner_name=owner_name,
            first_param=first_param,
            is_staticmethod=is_staticmethod,
            owner_shadowed=owner_name in bound_in_method,
            super_shadowed="super" in bound_in_method,
            class_shadowed="__class__" in bound_in_method,
            first_param_rebound=(
                first_param is not None and first_param in rebound_in_body
            ),
        )
        rewritten: list[ast.stmt] = []
        for statement in statements:
            copied = copy.deepcopy(statement)
            transformed = rewriter.visit(copied)
            assert isinstance(transformed, ast.stmt)
            rewritten.append(transformed)
        return tuple(rewritten)

    @classmethod
    def _all_safe_descriptor_decorators(
        cls,
        decorators: list[ast.expr],
        module: ast.Module,
    ) -> bool:
        imported_sources: dict[str, str] = {}
        non_import_bound: set[str] = set()
        for statement in module.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                if any(alias.name == "*" for alias in statement.names):
                    return False
                for name, source in ImportBoundNameProjection(statement).name_sources():
                    imported_sources[name] = source
            else:
                non_import_bound.update(
                    LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,))
                )
        for decorator in decorators:
            match decorator:
                case ast.Name(id=name) if name in cls.builtin_descriptor_decorators:
                    if name in imported_sources or name in non_import_bound:
                        return False
                case ast.Name(id=name):
                    if (
                        name in non_import_bound
                        or imported_sources.get(name)
                        != "from functools import cached_property\n"
                    ):
                        return False
                case ast.Attribute(
                    value=ast.Name(id=module_name),
                    attr="cached_property",
                ):
                    if (
                        module_name in non_import_bound
                        or imported_sources.get(module_name) != "import functools\n"
                    ):
                        return False
                case _:
                    return False
        return True

    @staticmethod
    def identifiers(node: ast.FunctionDef) -> frozenset[str]:
        """Every identifier the compiler resolves or mangles inside the method.

        Call keyword names are left out: the compiler does not mangle them.
        """

        names: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                names.add(child.id)
            elif isinstance(child, ast.Attribute):
                names.add(child.attr)
            elif isinstance(child, ast.arg):
                names.add(child.arg)
            elif isinstance(child, ast.alias):
                names.add(child.asname or child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(child.name)
        return frozenset(names)

    @property
    def insertion_anchor(self) -> ast.stmt:
        return self.owner

    @property
    def strategy_name_source(self) -> str:
        return f"{self.owner.name}_{self.node.name}"


@dataclass(frozen=True, kw_only=True)
class DispatchPolymorphismSource:
    """Render an extracted dispatch family and replacement function body."""

    case_key_attribute: ClassVar[str] = "case"
    method_name: ClassVar[str] = "apply"
    support_import_sources: ClassVar[tuple[str, ...]] = (
        "from abc import ABC, abstractmethod\n",
        "from typing import ClassVar\n",
        "from metaclass_registry import AutoRegisterMeta\n",
    )
    host: DispatchPolymorphismHost
    dispatch_function: DispatchPolymorphismFunction
    existing_module_names: frozenset[str] = frozenset()

    @classmethod
    def from_host(
        cls,
        host: DispatchPolymorphismHost,
        *,
        existing_module_names: frozenset[str] = frozenset(),
    ) -> DispatchPolymorphismSource | None:
        candidates = DispatchPolymorphismFunction.derived_from_function(host.node)
        if len(candidates) != 1:
            return None
        return cls(
            host=host,
            dispatch_function=candidates[0],
            existing_module_names=existing_module_names,
        )

    @property
    def extraction(self) -> DispatchPolymorphismExtraction:
        return self.dispatch_function.extraction

    @cached_property
    def base_name(self) -> str:
        default = dispatch_strategy_base_name(self.host.strategy_name_source)
        if default not in self.existing_module_names:
            return default
        axis_parts = [self.dispatch_function.axis.root_name, *self.dispatch_function.axis.attribute_path]
        if self.dispatch_function.axis.mapping_key is not None:
            axis_parts.append(self.dispatch_function.axis.mapping_key)
        axis_qualified = dispatch_strategy_base_name(
            f"{self.host.strategy_name_source}_{'_'.join(axis_parts)}"
        )
        return require_fresh_declaration_name(
            axis_qualified,
            self.existing_module_names,
            kind="strategy base class",
        )

    @cached_property
    def case_class_names(self) -> dict[DispatchPolymorphismCase, str]:
        raw = {
            case: case.class_name_for(self.base_name)
            for case in self.extraction.cases
        }
        counts = Counter(raw.values())
        return {
            case: (
                case.disambiguated_class_name_for(self.base_name)
                if counts[name] > 1
                else name
            )
            for case, name in raw.items()
        }

    @cached_property
    def class_names(self) -> tuple[str, ...]:
        return (
            self.base_name,
            *(self.case_class_names[case] for case in self.extraction.cases),
        )

    @property
    def call_parameter_names(self) -> tuple[str, ...]:
        return (
            *self.dispatch_function.parameter_names,
            *self.extraction.captured_locals,
        )

    @property
    def apply_signature(self) -> str:
        parameters = ", ".join(
            (
                self.generated_binding_name("_dispatch_strategy"),
                *self.call_parameter_names,
            )
        )
        return f"def {self.method_name}({parameters})"

    @property
    def matches_signature(self) -> str:
        parameters = ", ".join(
            (
                self.generated_binding_name("_dispatch_strategy"),
                *self.call_parameter_names,
            )
        )
        return f"def matches({parameters})"

    @property
    def apply_call_arguments(self) -> str:
        return ", ".join(self.call_parameter_names)

    def dispatch_call_lines(self) -> tuple[str, ...]:
        return self.extraction.call_site_framing.frame(
            self.extraction.dispatch_call_lines(
                case_type_binding=self.generated_binding_name("_dispatch_case_type"),
                base_name=self.base_name,
                axis_source=self.dispatch_function.axis.source,
                method_name=self.method_name,
                call_arguments=self.apply_call_arguments,
            )
        )

    @cached_property
    def source_names(self) -> frozenset[str]:
        return frozenset(
            node.id
            for node in walk_function_body_nodes(self.dispatch_function.node.body)
            if isinstance(node, ast.Name)
        ) | frozenset(self.dispatch_function.parameter_names)

    def generated_binding_name(self, preferred_name: str) -> str:
        return require_fresh_declaration_name(
            preferred_name,
            self.source_names,
            kind="local variable",
            alternatives=(
                f"_{preferred_name}",
                f"{preferred_name}_value",
                f"dispatched_{preferred_name}",
            ),
        )

    def support_binding_conflicts(self, module: ast.Module) -> tuple[str, ...]:
        required_sources = {
            name: source
            for import_source in self.support_import_sources
            for statement in ast.parse(import_source).body
            if isinstance(statement, (ast.Import, ast.ImportFrom))
            for name, source in ImportBoundNameProjection(statement).name_sources()
        }
        conflicts: set[str] = set()
        for statement in module.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                if any(alias.name == "*" for alias in statement.names):
                    conflicts.update(required_sources)
                    continue
                bound_sources = dict(
                    ImportBoundNameProjection(statement).name_sources()
                )
                conflicts.update(
                    name
                    for name, source in bound_sources.items()
                    if name in required_sources and source != required_sources[name]
                )
                continue
            conflicts.update(
                required_sources.keys()
                & LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,))
            )
        return sorted_tuple(conflicts)

    def family_source(self, *, self_reference_resolves: bool) -> str:
        """The strategy family; the base names itself unquoted where that resolves."""

        return "\n\n\n".join(
            (
                self.base_source(self_reference_resolves=self_reference_resolves),
                *(self.case_source(case) for case in self.extraction.cases),
            )
        )

    def base_source(self, *, self_reference_resolves: bool) -> str:
        base_reference = (
            self.base_name if self_reference_resolves else f'"{self.base_name}"'
        )
        return "\n".join(
            (
                f"class {self.base_name}(ABC, metaclass=AutoRegisterMeta):",
                (
                    "    __registry__: ClassVar[dict[object, "
                    f"type[{base_reference}]]] = {{}}"
                ),
                f'    __registry_key__ = "{self.case_key_attribute}"',
                "    __skip_if_no_key__ = True",
                f"    {self.case_key_attribute}: ClassVar[object] = None",
                "",
                "    @abstractmethod",
                f"    {self.apply_signature}:",
                "        raise NotImplementedError",
                *self.extraction.extra_base_lines(
                    matches_signature=self.matches_signature,
                ),
            )
        )

    def case_source(self, dispatch_case: DispatchPolymorphismCase) -> str:
        arm_leaf = dispatch_case.arm.cases[0]
        header = (
            f"    {self.case_key_attribute} = {dispatch_case.literal_source}",
        )
        if dispatch_case != arm_leaf:
            return "\n".join(
                (
                    f"class {self.case_class_names[dispatch_case]}"
                    f"({self.case_class_names[arm_leaf]}):",
                    *header,
                )
            )
        return "\n".join(
            (
                f"class {self.case_class_names[dispatch_case]}({self.base_name}):",
                *header,
                *self.extraction.extra_case_lines(
                    dispatch_case.arm,
                    matches_signature=self.matches_signature,
                    rewrite_statements=lambda statements: (
                        self.host.rewrite_case_statements(
                            statements,
                            self.host.strategy_name_source,
                        )
                    ),
                ),
                "",
                f"    {self.apply_signature}:",
                *self.extraction.case_statement_lines(
                    self.host.rewrite_case_statements(
                        dispatch_case.arm.statements,
                        self.host.strategy_name_source,
                    )
                ),
            )
        )


class _FutureAnnotationsProbe(ast.NodeVisitor):
    """Check whether a module imports `from __future__ import annotations`."""

    def __init__(self) -> None:
        self.found = False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "__future__":
            for alias in node.names:
                if alias.name == "annotations":
                    self.found = True

    def generic_visit(self, node: ast.AST) -> None:
        return


def _module_defers_annotations(module_node: ast.Module) -> bool:
    probe = _FutureAnnotationsProbe()
    for stmt in module_node.body:
        probe.visit(stmt)
        if probe.found:
            return True
    return False


@dataclass(frozen=True, kw_only=True)
class DispatchToPolymorphismOperation(SourceReprovedOperation):
    """Re-derive one function's closed dispatch as strategy subclasses."""

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        target_identifier, target_digest, node = self.target_node_from_context(snapshot)
        return self.source_edits_for_target_node(
            snapshot,
            target_identifier,
            target_digest,
            node,
        )

    def current_source_authority_claims(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[AuthorityClaim, ...]:
        _target_identifier, target_digest, node = self.target_node_from_context(context)
        source = self.required_source(context, target_digest, node)
        return (
            AuthorityClaim(
                claimed_symbol=source.base_name,
                authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                file_path=target_digest.file_path,
                qualname=source.base_name,
            ),
        )

    def current_source_architecture_guard_rules(
        self,
        context: CodemodSelectorContext,
    ) -> tuple[ArchitectureGuardRule, ...]:
        _target_identifier, target_digest, node = self.target_node_from_context(context)
        source = self.required_source(context, target_digest, node)
        source_file = context.source_index.file_by_id[target_digest.file_id]
        return (
            ArchitectureGuardRule(
                rule_id=f"{source.base_name}-declaration-owned-dispatch",
                constraints=(
                    ForbiddenDispatchArchitectureGuardConstraint(
                        (source.dispatch_function.axis.source,)
                    ),
                ),
                scopes=(
                    ArchitectureGuardTargetScope(
                        file_path=(
                            source_file.module_path_identity.declared_source_relative_path.as_posix()
                        ),
                        target_qualname=target_digest.qualname,
                    ),
                ),
                reason="dispatch cases execute on the generated nominal leaves",
            ),
        )

    def source_edits_for_target_node(
        self,
        context: CodemodSelectorContext,
        target_identifier: str,
        target_digest: AstTargetDigest,
        node: AstTargetNode,
    ) -> tuple[NominalSourceEdit, ...]:
        del target_identifier
        source = self.required_source(context, target_digest, node)
        _require_support_imports_preserve_dependency_boundary(
            context,
            target_digest.file_path,
            source.support_import_sources,
        )
        support_conflicts = source.support_binding_conflicts(
            context.module_nodes_by_file_path[target_digest.file_path]
        )
        if support_conflicts:
            raise NeedsInput(
                "Dispatch support names already have incompatible bindings: "
                f"{support_conflicts!r}",
                NeededInput.SOURCE_CHANGE,
            )
        return (
            *self.import_mutations(
                context,
                target_digest.file_path,
                source,
            ),
            self.family_insertion_replacement(
                context,
                target_digest,
                source,
            ),
            self.function_body_replacement(
                target_digest,
                source,
                context.sources_by_file_path,
            ),
        )

    @staticmethod
    def required_source(
        context: CodemodSelectorContext,
        target_digest: AstTargetDigest,
        node: AstTargetNode,
    ) -> DispatchPolymorphismSource:
        module_node = context.module_nodes_by_file_path[target_digest.file_path]
        host = DispatchPolymorphismHost.for_target(
            target_digest,
            node,
            module_node,
        )
        source = DispatchPolymorphismSource.from_host(
            host,
            existing_module_names=LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                module_node.body
            ),
        )
        if source is None:
            raise NeedsInput(
                f"Target {target_digest.qualname!r} is not a supported literal dispatch",
                NeededInput.OPERATION,
            )
        for arm in source.extraction.arms:
            host.rewrite_case_statements(arm.statements, target_digest.qualname)
            guard_statements = arm.guard_return_statements()
            if guard_statements:
                host.rewrite_case_statements(
                    guard_statements,
                    target_digest.qualname,
                )
        return source

    def import_mutations(
        self,
        context: CodemodSelectorContext,
        source_path: str,
        source: DispatchPolymorphismSource,
    ) -> tuple[ModuleImportMutation, ...]:
        return tuple(
            replacement
            for import_source in source.support_import_sources
            for replacement in EnsureImportOperation(
                target=SourceRewriteTarget(file_path=source_path),
                import_source=import_source,
                rationale=self.rationale_text("Import dispatch strategy support."),
            ).source_edits(context)
        )

    def family_insertion_replacement(
        self,
        context: CodemodSelectorContext,
        target_digest: AstTargetDigest,
        source: DispatchPolymorphismSource,
    ) -> SourceInsertion:
        conflicts = self.class_name_conflicts(
            context,
            target_digest,
            source.class_names,
        )
        if conflicts:
            raise NeedsInput(
                f"Dispatch class names already exist: {conflicts!r}",
                NeededInput.OWNER_PICK,
            )
        if len(frozenset(source.class_names)) != len(source.class_names):
            raise NeedsInput(
                f"Dispatch literals derive duplicate class names: {source.class_names!r}",
                NeededInput.OWNER_PICK,
            )
        insertion_line = NamedDeclarationSourceAuthority(
            source.host.insertion_anchor,
            context.sources_by_file_path[target_digest.file_path],
        ).declaration_line_span.start_line
        module_node = context.module_nodes_by_file_path[target_digest.file_path]
        declared_interpreter = DeclaredInterpreter.of(Path(target_digest.file_path))
        self_reference_resolves = (
            declared_interpreter.lazy_annotations
            or _module_defers_annotations(module_node)
            or ModuleReferenceScope(module_node).resolves(
                source.base_name,
                insertion_line,
                annotation=True,
                interpreter=declared_interpreter,
            )
        )
        return SourceInsertion(
            file_path=target_digest.file_path,
            insertion_line=insertion_line,
            inserted_lines=SourceTargetEditor.source_lines(
                source.family_source(self_reference_resolves=self_reference_resolves)
                + "\n\n\n"
            ),
            rationale=self.rationale_text(
                f"Insert dispatch strategy family {source.base_name!r}."
            ),
        )

    def function_body_replacement(
        self,
        target_digest: AstTargetDigest,
        source: DispatchPolymorphismSource,
        source_by_path: Mapping[str, str],
    ) -> SourceSpanReplacement:
        replaced_statements = source.extraction.replaced_statements
        if not replaced_statements:
            raise NeedsInput(
                "dispatch function has no dispatch statements",
                NeededInput.OPERATION,
            )
        body_start = replaced_statements[0].lineno
        body_end = replaced_statements[-1].end_lineno or replaced_statements[-1].lineno
        body_indent = SourceTargetEditor(
            source_by_path,
            target_digest,
        ).indentation_for_line(body_start)
        return SourceSpanReplacement(
            file_path=target_digest.file_path,
            span=SourceLineSpan(body_start, body_end),
            replacement_lines=tuple(
                f"{body_indent}{line}\n" for line in source.dispatch_call_lines()
            ),
            rationale=self.rationale_text(
                f"Replace literal dispatch in {target_digest.qualname!r}."
            ),
        )

    @staticmethod
    def class_name_conflicts(
        context: CodemodSelectorContext,
        target: AstTargetDigest,
        class_names: tuple[str, ...],
    ) -> tuple[str, ...]:
        return sorted_tuple(
            frozenset(class_names)
            & LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                context.module_nodes_by_file_path[target.file_path].body
            )
        )


class LiteralDispatchFindingRecipeSynthesizer(
    FindingRecipeSynthesizer,
    AutoRegisterStrategyFamilyConcept,
):
    """Build strategy-family recipes for simple literal dispatch findings."""

    non_convertible_needs: ClassVar[NeededInput] = NeededInput.OPERATION

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "literal dispatch synthesis requires a source selector context",
                (NeededInput.PROOF,),
            )
        return self.rejected_evaluation(
            "synthesizing a new module-local AutoRegisterMeta dispatch family for a "
            "single dispatch site would immediately violate `single_site_family`; "
            "place the behavior on the value's owning class family or share the family across multiple sites",
            (NeededInput.OWNER_PICK,),
        )

    def dispatch_target(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> AstTargetDigest:
        """The one rewritable dispatch function or method, or a NeedsInput naming the premise that failed."""

        action_keys = self.action_keys_for_finding(finding)
        if len(action_keys) != 1:
            raise NeedsInput(
                f"the finding has {len(action_keys)} source action keys, not one",
                NeededInput.PROOF,
            )
        (action_key,) = action_keys
        target_ids = TargetSetExpressionSelector(
            include=(FindingEvidenceTargetSelector.from_findings((finding,)),),
            require=(
                SourceIndexTargetSelector(
                    node_kinds=(AstTargetNodeKind.FUNCTION, AstTargetNodeKind.METHOD),
                    file_paths=(action_key.file_path,),
                ),
            ),
        ).target_ids(context)
        targets = tuple(
            context.source_index.target_by_id[target_id] for target_id in target_ids
        )
        if len(targets) > 1:
            subject_parts = action_key.subject_name.split(".")
            subject_leaf = subject_parts[-1]
            subject_part_set = frozenset(subject_parts)
            exact = tuple(
                candidate
                for candidate in targets
                if candidate.qualname == action_key.subject_name
                or candidate.qualname.replace(".<locals>.", ".") == action_key.subject_name
                or (
                    candidate.qualname.endswith(f".{subject_leaf}")
                    and frozenset(
                        candidate.qualname.replace(".<locals>.", ".").split(".")
                    )
                    == subject_part_set
                )
            )
            if len(exact) == 1:
                targets = exact
        if len(targets) != 1:
            raise NeedsInput(
                f"{len(targets)} function or method targets matched dispatch action "
                f"{action_key.subject_name!r}, not one",
                NeededInput.PROOF,
            )
        (target,) = targets
        module_node = context.module_nodes_by_file_path[target.file_path]
        host = DispatchPolymorphismHost.for_target(
            target,
            context.ast_target_nodes_by_id[target.target_id],
            module_node,
        )
        source = DispatchPolymorphismSource.from_host(
            host,
            existing_module_names=LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                module_node.body
            ),
        )
        if source is None:
            raise NeedsInput(
                f"{target.qualname!r} is not a mechanically supported "
                "literal dispatch with terminal case bodies; extract the "
                "closed-axis authority with the replacement scaffold before simulating",
                self.non_convertible_needs,
            )
        _require_support_imports_preserve_dependency_boundary(
            context,
            target.file_path,
            source.support_import_sources,
        )
        return target

    def recipe_from_target(
        self,
        finding: RefactorFinding,
        target: AstTargetDigest,
    ) -> RefactorRecipe:
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-dispatch-to-polymorphism",
            reason="Replace literal dispatch with AutoRegisterMeta strategy family.",
        ).with_operation(
            DispatchToPolymorphismOperation(
                target=SourceRewriteTarget(target_id=target.target_id),
                rationale="",
            )
        )

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        evidence = finding.primary_evidence
        if evidence is None:
            return ()
        if not finding.metrics.plan_dispatch_axis:
            return ()
        if not finding.metrics.plan_literal_cases:
            return ()
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((evidence.file_path, evidence.subject_symbol),),
        )


class NumericLiteralDispatchFindingRecipeSynthesizer(
    LiteralDispatchFindingRecipeSynthesizer
):
    """Build recipes for closed numeric-literal dispatch functions."""


class LiteralDispatchLeadRecipeSynthesizer(
    LiteralDispatchFindingRecipeSynthesizer,
):
    """Synthesize recipes for provable synchronous leads; route open leads to source design."""

    non_convertible_needs = NeededInput.SOURCE_CHANGE


def _require_support_imports_preserve_dependency_boundary(
    context: CodemodSelectorContext,
    file_path: str,
    support_import_sources: Iterable[str],
) -> None:
    """Refuse injecting third-party dispatch support into stdlib-only modules or repos without that dependency."""

    graph = context.module_import_graph
    repo_roots = graph.repository_external_roots
    if not repo_roots:
        return
    module_name = graph.module_name_for_file_path(file_path)
    if module_name is None:
        return
    target_roots = graph.transitive_external_roots(module_name)
    for import_source in support_import_sources:
        introduced = graph.introduced_external_roots_for_import_source(
            importing_file_path=file_path,
            import_source=import_source,
        )
        if not introduced:
            continue
        if not target_roots:
            raise NeedsInput(
                f"dispatch strategy support `{import_source.strip()}` would introduce "
                f"third-party dependency {introduced!r} into stdlib-only module `{module_name}`",
                NeededInput.SOURCE_CHANGE,
            )
        missing_from_repo = tuple(root for root in introduced if root not in repo_roots)
        if missing_from_repo:
            raise NeedsInput(
                f"dispatch strategy support `{import_source.strip()}` would introduce "
                f"unimported third-party dependency {missing_from_repo!r} into `{module_name}`",
                NeededInput.SOURCE_CHANGE,
            )


def dispatch_strategy_base_name(function_name: str) -> str:
    function_suffix = CLASS_NAME_ALGEBRA.pascal_identifier(function_name)
    if function_suffix:
        return f"{function_suffix}DispatchCase"
    return "DispatchCase"
