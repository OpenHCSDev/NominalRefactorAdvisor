"""Detectors for silent input/exception swallowers, embedded foreign code literals,
and cross-module cloned `DeclaredFamily` roots.

Every detector here flags a concrete, high-precision structural defect that lets
missing inputs, programming bugs, inline non-Python applications, or parallel
registries pass static checks silently:

- `EmbeddedCodeLiteralDetector` (`BOUND-5`): non-docstring multiline string literals
  embedding substantial HTML/CSS/JS, JavaScript, shell, or SQL DDL source code.
- `SilentMissingPathFallbackDetector`: positive `.is_file()` / `.exists()` / `.is_dir()`
  guards that drop entries from a declared path collection or silently substitute an
  empty container or `Default*` / `Fallback*` family member.
- `SilentExceptionFallbackDetector` (`BOUND-7` EAFP bypass + broad silent swallow):
  `except AttributeError` (with optional `TypeError`/`IndexError`/`KeyError`/`ValueError`)
  or broad `except Exception`/`BaseException`/bare `except` whose handler body silently
  swallows the error into a constant, empty container, `None`, `pass`, or `continue`.
- `ClonedDeclaredFamilyDetector` (`MEMB-1` / `TIME-1`): two or more unrelated modules
  declaring distinct `DeclaredFamily` root classes with the same name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast

from nominal_refactor_advisor.foreign_family import StatementBlock
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    PerModuleIssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import (
    RefactorFinding,
    SilentExceptionFallbackMetrics,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import (
    SourceDesignLeadRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.manual_wire_codec import (
    _PureFromPayloadRepair,
    _PureFromWireRepair,
    _PureToWireRepair,
    _RedundantCoerceWireFieldRepair,
)
from nominal_refactor_advisor.refactors.silent_exception_fallback import (
    caught_exception_names,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.manual_wire_codec import DeriveWireRecordOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactor_concepts import ManualWireCodecConcept
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.manual_wire_codec import _SUMMARY_SYMBOL_RE
from nominal_refactor_advisor.refactors.manual_wire_codec import _prove_manual_wire_codec
from nominal_refactor_advisor.refactors.silent_exception_fallback import NarrowImportExceptionOperation
from nominal_refactor_advisor.refactors.silent_exception_fallback import NarrowImportExceptionProof
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.refactor_concepts import SilentExceptionFallbackConcept
from nominal_refactor_advisor.refactors.silent_exception_fallback import UnwrapProvedAttributeTryOperation
from nominal_refactor_advisor.refactors.silent_exception_fallback import UnwrapProvedAttributeTryProof
from nominal_refactor_advisor.refactors.silent_exception_fallback import _locate_try_and_handler
from nominal_refactor_advisor.refactors.silent_exception_fallback import _scope_for_target
from nominal_refactor_advisor.refactor_concepts import SubclassLookupFamilyConcept
from nominal_refactor_advisor.refactors.subclass_lookup_family import SubclassLookupToDeclaredFamilyOperation
from nominal_refactor_advisor.refactors.subclass_lookup_family import SubclassLookupToDeclaredFamilyProof


@dataclass(frozen=True)
class ForeignCodeLanguage:
    """One non-Python language recognized inside large Python string literals."""

    label: str
    markers: tuple[str, ...]
    strong_markers: tuple[str, ...] = ()

    def matches(self, lowered: str) -> bool:
        if any(marker in lowered for marker in self.strong_markers):
            return True
        return sum(1 for marker in self.markers if marker in lowered) >= 2


_FOREIGN_CODE_LANGUAGES: tuple[ForeignCodeLanguage, ...] = (
    ForeignCodeLanguage(
        label="HTML/CSS/JS",
        markers=(
            "<html",
            "<script",
            "<style",
            "document.queryselector",
            "document.getelementbyid",
            "addeventlistener(",
            "innerhtml",
            "window.",
        ),
        strong_markers=("<!doctype html",),
    ),
    ForeignCodeLanguage(
        label="JavaScript",
        markers=(
            "await import(",
            "process.stdout",
            "json.stringify(",
            "export default",
            "const ",
            "function ",
        ),
    ),
    ForeignCodeLanguage(
        label="Shell",
        markers=(
            "#!/bin/bash",
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "set -eo pipefail",
        ),
    ),
    ForeignCodeLanguage(
        label="SQL",
        markers=(
            "create table",
            "alter table",
            "primary key",
            "foreign key",
        ),
    ),
)

_EMBEDDED_CODE_MIN_LINES = 20
_EMBEDDED_CODE_MIN_CHARS = 1500

_EXISTENCE_METHODS = frozenset({"is_file", "exists", "is_dir"})
_FILESYSTEM_DISCOVERY_SOURCES = frozenset(
    {"iterdir", "glob", "rglob", "parents", "scandir", "walk"}
)
_EMPTY_CONTAINER_CALLS = frozenset({"set", "frozenset", "list", "tuple", "dict"})
_DEFAULT_CONSTRUCTOR_PREFIXES = ("Default", "Fallback")

_BROAD_EXCEPTION_NAMES = frozenset({"Exception", "BaseException"})
_EAFP_ATTRIBUTE_COMPANIONS = frozenset(
    {"AttributeError", "TypeError", "IndexError", "KeyError", "ValueError"}
)


def _docstring_node_ids(tree: ast.Module) -> frozenset[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        for first in (statement for block in StatementBlock.within((node,)) for statement in block.body[:1]):
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ids.add(id(first.value))
    return frozenset(ids)


def _string_literal_text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [
            part.value
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        ]
        return "".join(parts) if parts else None
    return None


def _embedded_code_language(text: str) -> tuple[str, int, int] | None:
    line_count = text.count("\n") + 1
    char_count = len(text)
    if line_count < _EMBEDDED_CODE_MIN_LINES and char_count < _EMBEDDED_CODE_MIN_CHARS:
        return None
    lowered = text.lower()
    for language in _FOREIGN_CODE_LANGUAGES:
        if language.matches(lowered):
            return language.label, line_count, char_count
    return None


_OPTIONAL_PATH_READ_METHODS = frozenset({"read_text", "read_bytes"})


def _positive_existence_call_node(node: ast.AST) -> ast.Call | None:
    """Return a positive (non-negated) `.is_file()` / `.exists()` / `.is_dir()` call
    inside a boolean guard expression, ignoring negated checks (`if not p.exists()`)."""

    match node:
        case ast.UnaryOp(op=ast.Not()):
            return None
        case ast.Call(
            func=ast.Attribute(attr=attr),
            args=[],
            keywords=[],
        ) if attr in _EXISTENCE_METHODS:
            return node
        case ast.BoolOp(values=values):
            for value in values:
                hit = _positive_existence_call_node(value)
                if hit is not None:
                    return hit
            return None
        case _:
            return None


class _DerivedChildPathExprVisitor(ast.NodeVisitor):
    """Classify derived child-path expressions via `ast.NodeVisitor` dispatch."""

    def generic_visit(self, node: ast.AST) -> bool:
        del node
        return False

    def visit_Div(self, node: ast.Div) -> bool:
        del node
        return True

    def visit_BinOp(self, node: ast.BinOp) -> bool:
        return bool(self.visit(node.op))

    def visit_NamedExpr(self, node: ast.NamedExpr) -> bool:
        return bool(self.visit(node.value))

    def visit_Call(self, node: ast.Call) -> bool:
        if not node.args:
            return False
        return _JoinCallableVisitor(len(node.args)).matches(node.func)


class _PathJoinMethod(ABC, metaclass=AutoRegisterMeta):
    """One attribute-call form that builds a child path under a candidate root."""

    __registry__: ClassVar[dict[object, type[_PathJoinMethod]]] = {}
    __registry_key__ = "attr"
    __skip_if_no_key__ = True
    attr: ClassVar[str]

    @classmethod
    @abstractmethod
    def matches(cls, node: ast.Attribute, arg_count: int) -> bool:
        raise NotImplementedError


class _JoinpathMethod(_PathJoinMethod):
    attr = "joinpath"

    @classmethod
    def matches(cls, node: ast.Attribute, arg_count: int) -> bool:
        del node
        return arg_count >= 1


class _OsPathJoinMethod(_PathJoinMethod):
    attr = "join"

    @classmethod
    def matches(cls, node: ast.Attribute, arg_count: int) -> bool:
        return arg_count >= 2 and _PATH_ATTR_VISITOR.matches(node.value)


class _JoinCallableVisitor(ast.NodeVisitor):
    """Match `.joinpath(child, ...)` and `*.path.join(root, child, ...)` callables."""

    def __init__(self, arg_count: int) -> None:
        self._arg_count = arg_count

    def matches(self, func: ast.AST) -> bool:
        return bool(self.visit(func))

    def generic_visit(self, node: ast.AST) -> bool:
        del node
        return False

    def visit_Attribute(self, node: ast.Attribute) -> bool:
        handler = _PathJoinMethod.__registry__.get(node.attr)
        return handler is not None and handler.matches(node, self._arg_count)


class _PathAttrVisitor(ast.NodeVisitor):
    def matches(self, node: ast.AST) -> bool:
        return bool(self.visit(node))

    def generic_visit(self, node: ast.AST) -> bool:
        del node
        return False

    def visit_Attribute(self, node: ast.Attribute) -> bool:
        return node.attr == "path"


class _NameIdVisitor(ast.NodeVisitor):
    def generic_visit(self, node: ast.AST) -> str | None:
        del node
        return None

    def visit_Name(self, node: ast.Name) -> str:
        return node.id


class _DerivedIterableVisitor(ast.NodeVisitor):
    def generic_visit(self, node: ast.AST) -> bool:
        del node
        return False

    def visit_Tuple(self, node: ast.Tuple | ast.List) -> bool:
        return bool(node.elts) and all(
            _DERIVED_CHILD_PATH_EXPR.visit(elt) for elt in node.elts
        )

    visit_List = visit_Tuple


class _AttrReceiverVisitor(ast.NodeVisitor):
    def generic_visit(self, node: ast.AST) -> ast.AST | None:
        del node
        return None

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        return node.value


_DERIVED_CHILD_PATH_EXPR = _DerivedChildPathExprVisitor()
_PATH_ATTR_VISITOR = _PathAttrVisitor()
_NAME_ID_VISITOR = _NameIdVisitor()
_DERIVED_ITERABLE_VISITOR = _DerivedIterableVisitor()
_ATTR_RECEIVER_VISITOR = _AttrReceiverVisitor()


def _is_derived_child_path_probe(
    call: ast.Call, derived_path_names: frozenset[str] = frozenset()
) -> bool:
    """Whether an existence check probes a derived `/` child marker/receipt path
    (inline or bound via a comprehension generator such as `for candidate in (Path(root) / path,)`)."""

    receiver = _ATTR_RECEIVER_VISITOR.visit(call.func)
    if receiver is None:
        return False
    if _DERIVED_CHILD_PATH_EXPR.visit(receiver):
        return True
    bound = _NAME_ID_VISITOR.visit(receiver)
    return bound is not None and bound in derived_path_names


def _comprehension_derived_path_binding(generator: ast.comprehension) -> tuple[str | None, bool]:
    """Return `(target_name, is_derived_path)` for a simple comprehension generator binding."""

    name = _NAME_ID_VISITOR.visit(generator.target)
    if name is None:
        return None, False
    return name, bool(_DERIVED_ITERABLE_VISITOR.visit(generator.iter))


def _is_explicit_optional_path_read(
    existence_call: ast.Call, ifexp: ast.IfExp
) -> bool:
    """Whether `ifexp` is `path.read_text(...)[.strip()] if path.is_file() else None`."""

    match ifexp.orelse:
        case ast.Constant(value=None):
            pass
        case _:
            return False
    match existence_call:
        case ast.Call(func=ast.Attribute(value=tested_path)):
            tested_source = ast.unparse(tested_path)
        case _:
            return False
    current: ast.expr = ifexp.body
    while isinstance(current, ast.Call):
        match current.func:
            case ast.Attribute(value=receiver, attr=attr):
                if (
                    attr in _OPTIONAL_PATH_READ_METHODS
                    and ast.unparse(receiver) == tested_source
                ):
                    return True
                current = receiver
            case _:
                return False
    return False


def _is_filesystem_discovery_iterable(iterable: ast.expr) -> bool:
    for node in ast.walk(iterable):
        if isinstance(node, ast.Attribute) and node.attr in _FILESYSTEM_DISCOVERY_SOURCES:
            return True
        if isinstance(node, ast.Name) and node.id in {"os", "glob"}:
            return True
    return False


def _is_empty_or_sentinel_fallback(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and expr.value in (None, "", False, 0):
        return True
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return len(expr.elts) == 0
    if isinstance(expr, ast.Dict):
        return len(expr.keys) == 0
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in _EMPTY_CONTAINER_CALLS
        and not expr.args
        and not expr.keywords
    ):
        return True
    return False


def _default_fallback_constructor_name(expr: ast.expr) -> str | None:
    """Match `DefaultFoo(...)` or `DefaultFoo(...).method(...)`."""

    current: ast.expr = expr
    while isinstance(current, ast.Call):
        func = current.func
        if isinstance(func, ast.Name) and func.id.startswith(
            _DEFAULT_CONSTRUCTOR_PREFIXES
        ):
            return func.id
        if isinstance(func, ast.Attribute):
            if func.attr.startswith(_DEFAULT_CONSTRUCTOR_PREFIXES):
                return func.attr
            current = func.value
            continue
        break
    return None


def _is_silent_fallback_statement(
    statement: ast.stmt, caught_name: str | None
) -> bool:
    if isinstance(statement, (ast.Pass, ast.Continue)):
        return True
    if isinstance(statement, ast.Return):
        value = statement.value
        if value is None:
            return True
        if isinstance(value, ast.Name):
            return value.id != caught_name
        return isinstance(value, ast.Constant) or _is_empty_or_sentinel_fallback(value)
    if isinstance(statement, ast.Assign):
        value = statement.value
        if isinstance(value, ast.Name):
            return value.id != caught_name
        return isinstance(value, ast.Constant) or _is_empty_or_sentinel_fallback(value)
    return False


def _always_raises(statements: list[ast.stmt]) -> bool:
    """Whether every path through `statements` unconditionally raises."""

    for stmt in statements:
        if isinstance(stmt, ast.Raise):
            return True
        if isinstance(stmt, ast.If) and stmt.orelse:
            if _always_raises(stmt.body) and _always_raises(stmt.orelse):
                return True
        if isinstance(stmt, ast.Try):
            if _always_raises(stmt.finalbody):
                return True
            if _always_raises(stmt.body) and all(
                _always_raises(handler.body) for handler in stmt.handlers
            ):
                return True
    return False


_TRACEBACK_CAPTURE_ATTRS = frozenset(
    {"format_exc", "format_exception", "exc_info"}
)
_DECLARED_FAMILY_CLASS_NAME = "DeclaredFamily"


def _formats_traceback(handler: ast.ExceptHandler) -> bool:
    """Whether `handler` captures traceback text (e.g. IPC/worker error forwarding)."""

    return any(
        isinstance(node, ast.Attribute) and node.attr in _TRACEBACK_CAPTURE_ATTRS
        for node in ast.walk(handler)
    )


def _expr_references_any_name(expr: ast.expr, names: frozenset[str]) -> bool:
    return any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in names
        for node in ast.walk(expr)
    )


_LOGGING_CALL_METHODS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
_LOGGING_RECEIVER_NAMES = frozenset(
    {"logger", "logging", "log", "_logger", "_log", "warnings"}
)


class _ExceptionBoundaryVisitor(ShallowAstNodeProbe):
    """Collect carried exception bindings and statement-level calls for a handler prefix."""

    def __init__(self, caught_name: str) -> None:
        self.carried: set[str] = {caught_name}
        self.calls: list[ast.Call] = []

    def _visit_block(self, statements: Sequence[ast.stmt]) -> None:
        for stmt in statements:
            self.visit(stmt)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        target_name = _NAME_ID_VISITOR.visit(node.targets[0])
        if target_name is not None and _expr_references_any_name(
            node.value, frozenset(self.carried)
        ):
            self.carried.add(target_name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = _NAME_ID_VISITOR.visit(node.target)
        if target_name is None:
            return
        for assigned_value in optional_values(node):
            if _expr_references_any_name(assigned_value, frozenset(self.carried)):
                self.carried.add(target_name)

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)

    def visit_Await(self, node: ast.Await) -> None:
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)

    def visit_If(self, node: ast.If) -> None:
        self._visit_block(node.body)
        self._visit_block(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self._visit_block(node.body)
        self._visit_block(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self._visit_block(node.body)
        self._visit_block(node.orelse)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_block(node.body)
        self._visit_block(node.orelse)

    def visit_With(self, node: ast.With) -> None:
        self._visit_block(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_block(node.body)


class _CallFuncKindVisitor(ast.NodeVisitor):
    """Classify a call target as logging/print or `.exception(...)` without type switches."""

    def generic_visit(self, node: ast.AST) -> tuple[bool, bool]:
        del node
        return False, False

    def visit_Name(self, node: ast.Name) -> tuple[bool, bool]:
        return node.id == "print", False

    def visit_Attribute(self, node: ast.Attribute) -> tuple[bool, bool]:
        is_exception_log = node.attr == "exception"
        if node.attr not in _LOGGING_CALL_METHODS:
            return False, is_exception_log
        direct_recv = _NAME_ID_VISITOR.visit(node.value)
        if direct_recv is not None and direct_recv in _LOGGING_RECEIVER_NAMES:
            return True, is_exception_log
        if ast.unparse(node.value).startswith("logging.getLogger("):
            return True, is_exception_log
        attr_recv = _ATTR_RECEIVER_VISITOR.visit(node.value)
        if attr_recv is not None:
            inner_attr = ast.unparse(node.value).rsplit(".", 1)[-1]
            if inner_attr in _LOGGING_RECEIVER_NAMES:
                return True, is_exception_log
        return False, is_exception_log


class _ReturnExprVisitor(ast.NodeVisitor):
    """Extract `(is_return, returned_expr)` from a trailing handler statement."""

    def generic_visit(self, node: ast.AST) -> tuple[bool, ast.expr | None]:
        del node
        return False, None

    def visit_Return(self, node: ast.Return) -> tuple[bool, ast.expr | None]:
        return True, node.value


_CALL_FUNC_KIND_VISITOR = _CallFuncKindVisitor()
_RETURN_EXPR_VISITOR = _ReturnExprVisitor()


def _call_passes_any_name(call: ast.Call, names: frozenset[str]) -> bool:
    return any(_expr_references_any_name(arg, names) for arg in call.args) or any(
        _expr_references_any_name(kw.value, names) for kw in call.keywords
    )


def _is_nonzero_int_exit_code(expr: ast.expr) -> bool:
    rendered = ast.unparse(expr)
    return rendered.isdigit() and int(rendered) > 0


def _is_exception_boundary(handler: ast.ExceptHandler) -> bool:
    """Whether `handler` explicitly reports/forwards the caught exception at a boundary.

    Covers three explicit error boundaries when `handler` binds `except ... as err:`:
    1. Returning a non-empty value carrying `err` (e.g. an error payload/result).
    2. Process/CLI failure exit: reporting `err` (or logging `.exception`) and
       returning a non-zero integer exit code (e.g. `return 1`).
    3. Error sink: forwarding `err` to a non-logging call (an error holder, failure
       callback, UI presenter, `errors.append`) before the handler returns, continues
       or passes; the error reached its owner, whatever the handler does next.
    """

    caught_name = handler.name
    if not caught_name or not handler.body:
        return False
    is_return, returned = _RETURN_EXPR_VISITOR.visit(handler.body[-1])
    prefix = handler.body[:-1]
    collector = _ExceptionBoundaryVisitor(caught_name)
    for stmt in prefix:
        collector.visit(stmt)
    carried = frozenset(collector.carried)
    if any(
        not _CALL_FUNC_KIND_VISITOR.visit(call.func)[0] and _call_passes_any_name(call, carried)
        for call in collector.calls
    ):
        return True
    if not is_return or returned is None:
        return False
    if _is_nonzero_int_exit_code(returned):
        return bool(prefix) and any(
            _call_passes_any_name(call, carried)
            or _CALL_FUNC_KIND_VISITOR.visit(call.func)[1]
            for call in collector.calls
        )
    if _is_empty_or_sentinel_fallback(returned):
        return False
    return _expr_references_any_name(returned, carried)


def _is_broad_swallow_body(handler: ast.ExceptHandler) -> bool:
    """Whether a broad `except` handler swallows errors into a fallback or degraded return."""

    if not handler.body or _always_raises(handler.body) or _formats_traceback(handler):
        return False
    if _is_exception_boundary(handler):
        return False
    if len(handler.body) == 1:
        stmt = handler.body[0]
        if _is_silent_fallback_statement(stmt, handler.name):
            return True
        return isinstance(stmt, ast.Return)
    return isinstance(handler.body[-1], (ast.Return, ast.Continue, ast.Pass))


def _silent_exception_description(handler: ast.ExceptHandler) -> str | None:
    names = caught_exception_names(handler)
    if not names:
        return None
    name_set = set(names)
    if "bare except" in name_set or bool(name_set & _BROAD_EXCEPTION_NAMES):
        if not _is_broad_swallow_body(handler):
            return None
        rendered_action = ast.unparse(handler.body[-1])
        prefix = f"{len(handler.body)}-stmt " if len(handler.body) > 1 else ""
        return f"broad {prefix}`except ({', '.join(names)}): ... {rendered_action}`" if prefix else f"broad `except ({', '.join(names)}): {rendered_action}`"
    if len(handler.body) != 1 or not _is_silent_fallback_statement(
        handler.body[0], handler.name
    ):
        return None
    if "AttributeError" in name_set and name_set <= _EAFP_ATTRIBUTE_COMPANIONS:
        rendered_action = ast.unparse(handler.body[0])
        return f"EAFP `except ({', '.join(names)}): {rendered_action}`"
    return None


class EmbeddedCodeLiteralDetector(
    PerModuleIssueDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Detect substantial foreign code (HTML/CSS/JS, JS, shell, SQL) embedded in strings."""

    source_change_reason = (
        "extract this embedded foreign code literal into an owned source asset file and loader"
    )

    finding_spec = finding_spec_template(
        PatternId.EMBEDDED_CODE_LITERAL,
        "Embedded foreign code literal belongs in an owned source file (BOUND-5)",
        "Non-Python code inside a large Python string literal is invisible to linters, syntax checkers, and static analysis, and duplicates Python domain labels/contracts by hand.",
        "a checked asset file (`.html`, `.mjs`, `.sh`, `.sql`) loaded from package data",
        "non-docstring multiline string literal with >= 20 lines or >= 1500 characters containing foreign code markers",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.SEMANTIC_STRING_LITERAL,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        index = module.syntax_index
        docstrings = _docstring_node_ids(module.module)
        joined_child_ids = {
            id(part)
            for _node_index, joined in index.indexed_nodes_of_type(ast.JoinedStr)
            for part in joined.values
        }
        findings: list[RefactorFinding] = []
        for node_index, node in sorted(
            (
                *index.indexed_nodes_of_type(ast.Constant),
                *index.indexed_nodes_of_type(ast.JoinedStr),
            )
        ):
            if id(node) in docstrings or id(node) in joined_child_ids:
                continue
            text = _string_literal_text(node)
            if text is None:
                continue
            detected = _embedded_code_language(text)
            if detected is None:
                continue
            language, line_count, char_count = detected
            symbol = index.lexical_symbol(node_index)
            findings.append(
                self.build_finding(
                    f"`{symbol}` embeds {line_count} lines ({char_count:,} chars) of "
                    f"{language} code in a Python string literal (BOUND-5); move it to "
                    "an owned source asset.",
                    (SourceLocation(module.file_path, node.lineno, symbol),),
                )
            )
        return findings


class SilentMissingPathFallbackDetector(
    PerModuleIssueDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    """Detect existence guards that silently drop missing paths or substitute defaults."""

    source_change_reason = (
        "choose the missing-path contract in source (fail loud or declare an explicit optional boundary)"
    )

    finding_spec = finding_spec_template(
        PatternId.SILENT_MISSING_PATH_FALLBACK,
        "Path existence guard silently drops missing inputs or falls back to a default",
        "Filtering a declared path list by `.is_file()`/`.exists()`/`.is_dir()`, or returning an empty container / `Default*` fallback when a path is absent, hides missing artifacts and typos behind exit code 0.",
        "fail-loud path validation at the boundary, raising `FileNotFoundError` when a declared input is absent",
        "comprehension filtering a non-discovery iterable by a positive existence check, or ternary/`or` falling back to empty/`Default*`",
        (CapabilityTag.FAIL_LOUD_CONTRACTS,),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        index = module.syntax_index
        findings: list[RefactorFinding] = []
        for node_index, node in sorted(
            (
                *index.indexed_nodes_of_type(ast.ListComp),
                *index.indexed_nodes_of_type(ast.SetComp),
                *index.indexed_nodes_of_type(ast.GeneratorExp),
            )
        ):
            derived_path_names: set[str] = set()
            for generator in node.generators:
                bound_name, is_derived = _comprehension_derived_path_binding(generator)
                if bound_name is not None:
                    if is_derived:
                        derived_path_names.add(bound_name)
                    else:
                        derived_path_names.discard(bound_name)
                if _is_filesystem_discovery_iterable(generator.iter):
                    continue
                frozen_derived = frozenset(derived_path_names)
                existence_call = next(
                    (
                        hit
                        for condition in generator.ifs
                        if (hit := _positive_existence_call_node(condition)) is not None
                        and not _is_derived_child_path_probe(hit, frozen_derived)
                    ),
                    None,
                )
                if existence_call is not None:
                    existence = ast.unparse(existence_call)
                    symbol = index.lexical_symbol(node_index)
                    findings.append(
                        self.build_finding(
                            f"`{symbol}` filters a path collection with `{existence}`, "
                            "silently dropping missing inputs instead of failing loud.",
                            (SourceLocation(module.file_path, node.lineno, symbol),),
                        )
                    )
                    break
        for node_index, ifexp in index.indexed_nodes_of_type(ast.IfExp):
            existence_call = _positive_existence_call_node(ifexp.test)
            if existence_call is None:
                continue
            existence = ast.unparse(existence_call)
            symbol = index.lexical_symbol(node_index)
            default_ctor = _default_fallback_constructor_name(ifexp.orelse)
            if default_ctor is not None:
                findings.append(
                    self.build_finding(
                        f"`{symbol}` guards `{existence}` with silent fallback to "
                        f"`{default_ctor}`, masking a missing input path.",
                        (SourceLocation(module.file_path, ifexp.lineno, symbol),),
                    )
                )
            elif (
                isinstance(ifexp.body, ast.Call)
                and _is_empty_or_sentinel_fallback(ifexp.orelse)
                and not _is_explicit_optional_path_read(existence_call, ifexp)
            ):
                findings.append(
                    self.build_finding(
                        f"`{symbol}` wraps a call in `if {existence} else "
                        f"{ast.unparse(ifexp.orelse)}`, silently swallowing missing input.",
                        (SourceLocation(module.file_path, ifexp.lineno, symbol),),
                    )
                )
        for node_index, boolop in index.indexed_nodes_of_type(ast.BoolOp):
            if not isinstance(boolop.op, ast.Or) or len(boolop.values) < 2:
                continue
            default_ctor = _default_fallback_constructor_name(boolop.values[-1])
            if default_ctor is not None:
                symbol = index.lexical_symbol(node_index)
                findings.append(
                    self.build_finding(
                        f"`{symbol}` falls back via `or` to `{default_ctor}`, silently "
                        "substituting default data when the requested input is empty.",
                        (SourceLocation(module.file_path, boolop.lineno, symbol),),
                    )
                )
        return findings


class SilentExceptionFallbackDetector(
    PerModuleIssueDetector,
    FindingEvidenceActionKeysMixin,
    PrewarmTypeCheckerMixin,
    FindingRecipeSynthesizer,
    SilentExceptionFallbackConcept,
):
    """Detect EAFP `AttributeError` (`BOUND-7` bypass) and broad silent `except` swallowers."""

    finding_spec = finding_spec_template(
        PatternId.SILENT_EXCEPTION_FALLBACK,
        "Exception handler silently swallows attribute or runtime errors into a default",
        "Catching `AttributeError` to return/assign a default is `getattr(..., default)` (BOUND-7) in an EAFP disguise, and broad `except Exception` silent returns mask real bugs behind degraded defaults.",
        "a declared nominal contract on the receiver or fail-loud error propagation",
        "single-statement silent `except` handler catching `AttributeError` (non-I/O) or broad `Exception`/`BaseException`/bare `except`",
        (CapabilityTag.FAIL_LOUD_CONTRACTS,),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        index = module.syntax_index
        findings: list[RefactorFinding] = []
        for node_index, handler in index.indexed_nodes_of_type(ast.ExceptHandler):
            description = _silent_exception_description(handler)
            if description is None:
                continue
            symbol = index.lexical_symbol(node_index)
            findings.append(
                self.build_finding(
                    f"`{symbol}` silently swallows failures via {description}; declare "
                    "the capability or let the error fail loud.",
                    (SourceLocation(module.file_path, handler.lineno, symbol),),
                    metrics=SilentExceptionFallbackMetrics(
                        handler_signature=description
                    ),
                )
            )
        return findings

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "silent exception fallback synthesis needs source context and evidence locations",
                (NeededInput.PROOF,),
            )
        primary = finding.evidence[0]
        file_path = primary.file_path
        handler_line = primary.line
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            file_path,
            handler_line,
            handler_line,
        )
        if enclosing is not None:
            target = SourceRewriteTarget(target_id=enclosing.target_id)
        else:
            target = SourceRewriteTarget(file_path=file_path)

        try:
            _fp, _mod, _src, _func, scope_nodes = _scope_for_target(snapshot, target)
            _try_node, handler = _locate_try_and_handler(scope_nodes, handler_line)
        except ValueError as error:
            return self.stopped_evaluation(error)

        names = caught_exception_names(handler)
        is_broad = "bare except" in names or bool(set(names) & _BROAD_EXCEPTION_NAMES)

        try:
            if is_broad:
                narrow_proof = NarrowImportExceptionProof.proved(
                    snapshot, target, handler_line
                )
                narrow_op = NarrowImportExceptionOperation(
                    target=target,
                    handler_line=handler_line,
                )
                recipe = RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{narrow_op.operation_key()}",
                    reason=narrow_proof.rationale(),
                ).with_proved_operation(narrow_op, snapshot)
                return self.executable_evaluation(recipe)

            unwrap_proof = UnwrapProvedAttributeTryProof.proved(
                snapshot, target, handler_line
            )
            unwrap_op = UnwrapProvedAttributeTryOperation(
                target=target,
                handler_line=handler_line,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{unwrap_op.operation_key()}",
                reason=unwrap_proof.rationale(),
            ).with_proved_operation(unwrap_op, snapshot)
            return self.executable_evaluation(recipe)
        except ValueError as error:
            return self.stopped_evaluation(error)


@dataclass(frozen=True)
class ClonedDeclaredFamilyCandidate:
    """Two or more unrelated `DeclaredFamily` roots sharing one family name."""

    family_name: str
    roots: tuple[CompactIndexedClass, ...]

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return tuple(
            SourceLocation(root.file_path, root.line, root.qualname)
            for root in self.roots
        )


class ClonedDeclaredFamilyDetector(
    CompactClassRepositoryCandidateDetector[ClonedDeclaredFamilyCandidate],
    SourceDesignLeadRecipeSynthesizer,
):
    """Detect parallel `DeclaredFamily` roots with the same name across modules."""

    source_change_reason = (
        "consolidate the parallel `DeclaredFamily` roots onto one authoritative "
        "declaration and import it from every consumer module"
    )

    finding_spec = finding_spec_template(
        PatternId.CLONED_DECLARED_FAMILY,
        "Parallel DeclaredFamily roots with the same name split one family across modules",
        "Declaring a second `DeclaredFamily` root with the same name in another module creates a drifting copy of its members and metadata (MEMB-1 / TIME-1). Import the owning family instead.",
        "one `DeclaredFamily` root imported by every consumer module",
        "two or more unrelated classes directly inheriting `DeclaredFamily` with the same class name",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
        (ObservationTag.CLASS_FAMILY,),
    )

    supports_focused_report_scope = True

    def _candidates_for_class_index(
        self,
        index: CompactClassFamilyIndex,
        *,
        in_scope_paths: frozenset[str] | None = None,
    ) -> tuple[ClonedDeclaredFamilyCandidate, ...]:
        roots_by_name: dict[str, list[CompactIndexedClass]] = defaultdict(list)
        for indexed in index.classes_by_symbol.values():
            if any(
                base.rsplit(".", 1)[-1] == _DECLARED_FAMILY_CLASS_NAME
                for base in indexed.declared_base_names
            ):
                roots_by_name[indexed.simple_name].append(indexed)
        candidates: list[ClonedDeclaredFamilyCandidate] = []
        for family_name, group in sorted(roots_by_name.items()):
            if len(group) < 2:
                continue
            if in_scope_paths is not None and not any(
                root.file_path in in_scope_paths for root in group
            ):
                continue
            independent = tuple(
                sorted(
                    (
                        root
                        for root in group
                        if not any(
                            other.symbol in index.ancestor_symbols(root.symbol)
                            for other in group
                            if other.symbol != root.symbol
                        )
                    ),
                    key=lambda root: (root.file_path, root.line),
                )
            )
            if len(independent) >= 2:
                candidates.append(
                    ClonedDeclaredFamilyCandidate(
                        family_name=family_name,
                        roots=independent,
                    )
                )
        return tuple(candidates)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        index = CompactClassFamilyIndex.from_modules(modules.modules)
        return [
            self._finding_for_candidate(candidate)
            for candidate in self._candidates_for_class_index(
                index, in_scope_paths=in_scope_paths
            )
        ]

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ClonedDeclaredFamilyCandidate, ...]:
        del config
        return self._candidates_for_class_index(context.class_index)

    def _finding_for_candidate(
        self, candidate: ClonedDeclaredFamilyCandidate
    ) -> RefactorFinding:
        locations = ", ".join(
            f"`{root.symbol}` ({root.file_path}:{root.line})"
            for root in candidate.roots
        )
        return self.build_finding(
            f"`{candidate.family_name}` is declared as {len(candidate.roots)} "
            f"independent `DeclaredFamily` roots ({locations}): consolidate onto one "
            "owning declaration.",
            candidate.evidence,
        )


def _is_dataclass_class(node: ast.ClassDef) -> bool:
    for decorator in node.decorator_list:
        match decorator:
            case ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"):
                return True
            case ast.Call(func=ast.Name(id="dataclass") | ast.Attribute(attr="dataclass")):
                return True
    return False


def _has_classmethod_decorator(func: ast.FunctionDef) -> bool:
    return any(
        isinstance(dec, ast.Name) and dec.id == "classmethod"
        for dec in func.decorator_list
    )


def _method_scans_subclasses_by_key(func: ast.FunctionDef) -> str | None:
    """Return the matched key attribute when a `@classmethod` scans `cls.__subclasses__()` by key."""

    if not _has_classmethod_decorator(func) or len(func.args.args) < 2:
        return None
    param_names = {arg.arg for arg in (*func.args.args[1:], *func.args.kwonlyargs)}
    has_subclasses_call = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "__subclasses__"
        and not node.args
        for node in ast.walk(func)
    )
    if not has_subclasses_call:
        return None
    for node in ast.walk(func):
        match node:
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id=member_var), attr=attr_name),
                ops=[ast.Eq() | ast.Is()],
                comparators=[ast.Name(id=rhs)],
            ) if rhs in param_names and member_var not in param_names and not attr_name.startswith("__"):
                return attr_name
            case ast.Compare(
                left=ast.Name(id=lhs),
                ops=[ast.Eq() | ast.Is()],
                comparators=[ast.Attribute(value=ast.Name(id=member_var), attr=attr_name)],
            ) if lhs in param_names and member_var not in param_names and not attr_name.startswith("__"):
                return attr_name
    return None


class SubclassLookupFamilyDetector(
    PerModuleIssueDetector,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    SubclassLookupFamilyConcept,
):
    """Detect non-`DeclaredFamily` bases that scan `cls.__subclasses__()` by a key attribute."""

    finding_spec = finding_spec_template(
        PatternId.SUBCLASS_LOOKUP_FAMILY,
        "Class scans __subclasses__() by key instead of inheriting DeclaredFamily (MEMB-1 / MEMB-4)",
        "Iterating `cls.__subclasses__()` to match a key attribute reinvents `DeclaredFamily` by hand, misses transitive subclasses, and skips collision checks.",
        "a `DeclaredFamily` base using `member_named(...)`",
        "non-`DeclaredFamily` class with a `@classmethod` calling `__subclasses__()` and comparing a subclass attribute against a lookup parameter",
        (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.MANUAL_REGISTRATION,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        index = module.syntax_index
        findings: list[RefactorFinding] = []
        for _node_index, class_node in index.indexed_nodes_of_type(ast.ClassDef):
            if class_node.name == _DECLARED_FAMILY_CLASS_NAME:
                continue
            base_names = {
                ast.unparse(base).rsplit(".", 1)[-1] for base in class_node.bases
            }
            if _DECLARED_FAMILY_CLASS_NAME in base_names:
                continue
            for item in class_node.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                key_attr = _method_scans_subclasses_by_key(item)
                if key_attr is None:
                    continue
                symbol = f"{class_node.name}.{item.name}"
                findings.append(
                    self.build_finding(
                        f"`{symbol}` scans `cls.__subclasses__()` comparing `.{key_attr}` "
                        "by hand instead of inheriting `DeclaredFamily` (MEMB-1 / MEMB-4).",
                        (
                            SourceLocation(module.file_path, class_node.lineno, class_node.name),
                            SourceLocation(module.file_path, item.lineno, symbol),
                        ),
                    )
                )
        return findings

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "subclass lookup migration needs source context and class evidence",
                (NeededInput.PROOF,),
            )
        match = _SUMMARY_SYMBOL_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not parse lookup symbol and key attribute from finding summary",
                (NeededInput.PROOF,),
            )
        full_symbol, key_attr = match.group(1), match.group(2)
        if "." not in full_symbol:
            return self.rejected_evaluation(
                f"unexpected lookup symbol `{full_symbol}`",
                (NeededInput.PROOF,),
            )
        _root_name, lookup_method_name = full_symbol.rsplit(".", 1)
        class_loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            class_loc.file_path,
            class_loc.line,
            class_loc.line,
        )
        target = (
            SourceRewriteTarget(target_id=enclosing.target_id)
            if enclosing is not None
            else SourceRewriteTarget(
                file_path=class_loc.file_path,
                target_qualname=class_loc.symbol,
            )
        )
        try:
            proof = SubclassLookupToDeclaredFamilyProof.proved(
                snapshot,
                target,
                lookup_method_name,
                key_attr,
            )
            operation = SubclassLookupToDeclaredFamilyOperation(
                target=target,
                lookup_method_name=lookup_method_name,
                key_attr=key_attr,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


_WIRE_CODEC_OWNER_NAMES = frozenset(
    {"FieldCodec", "WireRecord", "StrictWireRecord", "CoercedWireRecord"}
)


def _describe_manual_to_wire(
    item: ast.FunctionDef,
    symbol: str,
    declared_fields: frozenset[str],
) -> str | None:
    del declared_fields
    if item.name != _PureToWireRepair.method_name:
        return None
    calls_fields = any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "fields")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "fields")
        )
        for node in ast.walk(item)
    )
    has_isinstance = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
        for node in ast.walk(item)
    )
    if not (calls_fields and has_isinstance):
        return None
    return (
        f"`{symbol}` loops `dataclasses.fields(self)` with `isinstance` "
        "chains to serialize wire fields by hand (IMPL-3 / BOUND-2); "
        "derive from `WireRecord` / `FieldCodec`."
    )


def _switched_wire_string_values(expr: ast.expr) -> tuple[str, ...]:
    match expr:
        case ast.Constant(value=str() as item):
            return (item,)
        case ast.Tuple(elts=elts) | ast.Set(elts=elts) | ast.List(elts=elts):
            return tuple(
                elt.value
                for elt in elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            )
    return ()


def _describe_manual_coerce_wire_field(
    item: ast.FunctionDef,
    symbol: str,
    declared_fields: frozenset[str],
) -> str | None:
    if item.name != _RedundantCoerceWireFieldRepair.method_name:
        return None
    switched_fields = sorted(
        {
            field_name
            for node in ast.walk(item)
            if isinstance(node, ast.Compare)
            for comp in node.comparators
            for field_name in _switched_wire_string_values(comp)
            if not declared_fields or field_name in declared_fields
        }
    )
    if not switched_fields:
        return None
    return (
        f"`{symbol}` dispatches on field name strings "
        f"({', '.join(repr(f) for f in switched_fields)}) instead of "
        "letting each field's declared type own its wire form (IMPL-1 / TIME-9)."
    )


def _describe_manual_from_wire(
    item: ast.FunctionDef,
    symbol: str,
    declared_fields: frozenset[str],
) -> str | None:
    if item.name not in (_PureFromPayloadRepair.method_name, _PureFromWireRepair.method_name):
        return None
    if not _has_classmethod_decorator(item) or len(declared_fields) < 3:
        return None
    read_keys: set[str] = set()
    for node in ast.walk(item):
        match node:
            case ast.Subscript(slice=ast.Constant(value=str() as key)):
                read_keys.add(key)
            case ast.Call(
                func=ast.Attribute(attr="get"),
                args=[ast.Constant(value=str() as key), *_],
            ):
                read_keys.add(key)
    matched = sorted(read_keys & declared_fields)
    if len(matched) < 3:
        return None
    return (
        f"`{symbol}` manually unpacks {len(matched)} declared dataclass "
        f"fields ({', '.join(repr(k) for k in matched[:6])}) from a raw "
        "mapping (BOUND-2 / MEMB-5); derive decoding via `FieldCodec` / `WireRecord`."
    )


_WIRE_CODEC_METHOD_CHECKERS: tuple[
    Callable[[ast.FunctionDef, str, frozenset[str]], str | None],
    ...,
] = (
    _describe_manual_to_wire,
    _describe_manual_coerce_wire_field,
    _describe_manual_from_wire,
)


class ManualWireCodecDetector(
    PerModuleIssueDetector,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ManualWireCodecConcept,
):
    """Detect dataclasses hand-rolling `to_wire`, `_coerce_wire_field`, or `from_payload`/`from_wire`."""

    finding_spec = finding_spec_template(
        PatternId.MANUAL_WIRE_CODEC,
        "Dataclass hand-rolls wire codec instead of deriving from WireRecord / FieldCodec (BOUND-2 / IMPL-3)",
        "Looping `dataclasses.fields(self)` with `isinstance` chains in `to_wire`, switching on field names in `_coerce_wire_field`, or manually unpacking >=3 declared field keys in `from_payload`/`from_wire` restates the dataclass schema by hand.",
        "a `WireRecord` / `FieldCodec` dataclass whose fields derive wire encoding and decoding once",
        "dataclass defining manual `to_wire` (`fields` + `isinstance`), field-name switch in `_coerce_wire_field`, or `from_payload`/`from_wire` unpacking >=3 declared fields",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def _findings_for_module(
        self, module: ParsedModule, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        index = module.syntax_index
        findings: list[RefactorFinding] = []
        for _node_index, class_node in index.indexed_nodes_of_type(ast.ClassDef):
            if class_node.name in _WIRE_CODEC_OWNER_NAMES or not _is_dataclass_class(
                class_node
            ):
                continue
            declared_fields = frozenset(
                stmt.target.id
                for stmt in class_node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            )
            for item in class_node.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                symbol = f"{class_node.name}.{item.name}"
                for check in _WIRE_CODEC_METHOD_CHECKERS:
                    message = check(item, symbol, declared_fields)
                    if message is not None:
                        findings.append(
                            self.build_finding(
                                message,
                                (SourceLocation(module.file_path, item.lineno, symbol),),
                            )
                        )
                        break
        return findings

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "manual wire codec derivation needs source context and method evidence",
                (NeededInput.PROOF,),
            )
        match = _SUMMARY_SYMBOL_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not extract class and method name from manual_wire_codec summary",
                (NeededInput.PROOF,),
            )
        _class_name, method_name = match.group(1), match.group(2)
        loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            loc.file_path,
            loc.line,
            loc.line,
        )
        target = (
            SourceRewriteTarget(target_id=enclosing.target_id)
            if enclosing is not None
            else SourceRewriteTarget(
                file_path=loc.file_path,
                target_qualname=loc.symbol,
            )
        )
        try:
            proof = _prove_manual_wire_codec(snapshot, target, method_name)
            operation = DeriveWireRecordOperation(
                target=target,
                method_name=method_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "ClonedDeclaredFamilyCandidate",
    "ClonedDeclaredFamilyDetector",
    "EmbeddedCodeLiteralDetector",
    "ManualWireCodecDetector",
    "SilentExceptionFallbackDetector",
    "SilentMissingPathFallbackDetector",
    "SubclassLookupFamilyDetector",
)
