"""Proved mechanical cleanup codemods for Frontier #4 detectors:

1. `DeleteShadowedClassDeclarationOperation`: deletes an earlier straight-line duplicate
   `class` statement rebound by an AST-identical later `class` statement in the same body
   with zero intervening references (`DuplicateClassDeclarationDetector`).
2. `DeleteOrphanedNoOpHookOperation`: deletes an inert no-op hook method that zero classes
   in the scan override together with its proved pure bare-statement calls
   (`OrphanedNoOpHookDetector`).
3. `RemoveFirstPartyDefensiveGuardOperation`: collapses first-party `try/except ImportError`
   guards to the proved live import and removes unproduced concrete types from
   `isinstance(x, Live | Dead)` unions (`FirstPartyDefensiveShimDetector`).
"""

from __future__ import annotations

import ast
import textwrap
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_payload import (
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_source_edits import (
    Include,
    NominalSourceEdit,
    SourceNodeSpan,
    SourceSpanEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.import_pruning import (
    prune_unused_imports_for_removed_nodes,
)
from nominal_refactor_advisor.refactors.severed_cooperative_super import (
    _find_method_on_class,
    _is_abstract_method,
    _MethodBodyDefaultProbe,
)
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy

_IMPORT_ERROR_NAMES: frozenset[str] = frozenset({"ImportError", "ModuleNotFoundError"})
_REFLECTION_CALL_NAMES: frozenset[str] = frozenset({"getattr", "hasattr", "setattr", "delattr"})
_OWN_RECEIVER_NAMES: frozenset[str] = frozenset({"self", "cls"})


class _NameRefScanner(ast.NodeVisitor):
    """Detect any `ast.Name` load/store matching `target_name` inside a statement slice."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self.found = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target_name:
            self.found = True

    def scan(self, statements: Sequence[ast.stmt]) -> bool:
        for stmt in statements:
            self.visit(stmt)
            if self.found:
                return True
        return False


class _DuplicateClassPairFinder(ast.NodeVisitor):
    """Locate two same-name `ClassDef`s in one straight-line module or class body."""

    def __init__(self, shadowed_line: int, live_line: int) -> None:
        self._shadowed_line = shadowed_line
        self._live_line = live_line
        self._body_classes: list[tuple[int, ast.ClassDef]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # Only capture direct class statements when invoked per-statement.
        self._body_classes.append((-1, node))

    def generic_visit(self, node: ast.AST) -> None:
        return

    def find_in_body(
        self,
        body: Sequence[ast.stmt],
    ) -> tuple[Sequence[ast.stmt], int, ast.ClassDef, int, ast.ClassDef] | None:
        first_idx: int | None = None
        second_idx: int | None = None
        first_node: ast.ClassDef | None = None
        second_node: ast.ClassDef | None = None
        for idx, stmt in enumerate(body):
            self._body_classes.clear()
            self.visit(stmt)
            if not self._body_classes:
                continue
            cls_node = self._body_classes[0][1]
            if cls_node.lineno == self._shadowed_line:
                first_idx = idx
                first_node = cls_node
            elif cls_node.lineno == self._live_line:
                second_idx = idx
                second_node = cls_node
            nested = self.find_in_body(cls_node.body)
            if nested is not None:
                return nested
        if first_node is None or second_node is None:
            return None
        if first_idx is None or second_idx is None:
            return None
        if first_idx >= second_idx or first_node.name != second_node.name:
            return None
        return (body, first_idx, first_node, second_idx, second_node)


def _statement_deletion_edit(
    file_path: str,
    source: str,
    stmt: ast.stmt,
    *,
    enclosing_body: Sequence[ast.stmt],
    rationale: str,
) -> SourceSpanEdit:
    geometry = SourceTextGeometry(source)
    span = geometry.node_line_span(SourceNodeSpan(stmt, Include))
    replacement: tuple[str, ...] = ()
    if len(enclosing_body) == 1:
        replacement = (f"{' ' * stmt.col_offset}pass\n",)
    return SourceSpanEdit.from_replacement_lines(
        file_path=file_path,
        start_line=span.start_line,
        end_line=span.end_line,
        replacement_lines=replacement,
        rationale=rationale,
    )


@dataclass(frozen=True, kw_only=True)
class DeleteShadowedClassDeclarationOperation(RepositorySourceReprovedOperation):
    """Delete an earlier straight-line duplicate `class` statement rebound by an identical one."""

    shadowed_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    live_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        module_node = snapshot.module_nodes_by_file_path[source_path]
        found = _DuplicateClassPairFinder(
            self.shadowed_line, self.live_line
        ).find_in_body(module_node.body)
        if found is None:
            raise NeedsInput(
                f"Expected duplicate class declarations at lines {self.shadowed_line} and "
                f"{self.live_line} of {source_path!r}",
                NeededInput.SOURCE_CHANGE,
            )
        enclosing_body, first_idx, first_node, second_idx, second_node = found
        if first_node.decorator_list:
            raise NeedsInput(
                f"Shadowed class `{first_node.name}` at line {self.shadowed_line} has decorators "
                "that may have import-time side effects; remove manually after inspecting them.",
                NeededInput.PROOF,
            )
        if ast.dump(first_node) != ast.dump(second_node):
            raise NeedsInput(
                f"Duplicate class `{first_node.name}` declarations at lines {self.shadowed_line} "
                f"and {self.live_line} have different bodies; merge differences into one declaration.",
                NeededInput.SOURCE_CHANGE,
            )
        intervening = enclosing_body[first_idx + 1 : second_idx]
        if _NameRefScanner(first_node.name).scan(intervening):
            raise NeedsInput(
                f"Statements between lines {self.shadowed_line} and {self.live_line} reference "
                f"`{first_node.name}` before it is rebound.",
                NeededInput.PROOF,
            )
        source = snapshot.sources_by_file_path[source_path]
        return (
            _statement_deletion_edit(
                source_path,
                source,
                first_node,
                enclosing_body=enclosing_body,
                rationale=self.rationale_text(
                    f"Delete shadowed duplicate class `{first_node.name}` at line "
                    f"{self.shadowed_line} (rebound identically at line {self.live_line})."
                ),
            ),
        )


class _PureArgumentProbe(ast.NodeVisitor):
    """False when evaluating an expression performs calls, awaits, yields, or walrus writes."""

    def __init__(self) -> None:
        self.pure = True

    def visit_Call(self, node: ast.Call) -> None:
        self.pure = False

    def visit_Await(self, node: ast.Await) -> None:
        self.pure = False

    def visit_Yield(self, node: ast.Yield) -> None:
        self.pure = False

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.pure = False

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.pure = False

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.pure = False


class _HookCallAndReflectionScanner(ast.NodeVisitor):
    """Collect removable pure bare hook calls and count unsafe attribute/reflection uses."""

    def __init__(
        self,
        *,
        allowed_class_names: frozenset[str],
        method_name: str,
    ) -> None:
        self._allowed_class_names = allowed_class_names
        self._method_name = method_name
        self._in_allowed_class = False
        self._current_block: Sequence[ast.stmt] = ()
        self._current_expr_stmt: ast.Expr | None = None
        self.removals: list[tuple[Sequence[ast.stmt], ast.stmt]] = []
        self.removed_attr_ids: set[int] = set()
        self.has_reflection_ref = False
        self.all_matching_attr_ids: list[int] = []

    def _scan_block(self, body: Sequence[ast.stmt]) -> None:
        previous_block = self._current_block
        self._current_block = body
        for stmt in body:
            self.visit(stmt)
        self._current_block = previous_block

    def visit_Module(self, node: ast.Module) -> None:
        self._scan_block(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        prev_allowed = self._in_allowed_class
        self._in_allowed_class = prev_allowed or (node.name in self._allowed_class_names)
        self._scan_block(node.body)
        self._in_allowed_class = prev_allowed

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        self.visit(node.args)
        if node.returns:
            self.visit(node.returns)
        self._scan_block(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._scan_block(node.body)
        self._scan_block(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._scan_block(node.body)
        self._scan_block(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.target)
        self.visit(node.iter)
        self._scan_block(node.body)
        self._scan_block(node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit(node.target)
        self.visit(node.iter)
        self._scan_block(node.body)
        self._scan_block(node.orelse)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item)
        self._scan_block(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item)
        self._scan_block(node.body)

    def visit_Try(self, node: ast.Try) -> None:
        self._scan_block(node.body)
        for handler in node.handlers:
            if handler.type:
                self.visit(handler.type)
            self._scan_block(handler.body)
        self._scan_block(node.orelse)
        self._scan_block(node.finalbody)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._scan_block(node.body)
        for handler in node.handlers:
            if handler.type:
                self.visit(handler.type)
            self._scan_block(handler.body)
        self._scan_block(node.orelse)
        self._scan_block(node.finalbody)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        for case in node.cases:
            if case.guard:
                self.visit(case.guard)
            self._scan_block(case.body)

    def visit_Expr(self, node: ast.Expr) -> None:
        prev_expr = self._current_expr_stmt
        self._current_expr_stmt = node
        self.visit(node.value)
        self._current_expr_stmt = prev_expr

    def _maybe_record_hook_call(self, node: ast.Call) -> None:
        if not self._in_allowed_class:
            return
        expr_stmt = self._current_expr_stmt
        if expr_stmt is None or expr_stmt.value is not node:
            return
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if chain is None or len(chain) != 2:
            return
        if chain[0] not in _OWN_RECEIVER_NAMES or chain[1] != self._method_name:
            return
        all_args = (*node.args, *(kw.value for kw in node.keywords))
        if all(_is_pure_expr(arg) for arg in all_args):
            self.removals.append((self._current_block, expr_stmt))
            self.removed_attr_ids.add(id(node.func))

    def visit_Call(self, node: ast.Call) -> None:
        callee_ident = ExpressionReference.decoded(node.func).identifier
        if callee_ident in _REFLECTION_CALL_NAMES and len(node.args) >= 2:
            if _ConstantStringProbe(self._method_name).matches(node.args[1]):
                self.has_reflection_ref = True
        self._maybe_record_hook_call(node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._method_name:
            self.all_matching_attr_ids.append(id(node))
        self.generic_visit(node)

    @property
    def remaining_attr_reads(self) -> int:
        return sum(
            1 for attr_id in self.all_matching_attr_ids if attr_id not in self.removed_attr_ids
        )


class _ConstantStringProbe(ast.NodeVisitor):
    """True when an expression is a string constant equal to `expected`."""

    def __init__(self, expected: str) -> None:
        self._expected = expected
        self._matched = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self._matched = node.value == self._expected

    def generic_visit(self, node: ast.AST) -> None:
        return

    def matches(self, expr: ast.expr) -> bool:
        self.visit(expr)
        return self._matched


def _is_pure_expr(expr: ast.expr) -> bool:
    probe = _PureArgumentProbe()
    probe.visit(expr)
    return probe.pure


@dataclass(frozen=True, kw_only=True)
class DeleteOrphanedNoOpHookOperation(RepositorySourceReprovedOperation):
    """Delete an unoverridden inert no-op hook method and its proved pure bare-statement calls."""

    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if self.method_name.startswith("__"):
            raise NeedsInput(
                f"Refusing to delete dunder/mangled method `{self.method_name}`.",
                NeededInput.PROOF,
            )
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        target_symbol = target_class.required_symbol(snapshot)
        method_node = _find_method_on_class(target_class.node, self.method_name)
        if method_node is None:
            raise NeedsInput(
                f"`{target_class.qualname}` no longer declares `{self.method_name}`.",
                NeededInput.SOURCE_CHANGE,
            )
        if _is_abstract_method(method_node):
            raise NeedsInput(
                f"`{target_class.qualname}.{self.method_name}` is abstract, not an inert no-op hook.",
                NeededInput.PROOF,
            )
        is_noop, _, _ = _MethodBodyDefaultProbe().classify(method_node)
        if not is_noop:
            raise NeedsInput(
                f"`{target_class.qualname}.{self.method_name}` has non-noop behavior.",
                NeededInput.PROOF,
            )

        family_index = snapshot.compact_class_index
        classes_by_symbol = family_index.classes_by_symbol
        family_symbols = {
            target_symbol,
            *family_index.ancestor_symbols(target_symbol),
            *family_index.descendant_symbols(target_symbol),
        }
        other_definers = [
            sym
            for sym, cls_facts in classes_by_symbol.items()
            if sym != target_symbol and self.method_name in cls_facts.method_names
        ]
        if other_definers:
            raise NeedsInput(
                f"`{self.method_name}` is also defined on {', '.join(other_definers[:3])}; "
                "cannot prove the hook is unoverridden globally.",
                NeededInput.PROOF,
            )
        allowed_class_names = frozenset(
            classes_by_symbol[sym].simple_name
            for sym in family_symbols
            if sym in classes_by_symbol
        )

        edits: list[NominalSourceEdit] = []
        for parsed in snapshot.parsed_modules:
            if self.method_name not in parsed.source:
                continue
            mod_node = snapshot.module_nodes_by_file_path[parsed.file_path]
            scanner = _HookCallAndReflectionScanner(
                allowed_class_names=allowed_class_names,
                method_name=self.method_name,
            )
            scanner.visit(mod_node)
            if scanner.has_reflection_ref:
                raise NeedsInput(
                    f"`{parsed.file_path}` references `{self.method_name}` via reflection.",
                    NeededInput.PROOF,
                )
            if scanner.remaining_attr_reads > 0:
                raise NeedsInput(
                    f"`{parsed.file_path}` has {scanner.remaining_attr_reads} non-bare or side-effecting read(s) "
                    f"of `.{self.method_name}`; inspect callers before deleting the hook.",
                    NeededInput.PROOF,
                )
            if not scanner.removals:
                continue
            file_source = snapshot.sources_by_file_path[parsed.file_path]
            by_block: dict[int, list[ast.stmt]] = defaultdict(list)
            blocks_by_id: dict[int, Sequence[ast.stmt]] = {}
            for block, stmt in scanner.removals:
                blocks_by_id[id(block)] = block
                by_block[id(block)].append(stmt)
            geometry = SourceTextGeometry(file_source)
            for block_id, stmts in by_block.items():
                block = blocks_by_id[block_id]
                if len(stmts) == len(block):
                    first_span = geometry.node_line_span(SourceNodeSpan(stmts[0], Include))
                    last_span = geometry.node_line_span(SourceNodeSpan(stmts[-1], Include))
                    edits.append(
                        SourceSpanEdit.from_replacement_lines(
                            file_path=parsed.file_path,
                            start_line=first_span.start_line,
                            end_line=last_span.end_line,
                            replacement_lines=(f"{' ' * stmts[0].col_offset}pass\n",),
                            rationale=self.rationale_text(
                                f"Remove dead call(s) to unoverridden no-op hook "
                                f"`{target_class.qualname}.{self.method_name}`."
                            ),
                        )
                    )
                else:
                    for stmt in stmts:
                        edits.append(
                            _statement_deletion_edit(
                                parsed.file_path,
                                file_source,
                                stmt,
                                enclosing_body=block,
                                rationale=self.rationale_text(
                                    f"Remove dead call to unoverridden no-op hook "
                                    f"`{target_class.qualname}.{self.method_name}`."
                                ),
                            )
                        )

        target_source = snapshot.sources_by_file_path[target_class.file_path]
        edits.append(
            _statement_deletion_edit(
                target_class.file_path,
                target_source,
                method_node,
                enclosing_body=target_class.node.body,
                rationale=self.rationale_text(
                    f"Delete unoverridden no-op hook `{target_class.qualname}.{self.method_name}`."
                ),
            )
        )
        return tuple(edits)


class _ImportErrorHandlerProbe(ast.NodeVisitor):
    """True when an `except` type expression catches only `ImportError` / `ModuleNotFoundError`."""

    def __init__(self) -> None:
        self.only_import_error = False

    def visit_Name(self, node: ast.Name) -> None:
        self.only_import_error = node.id in _IMPORT_ERROR_NAMES

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.only_import_error = bool(node.elts) and all(
            ExpressionReference.decoded(elt).identifier in _IMPORT_ERROR_NAMES
            for elt in node.elts
        )

    def generic_visit(self, node: ast.AST) -> None:
        return


def _catches_only_import_error(handlers: Sequence[ast.ExceptHandler]) -> bool:
    if len(handlers) != 1:
        return False
    exc_type = handlers[0].type
    if exc_type is None:
        return False
    probe = _ImportErrorHandlerProbe()
    probe.visit(exc_type)
    return probe.only_import_error


class _FirstPartyImportBodyProbe(ast.NodeVisitor):
    """True when every statement in a `try` body is an in-repo import proved present."""

    def __init__(self, snapshot: CodemodSourceSnapshot) -> None:
        self._snapshot = snapshot
        self._modules_by_name = {m.module_name: m for m in snapshot.parsed_modules}
        self._stmt_ok = False

    def visit_Import(self, node: ast.Import) -> None:
        self._stmt_ok = all(alias.name in self._modules_by_name for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            return
        target_mod = self._modules_by_name.get(node.module)
        if target_mod is None:
            return
        table = ModuleSymbolTable.indexed(self._snapshot, target_mod.file_path)
        for alias in node.names:
            if alias.name == "*":
                return
            submod_name = f"{node.module}.{alias.name}"
            if not table.binding_statements(alias.name) and submod_name not in self._modules_by_name:
                return
        self._stmt_ok = True

    def generic_visit(self, node: ast.AST) -> None:
        return

    def proves_all(self, statements: Sequence[ast.stmt]) -> bool:
        if not statements:
            return False
        for stmt in statements:
            self._stmt_ok = False
            self.visit(stmt)
            if not self._stmt_ok:
                return False
        return True


class _BitOrUnionProbe(ast.NodeVisitor):
    """Flatten `A | B | C` or `(A, B)` type operands without AST type tests."""

    def __init__(self) -> None:
        self._is_bitor_op = False
        self.is_union = False
        self.members: list[ast.expr] = []

    def visit_BitOr(self, node: ast.BitOr) -> None:
        self._is_bitor_op = True

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if self.members or self.is_union:
            return
        if len(node.elts) >= 2:
            self.members.extend(node.elts)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self._is_bitor_op = False
        self.visit(node.op)
        if not self._is_bitor_op:
            if self.is_union:
                self.members.append(node)
            return
        self.is_union = True
        self._collect_bitor(node.left)
        self._collect_bitor(node.right)

    def _collect_bitor(self, expr: ast.expr) -> None:
        before = len(self.members)
        self.visit(expr)
        if len(self.members) == before:
            self.members.append(expr)

    def generic_visit(self, node: ast.AST) -> None:
        return


def _flatten_isinstance_types(node: ast.expr) -> tuple[tuple[ast.expr, ...], bool]:
    probe = _BitOrUnionProbe()
    probe.visit(node)
    return (tuple(probe.members), probe.is_union)


class _CallCalleeCollector(ast.NodeVisitor):
    """Collect terminal callee names of every `ast.Call` in a module."""

    def __init__(self) -> None:
        self.callees: set[str] = set()

    def visit_Call(self, node: ast.Call) -> None:
        callee = ExpressionReference.decoded(node.func).terminal_name
        if callee:
            self.callees.add(callee)
        self.generic_visit(node)


def _produced_concrete_symbols(snapshot: CodemodSourceSnapshot) -> frozenset[str]:
    """Conservative set of concrete class symbols instantiated or subclassed in production code."""
    family_index = snapshot.compact_class_index
    classes = family_index.classes_by_symbol
    produced: set[str] = set()
    by_simple_name: dict[str, list[str]] = defaultdict(list)
    for sym, cls_facts in classes.items():
        if PythonSourcePathPolicy.is_test_path(Path(cls_facts.file_path)):
            continue
        by_simple_name[cls_facts.simple_name].append(sym)
        if not cls_facts.is_abstract:
            for anc_sym in family_index.ancestor_symbols(sym):
                produced.add(anc_sym)
    for parsed in snapshot.parsed_modules:
        if PythonSourcePathPolicy.is_test_path(Path(parsed.file_path)):
            continue
        mod_node = snapshot.module_nodes_by_file_path[parsed.file_path]
        collector = _CallCalleeCollector()
        collector.visit(mod_node)
        for callee in collector.callees:
            if callee in by_simple_name:
                produced.update(by_simple_name[callee])
    return frozenset(produced)


class _GuardSiteLocator(ast.NodeVisitor):
    """Locate `try` statements and `isinstance(...)` calls anchored at `target_line`."""

    def __init__(self, target_line: int) -> None:
        self._target_line = target_line
        self.try_nodes: list[ast.Try] = []
        self.isinstance_calls: list[ast.Call] = []

    def visit_Try(self, node: ast.Try) -> None:
        if node.lineno == self._target_line:
            if not node.orelse and not node.finalbody:
                self.try_nodes.append(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if node.lineno == self._target_line and not node.keywords:
            if (
                len(node.args) == 2
                and ExpressionReference.decoded(node.func).identifier == "isinstance"
            ):
                self.isinstance_calls.append(node)
        self.generic_visit(node)


@dataclass(frozen=True, kw_only=True)
class RemoveFirstPartyDefensiveGuardOperation(RepositorySourceReprovedOperation):
    """Remove a proved first-party `try/except ImportError` guard or dead `isinstance` union arm."""

    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        source = snapshot.sources_by_file_path[source_path]
        module_node = snapshot.module_nodes_by_file_path[source_path]
        geometry = SourceTextGeometry(source)

        locator = _GuardSiteLocator(self.line)
        locator.visit(module_node)

        # Form A: first-party `try: from pkg import X except ImportError: ...`
        for try_node in locator.try_nodes:
            if not _catches_only_import_error(try_node.handlers):
                continue
            if not _FirstPartyImportBodyProbe(snapshot).proves_all(try_node.body):
                raise NeedsInput(
                    f"ImportError guard at {source_path}:{self.line} imports a module or "
                    "symbol not proved present in the current repository snapshot.",
                    NeededInput.PROOF,
                )
            first_span = geometry.node_line_span(SourceNodeSpan(try_node.body[0], Include))
            last_span = geometry.node_line_span(SourceNodeSpan(try_node.body[-1], Include))
            source_lines = source.splitlines(keepends=True)
            raw_body = "".join(source_lines[first_span.start_line - 1 : last_span.end_line])
            dedented = textwrap.dedent(raw_body)
            indent = " " * try_node.col_offset
            reindented = tuple(
                f"{indent}{line}" if line.strip() else line
                for line in dedented.splitlines(keepends=True)
            )
            try_span = geometry.node_line_span(SourceNodeSpan(try_node, Include))
            return (
                SourceSpanEdit.from_replacement_lines(
                    file_path=source_path,
                    start_line=try_span.start_line,
                    end_line=try_span.end_line,
                    replacement_lines=reindented,
                    rationale=self.rationale_text(
                        f"Remove first-party `ImportError` guard at line {self.line}."
                    ),
                ),
            )

        # Form B: `isinstance(x, Live | Dead)` or `isinstance(x, (Live, Dead))`
        if locator.isinstance_calls:
            parsed = snapshot.parsed_module_for_source_path(source_path)
            proof = snapshot.module_binding_proof
            classes = snapshot.compact_class_index.classes_by_symbol
            produced = _produced_concrete_symbols(snapshot)
            for call_node in locator.isinstance_calls:
                types_arg = call_node.args[1]
                members, is_union = _flatten_isinstance_types(types_arg)
                if len(members) < 2:
                    continue
                kept_nodes: list[ast.expr] = []
                removed_nodes: list[ast.expr] = []
                for member in members:
                    witness = proof.reference_or_builtin_witness_at(
                        parsed,
                        ExpressionReference.decoded(member).referenced,
                        line=member.lineno,
                    )
                    if witness is None:
                        kept_nodes.append(member)
                        continue
                    cls_facts = classes.get(witness.qualified_name)
                    if cls_facts is None or cls_facts.is_abstract:
                        kept_nodes.append(member)
                        continue
                    if (
                        PythonSourcePathPolicy.is_test_path(Path(cls_facts.file_path))
                        or witness.qualified_name in produced
                    ):
                        kept_nodes.append(member)
                        continue
                    removed_nodes.append(member)
                if not removed_nodes or not kept_nodes:
                    continue
                kept_texts = [
                    source[start:end]
                    for member in kept_nodes
                    for start, end in (geometry.required_node_offsets(member),)
                ]
                if len(kept_texts) == 1:
                    replacement_text = kept_texts[0]
                elif is_union:
                    replacement_text = " | ".join(kept_texts)
                else:
                    replacement_text = f"({', '.join(kept_texts)})"
                start, end = geometry.required_node_offsets(types_arg)
                main_edits = geometry.physical_edits(
                    file_path=source_path,
                    replacements=(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=start,
                            end_offset=end,
                            replacement_source=replacement_text,
                        ),
                    ),
                    rationale=self.rationale_text(
                        f"Remove unproduced dead type(s) from `isinstance` at line {self.line}."
                    ),
                )
                removed_names = {
                    ident
                    for member in removed_nodes
                    if (ident := ExpressionReference.decoded(member).identifier)
                }
                removed_ids = {id(member) for member in removed_nodes}
                cleanup = (
                    prune_unused_imports_for_removed_nodes(
                        snapshot,
                        removed_root_names_by_file={source_path: removed_names},
                        removed_node_ids_by_file={source_path: removed_ids},
                        rationale_for_name=lambda name: self.rationale_text(
                            f"Prune unused import `{name}` after removing dead `isinstance` arm."
                        ),
                    )
                    if removed_names
                    else ()
                )
                return (*main_edits, *cleanup)

        raise NeedsInput(
            f"No mechanically removable first-party ImportError guard or dead isinstance union "
            f"found at {source_path}:{self.line}.",
            NeededInput.OPERATION,
        )


__all__ = (
    "DeleteOrphanedNoOpHookOperation",
    "DeleteShadowedClassDeclarationOperation",
    "RemoveFirstPartyDefensiveGuardOperation",
)
