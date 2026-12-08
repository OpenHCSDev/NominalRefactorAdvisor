"""Detect dispatch trampoline methods carrying caller scope across the boundary (PatternId 93).

Catches codemod-generated and hand-written dispatch escape hooks (`handle_handle_*`,
`handle_*`, `when_has_*`, `when_applicable`, `for_row_*`, `for_*_kept`) that either
stack double prefixes (`handle_handle_*`) or shovel six or more caller locals,
class objects, or private helper functions into method parameters to silence a
branch detector without owning cohesive behavior (Paper 1 Theorem 4.6; IMPL-12).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    FunctionNode,
    qualified,
    statements_after_docstring,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_TRAMPOLINE_PREFIXES = ("handle_", "when_has_", "for_row_")
_MIN_TRAMPOLINE_PARAMS = 6


def _is_trampoline_method_name(name: str) -> bool:
    return (
        name.startswith(_TRAMPOLINE_PREFIXES)
        or name == "when_applicable"
        or (name.startswith("for_") and name.endswith("_kept"))
    )


def _is_class_or_private_helper_param(name: str) -> bool:
    if name.startswith("_") and name != "_":
        return True
    return len(name) >= 2 and name[0].isupper() and any(ch.islower() for ch in name)


def _non_receiver_param_names(method: FunctionNode) -> tuple[str, ...]:
    is_static = any(
        ast.unparse(dec).rsplit(".", 1)[-1] == staticmethod.__name__
        for dec in method.decorator_list
    )
    positional = (*method.args.posonlyargs, *method.args.args)
    kept_pos = positional if is_static else positional[1:]
    return tuple(arg.arg for arg in (*kept_pos, *method.args.kwonlyargs))


class _IsDeleteStmtProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_delete = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Delete(self, node: ast.Delete) -> None:
        del node
        self.is_delete = True


class _NoopExprProbe(ast.NodeVisitor):
    """Whether a returned expression is None, a tuple of Nones, or a single parameter name."""

    def __init__(self, param_names: frozenset[str]) -> None:
        self._param_names = param_names
        self.is_noop = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_noop = node.value is None

    def visit_Name(self, node: ast.Name) -> None:
        self.is_noop = node.id in self._param_names

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not node.elts:
            return
        for elt in node.elts:
            sub = _NoopExprProbe(frozenset())
            sub.visit(elt)
            if not sub.is_noop:
                return
        self.is_noop = True


class _NoopStmtProbe(ast.NodeVisitor):
    """Whether a single effective method statement is pass, ellipsis, or a no-op return."""

    def __init__(self, param_names: frozenset[str]) -> None:
        self._param_names = param_names
        self.is_noop = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self.is_noop = True

    def visit_Expr(self, node: ast.Expr) -> None:
        self.is_noop = ast.unparse(node.value) == "..."

    def visit_Return(self, node: ast.Return) -> None:
        returned = optional_values(node)
        if not returned:
            self.is_noop = True
            return
        expr_probe = _NoopExprProbe(self._param_names)
        expr_probe.visit(returned[0])
        self.is_noop = expr_probe.is_noop


def _is_delete_stmt(stmt: ast.stmt) -> bool:
    probe = _IsDeleteStmtProbe()
    probe.visit(stmt)
    return probe.is_delete


def _is_noop_stub_method(method: FunctionNode, param_names: frozenset[str]) -> bool:
    body = [
        stmt
        for stmt in statements_after_docstring(method.body)
        if not _is_delete_stmt(stmt)
    ]
    if not body:
        return True
    if len(body) != 1:
        return False
    probe = _NoopStmtProbe(param_names)
    probe.visit(body[0])
    return probe.is_noop


class DispatchTrampolineSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Per-module collector for double-prefixed or high-arity caller-scope dispatch trampolines."""

    item_type = RestatingSiteModule
    focused_report_local_only = True

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        index = parsed_module.syntax_index
        classes = tuple(index.indexed_nodes_of_type(ast.ClassDef))
        if not classes:
            return
        noop_method_names: set[str] = set()
        for _cls_index, class_node in classes:
            for stmt in FunctionDefinition.within(class_node.body):
                if _is_trampoline_method_name(stmt.name):
                    params = frozenset(_non_receiver_param_names(stmt))
                    if _is_noop_stub_method(stmt, params):
                        noop_method_names.add(stmt.name)

        for cls_index, class_node in classes:
            cls_symbol = qualified(index.lexical_symbol(cls_index), class_node.name)
            for stmt in FunctionDefinition.within(class_node.body):
                name = stmt.name
                if name.startswith("__") and name.endswith("__"):
                    continue
                param_names = _non_receiver_param_names(stmt)
                if name.startswith("handle_handle_"):
                    yield cls.site(
                        parsed_module,
                        stmt,
                        f"{cls_symbol}.{name}",
                        f"{cls_symbol}.{name}",
                        ("double-prefixed", str(len(param_names)), ""),
                    )
                    continue
                if not _is_trampoline_method_name(name) or len(param_names) < _MIN_TRAMPOLINE_PARAMS:
                    continue
                suspicious = tuple(
                    param for param in param_names if _is_class_or_private_helper_param(param)
                )
                if suspicious:
                    yield cls.site(
                        parsed_module,
                        stmt,
                        f"{cls_symbol}.{name}",
                        f"{cls_symbol}.{name}",
                        ("class-or-helper-bag", str(len(param_names)), ", ".join(suspicious[:6])),
                    )
                    continue
                if name in noop_method_names and not _is_noop_stub_method(
                    stmt, frozenset(param_names)
                ):
                    yield cls.site(
                        parsed_module,
                        stmt,
                        f"{cls_symbol}.{name}",
                        f"{cls_symbol}.{name}",
                        ("noop-base-scope-dump", str(len(param_names)), ", ".join(param_names[:6])),
                    )


class DispatchTrampolineMethodDetector(SingleFamilyRestatedFactDetector):
    """A dispatch hook carrying caller locals, classes, or private helpers across the boundary."""

    module_projection_family = DispatchTrampolineSiteFamily
    restated = RestatedFact(
        fact="The dispatch hook relocates an entire caller block by shoveling caller locals, class objects, or private helper functions into its parameter list (or stacking `handle_handle_*` prefixes) instead of declaring a cohesive method on the family owner.",
        owner="The owner is the class family or the consumer's real domain record: each subclass should supply only its own missing domain data or focused behavior without capturing the caller's environment.",
        factoring="Delete the trampoline hook; return or compute only the family-owned domain value (or pass a single typed context object if multiple collaborators genuinely share it) and keep caller orchestration at the consumer.",
    )
    finding_spec = restated.spec(
        PatternId.DISPATCH_TRAMPOLINE_METHOD,
        "Dispatch trampoline method shovels caller scope across the boundary",
        "cohesive domain method on the family owner instead of a high-arity caller-scope trampoline",
        "a `handle_handle_*` method, or a `handle_*`/`when_has_*`/`when_applicable`/`for_row_*`/`for_*_kept` method taking >= 6 non-receiver parameters that either passes class/private-helper objects or overrides a no-op stub",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        kind, arity, sample = site.detail
        detail = f" (captured: {sample})" if sample else ""
        return (
            f"`{site.symbol}` is a `{kind}` dispatch trampoline taking {arity} "
            f"non-receiver parameter(s){detail}."
        )


__all__ = (
    "DispatchTrampolineMethodDetector",
    "DispatchTrampolineSiteFamily",
)
