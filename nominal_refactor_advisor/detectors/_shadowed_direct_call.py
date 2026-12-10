"""A procedure run twice with different arguments (PatternId 138).

toad's `SideBar.watch_collapsed` called `self.toggle_control.set_collapsed(collapsed,
self.placement.side)` and then `self.app.workspace_chrome.refresh_layout()`, which runs
`present_controls()` and so `self.toggle_control.set_collapsed(self.collapsed, edge, face)` again
with the shape that wins. The first call was dead weight with stale arguments.

A method M is flagged when, in one straight-line block of its own body:
- a statement calls X directly;
- a later statement calls something that reaches X through the static call graph
  (`StaticCallers`: import-bound calls, typed receivers through the MRO, `super()`,
  constructors), at most `_MAX_HOPS` calls deep;
- the two calls of X pass different argument text.
X is the resolved declaration, not the name: a same-named method of another receiver family is
another procedure. Conservative on order: a call under a branch, loop, `with`, `try`, `match`,
short-circuit, conditional expression, comprehension or nested scope is not ordered, so it is
neither side of a pair, and a `return`/`raise` between the two statements ends the pair.
"""

from __future__ import annotations

import ast
import itertools
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from nominal_refactor_advisor.ast_projection import CallNodeCollector, ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.foreign_family import CallExpression, FunctionExit
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_callers import (
    CallerEdge,
    DirectCallEdge,
    StaticCallers,
    SuperCallEdge,
    TypedReceiverEdge,
)
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MAX_HOPS = 6
"""Calls the reached path may take from the reaching call to X: the search stops there."""

_CALL_GRAPH = (DirectCallEdge, TypedReceiverEdge, SuperCallEdge)
"""The edge kinds that sit at a call site and run their callee when it runs; dispatch to
overrides, enclosing defs and callable instances over-approximate, so they cannot claim a second
run."""


class _UnconditionalCalls(CallNodeCollector):
    """The calls one statement makes each time it runs: none under a branch, loop, `with`,
    `try`, `match`, nested scope, short-circuit, conditional expression or comprehension."""

    def _unordered(self, node: ast.AST) -> None:
        del node

    visit_If = visit_For = visit_AsyncFor = visit_While = _unordered
    visit_Try = visit_TryStar = visit_With = visit_AsyncWith = visit_Match = _unordered
    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = _unordered
    visit_IfExp = visit_BoolOp = _unordered
    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _unordered

    @classmethod
    def of(cls, statement: ast.stmt) -> tuple[ast.Call, ...]:
        probe = cls()
        probe.visit(statement)
        return tuple(probe.calls)


class _Procedures(ast.NodeVisitor):
    """Every module-level function and class method of one module, by its index scope."""

    def __init__(self, module_name: str) -> None:
        self.prefix = [module_name]
        self.found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.prefix.append(node.name)
        self.generic_visit(node)
        self.prefix.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.found.append((".".join((*self.prefix, node.name)), node))

    visit_AsyncFunctionDef = visit_FunctionDef

    @classmethod
    def of(
        cls, module: ParsedModule
    ) -> tuple[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef], ...]:
        probe = cls(module.module_name)
        probe.visit(module.module)
        return tuple(probe.found)


def _called_name(call: ast.Call) -> str:
    return ExpressionReference.decoded(call).called_name


def _arguments(call: ast.Call) -> str:
    return ", ".join(ast.unparse(node) for node in (*call.args, *call.keywords))


def _short(scope: str) -> str:
    return ".".join(scope.split(".")[-2:])


@dataclass(frozen=True)
class _SourceCalls:
    """Every call of the scanned modules by its `(path, line)`, and the calls that run each
    time their function does (a statement of the function's own body, unconditionally)."""

    by_site: Mapping[tuple[str, int], tuple[ast.Call, ...]]
    unconditional: frozenset[tuple[str, int, int]]

    @classmethod
    def of(cls, modules: ParsedModuleSet) -> _SourceCalls:
        by_site: dict[tuple[str, int], list[ast.Call]] = {}
        unconditional: set[tuple[str, int, int]] = set()
        for module in modules:
            path = module.resolved_file_path
            for raw in ast.walk(module.module):
                for _ in CallExpression.within((raw,)):
                    call_node = cast(ast.Call, raw)
                    by_site.setdefault((path, call_node.lineno), []).append(call_node)
            for _scope, function in _Procedures.of(module):
                for statement in function.body:
                    for stmt_call in _UnconditionalCalls.of(statement):
                        unconditional.add((path, stmt_call.lineno, stmt_call.col_offset))
        return cls({site: tuple(calls) for site, calls in by_site.items()}, frozenset(unconditional))

    def at(self, edge: CallerEdge) -> tuple[ast.Call, ...]:
        """The calls at `edge`'s site that name its callee."""

        member = edge.callee.rpartition(".")[2]
        return tuple(
            call
            for call in self.by_site.get((edge.src_path, edge.line), ())
            if _called_name(call) == member
        )

    def text(self, edge: CallerEdge) -> str:
        """The source of `edge`'s call, or the edge's own expression when no call names it."""

        for call in self.at(edge):
            return ast.unparse(call)
        return edge.expr

    def always_runs(self, edge: CallerEdge) -> bool:
        return any(
            (edge.src_path, call.lineno, call.col_offset) in self.unconditional
            for call in self.at(edge)
        )


@dataclass(frozen=True)
class _ShadowedCall:
    """`scope` calls `direct` (resolved by `direct_edge`), then `chain[0]`'s call, whose path
    `chain` calls the same procedure again as `reached`."""

    scope: str
    path: str
    line: int
    direct: ast.Call
    direct_edge: CallerEdge
    chain: tuple[CallerEdge, ...]
    reached: ast.Call


@dataclass(frozen=True)
class _ShadowedCalls:
    """The shadowed direct calls of one run's modules, over one static call graph."""

    callers: StaticCallers
    calls: _SourceCalls
    _reached_from: dict[str, dict[str, CallerEdge]] = field(default_factory=dict, compare=False)

    def reached_by(self, start: str) -> dict[str, CallerEdge]:
        if start not in self._reached_from:
            self._reached_from[start] = self.callers.shortest_from(start, _MAX_HOPS)
        return self._reached_from[start]

    def resolved(self, scope: str, path: str, call: ast.Call) -> tuple[CallerEdge, ...]:
        """The edges `scope` takes at `call`: the declaration its callee resolves to."""

        name = _called_name(call)
        by_callee = {
            edge.callee: edge
            for edge in reversed(self.callers.edges_by_site.get((path, call.lineno), ()))
            if edge.caller == scope and edge.callee.rpartition(".")[2] == name
        }
        return tuple(by_callee.values())

    def in_procedure(
        self, scope: str, path: str, function: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> Iterator[_ShadowedCall]:
        statements = function.body
        ordered = tuple(
            tuple(
                (call, edge)
                for call in _UnconditionalCalls.of(statement)
                for edge in self.resolved(scope, path, call)
            )
            for statement in statements
        )
        for index, direct_calls in enumerate(ordered):
            for direct, direct_edge in direct_calls:
                later = self._later(direct, direct_edge, statements, ordered, index)
                for chain, reached in itertools.islice(later, 1):
                    yield _ShadowedCall(
                        scope, path, function.lineno, direct, direct_edge, chain, reached
                    )

    def _later(
        self,
        direct: ast.Call,
        direct_edge: CallerEdge,
        statements: list[ast.stmt],
        ordered: tuple[tuple[tuple[ast.Call, CallerEdge], ...], ...],
        index: int,
    ) -> Iterator[tuple[tuple[CallerEdge, ...], ast.Call]]:
        """Later statements of the block whose calls reach `direct`'s callee again with other
        arguments, up to the first statement that can leave the function."""

        target = direct_edge.callee
        for later in range(index + 1, len(statements)):
            if any(FunctionExit.within(ast.walk(statements[later - 1]))):
                return
            for _call, edge in ordered[later]:
                if edge.callee in (target, direct_edge.caller):
                    continue
                reached_by = self.reached_by(edge.callee)
                if target not in reached_by:
                    continue
                chain = (edge, *StaticCallers.chain_from(reached_by, target))
                for reached in self.calls.at(chain[-1]):
                    if _arguments(reached) != _arguments(direct):
                        yield chain, reached


class ShadowedDirectCallDetector(IssueDetector):
    """A method calls a procedure directly, then calls something that runs it again with
    other arguments."""

    finding_spec = finding_spec_template(
        PatternId.SHADOWED_DIRECT_CALL,
        "A procedure run twice with different arguments",
        "The later run of the procedure decides its effect, so the direct call before it is "
        "dead weight with stale arguments, or the two sites disagree about the procedure's "
        "inputs and nothing owns them.",
        "one owner of the procedure's arguments: the reached path, with the direct call deleted",
        "a method calling X directly, then (later in the same straight-line block) calling "
        f"something that reaches the same resolved X within {_MAX_HOPS} static calls, the two "
        "calls passing different argument text",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.MANUAL_SYNCHRONIZATION,),
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        if not modules:
            return []
        identities = tuple(module.module_path_identity for module in modules)
        root = Path(os.path.commonpath([identity.declared_import_root for identity in identities]))
        index = RepositoryQueryIndex.of_sources(
            root, tuple(zip(identities, (module.source for module in modules)))
        )
        shadowed = _ShadowedCalls(StaticCallers.build(index, _CALL_GRAPH), _SourceCalls.of(modules))
        return [
            self._finding(found, index, shadowed.calls)
            for module in modules
            for scope, function in _Procedures.of(module)
            for found in shadowed.in_procedure(scope, module.resolved_file_path, function)
        ]

    def _finding(
        self, found: _ShadowedCall, index: RepositoryQueryIndex, calls: _SourceCalls
    ) -> RefactorFinding:
        def where(path: str, line: int) -> str:
            return f"{index.relpath(path)}:{line}"

        method = _short(found.scope)
        procedure = _short(found.direct_edge.callee)
        reaching, *inner = found.chain
        hops = " -> ".join(
            f"`{_short(edge.caller)}` calls `{calls.text(edge)}` "
            f"({where(edge.src_path, edge.line)})"
            for edge in inner
        )
        guarded = tuple(edge for edge in inner if not calls.always_runs(edge))
        condition = (
            f" The reached call runs only under a condition (first at "
            f"{where(guarded[0].src_path, guarded[0].line)}), so deleting the direct call is safe "
            f"only when that condition holds whenever `{method}` runs."
            if guarded
            else ""
        )
        summary = (
            f"`{method}` ({where(found.path, found.line)}) calls `{procedure}` directly as "
            f"`{ast.unparse(found.direct)}` ({where(found.path, found.direct.lineno)}), then "
            f"`{calls.text(reaching)}` "
            f"({where(reaching.src_path, reaching.line)}) runs it again with other arguments: "
            f"{hops}. Arguments: direct `({_arguments(found.direct)})`, reached "
            f"`({_arguments(found.reached)})`. Fix: delete the direct call, since the reached path "
            f"owns `{procedure}`'s arguments; if the two argument lists differ on purpose, the "
            f"two places disagree about its inputs and one owner should decide them.{condition} "
            f"(Reached path searched at most {_MAX_HOPS} calls deep from the reaching call.)"
        )
        evidence = (
            SourceLocation(found.path, found.line, method),
            SourceLocation(found.path, found.direct.lineno, f"{method} -> {procedure}"),
            *(
                SourceLocation(edge.src_path, edge.line, f"{_short(edge.caller)} -> {_short(edge.callee)}")
                for edge in found.chain
            ),
        )
        return self.build_finding(summary, evidence)


__all__ = ("ShadowedDirectCallDetector",)
