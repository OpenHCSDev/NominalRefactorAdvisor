"""`nra query parallel-facts`: one field of one object fed from two unconnected stores.

The rule and its limits are in `parallel_facts`; this verb runs it over the whole indexed
repository and lists each slot with the facts every site feeds it.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import ast
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import cast

from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.foreign_family import (
    AttributeAccess,
    CallExpression,
    FunctionDefinition,
    NameExpression,
    NestedScope,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb
from nominal_refactor_advisor.value_expression import LexicalValueReference


@dataclass(frozen=True)
class Slot:
    """One keyword of one callee, applied to one rebuilt object."""

    callee: str
    subject: str
    keyword: str

    def __str__(self) -> str:
        return f"{self.callee}({self.subject}, {self.keyword}=)"


@dataclass(frozen=True)
class SlotFeed:
    """One site writing a slot, and the facts its value reads."""

    line: int
    facts: frozenset[str]

    def __str__(self) -> str:
        return f"{self.line}: {', '.join(sorted(self.facts))}"


ParallelFacts = declare_record('ParallelFacts', [('file', 'str'), ('function', 'str'), ('slot', 'Slot'), ('feeds', 'tuple[SlotFeed, ...]')], namespace={'line': property(lambda self: self.feeds[0].line), 'summary': property(lambda self: f'{self.function}: {self.slot} fed by ' + ' | '.join(map(str, self.feeds)))})


def parallel_facts(file: str, tree: ast.Module) -> Iterator[ParallelFacts]:
    """Every slot in `tree` fed at two sites by disjoint facts."""

    for function in FunctionDefinition.within(ast.walk(tree)):
        feeds: dict[Slot, list[SlotFeed]] = defaultdict(list)
        for call in _calls(_own_nodes(cast(ast.AST, function))):
            for subject in NameExpression.within(call.args[:1]):
                for callee in _spelled(call.func):
                    for keyword, value in CallKeywords.of(call.keywords).by_name.items():
                        if facts := _facts(value):
                            feeds[Slot(callee, subject.id, keyword)].append(SlotFeed(call.lineno, facts))
        for slot, sites in feeds.items():
            if any(not (first.facts & second.facts) for first, second in combinations(sites, 2)):
                yield ParallelFacts(file, function.name, slot, tuple(sites))


def _facts(value: ast.expr) -> frozenset[str]:
    """The zero-argument method calls and `bool(...)` truth tests `value` reads."""

    calls = tuple(_calls(ast.walk(value)))
    queries = {
        f"{access.attr}()"
        for call in calls
        if not (call.args or call.keywords)
        for access in AttributeAccess.within((call.func,))
        if access.attr[:1].islower()
    }
    truths = {
        f"bool({held})"
        for call in calls
        if len(call.args) == 1
        for function in NameExpression.within((call.func,))
        if function.id == bool.__name__
        for held in _spelled(call.args[0])
    }
    return frozenset(queries | truths)


def _calls(nodes: Iterable[object]) -> Iterator[ast.Call]:
    return (cast(ast.Call, call) for call in CallExpression.within(nodes))


def _spelled(expression: ast.expr) -> Iterator[str]:
    """The last name a name or dotted attribute spells; nothing for any other expression."""

    return (reference.terminal_name for reference in filter(None, (LexicalValueReference.from_expression(expression),)))


def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes of `node`'s own scope: nested functions, classes and lambdas are their own."""

    for child in ast.iter_child_nodes(node):
        yield child
        if not any(NestedScope.within((child,))):
            yield from _own_nodes(child)


class ParallelFactsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "parallel-facts"
    help_text = (
        "One keyword of one rebuilt object fed, in one function, by values reading disjoint "
        "facts: one fact kept in two stores"
    )

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        findings = [
            finding
            for module in index.modules
            if cls.in_scope(args, file := index.relpath(module.source_path))
            for finding in parallel_facts(file, ast.parse(Path(module.source_path).read_text()))
        ]
        lines = [
            cls.heading(index, args) + f": {len(findings)} slot(s) fed by two stores",
            *(f"  {finding.file}:{finding.line}  {finding.summary}" for finding in findings),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "slots": [
                    {
                        "file": finding.file,
                        "function": finding.function,
                        "callee": finding.slot.callee,
                        "subject": finding.slot.subject,
                        "keyword": finding.slot.keyword,
                        "feeds": [
                            {"line": feed.line, "facts": sorted(feed.facts)} for feed in finding.feeds
                        ],
                    }
                    for finding in findings
                ],
            },
        )
