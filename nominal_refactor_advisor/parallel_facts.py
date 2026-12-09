"""One fact kept in two stores: a slot of one rebuilt object fed by disjoint facts.

agy-comms 30469, for Tristan: agent-comms' read receipts answer "has the reader seen this?"
twice. In `project_delivery_window` (messaging/message_notification.py:356) one
notification is rebuilt with `changed=notification.changed or state.is_consumed()` (388) and
again with `changed=notification.changed or bool(displayed_to)` (397): `DeliveryProgress`
consumption and the `displayed_to` set are two stores, kept apart, for one fact.

- **A slot** is one keyword of one callee applied to one rebuilt object, the call's first
  positional argument when that is a plain name, inside one function's own scope.
- **A fact** a value reads is a zero-argument lower-case method call (`state.is_consumed()`)
  or a truth test of a name or attribute (`bool(displayed_to)`).
- **Parallel facts** are a slot fed at two sites by values reading disjoint facts: one
  field of one object, derived from two sources that nothing ties together.

What this cannot see: facts read through a local assigned earlier, slots on an object reached
through an attribute (`replace(self.window, ...)`), and two stores spread over two functions.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import cast

from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.foreign_family import (
    AttributeAccess,
    CallExpression,
    FunctionDefinition,
    NameExpression,
    NestedScope,
)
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


@dataclass(frozen=True)
class ParallelFacts:
    file: str
    function: str
    slot: Slot
    feeds: tuple[SlotFeed, ...]

    @property
    def line(self) -> int:
        return self.feeds[0].line

    @property
    def summary(self) -> str:
        return f"{self.function}: {self.slot} fed by " + " | ".join(map(str, self.feeds))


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
