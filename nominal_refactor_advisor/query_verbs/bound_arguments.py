"""Families whose methods all take the same leading argument: a missing bound owner.

`MetadataHandler` (arraypipe) declares sixteen methods whose first parameter after `self` is
`dataset_root: str | Path`; every caller threads one root through several of them, and some
methods answer one fact from another (`get_metadata_pixel_size` returns `get_pixel_size(...)`
or a default). The family is missing an owner bound to the argument: `handler.read(root)`
gives an object whose properties are those facts, computed once (IMPL-12 / IDEN-5).

Three signals, each read from the query index:
- shared leading argument: at least `--min-methods` methods a class introduces take the same
  first explicit parameter;
- co-calls: one scope passes the same expression as that argument to two or more of them;
- derived pairs: one public method calls another with its own leading parameter, so one fact
  is answered twice (a lenient getter wrapping a strict one).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass

from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.codemod_arguments import BindLeadingArgArguments
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_report_rows import TextReportRow
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb

_DEFAULT_MIN_METHODS = 4
"""Methods a class must introduce with one leading parameter before it reads as a bound family."""

_DEFAULT_MIN_CALL_SITES = 3
"""Distinct call sites that must thread the leading parameter before binding earns its wrapper."""


@dataclass(frozen=True)
class DerivedPair:
    """One family method answering from another on the same argument."""

    answering: str
    answered_from: str

    @property
    def text(self) -> str:
        return f"{self.answering} answers from {self.answered_from}"


@dataclass(frozen=True)
class WrapperPair(DerivedPair):
    """A method whose whole body is a sibling's answer plus `fallback`: one fact, two names."""

    fallback: str

    @property
    def text(self) -> str:
        return f"{super().text}: {self.fallback}"


@dataclass(frozen=True)
class BoundArgumentFamily(TextReportRow):
    """One class whose introduced methods share a leading parameter."""

    owner: str
    parameter: str
    methods: tuple[str, ...]
    introducers: tuple[str, ...]
    co_calls: tuple[str, ...]
    derived_pairs: tuple[DerivedPair, ...]
    wrapper_pairs: tuple[WrapperPair, ...]
    codemod_hint: str

    @property
    def strength(self) -> tuple[int, int, int, int]:
        return len(self.wrapper_pairs), len(self.co_calls), len(self.derived_pairs), len(self.methods)

    def lines(self) -> list[str]:
        short = self.owner.rsplit(".", 1)[-1]
        return [
            f"  {short} [{self.location}]: {len(self.methods)} methods take `{self.parameter}` "
            f"first; {len(self.co_calls)} co-call scope(s), {len(self.derived_pairs)} derived "
            f"pair(s), {len(self.wrapper_pairs)} wrapper pair(s)",
            f"    methods: {', '.join(self.methods)}",
            *(
                [f"    introduced across: {', '.join(self.introducers)}"]
                if len(self.introducers) > 1
                else []
            ),
            *(f"    co-call  {co_call}" for co_call in self.co_calls),
            *(f"    wrapper  {pair.text}" for pair in self.wrapper_pairs),
            *(
                f"    derived  {pair.text}"
                for pair in self.derived_pairs
                if DerivedPair(pair.answering, pair.answered_from)
                not in {DerivedPair(w.answering, w.answered_from) for w in self.wrapper_pairs}
            ),
            f"    Next: {self.codemod_hint}",
        ]


def _answers_another_fact(caller: str, callee: str) -> bool:
    """Both are public methods (facts the family answers, not helpers composing one) and the
    caller is not an override reaching its own base."""
    return not caller.startswith("_") and not callee.startswith("_") and caller != callee


class BoundArgumentFamilies:
    """The families of one index, with their co-call scopes and derived pairs."""

    def __init__(self, index: RepositoryQueryIndex, min_methods: int) -> None:
        self.index = index
        self.min_methods = min_methods

    def _introducer(self, method_fqn: str) -> str:
        """The topmost class in the declaring class's MRO that declares the method."""
        cls, _, name = method_fqn.rpartition(".")
        return next(
            (
                f"{ancestor}.{name}"
                for ancestor in reversed(self.index.c3_mro(cls))
                if (record := self.index.classes_by_fqn.get(ancestor)) is not None
                and any(member[0] == name for member in record.members)
            ),
            method_fqn,
        )

    def _groups(self) -> dict[tuple[str, str], dict[str, tuple[str, str]]]:
        """(family root, leading parameter) -> method name -> (introducing class, annotation). A subclass that
        introduces more methods on the same parameter joins its topmost such ancestor: one
        hierarchy threading one argument is one family."""

        introduced: dict[tuple[str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
        for func_fqn, (leading, annotation) in self.index.leading_params.items():
            cls = func_fqn.rpartition(".")[0]
            if cls in self.index.classes_by_fqn and self._introducer(func_fqn) == func_fqn:
                introduced[(cls, leading)][func_fqn.rpartition(".")[2]] = (cls, annotation)
        groups: dict[tuple[str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
        for (cls, leading), methods in introduced.items():
            root = next(
                ancestor
                for ancestor in reversed(self.index.c3_mro(cls))
                if (ancestor, leading) in introduced
            )
            groups[(root, leading)].update(methods)
        return {key: methods for key, methods in groups.items() if len(methods) >= self.min_methods}

    def _wrapper_pairs(self, methods: dict[str, tuple[str, str]]) -> tuple[WrapperPair, ...]:
        """Methods whose whole body is a sibling family method on the same argument, with the
        fallback each adds: one fact answered by two names (a lenient getter over a strict one)."""
        pairs = (
            WrapperPair(name, sibling, fallback)
            for name, (introducer, _annotation) in methods.items()
            for sibling, fallback in [
                self.index.answered_from.get(f"{introducer}.{name}", ("", ""))
            ]
            if sibling in methods and sibling != name
        )
        return tuple(sorted(pairs, key=str))

    def families(self) -> list[BoundArgumentFamily]:
        index = self.index
        groups = self._groups()
        member_of = {
            f"{introducer}.{name}": (cls, leading)
            for (cls, leading), methods in groups.items()
            for name, (introducer, _annotation) in methods.items()
        }
        co_called: dict[tuple[str, str], dict[tuple[str, str, str], set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        derived: dict[tuple[str, str], set[DerivedPair]] = defaultdict(set)
        for module in index.modules:
            for owner_key, member, _keywords, line, scope, leading_arg in module.call_shapes:
                if not leading_arg:
                    continue
                func_fqn, _receiver, _bound = index.callee(owner_key, member)
                key = member_of.get(self._introducer(func_fqn)) if func_fqn else None
                if key is None:
                    continue
                caller_key = member_of.get(self._introducer(scope))
                caller_name = scope.rpartition(".")[2]
                if caller_key == key and leading_arg == key[1]:
                    if _answers_another_fact(caller_name, member):
                        derived[key].add(DerivedPair(caller_name, member))
                    continue
                site = (index.relpath(module.source_path), scope, leading_arg)
                co_called[key][site].add(f"{member}@{line}")
        rows = []
        for (cls, leading), methods in groups.items():
            record = index.classes_by_fqn[cls]
            sites = [
                f"{path} {scope.rpartition('.')[2]}: `{arg}` -> {', '.join(sorted(calls))}"
                for (path, scope, arg), calls in sorted(co_called[(cls, leading)].items())
                if len({call.partition('@')[0] for call in calls}) >= 2
            ]
            annotation = next((text for _cls, text in methods.values() if text), "")
            rows.append(
                BoundArgumentFamily(
                    location=f"{index.relpath(index.module_source_path(record.owner_module))}:{record.start_line}",
                    owner=cls,
                    parameter=f"{leading}: {annotation}" if annotation else leading,
                    methods=tuple(sorted(methods)),
                    introducers=tuple(
                        sorted({introducer.rsplit(".", 1)[-1] for introducer, _ in methods.values()})
                    ),
                    co_calls=tuple(sites),
                    derived_pairs=tuple(sorted(derived[(cls, leading)], key=str)),
                    wrapper_pairs=self._wrapper_pairs(methods),
                    codemod_hint=BindLeadingArgArguments.example_command(
                        target_file=str(index.module_source_path(record.owner_module)),
                        target_class=record.local_qualname, parameter=leading, root=str(index.root),
                    ),
                )
            )
        return sorted(rows, key=lambda row: row.strength, reverse=True)


class BoundArgumentsQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "bound-arguments"
    help_text = (
        "Families whose methods share a leading argument callers thread through several of "
        "them: a missing owner bound to that argument (getter bags)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument(
            "--min-methods",
            type=int,
            default=_DEFAULT_MIN_METHODS,
            help=f"Methods sharing the leading parameter (default: {_DEFAULT_MIN_METHODS})",
        )
        parser.add_argument(
            "--min-call-sites",
            type=int,
            default=_DEFAULT_MIN_CALL_SITES,
            help=f"Distinct call sites threading the leading parameter (default: {_DEFAULT_MIN_CALL_SITES})",
        )
        ResultLimit.add_argument(parser, default=20, what="Families")

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        min_call_sites = int(args.min_call_sites)
        families = [
            family
            for family in BoundArgumentFamilies(index, int(args.min_methods)).families()
            if len(family.co_calls) >= min_call_sites
            if cls.in_scope(args, family.location)
        ]
        shown = args.limit.take(families)
        lines = [
            cls.heading(index, args),
            f"  summary: families={len(families)} (with co-calls or derived pairs)",
            *(line for family in shown for line in family.lines()),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(args.in_subtrees),
                "families": [family.to_payload() for family in families],
            },
        )
