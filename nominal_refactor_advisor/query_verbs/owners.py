"""Who already owns this: existing functions, methods and classes ranked against an intent.

pm-trainer-b-chat was about to write a tensor fingerprint for a cache key while
`LaunchDigests.module_state` already owned version-stamped weight digests, and wrote a
union-find beside `split_sft_train_eval`'s own. Before writing a function, ask
`nra query owners "digest of tensors"`: every function and method is scored on the intent's
words, matched against its own name (strongest), its docstring's first line, and the names it
calls, then rolled up to the classes that hold the matches.

A word matches a term when one contains the other after a light plural trim (`tensors` matches
`_digest_tensors`, `digest` matches `hexdigest`). Words shorter than three letters and stop
words are ignored. A candidate lists which word matched where, so the ranking can be checked.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import argparse
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import CallableDecl
from nominal_refactor_advisor.query_verbs.base import SubtreeScopedQueryVerb

_STOP_WORDS = frozenset(
    {"the", "and", "for", "with", "from", "into", "that", "this", "its", "per", "each", "any"}
)
_IDENTIFIER_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def terms(text: str) -> frozenset[str]:
    """Lower-case words of identifiers and prose: `_digest_tensors` gives `digest`, `tensor`."""
    return frozenset(
        _trimmed(part.lower())
        for part in _IDENTIFIER_PARTS.findall(text)
        if len(part) >= 3 and part.lower() not in _STOP_WORDS
    )


def _trimmed(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _matches(word: str, vocabulary: Iterable[str]) -> str:
    """The first term of `vocabulary` that contains `word` or is contained in it."""
    return next((term for term in vocabulary if word in term or term in word), "")


_Evidence = declare_record('_Evidence', [('weight', 'int'), ('where', 'str')])


@dataclass
class OwnerCandidate:
    """One function or method, the words it answers, and the class that holds it."""

    fqn: str
    location: str
    owner_class: str
    name_terms: frozenset[str]
    doc: str
    calls: frozenset[str]
    evidence: dict[str, _Evidence] = field(default_factory=dict)

    def score(self, words: Iterable[str]) -> None:
        doc_terms = terms(self.doc)
        call_terms = frozenset(term for call in self.calls for term in terms(call))
        for word in words:
            for weight, label, vocabulary in (
                (3, "name", self.name_terms),
                (2, "docstring", doc_terms),
                (1, "calls", call_terms),
            ):
                hit = _matches(word, vocabulary)
                if hit:
                    self.evidence[word] = _Evidence(weight, f"{label} ({hit})")
                    break

    @property
    def rank(self) -> tuple[int, int]:
        return (len(self.evidence), sum(evidence.weight for evidence in self.evidence.values()))

    def explanation(self) -> str:
        return "; ".join(f"{word}: {e.where}" for word, e in sorted(self.evidence.items()))


def owner_candidates(index: RepositoryQueryIndex) -> list[OwnerCandidate]:
    """Every function and method the index holds, with its docstring line and the calls it makes."""

    calls_by_scope: dict[str, set[str]] = defaultdict(set)
    for sites in index.call_sites_by_path.values():
        for leaf, dotted, _line, scope, _depth, _expr in sites:
            calls_by_scope[scope].add(dotted or leaf)
    candidates: list[OwnerCandidate] = []
    for module in index.modules:
        docs: Mapping[str, str] = dict(module.docstrings)
        location = index.relpath(module.source_path)
        for symbol in module.symbols:
            if symbol.declares(CallableDecl):
                candidates.append(
                    OwnerCandidate(
                        symbol.fqn,
                        f"{location}:{symbol.start_line}",
                        "",
                        terms(symbol.local_qualname),
                        symbol.doc_summary,
                        frozenset(calls_by_scope.get(symbol.fqn, ())),
                    )
                )
        for cls in module.classes:
            for name, kind, line, _signature, _abstract, is_function in cls.members:
                if not is_function:
                    continue
                fqn = f"{cls.fqn}.{name}"
                candidates.append(
                    OwnerCandidate(
                        fqn,
                        f"{location}:{line}",
                        cls.fqn,
                        terms(name) | terms(cls.short_name),
                        docs.get(fqn, "") or cls.doc_summary,
                        frozenset(calls_by_scope.get(fqn, ())),
                    )
                )
    return candidates


class OwnersQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "owners"
    help_text = (
        "Existing functions, methods and classes that already own an intent "
        "(`owners \"digest of tensors\"`), ranked by name, docstring and the calls they make"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("intent", help="What the code you are about to write does, in words")
        super().configure_parser(parser)
        ResultLimit.add_argument(parser, default=12, what="Candidates")

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        return [cls.verb_name, " ".join(targets), root]

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        words = sorted(terms(args.intent))
        if not words:
            return QueryResult.from_lines(
                [f"OWNERS: no searchable words in {args.intent!r} (three letters or more)"],
                {"intent": args.intent, "words": [], "candidates": []},
            )
        candidates = [
            candidate
            for candidate in owner_candidates(index)
            if cls.in_scope(args, candidate.location)
        ]
        for candidate in candidates:
            candidate.score(words)
        ranked = args.limit.take(
            sorted(
                (candidate for candidate in candidates if candidate.evidence),
                key=lambda candidate: (candidate.rank, candidate.fqn),
                reverse=True,
            )
        )
        by_class: dict[str, list[OwnerCandidate]] = defaultdict(list)
        for candidate in ranked:
            if candidate.owner_class:
                by_class[candidate.owner_class].append(candidate)
        lines = [
            cls.heading(index, args) + f": {args.intent!r} (words: {', '.join(words)})",
            *(
                f"  {candidate.fqn}  {candidate.location}  "
                f"[{len(candidate.evidence)}/{len(words)} words] {candidate.explanation()}"
                for candidate in ranked
            ),
        ]
        if by_class:
            lines.append("  classes holding these:")
            lines.extend(
                f"    {owner}: {', '.join(c.fqn.rsplit('.', 1)[-1] for c in members)}"
                for owner, members in by_class.items()
            )
        if not ranked:
            lines.append("  no function or method matches any word; nothing owns this yet")
        return QueryResult.from_lines(
            lines,
            {
                "intent": args.intent,
                "words": words,
                "candidates": [
                    {
                        "fqn": candidate.fqn,
                        "location": candidate.location,
                        "class": candidate.owner_class,
                        "matched": {
                            word: evidence.where for word, evidence in candidate.evidence.items()
                        },
                    }
                    for candidate in ranked
                ],
            },
        )
