"""`nra query parallel-facts`: one field of one object fed from two unconnected stores.

The rule and its limits are in `parallel_facts`; this verb runs it over the whole indexed
repository and lists each slot with the facts every site feeds it.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor.parallel_facts import parallel_facts
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.structure import SubtreeScopedQueryVerb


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
