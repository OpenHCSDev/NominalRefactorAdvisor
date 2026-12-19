"""Reads of members their receiver's class family no longer declares.

A rename, split or deletion that leaves a caller on the old name passes every check that only
looks at the changed lines: the caller is elsewhere, and it fails only when it runs. This walks
every attribute read whose receiver the index resolves to a class of the repository, and reports
the reads that no class the receiver can be (the class, its ancestors and its subclasses)
declares as a method, field, slot, nested class or `self.<name> =` assignment.

A family that can grow attributes at run time (`__getattr__`, `__getattribute__`,
`__setattr__`) or that inherits from an external class whose source cannot be read claims
nothing, so no read through it is reported.
"""

from __future__ import annotations

import argparse

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.codemod_composed_imports import (
    ModuleTree,
    UnresolvedImport,
)
from nominal_refactor_advisor.query_stale_references import StaleReferences
from nominal_refactor_advisor.query_verbs.base import (
    MergedSiblingsQueryVerbMixin,
    SubtreeScopedQueryVerb,
)

class StaleMembersQueryVerb(MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb):
    verb_name = "stale-members"
    help_text = (
        "Whole-repo reads of members no class of their receiver's family declares "
        "(callers left on a renamed, split or deleted member)"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        ResultLimit.add_argument(
            parser, default=0, what="Max stale reads/keywords per section"
        )

    @staticmethod
    def _unresolved_imports(index: RepositoryQueryIndex) -> tuple[UnresolvedImport, ...]:
        """Imported names whose target module is indexed (including `--with` siblings)
        but does not bind that name."""

        parsed_modules = tuple(
            index.module_parsed_source(module_name)
            for module_name in sorted(index.modules_by_name)
        )
        tree = ModuleTree(parsed_modules)
        found: list[UnresolvedImport] = []
        for parsed in parsed_modules:
            found.extend(tree.unresolved(parsed))
        return tuple(
            sorted(found, key=lambda item: (item.file_path, item.lineno, item.module, item.name))
        )

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stale = StaleReferences(index)
        reads = [read for read in stale.reads() if cls.in_scope(args, read.location)]
        keywords = [
            keyword for keyword in stale.keywords() if cls.in_scope(args, keyword.location)
        ]
        missing = [
            item for item in stale.missing_arguments() if cls.in_scope(args, item.location)
        ]
        unresolved = [
            item
            for item in cls._unresolved_imports(index)
            if cls.in_scope(args, f"{index.relpath(item.file_path)}:{item.lineno}")
        ]
        limit: ResultLimit = args.limit
        shown_reads = limit.take(reads)
        shown_keywords = limit.take(keywords)
        shown_missing = limit.take(missing)
        shown_unresolved = limit.take(unresolved)
        lines = [
            cls.heading(index, args),
            (
                f"  summary: stale_reads={len(reads)} | stale_keywords={len(keywords)}"
                f" | missing_arguments={len(missing)}"
                f" | unresolved_imports={len(unresolved)}"
            ),
            "",
            f"[READS OF UNDECLARED MEMBERS] ({len(reads)}):",
            *(read.line() for read in shown_reads),
            *limit.more(len(reads), "  "),
            "",
            f"[KEYWORDS NO CALLEE ACCEPTS] ({len(keywords)}):",
            *(keyword.line() for keyword in shown_keywords),
            *limit.more(len(keywords), "  "),
            *(
                (
                    "",
                    f"[MISSING REQUIRED ARGUMENTS] ({len(missing)}):",
                    *(item.line() for item in shown_missing),
                    *limit.more(len(missing), "  "),
                )
                if missing
                else ()
            ),
            *(
                (
                    "",
                    f"[UNRESOLVED IMPORTED NAMES] ({len(unresolved)}):",
                    *(
                        f"  {index.relpath(item.file_path)}:{item.lineno} "
                        f"from {item.module} import {item.name}"
                        for item in shown_unresolved
                    ),
                    *limit.more(len(unresolved), "  "),
                )
                if unresolved
                else ()
            ),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(args.in_subtrees),
                "stale_reads": [read.to_payload() for read in shown_reads],
                "stale_reads_total": len(reads),
                "stale_keywords": [keyword.to_payload() for keyword in shown_keywords],
                "stale_keywords_total": len(keywords),
                "missing_arguments": [item.to_payload() for item in shown_missing],
                "missing_arguments_total": len(missing),
                "unresolved_imports": [
                    {
                        "location": f"{index.relpath(item.file_path)}:{item.lineno}",
                        "file_path": index.relpath(item.file_path),
                        "lineno": item.lineno,
                        "module": item.module,
                        "name": item.name,
                    }
                    for item in shown_unresolved
                ],
                "unresolved_imports_total": len(unresolved),
            },
        )
