from __future__ import annotations
import argparse
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.codemod_composed_imports import ModuleTree, UnresolvedImport
from nominal_refactor_advisor.query_stale_references import StaleReferences
from nominal_refactor_advisor.query_verbs.base import MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb

class StaleMembersQueryVerb(MergedSiblingsQueryVerbMixin, SubtreeScopedQueryVerb):
    verb_name = 'stale-members'
    help_text = "Whole-repo reads of members no class of their receiver's family declares (callers left on a renamed, split or deleted member)"
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        ResultLimit.add_argument(parser, default=0, what='Max stale reads/keywords per section')
    @staticmethod
    def _unresolved_imports(index: RepositoryQueryIndex) -> tuple[UnresolvedImport, ...]:
        parsed_modules = tuple((index.module_parsed_source(module_name) for module_name in sorted(index.modules_by_name)))
        tree = ModuleTree(parsed_modules)
        return tuple(sorted([_item for parsed in parsed_modules for _item in tree.unresolved(parsed)], key=lambda item: (item.file_path, item.lineno, item.module, item.name)))
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stale = StaleReferences(index)
        reads = [read for read in stale.reads() if cls.in_scope(args, read.location)]
        keywords = [keyword for keyword in stale.keywords() if cls.in_scope(args, keyword.location)]
        missing = [item for item in stale.missing_arguments() if cls.in_scope(args, item.location)]
        unresolved = [item for item in cls._unresolved_imports(index) if cls.in_scope(args, f'{index.relpath(item.file_path)}:{item.lineno}')]
        limit: ResultLimit = args.limit
        shown_reads = limit.take(reads)
        shown_keywords = limit.take(keywords)
        shown_missing = limit.take(missing)
        shown_unresolved = limit.take(unresolved)
        return QueryResult.from_lines([cls.heading(index, args), f'  summary: stale_reads={len(reads)} | stale_keywords={len(keywords)} | missing_arguments={len(missing)} | unresolved_imports={len(unresolved)}', '', f'[READS OF UNDECLARED MEMBERS] ({len(reads)}):', *(read.line() for read in shown_reads), *limit.more(len(reads), '  '), '', f'[KEYWORDS NO CALLEE ACCEPTS] ({len(keywords)}):', *(keyword.line() for keyword in shown_keywords), *limit.more(len(keywords), '  '), *(('', f'[MISSING REQUIRED ARGUMENTS] ({len(missing)}):', *(item.line() for item in shown_missing), *limit.more(len(missing), '  ')) if missing else ()), *(('', f'[UNRESOLVED IMPORTED NAMES] ({len(unresolved)}):', *(f'  {index.relpath(item.file_path)}:{item.lineno} from {item.module} import {item.name}' for item in shown_unresolved), *limit.more(len(unresolved), '  ')) if unresolved else ())], {'root': str(index.root), 'in_subtrees': list(args.in_subtrees), 'stale_reads': [read.to_payload() for read in shown_reads], 'stale_reads_total': len(reads), 'stale_keywords': [keyword.to_payload() for keyword in shown_keywords], 'stale_keywords_total': len(keywords), 'missing_arguments': [item.to_payload() for item in shown_missing], 'missing_arguments_total': len(missing), 'unresolved_imports': [{'location': f'{index.relpath(item.file_path)}:{item.lineno}', 'file_path': index.relpath(item.file_path), 'lineno': item.lineno, 'module': item.module, 'name': item.name} for item in shown_unresolved], 'unresolved_imports_total': len(unresolved)})
