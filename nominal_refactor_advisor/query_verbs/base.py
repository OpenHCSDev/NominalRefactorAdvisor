from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
import argparse
from abc import abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from metaclass_registry import AutoRegisterMeta, LazyDiscoveryDict, RegistryConfig
from nominal_refactor_advisor.command_example import CommandExamples
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory
from nominal_refactor_advisor.query_fast_absent import FastAbsentPrecheck, run_fast_absent_precheck
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_options import configure
from nominal_refactor_advisor.query_records import matches_subtrees, normalize_subtree_prefixes
from nominal_refactor_advisor.query_root import add_option, add_positional, has_root, reject_directory_as_target, resolve

class QueryVerb(CommandExamples, metaclass=AutoRegisterMeta):
    __registry__: ClassVar[dict[str, type[QueryVerb]]]
    __registry_config__ = RegistryConfig(registry_dict=LazyDiscoveryDict(), key_attribute='verb_name', skip_if_no_key=True, registry_name='query verb', discovery_package=__package__)
    verb_name: ClassVar[str]
    help_text: ClassVar[str]
    command_prefix = ('nra', 'query')
    @classmethod
    def suppresses_read_footer(cls, args: argparse.Namespace) -> bool: return False
    fast_absent_precheck: ClassVar[FastAbsentPrecheck | None] = None
    @classmethod
    def fast_absent_result(cls, root_path: Path, args: argparse.Namespace, *, include_tests: bool) -> tuple[QueryResult, str] | None: return None if (precheck := cls.fast_absent_precheck) is None else run_fast_absent_precheck(precheck, root_path, cls.target_tokens(args), subtrees=cls.scoped_subtrees(args), include_tests=include_tests)
    @classmethod
    def configure_example_parser(cls, parser: argparse.ArgumentParser) -> None:
        configure(parser)
        cls.configure_parser(parser)
        add_option(parser)
    @classmethod
    @abstractmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None: ...
    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path: return resolve(args.root, args.root_override)
    @staticmethod
    def add_root_argument(parser: argparse.ArgumentParser) -> None: add_positional(parser)
    @classmethod
    def target_tokens(cls, args: argparse.Namespace) -> tuple[str, ...]: return ()
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]: return [cls.verb_name, *targets, root]
    @classmethod
    @abstractmethod
    def scoped_subtrees(cls, args: argparse.Namespace) -> Sequence[str]: pass
    @classmethod
    def execute_for_siblings(cls, index: RepositoryQueryIndex, args: argparse.Namespace, siblings: Sequence[RepositoryQueryIndex]) -> QueryResult | None: return None
    @classmethod
    def enrich_result(cls, index: RepositoryQueryIndex, result: QueryResult, args: argparse.Namespace) -> QueryResult: return result
    @classmethod
    @abstractmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult: ...

class SubtreeScoped(QueryVerb):
    @staticmethod
    def add_scope_argument(parser: argparse.ArgumentParser, help_text: str) -> None: parser.add_argument('--in', dest='in_subtrees', action='append', default=[], metavar='SUBTREE', help=help_text)
    @classmethod
    def scoped_subtrees(cls, args: argparse.Namespace) -> Sequence[str]: return tuple(args.in_subtrees)
    @classmethod
    def in_scope(cls, args: argparse.Namespace, location: str) -> bool: return matches_subtrees(location.partition(':')[0], normalize_subtree_prefixes(cls.scoped_subtrees(args)))

class UnscopedQueryVerb(QueryVerb):
    unscoped_because: ClassVar[str]
    @classmethod
    def scoped_subtrees(cls, args: argparse.Namespace) -> Sequence[str]: return ()

class SubtreeScopedQueryVerb(SubtreeScoped):
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, 'Only report findings under this repository-relative path (repeatable)')
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]: return [cls.verb_name, root, *(arg for target in targets for arg in ('--in', target))]
    @classmethod
    def heading(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> str: return f"""{cls.verb_name.upper()} {index.root}{(f" in {', '.join(args.in_subtrees)}" if args.in_subtrees else '')}"""

class _BatchTargetQueryVerb(SubtreeScoped):
    target_help: ClassVar[str]
    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument('targets', nargs='+', help=f'{cls.target_help} (pass multiple targets in one batch; optional trailing ROOT dir)')
        cls.add_scope_argument(parser, 'Restrict results to relative file/directory prefix (repeatable)')
        cls.configure_verb_arguments(parser)
    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None: pass
    @classmethod
    def _split_targets_and_root(cls, args: argparse.Namespace) -> tuple[tuple[str, ...], Path]:
        raw_targets = tuple((str(item) for item in args.targets))
        if (root_override := str(args.root_override or '')): return (raw_targets, resolve(None, root_override))
        if (positional := (raw_targets[-1] if len(raw_targets) >= 2 and ExecutionWorkingDirectory.resolve(raw_targets[-1]).is_dir() else None)) is not None: return (raw_targets[:-1], resolve(positional, None))
        cls.require_implicit_root_targets(raw_targets)
        return (raw_targets, resolve(None, None))
    @classmethod
    def require_implicit_root_targets(cls, targets: tuple[str, ...]) -> None:
        if len(targets) == 1: reject_directory_as_target(cls.verb_name, targets[0])
        if (file_targets := [target for target in targets if ExecutionWorkingDirectory.resolve(target).is_file()]):
            raise ValueError(f'Positional file target(s) {tuple(file_targets)!r} do not select a query root; pass a file root explicitly with --root FILE (or --root . to retain all targets)')
    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        _targets, root_path = cls._split_targets_and_root(args)
        return root_path
    @classmethod
    def target_tokens(cls, args: argparse.Namespace) -> tuple[str, ...]:
        targets, _root_path = cls._split_targets_and_root(args)
        return targets
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        if not targets: raise ValueError(f'Verb {cls.verb_name!r} requires at least one target')
        return [cls.verb_name, *targets, '--root', root]
    @classmethod
    @abstractmethod
    def execute_one(cls, index: RepositoryQueryIndex, target: str, args: argparse.Namespace) -> QueryResult: ...
    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        targets, _root_path = cls._split_targets_and_root(args)
        return cls.enrich_result(index, cls.execute_targets(index, targets, args), args)
    @classmethod
    def execute_targets(cls, index: RepositoryQueryIndex, targets: Sequence[str], args: argparse.Namespace) -> QueryResult: return cls.execute_one(index, targets[0], args) if len(targets) == 1 else QueryResult.from_batch(index.root, targets, [cls.execute_one(index, target, args) for target in targets])

class _FileTargetQueryVerb(_BatchTargetQueryVerb):
    @classmethod
    def require_implicit_root_targets(cls, targets: tuple[str, ...]) -> None:
        implicit_root = resolve(None, None).resolve()
        outside: list[str] = [target for target in targets if (candidate := Path(target)).is_absolute() and candidate.is_file() and ((resolved_target := candidate.resolve()) != implicit_root) and (not resolved_target.is_relative_to(implicit_root))]
        if outside:
            sample = outside[0]
            raise ValueError(f'Absolute file target(s) {tuple(outside)!r} are outside the implicit query root {implicit_root}; pass --root {sample} (or --root {Path(sample).parent}) to query them')

class _RootOnlyQueryVerb(QueryVerb):
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]: return [cls.verb_name, root]

class _OptionalTargetQueryVerb(SubtreeScoped):
    @classmethod
    def _split_target_and_root(cls, args: argparse.Namespace) -> tuple[str, Path]:
        raw_target = str(args.target or '').strip()
        return (raw_target, resolve(args.root, args.root_override)) if has_root(args.root, args.root_override) else ('', resolve(raw_target, None)) if raw_target and ExecutionWorkingDirectory.resolve(raw_target).is_dir() else (raw_target, resolve(None, None))
    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        _target, root_path = cls._split_target_and_root(args)
        return root_path
    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        argv = [cls.verb_name]
        if targets: argv.append(targets[0])
        argv.extend(('--root', root))
        return argv
PlanEmittingQueryMixin = declare_member('PlanEmittingQueryMixin', suppresses_read_footer=classmethod(lambda cls, args: bool(args.emit_plan)))

@dataclass(frozen=True, slots=True)
class IndexRepoMap:
    primary_root: Path
    roots: tuple[Path, ...]
    source_by_rel: Mapping[str, Path]
    source_by_class_fqn: Mapping[str, Path]
    @classmethod
    def from_index(cls, index: RepositoryQueryIndex) -> IndexRepoMap:
        roots = (index.root, *index._source_bases)
        source_by_rel = {index.relpath(mod.source_path): Path(mod.source_path) for mod in index.modules}
        source_by_class_fqn: dict[str, Path] = {fqn: Path(src) for fqn, rec in index.classes_by_fqn.items() if (src := index.module_source_path(rec.owner_module))}
        return cls(primary_root=index.root, roots=roots, source_by_rel=source_by_rel, source_by_class_fqn=source_by_class_fqn)
    @property
    def is_multi_repo(self) -> bool: return len(self.roots) >= 2
    def source_for_location(self, location: str) -> Path: return cached if (cached := self.source_by_rel.get((rel := location.partition(':')[0]))) is not None else candidate if (candidate := Path(rel)).is_absolute() else (self.primary_root / rel).resolve()
    def repo_of_source(self, source_path: Path) -> Path: return next((root for root in self.roots if source_path.is_relative_to(root)), self.primary_root)
    def repo_of_location(self, location: str) -> Path: return self.repo_of_source(self.source_for_location(location))
    def repo_of_class(self, class_fqn: str) -> Path | None: return None if (src := self.source_by_class_fqn.get(class_fqn)) is None else self.repo_of_source(src)
    def spans_multiple_repos(self, locations: Iterable[str]) -> bool:
        if not self.is_multi_repo: return False
        seen: set[Path] = set()
        for loc in locations:
            seen.add(self.repo_of_location(loc))
            if len(seen) >= 2: return True
        return False
    def classes_span_multiple_repos(self, class_fqns: Iterable[str]) -> bool:
        if not self.is_multi_repo: return False
        seen: set[Path] = set()
        for fqn in class_fqns:
            if (repo := self.repo_of_class(fqn)) is not None:
                seen.add(repo)
                if len(seen) >= 2: return True
        return False
    def git_root_and_relpath(self, location: str) -> tuple[Path, str] | None:
        source_path = self.source_for_location(location)
        cur = source_path.parent
        while True:
            if (cur / '.git').exists():
                try: return (cur, source_path.relative_to(cur).as_posix())
                except ValueError: return None
            if cur.parent == cur: return None
            cur = cur.parent

class MergedSiblingsQueryVerbMixin(QueryVerb):
    @classmethod
    def execute_for_siblings(cls, index: RepositoryQueryIndex, args: argparse.Namespace, siblings: Sequence[RepositoryQueryIndex]) -> QueryResult | None: return cls.execute(index.merge_with_siblings(siblings), args)
