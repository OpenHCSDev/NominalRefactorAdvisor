"""Current-source consumer candidates for one module or a relocation batch."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.source_index import SourceFileDigest


class _LiteralMatches(ABC):
    """Every requested literal present in text, including overlapping matches."""

    @abstractmethod
    def matching(self, text: str) -> frozenset[str]: ...

    @classmethod
    def of(cls, literals: frozenset[str]) -> _LiteralMatches:
        if len(literals) == 1:
            return _SingleLiteral(next(iter(literals)))
        return _MultipleLiterals(literals)


_SingleLiteral = declare_record('_SingleLiteral', [('literal', 'str')], _bases=(_LiteralMatches,), namespace={'matching': lambda self, text: frozenset((self.literal,)) if self.literal in text else frozenset()})


class _MultipleLiterals(_LiteralMatches):
    """Aho-Corasick matching: one text walk for all requested module leaves."""

    def __init__(self, literals: frozenset[str]) -> None:
        self.edges: list[dict[str, int]] = [{}]
        self.failures: list[int] = [0]
        self.outputs: list[set[str]] = [set()]
        self.output_links: list[int] = [0]
        for literal in literals:
            state = 0
            for character in literal:
                if character not in self.edges[state]:
                    self.edges[state][character] = len(self.edges)
                    self.edges.append({})
                    self.failures.append(0)
                    self.outputs.append(set())
                    self.output_links.append(0)
                state = self.edges[state][character]
            self.outputs[state].add(literal)
        pending = deque(self.edges[0].values())
        while pending:
            state = pending.popleft()
            for character, child in self.edges[state].items():
                pending.append(child)
                failure = self.failures[state]
                while failure and character not in self.edges[failure]:
                    failure = self.failures[failure]
                self.failures[child] = self.edges[failure].get(character, 0)
                suffix = self.failures[child]
                self.output_links[child] = (
                    suffix if self.outputs[suffix] else self.output_links[suffix]
                )

    def matching(self, text: str) -> frozenset[str]:
        found = set(self.outputs[0])
        reported: set[int] = set()
        state = 0
        for character in text:
            while state and character not in self.edges[state]:
                state = self.failures[state]
            state = self.edges[state].get(character, 0)
            output = state if self.outputs[state] else self.output_links[state]
            while output and output not in reported:
                found.update(self.outputs[output])
                reported.add(output)
                output = self.output_links[output]
        return frozenset(found)


@dataclass
class ModuleConsumerFiles:
    """The existing text/package candidate rule, derived once per source state.

    This is not a reachability proof. Every returned consumer still passes the
    original import, namespace, alias and effect checks. A batch prepares all its
    module names in one pass; a singleton retains the native string search.
    """

    context: CodemodSelectorContext
    _files_by_module: dict[str, tuple[SourceFileDigest, ...]] = field(
        default_factory=dict, init=False
    )

    @classmethod
    def in_context(cls, context: CodemodSelectorContext) -> ModuleConsumerFiles:
        return context.retained_operation_derivation(cls, lambda: cls(context))

    def prepare(self, module_names: Iterable[str]) -> None:
        pending = tuple(
            name for name in dict.fromkeys(module_names) if name not in self._files_by_module
        )
        if not pending:
            return
        names_by_leaf: dict[str, list[str]] = defaultdict(list)
        names_by_package: dict[str, list[str]] = defaultdict(list)
        for name in pending:
            names_by_leaf[name.rpartition(".")[2]].append(name)
            owner = self.context.module_import_graph.unique_source_file_for_module_name(name)
            if owner is not None and owner.file_path.endswith("/__init__.py"):
                names_by_package[owner.file_path.removesuffix("__init__.py")].append(name)
        matcher = _LiteralMatches.of(frozenset(names_by_leaf))
        files: dict[str, list[SourceFileDigest]] = {name: [] for name in pending}
        for source_file in self.context.source_index.files:
            path = source_file.file_path
            if path not in self.context.module_nodes_by_file_path:
                continue
            reached = {
                name
                for leaf in matcher.matching(self.context.sources_by_file_path[path])
                for name in names_by_leaf[leaf]
            }
            for parent in PurePosixPath(path).parents:
                reached.update(names_by_package.get(parent.as_posix().rstrip("/") + "/", ()))
            for name in reached:
                files[name].append(source_file)
        self._files_by_module.update({name: tuple(items) for name, items in files.items()})

    def matching_files(self, module_name: str) -> Iterator[tuple[SourceFileDigest, ParsedModule]]:
        self.prepare((module_name,))
        for source_file in self._files_by_module[module_name]:
            yield source_file, self.context.parsed_module_for_source_path(source_file.file_path)
