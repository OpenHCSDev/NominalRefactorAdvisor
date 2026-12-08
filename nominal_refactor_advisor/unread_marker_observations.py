"""Observations for capability markers nothing asks about.

A class with no members is a pure name. The name earns its place when something
asks for it: an `isinstance` or `issubclass` test, a registry query, an
annotation. A member-less class that the scan names only in base lists changes
no lookup and answers no question, so what its name declares is implemented, if
at all, by code the class does not own.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
    base_names,
    statements_after_docstring,
)


@dataclass(frozen=True)
class ClassHeader:
    """One class as its header writes it: its name and the simple names of its bases."""

    name: str
    bases: tuple[str, ...]


@dataclass(frozen=True)
class ModuleNameUses:
    """What one module says about class names: every header it declares, at any
    depth, and every name it reads anywhere but a base list."""

    headers: tuple[ClassHeader, ...]
    read: tuple[str, ...]


class NamesReadOutsideBases(ast.NodeVisitor):
    """Every name a module reads, apart from the bases of its class headers and its
    export list. A string that spells an identifier counts: registries are keyed
    that way."""

    EXPORT_LIST: ClassVar[str] = "__all__"

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for read in (*node.decorator_list, *(keyword.value for keyword in node.keywords), *node.body):
            self.visit(read)

    def visit_Assign(self, node: ast.Assign) -> None:
        match node.targets:
            case [ast.Name(id=self.EXPORT_LIST)]:
                return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.names.add(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        match node.value:
            case str(text) if text.isidentifier():
                self.names.add(text)


@dataclass(frozen=True)
class MarkerNamesModule(ScanModule[RestatingSite, ModuleNameUses]):
    pass


class MemberlessClassSiteFamily(ScanSiteFamily[RestatingSite, ModuleNameUses]):
    """A module-level class whose body is at most a docstring, written with no
    decorator, no class keyword and at most one plainly named base.

    Two or more bases name a combination and a subscripted base binds a type
    argument, each a fact the header itself states; a keyword or a decorator hands
    the class to code that may read it.
    """

    item_type = MarkerNamesModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> ModuleNameUses:
        reads = NamesReadOutsideBases()
        reads.visit(parsed_module.module)
        return ModuleNameUses(
            headers=tuple(
                ClassHeader(node.name, base_names(node))
                for _index, node in parsed_module.syntax_index.indexed_nodes_of_type(ast.ClassDef)
            ),
            read=tuple(sorted(reads.names)),
        )

    @classmethod
    def is_memberless(cls, node: ast.ClassDef) -> bool:
        return all(
            isinstance(statement, ast.Pass) for statement in statements_after_docstring(node.body)
        )

    @classmethod
    def header_states_nothing(cls, node: ast.ClassDef) -> bool:
        """No decorator, no keyword, and at most one base, written as a plain name."""

        return (
            not node.keywords
            and not node.decorator_list
            and len(node.bases) <= 1
            and all(isinstance(base, ast.Name | ast.Attribute) for base in node.bases)
        )

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for node in parsed_module.module.body:
            if (
                isinstance(node, ast.ClassDef)
                and cls.is_memberless(node)
                and cls.header_states_nothing(node)
            ):
                yield cls.site(parsed_module, node, node.name, node.name, base_names(node))
