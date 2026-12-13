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


_SKIP_READ_WALK_TYPES: tuple[type[ast.AST], ...] = (
    ast.Load,
    ast.Store,
    ast.Del,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.And,
    ast.Or,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Invert,
)


_STMT_CONTAINER_TYPES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def collect_module_class_headers(parsed_module: ParsedModule) -> tuple[ClassHeader, ...]:
    """Fast statement-only walk collecting every `ClassHeader` in `parsed_module`."""

    if "class " not in parsed_module.source:
        return ()
    headers: list[ClassHeader] = []
    containers = _STMT_CONTAINER_TYPES
    stack: list[ast.AST] = list(parsed_module.module.body)
    while stack:
        node = stack.pop()
        node_type = type(node)
        if node_type is ast.ClassDef:
            assert isinstance(node, ast.ClassDef)
            headers.append(ClassHeader(node.name, base_names(node)))
            stack.extend(node.body)
        elif node_type in containers:
            stack.extend(ast.iter_child_nodes(node))
    return tuple(headers)


def _collect_module_name_uses(module: ast.Module) -> ModuleNameUses:
    """Single-pass iterative collection of all class headers and non-base name reads."""

    headers: list[ClassHeader] = []
    names: set[str] = set()
    export_list = NamesReadOutsideBases.EXPORT_LIST
    iter_children = ast.iter_child_nodes
    skip_types = _SKIP_READ_WALK_TYPES
    stack: list[ast.AST] = list(module.body)
    while stack:
        node = stack.pop()
        node_type = type(node)
        if node_type in skip_types:
            continue
        if node_type is ast.Name:
            assert isinstance(node, ast.Name)
            names.add(node.id)
            continue
        if node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            names.add(node.attr)
            stack.append(node.value)
            continue
        if node_type is ast.Constant:
            assert isinstance(node, ast.Constant)
            value = node.value
            if type(value) is str and value.isidentifier():
                names.add(value)
            continue
        if node_type is ast.ClassDef:
            assert isinstance(node, ast.ClassDef)
            headers.append(ClassHeader(node.name, base_names(node)))
            stack.extend(node.body)
            for keyword in node.keywords:
                stack.append(keyword.value)
            stack.extend(node.decorator_list)
            continue
        if node_type is ast.Assign:
            assert isinstance(node, ast.Assign)
            targets = node.targets
            if len(targets) == 1:
                first_target = targets[0]
                if type(first_target) is ast.Name and first_target.id == export_list:
                    continue
        stack.extend(iter_children(node))
    return ModuleNameUses(
        headers=tuple(headers),
        read=tuple(sorted(names)),
    )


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
        return _collect_module_name_uses(parsed_module.module)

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
