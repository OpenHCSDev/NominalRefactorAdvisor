"""What an installed class outside the scan declares, read from its source and never run.

The query index, the diff gate and the detectors ask it which members an external base gives
a repository class; a base whose source cannot be read answers nothing, so no reader of it is
called stale."""

from __future__ import annotations

import abc
import ast
import builtins
import enum
import typing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactIndexedClass,
    CompactRepositoryPublicExposureIndex,
    installed_class_declarations_declaration,
)
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.role_suffixes import NameDispatchConvention

_TRIVIAL_EXTERNAL_BASES = frozenset(
    f"{module.__name__}.{name}"
    for module, markers in (
        (builtins, (object,)),
        (abc, (abc.ABC,)),
        (typing, (typing.Generic, typing.Protocol, typing.NamedTuple, typing.TypedDict)),
        (enum, (enum.Enum, enum.IntEnum, enum.StrEnum)),
    )
    for name, value in vars(module).items()
    if any(value is marker for marker in markers)
)


class _StoreContext(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.stores = False

    def visit_Store(self, node: ast.Store) -> None:
        self.stores = True


class _SelfAttributeWrites(ast.NodeVisitor):
    """The names a class's methods assign on `self`: `self.defaults = defaults` in
    `torch.optim.Optimizer.__init__` declares `defaults` as surely as a class-body annotation."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        context = _StoreContext()
        context.visit(node.ctx)
        if context.stores and ExpressionReference.decoded(node.value).identifier == "self":
            self.names.add(node.attr)
        self.generic_visit(node)


@lru_cache(maxsize=256)
def _installed_module(file_path: str) -> ast.Module:
    return ast.parse(Path(file_path).read_text(encoding="utf-8"), filename=file_path)


class _ClassAtLine(ast.NodeVisitor):
    """The class statement a compact declaration's line points at."""

    def __init__(self, name: str, line: int) -> None:
        self.name, self.line = name, line
        self.found: tuple[ast.ClassDef, ...] = ()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name == self.name and node.lineno <= self.line <= (node.end_lineno or node.lineno):
            self.found = (node,)
        self.generic_visit(node)


@dataclass(frozen=True)
class InstalledClassSelfAttributes:
    """The `self.<name>` attributes assigned inside one installed class."""

    simple_name: str
    line: int
    end_line: int
    names: frozenset[str]


class _ModuleClassSelfAttributes(ast.NodeVisitor):
    """Collect `self.<name>` writes for every class in one module in a single pass."""

    def __init__(self) -> None:
        self.items: list[InstalledClassSelfAttributes] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        writes = _SelfAttributeWrites()
        writes.visit(node)
        self.items.append(
            InstalledClassSelfAttributes(
                simple_name=node.name,
                line=node.lineno,
                end_line=node.end_lineno or node.lineno,
                names=frozenset(writes.names),
            )
        )
        self.generic_visit(node)


class InstalledClassSelfAttributesFamily(CollectedFamily[InstalledClassSelfAttributes]):
    """Disk-cached per-class `self.<name>` writes for an installed module."""

    item_type = InstalledClassSelfAttributes

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[InstalledClassSelfAttributes]:
        collector = _ModuleClassSelfAttributes()
        collector.visit(parsed_module.module)
        return collector.items


def instance_attribute_names(declaration: CompactIndexedClass) -> frozenset[str]:
    """The attributes an installed class's methods assign on `self`, read from its source.
    A source that cannot be read or parsed contributes none: its other members still count."""

    cached_items = InstalledModule.family_items(
        declaration.module_name, InstalledClassSelfAttributesFamily
    )
    if cached_items is not None:
        matched: InstalledClassSelfAttributes | None = None
        for item in cached_items:
            if item.simple_name == declaration.simple_name and item.line <= declaration.line <= item.end_line:
                matched = item
        if matched is not None:
            return matched.names
        return frozenset()
    try:
        module = _installed_module(declaration.file_path)
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return frozenset()
    finder = _ClassAtLine(declaration.simple_name, declaration.line)
    finder.visit(module)
    writes = _SelfAttributeWrites()
    for node in finder.found:
        writes.visit(node)
    return frozenset(writes.names)


@dataclass(frozen=True)
class InstalledAncestry:
    """An installed class's resolved ancestry: its qualified name and every
    resolved ancestor's, with the member names they declare."""

    qualified_names: frozenset[str]
    member_names: frozenset[str]
    proves_member_absence: ClassVar[bool] = True

    def may_declare(self, member: str) -> bool:
        """Whether this namespace has not proved `member` absent."""

        return member in self.member_names

    def self_attribute_contract(
        self, dynamic_members: frozenset[str]
    ) -> frozenset[str] | None:
        """Known self attributes when the namespace proves no dynamic fallback."""

        return None if self.member_names & dynamic_members else self.member_names

    def dispatches(self, method_name: str) -> bool:
        """Whether a framework root in this ancestry calls `method_name` by name."""

        return any(
            convention.dispatches(method_name)
            and not convention.roots.isdisjoint(self.qualified_names)
            for convention in NameDispatchConvention.conventions()
        )


class PartialInstalledAncestry(InstalledAncestry):
    """Stub or unread ancestry proves known members, not a complete namespace."""

    proves_member_absence = False

    def may_declare(self, member: str) -> bool:
        return True

    def self_attribute_contract(
        self, dynamic_members: frozenset[str]
    ) -> frozenset[str] | None:
        return None


def installed_external_ancestry(
    qualified_name: str,
    unscanned: CompactRepositoryPublicExposureIndex,
    cache: dict[str, InstalledAncestry | None],
) -> InstalledAncestry | None:
    """Keep known declarations and the evidence for a complete member namespace.

    Stubs and unread parents leave absence unproved without erasing members
    already declared. None means even the root declaration could not be read.
    """

    if qualified_name in cache:
        return cache[qualified_name]
    root = installed_class_declarations_declaration(qualified_name, unscanned)
    if root is None:
        cache[qualified_name] = None
        return None
    members: set[str] = set()
    ancestry_type = InstalledAncestry
    pending: list[CompactIndexedClass] = [root]
    seen: set[str] = {qualified_name}
    while pending:
        current = pending.pop()
        if Path(current.file_path).suffix == ".pyi":
            ancestry_type = PartialInstalledAncestry
        members.update(current.method_names)
        members.update(current.abstract_method_names)
        members.update(
            decl.name for decl in current.direct_member_declarations
        )
        members.update(instance_attribute_names(current))
        for base_ref in current.base_references:
            base_name = base_ref.qualified_name
            if not base_name:
                ancestry_type = PartialInstalledAncestry
                continue
            if base_name in seen:
                continue
            seen.add(base_name)
            if base_name in _TRIVIAL_EXTERNAL_BASES:
                continue
            resolved_base = installed_class_declarations_declaration(base_name, unscanned)
            if resolved_base is None:
                ancestry_type = PartialInstalledAncestry
                continue
            pending.append(resolved_base)
    ancestry = ancestry_type(frozenset(seen), frozenset(members))
    cache[qualified_name] = ancestry
    return ancestry


_PLURAL_COLLECTION_ANNOTATION_NAMES = frozenset(
    {
        "Collection",
        "FrozenSet",
        "Iterable",
        "List",
        "MutableSequence",
        "Sequence",
        "Set",
        "frozenset",
        "list",
        "set",
    }
)


def _annotation_is_plural_collection(node: ast.expr | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return False
    if isinstance(node, ast.Subscript):
        base = node.value
        base_name = (
            base.id
            if isinstance(base, ast.Name)
            else base.attr
            if isinstance(base, ast.Attribute)
            else ""
        )
        if base_name in ("tuple", "Tuple"):
            return (
                isinstance(node.slice, ast.Tuple)
                and len(node.slice.elts) == 2
                and isinstance(node.slice.elts[1], ast.Constant)
                and node.slice.elts[1].value is Ellipsis
            )
        return base_name in _PLURAL_COLLECTION_ANNOTATION_NAMES
    base_name = (
        node.id
        if isinstance(node, ast.Name)
        else node.attr
        if isinstance(node, ast.Attribute)
        else ""
    )
    return base_name in _PLURAL_COLLECTION_ANNOTATION_NAMES


def external_method_declares_plural_return(
    qualified_name: str,
    method_name: str,
    unscanned: CompactRepositoryPublicExposureIndex,
) -> bool:
    """Whether an installed external class or any of its resolved ancestors declares
    `method_name` with a variable-length plural collection return annotation
    (such as `tuple[T, ...]` or `Sequence[T]`)."""

    root = installed_class_declarations_declaration(qualified_name, unscanned)
    if root is None:
        return False
    pending: list[CompactIndexedClass] = [root]
    seen: set[str] = {qualified_name}
    while pending:
        current = pending.pop()
        if method_name in current.method_names or method_name in current.abstract_method_names:
            try:
                module = _installed_module(current.file_path)
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                module = None
            if module is not None:
                finder = _ClassAtLine(current.simple_name, current.line)
                finder.visit(module)
                for class_node in finder.found:
                    for stmt in class_node.body:
                        if (
                            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and stmt.name == method_name
                            and _annotation_is_plural_collection(stmt.returns)
                        ):
                            return True
        for base_ref in current.base_references:
            base_name = base_ref.qualified_name
            if not base_name or base_name in seen:
                continue
            seen.add(base_name)
            if base_name in _TRIVIAL_EXTERNAL_BASES:
                continue
            resolved_base = installed_class_declarations_declaration(base_name, unscanned)
            if resolved_base is not None:
                pending.append(resolved_base)
    return False
