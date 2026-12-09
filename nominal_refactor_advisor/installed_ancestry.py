"""What an installed class outside the scan declares, read from its source and never run.

The query index, the diff gate and the detectors ask it which members an external base gives
a repository class; a base whose source cannot be read answers nothing, so no reader of it is
called stale."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.class_index import (
    CompactIndexedClass,
    CompactRepositoryPublicExposureIndex,
    InstalledClassDeclarations,
)
from nominal_refactor_advisor.role_suffixes import NameDispatchConvention

_TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES = frozenset(
    {
        "object",
        "ABC",
        "Generic",
        "Protocol",
        "NamedTuple",
        "TypedDict",
        "Enum",
        "IntEnum",
        "StrEnum",
    }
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


def instance_attribute_names(declaration: CompactIndexedClass) -> frozenset[str]:
    """The attributes an installed class's methods assign on `self`, read from its source.
    A source that cannot be read or parsed contributes none: its other members still count."""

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

    def dispatches(self, method_name: str) -> bool:
        """Whether a framework root in this ancestry calls `method_name` by name."""

        return any(
            convention.dispatches(method_name)
            and not convention.roots.isdisjoint(self.qualified_names)
            for convention in NameDispatchConvention.conventions()
        )


def installed_external_ancestry(
    qualified_name: str,
    unscanned: CompactRepositoryPublicExposureIndex,
    cache: dict[str, InstalledAncestry | None],
) -> InstalledAncestry | None:
    """Resolve and cache an installed external class's ancestry and declared members; None
    when any ancestor's source cannot be read, since its members are then unknown."""

    if qualified_name in cache:
        return cache[qualified_name]
    root = InstalledClassDeclarations.declaration(qualified_name, unscanned)
    if root is None:
        cache[qualified_name] = None
        return None
    members: set[str] = set()
    pending: list[CompactIndexedClass] = [root]
    seen: set[str] = {qualified_name}
    while pending:
        current = pending.pop()
        members.update(current.method_names)
        members.update(current.abstract_method_names)
        members.update(
            decl.name for decl in current.direct_member_declarations
        )
        members.update(instance_attribute_names(current))
        for base_ref in current.base_references:
            base_name = base_ref.qualified_name
            if not base_name or base_name in seen:
                continue
            if base_name.rsplit(".", 1)[-1] in _TRIVIAL_EXTERNAL_BASE_SIMPLE_NAMES:
                continue
            seen.add(base_name)
            resolved_base = InstalledClassDeclarations.declaration(base_name, unscanned)
            if resolved_base is None:
                cache[qualified_name] = None
                return None
            pending.append(resolved_base)
    ancestry = InstalledAncestry(frozenset(seen), frozenset(members))
    cache[qualified_name] = ancestry
    return ancestry
