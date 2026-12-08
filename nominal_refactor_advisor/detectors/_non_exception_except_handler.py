"""Detect `except` handlers naming a scanned class that does not inherit `BaseException` (PatternId 104).

Catching a class that does not inherit `BaseException` raises
`TypeError: catching classes that do not inherit from BaseException is not allowed`
the first time the `try` block fails, silently turning an error boundary into a crash.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import exception_types
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import (
    GroupMembershipEscapeDetector,
    is_test_module_path,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_KNOWN_NON_EXCEPTION_BASES = frozenset(
    {
        "object",
        "ABC",
        "Protocol",
        "Generic",
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "NamedTuple",
        "TypedDict",
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "str",
        "int",
        "float",
        "bytes",
    }
)


def _builtin_exception_names() -> frozenset[str]:
    names: set[str] = set()
    stack: list[type[BaseException]] = [BaseException]
    while stack:
        current = stack.pop()
        if current.__module__ == "builtins":
            names.add(current.__name__)
        stack.extend(current.__subclasses__())
    return frozenset(names)


_BUILTIN_EXCEPTION_NAMES = _builtin_exception_names()


@dataclass(frozen=True)
class ClassBaseHierarchyFacts:
    """Class names and their direct base leaf names in one module."""

    class_bases: tuple[tuple[str, tuple[str, ...]], ...]


class _BaseLeafProbe(ShallowAstNodeProbe):
    """Unwrap `Generic[T]` subscripts and return the terminal class name."""

    def __init__(self) -> None:
        self.leaf = ""

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.leaf = ExpressionReference.decoded(node.value).terminal_name or ""

    def generic_visit(self, node: ast.AST) -> None:
        self.leaf = ExpressionReference.decoded(node).terminal_name or ""

    @classmethod
    def leaf_of(cls, expr: ast.expr) -> str:
        probe = cls()
        probe.visit(expr)
        return probe.leaf


class _CaughtNamesProbe(ShallowAstNodeProbe):
    """Extract unqualified caught class names (`except Foo:` / `except (Foo, Bar):`).

    Qualified external attributes like `sqlite3.Error` are skipped so an external
    exception type is never conflated with an unrelated local class of the same leaf name.
    """

    def __init__(self) -> None:
        self.names: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.names.append(node.id)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            name = ExpressionReference.decoded(elt).identifier
            if name:
                self.names.append(name)

    @classmethod
    def names_of(cls, expr: ast.expr) -> tuple[str, ...]:
        probe = cls()
        probe.visit(expr)
        return tuple(probe.names)


class _ClassBasesVisitor(ast.NodeVisitor):
    """Collect `(class_name, direct_base_leaf_names)` for every class in a module."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, tuple[str, ...]]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = tuple(
            leaf for base in node.bases if (leaf := _BaseLeafProbe.leaf_of(base))
        )
        self.entries.append((node.name, bases))
        self.generic_visit(node)


class _ExceptHandlerVisitor(ast.NodeVisitor):
    """Collect `(handler, caught_name)` pairs across a module."""

    def __init__(self) -> None:
        self.handlers: list[tuple[ast.ExceptHandler, str]] = []

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        for exc_expr in exception_types(node):
            for name in _CaughtNamesProbe.names_of(exc_expr):
                self.handlers.append((node, name))
        self.generic_visit(node)


def _provably_non_exception_class_names(
    all_defs: dict[str, list[tuple[str, ...]]],
) -> frozenset[str]:
    """Return class names whose EVERY scanned declaration has a closed non-BaseException hierarchy."""

    cache: dict[str, bool] = {}

    def is_closed_non_exception(name: str, visiting: frozenset[str]) -> bool:
        if name in cache:
            return cache[name]
        if name in _BUILTIN_EXCEPTION_NAMES:
            cache[name] = False
            return False
        if name in _KNOWN_NON_EXCEPTION_BASES:
            cache[name] = True
            return True
        if name in visiting or name not in all_defs:
            return False
        next_visiting = visiting | {name}
        for bases in all_defs[name]:
            if not bases:
                continue
            for base in bases:
                if not is_closed_non_exception(base, next_visiting):
                    cache[name] = False
                    return False
        cache[name] = True
        return True

    return frozenset(
        name for name in all_defs if is_closed_non_exception(name, frozenset())
    )


class NonExceptionExceptHandlerSiteFamily(
    ScanSiteFamily[RestatingSite, ClassBaseHierarchyFacts]
):
    """Collect `except` handler target class names and scanned class base hierarchies."""

    item_type = ScanModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> ClassBaseHierarchyFacts:
        visitor = _ClassBasesVisitor()
        visitor.visit(parsed_module.module)
        return ClassBaseHierarchyFacts(tuple(visitor.entries))

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        visitor = _ExceptHandlerVisitor()
        visitor.visit(parsed_module.module)
        for handler, name in visitor.handlers:
            yield cls.site(parsed_module, handler, name, name, (name,))


class NonExceptionExceptHandlerDetector(
    GroupMembershipEscapeDetector[ClassBaseHierarchyFacts]
):
    """`except` handler catches a scanned class that does not inherit `BaseException`."""

    module_projection_family = NonExceptionExceptHandlerSiteFamily

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, ClassBaseHierarchyFacts]]
    ) -> frozenset[str]:
        all_defs: dict[str, list[tuple[str, ...]]] = {}
        for module in modules:
            for cls_name, bases in module.facts.class_bases:
                all_defs.setdefault(cls_name, []).append(bases)
        return _provably_non_exception_class_names(all_defs)

    restated = RestatedFact(
        fact="This `except` handler catches a scanned class whose closed inheritance hierarchy does not inherit `BaseException`: the first time the guarded block raises, Python crashes with `TypeError: catching classes that do not inherit from BaseException is not allowed` (BOUND-7 / IMPL-10).",
        owner="Exception classes must inherit `Exception` / `BaseException`, and `except` clauses must catch real exception types rather than plain records or aliases.",
        factoring=(
            "Either inherit `Exception` on the caught class (`class MyError(Exception): ...`) "
            "or replace the non-exception class in `except (...):` with the actual `BaseException` subclass raised by the `try` block."
        ),
    )
    finding_spec = restated.spec(
        PatternId.NON_EXCEPTION_EXCEPT_HANDLER,
        "Except handler catches non-BaseException class",
        "every `except` target inherits `BaseException`",
        "`except` handler names a scanned class with a closed non-`BaseException` hierarchy",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: frozenset[str],
    ) -> str:
        del context
        names = _listed(f"`{site.group}`" for site in sites)
        return (
            f"{len(sites)} `except` handler(s) catch non-`BaseException` class(es) {names} — "
            "guaranteed `TypeError` crash the first time the `try` block raises."
        )


__all__ = [
    "ClassBaseHierarchyFacts",
    "NonExceptionExceptHandlerDetector",
    "NonExceptionExceptHandlerSiteFamily",
]
