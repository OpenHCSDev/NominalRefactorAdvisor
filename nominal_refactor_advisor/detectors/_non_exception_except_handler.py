"""Detect `except` handlers naming a scanned class that does not inherit `BaseException` (PatternId 104).

Catching a class that does not inherit `BaseException` raises
`TypeError: catching classes that do not inherit from BaseException is not allowed`
the first time the `try` block fails, silently turning an error boundary into a crash.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from nominal_refactor_advisor.ast_field_decoders import exception_types
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
)
from nominal_refactor_advisor.detectors._base import (
    cached_class_def_to_modules,
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.detectors._relocation_escapes import (
    GroupMembershipEscapeDetector,
    is_test_module_path,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.models import RefactorFinding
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


def _iter_statements(body: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """Walk compound statement bodies without descending into expression subtrees."""

    stack: list[ast.stmt] = list(reversed(body))
    while stack:
        stmt = stack.pop()
        yield stmt
        match stmt:
            case ast.FunctionDef(body=nested) | ast.AsyncFunctionDef(body=nested) | ast.ClassDef(body=nested) | ast.With(body=nested) | ast.AsyncWith(body=nested):
                stack.extend(reversed(nested))
            case ast.If(body=nested, orelse=orelse) | ast.For(body=nested, orelse=orelse) | ast.AsyncFor(body=nested, orelse=orelse) | ast.While(body=nested, orelse=orelse):
                if orelse:
                    stack.extend(reversed(orelse))
                stack.extend(reversed(nested))
            case ast.Try(body=nested, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=nested, handlers=handlers, orelse=orelse, finalbody=finalbody):
                if finalbody:
                    stack.extend(reversed(finalbody))
                if orelse:
                    stack.extend(reversed(orelse))
                for handler in reversed(handlers):
                    stack.extend(reversed(handler.body))
                stack.extend(reversed(nested))
            case ast.Match(cases=cases):
                for case in reversed(cases):
                    stack.extend(reversed(case.body))


def _class_bases_in_module(
    parsed_module: ParsedModule,
    names: frozenset[str] | None = None,
) -> list[tuple[str, tuple[str, ...]]]:
    entries: list[tuple[str, tuple[str, ...]]] = []
    for stmt in _iter_statements(parsed_module.module.body):
        match stmt:
            case ast.ClassDef(name=cls_name, bases=cls_bases) if (
                names is None or cls_name in names
            ):
                bases = tuple(
                    leaf
                    for base in cls_bases
                    if (leaf := _BaseLeafProbe.leaf_of(base))
                )
                entries.append((cls_name, bases))
    return entries


def _except_handlers_in_module(
    parsed_module: ParsedModule,
) -> list[tuple[ast.ExceptHandler, str]]:
    handlers: list[tuple[ast.ExceptHandler, str]] = []
    for stmt in _iter_statements(parsed_module.module.body):
        match stmt:
            case ast.Try(handlers=try_handlers) | ast.TryStar(handlers=try_handlers):
                for handler in try_handlers:
                    for exc_expr in exception_types(handler):
                        for name in _CaughtNamesProbe.names_of(exc_expr):
                            handlers.append((handler, name))
    return handlers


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
        if "class " not in parsed_module.source:
            return ClassBaseHierarchyFacts(())
        return ClassBaseHierarchyFacts(tuple(_class_bases_in_module(parsed_module)))

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if (
            is_test_module_path(parsed_module.file_path)
            or "except" not in parsed_module.source
        ):
            return
        for handler, name in _except_handlers_in_module(parsed_module):
            yield cls.site(parsed_module, handler, name, name, (name,))


class NonExceptionExceptHandlerDetector(
    GroupMembershipEscapeDetector[ClassBaseHierarchyFacts]
):
    """`except` handler catches a scanned class that does not inherit `BaseException`."""

    module_projection_family = NonExceptionExceptHandlerSiteFamily
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                NonExceptionExceptHandlerSiteFamily, ()
            )
            if isinstance(item, ScanModule)
            for site in item.sites
        )
        frontier = {
            site.group
            for site in target_sites
            if site.group not in _BUILTIN_EXCEPTION_NAMES
        }
        if not frontier:
            return {}
        req_mods = set(scope_context.target_module_names)
        class_sources = tuple(
            (mod_name, source)
            for mod_name, source in scope_context.sources_by_mod.items()
            if "class " in source
        )
        classes_by_leaf: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
        for indexed in scope_context.class_index.classes_by_symbol.values():
            classes_by_leaf.setdefault(indexed.simple_name, []).append(
                (
                    indexed.module_name,
                    tuple(
                        base.rpartition(".")[2] for base in indexed.declared_base_names
                    ),
                )
            )
        resolved: set[str] = set()
        while frontier:
            resolved.update(frontier)
            next_frontier: set[str] = set()
            for name in frontier:
                for mod_name, bases in classes_by_leaf.get(name, ()):
                    req_mods.add(mod_name)
                    for base in bases:
                        if (
                            base not in resolved
                            and base not in _BUILTIN_EXCEPTION_NAMES
                            and base not in _KNOWN_NON_EXCEPTION_BASES
                        ):
                            next_frontier.add(base)
            class_pat = re.compile(
                r"\bclass\s+(?:"
                + "|".join(re.escape(name) for name in sorted(frontier))
                + r")\b(?:\s*\(([^:]*)\))?\s*:"
            )
            cand_mods = scope_context.modules_defining_classes(frontier)
            for mod_name in cand_mods:
                source = scope_context.sources_by_mod[mod_name]
                matched_any = False
                for match in class_pat.finditer(source):
                    matched_any = True
                    bases_text = match.group(1)
                    if bases_text:
                        for tok in re.findall(r"[A-Za-z_]\w*", bases_text):
                            if (
                                tok not in resolved
                                and tok not in _BUILTIN_EXCEPTION_NAMES
                                and tok not in _KNOWN_NON_EXCEPTION_BASES
                            ):
                                next_frontier.add(tok)
                if matched_any:
                    req_mods.add(mod_name)
            frontier = next_frontier
        return {NonExceptionExceptHandlerSiteFamily: frozenset(req_mods)}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_sites = [
            site
            for module in modules
            if includes_path(module.path)
            for site in NonExceptionExceptHandlerSiteFamily.sites(module)
        ]
        frontier = {
            site.group
            for site in target_sites
            if site.group not in _BUILTIN_EXCEPTION_NAMES
        }
        if not frontier:
            return []
        class_modules = tuple(
            module for module in modules if "class " in module.source
        )
        all_defs: dict[str, list[tuple[str, ...]]] = {}
        resolved: set[str] = set()
        sources_by_mod = {m.module_name: m.source for m in modules.modules}
        class_def_inv = cached_class_def_to_modules(sources_by_mod)
        mod_by_name = {m.module_name: m for m in class_modules}
        while frontier:
            resolved.update(frontier)
            frontier_frozen = frozenset(frontier)
            next_frontier: set[str] = set()
            cand_mod_names: set[str] = set()
            for name in frontier_frozen:
                mods_for_name = class_def_inv.get(name)
                if mods_for_name is not None:
                    cand_mod_names.update(mods_for_name)
            for mod_name in cand_mod_names:
                module = mod_by_name.get(mod_name)
                if module is None:
                    continue
                for cls_name, bases in _class_bases_in_module(module, frontier_frozen):
                    all_defs.setdefault(cls_name, []).append(bases)
                    for base in bases:
                        if (
                            base not in resolved
                            and base not in _BUILTIN_EXCEPTION_NAMES
                            and base not in _KNOWN_NON_EXCEPTION_BASES
                        ):
                            next_frontier.add(base)
            frontier = next_frontier
        return self.findings_from_sites(
            target_sites, _provably_non_exception_class_names(all_defs)
        )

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
