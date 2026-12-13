"""Source edits that route foreign-class filters through one declared family."""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property, partial
from importlib import import_module
from typing import ClassVar, Self

from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput

from nominal_refactor_advisor.ast_tools import (
    FocusedSiteModuleFamilyMixin,
    ParsedModule,
)
from nominal_refactor_advisor.refactors.cases_family import handback
from nominal_refactor_advisor.codemod_declaration_source import (
    PythonExpressionSourceFormatter,
)
from nominal_refactor_advisor.codemod_source_edits import (
    SourceLineSpan,
    SourceTextGeometry,
    SourceTextSpan,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.foreign_family import ForeignFamily, FunctionDefinition
from nominal_refactor_advisor.observation_families import (
    ShapeFamily,
    TypeArgumentResolver,
)
from nominal_refactor_advisor.observation_shapes import (
    ForeignFamilySiteModule,
    ForeignFamilySiteShape,
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class ImportedClassReference:
    """A class named by its qualified import path, imported where a rewrite names it."""

    import_path: str

    @cached_property
    def module_name(self) -> str:
        return self.import_path.rpartition(".")[0]

    @cached_property
    def class_name(self) -> str:
        return self.import_path.rpartition(".")[2]

    @cached_property
    def import_source(self) -> str:
        return f"from {self.module_name} import {self.class_name}"

    def require_declared_in_modules(self, known_module_names: frozenset[str]) -> None:
        """Refuse importing an advisor-internal or undeclared family into a target repository."""

        if self.module_name in known_module_names:
            return
        family_root = self.module_name.partition(".")[0]
        scanned_roots = frozenset(
            name.partition(".")[0] for name in known_module_names
        )
        if family_root not in scanned_roots:
            raise NeedsInput(
                f"Foreign family `{self.import_path}` is not declared in this repository",
                NeededInput.SOURCE_CHANGE,
            )


@dataclass(frozen=True)
class ForeignFamilyReference(ImportedClassReference):
    """A declared family named by its qualified import path."""

    @cached_property
    def family(self) -> type[ForeignFamily]:
        return getattr(import_module(self.module_name), self.class_name)

    @property
    def member_names(self) -> frozenset[str]:
        return self.family.member_names()


@dataclass(frozen=True)
class RewrittenLineFit:
    """Keeps a rewritten expression inside the repository's declared line length."""

    geometry: SourceTextGeometry
    line_length: int

    def fitted(self, candidate: str, start: int, end: int) -> str:
        """The candidate, black-formatted when it would overflow its line."""

        line_start = self.geometry.line_offsets[
            self.geometry.line_number_for_offset(start) - 1
        ]
        prefix = self.geometry.source[line_start:start]
        tail = self.geometry.source[end:].partition("\n")[0]
        if self.fits(prefix, candidate, tail):
            return candidate
        indentation = prefix[: len(prefix) - len(prefix.lstrip())]
        # The formatter budgets only the indentation; the rest of the prefix
        # (`for x in `) is charged to the line length instead.
        formatted = PythonExpressionSourceFormatter(
            self.line_length - (len(prefix) - len(indentation))
        ).replacement_source(
            ast.parse(candidate, mode="eval").body, line_prefix=indentation
        )
        return formatted if self.fits(prefix, formatted, tail) else candidate

    def fits(self, prefix: str, text: str, tail: str) -> bool:
        return all(
            len(line) <= self.line_length
            for line in f"{prefix}{text}{tail}".split("\n")
        )


@dataclass(frozen=True)
class SourceRewriteAuthority(ABC):
    """One module's tree, source geometry and line budget, for rewriting it."""

    parsed_module: ParsedModule
    geometry: SourceTextGeometry
    line_length: int

    @cached_property
    def fit(self) -> RewrittenLineFit:
        return RewrittenLineFit(self.geometry, self.line_length)

    @abstractmethod
    def replacements(self) -> tuple[SourceTextSpanReplacement, ...]:
        """Span replacements proving this authority's source rewrite."""

        raise NotImplementedError


@dataclass(frozen=True)
class FunctionRewriteAuthority(SourceRewriteAuthority):
    """A rewrite of one function of the module, located by its declaration."""

    declaration: ast.stmt
    rewrite_name: ClassVar[str]

    @cached_property
    def function(self) -> FunctionNode:
        """The function of the indexed module tree that the target node denotes."""

        position = (self.declaration.lineno, self.declaration.col_offset)
        matches = tuple(
            candidate
            for candidate in FunctionDefinition.within(
                ast.walk(self.parsed_module.module)
            )
            if (candidate.lineno, candidate.col_offset) == position
        )
        if len(matches) != 1:
            raise ValueError(
                f"{self.rewrite_name} requires a function declaration target"
            )
        return matches[0]


@dataclass(frozen=True)
class FilterSiteABC(ABC):
    """One loop or comprehension that keeps only instances of tested classes."""

    variable: str
    condition: ast.Call
    iterable: ast.expr

    @classmethod
    def in_scope(cls, root: ast.AST) -> tuple[Self, ...]:
        """Every site of this shape under `root`, nested scopes included."""
        sites: list[Self] = []
        for node in ast.walk(root):
            candidate = cls._candidate_from_node(node)
            if candidate is None:
                continue
            target, call, iterable, build = candidate
            if cls.tested_variable(call, target):
                sites.append(build(target.id, call, iterable))
        return tuple(sites)

    @classmethod
    @abstractmethod
    def _candidate_from_node(
        cls, node: ast.AST
    ) -> tuple[ast.Name, ast.Call, ast.expr, Callable[[str, ast.Call, ast.expr], Self]] | None:
        raise NotImplementedError

    def replacements(
        self, fit: RewrittenLineFit, family_name: str
    ) -> tuple[SourceTextSpanReplacement, ...]:
        """Wrap the iterable in `family.within` and delete the type test."""
        end_offset, extra = self._replacement_end_and_extra(fit)
        return (self.within_replacement(fit, family_name, end_offset), *extra)

    @abstractmethod
    def _replacement_end_and_extra(
        self, fit: RewrittenLineFit
    ) -> tuple[int, tuple[SourceTextSpanReplacement, ...]]:
        raise NotImplementedError

    @staticmethod
    def tested_variable(call: ast.expr, variable: ast.expr) -> bool:
        match (BuiltinCallName.isinstance_arguments(call), variable):
            case ((ast.Name(id=subject), _), ast.Name(id=name)):
                return subject == name
        return False

    def within_replacement(
        self, fit: RewrittenLineFit, family_name: str, end_offset: int
    ) -> SourceTextSpanReplacement:
        """Replace the iterable through `end_offset` by its family-filtered form."""

        start_offset, iterable_end = fit.geometry.required_node_offsets(self.iterable)
        candidate = (
            f"{family_name}.within({fit.geometry.source[start_offset:iterable_end]})"
        )
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start_offset,
            end_offset=end_offset,
            replacement_source=fit.fitted(candidate, start_offset, end_offset),
        )


@dataclass(frozen=True)
class ComprehensionFilterSite(FilterSiteABC):
    """`for V in ITER if isinstance(V, T)` as a comprehension's first condition."""

    @classmethod
    def _candidate_from_node(
        cls, node: ast.AST
    ) -> tuple[ast.Name, ast.Call, ast.expr, Callable[[str, ast.Call, ast.expr], Self]] | None:
        match node:
            case ast.comprehension(
                target=ast.Name() as target,
                iter=iterable,
                ifs=[ast.Call() as call, *_],
            ):
                return (target, call, iterable, cls)
        return None

    def _replacement_end_and_extra(
        self, fit: RewrittenLineFit
    ) -> tuple[int, tuple[SourceTextSpanReplacement, ...]]:
        geometry = fit.geometry
        condition_start, condition_end = geometry.required_node_offsets(self.condition)
        _, iterable_end = geometry.required_node_offsets(self.iterable)
        if (
            re.fullmatch(r"\s+if\s+", geometry.source[iterable_end:condition_start])
            is None
        ):
            raise ValueError("Comprehension filter layout is not a bare `if` clause")
        if geometry.span_contains_comment(SourceTextSpan(iterable_end, condition_end)):
            raise ValueError("Comprehension filter rewrite would discard a comment")
        return (condition_end, ())


@dataclass(frozen=True)
class ContinueFilterSite(FilterSiteABC):
    """`for V in ITER:` whose first statement is `if not isinstance(V, T): continue`."""

    statement: ast.If

    @classmethod
    def _candidate_from_node(
        cls, node: ast.AST
    ) -> tuple[ast.Name, ast.Call, ast.expr, Callable[[str, ast.Call, ast.expr], Self]] | None:
        match node:
            case ast.For(
                target=ast.Name() as target,
                iter=iterable,
                body=[
                    ast.If(
                        test=ast.UnaryOp(op=ast.Not(), operand=ast.Call() as call),
                        body=[ast.Continue()],
                        orelse=[],
                    ) as statement,
                    _,
                    *_,
                ],
            ):
                return (target, call, iterable, partial(cls, statement=statement))
        return None

    def _replacement_end_and_extra(
        self, fit: RewrittenLineFit
    ) -> tuple[int, tuple[SourceTextSpanReplacement, ...]]:
        geometry = fit.geometry
        statement_span = SourceTextSpan(
            *geometry.line_span_offsets(
                self.statement.lineno,
                self.statement.end_lineno or self.statement.lineno,
            )
        )
        if geometry.span_contains_comment(statement_span):
            raise ValueError("Loop filter rewrite would discard a comment")
        deleted = geometry.statement_deletion_span(
            SourceLineSpan(
                self.statement.lineno,
                self.statement.end_lineno or self.statement.lineno,
            )
        )
        start_offset, end_offset = geometry.line_span_offsets(
            deleted.start_line, deleted.end_line
        )
        _, iterable_end = geometry.required_node_offsets(self.iterable)
        return (
            iterable_end,
            (
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start_offset,
                    end_offset=end_offset,
                    replacement_source="",
                ),
            ),
        )


@dataclass(frozen=True)
class ForeignFamilyFilterAuthority(FunctionRewriteAuthority):
    """Every filter site of one function whose tested classes are a family's."""

    reference: ForeignFamilyReference
    accept_widening: bool
    rewrite_name = "Filter routing"

    @cached_property
    def resolver(self) -> TypeArgumentResolver:
        return TypeArgumentResolver(self.parsed_module)

    def replacements(self) -> tuple[SourceTextSpanReplacement, ...]:
        """Edits for every site testing exactly the family, or a part if accepted.

        A part-of-family site would widen its filter, so it stays untouched
        unless widening is accepted; when only such sites exist the first one
        is handed back, naming the classes the rewrite would add.
        """

        members = self.reference.member_names
        replacements: list[SourceTextSpanReplacement] = []
        refusals: list[ValueError] = []
        for shape in FilterSiteABC.__subclasses__():
            for site in shape.in_scope(self.function):
                tested = self.resolver.qualified_names_of_test(site.condition)
                if tested is None or not set(tested) <= members:
                    continue
                missing = members - set(tested)
                if missing and not self.accept_widening:
                    refusals.append(
                        handback(
                            self.parsed_module,
                            site.condition,
                            f"rewriting to {self.reference.class_name} would widen "
                            f"the filter to include {', '.join(sorted(missing))}; "
                            "set accept_widening to allow it",
                        )
                    )
                    continue
                replacements.extend(
                    site.replacements(self.fit, self.reference.class_name)
                )
        if not replacements:
            raise (
                refusals[0]
                if refusals
                else ValueError(
                    f"No filter site in {self.function.name!r} tests classes of "
                    f"{self.reference.import_path}"
                )
            )
        return tuple(sorted(replacements, key=lambda item: item.start_offset))


@cache
def _foreign_families_by_members(
    families: tuple[type[ForeignFamily], ...],
) -> dict[frozenset[str], type[ForeignFamily]]:
    return {family.member_names(): family for family in families}


_SKIP_SUBTREE_TYPES: frozenset[type[ast.AST]] = frozenset(
    (
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.Import,
        ast.ImportFrom,
        ast.alias,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.Global,
        ast.Nonlocal,
    )
)


class ForeignFamilyFilterModuleFamily(
    FocusedSiteModuleFamilyMixin, ShapeFamily[ForeignFamilySiteModule]
):
    """Filters testing exactly the members of a declared concrete family."""

    item_type = ForeignFamilySiteModule

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ForeignFamilySiteModule]:
        source = parsed_module.source
        if "isinstance" not in source or "for " not in source:
            return [
                ForeignFamilySiteModule(
                    module_name=parsed_module.module_name,
                    sites=(),
                )
            ]
        families_by_members = _foreign_families_by_members(
            ForeignFamily.concrete_families()
        )
        if not families_by_members:
            return [
                ForeignFamilySiteModule(
                    module_name=parsed_module.module_name,
                    sites=(),
                )
            ]
        candidates: list[tuple[ast.Call, ast.expr, tuple[FunctionNode, ...]]] = []
        enclosing: list[FunctionNode] = []
        skip_types = _SKIP_SUBTREE_TYPES
        iter_children = ast.iter_child_nodes

        def _walk(node: ast.AST) -> None:
            node_type = type(node)
            if node_type in skip_types:
                return
            if node_type is ast.FunctionDef or node_type is ast.AsyncFunctionDef:
                fn_node = node
                assert isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                enclosing.append(fn_node)
                for child in iter_children(fn_node):
                    _walk(child)
                enclosing.pop()
                return
            if node_type is ast.comprehension:
                match node:
                    case ast.comprehension(
                        target=ast.Name(id=target_name),
                        ifs=[ast.Call() as call, *_],
                    ):
                        match BuiltinCallName.isinstance_arguments(call):
                            case (
                                ast.Name(id=subject),
                                type_argument,
                            ) if subject == target_name:
                                candidates.append(
                                    (call, type_argument, tuple(reversed(enclosing)))
                                )
            elif node_type is ast.For:
                match node:
                    case ast.For(
                        target=ast.Name(id=target_name),
                        body=[
                            ast.If(
                                test=ast.UnaryOp(
                                    op=ast.Not(), operand=ast.Call() as call
                                ),
                                body=[ast.Continue()],
                                orelse=[],
                            ),
                            _,
                            *_,
                        ],
                    ):
                        match BuiltinCallName.isinstance_arguments(call):
                            case (
                                ast.Name(id=subject),
                                type_argument,
                            ) if subject == target_name:
                                candidates.append(
                                    (call, type_argument, tuple(reversed(enclosing)))
                                )
            for child in iter_children(node):
                _walk(child)

        _walk(parsed_module.module)
        if not candidates:
            return [
                ForeignFamilySiteModule(
                    module_name=parsed_module.module_name,
                    sites=(),
                )
            ]
        resolver = TypeArgumentResolver(parsed_module)
        matched_sites: list[tuple[ast.Call, str]] = []
        for call, type_argument, ancestors in candidates:
            tested = resolver.qualified_names(
                type_argument, resolver.scope_at(ancestors)
            )
            family = families_by_members.get(frozenset(tested or ()))
            if family is not None:
                matched_sites.append((call, family.import_path()))
        if not matched_sites:
            return [
                ForeignFamilySiteModule(
                    module_name=parsed_module.module_name,
                    sites=(),
                )
            ]
        index = parsed_module.syntax_index
        node_indices = {
            call: node_index
            for node_index, call in index.indexed_nodes_of_type(ast.Call)
        }
        shapes = [
            ForeignFamilySiteShape(
                file_path=parsed_module.file_path,
                lineno=call.lineno,
                symbol=index.lexical_symbol(node_indices[call]),
                family=family_path,
            )
            for call, family_path in matched_sites
        ]
        return [
            ForeignFamilySiteModule(
                module_name=parsed_module.module_name,
                sites=tuple(sorted(shapes, key=lambda shape: shape.lineno)),
            )
        ]
