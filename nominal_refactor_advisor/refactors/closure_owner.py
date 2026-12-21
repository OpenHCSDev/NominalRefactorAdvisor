"""Carve a function's nested closures into one declared owner class (IMPL-8).

Closures sharing an enclosing function's locals are a class nobody declared: the
locals they read are its fields, the ones they rebind through `nonlocal` its
attributes, and the closures its methods. The operation declares that class above
the enclosing declaration, turns each closure into a method, builds the owner
once where the enclosing function first uses a closure, and calls through it.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.foreign_family import (
    AnnotatedAssignment,
    ClassDefinition,
    Expression,
    FunctionDefinition,
    ImportFromStatement,
    NameExpression,
    NameRead,
    NestedScope,
    NonlocalStatement,
)
from nominal_refactor_advisor.lexical_scopes import FunctionBindingProjection, ScopeBindingProjection
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.function_operations import method_deletion_offsets
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_INDENT = "    "
_BLACK_LINE_LENGTH = 88
_CLASS_CELL_NAMES = frozenset({"super", "__class__"})
"""Names a closure reads through its enclosing class's cell, which a module-level owner has no access to."""


def _functions(body: Iterable[ast.AST]) -> Iterator[_Function]:
    return cast(Iterator[_Function], FunctionDefinition.within(body))


def _classes(body: Iterable[ast.AST]) -> Iterator[ast.ClassDef]:
    return cast(Iterator[ast.ClassDef], ClassDefinition.within(body))


def _expressions(slots: Iterable[ast.expr | None]) -> Iterator[ast.expr]:
    """The filled slots of optional expression fields (defaults, annotations)."""

    return cast(Iterator[ast.expr], Expression.within(slots))


@dataclass(frozen=True)
class _Reference:
    """One name resolving to a captured local, and whether a nested scope reaches it."""

    name: ast.Name
    nested: bool

    def before(self, mark: tuple[int, int]) -> bool:
        return (self.name.lineno, self.name.col_offset) < mark

    @property
    def binds(self) -> bool:
        return not any(NameRead.within((self.name.ctx,)))


@dataclass
class _CapturedReferences(ast.NodeVisitor):
    """Every `ast.Name` under the visited nodes that resolves to one of `captured`,
    following the scopes it passes through: a nested function, lambda, class or
    comprehension that binds the name hides it. A captured name bound any way
    other than by an `ast.Name` (an `except ... as`, an import, a nested `def`, a
    match capture, a walrus, a nested `nonlocal`) is a site no attribute
    rewrite can carry, and is kept in `unwritable` by line."""

    captured: frozenset[str]
    skipped: frozenset[ast.AST] = frozenset()
    found: list[_Reference] = field(default_factory=list)
    unwritable: list[tuple[int, str]] = field(default_factory=list)
    _hidden: list[frozenset[str]] = field(default_factory=list)

    def live(self, name: str) -> bool:
        return name in self.captured and not any(name in hidden for hidden in self._hidden)

    def _binds(self, line: int, *names: str | None) -> None:
        """Bindings no `ast.Name` carries; an empty optional AST name slot binds nothing."""

        self.unwritable.extend((line, name) for name in filter(None, names) if self.live(name))

    def visit_Name(self, node: ast.Name) -> None:
        if self.live(node.id):
            self.found.append(_Reference(node, bool(self._hidden)))

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._binds(node.lineno, node.target.id)
        self.visit(node.value)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._binds(node.lineno, node.name)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            self._binds(node.lineno, alias.asname or alias.name.split(".")[0])

    visit_ImportFrom = visit_Import

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self._binds(node.lineno, node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self._binds(node.lineno, node.name)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self._binds(node.lineno, node.rest)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: _Function) -> None:
        if node in self.skipped:
            return
        self._binds(node.lineno, node.name)
        for expression in _expressions((*node.decorator_list, *node.args.defaults, *node.args.kw_defaults)):
            self.visit(expression)
        self._scope(FunctionBindingProjection.from_function(node), node.body, node.lineno)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expression in _expressions((*node.args.defaults, *node.args.kw_defaults)):
            self.visit(expression)
        self._scope(FunctionBindingProjection.from_function(node), (node.body,), node.lineno)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._binds(node.lineno, node.name)
        for expression in (*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)):
            self.visit(expression)
        self._scope(ScopeBindingProjection.from_nodes(node.body, node=node), node.body, node.lineno)

    def _comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
        parts: tuple[ast.expr, ...],
    ) -> None:
        self.visit(node.generators[0].iter)
        self._hidden.append(FunctionBindingProjection.from_comprehension(node).local_names)
        for position, generator in enumerate(node.generators):
            if position:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        for part in parts:
            self.visit(part)
        self._hidden.pop()

    def visit_ListComp(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp) -> None:
        self._comprehension(node, (node.elt,))

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node, (node.key, node.value))

    def _scope(self, projection: ScopeBindingProjection, body: Iterable[ast.AST], line: int) -> None:
        for name in projection.nonlocal_names:
            self._binds(line, name)
        self._hidden.append(projection.local_names)
        for statement in body:
            self.visit(statement)
        self._hidden.pop()

    @classmethod
    def under(
        cls, nodes: Iterable[ast.AST], captured: frozenset[str], skipped: frozenset[ast.AST] = frozenset()
    ) -> _CapturedReferences:
        references = cls(captured, skipped)
        for node in nodes:
            references.visit(node)
        return references

    def own(self) -> Iterator[_Reference]:
        """The references in the visited scope itself, not in a scope nested in it."""

        return (reference for reference in self.found if not reference.nested)


@dataclass(frozen=True)
class _Closure:
    """One carved closure: its node, what it reads and rebinds of the enclosing scope."""

    node: _Function
    reads: frozenset[str]
    rebinds: frozenset[str]
    references: tuple[ast.Name, ...]

    name = AliasProperty[str]('node.name')

    @classmethod
    def of(cls, node: _Function, enclosing_locals: frozenset[str], where: str) -> _Closure:
        own = FunctionBindingProjection.from_function(node)
        if "self" in own.local_names:
            raise NeedsInput(f"{where}:{node.lineno} closure `{node.name}` binds `self` itself", NeededInput.SOURCE_CHANGE)
        outside = own.nonlocal_names - enclosing_locals
        if outside:
            raise NeedsInput(
                f"{where}:{node.lineno} closure `{node.name}` rebinds {sorted(outside)} of a scope above the method",
                NeededInput.SOURCE_CHANGE,
            )
        header = _CapturedReferences.under(
            _expressions((*node.decorator_list, *node.args.defaults, *node.args.kw_defaults)), enclosing_locals
        )
        for reference in header.found:
            raise NeedsInput(
                f"{where}:{reference.name.lineno} closure `{node.name}`'s decorator or default reads the local "
                f"`{reference.name.id}`, which a method's header cannot see",
                NeededInput.SOURCE_CHANGE,
            )
        captured = (enclosing_locals - own.local_names - own.global_names) | own.nonlocal_names
        references = _CapturedReferences.under(node.body, frozenset(captured | _CLASS_CELL_NAMES))
        for line, name in references.unwritable:
            raise NeedsInput(
                f"{where}:{line} closure `{node.name}` binds the enclosing local `{name}` "
                "in a way an attribute cannot (walrus, except-as, import, def, match capture or nested nonlocal)",
                NeededInput.SOURCE_CHANGE,
            )
        sites = tuple(reference.name for reference in references.found)
        for site in sites:
            if site.id in _CLASS_CELL_NAMES:
                raise NeedsInput(
                    f"{where}:{site.lineno} closure `{node.name}` uses `{site.id}`, which reads the enclosing class's cell",
                    NeededInput.SOURCE_CHANGE,
                )
        return cls(
            node=node,
            reads=frozenset(site.id for site in sites) - own.nonlocal_names,
            rebinds=frozenset(own.nonlocal_names),
            references=sites,
        )


class _Enclosure(ABC):
    """What holds the enclosing function: a class (it is a method) or the module."""

    @abstractmethod
    def top(self, enclosing: _Function) -> _Function | ast.ClassDef:
        """The module-level declaration the owner is declared above."""

    @abstractmethod
    def qualname(self, enclosing: _Function) -> str: ...

    def attribute(self, name: str) -> str:
        """The owner attribute standing for an enclosing local."""

        return name

    def annotation(self, name: str) -> str | None:
        """The annotation this enclosure gives the local `name`, when it knows one."""

        return None


@dataclass(frozen=True)
class _ClassEnclosure(_Enclosure):
    """A method: its `self` becomes an owner attribute named after the class."""

    node: ast.ClassDef

    def top(self, enclosing: _Function) -> ast.ClassDef:
        return self.node

    def qualname(self, enclosing: _Function) -> str:
        return f"{self.node.name}.{enclosing.name}"

    def attribute(self, name: str) -> str:
        return snake_case(self.node.name) if name == "self" else name

    def annotation(self, name: str) -> str | None:
        return self.node.name if name == "self" else None


@dataclass(frozen=True)
class _ModuleEnclosure(_Enclosure):
    """A module-level function."""

    def top(self, enclosing: _Function) -> _Function:
        return enclosing

    def qualname(self, enclosing: _Function) -> str:
        return enclosing.name


@dataclass(frozen=True)
class _Carve:
    """The proved plan: which enclosing locals become owner attributes, where the
    owner is built, and every site that reads through it."""

    source: str
    where: str
    enclosing: _Function
    enclosure: _Enclosure
    block: list[ast.stmt]
    closures: tuple[_Closure, ...]
    owner: str
    postponed_annotations: bool

    @property
    def owner_variable(self) -> str:
        return snake_case(self.owner)

    @property
    def closure_names(self) -> frozenset[str]:
        return frozenset(closure.name for closure in self.closures)

    def member(self, name: str) -> str:
        """The owner member standing for `name`: a closure's method drops the leading
        underscore that kept it local, since the enclosing function now calls it from outside."""

        if name in self.closure_names:
            return name.lstrip("_") or name
        return self.enclosure.attribute(name)

    @property
    def rebound(self) -> frozenset[str]:
        """The fields with a second writer, a closure or the enclosing function after the
        owner is built; both must then write the one attribute."""

        later = {
            reference.name.id
            for reference in self.references.own()
            if reference.binds and not reference.before(self.mark)
        }
        return frozenset().union(*(closure.rebinds for closure in self.closures)) | (later & frozenset(self.fields))

    @cached_property
    def first_use(self) -> ast.stmt:
        closure_nodes = {closure.node for closure in self.closures}
        return self._first_use([statement for statement in self.block if statement not in closure_nodes])

    @property
    def mark(self) -> tuple[int, int]:
        """Where the owner is built: references from here on go through it."""

        return (self.first_use.lineno, self.first_use.col_offset)

    @cached_property
    def references(self) -> _CapturedReferences:
        return _CapturedReferences.under(
            self.enclosing.body,
            frozenset(self.fields) | self.closure_names,
            frozenset(closure.node for closure in self.closures),
        )

    @property
    def fields(self) -> tuple[str, ...]:
        """The enclosing locals the closures read or rebind, in the order the enclosing function binds them."""

        wanted = frozenset().union(*(closure.reads | closure.rebinds for closure in self.closures)) - self.closure_names
        order = {name: position for position, name in enumerate(_binding_order(self.enclosing))}
        return tuple(sorted(wanted, key=lambda name: (order.get(name, len(order)), name)))

    def edits(self, file_path: str, rationale: str) -> NominalSourceEdit:
        geometry = SourceTextGeometry(self.source)
        self._prove()
        replacements = [
            *(method_deletion_offsets(geometry, closure.node) + ("",) for closure in self.closures),
            self._construction(geometry, self.first_use),
            *self._enclosing_reads(geometry),
            self._declaration(geometry),
        ]
        return geometry.nominal_edit(
            file_path=file_path,
            replacements=tuple(
                SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text)
                for start, end, text in sorted(replacements, key=lambda item: (item[0], item[1]))
            ),
            rationale=rationale,
        )

    def _first_use(self, body: list[ast.stmt]) -> ast.stmt:
        for statement in body:
            if _CapturedReferences.under((statement,), self.closure_names).found:
                return statement
        raise NeedsInput(
            f"{self.where}:{self.enclosing.lineno} `{self.enclosing.name}` never uses {sorted(self.closure_names)}",
            NeededInput.SOURCE_CHANGE,
        )

    def _prove(self) -> None:
        references, mark = self.references, self.mark
        attributes = [self.member(name) for name in (*self.fields, *sorted(self.closure_names))]
        if "self" in attributes or len(set(attributes)) != len(attributes):
            raise NeedsInput(
                f"{self.where}:{self.enclosing.lineno} the owner's attributes {attributes} collide",
                NeededInput.SOURCE_CHANGE,
            )
        bound_before = _parameter_names(self.enclosing) | {
            reference.name.id for reference in references.own() if reference.binds and reference.before(mark)
        }
        unbound = frozenset(self.fields) - bound_before
        if unbound:
            readers = "; ".join(
                f"`{closure.name}` reads {sorted(closure.reads & unbound)}"
                for closure in self.closures
                if closure.reads & unbound
            )
            raise NeedsInput(
                f"{self.where}:{mark[0]} the owner is built here, at the first use of a closure, but "
                f"`{self.enclosing.name}` binds {sorted(unbound)} later ({readers}); "
                "carve those closures as a separate owner, or bind the names first",
                NeededInput.SOURCE_CHANGE,
            )
        early = [reference.name for reference in references.own() if reference.before(mark) and reference.name.id in self.closure_names]
        refused: list[ValueError] = []
        for site in early:
            refused.append(
                NeedsInput(
                    f"{self.where}:{site.lineno} `{self.enclosing.name}` uses `{site.id}` before the owner is built",
                    NeededInput.SOURCE_CHANGE,
                )
            )
        for line, name in references.unwritable:
            if line < mark[0]:
                continue
            refused.append(
                NeedsInput(
                    f"{self.where}:{line} `{self.enclosing.name}` binds `{name}` after the owner is built, "
                    "in a way an attribute cannot",
                    NeededInput.SOURCE_CHANGE,
                )
            )
        through_owner = self.closure_names | self.rebound
        for reference in references.found:
            if reference.nested and reference.name.id in through_owner:
                refused.append(
                    NeedsInput(
                        f"{self.where}:{reference.name.lineno} a nested function outside --closures reads `{reference.name.id}`; "
                        "add it to --closures",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        NeedsInput.refuse_all(refused)

    def _construction(self, geometry: SourceTextGeometry, first_use: ast.stmt) -> tuple[int, int, str]:
        start = _line_start(self.source, geometry.required_node_offsets(first_use)[0])
        indent = self.source[start : start + first_use.col_offset]
        arguments = [f"{self.member(name)}={name}" for name in self.fields]
        return start, start, _bracketed(indent, f"{self.owner_variable} = {self.owner}(", arguments, ")")

    def _enclosing_reads(self, geometry: SourceTextGeometry) -> Iterator[tuple[int, int, str]]:
        through_owner = self.closure_names | self.rebound
        for reference in self.references.own():
            if reference.before(self.mark) or reference.name.id not in through_owner:
                continue
            start, end = geometry.required_node_offsets(reference.name)
            yield start, end, f"{self.owner_variable}.{self.member(reference.name.id)}"

    def _declaration(self, geometry: SourceTextGeometry) -> tuple[int, int, str]:
        top = self.enclosure.top(self.enclosing)
        first_line = statement_start_line(top)
        start = sum(len(line) for line in self.source.splitlines(keepends=True)[: first_line - 1])
        assignments = "".join(
            f"{_INDENT * 2}self.{self.member(name)} = {self.member(name)}\n"
            for name in self.fields
        )
        parameters = ["self", "*", *(self._annotated(name) for name in self.fields)]
        signature = _bracketed(_INDENT, "def __init__(", parameters, ") -> None:")
        initializer = f"{signature}{assignments}" if self.fields else ""
        methods = "\n".join(self._method(geometry, closure) for closure in self.closures)
        return (
            start,
            start,
            f"class {self.owner}:\n"
            f'{_INDENT}"""The closures of `{self.enclosure.qualname(self.enclosing)}`: what they read and '
            'rebind of it, as attributes."""\n\n'
            f"{initializer}\n{methods}\n\n",
        )

    def _annotated(self, name: str) -> str:
        attribute = self.member(name)
        known = self.enclosure.annotation(name) or _annotation_text(self.source, self.enclosing, name)
        return f"{attribute}: {self._evaluable(known)}" if known else attribute

    def _evaluable(self, annotation: str) -> str:
        """The annotation as the owner can state it: the owner is declared above the names it
        reads, so without postponed evaluation the annotation is quoted."""

        if self.postponed_annotations or annotation.startswith(("'", '"')):
            return annotation
        return repr(annotation) if '"' in annotation else f'"{annotation}"'

    def _method(self, geometry: SourceTextGeometry, closure: _Closure) -> str:
        node = closure.node
        start = _line_start(self.source, method_deletion_offsets(geometry, node)[0])
        end = geometry.required_node_offsets(node)[1]
        local: list[tuple[int, int, str]] = []
        for name in closure.references:
            name_start, name_end = geometry.required_node_offsets(name)
            local.append((name_start - start, name_end - start, f"self.{self.member(name.id)}"))
        for statement in _own_nonlocals(node):
            statement_start, statement_end = geometry.required_node_offsets(statement)
            local.append(
                (_line_start(self.source, statement_start) - start, _line_end(self.source, statement_end) - start, "")
            )
        header = re.search(rf"def\s+{re.escape(node.name)}\s*\(", self.source[start:end])
        if header is None:
            raise NeedsInput(f"{self.where}:{node.lineno} cannot locate `{node.name}`'s parameter list", NeededInput.SOURCE_CHANGE)
        local.append((header.end(), header.end(), "self, " if _parameter_names(node) else "self"))
        name_start = header.start() + header.group(0).index(node.name)
        local.append((name_start, name_start + len(node.name), self.member(node.name)))
        text = self.source[start:end]
        for local_start, local_end, replacement in sorted(local, key=lambda item: item[0], reverse=True):
            text = text[:local_start] + replacement + text[local_end:]
        return _reindented(text, node.col_offset, f"{self.where}:{node.lineno}")


def _bracketed(indent: str, opening: str, items: list[str], closing: str) -> str:
    """One line `opening items closing`, or one item per line when that runs past Black's width."""

    line = f"{indent}{opening}{', '.join(items)}{closing}\n"
    if len(line) <= _BLACK_LINE_LENGTH:
        return line
    listed = "".join(f"{indent}{_INDENT}{item},\n" for item in items)
    return f"{indent}{opening}\n{listed}{indent}{closing}\n"


def _line_start(source: str, offset: int) -> int:
    return source.rfind("\n", 0, offset) + 1


def _line_end(source: str, offset: int) -> int:
    """The offset just past the end of the line holding `offset`, its newline included."""

    return source.find("\n", offset) + 1 or len(source)


def _reindented(text: str, column: int, where: str) -> str:
    """The closure's lines moved from `column` to one indent level."""

    out = []
    for line in text.splitlines():
        if line[:column].strip():
            raise NeedsInput(
                f"{where} a line of the closure sits left of its `def` (a multi-line string); move it by hand",
                NeededInput.SOURCE_CHANGE,
            )
        out.append(f"{_INDENT}{line[column:]}".rstrip())
    return "\n".join(out) + "\n"


def _parameters(node: _Function) -> tuple[ast.arg, ...]:
    arguments = node.args
    variadic = (argument for argument in (arguments.vararg, arguments.kwarg) if argument)
    return (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *variadic)


def _parameter_names(node: _Function) -> frozenset[str]:
    return frozenset(argument.arg for argument in _parameters(node))


def _annotation_text(source: str, node: _Function, name: str) -> str | None:
    """The annotation the enclosing function gives `name`: its parameter's, or a top-level `name: T`."""

    declared = [argument.annotation for argument in _parameters(node) if argument.arg == name]
    declared += [
        statement.annotation
        for statement in AnnotatedAssignment.within(node.body)
        if any(target.id == name for target in NameExpression.within((statement.target,)))
    ]
    for annotation in _expressions(declared):
        return ast.get_source_segment(source, annotation) or ast.unparse(annotation)
    return None


def _binding_order(node: _Function) -> Iterator[str]:
    """The enclosing function's names in the order it first binds them: parameters, then its body."""

    yield from (argument.arg for argument in _parameters(node))
    locals_ = FunctionBindingProjection.from_function(node).local_names
    yield from (reference.name.id for reference in _CapturedReferences.under(node.body, locals_).own() if reference.binds)


def _own_definitions(node: ast.AST) -> Iterator[tuple[_Function, list[ast.stmt]]]:
    """The functions declared in `node`'s own scope, at any block depth, each with the block holding it."""

    for _field, value in ast.iter_fields(node):
        children = value if isinstance(value, list) else [value]
        for function in _functions(children):
            yield function, children
        for child in children:
            if isinstance(child, ast.AST) and not any(NestedScope.within((child,))):
                yield from _own_definitions(child)


def _own_nonlocals(node: _Function) -> Iterator[ast.Nonlocal]:
    """The `nonlocal` statements of the closure's own scope, not of a scope nested in it."""

    pending: list[ast.AST] = list(node.body)
    while pending:
        current = pending.pop()
        yield from cast(Iterator[ast.Nonlocal], NonlocalStatement.within((current,)))
        if not tuple(NestedScope.within((current,))):
            pending.extend(ast.iter_child_nodes(current))


@dataclass(frozen=True, kw_only=True)
class ClosureToOwnerOperation(RepositorySourceReprovedOperation):
    """Turn the named nested closures of `Class.method` (or a module function) into
    methods of a new class `owner`, declared above the enclosing declaration.

    Proved before writing: each closure is a `def` directly in the enclosing body,
    bound once; every enclosing local the closures read is bound before the first
    statement that uses a closure, where the owner is built, and none is rebound
    after it; locals a closure rebinds through `nonlocal` become attributes the
    enclosing function reads back through the owner; no nested function outside
    the set reads a closure or a rebound local; no closure header reads a local;
    no closure uses `super()` or `__class__`; and every binding of a captured name
    is one an attribute can carry. Without `from __future__ import annotations` the
    owner's annotations are quoted, since it is declared above the names they read."""

    closures: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    owner: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        qualname = self.target.qualname
        if qualname is None:
            raise NeedsInput("closure_to_owner needs a Class.method or function target", NeededInput.OPERATION)
        if not self.closures:
            raise NeedsInput("closure_to_owner needs at least one closure", NeededInput.OPERATION)
        source_path = self.required_source_path(snapshot, self.operation_key())
        module = snapshot.module_nodes_by_file_path[source_path]
        enclosure, enclosing = _enclosing(module, qualname, source_path)
        declared = {node.name for node in (*_functions(module.body), *_classes(module.body))}
        if self.owner in declared:
            raise NeedsInput(f"{source_path} already declares `{self.owner}`", NeededInput.OPERATION)
        enclosing_locals = FunctionBindingProjection.from_function(enclosing).local_names
        if snake_case(self.owner) in enclosing_locals:
            raise NeedsInput(
                f"{source_path}:{enclosing.lineno} `{qualname}` already binds `{snake_case(self.owner)}`",
                NeededInput.OPERATION,
            )
        declared_in = {function.name: (function, block) for function, block in _own_definitions(enclosing)}
        definitions = {name: function for name, (function, _block) in declared_in.items()}
        missing = [name for name in self.closures if name not in definitions]
        if missing:
            raise NeedsInput(
                f"{source_path}:{enclosing.lineno} `{qualname}` declares no closure {missing} in its own body",
                NeededInput.OPERATION,
            )
        closures = tuple(_Closure.of(definitions[name], enclosing_locals, source_path) for name in self.closures)
        blocks = {id(declared_in[name][1]) for name in self.closures}
        if len(blocks) != 1:
            raise NeedsInput(
                f"{source_path}:{enclosing.lineno} {list(self.closures)} are declared in different blocks of `{qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        closure_nodes: frozenset[ast.AST] = frozenset(closure.node for closure in closures)
        for reference in _CapturedReferences.under(enclosing.body, frozenset(self.closures), closure_nodes).own():
            if reference.binds:
                raise NeedsInput(
                    f"{source_path}:{reference.name.lineno} `{qualname}` rebinds the closure `{reference.name.id}`",
                    NeededInput.SOURCE_CHANGE,
                )
        postponed = any(
            statement.module == "__future__" and any(alias.name == "annotations" for alias in statement.names)
            for statement in ImportFromStatement.within(module.body)
        )
        carve = _Carve(
            source=snapshot.sources_by_file_path[source_path],
            where=source_path,
            enclosing=enclosing,
            enclosure=enclosure,
            block=declared_in[self.closures[0]][1],
            closures=closures,
            owner=self.owner,
            postponed_annotations=postponed,
        )
        return (carve.edits(source_path, self.rationale or f"Declare the class `{qualname}`'s closures share: `{self.owner}`."),)

    def factoring_follow_ups(
        self,
        *,
        net_loc_delta: int,
        classes_delta: int,
    ) -> tuple[str, ...]:
        """Frame owner extraction honestly as structural prep and point to downstream state/procedure factoring."""
        target_path = self.target.file_path
        leads: list[str] = []
        if net_loc_delta >= 0:
            leads.append(
                f"Relocation prep only (net_loc_delta={net_loc_delta:+d}, classes_delta={classes_delta:+d}): "
                f"`{self.owner}` materializes captured state for `{self.target.qualname}`; "
                "pair with shared state-bundle or procedure-hook factoring for net deletion."
            )
        leads.append(
            f"Inspect shared state bundles and parallel procedure hooks around `{self.owner}`: "
            f"`nra query parallel-paths --in {target_path}`"
        )
        leads.append(
            f"Inspect repeated member bundles to hoist or mix in with `{self.owner}`: "
            f"`nra query shared-members --in {target_path}`"
        )
        return tuple(leads)


def _enclosing(module: ast.Module, qualname: str, where: str) -> tuple[_Enclosure, _Function]:
    """The enclosure and function `Class.method` or `function` names at module level."""

    match qualname.split("."):
        case [class_name, method_name]:
            enclosing_class = next((node for node in _classes(module.body) if node.name == class_name), None)
            if enclosing_class is None:
                raise NeedsInput(f"{where} declares no class `{class_name}` at module level", NeededInput.OPERATION)
            enclosure: _Enclosure = _ClassEnclosure(enclosing_class)
            scope, name = enclosing_class.body, method_name
        case [function_name]:
            enclosure, scope, name = _ModuleEnclosure(), module.body, function_name
        case _:
            raise NeedsInput(f"closure_to_owner takes `Class.method` or `function`, not {qualname!r}", NeededInput.OPERATION)
    function = next((node for node in _functions(scope) if node.name == name), None)
    if function is None:
        raise NeedsInput(f"{where} declares no `{qualname}`", NeededInput.OPERATION)
    return enclosure, function
