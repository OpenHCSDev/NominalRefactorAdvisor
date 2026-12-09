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
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.lexical_scopes import FunctionBindingProjection, ScopeBindingProjection
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.function_operations import method_deletion_offsets

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_INDENT = "    "


@dataclass
class _CapturedReferences(ast.NodeVisitor):
    """Every `ast.Name` under the visited nodes that resolves to one of `captured`,
    following the scopes it passes through: a nested function, lambda, class or
    comprehension that binds the name hides it. A captured name bound any way
    other than by an `ast.Name` (an `except ... as`, an import, a nested `def`, a
    match capture, a walrus, a nested `nonlocal`) is a site no attribute
    rewrite can carry, and is kept in `unwritable`."""

    captured: frozenset[str]
    found: list[tuple[ast.Name, bool]] = field(default_factory=list)
    unwritable: list[tuple[ast.AST, str]] = field(default_factory=list)
    _hidden: list[frozenset[str]] = field(default_factory=list)

    def live(self, name: str) -> bool:
        return name in self.captured and not any(name in hidden for hidden in self._hidden)

    @property
    def nested(self) -> bool:
        return bool(self._hidden)

    def visit_Name(self, node: ast.Name) -> None:
        if self.live(node.id):
            self.found.append((node, self.nested))

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        if self.live(node.target.id):
            self.unwritable.append((node, node.target.id))
        self.visit(node.value)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None and self.live(node.name):
            self.unwritable.append((node, node.name))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            if self.live(bound):
                self.unwritable.append((node, bound))

    visit_ImportFrom = visit_Import

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name is not None and self.live(node.name):
            self.unwritable.append((node, node.name))
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        if node.name is not None and self.live(node.name):
            self.unwritable.append((node, node.name))

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest is not None and self.live(node.rest):
            self.unwritable.append((node, node.rest))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: _Function) -> None:
        if self.live(node.name):
            self.unwritable.append((node, node.name))
        for expression in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        self._scope(FunctionBindingProjection.from_function(node), node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expression in (*node.args.defaults, *node.args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        self._scope(FunctionBindingProjection.from_function(node), (node.body,))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.live(node.name):
            self.unwritable.append((node, node.name))
        for expression in (*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)):
            self.visit(expression)
        self._scope(ScopeBindingProjection.from_nodes(node.body, node=node), node.body)

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        self.visit(node.generators[0].iter)
        projection = FunctionBindingProjection.from_comprehension(node)
        self._hidden.append(projection.local_names)
        for position, generator in enumerate(node.generators):
            if position:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        parts = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
        for part in parts:
            self.visit(part)
        self._hidden.pop()

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    def _scope(self, projection: ScopeBindingProjection, body: Iterable[ast.AST]) -> None:
        for name in projection.nonlocal_names:
            if self.live(name):
                self.unwritable.append((projection.node, name))
        self._hidden.append(projection.local_names)
        for statement in body:
            self.visit(statement)
        self._hidden.pop()

    @classmethod
    def under(cls, nodes: Iterable[ast.AST], captured: frozenset[str]) -> _CapturedReferences:
        references = cls(captured)
        for node in nodes:
            references.visit(node)
        return references


@dataclass(frozen=True)
class _Closure:
    """One carved closure: its node, what it reads and rebinds of the enclosing scope."""

    node: _Function
    reads: frozenset[str]
    rebinds: frozenset[str]
    references: tuple[ast.Name, ...]

    @property
    def name(self) -> str:
        return self.node.name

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
            (*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)),
            enclosing_locals,
        )
        if header.found:
            name = header.found[0][0]
            raise NeedsInput(
                f"{where}:{name.lineno} closure `{node.name}`'s decorator or default reads the local `{name.id}`, "
                "which a method's header cannot see",
                NeededInput.SOURCE_CHANGE,
            )
        captured = (enclosing_locals - own.local_names - own.global_names) | own.nonlocal_names
        references = _CapturedReferences.under(node.body, frozenset(captured | {"super", "__class__"}))
        for blocked, name in references.unwritable:
            raise NeedsInput(
                f"{where}:{blocked.lineno} closure `{node.name}` binds the enclosing local `{name}` "
                "in a way an attribute cannot (walrus, except-as, import, def, match capture or nested nonlocal)",
                NeededInput.SOURCE_CHANGE,
            )
        zero_argument = [name for name, _nested in references.found if name.id in {"super", "__class__"}]
        if zero_argument:
            raise NeedsInput(
                f"{where}:{zero_argument[0].lineno} closure `{node.name}` uses `{zero_argument[0].id}`, "
                "which reads the enclosing class's cell",
                NeededInput.SOURCE_CHANGE,
            )
        return cls(
            node=node,
            reads=frozenset(name.id for name, _nested in references.found) - own.nonlocal_names,
            rebinds=frozenset(own.nonlocal_names),
            references=tuple(name for name, _nested in references.found),
        )


@dataclass(frozen=True)
class _Carve:
    """The proved plan: which enclosing locals become owner attributes, where the
    owner is built, and every site that reads through it."""

    source: str
    where: str
    enclosing: _Function
    enclosing_class: ast.ClassDef | None
    closures: tuple[_Closure, ...]
    owner: str
    postponed_annotations: bool

    @property
    def owner_variable(self) -> str:
        return snake_case(self.owner)

    @property
    def closure_names(self) -> frozenset[str]:
        return frozenset(closure.name for closure in self.closures)

    @property
    def rebound(self) -> frozenset[str]:
        return frozenset().union(*(closure.rebinds for closure in self.closures))

    @property
    def fields(self) -> tuple[str, ...]:
        """The enclosing locals the closures read or rebind, in the order the enclosing function binds them."""

        wanted = frozenset().union(*(closure.reads | closure.rebinds for closure in self.closures)) - self.closure_names
        order = {name: position for position, name in enumerate(_binding_order(self.enclosing))}
        return tuple(sorted(wanted, key=lambda name: (order.get(name, len(order)), name)))

    def attribute(self, name: str) -> str:
        """The owner attribute standing for an enclosing local: the enclosing `self` becomes its class's name."""

        if name == "self" and self.enclosing_class is not None:
            return snake_case(self.enclosing_class.name)
        return name

    def edits(self, file_path: str, rationale: str) -> NominalSourceEdit:
        geometry = SourceTextGeometry(self.source)
        body = [statement for statement in self.enclosing.body if not self._is_closure(statement)]
        first_use = self._first_use(body)
        before, after = body[: body.index(first_use)], body[body.index(first_use) :]
        self._prove(before, after)
        replacements = [
            *(method_deletion_offsets(geometry, closure.node) + ("",) for closure in self.closures),
            self._construction(geometry, first_use),
            *self._enclosing_reads(geometry, after),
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

    def _is_closure(self, statement: ast.stmt) -> bool:
        return isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name in self.closure_names

    def _first_use(self, body: list[ast.stmt]) -> ast.stmt:
        for statement in body:
            if _CapturedReferences.under((statement,), self.closure_names).found:
                return statement
        raise NeedsInput(
            f"{self.where}:{self.enclosing.lineno} `{self.enclosing.name}` never uses {sorted(self.closure_names)}",
            NeededInput.SOURCE_CHANGE,
        )

    def _prove(self, before: list[ast.stmt], after: list[ast.stmt]) -> None:
        attributes = [self.attribute(name) for name in self.fields]
        if "self" in attributes or len(set(attributes)) != len(attributes):
            raise NeedsInput(
                f"{self.where}:{self.enclosing.lineno} the owner's attributes {attributes} collide",
                NeededInput.SOURCE_CHANGE,
            )
        parameters = _parameter_names(self.enclosing)
        bound_before = parameters | {
            name.id
            for name, nested in _CapturedReferences.under(before, frozenset(self.fields)).found
            if not nested and isinstance(name.ctx, ast.Store)
        }
        unbound = [name for name in self.fields if name not in bound_before]
        if unbound:
            raise NeedsInput(
                f"{self.where}:{after[0].lineno} the closures read {unbound}, which "
                f"`{self.enclosing.name}` has not bound where the owner is built",
                NeededInput.SOURCE_CHANGE,
            )
        later = _CapturedReferences.under(after, frozenset(self.fields) | self.closure_names)
        for blocked, name in later.unwritable:
            raise NeedsInput(
                f"{self.where}:{blocked.lineno} `{self.enclosing.name}` binds `{name}` after the owner is built, "
                "in a way an attribute cannot",
                NeededInput.SOURCE_CHANGE,
            )
        for name, nested in later.found:
            if nested and (name.id in self.closure_names or name.id in self.rebound):
                raise NeedsInput(
                    f"{self.where}:{name.lineno} a nested function outside --closures reads `{name.id}`; "
                    "add it to --closures",
                    NeededInput.SOURCE_CHANGE,
                )
            if not nested and name.id not in self.rebound and name.id in self.fields and not isinstance(name.ctx, ast.Load):
                raise NeedsInput(
                    f"{self.where}:{name.lineno} `{self.enclosing.name}` rebinds `{name.id}` after the owner is built, "
                    "so the closures would read a stale copy",
                    NeededInput.SOURCE_CHANGE,
                )

    def _construction(self, geometry: SourceTextGeometry, first_use: ast.stmt) -> tuple[int, int, str]:
        start = _line_start(self.source, geometry.required_node_offsets(first_use)[0])
        indent = self.source[start : start + first_use.col_offset]
        arguments = ", ".join(f"{self.attribute(name)}={name}" for name in self.fields)
        return start, start, f"{indent}{self.owner_variable} = {self.owner}({arguments})\n"

    def _enclosing_reads(self, geometry: SourceTextGeometry, after: list[ast.stmt]) -> Iterator[tuple[int, int, str]]:
        for name, nested in _CapturedReferences.under(after, self.closure_names | self.rebound).found:
            if not nested:
                start, end = geometry.required_node_offsets(name)
                yield start, end, f"{self.owner_variable}.{self.attribute(name.id)}"

    def _declaration(self, geometry: SourceTextGeometry) -> tuple[int, int, str]:
        top = self.enclosing_class or self.enclosing
        first_line = min((decorator.lineno for decorator in top.decorator_list), default=top.lineno)
        start = sum(len(line) for line in self.source.splitlines(keepends=True)[: first_line - 1])
        qualname = f"{self.enclosing_class.name}.{self.enclosing.name}" if self.enclosing_class else self.enclosing.name
        parameters = ", ".join(self._annotated(name) for name in self.fields)
        assignments = "".join(f"{_INDENT * 2}self.{self.attribute(name)} = {self.attribute(name)}\n" for name in self.fields)
        initializer = f"{_INDENT}def __init__(self, *, {parameters}) -> None:\n{assignments}" if self.fields else ""
        methods = "\n".join(self._method(geometry, closure) for closure in self.closures)
        return (
            start,
            start,
            f"class {self.owner}:\n"
            f'{_INDENT}"""The closures of `{qualname}`: what they read and rebind of it, as attributes."""\n\n'
            f"{initializer}\n{methods}\n\n",
        )

    def _annotated(self, name: str) -> str:
        attribute = self.attribute(name)
        if name == "self" and self.enclosing_class is not None:
            return f"{attribute}: {self._evaluable(self.enclosing_class.name)}"
        annotation = _annotation(self.enclosing, name)
        if annotation is None:
            return attribute
        return f"{attribute}: {self._evaluable(ast.get_source_segment(self.source, annotation) or ast.unparse(annotation))}"

    def _evaluable(self, annotation: str) -> str:
        """The annotation as the owner can state it: the owner is declared above the names it
        reads, so without postponed evaluation the annotation is quoted."""

        if self.postponed_annotations or annotation.startswith(("'", '"')):
            return annotation
        return repr(annotation) if '"' in annotation else f'"{annotation}"'

    def _method(self, geometry: SourceTextGeometry, closure: _Closure) -> str:
        node = closure.node
        start = _line_start(self.source, geometry.required_node_offsets(node.decorator_list[0] if node.decorator_list else node)[0])
        end = geometry.required_node_offsets(node)[1]
        local: list[tuple[int, int, str]] = []
        for name in closure.references:
            name_start, name_end = geometry.required_node_offsets(name)
            local.append((name_start - start, name_end - start, f"self.{self.attribute(name.id)}"))
        for statement in _own_nonlocals(node):
            statement_start = _line_start(self.source, geometry.required_node_offsets(statement)[0])
            statement_end = geometry.required_node_offsets(statement)[1]
            if self.source[statement_end : statement_end + 1] == "\n":
                statement_end += 1
            local.append((statement_start - start, statement_end - start, ""))
        header = re.search(rf"def\s+{re.escape(node.name)}\s*\(", self.source[start:end])
        if header is None:
            raise NeedsInput(f"{self.where}:{node.lineno} cannot locate `{node.name}`'s parameter list", NeededInput.SOURCE_CHANGE)
        has_parameters = bool(_parameter_names(node))
        local.append((header.end(), header.end(), "self, " if has_parameters else "self"))
        text = self.source[start:end]
        for local_start, local_end, replacement in sorted(local, key=lambda item: item[0], reverse=True):
            text = text[:local_start] + replacement + text[local_end:]
        return _reindented(text, node.col_offset, f"{self.where}:{node.lineno}")


def _line_start(source: str, offset: int) -> int:
    return source.rfind("\n", 0, offset) + 1


def _reindented(text: str, column: int, where: str) -> str:
    """The closure's lines moved from `column` to one indent level."""

    lines = text.splitlines(keepends=True)
    out = []
    for line in lines:
        if not line.strip():
            out.append(line if line.endswith("\n") else line + "\n")
            continue
        if line[:column].strip():
            raise NeedsInput(
                f"{where} a line of the closure sits left of its `def` (a multi-line string); move it by hand",
                NeededInput.SOURCE_CHANGE,
            )
        out.append(_INDENT + line[column:])
    text = "".join(out)
    return text if text.endswith("\n") else text + "\n"


def _parameter_names(node: _Function) -> frozenset[str]:
    arguments = node.args
    named = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    named += [argument for argument in (arguments.vararg, arguments.kwarg) if argument is not None]
    return frozenset(argument.arg for argument in named)


def _annotation(node: _Function, name: str) -> ast.expr | None:
    arguments = node.args
    for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
        if argument.arg == name and argument.annotation is not None:
            return argument.annotation
    for statement in node.body:
        match statement:
            case ast.AnnAssign(target=ast.Name(id=target), annotation=annotation) if target == name:
                return annotation
    return None


def _binding_order(node: _Function) -> Iterator[str]:
    """The enclosing function's names in the order it first binds them: parameters, then its body."""

    yield from (argument.arg for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs))
    for name, nested in _CapturedReferences.under(node.body, FunctionBindingProjection.from_function(node).local_names).found:
        if not nested and isinstance(name.ctx, ast.Store):
            yield name.id


def _own_nonlocals(node: _Function) -> Iterator[ast.Nonlocal]:
    """The `nonlocal` statements of the closure's own scope, not of a scope nested in it."""

    pending: list[ast.AST] = list(node.body)
    while pending:
        current = pending.pop()
        if isinstance(current, ast.Nonlocal):
            yield current
            continue
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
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
    is one an attribute can carry."""

    closures: tuple[str, ...]
    owner: str

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        qualname = self.target.qualname
        if qualname is None:
            raise NeedsInput("closure_to_owner needs a Class.method or function target", NeededInput.OPERATION)
        if not self.closures:
            raise NeedsInput("closure_to_owner needs at least one closure", NeededInput.OPERATION)
        source_path = self.required_source_path(snapshot, self.operation_key())
        source = snapshot.sources_by_file_path[source_path]
        module = snapshot.module_nodes_by_file_path[source_path]
        enclosing_class, enclosing = _enclosing(module, qualname, source_path)
        if self.owner in {node.name for node in module.body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}:
            raise NeedsInput(f"{source_path} already declares `{self.owner}`", NeededInput.OPERATION)
        enclosing_locals = FunctionBindingProjection.from_function(enclosing).local_names
        if snake_case(self.owner) in enclosing_locals:
            raise NeedsInput(
                f"{source_path}:{enclosing.lineno} `{qualname}` already binds `{snake_case(self.owner)}`",
                NeededInput.OPERATION,
            )
        definitions = {
            statement.name: statement
            for statement in enclosing.body
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        closures = []
        for name in self.closures:
            node = definitions.get(name)
            if node is None:
                raise NeedsInput(
                    f"{source_path}:{enclosing.lineno} `{qualname}` declares no closure `{name}` in its own body",
                    NeededInput.OPERATION,
                )
            closures.append(_Closure.of(node, enclosing_locals, source_path))
        rebinding = [
            name
            for name, nested in _CapturedReferences.under(enclosing.body, frozenset(self.closures)).found
            if not nested and not isinstance(name.ctx, ast.Load)
        ]
        if rebinding:
            raise NeedsInput(
                f"{source_path}:{rebinding[0].lineno} `{qualname}` rebinds the closure `{rebinding[0].id}`",
                NeededInput.SOURCE_CHANGE,
            )
        carve = _Carve(
            source=source,
            where=source_path,
            enclosing=enclosing,
            enclosing_class=enclosing_class,
            closures=tuple(closures),
            owner=self.owner,
            postponed_annotations=any(
                isinstance(statement, ast.ImportFrom)
                and statement.module == "__future__"
                and any(alias.name == "annotations" for alias in statement.names)
                for statement in module.body
            ),
        )
        return (
            carve.edits(
                source_path,
                self.rationale or f"Declare the class `{qualname}`'s closures share: `{self.owner}`.",
            ),
        )


def _enclosing(module: ast.Module, qualname: str, where: str) -> tuple[ast.ClassDef | None, _Function]:
    parts = qualname.split(".")
    if len(parts) > 2:
        raise NeedsInput(f"closure_to_owner takes `Class.method` or `function`, not {qualname!r}", NeededInput.OPERATION)
    scope: list[ast.stmt] = module.body
    enclosing_class: ast.ClassDef | None = None
    if len(parts) == 2:
        enclosing_class = next((node for node in scope if isinstance(node, ast.ClassDef) and node.name == parts[0]), None)
        if enclosing_class is None:
            raise NeedsInput(f"{where} declares no class `{parts[0]}` at module level", NeededInput.OPERATION)
        scope = enclosing_class.body
    function = next(
        (node for node in scope if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == parts[-1]),
        None,
    )
    if function is None:
        raise NeedsInput(f"{where} declares no `{qualname}`", NeededInput.OPERATION)
    return enclosing_class, function
