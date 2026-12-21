"""Where a spelled declaration can be written as the reference it spells.

A quoted class name in a type position, or a module's dotted name given to an
importer, spells a declaration as text. Whether the position could hold the
reference instead depends on two facts this module owns: when the module binds
each name (and whether its annotations are evaluated lazily), and which Python
the project declares. The restated-identity detector, the codemods that write
the reference, and the codemods that emit annotations all ask here.
"""

from __future__ import annotations

import ast
import builtins
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from itertools import pairwise
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.lexical_bindings import (
    ImportAlias,
    ImportBoundNameProjection,
)
from nominal_refactor_advisor.lexical_scopes import ModuleNamespaceScope
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


@dataclass(frozen=True)
class DeclaredInterpreter:
    """The Python a project declares in its pyproject's `requires-python`."""

    lowest: tuple[int, int] | None

    LAZY_ANNOTATIONS = (3, 14)
    LOWER_BOUND = re.compile(r"(?:>=|==|~=)\s*(\d+)\.(\d+)")

    @property
    def lazy_annotations(self) -> bool:
        """Whether every interpreter the project allows evaluates annotations lazily."""

        return self.lowest is not None and self.lowest >= self.LAZY_ANNOTATIONS

    @classmethod
    def of(cls, source: Path) -> DeclaredInterpreter:
        return cls.declared_by(DeclaredRoot.nearest_pyproject(source))

    @classmethod
    @ScanCache.cached
    def declared_by(cls, pyproject: Path | None) -> DeclaredInterpreter:
        """Read once per scan: an edited `requires-python` is read by the next one."""

        if pyproject is None:
            return cls(None)
        declared = tomllib.loads(pyproject.read_text()).get("project", {})
        bounds = [
            (int(major), int(minor))
            for major, minor in cls.LOWER_BOUND.findall(
                declared.get("requires-python", "")
            )
        ]
        return cls(max(bounds) if bounds else None)


class ReferenceRewrite(StrEnum):
    """Where a spelled declaration can be rewritten as its reference.

    `ANY_INTERPRETER`: the reference resolves where it stands on every Python.
    `LAZY_INTERPRETER`: it resolves only where annotations are evaluated lazily.
    `NONE`: some name in it does not resolve there, or it nests another string.
    """

    ANY_INTERPRETER = "any interpreter"
    LAZY_INTERPRETER = "lazy interpreter"
    NONE = "none"

    def rewritable(self, interpreter: DeclaredInterpreter) -> bool:
        return self is ReferenceRewrite.ANY_INTERPRETER or (
            self is ReferenceRewrite.LAZY_INTERPRETER and interpreter.lazy_annotations
        )

    def rewrite(self, class_rw, identities, detail, file_path):
        if self is not ReferenceRewrite.NONE:
            return class_rw
        return ReferenceRewrite.ANY_INTERPRETER if identities.member_spelling_reference(detail, file_path) is not None else ReferenceRewrite.NONE


@dataclass(frozen=True)
class QuotedTypeName:
    """One string in a type position, and the names it refers to.

    `names` pairs each referred name with the module-level name it starts from
    (`"a.B"` refers to `B` from `a`); `annotation` says whether the position is
    an annotation, which a lazy interpreter or the future import never evaluates
    eagerly.
    """

    node: ast.Constant
    names: tuple[tuple[str, str], ...]
    annotation: bool

    @property
    def expression(self) -> ast.expr:
        return ast.parse(self.node.value, mode="eval").body


class ModuleReferenceScope:
    """What one module binds, when, and where it spells types as strings."""

    FUTURE = "__future__"
    LAZY_ANNOTATIONS = "annotations"
    TYPE_VARIABLE = "TypeVar"
    CAST = "cast"
    ANNOTATED = "Annotated"
    TYPE_METADATA = frozenset((ANNOTATED, "Literal"))
    OWN_PACKAGE = "__package__"

    def __init__(
        self,
        module: ast.Module,
        package: str = "",
        syntax_index: object | None = None,
    ) -> None:
        self.module = module
        self.package = package
        self._syntax_index = syntax_index

    @cached_property
    def lazy_annotations(self) -> bool:
        """Whether the module imports `annotations` from `__future__`."""

        return any(
            isinstance(statement, ast.ImportFrom)
            and statement.module == self.FUTURE
            and any(alias.name == self.LAZY_ANNOTATIONS for alias in statement.names)
            for statement in self.module.body
        )

    @cached_property
    def bound_after(self) -> dict[str, int]:
        """The line after which each module-level name is bound at run time.

        A class or function is bound when its statement ends, so a reference
        inside its own body still runs before the name exists. Names bound only
        under a condition (`if TYPE_CHECKING:`) are not bound here.
        """

        bound: dict[str, int] = {}
        for statement in self.module.body:
            match statement:
                case (
                    ast.ClassDef(name=name)
                    | ast.FunctionDef(name=name)
                    | ast.AsyncFunctionDef(name=name)
                ):
                    bound.setdefault(name, statement.end_lineno or statement.lineno)
                case ast.Import() | ast.ImportFrom():
                    for name in ImportBoundNameProjection(statement).names():
                        bound.setdefault(name, statement.lineno)
                case ast.Assign(targets=targets):
                    for target in targets:
                        if isinstance(target, ast.Name):
                            bound.setdefault(target.id, statement.lineno)
                case ast.AnnAssign(target=ast.Name(id=name), value=value) if (
                    value is not None
                ):
                    bound.setdefault(name, statement.lineno)
        return bound

    @cached_property
    def module_bound_names(self) -> frozenset[str]:
        """Every name bound anywhere in module scope, including conditional and TYPE_CHECKING blocks."""

        return ModuleNamespaceScope(self.module).declarations.local_names

    def is_bound_in_module(self, root: str) -> bool:
        """Whether `root` is bound anywhere in module scope or in Python builtins."""

        return root in self.module_bound_names or hasattr(builtins, root)

    def resolves_eagerly(self, root: str, line: int, annotation: bool) -> bool:
        """Whether the name resolves unquoted at this position on any interpreter.

        A future-import annotation is never evaluated eagerly, but still requires
        the root name to be bound somewhere in the module or builtins; any other
        position can name what the module has bound before it runs, or a builtin.
        """

        if annotation and self.lazy_annotations:
            return self.is_bound_in_module(root)
        bound = self.bound_after.get(root)
        if bound is not None:
            return bound < line
        return hasattr(builtins, root)

    def resolves(
        self, root: str, line: int, annotation: bool, interpreter: DeclaredInterpreter
    ) -> bool:
        """Whether the name resolves unquoted at this position on the declared interpreter."""

        if self.resolves_eagerly(root, line, annotation):
            return True
        return (
            annotation
            and self.is_bound_in_module(root)
            and ReferenceRewrite.LAZY_INTERPRETER.rewritable(interpreter)
        )

    def quoted_type_names(self) -> Iterator[QuotedTypeName]:
        for expression, annotation in self.type_expressions():
            if isinstance(expression, ast.Name):
                continue
            if isinstance(expression, ast.Constant):
                if isinstance(expression.value, str):
                    names = self.annotation_names(expression.value)
                    if names:
                        yield QuotedTypeName(expression, names, annotation)
                continue
            walked = tuple(ast.walk(expression))
            str_constants = [
                node
                for node in walked
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
            ]
            if not str_constants:
                continue
            metadata = {
                id(part)
                for node in walked
                if isinstance(node, ast.Subscript)
                and self.called(node.value) in self.TYPE_METADATA
                for part in self.metadata_parts(node)
            }
            for node in str_constants:
                if id(node) not in metadata:
                    names = self.annotation_names(node.value)
                    if names:
                        yield QuotedTypeName(node, names, annotation)

    def rewrite_of(self, quoted: QuotedTypeName) -> ReferenceRewrite:
        """Where the whole quoted string can be written as the expression it spells."""

        if any(
            isinstance(part, ast.Constant) and isinstance(part.value, str)
            for part in ast.walk(quoted.expression)
        ):
            return ReferenceRewrite.NONE
        if all(
            self.resolves_eagerly(root, quoted.node.lineno, quoted.annotation)
            for _name, root in quoted.names
        ):
            return ReferenceRewrite.ANY_INTERPRETER
        if quoted.annotation and all(
            self.is_bound_in_module(root) for _name, root in quoted.names
        ):
            return ReferenceRewrite.LAZY_INTERPRETER
        return ReferenceRewrite.NONE

    def unquotable(self, interpreter: DeclaredInterpreter) -> Iterator[QuotedTypeName]:
        """The quoted type strings that can be written as the expressions they spell."""

        for quoted in self.quoted_type_names():
            if self.rewrite_of(quoted).rewritable(interpreter):
                yield quoted

    def module_rewrite(self, spelled: SpelledModule) -> ReferenceRewrite:
        """Whether the spelled module can be written as a reference the file already has."""

        if self.module_reference(spelled) is not None:
            return ReferenceRewrite.ANY_INTERPRETER
        return ReferenceRewrite.NONE

    def module_reference(self, spelled: SpelledModule) -> str | None:
        """The expression that stands where the spelled module is, or None.

        A module the file imports eagerly is its import's reference. The file's
        own package, where the string itself is the value, is `__package__`:
        a module with a top-level relative import runs only as a submodule of
        its package, and the import system sets `__package__` to that package's
        name, so `__package__` is the string wherever the file does not
        rebind it.
        """

        return spelled.module_reference(self)

    _BOUND_NODE_TYPES = (
        ast.Import,
        ast.ImportFrom,
        ast.Name,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.arg,
    )
    _TYPE_EXPR_NODE_TYPES = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.AnnAssign,
        ast.ClassDef,
        ast.Call,
    )

    def _nodes_for(self, node_types: tuple[type[ast.AST], ...]) -> Iterator[ast.AST]:
        index = self._syntax_index
        if index is not None:
            nodes = index.depth_first_nodes  # type: ignore[attr-defined]
            by_type = index.node_indices_by_type  # type: ignore[attr-defined]
            for node_type in node_types:
                for node_index in by_type.get(node_type, ()):
                    yield nodes[node_index]
            return
        yield from ast.walk(self.module)

    @cached_property
    def runs_in_package(self) -> bool:
        """Whether the module imports relatively at top level and never rebinds `__package__`."""

        return any(
            isinstance(statement, ast.ImportFrom) and statement.level > 0
            for statement in self.module.body
        ) and not any(
            bound == self.OWN_PACKAGE
            for node in self._nodes_for(self._BOUND_NODE_TYPES)
            for bound in self.bound_names(node)
        )

    def type_expressions(self) -> Iterator[tuple[ast.expr, bool]]:
        """Each type position, and whether it is an annotation."""

        for node in self._nodes_for(self._TYPE_EXPR_NODE_TYPES):
            match node:
                case ast.FunctionDef(
                    args=arguments, returns=returns
                ) | ast.AsyncFunctionDef(args=arguments, returns=returns):
                    if returns is not None:
                        yield returns, True
                    for argument in (
                        *arguments.posonlyargs,
                        *arguments.args,
                        *arguments.kwonlyargs,
                        *filter(None, (arguments.vararg, arguments.kwarg)),
                    ):
                        for declared_annotation in declared_annotations(argument):
                            yield declared_annotation, True
                case ast.AnnAssign(annotation=annotation):
                    yield annotation, True
                case ast.ClassDef(bases=bases):
                    for base in bases:
                        yield base, False
                case ast.Call(func=callee, args=[first, *rest], keywords=keywords):
                    called = self.called(callee)
                    if called == self.TYPE_VARIABLE:
                        for bound in (*rest, *(keyword.value for keyword in keywords)):
                            yield bound, False
                    elif called == self.CAST:
                        yield first, False

    @staticmethod
    def called(node: ast.expr) -> str:
        match node:
            case ast.Name(id=name) | ast.Attribute(attr=name):
                return name
        return ""

    def metadata_parts(self, node: ast.Subscript) -> Iterator[ast.AST]:
        """`Literal[...]` is all values; `Annotated[T, ...]` is T and then metadata."""

        elements = (
            node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        )
        kept = 1 if self.called(node.value) == self.ANNOTATED else 0
        for element in elements[kept:]:
            yield from ast.walk(element)

    @staticmethod
    def annotation_names(literal: str) -> tuple[tuple[str, str], ...]:
        """The names a quoted annotation refers to, each with the module-level name it starts from."""

        try:
            parsed = ast.parse(literal, mode="eval")
        except SyntaxError:
            return ()
        found: dict[tuple[str, str], None] = {}
        inner = {
            id(node.value)
            for node in ast.walk(parsed)
            if isinstance(node, ast.Attribute)
        }
        for node in ast.walk(parsed):
            match node:
                case ast.Name(id=name) if id(node) not in inner:
                    found[(name, name)] = None
                case ast.Attribute(attr=name) if id(node) not in inner:
                    found[(name, ModuleReferenceScope.root_name(node))] = None
        return tuple(name for name in found if name[1])

    @staticmethod
    def root_name(node: ast.expr) -> str:
        """The name an attribute chain starts from, or empty if it starts elsewhere."""

        match node:
            case ast.Attribute(value=value):
                return ModuleReferenceScope.root_name(value)
            case ast.Name(id=name):
                return name
        return ""

    @cached_property
    def imported_modules(self) -> dict[str, str]:
        """Each module the module imports eagerly by `import`, and the expression that names it.

        `import a.b` makes `a` and `a.b` reachable as `a` and `a.b`; `import a.b as
        c` makes `a.b` reachable as `c`. A root name the module also binds any
        other way names something else somewhere, so it reaches nothing here.
        """

        reachable: dict[str, str] = {}
        bindings: dict[str, int] = {}
        for node in self._nodes_for(self._BOUND_NODE_TYPES):
            for bound in self.bound_names(node):
                bindings[bound] = bindings.get(bound, 0) + 1
        for statement in self.module.body:
            if not isinstance(statement, ast.Import):
                continue
            for alias in statement.names:
                reachable.update(ImportAlias.from_alias(alias).module_spellings)
        aliased = set(reachable.values()) - set(reachable)
        return {
            dotted: expression
            for dotted, expression in reachable.items()
            if bindings.get(expression.partition(".")[0], 0)
            == (1 if expression in aliased else 0)
        }

    @staticmethod
    def bound_names(node: ast.AST) -> Iterator[str]:
        match node:
            case ast.Import(names=aliases):
                for alias in aliases:
                    yield from (
                        spelling
                        for dotted, spelling in ImportAlias.from_alias(
                            alias
                        ).module_spellings
                        if spelling != dotted
                    )
            case ast.ImportFrom():
                yield from ImportBoundNameProjection(node).names()
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                yield name
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                yield name
            case ast.arg(arg=name):
                yield name


@dataclass(frozen=True)
class SpelledModule:
    """A module's dotted name given where a string selects a module.

    `replaced` is the expression the module reference would stand in for (the
    `import_module(...)` call, the `sys.modules[...]` read, or the literal
    itself), and `suffix` what follows the reference there (`.__name__` after
    `-m`); `replaced` is None where no reference has the same meaning
    (`find_spec`, `__import__`, a membership test, a `sys.modules` method).
    """

    literal: ast.Constant
    replaced: ast.expr | None
    suffix: str = ""

    name = AliasProperty[str]('literal.value')

    def module_reference(self, owner):
        """The expression that stands where the spelled module is, or None.

    A module the file imports eagerly is its import's reference. The file's
    own package, where the string itself is the value, is `__package__`:
    a module with a top-level relative import runs only as a submodule of
    its package, and the import system sets `__package__` to that package's
    name, so `__package__` is the string wherever the file does not
    rebind it."""
        if self.replaced is None:
            return None
        if self.name in owner.imported_modules:
            return f'{owner.imported_modules[self.name]}{self.suffix}'
        if self.replaced is self.literal and owner.package and (self.name == owner.package) and owner.runs_in_package:
            return owner.OWN_PACKAGE
        return None


class SpelledModules:
    """Where one module spells another module's dotted name."""

    DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
    RETURNS_MODULE = "import_module"
    TAKES_MODULE = "files"
    SELECTS_ONLY = frozenset(("__import__",))
    MODULE_TABLE = "sys.modules"
    MODULE_TABLE_METHODS = frozenset(("get", "pop", "setdefault"))
    RUN_MODULE = "-m"
    NAME_OF_MODULE = ".__name__"

    _NODE_TYPES = (ast.Call, ast.Subscript, ast.Compare, ast.Tuple, ast.List)

    def __init__(self, module: ast.Module, syntax_index: object | None = None) -> None:
        self.module = module
        self._syntax_index = syntax_index

    @staticmethod
    def _is_module_table(node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "modules"
            and isinstance(node.value, ast.Name)
            and node.value.id == "sys"
        )

    def __iter__(self) -> Iterator[SpelledModule]:
        index = self._syntax_index
        if index is not None:
            depth_nodes = index.depth_first_nodes  # type: ignore[attr-defined]
            by_type = index.node_indices_by_type  # type: ignore[attr-defined]
            nodes: Iterator[ast.AST] = (
                depth_nodes[node_index]
                for node_type in self._NODE_TYPES
                for node_index in by_type.get(node_type, ())
            )
        else:
            nodes = ast.walk(self.module)
        for node in nodes:
            for spelled in self.at(node):
                if isinstance(spelled.literal.value, str) and self.DOTTED.fullmatch(
                    spelled.literal.value
                ):
                    yield spelled

    def at(self, node: ast.AST) -> Iterator[SpelledModule]:
        match node:
            case ast.Call(
                func=callee, args=[ast.Constant(value=str()) as literal], keywords=[]
            ) if (ModuleReferenceScope.called(callee) == self.RETURNS_MODULE):
                yield SpelledModule(literal, node)
            case ast.Call(
                func=callee, args=[ast.Constant(value=str()) as literal, *_]
            ) if (ModuleReferenceScope.called(callee) == self.TAKES_MODULE):
                yield SpelledModule(literal, literal)
            case ast.Call(
                func=callee, args=[ast.Constant(value=str()) as literal, *_]
            ) if ModuleReferenceScope.called(callee) in (
                self.SELECTS_ONLY | {self.RETURNS_MODULE}
            ):
                yield SpelledModule(literal, None)
            case ast.Call(
                func=ast.Attribute(value=table, attr=method),
                args=[ast.Constant(value=str()) as literal, *_],
            ) if (
                method in self.MODULE_TABLE_METHODS
                and self._is_module_table(table)
            ):
                yield SpelledModule(literal, None)
            case ast.Subscript(
                value=table, slice=ast.Constant(value=str()) as literal, ctx=context
            ) if self._is_module_table(table):
                yield SpelledModule(
                    literal, node if isinstance(context, ast.Load) else None
                )
            case ast.Compare(
                left=ast.Constant(value=str()) as literal, comparators=comparators
            ) if any(self._is_module_table(comp) for comp in comparators):
                yield SpelledModule(literal, None)
            case ast.Tuple(elts=elements) | ast.List(elts=elements):
                for option, argument in pairwise(elements):
                    if (
                        isinstance(option, ast.Constant)
                        and option.value == self.RUN_MODULE
                        and isinstance(argument, ast.Constant)
                    ):
                        yield SpelledModule(argument, argument, self.NAME_OF_MODULE)
