"""Declared identities and the strings that spell them again.

A class, a module and a family member each have one declared identity: the
class statement, the module file, and the class keyword or class constant whose
string is distinct across the member's siblings. A string literal equal to one
of them, in a position where the program uses it to pick, compare, import or
type something, is a second copy of that identity.

`DeclaredIdentityFamily` collects what each module declares; `IdentitySpellingFamily`
collects the literals in identity positions. Which literal spells which
identity is a scan-wide join (`DeclaredIdentities`), because the declaration and
the spelling sit in different modules.
"""

from __future__ import annotations

import ast
import builtins
import enum
import sys
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import singledispatch, cached_property
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.builtin_calls import BuiltinCall
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.lexical_bindings import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ImportBoundNameProjection,
)
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    LoadContextProbe,
    ShallowAstNodeProbe,
    StatementValues,
)
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.ast_tools import (
    ModuleSyntaxIndex,
    ParsedModule,
    ParsedModuleFact,
)
from nominal_refactor_advisor.class_index import module_import_aliases
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_root import DeclaredRoot, DerivedSpelling
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.annotation_semantics import TypeQualifier
from nominal_refactor_advisor.quoted_reference import (
    DeclaredInterpreter,
    ModuleReferenceScope,
    ReferenceRewrite,
    SpelledModules,
)
from nominal_refactor_advisor.observation_families import ShapeFamily
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_location import SourceLocation


@dataclass(frozen=True, slots=True)
class DeclaredClass:
    """One class statement: its name, bases, and the strings it declares about itself.

    `keywords` are the class keywords whose value is a string
    (`class A(Base, declared_name="a")`), and `consumed_keywords` the keywords its
    own `__init_subclass__` accepts: declaration options the class machinery
    consumes. `slots` are class-level names annotated `ClassVar[...]` with no
    value: a spelling every subclass declares. `constants` are class-level string
    constants (`kind = "a"`);
    `instance_attributes` are the names it declares as per-object state (an
    annotated field that is not a ClassVar, or `self.name = ...` in a method);
    `lookups` are its classmethods that return a member class of the family for
    an argument, and `enumerators` those that return a collection of them;
    `unnamed_keywords` are the class keywords it passes `None`
    (`declared_name=None`). `defines` are the names its body binds with a `def` or an
    assignment to a bare name: the methods it overrides.

    What decides whether the class object's `__name__` is the statement's name:
    `top_level` (a module-level statement, so `module.Name` is its qualified
    name), `decorators` and `origins` (its bases and metaclass), each as the
    qualified name it resolves to in its module, or empty when it resolves to
    nothing the module binds, and `writes_name`, whether anything inside the
    class stores a `__name__` (a body binding, a metaclass or subclass hook
    renaming the classes it makes).
    """

    name: str
    line: int
    base_names: tuple[str, ...]
    keywords: tuple[tuple[str, str], ...]
    consumed_keywords: tuple[str, ...]
    slots: tuple[str, ...]
    constants: tuple[tuple[str, str], ...]
    instance_attributes: tuple[str, ...]
    lookups: tuple[str, ...]
    defines: tuple[str, ...] = ()
    unnamed_keywords: tuple[str, ...] = ()
    enumerators: tuple[str, ...] = ()
    top_level: bool = False
    decorators: tuple[str, ...] = ()
    origins: tuple[str, ...] = ()
    writes_name: bool = False
    class_constants: tuple[tuple[str, str], ...] = ()
    stored_keywords: tuple[str, ...] = ()


class _NameBindingsNodeProbe(ShallowAstNodeProbe):
    """Single-pass AST collector for `NameBindings.derive` without type switches."""

    def __init__(self, qualified_names: QualifiedNames) -> None:
        self._qualified_names = qualified_names
        self.counts: Counter[str] = Counter()
        self.from_targets: dict[str, set[str]] = defaultdict(set)
        self.non_from_bound: set[str] = set()
        self.named: set[str] = set()
        self.typed: set[str] = set()
        self.starred = False
        self.stmt_from_counts: dict[int, Counter[str]] = {}
        self.stmt_index: int = -1

    def _record_non_from_bound(self, bound_name: str) -> None:
        self.counts[bound_name] += 1
        self.named.add(bound_name)
        self.non_from_bound.add(bound_name)

    def _record_annotation(self, annotation: ast.expr | None) -> None:
        declared = self._qualified_names.declared_name(annotation)
        if declared:
            self.typed.add(declared)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        projection = ImportBoundNameProjection(node)
        is_direct_module = bool(node.level == 0 and node.module)
        for alias in node.names:
            is_star = alias.name == DeclaredIdentityFamily.STAR
            if is_star:
                self.starred = True
            bound_name = projection.alias_bound_name(alias)
            self.counts[bound_name] += 1
            self.named.add(bound_name)
            if is_direct_module and not alias.asname:
                if not is_star:
                    self.from_targets[bound_name].add(f"{node.module}.{alias.name}")
                    self.stmt_from_counts.setdefault(self.stmt_index, Counter())[bound_name] += 1
                else:
                    self.non_from_bound.add(bound_name)
            else:
                self.non_from_bound.add(bound_name)

    def visit_Import(self, node: ast.Import) -> None:
        for bound_name in ModuleReferenceScope.bound_names(node):
            self._record_non_from_bound(bound_name)

    def visit_Name(self, node: ast.Name) -> None:
        self.named.add(node.id)
        if not isinstance(node.ctx, ast.Load):
            self.counts[node.id] += 1
            self.non_from_bound.add(node.id)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_non_from_bound(node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_non_from_bound(node.name)
        self._record_annotation(node.returns)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_non_from_bound(node.name)
        self._record_annotation(node.returns)

    def visit_arg(self, node: ast.arg) -> None:
        self._record_non_from_bound(node.arg)
        self._record_annotation(node.annotation)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_annotation(node.annotation)


class _TopLevelUniformImportProbe(ShallowAstNodeProbe):
    """Classify one top-level statement for `NameBindings` uniform-from-import tracking."""

    def __init__(
        self,
        index: int,
        uniform_map: dict[str, str],
        uniform_names: frozenset[str],
        top_from: dict[str, tuple[int, str]],
        bound_in_stmt: list[tuple[int, frozenset[str]]],
    ) -> None:
        self._index = index
        self._uniform_map = uniform_map
        self._uniform_names = uniform_names
        self._top_from = top_from
        self._bound_in_stmt = bound_in_stmt
        self.handled = False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.handled = True
        if node.level == 0 and node.module:
            for alias in node.names:
                if alias.asname:
                    continue
                if alias.name in self._uniform_map and alias.name not in self._top_from:
                    self._top_from[alias.name] = (
                        self._index,
                        f"{node.module}.{alias.name}",
                    )
        stmt_bound = frozenset(
            b
            for b in ImportBoundNameProjection(node).names()
            if b in self._uniform_names
        )
        if stmt_bound:
            self._bound_in_stmt.append((self._index, stmt_bound))

    def visit_Import(self, node: ast.Import) -> None:
        self.handled = True
        stmt_bound = frozenset(
            b
            for b in ModuleReferenceScope.bound_names(node)
            if b in self._uniform_names
        )
        if stmt_bound:
            self._bound_in_stmt.append((self._index, stmt_bound))


class _InstalledTopLevelClassCollector(ShallowAstNodeProbe):
    """Build top-level `DeclaredClass` summaries for an installed module."""

    def __init__(self, names: QualifiedNames, *, has_name_attr: bool) -> None:
        self._names = names
        self._has_name_attr = has_name_attr
        self.declared: list[DeclaredClass] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        methods = [member for member in FunctionDefinition.within(node.body)]
        self.declared.append(
            DeclaredClass(
                name=node.name,
                line=node.lineno,
                base_names=(),
                keywords=DeclaredIdentityFamily._class_keywords(node),
                consumed_keywords=(),
                slots=(),
                constants=tuple(DeclaredIdentityFamily.constants(node)),
                instance_attributes=(),
                lookups=(),
                defines=DeclaredIdentityFamily._class_defines(node, methods),
                top_level=True,
                decorators=tuple(
                    self._names.qualified(decorator)
                    for decorator in node.decorator_list
                ),
                origins=DeclaredIdentityFamily._class_origins(node, self._names),
                writes_name=(
                    DeclaredIdentityFamily.writes_name(node)
                    if self._has_name_attr
                    else False
                ),
            )
        )


@dataclass(frozen=True)
class NameBindings(ParsedModuleFact):
    """What a name means where a top-level statement of one module runs.

    `bound` are the names a top-level class statement or `from` import binds
    and nothing else in the module binds, so no scope can shadow them, each
    with its binding statement's index and the qualified name it binds;
    `named` every name the module binds or reads anywhere; `starred` whether a
    `from module import *` binds names no source lists; `typed` the names a
    typed position's annotation declares its value to be
    (`QualifiedNames.declared_name` of an annotated assignment, a parameter or
    a return annotation).
    """

    bound: tuple[tuple[str, int, str], ...] = ()
    named: frozenset[str] = frozenset()
    starred: bool = False
    typed: frozenset[str] = frozenset()
    uniform_from_imports: tuple[tuple[str, str], ...] = ()
    top_from_imports: tuple[tuple[str, int, str], ...] = ()
    bound_in_statement: tuple[tuple[int, frozenset[str]], ...] = ()
    direct_local_from_imports: tuple[tuple[int, str, int, str], ...] = ()

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> NameBindings:
        qualified_names = parsed_module.fact(QualifiedNames)
        probe = _NameBindingsNodeProbe(qualified_names)
        for index, statement in enumerate(parsed_module.module.body):
            probe.stmt_index = index
            stack: list[ast.AST] = [statement]
            while stack:
                node = stack.pop()
                if isinstance(node, ast.Name):
                    probe.visit_Name(node)
                    continue
                elif isinstance(node, ast.arg):
                    probe.visit_arg(node)
                elif isinstance(node, ast.ImportFrom):
                    probe.visit_ImportFrom(node)
                    continue
                elif isinstance(node, ast.Import):
                    probe.visit_Import(node)
                    continue
                elif isinstance(node, ast.ClassDef):
                    probe.visit_ClassDef(node)
                elif isinstance(node, ast.FunctionDef):
                    probe.visit_FunctionDef(node)
                elif isinstance(node, ast.AsyncFunctionDef):
                    probe.visit_AsyncFunctionDef(node)
                elif isinstance(node, ast.AnnAssign):
                    probe.visit_AnnAssign(node)
                stack.extend(ast.iter_child_nodes(node))
        counts = probe.counts
        imports = module_import_aliases(parsed_module)
        found: dict[str, tuple[int, str]] = {}
        for index, statement in enumerate(parsed_module.module.body):
            match statement:
                case ast.ClassDef(name=name):
                    found[name] = (index, f"{parsed_module.module_name}.{name}")
                case ast.ImportFrom(names=aliases):
                    projection = ImportBoundNameProjection(statement)
                    for alias in aliases:
                        bound = projection.alias_bound_name(alias)
                        if bound in imports:
                            found[bound] = (index, imports[bound])
        uniform_map = {
            name: next(iter(targets))
            for name, targets in probe.from_targets.items()
            if name not in probe.non_from_bound
            and len(targets) == 1
            and not hasattr(builtins, name)
        }
        top_from: dict[str, tuple[int, str]] = {}
        bound_in_stmt: list[tuple[int, frozenset[str]]] = []
        direct_local: list[tuple[int, str, int, str]] = []
        if uniform_map:
            uniform_names = frozenset(uniform_map)
            for index, statement in enumerate(parsed_module.module.body):
                stmt_probe = _TopLevelUniformImportProbe(
                    index, uniform_map, uniform_names, top_from, bound_in_stmt
                )
                stmt_probe.visit(statement)
                if stmt_probe.handled:
                    continue
                raw_stmt_counts = probe.stmt_from_counts.get(index)
                stmt_counts = (
                    {b: c for b, c in raw_stmt_counts.items() if b in uniform_names}
                    if raw_stmt_counts
                    else {}
                )
                if stmt_counts:
                    bound_in_stmt.append((index, frozenset(stmt_counts)))
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for child in statement.body:
                            if (
                                isinstance(child, ast.ImportFrom)
                                and child.level == 0
                                and child.module
                                and child.end_lineno is not None
                            ):
                                for alias in child.names:
                                    if (
                                        alias.asname is None
                                        and stmt_counts.get(alias.name, 0) == 1
                                    ):
                                        direct_local.append(
                                            (
                                                index,
                                                alias.name,
                                                child.end_lineno,
                                                f"{child.module}.{alias.name}",
                                            )
                                        )
        return cls(
            bound=tuple(
                (name, index, qualified)
                for name, (index, qualified) in sorted(found.items())
                if counts[name] == 1
            ),
            named=frozenset(probe.named),
            starred=probe.starred,
            typed=frozenset(probe.typed),
            uniform_from_imports=tuple(sorted(uniform_map.items())),
            top_from_imports=tuple(
                (name, idx, qual) for name, (idx, qual) in sorted(top_from.items())
            ),
            bound_in_statement=tuple(bound_in_stmt),
            direct_local_from_imports=tuple(direct_local),
        )

    @staticmethod
    def typed_annotations(node: ast.AST) -> Iterator[ast.expr | None]:
        """The annotations typing a value position: an annotated assignment's, a parameter's, a return's."""

        match node:
            case ast.AnnAssign(annotation=annotation) | ast.arg(annotation=annotation):
                yield annotation
            case ast.FunctionDef(returns=returns) | ast.AsyncFunctionDef(returns=returns):
                yield returns

    @cached_property
    def by_name(self) -> dict[str, tuple[int, str]]:
        return {name: (index, qualified) for name, index, qualified in self.bound}

    @cached_property
    def uniform_from_by_name(self) -> dict[str, str]:
        return dict(self.uniform_from_imports)

    @cached_property
    def top_from_by_name(self) -> dict[str, tuple[int, str]]:
        return {name: (index, qualified) for name, index, qualified in self.top_from_imports}

    @cached_property
    def bound_in_statement_by_index(self) -> dict[int, frozenset[str]]:
        return dict(self.bound_in_statement)

    @cached_property
    def direct_local_from_by_key(self) -> dict[tuple[int, str], tuple[int, str]]:
        return {
            (index, name): (end_lineno, qualified)
            for index, name, end_lineno, qualified in self.direct_local_from_imports
        }

    def reference(self, holding: int | None, name: str, lineno: int = 0) -> tuple[str, str]:
        """What `name` is where the top-level statement `holding` runs: its binding, and where an import could go.

        The first is the qualified name a top-level class statement or import
        binds it to, when that runs before the holding statement, so the name is
        bound whenever the statement runs. The second, when the module binds and
        reads the name nowhere and it is no builtin (or binds it solely via
        identical `from module import name` statements outside this holding
        statement), is the holding statement's index: a `from` statement before
        it could import the name. Both are empty otherwise, and in a module with
        a star import, whose bindings no source lists.
        """

        if holding is None or self.starred:
            return "", ""
        bound = self.by_name.get(name)
        if bound is not None:
            return (bound[1] if bound[0] < holding else ""), ""
        uniform = self.uniform_from_by_name.get(name)
        if uniform is not None:
            if name not in self.bound_in_statement_by_index.get(holding, frozenset()):
                top = self.top_from_by_name.get(name)
                if top is not None:
                    return (top[1] if top[0] < holding else ""), ""
                return "", str(holding)
            if lineno > 0:
                local = self.direct_local_from_by_key.get((holding, name))
                if local is not None and local[0] < lineno:
                    return local[1], ""
            return "", ""
        if name in self.named or hasattr(builtins, name):
            return "", ""
        return "", str(holding)


@dataclass(frozen=True, slots=True)
class FromImport:
    """A top-level `from module import a, b` statement: its index in the module body, the module, the names."""

    index: int
    module: str
    names: tuple[str, ...]


@dataclass(frozen=True)
class ModuleDeclarations:
    """What one module declares: its import name, its classes, what it imports and binds, and which names it renames.

    `imports` are the module's final import bindings with the qualified name
    each resolves to, and `from_imports` its top-level `from` statements;
    `bound_after` the line after which each top-level name is bound
    (`ModuleReferenceScope.bound_after`), and `rebound` the names its module
    scope binds more than once; `renamed` the qualified names whose
    `__name__` the module stores (`X.__name__ = ...`,
    `setattr(X, "__name__", ...)`); `imported` each module any of its import
    statements names, wherever the statement stands, with the names a `from`
    statement takes from it (none for `import module`), and `last_import` the
    index of its last top-level import statement (-1 without one); `names`
    what each name means where a top-level statement runs (`NameBindings`).
    """

    module_name: str
    file_path: str
    classes: tuple[DeclaredClass, ...]
    imports: tuple[tuple[str, str], ...] = ()
    from_imports: tuple[FromImport, ...] = ()
    star_imports: tuple[str, ...] = ()
    bound_after: tuple[tuple[str, int], ...] = ()
    rebound: tuple[str, ...] = ()
    renamed: tuple[str, ...] = ()
    imported: tuple[tuple[str, tuple[str, ...]], ...] = ()
    last_import: int = -1
    names: NameBindings = NameBindings()




@singledispatch
def _is_ast_store(_ctx: ast.expr_context) -> bool:
    return False


@_is_ast_store.register(ast.Store)
def _is_ast_store_true(_ctx: ast.Store) -> bool:
    return True


@singledispatch
def _bare_name_id(_expr: ast.expr) -> str:
    return ""


@_bare_name_id.register(ast.Name)
def _bare_name_id_name(expr: ast.Name) -> str:
    return expr.id


class _ModuleNameWriteScanner(ast.NodeVisitor):
    """Collect module-wide `__name__` renames and classes that write `__name__` in one pass."""

    def __init__(self, names: QualifiedNames, *, check_setattr: bool) -> None:
        self._names = names
        self._check_setattr = check_setattr
        self._enclosing_classes: list[int] = []
        self.renamed: set[str] = set()
        self.classes_writing_name: set[int] = set()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enclosing_classes.append(id(node))
        self.generic_visit(node)
        self._enclosing_classes.pop()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == DeclaredIdentityFamily.NAME and _is_ast_store(node.ctx):
            if qualified := self._names.qualified(node.value):
                self.renamed.add(qualified)
            self.classes_writing_name.update(self._enclosing_classes)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if not self._enclosing_classes or node.id != DeclaredIdentityFamily.NAME:
            return
        if _is_ast_store(node.ctx):
            self.classes_writing_name.update(self._enclosing_classes)

    def visit_Call(self, node: ast.Call) -> None:
        if self._check_setattr:
            receiver = BuiltinCall.decoded(node).setattr_receiver_for_constant_name(
                DeclaredIdentityFamily.NAME
            )
            if receiver is not None:
                if qualified := self._names.qualified(receiver):
                    self.renamed.add(qualified)
                self.classes_writing_name.update(self._enclosing_classes)
        self.generic_visit(node)


class _SelfAttributeWriteScanner(ast.NodeVisitor):
    """Collect `own.<attr>` store targets in a method body while skipping pure value expressions."""

    def __init__(self, own: str) -> None:
        self._own = own
        self.found: list[str] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_ast_store(node.ctx) and _bare_name_id(node.value) == self._own:
            self.found.append(node.attr)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.target)

    def visit_Expr(self, node: ast.Expr) -> None:
        return

    def visit_Return(self, node: ast.Return) -> None:
        return

class DeclaredIdentityFamily(ShapeFamily[ModuleDeclarations]):
    item_type = ModuleDeclarations
    focused_report_always_full_context = True

    SUBCLASS_HOOK = "__init_subclass__"

    @classmethod
    @sheddable_lru_cache(maxsize=2048)
    def _installed(
        cls, module_name: str, repo_root: Path | None
    ) -> ModuleDeclarations | None:
        found = InstalledModule.family_items(
            module_name, InstalledDeclaredIdentityFamily, repo_root=repo_root
        )
        if found is None:
            return None
        (declared,) = found
        return declared

    @classmethod
    def installed(
        cls, module_name: str, repo_root: Path | None = None
    ) -> ModuleDeclarations | None:
        """What a module outside the scan declares, read from its installed source."""

        effective_root = (
            repo_root if repo_root is not None else InstalledModule.current_repo_root()
        )
        return cls._installed(module_name, effective_root)

    @staticmethod
    def _iter_class_defs(body: Sequence[ast.stmt]) -> Iterator[ast.ClassDef]:
        stack: list[Sequence[ast.stmt]] = [body]
        while stack:
            stmts = stack.pop()
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef):
                    yield stmt
                    stack.append(stmt.body)
                elif isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.With, ast.AsyncWith)
                ):
                    stack.append(stmt.body)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    stack.append(stmt.body)
                    if stmt.orelse:
                        stack.append(stmt.orelse)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    stack.append(stmt.body)
                    for handler in stmt.handlers:
                        stack.append(handler.body)
                    if stmt.orelse:
                        stack.append(stmt.orelse)
                    if stmt.finalbody:
                        stack.append(stmt.finalbody)
                elif isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        stack.append(case.body)

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ModuleDeclarations]:
        names = parsed_module.fact(QualifiedNames)
        has_name_attr = cls.NAME in parsed_module.source
        if has_name_attr:
            name_scanner = _ModuleNameWriteScanner(
                names, check_setattr="setattr" in parsed_module.source
            )
            name_scanner.visit(parsed_module.module)
            renamed = tuple(sorted(name_scanner.renamed))
            classes_writing_name: frozenset[int] = frozenset(
                name_scanner.classes_writing_name
            )
        else:
            renamed = ()
            classes_writing_name = frozenset()
        top_level = {
            id(statement)
            for statement in parsed_module.module.body
            if isinstance(statement, ast.ClassDef)
        }
        class_nodes = (
            tuple(cls._iter_class_defs(parsed_module.module.body))
            if "class " in parsed_module.source
            else ()
        )
        return [
            ModuleDeclarations(
                module_name=parsed_module.module_name,
                file_path=parsed_module.file_path,
                classes=tuple(
                    cls.declared_class(
                        node,
                        names,
                        id(node) in top_level,
                        writes_name_override=id(node) in classes_writing_name,
                    )
                    for node in class_nodes
                ),
                imports=tuple(sorted(names.imports.items())),
                from_imports=tuple(cls.from_imports(parsed_module)),
                star_imports=tuple(dict.fromkeys(cls.star_imports(parsed_module))),
                bound_after=tuple(
                    sorted(
                        ModuleReferenceScope(parsed_module.module).bound_after.items()
                    )
                ),
                rebound=tuple(
                    sorted(
                        name
                        for name, count in cls.module_scope_bindings(
                            parsed_module.module
                        ).items()
                        if count > 1
                    )
                ),
                renamed=renamed,
                imported=tuple(sorted(set(cls.imported(parsed_module)))),
                last_import=max(
                    (
                        index
                        for index, statement in enumerate(parsed_module.module.body)
                        if isinstance(statement, (ast.Import, ast.ImportFrom))
                    ),
                    default=-1,
                ),
                names=parsed_module.fact(NameBindings),
            )
        ]

    @staticmethod
    def imported(
        parsed_module: ParsedModule,
    ) -> Iterator[tuple[str, tuple[str, ...]]]:
        """Each module an import statement names, with the names a `from` takes from it."""

        stack: list[Sequence[ast.stmt]] = [parsed_module.module.body]
        while stack:
            for stmt in stack.pop():
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        yield alias.name, ()
                elif isinstance(stmt, ast.ImportFrom):
                    module = (
                        parsed_module.module_path_identity.resolve_import_from_module(
                            imported_module=stmt.module, level=stmt.level
                        )
                    )
                    if module is not None:
                        yield module, tuple(alias.name for alias in stmt.names)
                elif isinstance(
                    stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.With, ast.AsyncWith)
                ):
                    stack.append(stmt.body)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    stack.append(stmt.body)
                    if stmt.orelse:
                        stack.append(stmt.orelse)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    stack.append(stmt.body)
                    for handler in stmt.handlers:
                        stack.append(handler.body)
                    if stmt.orelse:
                        stack.append(stmt.orelse)
                    if stmt.finalbody:
                        stack.append(stmt.finalbody)
                elif isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        stack.append(case.body)

    NAME = "__name__"
    STAR = "*"

    @classmethod
    def from_imports(cls, parsed_module: ParsedModule) -> Iterator[FromImport]:
        for index, statement in enumerate(parsed_module.module.body):
            match statement:
                case ast.ImportFrom(module=imported, level=level, names=aliases) if all(
                    alias.name != cls.STAR for alias in aliases
                ):
                    module = (
                        parsed_module.module_path_identity.resolve_import_from_module(
                            imported_module=imported, level=level
                        )
                    )
                    if module is not None:
                        yield FromImport(
                            index,
                            module,
                            ImportBoundNameProjection(statement).names(),
                        )

    @classmethod
    def star_imports(cls, parsed_module: ParsedModule) -> Iterator[str]:
        """Modules imported at top level with `from module import *`."""

        for statement in parsed_module.module.body:
            match statement:
                case ast.ImportFrom(module=imported, level=level, names=aliases) if any(
                    alias.name == cls.STAR for alias in aliases
                ):
                    module = (
                        parsed_module.module_path_identity.resolve_import_from_module(
                            imported_module=imported, level=level
                        )
                    )
                    if module is not None:
                        yield module

    SCOPES = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Lambda,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    )

    @classmethod
    def module_scope_bindings(cls, module: ast.Module) -> Counter[str]:
        """How many times the module scope binds each name: not inside functions, classes or lambdas."""

        counts: Counter[str] = Counter()
        pending: list[ast.AST] = list(module.body)
        while pending:
            node = pending.pop()
            counts.update(ModuleReferenceScope.bound_names(node))
            if not isinstance(node, cls.SCOPES):
                pending.extend(ast.iter_child_nodes(node))
        return counts

    @classmethod
    def renamed_receivers(cls, node: ast.AST) -> Iterator[ast.expr]:
        """The objects whose `__name__` this node stores."""

        match node:
            case ast.Attribute(value=receiver, attr=attribute, ctx=ast.Store()) if (
                attribute == cls.NAME
            ):
                yield receiver
            case ast.Call():
                receiver = BuiltinCall.decoded(node).setattr_receiver_for_constant_name(
                    cls.NAME
                )
                if receiver is not None:
                    yield receiver

    @classmethod
    def writes_name(cls, node: ast.ClassDef) -> bool:
        """Whether anything inside the class stores a `__name__`, on any object or namespace."""

        for inner in ast.walk(node):
            if any(True for _receiver in cls.renamed_receivers(inner)):
                return True
            match inner:
                case ast.Name(id=name, ctx=ast.Store()) if name == cls.NAME:
                    return True
                case ast.Subscript(slice=ast.Constant(value=key), ctx=ast.Store()) if (
                    key == cls.NAME
                ):
                    return True
        return False

    @classmethod
    def _class_keywords(cls, node: ast.ClassDef) -> tuple[tuple[str, str], ...]:
        return tuple(
            (keyword.name, keyword.value.value)
            for keyword in CallKeywords.of(node.keywords).named
            if isinstance(keyword.value, ast.Constant)
            and isinstance(keyword.value.value, str)
        )

    @classmethod
    def _class_defines(
        cls,
        node: ast.ClassDef,
        methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> tuple[str, ...]:
        return tuple(
            sorted(
                {method.name for method in methods}
                | {
                    target.id
                    for statement in node.body
                    if isinstance(statement, (ast.Assign, ast.AnnAssign))
                    for target in (
                        statement.targets
                        if isinstance(statement, ast.Assign)
                        else (statement.target,)
                    )
                    if isinstance(target, ast.Name)
                }
            )
        )

    @classmethod
    def _class_origins(
        cls, node: ast.ClassDef, names: QualifiedNames
    ) -> tuple[str, ...]:
        return tuple(
            names.qualified(origin)
            for origin in (
                *node.bases,
                *(
                    keyword.value
                    for keyword in node.keywords
                    if keyword.arg == "metaclass"
                ),
            )
        )

    @classmethod
    def declared_class(
        cls,
        node: ast.ClassDef,
        names: QualifiedNames,
        top_level: bool,
        *,
        check_writes_name: bool = True,
        writes_name_override: bool | None = None,
    ) -> DeclaredClass:
        methods = [
            statement
            for statement in FunctionDefinition.within(node.body)
        ]
        return DeclaredClass(
            name=node.name,
            line=node.lineno,
            base_names=tuple(
                name for base in node.bases if (name := cls.base_name(base))
            ),
            keywords=cls._class_keywords(node),
            consumed_keywords=tuple(
                argument.arg
                for method in methods
                if method.name == cls.SUBCLASS_HOOK
                for argument in (
                    *method.args.posonlyargs[1:],
                    *method.args.args[1:],
                    *method.args.kwonlyargs,
                )
            ),
            slots=tuple(
                statement.target.id
                for statement, _bare in StatementValues.keyed(
                    (statement, statement)
                    for statement in node.body
                    if isinstance(statement, ast.AnnAssign)
                ).bare
                if isinstance(statement.target, ast.Name)
                and ClassVar.__name__ in ast.unparse(statement.annotation)
            ),
            constants=tuple(cls.constants(node)),
            instance_attributes=tuple(
                sorted(set(cls.instance_attributes(node, methods)))
            ),
            lookups=tuple(
                method.name for method in methods if cls.is_lookup(method, node.name)
            ),
            enumerators=tuple(
                method.name
                for method in methods
                if cls.is_enumerator(method, node.name)
            ),
            unnamed_keywords=tuple(
                keyword.name
                for keyword in CallKeywords.of(node.keywords).named
                if isinstance(keyword.value, ast.Constant) and keyword.value.value is None
            ),
            defines=cls._class_defines(node, methods),
            top_level=top_level,
            decorators=tuple(
                names.qualified(decorator) for decorator in node.decorator_list
            ),
            origins=cls._class_origins(node, names),
            writes_name=(writes_name_override if writes_name_override is not None else (cls.writes_name(node) if check_writes_name else False)),
            class_constants=tuple(cls.class_constants(node)),
            stored_keywords=tuple(cls.stored_keywords(methods)),
        )

    @classmethod
    def base_name(cls, base: ast.expr) -> str:
        """The class a base names: `Base`, `module.Base` and `Base[T]` all name `Base`."""

        match base:
            case ast.Name(id=name) | ast.Attribute(attr=name):
                return name
            case ast.Subscript(value=generic):
                return cls.base_name(generic)
        return ""

    @staticmethod
    def constants(node: ast.ClassDef) -> Iterator[tuple[str, str]]:
        for statement in node.body:
            match statement:
                case ast.Assign(
                    targets=[ast.Name(id=name)],
                    value=ast.Constant(value=str() as value),
                ) | ast.AnnAssign(
                    target=ast.Name(id=name), value=ast.Constant(value=str() as value)
                ):
                    yield name, value

    @staticmethod
    def class_constants(node: ast.ClassDef) -> Iterator[tuple[str, str]]:
        """String constants that are always class attributes (never slotted dataclass fields)."""

        for statement in node.body:
            match statement:
                case ast.Assign(
                    targets=[ast.Name(id=name)],
                    value=ast.Constant(value=str() as value),
                ):
                    yield name, value
                case ast.AnnAssign(
                    target=ast.Name(id=name),
                    annotation=annotation,
                    value=ast.Constant(value=str() as value),
                ) if ClassVar.__name__ in ast.unparse(annotation):
                    yield name, value

    @classmethod
    def stored_keywords(
        cls, methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]
    ) -> Iterator[str]:
        """Keywords `__init_subclass__` accepts and stores on `cls` under the same name."""

        for method in methods:
            if method.name != cls.SUBCLASS_HOOK:
                continue
            positional = [*method.args.posonlyargs, *method.args.args]
            if not positional:
                continue
            cls_param = positional[0].arg
            accepted = {
                argument.arg
                for argument in (
                    *method.args.posonlyargs[1:],
                    *method.args.args[1:],
                    *method.args.kwonlyargs,
                )
            }
            if not accepted:
                continue
            found: set[str] = set()
            for inner in ast.walk(method):
                match inner:
                    case ast.Attribute(
                        value=ast.Name(id=receiver), attr=attr, ctx=ast.Store()
                    ) if receiver == cls_param and attr in accepted:
                        found.add(attr)
                    case ast.Call(
                        func=ast.Name(id="setattr"),
                        args=[
                            ast.Name(id=receiver),
                            ast.Constant(value=str() as attr),
                            _,
                        ],
                    ) if receiver == cls_param and attr in accepted:
                        found.add(attr)
            yield from sorted(found)

    @staticmethod
    def instance_attributes(
        node: ast.ClassDef, methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]
    ) -> Iterator[str]:
        for statement in node.body:
            match statement:
                case ast.AnnAssign(
                    target=ast.Name(id=name), annotation=annotation, value=None
                ):
                    if ClassVar.__name__ not in ast.unparse(annotation):
                        yield name
        for method in methods:
            parameters = [*method.args.posonlyargs, *method.args.args]
            if not parameters:
                continue
            scanner = _SelfAttributeWriteScanner(parameters[0].arg)
            for statement in method.body:
                scanner.visit(statement)
            yield from scanner.found

    @staticmethod
    def is_enumerator(
        function: ast.FunctionDef | ast.AsyncFunctionDef, owner: str
    ) -> bool:
        """A classmethod returning a collection of `type[Self]` or `type[Owner]`."""

        decorated = any(
            isinstance(decorator, ast.Name) and decorator.id == classmethod.__name__
            for decorator in function.decorator_list
        )
        match function.returns:
            case ast.Subscript(value=ast.Name(id=outer), slice=elements) if (
                outer != "type"
            ):
                return decorated and any(
                    isinstance(inner, ast.Subscript)
                    and isinstance(inner.value, ast.Name)
                    and inner.value.id == "type"
                    and ast.unparse(inner.slice) in ("Self", owner)
                    for inner in ast.walk(elements)
                )
        return False

    @staticmethod
    def is_lookup(function: ast.FunctionDef | ast.AsyncFunctionDef, owner: str) -> bool:
        """A classmethod taking an argument and returning `type[Self]` or `type[Owner]`."""

        decorated = any(
            isinstance(decorator, ast.Name) and decorator.id == classmethod.__name__
            for decorator in function.decorator_list
        )
        parameters = [*function.args.posonlyargs, *function.args.args]
        match function.returns:
            case ast.Subscript(
                value=ast.Name(id="type"),
                slice=ast.Name(id=returned) | ast.Constant(value=str() as returned),
            ):
                return (
                    decorated and len(parameters) >= 2 and returned in ("Self", owner)
                )
        return False


class InstalledDeclaredIdentityFamily(DeclaredIdentityFamily):
    """Lightweight top-level identity collector for installed external modules.

    `ClassNameOwners` only reads top-level classes, imports, star imports,
    `bound_after`, `rebound`, and `renamed` on non-scanned installed modules;
    skipping `ModuleSyntaxIndex`, `NameBindings`, and scanned-only class facets
    avoids burning seconds per large `.pyi` stub (e.g. `PyQt6`/`PySide6`).
    """

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ModuleDeclarations]:
        names = parsed_module.fact(QualifiedNames)
        has_name_attr = cls.NAME in parsed_module.source
        class_collector = _InstalledTopLevelClassCollector(
            names, has_name_attr=has_name_attr
        )
        for statement in parsed_module.module.body:
            class_collector.visit(statement)
        classes = class_collector.declared
        renamed: tuple[str, ...] = ()
        if has_name_attr:
            renamed = tuple(
                sorted(
                    {
                        qualified
                        for node in ast.walk(parsed_module.module)
                        for receiver in cls.renamed_receivers(node)
                        if (qualified := names.qualified(receiver))
                    }
                )
            )
        return [
            ModuleDeclarations(
                module_name=parsed_module.module_name,
                file_path=parsed_module.file_path,
                classes=tuple(classes),
                imports=tuple(sorted(names.imports.items())),
                star_imports=tuple(dict.fromkeys(cls.star_imports(parsed_module))),
                bound_after=tuple(
                    sorted(
                        ModuleReferenceScope(parsed_module.module).bound_after.items()
                    )
                ),
                rebound=tuple(
                    sorted(
                        name
                        for name, count in cls.module_scope_bindings(
                            parsed_module.module
                        ).items()
                        if count > 1
                    )
                ),
                renamed=renamed,
            )
        ]


@dataclass(frozen=True)
class QualifiedNames(ParsedModuleFact):
    """What a module-level name or attribute chain names, as a qualified name.

    An imported name resolves through the module's final import bindings, a
    name the module binds itself to `module.name`, and a builtin to
    `builtins.name`; a call (`dataclass(frozen=True)`) or a subscript
    (`Generic[T]`) names what it calls or subscripts.
    """

    module_name: str
    imports: dict[str, str]
    local: frozenset[str]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> QualifiedNames:
        return cls(
            parsed_module.module_name,
            module_import_aliases(parsed_module),
            frozenset(ModuleReferenceScope(parsed_module.module).bound_after),
        )

    def qualified(self, expression: ast.expr) -> str:
        match expression:
            case ast.Call(func=called):
                return self.qualified(called)
            case ast.Subscript(value=generic):
                return self.qualified(generic)
            case ast.Attribute(value=owner, attr=attribute):
                found = self.qualified(owner)
                return f"{found}.{attribute}" if found else ""
            case ast.Name(id=name):
                if name in self.imports:
                    return self.imports[name]
                if name in self.local:
                    return f"{self.module_name}.{name}"
                if hasattr(builtins, name):
                    return f"{builtins.__name__}.{name}"
        return ""

    def declared_name(self, annotation: ast.expr | None) -> str:
        """The bare name an annotation declares a value to be, through a `TypeQualifier`.

        `ClassVar[E]` and `Final[E]` declare an `E` when the subscripted name
        resolves through the module's imports to the qualifier `typing` or
        `typing_extensions` exports; a class of the module's own named `Final`
        qualifies nothing.
        """

        match annotation:
            case ast.Subscript(value=qualifier, slice=inner) if TypeQualifier.qualifies(
                self.qualified(qualifier)
            ):
                return self.declared_name(inner)
            case ast.Name(id=name):
                return name
        return ""


@dataclass(frozen=True)
class NameImport:
    """How a file comes to bind a class name: already bound, added to its `from` statement `statement`, or by a new `from created import name`."""

    name: str
    statement: int | None = None
    created: str = ""


@dataclass(frozen=True)
class ClassNameOwners:
    """Which qualified names reach a class whose `__name__` is its statement's name.

    `type.__new__` names a class after its statement; a class keeps that name
    unless something renames it: a decorator that returns another object, a
    metaclass or `__init_subclass__` that stores `__name__`, or a store of
    `X.__name__`. A class keeps its name here when nothing in it stores a
    `__name__`, no module read here renames it, every decorator is the
    standard library's, and every base and metaclass is the standard library's
    or a class that keeps its name. A base or metaclass from outside the scan is
    read from its installed source (`InstalledModule`) and judged the same way;
    one whose source cannot be found is not known to keep its name.

    `modules` are the scanned modules and the installed ones read for them;
    `scanned` names the scanned ones, the only ones a rewrite may import from.
    """

    modules: dict[str, ModuleDeclarations]
    scanned: frozenset[str]
    STANDARD: ClassVar[frozenset[str]] = frozenset(
        (*sys.stdlib_module_names, builtins.__name__)
    )
    MAX_REEXPORTS: ClassVar[int] = 16
    MAX_INSTALLED: ClassVar[int] = 256
    """The most installed modules one scan reads, counted as each is read, not per round."""

    @classmethod
    def from_modules(cls, modules: Iterable[ModuleDeclarations]) -> ClassNameOwners:
        loaded = {module.module_name: module for module in modules}
        scanned = frozenset(loaded)
        scanned_roots = frozenset(name.partition(".")[0] for name in scanned)
        base_owners: ClassNameOwners | None = None
        if ScanCache.active() is not None:
            base_entry = _base_declared_identities_slot()[0]
            if base_entry is not None:
                base_owners = base_entry.identities.class_names
        if base_owners is not None and base_owners.scanned == scanned:
            changed_mods = {
                name
                for name, mod in loaded.items()
                if (old := base_owners.modules.get(name)) is not mod and old != mod
            }
            if len(changed_mods) <= 64:
                for mod_name, inst_mod in base_owners.modules.items():
                    if mod_name not in scanned:
                        loaded[mod_name] = inst_mod
                classes_cache: dict[str, DeclaredClass] = {
                    qual: decl
                    for qual, decl in base_owners.classes.items()
                    if qual.rpartition(".")[0] not in changed_mods
                }
                imports_cache: dict[str, dict[str, str]] = dict(base_owners.imports)
                for mod_name in changed_mods:
                    mod = loaded[mod_name]
                    for declared in mod.classes:
                        if declared.top_level and declared.name not in mod.rebound:
                            classes_cache[f"{mod_name}.{declared.name}"] = declared
                    imports_cache[mod_name] = dict(mod.imports)
                owners = cls(dict(loaded), scanned)
                owners.__dict__["scanned_roots"] = scanned_roots
                owners.__dict__["classes"] = classes_cache
                owners.__dict__["imports"] = imports_cache
                # Check if any changed module introduces an unloaded external module.
                tried: set[str] = set(loaded) - scanned
                extra_missing: set[str] = set()
                for mod_name in changed_mods:
                    mod = loaded[mod_name]
                    for declared in mod.classes:
                        if declared.top_level and declared.name not in mod.rebound:
                            for origin in (*declared.decorators, *declared.origins):
                                if (
                                    origin
                                    and not owners.standard(origin)
                                    and owners.canonical(origin) is None
                                ):
                                    for miss in owners.missing_modules(origin):
                                        if miss not in tried:
                                            extra_missing.add(miss)
                    mod_imports = imports_cache[mod_name]
                    for bound in mod.names.typed:
                        qualified = mod_imports.get(bound)
                        if (
                            qualified is not None
                            and qualified.partition(".")[0] not in scanned_roots
                            and not owners.standard(qualified)
                            and owners.canonical(qualified) is None
                        ):
                            for miss in owners.missing_modules(qualified):
                                if miss not in tried:
                                    extra_missing.add(miss)
                if not extra_missing:
                    return owners
        classes_cache = {
            f"{module.module_name}.{declared.name}": declared
            for module in loaded.values()
            for declared in module.classes
            if declared.top_level and declared.name not in module.rebound
        }
        imports_cache = {
            name: dict(module.imports) for name, module in loaded.items()
        }
        owners = cls(dict(loaded), scanned)
        owners.__dict__["scanned_roots"] = scanned_roots
        owners.__dict__["classes"] = classes_cache
        owners.__dict__["imports"] = imports_cache
        tried = set()
        for _round in range(cls.MAX_REEXPORTS):
            missing_counts = Counter(
                module
                for origin in (*owners.foreign_origins(), *owners.foreign_imports())
                for module in owners.missing_modules(origin)
                if module not in tried
            )
            if not missing_counts or len(tried) >= cls.MAX_INSTALLED:
                break
            reading = [
                module
                for module, _count in sorted(
                    missing_counts.items(), key=lambda item: (-item[1], item[0])
                )[: cls.MAX_INSTALLED - len(tried)]
            ]
            tried.update(reading)
            added = False
            for module_name in reading:
                found = DeclaredIdentityFamily.installed(module_name)
                if found is not None:
                    loaded[module_name] = found
                    for declared in found.classes:
                        if declared.top_level and declared.name not in found.rebound:
                            classes_cache[f"{found.module_name}.{declared.name}"] = declared
                    imports_cache[module_name] = dict(found.imports)
                    added = True
            if added:
                owners = cls(dict(loaded), scanned)
                owners.__dict__["scanned_roots"] = scanned_roots
                owners.__dict__["classes"] = classes_cache
                owners.__dict__["imports"] = imports_cache
        return owners

    @cached_property
    def classes(self) -> dict[str, DeclaredClass]:
        """Every top-level class bound once in its module, by qualified name."""

        return {
            f"{module.module_name}.{declared.name}": declared
            for module in self.modules.values()
            for declared in module.classes
            if declared.top_level and declared.name not in module.rebound
        }

    @cached_property
    def scanned_classes(self) -> dict[str, tuple[str, ...]]:
        """The scanned classes of each name, by qualified name."""

        found: dict[str, list[str]] = defaultdict(list)
        for qualified, declared in self.classes.items():
            if qualified.rpartition(".")[0] in self.scanned:
                found[declared.name].append(qualified)
        return {name: tuple(qualified) for name, qualified in found.items()}

    @cached_property
    def imports(self) -> dict[str, dict[str, str]]:
        return {name: dict(module.imports) for name, module in self.modules.items()}

    @cached_property
    def renamed(self) -> frozenset[str]:
        return frozenset(
            filter(
                None,
                (
                    self.canonical(name)
                    for module in self.modules.values()
                    for name in module.renamed
                ),
            )
        )

    @cached_property
    def scanned_roots(self) -> frozenset[str]:
        return frozenset(name.partition(".")[0] for name in self.scanned)

    @cached_property
    def by_path(self) -> dict[str, ModuleDeclarations]:
        return {
            module.file_path: module
            for name, module in self.modules.items()
            if name in self.scanned
        }

    @cached_property
    def _dependency_graph(
        self,
    ) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
        """Direct internal module imports (including ancestor packages) and direct
        third-party top-level packages for each scanned module."""

        internal: dict[str, frozenset[str]] = {}
        external: dict[str, frozenset[str]] = {}
        non_third_party = self.STANDARD | self.scanned_roots
        for name in self.scanned:
            module = self.modules[name]
            int_edges: set[str] = set()
            ext_pkgs: set[str] = set()
            for target, imported_names in module.imported:
                matched_internal = target in self.scanned
                if matched_internal:
                    int_edges.add(target)
                for imported_name in imported_names:
                    sub = f"{target}.{imported_name}"
                    if sub in self.scanned:
                        int_edges.add(sub)
                        matched_internal = True
                if not matched_internal:
                    top = target.partition(".")[0]
                    if top and top not in non_third_party:
                        ext_pkgs.add(top)
            for edge in tuple(int_edges):
                edge_parts = edge.split(".")
                for i in range(1, len(edge_parts)):
                    ancestor = ".".join(edge_parts[:i])
                    if ancestor in self.scanned:
                        int_edges.add(ancestor)
            internal[name] = frozenset(int_edges)
            external[name] = frozenset(ext_pkgs)
        return internal, external

    @cached_property
    def _reachable_cache(self) -> dict[str, frozenset[str]]:
        return {}

    @cached_property
    def _transitive_external_cache(self) -> dict[str, frozenset[str]]:
        return {}

    def reachable_internal(self, module_name: str) -> frozenset[str]:
        """All scanned modules transitively imported (or executed as ancestor packages) by `module_name`."""

        cached = self._reachable_cache.get(module_name)
        if cached is not None:
            return cached
        internal, _external = self._dependency_graph
        seen: set[str] = set()
        stack = list(internal.get(module_name, ()))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(internal.get(current, ()))
        result = frozenset(seen)
        self._reachable_cache[module_name] = result
        return result

    def transitive_external(self, module_name: str) -> frozenset[str]:
        """All third-party top-level packages transitively imported by `module_name`."""

        cached = self._transitive_external_cache.get(module_name)
        if cached is not None:
            return cached
        if module_name not in self.scanned:
            return frozenset()
        _internal, external = self._dependency_graph
        result = frozenset().union(
            external.get(module_name, ()),
            *(
                external.get(dep, ())
                for dep in self.reachable_internal(module_name)
            ),
        )
        self._transitive_external_cache[module_name] = result
        return result

    def crosses_dependency_boundary(
        self,
        caller_path: str,
        target_paths: Iterable[str],
        *,
        is_module_spelling: bool,
    ) -> bool:
        """Whether importing every declaring module of an identity from `caller_path`
        would cross a dependency boundary (cycle or newly pulled third-party packages
        for an unimported spelled module, or any third-party package pulled into a
        strictly third-party-dependency-free caller)."""

        caller_mod = self.by_path.get(caller_path)
        if caller_mod is None:
            return False
        caller = caller_mod.module_name
        caller_reachable = self.reachable_internal(caller)
        caller_external = self.transitive_external(caller)
        targets = [
            target_mod.module_name
            for path in target_paths
            if (target_mod := self.by_path.get(path)) is not None
        ]
        if not targets:
            return False
        for target in targets:
            if (
                target == caller
                or caller.startswith(f"{target}.")
                or target in caller_reachable
            ):
                return False
            if caller in self.reachable_internal(target):
                continue
            target_internal = self.reachable_internal(target)
            target_external = self.transitive_external(target)
            if not caller_reachable and target_internal:
                continue
            if is_module_spelling:
                if not target_external.issubset(caller_external):
                    continue
                return False
            if not caller_external and target_external:
                continue
            if not caller_reachable and not target_external.issubset(caller_external):
                continue
            return False
        return True

    def foreign_origins(self) -> Iterator[str]:
        """Decorators, bases and metaclasses that resolve to no class read here and are not the standard library's."""

        for declared in self.classes.values():
            for origin in (*declared.decorators, *declared.origins):
                if (
                    origin
                    and not self.standard(origin)
                    and self.canonical(origin) is None
                ):
                    yield origin

    def foreign_imports(self) -> Iterator[str]:
        """Names a scanned module imports from outside the scan and the standard library and types a position by.

        Only a name some annotation declares a value to be (`NameBindings.typed`)
        can make a string an enum member's restatement, so only those send
        `from_modules` to the installed source.
        """

        for name in self.scanned:
            imports = self.imports[name]
            for bound in self.modules[name].names.typed:
                qualified = imports.get(bound)
                if (
                    qualified is not None
                    and qualified.partition(".")[0] not in self.scanned_roots
                    and not self.standard(qualified)
                    and self.canonical(qualified) is None
                ):
                    yield qualified

    def missing_modules(self, qualified: str) -> Iterator[str]:
        """Modules a qualified name's re-export chain (including top-level star re-exports) needs that are not read here."""

        pending: list[tuple[str, int]] = [(qualified, 0)]
        seen: set[str] = {qualified}
        yielded: set[str] = set()
        while pending:
            current, depth = pending.pop(0)
            if current in self.classes or depth >= self.MAX_REEXPORTS:
                continue
            module, _dot, name = current.rpartition(".")
            if not module:
                continue
            if module not in self.modules:
                if module not in yielded:
                    yielded.add(module)
                    yield module
                continue
            reexported = self.imports[module].get(name)
            if reexported is not None:
                if reexported not in seen:
                    seen.add(reexported)
                    pending.append((reexported, depth + 1))
                continue
            for star_module in self.modules[module].star_imports:
                candidate = f"{star_module}.{name}"
                if candidate not in seen:
                    seen.add(candidate)
                    pending.append((candidate, depth + 1))

    def canonical(self, qualified: str) -> str | None:
        """The class a qualified name reaches through re-exports, including top-level star re-exports, if unique."""

        cache: dict[str, str | None] | None = self.__dict__.get("_canonical_cache")
        if cache is None:
            cache = {}
            self.__dict__["_canonical_cache"] = cache
        sentinel = _MISSING_CACHE_ENTRY
        cached = cache.get(qualified, sentinel)
        if cached is not sentinel:
            return cached  # type: ignore[return-value]
        pending: list[tuple[str, int]] = [(qualified, 0)]
        seen: set[str] = {qualified}
        found: set[str] = set()
        while pending:
            current, depth = pending.pop(0)
            if current in self.classes:
                found.add(current)
                if len(found) > 1:
                    break
                continue
            if depth >= self.MAX_REEXPORTS:
                continue
            module, _dot, name = current.rpartition(".")
            if not module:
                continue
            reexported = self.imports.get(module, {}).get(name)
            if reexported is not None:
                if reexported not in seen:
                    seen.add(reexported)
                    pending.append((reexported, depth + 1))
                continue
            mod_decl = self.modules.get(module)
            if mod_decl is not None:
                for star_module in mod_decl.star_imports:
                    candidate = f"{star_module}.{name}"
                    if candidate not in seen:
                        seen.add(candidate)
                        pending.append((candidate, depth + 1))
        result = next(iter(found)) if len(found) == 1 else None
        cache[qualified] = result
        return result

    def standard(self, qualified: str) -> bool:
        root = qualified.partition(".")[0]
        return root in self.STANDARD and root not in self.scanned_roots

    def keeps_name(
        self, qualified: str, visiting: frozenset[str] = frozenset()
    ) -> bool:
        cache: dict[str, bool] | None = self.__dict__.get("_keeps_name_cache")
        if cache is None:
            cache = {}
            self.__dict__["_keeps_name_cache"] = cache
        cached = cache.get(qualified)
        if cached is not None:
            return cached
        declared = self.classes.get(qualified)
        if declared is None or qualified in visiting or qualified in self.renamed:
            return False
        if declared.writes_name:
            if not visiting:
                cache[qualified] = False
            return False
        if not all(self.standard(decorator) for decorator in declared.decorators):
            if not visiting:
                cache[qualified] = False
            return False
        next_visiting = visiting | {qualified}
        for origin in declared.origins:
            if self.standard(origin):
                continue
            owner = self.canonical(origin)
            if owner is None or not self.keeps_name(owner, next_visiting):
                if not visiting:
                    cache[qualified] = False
                return False
        cache[qualified] = True
        return True

    def derived_spellings(self) -> Iterator[tuple[str, str, SourceLocation]]:
        """Each scanned member's spelling a declared rule derives (`DerivedSpelling`).

        A member that writes its spelling, as a class keyword or constant, or
        passes `None` for it, keeps that: its explicit value is already read, and
        `None` declares no member.
        """

        rules_by_dir: dict[str, tuple[DerivedSpelling, ...]] = {}
        for qualified, declared in self.classes.items():
            module_name = qualified.rpartition(".")[0]
            if module_name not in self.scanned:
                continue
            module = self.modules[module_name]
            parent_dir = module.file_path.rpartition("/")[0]
            rules = rules_by_dir.get(parent_dir)
            if rules is None:
                rules = DeclaredRoot.derived_spellings_for(Path(module.file_path))
                rules_by_dir[parent_dir] = rules
            if not rules:
                continue
            written = {
                *(name for name, _value in (*declared.keywords, *declared.constants)),
                *declared.unnamed_keywords,
            }
            for derived in rules:
                if derived.spelling in written:
                    continue
                for affix in self.member_affix(qualified, derived):
                    yield (
                        derived.spelling,
                        derived.of(declared.name, affix),
                        SourceLocation(module.file_path, declared.line, declared.name),
                    )

    def parents(self, qualified: str) -> tuple[str, ...]:
        """The classes a class's bases resolve to, in order."""

        cache = self.__dict__.get("_parents_cache")
        if cache is None:
            cache = {}
            self.__dict__["_parents_cache"] = cache
        cached = cache.get(qualified)
        if cached is not None:
            return cached
        result = tuple(
            found
            for origin in self.classes[qualified].origins
            if origin and (found := self.canonical(origin)) is not None
        )
        cache[qualified] = result
        return result

    def is_root(self, qualified: str, derived: DerivedSpelling) -> bool:
        """A root of `derived`'s mechanism: it inherits the mechanism directly, or
        passes the affix keyword that starts a family of its own."""

        declared = self.classes[qualified]
        return qualified != derived.family and (
            derived.family in self.parents(qualified)
            or any(name == derived.affix for name, _value in declared.keywords)
        )

    def _derived_roots(self, qualified: str, derived: DerivedSpelling) -> frozenset[str]:
        cache: dict[tuple[str, DerivedSpelling], frozenset[str]] | None = self.__dict__.get(
            "_derived_roots_cache"
        )
        if cache is None:
            cache = {}
            self.__dict__["_derived_roots_cache"] = cache
        key = (qualified, derived)
        cached = cache.get(key)
        if cached is not None:
            return cached
        # Guard against cycles while computing recursively.
        cache[key] = frozenset()
        roots: set[str] = set()
        for parent in self.parents(qualified):
            if self.is_root(parent, derived):
                roots.add(parent)
            else:
                roots.update(self._derived_roots(parent, derived))
        result = frozenset(roots)
        cache[key] = result
        return result

    def member_affix(self, qualified: str, derived: DerivedSpelling) -> tuple[str, ...]:
        """The affix of the root the class is a member below: none for a root, a
        class outside the family, or one below two roots."""

        if self.is_root(qualified, derived):
            return ()
        found = self._derived_roots(qualified, derived)
        if len(found) != 1:
            return ()
        (root,) = found
        return (
            next(
                (value for name, value in self.classes[root].keywords if name == derived.affix),
                "",
            ),
        )

    def references(self, binding: str, literal: str) -> bool:
        """Whether `literal.__name__`, where the name is bound to `binding`, is the literal."""

        owner = self.canonical(binding)
        return (
            owner is not None
            and self.classes[owner].name == literal
            and self.keeps_name(owner)
        )

    def importable(
        self,
        file_path: str,
        holding: int,
        literal: str,
        *,
        require_keeps_name: bool = True,
    ) -> FromImport | None:
        """A `from` statement of the file that can also import the literal's class, or None.

        The statement runs before the statement holding the literal, imports
        from a module that binds the class once, at top level, before some name
        the statement already imports: whenever the statement succeeds, the
        class is bound in that module, so adding it changes no import order and
        fails nowhere the statement did not.
        """

        module = self.by_path.get(file_path)
        for statement in () if module is None else module.from_imports:
            if statement.index >= holding:
                continue
            source = self.modules.get(statement.module)
            bound = {} if source is None else dict(source.bound_after)
            line = bound.get(literal)
            qualified = f"{statement.module}.{literal}"
            valid = (
                self.references(qualified, literal)
                if require_keeps_name
                else self.canonical(qualified) is not None
            )
            if (
                line is not None
                and valid
                and any(bound.get(name, 0) > line for name in statement.names)
            ):
                return statement
        return None

    ENUMS: ClassVar[frozenset[str]] = frozenset(
        f"{enum.__name__}.{name}"
        for name, value in vars(enum).items()
        if isinstance(value, type)
        and issubclass(value, enum.Enum)
        and not value.__members__
    )
    """The standard enum classes a class can extend: those with no members."""

    VALUE_ENUMS: ClassVar[frozenset[str]] = frozenset(
        f"{enum.__name__}.{name}"
        for name, value in vars(enum).items()
        if isinstance(value, type)
        and issubclass(value, enum.Enum)
        and not value.__members__
        and issubclass(value, str)
    )
    """The standard enums whose members answer `==`, `hash()`, `str()` and
    `format()` as their string values do (`StrEnum`). A `(str, Enum)` mixin's
    member is equal but formats as `Enum.MEMBER`; a plain `Enum`'s is not even
    equal. No member is its string: `type()`, `repr()`, pickling and `is` still
    tell them apart."""

    STRING_ANSWERS: ClassVar[frozenset[str]] = frozenset(
        method.__name__
        for method in (str.__new__, str.__eq__, str.__hash__, str.__str__, str.__format__)
    )
    """The methods behind the answers a `VALUE_ENUMS` member shares with its
    string, and `__new__`, which decides the member's value."""

    def is_enum(self, qualified: str) -> bool:
        return self._is_enum_cached(qualified, frozenset())

    def _is_enum_cached(self, qualified: str, visiting: frozenset[str]) -> bool:
        cache: dict[str, bool] | None = self.__dict__.get("_is_enum_cache")
        if cache is None:
            cache = {}
            self.__dict__["_is_enum_cache"] = cache
        cached = cache.get(qualified)
        if cached is not None:
            return cached
        declared = self.classes.get(qualified)
        if declared is None or qualified in visiting:
            return False
        next_visiting = visiting | {qualified}
        for origin in declared.origins:
            if origin in self.ENUMS:
                cache[qualified] = True
                return True
            found = self.canonical(origin)
            if found is not None and self._is_enum_cached(found, next_visiting):
                cache[qualified] = True
                return True
        if not visiting:
            cache[qualified] = False
        return False

    def answers_as_string(
        self, qualified: str, visiting: frozenset[str] = frozenset()
    ) -> bool:
        """Whether the enum's members answer `STRING_ANSWERS` as their values do.

        Every class statement's `DeclaredClass.origins` on the way (its bases,
        and a metaclass only when the statement names one with `metaclass=`)
        is a `VALUE_ENUMS` class or a class read here that defines none of
        `STRING_ANSWERS` and answers so in turn. One overriding class anywhere
        in the bases, or one base nothing read here declares, decides the
        answer for every member through the MRO, so reaching `StrEnum` along
        one path is not enough. The metaclass a class inherits from its bases
        is not walked.
        """

        declared = self.classes.get(qualified)
        if (
            declared is None
            or qualified in visiting
            or not declared.origins
            or not self.STRING_ANSWERS.isdisjoint(declared.defines)
        ):
            return False
        return all(
            origin in self.VALUE_ENUMS
            or (
                (found := self.canonical(origin)) is not None
                and self.answers_as_string(found, visiting | {qualified})
            )
            for origin in declared.origins
        )

    def reaches(
        self,
        qualified: str,
        standard: frozenset[str],
        visiting: frozenset[str] = frozenset(),
    ) -> bool:
        """Whether the class reaches one of the `standard` classes through its bases."""

        declared = self.classes.get(qualified)
        if declared is None or qualified in visiting:
            return False
        return any(
            origin in standard
            or (
                (found := self.canonical(origin)) is not None
                and self.reaches(found, standard, visiting | {qualified})
            )
            for origin in declared.origins
        )

    def new_import(
        self,
        file_path: str,
        holding: int,
        literal: str,
        *,
        require_keeps_name: bool = True,
    ) -> str | None:
        """The scanned module a new `from module import Literal` after the file's imports can come from, or None.

        The one scanned class of that name keeps its name (when `require_keeps_name`),
        the new statement (placed after the file's last top-level import) runs before the
        statement holding the literal, and importing the owner cannot reach
        the file's module or a name of one of its half-run packages
        (`imports_back`): the import binds the class, or fails only where
        importing the owner fails anyway.
        """

        module = self.by_path.get(file_path)
        owners = self.scanned_classes.get(literal, ())
        if module is None or len(owners) != 1:
            return None
        if module.last_import < 0 or holding <= module.last_import:
            return None
        (owner,) = owners
        owner_module = owner.rpartition(".")[0]
        if owner_module == module.module_name:
            return None
        if require_keeps_name and not self.keeps_name(owner):
            return None
        if self.imports_back(owner_module, module.module_name):
            return None
        return owner_module

    def imports_back(self, owner_module: str, module_name: str) -> bool:
        """Whether importing the owner, while `module_name` runs, can meet a module not yet finished.

        When `module_name` runs, its packages have started already and are
        never run again, so the walk does not enter them. It follows every
        other scanned module the owner's imports can run (each named module,
        its packages, and each name a `from` takes that is a scanned submodule)
        and answers yes on reaching `module_name`, or a `from` statement taking
        a name that is no submodule from one of its packages: that half-run
        package may not have bound the name yet.
        """

        parts = module_name.split(".")
        running = frozenset(".".join(parts[:stop]) for stop in range(1, len(parts)))
        seen: set[str] = set()
        pending = [owner_module]
        for current in pending:
            current_parts = current.split(".")
            for stop in range(1, len(current_parts) + 1):
                runs = ".".join(current_parts[:stop])
                if runs == module_name:
                    return True
                if runs in running or runs not in self.scanned or runs in seen:
                    continue
                seen.add(runs)
                for imported, names in self.modules[runs].imported:
                    submodules = [f"{imported}.{name}" for name in names]
                    if imported in running and any(
                        submodule not in self.scanned for submodule in submodules
                    ):
                        return True
                    pending.extend((imported, *submodules))
        return False


_MISSING_CACHE_ENTRY: object = object()


@dataclass(frozen=True)
class IdentityBaselineAccumulator:
    """Mutable per-spelling index populated polymorphically by `IdentitySpelling.index_baseline_site`."""

    by_class_lit: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    by_module_lit: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    by_member_attr: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    with_compared_word: set[str] = field(default_factory=set)
    by_lookup_method: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    by_enum_lit: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    with_enum_value: set[str] = field(default_factory=set)


class IdentitySpelling(ABC):
    """How a literal in one kind of position spells an identity.

    Each position class declares its `tag`, which the site carries as its first
    detail so the join can find the position again; the class alone knows
    which declared identity its literal can spell.
    """

    tag: ClassVar[str] = ""
    rewrite_kind: ClassVar[type[IdentitySpelling]]
    """The rewrite a rewritable site of this position belongs to, one recipe per scan."""
    respects_target_import_boundary: ClassVar[bool] = False
    """Whether an unimported target module is exempt when importing it adds a cycle or third-party deps."""
    _positions_cache: ClassVar[tuple[int, dict[str, type[IdentitySpelling]]] | None] = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        IdentitySpelling._positions_cache = None

    @classmethod
    def detail(cls, *values: str) -> tuple[str, ...]:
        return (cls.tag, *(str(value) for value in values))

    @classmethod
    def rewrite(
        cls, detail: Sequence[str], identities: DeclaredIdentities, file_path: str
    ) -> ReferenceRewrite:
        """Where this site can be rewritten as its reference; most positions cannot."""

        return ReferenceRewrite.NONE

    @classmethod
    def rewrite_kind_for(
        cls, detail: Sequence[str], identities: DeclaredIdentities, file_path: str
    ) -> type[IdentitySpelling]:
        """Which scan-wide rewrite kind carries this site."""

        del detail, identities, file_path
        return cls.rewrite_kind

    @classmethod
    def spelling(cls, detail: Sequence[str]) -> str:
        """What the site writes: the literal, unless the position says otherwise."""

        return repr(detail[-1])

    @classmethod
    def _all_tagged_subclasses(cls) -> list[type[IdentitySpelling]]:
        found: list[type[IdentitySpelling]] = []
        seen: set[type[IdentitySpelling]] = set()
        pending: list[type[IdentitySpelling]] = list(cls.__subclasses__())
        while pending:
            sub = pending.pop()
            if sub in seen:
                continue
            seen.add(sub)
            if sub.tag:
                found.append(sub)
            pending.extend(sub.__subclasses__())
        return found

    @classmethod
    def positions(cls) -> dict[str, type[IdentitySpelling]]:
        cached = cls._positions_cache
        if cached is not None:
            return cached[1]
        tagged = cls._all_tagged_subclasses()
        mapping = {position.tag: position for position in tagged}
        cls._positions_cache = (len(tagged), mapping)
        return mapping

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        """Record one collected site into its per-tag baseline invalidation buckets."""

        del site, module_name, accumulator

    @classmethod
    @abstractmethod
    def resolve(
        cls, site: RestatingSite, identities: DeclaredIdentities
    ) -> ResolvedIdentity | None:
        """The identity this site's literal spells, if the scan declares it."""

        raise NotImplementedError


@dataclass(frozen=True)
class ResolvedIdentity:
    """A declared identity: what it is, and where it is declared."""

    identity: str
    declared_at: tuple[SourceLocation, ...]

    def restated_by(self, site: RestatingSite) -> RestatingSite:
        return replace(site, group=self.identity)


class DirectRewriteIdentitySpelling(IdentitySpelling):
    """Position whose rewrite requirement is carried directly in `detail[1]`."""

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        del identities, file_path
        return ReferenceRewrite(detail[1])


class ClassLiteralSpelling(IdentitySpelling):
    """Capability for IdentitySpelling positions that resolve declared class names."""

    @classmethod
    def class_literal_tags(cls) -> frozenset[str]:
        """Tags of every spelling position that can spell a declared class name."""

        return frozenset(position.tag for position in cls._all_tagged_subclasses())

    @classmethod
    def resolve(cls, site, identities):
        return identities.class_named(site.detail[-1])

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        accumulator.by_class_lit[site.detail[-1]].add(module_name)


class TypeSpelling(DirectRewriteIdentitySpelling, ClassLiteralSpelling):
    """A class name inside a quoted annotation, base, TypeVar bound or cast type."""

    tag = "type"


class LazyAnnotationSpelling(DirectRewriteIdentitySpelling, ClassLiteralSpelling):
    """A class name quoted in an annotation that only an eager interpreter needs quoted.

    The name is not bound when the annotation would run eagerly (a later class,
    an import under `if TYPE_CHECKING:`), so the quote is required unless the
    project's interpreter evaluates annotations lazily (Python 3.14 and later).
    """

    tag = "annotation"

    @classmethod
    def resolve(cls, site, identities):
        if not ReferenceRewrite.LAZY_INTERPRETER.rewritable(
            DeclaredInterpreter.of(Path(site.file_path))
        ):
            return None
        return super().resolve(site, identities)


TypeSpelling.rewrite_kind = TypeSpelling
LazyAnnotationSpelling.rewrite_kind = TypeSpelling


class WordSpelling(ClassLiteralSpelling):
    """A multi-word string passed or returned: a class's name there.

    A one-word class name (Read, Open) is also an ordinary word, so only a
    multi-word spelling is taken as naming a class outside a type position.
    A member's spelling passed along is not taken as naming it: field, column
    and wire names share those spellings by coincidence.
    """

    tag = "word"

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        return ClassNameSpelling.rewrite(detail, identities, file_path)


class ComparedWordSpelling(ClassLiteralSpelling):
    """A multi-word string compared or matched: a class's name or a family member's spelling.

    Comparing a value with the spelling asks which declaration it is; a
    one-word spelling (main, completed) is also an ordinary word, so only a
    multi-word one is taken as naming a declaration here.
    """

    tag = "compared word"

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        super().index_baseline_site(site, module_name, accumulator)
        accumulator.with_compared_word.add(module_name)

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        class_rw = ClassNameSpelling.rewrite(detail, identities, file_path)
        if class_rw is not ReferenceRewrite.NONE:
            return class_rw
        return (
            ReferenceRewrite.ANY_INTERPRETER
            if identities.member_spelling_reference(detail, file_path) is not None
            else ReferenceRewrite.NONE
        )

    @classmethod
    def rewrite_kind_for(cls, detail, identities, file_path):
        if ClassNameSpelling.rewrite(detail, identities, file_path) is not ReferenceRewrite.NONE:
            return ClassNameSpelling
        return MemberSpelling

    @classmethod
    def resolve(cls, site, identities):
        literal = site.detail[-1]
        return identities.class_named(literal) or identities.member_named(literal)


class ClassNameSpelling(ClassLiteralSpelling):
    """A string compared with a `__name__` or `__qualname__`: a class name, one word or more.

    Every value position that can hold a class name (this one, a passed or
    returned word, a compared word) carries what the literal's name is where
    the literal runs (`IdentityPositions.class_reference`): the qualified name
    it is bound to, or, where the file binds the name nowhere, the index of the
    top-level statement holding the literal. `Name.__name__` can stand there
    when the binding reaches a scanned class that keeps its name, or when a
    `from` statement before it can import such a class
    (`ClassNameOwners.importable`), or a new `from` statement after the file's
    imports can (`ClassNameOwners.new_import`).
    """

    tag = "class name"

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        binding, holding, literal = detail[-3:]
        owners = identities.class_names
        if binding and owners.references(binding, literal):
            return ReferenceRewrite.ANY_INTERPRETER
        if not holding:
            return ReferenceRewrite.NONE
        module = owners.by_path.get(file_path)
        uniform = None if module is None else module.names.uniform_from_by_name.get(literal)
        statement = owners.importable(file_path, int(holding), literal)
        if statement is not None:
            target = owners.canonical(f"{statement.module}.{literal}")
            if uniform is None or owners.canonical(uniform) == target:
                return ReferenceRewrite.ANY_INTERPRETER
        created = owners.new_import(file_path, int(holding), literal)
        if created is not None:
            target = owners.canonical(f"{created}.{literal}")
            if uniform is None or owners.canonical(uniform) == target:
                return ReferenceRewrite.ANY_INTERPRETER
        return ReferenceRewrite.NONE


@dataclass(frozen=True)
class Receiver:
    """What a site knows about the object an attribute is read from.

    `name` is the receiver's last segment (a class when the scan declares one of
    that name); `class_object` and `instance` are the class an enclosing
    parameter annotation declares it to be (`type[C]`, or `C`), or empty.
    """

    text: str
    name: str
    class_object: str
    instance: str

    def detail(self) -> tuple[str, ...]:
        return (self.text, self.name, self.class_object, self.instance)

    @classmethod
    def from_detail(cls, detail: Sequence[str]) -> Receiver:
        text, name, class_object, instance = detail
        return cls(text, name, class_object, instance)


class MemberAttributeSpelling(IdentitySpelling):
    """Spelling position indexed by the family member attribute in `detail[1]`."""

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        accumulator.by_member_attr[site.detail[1]].add(module_name)


class MemberSpelling(MemberAttributeSpelling):
    """A string compared or matched with `x.attribute`, where the attribute is a family's member spelling."""

    tag = "member"

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        return (
            ReferenceRewrite.ANY_INTERPRETER
            if identities.member_spelling_reference(detail, file_path) is not None
            else ReferenceRewrite.NONE
        )

    @classmethod
    def resolve(cls, site, identities):
        _tag, attribute, *receiver, _holding, literal = site.detail
        found = identities.member_attribute(attribute, Receiver.from_detail(receiver))
        return None if found is None else found.spelled(literal)


class FlattenedSpelling(MemberAttributeSpelling):
    """A family member's keyword spelling read off a class or object and passed or returned as text."""

    tag = "flattened"

    @classmethod
    def spelling(cls, detail):
        _tag, attribute, text, *_receiver = detail
        return f"{text}.{attribute}"

    @classmethod
    def resolve(cls, site, identities):
        _tag, attribute, *receiver = site.detail
        read = Receiver.from_detail(receiver)
        found = identities.member_attribute(attribute, read)
        if found is None:
            return None
        resolved = identities.resolved_class(read)
        if resolved:
            own = tuple(
                location for _value, location in identities.own_spellings(resolved, found)
            )
            if not own and resolved in identities.classes:
                own = identities.classes[resolved]
            declared_at = own[:LISTED_DECLARATIONS]
        else:
            declared_at = ()
        return found.read_off(
            read.text,
            identities.reads_any_member(read, found),
            declared_at=declared_at,
        )


class ModuleSpelling(DirectRewriteIdentitySpelling):
    """A dotted module name given to an importer, `sys.modules`, or an interpreter's `-m`."""

    tag = "module"
    respects_target_import_boundary = True

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        accumulator.by_module_lit[site.detail[-1]].add(module_name)

    @classmethod
    def resolve(cls, site, identities):
        return identities.module_named(site.detail[-1])


ModuleSpelling.rewrite_kind = ModuleSpelling
ClassNameSpelling.rewrite_kind = ClassNameSpelling
WordSpelling.rewrite_kind = ClassNameSpelling
ComparedWordSpelling.rewrite_kind = ClassNameSpelling
MemberSpelling.rewrite_kind = MemberSpelling


class LookupSpelling(IdentitySpelling):
    """A string passed to a family's classmethod that returns the member it names.

    The member is the receiver's own: one of its descendants spelled so. A test
    of the lookup itself is no site (`IdentityPositions.tests_the_decoder`).

    The call is the member class, so the class can stand where it stands: the
    one difference is that a lookup first acquires every declaration of the
    family, which only a scope that also enumerates the family can see. The
    detail carries the holding statement and the attributes the call's scope
    reads off the receiver; a read of an enumerator (`DeclaredClass.enumerators`
    or the registry) keeps the lookup.
    """

    tag = "lookup"
    REGISTRY: ClassVar[str] = "__registry__"

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        accumulator.by_lookup_method[site.detail[2]].add(module_name)

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        _tag, receiver, _method, holding, reads, literal = detail
        if not holding or identities.enumerates(receiver, frozenset(reads.split(","))):
            return ReferenceRewrite.NONE
        member = identities.own_member(receiver, literal)
        if member is None or identities.class_import(file_path, int(holding), member) is None:
            return ReferenceRewrite.NONE
        return ReferenceRewrite.ANY_INTERPRETER

    @classmethod
    def resolve(cls, site, identities):
        _tag, receiver, method, _holding, _reads, literal = site.detail
        return identities.member_looked_up(receiver, method, literal)


LookupSpelling.rewrite_kind = LookupSpelling


class EnumValueSpelling(IdentitySpelling):
    """A string in a position a declaration types as an enum, equal to one of its members' values.

    The position is the enum's by declaration: an annotated assignment or field
    (`x: E = "a"`, through `ClassVar[...]` or `Final[...]`), a parameter
    default, a `return` in a function declared `-> E`, or a comparison or match
    against a parameter declared `E` that its function never rebinds. The
    literal then restates that member. `E.MEMBER` replaces it only where the
    member answers `==`, `hash()`, `str()` and `format()` as the string does
    (`ClassNameOwners.answers_as_string`); for any other enum the finding stands
    and no rewrite is offered. The rewrite does change `type()`, `repr()`,
    pickling and `is` on the value, to the member the declaration already says
    the position holds. Equal text in a position nothing types as the enum is
    no site: equal values are not one owner. The detail carries the holding
    statement's index and the name the declaration types it by.
    """

    tag = "enum value"

    @classmethod
    def index_baseline_site(
        cls,
        site: RestatingSite,
        module_name: str,
        accumulator: IdentityBaselineAccumulator,
    ) -> None:
        accumulator.by_enum_lit[site.detail[-1]].add(module_name)
        accumulator.with_enum_value.add(module_name)

    @classmethod
    def rewrite(cls, detail, identities, file_path):
        _tag, holding, name, literal = detail
        member = identities.typed_member(file_path, name, literal)
        if not holding or member is None:
            return ReferenceRewrite.NONE
        if not identities.class_names.answers_as_string(member.enum):
            return ReferenceRewrite.NONE
        if not identities.binds(file_path, int(holding), name):
            return ReferenceRewrite.NONE
        return ReferenceRewrite.ANY_INTERPRETER

    @classmethod
    def resolve(cls, site, identities):
        _tag, _holding, name, literal = site.detail
        member = identities.typed_member(site.file_path, name, literal)
        return None if member is None else member.resolved()


EnumValueSpelling.rewrite_kind = EnumValueSpelling


@dataclass(frozen=True)
class EnumMember:
    """One enum member whose value is a string: the enum's qualified name, the member's name, and where the enum is declared."""

    enum: str
    member: str
    declared_at: SourceLocation

    @staticmethod
    def names_member(name: str) -> bool:
        """Whether a name an enum body binds becomes a member.

        `enum` reserves `_sunder_` and `__dunder__` names (`_ignore_`,
        `__module__`) and leaves a private `__name` a plain attribute, so a
        string bound to one is no member's value.
        """

        return not name.startswith("__") and not (
            name.startswith("_") and name.endswith("_")
        )

    def resolved(self) -> ResolvedIdentity:
        return ResolvedIdentity(
            f"enum member `{self.enum.rpartition('.')[2]}.{self.member}`",
            (self.declared_at,),
        )


# A finding names this many declaring sites of one identity.
LISTED_DECLARATIONS = 4


@dataclass(frozen=True)
class MemberSpellings:
    """A class keyword or constant whose explicit values are distinct among the siblings declaring it.

    `families` are the sibling groups, each under the base its members share,
    with the explicit values and their classes; `family_bases` are the
    classes below which it names members: the bases of those siblings, the
    classes whose `__init_subclass__` consumes it, and the classes that declare
    it as a `ClassVar` slot. A keyword may also be derived
    by the class machinery, so any spelling compared with it names a member; a
    class constant names one only by an explicit value.
    """

    attribute: str
    families: tuple[tuple[str, tuple[tuple[str, SourceLocation], ...]], ...]
    family_bases: frozenset[str]
    declared_by_keyword: bool
    slotted: bool
    declared_at: tuple[SourceLocation, ...]

    @cached_property
    def members(self) -> tuple[tuple[str, SourceLocation], ...]:
        """Every family's explicit values with their classes."""

        return tuple(
            dict.fromkeys(member for _base, group in self.families for member in group)
        )

    @cached_property
    def member_set(self) -> frozenset[tuple[str, SourceLocation]]:
        return frozenset(self.members)

    @cached_property
    def member_values(self) -> frozenset[str]:
        return frozenset(value for value, _location in self.members)

    def families_spelling(
        self, literals: Iterable[str]
    ) -> tuple[tuple[str, tuple[tuple[str, SourceLocation], ...]], ...]:
        """The families that spell at least one of the literals."""

        wanted = frozenset(literals)
        return tuple(
            (base, group)
            for base, group in self.families
            if any(value in wanted for value, _location in group)
        )

    @property
    def identity(self) -> str:
        return f"the `{self.attribute}` spelling of a family member"

    CODEC_BOUNDARY = (
        " (codec boundary: needs judgment — the one wire decode may spell the tag)"
    )

    def read_off(
        self,
        receiver: str,
        any_member: bool,
        *,
        declared_at: tuple[SourceLocation, ...] | None = None,
    ) -> ResolvedIdentity | None:
        """A keyword spelling read as text; a class constant read is only a value.

        Reading it off one named member restates that member. Reading it off
        whichever member arrives (a receiver typed by the family's base, or not
        typed) is what a codec does at its boundary, so the finding says it
        needs judgment.
        """

        if not self.declared_by_keyword:
            return None
        boundary = self.CODEC_BOUNDARY if any_member else ""
        return ResolvedIdentity(
            f"{self.identity}, read off `{receiver}` as text{boundary}",
            self.declared_at[:LISTED_DECLARATIONS] if declared_at is None else declared_at,
        )

    def spelled(self, literal: str) -> ResolvedIdentity | None:
        return self.spelled_among(literal, self.members)

    def spelled_among(
        self, literal: str, members: tuple[tuple[str, SourceLocation], ...]
    ) -> ResolvedIdentity | None:
        """The member `literal` spells among `members`: one family's, or every family's."""

        named = tuple(
            dict.fromkeys(location for value, location in members if value == literal)
        )
        if not named and not self.declared_by_keyword:
            return None
        who = (
            " and ".join(f"`{location.symbol}`" for location in named)
            if named
            else "a member whose spelling the family derives"
        )
        return ResolvedIdentity(
            f"{self.identity} {literal!r} ({who})",
            (named or self.declared_at)[:LISTED_DECLARATIONS],
        )


@dataclass(frozen=True)
class _DeclaredIdentitiesBaseline:
    by_path: dict[str, ModuleDeclarations]
    identities: DeclaredIdentities
    path_order: dict[str, int]
    paths_by_class_name: dict[str, tuple[str, ...]]


@ScanCache.cached
def _base_declared_identities_slot() -> list[_DeclaredIdentitiesBaseline | None]:
    return [None]


def _build_declared_identities_baseline(
    modules: Sequence[ModuleDeclarations], identities: DeclaredIdentities
) -> _DeclaredIdentitiesBaseline:
    by_path: dict[str, ModuleDeclarations] = {}
    path_order: dict[str, int] = {}
    paths_by_name: dict[str, list[str]] = defaultdict(list)
    for idx, mod in enumerate(modules):
        by_path[mod.file_path] = mod
        path_order[mod.file_path] = idx
        seen_in_mod: set[str] = set()
        for declared in mod.classes:
            if declared.name not in seen_in_mod:
                seen_in_mod.add(declared.name)
                paths_by_name[declared.name].append(mod.file_path)
    return _DeclaredIdentitiesBaseline(
        by_path=by_path,
        identities=identities,
        path_order=path_order,
        paths_by_class_name={k: tuple(v) for k, v in paths_by_name.items()},
    )


@dataclass(frozen=True)
class DeclaredIdentities:
    """Every identity the scan declares: classes, modules, member spellings, lookups and enum values.

    `enum_values` are the string values of the members of every enum the scan
    reads, its own and the installed ones `ClassNameOwners` reads for it; a
    literal names one only in a position typed as its enum (`typed_member`).
    """

    classes: dict[str, tuple[SourceLocation, ...]]
    modules: dict[str, SourceLocation]
    members: dict[str, MemberSpellings]
    lookups: dict[str, tuple[str, ...]]
    bases: dict[str, tuple[str, ...]]
    instance_attributes: dict[str, frozenset[str]]
    class_names: ClassNameOwners
    enumerators: dict[str, tuple[str, ...]] = field(default_factory=dict)
    enum_values: dict[str, tuple[EnumMember, ...]] = field(default_factory=dict)
    carriers: dict[tuple[str, str, str], tuple[str, ...]] = field(default_factory=dict)
    covered: dict[tuple[str, str, str], tuple[tuple[str, str], ...]] = field(
        default_factory=dict
    )
    rewritten_files: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_projection_groups(
        cls, groups: Mapping[type, Sequence[object]]
    ) -> DeclaredIdentities:
        """The scan's declared identities, out of its projections grouped by family."""

        return cls.from_modules(DeclaredIdentityFamily.modules_in(groups))

    @classmethod
    def from_modules(cls, modules: Iterable[ModuleDeclarations]) -> DeclaredIdentities:
        modules = tuple(modules)
        base_entry: _DeclaredIdentitiesBaseline | None = None
        if ScanCache.active() is not None:
            slot = _base_declared_identities_slot()
            base_entry = slot[0]
            if base_entry is not None:
                base_by_path = base_entry.by_path
                base_identities = base_entry.identities
                changed_mods: list[ModuleDeclarations] = []
                cur_paths: set[str] = set()
                for m in modules:
                    cur_paths.add(m.file_path)
                    old_m = base_by_path.get(m.file_path)
                    if old_m is m:
                        continue
                    if old_m is not None and (
                        old_m.module_name,
                        old_m.classes,
                        old_m.imports,
                        old_m.star_imports,
                        old_m.renamed,
                        old_m.imported,
                    ) == (
                        m.module_name,
                        m.classes,
                        m.imports,
                        m.star_imports,
                        m.renamed,
                        m.imported,
                    ):
                        continue
                    changed_mods.append(m)
                removed_paths = (
                    frozenset()
                    if len(cur_paths) == len(base_by_path)
                    and not any(m.file_path not in base_by_path for m in changed_mods)
                    else frozenset(p for p in base_by_path if p not in cur_paths)
                )
                if not changed_mods and not removed_paths:
                    return base_identities
                if len(changed_mods) + len(removed_paths) <= 64:
                    return cls._incremental_from_modules(
                        modules, base_entry, changed_mods, removed_paths
                    )
        class_names = ClassNameOwners.from_modules(modules)
        classes: dict[str, list[SourceLocation]] = defaultdict(list)
        module_locations: dict[str, SourceLocation] = {}
        siblings: dict[tuple[str, str, bool], list[tuple[str, SourceLocation]]] = (
            defaultdict(list)
        )
        consumers: dict[str, list[SourceLocation]] = defaultdict(list)
        slots: dict[str, list[SourceLocation]] = defaultdict(list)
        lookups: dict[str, set[str]] = defaultdict(set)
        enumerators: dict[str, set[str]] = defaultdict(set)
        bases: dict[str, set[str]] = defaultdict(set)
        instance_attributes: dict[str, set[str]] = defaultdict(set)
        explicit: list[tuple[str, str, SourceLocation]] = []
        for module in modules:
            module_locations[module.module_name] = SourceLocation(
                module.file_path, 1, module.module_name
            )
            for declared in module.classes:
                location = SourceLocation(
                    module.file_path, declared.line, declared.name
                )
                classes[declared.name].append(location)
                lookups[declared.name].update(declared.lookups)
                enumerators[declared.name].update(declared.enumerators)
                bases[declared.name].update(declared.base_names)
                instance_attributes[declared.name].update(declared.instance_attributes)
                for keyword in declared.consumed_keywords:
                    consumers[keyword].append(location)
                for slot in declared.slots:
                    slots[slot].append(location)
                for by_keyword, spellings in (
                    (True, declared.keywords),
                    (False, declared.constants),
                ):
                    for attribute, value in spellings:
                        explicit.append((attribute, value, location))
                        for base in declared.base_names:
                            siblings[(attribute, base, by_keyword)].append(
                                (value, location)
                            )
        families: dict[
            str, list[tuple[str, tuple[tuple[str, SourceLocation], ...]]]
        ] = defaultdict(list)
        family_bases: dict[str, set[str]] = defaultdict(set)
        keyword_attributes: set[str] = set(consumers)
        for (attribute, base, by_keyword), group in siblings.items():
            values = [value for value, _location in group]
            if (
                len(values) >= 2
                and len(set(values)) == len(values)
                and not cls.protocol_name(attribute)
            ):
                families[attribute].append((base, tuple(group)))
                family_bases[attribute].add(base)
                if by_keyword:
                    keyword_attributes.add(attribute)
        for declaring_by_attribute in (consumers, slots):
            for attribute, declaring in declaring_by_attribute.items():
                if cls.protocol_name(attribute):
                    continue
                family_bases[attribute].update(
                    location.symbol for location in declaring
                )
        built = cls(
            classes={name: tuple(found) for name, found in classes.items()},
            modules=module_locations,
            members={
                attribute: MemberSpellings(
                    attribute=attribute,
                    families=tuple(families[attribute]),
                    family_bases=frozenset(found),
                    declared_by_keyword=attribute in keyword_attributes,
                    slotted=attribute in slots,
                    declared_at=(
                        *consumers.get(attribute, ()),
                        *slots.get(attribute, ()),
                        *(
                            location
                            for _base, group in families[attribute]
                            for _value, location in group
                        ),
                    ),
                )
                for attribute, found in family_bases.items()
            },
            lookups={name: tuple(sorted(found)) for name, found in lookups.items()},
            bases={name: tuple(sorted(found)) for name, found in bases.items()},
            instance_attributes={
                name: frozenset(found) for name, found in instance_attributes.items()
            },
            class_names=class_names,
            enumerators={name: tuple(sorted(found)) for name, found in enumerators.items()},
            enum_values=cls.enum_values_of(class_names),
        ).with_family_values((*explicit, *class_names.derived_spellings()))
        if ScanCache.active() is not None and len(modules) >= 20:
            slot = _base_declared_identities_slot()
            if slot[0] is None:
                slot[0] = _build_declared_identities_baseline(modules, built)
        return built

    @classmethod
    def _incremental_from_modules(
        cls,
        modules: tuple[ModuleDeclarations, ...],
        base_entry: _DeclaredIdentitiesBaseline,
        changed_mods: list[ModuleDeclarations],
        removed_paths: frozenset[str],
    ) -> DeclaredIdentities:
        base_id = base_entry.identities
        base_by_path = base_entry.by_path
        class_names = ClassNameOwners.from_modules(modules)
        cur_by_path = {m.file_path: m for m in modules}
        path_order = {m.file_path: idx for idx, m in enumerate(modules)}

        # Identify affected class names and check whether member spellings can change.
        affected_names: set[str] = set()
        members_may_change = bool(removed_paths)
        for path in removed_paths:
            for declared in base_by_path[path].classes:
                affected_names.add(declared.name)
        for mod in changed_mods:
            old_mod = base_by_path.get(mod.file_path)
            if old_mod is None:
                members_may_change = True
            else:
                if len(old_mod.classes) != len(mod.classes) or any(
                    (
                        oc.name != nc.name
                        or oc.line != nc.line
                        or oc.base_names != nc.base_names
                        or oc.keywords != nc.keywords
                        or oc.consumed_keywords != nc.consumed_keywords
                        or oc.slots != nc.slots
                        or oc.constants != nc.constants
                        or oc.unnamed_keywords != nc.unnamed_keywords
                        or oc.origins != nc.origins
                        or oc.top_level != nc.top_level
                    )
                    for oc, nc in zip(old_mod.classes, mod.classes, strict=True)
                ):
                    members_may_change = True
                for declared in old_mod.classes:
                    affected_names.add(declared.name)
            for declared in mod.classes:
                affected_names.add(declared.name)

        classes = dict(base_id.classes)
        lookups = dict(base_id.lookups)
        enumerators = dict(base_id.enumerators)
        bases = dict(base_id.bases)
        instance_attributes = dict(base_id.instance_attributes)

        changed_by_name: dict[str, list[str]] = defaultdict(list)
        for mod in changed_mods:
            seen_local: set[str] = set()
            for declared in mod.classes:
                if declared.name not in seen_local:
                    seen_local.add(declared.name)
                    changed_by_name[declared.name].append(mod.file_path)

        for cname in affected_names:
            cand_paths: set[str] = set()
            for p in base_entry.paths_by_class_name.get(cname, ()):
                if p in cur_by_path:
                    cand_paths.add(p)
            cand_paths.update(changed_by_name.get(cname, ()))
            ordered_paths = sorted(cand_paths, key=path_order.__getitem__)
            c_locs: list[SourceLocation] = []
            c_lookups: set[str] = set()
            c_enums: set[str] = set()
            c_bases: set[str] = set()
            c_inst: set[str] = set()
            for p in ordered_paths:
                mod = cur_by_path[p]
                for declared in mod.classes:
                    if declared.name == cname:
                        c_locs.append(
                            SourceLocation(mod.file_path, declared.line, declared.name)
                        )
                        c_lookups.update(declared.lookups)
                        c_enums.update(declared.enumerators)
                        c_bases.update(declared.base_names)
                        c_inst.update(declared.instance_attributes)
            if c_locs:
                classes[cname] = tuple(c_locs)
                lookups[cname] = tuple(sorted(c_lookups))
                enumerators[cname] = tuple(sorted(c_enums))
                bases[cname] = tuple(sorted(c_bases))
                instance_attributes[cname] = frozenset(c_inst)
            else:
                classes.pop(cname, None)
                lookups.pop(cname, None)
                enumerators.pop(cname, None)
                bases.pop(cname, None)
                instance_attributes.pop(cname, None)

        module_locations = dict(base_id.modules)
        for path in removed_paths:
            module_locations.pop(base_by_path[path].module_name, None)
        for mod in changed_mods:
            old_mod = base_by_path.get(mod.file_path)
            if old_mod is not None and old_mod.module_name != mod.module_name:
                module_locations.pop(old_mod.module_name, None)
            module_locations[mod.module_name] = SourceLocation(
                mod.file_path, 1, mod.module_name
            )

        enum_values = cls.enum_values_of(class_names)

        if not members_may_change:
            return cls(
                classes=classes,
                modules=module_locations,
                members=base_id.members,
                lookups=lookups,
                bases=bases,
                instance_attributes=instance_attributes,
                class_names=class_names,
                enumerators=enumerators,
                enum_values=enum_values,
            )

        siblings: dict[tuple[str, str, bool], list[tuple[str, SourceLocation]]] = (
            defaultdict(list)
        )
        consumers: dict[str, list[SourceLocation]] = defaultdict(list)
        slots: dict[str, list[SourceLocation]] = defaultdict(list)
        explicit: list[tuple[str, str, SourceLocation]] = []
        for module in modules:
            for declared in module.classes:
                if (
                    not declared.consumed_keywords
                    and not declared.slots
                    and not declared.keywords
                    and not declared.constants
                ):
                    continue
                location = SourceLocation(
                    module.file_path, declared.line, declared.name
                )
                for keyword in declared.consumed_keywords:
                    consumers[keyword].append(location)
                for slot_name in declared.slots:
                    slots[slot_name].append(location)
                for by_keyword, spellings in (
                    (True, declared.keywords),
                    (False, declared.constants),
                ):
                    for attribute, value in spellings:
                        explicit.append((attribute, value, location))
                        for base in declared.base_names:
                            siblings[(attribute, base, by_keyword)].append(
                                (value, location)
                            )
        families: dict[
            str, list[tuple[str, tuple[tuple[str, SourceLocation], ...]]]
        ] = defaultdict(list)
        family_bases: dict[str, set[str]] = defaultdict(set)
        keyword_attributes: set[str] = set(consumers)
        for (attribute, base, by_keyword), group in siblings.items():
            values = [value for value, _location in group]
            if (
                len(values) >= 2
                and len(set(values)) == len(values)
                and not cls.protocol_name(attribute)
            ):
                families[attribute].append((base, tuple(group)))
                family_bases[attribute].add(base)
                if by_keyword:
                    keyword_attributes.add(attribute)
        for declaring_by_attribute in (consumers, slots):
            for attribute, declaring in declaring_by_attribute.items():
                if cls.protocol_name(attribute):
                    continue
                family_bases[attribute].update(
                    location.symbol for location in declaring
                )
        return cls(
            classes=classes,
            modules=module_locations,
            members={
                attribute: MemberSpellings(
                    attribute=attribute,
                    families=tuple(families[attribute]),
                    family_bases=frozenset(found),
                    declared_by_keyword=attribute in keyword_attributes,
                    slotted=attribute in slots,
                    declared_at=(
                        *consumers.get(attribute, ()),
                        *slots.get(attribute, ()),
                        *(
                            location
                            for _base, group in families[attribute]
                            for _value, location in group
                        ),
                    ),
                )
                for attribute, found in family_bases.items()
            },
            lookups=lookups,
            bases=bases,
            instance_attributes=instance_attributes,
            class_names=class_names,
            enumerators=enumerators,
            enum_values=enum_values,
        ).with_family_values((*explicit, *class_names.derived_spellings()))

    @staticmethod
    def enum_values_of(owners: ClassNameOwners) -> dict[str, tuple[EnumMember, ...]]:
        found: dict[str, list[EnumMember]] = defaultdict(list)
        for qualified, declared in owners.classes.items():
            if not declared.constants or not owners.is_enum(qualified):
                continue
            module = owners.modules[qualified.rpartition(".")[0]]
            location = SourceLocation(module.file_path, declared.line, declared.name)
            for member, value in declared.constants:
                if EnumMember.names_member(member):
                    found[value].append(EnumMember(qualified, member, location))
        return {value: tuple(members) for value, members in found.items()}

    def enum_named(self, file_path: str, name: str) -> str:
        """The enum a name the file binds at top level resolves to, or empty."""

        module = self.class_names.by_path.get(file_path)
        bound = None if module is None else module.names.by_name.get(name)
        if bound is None:
            return ""
        found = self.class_names.canonical(bound[1])
        return found if found is not None and self.class_names.is_enum(found) else ""

    def typed_member(self, file_path: str, name: str, literal: str) -> EnumMember | None:
        """The member of the enum `name` resolves to in the file whose value the literal is."""

        enum = self.enum_named(file_path, name)
        return next(
            (
                member
                for member in self.enum_values.get(literal, ())
                if enum and member.enum == enum
            ),
            None,
        )

    def binds(self, file_path: str, holding: int, name: str) -> bool:
        """Whether `name` is bound to its enum where the top-level statement `holding` runs."""

        module = self.class_names.by_path.get(file_path)
        if module is None:
            return False
        binding, _unbound = module.names.reference(holding, name)
        return bool(binding) and self.class_names.canonical(binding) == self.enum_named(
            file_path, name
        )

    def with_family_values(
        self, explicit: Iterable[tuple[str, str, SourceLocation]]
    ) -> DeclaredIdentities:
        """Every explicit or derived value of a keyword or slot spelling on a class of its family names that member.

        A family that consumes a keyword, or declares a slot every subclass fills,
        declares the spelling per member, so a member that declares one alone
        among its siblings still names itself; a family whose rule derives the
        spelling (`ClassNameOwners.derived_spellings`) names every member by it.
        """

        added: dict[str, dict[str, list[tuple[str, SourceLocation]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for attribute, value, location in explicit:
            spellings = self.members.get(attribute)
            if (
                spellings is not None
                and (spellings.declared_by_keyword or spellings.slotted)
                and (value, location) not in spellings.member_set
                and (base := self.family_base(location.symbol, spellings)) is not None
            ):
                added[attribute][base].append((value, location))
        return replace(
            self,
            members={
                attribute: replace(
                    spellings,
                    families=(
                        *spellings.families,
                        *(
                            (base, tuple(group))
                            for base, group in added.get(attribute, {}).items()
                        ),
                    ),
                )
                for attribute, spellings in self.members.items()
            },
        )

    @staticmethod
    def protocol_name(name: str) -> bool:
        """A dunder name belongs to Python's or a framework's protocol, not to a family.

        `__registry_key__ = "kind"` configures the registry machinery, and a
        literal `"__registry_key__"` names that protocol slot; neither is a
        member's spelling, whatever family happens to hold the same text.
        """

        return len(name) > 4 and name.startswith("__") and name.endswith("__")

    def member_named(self, literal: str) -> ResolvedIdentity | None:
        """The family member whose explicit spelling the literal is."""

        if self.protocol_name(literal):
            return None
        for spellings in self.members.values():
            if literal in spellings.member_values:
                return spellings.spelled(literal)
        return None

    def class_named(self, name: str) -> ResolvedIdentity | None:
        declared = self.classes.get(name)
        if declared is None:
            return None
        return ResolvedIdentity(f"class `{name}`", declared[:LISTED_DECLARATIONS])

    def module_named(self, name: str) -> ResolvedIdentity | None:
        declared = self.modules.get(name)
        if declared is None:
            return None
        return ResolvedIdentity(f"module `{name}`", (declared,))

    @cached_property
    def all_lookup_methods(self) -> frozenset[str]:
        return frozenset(
            method for methods in self.lookups.values() for method in methods
        )

    @cached_property
    def all_instance_attribute_names(self) -> frozenset[str]:
        return frozenset(
            attr for attrs in self.instance_attributes.values() for attr in attrs
        )

    def ancestors(self, name: str) -> tuple[str, ...]:
        """The class and every scanned class it inherits from, by name."""

        cache: dict[str, tuple[str, ...]] | None = self.__dict__.get("_ancestors_cache")
        if cache is None:
            cache = {}
            self.__dict__["_ancestors_cache"] = cache
        cached = cache.get(name)
        if cached is not None:
            return cached
        found = {name: None}
        frontier = [name]
        for current in frontier:
            for base in self.bases.get(current, ()):
                if base not in found:
                    found[base] = None
                    frontier.append(base)
        result = tuple(found)
        cache[name] = result
        return result

    def family_base(self, name: str, spellings: MemberSpellings) -> str | None:
        """The nearest class, the class itself or an ancestor, below which the spelling names members."""

        return next(
            (
                ancestor
                for ancestor in self.ancestors(name)
                if ancestor in spellings.family_bases
            ),
            None,
        )

    def in_family(self, name: str, spellings: MemberSpellings) -> bool:
        return self.family_base(name, spellings) is not None

    def per_object(self, name: str, attribute: str) -> bool:
        """Whether the class or an ancestor declares the attribute as per-object state."""

        return any(
            attribute in self.instance_attributes.get(ancestor, ())
            for ancestor in self.ancestors(name)
        )

    def member_attribute(
        self, attribute: str, receiver: Receiver
    ) -> MemberSpellings | None:
        """The family spelling `receiver.attribute` reads, when the receiver's declared type says so.

        A class named directly, or a parameter annotated `type[C]`, reads the
        class's own spelling; a parameter annotated `C` reads it unless C declares
        the attribute as per-object state; a receiver of no declared type reads
        a family spelling only if no class anywhere declares that name as
        per-object state.
        """

        spellings = self.members.get(attribute)
        if spellings is None:
            return None
        for class_object in (receiver.name, receiver.class_object):
            if class_object in self.classes:
                return spellings if self.in_family(class_object, spellings) else None
        if receiver.instance in self.classes:
            return (
                spellings
                if self.in_family(receiver.instance, spellings)
                and not self.per_object(receiver.instance, attribute)
                else None
            )
        if attribute in self.all_instance_attribute_names:
            return None
        return spellings if spellings.members else None

    def resolved_class(self, receiver: Receiver) -> str:
        """The scanned class the receiver is, or is an instance of, by its declared type."""

        return next(
            (
                name
                for name in (receiver.name, receiver.class_object, receiver.instance)
                if name in self.classes
            ),
            "",
        )

    def reads_any_member(self, receiver: Receiver, spellings: MemberSpellings) -> bool:
        """Whether the receiver is whichever member arrives rather than one named member."""

        resolved = self.resolved_class(receiver)
        return not resolved or resolved in spellings.family_bases

    def own_spellings(
        self, receiver: str, spellings: MemberSpellings
    ) -> tuple[tuple[str, SourceLocation], ...]:
        """The spellings, explicit or derived, of the members below `receiver`:
        the classes its lookup can return."""

        if not self.in_family(receiver, spellings):
            return ()
        return tuple(
            (value, location)
            for value, location in spellings.members
            if receiver in self.ancestors(location.symbol)
        )

    def own_members(self, receiver: str) -> Iterator[tuple[str, SourceLocation]]:
        for spellings in self.members.values():
            yield from self.own_spellings(receiver, spellings)

    def own_member(self, receiver: str, literal: str) -> str | None:
        """The one scanned class below `receiver` that `literal` spells, qualified."""

        found = {
            f"{module.module_name}.{location.symbol}"
            for value, location in self.own_members(receiver)
            if value == literal
            and (module := self.class_names.by_path.get(location.file_path)) is not None
        }
        return next(iter(found)) if len(found) == 1 else None

    def enumerates(self, receiver: str, reads: frozenset[str]) -> bool:
        """Whether a scope reading `reads` off `receiver` lists the family: its
        registry, or a classmethod returning a collection of its members."""

        listing = {
            LookupSpelling.REGISTRY,
            *(
                name
                for ancestor in self.ancestors(receiver)
                for name in self.enumerators.get(ancestor, ())
            ),
        }
        return not reads.isdisjoint(listing)

    def _keyword_exposed_as_attribute(self, qualified: str, attribute: str) -> bool:
        """Whether a class keyword `attribute` on `qualified` is proved to be stored as `Class.<attribute>`."""

        owners = self.class_names
        seen: set[str] = set()
        frontier = [qualified]
        while frontier:
            current = frontier.pop()
            if current in seen:
                continue
            seen.add(current)
            declared = owners.classes.get(current)
            if declared is None:
                continue
            if attribute in declared.stored_keywords:
                return True
            declared_family_name = DeclaredFamily.__name__
            if attribute == "declared_name" and any(
                origin == declared_family_name
                or origin.endswith(f".{declared_family_name}")
                for origin in declared.origins
            ):
                return True
            frontier.extend(owners.parents(current))
        module_name = qualified.rpartition(".")[0]
        module = owners.modules.get(module_name)
        if module is not None:
            for derived in DeclaredRoot.derived_spellings_for(Path(module.file_path)):
                if derived.spelling == attribute and owners.member_affix(qualified, derived):
                    return True
        return False

    def proves_member_attribute(
        self, qualified: str, attribute: str, literal: str
    ) -> bool:
        """Whether `Class.<attribute> == literal` is proved at runtime for scanned `qualified`."""

        declared = self.class_names.classes.get(qualified)
        if (
            declared is None
            or not declared.top_level
            or self.class_names.is_enum(qualified)
        ):
            return False
        is_dataclass = any(
            d == "dataclass" or d.endswith(".dataclass") for d in declared.decorators
        )
        const_pool = declared.class_constants if is_dataclass else declared.constants
        if (attribute, literal) in const_pool:
            return True
        if (attribute, literal) in declared.keywords and self._keyword_exposed_as_attribute(
            qualified, attribute
        ):
            return True
        module_name = qualified.rpartition(".")[0]
        module = self.class_names.modules.get(module_name)
        if module is not None:
            for derived in DeclaredRoot.derived_spellings_for(Path(module.file_path)):
                if derived.spelling == attribute and any(
                    derived.of(declared.name, affix) == literal
                    for affix in self.class_names.member_affix(qualified, derived)
                ):
                    return True
        return False

    def _resolve_single_class_owner(
        self,
        pairs: set[tuple[str, str]],
        literal: str,
        subject_attr: str,
    ) -> tuple[str, str] | None:
        """Select a unique `(attribute, qualified)` when every match belongs to one class."""

        if not pairs:
            return None
        if len(pairs) == 1:
            return next(iter(pairs))
        classes = {qualified for _attr, qualified in pairs}
        if len(classes) != 1:
            return None
        (qualified,) = classes
        if subject_attr and (subject_attr, qualified) in pairs:
            return (subject_attr, qualified)
        proved = [
            (attr, qual)
            for attr, qual in pairs
            if self.proves_member_attribute(qual, attr, literal)
        ]
        if not proved:
            return None
        if len(proved) == 1:
            return proved[0]
        keyword_proved = [
            pair for pair in proved if self.members[pair[0]].declared_by_keyword
        ]
        pool = keyword_proved or proved
        return sorted(pool)[0]

    def _select_compared_member_owner(
        self, literal: str, subject_attr: str
    ) -> tuple[str, str] | None:
        """Select the unique `(attribute, qualified)` owner for a `ComparedWordSpelling` site."""

        if subject_attr and (attr_spellings := self.members.get(subject_attr)) is not None:
            if literal in attr_spellings.member_values:
                attr_owners = {
                    (subject_attr, f"{module.module_name}.{location.symbol}")
                    for value, location in attr_spellings.members
                    if value == literal
                    and (module := self.class_names.by_path.get(location.file_path)) is not None
                }
                if attr_owners:
                    return self._resolve_single_class_owner(attr_owners, literal, subject_attr)
        keyword_owners = {
            (spellings.attribute, f"{module.module_name}.{location.symbol}")
            for spellings in self.members.values()
            if spellings.declared_by_keyword and literal in spellings.member_values
            for value, location in spellings.members
            if value == literal
            and (module := self.class_names.by_path.get(location.file_path)) is not None
        }
        if keyword_owners:
            return self._resolve_single_class_owner(keyword_owners, literal, subject_attr)
        owners_with_attr = {
            (spellings.attribute, f"{module.module_name}.{location.symbol}")
            for spellings in self.members.values()
            if literal in spellings.member_values
            for value, location in spellings.members
            if value == literal
            and (module := self.class_names.by_path.get(location.file_path)) is not None
        }
        return self._resolve_single_class_owner(owners_with_attr, literal, subject_attr)

    def member_spelling_reference(
        self, detail: Sequence[str], file_path: str
    ) -> tuple[str, NameImport] | None:
        """The proved `Class.<attribute>` replacement and binding for a member-spelling literal."""

        tag = detail[0]
        if tag == MemberSpelling.tag:
            _tag, attribute, *receiver_detail, holding, literal = detail
            if not holding:
                return None
            receiver = Receiver.from_detail(receiver_detail)
            spellings = self.member_attribute(attribute, receiver)
            if spellings is None:
                return None
            resolved = self.resolved_class(receiver)
            candidates = (
                self.own_spellings(resolved, spellings) if resolved else ()
            ) or spellings.members
            owners = {
                f"{module.module_name}.{location.symbol}"
                for value, location in candidates
                if value == literal
                and (module := self.class_names.by_path.get(location.file_path)) is not None
            }
            if len(owners) != 1:
                return None
            qualified = next(iter(owners))
            owner_name = qualified.rpartition(".")[2]
            if receiver.name == owner_name or (
                receiver.text == "cls" and receiver.class_object == owner_name
            ):
                return None
        elif tag == ComparedWordSpelling.tag:
            _tag, holding, subject_receiver, subject_attr, _binding, _class_holding, literal = detail
            if not holding or self.class_named(literal) is not None or self.protocol_name(literal):
                return None
            selected = self._select_compared_member_owner(literal, subject_attr)
            if selected is None:
                return None
            attribute, qualified = selected
            owner_name = qualified.rpartition(".")[2]
            if subject_attr == attribute and subject_receiver == owner_name:
                return None
        else:
            return None
        if not self.proves_member_attribute(qualified, attribute, literal):
            return None
        how = self.class_import(file_path, int(holding), qualified)
        if how is None:
            return None
        return f"{how.name}.{attribute}", how

    def class_import(self, file_path: str, holding: int, qualified: str) -> NameImport | None:
        """How the file binds the class `qualified` where the top-level statement
        `holding` runs: already bound to it, by a name added to an earlier `from`
        statement, or by a new `from owner import Name`; never over another binding
        of the name."""

        owners = self.class_names
        module = owners.by_path.get(file_path)
        if module is None:
            return None
        name = qualified.rpartition(".")[2]
        binding, free = module.names.reference(holding, name)
        if binding:
            return NameImport(name) if owners.canonical(binding) == qualified else None
        if not free:
            return None
        uniform = module.names.uniform_from_by_name.get(name)
        if uniform is not None and owners.canonical(uniform) != qualified:
            return None
        statement = owners.importable(
            file_path, holding, name, require_keeps_name=False
        )
        if statement is not None and owners.canonical(f"{statement.module}.{name}") == qualified:
            return NameImport(name, statement=statement.index)
        created = owners.new_import(
            file_path, holding, name, require_keeps_name=False
        )
        if created is not None and owners.canonical(f"{created}.{name}") == qualified:
            return NameImport(name, created=created)
        return None

    def member_looked_up(
        self, receiver: str, method: str, literal: str
    ) -> ResolvedIdentity | None:
        if method not in self.all_lookup_methods:
            return None
        declaring = next(
            (
                ancestor
                for ancestor in self.ancestors(receiver)
                if method in self.lookups.get(ancestor, ())
            ),
            None,
        )
        if declaring is None:
            return None
        for spellings in self.members.values():
            own = self.own_spellings(receiver, spellings)
            if any(value == literal for value, _location in own):
                return spellings.spelled_among(literal, own)
        return ResolvedIdentity(
            f"the `{receiver}` member spelled {literal!r}",
            self.classes[declaring][:LISTED_DECLARATIONS],
        )

    def resolve(self, site: RestatingSite) -> RestatingSite | None:
        position = IdentitySpelling.positions()[site.detail[0]]
        resolved = position.resolve(site, self)
        if resolved is None:
            return None
        if self.class_names.crosses_dependency_boundary(
            site.file_path,
            (location.file_path for location in resolved.declared_at),
            is_module_spelling=position.respects_target_import_boundary,
        ):
            return None
        return resolved.restated_by(site)

    def with_carriers(self, sites: Sequence[RestatingSite]) -> DeclaredIdentities:
        """Name, per rewrite, the one finding that carries it for the whole scan, and the files it rewrites.

        A rewrite is one proved operation per file; the scan's rewrite of one kind
        (quoted type names, or spelled modules) is one recipe, so it is one
        candidate: carried by the finding at the scan's first rewritable site of
        that kind (by file, line, then identity).
        """

        positions = IdentitySpelling.positions()
        first: dict[str, RestatingSite] = {}
        files: dict[str, set[str]] = defaultdict(set)
        rewritable: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        for site in sites:
            position = positions[site.detail[0]]
            if not position.rewrite(site.detail, self, site.file_path).rewritable(
                DeclaredInterpreter.of(Path(site.file_path))
            ):
                continue
            kind = position.rewrite_kind_for(site.detail, self, site.file_path).tag
            files[kind].add(site.file_path)
            rewritable[(site.file_path, site.symbol, site.group)].add(kind)
            current = first.get(kind)
            if current is None or (site.file_path, site.lineno, site.group) < (
                current.file_path,
                current.lineno,
                current.group,
            ):
                first[kind] = site
        carriers: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        carrying: dict[str, tuple[str, str, str]] = {}
        for kind, site in sorted(first.items()):
            carrying[kind] = (site.file_path, site.symbol, site.group)
            carriers[carrying[kind]].append(kind)
        return replace(
            self,
            carriers={key: tuple(found) for key, found in carriers.items()},
            covered={
                key: tuple(
                    (kind, f"{first[kind].file_path}:{first[kind].lineno}")
                    for kind in sorted(kinds)
                    if carrying[kind] != key
                )
                for key, kinds in rewritable.items()
                if any(carrying[kind] != key for kind in kinds)
            },
            rewritten_files={
                kind: tuple(sorted(found)) for kind, found in files.items()
            },
        )

    def covering_rewrites(
        self, sites: Sequence[RestatingSite]
    ) -> tuple[tuple[str, str], ...]:
        """The rewrites another finding carries that rewrite this finding's sites, with where it stands."""

        return self.covered.get(
            (sites[0].file_path, sites[0].symbol, sites[0].group), ()
        )

    def carried_rewrites(
        self, sites: Sequence[RestatingSite]
    ) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """The rewrites this finding carries, each with the files it rewrites."""

        return tuple(
            (kind, self.rewritten_files[kind])
            for kind in self.carriers.get(
                (sites[0].file_path, sites[0].symbol, sites[0].group), ()
            )
        )

    def declarations_of(
        self, sites: Sequence[RestatingSite]
    ) -> tuple[SourceLocation, ...]:
        """The declaring sites of the identity one group of resolved sites restates."""

        resolved = IdentitySpelling.positions()[sites[0].detail[0]].resolve(
            sites[0], self
        )
        return () if resolved is None else resolved.declared_at


class IdentityPositions:
    """Which expressions of one module are identity positions, and what each says."""

    CLASS_NAME_ATTRIBUTES = frozenset(("__name__", "__qualname__"))
    COLLECTIONS = frozenset(
        (
            "tuple",
            "list",
            "set",
            "frozenset",
            "Sequence",
            "MutableSequence",
            "Iterable",
            "Iterator",
            "Collection",
            "AbstractSet",
            "MutableSet",
        )
    )

    def __init__(self, parsed_module: ParsedModule) -> None:
        self.parsed_module = parsed_module
        self.index: ModuleSyntaxIndex = parsed_module.syntax_index
        self.node_indices = {
            id(node): node_index
            for node_index, node in enumerate(self.index.depth_first_nodes)
        }
        self.references = ModuleReferenceScope(
            parsed_module.module,
            package=self.package_of(parsed_module),
            syntax_index=self.index,
        )
        self._all_scope_receiver_attrs: dict[int, dict[str, tuple[str, ...]]] | None = None

    @staticmethod
    def package_of(parsed_module: ParsedModule) -> str:
        return parsed_module.module_path_identity.package_name

    @staticmethod
    def site(
        node: ast.expr, detail: tuple[str, ...]
    ) -> tuple[ast.expr, tuple[str, ...]]:
        return node, detail

    def sites(self) -> Iterator[RestatingSite]:
        for node, detail in self.spellings():
            yield RestatingSiteFamily.site(
                self.parsed_module,
                node,
                self.index.lexical_symbol(self.node_indices[id(node)]),
                detail[-1],
                detail,
            )

    @cached_property
    def statement_indices(self) -> dict[int, int]:
        return {
            id(statement): index
            for index, statement in enumerate(self.parsed_module.module.body)
        }

    @property
    def name_bindings(self) -> NameBindings:
        return self.parsed_module.fact(NameBindings)

    def holding(self, node_index: int) -> int | None:
        """The index of the top-level statement holding the node."""

        return next(
            (
                index
                for ancestor in self.index.ancestor_nodes(node_index)
                if (index := self.statement_indices.get(id(ancestor))) is not None
            ),
            None,
        )

    def class_reference(self, node_index: int, literal: str, lineno: int = 0) -> tuple[str, str]:
        """What the literal's name is where the literal runs (`NameBindings.reference`)."""

        return self.name_bindings.reference(self.holding(node_index), literal, lineno)

    @staticmethod
    def string(node: ast.AST) -> str | None:
        match node:
            case ast.Constant(value=str() as value):
                return value
        return None

    called = staticmethod(ModuleReferenceScope.called)

    def spellings(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        yield from self.type_sites()
        for node_index, node in self.index.indexed_nodes_of_type(ast.Compare):
            yield from self.compare_sites(node_index, node)
        for node_index, node in self.index.indexed_nodes_of_type(ast.Match):
            yield from self.match_sites(node_index, node)
        for node_index, node in self.index.indexed_nodes_of_type(ast.Call):
            yield from self.call_sites(node_index, node)
        for node_index, returned in StatementValues.keyed(
            self.index.indexed_nodes_of_type(ast.Return)
        ).supplied:
            yield from self.passed_sites(node_index, returned.value, "return")
        yield from self.module_sites()
        yield from self.enum_value_sites()

    # Type positions -----------------------------------------------------------

    def type_sites(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        """Class names in quoted type strings: a reference wherever the name would resolve.

        Where it resolves on any interpreter the site is a `type` site; an
        annotation that resolves only when evaluated lazily is an `annotation`
        site, which the join keeps only for projects whose Python is lazy.
        """

        for quoted in self.references.quoted_type_names():
            rewrite = self.references.rewrite_of(quoted)
            for name, root in quoted.names:
                if self.references.resolves_eagerly(
                    root, quoted.node.lineno, quoted.annotation
                ):
                    yield self.site(quoted.node, TypeSpelling.detail(rewrite, name))
                elif quoted.annotation:
                    yield self.site(
                        quoted.node, LazyAnnotationSpelling.detail(rewrite, name)
                    )

    # Comparison and match positions ---------------------------------------------

    def compared(
        self, node_index: int, subject: ast.expr, literal_node: ast.expr
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        literal = self.string(literal_node)
        if literal is None or isinstance(subject, ast.Constant):
            return
        if isinstance(subject, ast.Name):
            yield from self.typed_site(
                literal_node,
                LEXICAL_SCOPE_BINDING_AUTHORITY.parameter_annotation(
                    subject, self.index.ancestor_nodes(self.node_indices[id(subject)])
                ),
            )
        subject_receiver = ""
        subject_attr = ""
        holding = self.holding(node_index)
        holding_text = "" if holding is None else str(holding)
        match subject:
            case ast.Attribute(attr=attribute) if (
                attribute in self.CLASS_NAME_ATTRIBUTES
            ):
                yield self.site(
                    literal_node,
                    ClassNameSpelling.detail(
                        *self.class_reference(node_index, literal, literal_node.lineno),
                        literal,
                    ),
                )
                return
            case ast.Attribute(value=receiver, attr=attribute):
                read = self.receiver(node_index, receiver)
                subject_receiver = read.class_object if read.text == "cls" and read.class_object else read.name
                subject_attr = attribute
                yield self.site(
                    literal_node,
                    MemberSpelling.detail(
                        attribute,
                        *read.detail(),
                        holding_text,
                        literal,
                    ),
                )
        if CLASS_NAME_ALGEBRA.names_several_words(literal):
            yield self.site(
                literal_node,
                ComparedWordSpelling.detail(
                    holding_text,
                    subject_receiver,
                    subject_attr,
                    *self.class_reference(node_index, literal, literal_node.lineno),
                    literal,
                ),
            )

    def compare_sites(
        self, node_index: int, node: ast.Compare
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        left = node.left
        for operator, right in zip(node.ops, node.comparators):
            match operator, right:
                case ast.Eq() | ast.NotEq() | ast.Is() | ast.IsNot(), _:
                    yield from self.compared(node_index, left, right)
                    yield from self.compared(node_index, right, left)
                case ast.In() | ast.NotIn(), ast.Set(elts=items) | ast.Tuple(
                    elts=items
                ) | ast.List(elts=items):
                    for item in items:
                        yield from self.compared(node_index, left, item)
            left = right

    def match_sites(
        self, node_index: int, node: ast.Match
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for case in node.cases:
            for literal_node in self.pattern_literals(case.pattern):
                yield from self.compared(node_index, node.subject, literal_node)

    @classmethod
    def pattern_literals(cls, pattern: ast.pattern) -> Iterator[ast.expr]:
        match pattern:
            case ast.MatchValue(value=ast.Constant(value=str()) as literal):
                yield literal
            case ast.MatchOr(patterns=alternatives):
                for alternative in alternatives:
                    yield from cls.pattern_literals(alternative)

    # Argument and return positions -----------------------------------------------

    TYPE_POSITION_CALLS: ClassVar[frozenset[str]] = frozenset(
        (ModuleReferenceScope.TYPE_VARIABLE, "ParamSpec", "TypeVarTuple")
    )

    def call_sites(
        self, node_index: int, node: ast.Call
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        callee_name = self.called(node.func)
        if callee_name in self.TYPE_POSITION_CALLS:
            return
        value_arguments: Sequence[ast.expr] = (
            node.args[1:] if callee_name == ModuleReferenceScope.CAST else node.args
        )
        for argument in (*value_arguments, *(keyword.value for keyword in node.keywords)):
            yield from self.passed_sites(node_index, argument, "argument")
        match node:
            case ast.Call(
                func=ast.Attribute(value=receiver, attr=method),
                args=[ast.Constant(value=str() as literal) as literal_node, *_],
            ) if isinstance(
                receiver, (ast.Name, ast.Attribute)
            ) and not self.tests_the_decoder(node_index):
                holding = self.holding(node_index)
                yield self.site(
                    literal_node,
                    LookupSpelling.detail(
                        self.called(receiver),
                        method,
                        "" if holding is None else str(holding),
                        ",".join(self.receiver_reads(node_index, receiver)),
                        literal,
                    ),
                )

    def receiver_reads(self, node_index: int, receiver: ast.expr) -> tuple[str, ...]:
        """The attributes the call's scope reads off the same receiver: the
        innermost enclosing function, or the module."""

        all_scopes = self._all_scope_receiver_attrs
        if all_scopes is None:
            grouped: dict[int, dict[str, set[str]]] = {}
            called = self.called
            nodes = self.index.depth_first_nodes
            parents = self.index.parent_indices
            mod_id = id(self.parsed_module.module)
            for attr_idx, attr_node in self.index.indexed_nodes_of_type(ast.Attribute):
                target_name = called(attr_node.value)
                if not target_name:
                    continue
                attr_name = attr_node.attr
                mod_bucket = grouped.setdefault(mod_id, {})
                mod_attrs = mod_bucket.get(target_name)
                if mod_attrs is None:
                    mod_bucket[target_name] = {attr_name}
                else:
                    mod_attrs.add(attr_name)
                cur = parents[attr_idx]
                while cur >= 0:
                    anc = nodes[cur]
                    if isinstance(anc, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fn_bucket = grouped.setdefault(id(anc), {})
                        fn_attrs = fn_bucket.get(target_name)
                        if fn_attrs is None:
                            fn_bucket[target_name] = {attr_name}
                        else:
                            fn_attrs.add(attr_name)
                    cur = parents[cur]
            all_scopes = {
                scope_id: {name: tuple(sorted(attrs)) for name, attrs in bucket.items()}
                for scope_id, bucket in grouped.items()
            }
            self._all_scope_receiver_attrs = all_scopes
        scope = next(
            (
                ancestor
                for ancestor in FunctionDefinition.within(
                    reversed(self.index.ancestor_nodes(node_index))
                )
            ),
            self.parsed_module.module,
        )
        by_receiver = all_scopes.get(id(scope))
        if by_receiver is None:
            return ()
        return by_receiver.get(self.called(receiver), ())

    REFUSAL_CHECKS: ClassVar[frozenset[str]] = frozenset(
        ("raises", "assertRaises", "assertRaisesRegex")
    )

    def tests_the_decoder(self, node_index: int) -> bool:
        """Whether the call is a test of the decoder it calls: its answer compared by
        identity (`F.member_named("x") is X`), or a spelling it must refuse: the
        call as a whole statement inside `raises`.

        The spelling there is the decoder's own input, foreign text by
        construction; naming the member instead would compare the class with
        itself or stop exercising the refusal. Every other use of the answer
        still restates the member.
        """

        ancestors = self.index.ancestor_nodes(node_index)
        match ancestors[-1:]:
            case [ast.Compare(ops=operators)]:
                return any(
                    isinstance(operator, (ast.Is, ast.IsNot)) for operator in operators
                )
            case [ast.Expr()]:
                return any(
                    isinstance(ancestor, (ast.With, ast.AsyncWith))
                    and any(
                        isinstance(item.context_expr, ast.Call)
                        and self.called(item.context_expr.func) in self.REFUSAL_CHECKS
                        for item in ancestor.items
                    )
                    for ancestor in ancestors
                )
        return False

    def passed_sites(
        self, node_index: int, value: ast.expr, position: str
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for passed in self.passed_values(value):
            literal = self.string(passed)
            if literal is not None and CLASS_NAME_ALGEBRA.names_several_words(literal):
                yield self.site(
                    passed,
                    WordSpelling.detail(
                        position,
                        *self.class_reference(node_index, literal, passed.lineno),
                        literal,
                    ),
                )
            match passed:
                case ast.Attribute(value=receiver, attr=attribute) if not self.own(
                    node_index, receiver
                ):
                    yield self.site(
                        passed,
                        FlattenedSpelling.detail(
                            attribute, *self.receiver(node_index, receiver).detail()
                        ),
                    )

    @staticmethod
    def _receiver_text(receiver: ast.expr) -> str:
        if isinstance(receiver, ast.Name):
            return receiver.id
        if isinstance(receiver, ast.Attribute):
            parts: list[str] = [receiver.attr]
            cur: ast.expr = receiver.value
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                parts.reverse()
                return ".".join(parts)
        return ast.unparse(receiver)

    def receiver(self, node_index: int, receiver: ast.expr) -> Receiver:
        """The receiver's text, last segment, and the type its binding declares for it."""

        class_object = instance = ""
        if isinstance(receiver, ast.Name):
            declared = self.declared_type(node_index, receiver.id)
            match declared:
                case ast.Subscript(value=ast.Name(id="type"), slice=element):
                    class_object = self.called(element)
                case ast.Name() | ast.Attribute():
                    instance = self.called(declared)
        return Receiver(
            self._receiver_text(receiver), self.called(receiver), class_object, instance
        )

    def declared_type(self, node_index: int, name: str) -> ast.expr | None:
        """The type the nearest binding of `name` around this node declares.

        A parameter declares its annotation; a `for` or comprehension target
        declares the element type of what it iterates, when that is a parameter
        annotated as a collection (or a `zip` of such), unpacked by the target.
        Nothing wider: no assignment or flow is followed.
        """

        for ancestor in reversed(self.index.ancestor_nodes(node_index)):
            for target, iterated in self.loops(ancestor):
                if name in self.target_names(target):
                    return self.unpacked(
                        target,
                        self.elements(self.node_indices[id(ancestor)], iterated),
                        name,
                    )
            match ancestor:
                case ast.FunctionDef(args=arguments) | ast.AsyncFunctionDef(
                    args=arguments
                ):
                    for argument in (
                        *arguments.posonlyargs,
                        *arguments.args,
                        *arguments.kwonlyargs,
                    ):
                        if argument.arg == name:
                            return argument.annotation
        return None

    @staticmethod
    def loops(node: ast.AST) -> Iterator[tuple[ast.expr, ast.expr]]:
        match node:
            case ast.For(target=target, iter=iterated) | ast.AsyncFor(
                target=target, iter=iterated
            ):
                yield target, iterated
            case (
                ast.ListComp(generators=generators)
                | ast.SetComp(generators=generators)
                | ast.GeneratorExp(generators=generators)
                | ast.DictComp(generators=generators)
            ):
                for generator in generators:
                    yield generator.target, generator.iter

    @staticmethod
    def target_names(target: ast.expr) -> frozenset[str]:
        return frozenset(
            node.id for node in ast.walk(target) if isinstance(node, ast.Name)
        )

    def elements(self, node_index: int, iterated: ast.expr) -> ast.expr | None:
        """The element type of an iterated parameter, or a tuple of them for `zip`."""

        match iterated:
            case ast.Name(id=name):
                return self.collection_element(self.declared_type(node_index, name))
            case ast.Call(func=ast.Name(id="zip"), args=arguments):
                return ast.Tuple(
                    elts=[
                        self.elements(node_index, argument) or ast.Constant(None)
                        for argument in arguments
                    ]
                )
        return None

    @classmethod
    def collection_element(cls, annotation: ast.expr | None) -> ast.expr | None:
        match annotation:
            case ast.Subscript(
                value=collection,
                slice=ast.Tuple(elts=[element, ast.Constant(value=builtins_ellipsis)]),
            ) if (
                builtins_ellipsis is Ellipsis
                and cls.called(collection) in cls.COLLECTIONS
            ):
                return element
            case ast.Subscript(value=collection, slice=element) if cls.called(
                collection
            ) in cls.COLLECTIONS and not isinstance(element, ast.Tuple):
                return element
        return None

    @classmethod
    def unpacked(
        cls, target: ast.expr, element: ast.expr | None, name: str
    ) -> ast.expr | None:
        match target, element:
            case ast.Name(id=bound), _ if bound == name:
                return element
            case ast.Tuple(elts=targets), ast.Tuple(elts=elements) | ast.Subscript(
                value=ast.Name(id="tuple"), slice=ast.Tuple(elts=elements)
            ) if len(targets) == len(elements):
                for inner, inner_element in zip(targets, elements):
                    if name in cls.target_names(inner):
                        return cls.unpacked(inner, inner_element, name)
        return None

    @classmethod
    def passed_values(cls, value: ast.expr) -> Iterator[ast.expr]:
        """The value itself, or the items of a literal tuple, list, set or boolean chain."""

        match value:
            case (
                ast.Tuple(elts=items)
                | ast.List(elts=items)
                | ast.Set(elts=items)
                | ast.BoolOp(values=items)
            ):
                for item in items:
                    yield from cls.passed_values(item)
            case _:
                yield value

    def own(self, node_index: int, receiver: ast.expr) -> bool:
        """Whether the receiver is the enclosing method's own object or class."""

        if not isinstance(receiver, ast.Name):
            return False
        for ancestor in reversed(self.index.ancestor_nodes(node_index)):
            match ancestor:
                case ast.ClassDef(name=name):
                    return receiver.id == name
                case ast.FunctionDef(args=arguments) | ast.AsyncFunctionDef(
                    args=arguments
                ):
                    parameters = [*arguments.posonlyargs, *arguments.args]
                    if parameters and parameters[0].arg == receiver.id:
                        return True
        return False

    # Module positions ---------------------------------------------------------

    def module_sites(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for spelled in SpelledModules(self.parsed_module.module, syntax_index=self.index):
            yield self.site(
                spelled.literal,
                ModuleSpelling.detail(
                    self.references.module_rewrite(spelled), spelled.name
                ),
            )


    # Enum value positions -------------------------------------------------------

    def typed_site(
        self, value: ast.expr | None, annotation: ast.expr | None
    ) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        literal = None if value is None else self.string(value)
        name = self.parsed_module.fact(QualifiedNames).declared_name(annotation)
        if literal is None or value is None or not name:
            return
        holding = self.holding(self.node_indices[id(value)])
        yield self.site(
            value,
            EnumValueSpelling.detail(
                "" if holding is None else str(holding), name, literal
            ),
        )

    def enum_value_sites(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        """Strings in positions a declaration types: annotated values, parameter defaults, returns.

        Comparisons and matches against a parameter declared as the type are
        `compared`'s.
        """

        for _node_index, node in self.index.indexed_nodes_of_type(ast.AnnAssign):
            yield from self.typed_site(node.value, node.annotation)
        for _node_index, arguments in self.index.indexed_nodes_of_type(ast.arguments):
            positional = [*arguments.posonlyargs, *arguments.args]
            for argument, default in (
                *zip(
                    positional[len(positional) - len(arguments.defaults) :],
                    arguments.defaults,
                ),
                *zip(arguments.kwonlyargs, arguments.kw_defaults),
            ):
                yield from self.typed_site(default, argument.annotation)
        for node_index, returned in StatementValues.keyed(
            self.index.indexed_nodes_of_type(ast.Return)
        ).supplied:
            function = next(
                (
                    ancestor
                    for ancestor in FunctionDefinition.within(
                        reversed(
                            self.index.ancestor_nodes(node_index)
                        )
                    )
                ),
                None,
            )
            if function is not None:
                yield from self.typed_site(returned.value, function.returns)


class IdentitySpellingFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Literals in positions where a string can stand for a declared identity."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        yield from IdentityPositions(parsed_module).sites()
