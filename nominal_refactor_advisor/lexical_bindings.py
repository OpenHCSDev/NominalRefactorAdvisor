"""Shared lexical binding and import-origin declarations."""

from __future__ import annotations

import ast
import __future__
from abc import (
    ABC,
    abstractmethod,
)
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import (
    ClassVar,
    Generic,
    Self,
    TypeVar,
)

from nominal_refactor_advisor.assignment_projection import (
    AssignmentTargetNameProjection,
)
from nominal_refactor_advisor.ast_field_decoders import (
    alias_names,
    capture_names,
    declared_annotations,
    import_modules,
    kwarg_parameters,
    vararg_parameters,
)
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace, PythonModulePathIdentity


class CompactParameterKind(StrEnum):
    """Python parameter kinds with their binding behavior on each member."""

    POSITIONAL_ONLY = "positional_only", True, False, False
    POSITIONAL_OR_KEYWORD = "positional_or_keyword", True, True, False
    VAR_POSITIONAL = "var_positional", True, False, True
    KEYWORD_ONLY = "keyword_only", False, True, False
    VAR_KEYWORD = "var_keyword", False, True, True

    def __new__(
        cls,
        value: str,
        accepts_positional: bool,
        accepts_keyword: bool,
        variadic: bool,
    ) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member._accepts_positional = accepts_positional
        member._accepts_keyword = accepts_keyword
        member._variadic = variadic
        return member

    @property
    def accepts_positional(self) -> bool:
        return self._accepts_positional

    @property
    def accepts_keyword(self) -> bool:
        return self._accepts_keyword

    @property
    def variadic(self) -> bool:
        return self._variadic


@dataclass(frozen=True, slots=True)
class FunctionArgumentSource:
    """Actual argument nodes and kinds, independent of default alignment."""

    argument: ast.arg
    kind: CompactParameterKind

    @classmethod
    def from_arguments(cls, arguments: ast.arguments) -> tuple[Self, ...]:
        parameters = [
            cls(argument, CompactParameterKind.POSITIONAL_ONLY)
            for argument in arguments.posonlyargs
        ]
        parameters.extend(
            cls(argument, CompactParameterKind.POSITIONAL_OR_KEYWORD)
            for argument in arguments.args
        )
        for vararg_parameter in vararg_parameters(arguments):
            parameters.append(
                cls(vararg_parameter, CompactParameterKind.VAR_POSITIONAL)
            )
        parameters.extend(
            cls(argument, CompactParameterKind.KEYWORD_ONLY)
            for argument in arguments.kwonlyargs
        )
        for kwarg_parameter in kwarg_parameters(arguments):
            parameters.append(cls(kwarg_parameter, CompactParameterKind.VAR_KEYWORD))
        return tuple(parameters)

    @staticmethod
    def annotation_roots(
        parameters: Iterable[FunctionArgumentSource],
        function: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> tuple[ast.expr, ...]:
        """Project expressions, preserving the supplied argument-root order."""
        return (
            tuple(
                declared_annotation
                for parameter in parameters
                for declared_annotation in declared_annotations(
                    parameter.argument
                )
            )
            + declared_annotations(function)
        )


DefaultAnswerT = TypeVar("DefaultAnswerT")


class ParameterDefaultQuestion(ABC, Generic[DefaultAnswerT]):
    """A consumer's question about one parameter, answered once per default state."""

    @abstractmethod
    def defaulted(self, source: DefaultedParameterSource) -> DefaultAnswerT:
        raise NotImplementedError

    @abstractmethod
    def undefaulted(self, source: UndefaultedParameterSource) -> DefaultAnswerT:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class FunctionParameterSource(FunctionArgumentSource, ABC):
    """Actual argument/default nodes in signature order, not execution evidence."""

    @classmethod
    def from_arguments(
        cls, arguments: ast.arguments
    ) -> tuple[FunctionParameterSource, ...]:
        positional = (*arguments.posonlyargs, *arguments.args)
        undefaulted = len(positional) - len(arguments.defaults)
        defaults: dict[ast.arg, ast.expr] = dict(
            zip(positional[undefaulted:], arguments.defaults, strict=True)
        )
        defaults.update(
            (argument, default)
            for argument, default in zip(
                arguments.kwonlyargs, arguments.kw_defaults, strict=True
            )
            # The ast boundary: a keyword-only parameter without a default holds None.
            if default is not None
        )
        return tuple(
            DefaultedParameterSource(
                parameter.argument, parameter.kind, defaults[parameter.argument]
            )
            if parameter.argument in defaults
            else UndefaultedParameterSource(parameter.argument, parameter.kind)
            for parameter in FunctionArgumentSource.from_arguments(arguments)
        )

    @abstractmethod
    def answer(self, question: ParameterDefaultQuestion[DefaultAnswerT]) -> DefaultAnswerT:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class DefaultedParameterSource(FunctionParameterSource):
    """A parameter declared with a default expression."""

    default: ast.expr

    def answer(self, question: ParameterDefaultQuestion[DefaultAnswerT]) -> DefaultAnswerT:
        return question.defaulted(self)


@dataclass(frozen=True, slots=True)
class UndefaultedParameterSource(FunctionParameterSource):
    """A parameter declared without a default."""

    def answer(self, question: ParameterDefaultQuestion[DefaultAnswerT]) -> DefaultAnswerT:
        return question.undefaulted(self)


class DictionaryEvaluationVisitor[DictionaryResultT](ast.NodeVisitor):
    """Visit keys before values; specialized visitors may project a result."""

    def visit_Dict(self, node: ast.Dict) -> DictionaryResultT | None:
        for key, value in zip(node.keys, node.values):
            if key is not None:
                self.visit(key)
            self.visit(value)
        return None


class AsyncCompoundStatementVisitor(ast.NodeVisitor):
    """Forward async and exception-group compound statements to their sync visitors."""

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)  # type: ignore[arg-type]

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)  # type: ignore[arg-type]

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self.visit_Try(node)  # type: ignore[arg-type]


class FunctionDefaultVisitor(ast.NodeVisitor):
    """Visit defaults when a function is created, without entering its lambda body."""

    __slots__ = ()

    @staticmethod
    def default_roots(arguments: ast.arguments) -> tuple[ast.expr, ...]:
        return tuple(
            default
            for default in (*arguments.defaults, *arguments.kw_defaults)
            if default is not None
        )

    def visit_argument_defaults(self, arguments: ast.arguments) -> None:
        for default in self.default_roots(arguments):
            self.visit(default)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit_argument_defaults(node.args)


class FunctionAnnotationVisitor(FunctionDefaultVisitor):
    """Shared annotation inventory; iteration alone asserts no evaluation order."""

    def visit_function_annotations(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        roots = FunctionArgumentSource.annotation_roots(
            FunctionArgumentSource.from_arguments(node.args), node
        )
        self.visit_unordered_annotations(roots)

    def visit_annotation(self, expression: ast.expr) -> None:
        self.visit(expression)

    def visit_ordered_annotations(self, roots: tuple[ast.expr, ...]) -> None:
        for expression in roots:
            self.visit_annotation(expression)

    def visit_unordered_annotations(self, roots: tuple[ast.expr, ...]) -> None:
        # Inventory consumers retain all roots without asserting execution order.
        self.visit_ordered_annotations(roots)


def _member_order(name: str) -> tuple[int, str, str]:
    """Order-by-type for an imported name: a constant (`TYPE_CHECKING`) sorts
    before a class (`ClassVar`), a class before anything else (`field`)."""

    kind = 0 if name.isupper() and len(name) > 1 else 1 if name[:1].isupper() else 2
    return kind, name.lower(), name


@dataclass(frozen=True, slots=True)
class ImportAlias:
    """One import alias spelled without an `as` clause."""

    name: str

    @classmethod
    def from_alias(cls, alias: ast.alias) -> ImportAlias:
        """The ast boundary: the authored `as` clause picks the alias type."""

        if alias.name == "*":
            return StarImportAlias(alias.name)
        for import_alias in alias_names(alias):
            return RenamedImportAlias(alias.name, import_alias)
        return ImportAlias(alias.name)

    @property
    def source(self) -> str:
        return self.name

    @property
    def ast_alias(self) -> ast.alias:
        return ast.alias(name=self.name)

    @property
    def canonical_key(self) -> tuple[int, str, str, str]:
        """The alias's place in its statement: constants, then classes, then the
        rest (the order-by-type ruff's import sort keeps), case-insensitively."""

        return (*_member_order(self.name), "")

    @property
    def declares_reexport(self) -> bool:
        """`X as X` is the explicit public re-export spelling."""

        return False

    def legacy_marker_spellings(self) -> tuple[str, ...]:
        """Spellings this alias authors for an imported name: none without `as`."""

        return ()

    def renamed(self, new_name: str) -> ImportAlias:
        """The alias importing a renamed declaration under the binding it implies."""

        return ImportAlias(new_name)

    def bound_name_in(self, declaration: ImportDeclarationABC) -> str:
        return declaration._unaliased_bound_name(self)

    def bound_names_in(self, declaration: ImportDeclarationABC) -> tuple[str, ...]:
        """The names this alias binds individually: its one name, none for a star."""

        return (self.bound_name_in(declaration),)

    def module_reference_in(self, declaration: ModuleImportDeclaration) -> str:
        """The dotted module path a module import of this alias reaches by its binding."""

        return declaration._unaliased_bound_name(self)

    @property
    def module_spellings(self) -> tuple[tuple[str, str], ...]:
        """Dotted module paths this module-import alias makes reachable, with their spelling."""

        parts = self.name.split(".")
        return tuple(
            (dotted, dotted)
            for dotted in (".".join(parts[:stop]) for stop in range(1, len(parts) + 1))
        )


@dataclass(frozen=True, slots=True)
class RenamedImportAlias(ImportAlias):
    """One import alias spelled with an `as` clause."""

    asname: str

    @property
    def source(self) -> str:
        return f"{self.name} as {self.asname}"

    @property
    def ast_alias(self) -> ast.alias:
        return ast.alias(name=self.name, asname=self.asname)

    @property
    def canonical_key(self) -> tuple[int, str, str, str]:
        return (*_member_order(self.name), self.asname)

    @property
    def declares_reexport(self) -> bool:
        return self.asname == self.name

    def legacy_marker_spellings(self) -> tuple[str, ...]:
        return (self.asname,)

    def renamed(self, new_name: str) -> ImportAlias:
        """A foreign `as` binding survives; a re-export follows the new name."""

        return RenamedImportAlias(
            new_name, new_name if self.declares_reexport else self.asname
        )

    def bound_name_in(self, declaration: ImportDeclarationABC) -> str:
        return self.asname

    def module_reference_in(self, declaration: ModuleImportDeclaration) -> str:
        return self.name

    @property
    def module_spellings(self) -> tuple[tuple[str, str], ...]:
        return ((self.name, self.asname),)


@dataclass(frozen=True, slots=True)
class StarImportAlias(ImportAlias):
    """`from m import *`: it binds whatever `m` exports, no one name of its own."""

    def bound_name_in(self, declaration: ImportDeclarationABC) -> str:
        raise ValueError("A star request has no explicit individual binding")

    def bound_names_in(self, declaration: ImportDeclarationABC) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class ImportFromModuleName:
    """Canonical source spelling for an ImportFrom module."""

    source: str
    package_binding: ClassVar[str] = "__package__"

    def resolve_from_package(self, package: Callable[[], str]) -> str:
        """Native resolution consumes a runtime package only for relative requests."""
        if not self.is_relative:
            return self.module_name
        current = package()
        parts = current.rsplit(".", self.level - 1)
        if not current or len(parts) < self.level:
            raise ValueError("Relative import exceeds its actual package boundary")
        root = parts[0]
        return f"{root}.{self.module_name}" if self.module_name else root

    @property
    def is_relative(self) -> bool:
        return self.source.startswith(".")

    @property
    def root_module_name(self) -> str:
        return self.source.lstrip(".").partition(".")[0]

    @property
    def module_name(self) -> str:
        return self.source.lstrip(".")

    @property
    def level(self) -> int:
        return len(self.source) - len(self.module_name)

    def resolve(self, module_identity: PythonImportNamespace) -> str | None:
        return module_identity.resolve_import_from_module(
            imported_module=self.module_name or None,
            level=self.level,
        )

    @classmethod
    def from_node(cls, node: ast.ImportFrom) -> ImportFromModuleName:
        relative_prefix = "." * node.level
        for import_module in import_modules(node):
            return cls(f"{relative_prefix}{import_module}")
        return cls(relative_prefix)


ImportContextT = TypeVar("ImportContextT")
ImportResolutionT = TypeVar("ImportResolutionT")


class ImportOriginResolverABC(ABC, Generic[ImportContextT, ImportResolutionT]):
    """Interpret an actual import origin with consumer-owned execution evidence."""

    @abstractmethod
    def _module_import_resolution(
        self, origin: ImportedNameOrigin, context: ImportContextT
    ) -> ImportResolutionT:
        raise NotImplementedError

    @abstractmethod
    def _member_import_resolution(
        self, origin: ImportedNameOrigin, context: ImportContextT
    ) -> ImportResolutionT:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ImportDeclarationABC(ABC):
    """One AST-free import request; binding views derive from its aliases."""

    aliases: tuple[ImportAlias, ...]

    @property
    @abstractmethod
    def module_references(self) -> tuple[ImportFromModuleName, ...]:
        """Project unresolved module references from this declaration's syntax."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_future_import(self) -> bool:
        """Distinguish a language directive from an ordinary module import."""
        raise NotImplementedError

    @property
    @abstractmethod
    def source_prefix(self) -> str:
        raise NotImplementedError

    def source_for(self, aliases: tuple[ImportAlias, ...]) -> str:
        return f"{self.source_prefix} {', '.join(alias.source for alias in aliases)}\n"

    @property
    def source(self) -> str:
        return self.source_for(self.aliases)

    @abstractmethod
    def _unaliased_bound_name(self, alias: ImportAlias) -> str:
        raise NotImplementedError

    @abstractmethod
    def requested_module_name(
        self,
        alias: ImportAlias,
        module_identity: PythonImportNamespace,
    ) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def qualified_name(
        self,
        alias: ImportAlias,
        module_identity: PythonImportNamespace,
    ) -> str | None:
        """A source catalogue path, not a claim about the imported runtime object."""
        raise NotImplementedError

    @abstractmethod
    def resolve_origin(
        self,
        resolver: ImportOriginResolverABC[ImportContextT, ImportResolutionT],
        origin: ImportedNameOrigin,
        context: ImportContextT,
    ) -> ImportResolutionT:
        raise NotImplementedError

    def names(self) -> tuple[str, ...]:
        return tuple(
            name for alias in self.aliases for name in alias.bound_names_in(self)
        )

    def origins(
        self, module_identity: PythonModulePathIdentity
    ) -> tuple[ImportedNameOrigin, ...]:
        return tuple(
            ImportedNameOrigin(self, index, module_identity)
            for index, alias in enumerate(self.aliases)
            for _name in alias.bound_names_in(self)
        )

    def name_sources(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (name, self.source_for((alias,)))
            for alias in self.aliases
            for name in alias.bound_names_in(self)
        )


class ModuleImportDeclaration(ImportDeclarationABC):
    source_prefix = "import"
    is_future_import = False

    @property
    def module_references(self) -> tuple[ImportFromModuleName, ...]:
        return tuple(ImportFromModuleName(alias.name) for alias in self.aliases)

    def resolve_origin(
        self,
        resolver: ImportOriginResolverABC[ImportContextT, ImportResolutionT],
        origin: ImportedNameOrigin,
        context: ImportContextT,
    ) -> ImportResolutionT:
        return resolver._module_import_resolution(origin, context)

    def _unaliased_bound_name(self, alias: ImportAlias) -> str:
        return alias.name.partition(".")[0]

    def requested_module_name(
        self,
        alias: ImportAlias,
        module_identity: PythonImportNamespace,
    ) -> str:
        return alias.name

    def qualified_name(
        self,
        alias: ImportAlias,
        module_identity: PythonImportNamespace,
    ) -> str:
        return alias.module_reference_in(self)


@dataclass(frozen=True, slots=True)
class FromImportDeclaration(ImportDeclarationABC):
    module_name: ImportFromModuleName

    @property
    def module_references(self) -> tuple[ImportFromModuleName, ...]:
        return (self.module_name,)

    @property
    def is_future_import(self) -> bool:
        return self.module_name.source == __future__.__name__

    @property
    def source_prefix(self) -> str:
        return f"from {self.module_name.source} import"

    def resolve_origin(
        self,
        resolver: ImportOriginResolverABC[ImportContextT, ImportResolutionT],
        origin: ImportedNameOrigin,
        context: ImportContextT,
    ) -> ImportResolutionT:
        return resolver._member_import_resolution(origin, context)

    def _unaliased_bound_name(self, alias: ImportAlias) -> str:
        return alias.name

    def requested_module_name(
        self,
        alias: ImportAlias,
        module_identity: PythonImportNamespace,
    ) -> str | None:
        return self.module_name.resolve(module_identity)

    def qualified_name(
        self,
        alias: ImportAlias,
        module_identity: PythonImportNamespace,
    ) -> str | None:
        module_name = self.requested_module_name(alias, module_identity)
        return None if module_name is None else f"{module_name}.{alias.name}"


@dataclass(frozen=True, slots=True)
class ImportedNameOrigin:
    """A selected source position in the actual import declaration."""

    declaration: ImportDeclarationABC
    alias_index: int
    module_identity: PythonModulePathIdentity

    def resolve(
        self,
        resolver: ImportOriginResolverABC[ImportContextT, ImportResolutionT],
        context: ImportContextT,
    ) -> ImportResolutionT:
        return self.declaration.resolve_origin(resolver, self, context)

    def __post_init__(self) -> None:
        if not 0 <= self.alias_index < len(self.declaration.aliases):
            raise ValueError(
                "Import origin requires an alias position within its declaration"
            )
        self.alias.bound_name_in(self.declaration)

    @property
    def alias(self) -> ImportAlias:
        return self.declaration.aliases[self.alias_index]

    @property
    def bound_name(self) -> str:
        return self.alias.bound_name_in(self.declaration)

    @property
    def qualified_name(self) -> str | None:
        return self.declaration.qualified_name(self.alias, self.module_identity)

    @property
    def requested_module_name(self) -> str | None:
        return self.declaration.requested_module_name(self.alias, self.module_identity)

    @property
    def source(self) -> str:
        return self.declaration.source_for((self.alias,))


@dataclass(frozen=True)
class ImportBoundNameProjection:
    """AST bridge to the declaration owning import syntax and binding rules."""

    statement: ast.Import | ast.ImportFrom

    @cached_property
    def declaration(self) -> ImportDeclarationABC:
        aliases = tuple(
            ImportAlias.from_alias(alias) for alias in self.statement.names
        )
        if isinstance(self.statement, ast.Import):
            return ModuleImportDeclaration(aliases)
        return FromImportDeclaration(
            aliases, ImportFromModuleName.from_node(self.statement)
        )

    def names(self) -> tuple[str, ...]:
        return self.declaration.names()

    def origins(
        self, module_identity: PythonModulePathIdentity
    ) -> tuple[ImportedNameOrigin, ...]:
        return self.declaration.origins(module_identity)

    def qualified_origins(
        self, module_identity: PythonImportNamespace
    ) -> tuple[tuple[str, str], ...]:
        """Project namespace bindings without requiring a filesystem-positioned origin."""
        return tuple(
            (name, qualified)
            for alias in self.declaration.aliases
            for name in alias.bound_names_in(self.declaration)
            if (qualified := self.declaration.qualified_name(alias, module_identity)) is not None
        )

    def name_sources(self) -> tuple[tuple[str, str], ...]:
        return self.declaration.name_sources()

    def alias_bound_name(self, alias: ast.alias) -> str:
        # A star binds no one name; its spelling here stays the empty name.
        return "".join(ImportAlias.from_alias(alias).bound_names_in(self.declaration))


@dataclass(slots=True)
class ScopeBindingCollector(ast.NodeVisitor):
    """Collect compile-time bindings without descending into child scopes."""

    bound_names: set[str] = field(default_factory=set)
    global_names: set[str] = field(default_factory=set)
    nonlocal_names: set[str] = field(default_factory=set)
    binding_nodes: dict[str, list[ast.AST]] = field(default_factory=dict)
    """Each bound name's binding statements or targets, so a read can ask which of
    them can run before it."""
    synchronous_function_nodes: list[ast.FunctionDef] = field(
        default_factory=list, init=False, repr=False
    )
    """Synchronous declarations retained at the AST visitor boundary, not call targets."""

    def visit(self, node: ast.AST) -> None:
        if type(self) is not ScopeBindingCollector:
            super(ScopeBindingCollector, self).visit(node)
            return
        ast_type = ast.AST
        list_type = list
        name_type = ast.Name
        store_type = ast.Store
        del_type = ast.Del
        func_type = ast.FunctionDef
        async_func_type = ast.AsyncFunctionDef
        class_type = ast.ClassDef
        type_alias_type = ast.TypeAlias
        lambda_type = ast.Lambda
        import_type = ast.Import
        import_from_type = ast.ImportFrom
        global_type = ast.Global
        nonlocal_type = ast.Nonlocal
        except_type = ast.ExceptHandler
        match_as_type = ast.MatchAs
        match_star_type = ast.MatchStar
        match_mapping_type = ast.MatchMapping
        comp_types = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

        bound_names = self.bound_names
        binding_nodes = self.binding_nodes
        global_names = self.global_names
        nonlocal_names = self.nonlocal_names
        sync_funcs = self.synchronous_function_nodes

        stack: list[ast.AST] = [node]
        stack_pop = stack.pop
        stack_append = stack.append
        while stack:
            cur = stack_pop()
            cur_type = type(cur)
            if cur_type is name_type:
                ctx_type = type(cur.ctx)  # type: ignore[attr-defined]
                if ctx_type is store_type or ctx_type is del_type:
                    name_id = cur.id  # type: ignore[attr-defined]
                    bound_names.add(name_id)
                    binding_nodes.setdefault(name_id, []).append(cur)
                continue
            if cur_type is func_type or cur_type is async_func_type:
                if cur_type is func_type:
                    sync_funcs.append(cur)  # type: ignore[arg-type]
                fn_name = cur.name  # type: ignore[attr-defined]
                bound_names.add(fn_name)
                binding_nodes.setdefault(fn_name, []).append(cur)
                for dec in cur.decorator_list:  # type: ignore[attr-defined]
                    stack_append(dec)
                stack_append(cur.args)  # type: ignore[attr-defined]
                returns = cur.returns  # type: ignore[attr-defined]
                if returns is not None:
                    stack_append(returns)
                continue
            if cur_type is class_type:
                cls_name = cur.name  # type: ignore[attr-defined]
                bound_names.add(cls_name)
                binding_nodes.setdefault(cls_name, []).append(cur)
                for dec in cur.decorator_list:  # type: ignore[attr-defined]
                    stack_append(dec)
                for base in cur.bases:  # type: ignore[attr-defined]
                    stack_append(base)
                for kw in cur.keywords:  # type: ignore[attr-defined]
                    stack_append(kw)
                continue
            if cur_type is type_alias_type:
                alias_name = cur.name.id  # type: ignore[attr-defined]
                bound_names.add(alias_name)
                binding_nodes.setdefault(alias_name, []).append(cur)
                continue
            if cur_type is lambda_type:
                stack_append(cur.args)  # type: ignore[attr-defined]
                continue
            if cur_type is import_type or cur_type is import_from_type:
                for imp_name in ImportBoundNameProjection(cur).names():  # type: ignore[arg-type]
                    bound_names.add(imp_name)
                    binding_nodes.setdefault(imp_name, []).append(cur)
                continue
            if cur_type is global_type:
                global_names.update(cur.names)  # type: ignore[attr-defined]
                continue
            if cur_type is nonlocal_type:
                nonlocal_names.update(cur.names)  # type: ignore[attr-defined]
                continue
            if cur_type is except_type:
                exc_name = cur.name  # type: ignore[attr-defined]
                if exc_name:
                    bound_names.add(exc_name)
                    binding_nodes.setdefault(exc_name, []).append(cur)
            elif cur_type is match_as_type:
                as_name = cur.name  # type: ignore[attr-defined]
                if as_name:
                    bound_names.add(as_name)
                    binding_nodes.setdefault(as_name, []).append(cur)
            elif cur_type is match_star_type:
                star_name = cur.name  # type: ignore[attr-defined]
                if star_name:
                    bound_names.add(star_name)
                    binding_nodes.setdefault(star_name, []).append(cur)
                continue
            elif cur_type is match_mapping_type:
                rest_name = cur.rest  # type: ignore[attr-defined]
                if rest_name:
                    bound_names.add(rest_name)
                    binding_nodes.setdefault(rest_name, []).append(cur)
            elif cur_type in comp_types:
                _ComprehensionContainingScopeBindingCollector(
                    bound_names, binding_nodes=binding_nodes
                ).generic_visit(cur)
                continue
            node_dict = cur.__dict__
            for field_name in cur_type._fields:
                child = node_dict.get(field_name)
                if child is None:
                    continue
                child_type = type(child)
                if child_type is list_type:
                    for item in child:
                        if isinstance(item, ast_type):
                            stack_append(item)
                elif isinstance(child, ast_type):
                    stack_append(child)

    def bind(self, names: Iterable[str], node: ast.AST) -> None:
        for name in names:
            self.bound_names.add(name)
            self.binding_nodes.setdefault(name, []).append(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bind((node.id,), node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.synchronous_function_nodes.append(node)
        self._visit_function_header(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function_header(node)

    def _visit_function_header(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        self.bind((node.name,), node)
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        for declared_annotation in declared_annotations(node):
            self.visit(declared_annotation)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.bind((node.name,), node)
        for expression in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expression)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self.bind((node.name.id,), node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)

    def visit_Import(self, node: ast.Import) -> None:
        self.bind(ImportBoundNameProjection(node).names(), node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.bind(ImportBoundNameProjection(node).names(), node)

    def visit_Global(self, node: ast.Global) -> None:
        self.global_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.nonlocal_names.update(node.names)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.bind(capture_names(node), node)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self.bind(capture_names(node), node)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self.bind(capture_names(node), node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self.bind(capture_names(node), node)
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        _ComprehensionContainingScopeBindingCollector(
            self.bound_names, binding_nodes=self.binding_nodes
        ).generic_visit(node)

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp


@dataclass(slots=True)
class ImportSeparatingScopeBindingCollector(ScopeBindingCollector):
    """The same bindings, with import statements kept apart from every other form."""

    imports: list[ast.Import | ast.ImportFrom] = field(default_factory=list)

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports.append(node)


class _ComprehensionContainingScopeBindingCollector(ScopeBindingCollector):
    """Only walrus targets escape a comprehension; headers retain normal ownership."""

    def visit_Name(self, node: ast.Name) -> None:
        return

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.bind(_store_names(node.target), node)
        self.visit(node.value)


def _store_names(target: ast.expr) -> tuple[str, ...]:
    return AssignmentTargetNameProjection(target).names


class LexicalScopeBindingAuthority:
    """Recover names bound by one lexical scope without entering child scopes."""

    @staticmethod
    def single_synchronous_function(
        nodes: Sequence[ast.stmt],
    ) -> ast.FunctionDef | None:
        """Project one direct `def`, refusing wrappers, async defs and extra statements.

        The existing visitor retains the actual declaration. Identity with the
        sole statement distinguishes a direct definition from one inside an if
        or other compound statement; this says nothing about executing it.
        """
        if len(nodes) != 1:
            return None
        collector = ScopeBindingCollector()
        collector.visit(nodes[0])
        if len(collector.synchronous_function_nodes) != 1:
            return None
        function = collector.synchronous_function_nodes[0]
        return function if function is nodes[0] else None

    @staticmethod
    def bound_names(nodes: Iterable[ast.AST]) -> frozenset[str]:
        ast_type = ast.AST
        list_type = list
        name_type = ast.Name
        store_type = ast.Store
        del_type = ast.Del
        func_type = ast.FunctionDef
        async_func_type = ast.AsyncFunctionDef
        class_type = ast.ClassDef
        type_alias_type = ast.TypeAlias
        lambda_type = ast.Lambda
        import_type = ast.Import
        import_from_type = ast.ImportFrom
        global_type = ast.Global
        nonlocal_type = ast.Nonlocal
        except_type = ast.ExceptHandler
        match_as_type = ast.MatchAs
        match_star_type = ast.MatchStar
        match_mapping_type = ast.MatchMapping
        comp_types = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

        bound: set[str] = set()
        stack: list[ast.AST] = list(nodes)
        stack_pop = stack.pop
        stack_append = stack.append
        while stack:
            cur = stack_pop()
            cur_type = type(cur)
            if cur_type is name_type:
                ctx_type = type(cur.ctx)  # type: ignore[attr-defined]
                if ctx_type is store_type or ctx_type is del_type:
                    bound.add(cur.id)  # type: ignore[attr-defined]
                continue
            if cur_type is func_type or cur_type is async_func_type:
                bound.add(cur.name)  # type: ignore[attr-defined]
                for dec in cur.decorator_list:  # type: ignore[attr-defined]
                    stack_append(dec)
                stack_append(cur.args)  # type: ignore[attr-defined]
                returns = cur.returns  # type: ignore[attr-defined]
                if returns is not None:
                    stack_append(returns)
                continue
            if cur_type is class_type:
                bound.add(cur.name)  # type: ignore[attr-defined]
                for dec in cur.decorator_list:  # type: ignore[attr-defined]
                    stack_append(dec)
                for base in cur.bases:  # type: ignore[attr-defined]
                    stack_append(base)
                for kw in cur.keywords:  # type: ignore[attr-defined]
                    stack_append(kw)
                continue
            if cur_type is type_alias_type:
                bound.add(cur.name.id)  # type: ignore[attr-defined]
                continue
            if cur_type is lambda_type:
                stack_append(cur.args)  # type: ignore[attr-defined]
                continue
            if cur_type is import_type:
                for alias in cur.names:  # type: ignore[attr-defined]
                    bound.add(alias.asname or alias.name.split(".", 1)[0])
                continue
            if cur_type is import_from_type:
                for alias in cur.names:  # type: ignore[attr-defined]
                    if alias.name != "*":
                        bound.add(alias.asname or alias.name)
                continue
            if cur_type is global_type or cur_type is nonlocal_type:
                continue
            if cur_type is except_type:
                exc_name = cur.name  # type: ignore[attr-defined]
                if exc_name:
                    bound.add(exc_name)
            elif cur_type is match_as_type:
                as_name = cur.name  # type: ignore[attr-defined]
                if as_name:
                    bound.add(as_name)
            elif cur_type is match_star_type:
                star_name = cur.name  # type: ignore[attr-defined]
                if star_name:
                    bound.add(star_name)
                continue
            elif cur_type is match_mapping_type:
                rest_name = cur.rest  # type: ignore[attr-defined]
                if rest_name:
                    bound.add(rest_name)
            elif cur_type in comp_types:
                _ComprehensionContainingScopeBindingCollector(
                    bound, binding_nodes={}
                ).generic_visit(cur)
                continue
            node_dict = cur.__dict__
            for field_name in cur_type._fields:
                child = node_dict.get(field_name)
                if child is None:
                    continue
                child_type = type(child)
                if child_type is list_type:
                    for item in child:
                        if isinstance(item, ast_type):
                            stack_append(item)
                elif isinstance(child, ast_type):
                    stack_append(child)
        return frozenset(bound)

    @classmethod
    def parameter_annotation(
        cls, read: ast.Name, ancestors: Sequence[ast.AST]
    ) -> ast.expr | None:
        """The annotation of the parameter a read of a name reads, when nothing rebinds it."""

        function = cls.bound_parameter(read, ancestors)
        return None if function is None else cls.declared_annotation(function, read.id)

    @classmethod
    def bound_parameter(
        cls, read: ast.Name, ancestors: Sequence[ast.AST]
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | None:
        """The function whose parameter a read of a name reads, when no rebinding reaches it.

        `ancestors` run from the module down to the read's parent. The read
        resolves in the nearest enclosing scope that binds the name: a
        comprehension targeting it, a class body it is read in directly, or a
        function whose body holds the read (a read in a function's defaults,
        decorators or annotations runs in the scope around it). The answer is
        that function only when the function declares
        it a positional or keyword parameter and no rebinding reaches the read: no
        binding in the function's own scope (assignment, augmented assignment,
        `del`, a `for` or `with` target, a walrus, `except E as name`, a match
        capture, an import, a nested `def` or `class`) that starts before the read
        or sits in a loop that also holds the read, and no nested scope declaring
        it `nonlocal`. A binding after the read, outside any loop around it, runs
        only once the read has taken the argument. A read reaching any other
        binding answers None.
        """

        name = read.id
        path = (*ancestors, read)
        crossed_function = False
        deferred = False
        for depth in range(len(ancestors) - 1, -1, -1):
            scope, child = path[depth], path[depth + 1]
            match scope:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                    body = scope.body if isinstance(scope.body, list) else [scope.body]
                    if not any(child is statement for statement in body):
                        continue
                    crossed_function = True
                    collector = ScopeBindingCollector()
                    for statement in body:
                        collector.visit(statement)
                    if name in cls.argument_names(scope):
                        bindings = collector.binding_nodes.get(name, ())
                        rebound = (
                            bool(bindings)
                            if deferred
                            else any(
                                cls.reaches(
                                    binding,
                                    read,
                                    cls._reaching_containers(path, depth),
                                )
                                for binding in bindings
                            )
                        ) or any(
                            isinstance(node, ast.Nonlocal) and name in node.names
                            for statement in body
                            for node in ast.walk(statement)
                        )
                        return None if rebound else scope
                    if name in (
                        collector.bound_names
                        | collector.global_names
                        | collector.nonlocal_names
                    ):
                        return None
                    deferred = True
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    if child is scope.generators[0].iter:
                        continue
                    crossed_function = True
                    if name in cls.bound_names(
                        generator.target for generator in scope.generators
                    ):
                        return None
                    if isinstance(scope, ast.GeneratorExp):
                        deferred = True
                case ast.ClassDef(body=body) if not crossed_function and any(
                    child is statement for statement in body
                ):
                    if name in cls.bound_names(body):
                        return None
        return None

    @staticmethod
    def _reaching_containers(
        path: Sequence[ast.AST], scope_depth: int
    ) -> tuple[ast.AST, ...]:
        """Enclosing loops, eager comprehensions, and ternary tests that can run
        a later binding before the read at `path[-1]`."""

        containers: list[ast.AST] = []
        for index in range(scope_depth + 1, len(path) - 1):
            node = path[index]
            if isinstance(
                node,
                ast.For
                | ast.AsyncFor
                | ast.While
                | ast.ListComp
                | ast.SetComp
                | ast.DictComp,
            ):
                containers.append(node)
            elif isinstance(node, ast.IfExp) and path[index + 1] is node.body:
                containers.append(node.test)
        return tuple(containers)

    @staticmethod
    def reaches(binding: ast.AST, read: ast.Name, loops: Sequence[ast.AST]) -> bool:
        """Whether a binding in a function's own scope can run before a read in it:
        it starts first, or one of the `loops` holding the read also holds it (the
        next pass reads what this one bound)."""

        if (binding.lineno, binding.col_offset) < (read.lineno, read.col_offset):
            return True
        return any(node is binding for loop in loops for node in ast.walk(loop))

    @classmethod
    def bound_once(cls, read: ast.Name, ancestors: Sequence[ast.AST]) -> bool:
        """Whether every value a read of a name can hold there comes from one
        reaching binding in its defining scope: a function (its parameter or one
        binding in its own scope that can run before `read`, none declaring it
        `global` or `nonlocal`, no nested scope declaring it `nonlocal`) or a
        comprehension (one target). A later binding strictly after `read` outside
        any enclosing loop, eager comprehension, or `IfExp.test` cannot reach
        `read`, unless `read` runs lazily inside a generator expression. A name
        bound in an enclosing function, a class body or the module can be rebound
        by code running between, so it is never bound once.

        `ancestors` run from the module down to the read's parent, as for
        `bound_parameter`."""

        name = read.id
        path = (*ancestors, read)
        deferred = False
        for depth in range(len(ancestors) - 1, -1, -1):
            scope, child = path[depth], path[depth + 1]
            match scope:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                    body = scope.body if isinstance(scope.body, list) else [scope.body]
                    if not any(child is statement for statement in body):
                        continue
                    collector = ScopeBindingCollector()
                    for statement in body:
                        collector.visit(statement)
                    if name in collector.global_names | collector.nonlocal_names or any(
                        isinstance(node, ast.Nonlocal) and name in node.names
                        for statement in body
                        for node in ast.walk(statement)
                    ):
                        return False
                    bindings = collector.binding_nodes.get(name, ())
                    is_parameter = name in cls.argument_names(scope)
                    if deferred:
                        return len(bindings) + is_parameter == 1
                    containers = cls._reaching_containers(path, depth)
                    reaching = is_parameter + sum(
                        1
                        for binding in bindings
                        if cls.reaches(binding, read, containers)
                    )
                    return reaching == 1
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    if child is scope.generators[0].iter:
                        continue
                    collector = ScopeBindingCollector()
                    for generator in scope.generators:
                        collector.visit(generator.target)
                    target_bindings = collector.binding_nodes.get(name, ())
                    if target_bindings:
                        return len(target_bindings) == 1
                    if isinstance(scope, ast.GeneratorExp):
                        deferred = True
                case ast.ClassDef():
                    return False
        return False

    @staticmethod
    def declared_annotation(
        function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, name: str
    ) -> ast.expr | None:
        """The annotation a function declares for its positional or keyword parameter `name`.

        A lambda declares none, and `*args: T` / `**kwargs: T` annotate the
        elements the parameter collects, not the parameter's value.
        """

        if isinstance(function, ast.Lambda):
            return None
        arguments = function.args
        return next(
            (
                argument.annotation
                for argument in (
                    *arguments.posonlyargs,
                    *arguments.args,
                    *arguments.kwonlyargs,
                )
                if argument.arg == name
            ),
            None,
        )

    @staticmethod
    def import_only_bindings(
        nodes: Iterable[ast.AST],
    ) -> tuple[frozenset[str], dict[str, ast.Import | ast.ImportFrom]]:
        """One scope's names bound by anything but an import, and each name bound
        by exactly one import and nothing else, with that import."""

        collector = ImportSeparatingScopeBindingCollector()
        for node in nodes:
            collector.visit(node)
        by_name: dict[str, list[ast.Import | ast.ImportFrom]] = defaultdict(list)
        for statement in collector.imports:
            for name in ImportBoundNameProjection(statement).names():
                by_name[name].append(statement)
        imported = {
            name: statement
            for name, (statement, *rest) in by_name.items()
            if not rest and name not in collector.bound_names
        }
        return (
            frozenset(collector.bound_names | (by_name.keys() - imported.keys())),
            imported,
        )

    @staticmethod
    def enclosing_comprehensions(
        reference: ast.AST,
        boundary: ast.AST,
        parents: Mapping[ast.AST, ast.AST],
    ) -> tuple[ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp, ...]:
        """Nearest lexical frames, excluding their outer-evaluated first iterable."""
        ancestry = [reference]
        while ancestry[-1] is not boundary:
            parent = parents.get(ancestry[-1])
            if parent is None:
                return ()
            ancestry.append(parent)
        return tuple(
            node
            for node in ancestry
            if isinstance(
                node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            )
            and node.generators[0].iter not in ancestry
        )

    @staticmethod
    def type_parameter_names(
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> frozenset[str]:
        """Names bound by a PEP695 declaration's type-parameter scope."""
        names: set[str] = set()
        for parameter in node.type_params:
            match parameter:
                case ast.TypeVar(name=name) | ast.ParamSpec(name=name) | ast.TypeVarTuple(name=name):
                    names.add(name)
                case _:
                    raise TypeError(f"Unknown AST type parameter: {type(parameter).__name__}")
        return frozenset(names)

    @staticmethod
    def argument_names(
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    ) -> frozenset[str]:
        arguments = node.args
        return frozenset(
            argument.arg
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
            )
        ) | frozenset(
            argument.arg for argument in (arguments.vararg, arguments.kwarg) if argument
        )


LEXICAL_SCOPE_BINDING_AUTHORITY = LexicalScopeBindingAuthority()
