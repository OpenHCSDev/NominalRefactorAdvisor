"""Escapes: the shapes a restated fact takes after a finding was closed by moving it.

Each family here observes one spelling that leaves the fact where it was and
takes it out of an older detector's sight: a definition numbered beside the
one whose name it wanted, a class family built and asked at one site, and a
method that renames one of its receiver's attributes.

Sites carry what one module shows. What decides a finding across modules (does
the unnumbered stem exist, does another module name the family, does any other
declaration of the method compute) is joined by the detectors from the facts
each family's module record carries.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from nominal_refactor_advisor.ast_tools import ModuleSyntaxIndex, ParsedModule
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)

MODULE_SYMBOL = "<module>"
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def qualified(owners: str, name: str) -> str:
    """The dotted symbol of a definition named `name` inside `owners`."""

    return name if owners == MODULE_SYMBOL else f"{owners}.{name}"


def statements_after_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    match body:
        case [ast.Expr(value=ast.Constant(value=str())), *rest]:
            return rest
    return body


def base_names(node: ast.ClassDef) -> tuple[str, ...]:
    """The simple name each base is written with, subscripts removed."""

    names: list[str] = []
    for base in node.bases:
        match base.value if isinstance(base, ast.Subscript) else base:
            case ast.Name(id=name) | ast.Attribute(attr=name):
                names.append(name)
    return tuple(names)


ScanSiteT = TypeVar("ScanSiteT", bound=RestatingSite)
ScanFactsT = TypeVar("ScanFactsT")


@dataclass(frozen=True)
class ScanModule(RestatingSiteModule, Generic[ScanSiteT, ScanFactsT]):
    """One module's sites, and the facts it adds to a join across the scan."""

    sites: tuple[ScanSiteT, ...]
    facts: ScanFactsT


class ScanSiteFamily(
    RestatingSiteFamily[ScanModule[ScanSiteT, ScanFactsT]],
    Generic[ScanSiteT, ScanFactsT],
):
    """A family whose module record carries facts beside its sites."""

    _registry_skip = True

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ScanModule[ScanSiteT, ScanFactsT]]:
        return [
            cls.item_type(
                module_name=parsed_module.module_name,
                sites=tuple(cls.sites(parsed_module)),
                facts=cls.facts(parsed_module),
            )
        ]

    @classmethod
    @abstractmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ScanSiteT]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def facts(cls, parsed_module: ParsedModule) -> ScanFactsT:
        """What this module says that decides another module's sites."""


# ---------------------------------------------------------------------------
# Numbered siblings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DefinitionNames:
    """Every class the scan declares by simple name, and each module's functions."""

    class_names: frozenset[str]
    function_names_by_module: dict[str, frozenset[str]]


@dataclass(frozen=True)
class NumberedDefinitionSite(RestatingSite, ABC):
    """A definition whose name ends in a counter: `group` is the name without it."""

    module_name: str

    @abstractmethod
    def restater(self) -> tuple[str, str, str]:
        """The scope one finding covers: where the stem's numbering is one decision."""

    @abstractmethod
    def numbers_existing(self, names: DefinitionNames) -> bool:
        """Whether the unnumbered stem is declared and this is not its member."""


@dataclass(frozen=True)
class NumberedClassSite(NumberedDefinitionSite):
    """`Stem2`: `detail` is the class name then its base names.

    A class the scan declares anywhere under the unnumbered name is the one whose
    name was taken, unless this class derives from it: `Stage2(Stage)` is a
    member of the family `Stage` names, numbered by its domain.
    """

    def restater(self) -> tuple[str, str, str]:
        return ("", "", self.group)

    def numbers_existing(self, names: DefinitionNames) -> bool:
        _name, *bases = self.detail
        return self.group in names.class_names and self.group not in bases


@dataclass(frozen=True)
class NumberedFunctionSite(NumberedDefinitionSite):
    """`stem_2`: a function or method, the counter set off by an underscore (a name
    like `read_format2` numbers its subject, not itself). The unnumbered stem must
    be declared in the same module, where one author numbered both."""

    def restater(self) -> tuple[str, str, str]:
        return (self.file_path, "", self.group)

    def numbers_existing(self, names: DefinitionNames) -> bool:
        return self.group in names.function_names_by_module.get(self.module_name, frozenset())


@dataclass(frozen=True)
class ModuleDefinitionNames:
    """The classes and the functions one module declares, by simple name."""

    class_names: tuple[str, ...]
    function_names: tuple[str, ...]


@dataclass(frozen=True)
class DefinitionNamesModule(ScanModule[NumberedDefinitionSite, ModuleDefinitionNames]):
    pass


class NumberedDefinitionSiteFamily(ScanSiteFamily[NumberedDefinitionSite, ModuleDefinitionNames]):
    """Every class, function or method whose name is letters, an optional
    underscore, then a counter of two or more."""

    item_type = DefinitionNamesModule
    NUMBERED: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?P<stem>.*[A-Za-z])_?(?P<number>\d+)$"
    )
    FIRST_GENERATED_NUMBER: ClassVar[int] = 2
    FUNCTION_COUNTER_SEPARATOR: ClassVar[str] = "_"

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> ModuleDefinitionNames:
        index = parsed_module.syntax_index
        return ModuleDefinitionNames(
            class_names=tuple(
                sorted({node.name for _index, node in index.indexed_nodes_of_type(ast.ClassDef)})
            ),
            function_names=tuple(sorted({node.name for _index, node in cls.functions(index)})),
        )

    @staticmethod
    def functions(index: ModuleSyntaxIndex) -> Iterator[tuple[int, FunctionNode]]:
        yield from index.indexed_nodes_of_type(ast.FunctionDef)
        yield from index.indexed_nodes_of_type(ast.AsyncFunctionDef)

    @classmethod
    def stem_of(cls, name: str) -> str | None:
        match = cls.NUMBERED.match(name)
        if match is None or int(match.group("number")) < cls.FIRST_GENERATED_NUMBER:
            return None
        return match.group("stem")

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[NumberedDefinitionSite]:
        index = parsed_module.syntax_index
        for node_index, node in index.indexed_nodes_of_type(ast.ClassDef):
            stem = cls.stem_of(node.name)
            if stem is not None:
                yield NumberedClassSite(
                    file_path=parsed_module.file_path,
                    lineno=node.lineno,
                    symbol=qualified(index.lexical_symbol(node_index), node.name),
                    group=stem,
                    detail=(node.name, *base_names(node)),
                    module_name=parsed_module.module_name,
                )
        for function_index, function in cls.functions(index):
            stem = cls.stem_of(function.name)
            if stem is not None and function.name.startswith(
                stem + cls.FUNCTION_COUNTER_SEPARATOR
            ):
                yield NumberedFunctionSite(
                    file_path=parsed_module.file_path,
                    lineno=function.lineno,
                    symbol=qualified(index.lexical_symbol(function_index), function.name),
                    group=stem,
                    detail=(function.name,),
                    module_name=parsed_module.module_name,
                )


# ---------------------------------------------------------------------------
# Single-site families
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleSiteFamilySite(RestatingSite):
    """A module-level family whose members are all built in `selector` and whose
    every method is asked once: `group` is the base, `detail` the members,
    `asked` the methods, `consumers` the functions that ask them."""

    module_name: str
    selector: str
    asked: tuple[str, ...]
    consumers: tuple[str, ...]

    @property
    def confined_names(self) -> tuple[str, ...]:
        """The names another module would have to write to build or ask the family."""

        return (self.group, *self.detail, *self.asked)


@dataclass(frozen=True)
class NamedElsewhereModule(ScanModule[SingleSiteFamilySite, tuple[str, ...]]):
    """`facts`: every name the module imports by `from ... import`, or reads as an
    attribute: the ways one module names a class another declares."""


@dataclass(frozen=True)
class _ModuleFamily:
    base: ast.ClassDef
    members: tuple[ast.ClassDef, ...]

    @property
    def declared(self) -> tuple[ast.ClassDef, ...]:
        return (self.base, *self.members)

    @property
    def member_names(self) -> frozenset[str]:
        return frozenset(member.name for member in self.members)

    @property
    def own_nodes(self) -> frozenset[int]:
        return frozenset(id(node) for declared in self.declared for node in ast.walk(declared))

    @property
    def interface(self) -> frozenset[str]:
        """The methods two or more of the family's classes declare: what a holder
        of a member can ask without knowing which member it holds."""

        declared = Counter(
            statement.name
            for owner in self.declared
            for statement in owner.body
            if isinstance(statement, FunctionNode) and not _is_dunder(statement.name)
        )
        return frozenset(name for name, count in declared.items() if count >= 2)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class SingleSiteFamilySiteFamily(ScanSiteFamily[SingleSiteFamilySite, tuple[str, ...]]):
    """A base class with two or more subclasses, all at one module's top level,
    where each member is constructed exactly once, every construction is in one
    function, and each method of the family's interface is read as an attribute
    exactly once in the module.

    The constructing function decides a branch and each method carries one
    consumer's arm of it, so the family is that one branch as declarations. A
    family decoded once and asked at many sites (a strategy chosen at a
    boundary) has methods read more than once and is not this site; neither is
    one whose classes or methods another module names.
    """

    item_type = NamedElsewhereModule
    MINIMUM_MEMBERS: ClassVar[int] = 2

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> tuple[str, ...]:
        named: set[str] = set()
        for node in ast.walk(parsed_module.module):
            match node:
                case ast.ImportFrom(names=aliases):
                    named.update(alias.name for alias in aliases)
                case ast.Attribute(attr=attribute):
                    named.add(attribute)
        return tuple(sorted(named))

    @classmethod
    def module_families(cls, module: ast.Module) -> Iterator[_ModuleFamily]:
        classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
        children: dict[str, list[ast.ClassDef]] = defaultdict(list)
        for node in classes.values():
            for base in base_names(node):
                if base in classes:
                    children[base].append(node)
        derived = {child.name for nodes in children.values() for child in nodes}
        for name, node in classes.items():
            if name in derived or name not in children:
                continue
            members: list[ast.ClassDef] = []
            pending = list(children[name])
            while pending:
                member = pending.pop()
                members.append(member)
                pending.extend(children.get(member.name, ()))
            if len(members) >= cls.MINIMUM_MEMBERS:
                yield _ModuleFamily(node, tuple(sorted(members, key=lambda member: member.lineno)))

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[SingleSiteFamilySite]:
        families = tuple(cls.module_families(parsed_module.module))
        if not families:
            return
        index = parsed_module.syntax_index
        constructions: dict[str, list[str]] = defaultdict(list)
        for node_index, call in index.indexed_nodes_of_type(ast.Call):
            match call.func:
                case ast.Name(id=name):
                    constructions[name].append(index.lexical_symbol(node_index))
        attribute_reads = tuple(
            (node_index, node)
            for node_index, node in index.indexed_nodes_of_type(ast.Attribute)
            if isinstance(node.ctx, ast.Load)
        )
        for family in families:
            built = {name: constructions.get(name, []) for name in family.member_names}
            selectors = {symbol for symbols in built.values() for symbol in symbols}
            interface = family.interface
            if (
                not interface
                or any(len(symbols) != 1 for symbols in built.values())
                or len(selectors) != 1
            ):
                continue
            own_nodes = family.own_nodes
            asked: dict[str, list[str]] = defaultdict(list)
            for node_index, node in attribute_reads:
                if node.attr in interface and id(node) not in own_nodes:
                    asked[node.attr].append(index.lexical_symbol(node_index))
            if asked.keys() != interface or any(len(symbols) != 1 for symbols in asked.values()):
                continue
            (selector,) = selectors
            yield SingleSiteFamilySite(
                file_path=parsed_module.file_path,
                lineno=family.base.lineno,
                symbol=family.base.name,
                group=family.base.name,
                detail=tuple(member.name for member in family.members),
                module_name=parsed_module.module_name,
                selector=selector,
                asked=tuple(sorted(interface)),
                consumers=tuple(sorted({symbols[0] for symbols in asked.values()})),
            )


# ---------------------------------------------------------------------------
# Attribute alias methods
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassMethods:
    """One class by simple name: the bases it is written with, and the methods it
    declares any other way than by returning one attribute of its receiver
    (computing bodies and stubs alike: either makes the name an interface)."""

    name: str
    bases: tuple[str, ...]
    declared_otherwise: tuple[str, ...]


@dataclass(frozen=True)
class MethodDeclarationsModule(ScanModule[RestatingSite, tuple[ClassMethods, ...]]):
    pass


class AttributeAliasSiteFamily(ScanSiteFamily[RestatingSite, tuple[ClassMethods, ...]]):
    """A method whose whole body returns one public attribute of its own receiver,
    bare or through `str(...)`, under a different public name.

    `group` is the method name and `detail` is `(attribute, class)`. A property
    over a private attribute publishes state and is not this site.
    """

    item_type = MethodDeclarationsModule
    TEXT_COERCION: ClassVar[str] = str.__name__
    PRIVATE_PREFIX: ClassVar[str] = "_"

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> tuple[ClassMethods, ...]:
        index = parsed_module.syntax_index
        return tuple(
            ClassMethods(
                name=owner.name,
                bases=base_names(owner),
                declared_otherwise=tuple(
                    sorted(
                        statement.name
                        for statement in owner.body
                        if isinstance(statement, FunctionNode)
                        and cls.aliased_attribute(statement) is None
                    )
                ),
            )
            for _index, owner in index.indexed_nodes_of_type(ast.ClassDef)
        )

    @staticmethod
    def methods(parsed_module: ParsedModule) -> Iterator[tuple[str, FunctionNode]]:
        index = parsed_module.syntax_index
        for _index, owner in index.indexed_nodes_of_type(ast.ClassDef):
            for statement in owner.body:
                if isinstance(statement, FunctionNode):
                    yield owner.name, statement

    @classmethod
    def aliased_attribute(cls, method: FunctionNode) -> str | None:
        if any(
            ast.unparse(decorator).rsplit(".", 1)[-1] == staticmethod.__name__
            for decorator in method.decorator_list
        ):
            return None
        match method.args.args, statements_after_docstring(method.body):
            case [ast.arg(arg=receiver), *_], [ast.Return(value=ast.expr() as value)]:
                return cls.receiver_attribute(value, receiver)
        return None

    @classmethod
    def receiver_attribute(cls, value: ast.expr, receiver: str) -> str | None:
        match value:
            case ast.Call(func=ast.Name(id=coercion), args=[inner], keywords=[]) if (
                coercion == cls.TEXT_COERCION
            ):
                return cls.receiver_attribute(inner, receiver)
            case ast.Attribute(value=ast.Name(id=name), attr=attribute) if name == receiver:
                return attribute
        return None

    @classmethod
    def is_public(cls, name: str) -> bool:
        return not name.startswith(cls.PRIVATE_PREFIX)

    @classmethod
    def renamed_attribute(cls, method: FunctionNode) -> str | None:
        """The public attribute a public method returns under another name."""

        attribute = cls.aliased_attribute(method)
        if attribute is None or attribute == method.name:
            return None
        return attribute if cls.is_public(attribute) and cls.is_public(method.name) else None

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for owner, method in cls.methods(parsed_module):
            attribute = cls.renamed_attribute(method)
            if attribute is None:
                continue
            yield cls.site(
                parsed_module,
                method,
                f"{owner}.{method.name}",
                method.name,
                (attribute, owner),
            )
