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
from dataclasses import dataclass, replace
from functools import cached_property
from typing import ClassVar, Generic, TypeVar

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    ModuleSyntaxIndex,
    ParsedModule,
    PresenceSiteModuleFamilyMixin,
)
from nominal_refactor_advisor.foreign_family import ClassDefinition, FunctionDefinition
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteModule,
    SiteModuleFamily,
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


def local_base_names(node: ast.ClassDef) -> tuple[str, ...]:
    """Unqualified base names (excluding `module.Base`), subscripts unwrapped."""

    return tuple(
        chain[0]
        for base in node.bases
        if (chain := ExpressionReference.decoded(base).attribute_chain) is not None and len(chain) == 1
    )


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
    PresenceSiteModuleFamilyMixin,
    SiteModuleFamily[ScanModule[ScanSiteT, ScanFactsT]],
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

    is_class_site: ClassVar[bool] = False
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

    is_class_site: ClassVar[bool] = True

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
class FamilyMethodRead:
    """One attribute read and its lexical function and top-level class."""

    name: str
    consumer: str
    owner: str


@dataclass(frozen=True)
class FamilyMethodReads:
    """Reads grouped once by owning class, so excluding a family needs no rescan."""

    consumers_by_owner: dict[str, tuple[str, ...]]
    count: int

    def outside_count(self, owners: frozenset[str]) -> int:
        return self.count - sum(len(self.consumers_by_owner.get(owner, ())) for owner in owners)

    def outside_consumers(self, owners: frozenset[str]) -> tuple[str, ...]:
        return tuple(
            consumer
            for owner, consumers in self.consumers_by_owner.items()
            if owner not in owners
            for consumer in consumers
        )


@dataclass(frozen=True)
class SingleSiteModuleUses:
    """Module names and attribute reads, including the scopes needed by inherited interfaces."""

    named: tuple[str, ...]
    attr_read_counts: tuple[tuple[str, int], ...]
    method_reads: tuple[FamilyMethodRead, ...]

    @cached_property
    def reads_by_method(self) -> dict[str, FamilyMethodReads]:
        grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for read in self.method_reads:
            grouped[read.name][read.owner].append(read.consumer)
        return {
            name: FamilyMethodReads(
                consumers_by_owner={owner: tuple(consumers) for owner, consumers in owners.items()},
                count=sum(len(consumers) for consumers in owners.values()),
            )
            for name, owners in grouped.items()
        }


@dataclass(frozen=True)
class SingleSiteFamilySite(RestatingSite):
    """A module-level family whose members are all built in `selector` and whose
    every method is asked once: `group` is the base, `detail` the members,
    `asked` the methods, `consumers` the functions that ask them."""

    module_name: str
    selector: str
    asked: tuple[str, ...]
    consumers: tuple[str, ...]

    def projected(
        self, interface: frozenset[str], uses: SingleSiteModuleUses
    ) -> SingleSiteFamilySite | None:
        """Apply the local-use rule to the interface selected by the repository MRO."""

        if not interface:
            return None
        owners = frozenset((self.group, *self.detail))
        consumers: list[str] = []
        for name in sorted(interface):
            reads = uses.reads_by_method.get(name)
            if reads is None or reads.outside_count(owners) != 1:
                return None
            consumers.extend(reads.outside_consumers(owners))
        return replace(self, asked=tuple(sorted(interface)), consumers=tuple(sorted(set(consumers))))

    @property
    def confined_names(self) -> tuple[str, ...]:
        """The names another module would have to write to build or ask the family."""

        return (self.group, *self.detail, *self.asked)

    def record_focused_needs(
        self,
        needed_confined: set[str],
        needed_attr_counts: set[str],
    ) -> None:
        """Record which cross-module name/attribute facts this site needs for admission."""

        del needed_attr_counts
        needed_confined.update(self.confined_names)

    def admitted_by(
        self,
        modules_by_name: dict[str, frozenset[str]],
        attr_reads_by_name: dict[str, int],
    ) -> bool:
        del attr_reads_by_name
        return all(
            modules_by_name.get(name, frozenset()) <= {self.module_name}
            for name in self.confined_names
        )

    def summary_sentence(self, listed_members: str, listed_asked: str, listed_consumers: str) -> str:
        return (
            f"`{self.group}` and its {len(self.detail)} members "
            f"({listed_members}) are each constructed "
            f"once, all in `{self.selector}`; {listed_asked} "
            f"is asked once, in {listed_consumers}; "
            "no other module names them."
        )


@dataclass(frozen=True)
class RegistrySingleSiteFamilySite(SingleSiteFamilySite):
    """An `AutoRegisterMeta` / `__registry__` dispatch family confined to one module
    and queried at 1–2 sites, or declaring empty key-only sibling subclasses."""

    query_count: int = 0
    empty_key_siblings: tuple[str, ...] = ()

    def projected(
        self, interface: frozenset[str], uses: SingleSiteModuleUses
    ) -> SingleSiteFamilySite | None:
        del uses
        if not interface:
            return None
        return replace(self, asked=tuple(sorted(interface)))

    @property
    def confined_names(self) -> tuple[str, ...]:
        return (self.group, *self.detail)

    def summary_sentence(self, listed_members: str, listed_asked: str, listed_consumers: str) -> str:
        if len(self.empty_key_siblings) >= 2:
            empty_list = ", ".join(f"`{name}`" for name in self.empty_key_siblings)
            return (
                f"`{self.group}` is a module-local registry dispatch family with "
                f"{len(self.detail)} members ({listed_members}), queried {self.query_count} "
                f"time(s) in {listed_consumers}, with {len(self.empty_key_siblings)} empty "
                f"key-only sibling(s) ({empty_list}); no other module names it."
            )
        return (
            f"`{self.group}` is a module-local registry dispatch family with "
            f"{len(self.detail)} members ({listed_members}) queried only "
            f"{self.query_count} time(s) in {listed_consumers}; no other module names it."
        )


@dataclass(frozen=True)
class OptionalWrapperFamilySite(SingleSiteFamilySite):
    """A 2-member `(0-field absent, 1-field held)` `from_optional` wrapper whose
    interface methods are read at most twice across the entire repository."""

    MAX_REPO_INTERFACE_READS: ClassVar[int] = 2

    def projected(
        self, interface: frozenset[str], uses: SingleSiteModuleUses
    ) -> SingleSiteFamilySite | None:
        if not interface or len(interface) > 2:
            return None
        owners = frozenset((self.group, *self.detail))
        consumers: set[str] = set()
        for name in interface:
            reads = uses.reads_by_method.get(name)
            if reads is not None:
                if reads.count > self.MAX_REPO_INTERFACE_READS:
                    return None
                consumers.update(reads.outside_consumers(owners))
        return replace(
            self, asked=tuple(sorted(interface)), consumers=tuple(sorted(consumers)) or (MODULE_SYMBOL,)
        )

    def record_focused_needs(
        self,
        needed_confined: set[str],
        needed_attr_counts: set[str],
    ) -> None:
        del needed_confined
        needed_attr_counts.update(self.asked)

    def admitted_by(
        self,
        modules_by_name: dict[str, frozenset[str]],
        attr_reads_by_name: dict[str, int],
    ) -> bool:
        del modules_by_name
        return bool(self.asked) and all(
            0 < attr_reads_by_name.get(method, 0) <= self.MAX_REPO_INTERFACE_READS
            for method in self.asked
        )

    def summary_sentence(self, listed_members: str, listed_asked: str, listed_consumers: str) -> str:
        return (
            f"`{self.group}` is a 2-member `from_optional` wrapper ({listed_members}) "
            f"whose interface ({listed_asked}) is called at most "
            f"{self.MAX_REPO_INTERFACE_READS} time(s) across the scan "
            f"(in {listed_consumers})."
        )


@dataclass(frozen=True)
class NamedElsewhereModule(ScanModule[SingleSiteFamilySite, SingleSiteModuleUses]):
    """`facts`: every name the module imports by `from ... import` or reads as an
    attribute, plus per-attribute load counts across the module."""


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

    @property
    def is_registry_family(self) -> bool:
        """Whether the base uses `AutoRegisterMeta` or declares `__registry__`."""

        for kw in self.base.keywords:
            if kw.arg == "metaclass" and ast.unparse(kw.value).rsplit(".", 1)[-1] == "AutoRegisterMeta":
                return True
        probe = _RegistryDeclProbe()
        for stmt in self.base.body:
            probe.visit(stmt)
            if probe.declares_registry:
                return True
        return False

    @property
    def is_dispatch_strategy_family(self) -> bool:
        """Whether the family uses the `_dispatch_strategy` parameter convention."""

        return any(
            stmt.args.args and stmt.args.args[0].arg == "_dispatch_strategy"
            for owner in self.declared
            for stmt in FunctionDefinition.within(owner.body)
        )

    @property
    def has_empty_concrete_subclass_chain(self) -> bool:
        """Whether any zero-method member only rebinds a single literal key already
        bound on its concrete method-bearing parent (literal-set alias cheat)."""

        members_by_name = {member.name: member for member in self.members}
        for member in self.members:
            key_name = _sole_constant_assignment_name(member)
            if not key_name:
                continue
            for base in base_names(member):
                parent = members_by_name.get(base)
                if parent is None:
                    continue
                if _has_method_and_constant_key(parent, key_name):
                    return True
        return False

    @property
    def empty_key_siblings(self) -> tuple[str, ...]:
        """Members whose body contains zero method declarations (key-only aliases)."""

        return tuple(
            member.name
            for member in self.members
            if not any(FunctionDefinition.within(member.body))
        )

    @property
    def is_two_member_optional_wrapper(self) -> bool:
        """Whether this is a 2-member `(0-field absent, 1-field held)` `from_optional` family."""

        if len(self.members) != 2:
            return False
        has_from_optional = any(
            stmt.name == "from_optional"
            for stmt in FunctionDefinition.within(self.base.body)
        )
        if not has_from_optional:
            return False
        field_counts = sorted(_annotated_instance_field_count(member) for member in self.members)
        return field_counts == [0, 1]


class _RegistryDeclProbe(ast.NodeVisitor):
    """Whether a class-body statement declares `__registry__`."""

    def __init__(self) -> None:
        self.declares_registry = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if ExpressionReference.decoded(node.target).identifier == "__registry__":
            self.declares_registry = True

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and (
            ExpressionReference.decoded(node.targets[0]).identifier == "__registry__"
        ):
            self.declares_registry = True


class _ConstantKeyAssignProbe(ast.NodeVisitor):
    """Extract target name when a statement is `name = <constant literal>`."""

    def __init__(self) -> None:
        self.key_name = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = ExpressionReference.decoded(node.targets[0]).identifier
        if not name:
            return
        const_probe = _IsConstantProbe()
        const_probe.visit(node.value)
        if const_probe.is_constant:
            self.key_name = name


class _IsConstantProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_constant = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Constant(self, node: ast.Constant) -> None:
        del node
        self.is_constant = True


def _sole_constant_assignment_name(node: ast.ClassDef) -> str:
    """Return key name if class body (after docstring) is only `key = <constant>`."""

    if any(FunctionDefinition.within(node.body)):
        return ""
    stmts = statements_after_docstring(node.body)
    if len(stmts) != 1:
        return ""
    probe = _ConstantKeyAssignProbe()
    probe.visit(stmts[0])
    return probe.key_name


def _has_method_and_constant_key(node: ast.ClassDef, key_name: str) -> bool:
    """Whether `node` declares at least one method and assigns `key_name = <constant>`."""

    if not any(FunctionDefinition.within(node.body)):
        return False
    for stmt in statements_after_docstring(node.body):
        probe = _ConstantKeyAssignProbe()
        probe.visit(stmt)
        if probe.key_name == key_name:
            return True
    return False


class _InstanceFieldCountProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.count = 0

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not ExpressionReference.decoded(node.target).identifier:
            return
        ann_head = ast.unparse(node.annotation).split("[", 1)[0].rsplit(".", 1)[-1]
        if ann_head != "ClassVar":
            self.count += 1


def _annotated_instance_field_count(node: ast.ClassDef) -> int:
    probe = _InstanceFieldCountProbe()
    for stmt in node.body:
        probe.visit(stmt)
    return probe.count


class _ModuleUseCollector(ast.NodeVisitor):
    """Collect imported names, attribute names, and load-context attribute counts."""

    def __init__(self) -> None:
        self.named: set[str] = set()
        self.attr_counts: Counter[str] = Counter()

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.named.update(alias.name for alias in node.names)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.named.add(node.attr)
        match node.ctx:
            case ast.Load():
                self.attr_counts[node.attr] += 1
        self.generic_visit(node)


def is_load_context(ctx: ast.expr_context) -> bool:
    """Whether an AST expression context node is `ast.Load`."""

    match ctx:
        case ast.Load():
            return True
    return False


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class SingleSiteFamilySiteFamily(ScanSiteFamily[SingleSiteFamilySite, SingleSiteModuleUses]):
    """A base class with two or more subclasses, all at one module's top level,
    that exists only as a 1–2-site dispatch relocation:
    1. Direct-construction single-site families (each member built once in one function,
       every shared method asked once, confined to the module);
    2. Module-local `AutoRegisterMeta` / `__registry__` dispatch families queried at
       1–2 sites or carrying 2+ empty key-only sibling subclasses;
    3. 2-member `(0-field absent, 1-field held)` `from_optional` wrappers whose
       shared interface methods are called at most twice across the repository.
    """

    item_type = NamedElsewhereModule
    MINIMUM_MEMBERS: ClassVar[int] = 2
    MAX_REGISTRY_SITES: ClassVar[int] = 2

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> SingleSiteModuleUses:
        collector = _ModuleUseCollector()
        collector.visit(parsed_module.module)
        index = parsed_module.syntax_index
        classes = frozenset(node.name for node in ClassDefinition.within(parsed_module.module.body))
        reads: list[FamilyMethodRead] = []
        for node_index, node in index.indexed_nodes_of_type(ast.Attribute):
            if not isinstance(node.ctx, ast.Load):
                continue
            consumer = index.lexical_symbol(node_index)
            prefix = consumer.partition(".")[0]
            reads.append(FamilyMethodRead(node.attr, consumer, prefix if prefix in classes else ""))
        return SingleSiteModuleUses(
            named=tuple(sorted(collector.named)),
            attr_read_counts=tuple(sorted(collector.attr_counts.items())),
            method_reads=tuple(reads),
        )

    @classmethod
    def module_families(cls, module: ast.Module) -> Iterator[_ModuleFamily]:
        classes = {node.name: node for node in module.body if isinstance(node, ast.ClassDef)}
        children: dict[str, list[ast.ClassDef]] = defaultdict(list)
        for node in classes.values():
            for base in local_base_names(node):
                if base in classes and base != node.name:
                    children[base].append(node)
        derived = {child.name for nodes in children.values() for child in nodes}
        for name, node in classes.items():
            if name in derived or name not in children:
                continue
            members: list[ast.ClassDef] = []
            seen: set[str] = {name}
            pending = list(children[name])
            while pending:
                member = pending.pop()
                if member.name in seen:
                    continue
                seen.add(member.name)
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
        name_loads: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for node_index, node in index.indexed_nodes_of_type(ast.Name):
            if isinstance(node.ctx, ast.Load):
                name_loads[node.id].append((id(node), index.lexical_symbol(node_index)))
        for family in families:
            interface = family.interface
            own_nodes = family.own_nodes

            # 1. Registry-backed (`AutoRegisterMeta` / `__registry__`) cheat dispatch families:
            #    only flag stateless `_dispatch_strategy` trampolines queried at 1-2 sites, or
            #    empty key-only sibling chains (duplicating one body across N literal-key classes).
            if family.is_registry_family:
                base_refs = [
                    symbol
                    for node_id, symbol in name_loads.get(family.base.name, ())
                    if node_id not in own_nodes
                ]
                empty_siblings = family.empty_key_siblings
                is_empty_chain = (
                    family.has_empty_concrete_subclass_chain
                    and len(empty_siblings) >= 1
                )
                is_single_site_strategy = (
                    family.is_dispatch_strategy_family
                    and 1 <= len(base_refs) <= cls.MAX_REGISTRY_SITES
                )
                if is_empty_chain or is_single_site_strategy:
                    consumers = tuple(sorted(set(base_refs))) or (MODULE_SYMBOL,)
                    yield RegistrySingleSiteFamilySite(
                        file_path=parsed_module.file_path,
                        lineno=family.base.lineno,
                        symbol=family.base.name,
                        group=family.base.name,
                        detail=tuple(member.name for member in family.members),
                        module_name=parsed_module.module_name,
                        selector=consumers[0],
                        asked=tuple(sorted(interface)),
                        consumers=consumers,
                        query_count=len(base_refs),
                        empty_key_siblings=empty_siblings,
                    )
                    continue

            # 2. Synthetic 2-member `(0-field absent, 1-field held)` `from_optional` wrappers.
            if family.is_two_member_optional_wrapper:
                yield OptionalWrapperFamilySite(
                    file_path=parsed_module.file_path,
                    lineno=family.base.lineno,
                    symbol=family.base.name,
                    group=family.base.name,
                    detail=tuple(member.name for member in family.members),
                    module_name=parsed_module.module_name,
                    selector=f"{family.base.name}.from_optional",
                    asked=tuple(sorted(interface)),
                    consumers=(MODULE_SYMBOL,),
                )
                continue

            # 3. Direct-construction single-site families.
            built = {name: constructions.get(name, []) for name in family.member_names}
            selectors = {symbol for symbols in built.values() for symbol in symbols}
            if any(len(symbols) != 1 for symbols in built.values()) or len(selectors) != 1:
                continue
            # Interface/use admission follows the repository's effective MRO, not
            # the subset of methods still declared in these class bodies.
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
                consumers=(),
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


class _NonStrAttributeCollector(ast.NodeVisitor):
    """Collect annotated class attributes whose declared annotation is not `str`."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        attr_name = ExpressionReference.decoded(node.target).identifier
        if not attr_name:
            return
        ann_text = ast.unparse(node.annotation).strip()
        if ann_text not in {"str", "builtins.str", "'str'", '"str"'}:
            self.names.add(attr_name)


class _CoercedReceiverAttrProbe(ast.NodeVisitor):
    """Extract `(attr_name, via_str)` from `self.attr` or `str(self.attr)`."""

    def __init__(self, receiver: str, text_coercion: str) -> None:
        self._receiver = receiver
        self._text_coercion = text_coercion
        self.attr_name = ""
        self.via_str = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if ExpressionReference.decoded(node.value).identifier == self._receiver:
            self.attr_name = node.attr

    def visit_Call(self, node: ast.Call) -> None:
        if (
            ExpressionReference.decoded(node.func).identifier == self._text_coercion
            and len(node.args) == 1
            and not node.keywords
        ):
            inner = _CoercedReceiverAttrProbe(self._receiver, self._text_coercion)
            inner.visit(node.args[0])
            if inner.attr_name:
                self.attr_name = inner.attr_name
                self.via_str = True


def _iter_class_defs(body: list[ast.stmt]) -> Iterator[ast.ClassDef]:
    """Yield every `ClassDef` in statement bodies without descending into expressions."""

    stack: list[ast.stmt] = list(reversed(body))
    while stack:
        stmt = stack.pop()
        match stmt:
            case ast.ClassDef(body=nested):
                yield stmt
                stack.extend(reversed(nested))
            case ast.FunctionDef(body=nested) | ast.AsyncFunctionDef(body=nested) | ast.With(body=nested) | ast.AsyncWith(body=nested):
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


def _decorator_disallows_alias(decorator: ast.expr) -> bool:
    """Return True when a method decorator is a call or `staticmethod`."""

    match decorator:
        case ast.Call():
            return True
        case ast.Name(id=name):
            return name == staticmethod.__name__
        case ast.Attribute(attr=name, value=cur):
            if name == staticmethod.__name__:
                return True
            while True:
                match cur:
                    case ast.Attribute(value=inner):
                        cur = inner
                    case ast.Name():
                        return False
                    case _:
                        break
    decorator_text = ast.unparse(decorator)
    return (
        "(" in decorator_text
        or decorator_text.rsplit(".", 1)[-1] == staticmethod.__name__
    )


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
        if "class " not in parsed_module.source:
            return ()
        return tuple(
            ClassMethods(
                name=owner.name,
                bases=base_names(owner),
                declared_otherwise=tuple(
                    sorted(
                        statement.name
                        for statement in owner.body
                        if isinstance(statement, FunctionNode)
                        and cls.aliased_attribute(statement, owner) is None
                    )
                ),
            )
            for owner in _iter_class_defs(parsed_module.module.body)
        )

    @staticmethod
    def methods(parsed_module: ParsedModule) -> Iterator[tuple[ast.ClassDef, FunctionNode]]:
        if "class " not in parsed_module.source:
            return
        for owner in _iter_class_defs(parsed_module.module.body):
            for statement in owner.body:
                if isinstance(statement, FunctionNode):
                    yield owner, statement

    @staticmethod
    def _declared_non_str_attributes(owner: ast.ClassDef) -> frozenset[str]:
        probe = _NonStrAttributeCollector()
        for stmt in owner.body:
            probe.visit(stmt)
        return frozenset(probe.names)

    @classmethod
    def aliased_attribute(
        cls, method: FunctionNode, owner: ast.ClassDef
    ) -> str | None:
        match method.args.args, statements_after_docstring(method.body):
            case [ast.arg(arg=receiver), *_], [ast.Return(value=ast.expr() as value)]:
                cur: ast.expr = value
                via_str = False
                while True:
                    match cur:
                        case ast.Attribute(value=ast.Name(id=recv), attr=attr_name) if (
                            recv == receiver
                        ):
                            break
                        case ast.Call(
                            func=ast.Name(id=fn),
                            args=[inner],
                            keywords=[],
                        ) if fn == cls.TEXT_COERCION:
                            via_str = True
                            cur = inner
                        case _:
                            return None
                for decorator in method.decorator_list:
                    if _decorator_disallows_alias(decorator):
                        return None
                if via_str and attr_name in cls._declared_non_str_attributes(owner):
                    return None
                return attr_name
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
    def renamed_attribute(
        cls, method: FunctionNode, owner: ast.ClassDef
    ) -> str | None:
        """The public attribute a public method returns under another name."""

        attribute = cls.aliased_attribute(method, owner)
        if attribute is None or attribute == method.name:
            return None
        return attribute if cls.is_public(attribute) and cls.is_public(method.name) else None

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for owner, method in cls.methods(parsed_module):
            attribute = cls.renamed_attribute(method, owner)
            if attribute is None:
                continue
            yield cls.site(
                parsed_module,
                method,
                f"{owner.name}.{method.name}",
                method.name,
                (attribute, owner.name),
            )
