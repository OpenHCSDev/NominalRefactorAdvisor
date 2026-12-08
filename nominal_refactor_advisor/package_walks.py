"""Package walks a call declares: a family method that imports a package's modules,
handed an imported package, finds its members there."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Self

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.class_index import module_import_aliases
from nominal_refactor_advisor.registration_facets import (
    FamilyWalkRoot,
    PackageWalkRoot,
    UnresolvedWalkRoot,
    registry_config_walk_root,
    static_module_name,
)

WALKS_RECURSIVELY = {"iter_modules": False, "walk_packages": True}
"""The standard library's module walks, by name, and whether each descends into subpackages."""


@dataclass(frozen=True)
class Walker:
    """A function whose `position`th argument is the package it walks."""

    position: int
    recursive: bool


@dataclass(frozen=True)
class PackageWalkCall:
    """`receiver.method(package, ...)`: a call that may walk `package` for `receiver`'s members."""

    receiver: str
    method: str
    package: str


@dataclass(frozen=True)
class KeywordWalk:
    """A metaclass whose `__new__` hands its `keyword` class keyword to
    `RegistryConfig(discovery_package=...)`: a class naming it there walks that package."""

    keyword: str
    recursive: bool


@dataclass(frozen=True)
class ClassKeyword:
    """One class-header keyword: the package name it spells statically, if it does."""

    package: str | None
    expression: str

    def _keyword_root(self, recursive):
        if self.package is None:
            return UnresolvedWalkRoot(self.expression)
        return PackageWalkRoot(package=self.package, recursive=recursive)


@dataclass(frozen=True)
class ModuleWalks(ParsedModuleFact):
    """The walkers one module defines, by qualified name, the metaclasses that
    turn a class keyword into a walk, and its classes' metaclasses and header
    keywords."""

    walkers: dict[str, Walker]
    keyword_walks: dict[str, KeywordWalk]
    metaclasses: dict[str, str]
    class_keywords: dict[str, dict[str, ClassKeyword]]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        source = parsed_module.source
        has_walk = "iter_modules" in source or "walk_packages" in source
        if not has_walk and "class " not in source:
            return cls(
                walkers={},
                keyword_walks={},
                metaclasses={},
                class_keywords={},
            )
        walkers: dict[str, Walker] = {}
        if has_walk:
            functions = _functions(parsed_module)
            changed = True
            while changed:
                changed = False
                local = {name.rpartition(".")[2]: walker for name, walker in walkers.items()}
                for qualname, function in functions.items():
                    if qualname in walkers:
                        continue
                    walker = _walker(function, local)
                    if walker is not None:
                        walkers[qualname] = walker
                        changed = True
        classes = {
            f"{parsed_module.module_name}.{statement.name}": statement
            for statement in parsed_module.module.body
            if isinstance(statement, ast.ClassDef)
        }
        if not classes:
            return cls(
                walkers=walkers,
                keyword_walks={},
                metaclasses={},
                class_keywords={},
            )
        local_class_names = frozenset(node.name for node in classes.values())
        has_metaclass_kw = any(
            keyword.arg == "metaclass" and isinstance(keyword.value, ast.Name)
            for node in classes.values()
            for keyword in node.keywords
        )
        aliases = module_import_aliases(parsed_module) if has_metaclass_kw else {}
        keyword_walks = (
            {
                symbol: walk
                for symbol, node in classes.items()
                if (walk := _keyword_walk(node)) is not None
            }
            if "RegistryConfig" in source
            else {}
        )
        return cls(
            walkers=walkers,
            keyword_walks=keyword_walks,
            metaclasses={
                symbol: metaclass
                for symbol, node in classes.items()
                for keyword in node.keywords
                if keyword.arg == "metaclass" and isinstance(keyword.value, ast.Name)
                if (
                    metaclass := _class_symbol(
                        parsed_module.module_name,
                        local_class_names,
                        aliases,
                        keyword.value.id,
                    )
                )
                is not None
            },
            class_keywords={
                symbol: {
                    keyword.arg: ClassKeyword(
                        static_module_name(keyword.value, parsed_module),
                        ast.unparse(keyword.value),
                    )
                    for keyword in node.keywords
                    if keyword.arg not in {None, "metaclass"}
                }
                for symbol, node in classes.items()
                if node.keywords
            },
        )


@dataclass(frozen=True)
class ModuleWalkCalls(ParsedModuleFact):
    """Calls in one module handing a method an imported name; derived only when
    some queried family actually declares a package walker."""

    calls: tuple[PackageWalkCall, ...]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        return cls(calls=_walk_calls(parsed_module))


def _class_symbol(
    module_name: str,
    local_class_names: frozenset[str],
    aliases: dict[str, str],
    name: str,
) -> str | None:
    """The class a module-level name refers to: its own class, or an imported one."""

    if name in local_class_names:
        return f"{module_name}.{name}"
    return aliases.get(name)


def _keyword_walk(node: ast.ClassDef) -> KeywordWalk | None:
    """The walk a metaclass's `__new__` builds from one of its keyword parameters."""

    for member in node.body:
        if not (isinstance(member, ast.FunctionDef) and member.name == "__new__"):
            continue
        parameters = {argument.arg for argument in member.args.kwonlyargs}
        for call in ast.walk(member):
            if not (isinstance(call, ast.Call) and _called_name(call.func) == "RegistryConfig"):
                continue
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            match keywords.get("discovery_package"):
                case ast.Name(id=keyword) if keyword in parameters:
                    recursive = keywords.get("discovery_recursive")
                    return KeywordWalk(
                        keyword,
                        isinstance(recursive, ast.Constant) and recursive.value is True,
                    )
    return None


def _functions(parsed_module: ParsedModule) -> dict[str, ast.FunctionDef]:
    """Module functions and class methods, by qualified name."""

    found: dict[str, ast.FunctionDef] = {}
    for statement in parsed_module.module.body:
        match statement:
            case ast.FunctionDef(name=name):
                found[f"{parsed_module.module_name}.{name}"] = statement
            case ast.ClassDef(name=class_name, body=body):
                for member in body:
                    if isinstance(member, ast.FunctionDef):
                        found[f"{parsed_module.module_name}.{class_name}.{member.name}"] = member
    return found


def _positions(function: ast.FunctionDef) -> dict[str, int]:
    """Each parameter's position as a caller passes it: a method's `self` or `cls`
    is bound by the call's receiver, so it takes no position."""

    parameters = [*function.args.posonlyargs, *function.args.args]
    if parameters and parameters[0].arg in {"self", "cls"}:
        parameters = parameters[1:]
    return {parameter.arg: position for position, parameter in enumerate(parameters)}


def _walker(function: ast.FunctionDef, local: dict[str, Walker]) -> Walker | None:
    """The walk a function makes of a parameter's package: a standard walk of its
    `__path__`, or the parameter handed on to another walker of the module."""

    positions = _positions(function)
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        called = _called_name(node.func)
        match node.args[0]:
            case ast.Attribute(value=ast.Name(id=name), attr="__path__") if (
                called in WALKS_RECURSIVELY and name in positions
            ):
                return Walker(positions[name], WALKS_RECURSIVELY[called])
            case ast.Name(id=name) if called in local and name in positions:
                return Walker(positions[name], local[called].recursive)
    return None


def _called_name(func: ast.expr) -> str | None:
    match func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def _walk_calls(parsed_module: ParsedModule) -> tuple[PackageWalkCall, ...]:
    """Calls `Receiver.method(name, ...)` whose first argument is an imported name:
    whether it names a module is the repository's to say (`family_walk_roots`), since
    `from a import b` binds a submodule and a name alike."""

    aliases = module_import_aliases(parsed_module)
    if not aliases:
        return ()
    local_class_names = frozenset(
        statement.name
        for statement in parsed_module.module.body
        if isinstance(statement, ast.ClassDef)
    )
    calls: list[PackageWalkCall] = []
    for node in ast.walk(parsed_module.module):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in aliases
        ):
            owner = _class_symbol(
                parsed_module.module_name,
                local_class_names,
                aliases,
                node.func.value.id,
            )
            if owner is not None:
                calls.append(
                    PackageWalkCall(owner, node.func.attr, aliases[node.args[0].id])
                )
    return tuple(calls)


def family_walk_roots(
    modules: tuple[ParsedModule, ...], families: frozenset[str]
) -> tuple[tuple[str, FamilyWalkRoot], ...]:
    """Each walk declared for one of `families`, with the family it walks for: a
    call handing a walker defined on one of those classes one of `modules`, or a
    class keyword that the metaclass of one of them turns into a walk."""

    walks = [module.fact(ModuleWalks) for module in modules]
    walkers = {name: walker for walk in walks for name, walker in walk.walkers.items()}
    keyword_walks = {name: kw for walk in walks for name, kw in walk.keyword_walks.items()}
    metaclasses = {name: meta for walk in walks for name, meta in walk.metaclasses.items()}
    class_keywords = {name: kws for walk in walks for name, kws in walk.class_keywords.items()}
    matching_walker_methods = frozenset(
        name.rpartition(".")[2]
        for name, walker in walkers.items()
        if name.rpartition(".")[0] in families and walker.position == 0
    )
    if matching_walker_methods:
        module_names = frozenset(module.module_name for module in modules)
        called: tuple[tuple[str, FamilyWalkRoot], ...] = tuple(
            (call.receiver, PackageWalkRoot(package=call.package, recursive=walker.recursive))
            for module in modules
            if any(method in module.source for method in matching_walker_methods)
            for call in module.fact(ModuleWalkCalls).calls
            if call.receiver in families and call.package in module_names
            for family in families
            if (walker := walkers.get(f"{family}.{call.method}")) is not None
            if walker.position == 0
        )
    else:
        called = ()
    keyed = tuple(
        (family, _keyword_root(keyword, walk.recursive))
        for metaclass in {metaclasses[family] for family in families if family in metaclasses}
        if (walk := keyword_walks.get(metaclass)) is not None
        for family in families
        if (keyword := class_keywords.get(family, {}).get(walk.keyword)) is not None
    )
    return tuple(dict.fromkeys((*called, *keyed)))


def _keyword_root(keyword: ClassKeyword, recursive: bool) -> FamilyWalkRoot:
    return keyword._keyword_root(recursive)


class _TopLevelClassCollector(ast.NodeVisitor):
    """Collect direct top-level `ClassDef` statements without recursing into bodies."""

    def __init__(self) -> None:
        self.classes: list[ast.ClassDef] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node)


def any_walk_root_may_leave(
    modules: tuple[ParsedModule, ...],
    source: str,
    destination: str,
) -> bool:
    """Fast sound screen: whether any package walk in `modules` rejects `source -> destination`."""

    walkers: dict[str, Walker] = {}
    keyword_walks: dict[str, KeywordWalk] = {}
    for module in modules:
        src = module.source
        if "discovery_package" in src:
            collector = _TopLevelClassCollector()
            for stmt in module.module.body:
                collector.visit(stmt)
            if any(
                registry_config_walk_root(module, cls_node).leaving_reason(
                    source, destination
                )
                is not None
                for cls_node in collector.classes
            ):
                return True
        if (
            "iter_modules" in src
            or "walk_packages" in src
            or "RegistryConfig" in src
        ):
            walk = module.fact(ModuleWalks)
            walkers.update(walk.walkers)
            keyword_walks.update(walk.keyword_walks)
    if walkers:
        walker_methods = frozenset(
            name.rpartition(".")[2]
            for name, walker in walkers.items()
            if walker.position == 0
        )
        if walker_methods:
            module_names = frozenset(module.module_name for module in modules)
            for module in modules:
                if any(method in module.source for method in walker_methods):
                    for call in module.fact(ModuleWalkCalls).calls:
                        if call.package not in module_names:
                            continue
                        walker = walkers.get(f"{call.receiver}.{call.method}")
                        if (
                            walker is not None
                            and walker.position == 0
                            and PackageWalkRoot(
                                package=call.package,
                                recursive=walker.recursive,
                            ).leaving_reason(source, destination)
                            is not None
                        ):
                            return True
    if keyword_walks:
        for module in modules:
            if "metaclass" not in module.source:
                continue
            walk = module.fact(ModuleWalks)
            for family, metaclass in walk.metaclasses.items():
                kw_walk = keyword_walks.get(metaclass)
                if kw_walk is None:
                    continue
                keyword = walk.class_keywords.get(family, {}).get(kw_walk.keyword)
                if (
                    keyword is not None
                    and _keyword_root(keyword, kw_walk.recursive).leaving_reason(
                        source, destination
                    )
                    is not None
                ):
                    return True
    return False
