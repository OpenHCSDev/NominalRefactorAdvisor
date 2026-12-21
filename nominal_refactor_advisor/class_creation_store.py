"""Whether a class's creation path stores the class it creates into a mapping.

A class registers the classes it creates when that is what it does, not when
it is named like a registry or reads a library's configuration names. The
creation path is the language's own protocol:

- a metaclass's `__new__`, from what its `__new__(...)` call returns when
  that call forwards the class-creation triple (the method's own `name`,
  `bases` and `namespace` parameters, in order);
- a metaclass's `__init__`, from its first parameter, when it forwards that
  triple to an `__init__(...)` call;
- a base's `__init_subclass__`, from its first parameter.

Forwarding the triple is what makes a `__new__` or `__init__` a class
creation rather than an instance's: an instance never receives bases and a
namespace. Along that path the created class may be stored directly
(`mapping[key] = created`, `mapping.setdefault(key, created)`,
`mapping.__setitem__(key, created)`, `dict.__setitem__(mapping, key,
created)`, `mapping.update({key: created})`) or passed, by position or
keyword, to a method of the same class or a function of the same module that
stores it, to a bounded depth. A call into another module is not followed, so
a store NRA cannot read is not claimed.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import ClassVar, TypeAlias

from nominal_refactor_advisor.foreign_family import FunctionDefinition

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef

ABC_META = "abc.ABCMeta"
ABSTRACT_HOOKS_META = "metaclass_registry.abstract_hooks.AbstractHooksMeta"
AUTO_REGISTER_META = "metaclass_registry.core.AutoRegisterMeta"

MODELLED_METACLASSES = frozenset(
    (
        "builtins.type",
        ABC_META,
        ABSTRACT_HOOKS_META,
        AUTO_REGISTER_META,
    )
)
"""Metaclasses whose class creation NRA knows without reading it: they keep the
bases they are handed and bind only registry names (`MODELLED_BINDINGS`)."""

REGISTRY_NAMES = frozenset(
    (
        "__abstractmethods__",
        "__key_extractor__",
        "__registry__",
        "__registry_config__",
        "__registry_dict__",
        "__registry_family__",
        "__registry_key__",
        "__registry_name__",
        "__replaces_registered__",
        "__secondary_registries__",
        "__skip_if_no_key__",
    )
)
"""The names a modelled metaclass reads from a class being created."""

AUTO_REGISTER_PROTOCOL_NAMES = frozenset(
    (
        "__key_extractor__",
        "__registry_key__",
        "__registry_name__",
        "__secondary_registries__",
        "__skip_if_no_key__",
    )
)
"""Registry-protocol attributes `AutoRegisterMeta._auto_configure_registry` reads
through the MRO from an inherited mixin that does not own `__registry__`."""


def _functions(statements: list[ast.stmt]) -> dict[str, FunctionNode]:
    return {
        statement.name: statement
        for statement in FunctionDefinition.within(statements)
    }


def module_callees(statements: list[ast.stmt]) -> dict[str, CreationCallee]:
    """What each module-level name runs when called: a function, or the `__init__` a
    plain class runs on its new instance. A class with a base, keyword, decorator or
    `__new__` may run code this module does not show, so it is not read."""

    callees = {
        name: CreationCallee(function, False) for name, function in _functions(statements).items()
    }
    for statement in statements:
        match statement:
            case ast.ClassDef(bases=[], keywords=[], decorator_list=[], body=body):
                methods = _functions(body)
                if "__new__" not in methods and "__init__" in methods:
                    callees[statement.name] = CreationCallee(methods["__init__"], True)
    return callees


def _is_static(function: FunctionNode) -> bool:
    return any(
        isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
        for decorator in function.decorator_list
    )


def _parameters(function: FunctionNode) -> list[str]:
    return [
        parameter.arg
        for parameter in (*function.args.posonlyargs, *function.args.args)
    ]


CreationCallee = declare_record('CreationCallee', [('function', 'FunctionNode'), ('binds_receiver', 'bool')])


@dataclass(frozen=True)
class CreatedClassStore:
    """The creation path of one class statement, read with its module's functions."""

    methods: Mapping[str, FunctionNode]
    callees: Mapping[str, CreationCallee]
    _visited: set[tuple[int, frozenset[str]]] = field(
        default_factory=set, compare=False, repr=False
    )
    MAX_CALL_DEPTH: ClassVar[int] = 6

    @classmethod
    def of(cls, node: ast.ClassDef, module: ast.Module) -> CreatedClassStore:
        return cls.of_module_callees(node, module_callees(module.body))

    @classmethod
    def of_module_callees(
        cls, node: ast.ClassDef, callees: Mapping[str, CreationCallee]
    ) -> CreatedClassStore:
        return cls(_functions(node.body), callees)

    def stores_created_class(self) -> bool:
        """As a metaclass: `__new__` or `__init__` stores the class it creates."""

        new = self.methods.get("__new__")
        if new is not None and self._stores(new, self._created_by_new(new), 0):
            return True
        init = self.methods.get("__init__")
        return (
            init is not None
            and any(
                self._forwards_creation(init, call)
                for call in self._calls_of(init, "__init__")
            )
            and self._stores(init, self._receiver(init), 0)
        )

    def stores_subclass(self) -> bool:
        """As a base: `__init_subclass__` stores the subclass being created."""

        hook = self.methods.get("__init_subclass__")
        return hook is not None and self._stores(hook, self._receiver(hook), 0)

    def keeps_bases(self) -> bool:
        """As a metaclass: creation keeps the order C3 gives the declared bases.
        It defines no `mro`, and its `__new__`, if any, hands its own `bases` on
        to `super().__new__` and returns what that built."""

        new = self.methods.get("__new__")
        return "mro" not in self.methods and (new is None or passes_bases_on(new))

    def metaclass_bindings(self) -> CreationBindings:
        """As a metaclass: what its `__new__` binds on the class it builds or in
        the namespace it is handed, and what its `__init__` binds on its class."""

        found = NO_BINDINGS
        new = self.methods.get("__new__")
        if new is not None:
            parameters = _parameters(new)
            found |= self._bindings_of(
                new,
                self._aliases(new, self._created_by_new(new)),
                frozenset(parameters[3:4]),
                depth=0,
                seen=set(),
            )
        init = self.methods.get("__init__")
        if init is not None:
            parameters = _parameters(init)
            found |= self._bindings_of(
                init,
                self._receiver(init),
                frozenset(parameters[3:4]),
                depth=0,
                seen=set(),
            )
        return found

    def subclass_hook_bindings(self) -> CreationBindings:
        """As a base: what its `__init_subclass__` binds on the subclass."""

        hook = self.methods.get("__init_subclass__")
        return (
            NO_BINDINGS
            if hook is None
            else self._bindings_of(hook, self._receiver(hook), frozenset(), depth=0, seen=set())
        )

    def instance_new_computes(self) -> bool:
        """Whether `__new__` binds a computed (non-literal) attribute name on the allocated instance."""

        new = self.methods.get("__new__")
        if new is None:
            return False
        allocated = self._aliases(new, self._allocated_by_new(new))
        if not allocated:
            return False
        for node in ast.walk(new):
            match node:
                case ast.Call(
                    func=ast.Name(id="setattr" | "delattr")
                    | ast.Attribute(
                        value=ast.Name(id="object"),
                        attr="__setattr__" | "__delattr__",
                    ),
                    args=[ast.Name(id=owner), attr_arg, *_],
                ) if owner in allocated and _literal(attr_arg) is None:
                    return True
        return False

    def _bindings_of(
        self,
        function: FunctionNode,
        classes: frozenset[str],
        namespaces: frozenset[str],
        *,
        depth: int,
        seen: set[tuple[int, frozenset[str], frozenset[str]]],
    ) -> CreationBindings:
        key = (id(function), classes, namespaces)
        if key in seen:
            return NO_BINDINGS
        seen.add(key)
        receiver = None if _is_static(function) else next(iter(_parameters(function)), None)
        names: set[str] = set()
        keys: set[str] = set()
        computed = False
        for node in ast.walk(function):
            match node:
                case ast.Attribute(
                    value=ast.Name(id=owner), attr=attr, ctx=ast.Store() | ast.Del()
                ) if owner in classes:
                    names.add(attr)
                case ast.Subscript(
                    value=ast.Name(id=owner), slice=slice_key, ctx=ast.Store() | ast.Del()
                ) if owner in namespaces:
                    literal = _literal(slice_key)
                    if literal is None:
                        computed = True
                    else:
                        names.add(literal)
                case ast.Call(func=func, args=args, keywords=keywords):
                    for keyword in keywords:
                        if (
                            keyword.arg == "key_attribute"
                            and (literal := _literal(keyword.value)) is not None
                        ):
                            keys.add(literal)
                    match func:
                        case ast.Name(id="setattr" | "delattr") if (
                            args
                            and isinstance(args[0], ast.Name)
                            and args[0].id in classes
                        ):
                            literal = _literal(args[1]) if len(args) > 1 else None
                            if literal is None:
                                computed = True
                            else:
                                names.add(literal)
                            continue
                        case ast.Attribute(value=ast.Name(id=owner), attr=attr) if (
                            owner in namespaces
                        ):
                            if (
                                attr in _NAMESPACE_KEY_SETTERS
                                and args
                                and (literal := _literal(args[0])) is not None
                            ):
                                names.add(literal)
                            elif attr not in _READ_ONLY_NAMESPACE_METHODS:
                                computed = True
                            continue
                        case ast.Attribute(value=ast.Name(id=owner), attr=attr) if (
                            owner in classes
                        ):
                            if depth < self.MAX_CALL_DEPTH and attr in self.methods:
                                method = self.methods[attr]
                                sub_classes = (
                                    frozenset()
                                    if _is_static(method)
                                    else self._receiver(method)
                                )
                                sub_cls = sub_classes | frozenset(
                                    self._passed_parameters(
                                        node, CreationCallee(method, not _is_static(method)), classes
                                    )
                                )
                                sub_ns = frozenset(
                                    self._passed_parameters(
                                        node, CreationCallee(method, not _is_static(method)), namespaces
                                    )
                                )
                                sub = self._bindings_of(
                                    method,
                                    sub_cls,
                                    sub_ns,
                                    depth=depth + 1,
                                    seen=seen,
                                )
                                names |= sub.names
                                keys |= sub.key_attributes
                                computed = computed or sub.computed
                            else:
                                computed = True
                            continue
                    if (
                        _is_super_call(node, "__new__")
                        or _is_super_call(node, "__init__")
                        or _is_super_call(node, "__init_subclass__")
                    ):
                        continue
                    if isinstance(func, ast.Name) and func.id in READ_ONLY_CALLS:
                        continue
                    if any(
                        isinstance(value, ast.Name) and value.id in classes | namespaces
                        for value in (*args, *(keyword.value for keyword in keywords))
                    ):
                        callee = (
                            self._callee(func, receiver)
                            if depth < self.MAX_CALL_DEPTH
                            else None
                        )
                        if callee is None:
                            computed = True
                        else:
                            sub_cls = frozenset(
                                self._passed_parameters(node, callee, classes)
                            )
                            sub_ns = frozenset(
                                self._passed_parameters(node, callee, namespaces)
                            )
                            sub = self._bindings_of(
                                callee.function,
                                sub_cls,
                                sub_ns,
                                depth=depth + 1,
                                seen=seen,
                            )
                            names |= sub.names
                            keys |= sub.key_attributes
                            computed = computed or sub.computed
        return CreationBindings(frozenset(names), computed, frozenset(keys))

    @staticmethod
    def _receiver(function: FunctionNode) -> frozenset[str]:
        parameters = _parameters(function)
        return frozenset(parameters[:1])

    @staticmethod
    def _calls_of(function: FunctionNode, method: str) -> Iterator[ast.Call]:
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == method
            ):
                yield node

    @staticmethod
    def _forwards_creation(function: FunctionNode, call: ast.Call) -> bool:
        """The call receives the method's `name`, `bases`, `namespace` parameters, in order."""

        triple = _parameters(function)[1:4]
        passed = [
            argument.id if isinstance(argument, ast.Name) else None
            for argument in call.args
        ]
        return len(triple) == 3 and any(
            passed[start : start + 3] == triple for start in range(len(passed))
        )

    @staticmethod
    def _assigned_from_new_calls(
        function: FunctionNode, matches_call: Callable[[ast.Call], bool]
    ) -> frozenset[str]:
        names: set[str] = set()
        for node in ast.walk(function):
            value = unwrap_cast(getattr(node, "value", None))
            if not (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "__new__"
                and matches_call(value)
            ):
                continue
            match node:
                case ast.Assign(targets=targets):
                    names.update(
                        target.id for target in targets if isinstance(target, ast.Name)
                    )
                case ast.AnnAssign(target=ast.Name(id=name)) | ast.NamedExpr(
                    target=ast.Name(id=name)
                ):
                    names.add(name)
        return frozenset(names)

    def _created_by_new(self, function: FunctionNode) -> frozenset[str]:
        return self._assigned_from_new_calls(
            function, lambda call: self._forwards_creation(function, call)
        )

    def _allocated_by_new(self, function: FunctionNode) -> frozenset[str]:
        parameters = _parameters(function)
        if not parameters:
            return frozenset()
        cls_param = parameters[0]
        return self._assigned_from_new_calls(
            function,
            lambda call: bool(call.args)
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == cls_param,
        )

    @staticmethod
    def _aliases(function: FunctionNode, tracked: frozenset[str]) -> frozenset[str]:
        names = set(tracked)
        changed = True
        while changed:
            changed = False
            for node in ast.walk(function):
                match node:
                    case ast.Assign(targets=targets, value=ast.Name(id=source)) if (
                        source in names
                    ):
                        added = {
                            target.id
                            for target in targets
                            if isinstance(target, ast.Name)
                        } - names
                    case ast.AnnAssign(
                        target=ast.Name(id=target), value=ast.Name(id=source)
                    ) if source in names and target not in names:
                        added = {target}
                    case _:
                        added = set()
                if added:
                    names |= added
                    changed = True
        return frozenset(names)

    def _stores(
        self, function: FunctionNode, tracked: frozenset[str], depth: int
    ) -> bool:
        if not tracked or depth > self.MAX_CALL_DEPTH:
            return False
        key = (id(function), tracked)
        if key in self._visited:
            return False
        self._visited.add(key)
        tracked = self._aliases(function, tracked)
        receiver = (
            None if _is_static(function) else next(iter(_parameters(function)), None)
        )
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Subscript) for target in node.targets
            ):
                if self._is_tracked(node.value, tracked):
                    return True
            if not isinstance(node, ast.Call):
                continue
            if self._call_stores(node, tracked):
                return True
            callee = self._callee(node.func, receiver)
            if callee is None:
                continue
            passed = frozenset(self._passed_parameters(node, callee, tracked))
            if passed and self._stores(callee.function, passed, depth + 1):
                return True
        return False

    @staticmethod
    def _is_tracked(expression: ast.expr | None, tracked: frozenset[str]) -> bool:
        return isinstance(expression, ast.Name) and expression.id in tracked

    def _call_stores(self, call: ast.Call, tracked: frozenset[str]) -> bool:
        if not isinstance(call.func, ast.Attribute):
            return False
        if call.func.attr in _NAMESPACE_KEY_SETTERS:
            return len(call.args) >= 2 and self._is_tracked(call.args[-1], tracked)
        if call.func.attr == "update":
            return any(
                isinstance(argument, ast.Dict)
                and any(self._is_tracked(value, tracked) for value in argument.values)
                for argument in call.args
            ) or any(
                self._is_tracked(keyword.value, tracked) for keyword in call.keywords
            )
        return False

    def _callee(self, func: ast.expr, receiver: str | None) -> CreationCallee | None:
        match func:
            case ast.Name(id=name) if name in self.callees:
                return self.callees[name]
            case ast.Attribute(value=ast.Name(id=owner), attr=name) if (
                owner == receiver and name in self.methods
            ):
                method = self.methods[name]
                return CreationCallee(method, not _is_static(method))
        return None

    @staticmethod
    def _passed_parameters(
        call: ast.Call, callee: CreationCallee, tracked: frozenset[str]
    ) -> Iterator[str]:
        positional = _parameters(callee.function)[int(callee.binds_receiver) :]
        for index, argument in enumerate(call.args):
            if isinstance(argument, ast.Starred):
                break
            if index < len(positional) and CreatedClassStore._is_tracked(
                argument, tracked
            ):
                yield positional[index]
        named = {
            *positional,
            *(parameter.arg for parameter in callee.function.args.kwonlyargs),
        }
        for keyword in call.keywords:
            if keyword.arg in named and CreatedClassStore._is_tracked(
                keyword.value, tracked
            ):
                yield keyword.arg



@dataclass(frozen=True, slots=True)
class CreationBindings:
    """The names creation code binds on the class it creates.

    A store whose name is computed (`setattr(cls, name, value)`, a non-literal
    namespace key) or the class handed to code NRA does not read could bind
    any name: `computed`. `key_attributes` are the literal `key_attribute=`
    names a registry configuration names, which the modelled
    `AutoRegisterMeta` binds on each registered class.
    """

    names: frozenset[str] = frozenset()
    computed: bool = False
    key_attributes: frozenset[str] = frozenset()

    def __or__(self, other: CreationBindings) -> CreationBindings:
        return CreationBindings(
            self.names | other.names,
            self.computed or other.computed,
            self.key_attributes | other.key_attributes,
        )

    def may_bind(self, name: str) -> bool:
        return self.computed or name in self.names or name in self.key_attributes


NO_BINDINGS = CreationBindings()

MODELLED_BINDINGS = CreationBindings(
    REGISTRY_NAMES | {"__registry_key_derived__", "__registry_declaration__"}
)
"""What the modelled metaclasses bind besides the configured key attribute."""

READ_ONLY_CALLS = frozenset(("cast", "isinstance", "issubclass", "getattr", "hasattr", "type", "id", "repr", "vars"))
"""Calls that read the class handed to them and bind nothing on it."""

_NAMESPACE_KEY_SETTERS = frozenset(("setdefault", "__setitem__"))
_READ_ONLY_NAMESPACE_METHODS = frozenset(
    ("get", "__getitem__", "__contains__", "keys", "values", "items", "copy")
)


def unwrap_cast(node: ast.AST | None) -> ast.AST | None:
    """Strip transparent `cast(T, expr)` / `typing.cast(T, expr)` wrappers."""

    while (
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "cast")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "cast")
        )
        and len(node.args) == 2
        and not node.keywords
    ):
        node = node.args[1]
    return node


def _is_super_call(node: ast.AST | None, method: str) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id="super")), attr=attr)):
            return attr == method
    return False


def passes_bases_on(node: FunctionNode) -> bool:
    """`__new__(mcs, name, bases, namespace, ...)` never rebinds `bases`, hands
    it on as the third argument of every `super().__new__` it calls, and
    returns what that call built (allowing transparent `cast(T, ...)` wrappers)."""

    names = _parameters(node)
    if len(names) < 3:
        return False
    bases = names[2]
    built: set[str] = set()
    rebound: set[str] = set()
    calls = 0
    for child in ast.walk(node):
        match child:
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == bases:
                return False
            case ast.Call() if _is_super_call(child, "__new__"):
                calls += 1
                if len(child.args) < 3 or not (
                    isinstance(child.args[2], ast.Name) and child.args[2].id == bases
                ) or any(isinstance(argument, ast.Starred) for argument in child.args[:3]):
                    return False
            case ast.Assign(targets=[ast.Name(id=target)], value=value) | ast.AnnAssign(
                target=ast.Name(id=target), value=value
            ):
                if _is_super_call(unwrap_cast(value), "__new__"):
                    built.add(target)
                else:
                    rebound.add(target)
            case ast.AugAssign(target=ast.Name(id=target)):
                rebound.add(target)
    built -= rebound
    if not calls:
        return False
    for child in ast.walk(node):
        if isinstance(child, ast.Return):
            value = unwrap_cast(child.value)
            if not (
                (isinstance(value, ast.Name) and value.id in built)
                or _is_super_call(value, "__new__")
            ):
                return False
    return True


def _literal(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


__all__ = (
    "AUTO_REGISTER_META",
    "AUTO_REGISTER_PROTOCOL_NAMES",
    "MODELLED_BINDINGS",
    "MODELLED_METACLASSES",
    "NO_BINDINGS",
    "REGISTRY_NAMES",
    "CreatedClassStore",
    "CreationBindings",
    "passes_bases_on",
    "unwrap_cast",
)
