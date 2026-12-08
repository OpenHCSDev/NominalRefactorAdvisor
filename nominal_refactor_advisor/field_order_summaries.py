"""What each function contributes to an ordered field read, projected per module.

A function a class body declares runs with that class, or a descendant, as its
receiver (`cls` or `self`; a bare `staticmethod` has none). It reads the receiver's
field order when it passes the receiver to `dataclasses.fields` or `astuple`, reads
its `__dataclass_fields__`, or hands it to a scanned function or method whose
parameter reaches such a read in turn, followed up to `DEPTH` calls. A table that
derives its columns that way stores them in that order, so a move that reorders the
fields changes what it builds. `asdict` keys its result by name and is not a read.

Each module projects, per function, only what crosses it: the parameters it reads in
order itself and the calls it hands a parameter to. `field_order_reads.FieldOrderReads`
joins them across the scan.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import Field, astuple, dataclass, fields
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta, RegistryConfig

from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ModuleSyntaxIndex

FIELDS_READER: str = f"{fields.__module__}.{fields.__name__}"
READERS: frozenset[str] = frozenset(
    f"{reader.__module__}.{reader.__name__}" for reader in (fields, astuple)
)
"""The calls that read a dataclass's fields in their declared order."""
FIELD_METADATA_ATTRIBUTES: frozenset[str] = frozenset(Field.__slots__)
SEQUENCE_APPEND_METHODS: frozenset[str] = frozenset(("append", "extend", "insert"))
UNORDERED_COLLECTION_FACTORIES: frozenset[str] = frozenset((set.__name__, frozenset.__name__))
UNORDERED_TABLE_BUILTINS: frozenset[str] = UNORDERED_COLLECTION_FACTORIES | frozenset((len.__name__,))
TABLE = "__dataclass_fields__"


class _LoadCtxProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_load = False

    def visit_Load(self, node: ast.Load) -> None:
        del node
        self.is_load = True


class _MembershipOpProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_membership = False

    def visit_In(self, node: ast.In) -> None:
        del node
        self.is_membership = True

    def visit_NotIn(self, node: ast.NotIn) -> None:
        del node
        self.is_membership = True


class _UnorderedBuiltinNameProbe(ShallowAstNodeProbe):
    def __init__(self, allowed: frozenset[str]) -> None:
        self.allowed = allowed
        self.matched = False

    def visit_Name(self, node: ast.Name) -> None:
        self.matched = node.id in self.allowed


class _UnorderedFactoryCallProbe(ShallowAstNodeProbe):
    def __init__(self, expected_arg: ast.AST, allowed: frozenset[str]) -> None:
        self.expected_arg = expected_arg
        self.allowed = allowed
        self.matched = False

    def visit_Call(self, node: ast.Call) -> None:
        if len(node.args) == 1 and not node.keywords and node.args[0] is self.expected_arg:
            name_probe = _UnorderedBuiltinNameProbe(self.allowed)
            name_probe.visit(node.func)
            self.matched = name_probe.matched


class _UnorderedCompParentProbe(ShallowAstNodeProbe):
    def __init__(self, parents: Mapping[ast.AST, ast.AST]) -> None:
        self.parents = parents
        self.is_unordered = False

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.is_unordered = len(node.generators) == 1

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        if len(node.generators) != 1:
            return
        parent = self.parents.get(node)
        if parent is None:
            return
        call_probe = _UnorderedFactoryCallProbe(node, UNORDERED_COLLECTION_FACTORIES)
        call_probe.visit(parent)
        self.is_unordered = call_probe.matched


class _UnorderedKeysUsageProbe(ShallowAstNodeProbe):
    """Whether an expression yielding field names is consumed without reading order."""

    def __init__(self, target: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> None:
        self.target = target
        self.parents = parents
        self.order_independent = False

    def visit_Compare(self, node: ast.Compare) -> None:
        if (
            len(node.ops) == 1
            and len(node.comparators) == 1
            and node.comparators[0] is self.target
        ):
            op_probe = _MembershipOpProbe()
            op_probe.visit(node.ops[0])
            self.order_independent = op_probe.is_membership

    def visit_Call(self, node: ast.Call) -> None:
        call_probe = _UnorderedFactoryCallProbe(self.target, UNORDERED_TABLE_BUILTINS)
        call_probe.visit(node)
        self.order_independent = call_probe.matched

    def visit_comprehension(self, node: ast.comprehension) -> None:
        if node.iter is not self.target:
            return
        comp_parent = self.parents.get(node)
        if comp_parent is None:
            return
        comp_probe = _UnorderedCompParentProbe(self.parents)
        comp_probe.visit(comp_parent)
        self.order_independent = comp_probe.is_unordered


class _TableMethodRule(ABC, metaclass=AutoRegisterMeta):
    """Order-independence rule for one `dict` method called on `__dataclass_fields__`."""

    __registry_config__ = RegistryConfig(
        registry_dict={},
        key_attribute="method_name",
        key_extractor=lambda name, _cls: name.removesuffix("TableMethodRule").lower(),
        skip_if_no_key=True,
        registry_name="dataclass fields table method rule",
    )
    method_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def allows_call(
        cls,
        node: ast.Call,
        parents: Mapping[ast.AST, ast.AST],
    ) -> bool: ...


class GetTableMethodRule(_TableMethodRule):
    """`__dataclass_fields__.get(...)` looks up a field by name, independent of order."""

    @classmethod
    def allows_call(
        cls,
        node: ast.Call,
        parents: Mapping[ast.AST, ast.AST],
    ) -> bool:
        del node, parents
        return True


class ValuesTableMethodRule(_TableMethodRule):
    """`__dataclass_fields__.values()` is order-independent when consumed as a set or name map."""

    @classmethod
    def allows_call(
        cls,
        node: ast.Call,
        parents: Mapping[ast.AST, ast.AST],
    ) -> bool:
        return (
            not node.args
            and not node.keywords
            and _is_order_independent_fields_call(node, parents)
        )


class KeysTableMethodRule(_TableMethodRule):
    """`__dataclass_fields__.keys()` is order-independent when consumed as a set, count, or membership."""

    @classmethod
    def allows_call(
        cls,
        node: ast.Call,
        parents: Mapping[ast.AST, ast.AST],
    ) -> bool:
        if node.args or node.keywords:
            return False
        parent = parents.get(node)
        if parent is None:
            return False
        usage_probe = _UnorderedKeysUsageProbe(node, parents)
        usage_probe.visit(parent)
        return usage_probe.order_independent


class _TableMethodCallProbe(ShallowAstNodeProbe):
    """Classify `.values()`, `.keys()`, or `.get(...)` on `x.__dataclass_fields__`."""

    def __init__(
        self,
        func_attr: ast.Attribute,
        parents: Mapping[ast.AST, ast.AST],
    ) -> None:
        self.func_attr = func_attr
        self.parents = parents
        self.order_independent = False

    def visit_Call(self, node: ast.Call) -> None:
        if node.func is not self.func_attr:
            return
        rule = _TableMethodRule.__registry__.get(self.func_attr.attr)
        if rule is not None:
            self.order_independent = rule.allows_call(node, self.parents)


class _TableParentProbe(_UnorderedKeysUsageProbe):
    """Classify direct usage of `x.__dataclass_fields__` without assuming order dependence."""

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if node.value is self.target:
            ctx_probe = _LoadCtxProbe()
            ctx_probe.visit(node.ctx)
            self.order_independent = ctx_probe.is_load

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.value is not self.target:
            return
        grandparent = self.parents.get(node)
        if grandparent is None:
            return
        call_probe = _TableMethodCallProbe(node, self.parents)
        call_probe.visit(grandparent)
        self.order_independent = call_probe.order_independent


def _is_order_independent_table_read(
    attr: ast.Attribute,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    """Whether `x.__dataclass_fields__` is read only by field name, membership, length, or set."""

    parent = parents.get(attr)
    if parent is None:
        return False
    probe = _TableParentProbe(attr, parents)
    probe.visit(parent)
    return probe.order_independent


def _only_reads_field_metadata(
    root: ast.AST,
    variable: str,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    """Whether every occurrence of `variable` inside `root` reads a `Field` metadata attribute."""

    for node in ast.walk(root):
        match node:
            case ast.Name(id=name, ctx=ctx) if name == variable:
                if not isinstance(ctx, ast.Load):
                    return False
                match parents.get(node):
                    case ast.Attribute(value=value, attr=attr) if (
                        value is node and attr in FIELD_METADATA_ATTRIBUTES
                    ):
                        continue
                    case _:
                        return False
    return True


def _is_field_name_read(node: ast.AST, variable: str) -> bool:
    match node:
        case ast.Attribute(value=ast.Name(id=name), attr="name") if name == variable:
            return True
        case _:
            return False


def _loop_body_is_name_keyed(
    body: Iterable[ast.stmt],
    variable: str,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    """Whether a loop body only reads `Field` metadata and stores into `mapping[var.name]`."""

    has_name_keyed_store = False
    for statement in body:
        if not _only_reads_field_metadata(statement, variable, parents):
            return False
        for node in ast.walk(statement):
            match node:
                case (
                    ast.Yield()
                    | ast.YieldFrom()
                    | ast.Global()
                    | ast.Nonlocal()
                    | ast.FunctionDef()
                    | ast.AsyncFunctionDef()
                    | ast.ClassDef()
                    | ast.Lambda()
                ):
                    return False
                case ast.Call(func=ast.Attribute(attr=method)) if (
                    method in SEQUENCE_APPEND_METHODS
                ):
                    return False
                case ast.Subscript(value=target, slice=key, ctx=ast.Store()):
                    if not (
                        isinstance(target, ast.Name)
                        and _is_field_name_read(key, variable)
                    ):
                        return False
                    has_name_keyed_store = True
    return has_name_keyed_store


def _is_order_independent_fields_call(
    call: ast.Call,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    """Whether a `dataclasses.fields(x)` call only builds a set or name-keyed mapping.

    `asdict` keys its result by field name and is not an ordered read; the same holds
    for a set/frozenset comprehension over `fields(x)`, a dict comprehension keyed by
    `field.name`, or a plain `for field in fields(x):` loop that only reads `Field`
    metadata attributes and writes into `mapping[field.name] = ...` without yielding
    or appending to an ordered sequence.
    """

    match parents.get(call):
        case ast.comprehension(iter=iter_node, target=ast.Name(id=variable), ifs=ifs) if (
            iter_node is call
        ):
            match parents.get(parents[call]):
                case ast.SetComp(generators=[_]):
                    return True
                case ast.GeneratorExp(generators=[_]) as gen_exp:
                    match parents.get(gen_exp):
                        case ast.Call(
                            func=ast.Name(id=factory),
                            args=[arg],
                            keywords=[],
                        ) if arg is gen_exp and factory in UNORDERED_COLLECTION_FACTORIES:
                            return True
                        case _:
                            return False
                case ast.DictComp(key=key, value=value, generators=[_]):
                    return (
                        _is_field_name_read(key, variable)
                        and _only_reads_field_metadata(value, variable, parents)
                        and all(
                            _only_reads_field_metadata(guard, variable, parents)
                            for guard in ifs
                        )
                    )
                case _:
                    return False
        case ast.For(iter=iter_node, target=ast.Name(id=variable), body=body, orelse=[]) if (
            iter_node is call
        ):
            return _loop_body_is_name_keyed(body, variable, parents)
        case _:
            return False


@dataclass(frozen=True)
class HandedParameter:
    """A call that hands one of a function's parameters to another function.

    `callee` is the call's target resolved to a dotted name; `receiver_method` is set
    instead when the call looks a method up on the function's own receiver. The
    parameter travels at `position` in the call's arguments or under `keyword`."""

    parameter: str
    callee: str | None
    receiver_method: str | None
    position: int | None
    keyword: str | None

    def bound(self, owner, bound_method):
        """The parameter of this function that `handed` binds: a method looked up
    on a class or its receiver binds its first parameter itself, unless it is a
    `staticmethod`."""
        if self.keyword is not None:
            return self.keyword if self.keyword in (*owner.positional, *owner.keyword_only) else None
        if self.position is None:
            return None
        index = self.position + (1 if bound_method and owner.binds_first else 0)
        return owner.positional[index] if index < len(owner.positional) else None


@dataclass(frozen=True)
class FunctionOrderSummary:
    """What one function contributes to an ordered field read.

    `symbol` is `module.function` or `module.Class.method`; `class_symbol` the class
    whose body declares it. `reads` names each parameter the function reads in order
    itself, with the read."""

    symbol: str
    class_symbol: str | None
    name: str
    line: int
    positional: tuple[str, ...]
    keyword_only: tuple[str, ...]
    bare_static: bool
    """Decorated by `staticmethod` alone: it binds no receiver. One wrapped in a
    class-level descriptor as well (a cached class fact) is handed the class."""
    binds_first: bool
    """Looking it up on a class or instance binds its first parameter: every
    method but a `staticmethod`."""
    reads: tuple[tuple[str, str], ...]
    handed: tuple[HandedParameter, ...]

    @property
    def receiver(self) -> str | None:
        """The first parameter, which the class or instance binds; a bare
        `staticmethod` binds none."""

        return None if self.bare_static or not self.positional else self.positional[0]

    def bound(self, handed: HandedParameter, bound_method: bool) -> str | None:
        """The parameter of this function that `handed` binds: a method looked up
        on a class or its receiver binds its first parameter itself, unless it is a
        `staticmethod`."""

        return handed.bound(self, bound_method)

    @classmethod
    def of_syntax_index(
        cls,
        module_name: str,
        syntax_index: ModuleSyntaxIndex,
        aliases: Mapping[str, str],
    ) -> tuple[FunctionOrderSummary, ...]:
        """Every function of the module that reads or hands a parameter on, from one syntax index."""

        module = syntax_index.module
        local = {
            node.name
            for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        declarations: list[tuple[str | None, ast.FunctionDef | ast.AsyncFunctionDef]] = []
        for node in module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                declarations.append((None, node))
            elif isinstance(node, ast.ClassDef):
                class_symbol = f"{module_name}.{node.name}"
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        declarations.append((class_symbol, item))
        if not declarations:
            return ()

        nodes_by_function: dict[ast.AST, list[ast.AST]] = {
            function: [] for _, function in declarations
        }
        nodes = syntax_index.depth_first_nodes
        scopes = syntax_index.scopes
        scope_ids = syntax_index.scope_ids
        for node_index in syntax_index.node_indices_by_type.get(ast.Attribute, ()):
            attribute = nodes[node_index]
            if (
                isinstance(attribute, ast.Attribute)
                and attribute.attr == TABLE
                and isinstance(attribute.value, ast.Name)
            ):
                function_indices = scopes[scope_ids[node_index]].function_node_indices
                if function_indices:
                    bucket = nodes_by_function.get(nodes[function_indices[0]])
                    if bucket is not None:
                        bucket.append(attribute)
        for node_index in syntax_index.node_indices_by_type.get(ast.Call, ()):
            function_indices = scopes[scope_ids[node_index]].function_node_indices
            if function_indices:
                bucket = nodes_by_function.get(nodes[function_indices[0]])
                if bucket is not None:
                    bucket.append(nodes[node_index])

        found: list[FunctionOrderSummary] = []
        for owner_class_symbol, function in declarations:
            interesting = nodes_by_function[function]
            if not interesting:
                continue
            summary = cls._from_nodes(
                module_name, owner_class_symbol, function, interesting, aliases, local
            )
            if summary is not None:
                found.append(summary)
        return tuple(found)

    @classmethod
    def of_module(
        cls,
        module_name: str,
        module: ast.Module,
        aliases: Mapping[str, str],
    ) -> tuple[FunctionOrderSummary, ...]:
        """Every function of the module that reads or hands a parameter on."""

        return cls.of_syntax_index(module_name, ModuleSyntaxIndex.build(module), aliases)

    @classmethod
    def of_function(
        cls,
        module_name: str,
        class_symbol: str | None,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        aliases: Mapping[str, str],
        local: frozenset[str] | set[str],
    ) -> FunctionOrderSummary | None:
        return cls._from_nodes(
            module_name, class_symbol, function, ast.walk(function), aliases, local
        )

    @classmethod
    def _from_nodes(
        cls,
        module_name: str,
        class_symbol: str | None,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        nodes: Iterable[ast.AST],
        aliases: Mapping[str, str],
        local: frozenset[str] | set[str],
    ) -> FunctionOrderSummary | None:
        positional = tuple(item.arg for item in (*function.args.posonlyargs, *function.args.args))
        keyword_only = tuple(item.arg for item in function.args.kwonlyargs)
        parameters = frozenset((*positional, *keyword_only))
        if not parameters:
            return None
        has_static = any(
            isinstance(item, ast.Name) and item.id == staticmethod.__name__
            for item in function.decorator_list
        )
        bare_static = has_static and len(function.decorator_list) == 1
        receiver = None if bare_static or not positional else positional[0]
        reads: list[tuple[str, str]] = []
        handed: list[HandedParameter] = []
        parents: dict[ast.AST, ast.AST] | None = None
        for node in nodes:
            if (
                isinstance(node, ast.Attribute)
                and node.attr == TABLE
                and isinstance(node.value, ast.Name)
                and node.value.id in parameters
            ):
                if parents is None:
                    parents = {
                        child: parent
                        for parent in ast.walk(function)
                        for child in ast.iter_child_nodes(parent)
                    }
                if _is_order_independent_table_read(node, parents):
                    continue
                reads.append((node.value.id, f"{node.value.id}.{TABLE}"))
                continue
            if not isinstance(node, ast.Call):
                continue
            arguments = [
                (index, None, argument.id)
                for index, argument in enumerate(node.args)
                if isinstance(argument, ast.Name) and argument.id in parameters
            ] + [
                (None, keyword.name, keyword.value.id)
                for keyword in CallKeywords.of(node.keywords).named
                if isinstance(keyword.value, ast.Name)
                and keyword.value.id in parameters
            ]
            if not arguments:
                continue
            target = cls.resolved(node.func, module_name, aliases, local)
            if target in READERS:
                if target == FIELDS_READER:
                    if parents is None:
                        parents = {
                            child: parent
                            for parent in ast.walk(function)
                            for child in ast.iter_child_nodes(parent)
                        }
                    if _is_order_independent_fields_call(node, parents):
                        continue
                for index, _keyword, parameter in arguments:
                    if index == 0:
                        reads.append((parameter, target))
                continue
            receiver_method = (
                node.func.attr
                if class_symbol is not None
                and receiver is not None
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == receiver
                else None
            )
            if target is None and receiver_method is None:
                continue
            handed.extend(
                HandedParameter(parameter, None if receiver_method else target, receiver_method, index, keyword)
                for index, keyword, parameter in arguments
            )
        if not reads and not handed:
            return None
        symbol = f"{class_symbol or module_name}.{function.name}"
        return cls(
            symbol, class_symbol, function.name, function.lineno, positional, keyword_only,
            bare_static, not has_static, tuple(reads), tuple(handed),
        )

    @staticmethod
    def resolved(
        expression: ast.expr,
        module_name: str,
        aliases: Mapping[str, str],
        local: frozenset[str] | set[str],
    ) -> str | None:
        """The dotted name a call target binds: through the module's imports, or
        one of its own top-level declarations."""

        parts: list[str] = []
        while isinstance(expression, ast.Attribute):
            parts.append(expression.attr)
            expression = expression.value
        if not isinstance(expression, ast.Name):
            return None
        head = expression.id
        rest = list(reversed(parts))
        if head in aliases:
            return ".".join((aliases[head], *rest))
        if head in local:
            return ".".join((module_name, head, *rest))
        return None


__all__ = ("FunctionOrderSummary", "HandedParameter", "READERS", "TABLE")
