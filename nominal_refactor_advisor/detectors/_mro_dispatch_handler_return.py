"""Detect MroDispatch @handles handlers returning types incompatible with replace_value (PatternId 178).

`MroDispatch.dispatch(value)` invokes every matching `@handles(EventType)` handler through
`consume_handlers`, which calls `replace_value(value, replacement)`. Unless `replacement`
is `None`, `self.DISCARD`, or an instance whose runtime `type(replacement) is type(value)`,
`replace_value` raises `TypeError("A dispatch replacement must preserve event identity")`.

Classes that inherit `MroDispatch` only as a lookup table via `handler_for` / `handlers_for`
and never invoke `.dispatch(...)` are unaffected and may return any type (such as `bool`).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_tools import NonNestedScopeVisitor, ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import (
    FileScopedEscapeDetector,
    is_test_module_path,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.restated_fact_observations import RestatingSite
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MRO_DISPATCH_BASE = "MroDispatch"
_DISPATCH_CONTRACT_OVERRIDES = frozenset({"dispatch", "consume_handlers", "replace_value"})
_ALLOWED_RETURN_NAMES = frozenset({"None", "Any", "object", "Self", "NoReturn", "Never"})
_BUILTIN_VALUE_TYPES = frozenset(
    {"bool", "int", "str", "float", "bytes", "list", "dict", "tuple", "set", "frozenset"}
)
_BUILTIN_SUPERCLASSES: Mapping[str, frozenset[str]] = {
    "bool": frozenset({"int", "object"}),
    "int": frozenset({"object"}),
    "str": frozenset({"object"}),
    "float": frozenset({"object"}),
    "bytes": frozenset({"object"}),
    "list": frozenset({"object"}),
    "dict": frozenset({"object"}),
    "tuple": frozenset({"object"}),
    "set": frozenset({"object"}),
    "frozenset": frozenset({"object"}),
}
_DISPATCH_CALL_METHODS = frozenset({"dispatch", "consume_handlers"})


def _clean_single_type_string(text: str) -> str:
    stripped = text.strip()
    if not stripped or any(ch in stripped for ch in "[| "):
        return ""
    return stripped.rpartition(".")[2]


def _split_union_type_string(text: str) -> tuple[str, ...]:
    names: list[str] = []
    for part in text.split("|"):
        cleaned = part.strip().partition("[")[0].strip().rpartition(".")[2]
        if cleaned:
            names.append(cleaned)
    return tuple(names)


class _TypeNameCollector(ast.NodeVisitor):
    """Collect leaf type names from expressions or flattened union annotations."""

    def __init__(self, *, flatten_unions: bool) -> None:
        self._flatten_unions = flatten_unions
        self.names: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.names.append(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.names.append(node.attr)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not self._flatten_unions:
            return
        self.visit(node.left)
        self.visit(node.right)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not self._flatten_unions:
            self.visit(node.value)
            return
        outer = _extract_simple_name(node.value)
        if outer in ("Union", "Optional"):
            if outer == "Optional":
                self.names.append("None")
            self.visit(node.slice)
            return
        if outer:
            self.names.append(outer)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not self._flatten_unions:
            return
        for elt in node.elts:
            self.visit(elt)

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is None:
            self.names.append("None")
            return
        if type(node.value).__name__ != "str":
            return
        text = str(node.value)
        if self._flatten_unions:
            self.names.extend(_split_union_type_string(text))
            return
        single = _clean_single_type_string(text)
        if single:
            self.names.append(single)


def _extract_simple_name(expr: ast.expr) -> str:
    collector = _TypeNameCollector(flatten_unions=False)
    collector.visit(expr)
    return collector.names[-1] if collector.names else ""


def _return_annotation_arms_for_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str, ...]:
    collector = _TypeNameCollector(flatten_unions=True)
    for field_name, field_value in ast.iter_fields(node):
        if field_name == "returns" and field_value is not None:
            collector.visit(cast(ast.AST, field_value))
    return tuple(dict.fromkeys(collector.names))


class _HandlesDecoratorExtractor(ast.NodeVisitor):
    """Extract handled type names from a `@handles(EventA, EventB)` decorator call."""

    def __init__(self) -> None:
        self.handled_types: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        if _extract_simple_name(node.func) != "handles":
            return
        for arg in node.args:
            name = _extract_simple_name(arg)
            if name:
                self.handled_types.append(name)


def _handles_types_for_method(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str, ...]:
    found: list[str] = []
    for decorator in node.decorator_list:
        extractor = _HandlesDecoratorExtractor()
        extractor.visit(decorator)
        found.extend(extractor.handled_types)
    return tuple(dict.fromkeys(found))


class _LiteralReturnTypeCollector(NonNestedScopeVisitor):
    """Collect builtin types of direct literal `return <expr>` statements in a method body."""

    def __init__(self) -> None:
        self.literal_types: list[str] = []

    def visit_Return(self, node: ast.Return) -> None:
        for child in ast.iter_child_nodes(node):
            value_collector = _LiteralExprTypeProbe()
            value_collector.visit(child)
            if value_collector.literal_type:
                self.literal_types.append(value_collector.literal_type)


class _LiteralExprTypeProbe(ast.NodeVisitor):
    """Identify the concrete builtin type of a literal expression (ignoring `None`)."""

    def __init__(self) -> None:
        self.literal_type: str = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is None:
            return
        type_name = type(node.value).__name__
        if type_name in _BUILTIN_VALUE_TYPES:
            self.literal_type = type_name

    def visit_List(self, node: ast.List) -> None:
        del node
        self.literal_type = "list"

    def visit_ListComp(self, node: ast.ListComp) -> None:
        del node
        self.literal_type = "list"

    def visit_Dict(self, node: ast.Dict) -> None:
        del node
        self.literal_type = "dict"

    def visit_DictComp(self, node: ast.DictComp) -> None:
        del node
        self.literal_type = "dict"

    def visit_Tuple(self, node: ast.Tuple) -> None:
        del node
        self.literal_type = "tuple"

    def visit_Set(self, node: ast.Set) -> None:
        del node
        self.literal_type = "set"

    def visit_SetComp(self, node: ast.SetComp) -> None:
        del node
        self.literal_type = "set"


def _literal_return_types_in_body(body: Sequence[ast.stmt]) -> tuple[str, ...]:
    collector = _LiteralReturnTypeCollector()
    for stmt in body:
        collector.visit(stmt)
    return tuple(dict.fromkeys(collector.literal_types))


class _DispatchCallScanner(NonNestedScopeVisitor):
    """Find `self.dispatch(...)` / `super().dispatch(...)` and typed `<var>.dispatch(...)` calls."""

    def __init__(
        self,
        *,
        in_class_method: bool,
        self_param: str,
        initial_types: Mapping[str, str],
    ) -> None:
        self._in_class_method = in_class_method
        self._self_param = self_param
        self._var_types: dict[str, str] = dict(initial_types)
        self.calls_self_dispatch = False
        self.receiver_types: list[str] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = _extract_simple_name(node.target)
        type_name = _extract_simple_name(node.annotation)
        if target_name and type_name:
            self._var_types[target_name] = type_name
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        rhs_type = _constructed_class_name(node.value)
        if rhs_type:
            for target in node.targets:
                target_name = _extract_simple_name(target)
                if target_name:
                    self._var_types[target_name] = rhs_type
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        probe = _DispatchMethodCallProbe()
        probe.visit(node.func)
        if probe.is_dispatch_call:
            if self._in_class_method and (
                probe.receiver_name == self._self_param or probe.is_super_call
            ):
                self.calls_self_dispatch = True
            elif probe.receiver_name and probe.receiver_name in self._var_types:
                self.receiver_types.append(self._var_types[probe.receiver_name])
            elif probe.constructed_receiver:
                self.receiver_types.append(probe.constructed_receiver)
        self.generic_visit(node)


class _ConstructedClassProbe(ast.NodeVisitor):
    """Extract `Cls` from a direct constructor call `Cls(...)` or `mod.Cls(...)`."""

    def __init__(self) -> None:
        self.class_name: str = ""

    def visit_Call(self, node: ast.Call) -> None:
        candidate = _extract_simple_name(node.func)
        if candidate and candidate[0].isupper():
            self.class_name = candidate


def _constructed_class_name(expr: ast.expr) -> str:
    probe = _ConstructedClassProbe()
    probe.visit(expr)
    return probe.class_name


class _DispatchMethodCallProbe(ast.NodeVisitor):
    """Inspect a call's `.func` AST node to classify `<receiver>.dispatch(...)`."""

    def __init__(self) -> None:
        self.is_dispatch_call = False
        self.is_super_call = False
        self.receiver_name = ""
        self.constructed_receiver = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr not in _DISPATCH_CALL_METHODS:
            return
        self.is_dispatch_call = True
        recv_probe = _DispatchReceiverProbe()
        recv_probe.visit(node.value)
        self.is_super_call = recv_probe.is_super_call
        self.receiver_name = recv_probe.receiver_name
        self.constructed_receiver = recv_probe.constructed_receiver


class _DispatchReceiverProbe(ast.NodeVisitor):
    """Classify the receiver of `<receiver>.dispatch(...)`."""

    def __init__(self) -> None:
        self.is_super_call = False
        self.receiver_name = ""
        self.constructed_receiver = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.receiver_name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receiver_name = node.attr

    def visit_Call(self, node: ast.Call) -> None:
        callee = _extract_simple_name(node.func)
        if callee == "super":
            self.is_super_call = True
        elif callee and callee[0].isupper():
            self.constructed_receiver = callee


def _param_type_map(args: ast.arguments) -> dict[str, str]:
    types: dict[str, str] = {}
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        for ann in ast.iter_child_nodes(arg):
            type_name = _extract_simple_name(cast(ast.expr, ann))
            if type_name:
                types[arg.arg] = type_name
    return types


@dataclass(frozen=True)
class MroDispatchHandlerFact:
    """One `@handles(...)` method on a class with candidate return types."""

    site_key: str
    class_name: str
    method_name: str
    lineno: int
    handled_types: tuple[str, ...]
    return_types: tuple[str, ...]


@dataclass(frozen=True)
class MroDispatchClassFact:
    """Class-level inheritance, override, and dispatch-call facts for MroDispatch analysis."""

    name: str
    bases: tuple[str, ...]
    overrides_dispatch_contract: bool
    calls_self_dispatch: bool
    handlers: tuple[MroDispatchHandlerFact, ...]


@dataclass(frozen=True)
class MroDispatchModuleFacts:
    """Per-module summary of classes, `@handles` handlers, and `.dispatch(...)` callers."""

    classes: tuple[MroDispatchClassFact, ...] = ()
    external_dispatch_receivers: tuple[str, ...] = ()


class _ClassBodyInspector(ast.NodeVisitor):
    """Collect field annotations, method overrides, dispatch calls, and `@handles` handlers on a class."""

    def __init__(self, module_name: str, class_name: str) -> None:
        self._module_name = module_name
        self._class_name = class_name
        self.attr_types: dict[str, str] = {}
        self.overrides_dispatch_contract = False
        self.calls_self_dispatch = False
        self.external_receivers: list[str] = []
        self.handlers: list[MroDispatchHandlerFact] = []
        self.handler_nodes: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        attr_name = _extract_simple_name(node.target)
        type_name = _extract_simple_name(node.annotation)
        if attr_name and type_name:
            self.attr_types[attr_name] = type_name

    def _visit_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.name in _DISPATCH_CONTRACT_OVERRIDES:
            self.overrides_dispatch_contract = True
        self_param = node.args.args[0].arg if node.args.args else "self"
        initial_types = dict(self.attr_types)
        initial_types.update(_param_type_map(node.args))
        scanner = _DispatchCallScanner(
            in_class_method=True,
            self_param=self_param,
            initial_types=initial_types,
        )
        for stmt in node.body:
            scanner.visit(stmt)
        if scanner.calls_self_dispatch:
            self.calls_self_dispatch = True
        self.external_receivers.extend(scanner.receiver_types)

        handled = _handles_types_for_method(node)
        if not handled:
            return
        annotation_arms = _return_annotation_arms_for_function(node)
        literal_types = _literal_return_types_in_body(node.body)
        candidate_returns = tuple(
            dict.fromkeys(
                ret
                for ret in (*annotation_arms, *literal_types)
                if ret not in _ALLOWED_RETURN_NAMES and len(ret) > 1
            )
        )
        if not candidate_returns:
            return
        site_key = f"{self._module_name}:{node.lineno}:{self._class_name}.{node.name}"
        self.handlers.append(
            MroDispatchHandlerFact(
                site_key=site_key,
                class_name=self._class_name,
                method_name=node.name,
                lineno=node.lineno,
                handled_types=handled,
                return_types=candidate_returns,
            )
        )
        self.handler_nodes.append((node, site_key))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_method(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_method(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node


class _NestedClassDispatchCollector(NonNestedScopeVisitor):
    """Forward nested ClassDef statements back to the module MroDispatch collector."""

    def __init__(self, parent: _ModuleMroDispatchCollector) -> None:
        self._parent = parent

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._parent.visit_ClassDef(node)


class _ModuleMroDispatchCollector(ast.NodeVisitor):
    """Collect MroDispatch facts and candidate handler nodes across a module."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self.classes: list[MroDispatchClassFact] = []
        self.external_receivers: list[str] = []
        self.handler_nodes: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = tuple(
            base_name
            for base_name in (_extract_simple_name(base) for base in node.bases)
            if base_name
        )
        inspector = _ClassBodyInspector(self._module_name, node.name)
        for stmt in node.body:
            inspector.visit(stmt)
        self.classes.append(
            MroDispatchClassFact(
                name=node.name,
                bases=bases,
                overrides_dispatch_contract=inspector.overrides_dispatch_contract,
                calls_self_dispatch=inspector.calls_self_dispatch,
                handlers=tuple(inspector.handlers),
            )
        )
        self.external_receivers.extend(inspector.external_receivers)
        self.handler_nodes.extend(inspector.handler_nodes)
        nested = _NestedClassDispatchCollector(self)
        for stmt in node.body:
            nested.visit(stmt)

    def _visit_top_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        scanner = _DispatchCallScanner(
            in_class_method=False,
            self_param="",
            initial_types=_param_type_map(node.args),
        )
        for stmt in node.body:
            scanner.visit(stmt)
        self.external_receivers.extend(scanner.receiver_types)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_top_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_top_function(node)


def _collect_module_mro_dispatch(
    parsed_module: ParsedModule,
) -> tuple[MroDispatchModuleFacts, tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str], ...]]:
    collector = _ModuleMroDispatchCollector(parsed_module.module_name)
    for stmt in parsed_module.module.body:
        collector.visit(stmt)
    return (
        MroDispatchModuleFacts(
            classes=tuple(collector.classes),
            external_dispatch_receivers=tuple(dict.fromkeys(collector.external_receivers)),
        ),
        tuple(collector.handler_nodes),
    )


def _ancestors_of(
    class_name: str,
    bases_by_class: Mapping[str, set[str]],
) -> frozenset[str]:
    visited: set[str] = set()
    frontier = list(bases_by_class.get(class_name, ()))
    while frontier:
        current = frontier.pop()
        if current in visited:
            continue
        visited.add(current)
        frontier.extend(bases_by_class.get(current, ()))
    return frozenset(visited)


def _is_compatible_return_type(
    return_type: str,
    handled_types: tuple[str, ...],
    bases_by_class: Mapping[str, set[str]],
    ancestors_cache: dict[str, frozenset[str]],
) -> bool:
    if return_type in _ALLOWED_RETURN_NAMES:
        return True
    for handled in handled_types:
        if handled in _ALLOWED_RETURN_NAMES or return_type == handled:
            return True
        if return_type in _BUILTIN_SUPERCLASSES and handled in _BUILTIN_SUPERCLASSES[return_type]:
            return True
        if handled in _BUILTIN_SUPERCLASSES and return_type in _BUILTIN_SUPERCLASSES[handled]:
            return True
        if return_type not in ancestors_cache:
            ancestors_cache[return_type] = _ancestors_of(return_type, bases_by_class)
        if handled not in ancestors_cache:
            ancestors_cache[handled] = _ancestors_of(handled, bases_by_class)
        if handled in ancestors_cache[return_type] or return_type in ancestors_cache[handled]:
            return True
    if return_type in _BUILTIN_VALUE_TYPES or return_type in bases_by_class:
        return False
    return True


@dataclass(frozen=True)
class MroDispatchContractContext:
    """Joined cross-module MroDispatch handler return violations keyed by site key."""

    incompatible_details: Mapping[str, str]


class MroDispatchHandlerReturnSiteFamily(ScanSiteFamily[RestatingSite, MroDispatchModuleFacts]):
    """Per-module `@handles(...)` handler sites and MroDispatch hierarchy/caller facts."""

    item_type = cast(type[ScanModule[RestatingSite, MroDispatchModuleFacts]], ScanModule)

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> MroDispatchModuleFacts:
        if "class " not in parsed_module.source and "dispatch" not in parsed_module.source:
            return MroDispatchModuleFacts()
        facts, _ = _collect_module_mro_dispatch(parsed_module)
        return facts

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or "handles" not in parsed_module.source:
            return
        _, handler_nodes = _collect_module_mro_dispatch(parsed_module)
        for node, site_key in handler_nodes:
            yield cls.site(parsed_module, node, node.name, site_key, (site_key,))


class MroDispatchIncompatibleHandlerReturnDetector(
    FileScopedEscapeDetector[RestatingSite, MroDispatchModuleFacts, MroDispatchContractContext]
):
    """`@handles(EventType)` handler on a dispatched `MroDispatch` returns an incompatible type."""

    module_projection_family = MroDispatchHandlerReturnSiteFamily

    def restates(self, site: RestatingSite, context: MroDispatchContractContext) -> bool:
        return site.group in context.incompatible_details

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, MroDispatchModuleFacts]]
    ) -> MroDispatchContractContext:
        bases_by_class: dict[str, set[str]] = {}
        overridden_classes: set[str] = set()
        self_dispatch_classes: set[str] = set()
        external_dispatch_receivers: set[str] = set()
        all_handlers: list[MroDispatchHandlerFact] = []

        for module in modules:
            external_dispatch_receivers.update(module.facts.external_dispatch_receivers)
            for cls_fact in module.facts.classes:
                bases_by_class.setdefault(cls_fact.name, set()).update(cls_fact.bases)
                if cls_fact.overrides_dispatch_contract:
                    overridden_classes.add(cls_fact.name)
                if cls_fact.calls_self_dispatch:
                    self_dispatch_classes.add(cls_fact.name)
                all_handlers.extend(cls_fact.handlers)

        if not all_handlers:
            return MroDispatchContractContext(incompatible_details={})

        ancestors_cache: dict[str, frozenset[str]] = {}
        mro_classes: set[str] = set()
        for cls_name in bases_by_class:
            ancestors = _ancestors_of(cls_name, bases_by_class)
            ancestors_cache[cls_name] = ancestors
            if _MRO_DISPATCH_BASE in ancestors:
                mro_classes.add(cls_name)

        descendants_by_class: dict[str, set[str]] = {cls_name: set() for cls_name in mro_classes}
        for cls_name in mro_classes:
            for anc in ancestors_cache[cls_name]:
                if anc in descendants_by_class:
                    descendants_by_class[anc].add(cls_name)

        dispatch_callers = self_dispatch_classes | external_dispatch_receivers
        active_dispatch_classes: set[str] = set()
        for cls_name in mro_classes:
            lineage_ancestors = ancestors_cache[cls_name] & mro_classes
            if cls_name in overridden_classes or (lineage_ancestors & overridden_classes):
                continue
            family = {cls_name} | lineage_ancestors | descendants_by_class.get(cls_name, set())
            if family & dispatch_callers:
                active_dispatch_classes.add(cls_name)

        incompatible_details: dict[str, str] = {}
        for handler in all_handlers:
            if handler.class_name not in active_dispatch_classes:
                continue
            bad_returns = tuple(
                ret
                for ret in handler.return_types
                if not _is_compatible_return_type(
                    ret, handler.handled_types, bases_by_class, ancestors_cache
                )
            )
            if not bad_returns:
                continue
            handled_desc = ", ".join(handler.handled_types)
            bad_desc = ", ".join(bad_returns)
            incompatible_details[handler.site_key] = (
                f"`{handler.class_name}.{handler.method_name}` (`@handles({handled_desc})`) "
                f"returns `{bad_desc}`"
            )

        return MroDispatchContractContext(incompatible_details=incompatible_details)

    restated = RestatedFact(
        fact=(
            "This `@handles(EventType)` handler belongs to an `MroDispatch` class whose "
            "`.dispatch(...)` loop is called, but returns a type incompatible with the "
            "handled event — `MroDispatch.replace_value` will raise `TypeError` at runtime "
            "(BOUND-7 / IMPL-10)."
        ),
        owner=(
            "`MroDispatch.consume_handlers` enforces `replace_value`: every dispatched "
            "`@handles(EventType)` handler must return `None` (preserve event), `self.DISCARD` "
            "(drop event), or an instance of the same event type."
        ),
        factoring=(
            "Return `None` from observer handlers (`-> None`), return `self.DISCARD` to drop "
            "the event, or return a replacement instance of the handled event type."
        ),
    )
    finding_spec = restated.spec(
        PatternId.MRO_DISPATCH_INCOMPATIBLE_HANDLER_RETURN,
        "MroDispatch @handles handler returns incompatible type",
        "every dispatched `@handles(EventType)` handler returns `None`, `self.DISCARD`, or the handled event type",
        "`@handles(EventType)` handler on a dispatched `MroDispatch` returns a type rejected by `replace_value`",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: MroDispatchContractContext,
    ) -> str:
        details = _listed(
            context.incompatible_details.get(site.group, f"`{site.symbol}`") for site in sites
        )
        return (
            f"{len(sites)} dispatched `MroDispatch` `@handles` handler(s) return type(s) "
            f"incompatible with `MroDispatch.replace_value`: {details}."
        )


__all__ = [
    "MroDispatchClassFact",
    "MroDispatchContractContext",
    "MroDispatchHandlerFact",
    "MroDispatchHandlerReturnSiteFamily",
    "MroDispatchIncompatibleHandlerReturnDetector",
    "MroDispatchModuleFacts",
]
