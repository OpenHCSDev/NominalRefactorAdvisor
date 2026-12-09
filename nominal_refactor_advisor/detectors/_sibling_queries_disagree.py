"""Detector for one function reading a query and that query's filtered sibling.

`CheckpointingMode.native_candidates_for_vram` is `candidates_for_vram` with the offloading
members filtered out. `from_live_vram` takes its batch ceiling from the native query and its
modes from `modes_for_vram`, which reads the unfiltered one: two answers to "which modes may
this envelope run", combined as if they agreed."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.type_test_dispatch import DispatchKind
from nominal_refactor_advisor.restated_fact_observations import (
    COMPREHENSION_NODES,
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_OWN_RECEIVERS = frozenset(kind.receiver for kind in DispatchKind.__subclasses__())


@dataclass(frozen=True)
class MethodCall:
    """`receiver.method(...)` with a bare-name receiver, at `lineno`, and the local names its
    arguments read."""

    receiver: str
    method: str
    lineno: int
    arguments: tuple[str, ...]

    @property
    def token(self) -> str:
        """The name a flow uses for this call's result."""

        return f"{self.receiver}.{self.method}@{self.lineno}"


def _reads(node: ast.AST) -> Iterator[str]:
    """Local names an expression reads, and the tokens of the method calls inside it."""

    for inner in ast.walk(node):
        match inner:
            case ast.Name(id=name, ctx=ast.Load()):
                yield name
            case ast.Call(func=func):
                for receiver, method in _named_method(func):
                    yield f"{receiver}.{method}@{inner.lineno}"


@dataclass(frozen=True)
class FunctionCallsSite(DetailNamedSite, RestatingSite):
    """One function, the class that declares it, its calls, and the queries it filters.

    `filters` names every method whose result this function iterates itself, so it already
    splits that result's members; `subset_of` names those whose `if`-filtered elements,
    unmapped, are what it returns: the function is that method's filtered sibling."""

    class_symbol: str
    parameters: tuple[str, ...]
    calls: tuple[MethodCall, ...]
    flows: tuple[tuple[str, tuple[str, ...]], ...]
    filters: tuple[str, ...]
    subset_of: tuple[str, ...]

    def derived_from(self, call: MethodCall) -> frozenset[str]:
        """The local names whose value is computed, at any distance, from `call`'s result."""

        derived = {call.token}
        changed = True
        while changed:
            changed = False
            for target, sources in self.flows:
                if target not in derived and derived.intersection(sources):
                    derived.add(target)
                    changed = True
        return frozenset(derived)


@dataclass(frozen=True)
class FunctionCallsModule(RestatingSiteModule):
    sites: tuple[FunctionCallsSite, ...]


def _calls(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[MethodCall, ...]:
    return tuple(
        MethodCall(
            receiver,
            method,
            node.lineno,
            tuple(sorted({
                name
                for argument in (*node.args, *(keyword.value for keyword in node.keywords))
                for name in _reads(argument)
            })),
        )
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        for receiver, method in _named_method(node.func)
    )


def _flows(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Each assignment as (target name, names and call tokens its value reads)."""

    flows: list[tuple[str, tuple[str, ...]]] = []
    for node in ast.walk(function):
        match node:
            case ast.Assign(targets=targets, value=value):
                sources = tuple(sorted(set(_reads(value))))
                flows.extend(
                    (name.id, sources)
                    for target in targets
                    for name in ast.walk(target)
                    if isinstance(name, ast.Name)
                )
            case ast.AnnAssign(target=ast.Name(id=name), value=value) | ast.AugAssign(
                target=ast.Name(id=name), value=value
            ) if value is not None:
                flows.append((name, tuple(sorted(set(_reads(value))))))
            case ast.NamedExpr(target=ast.Name(id=name), value=value):
                flows.append((name, tuple(sorted(set(_reads(value))))))
    return tuple(flows)


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    arguments = function.args
    return tuple(sorted(
        argument.arg
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if argument.arg not in {"self", "cls"}
    ))


def _named_method(node: ast.expr) -> Iterator[tuple[str, str]]:
    match node:
        case ast.Attribute(value=ast.Name(id=receiver), attr=method):
            yield (receiver, method)


def _iterations(node: ast.AST) -> Iterator[tuple[str, bool]]:
    """Each `cls`/`self` method whose result a `for` statement or comprehension iterates,
    with whether an `if` clause filters it."""

    match node:
        case ast.For(iter=ast.Call(func=func)) | ast.AsyncFor(iter=ast.Call(func=func)):
            for receiver, method in _named_method(func):
                if receiver in _OWN_RECEIVERS:
                    yield (method, False)
    if isinstance(node, COMPREHENSION_NODES):
        for generator in node.generators:
            if isinstance(generator.iter, ast.Call):
                for receiver, method in _named_method(generator.iter.func):
                    if receiver in _OWN_RECEIVERS:
                        yield (method, bool(generator.ifs))


def _filtered_methods(node: ast.AST) -> Iterator[str]:
    return (method for method, filtered in _iterations(node) if filtered)


def _subset(node: ast.expr | None, bound: dict[str, ast.expr], seen: frozenset[str] = frozenset()) -> Iterator[str]:
    """The query a returned expression is a pure subset of: a comprehension yielding its own
    loop target, directly, through a local name, or as the left side of `or fallback`.
    `seen` stops at a name bound from itself (`x = x or y`)."""

    match node:
        case ast.Name(id=name) if name in bound and name not in seen:
            yield from _subset(bound[name], bound, seen | {name})
        case ast.BoolOp(op=ast.Or(), values=[first, *_]):
            yield from _subset(first, bound, seen)
        case ast.Call(func=ast.Name(id="tuple" | "list" | "set" | "frozenset"), args=[inner]):
            yield from _subset(inner, bound, seen)
        case ast.GeneratorExp(elt=ast.Name(id=element), generators=[ast.comprehension(target=ast.Name(id=target))]) | ast.ListComp(
            elt=ast.Name(id=element), generators=[ast.comprehension(target=ast.Name(id=target))]
        ) | ast.SetComp(elt=ast.Name(id=element), generators=[ast.comprehension(target=ast.Name(id=target))]) if element == target:
            yield from _filtered_methods(node)


def _filters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[tuple[str, ...], tuple[str, ...]]:
    bound = {
        name: value
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        for name, value in ((target.id, node.value),)
    }
    filters = {method for node in ast.walk(function) for method, _ in _iterations(node)}
    subset = {
        method
        for node in ast.walk(function)
        if isinstance(node, ast.Return)
        for method in _subset(node.value, bound)
    }
    return tuple(sorted(filters)), tuple(sorted(subset))


class FunctionCallsProjectionFamily(RestatingSiteFamily[FunctionCallsModule]):
    """Per-module projection of every function's method calls and filtered siblings."""

    item_type = FunctionCallsModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[FunctionCallsSite]:
        yield from cls._functions(parsed_module, parsed_module.module.body, (), "")

    @classmethod
    def _functions(
        cls,
        parsed_module: ParsedModule,
        body: Sequence[ast.stmt],
        qualname: tuple[str, ...],
        class_symbol: str,
    ) -> Iterator[FunctionCallsSite]:
        for statement in body:
            match statement:
                case ast.ClassDef(name=name, body=class_body):
                    inner = (*qualname, name)
                    yield from cls._functions(
                        parsed_module, class_body, inner, f"{parsed_module.module_name}.{'.'.join(inner)}"
                    )
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    symbol = f"{parsed_module.module_name}.{'.'.join((*qualname, name))}"
                    yield FunctionCallsSite(
                        parsed_module.file_path, statement.lineno, symbol, class_symbol or symbol,
                        (name,), class_symbol, _parameters(statement), _calls(statement),
                        _flows(statement), *_filters(statement),
                    )


@dataclass(frozen=True)
class SiblingQueryRead:
    """A function that reads `filtered` and its source `query`, with one result feeding the
    other call's arguments."""

    reader: FunctionCallsSite
    filtered: FunctionCallsSite
    query: FunctionCallsSite
    filtered_call: MethodCall
    query_call: MethodCall

    def through(self) -> str:
        return ""

    def sites(self) -> tuple[FunctionCallsSite, ...]:
        return (self.reader, self.filtered, self.query)


@dataclass(frozen=True)
class WrappedSiblingQueryRead(SiblingQueryRead):
    """The unfiltered query reached through `wrapper`, a method that reads it and not the
    filtered sibling."""

    wrapper: FunctionCallsSite

    def through(self) -> str:
        return f" through `{self.wrapper.symbol}`"

    def sites(self) -> tuple[FunctionCallsSite, ...]:
        return (*super().sites(), self.wrapper)


class _MethodResolver:
    """Resolves `receiver.method` to the declaring method through the declared MRO."""

    def __init__(self, class_index: CompactClassFamilyIndex, sites: Sequence[FunctionCallsSite]) -> None:
        self.authority = class_index.declared_mro_authority
        self.known = class_index.classes_by_symbol
        self.methods = {(site.class_symbol, site.name): site for site in sites if site.class_symbol}
        self.by_leaf: dict[str, list[str]] = defaultdict(list)
        for symbol in self.known:
            self.by_leaf[symbol.rpartition(".")[2]].append(symbol)

    def resolve(self, caller: FunctionCallsSite, call: MethodCall) -> FunctionCallsSite | None:
        if call.receiver in _OWN_RECEIVERS:
            receiver = caller.class_symbol
        else:
            candidates = self.by_leaf.get(call.receiver, [])
            receiver = candidates[0] if len(candidates) == 1 else ""
        if receiver not in self.known:
            return None
        for owner in self.authority.lookup_prefix(receiver):
            method = self.methods.get((owner.symbol, call.method))
            if method is not None:
                return method
        return None


def _sibling_reads(
    class_index: CompactClassFamilyIndex, modules: Sequence[FunctionCallsModule]
) -> Iterator[SiblingQueryRead]:
    sites = [site for module in modules for site in module.sites]
    resolver = _MethodResolver(class_index, sites)
    pairs = [
        (filtered, query)
        for filtered in sites
        for name in filtered.subset_of
        if (query := resolver.methods.get((filtered.class_symbol, name))) is not None
        and query.parameters == filtered.parameters
    ]
    if not pairs:
        return
    for reader in sites:
        resolved = [(call, method) for call in reader.calls if (method := resolver.resolve(reader, call))]
        for filtered, query in pairs:
            if reader in (filtered, query) or query.name in reader.filters:
                continue
            filtered_call = next((call for call, method in resolved if method == filtered), None)
            if filtered_call is None:
                continue
            candidates: list[SiblingQueryRead] = [
                SiblingQueryRead(reader, filtered, query, filtered_call, call)
                for call, method in resolved
                if method == query
            ]
            for call, wrapper in resolved:
                if wrapper in (filtered, query):
                    continue
                inner = [resolver.resolve(wrapper, inner_call) for inner_call in wrapper.calls]
                if query in inner and filtered not in inner:
                    candidates.append(
                        WrappedSiblingQueryRead(reader, filtered, query, filtered_call, call, wrapper)
                    )
            for read in candidates:
                if _gates(reader, read.filtered_call, read.query_call):
                    yield read
                    break


def _gates(reader: FunctionCallsSite, first: MethodCall, second: MethodCall) -> bool:
    """Whether one call's result reaches the other call's arguments inside `reader`."""

    return bool(
        reader.derived_from(first).intersection(second.arguments)
        or reader.derived_from(second).intersection(first.arguments)
    )


class SiblingQueriesDisagreeDetector(CompactClassIndexMultiProjectionDetector):
    """Detect a function reading a query and the filtered sibling of that query."""

    detector_id = "sibling_queries_disagree_in_one_function"
    module_projection_families = (
        FunctionCallsProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.SIBLING_QUERIES_DISAGREE_IN_ONE_FUNCTION,
        "One function reads a query and its filtered sibling (IDEN-5)",
        "A method filters another method's result, and one function reads both: the filtered "
        "answer and the unfiltered answer to one question disagree on every member the filter "
        "drops, and the function combines them as if they agreed.",
        "read one of the two queries everywhere in the function, through one local binding, "
        "or pass the chosen query into the wrapper that reads the other",
        "function reading a query and its filtered sibling",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        modules = FunctionCallsProjectionFamily.modules_in(projections_by_family)
        findings: list[RefactorFinding] = []
        for read in _sibling_reads(class_index, modules):
            findings.append(self.build_finding(
                f"`{read.reader.symbol}` reads `{read.filtered.symbol}` (line "
                f"{read.filtered_call.lineno}) and{read.through()} `{read.query.symbol}` (line "
                f"{read.query_call.lineno}), the unfiltered query it filters: two answers to one "
                "question that disagree on every member the filter drops.",
                tuple(site.location for site in read.sites()),
            ))
        return findings
