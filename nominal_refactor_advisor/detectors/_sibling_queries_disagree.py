"""Detector for one function reading a query and that query's filtered sibling.

`CheckpointingMode.native_candidates_for_vram` is `candidates_for_vram` with the offloading
members filtered out. `from_live_vram` takes its batch ceiling from the native query and its
modes from `modes_for_vram`, which reads the unfiltered one: two answers to "which modes may
this envelope run", combined as if they agreed."""

from __future__ import annotations

import ast
import re
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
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


def _reads_tuple(node: ast.AST) -> tuple[str, ...]:
    """Sorted unique local names and call tokens read inside `node`."""

    found: set[str] = set()
    stack: list[ast.AST] = [node]
    while stack:
        inner = stack.pop()
        if isinstance(inner, ast.Name):
            if isinstance(inner.ctx, ast.Load):
                found.add(inner.id)
            continue
        if isinstance(inner, ast.Call):
            func = inner.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                found.add(f"{func.value.id}.{func.attr}@{inner.lineno}")
        stack.extend(ast.iter_child_nodes(inner))
    return tuple(sorted(found))


def _target_names(target: ast.AST) -> Iterator[str]:
    stack: list[ast.AST] = [target]
    while stack:
        inner = stack.pop()
        if isinstance(inner, ast.Name):
            yield inner.id
        else:
            stack.extend(ast.iter_child_nodes(inner))


_LEAF_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset(
    (
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Store,
        ast.Del,
        ast.arg,
        ast.alias,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.Import,
        ast.ImportFrom,
    )
)


def _extract_function_facts(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[
    tuple[MethodCall, ...],
    tuple[tuple[str, tuple[str, ...]], ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Single-BFS extraction of calls, flows, iterated filters, and subset returns."""

    calls: list[MethodCall] = []
    flows: list[tuple[str, tuple[str, ...]]] = []
    bound: dict[str, ast.expr] = {}
    filters: set[str] = set()
    returns: list[ast.expr] = []
    skip_types = _LEAF_SKIP_TYPES
    iter_children = ast.iter_child_nodes
    queue: deque[ast.AST] = deque((function,))
    while queue:
        node = queue.popleft()
        node_type = type(node)
        if node_type in skip_types:
            continue
        queue.extend(iter_children(node))
        if node_type is ast.Call:
            match node:
                case ast.Call(
                    func=ast.Attribute(value=ast.Name(id=receiver), attr=method)
                ):
                    arg_names: set[str] = set()
                    for argument in node.args:
                        arg_names.update(_reads_tuple(argument))
                    for keyword in node.keywords:
                        arg_names.update(_reads_tuple(keyword.value))
                    calls.append(
                        MethodCall(
                            receiver, method, node.lineno, tuple(sorted(arg_names))
                        )
                    )
        elif node_type is ast.Assign:
            assert isinstance(node, ast.Assign)
            sources = _reads_tuple(node.value)
            for target in node.targets:
                if type(target) is ast.Name:
                    bound[target.id] = node.value
                    flows.append((target.id, sources))
                else:
                    for target_name in _target_names(target):
                        flows.append((target_name, sources))
        elif node_type is ast.AnnAssign or node_type is ast.AugAssign:
            match node:
                case ast.AnnAssign(target=ast.Name(id=name), value=value) | ast.AugAssign(
                    target=ast.Name(id=name), value=value
                ) if value is not None:
                    flows.append((name, _reads_tuple(value)))
        elif node_type is ast.NamedExpr:
            match node:
                case ast.NamedExpr(target=ast.Name(id=name), value=value):
                    flows.append((name, _reads_tuple(value)))
        elif node_type is ast.For or node_type is ast.AsyncFor:
            match node:
                case ast.For(
                    iter=ast.Call(
                        func=ast.Attribute(value=ast.Name(id=receiver), attr=method)
                    )
                ) | ast.AsyncFor(
                    iter=ast.Call(
                        func=ast.Attribute(value=ast.Name(id=receiver), attr=method)
                    )
                ) if receiver in _OWN_RECEIVERS:
                    filters.add(method)
        elif node_type is ast.Return:
            assert isinstance(node, ast.Return)
            if node.value is not None:
                returns.append(node.value)
        elif node_type in COMPREHENSION_NODES:
            assert isinstance(node, COMPREHENSION_NODES)
            for generator in node.generators:
                match generator.iter:
                    case ast.Call(
                        func=ast.Attribute(value=ast.Name(id=receiver), attr=method)
                    ) if receiver in _OWN_RECEIVERS:
                        filters.add(method)
    subset: set[str] = set()
    for ret_value in returns:
        subset.update(_subset(ret_value, bound))
    return tuple(calls), tuple(flows), tuple(sorted(filters)), tuple(sorted(subset))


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


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    arguments = function.args
    return tuple(sorted(
        argument.arg
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if argument.arg not in {"self", "cls"}
    ))


def _filtered_methods(node: ast.AST) -> Iterator[str]:
    if isinstance(node, COMPREHENSION_NODES):
        for generator in node.generators:
            if not generator.ifs:
                continue
            match generator.iter:
                case ast.Call(
                    func=ast.Attribute(value=ast.Name(id=receiver), attr=method)
                ) if receiver in _OWN_RECEIVERS:
                    yield method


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


class FunctionCallsProjectionFamily(RestatingSiteFamily[FunctionCallsModule]):
    """Per-module projection of every function's method calls and filtered siblings."""

    item_type = FunctionCallsModule
    cache_payload_max_bytes = 2_000_000
    focused_report_local_only = False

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
                    calls, flows, filters, subset_of = _extract_function_facts(statement)
                    yield FunctionCallsSite(
                        parsed_module.file_path, statement.lineno, symbol, class_symbol or symbol,
                        (name,), class_symbol, _parameters(statement), calls,
                        flows, filters, subset_of,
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
        by_leaf: dict[str, list[str]] = defaultdict(list)
        for symbol in self.known:
            by_leaf[symbol.rpartition(".")[2]].append(symbol)
        self.single_by_leaf: dict[str, str] = {
            leaf: candidates[0]
            for leaf, candidates in by_leaf.items()
            if len(candidates) == 1
        }
        self._cache: dict[tuple[str, str], FunctionCallsSite | None] = {}

    def resolve(self, caller: FunctionCallsSite, call: MethodCall) -> FunctionCallsSite | None:
        if call.receiver in _OWN_RECEIVERS:
            receiver = caller.class_symbol
            if receiver not in self.known:
                return None
        else:
            receiver = self.single_by_leaf.get(call.receiver, "")
            if not receiver:
                return None
        key = (receiver, call.method)
        cached = self._cache.get(key)
        if cached is not None or key in self._cache:
            return cached
        resolved: FunctionCallsSite | None = None
        for owner in self.authority.lookup_prefix(receiver):
            method = self.methods.get((owner.symbol, call.method))
            if method is not None:
                resolved = method
                break
        self._cache[key] = resolved
        return resolved


def _site_key(site: FunctionCallsSite) -> tuple[str, int, str]:
    return (site.file_path, site.lineno, site.symbol)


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
    pairs_by_filtered: dict[
        tuple[str, int, str], list[tuple[int, FunctionCallsSite, FunctionCallsSite]]
    ] = defaultdict(list)
    filtered_names: set[str] = set()
    for pair_index, (filtered, query) in enumerate(pairs):
        pairs_by_filtered[_site_key(filtered)].append((pair_index, filtered, query))
        filtered_names.add(filtered.name)
    wrapper_inner_keys: dict[tuple[str, int, str], frozenset[tuple[str, int, str]]] = {}

    def _inner_keys(wrapper: FunctionCallsSite) -> frozenset[tuple[str, int, str]]:
        key = _site_key(wrapper)
        cached = wrapper_inner_keys.get(key)
        if cached is not None:
            return cached
        resolved_keys = frozenset(
            _site_key(inner_method)
            for inner_call in wrapper.calls
            if (inner_method := resolver.resolve(wrapper, inner_call)) is not None
        )
        wrapper_inner_keys[key] = resolved_keys
        return resolved_keys

    for reader in sites:
        if not any(call.method in filtered_names for call in reader.calls):
            continue
        resolved: list[tuple[MethodCall, FunctionCallsSite, tuple[str, int, str]]] = []
        first_call_by_key: dict[tuple[str, int, str], MethodCall] = {}
        calls_by_key: dict[tuple[str, int, str], list[MethodCall]] = defaultdict(list)
        for call in reader.calls:
            method = resolver.resolve(reader, call)
            if method is None:
                continue
            method_key = _site_key(method)
            resolved.append((call, method, method_key))
            if method_key not in first_call_by_key:
                first_call_by_key[method_key] = call
            calls_by_key[method_key].append(call)
        matched_pairs: list[tuple[int, FunctionCallsSite, FunctionCallsSite, MethodCall]] = []
        for method_key, filtered_call in first_call_by_key.items():
            for pair_index, filtered, query in pairs_by_filtered.get(method_key, ()):
                matched_pairs.append((pair_index, filtered, query, filtered_call))
        if not matched_pairs:
            continue
        matched_pairs.sort(key=lambda item: item[0])
        reader_key = _site_key(reader)
        for _pair_index, filtered, query, filtered_call in matched_pairs:
            filtered_key = _site_key(filtered)
            query_key = _site_key(query)
            if reader_key == filtered_key or reader_key == query_key:
                continue
            if query.name in reader.filters:
                continue
            candidates: list[SiblingQueryRead] = [
                SiblingQueryRead(reader, filtered, query, filtered_call, call)
                for call in calls_by_key.get(query_key, ())
            ]
            for call, wrapper, wrapper_key in resolved:
                if wrapper_key == filtered_key or wrapper_key == query_key:
                    continue
                inner_keys = _inner_keys(wrapper)
                if query_key in inner_keys and filtered_key not in inner_keys:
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
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_projected = tuple(
            item
            for item in scope_context.target_items_by_family.get(
                FunctionCallsProjectionFamily, ()
            )
            if isinstance(item, FunctionCallsModule)
        )
        target_sites = tuple(site for mod in target_projected for site in mod.sites)
        if not target_sites:
            return {}

        class_index = scope_context.class_index
        authority = class_index.declared_mro_authority
        known = class_index.classes_by_symbol
        by_leaf: dict[str, list[str]] = defaultdict(list)
        for symbol in known:
            by_leaf[symbol.rpartition(".")[2]].append(symbol)
        single_by_leaf = {
            leaf: candidates[0]
            for leaf, candidates in by_leaf.items()
            if len(candidates) == 1
        }
        sources_by_mod = scope_context.sources_by_mod
        target_mods = scope_context.target_module_names

        # Case 1: target is `reader` or `wrapper` calling a class method -> hop-1 provider
        # modules hold `filtered`, `query` (same class as `filtered`), and any `wrapper`.
        hop1_mods: set[str] = set()
        watch_reader_names: set[str] = set()
        own_recv_group = "|".join(re.escape(recv) for recv in sorted(_OWN_RECEIVERS))
        for site in target_sites:
            for call in site.calls:
                if call.receiver in _OWN_RECEIVERS:
                    receiver = site.class_symbol
                else:
                    receiver = single_by_leaf.get(call.receiver, "")
                if receiver not in known:
                    continue
                for owner in authority.lookup_prefix(receiver):
                    owner_cls = known.get(owner.symbol)
                    if owner_cls is None:
                        continue
                    if (
                        call.method not in owner_cls.method_names
                        and call.method not in owner_cls.abstract_method_names
                    ):
                        continue
                    hop1_mods.add(owner_cls.module_name)
                    # Case 3: target method acts as a `wrapper` for a non-target (filtered, query)
                    # pair on `owner_cls`. Target-owned providers are already checked exactly by
                    # Case 2; non-target providers must contain a `self/cls.<query>(` comprehension
                    # filter (`for ` and `if `).
                    if (
                        site.class_symbol
                        and owner_cls.module_name not in target_mods
                        and site.name not in watch_reader_names
                    ):
                        owner_src = sources_by_mod.get(owner_cls.module_name, "")
                        if (
                            "for " in owner_src
                            and "if " in owner_src
                            and re.search(
                                rf"\b(?:{own_recv_group})\s*\.\s*{re.escape(call.method)}\s*\(",
                                owner_src,
                            )
                            is not None
                        ):
                            watch_reader_names.add(site.name)
                    break

        # Case 2: target declares a (filtered, query) pair on the same class.
        target_methods_map = {
            (site.class_symbol, site.name): site
            for site in target_sites
            if site.class_symbol
        }
        has_target_pair = False
        for site in target_sites:
            if not site.subset_of or not site.class_symbol:
                continue
            for query_name in site.subset_of:
                query = target_methods_map.get((site.class_symbol, query_name))
                if query is None or query.parameters != site.parameters:
                    continue
                has_target_pair = True
                watch_reader_names.add(site.name)
                watch_reader_names.add(query.name)

        if not has_target_pair and not hop1_mods:
            return {}

        req_mods = set(target_mods | hop1_mods)
        if watch_reader_names:
            call_pattern = re.compile(
                r"\.\s*(?:"
                + "|".join(re.escape(name) for name in sorted(watch_reader_names))
                + r")\s*\("
            )
            for mod_name, source in sources_by_mod.items():
                if mod_name not in req_mods and call_pattern.search(source) is not None:
                    req_mods.add(mod_name)
        return {FunctionCallsProjectionFamily: frozenset(req_mods)}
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

    def _findings_for_modules(
        self,
        class_index: CompactClassFamilyIndex,
        modules: Sequence[FunctionCallsModule],
        includes_path: Callable[[Path], bool] | None = None,
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for read in _sibling_reads(class_index, modules):
            read_sites = read.sites()
            if includes_path is not None and not any(
                includes_path(Path(site.file_path)) for site in read_sites
            ):
                continue
            findings.append(
                self.build_finding(
                    f"`{read.reader.symbol}` reads `{read.filtered.symbol}` (line "
                    f"{read.filtered_call.lineno}) and{read.through()} `{read.query.symbol}` (line "
                    f"{read.query_call.lineno}), the unfiltered query it filters: two answers to one "
                    "question that disagree on every member the filter drops.",
                    tuple(site.location for site in read_sites),
                )
            )
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        modules = FunctionCallsProjectionFamily.modules_in(projections_by_family)
        return self._findings_for_modules(class_index, modules)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = [module for module in modules if includes_path(module.path)]
        if not target_modules:
            return []
        module_by_file = {module.file_path: module for module in modules}
        projected_by_file: dict[str, tuple[FunctionCallsModule, ...]] = {}

        def _ensure_projected(file_paths: Sequence[str] | set[str]) -> list[FunctionCallsModule]:
            missing_modules = [
                module_by_file[fp]
                for fp in sorted(file_paths)
                if fp not in projected_by_file and fp in module_by_file
            ]
            if not missing_modules:
                return []
            added: list[FunctionCallsModule] = []
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(
                    missing_modules, FunctionCallsProjectionFamily
                )
                for mod_obj in missing_modules:
                    mods = tuple(
                        collect_family_items(mod_obj, FunctionCallsProjectionFamily)
                    )
                    projected_by_file[mod_obj.file_path] = mods
                    added.extend(mods)
            return added

        _ensure_projected([module.file_path for module in target_modules])
        target_projected = tuple(
            mod for mods in projected_by_file.values() for mod in mods
        )
        target_sites = [site for mod in target_projected for site in mod.sites]
        if not target_sites:
            return []

        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        known = class_index.classes_by_symbol
        by_leaf: dict[str, list[str]] = defaultdict(list)
        for symbol in known:
            by_leaf[symbol.rpartition(".")[2]].append(symbol)
        single_by_leaf = {
            leaf: candidates[0]
            for leaf, candidates in by_leaf.items()
            if len(candidates) == 1
        }

        def _files_for_calls(sites: Sequence[FunctionCallsSite]) -> set[str]:
            files: set[str] = set()
            for site in sites:
                for call in site.calls:
                    if call.receiver in _OWN_RECEIVERS:
                        receiver = site.class_symbol
                    else:
                        receiver = single_by_leaf.get(call.receiver, "")
                    if receiver not in known:
                        continue
                    files.add(known[receiver].file_path)
                    for ancestor in class_index.ancestor_symbols(receiver):
                        owner_cls = known.get(ancestor)
                        if owner_cls is not None:
                            files.add(owner_cls.file_path)
            return files

        # Hop 1: providers & potential wrappers called directly by target sites.
        hop1_files = _files_for_calls(target_sites)
        hop1_mods = _ensure_projected(hop1_files)
        hop1_sites = [site for mod in hop1_mods for site in mod.sites]

        # Hop 2: queries called inside hop-1 wrappers.
        if hop1_sites:
            _ensure_projected(_files_for_calls(hop1_sites))

        # Check whether any (filtered, query) pair exists in target_modules or hop-1
        # (the latter handles a target method acting as a wrapper for a hop-1 query).
        local_and_hop1_sites = [
            site
            for mods in projected_by_file.values()
            for mod in mods
            for site in mod.sites
        ]
        methods_map = {
            (site.class_symbol, site.name): site
            for site in local_and_hop1_sites
            if site.class_symbol
        }
        target_files = {module.file_path for module in target_modules}
        target_called_names = {
            call.method
            for site in target_sites
            if site.class_symbol
            for call in site.calls
        }
        watch_method_names: set[str] = set()
        for site in local_and_hop1_sites:
            if not site.subset_of or not site.class_symbol:
                continue
            for query_name in site.subset_of:
                query = methods_map.get((site.class_symbol, query_name))
                if query is None or query.parameters != site.parameters:
                    continue
                if site.file_path in target_files or query.file_path in target_files:
                    watch_method_names.add(site.name)
                    watch_method_names.add(query.name)
                elif query.name in target_called_names:
                    watch_method_names.add(site.name)

        if watch_method_names:
            reader_files = {
                module.file_path
                for module in modules
                if module.file_path not in projected_by_file
                and any(name in module.source for name in watch_method_names)
            }
            _ensure_projected(reader_files)

        all_projected = tuple(
            mod for mods in projected_by_file.values() for mod in mods
        )
        findings = self._findings_for_modules(
            class_index,
            all_projected,
            includes_path=includes_path,
        )
        return self._normalize_findings(findings, config)
