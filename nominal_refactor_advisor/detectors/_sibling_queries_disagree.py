from __future__ import annotations
import ast
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import re
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.type_test_dispatch import DispatchKind
from nominal_refactor_advisor.restated_fact_observations import COMPREHENSION_NODES, RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_OWN_RECEIVERS = frozenset((kind.receiver for kind in DispatchKind.__subclasses__()))
_LEAF_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset((ast.Name, ast.Constant, ast.Load, ast.Store, ast.Del, ast.arg, ast.alias, ast.Pass, ast.Break, ast.Continue, ast.Import, ast.ImportFrom))
MethodCall = declare_record('MethodCall', [('receiver', 'str'), ('method', 'str'), ('lineno', 'int'), ('arguments', 'tuple[str, ...]')], namespace={'token': property(lambda self: f'{self.receiver}.{self.method}@{self.lineno}')})

def _reads_tuple(node: ast.AST) -> tuple[str, ...]:
    found: set[str] = set()
    stack: list[ast.AST] = [node]
    while stack:
        if isinstance((inner := stack.pop()), ast.Name):
            if isinstance(inner.ctx, ast.Load): found.add(inner.id)
            continue
        if isinstance(inner, ast.Call) and isinstance((func := inner.func), ast.Attribute) and isinstance(func.value, ast.Name): found.add(f'{func.value.id}.{func.attr}@{inner.lineno}')
        stack.extend(ast.iter_child_nodes(inner))
    return tuple(sorted(found))

def _target_names(target: ast.AST) -> Iterator[str]:
    stack: list[ast.AST] = [target]
    while stack:
        if isinstance((inner := stack.pop()), ast.Name): yield inner.id
        else: stack.extend(ast.iter_child_nodes(inner))

@dataclass(frozen=True)
class FunctionCallsSite(DetailNamedSite, RestatingSite):
    class_symbol: str
    parameters: tuple[str, ...]
    calls: tuple[MethodCall, ...]
    flows: tuple[tuple[str, tuple[str, ...]], ...]
    filters: tuple[str, ...]
    subset_of: tuple[str, ...]
    def derived_from(self, call: MethodCall) -> frozenset[str]:
        derived = {call.token}
        changed = True
        while changed:
            changed = False
            for target, sources in self.flows:
                if target not in derived and derived.intersection(sources):
                    derived.add(target)
                    changed = True
        return frozenset(derived)

FunctionCallsModule = declare_record('FunctionCallsModule', [('sites', 'tuple[FunctionCallsSite, ...]')], _bases=(RestatingSiteModule,))

def _subset(node: ast.expr | None, bound: dict[str, ast.expr], seen: frozenset[str]=frozenset()) -> Iterator[str]:
    match node:
        case ast.Name(id=name) if name in bound and name not in seen: yield from _subset(bound[name], bound, seen | {name})
        case ast.BoolOp(op=ast.Or(), values=[first, *_]): yield from _subset(first, bound, seen)
        case ast.Call(func=ast.Name(id='tuple' | 'list' | 'set' | 'frozenset'), args=[inner]): yield from _subset(inner, bound, seen)
        case ast.GeneratorExp(elt=ast.Name(id=elt), generators=[ast.comprehension(target=ast.Name(id=tgt), ifs=ifs, iter=it)]) | ast.ListComp(elt=ast.Name(id=elt), generators=[ast.comprehension(target=ast.Name(id=tgt), ifs=ifs, iter=it)]) | ast.SetComp(elt=ast.Name(id=elt), generators=[ast.comprehension(target=ast.Name(id=tgt), ifs=ifs, iter=it)]) if elt == tgt and ifs:
            match it:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method)) if recv in _OWN_RECEIVERS: yield method

class FunctionCallsProjectionFamily(RestatingSiteFamily[FunctionCallsModule]):
    item_type = FunctionCallsModule
    cache_payload_max_bytes = 2000000
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[FunctionCallsSite]: yield from cls._functions(parsed_module, parsed_module.module.body, (), '')
    @classmethod
    def _functions(cls, parsed_module: ParsedModule, body: Sequence[ast.stmt], qualname: tuple[str, ...], class_symbol: str) -> Iterator[FunctionCallsSite]:
        for stmt in body:
            match stmt:
                case ast.ClassDef(name=name, body=class_body):
                    inner = (*qualname, name)
                    yield from cls._functions(parsed_module, class_body, inner, f"{parsed_module.module_name}.{'.'.join(inner)}")
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    symbol = f"{parsed_module.module_name}.{'.'.join((*qualname, name))}"
                    calls: list[MethodCall] = []
                    flows: list[tuple[str, tuple[str, ...]]] = []
                    bound: dict[str, ast.expr] = {}
                    filters: set[str] = set()
                    returns: list[ast.expr] = []
                    queue: deque[ast.AST] = deque((stmt,))
                    while queue:
                        if type((node := queue.popleft())) in _LEAF_SKIP_TYPES: continue
                        queue.extend(ast.iter_child_nodes(node))
                        match node:
                            case ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method)):
                                arg_names = {i for a in (*node.args, *(kw.value for kw in node.keywords)) for i in _reads_tuple(a)}
                                calls.append(MethodCall(recv, method, node.lineno, tuple(sorted(arg_names))))
                            case ast.Assign(targets=targets, value=value):
                                sources = _reads_tuple(value)
                                for tgt in targets:
                                    if type(tgt) is ast.Name:
                                        bound[tgt.id] = value
                                        flows.append((tgt.id, sources))
                                    else: flows.extend(((tn, sources) for tn in _target_names(tgt)))
                            case ast.AnnAssign(target=ast.Name(id=tname), value=value) | ast.AugAssign(target=ast.Name(id=tname), value=value) | ast.NamedExpr(target=ast.Name(id=tname), value=value) if value is not None:
                                flows.append((tname, _reads_tuple(value)))
                            case ast.For(iter=ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method))) | ast.AsyncFor(iter=ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method))) if recv in _OWN_RECEIVERS:
                                filters.add(method)
                            case ast.Return(value=value) if value is not None: returns.append(value)
                            case _ if isinstance(node, COMPREHENSION_NODES):
                                for gen in node.generators:
                                    match gen.iter:
                                        case ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method)) if recv in _OWN_RECEIVERS: filters.add(method)
                    params = tuple(sorted((a.arg for a in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs) if a.arg not in {'self', 'cls'})))
                    subset = tuple(sorted({i for rv in returns for i in _subset(rv, bound)}))
                    yield FunctionCallsSite(parsed_module.file_path, stmt.lineno, symbol, class_symbol or symbol, (name,), class_symbol, params, tuple(calls), tuple(flows), tuple(sorted(filters)), subset)

def _site_key(site: FunctionCallsSite) -> tuple[str, int, str]: return (site.file_path, site.lineno, site.symbol)

def _sibling_reads(class_index: CompactClassFamilyIndex, modules: Sequence[FunctionCallsModule]) -> Iterator[tuple[FunctionCallsSite, FunctionCallsSite, FunctionCallsSite, MethodCall, MethodCall, FunctionCallsSite | None]]:
    sites = [s for m in modules for s in m.sites]
    authority, known = (class_index.declared_mro_authority, class_index.classes_by_symbol)
    methods = {(s.class_symbol, s.name): s for s in sites if s.class_symbol}
    pairs = [(f, q) for f in sites for name in f.subset_of if (q := methods.get((f.class_symbol, name))) is not None and q.parameters == f.parameters]
    if not pairs: return
    by_leaf: dict[str, list[str]] = defaultdict(list)
    for sym in known: by_leaf[sym.rpartition('.')[2]].append(sym)
    single_by_leaf = {leaf: cands[0] for leaf, cands in by_leaf.items() if len(cands) == 1}
    resolve_cache: dict[tuple[str, str], FunctionCallsSite | None] = {}
    def _resolve(caller: FunctionCallsSite, call: MethodCall) -> FunctionCallsSite | None:
        if call.receiver in _OWN_RECEIVERS:
            if (recv := caller.class_symbol) not in known: return None
        elif not (recv := single_by_leaf.get(call.receiver, '')): return None
        if (key := (recv, call.method)) in resolve_cache: return resolve_cache[key]
        res = next((m for owner in authority.lookup_prefix(recv) if (m := methods.get((owner.symbol, call.method))) is not None), None)
        resolve_cache[key] = res
        return res
    pairs_by_filtered: dict[tuple[str, int, str], list[tuple[int, FunctionCallsSite, FunctionCallsSite]]] = defaultdict(list)
    filtered_names: set[str] = set()
    for idx, (f, q) in enumerate(pairs):
        pairs_by_filtered[_site_key(f)].append((idx, f, q))
        filtered_names.add(f.name)
    wrapper_inner_keys: dict[tuple[str, int, str], frozenset[tuple[str, int, str]]] = {}
    def _inner_keys(wrapper: FunctionCallsSite) -> frozenset[tuple[str, int, str]]:
        if (cached := wrapper_inner_keys.get((key := _site_key(wrapper)))) is not None: return cached
        res = wrapper_inner_keys[key] = frozenset((_site_key(im) for ic in wrapper.calls if (im := _resolve(wrapper, ic)) is not None))
        return res
    for reader in sites:
        if not any((c.method in filtered_names for c in reader.calls)): continue
        resolved: list[tuple[MethodCall, FunctionCallsSite, tuple[str, int, str]]] = []
        first_by_key: dict[tuple[str, int, str], MethodCall] = {}
        calls_by_key: dict[tuple[str, int, str], list[MethodCall]] = defaultdict(list)
        for call in reader.calls:
            if (method := _resolve(reader, call)) is None: continue
            mkey = _site_key(method)
            resolved.append((call, method, mkey))
            first_by_key.setdefault(mkey, call)
            calls_by_key[mkey].append(call)
        if not (matched := [(i, f, q, fc) for mk, fc in first_by_key.items() for i, f, q in pairs_by_filtered.get(mk, ())]): continue
        matched.sort(key=lambda item: item[0])
        rkey = _site_key(reader)
        for _, filtered, query, fcall in matched:
            fkey, qkey = (_site_key(filtered), _site_key(query))
            if rkey in (fkey, qkey) or query.name in reader.filters: continue
            cands: list[tuple[MethodCall, FunctionCallsSite | None]] = [(c, None) for c in calls_by_key.get(qkey, ())]
            cands.extend(((c, w) for c, w, wk in resolved if wk not in (fkey, qkey) and qkey in (ik := _inner_keys(w)) and fkey not in ik))
            for qcall, wrapper in cands:
                if reader.derived_from(fcall).intersection(qcall.arguments) or reader.derived_from(qcall).intersection(fcall.arguments):
                    yield (reader, filtered, query, fcall, qcall, wrapper)
                    break

class SiblingQueriesDisagreeDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = 'sibling_queries_disagree_in_one_function'
    supports_focused_report_scope = True
    module_projection_families = (FunctionCallsProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.SIBLING_QUERIES_DISAGREE_IN_ONE_FUNCTION, 'One function reads a query and its filtered sibling (IDEN-5)', "A method filters another method's result, and one function reads both: the filtered answer and the unfiltered answer to one question disagree on every member the filter drops, and the function combines them as if they agreed.", 'read one of the two queries everywhere in the function, through one local binding, or pass the chosen query into the wrapper that reads the other', 'function reading a query and its filtered sibling', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.CLASS_FAMILY,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((s for m in scope_context.target_items_by_family.get(FunctionCallsProjectionFamily, ()) if isinstance(m, FunctionCallsModule) for s in m.sites))): return {}
        class_index, sources_by_mod, target_mods = (scope_context.class_index, scope_context.sources_by_mod, scope_context.target_module_names)
        authority, known = (class_index.declared_mro_authority, class_index.classes_by_symbol)
        by_leaf: dict[str, list[str]] = defaultdict(list)
        for sym in known: by_leaf[sym.rpartition('.')[2]].append(sym)
        single_by_leaf = {leaf: cands[0] for leaf, cands in by_leaf.items() if len(cands) == 1}
        hop1_mods, watch_names = (set(), set())
        own_recv_group = '|'.join((re.escape(r) for r in sorted(_OWN_RECEIVERS)))
        for site in target_sites:
            for call in site.calls:
                if (recv := (site.class_symbol if call.receiver in _OWN_RECEIVERS else single_by_leaf.get(call.receiver, ''))) in known:
                    for owner in authority.lookup_prefix(recv):
                        if (ocls := known.get(owner.symbol)) is None or (call.method not in ocls.method_names and call.method not in ocls.abstract_method_names): continue
                        hop1_mods.add(ocls.module_name)
                        if site.class_symbol and ocls.module_name not in target_mods and site.name not in watch_names and 'for ' in (osrc := sources_by_mod.get(ocls.module_name, '')) and 'if ' in osrc and re.search(f'\\b(?:{own_recv_group})\\s*\\.\\s*{re.escape(call.method)}\\s*\\(', osrc) is not None:
                            watch_names.add(site.name)
                        break
        target_map = {(s.class_symbol, s.name): s for s in target_sites if s.class_symbol}
        has_pair = False
        for site in target_sites:
            if site.subset_of and site.class_symbol:
                for qname in site.subset_of:
                    if (q := target_map.get((site.class_symbol, qname))) is not None and q.parameters == site.parameters:
                        has_pair = True
                        watch_names.update((site.name, q.name))
        if not has_pair and not hop1_mods: return {}
        req_mods = set(target_mods | hop1_mods)
        if watch_names:
            pat = re.compile('\\.\\s*(?:' + '|'.join((re.escape(n) for n in sorted(watch_names))) + ')\\s*\\(')
            for m, src in sources_by_mod.items():
                if m not in req_mods and pat.search(src) is not None: req_mods.add(m)
        return {FunctionCallsProjectionFamily: frozenset(req_mods)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(f"`{r.symbol}` reads `{f.symbol}` (line {fc.lineno}) and{(f' through `{w.symbol}`' if w is not None else '')} `{q.symbol}` (line {qc.lineno}), the unfiltered query it filters: two answers to one question that disagree on every member the filter drops.", tuple((s.location for s in ((r, f, q, w) if w is not None else (r, f, q))))) for r, f, q, fc, qc, w in _sibling_reads(CompactClassFamilyIndex.require(context), FunctionCallsProjectionFamily.modules_in(projections_by_family))]
