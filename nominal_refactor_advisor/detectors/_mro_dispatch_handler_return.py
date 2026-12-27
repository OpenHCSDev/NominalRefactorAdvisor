from __future__ import annotations
from nominal_refactor_advisor.relocation_escape_observations import scan_site_family
from nominal_refactor_advisor.restated_fact_observations import restating_site
from dataclasses import dataclass
import ast
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import cast
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import ScanModule
from nominal_refactor_advisor.restated_fact_observations import RestatingSite
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._restated_facts import ContextT
from nominal_refactor_advisor.relocation_escape_observations import ScanFactsT, ScanSiteT
from nominal_refactor_advisor.detectors._relocation_escapes import ScanJoinedEscapeDetector
_MRO_DISPATCH_BASE = 'MroDispatch'
_DISPATCH_CONTRACT_OVERRIDES = frozenset({'dispatch', 'consume_handlers', 'replace_value'})
_ALLOWED_RETURN_NAMES = frozenset({'None', 'Any', 'object', 'Self', 'NoReturn', 'Never'})
_BUILTIN_VALUE_TYPES = frozenset({'bool', 'int', 'str', 'float', 'bytes', 'list', 'dict', 'tuple', 'set', 'frozenset'})
_BUILTIN_SUPERCLASSES: Mapping[str, frozenset[str]] = {'bool': frozenset({'int', 'object'}), **{t: frozenset({'object'}) for t in _BUILTIN_VALUE_TYPES - {'bool'}}}
_DISPATCH_CALL_METHODS = frozenset({'dispatch', 'consume_handlers'})
_LITERAL_NODE_TYPES: Mapping[type[ast.AST], str] = {ast.List: 'list', ast.ListComp: 'list', ast.Dict: 'dict', ast.DictComp: 'dict', ast.Tuple: 'tuple', ast.Set: 'set', ast.SetComp: 'set'}

def _collect_type_names(expr: ast.AST, *, flatten_unions: bool) -> list[str]:
    names: list[str] = []
    def _walk(node: ast.AST) -> None:
        match node:
            case ast.Name(id=nid): names.append(nid)
            case ast.Attribute(attr=attr): names.append(attr)
            case ast.BinOp(left=l, right=r) if flatten_unions: _walk(l); _walk(r)
            case ast.Subscript(value=val, slice=sl):
                if not flatten_unions: _walk(val)
                elif (outer := _extract_simple_name(val)) in ('Union', 'Optional'):
                    if outer == 'Optional': names.append('None')
                    _walk(sl)
                elif outer: names.append(outer)
            case ast.Tuple(elts=elts) if flatten_unions:
                for e in elts: _walk(e)
            case ast.Constant(value=None): names.append('None')
            case ast.Constant(value=str() as text):
                if flatten_unions: names.extend((c for part in text.split('|') if (c := part.strip().partition('[')[0].strip().rpartition('.')[2])))
                elif (s := text.strip()) and not any((ch in s for ch in '[| ')): names.append(s.rpartition('.')[2])
    _walk(expr)
    return names

def _extract_simple_name(expr: ast.AST) -> str: return names[-1] if (names := _collect_type_names(expr, flatten_unions=False)) else ''

def _literal_expr_type(root: ast.AST) -> str:
    result = ''
    def _visit(node: ast.AST) -> None:
        nonlocal result
        if isinstance(node, ast.Constant):
            if node.value is not None and (tn := type(node.value).__name__) in _BUILTIN_VALUE_TYPES: result = tn
        elif (tn := _LITERAL_NODE_TYPES.get(type(node))) is not None: result = tn
        else: visit_children(node, _visit)
    _visit(root)
    return result

def _scan_dispatch_calls(roots: Iterable[ast.AST], *, in_class_method: bool, self_param: str, initial_types: Mapping[str, str]) -> tuple[bool, list[str]]:
    var_types = dict(initial_types)
    calls_self_dispatch = False
    receiver_types: list[str] = []
    def _visit(node: ast.AST) -> None:
        nonlocal calls_self_dispatch
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case ast.AnnAssign(target=t, annotation=ann):
                if (tn := _extract_simple_name(t)) and (ty := _extract_simple_name(ann)): var_types[tn] = ty
                visit_children(node, _visit)
            case ast.Assign(targets=targets, value=val):
                if isinstance(val, ast.Call) and (cand := _extract_simple_name(val.func)) and cand[0].isupper():
                    for t in targets:
                        if (tn := _extract_simple_name(t)): var_types[tn] = cand
                _visit(val)
            case ast.Call(func=ast.Attribute(value=recv, attr=attr)) if attr in _DISPATCH_CALL_METHODS:
                is_super = False; recv_name = ''; ctor_recv = ''
                match recv:
                    case ast.Name(id=nid): recv_name = nid
                    case ast.Attribute(attr=a): recv_name = a
                    case ast.Call(func=cf):
                        if (callee := _extract_simple_name(cf)) == 'super': is_super = True
                        elif callee and callee[0].isupper(): ctor_recv = callee
                if in_class_method and (recv_name == self_param or is_super): calls_self_dispatch = True
                elif recv_name and recv_name in var_types: receiver_types.append(var_types[recv_name])
                elif ctor_recv: receiver_types.append(ctor_recv)
                visit_children(node, _visit)
            case _: visit_children(node, _visit)
    for root in roots: _visit(root)
    return (calls_self_dispatch, receiver_types)

def _param_type_map(args: ast.arguments) -> dict[str, str]: return {arg.arg: tn for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs) if arg.annotation is not None and (tn := _extract_simple_name(arg.annotation))}

@dataclass(frozen=True)
class MroDispatchHandlerFact:
    site_key: str
    class_name: str
    method_name: str
    lineno: int
    handled_types: tuple[str, ...]
    return_types: tuple[str, ...]
@dataclass(frozen=True)
class MroDispatchClassFact:
    name: str
    bases: tuple[str, ...]
    overrides_dispatch_contract: bool
    calls_self_dispatch: bool
    handlers: tuple[MroDispatchHandlerFact, ...]
@dataclass(frozen=True)
class MroDispatchModuleFacts:
    classes: tuple[MroDispatchClassFact, ...] = ()
    external_dispatch_receivers: tuple[str, ...] = ()
@dataclass(frozen=True)
class MroDispatchContractContext:
    incompatible_details: Mapping[str, str]

def _collect_module_mro_dispatch(parsed_module: ParsedModule) -> tuple[MroDispatchModuleFacts, tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str], ...]]:
    classes: list[MroDispatchClassFact] = []
    external_receivers: list[str] = []
    handler_nodes: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []
    def _inspect_class(cls_node: ast.ClassDef) -> None:
        attr_types: dict[str, str] = {}
        overrides = calls_self = False
        handlers: list[MroDispatchHandlerFact] = []
        nested_classes: list[ast.ClassDef] = []
        def _walk_body(node: ast.AST) -> None:
            nonlocal overrides, calls_self
            match node:
                case ast.AnnAssign(target=t, annotation=ann):
                    if (an := _extract_simple_name(t)) and (ty := _extract_simple_name(ann)): attr_types[an] = ty
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if node.name in _DISPATCH_CONTRACT_OVERRIDES: overrides = True
                    cs, rts = _scan_dispatch_calls(node.body, in_class_method=True, self_param=node.args.args[0].arg if node.args.args else 'self', initial_types={**attr_types, **_param_type_map(node.args)})
                    if cs: calls_self = True
                    external_receivers.extend(rts)
                    handled = tuple(dict.fromkeys((name for dec in node.decorator_list if isinstance(dec, ast.Call) and _extract_simple_name(dec.func) == 'handles' for arg in dec.args if (name := _extract_simple_name(arg)))))
                    if not handled: return
                    ann_arms = tuple(dict.fromkeys(_collect_type_names(node.returns, flatten_unions=True))) if node.returns is not None else ()
                    lit_types: list[str] = []
                    def _lit_walk(n: ast.AST) -> None:
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)): return
                        if isinstance(n, ast.Return) and n.value is not None:
                            if (lt := _literal_expr_type(n.value)): lit_types.append(lt)
                        else: visit_children(n, _lit_walk)
                    for s in node.body: _lit_walk(s)
                    if (cand_rets := tuple(dict.fromkeys((r for r in (*ann_arms, *lit_types) if r not in _ALLOWED_RETURN_NAMES and len(r) > 1)))):
                        sk = f'{parsed_module.module_name}:{node.lineno}:{cls_node.name}.{node.name}'
                        handlers.append(MroDispatchHandlerFact(site_key=sk, class_name=cls_node.name, method_name=node.name, lineno=node.lineno, handled_types=handled, return_types=cand_rets))
                        handler_nodes.append((node, sk))
                case ast.ClassDef(): nested_classes.append(node)
                case _: visit_children(node, _walk_body)
        for stmt in cls_node.body: _walk_body(stmt)
        classes.append(MroDispatchClassFact(name=cls_node.name, bases=tuple((bn for b in cls_node.bases if (bn := _extract_simple_name(b)))), overrides_dispatch_contract=overrides, calls_self_dispatch=calls_self, handlers=tuple(handlers)))
        for nc in nested_classes: _inspect_class(nc)
    def _walk_top(node: ast.AST) -> None:
        if isinstance(node, ast.ClassDef): _inspect_class(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): external_receivers.extend(_scan_dispatch_calls(node.body, in_class_method=False, self_param='', initial_types=_param_type_map(node.args))[1])
        else: visit_children(node, _walk_top)
    for stmt in parsed_module.module.body: _walk_top(stmt)
    return (MroDispatchModuleFacts(classes=tuple(classes), external_dispatch_receivers=tuple(dict.fromkeys(external_receivers))), tuple(handler_nodes))

def _ancestors_of(class_name: str, bases_by_class: Mapping[str, set[str]]) -> frozenset[str]:
    visited: set[str] = set()
    frontier = list(bases_by_class.get(class_name, ()))
    while frontier:
        if (cur := frontier.pop()) not in visited: visited.add(cur); frontier.extend(bases_by_class.get(cur, ()))
    return frozenset(visited)

def _is_compatible_return_type(return_type: str, handled_types: tuple[str, ...], bases_by_class: Mapping[str, set[str]], ancestors_cache: dict[str, frozenset[str]]) -> bool:
    if return_type in _ALLOWED_RETURN_NAMES: return True
    for handled in handled_types:
        if handled in _ALLOWED_RETURN_NAMES or return_type == handled or (return_type in _BUILTIN_SUPERCLASSES and handled in _BUILTIN_SUPERCLASSES[return_type]) or (handled in _BUILTIN_SUPERCLASSES and return_type in _BUILTIN_SUPERCLASSES[handled]): return True
        ra = ancestors_cache.setdefault(return_type, _ancestors_of(return_type, bases_by_class))
        ha = ancestors_cache.setdefault(handled, _ancestors_of(handled, bases_by_class))
        if handled in ra or return_type in ha: return True
    return return_type not in _BUILTIN_VALUE_TYPES and return_type not in bases_by_class

def _mro_dispatch_handler_return_site_family_facts(parsed_module: ParsedModule) -> MroDispatchModuleFacts:
    return MroDispatchModuleFacts() if 'class ' not in parsed_module.source and 'dispatch' not in parsed_module.source else _collect_module_mro_dispatch(parsed_module)[0]
def _mro_dispatch_handler_return_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'handles' not in parsed_module.source:
        return
    for node, site_key in _collect_module_mro_dispatch(parsed_module)[1]:
        yield restating_site(parsed_module, node, node.name, site_key, (site_key,))
MroDispatchHandlerReturnSiteFamily = scan_site_family('MroDispatchHandlerReturnSiteFamily', _mro_dispatch_handler_return_site_family_sites, _mro_dispatch_handler_return_site_family_facts, item_type=cast(type[ScanModule[RestatingSite, MroDispatchModuleFacts]], ScanModule))

class MroDispatchIncompatibleHandlerReturnDetector(ScanJoinedEscapeDetector[RestatingSite, MroDispatchModuleFacts, MroDispatchContractContext]):
    module_projection_family = MroDispatchHandlerReturnSiteFamily
    def restates(self, site: RestatingSite, context: MroDispatchContractContext) -> bool: return site.group in context.incompatible_details
    def joined(self, modules: Sequence[ScanModule[RestatingSite, MroDispatchModuleFacts]]) -> MroDispatchContractContext:
        bases_by_class: dict[str, set[str]] = {}
        overridden_classes: set[str] = set(); self_dispatch_classes: set[str] = set(); external_dispatch_receivers: set[str] = set()
        all_handlers: list[MroDispatchHandlerFact] = []
        for module in modules:
            external_dispatch_receivers.update(module.facts.external_dispatch_receivers)
            for cf in module.facts.classes:
                bases_by_class.setdefault(cf.name, set()).update(cf.bases)
                if cf.overrides_dispatch_contract: overridden_classes.add(cf.name)
                if cf.calls_self_dispatch: self_dispatch_classes.add(cf.name)
                all_handlers.extend(cf.handlers)
        if not all_handlers: return MroDispatchContractContext(incompatible_details={})
        ancestors_cache = {cn: _ancestors_of(cn, bases_by_class) for cn in bases_by_class}
        mro_classes = {cn for cn, ancs in ancestors_cache.items() if _MRO_DISPATCH_BASE in ancs}
        descendants_by_class: dict[str, set[str]] = {cn: set() for cn in mro_classes}
        for cn in mro_classes:
            for anc in ancestors_cache[cn]:
                if anc in descendants_by_class: descendants_by_class[anc].add(cn)
        dispatch_callers = self_dispatch_classes | external_dispatch_receivers
        active = {cn for cn in mro_classes if cn not in overridden_classes and not ((la := ancestors_cache[cn] & mro_classes) & overridden_classes) and ({cn} | la | descendants_by_class[cn]) & dispatch_callers}
        return MroDispatchContractContext(incompatible_details={h.site_key: f"`{h.class_name}.{h.method_name}` (`@handles({', '.join(h.handled_types)})`) returns `{', '.join(bad)}`" for h in all_handlers if h.class_name in active and (bad := tuple((r for r in h.return_types if not _is_compatible_return_type(r, h.handled_types, bases_by_class, ancestors_cache))))})
    restated = RestatedFact(fact='This `@handles(EventType)` handler belongs to an `MroDispatch` class whose `.dispatch(...)` loop is called, but returns a type incompatible with the handled event — `MroDispatch.replace_value` will raise `TypeError` at runtime (BOUND-7 / IMPL-10).', owner='`MroDispatch.consume_handlers` enforces `replace_value`: every dispatched `@handles(EventType)` handler must return `None` (preserve event), `self.DISCARD` (drop event), or an instance of the same event type.', factoring='Return `None` from observer handlers (`-> None`), return `self.DISCARD` to drop the event, or return a replacement instance of the handled event type.')
    finding_spec = restated.spec(PatternId.MRO_DISPATCH_INCOMPATIBLE_HANDLER_RETURN, 'MroDispatch @handles handler returns incompatible type', 'every dispatched `@handles(EventType)` handler returns `None`, `self.DISCARD`, or the handled event type', '`@handles(EventType)` handler on a dispatched `MroDispatch` returns a type rejected by `replace_value`', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: MroDispatchContractContext) -> str: return f"{len(sites)} dispatched `MroDispatch` `@handles` handler(s) return type(s) incompatible with `MroDispatch.replace_value`: {_listed((context.incompatible_details.get(site.group, f'`{site.symbol}`') for site in sites))}."

    def restater_of(self, site, context): return (site.file_path, '', '')
__all__ = ['MroDispatchClassFact', 'MroDispatchContractContext', 'MroDispatchHandlerFact', 'MroDispatchHandlerReturnSiteFamily', 'MroDispatchIncompatibleHandlerReturnDetector', 'MroDispatchModuleFacts']
