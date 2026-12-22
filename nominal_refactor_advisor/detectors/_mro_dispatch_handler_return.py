from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children, FunctionDefVisitorMixin
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from collections.abc import Iterator, Mapping, Sequence, Iterable
from typing import cast
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import FileScopedEscapeDetector, is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, ScanSiteFamily
from nominal_refactor_advisor.restated_fact_observations import RestatingSite
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_MRO_DISPATCH_BASE = 'MroDispatch'
_DISPATCH_CONTRACT_OVERRIDES = frozenset({'dispatch', 'consume_handlers', 'replace_value'})
_ALLOWED_RETURN_NAMES = frozenset({'None', 'Any', 'object', 'Self', 'NoReturn', 'Never'})
_BUILTIN_VALUE_TYPES = frozenset({'bool', 'int', 'str', 'float', 'bytes', 'list', 'dict', 'tuple', 'set', 'frozenset'})
_BUILTIN_SUPERCLASSES: Mapping[str, frozenset[str]] = {'bool': frozenset({'int', 'object'}), 'int': frozenset({'object'}), 'str': frozenset({'object'}), 'float': frozenset({'object'}), 'bytes': frozenset({'object'}), 'list': frozenset({'object'}), 'dict': frozenset({'object'}), 'tuple': frozenset({'object'}), 'set': frozenset({'object'}), 'frozenset': frozenset({'object'})}
_DISPATCH_CALL_METHODS = frozenset({'dispatch', 'consume_handlers'})

def _clean_single_type_string(text: str) -> str: return '' if not (stripped := text.strip()) or any((ch in stripped for ch in '[| ')) else stripped.rpartition('.')[2]

def _split_union_type_string(text: str) -> tuple[str, ...]: return tuple((cleaned for part in text.split('|') if (cleaned := part.strip().partition('[')[0].strip().rpartition('.')[2])))

class _TypeNameCollector(ast.NodeVisitor):
    def __init__(self, *, flatten_unions: bool) -> None:
        self._flatten_unions = flatten_unions
        self.names: list[str] = []
    def visit_Name(self, node: ast.Name) -> None: self.names.append(node.id)
    def visit_Attribute(self, node: ast.Attribute) -> None: self.names.append(node.attr)
    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not self._flatten_unions: return
        self.visit(node.left)
        self.visit(node.right)
    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not self._flatten_unions:
            self.visit(node.value)
            return
        if (outer := _extract_simple_name(node.value)) in ('Union', 'Optional'):
            if outer == 'Optional': self.names.append('None')
            self.visit(node.slice)
            return
        if outer: self.names.append(outer)
    def visit_Tuple(self, node: ast.Tuple) -> None:
        if not self._flatten_unions: return
        for elt in node.elts: self.visit(elt)
    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is None:
            self.names.append('None')
            return
        if type(node.value).__name__ != 'str': return
        text = str(node.value)
        if self._flatten_unions:
            self.names.extend(_split_union_type_string(text))
            return
        if (single := _clean_single_type_string(text)): self.names.append(single)

def _extract_simple_name(expr: ast.expr) -> str:
    collector = _TypeNameCollector(flatten_unions=False)
    collector.visit(expr)
    return collector.names[-1] if collector.names else ''

def _handles_decorator_extractor_fn(_target: ast.AST) -> list[str]:
    handled_types: list[str] = []
    match _target:
        case ast.Call() as node:
            if _extract_simple_name(node.func) != 'handles': return handled_types
            handled_types.extend((name for arg in node.args if (name := _extract_simple_name(arg))))
    return handled_types

def _literal_return_type_collector(_root):
    _s_literal_types = []
    def _visit(_node):
        match _node:
            case ast.Return() as node:
                for child in ast.iter_child_nodes(node):
                    if (value_collector := _literal_expr_type_probe(child)): _s_literal_types.append(value_collector)
            case ast.ClassDef() as _node: return
            case ast.FunctionDef() as _node: return
            case ast.AsyncFunctionDef() as _node: return
            case _: visit_children(_node, _visit)
    if isinstance(_root, ast.AST): _visit(_root)
    else:
        for _item in _root: _visit(_item)
    return _s_literal_types

def _literal_expr_type_probe(_root: ast.AST):
    literal_type: str = ''
    def _visit(_node: ast.AST) -> None:
        nonlocal literal_type
        match _node:
            case ast.Constant():
                if _node.value is None: return
                if (type_name := type(_node.value).__name__) in _BUILTIN_VALUE_TYPES: literal_type = type_name
            case ast.List(): literal_type = 'list'
            case ast.ListComp(): literal_type = 'list'
            case ast.Dict(): literal_type = 'dict'
            case ast.DictComp(): literal_type = 'dict'
            case ast.Tuple(): literal_type = 'tuple'
            case ast.Set(): literal_type = 'set'
            case ast.SetComp(): literal_type = 'set'
            case _: visit_children(_node, _visit)
    _visit(_root)
    return literal_type

def _dispatch_call_scanner(_roots: Iterable[ast.AST], *, in_class_method: bool, self_param: str, initial_types: Mapping[str, str]):
    _in_class_method = in_class_method
    _self_param = self_param
    _var_types: dict[str, str] = dict(initial_types)
    calls_self_dispatch = False
    receiver_types: list[str] = []
    def _visit(_node: ast.AST) -> None:
        nonlocal calls_self_dispatch
        match _node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case ast.AnnAssign():
                target_name = _extract_simple_name(_node.target)
                type_name = _extract_simple_name(_node.annotation)
                if target_name and type_name: _var_types[target_name] = type_name
                visit_children(_node, _visit)
            case ast.Assign():
                if (rhs_type := _constructed_class_probe_fn(_node.value)):
                    for target in _node.targets:
                        if (target_name := _extract_simple_name(target)): _var_types[target_name] = rhs_type
                _visit(_node.value)
            case ast.Call():
                _probe_is_dispatch_call, _probe_is_super_call, _probe_receiver_name, _probe_constructed_receiver = _dispatch_method_call_probe_fn(_node.func)
                if _probe_is_dispatch_call:
                    if _in_class_method and (_probe_receiver_name == _self_param or _probe_is_super_call): calls_self_dispatch = True
                    elif _probe_receiver_name and _probe_receiver_name in _var_types: receiver_types.append(_var_types[_probe_receiver_name])
                    elif _probe_constructed_receiver: receiver_types.append(_probe_constructed_receiver)
                visit_children(_node, _visit)
            case _: visit_children(_node, _visit)
    for _root in _roots: _visit(_root)
    return (calls_self_dispatch, receiver_types)

def _constructed_class_probe_fn(_target: ast.AST) -> str:
    class_name: str = ''
    match _target:
        case ast.Call() as node:
            if (candidate := _extract_simple_name(node.func)) and candidate[0].isupper(): class_name = candidate
    return class_name

def _dispatch_method_call_probe_fn(_target: ast.AST):
    is_dispatch_call = False
    is_super_call = False
    receiver_name = ''
    constructed_receiver = ''
    match _target:
        case ast.Attribute() as node:
            if node.attr not in _DISPATCH_CALL_METHODS: return (is_dispatch_call, is_super_call, receiver_name, constructed_receiver)
            is_dispatch_call = True
            _is_super_call = False
            _receiver_name = ''
            _constructed_receiver = ''
            match node.value:
                case ast.Name() as _node: _receiver_name = _node.id
                case ast.Attribute() as _node: _receiver_name = _node.attr
                case ast.Call() as _node:
                    if (callee := _extract_simple_name(_node.func)) == 'super': _is_super_call = True
                    elif callee and callee[0].isupper(): _constructed_receiver = callee
            _recv_probe_is_super_call, _recv_probe_receiver_name, _recv_probe_constructed_receiver = (_is_super_call, _receiver_name, _constructed_receiver)
            is_super_call = _recv_probe_is_super_call
            receiver_name = _recv_probe_receiver_name
            constructed_receiver = _recv_probe_constructed_receiver
    return (is_dispatch_call, is_super_call, receiver_name, constructed_receiver)

def _param_type_map(args: ast.arguments) -> dict[str, str]: return {arg.arg: type_name for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs) for ann in ast.iter_child_nodes(arg) if (type_name := _extract_simple_name(cast(ast.expr, ann)))}
MroDispatchHandlerFact = declare_record('MroDispatchHandlerFact', [('site_key', 'str'), ('class_name', 'str'), ('method_name', 'str'), ('lineno', 'int'), ('handled_types', 'tuple[str, ...]'), ('return_types', 'tuple[str, ...]')])
MroDispatchClassFact = declare_record('MroDispatchClassFact', [('name', 'str'), ('bases', 'tuple[str, ...]'), ('overrides_dispatch_contract', 'bool'), ('calls_self_dispatch', 'bool'), ('handlers', 'tuple[MroDispatchHandlerFact, ...]')])
MroDispatchModuleFacts = declare_record('MroDispatchModuleFacts', [('classes', 'tuple[MroDispatchClassFact, ...]', ()), ('external_dispatch_receivers', 'tuple[str, ...]', ())])

def _class_body_inspector(_root, module_name: str, class_name: str):
    _s_attr_types = {}
    _s_overrides_dispatch_contract = False
    _s_calls_self_dispatch = False
    _s_external_receivers = []
    _s_handlers = []
    _s_handler_nodes = []
    def _h__visit_method(node: ast.FunctionDef | ast.AsyncFunctionDef):
        nonlocal _s_calls_self_dispatch, _s_overrides_dispatch_contract
        if node.name in _DISPATCH_CONTRACT_OVERRIDES: _s_overrides_dispatch_contract = True
        initial_types = dict(_s_attr_types)
        initial_types.update(_param_type_map(node.args))
        _scanner_calls_self_dispatch, _scanner_receiver_types = _dispatch_call_scanner(node.body, in_class_method=True, self_param=node.args.args[0].arg if node.args.args else 'self', initial_types=initial_types)
        if _scanner_calls_self_dispatch: _s_calls_self_dispatch = True
        _s_external_receivers.extend(_scanner_receiver_types)
        if not (handled := tuple(dict.fromkeys([_item for decorator in node.decorator_list for _item in _handles_decorator_extractor_fn(decorator)]))): return
        collector = _TypeNameCollector(flatten_unions=True)
        for field_name, field_value in ast.iter_fields(node):
            if field_name == 'returns' and field_value is not None: collector.visit(cast(ast.AST, field_value))
        annotation_arms = tuple(dict.fromkeys(collector.names))
        _collector_literal_types = _literal_return_type_collector(node.body)
        literal_types = tuple(dict.fromkeys(_collector_literal_types))
        if not (candidate_returns := tuple(dict.fromkeys((ret for ret in (*annotation_arms, *literal_types) if ret not in _ALLOWED_RETURN_NAMES and len(ret) > 1)))): return
        site_key = f'{module_name}:{node.lineno}:{class_name}.{node.name}'
        _s_handlers.append(MroDispatchHandlerFact(site_key=site_key, class_name=class_name, method_name=node.name, lineno=node.lineno, handled_types=handled, return_types=candidate_returns))
        _s_handler_nodes.append((node, site_key))
    def _visit(_node):
        nonlocal _s_calls_self_dispatch, _s_overrides_dispatch_contract
        match _node:
            case ast.AnnAssign() as node:
                attr_name = _extract_simple_name(node.target)
                type_name = _extract_simple_name(node.annotation)
                if attr_name and type_name: _s_attr_types[attr_name] = type_name
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node: _h__visit_method(node)
            case ast.ClassDef() as node:
                del node
            case _: visit_children(_node, _visit)
    for _item in _root: _visit(_item)
    return (_s_calls_self_dispatch, _s_external_receivers, _s_handler_nodes, _s_handlers, _s_overrides_dispatch_contract)

def _nested_class_dispatch_collector(_roots, parent: _ModuleMroDispatchCollector):
    _parent = parent
    def _visit(_node):
        match _node:
            case ast.ClassDef() as node: _parent.visit_ClassDef(node)
            case ast.FunctionDef() | ast.AsyncFunctionDef(): return
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)

class _ModuleMroDispatchCollector(FunctionDefVisitorMixin, ast.NodeVisitor):
    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self.classes: list[MroDispatchClassFact] = []
        self.external_receivers: list[str] = []
        self.handler_nodes: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = tuple((base_name for base_name in (_extract_simple_name(base) for base in node.bases) if base_name))
        _inspector_calls_self_dispatch, _inspector_external_receivers, _inspector_handler_nodes, _inspector_handlers, _inspector_overrides_dispatch_contract = _class_body_inspector(node.body, self._module_name, node.name)
        self.classes.append(MroDispatchClassFact(name=node.name, bases=bases, overrides_dispatch_contract=_inspector_overrides_dispatch_contract, calls_self_dispatch=_inspector_calls_self_dispatch, handlers=tuple(_inspector_handlers)))
        self.external_receivers.extend(_inspector_external_receivers)
        self.handler_nodes.extend(_inspector_handler_nodes)
        _nested_class_dispatch_collector(node.body, self)
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        _scanner_calls_self_dispatch, _scanner_receiver_types = _dispatch_call_scanner(node.body, in_class_method=False, self_param='', initial_types=_param_type_map(node.args))
        self.external_receivers.extend(_scanner_receiver_types)

def _collect_module_mro_dispatch(parsed_module: ParsedModule) -> tuple[MroDispatchModuleFacts, tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str], ...]]:
    collector = _ModuleMroDispatchCollector(parsed_module.module_name)
    for stmt in parsed_module.module.body: collector.visit(stmt)
    return (MroDispatchModuleFacts(classes=tuple(collector.classes), external_dispatch_receivers=tuple(dict.fromkeys(collector.external_receivers))), tuple(collector.handler_nodes))

def _ancestors_of(class_name: str, bases_by_class: Mapping[str, set[str]]) -> frozenset[str]:
    visited: set[str] = set()
    frontier = list(bases_by_class.get(class_name, ()))
    while frontier:
        if (current := frontier.pop()) in visited: continue
        visited.add(current)
        frontier.extend(bases_by_class.get(current, ()))
    return frozenset(visited)

def _is_compatible_return_type(return_type: str, handled_types: tuple[str, ...], bases_by_class: Mapping[str, set[str]], ancestors_cache: dict[str, frozenset[str]]) -> bool:
    if return_type in _ALLOWED_RETURN_NAMES: return True
    for handled in handled_types:
        if handled in _ALLOWED_RETURN_NAMES or return_type == handled or (return_type in _BUILTIN_SUPERCLASSES and handled in _BUILTIN_SUPERCLASSES[return_type]) or (handled in _BUILTIN_SUPERCLASSES and return_type in _BUILTIN_SUPERCLASSES[handled]):
            return True
        if return_type not in ancestors_cache: ancestors_cache[return_type] = _ancestors_of(return_type, bases_by_class)
        if handled not in ancestors_cache: ancestors_cache[handled] = _ancestors_of(handled, bases_by_class)
        if handled in ancestors_cache[return_type] or return_type in ancestors_cache[handled]: return True
    return not (return_type in _BUILTIN_VALUE_TYPES or return_type in bases_by_class)
MroDispatchContractContext = declare_record('MroDispatchContractContext', [('incompatible_details', 'Mapping[str, str]')])

class MroDispatchHandlerReturnSiteFamily(ScanSiteFamily[RestatingSite, MroDispatchModuleFacts]):
    item_type = cast(type[ScanModule[RestatingSite, MroDispatchModuleFacts]], ScanModule)
    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> MroDispatchModuleFacts:
        if 'class ' not in parsed_module.source and 'dispatch' not in parsed_module.source: return MroDispatchModuleFacts()
        facts, _ = _collect_module_mro_dispatch(parsed_module)
        return facts
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or 'handles' not in parsed_module.source: return
        _, handler_nodes = _collect_module_mro_dispatch(parsed_module)
        for node, site_key in handler_nodes: yield cls.site(parsed_module, node, node.name, site_key, (site_key,))

class MroDispatchIncompatibleHandlerReturnDetector(FileScopedEscapeDetector[RestatingSite, MroDispatchModuleFacts, MroDispatchContractContext]):
    module_projection_family = MroDispatchHandlerReturnSiteFamily
    def restates(self, site: RestatingSite, context: MroDispatchContractContext) -> bool: return site.group in context.incompatible_details
    def joined(self, modules: Sequence[ScanModule[RestatingSite, MroDispatchModuleFacts]]) -> MroDispatchContractContext:
        bases_by_class: dict[str, set[str]] = {}
        overridden_classes: set[str] = set()
        self_dispatch_classes: set[str] = set()
        external_dispatch_receivers: set[str] = set()
        all_handlers: list[MroDispatchHandlerFact] = []
        for module in modules:
            external_dispatch_receivers.update(module.facts.external_dispatch_receivers)
            for cls_fact in module.facts.classes:
                bases_by_class.setdefault(cls_fact.name, set()).update(cls_fact.bases)
                if cls_fact.overrides_dispatch_contract: overridden_classes.add(cls_fact.name)
                if cls_fact.calls_self_dispatch: self_dispatch_classes.add(cls_fact.name)
                all_handlers.extend(cls_fact.handlers)
        if not all_handlers: return MroDispatchContractContext(incompatible_details={})
        ancestors_cache: dict[str, frozenset[str]] = {}
        mro_classes: set[str] = set()
        for cls_name in bases_by_class:
            ancestors = _ancestors_of(cls_name, bases_by_class)
            ancestors_cache[cls_name] = ancestors
            if _MRO_DISPATCH_BASE in ancestors: mro_classes.add(cls_name)
        descendants_by_class: dict[str, set[str]] = {cls_name: set() for cls_name in mro_classes}
        for cls_name in mro_classes:
            for anc in ancestors_cache[cls_name]:
                if anc in descendants_by_class: descendants_by_class[anc].add(cls_name)
        dispatch_callers = self_dispatch_classes | external_dispatch_receivers
        active_dispatch_classes: set[str] = {cls_name for cls_name in mro_classes if not (cls_name in overridden_classes or (lineage_ancestors := (ancestors_cache[cls_name] & mro_classes)) & overridden_classes) if ({cls_name} | lineage_ancestors | descendants_by_class.get(cls_name, set())) & dispatch_callers}
        incompatible_details: dict[str, str] = {handler.site_key: f"`{handler.class_name}.{handler.method_name}` (`@handles({', '.join(handler.handled_types)})`) returns `{', '.join(bad_returns)}`" for handler in all_handlers if not (handler.class_name not in active_dispatch_classes or not (bad_returns := tuple((ret for ret in handler.return_types if not _is_compatible_return_type(ret, handler.handled_types, bases_by_class, ancestors_cache)))))}
        return MroDispatchContractContext(incompatible_details=incompatible_details)
    restated = RestatedFact(fact='This `@handles(EventType)` handler belongs to an `MroDispatch` class whose `.dispatch(...)` loop is called, but returns a type incompatible with the handled event — `MroDispatch.replace_value` will raise `TypeError` at runtime (BOUND-7 / IMPL-10).', owner='`MroDispatch.consume_handlers` enforces `replace_value`: every dispatched `@handles(EventType)` handler must return `None` (preserve event), `self.DISCARD` (drop event), or an instance of the same event type.', factoring='Return `None` from observer handlers (`-> None`), return `self.DISCARD` to drop the event, or return a replacement instance of the handled event type.')
    finding_spec = restated.spec(PatternId.MRO_DISPATCH_INCOMPATIBLE_HANDLER_RETURN, 'MroDispatch @handles handler returns incompatible type', 'every dispatched `@handles(EventType)` handler returns `None`, `self.DISCARD`, or the handled event type', '`@handles(EventType)` handler on a dispatched `MroDispatch` returns a type rejected by `replace_value`', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: MroDispatchContractContext) -> str: return f"{len(sites)} dispatched `MroDispatch` `@handles` handler(s) return type(s) incompatible with `MroDispatch.replace_value`: {_listed((context.incompatible_details.get(site.group, f'`{site.symbol}`') for site in sites))}."
__all__ = ['MroDispatchClassFact', 'MroDispatchContractContext', 'MroDispatchHandlerFact', 'MroDispatchHandlerReturnSiteFamily', 'MroDispatchIncompatibleHandlerReturnDetector', 'MroDispatchModuleFacts']
